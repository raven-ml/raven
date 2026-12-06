(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Image

let check_footprint fn fp =
  if Nx.ndim fp <> 2 then
    invalid_argf "%s: a footprint has axes [kh; kw], not %d" fn (Nx.ndim fp)

let ordered fn x =
  if Nx.Dtype.is Nx.Dtype.Complex (Nx.dtype x) then
    invalid_argf "%s: complex values are no image's" fn

(* [extreme ~least fn fp x] reduces each pixel's window with [Nx.min] ([least])
   or [Nx.max]. The window is [x] padded by the reduction's identity, which a
   tap outside the image reads, so that tap is left out. Erosion's tap [(p, q)]
   reads offset [(p - kh / 2, q - kw / 2)]; dilation reads the reflected offset,
   the same windows with the footprint flipped. An even side's pad is one
   element longer than those windows span: erosion leaves the last element
   unread and dilation the first.

   A fold of [Nx.minimum], one comparison per tap, is the same value, and its
   derivative halves a tie at every step. The reduction shares a tie equally, as
   [Nx.min] does, but a padded identity that equals the result is not a tap, so
   the tangent counts only the selected taps inside the image. It sums them at
   float32 for a format narrower than 32 bits, which stops counting at 16, 256
   or 2048, and rounds the share once. No tap equals a NaN result, and a pixel
   with no tap inside has none, so the count guard gives them a zero tangent. *)
let extreme (type v r d) ~least fn fp (x : (v, r, d) Nx.t) : (v, r, d) Nx.t =
  check_footprint fn fp;
  image fn x;
  ordered fn x;
  let dt = Nx.dtype x in
  let id = if least then Nx.Dtype.max_value dt else Nx.Dtype.min_value dt in
  let kh = Nx.dim 0 fp and kw = Nx.dim 1 fp in
  let selected = Nx.to_array fp in
  if kh = 0 || kw = 0 || not (Array.exists Fun.id selected) then
    Nx.full_like x id
  else
    let r = Nx.ndim x in
    let pads =
      Array.init r (fun k ->
          if k = r - 3 then (kh / 2, kh / 2)
          else if k = r - 2 then (kw / 2, kw / 2)
          else (0, 0))
    in
    (* [2 * (n / 2)] is [n] or [n - 1], so an even side has one spare. *)
    let spare n = (2 * (n / 2)) - n + 1 in
    let crop ~axis n a =
      let spare = spare n in
      let lo = if least then 0 else spare in
      cut ~axis lo (Nx.dim axis a - spare) a
    in
    let windows (type a b c) (fill : a) (arr : (a, b, c) Nx.t) : (a, b, c) Nx.t
        =
      let p = crop ~axis:(-2) kw (crop ~axis:(-3) kh (Nx.pad pads fill arr)) in
      let p = Nx.sliding_window ~axis:(-3) ~window:kh p in
      let p = Nx.sliding_window ~axis:(-3) ~window:kw p in
      if least then p else Nx.flip ~axes:[ -2; -1 ] p
    in
    let reduce = if least then Nx.min else Nx.max in
    let on_image taps = Nx.place (Nx.beside taps) fp in
    let covered taps =
      if Array.for_all Fun.id selected then taps
      else
        Nx.where (on_image taps) taps
          (Nx.broadcast_to (Nx.shape taps) (Nx.scalar_like taps id))
    in
    let value x =
      let taps = windows id x in
      reduce ~axes:[ -2; -1 ] (covered taps)
    in
    match Nx.Dtype.kind dt with
    | Nx.Dtype.Float ->
        Rune.custom_jvp Nx.Ptree.tensor Nx.Ptree.tensor
          (fun x ->
            let taps = windows id x in
            let y = reduce ~axes:[ -2; -1 ] (covered taps) in
            let shares (type a) (acc : (float, a) Nx.dtype) dx =
              let dx = Nx.cast acc dx in
              let yb = Nx.reshape (Array.append (Nx.shape y) [| 1; 1 |]) y in
              let inside =
                windows false (Nx.logical_not (Nx.zeros_like (Nx.isnan x)))
              in
              let tie =
                Nx.logical_and (on_image taps)
                  (Nx.logical_and inside (Nx.equal taps yb))
              in
              let dtaps : (float, a, _) Nx.t = windows 0. dx in
              let sum : (float, a, _) Nx.t =
                Nx.sum ~axes:[ -2; -1 ]
                  (Nx.where tie dtaps (Nx.zeros_like dtaps))
              in
              let count : (float, a, _) Nx.t =
                Nx.sum ~axes:[ -2; -1 ] (Nx.cast acc tie)
              in
              Nx.cast dt
                (Nx.where (Nx.greater_s count 0.)
                   (Nx.div sum (Nx.maximum_s count 1.))
                   (Nx.zeros_like sum))
            in
            let tangent dx =
              if narrow x then shares Nx.float32 dx else shares dt dx
            in
            (y, tangent))
          x
    | _ -> value x

let erode fp x = extreme ~least:true "Mynd.Filter.erode" fp x
let dilate fp x = extreme ~least:false "Mynd.Filter.dilate" fp x
