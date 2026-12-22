(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module L = Nx_array.Layout

(* An axis of [extent] elements of [stride], padded by [lo] before them and
   [interior] between two, whose padded coordinate is loop axis [a1] times [c1]
   plus loop axis [a2] times [c2], [a2] -1 for none. *)
type read = {
  lo : int;
  interior : int;
  extent : int;
  stride : int;
  a1 : int;
  c1 : int;
  a2 : int;
  c2 : int;
}

let reads l (pad : Nx_kernel.pad) =
  let r = L.rank l in
  let windows = Iarray.to_array pad.windows in
  let window a =
    let rec find k =
      if k = Array.length windows then None
      else if windows.(k).Nx_array.Move.axis = a then Some (k, windows.(k))
      else find (k + 1)
    in
    find 0
  in
  Array.init r (fun a ->
      let lo = Iarray.get pad.lo a and interior = Iarray.get pad.interior a in
      let extent = L.dim l a and stride = L.stride l a in
      match window a with
      | None ->
          { lo; interior; extent; stride; a1 = a; c1 = 1; a2 = -1; c2 = 0 }
      | Some (k, w) ->
          {
            lo;
            interior;
            extent;
            stride;
            a1 = a;
            c1 = w.step;
            a2 = r + k;
            c2 = w.dilation;
          })

(* Below it in magnitude, a padded coordinate is exact in 32 bits, and a
   negative one, read unsigned, lies past every span of at most it. *)
let exact32 = 1 lsl 31

(* The farthest a read's terms reach along loop axes of extents [ext]. *)
let reaches ext r =
  let reach a c = if a < 0 then 0 else (ext a - 1) * c in
  (reach r.a1 r.c1, reach r.a2 r.c2)

(* The padded coordinates a read's elements take, 0 for none. *)
let span r = if r.extent = 0 then 0 else ((r.extent - 1) * (r.interior + 1)) + 1

(* Whether a read is an edge: of an interior, or of a coordinate whose range,
   from -lo by each term's least and greatest, leaves [0, span). *)
let is_edge ext r =
  let t1, t2 = reaches ext r in
  r.interior > 0
  || min 0 t1 + min 0 t2 < r.lo
  || max 0 t1 + max 0 t2 >= r.lo + span r

let edges ext reads =
  Array.fold_left (fun n r -> if is_edge ext r then n + 1 else n) 0 reads

(* Whether an edge computes in 32 bits in a [small] loop: a span at most
   [exact32], and |lo| and its terms' reaches summing below it. *)
let narrow ext ~small r =
  let t1, t2 = reaches ext r in
  small && span r <= exact32 && abs r.lo + abs t1 + abs t2 < exact32

type descriptor = {
  head : int;
  offset : int;
  strides : int array;
  tail : int64 list;
}

let descriptor ~ext ~axis ~small ~offset ~fill reads =
  let strides = Array.make (Array.length ext) 0 in
  let step a c s =
    if a >= 0 then
      let k = axis a in
      strides.(k) <- strides.(k) + (c * s)
  in
  let offset =
    Array.fold_left
      (fun o r ->
        if r.interior > 0 then o
        else begin
          step r.a1 r.c1 r.stride;
          step r.a2 r.c2 r.stride;
          o - (r.lo * r.stride)
        end)
      offset reads
  in
  let loop_ext a = ext.(axis a) in
  match List.filter (is_edge loop_ext) (Array.to_list reads) with
  | [] -> { head = 0; offset; strides; tail = [] }
  | edges ->
      let wide = not (List.for_all (narrow loop_ext ~small) edges) in
      let b = Bytes.make 16 '\000' in
      Bytes.blit_string fill 0 b 0 (String.length fill);
      let ax a = if a < 0 then 0xffff else axis a in
      let words r =
        [
          r.lo;
          r.interior;
          span r;
          r.stride;
          ax r.a1 lor (ax r.a2 lsl 16);
          r.c1;
          r.c2;
        ]
      in
      let tail =
        Bytes.get_int64_le b 0 :: Bytes.get_int64_le b 8
        :: List.map Int64.of_int
             (List.length edges :: List.concat_map words edges)
      in
      { head = 1 lor (Bool.to_int wide lsl 1); offset; strides; tail }
