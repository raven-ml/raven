(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk
module D = Nx_array.Dtype
module P = Nx_kernel.Prog
module Arith = Lower_arith

(* Attention as kernels of its own

   One kernel folds each query row over its keys in tiles, carrying the row's
   running maximum [m], its sum [l] and its accumulator [acc] of weighted
   values (online softmax, Milakov & Gimelshein 2018; FlashAttention-2's
   forward, Dao 2023, Algorithm 1), so that no score outlives its tile and
   nothing of [[lead…; hq; tq; tk]] is stored. Scores are kept in base 2:
   [x·log₂e], whose exponentials are [exp2]. Per tile of keys:

     m'  = max (m, x_j)          the visible scores' maximum
     μ   = m' where finite, else 0
     α   = 2^(m - μ)             the old state's scale
     p_j = 2^(x_j - μ)           0 at a hidden pair
     l   = α l + Σ p_j
     acc = α acc + Σ κ_j p_j v_j   κ_j the program's output 2 (0 drops)

   and at the end [o = acc / l + 0] and [lse = (m + log₂ l) ln 2],
   [o = +0] and [lse = -∞] where [l = 0]. A row's rows of a workgroup are
   its query rows and its group's heads, the heads fastest, so that a tile
   of keys serves each head of a group ([grouped]).

   A pair is visible where its key is in the row's [[start, length)], its page's
   table entry is in range, and the program's output 0 holds. A row's loop
   starts at the tile holding its start. A tile whose pairs the bounds and the
   program hide is skipped ([guard]); a tile whose pairs the program shows all
   runs without evaluating it ([skipping]). The page table decides no skip: a
   tile's body reads it as it copies the tile's rows. *)

(* Problems *)

(* A paged call's pools and table: [rows], the table's rows [n] where it is read
   by rows, row [rows[b]] for lead index [b]. *)
type pages = { pages : int; page : int; max_pages : int; rows : int option }

(* A capture of the pair program, read at a pair through the strides of its
   own extents: [0] along an axis it broadcasts on. *)
type load = { dt : D.any; strides : int array }

type t = {
  lead : int array;
  hq : int;
  hk : int;
  tq : int;
  tk : int;
  dk : int;
  dv : int;
  paged : pages option;
  lengths : bool;
  starts : bool;
  prog : P.t;
  scale : float;
  vt : D.any;  (** [q]'s, [k]'s and [v]'s. *)
  acc : D.any;
  out : D.any;
  loads : load array;
  classes : P.t option;
      (** The ranges of the program's output 0 over a tile's pairs
          ({!Nx_kernel.Prog.ranges}), unless it is a constant. *)
}

let numel = Array.fold_left ( * ) 1
let rec log2 n = if n <= 1 then 0 else 1 + log2 (n / 2)
let ceil_div a b = (a + b - 1) / b
let pow2 i = 1 lsl i
let groups a = if a.hk = 0 then 1 else a.hq / a.hk

(* The rows of a group of heads: its query rows times its heads. *)
let grouped a = a.tq * groups a

(* Builder *)

let int = Ops.O.int
let ld buf i = Ops.load (Ops.index buf [ i ]) []
let st buf i v = Ops.store (Ops.index buf [ i ]) v

(* [ld_gated buf i c] is [buf]'s element [i] where [c] holds and [0]
   elsewhere, where it reads nothing. *)
let ld_gated buf i c = Ops.load (Ops.index buf [ Ops.where c i Ops.invalid ]) []
let range ty bound id = Ops.range ~axis_type:ty bound [ id ]
let weak u = Ops.cast u Weak_int
let ( &&: ) = Ops.bitwise_and
let fl dt x = Ops.float ~dtype:dt x
let i64 u = Ops.cast u Int64

(* [guard ~outer id c body] runs [body inside] where [c] holds, [c] the
   same for every thread of a workgroup: a loop of [c]'s trips, [0] or [1]
   ({!Tolk.Op.Range}). [inside buf] is [buf] read or written in it, within
   the guard [outer] reads it through: every buffer the body touches is read
   through [inside], so that no effect or load of the body runs outside the
   loop, where a skipped tile would run it. *)
let guard ?(outer = Fun.id) id c body =
  let g = range Loop (Sym (weak c)) id in
  let inside buf = Ops.after (outer buf) [ g ] in
  Ops.end_ (body inside) [ g ]

(* The rows a thread holds: one, or on the host [n] rows of a workgroup in
   the lanes of a vector ({!simt}), the row of lane [lane], a range of [n]
   lanes ({!Ops.Axis_type.Upcast}), at element [i · n + lane] of registers
   of [i] elements a row. *)
type lanes = { n : int; lane : Ops.t }

let own = { n = 1; lane = int 0 }
let el ls i =
  if ls.n = 1 then int i else Ops.O.(int Stdlib.(i * ls.n) + ls.lane)

(* [reg slot n dt v ~at] is registers of [n] elements of [dt] and the stores
   that set each to [v] at each step of the ranges [at]: a row's, so that a
   thread running several rows starts each anew. *)
let reg ?(lanes = own) slot n dt v ~at =
  let r = Shape.placeholder ~slot ~addrspace:Reg [ max 1 (n * lanes.n) ] dt in
  let here = Ops.after r at in
  (r, Ops.group (List.init n (fun i -> st here (el lanes i) v)))

(* Slots of the kernels' own buffers, after their arguments'. *)
let slot_m = 100
let slot_l = 101
let slot_s = 102
let slot_vote = 108
let slot_seen = 109
let slot_votes = 116

(* The range id of the loop over a vote's warps ({!vote}). *)
let id_votes = 250

(* Arguments

   A kernel takes, in slot order: [o], [lse], for the SIMT kernel [sum] (its
   rows' accumulators, at the slots {!simt} gives them), then [q], [k], [v], the
   page table and its rows, the lengths, the starts and the captures where
   given. *)

type args = {
  o : Ops.t;
  lse : Ops.t;
  sum : Ops.t option;
  q : Ops.t;
  k : Ops.t;
  v : Ops.t;
  table : Ops.t option;
  rows : Ops.t option;
  len : Ops.t option;
  start : Ops.t option;
  caps : Ops.t array;
}

(* The head of [rest] where [present], and what follows it. *)
let next present rest =
  match rest with x :: rest when present -> (Some x, rest) | _ -> (None, rest)

let args ~scratch a xs =
  let o, lse, sum, rest =
    match (scratch, xs) with
    | true, o :: lse :: sum :: rest -> (o, lse, Some sum, rest)
    | false, o :: lse :: rest -> (o, lse, None, rest)
    | _ -> invalid_arg "Lower_attention: arguments"
  in
  match rest with
  | q :: k :: v :: rest ->
      let table, rest = next (Option.is_some a.paged) rest in
      let by_rows =
        match a.paged with Some { rows = Some _; _ } -> true | _ -> false
      in
      let rows, rest = next by_rows rest in
      let len, rest = next a.lengths rest in
      let start, rest = next a.starts rest in
      {
        o;
        lse;
        sum;
        q;
        k;
        v;
        table;
        rows;
        len;
        start;
        caps = Array.of_list rest;
      }
  | _ -> invalid_arg "Lower_attention: arguments"

(* Rows, keys and pairs *)

(* Row [r] of the rows of key head [kh] of lead index [b]: whether it is one,
   its query [t] and head [h], and its index among [o]'s rows. *)
type row = { live : Ops.t; t : Ops.t; h : Ops.t; index : Ops.t }

let row_at a ~b ~kh r =
  let open Ops.O in
  let g = groups a in
  let t = r // int g and h = (kh * int g) + (r % int g) in
  {
    live = r < int (grouped a);
    t;
    h;
    index = (((b * int a.hq) + h) * int a.tq) + t;
  }

(* The keys lead index [b]'s rows read: its length, within [0, tk]. *)
let length a x b =
  match x.len with
  | None -> int a.tk
  | Some lens -> Ops.maximum (int 0) (Ops.minimum (weak (ld lens b)) (int a.tk))

(* The keys lead index [b]'s rows read, [[start, len)]: its start within [0,
   tk], clamped in int64 so that no start wraps, and its length. Without starts
   there is no start, and no key is compared with one, so that the kernels are
   those of a call that has no starts. *)
type span = { start : Ops.t option; len : Ops.t }

let span a (x : args) b =
  let start =
    Option.map
      (fun starts ->
        let s = ld starts b in
        let i64 n = Ops.int ~dtype:Int64 n in
        weak (Ops.maximum (i64 0) (Ops.minimum s (i64 a.tk))))
      x.start
  in
  { start; len = length a x b }

(* Whether [key] is within [sp]. *)
let holds sp key =
  let before = Ops.O.(key < sp.len) in
  match sp.start with None -> before | Some s -> Ops.O.(s <= key) &&: before

(* Whether key [key] of key head [kh] of lead index [b] is read, where [within]
   holds and its page's entry is in range, and where its row starts in [k]'s and
   [v]'s arrays or pools, in rows. A table read by rows reads row [rows[b]],
   compared with the table's rows in int64 before it scales a stride: a row
   outside them reads no entry and shows no key. *)
let key_at a x ~inside ~b ~kh ~within key =
  let open Ops.O in
  match (a.paged, x.table) with
  | Some p, Some table ->
      let row, within =
        match (p.rows, x.rows) with
        | Some n, Some rows ->
            let r = ld (inside rows) b in
            let i64 n = Ops.int ~dtype:Int64 n in
            let named = Ops.bitwise_and (i64 0 <= r) (r < i64 n) in
            (weak (Ops.where named r (i64 0)), within &&: named)
        | _ -> (b, within)
      in
      let e =
        ld_gated (inside table)
          ((row * int p.max_pages) + (key // int p.page))
          within
      in
      let e = weak e in
      let ok = within &&: (int 0 <= e) &&: (e < int p.pages) in
      (ok, (((e * int a.hk) + kh) * int p.page) + (key % int p.page))
  | _ -> (within, (((b * int a.hk) + kh) * int a.tk) + key)

let ln2e = Float.log2 (Float.exp 1.)

(* The coordinates of the pair of [row] and [key], as the program reads
   them. *)
let pair_coord a ~b ~(row : row) ~key ax =
  let open Ops.O in
  let lead = Array.length a.lead in
  if ax = lead then i64 row.h
  else if ax = Stdlib.(lead + 1) then i64 row.t
  else if ax = Stdlib.(lead + 2) then i64 key
  else
    let inner =
      numel (Array.sub a.lead Stdlib.(ax + 1) Stdlib.(lead - ax - 1))
    in
    i64 ((b // int inner) % int a.lead.(ax))

(* Each load's parts at the pair of coordinates [coord], read from [bufs]
   where [ok]. *)
let caps_at (loads : load array) bufs ~inside ~coord ~ok =
  let open Ops.O in
  Array.mapi
    (fun c (l : load) ->
      let terms =
        Array.mapi
          (fun ax st -> if st = 0 then int 0 else weak (coord ax) * int st)
          l.strides
      in
      let at = Array.fold_left ( + ) (int 0) terms in
      Arith.parts l.dt (ld_gated (inside bufs.(c)) at ok))
    loads

(* The pair of [row] and [key] as the program reads it, its captures read
   where [ok]: its coordinates, the captures' parts and the score [raw],
   scaled, in the accumulator. *)
let operands a x ~inside ~b ~row ~key ~ok raw =
  let coord = pair_coord a ~b ~row ~key in
  let caps = caps_at a.loads x.caps ~inside ~coord ~ok in
  (coord, caps, Ops.mul raw (fl (Arith.dtype a.acc) a.scale))

let outputs a (coord, caps, s) =
  Arith.scalar a.prog ~coord (Array.append [| [ s ] |] caps)

(* Whether the pair of [row] and [key], read where [ok], is visible: [ok]
   and the program's output 0. *)
let visible a x ~inside ~b ~row ~key ~ok =
  let raw = fl (Arith.dtype a.acc) 0. in
  match (outputs a (operands a x ~inside ~b ~row ~key ~ok raw)).(0) with
  | [ v ] -> ok &&: Ops.ne v (Ops.const ~dtype:(Ops.dtype v) (`Int Bigint.zero))
  | _ -> invalid_arg "Lower_attention: a mask of parts"

(* The base-2 score of the program's outputs [outs] at a pair, [-∞] where
   it is not [seen]. *)
let base2 a ~seen outs =
  let acc = Arith.dtype a.acc in
  Ops.where seen
    (Ops.mul (List.hd outs.(1)) (fl acc ln2e))
    (fl acc Float.neg_infinity)

(* Whether a pair is kept: the program's output 2 at [outs]. A hidden pair's
   weight is [0] whatever it says. *)
let kept outs =
  match outs.(2) with
  | [ k ] -> Ops.ne k (Ops.const ~dtype:(Ops.dtype k) (`Int Bigint.zero))
  | _ -> invalid_arg "Lower_attention: a keep of parts"

(* The weight [p] of a pair where it is [kept], [0] elsewhere: the value
   product's operand past the row's sum. *)
let dropped acc ~kept p = Ops.where kept p (fl acc 0.)

(* The base-2 score of the pair of [row] and [key] of raw score [raw], [-∞]
   where it is not [seen], and whether it is kept, its captures read where
   [reads], [seen] by default: the program's output 0 is not evaluated. *)
let score ?reads a x ~inside ~b ~row ~key ~seen raw =
  let reads = Option.value reads ~default:seen in
  let outs = outputs a (operands a x ~inside ~b ~row ~key ~ok:reads raw) in
  (base2 a ~seen outs, kept outs)

(* The first range id of the tile classes' reduces over a capture's
   queries, two a capture, past the kernels' own ids. *)
let slot_cap_range = 300

(* An integer dtype of whole bytes, whose order a bitwise not reverses. *)
let integer (D.Any dt) =
  (D.is D.Signed dt || D.is D.Unsigned dt) && D.bits dt >= 8

(* Tile classes

   A tile of rows [r0] to [r1] and keys [k0] to [k1] is classed by the ranges
   of the program's output 0 over the box of its pairs: the lead index, the
   heads of the rows' group, the rows' queries, the keys, each capture that
   varies along lead axes alone at its value there, an integer capture that
   also varies along the queries over its elements of the tile's rows, and
   any other capture over its dtype's whole range. Where output 0 is false
   at every pair the tile is hidden; where true, every pair the length and
   the table show is visible. *)

let classes_of (p : P.t) rank =
  match Iarray.get p.nodes (Iarray.get p.outs 0) with
  | Const _ -> None
  | _ -> Some (P.ranges ~axes:rank ~outs:[| 0 |] p)

let bounds (D.Any dt) =
  if D.is D.Float dt || D.is D.Complex dt then
    let z = Arith.fill dt (D.zero dt) in
    (z, z)
  else (Arith.fill dt (D.min_value dt), Arith.fill dt (D.max_value dt))

(* [(hidden, shown)] of a tile, or [None] for a constant output 0. *)
let classes a x ~inside ~b ~kh ~rows:(r0, r1) ~keys:(k0, k1) =
  match a.classes with
  | None -> None
  | Some rp ->
      let open Ops.O in
      let lead = Array.length a.lead in
      let g = groups a in
      let consts d cs = List.map (fun c -> Ops.const ~dtype:(Arith.dtype d) c) cs in
      let score = fl (Arith.dtype a.acc) 0. in
      let caps =
        Array.mapi
          (fun c (l : load) ->
            let st ax = l.strides.(Stdlib.(lead + ax)) in
            let at = Array.fold_left ( + ) (int 0)
                (Array.mapi
                   (fun ax st ->
                     if Stdlib.(ax >= lead || st = 0) then int 0
                     else
                       let inner =
                         numel (Array.sub a.lead Stdlib.(ax + 1) Stdlib.(lead - ax - 1))
                       in
                       (b // int inner) % int a.lead.(ax) * int st)
                   l.strides)
            in
            if Stdlib.(st 0 = 0 && st 1 = 0 && st 2 = 0) then
              let v = Arith.parts l.dt (ld (inside x.caps.(c)) at) in
              [ v; v ]
            else if Stdlib.(st 0 = 0 && st 2 = 0) && integer l.dt then
              (* Its least and greatest over the tile's queries, each a
                 reduce over their rows: a bitwise not reverses an integer
                 order, so the least is the not of the nots' greatest. *)
              let t0 = r0 // int g in
              let n = (r1 // int g) - t0 + int 1 in
              let not u =
                Ops.bitwise_xor u
                  (Ops.const ~dtype:(Ops.dtype u) (`Int Bigint.minus_one))
              in
              let greatest id f =
                let t = range Loop (Sym n) id in
                let v = ld (inside x.caps.(c)) (at + ((t0 + t) * int (st 1))) in
                Ops.reduce (f v) Max [ t ]
              in
              let id = Stdlib.(slot_cap_range + (2 * c)) in
              [
                [ not (greatest id not) ];
                [ greatest Stdlib.(id + 1) Fun.id ];
              ]
            else
              let lo, hi = bounds l.dt in
              [ consts l.dt lo; consts l.dt hi ])
          a.loads
      in
      let ops = Array.concat ([ [| [ score ]; [ score ] |] ] @ Array.to_list (Array.map Array.of_list caps)) in
      let coord lo hi = [| [ i64 lo ]; [ i64 hi ] |] in
      let coords =
        Array.concat
          (List.init lead (fun ax ->
               let inner =
                 numel (Array.sub a.lead Stdlib.(ax + 1) Stdlib.(lead - ax - 1))
               in
               let c = (b // int inner) % int a.lead.(ax) in
               coord c c)
          @ [
              coord (kh * int g) ((kh * int g) + int Stdlib.(g - 1));
              coord (r0 // int g) (r1 // int g);
              coord k0 k1;
            ])
      in
      let outs = Arith.scalar rp ~coord:(fun _ -> assert false) (Array.append ops coords) in
      let truth = function
        | [ v ] -> Ops.ne v (Ops.const ~dtype:(Ops.dtype v) (`Int Bigint.zero))
        | _ -> invalid_arg "Lower_attention: a class of parts"
      in
      Some (Ops.logical_not (truth outs.(1)), truth outs.(0))

(* [vote ~inside ~over seen] is whether a pair of [seen], a thread's, is visible
   to some thread of the ranges [over], each with its count, [[]] for the thread
   alone, read inside the guard of a tile of unknown class. tolk stages a reduce
   through workgroup memory, a cell a thread, which each thread then reads
   whole: over [[warp; lane]] every thread's cell, 256 a thread at 8 CUDA warps.
   So the warps' vote reduces over the lanes, then the first lane of each warp
   stores its warp's in a cell of its own, which each thread reads: 40 cells at
   8 CUDA warps. *)
let vote ~inside ~over seen =
  let any = inside (Array.fold_left Ops.bitwise_or (Ops.O.bool false) seen) in
  let zero = Ops.int ~dtype:Int32 0 in
  match over with
  | [] -> any
  | [ (warp, warps); (lane, _) ] ->
      let mine = Ops.reduce (Ops.cast any Int32) Max [ lane ] in
      let cells =
        Shape.placeholder ~slot:slot_votes ~addrspace:Local [ warps ] Int32
      in
      let first = Ops.eq lane (int 0) in
      let put =
        Ops.store
          (Ops.index (inside cells) [ Ops.where first warp Ops.invalid ])
          mine
      in
      let w = range Loop (Int warps) id_votes in
      let all =
        Ops.reduce (ld (Ops.after (inside cells) [ put ]) w) Max [ w ]
      in
      Ops.ne all zero
  | _ ->
      let all = Ops.reduce (Ops.cast any Int32) Max (List.map fst over) in
      Ops.ne all zero

(* The range id of the guard of a tile's mask, past each kernel's own. *)
let id_mask = 11

(* [carried ~inside ~at ~shown ~read ~mask n] is the visibility of a thread's
   [n] pairs, carried in a register set at each step of the ranges [at]: [read],
   whether each pair is within its row's span, overwritten with [mask inside],
   each pair's mask, under a guard on [not shown] that a workgroup takes as
   one. *)
let carried ~lanes ~inside ~at ~shown ~read ~mask n =
  (* Rows in lanes carry int32s: tolk merges no boolean registers into
     vectors. *)
  let dt = if lanes.n = 1 then Dtype.Bool else Dtype.Int32 in
  let r =
    Shape.placeholder ~slot:slot_seen ~addrspace:Reg [ max 1 (n * lanes.n) ] dt
  in
  let put v = if lanes.n = 1 then v else Ops.cast v Int32 in
  let set_all r vs =
    Ops.group
      (Array.to_list (Array.mapi (fun i v -> st r (el lanes i) (put v)) vs))
  in
  let reads = set_all (inside (Ops.after r at)) read in
  let masked =
    guard ~outer:inside id_mask (Ops.logical_not shown) (fun inside ->
        set_all (inside (Ops.after r [ reads ])) (mask inside))
  in
  let seen = inside (Ops.after r [ reads; masked ]) in
  let get v = if lanes.n = 1 then v else Ops.ne v (Ops.int ~dtype:Int32 0) in
  Array.init n (fun i -> get (ld seen (el lanes i)))

(* Whether the program's output 0 reads a capture. A guard holds back only
   loads: a mask of the pair's coordinates alone is integer arithmetic on
   ranges, which the kernel computes ahead of any guard around it, so it
   gains nothing from one and would hold its values across the tile. *)
let reads_capture (p : P.t) =
  let reads = Array.make (Iarray.length p.nodes) false in
  Iarray.iteri
    (fun i (n : P.node) ->
      reads.(i) <-
        (match n with
        | In j -> j > 0
        | Coord _ | Const _ -> false
        | Op1 (_, _, j) -> reads.(j)
        | Op2 (_, j, k) -> reads.(j) || reads.(k)
        | Op3 (_, j, k, l) -> reads.(j) || reads.(k) || reads.(l)))
    p.nodes;
  reads.(Iarray.get p.outs 0)

(* [skipping a x ~at ~b ~kh ~span ~rows ~keys ~over ~ids pairs body] is [body
   inside seen] in guards that skip a tile its classes hide, and a tile of
   unknown class where the span and the mask show no pair of the threads of the
   ranges [over]. [pairs] are a thread's [(row, key)] in the tile, and
   [seen.(i)] whether the span and the mask show pair [i]; the body ands it with
   the pair's table entry, which it reads with the tile's rows. A mask that
   reads a capture runs only in a tile of unknown class: in a tile its classes
   show, a pair is shown where its key is within the span. The vote is carried
   out of its guard in a register set at each step of the ranges [at]. *)
let skipping ?(lanes = own) a x ~at ~b ~kh ~span:sp ~rows ~keys ~over
    ~ids:(id0, id1, id2) pairs body =
  let read =
    Array.map (fun ((row : row), key) -> row.live &&: holds sp key) pairs
  in
  let mask inside =
    Array.map2
      (fun (row, key) ok -> visible a x ~inside ~b ~row ~key ~ok)
      pairs read
  in
  match classes a x ~inside:Fun.id ~b ~kh ~rows ~keys with
  | None -> guard id0 (Ops.O.bool true) (fun inside -> body inside (mask inside))
  | Some (hidden, shown) ->
      guard id0 (Ops.logical_not hidden) (fun inside ->
          let r = Shape.placeholder ~slot:slot_vote ~addrspace:Reg [ 1 ] Bool in
          let set = st (inside (Ops.after r at)) (int 0) shown in
          let voted =
            guard ~outer:inside id1 (Ops.logical_not shown) (fun inside ->
                st (inside (Ops.after r [ set ])) (int 0) (vote ~inside ~over (mask inside)))
          in
          let run = ld (Ops.after r [ set; voted ]) (int 0) in
          guard ~outer:inside id2 run (fun inside ->
              if not (reads_capture a.prog) then body inside (mask inside)
              else
                body inside
                  (carried ~lanes ~inside ~at ~shown ~read ~mask
                     (Array.length pairs))))

(* Whether {!classes} leaves a pair of the tile of [rows] and [keys] to see. *)
let shows a x ~b ~kh ~rows ~keys =
  match classes a x ~inside:Fun.id ~b ~kh ~rows ~keys with
  | None -> Ops.O.bool true
  | Some (hidden, _) -> Ops.logical_not hidden

(* The state [(m', α, p)] of a tile of base-2 scores [x2] over a row's old
   maximum [m]. *)
let softmax acc m x2 =
  let m' = Array.fold_left Ops.maximum m x2 in
  let ninf = fl acc Float.neg_infinity in
  let mu = Ops.where (Ops.eq m' ninf) (fl acc 0.) m' in
  (m', Ops.exp2 (Ops.sub m mu), Array.map (fun x -> Ops.exp2 (Ops.sub x mu)) x2)

(* A row's [lse] and [o]'s element of accumulator [v] over its sum [l],
   [v / l + 0]. The [+0] makes [+0] the [-0] that [α acc] leaves of a
   negative [acc] where [α] underflows, which products of [-0] values keep:
   a sum of zeros is [+0] (nx.mli). It leaves every other value, NaN
   included, as it was, and tolk folds a float [x + 0] only for [-0]. *)
let lse_of acc ~m ~l =
  let empty = Ops.eq l (fl acc 0.) in
  let ln2 = fl acc (Float.log 2.) in
  Ops.where empty (fl acc Float.neg_infinity)
    (Ops.mul (Ops.add m (Ops.log2 l)) ln2)

let o_of acc ~l v =
  Ops.where (Ops.eq l (fl acc 0.)) (fl acc 0.)
    (Ops.add (Ops.alu v Op.Fdiv [ l ]) (fl acc 0.))

(* Launch order

   A launch starts its workgroups in order, its last range the fastest. Groups
   of unequal work start longest first, so that it ends on short ones: a causal
   mask shows the last rows the most keys, and the first keys the most rows, in
   every head. So a batch row's tiles are a slower range than its heads, rows'
   from the last and keys' from the first. The batch rows are the slowest: with
   every batch row's heads side by side, a head's tiles find its keys gone from
   the L2 cache once the batch's pass it, and read them from memory again. On
   the host a core takes a block of the rows, and runs a head's together, whose
   keys stay in its cache. *)

(* [groups ~local a tiles] is a workgroup's batch row, tile of its head's
   [tiles], and key head, and its ranges. *)
let groups ~local a tiles =
  let open Ops.O in
  let lead = numel a.lead in
  if local then
    let g = range Global (Int Stdlib.(lead * tiles)) 0 in
    let kh = range Global (Int a.hk) 1 in
    (g // int tiles, g % int tiles, kh, [ g; kh ])
  else
    let h = range Weak (Int Stdlib.(lead * a.hk)) 0 in
    let g = range Weak (Int tiles) 1 in
    (h // int a.hk, g, h % int a.hk, [ h; g ])

(* Key splits

   A launch of few workgroups splits each row's keys into [splits] runs of
   tiles, each a workgroup's, which store their state [(m, l, acc)]
   unnormalised: [parts] holds a row's [m] and [l] of run [s] at
   [2 (r · splits + s)] and [+ 1], [sums] its [acc] at
   [(r · splits + s) · dv]. {!combine} folds the runs in order
   (Flash-Decoding, Dao et al. 2023). *)

(* The tiles of run [gs] of [splits], of [tk] keys in tiles of [bk], of a row of
   span [sp]: its first tile and its count. Runs are sized by [tk] whatever the
   span, so that a call whose starts are all [0] splits as one without starts; a
   run's tiles are those of its share that the span reaches, from the tile
   holding the start. *)
let run_tiles ~tk ~bk ~splits ~gs sp =
  let open Ops.O in
  let per = ceil_div (ceil_div tk bk) splits in
  let tiles = (sp.len + int Stdlib.(bk - 1)) // int bk in
  let from = Option.map (fun s -> s // int bk) sp.start in
  match (gs, from) with
  | None, None -> (int 0, tiles)
  | None, Some f -> (f, Ops.maximum (int 0) (tiles - f))
  | Some gs, None ->
      let first = gs * int per in
      (first, Ops.maximum (int 0) (Ops.minimum (tiles - first) (int per)))
  | Some gs, Some f ->
      let share = gs * int per in
      let first = Ops.maximum share f in
      let last = Ops.minimum tiles (share + int per) in
      (first, Ops.maximum (int 0) (last - first))

(* The SIMT kernel

   A workgroup holds [simt_rows] rows of a group of heads, one a thread, or
   a SIMD group's threads' worth for fewer rows ([rows_of]), and takes tiles
   of [simt_keys] keys, whose scores stay in registers. On the host a
   workgroup is one thread: where a group's rows fill a vector, its rows are
   the vector's lanes, so that each value of a row is a vector of the
   workgroup's rows and each element of a tile's keys and values is read
   once for them all, in tiles of [host_keys]; otherwise it holds one row,
   whose accumulator's columns are adjacent and added a vector at a time
   ({!simt_shape}). *)

let simt_rows = 64

(* The rows a SIMT workgroup holds for [a] on [r]: [simt_rows], or one SIMD
   group's threads ({!Tolk.Renderer.t.simd_threads}) for fewer rows, a decode
   step's one query a head, whose other threads would hold no row. *)
let rows_of (r : Renderer.t) a =
  if grouped a <= r.simd_threads then r.simd_threads else simt_rows

let simt_keys = 32

(* The keys of a tile of rows in lanes: its scores are 16 vectors of rows,
   of which AVX2's 16 registers spill 3 a dimension where 32 keys spilled
   19, and a tile finer by half skips more of the pairs a packed row's mask
   hides. On fudge, TESSERA's packed rows of 256 keys at 110 dimensions took
   2.03 ms so and 2.63 ms in tiles of 32. *)
let host_keys = 16

(* On a GPU the values' columns a SIMT thread adds at a time, 4, as are the
   dimensions of a score, so that a thread's loads of a row are 4 elements
   wide; on the host the accumulator's elements one of its vector registers
   holds: a SIMT thread's rows in lanes, or the columns a thread of one row
   and the host's combine kernel add at a time. Each sum keeps its order at
   any width. On fudge's RTX 5000 Ada, 4 heads of 4096 batches of 64 rows of 64
   float32 dimensions took 3.05 ms so, and 5.27 ms a dimension and a column
   at a time, where more rows in flight missed the L1 cache on their
   loads. *)
let simt_width (r : Renderer.t) a =
  if r.has_local then 4
  else
    match r.registers with
    | Some { bytes; _ } -> max 1 (bytes / Dtype.itemsize (Arith.dtype a.acc))
    | None -> 1

(* [simt_shape ~local r a] is [(bq, bk, width)] of {!simt} on [r]: a
   workgroup's rows, its tiles' keys and the values' columns a thread adds
   at a time. On a GPU [rows_of] rows, a thread each, tiles of [simt_keys]
   and [simt_width] columns. On the host, where a group's rows fill a vector
   of the accumulator, [simt_width] rows in its lanes, tiles of [host_keys]
   and a column at a time; otherwise, as a decode step's few rows, one row a
   thread, tiles of [simt_keys] and [simt_width] columns: in lanes most
   lanes would hold no row, and a step of 12 heads of one query row and
   1000 keys of 64 dimensions took 3.1 times as long on fudge. A tile holds
   no more keys than the call has: its keys are unrolled, so each key past
   them would cost the kernel its code and, as a hidden pair, its work. *)
let simt_shape ~local (r : Renderer.t) a =
  let w = simt_width r a in
  let bq, bk, width =
    if local then (rows_of r a, simt_keys, w)
    else if w > 1 && grouped a >= w then (w, host_keys, 1)
    else (1, simt_keys, w)
  in
  (bq, min bk a.tk, width)

let simt ~local ~bq ~bk ~width ~splits a xs =
  let x = args ~scratch:true a xs in
  let sum = Option.get x.sum in
  let acc = Arith.dtype a.acc in
  let gr = grouped a in
  (* On the host a workgroup of several rows holds them in a vector's lanes. *)
  let in_lanes = (not local) && bq > 1 in
  let tiles_q = (gr + bq - 1) / bq in
  let rows = numel a.lead * a.hq * a.tq in
  let open Ops.O in
  (* The host's outer loops are its threads' ([Weak]). *)
  let outer = if local then Ops.Axis_type.Global else Weak in
  let b, gtr, kh, group = groups ~local a tiles_q in
  let gt = int Stdlib.(tiles_q - 1) - gtr in
  let l =
    if local then range Local (Int bq) 2
    else if in_lanes then range Upcast (Int bq) 2
    else int 0
  in
  let gs = if Stdlib.(splits > 1) then Some (range outer (Int splits) 9) else None in
  let r = (gt * int bq) + l in
  (* In lanes, a lane past the last row computes the last row, whose tiles
     its workgroup takes anyway, and stores nothing: so every read of a tile
     but a row's own is the same for each lane, and none needs a gate of its
     own. *)
  let lanes = if in_lanes then { n = bq; lane = l } else own in
  let row =
    if in_lanes then
      let last = Ops.minimum r (int Stdlib.(gr - 1)) in
      { (row_at a ~b ~kh last) with live = bool true }
    else row_at a ~b ~kh r
  in
  let live = row.live in
  (* Where a row's [o] and [lse] are stored. *)
  let stored = if in_lanes then r < int gr else live in
  let sp = span a x b in
  let first, tiles = run_tiles ~tk:a.tk ~bk ~splits ~gs sp in
  let jr = range Loop (Sym tiles) 3 in
  let j = first + jr in
  let at =
    group @ (if local || in_lanes then [ l ] else []) @ Option.to_list gs
  in
  (* A row's place among the rows of every run. *)
  let part = (row.index * int splits) + Option.value gs ~default:(int 0) in
  let rows = Stdlib.(rows * splits) in
  let m, m_init = reg ~lanes slot_m 1 acc (fl acc Float.neg_infinity) ~at in
  let ls, l_init = reg ~lanes slot_l 1 acc (fl acc 0.) ~at in
  let m_j = Ops.after m [ m_init; jr ] and l_j = Ops.after ls [ l_init; jr ] in
  (* A row's accumulators: on a GPU value [c] of row [r] at [c · rows + r],
     so that a workgroup's threads touch adjacent elements; in lanes the
     thread's own, value [c] of lane [l] of its workgroup [w] (of heads, rows
     and runs) at [(w · dv + c) · bq + l], so that a column of its rows is a
     vector, which a lane past the last row writes too; on the host one row a
     thread, its values adjacent, so that a run of columns is a vector. *)
  let slot c =
    if local then (c * int rows) + part
    else if in_lanes then
      let g = Option.value gs ~default:(int 0) in
      let head = (b * int a.hk) + kh in
      let w = (((head * int tiles_q) + gtr) * int splits) + g in
      (((w * int a.dv) + c) * int bq) + l
    else (part * int a.dv) + c
  in
  (* [columns id f] is [f c] at each value column [c], a loop of range id
     [id]. *)
  let columns id f =
    if Stdlib.(a.dv = 0) then []
    else
      let c = range Loop (Int a.dv) id in
      [ Ops.end_ (f c) [ c ] ]
  in
  (* The accumulator starts at zero: the rows' values, before the loop. *)
  let sum0 =
    columns 12 (fun c ->
        Ops.store
          (Ops.index sum [ Ops.where live (slot c) Ops.invalid ])
          (fl acc 0.))
  in
  let sum_j = Ops.after sum (sum0 @ [ jr ]) in
  let key i = (j * int bk) + int i in
  let body inside seen =
    let keys =
      Array.init bk (fun i ->
          key_at a x ~inside ~b ~kh ~within:(live &&: holds sp (key i)) (key i))
    in
    let qs = inside x.q and ks = inside x.k and vs = inside x.v in
    (* Scores: Σ_d q_d k_d in the accumulator, each product widened, on a GPU
       [width] dimensions at a time. *)
    let s =
      Shape.placeholder ~slot:slot_s ~addrspace:Reg
        [ Stdlib.(bk * lanes.n) ]
        acc
    in
    let here = inside (Ops.after s (jr :: at)) in
    let s_init =
      Ops.group (List.init bk (fun i -> st here (el lanes i) (fl acc 0.)))
    in
    let s =
      if a.dk = 0 then Ops.after s [ s_init ]
      else
        let sw = if local then width else 1 in
        let dg = range Loop (Int (ceil_div a.dk sw)) 4 in
        let s_d = Ops.after s [ s_init; dg ] in
        (* The step's dimensions, each product added in turn. *)
        let ds = List.init sw (fun e -> (dg * int sw) + int e) in
        let qds =
          List.map
            (fun d ->
              let ok = live &&: (d < int a.dk) in
              Ops.cast (ld_gated qs ((row.index * int a.dk) + d) ok) acc)
            ds
        in
        let s_end =
          Ops.end_
            (Ops.group
               (List.init bk (fun i ->
                    let ok, at = keys.(i) in
                    let kd d =
                      let ok = ok &&: (d < int a.dk) in
                      Ops.cast (ld_gated ks ((at * int a.dk) + d) ok) acc
                    in
                    let add s d qd = s + (qd * kd d) in
                    let s0 = ld s_d (el lanes i) in
                    st s_d (el lanes i) (List.fold_left2 add s0 ds qds))))
            [ dg ]
        in
        Ops.after s [ s_end ]
    in
    let x2 =
      Array.init bk (fun i ->
          let seen =
            match a.paged with None -> seen.(i) | Some _ -> seen.(i) &&: fst keys.(i)
          in
          let reads = if in_lanes then Some (fst keys.(i)) else None in
          score ?reads a x ~inside ~b ~row ~key:(key i) ~seen
            (ld s (el lanes i)))
    in
    let m_old = ld (inside m_j) (el lanes 0)
    and l_old = ld (inside l_j) (el lanes 0) in
    let m_new, alpha, p = softmax acc m_old (Array.map fst x2) in
    let l_new = Array.fold_left ( + ) (l_old * alpha) p in
    let p = Array.map2 (fun p (_, kept) -> dropped acc ~kept p) p x2 in
    (* Values: acc = α acc + Σ p_j v_j, the products added in key order,
       [width] columns at a time: each column's sum is a chain of additions,
       which a vector of columns runs side by side. *)
    let values =
      if a.dv = 0 then []
      else
        let cg = range Loop (Int (ceil_div a.dv width)) 5 in
        let e = if Stdlib.(width = 1) then int 0 else range Upcast (Int width) 10 in
        let sum_c = Ops.after (inside sum_j) [ cg ] in
        let col = (cg * int width) + e in
        let ok_c = live &&: (col < int a.dv) in
        let old = ld_gated sum_c (slot col) ok_c in
        let next =
          Array.fold_left ( + ) (old * alpha)
            (Array.mapi
               (fun i p ->
                 let ok, at = keys.(i) in
                 p
                 * Ops.cast
                     (ld_gated vs ((at * int a.dv) + col) (ok &&: (col < int a.dv)))
                     acc)
               p)
        in
        let ranges = if Stdlib.(width = 1) then [ cg ] else [ e; cg ] in
        [
          Ops.end_
            (Ops.store (Ops.index sum_c [ Ops.where ok_c (slot col) Ops.invalid ]) next)
            ranges;
        ]
    in
    Ops.group
      (values
      @ [
          st (inside m_j) (el lanes 0) m_new;
          st (inside l_j) (el lanes 0) l_new;
        ])
  in
  let row_span =
    (gt * int bq, Ops.minimum ((gt * int bq) + int Stdlib.(bq - 1)) (int Stdlib.(gr - 1)))
  in
  let keys = (key 0, key Stdlib.(bk - 1)) in
  let loop =
    Ops.end_
      (skipping ~lanes a x ~at:(jr :: at) ~b ~kh ~span:sp ~rows:row_span ~keys
         ~over:(if local || in_lanes then [ (l, bq) ] else [])
         ~ids:(6, 7, 8)
         (Array.init bk (fun i -> (row, key i)))
         body)
      [ jr ]
  in
  let m = ld (Ops.after m [ loop ]) (el lanes 0) in
  let lsum = ld (Ops.after ls [ loop ]) (el lanes 0) in
  let sum = Ops.after sum [ loop ] in
  let out = Arith.dtype a.out in
  let at_row i = Ops.where stored i Ops.invalid in
  let stores =
    if Stdlib.(splits > 1) then
      Ops.store (Ops.index x.lse [ at_row (int 2 * part) ]) m
      :: Ops.store (Ops.index x.lse [ at_row ((int 2 * part) + int 1) ]) lsum
      :: columns 13 (fun c ->
             Ops.store
               (Ops.index x.o [ at_row ((part * int a.dv) + c) ])
               (ld_gated sum (slot c) live))
    else
      Ops.store (Ops.index x.lse [ at_row row.index ]) (lse_of acc ~m ~l:lsum)
      :: columns 13 (fun c ->
             let v = o_of acc ~l:lsum (ld_gated sum (slot c) live) in
             Ops.store
               (Ops.index x.o [ at_row ((row.index * int a.dv) + c) ])
               (Ops.cast v out))
  in
  let kernel = Ops.kernel_info ~name:"attention" ~opts_to_apply:[] () in
  Ops.sink ~kernel [ Ops.end_ (Ops.group stores) at ]

(* The kernel of a product unit

   A lane's products run on a unit ({!product_unit}): for a narrow float, on
   a target whose core of that float's products into float32 chains its
   accumulator into its own operand [A] with each row's elements in the same
   lanes ({!Tc.chain}), as CUDA's [m16n8k16] and Apple's, or into [B], as
   RDNA 4's: the kernel then names the transposed core ({!Tc.transpose}),
   whose accumulator chains as [A], and gives the hardware each product's
   operands in the other order; for float32 and float64 on a GPU, on the FFMA
   micro-tile ({!ffma}). A warp holds [M] rows of a group of heads, a
   workgroup [warps] warps and a block of [V]'s columns, and each tile of
   [keys] keys is copied into workgroup memory a chunk of its dimensions at
   a time ({!split}), its rows padded ({!row}). Per tile, a warp's
   scores [S = Q Kᵀ] are the unit's accumulators in registers, carried
   across [K]'s chunks: on a core [Q]'s operands of one chunk are loaded
   once into the lanes, a few registers; on FFMA, whose operands are a
   chunk's dimensions of four rows a lane, the workgroup's rows of [Q] are
   copied beside each chunk of [K], one barrier for both. Each row's
   maximum goes through workgroup memory to the lanes that share the row;
   [P], rounded once to the unit's input dtype, is the [A] operand of [P V],
   from the accumulators it chains from where the core chains, else stored
   into workgroup memory with the block of [V], one barrier for both. The
   block of [V] is copied after the row maximum's barrier, so that its
   operands' loads wait on it rather than live across the softmax.
   Coordinates of each lane's elements are the unit's fragments'
   ({!Tc.frag_coords}). *)

type pick = Mb | Nb | Kb

let picks p (b : Tc.bit) =
  match (p, b) with
  | Mb, M j | Nb, N j | Kb, K j -> Some j
  | _ -> None

(* The coordinate [p] given by the bits [bits] of fragment positions at the
   integer [v]. *)
let ipart p bits v =
  List.fold_left ( + ) 0
    (List.mapi
       (fun i b ->
         match picks p b with
         | Some j when (v lsr i) land 1 = 1 -> 1 lsl j
         | _ -> 0)
       bits)

(* The coordinate [p] of element [e] at [lane] of fragment [f], as a node of
   [lane], and at an integer lane. *)
let coord (f : Tc.fragment) p lane e =
  let terms =
    List.concat
      (List.mapi
         (fun i b ->
           match picks p b with
           | Some j -> [ Ops.O.((lane // int (pow2 i)) % int 2 * int (pow2 j)) ]
           | None -> [])
         f.lanes)
  in
  List.fold_left Ops.add (int (ipart p f.elements e)) terms

let icoord (f : Tc.fragment) p lane e = ipart p f.lanes lane + ipart p f.elements e

let count p bits = List.length (List.filter (fun b -> picks p b <> None) bits)

(* The accumulator and element of [x]'s each element [e] of [y]'s operand [A]
   comes from under the chain [ch], and the key within a step of [y]'s [K]
   of each [K] coordinate. *)
let chained (tc : Tc.t) (ch : Tc.chain) =
  let n, _, k = Tc.dims tc in
  let nbits = count Nb tc.frag_c.elements + count Nb tc.frag_c.lanes in
  let unnamed =
    List.filter
      (fun b -> not (List.mem b ch.k_bits))
      (List.init (count Kb tc.frag_a.elements + count Kb tc.frag_a.lanes) Fun.id)
  in
  (* The key within the step of [K] coordinate [kc]: the accumulator its
     unnamed bits number, then its column. *)
  let key kc =
    let bit i = (kc lsr i) land 1 in
    let col =
      List.fold_left Stdlib.( + ) 0
        (List.mapi (fun i kb -> bit kb lsl i) ch.k_bits)
    in
    let acc =
      List.fold_left Stdlib.( + ) 0 (List.mapi (fun u kb -> bit kb lsl u) unnamed)
    in
    (acc lsl nbits) + col
  in
  let keys = Array.init k key in
  let lanes = Tc.threads tc in
  let elems f = 1 lsl List.length f.Tc.elements in
  let source e =
    let found = ref None in
    for t = 0 to (k / n) - 1 do
      for e' = 0 to elems tc.frag_c - 1 do
        let all = ref true in
        for lane = 0 to lanes - 1 do
          let row = icoord tc.frag_a Mb lane e
          and kc = icoord tc.frag_a Kb lane e in
          let w = keys.(kc) in
          if
            not
              (w lsr nbits = t
              && icoord tc.frag_c Mb lane e' = row
              && icoord tc.frag_c Nb lane e' = w land ((1 lsl nbits) - 1))
          then all := false
        done;
        if !all then found := Some (t, e')
      done
    done;
    match !found with
    | Some te -> te
    | None -> invalid_arg "Lower_attention: a chained operand"
  in
  (Array.init (elems tc.frag_a) source, keys)

(* [key_of keys kc] is the node of the key within a step of [K] coordinate
   [kc], a node: its bits moved as [keys] moves each coordinate's. *)
let key_of keys k kc =
  let open Ops.O in
  let identity = Array.for_all2 ( = ) keys (Array.init k Fun.id) in
  if identity then kc
  else
    let bits = log2 k in
    List.fold_left ( + ) (int 0)
      (List.init bits (fun i ->
           (* Where bit [i] of the coordinate lands in the key. *)
           let dst = log2 keys.(pow2 i) in
           (kc // int (pow2 i)) % int 2 * int (pow2 dst)))

(* A core's fragment facts: its dimensions and lanes, where each element of
   the next product's [A] comes from where its accumulator chains in its own
   lanes ({!chained}), [None] where it does not, the key of each [K]
   coordinate of the next product, and a lane's rows of the accumulator: its
   row bits among the elements number them, its row lanes share them with
   the lanes that differ in a column bit. *)
type facts = {
  n_ : int;
  m_ : int;
  k_ : int;
  lanes : int;
  sources : (int * int) array option;
  keymap : int array;
  tsteps : int;
  ea : int;
  ec : int;
  slot_of : int -> int;
  slots : int;
  first_of : int -> int;
}

let facts (tc : Tc.t) =
  let n_, m_, k_ = Tc.dims tc in
  let sources, keymap =
    match Tc.chain tc tc A with
    | Some ch ->
        let sources, keymap = chained tc ch in
        (Some sources, keymap)
    | None -> (None, Array.init k_ Fun.id)
  in
  let elems (f : Tc.fragment) = 1 lsl List.length f.elements in
  let ec = elems tc.frag_c in
  let slot_of e =
    List.fold_left ( + ) 0
      (List.mapi
         (fun i b ->
           match b with
           | Tc.M _ when (e lsr i) land 1 = 1 ->
               1 lsl count Mb (List.filteri (fun j _ -> j < i) tc.frag_c.elements)
           | _ -> 0)
         tc.frag_c.elements)
  in
  let first_of s =
    Option.get (List.find_opt (fun e -> slot_of e = s) (List.init ec Fun.id))
  in
  {
    n_;
    m_;
    k_;
    lanes = Tc.threads tc;
    sources;
    keymap;
    tsteps = k_ / n_;
    ea = elems tc.frag_a;
    ec;
    slot_of;
    slots = 1 lsl count Mb tc.frag_c.elements;
    first_of;
  }

(* A lane's pairs in a tile: [pair nt e] for element [e] of its
   accumulator of each of [tiles] tiles of [N], [ec] elements each. *)
let lane_pairs ~tiles ~ec pair =
  Array.init (tiles * ec) (fun i -> pair (i / ec) (i mod ec))

(* Slots of the tensor-core kernel's buffers. *)
let slot_acc = 103
let slot_ks = 104
let slot_vs = 105
let slot_red = 106
let slot_sum = 107
let slot_checks = 110
let slot_dp = 111
let slot_p = 112
let slot_rbar = 113
let slot_qrows = 114
let slot_orows = 115

(* [stage ?row0 ~tid ~threads ~n ~at src dst ~width ~first ~cols] copies [n]
   rows of [src], row [i] where [at ~within i] gives [(ok, start)], of
   [width] elements, the [cols] from [first] on, into [dst]'s rows of
   [stride cols] elements ({!row}) from row [row0] on, [0] by default, eight
   elements a thread at a time; elements past the source's row, or of a row
   not [ok], are zeros, and nothing is written past the row's padding, which
   may end before a thread's eight. The columns past [cols] read nothing,
   which saves loads: their zeros land in the padding, which no product
   reads. *)
let stage ?(row0 = int 0) ~tid ~threads ~n ~at ~stride src dst ~width ~first
    ~cols =
  let open Ops.O in
  let per = ceil_div cols 8 in
  let total = Stdlib.(n * per) in
  List.concat
    (List.init (ceil_div total threads) (fun i ->
         let cid = tid + int Stdlib.(i * threads) in
         let inside_tile = cid < int total in
         let rl = cid // int per and c0 = cid % int per * int 8 in
         let ok, start = at ~within:inside_tile rl in
         List.init 8 (fun e ->
             let col = c0 + int e in
             let src_col = first + col in
             let v =
               ld_gated src ((start * int width) + src_col)
                 (ok &&: (col < int cols) &&: (src_col < int width))
             in
             Ops.store
               (Ops.index dst
                  [
                    Ops.where
                      (inside_tile &&: (col < int (stride cols)))
                      (((row0 + rl) * int (stride cols)) + col)
                      Ops.invalid;
                  ])
               v)))

(* A lane's product unit: a core's fragment facts, the core as the kernel
   names it, how a step multiplies, and the lane. A step runs on the
   hardware's core ({!Ops.wmma}), which takes the operands in the other order
   where [transposed]: [Dᵀ = Bᵀ Aᵀ + Cᵀ] holds each lane's elements where the
   core's fragments place them; or on an FFMA micro-tile ({!ffma}), one fused
   multiply-add an element of [C] and a coordinate of [K], in [K]'s order. *)
type mul = Wmma of { transposed : bool } | Fma

type product_unit = { f : facts; tc : Tc.t; mul : mul; lane : Ops.t }

(* [row mul dt w] is the elements of a staged row of [w] elements of [dt] in
   workgroup memory for a unit that multiplies by [mul]: on a core [w] and 8
   more, 16 bytes of a 16-bit float; on FFMA [w] and the least of 16 or 32
   bytes that leaves the row an odd number of 16-byte units, so that 8 rows
   read at one column, each a lane's, take 8 distinct banks of 4 bytes, or
   groups of 4 banks of a vector of 16 bytes. *)
let row mul dt w =
  match mul with
  | Wmma _ -> w + 8
  | Fma ->
      let size = Dtype.itemsize dt in
      let units = ceil_div (w * size) 16 in
      ((units + if units mod 2 = 0 then 1 else 2) * 16) / size

let wmma (tc : Tc.t) ~transposed a b ~acc =
  let n, m, k = Tc.dims tc and threads = Tc.threads tc in
  if transposed then Ops.wmma b a ~acc ~dims:(m, n, k) ~threads
  else Ops.wmma a b ~acc ~dims:(n, m, k) ~threads

(* [fma tc a b ~acc] is [acc] plus the product of [a] and [b], each element of
   [C] a chain of fused multiply-adds ({!Op.Mulacc}) over [K] in order, in
   [C]'s dtype: element [e]'s term of [K] coordinate [k] multiplies the
   elements of [A] and [B] at [e]'s row and column and at [k], which every
   lane holds at the same element index. *)
let fma (tc : Tc.t) a b ~acc =
  let _, _, k = Tc.dims tc and lanes = Tc.threads tc in
  let elems (fr : Tc.fragment) = 1 lsl List.length fr.elements in
  let at (fr : Tc.fragment) p e kk =
    let holds i =
      List.for_all
        (fun lane ->
          icoord fr p lane i = icoord tc.frag_c p lane e
          && icoord fr Kb lane i = kk)
        (List.init lanes Fun.id)
    in
    match List.find_opt holds (List.init (elems fr) Fun.id) with
    | Some i -> i
    | None -> invalid_arg "Lower_attention: a product its lanes cannot run"
  in
  let elem x i =
    Ops.cast (Ops.index x [ Ops.int ~dtype:Int32 i ]) tc.dtype_out
  in
  Shape.stack
    (List.init (elems tc.frag_c) (fun e ->
         List.fold_left
           (fun s kk ->
             Ops.alu (elem a (at tc.frag_a Mb e kk)) Op.Mulacc
               [ elem b (at tc.frag_b Nb e kk); s ])
           (elem acc e) (List.init k Fun.id)))

(* A step's [A] operand: held in the lane's registers, one value a step of
   unrolled steps ([Held kk]), or read from memory at the step's first
   coordinate of [K] in its chunk, a node ([Read k0]), which a loop over the
   steps can take. *)
type step_operand = Held of (int -> Ops.t) | Read of (Ops.t -> Ops.t)

(* Step [kk]'s operand where the steps unroll. *)
let unrolled (f : facts) a kk =
  match a with Held a -> a kk | Read a -> a (int (kk * f.k_))

(* A lane's [B] operand of a step: element [e] at [b ~k ~n], [k] and [n] its
   fragment's coordinates at the unit's lane. *)
let fragment_b u b =
  let tc = u.tc in
  Shape.stack
    (List.init
       (1 lsl List.length tc.frag_b.elements)
       (fun e ->
         b ~k:(coord tc.frag_b Kb u.lane e) ~n:(coord tc.frag_b Nb u.lane e)))

(* [mma u ~transposed ~steps a b ~acc] is [acc] plus the products of [steps]
   steps of [K] on the unit's hardware core, unrolled, step [kk]'s [A] operand
   [a] and [B] element at [b kk ~k ~n] ({!fragment_b}). *)
let mma u ~transposed ~steps a b ~acc =
  let rec go kk acc =
    if kk = steps then acc
    else
      go (kk + 1)
        (wmma u.tc ~transposed (unrolled u.f a kk) (fragment_b u (b kk)) ~acc)
  in
  go 0 acc

(* [products u ~id ~steps ~tiles ?scale r ~at a b] is the stores that add to
   each accumulator [t] of [tiles] of the unit's [C], in the lane's registers
   [r] after [at], the products of [steps] steps of [K]: [a] is the [A]
   operand ({!step_operand}) and [b t k0 ~k ~n] reads [B] at the step's first
   coordinate [k0] of [K]. Each old element [i] is first [scale i] times its
   value. On a core the steps unroll ({!mma}); on FFMA they loop, range id
   [id], a step a trip, so that one step's operands, four coordinates of [K]
   for each of four rows of [A] and for each tile of [B], are all a lane
   holds of them. *)
let products u ~id ~steps ~tiles ?scale r ~at a b =
  let f = u.f in
  let add r ~old product =
    let at t e = Stdlib.((t * f.ec) + e) in
    Ops.group
      (List.concat
         (List.init tiles (fun t ->
              let acc =
                Shape.stack
                  (List.init f.ec (fun e -> old (at t e) (ld r (int (at t e)))))
              in
              let d = product t acc in
              List.init f.ec (fun e ->
                  st r (int (at t e)) (Ops.index d [ Ops.int ~dtype:Int32 e ])))))
  in
  let same _ v = v in
  match (u.mul, a) with
  | Wmma { transposed }, _ ->
      add (Ops.after r at) ~old:(Option.value scale ~default:same) (fun t acc ->
          mma u ~transposed ~steps a (fun kk -> b t (int Stdlib.(kk * f.k_))) ~acc)
  | Fma, Read a ->
      let scaled =
        Option.to_list
          (Option.map
             (fun scale ->
               Ops.group
                 (List.init Stdlib.(tiles * f.ec) (fun i ->
                      st r (int i) (scale i (ld r (int i))))))
             scale)
      in
      let kk = range Loop (Int steps) id in
      let k0 = Ops.O.(kk * int f.k_) in
      Ops.end_
        (add (Ops.after r (at @ scaled @ [ kk ])) ~old:same (fun t acc ->
             fma u.tc (a k0) (fragment_b u (b t k0)) ~acc))
        [ kk ]
  | Fma, Held _ -> invalid_arg "Lower_attention: an FFMA operand held in registers"

(* [chain_a u ~inside ~tile:(buf, row0) p] is how the accumulators' elements
   [p.(t).(e)], each rounded once to the core's input dtype, are the [A]
   operand of the product they chain into: the stores that stage them and
   [a sync], the operand ({!step_operand}), read once the group [sync] that
   holds those stores has run. Where the core chains ({!facts}) they stay in the
   lane's registers and nothing is staged; elsewhere they go through [buf],
   workgroup memory of a row a lane's row [r] at [row0 + r], {!row} of the
   tiles' columns, stored through [inside]: a barrier a tile, which
   the group shares with the other operand's copy. *)
let chain_a u ~inside ~tile:(buf, row0) p =
  let f = u.f and dt = u.tc.dtype_in in
  match f.sources with
  | Some sources ->
      ( [],
        fun _ ->
          Held
            (fun kk ->
              Shape.stack
                (List.init f.ea (fun e ->
                     let t, e' = sources.(e) in
                     Ops.cast p.(Stdlib.((kk * f.tsteps) + t)).(e') dt))) )
  | None ->
      let w = Array.length p * f.n_ in
      let at r k = Ops.O.(((row0 + r) * int (row u.mul dt w)) + k) in
      let stores =
        List.concat
          (List.mapi
             (fun t pt ->
               List.init f.ec (fun e ->
                   let col =
                     Ops.O.(int Stdlib.(t * f.n_) + coord u.tc.frag_c Nb u.lane e)
                   in
                   st (inside buf)
                     (at (coord u.tc.frag_c Mb u.lane e) col)
                     (Ops.cast pt.(e) dt)))
             (Array.to_list p))
      in
      ( stores,
        fun sync ->
          let staged = Ops.after buf [ sync ] in
          Read
            (fun k0 ->
              Shape.stack
                (List.init f.ea (fun e ->
                     let k = Ops.O.(k0 + coord u.tc.frag_a Kb u.lane e) in
                     ld staged (at (coord u.tc.frag_a Mb u.lane e) k)))) )

(* An accumulator of zeros. *)
let zeros_c f acc = Shape.stack (List.init f.ec (fun _ -> fl acc 0.))

(* Head dimensions

   The forward of a product unit takes the keys' dimensions in chunks of at
   most [chunk_bytes] a row, a loop over them whose sum [S = Q Kᵀ] carries
   its accumulators in registers, and the values' columns in blocks of at
   most [block_bytes] of accumulators a row on FFMA and [core_block_bytes]
   on a tensor core, a block a workgroup, whose sums stay in its registers:
   its code, registers and workgroup memory are those of one chunk and one
   block whatever [dk] and [dv], and each block's workgroup computes the
   tile's scores again. A chunk is a workgroup-memory fact, 128 dimensions
   of a 16-bit float and 64 of a float32; a block is a register fact, on
   FFMA 128 columns of a float32 accumulator and 64 of a float64. A core's
   block is twice FFMA's: its kernel had registers to spare (204 at 128
   columns on sm_89, where FFMA's reach 254 under a mask), and fewer blocks
   compute the scores fewer times. Fewer blocks are also fewer workgroups,
   so a launch may take 4 warps where it took 8, or split its keys further
   and combine them. On sm_89 a lane holds a quarter of a block's columns
   for 2 of its warp's 16 rows, so 256 float32 columns take 128 registers,
   and the kernel at 1024 dimensions 243, no spill; other cores are
   unmeasured. On fudge's RTX 5000 Ada, bfloat16 values
   in blocks of 256 columns against 128 took 235 against 285 us at 1024
   dimensions over 4 heads of 512 rows, 289-300 against 341-353 at 160 over
   8 heads of 2048, 517-519 against 631 at 256, and TESSERA's teacher, 4
   heads of 1024 over packed rows of 1024 tokens, 0.274 against 0.424 s a
   call; over 4096 batches of 4 heads of 64 rows, 2574 against 2570-2575 us
   at 160 and 4108-4110 against 4099-4102 at 256. *)

let chunk_bytes = 256
let block_bytes = 512
let core_block_bytes = 1024

(* [split ~most ~step d] is [(n, w)]: [d] dimensions in the fewest [n] chunks
   of at most [most], each of [w], the least multiple of [step] that holds
   [d / n]: equal widths, under one step of padding a chunk on average. *)
let split ~most ~step d =
  let n = max 1 (ceil_div d most) in
  (n, ceil_div (ceil_div d n) step * step)

(* [dots u ~acc ~slot ~id ~inside ~at ~tiles (n, w) a b] is a lane's elements
   [.(t).(e)] of [tiles] accumulators of [N] of [A Bᵀ] summed over [n] chunks of
   [w] dimensions: [a first] is the [A] operand of the chunk from dimension
   [first] ({!step_operand}), and [b first] stages the chunk and reads it at
   [~row ~dim]. One chunk on a core is the products' values. Otherwise the
   accumulators stay in registers [slot], set to zero at each step of the
   ranges [at] and carried across the chunks' loop, range id [id], and on FFMA
   each chunk's steps' loop, range id [id + 20] ({!products}), in [K]'s order:
   the products and their order are one chunk's. *)
let dots u ~acc ~slot ~id ~inside ~at ~tiles (n, w) a b =
  let f = u.f and steps = w / u.f.k_ in
  let b first =
    let read = b first in
    fun t k0 ~k ~n ->
      read ~row:Ops.O.(int Stdlib.(t * f.n_) + n) ~dim:Ops.O.(k0 + k)
  in
  match u.mul with
  | Wmma { transposed } when n = 1 ->
      let b = b (int 0) in
      Array.init tiles (fun t ->
          let d =
            mma u ~transposed ~steps (a (int 0))
              (fun kk -> b t (int Stdlib.(kk * f.k_)))
              ~acc:(zeros_c f acc)
          in
          Array.init f.ec (fun e -> Ops.index d [ Ops.int ~dtype:Int32 e ]))
  | _ ->
      let size = tiles * f.ec in
      let r = Shape.placeholder ~slot ~addrspace:Reg [ size ] acc in
      let here = inside (Ops.after r at) in
      let init = Ops.group (List.init size (fun i -> st here (int i) (fl acc 0.))) in
      let c = range Loop (Int n) id in
      let first = Ops.O.(c * int w) in
      let sum =
        products u ~id:Stdlib.(id + 20) ~steps ~tiles r ~at:[ init; c ] (a first)
          (b first)
      in
      let r = Ops.after r [ Ops.end_ sum [ c ] ] in
      Array.init tiles (fun t ->
          Array.init f.ec (fun e -> ld r (int Stdlib.((t * f.ec) + e))))

(* A lane's sums over the tiles of keys or rows: [size] elements in registers
   [slot], set to zero at each step of the ranges [at]. [reg inside] is the
   registers in a step of the tiles' loop [jr], and [out loop i] reads element
   [i] after the tiles' [loop]. *)
type sums = { reg : (Ops.t -> Ops.t) -> Ops.t; out : Ops.t -> int -> Ops.t }

let sums acc ~slot ~size ~at ~jr =
  let r, init = reg slot size acc (fl acc 0.) ~at in
  let r_j = Ops.after r [ init; jr ] in
  {
    reg = (fun inside -> inside r_j);
    out = (fun loop i -> ld (Ops.after r [ loop ]) (int i));
  }

(* [column u ~tiles t n] is the column of a block of [tiles] tiles of [N]
   columns that column [n] of tile [t]'s accumulator sums. On a core two tiles
   take their columns in turns, so that a lane, which holds one column of [B]
   in each tile, reads two neighbours of a staged row, one 32-bit word, where
   it would read 16 bits twice. A warp's words then fall on 32 different banks
   on sm_89. Which accumulator sums a column changes no bit of it. *)
let column u ~tiles t n =
  let n_ = u.f.n_ in
  match u.mul with
  | Wmma _ when tiles mod 2 = 0 ->
      Ops.O.(int Stdlib.((t / 2 * 2 * n_) + (t mod 2)) + (n * int 2))
  | _ -> Ops.O.(int Stdlib.(t * n_) + n)

(* [accumulate u s ~id ~inside ~tiles ~steps ~scale p read] adds to the sums
   [s] [P B] for a block of [tiles] tiles of [N] columns, over [steps] steps
   of [K], range id [id] on FFMA ({!products}): [p] is the [A] operand
   ({!step_operand}), and [read ~row ~col] reads [B]'s block, staged. Each old
   element [i] is [scale i] times its value. *)
let accumulate u s ~id ~inside ~tiles ~steps ~scale p read =
  let f = u.f in
  products u ~id ~steps ~tiles ~scale (s.reg inside) ~at:[] p (fun t k0 ~k ~n ->
      read
        ~row:Ops.O.(k0 + key_of f.keymap f.k_ k)
        ~col:(column u ~tiles t n))

(* The FFMA micro-tile of [threads] lanes, a power of two from 8, in [dt]: 8
   column lanes, the others row lanes, each lane holding 4 rows of [C], a
   column of each tile of 8, and of [A] each of its rows' 4 dimensions of a
   step, so that a step's 16 multiply-adds read 4 vectors of [A] and one of
   [B]: [N] 8, [M] 4 a row lane and [K] 4. Its keys lie across lanes, so its
   accumulator does not chain ({!Tc.chain}). *)
let ffma ~threads dt =
  let rows = log2 threads - 3 in
  let lanes = Tc.[ N 0; N 1; N 2 ] @ List.init rows (fun i -> Tc.M i) in
  let tile = Tc.[ M rows; M (rows + 1) ] in
  Tc.v ~dtype_in:dt ~dtype_out:dt
    ~frag_a:{ lanes; elements = Tc.[ K 0; K 1 ] @ tile }
    ~frag_b:{ lanes; elements = Tc.[ K 0; K 1 ] }
    ~frag_c:{ lanes; elements = tile }

(* The rows of an FFMA workgroup: 4 warps of 32 lanes, 2 of 64
   (FlashAttention-2 §3.3: query rows split across warps). *)
let ffma_rows = 64

(* [reader ~stride buf ~w] reads a tile staged in [buf] with rows of [w]
   elements, [stride w] apart ({!row}), at [~row] and the column [~dim] or
   [~col]. *)
let reader ~stride buf ~w ~row ~dim = ld buf Ops.O.((row * int (stride w)) + dim)

type core = {
  tc : Tc.t;
  mul : mul;  (** How a step of [tc] multiplies. *)
  warps : int;
  keys : int;  (** A tile's keys. *)
  splits : int;  (** Runs of each row's keys ({!run_tiles}). *)
  kdims : int * int;  (** The keys' chunks of dimensions ({!split}). *)
  vdims : int * int;  (** The values' blocks of columns ({!split}). *)
}

(* Whether {!core} leaves each row's [m], [l] and accumulator unnormalised for
   {!combine}: with key splits. *)
let raw c = c.splits > 1

let core c a xs =
  let x = args ~scratch:false a xs in
  let tc = c.tc and bk = c.keys in
  let acc = Arith.dtype a.acc and vt = Ops.dtype x.q in
  let f = facts tc in
  let n_ = f.n_ and m_ = f.m_ and k_ = f.k_ and lanes = f.lanes in
  let blocks, cols = c.vdims and kw = snd c.kdims in
  let ntiles = bk / n_ and vsteps = bk / k_ in
  let otiles = cols / n_ in
  let bq = c.warps * m_ in
  let gr = grouped a in
  let tiles_q = ceil_div gr bq in
  let threads = c.warps * lanes in
  let ec = f.ec in
  let slot_of = f.slot_of and slots = f.slots and first_of = f.first_of in
  let sharers = 1 lsl count Nb tc.frag_c.lanes in
  let open Ops.O in
  let b, gtr, kh, group = groups ~local:true a tiles_q in
  let gt = int Stdlib.(tiles_q - 1) - gtr in
  let splits = c.splits in
  let gs = if Stdlib.(splits > 1) then Some (range Global (Int splits) 6) else None in
  (* The workgroup's block of the values' columns. *)
  let gc =
    if Stdlib.(blocks = 1) then None else Some (range Global (Int blocks) 2)
  in
  let first_col = match gc with Some g -> g * int cols | None -> int 0 in
  let warp = range Local (Int c.warps) 3 in
  let lane = range Warp (Int lanes) 4 in
  let u = { f; tc; mul = c.mul; lane } in
  let tid = (warp * int lanes) + lane in
  let base = (gt * int bq) + (warp * int m_) in
  let row_of r = row_at a ~b ~kh (base + r) in
  let sp = span a x b in
  let first, tiles = run_tiles ~tk:a.tk ~bk ~splits ~gs sp in
  let jr = range Loop (Sym tiles) 5 in
  let j = first + jr in
  let at =
    group @ Option.to_list gs @ Option.to_list gc @ [ warp; lane ]
  in
  let part r =
    (r.index * int splits) + Option.value gs ~default:(int 0)
  in
  (* The lane's share among the lanes holding a row: its column lane bits. *)
  let share =
    let nb = ref 0 in
    List.fold_left ( + ) (int 0)
      (List.concat
         (List.mapi
            (fun i bit ->
              match bit with
              | Tc.N _ ->
                  let k = !nb in
                  incr nb;
                  [ (lane // int (pow2 i)) % int 2 * int (pow2 k) ]
              | _ -> [])
            tc.frag_c.lanes))
  in
  (* The lane's element [i] of the workgroup's block of [o]: its row and
     column. *)
  let o_elem i =
    let e = Stdlib.(i mod ec) and ot = Stdlib.(i / ec) in
    let r = row_of (coord tc.frag_c Mb lane e) in
    (r, first_col + column u ~tiles:otiles ot (coord tc.frag_c Nb lane e))
  in
  let m, m_init = reg slot_m slots acc (fl acc Float.neg_infinity) ~at in
  let ls, l_init = reg slot_l slots acc (fl acc 0.) ~at in
  let o = sums acc ~slot:slot_acc ~size:Stdlib.(otiles * ec) ~at ~jr in
  let m_j = Ops.after m [ m_init; jr ] and l_j = Ops.after ls [ l_init; jr ] in
  let stride = row c.mul vt in
  let ks =
    Shape.placeholder ~slot:slot_ks ~addrspace:Local [ Stdlib.(bk * stride kw) ] vt
  in
  (* On FFMA the chunk's rows of [Q] share the block of [V]'s memory: they
     are read before the row maximum's barrier, and the block is copied
     after it. *)
  let qrows = match c.mul with Wmma _ -> 0 | Fma -> Stdlib.(bq * stride kw) in
  let vs =
    Shape.placeholder ~slot:slot_vs ~addrspace:Local
      [ Stdlib.(max qrows (bk * stride cols)) ]
      vt
  in
  let ps =
    Shape.placeholder ~slot:slot_p ~addrspace:Local
      [ Stdlib.(bq * row c.mul tc.dtype_in bk) ]
      tc.dtype_in
  in
  let red = Shape.placeholder ~slot:slot_red ~addrspace:Local [ Stdlib.(bq * sharers) ] acc in
  let checks = Shape.placeholder ~slot:slot_checks ~addrspace:Local [ bk ] Bool in
  let key i = (j * int bk) + i in
  (* [copy inside src dst ~width ~first ~cols] stages the tile's keys of
     [src] ({!stage}), reading the table through [inside]. *)
  let copy inside src dst ~width ~first ~cols =
    let at ~within kl =
      let ky = key kl in
      key_at a x ~inside ~b ~kh ~within:(within &&: holds sp ky) ky
    in
    stage ~tid ~threads ~n:bk ~at ~stride src dst ~width ~first ~cols
  in
  (* A lane's pairs: its accumulators' elements of each tile of [N] keys,
     their keys within the tile [kls]. *)
  let kls =
    lane_pairs ~tiles:ntiles ~ec (fun nt e -> int Stdlib.(nt * n_) + coord tc.frag_c Nb lane e)
  in
  let pairs =
    lane_pairs ~tiles:ntiles ~ec (fun nt e ->
        (row_of (coord tc.frag_c Mb lane e), key kls.(Stdlib.((nt * ec) + e))))
  in
  (* The workgroup's row [i]: whether it is one, and its index. *)
  let rows_at ~within i =
    let r = row_at a ~b ~kh ((gt * int bq) + i) in
    (within &&: r.live, r.index)
  in
  let body inside seen =
    (* Each key's table check, staged beside its row, one thread a key: the
       pairs read it there rather than the table. *)
    let seen =
      match a.paged with
      | None -> seen
      | Some _ ->
          let marks =
            List.init (ceil_div bk threads) (fun i ->
                let kl = tid + int Stdlib.(i * threads) in
                let in_tile = kl < int bk in
                let ky = key kl in
                let ok, _ =
                  key_at a x ~inside ~b ~kh ~within:(in_tile &&: holds sp ky) ky
                in
                Ops.store
                  (Ops.index (inside checks)
                     [ Ops.where in_tile kl Ops.invalid ])
                  ok)
          in
          let checks = Ops.after checks [ Ops.group marks ] in
          Array.mapi (fun i s -> s &&: ld checks kls.(i)) seen
    in
    (* The copy of the chunk of dimensions from [first]: K's, and on FFMA
       Q's rows beside it, read after one barrier. Q's copy is each tile's,
       as K's is: the block of [V] overwrites it, so a copy of one chunk,
       whose rows the tiles share, made once before the tiles' loop would be
       read as values from the second tile on. *)
    let chunk first =
      let staged =
        copy inside (inside x.k) (inside ks) ~width:a.dk ~first ~cols:kw
      in
      match u.mul with
      | Wmma _ -> Ops.group staged
      | Fma ->
          Ops.group
            (staged
            @ stage ~tid ~threads ~n:bq ~at:rows_at ~stride (inside x.q)
                (Ops.after (inside vs) [ jr ])
                ~width:a.dk ~first ~cols:kw)
    in
    (* Q's operand of the chunk from dimension [first], in [q]'s dtype, at a
       step's first coordinate [k0]: on a core loaded in the lanes, within
       one chunk the same at every tile, loaded once; on FFMA, whose operand
       is a chunk's dimensions of four rows a lane, read from the chunk's
       copy. *)
    let qa first =
      match u.mul with
      | Wmma _ ->
          Read
            (fun k0 ->
              Shape.stack
                (List.init f.ea (fun e ->
                     let r = row_of (coord tc.frag_a Mb lane e) in
                     let d = first + k0 + coord tc.frag_a Kb lane e in
                     ld_gated x.q
                       ((r.index * int a.dk) + d)
                       (r.live &&: (d < int a.dk)))))
      | Fma ->
          let staged = Ops.after vs [ chunk first ] in
          Read
            (fun k0 ->
              Shape.stack
                (List.init f.ea (fun e ->
                     reader ~stride staged ~w:kw
                       ~row:((warp * int m_) + coord tc.frag_a Mb lane e)
                       ~dim:(k0 + coord tc.frag_a Kb lane e))))
    in
    (* S = Q Kᵀ: the accumulator of each tile of [N] keys, over the chunks of
       [K]'s dimensions staged in turn. *)
    let s =
      dots u ~acc ~slot:slot_s ~id:13 ~inside ~at:(jr :: at) ~tiles:ntiles
        c.kdims qa
        (fun first -> reader ~stride (Ops.after ks [ chunk first ]) ~w:kw)
    in
    let x2 =
      Array.init ntiles (fun nt ->
          Array.init ec (fun e ->
              let i = Stdlib.((nt * ec) + e) in
              let r, ky = pairs.(i) in
              score a x ~inside ~b ~row:r ~key:ky ~seen:seen.(i) s.(nt).(e)))
    in
    let keeps = Array.map (Array.map snd) x2 in
    let x2 = Array.map (Array.map fst) x2 in
    let m_old = Array.init slots (fun s -> ld (inside m_j) (int s)) in
    let l_old = Array.init slots (fun s -> ld (inside l_j) (int s)) in
    (* Each row's maximum over its lane's scores, then over its sharers'. *)
    let part s =
      let mine =
        List.concat
          (List.init ntiles (fun nt ->
               List.filter_map
                 (fun e -> if slot_of e = s then Some x2.(nt).(e) else None)
                 (List.init ec Fun.id)))
      in
      List.fold_left Ops.maximum m_old.(s) mine
    in
    let red_at s = ((warp * int m_) + coord tc.frag_c Mb lane (first_of s)) * int sharers in
    let red_w = inside red in
    let red_st = Ops.group (List.init slots (fun s -> st red_w (red_at s + share) (part s))) in
    let red_r = Ops.after red [ red_st ] in
    let mx =
      Array.init slots (fun s ->
          List.fold_left Ops.maximum m_old.(s)
            (List.init sharers (fun i -> ld red_r (red_at s + int i))))
    in
    let mu =
      Array.map
        (fun mx -> Ops.where (Ops.eq mx (fl acc Float.neg_infinity)) (fl acc 0.) mx)
        mx
    in
    let alpha = Array.init slots (fun s -> Ops.exp2 (m_old.(s) - mu.(s))) in
    let p =
      Array.map (Array.mapi (fun e x -> Ops.exp2 (x - mu.(slot_of e)))) x2
    in
    let l_new =
      Array.init slots (fun s ->
          List.fold_left ( + ) (l_old.(s) * alpha.(s))
            (List.concat
               (List.init ntiles (fun nt ->
                    List.filter_map
                      (fun e -> if slot_of e = s then Some p.(nt).(e) else None)
                      (List.init ec Fun.id)))))
    in
    (* o = α o + P V over the workgroup's block of V's columns, P rounded
       once to the values' dtype as each step's operand A. The block is
       copied once the row maximum's loads have read [red]. Its copy reads
       the table again there: entries kept from K's copy would live across
       the scores and the softmax. *)
    let late buf = Ops.after (inside buf) [ red_r ] in
    let p =
      Array.map2 (Array.map2 (fun p kept -> dropped acc ~kept p)) p keeps
    in
    let values =
      let staged =
        copy late (inside x.v) (late vs) ~width:a.dv ~first:first_col ~cols
      in
      let chained, pa = chain_a u ~inside ~tile:(ps, warp * int m_) p in
      let sync = Ops.group (staged @ chained) in
      let vs = Ops.after vs [ sync ] in
      accumulate u o ~id:15 ~inside ~tiles:otiles ~steps:vsteps
        ~scale:(fun i v -> v * alpha.(slot_of Stdlib.(i mod ec)))
        (pa sync)
        (fun ~row ~col -> reader ~stride vs ~w:cols ~row ~dim:col)
    in
    Ops.group
      ((values :: List.init slots (fun s -> st (inside m_j) (int s) mx.(s)))
      @ List.init slots (fun s -> st (inside l_j) (int s) l_new.(s)))
  in
  let rows =
    (gt * int bq, Ops.minimum ((gt * int bq) + int Stdlib.(bq - 1)) (int Stdlib.(gr - 1)))
  in
  let keys = (key (int 0), key (int Stdlib.(bk - 1))) in
  let loop =
    Ops.end_
      (skipping a x ~at:(jr :: at) ~b ~kh ~span:sp ~rows ~keys
         ~over:[ (warp, c.warps); (lane, lanes) ]
         ~ids:(7, 8, 9) pairs body)
      [ jr ]
  in
  let m_out = Ops.after m [ loop ] and l_out = Ops.after ls [ loop ] in
  (* Each row's sum over its sharers, through workgroup memory. *)
  let sums = Shape.placeholder ~slot:slot_sum ~addrspace:Local [ Stdlib.(bq * sharers) ] acc in
  let sum_at s = ((warp * int m_) + coord tc.frag_c Mb lane (first_of s)) * int sharers in
  let sums_st =
    Ops.group (List.init slots (fun s -> st sums (sum_at s + share) (ld l_out (int s))))
  in
  let sums_r = Ops.after sums [ sums_st ] in
  let total =
    Array.init slots (fun s ->
        List.fold_left ( + ) (fl acc 0.)
          (List.init sharers (fun i -> ld sums_r (sum_at s + int i))))
  in
  let out = Arith.dtype a.out in
  let raw = raw c in
  let o_stores =
    List.init
      Stdlib.(otiles * ec)
      (fun i ->
        let r, col = o_elem i in
        let ok = r.live &&: (col < int a.dv) in
        let v = o.out loop i in
        if raw then
          Ops.store
            (Ops.index x.o [ Ops.where ok ((part r * int a.dv) + col) Ops.invalid ])
            v
        else
          let v = o_of acc ~l:total.(slot_of Stdlib.(i mod ec)) v in
          Ops.store
            (Ops.index x.o [ Ops.where ok ((r.index * int a.dv) + col) Ops.invalid ])
            (Ops.cast v out))
  in
  let lse_stores =
    List.concat
      (List.init slots (fun s ->
           let r = row_of (coord tc.frag_c Mb lane (first_of s)) in
           let first =
             r.live &&: Ops.eq share (int 0) &&: Ops.eq first_col (int 0)
           in
           let m = ld m_out (int s) in
           if raw then
             [
               Ops.store (Ops.index x.lse [ Ops.where first (int 2 * part r) Ops.invalid ]) m;
               Ops.store
                 (Ops.index x.lse [ Ops.where first ((int 2 * part r) + int 1) Ops.invalid ])
                 total.(s);
             ]
           else
             [
               Ops.store (Ops.index x.lse [ Ops.where first r.index Ops.invalid ])
                 (lse_of acc ~m ~l:total.(s));
             ]))
  in
  let kernel = Ops.kernel_info ~name:"attention" ~opts_to_apply:[] () in
  Ops.sink ~kernel [ Ops.end_ (Ops.group (o_stores @ lse_stores)) at ]

(* The runs a row's keys split into: the least power of two at which the
   launch holds the renderer's [stream_threads] threads, as many loads in
   flight as keep memory busy, and at most one a tile of keys. *)
let splits_for ~stream ~workgroups ~threads ~tiles =
  let rec go s =
    if s >= tiles || workgroups * s * threads >= stream then s else go (2 * s)
  in
  max 1 (min (go 1) tiles)

(* The host's combine kernel: {!combine}'s sums, one thread a row, which
   computes the runs' weights once and adds each run's values to its
   columns, [width] columns at a time ({!simt_width}). *)
let host_combine ~splits ~width a o lse sums parts =
  let acc = Arith.dtype a.acc and out = Arith.dtype a.out in
  let rows = numel a.lead * a.hq * a.tq in
  let open Ops.O in
  let row = range Weak (Int rows) 0 in
  let part s = (row * int splits) + int s in
  let ms = List.init splits (fun s -> ld parts (int 2 * part s)) in
  let m = List.fold_left Ops.maximum (fl acc Float.neg_infinity) ms in
  let mu = Ops.where (Ops.eq m (fl acc Float.neg_infinity)) (fl acc 0.) m in
  let ws = List.map (fun ms -> Ops.exp2 (ms - mu)) ms in
  let lsum =
    List.fold_left ( + ) (fl acc 0.)
      (List.mapi (fun s w -> w * ld parts ((int 2 * part s) + int 1)) ws)
  in
  let lse_st = Ops.store (Ops.index lse [ row ]) (lse_of acc ~m ~l:lsum) in
  let cg = range Loop (Int (max 1 (ceil_div a.dv width))) 1 in
  let e = if Stdlib.(width = 1) then int 0 else range Upcast (Int width) 2 in
  let c = (cg * int width) + e in
  let ok = c < int a.dv in
  let v =
    List.fold_left ( + ) (fl acc 0.)
      (List.mapi (fun s w -> w * ld_gated sums ((part s * int a.dv) + c) ok) ws)
  in
  let o_st =
    Ops.end_
      (Ops.store
         (Ops.index o [ Ops.where ok ((row * int a.dv) + c) Ops.invalid ])
         (Ops.cast (o_of acc ~l:lsum v) out))
      (if Stdlib.(width = 1) then [ cg ] else [ e; cg ])
  in
  let kernel = Ops.kernel_info ~name:"attention_combine" ~opts_to_apply:[] () in
  Ops.sink ~kernel [ Ops.end_ (Ops.group [ lse_st; o_st ]) [ row ] ]

(* The combine kernel

   One thread a column of a row folds the row's [splits] runs in order: [M]
   their maximum, each run's [w = 2^(m - M)], [L = Σ w l], [o = Σ w acc / L]
   and, at the row's first column, [lse = (M + log₂ L) ln 2]. Arguments:
   [o], [lse], [sums], [parts]. *)

let combine ~local ~width ~splits a xs =
  match xs with
  | [ o; lse; sums; parts ] when not local ->
      host_combine ~splits ~width a o lse sums parts
  | [ o; lse; sums; parts ] ->
      let acc = Arith.dtype a.acc and out = Arith.dtype a.out in
      let rows = numel a.lead * a.hq * a.tq in
      let cols = max 1 a.dv in
      let bq = if local then simt_rows else 1 in
      let outer = if local then Ops.Axis_type.Global else Weak in
      let open Ops.O in
      let gr = range outer (Int (ceil_div Stdlib.(rows * cols) bq)) 0 in
      let l = if local then range Local (Int bq) 1 else int 0 in
      let i = (gr * int bq) + l in
      let row = i // int cols and c = i % int cols in
      let live = row < int rows in
      let part s = (row * int splits) + int s in
      let ms = List.init splits (fun s -> ld_gated parts (int 2 * part s) live) in
      let m = List.fold_left Ops.maximum (fl acc Float.neg_infinity) ms in
      let mu = Ops.where (Ops.eq m (fl acc Float.neg_infinity)) (fl acc 0.) m in
      let ws = List.map (fun ms -> Ops.exp2 (ms - mu)) ms in
      let lsum =
        List.fold_left ( + ) (fl acc 0.)
          (List.mapi (fun s w -> w * ld_gated parts ((int 2 * part s) + int 1) live) ws)
      in
      let first = live &&: Ops.eq c (int 0) in
      let v =
        List.fold_left ( + ) (fl acc 0.)
          (List.mapi
             (fun s w ->
               w * ld_gated sums ((part s * int a.dv) + c) (live &&: (c < int a.dv)))
             ws)
      in
      let stores =
        [
          Ops.store (Ops.index lse [ Ops.where first row Ops.invalid ]) (lse_of acc ~m ~l:lsum);
          Ops.store
            (Ops.index o [ Ops.where (live &&: (c < int a.dv)) ((row * int a.dv) + c) Ops.invalid ])
            (Ops.cast (o_of acc ~l:lsum v) out);
        ]
      in
      let ranges = if local then [ gr; l ] else [ gr ] in
      let kernel = Ops.kernel_info ~name:"attention_combine" ~opts_to_apply:[] () in
      Ops.sink ~kernel [ Ops.end_ (Ops.group stores) ranges ]
  | _ -> invalid_arg "Lower_attention: the combine kernel's arguments"

(* [plan_of renderer ~vt ~acc ~heads ~grouped ~tk ~dk ~dv] is the kernel's shape
   on [renderer]'s target for [heads] key heads of [grouped] rows over [tk] keys
   of [dk] dimensions and values of [dv] columns, if it takes one, on a target
   with workgroup memory, and [plan renderer a] that of [a]: a narrow float
   accumulated in float32 on the first core of its products that chains as
   {!core} needs, as it is or transposed, and every other float on the FFMA
   micro-tile of the target's SIMD group, in the accumulator ({!ffma}). On a
   core it holds [warps] of 4 where its values fit one block, and past one of 8
   while the launch keeps the renderer's [local_workgroups] workgroups, else 4
   (FlashAttention-2 §3.3: query rows split across warps), and on FFMA
   {!ffma_rows} rows, whose [Q] and weights it stages beside the keys and
   values; the keys' dimensions in chunks of at most {!chunk_bytes} and the
   values' columns in blocks of at most {!block_bytes} of accumulators on FFMA
   and {!core_block_bytes} on a core ({!split}), so that a lane's operands of
   [Q] and accumulators of [o] stay in its registers; and tiles of 64, 32 or
   16 keys, whole steps of the unit, at which what the kernel declares in
   workgroup memory fits there: the fewest that hold all [tk] keys, else the
   most, since a tile's keys are unrolled and each past [tk] costs the kernel
   its code and, as a hidden pair, its work. On FFMA for sm_89 the most is 64
   keys at 36 float32 dimensions and 32 at 64 to 160, and 32 keys at 36 float64
   dimensions and 16 at 64 to 160, in 36 to 44.5 KB, which ptxas compiles with
   no spill: to 172 to 244 registers at 36 to 160 dimensions, and to 254 or 255
   for float32's blocks of 128 columns under a mask, a score program or lengths,
   a chunk's steps a loop. On fudge's RTX 5000 Ada, in blocks of 128 columns, a
   bfloat16 call of 4 heads of 4096 batches of 64 rows (512 batches at 1024)
   took 3.94, 6.32 and 3.28 ms at 160, 256 and 1024 bfloat16 dimensions, against
   3.96, 6.32 and 4.76 ms in blocks of 64 columns, measured together; over 8
   heads of 2048 rows, 0.36, 0.65 and 6.8 ms against 0.50, 0.93 and 11.1 ms.
   Where one workgroup took every block and summed past one in device memory, a
   call took 8.0, 14.4 and 11.4 ms over 64 rows, against 4.56, 6.31 and 3.53 in
   the same session. At 110 dimensions over 64 rows the kernel spills with tiles
   of 64 keys, 255 MB of local loads at 4096 batches, and takes the time it took
   with 32.

   A core's warps: registers, not workgroup memory, bound the warps a unit holds
   (on sm_89, 197 to 218 registers a thread at 110 dimensions, one workgroup of
   8 warps or two of 4; 124 to 128 at 64, two of 8 or four of 4), so 4 warps
   hold as many and let two workgroups overlap each other's barriers, the tile's
   copies and the rows' maxima, at twice the copies of [K] and [V] a row. Where
   the values fit one block the barriers' share wins; past one the products'
   does. On fudge's RTX 5000 Ada, bfloat16 forwards over 8 heads, 4 warps took
   0.84 to 0.96 of 8's time over 2048 rows at 64 to 256 dimensions, unmasked and
   causal, 0.79 causal over 256 rows, 0.87 under documents of 256 tokens, 0.86
   over TESSERA's packed rows at 110 dimensions, 1.01 under gpt-oss's 64 query
   heads over 8, and 1.03 and 1.04 at 512 and 1024 dimensions, two and four
   blocks. Metal's and AMD's cores take the same rule, unmeasured. *)
let plan_of (r : Renderer.t) ~vt ~acc ~heads ~grouped ~tk ~dk ~dv =
  let vt = Arith.dtype vt and acc = Arith.dtype acc in
  let chains (tc : Tc.t) =
    match Tc.chain tc tc A with Some ch -> ch.same_lines | None -> false
  in
  (* The core as the kernel names it, and whether it is transposed. *)
  let named (tc : Tc.t) =
    if
      not
        (Dtype.equal tc.dtype_in vt && Dtype.equal tc.dtype_out Dtype.Float32)
    then None
    else if chains tc then Some (tc, false)
    else
      let t = Tc.transpose tc in
      if chains t then Some (t, true) else None
  in
  let narrow = Dtype.equal vt Bfloat16 || Dtype.equal vt Float16 in
  let unit =
    match List.find_map named r.tensor_cores with
    | Some (tc, transposed) when narrow && Dtype.equal acc Float32 ->
        Some (tc, Wmma { transposed })
    | _ when r.simd_threads >= 8 -> Some (ffma ~threads:r.simd_threads acc, Fma)
    | _ -> None
  in
  match unit with
  | Some (tc, mul) when r.has_local && r.has_shared -> (
      let n, m, k = Tc.dims tc in
      let kdims = split ~most:(chunk_bytes / Dtype.itemsize vt) ~step:k dk in
      let block = match mul with Wmma _ -> core_block_bytes | Fma -> block_bytes in
      let vdims = split ~most:(block / Dtype.itemsize acc) ~step:n dv in
      let workgroups warps =
        heads * ceil_div grouped (warps * m) * fst vdims
      in
      let warps =
        match mul with
        | Wmma _ ->
            if fst vdims > 1 && workgroups 8 >= r.local_workgroups then 8 else 4
        | Fma -> max 1 (ffma_rows / m)
      in
      (* Few rows take fewer warps: a decode step's one query of each head. *)
      let warps = min warps (ceil_div grouped m) in
      (* What {!core} declares in workgroup memory: a tile's rows of keys and
         values and a byte a key for their table checks, on FFMA the rows' chunk
         of [Q], in the values' memory, and their weights, and beside them the
         rows' maxima and sums, [bq · sharers] accumulators each, and the vote's
         [int] a thread and a warp. The checks and the vote count where the
         kernel has neither, so that keys paged or dense, under any mask, take
         the same tiles. *)
      let sharers = 1 lsl count Nb tc.frag_c.lanes in
      let threads = warps * Tc.threads tc in
      let bq = warps * m in
      let isz = Dtype.itemsize in
      let beside = (2 * bq * sharers * isz acc) + ((threads + warps) * 4) in
      let kw = row mul vt (snd kdims) and cols = row mul vt (snd vdims) in
      let bytes keys =
        match mul with
        | Wmma _ -> keys * (((kw + cols) * isz vt) + 1)
        | Fma ->
            (keys * ((kw * isz vt) + 1))
            + (max (bq * kw) (keys * cols) * isz vt)
            + (bq * row mul tc.dtype_in keys * isz tc.dtype_in)
      in
      let fits keys =
        keys mod n = 0 && keys mod k = 0 && bytes keys + beside <= r.shared_max
      in
      match List.filter fits [ 64; 32; 16 ] with
      | [] -> None
      | most :: _ as fitting ->
          let covering = List.filter (fun keys -> keys >= tk) fitting in
          let keys = List.fold_left min most covering in
          let splits =
            splits_for ~stream:r.stream_threads ~workgroups:(workgroups warps)
              ~threads ~tiles:(ceil_div tk keys)
          in
          Some { tc; mul; warps; keys; splits; kdims; vdims })
  | _ -> None

let plan r a =
  plan_of r ~vt:a.vt ~acc:a.acc ~heads:(numel a.lead * a.hk)
    ~grouped:(grouped a) ~tk:a.tk ~dk:a.dk ~dv:a.dv

let forward_tiles r vt ~q ~k ~dv =
  let n = Array.length q in
  let hq = q.(n - 3) and hk = k.(n - 3) in
  let groups = if hk = 0 then 1 else hq / hk in
  let heads = numel (Array.sub q 0 (n - 3)) * hk in
  plan_of r ~vt ~acc:(D.Any D.Float32) ~heads ~grouped:(q.(n - 2) * groups)
    ~tk:k.(n - 2) ~dk:q.(n - 1) ~dv
  |> Option.map (fun c -> (c.keys, c.splits))

(* The derivative's kernels

   The transposed derivative ({!Attention}), from the cotangents [ō] and [l̄se],
   recomputes each pair's weight from the call's [lse], [p = 2^(x·log₂e -
   lse·log₂e)], [0] where hidden or where [lse] is [-∞], and never stores one
   (FlashAttention-2's backward, Dao 2023, §3.2 and Algorithm 2, without its
   atomics; a dropped pair's [κ = 0] as FlashAttention's backward with dropout,
   Dao et al. 2022, Algorithm 4):

     δ   = ō·o - l̄se                    a kernel of one row a thread
     dP  = κ ō vᵀ      ds = p (dP - δ)   r̄ the pair program's transpose of ds
     q̄  = scale Σ_j r̄ k_j               by query rows, over their keys
     k̄  = scale Σ_i r̄ q_i               by keys, over their group's rows
     v̄  = Σ_i κ p ō_i

   Both kernels run their products on {!plan}'s unit: a warp holds [M]
   query rows ([dq]) or [M] keys ([dkdv]), the other side's tiles in
   workgroup memory. On a core that chains as {!core}'s, the warp's
   operands are in registers and [p] and [r̄], rounded once to the operands'
   dtype, are the [A] operands of the products they chain into, and where the
   target copies to workgroup memory asynchronously the next tile's copy runs
   under this one's products ({!tiles_of}); on FFMA its
   operands are copied a chunk at a time beside the tiles, each tile's, and
   [p] and [r̄] go through workgroup memory, in the accumulator. The keys' kernel
   computes [Sᵀ = K Qᵀ] and [dPᵀ = V ōᵀ], so that its accumulators chain
   along the rows it sums over. [k̄] and [v̄] share a launch where a count of
   a lane's registers is within a budget and take one each past it, and a sum
   past it alone is cut into blocks of columns, a block a workgroup, as the
   forward's values are ({!dplan}): no split changes a bit. Each sum runs in a
   fixed order, so the bits are the shapes' and the target's. Tiles skip as
   the forward's. *)

(* A derivative kernel's operands: {!args}'s, [o] being the kernel's first
   output and [lse] the call's, then the cotangent [ō] and the rows' [δ]. *)
type dargs = { x : args; bo : Ops.t; delta : Ops.t }

(* [dargs a ~outs xs] reads [xs]: [outs] outputs, then [q], [k], [v], the
   lengths and the starts where given, the captures, [lse], [ō] and [δ]. *)
let dargs a ~outs xs =
  let os = List.filteri (fun i _ -> i < outs) xs in
  let rest = List.filteri (fun i _ -> i >= outs) xs in
  match rest with
  | q :: k :: v :: rest ->
      let len, rest = next a.lengths rest in
      let start, rest = next a.starts rest in
      let nc = Array.length a.loads in
      let caps = Array.of_list (List.filteri (fun i _ -> i < nc) rest) in
      (match List.filteri (fun i _ -> i >= nc) rest with
      | [ lse; bo; delta ] ->
          let x =
            {
              o = List.hd os;
              lse;
              sum = None;
              q;
              k;
              v;
              table = None;
              rows = None;
              len;
              start;
              caps;
            }
          in
          (Array.of_list os, { x; bo; delta })
      | _ -> invalid_arg "Lower_attention: the derivative's arguments")
  | _ -> invalid_arg "Lower_attention: the derivative's arguments"

(* The pair of [row] and [key], [seen] where visible, of raw score [raw]: its
   score in base 2, [back ds], the score's cotangent [ds] read back to the
   scaled score by the program's transpose [tr], [0] where hidden, and whether
   it is kept. *)
let pair_back a x ~tr ~inside ~b ~row ~key ~seen raw =
  let acc = Arith.dtype a.acc in
  let ((coord, caps, s) as ops) = operands a x ~inside ~b ~row ~key ~ok:seen raw in
  let outs = outputs a ops in
  let x2 = base2 a ~seen outs in
  let back ds =
    match tr with
    | None -> fl acc 0.
    | Some tr ->
        let outs =
          Arith.scalar tr ~coord (Array.concat [ [| [ s ] |]; caps; [| [ ds ] |] ])
        in
        Ops.where seen (List.hd outs.(0)) (fl acc 0.)
  in
  (x2, back, kept outs)

(* A pair's weight from its row's [lse], [0] where hidden or [lse] is
   [-∞]. The guard is inside the exponential: around it, ptxas makes it a
   branch, moves no load of the tile over it, and holds in registers through
   the weights all that the later products read. *)
let weight acc ~seen ~x2 ~lse =
  let ninf = fl acc Float.neg_infinity in
  Ops.exp2
    (Ops.where
       (seen &&: Ops.ne lse ninf)
       (Ops.sub x2 (Ops.mul lse (fl acc ln2e)))
       ninf)

(* The columns [δ]'s kernel reads a step. *)
let delta_cols = 8

(* The kernel of [δ]: one thread a row, [ō·o] summed in column order, minus
   [l̄se]. Arguments: [δ], [o], [ō], [l̄se]. A step's columns are read under the
   row's gate alone, so that tolk joins the loads of neighbours wherever it
   knows them aligned, from where the operand's storage starts and how long
   its rows are. The columns past the last whole step follow the loop. *)
let delta_kernel a xs =
  match xs with
  | [ delta; o; bo; blse ] ->
      let acc = Arith.dtype a.acc in
      let rows = numel a.lead * a.hq * a.tq in
      let bq = simt_rows in
      let open Ops.O in
      let gr = range Global (Int (ceil_div rows bq)) 0 in
      let l = range Local (Int bq) 1 in
      let i = (gr * int bq) + l in
      let live = i < int rows in
      let r = Shape.placeholder ~slot:slot_m ~addrspace:Reg [ 1 ] acc in
      let init = st (Ops.after r [ gr; l ]) (int 0) (fl acc 0.) in
      let dot =
        if Stdlib.(a.dv = 0) then fl acc 0.
        else
          let term c =
            let at = (i * int a.dv) + c in
            Ops.cast (ld_gated bo at live) acc * Ops.cast (ld_gated o at live) acc
          in
          (* [sum] and the terms of [n] columns from [first], in their order. *)
          let add sum first n =
            List.fold_left ( + ) sum
              (List.init n (fun e -> term (first + int e)))
          in
          let steps = Stdlib.(a.dv / delta_cols) in
          let whole =
            if Stdlib.(steps = 0) then ld (Ops.after r [ init ]) (int 0)
            else
              let s = range Loop (Int steps) 2 in
              let r_s = Ops.after r [ init; s ] in
              let sum = add (ld r_s (int 0)) (s * int delta_cols) delta_cols in
              let summed = Ops.end_ (st r_s (int 0) sum) [ s ] in
              ld (Ops.after r [ summed ]) (int 0)
          in
          add whole (int Stdlib.(steps * delta_cols)) Stdlib.(a.dv mod delta_cols)
      in
      let v = dot - Ops.cast (ld_gated blse i live) acc in
      let store = Ops.store (Ops.index delta [ Ops.where live i Ops.invalid ]) v in
      let kernel = Ops.kernel_info ~name:"attention_delta" ~opts_to_apply:[] () in
      Ops.sink ~kernel [ Ops.end_ store [ gr; l ] ]
  | _ -> invalid_arg "Lower_attention: the δ kernel's arguments"

(* Which of [dkdv]'s outputs a launch computes. *)
type part = Both | Keys | Values

type dcore = {
  dtc : Tc.t;
  dmul : mul;  (* How a step of [dtc] multiplies. *)
  qwarps : int;  (* [dq]'s warps, of [M] rows each. *)
  qkeys : int;  (* [dq]'s keys a tile. *)
  kwarps : int;  (* [dkdv]'s warps, of [M] keys each. *)
  krows : int;  (* [dkdv]'s rows a tile. *)
  stages : int;  (* The tiles of either in workgroup memory ({!tiles_of}). *)
  kw : int;  (* The keys' and queries' dimensions, in whole steps of [K]. *)
  vw : int;  (* The values' and [ō]'s dimensions, in whole steps of [K]. *)
  kc : int * int;
      (* [kw]'s chunks ({!split}): one on a core, which holds a row operand
         in its lanes; on FFMA, whose row operand is a chunk's dimensions of
         four rows a lane, chunks it copies into workgroup memory. *)
  vc : int * int;  (* [vw]'s chunks. *)
  qcols : int * int;  (* [q̄]'s blocks of columns ({!block}). *)
  kv : (part * (int * int)) list;
      (* [dkdv]'s launches and their outputs' blocks of columns. *)
}

(* [block id (n, w)] is the ranges of a launch over [n] blocks of [w] columns
   of its output, a block a workgroup as the forward's, and the first column of
   the workgroup's: none and [0] for one block. Each block's workgroup computes
   the tile's scores and cotangents for itself. *)
let block id (n, w) =
  if n = 1 then ([], int 0)
  else
    let g = range Global (Int n) id in
    ([ g ], Ops.O.(g * int w))

(* [tiles_of ~stages ~jr ~inside ~tid ~threads ~n ~at ~shown ~stride operands]
   stages the tile of step [jr] of the tiles' loop for each operand [(src, buf,
   width, cols)], none where it has no column, and is the reader of an operand's
   [buf] ({!reader}): [n] rows, row [i] of step [s] where [at ~inside s ~within
   i] gives it ({!stage}).

   In one stage the tile is copied in its own step, which then waits for it. In
   two, [buf] holds two tiles and each step copies the next one's while its
   products run on its own, so that they hide the copies' latency:

     before the loop:  copy tile 0 into half 0; barrier
     step j:           copy tile j + 1 into half (j + 1) mod 2, where [shown]
                       compute on half j mod 2; barrier

   The copies ahead run outside the guards of step [j], whose tile may be
   hidden where the next is not. *)
let tiles_of ~stages ~jr ~inside ~tid ~threads ~n ~at ~shown ~stride operands =
  let open Ops.O in
  let copy inside ~ok step half =
    let at ~within i = at ~inside step ~within:(within &&: ok) i in
    Ops.group
      (List.concat_map
         (fun (src, buf, width, cols) ->
           if Stdlib.(width = 0) then []
           else
             stage ~row0:(half * int n) ~tid ~threads ~n ~at ~stride
               (inside src) (inside buf) ~width ~first:(int 0) ~cols)
         operands)
  in
  let half, copied =
    if Stdlib.(stages = 1) then (int 0, copy inside ~ok:(bool true) jr (int 0))
    else
      let next = jr + int 1 in
      let ahead = copy Fun.id ~ok:(shown next) next (next % int 2) in
      ( Ops.after (jr % int 2) [ ahead ],
        copy Fun.id ~ok:(bool true) (int 0) (int 0) )
  in
  fun buf ~w ~row ~dim ->
    reader ~stride
      (inside (Ops.after buf [ copied ]))
      ~w
      ~row:((half * int n) + row)
      ~dim

(* [copied_rows u ~tid ~threads ~n ~at ~stride ~inside ~pin src buf ~width
   ~cols ~row0 first] is, on FFMA, the [A] operand ({!step_operand}) of the
   chunk of [cols] columns from [first] of a row operand of [n] rows of
   [src] that [at] reads ({!stage}): the chunk copied into [buf] and read at
   a lane's rows [row0 + r]. The copy is written through the ranges [pin],
   the tiles', as X2 states a row operand's copy, a chunk a tile: the
   operand's rows are every tile's, so that a copy that named no range of
   the tiles' loop could be placed once before it. Here no other copy
   writes [buf], so that copy would be right; the pin keeps one rule for
   every copy into workgroup memory, which the loop law of the suites
   holds, rather than an exception at one chunk. *)
let copied_rows u ~tid ~threads ~n ~at ~stride ~inside ~pin src buf ~width
    ~cols ~row0 first =
  let staged =
    stage ~tid ~threads ~n ~at ~stride (inside src)
      (Ops.after (inside buf) pin)
      ~width ~first ~cols
  in
  let b = Ops.after buf [ Ops.group staged ] in
  Read
    (fun k0 ->
      Shape.stack
        (List.init u.f.ea (fun e ->
             reader ~stride b ~w:cols
               ~row:Ops.O.(row0 + coord u.tc.frag_a Mb u.lane e)
               ~dim:Ops.O.(k0 + coord u.tc.frag_a Kb u.lane e))))

(* The chunk dots' [B] reader from a tile staged whole, at the chunk from
   [first]: on a core the tile itself, of one chunk. *)
let chunk_of (u : product_unit) tile first =
  match u.mul with
  | Wmma _ -> tile
  | Fma -> fun ~row ~dim -> tile ~row ~dim:Ops.O.(first + dim)

(* [values a ~ntiles ~ec acc f] is [f ()], [dP]'s accumulators, or zeros
   where the values have no column: a call of [lse] alone reads no value and
   no [ō]. *)
let values a ~ntiles ~ec acc f =
  if a.dv = 0 then Array.init ntiles (fun _ -> Array.make ec (fl acc 0.))
  else f ()

(* By rows: [q̄] of the rows a workgroup holds, over each tile of keys. A
   warp holds [M] rows, their [Q] and [ō] operands in registers a chunk of
   dimensions at a time; the tile's keys and values are staged in
   workgroup memory. Arguments: [q̄], then {!dargs}'s. *)
let core_dq c a tr xs =
  let kt = fst c.kc * snd c.kc and vt_ = fst c.vc * snd c.vc in
  let os, d = dargs a ~outs:1 xs in
  let x = d.x in
  let tc = c.dtc and bk = c.qkeys in
  let f = facts tc in
  let n_ = f.n_ and m_ = f.m_ and k_ = f.k_ in
  let acc = Arith.dtype a.acc and vt = Ops.dtype x.q in
  let ntiles = bk / n_ and vsteps = bk / k_ and dtiles = snd c.qcols / n_ in
  let bq = c.qwarps * m_ in
  let gr = grouped a in
  let tiles_q = ceil_div gr bq in
  let threads = c.qwarps * f.lanes in
  let open Ops.O in
  let b, gtr, kh, group = groups ~local:true a tiles_q in
  let gt = int Stdlib.(tiles_q - 1) - gtr in
  let gc, first_col = block 2 c.qcols in
  let warp = range Local (Int c.qwarps) 3 in
  let lane = range Warp (Int f.lanes) 4 in
  let u = { f; tc; mul = c.dmul; lane } in
  let tid = (warp * int f.lanes) + lane in
  let base = (gt * int bq) + (warp * int m_) in
  let row_of r = row_at a ~b ~kh (base + r) in
  let sp = span a x b in
  let from, tiles = run_tiles ~tk:a.tk ~bk ~splits:1 ~gs:None sp in
  let jr = range Loop (Sym tiles) 5 in
  (* The tile of step [s]: past the start's tile where the call has starts. *)
  let tile_at s = match sp.start with None -> s | Some _ -> from + s in
  let at = group @ gc @ [ warp; lane ] in
  (* A row operand of the chunk from column [first], at a step's first
     coordinate [k0]. *)
  let operands buf width first =
    Read
      (fun k0 ->
        Shape.stack
          (List.init f.ea (fun e ->
               let r = row_of (coord tc.frag_a Mb lane e) in
               let col = first + k0 + coord tc.frag_a Kb lane e in
               ld_gated buf
                 ((r.index * int width) + col)
                 (r.live &&: (col < int width)))))
  in
  (* The workgroup's row [i]: whether it is one, and its index. *)
  let rows_at ~within i =
    let r = row_at a ~b ~kh ((gt * int bq) + i) in
    (within &&: r.live, r.index)
  in
  (* Each row slot's [lse] and [δ]. *)
  let per_slot buf =
    Array.init f.slots (fun s ->
        let r = row_of (coord tc.frag_c Mb lane (f.first_of s)) in
        ld_gated buf r.index r.live)
  in
  let lses = per_slot x.lse and deltas = per_slot d.delta in
  (* The lane's element [i] of [q̄]. *)
  let elem i =
    let e = Stdlib.(i mod f.ec) and t = Stdlib.(i / f.ec) in
    let r = row_of (coord tc.frag_c Mb lane e) in
    let col =
      first_col + column u ~tiles:dtiles t (coord tc.frag_c Nb lane e)
    in
    (r.live &&: (col < int a.dk), (r.index * int a.dk) + col)
  in
  let size = Stdlib.(dtiles * f.ec) in
  let g = sums acc ~slot:slot_acc ~size ~at ~jr in
  let stride = row u.mul vt in
  let ks =
    Shape.placeholder ~slot:slot_ks ~addrspace:Local
      [ Stdlib.(c.stages * bk * stride kt) ]
      vt
  in
  let vs =
    Shape.placeholder ~slot:slot_vs ~addrspace:Local
      [ Stdlib.(c.stages * bk * stride vt_) ]
      vt
  in
  let rs =
    Shape.placeholder ~slot:slot_rbar ~addrspace:Local
      [ Stdlib.(bq * row u.mul tc.dtype_in bk) ]
      tc.dtype_in
  in
  (* On FFMA, the chunks of the rows' [Q] and [ō]. *)
  let qrows =
    Shape.placeholder ~slot:slot_qrows ~addrspace:Local
      [ Stdlib.(bq * stride (snd c.kc)) ]
      vt
  in
  let orows =
    Shape.placeholder ~slot:slot_orows ~addrspace:Local
      [ Stdlib.(bq * stride (snd c.vc)) ]
      vt
  in
  let key s i = (tile_at s * int bk) + i in
  let keys_at ~inside s ~within kl =
    let ky = key s kl in
    key_at a x ~inside ~b ~kh ~within:(within &&: holds sp ky) ky
  in
  let rows =
    let first = gt * int bq in
    ( first,
      Ops.minimum (first + int Stdlib.(bq - 1)) (int Stdlib.(gr - 1)) )
  in
  let keys s = (key s (int 0), key s (int Stdlib.(bk - 1))) in
  let pairs =
    lane_pairs ~tiles:ntiles ~ec:f.ec (fun nt e ->
        let kl = int Stdlib.(nt * n_) + coord tc.frag_c Nb lane e in
        (row_of (coord tc.frag_c Mb lane e), key jr kl))
  in
  let body inside seen =
    let tile =
      tiles_of ~stages:c.stages ~jr ~inside ~tid ~threads ~n:bk ~at:keys_at
        ~shown:(fun s -> shows a x ~b ~kh ~rows ~keys:(keys s))
        ~stride
        [ (x.k, ks, a.dk, kt); (x.v, vs, a.dv, vt_) ]
    in
    let k_tile = tile ks ~w:kt in
    (* A row operand of [width] columns of [src]: on a core loaded in the
       lanes, on FFMA copied into [buf] a chunk of [cols] at a time. *)
    let rows src buf width cols =
      match u.mul with
      | Wmma _ -> operands src width
      | Fma ->
          copied_rows u ~tid ~threads ~n:bq ~at:rows_at ~stride ~inside ~pin:[ jr ]
            src buf ~width ~cols ~row0:(warp * int m_)
    in
    (* S = Q Kᵀ and dP = ō Vᵀ, each tile of [N] keys an accumulator. *)
    let dots slot id chunks ops tile =
      dots u ~acc ~slot ~id ~inside ~at:(jr :: at) ~tiles:ntiles chunks ops
        (chunk_of u tile)
    in
    let s = dots slot_s 13 c.kc (rows x.q qrows a.dk (snd c.kc)) k_tile in
    let dp =
      values a ~ntiles ~ec:f.ec acc (fun () ->
          dots slot_dp 14 c.vc
            (rows d.bo orows a.dv (snd c.vc))
            (tile vs ~w:vt_))
    in
    let rbar =
      Array.init ntiles (fun nt ->
          Array.init f.ec (fun e ->
              let sl = f.slot_of e in
              let i = Stdlib.((nt * f.ec) + e) in
              let r, ky = pairs.(i) and vis = seen.(i) in
              let x2, back, kept =
                pair_back a x ~tr ~inside ~b ~row:r ~key:ky ~seen:vis s.(nt).(e)
              in
              let p = weight acc ~seen:vis ~x2 ~lse:lses.(sl) in
              let dp = dropped acc ~kept dp.(nt).(e) in
              back (Ops.where vis (p * (dp - deltas.(sl))) (fl acc 0.))))
    in
    (* q̄ += r̄ K, [K] read along its keys. *)
    let chained, ra = chain_a u ~inside ~tile:(rs, warp * int m_) rbar in
    accumulate u g ~id:15 ~inside ~tiles:dtiles ~steps:vsteps
      ~scale:(fun _ v -> v)
      (ra (Ops.group chained))
      (fun ~row ~col -> k_tile ~row ~dim:(first_col + col))
  in
  let loop =
    Ops.end_
      (skipping a x ~at:(jr :: at) ~b ~kh ~span:sp ~rows ~keys:(keys jr)
         ~over:[ (warp, c.qwarps); (lane, f.lanes) ]
         ~ids:(7, 8, 9) pairs body)
      [ jr ]
  in
  let stores =
    Ops.group
      (List.init size (fun i ->
           let ok, at = elem i in
           let v = g.out loop i * fl acc a.scale in
           Ops.store (Ops.index os.(0) [ Ops.where ok at Ops.invalid ]) (Ops.cast v vt)))
  in
  let kernel = Ops.kernel_info ~name:"attention_dq" ~opts_to_apply:[] () in
  Ops.sink ~kernel [ Ops.end_ stores at ]

(* By keys: [k̄] and [v̄] of the keys a workgroup holds, over each tile of
   their group's rows. A warp holds [M] keys, their [K] and [V] operands in
   registers a chunk of dimensions at a time; the tile's query rows and
   their [ō] are staged in workgroup memory. Arguments: [k̄] and [v̄], or the
   one the launch computes, in blocks [cols] of columns, then {!dargs}'s. *)
let core_dkdv c a tr (part, cols) xs =
  let want_k = part <> Values and want_v = part <> Keys in
  let kt = fst c.kc * snd c.kc and vt_ = fst c.vc * snd c.vc in
  let os, d = dargs a ~outs:(if part = Both then 2 else 1) xs in
  let os = if part = Both then os else [| os.(0); os.(0) |] in
  let x = d.x in
  let tc = c.dtc and br = c.krows in
  let f = facts tc in
  let n_ = f.n_ and m_ = f.m_ and k_ = f.k_ in
  let acc = Arith.dtype a.acc and vt = Ops.dtype x.q in
  let ntiles = br / n_ and rsteps = br / k_ in
  let columns w = if part = Both then w else snd cols in
  let dtiles = columns c.kw / n_ and ctiles = columns c.vw / n_ in
  let bkk = c.kwarps * m_ in
  let gr = grouped a in
  let tiles_k = ceil_div a.tk bkk in
  let tiles_r = ceil_div gr br in
  let threads = c.kwarps * f.lanes in
  let open Ops.O in
  let b, gt, kh, group = groups ~local:true a tiles_k in
  let gc, first_col = block 2 cols in
  let warp = range Local (Int c.kwarps) 3 in
  let lane = range Warp (Int f.lanes) 4 in
  let u = { f; tc; mul = c.dmul; lane } in
  let tid = (warp * int f.lanes) + lane in
  let k0 = gt * int bkk in
  let base = k0 + (warp * int m_) in
  let sp = span a x b in
  (* A tile of keys past the row's length, or before its start, sees no row. *)
  let reached =
    match sp.start with
    | None -> k0 < sp.len
    | Some s -> k0 < sp.len &&: (s < k0 + int bkk)
  in
  let jr = range Loop (Sym (Ops.where reached (int tiles_r) (int 0))) 5 in
  let at = group @ gc @ [ warp; lane ] in
  let key_of_m r = base + r in
  (* A key operand of the chunk from column [first], at a step's first
     coordinate [k0]. *)
  let operands buf width first =
    Read
      (fun k0 ->
        Shape.stack
          (List.init f.ea (fun e ->
               let ky = key_of_m (coord tc.frag_a Mb lane e) in
               let ok, at =
                 key_at a x ~inside:Fun.id ~b ~kh ~within:(holds sp ky) ky
               in
               let col = first + k0 + coord tc.frag_a Kb lane e in
               ld_gated buf ((at * int width) + col) (ok &&: (col < int width)))))
  in
  (* The workgroup's key [i]: whether it is read, and its row. *)
  let keys_at ~within i =
    let ky = k0 + i in
    key_at a x ~inside:Fun.id ~b ~kh ~within:(within &&: holds sp ky) ky
  in
  (* The lane's element [i] of an output of [width] columns. *)
  let elem ~tiles width i =
    let e = Stdlib.(i mod f.ec) and t = Stdlib.(i / f.ec) in
    let ky = key_of_m (coord tc.frag_c Mb lane e) in
    let col = first_col + column u ~tiles t (coord tc.frag_c Nb lane e) in
    ( ky < int a.tk &&: (col < int width),
      (((((b * int a.hk) + kh) * int a.tk) + ky) * int width) + col )
  in
  let gk = lazy (sums acc ~slot:slot_acc ~size:Stdlib.(dtiles * f.ec) ~at ~jr) in
  let gv = lazy (sums acc ~slot:slot_sum ~size:Stdlib.(ctiles * f.ec) ~at ~jr) in
  let stride = row u.mul vt in
  let qs =
    Shape.placeholder ~slot:slot_ks ~addrspace:Local
      [ Stdlib.(c.stages * br * stride kt) ]
      vt
  in
  let dos =
    Shape.placeholder ~slot:slot_vs ~addrspace:Local
      [ Stdlib.(c.stages * br * stride vt_) ]
      vt
  in
  (* On FFMA, the chunks of the keys' [K] and [V]. *)
  let krows =
    Shape.placeholder ~slot:slot_qrows ~addrspace:Local
      [ Stdlib.(bkk * stride (snd c.kc)) ]
      vt
  in
  let vrows =
    Shape.placeholder ~slot:slot_orows ~addrspace:Local
      [ Stdlib.(bkk * stride (snd c.vc)) ]
      vt
  in
  (* [p]'s and [r̄]'s tiles, where they chain through workgroup memory. *)
  let chained slot =
    Shape.placeholder ~slot ~addrspace:Local
      [ Stdlib.(bkk * row u.mul tc.dtype_in br) ]
      tc.dtype_in
  in
  let row s i = row_at a ~b ~kh ((s * int br) + i) in
  let rows_at ~inside:_ s ~within rl =
    let r = row s rl in
    (within &&: r.live, r.index)
  in
  let rows s =
    let first = s * int br in
    ( first,
      Ops.minimum (first + int Stdlib.(br - 1)) (int Stdlib.(gr - 1)) )
  in
  let keys = (k0, k0 + int Stdlib.(bkk - 1)) in
  let pairs =
    lane_pairs ~tiles:ntiles ~ec:f.ec (fun nt e ->
        let rl = int Stdlib.(nt * n_) + coord tc.frag_c Nb lane e in
        (row jr rl, key_of_m (coord tc.frag_c Mb lane e)))
  in
  let body inside seen =
    let tile =
      tiles_of ~stages:c.stages ~jr ~inside ~tid ~threads ~n:br ~at:rows_at
        ~shown:(fun s -> shows a x ~b ~kh ~rows:(rows s) ~keys)
        ~stride
        [ (x.q, qs, a.dk, kt); (d.bo, dos, a.dv, vt_) ]
    in
    let q_tile = tile qs ~w:kt and o_tile = tile dos ~w:vt_ in
    (* A key operand of [width] columns of [src]: on a core loaded in the
       lanes, on FFMA copied into [buf] a chunk of [cols] at a time. *)
    let keys src buf width cols =
      match u.mul with
      | Wmma _ -> operands src width
      | Fma ->
          copied_rows u ~tid ~threads ~n:bkk ~at:keys_at ~stride ~inside ~pin:[ jr ]
            src buf ~width ~cols ~row0:(warp * int m_)
    in
    (* Sᵀ = K Qᵀ and dPᵀ = V ōᵀ, each tile of [N] rows an accumulator. *)
    let dots slot id chunks ops tile =
      dots u ~acc ~slot ~id ~inside ~at:(jr :: at) ~tiles:ntiles chunks ops
        (chunk_of u tile)
    in
    let s = dots slot_s 13 c.kc (keys x.k krows a.dk (snd c.kc)) q_tile in
    let dp =
      if want_k then
        values a ~ntiles ~ec:f.ec acc (fun () ->
            dots slot_dp 14 c.vc (keys x.v vrows a.dv (snd c.vc)) o_tile)
      else [||]
    in
    let weights =
      Array.init ntiles (fun nt ->
          Array.init f.ec (fun e ->
              let i = Stdlib.((nt * f.ec) + e) in
              let r, ky = pairs.(i) and vis = seen.(i) in
              let x2, back, kept =
                pair_back a x ~tr ~inside ~b ~row:r ~key:ky ~seen:vis s.(nt).(e)
              in
              let lse = ld_gated (inside x.lse) r.index r.live in
              let p = weight acc ~seen:vis ~x2 ~lse in
              let pv = dropped acc ~kept p in
              if not want_k then (pv, pv)
              else
                let delta = ld_gated (inside d.delta) r.index r.live in
                let dp = dropped acc ~kept dp.(nt).(e) in
                (pv, back (Ops.where vis (p * (dp - delta)) (fl acc 0.)))))
    in
    let p = Array.map (Array.map fst) weights and rbar = Array.map (Array.map snd) weights in
    (* v̄ += Pᵀ ō and k̄ += r̄ᵀ Q, the staged rows read along the rows. *)
    let add s ~tiles ~slot ~id ops read =
      let staged, oa =
        chain_a u ~inside ~tile:(chained slot, warp * int m_) ops
      in
      accumulate u s ~id ~inside ~tiles ~steps:rsteps
        ~scale:(fun _ v -> v)
        (oa (Ops.group staged))
        (fun ~row ~col -> read ~row ~dim:(first_col + col))
    in
    Ops.group
      ((if want_v then
          [ add (Lazy.force gv) ~tiles:ctiles ~slot:slot_p ~id:15 p o_tile ]
        else [])
      @
      if want_k then
        [ add (Lazy.force gk) ~tiles:dtiles ~slot:slot_rbar ~id:16 rbar q_tile ]
      else [])
  in
  let loop =
    Ops.end_
      (skipping a x ~at:(jr :: at) ~b ~kh ~span:sp ~rows:(rows jr) ~keys
         ~over:[ (warp, c.kwarps); (lane, f.lanes) ]
         ~ids:(7, 8, 9) pairs body)
      [ jr ]
  in
  let stores out g ~tiles ~width scale =
    Ops.group
      (List.init
         Stdlib.(tiles * f.ec)
         (fun i ->
           let ok, at = elem ~tiles width i in
           let v = g.out loop i in
           let v = match scale with Some s -> v * fl acc s | None -> v in
           Ops.store (Ops.index out [ Ops.where ok at Ops.invalid ]) (Ops.cast v vt)))
  in
  let kernel = Ops.kernel_info ~name:"attention_dkdv" ~opts_to_apply:[] () in
  Ops.sink ~kernel
    [
      Ops.end_
        (Ops.group
           ((if want_k then
               [ stores os.(0) (Lazy.force gk) ~tiles:dtiles ~width:a.dk (Some a.scale) ]
             else [])
           @
           if want_v then
             [ stores os.(1) (Lazy.force gv) ~tiles:ctiles ~width:a.dv None ]
           else []))
        at;
    ]

(* The most dimensions of keys or values the derivative's FFMA kernels take:
   past them the default takes 0.3 to 0.7 of their time. *)
let derivative_dims = 160

(* The most 32-bit registers of accumulators a lane of the derivative's FFMA
   kernels holds, a fit of sm_89's ptxas, not a model of it: float32 in
   float64 at 145 to 160 dimensions, in tiles of 16, holds 192 and spilled
   48 bytes in its q̄ kernel; float64's, in tiles of 8, 176 and none. Beside
   the accumulators, ptxas keeps 48 to 158 registers. *)
let lane_accumulators = 176

(* The registers of a thread that a core's budget leaves out of {!dplan}'s
   count of a lane's accumulators and operands, 240 of sm_89's 255, a fit to
   ptxas: at the widths of 112 to 352 dimensions compiled, kernels that count at
   most 232 spill nothing, those at 240, of 224 and 352 dimensions, 8 to 48
   bytes a lane, and those at 256, 104 to 136. Over 8 heads of 2048 rows a
   gradient under a budget of 224 takes 1.22 times as long at 224 dimensions,
   causal 1.13, and 1.09 at 144, causal 1.17; under one of 256 it takes 0.81 of
   the time at 240, but causal 1.2 times as long. *)
let lane_spare = 15

(* The most blocks of columns a core's sum is cut into. Each past the first
   computes [S] and [dP] again. At 352 dimensions [q̄] and [k̄] take 4 and a
   gradient over 8 heads of 2048 rows 0.92 of the default's time, causal 0.64;
   at 384 they would take 6, and 1.36 of it, causal 0.85. *)
let core_blocks = 4

let wide a = a.dk > 64 || a.dv > 64

(* Where the default's stored weights cost less than the FFMA kernels'
   recomputation. Past 64 dimensions the kernels compute [S] and [dP] for each
   launch, seven products a pair or eight where [k̄] and [v̄] are apart, where
   the default computes five, as tolk's contractions over the weights and their
   cotangents it stores, [heads · rows · keys] elements of the accumulator
   each. Those contractions sum over a head's keys ([q̄]) or rows ([k̄] and
   [v̄]), and from {!default_keys} of them they run at their full rate, at
   about 0.6 ms a product where the kernels take 0.85; at 64 a product takes
   2.7 times as long, and below that bound the kernels keep every call. The
   default's products take the head's dimensions in vectors of 4; at 110 one
   of its contractions runs without them, 7.0 ms against 1.1 for the other
   two, and it loses at any length. So the default takes calls of whole
   vectors and long heads while
   its weights hold at most {!default_weights} bytes; beyond, the kernels,
   which store no weight, keep the footprint linear in the keys. On fudge's
   RTX 5000 Ada, float32 over 8 heads of 160 dimensions (an equal count of
   pairs at each length), the backward took the kernels' 6.25, 6.18, 6.15
   and 6.89 ms against the default's 3.88, 3.54, 3.52 and 3.39 at 256, 512,
   1024 and 2048 rows, causal 4.36-4.28 against 3.85-3.34, and float64 at
   2048 104 against 69 ms; at 110 dimensions the kernels' 4.24 and 4.65
   against 11.6 and 11.0 ms at 512 and 2048 rows. Over 4096 batches of 4
   heads of 64 rows the default takes 19 ms against 21, but at 40 rows 15
   against 13 and with tessera's key bias at 64 rows 26 against 22. *)
let default_keys = 256

(* The weights the default stores at most: a bound on its memory, not its
   speed, which wins at every length measured. On fudge's RTX 5000 Ada, over
   8 heads of 160 dimensions, the backward took 11.3 ms against the kernels'
   24.1 at 4096 rows (512 MiB of weights), 44.4 against 99.8 at 8192 (2 GiB)
   and causal at 4096 11.0 against 14.2, holding 4.5 GB at 8192 where the
   kernels hold 0.17. The bound is the largest weights measured. *)
let default_weights = 1 lsl 31

(* Whether the default computes [a]'s derivative in less time than the FFMA
   kernels. *)
let defaults a ~acc =
  let weights = numel a.lead * a.hq * a.tq * a.tk * Dtype.itemsize acc in
  a.dk > derivative_dims
  || a.dv > derivative_dims
  || wide a
     && a.dk mod 4 = 0
     && a.dv mod 4 = 0
     && min a.tk (grouped a) >= default_keys
     && weights <= default_weights

(* The most keys or rows a tile of the derivative's kernels holds: 32, or 16
   where [wide], and at least a whole step of the core's [N] and [K], of which
   the kernels loop [tile / k] and [tile / n] times. Less would run no product
   and leave every cotangent zero: CDNA 4's K is 32. A long tile waits for fewer
   copies and holds more accumulators of scores in registers. So tiles are short
   where they would spill, past 64 dimensions, and where the copies run under
   another tile's products ({!dplan}). *)
let derivative_tile tc ~wide =
  let n, _, k = Tc.dims tc in
  max (if wide then 16 else 32) (max n k)

(* [dplan renderer a] is the derivative's kernels' shape for [a] on
   [renderer]'s target, if it takes them: {!plan}'s unit, dense keys, [o] of
   the query's dtype, no load whose cotangent is asked for, values of no column
   included (an lse-only call, whose [v̄] has no element), and launches that
   fit: what one declares in workgroup memory fits there, and a count of a
   lane's registers, its accumulators of its sums and of a tile's products and
   on a core its operands, is within a budget, {!lane_accumulators} or on a
   core the thread's registers less {!lane_spare}. The count leaves out what
   the compiler holds beside them, so a launch that fits may spill.

   [k̄] and [v̄] take one launch where that fits, which computes [S] once for
   both and reads the operands from device memory once, and one each
   elsewhere, where [v̄]'s holds none of [V]'s operands: on sm_89's core one to
   144 dimensions. A core's sum whose columns do not fit is cut into the fewest
   blocks that do, to {!core_blocks}: [q̄] and [k̄] to 224 dimensions in one, to
   288 in two, to 320 in three and to 352 in four, and [v̄] to 288 in one. Past
   that the default computes it. Reading the operands again for each tile, a
   chunk of dimensions at a time as the forward does, in place of blocks took
   1.3 to 1.8 times as long at 256. Warps that shared their rows and added
   partial scores through workgroup memory, which compute [S] and [dP] once,
   took as long as blocks: their shorter steps no longer cover a tile's copies.

   On mochi's RTX 5000 Ada, the kernels of a bfloat16 gradient, its forward's
   included, took in us, first with [k̄] and [v̄] apart to 128 dimensions and
   the default past 160, then as here:

                             80    112   128   208    256    320
     8 heads of 2048 rows    484   630   731   4478   4215   5097
                             411   556   640   1232   2048   3525
     causal                  454   548   605   4235   3973   4715
                             382   462   532    922   1431   2361
     1024 batches of 4       1790  2560  2934  4922   5270
       heads of 64 rows      1562  2253  2588  4766   5811

   Those of 1024 batches pass the L2 cache, and their time is the operands'
   way from device memory, which each launch makes: the default, which makes it
   fewer times, takes 0.84 to 1.03 of the kernels' time at 64 and 40 rows past
   176 dimensions, and 0.92 at 40 rows of 160. The kernels keep those calls,
   whose weights the default stores.

   On a tensor core a warp holds its operands, its accumulators and those of a
   tile in registers, and two workgroups of 4 warps share a compute unit. With
   two tiles in workgroup memory its tiles hold 16 keys or rows. There are two
   where every copy is asynchronous: on a target that has such copies, of 16
   bytes each, for rows of a whole number of them, and where they fit, at 352
   dimensions in 46 of sm_89's 48 KiB. On mochi, the kernels of a gradient over
   8 heads of 2048 bfloat16 rows took 351 us with two tiles of 16 and 347 with
   one of 32 at 64 dimensions, causal 322 and 314; at 128, 643 and with one of
   16 675, causal 525 and 562. At 110, whose rows end in 12 bytes that a thread
   copies and waits for, two and one took 636 each, causal 518 and 501; on FFMA
   at 64, whose threads copy their own operands too, 3.02 and 2.74 ms. Two tiles
   of 32 took 342 at 64, causal 298, and 629 at 128, causal 533; two of 64 at
   64, 351 and 309; 8 warps 1.1 to 1.3 times as long, 2 warps 1 to 1.25.

   FFMA copies two row operands a chunk at a time beside the two tiles it
   stages whole, so its chunks hold half the forward's bytes, and at most the
   forward's once a step converts them to the accumulator. A 16-bit query's
   chunks in float64 at 64 dimensions (d128) and at 48 (d144) spilled 12 to 40
   bytes at 255 registers, causal, in tiles of 16 and of 8; at 32 dimensions
   nothing spills at any width. To 64 dimensions it takes one launch in tiles as
   short as 8 rather than two (float64 at 48, 906 and 990 us), and past 64 two
   in tiles of 16 rather than one of 8 (float32 at 150, 8.1 and 9.3 ms).
   On sm_89, ptxas 13.4 spills nothing inside a chunk's or a step's loop at any
   width. Four kernels of a 16-bit query in float64 (dq at d16 causal in tiles
   of 32, d56 causal in 16; f16's dkdv at d72 causal in 16) hold 168 registers
   whatever -maxrregcount, and store 4 bytes before the tiles' loop and reload
   them once a tile.

   Elsewhere the default's contractions compute it. A page's keys sum over
   every lead index that reads the page, and a float load's cotangent has any
   of the pair loop's axes: each a sum across workgroups into storage no
   workgroup owns, which a kernel takes an atomic or a further pass for.
   At 8 heads of 2048 bfloat16 rows of 64 on the RTX 5000 Ada, paged keys take
   3.55 ms and a differentiated capture 2.84 ms, against the kernels' 0.65 ms
   and 0.79 ms with the capture constant.
   float32 and float64, and a 16-bit query no chaining core takes, run on
   {!plan}'s FFMA micro-tile, not on CUDA's float32 core, which rounds its
   inputs to tf32's ten mantissa bits, outside float32's bound. A SIMT
   backward was not built: per pair it takes
   two products and three sums where the forward's SIMT kernel, 1.6 ms at 8
   heads of 2048 rows of 64 on the RTX 5000 Ada, takes two products and one
   sum, against 2.7 ms for the default's five contractions. Forward mode takes
   five products a tile; kernels of its own, in several launches as [dkdv]
   past 64 dimensions, were not built, and the default takes 4.0 ms at those
   shapes in bfloat16. *)
let dplan (r : Renderer.t) a ~marked =
  let vt = Arith.dtype a.vt and acc = Arith.dtype a.acc in
  match plan r a with
  | Some c
    when Option.is_none a.paged
         && (not (Array.exists Fun.id marked))
         && Dtype.equal (Arith.dtype a.out) vt
         && a.dk > 0
         && (c.mul <> Fma || not (defaults a ~acc)) ->
      let n, m, k = Tc.dims c.tc and isz = Dtype.itemsize in
      let core = match c.mul with Wmma _ -> true | Fma -> false in
      let step = max n k and stride = row c.mul vt in
      let kw = ceil_div a.dk step * step and vw = ceil_div a.dv step * step in
      let rows = if core then 4 * m else ffma_rows / m * m in
      let threads = rows / m * Tc.threads c.tc in
      let kc, vc =
        if core then ((1, kw), (1, vw))
        else
          let most = min (chunk_bytes / 2 / isz vt) (chunk_bytes / isz acc) in
          (split ~step:k ~most kw, split ~step:k ~most vw)
      in
      (* What a launch that multiplies the rows of [ops] by tiles of [t] keys or
         rows, [stages] of them staged, and chains [sums] products declares in
         workgroup memory: the tiles, on FFMA the chunks of [ops] and the
         chained weights and cotangents, and the vote's [int] a thread and a
         warp. *)
      let bytes (stages, t) ~ops ~sums =
        let chunks =
          if core then 0
          else List.fold_left (fun s (_, w) -> s + stride w) 0 ops
        in
        (stages * t
        * (stride (fst kc * snd kc) + stride (fst vc * snd vc))
        * isz vt)
        + (rows * chunks * isz vt)
        + (if core then 0 else sums * rows * row c.mul acc t * isz acc)
        + ((threads + (rows / m)) * 4)
      in
      (* The count of a lane's 32-bit registers in a launch: its accumulators of
         [cols] columns of its sums and of two products of a tile of [t], the
         scores and [dP] or the weights, and on a core its operands of [ops]. *)
      let elems (f : Tc.fragment) = 1 lsl List.length f.elements in
      let registers t ~ops ~cols =
        let held = List.fold_left (fun s (n, w) -> s + (n * w)) 0 ops in
        ((elems c.tc.frag_c * ((cols + (2 * t)) / n) * isz acc)
        + if core then elems c.tc.frag_a * (held / k) * isz vt else 0)
        / 4
      in
      (* The registers a lane has for them. On a core of a target whose count
         tolk does not state, Metal's and AMD's, what [q̄] holds at
         {!derivative_dims} in one block, 88 of Apple's 128: unmeasured. *)
      let room t =
        match (c.mul, r.thread_registers) with
        | Fma, _ -> lane_accumulators
        | Wmma _, Some n -> n - lane_spare
        | Wmma _, None ->
            registers t ~ops:[ (2, derivative_dims) ] ~cols:derivative_dims
      in
      (* The fewest blocks of [width] columns at which a launch fits. *)
      let blocks ((_, t) as tiles) ~ops ~sums width =
        if bytes tiles ~ops ~sums > r.shared_max then None
        else
          List.find_map
            (fun b ->
              let w = ceil_div (ceil_div width b) step * step in
              if registers t ~ops ~cols:w <= room t then Some (b, w) else None)
            (List.init (if core then core_blocks else 1) succ)
      in
      let both = [ kc; vc ] in
      let together tiles =
        match blocks tiles ~ops:both ~sums:2 (kw + vw) with
        | Some (1, _) as one when a.dv > 0 ->
            Option.map (fun cols -> [ (Both, cols) ]) one
        | _ -> None
      and apart tiles =
        match
          ( blocks tiles ~ops:both ~sums:1 kw,
            blocks tiles ~ops:[ kc ] ~sums:1 vw )
        with
        | Some ks, Some _ when a.dv = 0 -> Some [ (Keys, ks) ]
        | Some ks, Some vs -> Some [ (Keys, ks); (Values, vs) ]
        | _ -> None
      in
      let shape launches ((stages, t) as tiles) =
        match (blocks tiles ~ops:both ~sums:1 kw, launches tiles) with
        | Some qcols, Some kv ->
            let warps n = max 1 (min (rows / m) (ceil_div n m)) in
            Some
              {
                dtc = c.tc;
                dmul = c.mul;
                qwarps = warps (grouped a);
                qkeys = t;
                kwarps = warps a.tk;
                krows = t;
                stages;
                kw;
                vw;
                kc;
                vc;
                qcols;
                kv;
              }
        | _ -> None
      in
      let wide = wide a and tile = derivative_tile c.tc in
      let tiles =
        let copied d = d * isz vt mod 16 = 0 in
        match c.mul with
        | Wmma _ when r.async_copy && copied a.dk && copied a.dv ->
            [ (2, tile ~wide:true); (1, tile ~wide) ]
        | Wmma _ -> [ (1, tile ~wide) ]
        | Fma ->
            List.filter_map
              (fun t ->
                if t <= tile ~wide && t mod n = 0 && t mod k = 0 then
                  Some (1, t)
                else None)
              [ 32; 16; 8 ]
      in
      List.find_map
        (fun tiles ->
          match shape together tiles with
          | None when wide || a.dv = 0 -> shape apart tiles
          | one -> one)
        tiles
  | _ -> None

(* Operands *)

(* [invariant u] is, for each axis of [u], whether [u]'s elements do not
   depend on the index along it: an axis an expansion adds, and one of a
   single element. Where a view's movements are not followed, an axis is
   taken to vary. *)
let rec invariant u =
  let s = Shape.shape u in
  let single = List.map (fun d -> Shape.Sint.equal d (Int 1)) s in
  let follow =
    match Ops.op u with
    | Op.Expand -> (
        match Shape.marg u with
        | Expand front ->
            Some
              (List.map (fun _ -> true) front @ invariant (Ops.nth u 0))
        | _ -> None)
    | Op.Permute -> (
        match Shape.marg u with
        | Permute perm ->
            let inner = Array.of_list (invariant (Ops.nth u 0)) in
            Some (List.map (fun i -> inner.(i)) perm)
        | _ -> None)
    | Op.Reshape ->
        (* A reshape that only adds or drops axes of one element. *)
        let src = Ops.nth u 0 in
        let big l =
          List.filter (fun d -> not (Shape.Sint.equal d (Int 1))) l
        in
        let ss = Shape.shape src in
        if
          List.length (big ss) = List.length (big s)
          && List.for_all2 Shape.Sint.equal (big ss) (big s)
        then
          let inner =
            List.filteri
              (fun i _ -> not (Shape.Sint.equal (List.nth ss i) (Int 1)))
              (invariant src)
          in
          let rest = ref inner in
          Some
            (List.map
               (fun d ->
                 if Shape.Sint.equal d (Int 1) then true
                 else
                   match !rest with
                   | x :: tl ->
                       rest := tl;
                       x
                   | [] -> false)
               s)
        else None
    | _ -> None
  in
  match follow with
  | Some f when List.length f = List.length s ->
      List.map2 ( || ) f single
  | _ -> single

(* A kernel's argument, on its device, read where it lies: the kernel's
   parameter starts where its storage does. *)
let arg device v =
  let v =
    if Option.is_none (Ops.device v) then Ops.copy_to_device v device else v
  in
  Ops.contiguous v

let flat u = Shape.reshape u [ Ops.Int (Shape.max_numel u) ]

(* [present device (dt, s, u)] is the argument of the operand [u] of [dt] and
   shape [s]: an operand of no element, keys of no dimension or values of no
   column, is a buffer of one the kernels never read. *)
let present device (dt, s, u) =
  if Array.exists (( = ) 0) s then Ops.new_buffer device 1 (Arith.dtype dt)
  else flat (arg device u)

(* [capture device dt u] is the argument of the capture [u], of the pair
   loop's shape, cut to one element along each axis it does not vary on,
   and its strides. *)
let capture device dt u =
  (* An axis of no element has nothing to cut. *)
  let inv =
    List.map2
      (fun i d -> i && not (Shape.Sint.equal d (Int 0)))
      (invariant u) (Shape.shape u)
  in
  let s = List.map2 (fun i d -> if i then Ops.Int 1 else d) inv (Shape.shape u) in
  let cut =
    Shape.shrink u (List.map2 (fun i _ -> if i then Some (Ops.Int 0, Ops.Int 1) else None) inv (Shape.shape u))
  in
  let ext = Array.of_list (List.map (function Ops.Int n -> n | Sym _ -> 1) s) in
  let n = Array.length ext in
  let strides = Array.make n 0 in
  let acc = ref 1 in
  for i = n - 1 downto 0 do
    strides.(i) <- (if ext.(i) = 1 then 0 else !acc);
    acc := !acc * ext.(i)
  done;
  (flat (arg device cut), { dt; strides })

(* Lowering *)

let lower ~device ~(renderer : Renderer.t)
    (node : 'v 's 'd. ('v, 's, 'd) Nx.t -> Ops.t) (type r) (op : r Nx.Prim.t)
    : Ops.t array =
  match op with
  | Attention { prog; scale; acc; out; q; kv; lengths; starts; loads } ->
      let sq = Nx.shape q in
      let r = Array.length sq in
      let lead = Array.sub sq 0 (r - 3) in
      let hq = sq.(r - 3) and tq = sq.(r - 2) and dk = sq.(r - 1) in
      let k, v, table, by_rows, paged =
        match kv with
        | Dense { k; v } -> (k, v, None, None, None)
        | Paged { k; v; table; rows } ->
            let sk = Nx.shape k and st = Nx.shape table in
            (* The table's last axis, whether it is [[lead…; max_pages]] or [[n;
               max_pages]] read by rows. *)
            let max_pages = st.(Array.length st - 1) in
            let n = Option.map (fun _ -> st.(0)) rows in
            ( k,
              v,
              Some table,
              rows,
              Some { pages = sk.(0); page = sk.(2); max_pages; rows = n } )
      in
      let sk = Nx.shape k and sv = Nx.shape v in
      let hk, tk =
        match paged with
        | None -> (sk.(r - 3), sk.(r - 2))
        | Some p -> (sk.(1), p.max_pages * p.page)
      in
      let dv = sv.(Array.length sv - 1) in
      let caps =
        Array.map
          (fun (Nx.Prim.Any x) -> capture device (D.Any (Nx.dtype x)) (node x))
          (Iarray.to_array loads)
      in
      let a =
        {
          lead;
          hq;
          hk;
          tq;
          tk;
          dk;
          dv;
          paged;
          lengths = Option.is_some lengths;
          starts = Option.is_some starts;
          prog;
          scale;
          vt = D.Any (Nx.dtype q);
          acc = D.Any acc;
          out = D.Any out;
          loads = Array.map snd caps;
          classes = classes_of prog r;
        }
      in
      let rows = numel lead * hq * tq in
      let o_shape = Arith.dims a.out (Array.append lead [| hq; tq; dv |]) in
      let lse_shape = Arith.dims a.acc (Array.append lead [| hq; tq |]) in
      (* [c] at each element of [s]; an empty buffer where [s] has none. *)
      let fill d c s =
        if List.exists (fun e -> e = Ops.Int 0) s then
          Shape.empty ~device s (Arith.dtype d)
        else
          Shape.expand
            (Shape.reshape (Ops.const ~dtype:(Arith.dtype d) c)
               (List.map (fun _ -> Ops.Int 1) s))
            s
      in
      if rows = 0 || tk = 0 || hk = 0 then
        [|
          fill a.out (`Float 0.) o_shape;
          fill a.acc (`Float Float.neg_infinity) lse_shape;
        |]
      else
        let operand x = present device (D.Any (Nx.dtype x), Nx.shape x, node x) in
        let o = Ops.new_buffer device (max 1 (rows * dv)) (Arith.dtype a.out) in
        let lse = Ops.new_buffer device rows (Arith.dtype a.acc) in
        let inputs =
          [ operand q; operand k; operand v ]
          @ Option.to_list (Option.map operand table)
          @ Option.to_list (Option.map operand by_rows)
          @ Option.to_list (Option.map operand lengths)
          @ Option.to_list (Option.map operand starts)
          @ Array.to_list (Array.map fst caps)
        in
        let local = renderer.has_local && renderer.has_shared in
        let acc_t = Arith.dtype a.acc in
        (* [o] and [lse], or with key splits the runs' [sums] and [parts]
           folded by {!combine}. *)
        let launch ~raw splits kernel ~scratch =
          if not raw then
            Shape.custom_kernel ((o :: lse :: scratch) @ inputs) kernel
          else
            let sums = Ops.new_buffer device (max 1 (rows * splits * dv)) acc_t in
            let parts = Ops.new_buffer device (rows * splits * 2) acc_t in
            let outs = Shape.custom_kernel (sums :: parts :: scratch @ inputs) kernel in
            Shape.custom_kernel
              [ o; lse; List.nth outs 0; List.nth outs 1 ]
              (combine ~local ~width:(simt_width renderer a) ~splits a)
        in
        let outs =
          match plan renderer a with
          | Some c -> launch ~raw:(raw c) c.splits (core c a) ~scratch:[]
          | None ->
              (* A GPU's runs fill [stream_threads] threads. The host's
                 threads, a workgroup of rows each, run on its cores, so its
                 runs fill [local_workgroups] of them, as many as leave each
                 core about as many: a decode step's 8 rows ran on 8 of
                 fudge's 14 cores. *)
              let bq, bk, width = simt_shape ~local renderer a in
              let workgroups = numel lead * a.hk * ceil_div (grouped a) bq in
              let splits =
                if not local then
                  splits_for ~stream:renderer.local_workgroups ~workgroups
                    ~threads:1 ~tiles:(ceil_div tk bk)
                else
                  splits_for ~stream:renderer.stream_threads ~workgroups
                    ~threads:bq ~tiles:(ceil_div tk bk)
              in
              (* In lanes a workgroup's lanes past its last row have slots
                 too ({!simt}). *)
              let slots = if local then rows else workgroups * bq in
              let sum =
                Ops.new_buffer device (max 1 (slots * splits * dv)) acc_t
              in
              launch ~raw:(splits > 1) splits
                (simt ~local ~bq ~bk ~width ~splits a)
                ~scratch:[ sum ]
        in
        let o =
          if dv = 0 then fill a.out (`Float 0.) o_shape
          else Shape.reshape (List.nth outs 0) o_shape
        in
        [| o; Shape.reshape (List.nth outs 1) lse_shape |]
  | _ -> invalid_arg ("Lower_attention.lower: " ^ Nx.Prim.name op)

(* The derivative's lowering *)

type operand = D.any * int array * Ops.t

let linear ~device ~(renderer : Renderer.t) (spec : Attention.spec) ~transposed
    (data : operand array) (args : operand array) =
  let n = Array.length data in
  let vt, sq, _ = data.(0) in
  let _, sk, _ = data.(1) in
  let _, sv, _ = data.(2) in
  let r = Array.length sq in
  let lead = Array.sub sq 0 (r - 3) in
  let hq = sq.(r - 3) and tq = sq.(r - 2) and dk = sq.(r - 1) in
  (* Dense keys' data: [q], [k], [v], the lengths and the starts where given,
     the loads, [o] and [lse]. *)
  let opt present i = if present then Some data.(i) else None in
  let lens = opt spec.lengths 3 in
  let starts = opt spec.starts (3 + Bool.to_int spec.lengths) in
  let first = 3 + Bool.to_int spec.lengths + Bool.to_int spec.starts in
  let loads = Array.sub data first (n - 2 - first) in
  let out, _, _ = data.(n - 2) in
  let acc, _, lse_node = data.(n - 1) in
  let hk = sk.(r - 3) and tk = sk.(r - 2) in
  let dv = sv.(Array.length sv - 1) in
  if (not transposed) || spec.paged || numel lead * hq * tq = 0 || tk = 0 || hk = 0
  then None
  else
    let caps = Array.map (fun (dt, _, u) -> capture device dt u) loads in
    let a =
      {
        lead;
        hq;
        hk;
        tq;
        tk;
        dk;
        dv;
        paged = None;
        lengths = spec.lengths;
        starts = spec.starts;
        prog = spec.prog;
        scale = spec.scale;
        vt;
        acc;
        out;
        loads = Array.map snd caps;
        classes = classes_of spec.prog r;
      }
    in
    match dplan renderer a ~marked:spec.tangents with
    | None -> None
    | Some c ->
        let rows = numel lead * hq * tq in
        let nkeys = numel lead * hk * tk in
        let operand = present device in
        let buf dt m = Ops.new_buffer device (max 1 m) (Arith.dtype dt) in
        let shaped dt s u = Shape.reshape u (Arith.dims dt s) in
        let bo = operand args.(0) and blse = operand args.(1) in
        let delta =
          List.hd
            (Shape.custom_kernel
               [ buf acc rows; operand data.(n - 2); bo; blse ]
               (delta_kernel a))
        in
        let call =
          [ operand data.(0); operand data.(1); operand data.(2) ]
          @ Option.to_list (Option.map operand lens)
          @ Option.to_list (Option.map operand starts)
          @ Array.to_list (Array.map fst caps)
          @ [ flat (arg device lse_node); bo; delta ]
        in
        let tr = Attention.score_transpose spec in
        let dq =
          Shape.custom_kernel
            (buf vt (rows * dk) :: call)
            (core_dq c a tr)
        in
        let kv =
          List.concat_map
            (fun ((part, _) as launch) ->
              let k = buf vt (nkeys * dk) and v = buf vt (nkeys * dv) in
              let outs =
                match part with
                | Both -> [ k; v ]
                | Keys -> [ k ]
                | Values -> [ v ]
              in
              Shape.custom_kernel (outs @ call) (core_dkdv c a tr launch)
              |> List.filteri (fun i _ -> i < List.length outs))
            c.kv
        in
        let bk = List.hd kv in
        (* Values of no column, an lse-only call's: [v̄] has no element. *)
        let bv =
          if dv = 0 then Shape.empty ~device (Arith.dims vt sv) (Arith.dtype vt)
          else shaped vt sv (List.nth kv 1)
        in
        let all = [ shaped vt sq (List.hd dq); shaped vt sk bk; bv ] in
        Some (Array.of_list (List.filteri (fun j _ -> spec.tracked.(j)) all))

(* The derivative's kernels from the call *)

let lower_transposed ~device ~(renderer : Renderer.t)
    (node : 'v 's 'd. ('v, 's, 'd) Nx.t -> Ops.t) (type r) (op : r Nx.Prim.t) =
  match op with
  | Attention
      { prog; scale; acc; out; q; kv = Dense { k; v }; lengths; starts; loads }
    ->
      let ys = lower ~device ~renderer node op in
      let sq = Nx.shape q and dv = (Nx.shape v).(Array.length (Nx.shape v) - 1) in
      let rows = Array.sub sq 0 (Array.length sq - 1) in
      let o_shape = Array.append rows [| dv |] in
      let operand x = (D.Any (Nx.dtype x), Nx.shape x, node x) in
      (* Cotangents of ones, of [d] and [s]. *)
      let ones d s =
        let s' = List.map (fun n -> Ops.Int n) (Array.to_list s) in
        ( d,
          s,
          Shape.expand
            (Shape.reshape (Ops.const ~dtype:(Arith.dtype d) (`Float 1.))
               (List.map (fun _ -> Ops.Int 1) s'))
            s' )
      in
      let data =
        Array.concat
          [
            [| operand q; operand k; operand v |];
            Option.to_list (Option.map operand lengths) |> Array.of_list;
            Option.to_list (Option.map operand starts) |> Array.of_list;
            Array.map (fun (Nx.Prim.Any x) -> operand x) (Iarray.to_array loads);
            [| (D.Any out, o_shape, ys.(0)); (D.Any acc, rows, ys.(1)) |];
          ]
      in
      let spec : Attention.spec =
        {
          prog;
          scale;
          paged = false;
          rows = false;
          lengths = Option.is_some lengths;
          starts = Option.is_some starts;
          tracked = [| true; true; true |];
          tangents = Array.make (Iarray.length loads) false;
        }
      in
      linear ~device ~renderer spec ~transposed:true data
        [| ones (D.Any out) o_shape; ones (D.Any acc) rows |]
  | Attention _ -> None
  | _ -> invalid_arg ("Lower_attention.lower_transposed: " ^ Nx.Prim.name op)
