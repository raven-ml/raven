(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('q, 'b, 'd) t = {
  level : 'd Nx.int32_t;
  index : 'd Nx.int64_t;
  axis : 'd Nx.int64_t;
  data : 'q;
  error : (float, 'b, 'd) Nx.t;
  worst : 'd Nx.int64_t;
  used : 'd Nx.int32_t;
  status : 'd Nx.int32_t;
  evaluations : 'd Nx.int32_t;
}

let max_level = 62
let chunk = 32

let fractions dtype level index =
  let scale = Nx.exp2 (Nx.neg (Nx.cast dtype level)) in
  let i = Nx.cast dtype index in
  (Nx.mul i scale, Nx.mul (Nx.add_s i 1.) scale)

let tail v = Array.sub (Nx.shape v) 1 (Nx.ndim v - 1)

(* [m] with trailing axes of size 1 up to [v]'s rank, broadcast to [v]. *)
let widen m v =
  if Nx.shape m = Nx.shape v then m
  else
    let extra = Nx.ndim v - Nx.ndim m in
    Nx.broadcast_to (Nx.shape v)
      (Nx.reshape (Array.append (Nx.shape m) (Array.make extra 1)) m)

(* The slot numbers, [[budget] @ lanes]. *)
let slots ~at ~budget ~lanes =
  Nx.broadcast_to
    (Array.append [| budget |] lanes)
    (Nx.reshape
       (Array.append [| budget |] (Array.make (Array.length lanes) 1))
       (Nx.arange_at at Nx.int32 0 budget 1))

let live slot p =
  Nx.less slot
    (Nx.broadcast_to (Nx.shape slot) (Nx.unsqueeze ~axes:[ 0 ] p.used))

let in_use p =
  live
    (slots ~at:(Nx.beside p.used) ~budget:(Nx.dim 0 p.error)
       ~lanes:(Nx.shape p.used))
    p

let sum live v =
  Nx.sum ~axes:[ 0 ] (Nx.where (widen live v) v (Nx.zeros_like v))

(* The slots [at], [[k] @ lanes], as positions along axis 0 of the rows of [v],
   [[budget] @ lanes @ rest]. *)
let positions at v =
  let shape = Array.append [| Nx.dim 0 at |] (tail v) in
  let extra = Nx.ndim v - Nx.ndim at in
  Nx.broadcast_to shape
    (Nx.reshape (Array.append (Nx.shape at) (Array.make extra 1)) at)

(* The rows of [v] at the slots [at], per lane. *)
let rows at v = Nx.take_along_axis ~axis:0 (positions at v) v

(* [v] with [x] for its rows at the slots [at], per lane: a scatter, so that a
   loop's step whose carry [v] is writes those rows alone. A slot of [-1] is not
   written. *)
let put at x v = Nx.scatter ~axis:0 (positions at v) x v

(* Slot [j] of [v], per lane. *)
let pick j v = Nx.squeeze ~axes:[ 0 ] (rows (Nx.unsqueeze ~axes:[ 0 ] j) v)

(* Each lane's worst box: its split axis, and its level and ends along it. A box
   of one axis splits along it. *)
let worst_box p =
  let j = p.worst in
  let r = Nx.ndim j in
  let one_axis = Nx.dim (r + 1) p.level = 1 in
  let a = if one_axis then Nx.zeros_like j else pick j p.axis in
  let along v =
    if one_axis then Nx.squeeze ~axes:[ r ] v
    else
      Nx.squeeze ~axes:[ r ]
        (Nx.take_along_axis ~axis:r (Nx.unsqueeze ~axes:[ r ] a) v)
  in
  let level = along (pick j p.level) in
  let t0, t1 = fractions (Nx.dtype p.error) level (along (pick j p.index)) in
  (a, level, t0, t1)

let worst p ~point =
  let a, _, t0, t1 = worst_box p in
  (point a t0, point a t1)

let refine s ~at ~budget ~lanes ~dims ~cost ~evaluate ~point ~verdict =
  let tree () =
    Nx.Ptree.(
      record (fun r ->
          let level = part r "level" tensor (fun p -> p.level) in
          let index = part r "index" tensor (fun p -> p.index) in
          let axis = part r "axis" tensor (fun p -> p.axis) in
          let data = part r "data" s (fun p -> p.data) in
          let error = part r "error" tensor (fun p -> p.error) in
          let worst = part r "worst" tensor (fun p -> p.worst) in
          let used = part r "used" tensor (fun p -> p.used) in
          let status = part r "status" tensor (fun p -> p.status) in
          let evaluations =
            part r "evaluations" tensor (fun p -> p.evaluations)
          in
          { level; index; axis; data; error; worst; used; status; evaluations }))
  in
  let slot = slots ~at ~budget ~lanes in
  let not_finite p = Nx.equal_s p.status (Solution.code Not_finite) in
  let settle p =
    let live = live slot p in
    let error =
      Nx.where live p.error (Nx.full_like p.error Float.neg_infinity)
    in
    let p = { p with worst = Nx.argmax ~axis:0 error } in
    let not_finite, met = verdict p live in
    let st = Elementwise.settle p.status not_finite Not_finite in
    let st = Elementwise.settle st met Converged in
    let a, level, t0, t1 = worst_box p in
    let x0 = point a t0 and x1 = point a t1 in
    let flat =
      Nx.logical_or
        (Nx.greater_equal_s level (Int32.of_int max_level))
        (Num.adjacent (Nx.minimum x0 x1) (Nx.maximum x0 x1))
    in
    let st = Elementwise.settle st flat Stalled in
    let st =
      Elementwise.settle st
        (Nx.greater_equal_s p.used (Int32.of_int budget))
        Budget_spent
    in
    { p with status = st }
  in
  (* Bisects each searching lane's worst box across its split axis: the left
     half replaces it and the right one takes the next free slot. *)
  let step p =
    let run = Elementwise.searching p.status in
    let j = p.worst in
    let level = pick j p.level and index = pick j p.index in
    let child, left_index, right_index =
      let twice = Nx.mul_s index 2L in
      if dims = 1 then (Nx.add_s level 1l, twice, Nx.add_s twice 1L)
      else
        let a = pick j p.axis in
        let on_a =
          Nx.equal
            (Nx.broadcast_to (Nx.shape index)
               (Nx.arange_at (Nx.beside index) Nx.int64 0 dims 1))
            (Nx.unsqueeze ~axes:[ Nx.ndim a ] a)
        in
        ( Nx.where on_a (Nx.add_s level 1l) level,
          Nx.where on_a twice index,
          Nx.where on_a (Nx.add_s twice 1L) index )
    in
    let level2 = Nx.stack [ child; child ]
    and index2 = Nx.stack [ left_index; right_index ] in
    let data2, error2, axis2 = evaluate level2 index2 in
    let halves = Nx.stack [ j; Nx.cast Nx.int64 p.used ] in
    let before =
      ( rows halves p.level,
        rows halves p.index,
        rows halves p.axis,
        Nx.Ptree.map s (fun _ v -> rows halves v) p.data,
        rows halves p.error )
    in
    (* [p] with those boxes in the halves' slots, in the lanes [only] holds. *)
    let write only (level, index, axis, data, error) p =
      let only = Nx.broadcast_to (Nx.shape halves) only in
      let at = Nx.where only halves (Nx.full_like halves (-1L)) in
      {
        p with
        level = put at level p.level;
        index = put at index p.index;
        axis = put at axis p.axis;
        data = Nx.Ptree.map2 s (fun _ x v -> put at x v) data p.data;
        error = put at error p.error;
      }
    in
    let p' = write run (level2, index2, axis2, data2, error2) p in
    let p' =
      settle
        {
          p' with
          used = Nx.add p.used (Nx.cast Nx.int32 run);
          evaluations =
            Nx.add p.evaluations
              (Nx.mul_s (Nx.cast Nx.int32 run) (Int32.of_int (2 * cost)));
        }
    in
    (* A bisection that makes a lane not finite is undone: the lane keeps its
       last finite partition, with the evaluations it spent. *)
    let undone = Nx.logical_and run (not_finite p') in
    let p' = write undone before p' in
    {
      p' with
      worst = Nx.where undone p.worst p'.worst;
      used = Nx.where undone p.used p'.used;
    }
  in
  let initial =
    let whole dt =
      Nx.zeros_at at dt (Array.concat [ [| 1 |]; lanes; [| dims |] ])
    in
    let data, error, axis = evaluate (whole Nx.int32) (whole Nx.int64) in
    let shape = Array.append [| budget |] lanes in
    let first v =
      let v = Nx.broadcast_to (Array.append [| budget |] (tail v)) v in
      let at0 =
        Nx.reshape
          (Array.append [| budget |] (Array.make (Nx.ndim v - 1) 1))
          (Nx.equal_s (Nx.arange_at at Nx.int32 0 budget 1) 0l)
      in
      Nx.where (Nx.broadcast_to (Nx.shape v) at0) v (Nx.zeros_like v)
    in
    let p =
      settle
        {
          level = Nx.zeros_at at Nx.int32 (Array.append shape [| dims |]);
          index = Nx.zeros_at at Nx.int64 (Array.append shape [| dims |]);
          axis = first axis;
          data = Nx.Ptree.map s (fun _ v -> first v) data;
          error = first error;
          worst = Nx.zeros_at at Nx.int64 lanes;
          used = Nx.ones_at at Nx.int32 lanes;
          status = Nx.full_at at Nx.int32 lanes Elementwise.running;
          evaluations = Nx.full_at at Nx.int32 lanes (Int32.of_int cost);
        }
    in
    (* A lane whose first box is not finite has no finite partition: its box
       holds zero data and error, the empty estimate. *)
    let blank v =
      Nx.where
        (widen (Nx.unsqueeze ~axes:[ 0 ] (not_finite p)) v)
        (Nx.zeros_like v) v
    in
    {
      p with
      data = Nx.Ptree.map s (fun _ v -> blank v) p.data;
      error = blank p.error;
    }
  in
  Rune.iterate (tree ()) ~max:budget
    ~until:(fun p -> Nx.logical_not (Nx.any (Elementwise.searching p.status)))
    step initial

let answer p =
  let ok = Nx.equal_s p.status (Solution.code Converged) in
  let used = in_use p in
  let keep =
    Nx.logical_and used
      (Nx.broadcast_to (Nx.shape used) (Nx.unsqueeze ~axes:[ 0 ] ok))
  in
  let first v = Nx.where (widen keep v) v (Nx.zeros_like v) in
  (first p.level, first p.index, keep)

let integrate p f =
  let budget = Nx.dim 0 p.error in
  let padded = chunk * ((budget + chunk - 1) / chunk) in
  let pad v =
    if padded = budget then v
    else
      Nx.concatenate ~axis:0
        [
          v;
          Nx.zeros_at (Nx.beside v) (Nx.dtype v)
            (Array.append [| padded - budget |] (tail v));
        ]
  in
  let chunks v =
    Nx.reshape (Array.append [| padded / chunk; chunk |] (tail v)) (pad v)
  in
  let level, index, keep = answer p in
  let sum_chunk total (level, (index, keep)) =
    let y = f level index in
    (Nx.add total (Nx.sum ~axes:[ 0 ] (Nx.where keep y (Nx.zeros_like y))), ())
  in
  let dtype = Nx.dtype p.error in
  let total, () =
    Rune.scan Nx.Ptree.tensor
      Nx.Ptree.(pair tensor (pair tensor tensor))
      Nx.Ptree.unit sum_chunk
      ~init:(Nx.zeros_at (Nx.placement p.used) dtype (Nx.shape p.used))
      (chunks level, (chunks index, chunks keep))
  in
  total
