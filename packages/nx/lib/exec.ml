(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module A = Nx_array
module D = Nx_array.Dtype
module L = Nx_array.Layout
module M = Nx_array.Move
module P = Nx_kernel.Prog

let invalid_argf fmt = Format.kasprintf invalid_arg fmt

(* Messages *)

(* The move a program makes where a device's kernels decline an operation:
   nx moves no data between devices on its own. *)
let move = "place its operands with Nx.place on a set whose kernels compute it"

let names dts = String.concat ", " (List.map (fun (D.Any dt) -> D.name dt) dts)

let refuses ~by ~kernels kind d dts =
  invalid_argf "%s: %s does not compute %s on %s (%s); %s" by kernels kind
    (names dts) (Rig.name d) move

let declined ~by ~kernels node d dts =
  refuses ~by ~kernels (Prim.kind node) d dts

let kernels_of ~by ~op set : (module Nx_kernel.S) =
  match Devices.kernels set with
  | Some k -> k
  | None ->
      invalid_argf
        "%s: %a has no kernels to compute %s; place the value on a set with \
         kernels, mint the set with kernels, or apply the function where a \
         compiler stages it"
        by Devices.pp set op

(* A kernel's answer: [Done], a refusal raised naming [dsts] then [ops], or
   [Declined] passed on. *)
let ran ~by answer dsts ops =
  match (answer : A.answer) with
  | Done -> true
  | Declined -> false
  | refusal -> A.refused by refusal (Array.to_list (Array.append dsts ops))

(* Views *)

(* A view made over [a]'s memory, outside any handle chain: the memory is shared
   from then on, so that no donation of [a]'s value writes what the view
   reads. *)
let view_of a = Rig.Buffer.share (A.buffer a)

(* The device of a placement on one device. *)
let rig_of p =
  Devices.rig (Devices.set p) (Option.get (Grid.one (Devices.grid p)))

(* A fresh array of [dt] on [d] laid out as [l], C-contiguous from offset 0.
   A dtype narrower than a byte is created, whose spare bits in its last byte
   are zero. *)
let fresh_over (type w r) (dt : (w, r) D.t) l d : (w, r) A.t =
  if D.bits dt >= 8 then A.v dt l (Rig.Buffer.create d (D.bytes dt (L.numel l)))
  else A.create d dt (L.shape l)

(* The one array of [x], a value on one device: an [Array]'s own, which
   builds no [iarray]. *)
let one (type v s d) (x : (v, s, d) Value.t) =
  match x with
  | Value.Array { a; _ } -> a
  | Value.Shards _ | Value.Handle _ | Value.Traced _ ->
      Iarray.get (Prim.arrays x) 0

(* A maker of fresh results at their form's placement, on one device: the
   first over [into]'s array where it is given. The layout of a result it
   makes is C-contiguous from offset 0, as {!Prim.val-layouts} states for
   every operation but a movement, a bitcast and a placement, which make no
   fresh result, and as a partition lays out each device's results, so it
   lays out the result as it is. *)
let alloc (type v s d e) ?(into : e Value.any option) k
    (f : (v, s, d) Value.form) : (v, s, d) Value.t =
  let p = f.placement in
  match into with
  | Some (Value.Any x) when k = 0 ->
      Value.Array { at = p; a = A.expect f.dtype (A.Any (one x)); dead = None }
  | Some _ | None ->
      let a = fresh_over f.dtype f.layout (rig_of p) in
      Value.Array { at = p; a; dead = None }

(* Programs on one device *)

(* [K]'s map of the one node [k] over the plain operands that follow [dst];
   [Wrong_dtype] where [k] does not take their dtypes, as no program does. *)
let map1 (module K : Nx_kernel.S) k ~dst a =
  match Prim.node1 k (A.dtype a) (A.dtype dst) with
  | None -> A.Wrong_dtype
  | Some p -> K.map p ~dsts:[| A.Any dst |] [| Nx_kernel.Plain a |]

(* [a] stored afresh, C-contiguous, on its device. *)
let copy_array ~by kernels a =
  let (module K : Nx_kernel.S) = kernels in
  let dst = A.create (A.device a) (A.dtype a) (L.shape (A.layout a)) in
  let copied = map1 kernels Copy ~dst a in
  if not (ran ~by copied [| A.Any dst |] [| A.Any a |]) then
    declined ~by ~kernels:K.name
      (Op1 (Copy, D.Any (A.dtype a), 0))
      (A.device a) [ D.Any (A.dtype a) ];
  dst

(* [f m a] for [f] of [A.move] and [A.bitcast]: a view over [a]'s memory where a
   layout expresses it, which shares that memory where [share], and over a fresh
   copy of [a] otherwise, whose layout always does. [f] and [m] are passed
   apart, so a call allocates no closure. *)
let as_view ~by ~share set f m a =
  match f m a with
  | Some v ->
      if share then view_of a;
      v
  | None ->
      let kernels = kernels_of ~by ~op:"Copy" set in
      Option.get (f m (copy_array ~by kernels a))

(* [as_view] of [x]'s array, a value at the one-device placement [p]. *)
let view_at ~by ~share p f m x =
  let a = as_view ~by ~share (Devices.set p) f m (one x) in
  Value.Array { at = p; a; dead = None }

(* [s] with its [k] axes from [axis] as one. *)
let merged_shape axis k s =
  let wide = ref 1 in
  for i = axis to axis + k - 1 do
    wide := !wide * Iarray.get s i
  done;
  Iarray.init
    (Iarray.length s - k + 1)
    (fun i ->
      if i < axis then Iarray.get s i
      else if i = axis then !wide
      else Iarray.get s (i + k - 1))

(* [a], a scatter's positions or updates, with their [k] axes from [axis] as
   one, in C order, as the kernel's scatter takes them: a view, where [a]'s
   strides lay those axes out as one run. *)
let merged_view axis k a =
  A.move (M.Reshape (merged_shape axis k (L.shape (A.layout a)))) a

(* [a] as {!merged_view} gives it, over a fresh store on its device where no
   view does: the pack. The store holds one element along each other axis [a]
   repeats its elements along, so positions broadcast across the rows they
   select are stored once, [8] bytes each. The store is added to [stores] before
   it is written, so that its caller frees it whatever follows. [None] where the
   library declines the copy. *)
let packed ~by kernels stores axis k a =
  let l = A.layout a in
  let thin =
    Iarray.init (L.rank l) (fun i : M.range ->
        let along = i >= axis && i < axis + k in
        let count = if along || L.stride l i <> 0 then L.dim l i else 1 in
        { start = 0; count; step = 1 })
  in
  let src = Option.get (A.move (M.Slice thin) a) in
  let store = A.create (A.device a) (A.dtype a) (L.shape (A.layout src)) in
  stores := A.Any store :: !stores;
  let copied = map1 kernels Copy ~dst:store src in
  if not (ran ~by copied [| A.Any store |] [| A.Any src |]) then None
  else
    let one = merged_shape axis k (L.shape (A.layout store)) in
    let v = Option.get (A.move (M.Reshape one) store) in
    A.move (M.Broadcast (merged_shape axis k (L.shape l))) v

(* [s] with no element and its extents kept: a last axis of none. [s] has
   [into]'s rank, below [L.max_rank]: the updates, of at most [L.max_rank] axes,
   have [k - 1 >= 1] more. *)
let emptied s = Iarray.append s (Iarray.of_list [ 0 ])

(* A scatter whose positions [i] and updates [u] have [k] axes from [axis] where
   [into] has one. The kernel takes one: they merge here, once for every
   library, as views where their strides allow.

   Otherwise they are packed, and freed once the kernel has answered or
   something has raised. Before any pack the library is asked, by the same
   scatter of arrays of no element: a decline depends on the dtypes, the
   attributes, the device and the extents along the scatter's axis
   ({!Nx_kernel.S}), which that call keeps, so a library that declines the
   scatter answers before a byte is copied. A library that declines the pack's
   copy declines the scatter: the caller's refusal names the scatter. *)
let wide_scatter ~by kernels combine ~unique ~axis k ~dst ~into i u =
  let (module K : Nx_kernel.S) = kernels in
  let scatter i u = K.scatter combine ~unique ~axis ~dst ~into i u in
  match (merged_view axis k i, merged_view axis k u) with
  | Some i, Some u -> scatter i u
  | vi, vu -> (
      let d = A.device into in
      let none x s = A.create d (A.dtype x) (emptied s) in
      let ts = L.shape (A.layout into) in
      let us = merged_shape axis k (L.shape (A.layout u)) in
      let asked =
        K.scatter combine ~unique ~axis ~dst:(none dst ts) ~into:(none into ts)
          (none i us) (none u us)
      in
      match asked with
      | Done ->
          let stores = ref [] in
          let free (A.Any a) =
            ignore (Rig.Buffer.free ~why:by (A.buffer a) : bool)
          in
          let pack v a =
            match v with
            | Some _ -> v
            | None -> packed ~by kernels stores axis k a
          in
          Fun.protect
            ~finally:(fun () -> List.iter free !stores)
            (fun () ->
              match pack vi i with
              | None -> A.Declined
              | Some i -> (
                  match pack vu u with
                  | None -> A.Declined
                  | Some u -> scatter i u))
      | answer -> answer)

(* The load a kernel reads of [l], over a value on one device. *)
let kernel_load (type d) (l : d Value.load) : Nx_kernel.load =
  match l with
  | Value.Plain x -> Nx_kernel.Plain (one x)
  | Value.Padded { x; fill; pad } -> Nx_kernel.Padded { x = one x; fill; pad }

let kernel_loads loads = Iarray.map kernel_load loads

(* The arrays of the results [r] of [op], each on one device. The results of
   a map of one output, a reduction of one or a scan of one, which most calls
   are, are read without gathering every result's arrays. *)
let dsts : type r. r Value.prim -> r -> A.any iarray =
 fun op r ->
  match (op, r) with
  | Value.Map { outs = [ _ ]; _ }, (y, ()) -> [| A.Any (one y) |]
  | Value.Reduce { reductions = [ Monoid _ ]; _ }, (y, ()) ->
      [| A.Any (one y) |]
  | Value.Reduce { reductions = [ Logsumexp _ ]; _ }, (y, ()) ->
      [| A.Any (one y) |]
  | Value.Scan { reduction = Monoid _; _ }, y -> [| A.Any (one y) |]
  | Value.Scan { reduction = Logsumexp _; _ }, y -> [| A.Any (one y) |]
  | _ ->
      Iarray.of_array (Array.map (fun per -> per.(0)) (Prim.result_arrays op r))

(* [op]'s kernel over its operands' arrays, into the results [r]'s arrays, all
   on one device: [false] where it declines. A refusal raises naming [by], the
   results' arrays, then the operands' in their order ({!Prim.val-operands}). *)
let call : type r.
    by:string -> (module Nx_kernel.S) -> r Value.prim -> r -> bool =
 fun ~by kernels op r ->
  let (module K : Nx_kernel.S) = kernels in
  let answer : A.answer =
    match op with
    | Value.Map { prog; loads; _ } ->
        K.map prog ~dsts:(dsts op r) (kernel_loads loads)
    | Value.Reduce { layout; axes; prog; reductions; loads; _ } ->
        let rs = Iarray.of_array (Prim.kernel_reductions reductions) in
        K.reduce prog ~shape:(L.shape layout) ~axes rs ~dsts:(dsts op r)
          (kernel_loads loads)
    | Value.Scan { axis; prog; reduction; loads; carry; _ } ->
        let carry = Option.map (fun (Value.Any c) -> A.Any (one c)) carry in
        K.scan ?carry prog ~axis (Prim.kernel_reduction reduction)
          ~dsts:(dsts op r) (kernel_loads loads)
    | Value.Contract
        {
          batch;
          contracting;
          acc;
          a;
          b;
          init;
          a_scale;
          b_scale;
          segments;
          _;
        } ->
        let scale : _ Value.scale -> Nx_kernel.scale = function
          | Exponent x -> Exponent (one x)
          | Value x -> Value (one x)
        in
        let segments =
          Option.map
            (fun (g : _ Nx_kernel.segments) : _ Nx_kernel.segments ->
              match g with
              | Rows r -> Rows { r with ids = one r.ids }
              | Contracting r -> Contracting { r with ids = one r.ids })
            segments
        in
        K.contract ~batch ~contracting ~segments ~acc ~dst:(one r)
          ~init:(Option.map one init)
          { array = A.Any (one a); scale = Option.map scale a_scale }
          { array = A.Any (one b); scale = Option.map scale b_scale }
    | Value.Gather { axis; idx; x } ->
        K.gather ~axis ~dst:(one r) (one idx) (one x)
    | Value.Gather_ranges { starts; ends; x; _ } ->
        K.gather_ranges ~dst:(one r) ~starts:(one starts) ~ends:(one ends)
          (one x)
    | Value.Scatter { combine; unique; axis; idx; updates; into } ->
        let i = one idx and u = one updates and into = one into in
        let k = L.rank (A.layout u) - L.rank (A.layout into) + 1 in
        if k = 1 then K.scatter combine ~unique ~axis ~dst:(one r) ~into i u
        else
          wide_scatter ~by kernels combine ~unique ~axis k ~dst:(one r) ~into i
            u
    | Value.Sort { axis; descending; x; _ } ->
        let values, positions = r in
        K.sort ~axis ~descending ~values:(one values)
          ~positions:(one positions) (one x)
    | Value.Unique { keys; _ } ->
        let ids, first, counts, count = r in
        K.unique ~ids:(one ids) ~first:(one first) ~counts:(one counts)
          ~count:(one count) (one keys)
    | Value.Fold { pad; x; _ } -> K.fold pad ~dst:(one r) (one x)
    | Value.Fft (Value.C2c { direction; axes; x }) ->
        K.c2c direction ~axes ~dst:(one r) (one x)
    | Value.Fft (Value.R2c { axes; x; _ }) -> K.r2c ~axes ~dst:(one r) (one x)
    | Value.Fft (Value.C2r { axes; x; _ }) -> K.c2r ~axes ~dst:(one r) (one x)
    | Value.Linalg l -> (
        match (l, r) with
        | Value.Cholesky { triangle; a }, y ->
            K.cholesky triangle ~dst:(one y) (one a)
        | Value.Lu a, (lu, pivots, perm) ->
            K.lu ~lu:(one lu) ~pivots:(one pivots) ~perm:(one perm)
              (one a)
        | Value.Qr { a; _ }, (q, r) -> K.qr ~q:(one q) ~r:(one r) (one a)
        | Value.Svd_values { a; _ }, s -> K.svd ~s:(one s) (one a)
        | Value.Svd { a; _ }, (s, u, vh) ->
            K.svd ~s:(one s) ~vectors:(~u:(one u), ~vh:(one vh)) (one a)
        | Value.Eigh_values { a; _ }, w -> K.eigh ~w:(one w) (one a)
        | Value.Eigh { a; _ }, (w, v) ->
            K.eigh ~w:(one w) ~v:(one v) (one a)
        | Value.Eig_values { a; _ }, w -> K.eig ~w:(one w) (one a)
        | Value.Eig { a; _ }, (w, v) -> K.eig ~w:(one w) ~v:(one v) (one a)
        | Value.Solve_triangular { triangle; adjoint; unit_diagonal; a; b }, y
          ->
            K.solve_triangular triangle ~adjoint ~unit_diagonal ~dst:(one y)
              (one a) (one b))
    | Value.Assemble { fill; pieces; _ } ->
        let pieces =
          Iarray.of_list (List.map (fun (rs, x) -> (rs, one x)) pieces)
        in
        K.assemble ~fill ~dst:(one r) pieces
    | Value.Copy x -> map1 (module K) Copy ~dst:(one r) (one x)
    | Value.Attention { prog; scale; q; kv; lengths; starts; loads; _ } ->
        let o, lse = r in
        let kv : _ Nx_kernel.kv =
          match kv with
          | Dense { k; v } -> Dense { k = one k; v = one v }
          | Paged { k; v; table; rows } ->
              Paged
                {
                  k = one k;
                  v = one v;
                  table = one table;
                  rows = Option.map one rows;
                }
        in
        let loads = Iarray.map (fun (Value.Any x) -> A.Any (one x)) loads in
        K.attention prog ~scale ~o:(one o) ~lse:(one lse)
          ?lengths:(Option.map one lengths) ?starts:(Option.map one starts)
          (one q) kv loads
    | Value.Move _ | Value.Bitcast _ | Value.Place _ | Value.Check _ ->
        invalid_arg "Exec.call: an operation no kernel computes"
  in
  match answer with
  | Done -> true
  | Declined -> false
  | refusal ->
      let (Prim.Operands xs) = Prim.operands op in
      let operand (Value.Any x) = A.Any (one x) in
      A.refused by refusal
        (Iarray.to_list (dsts op r) @ List.map operand xs)

(* Raises for [op], whose kernels on [d] declined it. A routine is named by
   its routine, a reduction and a scan by what they compute, as
   ["Reduce Sum and Moments"], and a one-node map by its node, its result's
   dtype listed first. *)
let refused : type r. by:string -> kernels:string -> Rig.t -> r Value.prim -> 'a
    =
 fun ~by ~kernels d op ->
  let dts = ref [] in
  Prim.iteri (fun _ x -> dts := D.Any (Prim.dtype x) :: !dts) op;
  let dts = List.rev !dts in
  match op with
  | Value.Linalg l -> refuses ~by ~kernels (Prim.routine_name l) d dts
  | Value.Reduce { reductions; _ } ->
      let name (r, _, _) = Prim.reduction_name r in
      let names = Array.to_list (Array.map name (Prim.reductions reductions)) in
      refuses ~by ~kernels ("Reduce " ^ String.concat " and " names) d dts
  | Value.Scan { reduction; _ } ->
      let r, _, _ = Prim.reduction reduction in
      refuses ~by ~kernels ("Scan " ^ Prim.reduction_name r) d dts
  | Value.Map { prog; _ } -> (
      match P.single prog with
      | Some node ->
          let out = P.dtype prog (Iarray.get prog.outs 0) in
          refuses ~by ~kernels (Prim.kind node) d (out :: dts)
      | None -> refuses ~by ~kernels (Prim.name op) d dts)
  | _ -> refuses ~by ~kernels (Prim.name op) d dts

(* A destination for a result of [dt] beside [x]: over [x]'s layout where it is
   C-contiguous from offset 0 and of [dt], fresh otherwise. *)
let destination (type v s w r) (dt : (w, r) D.t) (x : (v, s) A.t) : (w, r) A.t =
  let l = A.layout x in
  if L.is_contiguous l && L.offset l = 0 && D.equal dt (A.dtype x) then
    fresh_over dt l (A.device x)
  else A.create (A.device x) dt (L.shape l)

(* The kernels of [x]'s set where [x] is a live array. *)
let live_kernels (type v s d) (x : (v, s, d) Value.t) =
  match x with
  | Value.Array r when r.dead == None -> Devices.kernels (Devices.set r.at)
  | _ -> None

(* Whether [y] is a live array at [x]'s placement, [x] an array. *)
let beside (type v s w r d) (x : (v, s, d) Value.t) (y : (w, r, d) Value.t) =
  match (x, y) with
  | Value.Array rx, Value.Array ry -> rx.at == ry.at && ry.dead == None
  | _ -> false

(* The array [load] reads. *)
let any (load : Nx_kernel.load) =
  match load with Plain a -> A.Any a | Padded { x; _ } -> A.Any x

(* The map [p] of one result computed by [K] into [dst] at [at], over
   [loads]. A decline raises as {!refused} names a map, and a refusal naming
   [by]. *)
let mapped (type w r d) ~by (module K : Nx_kernel.S) (at : d Devices.placement)
    p (dst : (w, r) A.t) loads : (w, r, d) Value.t =
  match K.map p ~dsts:[| A.Any dst |] loads with
  | Done -> Value.Array { at; a = dst; dead = None }
  | Declined -> (
      let ins = Iarray.to_list p.ins in
      match P.single p with
      | Some node ->
          declined ~by ~kernels:K.name node (A.device dst)
            (D.Any (A.dtype dst) :: ins)
      | None -> refuses ~by ~kernels:K.name "Map" (A.device dst) ins)
  | refusal ->
      A.refused by refusal (A.Any dst :: List.map any (Iarray.to_list loads))

(* Whether [loads] are live arrays read plainly at physically one placement,
   the first's: a map over them computes on its one device, where its route
   would read them and put its results ({!Prim.route}). *)
let beside_first (type d) (loads : d Value.load iarray) =
  let n = Iarray.length loads in
  n > 0
  &&
  match Iarray.get loads 0 with
  | Value.Plain (Value.Array f) when f.dead == None ->
      let at = f.at and i = ref 1 in
      while
        !i < n
        &&
        match Iarray.get loads !i with
        | Value.Plain (Value.Array r) -> r.at == at && r.dead == None
        | Value.Plain _ | Value.Padded _ -> false
      do
        incr i
      done;
      !i = n
  | Value.Plain _ | Value.Padded _ -> false

(* The kernel's load of [l], an array read plainly. *)
let plain_array (type d) (l : d Value.load) : Nx_kernel.load =
  match l with
  | Value.Plain (Value.Array r) -> Nx_kernel.Plain r.a
  | Value.Plain _ | Value.Padded _ -> invalid_arg "Exec.local"

(* The map [op] over loads {!beside_first} holds, computed as {!windows}
   computes it at their placement without its route: its rule checked, its
   results fresh there, the set's kernels called once. A map of one result,
   as an interpreter's one-node map is, builds the kernels' loads directly
   and computes as {!map} does, by {!mapped}. *)
let local_in : type r. by:string -> L.t array -> r Value.prim -> r =
 fun ~by layouts op ->
  match op with
  | Value.Map { layout; prog; outs = [ dt ]; loads; _ } -> (
      match Iarray.get loads 0 with
      | Value.Plain (Value.Array { at; a; _ }) ->
          let kernels = kernels_of ~by ~op:"Map" (Devices.set at) in
          let arrays = Iarray.map plain_array loads in
          let dst = fresh_over dt layout (A.device a) in
          (mapped ~by kernels at prog dst arrays, ())
      | Value.Plain _ | Value.Padded _ -> invalid_arg "Exec.local")
  | Value.Map { loads; _ } -> (
      match Iarray.get loads 0 with
      | Value.Plain (Value.Array { at; a; _ }) ->
          let p = at in
          let r = Prim.results_at p layouts (fun k f -> alloc k f) op in
          let kernels = kernels_of ~by ~op:"Map" (Devices.set at) in
          if call ~by kernels op r then r
          else
            let (module K : Nx_kernel.S) = kernels in
            refused ~by ~kernels:K.name (A.device a) op
      | Value.Plain _ | Value.Padded _ -> invalid_arg "Exec.local")
  | _ -> invalid_arg "Exec.local: not a map"

let local ~by op = local_in ~by (Prim.layouts ~by op) op

let is_local : type r. r Value.prim -> bool = function
  | Value.Map { loads; _ } -> beside_first loads
  | _ -> false

(* Windows *)

(* [op] into its results [r] on device [k] of [set] by the kernels. A decline
   raises. *)
let on_device : type r.
    by:string ->
    (module Nx_kernel.S) ->
    unit Devices.t ->
    r ->
    int ->
    r Value.prim ->
    unit =
 fun ~by kernels set r k op ->
  if not (call ~by kernels op r) then
    let (module K : Nx_kernel.S) = kernels in
    refused ~by ~kernels:K.name (Devices.rig set k) op

(* Placing *)

(* [a]'s elements in window [w]: [a] itself when [w] is all of it. *)
let slice a (w : M.range iarray) =
  let l = A.layout a in
  let n = Iarray.length w in
  let whole = ref (n = L.rank l) and i = ref 0 in
  while !whole && !i < n do
    let r = Iarray.get w !i in
    whole := r.start = 0 && r.count = L.dim l !i;
    incr i
  done;
  if !whole then a
  else
    match A.move (M.Slice w) a with
    | Some v -> v
    | None -> invalid_arg "Exec: a slice of an array is a view"

let hosted a = Rig.reaches Rig.host (A.device a)

(* [a] over its own memory on [d], where the host addresses both: a device that
   only maps host memory takes a copy instead, so its work reads memory of its
   own. *)
let share d a =
  if Rig.reaches Rig.host d && hosted a then A.borrow d a else None

(* [a] on [d]: itself, its memory shared, or a copy of its elements. *)
let bring d a =
  if Rig.equal (A.device a) d then a
  else match share d a with Some b -> b | None -> A.to_device d a

(* The eager engine *)

(* [x]'s piece on its [j]th device: its array there. *)
let piece (type v s d) (x : (v, s, d) Value.t) j at : (v, s, d) Value.t =
  match x with
  | Value.Array _ -> x
  | Value.Shards { arrays; _ } ->
      Value.Array { at; a = Iarray.get arrays j; dead = None }
  | Value.Traced _ -> invalid_arg "Exec: a traced value has no arrays"
  | Value.Handle _ ->
      invalid_arg "Exec: a donated value is read as its consumer"

(* A view of [x]'s array: [x] itself where the view is all of it. Its memory
   stays unshared: a step of a partition reads the view and keeps it in no
   value it returns but a piece of its result. *)
let view (type v s d) mv (x : (v, s, d) Value.t) : (v, s, d) Value.t =
  let at = Prim.placement x and a = one x in
  let v =
    match (mv : M.t) with
    | Slice w -> slice a w
    | _ -> (
        match A.move mv a with
        | Some v -> v
        | None -> invalid_arg "Exec: a piece's layout expresses its view")
  in
  if v == a then x else Value.Array { at; a = v; dead = None }

(* The window [w] of the piece [x]. *)
let view_of_piece (x, w) = slice (one x) (Iarray.of_array w)

let rec on_device_of d = function
  | [] -> None
  | ((x, _) as p) :: ps ->
      if Rig.equal (A.device (one x)) d then Some (view_of_piece p)
      else on_device_of d ps

let rec borrowed d = function
  | [] -> None
  | p :: ps -> (
      match share d (view_of_piece p) with
      | Some a -> Some a
      | None -> borrowed d ps)

(* One of the windows [ps] on [at]'s device: a view of one there, else a
   borrow of one whose memory the device addresses, else a copy of the
   first. *)
let bring_one (type v s d e) at (ps : ((v, s, d) Value.t * M.range array) list)
    : (v, s, e) Value.t =
  let d = rig_of at in
  let a =
    match on_device_of d ps with
    | Some a -> a
    | None -> (
        match borrowed d ps with
        | Some a -> a
        | None -> A.to_device d (view_of_piece (List.hd ps)))
  in
  Value.Array { at; a; dead = None }

(* The boxes gathered into a fresh C-contiguous array on [at]'s device. A dtype
   narrower than a byte gathers on the host where the host does not address
   the device's memory, since a run may start inside a byte, and is then
   brought to the device. *)
let gather (type v s d e) at (dt : (v, s) D.t) shape
    (boxes : (M.range array * (v, s, d) Value.t * M.range array) list) :
    (v, s, e) Value.t =
  let d = rig_of at in
  let on =
    if D.bits dt mod 8 = 0 || Rig.reaches Rig.host d then d else Rig.host
  in
  let dst = A.create on dt shape in
  List.iter
    (fun (w, x, b) ->
      let src = slice (one x) (Iarray.of_array b) in
      A.transfer ~src ~dst:(slice dst (Iarray.of_array w)))
    boxes;
  Value.Array { at; a = bring d dst; dead = None }

(* An array whose writer is done, as an [iarray], without a copy. *)
external freeze : 'a array -> 'a iarray = "%opaque"

(* The array of the device at position [j] of [p]'s grid, where its window
   is empty: memory of no bytes of its own, where a view of a source would
   hold, and share, all of that source's memory. *)
let empty_window p shape dt j =
  let w = Devices.window ~by:"Exec.assemble" p shape j in
  let k = (Grid.devices (Devices.grid p)).(j) in
  A.create (Devices.rig (Devices.set p) k) dt (Route.extents w)

let piece_array p shape dt ps j =
  match ps.(j) with Some v -> one v | None -> empty_window p shape dt j

(* The value over [ps]' arrays, an empty window's fresh. *)
let assemble (type v s d e) (p : e Devices.placement) shape (dt : (v, s) D.t)
    (ps : (v, s, d) Value.t option array) : (v, s, e) Value.t =
  let first = piece_array p shape dt ps 0 in
  let n = Array.length ps in
  if n = 1 then Value.Array { at = p; a = first; dead = None }
  else begin
    let arrays = Array.make n first in
    for j = 1 to n - 1 do
      arrays.(j) <- piece_array p shape dt ps j
    done;
    Value.Shards { at = p; shape; arrays = freeze arrays; dead = None }
  end

(* Placing one array *)

(* The array [a] of a value at [at], placed at the one-device placement [p]:
   itself where [at] is [p], else as {!eager} places a value whose one piece
   holds the whole, without building the partition. A value of no elements
   is memory of no bytes of its own, where a borrow would share [a]'s. *)
let one_array at a p =
  if Devices.equal at p then a
  else
    let d = rig_of p and l = A.layout a in
    if L.numel l = 0 then A.create d (A.dtype a) (L.shape l) else bring d a

let to_one (type v s d e) (at : d Devices.placement) (a : (v, s) A.t)
    (p : e Devices.placement) : (v, s, e) Value.t =
  Value.Array { at = p; a = one_array at a p; dead = None }

(* Whether [b] lies over [a]'s memory: kept, [a]'s own buffer, or borrowed,
   sharing its bytes. A kept buffer of no bytes overlaps nothing
   ({!Rig.Buffer.overlaps}), yet a take of [a]'s memory kills it. *)
let over a b =
  let a = A.buffer a and b = A.buffer b in
  a == b || Rig.Buffer.overlaps a b

(* Whether [b] lies over the memory of an array of [xs] from position [i]. *)
let rec over_any xs b i =
  i < Iarray.length xs && (over (Iarray.get xs i) b || over_any xs b (i + 1))

(* [to_one], its array marked shared where it lies over [a]'s memory, as
   {!place} marks it. *)
let placed_one (type v s d e) (at : d Devices.placement) (a : (v, s) A.t)
    (p : e Devices.placement) : (v, s, e) Value.t =
  let b = one_array at a p in
  if over a b then Rig.Buffer.share (A.buffer b);
  Value.Array { at = p; a = b; dead = None }

(* Creations *)

(* The bytes of host memory a creation off the host computes at once: rig's
   largest staging allocation, through which its copy to the device passes
   ([piece_bytes], rig's copy.ml, which rig does not export; rig.mli states
   staging "in allocations of at most 32 MiB"). A copy of at most that holds one
   allocation, so the host holds a slab and one allocation. *)
let slab = 32 * 1024 * 1024

(* [f box q n] for each box of the elements [s] to [e] of shape [shape] in C
   order, in order: [box] fixes the axes before one, takes a run of that
   axis's rows, and all of every later axis, and holds the [n] elements from
   [q]. A run of elements is so at most two boxes an axis. *)
let each_box shape s e f =
  let r = Array.length shape in
  if r = 0 then (if s < e then f [||] s 1)
  else begin
    let inner = Array.make r 1 in
    for a = r - 2 downto 0 do
      inner.(a) <- inner.(a + 1) * shape.(a + 1)
    done;
    let q = ref s in
    while !q < e do
      (* The first axis whose row starts at [q] and ends by [e]. *)
      let a = ref 0 in
      while !q mod inner.(!a) <> 0 || !q + inner.(!a) > e do
        incr a
      done;
      let a = !a in
      let index t = !q / inner.(t) mod shape.(t) in
      let c = Int.min (shape.(a) - index a) ((e - !q) / inner.(a)) in
      let box =
        Array.init r (fun t : M.range ->
            if t < a then { start = index t; count = 1; step = 1 }
            else if t = a then { start = index a; count = c; step = 1 }
            else { start = 0; count = shape.(t); step = 1 })
      in
      f box !q (c * inner.(a));
      q := !q + (c * inner.(a))
    done
  end

(* The creation [op] computed by the host's [kernels] in slabs, each copied
   into its place in [dsts], its results' arrays, C-contiguous from offset 0
   on a device whose memory the host does not address, of a shape that has
   elements. A slab is a run of the window's elements in C order of at most
   {!slab} bytes of all results, which starts on a whole byte of each,
   computed as the boxes it covers into one host array a result: the
   window's own where it is one slab. Its copy passes through staging and
   returns once the host has moved its bytes ({!Rig.Buffer.submit_copy}), so
   the next slab reuses the host arrays, and the host holds a slab and its
   staging whatever the window. *)
let slabs ~by kernels set op (dsts : A.any iarray) =
  let host = Devices.on Devices.host in
  let (A.Any first) = Iarray.get dsts 0 in
  let layout = A.layout first in
  let n = L.numel layout in
  let bits =
    Iarray.fold_left (fun b (A.Any a) -> b + D.bits (A.dtype a)) 0 dsts
  in
  let step = Int.max 8 (slab * 8 / bits / 8 * 8) in
  let held = if n <= step then L.shape layout else Iarray.of_list [ step ] in
  let hosts =
    Iarray.map
      (fun (A.Any a) -> A.Any (A.create Rig.host (A.dtype a) held))
      dsts
  in
  let shape = Iarray.to_array (L.shape layout) in
  let s = ref 0 in
  while !s < n do
    let e = Int.min n (!s + step) in
    let k = e - !s in
    (* A reused array's spare bits past a slab's last element stay zero, as
       the device array's do. *)
    Iarray.iter
      (fun (A.Any h) ->
        let bits = D.bits (A.dtype h) in
        if bits < 8 && k * bits mod 8 <> 0 then
          Rig.Buffer.blit_from_string "\000" 0 (A.buffer h) (k * bits / 8) 1)
      hosts;
    each_box shape !s e (fun box q c ->
        if c = n then
          let into j (f : _ Value.form) =
            Value.Array
              {
                at = f.placement;
                a = A.expect f.dtype (Iarray.get hosts j);
                dead = None;
              }
          in
          let r = Prim.results_at host [| layout |] into op in
          on_device ~by kernels set r 0 op
        else
          let op, origin = Prim.within op box in
          let op = Prim.offset op origin in
          let extents = Route.extents box in
          let run = M.{ start = q - !s; count = c; step = 1 } in
          let w = Iarray.of_list [ run ] in
          let into j (f : _ Value.form) =
            let (A.Any h) = Iarray.get hosts j in
            let a = Option.get (A.move (M.Reshape extents) (slice h w)) in
            let a = A.expect f.dtype (A.Any a) in
            Value.Array { at = f.placement; a; dead = None }
          in
          let r = Prim.results_at host [| L.contiguous extents |] into op in
          on_device ~by kernels set r 0 op);
    Iarray.iteri
      (fun j (A.Any h) ->
        let (A.Any d) = Iarray.get dsts j in
        let dt = A.dtype h in
        let row = Rig.Buffer.row ~dst_offset:(D.bytes dt !s) (D.bytes dt k) in
        ignore
          (Rig.Buffer.submit_copy ~src:(A.buffer h) ~dst:(A.buffer d) [| row |]
            : Rig.Point.t))
      hosts;
    s := e
  done

(* Whether [b]'s bytes from [i] on are its first. *)
let rec repeats b i =
  i = String.length b || (b.[i] = b.[0] && repeats b (i + 1))

(* The byte every byte of [op]'s one result holds, where [op] is a map of
   one constant whose bits are one byte repeated, as zero and every value of
   a byte or under one are: [Some c], [None] otherwise. *)
let repeated : type r. r Value.prim -> char option = function
  | Value.Map { prog; outs = [ dt ]; _ } when P.is_single prog -> (
      match Iarray.get prog.nodes (Iarray.length prog.nodes - 1) with
      | Const (_, b) ->
          let bits = D.bits dt in
          if bits < 8 then begin
            let e = Char.code b.[0] land ((1 lsl bits) - 1) and c = ref 0 in
            for i = 0 to (8 / bits) - 1 do
              c := !c lor (e lsl (i * bits))
            done;
            Some (Char.chr !c)
          end
          else if repeats b 1 then Some b.[0]
          else None
      | _ -> None)
  | _ -> None

(* Sets [a]'s bytes to [c] where they hold whole elements, and a sub-byte
   array's last byte to [c]'s elements there, its spare bits zero: on [a]'s
   device, a fill dropped as nx.array drops one, since rig's stamps order
   every later access of the memory after it. *)
let set_bytes (A.Any a) c =
  let b = A.buffer a and bits = D.bits (A.dtype a) in
  let n = L.numel (A.layout a) in
  let fill first length c =
    let v = Rig.Buffer.view b ~first ~length in
    ignore (Rig.Buffer.submit_fill v c : Rig.Point.t)
  in
  let whole = n * bits / 8 in
  fill 0 whole c;
  if whole < Rig.Buffer.length b then
    fill whole 1 (Char.chr (Char.code c land ((1 lsl (n * bits mod 8)) - 1)))

(* The creation [op], a map of no loads on device [p], whose set has no
   kernels: its elements come from numbers alone. Its results are made on
   [p]'s device. One whose bytes repeat one byte sets them there
   ({!repeated}); otherwise the host's kernels compute them, into their
   memory where the host addresses it, else in {!slabs}. Its bits are the
   host form's, by the window law. *)
let created : type r.
    by:string -> unit Devices.placement -> L.t array -> r Value.prim -> r =
 fun ~by p layouts op ->
  let host = Devices.on Devices.host in
  let set = Devices.set host in
  let kernels = kernels_of ~by ~op:(Prim.name op) set in
  let r = Prim.results_at p layouts (fun k f -> alloc k f) op in
  let dsts = dsts op r in
  (match repeated op with
  | Some c -> set_bytes (Iarray.get dsts 0) c
  | None when Rig.reaches Rig.host (rig_of p) ->
      let into k (f : _ Value.form) =
        let a = A.expect f.dtype (Iarray.get dsts k) in
        let a = Option.get (A.borrow Rig.host a) in
        Value.Array { at = f.placement; a; dead = None }
      in
      on_device ~by kernels set (Prim.results_at host layouts into op) 0 op
  | None -> if L.numel layouts.(0) > 0 then slabs ~by kernels set op dsts);
  r

let windows : type r d.
    by:string ->
    ?into:d Value.any ->
    unit Devices.placement ->
    L.t array ->
    r Value.prim ->
    r =
 fun ~by ?into p layouts op ->
  match op with
  | Value.Move (mv, x) -> view_at ~by ~share:true p A.move mv x
  | Value.Bitcast (dt, x) -> view_at ~by ~share:true p A.bitcast dt x
  | Value.Place _ | Value.Check _ ->
      invalid_arg "Exec.windows: a placement or a check"
  | Value.Map { at = Some _; loads; _ }
    when Iarray.length loads = 0 && Devices.bare p ->
      created ~by p layouts op
  | Value.Map _ | Value.Reduce _ | Value.Scan _ | Value.Gather _
  | Value.Gather_ranges _ | Value.Scatter _ | Value.Sort _ | Value.Unique _
  | Value.Fold _ | Value.Fft _ | Value.Linalg _ | Value.Assemble _
  | Value.Contract _ | Value.Copy _ | Value.Attention _ ->
      (* Fresh results on the route's one device, computed there by its
         kernels over the operands, which lie there. *)
      let r = Prim.results_at p layouts (fun k f -> alloc ?into k f) op in
      let set = Devices.set p in
      let kernels = kernels_of ~by ~op:(Prim.name op) set in
      on_device ~by kernels set r (Option.get (Grid.one (Devices.grid p))) op;
      r

(* [windows], over the memory [into]'s array holds, or {!local} where the
   two give one result: a map beside its loads into fresh results, whose
   one result, if alone, is laid out C-contiguous from offset 0, as
   [windows] lays it. [into] passes on as it came: a donating call
   allocates no option for it. *)
let run : type r d.
    by:string ->
    ?into:d Value.any ->
    origin:Prim.origin ->
    unit Devices.placement ->
    L.t array ->
    r Value.prim ->
    r =
 fun ~by ?into ~origin p layouts op ->
  let op = Prim.offset op origin in
  match (into, op) with
  | None, Value.Map { layout; outs; _ }
    when is_local op
         && (match outs with
            | [ _ ] -> L.is_contiguous layout && L.offset layout = 0
            | _ -> true) ->
      local_in ~by layouts op
  | _ -> windows ~by ?into p layouts op

let eager = { Partition.run; piece; view; bring = bring_one; gather; assemble }

(* Whether [a] lies over one of [own]'s buffers. A loop: [Iarray.exists] would
   allocate a closure. *)
let over_own own a =
  let b = A.buffer a and i = ref 0 in
  while !i < Iarray.length own && Iarray.get own !i != b do
    incr i
  done;
  !i < Iarray.length own

let passing own =
  let run : type r d.
      by:string ->
      ?into:d Value.any ->
      origin:Prim.origin ->
      unit Devices.placement ->
      L.t array ->
      r Value.prim ->
      r =
   fun ~by ?into ~origin p layouts op ->
    match op with
    | Value.Move (mv, x) when over_own own (one x) ->
        view_at ~by ~share:false p A.move mv x
    | Value.Bitcast (dt, x) when over_own own (one x) ->
        view_at ~by ~share:false p A.bitcast dt x
    | _ -> run ~by ?into ~origin p layouts op
  in
  { eager with run }

(* Placing values *)

(* One array placed on one device needs no partition ({!to_one}). *)
let value : type v s d e.
    by:string -> e Devices.placement -> (v, s, d) Value.t -> (v, s, e) Value.t
    =
 fun ~by p x ->
  match x with
  | Value.Traced _ ->
      invalid_arg "Exec.value: a traced value is placed by its owner"
  | Value.Handle _ ->
      invalid_arg "Exec.value: a donated value is placed as its consumer"
  | Value.Array { at; a; _ } when Grid.count (Devices.grid p) = 1 ->
      to_one at a p
  | Value.Array _ | Value.Shards _ -> Partial.place eager ~by p x

let place : type v s d e.
    by:string -> e Devices.placement -> (v, s, d) Value.t -> (v, s, e) Value.t
    =
 fun ~by p x ->
  match x with
  | Value.Array { at; a; _ } when Grid.count (Devices.grid p) = 1 ->
      placed_one at a p
  | _ ->
      let y = value ~by p x in
      (* A value over [x]'s memory, kept or borrowed, shares it. *)
      let xs = Prim.arrays x and ys = Prim.arrays y in
      for j = 0 to Iarray.length ys - 1 do
        let b = Iarray.get ys j in
        if over_any xs b 0 then Rig.Buffer.share (A.buffer b)
      done;
      y

(* The fast path *)

let map ~by kernels at p dt x loads =
  mapped ~by kernels at p (destination dt x) loads

(* The contraction of live arrays on one device, at physically one placement
   whose set has kernels, computed by them without building the operation into
   a result of the shape its rule gives; a decline raises. [None] elsewhere and
   where the pairs do not fit the operands: the operation decides those. *)
let contract (type v s a b c e d) ~by ~batch ~contracting ~acc
    (dt : (v, s) D.t) (x : (a, b, d) Value.t) (y : (c, e, d) Value.t)
    (init : (v, s, d) Value.t option) : (v, s, d) Value.t option =
  match (x, y) with
  | Value.Array rx, Value.Array ry
    when rx.at == ry.at && rx.dead == None && ry.dead == None -> (
      let at = rx.at in
      let set = Devices.set at in
      let array =
        match init with
        | None -> Some None
        | Some (Value.Array ri) when ri.at == at && ri.dead == None ->
            Some (Some ri.a)
        | Some _ -> None
      in
      let shape =
        Nx_kernel.Shape.contract ~batch ~contracting ~segments:None
          (Iarray.to_array (L.shape (A.layout rx.a)), None)
          (Iarray.to_array (L.shape (A.layout ry.a)), None)
      in
      match (array, shape, Grid.one (Devices.grid at), Devices.kernels set) with
      | Some array, Ok shape, Some k, Some (module K) -> (
          let dst = A.create (Devices.rig set k) dt (Iarray.of_array shape) in
          match
            K.contract ~batch ~contracting ~segments:None ~acc ~dst
              ~init:array
              { array = A.Any rx.a; scale = None }
              { array = A.Any ry.a; scale = None }
          with
          | Done -> Some (Value.Array { at; a = dst; dead = None })
          | Declined ->
              let dtype i = D.Any (A.dtype i) in
              let init = Option.to_list (Option.map dtype array) in
              refuses ~by ~kernels:K.name "Contract" (A.device dst)
                (dtype rx.a :: dtype ry.a :: init)
          | refusal ->
              let init = Option.to_list (Option.map (fun i -> A.Any i) array) in
              A.refused by refusal
                (A.Any dst :: A.Any rx.a :: A.Any ry.a :: init))
      | _ -> None)
  | _ -> None
