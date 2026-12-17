(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module L = Nx_array.Layout
module M = Nx_array.Move

type engine = {
  run :
    'r 'd.
    by:string ->
    ?into:'d Value.any ->
    origin:Prim.origin ->
    unit Devices.placement ->
    Nx_array.Layout.t array ->
    'r Value.prim ->
    'r;
  piece :
    'v 's 'd.
    ('v, 's, 'd) Value.t -> int -> 'd Devices.placement -> ('v, 's, 'd) Value.t;
  view :
    'v 's 'd. Nx_array.Move.t -> ('v, 's, 'd) Value.t -> ('v, 's, 'd) Value.t;
  bring :
    'v 's 'd 'e.
    'e Devices.placement ->
    (('v, 's, 'd) Value.t * Nx_array.Move.range array) list ->
    ('v, 's, 'e) Value.t;
  gather :
    'v 's 'd 'e.
    'e Devices.placement ->
    ('v, 's) Value.dtype ->
    int iarray ->
    (Nx_array.Move.range array
    * ('v, 's, 'd) Value.t
    * Nx_array.Move.range array)
    list ->
    ('v, 's, 'e) Value.t;
  assemble :
    'v 's 'd 'e.
    'e Devices.placement ->
    int array ->
    ('v, 's) Value.dtype ->
    ('v, 's, 'd) Value.t option array ->
    ('v, 's, 'e) Value.t;
}

(* Windows *)

(* Whether [w] starts at the origin, from axis [i] on. *)
let rec at_origin (w : M.range array) i =
  i = Array.length w || (w.(i).start = 0 && at_origin w (i + 1))

(* [inner], a window of the whole, as a window of the piece holding [outer]:
   [inner] itself where [outer] starts at the origin, as a whole's does. *)
let relative (outer : M.range array) (inner : M.range array) =
  if at_origin outer 0 then inner
  else
    Array.map2
      (fun (o : M.range) (i : M.range) -> { i with start = i.start - o.start })
      outer inner

(* The window [a] and [b] share, or [None] where they share no element. *)
let meet (a : M.range array) (b : M.range array) =
  let box =
    Array.map2
      (fun (x : M.range) (y : M.range) ->
        let start = max x.start y.start in
        let stop = min (x.start + x.count) (y.start + y.count) in
        { x with start; count = stop - start })
      a b
  in
  if Array.exists (fun (r : M.range) -> r.count <= 0) box then None
  else Some box

let slice w = M.Slice (Iarray.of_array w)
let counts w = Array.map (fun (r : M.range) -> r.count) w

(* Whether [a] and [b] are one window, without the polymorphic comparison's
   call into the runtime. *)
let rec same_from (a : M.range array) (b : M.range array) i =
  i = Array.length a
  ||
  let x = a.(i) and y = b.(i) in
  x.start = y.start && x.count = y.count && x.step = y.step
  && same_from a b (i + 1)

let same a b = Array.length a = Array.length b && same_from a b 0

(* Replicas

   On a set whose devices are of several architectures, two devices that hold
   one share could compute it to different bits. The first device holding a
   share decides: the devices of its architecture compute it, and the others
   receive a copy of its result. *)

let source p j =
  let i = Devices.leader p j in
  let arch j = Rig.arch (Devices.rig p j) in
  if String.equal (arch i) (arch j) then j else i

let copy e here x = e.bring here [ (x, Array.map Route.full (Prim.shape x)) ]

(* Reading *)

let read (type v s d) e (x : (v, s, d) Value.t) (here : d Devices.placement) w :
    (v, s, d) Value.t =
  let at = Prim.placement x in
  if Route.empty w then e.assemble here (counts w) (Prim.dtype x) [| None |]
  else
    let j = Devices.index at here in
    if j < 0 then invalid_arg "Partition.read: no piece on the device";
    let held = Devices.window at (Prim.shape x) j in
    if not (Route.contains held w) then
      invalid_arg "Partition.read: the window is not held";
    let piece = e.piece x j here in
    if same held w then piece else e.view (slice (relative held w)) piece

(* Sums *)

let identity (type v s d) e ~by (here : d Devices.placement)
    (dt : (v, s) Value.dtype) shape : (v, s, d) Value.t =
  let module D = Nx_array.Dtype in
  let module E = Nx_kernel.Prog.E in
  let zero = E.const dt (D.zero dt) in
  let x =
    match D.kind dt with
    | D.Float | D.Complex -> E.neg zero
    | D.Signed | D.Unsigned | D.Boolean -> zero
  in
  let layout = L.contiguous (Iarray.of_array shape) in
  let prog = Nx_kernel.Prog.of_exprs ~ins:[||] [| E.any x |] in
  fst
    (e.run ~by ~origin:Prim.no_origin here [| layout |]
       (Value.Map
          { layout; prog; outs = Value.[ dt ]; loads = [||]; at = Some here }))

(* Windows *)

let is_local (route : unit Route.t) op =
  let p = route.result in
  Devices.size p = 1 && Prim.lies_at p op

(* [op] where its device [here] computes it: a loop of no loads names its
   placement. *)
let at_device : type r. unit Devices.placement -> r Value.prim -> r Value.prim
    =
 fun here op ->
  match op with
  | Value.Map ({ at = Some _; _ } as m) -> Value.Map { m with at = Some here }
  | Value.Reduce ({ at = Some _; _ } as m) ->
      Value.Reduce { m with at = Some here }
  | Value.Scan ({ at = Some _; _ } as m) -> Value.Scan { m with at = Some here }
  | _ -> op

(* The shape of [op]'s result at position [i], laid out as [layouts]: one
   layout per result of a routine, one shared by the results of any other
   operation. *)
let shape_at layouts i =
  let l = if i < Array.length layouts then layouts.(i) else layouts.(0) in
  Iarray.to_array (L.shape l)

(* [op] as the device [here], which holds no group's first term of its sum,
   computes it ({!Prim.off_first}): a contraction's [init] that is no sum joins
   on the first device alone, the others starting from the identity; products
   that are no sum join an [init] that is one there too, the others' terms being
   [init]'s. *)
let off_first : type r.
    engine -> by:string -> unit Devices.placement -> r Value.prim ->
    (int -> bool) -> r Value.prim =
 fun e ~by here op summed ->
  match op with
  | Value.Contract ({ init = Some i; _ } as c) when not (summed 2) ->
      let zero = identity e ~by here (Prim.dtype i) (Prim.shape i) in
      Value.Contract { c with init = Some zero }
  | Value.Contract { init = Some i; _ } when not (summed 0 || summed 1) ->
      Value.Copy i
  | _ -> Prim.off_first op summed

let windows : type r d.
    engine ->
    by:string ->
    ?into:d Value.any ->
    ?origin:Prim.origin ->
    unit Route.t ->
    L.t array ->
    r Value.prim ->
    r =
 fun e ~by ?into ?(origin = Prim.no_origin) route layouts op ->
  (match route.compute with
  | Windows -> ()
  | Partials ->
      invalid_arg "Partition.windows: a route that computes by partials");
  if is_local route op then e.run ~by ?into ~origin route.result layouts op
  else
    let p = route.result in
    if Devices.size p = 1 then
      (* On one device each operand is read whole: itself where it lies there,
         and otherwise its piece there. *)
      let whole _ x =
        if Prim.placement x == p then x
        else read e x p (Array.map Route.full (Prim.shape x))
      in
      e.run ~by ?into ~origin p layouts (Prim.mapi whole op)
    else
      (* Each device's window [w] of the first result, computed there over each
         operand's window ({!Route.window}). A device computes where a result's
         window there holds elements. Balanced windows put the empty ones last,
         so the first device's windows are empty only where every device's are;
         it then computes, so that the kernels answer for the operation as on
         one device. A loop given at an origin already computes a window: its
         coordinates are offset before it is cut again. *)
      let op = Prim.offset op origin in
      let rule = Prim.rule op in
      let n = Devices.size p in
      (* Each device's window of each layout's results, the first's first; its
         results there are fresh and C-contiguous. *)
      let windows l =
        let s = Iarray.to_array (L.shape l) in
        Array.init n (Devices.window p s)
      in
      let ws = Array.map windows layouts in
      let holds j (w : M.range array array) = not (Route.empty w.(j)) in
      (* A device that holds no group's first term of a sum adds no whole
         operand ({!Prim.off_first}). *)
      let summed =
        if not (Devices.partial p) then None
        else
          let (Prim.Operands xs) = Prim.operands op in
          let ps =
            Array.of_list
              (List.map
                 (fun (Value.Any x) -> Devices.partial (Prim.placement x))
                 xs)
          in
          Some (fun i -> ps.(i))
      in
      let computes j = j = 0 || Array.exists (holds j) ws in
      let local j =
        let here = Devices.nth p j and w = ws.(0).(j) in
        let view i x =
          read e x here (Route.window rule ~operand:i (Prim.shape x) w)
        in
        let op, origin = Prim.local (Prim.mapi view op) w in
        let op =
          match summed with
          | Some summed when Devices.term p j <> 0 ->
              off_first e ~by here op summed
          | Some _ | None -> op
        in
        let contiguous w = L.contiguous (Route.extents w.(j)) in
        let layouts = Array.map contiguous ws in
        let into =
          Option.map (fun (Value.Any v) -> Value.Any (e.piece v j here)) into
        in
        e.run ~by ?into ~origin here layouts (at_device here op)
      in
      let copies j = computes j && source p j <> j in
      let rs =
        Array.init n (fun j ->
            if computes j && not (copies j) then Some (local j) else None)
      in
      Prim.zip op rs (fun i vs ->
          let copied j v =
            if copies j then
              Some (copy e (Devices.nth p j) (Option.get vs.(source p j)))
            else v
          in
          let vs = Array.mapi copied vs in
          let dt = Prim.dtype (Option.get (Array.find_map Fun.id vs)) in
          e.assemble p (shape_at layouts i) dt vs)

(* Placing *)

(* Whether a source window before index [i] is [sw]: each distinct source
   window is read at its first index, so that the boxes come in that
   order. *)
let rec seen src i sw = i >= 0 && (same src.(i) sw || seen src (i - 1) sw)

(* [x]'s pieces and the windows they hold. [pieces.(i)] is [x] until a window
   first reads it. *)
type ('v, 's, 'd) held = {
  x : ('v, 's, 'd) Value.t;
  src : M.range array array;
  pieces : ('v, 's, 'd) Value.t array;
}

let held x =
  let at = Prim.placement x in
  if Devices.partial at then invalid_arg "Partition.held: a sum's terms";
  let n = Devices.size at in
  let src = Array.init n (Devices.window at (Prim.shape x)) in
  { x; src; pieces = Array.make n x }

let piece_of (e : engine) h i =
  if h.pieces.(i) == h.x then
    h.pieces.(i) <- e.piece h.x i (Devices.nth (Prim.placement h.x) i);
  h.pieces.(i)

(* The first index from [i] of a source of window [sw] on [d], else [i]. *)
let on_rig h d sw i =
  let at = Prim.placement h.x in
  let rec from i' =
    if i' = Array.length h.src then i
    else if same h.src.(i') sw && Rig.equal (Devices.rig at i') d then i'
    else from (i' + 1)
  in
  from i

(* From the pieces that hold all of [w], or gathered from the box each distinct
   source window shares with it, from a piece on [here]'s device where one holds
   that window. *)
let take (e : engine) h here w =
  let n = Array.length h.src in
  let holders = ref [] in
  for i = n - 1 downto 0 do
    if Route.contains h.src.(i) w then
      holders := (piece_of e h i, relative h.src.(i) w) :: !holders
  done;
  match !holders with
  | _ :: _ -> e.bring here !holders
  | [] ->
      let d = Devices.rig here 0 in
      let boxes = ref [] in
      for i = n - 1 downto 0 do
        let sw = h.src.(i) in
        if not (seen h.src (i - 1) sw) then
          match meet sw w with
          | None -> ()
          | Some box ->
              let v = piece_of e h (on_rig h d sw i) in
              boxes := (relative w box, v, relative sw box) :: !boxes
      done;
      e.gather here (Prim.dtype h.x) (Route.extents w) !boxes

let place (type v s d e) e (p : e Devices.placement) (x : (v, s, d) Value.t) :
    (v, s, e) Value.t =
  let at = Prim.placement x and shape = Prim.shape x in
  let there = Devices.equal at p in
  (* A device's piece of a sum is its own term: moving it elsewhere would
     read one term as the value. *)
  if Devices.partial at && not there then
    invalid_arg "Partition.place: a sum placed elsewhere, which closes";
  let n = Devices.size p in
  let ps =
    if there then Array.init n (fun j -> Some (e.piece x j (Devices.nth at j)))
    else
      let h = held x in
      Array.init n (fun j ->
          let w = Devices.window p shape j in
          if Route.empty w then None else Some (take e h (Devices.nth p j) w))
  in
  e.assemble p shape (Prim.dtype x) ps
