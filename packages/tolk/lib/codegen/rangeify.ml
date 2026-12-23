(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape
open Indexing

let rule = Pattern_matcher.rule
let rule_ctx = Pattern_matcher.rule_ctx

(* The matcher that rewrites each node of the operations [ops] by [f]. *)
let on ops f =
  let node = Upat.v ~op:(Op.Set.of_list ops) ~name:"x" () in
  Pattern_matcher.v (fun () -> [ rule_ctx node (fun ctx m -> f ctx (m "x")) ])

let before_sources ?(pass = Fixed_point) ctx pm u =
  graph_rewrite ~calls:Skip ~pass ~ctx u (Before_sources pm)

let after_sources ?(pass = Fixed_point) ctx pm u =
  graph_rewrite ~calls:Skip ~pass ~ctx u (After_sources pm)

(* Ranges

   Each store, reduction and stage takes ranges of its own ([add_ranges]), and
   the reads this makes are pushed to the sources until each is of storage or of
   a stage ([push_index]). *)

(* What the rewrites of a graph share. *)
type ctx = {
  fresh : fresh; (* The numbers of the ranges made here. *)
  first : int; (* The first slot of the storage made here. *)
  memo : memo; (* The indices moved. *)
}

let read x idx =
  let r = index x idx in
  if is_invalid (base x) then expand invalid (shape r) else r

(* An index into [x], an operation's value, as one into its source [s]: without
   the axes [s] lacks, and 0 on those [x] broadcasts it over. *)
let broadcast_index x s idx =
  if not (Op.Set.mem (op x) Op.Set.broadcastable) then idx
  else
    let idx = List.drop (ndim x - ndim s) idx in
    List.map2 (fun size i -> if size = Int 1 then int 0 else i) (shape s) idx

(* The index [idx] into the movement [m], moved to its source, the reads in it,
   as a gather's, held. *)
let moved memo m idx =
  let idx, restored = hold_reads idx in
  restored (apply_movement_op ~memo (shape (nth m 0)) (marg m) idx)

(* The read at [idx] of the pad [m]: its source's, 0 where [idx] is padding. *)
let read_padded memo m idx =
  let idx = moved memo m idx in
  gated idx (read (nth m 0) idx)

let add_ranges { fresh; memo; _ } x =
  match (op x, src x, arg x) with
  | Op.Store, [ dst; _ ], _ ->
      let value = nth (Shape.store dst (nth x 1)) 1 in
      let r = new_ranges fresh (shape dst) in
      Some (end_ (store (index dst r) (read value r)) r)
  | Op.Reduce, v :: closed, Reduce { num_axes; _ } ->
      let r = new_ranges fresh (List.take num_axes (shape v)) in
      Some (replace x ~src:((v :: r) @ closed))
  | Op.Stage, v :: over, _ ->
      let r = new_ranges fresh (shape v) in
      Some (view_as (replace x ~src:((read v r :: over) @ r)) (shape x))
  | Op.Index, _, _ when not (is_gather x) -> (
      let m = nth x 0 and idx = List.tl (src x) in
      if op m = Op.Pad then Some (read_padded memo m idx)
      else match gated idx x with y when y == x -> None | y -> Some y)
  | _ -> None

(* The read at [idx] of [x], itself an index: each position of [x] takes the
   indices of [idx] that run along its axes, and the axes of [x]'s source left
   take the rest. *)
let index_of_index x idx =
  let rec go idx = function
    | [] -> idx
    | i :: is ->
        let n = ndim i in
        (if n = 0 then i else read i (List.take n idx))
        :: go (List.drop n idx) is
  in
  Ops.index (nth x 0) (go idx (List.tl (src x)))

(* Whether the state [x] of storage is one invalid store that covers it
   whole. *)
let wholly_invalid x =
  match src x with
  | [ buf; e ] when op e = Op.End -> (
      let st = nth e 0 and closed = List.tl (src e) in
      let covers dst =
        let trips = List.fold_left (fun n r -> mul n (nth r 0)) (int 1) in
        List.for_all (fun r -> Nodes.mem r (ranges dst)) closed
        && resolve ~default:false (eq (trips closed) (sint_to_uop (numel buf)))
      in
      match src st with
      | [ dst; value ] when op st = Op.Store ->
          op dst = Op.Index
          && nth dst 0 == buf
          && is_invalid (base value)
          && covers dst
      | _ -> false)
  | _ -> false

(* The read [i] of an element of a computed value, as reads of the elements of
   the value's sources it is computed from. *)
let push_index { memo; _ } i =
  let x = nth i 0 and idx = List.tl (src i) in
  match (op x, arg x) with
  | Op.Index, _ -> Some (index_of_index x idx)
  | Op.Stack, _ ->
      let lanes = List.map (fun s -> read s (List.tl idx)) (src x) in
      Some (stack_select (List.hd idx) lanes)
  | Op.Pad, _ -> Some (read_padded memo x idx)
  | Op.Reduce, Reduce { op; num_axes } ->
      let closed = List.tl (src x) in
      let value = read (nth x 0) (List.take num_axes closed @ idx) in
      Some
        (v Op.Reduce ~src:(value :: closed) ~arg:(Reduce { op; num_axes = 0 }))
  | Op.After, _ when wholly_invalid x -> Some invalid
  | _ when is_movement x -> Some (read (nth x 0) (moved memo x idx))
  | _ when is_elementwise x ->
      let source s =
        if op s = Op.Const then s else read s (broadcast_index x s idx)
      in
      Some (replace x ~src:(List.map source (src x)))
  | _ -> None

let pm_add_ranges = on Op.[ Store; Reduce; Stage; Index ] add_ranges
let pm_push_ranges = on [ Op.Index ] push_index

let is_scalar_param x =
  match op x with
  | Op.Param | Op.Extern -> addrspace x = Some Dtype.Alu
  | _ -> false

(* Arguments of calls compiled on their own

   Such a call, of a kernel given as code or a precompiled body, takes as it is
   a variable, a load, a call's result and, if precompiled, any scalar. It takes
   storage, a stage or a run of either as it is where that starts as its
   parameter assumes ({!Ops.type-param_arg}). It reads a copy of any other
   value.

   Where a copy would not do, the argument is refused. A call that writes it, or
   may where its body does not show its writes, would write the copy: given
   [a[::2]], every other element of [a], in storage of its own. A constant needs
   no storage. No store before the call can hold a value that loops move along.
   New storage may not start as the parameter assumes: given rows 20 bytes
   apart, a kernel that loads four floats at once would load them off their
   boundary. *)

let rec strip_reshape s =
  if op s = Op.Reshape then strip_reshape (nth s 0) else s

let pp_start ppf (align, phase) =
  if phase = 0 then Format.fprintf ppf "on a %d-byte boundary" align
  else Format.fprintf ppf "%d bytes past a %d-byte boundary" phase align

(* Whether the call [c] can take its argument [a] as it is, wherever it starts.
   Preparing the graph has made each run of storage one shrink of it
   ({!Prepare.prepare_rangeify}). *)
let passed c a =
  let precompiled = match arg c with Call i -> i.precompile | _ -> false in
  kernel_boundary a
  || is_scalar_param (without_after a)
  || op a = Op.Load
  || op a = Op.Call
  || (precompiled && addrspace a = Some Dtype.Alu && shape a = [])
  || run_of_stored a

(* How a call can take an argument. *)
type taken =
  | As_is
  | Off_start of (int * int) (* As a copy: its parameter assumes this start. *)
  | Copied (* As a copy: no call takes such a value as it is. *)

(* How the call [c] can take the argument [s], whose parameter assumes the start
   [param], if any. *)
let taken c ~param s =
  if not (passed c s) then Copied
  else
    match param with
    | Some param when not (Shape.fits_start ~param (Shape.storage_phase s)) ->
        Off_start param
    | _ -> As_is

(* Why a call is refused the argument [s], which it can take as [taken] says, if
   it is. [written] is whether the call writes [s], or may. *)
let refusal ~written ~param taken s =
  let off_start param why =
    Some
      (Format.asprintf
         "which starts %a, where its parameter assumes a start %a: the call \
          cannot take it as it is, and %s"
         pp_start (Shape.storage_phase s) pp_start param why)
  in
  let reads_storage () =
    List.exists
      (fun n -> Op.Set.mem (op n) Op.Set.defines)
      (toposort ~calls:Skip s)
  in
  match taken with
  | As_is -> None
  | Off_start param when written -> off_start param "would write a copy"
  | Copied when written ->
      Some
        "which is neither storage nor a run of its elements: the write would \
         land in a copy"
  | _ when not (reads_storage ()) ->
      Some "a constant: store it into storage first"
  | Off_start param when moves_with_loop s ->
      off_start param
        "no store before the call can hold a value a loop moves along"
  | Copied when moves_with_loop s ->
      Some
        "which moves with a loop and is no row of storage it can take: store \
         it into storage first"
  | Off_start _ | Copied -> (
      match param with
      | Some param when not (Shape.fits_start ~param Shape.allocated_start) ->
          Some
            (Format.asprintf
               "which would be stored whole %a, where its parameter assumes a \
                start %a"
               pp_start Shape.allocated_start pp_start param)
      | _ -> None)

(* The arguments of the call [c], compiled on its own, that are stored whole
   before it. *)
let stored_arguments c =
  let body = nth c 0 in
  let written = Shape.written_params body
  and starts = Shape.param_starts body in
  let writes i =
    match written with
    | None -> (true, "may write")
    | Some w when List.mem i w -> (true, "writes")
    | Some _ -> (false, "reads")
  in
  let refuse i a verb why =
    invalid_arg
      (Format.asprintf "a call %s its argument %d, of shape %a, %s" verb i
         pp_shape (shape a) why)
  in
  let stored i a =
    let s = strip_reshape a and param = List.assoc_opt i starts in
    match taken c ~param s with
    | As_is -> None
    | taken -> (
        let written, verb = writes i in
        match refusal ~written ~param taken s with
        | Some why -> refuse i a verb why
        (* Scheduling copies storage the call writes through another argument,
           once each trip in a loop: stored here, the copy would be made
           once. *)
        | None when kernel_boundary s && Shape.reads_storage_written c i -> None
        | None -> Some s)
  in
  List.filter_map Fun.id (List.mapi stored (List.tl (src c)))

(* Stages

   A value that several uses index, each its own way, or that a broadcast reads
   again, takes a stage, as does a reduction read through padding. {!Fusion}
   then stores it, or computes it where it is read where that costs little. *)

(* What indexes a node. *)
type use =
  | One of t (* One node, whose index the reads of its consumers share. *)
  | Padded of t
      (* As [One], under a padding to at least twice the elements. Computed
         there, a reduction runs at every output of the padding: 15 sums joined
         to 3088 elements by padding would run at each of the 3103. *)
  | Repeated of float (* A broadcast, which reads each element this often. *)
  | Several

let join u u' =
  match (u, u') with
  | (One x, One x' | Padded x, Padded x') when x == x' -> u
  | Repeated n, Repeated n' -> Repeated (Float.max n n')
  | (Repeated _ as u), _ | _, (Repeated _ as u) -> u
  | _ -> Several

let computes x =
  (is_elementwise x || op x = Op.Reduce || op x = Op.Shrink) && not (weak x)

(* How the stage of [x] is kept, if [x] takes one: [use] is what indexes it, and
   [gathered] how many elements its gathers read in all, if it has any. *)
let kept x use ~gathered =
  match (use, gathered) with
  | Repeated _, Some _ -> Some Broadcast
  | _, Some n when n > float_of_int (max_numel x) -> Some Broadcast
  | _, Some _ -> Some Removable
  | Several, None when computes x -> Some Removable
  | Padded _, None when op x = Op.Reduce && computes x -> Some Removable
  | Repeated _, None when computes x -> Some Broadcast
  | _ -> None

(* The values of [tsink] that take a stage, each with how the stage is kept. *)
let count_uses tsink =
  let uses = Tbl.create 64 and stages = Tbl.create 64 in
  (* How many elements the gathers of a value read, in all. *)
  let gathered = Tbl.create 4 in
  let add s use =
    let use = Option.fold ~none:use ~some:(join use) (Tbl.find_opt uses s) in
    Tbl.replace uses s use
  in
  (* Each node comes after those that read it, so its uses are all counted. *)
  let visit x =
    let use = Tbl.find uses x in
    if not (Tbl.mem stages x) then
      Option.iter (Tbl.replace stages x)
        (kept x use ~gathered:(Tbl.find_opt gathered x));
    (* A kernel, a movement, a reduction and a gather are each a use of their
       own. *)
    let distinct =
      Tbl.mem stages x || kernel_boundary x
      || op x = Op.Call
      || is_gather x
      ||
      match use with
      | One _ | Padded _ -> is_movement x || op x = Op.Reduce
      | Several | Repeated _ -> false
    in
    let repeated =
      match use with Repeated n -> n | One _ | Padded _ | Several -> 1.
    in
    let use =
      match use with
      | Padded _ when is_movement x -> Padded x
      | _ when distinct -> One x
      | _ -> use
    in
    let broadcasts =
      Op.Set.mem (op x) Op.Set.broadcastable || op x = Op.Expand
    in
    let add_source s =
      let n = if broadcasts then max_numel x / max_numel s else 1 in
      let doubled = op x = Op.Pad && max_numel x >= 2 * max_numel s in
      add s
        (match use with
        | _ when n >= 2 -> Repeated (repeated *. float_of_int n)
        | One _ when doubled -> Padded x
        | _ -> use)
    in
    List.iter add_source (src x);
    (* A gather reads its source at positions it loads, so a source other than
       storage or a view of it takes a stage, a broadcast one if its gathers
       read more elements than it holds. *)
    if is_gather x then begin
      let source = nth x 0 in
      let read = Option.value (Tbl.find_opt gathered source) ~default:0. in
      if not (kernel_boundary (base source) || weak source) then
        Tbl.replace gathered source
          (read +. (repeated *. float_of_int (max_numel x)))
    end;
    if compiled_on_its_own x then
      List.iter (fun a -> Tbl.replace stages a Whole) (stored_arguments x)
  in
  add tsink (One tsink);
  List.iter visit (List.rev (toposort ~calls:Skip tsink));
  stages

(* [tsink] with the values [count_uses] lists read through stages. A value of no
   device, computed from constants and positions, is staged on the device of the
   node that reads it, once for each such device; one that only a store to a
   disk reads, on [tsink]'s. *)
let insert_stages tsink =
  let stages = count_uses tsink and images = Tbl.create 64 in
  let home_of home u =
    match device u with Some d when not (on_disk u) -> Some d | _ -> home
  in
  let rec image home u =
    let home = home_of home u in
    let seen = Tbl.listed images u in
    match List.assoc_opt home seen with
    | Some x -> x
    | None ->
        let sources = List.map (source home) in
        let x =
          match (op u, arg u, src u) with
          | Op.Call, _, body :: args -> replace u ~src:(body :: sources args)
          | Op.Store, _, dst :: rest ->
              replace u ~src:(destination home dst :: sources rest)
          | Op.Stage, Stage ({ addrspace = Global; device = None; _ } as o), s
            ->
              replace u ~src:(sources s) ~arg:(Stage { o with device = home })
          | _, _, srcs -> replace u ~src:(sources srcs)
        in
        Tbl.replace images u ((home, x) :: seen);
        x
  and source home s =
    let x = image home s in
    match Tbl.find_opt stages s with
    | Some keep ->
        let device = match device s with None -> home | d -> d in
        Ops.stage ~opts:{ device; addrspace = Dtype.Global; keep } x []
    | None -> x
  (* The view [u] a store writes. No stage stands between it and its storage,
     whatever else reads the views it goes through: a write into a stage's
     storage is lost. *)
  and destination home u =
    if is_movement u || List.mem (op u) Op.[ Index; Bitcast; After ] then
      let home = home_of home u in
      let rest = List.map (source home) (List.tl (src u)) in
      replace u ~src:(destination home (nth u 0) :: rest)
    else image home u
  in
  image (device tsink) tsink

(* Simplification *)

(* The read [i] of a stage, now that the stage's value is simplified. A value
   that costs nothing, as an [arange] does once its sum is closed, is computed
   where it is read; a kept stage's only where it is one value throughout. Any
   other removable stage holds one element along each axis its value does not
   vary along, and has no index where the value varies along none. *)
let simplify_read i =
  let st = nth i 0 and idx = List.tl (src i) in
  match src st with
  | value :: _
    when (is_removable st || Nodes.cardinal (ranges value) = 0)
         && Fusion.is_free value ->
      Some (inline st idx)
  | value :: over when is_removable st ->
      let varying = ranges value in
      if not (List.exists (fun r -> Nodes.mem r varying) over) then
        Some (replace st ~src:[ value ])
      else
        let over =
          List.map (fun r -> if Nodes.mem r varying then r else int 0) over
        in
        let idx =
          List.map2 (fun i r -> if op r = Op.Const then r else i) idx over
        in
        Some (index (replace st ~src:(value :: over)) idx)
  | _ -> None

let pm_simplify_graph =
  let scalar_shape = Upat.op Op.Stack ~src:[] in
  let storage = Upat.v ~op:Op.Set.defines ~name:"x" () in
  Pattern_matcher.v (fun () ->
      [
        rule
          (Upat.op Op.Index ~name:"i" ~allow_any_len:true
             ~src:[ Upat.op Op.Stage ])
          (fun m -> simplify_read (m "i"));
        (* Storage of no axes has one element. *)
        rule
          (Upat.op Op.Reshape ~src:[ storage; scalar_shape ])
          (fun m -> Some (m "x"));
        rule (Upat.v ~op:Op.Set.defines ~name:"x" ~src:[ scalar_shape ] ())
          (fun m ->
            let x = m "x" in
            if kernel_boundary x then Some (replace x ~src:[ int 1 ]) else None);
        rule
          (Upat.op Op.Index ~src:[ Upat.var "x" ])
          (fun m ->
            let x = m "x" in
            if not (kernel_boundary x) then Some x
            else if op x = Op.Stage then
              Some (index (replace x ~src:(src x @ [ int 0 ])) [ int 0 ])
            else Some (index x [ int 0 ]));
        rule
          (Upat.op Op.Index ~allow_any_len:true
             ~src:[ Upat.op Op.Stage ~allow_any_len:true ~src:[ invalid_pat ] ])
          (fun m -> Some (m "i"));
        (* A store of a value into itself does nothing but wait. *)
        rule
          (Upat.store (Upat.var "x") [ Upat.var "x" ])
          (fun m ->
            let x = nth (m "x") 0 in
            let deps = if op x = Op.After then List.tl (src x) else [] in
            Some (after (v Op.Noop) deps));
        (* So a state whose stores all do nothing is the state it is over, whose
           own writes it waits for. Named apart, what reads the one would not be
           ordered before what overwrites the other. *)
        rule
          (Upat.op Op.After ~name:"x" ~allow_any_len:true
             ~src:[ Upat.op Op.After ])
          (fun m ->
            let state = nth (m "x") 0 and deps = List.tl (src (m "x")) in
            let waits d = List.memq d (List.tl (src state)) in
            match List.filter (fun d -> not (waits d)) deps with
            | [] -> Some state
            | left when List.compare_lengths left deps = 0 -> None
            | left -> Some (replace (m "x") ~src:(state :: left)));
      ])

let pm_simplified =
  Pattern_matcher.concat
    [
      pm_simplify_graph; Prepare.pm_views; symbolic; Simplify.pm_reduce_simplify;
    ]

(* Storage

   A stage is stored in storage of its own. An output of the graph that stores
   it whole, in its order and type, into storage nothing else reads or writes,
   would be a copy of it, so the output's storage holds the stage. Where the
   output is several disjoint writes, which make one state of it after them all,
   or is read once stored, the stage keeps storage of its own, and its kernel
   writes the output's part beside it. *)

(* Whether only the output [u] writes the storage [b], or a part of it, and
   nothing reads it. [readers] gives the readers of each node. *)
let rec only_output readers u b =
  let is_target r =
    match readers r with [ w ] -> op w = Op.Store && nth w 0 == r | _ -> false
  in
  List.for_all
    (fun r ->
      r == u
      || (op r = Op.Index && is_target r)
      || (op r = Op.Param && only_output readers u r))
    (readers b)

(* The end that writes [value], the stage [st]'s, to each of [targets] over the
   ranges of [st]'s axes: an axis of one element has none. *)
let written st value targets =
  let loops = List.filter (fun r -> op r = Op.Range) (List.tl (src st)) in
  end_ (Ops.group (List.map (fun dst -> store dst value) targets)) loops

(* Where the kernel of a stage that an output copies writes it. *)
type copy =
  | Held of t (* In the output's storage, this one, alone. *)
  | Beside of t (* In storage of its own, and in the output's. *)

(* The stores that share the loops the end [e] closes. *)
let ended_stores e =
  let is_store x = op x = Op.Store in
  if op e <> Op.End then []
  else
    let body = nth e 0 in
    List.filter is_store
      (if is_group body then List.tl (src body) else [ body ])

(* Whether the store [s] writes the storage of the output [u], or a part of
   it. *)
let writes_into u s =
  let rec within b =
    b == nth u 0 || (op b = Op.Param && List.exists within (src b))
  in
  within (nth (nth s 0) 0)

(* The stage, if any, that the store [s] of the output [u] stores whole, and
   that another node reads: dropped, the copy would take with it the store of a
   stage nothing else reads. A stage stored narrow ({!stored_value}) keeps its
   own storage, which its readers read at half the bytes. *)
let copied_stage readers u s =
  let only p x = List.for_all (( == ) p) (readers x) in
  match src s with
  | [ dst; i ]
    when op dst = Op.Index && op i = Op.Index && op (nth i 0) = Op.Stage ->
      let b = nth dst 0 and st = nth i 0 in
      let same_order () =
        List.equal ( == )
          (List.tl (src dst))
          (apply_movement_op (shape b) (Reshape (shape st)) (List.tl (src i)))
      in
      if
        writes_into u s
        && Option.equal String.equal (device st) (device b)
        && max_numel st = max_numel b
        && Dtype.equal (dtype (stored_value st)) (dtype b)
        && (not (only i st && only s i))
        && same_order ()
      then
        let unread = List.for_all (fun p -> op p = Op.Sink) (readers u) in
        Some (st, if unread && not (is_disjoint u) then Held b else Beside b)
      else None
  | _ -> None

(* The stages of [tsink] that [which] holds of and an output copies, each with
   the store that copies it and where its kernel writes it. *)
let copied_stages ~which nodes tsink =
  let readers = readers nodes in
  let copies = Tbl.create 4 in
  let visit u s =
    match copied_stage readers u s with
    | Some (st, c) when which st && not (Tbl.mem copies st) ->
        Tbl.replace copies st (s, c)
    | _ -> ()
  in
  let is_output u =
    op u = Op.After
    && (match op (nth u 0) with
      | Op.Param | Op.Extern | Op.Buffer -> true
      | _ -> false)
    && (List.compare_length_with (src u) 2 = 0 || is_disjoint u)
    && only_output readers u (nth u 0)
  in
  List.iter
    (fun u ->
      if is_output u then
        List.iter (visit u) (List.concat_map ended_stores (List.tl (src u))))
    (src tsink);
  copies

(* [tsink], the sink of [nodes], with the stages of [copied_stages] stored, each
   output that copies one ordered after the end that stores its stage. The other
   stores of the loops a copy was in keep them. *)
let store_copied ~which nodes tsink =
  let copies =
    if List.exists which nodes then copied_stages ~which nodes tsink
    else Tbl.create 1
  in
  (* The end that stores the stage of each copy. A copy comes after its stage,
     so it is known by then. *)
  let ends = Tbl.create 4 in
  let stored st x copy c =
    let over = List.tl (src x) and s = shape st in
    let target b = index b (apply_movement_op (shape b) (Reshape s) over) in
    let buf, targets =
      match c with
      | Held b -> (b, [ target b ])
      | Beside b ->
          let own = alloc ?device:(device st) s (dtype st) in
          (base own, [ index own over; target b ])
    in
    let e = written x (nth x 0) targets in
    Tbl.replace ends copy e;
    reshape (after buf [ e ]) s
  in
  (* What the output [u] comes after for the end [e], [x] once rebuilt: the ends
     of the stages it copies there, and [x] if it stores more. *)
  let after_copies u e x =
    let own = List.filter (writes_into u) (ended_stores e) in
    let copied, kept = List.partition (Tbl.mem ends) own in
    if copied = [] then [ x ]
    else List.map (Tbl.find ends) copied @ if kept = [] then [] else [ x ]
  in
  (* The end [e] without its copies, in [x], unless it holds nothing else: no
     node then comes after it. *)
  let without_copies e x =
    let copied = List.filter (Tbl.mem ends) (ended_stores e) in
    let body = nth e 0 in
    if copied = [] || not (is_group body) then x
    else
      let kept =
        List.filter_map
          (fun (s, s') -> if Tbl.mem ends s then None else Some s')
          (List.combine (List.tl (src body)) (List.tl (src (nth x 0))))
      in
      if kept = [] then x else replace x ~src:(Ops.group kept :: List.tl (src x))
  in
  let place u x =
    match (op u, Tbl.find_opt copies u) with
    | _, Some (copy, c) -> stored u x copy c
    | Op.End, None -> without_copies u x
    | Op.After, None when not (is_group u) ->
        let deps =
          List.map2 (after_copies u) (List.tl (src u)) (List.tl (src x))
        in
        let deps = List.concat deps in
        if List.equal ( == ) deps (List.tl (src x)) then x
        else replace x ~src:(nth x 0 :: deps)
    | _ -> x
  in
  if Tbl.length copies = 0 then tsink else rebuild place tsink

(* A stage under a range it leaves open, as a lane's or a trip's, is a part of
   the kernel that reads it, and lies in a thread's registers: one value a point
   of the ranges it closes. *)
let stage_to_store st =
  match (arg st, src st) with
  | Stage ({ addrspace = Global; _ } as o), _
    when Nodes.cardinal (ranges st) > 0 ->
      Some (replace st ~arg:(Stage { o with addrspace = Reg }))
  | Stage { addrspace = Global; device = None; _ }, _ ->
      invalid_arg "a stage in global memory needs a device"
  | Stage { addrspace = Global; device = Some device; _ }, value :: over ->
      let stored = stored_value st in
      let buf = alloc ~device (shape st) (dtype stored) in
      if is_invalid value then Some buf
      else
        let e = written st stored [ index buf over ] in
        let state = view_as (after (base buf) [ e ]) (shape st) in
        (* Only a value stored narrow is widened: a weak one is read at the type
           that stores it. *)
        Some (if stored == value then state else cast state (dtype st))
  | _ -> None

(* The graph with its kept stages stored, so that they share loops as stores do
   ({!Loops.join_stores}). Their reads keep an index an axis, which simplifies
   once its ranges are replaced ({!Fusion.fuse}). *)
let store_kept tsink =
  let stored u x =
    if op u = Op.Stage && is_kept u then
      Option.value (stage_to_store x) ~default:x
    else x
  in
  let nodes = toposort ~calls:Skip tsink in
  if List.exists is_kept nodes then
    rebuild stored (store_copied ~which:is_kept nodes tsink)
  else tsink

(* [st] storing its value from a stage over the ranges [closed], those the ends
   of [st] close, if the value reads the destination at another index than the
   one [st] writes: stored as it is, it would overwrite elements it has yet to
   read. A stage that no range of [closed] repeats has read its elements before.
   Storage made here, from the slot [first] on, is written once. *)
let fix_store_hazard ~first fresh ~closed st =
  match src st with
  | [ dst; value ] when op dst = Op.Index ->
      let buf = buf_uop dst in
      let made =
        match (op buf, arg buf) with
        | Op.Alloc, Param p -> p.slot >= first
        | _ -> false
      in
      let reads u = op u = Op.Index && buf_uop u == buf in
      let at u = get_idx (nth u 1) in
      let repeated u = List.exists (fun r -> Nodes.mem r (ranges u)) closed in
      let gate u =
        not
          (kernel_boundary u || is_removable u
          || (op u = Op.Stage && not (repeated u)))
      in
      if
        made
        || List.for_all
             (fun u -> at u == at dst)
             (List.filter reads (toposort ~calls:Skip ~gate value))
      then st
      else store dst (stage_apart ?device:(device dst) ~closed fresh value)
  | _ -> st

(* [x], a store or an end, with the hazards of its stores fixed, through the
   groups and the ends it holds. An end comes before those in it, so a store's
   stage closes each range an end closes around the store. The others are a
   loop's, as a lane's trips, each of whose steps reads the whole value before
   it writes any of it. *)
let fix_hazards ~first fresh x =
  let rec fix closed x =
    match op x with
    | Op.Store -> fix_store_hazard ~first fresh ~closed x
    | Op.End ->
        let over = List.tl (src x) in
        replace x ~src:(fix (over @ closed) (nth x 0) :: over)
    | _ when is_group x ->
        replace x ~src:(nth x 0 :: List.map (fix closed) (List.tl (src x)))
    | _ -> x
  in
  match fix [] x with x' when x' == x -> None | x' -> Some x'

let pm_stage_to_store =
  Pattern_matcher.concat
    [
      on [ Op.Stage ] (fun _ st -> stage_to_store st);
      on [ Op.Store; Op.End ] (fun { first; fresh; _ } x ->
          fix_hazards ~first fresh x);
      pm_push_ranges;
    ]

(* Kernels *)

(* The state under the joins [u] reads through, and what they wait for. *)
let unjoin u =
  let rec go deps u =
    if is_join u then go (List.rev_append (List.tl (src u)) deps) (nth u 0)
    else (u, List.rev deps)
  in
  go [] u

(* What a kernel's call passes it, as the kernel's body is rewritten: each state
   of storage it reads or writes, once, and each variable. Through a join, the
   kernel reads the state under it, and the call's argument waits for what the
   join waits for. *)
type arguments = {
  params : t Tbl.t; (* The parameter of each state. *)
  waits : t list Tbl.t; (* What the joins over each state wait for. *)
  mutable passed : t list; (* Last first. *)
}

let no_arguments () =
  { params = Tbl.create 8; waits = Tbl.create 8; passed = [] }

(* [a] as the next argument, of the parameter [param] makes for its slot. *)
let pass args a param =
  let p = param (List.length args.passed) in
  args.passed <- a :: args.passed;
  p

let storage_param state slot =
  let align, phase = storage_phase state in
  Shape.param ~shape:(shape state) ~phase ~align slot (dtype state)

(* The parameter that stands for [x] in the kernel, if [x] is an argument. A
   table of constants stays in the kernel's source, a thread's registers are the
   kernel's own, on no device, and a state that waits for effects of the kernel
   orders its reads of the storage the kernel takes. *)
let add_argument args x =
  if is_scalar_param (without_after x) then Some (pass args x (param_like x))
  else if op x = Op.Binary || runs_inside x then None
  else if is_register x then
    match (op x, arg x) with
    | Op.Alloc, Param ({ device = Some _; _ } as p) ->
        Some (replace x ~arg:(Param { p with device = None }))
    | _ -> None
  else if kernel_boundary x then begin
    let state, deps = unjoin x in
    let waits = Tbl.listed args.waits state in
    Tbl.replace args.waits state (waits @ deps);
    match Tbl.find_opt args.params state with
    | Some _ as p -> p
    | None ->
        let p = pass args state (storage_param state) in
        Tbl.replace args.params state p;
        Some p
  end
  else if op x = Op.After && op (without_after x) <> Op.Noop && not (is_group x)
  then
    invalid_arg
      "a value ordered after effects is stored outside a kernel: order the \
       store instead, listing the effects in the After that lists it"
  else None

let call_arguments args =
  List.rev_map
    (fun a ->
      match Tbl.find_opt args.waits a with
      | None | Some [] -> a
      | Some deps -> after a (dedup_nodes deps))
    args.passed

(* The numbers the loops of a kernel of the nodes [nodes] take. Codegen orders a
   kernel's loops by number: those the graph came with first, then those made
   here in the order they were made. Loops of one argument take one number, and
   Codegen refuses the kernel. *)
let numbers nodes =
  let key r =
    let id = axis_id r in
    (axis_type r, List.hd id < 0, List.map abs id)
  in
  let order r r' = Stdlib.compare (key r) (key r') in
  let numbers = Hashtbl.create 8 in
  List.iteri
    (fun n r -> Hashtbl.replace numbers (axis_type r, axis_id r) n)
    (List.sort_uniq order (List.filter (fun u -> op u = Op.Range) nodes));
  numbers

(* What a kernel's body is rewritten with: its arguments, gathered as they are
   met, the numbers of its loops and the rules, [pm_in_kernel], which a range's
   size is rewritten by in turn. *)
type kernel = {
  args : arguments;
  numbers : (Axis_type.t * int list, int) Hashtbl.t;
  rules : (kernel, t) Pattern_matcher.t;
}

(* [x] as the kernel [k] computes it: over parameters and numbered loops. *)
let in_kernel k x = before_sources ~pass:Once k k.rules x

let renumbered k r =
  let axis_type = axis_type r in
  let number = Hashtbl.find k.numbers (axis_type, axis_id r) in
  replace r
    ~src:[ in_kernel k (nth r 0) ]
    ~arg:(Range { axis_type; axis_id = [ number ] })

let pm_in_kernel =
  on (Op.Set.to_list Op.Set.all) (fun k x ->
      if op x = Op.Range then Some (renumbered k x) else add_argument k.args x)

(* Whether [kernel], the store [x] as a kernel, is laid out along a row it
   reduces: it computes a reduction, among its [nodes], that closes a range of
   [rows], and its layout fits its device's [cores] as the optimiser will see it
   ({!Heuristic.kernel_row}). *)
let is_row ~cores ~rows x nodes kernel =
  let reduces_row u =
    op u = Op.Reduce && List.exists (fun r -> List.memq r rows) (src u)
  in
  List.exists reduces_row nodes
  &&
  match Heuristic.find_cores cores x with
  | Some c ->
      Option.is_some (Heuristic.kernel_row c (after_sources () symbolic kernel))
  | None -> false

(* A kernel that a back edge repeats is whole: no stage can come between its
   trips. *)
let check_buffers nodes args =
  let limit = Setting.value Setting.max_kernel_buffers
  and n = Tbl.length args.params in
  if limit > 0 && n > limit && List.exists (fun u -> op u = Op.Backedge) nodes
  then
    invalid_arg
      (Printf.sprintf
         "a loop a back edge repeats runs in one kernel, and its trips read %d \
          buffers, with its output, past MAX_KERNEL_BUFFERS, %d: pass it fewer \
          buffers, or raise MAX_KERNEL_BUFFERS"
         n limit)

(* [x], a store or the end of one, as a call of a kernel of its own. *)
let split_kernel ~cores ~rows x =
  let body = if op x = Op.End then nth x 0 else x in
  let nodes =
    let gate u = runs_inside u || not (kernel_boundary u) in
    toposort ~calls:Skip ~gate body
  in
  let args = no_arguments () in
  let kernel =
    let rules = pm_in_kernel and numbers = numbers nodes in
    let body = in_kernel { args; numbers; rules } body in
    end_ body (List.sort compare_range_arg (Nodes.to_list (ranges body)))
  in
  check_buffers nodes args;
  let row = is_row ~cores ~rows x nodes kernel in
  call (Ops.sink ~kernel:(kernel_info ~row ()) [ kernel ]) (call_arguments args)

(* Whether the store or end [x] is a kernel of its own: its ranges are all
   closed, and it is no loop around a call, which runs that call. *)
let is_kernel x =
  Nodes.cardinal (ranges x) = 0 && not (op x = Op.End && op (nth x 0) = Op.Call)

(* The kernel graph reads storage without views. Two kinds stay, since a call
   takes them as they are: a view that moves with a loop around the call, and a
   run of storage ({!Shape.run_of_storage}). *)
let pm_split_kernels =
  let keeps_view v = moves_with_loop v || run_of_storage v in
  Pattern_matcher.concat
    [
      on [ Op.Store; Op.End ] (fun (cores, rows) x ->
          if is_kernel x then Some (split_kernel ~cores ~rows x) else None);
      on (Op.Set.to_list Op.Set.movement) (fun _ v ->
          if keeps_view v then None else Some (nth v 0));
    ]

let get_kernel_graph ~cores tsink =
  let fresh = fresh () in
  let ctx = { fresh; first = unique_num (); memo = memo () } in
  let fuse = Fusion.fuse ~cores fresh in
  let tsink =
    insert_stages (Mapped.store tsink)
    |> after_sources ~pass:Once ctx pm_add_ranges
    |> before_sources ctx pm_push_ranges
    |> after_sources () pm_simplified
    |> Loops.store_reductions ~cores fresh
    |> store_kept |> Loops.join_stores |> Loops.share_reductions |> fuse
  in
  (* Without optimisations a row kernel would reduce its row again at each
     output. *)
  let lays_rows =
    Setting.value Setting.rows && not (Setting.value Setting.noopt)
  in
  let inlined, rows =
    if lays_rows then Rows.inline ~cores tsink else (tsink, [])
  in
  let tsink = if rows = [] then tsink else fuse inlined in
  let tsink =
    store_copied ~which:is_removable (toposort ~calls:Skip tsink) tsink
    |> before_sources ctx pm_stage_to_store
    |> before_sources (cores, rows) pm_split_kernels
  in
  if Setting.value Setting.spec <> 0 then
    Spec.type_verify ~calls:Skip Spec.kernel_graph tsink;
  tsink
