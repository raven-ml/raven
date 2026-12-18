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
let ops = Op.Set.of_list
let var = Upat.var
let is_movement u = Op.Set.mem (op u) Op.Set.movement
let is_elementwise u = Op.Set.mem (op u) Op.Set.elementwise

(* The matcher that rewrites the nodes of the operations [o] by [f]. *)
let on o f =
  Pattern_matcher.v (fun () ->
      [
        rule_ctx (Upat.v ~op:(ops o) ~name:"x" ()) (fun ctx m -> f ctx (m "x"));
      ])

let top_down ctx pm u =
  graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx u (Before_sources pm)

(* Ranges *)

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
let moved m idx =
  let idx, restored = hold_reads idx in
  restored (apply_movement_op (shape (nth m 0)) (marg m) idx)

(* Each store and reduction loops over ranges of its own. *)
let add_ranges last x =
  match (op x, src x, arg x) with
  | Op.Store, [ dst; _ ], _ ->
      let value = nth (Shape.store dst (nth x 1)) 1 in
      let r = new_ranges last (shape dst) in
      Some (end_ (store (index dst r) (read value r)) r)
  | Op.Reduce, v :: closed, Reduce { num_axes; _ } ->
      let r = new_ranges last (List.take num_axes (shape v)) in
      Some (replace x ~src:((v :: r) @ closed))
  | Op.Stage, v :: over, _ ->
      let r = new_ranges last (shape v) in
      Some (view_as (replace x ~src:((read v r :: over) @ r)) (shape x))
  | Op.Index, _, _ when not (is_gather x) -> (
      let m = nth x 0 and idx = List.tl (src x) in
      if op m = Op.Pad then
        let idx = moved m idx in
        Some (gated idx (read (nth m 0) idx))
      else match gated idx x with y when y == x -> None | y -> Some y)
  | _ -> None

(* An index of an index: a gather takes a range per axis of its index. *)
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
      let closed = List.tl (src e) in
      match src (nth e 0) with
      | [ dst; value ]
        when op (nth e 0) = Op.Store
             && op dst = Op.Index
             && nth dst 0 == buf
             && is_invalid (base value) ->
          List.for_all (fun r -> Nodes.mem r (ranges dst)) closed
          && resolve ~default:false
               (eq
                  (List.fold_left (fun n r -> mul n (nth r 0)) (int 1) closed)
                  (sint_to_uop (numel buf)))
      | _ -> false)
  | _ -> false

(* The read [i] of a value as one of its sources: a value's element is computed
   from the elements of its sources that it needs. *)
let push_index i =
  let x = nth i 0 and idx = List.tl (src i) in
  match (op x, arg x) with
  | Op.Index, _ -> Some (index_of_index x idx)
  | Op.Stack, _ ->
      let lanes = List.map (fun s -> read s (List.tl idx)) (src x) in
      Some (stack_select (List.hd idx) lanes)
  | Op.Pad, _ ->
      let idx = moved x idx in
      Some (gated idx (read (nth x 0) idx))
  | Op.Reduce, Reduce { op; num_axes } ->
      let closed = List.tl (src x) in
      let value = read (nth x 0) (List.take num_axes closed @ idx) in
      Some
        (v Op.Reduce ~src:(value :: closed) ~arg:(Reduce { op; num_axes = 0 }))
  | Op.After, _ when wholly_invalid x -> Some invalid
  | _ when is_movement x -> Some (read (nth x 0) (moved x idx))
  | _ when is_elementwise x ->
      let source s =
        if op s = Op.Const then s else read s (broadcast_index x s idx)
      in
      Some (replace x ~src:(List.map source (src x)))
  | _ -> None

let pm_push_ranges = on [ Op.Index ] (fun () i -> push_index i)

let is_scalar_param x =
  match op x with
  | Op.Param | Op.Extern -> addrspace x = Some Dtype.Alu
  | _ -> false

(* Arguments of calls compiled on their own *)

let loops s =
  List.exists
    (fun r -> Axis_type.equal (axis_type r) Axis_type.Loop)
    (Nodes.to_list (ranges s))

let rec strip_reshape s =
  if op s = Op.Reshape then strip_reshape (nth s 0) else s

let pp_start ppf (align, phase) =
  if phase = 0 then Format.fprintf ppf "on a %d-byte boundary" align
  else Format.fprintf ppf "%d bytes past a %d-byte boundary" phase align

(* Whether the argument [a] of the call [c] is one [c] takes as it is: storage
   or a state of it, a variable, a run of storage ({!Shape.run_of_storage}), a
   call's result or a load, and a scalar of a precompiled call. A run through
   other movements is one shrink of the storage by then: preparing the graph
   makes it one ({!Prepare.prepare_rangeify}). *)
let passed c a =
  let precompiled = match arg c with Call i -> i.precompile | _ -> false in
  has_buffer_identity ~after_ok:true a
  || is_scalar_param (without_after a)
  || op a = Op.Load
  || op a = Op.Call
  || (precompiled && addrspace a = Some Dtype.Alu && shape a = [])
  || Shape.run_of_storage a

(* A call compiled on its own, a kernel given as code or a precompiled call,
   takes flat storage at each argument: storage or a state of it, a variable, a
   run of storage, a call's result or a load, and a scalar of a precompiled call
   are passed as they are, where they start as their parameter assumes
   ({!Ops.type-param_arg}). Any other argument is stored whole first, so the
   call reads a copy of it; one the call writes, or may write where its body
   does not show its writes, is refused, since the write would land in the copy:
   given [a[::2]], the call would write every other element of [a] into storage
   of its own. A constant, which needs no storage, and another value loops move
   along, which a store before the call cannot hold, are refused. An argument
   that starts elsewhere than its parameter assumes is stored whole, as
   {!Prepare.prepare_rangeify} stores storage the call only reads, where the
   call only reads it outside loops and new storage starts where the parameter
   assumes; it is refused otherwise: given rows 20 bytes apart, a kernel that
   loads four floats at once would load them off their boundary. *)
let stored_arguments c =
  let written, verb =
    match Shape.written_params (nth c 0) with
    | Some w ->
        let mem i = List.mem i w in
        (mem, fun i -> if mem i then "writes" else "reads")
    | None -> ((fun _ -> true), fun _ -> "may write")
  in
  let refuse i a why =
    invalid_arg
      (Format.asprintf "a call %s its argument %d, of shape %a, %s" (verb i) i
         pp_shape (shape a) why)
  in
  let reads_storage u =
    List.exists
      (fun n -> Op.Set.mem (op n) Op.Set.defines)
      (toposort ~calls:Skip u)
  in
  let starts = Shape.param_starts (nth c 0) in
  let stored i a =
    let s = strip_reshape a in
    let param = List.assoc_opt i starts in
    let fits start =
      Option.fold ~none:true
        ~some:(fun param -> Shape.fits_start ~param start)
        param
    in
    let start = Shape.storage_phase s in
    let off_start why =
      refuse i a
        (Format.asprintf
           "which starts %a, where its parameter assumes a start %a: %s"
           pp_start start pp_start (Option.get param) why)
    in
    let passed = passed c s in
    if passed && fits start then None
    else if written i && passed then
      off_start "the call cannot take it as it is, and would write a copy"
    else if written i then
      refuse i a
        "which is neither storage nor a run of its elements: the write would \
         land in a copy"
    else if not (reads_storage s) then
      refuse i a "a constant: store it into storage first"
    else if loops s && passed then
      off_start
        "the call cannot take it as it is, and no store before the call can \
         hold a value a loop moves along"
    else if loops s then
      refuse i a
        "which moves with a loop and is no row of storage it can take: store \
         it into storage first"
    else if not (fits Shape.allocated_start) then
      refuse i a
        (Format.asprintf
           "which would be stored whole %a, where its parameter assumes a \
            start %a"
           pp_start Shape.allocated_start pp_start (Option.get param))
    else if
      passed
      && has_buffer_identity ~after_ok:true s
      && Shape.reads_storage_written c i
    then
      (* Scheduling reads a copy, one made each trip in a loop: stored here, it
         would be made once. *)
      None
    else Some s
  in
  List.filter_map Fun.id (List.mapi stored (List.tl (src c)))

(* Stages

   A value that several uses index, each its own way, or that a broadcast reads
   again, is staged: computed once into storage, unless computing it where it is
   read costs little ({!Fusion}). *)

(* What indexes a node: one node, whose index its consumers' reads share;
   several; or a broadcast, which reads each of its elements that many times. *)
type use = One of t | Several | Repeated of float

let join u u' =
  match (u, u') with
  | One x, One x' when x == x' -> u
  | Repeated n, Repeated n' -> Repeated (Float.max n n')
  | (Repeated _ as u), _ | _, (Repeated _ as u) -> u
  | _ -> Several

let is_compiled_call c =
  op c = Op.Call && List.mem (op (nth c 0)) Op.[ Sink; Program; Linear ]

(* How each value of [tsink] that is staged is kept. *)
let count_uses tsink =
  let uses = Tbl.create 256 and stages = Tbl.create 64 in
  let add s use =
    let use = Option.fold ~none:use ~some:(join use) (Tbl.find_opt uses s) in
    Tbl.replace uses s use
  in
  let stage x keep = if not (Tbl.mem stages x) then Tbl.replace stages x keep in
  let computes x =
    (is_elementwise x || List.mem (op x) Op.[ Reduce; Shrink ]) && not (weak x)
  in
  (* How often the gathers of a value read its elements, in all. *)
  let gathered = Tbl.create 4 in
  add tsink (One tsink);
  let visit x =
    let use = Tbl.find uses x in
    (match (use, Tbl.find_opt gathered x) with
    | Repeated _, Some _ -> stage x Broadcast
    | _, Some n ->
        stage x
          (if n > float_of_int (max_numel x) then Broadcast else Removable)
    | Several, None when computes x -> stage x Removable
    | Repeated _, None when computes x -> stage x Broadcast
    | _ -> ());
    (* A kernel, a movement, a reduction and a gather are each a use of their
       own. *)
    let distinct =
      Tbl.mem stages x || kernel_boundary x
      || op x = Op.Call
      || is_gather x
      ||
      match use with
      | One _ -> is_movement x || op x = Op.Reduce
      | Several | Repeated _ -> false
    in
    let repeated = match use with Repeated n -> n | One _ | Several -> 1. in
    let use = if distinct then One x else use in
    let broadcasts =
      Op.Set.mem (op x) Op.Set.broadcastable || op x = Op.Expand
    in
    let add_source s =
      let n = if broadcasts then max_numel x / max_numel s else 1 in
      add s (if n >= 2 then Repeated (repeated *. float_of_int n) else use)
    in
    List.iter add_source (src x);
    (* A gather reads its source at positions it loads, so any but storage, or a
       view of it, is stored: read where it is broadcast if its gathers read
       more elements than it holds. *)
    if is_gather x then begin
      let source = nth x 0 in
      let read = Option.value (Tbl.find_opt gathered source) ~default:0. in
      if not (kernel_boundary (base source) || weak source) then
        Tbl.replace gathered source
          (read +. (repeated *. float_of_int (max_numel x)))
    end;
    if is_compiled_call x then
      List.iter (fun a -> Tbl.replace stages a Whole) (stored_arguments x)
  in
  List.iter visit (List.rev (toposort ~calls:Skip tsink));
  stages

(* [tsink] with the values [stages] keeps read through stages. A value of no
   device, computed from constants and positions, is staged on the device of the
   node that reads it, once for each such device; one that only a store to a
   disk reads, on [tsink]'s. *)
let insert_stages tsink =
  let stages = count_uses tsink and images = Tbl.create 256 in
  let home_of home u =
    match device u with Some _ when not (on_disk u) -> device u | _ -> home
  in
  let rec image home u =
    let home = home_of home u in
    let seen = Option.value (Tbl.find_opt images u) ~default:[] in
    match List.assoc_opt home seen with
    | Some x -> x
    | None ->
        let sources = List.map (source home) in
        let x =
          match (op u, arg u, src u) with
          | Op.Call, _, body :: args -> replace u ~src:(body :: sources args)
          | Op.Store, _, dst :: rest ->
              replace u ~src:(destination home dst :: sources rest)
          | Op.Stage, a, s ->
              let arg =
                match a with
                | Stage ({ addrspace = Global; device = None; _ } as o) ->
                    Stage { o with device = home }
                | a -> a
              in
              replace u ~src:(List.map (image home) s) ~arg
          | _, _, srcs -> replace u ~src:(sources srcs)
        in
        let seen = Option.value (Tbl.find_opt images u) ~default:[] in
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

(* Whether the value [x] costs nothing to compute where it is read: arithmetic
   on constants and positions, which is on no device, smaller than an
   exponential. A value holds those inlined into it, so a chain of them stops
   growing. *)
let is_free x =
  Option.is_none (device x)
  &&
  let computed = toposort ~calls:Skip x in
  Fusion.weight computed < Fusion.transcendental_work ()
  && not (List.exists (fun u -> op u = Op.Reduce) computed)

(* A read of a stage, computed in place where the value simplified costs
   nothing, as an [arange] does once its sum is closed. Else the stage holds one
   element along each axis its value does not vary along. *)
let simplify_read i =
  let st = nth i 0 and idx = List.tl (src i) in
  match src st with
  | value :: _ when is_removable st && is_free value -> Some (inline st idx)
  | value :: over when is_removable st ->
      let varying = ranges value in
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
          (Upat.op Op.Index ~src:[ var "x" ])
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
          (Upat.store (var "x") [ var "x" ])
          (fun m ->
            let x = nth (m "x") 0 in
            let deps = if op x = Op.After then List.tl (src x) else [] in
            Some (after (v Op.Noop) deps));
        (* So a state whose stores all do nothing is the state it is over, whose
           own writes it waits for: named apart, what reads the one would not be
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

(* Outputs that hold a stage

   A stage that an output of the graph stores whole, in the stage's order and
   type, into storage nothing else reads or writes is stored there: stored
   apart, the output would be a copy of it. *)

(* The stage, if any, whose value the item [u] of a graph's sink stores whole
   and can hold, and that another item reads: dropped, the copy would take with
   it the store of a stage no other item reads. [readers] are the readers of
   each node of the graph. A stage stored narrow ({!stored_value}) keeps its own
   storage, which its readers read at half the bytes. *)
let held_stage readers u =
  let only p x = List.for_all (( == ) p) (readers x) in
  match src u with
  | [ b; e ] when op u = Op.After && op e = Op.End -> (
      let write = nth e 0 in
      match src write with
      | [ dst; i ]
        when op write = Op.Store
             && op dst = Op.Index
             && nth dst 0 == b
             && op i = Op.Index
             && op (nth i 0) = Op.Stage ->
          let st = nth i 0 in
          let same_order () =
            List.equal ( == )
              (List.tl (src dst))
              (apply_movement_op (shape b)
                 (Reshape (shape st))
                 (List.tl (src i)))
          in
          if
            List.mem (op b) Op.[ Param; Extern; Buffer ]
            && Option.equal String.equal (device st) (device b)
            && max_numel st = max_numel b
            && Dtype.equal (dtype (stored_value st)) (dtype b)
            && List.for_all (fun p -> p == dst || p == u) (readers b)
            && only write dst
            && List.for_all (fun p -> op p = Op.Sink) (readers u)
            && (not (only i st && only write i))
            && same_order ()
          then Some st
          else None
      | _ -> None)
  | _ -> None

let hold_stages tsink =
  let parents = Tbl.create 256 in
  let readers u = Option.value (Tbl.find_opt parents u) ~default:[] in
  List.iter
    (fun u ->
      List.iter (fun s -> Tbl.replace parents s (u :: readers s)) (src u))
    (toposort ~calls:Skip tsink);
  let held = Tbl.create 4 and holders = Tbl.create 4 in
  List.iter
    (fun u ->
      match held_stage readers u with
      | Some st when not (Tbl.mem held st) ->
          Tbl.replace held st (nth u 0);
          Tbl.replace holders u st
      | _ -> ())
    (src tsink);
  if Tbl.length held = 0 then tsink
  else
    let states = Tbl.create 4 in
    let hold u x =
      match (Tbl.find_opt held u, Tbl.find_opt holders u) with
      | Some b, _ ->
          let over = List.tl (src x) in
          let at = apply_movement_op (shape b) (Reshape (shape u)) over in
          let state = after b [ end_ (store (index b at) (nth x 0)) over ] in
          Tbl.replace states u state;
          reshape state (shape u)
      | None, Some st -> Tbl.find states st
      | None, None -> x
    in
    rebuild hold tsink

(* Storage *)

let stage_to_store st =
  match (arg st, src st) with
  | Stage { addrspace = Global; device = None; _ }, _ ->
      invalid_arg "a stage in global memory needs a device"
  | Stage { addrspace = Global; device = Some device; _ }, value :: over ->
      let stored = stored_value st in
      let buf = alloc ~device (shape st) (dtype stored) in
      if is_invalid value then Some buf
      else
        let written = end_ (store (index buf over) stored) over in
        let state = view_as (after (base buf) [ written ]) (shape st) in
        Some (cast state (dtype st))
  | _ -> None

(* A store whose value reads its destination at another index than the one it
   writes would overwrite elements the value has yet to read: the value is
   staged. Storage made here, from the slot [first] on, is written once. *)
let fix_store_hazard ~first last st =
  match src st with
  | [ dst; value ] when op dst = Op.Index ->
      let buf = buf_uop dst in
      let made =
        match (op buf, arg buf) with
        | Op.Alloc, Param p -> p.slot >= first
        | _ -> false
      in
      let gate u =
        not (kernel_boundary u || (op u = Op.Stage && is_removable u))
      in
      let reads u = op u = Op.Index && buf_uop u == buf in
      let at u = get_idx (nth u 1) in
      if
        made
        || List.for_all
             (fun u -> at u == at dst)
             (List.filter reads (toposort ~calls:Skip ~gate value))
      then None
      else Some (store dst (stage_apart ?device:(device dst) last value))
  | _ -> None

let pm_stage_to_store ~first last =
  Pattern_matcher.concat
    [
      on [ Op.Stage ] (fun () st -> stage_to_store st);
      on [ Op.Store ] (fun () st -> fix_store_hazard ~first last st);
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

(* What a kernel's call passes it: each state of storage it reads or writes,
   once, and each variable. A join is no state: the kernel reads the state under
   it, and the call's argument waits for what the join waits for. *)
type arguments = {
  numbers : (Axis_type.t * int list, int) Hashtbl.t;
      (* The numbers its loops take. *)
  params : t Tbl.t; (* The parameter of each state. *)
  waits : t list Tbl.t; (* What the joins over each state wait for. *)
  mutable passed : t list; (* Last first. *)
}

(* [a] as the next argument, of the parameter [param] makes for its slot. *)
let pass args a param =
  let p = param (List.length args.passed) in
  args.passed <- a :: args.passed;
  p

let storage_param state slot =
  let align, phase = storage_phase state in
  Shape.param ~shape:(shape state) ~phase ~align slot (dtype state)

(* A table of constants stays in the kernel's source. *)
let add_argument args x =
  if is_scalar_param (without_after x) then Some (pass args x (param_like x))
  else if op x = Op.Binary then None
  else if kernel_boundary x then begin
    let state, deps = unjoin x in
    let waits = Option.value (Tbl.find_opt args.waits state) ~default:[] in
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

let rec in_kernel args x =
  let visit args m =
    let x = m "x" in
    if op x = Op.Range then Some (renumbered args x) else add_argument args x
  in
  graph_rewrite ~calls:Skip ~pass:Once ~ctx:args x
    (Before_sources
       (Pattern_matcher.v (fun () ->
            [ rule_ctx (Upat.v ~op:Op.Set.all ~name:"x" ()) visit ])))

and renumbered args r =
  let axis_type = axis_type r in
  let number = Hashtbl.find args.numbers (axis_type, axis_id r) in
  replace r
    ~src:[ in_kernel args (nth r 0) ]
    ~arg:(Range { axis_type; axis_id = [ number ] })

(* The numbers the loops of the kernel storing [x] take. Codegen orders a
   kernel's loops by number: those the graph came with first, then those made
   here in the order they were made. *)
let numbers x =
  let gate u = not (kernel_boundary u) in
  let key r =
    let id = axis_id r in
    (axis_type r, List.hd id < 0, List.map abs id)
  in
  let order r r' =
    let t, made, id = key r and t', made', id' = key r' in
    match Axis_type.compare t t' with
    | 0 -> (
        match Bool.compare made made' with
        | 0 -> List.compare Int.compare id id'
        | c -> c)
    | c -> c
  in
  let ranges =
    List.filter (fun u -> op u = Op.Range) (toposort ~calls:Skip ~gate x)
  in
  let numbers = Hashtbl.create 8 in
  List.iteri
    (fun n r -> Hashtbl.replace numbers (axis_type r, axis_id r) n)
    (List.sort_uniq order ranges);
  numbers

(* [x], a store or the end of one, as a call of a kernel of its own: a row
   kernel ({!Ops.kernel_info}) where it computes a reduction that closes a range
   of [rows] and, as the optimiser will see it, its layout fits on its device's
   [cores] ({!Heuristic.kernel_row}). *)
let split_kernel ~cores ~rows x =
  let body = if op x = Op.End then nth x 0 else x in
  let args =
    {
      numbers = numbers body;
      params = Tbl.create 8;
      waits = Tbl.create 8;
      passed = [];
    }
  in
  let kernel =
    let body = in_kernel args body in
    end_ body (List.sort compare_range_arg (Nodes.to_list (ranges body)))
  in
  let reduces_row u =
    op u = Op.Reduce && List.exists (fun r -> List.memq r rows) (src u)
  in
  let own () =
    toposort ~calls:Skip ~gate:(fun u -> not (kernel_boundary u)) body
  in
  let row =
    rows <> []
    && List.exists reduces_row (own ())
    &&
    match Option.bind (device x) (fun d -> List.assoc_opt d cores) with
    | Some c ->
        let simplified =
          graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() kernel
            (After_sources Shape.symbolic)
        in
        Option.is_some (Heuristic.kernel_row c simplified)
    | None -> false
  in
  call (Ops.sink ~kernel:(kernel_info ~row ()) [ kernel ]) (call_arguments args)

let loop_range r = Axis_type.equal (axis_type r) Axis_type.Loop

(* Whether the store or end [x] is a kernel of its own: its ranges are all
   closed, and it is no loop around a call, which runs that call. *)
let is_kernel x =
  Nodes.cardinal (ranges x) = 0 && not (op x = Op.End && op (nth x 0) = Op.Call)

(* The kernel graph is what runs: it has no views, and a value's storage is the
   storage. A view that moves with a range is what a call in that range reads on
   each trip, and stays, as does a run of storage ({!Shape.run_of_storage}),
   which a call takes where it starts. *)
let pm_split_kernels ~cores ~rows =
  let keeps_view v =
    List.exists loop_range (Nodes.to_list (ranges v)) || run_of_storage v
  in
  Pattern_matcher.concat
    [
      on [ Op.Store; Op.End ] (fun () x ->
          if is_kernel x then Some (split_kernel ~cores ~rows x) else None);
      on (Op.Set.to_list Op.Set.movement) (fun () v ->
          if keeps_view v then None else Some (nth v 0));
    ]

let get_kernel_graph ~cores tsink =
  let last = fresh () in
  let after_sources ?(pass = Fixed_point) ctx pm u =
    graph_rewrite ~calls:Skip ~pass ~ctx u (After_sources pm)
  in
  let threads =
    List.filter_map
      (fun (d, (c : Heuristic.cores)) -> if c.at_once then Some d else None)
      cores
  in
  let fuse u = Fusion.store_scalars (Fusion.fuse ~threads last u) in
  let tsink =
    insert_stages (Mapped.store tsink)
    |> after_sources ~pass:Once last
         (on Op.[ Store; Reduce; Stage; Index ] add_ranges)
    |> top_down () pm_push_ranges
    |> after_sources ()
         (Pattern_matcher.concat
            [
              pm_simplify_graph;
              Prepare.pm_views;
              Shape.symbolic;
              Simplify.pm_reduce_simplify;
            ])
    |> Loops.store_reductions ~cores last
    |> Loops.join_stores |> Loops.share_reductions |> fuse
  in
  (* Without optimisations a row kernel would reduce its row again at each
     output. *)
  let tsink, rows =
    if Setting.value Setting.noopt || not (Setting.value Setting.rows) then
      (tsink, [])
    else
      match Rows.inline ~cores tsink with
      | _, [] -> (tsink, [])
      | tsink, rows -> (fuse tsink, rows)
  in
  let tsink = hold_stages tsink in
  let first = unique_num () in
  let tsink = top_down () (pm_stage_to_store ~first last) tsink in
  let tsink = top_down () (pm_split_kernels ~cores ~rows) tsink in
  if Setting.value Setting.spec <> 0 then
    Spec.type_verify ~calls:Skip Spec.kernel_graph tsink;
  tsink
