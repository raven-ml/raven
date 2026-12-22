(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops

(* Registers *)

let slot u = (param_arg_of u).slot
let in_registers u = is Op.Buffer u && addrspace u = Some Dtype.Reg
let is_physical u = in_registers u && slot u >= 0

(* The least power of two that is not below [n]. A run of [n] units starts at a
   multiple of it, so that two runs meet only where one holds the other. *)
let block n =
  let rec from b = if b >= n then b else from (2 * b) in
  from 1

let check_start ~units first =
  if first mod block units <> 0 then
    invalid_argf "a run of %d units starts at the unit %d" units first

let reg ?(units = 1) slot =
  check_start ~units slot;
  Shape.placeholder ~slot ~addrspace:Reg [ units ] Dtype.Uint64

let units r = Shape.max_numel r

(* The name a virtual register goes by, whatever registers it may take. *)
let virtual_ slot dtype = Shape.param ~addrspace:Reg slot dtype
let one_of choices = v Op.Stack ~src:choices
let vreg slot dtype choices = after (one_of choices) [ virtual_ slot dtype ]

(* A virtual register where an instruction defines it: its choices after its
   name. *)
let is_vreg r = is Op.After r && is Op.Param (nth r 1)

(* Parts *)

let i32 n = cconst Int32 (`Int (Bigint.of_int n))

let integer u =
  match value u with `Int z -> Bigint.to_int z | _ -> invalid_arg "integer"

let part_of r =
  match (op r, src r) with
  | Op.Shrink, [ u; first; n ] when is_literal first && is_literal n ->
      Some (u, integer first, integer n)
  | _ -> None

(* The registers an instruction defines are in its native code: the first, of
   the type it returns, or that after the others. One given none has its type
   there. *)
let regs u =
  match op u with
  | Op.Buffer when is_physical u -> [ u ]
  | Op.Call when is Op.Native (body u) ->
      let r = nth (body u) 0 in
      let defined = if is Op.After r && not (is_vreg r) then src r else [ r ] in
      let is_register r =
        is_vreg r || in_registers r || is Op.Stack r
        || Option.is_some (part_of r)
      in
      List.map (fun r -> if is Op.Cast r then nth r 0 else r) defined
      |> List.filter is_register
  | _ -> []

(* Whether [u] is an instruction that returns a value. *)
let returns u = is Op.Call u && dtype u <> Void && is Op.Native (body u)

(* A register after the first goes by its place among them, as a part goes by
   its units. *)
let result u k = if k = 0 then u else v Op.Shrink ~src:[ u; i32 k ]

let result_of r =
  match (op r, src r) with
  | Op.Shrink, [ u; k ] -> List.nth_opt (regs u) (integer k)
  | _ -> None

(* The units of the register that [r] states or whose value it is, [unstated r]
   where only the instruction set's choices tell. *)
let rec width ~unstated r =
  match op r with
  | Op.Stack -> units (List.hd (src r))
  | Op.After | Op.Cast | Op.Bitcast -> width ~unstated (nth r 0)
  | Op.Shrink -> (
      match (part_of r, result_of r) with
      | Some (_, _, k), _ -> k
      | None, Some r -> width ~unstated r
      | None, None -> unstated r)
  | Op.Call when regs r <> [] -> width ~unstated (List.hd (regs r))
  | _ -> if is_physical r then units r else unstated r

let part ?(units = 1) u first =
  if first + units > width ~unstated:(fun _ -> max_int) u then
    invalid_argf "a part of %d units from %d is past its register" units first;
  let whole, at =
    match part_of u with Some (u, at, _) -> (u, at) | None -> (u, 0)
  in
  let first = at + first in
  if is_physical whole then reg ~units (slot whole + first)
  else begin
    check_start ~units first;
    v Op.Shrink ~src:[ whole; i32 first; i32 units ]
  end

let rec vdef u =
  match op u with
  | _ when is_vreg u -> Some (nth u 1)
  | Op.After | Op.Cast | Op.Bitcast -> vdef (nth u 0)
  | Op.Buffer when is_physical u -> Some u
  | Op.Buffer when in_registers u -> Some (virtual_ (slot u) (dtype u))
  | Op.Shrink -> (
      match part_of u with
      | Some (whole, first, units) ->
          Option.map (fun r -> part ~units r first) (vdef whole)
      | None -> Option.bind (result_of u) vdef)
  | Op.Call -> (
      match regs u with
      | r :: _ -> Some (Option.value (vdef r) ~default:u)
      | [] -> if returns u then Some u else None)
  | _ -> None

let rdef u =
  match vdef u with
  | Some r when is_physical r -> r
  | _ -> invalid_argf "a %s defines no physical register" (Op.name (op u))

(* Instructions *)

let code u =
  match op u with
  | Op.Call -> (
      match arg (body u) with
      | Native { code = Symbol code; _ } -> Some code
      | _ -> None)
  | _ -> None

let copy_code = "copy"
let label_code = "label"
let copy ?reg u = ins ~regs:(Option.to_list reg) u copy_code []

let join dtype ~reg us =
  ins ~dtype ~regs:[ reg ] (List.hd us) copy_code (List.tl us)

let label u = ins ~dtype:Void u label_code []
let is_copy u = code u = Some copy_code
let is_label u = code u = Some label_code

(* Lists *)

type linear_ctx = { vregs : unit -> int; mutable stack_size : int }

let below us =
  let lowest = ref (List.fold_left (fun lo u -> Int.min lo (slot u)) 0 us) in
  fun () ->
    decr lowest;
    !lowest

(* The register that the name [r] is a part of, or [r]. *)
let whole r = match part_of r with Some (r, _, _) -> r | None -> r

let linear_ctx lines =
  let names u =
    List.filter_map vdef (u :: regs u)
    |> List.map whole
    |> List.filter (fun r -> not (is Op.Call r))
  in
  { vregs = below (List.concat_map names lines); stack_size = 0 }

(* The compare whose flags the instruction with these operands reads. *)
let compare_of operands =
  match List.rev operands with
  | c :: _ when is Op.Call c && dtype c = Void && not (is_label c) -> Some c
  | _ -> None

(* The instruction [u], each register it defines given a name that its readers
   cannot call by [u] alone: one of several units, and one after the first. *)
let named ~choices ctx u =
  let is_run cs = units (List.hd cs) > 1 in
  let stated =
    match regs u with
    | [] when returns u ->
        let cs = choices u in
        if is_run cs then [ one_of cs ] else []
    | rs -> rs
  in
  let needs_name k r = is Op.Stack r && (k > 0 || is_run (src r)) in
  let name k r =
    if needs_name k r then vreg (ctx.vregs ()) (dtype u) (src r) else r
  in
  if not (List.exists Fun.id (List.mapi needs_name stated)) then u
  else
    let operands = src_without_body u in
    ins ~dtype:(dtype u) ~regs:(List.mapi name stated) (List.hd operands)
      (Option.get (code u))
      (List.tl operands)

(* The copy [u] into [r] of several units, or of several operands, as a copy of
   each unit into its place, which the readers of [u] take [r] after. *)
let copied ~width u r =
  let operands = src_without_body u in
  let widths = List.map width operands in
  let total = List.fold_left ( + ) 0 widths and n = width r in
  if total <> n then
    invalid_argf "a copy of %d units into a register of %d" total n;
  let name = whole (Option.get (vdef r)) in
  let is_in_r x =
    match Option.map whole (vdef x) with
    | Some s when is_physical name && is_physical s ->
        slot s + units s > slot name && slot s < slot name + units name
    | s -> s = Some name
  in
  if List.exists is_in_r operands then
    invalid_arg "a copy reads a unit of the register it writes";
  let each x n = if n = 1 then [ x ] else List.init n (part x) in
  let copies =
    List.concat (List.map2 each operands widths)
    |> List.mapi (fun k x -> copy ~reg:(part r k) x)
  in
  (after (cast r (dtype u)) copies, copies)

let listed ~choices ctx u =
  let u = named ~choices ctx u in
  let width = width ~unstated:(fun r -> units (List.hd (choices r))) in
  let is_several x = width x > 1 in
  let operands = src_without_body u in
  match regs u with
  | r :: _
    when is_copy u
         && (List.compare_length_with operands 1 > 0
            || List.exists is_several (r :: operands)) ->
      copied ~width u r
  | _ -> (u, Option.to_list (compare_of operands) @ [ u ])

(* Register buffers *)

let storage slots addrspace n dt =
  Shape.placeholder ~slot:(slots ()) ~addrspace [ n ] dt

(* The first [n] elements of [buf]. *)
let first buf n =
  if n = 1 then index buf [ i32 0 ] else v Op.Shrink ~src:[ buf; i32 0; i32 n ]

(* The register buffer an address reaches. *)
let rec register_of at =
  match op at with
  | Op.Index | Op.Shrink | Op.Bitcast -> register_of (nth at 0)
  | Op.After ->
      let ordered buf = after buf (List.tl (src at)) in
      Option.map ordered (register_of (nth at 0))
  | _ -> if in_registers at then Some at else None

(* An address as storage, below the effects it is ordered after, and where in it
   the address starts, if that is a constant. *)
let based at =
  match op at with
  | Op.Index | Op.Shrink ->
      let i = nth at 1 in
      (nth at 0, if is_literal i then Some (value i) else None)
  | _ -> (at, Some (`Int Bigint.zero))

let window buf at =
  match based at with
  | base, Some (`Int start) when without_after base == buf ->
      Some (Bigint.to_int start, Shape.max_numel at)
  | _ -> None

let rec disjoint = function
  | (s0, n) :: ((s1, _) :: _ as rest) -> s0 + n <= s1 && disjoint rest
  | _ -> true

(* The windows of [buf] that [ats] reach, in order, if each states one and they
   are disjoint. *)
let windows buf ats =
  let stated = List.filter_map (window buf) ats in
  let ws = List.sort_uniq Stdlib.compare stated in
  if List.compare_lengths stated ats = 0 && disjoint ws then ws else []

(* The register [r] holding zeros from the kernel's start: a store whose gate
   fails reads the register, which must be written before. Where another store
   comes first, nothing reads them. *)
let zeroed r =
  let n = Shape.max_numel r in
  let zero = cconst (dtype r) (`Int Bigint.zero) in
  let zeros =
    if n = 1 then zero else v Op.Stack ~src:(List.init n (fun _ -> zero))
  in
  after r [ store (first r n) zeros ]

(* What takes the place of the register buffer [buf] and of the addresses [ats]
   that reach it: a register for each of their windows, or storage on the stack
   where they have none, as where a [called] function takes an address. *)
let place slots ~gated ~called buf ats =
  match if called then [] else windows buf ats with
  | [] -> [ (buf, storage slots Private (Shape.max_numel buf) (dtype buf)) ]
  | ws ->
      let register (_, n) =
        let r = storage slots Dtype.Reg n (dtype buf) in
        if gated then zeroed r else r
      in
      let registers = List.map (fun w -> (w, register w)) ws in
      let rec onto r u =
        if u == buf then r else with_first u (onto r (nth u 0))
      in
      let place_at at =
        let w = Option.get (window buf at) in
        let r = List.assoc w registers in
        (at, first (onto r (fst (based at))) (snd w))
      in
      (buf, snd (List.hd registers)) :: List.map place_at ats

let place_register_buffers slots sink =
  let nodes = toposort ~calls:Skip sink in
  let reaching = Tbl.create 8 in
  let gated = Tbl.create 8 and called = Tbl.create 8 in
  let buffer at = Option.map without_after (register_of at) in
  let access u =
    let at = nth u 0 in
    let reach buf =
      Tbl.push reaching buf at;
      if is Op.Store u && List.compare_length_with (src u) 2 > 0 then
        Tbl.replace gated buf ()
    in
    Option.iter reach (buffer at)
  in
  let visit u =
    match op u with
    | Op.Load | Op.Store -> access u
    | Op.Call ->
        List.filter_map buffer (src_without_body u)
        |> List.iter (fun buf -> Tbl.replace called buf ())
    | _ -> ()
  in
  List.iter visit nodes;
  let place buf =
    let gated = Tbl.mem gated buf and called = Tbl.mem called buf in
    place slots ~gated ~called buf (dedup_nodes (Tbl.listed reaching buf))
  in
  List.filter in_registers nodes
  |> List.concat_map place
  |> substitute ~calls:Skip ~pass:Fixed_point sink

(* Gated accesses

   A register has no address to select, so the value loaded or stored is
   selected; memory is accessed at its address where the gate holds, and at a
   slot of the stack elsewhere. *)

(* What the register at [at] holds on each trip of the loops that the access [x]
   runs in. The gate or the value of [x] may be all that places it there, and a
   read of [at] alone would run once, before the first trip. *)
let held x at = load (after at (Nodes.to_list (ranges x))) []

(* A vector may read one scalar in all its lanes where its gate fails. The slot
   holds that many. *)
let gated_load slot x =
  let at = nth x 0 and alt = nth x 1 and gate = nth x 2 in
  if Option.is_some (register_of at) then where gate (held x at) alt
  else
    let n = Shape.max_numel x in
    let alt =
      if Shape.max_numel alt = n then alt
      else Shape.stack (List.init n (fun _ -> alt))
    in
    let slot = slot alt in
    load (after (where gate at slot) [ store slot alt ]) []

let gated_store slot x =
  let at = nth x 0 and value = nth x 1 and gate = nth x 2 in
  if Option.is_some (register_of at) then
    store at (where gate value (held x at))
  else store (where gate at (slot value)) value

(* A slot that holds a constant, and one that nothing reads, serve every access
   that needs the like. *)
let select_accesses ~guards slots sink =
  let constants = Tbl.create 8 and unread = Hashtbl.create 8 in
  let storage x =
    let n = Shape.max_numel x in
    first (storage slots Private n (dtype x)) n
  in
  let is_constant x =
    is_literal x || (is Op.Stack x && List.for_all is_literal (src x))
  in
  let kept find add x =
    match find x with
    | Some slot -> slot
    | None ->
        let slot = storage x in
        add x slot;
        slot
  in
  let of_constant =
    kept (Tbl.find_opt constants) (fun x slot -> Tbl.replace constants x slot)
  in
  let key x = (dtype x, Shape.max_numel x) in
  let to_drop =
    kept
      (fun x -> Hashtbl.find_opt unread (key x))
      (fun x slot -> Hashtbl.replace unread (key x) slot)
  in
  let of_alternative x = if is_constant x then of_constant x else storage x in
  let select u =
    match (op u, src u) with
    | (Op.Load | Op.Store), [ at; _; _ ]
      when guards && Option.is_none (register_of at) ->
        None
    | Op.Load, [ _; _; _ ] -> Some (u, gated_load of_alternative u)
    | Op.Store, [ _; _; _ ] -> Some (u, gated_store to_drop u)
    | _ -> None
  in
  List.filter_map select (toposort ~calls:Skip sink)
  |> substitute ~calls:Skip ~pass:Fixed_point sink

(* Places

   A place is a node that a label is of. A branch and a meeting have one each,
   by a number: two ranges may share an argument. *)

let place n = v Op.Noop ~arg:(Const (`Int (Bigint.of_int n)))

(* Each range that [parts] holds of reads the place where the threads that left
   it wait for the others. *)
let place_meetings ~parts slots sink =
  let mark r =
    if is Op.Range r && parts r then
      Some (r, replace r ~src:(src r @ [ place (slots ()) ]))
    else None
  in
  match List.filter_map mark (toposort ~calls:Skip sink) with
  | [] -> sink
  | marked -> substitute ~calls:Skip ~pass:Fixed_point sink marked

(* Instruction sets *)

type lines = (linear_ctx, Ops.t * Ops.t list) Pattern_matcher.t
type writes = Over_any | Over_first | Over_first_alone | Apart

let is_over_first = function
  | Over_first | Over_first_alone -> true
  | Over_any | Apart -> false

type file = { registers : Ops.t list; overflow : overflow }
and overflow = Frame | Into of file | Refused

type t = {
  isel_matcher : Ops.t -> (unit, Ops.t) Pattern_matcher.t;
  reads_lanes : bool;
  pre_regalloc_matcher : lines;
  files : int -> file list;
  guards : bool;
  parts : Ops.t -> Ops.t -> bool;
  choices : Ops.t -> Ops.t list;
  writes : Ops.t -> writes;
  assign_spill_slot : linear_ctx -> Ops.t -> int;
  spill : int -> Ops.t -> Ops.t;
  fill : int -> Ops.t -> Ops.t;
  from_memory : Ops.t -> int -> Ops.t -> Ops.t option;
  insert_linearized : linear_ctx -> Ops.t list -> Ops.t list;
  post_regalloc_matcher : lines;
  asm : Ops.t -> Ops.t -> string;
}

let ready isa slots sink =
  let sink =
    place_register_buffers slots sink
    |> select_accesses ~guards:isa.guards slots
  in
  place_meetings ~parts:(isa.parts sink) slots sink

(* A register an instruction defines. *)
type defined = { name : Ops.t; choices : Ops.t list }

let defined (isa : t) u =
  let rec choices r =
    match part_of r with
    | Some (r, _, _) -> choices r
    | None when is_vreg r -> src (nth r 0)
    | None -> if is Op.Stack r then src r else [ r ]
  in
  let state r =
    { name = Option.value (vdef r) ~default:u; choices = choices r }
  in
  match regs u with
  | [] when returns u -> [ { name = u; choices = isa.choices u } ]
  | rs -> List.map state rs

(* Branches *)

let branch_condition r =
  match (op r, src r) with
  | Op.Range, n :: _ -> (
      let n = without_after n in
      let is_int k u = is_literal u && value u = `Int (Bigint.of_int k) in
      match (op n, src n) with
      | Op.Where, [ c; a; b ] when is_int 1 a && is_int 0 b -> Some c
      | _ -> None)
  | _ -> None

let is_branch r =
  is Op.Range r
  &&
  let past = without_after (nth r 0) in
  is Op.Call past && dtype past = Dtype.Void

(* The ranges of [sink] whose count is read: an order or a loop's end reads
   none. *)
let counted sink =
  let counted = Tbl.create 8 in
  let read r = if is Op.Range r then Tbl.replace counted r () in
  let visit u =
    match (op u, src u) with
    | Op.After, x :: _ -> read x
    | Op.End, _ -> ()
    | _ -> List.iter read (src u)
  in
  List.iter visit (toposort ~calls:Skip sink);
  Tbl.mem counted

(* [x] after all that [n] is after. *)
let rec ordered_as n x =
  if is Op.After n then with_first n (ordered_as (nth n 0) x) else x

(* The branch [r] with its jump as its bound, to the label of [place], which
   ends the branch. *)
let select_branch jump sink ~place r c =
  let n = nth r 0 in
  with_first r (ordered_as n (jump sink c place))

(* The compare and the jump come before the branch, so that what is filled for
   them is there wherever the jump goes. The branch's {!Op.If} names the jump's
   place. *)
let start_branch r =
  let jump = without_after (nth r 0) in
  let operands = src_without_body jump in
  let branch = v Op.If ~src:(List.hd operands :: List.tl (src r)) in
  (branch, Option.to_list (compare_of operands) @ [ jump; branch ])

let end_branch branch =
  let e = v Op.Endif ~src:[ branch ] in
  (e, [ e ])

let with_branches ~jump isa =
  let open Pattern_matcher in
  let ( ++ ) = append in
  let on o f =
    rule (Upat.op o ~name:"u" ~allow_any_len:true) (fun m -> f (m "u"))
  in
  let selected sink =
    let counted = lazy (counted sink) and places = ref 0 in
    (* A meeting's place is below 0. *)
    let select r =
      match branch_condition r with
      | Some c when not (Lazy.force counted r) ->
          incr places;
          Some (select_branch jump sink ~place:(place !places) r c)
      | _ -> None
    in
    v (fun () -> [ on Op.Range select ])
  in
  let started r = if is_branch r then Some (start_branch r) else None in
  let ended e =
    if is Op.If (nth e 1) then Some (end_branch (nth e 1)) else None
  in
  let left e = Some (e, [ label (nth (nth e 0) 0) ]) in
  {
    isa with
    isel_matcher = (fun sink -> selected sink ++ isa.isel_matcher sink);
    pre_regalloc_matcher =
      fold (fun () -> [ on Op.Range started; on Op.End ended ])
      ++ isa.pre_regalloc_matcher;
    post_regalloc_matcher =
      fold (fun () -> [ on Op.Endif left ]) ++ isa.post_regalloc_matcher;
  }

(* Counted loops

   A counted loop becomes a branch of [0 < n], unless it is sure to run. In the
   branch the count starts from zero, and a loop of no type ends each trip by
   writing the next count, and runs again while that is below [n]. *)

type loop = { branch : Ops.t option; count : Ops.t; start : Ops.t }

let is_sure r =
  let n = without_after (nth r 0) in
  is_literal n && Dtype.Value.(of_int 0 < vmin n)

let lower_loop slots r =
  let n = nth r 0 in
  let zero = cconst (dtype r) (`Int Bigint.zero) in
  let trips = where (lt zero (without_after n)) (i32 1) (i32 0) in
  let branch =
    if is_sure r then None else Some (with_first r (ordered_as n trips))
  in
  let count = storage slots Dtype.Reg 1 (dtype r) in
  let empty =
    match branch with Some b -> after count [ b ] | None -> ordered_as n count
  in
  let started = after (v Op.Noop) [ store (first empty 1) zero ] in
  (* Threads that part in the loop meet once, after its branch if it has one. *)
  let start =
    if Option.is_some branch then replace r ~src:[ started ]
    else with_first r started
  in
  { branch; count; start }

let counted_loops slots sink =
  let counted = lazy (counted sink) and loops = Tbl.create 8 in
  (* A branch counts nothing, nor does a loop of no type, as a loop lowered and
     a branch selected are. *)
  let counts r =
    is Op.Range r
    && dtype r <> Dtype.Void
    && (Option.is_none (branch_condition r) || Lazy.force counted r)
  in
  let lowered r =
    match Tbl.find_opt loops r with
    | Some l -> l
    | None ->
        let l = lower_loop slots r in
        Tbl.replace loops r l;
        l
  in
  let read l deps = load (first (after l.count deps) 1) [] in
  let count r =
    if not (counts r) then None
    else
      let l = lowered r in
      Some (read l [ l.start ])
  in
  let close e =
    match src e with
    | [ body; r ] when counts r ->
        let l = lowered r and one = cconst (dtype r) (`Int Bigint.one) in
        let deps = [ body; l.start ] in
        let next = O.(read l deps + one) in
        let stepped = store (first (after l.count deps) 1) next in
        let cond = lt next (without_after (nth r 0)) in
        let e = backedge stepped ~loop:l.start ~cond in
        Some (Option.fold l.branch ~none:e ~some:(fun b -> end_ e [ b ]))
    | _ -> None
  in
  let on o f =
    Pattern_matcher.rule (Upat.op o ~name:"u" ~allow_any_len:true) (fun m ->
        f (m "u"))
  in
  Pattern_matcher.v (fun () -> [ on Op.Range count; on Op.End close ])

(* Meetings *)

(* The line by which the threads entered the loop that [u] is, or closes, and the
   place where they meet. *)
let rec entered u =
  match op u with
  | Op.After | Op.End | Op.Endif | Op.Backedge ->
      entered (nth u (if is Op.Endif u then 0 else 1))
  | Op.Range | Op.If -> (
      match src u with [ _; entry; place ] -> Some (entry, place) | _ -> None)
  | _ -> None

let with_meetings ~parts ~enter ~leave isa =
  let open Pattern_matcher in
  let inner = rewrite isa.pre_regalloc_matcher in
  let start ctx r =
    match src r with
    | [ n; place ] when is Op.Noop place ->
        let entry = enter place in
        let r = replace r ~src:[ n; entry; place ] in
        inner ctx r |> Option.map (fun (r, lines) -> (r, entry :: lines))
    | _ -> None
  in
  let finish ctx e =
    match (entered e, inner ctx e) with
    | Some (entry, place), Some (e, lines) ->
        Some (e, lines @ [ leave entry; label place ])
    | _ -> None
  in
  let on o f =
    rule_ctx (Upat.op o ~name:"u" ~allow_any_len:true) (fun ctx m ->
        f ctx (m "u"))
  in
  {
    isa with
    parts;
    pre_regalloc_matcher =
      append
        (fold (fun () ->
             [ on Op.Range start; on Op.End finish; on Op.Backedge finish ]))
        isa.pre_regalloc_matcher;
  }
