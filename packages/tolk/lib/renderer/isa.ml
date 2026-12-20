(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops

(* Registers *)

let slot u = (param_arg_of u).slot
let in_registers u = is Op.Buffer u && addrspace u = Some Dtype.Reg
let reg slot = Shape.placeholder ~slot ~addrspace:Reg [ 1 ] Dtype.Uint64

(* The name a virtual register goes by, whatever registers it may take. *)
let virtual_ slot dtype = Shape.param ~addrspace:Reg slot dtype
let one_of choices = v Op.Stack ~src:choices
let vreg slot dtype choices = after (one_of choices) [ virtual_ slot dtype ]

(* A virtual register where an instruction defines it: its choices after its
   name. *)
let is_vreg r = is Op.After r && is Op.Param (nth r 1)

(* The registers an instruction defines are in its native code: the first, of
   the type it returns, or that after the others. One given none has its type
   there. *)
let regs u =
  match op u with
  | Op.Buffer when in_registers u && slot u >= 0 -> [ u ]
  | Op.Call when is Op.Native (body u) ->
      let r = nth (body u) 0 in
      let defined = if is Op.After r && not (is_vreg r) then src r else [ r ] in
      let is_register r = is_vreg r || in_registers r || is Op.Stack r in
      List.map (fun r -> if is Op.Cast r then nth r 0 else r) defined
      |> List.filter is_register
  | _ -> []

(* Whether [u] is an instruction that returns a value. *)
let returns u = is Op.Call u && dtype u <> Void && is Op.Native (body u)

let rec vdef u =
  match op u with
  | Op.After | Op.Cast | Op.Bitcast -> vdef (nth u 0)
  | Op.Buffer when in_registers u && slot u < 0 ->
      Some (virtual_ (slot u) (dtype u))
  | _ -> (
      match regs u with
      | r :: _ when is_vreg r -> Some (nth r 1)
      | r :: _ when in_registers r -> Some r
      | [] when not (returns u) -> None
      | _ -> Some u)

let rdef u =
  match vdef u with
  | Some r when is Op.Buffer r -> r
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

let linear_ctx lines =
  let named u =
    match vdef u with Some r when not (is Op.Call r) -> Some r | _ -> None
  in
  { vregs = below (List.filter_map named lines); stack_size = 0 }

(* The compare whose flags the instruction with these operands reads. *)
let compare_of operands =
  match List.rev operands with
  | c :: _ when is Op.Call c && dtype c = Void && not (is_label c) -> Some c
  | _ -> None

let listed u = (u, Option.to_list (compare_of (src_without_body u)) @ [ u ])

(* Register buffers *)

let storage slots addrspace n dt =
  Shape.placeholder ~slot:(slots ()) ~addrspace [ n ] dt

(* The first [n] elements of [buf]. *)
let first buf n =
  let i32 n = cconst Int32 (`Int (Bigint.of_int n)) in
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
let select_accesses slots sink =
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
    | Op.Load, [ _; _; _ ] -> Some (u, gated_load of_alternative u)
    | Op.Store, [ _; _; _ ] -> Some (u, gated_store to_drop u)
    | _ -> None
  in
  List.filter_map select (toposort ~calls:Skip sink)
  |> substitute ~calls:Skip ~pass:Fixed_point sink

let ready slots sink = select_accesses slots (place_register_buffers slots sink)

(* Instruction sets *)

type lines = (linear_ctx, Ops.t * Ops.t list) Pattern_matcher.t
type writes = Over_any | Over_first | Over_first_alone | Apart

let is_over_first = function
  | Over_first | Over_first_alone -> true
  | Over_any | Apart -> false

type t = {
  isel_matcher : Ops.t -> (unit, Ops.t) Pattern_matcher.t;
  reads_lanes : bool;
  pre_regalloc_matcher : lines;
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

(* A register an instruction defines. *)
type defined = { name : Ops.t option; choices : Ops.t list }

let defined (isa : t) u =
  let of_ k r =
    if is_vreg r then { name = Some (nth r 1); choices = src (nth r 0) }
    else if in_registers r then { name = Some r; choices = [ r ] }
    else { name = (if k = 0 then Some u else None); choices = src r }
  in
  match regs u with
  | [] when returns u -> [ { name = Some u; choices = isa.choices u } ]
  | rs -> List.mapi of_ rs

(* Branches *)

let branch_condition r =
  match (op r, src r) with
  | Op.Range, [ n ] -> (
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

(* The branch [r] with its jump as its bound. The jump's place, whose label ends
   the branch, is a node of [r]'s own argument, which makes it one of its kind:
   [r] cannot be its source, as [r] reads the jump. *)
let select_branch jump sink r c =
  let place = v Op.Noop ~arg:(arg r) in
  let rec over n =
    if is Op.After n then with_first n (over (nth n 0)) else jump sink c place
  in
  replace r ~src:[ over (nth r 0) ]

(* The compare comes before the branch, so that what is filled for it is there
   wherever the jump goes. The branch's {!Op.If} names the jump's place. *)
let start_branch r =
  let jump = without_after (nth r 0) in
  let operands = src_without_body jump in
  let branch = v Op.If ~src:[ List.hd operands ] in
  (branch, Option.to_list (compare_of operands) @ [ branch; jump ])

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
    let counted = lazy (counted sink) in
    let select r =
      match branch_condition r with
      | Some c when not (Lazy.force counted r) ->
          Some (select_branch jump sink r c)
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
