(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

let ins ?regs dt (row : _ Listing.row) srcs =
  Ops.ins ~dtype:dt ?regs (List.hd srcs) row.name (List.tl srcs)

let of_width width family =
  match List.assoc_opt width family with
  | Some row -> row
  | None ->
      let (row : _ Listing.row) = snd (List.hd family) in
      invalid_argf "no row %s is of the width asked for" row.mnemonic

type ('operand, 'code) table = (string, ('operand, 'code) Listing.row) Hashtbl.t

let by_name rows =
  let table = Hashtbl.create 512 in
  let add (row : _ Listing.row) = Hashtbl.replace table row.name row in
  List.iter add rows;
  table

let is_instruction table u =
  match Isa.code u with
  | Some name -> Hashtbl.mem table name || Isa.is_copy u || Isa.is_label u
  | None -> false

let row_of table u =
  match Isa.code u with
  | None -> None
  | Some name -> (
      match Hashtbl.find_opt table name with
      | Some _ as row -> row
      | None when Isa.is_copy u || Isa.is_label u -> None
      | None -> invalid_argf "no row is named %s" name)

(* Selection *)

type ('operand, 'code) selection = {
  name : string;
  rows : ('operand, 'code) table;
  pointer : Ops.t -> Ops.t;
  loaded : Ops.t -> Ops.t;
  stored : Ops.t -> Ops.t;
  indexed : Ops.t -> Ops.t;
  reinterpreted : Ops.t -> Ops.t;
  computed : Ops.t -> Ops.t option;
  by_flags : Ops.t -> Ops.t -> bool;
  select_pointer : Ops.t -> Ops.t -> Ops.t -> Ops.t;
  bound : Ops.t -> Ops.t;
  jump : holds:bool -> Ops.t -> Ops.t -> Ops.t;
  own : Ops.t -> Ops.t option;
}

let refuse s u =
  invalid_argf "%s has no instruction for %s of %s" s.name
    (Op.name (op u))
    (Format.asprintf "%a" Dtype.pp (dtype u))

(* [u] by the rows, or else lane by lane. *)
let computed s u =
  let n = Selection.lanes u in
  match s.computed u with
  | Some selected -> selected
  | None when n > 1 ->
      let at k = replace u ~src:(List.map (Selection.lane k) (src u)) in
      Shape.stack (List.init n at)
  | None -> refuse s u

(* What the set does its own way, which may be to leave [u] as it is. *)
let own s u =
  match s.own u with
  | None -> refuse s u
  | Some x when x == u -> None
  | selected -> selected

let select s ~in_turn u =
  let is_value x = not Selection.(in_memory x || is_register x) in
  match (op u, src u) with
  | _ when is_literal u -> None
  | Op.Refparam, [ _; p ] -> Some p
  | Op.Load, _ -> Some (s.loaded u)
  | Op.Store, _ -> Some (s.stored u)
  | Op.Where, [ c; a; b ] when Selection.(in_memory a || in_memory b) ->
      Some (s.select_pointer c (s.pointer a) (s.pointer b))
  | Op.Index, [ v; _ ] when is_value v -> Some (s.indexed u)
  | Op.Stack, [ x ] -> Some x
  | Op.Stack, _ :: _ -> (
      match Vectors.bits_of_lanes u with
      | Some _ as bits -> bits
      | None -> Some (computed s u))
  | Op.Bitcast, [ x ] when is_value x -> Some (s.reinterpreted u)
  | Op.Backedge, [ body; loop; again ] when Selection.is_bool again ->
      (* The node stays, by which a list keeps its loops apart. *)
      Some (replace u ~src:[ body; loop; s.jump ~holds:true again loop ])
  | Op.Range, n :: marks when dtype u <> Dtype.Void && not (Isa.is_branch u) ->
      let bound = s.bound n in
      if bound == n then None else Some (replace u ~src:(bound :: marks))
  | (Op.If | Op.Endif), _ -> refuse s u
  | Op.Call, _ when is_instruction s.rows u -> None
  | (Op.Param | Op.Binary | Op.Special | Op.Barrier | Op.Call | Op.Wmma), _ ->
      own s u
  | Op.Buffer, _ when addrspace u = Some Dtype.Local -> own s u
  | o, _ when Op.Set.mem o Op.Set.elementwise && o <> Op.Bitcast -> (
      match in_turn u with
      | Some _ as turned -> turned
      | None -> Some (computed s u))
  | _ -> None

let isel_matcher s sink =
  let in_turn = Selection.in_turn ~by_flags:s.by_flags sink in
  Pattern_matcher.v (fun () ->
      [
        Pattern_matcher.rule (Upat.v ~op:Op.Set.all ~name:"u" ()) (fun m ->
            select s ~in_turn (m "u"));
      ])

(* Around allocation *)

type ('operand, 'code) set = {
  row_of : Ops.t -> ('operand, 'code) Listing.row option;
  general : Ops.t list;
  choices : 'operand -> Ops.t list;
  buffer_choices : Ops.t -> Ops.t list;
  is_apart : 'operand -> bool;
  is_read_in_place : Ops.t -> bool;
  reserve : Isa.linear_ctx -> int -> int;
  frame_address : int -> Ops.t;
  zero : regs:Ops.t list -> Dtype.t -> Ops.t;
  next : regs:Ops.t list -> Ops.t -> Ops.t;
  below : Ops.t -> Ops.t -> Ops.t;
  unless : Ops.t -> Ops.t -> Ops.t;
  back : Ops.t -> Ops.t -> Ops.t;
  move : Ops.t -> Ops.t -> Ops.t;
}

(* The registers the value of [u] may take. *)
let rec file_of set u =
  match (op u, set.row_of u) with
  | Op.After, _ -> file_of set (nth u 0)
  | _, Some { operands = o :: _; _ } -> set.choices o
  | Op.Buffer, None -> set.buffer_choices u
  | Op.Call, None -> file_of set (List.hd (src_without_body u))
  | _ -> set.general

(* The node that the label of a loop's start is of, as the range's own is that
   of the exit. *)
let trips range = v Op.Noop ~src:[ range ]

let start_loop set (ctx : Isa.linear_ctx) u =
  let dt = dtype u in
  if dt = Dtype.Void then (u, [ u; Isa.label u ])
  else
    let count = set.zero ~regs:[ Isa.vreg (ctx.vregs ()) dt set.general ] dt in
    let bound = nth u 0 in
    let test =
      match Selection.literal (without_after bound) with
      | Some n when Int64.compare n 0L > 0 -> []
      | _ ->
          let flags = set.below count bound in
          [ flags; set.unless u flags ]
    in
    let trips = trips u in
    (after count [ u ], (count :: u :: test) @ [ trips; Isa.label trips ])

let end_loop set u =
  let count = nth u 1 in
  let range = nth count 1 in
  let next = set.next ~regs:(Isa.regs (nth count 0)) count in
  let flags = set.below next (nth range 0) in
  let u = replace u ~src:[ nth u 0; range; trips range; flags ] in
  (u, [ next; flags; u ])

let before_allocation set ctx u =
  let alone u = Some (u, [ u ]) in
  let listed u = Isa.listed ~choices:(file_of set) ctx u in
  match set.row_of u with
  | Some _ when set.is_read_in_place u -> Some (u, [])
  | Some _ -> Some (listed u)
  | None when Isa.is_copy u -> Some (listed u)
  | None -> (
      match op u with
      | Op.Buffer when addrspace u = Some Dtype.Private ->
          let bytes = Selection.lanes u * Dtype.itemsize (dtype u) in
          alone (set.frame_address (set.reserve ctx bytes))
      | Op.Range -> Some (start_loop set ctx u)
      | Op.End when is Op.After (nth u 1) -> Some (end_loop set u)
      | Op.Backedge -> Some (listed (nth u 2))
      | _ -> None)

let writes set u : Isa.writes =
  match set.row_of u with
  | Some { tied; operands = o :: _; _ } when set.is_apart o ->
      if tied then Over_first_alone else Apart
  | Some { tied = true; _ } -> Over_first
  | _ -> Over_any

(* The moves of the register of [x] into [r], a unit each. *)
let moves set x r =
  let from = Isa.rdef x in
  if Isa.units from <> Isa.units r then
    invalid_argf "%d units are written over by %d" (Isa.units from)
      (Isa.units r);
  List.init (Isa.units r) (fun k -> set.move (Isa.part from k) (Isa.part r k))

let after_allocation set u =
  match (op u, src_without_body u) with
  | Op.End, _ -> Some (u, [ set.back (nth u 2) (nth u 3); Isa.label (nth u 1) ])
  | Op.Call, x :: _ when Isa.is_copy u ->
      let r = Isa.rdef u in
      let moved = set.move x r in
      Some (moved, if Isa.rdef x == r then [] else [ moved ])
  | Op.Call, x :: rest
    when Isa.is_over_first (writes set u) && Isa.rdef x != Isa.rdef u ->
      let r = Isa.rdef u in
      let over = cast r (dtype x) in
      let u = replace u ~src:(body u :: over :: rest) in
      Some (u, moves set x r @ [ u ])
  | _ -> None

let each f =
  Pattern_matcher.fold (fun () ->
      [
        Pattern_matcher.rule_ctx (Upat.v ~op:Op.Set.all ~name:"u" ())
          (fun ctx m -> f ctx (m "u"));
      ])

(* Frames laid from their top *)

let reserve (ctx : Isa.linear_ctx) bytes =
  let align = if bytes < 16 then 8 else 16 in
  ctx.stack_size <- Helpers.round_up (ctx.stack_size + bytes) align;
  ctx.stack_size

let frame_size (ctx : Isa.linear_ctx) = Helpers.round_up ctx.stack_size 16
let in_frame ~stack_pointer at = [ stack_pointer; Selection.imm (-at) ]

let placed ~stack_pointer ~size u =
  let rec find before = function
    | base :: at :: rest
      when base == stack_pointer && is_literal at
           && Int64.compare (Selection.integer at) 0L < 0 ->
        let at = size + Int64.to_int (Selection.integer at) in
        Some (List.rev before, at, rest)
    | x :: rest -> find (x :: before) rest
    | [] -> None
  in
  find [] (src_without_body u)

(* Listings *)

let listing ~row_of ~arguments lines =
  let labels = Tbl.create 16 in
  let label u =
    match Tbl.find_opt labels u with
    | Some l -> l
    | None ->
        let l = Tbl.length labels in
        Tbl.replace labels u l;
        l
  in
  let line u =
    match row_of u with
    | None when Isa.is_label u ->
        Some (Listing.Mark (label (List.hd (src_without_body u))))
    | None -> None
    | Some (row : _ Listing.row) ->
        let srcs = src_without_body u in
        let nodes =
          if Isa.regs u = [] then srcs
          else if row.tied then u :: List.tl srcs
          else u :: srcs
        in
        Some (Listing.Ins (row, arguments ~label row.operands nodes))
  in
  (* Tables stand after the code, the widest first, each on a multiple of its
     size, so that no vector loaded from one crosses a line of the cache, and a
     number is at a multiple of its own size: a processor may refuse another. *)
  let table u =
    match arg u with
    | Bytes bytes when is Op.Binary u ->
        let n = String.length bytes in
        let align = max 1 (min Rig_elf.code_align (n land -n)) in
        Some (align, Listing.[ Align align; Mark (label u); Data bytes ])
    | _ -> None
  in
  let wider (a, _) (b, _) = Int.compare b a in
  let tables = List.stable_sort wider (List.filter_map table lines) in
  List.filter_map line lines @ List.concat_map snd tables

(* Instruction sets *)

let operations =
  Op.
    [
      Add;
      Sub;
      Mul;
      Neg;
      Truncdiv;
      Truncmod;
      Fdiv;
      Sqrt;
      Trunc;
      And;
      Or;
      Xor;
      Shl;
      Shr;
      Cmplt;
      Cmpeq;
      Cmpne;
      Where;
      Mulacc;
    ]

let code_for_op = List.map (fun o -> (o, fun _ _ -> "")) operations

let isa ~reads_lanes ~selection ?(allocated = fun _ -> None)
    ?(from_memory = fun _ _ _ -> None) ?(guards = false) ~files
    ~assign_spill_slot ~spill ~fill ~framed ~asm set =
  let jump sink c place = (selection sink).jump ~holds:false c place in
  let after u =
    match allocated u with
    | Some _ as lines -> lines
    | None -> after_allocation set u
  in
  Isa.with_branches ~jump
    {
      isel_matcher = (fun sink -> isel_matcher (selection sink) sink);
      reads_lanes;
      pre_regalloc_matcher = each (before_allocation set);
      files;
      guards;
      choices = file_of set;
      writes = writes set;
      assign_spill_slot;
      spill;
      fill;
      from_memory;
      insert_linearized = framed;
      post_regalloc_matcher = each (fun _ -> after);
      asm = (fun prg lines -> asm prg (Ops.src lines));
    }
