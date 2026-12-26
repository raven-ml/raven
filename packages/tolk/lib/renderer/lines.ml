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

let calls_program u = is Op.Call u && is Op.Program (body u)

let code_of u =
  let prg = body u in
  replace u ~src:[ replace prg ~src:(List.take 2 (src prg)) ]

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

let latency ~row_of cycles ~others =
  let by_name = Hashtbl.create 64 in
  let add n (row : _ Listing.row) = Hashtbl.replace by_name row.name n in
  List.iter (fun (n, rows) -> List.iter (add n) rows) cycles;
  fun u ->
    match row_of u with
    | None -> 1
    | Some row ->
        let listed = Hashtbl.find_opt by_name row.Listing.name in
        Option.value listed ~default:(others row)

(* Selection *)

type ('operand, 'code) selection = {
  name : string;
  as_c : string;
  rows : ('operand, 'code) table;
  loaded : Ops.t -> Ops.t;
  stored : Ops.t -> Ops.t;
  indexed : Ops.t -> Ops.t;
  reinterpreted : Ops.t -> Ops.t;
  computed : Ops.t -> Ops.t option;
  jump : holds:bool -> Ops.t -> Ops.t -> Ops.t;
  own : Ops.t -> Ops.t option;
}

let store_register buf choices x =
  let slot = (param_arg_of (without_after buf)).slot in
  let reg = Isa.vreg slot (dtype buf) choices in
  Isa.copy ~reg (after x [ buf ])

let refuse s u =
  match op u with
  | Op.Binary ->
      invalid_argf "%s's kernels hold no table: pass its bytes as an argument"
        s.name
  | Op.Call ->
      let by_c callee =
        Printf.sprintf "call %s: %s compiles the kernel as C" callee s.as_c
      in
      invalid_argf "a kernel in %s instructions can't %s" s.name
        (match arg (body u) with
        | Native { code = Format _; _ } -> by_c "C code"
        | String kernel -> by_c ("the kernel " ^ kernel)
        | Native { code = Symbol f; _ } -> "call the function " ^ f
        | Native { code = Instruction i; _ } -> "hold the instruction " ^ i
        | Native { code = Address; _ } -> "make this call of an address"
        | _ -> "call a program")
  | o ->
      invalid_argf "%s has no instruction for %s of %s" s.name (Op.name o)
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

let select s u =
  let is_value x = not Selection.(in_memory x || is_register x) in
  match (op u, src u) with
  | _ when is_literal u -> None
  | Op.Refparam, [ _; p ] -> Some p
  | Op.Load, _ -> Some (s.loaded u)
  | Op.Store, _ -> Some (s.stored u)
  | Op.Index, [ v; _ ] when is_value v -> Some (s.indexed u)
  | Op.Stack, [ x ] -> Some x
  | Op.Stack, _ :: _ -> (
      match Vectors.bits_of_lanes u with
      | Some _ as bits -> bits
      | None -> Some (computed s u))
  | Op.Bitcast, [ x ] when is_value x -> Some (s.reinterpreted u)
  | Op.Cast, [ x ] when Selection.is_bool u ->
      Some (alu x Op.Cmpne [ cconst (dtype x) (`Int Bigint.zero) ])
  | (Op.If | Op.Endif), _ -> refuse s u
  | Op.Call, _ when is_instruction s.rows u -> None
  | (Op.Param | Op.Binary | Op.Special | Op.Barrier | Op.Call | Op.Wmma), _ ->
      own s u
  | Op.Buffer, _ when addrspace u = Some Dtype.Local -> own s u
  | o, _ when Op.Set.mem o Op.Set.elementwise && o <> Op.Bitcast ->
      Some (computed s u)
  | _ -> None

let isel_matcher s =
  Pattern_matcher.v (fun () ->
      [
        Pattern_matcher.rule (Upat.v ~op:Op.Set.all ~name:"u" ()) (fun m ->
            select s (m "u"));
      ])

(* Around allocation *)

type ('operand, 'code) set = {
  row_of : Ops.t -> ('operand, 'code) Listing.row option;
  general : Ops.t list;
  choices : 'operand -> Ops.t list;
  buffer_choices : Ops.t -> Ops.t list;
  is_read_in_place : Ops.t -> bool;
  reserve : Isa.linear_ctx -> int -> int;
  unit_bytes : Ops.t -> int;
  frame_address : int -> Ops.t;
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
      | _ -> None)

let writes set u =
  match set.row_of u with Some row -> row.writes | None -> Isa.Over_any

(* The moves of the register of [x] into [r], a unit each. *)
let moves set x r =
  let from = Isa.rdef x in
  if Isa.units from <> Isa.units r then
    invalid_argf "%d units are written over by %d" (Isa.units from)
      (Isa.units r);
  List.init (Isa.units r) (fun k -> set.move (Isa.part from k) (Isa.part r k))

let after_allocation set u =
  match (op u, src_without_body u) with
  | Op.Call, x :: _ when Isa.is_copy u ->
      let r = Isa.rdef u in
      let moved = set.move x r in
      Some (moved, if Isa.rdef x == r then [] else [ moved ])
  | Op.Call, x :: y :: rest
    when writes set u = Over_either
         && Isa.rdef x != Isa.rdef u
         && Isa.rdef y == Isa.rdef u ->
      let u = replace u ~src:(body u :: y :: x :: rest) in
      Some (u, [ u ])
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

(* An instruction that defines no register writes none by its operands, or one
   that a source names. *)
let results (row : _ Listing.row) u =
  if dtype u = Dtype.Void && Isa.regs u = [] then 0 else row.results

let unread (row : _ Listing.row) u =
  let results = results row u in
  if Isa.is_over_first row.writes then Int.max 0 (results - 1) else results

let nodes row u =
  let results = results row u in
  let returned = List.init results (Isa.result u) in
  returned @ List.drop (results - unread row u) (src_without_body u)

let arguments argument (row : _ Listing.row) nodes =
  let next nodes operand =
    match argument operand nodes with
    | Some (arg, left) -> (left, arg)
    | None -> Listing.refuse row "it lacks an operand"
  in
  snd (List.fold_left_map next nodes row.operands)

type jumps = { turned : Ops.t -> Ops.t -> Ops.t; always : Ops.t -> Ops.t }

(* [lines] with those of each branch that has a place for them after the others.
 * The jump past them becomes one to them:
 *
 *        jump .L0 unless c             jump .L1 if c
 *        body                     .L0: ...
 *   .L0: ...                           exit
 *        exit                     .L1: body
 *                                      jump .L0
 *)
let set_aside jumps lines =
  (* The lines before the end of the branch they are in and those set aside of
     them, both reversed, and the lines from that end on. *)
  let rec go kept aside = function
    | branch :: rest when is Op.If branch -> (
        let body, inner, left = go [] [] rest in
        let aside = inner @ aside in
        match (left, kept) with
        | [], _ -> invalid_arg "a branch has no end"
        | e :: _, [] when List.length (src e) = 2 ->
            invalid_arg "a branch has no jump past it"
        | e :: rest, jump :: before when List.length (src e) = 2 ->
            let place = nth e 1 in
            let back = jumps.always (nth branch 0) in
            let aside = (back :: body) @ (Isa.label place :: aside) in
            go (jumps.turned jump place :: before) aside rest
        | _ :: rest, _ -> go (body @ kept) aside rest)
    | u :: rest when not (is Op.Endif u) -> go (u :: kept) aside rest
    | rest -> (kept, aside, rest)
  in
  match go [] [] lines with
  | kept, aside, [] -> List.rev (aside @ kept)
  | _ -> invalid_arg "a branch ends that has not begun"

let rec listed_from first ?aside ~entered ~row_of ~arguments lines =
  let lines =
    Option.fold aside ~none:lines ~some:(fun j -> set_aside j lines)
  in
  let labels = Tbl.create 16 in
  let label u =
    match Tbl.find_opt labels u with
    | Some l -> l
    | None ->
        let l = first + Tbl.length labels in
        Tbl.replace labels u l;
        l
  in
  let line u =
    match row_of u with
    | None when Isa.is_label u ->
        Some (Listing.Mark (label (List.hd (src_without_body u))))
    | None -> None
    | Some (row : _ Listing.row) ->
        Some (Listing.Ins (row, arguments ~label row (nodes row u)))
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
  let code = List.filter_map line lines @ List.concat_map snd tables in
  let places =
    List.map (fun u -> (u, label u)) (List.filter calls_program lines)
  in
  let placed first (u, l) =
    let first, lines =
      listed_from first ?aside ~entered ~row_of ~arguments
        (src (nth (body u) 1))
    in
    (first, entered u (Listing.Mark l :: lines))
  in
  let first = first + Tbl.length labels in
  let first, programs = List.fold_left_map placed first places in
  (first, List.concat (code :: programs))

let aligned _ lines = Listing.Align Rig_elf.code_align :: lines

let listing ?aside ?(entered = aligned) ~row_of ~arguments lines =
  snd (listed_from 0 ?aside ~entered ~row_of ~arguments lines)

(* Instruction sets *)

let operations =
  Op.Set.of_list
    [
      Op.Add;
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
      Max;
      Where;
      Mulacc;
    ]

let isa ~reads_lanes ~any_length ~selection ?(allocated = fun _ -> None)
    ?(from_memory = fun _ _ _ -> None) ?(guards = false) ~meeting ~files ~spill
    ~fill ~framed ?pace ?(joins = fun _ ~threads:_ -> true) ~asm set =
  let selection sink =
    let s = selection sink in
    { Isa.isel_matcher = isel_matcher s; jump = s.jump }
  in
  let after u =
    match allocated u with
    | Some _ as lines -> lines
    | None -> after_allocation set u
  in
  {
    Isa.selection;
    meeting;
    reads_lanes;
    any_length;
    pre_regalloc_matcher = each (before_allocation set);
    files;
    guards;
    choices = file_of set;
    writes = writes set;
    assign_spill_slot = (fun ctx r -> set.reserve ctx (set.unit_bytes r));
    spill;
    fill;
    from_memory;
    insert_linearized = framed;
    post_regalloc_matcher = each (fun _ -> after);
    pace;
    joins;
    asm = (fun prg lines -> asm prg (Ops.src lines));
  }
