(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops

let ins ?regs dt (row : _ Listing.row) srcs =
  Ops.ins ~dtype:dt ?regs (List.hd srcs) row.name (List.tl srcs)

let of_width width family =
  match List.assoc_opt width family with
  | Some row -> row
  | None ->
      let (row : _ Listing.row) = snd (List.hd family) in
      Printf.ksprintf invalid_arg "no row %s is of the width asked for"
        row.mnemonic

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
      | None -> Printf.ksprintf invalid_arg "no row is named %s" name)

(* Calls *)

let call row ~address ~arguments ~written ~held u =
  let fixed n = Isa.one_of [ Isa.reg n ] in
  let in_place n x = Isa.copy ~reg:(fixed n) (held x) in
  let is_held x =
    Selection.(in_memory x || is_bool x) || Dtype.is_int (dtype x)
  in
  match (arg (body u), src_without_body u) with
  | Native { code = Address; _ }, f :: args
    when dtype u = Dtype.Void
         && List.for_all is_held args
         && List.compare_lengths args arguments <= 0 ->
      let places = List.take (List.length args) arguments in
      let regs = List.map fixed (address :: written) in
      let srcs = in_place address f :: List.map2 in_place places args in
      Some (group [ ins ~regs Dtype.Int64 row srcs ])
  | _ -> None

(* Around allocation *)

type ('operand, 'code) set = {
  row_of : Ops.t -> ('operand, 'code) Listing.row option;
  general : Ops.t list;
  choices : 'operand -> Ops.t list;
  buffer_choices : Ops.t -> Ops.t list;
  is_apart : 'operand -> bool;
  is_read_in_place : Ops.t -> bool;
  stack_buffer : Isa.linear_ctx -> Ops.t -> Ops.t;
  table : Isa.linear_ctx -> Ops.t -> Ops.t;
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
  let with_registers u = Some (Isa.with_registers ctx (file_of set) u) in
  match set.row_of u with
  | Some _ when set.is_read_in_place u -> Some (u, [])
  | Some _ -> with_registers u
  | None when Isa.is_copy u -> with_registers u
  | None -> (
      match op u with
      | Op.Buffer when not (Selection.is_register u) ->
          alone (set.stack_buffer ctx u)
      | Op.Binary ->
          let pointer = set.table ctx u in
          Some (pointer, [ u; pointer ])
      | Op.Range -> Some (start_loop set ctx u)
      | Op.End when is Op.After (nth u 1) -> Some (end_loop set u)
      | Op.Backedge -> with_registers (nth u 2)
      | _ -> None)

let writes set u : Isa.writes =
  match set.row_of u with
  | Some { tied = true; _ } -> Over_first
  | Some { operands = o :: _; _ } when set.is_apart o -> Apart
  | _ -> Over_any

let after_allocation set u =
  match (op u, src_without_body u) with
  | Op.End, _ -> Some (u, [ set.back (nth u 2) (nth u 3); Isa.label (nth u 1) ])
  | Op.Call, x :: _ when Isa.is_copy u ->
      let r = Isa.rdef u in
      let moved = set.move x r in
      Some (moved, if Isa.rdef x == r then [] else [ moved ])
  | Op.Call, x :: rest
    when writes set u = Over_first && Isa.rdef x != Isa.rdef u ->
      let r = Isa.rdef u in
      let over = cast r (dtype x) in
      let u = replace u ~src:(body u :: over :: rest) in
      Some (u, [ set.move x r; u ])
  | _ -> None

let each f =
  Pattern_matcher.fold (fun () ->
      [
        Pattern_matcher.rule_ctx (Upat.v ~op:Op.Set.all ~name:"u" ())
          (fun ctx m -> f ctx (m "u"));
      ])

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
  (* A table stands after the code. *)
  let table u =
    match arg u with
    | Bytes bytes when is Op.Binary u ->
        [ Listing.Mark (label u); Listing.Data bytes ]
    | _ -> []
  in
  List.filter_map line lines @ List.concat_map table lines

(* Renderers *)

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

let renderer ~name ~registers ~extra_matcher ~fma ~isa ~print target =
  (* What a kernel follows, in place of a compiler's name. The encoder is in the
     digest of this library. *)
  let compiler =
    Renderer.Compiler.v
      ~cachekey:(fun () -> name ^ " instructions")
      (fun _ -> Printf.ksprintf invalid_arg "%s compiles no source" name)
  in
  let computes_vectors = Option.is_some registers in
  Renderer.v ~name ?registers
    ~private_max:(Renderer.host_stack * 3 / 4)
    ~supports_float4:computes_vectors
    ~vector_lanes:(if computes_vectors then max_int else 1)
    ~has_local:false ~local_threads_max:1 ~simd_threads:1
    ~global_max:[ 1; 0; 0 ] ~launch_members:1 ~packed_args:true ~extra_matcher
    ~code_for_op:(List.map (fun o -> (o, fun _ _ -> "")) operations)
    ~native:(fun dt -> not (Dtype.mem dt Dtype.fp8s))
    ~fma ~compiler ~isa ~render:print target
