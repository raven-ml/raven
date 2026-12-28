(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type index = Thread of int | Block of int

let index u =
  match Ops.arg u with
  | Ops.String "lidx0" -> Thread 0
  | String "lidx1" -> Thread 1
  | String "lidx2" -> Thread 2
  | String "gidx0" -> Block 0
  | String "gidx1" -> Block 1
  | String "gidx2" -> Block 2
  | _ -> invalid_arg "an index of no axis of a launch"

let indices prg =
  match Ops.arg prg with
  | Ops.Program info ->
      let along of_axis sizes =
        let size axis = function
          | Ops.Int 1 -> None
          | Int n -> Some (of_axis axis, n)
          | Sym _ -> invalid_arg "a launch's member has a symbolic size"
        in
        List.filter_mapi size sizes
      in
      along (fun n -> Thread n) info.local_size
      @ along (fun n -> Block n) info.global_size
  | _ -> invalid_arg "indices takes a program"

let threads prg =
  let thread n = function Thread _, size -> n * size | Block _, _ -> n in
  List.fold_left thread 1 (indices prg)

let lines_of prg = Ops.src (Ops.nth prg 1)

let past ~from ~until prg =
  let add n r =
    let first = (Ops.param_arg_of r).slot in
    if first >= from && first < until then max n (first + Isa.units r) else n
  in
  List.fold_left add from (List.concat_map Isa.regs (lines_of prg))

let may_have ~is_barrier prg =
  let own = threads prg and meets = List.exists is_barrier (lines_of prg) in
  fun ~threads -> threads = own || not meets

let layout = Renderer.Tiny_elf.layout

let places sink =
  let params = (Shape.program_info_of_sink sink).params in
  let slot p = (Ops.param_arg_of p).slot in
  let place p (at, _) = (slot p, at) in
  let placed = List.map2 place params (layout params) in
  fun p -> List.assoc (slot p) placed

let argument_sizes prg =
  List.map (fun (_, dt) -> Dtype.itemsize dt) (layout (Shape.kernel_params prg))

let reserve (ctx : Isa.linear_ctx) bytes =
  let at = Helpers.round_up ctx.stack_size (min 16 (Isa.block bytes)) in
  ctx.stack_size <- at + bytes;
  at

(* Operations *)

let operations =
  Op.(
    Set.diff Lines.operations (Set.of_list [ Truncdiv; Truncmod; Fdiv; Sqrt ]))

(* Seeds *)

type seed = Reciprocal | Reciprocal_sqrt

let reciprocal = "reciprocal"
let reciprocal_sqrt = "reciprocal sqrt"

let seeds =
  let named name x = Ops.ins ~dtype:(Ops.dtype x) x name [] in
  {
    Renderer.reciprocal = named reciprocal;
    reciprocal_sqrt = named reciprocal_sqrt;
    exp2 = None;
  }

let seed u =
  match (Isa.code u, Ops.src_without_body u) with
  | Some name, [ x ] when name = reciprocal -> Some (Reciprocal, x)
  | Some name, [ x ] when name = reciprocal_sqrt -> Some (Reciprocal_sqrt, x)
  | _ -> None

(* Memories of threads *)

let is_in space u = Ops.is Op.Buffer u && Ops.addrspace u = Some space
let is_shared = is_in Dtype.Local

let bytes_of u =
  Helpers.round_up (Shape.max_numel u * Dtype.itemsize (Ops.dtype u)) 16

(* A block runs one of the programs that its launch holds. *)
let rec bytes space lines =
  let own = List.filter (is_in space) lines in
  let own = List.fold_left (fun bytes u -> bytes + bytes_of u) 0 own in
  let called most u =
    if Lines.calls_program u then
      max most (bytes space (Ops.src (Ops.nth (Ops.body u) 1)))
    else most
  in
  own + List.fold_left called 0 lines

type shared = { place : Ops.t -> int; segment : Ops.t }

let shared sink =
  let slot u = (Ops.param_arg_of u).slot in
  let place at u = (at + bytes_of u, (slot u, at)) in
  let buffers = List.filter is_shared (Ops.toposort ~calls:Skip sink) in
  let bytes, placed = List.fold_left_map place 0 buffers in
  {
    place = (fun u -> List.assoc (slot u) placed);
    segment = Shape.placeholder ~slot:0 ~addrspace:Local [ bytes ] Dtype.Uint8;
  }

let frame (ctx : Isa.linear_ctx) =
  if ctx.stack_size = 0 then []
  else
    [
      Shape.placeholder ~slot:0 ~addrspace:Private [ ctx.stack_size ]
        Dtype.Uint8;
    ]

(* Integers of fewer than 32 bits *)

let rec is_extended x =
  let w = Selection.bits (Ops.dtype x) in
  let clears s =
    match Selection.literal s with
    | Some v -> Int64.equal (Int64.shift_right_logical v w) 0L
    | None -> is_extended s
  in
  match (Ops.op x, Ops.src x) with
  | _ when w >= 32 -> true
  | Op.Load, [ at ] -> not (Selection.is_register at || Selection.is_bool x)
  | Op.Shr, _ -> true
  | Op.Cast, [ y ] -> Selection.is_bool y
  | Op.Where, [ _; a; b ] -> clears a && clears b
  | Op.And, sides when not (Selection.signed (Ops.dtype x)) ->
      List.exists clears sides
  | _ -> false

(* Lanes *)

let place x =
  let w = Selection.bits (Ops.dtype x) in
  match Lanes.lane_of x with
  | Some (v, k) when w < 32 -> (Isa.part v (k * w / 32), k * w mod 32 / 8)
  | _ -> (x, 0)

let ones n = Int64.pred (Int64.shift_left 1L n)

type field = { word : Ops.t; left : int; mask : int64 }

let own_field x =
  let w = Selection.bits (Ops.dtype x) in
  let word, byte = place x in
  { word; left = -8 * byte; mask = ones w }

let rec field ~opens x =
  let dt = Ops.dtype x in
  let w = Selection.bits dt in
  let of_ y = if opens y then field ~opens y else own_field y in
  let within f mask = { f with mask = Int64.logand mask (ones w) } in
  let moved left y =
    let f = of_ y in
    let mask =
      if left < 0 then Int64.shift_right f.mask (-left)
      else Int64.shift_left f.mask left
    in
    within { f with left = f.left + left } mask
  in
  let keeps_bits y =
    let from = Ops.dtype y in
    Dtype.is_int from
    && Selection.bits from <= 32
    && (w <= Selection.bits from || not (Selection.signed from))
  in
  let constant = Option.bind (List.nth_opt (Ops.src x) 1) Selection.literal in
  match (Ops.op x, Ops.src x, Option.map Int64.to_int constant) with
  | Op.And, y :: _, Some mask ->
      let f = of_ y in
      within f (Int64.logand f.mask (Int64.of_int mask))
  | Op.Shl, y :: _, Some n when 0 <= n && n < w -> moved n y
  | Op.Shr, y :: _, Some n when 0 <= n && n < w && not (Selection.signed dt) ->
      moved (-n) y
  | Op.Cast, [ y ], _ when keeps_bits y -> moved 0 y
  | _ -> own_field x

(* The register of [bytes], two or four, each a register and a place in it. *)
let rec word ~pick bytes =
  let add rs (r, _) = if List.memq r rs then rs else rs @ [ r ] in
  let places = List.map snd bytes in
  match List.fold_left add [] bytes with
  | [ r ] when places = List.init (List.length bytes) Fun.id -> r
  | [ r ] -> pick r places r
  | [ low; high ] ->
      let place (r, k) = if r == low then k else 4 + k in
      pick low (List.map place bytes) high
  | _ ->
      let half n = word ~pick (List.take 2 (List.drop n bytes)) in
      pick (half 0) [ 0; 1; 4; 5 ] (half 2)

let words ~pick w xs =
  let bytes (r, k) = List.init (w / 8) (fun i -> (r, k + i)) in
  let rec filled = function
    | [] -> []
    | bytes -> word ~pick (List.take 4 bytes) :: filled (List.drop 4 bytes)
  in
  if w >= 32 then List.map fst xs
  else if List.length xs mod 2 = 1 then
    invalid_arg "an odd number of lanes fills no register"
  else filled (List.concat_map bytes xs)

(* Floats that no instruction computes *)

let pm_held_floats dts =
  let open Ops in
  let negated =
    Pattern_matcher.rule (Upat.op ~dtype:dts ~name:"u" Op.Neg) (fun m ->
        Some (Selection.negate_bits (m "u")))
  in
  (* An infinity stays one where [dt] has it. AMD's instructions for this and
     NVIDIA's saturate. *)
  let narrowed dt =
    Pattern_matcher.rule
      (Upat.op ~dtype:[ dt ]
         ~src:[ Upat.var ~dtype:[ Dtype.Float32 ] "x" ]
         Op.Cast)
      (fun m ->
        let bits = bitcast (m "x") Dtype.Uint32 in
        Some (bitcast (Decomp_dtype.f2f bits Dtype.Float32 dt) dt))
  in
  let small = List.filter (fun dt -> Dtype.itemsize dt = 1) dts in
  Pattern_matcher.concat
    [
      Pattern_matcher.v (fun () -> negated :: List.map narrowed small);
      Decomp_dtype.create_non_native_float_pats dts;
    ]

(* Integers of 64 bits *)

let narrower x =
  match (Ops.op x, Ops.src x) with
  | Op.Cast, [ y ]
    when Dtype.is_int (Ops.dtype x)
         && Dtype.itemsize (Ops.dtype x) = 8
         && Dtype.is_int (Ops.dtype y)
         && Dtype.itemsize (Ops.dtype y) <= 4 ->
      Some y
  | _ -> None

let decided op v ~constant ~other =
  match (op, v) with
  | (Op.Or | Op.Xor), 0L | Op.And, -1L -> Some other
  | Op.And, 0L | Op.Or, -1L -> Some constant
  | _ -> None

let factors a b =
  let of_sign is_signed =
    let dt = if is_signed then Dtype.Int32 else Uint32 in
    let factor x =
      match (Selection.literal x, narrower x) with
      | Some v, _ ->
          let whole =
            if is_signed then Int64.of_int32 (Int64.to_int32 v)
            else Int64.logand v 0xffff_ffffL
          in
          if Int64.equal v whole then
            Some (Ops.cconst dt (`Int (Bigint.of_int64 v)))
          else None
      | None, Some y
        when Selection.signed (Ops.dtype y) = is_signed || Selection.fits 31 y
        ->
          Some y
      | None, _ -> None
    in
    match (factor a, factor b) with
    | Some a, Some b -> Some (is_signed, a, b)
    | _ -> None
  in
  match of_sign true with Some _ as f -> f | None -> of_sign false
