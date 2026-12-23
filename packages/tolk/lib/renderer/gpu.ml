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

let code_for_op =
  let is_made (o, _) = Op.(List.mem o [ Truncdiv; Truncmod; Fdiv; Sqrt ]) in
  List.filter (Fun.negate is_made) Lines.code_for_op

(* Seeds *)

type seed = Reciprocal | Reciprocal_sqrt

let reciprocal = "reciprocal"
let reciprocal_sqrt = "reciprocal sqrt"

let seeds =
  let named name x = Ops.ins ~dtype:(Ops.dtype x) x name [] in
  {
    Renderer.reciprocal = named reciprocal;
    reciprocal_sqrt = named reciprocal_sqrt;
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

let bytes space lines =
  List.filter (is_in space) lines
  |> List.fold_left (fun bytes u -> bytes + bytes_of u) 0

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

(* Lanes *)

let words ~pair w xs =
  let rec pairs w = function
    | a :: b :: rest -> pair w a b :: pairs w rest
    | xs -> xs
  in
  let rec filled w xs = if w >= 32 then xs else filled (2 * w) (pairs w xs) in
  if w < 32 && List.length xs mod 2 = 1 then
    invalid_arg "an odd number of lanes fills no register";
  filled w xs

(* Integers of 64 bits *)

let narrower x =
  match (Ops.op x, Ops.src x) with
  | Op.Cast, [ y ]
    when Dtype.is_int (Ops.dtype x)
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

(* Comparisons *)

let less = 1
let equal = 2
let greater = 4
let unordered = 8

type comparison = { dt : Dtype.t; a : Ops.t; b : Ops.t; holds : int }

let rec comparison u =
  let any dt =
    less + equal + greater + if Dtype.is_float dt then unordered else 0
  in
  match (Selection.at_most u, Selection.inverted u) with
  | Some (a, b), _ ->
      let dt = Selection.compared (Ops.nth u 0) in
      Some { dt; a; b; holds = less + equal }
  | None, Some x ->
      let opposite c = { c with holds = any c.dt - c.holds } in
      Option.map opposite (comparison x)
  | None, None when Selection.compares u ->
      let dt = Selection.compared u in
      let holds =
        match Ops.op u with
        | Op.Cmplt -> less
        | Op.Cmpeq -> equal
        | _ -> any dt - equal
      in
      if Dtype.is_bool dt then None
      else Some { dt; a = Ops.nth u 0; b = Ops.nth u 1; holds }
  | None, None -> None
