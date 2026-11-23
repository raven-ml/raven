(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Types

(* walk_stubs.c reads shapes: keep the constructors in this order. *)
type shape =
  | Skip
  | Repr
  | Observe of int (* The index of the observer. *)
  | Fields of shape array array (* A block's field shapes, by block tag. *)
  | Elements of shape (* An array's element shape. *)

type fingerprint =
  | Gone
  | Opaque
  | Hash of { h1 : int; h2 : int; observed : int list }

let representation = Repr

(* Observers *)

let observers : (Path.t * (Obj.t -> int)) array ref = ref [||]
let observe l = observers := Array.of_list l

let observer env p =
  let p = Env.normalize_type_path None env p in
  Array.find_index (fun (q, _) -> Path.same p q) !observers

(* Shapes *)

let immutable_predefs =
  Predef.
    [
      path_int;
      path_char;
      path_string;
      path_float;
      path_bool;
      path_unit;
      path_int32;
      path_int64;
      path_nativeint;
      path_extension_constructor;
    ]

(* How the values of a declared type are laid out, its parameters
   instantiated. *)
type layout =
  | Blocks of (bool * type_expr) list array
    (* For each block tag, its fields: whether each is mutable, and its type. *)
  | Unboxed of type_expr (* The representation of the only field's. *)

(* [layout env p args] is the layout of [p args], or [None] when the walk reads
   it by representation: an abstract, extensible or GADT type, a float
   record. *)
let layout env p args =
  match Env.find_type p env with
  | exception Not_found -> None
  | decl -> (
      let apply ty = Ctype.apply env decl.type_params ty args in
      let fields lds =
        List.map
          (fun ld -> (ld.ld_mutable = Asttypes.Mutable, apply ld.ld_type))
          lds
      in
      let block cd =
        match cd.cd_args with
        | Cstr_tuple [] -> None
        | Cstr_tuple tys -> Some (List.map (fun ty -> (false, apply ty)) tys)
        | Cstr_record lds -> Some (fields lds)
      in
      try
        match decl.type_kind with
        | Type_record (lds, Record_regular) -> Some (Blocks [| fields lds |])
        | Type_record ([ ld ], Record_unboxed _) ->
            Some (Unboxed (apply ld.ld_type))
        | Type_variant
            ( [ { cd_args = Cstr_tuple [ ty ]; cd_res = None; _ } ],
              Variant_unboxed ) ->
            Some (Unboxed (apply ty))
        | Type_variant (cds, Variant_regular)
          when List.for_all (fun cd -> cd.cd_res = None) cds ->
            Some (Blocks (Array.of_list (List.filter_map block cds)))
        | _ -> None
      with Ctype.Cannot_apply -> None)

let same_args env a b =
  List.length a = List.length b && Ctype.is_equal env false a b

let is_skip = function Skip -> true | _ -> false

(* [shape_of env ~inside visiting ty] is how the walk reads a value of [ty], or
   [Skip] when no value of [ty] can change. [inside] holds below a mutable
   place, a mutable field or an array element: a write there replaces what is
   below it, so nothing below is skipped, and an immutable value is read for its
   contents.

   A declared type is read coinductively. Met again inside its own definition
   with the same arguments, it is the shape being built, a cycle through the
   field arrays, and counts as skipped: [int list] is skipped. Met with other
   arguments, as a non-regular type would give forever, it is read by
   representation. *)
let rec shape_of env ~inside visiting ty =
  match type_shape env ~inside visiting ty with
  | Skip when inside -> Repr
  | shape -> shape

and type_shape env ~inside visiting ty =
  match get_desc (Ctype.expand_head env ty) with
  | Tpoly (ty, []) -> type_shape env ~inside visiting ty
  | Ttuple tys ->
      let fields =
        Array.of_list
          (List.map (fun (_, t) -> shape_of env ~inside visiting t) tys)
      in
      if Array.for_all is_skip fields then Skip else Fields [| fields |]
  | Tconstr (p, [ a ], _) when Path.same p Predef.path_array ->
      Elements (shape_of env ~inside:true visiting a)
  | Tconstr (p, [ a ], _) when Path.same p Predef.path_iarray -> (
      match shape_of env ~inside visiting a with
      | Skip -> Skip
      | shape -> Elements shape)
  | Tconstr (p, args, _) -> constr_shape env ~inside visiting p args
  | _ -> Repr

and constr_shape env ~inside visiting p args =
  let same (q, inside', _, _) = Path.same p q && inside = inside' in
  match observer env p with
  | Some i -> Observe i
  | None when List.exists (Path.same p) immutable_predefs -> Skip
  | None -> (
      match List.find_opt same visiting with
      | Some (_, _, args', shape) when same_args env args args' -> shape
      | Some _ -> Repr
      | None -> (
          match layout env p args with
          | None -> Repr
          | Some (Unboxed ty) ->
              shape_of env ~inside ((p, inside, args, Repr) :: visiting) ty
          | Some (Blocks tags) ->
              let by_tag = Array.make (Array.length tags) [||] in
              let shape = Fields by_tag in
              let visiting = (p, inside, args, shape) :: visiting in
              let field (mut, ty) =
                shape_of env ~inside:(inside || mut) visiting ty
              in
              Array.iteri
                (fun i fields ->
                  by_tag.(i) <- Array.of_list (List.map field fields))
                tags;
              let skipped s = s == shape || is_skip s in
              if Array.for_all (Array.for_all skipped) by_tag then Skip
              else shape))

let shape env ty =
  match shape_of env ~inside:false [] ty with
  | Skip -> None
  | shape -> Some shape

(* Fingerprints *)

external walk :
  Obj.t array -> shape array -> Obj.t array -> int array * Obj.t array
  = "quill_walk"

let channels = [| Obj.repr stdin; Obj.repr stdout; Obj.repr stderr |]

(* Another domain may run OCaml code during the walk, and a block it allocated
   may move under it. *)
let spawned = ref false
let () = Domain.before_first_spawn (fun () -> spawned := true)
let alone () = not !spawned

let fingerprints roots =
  if !spawned then Array.map (fun _ -> Opaque) roots
  else
    let n = Array.length roots in
    (* Filled after creation, so that a float root never makes a float array. *)
    let values = Array.make n (Obj.repr 0) in
    let shapes = Array.make n Skip in
    Array.iteri
      (fun i (v, shape) ->
        Option.iter
          (fun v ->
            values.(i) <- v;
            shapes.(i) <- shape)
          v)
      roots;
    let ints, observed = walk values shapes channels in
    let seen = Array.make n [] in
    let failed = Array.make n false in
    for k = (Array.length observed / 3) - 1 downto 0 do
      let root : int = Obj.obj observed.(3 * k) in
      let i : int = Obj.obj observed.((3 * k) + 1) in
      match (snd !observers.(i)) observed.((3 * k) + 2) with
      | x -> seen.(root) <- x :: seen.(root)
      | exception _ -> failed.(root) <- true
    done;
    Array.mapi
      (fun i (v, _) ->
        if Option.is_none v then Gone
        else if ints.((3 * i) + 2) <> 0 || failed.(i) then Opaque
        else
          Hash
            { h1 = ints.(3 * i); h2 = ints.((3 * i) + 1); observed = seen.(i) })
      roots

let opaque = function Opaque -> true | Gone | Hash _ -> false

let unchanged ~was now =
  match (was, now) with
  | _, Gone -> true
  | Opaque, _ | _, Opaque -> false
  | Gone, Hash _ -> false
  | Hash a, Hash b -> a.h1 = b.h1 && a.h2 = b.h2 && a.observed = b.observed
