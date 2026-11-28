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

(* [names] are the earlier roots whose first visits a root reached. [kept] are
   the values the walk gave observers, in walk order, held weakly so that a
   fingerprint keeps no device memory alive. *)
type fingerprint = { reading : reading; names : int list }

and reading =
  | Gone
  | Opaque
  | Hash of { h1 : int; h2 : int; observed : int list; kept : Obj.t Weak.t }

let representation = Repr

(* Observers *)

let observers : (Path.t * (Obj.t -> int)) array ref = ref [||]
let observe l = observers := Array.of_list l

let observer env p =
  let p = Env.normalize_type_path None env p in
  Array.find_index (fun (q, _) -> Path.same p q) !observers

let lists : (Path.t * (unit -> Obj.t list)) list ref = ref []
let instances l = lists := l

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

(* A private abbreviation is expanded too: its values are those of the type it
   abbreviates, as [Nx.Rng.key] is an array. *)
and type_shape env ~inside visiting ty =
  match get_desc (Ctype.expand_head_opt env ty) with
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

let some = function Skip -> None | shape -> Some shape
let shape env ty = some (shape_of env ~inside:false [] ty)

(* A module is a block with a field for each component of its signature that has
   a value at run time, in order, as [Types.bound_value_identifiers] counts
   them. A field is bound once, as a name is, so a value there is read by its
   type, which the environment gives under [p]'s path; an extension constructor
   never changes. A functor is a closure, and a module of an abstract module
   type is read by representation. *)
let rec module_shape_of env p =
  match Env.scrape_alias env (Env.find_module p env).md_type with
  | exception Not_found -> Repr
  | Mty_signature sg ->
      let field item =
        let here = Path.Pdot (p, Ident.name (signature_item_id item)) in
        match item with
        | _ when bound_value_identifiers [ item ] = [] -> None
        | Sig_value _ -> (
            match Env.find_value here env with
            | vd -> Some (shape_of env ~inside:false [] vd.val_type)
            | exception Not_found -> Some Repr)
        | Sig_module _ -> Some (module_shape_of env here)
        | Sig_typext _ -> Some Skip
        | _ -> Some Repr
      in
      let fields = Array.of_list (List.filter_map field sg) in
      if Array.for_all is_skip fields then Skip else Fields [| fields |]
  | Mty_ident _ | Mty_functor _ | Mty_alias _ -> Repr

let module_shape env p = some (module_shape_of env p)

(* Fingerprints *)

external walk :
  Obj.t array ->
  shape array ->
  Obj.t array ->
  Obj.t array ->
  int array * Obj.t array * int array = "quill_walk"

let channels = [| Obj.repr stdin; Obj.repr stdout; Obj.repr stderr |]

(* The walk reads the heap while no other domain runs, which it checks once the
   minor heap is empty: such a domain could run OCaml code and move a block
   under it. A joined domain no longer counts: [Domain.join] returns once the
   runtime has counted the domain's end. *)
let alone () = Domain.count () = 1

(* [listed ()] are the instances that exist now, each followed by its observer's
   shape, as walk_stubs.c reads them. A list that raises lists nothing: its
   values are read by representation. Filled after creation, so that a float
   instance never makes a float array. *)
let listed () =
  let of_list (p, list) =
    match Array.find_index (fun (q, _) -> Path.same p q) !observers with
    | None -> []
    | Some i -> (
        let shape = Obj.repr (Observe i) in
        match list () with
        | vs -> List.concat_map (fun v -> [ v; shape ]) vs
        | exception _ -> [])
  in
  let all = List.concat_map of_list !lists in
  let a = Array.make (List.length all) (Obj.repr 0) in
  List.iteri (fun i v -> a.(i) <- v) all;
  a

let fingerprints roots =
  let instances = listed () in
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
  let ints, observed, named = walk values shapes channels instances in
  let seen = Array.make n [] in
  let given = Array.make n [] in
  let failed = Array.make n false in
  for k = (Array.length observed / 3) - 1 downto 0 do
    let root : int = Obj.obj observed.(3 * k) in
    let i : int = Obj.obj observed.((3 * k) + 1) in
    let v = observed.((3 * k) + 2) in
    given.(root) <- v :: given.(root);
    match (snd !observers.(i)) v with
    | x -> seen.(root) <- x :: seen.(root)
    | exception _ -> failed.(root) <- true
  done;
  let names = Array.make n [] in
  for k = (Array.length named / 2) - 1 downto 0 do
    let root = named.(2 * k) in
    names.(root) <- named.((2 * k) + 1) :: names.(root)
  done;
  let kept vs =
    let w = Weak.create (List.length vs) in
    List.iteri (fun j v -> Weak.set w j (Some v)) vs;
    w
  in
  Array.mapi
    (fun i (v, _) ->
      let reading =
        if Option.is_none v then Gone
        else if ints.((3 * i) + 2) <> 0 || failed.(i) then Opaque
        else
          Hash
            {
              h1 = ints.(3 * i);
              h2 = ints.((3 * i) + 1);
              observed = seen.(i);
              kept = kept given.(i);
            }
      in
      { reading; names = names.(i) })
    roots

let opaque f = match f.reading with Opaque -> true | Gone | Hash _ -> false
let names f = f.names

(* [same ~was now] holds when [now] holds the values [was] held, each where it
   was. A value [was] no longer holds was collected: another may now be where it
   was. *)
let same ~was now =
  let n = Weak.length was in
  let rec from j =
    j = n
    ||
    match (Weak.get was j, Weak.get now j) with
    | Some a, Some b when a == b -> from (j + 1)
    | _ -> false
  in
  n = Weak.length now && from 0

let unchanged ~was now =
  match (was.reading, now.reading) with
  | _, Gone -> true
  | Opaque, _ | _, Opaque -> false
  | Gone, Hash _ -> false
  | Hash a, Hash b ->
      a.h1 = b.h1 && a.h2 = b.h2 && a.observed = b.observed
      && same ~was:a.kept b.kept
