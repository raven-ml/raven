(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let ( let* ) = Result.bind

(* State *)

(* Each list is in the order of installation, so that the walk's observer
   indices stay those of the shapes it made before. *)
type observer = { observed : Path.t; path : Path.t; observe : Obj.t -> int }
type wait = { path : Path.t; run : unit -> unit }
type state = { observers : observer list; waits : wait list }

let state = ref { observers = []; waits = [] }
let save () = !state

let restore s =
  state := s;
  Walk.observe (List.map (fun o -> (o.observed, o.observe)) s.observers)

let waits s = List.map (fun (w : wait) -> w.path) s.waits
let wait () = List.map (fun w -> w.run) !state.waits

(* Types *)

let name lid = String.concat "." (Longident.flatten lid)
let fail lid fmt = Printf.ksprintf (fun s -> Error (name lid ^ ": " ^ s)) fmt

(* A primitive has no value to read until it is applied. *)
let lookup env lid =
  match Env.find_value_by_name lid env with
  | exception Not_found -> Error (name lid ^ " is unbound")
  | _, { val_kind = Val_prim _; _ } ->
      Error (name lid ^ " is a primitive: name a function that calls it")
  | path, vd -> Ok (path, vd.val_type)

(* An arrow's argument is a [Tpoly] node, which a monomorphic one wraps with no
   variables. *)
let arrow env ty =
  let mono ty = match Types.get_desc ty with Tpoly (ty, []) -> ty | _ -> ty in
  match Types.get_desc (Ctype.expand_head env ty) with
  | Tarrow (Nolabel, arg, res, _) -> Some (mono arg, res)
  | _ -> None

let is env p ty =
  match Types.get_desc (Ctype.expand_head env ty) with
  | Tconstr (q, [], _) -> Path.same p q
  | _ -> false

let abstract env p =
  match Env.find_type p env with
  | { type_kind = Type_abstract _; type_manifest = None; _ } -> true
  | _ -> false
  | exception Not_found -> false

(* [generic args] holds when [args] are distinct type variables that every
   instance chooses. A weak variable is one type that a later phrase may fix. *)
let generic args =
  let ids = List.map Types.get_id args in
  let variable a = Btype.is_Tvar a && Types.get_level a = Btype.generic_level in
  List.for_all variable args
  && List.length (List.sort_uniq Int.compare ids) = List.length ids

(* Weak variables print as such, as ['_a]. *)
let type_text ty = Format.asprintf "%a" Printtyp.type_scheme ty

(* [unit -> unit], with its argument wrapped as the typechecker wraps one. *)
let unit_to_unit =
  let arg = Btype.newgenty (Tpoly (Predef.type_unit, [])) in
  Btype.newgenty (Tarrow (Nolabel, arg, Predef.type_unit, Types.commu_ok))

(* Directives *)

(* A directive checks the type of the value it names, then installs it once the
   value can be read: a [LIB.top] names its own values while its module
   initializes. The installation reads the value first, and installs nothing if
   that raises. *)

(* [check_observer env lid] checks that [lid] names an observer: a function of
   type [t -> int] for an abstract [t], polymorphic in [t]'s parameters, since
   the walk gives it every value of [t] it meets. A type has one observer:
   fingerprints taken with different ones do not compare. *)
let check_observer env lid =
  let* path, ty = lookup env lid in
  let* arg =
    match arrow env ty with
    | Some (arg, res) when is env Predef.path_int res -> Ok arg
    | _ ->
        fail lid "an observer has type t -> int, and this one has type %s"
          (type_text ty)
  in
  let* p, args =
    match Types.get_desc (Ctype.expand_head env arg) with
    | Tconstr (p, args, _) when abstract env p -> Ok (p, args)
    | _ ->
        fail lid
          "an observer has type t -> int for an abstract type t, and %s is not \
           abstract"
          (type_text arg)
  in
  if not (generic args) then
    fail lid
      "an observer takes every instance of its type, as 'a t -> int, and this \
       one takes %s"
      (type_text arg)
  else
    let observed = Env.normalize_type_path None env p in
    Ok
      (fun () ->
        match
          List.find_opt
            (fun o -> Path.same o.observed observed)
            !state.observers
        with
        | Some o when Path.same o.path path -> Ok ()
        | Some o ->
            fail lid "%s has the observer %s already" (Path.name observed)
              (Path.name o.path)
        | None ->
            let observe = Obj.obj (Toploop.eval_value_path env path) in
            let o = { observed; path; observe } in
            restore { !state with observers = !state.observers @ [ o ] };
            Ok ())

(* [returns env ty] is false when [ty]'s result is a variable that every
   instance chooses and its argument does not hold: such a function cannot
   return. *)
let returns env ty =
  match arrow env ty with
  | None -> true
  | Some (arg, res) ->
      let res = Ctype.expand_head env res in
      (not (generic [ res ]))
      || List.exists (Types.eq_type res) (Ctype.free_variables arg)

(* [check_wait env lid] checks that [lid] names a wait, a function that [unit ->
   unit] is an instance of and that can return. The check fixes the type's weak
   variables to [unit], so the type is printed first. A wait installed again is
   installed once. *)
let check_wait env lid =
  let* path, ty = lookup env lid in
  let text = type_text ty in
  if not (Ctype.is_moregeneral env ty unit_to_unit) then
    fail lid "a wait has type unit -> unit, and this one has type %s" text
  else if not (returns env ty) then
    fail lid "a wait returns, and one of type %s can only raise or never return"
      text
  else
    Ok
      (fun () ->
        if List.exists (fun (w : wait) -> Path.same w.path path) !state.waits
        then Ok ()
        else
          let run = Obj.obj (Toploop.eval_value_path env path) in
          state := { !state with waits = !state.waits @ [ { path; run } ] };
          Ok ())

let started = ref false

(* The directives run before [start], last first. *)
let pending = ref []

let install lid = function
  | Error e -> Error e
  | Ok installation -> (
      match installation () with
      | result -> result
      | exception exn -> fail lid "%s" (Printexc.to_string exn))

let directive dir check ~doc =
  let run lid =
    let checked = check !Toploop.toplevel_env lid in
    if not !started then pending := (lid, checked) :: !pending
    else
      match install lid checked with
      | Ok () -> ()
      | Error e -> raise (Location.Error (Location.error e))
  in
  Toploop.add_directive dir (Directive_ident run) { section = "Notebooks"; doc }

let () =
  directive "install_observer" check_observer
    ~doc:
      "Tell whether values of an abstract type t changed with a function of \
       type t -> int.";
  directive "install_wait" check_wait
    ~doc:"End every cell by calling a function of type unit -> unit."

let start () =
  started := true;
  let failure (lid, checked) =
    match install lid checked with Ok () -> None | Error e -> Some e
  in
  let failures = List.filter_map failure (List.rev !pending) in
  pending := [];
  failures
