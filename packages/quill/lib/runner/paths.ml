(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Outcometree

(* Public names *)

(* [aliases env p lib m] holds when module [p] is, through its aliases, the
   sibling that dune names [Lib__.M] or [Lib__M], as the compiler's own rewrite
   of [Lib__M] checks. *)
let rec aliases env p lib m =
  match Env.find_module p env with
  | { md_type = Mty_alias q; _ } ->
      let name = Path.name q in
      name = lib ^ "__." ^ m || name = lib ^ "__" ^ m || aliases env q lib m
  | _ -> false
  | exception Not_found -> false

(* The lookup can load [Lib]'s interface, which a restore keeps loaded, as it
   keeps a cell's own loads. Printing with real paths reads the loaded set only
   for spelling hints, so answers stay a fresh run's. *)
let is_public env lib m =
  let lid =
    Longident.(Ldot (Location.mknoloc (Lident lib), Location.mknoloc m))
  in
  match Env.find_module_by_name lid env with
  | p, _ -> aliases env p lib m
  | exception Not_found -> false

let double_underscore s =
  let rec find i =
    if i + 1 >= String.length s then None
    else if s.[i] = '_' && s.[i + 1] = '_' then Some i
    else find (i + 1)
  in
  find 0

(* [public env names] is [Some (Lib :: M :: rest)] for [Lib__ :: M :: rest] or
   [Lib__M :: rest] when the cell's [Lib.M] is that sibling. *)
let public env = function
  | [] -> None
  | first :: rest -> (
      match double_underscore first with
      | None | Some 0 -> None
      | Some i -> (
          let lib = String.sub first 0 i in
          let tail = String.sub first (i + 2) (String.length first - i - 2) in
          let m, rest =
            match (tail, rest) with
            | "", m :: rest -> (m, rest)
            | "", [] -> ("", [])
            | tail, rest -> (String.capitalize_ascii tail, rest)
          in
          match m with
          | "" -> None
          | m when is_public env lib m -> Some (lib :: m :: rest)
          | _ -> None))

(* Identifiers *)

(* The names of a dotted identifier, the outermost first. A name the toplevel
   read from a runtime value, as an exception's [Lib__M.E], holds the dots. *)
let rec names = function
  | Oide_ident { printed_name } -> Some (String.split_on_char '.' printed_name)
  | Oide_dot (id, s) -> Option.map (fun ns -> ns @ [ s ]) (names id)
  | Oide_apply _ -> None

let of_names = function
  | [] -> invalid_arg "Paths.of_names"
  | first :: rest ->
      List.fold_left
        (fun id s -> Oide_dot (id, s))
        (Oide_ident { printed_name = first })
        rest

let rec ident env id =
  match Option.bind (names id) (public env) with
  | Some ns -> of_names ns
  | None -> (
      match id with
      | Oide_dot (id, s) -> Oide_dot (ident env id, s)
      | Oide_apply (a, b) -> Oide_apply (ident env a, ident env b)
      | Oide_ident _ -> id)

(* A type's name in an extension, [Lib__.M.t] in [type Lib__.M.t += C]. *)
let type_name env s =
  match public env (String.split_on_char '.' s) with
  | Some ns -> String.concat "." ns
  | None -> s

(* Types *)

let rec out_type env ty =
  let ty' = out_type env in
  match ty with
  | Otyp_alias a -> Otyp_alias { a with aliased = ty' a.aliased }
  | Otyp_arrow (l, a, b) -> Otyp_arrow (l, ty' a, ty' b)
  | Otyp_class (id, tys) -> Otyp_class (ident env id, List.map ty' tys)
  | Otyp_constr (id, tys) -> Otyp_constr (ident env id, List.map ty' tys)
  | Otyp_manifest (a, b) -> Otyp_manifest (ty' a, ty' b)
  | Otyp_object { fields; row } ->
      let row = match row with Orow_open r -> Orow_open (ty' r) | r -> r in
      Otyp_object { fields = List.map (fun (n, f) -> (n, ty' f)) fields; row }
  | Otyp_record labels ->
      Otyp_record
        (List.map (fun l -> { l with olab_type = ty' l.olab_type }) labels)
  | Otyp_sum cs -> Otyp_sum (List.map (constructor env) cs)
  | Otyp_tuple tys -> Otyp_tuple (List.map (fun (l, e) -> (l, ty' e)) tys)
  | Otyp_variant (Ovar_fields fields, closed, tags) ->
      let field (n, b, tys) = (n, b, List.map ty' tys) in
      Otyp_variant (Ovar_fields (List.map field fields), closed, tags)
  | Otyp_variant (Ovar_typ v, closed, tags) ->
      Otyp_variant (Ovar_typ (ty' v), closed, tags)
  | Otyp_poly (vars, body) -> Otyp_poly (vars, ty' body)
  | Otyp_module p -> Otyp_module (package env p)
  | Otyp_attribute (body, a) -> Otyp_attribute (ty' body, a)
  | Otyp_functor (l, id, p, body) ->
      Otyp_functor (l, id, package env p, ty' body)
  | (Otyp_abstract | Otyp_open | Otyp_stuff _ | Otyp_var _ | Otyp_external _) as
    ty ->
      ty

and constructor env c =
  {
    c with
    ocstr_args = List.map (out_type env) c.ocstr_args;
    ocstr_return_type = Option.map (out_type env) c.ocstr_return_type;
  }

and package env p =
  {
    opack_path = ident env p.opack_path;
    opack_constraints =
      List.map (fun (n, ty) -> (n, out_type env ty)) p.opack_constraints;
  }

(* Values *)

let rec out_value env v =
  let v' = out_value env in
  match v with
  | Oval_array (vs, m) -> Oval_array (List.map v' vs, m)
  | Oval_constr (id, vs) -> Oval_constr (ident env id, List.map v' vs)
  | Oval_list vs -> Oval_list (List.map v' vs)
  | Oval_record fields ->
      Oval_record (List.map (fun (id, f) -> (ident env id, v' f)) fields)
  | Oval_tuple vs -> Oval_tuple (List.map (fun (l, e) -> (l, v' e)) vs)
  | Oval_variant (tag, arg) -> Oval_variant (tag, Option.map v' arg)
  | Oval_lazy l -> Oval_lazy (v' l)
  | ( Oval_char _ | Oval_ellipsis | Oval_float _ | Oval_int _ | Oval_int32 _
    | Oval_int64 _ | Oval_nativeint _ | Oval_printer _ | Oval_string _
    | Oval_stuff _ | Oval_floatarray _ ) as v ->
      v

(* Signatures *)

let rec class_type env = function
  | Octy_constr (id, tys) ->
      Octy_constr (ident env id, List.map (out_type env) tys)
  | Octy_arrow (l, ty, c) -> Octy_arrow (l, out_type env ty, class_type env c)
  | Octy_signature (self, items) ->
      Octy_signature
        (Option.map (out_type env) self, List.map (class_item env) items)

and class_item env = function
  | Ocsg_constraint (a, b) -> Ocsg_constraint (out_type env a, out_type env b)
  | Ocsg_method (n, p, v, ty) -> Ocsg_method (n, p, v, out_type env ty)
  | Ocsg_value (n, m, v, ty) -> Ocsg_value (n, m, v, out_type env ty)

let type_extension env e =
  {
    e with
    otyext_name = type_name env e.otyext_name;
    otyext_constructors = List.map (constructor env) e.otyext_constructors;
  }

let rec module_type env = function
  | Omty_functor (arg, res) ->
      let arg = Option.map (fun (n, m) -> (n, module_type env m)) arg in
      Omty_functor (arg, module_type env res)
  | Omty_signature items -> Omty_signature (List.map (sig_item env) items)
  | Omty_ident id -> Omty_ident (ident env id)
  | Omty_alias id -> Omty_alias (ident env id)
  | Omty_abstract -> Omty_abstract

and sig_item env = function
  | Osig_class (b, n, ps, c, r) -> Osig_class (b, n, ps, class_type env c, r)
  | Osig_class_type (b, n, ps, c, r) ->
      Osig_class_type (b, n, ps, class_type env c, r)
  | Osig_typext (e, status) ->
      let e =
        {
          e with
          oext_type_name = type_name env e.oext_type_name;
          oext_args = List.map (out_type env) e.oext_args;
          oext_ret_type = Option.map (out_type env) e.oext_ret_type;
        }
      in
      Osig_typext (e, status)
  | Osig_modtype (n, m) -> Osig_modtype (n, module_type env m)
  | Osig_module (n, m, r) -> Osig_module (n, module_type env m, r)
  | Osig_type (d, r) ->
      let pair (a, b) = (out_type env a, out_type env b) in
      Osig_type
        ( {
            d with
            otype_type = out_type env d.otype_type;
            otype_constraints = List.map pair d.otype_constraints;
          },
          r )
  | Osig_value v -> Osig_value { v with oval_type = out_type env v.oval_type }
  | Osig_ellipsis -> Osig_ellipsis

(* Printers *)

(* The environment is the toplevel's as it prints, which a checkpoint saves and
   a restore brings back, so a restored session prints a fresh run's paths. *)
let hook printer map =
  let default = !printer in
  printer := fun ppf x -> default ppf (map !Toploop.toplevel_env x)

let label env l = { l with olab_type = out_type env l.olab_type }

let install () =
  hook Oprint.out_ident ident;
  hook Oprint.out_type out_type;
  hook Oprint.out_type_args (fun env -> List.map (out_type env));
  hook Oprint.out_label label;
  hook Oprint.out_constr constructor;
  hook Oprint.out_value out_value;
  hook Oprint.out_class_type class_type;
  hook Oprint.out_module_type module_type;
  hook Oprint.out_type_extension type_extension;
  hook Oprint.out_sig_item sig_item;
  hook Oprint.out_signature (fun env -> List.map (sig_item env))
