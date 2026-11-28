(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Parsetree

(* A long identifier of a value, a module or a class has a runtime head of its
   own; any other one reads only the module that qualifies it. *)
type name =
  | Value of Longident.t
  | Module of Longident.t
  | Class of Longident.t

let qualifier = function
  | Longident.Ldot (m, _) -> [ Module m.txt ]
  | Lident _ | Lapply _ -> []

let names_of_phrase phrase =
  let acc = ref [] in
  let add n = acc := n :: !acc in
  let other (lid : Longident.t Location.loc) =
    List.iter add (qualifier lid.txt)
  in
  let open Ast_iterator in
  let expr it e =
    (match e.pexp_desc with
    | Pexp_ident l -> add (Value l.txt)
    | Pexp_construct (l, _) | Pexp_field (_, l) | Pexp_setfield (_, l, _) ->
        other l
    | Pexp_record (fields, _) -> List.iter (fun (l, _) -> other l) fields
    | Pexp_new l -> add (Class l.txt)
    | Pexp_letop { let_; ands; _ } ->
        List.iter (fun b -> add (Value (Lident b.pbop_op.txt))) (let_ :: ands)
    | _ -> ());
    default_iterator.expr it e
  in
  let pat it p =
    (match p.ppat_desc with
    | Ppat_construct (l, _) | Ppat_type l -> other l
    | Ppat_record (fields, _) -> List.iter (fun (l, _) -> other l) fields
    | Ppat_open (l, _) -> add (Module l.txt)
    | _ -> ());
    default_iterator.pat it p
  in
  let typ it t =
    (match t.ptyp_desc with
    | Ptyp_constr (l, _) | Ptyp_class (l, _) -> other l
    | Ptyp_package { ppt_path = l; _ } -> other l
    | Ptyp_open (l, _) -> add (Module l.txt)
    | _ -> ());
    default_iterator.typ it t
  in
  let module_expr it m =
    (match m.pmod_desc with Pmod_ident l -> add (Module l.txt) | _ -> ());
    default_iterator.module_expr it m
  in
  let module_type it m =
    (match m.pmty_desc with
    | Pmty_ident l -> other l
    | Pmty_alias l -> add (Module l.txt)
    | _ -> ());
    default_iterator.module_type it m
  in
  let class_expr it c =
    (match c.pcl_desc with Pcl_constr (l, _) -> add (Class l.txt) | _ -> ());
    default_iterator.class_expr it c
  in
  let class_type it c =
    (match c.pcty_desc with Pcty_constr (l, _) -> other l | _ -> ());
    default_iterator.class_type it c
  in
  let extension_constructor it c =
    (match c.pext_kind with Pext_rebind l -> other l | _ -> ());
    default_iterator.extension_constructor it c
  in
  let open_description it (o : open_description) =
    add (Module o.popen_expr.txt);
    default_iterator.open_description it o
  in
  let it =
    {
      default_iterator with
      expr;
      pat;
      typ;
      module_expr;
      module_type;
      class_expr;
      class_type;
      extension_constructor;
      open_description;
    }
  in
  (match phrase with
  | Ptop_def items -> it.structure it items
  | Ptop_dir { pdir_arg = Some { pdira_desc = Pdir_ident l; _ }; _ } ->
      add (Value l);
      add (Module l)
  | Ptop_dir _ -> ());
  !acc

(* [head env name] is the toplevel identifier [name] starts from in [env]. *)
let head env name =
  let path =
    match name with
    | Value l -> fst (Env.find_value_by_name l env)
    | Module l -> fst (Env.find_module_by_name l env)
    | Class l -> fst (Env.find_class_by_name l env)
  in
  let id = Path.head path in
  if Ident.global id then None else Some id

let of_phrase env phrase =
  List.filter_map
    (fun name -> try head env name with Not_found -> None)
    (names_of_phrase phrase)

let of_source env source =
  (* The parser's warnings belong to the run of the cell, not to its reads. *)
  let warnings = !Location.formatter_for_warnings in
  Location.formatter_for_warnings :=
    Format.make_formatter (fun _ _ _ -> ()) ignore;
  let phrases =
    Fun.protect
      ~finally:(fun () -> Location.formatter_for_warnings := warnings)
      (fun () ->
        try !Toploop.parse_use_file (Lexing.from_string source) with _ -> [])
  in
  List.concat_map (of_phrase env) phrases
