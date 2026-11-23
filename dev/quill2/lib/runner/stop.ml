(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let missed = ref false

let check () =
  if !missed then begin
    missed := false;
    raise Sys.Break
  end

let miss () = missed := true
let clear () = missed := false

(* The name dune gives this module of the library quill_runner. *)
let unit_name = "Quill_runner__Stop"

let call =
  let open Ast_helper in
  let loc = Location.none in
  let id txt = { Location.txt; loc } in
  let check = Longident.Ldot (id (Longident.Lident unit_name), id "check") in
  Exp.apply ~loc
    (Exp.ident ~loc (id check))
    [ (Nolabel, Exp.construct ~loc (id (Longident.Lident "()")) None) ]

let before (e : Parsetree.expression) =
  let loc = { e.pexp_loc with loc_ghost = true } in
  Ast_helper.Exp.sequence ~loc call e

(* The toplevel answers with a value only for a phrase that is one expression or
   one [let _ = e], so for those the check goes inside the expression, whose
   type and generality [check (); e] keeps. Any other phrase gets it as a first
   item. *)
let checked (items : Parsetree.structure) =
  let open Parsetree in
  match items with
  | [ ({ pstr_desc = Pstr_eval (e, attrs); _ } as item) ] ->
      [ { item with pstr_desc = Pstr_eval (before e, attrs) } ]
  | [
   ({
      pstr_desc =
        Pstr_value
          ( Nonrecursive,
            [ ({ pvb_pat = { ppat_desc = Ppat_any; _ }; _ } as vb) ] );
      _;
    } as item);
  ] ->
      let vb = { vb with pvb_expr = before vb.pvb_expr } in
      [ { item with pstr_desc = Pstr_value (Nonrecursive, [ vb ]) } ]
  | items ->
      let unit =
        { Location.txt = Longident.Lident "()"; loc = Location.none }
      in
      Ast_helper.Str.value Nonrecursive
        [ Ast_helper.Vb.mk (Ast_helper.Pat.construct unit None) call ]
      :: items

(* The interface of [check] alone: its position, first, is where the code of a
   cell finds it in this unit. *)
let cmi =
  lazy
    (let parsed =
       Parse.interface (Lexing.from_string "val check : unit -> unit")
     in
     let typed = Typemod.type_interface Env.initial parsed in
     {
       Cmi_format.cmi_name = unit_name;
       cmi_sign = typed.sig_type;
       cmi_crcs = [];
       cmi_flags = [];
     })

let install () =
  let load = !Persistent_env.Persistent_signature.load in
  Persistent_env.Persistent_signature.load :=
    fun ~allow_hidden ~unit_name:name ->
      if name <> unit_name then load ~allow_hidden ~unit_name:name
      else
        Some
          {
            Persistent_env.Persistent_signature.filename = unit_name ^ ".cmi";
            cmi = Lazy.force cmi;
            visibility = Load_path.Visible;
          }
