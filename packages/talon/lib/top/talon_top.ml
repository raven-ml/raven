(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The toplevel lets loaded code call Toploop and Topprinters but not Longident
   or Location, so the identifier is built as data. *)
let noloc txt =
  let loc =
    {
      Location.loc_start = Lexing.dummy_pos;
      loc_end = Lexing.dummy_pos;
      loc_ghost = true;
    }
  in
  { Location.txt; loc }

(* [path [ "M"; "N" ] "f"] is [M.N.f]. *)
let path ms f =
  let ldot l s = Longident.Ldot (noloc l, noloc s) in
  match ms with
  | [] -> Longident.Lident f
  | m :: ms -> ldot (List.fold_left ldot (Longident.Lident m) ms) f

(* What [#install_printer M.f] does, with its error as a result: the directive
   prints the error and reports success. *)
let install_printer ms f =
  let env = !Toploop.toplevel_env in
  match Topprinters.install Toploop.eval_value_path env (path ms f) with
  | Ok () -> ()
  | Error e ->
      let why = Format.asprintf "%a" Topprinters.report_error e in
      Printf.ksprintf failwith "talon.top: cannot install the printer %s.%s: %s"
        (String.concat "." ms) f (String.trim why)

(* What [#install_observer M.f] does, where the toplevel has it: a notebook's
   runner does, and the ocaml toplevel and utop do not. *)
let install_if_present directive m f =
  match Toploop.get_directive directive with
  | Some (Directive_ident install) -> install (path [ m ] f)
  | _ -> ()

(* A read may count a column's nulls and keep the count in the column: that
   changes its representation and nothing a use of it gives. *)
let observe (_ : Talon.t) = 0
let observe_column (_ : Talon.Column.t) = 0

let () =
  install_printer [ "Talon" ] "pp";
  install_printer [ "Talon"; "Query" ] "pp";
  install_if_present "install_observer" "Talon_top" "observe";
  install_if_present "install_observer" "Talon_top" "observe_column"
