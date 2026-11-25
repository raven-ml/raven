(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The toplevel lets loaded code call Toploop but not Longident or Location, so
   the identifier is built as data. *)
let noloc txt =
  let loc =
    {
      Location.loc_start = Lexing.dummy_pos;
      loc_end = Lexing.dummy_pos;
      loc_ghost = true;
    }
  in
  { Location.txt; loc }

let path m f = Longident.Ldot (noloc (Longident.Lident m), noloc f)

(* What [#install_observer M.f] does, where the toplevel has it: a notebook's
   runner does, and the ocaml toplevel and utop do not. *)
let install_if_present directive m f =
  match Toploop.get_directive directive with
  | Some (Directive_ident install) -> install (path m f)
  | _ -> ()

(* A read may count a column's nulls and keep the count in the column: that
   changes its representation and nothing a use of it gives. *)
let observe (_ : Talon.t) = 0
let observe_column (_ : Talon.Column.t) = 0

let () =
  install_if_present "install_observer" "Talon_top" "observe";
  install_if_present "install_observer" "Talon_top" "observe_column"
