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

let path m f = Longident.Ldot (noloc (Longident.Lident m), noloc f)

(* What [#install_printer M.f] does, with its error as a result: the directive
   prints the error and reports success. *)
let install_printer m f =
  let env = !Toploop.toplevel_env in
  match Topprinters.install Toploop.eval_value_path env (path m f) with
  | Ok () -> ()
  | Error e ->
      let why = Format.asprintf "%a" Topprinters.report_error e in
      Printf.ksprintf failwith "hugin.top: cannot install the printer %s.%s: %s"
        m f (String.trim why)

(* The ocaml toplevel marks tags on the formatter of answers, and prints one it
   does not know as [<tag>]: Hugin.pp's tag holds the SVG document. A notebook's
   runner, the toplevel that has [#install_observer], takes the tag as a
   display.

   No observer: a figure holds closures, which can reach the caller's mutable
   state, and the tensors its channels read, which can end, so no function of
   the figure changes exactly when its drawing does. The runner reads a figure
   by its representation, where no type says a tensor is one, and each tensor
   reaches its device, whose lock and handle are custom blocks the walk cannot
   read: the figure counts as changed at every restore. *)
let () =
  match Toploop.get_directive "install_observer" with
  | Some _ -> install_printer "Hugin" "pp"
  | None -> install_printer "Hugin" "pp_summary"
