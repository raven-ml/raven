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
      Printf.ksprintf failwith "nx.top: cannot install the printer %s.%s: %s" m
        f (String.trim why)

(* What [#install_observer M.f] and [#install_wait M.f] do, where the toplevel
   has them: a notebook's runner does, and the ocaml toplevel and utop do
   not. *)
let install_if_present directive m f =
  match Toploop.get_directive directive with
  | Some (Directive_ident install) -> install (path m f)
  | _ -> ()

let observe x = match Nx.Prim.dead x with None -> 0 | Some _ -> 1

(* A set's devices are fixed at its mint: its state is theirs. Each device's
   count of changes only grows, so their sum grows whenever one changes. *)
let observe_devices s =
  List.fold_left (fun n d -> n + Rig.changes d) 0 (Nx.Devices.to_list s)

let wait = Nx.wait_checks

let () =
  install_printer "Nx" "pp";
  install_if_present "install_observer" "Nx_top" "observe";
  install_if_present "install_observer" "Nx_top" "observe_devices";
  install_if_present "install_wait" "Nx_top" "wait"
