(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* interfaces EXE DIR...

   Prints an OCaml module whose value [v] holds the compiled interface of
   every unit the bytecode executable EXE was linked against, so a runner
   built with it types cells without reading a file.

   EXE records, in its CRCS section, the name and digest of each interface
   it imports. The tool looks for each one under the directories DIR..., and
   under each directory of OCAMLPATH, and takes the .cmi file whose digest is
   the one EXE records: a stale or foreign file of the same name is never
   taken. Since the digests are part of EXE's bytes, a build that depends on
   EXE reruns whenever one of these interfaces changes. *)

let fail fmt = Printf.ksprintf (fun s -> prerr_endline ("interfaces: " ^ s); exit 1) fmt

(* [imports exe] is the interfaces [exe] records, with their digests. *)
let imports exe =
  In_channel.with_open_bin exe @@ fun ic ->
  let toc = Bytesections.read_toc ic in
  let crcs : Misc.crcs = Bytesections.read_section_struct toc ic CRCS in
  List.filter_map (fun (name, crc) -> Option.map (fun c -> (name, c)) crc) crcs

(* [cmi_files dirs] maps each unit name to the .cmi files under [dirs]. *)
let cmi_files dirs =
  let files = Hashtbl.create 4096 in
  let rec walk dir =
    match Sys.readdir dir with
    | exception Sys_error _ -> ()
    | entries ->
        Array.iter
          (fun entry ->
            let path = Filename.concat dir entry in
            if Filename.check_suffix entry ".cmi" then
              let unit = String.capitalize_ascii (Filename.chop_suffix entry ".cmi") in
              Hashtbl.add files unit path
            else if Sys.is_directory path then walk path)
          entries
  in
  List.iter walk dirs;
  files

(* [own_crc cmi] is the digest of [cmi]'s interface, the first of its CRCs. *)
let own_crc (cmi : Cmi_format.cmi_infos) = List.assoc cmi.cmi_name cmi.cmi_crcs

let find files dirs (unit, crc) =
  let matches path =
    let cmi = Cmi_format.read_cmi path in
    if own_crc cmi = Some crc then Some cmi else None
  in
  match List.find_map matches (Hashtbl.find_all files unit) with
  | Some cmi -> (unit, cmi)
  | None ->
      fail "no interface of %s with the digest the executable records, under %s"
        unit (String.concat " " dirs)

let ocamlpath () =
  match Sys.getenv_opt "OCAMLPATH" with
  | None | Some "" -> []
  | Some path -> String.split_on_char (if Sys.win32 then ';' else ':') path

let () =
  match Array.to_list Sys.argv with
  | _ :: exe :: dirs ->
      let dirs = dirs @ ocamlpath () in
      let files = cmi_files dirs in
      let interfaces = List.map (find files dirs) (imports exe) in
      Printf.printf "(* Generated from %s. *)\n\nlet v = \"%s\"\n"
        (Filename.basename exe)
        (String.escaped (Marshal.to_string interfaces []))
  | _ -> fail "usage: interfaces EXE DIR..."
