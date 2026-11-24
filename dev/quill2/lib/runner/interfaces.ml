(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The digests are part of the environment program's bytes, so a build rule that
   depends on it reruns whenever one of these interfaces changes. *)

(* [tops] are the units of [units] that only the [LIB.top] libraries link. *)
type embedded = {
  units : (string * Cmi_format.cmi_infos) list;
  tops : string list;
  directories : string list;
}

let ( let* ) = Result.bind

(* Generating *)

(* [imports exe] is the interfaces [exe] records, with their digests. *)
let imports exe =
  In_channel.with_open_bin exe @@ fun ic ->
  let toc = Bytesections.read_toc ic in
  let crcs : Misc.crcs = Bytesections.read_section_struct toc ic CRCS in
  List.filter_map (fun (name, crc) -> Option.map (fun c -> (name, c)) crc) crcs

let load_path ~object_file ~root =
  let cmt =
    Cmt_format.read_cmt (Filename.remove_extension object_file ^ ".cmt")
  in
  let { Load_path.visible; hidden } = cmt.cmt_loadpath in
  let resolve dir =
    if Filename.is_relative dir then Filename.concat root dir else dir
  in
  List.map resolve (visible @ hidden)

(* [find dirs unit] is the first [.cmi] of [unit] in [dirs], under either of the
   names the compiler tries. *)
let find dirs unit =
  let names = [ String.uncapitalize_ascii unit ^ ".cmi"; unit ^ ".cmi" ] in
  List.find_map
    (fun dir ->
      List.find_map
        (fun name ->
          let path = Filename.concat dir name in
          if Sys.file_exists path then Some path else None)
        names)
    dirs

(* [own_crc cmi] is the digest of [cmi]'s interface, the first of its CRCs. *)
let own_crc (cmi : Cmi_format.cmi_infos) = List.assoc cmi.cmi_name cmi.cmi_crcs

let same_dir a b =
  match (Unix.stat a, Unix.stat b) with
  | a, b -> a.st_dev = b.st_dev && a.st_ino = b.st_ino
  | exception Unix.Unix_error _ -> false

(* [interface ~dirs ~own (unit, crc)] is the interface of [unit], found in
   [dirs], unless it is compiled in [own], the build's own directory. *)
let interface ~dirs ~own (unit, crc) =
  match find dirs unit with
  | None -> Ok None
  | Some path when same_dir (Filename.dirname path) own -> Ok None
  | Some path ->
      let cmi = Cmi_format.read_cmi path in
      if own_crc cmi = Some crc then Ok (Some (unit, cmi))
      else
        Error
          (Printf.sprintf
             "%s: not the interface of %s the program was linked against" path
             unit)

(* [embedded ?tops exe] is what [exe] imports and, with [tops = (full, runner)],
   what [full] imports and neither [exe] nor [runner] does. *)
let embedded ?tops exe =
  let offered = imports exe in
  match tops with
  | None -> (offered, [])
  | Some (full, runner) ->
      let runner = imports runner in
      let added (name, _) =
        not (List.mem_assoc name offered || List.mem_assoc name runner)
      in
      (offered, List.filter added (imports full))

(* The unit of the library notebook code calls, which every runner offers. *)
let notebook_unit = "Quill2"

let generate ?tops ~exe ~object_file ~root () =
  let dirs = load_path ~object_file ~root in
  let own = Filename.dirname object_file in
  let found imports =
    List.fold_left
      (fun acc import ->
        let* units = acc in
        let* found = interface ~dirs ~own import in
        Ok (Option.fold ~none:units ~some:(fun u -> u :: units) found))
      (Ok []) imports
    |> Result.map List.rev
  in
  let offered, added = embedded ?tops exe in
  let* offered = found offered in
  let* added = found added in
  let* () =
    if List.mem_assoc notebook_unit offered then Ok ()
    else
      Error
        (Printf.sprintf "%s does not link quill2, which every runner offers" exe)
  in
  let embedded =
    {
      units = offered @ added;
      tops = List.map fst added;
      directories = List.filter (fun d -> not (Filename.is_relative d)) dirs;
    }
  in
  Ok
    (Printf.sprintf "(* Generated from %s. *)\n\nlet v = \"%s\"\n"
       (Filename.basename exe)
       (String.escaped (Marshal.to_string embedded [])))

(* Installing *)

let install v =
  let { units; directories; _ } : embedded = Marshal.from_string v 0 in
  let table = Hashtbl.of_seq (List.to_seq units) in
  (Persistent_env.Persistent_signature.load :=
     fun ~allow_hidden:_ ~unit_name ->
       Hashtbl.find_opt table unit_name
       |> Option.map (fun cmi ->
           {
             Persistent_env.Persistent_signature.filename = unit_name ^ ".cmi";
             cmi;
             visibility = Load_path.Visible;
           }));
  (* As [-I] flags, which the toplevel's initialization reads: it resets the
     load path. The list holds them last first. *)
  Clflags.include_dirs := List.rev_append directories !Clflags.include_dirs;
  List.map fst units

let tops v =
  let { tops; _ } : embedded = Marshal.from_string v 0 in
  tops

(* A unit's global is [0] until the unit has initialized and the block it
   defines after. *)
let initialized v =
  let global u = Symtable.Global.Glob_compunit (Compunit u) in
  List.filter
    (fun u ->
      Symtable.is_global_defined (global u)
      && Obj.is_block (Symtable.get_global_value (global u)))
    (tops v)
