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

(* A library's private modules are unbound in its installed toplevel, and their
   types abstract. dune builds a library with private modules into [byte], which
   holds every interface, and copies the public ones to its sibling
   [public_cmi]; it installs the private ones in the library's [.private]. A
   load path names either directory, visible or hidden ([-I], [-H]), as the
   library is offered or only required, so [public_cmi] is searched before its
   [byte], and a unit first found in such a [byte] or in a [.private] is
   private. *)
let private_dir = ".private"
let byte_dir = "byte"
let public_dir = "public_cmi"

(* [public dir] is the [public_cmi] beside the [byte] directory [dir], if it
   exists. *)
let public dir =
  if Filename.basename dir <> byte_dir then None
  else
    let p = Filename.concat (Filename.dirname dir) public_dir in
    if Sys.file_exists p && Sys.is_directory p then Some p else None

let is_private dir =
  Filename.basename dir = private_dir || Option.is_some (public dir)

(* [load_path ~object_file ~root] is the directories of [object_file]'s load
   path, visible and hidden, each [byte] directory after its [public_cmi], each
   with whether it is installed. The [.cmt] records the build's own directories
   relative to [root] and the installed ones absolute, so a directory is told
   installed before it is resolved, whatever [root] is. *)
let load_path ~object_file ~root =
  let cmt =
    Cmt_format.read_cmt (Filename.remove_extension object_file ^ ".cmt")
  in
  let { Load_path.visible; hidden } = cmt.cmt_loadpath in
  List.concat_map
    (fun dir ->
      let installed = not (Filename.is_relative dir) in
      let dir = if installed then dir else Filename.concat root dir in
      let dirs =
        match public dir with Some p -> [ p; dir ] | None -> [ dir ]
      in
      List.map (fun d -> (d, installed)) dirs)
    (visible @ hidden)

(* [installed path] are the installed directories of the load path [path]. *)
let installed path =
  List.filter_map
    (fun (d, installed) -> if installed then Some d else None)
    path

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
   [dirs], unless it is compiled in [own], the build's own directory, or is a
   library's private module. *)
let interface ~dirs ~own (unit, crc) =
  match find dirs unit with
  | None -> Ok None
  | Some path when is_private (Filename.dirname path) -> Ok None
  | Some path when same_dir (Filename.dirname path) own -> Ok None
  | Some path ->
      let cmi = Cmi_format.read_cmi path in
      if own_crc cmi = Some crc then Ok (Some (unit, cmi))
      else
        Error
          (Printf.sprintf
             "%s: not the interface of %s the program was linked against" path
             unit)

(* A compiler-libs unit that nothing refers to, which this program links only
   under [-linkall]. *)
let linkall_unit = "Maindriver"

(* [embedded ?tops exe] is what [exe] imports and, with [tops = full], what
   [full] imports and neither [exe] nor this program does. This program links
   the runner library alone, whose closure, the toplevel's among it, a [LIB.top]
   links against without requiring it. Without [-linkall] this program lacks the
   closure's units it does not call, and cells would see them. *)
let embedded ?tops exe =
  let offered = imports exe in
  match tops with
  | None -> Ok (offered, [])
  | Some full ->
      let runner = Symtable.init_toplevel () in
      if not (List.mem_assoc linkall_unit runner) then
        Error
          (Printf.sprintf
             "%s: linked without -linkall, so it cannot tell the runner's \
              units from the offered ones"
             Sys.executable_name)
      else
        let added (name, _) =
          not (List.mem_assoc name offered || List.mem_assoc name runner)
        in
        Ok (offered, List.filter added (imports full))

(* The unit of the library notebook code calls, which every runner offers. *)
let notebook_unit = "Quill"

let value ?tops ~exe ~object_file ~root () =
  let path = load_path ~object_file ~root in
  let dirs = List.map fst path in
  let own = Filename.dirname object_file in
  let* offered, added = embedded ?tops exe in
  let found imports =
    List.fold_left
      (fun acc import ->
        let* units = acc in
        let* found = interface ~dirs ~own import in
        Ok (Option.fold ~none:units ~some:(fun u -> u :: units) found))
      (Ok []) imports
    |> Result.map List.rev
  in
  let* offered = found offered in
  let* added = found added in
  let* () =
    if List.mem_assoc notebook_unit offered then Ok ()
    else
      Error
        (Printf.sprintf "%s does not link quill, which every runner offers" exe)
  in
  let embedded =
    {
      units = offered @ added;
      tops = List.map fst added;
      directories = installed path;
    }
  in
  Ok (Marshal.to_string embedded [])

let generate ?tops ~exe ~object_file ~root () =
  let* v = value ?tops ~exe ~object_file ~root () in
  Ok
    (Printf.sprintf "(* Generated from %s. *)\n\nlet v = \"%s\"\n"
       (Filename.basename exe) (String.escaped v))

(* The C file holds the marshalled pair of the value and the libraries, and the
   primitive that copies it into a string: data and no other code, so that
   nothing in it is reached from another library. The data is string literals,
   which C compilers read far faster than a list of numbers. Each row of the
   array is one literal of [chunk] bytes, the last one shorter, with room for
   its final NUL: MSVC refuses a literal over 64 KiB. *)

let boot_primitive = "quill_runner_boot_data"
let chunk = 4096
let bytes_per_line = 64

(* [c_char b c] writes [c] as it reads in a C literal. Octal escapes take three
   digits, so a digit after one is never read into it, and ['?'] is escaped so
   that no trigraph forms. *)
let c_char b c =
  match c with
  | '"' | '\\' | '?' -> Printf.bprintf b "\\%03o" (Char.code c)
  | ' ' .. '~' -> Buffer.add_char b c
  | c -> Printf.bprintf b "\\%03o" (Char.code c)

let c_rows data =
  let size = String.length data in
  let rows = (size + chunk - 1) / chunk in
  let b = Buffer.create (3 * size) in
  for row = 0 to rows - 1 do
    Buffer.add_string b "\n  {";
    let stop = min size ((row + 1) * chunk) in
    let start = ref (row * chunk) in
    while !start < stop do
      let len = min bytes_per_line (stop - !start) in
      Buffer.add_string b "\n   \"";
      String.iter (c_char b) (String.sub data !start len);
      Buffer.add_char b '"';
      start := !start + len
    done;
    Buffer.add_string b "},"
  done;
  (rows, Buffer.contents b)

let generate_c ?tops ~libraries ~exe ~object_file ~root () =
  let* v = value ?tops ~exe ~object_file ~root () in
  let data = Marshal.to_string ((v, libraries) : string * string list) [] in
  let rows, text = c_rows data in
  Ok
    (Printf.sprintf
       {|/* Generated from %s: the interfaces and libraries of a runner, which
   quill.runner.boot reads. */

#define CAML_NAME_SPACE
#include <string.h>
#include <caml/mlvalues.h>
#include <caml/alloc.h>

#define CHUNK %d
#define SIZE %d

static const char data[%d][CHUNK + 1] = {%s
};

CAMLprim value %s(value unit)
{
  value s;
  size_t at;
  (void)unit;
  s = caml_alloc_string(SIZE);
  for (at = 0; at < SIZE; at += CHUNK)
    memcpy(Bytes_val(s) + at, data[at / CHUNK],
           SIZE - at < CHUNK ? SIZE - at : CHUNK);
  return s;
}
|}
       (Filename.basename exe) chunk (String.length data) rows text
       boot_primitive)

(* Dependencies *)

(* [atom s] is [s] as a quoted dune atom, in which [%{] would start a
   variable. *)
let atom s =
  let b = Buffer.create (String.length s + 2) in
  Buffer.add_char b '"';
  String.iteri
    (fun i c ->
      match c with
      | '"' | '\\' ->
          Buffer.add_char b '\\';
          Buffer.add_char b c
      | '%' when i + 1 < String.length s && s.[i + 1] = '{' ->
          Buffer.add_string b "\\%"
      | c -> Buffer.add_char b c)
    s;
  Buffer.add_char b '"';
  Buffer.contents b

let generate_deps ~object_file ~root () =
  let glob dir = Printf.sprintf " (glob_files %s)\n" (atom (dir ^ "/*.cmi")) in
  let dirs = installed (load_path ~object_file ~root) in
  "(\n" ^ String.concat "" (List.map glob dirs) ^ ")\n"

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
