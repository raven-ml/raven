(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

let is_file p = Sys.file_exists p && not (Sys.is_directory p)

let is_symlink p =
  try (Unix.lstat p).st_kind = Unix.S_LNK with Unix.Unix_error _ -> false

let env_dirs var =
  match Setting.getenv var with
  | None -> []
  | Some s ->
      String.split_on_char (if Sys.win32 then ';' else ':') s
      |> List.filter (( <> ) "")

let macos = Host_config.system = "macosx"

(* Debian's name of the host, as Python's sysconfig reports it. OCaml's "power"
   is little-endian 64-bit POWER, the only one OCaml 5 compiles for. *)
let multiarch =
  let machine =
    match Host_config.architecture with
    | "amd64" -> "x86_64"
    | "arm64" -> "aarch64"
    | "riscv" -> "riscv64"
    | "power" -> "powerpc64le"
    | a -> a
  in
  machine ^ "-linux-gnu"

let is_elf path =
  try
    In_channel.with_open_bin path (fun ic ->
        In_channel.really_input_string ic 4 = Some "\x7fELF")
  with Sys_error _ -> false

(* [libp.so] and its versions: [libp.so] followed by digits and dots. *)
let is_versioned_so p f =
  let base = "lib" ^ p ^ ".so" in
  String.starts_with ~prefix:base f
  && String.for_all
       (fun c -> c = '.' || (c >= '0' && c <= '9'))
       (String.drop_first (String.length base) f)

let library_in p dir =
  if macos then
    List.find_map
      (fun base ->
        let l = Filename.concat dir base in
        if is_file l || (Filename.check_suffix dir ".framework" && is_symlink l)
        then Some l
        else None)
      [ "lib" ^ p ^ ".dylib"; p ^ ".dylib"; p ]
  else
    let files = Sys.readdir dir in
    Array.sort String.compare files;
    Array.to_list files
    |> List.find_map (fun f ->
        let l = Filename.concat dir f in
        if is_versioned_so p f && is_file l && is_elf l then Some l else None)

let findlib ?(extra_paths = []) name paths =
  let var =
    String.map (function '-' -> '_' | c -> c) (String.uppercase_ascii name)
    ^ "_PATH"
  in
  let path = Option.value (Setting.getenv var) ~default:"" in
  let dirs p =
    let posix =
      env_dirs "LD_LIBRARY_PATH"
      @ [ "/usr/lib64"; "/usr/lib"; "/usr/local/lib" ]
    in
    let system =
      if Sys.win32 then env_dirs "PATH"
      else if macos then
        posix
        @ [
            "/opt/homebrew/lib";
            "/System/Library/Frameworks/" ^ p ^ ".framework";
            "/System/Library/PrivateFrameworks/" ^ p ^ ".framework";
          ]
      else if Host_config.system = "linux" then
        posix @ [ "/usr/lib/wsl/lib/"; "/lib"; "/lib64"; "/lib/" ^ multiarch ]
      else posix
    in
    (if path = "" then [] else [ path ]) @ system @ extra_paths
  in
  (* A path is the file itself if it is absolute, and else a library's name. *)
  let find p =
    if Filename.is_relative p then
      List.find_map
        (fun dir ->
          if Sys.file_exists dir && Sys.is_directory dir then library_in p dir
          else None)
        (dirs p)
    else if is_file p then Some p
    else None
  in
  if is_file path then Some path else List.find_map find paths

(* The inode tells a library renamed into place, as an upgrade installs one,
   from the file it replaced. The device is left out, since it changes across
   reboots on btrfs, APFS and overlay file systems and would miss every cached
   binary. The time is the float [Unix.stat] gives, written exactly in
   hexadecimal, which resolves a fraction of a microsecond at today's times. *)
let identity path =
  match Unix.stat path with
  | st -> Printf.sprintf "%s %d %d %h" path st.st_ino st.st_size st.st_mtime
  | exception Unix.Unix_error _ -> path

(* [ldd] states a library as [name => file (address)] or [name => not found]. It
   fails on a static program, which it says is not dynamic. *)
let llvm_libraries file =
  let is_llvm lib =
    let name = String.lowercase_ascii (Filename.basename lib) in
    List.exists
      (fun part -> String.includes ~affix:part name)
      [ "llvm"; "clang"; "lld" ]
  in
  let library line =
    match Scanf.sscanf_opt line " %s@=> %s@(" (fun _ f -> String.trim f) with
    | Some f when (not (Filename.is_relative f)) && is_llvm f -> Some f
    | Some _ | None -> None
  in
  match
    Setting.context
      [ B (Setting.debug, 0) ]
      (fun () -> Helpers.system "ldd" [ file ])
  with
  | stated -> List.filter_map library (String.split_on_char '\n' stated)
  | exception Failure why ->
      let is_static = String.includes ~affix:" dynamic " why in
      if Setting.value Setting.debug >= 1 && not is_static then
        Format.eprintf "the libraries of %s are unknown: %s@." file
          (String.concat " " (String.split_on_char '\n' why));
      []
