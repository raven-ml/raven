(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let ( let* ) = Result.bind
let ( / ) = Filename.concat

(* The project *)

(* A [.top] library links against the toplevel without requiring it, so it links
   only beside the runner library. *)
let is_top l = String.ends_with ~suffix:".top" l

(* [closure libraries] are [libraries] and the libraries they require, directly
   or not, as their META files say, each once, in the order first met. *)
let closure libraries =
  let rec visit seen = function
    | [] -> List.rev seen
    | l :: rest when List.mem l seen -> visit seen rest
    | l :: rest ->
        let requires = Option.fold ~none:[] ~some:Meta.requires (Meta.find l) in
        visit (l :: seen) (requires @ rest)
  in
  visit [] libraries

(* [tops libraries] is the [LIB.top] of each [LIB] the runner links that a META
   file describes, unless the declaration names it already. A top belongs to its
   library, and applies wherever the library is linked. *)
let tops libraries =
  List.filter_map
    (fun l ->
      let top = l ^ ".top" in
      if is_top l || List.mem top libraries || Option.is_none (Meta.find top)
      then None
      else Some top)
    (closure libraries)

(* quill_libs links quill, the declared libraries and each [LIB.top] of [tops],
   which dune selects at every build: one that does not link fails it. The
   runner embeds the interfaces env.bc imports, quill's and the declared
   libraries' but the [.top] ones, and those full.bc imports and own.bc does
   not: the [.top] libraries' and what they link, without the runner library's
   own, which a [.top] links against without requiring it. quill_libs's load
   path is where they are found. quill_setup initializes the runner, and comes
   before quill_libs in the runner's libraries so that it initializes before any
   [.top] does, and the runner's directives exist when a [.top] calls them. *)

let select i top =
  Printf.sprintf
    "\n  (select top_%d.ml from (%s -> top_%d.linked.ml) (-> top_%d.absent.ml))"
    i top i i

let dune_file libraries =
  let names = String.concat " " libraries in
  let plain =
    String.concat " " (List.filter (fun l -> not (is_top l)) libraries)
  in
  let tops = tops libraries in
  let top_modules =
    String.concat "" (List.mapi (fun i _ -> Printf.sprintf " top_%d" i) tops)
  in
  Printf.sprintf
    {|; The runner quill builds for the declaration: %s.

(executable
 (name env)
 (modules env)
 (modes byte)
 (link_flags (:standard -linkall))
 (libraries quill %s))

(library
 (name quill_libs)
 (modules quill_libs%s)
 (libraries
  quill %s%s))

(executable
 (name full)
 (modules full)
 (modes byte)
 (link_flags (:standard -linkall))
 (libraries quill.runner quill_libs))

(executable
 (name own)
 (modules own)
 (modes byte)
 (link_flags (:standard -linkall))
 (libraries quill.runner))

(rule
 (with-stdout-to
  embedded.ml
  (run
   %%{bin:quill-interfaces}
   %%{dep:env.bc}
   %%{cmo:quill_libs}
   %%{workspace_root}
   %%{dep:full.bc}
   %%{dep:own.bc})))

(library
 (name quill_setup)
 (modules quill_setup embedded)
 (libraries quill.runner))

(executable
 (name runner)
 (modules runner)
 (modes byte_complete)
 (link_flags (:standard -linkall))
 (libraries quill.runner quill_setup quill_libs))
|}
    names plain top_modules names
    (String.concat "" (List.mapi select tops))

let setup_ml libraries =
  let names = String.concat "; " (List.map (Printf.sprintf "%S") libraries) in
  Printf.sprintf
    "let () = Quill_runner.init ~interfaces:Embedded.v ~libraries:[ %s ] \
     ~printers:[]\n"
    names

let dune_project = ("dune-project", "(lang dune 3.6)\n")

(* The project's files, by path. *)
let files libraries =
  let empty name = (name, "") in
  [
    dune_project;
    ("dune", dune_file libraries);
    ("quill_setup.ml", setup_ml libraries);
    ("runner.ml", "let () = Quill_runner.serve ()\n");
  ]
  @ List.map empty [ "env.ml"; "full.ml"; "own.ml"; "quill_libs.ml" ]
  @ List.concat
      (List.mapi
         (fun i _ ->
           [
             empty (Printf.sprintf "top_%d.linked.ml" i);
             empty (Printf.sprintf "top_%d.absent.ml" i);
           ])
         (tops libraries))

(* The project's directory is named by what decides its contents: the
   declaration, through the files it generates, and the installed world the
   build reads. *)
let digest libraries =
  let ocamlpath = Option.value ~default:"" (Sys.getenv_opt "OCAMLPATH") in
  Marshal.to_string
    (files libraries, Sys.ocaml_version, Config.standard_library, ocamlpath)
    []
  |> Digest.string |> Digest.to_hex

(* Files *)

let cache_dir () =
  let absolute = function
    | Some d when not (Filename.is_relative d) -> Some d
    | _ -> None
  in
  match
    ( absolute (Sys.getenv_opt "XDG_CACHE_HOME"),
      absolute (Sys.getenv_opt "HOME") )
  with
  | Some d, _ -> Ok (d / "quill" / "runners")
  | None, Some home -> Ok (home / ".cache" / "quill" / "runners")
  | None, None ->
      Error
        "quill keeps runners under $XDG_CACHE_HOME or $HOME, and neither is an \
         absolute path"

let rec mkdirs dir =
  if not (Sys.file_exists dir) then begin
    mkdirs (Filename.dirname dir);
    (* Another quill may have made it since. *)
    try Sys.mkdir dir 0o755
    with Sys_error _ when Sys.file_exists dir && Sys.is_directory dir -> ()
  end

(* [remove path] removes [path] and, for a directory, what it holds, without
   following symbolic links. A file already gone, removed by hand meanwhile, is
   not an error. *)
let rec remove path =
  match (Unix.lstat path).st_kind with
  | S_DIR ->
      Array.iter
        (fun name -> remove (path / name))
        (try Sys.readdir path
         with Sys_error _ when not (Sys.file_exists path) -> [||]);
      unlink Unix.rmdir path
  | _ -> unlink Unix.unlink path
  | exception Unix.Unix_error (ENOENT, _, _) -> ()

and unlink f path = try f path with Unix.Unix_error (ENOENT, _, _) -> ()

let read_file path = In_channel.with_open_bin path In_channel.input_all

let write_files dir files =
  List.iter
    (fun (name, contents) ->
      let path = dir / name in
      mkdirs (Filename.dirname path);
      Out_channel.with_open_bin path (fun oc -> output_string oc contents))
    files

(* [locks fd file] is whether [fd], open on [file], is still the file at that
   path. A quill that removes the lock file does so holding the lock, and a
   quill that waited on it then holds the lock of a file that is gone, which
   locks nothing. *)
let locks fd file =
  let held = Unix.fstat fd in
  match Unix.stat file with
  | now -> held.st_dev = now.st_dev && held.st_ino = now.st_ino
  | exception Unix.Unix_error (ENOENT, _, _) -> false

(* [with_lock file f] is [f ()], run holding a lock on [file], which it creates.
   [f] may remove [file]. *)
let rec with_lock file f =
  let fd = Unix.openfile file [ O_RDWR; O_CREAT; O_CLOEXEC ] 0o644 in
  match
    Unix.lockf fd F_LOCK 0;
    locks fd file
  with
  | false ->
      Unix.close fd;
      with_lock file f
  | true -> Fun.protect ~finally:(fun () -> Unix.close fd) f
  | exception e ->
      Unix.close fd;
      raise e

(* Dune *)

let rec reap pid =
  try ignore (Unix.waitpid [] pid)
  with Unix.Unix_error (EINTR, _, _) -> reap pid

(* [dune ~show dir args] runs [dune args] in the project [dir]. Its output goes
   to quill's standard error when [show], where dune shows its progress, and is
   captured otherwise. It is whether dune succeeded and what it captured. *)
let dune ~show dir args =
  let log = Filename.temp_file "quill" ".log" in
  Fun.protect ~finally:(fun () -> Sys.remove log) @@ fun () ->
  let out =
    if show then Unix.dup ~cloexec:true Unix.stderr
    else Unix.openfile log [ O_WRONLY; O_CLOEXEC ] 0o600
  in
  let null = Unix.openfile Filename.null [ O_RDONLY; O_CLOEXEC ] 0 in
  let args =
    Array.of_list (("dune" :: args) @ [ "--root"; dir; "--no-print-directory" ])
  in
  let spawned =
    try
      Ok
        (Child.creating (fun () -> Unix.create_process "dune" args null out out))
    with Unix.Unix_error (e, _, _) -> Error e
  in
  Unix.close out;
  Unix.close null;
  match spawned with
  | Error ENOENT -> Error "building a runner needs dune, and no dune is on PATH"
  | Error e -> Error ("dune: " ^ Unix.error_message e)
  | Ok pid -> (
      match Unix.waitpid [] pid with
      | _, status -> Ok (status = WEXITED 0, read_file log)
      | exception e ->
          (* Interrupted: dune stops before quill removes what it builds. *)
          Unix.kill pid Sys.sigterm;
          reap pid;
          raise e)

(* [installed dir] is each library installed, with its version, as dune lists
   them: [NAME (version: VERSION)]. *)
let installed dir =
  let* ok, out = dune ~show:false dir [ "installed-libraries" ] in
  if not ok then Error ("dune cannot list the installed libraries:\n" ^ out)
  else
    let library line =
      match String.index_opt line ' ' with
      | None -> None
      | Some i ->
          let rest = String.trim (String.sub line i (String.length line - i)) in
          let version =
            match
              String.starts_with ~prefix:"(version: " rest
              && String.ends_with ~suffix:")" rest
            with
            | true -> String.sub rest 10 (String.length rest - 11)
            | false -> rest
          in
          Some (String.sub line 0 i, version)
    in
    Ok (List.filter_map library (String.split_on_char '\n' out))

(* Checking the declaration *)

let distance a b =
  let m = String.length b in
  let row = Array.init (m + 1) Fun.id in
  String.iteri
    (fun i ca ->
      let diagonal = ref row.(0) in
      row.(0) <- i + 1;
      for j = 1 to m do
        let above = row.(j) in
        row.(j) <-
          min
            (min (row.(j) + 1) (row.(j - 1) + 1))
            (!diagonal + if ca = b.[j - 1] then 0 else 1);
        diagonal := above
      done)
    a;
  row.(m)

(* A name a typo away: at most two edits. *)
let max_typo = 2

let nearby installed name =
  List.map fst installed
  |> List.filter (fun n -> distance n name <= max_typo)
  |> List.sort (fun a b -> compare (distance a name) (distance b name))
  |> List.filteri (fun i _ -> i < 3)

let problem installed name =
  match (List.mem_assoc name installed, Meta.find name) with
  | false, _ -> (
      match nearby installed name with
      | [] -> Some (Printf.sprintf "%s is not installed" name)
      | names ->
          Some
            (Printf.sprintf "%s is not installed; installed nearby: %s" name
               (String.concat ", " names)))
  | true, Some meta when Meta.is_ppx meta ->
      Some
        (Printf.sprintf
           "%s is a preprocessor (ppx), and cells are not preprocessed" name)
  | true, _ -> None

let check installed libraries =
  match List.filter_map (problem installed) libraries with
  | [] -> Ok ()
  | problems ->
      Error
        (String.concat "\n"
           ("the declaration cannot be built:" :: List.map (( ^ ) "  ") problems))

(* Building *)

let declaration libraries = String.concat ", " libraries

(* [report ~installed libraries] lists on standard error the libraries the
   runner links, with their versions. *)
let report ~installed libraries =
  Printf.eprintf "quill: the runner for %s links:\n" (declaration libraries);
  List.iter
    (fun l ->
      Option.iter (Printf.eprintf "  %s %s\n" l) (List.assoc_opt l installed))
    (libraries @ tops libraries);
  flush stderr

(* The first build of a declaration checks it and shows dune's progress. *)
let first_build dir libraries =
  write_files dir [ dune_project ];
  let* installed = installed dir in
  let* () = check installed libraries in
  Printf.eprintf "quill: building the runner for %s, kept in %s\n%!"
    (declaration libraries) dir;
  write_files dir (files libraries);
  let* ok, _ = dune ~show:true dir [ "build" ] in
  if not ok then
    Error
      (Printf.sprintf "the runner for %s did not build" (declaration libraries))
  else Ok (report ~installed libraries)

(* Later builds are silent unless they fail: dune does nothing unless an
   installed library changed. *)
let build dir libraries =
  let* ok, out = dune ~show:false dir [ "build" ] in
  if ok then Ok ()
  else
    Error
      (Printf.sprintf "the runner for %s did not build:\n%s"
         (declaration libraries) out)

let runner ~rebuild libraries =
  let* cache = cache_dir () in
  let dir = cache / digest libraries in
  match
    mkdirs cache;
    let lock = dir ^ ".lock" in
    with_lock lock @@ fun () ->
    if rebuild then remove dir;
    if Sys.file_exists (dir / "dune") then build dir libraries
    else
      (* A runner whose first build failed or was interrupted leaves nothing:
         the next use builds it from the start. The directory goes first: a
         quill that comes after the lock file is gone takes a new lock at once,
         and must find no directory still being removed. *)
      let forget () =
        remove dir;
        remove lock
      in
      match first_build dir libraries with
      | Ok () -> Ok ()
      | Error _ as e ->
          forget ();
          e
      | exception e ->
          forget ();
          raise e
  with
  | result ->
      Result.map (fun () -> dir / "_build" / "default" / "runner.bc.exe") result
  | exception Sys_error e ->
      Error (Printf.sprintf "the runner cache %s: %s" cache e)
  | exception Unix.Unix_error (e, _, path) ->
      Error
        (Printf.sprintf "the runner cache %s: %s: %s" cache path
           (Unix.error_message e))
