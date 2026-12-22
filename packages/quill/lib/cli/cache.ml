(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let ( let* ) = Result.bind
let ( / ) = Filename.concat

(* The libraries *)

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

(* A top belongs to its library, and applies wherever the library is linked. *)
let tops libraries =
  List.filter_map
    (fun l ->
      let top = l ^ ".top" in
      if is_top l || List.mem top libraries || Option.is_none (Meta.find top)
      then None
      else Some top)
    (closure libraries)

(* The stanzas *)

(* [substitute vars template] is [template] with each [${v}] replaced by [v]'s
   value in [vars]. *)
let substitute vars template =
  let b = Buffer.create (2 * String.length template) in
  Buffer.add_substitute b (fun v -> List.assoc v vars) template;
  Buffer.contents b

(* A [.top] links only beside the runner library, so env, which links what cells
   see, links the declared libraries but the tops. quill.runner.boot, listed
   first in the runner's libraries, initializes the runner before any [.top]
   does, so that the runner's directives exist when a [.top] calls them: dune
   links the libraries of a field in its order, each after those it requires.

   The .cmt of runner_full records the compiler's standard library path. Pass
   the path when compiling so a shared cache cannot give the runner another
   installation's .cmt.

   runner_env and runner_full are linked for the imports they record and never
   run, so they drop -g: debug information is most of a bytecode program.

   runner_data.c also depends on the .cmi files of the installed directories its
   generator reads, which runner_deps.sexp globs: a library whose archive is
   installed before the .cmi of a module it gained changes neither executable
   when the .cmi comes, and the runner would go on lacking it. *)
let template =
  {|; The runner for the declaration: ${declaration}.

(rule
 (write-file runner_env.ml ""))

(rule
 (write-file runner_full.ml ""))

(rule
 (write-file runner.ml "let () = Quill_runner.serve ()\n"))

(executable
 (name runner_env)
 (modules runner_env)
 (ocamlc_flags (:standard \ -g))
 (modes byte)
 (link_flags (:standard -linkall))
 (libraries quill${plain}))

(executable
 (name runner_full)
 (modules runner_full)
 (ocamlc_flags
  ((:standard \ -g)
   -set-runtime-default
   standard_library_default=%{ocaml-config:standard_library}))
 (modes byte)
 (link_flags (:standard -linkall))
 (libraries quill.runner quill ${linked}))

(rule
 (with-stdout-to
  runner_deps.sexp
  (run %{bin:quill-interfaces} --deps %{cmt:runner_full} %{workspace_root})))

(rule
 (deps
  (include runner_deps.sexp))
 (action
  (with-stdout-to
   runner_data.c
   (run
    %{bin:quill-interfaces}
    --c
    %{dep:runner_env.bc}
    %{cmt:runner_full}
    %{workspace_root}
    %{dep:runner_full.bc}
    ${offered}))))

(executable
 (name runner)
 (modules runner)
 (modes byte_complete)
 (link_flags (:standard -linkall))
 (foreign_stubs
  (language c)
  (names runner_data))
 (libraries quill.runner.boot quill.runner quill ${linked}))
|}

(* [stanzas libraries] are the stanzas of the runner for the declaration
   [libraries]. *)
let stanzas libraries =
  let plain = List.filter (fun l -> not (is_top l)) libraries in
  substitute
    [
      ("declaration", String.concat ", " libraries);
      ("plain", String.concat "" (List.map (( ^ ) " ") plain));
      ("linked", String.concat " " (libraries @ tops libraries));
      ("offered", String.concat " " libraries);
    ]
    template

(* The project *)

let dune_project = ("dune-project", "(lang dune 3.21)\n")

(* The one target a run needs. dune's default target would also link
   self-contained programs of the two import lists. *)
let target = "runner.bc.exe"

(* The project's files, by path. *)
let files libraries = [ dune_project; ("dune", stanzas libraries) ]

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
   locks nothing. Where Windows keeps a removed file's name until its last
   descriptor closes, [stat] of that name is refused with [EACCES]. *)
let locks fd file =
  let held = Unix.fstat fd in
  match Unix.stat file with
  | now -> held.st_dev = now.st_dev && held.st_ino = now.st_ino
  | exception Unix.Unix_error ((ENOENT | EACCES), _, _) -> false

(* How often a wait for the lock or for dune calls its [check]. *)
let poll_interval = 0.05

(* Try first. Once we create a lock file we must take its lock before a
   cancellation can remove it. Only a contended lock may be left behind. *)
let rec poll check attempt =
  match attempt () with
  | Some v -> v
  | None ->
      check ();
      Unix.sleepf poll_interval;
      poll check attempt

let lock ~check fd =
  poll check @@ fun () ->
  match Unix.lockf fd F_TLOCK 0 with
  | () -> Some ()
  | exception Unix.Unix_error ((EAGAIN | EACCES), _, _) -> None

(* [with_lock ~check file f] is [f ()], run holding a lock on [file], which it
   creates. [f] may remove [file], which Windows allows only to a descriptor
   opened with [O_SHARE_DELETE]. *)
let rec with_lock ~check file f =
  let fd =
    Unix.openfile file [ O_RDWR; O_CREAT; O_CLOEXEC; O_SHARE_DELETE ] 0o644
  in
  match
    lock ~check fd;
    locks fd file
  with
  | false ->
      Unix.close fd;
      with_lock ~check file f
  | true -> Fun.protect ~finally:(fun () -> Unix.close fd) f
  | exception e ->
      Unix.close fd;
      raise e

(* Dune *)

let rec reap pid =
  try ignore (Unix.waitpid [] pid)
  with Unix.Unix_error (EINTR, _, _) -> reap pid

(* [terminate pid] stops dune before quill removes what it builds. Windows
   cannot signal one process but to kill it, which would leave dune's compilers
   running; there quill waits for dune, which the console's Ctrl-C, the one stop
   quill takes, reached too. A Ctrl-C that came after quill's last check but
   before dune started reached only quill: quill then waits for the whole
   build. *)
let terminate pid =
  if not Sys.win32 then Unix.kill pid Sys.sigterm;
  reap pid

let wait_build ~check pid =
  poll check @@ fun () ->
  match Unix.waitpid [ WNOHANG ] pid with
  | 0, _ -> None
  | _, status -> Some status

(* [dune ~check ~show dir args] runs [dune args] in the project [dir]. Its
   output goes to quill's standard error when [show], where dune shows its
   progress, and is captured otherwise. It is whether dune succeeded and what it
   captured. *)
let dune ~check ~show dir args =
  check ();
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
      match wait_build ~check pid with
      | status -> Ok (status = WEXITED 0, read_file log)
      | exception e ->
          terminate pid;
          raise e)

(* [installed ~check dir] is each library installed, with its version, as dune
   lists them: [NAME (version: VERSION)]. *)
let installed ~check dir =
  let* ok, out = dune ~check ~show:false dir [ "installed-libraries" ] in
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

let check_libraries installed libraries =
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
let first_build ~check dir libraries =
  write_files dir [ dune_project ];
  let* installed = installed ~check dir in
  let* () = check_libraries installed libraries in
  Printf.eprintf "quill: building the runner for %s, kept in %s\n%!"
    (declaration libraries) dir;
  write_files dir (files libraries);
  let* ok, _ = dune ~check ~show:true dir [ "build"; "./" ^ target ] in
  if not ok then
    Error
      (Printf.sprintf "the runner for %s did not build" (declaration libraries))
  else Ok (report ~installed libraries)

(* Later builds are silent unless they fail: dune does nothing unless an
   installed library changed. *)
let build ~check dir libraries =
  let* ok, out = dune ~check ~show:false dir [ "build"; "./" ^ target ] in
  if ok then Ok ()
  else
    Error
      (Printf.sprintf "the runner for %s did not build:\n%s"
         (declaration libraries) out)

let runner ~check ~rebuild libraries =
  let* cache = cache_dir () in
  let dir = cache / digest libraries in
  match
    mkdirs cache;
    let lock = dir ^ ".lock" in
    with_lock ~check lock @@ fun () ->
    if rebuild then remove dir;
    if Sys.file_exists (dir / "dune") then build ~check dir libraries
    else
      (* A runner whose first build failed or was interrupted leaves nothing:
         the next use builds it from the start. The directory goes first: a
         quill that comes after the lock file is gone takes a new lock at once,
         and must find no directory still being removed. *)
      let forget () =
        remove dir;
        remove lock
      in
      match first_build ~check dir libraries with
      | Ok () -> Ok ()
      | Error _ as e ->
          forget ();
          e
      | exception e ->
          forget ();
          raise e
  with
  | result -> Result.map (fun () -> dir / "_build" / "default" / target) result
  | exception Sys_error e ->
      Error (Printf.sprintf "the runner cache %s: %s" cache e)
  | exception Unix.Unix_error (e, _, path) ->
      Error
        (Printf.sprintf "the runner cache %s: %s: %s" cache path
           (Unix.error_message e))
