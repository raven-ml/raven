(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* No compile waits on another live process ({!Rig_metal.section-code}). Metal
   keeps the code it compiles in a cache directory per application bundle, whose
   files a process's first compile locks until the process exits. A helper
   process holds those files in the directory Metal gives this executable's
   bundle, then a process of its own builds a pipeline through rig and reports.
   The helper lets go only after that report, so a build that waits on it hangs
   until the test's limit ends the test. The suite also reads the directories
   that live processes of its own take. The executable links
   rig-metal-cache-tests.plist, which gives it a bundle and the directory of its
   own. The suite never locks or writes another program's cache, nor the one
   that processes without a bundle share, and each of its processes checks its
   bundle before it touches Metal. Each exits once its input ends, which the
   suite closes or which ends with the suite's process. Each test reaps its own
   children even on failure. Every run of the suite, from any tree, uses the
   bundle's one cache, so each test holds the suite's lock while it runs, and
   two runs take turns. *)

open Windtrap
module S = Rig_metal_support

external bundle_id : unit -> string = "rig_metal_cache_test_bundle"
external user_cache : unit -> string = "rig_metal_cache_test_user_cache"
external metal_first : unit -> bool = "rig_metal_cache_test_device"
external flock : Unix.file_descr -> bool = "rig_metal_cache_test_flock"

(* The bundle rig-metal-cache-tests.plist names. *)
let bundle = "rig-metal-cache-tests"

let mine () =
  let id = bundle_id () in
  if id <> bundle then
    failf "the process's bundle is %S, not %S: it would use another's cache" id
      bundle

(* The directory of this executable's bundle in the user's cache. *)
let bundle_dir () = Filename.concat (user_cache ()) bundle

(* Metal's directory for this executable's bundle. *)
let metal_dir () = Filename.concat (bundle_dir ()) "com.apple.metal"

(* The directory that holds the numbered directories of rig's processes. *)
let rig_dir () = Filename.concat (bundle_dir ()) "rig.metal"

(* [alone f] is [f ()] while this process holds the suite's lock, a file of the
   bundle's directory. It waits for the lock while another run of the suite
   holds it. *)
let alone f =
  let dir = bundle_dir () in
  (try Unix.mkdir dir 0o755 with Unix.Unix_error (EEXIST, _, _) -> ());
  let fd =
    Unix.openfile
      (Filename.concat dir "suite.lock")
      [ O_RDWR; O_CREAT; O_CLOEXEC ]
      0o644
  in
  Fun.protect ~finally:(fun () -> Unix.close fd) @@ fun () ->
  let rec lock () =
    try Unix.lockf fd F_LOCK 0 with Unix.Unix_error (EINTR, _, _) -> lock ()
  in
  lock ();
  f ()

(* The data files of Metal's shader cache in [metal_dir ()]. Metal keeps its
   functions in pairs of files, functions<n>.list and functions<n>.data. While
   another process holds every data file and no list, as here, a process's first
   compile waits until that process lets go. With the lists held too, Metal
   makes a new pair and does not wait. *)
let data_files () =
  let dir = metal_dir () in
  let entries d = try Sys.readdir d with Sys_error _ -> [||] in
  let data f =
    String.starts_with ~prefix:"functions" f && Filename.check_suffix f ".data"
  in
  Array.to_list (entries dir)
  |> List.concat_map (fun sub ->
      let sub = Filename.concat dir sub in
      if not (Sys.is_directory sub) then []
      else
        Array.to_list (entries sub)
        |> List.filter data
        |> List.map (Filename.concat sub))

(* How many files of [paths] this process locks, as Metal does, until it exits.
   A file another live process holds is skipped. *)
let hold paths =
  List.fold_left
    (fun n p ->
      let fd = Unix.openfile p [ O_RDWR; O_CLOEXEC ] 0 in
      if flock fd then n + 1
      else (
        Unix.close fd;
        n))
    0 paths

(* [path] with no empty component, as Metal writes [//] into its own. *)
let normal path =
  String.split_on_char '/' path |> List.filter (( <> ) "") |> String.concat "/"

(* Builds a pipeline through rig: [Ok ()] once its entry is made. *)
let build () =
  let { S.g; _ } = S.open_ () in
  match Rig_metal.image g (S.fixture ~dir:"fixtures" "threadgroup") with
  | Error why -> Error why
  | Ok (Rig_edge.Place _) -> Error "Metal asked to place its code"
  | Ok (Loaded i) -> (
      match S.entry i "small" with
      | Entry _ -> Ok ()
      | Absent -> Error "the function is absent"
      | Refused why -> Error why
      | No_memory n -> Error (Printf.sprintf "no memory for %d bytes" n))

(* Processes of the suite *)

(* Ends the process once its input ends, whether the suite closed it or the
   suite's process died, even while the process waits on Metal. *)
let watch () =
  ignore (In_channel.input_all stdin : string);
  Unix._exit 0

(* The processes that stay live while the test uses their report. *)
let stays = function "--hold" | "--live" | "--first-live" -> true | _ -> false

(* A process of the suite, which reports one line on its output. [--hold] locks
   the data files of Metal's cache and reports how many. [--build] builds a
   pipeline and reports [built]. [--live] opens a device and reports Metal's
   directory for the process. [--first] and [--first-live] first make a Metal
   device, before rig opens one, which leaves the process in Metal's cache for
   its bundle, then do as [--build] and [--live]. [--spawn] opens a device,
   starts a program that holds its input and output open without touching Metal,
   reports its directory and exits. *)
let child mode =
  if mode = "--idle" then watch ();
  let watcher = Thread.create watch () in
  let first = mode = "--first" || mode = "--first-live" in
  let builds = mode = "--build" || mode = "--first" in
  let report () =
    mine ();
    if first && not (metal_first ()) then Error "Metal made no device"
    else if mode = "--hold" then Ok (string_of_int (hold (data_files ())))
    else if builds then Result.map (fun () -> "built") (build ())
    else (
      ignore (S.open_ () : S.t);
      let dir = Rig_metal.shader_cache () in
      if mode = "--spawn" then begin
        let exe = Sys.executable_name in
        ignore
          (Unix.create_process exe [| exe; "--idle" |] Unix.stdin Unix.stdout
             Unix.stderr
            : int)
      end;
      Ok dir)
  in
  match try report () with e -> Error (Printexc.to_string e) with
  | Error why ->
      prerr_endline why;
      exit 1
  | Ok line ->
      print_endline line;
      if stays mode then Thread.join watcher;
      exit 0

(* The suite's side *)

(* [with_process what mode f] calls [f] on the child's one line. A holder keeps
   its locks until [f] returns. A spawner must already have exited: only the
   program it started may still hold the lock. Closing the input releases that
   program, whose exit ends the output. *)
let with_process what mode f =
  let input_r, input = Unix.pipe ~cloexec:true () in
  let output, output_w = Unix.pipe ~cloexec:true () in
  let input = Unix.out_channel_of_descr input in
  let output = Unix.in_channel_of_descr output in
  Fun.protect ~finally:(fun () ->
      close_out_noerr input;
      close_in_noerr output)
  @@ fun () ->
  let exe = Sys.executable_name in
  let pid =
    Fun.protect ~finally:(fun () ->
        Unix.close input_r;
        Unix.close output_w)
    @@ fun () ->
    Unix.create_process exe [| exe; mode |] input_r output_w Unix.stderr
  in
  let rec wait () =
    match Unix.waitpid [] pid with
    | _, status -> equal ~msg:what Rig_support.process_status (WEXITED 0) status
    | exception Unix.Unix_error (EINTR, _, _) -> wait ()
  in
  let report () = require_some ~msg:what (In_channel.input_line output) in
  if stays mode then (
    Rig_support.reaping pid @@ fun () ->
    let result = f (report ()) in
    close_out input;
    wait ();
    result)
  else
    (* The idle program may still hold the slot even if the spawner or [f]
       failed. Wait for EOF before giving up the suite lock. *)
    Fun.protect ~finally:(fun () ->
        close_out_noerr input;
        equal ~msg:what string "" (In_channel.input_all output))
    @@ fun () ->
    Rig_support.reaping pid wait;
    f (report ())

let gpu () =
  if not (S.present ()) then
    skip ~reason:"the machine has no METAL GPU rig drives" ();
  mine ()

let built what mode = with_process what mode (equal ~msg:what string "built")

(* The helper holds the data files, the build reports, and only then does the
   helper let go. *)
let no_wait () =
  gpu ();
  alone @@ fun () ->
  built "a build in a process where Metal made a device first" "--first";
  with_process "a process that holds Metal's cache" "--hold" @@ fun line ->
  let held =
    require_some ~msg:"the number of files held" (int_of_string_opt line)
  in
  greater ~msg:"the data files of Metal's cache held" int ~than:0 held;
  built "a build while another process holds Metal's cache" "--build"

let slot dir =
  equal ~msg:(dir ^ ", in rig.metal") string
    (normal (rig_dir ()))
    (normal (Filename.dirname dir));
  require_some
    ~msg:(dir ^ ", named by a number")
    (int_of_string_opt (Filename.basename dir))

(* Once both processes have exited the least of their slots is free again. *)
let reused () =
  gpu ();
  alone @@ fun () ->
  let least =
    with_process "the first live process" "--live" @@ fun a ->
    with_process "the second live process" "--live" @@ fun b ->
    let a = slot a and b = slot b in
    not_equal ~msg:"their directories" int a b;
    min a b
  in
  with_process "a live process after the two" "--live" @@ fun c ->
  equal ~msg:"its directory's number" int least (slot c)

let with_pinned f =
  gpu ();
  alone @@ fun () ->
  let k =
    with_process "a process that starts a program, then exits" "--spawn"
    @@ fun dir ->
    let k = slot dir in
    f k;
    k
  in
  with_process "a live process once the program exited" "--live" @@ fun dir ->
  equal ~msg:"its directory's number" int k (slot dir)

let pinned k =
  with_process "a live process while the program lives" "--live" @@ fun other ->
  not_equal ~msg:"its directory's number" int k (slot other)

let refused () =
  gpu ();
  alone @@ fun () ->
  with_process "a process where Metal made a device first" "--first-live"
  @@ fun dir ->
  equal ~msg:"its directory" string (normal (metal_dir ())) (normal dir)

(* The arguments that make this executable a process of the suite. *)
let modes =
  [
    "--hold";
    "--build";
    "--first";
    "--live";
    "--first-live";
    "--spawn";
    "--idle";
  ]

let () =
  (match Sys.argv with
  | [| _; mode |] when List.mem mode modes -> child mode
  | _ -> ());
  exit
    (run "rig_metal_cache"
       [
         test "no compile waits on another live process" no_wait;
         test
           "two live processes take distinct directories and release them for \
            reuse"
           reused;
         scoped with_pinned
           "a program a process starts holds its directory while it lives"
           pinned;
         test "a process where Metal made a device first keeps Metal's cache"
           refused;
       ])
