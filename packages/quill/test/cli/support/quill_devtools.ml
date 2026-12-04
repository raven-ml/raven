(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type t = {
  pid : int;
  profile : string; (* Chrome's user data directory, removed on close. *)
  log : string; (* Chrome's standard error, in [profile]. *)
  commands : Unix.file_descr;
  replies : Unix.file_descr;
  mutable pending : string; (* Bytes read past the last message. *)
  mutable last : int; (* The last command's id. *)
  mutable events : Jsont.json list; (* The events read, latest first. *)
}

(* Finding Chrome *)

let mac = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
let names = [ "google-chrome"; "chromium"; "chromium-browser" ]

let on_path name =
  let dirs =
    String.split_on_char ':' (Option.value ~default:"" (Sys.getenv_opt "PATH"))
  in
  List.find_map
    (fun dir ->
      let file = Filename.concat dir name in
      if dir <> "" && Sys.file_exists file then Some file else None)
    dirs

let find () =
  match Sys.getenv_opt "QUILL_TEST_CHROME" with
  | Some file when Sys.file_exists file -> Ok file
  | Some file ->
      Error
        (Printf.sprintf "QUILL_TEST_CHROME names %s, which does not exist" file)
  | None -> (
      let found =
        if Sys.file_exists mac then Some mac else List.find_map on_path names
      in
      match found with
      | Some file -> Ok file
      | None ->
          Error
            (Printf.sprintf
               "no Chrome: QUILL_TEST_CHROME is unset, %s does not exist, and \
                none of %s is on PATH"
               mac (String.concat ", " names)))

(* Starting and stopping *)

(* The shell moves the pipes to the descriptors Chrome reads and writes, so that
   this process, whose threads serve pages, does not fork. *)
let script = {|exec "$0" "$@" 3<&0 4>&1 0</dev/null 1>/dev/null|}

(* Chrome headless on Linux finds no input device, so its pages see no pointer,
   as the media features [pointer] and [hover] say, and a control shown only on
   hover takes no click. The suite clicks as a desktop user does, so Chrome
   reports a fine pointer that hovers, as it does headless on macOS. In Blink's
   settings, pointer type 4 is fine and hover type 2 hovers. *)
let mouse =
  "--blink-settings="
  ^ String.concat ","
      [
        "primaryPointerType=4";
        "availablePointerTypes=4";
        "primaryHoverType=2";
        "availableHoverTypes=2";
      ]

(* Chrome's sandbox confines pages from the web. This Chrome loads only
   about:blank and the pages the suite's own quill serves, so it runs without
   one, which also lets it start where no sandbox can: as root, or inside
   another sandbox, such as opam's build sandbox on Ubuntu 24.04, where Chrome
   exits with "No usable sandbox!". *)
let flags profile =
  [
    "--headless=new";
    "--remote-debugging-pipe";
    "--no-first-run";
    "--no-default-browser-check";
    "--no-sandbox";
    mouse;
    "--user-data-dir=" ^ profile;
    "about:blank";
  ]

(* On Linux, Chrome writes to the XDG directories, under HOME by default: the
   database of its crash reporter and, through Google Chrome's launcher script,
   the desktop's application files. Where HOME is read-only, as in opam's build
   sandbox, Chrome's crash reporter finds no database and Chrome exits. So
   Chrome's XDG directories are in its profile. *)
let xdg = [ "XDG_CONFIG_HOME"; "XDG_CACHE_HOME"; "XDG_DATA_HOME" ]

let env profile =
  let ours v =
    List.exists (fun x -> String.starts_with ~prefix:(x ^ "=") v) xdg
  in
  let dir x = x ^ "=" ^ Filename.concat profile x in
  let others =
    List.filter (fun v -> not (ours v)) (Array.to_list (Unix.environment ()))
  in
  Array.of_list (List.map dir xdg @ others)

let start chrome =
  (* A write to a Chrome that died fails with EPIPE, and the test says so. *)
  Sys.set_signal Sys.sigpipe (Signal_handle ignore);
  let profile = Filename.temp_dir "quill-chrome" "" in
  let log = Filename.concat profile "stderr" in
  let to_chrome, commands = Unix.pipe ~cloexec:true () in
  let replies, from_chrome = Unix.pipe ~cloexec:true () in
  let err = Unix.openfile log [ O_WRONLY; O_CREAT; O_CLOEXEC ] 0o600 in
  let argv =
    Array.of_list ("/bin/sh" :: "-c" :: script :: chrome :: flags profile)
  in
  let pid =
    Unix.create_process_env "/bin/sh" argv (env profile) to_chrome from_chrome
      err
  in
  List.iter Unix.close [ to_chrome; from_chrome; err ];
  { pid; profile; log; commands; replies; pending = ""; last = 0; events = [] }

let rec remove path =
  match (Unix.lstat path).st_kind with
  | S_DIR ->
      Array.iter
        (fun name -> remove (Filename.concat path name))
        (Sys.readdir path);
      Unix.rmdir path
  | _ -> Sys.remove path
  | exception Unix.Unix_error (ENOENT, _, _) -> ()

(* Chrome exits once its pipe closes; one that has not after [reap_wait] seconds
   is killed. *)
let reap_wait = 5.

let close t =
  Unix.close t.commands;
  Unix.close t.replies;
  let deadline = Unix.gettimeofday () +. reap_wait in
  let rec reap () =
    match Unix.waitpid [ WNOHANG ] t.pid with
    | 0, _ when Unix.gettimeofday () < deadline ->
        Unix.sleepf 0.02;
        reap ()
    | 0, _ ->
        Unix.kill t.pid Sys.sigkill;
        ignore (Unix.waitpid [] t.pid)
    | _ -> ()
  in
  reap ();
  remove t.profile

(* Messages *)

let null = Jsont.Json.null ()

let member name = function
  | Jsont.Object (mems, _) -> (
      match Jsont.Json.find_mem name mems with Some (_, v) -> v | None -> null)
  | _ -> null

let show v = Format.asprintf "%a" Jsont.pp_json v

(* How many of the last bytes of Chrome's standard error a failure shows. A
   fatal error's message and stack fit. *)
let last_words = 4096

(* [fail t what] fails the test with [what] and how Chrome's standard error
   ends, which says why a Chrome died. *)
let fail t what =
  let s = In_channel.with_open_bin t.log In_channel.input_all in
  let n = String.length s in
  let s =
    if n <= last_words then s else String.sub s (n - last_words) last_words
  in
  Windtrap.failf "%s. Chrome's standard error ends:\n%s" what s

let chunk = Bytes.create 65536

(* [message t] is Chrome's next message. It waits as long as Chrome takes: the
   test's timeout bounds a Chrome that hangs. *)
let rec message t =
  match String.index_opt t.pending '\000' with
  | Some i -> (
      let m = String.sub t.pending 0 i in
      t.pending <- String.sub t.pending (i + 1) (String.length t.pending - i - 1);
      match Jsont_bytesrw.decode_string Jsont.json m with
      | Ok v -> v
      | Error e -> failwith (Printf.sprintf "Chrome sent %S: %s" m e))
  | None -> (
      match Unix.read t.replies chunk 0 (Bytes.length chunk) with
      | 0 -> fail t "Chrome closed its pipe"
      | n ->
          t.pending <- t.pending ^ Bytes.sub_string chunk 0 n;
          message t
      | exception Unix.Unix_error (EINTR, _, _) -> message t)

let rec write_all fd s at =
  if at < String.length s then
    write_all fd s (at + Unix.write_substring fd s at (String.length s - at))

let encode v =
  match Jsont_bytesrw.encode_string Jsont.json v with
  | Ok s -> s
  | Error e -> failwith e

let is_reply id m =
  match member "id" m with
  | Jsont.Number (n, _) -> n = float_of_int id
  | _ -> false

let call ?session t meth params =
  t.last <- t.last + 1;
  let id = t.last in
  let field (name, v) = Jsont.Json.mem (Jsont.Json.name name) v in
  let session =
    Option.fold ~none:[]
      ~some:(fun s -> [ ("sessionId", Jsont.Json.string s) ])
      session
  in
  let command =
    [
      ("id", Jsont.Json.int id);
      ("method", Jsont.Json.string meth);
      ("params", Jsont.Json.object' (List.map field params));
    ]
    @ session
  in
  (match
     write_all t.commands
       (encode (Jsont.Json.object' (List.map field command)) ^ "\000")
       0
   with
  | () -> ()
  | exception Unix.Unix_error (EPIPE, _, _) -> fail t "Chrome closed its pipe");
  let rec answer () =
    let m = message t in
    if not (is_reply id m) then begin
      t.events <- m :: t.events;
      answer ()
    end
    else
      match member "error" m with
      | Jsont.Null _ -> member "result" m
      | e -> failwith (Printf.sprintf "%s: %s" meth (show e))
  in
  answer ()

let drain t =
  let events = List.rev t.events in
  t.events <- [];
  events
