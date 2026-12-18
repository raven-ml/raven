(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf

type image = { path : string; digest : string; url : string }

(* A path of the list names a file under DIR: relative, no segment empty, [.] or
   [..]. *)
let confined p =
  Filename.is_relative p
  && List.for_all
       (fun s -> s <> "" && s <> "." && s <> "..")
       (String.split_on_char '/' p)

let images list =
  let image l =
    if l = "" || l.[0] = '#' then None
    else
      match String.split_on_char '\t' l with
      | [ path; digest; url ] when confined path -> Some { path; digest; url }
      | _ -> invalid_arg ("Firmware.images: " ^ l)
  in
  List.filter_map image (String.split_on_char '\n' list)

let fail why =
  Proc.write Unix.stderr ("rig: " ^ why ^ "\n");
  exit 123

let contents file =
  try Some (In_channel.with_open_bin file In_channel.input_all)
  with Sys_error _ -> None

let rec waitpid pid =
  try snd (Unix.waitpid [] pid)
  with Unix.Unix_error (Unix.EINTR, _, _) -> waitpid pid

(* curl writes the image on a pipe, so that a download with another digest
   reaches no file. A transfer that stalls for 60 s fails, however large the
   image. [-q] first: curl reads no ~/.curlrc, whose options, such as [-i] or
   [-o], would change what reaches the pipe. *)
let download url =
  let r, w = Proc.pipe () in
  let args =
    [|
      "curl"; "-q"; "-fsSL"; "--speed-limit"; "1"; "--speed-time"; "60"; url;
    |]
  in
  let pid =
    try
      Proc.spawn "curl" args ~stdin:Unix.stdin ~stdout:w ~stderr:Unix.stderr
    with
    | Unix.Unix_error (Unix.ENOENT, _, _) ->
        fail "curl is not on PATH; rig firmware downloads with it"
    | Unix.Unix_error (e, _, _) -> fail ("curl: " ^ Unix.error_message e)
  in
  Unix.close w;
  let buf = Buffer.create 65536 and chunk = Bytes.create 65536 in
  let rec read () =
    match Unix.read r chunk 0 (Bytes.length chunk) with
    | 0 -> ()
    | n ->
        Buffer.add_subbytes buf chunk 0 n;
        read ()
    | exception Unix.Unix_error (Unix.EINTR, _, _) -> read ()
  in
  read ();
  Unix.close r;
  match waitpid pid with
  | Unix.WEXITED 0 -> Ok (Buffer.contents buf)
  | st -> Error ("curl " ^ Proc.cause st)

let rec mkdir_p dir =
  if not (Sys.file_exists dir) then begin
    mkdir_p (Filename.dirname dir);
    Sys.mkdir dir 0o755
  end

(* Only a refused rename by the disk identifies a file we may remove. A writer
   or signal handler can raise its own rename error. *)
let write file data =
  let exception Write of string in
  let prepare dir = try mkdir_p dir with Sys_error why -> raise (Write why) in
  let put fd =
    try ignore (Unix.write_substring fd data 0 (String.length data))
    with Unix.Unix_error (e, _, _) ->
      raise (Write (strf "%s: %s" file (Unix.error_message e)))
  in
  match
    prepare (Filename.dirname file);
    Rig_disk.try_replace ~perm:0o644 file put
  with
  | Ok () -> Ok ()
  | exception Write why -> Error why
  | Error (`Rename (e, part)) -> (
      let why = strf "cannot replace %s: %s" file (Unix.error_message e) in
      match Unix.unlink part with
      | () -> Error why
      | exception Unix.Unix_error (err, _, _) ->
          Error
            (strf "%s; cannot remove %s: %s" why part (Unix.error_message err)))
  | Error (`Directory (e, dir)) ->
      Error
        (strf "%s: written, but its directory %s could not be synced: %s" file
           dir (Unix.error_message e))
  | Error (`File (e, _, _)) -> Error (strf "%s: %s" file (Unix.error_message e))

let fetched i file =
  match download i.url with
  | Error _ as e -> e
  | Ok data ->
      let got = Rig_pci.Firmware.digest data in
      if got <> i.digest then
        Error (strf "the download's digest is %s; the pin is %s" got i.digest)
      else write file data

(* Each image is fetched in turn, the failures said as they come. *)
let fetch list dir =
  let dir =
    match dir with
    | Some d -> d
    | None -> (
        match Rig_pci.Firmware.directory () with
        | Some d -> d
        | None ->
            fail
              "no DIR, and neither XDG_DATA_HOME nor HOME is an absolute path")
  in
  let image ok i =
    let file = Filename.concat dir i.path in
    match contents file with
    | Some s when Rig_pci.Firmware.digest s = i.digest ->
        print_endline ("kept " ^ i.path);
        ok
    | _ -> (
        match fetched i file with
        | Ok () ->
            print_endline ("fetched " ^ i.path);
            ok
        | Error why ->
            Proc.write Unix.stderr (strf "rig: %s: %s\n" i.path why);
            false)
  in
  exit (if List.fold_left image true (images list) then 0 else 123)
