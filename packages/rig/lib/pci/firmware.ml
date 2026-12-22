(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf
let digest s = Digest.BLAKE256.to_hex (Digest.BLAKE256.string s)

(* A file's identity: rewriting it changes its size or its modification time,
   replacing it its inode. *)
type identity = { dev : int; ino : int; size : int; mtime : float }

let identity (st : Unix.stats) =
  { dev = st.st_dev; ino = st.st_ino; size = st.st_size; mtime = st.st_mtime }

let same a b =
  a.dev = b.dev && a.ino = b.ino && a.size = b.size
  && Float.equal a.mtime b.mtime

(* By file and pinned digest. *)
module Images = Map.Make (struct
  type t = string * string

  let compare (f, d) (f', d') =
    match String.compare f f' with 0 -> String.compare d d' | c -> c
end)

(* The images found, with the identity their file had when it was read: while
   the file keeps it, a find gives the image again unread. Two finds at once may
   each read a file, for the same bytes. *)
let found : (identity * string) Images.t Atomic.t = Atomic.make Images.empty

let rec remember key image =
  let l = Atomic.get found in
  if not (Atomic.compare_and_set found l (Images.add key image l)) then
    remember key image

(* What [file] holds for the image of digest [pinned]: [`Absent] if it does not
   exist, [`Unreadable why] if it cannot be read, [why] the system's "FILE:
   cause". *)
let look file ~pinned =
  match Unix.stat file with
  | exception Unix.Unix_error ((ENOENT | ENOTDIR), _, _) -> `Absent
  | exception Unix.Unix_error (e, _, _) ->
      `Unreadable (strf "%s: %s" file (Unix.error_message e))
  | st -> (
      let id = identity st in
      match Images.find_opt (file, pinned) (Atomic.get found) with
      | Some (id', s) when same id' id -> `Image s
      | _ -> (
          match In_channel.with_open_bin file In_channel.input_all with
          | exception Sys_error why -> `Unreadable why
          | s when digest s = pinned ->
              remember (file, pinned) (id, s);
              `Image s
          | _ -> `Other))

type image = { path : string; contents : string }

let missing dirs name ~digest others unreadable =
  let others =
    match others with
    | [] -> ""
    | l -> "; another digest in " ^ String.concat ", " (List.rev l)
  in
  let unreadable =
    String.concat "" (List.rev_map (fun why -> "; reading " ^ why) unreadable)
  in
  strf "%s with digest %s is in none of [%s]%s%s" name digest
    (String.concat ", " dirs) others unreadable

let find dirs name ~digest:pinned =
  let rec go others unreadable = function
    | [] -> Error (missing dirs name ~digest:pinned others unreadable)
    | dir :: rest -> (
        let file = Filename.concat dir name in
        match look file ~pinned with
        | `Image contents -> Ok { path = file; contents }
        | `Other -> go (file :: others) unreadable rest
        | `Absent -> go others unreadable rest
        | `Unreadable why -> go others (why :: unreadable) rest)
  in
  go [] [] dirs

(* XDG's base directory specification ignores a variable that is empty or
   relative. *)
let absolute var =
  match Sys.getenv_opt var with
  | Some d when d <> "" && not (Filename.is_relative d) -> Some d
  | _ -> None

let directory () =
  match absolute "XDG_DATA_HOME" with
  | Some data -> Some (Filename.concat data "rig/firmware")
  | None ->
      Option.map
        (fun home -> Filename.concat home ".local/share/rig/firmware")
        (absolute "HOME")
