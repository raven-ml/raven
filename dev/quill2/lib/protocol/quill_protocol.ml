(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let child_argument = "--quill-runner"
let version = 2

type cell = { file : string; line : int; source : string; fails : bool }

type output =
  | Text of string
  | Display of { mime : string; data : string; text : string }

type outcome = { outputs : output list; error : string option; stopped : bool }

type request =
  | Run of cell
  | Restore of { cell : int; cells : string list }
  | Forget of int

type moved =
  | Changed of { name : string; bound : int; by : int option }
  | Unobservable of { name : string; bound : int }
  | Retyped of { name : string; bound : int }

type reply =
  | Ready of (string list, string) result
  | Ran of outcome
  | Restored of { kept : int; moved : moved option }
  | Replace of string
  | Forgot

(* Version line *)

let version_prefix = "quill-runner "

(* A line that is not a runner's can be anything; a report shows its start. *)
let max_shown = 60

let write_version oc =
  output_string oc (version_prefix ^ string_of_int version ^ "\n");
  flush oc

let read_version ic =
  let line = input_line ic in
  match String.starts_with ~prefix:version_prefix line with
  | false ->
      let shown =
        if String.length line > max_shown then String.sub line 0 max_shown ^ "…"
        else line
      in
      Error (Printf.sprintf "is not a quill runner: its first line is %S" shown)
  | true ->
      let theirs =
        String.sub line
          (String.length version_prefix)
          (String.length line - String.length version_prefix)
      in
      if theirs = string_of_int version then Ok ()
      else
        Error
          (Printf.sprintf
             "speaks version %s of quill's runner protocol and this quill \
              speaks version %d: rebuild it against this quill"
             theirs version)

(* Messages *)

let write oc v =
  Marshal.to_channel oc v [];
  flush oc

let write_request oc (r : request) = write oc r
let read_request ic : request = input_value ic
let write_reply oc (r : reply) = write oc r
let read_reply ic : reply = input_value ic
