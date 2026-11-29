(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let child_argument = "--quill-runner"
let version = 8

type cell = { name : string; source : string; fails : bool }

type mark =
  | Opened of { at : int; mime : string; id : string; data : string }
  | Closed of int

type output =
  | Text of string
  | Display of { mime : string; id : string; data : string; text : string }

type input = Quill.Session.read
type ended = { error : string option; at : (int * int) option; stopped : bool }

type request =
  | Run of { cell : cell; unstop : bool; values : (string * string) list }
  | Restore of { cell : int; cells : string list }
  | Forget of int

type moved =
  | Changed of { name : string; bound : int; by : int option }
  | Unobservable of { name : string; bound : int }
  | Retyped of { name : string; bound : int }

type reply =
  | Ready of (string list, string) result
  | Mark of mark
  | Input of input
  | Ran of ended
  | Restored of { kept : int; moved : moved option }
  | Replace of string
  | Forgot

(* Outputs *)

(* A capture is cut as it grows. Outputs that more bytes cannot change are
   final: their marks are dropped, and a display with the id of a final one
   takes its place, so a figure drawn again keeps only its last data. The rest,
   from [from] on, is cut again at each [shown]. *)
type cut = {
  text : Buffer.t; (* The capture's bytes from [base] on. *)
  mutable base : int;
  mutable len : int; (* The capture's bytes fed. *)
  marks : mark Queue.t; (* The marks of the outputs not final. *)
  mutable from : int; (* Where the outputs not final start. *)
  mutable final : output array;
  mutable count : int; (* The final outputs, in [final]. *)
  slots : (string, int) Hashtbl.t; (* The final display of each id. *)
}

(* An output cut from the capture, whether it is final, where the cut resumes
   after it, and the marks taken up to its end. *)
type piece = { out : output; is_final : bool; resume : int; taken : int }

(* The bytes dropped at once from the start of [text]. *)
let compact_bytes = 65536

let cut () =
  {
    text = Buffer.create 256;
    base = 0;
    len = 0;
    marks = Queue.create ();
    from = 0;
    final = [||];
    count = 0;
    slots = Hashtbl.create 8;
  }

let mark c m = Queue.add m c.marks

let feed c s =
  Buffer.add_string c.text s;
  c.len <- c.len + String.length s

let byte c i = Buffer.nth c.text (i - c.base)
let sub c a b = Buffer.sub c.text (a - c.base) (b - a)

(* [unblank c from e] is where the bytes from [from] to [e] end without the
   spaces and tabs that end them: Format writes the space or the indent of a
   break before a display's tag, which is laid out on its own. *)
let rec unblank c from e =
  if e > from && (byte c (e - 1) = ' ' || byte c (e - 1) = '\t') then
    unblank c from (e - 1)
  else e

(* [pieces c] cuts the capture from [c.from] at the marks it reached. *)
let pieces c =
  let len = c.len in
  let reached =
    Queue.fold
      (fun acc m ->
        match m with
        | (Opened { at; _ } | Closed at) when at <= len -> m :: acc
        | _ -> acc)
      [] c.marks
    |> List.rev
  in
  let rec outside acc from taken = function
    | [] ->
        let rest =
          if len > from then
            [
              {
                out = Text (sub c from len);
                is_final = false;
                resume = len;
                taken;
              };
            ]
          else []
        in
        List.rev_append acc rest
    | Closed _ :: rest -> outside acc from (taken + 1) rest
    | Opened { at; mime; id; data } :: rest ->
        let e = unblank c from at in
        let acc =
          if e > from then
            { out = Text (sub c from e); is_final = true; resume = at; taken }
            :: acc
          else acc
        in
        inside acc (at, mime, id, data) 0 (taken + 1) rest
  and inside acc ((at, mime, id, data) as opened) depth taken = function
    | [] ->
        let out = Display { mime; id; data; text = sub c at len } in
        List.rev ({ out; is_final = false; resume = len; taken } :: acc)
    | Opened _ :: rest -> inside acc opened (depth + 1) (taken + 1) rest
    | Closed stop :: rest when depth = 0 ->
        (* The line feed after a display, [\n] or [\r\n], ends the display's
           line: the one a toplevel prints after an answer is not text. A lone
           [\r] at the end may yet be the start of one. *)
        let cr = stop < len && byte c stop = '\r' in
        let feed =
          if stop < len && byte c stop = '\n' then 1
          else if cr && stop + 1 < len && byte c (stop + 1) = '\n' then 2
          else 0
        in
        let is_final = stop < len && not (cr && stop + 1 = len) in
        let out = Display { mime; id; data; text = sub c at stop } in
        let resume = stop + feed in
        let piece = { out; is_final; resume; taken = taken + 1 } in
        outside (piece :: acc) resume (taken + 1) rest
    | Closed _ :: rest -> inside acc opened (depth - 1) (taken + 1) rest
  in
  outside [] c.from 0 reached

let named = function Display { id; _ } when id <> "" -> Some id | _ -> None

let place c out =
  match Option.bind (named out) (Hashtbl.find_opt c.slots) with
  | Some i -> c.final.(i) <- out
  | None ->
      if c.count = Array.length c.final then begin
        let grown = Array.make (max 8 (2 * c.count)) out in
        Array.blit c.final 0 grown 0 c.count;
        c.final <- grown
      end;
      c.final.(c.count) <- out;
      Option.iter (fun id -> Hashtbl.add c.slots id c.count) (named out);
      c.count <- c.count + 1

(* [settle c] makes final the pieces that more bytes cannot change, and is the
   others. *)
let settle c =
  let rec go taken = function
    | p :: rest when p.is_final ->
        place c p.out;
        c.from <- p.resume;
        go p.taken rest
    | rest ->
        for _ = 1 to taken do
          Queue.drop c.marks
        done;
        rest
  in
  let rest = go 0 (pieces c) in
  if c.from - c.base > compact_bytes then begin
    let bytes = sub c c.from c.len in
    Buffer.reset c.text;
    Buffer.add_string c.text bytes;
    c.base <- c.from
  end;
  List.map (fun p -> p.out) rest

(* Each id shows once, in the place of its first display, in the state of its
   last. *)
let shown c =
  let rest = settle c in
  let latest = Hashtbl.create 8 in
  List.iter
    (fun o -> Option.iter (fun id -> Hashtbl.replace latest id o) (named o))
    rest;
  let final =
    List.init c.count (fun i ->
        let o = c.final.(i) in
        match Option.bind (named o) (Hashtbl.find_opt latest) with
        | Some l -> l
        | None -> o)
  in
  let seen = Hashtbl.create 8 in
  let tail =
    List.filter_map
      (fun o ->
        match named o with
        | None -> Some o
        | Some id when Hashtbl.mem c.slots id || Hashtbl.mem seen id -> None
        | Some id ->
            Hashtbl.add seen id ();
            Hashtbl.find_opt latest id)
      rest
  in
  final @ tail

let outputs text marks =
  let c = cut () in
  List.iter (mark c) marks;
  feed c text;
  shown c

(* Version line *)

let version_prefix = "quill-runner "

(* A line that is not a runner's can be anything; a report shows its start. *)
let max_shown = 60

let write_version oc =
  output_string oc (version_prefix ^ string_of_int version ^ "\n");
  flush oc

let check_version line =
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

let read_version ic = check_version (input_line ic)

(* Messages *)

let write oc v =
  Marshal.to_channel oc v [];
  flush oc

let write_request oc (r : request) = write oc r
let read_request ic : request = input_value ic
let write_reply oc (r : reply) = write oc r
let read_reply ic : reply = input_value ic
