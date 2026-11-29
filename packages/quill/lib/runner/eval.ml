(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Quill_protocol

type capture = {
  start : unit -> unit;
  length : unit -> int;
  mark : mark -> unit;
  input : input -> unit;
  stop : unit -> unit;
}

(* Interfaces *)

(* The modules a cell can name: the embedded units that are not a library's
   internals ([Nx__Tensor]) or the compiler's ([CamlinternalFormat]). *)
let offered = ref []

let offered_modules units =
  let rec has_double_underscore u i =
    i + 1 < String.length u
    && ((u.[i] = '_' && u.[i + 1] = '_') || has_double_underscore u (i + 1))
  in
  let internal u =
    String.starts_with ~prefix:"Camlinternal" u || has_double_underscore u 0
  in
  List.filter (fun u -> not (internal u)) units |> List.sort String.compare

(* The findlib names of the libraries the runner links. *)
let linked = ref []

(* Displays *)

(* A display tag is the line [quill.display], a MIME line, an id line, then the
   bytes. *)
let display_line = "quill.display\n"

let parse_display tag =
  if not (String.starts_with ~prefix:display_line tag) then None
  else
    let n = String.length display_line in
    match String.index_from_opt tag n '\n' with
    | None -> None
    | Some i -> (
        match String.index_from_opt tag (i + 1) '\n' with
        | None -> None
        | Some j ->
            let mime = String.sub tag n (i - n) in
            let id = String.sub tag (i + 1) (j - i - 1) in
            Some (mime, id, String.sub tag (j + 1) (String.length tag - j - 1)))

(* The capture of the running cell. A tag is a mark, which Format emits once the
   text before it reached the formatter's output, so [length ()] is then the
   display's place, and the mark goes to quill before any byte after it. *)
let current = ref None

let display_stags send =
  let mark_open_stag = function
    | Format.String_tag tag -> (
        match (parse_display tag, !current) with
        | Some (mime, id, data), Some c ->
            send (Opened { at = c.length (); mime; id; data });
            ""
        | _ -> "")
    | _ -> ""
  in
  let mark_close_stag = function
    | Format.String_tag tag when Option.is_some (parse_display tag) -> (
        match !current with
        | Some c ->
            send (Closed (c.length ()));
            ""
        | None -> "")
    | _ -> ""
  in
  {
    Format.mark_open_stag;
    mark_close_stag;
    print_open_stag = ignore;
    print_close_stag = ignore;
  }

(* Reports *)

let report_to_string f =
  let b = Buffer.create 256 in
  let ppf = Format.formatter_of_buffer b in
  f ppf;
  Format.pp_print_flush ppf ();
  Buffer.contents b

let report exn =
  let text = report_to_string (fun ppf -> Location.report_exception ppf exn) in
  match exn with
  | Env.Error (Lookup_error (_, _, Unbound_module _)) ->
      text ^ "Modules this runner offers: " ^ String.concat ", " !offered ^ "\n"
  | _ -> text

(* The report of a phrase that raised, which the toplevel prints through
   [print_out_phrase]: it goes here instead of the cell's output. *)
let exception_report = Buffer.create 256

let divert_exceptions () =
  let default = !Toploop.print_out_phrase in
  let report_ppf = Format.formatter_of_buffer exception_report in
  Toploop.print_out_phrase :=
    fun ppf -> function
      | Outcometree.Ophr_exception _ as phrase ->
          default report_ppf phrase;
          Format.pp_print_flush report_ppf ()
      | phrase -> default ppf phrase

(* Answers name weak type variables as the runner numbers them, which a restore
   rolls back. *)
let rename_weak () =
  let default = !Toploop.print_out_phrase in
  Toploop.print_out_phrase :=
    fun ppf phrase -> default ppf (Globals.rename_weak phrase)

(* Phrases *)

let refused =
  [
    "load";
    "load_rec";
    "use";
    "mod_use";
    "use_output";
    "directory";
    "remove_directory";
  ]

let at loc fmt =
  Format.kasprintf
    (fun s -> Format.asprintf "%a:@\nError: %s@\n" Location.print_loc loc s)
    fmt

(* A failure: its report, and the bytes of the cell it names. *)
type failure = { report : string; span : (int * int) option }

(* [span loc] is the bytes of the running cell that [loc] names, when it names
   that cell: {!lexbuf} gives the cell's locations its name. *)
let span (loc : Location.t) =
  let first = loc.loc_start.pos_cnum and last = loc.loc_end.pos_cnum in
  let ours = loc.loc_start.pos_fname = !Location.input_name in
  if ours && 0 <= first && first < last then Some (first, last) else None

(* [located exn] is the bytes of the cell that the error [exn] names. *)
let located exn =
  match Location.error_of_exn exn with
  | Some (`Ok e) -> span e.main.loc
  | Some `Already_displayed | None -> None

let failed exn = { report = report exn; span = located exn }

type screened = Run | Skip | Fail of failure

(* [refuse loc fmt] fails the phrase at [loc] with the message [fmt]. *)
let refuse loc fmt =
  Format.kasprintf
    (fun s -> Fail { report = at loc "%s" s; span = span loc })
    fmt

(* [screen phrase] decides what to do with [phrase] before running it: a refused
   directive fails, and so does a [#require] of a library the runner does not
   link; a [#require] of one it links does nothing. *)
let screen (phrase : Parsetree.toplevel_phrase) =
  match phrase with
  | Ptop_dir { pdir_name = { txt; _ }; pdir_loc; _ } when List.mem txt refused
    ->
      refuse pdir_loc
        "#%s is not available: a cell sees exactly what the runner links." txt
  | Ptop_dir
      {
        pdir_name = { txt = "require"; _ };
        pdir_arg = Some { pdira_desc = Pdir_string lib; _ };
        pdir_loc;
      } ->
      if List.mem lib !linked then Skip
      else
        let links =
          match !linked with
          | [] -> "no library"
          | libs -> String.concat ", " libs
        in
        refuse pdir_loc "this runner does not link %s; it links %s." lib links
  | Ptop_dir { pdir_name = { txt = "require"; _ }; pdir_loc; _ } ->
      refuse pdir_loc
        "#require takes a library's name as a string, as in #require \"nx\"."
  | _ -> Run

let flush_formatters () =
  Format.pp_print_flush Format.std_formatter ();
  Format.pp_print_flush Format.err_formatter ()

(* [raised ~located phrase] is the failure of the exception [phrase] raised, at
   the phrase, whose location the report starts with when [located]: the
   toplevel prints none. *)
let raised ~located (phrase : Parsetree.toplevel_phrase) =
  let report = Buffer.contents exception_report in
  match phrase with
  | Ptop_def (first :: _ as items) ->
      let last = List.nth items (List.length items - 1) in
      let loc = { first.pstr_loc with loc_end = last.pstr_loc.loc_end } in
      let report =
        if not located then report
        else Format.asprintf "%a:@\n%s" Location.print_loc loc report
      in
      { report; span = span loc }
  | _ -> { report; span = None }

(* [track env phrase] mirrors in [Globals] what [phrase], a directive that ran,
   did to the toplevel's printers. *)
let track env (phrase : Parsetree.toplevel_phrase) =
  match phrase with
  | Ptop_dir
      {
        pdir_name = { txt = ("install_printer" | "remove_printer") as dir; _ };
        pdir_arg = Some { pdira_desc = Pdir_ident lid; _ };
        _;
      } -> (
      match Globals.printer env lid with
      | None -> ()
      | Some p ->
          if dir = "install_printer" then Globals.installed p
          else Globals.removed p)
  | _ -> ()

(* [execute ~located phrase] runs [phrase] and is its failure's report, if any.
   A directive reports its failure on the formatter it is given, or raises an
   error, which names the directive's argument when it has no location.

   [execute_phrase] raises when the phrase does not type or compile, and only
   then are its type variables undone, as the toplevel's loop does. When it
   returns [false], the phrase ran and raised: the types it fixed belong to
   values that exist, as [r] does after [r := [ 1.5 ]; raise Exit] on a weak
   [r], and undoing them would let a later phrase read [r] at another type. *)
let execute ~located phrase =
  let snapshot = Btype.snapshot () in
  Location.reset ();
  Buffer.clear exception_report;
  (* The report prints types, so it is made before they are undone. *)
  let rejected exn =
    let failure = failed exn in
    Btype.backtrack snapshot;
    Some failure
  in
  match phrase with
  | Parsetree.Ptop_dir { pdir_arg; pdir_loc; _ } -> (
      let b = Buffer.create 64 in
      let ppf = Format.formatter_of_buffer b in
      let env = !Toploop.toplevel_env in
      match Toploop.execute_phrase true ppf phrase with
      | ok ->
          Format.pp_print_flush ppf ();
          if ok then (
            track env phrase;
            print_string (Buffer.contents b);
            None)
          else Some { report = Buffer.contents b; span = span pdir_loc }
      | exception Location.Error ({ main; _ } as e)
        when Location.is_none main.loc ->
          let loc =
            Option.fold ~none:main.loc
              ~some:(fun (a : Parsetree.directive_argument) -> a.pdira_loc)
              pdir_arg
          in
          rejected (Location.Error { e with main = { main with loc } })
      | exception exn -> rejected exn)
  | Ptop_def items -> (
      let checked = Parsetree.Ptop_def (Stop.checked items) in
      match Toploop.execute_phrase true Format.std_formatter checked with
      | true -> None
      | false -> Some (raised ~located phrase)
      | exception exn -> rejected exn)

(* Stop *)

(* [stopping] is set when Stop, a SIGINT, reaches the runner during a cell.
   [Sys.Break] is raised only while a phrase's code runs, when the toplevel
   catches it as that phrase's exception; outside that code, in printing or
   between phrases, the cell stops before its next phrase, and in typing at the
   start of that phrase's code ({!Stop}). *)
let stopping = ref false

(* A Stop that reaches the runner while it sends a mark or an input is raised
   once it is sent, so that quill never reads half a message. *)
let sending = ref false
let deferred = ref false
let break () = if !sending then deferred := true else raise Sys.Break

let interrupt _ =
  stopping := true;
  if !Toploop.may_trace then break () else Stop.miss ()

let send deliver =
  match !current with
  | None -> ()
  | Some c ->
      sending := true;
      Fun.protect ~finally:(fun () -> sending := false) (fun () -> deliver c);
      if !deferred then begin
        deferred := false;
        raise Sys.Break
      end

let watch_displays ppf =
  Format.pp_set_mark_tags ppf true;
  Format.pp_set_formatter_stag_functions ppf
    (display_stags (fun m -> send (fun c -> c.mark m)))

(* A cell reads as a script does: phrases need no [;;] between them, and a
   syntax error anywhere stops the cell before any phrase runs. Each phrase
   reads names in the environment before it. *)
let before_phrase = ref ignore

let phrases ~located lexbuf =
  let reads = ref [] in
  let rec run = function
    | [] -> None
    | _ when !stopping -> None
    | phrase :: rest -> (
        !before_phrase ();
        reads := Reads.of_phrase !Toploop.toplevel_env phrase @ !reads;
        let error =
          match screen phrase with
          | Run -> execute ~located phrase
          | Skip -> None
          | Fail failure -> Some failure
        in
        flush_formatters ();
        match error with None -> run rest | Some _ -> error)
  in
  let error =
    match !Toploop.parse_use_file lexbuf with
    | phrases -> run phrases
    | exception exn -> Some (failed exn)
  in
  (error, !reads)

(* Waits *)

let exception_text exn =
  Buffer.clear exception_report;
  let direct =
    report_to_string (fun ppf -> Toploop.print_exception_outcome ppf exn)
  in
  direct ^ Buffer.contents exception_report

(* [drain w] calls the wait [w] until it returns, and is the report of each
   failure it raised, oldest first. A wait raises each failure once, so the
   calls end, and none of this cell's failures is left to raise in the next.
   Once Stop has reached the cell, a failure ends the calls, so that a wait that
   keeps raising stops with its cell. *)
let drain w =
  let rec go reports =
    match w () with
    | () -> List.rev reports
    | exception exn ->
        let reports = exception_text exn :: reports in
        if !stopping then List.rev reports else go reports
  in
  go []

(* Every cell ends with the waits, so that work it started and a failure that
   work raises belong to it. *)
let wait () = List.concat_map drain (Hooks.wait ())

(* Locations name the cell and count its lines from 1. A [.fails] cell's
   locations name the toplevel's own input, which prints them as [Line 1,
   characters 8-9]. *)
let lexbuf (c : cell) =
  let lexbuf = Lexing.from_string c.source in
  let file = if c.fails then "//toplevel//" else c.name in
  Location.init lexbuf file;
  Location.input_name := file;
  lexbuf

let unstop () =
  stopping := false;
  deferred := false;
  Stop.clear ()

let cell capture ~values c =
  let lexbuf = lexbuf c in
  (* A read goes to quill as the cell makes it, so that a cell whose runner dies
     after it still shows it. *)
  Quill.Session.set ~read:(fun r -> send (fun c -> c.input r)) values;
  current := Some capture;
  capture.start ();
  let failure, reads = phrases ~located:(not c.fails) lexbuf in
  let waited = wait () in
  flush_formatters ();
  capture.stop ();
  current := None;
  let reports = Option.to_list (Option.map (fun f -> f.report) failure) in
  let error =
    match reports @ waited with
    | [] -> None
    | reports -> Some (String.concat "" reports)
  in
  let at = Option.bind failure (fun f -> f.span) in
  ({ error; at; stopped = !stopping }, reads)

(* Setup *)

let init ~interfaces ~libraries =
  offered := offered_modules (Interfaces.install interfaces);
  Stop.install ();
  linked := libraries;
  Topeval.init ();
  Toploop.initialize_toplevel_env ();
  Location.input_lexbuf := None;
  Location.input_phrase_buffer := None;
  divert_exceptions ();
  rename_weak ();
  Paths.install ();
  watch_displays Format.std_formatter;
  watch_displays Format.err_formatter;
  (* Stop is SIGINT, whatever mask the runner inherits from the thread that
     started it. *)
  Sys.set_signal Sys.sigint (Signal_handle interrupt);
  if not Sys.win32 then ignore (Unix.sigprocmask SIG_UNBLOCK [ Sys.sigint ])

(* Printers *)

let install_printer name =
  let b = Buffer.create 64 in
  let ppf = Format.formatter_of_buffer b in
  let ok =
    match Longident.unflatten (String.split_on_char '.' name) with
    | None -> false
    | Some lid ->
        let phrase =
          Parsetree.Ptop_dir
            {
              pdir_name = Location.mknoloc "install_printer";
              pdir_arg =
                Some { pdira_desc = Pdir_ident lid; pdira_loc = Location.none };
              pdir_loc = Location.none;
            }
        in
        let ok = Toploop.execute_phrase false ppf phrase in
        if ok then track !Toploop.toplevel_env phrase;
        ok
  in
  Format.pp_print_flush ppf ();
  if ok then Ok ()
  else
    Error
      (Printf.sprintf "printer %s: %s" name (String.trim (Buffer.contents b)))

let unique names =
  List.rev
    (List.fold_left
       (fun acc n -> if List.mem n acc then acc else n :: acc)
       [] names)

let install ~printers =
  let failure name =
    match install_printer name with Ok () -> None | Error e -> Some e
  in
  match List.filter_map failure (unique printers) @ Hooks.start () with
  | [] -> Ok ()
  | errors -> Error (String.concat "\n" errors)
