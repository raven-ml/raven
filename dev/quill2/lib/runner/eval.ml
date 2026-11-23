(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Quill_protocol

type capture = {
  start : unit -> unit;
  length : unit -> int;
  stop : unit -> string;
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

(* A display tag is the line [quill.display], a MIME line, then the bytes. *)
let display_line = "quill.display\n"

let parse_display tag =
  if not (String.starts_with ~prefix:display_line tag) then None
  else
    let n = String.length display_line in
    let rest = String.sub tag n (String.length tag - n) in
    match String.index_opt rest '\n' with
    | None -> None
    | Some i ->
        let data = String.sub rest (i + 1) (String.length rest - i - 1) in
        Some (String.sub rest 0 i, data)

(* Where display tags opened and closed in the capture, the latest first. A tag
   is a mark, which Format emits once the text before it reached the formatter's
   output, so [length ()] is then the display's place. *)
type mark = Open of { at : int; mime : string; data : string } | Close of int

let marks = ref []
let capture_length = ref (fun () -> 0)

let display_stags =
  let mark_open_stag = function
    | Format.String_tag tag -> (
        match parse_display tag with
        | Some (mime, data) ->
            marks := Open { at = !capture_length (); mime; data } :: !marks;
            ""
        | None -> "")
    | _ -> ""
  in
  let mark_close_stag = function
    | Format.String_tag tag when Option.is_some (parse_display tag) ->
        marks := Close (!capture_length ()) :: !marks;
        ""
    | _ -> ""
  in
  {
    Format.mark_open_stag;
    mark_close_stag;
    print_open_stag = ignore;
    print_close_stag = ignore;
  }

let watch_displays ppf =
  Format.pp_set_mark_tags ppf true;
  Format.pp_set_formatter_stag_functions ppf display_stags

(* [outputs text marks] cuts [text] at the displays [marks] place in it. The
   text inside a display's tag is its [text]; a display inside another is part
   of the outer one's text. A tag still open at the end runs to it. *)
let outputs text marks =
  let len = String.length text in
  let sub a b = String.sub text a (b - a) in
  let add_text acc a b = if b > a then Text (sub a b) :: acc else acc in
  let rec outside acc from = function
    | [] -> List.rev (add_text acc from len)
    | Close _ :: rest -> outside acc from rest
    | Open { at; mime; data } :: rest ->
        inside (add_text acc from at) (at, mime, data) 0 rest
  and inside acc ((at, mime, data) as open_) depth = function
    | [] -> List.rev (Display { mime; data; text = sub at len } :: acc)
    | Open _ :: rest -> inside acc open_ (depth + 1) rest
    | Close stop :: rest when depth = 0 ->
        (* A display alone on its line takes the line with it: the newline
           printed after [Format.printf "%a@." pp v] is not text. *)
        let alone =
          (at = 0 || text.[at - 1] = '\n') && stop < len && text.[stop] = '\n'
        in
        let resume = if alone then stop + 1 else stop in
        outside (Display { mime; data; text = sub at stop } :: acc) resume rest
    | Close _ :: rest -> inside acc open_ (depth - 1) rest
  in
  outside [] 0 marks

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

type screened = Run | Skip | Fail of string

(* [screen phrase] decides what to do with [phrase] before running it: a refused
   directive fails, and so does a [#require] of a library the runner does not
   link; a [#require] of one it links does nothing. *)
let screen (phrase : Parsetree.toplevel_phrase) =
  match phrase with
  | Ptop_dir { pdir_name = { txt; _ }; pdir_loc; _ } when List.mem txt refused
    ->
      Fail
        (at pdir_loc
           "#%s is not available: a cell sees exactly what the runner links."
           txt)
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
        Fail
          (at pdir_loc "this runner does not link %s; it links %s." lib links)
  | Ptop_dir { pdir_name = { txt = "require"; _ }; pdir_loc; _ } ->
      Fail
        (at pdir_loc
           "#require takes a library's name as a string, as in #require \"nx\".")
  | _ -> Run

let flush_formatters () =
  Format.pp_print_flush Format.std_formatter ();
  Format.pp_print_flush Format.err_formatter ()

(* [raised ~located phrase] is the report of the exception [phrase] raised,
   after the phrase's location when [located]: the toplevel prints none. *)
let raised ~located (phrase : Parsetree.toplevel_phrase) =
  let report = Buffer.contents exception_report in
  match phrase with
  | Ptop_def (first :: _ as items) when located ->
      let last = List.nth items (List.length items - 1) in
      let loc = { first.pstr_loc with loc_end = last.pstr_loc.loc_end } in
      Format.asprintf "%a:@\n%s" Location.print_loc loc report
  | _ -> report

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
   A directive reports its failure on the formatter it is given.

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
    let report = report exn in
    Btype.backtrack snapshot;
    Some report
  in
  match phrase with
  | Parsetree.Ptop_dir _ -> (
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
          else Some (Buffer.contents b)
      | exception exn -> rejected exn)
  | Ptop_def _ -> (
      match Toploop.execute_phrase true Format.std_formatter phrase with
      | true -> None
      | false -> Some (raised ~located phrase)
      | exception exn -> rejected exn)

(* Stop *)

(* [stopping] is set when Stop, a SIGINT, reaches the runner during a cell.
   [Sys.Break] is raised only while a phrase's code runs, when the toplevel
   catches it as that phrase's exception; outside that code, in typing, in
   printing or between phrases, the cell stops before its next phrase. *)
let stopping = ref false

let interrupt _ =
  stopping := true;
  if !Toploop.may_trace then raise Sys.Break

(* A cell reads as a script does: phrases need no [;;] between them, and a
   syntax error anywhere stops the cell before any phrase runs. Each phrase
   reads names in the environment before it. *)
let phrases ~located lexbuf =
  let reads = ref [] in
  let rec run = function
    | [] -> None
    | _ when !stopping -> None
    | phrase :: rest -> (
        reads := Reads.of_phrase !Toploop.toplevel_env phrase @ !reads;
        let error =
          match screen phrase with
          | Run -> execute ~located phrase
          | Skip -> None
          | Fail report -> Some report
        in
        flush_formatters ();
        match error with None -> run rest | Some _ -> error)
  in
  let error =
    match !Toploop.parse_use_file lexbuf with
    | phrases -> run phrases
    | exception exn -> Some (report exn)
  in
  (error, !reads)

(* Waits *)

(* The values of type [unit -> unit] each cell ends with, so that work a cell
   started and a failure it raises belong to that cell. *)
let waits = ref []

let exception_text exn =
  Buffer.clear exception_report;
  let direct =
    report_to_string (fun ppf -> Toploop.print_exception_outcome ppf exn)
  in
  direct ^ Buffer.contents exception_report

(* [wait ()] runs every wait, and is the report of the first that raised. *)
let wait () =
  List.fold_left
    (fun error w ->
      match w () with
      | () -> error
      | exception exn ->
          if Option.is_some error then error else Some (exception_text exn))
    None !waits

(* A [.fails] cell's locations are relative to it: the toplevel's own input name
   prints them as [Line 1, characters 8-9]. *)
let lexbuf (c : cell) =
  let lexbuf = Lexing.from_string c.source in
  let file, line = if c.fails then ("//toplevel//", 1) else (c.file, c.line) in
  Location.init lexbuf file;
  Location.input_name := file;
  lexbuf.lex_curr_p <- { lexbuf.lex_curr_p with pos_lnum = line };
  lexbuf

let cell capture c =
  let lexbuf = lexbuf c in
  stopping := false;
  marks := [];
  capture_length := capture.length;
  capture.start ();
  let error, reads = phrases ~located:(not c.fails) lexbuf in
  let waited = wait () in
  flush_formatters ();
  let text = capture.stop () in
  let error = if Option.is_some error then error else waited in
  ( { outputs = outputs text (List.rev !marks); error; stopped = !stopping },
    reads )

(* Setup *)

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

(* [lookup env name] is the type and the value of the value [name] names. *)
let lookup env name =
  match Longident.unflatten (String.split_on_char '.' name) with
  | None -> Error (name ^ " is not the name of a value")
  | Some lid -> (
      match Env.find_value_by_name lid env with
      | exception Not_found -> Error (name ^ " is unbound")
      | path, vd -> Ok (vd.val_type, Toploop.eval_value_path env path))

(* An arrow's argument is a [Tpoly] node, which a monomorphic one wraps with no
   variables. *)
let arrow env ty =
  let mono ty = match Types.get_desc ty with Tpoly (ty, []) -> ty | _ -> ty in
  match Types.get_desc (Ctype.expand_head env ty) with
  | Tarrow (Nolabel, arg, res, _) -> Some (mono arg, res)
  | _ -> None

let is env p ty =
  match Types.get_desc (Ctype.expand_head env ty) with
  | Tconstr (q, [], _) -> Path.same p q
  | _ -> false

let abstract env ty =
  match Types.get_desc (Ctype.expand_head env ty) with
  | Tconstr (p, _, _) -> (
      match Env.find_type p env with
      | { type_kind = Type_abstract _; type_manifest = None; _ } -> Some p
      | _ -> None
      | exception Not_found -> None)
  | _ -> None

let ( let* ) = Result.bind

(* An observer is a value of type [t -> int] for an abstract [t]. *)
let observer env name =
  let* ty, v = lookup env name in
  match arrow env ty with
  | Some (arg, res) when is env Predef.path_int res -> (
      match abstract env arg with
      | Some p ->
          Ok (Env.normalize_type_path None env p, (Obj.obj v : Obj.t -> int))
      | None ->
          Error
            (Printf.sprintf "observer %s: %s is not abstract" name
               (Format.asprintf "%a" Printtyp.type_expr arg)))
  | _ -> Error (Printf.sprintf "observer %s: its type is not t -> int" name)

let wait_hook env name =
  let* ty, v = lookup env name in
  match arrow env ty with
  | Some (arg, res)
    when is env Predef.path_unit arg && is env Predef.path_unit res ->
      Ok (Obj.obj v : unit -> unit)
  | _ -> Error (Printf.sprintf "wait %s: its type is not unit -> unit" name)

let all f names =
  List.fold_left
    (fun acc name ->
      let* xs = acc in
      let* x = f name in
      Ok (x :: xs))
    (Ok []) names
  |> Result.map List.rev

let init ~interfaces ~libraries ~printers ~observers ~waits:names =
  offered := offered_modules (Interfaces.install interfaces);
  linked := libraries;
  Topeval.init ();
  Toploop.initialize_toplevel_env ();
  Location.input_lexbuf := None;
  Location.input_phrase_buffer := None;
  divert_exceptions ();
  rename_weak ();
  watch_displays Format.std_formatter;
  watch_displays Format.err_formatter;
  Sys.set_signal Sys.sigint (Signal_handle interrupt);
  let env = !Toploop.toplevel_env in
  let* _ = all install_printer printers in
  let* observers = all (observer env) observers in
  let* hooks = all (wait_hook env) names in
  Walk.observe observers;
  waits := hooks;
  Ok ()
