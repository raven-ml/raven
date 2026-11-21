(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type output = Text of string | Display of { mime : string; data : string; text : string }
type outcome = { outputs : output list; error : string option }
type capture = { start : unit -> unit; length : unit -> int; stop : unit -> string }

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

(* [embed interfaces] makes the typechecker read each unit's interface from
   [interfaces], a marshalled list of units and their .cmi contents, and
   never from a file. *)
let embed interfaces =
  let units : (string * Cmi_format.cmi_infos) list =
    Marshal.from_string interfaces 0
  in
  let table = Hashtbl.of_seq (List.to_seq units) in
  offered := offered_modules (List.map fst units);
  Persistent_env.Persistent_signature.load :=
    fun ~allow_hidden:_ ~unit_name ->
      Hashtbl.find_opt table unit_name
      |> Option.map (fun cmi ->
             { Persistent_env.Persistent_signature.filename = unit_name ^ ".cmi";
               cmi;
               visibility = Load_path.Visible })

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

(* Where display tags opened and closed in the capture, the latest first. A
   tag is a mark, which Format emits once the text before it reached the
   formatter's output, so [length ()] is then the display's place. *)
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
  { Format.mark_open_stag; mark_close_stag;
    print_open_stag = ignore; print_close_stag = ignore }

let watch_displays ppf =
  Format.pp_set_mark_tags ppf true;
  Format.pp_set_formatter_stag_functions ppf display_stags

(* [outputs text marks] cuts [text] at the displays [marks] place in it. The
   text inside a display's tag is its [text]; a display inside another is
   part of the outer one's text. A tag still open at the end runs to it. *)
let outputs text marks =
  let len = String.length text in
  let sub a b = String.sub text a (b - a) in
  let add_text acc a b = if b > a then Text (sub a b) :: acc else acc in
  let rec outside acc from = function
    | [] -> List.rev (add_text acc from len)
    | Close _ :: rest -> outside acc from rest
    | Open { at; mime; data } :: rest -> inside (add_text acc from at) (at, mime, data) 0 rest
  and inside acc ((at, mime, data) as open_) depth = function
    | [] -> List.rev (Display { mime; data; text = sub at len } :: acc)
    | Open _ :: rest -> inside acc open_ (depth + 1) rest
    | Close stop :: rest when depth = 0 ->
        (* A display alone on its line takes the line with it: the newline
           printed after [Format.printf "%a@." pp v] is not text. *)
        let alone = (at = 0 || text.[at - 1] = '\n') && stop < len && text.[stop] = '\n' in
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

(* Phrases *)

let refused =
  [ "load"; "load_rec"; "use"; "mod_use"; "use_output"; "directory";
    "remove_directory" ]

let refusal (phrase : Parsetree.toplevel_phrase) =
  match phrase with
  | Ptop_dir { pdir_name = { txt; _ }; pdir_loc; _ } when List.mem txt refused ->
      Some
        (Format.asprintf "%a:@\nError: #%s is not available: a cell sees exactly what the runner links.@\n"
           Location.print_loc pdir_loc txt)
  | _ -> None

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

(* [execute ~located phrase] runs [phrase] and is its failure's report, if
   any. A directive reports its failure on the formatter it is given. *)
let execute ~located phrase =
  let snapshot = Btype.snapshot () in
  Location.reset ();
  let failed error = Btype.backtrack snapshot; Some error in
  Buffer.clear exception_report;
  match phrase with
  | Parsetree.Ptop_dir _ -> (
      let b = Buffer.create 64 in
      let ppf = Format.formatter_of_buffer b in
      let ok = Toploop.execute_phrase true ppf phrase in
      Format.pp_print_flush ppf ();
      if ok then (print_string (Buffer.contents b); None)
      else failed (Buffer.contents b))
  | Ptop_def _ -> (
      match Toploop.execute_phrase true Format.std_formatter phrase with
      | true -> None
      | false -> failed (raised ~located phrase)
      | exception exn -> failed (report exn))

(* A cell reads as a script does: phrases need no [;;] between them, and a
   syntax error anywhere stops the cell before any phrase runs. *)
let phrases ~located lexbuf =
  let rec run = function
    | [] -> None
    | phrase :: rest -> (
        let error = match refusal phrase with Some e -> Some e | None -> execute ~located phrase in
        flush_formatters ();
        match error with None -> run rest | Some _ -> error)
  in
  match !Toploop.parse_use_file lexbuf with
  | phrases -> run phrases
  | exception exn -> Some (report exn)

(* A [.fails] cell's locations are relative to it: the toplevel's own input
   name prints them as [Line 1, characters 8-9]. *)
let lexbuf (c : Quill_doc.cell) =
  let lexbuf = Lexing.from_string c.source in
  let file, line = if c.fails then ("//toplevel//", 1) else (c.loc.file, c.loc.first_line + 1) in
  Location.init lexbuf file;
  Location.input_name := file;
  lexbuf.lex_curr_p <- { lexbuf.lex_curr_p with pos_lnum = line };
  lexbuf

let cell capture c =
  let lexbuf = lexbuf c in
  marks := [];
  capture_length := capture.length;
  capture.start ();
  let error = phrases ~located:(not c.fails) lexbuf in
  flush_formatters ();
  let text = capture.stop () in
  { outputs = outputs text (List.rev !marks); error }

(* Setup *)

let install_printer name =
  let b = Buffer.create 64 in
  let ppf = Format.formatter_of_buffer b in
  let ok =
    match Longident.unflatten (String.split_on_char '.' name) with
    | None -> false
    | Some lid ->
        Toploop.execute_phrase false ppf
          (Ptop_dir
             { pdir_name = Location.mknoloc "install_printer";
               pdir_arg = Some { pdira_desc = Pdir_ident lid; pdira_loc = Location.none };
               pdir_loc = Location.none })
  in
  Format.pp_print_flush ppf ();
  if ok then Ok () else Error (Printf.sprintf "printer %s: %s" name (String.trim (Buffer.contents b)))

let init ~interfaces ~printers =
  embed interfaces;
  Topeval.init ();
  Toploop.initialize_toplevel_env ();
  Location.input_lexbuf := None;
  Location.input_phrase_buffer := None;
  divert_exceptions ();
  watch_displays Format.std_formatter;
  watch_displays Format.err_formatter;
  List.fold_left
    (fun acc name -> Result.bind acc (fun () -> install_printer name))
    (Ok ()) printers
