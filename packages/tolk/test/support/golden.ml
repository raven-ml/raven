(* dune copies a suite's goldens beside its executable, which is where the suite
   runs under dune test but not under dune exec. Taken absolute as the suite
   starts, since a test may change the working directory: where the runtime
   cannot name the running program, as on FreeBSD, [Sys.executable_name] is the
   command's name, as in [./test_golden.exe], relative to the directory the
   suite started in. *)
let dir =
  let d = Filename.dirname Sys.executable_name in
  if Filename.is_relative d then Filename.concat (Sys.getcwd ()) d else d

let path file =
  if Filename.is_relative file then Filename.concat dir file else file

let read file = In_channel.with_open_bin (path file) In_channel.input_all
let exists file = Sys.file_exists (path file)

(* A golden's file is its body and a final newline. *)
let golden_body file =
  let contents = read file in
  let last = String.length contents - 1 in
  if last < 0 || contents.[last] <> '\n' then
    failwith (file ^ ": not a golden");
  String.sub contents 0 last

(* Goldens recorded before the pin

   tinygrad wrote a stage's options as [BufferizeOpts], whose [removable] is
   [True] by default, until it named them [StageOpts], whose [removable] is
   [False] by default. A golden recorded before is read as the pin writes it:
   [BufferizeOpts(device="CPU")] as [StageOpts(device="CPU", removable=True)],
   and [BufferizeOpts(device="CPU", removable=False)] as
   [StageOpts(device="CPU")]. This goes once no golden holds a
   [BufferizeOpts]. *)

let old_stage = "BufferizeOpts("

(* The fields of the [StageOpts] for [fields], the text between a
   [BufferizeOpts]'s parentheses. [removable] is the last of these, written only
   when [False]. *)
let stage_fields fields =
  if String.contains fields '(' then
    failwith ("a BufferizeOpts of nested fields: " ^ fields);
  let fields = List.map String.trim (String.split_on_char ',' fields) in
  match List.rev fields with
  | "removable=False" :: rest -> List.rev rest
  | _ -> fields @ [ "removable=True" ]

(* The position of [s] in [text] from [pos] on, if it is there. *)
let rec find text s pos =
  let n = String.length s in
  match String.index_from_opt text pos s.[0] with
  | None -> None
  | Some i
    when i + n <= String.length text && String.equal (String.sub text i n) s ->
      Some i
  | Some i -> find text s (i + 1)

(* [body] with each [BufferizeOpts] written as a [StageOpts]. *)
let restage body =
  let b = Buffer.create (String.length body) in
  let rec from pos =
    match find body old_stage pos with
    | None -> Buffer.add_substring b body pos (String.length body - pos)
    | Some at ->
        let start = at + String.length old_stage in
        let close = String.index_from body start ')' in
        Buffer.add_substring b body pos (at - pos);
        Buffer.add_string b "StageOpts(";
        Buffer.add_string b
          (String.concat ", "
             (stage_fields (String.sub body start (close - start))));
        Buffer.add_char b ')';
        from (close + 1)
  in
  from 0;
  Buffer.contents b

(* The body of the golden [file], in the pin's form. *)
let upstream_body file = restage (golden_body file)

(* Tolk's output

   [x.tolk] sits beside [x.golden] where tolk differs from upstream on purpose.
   Its first line names the divergences it belongs to and the hash of the body
   of [x.golden] it was recorded against:

     # tolk D24 D74 golden=<hash>

   and the rest is the golden's body format. A [.tolk] with no [.golden] is an
   output with no upstream answer, and carries no hash. *)

type header = { entries : string list; hash : string option }

let tolk_name file = Filename.remove_extension file ^ ".tolk"

(* [-u] is windtrap's flag, read from the program's arguments: only then does
   a golden test write its [.tolk], so a plain run keeps a golden's own diff. *)
let updating = Array.exists (fun a -> a = "-u" || a = "--update") Sys.argv

(* A hash of a golden's body: stable across runs and machines, and available
   without a dependency. *)
let digest body = Digest.(to_hex (string body))

let is_entry token =
  String.length token > 1
  && token.[0] = 'D'
  && String.for_all
       (function '0' .. '9' -> true | _ -> false)
       (String.sub token 1 (String.length token - 1))

let hash_prefix = "golden="

(* The header of [tolk], from its first line. *)
let header tolk line =
  let hash_of token =
    let n = String.length hash_prefix in
    if String.starts_with ~prefix:hash_prefix token then
      Some (String.sub token n (String.length token - n))
    else None
  in
  let classify (entries, hash) token =
    match hash_of token with
    | Some _ when Option.is_some hash ->
        failwith (tolk ^ ": the header has two golden= hashes")
    | Some h -> (entries, Some h)
    | None when is_entry token -> (token :: entries, hash)
    | None ->
        failwith
          (Printf.sprintf
             "%s: the header's %S is neither a D-number nor golden=<hash>" tolk
             token)
  in
  match String.split_on_char ' ' line with
  | "#" :: "tolk" :: tokens ->
      let entries, hash = List.fold_left classify ([], None) tokens in
      { entries = List.rev entries; hash }
  | _ -> failwith (tolk ^ ": not a golden")

let render_header { entries; hash } =
  let hash =
    match hash with None -> [] | Some h -> [ hash_prefix ^ h ]
  in
  String.concat " " ([ "#"; "tolk" ] @ entries @ hash)

(* The first line of a tolk file, which starts with [# tolk], and its body: the
   rest, without the final newline. *)
let tolk_parts tolk =
  let contents = read tolk in
  let last = String.length contents - 1 in
  match String.index_opt contents '\n' with
  | Some eol
    when String.starts_with ~prefix:"# tolk" contents
         && last > eol
         && contents.[last] = '\n' ->
      let line = String.sub contents 0 eol in
      (header tolk line, String.sub contents (eol + 1) (last - eol - 1))
  | _ -> failwith (tolk ^ ": not a golden")

(* The checks of [tolk] against [file]'s golden, on its [header] and [body]. *)
let check_tolk file tolk { entries; hash } body =
  if entries = [] then
    failwith
      (tolk
     ^ ": it names no entry: add the DIVERGENCES.md number of this difference \
        to its header, as # tolk D24 golden=<hash>");
  match (exists file, hash) with
  | false, None -> ()
  | false, Some h ->
      failwith
        (Printf.sprintf
           "%s: its header carries golden=%s but %s does not exist: remove the \
            hash if tolk owns this output, or restore the golden"
           tolk h file)
  | true, None ->
      failwith
        (Printf.sprintf
           "%s: its header has no golden= hash but %s exists: rerun with -u \
            for a text or graph golden, or add golden=%s to the header"
           tolk file
           (digest (golden_body file)))
  | true, Some h ->
      let golden = golden_body file in
      let now = digest golden in
      if h <> now then
        failwith
          (Printf.sprintf
             "%s: %s moved beneath %s: the header says golden=%s, it now \
              hashes to %s. Check that the difference from the new golden is \
              still intended, then rerun with -u for a text or graph golden \
              or set the new hash in the header of a table or an input, or \
              delete %s if the golden now matches tolk."
             tolk file
             (String.concat " " entries)
             h now tolk);
      if String.equal (restage golden) body then
        failwith
          (Printf.sprintf
             "%s: its body is the same as %s: delete %s, tolk no longer differs"
             tolk file tolk)

(* The body a test compares against, and, for a [.tolk], the file and the
   entries it names, to label a failure's diff. *)
let expected file =
  let tolk = tolk_name file in
  if not (exists tolk) then (upstream_body file, None)
  else begin
    let header, body = tolk_parts tolk in
    check_tolk file tolk header body;
    (body, Some (tolk ^ " (" ^ String.concat " " header.entries ^ ")"))
  end

let body file = fst (expected file)

(* The absolute path windtrap maps back to the source file. *)
let absolute file =
  let p = path file in
  if Filename.is_relative p then Filename.concat (Sys.getcwd ()) p else p

(* The test, under [-u], that writes [actual] as [file]'s [.tolk]. It writes
   nothing when [actual] is the golden's body and no [.tolk] exists. *)
let update file actual =
  let tolk = tolk_name file in
  let golden = if exists file then Some (golden_body file) else None in
  match golden with
  | Some g when String.equal (restage g) actual ->
      if exists tolk then
        Windtrap.fail
          (tolk ^ ": tolk's output is " ^ file ^ " again: delete " ^ tolk)
  | _ ->
      let entries =
        if exists tolk then (fst (tolk_parts tolk)).entries else []
      in
      let contents =
        render_header { entries; hash = Option.map digest golden }
        ^ "\n" ^ actual ^ "\n"
      in
      Windtrap.expect_file ~file:(absolute tolk) contents

let compare_text file actual =
  if updating then update file actual
  else
    match expected file with
    | exception Failure message -> Windtrap.fail message
    | body, msg -> Windtrap.equal ?msg Windtrap.text body actual

let text file actual =
  Windtrap.test file (fun () -> compare_text file (actual ()))

(* Graphs *)

let graph file sink =
  Windtrap.test file (fun () ->
      compare_text file (Tolk.Graph.to_string (sink ())))

let parsed file text =
  try Tolk.Graph.of_string text
  with Failure e -> failwith (file ^ ": " ^ e)

(* Under [-u] a graph is read to rewrite it, so a [.tolk] whose golden moved is
   no failure: it is the file being repaired. *)
let sink file =
  let tolk = tolk_name file in
  if updating && exists tolk then parsed file (snd (tolk_parts tolk))
  else parsed file (body file)

let upstream file = parsed file (upstream_body file)

(* Tables *)

(* The table in [text], whose first row is on line [first] of its file. *)
let parse file ~first text =
  match String.split_on_char '\n' text with
  | [] | [ _ ] -> failwith (file ^ ": the table has no row")
  | header :: lines ->
      let columns = String.split_on_char '\t' header in
      let row i line =
        let cells = String.split_on_char '\t' line in
        if List.compare_lengths cells columns <> 0 then
          failwith
            (Printf.sprintf "%s, line %d: %d cells for %d columns" file
               (i + first) (List.length cells) (List.length columns));
        List.combine columns cells
      in
      (columns, List.mapi row lines)

let table file =
  let first = if exists (tolk_name file) then 3 else 2 in
  parse file ~first (body file)

let cell file columns row column =
  match List.assoc_opt column row with
  | Some cell -> cell
  | None ->
      invalid_arg
        (Printf.sprintf "%s: no column %S; the columns are %s" file column
           (String.concat ", " columns))

let columns file = fst (table file)

let rows file =
  let columns, rows = table file in
  List.map (cell file columns) rows

(* Whether [row] holds every [column=value] pair of [pattern]. A value may hold
   spaces: a word without [=] extends the value before it. A column the table
   lacks holds on no row. *)
let matches row pattern =
  let pairs =
    List.fold_left
      (fun pairs word ->
        match (String.index_opt word '=', pairs) with
        | Some i, _ ->
            let n = String.length word - i - 1 in
            (String.sub word 0 i, String.sub word (i + 1) n) :: pairs
        | None, (column, value) :: rest ->
            (column, value ^ " " ^ word) :: rest
        | None, [] -> [ ("", word) ])
      []
      (String.split_on_char ' ' pattern)
  in
  List.for_all
    (fun (column, value) ->
      match List.assoc_opt column row with
      | Some cell -> String.equal cell value
      | None -> false)
    pairs

(* What is wrong with [differs], the rows of [file]'s [.tolk] it lists as
   differing from the golden, or [None]. The list must be exact: it names every
   row that differs and no other, so a reader can trust it. *)
let differs_problem file name rows differs =
  let tolk = tolk_name file in
  if not (exists file && exists tolk) then
    Some (file ^ ": differs needs both the golden and its .tolk")
  else begin
    let listed row =
      List.exists (fun (_, ps) -> List.exists (matches row) ps) differs
    in
    let _, upstream = parse file ~first:2 (golden_body file) in
    let differing row = not (List.mem row upstream) in
    let entries = (fst (tolk_parts tolk)).entries in
    let problems =
      [
        ( "the golden has another number of rows",
          if List.compare_lengths rows upstream <> 0 then [ file ] else [] );
        ( "differs from the golden but is not listed",
          List.map name
            (List.filter (fun r -> differing r && not (listed r)) rows) );
        ( "is listed but equals the golden",
          List.map name
            (List.filter (fun r -> listed r && not (differing r)) rows) );
        ( "names no row",
          List.concat_map
            (fun (_, ps) ->
              List.filter
                (fun p -> not (List.exists (fun r -> matches r p) rows))
                ps)
            differs );
        ( "is no entry of the .tolk's header",
          List.filter
            (fun e -> not (List.mem e entries))
            (List.map fst differs) );
      ]
    in
    match List.filter (fun (_, found) -> found <> []) problems with
    | [] -> None
    | found ->
        Some
          (file ^ ": differs: "
          ^ String.concat "; "
              (List.map
                 (fun (what, l) -> what ^ ": " ^ String.concat ", " l)
                 found))
  end

(* A table is read when the suite is declared: a stale [.tolk] fails one test,
   and the rest of the suite runs. [read_cases] is the table's columns, rows and
   row names, or the message of that failing test. *)
let read_cases ?key ~differs file =
  match table file with
  | exception Failure message -> Error message
  | columns, rows -> (
      let key = Option.value key ~default:[ List.hd columns ] in
      let name row =
        String.concat " "
          (List.map
             (fun column -> column ^ "=" ^ cell file columns row column)
             key)
      in
      let problem =
        if differs = [] then None
        else
          try differs_problem file name rows differs
          with Failure message -> Some message
      in
      match problem with
      | Some message -> Error message
      | None -> Ok (columns, rows, name))

let problem ?key ?(differs = []) file =
  match read_cases ?key ~differs file with
  | Error message -> Some message
  | Ok _ -> None

let cases ?key ?(differs = []) file check =
  match read_cases ?key ~differs file with
  | Error message -> Windtrap.test file (fun () -> Windtrap.fail message)
  | Ok (columns, rows, name) ->
      Windtrap.cases file ~id:name rows (fun row ->
          check (cell file columns row))
