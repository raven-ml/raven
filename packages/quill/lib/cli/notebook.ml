(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type error = Malformed of Quill_doc.error list | Failed of string

let failed fmt = Printf.ksprintf (fun s -> Error (Failed s)) fmt
let ( let* ) = Result.bind

(* Stored text names the notebook relative to its directory, so that it does not
   depend on the path quill was given. *)
let name (loc : Quill_doc.loc) = Filename.basename loc.file

let at (c : Quill_doc.cell) message =
  Format.asprintf "%a:@\nError: %s" Quill_doc.pp_loc
    { c.loc with file = name c.loc }
    message

(* [in_cell doc c message] reports [message] at the code of [c], a cell of
   [doc], as a run stores a location: by the cell's name and its own lines,
   which text outside the cell does not move. *)
let in_cell doc (c : Quill_doc.cell) message =
  let same (c' : Quill_doc.cell) = c'.loc = c.loc in
  let i =
    match List.find_index same (Quill_doc.cells doc) with
    | Some i -> i + 1
    | None -> invalid_arg "Notebook.in_cell: the cell is not the notebook's"
  in
  let lines =
    List.length (String.split_on_char '\n' c.source)
    - if String.ends_with ~suffix:"\n" c.source then 1 else 0
  in
  let where =
    if lines <= 1 then "line 1" else Printf.sprintf "lines 1-%d" lines
  in
  Printf.sprintf "File \"%s\", %s:\nError: %s"
    (Quill_doc.cell_name doc i)
    where message

(* Files *)

let read_file path = In_channel.with_open_bin path In_channel.input_all

(* [temp_file path perm] is a file created for writing beside [path], its name
   and a descriptor on it. *)
let temp_file path perm =
  let names = Random.State.make_self_init () in
  let rec create () =
    let name =
      Printf.sprintf ".%s.%06x.tmp" (Filename.basename path)
        (Random.State.bits names land 0xffffff)
    in
    let tmp = Filename.concat (Filename.dirname path) name in
    match Unix.openfile tmp [ O_WRONLY; O_CREAT; O_EXCL; O_CLOEXEC ] perm with
    | fd -> (tmp, fd)
    | exception Unix.Unix_error (EEXIST, _, _) -> create ()
  in
  create ()

(* [write_file path s] writes [s] to [path] through a temporary file in the same
   directory, then renamed over it, so a reader sees the old bytes or the new
   ones, never a part. The file keeps the mode it had; a new one takes the
   process's default. The mode is set again once the file exists, since the
   umask took bits from it. Windows has no umask and no [fchmod]: there the
   mode's one bit it keeps, read-only, is set at creation. *)
let write_file path s =
  let mode =
    match Unix.stat path with
    | st -> Some st.st_perm
    | exception Unix.Unix_error (ENOENT, _, _) -> None
  in
  let tmp, fd = temp_file path (Option.value ~default:0o666 mode) in
  match
    ( Fun.protect ~finally:(fun () -> Unix.close fd) @@ fun () ->
      if not Sys.win32 then Option.iter (Unix.fchmod fd) mode;
      let n = String.length s in
      let rec write off =
        if off < n then write (off + Unix.write_substring fd s off (n - off))
      in
      write 0 );
    Sys.rename tmp path
  with
  | () -> ()
  | exception e ->
      Sys.remove tmp;
      raise e

(* [writing_to file f] is [f ()], a failure of the file system an error. *)
let writing_to file f =
  match f () with
  | v -> v
  | exception Unix.Unix_error (e, _, arg) ->
      failed "%s: %s" (if arg = "" then file else arg) (Unix.error_message e)
  | exception Sys_error e -> failed "%s" e

let read file =
  match read_file file with
  | exception Sys_error e -> failed "%s" e
  | s -> Result.map_error (fun es -> Malformed es) (Quill_doc.of_string ~file s)

(* Runs *)

type run = {
  doc : Quill_doc.t;  (** As read. *)
  result : Quill_doc.t;  (** With this run's regions. *)
  figures : (string * string) list;
      (** Paths relative to the notebook's directory, and bytes. *)
}

let result r = r.result
let json = "application/json"

let format_of_mime = function
  | "image/svg+xml" -> Some Quill_doc.Svg
  | "image/png" -> Some Quill_doc.Png
  | _ -> None

(* An alt text is one line. *)
let one_line s =
  String.trim (String.map (function '\n' | '\r' -> ' ' | c -> c) s)

type judged = {
  region : Quill_doc.region;
  figures : (string * string) list;
  failure : string option;
}

(* Locations *)

(* Judging *)

(* [group_error c titles] says why the [titles] of the figures of the [.states]
   cell [c] make no group, if they do not: a page names each figure of a group
   by its title, on a control that shows it. *)
let group_error c titles =
  let rec twice = function
    | t :: (t' :: _ as rest) -> if t = t' then Some t else twice rest
    | _ -> None
  in
  let error msg = Some (at c msg) in
  let few n =
    error
      (Printf.sprintf
         "this .states cell draws %s: a group switches between two or more" n)
  in
  match (titles, twice (List.sort String.compare titles)) with
  | [], _ -> few "no figure"
  | [ _ ], _ -> few "one figure"
  | _ when List.mem "" titles ->
      error
        "this .states cell draws a figure without a title: its display's text \
         names the figure"
  | _, Some t ->
      error
        (Printf.sprintf
           "this .states cell draws two figures titled %S: a page names each \
            by its title"
           t)
  | _, None -> None

(* [has_island doc c] is whether an island of [doc] follows the cell [c]. *)
let has_island doc (c : Quill_doc.cell) =
  let cells = Quill_doc.cells doc in
  List.exists
    (fun (i : Quill_doc.island) ->
      match List.nth_opt cells i.cell with
      | Some c' -> c'.loc = c.loc
      | None -> false)
    (Quill_doc.islands doc)

(* [judge doc c outputs ended] is the region of [c] for what it showed and how
   it ended, the figures it drew, and why a run stops at [c], if it does. The
   region's error is the cell's, or else why the run stops. A figure's alt text
   is the cell's caption, or else its display's text; in a group, where the
   caption is the group's, its display's text. *)
let judge doc (c : Quill_doc.cell) outputs ended =
  let unshown = ref None in
  let figure ~mime ~data ~text =
    let alt =
      match c.caption with
      | Some caption when not c.states -> caption
      | _ -> one_line text
    in
    match format_of_mime mime with
    | Some format ->
        let f =
          { Quill_doc.digest = Digest.BLAKE128.string data; format; alt }
        in
        Some (Quill_doc.Figure f, Some (Quill_doc.figure_path doc f, data))
    | None when mime = "text/plain" ->
        Option.map (fun t -> (Quill_doc.Text t, None)) (Quill_doc.text data)
    | None when mime = json -> (
        match Quill.json_error data with
        | None ->
            let d = Digest.BLAKE128.string data in
            Some (Quill_doc.Data d, Some (Quill_doc.data_path doc d, data))
        | Some why ->
            if Option.is_none !unshown then
              unshown :=
                Some (at c ("the cell displays data that is not JSON: " ^ why));
            None)
    | None ->
        if Option.is_none !unshown then
          unshown :=
            Some
              (at c
                 (Printf.sprintf "the cell displays %s, which pages cannot show"
                    mime));
        None
  in
  let item = function
    | Quill_protocol.Text s ->
        Option.map (fun t -> (Quill_doc.Text t, None)) (Quill_doc.text s)
    | Display { mime; data; text; _ } -> figure ~mime ~data ~text
  in
  let items = List.filter_map item outputs in
  let figures = List.filter_map snd items in
  let drew =
    List.exists (function Quill_doc.Figure _, _ -> true | _ -> false) items
  in
  let titles =
    List.filter_map
      (function
        | Quill_doc.Figure f, _ -> Some f.alt | (Text _ | Data _), _ -> None)
      items
  in
  let error =
    match ended with
    | Ok { Quill_protocol.error; _ } -> error
    | Error died -> Some (in_cell doc c died)
  in
  let stores_data =
    List.exists (function Quill_doc.Data _, _ -> true | _ -> false) items
  in
  let failure =
    match (!unshown, error, c.fails) with
    | Some e, _, _ -> Some e
    | None, Some e, false -> Some (Quill_doc.place doc e)
    | None, Some _, true -> None
    | None, None, true -> Some (at c "this .fails cell succeeded")
    | None, None, false when c.states && group_error c titles <> None ->
        group_error c titles
    | None, None, false when (c.id <> None || c.caption <> None) && not drew ->
        Some (at c "this cell has an #id or a caption and draws no figure")
    | None, None, false when has_island doc c && not stores_data ->
        Some
          (at c
             "an island follows this cell, which stores no data: the island \
              reads what Quill.data displays")
    | None, None, false -> None
  in
  let shown = match error with Some _ -> error | None -> failure in
  {
    region =
      { outputs = List.map fst items; error = Option.bind shown Quill_doc.text };
    figures;
    failure;
  }

let request doc i (c : Quill_doc.cell) =
  {
    Quill_protocol.name = Quill_doc.cell_name doc i;
    source = c.source;
    fails = c.fails;
  }

(* [mismatch ~runner ~linked ~declared] says how the libraries a runner links
   differ from those a notebook declares, if they do. *)
let mismatch ~runner ~linked ~declared =
  let without b a = List.filter (fun l -> not (List.mem l b)) a in
  let names l = String.concat ", " l in
  match (without linked declared, without declared linked) with
  | [], [] -> None
  | missing, [] ->
      Some
        (Printf.sprintf
           "the runner %s does not link %s, which the notebook declares" runner
           (names missing))
  | [], extra ->
      Some
        (Printf.sprintf
           "the runner %s links %s, which the notebook does not declare" runner
           (names extra))
  | missing, extra ->
      Some
        (Printf.sprintf
           "the runner %s does not link %s, which the notebook declares, and \
            links %s, which it does not declare"
           runner (names missing) (names extra))

let spawn ~check ~runner ~libraries doc =
  let file = Quill_doc.file doc in
  match Child.spawn ~check ~dir:(Filename.dirname file) runner with
  | Error e -> Error (Printf.sprintf "%s: %s" file e)
  | Ok child -> (
      match
        mismatch ~runner ~linked:(Child.libraries child) ~declared:libraries
      with
      | None -> Ok child
      | Some e ->
          Child.kill child;
          Error (Printf.sprintf "%s: %s" file e))

let run ~check ~runner ~libraries doc =
  match spawn ~check ~runner ~libraries doc with
  | Error e -> Error (Failed e)
  | Ok child -> (
      (* Done with the runner, quill lets it exit; told to stop, or failing, it
         kills it at once. *)
      let rec cells i regions figures = function
        | [] -> Ok (List.rev regions, figures)
        | c :: rest -> (
            let shown, ended =
              Child.run ~check ~unstop:false ~values:[] child (request doc i c)
            in
            match judge doc c shown.outputs ended with
            | { failure = Some f; _ } -> Error (Failed f)
            | { region; figures = drawn; _ } ->
                cells (i + 1) (region :: regions) (figures @ drawn) rest)
      in
      match cells 1 [] [] (Quill_doc.cells doc) with
      | exception e ->
          let bt = Printexc.get_raw_backtrace () in
          Child.kill child;
          Printexc.raise_with_backtrace e bt
      | ran ->
          Child.close ~check child;
          let* regions, figures = ran in
          Ok { doc; result = Quill_doc.with_regions doc regions; figures })

(* Figure directory *)

let notebook_dir r = Filename.dirname (Quill_doc.file r.doc)

(* The figure files the result references, relative to the notebook. *)
let referenced r =
  Quill_doc.cells r.result
  |> List.concat_map (fun (c : Quill_doc.cell) -> c.region.outputs)
  |> List.filter_map (function
    | Quill_doc.Figure f -> Some (Quill_doc.figure_path r.result f)
    | Data d -> Some (Quill_doc.data_path r.result d)
    | Text _ -> None)
  |> List.sort_uniq String.compare

let figure_dir r = Quill_doc.figure_dir r.doc

(* The files in the figure directory, relative to the notebook, joined with [/]
   as [referenced]'s are, which [Filename.concat] does not on Windows. *)
let present r =
  let dir = Filename.concat (notebook_dir r) (figure_dir r) in
  match Sys.readdir dir with
  | exception Sys_error _ -> []
  | names ->
      Array.to_list names
      |> List.map (fun name -> figure_dir r ^ "/" ^ name)
      |> List.sort String.compare

let holds r (path, bytes) =
  let path = Filename.concat (notebook_dir r) path in
  match read_file path with s -> s = bytes | exception Sys_error _ -> false

(* Writing *)

let writing = ref ignore

(* [lock_file file] is the file a quill locks to write [file]: [.NAME.lock]
   beside it, there while a quill writes. A lock on [file] itself would hold it
   open through the rename that replaces it, which Windows refuses, and would
   keep others from reading it there. *)
let lock_file file =
  Filename.concat (Filename.dirname file)
    ("." ^ Filename.basename file ^ ".lock")

(* [with_lock file f] is [f bytes], run holding the lock of [file], whose bytes
   are [bytes] then. The lock covers the read and every write [f] makes. The
   lock file is removed while held, so that a quill that opened it meanwhile
   finds it gone once it locks it, and locks a new one; Windows removes a file
   held open only when each descriptor allows it. *)
let rec with_lock file f =
  let lock = lock_file file in
  match
    Unix.openfile lock [ O_RDWR; O_CREAT; O_CLOEXEC; O_SHARE_DELETE ] 0o644
  with
  | exception Unix.Unix_error (e, _, _) ->
      failed "%s: %s" lock (Unix.error_message e)
  | fd -> (
      (* [None] when the lock file was removed or replaced since it opened. *)
      let attempt () =
        match Unix.lockf fd F_TLOCK 0 with
        | exception Unix.Unix_error _ ->
            Some (failed "%s: another quill is writing it" file)
        | () when not (Cache.locks fd lock) -> None
        | () ->
            let held =
              match read_file file with
              | exception Sys_error e -> failed "%s" e
              | bytes -> f bytes
            in
            Some
              (let* () =
                 writing_to lock @@ fun () ->
                 try Ok (Unix.unlink lock)
                 with Unix.Unix_error (ENOENT, _, _) -> Ok ()
               in
               held)
      in
      match Fun.protect ~finally:(fun () -> Unix.close fd) attempt with
      | Some result -> result
      | None -> with_lock file f)

let write r =
  let file = Quill_doc.file r.doc in
  let dir = notebook_dir r in
  with_lock file @@ fun bytes ->
  if bytes <> Quill_doc.to_string r.doc then
    failed "%s: the file changed during the run; nothing was written" file
  else begin
    !writing ();
    writing_to file @@ fun () ->
    let figures = Filename.concat dir (figure_dir r) in
    if r.figures <> [] && not (Sys.file_exists figures) then
      Sys.mkdir figures 0o755;
    List.iter
      (fun ((path, bytes) as figure) ->
        if not (holds r figure) then write_file (Filename.concat dir path) bytes)
      r.figures;
    write_file file (Quill_doc.to_string r.result);
    let keep = referenced r in
    List.iter
      (fun path ->
        if not (List.mem path keep) then Sys.remove (Filename.concat dir path))
      (present r);
    if Sys.file_exists figures && Sys.readdir figures = [||] then
      Sys.rmdir figures;
    Ok ()
  end

let digest s = Digest.BLAKE128.to_hex (Digest.BLAKE128.string s)

type change =
  | Source of int * string
  | Add_below of int * string
  | Add_above of int * string
  | Delete of int
  | Insert of { cell : int; at : int; text : string }
  | Prose of int * string

(* [start doc cell] is where the bytes of an insert as cell [cell] count from:
   the end of the cell above, or the file's start. *)
let start doc cell = if cell = 0 then 0 else Quill_doc.cell_end doc (cell - 1)

(* [removal before after cell] is the insert that gives back [before] from
   [after], which lacks one run of its bytes, the cell [cell]. The longest
   common prefix places it: if [before] is [a ^ r ^ b] and [after] is [a ^ b],
   and the prefix runs [q] bytes into [r ^ b], then [r ^ b] and [b] agree on
   those [q] bytes, so the [String.length r] bytes after the prefix, inserted
   there, give [before]. *)
let removal before after cell =
  let bytes = Quill_doc.to_string after in
  let n = String.length bytes in
  let rec common i =
    if i < n && before.[i] = bytes.[i] then common (i + 1) else i
  in
  let at = common 0 in
  Insert
    {
      cell;
      at = at - start after cell;
      text = String.sub before at (String.length before - n);
    }

let write_change file ~digest:read change =
  let shown = Filename.basename file in
  with_lock file @@ fun bytes ->
  if digest bytes <> read then
    failed "%s changed since the page showed it; nothing was written" shown
  else
    let* doc =
      Result.map_error
        (fun es -> Malformed es)
        (Quill_doc.of_string ~file bytes)
    in
    let cells = Quill_doc.cells doc in
    let n = List.length cells in
    let exists i = i >= 0 && i < n in
    let valid =
      match change with
      | Source (i, _) | Add_below (i, _) | Delete i -> exists i
      | Add_above (i, _) -> exists i || i = n
      | Prose (k, _) -> k >= 0 && k <= n
      | Insert { cell; at; _ } ->
          (cell = 0 || exists (cell - 1))
          && cell <= n && at >= 0
          && start doc cell + at <= String.length bytes
    in
    if not valid then
      match change with
      | Insert { cell; at; _ } ->
          failed "%s has no place %d bytes below cell %d; nothing was written"
            shown at cell
      | Prose (k, _) ->
          failed "%s has no text block %d; nothing was written" shown k
      | Source (i, _) | Add_below (i, _) | Add_above (i, _) | Delete i ->
          failed "%s has no cell %d; nothing was written" shown (i + 1)
    else
      (* An added cell takes its source once its fences are written. *)
      let filled j source added =
        if source = "" then added
        else Result.bind added (fun d -> Quill_doc.with_source d j source)
      in
      let changed =
        match change with
        | Source (i, source) -> Quill_doc.with_source doc i source
        | Add_below (i, s) -> filled (i + 1) s (Quill_doc.with_cell_below doc i)
        | Add_above (i, s) -> filled i s (Quill_doc.with_cell_above doc i)
        | Delete i -> Quill_doc.without_cell doc i
        | Insert { cell; at; text } ->
            Quill_doc.with_cell_bytes doc ~at:(start doc cell + at) text
        | Prose (k, text) -> Quill_doc.with_prose doc k text
      in
      let* changed = Result.map_error (fun e -> Malformed [ e ]) changed in
      let written = Quill_doc.to_string changed in
      let undo =
        match change with
        | Delete i -> Some (removal bytes changed i)
        | Source _ | Add_below _ | Add_above _ | Insert _ | Prose _ -> None
      in
      !writing ();
      writing_to file @@ fun () ->
      if written <> bytes then write_file file written;
      Ok (changed, undo)

(* Differences *)

(* [line_diff a b] is the lines of [a] and [b] as a unified diff's body: lines
   both keep, with a space, then removals and additions, from a longest common
   subsequence. *)
let line_diff a b =
  let a = Array.of_list a and b = Array.of_list b in
  let n = Array.length a and m = Array.length b in
  let lcs = Array.make_matrix (n + 1) (m + 1) 0 in
  for i = n - 1 downto 0 do
    for j = m - 1 downto 0 do
      lcs.(i).(j) <-
        (if a.(i) = b.(j) then lcs.(i + 1).(j + 1) + 1
         else max lcs.(i + 1).(j) lcs.(i).(j + 1))
    done
  done;
  let rec walk i j acc =
    if i < n && j < m && a.(i) = b.(j) then
      walk (i + 1) (j + 1) ((" " ^ a.(i)) :: acc)
    else if i < n && (j = m || lcs.(i + 1).(j) >= lcs.(i).(j + 1)) then
      walk (i + 1) j (("-" ^ a.(i)) :: acc)
    else if j < m then walk i (j + 1) (("+" ^ b.(j)) :: acc)
    else List.rev acc
  in
  walk 0 0 []

let lines s =
  match String.split_on_char '\n' s with
  | lines when String.ends_with ~suffix:"\n" s ->
      List.rev (List.tl (List.rev lines))
  | lines -> lines

(* The lines a region shows, as its fences and images read. *)
let region_lines doc (r : Quill_doc.region) =
  let output = function
    | Quill_doc.Text s -> lines (s :> string)
    | Figure f ->
        [ Printf.sprintf "![%s](%s)" f.alt (Quill_doc.figure_path doc f) ]
    | Data d -> [ Printf.sprintf "[data](%s)" (Quill_doc.data_path doc d) ]
  in
  List.concat_map output r.outputs
  @ match r.error with None -> [] | Some e -> "(error)" :: lines (e :> string)

let cell_diff r (stored : Quill_doc.cell) (ran : Quill_doc.cell) =
  if stored.region = ran.region then None
  else
    let where = Printf.sprintf "%s:%d" stored.loc.file stored.loc.first_line in
    let body =
      line_diff
        (region_lines r.doc stored.region)
        (region_lines r.result ran.region)
    in
    Some
      (String.concat "\n"
         (("--- " ^ where ^ " (stored)")
         :: ("+++ " ^ where ^ " (this run)")
         :: body))

let figure_diffs r =
  let keep = referenced r and present = present r in
  let drawn path = List.assoc path r.figures in
  List.filter_map
    (fun path ->
      if not (List.mem path present) then Some (path ^ ": missing")
      else if not (holds r (path, drawn path)) then Some (path ^ ": differs")
      else None)
    keep
  @ List.filter_map
      (fun path ->
        if List.mem path keep then None else Some (path ^ ": not referenced"))
      present

let diff r =
  let cells =
    List.filter_map Fun.id
      (List.map2 (cell_diff r) (Quill_doc.cells r.doc)
         (Quill_doc.cells r.result))
  in
  let figures = figure_diffs r in
  let stamp =
    if cells = [] && Quill_doc.to_string r.doc <> Quill_doc.to_string r.result
    then
      [
        Quill_doc.file r.doc
        ^ ": the stamp is out of date: the notebook changed since its last run";
      ]
    else []
  in
  match cells @ figures @ stamp with
  | [] -> None
  | reports -> Some (String.concat "\n" reports)
