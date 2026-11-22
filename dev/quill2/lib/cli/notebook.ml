(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type error = Malformed of Quill_doc.error list | Failed of string

let failed fmt = Printf.ksprintf (fun s -> Error (Failed s)) fmt
let ( let* ) = Result.bind

let at (c : Quill_doc.cell) message =
  Format.asprintf "%a:@\nError: %s" Quill_doc.pp_loc c.loc message

(* Files *)

let read_file path = In_channel.with_open_bin path In_channel.input_all

(* [write_file path s] writes [s] to [path] through a temporary file in the same
   directory renamed over it, so a reader sees the old bytes or the new ones,
   never a part. *)
let write_file path s =
  let dir = Filename.dirname path in
  let tmp =
    Filename.temp_file ~temp_dir:dir ("." ^ Filename.basename path) ".tmp"
  in
  Out_channel.with_open_bin tmp (fun oc -> Out_channel.output_string oc s);
  Sys.rename tmp path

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

let format_of_mime = function
  | "image/svg+xml" -> Some Quill_doc.Svg
  | "image/png" -> Some Quill_doc.Png
  | _ -> None

(* An alt text is one line. *)
let one_line s =
  String.trim (String.map (function '\n' | '\r' -> ' ' | c -> c) s)

(* [region doc c outcome] is the region of [c] for [outcome] and the figures it
   drew, or why the run stops at [c]. *)
let region doc (c : Quill_doc.cell) (o : Quill_protocol.outcome) =
  let figure ~mime ~data ~text =
    match format_of_mime mime with
    | None ->
        Error
          (Failed
             (at c
                (Printf.sprintf "the cell displays %s, which pages cannot show"
                   mime)))
    | Some format ->
        let alt =
          match c.caption with Some caption -> caption | None -> one_line text
        in
        let f =
          { Quill_doc.digest = Digest.BLAKE128.string data; format; alt }
        in
        Ok (Quill_doc.Figure f, (Quill_doc.figure_path doc f, data))
  in
  let rec outputs acc figures = function
    | [] -> Ok (List.rev acc, List.rev figures)
    | Quill_protocol.Text s :: rest -> (
        match Quill_doc.text s with
        | None -> outputs acc figures rest
        | Some s -> outputs (Quill_doc.Text s :: acc) figures rest)
    | Display { mime; data; text } :: rest ->
        let* output, file = figure ~mime ~data ~text in
        outputs (output :: acc) (file :: figures) rest
  in
  let* outs, figures = outputs [] [] o.outputs in
  match (o.error, c.fails) with
  | Some e, false -> Error (Failed e)
  | None, true -> Error (Failed (at c "this .fails cell succeeded"))
  | _ when (c.id <> None || c.caption <> None) && figures = [] ->
      Error
        (Failed (at c "this cell has an #id or a caption and draws no figure"))
  | error, _ ->
      let error = Option.bind error Quill_doc.text in
      Ok ({ Quill_doc.outputs = outs; error }, figures)

let request (c : Quill_doc.cell) =
  {
    Quill_protocol.file = c.loc.file;
    line = c.loc.first_line + 1;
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

let run ~runner ~libraries doc =
  let file = Quill_doc.file doc in
  match Child.spawn ~exe:runner ~dir:(Filename.dirname file) with
  | Error e -> failed "%s: %s" file e
  | Ok child -> (
      Fun.protect ~finally:(fun () -> Child.kill child) @@ fun () ->
      let rec cells regions figures = function
        | [] -> Ok (List.rev regions, figures)
        | c :: rest -> (
            match Child.run child (request c) with
            | Error e -> Error (Failed (at c e))
            | Ok outcome ->
                let* region, drawn = region doc c outcome in
                cells (region :: regions) (figures @ drawn) rest)
      in
      match
        mismatch ~runner ~linked:(Child.libraries child) ~declared:libraries
      with
      | Some e -> failed "%s: %s" file e
      | None ->
          let* regions, figures = cells [] [] (Quill_doc.cells doc) in
          Ok { doc; result = Quill_doc.with_regions doc regions; figures })

(* Figure directory *)

let notebook_dir r = Filename.dirname (Quill_doc.file r.doc)

(* The figure files the result references, relative to the notebook. *)
let referenced r =
  Quill_doc.cells r.result
  |> List.concat_map (fun (c : Quill_doc.cell) -> c.region.outputs)
  |> List.filter_map (function
    | Quill_doc.Figure f -> Some (Quill_doc.figure_path r.result f)
    | Text _ -> None)
  |> List.sort_uniq String.compare

let figure_dir r = Quill_doc.figure_dir r.doc

(* The files in the figure directory, relative to the notebook. *)
let present r =
  let dir = Filename.concat (notebook_dir r) (figure_dir r) in
  match Sys.readdir dir with
  | exception Sys_error _ -> []
  | names ->
      Array.to_list names
      |> List.map (Filename.concat (figure_dir r))
      |> List.sort String.compare

let holds r (path, bytes) =
  let path = Filename.concat (notebook_dir r) path in
  match read_file path with s -> s = bytes | exception Sys_error _ -> false

(* Writing *)

let with_lock file f =
  match Unix.openfile file [ O_RDWR; O_CLOEXEC ] 0 with
  | exception Unix.Unix_error (e, _, _) ->
      failed "%s: %s" file (Unix.error_message e)
  | fd -> (
      Fun.protect ~finally:(fun () -> Unix.close fd) @@ fun () ->
      match Unix.lockf fd F_TLOCK 0 with
      | exception Unix.Unix_error _ ->
          failed "%s: another quill is writing it" file
      | () -> f ())

let write r =
  let file = Quill_doc.file r.doc in
  let dir = notebook_dir r in
  with_lock file @@ fun () ->
  if read_file file <> Quill_doc.to_string r.doc then
    failed "%s: the file changed during the run; nothing was written" file
  else begin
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
