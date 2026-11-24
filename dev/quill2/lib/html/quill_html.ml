(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Cmarkit
module C = Cmarkit_renderer.Context

let highlight = Highlight.to_html
let strf = Printf.sprintf

let escape s =
  let b = Buffer.create (String.length s) in
  Highlight.add_escaped b s;
  Buffer.contents b

(* Errors *)

type error = Quill_doc.error

let error meta message : error = { loc = Quill_doc.loc_of_meta meta; message }

let error_at_start file message : error =
  {
    loc = { file; first_line = 1; first = 0; last_line = 1; last = 0 };
    message;
  }

let in_file_order es =
  let compare (e0 : error) (e1 : error) =
    compare (e0.loc.first_line, e0.loc.first) (e1.loc.first_line, e1.loc.first)
  in
  List.stable_sort compare es

let err_title = "a page starts with its title, a # heading"
let err_math = "math is not rendered yet: write it as code"

(* Paths and destinations *)

(* [normalize p] is [p] without empty and [.] segments, each [..] removing the
   segment before it, as in [a/./b/../c] for [a/c]. *)
let normalize path =
  let absolute = String.starts_with ~prefix:"/" path in
  let rec loop acc = function
    | [] -> List.rev acc
    | ("" | ".") :: rest -> loop acc rest
    | ".." :: rest -> (
        match acc with
        | seg :: acc when seg <> ".." -> loop acc rest
        | _ when absolute -> loop acc rest
        | _ -> loop (".." :: acc) rest)
    | seg :: rest -> loop (seg :: acc) rest
  in
  let p = String.concat "/" (loop [] (String.split_on_char '/' path)) in
  if absolute then "/" ^ p else p

let join dir path = normalize (dir ^ "/" ^ path)

let segments path =
  List.filter (fun s -> s <> "" && s <> ".") (String.split_on_char '/' path)

(* [relative ~from file] is the path of [file] from the directory of [from],
   both normalized and below a common directory. *)
let relative ~from file =
  let rec drop a b =
    match (a, b) with x :: a, y :: b when x = y -> drop a b | _ -> (a, b)
  in
  let ups, downs =
    drop (segments (Filename.dirname from)) (segments (Filename.dirname file))
  in
  String.concat "/"
    (List.map (fun _ -> "..") ups @ downs @ [ Filename.basename file ])

let percent_decode s =
  let n = String.length s in
  let b = Buffer.create n in
  let hex c =
    match c with
    | '0' .. '9' -> Some (Char.code c - 48)
    | 'a' .. 'f' -> Some (Char.code c - 87)
    | 'A' .. 'F' -> Some (Char.code c - 55)
    | _ -> None
  in
  let rec loop i =
    if i < n then
      let decoded =
        if s.[i] = '%' && i + 2 < n then
          match (hex s.[i + 1], hex s.[i + 2]) with
          | Some h, Some l -> Some (Char.chr ((16 * h) + l))
          | _ -> None
        else None
      in
      match decoded with
      | Some c ->
          Buffer.add_char b c;
          loop (i + 3)
      | None ->
          Buffer.add_char b s.[i];
          loop (i + 1)
  in
  loop 0;
  Buffer.contents b

(* A fragment as an URL holds it: the bytes that would end it, start another, or
   read as an escape are percent-encoded. *)
let fragment_href f =
  let b = Buffer.create (String.length f + 1) in
  Buffer.add_char b '#';
  let add c =
    if c <= ' ' || c = '\x7f' || String.contains "%#\"<>`" c then
      Buffer.add_string b (strf "%%%02X" (Char.code c))
    else Buffer.add_char b c
  in
  String.iter add f;
  Buffer.contents b

type kind = Link | Image
type dest = { kind : kind; path : string; fragment : string option }

(* A destination is kept as it is when it has a scheme, starts with [/] or is
   empty; a fragment alone points into the page itself. *)
type target = Kept of string | Here of string | Relative of dest

let target kind d =
  if d = "" || Option.is_some (Quill_doc.scheme d) || d.[0] = '/' then Kept d
  else if d.[0] = '#' then
    Here (percent_decode (String.sub d 1 (String.length d - 1)))
  else
    match String.index_opt d '#' with
    | None -> Relative { kind; path = percent_decode d; fragment = None }
    | Some i ->
        let path = percent_decode (String.sub d 0 i) in
        let fragment = String.sub d (i + 1) (String.length d - i - 1) in
        Relative { kind; path; fragment = Some (percent_decode fragment) }

let link_dest defs l =
  match Inline.Link.reference_definition defs l with
  | Some (Link_definition.Def (ld, _)) -> Link_definition.dest ld
  | _ -> None

(* Trees *)

let block_list = function Block.Blocks (bs, _) -> bs | b -> [ b ]
let blocks t = block_list (Doc.block (Quill_doc.doc t))

let is_ordered l =
  match Block.List'.type' l with `Ordered _ -> true | `Unordered _ -> false

let block_meta b =
  Block.meta ~ext:(function Quill_doc.Cell (_, m) -> m | _ -> Meta.none) b

let plain i =
  let lines = Inline.to_plain_text ~break_on_soft:false i in
  String.concat " " (List.map (String.concat "") lines)

let anchor h =
  match Block.Heading.id h with Some (`Id a | `Auto a) -> a | None -> ""

(* Blank lines and comments, which render nothing. *)
let is_aside = function
  | Block.Blank_line _ | Block.Html_block _ -> true
  | _ -> false

let rec drop_asides = function
  | b :: bs when is_aside b -> drop_asides bs
  | bs -> bs

type head = {
  heading : Block.Heading.t;
  title : string;
  title_meta : Meta.t;
  lede : Block.Paragraph.t option;
  rest : Block.t list;
}

let head t =
  match drop_asides (blocks t) with
  | Block.Heading (heading, title_meta) :: bs
    when Block.Heading.level heading = 1 -> (
      let title = plain (Block.Heading.inline heading) in
      match drop_asides bs with
      | Block.Paragraph (p, _) :: rest ->
          Ok { heading; title; title_meta; lede = Some p; rest }
      | _ -> Ok { heading; title; title_meta; lede = None; rest = bs })
  | b :: _ -> Error (error (block_meta b) err_title)
  | [] -> Error (error_at_start (Quill_doc.file t) err_title)

let fold_doc ~block ~inline acc t =
  let block _ acc b =
    match block acc b with Some acc -> Folder.ret acc | None -> Folder.default
  in
  let inline _ acc i =
    match inline acc i with
    | Some acc -> Folder.ret acc
    | None -> Folder.default
  in
  let block_ext_default _ acc _ = acc in
  Folder.fold_doc
    (Folder.make ~block_ext_default ~block ~inline ())
    acc (Quill_doc.doc t)

let math_errors t =
  let block acc = function
    | Block.Ext_math_block (_, meta) -> Some (error meta err_math :: acc)
    | _ -> None
  in
  let inline acc = function
    | Inline.Ext_math_span (_, meta) -> Some (error meta err_math :: acc)
    | _ -> None
  in
  List.rev (fold_doc ~block ~inline [] t)

(* Outlines: a page's anchors and, in a numbered chapter, its numbers *)

(* [anchors] are the headings' anchors and the cells' ids; [sections] number
   anchors, as [3.2], and [figures] cell indices, as [3.4]. *)
type outline = {
  anchors : string list;
  sections : (string * string) list;
  figures : (int * string) list;
}

let headings t =
  let block acc = function
    | Block.Heading (h, _) -> Some ((Block.Heading.level h, anchor h) :: acc)
    | _ -> None
  in
  List.rev (fold_doc ~block ~inline:(fun _ _ -> None) [] t)

let number_sections n headings =
  let section = ref 0 and subsection = ref 0 in
  let number (level, a) =
    match level with
    | 2 ->
        incr section;
        subsection := 0;
        Some (a, strf "%d.%d" n !section)
    | 3 when !section > 0 ->
        incr subsection;
        Some (a, strf "%d.%d.%d" n !section !subsection)
    | _ -> None
  in
  List.filter_map number headings

let number_figures n cells =
  let count = ref 0 in
  let number i (c : Quill_doc.cell) =
    if Option.is_none c.caption then None
    else begin
      incr count;
      Some (i, strf "%d.%d" n !count)
    end
  in
  List.filter_map Fun.id (List.mapi number cells)

let outline ?chapter t =
  let headings = headings t and cells = Quill_doc.cells t in
  let ids = List.filter_map (fun (c : Quill_doc.cell) -> c.id) cells in
  let anchors = List.map snd headings @ ids in
  match chapter with
  | None -> { anchors; sections = []; figures = [] }
  | Some n ->
      {
        anchors;
        sections = number_sections n headings;
        figures = number_figures n cells;
      }

(* Books *)

(* A page of a book. [path] is its file, normalized, and [chapter] its number
   when it is a numbered chapter. *)
type entry = {
  doc : Quill_doc.t;
  path : string;
  title : string;
  title_anchor : string;
  chapter : int option;
  outline : outline;
}

type book = { index : entry; chapters : entry list }

let chapters b = List.map (fun e -> e.doc) b.chapters
let pages b = b.index :: b.chapters
let find_entry b path = List.find_opt (fun e -> e.path = path) (pages b)

let entry ?chapter ~path doc (h : head) =
  {
    doc;
    path;
    title = h.title;
    title_anchor = anchor h.heading;
    chapter;
    outline = outline ?chapter doc;
  }

type item = { meta : Meta.t; file : string; numbered : bool }

let err_index = "an index holds only headings, paragraphs and lists of chapters"
let err_item = "an item of an index is one link to a chapter's .md file"
let err_below = "a chapter lies in the index's directory or below it"
let err_separator = "a chapter's path separates its directories with /"

(* [item_link defs i] is the inline of the list item [i] and its destination,
   when [i] holds one link and nothing else. *)
let item_link defs i =
  match
    List.filter
      (fun b -> not (is_aside b))
      (block_list (Block.List_item.block i))
  with
  | [ Block.Paragraph (p, _) ] -> (
      let inline = Block.Paragraph.inline p in
      match Inline.normalize inline with
      | Inline.Link (l, _) ->
          Option.map (fun (d, _) -> (inline, d)) (link_dest defs l)
      | _ -> None)
  | _ -> None

(* [index_items index h] is the chapters that [index], whose head is [h], lists,
   in order, and what is wrong with it. *)
let index_items index h =
  let defs = Doc.defs (Quill_doc.doc index) in
  let dir = Filename.dirname (Quill_doc.file index) in
  let item ~numbered (i, meta) =
    match Option.map (fun (_, d) -> target Link d) (item_link defs i) with
    | Some (Relative { path; fragment = None; _ })
      when Filename.check_suffix path ".md" ->
        if String.contains path '\\' then Error (error meta err_separator)
        else if List.mem ".." (segments (normalize path)) then
          Error (error meta err_below)
        else Ok { meta; file = join dir path; numbered }
    | _ -> Error (error meta err_item)
  in
  let block = function
    | Block.Heading _ | Block.Paragraph _ | Block.Link_reference_definition _ ->
        []
    | b when is_aside b -> []
    | Block.List (l, _) ->
        List.map (item ~numbered:(is_ordered l)) (Block.List'.items l)
    | Quill_doc.Cell (_, meta) ->
        [ Error (error meta "an index holds no cell") ]
    | b -> [ Error (error (block_meta b) err_index) ]
  in
  List.concat_map block h.rest

let err_twice = "this chapter is listed twice"
let err_self = "an index does not list itself"

(* [read_chapters ~index ~read items] is the chapters of [items], the errors at
   their links, and the chapters' own errors. *)
let read_chapters ~index ~read items =
  let count = ref 0 and seen = ref [] in
  let at_links = ref [] and inside = ref [] in
  let at_link it message = at_links := error it.meta message :: !at_links in
  let chapter it =
    let chapter =
      if it.numbered then (
        incr count;
        Some !count)
      else None
    in
    if it.file = index then (
      at_link it err_self;
      None)
    else if List.mem it.file !seen then (
      at_link it err_twice;
      None)
    else begin
      seen := it.file :: !seen;
      match Result.map (Quill_doc.of_string ~file:it.file) (read it.file) with
      | Error msg ->
          at_link it msg;
          None
      | Ok (Error es) ->
          inside := List.rev_append es !inside;
          None
      | Ok (Ok doc) -> (
          match head doc with
          | Ok h -> Some (entry ?chapter ~path:it.file doc h)
          | Error e ->
              inside := e :: !inside;
              None)
    end
  in
  let chapters = List.filter_map chapter items in
  (chapters, List.rev !at_links, List.rev !inside)

(* [anchor_errors b] is each link between pages of [b] whose fragment names no
   anchor of its target. *)
let anchor_errors b =
  let check page acc l meta =
    match link_dest (Doc.defs (Quill_doc.doc page.doc)) l with
    | None -> acc
    | Some (d, _) -> (
        match target Link d with
        | Relative { path; fragment = Some f; _ } -> (
            let file = join (Filename.dirname page.path) path in
            match find_entry b file with
            | Some e when not (List.mem f e.outline.anchors) ->
                error meta (strf "%s has no anchor %s" (Quill_doc.file e.doc) f)
                :: acc
            | _ -> acc)
        | _ -> acc)
  in
  let page_errors page =
    let inline acc = function
      | Inline.Link (l, meta) -> Some (check page acc l meta)
      | _ -> None
    in
    List.rev (fold_doc ~block:(fun _ _ -> None) ~inline [] page.doc)
  in
  List.concat_map page_errors (pages b)

let book index ~read =
  match head index with
  | Error e -> Error [ e ]
  | Ok h -> (
      let path = normalize (Quill_doc.file index) in
      let items, item_errors =
        List.partition_map
          (function Ok it -> Either.Left it | Error e -> Either.Right e)
          (index_items index h)
      in
      let chapters, at_links, inside = read_chapters ~index:path ~read items in
      let b = { index = entry ~path index h; chapters } in
      match
        in_file_order (item_errors @ at_links) @ inside @ anchor_errors b
      with
      | [] -> Ok b
      | errors -> Error errors)

(* Pages *)

type nav = { href : string; title : string }

type mark =
  | Running
  | Queued
  | Stale of string
  | Blocked of string
  | Off_file of string
  | Stopped

type control =
  | Range of { min : string; max : string; step : string }
  | Checkbox
  | Menu of string list
  | Field

type input = {
  label : string;
  control : control;
  value : string;
  default : string;
  note : string option;
}

type page = {
  title : string;
  anchor : string;
  number : string option;
  lede : string option;
  description : string;
  body : string;
  cells : string list;
  contents : (string * string) list;
  previous : nav option;
  next : nav option;
}

(* The rendering of a page. [path] is its file, normalized, and [self] its entry
   in [book]. [cell] is the index of the next cell, [notes] the numbers of the
   footnotes cited so far, and [pending] those not yet shown, latest first. *)
type state = {
  link : dest -> (string, string) result;
  doc : Quill_doc.t;
  path : string;
  book : book option;
  self : entry option;
  outline : outline;
  marks : (int * mark) list;
  inputs : (int * input list) list;
  times : (int * float) list;
  actions : bool;
  mutable cell : int;
  mutable cells : string list; (* The cells' elements so far, latest first. *)
  mutable notes : (string * int) list;
  mutable pending : (int * Block.Footnote.t) list;
  mutable contents : (string * string) list;
  mutable errors : error list;
}

let report st meta message = st.errors <- error meta message :: st.errors

let report_at st (loc : Quill_doc.loc) message =
  st.errors <- { loc; message } :: st.errors

(* [href st dest ~report] is the URL of [dest], or [""] after [report] is given
   the error of [st.link]. *)
let href st dest ~report =
  match st.link dest with
  | Ok url -> url ^ Option.fold ~none:"" ~some:fragment_href dest.fragment
  | Error msg ->
      report msg;
      ""

(* [url st kind d meta] is the URL that the destination [d], written at [meta],
   reads as on the page. *)
let err_image_host =
  "an image is a file beside the notebook: a page loads nothing from another \
   host"

let url st kind d meta =
  match target kind d with
  | Kept d ->
      if kind = Image && Option.is_some (Quill_doc.scheme d) then
        report st meta err_image_host;
      d
  | Here f ->
      if not (List.mem f st.outline.anchors) then
        report st meta (strf "this page has no anchor %s" f);
      fragment_href f
  | Relative dest -> href st dest ~report:(report st meta)

let err_ref = "a § link names a numbered chapter, section or figure"
let err_ref_book = "a § link reads as its target's number only in a book"

let figure_number (e : entry) id =
  let rec index i = function
    | [] -> None
    | (c : Quill_doc.cell) :: cs ->
        if c.id = Some id then Some i else index (i + 1) cs
  in
  Option.bind
    (index 0 (Quill_doc.cells e.doc))
    (fun i -> List.assoc_opt i e.outline.figures)

(* [reference st d] is the text of a [§] link to [d]: its target's number. *)
let reference st d =
  let chapter (e : entry) =
    match e.chapter with
    | Some n -> Ok (strf "Chapter %d" n)
    | None -> Error err_ref
  in
  match (st.book, st.self) with
  | Some b, Some self -> (
      let page, fragment =
        match target Link d with
        | Here f -> (Some self, Some f)
        | Relative r ->
            (find_entry b (join (Filename.dirname st.path) r.path), r.fragment)
        | Kept _ -> (None, None)
      in
      match (page, fragment) with
      | None, _ -> Error err_ref
      | Some e, None -> chapter e
      | Some (e : entry), Some f when f = e.title_anchor -> chapter e
      | Some e, Some f -> (
          match (List.assoc_opt f e.outline.sections, figure_number e f) with
          | Some n, _ -> Ok ("§" ^ n)
          | None, Some n -> Ok ("Figure " ^ n)
          | None, None -> Error err_ref))
  | _ -> Error err_ref_book

let is_reference l = plain (Inline.Link.text l) = "§"

(* Inlines *)

let dest_of ld meta =
  match Link_definition.dest ld with
  | None -> ("", meta)
  | Some (d, m) -> (d, if Textloc.is_none (Meta.textloc m) then meta else m)

let title_attr c ld =
  match Link_definition.title ld with
  | None -> ()
  | Some lines ->
      let title =
        String.concat "\n" (List.map Block_line.tight_to_string lines)
      in
      C.string c (strf " title=\"%s\"" (escape title))

let link st c l ld meta =
  let d, dmeta = dest_of ld meta in
  C.string c (strf "<a href=\"%s\"" (escape (url st Link d dmeta)));
  title_attr c ld;
  if is_reference l then begin
    let text =
      match reference st d with
      | Ok text -> text
      | Error msg ->
          report st dmeta msg;
          "§"
    in
    C.string c (strf " class=\"ref\">%s" (escape text))
  end
  else begin
    C.string c ">";
    C.inline c (Inline.Link.text l)
  end;
  C.string c "</a>"

let image st c l ld meta =
  let d, dmeta = dest_of ld meta in
  let alt = plain (Inline.Link.text l) in
  C.string c
    (strf "<img src=\"%s\" alt=\"%s\""
       (escape (url st Image d dmeta))
       (escape alt));
  title_attr c ld;
  C.string c ">"

(* A footnote is numbered when first cited, and shown after the top-level block
   that cites it. *)
let note_ref st c l fn =
  let key =
    Option.fold ~none:"" ~some:Label.key (Inline.Link.referenced_label l)
  in
  let n =
    match List.assoc_opt key st.notes with
    | Some n -> n
    | None ->
        let n = List.length st.notes + 1 in
        st.notes <- (key, n) :: st.notes;
        st.pending <- (n, fn) :: st.pending;
        n
  in
  C.string c
    (strf
       "<sup class=\"note-ref\"><a href=\"#fn.%d\" \
        role=\"doc-noteref\">%d</a></sup>"
       n n)

let inline st c = function
  | Inline.Link (l, meta) -> (
      match Inline.Link.reference_definition (C.get_defs c) l with
      | Some (Block.Footnote.Def (fn, _)) ->
          note_ref st c l fn;
          true
      | Some (Link_definition.Def (ld, _)) ->
          link st c l ld meta;
          true
      | _ -> false)
  | Inline.Image (l, meta) -> (
      match Inline.Link.reference_definition (C.get_defs c) l with
      | Some (Link_definition.Def (ld, _)) ->
          image st c l ld meta;
          true
      | _ -> false)
  | Inline.Raw_html _ -> true
  | _ -> false

(* Blocks *)

let number_span n = strf "<span class=\"number\">%s</span> " (escape n)

(* [unlinked st defs i] is [i] as the contents show it: links as their text, a
   [§] link as its target's number, images as their alternative text, and
   without footnote references and comments. Rendering it reports nothing. *)
let unlinked st defs i =
  let text s meta = Mapper.ret (Inline.Text (s, meta)) in
  let inline m = function
    | Inline.Link (l, meta) -> (
        match Inline.Link.reference_definition defs l with
        | Some (Block.Footnote.Def _) -> Mapper.delete
        | Some (Link_definition.Def (ld, _)) when is_reference l ->
            let d = fst (dest_of ld meta) in
            text (Result.value ~default:"§" (reference st d)) meta
        | _ -> (
            match Mapper.map_inline m (Inline.Link.text l) with
            | Some i -> Mapper.ret i
            | None -> Mapper.delete))
    | Inline.Image (l, meta) -> text (plain (Inline.Link.text l)) meta
    | Inline.Autolink (a, meta) -> text (fst (Inline.Autolink.link a)) meta
    | Inline.Raw_html _ -> Mapper.delete
    | _ -> Mapper.default
  in
  Mapper.map_inline (Mapper.make ~inline ()) i

let heading st c h =
  let level = Block.Heading.level h and a = anchor h in
  let number =
    Option.fold ~none:"" ~some:number_span
      (List.assoc_opt a st.outline.sections)
  in
  C.string c (strf "<h%d id=\"%s\">%s" level (escape a) number);
  C.inline c (Block.Heading.inline h);
  C.string c (strf "</h%d>\n" level);
  if level = 2 then begin
    let b = C.buffer c in
    let start = Buffer.length b in
    C.string c number;
    Option.iter (C.inline c)
      (unlinked st (C.get_defs c) (Block.Heading.inline h));
    let html = Buffer.sub b start (Buffer.length b - start) in
    Buffer.truncate b start;
    st.contents <- (a, html) :: st.contents
  end

let code_block c cb =
  let code =
    String.concat ""
      (List.map (fun (l, _) -> l ^ "\n") (Block.Code_block.code cb))
  in
  let lang =
    match Block.Code_block.info_string cb with
    | None -> None
    | Some (info, _) ->
        Option.map fst (Block.Code_block.language_of_info_string info)
  in
  C.string c "<pre class=\"code\" tabindex=\"0\"><code";
  Option.iter
    (fun l -> C.string c (strf " class=\"language-%s\"" (escape l)))
    lang;
  C.string c ">";
  C.string c (if lang = Some "ocaml" then highlight code else escape code);
  C.string c "</code></pre>\n"

let figure_url st (cell : Quill_doc.cell) f =
  let dest =
    { kind = Image; path = Quill_doc.figure_path st.doc f; fragment = None }
  in
  href st dest ~report:(report_at st cell.loc)

(* [figure_html st n cell img] is the figure of the cell [n], which has an id or
   a caption: the image [img], then its number and caption. *)
let figure_html st n (cell : Quill_doc.cell) img =
  let id =
    Option.fold ~none:"" ~some:(fun id -> strf " id=\"%s\"" (escape id)) cell.id
  in
  let caption =
    match cell.caption with
    | None -> ""
    | Some caption ->
        let number =
          Option.fold ~none:""
            ~some:(fun n -> number_span ("Figure " ^ n))
            (List.assoc_opt n st.outline.figures)
        in
        strf "<figcaption>%s%s</figcaption>" number (escape caption)
  in
  strf "<figure%s>%s%s</figure>\n" id img caption

let pre cls text =
  strf "<pre class=\"%s\" tabindex=\"0\"><samp>%s</samp></pre>\n" cls
    (escape text)

(* A cell with an id or a caption shows its first figure as a figure. *)
let outputs st n (cell : Quill_doc.cell) =
  let img f =
    strf "<img src=\"%s\" alt=\"%s\">"
      (escape (figure_url st cell f))
      (escape f.Quill_doc.alt)
  in
  let output = function
    | Quill_doc.Text t -> pre "output" (t :> string)
    | Quill_doc.Figure f -> img f ^ "\n"
  in
  let labelled = Option.is_some cell.id || Option.is_some cell.caption in
  let rec html = function
    | [] -> []
    | Quill_doc.Figure f :: rest when labelled ->
        figure_html st n cell (img f) :: List.map output rest
    | o :: rest -> output o :: html rest
  in
  let error =
    Option.fold ~none:""
      ~some:(fun (e : Quill_doc.text) -> pre "error" (e :> string))
      cell.region.error
  in
  String.concat "" (html cell.region.outputs) ^ error

(* A mark is its [data-mark], its label, and its reason, or [""]. *)
let mark_html m =
  match m with
  | Running -> ("running", "Running", "")
  | Queued -> ("queued", "Queued", "")
  | Stale why -> ("stale", "Stale", why)
  | Blocked why -> ("blocked", "Blocked", if why = "" then "" else "by " ^ why)
  | Off_file why -> ("off-file", "Off the file", why)
  | Stopped -> ("stopped", "Stopped", "")

(* Icons of a cell's actions, drawn in the text's colour. *)
let run_icon =
  "<svg viewBox=\"0 0 16 16\" aria-hidden=\"true\"><path d=\"M4.5 \
   2.5v11l9-5.5z\" fill=\"currentColor\"/></svg>"

let delete_icon =
  "<svg viewBox=\"0 0 16 16\" aria-hidden=\"true\"><path d=\"M2.5 4h11M6 \
   4V2.5h4V4M4 4l.75 9.5h6.5L12 4M6.75 6.5v4.5M9.25 6.5v4.5\"/></svg>"

(* [add_html ~label] is the line that adds a cell, with its button. *)
let add_html ~label =
  strf
    "<div class=\"insert\"><button type=\"button\" class=\"add\" \
     aria-label=\"%s\">+ Cell</button></div>\n"
    label

(* [tools n] is the toolbar of cell [n], from 0. *)
let tools n =
  let button kind icon what =
    let name = strf "%s cell %d" what (n + 1) in
    strf
      "<button type=\"button\" class=\"%s\" aria-label=\"%s\" \
       title=\"%s\">%s</button>"
      kind name name icon
  in
  strf "<span class=\"tools\"><span>Cell %d</span>%s%s</span>" (n + 1)
    (button "run" run_icon "Run to")
    (button "delete" delete_icon "Delete")

(* [duration s] is [s] seconds, to two figures. *)
let duration s =
  if s < 10. then strf "%.1f s" s
  else if s < 60. then strf "%.0f s" s
  else strf "%d min %d s" (truncate s / 60) (truncate s mod 60)

(* An input's control sits in an element that names it in [data-input], which
   the live page's script reads when the control changes. The label holds only
   the input's name and its control, which it names. *)
let control_html (i : input) =
  let control =
    match i.control with
    | Range { min; max; step } ->
        strf
          "<input type=\"range\" min=\"%s\" max=\"%s\" step=\"%s\" \
           value=\"%s\" aria-valuetext=\"%s\"></label><output>%s</output>"
          (escape min) (escape max) (escape step) (escape i.value)
          (escape i.value) (escape i.value)
    | Checkbox ->
        strf "<input type=\"checkbox\"%s></label>"
          (if i.value = "true" then " checked" else "")
    | Menu choices ->
        let option c =
          strf "<option value=\"%s\"%s>%s</option>" (escape c)
            (if c = i.value then " selected" else "")
            (escape c)
        in
        strf "<select>%s</select></label>"
          (String.concat "" (List.map option choices))
    | Field ->
        strf "<input type=\"text\" value=\"%s\"></label>" (escape i.value)
  in
  let note =
    Option.fold ~none:""
      ~some:(fun n -> strf "<small>%s</small>" (escape n))
      i.note
  in
  strf
    "<div class=\"input\" data-input=\"%s\"><label><span>%s</span>%s<button \
     type=\"button\" class=\"reset\" data-default=\"%s\">Reset</button>%s</div>\n"
    (escape i.label) (escape i.label) control (escape i.default) note

let cell_html st c (cell : Quill_doc.cell) =
  let n = st.cell in
  st.cell <- n + 1;
  let has_figure =
    List.exists
      (function Quill_doc.Figure _ -> true | Text _ -> false)
      cell.region.outputs
  in
  let id =
    match cell.id with
    | Some id when not has_figure -> strf " id=\"%s\"" (escape id)
    | _ -> ""
  in
  let mark = List.assoc_opt n st.marks in
  let marked =
    Option.fold ~none:""
      ~some:(fun m ->
        let kind, _, _ = mark_html m in
        strf " data-mark=\"%s\"" kind)
      mark
  in
  (* A reason the cell above showed already is for screen readers, and the
     label's title. *)
  let repeated =
    n > 0 && mark <> None && List.assoc_opt (n - 1) st.marks = mark
  in
  let state =
    let label =
      Option.fold ~none:""
        ~some:(fun m ->
          let _, label, why = mark_html m in
          let why = escape why in
          if why = "" then strf "<strong>%s</strong>" label
          else if repeated then
            strf
              "<strong title=\"%s\">%s</strong> <span class=\"why \
               hidden\">%s</span>"
              why label why
          else
            strf "<strong>%s</strong> <span class=\"why\">%s</span>" label why)
        mark
    and time =
      Option.fold ~none:""
        ~some:(fun s -> strf "<span class=\"time\">%s</span>" (duration s))
        (List.assoc_opt n st.times)
    (* A live page's cell has its actions at the end of its state's row. *)
    and tools = if st.actions then tools n else "" in
    if label = "" && time = "" && tools = "" then ""
    else strf "<p class=\"state\">%s%s%s</p>\n" label time tools
  in
  (* A live page's cell is its group's one tab stop, so its code is not. *)
  let code =
    if cell.hide then
      strf "<template data-cell>%s</template>\n" (escape cell.source)
    else
      strf
        "<pre class=\"code\"%s><code class=\"language-ocaml\">%s</code></pre>\n"
        (if st.actions then "" else " tabindex=\"0\"")
        (highlight cell.source)
  in
  let controls =
    String.concat ""
      (List.map control_html
         (Option.value ~default:[] (List.assoc_opt n st.inputs)))
  in
  let group, add =
    if not st.actions then ("", "")
    else
      ( strf " role=\"group\" aria-label=\"Cell %d\"" (n + 1),
        add_html ~label:(strf "Add a cell below cell %d" (n + 1)) )
  in
  let html =
    strf
      "<div class=\"cell\" data-cell=\"%d\"%s%s%s>\n\
       %s<div class=\"outputs\">%s%s%s</div>\n\
       %s</div>\n"
      n id marked group code state controls (outputs st n cell) add
  in
  st.cells <- html :: st.cells;
  C.string c html

let alerts =
  [
    ("[!NOTE]", "note", "Note");
    ("[!TIP]", "tip", "Tip");
    ("[!IMPORTANT]", "important", "Important");
    ("[!WARNING]", "warning", "Warning");
    ("[!CAUTION]", "caution", "Caution");
  ]

(* [alert q] is the kind of alert [q] is, its name, and its blocks after the
   marker line, if [q]'s first line is a marker alone. *)
let alert q =
  match drop_asides (block_list (Block.Block_quote.block q)) with
  | Block.Paragraph (p, meta) :: rest -> (
      let marker, after =
        match Inline.normalize (Block.Paragraph.inline p) with
        | Inline.Text (s, _) -> (s, [])
        | Inline.Inlines (Inline.Text (s, _) :: Inline.Break _ :: after, _) ->
            (s, after)
        | _ -> ("", [])
      in
      match List.find_opt (fun (m, _, _) -> m = marker) alerts with
      | None -> None
      | Some (_, cls, name) ->
          let first =
            Block.Paragraph.make (Inline.Inlines (after, Meta.none))
          in
          let rest =
            if after = [] then rest else Block.Paragraph (first, meta) :: rest
          in
          Some (cls, name, rest))
  | _ -> None

let alert_html c (cls, name, blocks) =
  C.string c
    (strf
       "<div class=\"alert %s\" role=\"note\">\n\
        <p class=\"alert-title\">%s</p>\n"
       cls name);
  List.iter (C.block c) blocks;
  C.string c "</div>\n"

(* The index's lists are the book's contents, each ordered item with its
   chapter's number. *)
let contents_list st b c l =
  let defs = C.get_defs c in
  let dir = Filename.dirname st.path in
  let tag = if is_ordered l then "ol" else "ul" in
  let item (i, _) =
    C.string c "<li>";
    (match item_link defs i with
    | None -> ()
    | Some (inline, d) ->
        let number =
          match target Link d with
          | Relative r ->
              Option.bind (find_entry b (join dir r.path)) (fun e -> e.chapter)
          | Kept _ | Here _ -> None
        in
        Option.iter (fun n -> C.string c (number_span (string_of_int n))) number;
        C.inline c inline);
    C.string c "</li>\n"
  in
  C.string c (strf "<%s class=\"toc\">\n" tag);
  List.iter item (Block.List'.items l);
  C.string c (strf "</%s>\n" tag)

let base = Cmarkit_html.renderer ~safe:true ()

let block st c = function
  | Block.Heading (h, _) ->
      heading st c h;
      true
  | Quill_doc.Cell (cell, _) ->
      cell_html st c cell;
      true
  | Block.Code_block (cb, _) ->
      code_block c cb;
      true
  | Block.Html_block _ -> true
  | Block.Ext_table _ as b ->
      C.string c "<div class=\"table\" tabindex=\"0\">\n";
      ignore (Cmarkit_renderer.block base c b);
      C.string c "</div>\n";
      true
  | Block.Block_quote (q, _) -> (
      match alert q with
      | Some a ->
          alert_html c a;
          true
      | None -> false)
  | Block.List (l, _) -> (
      match (st.book, st.self) with
      | Some b, Some e when e.path = b.index.path ->
          contents_list st b c l;
          true
      | _ -> false)
  | _ -> false

let rec flush_notes st c =
  match List.rev st.pending with
  | [] -> ()
  | notes ->
      st.pending <- [];
      C.string c "<aside class=\"notes\">\n";
      let note (n, fn) =
        C.string c
          (strf
             "<div class=\"note\" id=\"fn.%d\" role=\"doc-footnote\"><span \
              class=\"note-n\">%d</span>"
             n n);
        C.block c (Block.Footnote.block fn);
        C.string c "</div>\n"
      in
      List.iter note notes;
      C.string c "</aside>\n";
      flush_notes st c

(* Rendering *)

let page_of b t =
  match find_entry b (normalize (Quill_doc.file t)) with
  | Some e -> e
  | None ->
      invalid_arg
        (strf "Quill_html.render: %s is not a page of the book"
           (Quill_doc.file t))

let neighbours st meta =
  let nav (e : entry) =
    let dest =
      { kind = Link; path = relative ~from:st.path e.path; fragment = None }
    in
    { href = href st dest ~report:(report st meta); title = e.title }
  in
  match (st.book, st.self) with
  | Some b, Some self ->
      let rec find previous = function
        | [] -> (None, None)
        | (e : entry) :: rest when e.path = self.path -> (
            match rest with
            | next :: _ -> (previous, Some next)
            | [] -> (previous, None))
        | e :: rest -> find (Some e) rest
      in
      let previous, next = find None (pages b) in
      (Option.map nav previous, Option.map nav next)
  | _ -> (None, None)

(* The lede and the body are rendered in one pass over [t], so that they number
   footnotes and cells as one page. *)
let render_page st t (h : head) =
  let parts = ref (None, "") in
  let doc c _ =
    let b = C.buffer c in
    let take () =
      let s = Buffer.contents b in
      Buffer.clear b;
      s
    in
    let lede =
      Option.map
        (fun p ->
          C.inline c (Block.Paragraph.inline p);
          take ())
        h.lede
    in
    flush_notes st c;
    List.iter
      (fun bl ->
        C.block c bl;
        flush_notes st c)
      h.rest;
    parts := (lede, take ());
    true
  in
  let r = Cmarkit_renderer.make ~inline:(inline st) ~block:(block st) ~doc () in
  Cmarkit_renderer.buffer_add_doc
    (Cmarkit_renderer.compose base r)
    (Buffer.create 4096) (Quill_doc.doc t);
  let lede, body = !parts in
  let body =
    if st.actions && st.cell = 0 then body ^ add_html ~label:"Add a cell"
    else body
  in
  let previous, next = neighbours st h.title_meta in
  let description =
    match h.lede with
    | Some p -> plain (Block.Paragraph.inline p)
    | None -> h.title
  in
  {
    title = h.title;
    anchor = anchor h.heading;
    number = Option.bind st.self (fun e -> Option.map string_of_int e.chapter);
    lede;
    description;
    body;
    cells = List.rev st.cells;
    contents = List.rev st.contents;
    previous;
    next;
  }

let render ?book ?(marks = []) ?(inputs = []) ?(times = []) ?(actions = false)
    ~link t =
  let self = Option.map (fun b -> page_of b t) book in
  let math = math_errors t in
  match head t with
  | Error e -> Error (in_file_order (e :: math))
  | Ok h -> (
      let outline = match self with Some e -> e.outline | None -> outline t in
      let st =
        {
          link;
          doc = t;
          path = normalize (Quill_doc.file t);
          book;
          self;
          outline;
          marks;
          inputs;
          times;
          actions;
          cell = 0;
          cells = [];
          notes = [];
          pending = [];
          contents = [];
          errors = [];
        }
      in
      let page = render_page st t h in
      match in_file_order (math @ List.rev st.errors) with
      | [] -> Ok page
      | es -> Error es)

(* Documents *)

type assets = Embedded | Shared of { dir : string }

let csp =
  "default-src 'none'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; \
   font-src 'self' data:; base-uri 'none'; form-action 'none'"

let script_csp = csp ^ "; script-src 'self'; connect-src 'self'"

let faces =
  [
    ("Quill Serif", 600, "normal", "fonts/serif-600.woff2");
    ("Quill Sans", 400, "normal", "fonts/sans-400.woff2");
    ("Quill Sans", 400, "italic", "fonts/sans-400-italic.woff2");
    ("Quill Sans", 600, "normal", "fonts/sans-600.woff2");
    ("Quill Mono", 400, "normal", "fonts/mono-400.woff2");
  ]

let base64 s =
  let alphabet =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
  in
  let n = String.length s in
  let b = Buffer.create ((n + 2) / 3 * 4) in
  let byte i = if i < n then Char.code s.[i] else 0 in
  let rec loop i =
    if i < n then begin
      let v = (byte i lsl 16) lor (byte (i + 1) lsl 8) lor byte (i + 2) in
      let digit k =
        Buffer.add_char b alphabet.[(v lsr (18 - (6 * k))) land 63]
      in
      digit 0;
      digit 1;
      if i + 1 < n then digit 2 else Buffer.add_char b '=';
      if i + 2 < n then digit 3 else Buffer.add_char b '=';
      loop (i + 3)
    end
  in
  loop 0;
  Buffer.contents b

let font_faces url =
  let face (family, weight, style, file) =
    strf
      "@font-face {\n\
      \  font-family: %S;\n\
      \  font-weight: %d;\n\
      \  font-style: %s;\n\
      \  font-display: swap;\n\
      \  src: url(\"%s\") format(\"woff2\");\n\
       }\n\n"
      family weight style (url file)
  in
  String.concat "" (List.map face faces)

let asset file = List.assoc file Assets.files
let stylesheet url = font_faces url ^ asset "quill.css"
let data_uri file = "data:font/woff2;base64," ^ base64 (asset file)

let files =
  ("quill.css", stylesheet Fun.id)
  :: List.map (fun (_, _, _, f) -> (f, asset f)) faces

let nav_html rel label = function
  | None -> ""
  | Some n ->
      strf
        "<a class=\"%s\" rel=\"%s\" href=\"%s\"><span \
         class=\"eyebrow\">%s</span>%s</a>\n"
        rel rel (escape n.href) label (escape n.title)

let document ?lang ?script ~assets ~source p =
  let style =
    match assets with
    | Embedded -> strf "<style>\n%s</style>" (stylesheet data_uri)
    | Shared { dir } ->
        let dir =
          if dir = "" || String.ends_with ~suffix:"/" dir then dir
          else dir ^ "/"
        in
        strf "<link rel=\"stylesheet\" href=\"%squill.css\">" (escape dir)
  in
  let eyebrow =
    Option.fold ~none:""
      ~some:(fun n -> strf "<p class=\"eyebrow\">Chapter %s</p>\n" (escape n))
      p.number
  in
  let lede =
    Option.fold ~none:"" ~some:(strf "<p class=\"lede\">%s</p>\n") p.lede
  in
  let html =
    Option.fold ~none:"<html>"
      ~some:(strf "<html lang=\"%s\">")
      (Option.map escape lang)
  in
  let pager =
    match (p.previous, p.next) with
    | None, None -> ""
    | previous, next ->
        strf "<nav class=\"pager\" aria-label=\"Pages\">\n%s%s</nav>\n"
          (nav_html "prev" "Previous" previous)
          (nav_html "next" "Next" next)
  in
  String.concat ""
    [
      "<!doctype html>\n";
      html;
      "\n<head>\n<meta charset=\"utf-8\">\n";
      "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n";
      strf "<meta http-equiv=\"Content-Security-Policy\" content=\"%s\">\n"
        (if Option.is_some script then script_csp else csp);
      "<meta name=\"color-scheme\" content=\"light dark\">\n";
      strf "<title>%s</title>\n" (escape p.title);
      strf "<meta name=\"description\" content=\"%s\">\n" (escape p.description);
      style;
      Option.fold ~none:""
        ~some:(fun url ->
          strf "\n<script src=\"%s\" defer></script>" (escape url))
        script;
      "\n</head>\n<body>\n<main class=\"quill\">\n<header>\n";
      eyebrow;
      strf "<h1 id=\"%s\">%s</h1>\n" (escape p.anchor) (escape p.title);
      lede;
      "</header>\n";
      p.body;
      pager;
      strf "<footer><a href=\"%s\">Source</a></footer>\n" (escape source);
      "</main>\n</body>\n</html>\n";
    ]
