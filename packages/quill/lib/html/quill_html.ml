(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Cmarkit
module C = Cmarkit_renderer.Context

let highlight ?error s = Highlight.to_html ?error s
let strf = Printf.sprintf

module Float_print = Quill_float_text.Float_print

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

let join dir path =
  if dir = "" || String.starts_with ~prefix:"/" path then normalize path
  else normalize (dir ^ "/" ^ path)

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
type resolved = { url : string; width : float option }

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
  Block.meta
    ~ext:(function
      | Quill_doc.Cell (_, m) | Quill_doc.Island (_, m) -> m | _ -> Meta.none)
    b

(* [math_text m] is the text of the math span [m]: the TeX of [$`…`$], and the
   source of a span between bare dollars, which a page reads as text. *)
let math_text m =
  match Quill_doc.inline_math m with
  | Some tex -> tex
  | None ->
      let dollars = if Inline.Math_span.display m then "$$" else "$" in
      dollars ^ Inline.Math_span.tex m ^ dollars

(* [plain i] is the text of [i]: math reads as its TeX. *)
let plain i =
  let inline _ = function
    | Inline.Ext_math_span (m, meta) ->
        Mapper.ret (Inline.Text (math_text m, meta))
    | _ -> Mapper.default
  in
  let i =
    Option.value ~default:i (Mapper.map_inline (Mapper.make ~inline ()) i)
  in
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

(* Authored figures *)

let title_text lines =
  String.concat "\n" (List.map Block_line.tight_to_string lines)

(* [authored defs p] is the image of the paragraph [p], its definition and its
   title, when [p] holds one image whose link has a title and nothing else. *)
let authored defs p =
  match Inline.normalize (Block.Paragraph.inline p) with
  | Inline.Image (l, meta) -> (
      match Inline.Link.reference_definition defs l with
      | Some (Link_definition.Def (ld, _)) ->
          Option.map
            (fun lines -> (l, ld, meta, title_text lines))
            (Link_definition.title ld)
      | _ -> None)
  | _ -> None

let first_byte meta = Textloc.first_byte (Meta.textloc meta)

(* Outlines: a page's anchors and numbers *)

(* A captioned figure: a cell's, by the cell's index, or an authored one, by its
   paragraph's first byte. *)
type figure_key = Of_cell of int | Of_image of int

(* [anchors] are the headings' anchors, the cells' ids and the equations'
   labels; [sections] number anchors, as [3.2], in a numbered chapter; and
   [figures] are the captioned figures and [equations] the labels of equations,
   with their numbers, as [3.4] in a numbered chapter and [4] on a page
   alone. *)
type outline = {
  anchors : string list;
  sections : (string * string) list;
  figures : (figure_key * string option) list;
  equations : (string * string option) list;
}

(* How a page numbers its sections and figures: alone, as a numbered chapter of
   a book, or as an unnumbered page of a book, which numbers nothing, so that a
   number names one target in the whole book. *)
type numbering = Alone | Chapter of int | Unnumbered

let headings t =
  let block acc = function
    | Block.Heading (h, _) -> Some ((Block.Heading.level h, anchor h) :: acc)
    | _ -> None
  in
  List.rev (fold_doc ~block ~inline:(fun _ _ -> None) [] t)

(* [figure_keys t rest] is the captioned figures of [t], whose blocks after its
   title and lede are [rest], in file order. Cells and authored figures stand at
   the top level. *)
let figure_keys t rest =
  let defs = Doc.defs (Quill_doc.doc t) in
  let cells = ref 0 in
  let key = function
    | Quill_doc.Cell (c, _) ->
        let i = !cells in
        incr cells;
        if Option.is_some c.caption then Some (Of_cell i) else None
    | Block.Paragraph (p, meta) when Option.is_some (authored defs p) ->
        Some (Of_image (first_byte meta))
    | _ -> None
  in
  List.filter_map key rest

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

(* [labels t] is the labels of [t]'s displayed equations, in file order. *)
let labels t =
  let block acc = function
    | Block.Ext_math_block (cb, _) ->
        Some
          (Option.fold ~none:acc
             ~some:(fun l -> l :: acc)
             (Quill_doc.math_label cb))
    | _ -> None
  in
  List.rev (fold_doc ~block ~inline:(fun _ _ -> None) [] t)

(* [numbered numbering keys] is [keys] with their numbers, in order. *)
let numbered numbering keys =
  let number k key =
    match numbering with
    | Alone -> (key, Some (string_of_int (k + 1)))
    | Chapter n -> (key, Some (strf "%d.%d" n (k + 1)))
    | Unnumbered -> (key, None)
  in
  List.mapi number keys

let outline numbering t (h : head) =
  let headings = headings t and cells = Quill_doc.cells t in
  let ids = List.filter_map (fun (c : Quill_doc.cell) -> c.id) cells in
  let labels = labels t in
  let sections =
    match numbering with
    | Chapter n -> number_sections n headings
    | Alone | Unnumbered -> []
  in
  {
    anchors = List.map snd headings @ ids @ labels;
    sections;
    figures = numbered numbering (figure_keys t h.rest);
    equations = numbered numbering labels;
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

(* The index's parts and chapters, in order, as its contents list them. *)
type toc_item = Part of string | Page of entry
type book = { index : entry; chapters : entry list; toc : toc_item list }

let chapters b = List.map (fun e -> e.doc) b.chapters
let pages b = b.index :: b.chapters
let find_entry b path = List.find_opt (fun e -> e.path = path) (pages b)

let entry numbering ~path doc (h : head) =
  let chapter =
    match numbering with Chapter n -> Some n | Alone | Unnumbered -> None
  in
  {
    doc;
    path;
    title = h.title;
    title_anchor = anchor h.heading;
    chapter;
    outline = outline numbering doc h;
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

(* What an index lists, in order: the titles of its parts, and its items or what
   is wrong with them. *)
type listed = Part_title of string | Item of (item, error) result

(* [index_items index h] is what [index], whose head is [h], lists. *)
(* [chapter_path defs i] is the path the list item [i] links to, when it holds
   one link to a [.md] file and nothing else. *)
let chapter_path defs i =
  match Option.map (fun (_, d) -> target Link d) (item_link defs i) with
  | Some (Relative { path; fragment = None; _ })
    when Filename.check_suffix path ".md" ->
      Some path
  | _ -> None

let index_items index h =
  let defs = Doc.defs (Quill_doc.doc index) in
  let dir = Filename.dirname (Quill_doc.file index) in
  let item ~numbered (i, meta) =
    match chapter_path defs i with
    | Some path ->
        if String.contains path '\\' then Error (error meta err_separator)
        else if List.mem ".." (segments (normalize path)) then
          Error (error meta err_below)
        else Ok { meta; file = join dir path; numbered }
    | None -> Error (error meta err_item)
  in
  let block = function
    | Block.Heading (h, _) when Block.Heading.level h = 2 ->
        [ Part_title (plain (Block.Heading.inline h)) ]
    | Block.Heading _ | Block.Paragraph _ | Block.Link_reference_definition _ ->
        []
    | b when is_aside b -> []
    | Block.List (l, _) ->
        List.map
          (fun i -> Item (item ~numbered:(is_ordered l) i))
          (Block.List'.items l)
    | Quill_doc.Cell (_, meta) ->
        [ Item (Error (error meta "an index holds no cell")) ]
    | b -> [ Item (Error (error (block_meta b) err_index)) ]
  in
  List.concat_map block h.rest

let is_index t =
  let defs = Doc.defs (Quill_doc.doc t) in
  let is_chapter (i, _) = Option.is_some (chapter_path defs i) in
  let fits = function
    | Block.Heading _ | Block.Paragraph _ | Block.Link_reference_definition _ ->
        true
    | b when is_aside b -> true
    | Block.List (l, _) -> List.for_all is_chapter (Block.List'.items l)
    | _ -> false
  in
  let is_list = function Block.List _ -> true | _ -> false in
  match head t with
  | Error _ -> false
  | Ok h -> List.exists is_list h.rest && List.for_all fits h.rest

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
          | Ok h ->
              let numbering =
                match chapter with Some n -> Chapter n | None -> Unnumbered
              in
              Some (entry numbering ~path:it.file doc h)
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
      let listed = index_items index h in
      let items, item_errors =
        List.partition_map
          (function Ok it -> Either.Left it | Error e -> Either.Right e)
          (List.filter_map
             (function Item r -> Some r | Part_title _ -> None)
             listed)
      in
      let chapters, at_links, inside = read_chapters ~index:path ~read items in
      let page = function
        | Part_title title -> Some (Part title)
        | Item (Ok it) ->
            Option.map
              (fun e -> Page e)
              (List.find_opt (fun e -> e.path = it.file) chapters)
        | Item (Error _) -> None
      in
      let toc = List.filter_map page listed in
      let b = { index = entry Unnumbered ~path index h; chapters; toc } in
      match
        in_file_order (item_errors @ at_links) @ inside @ anchor_errors b
      with
      | [] -> Ok b
      | errors -> Error errors)

(* Assets and hashes *)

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

let asset file = List.assoc file Assets.files

(* [newlines s] is [s] with each CR LF and each lone CR as LF, as HTML reads a
   page before a browser hashes its scripts: a checkout that ends lines with CR
   LF would otherwise give a script a hash the browser never computes. *)
let newlines s =
  let b = Buffer.create (String.length s) in
  let n = String.length s in
  for i = 0 to n - 1 do
    match s.[i] with
    | '\r' when i + 1 < n && s.[i + 1] = '\n' -> ()
    | '\r' -> Buffer.add_char b '\n'
    | c -> Buffer.add_char b c
  done;
  Buffer.contents b

let script = newlines (asset "page.js")
let sha256 = Sha256.string
let script_source s = strf "'sha256-%s'" (base64 (sha256 s))

let hex s =
  String.concat ""
    (List.init (String.length s) (fun i -> strf "%02x" (Char.code s.[i])))

(* Islands *)

type island = { digest : string; document : string; scripts : string list }

(* The frame of an island holds the page's tokens, in both schemes, with system
   faces, since a frame loads no font, then the cell's data and the helper,
   before the island's own HTML. *)
let island_style = asset "tokens.css" ^ "\n" ^ asset "island.css"
let island_helper = newlines (asset "island.js")

(* [has_ci s sub] is whether [s] holds [sub], in lowercase, ignoring ASCII
   case. *)
let has_ci s sub =
  let n = String.length s and k = String.length sub in
  let rec at j =
    j + k <= n && (String.lowercase_ascii (String.sub s j k) = sub || at (j + 1))
  in
  at 0

(* [json_text b s] adds the JSON text [s] to [b] as the text of a script
   element: each [<] escaped, since [</script] would end the element and [<!--]
   change how HTML reads its end, and U+2028 and U+2029, which JavaScript read
   as line breaks before 2019. JSON holds these characters only in strings,
   where the escapes read the same. *)
let json_text b s =
  let n = String.length s in
  let rec loop i =
    if i < n then
      if s.[i] = '<' then begin
        Buffer.add_string b "\\u003c";
        loop (i + 1)
      end
      else if
        i + 2 < n
        && s.[i] = '\xe2'
        && s.[i + 1] = '\x80'
        && (s.[i + 2] = '\xa8' || s.[i + 2] = '\xa9')
      then begin
        Buffer.add_string b
          (if s.[i + 2] = '\xa8' then "\\u2028" else "\\u2029");
        loop (i + 3)
      end
      else begin
        Buffer.add_char b s.[i];
        loop (i + 1)
      end
  in
  loop 0

(* [library_error text] says why the file [text] cannot be a script's text in a
   frame, if it cannot. *)
let library_error text =
  if not (String.is_valid_utf_8 text) then Some "is not valid UTF-8"
  else if String.contains text '\x00' then Some "holds a NUL byte"
  else if has_ci text "</script" then
    Some "holds </script, which would end its element"
  else if has_ci text "<!--" then Some "holds <!--, which HTML reads apart"
  else None

(* [sources scripts] is the policy's sources for [scripts], in order, each
   once. *)
let sources scripts =
  let rec dedup seen = function
    | [] -> []
    | s :: rest ->
        let src = script_source s in
        if List.mem src seen then dedup seen rest
        else src :: dedup (src :: seen) rest
  in
  String.concat " " (dedup [] scripts)

(* [frame_policy scripts] is the policy of a frame whose scripts are [scripts].
   A frame's document holds it, so that a [srcdoc] frame, which the page's
   policy also governs, reaches no more than a frame served alone: the page's
   policy allows its own directory's styles, images and fonts. *)
let frame_policy scripts =
  strf
    "default-src 'none'; script-src %s; style-src 'unsafe-inline'; img-src \
     data:; font-src data:; base-uri 'none'; form-action 'none'"
    (sources scripts)

let err_data_digest path =
  strf "%s: its bytes do not digest to its name; quill run writes it anew" path

(* [assemble ~read doc i] is the island [i] of [doc] as its frame shows it.
   [read] reads a file of the notebook's directory by its path. *)
let assemble ~read doc (i : Quill_doc.island) =
  let at message = Error ({ loc = i.loc; message } : error) in
  let cell = List.nth (Quill_doc.cells doc) i.cell in
  let datum d =
    let path = Quill_doc.data_path doc d in
    match read path with
    | Error message -> at message
    | Ok bytes when not (Digest.BLAKE128.equal (Digest.BLAKE128.string bytes) d)
      ->
        at (err_data_digest path)
    | Ok bytes -> Ok bytes
  in
  let part (p : Quill_doc.part) =
    match p with
    | Markup m -> Ok (m, None)
    | Script text -> Ok (text, Some text)
    | Src src -> (
        match read (normalize src) with
        | Error message -> at message
        | Ok bytes -> (
            let text = newlines bytes in
            match library_error text with
            | Some why -> at (strf "the script %s %s" src why)
            | None -> Ok (text, Some text)))
  in
  let all f l =
    List.fold_right
      (fun x acc ->
        match (f x, acc) with
        | Ok v, Ok vs -> Ok (v :: vs)
        | (Error _ as e), Ok _ -> e
        | _, (Error _ as e) -> e)
      l (Ok [])
  in
  let data =
    List.filter_map
      (function Quill_doc.Data d -> Some d | Text _ | Figure _ -> None)
      cell.region.outputs
  in
  match (all datum data, all part i.parts) with
  | (Error _ as e), _ | _, (Error _ as e) -> e
  | Ok data, Ok parts ->
      let json = Buffer.create 256 in
      Buffer.add_char json '[';
      List.iteri
        (fun k d ->
          if k > 0 then Buffer.add_char json ',';
          json_text json d)
        data;
      Buffer.add_char json ']';
      let scripts = island_helper :: List.filter_map snd parts in
      let document =
        String.concat ""
          ([
             "<!doctype html>\n<html>\n<head>\n<meta charset=\"utf-8\">\n";
             "<meta http-equiv=\"Content-Security-Policy\" content=\"";
             frame_policy scripts;
             "\">\n<meta name=\"color-scheme\" content=\"light dark\">\n";
             "<style>\n";
             island_style;
             "</style>\n<script type=\"application/json\" id=\"quill-data\">";
             Buffer.contents json;
             "</script>\n<script>";
             island_helper;
             "</script>\n</head>\n<body>\n";
           ]
          @ List.map fst parts @ [ "</body>\n</html>\n" ])
      in
      Ok { digest = hex (sha256 document); document; scripts }

let no_reader = "this page reads no file for its islands: its caller gives none"

let islands ~read doc =
  let results = List.map (assemble ~read doc) (Quill_doc.islands doc) in
  match
    List.filter_map (function Error e -> Some e | Ok _ -> None) results
  with
  | [] -> Ok (List.filter_map Result.to_option results)
  | es -> Error es

(* A frame served alone also takes a sandbox and refuses framing by another
   origin, which a policy in the document cannot say. *)
let island_policy i =
  strf "sandbox allow-scripts; %s; frame-ancestors 'self'"
    (frame_policy i.scripts)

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

type heading = { level : int; anchor : string; html : string }

type page = {
  title : string;
  title_html : string;
  anchor : string;
  number : string option;
  lede : string option;
  description : string;
  body : string;
  math : bool;
  controls : bool;
  cells : string list;
  islands : island list;
  prose : string list;
  contents : heading list;
  toc : string option;
  previous : nav option;
  next : nav option;
}

(* A chapter on the book's one page: [id] is its article's, [articles] the
   article of each chapter by its path, with the index's title for the index,
   and [index_file] the index's path. *)
type article = {
  id : string;
  articles : (string * string) list;
  index_file : string;
}

(* The rendering of a page. [path] is its file, normalized, and [self] its
   entry, in [book] when there is one. [cell] is the index of the next cell,
   [notes] the numbers of the footnotes cited so far, and [pending] those not
   yet shown, latest first. *)
type state = {
  link : dest -> (resolved, string) result;
  read : (string -> (string, string) result) option;
  doc : Quill_doc.t;
  path : string;
  book : book option;
  self : entry;
  article : article option;
  outline : outline;
  marks : (int * mark) list;
  inputs : (int * input list) list;
  times : (int * float) list;
  spans : (int * (int * int)) list; (* The bytes each cell's error names. *)
  actions : bool;
  mutable islands : (int * island) list;
      (* The page's islands, by their cells' indices, in order. *)
  mutable cell : int;
  mutable cells : string list; (* The cells' elements so far, latest first. *)
  mutable prose : string list;
      (* The prose blocks' elements so far, likewise. *)
  mutable notes : (string * int) list;
  mutable pending : (int * Block.Footnote.t) list;
  mutable contents : heading list;
  mutable math : bool; (* Whether the page shows math so far. *)
  mutable controls : bool;
      (* Whether the page shows code or a figure group so far. *)
  mutable errors : error list;
}

let report st meta message = st.errors <- error meta message :: st.errors

let report_at st (loc : Quill_doc.loc) message =
  st.errors <- { loc; message } :: st.errors

(* [id st a] is the id that the anchor [a] of the page has in the document: on
   the book's one page, inside the chapter's article. *)
let id st a = match st.article with None -> a | Some art -> art.id ^ "/" ^ a
let note_id st n = id st (strf "fn.%d" n)
let unresolved = { url = ""; width = None }

(* [resolve st dest ~report] is what [st.link] gives for [dest], its URL with
   the fragment, or no URL after [report] is given the error of [st.link]. On
   the book's one page, [dest] is given to [st.link] relative to the index's
   directory. *)
let resolve st (dest : dest) ~report =
  let dest =
    match st.article with
    | None -> dest
    | Some art ->
        let file = join (Filename.dirname st.path) dest.path in
        { dest with path = relative ~from:art.index_file file }
  in
  match st.link dest with
  | Ok r ->
      {
        r with
        url = r.url ^ Option.fold ~none:"" ~some:fragment_href dest.fragment;
      }
  | Error msg ->
      report msg;
      unresolved

let href st dest ~report = (resolve st dest ~report).url

(* [within st dest] is the URL of [dest] when it is a page of the book or one of
   its anchors, on the book's one page: a chapter's article or one of its
   anchors, and the top for the index. The one page shows only the index's title
   and lede, so an anchor of the index is on the index's page. *)
let within st (dest : dest) =
  match st.article with
  | Some art when dest.kind = Link -> (
      let file = join (Filename.dirname st.path) dest.path in
      match List.assoc_opt file art.articles with
      | None -> None
      | Some _ when file = art.index_file && Option.is_some dest.fragment ->
          None
      | Some a when file = art.index_file -> Some (fragment_href a)
      | Some a ->
          Some
            (fragment_href
               (match dest.fragment with None -> a | Some f -> a ^ "/" ^ f)))
  | _ -> None

let err_image_host =
  "an image is a file beside the notebook: a page loads nothing from another \
   host"

(* [located st kind d meta] is what the destination [d], written at [meta],
   reads as on the page. *)
let located st kind d meta =
  match target kind d with
  | Kept d ->
      if kind = Image && Option.is_some (Quill_doc.scheme d) then
        report st meta err_image_host;
      { url = d; width = None }
  | Here f ->
      if not (List.mem f st.outline.anchors) then
        report st meta (strf "this page has no anchor %s" f);
      { url = fragment_href (id st f); width = None }
  | Relative dest -> (
      match within st dest with
      | Some url -> { url; width = None }
      | None -> resolve st dest ~report:(report st meta))

let url st kind d meta = (located st kind d meta).url

(* [img_html ?shown r ~alt ~title] is the image at [r], of the class [shown]
   when [shown], the figure of a group shown first. A known natural width is a
   property the stylesheet reads. *)
(* Natural widths *)

let png_signature = "\x89PNG\r\n\x1a\n"

(* The widest image a page shows at its natural width, in CSS pixels: past it a
   width is a mistake, which a page shows as if it had none. *)
let max_width = 16_384.
let sane w = if w > 0. && w <= max_width then Some w else None

(* CSS pixels and metres to the inch. *)
let css_per_inch = 96.
let metres_per_inch = 0.0254

(* [png_int bytes i] is the PNG integer at [i] in [bytes], or [None] past its
   range, [0] to [2^31 - 1]. *)
let png_int bytes i =
  let n = String.get_int32_be bytes i in
  if n < 0l then None else Some (Int32.to_int n)

(* [png_density bytes] is the pixels per metre along X that the pHYs chunk of
   the PNG [bytes] states, if any. A chunk is its data's length, its type, its
   data and a CRC, and pHYs comes before the first IDAT. Its data is the pixels
   per unit along X, along Y, and the unit: 1 the metre, 0 unknown, where it
   states the pixels' aspect alone. A malformed pHYs is ignored, as an ancillary
   chunk may be. *)
let png_density bytes =
  let n = String.length bytes in
  let rec chunk i =
    if i + 8 > n then None
    else
      match (png_int bytes i, String.sub bytes (i + 4) 4) with
      | None, _ | _, ("IDAT" | "IEND") -> None
      | Some 9, "pHYs" when i + 17 <= n -> (
          match (png_int bytes (i + 8), png_int bytes (i + 12)) with
          | Some x, Some _ when x > 0 && bytes.[i + 16] = '\001' ->
              Some (Float.of_int x)
          | _ -> None)
      | _, "pHYs" -> None
      | Some len, _ -> if len > n - i - 12 then None else chunk (i + 12 + len)
  in
  chunk 8

(* A PNG's width in pixels is the first field of its IHDR chunk, after the
   signature, the chunk's length and its type. A stated density sets each
   pixel's width; without one a pixel is a CSS pixel. *)
let png_width bytes =
  if
    String.length bytes < 24
    || (not (String.starts_with ~prefix:png_signature bytes))
    || String.sub bytes 12 4 <> "IHDR"
  then None
  else
    let w = Int32.to_float (String.get_int32_be bytes 16) in
    match png_density bytes with
    | None -> sane w
    | Some ppm -> sane (w /. ppm /. metres_per_inch *. css_per_inch)

let is_space c = c = ' ' || c = '\t' || c = '\n' || c = '\r'

(* [attribute tag name] is the value of the attribute [name], in double or
   single quotes, in the start tag [tag], or [None]. *)
let attribute tag name =
  let n = String.length tag and k = String.length name in
  let rec skip i = if i < n && is_space tag.[i] then skip (i + 1) else i in
  let rec find i =
    if i + k > n then None
    else if
      is_space tag.[i - 1]
      && String.sub tag i k = name
      &&
      let j = skip (i + k) in
      j < n && tag.[j] = '='
    then
      let j = skip (skip (i + k) + 1) in
      if j >= n || (tag.[j] <> '"' && tag.[j] <> '\'') then None
      else
        match String.index_from_opt tag (j + 1) tag.[j] with
        | None -> None
        | Some e -> Some (String.sub tag (j + 1) (e - j - 1))
    else find (i + 1)
  in
  find 1

(* CSS pixels per unit of an absolute length: 96 to the inch. *)
let units =
  [
    ("px", 1.);
    ("pt", css_per_inch /. 72.);
    ("pc", css_per_inch /. 6.);
    ("in", css_per_inch);
    ("cm", css_per_inch /. 2.54);
    ("mm", css_per_inch /. 25.4);
  ]

(* An SVG's width is its root's [width], in user units or an absolute
   length's. *)
let svg_width bytes =
  let ( let* ) = Option.bind in
  let* start =
    let rec find i =
      match String.index_from_opt bytes i '<' with
      | None -> None
      | Some i
        when i + 4 <= String.length bytes && String.sub bytes i 4 = "<svg" ->
          Some i
      | Some i -> find (i + 1)
    in
    find 0
  in
  let* stop = String.index_from_opt bytes start '>' in
  let* w = attribute (String.sub bytes start (stop - start)) "width" in
  let w = String.trim w in
  let number, scale =
    match List.find_opt (fun (u, _) -> String.ends_with ~suffix:u w) units with
    | Some (u, scale) ->
        (String.sub w 0 (String.length w - String.length u), scale)
    | None -> (w, 1.)
  in
  match float_of_string_opt (String.trim number) with
  | Some w -> sane (w *. scale)
  | None -> None

let natural_width path bytes =
  match String.lowercase_ascii (Filename.extension path) with
  | ".svg" -> svg_width bytes
  | ".png" -> png_width bytes
  | _ -> None

let img_html ?(shown = false) (r : resolved) ~alt ~title =
  let width =
    Option.fold ~none:""
      ~some:(fun w -> strf " style=\"--natural: %spx\"" (Float_print.g w))
      r.width
  in
  strf "<img%s src=\"%s\" alt=\"%s\"%s%s>"
    (if shown then " class=\"shown\"" else "")
    (escape r.url) (escape alt) title width

let err_ref = "a § link names a numbered chapter, section, figure or equation"

let err_ref_page =
  "outside a book, a § link names a captioned figure's cell or a labelled \
   equation"

let figure_number (e : entry) id =
  let rec index i = function
    | [] -> None
    | (c : Quill_doc.cell) :: cs ->
        if c.id = Some id then Some i else index (i + 1) cs
  in
  Option.bind
    (index 0 (Quill_doc.cells e.doc))
    (fun i -> Option.join (List.assoc_opt (Of_cell i) e.outline.figures))

(* [reference st d] is the text of a [§] link to [d]: its target's number. *)
let reference st d =
  let err = if Option.is_some st.book then err_ref else err_ref_page in
  let chapter (e : entry) =
    match e.chapter with
    | Some n -> Ok (strf "Chapter %d" n)
    | None -> Error err
  in
  let page path =
    match st.book with
    | Some b -> find_entry b path
    | None -> if path = st.path then Some st.self else None
  in
  let target =
    match target Link d with
    | Here f -> Some (st.self, Some f)
    | Relative r ->
        Option.map
          (fun e -> (e, r.fragment))
          (page (join (Filename.dirname st.path) r.path))
    | Kept _ -> None
  in
  match target with
  | None -> Error err
  | Some (e, None) -> chapter e
  | Some (e, Some f) when f = e.title_anchor -> chapter e
  | Some (e, Some f) -> (
      let equation = Option.join (List.assoc_opt f e.outline.equations) in
      match
        (List.assoc_opt f e.outline.sections, figure_number e f, equation)
      with
      | Some n, _, _ -> Ok ("§" ^ n)
      | None, Some n, _ -> Ok ("Figure " ^ n)
      | None, None, Some n -> Ok ("Equation " ^ n)
      | None, None, None -> Error err)

let is_reference l = plain (Inline.Link.text l) = "§"

(* Inlines *)

let dest_of ld meta =
  match Link_definition.dest ld with
  | None -> ("", meta)
  | Some (d, m) -> (d, if Textloc.is_none (Meta.textloc m) then meta else m)

let title_attr ld =
  match Link_definition.title ld with
  | None -> ""
  | Some lines ->
      let title =
        String.concat "\n" (List.map Block_line.tight_to_string lines)
      in
      strf " title=\"%s\"" (escape title)

let link st c l ld meta =
  let d, dmeta = dest_of ld meta in
  C.string c (strf "<a href=\"%s\"" (escape (url st Link d dmeta)));
  C.string c (title_attr ld);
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
  C.string c (img_html (located st Image d dmeta) ~alt ~title:(title_attr ld))

(* Frames *)

(* quill.css keeps a framed image at least [floor_share] of its natural width.
   The narrowest column a page supports is a 320 px screen less its 15 px
   gutters. *)
let floor_share = 0.75
let narrowest_column = 290.

(* Math *)

(* [math_loc lines ~offset ~at e] is where the error [e] of a formula is, when
   its TeX starts at byte [offset] of its [lines] joined by one byte each: the
   line and columns [e] names, or else [at]. *)
let math_loc lines ~offset ~at (e : Quill_math.error) =
  let first = e.first + offset and last = e.last + offset in
  let rec find start = function
    | [] -> None
    | [ line ] -> Some (start, line)
    | ((text, _) as line) :: rest ->
        let next = start + String.length text + 1 in
        if first < next then Some (start, line) else find next rest
  in
  match find 0 lines with
  | Some (start, (text, meta)) when not (Meta.is_none meta) ->
      let l = Quill_doc.loc_of_meta meta in
      let col = first - start in
      let col_last = max col (min (last - start) (String.length text)) in
      {
        l with
        first = l.first + col;
        last_line = l.first_line;
        last = l.first + col_last;
      }
  | _ -> Quill_doc.loc_of_meta at

let convert ~display tex lines ~offset ~at =
  match Quill_math.to_mathml ~display tex with
  | Ok f -> Ok f
  | Error e ->
      let loc = math_loc lines ~offset ~at e in
      Error ({ loc; message = e.message } : error)

(* [inline_formula m meta] is the MathML of the math span [m], or its error;
   [None] for a spelling {!Quill_doc.of_string} rejects. *)
let inline_formula m meta =
  let lines = List.map snd (Inline.Math_span.tex_layout m) in
  let raw = Inline.Math_span.tex m in
  let convert tex =
    let offset = (String.length raw - String.length tex) / 2 in
    convert ~display:false tex lines ~offset ~at:meta
  in
  Option.map convert (Quill_doc.inline_math m)

let display_formula cb meta =
  let lines = Block.Code_block.code cb in
  let tex = String.concat "\n" (List.map fst lines) in
  convert ~display:true tex lines ~offset:0 ~at:meta

(* [formula_errors t] is the errors of [t]'s formulas, in file order, for a page
   that does not render. *)
let formula_errors t =
  let add acc = function Ok _ -> acc | Error e -> e :: acc in
  let block acc = function
    | Block.Ext_math_block (cb, meta) ->
        Some (add acc (display_formula cb meta))
    | _ -> None
  in
  let inline acc = function
    | Inline.Ext_math_span (m, meta) ->
        Some (Option.fold ~none:acc ~some:(add acc) (inline_formula m meta))
    | _ -> None
  in
  List.rev (fold_doc ~block ~inline [] t)

(* A heading's text renders twice, in the page and in its outline, and reports
   once. *)
let report_once st e =
  if not (List.mem e st.errors) then st.errors <- e :: st.errors

(* quill.css sets math at [math_scale] of the text's size, and pads a displayed
   formula's box by [frame_padding] rem in all. A rem is about [rem_px] pixels,
   and an equation's number takes about [number_rem] and [digit_rem] per
   character. *)
let math_scale = 1.09
let frame_padding = 0.5
let rem_px = 16.
let number_rem = 1.
let digit_rem = 0.6

(* The share of the narrowest column above which an equation's estimated width
   makes it a tab stop. The estimate is within about 15% of the width, and a
   needless tab stop costs less than a missing one. *)
let tab_share = 0.85

(* [may_scroll f] is whether the formula [f] may be wider than the narrowest
   column, by its estimated width. *)
let may_scroll (f : Quill_math.formula) =
  math_scale *. f.width *. rem_px >= tab_share *. narrowest_column

(* [with_attrs attrs mathml] is the [<math>] element [mathml] with the
   attributes [attrs] added. *)
let with_attrs attrs mathml =
  "<math" ^ attrs ^ String.sub mathml 5 (String.length mathml - 5)

(* [inline_parts st f] is the elements that show the inline formula [f]. A
   formula cut into pieces shows them hidden from assistive technology, after
   its whole, which only assistive technology reads. A piece that may scroll
   scrolls in a span that is a tab stop, named by the whole formula. *)
let inline_parts st (f : Quill_math.formula) =
  let scroll attrs m =
    strf "<span class=\"scroll\" tabindex=\"0\"%s>%s</span>" attrs m
  in
  match f.pieces with
  | [] -> [ (if may_scroll f then scroll "" f.mathml else f.mathml) ]
  | pieces ->
      let whole_id =
        id st ("math-" ^ String.sub (Digest.to_hex (Digest.string f.mathml)) 0 8)
      in
      let piece (p : Quill_math.formula) =
        let m = with_attrs " aria-hidden=\"true\"" p.mathml in
        if may_scroll p then
          scroll
            (strf " role=\"group\" aria-labelledby=\"%s\"" (escape whole_id))
            m
        else m
      in
      with_attrs (strf " class=\"whole\" id=\"%s\"" (escape whole_id)) f.mathml
      :: List.map piece pieces

(* [inline_math st c m meta ~after] renders the math span [m], then the text
   [after] that touches it. A browser may break a line between a math element
   and the text after it, even before a word joiner, so the formula's last
   element and [after] are glued in a span. *)
let inline_math st c m meta ~after =
  match inline_formula m meta with
  | None -> C.string c (escape (math_text m ^ after))
  | Some (Error e) ->
      report_once st e;
      C.string c (escape after)
  | Some (Ok f) -> (
      st.math <- true;
      match List.rev (inline_parts st f) with
      | [] -> ()
      | last :: rest ->
          List.iter (C.string c) (List.rev rest);
          if after = "" then C.string c last
          else (
            C.string c "<span class=\"glue\">";
            C.string c last;
            C.string c (escape after);
            C.string c "</span>"))

(* [glued st c is] renders the inlines [is], each math span with the text that
   touches it after, up to a space. *)
let rec glued st c = function
  | [] -> ()
  | Inline.Ext_math_span (m, meta) :: Inline.Text (s, tmeta) :: rest ->
      let k =
        Option.value ~default:(String.length s) (String.index_opt s ' ')
      in
      inline_math st c m meta ~after:(String.sub s 0 k);
      if k < String.length s then
        C.inline c (Inline.Text (String.sub s k (String.length s - k), tmeta));
      glued st c rest
  | Inline.Ext_math_span (m, meta) :: rest ->
      inline_math st c m meta ~after:"";
      glued st c rest
  | i :: rest ->
      C.inline c i;
      glued st c rest

(* A displayed equation with a label has the label's anchor, and its number
   after it, where its page numbers it. Its formula is in a box that scrolls
   sideways, a tab stop where its estimated width, with its number's, may not
   fit the narrowest column. *)
let display_math st c cb meta =
  match display_formula cb meta with
  | Error e -> report_once st e
  | Ok f ->
      st.math <- true;
      let label = Quill_doc.math_label cb in
      let id_attr =
        Option.fold ~none:""
          ~some:(fun l -> strf " id=\"%s\"" (escape (id st l)))
          label
      in
      let number =
        match
          Option.bind label (fun l -> List.assoc_opt l st.outline.equations)
        with
        | Some (Some n) -> Some (strf "(%s)" n)
        | _ -> None
      in
      let width =
        (math_scale *. f.width) +. frame_padding
        +. Option.fold ~none:0.
             ~some:(fun n ->
               number_rem +. (digit_rem *. float (String.length n)))
             number
      in
      let tab =
        if width *. rem_px >= tab_share *. narrowest_column then
          " tabindex=\"0\""
        else ""
      in
      let number =
        Option.fold ~none:""
          ~some:(fun n -> strf "<span class=\"eq-number\">%s</span>" (escape n))
          number
      in
      C.string c
        (strf
           "<div class=\"equation\"%s><div class=\"eq-row\"><div \
            class=\"formula\"%s>%s</div>%s</div></div>\n"
           id_attr tab f.mathml number)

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
       "<sup class=\"note-ref\"><a href=\"%s\" \
        role=\"doc-noteref\">%d</a></sup>"
       (escape (fragment_href (note_id st n)))
       n)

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
  | Inline.Ext_math_span (m, meta) ->
      inline_math st c m meta ~after:"";
      true
  | Inline.Inlines (is, _)
    when List.exists (function Inline.Ext_math_span _ -> true | _ -> false) is
    ->
      glued st c is;
      true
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
    | Inline.Ext_math_span (m, meta) -> text (math_text m) meta
    | _ -> Mapper.default
  in
  Mapper.map_inline (Mapper.make ~inline ()) i

(* On the book's one page, a chapter's headings are one level lower than on its
   own page, under its title's [<h2>]. *)
let tag_level st level =
  if Option.is_some st.article then min 6 (level + 1) else level

let heading st c h =
  let level = Block.Heading.level h and a = anchor h in
  let tag = tag_level st level in
  let number =
    Option.fold ~none:"" ~some:number_span
      (List.assoc_opt a st.outline.sections)
  in
  C.string c (strf "<h%d id=\"%s\">%s" tag (escape (id st a)) number);
  C.inline c (Block.Heading.inline h);
  C.string c (strf "</h%d>\n" tag);
  if level = 2 || level = 3 then begin
    let b = C.buffer c in
    let start = Buffer.length b in
    C.string c number;
    Option.iter (C.inline c)
      (unlinked st (C.get_defs c) (Block.Heading.inline h));
    let html = Buffer.sub b start (Buffer.length b - start) in
    Buffer.truncate b start;
    st.contents <- { level; anchor = a; html } :: st.contents
  end

let code_block st c cb =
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
  st.controls <- true;
  C.string c "<pre class=\"code\" tabindex=\"0\"><code";
  Option.iter
    (fun l -> C.string c (strf " class=\"language-%s\"" (escape l)))
    lang;
  C.string c ">";
  C.string c (if lang = Some "ocaml" then highlight code else escape code);
  C.string c "</code></pre>\n"

(* [figure_img st cell f] is where the image of the figure [f] of [cell] is, and
   its alternative text. *)
let figure_img st (cell : Quill_doc.cell) f =
  let dest =
    { kind = Image; path = Quill_doc.figure_path st.doc f; fragment = None }
  in
  (resolve st dest ~report:(report_at st cell.loc), f.Quill_doc.alt)

(* [frame_html imgs] is the images [imgs], each where it is with its alternative
   text, in a frame whose [--floor] is the widest of their floors, which the
   stylesheet compares with its column to show that it is cut. A frame that can
   scroll sideways, where its floor is wider than the narrowest column, is a tab
   stop, so that keys scroll it. *)
let frame_html ?(group = false) imgs =
  let floor =
    List.fold_left
      (fun acc ((r : resolved), _) ->
        match (r.width, acc) with
        | None, acc -> acc
        | Some w, None -> Some (floor_share *. w)
        | Some w, Some f -> Some (Float.max f (floor_share *. w)))
      None imgs
  in
  let attrs =
    match floor with
    | None -> ""
    | Some f ->
        (if f > narrowest_column then " tabindex=\"0\"" else "")
        ^ strf " style=\"--floor: %spx\"" (Float_print.g f)
  in
  let img i (r, alt) = img_html ~shown:(group && i = 0) r ~alt ~title:"" in
  strf "<div class=\"frame\"%s>%s</div>" attrs
    (String.concat "" (List.mapi img imgs))

(* [switchable imgs] is whether the images [imgs] of a [.states] cell are a
   group the reader switches: two or more, each titled by its alt text, no title
   twice. A run stores only such groups; a live page also shows outputs a run
   did not store, such as those stored before the cell took [.states], which
   show as one figure. *)
let switchable imgs =
  let titles = List.map snd imgs in
  List.length titles >= 2
  && (not (List.mem "" titles))
  && List.length (List.sort_uniq String.compare titles) = List.length titles

(* [switch_html imgs] is the radio group that shows one of [imgs] at a time,
   each radio named by its image's title, the first checked and the group's one
   tab stop. *)
let switch_html imgs =
  let radio i (_, title) =
    strf
      "<button type=\"button\" role=\"radio\" aria-checked=\"%b\" \
       tabindex=\"%d\">%s</button>"
      (i = 0)
      (if i = 0 then 0 else -1)
      (escape title)
  in
  strf
    "<div class=\"switch\" role=\"radiogroup\" aria-label=\"Figure \
     shown\">%s</div>"
    (String.concat "" (List.mapi radio imgs))

(* [figure_html ?states st key ~id ~caption imgs] is a figure: the images [imgs]
   in a frame, then the figure's number and its caption. With [states], images
   that make a group come after the row of buttons that switches them. *)
let figure_html ?(states = false) ?island st key ~id:anchor ~caption imgs =
  let group = states && switchable imgs in
  if group then st.controls <- true;
  let classes =
    (if group then [ "states" ] else [])
    @ if Option.is_some island then [ "with-island" ] else []
  in
  let id_attr =
    Option.fold ~none:""
      ~some:(fun a -> strf " id=\"%s\"" (escape (id st a)))
      anchor
    ^
    if classes = [] then ""
    else strf " class=\"%s\"" (String.concat " " classes)
  in
  let frame =
    match island with
    | None -> ""
    | Some (i : island) ->
        st.controls <- true;
        strf
          "<iframe class=\"island\" sandbox=\"allow-scripts\" title=\"%s\" \
           srcdoc=\"%s\"></iframe>"
          (escape (Option.value ~default:"" caption))
          (escape i.document)
  in
  let caption =
    match caption with
    | None -> ""
    | Some caption ->
        let number =
          Option.fold ~none:""
            ~some:(fun n -> number_span ("Figure " ^ n))
            (Option.join (List.assoc_opt key st.outline.figures))
        in
        strf "<figcaption>%s%s</figcaption>" number (escape caption)
  in
  strf "<figure%s>%s%s%s%s</figure>\n" id_attr
    (if group then switch_html imgs else "")
    (frame_html ~group imgs) frame caption

(* [pre ?id cls text] is [text] in a box, a tab stop, since a long line scrolls
   it sideways. *)
let pre ?(id = "") cls text =
  let id = if id = "" then "" else strf " id=\"%s\"" id in
  strf "<pre class=\"%s\" tabindex=\"0\"%s><samp>%s</samp></pre>\n" cls id
    (escape text)

let error_id n = strf "error-%d" n

(* A text of up to [result_lines] lines reads as a result; a longer one is in a
   box that quill.css makes [box_lines] high. One taller than the box is
   followed by its first [box_lines] lines, which print in its place, and by its
   count of lines, with those the box does not show. *)
let result_lines = 3
let box_lines = 15

let text_html t =
  let lines =
    List.length (String.split_on_char '\n' t)
    - if String.ends_with ~suffix:"\n" t then 1 else 0
  in
  if lines <= result_lines then pre "result" t
  else if lines <= box_lines then pre "output" t
  else
    let first =
      String.split_on_char '\n' t
      |> List.filteri (fun i _ -> i < box_lines)
      |> List.map (fun l -> l ^ "\n")
      |> String.concat ""
    in
    pre "output" t
    ^ strf
        "<pre class=\"output excerpt\" \
         aria-hidden=\"true\"><samp>%s</samp></pre>\n"
        (escape first)
    ^ strf "<p class=\"lines\" data-more=\"%d\">%d lines</p>\n"
        (lines - box_lines) lines

(* A cell with an id or a caption shows its figures together, as one figure at
   the place of the first. *)
let outputs st n (cell : Quill_doc.cell) =
  let img f = figure_img st cell f in
  (* A stored location names a cell's own line; the page names the file's. *)
  let place (t : Quill_doc.text) = Quill_doc.place st.doc (t :> string) in
  let labelled = Option.is_some cell.id || Option.is_some cell.caption in
  let figures =
    if not labelled then []
    else
      List.filter_map
        (function
          | Quill_doc.Figure f -> Some (img f) | Text _ | Data _ -> None)
        cell.region.outputs
  in
  (* A live page runs an island where its source shows. *)
  let island = if st.actions then None else List.assoc_opt n st.islands in
  let rec html shown = function
    | [] -> []
    | Quill_doc.Text t :: rest -> text_html (place t) :: html shown rest
    | Data _ :: rest -> html shown rest
    | Figure f :: rest when not labelled ->
        (frame_html [ img f ] ^ "\n") :: html shown rest
    | Figure _ :: rest when shown -> html shown rest
    | Figure _ :: rest ->
        figure_html ~states:cell.states ?island st (Of_cell n) ~id:cell.id
          ~caption:cell.caption figures
        :: html true rest
  in
  let id = if st.actions then error_id n else "" in
  let error =
    Option.fold ~none:""
      ~some:(fun e -> pre ~id "error" (place e))
      cell.region.error
  in
  String.concat "" (html false cell.region.outputs) ^ error

(* A mark's kind, its [data-mark]. *)
let kind = function
  | Running -> "running"
  | Queued -> "queued"
  | Stale _ -> "stale"
  | Blocked _ -> "blocked"
  | Off_file _ -> "off-file"
  | Stopped -> "stopped"

(* Icons of a cell's actions, drawn in the text's colour. *)
let run_icon =
  "<svg viewBox=\"0 0 16 16\" aria-hidden=\"true\"><path d=\"M4.5 \
   2.5v11l9-5.5z\" fill=\"currentColor\"/></svg>"

let delete_icon =
  "<svg viewBox=\"0 0 16 16\" aria-hidden=\"true\"><path d=\"M2.5 4h11M6 \
   4V2.5h4V4M4 4l.75 9.5h6.5L12 4M6.75 6.5v4.5M9.25 6.5v4.5\"/></svg>"

(* [add_html ?text ~label] is the line that adds a cell, with its button, and
   the button that adds text, named [text], when given. *)
let add_html ?text ~label () =
  let text =
    Option.fold ~none:""
      ~some:
        (strf
           "<button type=\"button\" class=\"text\" aria-label=\"%s\">+ \
            Text</button>")
      text
  in
  strf
    "<div class=\"insert\"><button type=\"button\" class=\"add\" \
     aria-label=\"%s\">+ Code</button>%s</div>\n"
    label text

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
  if s < 10. then Float_print.f 1 s ^ " s"
  else if s < 60. then Float_print.f 0 s ^ " s"
  else strf "%d min %d s" (truncate s / 60) (truncate s mod 60)

(* [reason ~took m] is the reason of the mark [m] of a cell whose run took
   [took] seconds, if it ended. *)
let reason ~took = function
  | Running -> "Running"
  | Queued -> "Queued"
  | Stale "" -> "Stale"
  | Stale why -> "Stale · " ^ why
  | Blocked "" -> "Blocked"
  | Blocked why -> "Blocked by " ^ why
  | Off_file "" -> "Off the file"
  | Off_file why -> "Off the file · " ^ why
  | Stopped -> (
      match took with
      | Some s -> "Stopped after " ^ duration s
      | None -> "Stopped")

(* Ranges: the cells next to each other whose marks are of one kind. *)

let kind_at st n = Option.map kind (List.assoc_opt n st.marks)

let reason_at st n =
  Option.map
    (reason ~took:(List.assoc_opt n st.times))
    (List.assoc_opt n st.marks)

(* [range_end st n] is the last cell of the range that holds the marked cell
   [n]. *)
let rec range_end st n =
  if kind_at st (n + 1) = kind_at st n then range_end st (n + 1) else n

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
      (function Quill_doc.Figure _ -> true | Text _ | Data _ -> false)
      cell.region.outputs
  in
  let id_attr =
    match cell.id with
    | Some a when not has_figure -> strf " id=\"%s\"" (escape (id st a))
    | _ -> ""
  in
  let mark = List.assoc_opt n st.marks in
  let joined = n > 0 && mark <> None && kind_at st (n - 1) = kind_at st n in
  let marked =
    Option.fold ~none:""
      ~some:(fun m ->
        strf " data-mark=\"%s\"%s" (kind m)
          (if joined then " data-joined" else ""))
      mark
  in
  (* A reason the cell above shows already is for screen readers. *)
  let why =
    match reason_at st n with
    | None -> ""
    | Some text ->
        let hidden = n > 0 && reason_at st (n - 1) = Some text in
        strf "<span class=\"why%s\" id=\"why-%d\">%s</span>"
          (if hidden then " hidden" else "")
          n (escape text)
  in
  (* The head of a range that a run would update runs to the range's end. A run
     would fail again at the cell above a blocked range, whose head edits it
     instead. *)
  let to_here =
    match mark with
    | Some (Blocked _) when st.actions && not joined ->
        strf
          "<button type=\"button\" class=\"to\" data-edit=\"%d\">Edit cell \
           %d</button>"
          (n - 1) n
    | Some (Stale _ | Off_file _ | Stopped) when st.actions && not joined ->
        let last = range_end st n in
        strf
          "<button type=\"button\" class=\"to\" data-to=\"%d\" \
           aria-label=\"Run to cell %d\">Run to here</button>"
          last (last + 1)
    | _ -> ""
  in
  let state =
    (* A blocked cell's time is of a run whose outputs the failure above
       outdates, and a stopped cell's is in its reason. *)
    let time =
      match (mark, List.assoc_opt n st.times) with
      | Some (Stopped | Blocked _), _ | _, None -> ""
      | _, Some s -> strf "<span class=\"time\">%s</span>" (duration s)
    (* A live page's cell has its actions at the end of its state's row. *)
    and tools = if st.actions then tools n else "" in
    if why = "" && time = "" && tools = "" then ""
    else strf "<p class=\"state\">%s%s%s%s</p>\n" why to_here time tools
  in
  (* A live page's cell is its group's one tab stop, so its code is not. *)
  let failed = Option.is_some cell.region.error in
  let error =
    if st.actions && failed then List.assoc_opt n st.spans else None
  in
  if not cell.hide then st.controls <- true;
  let code =
    if cell.hide then
      strf "<template data-cell>%s</template>\n" (escape cell.source)
    else
      strf
        "<pre class=\"code\"%s%s><code class=\"language-ocaml\">%s</code></pre>\n"
        (if st.actions then "" else " tabindex=\"0\"")
        (Option.fold ~none:""
           ~some:(fun (a, b) -> strf " data-error=\"%d-%d\"" a b)
           error)
        (Highlight.to_html ?error ~described_by:(error_id n) cell.source)
  in
  let controls =
    String.concat ""
      (List.map control_html
         (Option.value ~default:[] (List.assoc_opt n st.inputs)))
  in
  let group, add =
    if not st.actions then ("", "")
    else
      let ids =
        (if mark = None then [] else [ strf "why-%d" n ])
        @ if failed then [ error_id n ] else []
      in
      let described =
        if ids = [] then ""
        else strf " aria-describedby=\"%s\"" (String.concat " " ids)
      in
      ( strf " role=\"group\" aria-label=\"Cell %d\"%s" (n + 1) described,
        add_html
          ~text:(strf "Add text below cell %d" (n + 1))
          ~label:(strf "Add a cell below cell %d" (n + 1))
          () )
  in
  (* A live page's cell names its island's frame, which changes with the cell's
     data, so that the cell's element brings the new name. *)
  let island =
    match List.assoc_opt n st.islands with
    | Some i when st.actions -> strf " data-island=\"%s\"" i.digest
    | _ -> ""
  in
  let html =
    strf
      "<div class=\"cell\" data-cell=\"%d\"%s%s%s%s>\n\
       %s<div class=\"outputs\">%s%s%s</div>\n\
       %s</div>\n"
      n id_attr marked group island code state controls (outputs st n cell) add
  in
  st.cells <- html :: st.cells;
  C.string c html

(* [island_html st c i] is the island [i] where it stands. A static page shows
   its source, unless [.hide] keeps it off, and runs it in its cell's figure. A
   live page shows its source and a button that runs it below, in the frame its
   cell's element names. *)
let island_html st c (i : Quill_doc.island) =
  let source =
    strf "<pre class=\"code\"%s><code class=\"language-html\">%s</code></pre>\n"
      (if st.actions then "" else " tabindex=\"0\"")
      (escape i.source)
  in
  if st.actions then
    C.string c
      (strf
         "<div class=\"island\" data-island-cell=\"%d\">\n\
          %s<p class=\"state\"><button type=\"button\" \
          class=\"run-island\">Run the island</button></p>\n\
          </div>\n"
         i.cell source)
  else if not i.hide then begin
    st.controls <- true;
    C.string c source
  end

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

let rec drop_space = function
  | Inline.Break _ :: is -> drop_space is
  | Inline.Text (s, m) :: is -> (
      let n = String.length s in
      let rec start i =
        if i < n && (s.[i] = ' ' || s.[i] = '\t') then start (i + 1) else i
      in
      match start 0 with
      | i when i = n -> drop_space is
      | i -> Inline.Text (String.sub s i (n - i), m) :: is)
  | is -> is

(* [ends_sentence i] is [true] when the text of [i] ends with [.], [!] or
   [?]. *)
let ends_sentence i =
  let lines = Inline.to_plain_text ~break_on_soft:false i in
  let text =
    String.trim (String.concat "\n" (List.map (String.concat "") lines))
  in
  text <> "" && String.contains ".!?" text.[String.length text - 1]

(* [titled blocks] is the title of an alert whose [blocks] start with one, and
   the blocks without it: strong emphasis that starts the first paragraph and is
   its first sentence, ending with the sentence's mark or with the paragraph.
   [**Never** run this.] has none. *)
let titled blocks =
  match drop_asides blocks with
  | Block.Paragraph (p, meta) :: rest -> (
      let inlines =
        match Inline.normalize (Block.Paragraph.inline p) with
        | Inline.Inlines (is, _) -> is
        | i -> [ i ]
      in
      match inlines with
      | Inline.Strong_emphasis (e, _) :: after -> (
          let title = Inline.Emphasis.inline e in
          match drop_space after with
          | [] -> (Some title, rest)
          | _ when not (ends_sentence title) -> (None, blocks)
          | after ->
              let p =
                Block.Paragraph.make (Inline.Inlines (after, Meta.none))
              in
              (Some title, Block.Paragraph (p, meta) :: rest))
      | _ -> (None, blocks))
  | _ -> (None, blocks)

let alert_html c (cls, name, blocks) =
  let title, blocks = titled blocks in
  C.string c (strf "<div class=\"alert %s\" role=\"note\">\n" cls);
  (match title with
  | None -> C.string c (strf "<p class=\"alert-title\">%s</p>\n" name)
  | Some title ->
      C.string c
        (strf
           "<p class=\"alert-title\"><span class=\"kind\">%s</span> <span \
            class=\"title\">"
           name);
      C.inline c title;
      C.string c "</span></p>\n");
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
  | Quill_doc.Island (i, _) ->
      island_html st c i;
      true
  | Block.Code_block (cb, _) ->
      code_block st c cb;
      true
  | Block.Ext_math_block (cb, meta) ->
      display_math st c cb meta;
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
      match st.book with
      | Some b when st.self.path = b.index.path ->
          contents_list st b c l;
          true
      | _ -> false)
  | Block.Paragraph (p, meta) -> (
      let key = Of_image (first_byte meta) in
      match authored (C.get_defs c) p with
      | Some (l, ld, image_meta, title)
        when List.mem_assoc key st.outline.figures ->
          let d, dmeta = dest_of ld image_meta in
          let img = (located st Image d dmeta, plain (Inline.Link.text l)) in
          C.string c (figure_html st key ~id:None ~caption:(Some title) [ img ]);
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
             "<div class=\"note\" id=\"%s\" role=\"doc-footnote\"><span \
              class=\"note-n\">%d</span>"
             (escape (note_id st n))
             n);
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

(* [page_href st meta e] is the URL of the book's page [e] from the page [st]
   renders, an error of [link] reported at [meta]. *)
let page_href st meta (e : entry) =
  let dest =
    { kind = Link; path = relative ~from:st.path e.path; fragment = None }
  in
  href st dest ~report:(report st meta)

let neighbours st meta =
  match (st.book, st.article) with
  | Some b, None ->
      let nav (e : entry) = { href = page_href st meta e; title = e.title } in
      let rec find previous = function
        | [] -> (None, None)
        | (e : entry) :: rest when e.path = st.self.path -> (
            match rest with
            | next :: _ -> (previous, Some next)
            | [] -> (previous, None))
        | e :: rest -> find (Some e) rest
      in
      let previous, next = find None (pages b) in
      (Option.map nav previous, Option.map nav next)
  | _ -> (None, None)

(* [header_html ?level ~number ~anchor ~title ~lede] is a page's header: its
   chapter's number, its title, HTML in a heading of [level], and its lede. *)
let header_html ?(level = 1) ~number ~anchor ~title ~lede () =
  let eyebrow =
    Option.fold ~none:""
      ~some:(fun n -> strf "<p class=\"eyebrow\">Chapter %s</p>\n" (escape n))
      number
  in
  let lede =
    Option.fold ~none:"" ~some:(strf "<p class=\"lede\">%s</p>\n") lede
  in
  strf "<header>\n%s<h%d id=\"%s\">%s</h%d>\n%s</header>\n" eyebrow level
    (escape anchor) title level lede

let rec split_while p = function
  | x :: rest when p x ->
      let taken, rest = split_while p rest in
      (x :: taken, rest)
  | l -> ([], l)

(* [outline_html ~id contents] is a page's outline: each [##] heading a link to
   [id] of its anchor, holding the [###] headings that follow it. *)
let outline_html ~id contents =
  let link (h : heading) =
    strf "<a href=\"%s\">%s</a>" (escape (fragment_href (id h.anchor))) h.html
  in
  let leaf h = strf "<li>%s</li>\n" (link h) in
  let rec items = function
    | [] -> []
    | (h : heading) :: rest when h.level = 2 ->
        let subs, rest = split_while (fun (h : heading) -> h.level = 3) rest in
        let subs =
          if subs = [] then ""
          else strf "\n<ol>\n%s</ol>" (String.concat "" (List.map leaf subs))
        in
        strf "<li>%s%s</li>\n" (link h) subs :: items rest
    | h :: rest -> leaf h :: items rest
  in
  if contents = [] then ""
  else strf "\n<ol>\n%s</ol>" (String.concat "" (items contents))

(* [toc_items b ~href ~current ~outline] is the items of [b]'s contents: the
   index first with [~index:true], then each page [e], a link to [href e]
   holding [outline e], under the titles of the parts. The page [current], if
   any, is marked. *)
let toc_items ~index (b : book) ~href ~current ~outline =
  let page (e : entry) =
    let here = current = Some e.path in
    let number =
      Option.fold ~none:""
        ~some:(fun n -> number_span (string_of_int n))
        e.chapter
    in
    strf "<li><a href=\"%s\"%s>%s%s</a>%s</li>\n"
      (escape (href e))
      (if here then " aria-current=\"page\"" else "")
      number (escape e.title) (outline e)
  in
  let item = function
    | Part title -> strf "<li class=\"part\">%s</li>\n" (escape title)
    | Page e -> page e
  in
  let items = List.map item b.toc in
  String.concat "" (if index then page b.index :: items else items)

let toc_html b ~href ~current ~outline =
  strf "<ol>\n%s</ol>\n" (toc_items ~index:true b ~href ~current ~outline)

let state ?book ?article ?(marks = []) ?(inputs = []) ?(times = [])
    ?(errors = []) ?(actions = false) ?read ~link ~self t =
  {
    link;
    read;
    doc = t;
    path = normalize (Quill_doc.file t);
    book;
    self;
    article;
    outline = self.outline;
    marks;
    inputs;
    times;
    spans = errors;
    actions;
    islands = [];
    cell = 0;
    cells = [];
    prose = [];
    notes = [];
    pending = [];
    contents = [];
    math = false;
    controls = false;
    errors = [];
  }

(* The lede and the body are rendered in one pass over [t], so that they number
   footnotes and cells as one page. *)
let render_page st t (h : head) =
  let parts = ref ("", None, "") in
  let texts = Array.of_list (Quill_doc.prose t) in
  let number = Option.map string_of_int st.self.chapter in
  let doc c _ =
    let b = C.buffer c in
    let take () =
      let s = Buffer.contents b in
      Buffer.clear b;
      s
    in
    C.inline c (Block.Heading.inline h.heading);
    let title = take () in
    let lede =
      Option.map
        (fun p ->
          C.inline c (Block.Paragraph.inline p);
          take ())
        h.lede
    in
    flush_notes st c;
    (* A live page holds its title and lede in its first prose block, and each
       block, the Markdown between two cells, in an element of its own. *)
    if st.actions then begin
      let notes = take () in
      C.string c
        (header_html ~number ~anchor:(anchor h.heading) ~title ~lede ());
      C.string c notes
    end;
    let body = Buffer.create 4096 in
    let wrap () =
      let k = List.length st.prose in
      let html = take () in
      let hidden = if String.trim html = "" then " hidden" else "" in
      let block =
        strf
          "<div class=\"prose\" data-prose=\"%d\" role=\"group\" \
           aria-label=\"Text\"%s>\n\
           %s<template>%s</template></div>\n"
          k hidden html
          (escape texts.(k))
      in
      st.prose <- block :: st.prose;
      Buffer.add_string body block
    in
    List.iter
      (fun bl ->
        (match bl with
        | Quill_doc.Cell _ when st.actions ->
            wrap ();
            C.block c bl;
            Buffer.add_string body (take ())
        | _ -> C.block c bl);
        flush_notes st c)
      h.rest;
    if st.actions then begin
      wrap ();
      parts := (title, lede, Buffer.contents body)
    end
    else parts := (title, lede, take ());
    true
  in
  let r = Cmarkit_renderer.make ~inline:(inline st) ~block:(block st) ~doc () in
  Cmarkit_renderer.buffer_add_doc
    (Cmarkit_renderer.compose base r)
    (Buffer.create 4096) (Quill_doc.doc t);
  let title_html, lede, body = !parts in
  let body =
    if st.actions && st.cell = 0 then body ^ add_html ~label:"Add a cell" ()
    else body
  in
  let previous, next = neighbours st h.title_meta in
  let contents = List.rev st.contents in
  (* The current chapter holds its outline. The index's headings are its parts,
     which the contents show already. *)
  let toc =
    match (st.book, st.article) with
    | Some b, None ->
        let outline (e : entry) =
          if e.path <> st.path || e.path = b.index.path then ""
          else outline_html ~id:(id st) contents
        in
        Some
          (toc_html b
             ~href:(page_href st h.title_meta)
             ~current:(Some st.path) ~outline)
    | _ -> None
  in
  let description =
    match h.lede with
    | Some p -> plain (Block.Paragraph.inline p)
    | None -> h.title
  in
  {
    title = h.title;
    title_html;
    anchor = anchor h.heading;
    number;
    lede;
    description;
    body;
    math = st.math;
    controls = st.controls;
    cells = List.rev st.cells;
    prose = List.rev st.prose;
    islands = List.map snd st.islands;
    contents;
    toc;
    previous;
    next;
  }

(* [read_islands st] puts the islands of [st.doc] in [st], each one that cannot
   be shown an error. On the book's one page, [st.read] takes paths relative to
   the index's directory, as [st.link] does. *)
let read_islands st =
  let read path =
    match (st.read, st.article) with
    | None, _ -> Error no_reader
    | Some read, None -> read path
    | Some read, Some art ->
        read
          (relative ~from:art.index_file (join (Filename.dirname st.path) path))
  in
  st.islands <-
    List.filter_map
      (fun (i : Quill_doc.island) ->
        match assemble ~read st.doc i with
        | Ok island -> Some (i.cell, island)
        | Error e ->
            st.errors <- e :: st.errors;
            None)
      (Quill_doc.islands st.doc)

(* [page_errors st page] is [page], or the errors met rendering it. *)
let page_errors st page =
  match in_file_order (List.rev st.errors) with [] -> Ok page | es -> Error es

let render ?book ?marks ?inputs ?times ?errors ?actions ?read ~link t =
  let self = Option.map (fun b -> page_of b t) book in
  match head t with
  | Error e -> Error (in_file_order (e :: formula_errors t))
  | Ok h ->
      let path = normalize (Quill_doc.file t) in
      let self =
        match self with Some e -> e | None -> entry Alone ~path t h
      in
      let st =
        state ?book ?marks ?inputs ?times ?errors ?actions ?read ~link ~self t
      in
      read_islands st;
      let page = render_page st t h in
      page_errors st page

(* [unique ~taken anchors] is [anchors], each repeat of an anchor or of one of
   [taken] given the next free suffix [-n]. *)
let unique ~taken anchors =
  let used = ref taken in
  let free a =
    let rec next n =
      let c = strf "%s-%d" a n in
      if List.mem c !used then next (n + 1) else c
    in
    let a = if List.mem a !used then next 1 else a in
    used := a :: !used;
    a
  in
  List.map free anchors

let render_book ?read ~link b =
  let ids =
    unique ~taken:[ b.index.title_anchor ]
      (List.map (fun e -> e.title_anchor) b.chapters)
  in
  let articles =
    (b.index.path, b.index.title_anchor)
    :: List.map2 (fun (e : entry) a -> (e.path, a)) b.chapters ids
  in
  let chapter (e : entry) =
    let article =
      { id = List.assoc e.path articles; articles; index_file = b.index.path }
    in
    match head e.doc with
    | Error err -> Error [ err ]
    | Ok h -> (
        let st = state ~book:b ~article ?read ~link ~self:e e.doc in
        read_islands st;
        let page = render_page st e.doc h in
        match page_errors st page with
        | Error es -> Error es
        | Ok p ->
            let header =
              header_html ~level:2 ~number:p.number ~anchor:(id st p.anchor)
                ~title:p.title_html ~lede:p.lede ()
            in
            let sections =
              List.filter (fun (h : heading) -> h.level = 2) p.contents
            in
            Ok
              ( strf "<article id=\"%s\">\n%s%s</article>\n" (escape article.id)
                  header p.body,
                (p, (e.path, outline_html ~id:(id st) sections)) ))
  in
  let index = render ~book:b ~link b.index.doc in
  let chapters = List.map chapter b.chapters in
  let errors =
    List.concat_map
      (function Error es -> es | Ok _ -> [])
      (Result.map (fun _ -> ()) index :: List.map (Result.map ignore) chapters)
  in
  match (index, errors) with
  | Ok index, [] ->
      let parts = List.filter_map Result.to_option chapters in
      let outlines = List.map (fun (_, (_, o)) -> o) parts in
      let outline (e : entry) =
        Option.value ~default:"" (List.assoc_opt e.path outlines)
      in
      let href (e : entry) =
        match List.assoc_opt e.path articles with
        | Some a -> fragment_href a
        | None -> fragment_href e.title_anchor
      in
      (* The screen shows the contents beside or after the page; a printed book
         lists its parts and chapters on its first page. *)
      let printed =
        strf
          "<nav class=\"chapters\" aria-label=\"Chapters\">\n\
           <ol>\n\
           %s</ol>\n\
           </nav>\n"
          (toc_items ~index:false b ~href ~current:None ~outline:(fun _ -> ""))
      in
      let chapters = List.map (fun (_, (p, _)) -> p) parts in
      Ok
        {
          index with
          body = printed ^ String.concat "" (List.map fst parts);
          math = index.math || List.exists (fun (p : page) -> p.math) chapters;
          controls =
            index.controls
            || List.exists (fun (p : page) -> p.controls) chapters;
          cells = List.concat_map (fun (p : page) -> p.cells) chapters;
          islands = List.concat_map (fun (p : page) -> p.islands) chapters;
          contents = [];
          toc = Some (toc_html b ~href ~current:None ~outline);
          previous = None;
          next = None;
        }
  | _ -> Error errors

(* Documents *)

type assets = Embedded | Shared of { dir : string }

let csp =
  "default-src 'none'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; \
   font-src 'self' data:; base-uri 'none'; form-action 'none'"

let script_csp = csp ^ "; script-src 'self'; connect-src 'self'"

let text_faces =
  [
    ("Quill Serif", 600, "normal", "fonts/serif-600.woff2");
    ("Quill Sans", 400, "normal", "fonts/sans-400.woff2");
    ("Quill Sans", 400, "italic", "fonts/sans-400-italic.woff2");
    ("Quill Sans", 600, "normal", "fonts/sans-600.woff2");
    ("Quill Mono", 400, "normal", "fonts/mono-400.woff2");
  ]

(* The math face is the largest; a page embeds it only when it shows math. *)
let math_face = ("Quill Math", 400, "normal", "fonts/math-400.woff2")
let faces = text_faces @ [ math_face ]

let font_faces url faces =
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

let stylesheet url faces =
  font_faces url faces ^ asset "tokens.css" ^ "\n" ^ asset "quill.css"

let data_uri file = "data:font/woff2;base64," ^ base64 (asset file)

let files =
  ("quill.css", stylesheet Fun.id faces)
  :: List.map (fun (_, _, _, f) -> (f, asset f)) faces

let nav_html rel label = function
  | None -> ""
  | Some n ->
      strf
        "<a class=\"%s\" rel=\"%s\" href=\"%s\"><span \
         class=\"eyebrow\">%s</span>%s</a>\n"
        rel rel (escape n.href) label (escape n.title)

(* [scripts ?script p] is the head's scripts and its policy's sources for them:
   the script at the URL [script], from the page's origin, with the frames of
   islands the live server serves, or else quill's script inline when [p] has
   something it acts on, and the scripts of its islands' frames, which inherit
   the page's policy, each allowed by its hash. *)
let scripts ?script:url (p : page) =
  match url with
  | Some url ->
      ( strf "\n<script src=\"%s\" defer></script>" (escape url),
        script_csp ^ "; frame-src 'self'" )
  | None when p.controls || p.previous <> None || p.next <> None ->
      let frames = List.concat_map (fun i -> i.scripts) p.islands in
      ( strf "\n<script>%s</script>" script,
        strf "%s; script-src %s" csp (sources (script :: frames)) )
  | None -> ("", csp)

let document ?lang ?script ?one_page ?download ~assets ~source (p : page) =
  let style =
    match assets with
    | Embedded ->
        let faces = if p.math then faces else text_faces in
        strf "<style>\n%s</style>" (stylesheet data_uri faces)
    | Shared { dir } ->
        let dir =
          if dir = "" || String.ends_with ~suffix:"/" dir then dir
          else dir ^ "/"
        in
        strf "<link rel=\"stylesheet\" href=\"%squill.css\">" (escape dir)
  in
  let header =
    if p.prose <> [] then ""
    else
      header_html ~number:p.number ~anchor:p.anchor ~title:p.title_html
        ~lede:p.lede ()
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
  let download =
    Option.fold ~none:""
      ~some:(fun name -> strf " download=\"%s\"" (escape name))
      download
  in
  let footer =
    strf "<footer><a href=\"%s\"%s>Source</a></footer>\n" (escape source)
      download
  in
  let main = [ header; p.body; pager; footer; "</main>\n" ] in
  let script, policy = scripts ?script p in
  (* A book's page holds its contents after the column, which the stylesheet
     sets beside it on a wide screen. *)
  let body =
    match p.toc with
    | None -> "<main class=\"quill\">\n" :: main
    | Some toc ->
        let one_page =
          Option.fold ~none:""
            ~some:(fun url ->
              strf
                "<p class=\"one-page\"><a href=\"%s\">The book on one \
                 page</a></p>\n"
                (escape url))
            one_page
        in
        [
          "<div class=\"book\">\n<main class=\"quill\">\n";
          "<p class=\"to-contents\"><a href=\"#contents\">Contents</a></p>\n";
        ]
        @ main
        @ [
            "<nav class=\"contents\" id=\"contents\" aria-label=\"Contents\">\n";
            "<h2 class=\"contents-title\">Contents</h2>\n";
            toc;
            one_page;
            "</nav>\n</div>\n";
          ]
  in
  String.concat ""
    ([
       "<!doctype html>\n";
       html;
       "\n<head>\n<meta charset=\"utf-8\">\n";
       "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n";
       strf "<meta http-equiv=\"Content-Security-Policy\" content=\"%s\">\n"
         policy;
       "<meta name=\"color-scheme\" content=\"light dark\">\n";
       strf "<title>%s</title>\n" (escape p.title);
       strf "<meta name=\"description\" content=\"%s\">\n"
         (escape p.description);
       style;
       script;
       "\n</head>\n<body>\n";
     ]
    @ body @ [ "</body>\n</html>\n" ])
