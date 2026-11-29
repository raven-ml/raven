(* Facts the site reads from the repository. Each comes from the one file that
   states it; the site keeps no copy. A missing fact raises [Failure] naming the
   file to fix. *)

let fail fmt = Printf.ksprintf failwith fmt
let ( / ) = Filename.concat
let read path = In_channel.with_open_bin path In_channel.input_all

(* The first index of [sub] in [s]. *)
let find s sub =
  let n = String.length s and m = String.length sub in
  let rec at i =
    if i + m > n then None
    else if String.sub s i m = sub then Some i
    else at (i + 1)
  in
  at 0

let contains s sub = Option.is_some (find s sub)

(* dune-project *)

type sexp = Atom of string | List of sexp list

(* The subset of dune's syntax that dune-project files use: atoms, quoted
   strings (with escapes and backslash-newline continuations), lists and line
   comments. *)
let parse_sexps ~file s =
  let n = String.length s in
  let rec skip i =
    if i >= n then i
    else
      match s.[i] with
      | ' ' | '\t' | '\n' | '\r' -> skip (i + 1)
      | ';' -> (
          match String.index_from_opt s i '\n' with
          | Some j -> skip (j + 1)
          | None -> n)
      | _ -> i
  in
  let quoted i =
    let b = Buffer.create 64 in
    let rec go j =
      if j >= n then fail "%s: unterminated string" file
      else
        match s.[j] with
        | '"' -> j + 1
        | '\\' when j + 1 < n && s.[j + 1] = '\n' ->
            let k = ref (j + 2) in
            while !k < n && (s.[!k] = ' ' || s.[!k] = '\t') do
              incr k
            done;
            go !k
        | '\\' when j + 1 < n ->
            Buffer.add_char b (if s.[j + 1] = 'n' then '\n' else s.[j + 1]);
            go (j + 2)
        | c ->
            Buffer.add_char b c;
            go (j + 1)
    in
    let j = go i in
    (Atom (Buffer.contents b), j)
  in
  let rec value i =
    match s.[i] with
    | '(' -> items (i + 1) []
    | '"' -> quoted (i + 1)
    | _ ->
        let j = ref i in
        while !j < n && not (String.contains " \t\n\r();\"" s.[!j]) do
          incr j
        done;
        (Atom (String.sub s i (!j - i)), !j)
  and items i acc =
    let i = skip i in
    if i >= n then fail "%s: unclosed parenthesis" file
    else if s.[i] = ')' then (List (List.rev acc), i + 1)
    else
      let v, j = value i in
      items j (v :: acc)
  in
  let rec top i acc =
    let i = skip i in
    if i >= n then List.rev acc
    else
      let v, j = value i in
      top j (v :: acc)
  in
  top 0 []

let atom ~file name fields =
  let field = function
    | List (Atom k :: v) when k = name -> Some v
    | _ -> None
  in
  match List.find_map field fields with
  | Some [ Atom v ] -> v
  | _ -> fail "%s: no (%s ...)" file name

type package = {
  name : string;
  synopsis : string;
  depends : string list;
      (** What it needs to build and run, not to test or document. *)
}

let rec mentions a = function
  | Atom x -> x = a
  | List l -> List.exists (mentions a) l

let depends fields =
  let field = function List (Atom "depends" :: v) -> Some v | _ -> None in
  List.find_map field fields |> Option.value ~default:[]
  |> List.filter_map (function
    | Atom name -> Some name
    | List (Atom name :: c)
      when not
             (List.exists
                (fun c -> mentions ":with-test" c || mentions ":with-doc" c)
                c) ->
        Some name
    | _ -> None)

(* The packages a dune-project declares, in its order. *)
let packages file =
  parse_sexps ~file (read file)
  |> List.filter_map (function
    | List (Atom "package" :: fields) ->
        Some
          {
            name = atom ~file "name" fields;
            synopsis = atom ~file "synopsis" fields;
            depends = depends fields;
          }
    | _ -> None)

(* The core: packages/, declared in the root dune-project. *)
let core root = packages (root / "dune-project")

(* Contrib: contrib/<name>/, each its own dune project. *)
let contrib root =
  let dir = root / "contrib" in
  Sys.readdir dir |> Array.to_list |> List.sort compare
  |> List.filter (fun d -> Sys.file_exists (dir / d / "dune-project"))
  |> List.concat_map (fun d -> packages (dir / d / "dune-project"))

(* The release the site is for: the newest version in CHANGES.md, its first "##
   [VERSION]" heading, released or not. "1.0.0~beta1" is "beta 1"; a version
   without a pre-release part is itself. *)
let release root =
  let file = root / "CHANGES.md" in
  let version =
    String.split_on_char '\n' (read file)
    |> List.find_map (fun l ->
        if String.starts_with ~prefix:"## [" l then
          match String.index_opt l ']' with
          | Some j -> Some (String.sub l 4 (j - 4))
          | None -> None
        else None)
    |> function
    | Some v -> v
    | None -> fail "%s: no version heading, ## [VERSION]" file
  in
  match String.index_opt version '~' with
  | None -> version
  | Some i ->
      let tag = String.sub version (i + 1) (String.length version - i - 1) in
      let j = ref (String.length tag) in
      while !j > 0 && tag.[!j - 1] >= '0' && tag.[!j - 1] <= '9' do
        decr j
      done;
      if !j = String.length tag || !j = 0 then tag
      else String.sub tag 0 !j ^ " " ^ String.sub tag !j (String.length tag - !j)

(* Markdown *)

let blocks path =
  match Cmarkit.Doc.block (Cmarkit.Doc.of_string (read path)) with
  | Cmarkit.Block.Blocks (blocks, _) -> blocks
  | block -> [ block ]

let plain inline =
  Cmarkit.Inline.to_plain_text ~break_on_soft:false inline
  |> List.map (String.concat "")
  |> String.concat " " |> String.trim

let heading = function
  | Cmarkit.Block.Heading (h, _) ->
      Some (plain (Cmarkit.Block.Heading.inline h))
  | _ -> None

(* The items of a list, as the inlines of their first paragraph. *)
let items = function
  | Cmarkit.Block.List (l, _) ->
      List.filter_map
        (fun (item, _) ->
          let first = function
            | Cmarkit.Block.Paragraph (p, _) ->
                Some (Cmarkit.Block.Paragraph.inline p)
            | _ -> None
          in
          match Cmarkit.Block.List_item.block item with
          | Cmarkit.Block.Blocks (bs, _) -> List.find_map first bs
          | b -> first b)
        (Cmarkit.Block.List'.items l)
  | _ -> []

let inlines = function Cmarkit.Inline.Inlines (is, _) -> is | i -> [ i ]

(* The first link among [is], as its text and destination. *)
let rec first_link is =
  List.find_map
    (function
      | Cmarkit.Inline.Link (l, _) -> (
          match Cmarkit.Inline.Link.reference l with
          | `Inline (def, _) -> (
              match Cmarkit.Link_definition.dest def with
              | Some (dest, _) -> Some (plain (Cmarkit.Inline.Link.text l), dest)
              | None -> None)
          | `Ref _ -> None)
      | Cmarkit.Inline.Strong_emphasis (e, _) | Cmarkit.Inline.Emphasis (e, _)
        ->
          first_link (inlines (Cmarkit.Inline.Emphasis.inline e))
      | _ -> None)
    is

(* The blocks under the heading [title] in [path], up to the next heading, each
   with its source location, so that a fact read from them can name its line.
   [file] is [path] as messages name it. *)
let under ~file path title =
  let blocks =
    match
      Cmarkit.Doc.block
        (Cmarkit.Doc.of_string ~locs:true ~strict:false (read path))
    with
    | Cmarkit.Block.Blocks (bs, _) -> bs
    | b -> [ b ]
  in
  let rec find = function
    | b :: rest when heading b = Some title -> take [] rest
    | _ :: rest -> find rest
    | [] -> fail "%s: no heading %s" file title
  and take acc = function
    | [] | Cmarkit.Block.Heading _ :: _ -> List.rev acc
    | b :: rest -> take (b :: acc) rest
  in
  find blocks

let line meta = fst (Cmarkit.Textloc.first_line (Cmarkit.Meta.textloc meta))

(* The first table among [blocks]: each row but the separator as its line and
   its cells' text, the header first. A row with another number of cells than
   the header fails. *)
let table ~file blocks =
  match
    List.find_map
      (function Cmarkit.Block.Ext_table (t, _) -> Some t | _ -> None)
      blocks
  with
  | None -> fail "%s: no table where one is expected" file
  | Some t ->
      let rows =
        List.filter_map
          (fun ((row, meta), _) ->
            match row with
            | `Header cs | `Data cs ->
                Some (line meta, List.map (fun (c, _) -> plain c) cs)
            | `Sep _ -> None)
          (Cmarkit.Block.Table.rows t)
      in
      let cols =
        match rows with (_, header) :: _ -> List.length header | [] -> 0
      in
      List.iter
        (fun (line, cs) ->
          if List.length cs <> cols then
            fail "%s:%d: %d cells where the header has %d" file line
              (List.length cs) cols)
        rows;
      rows

(* The paragraphs among [blocks], each as its line and its text. *)
let paragraphs blocks =
  List.filter_map
    (function
      | Cmarkit.Block.Paragraph (p, meta) ->
          Some (line meta, plain (Cmarkit.Block.Paragraph.inline p))
      | _ -> None)
    blocks

(* The title of a document: its first heading. *)
let title path =
  match List.find_map heading (blocks path) with
  | Some t -> t
  | None -> fail "%s: no heading" path

(* Notebooks *)

(* The cells of the notebook [path], the [ocaml {.run}] blocks quill runs, each
   line of their source ending with a newline. *)
let cells path =
  match Quill_doc.of_string ~file:path (read path) with
  | Ok doc -> Quill_doc.cells doc
  | Error es ->
      fail "%s"
        (Format.asprintf "%a" (Format.pp_print_list Quill_doc.pp_error) es)

(* A notebook's first cell declares the libraries its cells use, with [#require]
   lines alone. *)
let declares (c : Quill_doc.cell) =
  String.split_on_char '\n' c.source
  |> List.for_all (fun l ->
      let l = String.trim l in
      l = "" || String.starts_with ~prefix:"#require " l)

(* The cells of [path] that show code: all but its declaration and the hidden
   ones. *)
let code_cells path =
  let cells =
    match cells path with c :: rest when declares c -> rest | cells -> cells
  in
  List.filter (fun (c : Quill_doc.cell) -> not c.hide) cells

(* The first cell of [path] that shows code, or of its section whose heading's
   id is [section]. *)
let tested_code ?section path =
  let after =
    match section with
    | None -> 0
    | Some id -> (
        let doc =
          Cmarkit.Doc.of_string ~locs:true ~heading_auto_ids:true ~strict:false
            (read path)
        in
        let blocks =
          match Cmarkit.Doc.block doc with
          | Cmarkit.Block.Blocks (bs, _) -> bs
          | b -> [ b ]
        in
        let is_section = function
          | Cmarkit.Block.Heading (h, meta) -> (
              match Cmarkit.Block.Heading.id h with
              | Some (`Auto i | `Id i) when i = id -> Some (line meta)
              | _ -> None)
          | _ -> None
        in
        match List.find_map is_section blocks with
        | Some l -> l
        | None -> fail "%s: no section %s" path id)
  in
  match
    List.find_opt
      (fun (c : Quill_doc.cell) -> c.loc.first_line > after)
      (code_cells path)
  with
  | Some c -> String.sub c.source 0 (String.length c.source - 1)
  | None -> fail "%s: no cell that shows code" path

(* Posts: docs/blog/<date>-<slug>.md, where <date> is YYYY-MM or YYYY-MM-DD. An
   empty file is a draft. Each post's blurb is its entry in
   docs/blog/index.md. *)

type post = {
  slug : string;
  date : string;
  title : string;
  blurb : string option;
}

let date_of name =
  let digits i j =
    String.for_all (fun c -> c >= '0' && c <= '9') (String.sub name i (j - i))
  in
  let n = String.length name in
  if
    n >= 10 && digits 0 4
    && name.[4] = '-'
    && digits 5 7
    && name.[7] = '-'
    && digits 8 10
  then Some (String.sub name 0 10)
  else if n >= 7 && digits 0 4 && name.[4] = '-' && digits 5 7 then
    Some (String.sub name 0 7)
  else None

(* Entries of docs/blog/index.md: a link to the post, then its blurb. *)
let blurbs dir =
  List.concat_map items (blocks (dir / "index.md"))
  |> List.filter_map (fun inline ->
      let is = inlines inline in
      match (first_link is, is) with
      | Some (_, dest), _ :: rest ->
          Some
            ( Filename.remove_extension dest,
              plain (Cmarkit.Inline.Inlines (rest, Cmarkit.Meta.none)) )
      | _ -> None)

let posts root =
  let dir = root / "docs" / "blog" in
  let blurbs = blurbs dir in
  Sys.readdir dir |> Array.to_list
  |> List.filter_map (fun name ->
      let path = dir / name in
      if (not (Filename.check_suffix name ".md")) || name = "index.md" then None
      else if In_channel.with_open_bin path In_channel.length = 0L then None
      else
        match date_of name with
        | None ->
            fail "%s: a post's name starts with its date, YYYY-MM or YYYY-MM-DD"
              path
        | Some date ->
            let slug = Filename.remove_extension name in
            Some
              {
                slug;
                date;
                title = title path;
                blurb = List.assoc_opt slug blurbs;
              })
  |> List.sort (fun a b -> compare b.slug a.slug)

(* Counts *)

let is_digit c = c >= '0' && c <= '9'

(* A package's guides: the NN-*.md files of its doc directory. *)
let guides dir =
  if not (Sys.file_exists dir) then 0
  else
    Sys.readdir dir |> Array.to_list
    |> List.filter (fun n ->
        String.length n > 3
        && is_digit n.[0]
        && is_digit n.[1]
        && n.[2] = '-'
        && Filename.check_suffix n ".md")
    |> List.length

(* A package's examples: the directories of its examples directory. *)
let examples dir =
  if not (Sys.file_exists dir) then 0
  else
    Sys.readdir dir |> Array.to_list
    |> List.filter (fun n -> Sys.is_directory (dir / n))
    |> List.length

(* [glob name]: "*.md" matches "index.md"; one '*' at most. *)
let matches glob name =
  match String.index_opt glob '*' with
  | None -> glob = name
  | Some i ->
      let pre = String.sub glob 0 i
      and post = String.sub glob (i + 1) (String.length glob - i - 1) in
      String.length name >= String.length pre + String.length post
      && String.starts_with ~prefix:pre name
      && String.ends_with ~suffix:post name

(* The pages a rule of [dir]'s dune checks with [quill dune]: its [:pages], each
   a file or a [glob_files], as paths relative to [dir]. *)
let quill_pages dir =
  let file = dir / "dune" in
  if not (Sys.file_exists file) then []
  else
    (* A page the site cannot read would silently say a checked page is
       untested. *)
    let unread what =
      fail "%s: the pages of quill dune: cannot read %s" file what
    in
    let plain f = not (String.contains f '%' || String.contains f '*') in
    let glob g =
      let sub = Filename.dirname g and base = Filename.basename g in
      let at = if sub = "." then dir else dir / sub in
      if not (plain sub && Sys.file_exists at) then unread g
      else
        Sys.readdir at |> Array.to_list
        |> List.filter (matches base)
        |> List.sort compare
        |> List.map (fun f -> if sub = "." then f else sub / f)
    in
    let page = function
      | Atom f when plain f -> [ f ]
      | Atom f -> unread f
      | List [ Atom "glob_files"; Atom g ] -> glob g
      | List (Atom f :: _) -> unread ("(" ^ f ^ " ...)")
      | List _ -> unread "()"
    in
    let pages = function
      | List (Atom ":pages" :: ps) -> Some (List.concat_map page ps)
      | _ -> None
    in
    let runs_quill fields =
      List.exists
        (function
          | List (Atom "action" :: a) ->
              List.exists (mentions "%{bin:quill}") a
              && List.exists (mentions "dune") a
          | _ -> false)
        fields
    in
    parse_sexps ~file (read file)
    |> List.concat_map (function
      | List (Atom "rule" :: fields) when runs_quill fields -> (
          let deps =
            List.concat_map
              (function List (Atom "deps" :: deps) -> deps | _ -> [])
              fields
          in
          match List.filter_map pages deps with
          | [] -> unread "a rule without (:pages ...)"
          | ps -> List.concat ps)
      | _ -> [])

(* A page is tested when a rule of its directory's dune, or of the one above,
   checks it with quill, and it has a cell that shows code: the pages of
   contrib/jord/doc are checked from contrib/jord/dune, beside its fixtures.
   [file] is relative to [root]. *)
let tested ~root file =
  let dir = Filename.dirname file and name = Filename.basename file in
  let checked =
    List.mem name (quill_pages (root / dir))
    || List.mem
         (Filename.basename dir / name)
         (quill_pages (root / Filename.dirname dir))
  in
  checked && code_cells (root / file) <> []

(* A package's examples: the directories of [dir], sorted, each with what it
   shows: the first paragraph of its README.md, or else the last cell of its row
   in the table of [dir]/README.md. *)
let example_list dir =
  if not (Sys.file_exists dir) then []
  else
    let rows =
      let file = dir / "README.md" in
      if not (Sys.file_exists file) then []
      else
        Cmarkit.Doc.block (Cmarkit.Doc.of_string ~strict:false (read file))
        |> ( function Cmarkit.Block.Blocks (bs, _) -> bs | b -> [ b ] )
        |> List.concat_map (function
          | Cmarkit.Block.Ext_table (t, _) ->
              List.filter_map
                (fun ((row, _), _) ->
                  match row with
                  | `Data cells -> (
                      let cells = List.map fst cells in
                      match
                        ( List.find_map (fun c -> first_link (inlines c)) cells,
                          List.rev cells )
                      with
                      | Some (_, dest), last :: _ ->
                          Some
                            ( Filename.basename
                                (String.concat "/"
                                   (List.filter (( <> ) "")
                                      (String.split_on_char '/' dest))),
                              plain last )
                      | _ -> None)
                  | _ -> None)
                (Cmarkit.Block.Table.rows t)
          | _ -> [])
    in
    (* A notebook NAME.md keeps its figures in NAME.figures, which is no
       example. *)
    let figures n =
      Filename.check_suffix n ".figures"
      && Sys.file_exists (dir / (Filename.chop_suffix n ".figures" ^ ".md"))
    in
    Sys.readdir dir |> Array.to_list
    |> List.filter (fun n -> Sys.is_directory (dir / n) && not (figures n))
    |> List.sort compare
    |> List.map (fun name ->
        let readme = dir / name / "README.md" in
        let own =
          if Sys.file_exists readme then
            List.find_map
              (function
                | Cmarkit.Block.Paragraph (p, _) ->
                    Some (plain (Cmarkit.Block.Paragraph.inline p))
                | _ -> None)
              (blocks readme)
          else None
        in
        (name, match own with Some _ -> own | None -> List.assoc_opt name rows))

(* OCaml source *)

(* The top-level definition [let name ...] in [path], verbatim: from its first
   line to the line before the next top-level item or comment. *)
let definition path name =
  let lines = String.split_on_char '\n' (read path) in
  let starts l = String.length l > 0 && l.[0] <> ' ' && l.[0] <> '\t' in
  let rec find = function
    | l :: rest when String.starts_with ~prefix:("let " ^ name ^ " ") l ->
        take [ l ] rest
    | _ :: rest -> find rest
    | [] -> fail "%s: no top-level definition of %s" path name
  and take acc = function
    | l :: rest when not (starts l) -> take (l :: acc) rest
    | _ ->
        let rec trim = function "" :: tl -> trim tl | l -> l in
        String.concat "\n" (List.rev (trim acc))
  in
  find lines
