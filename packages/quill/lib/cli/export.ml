(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf
let failed fmt = Printf.ksprintf (fun s -> Error (Notebook.Failed s)) fmt
let ( let* ) = Result.bind
let one_page = "book.html"
let assets = "_quill"

(* Paths *)

(* [climbs p] is [true] when the normalized relative path [p] leaves the
   directory it is relative to. *)
let climbs p = p = ".." || String.starts_with ~prefix:"../" p

(* [html_path p] is the page of the notebook [p]: [a/b.md] is [a/b.html]. *)
let html_path p = Filename.chop_suffix p ".md" ^ ".html"

(* [ups p] climbs from the directory of [p], relative to a site's root, back to
   the root: [""] for [index.md], whose directory is [.]. *)
let ups p =
  String.concat ""
    (List.map
       (fun _ -> "../")
       (String.split_on_char '/' (Quill_html.join "" (Filename.dirname p))
       |> List.filter (( <> ) "")))

let reserved p =
  p = one_page || p = assets || String.starts_with ~prefix:(assets ^ "/") p

(* Files a page refers to *)

type unread = Missing | Outside | Irregular | Unreadable of string

(* [read_under ~root file] is the bytes of [file] when it is a regular file
   under [root], links resolved. *)
let read_under ~root file =
  if not (Sys.file_exists file) then Error Missing
  else
    match Web.under ~dir:root file with
    | None -> Error Outside
    | Some real -> (
        match Web.read_regular real with
        | Some bytes -> Ok bytes
        | None -> Error Irregular
        | exception Unix.Unix_error (e, _, _) ->
            Error (Unreadable (Unix.error_message e))
        | exception Sys_error msg -> Error (Unreadable msg))

(* [unread ~within path e] says why [path], under the directory [within] names,
   cannot be read. *)
let unread ~within path = function
  | Missing -> strf "%s does not exist" path
  | Outside -> strf "%s leads outside %s" path within
  | Irregular -> strf "%s is not a regular file" path
  | Unreadable msg -> strf "%s cannot be read: %s" path msg

let err_image = "an image is an SVG, PNG, JPEG, GIF or WebP file"

let err_digest =
  "this figure's bytes do not digest to its name; quill run writes it anew"

let err_not_run path =
  strf "%s does not exist; quill run writes the notebook's figures" path

let digest_matches path bytes =
  Filename.remove_extension (Filename.basename path)
  = Digest.BLAKE128.to_hex (Digest.BLAKE128.string bytes)

(* [check ~root ~within ~figures kind path] is the bytes of the file [path],
   relative to [root], checked as a page refers to it. [within] names [root] in
   errors, and [figures] are the figure directories, relative to [root], whose
   files are named by their digest. *)
let check ~root ~within ~figures (kind : Quill_html.kind) path =
  let is_figure =
    List.exists (fun dir -> String.starts_with ~prefix:(dir ^ "/") path) figures
  in
  let* bytes =
    match read_under ~root (Filename.concat root path) with
    | Ok bytes -> Ok bytes
    | Error Missing when is_figure -> Error (err_not_run path)
    | Error e -> Error (unread ~within path e)
  in
  match kind with
  | Link -> Ok bytes
  | Image when not (Web.is_image path) -> Error err_image
  | Image when is_figure && not (digest_matches path bytes) -> Error err_digest
  | Image -> Ok bytes

let err_stale file =
  strf
    "%s: its cells or outputs changed since its last run; quill run stores \
     them anew"
    file

let rendered r = Result.map_error (fun es -> Notebook.Malformed es) r

(* Pages *)

let islands doc =
  let root = Filename.dirname (Quill_doc.file doc) in
  let figures = [ Quill_html.normalize (Quill_doc.figure_dir doc) ] in
  let read path =
    check ~root ~within:"the notebook's directory" ~figures Link path
  in
  Result.map ignore (rendered (Quill_html.islands ~read doc))

let page doc =
  let file = Quill_doc.file doc in
  let* () =
    if Quill_doc.stale doc then failed "%s" (err_stale file) else Ok ()
  in
  let root = Filename.dirname file in
  let figures = [ Quill_html.normalize (Quill_doc.figure_dir doc) ] in
  let link (d : Quill_html.dest) =
    let* bytes =
      check ~root ~within:"the notebook's directory" ~figures d.kind
        (Quill_html.normalize d.path)
    in
    match d.kind with
    | Image ->
        Ok
          {
            Quill_html.url = Web.data_url d.path bytes;
            width = Quill_html.natural_width d.path bytes;
          }
    | Link -> Ok { Quill_html.url = Web.encode d.path; width = None }
  in
  let read path =
    check ~root ~within:"the notebook's directory" ~figures Link path
  in
  let* p = rendered (Quill_html.render ~read ~link doc) in
  let name = Filename.basename file in
  let html =
    Quill_html.document ~assets:Embedded ~download:name
      ~source:(Web.data_url name (Quill_doc.to_string doc))
      p
  in
  let output = html_path file in
  Notebook.writing_to output @@ fun () ->
  Notebook.write_file output html;
  Ok output

(* Sites *)

let rec mkdir_p dir =
  if not (Sys.file_exists dir) then begin
    mkdir_p (Filename.dirname dir);
    Unix.mkdir dir 0o777
  end

(* [write_at ~dir ?source path bytes] writes [bytes] to [path] under [dir],
   unless that file is [source], the file being copied. *)
let write_at ~dir ?source path bytes =
  let target = Filename.concat dir path in
  let same =
    match source with
    | None -> false
    | Some source -> (
        match (Unix.realpath target, Unix.realpath source) with
        | a, b -> a = b
        | exception Unix.Unix_error _ -> false)
  in
  if not same then begin
    mkdir_p (Filename.dirname target);
    Notebook.write_file target bytes
  end

let err_reserved p =
  strf
    "%s belongs to the site: book.html is the book on one page, and _quill/ \
     holds quill's files"
    p

let err_page p md = strf "%s is the site's page of %s" p md
let book_dir = "the book's directory"

let errors_of results =
  List.concat_map (function Error es -> es | Ok _ -> []) results

let site ~dir index =
  let root = Filename.dirname (Quill_doc.file index) in
  let read file =
    Result.map_error (unread ~within:book_dir file) (read_under ~root file)
  in
  let* b = rendered (Quill_html.book index ~read) in
  let docs = index :: Quill_html.chapters b in
  let* () =
    match List.filter Quill_doc.stale docs with
    | [] -> Ok ()
    | stale ->
        failed "%s"
          (String.concat "\n"
             (List.map (fun d -> err_stale (Quill_doc.file d)) stale))
  in
  (* A page's path from the root. Chapters lie under the index's directory, so
     their normalized paths start with the root's. *)
  let base = Quill_html.normalize root in
  let rel doc =
    let p = Quill_html.normalize (Quill_doc.file doc) in
    if base = "" then p
    else
      String.sub p
        (String.length base + 1)
        (String.length p - String.length base - 1)
  in
  let pages = List.map (fun d -> (rel d, d)) docs in
  let* () =
    match List.find_opt (fun (p, _) -> reserved (html_path p)) pages with
    | Some (p, _) -> failed "%s" (err_reserved p)
    | None -> Ok ()
  in
  let figures =
    List.map
      (fun (p, d) ->
        Quill_html.join (Filename.dirname p) (Quill_doc.figure_dir d))
      pages
  in
  let page_of target =
    List.find_map
      (fun (p, _) -> if html_path p = target then Some p else None)
      pages
  in
  let copies = Hashtbl.create 16 in
  (* [link ~at d] is the URL of [d] on a page whose links are relative to the
     directory [at], and records the file it copies to the same path in the
     site, which must lie inside it and hold no page. *)
  let link ~at (d : Quill_html.dest) =
    let target = Quill_html.join at d.path in
    if d.kind = Link && List.mem_assoc target pages then
      Ok { Quill_html.url = Web.encode (html_path d.path); width = None }
    else if climbs target then Error (unread ~within:book_dir d.path Outside)
    else if reserved target then Error (err_reserved target)
    else
      match page_of target with
      | Some p -> Error (err_page target p)
      | None ->
          let* bytes = check ~root ~within:book_dir ~figures d.kind target in
          Hashtbl.replace copies target bytes;
          let width =
            match d.kind with
            | Image -> Quill_html.natural_width target bytes
            | Link -> None
          in
          Ok { Quill_html.url = Web.encode d.path; width }
  in
  (* [read ~at path] is the bytes of the file an island of a page in the
     directory [at] names, which the page holds. *)
  let read ~at path =
    let target = Quill_html.join at path in
    if climbs target then Error (unread ~within:book_dir path Outside)
    else check ~root ~within:book_dir ~figures Link target
  in
  let render (p, doc) =
    let at = Filename.dirname p in
    Result.map
      (fun page ->
        let up = ups p in
        ( html_path p,
          Quill_html.document
            ~assets:(Shared { dir = up ^ assets })
            ~one_page:(up ^ one_page)
            ~source:(Web.encode (Filename.basename p))
            page ))
      (Quill_html.render ~book:b ~read:(read ~at) ~link:(link ~at) doc)
  in
  let rendered_pages = List.map render pages in
  let* pages_html =
    match errors_of rendered_pages with
    | [] -> Ok (List.filter_map Result.to_option rendered_pages)
    | es -> Error (Notebook.Malformed es)
  in
  let* whole =
    rendered (Quill_html.render_book ~read:(read ~at:"") ~link:(link ~at:"") b)
  in
  let whole =
    Quill_html.document
      ~assets:(Shared { dir = assets })
      ~source:(Web.encode (rel index))
      whole
  in
  Notebook.writing_to dir @@ fun () ->
  mkdir_p dir;
  List.iter (fun (path, html) -> write_at ~dir path html) pages_html;
  List.iter
    (fun (p, doc) ->
      write_at ~dir ~source:(Quill_doc.file doc) p (Quill_doc.to_string doc))
    pages;
  Hashtbl.iter
    (fun path bytes ->
      write_at ~dir ~source:(Filename.concat root path) path bytes)
    copies;
  List.iter
    (fun (path, bytes) -> write_at ~dir (Filename.concat assets path) bytes)
    Quill_html.files;
  write_at ~dir one_page whole;
  Ok (List.length pages_html + 1)
