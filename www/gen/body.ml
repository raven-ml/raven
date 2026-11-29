(* The repository's Markdown, the docs and the posts, read and rendered by
   quill: Quill_doc reads it, refusing what quill refuses, and Quill_html
   renders it, highlighting OCaml as quill's pages do.

   A document's first heading is its title and the paragraph right after it its
   lead; neither is in the body.

   A link to a file of the repository goes where the file is on the site, or to
   the file on GitHub when the site doesn't show it. A link to a file that
   doesn't exist is an error at the link. *)

let ( / ) = Filename.concat

type env = {
  root : string;  (** The repository. *)
  site : string -> string option;
      (** A file's URL on the site, by its path in the repository. *)
}

type t = {
  title : string;
  title_html : string;
  title_id : string;
  lead : string option;  (** HTML, without its <p>. *)
  summary : string;  (** The lead as text, or else the title. *)
  body : string;
  contents : (string * string) list;
      (** The second-level headings: id, HTML. *)
  ids : string list;  (** Every heading's id. *)
  anchors : (string * string) list;
      (** Links into a page of the site: its file, the id. *)
}

(* The natural width of the image at [path], a file of the repository, so that a
   page keeps it legible on a phone. *)
let width env (d : Quill_html.dest) path =
  let file = env.root / path in
  if d.kind <> Image || (not (Sys.file_exists file)) || Sys.is_directory file
  then None
  else Quill_html.natural_width path (Repo.read file)

(* [d], a destination in the document [file], on the site. *)
let resolve env ~file ~anchors (d : Quill_html.dest) =
  let target = Quill_html.join (Filename.dirname file) d.path in
  let github kind = Printf.sprintf "%s/%s/main/%s" Html.github kind target in
  match env.site target with
  | Some url ->
      Option.iter (fun f -> anchors := (target, f) :: !anchors) d.fragment;
      Ok { Quill_html.url; width = width env d target }
  | None when Sys.file_exists (env.root / target) ->
      let kind =
        if Sys.is_directory (env.root / target) then "tree" else "blob"
      in
      Ok { url = github kind; width = None }
  | None -> Error (Printf.sprintf "A link to %s, which doesn't exist" d.path)

let heading_ids doc =
  let block _ ids = function
    | Cmarkit.Block.Heading (h, _) -> (
        match Cmarkit.Block.Heading.id h with
        | Some (`Id id | `Auto id) -> Cmarkit.Folder.ret (id :: ids)
        | None -> Cmarkit.Folder.default)
    | _ -> Cmarkit.Folder.default
  in
  (* A cell's code holds no heading. *)
  let block_ext_default _ ids _ = ids in
  List.rev
    (Cmarkit.Folder.fold_doc
       (Cmarkit.Folder.make ~block ~block_ext_default ())
       [] doc)

(* Slots: a fence whose info string is [slot] holds one of www's slots
   (gen/slots.ml), NAME ARGS. Markdown takes [excerpt FILE NAME], FILE a path in
   the repository: the fence, at top level, becomes an OCaml fence of the
   definition NAME in FILE. The fences, last first. *)
let slot_fences doc =
  let block _ acc = function
    | Cmarkit.Block.Code_block (cb, meta) -> (
        match Cmarkit.Block.Code_block.info_string cb with
        | Some (info, _)
          when Option.map fst
                 (Cmarkit.Block.Code_block.language_of_info_string info)
               = Some "slot" ->
            Cmarkit.Folder.ret ((cb, meta) :: acc)
        | _ -> Cmarkit.Folder.default)
    | _ -> Cmarkit.Folder.default
  in
  let block_ext_default _ acc _ = acc in
  Cmarkit.Folder.fold_doc
    (Cmarkit.Folder.make ~block ~block_ext_default ())
    [] doc

(* [code] in a fence longer than any run of backticks in it. *)
let fence lang code =
  let longest = ref 0 and run = ref 0 in
  String.iter
    (fun c ->
      run := if c = '`' then !run + 1 else 0;
      longest := max !longest !run)
    code;
  let f = String.make (max 3 (!longest + 1)) '`' in
  Printf.sprintf "%s%s\n%s\n%s" f lang code f

(* [excerpt root file name] is the definition [name] in [file], a path in the
   repository [root]. *)
let excerpt root file name =
  let path = Quill_html.normalize file in
  let outside =
    (not (Filename.is_relative file))
    || path = ".."
    || String.starts_with ~prefix:"../" path
  in
  if outside then Error (Printf.sprintf "%s lies outside the repository" file)
  else
    match Repo.definition (root / path) name with
    | code -> Ok code
    | exception (Sys_error e | Failure e) -> Error e

let fill_slot root (cb, meta) =
  let loc = Quill_doc.loc_of_meta meta in
  let words =
    List.concat_map
      (fun (l, _) -> String.split_on_char ' ' l)
      (Cmarkit.Block.Code_block.code cb)
  in
  let error message = Error { Quill_doc.loc; message } in
  match List.filter (( <> ) "") words with
  | [ "excerpt"; file; name ] when loc.first = 0 -> (
      match excerpt root file name with
      | Ok code -> Ok (fence "ocaml" code)
      | Error e ->
          error (Printf.sprintf "the slot excerpt %s %s: %s" file name e))
  | _ -> error "a slot fence stands at top level and holds excerpt FILE NAME"

(* [text] with the slot fences [slots], last first, filled. *)
let fill_slots root text slots =
  let splice (text, errors) ((_, meta) as slot) =
    let l = Cmarkit.Meta.textloc meta in
    let first = Cmarkit.Textloc.first_byte l
    and last = Cmarkit.Textloc.last_byte l in
    match fill_slot root slot with
    | Ok code ->
        ( String.sub text 0 first ^ code
          ^ String.sub text (last + 1) (String.length text - last - 1),
          errors )
    | Error e -> (text, e :: errors)
  in
  match List.fold_left splice (text, []) slots with
  | text, [] -> Ok text
  | _, errors -> Error errors

(* [parse env file] is the document at [file], its slots filled. *)
let parse env file =
  let text = Repo.read (env.root / file) in
  Result.bind (Quill_doc.of_string ~file text) (fun doc ->
      match slot_fences (Quill_doc.doc doc) with
      | [] -> Ok doc
      | slots ->
          Result.bind
            (fill_slots env.root text slots)
            (Quill_doc.of_string ~file))

(* [render env file] is the document at [file], a path in the repository, or
   what quill refuses in it. *)
let render env file =
  let anchors = ref [] in
  let page =
    Result.bind (parse env file) (fun doc ->
        Result.map
          (fun p -> (doc, p))
          (Quill_html.render ~link:(resolve env ~file ~anchors) doc))
  in
  Result.map
    (fun (doc, (p : Quill_html.page)) ->
      {
        title = p.title;
        title_html = p.title_html;
        title_id = p.anchor;
        lead = p.lede;
        summary = p.description;
        body = p.body;
        contents =
          List.filter_map
            (fun (h : Quill_html.heading) ->
              if h.level = 2 then Some (h.anchor, h.html) else None)
            p.contents;
        ids = heading_ids (Quill_doc.doc doc);
        anchors = List.rev !anchors;
      })
    page
