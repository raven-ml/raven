(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

include Api

(* Figures *)

type id = Common.id
type warning = Common.warning

let pp_warning = Common.pp_warning
let equal = Figure.equal

(* Marks *)

let dot = Marks.dot
let line = Marks.line
let area = Marks.area
let rect = Marks.rect
let rule = Marks.rule
let abline = Marks.abline
let text = Marks.text
let image = Marks.image
let contour = Marks.contour
let isoline = Marks.isoline

(* Views *)

module View = View

(* Composing *)

type sharing = Figure.sharing
type side = Figure.side
type corner = Figure.corner
type inside = Figure.inside

let layer = Figure.layer
let grid = Figure.grid
let span = Figure.span
let share = Figure.share
let title = Figure.title
let title' = Figure.title'
let coord = Figure.coord
let clip = Figure.clip
let name = Figure.name
let bind = Figure.bind
let axis = Figure.axis
let axis' = Figure.axis'
let frame = Figure.frame
let legend = Figure.legend
let legend' = Figure.legend'

(* Sizes *)

module Size = Size

(* Stages *)

module Resolved = Resolved
module Layout = Layout
module Drawing = Draw

let resolve = Resolved.resolve
let layout = Layout.layout
let draw = Draw.draw

let render ?view ?theme ~density size f =
  draw ~density (layout ?theme size (resolve ?view f))

(* Output *)

let default_size = Size.figure 360. 240.
let default_density = 2.

(* [replace file data] writes [data] beside [file] and renames it over [file],
   so a save that fails leaves the old file and nothing beside it. Its
   [Sys_error] names [file]. *)
let replace file data =
  try
    let tmp, oc =
      Filename.open_temp_file ~mode:[ Open_binary ] ~perms:0o666
        ~temp_dir:(Filename.dirname file)
        ("." ^ Filename.basename file ^ ".")
        ".tmp"
    in
    try
      Fun.protect
        ~finally:(fun () -> close_out_noerr oc)
        (fun () ->
          output_string oc data;
          close_out oc);
      Sys.rename tmp file
    with e ->
      (try Sys.remove tmp with Sys_error _ -> ());
      raise e
  with Sys_error m -> raise (Sys_error (file ^ ": " ^ m))

let save ?(warn = Format.eprintf "%a@." pp_warning) ?view ?theme
    ?(size = default_size) ?(density = default_density) file f =
  let write =
    match String.lowercase_ascii (Filename.extension file) with
    | ".png" -> Hugin_vg_raster.png ~density
    | ".svg" -> fun r -> Hugin_vg_svg.render r
    | ".pdf" -> Hugin_vg_pdf.render
    | ext ->
        Common.err "save" "%S: the extension %S is not .png, .svg or .pdf" file
          ext
  in
  let d = render ?view ?theme ~density size f in
  List.iter warn (Drawing.warnings d);
  let data = write (Drawing.renderable d) in
  replace file data

(* Summaries *)

(* [summary l warnings] names the figure laid out as [l] by its outermost title,
   the last of the root's, else by the kinds of its marks in the order they
   first appear, as [Figure of line, dot and rect marks]. Titles in a grid's
   cells title its panels. *)
let summary l warnings =
  let root_title (g : Guide.t) =
    match g.spec.kind with
    | Title { text; _ } when Nx.Ptree.Path.equal g.spec.id Nx.Ptree.Path.root ->
        Some (String.concat " " (Text.lines text))
    | Title _ | Axis _ | Legend _ | Frame -> None
  in
  let title =
    List.filter_map root_title (Layout.guides l)
    |> List.rev
    |> List.find_opt (fun s -> String.trim s <> "")
  in
  let kinds =
    List.concat_map
      (fun (_, (c : Resolved.cell)) ->
        List.map (fun (o : Arrange.occ) -> o.mark.kind) c.content.occs)
      (Layout.resolved l).cells
    |> List.fold_left (fun ks k -> if List.mem k ks then ks else k :: ks) []
  in
  let name =
    match (title, kinds) with
    | Some s, _ -> s
    | None, [] -> "Figure"
    | None, [ k ] -> Printf.sprintf "Figure of %s marks" k
    | None, last :: ks ->
        let ks = String.concat ", " (List.rev ks) in
        Printf.sprintf "Figure of %s and %s marks" ks last
  in
  match warnings with
  | 0 -> name
  | 1 -> name ^ " (1 warning)"
  | n -> Printf.sprintf "%s (%d warnings)" name n

(* The header of an SVG display tag in Quill's display protocol: the line
   [quill.display], the MIME type's line and the display id's line. The document
   follows. *)
let svg_display id = "quill.display\nimage/svg+xml\n" ^ id ^ "\n"

(* The width of a prose column of about 66 characters of running text in IBM
   Plex Sans at 16 px: 496 px, 31 rem, which is 372 points at 3/4 point a CSS
   pixel. *)
let prose_width = 496. *. 0.75

(* At the prose width, the aspect of [default_size]. *)
let page_size = Size.figure prose_width (prose_width *. 2. /. 3.)

(* The drawing of [r] at [size] in [Theme.default], and its summary. *)
let summarized size r =
  let l = layout ~theme:Theme.default size r in
  let d = draw ~density:default_density l in
  (d, summary l (List.length (Drawing.warnings d)))

let pp_summary ppf f =
  Format.pp_print_string ppf (snd (summarized page_size (resolve f)))

let pp_with ?(id = "") ?(size = page_size) () =
  if String.contains id '\n' then
    Common.err "pp_with" "the display id %S holds a newline" id;
  fun ppf f ->
    let r = resolve f in
    let light, summary = summarized size r in
    let dark =
      draw ~density:default_density (layout ~theme:Theme.dark size r)
    in
    let lr = Drawing.renderable light in
    (* A mark that reads its theme may draw the schemes apart; the light one
       then displays alone. *)
    let svg =
      match Hugin_vg_svg.render ~dark:(Drawing.renderable dark) lr with
      | svg -> svg
      | exception Invalid_argument _ -> Hugin_vg_svg.render lr
    in
    Format.pp_open_stag ppf (Format.String_tag (svg_display id ^ svg));
    Format.pp_print_string ppf summary;
    Format.pp_close_stag ppf ()

let pp ppf f = pp_with () ppf f
