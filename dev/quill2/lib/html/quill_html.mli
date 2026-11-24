(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Notebooks as HTML pages.

    {!render} turns a notebook into the parts of a page, and {!document} puts
    them in a complete HTML document with quill's stylesheet and fonts. A site
    with its own layout takes the parts and leaves {!document} out.

    {b What a page shows.} The notebook's first block is its [#] heading, the
    page's title; the paragraph after it, if any, is its lede. Neither is in the
    body. Each cell is one element [data-cell="n"], [n] its index in
    {!Quill_doc.cells}, holding its code, highlighted by {!highlight}, then one
    element holding its stored outputs: text in a box that scrolls sideways,
    figures as images with their stored alternative text, and a [.fails] cell's
    error marked as one. A [.hide] cell's source is in a [<template data-cell>]
    in place of its code. A captioned figure is a [<figure>] with its caption,
    its anchor the cell's [#id]. A blockquote whose first line is [[!NOTE]],
    [[!TIP]], [[!IMPORTANT]], [[!WARNING]] or [[!CAUTION]] is an alert of that
    kind, as on GitHub. Headings carry the anchors {!Quill_doc.doc} gives them.
    Footnotes follow the paragraph that cites them.

    {b Links.} The page passes each relative destination of a link or an image,
    figures included, to the [link] function its caller gives: the caller
    decides where the file is on its site, or inlines it. A destination with a
    scheme, or starting with [/], is kept as it is.

    {b Rejected.} A notebook that does not start with a [#] heading, blank lines
    and comments aside; an image whose destination has a scheme, since a page
    loads nothing from another host; and math, inline or displayed, until pages
    render it. *)

(** {1:highlighting Highlighting} *)

val highlight : string -> string
(** [highlight s] is the OCaml source [s] as HTML: each token of the manual's
    lexical conventions that pages colour is a [<span>] whose class names its
    kind, and the rest is escaped text. The text of the result is [s], byte for
    byte, whether [s] lexes or not. *)

(** {1:books Books} *)

type book
(** The type for books: an index and the chapters it lists, numbered. *)

val book :
  Quill_doc.t ->
  read:(string -> (string, string) result) ->
  (book, Quill_doc.error list) result
(** [book index ~read] is the book that [index] lists. A chapter is
    [Quill_doc.of_string ~file (read file)], [file] the link's destination,
    percent-decoded, joined to the directory of the index's {!Quill_doc.file}.

    An index holds no cell, only headings, paragraphs, and lists each of whose
    items is a single link to a [.md] file in the index's directory or below it,
    its directories separated by [/]. An ordered list's items are the numbered
    chapters, counted through the index; an unordered list's are unnumbered. A
    [##] heading starts a part. In a numbered chapter, [##] and [###] headings
    are numbered sections ([3.2], [3.2.1]), except a [###] before the chapter's
    first [##], and captioned figures are numbered figures ([Figure 3.4]).

    A link whose text is [§] reads, on a page of the book, as its target's
    number: [§3.2] for a section, [Chapter 3] for a chapter, [Figure 3.4] for a
    figure. A [§] link to an unnumbered target, or outside a book, is an error.

    [Error] lists, in file order: what is wrong with the index; an [Error msg]
    of [read], at the link; each chapter's parse errors; and each link between
    pages of the book whose fragment names no anchor of its target. *)

val chapters : book -> Quill_doc.t list
(** [chapters b] is the chapters of [b], in the index's order. *)

(** {1:pages Pages} *)

type kind = Link | Image  (** Figures are images. *)

type dest = { kind : kind; path : string; fragment : string option }
(** The type for relative destinations. [path] is percent-decoded and relative
    to the directory of {!Quill_doc.file}, so a figure's is its
    {!Quill_doc.figure_path}; [fragment] is percent-decoded, without its [#]. *)

type nav = { href : string; title : string }
(** The type for links to a neighbouring page of a book: [href] as [link] gave
    it for the neighbour's file, and its title as text. *)

(** The type for marks on a cell's outputs. A page that shows outputs a run of
    the notebook would not store, as a live page does, marks them; an unmarked
    output is one a run stores. *)
type mark =
  | Running  (** The cell is running: its outputs so far. *)
  | Queued  (** The run in progress has yet to reach the cell. *)
  | Stale of string
      (** The outputs came from other code or values than the cell's and the
          cells' above it, as the string says when it is not empty, such as
          [cell 3 changed]. *)
  | Blocked of string
      (** The cell named, such as [cell 4], failed above it, so the cell has not
          run. *)
  | Off_file of string
      (** The outputs came from a state that a run of the file does not make, as
          the string says, such as a cell above that was stopped. *)
  | Stopped
      (** A Stop ended the cell: its outputs are those it made until then. *)

(** The type for the controls of inputs. *)
type control =
  | Range of { min : string; max : string; step : string }
      (** A slider between two numbers, by steps of [step], a number or [any].
      *)
  | Checkbox  (** A checkbox, checked when the value is [true]. *)
  | Menu of string list  (** A menu of these choices, in this order. *)
  | Field  (** A text field. *)

type input = {
  label : string;
  control : control;
  value : string;
  default : string;  (** The value a run of the file reads. *)
  note : string option;  (** Text shown beside the control. *)
}
(** The type for an input a cell read, which a live page shows as a control
    holding [value]. *)

type page = {
  title : string;  (** The title, as text, without a number. *)
  anchor : string;  (** The title's anchor: the top of the page. *)
  number : string option;  (** A numbered chapter's number, such as [3]. *)
  lede : string option;  (** The lede, as HTML without its [<p>]. *)
  description : string;
      (** The lede as text, or else the title: a [<meta name="description">]. *)
  body : string;  (** HTML: the notebook after its title and lede. *)
  cells : string list;
      (** The element of each cell, in order, as [body] holds it, so that a live
          page can replace one cell's element. *)
  contents : (string * string) list;
      (** The [##] headings, in order: each anchor and its text as HTML, with
          its number in a numbered chapter. The text holds no link, so a site
          may make each entry one: a link reads as its text, a [§] link as its
          target's number, an image as its alternative text, and footnote
          references are left out. *)
  previous : nav option;
  next : nav option;
      (** In a book, the pages before and after: the index comes before the
          first chapter, and nothing after the last. Outside a book, both are
          [None]. *)
}
(** The type for the parts of a page. *)

val render :
  ?book:book ->
  ?marks:(int * mark) list ->
  ?inputs:(int * input list) list ->
  ?times:(int * float) list ->
  ?actions:bool ->
  link:(dest -> (string, string) result) ->
  Quill_doc.t ->
  (page, Quill_doc.error list) result
(** [render ?book ?marks ?inputs ?times ?actions ~link t] is the page of [t].
    [inputs] gives the inputs of cells by their index; the outputs of such a
    cell start with an element of class [input] for each, whose [data-input] is
    the input's label, holding a [<label>] of the label and the control, a Reset
    button whose [data-default] is the default, and the note in a [<small>].
    [marks] gives the marks of cells by their index, and [times] how long their
    runs took, in seconds; a marked cell's element has [data-mark] set to
    [running], [queued], [stale], [blocked], [off-file] or [stopped]. A cell
    with a mark or a time shows them, before its inputs, in a paragraph of class
    [state]: the mark's label in a [<strong>], such as [Stale], then its reason
    in a [<span>] of class [why], as [Stale cell 3 changed] and
    [Blocked by cell 4] read, then the time in a [<span>] of class [time]. A
    cell whose mark is the cell above's gives the reason also as the label's
    [title], and its [why] has the class [hidden], for screen readers alone.
    With [actions], [false] by default, each cell is a [group] named [Cell n]
    and its code no tab stop; its [state] paragraph is always there and ends
    with a [<span>] of class [tools], holding [Cell n] and the buttons of class
    [run] and [delete]; and the cell ends with an element of class [insert]
    holding a button of class [add]. A page without cells ends with such an
    element. [link d] is the URL of [d.path], percent-encoded, and the page
    appends [#] and [d.fragment] percent-encoded again; [Error msg] is an error
    at the destination. A fragment alone, [#a], must name an anchor of [t];
    [book] checks those between its pages. The index's page shows its lists as
    the table of contents, each ordered item with its chapter's number.

    [t]'s stored outputs are shown as they are: a caller that refuses a stale
    notebook checks {!Quill_doc.stale}.

    Raises [Invalid_argument] if [book] is given and [Quill_doc.file t] names
    neither the index nor a chapter, paths compared without their [.] segments
    and with each [..] segment removing the one before it. *)

(** {1:documents Documents} *)

type assets =
  | Embedded
      (** quill's stylesheet and fonts are in the document, which is one file
          when [link] gave only [data:] URLs. *)
  | Shared of { dir : string }
      (** In the {!files}, under [dir], relative to the document: such as
          [../../_quill]. *)

val document :
  ?lang:string ->
  ?script:string ->
  assets:assets ->
  source:string ->
  page ->
  string
(** [document ?lang ?script ~assets ~source p] is a complete HTML document for
    [p]: its title, lede and body in a column, the previous and next pages, and
    a Source link to [source]. [lang] is its language, a BCP 47 tag such as
    [en]; without it, the document declares none. Its Content Security Policy
    allows nothing from another host. Without [script] it runs no script; with
    it, it loads the script at the URL [script], deferred, and its policy allows
    scripts and connections from the document's own origin only. Its colours
    follow the reader's light or dark preference, light without one; a
    [@media print] sheet prints it on white. *)

val files : (string * string) list
(** [files] is [quill.css] and the fonts it loads beside it: each path relative
    to the directory of [Shared], and the file's bytes. A site with its own
    layout loads [quill.css] for pages to look as quill's. *)
