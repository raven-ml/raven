(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Notebooks as HTML pages.

    {!render} turns a notebook into the parts of a page, and {!val-document}
    puts them in a complete HTML document with quill's stylesheet and fonts. A
    site with its own layout takes the parts and leaves {!val-document} out.

    {b What a page shows.} The notebook's first block is its [#] heading, the
    page's title; the paragraph after it, if any, is its lede. Neither is in the
    body. Each cell is one element [data-cell="n"], [n] its index in
    {!Quill_doc.val-cells}, holding its code, highlighted by {!highlight}, then
    one element holding its stored outputs: figures as images with their stored
    alternative text, each in a [<div class="frame">], a [.fails] cell's error
    marked as one, and text. A text of up to three lines is a
    [<pre class="result">], shown under the code without a box; a longer one is
    a [<pre class="output">] in a box that scrolls sideways and, past fifteen
    lines, down. Each text is a tab stop, so that keys scroll it. A text of [n]
    lines, more than fifteen, is followed by a [<pre class="output excerpt">] of
    its first fifteen lines, hidden on screen and from screen readers, then by
    [<p class="lines" data-more="m">n lines</p>], [m] the lines past the
    fifteenth: printed, the excerpt replaces the box, and the note says how many
    more lines the notebook holds. On a touch screen, the box scrolls down only
    once tapped, so that a swipe across it scrolls the page. A [.hide] cell's
    source is in a [<template data-cell>] in place of its code.

    {b Figures.} A cell with an [#id] or a caption shows its figures together in
    one [<figure>], at the place of the first, its anchor the cell's [#id] and
    its caption after the images. An image alone in its paragraph whose link has
    a title, [![alt](bowl.svg "The loss bowl")], is an {e authored figure}: a
    [<figure>] holding the image, its title the caption. Each captioned figure,
    of a cell or authored, is numbered in the page's order: [Figure 2] on a page
    alone, and [Figure 3.2] in the third numbered chapter of a book. In a book,
    a page that is not a numbered chapter numbers no figure, as it numbers no
    section, so that a number names one figure in the whole book.

    {b Figure groups.} The figures of a [.states] cell, two or more whose alt
    texts are their titles, none twice, are a group: a [<figure class="states">]
    whose images follow a [<div class="switch">], a radio group of buttons, one
    per image in order, each named by its image's title and checked when its
    image shows. The first is checked, the group's one tab stop, and its image
    has the class [shown]. With {!script}, the page shows only the [shown]
    image, and a radio chosen, by a click or by the arrow keys, shows its own;
    without script, and in print, every image shows. Other figures of a
    [.states] cell, as a live page shows before the cell runs again, are one
    figure.

    {b Islands.} An island, a {!Quill_doc.island}, runs in a frame whose
    document holds, in a [<meta>], the policy of {!island_policy} but for its
    sandbox and framing, so that a frame reaches no file of the page's
    directory; quill's colour tokens for both schemes, with the system's faces,
    since the frame loads no font; its cell's data, the JSON texts in display
    order as one array in a [<script type="application/json">], each [<], U+2028
    and U+2029 written [\u003c], [\u2028] and [\u2029]; quill's helper script,
    which gives the island [quill.data()] and [quill.ready]; then the island's
    HTML, each script with a [src] holding its file's text in its place. The
    helper reports the frame's height to the page once the island's scripts, and
    what they ran on [quill.ready], raised nothing and did nothing the frame's
    policy blocks. On a static page, the frame is an
    [<iframe class="island" sandbox="allow-scripts" srcdoc="…">] in the
    [<figure>] of its cell, of class [with-island], after the frame of its
    still, the cell's figure. It stays hidden over the still until {!script}
    hears its first height, then takes the still's place, and gives it back if
    the island raises an error later; without script and in print, the still
    shows. The island's source follows its cell as a block of HTML code, unless
    the island has [.hide]. With [actions], the island is a
    [<div class="island">] whose [data-island-cell] is its cell's index, holding
    its source and a button of class [run-island]; the cell's element has a
    [data-island], its {!field-digest}, so that it changes when the frame does;
    and the cell's figure stays.

    {b Alerts.} A blockquote whose first line is [[!NOTE]], [[!TIP]],
    [[!IMPORTANT]], [[!WARNING]] or [[!CAUTION]] is an alert of that kind, as on
    GitHub. Its title is the kind's name, followed, when its first sentence is
    strong emphasis, by that text, which leaves the paragraph. The strong
    emphasis starts the first paragraph and either ends with [.], [!] or [?] or
    is the whole paragraph: [**Never** run this.] has no title.

    {b Math.} Inline math, [$`…`$], and displayed math, a [math] fence, are
    MathML, as {!Quill_math.to_mathml} writes it, drawn in quill's math font.
    Inline math shows its {!Quill_math.formula.pieces}, so that a line breaks
    between them. They are [aria-hidden], after the whole formula in a
    [<math class="whole">], which only assistive technology reads. The last
    element and the text that touches it after, up to a space, are in a
    [<span class="glue">], which keeps them on one line. A displayed equation is
    a [<div class="equation">] holding its [<math>] in a
    [<div class="formula">]; a labelled one, [```math {#eq-x}], has the label's
    anchor and is numbered as captioned figures are, its number in a
    [<span class="eq-number">] after the formula: [(2)] on a page alone, [(3.2)]
    in the third numbered chapter. A displayed formula scrolls only across, and
    its box holds all of its ink. A formula, or an inline piece, that may be
    wider than the narrowest column by its estimated width is a tab stop, so
    that keys scroll it: an inline one scrolls in a [<span class="scroll">],
    which the whole formula names.

    Headings carry the anchors {!Quill_doc.doc} gives them. Footnotes follow the
    paragraph that cites them.

    {b Links.} The page passes each relative destination of a link or an image,
    figures included, to the [link] function its caller gives: the caller
    decides where the file is on its site, or inlines it. A destination with a
    scheme, or starting with [/], is kept as it is.

    {b References.} A link whose text is [§] reads as its target's number. To a
    captioned figure of a cell, named by the cell's [#id], it reads [Figure 2]
    on any page, and to a labelled equation [Equation 2]; in a book it reaches
    the targets {!type-book} lists.

    {b Rejected.} A notebook that does not start with a [#] heading, blank lines
    and comments aside; an image whose destination has a scheme, since a page
    loads nothing from another host; a [§] link to anything else; a formula that
    {!Quill_math.to_mathml} rejects, at the line and columns its error names;
    and an island whose files cannot be its frame's, at its fence: a data file
    that cannot be read or does not digest to its name, a script's file that
    cannot be read, is not UTF-8, or holds a NUL byte, [</script] or [<!--] in
    any case, and every island of a page rendered without [read]. *)

(** {1:highlighting Highlighting} *)

val highlight : ?error:int * int -> string -> string
(** [highlight ?error s] is the OCaml source [s] as HTML: each token of the
    manual's lexical conventions that pages colour is a [<span>] whose class
    names its kind, and the rest is escaped text. The text of the result is [s],
    byte for byte, whether [s] lexes or not.

    [error], [(first, last)], names the bytes \[[first];[last]\) of [s] that an
    error points at: they are also in one [<span class="error-at">], the spans
    of the tokens it starts or ends in cut there, so that every byte keeps its
    colour. Bytes past [s] are left out, and an empty range underlines nothing.
*)

(** {1:books Books} *)

type book
(** The type for books: an index and the chapters it lists, numbered. *)

val book :
  Quill_doc.t ->
  read:(string -> (string, string) result) ->
  (book, Quill_doc.error list) result
(** [book index ~read] is the book that [index] lists. A chapter is
    [Quill_doc.of_string ~file (read file)], [file] the link's destination,
    percent-decoded, joined to the directory of the index's
    {!Quill_doc.val-file}.

    An index holds no cell, only headings, paragraphs, and lists each of whose
    items is a single link to a [.md] file in the index's directory or below it,
    its directories separated by [/]. An ordered list's items are the numbered
    chapters, counted through the index; an unordered list's are unnumbered. A
    [##] heading starts a part. In a numbered chapter, [##] and [###] headings
    are numbered sections ([3.2], [3.2.1]), except a [###] before the chapter's
    first [##], and captioned figures and labelled equations are numbered with
    the chapter's number ([Figure 3.4], [(3.4)]).

    A link whose text is [§] reads, on a page of the book, as its target's
    number: [§3.2] for a section, [Chapter 3] for a chapter, [Figure 3.4] for a
    figure, [Equation 3.4] for an equation. A [§] link to a target without a
    number is an error.

    [Error] lists, in file order: what is wrong with the index; an [Error msg]
    of [read], at the link; each chapter's parse errors; and each link between
    pages of the book whose fragment names no anchor of its target. *)

val chapters : book -> Quill_doc.t list
(** [chapters b] is the chapters of [b], in the index's order. *)

val is_index : Quill_doc.t -> bool
(** [is_index t] is [true] when [t] has the shape of an index: it holds no cell,
    at least one list, and besides its title only headings, paragraphs and lists
    each of whose items is a single link to a [.md] file. *)

(** {1:islands Islands} *)

type island = {
  digest : string;
      (** The lowercase hex SHA-256 of {!field-document}, which names it. *)
  document : string;  (** The HTML document of the island's frame. *)
  scripts : string list;
      (** The texts of the document's scripts, in order: quill's helper, then
          the island's, as a policy hashes them. *)
}
(** The type for islands, as their frames show them. *)

val islands :
  read:(string -> (string, string) result) ->
  Quill_doc.t ->
  (island list, Quill_doc.error list) result
(** [islands ~read t] is the islands of [t], in order, as {!render} shows them.
    [read p] is the bytes of the file [p], relative to the directory of
    {!Quill_doc.val-file}, normalized: each data file of an island's cell and
    each script's [src]. [Error] lists the islands whose files cannot be their
    frames', as {!render} rejects them. *)

val island_policy : island -> string
(** [island_policy i] is the Content Security Policy of [i]'s frame served by
    itself, as a header: a sandbox that allows scripts, so that the frame has an
    opaque origin; its {!field-scripts} by their hashes; inline styles; images
    and fonts from [data:] URLs alone; no connection; and framing only by a page
    of its server's origin. *)

(** {1:pages Pages} *)

type kind = Link | Image  (** Figures are images. *)

type dest = { kind : kind; path : string; fragment : string option }
(** The type for relative destinations. [path] is percent-decoded and relative
    to the directory of {!Quill_doc.val-file}, so a figure's is its
    {!Quill_doc.figure_path}; [fragment] is percent-decoded, without its [#]. *)

type resolved = { url : string; width : float option }
(** The type for a destination as the page shows it: its URL, percent-encoded,
    and for an image, the natural width in CSS pixels at which it shows unscaled
    when the caller knows it. An image with a width has
    [style="--natural: Wpx"], shows at that width where its column holds it, and
    keeps at least three quarters of it, scrolling sideways in its frame where
    the column is narrower, so that its text stays legible. Its frame has
    [style="--floor: Fpx"], [F] the widest such floor of its images: in a
    narrower column the frame is cut, and shows it with a faded right edge and
    "scroll →" under it. A frame is a tab stop when [F] exceeds 290, the column
    of a 320 px screen, where it can scroll. *)

val normalize : string -> string
(** [normalize p] is [p] without empty and [.] segments, each [..] removing the
    segment before it: [a/./b/../c] is [a/c]. A relative path keeps the [..]
    that climb above its first segment, [a/../../c] is [../c]; an absolute one
    drops them. *)

val join : string -> string -> string
(** [join dir p] is the path [p] from the directory [dir], {!normalize}d, as
    {!val-book} and {!render} resolve a destination: [join "a/b" "../c"] is
    [a/c]. An absolute [p], or an empty [dir], is [p] normalized. *)

val natural_width : string -> string -> float option
(** [natural_width path bytes] is the width in CSS pixels at which a page shows
    the image [bytes] when nothing scales it, by [path]'s extension: an SVG
    root's [width], in user units or an absolute length such as [pt], at 96
    pixels to the inch, or a PNG's width in pixels at 96 CSS pixels to the inch
    of the positive X density, in pixels per metre, of a pHYs chunk before its
    first IDAT, and one CSS pixel a pixel otherwise. It is [None] for another
    image, for a width that is relative, such as [%] or [em], or missing, and
    for one that is not positive or exceeds 16384 pixels. A [link] function
    gives it as an image's {!field-width}. *)

type nav = { href : string; title : string }
(** The type for links to a neighbouring page of a book: [href] as [link] gave
    it for the neighbour's file, and its title as text. *)

(** The type for marks on a cell's outputs. A page that shows outputs a run of
    the notebook would not store, as a live page does, marks them; an unmarked
    output is one a run stores. Each mark's reason reads as its state, then why:
    [Running], [Queued], [Stale · cell 3 changed], [Blocked by cell 4],
    [Off the file · lr = 0.5 here; the file has 0.001], [Stopped after 12 s]. *)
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

type heading = {
  level : int;  (** 2 or 3. *)
  anchor : string;
  html : string;
      (** The text as HTML, with its number in a numbered chapter. It holds no
          link, so a site may make the entry one: a link reads as its text, a
          [§] link as its target's number, an image as its alternative text,
          math as its TeX, and footnote references are left out. *)
}
(** The type for the headings of a page's outline. *)

type page = {
  title : string;
      (** The title, as text, without a number: math reads as its TeX. *)
  title_html : string;  (** The title as HTML, without a number. *)
  anchor : string;  (** The title's anchor: the top of the page. *)
  number : string option;  (** A numbered chapter's number, such as [3]. *)
  lede : string option;  (** The lede, as HTML without its [<p>]. *)
  description : string;
      (** The lede as text, or else the title: a [<meta name="description">]. *)
  body : string;  (** HTML: the notebook after its title and lede. *)
  math : bool;  (** Whether [body] or [lede] shows math. *)
  controls : bool;
      (** Whether [body] shows code, a figure group or an island, which
          {!script} acts on. *)
  cells : string list;
      (** The element of each cell, in order, as [body] holds it, so that a live
          page can replace one cell's element. *)
  islands : island list;
      (** The page's islands, in order. A site with its own layout allows their
          {!field-scripts} in its page's policy, since a [srcdoc] frame inherits
          it. *)
  prose : string list;
      (** With [actions], the element of each prose block, in order, as [body]
          holds it ({!Quill_doc.val-prose}); the first holds the title and the
          lede. Without, [[]]. *)
  contents : heading list;  (** The [##] and [###] headings, in order. *)
  toc : string option;
      (** In a book, the book's contents as an HTML list: the index, then each
          chapter with its number, under the titles of the parts, each a link as
          [link] gave it. On a page of the book, the page's link has
          [aria-current="page"] and is followed by a list of the page's
          {!field-contents}, each a link to its heading, on a chapter's page;
          the index's headings are its parts. On the book's one page, each
          chapter is followed by its [##] headings. Outside a book, [None]. *)
  previous : nav option;
  next : nav option;
      (** In a book, the pages before and after: the index comes before the
          first chapter, and nothing after the last. Outside a book, and on the
          book's one page, both are [None]. *)
}
(** The type for the parts of a page. *)

val render :
  ?book:book ->
  ?marks:(int * mark) list ->
  ?inputs:(int * input list) list ->
  ?times:(int * float) list ->
  ?errors:(int * (int * int)) list ->
  ?actions:bool ->
  ?read:(string -> (string, string) result) ->
  link:(dest -> (resolved, string) result) ->
  Quill_doc.t ->
  (page, Quill_doc.error list) result
(** [render ?book ?marks ?inputs ?times ?errors ?actions ?read ~link t] is the
    page of [t]. [read] reads the files of islands, as {!val-islands} does.
    [inputs] gives the inputs of cells by their index; the outputs of such a
    cell start with an element of class [input] for each, whose [data-input] is
    the input's label, holding a [<label>] of the label and the control, a Reset
    button whose [data-default] is the default, and the note in a [<small>].

    [marks] gives the marks of cells by their index, and [times] how long their
    runs took, in seconds. A marked cell's element has [data-mark] set to
    [running], [queued], [stale], [blocked], [off-file] or [stopped]; one whose
    cell above has a mark of the same kind continues its range, and has
    [data-joined]. A cell with a mark or a time shows them, before its inputs,
    in a paragraph of class [state]: the mark's reason in a [<span>] of class
    [why] and id [why-n], then the time in a [<span>] of class [time], which a
    stopped cell's reason holds instead. A reason the cell above shows already
    has the class [hidden] as well, for screen readers alone.

    With [actions], [false] by default, each cell is a [group] named [Cell n],
    its code no tab stop, described by its reason and its error, if any; its
    [state] paragraph is always there and ends with a [<span>] of class [tools],
    holding [Cell n] and the buttons of class [run] and [delete]; the head of a
    range that is stale, blocked, off the file or stopped has a button of class
    [to] before them, whose [data-to] is the index of the range's last cell; and
    the cell ends with an element of class [insert] holding a button of class
    [add] and one of class [text]. A page without cells ends with such an
    element, without [text]. [errors] gives, by a cell's index, the bytes of its
    source that its error points at: its code underlines them as {!highlight}
    does, described by its error, whose id is [error-n], and has [data-error]
    set to [first-last]. Each prose block is an element of class [prose],
    [data-prose] its index in {!Quill_doc.val-prose}, a [group] named [Text],
    holding the blocks it renders, then its text in a [<template>]; an empty one
    has [hidden]. The title and the lede are in the first, in a [<header>].

    [link d] is [d.path] as the page shows it, and the page appends [#] and
    [d.fragment] percent-encoded to its URL; [Error msg] is an error at the
    destination. A fragment alone, [#a], must name an anchor of [t]; [book]
    checks those between its pages. The index's page shows its lists as the
    table of contents, each ordered item with its chapter's number.

    [t]'s stored outputs are shown as they are, but for their locations, which
    name a cell's own lines and are shown at the file's lines in [t], as
    {!Quill_doc.place} gives them. A caller that refuses a stale notebook checks
    {!Quill_doc.stale}.

    Raises [Invalid_argument] if [book] is given and [Quill_doc.file t] names
    neither the index nor a chapter, paths compared without their [.] segments
    and with each [..] segment removing the one before it. *)

val render_book :
  ?read:(string -> (string, string) result) ->
  link:(dest -> (resolved, string) result) ->
  book ->
  (page, Quill_doc.error list) result
(** [render_book ?read ~link b] is the whole of [b] on one page, to print, read
    offline and search with the browser. Its title, lede and {!field-toc} are
    the index's, without the index's lists, and its body holds a
    [<nav class="chapters">] that lists the parts and chapters as the contents
    do, shown only in print, then each chapter as its page shows it, in order,
    each in an [<article>]: the chapter's header, its title an [<h2>], then its
    body with each heading one level lower, down to [<h6>]. The article's id [c]
    is the anchor of the chapter's title, made unique in the book as headings'
    anchors are in a page, and each anchor [a] of the chapter is [c/a]. A link
    to a page of the book, or to one of its anchors, points to that article or
    to [c/a]. Each destination given to [link], and each path given to [read],
    is relative to the directory of the index's file. [Error] lists each
    chapter's errors, as {!render} reports them. *)

(** {1:documents Documents}

    quill's fonts are subsets of IBM Plex and of STIX Two Math, distributed
    under the SIL Open Font License 1.1. Each font carries its source's
    copyright, trademark and licence notices in its [name] table, and quill
    installs the licences' text with its documentation as [LICENSE-Plex.txt] and
    [LICENSE-STIX.txt]. A program linked with [quill.html] carries the fonts, so
    a distribution of the program ships those files with it. *)

type assets =
  | Embedded
      (** quill's stylesheet and fonts are in the document, which is one file
          when [link] gave only [data:] URLs. The math font is there only when
          the page shows {!field-math}. *)
  | Shared of { dir : string }
      (** In the {!files}, under [dir], relative to the document: such as
          [../../_quill]. *)

val document :
  ?lang:string ->
  ?script:string ->
  ?one_page:string ->
  ?download:string ->
  assets:assets ->
  source:string ->
  page ->
  string
(** [document ?lang ?script ?one_page ?download ~assets ~source p] is a complete
    HTML document for [p]: its title, lede and body in a column, the previous
    and next pages, and a Source link to [source], which saves the file under
    the name [download] when it is given. The title and lede of a page with
    [prose] are in its body. [lang] is its language, a BCP 47 tag such as [en];
    without it, the document declares none.

    A page with a {!field-toc} carries it in a [<nav id="contents">], followed
    by a link to [one_page] when given, the URL of the book on one page. The
    navigation sits beside the column when the screen holds both, and after it
    otherwise, under a [Contents] heading, a [Contents] link at the top of the
    page leading to it.

    Its Content Security Policy allows nothing from another host. With [script],
    it loads the script at the URL [script], deferred, and its policy allows
    scripts, connections and frames from the document's own origin only: a live
    page's islands are frames its server serves. Without, it allows no
    connection and no frame other than [srcdoc]: a page with {!field-controls}
    or a previous or next page holds {!script} in its head, and its policy
    allows that script and the {!field-scripts} of its {!field-islands} alone,
    by their SHA-256 hashes, each once, in the page's order; any other page runs
    no script. Its colours follow the reader's light or dark preference, light
    without one; a [@media print] sheet prints it on white, without its
    navigation. *)

val script : string
(** [script] is the script of quill's pages, which read whole without it. It
    gives each block of code a button that copies it, and says that it did in a
    polite live region; shows one image of a figure group at a time, as its
    radios choose; sizes an island's frame by the height the frame reports, a
    finite number of pixels above 0 held to at most 4096, and only from the
    frame itself, and shows it in place of its still; and, while the focus is on
    the page itself or on a box that does not scroll sideways, follows the
    [rel="prev"] and [rel="next"] links of the pager on ← and →. Its lines end
    with LF alone, as HTML reads them, so that its hash is the one a browser
    computes. *)

val files : (string * string) list
(** [files] is [quill.css] and the fonts it loads beside it: each path relative
    to the directory of [Shared], and the file's bytes. A site with its own
    layout loads [quill.css] for pages to look as quill's: a page's parts in an
    element of class [quill] take quill's colours, faces and widths, whatever
    custom properties of the same names the site's stylesheet sets on [:root].
    The element's [color-scheme] picks the light or dark colours: the reader's
    preference by default, and [@media screen { .quill { color-scheme: dark } }]
    in the site's stylesheet keeps them dark on screens, print staying light. A
    browser without CSS's [light-dark()] shows the light colours. *)

(**/**)

val sha256 : string -> string
(** [sha256 s] is the SHA-256 digest of [s], 32 bytes. *)

val script_source : string -> string
(** [script_source s] is the source of a Content Security Policy that allows the
    inline script [s]: ['sha256-B'], [B] the base64 of {!sha256}[ s]. *)
