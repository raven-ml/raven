(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Notebooks: Markdown files whose OCaml cells run.

    A notebook is a CommonMark file, read by [Cmarkit] with its extensions
    (tables, strikethrough, task lists, footnotes, math). A table's rows are
    read as GitHub reads them: its second row is its delimiter row when each of
    its cells is a run of [-], with a colon at either end or both and blanks
    around it, as in [| :--- |], and its first row is then its header; every
    other row is data, a row of dashes included. On top of CommonMark, quill
    gives meaning to four constructs and rejects a few others, each with a
    located {!type-error}.

    {b Cells.} A top-level fenced block whose info string is [ocaml] followed by
    attributes in braces, [{.run …}], is a {!type-cell}. The attributes are
    [.run], [.hide], [.fails], [.states], [#id] and [caption="…"], each at most
    once, the id holding only letters, digits, [-] and [_], the caption no
    backtick and no double quote; [.states] needs a caption. Cells' ids and math
    fences' labels are unique, and none is a heading's anchor. [.run] is
    required, and an [ocaml] block without attributes is a listing, shown and
    never run. Any other attribute, attributes on another language, and a cell
    inside a list or a quote are errors. GitHub reads the info string's first
    word, so a cell highlights as OCaml there.

    {b Regions.} The blocks after a cell, each after a blank line, while each is
    an [output] fence, an [error] fence, a paragraph holding one image whose
    destination is in the notebook's figure directory, or one holding a link
    there, form the cell's {!type-region}. Runs write regions; every other byte
    is the author's. An [output] or [error] fence, or an image of or a link to
    the figure directory, outside a region is an error, and so are an empty
    [output] or [error] fence and an [error] fence that is not its region's last
    block. The figures of [NAME.md] are the files [NAME.figures/HEX.svg] and
    [NAME.figures/HEX.png], and its data the files [NAME.figures/HEX.json],
    [HEX] the lowercase hex [Digest.BLAKE128] of the file's bytes. A region
    holds data as a paragraph of the link [[data](NAME.figures/HEX.json)]. An
    image's or a link's destination is that path with each byte of [NAME]
    outside [A-Za-z0-9-._~] percent-encoded.

    {b Islands.} A top-level fenced block whose info string is [html {.island}]
    or [html {.island .hide}] is an {!island}: HTML that a page runs in a
    sandboxed frame. It stands directly after a captioned cell and its region,
    blank lines aside, one to a cell. Its HTML is read as a browser reads it,
    far enough to find each script's text and [src] and each attribute's name.
    These are errors, at their line: an attribute whose name starts with [on],
    an inline handler, which the page's policy would not run; a [src] that is
    not a relative path of letters, digits, [-], [_], [.], [~] and [/], not
    starting with [/]; a script with a [src] and text of its own; a script whose
    text holds [<!--], which HTML reads apart; a tag, comment or element left
    open; and a [<plaintext>]. GitHub shows an island as a block of HTML code.

    {b Math.} Inline math is written [$`…`$] and displayed math is a [math]
    fence, whose info string may add a label, [```math {#eq-x}], the equation's
    anchor as a cell's [#id] is the figure's. GitHub also draws math between
    bare dollars, but applies Markdown's backslash escapes inside it, so that
    [\{] and a double backslash each lose a backslash there. In a paragraph, a
    heading or a table cell, these are errors:
    - a run of one or two [$] followed by a character other than a space, a tab
      or a line break, up to the next run of [$] that such a character precedes,
      as in [$x$], [$$x$], [$x$$] and [$5-$10];
    - a run of two [$] followed by a line break, up to the next run of [$].

    A [$] escaped as [\$]; in a code span, in [$`…`$], in a link's or an image's
    destination or title, in an autolink or in raw HTML; and a run of three or
    more, are text and open nothing, as is every [$] those rules leave:
    [$5 and $10] and [$$ x $$] are text.

    {b Anchors.} A heading's anchor is GitHub's: its text in lowercase, without
    the characters other than letters, marks, numbers, spaces, [-] and [_], each
    space then a [-], so [z = ±1] is [z--1]; the [n]th repeat of an anchor [a]
    is [a-n]. Letters, marks, numbers and lowercase are Unicode 15.1's.

    {b The stamp.} The last line of a notebook that ran, blank lines aside, is
    [<!-- quill HEX -->], [HEX] the hex [Digest.BLAKE128] of every cell's info
    string and source and every region's bytes, in order. A notebook is {!stale}
    when it has cells and its stamp is missing or does not digest them: any edit
    to a cell or a region makes it stale, and {!with_regions} makes it current.

    {b Rejected.} Raw HTML other than comments, which render nothing; a comment
    that starts [<!-- quill:], [<!-- /quill:] or [<!-- out:], a marker of
    quill's beta format, whose outputs would otherwise stay behind as the
    author's text; links and images whose {!scheme} is not [http], [https] or
    [mailto], or whose destination, its character references decoded, holds a
    space or an ASCII control character, some of which a browser strips to read
    another URL; a fence left open at the end of the file, which would swallow
    the rest; a line holding only [:::], reserved for containers; and a stamp
    before the last line, which would otherwise stay behind as the author's
    text.

    {b Round trip.} A document keeps the bytes it was read from. {!with_regions}
    changes it by splicing new bytes into regions and the stamp, and
    {!with_source} into one cell's source, and {!with_prose} into the text
    between two cells; {!with_cell_below}, {!with_cell_above},
    {!with_cell_bytes} and {!without_cell} add and remove a cell's bytes.
    Nothing renders Markdown back, so a run never touches the author's bytes. *)

(** {1:locations Locations and errors} *)

type loc = {
  file : string;
  first_line : int;
  first : int;
  last_line : int;
  last : int;
}
(** The type for locations: from byte column [first] of line [first_line] to the
    byte before column [last] of line [last_line]. Lines count from 1 and
    columns from 0. *)

val loc_of_meta : Cmarkit.Meta.t -> loc
(** [loc_of_meta m] is the location of the node of a {!doc} tree whose meta is
    [m]. *)

val pp_loc : Format.formatter -> loc -> unit
(** [pp_loc] prints a location as the compiler does:
    [File "x.md", line 3, characters 0-3], or [lines 3-5, characters 0-3] when
    the location spans lines. *)

type error = { loc : loc; message : string }
(** The type for errors in a notebook. [message] is one sentence, without a
    final period. *)

val pp_error : Format.formatter -> error -> unit
(** [pp_error] prints an error as the compiler does: the location, a colon, a
    newline, then [Error: ] and the message. *)

(** {1:regions Regions} *)

type format = Svg | Png  (** The formats of figures. *)

type figure = { digest : Digest.BLAKE128.t; format : format; alt : string }
(** The type for figures. [digest] is the digest of the figure file's bytes and
    [alt] the image's alternative text, on one line. *)

type text = private string
(** The type for stored text. It is what a terminal shows: [\r\n] is a newline,
    [\r] returns to the start of the line and later characters overwrite its
    characters, and tabs stay. Other control bytes and bytes of invalid UTF-8
    are written as [\xNN], [NN] in uppercase hex. Stored text is not empty and
    ends with a newline. *)

val text : string -> text option
(** [text s] is [s] in stored form, or [None] when that is empty. [text] is
    idempotent on stored text. *)

type output =
  | Text of text  (** Text the cell printed. *)
  | Figure of figure  (** A figure the cell drew. *)
  | Data of Digest.BLAKE128.t
      (** A JSON text the cell displayed with [Quill.data], by the digest of its
          file's bytes. *)

type region = { outputs : output list; error : text option }
(** The type for regions. [outputs] are in the order the cell produced them.
    [error] is the text of the [error] fence, which holds the failure of a
    [.fails] cell. A [.fails] cell without an [error] fence, and an [error]
    fence after a cell without [.fails], both parse: an author's edit leaves
    them, and the next run replaces the region. *)

(** {1:cells Cells} *)

type cell = {
  loc : loc;  (** The opening fence. The source starts on the next line. *)
  source : string;  (** The cell's text, each line ending with a newline. *)
  fails : bool;  (** [.fails]: the cell must fail. *)
  hide : bool;  (** [.hide]: pages omit the cell's code. *)
  states : bool;
      (** [.states]: the cell's figures are a group of which a page shows one at
          a time, the reader choosing it by its title, its display's text. The
          titles share a row of buttons above the figure, so each names the
          value that varies, briefly: [lr = 0.5], not
          [learning rate 0.5, after sixty steps]. *)
  id : string option;
      (** [#id]: the anchor of the cell's figure, unique among the cells' ids
          and the headings' anchors. *)
  caption : string option;
      (** [caption]: the caption of its figure. A cell with an [id] or a caption
          draws at least one figure; its figures are one figure of the page. *)
  region : region;  (** The region the file stores. *)
}
(** The type for cells. *)

type Cmarkit.Block.t +=
  | Cell of cell Cmarkit.node
        (** A cell with its region, in the tree {!doc} gives. *)

(** {1:islands Islands} *)

(** The type for the pieces of an island's HTML, in order. *)
type part =
  | Markup of string
      (** HTML other than scripts' texts: each script's opening tag, without its
          [src], and its end tag are markup. *)
  | Script of string  (** The text of a script without a [src]. *)
  | Src of string
      (** The [src] of a script, a path relative to the notebook's directory:
          its file's text is the script's. *)

type island = {
  loc : loc;  (** The opening fence. *)
  source : string;  (** The fence's text, each line ending with a newline. *)
  hide : bool;  (** [.hide]: static pages omit its source. *)
  cell : int;
      (** The index in {!val-cells} of the cell it follows, whose figure is the
          island's still and whose data the island reads. *)
  parts : part list;  (** Its HTML, cut at its scripts. *)
}
(** The type for islands. *)

type Cmarkit.Block.t +=
  | Island of island Cmarkit.node  (** An island, in the tree {!doc} gives. *)

(** {1:math Math} *)

val inline_math : Cmarkit.Inline.Math_span.t -> string option
(** [inline_math m] is the TeX of the math span [m] written [$`…`$]: the text of
    its code span, without the space at each end when both ends have one and it
    is not all spaces. It is [None] for a span between bare dollars, which
    {!of_string} rejects or, as [$$ x $$], reads as text. *)

val math_label : Cmarkit.Block.Code_block.t -> string option
(** [math_label cb] is the label of the math fence [cb], [eq-x] for
    [```math {#eq-x}], if it has one. *)

(** {1:docs Documents} *)

type t
(** The type for documents: a notebook's bytes and their parse. *)

val of_string : file:string -> string -> (t, error list) result
(** [of_string ~file s] parses [s], the contents of the notebook at path [file],
    which ends with [.md]. [file] names the figure directory and appears in
    locations. [Error es] lists every error, in file order.

    Raises [Invalid_argument] if [file] does not end with [.md]. *)

val to_string : t -> string
(** [to_string t] is the bytes of [t]. [to_string] of a document read by
    {!of_string} is the string it was read from. *)

val file : t -> string
(** [file t] is the path [t] was read from. *)

val doc : t -> Cmarkit.Doc.t
(** [doc t] is the tree of [t], with locations: each cell and its region are one
    {!Cell} block, each heading's [Cmarkit.Block.Heading.id] is [`Id a], [a] its
    anchor, and the stamp is not in it. *)

val cells : t -> cell list
(** [cells t] is the cells of [t], in file order. *)

val cell_name : t -> int -> string
(** [cell_name t i] is the name of the [i]th cell of [t], from 1, in what a
    runner reports and a run stores: [nb.md, cell 3], [nb.md] the name of
    {!val-file} without its directory. A location in a cell's region names the
    cell by it, and counts the cell's own lines from 1:
    [File "nb.md, cell 3", line 2] or [File "nb.md, cell 3", lines 2-4]. Text
    added outside the cell leaves it true. *)

val place : t -> string -> string
(** [place t s] is [s] with each location that names a cell of [t] by its
    {!cell_name} and its own lines rewritten. Each such location names the file
    at that cell's lines in [t], then the cell and its own lines:
    [File "nb.md", line 12 (cell 3, line 2)]. Any other text is kept. *)

val placed : t -> region -> region
(** [placed t r] is [r] with {!place} applied to its texts. *)

val figure_dir : t -> string
(** [figure_dir t] is the figure directory of [t], [NAME.figures], relative to
    the directory of {!val-file}. *)

val figure_path : t -> figure -> string
(** [figure_path t f] is the path of [f]'s file relative to the directory of
    {!val-file}: [NAME.figures/HEX.svg] or [NAME.figures/HEX.png]. *)

val data_path : t -> Digest.BLAKE128.t -> string
(** [data_path t d] is the path of the data file of digest [d] relative to the
    directory of {!val-file}: [NAME.figures/HEX.json]. *)

val islands : t -> island list
(** [islands t] is the islands of [t], in file order. *)

val scheme : string -> string option
(** [scheme d] is the scheme of the destination [d], in lowercase: the bytes
    before its first colon, if they are a letter followed by letters, digits,
    [+], [-] and [.]. *)

val stale : t -> bool
(** [stale t] is [true] when [t] has cells and its stamp is missing or does not
    digest them. *)

val with_regions : t -> region list -> t
(** [with_regions t rs] is [t] with the region of its [n]th cell holding the
    [n]th of [rs], and its stamp digesting the result; a document without cells
    gets no stamp. Reading the result back gives [rs] as the regions of its
    cells, and the result is not {!stale}. A region equal to the stored one
    keeps its bytes, so
    [with_regions t (List.map (fun c -> c.region) (cells t))] changes at most
    the stamp. Each new block of a region follows a blank line, a new region
    before a line of text is followed by one, and both use the line ending of
    the line before the region; a fence is one backtick longer than the longest
    run of backticks in its text, and at least three.

    Raises [Invalid_argument] if [rs] and [cells t] differ in length, or if a
    figure's alt text holds a newline or U+0000 or is not valid UTF-8, which the
    parser replaces. *)

val with_source : t -> int -> string -> (t, error) result
(** [with_source t i s] is [t] with [s] as the source of its cell of index [i]
    in {!val-cells}, from 0. The bytes between the cell's fences hold the lines
    of [s], each one that is not empty after the opening fence's indentation,
    and each ending with the opening fence line's line ending. Every other byte
    is kept, the stamp included, so the result is {!stale} when [s] differs from
    the cell's source. A source equal to the cell's keeps its bytes.

    [Error] at the cell's fence when [s] is not empty and does not end with a
    newline, holds a carriage return, has a line that closes the cell's fence,
    or otherwise would not read back as [s] with the blocks other than cells as
    they were, locations and layout aside.

    Raises [Invalid_argument] if [i] is not the index of a cell. *)

val with_cell_below : t -> int -> (t, error) result
(** [with_cell_below t i] is [t] with an empty cell, [```ocaml {.run}] and a
    closing fence, after its cell of index [i] in {!val-cells} and that cell's
    region, a blank line between them, in the line ending of the region's last
    line. Every other byte is kept, the stamp included. [Error] at the cell when
    the result would not read as [t]'s cells with the empty one and its other
    blocks as they were, locations and layout aside.

    Raises [Invalid_argument] if [i] is not the index of a cell. *)

val with_cell_above : t -> int -> (t, error) result
(** [with_cell_above t i] is [t] with an empty cell, as {!with_cell_below}
    writes it, at the start of the line of the opening fence of its cell of
    index [i] in {!val-cells}, a blank line between them, in that line's line
    ending. When [t] has no cell and [i] is [0], the cell ends [t], after a
    blank line. When [i] is the number of [t]'s cells, the cell follows the last
    line of [t]'s last block, a blank line between them, before the line breaks
    and the stamp that end [t]. Every other byte is kept, the stamp included.
    [Error] at the cell when the result would not read as [t]'s cells with the
    empty one and its other blocks as they were, locations and layout aside.

    Raises [Invalid_argument] if [i] is not the index of a cell nor the number
    of cells. *)

val with_cell_bytes : t -> at:int -> string -> (t, error) result
(** [with_cell_bytes t ~at s] is [t] with the bytes [s] inserted before its byte
    [at], from 0, when the result reads as [t]'s cells with one more and its
    other blocks as they were, locations and layout aside; [Error] otherwise. It
    undoes {!without_cell}: the bytes [without_cell] removed, inserted where
    they were, give back the bytes before the delete.

    Raises [Invalid_argument] if [at] is not in \[[0];[n]\], [n] the length of
    {!to_string}[ t]. *)

val cell_end : t -> int -> int
(** [cell_end t i] is the byte, from 0, where the last line of the cell of index
    [i] in {!val-cells} ends, before its line ending: the last line of its
    region, or its closing fence when it has no region. A change to another
    cell's bytes below it keeps it.

    Raises [Invalid_argument] if [i] is not the index of a cell. *)

val without_cell : t -> int -> (t, error) result
(** [without_cell t i] is [t] without its cell of index [i] in {!val-cells} and
    that cell's region. The blank lines above the cell go with it, back to the
    last line of text above, when a blank line or the end of the file follows
    it; otherwise its lines go and the blank lines above stay. Every other byte
    is kept, the stamp included. So [without_cell] undoes {!with_cell_below}
    below a cell that a blank line or the end of the file follows. [Error] at
    the cell when the result would not read as [t]'s other cells and its other
    blocks as they were, locations and layout aside: when the blocks around the
    cell would join, as two paragraphs or a list and the text below it do.

    Raises [Invalid_argument] if [i] is not the index of a cell. *)

(** {1:prose Prose} *)

val prose : t -> string list
(** [prose t] is the text of each of [t]'s prose blocks, in file order: the
    Markdown before its first cell, between each two cells, and after its last,
    without the stamp. Block [k] precedes the cell of index [k] in {!val-cells},
    so a document of [n] cells has [n + 1] blocks. A block's text runs from the
    start of its first line that is not blank to the end of its last one, its
    lines separated by [\n] whatever the file's line ending; it is [""] when
    every line of the block is blank. *)

val with_prose : t -> int -> string -> (t, error) result
(** [with_prose t k s] is [t] with [s] as the text of its prose block [k], as
    {!val-prose} counts them. The blank lines that start and end [s] are
    dropped, and its lines are written in [t]'s line ending. The blank lines
    around the block's text stay; an empty block that takes text gets a blank
    line on each side that meets a cell; a block whose text becomes empty leaves
    one blank line between its cells. Every other byte is kept, the stamp
    included, so a notebook that is not {!stale} stays so. A text equal to the
    block's keeps its bytes.

    [Error] at the block's first line when [s] holds a carriage return, and when
    the result does not read back with every other block as it was: with the
    message [Text can't hold a code cell; add one with + Code] when it would
    add, remove or change a cell, its region aside; and with other messages when
    it would change a cell's region or the stamp, or how the text of another
    block reads. [Error] is the result's first error when it does not read.

    Raises [Invalid_argument] if [k] is not in \[[0];[n]\], [n] the number of
    {!val-cells}. *)
