(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Figures.

    A figure is an immutable description of a chart. Its {e marks} draw rows of
    data: each binds {e channels} to its {e roles}, such as [x], [y] and [fill].
    A channel lifts an nx tensor by what it means ({!num} for quantities,
    {!time} for instants, {!cat} for coded categories, {!strings}), reads the
    index along an axis as a category ({!dim}) or a quantity ({!index}), or
    holds a constant ({!const}), and reads a {e scale} found by name.
    Composition ({!layer}, {!grid}, {!share}) decides which channels share a
    scale, and axes and legends follow from the scales each part of a figure
    holds. A mark is already a figure:

    {[
    open Hugin

    let () = save "loss.svg" (line ~y:(num losses) ())
    ]}

    A figure renders in three pure stages, each able to reuse its previous
    output: {!resolve} fits the scales, {!layout} places text, ticks and panels,
    and {!draw} paints a tagged picture. {!save} runs the three and writes
    PNG, SVG or PDF, and {!pp} displays a figure in a Quill notebook.
    {!Mark.v} makes marks as the built-in ones are made.

    {1:model The figure model}

    A figure denotes a pair: the values it contributes to its scales, and a
    function from the fitted scales to what a page shows. {!layer} is the union
    of its children over their arrangements, {!grid} and {!span} arrange, and
    the wrappers {!title}, {!coord}, {!name} and {!share} each change one aspect
    of the figure they wrap. {!clip} changes how each mark of the figure it
    wraps meets its panels, and stays on those marks under every combinator. A
    combinator's meaning is a function of its arguments' meanings: there is no
    precedence between settings, no child is dropped, and two settings that
    cannot both hold raise in {!resolve}. {!inset} puts a figure of its own over
    the panels of another.

    {1:conventions Conventions}

    - {b Units.} Lengths are in points, 1/72 inch, or in {e em}, multiples of
      the theme's base size ({!Theme.size}). Pixels appear only through a
      {e density}, in device pixels per point, which {!draw} reduces data for
      and raster output is drawn at.
    - {b Planes.} Pictures, boxes and projected points are in the plane of
      {{!Hugin_gg.section-conventions}[hugin.gg]}, in points, with the page's
      origin at its lower left corner. Positions within a panel are
      {e normalised}: [0.] at its left or bottom edge and [1.] at its right or
      top edge, whatever its coordinate system, which maps them into the panel's
      box ({!Coord}).
    - {b Angles.} An angle of a figure is in radians and turns counter-clockwise
      on the page, from rightward towards upward, so [Float.pi /. 2.] turns a
      text that reads rightward into one that reads upward. It turns what is
      drawn about the point it is placed at, and it is an angle of the page,
      whatever the panel's scales and coordinate system.
    - {b Argument order.} Functions that build on a figure take it last, so
      [f |> title s |> coord c] chains.
    - {b Titles.} Titles are strings. Where styles, colours and sub- or
      superscripts pay, for figure, axis and legend titles, a primed function
      takes a rich text ({!Text.t}) where its plain twin takes a string:
      [title' t] for [title s], [axis' ~title:t] for [axis ~title:s] and
      [legend' ~title:t] for [legend ~title:s]. An empty title is no title.
    - {b Equality.} [equal] functions compare structure, floats by
      [Float.equal]. The leaves of figures, tensors and functions, compare
      physically ({!equal}), and images by their elements ({!Picture.equal}).
    - {b Printing.} The [pp] functions of stage outputs format them for
      debugging and baselines; their output may change between releases. {!pp}
      on figures displays them.
    - {b Purity.} A stage reads its arguments and nothing else, and equal
      arguments give equal outputs, byte for byte once rendered. Functions given
      to a figure ({!map_range}, {!bind}, the draw and swatch functions of
      {!Mark.v}) must not read mutable state; results are unspecified otherwise.
    - {b Errors.} Programming errors raise [Invalid_argument] as early as they
      can be detected: shapes, dtypes, axes and labels when a lift or a mark is
      made; composition errors and conflicting specifications in {!resolve};
      sizes too small and figure text that no face draws in {!layout}. Messages
      name the nodes at fault by their {{!section-ids}ids}. Problems with data
      values are {e warnings}: nothing is substituted for the values at fault,
      the stage goes on, and each stage output lists its warnings and those of
      the stages before it ({!Drawing.warnings}). {!resolve} and {!draw} also
      raise the [Invalid_argument] that reading a tensor raises, for a traced
      tensor or a dead one, given up by its donation ({!Nx.donate}),
      with its message prefixed by the id of the mark.

    {1:data Data and rows}

    The channels of a mark broadcast together under nx's broadcasting rule into
    the mark's {e shape}. Each element of that shape is a {e datum}, which the
    mark draws as one {e row}: one tensor of five loss curves of [T] steps each
    is 5 × [T] rows of one line mark. A constant, an {!index} and a {!dim}
    without a mask take no part in broadcasting, and a mark whose channels are
    all constants has the shape {!Mark.v} gives it, by default [[||]] with one
    row. The facet channels of a mark ({!section-facets}) put each row in one
    panel.

    A figure keeps the tensors its channels and images are made of, and
    {!resolve} and {!draw} compute on them with nx on the host before reading
    them, so they are host values, as are the pixels a picture keeps
    ({!Picture.image}): a value on another device set is given as
    [Nx.place Nx.Host.on x]. A function that keeps no tensor takes a value of
    any set: {!Hugin_gg_kit.Field2.v} reads its tensor to the host once, and
    {!Stats.histogram} and {!Scale.val-missing} compute where their data lies.

    {2:missing Missing values}

    A value is {e missing} if it is NaN or infinite, if the [valid] mask of its
    channel is [false] there, or if its scale cannot place it
    ({{!Scale.section-missing}missing values}), such as a value that is not
    positive on a log scale or a code outside its labels. A row with a missing
    value is {e dropped}: no mark sees it, so it is drawn nowhere, and no scale
    is fitted to it. Colours are the exception: a missing colour paints its
    scale's unknown colour ({!Scale.unknown}), by default no paint, and leaves
    its row drawn and fitted. Lines break where rows are dropped.

    A value can also lie outside the range of its role: a position that is not
    finite, an opacity outside \[[0];[1]\], a [size] or a [width] that is
    negative or not finite. A constant outside it is a mistake in the program,
    and {!Mark.v} raises [Invalid_argument]. Any other value outside it comes
    from data, through a {!map_range} or as a size below its scale's stated
    domain: it reads as missing and its row is dropped, with a warning, but the
    row still counts in its scales' domains and its stack. A legend's entry
    whose value lies outside it keeps its label and has no key, with a warning.

    {2:panels Panels, rooms and ink}

    A panel maps each continuous domain of its positions onto its side less a
    {e room} at each end. A room holds ink, never data: it is the least length,
    in points, at which the ink of every row inside the domain, of every mark
    that reads the scale in every panel that shows it, lies in the panel's box,
    half an axis line's width inside it, so clear of an axis or frame line drawn
    on that edge, and so at each end whether a line is drawn there or not. Its
    mark's {{!Mark.reach}reach} tells how far a row's ink goes past its
    positions: a dot and a line as far for every row, a text as far as each row
    draws. So a dot at an end of its domain lies inside the frame, a label past
    the end of the longest bar makes the bars shorter, and a side whose marks
    all state no reach keeps no room: a bar stands on the axis line, and an
    image, which has no axis, fills its panel. A position's range is this map
    ({!Mark.range}); a constant position is in the panel's own normalised
    positions, so a constant rule spans the whole box. A side shorter than its
    rooms is too short for the panel ({!layout}). Domains do not depend on
    rooms: {!resolve} reads no lengths.

    A panel cuts each mark's geometry at its domain, the box less its rooms. A
    line, a segment, an extent or an image is cut at the domain's edge, and a
    symbol or a text is drawn if its point lies in the domain and not otherwise.
    So a stated or zoomed domain shows no row beyond it. The ink of geometry
    within the domain, such as a dot's radius or a stroke's width, may enter the
    room. By default a panel leaves ink whole, so the ink of a mark that states
    no reach can lie over the panel's edges. Under {!clip} it cuts ink at its
    box, and nothing is painted beyond the box.

    {1:ids Ids}

    Every node of a figure has an {e id}, a path that derives from the figure as
    written. The root's is [Nx.Ptree.Path.root]. A child of {!layer} and a cell
    of {!grid} add [Index i], [i] counting in reading order from [0]; {!name}
    [s] replaces its node's index by [Field s]; a {!layer} whose children
    include a grid is a grid of the shape their arrangements broadcast to, and
    its cell [k] in reading order adds [Field "cell"], then [Index k], so a 1 ×
    3 grid layered with a 2 × 1 grid makes six cells; the figure of an {!inset}
    is its one child and adds [Index 0]; a facet panel adds [Field "panel"],
    then [Field c] for the name ({!Scale.type-categories}) of its [fy] category,
    then for that of its [fx] category, those it has; a generated axis adds
    [Field "axis"], then [Field] of the name of its scale; a generated legend
    adds [Field "legend"], then [Field] of the name of its scale, then [Field]
    of its kind, ["num"] or ["cat"]. Wrappers, {!span} and {!bind} add nothing.
    {!name} takes none of ["axis"], ["legend"], ["panel"] and ["cell"], so a
    generated node never has the id of a written one. Ids depend only on the
    structure of the figure, so a figure rebuilt by the same code has the same
    ids, and {!name} pins a subtree whose position varies. Errors, warnings,
    {!View.zoom}, {!Resolved.scale} and the tags of drawn pictures
    ({!Picture.val-tag}) name nodes by id. *)

(** {1:lower Lower libraries}

    The modules of the lower libraries that figures and marks are described
    with. *)

module P2 = Hugin_gg.P2
(** Points. *)

module Box2 = Hugin_gg.Box2
(** Boxes. *)

module Affine = Hugin_gg.Affine
(** Affine maps. *)

module Path = Hugin_gg.Path
(** Paths. *)

module Stroke = Hugin_gg.Stroke
(** Stroke styles. *)

module Color = Hugin_gg.Color
(** Colours. *)

module Font = Hugin_font.Font
(** Fonts. *)

module Text = Hugin_text.Text
(** Rich text and its layout. *)

module Picture = Hugin_vg.Picture
(** Pictures. *)

module Renderable = Hugin_vg.Renderable
(** Pictures on a page. *)

module Locale = Hugin_kit.Locale
(** Locales. *)

module Number = Hugin_kit.Number
(** Number formats: the notations of tick labels. *)

module Time = Hugin_kit.Time
(** Instants and the calendar. *)

module Scale = Hugin_kit.Scale
(** Scale specifications and fitted scales. *)

module Scheme = Hugin_kit.Scheme
(** Colour schemes. *)

module Symbol = Hugin_kit.Symbol
(** Marker symbols. *)

module Dash = Hugin_kit.Dash
(** Dash patterns. *)

module Curve = Hugin_kit.Curve
(** Curves through points. *)

module Stack = Hugin_kit.Stack
(** Stacks: lengths laid end to end. *)

module Stats = Hugin_kit.Stats
(** Statistics: histograms. *)

(** {1:figures Figures} *)

type t
(** The type for figures. *)

type id = Nx.Ptree.Path.t
(** The type for the {{!section-ids}ids} of a figure's nodes. *)

type warning = id * string
(** The type for warnings: the node whose data a problem concerns, and a message
    for users. *)

val pp_warning : Format.formatter -> warning -> unit
(** [pp_warning ppf w] formats [w] for users: the id, then the message. *)

val equal : t -> t -> bool
(** [equal f f'] is [true] iff [f] and [f'] are made by the same combinators
    from equal arguments: tensors and functions compared physically, string and
    float arrays element by element, the constant of a parameter by the equality
    of its role ({!Role.param}), and the values of the lower libraries by their
    [equal]. A figure rebuilt from the same tensors by the same code is equal to
    the first unless it holds a fresh closure, as a {!map_range} or {!bind} may;
    a built-in mark is equal to itself rebuilt. [layer [ layer [ a; b ]; c ]]
    draws what [layer [ a; b; c ]] draws and is not equal to it. *)

(** {1:channels Channels} *)

type ('d, 'r) channel
(** The type for channels for roles of range ['r]: data whose values, of the
    domain type ['d], a scale normalises and the role maps into ['r], or a
    constant of ['r]. The domain types are those of the kinds of scales
    ({!Scale.type-kind}): [float] for quantities, {!Time.t} for instants and
    [string] for categories. A channel bound with [let] serves roles of the one
    range its first use fixes; a channel for another range is lifted again. *)

(** {2:roles Roles}

    A role is a mark's slot for a channel ({!Role}). Its range fixes what a
    constant means, and it reads the scale named after it unless noted:

    {t
      | Role             | Range      | Scale          | A constant is                  |
      |------------------|------------|----------------|--------------------------------|
      | [x], [y]         | [float]    | ["x"], ["y"]   | a normalised position          |
      | [x2], [y2]       | [float]    | ["x"], ["y"]   | a normalised position          |
      | [fill], [stroke] | [Color.t]  | ["color"]      | a colour                       |
      | [opacity]        | [float]    | ["opacity"]    | an opacity in \[[0];[1]\]      |
      | [size]           | [float]    | ["size"]       | an area in square points       |
      | [width]          | [float]    | ["width"]      | a line width in points         |
      | [symbol]         | [Symbol.t] | ["symbol"]     | a symbol                       |
      | [dash]           | [Dash.t]   | ["dash"]       | a dash pattern                 |
      | [text]           | [Text.t]   | none           | a text                         |
      | [fx], [fy]       | [string]   | ["fx"], ["fy"] | the panel the mark is drawn in |
    }

    A role takes channels of any kind, except that [size] takes quantities and
    [symbol], [dash], [fx] and [fy] take categories, as their types say: neither
    [~fx:(num x)] nor [num ~scale:(Scale.band ()) x] type-checks. The ranges
    that normalised values map into are those the scale's specification sets, or
    else the theme's ({!Theme.section-ranges}).

    The [text] role reads no scale, so a channel given to it has neither a
    [scale] nor a [title] ({!Mark.v}). A category is written as its label, or as
    the text its scale shows it by. A quantity is written in plain notation in
    the theme's locale, every value of the mark with the decimals that the value
    needing the most needs to reproduce itself in its source dtype
    ({!Hugin_kit.Number.decimals}): a float32 [0.9234] reads [0.9234], and an
    integer count reads without a decimal separator. An instant is written at
    UTC in RFC 3339 form, a year outside \[[0];[9999]\] with its sign and at
    least four digits as ISO 8601 extends years ({!Time.pp}). *)

val num :
  ?scale:float Scale.t ->
  ?valid:Nx.host Nx.bool_t ->
  ?title:string ->
  ('a, 'b, Nx.host) Nx.t ->
  (float, 'r) channel
(** [num ~scale ~valid ~title x] is the quantities of [x], one datum per
    element, where:
    - [scale] specifies the scale the channel reads ({!section-names}). Defaults
      to an unnamed specification that sets nothing.
    - [valid] keeps the elements where it is [true] and makes the others
      {{!section-missing}missing}. It broadcasts to the shape of [x] without
      growing it. Defaults to keeping every element.
    - [title] titles the guide of the scale ({!section-guides}). Defaults to
      none.

    Elements are read as floats, so an integer beyond 2{^ 53} is rounded.
    Nothing is read when the channel is made: the channel keeps [x], a host
    value ({!section-data}), and {!resolve} and {!draw} read it.

    Raises [Invalid_argument] if [x] has a complex or boolean dtype, or if
    [valid] does not broadcast to the shape of [x] without growing it. *)

val time :
  ?scale:Time.t Scale.t ->
  ?valid:Nx.host Nx.bool_t ->
  ?title:string ->
  Time.resolution ->
  ('a, 'b, Nx.host) Nx.t ->
  (Time.t, 'r) channel
(** [time ~scale ~valid ~title r counts] is the instants of the integer
    [counts], one datum per element, the element [n] being [Time.v r n], [n]
    units of [r] after the epoch, with [scale], [valid] and [title] as for
    {!num}. It reads a temporal scale ({!Scale.time}), whose ticks fall on the
    boundaries of calendar intervals and whose labels name them in the
    calendar ({!Hugin_kit.Ticks.section-time}):
    [line ~x:(time Time.S stamps) ~y ()] has a time axis. Days counted from the
    epoch, such as a date column of [int32] days, are
    [time Time.S (Nx.mul_s (Nx.cast Nx.int64 days) 86_400L)]. An
    unsigned count beyond the range of int64 is missing, with a warning.

    Raises [Invalid_argument] if [counts] does not have an integer dtype, or if
    [valid] does not broadcast to the shape of [counts] without growing it. *)

val cat :
  ?scale:string Scale.t ->
  ?valid:Nx.host Nx.bool_t ->
  ?title:string ->
  ?labels:string array ->
  ('a, 'b, Nx.host) Nx.t ->
  (string, 'r) channel
(** [cat ~scale ~valid ~title ~labels codes] is the categories of the integer
    [codes], one datum per element, with [scale], [valid] and [title] as for
    {!num}, and:
    - with [labels], {e labelled} categories: code [i] is the category named
      [labels.(i)], in the order of [labels], and the channel contributes every
      label to its scale's domain, whether or not a code uses it, so that
      colours stay put across filtered data. A code outside
      \[[0];[Array.length labels - 1]\] is missing, with a warning.
    - without [labels], {e indexed} categories: code [i] is the category
      identified by the integer [i] ({!Scale.type-categories}), shown by the
      text another channel of its scale gives it ({!dim}) or else in decimal. A
      code beyond the range of [int] is missing, with a warning.

    [labels] is copied.

    Raises [Invalid_argument] if [codes] does not have an integer dtype, if
    [labels] holds a label twice, or if [valid] does not broadcast to the shape
    of [codes] without growing it. *)

val strings :
  ?scale:string Scale.t -> ?title:string -> string array -> (string, 'r) channel
(** [strings ~scale ~title a] is the labelled categories named by the elements
    of [a], one datum per element, with [scale] and [title] as for {!num}: its
    shape is [[|Array.length a|]], and it contributes its distinct strings to
    its scale's domain in order of first appearance. [a] is copied. *)

val floats :
  ?scale:float Scale.t -> ?title:string -> float array -> (float, 'r) channel
(** [floats ~scale ~title a] is the quantities of the elements of [a], one datum
    per element, with [scale] and [title] as for {!num}: its shape is
    [[|Array.length a|]], and NaN and infinities are missing. [a] is copied, and
    two channels of equal arrays are equal ({!equal}), so
    [rule ~y:(floats [| 0. |]) ()] is a reference line equal to itself rebuilt.
*)

val instants :
  ?scale:Time.t Scale.t -> ?title:string -> Time.t array -> (Time.t, 'r) channel
(** [instants ~scale ~title a] is the instants of the elements of [a], one datum
    per element, read as {!time} reads its own, with [scale] and [title] as for
    {!num}: its shape is [[|Array.length a|]], and two channels of equal arrays
    are equal. [rule ~x:(instants [| release |]) ()] marks an instant on a time
    axis.

    Raises [Invalid_argument] if int64 counts of no {!Time.type-resolution} hold
    every element, as when one is to the nanosecond and another before 1677 or
    after 2262. *)

val dim :
  ?scale:string Scale.t ->
  ?valid:Nx.host Nx.bool_t ->
  ?title:string ->
  ?labels:string array ->
  int ->
  (string, 'r) channel
(** [dim ~scale ~valid ~title ~labels k] is the index along axis [k] of the
    shape of the mark it is bound in, as indexed categories: the datum
    [(i0, …, in)] is the category identified by [ik]. A negative [k] counts from
    the last axis, [-1] being the last. With [labels], category [i] is shown as
    [labels.(i)], and labels may repeat since the integer identifies the
    category; without, it is shown by the text another channel of its scale
    gives it, or else in decimal. The channel contributes every index of its
    axis to its scale's domain, whether or not a row uses it. [scale] and
    [title] are as for {!num}. Unlike the masks of other lifts, [valid] joins
    the mark's shape: it broadcasts with the mark's channels, so
    [rect ~fx:(dim ~valid:m 0) ()] has the shape of [m]. [labels] is copied.

    The mark it is bound in raises [Invalid_argument] when it is made if its
    shape has no axis [k] or if [labels] differs in length from that axis. *)

val index : ?scale:float Scale.t -> ?title:string -> int -> (float, 'r) channel
(** [index ~scale ~title k] is the index along axis [k] of the shape of the mark
    it is bound in, as quantities: the datum [(i0, …, in)] has the value
    [float ik]. A negative [k] counts from the last axis, [-1] being the last.
    [scale] and [title] are as for {!num}. It holds no tensor and takes no part
    in broadcasting: [line ~x:(index ~title:"step" (-1)) ~y:(num l) ()] titles
    the x that {!line} gives by default.

    The mark it is bound in raises [Invalid_argument] when it is made if its
    shape has no axis [k]. *)

val edges : ?axis:int -> ('d, float) channel -> ('d, float) channel
(** [edges ~axis c] is a position given by the edges of {e cells}: the [n + 1]
    values of [c] bound [n] consecutive cells along the axis [axis] of the shape
    of the mark it is bound in, the last by default, counting from the last if
    negative. Bound to [x], it binds [x] to the first [n] values and [x2] to the
    last [n], laid along [axis], so the row whose index along [axis] is [i]
    covers the interval from value [i] to value [i + 1] ({!Mark.extent}). The
    row's position is the middle of that interval once normalised, as a position
    on a band scale is the centre of its band. A missing value drops the rows of
    both cells it bounds, and the others still tile. [c] keeps its scale and
    title, and its scale is fitted to the edges of the cells not dropped.
    Likewise for [y] and [y2]. A histogram's bins are cells:
    [rect ~x:(edges (num h.edges)) ~y:(num h.count) ()] ({!Stats.bins}). The
    rows of a heatmap are cells along its first axis:
    [rect ~x:(edges (num ex)) ~y:(edges ~axis:0 (num ey)) ~fill:(num z) ()],
    with [ex] and [ey] both of rank [1].

    The mark's shape has at least the axes that [axis] names. A channel of
    length [1] along [axis] grows to [n]. The mark warns, and {!rect} draws each
    cell alone, if the edges are not monotone once normalised.

    The mark raises [Invalid_argument] when it is made if [c] is a constant, an
    {!index}, a {!dim} or categories, if it holds no value or has a rank other
    than [1], if the axis [axis] of the mark's shape is not [n] long, if the
    channel is bound to a role other than [x] and [y] or stacked ({!Mark.bind}),
    or if [x2] is bound beside an [x] of edges or [y2] beside a [y] of edges. *)

val centers : ('d, float) channel -> ('d, float) channel
(** [centers c] is a position given by the centres of cells: it is {!edges} of
    the edges halfway between consecutive values of [c], as the transform of
    [c]'s own scale spaces them ({!Scale.section-continuous}), so at equal
    ratios on a [Scale.log]. An outer edge lies as far from its centre as the
    cell's other edge. A field sampled at [xs] and [ys], of shapes [[|m|]] and
    [[|n; 1|]], is a heatmap of [n × m] cells:
    [rect ~x:(centers (num xs)) ~y:(centers (num ys)) ~fill:(num field) ()].

    The values of [c] are laid where [c] would lay them as a position, along the
    one axis its tensor varies on, or the axis its {!index} names:
    [centers (index 1)] centres cell [j] on [j], for as many cells as the mark's
    other channels make axis [1] long. A missing value drops the rows of its
    cell and of the cells beside it, without the warning that {!time} gives for
    a count beyond the range of int64. The instants of edges are kept to half of
    the resolution of [c], or to the resolution itself if it is nanoseconds or a
    count that is not missing is too large for a finer one. An outer edge beyond
    the instants of that resolution is the last of them.

    Making the mark reads the values of [c], where other channels are read by
    {!resolve} and {!draw}.

    Raises [Invalid_argument] if [c] is a constant, a {!dim} or categories,
    whose bands are cells already, if it is given by {!edges} or [centers], if
    it holds one value, which leaves its cell no width, or if it varies along
    more than one axis. The mark it is bound in raises as for {!edges}, and if
    two consecutive values are equal and neither is missing, since no cell lies
    about each: rows that share a position take its two ends, [x] and [x2]. *)

val within :
  (string, float) channel -> (string, float) channel -> (string, float) channel
(** [within c outer] is a position whose bands are those of [c] within those of
    [outer]: a row lies in the band of its category in [c], the band of its
    category in [outer] standing for the whole axis. With [scores] of shape
    [[|2; 4|]], two metrics of four classes,
    [rect ~x:(within (dim 0) (dim 1)) ~y:(num scores) ~fill:(dim 0) ()] draws
    four groups of two bars side by side. A mark given the same position, such
    as a {!rule} of the bars' errors or the {!text} of their values, lies on the
    same bands, and a mark given [outer] alone spans each group.

    [outer] reads the scale of the position, whose axis names its categories.
    [c] reads a band scale of its own, ["x.in"] or ["y.in"], scoped as a
    position's ({!section-scopes}), which no axis or legend shows. Its [padding]
    parts the bands of a group, none by default, and [outer]'s the groups.
    {!resolve} warns if nothing names the categories of [c]: neither a scale
    with a legend, an axis or a header that has them all, nor a mark on these
    bands with a [text].

    Raises [Invalid_argument] if [c] or [outer] is a constant, or made by
    {!edges}, {!centers} or [within]. The mark raises when it is made if the
    channel is bound to a role other than [x] and [y]. *)

val const : 'r -> ('d, 'r) channel
(** [const v] is [v] for every row, in the range of the role it is bound to
    ({!section-roles}): [~x:(const 0.5)] is the middle of the panel, and
    [~fx:(const "a")] draws its mark in the panel of the category ["a"] only
    ({!section-facets}). A constant reads no scale, contributes to no domain and
    yields no guide. *)

val map_range : ('r -> 'r) -> ('d, 'r) channel -> ('d, 'r) channel
(** [map_range f c] is [c] with [f] applied to each of its values after the role
    maps it into the range, and to the value of a constant:
    [~fill:(map_range Color.contrast recall)] paints text that reads on the
    colour [recall] gives its cell. Missing values are not given to [f]: they
    paint their scale's unknown colour. [c] still contributes to its scale's
    domain, but its mark draws no key for it ({!section-guides}), and a scale
    read only through [map_range] yields no legend unless a {!legend} is written
    for it, whose colour bar shows the colours [f] gives.

    A panel keeps room for a mark's ink where the scale places the data
    ({!section-panels}). A position that [f] moves to the panel's edge may draw
    past it; a wider domain leaves it room. *)

val unkeyed : ('d, 'r) channel -> ('d, 'r) channel
(** [unkeyed c] is [map_range Fun.id c]: it draws as [c] does and contributes to
    its scale's domain, and its mark draws no key for it. In
    [layer [ line ~y ~stroke:run (); dot ~x ~y ~fill:(unkeyed run) () ]] the
    keys of [run] are lines. *)

(** {1:marks Marks}

    A mark is a figure that draws its rows in each panel its facet channels
    select ({!section-facets}). The built-in marks below are made with {!Mark.v}
    and take their channels as labelled arguments named after their roles
    ({!section-roles}). Every mark takes the facet channels [fx] and [fy], and
    every mark but {!image} takes [opacity], [1.] by default.

    A mark without a colour channel paints with the theme's accent
    ({!Theme.accent}), except {!rule}, {!abline}, {!isoline} and {!text}, which
    paint with its ink ({!Theme.ink}). Default lengths are the theme's
    ({!Theme.section-lengths}).

    A mark raises [Invalid_argument] when it is made if its channels do not
    broadcast together, or as {!dim}, {!index} and {!Mark.v} state. *)

val dot :
  ?fill:('f, Color.t) channel ->
  ?stroke:('s, Color.t) channel ->
  ?opacity:('o, float) channel ->
  ?size:(float, float) channel ->
  ?symbol:(string, Symbol.t) channel ->
  ?angle:(float, float) channel ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  x:('x, float) channel ->
  y:('y, float) channel ->
  unit ->
  t
(** [dot ~x ~y ()] draws a symbol at the point of each row, in row order, filled
    with [fill] and outlined with [stroke] at the theme's outline width. Without
    either it is filled with the accent; with [stroke] alone it is outlined
    only. [size] is the symbol's area in square points ({!Symbol}), the theme's
    dot size by default. [symbol] defaults to {!Symbol.circle}; categories read
    through it take the symbols their scale sets ({!Scale.symbols}), or else
    those of {!Symbol.filled} if the dot is filled and of {!Symbol.stroked} if
    it is outlined only.

    [angle] turns each symbol about its row's point ({!section-conventions}), by
    default not at all. It is a value ({!Role.value}): it reads no scale and
    yields no guide, and a legend's swatch keeps a constant angle. The turn is
    measured from the symbol as {!Symbol} draws it: {!Symbol.triangle} points
    up, so [~angle:(const (-.Float.pi /. 2.))] points it right, and a bearing
    [b], clockwise from north, is the angle [-.b]. A turn that maps a symbol
    onto itself draws it unchanged, as a third of a turn does a triangle.

    Dots are reduced by {!Mark.raster}. *)

val line :
  ?x:('x, float) channel ->
  ?stroke:('s, Color.t) channel ->
  ?fill:('f, Color.t) channel ->
  ?width:('w, float) channel ->
  ?dash:(string, Dash.t) channel ->
  ?opacity:('o, float) channel ->
  ?curve:Curve.t ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  y:('y, float) channel ->
  unit ->
  t
(** [line ~y ()] draws a curve through the points of each {e series} of its
    rows, in order along the last axis of the mark's shape. A series
    ({!Mark.series}) holds the rows that share their index along every other
    axis and their category in every channel other than a position that reads a
    band scale: [~stroke:(cat c)] splits the rows by [c], and a categorical [x]
    does not. Where:
    - [x] defaults to [index (-1)] ({!index}).
    - [curve] says how the curve passes through the points, {!Curve.linear} by
      default. A curve breaks where a row is dropped ({!Curve.section-runs}).
    - Without [fill], each series is stroked with [stroke] at [width], the
      theme's line width by default, broken by [dash], {!Dash.solid} by default.
      A row alone between two breaks, or in its series, is a dot as wide as the
      line.
    - With [fill], each series is closed and filled under the even-odd rule, and
      outlined only if [stroke] is given.

    A series takes its colours, width, dash pattern and opacity from its first
    row that is not dropped, with a warning if one of them varies along it. A
    line whose colour or width follows its rows is a {!rule} of segments:
    [rule ~x ~y ~x2 ~y2 ~stroke ()], [x2] and [y2] being the next row's. With
    [let run = Scale.band ~name:"run" ()],
    [line ~y ~stroke:(dim ~scale:run 0) ~dash:(dim ~scale:run 0) ()] tells the
    series of axis [0] apart by colour and pattern in one legend.

    A line without [fill], drawn with {!Curve.linear} or a step, is reduced by
    {!Mark.m4}. *)

val area :
  ?x:('x, float) channel ->
  ?y2:('y, float) channel ->
  ?fill:('f, Color.t) channel ->
  ?opacity:('o, float) channel ->
  ?curve:Curve.t ->
  ?stack:Stack.offset ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  y:('y, float) channel ->
  unit ->
  t
(** [area ~y ()] fills, for each series of its rows ({!Mark.series}), as {!line}
    splits them, the region between the curve through the points of [y] and the
    curve through those of its {e baseline} ({!Curve.area}), with [fill], the
    accent by default, at [opacity]. Where:
    - [x] defaults to [index (-1)] ({!index}).
    - the baseline is [y2]; without [y2], [y] is a {e length}, as in {!rect},
      and the baseline is zero clamped into the domain. [area] implies [zero] on
      the scale of a length ({!section-merging}).
    - [curve] says how both curves pass through their points, {!Curve.linear} by
      default.
    - with [stack], the lengths of [y] are stacked ({!Mark.bind}), and each
      series fills the region between the ends and the starts of its rows'
      intervals: with [v] of shape [[|k; n|]],
      [area ~y:(num v) ~fill:(dim 0) ~stack:`Zero ()] lays [k] layers on one
      another at each of the [n] steps, and [`Center] makes a streamgraph.

    A dropped row splits the region. A row alone between two breaks, or in its
    series, is a segment from its baseline to its point, as wide as the theme's
    line. A series takes its fill and opacity from its first row that is not
    dropped, with a warning if one of them varies along it. A legend entry is
    its box filled. [area ~y:hi ~y2:lo ()] fills a band between two curves.

    Raises [Invalid_argument] if [stack] and [y2] are both given, or if [stack]
    is given and [y] holds no quantities ({!Mark.bind}). *)

val rect :
  ?x:('x, float) channel ->
  ?x2:('x, float) channel ->
  ?y:('y, float) channel ->
  ?y2:('y, float) channel ->
  ?fill:('f, Color.t) channel ->
  ?stroke:('s, Color.t) channel ->
  ?opacity:('o, float) channel ->
  ?stack:Stack.offset ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  unit ->
  t
(** [rect ()] draws, for each row, the rectangle that its extents along x and y
    span ({!Mark.extent}). Its extent along x is:
    - with [x] given by {!edges} or {!centers}, its cell;
    - with [x] and [x2], the hull of the two, an end on a band scale standing
      for its band;
    - with [x] alone on a band scale, its band; if [y] reads a continuous scale,
      the rect is a {e bar}, and [rect] implies padding [0.2] on the band scale
      ({!Theme.section-ranges}), so that bars stand apart, while a cell of a
      heatmap, whose [y] reads a band scale too or is given by {!edges} or
      {!centers}, implies none;
    - with [x] alone on a quantitative scale, a {e length}: from zero to [x],
      zero being clamped into the domain. [rect] implies [zero] on the scale of
      a length ({!section-merging}). On a log scale, which has no zero, a length
      starts at the domain's lower end, at least half a power of the base below
      the least value unless the scale sets its domain or [zero]
      ({!Scale.section-nice}): lengths order the values, and their ratios mean
      nothing;
    - without [x], the whole panel.

    Likewise along y. With [stack], the one of [x] and [y] that is a length is
    stacked ({!Mark.bind}): with [v] of shape [[|k; n|]],
    [rect ~x:(dim 1) ~y:(num v) ~fill:(dim 0) ~stack:`Zero ()] draws one bar per
    column of [v], its [k] rows laid on one another, and [`Expand] makes each
    bar a whole. It is filled with [fill], or with the accent unless [stroke]
    alone is given, and outlined with [stroke] at the theme's outline width. A
    rectangle is cut at the domain's edges ({!Mark.project}). Its fill is its
    part within the domain. Its outline is the parts of its sides within the
    domain, edges included, so it is open where the rectangle leaves the domain.
    A bar of [9] on a domain to [6] thus has no top, where a bar of [6] has one.
    A rectangle of positive area that meets the domain in no area draws nothing,
    so a bin from [3] to [4] on a domain to [3] strokes no line on the edge at
    [3].

    Rows given by [x] and [x2] are filled each alone, so a line of what lies
    under them may show between two that touch ({!Picture.section-touching}).
    Cells given by edges are painted together, by {e lattice}: the cells whose
    indices differ only along the axes of their edges. A lattice whose cells
    share one alpha is painted opaque and faded as one group
    ({!Picture.opacity}). Along one axis of edges, consecutive cells of one
    paint are one fill, and the last cell of a run is filled under the part of
    the next that lies within its own extent across. Along two, each cell is
    filled over its next cells along both axes and the one diagonal to it, in
    index order. No backdrop then shows between neighbours at least a device
    pixel across. A pixel on an edge between cells of different paints may take
    up to a quarter of a neighbour's colour, and a cell's free sides are harder.
    The cells of a lattice whose alphas differ are filled each alone, with a
    line of what lies under them. Outlines are stroked last, each on its cell.
    Rects are reduced by {!Mark.cells}.

    Raises [Invalid_argument] if [x2] is given without [x] or [y2] without [y],
    if [x] and [y] are both lengths, which would draw every rectangle from the
    panel's origin, if [stack] is given and neither is, or if [x] or [y], alone,
    is a constant or on a temporal scale, a point of no extent. A span of time
    takes its start as [x] and its end as [x2], so a bar a day ends at the next
    day. [~x:(centers (time Time.S days))] centres a bar on each day instead, if
    each comes once and none is missing. *)

val rule :
  ?x:('x, float) channel ->
  ?x2:('x, float) channel ->
  ?y:('y, float) channel ->
  ?y2:('y, float) channel ->
  ?stroke:('s, Color.t) channel ->
  ?width:('w, float) channel ->
  ?dash:(string, Dash.t) channel ->
  ?opacity:('o, float) channel ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  unit ->
  t
(** [rule ()] draws a straight segment for each row:
    - with [x] and no [x2], a vertical segment at [x] over the extent along y
      that {!rect} gives [y] and [y2], so [rule ~x ()] crosses the panel and
      [rule ~x ~y ()] is a stem from zero to [y];
    - otherwise, with [y] and no [y2], a horizontal segment at [y] over the
      extent along x that {!rect} gives [x] and [x2];
    - otherwise, with [x], [x2], [y] and [y2], the segment from [(x, y)] to
      [(x2, y2)].

    A position given by {!edges} or {!centers} has both its ends, so
    [rule ~x:(edges (num h.edges)) ~y:(num h.count) ()] draws a histogram's
    steps. On a band scale, a position is the centre of its band and an extent
    covers its bands whole: [rule ~x ~x2 ~y ()] runs from the outer edge of one
    band to that of the other, and with a [y2] equal to [y] from centre to
    centre. [rule] implies [zero] on the scale of a length, as {!rect} does, so
    stems are proportional to their values. The segment is stroked with
    [stroke], the ink by default, at [width], the theme's line width by default,
    with butt caps, broken by [dash], {!Dash.solid} by default:
    [rule ~y:(floats [| 0. |]) ~dash:(const Dash.dashed) ()] is a dashed
    reference line.

    Raises [Invalid_argument] if [x2] is given without [x] or [y2] without [y],
    or if the channels given match none of these cases, as [x] given by edges
    without [y] does. [rule ~x:(num e) ()] draws a line at each edge. *)

val abline :
  ?stroke:('s, Color.t) channel ->
  ?width:('w, float) channel ->
  ?dash:(string, Dash.t) channel ->
  ?opacity:('o, float) channel ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  slope:(float, float) channel ->
  intercept:(float, float) channel ->
  unit ->
  t
(** [abline ~slope ~intercept ()] draws, for each row, the line
    [y = slope × x + intercept] across the x domain of each panel, cut at the
    domain's edges in data, before a scale clamps, so a clamped scale draws the
    same line: a straight segment if the panel's x and y scales are both linear,
    and otherwise a curve through points one point of the page apart along x.
    [slope] and [intercept] are values ({!Role.value}): they read no scale and
    contribute to no domain. The line is stroked as {!rule} strokes, with
    [stroke], the ink by default, at [width], the theme's line width by default,
    broken by [dash]: [abline ~slope:(const 1.) ~intercept:(const 0.) ()] is the
    diagonal of a calibration plot.

    A panel whose x or y is not quantitative, or that has no x or y, draws no
    abline, with a warning. *)

val text :
  ?fill:('f, Color.t) channel ->
  ?opacity:('o, float) channel ->
  ?angle:(float, float) channel ->
  ?halign:Text.Layout.halign ->
  ?valign:Text.Layout.valign ->
  ?dx:(float, float) channel ->
  ?dy:(float, float) channel ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  x:('x, float) channel ->
  y:('y, float) channel ->
  text:('t, Text.t) channel ->
  unit ->
  t
(** [text ~x ~y ~text ()] sets each row's text in the theme's faces at its base
    size and places it by its {e anchor}, the point of the text that [halign]
    and [valign] name ({!Text.Layout.section-alignment}), [`Center] and
    [`Middle] by default: [~halign:`Left] starts each line at the anchor and
    [~valign:`Top] hangs the text below it. The anchor lies [dx] points right of
    the row's point and [dy] points above it, both [0.] by default:
    [~halign:`Left ~dx:(const 4.)] starts each label 4 points after its point.

    [angle] then turns the text and its offset together about the row's point
    ({!section-conventions}), by default not at all, so a turned label stands
    beside its point as it did before: [dx] lies along the direction the turned
    text reads in and [dy] towards its top. [angle], [dx] and [dy] are values
    ({!Role.value}): they read no scale and yield no guide. A legend's swatch is
    the letter [a] in its entry's colour, centred in its box and upright,
    however the texts are placed.

    Characters without a colour of their own ({!Text.color}) are painted with
    [fill], the ink by default. Data are written as the [text] role writes them
    ({!section-roles}). A character that no face of the theme has is drawn as
    its face's [.notdef] glyph, with a warning, and so is a text whose script
    needs shaping ({!Text.needs_shaping}) drawn letter by letter. *)

val image :
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  ('a, 'b, Nx.host) Nx.t ->
  t
(** [image px] draws the images of [px]. A rank-2 [px] is one grey image of
    shape [[|h; w|]]. Otherwise the trailing axes of [px] are [[|h; w; c|]], [c]
    being [1] for grey, [3] for RGB and [4] for RGBA with straight alpha, and
    its leading axes are datum axes, one image per datum, which [fx] and [fy] (a
    {!dim} of a leading axis) put in panels of their own; the images of one
    panel are drawn in row order. Values range over [0] to [255] for [uint8] and
    over \[[0];[1]\], clamped, for a floating-point dtype. A component [v] of a
    floating-point dtype is read as a [float32] and paints the level nearest
    [255 v], computed in [float32], a half rounding up. A pixel with a NaN
    component paints nothing.

    Each image covers \[[0];[w]\] on the scale ["x"] and \[[0];[h]\] on the
    scale ["y"], its row [0] at the top, so that marks layered over it draw in
    pixel coordinates, the centre of pixel [(i, j)] being at
    [(j + 0.5, i + 0.5)] as boxes given in pixels have it: [image] implies
    [nice] off on both scales and [reverse] on ["y"] ({!Mark.bind}). Pixels are
    square and their panel has no axes, whatever marks it holds: [image] implies
    [Coord.cartesian ~aspect:1. ~axes:false ()] ({!Mark.v}). A {!val-coord}
    takes the place of the whole of it, so
    [coord (Coord.cartesian ~aspect:1. ())] shows the pixel axes, as any [coord]
    written without [~axes:false] does.

    Raises [Invalid_argument] if [px] has a rank below [2], a rank above [2]
    with a last axis other than [1], [3] or [4], or a dtype other than [uint8]
    and the floating-point dtypes. *)

val contour :
  ?x:('x, float) channel ->
  ?y:('y, float) channel ->
  ?opacity:('o, float) channel ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  fill:(float, Color.t) channel ->
  unit ->
  t
(** [contour ~x ~y ~fill ()] draws the filled contours of fields sampled on
    grids. The last two axes of the mark's shape are a grid's rows and columns,
    and its other axes are datum axes, one field each. The sample of row [i] and
    column [j] lies at the [x] of column [j] and the [y] of row [i], so [x] must
    not vary along the second-to-last axis nor [y] along the last: their tensors
    have size [1] there, or their {!dim} or {!index} names another axis.
    [~x:(num alphas)] with [alphas] of shape [[|m|]] and [~y:(num betas)] with
    [betas] of shape [[|n; 1|]] place a field of shape [[|n; m|]]. [x] defaults
    to [index (-1)] and [y] to [index (-2)] ({!index}). [contour] implies [nice]
    off on the continuous scales of [x] and [y] ({!Mark.bind}), so the field
    fills its panel.

    The field steps where its fill scale does. [contour] implies [steps] at the
    ticks on that scale ({!Scale.linear}), so a field whose scale sets no steps
    changes colour where its colour bar is ticked, and
    [~steps:(`At [| 0.5; 2. |])] on the scale has it change at [0.5] and [2.]
    instead, in the bar too. For the levels [l0 < l1 < … < ln] of the scale
    ({!Mark.levels}), step [k] runs from [lk] to the next level, and its colour
    is [f] of their middle, where [Mark.range rows Role.fill] is [Some f]
    ({!Mark.range}). The first step reaches down and the last up beyond the
    levels, so a sample beyond the scale's domain takes the colour of the step
    at its nearer end. A scale that clamps fills the same steps as without
    [clamp] ({!Mark.normalized}). Missing samples cut holes. A field of one row
    or one column, which has no area, or whose columns' x or rows' y miss a
    value or are not strictly monotone once normalised draws nothing, with a
    warning.

    If the steps' colours share one alpha, {e region} [0] is the field's domain
    and region [k] the part of it where the field's normalised values are at
    least [lk] ({!Hugin_gg_kit.Field2.isoband}). Regions [0] to [n - 1] are
    painted opaque in that order, region [k] with the colour of step [k], and
    faded as one by that alpha and [opacity] ({!Picture.opacity}). So no line
    shows between two steps ({!Picture.section-touching}). The field's outer
    edge and the edges of its holes are harder where more regions end on them.

    If their alphas differ, each step is the band of the field's normalised
    values within it, and the bands are painted side by side, each faded by
    [opacity]. A pixel on the edge shared by bands painted at alphas [a] and
    [a'] shows up to [a *. a' /. 4.] more of what lies under the mark than the
    bands let through.

    Raises [Invalid_argument] if the mark's shape has fewer than two axes, if
    [fill] is a constant, if [x] or [y] can vary along the axis it must not vary
    along ({!Mark.varies}), or if [opacity], [fx] or [fy], which hold one value
    per field, can vary along either axis of the grid. *)

val isoline :
  ?x:('x, float) channel ->
  ?y:('y, float) channel ->
  ?stroke:('s, Color.t) channel ->
  ?width:('w, float) channel ->
  ?dash:(string, Dash.t) channel ->
  ?opacity:('o, float) channel ->
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  ?levels:float array ->
  z:(float, Color.t) channel ->
  unit ->
  t
(** [isoline ~x ~y ~levels ~z ()] strokes the level lines of fields sampled on
    grids: for each field, the curves along which it crosses each of [levels].
    [z] holds the samples. [x], [y] and the mark's shape lay them out as
    {!contour} lays out its fields, and imply what they imply there.

    [z] reads the colour scale, as the [fill] of a contour does, and shows no
    colour: it yields no legend, and a line has the colour of [stroke]. [levels]
    are in the units of [z], whatever the scale's transform. So one channel
    serves the fills and the lines over them, and the lines lie where the fills
    reach their levels. With [p] a density and [l68] and [l95] its values on the
    edges of two regions,
    {[
    let z = num ~scale:(Scale.log ()) p in
    layer
      [
        contour ~x ~y ~fill:z ();
        isoline ~x ~y ~levels:[| l68 |] ~z ();
        isoline ~x ~y ~levels:[| l95 |] ~dash:(const Dash.dashed) ~z ();
      ]
    ]}
    draws the edge of one region solid and that of the other dashed. With
    [~dash:(strings [| "68 %" |])] and [~dash:(strings [| "95 %" |])] they are
    so too, and a legend names them. Without [levels], lines lie at the edges
    between the steps of the scale, or at its ticks if it doesn't step
    ({!Mark.levels}, {!Mark.ticks}): [isoline ~x ~y ~z ()] alone draws those of
    a contour without its fills, and over it outlines its steps.

    [z] contributes to the domain of its scale. Another field than that of the
    fills can widen it, which changes their colours and their bar: to keep them
    apart, name a scale for [z], as in [Scale.linear ~name:"other" ()].

    Lines are stroked with [stroke], the ink by default, at [width], the theme's
    line width by default, with butt caps, broken by [dash], {!Dash.solid} by
    default, and are cut at the edges of the domain ({!Mark.project}). Between
    two samples, a line crosses where the normalised field, taken as linear,
    reaches its level ({!Hugin_gg_kit.Field2.isoline}). A scale that clamps
    draws the same lines as without [clamp]: samples and levels beyond its
    domain keep their places, as {!abline} cuts its line before a scale clamps
    it.

    Missing samples cut holes. An infinite level draws nothing. So do, with a
    warning, a level that the scale has no place for, such as [0.] on a log
    scale, and a field that {!contour} cannot draw. [levels] is copied.

    Raises [Invalid_argument] if a level is NaN, if [z] is a constant, if the
    mark's shape has fewer than two axes, if [x] or [y] can vary along the axis
    it must not vary along ({!Mark.varies}), or if [stroke], [width], [dash],
    [opacity], [fx] or [fy], which hold one value per field, can vary along
    either axis of the grid. *)

(** {1:scales Scales}

    {2:names Names}

    A channel reads the scale its specification names ({!Scale.name}), or else
    its role's default scale ({!section-roles}). A specification without a name
    specifies the default scale of the role it is given to, and the names of
    roles are reserved: [num ~scale:(Scale.log ()) loss] given to [~y] makes
    every channel on ["y"] in its scope logarithmic, and
    [Scale.linear ~name:"y" ()] is that scale. A name a user gives denotes one
    scale, whose kind ({!Scale.type-kind}) its readers fix, whatever roles read
    it. The default scale of a role other than a position or a facet is
    identified by its name and its kind, so categorical and quantitative
    ["color"] channels read two scales, each with its legend. In a panel, the
    channels on [x] read one scale, and likewise [y], [fx] and [fy]: {!resolve}
    raises [Invalid_argument], naming both marks, if they read two, as a
    [dot ~x:(num ~scale:lr rates)] layered with a mark on the default ["x"]
    does.

    {2:scopes Scopes}

    A scale is fitted once per name, kind and {e scope}. The names ["x"], ["y"],
    ["x.in"], ["y.in"] ({!within}), ["fx"] and ["fy"] are scoped by the
    innermost grid cell that holds the channel, a layer's broadcast cells
    included ({!section-ids}), or by the whole figure outside any grid, and
    every other name by the whole figure. So the children of a {!layer} and the
    panels of a facet share every scale, and the cells of a grid keep their own
    positions and facets and share the rest: a figure has one colour legend
    however it is arranged. The figure of an {!inset} is a whole figure: its
    scales are its own. {!share} regroups one name at one node.

    A node {e lies in} the cells it draws in: a grid in each of its cells, a
    node that a layer repeats over a grid in each cell it is repeated in, and
    any other node in one. The scope of a name that {e holds} a node is the one
    that a channel of that name would read in every cell the node lies in, if
    there is one. So a cell names its own scopes, and a grid, or a reference
    line layered over it, names the scales its cells share, such as the colour,
    and no position or facet scale unless a {!share} gives its cells one. A mark
    made [`Independent] per panel holds its own scale of that name if it draws
    in one panel, and a facet panel holds the one that a mark has there if no
    other mark has one.

    {2:merging Merging}

    A property of a scale's specification ({!Scale.type-property}) is
    {e explicit} if a lift's [scale] sets it, {e implied} if a mark implies it
    ({!Mark.bind}), and {e defaulted} otherwise; explicit beats implied, which
    beats defaulted. A band scale read by [y] implies [reverse], so that its
    first category is at the top. Once every {!share} is known, {!resolve}
    merges the explicit specifications of each scale's channels, then their
    implied ones ({!Scale.merge}, {!Scale.imply}), and raises
    [Invalid_argument], naming the scale and both marks, on two values of one
    property at the same level, readers of two kinds under a user's, position or
    facet name, labelled and indexed categories on one scale, or two texts for
    one indexed category.

    {2:fitting Fitting}

    {!resolve} fits every scale with {!Scale.fit}, categorical scales first. A
    continuous domain is the hull of its channels' values over the rows that are
    not dropped, widened by [zero] and rounded outward by [nice] if its coverage
    floor allows ({!Scale.section-nice}); {!layout} chooses ticks inside it and
    never widens it. A categorical domain holds labelled or indexed categories
    ({!Scale.type-categories}):
    - Its labelled categories are the union, in the order the figure is written,
      before {!layer} broadcasts, of every label of each channel [cat ~labels],
      used or not, and of the distinct strings of each {!strings} channel in
      order of first appearance, those of dropped rows included.
    - Its indexed categories are the increasing union of every index of the axis
      of each {!dim} channel and of the codes in the rows of each {!cat} channel
      without labels. A category is shown by the labels of the [dim] channels
      that give it a text, or else in decimal.

    An explicit domain replaces the fitted one, and a zoom ({!View.zoom})
    replaces both.

    {1:guides Guides}

    The coordinate system of a panel draws an axis for each of its position
    scales if it has axes ({!Coord.cartesian}), an explicit {!axis} taking the
    place of the one it draws, and the axes of the facet scales are the panels'
    headers. Every scale that a role other than a position or a facet reads,
    other than only through {!map_range} or {!unkeyed}, yields one legend at its
    scope unless the scope holds an explicit {!legend} for it. A categorical
    scale yields none when each channel that reads it has the data of a position
    channel of its mark whose axis is shown in the channel's panels: that axis
    names the categories already, so bars coloured by their own x category have
    no legend.

    The legend of a continuous colour scale is a colour bar, stepped at the
    levels of a scale that steps ({!Scale.linear}). Any other has entries: every
    category of a categorical scale, and about four values of a continuous one:
    unless its ticks are set or another of its guides needs fewer, the major
    ticks {!Hugin_kit.Ticks.choose} gives a guide nine labels long with no least
    spacing, none of which a role of area draws with an area of [0.].

    The key of an entry is drawn by the swatches ({!Mark.v}) of the marks that
    read the scale, those that read it only through {!map_range} or {!unkeyed}
    left out unless every mark does. The key of a category is drawn by those
    with a row of it, and the key of a value by those with any row, a dropped
    row ({!section-missing}) not counting; where none has such a row, they all
    draw it. So where dots of ["data"] and a line of ["fit"] share a colour
    scale, a dot keys ["data"] and a line ["fit"]. A key shows its mark's own
    paint, which may be hard to see on the paper: a white line over a dark field
    has a white key. The theme's palette, symbols and dash patterns start again
    past their last. Two categories of a legend whose keys then look the same
    give a warning, unless the figure chose the looks: the scale sets a scheme,
    symbols or patterns, or only {!map_range} channels read it.

    A guide is titled by the distinct titles that its explicit axes ({!axis},
    one per panel it serves) or legend ({!legend}) set, or if they set none, by
    those of the channels that read its scale, in the order the figure is
    written, separated by commas, and is untitled if there are none. These rules
    are defaults ({!section-merging}).

    A guide stands on a side of a panel, or of neighbouring cells of a grid, and
    lies along the hull of their data areas. An axis shared by the panels of a
    column, for x, or of a row, for y, is labelled on the outer panels. Cells
    that follow one another along an edge and label one scale there are titled
    once, along them all, the panels of a mark's facets counting as one cell,
    but where columns and rows titled so cross, rows without a title end there,
    and otherwise the columns. A legend stands beside the smallest panel or grid
    holding every panel that a channel reading its scale lies in, or where its
    {!legend} is written.

    From its data areas outward, a side has axes, their titles, headers, the
    titles of headers, legends, then the titles of figures. The titles of axes,
    of headers and of colour bars are centred along what they title, and on the
    left and right read from bottom to top: there a short word reads best, since
    a lone letter such as [z] is taken for another once turned. Every other text
    is upright. An [fx] header is centred above its column, and an [fy] header
    reads beside its row. A header on the left or right reads its scale's title
    before its category, as [layer 0] for the title [layer]. The legends on one
    side follow one another from its top or its left. A colour bar is as long as
    its side, and has the ticks, labels and title of an axis.

    The ticks of {!Hugin_kit.Ticks.section-minor} are drawn, short and without
    labels, on an axis or colour bar whose transform is not linear, unless its
    scale steps, so that their spacing shows the transform.

    A scale read by several roles has a guide for each: a scale named by a user
    and read by [x] in one panel and by [fill] in another has an axis there and
    a legend. Its ticks are one set, which its axes, legend entries and colour
    bars show: the scale's explicit ticks if it sets some ({!Scale.linear}),
    which limit a band axis and a categorical legend to the categories they
    name; otherwise, those of a facet scale, of a categorical scale with a
    legend and of a categorical scale shown by an axis of names are its
    categories, and the others are chosen so that their labels overlap on none
    of its guides ({!layout}). An {e axis of names} shows a categorical scale
    with a labelled category, whatever its text, as {!strings} and [cat ~labels]
    give, or an indexed category shown by a text other than its integer in
    decimal, as [dim ~labels] gives. A name is data that no other label tells,
    so an axis of names labels every tick, its side as long as they need, while
    indices in decimal can be read between labels. Facet headers name every
    panel, whatever the ticks. Labels are in the scale's notation if it sets one
    ({!Scale.linear}).

    {1:facets Facets}

    The facet channels [fx] and [fy] read band scales whose categories are
    panels: a mark with facet channels draws each row in the panel of its
    categories, one column per category of its scope's ["fx"] scale and one row
    per category of its ["fy"] scale, in domain order from the left and from the
    top. A mark without facet channels draws all its rows in every panel of its
    layer, so a reference line layered over facets is drawn in each. A facet
    constant draws its mark in the panel of its category only, and nowhere, with
    a warning, if there is no such panel; its rows still fit the other scales
    its channels read. An indexed category is named by its integer in decimal,
    whatever text shows it: [~fx:(const "1")] is the panel of index 1 of
    [~fx:(dim ~labels 0)]. [Scale.band ~wrap] on the ["fx"] scale wraps its
    panels into rows of that many panels; a [wrap] with an ["fy"] scale in the
    same scope raises [Invalid_argument] in {!resolve}. Facet panels share every
    scale of their scope. *)

(** {1:coordinates Coordinate systems} *)

(** Coordinate systems.

    A coordinate system projects the normalised positions of a panel into its
    box, inverts that projection where it can, and generates the panel's axes.
    {!coord} gives a figure's panels a coordinate system. *)
module Coord : sig
  (** {1:systems Coordinate systems} *)

  type t
  (** The type for coordinate systems. *)

  val cartesian : ?aspect:float -> ?axes:bool -> unit -> t
  (** [cartesian ~aspect ~axes ()] maps normalised positions affinely onto the
      box of the panel, x from its left edge to its right and y from its bottom
      edge to its top. With [axes], [true] by default, it draws x axes below the
      panel and y axes to its left; an explicit {!val-axis} is drawn either way.
      Without [aspect], the panel takes the box the layout gives it. With
      [aspect], one unit of y is [aspect] times as long on the page as one unit
      of x, along the images of their domains, the box less its rooms
      ({!Hugin.section-panels}), a unit being one of the transform of a
      continuous scale ({!Scale.section-continuous}), such as a power of the
      base on a log scale, and one step of a band scale ({!Scale.length}); a
      scale whose domain spans no unit, or more than the floats hold, counts as
      spanning one. So [1.] gives equal data units on both axes, and square
      cells to two band scales of equal paddings. The aspect sizes the panel's
      grid track, so the spines of its neighbours stay aligned.

      Raises [Invalid_argument] if [aspect] is not finite and positive. *)

  val equal : t -> t -> bool
  (** [equal c c'] is [true] iff [c] and [c'] are the same coordinate system
      with equal parameters. *)

  val pp : Format.formatter -> t -> unit
  (** [pp ppf c] formats [c] for debugging. *)

  (** {1:projections Projections} *)

  type projection
  (** The type for projections: a coordinate system fitted to a panel's box. *)

  val point : projection -> float -> float -> P2.t
  (** [point p x y] is the point of the page, in points, at which [p] puts the
      normalised position [(x, y)]. Positions outside the unit square
      extrapolate. *)

  val invert : projection -> P2.t -> (float * float) option
  (** [invert p pt] is [Some (x, y)], the normalised position that [p] puts at
      the point [pt] of the page, possibly outside the unit square, or [None] if
      [p] puts no position there. Under {!cartesian} it is [Some _] for every
      finite [pt] if the panel's box has a positive width and height, and [None]
      otherwise. *)
end

(** {1:views Views} *)

(** View values.

    A view holds the values a viewer sets on a figure: the values of keys the
    figure reads through {!bind}, and the zooms of its continuous scales. Views
    live outside figures, so a rebuilt figure reads the values set on the
    previous one. A key is identified by its name and its sort, so code that
    runs again builds equal keys. *)
module View : sig
  (** {1:keys Keys} *)

  type 'a key
  (** The type for keys of values of type ['a]. A key has a name, a sort
      (number, choice, interval, or zoom of a kind of scale) and an initial
      value. *)

  val number : string -> init:float -> float key
  (** [number name ~init] is the key [name] of a number, initially [init]. *)

  val choice : string -> init:string -> string key
  (** [choice name ~init] is the key [name] of a choice among strings, initially
      [init]. *)

  val interval :
    string -> init:(float * float) option -> (float * float) option key
  (** [interval name ~init] is the key [name] of an interval or none, such as a
      brushed selection, initially [init].

      Raises [Invalid_argument] if [init] is [Some (lo, hi)] with [lo] or [hi]
      not finite or [lo > hi]. *)

  val zoom : ?at:id -> 'd Scale.t -> ('d * 'd) option key
  (** [zoom ~at s] is the key of the zoom of the continuous scale named like
      [s], of the kind of [s], in the scope that holds the node [at]
      ({!Hugin.section-scopes}), the root by default. Its value [Some (a, b)]
      sets that scale's domain to \[[a];[b]\] ({!Scale.with_domain}) in place of
      its fitted and explicit domains, and its initial value [None] leaves it.
      Every continuous scale has such a key without declaring one, and user keys
      cannot name it. In {!resolve}, after the figure's structure changes, a
      zoom whose node lies in another scope with a scale of its name and kind
      applies there; one whose node, name or kind is gone, whose node no scope
      of its name holds, or whose domain the scale cannot take, is ignored with
      a warning about its node [at], and so are the zooms of a scale that
      several set.

      Raises [Invalid_argument] if [s] is unnamed or categorical. *)

  (** {1:views Views} *)

  type t
  (** The type for views: keys bound to values. *)

  val empty : t
  (** [empty] binds no key, so every key has its initial value. *)

  val set : 'a key -> 'a -> t -> t
  (** [set k v view] is [view] with [k] bound to [v], replacing any value bound
      to [k] or to another user key of its name, whatever its sort.

      Raises [Invalid_argument] if [k] is an interval key and [v] is
      [Some (lo, hi)] with [lo] or [hi] not finite or [lo > hi]. *)

  val get : 'a key -> t -> 'a
  (** [get k view] is the value bound to [k] in [view], or the initial value of
      [k] if [view] binds none or binds the name of [k] with another sort. *)

  val equal : t -> t -> bool
  (** [equal view view'] is [true] iff [view] and [view'] bind the same keys to
      equal values, floats compared by [Float.equal]. *)

  val pp : Format.formatter -> t -> unit
  (** [pp ppf view] formats the keys of [view] and their values for debugging.
  *)
end

(** {1:composing Composing} *)

val layer : t list -> t
(** [layer fs] draws the figures of [fs] over one another, the first at the
    bottom, as one figure whose children share every scale ({!section-scopes}).
    [layer []] is an empty panel.
    - {b Broadcasting.} A figure's {e arrangement} is the grid of cells it draws
      in: a {!grid}'s rows and columns, or one cell for any other figure.
      Arrangements broadcast under nx's rule on the shapes [[|rows; columns|]]:
      a figure that is not a grid and a grid of one row or one column repeat
      along the other dimension, and [layer] is the cell-by-cell layer of its
      children. A grid with {!span}s broadcasts only with a figure that is not a
      grid and with a grid of the same cells.
    - {b Tracks.} The [widths], the [heights] and the [gap] that one child's
      {!grid} gives hold for the layer, and those that several give must be
      equal. A column or a row that repeats keeps its weight.
    - {b Wrappers.} [layer] lifts its children's wrappers: [layer [ w a; b ]] is
      [w (layer [ a; b ])] for a {!title} or a {!coord} [w], so
      [layer [ a |> title x ] |> title y] draws [y] above [x]. Wrappers lift one
      at a time, outermost first, equal ones as one:
      [layer [ title x (title y a); title x b ]] is
      [title x (title y (layer [ a; b ]))]. Two different wrappers of one kind
      that would lift at once raise in {!resolve}.
    - {b Ids.} A nested [layer] stays one child with one index ({!equal}).

    {!resolve} raises [Invalid_argument] if the children's arrangements do not
    broadcast, or broadcast to no cells while a child has some, since that child
    would be drawn nowhere: [layer [ a; grid [] ]] raises. It raises too if two
    children give different [widths], [heights] or [gap]s. *)

val grid :
  ?widths:float list -> ?heights:float list -> ?gap:float -> t list list -> t
(** [grid ~widths ~heights ~gap rows] arranges figures in a grid of rows, from
    the top, of cells, from the left: [grid [ [ a; b ] ]] puts [a] left of [b],
    and [grid [ [ a ]; [ b ] ]] puts [a] above [b]. A cell covers one row and
    one column unless it is a {!span}, and is placed in the first column of its
    row that no cell of a row above covers. Data areas align: the data areas of
    a column share their left and right edges and those of a row their top and
    bottom edges, the gaps between cells absorbing what each cell's ticks and
    labels protrude ({!layout}). The position and facet scales of each cell are
    its own unless a {!share} says otherwise.

    [widths] and [heights] weigh the columns and rows, which share the room that
    the rows of panels with an aspect ({!Coord.cartesian}) leave, in proportion
    to their weights; every weight defaults to [1.]. A row's height is that of
    its tallest panel with an aspect at its column's width, and a panel of
    another aspect in the row lies centred in its cell, shorter than the row.
    Weights in the ratio of the panels' widths at one height give them one
    height where no column needs more than its share: an image of 4 × 4 and one
    of 4 × 16 side by side both fill their row under [grid ~widths:[ 1.; 4. ]].
    [grid []] draws nothing.

    [gap] is the room between neighbouring cells beyond what their guides
    protrude, in em of the theme's base size, [1.] by default. With [~gap:0.]
    panels with no guide between them touch, and where guides of two neighbours
    meet, they stay [0.5] em apart.

    Raises [Invalid_argument] if a weight is not finite and positive, or if
    [gap] is not finite or is negative. {!resolve} raises [Invalid_argument] if
    the rows cover different numbers of columns, if a span reaches past the last
    row or covers a column of a row that a span of a row above covers, or if
    [widths] or [heights] differs in length from the number of columns or rows.
*)

val span : ?rows:int -> ?cols:int -> t -> t
(** [span ~rows ~cols f] is [f] as a grid cell that covers [rows] rows and
    [cols] columns, both [1] by default.

    Raises [Invalid_argument] if [rows] or [cols] is less than [1]. {!resolve}
    raises [Invalid_argument] if it is not a cell of a grid, possibly under
    wrappers, or if a cell has two different spans. *)

type sharing =
  [ `Shared  (** One scale for the whole node. *)
  | `Independent
    (** One scale per child of the node: per cell of a grid, per child of a
        layer, or per panel of a mark's facets. *) ]
(** The type for the ways a node shares a scale. *)

val share : (string * sharing) list -> t -> t
(** [share pairs f] is [f] with the scales named [n] regrouped by [s] for each
    pair [(n, s)] of [pairs], overriding {!section-scopes} and looking through
    wrappers to find the node's children:
    [grid [ [ a ]; [ b ] ] |> share [ ("x", `Shared) ]] puts [a] and [b] on one
    x scale, labelled below [b], and [share [ ("color", `Independent) ]] on a
    grid gives each cell its own colour scale and legend.

    A pair that leaves a scale's scope as it is changes nothing, so
    [share p (share p f)] means [share p f] and [share [ ("x", `Shared) ]] on a
    grid of one cell is that grid. [share [ ("x", `Independent) ]] on a grid
    whose cells hold grids gives each of its cells one x, which the cells of the
    grid it holds share, where each innermost cell has its own by default.

    Raises [Invalid_argument] if [pairs] names a scale twice. {!resolve} raises
    [Invalid_argument] for a pair whose name no channel in [f] reads; for one
    that another [share] of the node contradicts; for [`Independent] at a layer
    on a name that a position or facet role in it reads, since the children of a
    layer draw in the same panels and a panel has one scale per position and
    facet; and for [`Independent] at a mark on a name that its [fx] or [fy]
    reads, since that scale makes the panels. *)

val title : ?align:Text.Layout.halign -> string -> t -> t
(** [title ~align s f] is [f] with the title [s] above it. The title of the
    whole figure is set bold at [1.2] em, and that of some cells of a {!grid} as
    the titles of axes are, regular at [1] em ({!Theme.section-lengths}).
    [align] aligns it with the data areas of [f]: [`Left], the default, with
    their left edge, [`Center] on their middle and [`Right] with their right
    edge. Titles nest: [title a (title b f)] draws [a] above [b].

    Over a group of cells, a title on the left reads as that of the first cell.
    [~align:`Center], or a bold one, [title' Text.(bold (v s))], tells it apart.
    A figure in a grid beside a {!legend} alone is a cell too: title the grid to
    title the whole. *)

val title' : ?align:Text.Layout.halign -> Text.t -> t -> t
(** [title' ~align t f] is {!title} with the rich text [t]: [title s f] is
    [title' (Text.v s) f]. *)

val coord : Coord.t -> t -> t
(** [coord c f] draws the panels of [f] in the coordinate system [c]. A panel
    under no [coord] is drawn in the system its marks imply ({!Mark.v}), or else
    in [Coord.cartesian ()].

    {!resolve} raises [Invalid_argument] if a panel lies under two [coord] with
    unequal systems, or if two of its marks imply unequal systems and no [coord]
    is above it. *)

val clip : t -> t
(** [clip f] is [f] with the ink of each of its marks cut at each panel's box
    ({!section-panels}). In each panel a mark of [clip f] draws what it draws by
    default, its geometry cut at the domain, and paints only within the box, its
    edges included. So [layer [ dots; clip labels; frame () ]] cuts the texts of
    [labels] where they pass the panel's edges, and leaves the dots and the
    frame whole.

    [clip] changes no scale, guide, layout or id. It distributes to the marks of
    [f] through every combinator: [clip (layer fs)] draws what
    [layer (List.map clip fs)] draws, a clipped {!grid} cuts each cell's marks
    at their own panels, and {!layer} does not lift it, so [layer [ clip a; b ]]
    cuts the ink of [a] alone. [clip (clip f)] draws what [clip f] draws. It
    reaches no guide: axes, frames, headers, legends and titles are drawn whole,
    and a legend's swatches are in no panel. Nor does it reach the figure of an
    {!inset}, which is cut at its part of the panel. A mark whose picture's
    bounds ({!Picture.val-bounds}) lie in a panel's box draws the same picture
    there under [clip], so a figure whose ink lies in its panels draws as it
    does without [clip]. *)

val inset :
  ?fx:(string, string) channel ->
  ?fy:(string, string) channel ->
  at:Box2.t ->
  t ->
  t
(** [inset ~fx ~fy ~at f] is the figure [f] drawn over a panel, on the part [at]
    of its box in normalised positions:
    [layer [ curve; inset ~at:(Box2.v 0.5 0.5 0.5 0.5) tail ]] draws [tail],
    with its axes, legends and titles, on the upper right quarter of the panel
    of [curve]. Alone, it is an empty panel with [f] over it.

    [f] is a whole figure. It shares no scale with the figure around it
    ({!section-scopes}), and no {!share}, {!coord}, {!title} or {!clip} around
    the inset changes it. {!resolve} gives its {!bind}s the same view, {!layout}
    lays it out in the same theme as a {!Size.figure} of the size of its part,
    but for its title, which is set as that of a cell of a grid, and {!draw}
    paints it over the marks and guides of the panel. The theme's paper fills
    its part first and hides what lies there, and nothing of [f] is painted
    beyond.

    [fx] and [fy] are the facet channels of a mark ({!section-facets}), and [f]
    is drawn once in each panel where a row of them lies:
    [inset ~fx:(const "south") ~at f] is in the panel of ["south"] alone,
    [inset ~fx:(strings [| "south"; "west" |]) ~at f] in two panels, and
    [inset ~at f], whose one row lies in every panel, in each panel of its cell.
    A {!layer} repeats an inset over a grid. An inset takes no room and adds
    nothing to the scales of its panel but the categories that [fx] and [fy]
    hold as data: with a constant that names no panel, it is drawn nowhere, with
    a warning.

    Raises [Invalid_argument] if [at] is empty or passes the panel's box, from
    [(0, 0)] to [(1, 1)], or if [fx] and [fy] do not broadcast. {!layout} raises
    [Invalid_argument] if its part is too small for [f], naming a size of that
    part that holds it. *)

val name : string -> t -> t
(** [name s f] is [f] with the id segment [Field s] in place of its index
    ({!section-ids}), so that the ids in [f] stay the same when the siblings
    before it change.

    Raises [Invalid_argument] if [s] is empty, or is ["axis"], ["legend"],
    ["panel"] or ["cell"], the segments of generated nodes. {!resolve} raises
    [Invalid_argument] if two siblings have one name or a node has two. *)

val bind : 'a View.key -> ('a -> t) -> t
(** [bind k f] is the figure [f v], where [v] is the value of [k] in the view
    {!resolve} is given ({!View.get}). {!resolve} applies [f] once per call.

    {!resolve} raises [Invalid_argument] if the figure reads two keys of one
    name and different sorts, and warns about a value of the view that no key of
    its sort reads. *)

(** {1:guide_figures Guides as figures} *)

type side = [ `Left | `Right | `Top | `Bottom ]
(** The type for the sides of a panel or of a scope's figure. *)

val axis :
  ?side:side -> ?grid:bool -> ?show:bool -> ?title:string -> string -> t
(** [axis ~side ~grid ~show ~title name] is the axis of the position or facet
    scale [name] in each panel of the figures it is layered with, in place of
    the one the coordinate system generates ({!section-guides}). It draws
    nothing itself. Where:
    - [side] is the side of the panel it is drawn on. Defaults to the side the
      coordinate system gives the role reading the scale: under
      {!Coord.cartesian}, [`Bottom] for x and [`Left] for y; [`Top] for fx and
      [`Right] for fy.
    - [grid] says whether lines cross the panel at its ticks. Defaults to
      [false].
    - [show] says whether it is drawn at all. Defaults to [true].
    - [title] titles it in place of the titles of the scale's channels
      ({!section-guides}): [axis ~title:"time (s)" "x"]. Defaults to none.

    {!resolve} raises [Invalid_argument] if [name] names no position or facet
    scale of the panels it is layered with, if [side] is [`Left] or [`Right] for
    a scale that [x] reads or [`Top] or [`Bottom] for one that [y] reads, or if
    a panel holds two different axes for one scale. *)

val axis' :
  ?side:side -> ?grid:bool -> ?show:bool -> ?title:Text.t -> string -> t
(** [axis' ~side ~grid ~show ~title name] is {!axis} with the rich text [title]:
    [axis ~title:s name] is [axis' ~title:(Text.v s) name], and
    [axis' ~title:Text.(concat [ v "x"; sup (v "2") ]) "x"] titles x with x². *)

val frame : unit -> t
(** [frame ()] is the frame of each panel of the figures it is layered with: the
    axis line of each side of the panel that shows no axis, a side whose axis is
    hidden included, drawn as an axis draws its line, with the axes over the
    marks. So each side of a framed panel draws one line. It draws nothing
    itself and has no rows and no legend entry, and {!clip} does not reach it.
    [layer [ f; frame () ]] boxes the panels of [f]; a box in another colour is
    [rect ~stroke:(const c) ()]. *)

type corner = [ `Top_left | `Top_right | `Bottom_left | `Bottom_right ]
(** The type for the corners of a panel or of a scope's figure. *)

type inside = [ corner | side | `Center ]
(** The type for the places of a legend inside a data area: a corner, the
    middle of a side, or the centre. *)

val legend :
  ?side:[< side | `Inside of inside ] ->
  ?ncol:int ->
  ?show:bool ->
  ?title:string ->
  string ->
  t
(** [legend ~side ~ncol ~show ~title name] is the legend of the scales named
    [name] in the scope of the figures it is layered with, in place of the one
    generated for each ({!section-guides}), placed on [side] of those figures,
    [`Right] by default, drawn iff [show], [true] by default, and titled [title]
    in place of the titles of the scales' channels, by default none:
    [legend ~title:"seed" "color"].

    A cell of a {!grid} may hold a legend and no mark. The legend then lies in
    the cell, [`Inside `Top_left] by default, and the cell's tracks are as large
    as it needs: [span ~cols:2 (legend "color")] gives it the width of two
    columns. A scale that cells share may have a legend in each of several, such
    as a colour bar beside each of two images.

    A legend of entries sets them in rows filled from the left: one entry a row
    beside the panels and inside them, and as many as fit the side above or
    below them. With [ncol], every row but the last holds [ncol] entries, and a
    side the legend stands on is as long as its rows:
    [legend ~side:`Bottom ~ncol:3 "color"] sets three entries a row.

    With [`Inside p], the legend lies at the place [p] of the data area of a
    panel of those panels, [0.25] em from each edge [p] names and centred
    between the others, under the legends already there, its colour bar [8] em
    long: [`Top_right] in the top-right corner, [`Top] in the middle of the top
    edge and [`Center] in the middle. In a grid of panels, the panel is, among
    those of the rows nearest that place, the nearest in the columns, the
    earlier in reading order of two as near: the top-right panel of a grid of
    facets for [`Top_right], a panel of its middle row for [`Left], and in a
    grid whose last row is short, the last panel of that row for
    [`Bottom_right]. It takes no step and protrudes nowhere ({!layout}): that
    panel must be as large as the legend and its pads, so its tracks grow to
    hold it under {!Size.Panels}, and a {!Size.Page} too short for it raises in
    {!layout}. It is drawn under the marks, with the grid lines. No place is
    chosen for being empty:
    [layer [ f; legend ~side:(`Inside `Top_right) "color" ]].

    Raises [Invalid_argument] if [ncol] is less than [1]. {!resolve} raises
    [Invalid_argument] if [name] names no scale with a legend in that scope, if
    one cell holds two different legends for one scale, or if [ncol] is given
    for a colour bar. *)

val legend' :
  ?side:[< side | `Inside of inside ] ->
  ?ncol:int ->
  ?show:bool ->
  ?title:Text.t ->
  string ->
  t
(** [legend' ~side ~ncol ~show ~title name] is {!legend} with the rich text
    [title]: [legend ~title:s name] is [legend' ~title:(Text.v s) name]. *)

(** {1:presentation Sizes and themes} *)

(** Figure sizes.

    A size says, for each side, which length the caller fixes: the page's, or
    each data area's, the page growing to hold what protrudes. Lengths are in
    points; {!Size.mm} and {!Size.dpi} convert other units. *)
module Size : sig
  (** The type for what fixes the length of one side of a figure.

      - [Page l], the page is [l] points long. The tracks of the figure's grid
        share what gaps, protrusions and the margin leave, and {!layout} raises
        if that is less than they need, which is at least one em for a panel
        that draws a mark.
      - [Panels l], a track of weight [k] ({!grid}) is [k *. l] points long, and
        the page is as long as its tracks, gaps, protrusions and margin need. A
        track grows past that to hold a legend longer than it, or a word of a
        title, of a header or of the names along it, and a panel with an aspect
        sets its height from its width. *)
  type length = Page of float | Panels of float

  type t
  (** The type for sizes: a length per side. *)

  val v : width:length -> height:length -> t
  (** [v ~width ~height] is a figure of these sides.

      Raises [Invalid_argument] if a length is not finite and positive. *)

  val figure : float -> float -> t
  (** [figure w h] is [v ~width:(Page w) ~height:(Page h)]. *)

  val panels : float -> float -> t
  (** [panels w h] is [v ~width:(Panels w) ~height:(Panels h)]. *)

  val mm : float -> float
  (** [mm l] is [l] millimetres in points, [l *. 72. /. 25.4]. *)

  val dpi : float -> float
  (** [dpi d] is the density of [d] dots per inch, [d /. 72.] device pixels per
      point. *)

  val equal : t -> t -> bool
  (** [equal s s'] is [true] iff [s] and [s'] fix the same length to equal
      values. *)

  val pp : Format.formatter -> t -> unit
  (** [pp ppf s] formats [s] for debugging. *)
end

(** Themes.

    A theme is the presentation a figure does not state: the colours of ink,
    paper and marks, the faces text is set in, the base size every length
    derives from, the default colour schemes, and the locale numbers are written
    in. {!layout} reads it, and {!draw} reads it through the layout; {!resolve}
    does not, so fitted scales never depend on it. *)
module Theme : sig
  type t
  (** The type for themes. *)

  val v :
    ?ink:Color.t ->
    ?paper:Color.t ->
    ?accent:Color.t ->
    ?size:float ->
    ?fonts:Font.t list ->
    ?palette:Scheme.t ->
    ?scheme:Scheme.t ->
    ?locale:Locale.t ->
    unit ->
    t
  (** [v ~ink ~paper ~accent ~size ~fonts ~palette ~scheme ~locale ()] is the
      theme with:
      - [ink], the colour of text, axes and rules, of which labels and axes take
        a part ({!section-lengths}). Defaults to [Color.gray 0.1].
      - [paper], the colour {!draw} paints under the figure;
        {!Color.transparent} paints nothing. Defaults to {!Color.white}.
      - [accent], the colour of marks without a colour channel. Defaults to the
        first colour of [palette], so that a lone series and the first category
        agree.
      - [size], the base size in points, one em: the size of plain text and the
        unit of every other length ({!section-lengths}). Defaults to [10.].
      - [fonts], the faces text is set in, as {!Text.Layout.v} sets it: the
        first is the plain face, weight and slant select among them, and the
        others are fallbacks for the characters it lacks
        ({!Text.Layout.section-faces}). Defaults to the bundled faces
        [Font.[ regular; bold; italic; bold_italic; math ]]. A face of your own
        put before them, as in [~fonts:(mine :: fonts default)], sets the text
        and leaves them the characters it lacks.
      - [palette], the scheme of band scales that set none. Defaults to the
        {!Scheme.palette} of [#4e79a7], [#de7c09], [#e15759], [#60a09b],
        [#418837], [#b29100], [#9f6b92], [#d87984], [#936c56] and [#9d938e]:
        {!Scheme.tableau10} darkened to read on white paper. Each colour keeps
        its Oklch hue and contrasts with white at [3:1] or more, as marks must
        with their background. Neighbours, the colours of classes [i] and
        [i + 1] and the last and the first, are at an Oklab distance of [0.11]
        or more, and of [0.07] or more for viewers with protanopia or
        deuteranopia; any two colours are at [0.07] or more.
      - [scheme], the scheme of continuous scales that set none. Defaults to
        {!Scheme.viridis}.
      - [locale], the strings tick labels and the [text] role write numbers
        with. Defaults to {!Locale.default}.

      Raises [Invalid_argument] if [size] is not finite and positive or [fonts]
      is empty. *)

  val default : t
  (** [default] is [v ()]. *)

  (** {1:presets Presets}

      Presets are themes of {!v}, combined by their accessors. A dark theme for
      slides:
      {[
      Theme.(
        v ~ink:(ink dark) ~paper:(paper dark) ~palette:(palette dark)
          ~scheme:(scheme dark) ~size:(size talk) ())
      ]} *)

  val dark : t
  (** [dark] is light ink on dark paper:
      {[
      v ~ink:(Color.gray 0.92) ~paper:(Color.gray 0.1) ~palette:Scheme.tableau10
        ~scheme ()
      ]}
      Every colour of {!Scheme.tableau10} contrasts with the paper at [3:1] or
      more, and its colours are as far apart as those of {!v}'s default palette.
      [scheme] is the ramp ({!Scheme.ramp}) of the colours of {!Scheme.viridis}
      at [0.4], [0.45], …, [1.], which contrast with the paper at [3:1] or more.
  *)

  val talk : t
  (** [talk] is [v ~size:16. ()], for slides: text and every length derived from
      the base size ({!section-lengths}) are [1.6] times the default's, so a
      figure at [Size.figure (1.6 *. w) (1.6 *. h)] is the default one at
      [Size.figure w h] enlarged. *)

  val poster : t
  (** [poster] is [v ~size:20. ()], for posters: text and every length derived
      from the base size are twice the default's. *)

  (** {1:accessors Accessors} *)

  val ink : t -> Color.t
  (** [ink th] is the ink of [th]. *)

  val paper : t -> Color.t
  (** [paper th] is the paper of [th]. *)

  val accent : t -> Color.t
  (** [accent th] is the accent of [th]. *)

  val size : t -> float
  (** [size th] is the base size of [th], in points. *)

  val fonts : t -> Font.t list
  (** [fonts th] is the faces of [th]. *)

  val palette : t -> Scheme.t
  (** [palette th] is the scheme of band scales of [th]. *)

  val scheme : t -> Scheme.t
  (** [scheme th] is the scheme of continuous scales of [th]. *)

  val locale : t -> Locale.t
  (** [locale th] is the locale of [th]. *)

  (** {1:lengths Derived lengths}

      Every other length a figure needs is a multiple of the base size, so a
      theme of size [8.] sets a figure for a paper column: tick labels, legend
      entries and facet headers at [0.9] em, titles at [1] em, and the title of
      the whole figure at [1.2] em in bold; ticks [0.35] em long, or [0.2] em
      without a label, and [0.25] em from their labels, facet headers [0.25] em
      from their panels, the labels of one axis or legend at least [0.5] em
      apart, and titles [0.5] em from what they title; ticks aiming to lie [5]
      em apart on x axes and colour bars and [3.5] em apart on y axes, fewer if
      their labels would fill more than half the axis
      ({!Hugin_kit.Ticks.choose}); legend swatches [0.8] em square, or [1.5] em
      long for a legend that a [stroke], [dash] or [width] channel reads, or as
      large as the largest circle of a legend of areas, [0.25] em from their
      labels, in rows [0.4] em apart, and colour bars [1] em wide; axis lines,
      ticks and the outlines of marks [0.08] em wide, an axis line running past
      the ends of its side by half that, so that two meet in a whole corner, and
      grid lines [0.06] em wide; lines and rules [0.15] em wide; dots of the
      area of a circle [0.6] em across; [1] em between a legend and what it
      stands beside, and between the panels of a mark's facets beyond what they
      protrude, as {!val-grid} adds between cells; and a margin of [0.5] em
      around the page.

      Text and axes are in the ink, their lesser parts at a fraction of its
      opacity: tick and legend labels at [0.75], axis lines and ticks at [0.6],
      one tone where they meet, and grid lines at [0.2]. Titles and facet
      headers take the ink whole.

      {1:ranges Ranges}

      The ranges a role maps normalised values into are those its scale's
      specification sets, and otherwise: colours by the theme's [scheme] on a
      continuous scale and its [palette] on a band scale; symbols by
      {!Symbol.filled} or {!Symbol.stroked}, as {!dot} says; dash patterns by
      {!Dash.all}; sizes from area [0.] to the area of a circle [1.5] em across,
      the [size] role implying [zero] on its scale since an area is a magnitude;
      widths from [0.05] to [0.5] em; opacities from [0.] to [1.], the
      normalised value clamped into \[[0];[1]\]; positions by the coordinate
      system, a bar's band position implying padding [0.2] of a step on its band
      scale ({!rect}), so that bars stand apart. *)

  (** {1:comparing Comparing and formatting} *)

  val equal : t -> t -> bool
  (** [equal th th'] is [true] iff [th] and [th'] have equal colours, sizes,
      locales, schemes ({!Scheme.equal}) and lists of faces ({!Font.equal}). *)

  val pp : Format.formatter -> t -> unit
  (** [pp ppf th] formats [th] for debugging. *)
end

(** {1:extending Extending}

    A mark is a list of channel bindings and a function that draws one panel's
    rows. The built-in marks are written with these modules. {!contour} and
    {!isoline} take one thing more: {!draw} warns for them of a field without a
    position, whose rows, all dropped, no draw function sees. *)

(** Roles.

    A role is a mark's slot for a channel ({!section-roles}). It is identified
    by its name, and a parameter ({!Role.param}) by its name and the call that
    made it. *)
module Role : sig
  type ('d, 'r) t
  (** The type for roles taking channels of domain values ['d] and range ['r].
  *)

  (** {1:positions Positions} *)

  val x : ('d, float) t
  (** [x] is the horizontal position. *)

  val x2 : ('d, float) t
  (** [x2] is the other end of a horizontal extent, on the scale of {!x}. *)

  val y : ('d, float) t
  (** [y] is the vertical position. *)

  val y2 : ('d, float) t
  (** [y2] is the other end of a vertical extent, on the scale of {!y}. *)

  (** {1:appearance Appearance} *)

  val fill : ('d, Color.t) t
  (** [fill] is the colour that fills shapes and glyphs. *)

  val stroke : ('d, Color.t) t
  (** [stroke] is the colour that draws lines and outlines. *)

  val opacity : ('d, float) t
  (** [opacity] is an opacity in \[[0];[1]\]. *)

  val size : (float, float) t
  (** [size] is an area, in square points. *)

  val width : ('d, float) t
  (** [width] is a line width, in points. *)

  val symbol : (string, Symbol.t) t
  (** [symbol] is a marker shape. *)

  val dash : (string, Dash.t) t
  (** [dash] is a dash pattern. *)

  val text : ('d, Text.t) t
  (** [text] is a text. It reads no scale ({!Hugin.section-roles}). *)

  (** {1:facets Facets} *)

  val fx : (string, string) t
  (** [fx] is the column of facet panels. *)

  val fy : (string, string) t
  (** [fy] is the row of facet panels. *)

  (** {1:values Values} *)

  val value : name:string -> (float, float) t
  (** [value ~name] is the role [name] whose values are the quantities of its
      channel as they are: it reads no scale, contributes to no domain and
      yields no guide, so a channel given to it has neither a [scale] nor a
      [title] ({!Mark.v}). It gives a draw function values that are neither
      positions nor colours, such as a cart's angle.

      Raises [Invalid_argument] if [name] is empty or is the name of a role
      above. *)

  val param : name:string -> equal:('r -> 'r -> bool) -> (unit, 'r) t
  (** [param ~name ~equal] is a new role [name] for a parameter of a mark, a
      value of any type: its domain [unit] holds no data, so only {!const} binds
      it, and {!Mark.get} gives the constant once per row. It reads no scale,
      contributes to no domain and yields no guide. Figure equality ({!equal})
      compares its constants with [equal], so a mark that keeps a curve or a
      tensor this way is equal to itself rebuilt.

      Each call makes another role, which {!Mark.get} does not confuse with one
      of the same name, and which makes a mark unequal to one made with another:
      a mark makes its parameters once, at the top level.

      Raises [Invalid_argument] if [name] is empty or is the name of a role
      above. *)
end

(** Marks.

    {!Mark.v} makes a mark from channel bindings and a draw function. Only
    {!centers} is read when a mark is made: {!draw} reads each binding's data,
    reduced where it lives, and calls the draw function once for each panel the
    mark has a row to draw in, with that panel's rows. *)
module Mark : sig
  (** {1:channels Channels}

      What a mark reads of the channels it is given, to choose what it binds. *)

  val kind : ('d, 'r) channel -> 'd Scale.kind option
  (** [kind c] is the kind of the scale that reads the data of [c], or [None] if
      [c] is a constant. A mark chooses with it what it implies on that scale
      ({!bind}). *)

  val edges_axis : ('d, 'r) channel -> int option
  (** [edges_axis c] is [Some k] if [c] is given by {!Hugin.edges} or
      {!Hugin.centers} along the axis [k], under its {!Hugin.map_range}s, and
      [None] otherwise. [k] is as given to {!Hugin.edges} and {!Hugin.index},
      and counts from the last for other centres. {!rect} takes an [x] of edges
      for the ends of a cell. *)

  val varies : int array -> ('d, 'r) channel -> int -> bool
  (** [varies shape c a] is [true] iff the values of [c] can differ along the
      axis [a] of a mark of shape [shape] ({!broadcast}), [a] counting from the
      last axis if negative: a tensor or an array whose dimension aligned with
      [a] exceeds [1], a {!Hugin.index} or a {!Hugin.dim} of the axis [a] if its
      length exceeds [1], {!Hugin.edges} along [a] if its length exceeds [1], or
      a {!Hugin.within} either of whose channels can. It is [false] for a
      constant and if [shape] has no axis [a]. *)

  (** {1:bindings Bindings} *)

  type binding
  (** The type for channels bound to roles. *)

  val bind :
    ?imply:'d Scale.t ->
    ?stack:Stack.offset ->
    ('d, 'r) Role.t ->
    ('d, 'r) channel ->
    binding
  (** [bind ~imply ~stack r c] binds the channel [c] to the role [r], where:
      - [imply] is the specification whose properties the mark implies on the
        scale [c] reads ({!Hugin.section-merging}), of the kind of [c]'s data;
        its name and transform are ignored, and so is [imply] if [c] is a
        constant. {!rect} and {!rule} bind a length with
        [~imply:(Scale.linear ~zero:true ())], and {!rect} the band position of
        a bar with [~imply:(Scale.band ~padding:0.2 ())].
      - [stack] makes [c], quantities bound to [x] or [y], a {e stacked}
        length. In each panel the rows that share their value of the mark's
        other position, [y] for [x] and [x] for [y], and their facet
        categories form a {e column}, one per panel if the other position is
        unbound, and the lengths of a column are laid end to end in the order of
        their rows by {!Stack.intervals} with the offset [stack]: those that are
        not negative upward from [0.], the negative ones downward. A dropped row
        ({!Hugin.section-missing}) stacks nothing, and a row whose end its
        scale cannot place is dropped. A start it cannot place, such as the
        zero a pile starts from on a log scale, is clamped into the domain, as
        a length's zero is. The scale [c] reads is fitted to the ends of the
        rows and the starts it places, {!extent} gives each row its interval,
        and {!get}, {!normalized} and {!positions} its end. Unset, [c] is not
        stacked.

      Raises [Invalid_argument] if [stack] is given and [r] is neither [x] nor
      [y] or [c] holds no quantities. *)

  (** {1:rows Rows}

      The rows of a mark in one panel are those its facet channels put there, in
      the order of their data, without the {e dropped} ones
      ({!Hugin.section-missing}). So a draw function meets no missing value but
      a colour, which is then its scale's unknown colour, and there is a row, or
      it is not called. {!index} gives each row's datum, and {!series} the runs
      that dropped rows cut a line into.

      A panel's normalised positions run over the unit square of its box, from
      its bottom left corner. The panel maps the domain of each scale onto its
      side less the scale's rooms ({!Hugin.section-panels}), so a mark's
      {e domain} is a box in the square: along an axis on which it positions on
      a scale, the image of that scale's domain, and the whole side along
      another. A draw function cuts geometry at it and leaves ink whole: it
      joins {!positions} into paths and gives them to {!project}, which cuts
      them at the domain's edges, and places symbols and texts at {!points},
      which are [nan] outside it: {!Picture.stamp} and {!Path} skip those. Ink
      is cut only where it has no geometry to cut, as {!image} cuts an image at
      the domain. Such a function draws rightly under {!Hugin.clip} too, where
      {!draw} cuts its picture at the panel's box. Rows are valid only during
      the call of the function given them. *)

  type rows
  (** The type for the rows of a mark in one panel. *)

  val id : rows -> id
  (** [id rows] is the id of the mark, or of the legend in a swatch ({!v}). *)

  val length : rows -> int
  (** [length rows] is the number of rows of [rows]. *)

  val shape : rows -> int array
  (** [shape rows] is the shape of the mark ({!Hugin.section-data}). *)

  val index : rows -> int array
  (** [index rows] is the datum of each row, as its index in the mark's shape
      flattened in row-major order. Rows keep their data's indices through
      reductions. *)

  val get : rows -> ('d, 'r) Role.t -> 'r array option
  (** [get rows r] is [Some vs], the value of each row for the role [r] in its
      range, positions in the panel's normalised positions and a constant
      repeated, or [None] if the mark binds no channel to [r]. A missing colour
      is the unknown colour of its scale. The array is fresh. *)

  val normalized : rows -> ('d, 'r) Role.t -> float array option
  (** [normalized rows r] is [Some us], the value of each row for the role [r]
      normalised by its scale, before the role's range and {!map_range}, or
      [None] if [r] is unbound, bound to a constant or reads no scale. A value
      beyond the domain is below [0.] or above [1.], even on a scale that
      clamps: {!range} clamps it. So a curve traced between rows, such as the
      edge of a {!contour}'s step, crosses where it does without [clamp]. The
      array is fresh. *)

  val range : rows -> ('d, 'r) Role.t -> (float -> 'r) option
  (** [range rows r] is [Some f] if [r] is bound to a channel that reads a
      scale, and [None] if it is unbound, bound to a constant or reads no scale.
      [f u] is the value of [r] at the normalised value [u], mapped by the
      channel's {!map_range}, a scale that clamps first clamping [u] into
      \[[0];[1]\]. The scale's specification or else the theme sets the range
      ({!Hugin.section-roles}).

      A position gives the point [u] of the image of the domain in the panel's
      normalised positions. On a band scale, positions, widths and opacities use
      [u] directly, even in the outer padding. Other roles on a band scale take
      the value of the category whose step holds [u] ({!Scale.invert}).

      For [nan], or where a role needs a category and no step holds [u], [f u]
      is the unknown colour of the scale for a colour, [nan] for a float, and
      the scale's first symbol or dash pattern, without applying {!map_range}.
      With [range rows r = Some f], [get rows r] is
      [Option.map (Array.map f) (normalized rows r)]. *)

  val scale : rows -> [ `X | `Y ] -> 'd Scale.kind -> 'd Scale.t option
  (** [scale rows `X k] is [Some s], the fitted scale ({!Resolved.scale}) that
      the channels on x of the panel read, if it has kind [k], whether or not
      the mark binds [x], and [None] if they read none or one of another kind,
      as in a swatch. [scale rows `Y k] is likewise on y. *)

  val ticks : rows -> ('d, 'r) Role.t -> float array option
  (** [ticks rows r] is [Some us], the normalised positions of the major ticks
      that {!layout} froze for the scale [r] reads, in increasing order, whether
      or not a guide shows them, or [None] if [r] is unbound, bound to a
      constant or reads no scale. On a reversed scale the ticks' values decrease
      along [us]. For a position, {!range} maps them into the panel. The array
      is fresh. *)

  val levels : rows -> ('d, 'r) Role.t -> float array option
  (** [levels rows r] is [Some us], the normalised levels of the scale [r] reads
      if it steps ({!Scale.linear}), from [0.] to [1.] in increasing order, or
      [None] if it doesn't step or if [r] is unbound, bound to a constant or
      reads no scale. {!range} is constant between consecutive levels. A mark
      that draws the steps themselves has {!bind} imply [steps] on its scale.
      The array is fresh. *)

  val normalize : rows -> (float, 'r) Role.t -> (float -> float) option
  (** [normalize rows r] is [Some f] if [r] is bound to a channel that reads a
      quantitative scale, and [None] otherwise. [f v] is the value [v], in the
      units of the data, normalised by that scale ({!Scale.normalize}) as if it
      did not clamp: it places a value that no row holds, such as the level of a
      line, beyond the domain too. *)

  val positions : rows -> float array * float array
  (** [positions rows] is [(us, vs)], row [i] being at the normalised position
      [(us.(i), vs.(i))] in the panel's normalised positions: its [x] and [y]
      ({!get}), [0.5] for a position the mark does not bind, the centre of its
      band on a band scale, the end of its interval for a stacked position
      ({!bind}) and the middle of its cell for a position given by edges
      ({!Hugin.edges}). A position outside the domain is kept. The arrays are
      fresh. *)

  val points : rows -> float array * float array
  (** [points rows] is [(xs, ys)], row [i] being at [(xs.(i), ys.(i))] in points
      on the page: its {!positions} mapped by the panel's projection. A row
      whose position lies outside the domain is at [(nan, nan)]. The arrays are
      fresh. *)

  val extent : rows -> [ `X | `Y ] -> float array * float array
  (** [extent rows `X] is [(a, b)], the interval of the panel's normalised
      positions each row covers along x, from [a.(i)] to [b.(i)] in either
      order:
      - if the mark binds [x2], the hull of the extents of [x] and [x2], each
        its band on a band scale and its value otherwise;
      - if [x] is stacked ({!bind}), the interval its stack gives the row, from
        its start to its end;
      - otherwise, if [x] reads a band scale, its band;
      - otherwise, if [x] reads a quantitative scale, a {e length}: from the
        normalised value of [0.] clamped into the domain, which is the domain's
        lower end on a log scale, to [x];
      - for [x] on a temporal scale and for a constant [x], from [x] to [x];
      - if the mark binds no [x], from [0.] to [1.].

      Ends outside the domain are kept. [extent rows `Y] is likewise along y,
      with [y] and [y2]. The arrays are fresh. *)

  val edges : rows -> [ `X | `Y ] -> int option
  (** [edges rows `X] is [Some k] if the mark's [x] is given by edges
      ({!Hugin.edges}) along its axis [k], counted from the first, and [None]
      otherwise and in a swatch ({!v}). Rows whose {!index}es differ by one
      along [k] and agree on every other axis are then neighbours along x, and
      the [x2] of the first is the [x] of the second, the same float. The mark
      binds [x2] itself, so {!get} gives each cell's near edge for [x] and its
      far edge for [x2]. [edges rows `Y] is likewise along y. *)

  val projection : rows -> Coord.projection
  (** [projection rows] is the panel's projection, which puts the normalised
      position [(x, y)] at [Coord.point (projection rows) x y] on the page. *)

  val panel_domain : rows -> Box2.t
  (** [panel_domain rows] is the panel's domain: the box of normalised positions
      onto which the panel maps the domains of the scales its axes show, the
      unit square less their rooms ({!Hugin.section-panels}), and the unit
      square in a swatch. Along an axis on which the mark positions on a scale,
      it is the mark's domain, at which {!project} cuts; along another, the
      mark's domain is the whole side. *)

  val project : rows -> Path.t -> Path.t
  (** [project rows p] is [p], given in the panel's normalised positions, cut at
      the domain's edges ({!Path.crop}) and mapped into points on the page by
      the panel's projection: an open subpath keeps its pieces within the
      domain, and a closed one the part of its region there, so fill a path
      closed. A cut closed subpath runs along the domain's edges where its
      region leaves the domain, and a stroke draws those runs. To outline a
      shape without them, stroke its boundary as open subpaths, which keep their
      pieces within the domain. Where the projection is not affine, segments are
      subdivided so that the path follows it. Under {!Coord.cartesian} the cut
      path is mapped by one affine map ({!Path.transform}), which scales both
      axes by positive factors, so a path keeps the sense of its arcs and the
      orientation of its closed subpaths. *)

  val series : rows -> rows list list
  (** [series rows] is [rows] split into {e series}, each given as its {e runs}:
      two rows are in one series iff they have the same index along every axis
      of the mark's shape but the last and the same category in every channel
      that reads a band scale and is bound to a role other than [x], [x2], [y]
      and [y2], a missing category counting as one of its own. A dropped row
      between two rows of a series parts them into two runs, where a line
      breaks. Series are in the order of their first rows and keep their rows in
      order, and neither a series nor a run is empty. *)

  val theme : rows -> Theme.t
  (** [theme rows] is the theme of the layout being drawn. *)

  val text :
    ?halign:Text.Layout.halign ->
    ?valign:Text.Layout.valign ->
    rows ->
    Color.t ->
    P2.t ->
    Text.t ->
    Picture.t
  (** [text ~halign ~valign rows c pt s] draws [s] set in the faces of the theme
      at its base size, aligned about the point [pt] of the page by [halign] and
      [valign] ({!Text.Layout.section-alignment}), [`Center] and [`Middle] by
      default, its characters without a colour of their own painted with [c]. A
      character that no face has is drawn as its face's [.notdef] glyph, with a
      warning ({!warn}), and a script that needs shaping ({!Text.needs_shaping})
      letter by letter, with another. *)

  val warn : rows -> string -> unit
  (** [warn rows msg] adds the warning [msg], about the mark's data, to the
      warnings of the drawing ({!Drawing.warnings}), under the mark's id. *)

  (** {1:reducers Reducers}

      A reducer draws a mark's rows in its stead when they are many for the
      density {!draw} is given. {!m4} and {!cells} choose rows where the data
      lives, before they are read; {!raster} reads the rows and paints them
      once. A reducer applies only to the marks that name it ({!v}), and draws
      what the mark draws from every row, within what each states.

      Every mark's picture is then {e gathered}: an image outside a transform or
      a stamp ({!Picture.image}) with more than 4 cells per device pixel along
      an axis is replaced by the cells that raster output samples at the
      density, gathered where they live, painted over the device pixels its box
      reaches. It draws what the image draws. *)

  type reducer
  (** The type for reducers. *)

  val m4 : reducer
  (** [m4] keeps, of the series ({!series}) whose channels other than their
      positions and facets are constant along them, when they have more than
      four rows per device-pixel column of the panel and per run, the first,
      last, lowest and highest rows of each run of consecutive rows whose [x]
      lies in one column, and the breaks where rows are dropped. Columns are the
      device pixels at the density {!draw} is given, cut at the ends of the x
      domain, where the path is cut; the rows beyond the panel's pixels make one
      column on each side. The domain's ends lie in it, and a row on another
      edge of a column lies in the column after. Only the rows in the panel make
      runs: the rows of a series that its facets put in other panels neither
      join nor split them. It applies when [x] and [y] read continuous scales
      that alone place the rows, with no {!map_range} and no stack ({!bind}),
      the projection is affine and the mark binds no [dash] other than
      [const Dash.solid].

      A mark naming it strokes each series as a path through its points, whose
      piece between two consecutive points depends on those two points alone and
      stays within their bounding box, and that breaks at dropped rows. The
      reduced path then inks the pixels the whole path inks, within one pixel;
      the coverage of a pixel may differ for a line thinner than a column. *)

  val cells : reducer
  (** [cells] draws a panel's rows as one image whose pixels are their cells,
      when the projection is affine, [x] and [y] read band scales without
      padding and under no {!map_range}, the mark binds no [x2], [y2] or
      [stroke], no two rows share a cell, and the cells are at most a million or
      64 for each row; a cell no row covers paints nothing. Past 4 cells per
      device pixel along either axis, only the cells that raster output samples
      are gathered and read. A mark naming it fills the rectangle of each row's
      extents ({!extent}) with its [fill] at its [opacity] and draws nothing
      else, so the image is exactly its drawing. *)

  val raster : reducer
  (** [raster] draws a panel's picture of the mark as one image painted by the
      raster renderer at the density, over the device pixels the picture reaches
      ({!Picture.val-bounds}), that picture cut at the panel's box under
      {!Hugin.clip}, when the mark has more than 20,000 rows in the panel or
      more rows than the panel has device pixels, whatever the output. Rows are
      painted in their order, so the image is what the picture paints, each
      component rounded to a level. Composited onto a raster page, which rounds
      again, it is within one level of the picture drawn there directly. Its tag
      names no row ({!Picture.type-rows}): no part of the image is a row's, and
      a page would hold more text naming them than pixels. *)

  (** {1:making Making marks} *)

  type reach
  (** The type for how far a mark's ink goes past the positions of its rows, for
      which panels keep room ({!Hugin.section-panels}). *)

  val past : (rows -> float) -> reach
  (** [past f] is ink that goes at most [f row] points past the positions and
      extents of any row, on any side. {!layout} calls [f] for each symbol of
      the mark's symbol scale, or once if it has none, on one row in which each
      role of float range that reads a scale takes the larger end of its range,
      colour roles that read a scale take the ink at half its opacity, constants
      keep theirs, and other roles, positions included, are unbound, and takes
      the greatest result. It calls [f] so in each panel of the mark, and again
      each time it lays the figure out, so [f] must be pure, and it must not
      decrease when a role of float range grows. A result that is not a positive
      float, [nan] and [infinity] included, is no reach. *)

  val drawn : reach
  (** [drawn] is the ink that each row draws about its point ({!points}), such
      as a text's. {!layout} calls the mark's [draw] on each row alone, in a
      panel of one point by one, and reads the bounds of its picture. So [draw]
      must be pure, and a row's picture must move with its point and depend on
      nothing else of the panel or of the other rows. *)

  val broadcast : ?shape:int array -> binding list -> int array
  (** [broadcast ~shape bindings] is the shape of the mark that
      [v ~shape bindings] makes: [shape], by default [[||]], and the shapes of
      the channels broadcast together ({!Hugin.section-data}).

      Raises [Invalid_argument] if [shape] has a negative dimension, if the
      channels and [shape] do not broadcast, if a {!Hugin.dim} or a
      {!Hugin.index} does not fit their shape, or if a position given by
      {!Hugin.edges} breaks a rule it states. *)

  val v :
    name:string ->
    ?reduce:reducer ->
    ?coord:Coord.t ->
    ?shape:int array ->
    ?swatch:(rows -> Picture.t) ->
    ?reach:reach ->
    binding list ->
    (rows -> Picture.t) ->
    t
  (** [v ~name ~reduce ~coord ~shape ~swatch ~reach bindings draw] is the mark
      [name] of the channels [bindings], where [draw rows] is its picture in a
      panel for that panel's rows, in points on the page. [draw] applies every
      role it binds, [opacity] included, and cuts its geometry at its domain
      ({!section-rows}). {!draw} only selects each panel's rows, gathers the
      picture's large images ({!section-reducers}) and tags the picture with the
      mark's id and rows ({!Picture.val-tag}), instance by instance if it is a
      stamp of one instance per row. It clips the picture of a mark under
      {!Hugin.clip} at the panel's box, over the tag, and nothing else, so ink
      drawn from a row inside the domain shows whole by default. Other arguments
      are:
      - [name], the kind of mark in messages and printed forms, such as ["dot"]
        or ["fehu.cart"].
      - [reduce], the reducer that may draw the mark's rows. Unset, rows are
        never reduced.
      - [coord], the coordinate system the mark implies for the panels it is
        drawn in, which a {!val-coord} above it overrides. Under no [coord], two
        marks of a panel that imply unequal systems make {!Hugin.resolve} raise,
        so a mark that draws in pixels over an {!image} implies
        [Coord.cartesian ~aspect:1. ~axes:false ()], as [image] does.
      - [shape], the shape of the mark's data where its channels do not state
        it, such as the datum axes of {!image}. It broadcasts with the shapes of
        the channels ({!Hugin.section-data}). Defaults to [[||]].
      - [swatch], the picture of a legend entry. It is called with one row in
        the box of its legend's swatches ({!Theme.section-lengths}), onto which
        the projection maps the unit square, and in which the roles that read
        the legend's scale take the entry's value, constants keep theirs, colour
        roles bound to other data take the ink at half its opacity, and other
        roles are unbound, so that its point is the box's centre ({!points}) and
        its extents span the box ({!extent}). For the entry [k] of a legend of
        [n] entries, the rows have the shape [[|n|]], the index [[|k|]] and the
        legend's id ({!Hugin.section-ids}), with which {!draw} tags the swatch.
        Unset, the roles of the row give it: a symbol, as {!dot} draws, if it
        binds [symbol] or [size], else a box, as {!rect} draws, if it binds
        [fill], else a segment across the box, as {!rule} draws. [draw] is not
        called, so a mark whose picture needs its own roles has keys all the
        same.
      - [reach], how far the ink of its rows goes past their positions, for the
        rooms of its panels ({!Hugin.section-panels}). Unset, the panel keeps no
        room for the mark, and its ink may cross the panel's edges.

      Raises [Invalid_argument] if:
      - [name] is empty;
      - two bindings bind one role or roles of one name;
      - [x2] is bound without [x] or [y2] without [y];
      - [x] and [x2], or [y] and [y2], are bound to channels of two
        {{!kind}kinds};
      - [x] is stacked and [x2] bound, [y] is stacked and [y2] bound, or both
        [x] and [y] are stacked ({!bind});
      - a channel with a [scale] or a [title] is bound to a role that reads no
        scale, [text] or a {!Role.value};
      - [shape] has a negative dimension;
      - the channels and [shape] do not broadcast, or a {!Hugin.dim} or a
        {!Hugin.index} does not fit their shape ({!Hugin.section-data});
      - a position given by {!Hugin.edges} breaks a rule it states;
      - a constant lies outside its role's range ({!Hugin.section-missing}). *)
end

(** {1:stages Stages} *)

(** Resolved figures.

    A resolved figure is a figure with its view applied, its {!bind}s evaluated,
    its ids assigned, its scopes formed and its composition checked, and every
    scale fitted to its data, which was summarised where it lives. It holds no
    size and no theme. *)
module Resolved : sig
  type t
  (** The type for resolved figures. *)

  val scale : ?at:id -> t -> 'd Scale.t -> 'd Scale.t
  (** [scale ~at r s] is the scale named like [s], of the kind of [s], in the
      scope that holds the node [at] ({!Hugin.section-scopes}), the root by
      default, fitted: its domain set and its [nice] and [zero] unset
      ({!Scale.fit}), and its other properties those its channels merged,
      implied ones included. Given to another figure, it normalises as it does
      in [r] and carries the ranges it states. So a zoomed scale has its zoomed
      domain ({!View.zoom}), and a band scale read by [y] has the [reverse] that
      [y] implies, which reverses x where the scale is given to [x]. A scale
      that steps at its ticks takes those of the figure that draws it, so
      another figure, of another size or theme, may step it elsewhere. Only the
      name and kind of [s] are read: [scale r (Scale.linear ~name:"color" ())]
      is the fitted quantitative ["color"].

      Raises [Invalid_argument] if [s] is unnamed, if no node of [r] has the id
      [at], if no scope of the name of [s] holds [at], or if its scope has no
      scale of that name and kind. *)

  val warnings : t -> warning list
  (** [warnings r] is the warnings of resolving, in the order of the nodes they
      are about in the figure, a generated node in the place of the node it lies
      under, then those about values of the view that no key reads. *)

  val equal : t -> t -> bool
  (** [equal r r'] is [true] iff [r] and [r'] resolve {!Hugin.equal} figures
      under {!View.equal} views to the same scopes, {!Scale.equal} fitted scales
      and equal warnings. The figures that {!bind} returns are not compared:
      they are functions of the figure and the view. *)

  val pp : Format.formatter -> t -> unit
  (** [pp ppf r] formats the scopes of [r], their fitted scales and the
      warnings, for debugging and baselines. *)
end

(** Laid-out figures.

    A laid-out figure is a resolved figure on a page: its text measured with the
    theme's faces, its ticks chosen and frozen, its guides built, its grid
    solved and each panel's projection fixed. *)
module Layout : sig
  type t
  (** The type for laid-out figures. *)

  type panel = {
    id : id;  (** The id of the panel ({!Hugin.section-ids}). *)
    box : Box2.t;  (** The data area, in points on the page. *)
    domain : Box2.t;
        (** The part of [box] onto which the panel maps the domains of the
            scales its axes show: [box] less their rooms
            ({!Hugin.section-panels}). *)
    projection : Coord.projection;  (** The panel's projection. *)
  }
  (** The type for panels. *)

  val size : t -> float * float
  (** [size l] is the width and height of the figure, in points. *)

  val panels : t -> panel list
  (** [panels l] is the panels of [l], in the order of the figure, then those of
      each {!inset}, which have one id wherever it is repeated. *)

  val warnings : t -> warning list
  (** [warnings l] is the warnings of resolving ({!Resolved.warnings}), then
      those of laying out, in the order of the figure, then of its insets. A
      warning repeated is kept once. *)

  val equal : t -> t -> bool
  (** [equal l l'] is [true] iff [l] and [l'] lay out {!Resolved.equal} figures
      in {!Theme.equal} themes and have equal sizes, panels of equal ids, boxes
      and coordinate systems, equal frozen ticks, guides, headers and titles of
      equal contents in equal boxes, and equal warnings. Equal layouts draw
      {!Drawing.equal} drawings at one density. *)

  val pp : Format.formatter -> t -> unit
  (** [pp ppf l] formats the page size, panels, ticks and guides of [l] and the
      warnings, for debugging and baselines. *)
end

(** Drawings.

    A drawing is a laid-out figure drawn at a density: its marks reduced, read
    and drawn, painted over the theme's paper with every mark, panel, axis,
    frame, header and legend tagged with its id, and each legend swatch with its
    legend's id and entry ({!Mark.v}). Figure titles are untagged. *)
module Drawing : sig
  type t
  (** The type for drawings. *)

  val renderable : t -> Renderable.t
  (** [renderable d] is the picture of [d] on a page of the figure's size: the
      paper, then the panels' marks, the guides and the titles, then each
      {!inset} likewise. *)

  val warnings : t -> warning list
  (** [warnings d] is the warnings of laying out ({!Layout.warnings}), then
      those of drawing the marks, in the order of the figure, then those of
      drawing the legends' swatches, side legends before inside ones. A warning
      repeated is kept once. *)

  val equal : t -> t -> bool
  (** [equal d d'] is [true] iff [d] and [d'] have equal warnings and
      {!Renderable.equal} renderables. A drawing drawn again is equal to the
      first. *)

  val pp : Format.formatter -> t -> unit
  (** [pp ppf d] formats [d] for debugging. *)
end

val resolve : ?prev:Resolved.t -> ?view:View.t -> t -> Resolved.t
(** [resolve ~prev ~view f] is [f] resolved under [view], {!View.empty} by
    default: its {!bind}s evaluated, its ids assigned, its scopes formed and its
    composition checked, then every scale's specification merged and fitted to
    summaries of its marks' data computed where their tensors live, categorical
    scales first. It reads neither size, theme nor density.

    With [prev], the result is [prev] if [f] is {!equal} to the figure [prev]
    resolved and [view] to its view, and [f] resolved again otherwise: it is
    {!Resolved.equal} to [resolve ~view f]. Figures compare tensors physically,
    so a tensor changed in place between two resolves is not seen.

    Raises [Invalid_argument], naming the nodes at fault, on the composition
    errors and conflicts that {!layer}, {!grid}, {!span}, {!share}, {!coord},
    {!name}, {!bind}, {!axis}, {!legend}, {!section-names} and
    {!section-merging} state, and as reading a tensor raises
    ({!section-conventions}). *)

val layout :
  ?prev:Layout.t -> ?theme:Theme.t -> Size.t -> Resolved.t -> Layout.t
(** [layout ~prev ~theme size r] lays [r] out at [size] in [theme],
    {!Theme.default} by default: it measures text in the theme's faces, chooses
    and freezes the ticks of each guide, solves the grid, places the guides and
    builds each panel's projection.

    Ticks are chosen by their measured labels ({!Hugin_kit.Ticks.choose}) along
    the images of their scales' domains, at the lengths a solve with the guides
    of a first choice gives, that choice being made at the lengths a solve
    without guides gives. A side's rooms ({!section-panels}) are a least length
    of its track: under {!Size.Panels} the track grows, and a {!Size.Page} too
    short for them raises. On a {!Size.Page}, a panel that draws a mark also
    leaves its rows, between its rooms, a width and a height of at least one em,
    as long as its text is high, below which a mark across the whole panel is no
    larger than a letter; an empty cell may be thinner. A panel with an aspect
    has the shape its data give, and {!Size.Panels} the data area you ask for: a
    line lower than its text takes that. An axis of names ({!section-guides})
    needs its side long enough for each label to clear the next, likewise.
    Another axis or colour bar too short for its frozen labels keeps, in order,
    each label that clears the last one it kept, and drops the others.

    Panels and grids are nodes, and only their data areas take tracks. Axes,
    headers, legends and titles are guides on a side of a node or of some cells
    of a grid ({!section-guides}). The guides on one edge of a row or column
    stack outward in the order given there. Axes stand on their panel. The
    titles of axes, the headers and their titles line up along the edge, from
    its outermost data area, in steps as deep as their deepest guide. A legend
    or a figure title stands past what its own panel or grid has on that side,
    and the edge is as deep as the panel or grid that reaches furthest. Titles
    of figures share a band where they lie the theme's gap
    ({!Theme.section-lengths}) apart, and the legends of a side where the side
    is long enough for them one after another; another starts a band further
    out. Bands, the rows that legend entries above or below their panels wrap
    into, and the lines that texts break into are decided at the shortest
    lengths the figure can take.

    Titles, headers and names break at their spaces to fit: a title within its
    cell's side, the title of a colour bar within the bar, a header above or
    below its panel within the panel, and each name of a horizontal axis within
    its share of the axis, or what a longer word beside it leaves. A text that
    fits stays on one line, and a newline breaks it where you choose. The titles
    of legends of entries, and names and headers beside a panel, do not break.
    Then axes, headers and legends need their panel's side to be as long as they
    are, and titles their cell's: a title whose longest word is longer than its
    panel lengthens its row or column, and a panel of a fixed aspect keeps its
    ratio, centred in a cell long enough for it. Every guide stands out from the
    data areas of its row or column. Inside legends take no step: the panel at
    their place needs their width and height, each with a pad on both sides, as
    its least width and height.

    Each grid makes each gap the largest protrusions that meet it from either
    side plus its gap ({!val-grid}), and shares the length left among its tracks
    by weight: each takes its weight's share, or what it needs if that is more,
    the others sharing the rest; a row holding a panel with an aspect takes its
    height from its column's width, and what no track takes is split evenly
    about the tracks. A panel with an aspect that its cell cannot hold is drawn
    in the largest box of its aspect, centred in its cell, however far the
    aspect lies from the cell's: one that leaves a domain's image no width or no
    height, within the rounding of its place on the page, gives a warning about
    the panel. Panels with an aspect too tall for a {!Size.figure} shrink by one
    factor however tall they are.

    With [prev], the measurements of labels of equal text in an equal theme are
    reused and the grid is solved again: the result is {!Layout.equal} to
    [layout ~theme size r].

    An {!inset} is laid out as a page of its own once its panel has its box.

    Raises [Invalid_argument] if the least lengths of tracks with their gaps,
    protrusions and margin exceed a {!Size.Page}, naming a size at which the
    figure lays out, its insets aside, and the text, guide or mark that takes
    most of what is missing, if one does, if those lengths or the page's lie
    beyond the range of floats, as the height an aspect asks of a row under
    {!Size.Panels} may, or if a title, a channel's title or a tick label of a
    continuous scale holds a character that no face of the theme has, naming it.
    Category labels with such characters are data: they are drawn with [.notdef]
    glyphs, with a warning. A text whose script needs shaping
    ({!Text.needs_shaping}) is drawn letter by letter, with a warning. *)

val draw : ?prev:Drawing.t -> density:float -> Layout.t -> Drawing.t
(** [draw ~prev ~density l] paints [l] at [density] device pixels per point. It
    reduces marks where their data lives by their reducers ({!Mark.reducer}),
    reads each channel's reduced data to the host once, as [float64], keeping
    its source dtype for writing numbers, then calls each mark's draw function
    on each panel's rows and paints the paper, the panels and the guides. Vector
    output of the drawing is reduced at [density] too.

    With [prev], the result is [prev] if [l] is {!Layout.equal} to the layout
    [prev] drew and [density] to its density, and [l] drawn again otherwise: it
    is {!Drawing.equal} to [draw ~density l]. Layouts compare their figures as
    {!equal} does, tensors physically, so a tensor changed in place between two
    draws is not seen.

    Raises [Invalid_argument] if [density] is not finite and positive, what draw
    functions raise, and as reading a tensor raises ({!section-conventions}). *)

(** {1:output Output} *)

val save :
  ?warn:(warning -> unit) ->
  ?view:View.t ->
  ?theme:Theme.t ->
  ?size:Size.t ->
  ?density:float ->
  string ->
  t ->
  unit
(** [save ~warn ~view ~theme ~size ~density file f] writes the renderable of
    [draw ~density (layout ~theme size (resolve ~view f))] to [file] in the
    format its extension names, ignoring case: PNG for [.png], drawn at
    [density] with the density and the sRGB colour space recorded
    ({!Hugin_vg_raster.png}); SVG for [.svg]; PDF for [.pdf]. [size] defaults to
    [Size.figure 360. 240.] and [density] to [2.]. [warn] is called on each of
    the drawing's warnings, in order, before the file is written; by default it
    formats the warning with {!pp_warning} on [Format.err_formatter].

    The figure is written to a new file beside [file], then renamed over what
    [file] names, a link included, so that a reader sees the old file or the
    whole new one, and a save that fails or is interrupted leaves the old file.
    The new file has the permissions [0o666] less the umask.

    Raises [Invalid_argument] for another extension, what {!resolve}, {!layout}
    and {!draw} raise, and [Sys_error] if [file] cannot be written, leaving
    [file] as it was and nothing beside it. It raises [Invalid_argument] before
    it creates [file]. *)

val pp_with :
  ?id:string -> ?size:Size.t -> unit -> Format.formatter -> t -> unit
(** [pp_with ~id ~size ()] is a printer that displays a figure in a Quill
    notebook. It prints a one-line summary of the figure inside a
    [Format.String_tag] whose string is a display tag of Quill's display
    protocol: the lines [quill.display], [image/svg+xml] and [id], then an SVG
    document of the figure at [size]. Hugin depends on no Quill library.

    The document draws the figure in {!Theme.default} and, as its
    {{!Hugin_vg_svg.section-schemes}dark scheme}, in {!Theme.dark}, each on its
    own paper, so the figure reads on a page of either scheme. On the dark paper
    the dark ink contrasts at [4.5:1] or more and the dark palette and scheme at
    [3:1] or more. Where the two drawings differ in more than colours, as for a
    mark that draws by {!Mark.theme}, the document holds the {!Theme.default}
    drawing alone.

    [size] defaults to [Size.figure 372. 248.]: 372 points, 496 CSS pixels, the
    width of a prose column of about 66 characters of 16 px IBM Plex Sans, at
    the aspect of {!save}'s default. [id] defaults to [""]. A display of a
    non-empty [id] replaces the earlier display of that id in its cell, so a
    figure printed in a loop redraws in place.

    The summary names the {!Theme.default} drawing, its {!bind}s at the initial
    values of their keys, by its title: the outermost title that is not blank
    among those drawn above the whole figure, with each newline a space. Titles
    that {!layer} lifts from its children are among them; titles of a {!grid}'s
    cells title its panels. A figure without one is named by the kinds of its
    marks ({!Mark.v}'s [name]) in the order they first appear, as
    [Figure of line and dot marks], or [Figure] when it has none. The count of
    the drawing's warnings follows, as in [Loss (2 warnings)], so that a user
    without the display sees that there are some.

    A formatter that neither marks nor prints tags, the default, gets the
    summary alone. The printer draws only {!Theme.default} at [size] and builds
    no SVG. The [ocaml] toplevel prints a tag as text, the SVG document
    included. Use {!pp_summary} there.

    Raises [Invalid_argument] if [id] holds a newline, and what {!resolve},
    {!layout} and {!draw} raise. *)

val pp_summary : Format.formatter -> t -> unit
(** [pp_summary ppf f] prints the summary {!pp} prints inside its tag, with no
    tag. It is the printer of figures where a formatter prints tags as text, as
    the [ocaml] toplevel's does, which [hugin.top] installs there.

    Raises what {!resolve}, {!layout} and {!draw} raise for {!Theme.default}. *)

val pp : Format.formatter -> t -> unit
(** [pp] is [pp_with ()], the printer for [#install_printer] and ["%a"]. *)
