(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Rich text.

    A text is a sequence of Unicode characters, each with a {e style}: bold or
    not, italic or not, a size factor, a baseline shift and an optional colour.
    {!Layout} sets a text in a list of faces at a size as the glyph runs
    ({!Hugin_font.Run}) that draw it, and measures them.

    Texts and layouts are immutable, every function is pure, and values may be
    shared between domains. *)

open Hugin_gg
open Hugin_font

(** {1:texts Texts} *)

type t
(** The type for texts. *)

val v : string -> t
(** [v s] is the characters of the UTF-8 string [s], neither bold nor italic,
    with size factor [1.], shift [0.] and no colour. Each maximal invalid
    subpart of [s], as [String.get_utf_8_uchar] decodes it, becomes U+FFFD.
    Newlines end lines ({!Layout.section-lines}). *)

val concat : t list -> t
(** [concat ts] is the characters of [ts] in order, each with its style.
    [concat []] is [v ""]. *)

(** {1:styles Styles}

    A character of size factor [k] and shift [d] in a text set at size [s] is
    set at size [k *. s] with its baseline [d *. s] above the line's, below it
    if [d] is negative.

    Each combinator restyles every character of its argument and keeps what an
    inner combinator set: in [color c (concat [ a; color c' b ])] the characters
    of [b] keep [c']. *)

val bold : t -> t
(** [bold t] is [t] with every character bold. *)

val italic : t -> t
(** [italic t] is [t] with every character italic. *)

val scale : float -> t -> t
(** [scale s t] is [t] with every size factor and shift multiplied by [s].

    Raises [Invalid_argument] if [s] is not finite and positive. *)

val color : Color.t -> t -> t
(** [color c t] is [t] with the colour [c] on every character that has none. *)

val sup : t -> t
(** [sup t] is [t] as a superscript: every size factor [k] and shift [d] become
    [0.7 *. k] and [0.7 *. d +. 0.4].

    Scripts follow what they stand beside: [concat [ v "R"; sup (v "2") ]] is
    R². A subscript and a superscript next to each other, in either order, start
    at the same place ({!Layout.section-placing}), so
    [concat [ v "x"; sub (v "i"); sup (v "2") ]] sets the 2 above the i. A
    character between them keeps them apart, such as the hair space U+200A.
    Scripts nest, as in [sup (concat [ v "x"; sup (v "2") ])]. *)

val sub : t -> t
(** [sub t] is [t] as a subscript: every size factor [k] and shift [d] become
    [0.7 *. k] and [0.7 *. d -. 0.2]. It stands beside a superscript as {!sup}
    says. *)

(** {1:shaping Shaping} *)

val needs_shaping : t -> bool
(** [needs_shaping t] is [true] iff [t] holds a character that is not read as
    {!Layout} draws it, alone and from left to right ({!Layout.section-faces}).
    These are the letters and marks
    - of a script whose letters run right to left, as in Hebrew, Arabic, Syriac,
      N'Ko and Adlam, or join, as in Mongolian;
    - of a script with vowel signs that stand before the letter they follow in
      text, or with letters that stack, as those of India and Sri Lanka,
      Tibetan, Myanmar, Khmer, Balinese, Javanese, Cham and Chakma;
    - of Korean, written letter by letter, that compose to no syllable
      ({!Layout.section-marks}), as those of old Korean,

    and the digits that run right to left, as N'Ko's do. Other digits, currency
    signs and punctuation are drawn as they are read. So is a text of the
    presentation forms of Hebrew and Arabic letters (U+FB1D to U+FDFF and U+FE70
    to U+FEFF) in the order they stand from left to right. *)

(** {1:comparing Comparing and formatting} *)

val equal : t -> t -> bool
(** [equal t t'] is [true] iff [t] and [t'] have the same characters with the
    same styles, in the same scripts, size factors and shifts compared by
    [Float.equal] and colours by {!Hugin_gg.Color.equal}. *)

val compare : t -> t -> int
(** [compare t t'] is a total order on texts compatible with {!equal}. *)

val pp : Format.formatter -> t -> unit
(** [pp ppf t] formats [t] for debugging, in spans of one style. Its strings are
    OCaml string literals that keep their characters, escaping only double
    quotes, backslashes and control characters. Line breaking counts a character
    as one column. *)

(** {1:layout Layout} *)

module Layout : sig
  (** A layout is a text set in a list of faces at a size: lines of glyph runs
      placed about an origin, the point its alignment names. Lengths are in the
      unit of that size.

      {1:faces Faces}

      The first face [p] of the list is the {e plain} face. A bold character
      asks for weight [700] and an italic one for the slant [`Italic]; the
      others ask for the weight and slant of [p]. For each request the faces are
      ranked as CSS Fonts Level 4 ranks the faces of one family, the list being
      the family: by slant, then by weight, then by position.
      - Slant: the slant asked for, then for [`Italic] the [`Oblique] then the
        [`Normal] faces, for [`Oblique] the [`Italic] then the [`Normal] faces,
        and for [`Normal] the [`Oblique] then the [`Italic] faces.
      - Weight [w]: if [400 <= w <= 500], the weights from [w] to [500]
        increasing, then those below [w] decreasing, then those above [500]
        increasing; if [w < 400], the weights up to [w] decreasing, then the
        others increasing; if [w > 500], the weights from [w] up increasing,
        then the others decreasing.

      A character is drawn with the glyph of the best-ranked face whose
      character map has it ({!Hugin_font.Font.val-glyph} is not [0]). A
      character no face has is drawn with glyph [0] of the best-ranked face and
      listed by {!missing}. A default ignorable character (the Unicode 16.0
      [Default_Ignorable_Code_Point] property) is ignored: it is drawn with no
      glyph and the text is set as if it were absent, except that a mark after
      it neither composes with nor moves before the characters before it
      ({!section-marks}): U+034F COMBINING GRAPHEME JOINER is there to keep
      marks apart.

      Faces are not synthesized and characters are not shaped: each is drawn
      with the one glyph its face maps it to, left to right in text order, which
      miswrites the scripts that {!needs_shaping} finds. A combining mark
      composes with the character before it or stands on it ({!section-marks}).

      {1:lines Lines}

      A newline ends a line: U+000A to U+000D, U+0085, U+2028 and U+2029, with
      U+000D U+000A counting as one. Newlines are drawn with no glyph, so a text
      with [n] newlines has [n + 1] lines, and the empty text one empty line.

      A {e break} is the point between a space (U+0020) and a following
      character that is neither a space, a newline nor a mark on that space
      ({!section-marks}), unless only spaces precede that space on its line or
      either character is in a script ({!section-placing}). The end points of a
      line are the breaks after its start, then the next newline or the end of
      the text. Each line starts where the previous one ended and ends at its
      first end point if it is wider than [width] there, otherwise at the last
      end point before the first at which it is wider than [width], or at its
      last end point if there is none, so a word wider than [width] overflows a
      line of its own. The spaces that end a line outside any script are drawn
      with no glyph and add nothing to its width.

      {1:placing Placing glyphs}

      A character of size factor [k] and shift [d] in a layout of size [size] is
      set at size [s = k *. size] with its baseline [e = d *. size] above the
      line's. A line's first glyph has its origin at the line's start, and each
      next one is advanced by the previous glyph's {!Hugin_font.Font.advance}
      times its size, plus, between glyphs of one face, size and script, their
      {!Hugin_font.Font.kerning} times that size. A line's width is the advance
      of its glyphs. Consecutive glyphs of one face, size, script and colour
      form one run, whose origin is its first glyph's. {!section-marks} says
      where a mark is placed.

      A {e script} is a longest sequence of characters of one line in the same
      {!sup} or {!sub}. It starts where the glyph before it ends, and a
      superscript then moves right by what the ink of that glyph passes its
      advance, as an italic [f]'s does. A subscript and a superscript that
      follow each other, in either order, both start where the glyph before them
      ends, and the line goes on from the end of the longer.

      A glyph of face [f] reaches above the line's baseline the greater of
      [Font.ascent f *. s +. e] and the top of its ink, and below it the greater
      of [Font.descent f *. s -. e] and the depth of its ink: Inter's Å passes
      its face's ascent. A mark with a base ({!section-marks}) reaches as far as
      its ink alone. A line's {e ascent} and {e descent} are the greatest of
      these over its glyphs and of [Font.ascent p *. size] and
      [Font.descent p *. size]. Its {e cap height} is [Font.cap_height p *. s]
      for the greatest size [s] of its glyphs with [e = 0.], or
      [Font.cap_height p *. size] if there is none. Each next line's baseline
      lies below the previous one by the previous descent,
      [Font.line_gap p *. size] and its own ascent.

      {1:marks Marks}

      A {e mark} is a character of one of Unicode's blocks of combining marks:
      Combining Diacritical Marks (U+0300 to U+036F), their Extended (U+1AB0 to
      U+1AFF) and Supplement (U+1DC0 to U+1DFF) blocks, Combining Diacritical
      Marks for Symbols (U+20D0 to U+20FF) and Combining Half Marks (U+FE20 to
      U+FE2F). Its {e base} is the nearest character before it on its line that
      is not a mark, if only marks lie between them. A mark without a base, and
      one that no face has, is set as any character is.

      Characters of one style are set as any canonically equivalent characters
      (Unicode's canonical equivalence) are, where the faces have their parts:
      [v "A\u{030A}"] is set as [v "\u{00C5}"], and [v "a\u{0302}\u{0323}"] as
      [v "\u{1EAD}"]. A character that no face has, or that a mark follows, is
      decomposed as far as the faces have its parts, each run of marks is put in
      the order of their canonical combining classes, and a mark then
      {e composes} with the last character of class [0] before it, unless a mark
      between them has its class or more, if a character decomposes to the two
      and a face has it. The composed character is set as any character is. A
      character that Unicode decomposes to a single one, such as U+212B ANGSTROM
      SIGN, is set as written. So is U+0344, two marks in one, where a face has
      it and no mark follows it.

      The letters of a Korean syllable compose in the same way, a vowel with the
      consonant before it and a last consonant with the syllable before it:
      [v "\u{1112}\u{1161}\u{11AB}"], as macOS writes a file's name, is set as
      [v "\u{D55C}"]. A syllable that no face has is not decomposed. The letters
      of Japanese kana compose in the same way with the voicing marks U+3099 and
      U+309A: [v "\u{304B}\u{3099}"] is set as [v "\u{304C}"]. A voicing mark
      that does not compose is set as any character is.

      A mark with a base that does not compose is drawn with the glyph of its
      own best-ranked face, at its base's size and in its scripts, in a run of
      its own: [v "x\u{0302}"] is x̂. It moves no other glyph along its line: the
      characters around it advance and kern as neighbours, and it adds nothing
      to its line's width or cap height. It adds to its line's ascent and
      descent only as far as its ink passes them ({!section-placing}), as a
      stack of marks over a capital can.

      A mark above (combining class [230]) takes the place of its base's dot: i
      and the Cyrillic і are drawn with the glyph of ı, j, ϳ and the Cyrillic ј
      with that of ȷ, and the mathematical 𝑖 and 𝑗 with those of 𝚤 and 𝚥, if the
      base's face has it. The run's text keeps the letter. So that
      [v "\u{012F}\u{0301}"] loses its dot too, į does not compose where a mark
      above follows it.

      The mark is placed from the ink boxes ({!Hugin_font.Font.ink}) of its
      glyph and its base's, in em. Let [top] and [depth] be how far the ink of
      the base and of its marks placed so far reaches above and below the
      baseline, and [xh] the x-height of the mark's face
      ({!Hugin_font.Font.x_height}). A base without ink, as a space, counts as
      ink from the baseline to its face's x-height, as wide as its advance. A
      mark that {e joins} two letters, as U+0361 does in t͡s (combining classes
      [233] and [234]), counts the character after its base's marks, without the
      marks on it, in [top] and [depth] too.
      - A mark whose ink lies above [xh /. 2.] moves up by [top -. xh], down if
        that is negative.
      - A mark whose ink lies below the baseline moves down by [max 0. depth].
      - Any other mark keeps its height.
      - The middle of the mark's ink goes over the middle of the base's, or over
        the end of the base's advance if the mark joins two letters, then right
        by [tan (-. Font.italic_angle f)], for the base's face [f], times the
        height of the former above the middle of the base's ink.

      {1:alignment Alignment}

      The horizontal alignment starts each line at [x = 0.] for [`Left], centres
      it on [x = 0.] for [`Center] and ends it at [x = 0.] for [`Right]. The
      vertical alignment puts at [y = 0.] the first line's top (its baseline
      plus its ascent) for [`Top], the first line's cap height above its
      baseline for [`Cap], the last line's baseline for [`Baseline], the point
      midway between those of [`Cap] and [`Baseline] for [`Middle], and the last
      line's bottom (its baseline less its descent) for [`Bottom]. *)

  type text := t

  type t
  (** The type for layouts. *)

  type halign = [ `Left | `Center | `Right ]
  (** The type for horizontal alignments ({!section-alignment}). *)

  type valign = [ `Top | `Cap | `Middle | `Baseline | `Bottom ]
  (** The type for vertical alignments ({!section-alignment}). *)

  val v :
    ?width:float ->
    ?halign:halign ->
    ?valign:valign ->
    fonts:Font.t list ->
    size:float ->
    text ->
    t
  (** [v ~width ~halign ~valign ~fonts ~size t] is [t] set in [fonts]
      ({!section-faces}) at size [size] ({!section-placing}), broken into lines
      at most [width] wide ({!section-lines}) and aligned by [halign] and
      [valign] ({!section-alignment}). [width] defaults to [infinity], [halign]
      to [`Left] and [valign] to [`Baseline].

      Raises [Invalid_argument] if [fonts] is empty, if [size] or the size of a
      character other than a newline or a default ignorable one is not finite
      and positive, if [width] is negative or [nan], or if a coordinate of a
      glyph's origin, of {!box} or of {!ink} is not finite. *)

  val box : t -> Box2.t
  (** [box l] is the smallest box holding each line's box, which spans the
      line's width and its ascent above and descent below its baseline. An empty
      line's box has width [0.] at [x = 0.]. *)

  val ink : t -> Box2.t option
  (** [ink l] is the union of the {!Hugin_font.Run.val-bounds} of the runs of
      [l] at their origins, or [None] if no glyph has ink. *)

  val missing : t -> Uchar.t list
  (** [missing l] is the characters of [l]'s text that no face has, each once,
      in order of first occurrence ({!section-faces}). Newlines and default
      ignorable characters are never missing. *)

  val fold : ('a -> Color.t option -> P2.t -> Run.t -> 'a) -> 'a -> t -> 'a
  (** [fold f acc l] folds [f] over the runs of [l] in text order:
      [f acc c at r] for the run [r] with origin [at] and colour [c], [None] if
      its characters have none. Painting each run at its origin in [c], or in
      the caller's colour for [None], as [Hugin_vg.Picture.glyphs] does,
      draws [l]. *)

  val equal : t -> t -> bool
  (** [equal l l'] is [true] iff [l] and [l'] have equal boxes and {!fold} equal
      runs ({!Hugin_font.Run.equal}) at equal origins with equal colours,
      in the same order. *)

  val pp : Format.formatter -> t -> unit
  (** [pp ppf l] formats [l] for debugging: its box and its runs. *)
end

(**/**)

(* For hugin, which names a figure by its title. *)

val lines : t -> string list
(** [lines t] is the characters of each line of [t] as UTF-8, without their
    styles: [t] split at each newline ({!Layout.section-lines}), U+000D U+000A
    counting as one. A text with [n] newlines has [n + 1] lines, and the empty
    text one empty line. *)
