(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** TeX formulas as MathML Core.

    {!to_mathml} turns a formula, written in a subset of TeX's math mode, into a
    [<math>] element that a browser lays out with no script. The subset is
    closed: what this preamble does not list is an error, never text.

    {b Characters.} A Latin letter is an italic variable; a run of digits, with
    a decimal point between digits, is a number;
    [+ - * = < > : , ; ( ) [ ] | / . ! ? @], the backquote and the double quote
    are the operators, relations, punctuation and delimiters TeX makes them, [-]
    a minus sign and [*] an asterisk operator. Spaces are ignored, as in TeX,
    and [~] is a space that does not break. [$], [#] and [%] are errors that
    name their escapes. A character beyond ASCII stands for the command that
    writes it, so [α] reads as [\alpha] and [≤] as [\le]; any other is an error.

    {b Commands.}
    - Greek letters, [\alpha] to [\omega], their [\var] forms and the capitals
      that differ from Latin ones, [\Gamma] to [\Omega], upright as in TeX.
    - The symbols of LaTeX and amsmath: binary operators such as [\times],
      [\cdot] and [\oplus]; relations such as [\le], [\approx], [\in],
      [\subseteq] and [\mid]; arrows such as [\to], [\Rightarrow] and [\mapsto];
      ordinary symbols such as [\infty], [\partial], [\nabla] and [\emptyset];
      delimiters such as [\{], [\langle] and [\lfloor]; dots, [\ldots],
      [\cdots], [\vdots] and [\ddots]; and [\#], [\%], [\&], [\$] and [\_].
    - Spaces: [\,], [\:], [\>], [\;], [\!], [\quad], [\qquad] and [\ ].
    - Scripts: [x_i], [x^2], [x_i^2], and primes, [f'] and [f''^2]. A second
      subscript or superscript on one base is an error, as in TeX.
    - Fractions and radicals: [\frac{a}{b}], [\sqrt{x}] and [\sqrt[n]{x}].
    - Big operators: [\sum], [\prod], [\coprod], [\bigcup], [\bigcap],
      [\bigvee], [\bigwedge], [\bigoplus], [\bigotimes], [\bigodot], [\biguplus]
      and [\bigsqcup], whose scripts are limits above and below in displayed
      math; [\int], [\iint], [\iiint] and [\oint], whose scripts stay beside
      them.
    - Function names: [\sin], [\cos], [\tan], [\log], [\ln], [\exp] and the rest
      of LaTeX's, upright, spaced from what follows; [\lim], [\max], [\min],
      [\sup], [\inf], [\det], [\gcd], [\Pr], [\liminf] and [\limsup] take limits
      as big operators do.
    - Delimiters that grow: [\left] and [\right], each followed by a delimiter
      or by [.] for none.
    - Text and alphabets: [\text{…}], upright text in which [\{], [\}], [\$],
      [\%], [\&], [\#], [\_], [\ ] and [~] are its only markup; [\mathbf], bold
      letters, digits and Greek; [\mathrm], upright letters; [\mathbb],
      double-struck letters and digits; [\mathcal], calligraphic capitals. Under
      an alphabet a run of letters is one word, and a character the alphabet
      lacks stays as it is.
    - Accents: [\hat], [\check], [\tilde], [\acute], [\grave], [\dot], [\ddot],
      [\breve], [\bar], [\vec] and [\mathring]; [\widehat] and [\widetilde],
      which widen with their base; [\overline] and [\underline].
    - Environments: [matrix], and [pmatrix], [bmatrix], [Bmatrix], [vmatrix] and
      [Vmatrix] in their brackets; [cases]; and [aligned], whose columns align
      right and left in turn. Cells are separated by [&] and rows by a double
      backslash; a last empty row is dropped.

    {b Depth.} A formula nests at most 256 levels. The formula is one level, and
    each group in braces, [\left…\right], cell, radical's index and argument
    without braces is one level deeper than what holds it: [x] is one level,
    [\frac{a}{b}] and [\sqrt x] two, [{{x}}] three.

    {b Shapes.} The element is MathML Core with classes for what Core lacks,
    which a page's stylesheet styles: [cases] and [aligned] tables, whose
    columns align by class ([matrix], [cases], [aligned]); primes ([prime]),
    which ask for the font's prime glyphs; accents ([accent], [low] for those
    WebKit draws a line high, [n1] to [n3] for the italic letter under them,
    [vec]); [\widehat] and [\widetilde] ([hat-1] to [hat-4], [tilde-2] to
    [tilde-4], by the base's width); [\overline] and [\underline] as
    [<menclose>] of class [over] and [under]; [\!] as an empty [<mrow>] of class
    [back]; radicals by the form of the surd they take in quill's math font
    ([surd-0] for its base glyph, [surd-1] for its first larger form), after
    which Chromium leaves space; and [ℓ] before a subscript ([tuck]), whose foot
    stands back from its advance. *)

type error = {
  first : int;  (** The first byte of the formula the error names. *)
  last : int;  (** The byte after the last. *)
  message : string;  (** One sentence, without a final period. *)
}
(** The type for errors in a formula. A command or a construct outside the
    subset is named in the message, as in [quill's math has no \label]. *)

type formula = {
  mathml : string;
      (** The formula as one [<math>] element, [<math display="block">] when
          displayed. *)
  width : float;
      (** About how many em of the math font the formula takes, to tell whether
          it fits a column. *)
  pieces : formula list;
      (** Inline, the formula cut where TeX may break a line, when it may: after
          each relation at its top level that no relation follows, and after
          each binary operator there that follows an atom. Each piece is a
          [<math>] element without pieces, and each operator at a cut is
          [form="infix"], in the pieces and in {!field-mathml}, so that the
          pieces side by side space as the whole formula does. Otherwise [[]].
      *)
}
(** The type for converted formulas. *)

val to_mathml : display:bool -> string -> (formula, error) result
(** [to_mathml ~display tex] is the formula [tex], displayed when [display] is
    [true]. As in TeX:
    - In displayed math, the limits of big operators and of [\lim]-like names
      stand above and below them, except inside fractions, scripts, matrices and
      cases.
    - A relation, a binary operator or a punctuation mark in a script, a
      radical's index or a fraction in text style takes no space:
      [lspace="0em" rspace="0em"].
    - Two groups that grow to their contents, [\left…\right] and fenced matrices
      and cases, are a thin space apart outside scripts.

    [Error e] is the first error of [tex], in reading order. *)

val chars : Uchar.t list
(** [chars] is every character that the elements of {!to_mathml} show, in
    increasing order, besides the text of [\text]: the characters they hold, the
    italic forms of their letters, which a browser draws for a one-letter
    [<mi>], and the surd [√] it draws for a radical. A math font that covers
    [chars] draws every formula. *)
