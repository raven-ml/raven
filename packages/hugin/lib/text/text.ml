(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Hugin_gg
open Hugin_font
open Hugin_literal
open Hugin_float_text

(* Styles *)

type script = Sub | Sup

(* [scripts] is the scripts a character is in, the outermost first: none on the
   line, [[ Sup; Sub ]] in a subscript of a superscript. *)
type style = {
  bold : bool;
  italic : bool;
  k : float;
  d : float;
  scripts : script list;
  color : Color.t option;
}

let plain =
  { bold = false; italic = false; k = 1.; d = 0.; scripts = []; color = None }

let style_equal a b =
  a == b
  || Bool.equal a.bold b.bold
     && Bool.equal a.italic b.italic
     && Float.equal a.k b.k && Float.equal a.d b.d && a.scripts = b.scripts
     && Option.equal Color.equal a.color b.color

let style_compare a b =
  let c = Bool.compare a.bold b.bold in
  if c <> 0 then c
  else
    let c = Bool.compare a.italic b.italic in
    if c <> 0 then c
    else
      let c = Float.compare a.k b.k in
      if c <> 0 then c
      else
        let c = Float.compare a.d b.d in
        if c <> 0 then c
        else
          let c = Stdlib.compare a.scripts b.scripts in
          if c <> 0 then c else Option.compare Color.compare a.color b.color

(* Texts

   A text is its spans in order: the maximal sequences of characters of one
   style, as valid UTF-8, none empty. Structural equality on this normal form is
   the equality of meaning. *)

type span = { chars : string; style : style }
type t = span list

(* [normalize spans] merges the consecutive spans of equal styles. *)
let normalize spans =
  let rec group style parts = function
    | s :: rest when style_equal s.style style ->
        group style (s.chars :: parts) rest
    | rest -> (String.concat "" (List.rev parts), rest)
  in
  let rec loop acc = function
    | [] -> List.rev acc
    | s :: rest ->
        let chars, rest = group s.style [ s.chars ] rest in
        loop ({ chars; style = s.style } :: acc) rest
  in
  loop [] spans

let repair s =
  if String.is_valid_utf_8 s then s
  else
    let b = Buffer.create (String.length s + 8) in
    let rec loop i =
      if i < String.length s then begin
        let d = String.get_utf_8_uchar s i in
        Buffer.add_utf_8_uchar b (Uchar.utf_decode_uchar d);
        loop (i + Uchar.utf_decode_length d)
      end
    in
    loop 0;
    Buffer.contents b

let v s = if s = "" then [] else [ { chars = repair s; style = plain } ]
let concat ts = normalize (List.concat ts)
let restyle f t = normalize (List.map (fun s -> { s with style = f s.style }) t)
let bold t = restyle (fun st -> { st with bold = true }) t
let italic t = restyle (fun st -> { st with italic = true }) t

let scale s t =
  if not (Float.is_finite s && s > 0.) then
    invalid_arg
      (Printf.sprintf "Text.scale: %s is not finite and positive"
         (Float_print.g s));
  restyle (fun st -> { st with k = st.k *. s; d = st.d *. s }) t

let color c t =
  restyle
    (fun st ->
      match st.color with None -> { st with color = Some c } | Some _ -> st)
    t

(* Tables of characters *)

(* [bisect n cmp] is the [i] in [\[0;n\[] with [cmp i = 0], if any, where [cmp]
   is negative below the sought index and positive above it. *)
let bisect n cmp =
  let rec search lo hi =
    if lo >= hi then None
    else
      let mid = (lo + hi) / 2 in
      let c = cmp mid in
      if c = 0 then Some mid
      else if c < 0 then search lo mid
      else search (mid + 1) hi
  in
  search 0 n

(* [run t ~width u] is the start in [t] of the run that holds [u], if any: [t]
   holds [width] numbers a run, the first two its first and last characters. *)
let run t ~width u =
  let c = Uchar.to_int u in
  bisect
    (Array.length t / width)
    (fun i ->
      if c < t.(width * i) then -1 else if c > t.((width * i) + 1) then 1 else 0)
  |> Option.map (( * ) width)

(* Lengths of scripts, in em of the text they stand beside. *)
let script_size = 0.7
let sup_shift = 0.4
let sub_shift = -0.2

(* [script s shift t] is [t] as the script [s], [shift] above the baseline. *)
let script s shift t =
  restyle
    (fun st ->
      {
        st with
        k = script_size *. st.k;
        d = (script_size *. st.d) +. shift;
        scripts = s :: st.scripts;
      })
    t

let sup t = script Sup sup_shift t
let sub t = script Sub sub_shift t

let equal t t' =
  List.equal
    (fun s s' -> String.equal s.chars s'.chars && style_equal s.style s'.style)
    t t'

let compare t t' =
  List.compare
    (fun s s' ->
      let c = String.compare s.chars s'.chars in
      if c <> 0 then c else style_compare s.style s'.style)
    t t'

let pp_span ppf s =
  let st = s.style in
  if style_equal st plain then Literal.pp ppf s.chars
  else begin
    Format.fprintf ppf "@[<1>(%a" Literal.pp s.chars;
    if st.bold then Format.fprintf ppf "@ bold";
    if st.italic then Format.fprintf ppf "@ italic";
    if not (Float.equal st.k 1.) then Format.fprintf ppf "@ size %a" Float_print.pp st.k;
    if not (Float.equal st.d 0.) then Format.fprintf ppf "@ shift %a" Float_print.pp st.d;
    Option.iter (Format.fprintf ppf "@ %a" Color.pp) st.color;
    Format.fprintf ppf ")@]"
  end

let pp ppf t =
  Format.fprintf ppf "@[<1>(text";
  List.iter (Format.fprintf ppf "@ %a" pp_span) t;
  Format.fprintf ppf ")@]"

(* Characters *)

let is_newline u =
  match Uchar.to_int u with
  | 0x0A | 0x0B | 0x0C | 0x0D | 0x85 | 0x2028 | 0x2029 -> true
  | _ -> false

(* The Default_Ignorable_Code_Point property of Unicode 16.0. *)
let is_default_ignorable u =
  let c = Uchar.to_int u in
  if c < 0xAD then false
  else if c < 0x2000 then
    c = 0xAD || c = 0x34F || c = 0x61C
    || (0x115F <= c && c <= 0x1160)
    || (0x17B4 <= c && c <= 0x17B5)
    || (0x180B <= c && c <= 0x180F)
  else if c < 0x10000 then
    (0x200B <= c && c <= 0x200F)
    || (0x202A <= c && c <= 0x202E)
    || (0x2060 <= c && c <= 0x206F)
    || c = 0x3164
    || (0xFE00 <= c && c <= 0xFE0F)
    || c = 0xFEFF || c = 0xFFA0
    || (0xFFF0 <= c && c <= 0xFFF8)
  else
    (0x1BCA0 <= c && c <= 0x1BCA3)
    || (0x1D173 <= c && c <= 0x1D17A)
    || (0xE0000 <= c && c <= 0xE0FFF)

(* [paragraphs t] is the spans of each line of [t]: [t] split at its newlines. A
   line feed after a carriage return belongs to it, across a change of style and
   default ignorable characters too. *)
let paragraphs t =
  let ended = ref [] and line = ref [] and after_cr = ref false in
  let span ({ chars; style } as whole) =
    let n = String.length chars in
    let add first last =
      if last - first = n then line := whole :: !line
      else if first < last then
        line :=
          { chars = String.sub chars first (last - first); style } :: !line
    in
    let rec split first i =
      if i = n then add first i
      else
        let d = String.get_utf_8_uchar chars i in
        let u = Uchar.utf_decode_uchar d in
        let next = i + Uchar.utf_decode_length d in
        let feeds = !after_cr && Uchar.to_int u = 0x0A in
        if not (is_default_ignorable u) then after_cr := Uchar.to_int u = 0x0D;
        if feeds then begin
          add first i;
          split next next
        end
        else if is_newline u then begin
          add first i;
          ended := List.rev !line :: !ended;
          line := [];
          split next next
        end
        else split first next
    in
    split 0 0
  in
  List.iter span t;
  List.rev (List.rev !line :: !ended)

let lines t =
  List.map
    (fun spans -> String.concat "" (List.map (fun s -> s.chars) spans))
    (paragraphs t)

(* The blocks of combining marks: Combining Diacritical Marks, its Extended and
   Supplement blocks, Combining Diacritical Marks for Symbols and Combining Half
   Marks. *)
let is_mark u =
  let c = Uchar.to_int u in
  (0x0300 <= c && c <= 0x036F)
  || (0x1AB0 <= c && c <= 0x1AFF)
  || (0x1DC0 <= c && c <= 0x1DFF)
  || (0x20D0 <= c && c <= 0x20FF)
  || (0xFE20 <= c && c <= 0xFE2F)

(* The marks that voice kana. They compose, and stand on nothing: a face draws
   one that does not compose as a character of its own. *)
let is_voicing u =
  let c = Uchar.to_int u in
  c = 0x3099 || c = 0x309A

(* Canonical equivalence

   Canonically equivalent texts, such as "Å" and "A" U+030A, or "ậ", "a" U+0323
   U+0302 and "a" U+0302 U+0323, are set alike where the faces have their
   characters. A character a mark follows, or that no face has, is decomposed as
   far as the faces have its parts; each run of marks is ordered by class; and a
   mark composes with the last character of class 0 before it, if no mark
   between them has its class or more, a character decomposes to the two and a
   face has it. The letters of a Hangul syllable, of class 0, compose with the
   character before them. *)

(* The first of Hangul's leads, vowels and tails, and how many there are. Its
   syllables are in the order of their lead, then vowel, then tail, where the
   first tail, [tail] itself, stands for none. *)
let lead, leads = (0x1100, 19)
let vowel, vowels = (0x1161, 21)
let tail, tails = (0x11A7, 28)
let syllable, syllables = (0xAC00, leads * vowels * tails)

(* [composes u] is [true] iff [u] is a mark, a voicing mark or a letter of
   Hangul from its first vowel to its last tail. No other character composes
   with one before it. *)
let composes u =
  let c = Uchar.to_int u in
  is_mark u || is_voicing u || (vowel <= c && c < tail + tails)

(* [compose a u] is the character that decomposes canonically to [a] and [u], if
   any. *)
let compose a u =
  let a = Uchar.to_int a and c = Uchar.to_int u in
  let within first n x = first <= x && x < first + n in
  if not (composes u) then None
  else if within lead leads a && within vowel vowels c then
    let block = ((a - lead) * vowels) + (c - vowel) in
    Some (Uchar.of_int (syllable + (block * tails)))
  else if within syllable syllables a && within (tail + 1) (tails - 1) c then
    if (a - syllable) mod tails = 0 then Some (Uchar.of_int (a + c - tail))
    else None
  else
    let key = (a lsl 21) lor c in
    let at i = Int.compare key Compose.keys.(i) in
    bisect (Array.length Compose.keys) at
    |> Option.map (fun i -> Uchar.of_int Compose.composites.(i))

(* [ccc u] is the canonical combining class of [u], [0] outside the marks. *)
let ccc u =
  match run Compose.classes ~width:3 u with
  | Some i -> Compose.classes.(i + 2)
  | None -> 0

(* The classes of the marks that join two letters, as the tie of t͡s does. *)
let joins u = match ccc u with 233 | 234 -> true | _ -> false

(* A mark above, of this class, takes the place of a letter's dot. *)
let above = 230

(* [dotless u] is the letter drawn as [u] without its dot, for Latin, Greek and
   Cyrillic i and j and the italic ones of mathematics. Unicode's other letters
   with such a dot have none. *)
let dotless u =
  match Uchar.to_int u with
  | 0x69 | 0x456 -> Some (Uchar.of_int 0x131)
  | 0x6A | 0x3F3 | 0x458 -> Some (Uchar.of_int 0x237)
  | 0x1D456 -> Some (Uchar.of_int 0x1D6A4)
  | 0x1D457 -> Some (Uchar.of_int 0x1D6A5)
  | _ -> None

(* [decompose ~has u] is the characters [u] decomposes to canonically, if a face
   has each of them, as [has] tells. It runs only for a character a mark follows
   or no face has, so its search is linear. *)
let rec decompose ~has u =
  let c = Uchar.to_int u in
  match Array.find_index (Int.equal c) Compose.composites with
  | None -> None
  | Some i -> (
      let a = Uchar.of_int (Compose.keys.(i) lsr 21) in
      let m = Uchar.of_int (Compose.keys.(i) land 0x1FFFFF) in
      if not (has m) then None
      else
        match decompose ~has a with
        | Some ps -> Some (ps @ [ m ])
        | None -> if has a then Some [ a; m ] else None)

(* [normalize ~has us] is [us] with each character a mark follows decomposed,
   each run of marks ordered by class, and each character composed where it can
   be, where [has u] is [true] iff a face has [u]. *)
let normalize ~has us =
  let n = Array.length us and d = Dynarray.create () in
  Array.iteri
    (fun i u ->
      let marked = i + 1 < n && is_mark us.(i + 1) in
      match if marked then decompose ~has u else None with
      | Some ps -> List.iter (Dynarray.add_last d) ps
      | None -> Dynarray.add_last d u)
    us;
  let us = Dynarray.to_array d in
  let n = Array.length us in
  let i = ref 0 in
  while !i < n do
    let j = ref !i in
    while !j < n && ccc us.(!j) > 0 do
      incr j
    done;
    if !j > !i + 1 then begin
      let run = Array.sub us !i (!j - !i) in
      Array.stable_sort (fun u v -> Int.compare (ccc u) (ccc v)) run;
      Array.blit run 0 us !i (Array.length run)
    end;
    i := Int.max (!i + 1) !j
  done;
  (* [accented i] is [true] iff a mark above follows [us.(i)], with only marks
     between them. *)
  let rec accented i =
    i + 1 < n
    &&
    let c = ccc us.(i + 1) in
    c = above || (c > 0 && accented (i + 1))
  in
  let out = Dynarray.create () and starter = ref (-1) in
  Array.iteri
    (fun i u ->
      let n = Dynarray.length out in
      let blocked () =
        !starter <> n - 1 && ccc (Dynarray.get out (n - 1)) >= ccc u
      in
      let composed =
        if !starter < 0 || blocked () then None
        else
          let a = Dynarray.get out !starter in
          (* į has no dotless letter, so under an acute it stays i, which has
             one, and an ogonek. *)
          let keeps_dot () =
            ccc u < above
            && accented i
            && Option.fold ~none:false ~some:has (dotless a)
          in
          match compose a u with
          | Some c when has c && not (keeps_dot ()) -> Some c
          | _ -> None
      in
      match composed with
      | Some c -> Dynarray.set out !starter c
      | None ->
          if ccc u = 0 then starter := n;
          Dynarray.add_last out u)
    us;
  Dynarray.to_array out

let needs_shaping t =
  let shaped u = Option.is_some (run Shaping.ranges ~width:2 u) in
  (* [prev] is the character before [i], as composed so far. *)
  let rec from s prev i =
    if i = String.length s then shaped prev
    else
      let d = String.get_utf_8_uchar s i in
      let u = Uchar.utf_decode_uchar d and i = i + Uchar.utf_decode_length d in
      match compose prev u with
      | Some c -> from s c i
      | None -> shaped prev || from s u i
  in
  List.exists (fun s -> from s.chars Uchar.min 0) t

module Layout = struct
  type halign = [ `Left | `Center | `Right ]
  type valign = [ `Top | `Cap | `Middle | `Baseline | `Bottom ]
  type placed = { color : Color.t option; at : P2.t; run : Run.t }

  type t = {
    box : Box2.t;
    ink : Box2.t option;
    runs : placed array;
    missing : Uchar.t list;
  }

  let err fmt = Printf.ksprintf invalid_arg ("Text.Layout.v: " ^^ fmt)

  (* Faces *)

  let slant_rank asked slant =
    match (asked, slant) with
    | `Italic, `Italic | `Oblique, `Oblique | `Normal, `Normal -> 0
    | `Italic, `Oblique | `Oblique, `Italic | `Normal, `Oblique -> 1
    | `Italic, `Normal | `Oblique, `Normal | `Normal, `Italic -> 2

  (* The rank of the weight [x] of a face for the weight [w] asked for, smaller
     first. Weights are in [1, 1000], so each group of the order has its own
     interval of ranks, all below [3001]. *)
  let weight_rank w x =
    if 400 <= w && w <= 500 then
      if w <= x && x <= 500 then x else if x < w then 2000 - x else 2000 + x
    else if w < 400 then if x <= w then 1000 - x else 1000 + x
    else if x >= w then x
    else 2000 - x

  (* The indices of [faces] from best to worst for a request. *)
  let ranking faces ~bold ~italic =
    let p = faces.(0) in
    let w = if bold then 700 else Font.weight p in
    let s = if italic then `Italic else Font.slant p in
    let rank f =
      (4000 * slant_rank s (Font.slant f)) + weight_rank w (Font.weight f)
    in
    let ranks = Array.map rank faces in
    let order = Array.init (Array.length faces) Fun.id in
    Array.stable_sort (fun i j -> Int.compare ranks.(i) ranks.(j)) order;
    order

  (* Setting characters

     A glyph item is a character set in a face, with its size [s] and its
     baseline [e] above the line's. A mark stands on the item [base], [dx] right
     of its origin, at its size and in its scripts; [base] is [-1] for any other
     item. *)

  type item = {
    u : Uchar.t;
    face : int;
    glyph : Font.glyph;
    s : float;
    e : float;
    scripts : script list;
    base : int;
    dx : float;
    color : Color.t option;
  }

  (* A space where a line may break. *)
  let is_space it = Uchar.to_int it.u = 0x20 && it.scripts = []

  (* Marks

     [stand ~top ~depth b over m mb] is the shift, in em, that puts a mark of
     face [m] and ink [mb] on a base of face [b]: over the point [over], along
     the base's slant, and clear of what reaches [top] above and [depth] below
     the baseline. *)
  let stand ~top ~depth b over m mb =
    let xh = Font.x_height m in
    let up =
      if Box2.miny mb > xh /. 2. then top -. xh
      else if Box2.maxy mb < 0. then 0. -. Float.max 0. depth
      else 0.
    in
    let mm = Box2.mid mb in
    let lean = Float.tan (0. -. Font.italic_angle b) in
    (P2.x over -. P2.x mm +. (lean *. (P2.y mm +. up -. P2.y over)), up)

  (* What a mark stands on: the ink of [glyph], or for a space a letter of the
     x-height as wide as it. *)
  let body face glyph =
    match Font.ink face glyph with
    | Some b -> b
    | None ->
        Box2.of_pts (P2.v 0. 0.)
          (P2.v (Font.advance face glyph) (Font.x_height face))

  (* [stack faces items i j] stands the marks [i + 1] to [j - 1] on the item
     [i]. One that joins two letters stands between [i] and [j], clear of
     both. *)
  let stack faces items i j =
    let b = Dynarray.get items i in
    let bf = faces.(b.face) in
    let rec accented k =
      k < j && (ccc (Dynarray.get items k).u = above || accented (k + 1))
    in
    let glyph =
      match if b.glyph <> 0 && accented (i + 1) then dotless b.u else None with
      | Some d when Font.glyph bf d <> 0 -> Font.glyph bf d
      | _ -> b.glyph
    in
    Dynarray.set items i { b with glyph };
    let bb = body bf glyph in
    let mid = Box2.mid bb in
    let between = P2.v (Font.advance bf glyph) (P2.y mid) in
    (* The reach of the item [j], in em of the base. *)
    let next_top, next_depth =
      if j = Dynarray.length items then (neg_infinity, neg_infinity)
      else
        let l = Dynarray.get items j in
        let lb = body faces.(l.face) l.glyph in
        ( ((Box2.maxy lb *. l.s) +. l.e -. b.e) /. b.s,
          (b.e -. l.e -. (Box2.miny lb *. l.s)) /. b.s )
    in
    (* The marks before [k] reach [top] above the baseline and [depth] below. *)
    let rec place k top depth =
      if k < j then begin
        let m = Dynarray.get items k in
        let f = faces.(m.face) in
        let mb = Option.get (Font.ink f m.glyph) in
        let dx, up =
          if joins m.u then
            stand ~top:(Float.max top next_top)
              ~depth:(Float.max depth next_depth)
              bf between f mb
          else stand ~top ~depth bf mid f mb
        in
        Dynarray.set items k
          {
            m with
            s = b.s;
            e = b.e +. (up *. b.s);
            scripts = b.scripts;
            base = i;
            dx = dx *. b.s;
          };
        place (k + 1)
          (Float.max top (Box2.maxy mb +. up))
          (Float.max depth (0. -. (Box2.miny mb +. up)))
      end
    in
    place (i + 1) (Box2.maxy bb) (0. -. Box2.miny bb)

  (* The items of [text], the end of each of its paragraphs (the lines that
     newlines end) in order, and the characters no face has. *)
  let items faces ~size text =
    let rankings = Array.make 4 [||] in
    let ranking st =
      let r = (Bool.to_int st.bold * 2) + Bool.to_int st.italic in
      if Array.length rankings.(r) = 0 then
        rankings.(r) <- ranking faces ~bold:st.bold ~italic:st.italic;
      rankings.(r)
    in
    let items = Dynarray.create () and missing = ref [] in
    let has u = Array.exists (fun f -> Font.glyph f u <> 0) faces in
    let rec set (st : style) s e u =
      let { scripts; color; _ } : style = st in
      let add face glyph =
        Dynarray.add_last items
          { u; face; glyph; s; e; scripts; base = -1; dx = 0.; color }
      in
      let r = ranking st in
      let rec find i =
        if i = Array.length r then None
        else
          match Font.glyph faces.(r.(i)) u with
          | 0 -> find (i + 1)
          | g -> Some (r.(i), g)
      in
      match find 0 with
      | Some (face, glyph) -> add face glyph
      | None -> (
          (* A character no face has is set as its parts, if the faces have
             them: Inter draws ǖ as u, U+0308 and U+0304. *)
          match decompose ~has u with
          | Some ps ->
              Array.iter (set st s e) (normalize ~has (Array.of_list ps))
          | None ->
              if not (List.exists (Uchar.equal u) !missing) then
                missing := u :: !missing;
              add r.(0) 0)
    in
    let span { chars; style = st } =
      let s = st.k *. size and e = st.d *. size in
      (* [each ~ignorables f i] is [f] on each character of [chars] from [i],
         default ignorable ones only if [ignorables]. *)
      let rec each ~ignorables f i =
        if i < String.length chars then begin
          let d = String.get_utf_8_uchar chars i in
          let u = Uchar.utf_decode_uchar d in
          if not (is_default_ignorable u) then begin
            if not (Float.is_finite s && s > 0.) then
              err "size %s of U+%04X is not finite and positive" (Float_print.g s)
                (Uchar.to_int u);
            f u
          end
          else if ignorables then f u;
          each ~ignorables f (i + Uchar.utf_decode_length d)
        end
      in
      let rec composing i =
        i < String.length chars
        &&
        let d = String.get_utf_8_uchar chars i in
        composes (Uchar.utf_decode_uchar d)
        || composing (i + Uchar.utf_decode_length d)
      in
      (* Only what composes changes the characters before it, and [set]
         decomposes a character no face has, so a span without it is set as
         decoded. *)
      if not (composing 0) then each ~ignorables:false (set st s e) 0
      else begin
        (* Default ignorables stay until marks are normalized: they are of class
           0, so U+034F COMBINING GRAPHEME JOINER keeps marks after it from
           composing with or moving before the characters before it. *)
        let us = Dynarray.create () in
        each ~ignorables:true (Dynarray.add_last us) 0;
        Array.iter
          (fun u -> if not (is_default_ignorable u) then set st s e u)
          (normalize ~has (Dynarray.to_array us))
      end
    in
    (* A mark that no face has or without ink is set as any character is. *)
    let stands { u; face; glyph; _ } =
      is_mark u && glyph <> 0 && Option.is_some (Font.ink faces.(face) glyph)
    in
    let rec marks_end j =
      if j < Dynarray.length items && stands (Dynarray.get items j) then
        marks_end (j + 1)
      else j
    in
    let rec stacks i =
      if i < Dynarray.length items then begin
        let j = marks_end (i + 1) in
        if j > i + 1 && not (is_mark (Dynarray.get items i).u) then
          stack faces items i j;
        stacks j
      end
    in
    let paragraph spans =
      let first = Dynarray.length items in
      List.iter span spans;
      stacks first;
      Dynarray.length items
    in
    let ends = List.map paragraph (paragraphs text) in
    (Dynarray.to_array items, ends, List.rev !missing)

  (* Setting a line

     [set faces items xs ends lo hi] sets the paragraph [items.(lo)] to
     [items.(hi - 1)] on one line: [xs] takes the origin of each item and [ends]
     the end of the text up to it. *)
  let set faces items xs ends lo hi =
    let script it depth = List.nth_opt it.scripts depth in
    (* The end of the items from [i] in one script [depth] deep. *)
    let rec script_end i hi depth =
      let j = i + 1 in
      if j < hi && script items.(j) depth = script items.(i) depth then
        script_end j hi depth
      else j
    in
    let kerning i it =
      if i < 0 then 0.
      else
        let p = items.(i) in
        if p.face = it.face && Float.equal p.s it.s && Float.equal p.e it.e then
          Font.kerning faces.(it.face) p.glyph it.glyph *. it.s
        else 0.
    in
    (* How far the ink of item [i], an italic [f], passes its advance. *)
    let overhang i =
      if i < 0 then 0.
      else
        let { face; glyph; s; _ } = items.(i) in
        match Font.ink faces.(face) glyph with
        | None -> 0.
        | Some b ->
            s *. Float.max 0. (Box2.maxx b -. Font.advance faces.(face) glyph)
    in
    (* [row i hi depth prev pen] sets the items from [i] up to [hi], all in the
       same [depth] scripts, from [pen] and is where they end. [prev] is the
       last item before [i] set in these scripts alone, [-1] if a script follows
       it. *)
    let rec row i hi depth prev pen =
      if i = hi then pen
      else
        let it = items.(i) in
        match script it depth with
        | None when it.base >= 0 ->
            xs.(i) <- xs.(it.base) +. it.dx;
            ends.(i) <- pen;
            row (i + 1) hi depth prev pen
        | None ->
            let pen = pen +. kerning prev it in
            xs.(i) <- pen;
            let pen = pen +. (Font.advance faces.(it.face) it.glyph *. it.s) in
            ends.(i) <- pen;
            row (i + 1) hi depth i pen
        | Some _ ->
            (* A script and the opposite one after it both start here. *)
            let j = script_end i hi depth in
            let k =
              if j < hi && script items.(j) depth <> None then
                script_end j hi depth
              else j
            in
            let part i j =
              if i = j then pen
              else
                let lean =
                  if script items.(i) depth = Some Sup then overhang prev
                  else 0.
                in
                row i j (depth + 1) (-1) (pen +. lean)
            in
            let pen = Float.max (part i j) (part j k) in
            ends.(k - 1) <- pen;
            row k hi depth (-1) pen
    in
    ignore (row lo hi 0 (-1) 0. : float)

  (* Breaking lines *)

  type line = { first : int; last : int; w : float }

  (* [break width items xs ends lo hi add] calls [add] on the lines of the
     paragraph [items.(lo)] to [items.(hi - 1)], set on one line by {!set}, each
     as the items it draws and its width. *)
  let break width items xs ends lo hi add =
    let line first last =
      let w = if last = first then 0. else ends.(last - 1) -. xs.(first) in
      { first; last; w }
    in
    (* The line from [first] has its glyphs before [i] end at [last], and its
       last end point that fitted at [fit], [-1] for none, where they ended at
       [fit_last]. *)
    let rec scan first i last fit fit_last =
      let l = line first last in
      let at_end = i = hi in
      let at_break =
        (not at_end) && i > first && last > lo
        && is_space items.(i - 1)
        && (not (is_space items.(i)))
        && items.(i).base < 0 && items.(i).scripts = []
      in
      if (at_end || at_break) && l.w > width && fit >= 0 then begin
        add (line first fit_last);
        scan fit fit fit (-1) fit
      end
      else if at_end then add l
      else if at_break && l.w > width then begin
        add l;
        scan i i i (-1) i
      end
      else
        let fit, fit_last = if at_break then (i, last) else (fit, fit_last) in
        scan first (i + 1)
          (if is_space items.(i) then last else i + 1)
          fit fit_last
    in
    scan lo lo lo (-1) lo

  (* Layouts *)

  let finite what x =
    if not (Float.is_finite x) then err "%s is not finite" what

  (* [place faces items xs ~x ~y i j] is the run of the items from [i] up to [j]
     excluded, where [xs] starts at [x], with the line's baseline at [y], and
     the run's ink. *)
  let place faces items xs ~x ~y i j =
    let it = items.(i) in
    let n = j - i in
    let text = Buffer.create (2 * n) in
    let glyphs = Array.make n 0 and rxs = Array.make n 0. in
    for k = 0 to n - 1 do
      let it = items.(i + k) in
      finite "a glyph's origin" (x +. xs.(i + k));
      Buffer.add_utf_8_uchar text it.u;
      glyphs.(k) <- it.glyph;
      rxs.(k) <- xs.(i + k) -. xs.(i)
    done;
    let ox = x +. xs.(i) and oy = y +. it.e in
    finite "a glyph's origin" oy;
    let run =
      Run.v ~font:faces.(it.face) ~size:it.s ~text:(Buffer.contents text)
        ~glyphs ~xs:rxs ()
    in
    let ink =
      match Run.bounds run with
      | exception Invalid_argument _ -> err "the ink is not finite"
      | None -> None
      | Some b ->
          let x0 = Box2.minx b +. ox and x1 = Box2.maxx b +. ox in
          let y0 = Box2.miny b +. oy and y1 = Box2.maxy b +. oy in
          List.iter (finite "the ink") [ x0; x1; y0; y1 ];
          Some (Box2.of_pts (P2.v x0 y0) (P2.v x1 y1))
    in
    ({ color = it.color; at = P2.v ox oy; run }, ink)

  let v ?(width = infinity) ?(halign = `Left) ?(valign = `Baseline) ~fonts ~size
      text =
    let faces = Array.of_list fonts in
    if Array.length faces = 0 then err "no fonts";
    if not (Float.is_finite size && size > 0.) then
      err "size %s is not finite and positive" (Float_print.g size);
    if not (width >= 0.) then err "width %s is negative or nan" (Float_print.g width);
    let items, ends, missing = items faces ~size text in
    let xs = Array.make (Array.length items) 0. in
    let item_ends = Array.make (Array.length items) 0. in
    let lines = Dynarray.create () in
    let rec paragraphs lo = function
      | [] -> ()
      | hi :: ends ->
          set faces items xs item_ends lo hi;
          break width items xs item_ends lo hi (Dynarray.add_last lines);
          paragraphs hi ends
    in
    paragraphs 0 ends;
    let lines = Dynarray.to_array lines in
    let n = Array.length lines in
    let p = faces.(0) in
    let ascent = Array.make n (Font.ascent p *. size) in
    let descent = Array.make n (Font.descent p *. size) in
    let cap_size = ref 0. in
    Array.iteri
      (fun l { first; last; _ } ->
        for i = first to last - 1 do
          let { face; glyph; s; e; base; _ } = items.(i) in
          let f = faces.(face) in
          let reach up down =
            ascent.(l) <- Float.max ascent.(l) ((up *. s) +. e);
            descent.(l) <- Float.max descent.(l) ((down *. s) -. e)
          in
          (* Every glyph reaches as far as its ink, and one other than a mark
             also as far as its face's metrics: a mark's would make the line of
             every raised accent taller. *)
          Option.iter
            (fun b -> reach (Box2.maxy b) (0. -. Box2.miny b))
            (Font.ink f glyph);
          if base < 0 then begin
            reach (Font.ascent f) (Font.descent f);
            if l = 0 && e = 0. then cap_size := Float.max !cap_size s
          end
        done)
      lines;
    let cap = Font.cap_height p *. if !cap_size > 0. then !cap_size else size in
    let baselines = Array.make n 0. in
    for l = 1 to n - 1 do
      baselines.(l) <-
        baselines.(l - 1)
        +. descent.(l - 1)
        +. (Font.line_gap p *. size)
        +. ascent.(l)
    done;
    (* [baselines] are depths under the first baseline, in reading order; [dy]
       is the first baseline's y. Here and below, [0. -. x] keeps a zero offset
       at [0.] rather than [-0.], which [pp] would print. *)
    let dy =
      match valign with
      | `Top -> 0. -. ascent.(0)
      | `Cap -> 0. -. cap
      | `Middle -> 0.5 *. (baselines.(n - 1) -. cap)
      | `Baseline -> baselines.(n - 1)
      | `Bottom -> baselines.(n - 1) +. descent.(n - 1)
    in
    let runs = Dynarray.create () and ink = ref None in
    let minx = ref infinity and miny = ref infinity in
    let maxx = ref neg_infinity and maxy = ref neg_infinity in
    Array.iteri
      (fun l { first; last; w } ->
        let x =
          match halign with
          | `Left -> 0.
          | `Center -> 0. -. (w /. 2.)
          | `Right -> 0. -. w
        in
        let x0 = if first < last then xs.(first) else 0. in
        let y = dy -. baselines.(l) in
        let top = y +. ascent.(l) and bottom = y -. descent.(l) in
        List.iter (finite "a line's box") [ x; x +. w; top; bottom ];
        minx := Float.min !minx x;
        maxx := Float.max !maxx (x +. w);
        miny := Float.min !miny bottom;
        maxy := Float.max !maxy top;
        (* A mark is a run of its own: a viewer of SVG places the marks inside a
           run itself, whatever the run says. A script is too, since its glyphs
           may lie left of the ones before. *)
        let same it it' =
          it.base < 0 && it'.base < 0 && it.scripts = it'.scripts
          && it'.face = it.face && Float.equal it'.s it.s
          && Float.equal it'.e it.e
          && (it'.color == it.color
             || Option.equal Color.equal it'.color it.color)
        in
        let rec runs_from i =
          if i < last then begin
            let j = ref (i + 1) in
            while !j < last && same items.(i) items.(!j) do
              incr j
            done;
            let placed, b = place faces items xs ~x:(x -. x0) ~y i !j in
            Dynarray.add_last runs placed;
            Option.iter
              (fun b ->
                ink :=
                  Some (match !ink with None -> b | Some u -> Box2.union u b))
              b;
            runs_from !j
          end
        in
        runs_from first)
      lines;
    {
      box = Box2.of_pts (P2.v !minx !miny) (P2.v !maxx !maxy);
      ink = !ink;
      runs = Dynarray.to_array runs;
      missing;
    }

  let box l = l.box
  let ink l = l.ink
  let missing l = l.missing

  let fold f acc l =
    let acc = ref acc in
    for i = 0 to Array.length l.runs - 1 do
      let ({ color; at; run } : placed) = Array.unsafe_get l.runs i in
      acc := f !acc color at run
    done;
    !acc

  let equal l l' =
    l == l'
    || Box2.equal l.box l'.box
       && Array.length l.runs = Array.length l'.runs
       && Array.for_all2
            (fun (a : placed) (b : placed) ->
              Option.equal Color.equal a.color b.color
              && P2.equal a.at b.at && Run.equal a.run b.run)
            l.runs l'.runs

  let pp ppf l =
    Format.fprintf ppf "@[<v 1>(layout %a" Box2.pp l.box;
    Array.iter
      (fun ({ color; at; run } : placed) ->
        Format.fprintf ppf "@ @[<1>(%a@ %a@ %a)@]" P2.pp at
          (Format.pp_print_option
             ~none:(fun ppf () -> Format.pp_print_char ppf '-')
             Color.pp)
          color Run.pp run)
      l.runs;
    Format.fprintf ppf ")@]"
end
