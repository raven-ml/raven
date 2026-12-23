(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Hugin_gg
open Hugin_literal

type glyph = int
type slant = [ `Normal | `Italic | `Oblique ]
type error = Io of string | Malformed of string | Unsupported of string

let pp_error ppf = function
  | Io msg -> Format.pp_print_string ppf msg
  | Malformed msg -> Format.fprintf ppf "malformed font: %s" msg
  | Unsupported msg -> Format.fprintf ppf "unsupported font: %s" msg

exception Decode_error of error

let malformed fmt =
  Printf.ksprintf (fun msg -> raise (Decode_error (Malformed msg))) fmt

let unsupported fmt =
  Printf.ksprintf (fun msg -> raise (Decode_error (Unsupported msg))) fmt

(* Tables

   A table is a range of the font's bytes. Reads are relative to its start and
   fail as malformed past its end, so that a decoded font never reads outside
   what it validated. Positions are sums of offsets read from the file, never
   negative. *)

type range = File | Table of string | Glyph of int
type table = { s : string; range : range; off : int; len : int }

(* [past t i] fails on a read of [t] that would end at its byte [i]. Messages
   give positions in the file. *)
let past t i =
  match t.range with
  | File -> malformed "the file ends before byte %d" i
  | Table tag -> malformed "the '%s' table ends before byte %d" tag (t.off + i)
  | Glyph g -> malformed "the data of glyph %d ends before byte %d" g (t.off + i)

(* [check_end t stop] checks that [t] holds its bytes before [stop]. *)
let check_end t stop = if stop > t.len then past t stop

let u8 t i =
  check_end t (i + 1);
  Char.code (String.unsafe_get t.s (t.off + i))

let i8 t i =
  let v = u8 t i in
  if v >= 0x80 then v - 0x100 else v

let u16 t i =
  check_end t (i + 2);
  String.get_uint16_be t.s (t.off + i)

let i16 t i =
  check_end t (i + 2);
  String.get_int16_be t.s (t.off + i)

let i32 t i =
  check_end t (i + 4);
  Int32.to_int (String.get_int32_be t.s (t.off + i))

let u32 t i = i32 t i land 0xFFFF_FFFF

let directory s =
  let file = { s; range = File; off = 0; len = String.length s } in
  (match u32 file 0 with
  | 0x00010000 | 0x74727565 | 0x4F54544F -> ()
  | 0x74746366 -> unsupported "font collection"
  | 0x774F4646 | 0x774F4632 -> unsupported "WOFF compression"
  | _ -> malformed "not an OpenType file");
  let tables = Hashtbl.create 16 in
  for i = u16 file 4 - 1 downto 0 do
    let r = 12 + (16 * i) in
    let off = u32 file (r + 8) and len = u32 file (r + 12) in
    let tag = String.sub s r 4 in
    if off + len > String.length s then
      malformed "the '%s' table extends past the end of the file" tag;
    Hashtbl.replace tables tag { s; range = Table tag; off; len }
  done;
  tables

(* Character maps *)

type cmap =
  | Segments of {
      sub : table;
      ends : int array;
      starts : int array;
      deltas : int array;
      offsets : int array;
    }
    (* [offsets.(i)] is the position in [sub] of the glyph id of segment [i]'s
       start, or [-1] if the segment adds its delta to characters. *)
  | Groups of { starts : int array; ends : int array; glyphs : int array }

(* A table starting at [pos] of [t], ending with it; past its end it is empty,
   and every read of it fails. *)
let subtable (t : table) pos = { t with off = t.off + pos; len = t.len - pos }

(* Format 4 segments, the last of which, starting at U+FFFF, maps nothing. *)
let segments sub =
  let seg2 = u16 sub 6 in
  if seg2 mod 2 = 1 then malformed "'cmap' format 4: odd segment count";
  let n = seg2 / 2 in
  let ends = Array.init n (fun i -> u16 sub (14 + (2 * i))) in
  let starts = Array.init n (fun i -> u16 sub (16 + seg2 + (2 * i))) in
  let deltas = Array.init n (fun i -> u16 sub (16 + (2 * seg2) + (2 * i))) in
  let offsets =
    Array.init n (fun i ->
        let pos = 16 + (3 * seg2) + (2 * i) in
        match u16 sub pos with
        | 0 -> -1
        | ro ->
            let start = starts.(i) and stop = ends.(i) in
            if start <= stop && start <> 0xFFFF then
              check_end sub (pos + ro + (2 * (stop - start)) + 2);
            pos + ro)
  in
  for i = 1 to n - 1 do
    if ends.(i) <= ends.(i - 1) then
      malformed "'cmap' format 4: segments not in increasing order"
  done;
  Segments { sub; ends; starts; deltas; offsets }

let groups sub =
  let n = u32 sub 12 in
  check_end sub (16 + (12 * n));
  let field k i = u32 sub (16 + (12 * i) + k) in
  let starts = Array.init n (field 0) in
  let ends = Array.init n (field 4) in
  let glyphs = Array.init n (field 8) in
  for i = 0 to n - 1 do
    if starts.(i) > ends.(i) || (i > 0 && starts.(i) <= ends.(i - 1)) then
      malformed "'cmap' format 12: groups not in increasing order"
  done;
  Groups { starts; ends; glyphs }

(* The Unicode subtable to read: format 12 over format 4, then the Windows
   platform over the Unicode one. *)
let cmap t =
  let best = ref None and best_rank = ref (-1) in
  for i = 0 to u16 t 2 - 1 do
    let r = 4 + (8 * i) in
    let platform = u16 t r and encoding = u16 t (r + 2) in
    let sub = subtable t (u32 t (r + 4)) in
    let unicode =
      platform = 0 || (platform = 3 && (encoding = 1 || encoding = 10))
    in
    let rank =
      match u16 sub 0 with
      | 12 -> 2 + Bool.to_int (platform = 3)
      | 4 -> Bool.to_int (platform = 3)
      | _ -> -1
    in
    if unicode && rank > !best_rank then begin
      best := Some sub;
      best_rank := rank
    end
  done;
  match !best with
  | None -> unsupported "no Unicode character map of format 4 or 12"
  | Some sub -> if u16 sub 0 = 12 then groups sub else segments sub

(* [search n f] is the least [i] in [0;n[ with [f i], or [n] if there is none;
   [f] is monotone. *)
let search n f =
  let rec loop lo hi =
    if lo >= hi then lo
    else
      let mid = (lo + hi) / 2 in
      if f mid then loop lo mid else loop (mid + 1) hi
  in
  loop 0 n

let lookup cmap c =
  match cmap with
  | Segments { sub; ends; starts; deltas; offsets } ->
      let i = search (Array.length ends) (fun i -> ends.(i) >= c) in
      if i = Array.length ends || starts.(i) > c || starts.(i) = 0xFFFF then 0
      else if offsets.(i) < 0 then (c + deltas.(i)) land 0xFFFF
      else
        let g = u16 sub (offsets.(i) + (2 * (c - starts.(i)))) in
        if g = 0 then 0 else (g + deltas.(i)) land 0xFFFF
  | Groups { starts; ends; glyphs } ->
      let i = search (Array.length ends) (fun i -> ends.(i) >= c) in
      if i = Array.length ends || starts.(i) > c then 0
      else glyphs.(i) + (c - starts.(i))

(* Kerning *)

(* A [GPOS] pair adjustment subtable, positions relative to the table. *)
type pairs =
  | Glyph_pairs of {
      coverage : int;
      format1 : int;
      format2 : int;
      sets : int array;
    }
  | Class_pairs of {
      coverage : int;
      format1 : int;
      format2 : int;
      classes1 : int;
      classes2 : int;
      count2 : int;
      records : int;
    }

(* A horizontal format 0 subtable of a [kern] table: the position of its pairs,
   their count, and whether its values replace those of the subtables before it
   (coverage bit 3, "override"). *)
type kern_subtable = { pairs : int; count : int; override : bool }

type kerning =
  | No_kerning
  | Gpos of { gpos : table; lookups : pairs list list }
  | Kern of { kern : table; subtables : kern_subtable list }

let value_size format =
  let n = ref 0 in
  for bit = 0 to 7 do
    if format land (1 lsl bit) <> 0 then incr n
  done;
  2 * !n

(* The x advance in the value record at [pos] of format [format]. *)
let x_advance t pos format =
  if format land 0x4 = 0 then 0
  else
    i16 t
      (pos
      + (2 * Bool.to_int (format land 1 <> 0))
      + (2 * Bool.to_int (format land 2 <> 0)))

(* [check_coverage t pos] checks the coverage table at [pos] and is the largest
   coverage index it gives, or [-1] if it covers nothing. *)
let check_coverage t pos =
  match u16 t pos with
  | 1 ->
      let n = u16 t (pos + 2) in
      for i = 0 to n - 1 do
        let g = u16 t (pos + 4 + (2 * i)) in
        if i > 0 && g <= u16 t (pos + 2 + (2 * i)) then
          malformed "'GPOS': coverage not in increasing order"
      done;
      n - 1
  | 2 ->
      let n = u16 t (pos + 2) in
      let last = ref (-1) in
      for i = 0 to n - 1 do
        let r = pos + 4 + (6 * i) in
        let start = u16 t r and stop = u16 t (r + 2) in
        if start > stop || (i > 0 && start <= u16 t (r - 4)) then
          malformed "'GPOS': coverage ranges not in increasing order";
        last := Int.max !last (u16 t (r + 4) + stop - start)
      done;
      !last
  | f -> malformed "'GPOS': coverage format %d" f

let coverage_index t pos g =
  match u16 t pos with
  | 1 ->
      let n = u16 t (pos + 2) in
      let i = search n (fun i -> u16 t (pos + 4 + (2 * i)) >= g) in
      if i < n && u16 t (pos + 4 + (2 * i)) = g then i else -1
  | _ ->
      let n = u16 t (pos + 2) in
      let i = search n (fun i -> u16 t (pos + 6 + (6 * i)) >= g) in
      let r = pos + 4 + (6 * i) in
      if i < n && u16 t r <= g then u16 t (r + 4) + g - u16 t r else -1

let check_classes t pos count =
  match u16 t pos with
  | 1 ->
      for i = 0 to u16 t (pos + 4) - 1 do
        if u16 t (pos + 6 + (2 * i)) >= count then
          malformed "'GPOS': class beyond the class count"
      done
  | 2 ->
      for i = 0 to u16 t (pos + 2) - 1 do
        let r = pos + 4 + (6 * i) in
        if u16 t r > u16 t (r + 2) || (i > 0 && u16 t r <= u16 t (r - 4)) then
          malformed "'GPOS': class ranges not in increasing order";
        if u16 t (r + 4) >= count then
          malformed "'GPOS': class beyond the class count"
      done
  | f -> malformed "'GPOS': class definition format %d" f

let class_of t pos g =
  match u16 t pos with
  | 1 ->
      let start = u16 t (pos + 2) in
      if g >= start && g < start + u16 t (pos + 4) then
        u16 t (pos + 6 + (2 * (g - start)))
      else 0
  | _ ->
      let n = u16 t (pos + 2) in
      let i = search n (fun i -> u16 t (pos + 6 + (6 * i)) >= g) in
      let r = pos + 4 + (6 * i) in
      if i < n && u16 t r <= g then u16 t (r + 4) else 0

let pair_subtable t pos =
  let coverage = pos + u16 t (pos + 2) in
  let format1 = u16 t (pos + 4) and format2 = u16 t (pos + 6) in
  let last = check_coverage t coverage in
  match u16 t pos with
  | 1 ->
      let count = u16 t (pos + 8) in
      if last >= count then malformed "'GPOS': coverage beyond the pair sets";
      let record = 2 + value_size format1 + value_size format2 in
      let sets =
        Array.init count (fun i ->
            let set = pos + u16 t (pos + 10 + (2 * i)) in
            let n = u16 t set in
            check_end t (set + 2 + (n * record));
            for j = 1 to n - 1 do
              if
                u16 t (set + 2 + (j * record))
                <= u16 t (set + 2 + ((j - 1) * record))
              then malformed "'GPOS': pairs not in increasing order"
            done;
            set)
      in
      Glyph_pairs { coverage; format1; format2; sets }
  | 2 ->
      let classes1 = pos + u16 t (pos + 8)
      and classes2 = pos + u16 t (pos + 10) in
      let count1 = u16 t (pos + 12) and count2 = u16 t (pos + 14) in
      if count1 = 0 || count2 = 0 then malformed "'GPOS': empty class matrix";
      check_classes t classes1 count1;
      check_classes t classes2 count2;
      let records = pos + 16 in
      let size = value_size format1 + value_size format2 in
      check_end t (records + (count1 * count2 * size));
      Class_pairs
        { coverage; format1; format2; classes1; classes2; count2; records }
  | f -> malformed "'GPOS': pair adjustment format %d" f

(* The pair adjustment subtables of the lookups that [kern] features refer to,
   each lookup once, in lookup order, or [None] if no feature is [kern]. *)
let gpos t =
  let features = u16 t 6 and lookup_list = u16 t 8 in
  let lookup_count = u16 t lookup_list in
  let has_kern = ref false in
  let kern = Array.make lookup_count false in
  for i = 0 to u16 t features - 1 do
    let r = features + 2 + (6 * i) in
    if u32 t r = 0x6B65726E (* "kern" *) then begin
      has_kern := true;
      let f = features + u16 t (r + 4) in
      for j = 0 to u16 t (f + 2) - 1 do
        let l = u16 t (f + 4 + (2 * j)) in
        if l >= lookup_count then malformed "'GPOS': lookup %d does not exist" l;
        kern.(l) <- true
      done
    end
  done;
  let lookups = ref [] in
  for l = lookup_count - 1 downto 0 do
    if kern.(l) then begin
      let pos = lookup_list + u16 t (lookup_list + 2 + (2 * l)) in
      let kind = u16 t pos in
      let subtables =
        List.init (u16 t (pos + 4)) (fun i -> pos + u16 t (pos + 6 + (2 * i)))
        |> List.filter_map (fun st ->
            match kind with
            | 2 -> Some (pair_subtable t st)
            | 9 when u16 t (st + 2) = 2 ->
                Some (pair_subtable t (st + u32 t (st + 4)))
            | _ -> None)
      in
      lookups := subtables :: !lookups
    end
  done;
  if !has_kern then Some (Gpos { gpos = t; lookups = !lookups }) else None

let pair_x_advance t g g' = function
  | Glyph_pairs { coverage; format1; format2; sets } ->
      let i = coverage_index t coverage g in
      if i < 0 then None
      else
        let set = sets.(i) in
        let record = 2 + value_size format1 + value_size format2 in
        let n = u16 t set in
        let j = search n (fun j -> u16 t (set + 2 + (j * record)) >= g') in
        let r = set + 2 + (j * record) in
        if j < n && u16 t r = g' then Some (x_advance t (r + 2) format1)
        else None
  | Class_pairs
      { coverage; format1; format2; classes1; classes2; count2; records } ->
      if coverage_index t coverage g < 0 then None
      else
        let c1 = class_of t classes1 g and c2 = class_of t classes2 g' in
        let size = value_size format1 + value_size format2 in
        Some (x_advance t (records + (size * ((c1 * count2) + c2))) format1)

(* The horizontal, non-minimum, non-cross-stream format 0 subtables of a version
   0 [kern] table. *)
let kern t =
  if u16 t 0 <> 0 then No_kerning
  else
    let rec subtables i pos acc =
      if i = 0 then List.rev acc
      else
        let coverage = u16 t (pos + 4) in
        let n = u16 t (pos + 6) in
        let acc =
          if coverage land 0xFF07 = 1 then begin
            check_end t (pos + 14 + (6 * n));
            for j = 1 to n - 1 do
              let key k =
                (u16 t (pos + 14 + (6 * k)) lsl 16)
                lor u16 t (pos + 16 + (6 * k))
              in
              if key j <= key (j - 1) then
                malformed "'kern': pairs not in increasing order"
            done;
            { pairs = pos + 14; count = n; override = coverage land 8 <> 0 }
            :: acc
          end
          else acc
        in
        subtables (i - 1) (pos + u16 t (pos + 2)) acc
    in
    Kern { kern = t; subtables = subtables (u16 t 2) 4 [] }

(* [kern_value t st g g' acc] is [acc] with the value [st] gives the pair added,
   or put in its place if [st] overrides. *)
let kern_value t st g g' acc =
  let key = (g lsl 16) lor g' in
  let entry j =
    (u16 t (st.pairs + (6 * j)) lsl 16) lor u16 t (st.pairs + 2 + (6 * j))
  in
  let j = search st.count (fun j -> entry j >= key) in
  if j >= st.count || entry j <> key then acc
  else
    let v = i16 t (st.pairs + 4 + (6 * j)) in
    if st.override then v else acc + v

(* Glyph outlines *)

type shape =
  | Empty
  | Simple of {
      ends : int array;
      on : Bytes.t;
      xs : float array;
      ys : float array;
    }
  | Composite of (int * Affine.t) list (* Components and their maps. *)

let simple g t contours =
  let ends = Array.init contours (fun i -> u16 t (10 + (2 * i))) in
  for i = 1 to contours - 1 do
    if ends.(i) <= ends.(i - 1) then
      malformed "glyph %d: contour ends not in increasing order" g
  done;
  let n = ends.(contours - 1) + 1 in
  let flags = Bytes.create n in
  let p = ref (12 + (2 * contours) + u16 t (10 + (2 * contours))) in
  let i = ref 0 in
  while !i < n do
    let f = u8 t !p in
    incr p;
    let repeat =
      if f land 8 <> 0 then (
        let r = u8 t !p in
        incr p;
        r)
      else 0
    in
    if !i + repeat >= n then
      malformed "glyph %d: flags repeat past its points" g;
    Bytes.fill flags !i (repeat + 1) (Char.unsafe_chr f);
    i := !i + repeat + 1
  done;
  let coords short same =
    let v = ref 0 in
    Array.init n (fun i ->
        let f = Char.code (Bytes.unsafe_get flags i) in
        if f land short <> 0 then begin
          let d = u8 t !p in
          incr p;
          v := if f land same <> 0 then !v + d else !v - d
        end
        else if f land same = 0 then begin
          v := !v + i16 t !p;
          p := !p + 2
        end;
        float !v)
  in
  let xs = coords 0x02 0x10 in
  let ys = coords 0x04 0x20 in
  Simple { ends; on = flags; xs; ys }

let f2dot14 t pos = float (i16 t pos) /. 16384.

let composite g t =
  let rec components pos acc =
    let flags = u16 t pos and c = u16 t (pos + 2) in
    if flags land 0x2 = 0 then
      unsupported "glyph %d: component placed by point matching" g;
    let words = flags land 0x1 <> 0 in
    let dx, dy, pos =
      if words then (float (i16 t (pos + 4)), float (i16 t (pos + 6)), pos + 8)
      else (float (i8 t (pos + 4)), float (i8 t (pos + 5)), pos + 6)
    in
    let xx, yx, xy, yy, pos =
      if flags land 0x8 <> 0 then
        let s = f2dot14 t pos in
        (s, 0., 0., s, pos + 2)
      else if flags land 0x40 <> 0 then
        (f2dot14 t pos, 0., 0., f2dot14 t (pos + 2), pos + 4)
      else if flags land 0x80 <> 0 then
        ( f2dot14 t pos,
          f2dot14 t (pos + 2),
          f2dot14 t (pos + 4),
          f2dot14 t (pos + 6),
          pos + 8 )
      else (1., 0., 0., 1., pos)
    in
    (* With [SCALED_COMPONENT_OFFSET] the offset goes through the scale. *)
    let x0, y0 =
      if flags land 0x800 <> 0 then
        ((xx *. dx) +. (xy *. dy), (yx *. dx) +. (yy *. dy))
      else (dx, dy)
    in
    let acc = (c, { Affine.xx; yx; xy; yy; x0; y0 }) :: acc in
    if flags land 0x20 <> 0 then components pos acc else List.rev acc
  in
  Composite (components 10 [])

(* [origins.(g)] is the x coordinate, among glyph [g]'s own, of its origin:
   rasterizers move a glyph so that the least x its header states is its left
   side bearing. Components are placed by their own coordinates. *)
type glyphs = { glyf : table; loca : int array; origins : int array }

(* A face's outlines: TrueType's quadratic ones or CFF's cubic ones. *)
type outlines = Glyf of glyphs | Cff of Cff.t

let shape glyphs g =
  let start = glyphs.loca.(g) and stop = glyphs.loca.(g + 1) in
  if stop = start then Empty
  else
    let t =
      {
        glyphs.glyf with
        range = Glyph g;
        off = glyphs.glyf.off + start;
        len = stop - start;
      }
    in
    let contours = i16 t 0 in
    check_end t 10 (* The header. *);
    if contours > 0 then simple g t contours
    else if contours < 0 then composite g t
    else Empty

(* Decoding checks every outline whole. Its work is bounded by the size of
   the file, [load_work len] steps for [len] bytes, so that a small
   file whose glyphs expand shared data, components or subroutines, cannot cost
   billions of steps: hugin's own bound, which OpenType does not set. A step is
   a point or component of a TrueType glyph and a byte a CFF glyph runs. *)
let load_work len = 16_777_216 + (64 * len)

let check_work steps len =
  if steps > load_work len then
    unsupported "glyph outlines that expand to more than %d steps from %d bytes"
      (load_work len) len

(* The points and the components of every glyph, composites expanded, each
   checked against 65535: TrueType's point indices are 16-bit, and the bound on
   components keeps the expansion of a composite, which [outline] and [inks]
   walk, linear in its points and components however deeply composites of empty
   glyphs nest. This also rejects cycles of components. *)
let validate_glyphs glyphs n =
  let points = Array.make n (-1) and parts = Array.make n 0 in
  let rec visit g =
    match points.(g) with
    | -2 -> malformed "glyph %d: composite contains itself" g
    | -1 ->
        points.(g) <- -2;
        let p, k =
          match shape glyphs g with
          | Empty -> (0, 0)
          | Simple { xs; _ } -> (Array.length xs, 0)
          | Composite cs ->
              List.fold_left
                (fun (p, k) (c, _) ->
                  if c >= n then
                    malformed "glyph %d: component %d does not exist" g c;
                  visit c;
                  (p + points.(c), k + 1 + parts.(c)))
                (0, 0) cs
        in
        if p > 0xFFFF then malformed "glyph %d: more than 65535 points" g;
        if k > 0xFFFF then malformed "glyph %d: more than 65535 components" g;
        points.(g) <- p;
        parts.(g) <- k
    | _ -> ()
  in
  let steps = ref 0 in
  for g = 0 to n - 1 do
    visit g;
    steps := !steps + points.(g) + parts.(g);
    check_work !steps (String.length glyphs.glyf.s)
  done

(* Faces: what a font's bytes decode to *)

type face = {
  data : string;
  upem : float;
  glyph_count : int;
  advances : float array;
  outlines : outlines;
  ink : float array;
  cmap : cmap;
  kerning : kerning;
  ascent : float;
  descent : float;
  line_gap : float;
  cap_height : float;
  x_height : float;
  italic_angle : float;
  bounds : Box2.t;
  family : string;
  postscript_name : string;
  weight : int;
  slant : slant;
}

let check_glyph fn f g =
  if g < 0 || g >= f.glyph_count then
    invalid_arg
      (Printf.sprintf "Font.%s: glyph %d not in [0, %d]" fn g (f.glyph_count - 1))

let glyph_count f = f.glyph_count

let glyph f u =
  let g = lookup f.cmap (Uchar.to_int u) in
  if g < f.glyph_count then g else 0

let advance f g =
  check_glyph "advance" f g;
  f.advances.(g)

let kerning f g g' =
  check_glyph "kerning" f g;
  check_glyph "kerning" f g';
  let units =
    match f.kerning with
    | No_kerning -> 0
    | Gpos { gpos; lookups } ->
        let rec first = function
          | [] -> 0
          | st :: sts -> (
              match pair_x_advance gpos g g' st with
              | Some v -> v
              | None -> first sts)
        in
        List.fold_left (fun acc subtables -> acc + first subtables) 0 lookups
    | Kern { kern; subtables } ->
        List.fold_left (fun acc st -> kern_value kern st g g' acc) 0 subtables
  in
  float units /. f.upem

(* Outlines are emitted contour by contour from the on-curve point found first,
   or the midpoint of the first two points when a contour has none; between two
   off-curve points lies an implied on-curve midpoint. *)
let contours upem (m : Affine.t) ends on xs ys path =
  let pt x y =
    let x' = (m.xx *. x) +. (m.xy *. y) +. m.x0 in
    let y' = (m.yx *. x) +. (m.yy *. y) +. m.y0 in
    P2.v (x' /. upem) (y' /. upem)
  in
  let path = ref path and start = ref 0 in
  Array.iter
    (fun stop ->
      let n = stop - !start + 1 and base = !start in
      start := stop + 1;
      if n >= 2 then begin
        let on i = Char.code (Bytes.get on (base + (i mod n))) land 1 <> 0 in
        let x i = xs.(base + (i mod n)) and y i = ys.(base + (i mod n)) in
        let first =
          let rec find i =
            if i >= n then -1 else if on i then i else find (i + 1)
          in
          find 0
        in
        let sx, sy, first =
          if first >= 0 then (x first, y first, first)
          else ((x 0 +. x 1) /. 2., (y 0 +. y 1) /. 2., 0)
        in
        path := Path.move_to (pt sx sy) !path;
        let ctrl = ref None in
        let curve_to ex ey =
          match !ctrl with
          | None -> path := Path.line_to (pt ex ey) !path
          | Some (cx, cy) ->
              path := Path.quad_to (pt cx cy) (pt ex ey) !path;
              ctrl := None
        in
        (* A line back to the start is left to [close]. *)
        for i = first + 1 to first + n do
          if on i then
            begin if i < first + n || Option.is_some !ctrl then
              curve_to (x i) (y i)
            end
          else begin
            (match !ctrl with
            | Some (cx, cy) -> curve_to ((cx +. x i) /. 2.) ((cy +. y i) /. 2.)
            | None -> ());
            ctrl := Some (x i, y i)
          end
        done;
        (match !ctrl with Some _ -> curve_to sx sy | None -> ());
        path := Path.close !path
      end)
    ends;
  !path

(* A CFF outline's points, in font units with y up, are mapped as TrueType's
   are. A contour starts at its first segment, so that a [moveto] that draws
   nothing leaves no subpath. *)
let cff_outline ?spent cff upem g =
  let pt x y = P2.v (x /. upem) (y /. upem) in
  let path = ref Path.empty and start = ref None in
  let draw () =
    Option.iter (fun p -> path := Path.move_to p !path) !start;
    start := None
  in
  let sink =
    {
      Cff.move = (fun x y -> start := Some (pt x y));
      line =
        (fun x y ->
          draw ();
          path := Path.line_to (pt x y) !path);
      curve =
        (fun xa ya xb yb x y ->
          draw ();
          path := Path.cubic_to (pt xa ya) (pt xb yb) (pt x y) !path);
      close =
        (fun () ->
          if Option.is_none !start then path := Path.close !path;
          start := None);
    }
  in
  (match spent with
  | None -> Cff.run cff g sink
  | Some spent -> spent := !spent + Cff.check cff g sink);
  !path

let glyph_outline outlines upem g =
  match outlines with
  | Cff cff -> cff_outline cff upem g
  | Glyf glyphs ->
      let rec emit g m path =
        match shape glyphs g with
        | Empty -> path
        | Simple { ends; on; xs; ys } -> contours upem m ends on xs ys path
        | Composite cs ->
            List.fold_left
              (fun path (c, cm) -> emit c Affine.(m * cm) path)
              path cs
      in
      emit g (Affine.translate (-.float glyphs.origins.(g)) 0.) Path.empty

let outline f g =
  check_glyph "outline" f g;
  glyph_outline f.outlines f.upem g

(* The ink boxes of glyphs [0] to [n - 1], four floats each, [minx], [miny],
   [maxx] and [maxy], or four NaNs for a glyph without ink. *)
let inks outline n =
  let ink = Array.make (4 * n) Float.nan in
  for g = 0 to n - 1 do
    match Path.bounds (outline g) with
    | None -> ()
    | Some b ->
        ink.(4 * g) <- Box2.minx b;
        ink.((4 * g) + 1) <- Box2.miny b;
        ink.((4 * g) + 2) <- Box2.maxx b;
        ink.((4 * g) + 3) <- Box2.maxy b
  done;
  ink

let ink f g =
  check_glyph "ink" f g;
  (* [g < glyph_count f], so [(4 * g) + 3] indexes [f.ink]. *)
  let minx = Array.unsafe_get f.ink (4 * g) in
  if Float.is_nan minx then None
  else
    let miny = Array.unsafe_get f.ink ((4 * g) + 1) in
    let maxx = Array.unsafe_get f.ink ((4 * g) + 2) in
    let maxy = Array.unsafe_get f.ink ((4 * g) + 3) in
    Some (Box2.of_pts (P2.v minx miny) (P2.v maxx maxy))

(* Names *)

(* Characters 0x80 to 0xFF of Mac OS Roman. *)
let mac_roman =
  [|
    0x00C4; 0x00C5; 0x00C7; 0x00C9; 0x00D1; 0x00D6; 0x00DC; 0x00E1; 0x00E0;
    0x00E2; 0x00E4; 0x00E3; 0x00E5; 0x00E7; 0x00E9; 0x00E8; 0x00EA; 0x00EB;
    0x00ED; 0x00EC; 0x00EE; 0x00EF; 0x00F1; 0x00F3; 0x00F2; 0x00F4; 0x00F6;
    0x00F5; 0x00FA; 0x00F9; 0x00FB; 0x00FC; 0x2020; 0x00B0; 0x00A2; 0x00A3;
    0x00A7; 0x2022; 0x00B6; 0x00DF; 0x00AE; 0x00A9; 0x2122; 0x00B4; 0x00A8;
    0x2260; 0x00C6; 0x00D8; 0x221E; 0x00B1; 0x2264; 0x2265; 0x00A5; 0x00B5;
    0x2202; 0x2211; 0x220F; 0x03C0; 0x222B; 0x00AA; 0x00BA; 0x03A9; 0x00E6;
    0x00F8; 0x00BF; 0x00A1; 0x00AC; 0x221A; 0x0192; 0x2248; 0x2206; 0x00AB;
    0x00BB; 0x2026; 0x00A0; 0x00C0; 0x00C3; 0x00D5; 0x0152; 0x0153; 0x2013;
    0x2014; 0x201C; 0x201D; 0x2018; 0x2019; 0x00F7; 0x25CA; 0x00FF; 0x0178;
    0x2044; 0x20AC; 0x2039; 0x203A; 0xFB01; 0xFB02; 0x2021; 0x00B7; 0x201A;
    0x201E; 0x2030; 0x00C2; 0x00CA; 0x00C1; 0x00CB; 0x00C8; 0x00CD; 0x00CE;
    0x00CF; 0x00CC; 0x00D3; 0x00D4; 0xF8FF; 0x00D2; 0x00DA; 0x00DB; 0x00D9;
    0x0131; 0x02C6; 0x02DC; 0x00AF; 0x02D8; 0x02D9; 0x02DA; 0x00B8; 0x02DD;
    0x02DB; 0x02C7;
  |]
[@@ocamlformat "disable"]

let decode_name t ~utf_16 pos len =
  check_end t (pos + len);
  let b = Buffer.create len in
  let s = String.sub t.s (t.off + pos) len in
  let i = ref 0 in
  while !i < len do
    if utf_16 then begin
      let d = String.get_utf_16be_uchar s !i in
      Buffer.add_utf_8_uchar b (Uchar.utf_decode_uchar d);
      i := !i + Uchar.utf_decode_length d
    end
    else begin
      let c = Char.code s.[!i] in
      Buffer.add_utf_8_uchar b
        (Uchar.of_int (if c < 0x80 then c else mac_roman.(c - 0x80)));
      incr i
    end
  done;
  Buffer.contents b

(* The name [id] of the US English Windows Unicode record, else of the first
   Windows Unicode record, else of the first Macintosh Roman one. *)
let name t id =
  let strings = u16 t 4 in
  let us = ref None and windows = ref None and mac = ref None in
  for i = u16 t 2 - 1 downto 0 do
    let r = 6 + (12 * i) in
    if u16 t (r + 6) = id then begin
      let platform = u16 t r and encoding = u16 t (r + 2) in
      let record = Some (strings + u16 t (r + 10), u16 t (r + 8)) in
      if platform = 3 && (encoding = 1 || encoding = 10) then begin
        windows := record;
        if u16 t (r + 4) = 0x409 then us := record
      end
      else if platform = 1 && encoding = 0 then mac := record
    end
  done;
  match (!us, !windows, !mac) with
  | Some (pos, len), _, _ | None, Some (pos, len), _ ->
      Some (decode_name t ~utf_16:true pos len)
  | None, None, Some (pos, len) -> Some (decode_name t ~utf_16:false pos len)
  | None, None, None -> None

(* Loading *)

let decode s =
  let tables = directory s in
  let find tag = Hashtbl.find_opt tables tag in
  let need tag =
    match find tag with Some t -> t | None -> malformed "no '%s' table" tag
  in
  let head = need "head" and hhea = need "hhea" and maxp = need "maxp" in
  if u32 head 12 <> 0x5F0F3CF5 then malformed "'head': wrong magic number";
  let units = u16 head 18 in
  if units < 16 || units > 16384 then
    malformed "'head': %d units per em not in [16, 16384]" units;
  let upem = float units in
  let glyph_count = u16 maxp 4 in
  if glyph_count = 0 then malformed "'maxp': no glyphs";
  let hmetrics = u16 hhea 34 in
  if hmetrics = 0 then malformed "'hhea': no horizontal metrics";
  let hmtx = need "hmtx" in
  let advances =
    Array.init glyph_count (fun g ->
        float (u16 hmtx (4 * Int.min g (hmetrics - 1))) /. upem)
  in
  let truetype glyf =
    let loca = need "loca" in
    let long =
      match i16 head 50 with
      | 0 -> false
      | 1 -> true
      | f -> malformed "'head': loca format %d" f
    in
    let loca =
      Array.init (glyph_count + 1) (fun i ->
          if long then u32 loca (4 * i) else 2 * u16 loca (2 * i))
    in
    for i = 0 to glyph_count - 1 do
      if loca.(i + 1) < loca.(i) then
        malformed "'loca': offsets not in increasing order"
    done;
    if loca.(glyph_count) > glyf.len then
      malformed "'loca': glyph data past the 'glyf' table";
    (* A glyph whose bearing is past the end of [hmtx] stays where it is. *)
    let origin g =
      let bearing =
        if g < hmetrics then (4 * g) + 2
        else (4 * hmetrics) + (2 * (g - hmetrics))
      in
      if loca.(g + 1) = loca.(g) || bearing + 2 > hmtx.len then 0
      else i16 glyf (loca.(g) + 2) - i16 hmtx bearing
    in
    let glyphs = { glyf; loca; origins = Array.init glyph_count origin } in
    validate_glyphs glyphs glyph_count;
    Glyf glyphs
  in
  let cff ~cff2 (t : table) =
    match Cff.decode ~cff2 ~glyphs:glyph_count t.s ~off:t.off ~len:t.len with
    | c -> Cff c
    | exception Cff.Malformed m -> malformed "%s" m
    | exception Cff.Unsupported m -> unsupported "%s" m
  in
  let outlines =
    match (find "glyf", find "CFF2", find "CFF ") with
    | Some t, _, _ -> truetype t
    | None, Some t, _ -> cff ~cff2:true t
    | None, None, Some t -> cff ~cff2:false t
    | None, None, None -> unsupported "no 'glyf', 'CFF ' or 'CFF2' outlines"
  in
  let cmap = cmap (need "cmap") in
  let kerning =
    match (Option.bind (find "GPOS") gpos, find "kern") with
    | Some k, _ -> k
    | None, Some t -> kern t
    | None, None -> No_kerning
  in
  let os2 = find "OS/2" in
  let fs_selection = match os2 with Some t -> u16 t 62 | None -> 0 in
  (* The ascender, descender and line gap at [v], [v + 2] and [v + 4] of
     [vt]. *)
  let vt, v =
    match os2 with
    | Some t when fs_selection land 0x80 <> 0 -> (t, 68)
    | _ -> (hhea, 4)
  in
  let em t pos = float (i16 t pos) /. upem in
  let ascent = em vt v in
  let descent = -.em vt (v + 2) in
  let line_gap = em vt (v + 4) in
  let os2_height pos =
    match os2 with
    | Some t when u16 t 0 >= 2 && i16 t pos > 0 -> Some (em t pos)
    | _ -> None
  in
  let name_table = find "name" in
  let name id = Option.bind name_table (fun t -> name t id) in
  let family =
    match name 16 with Some n -> n | None -> Option.value (name 1) ~default:""
  in
  let f =
    {
      data = s;
      upem;
      glyph_count;
      advances;
      outlines;
      ink =
        (* Each CFF glyph is run whole once here, and written as a subset
           writes it, so that later runs and subsets cannot fail. *)
        (let outline =
           match outlines with
           | Cff c -> (
               let spent = ref 0 and len = String.length s in
               fun g ->
                 match cff_outline ~spent c upem g with
                 | path ->
                     check_work !spent len;
                     path
                 | exception Cff.Malformed m -> malformed "%s" m
                 | exception Cff.Unsupported m -> unsupported "%s" m)
           | Glyf _ -> glyph_outline outlines upem
         in
         inks outline glyph_count);
      cmap;
      kerning;
      ascent;
      descent;
      line_gap;
      cap_height = 0.;
      x_height = 0.;
      italic_angle =
        (match find "post" with
        | Some t -> float (i32 t 4) /. 65536. *. Float.pi /. 180.
        | None -> 0.);
      bounds =
        Box2.of_pts
          (P2.v (em head 36) (em head 38))
          (P2.v (em head 40) (em head 42));
      family;
      postscript_name = Option.value (name 6) ~default:"";
      weight =
        (match os2 with
        | Some t -> Int.max 1 (Int.min 1000 (u16 t 4))
        | None -> 400);
      slant =
        (match os2 with
        | Some _ when fs_selection land 0x1 <> 0 -> `Italic
        | Some _ when fs_selection land 0x200 <> 0 -> `Oblique
        | Some _ -> `Normal
        | None -> if u16 head 44 land 0x2 <> 0 then `Italic else `Normal);
    }
  in
  (* The top of the ink of the glyph [u] maps to, if it maps to one with ink. *)
  let ink_top u =
    match glyph f (Uchar.of_char u) with
    | 0 -> None
    | g -> Option.map Box2.maxy (ink f g)
  in
  let height pos u default =
    match os2_height pos with
    | Some h -> h
    | None -> ( match ink_top u with Some h -> h | None -> default)
  in
  { f with cap_height = height 88 'H' ascent; x_height = height 86 'x' 0.5 }

(* Identity *)

let outlines f = match f.outlines with Glyf _ -> `Truetype | Cff _ -> `Cff
let family f = f.family
let postscript_name f = f.postscript_name

(* Metrics *)

let ascent f = f.ascent
let descent f = f.descent
let line_gap f = f.line_gap
let cap_height f = f.cap_height
let x_height f = f.x_height
let italic_angle f = f.italic_angle
let bounds f = f.bounds

(* Subsetting

   A subset keeps glyph ids: glyphs it drops stay in its tables up to the last
   glyph it keeps, without data or advance. It rewrites the tables that list
   glyphs, copies [OS/2], [name] and the hinting tables, and leaves out the
   rest, layout tables included. *)

(* [closure f gs] flags glyph [0], the glyphs [gs] and their components. *)
let closure f gs =
  let keep = Array.make f.glyph_count false in
  let rec add g =
    if not keep.(g) then begin
      keep.(g) <- true;
      match f.outlines with
      | Glyf glyphs -> (
          match shape glyphs g with
          | Composite cs -> List.iter (fun (c, _) -> add c) cs
          | Empty | Simple _ -> ())
      | Cff _ -> ()
    end
  in
  add 0;
  List.iter
    (fun g ->
      check_glyph "subset" f g;
      add g)
    gs;
  keep

(* The characters [f] maps to glyphs other than [0] that [keep] flags, with
   their glyphs, in increasing order of characters. A character two format 4
   segments hold belongs to the first, as {!lookup} reads it. *)
let mappings f keep =
  let n = Array.length keep and acc = ref [] in
  let add c g = if g > 0 && g < n && keep.(g) then acc := (c, g) :: !acc in
  (match f.cmap with
  | Segments { starts; ends; _ } ->
      for i = Array.length ends - 1 downto 0 do
        let first = if i = 0 then starts.(i) else ends.(i - 1) + 1 in
        if starts.(i) <> 0xFFFF then
          for c = ends.(i) downto Int.max first starts.(i) do
            add c (lookup f.cmap c)
          done
      done
  | Groups { starts; ends; glyphs } ->
      (* Groups can span far more characters than glyphs: walk the glyphs. *)
      for i = Array.length ends - 1 downto 0 do
        let start = starts.(i) and g0 = glyphs.(i) in
        let last = g0 + (Int.min ends.(i) 0x10FFFF - start) in
        for g = Int.min last (n - 1) downto g0 do
          add (start + g - g0) g
        done
      done);
  !acc

(* [runs ms] splits mappings [ms] into maximal runs of consecutive characters
   mapped to consecutive glyphs: (first character, last character, first
   glyph). *)
let runs ms =
  let rec extend c g last = function
    | (c', g') :: ms when c' = last + 1 && g' - g = c' - c -> extend c g c' ms
    | ms -> (last, ms)
  in
  let rec loop acc = function
    | [] -> List.rev acc
    | (c, g) :: ms ->
        let last, ms = extend c g c ms in
        loop ((c, last, g) :: acc) ms
  in
  loop [] ms

let add_u16 b v = Buffer.add_uint16_be b (v land 0xFFFF)
let add_u32 b v = Buffer.add_int32_be b (Int32.of_int v)

(* [binary n] is the largest power of two [p <= n] and its logarithm, which
   binary search headers record. *)
let binary n =
  let p = ref 1 and k = ref 0 in
  while 2 * !p <= n do
    p := 2 * !p;
    incr k
  done;
  (!p, !k)

(* A format 4 subtable of [runs], one segment each, then the final U+FFFF
   segment. *)
let format_4 runs =
  let n = List.length runs + 1 in
  let p, k = binary n in
  let b = Buffer.create (16 + (8 * n)) in
  List.iter (add_u16 b) [ 4; 16 + (8 * n); 0; 2 * n; 2 * p; k; 2 * (n - p) ];
  List.iter (fun (_, last, _) -> add_u16 b last) runs;
  add_u16 b 0xFFFF;
  add_u16 b 0;
  List.iter (fun (first, _, _) -> add_u16 b first) runs;
  add_u16 b 0xFFFF;
  List.iter (fun (first, _, g) -> add_u16 b (g - first)) runs;
  add_u16 b 1;
  for _ = 1 to n do
    add_u16 b 0
  done;
  Buffer.contents b

let format_12 runs =
  let n = List.length runs in
  let b = Buffer.create (16 + (12 * n)) in
  List.iter (add_u16 b) [ 12; 0 ];
  List.iter (add_u32 b) [ 16 + (12 * n); 0; n ];
  List.iter
    (fun (first, last, g) -> List.iter (add_u32 b) [ first; last; g ])
    runs;
  Buffer.contents b

(* A Windows format 4 subtable of the characters below U+FFFF, which format 4
   cannot map, if it fits its 16-bit length, and a format 12 subtable of all
   characters if format 4 leaves some out. *)
let cmap_table ms =
  let bmp = List.filter (fun (c, _) -> c < 0xFFFF) ms in
  let runs_4 = runs bmp in
  let fits = 16 + (8 * (List.length runs_4 + 1)) <= 0xFFFF in
  let subtables =
    (if fits then [ (1, format_4 runs_4) ] else [])
    @
    if fits && List.compare_lengths bmp ms = 0 then []
    else [ (10, format_12 (runs ms)) ]
  in
  let b = Buffer.create 1024 in
  add_u16 b 0;
  add_u16 b (List.length subtables);
  ignore
    (List.fold_left
       (fun off (encoding, s) ->
         add_u16 b 3;
         add_u16 b encoding;
         add_u32 b off;
         off + String.length s)
       (4 + (8 * List.length subtables))
       subtables);
  List.iter (fun (_, s) -> Buffer.add_string b s) subtables;
  Buffer.contents b

(* The [glyf] and [loca] tables of the first [count] glyphs, those [keep] does
   not flag left empty, and whether [loca] is long. Glyphs start at even
   offsets, as short offsets count words. *)
let glyf_loca glyphs keep count =
  let { glyf; loca; _ } = glyphs in
  let b = Buffer.create 4096 and offsets = Array.make (count + 1) 0 in
  for g = 0 to count - 1 do
    if keep.(g) then begin
      Buffer.add_substring b glyf.s
        (glyf.off + loca.(g))
        (loca.(g + 1) - loca.(g));
      if Buffer.length b land 1 = 1 then Buffer.add_char b '\000'
    end;
    offsets.(g + 1) <- Buffer.length b
  done;
  let long = Buffer.length b > 0x1FFFE in
  let l = Buffer.create (4 * (count + 1)) in
  Array.iter (fun o -> if long then add_u32 l o else add_u16 l (o / 2)) offsets;
  (Buffer.contents b, Buffer.contents l, long)

(* The [hmtx] table of the first [count] glyphs, those [keep] does not flag
   without advance, and its number of long metrics: glyphs past them repeat the
   last advance. A TrueType glyph keeps its origin by its left side bearing, and
   the bearing of a CFF glyph is the least x of its ink. *)
let hmtx_table f keep count ~hmtx ~metrics =
  let advance g =
    if keep.(g) then u16 hmtx (4 * Int.min g (metrics - 1)) else 0
  in
  let lsb g =
    if not keep.(g) then 0
    else
      match f.outlines with
      | Glyf { glyf; loca; origins } ->
          if loca.(g + 1) > loca.(g) then i16 glyf (loca.(g) + 2) - origins.(g)
          else 0
      | Cff _ ->
          let minx = f.ink.(4 * g) in
          if Float.is_nan minx then 0
          else Float.to_int (Float.round (minx *. f.upem))
  in
  let advances = Array.init count advance in
  let long = ref count in
  while !long > 1 && advances.(!long - 2) = advances.(!long - 1) do
    decr long
  done;
  let b = Buffer.create ((4 * !long) + (2 * (count - !long))) in
  for g = 0 to count - 1 do
    if g < !long then add_u16 b advances.(g);
    add_u16 b (lsb g)
  done;
  (Buffer.contents b, !long)

let checksum s =
  let n = String.length s and sum = ref 0 in
  let byte i = if i < n then Char.code (String.unsafe_get s i) else 0 in
  for w = 0 to ((n + 3) / 4) - 1 do
    let i = 4 * w in
    let v =
      (byte i lsl 24)
      lor (byte (i + 1) lsl 16)
      lor (byte (i + 2) lsl 8)
      lor byte (i + 3)
    in
    sum := (!sum + v) land 0xFFFF_FFFF
  done;
  !sum

(* An OpenType file of [tables], tag and data, in increasing order of tags, each
   padded to four bytes, with the sfnt version [version]. [head]'s checksum
   adjustment, zero in [tables], makes the file's checksum [0xB1B0AFBA]. *)
let font_file version tables =
  let n = List.length tables in
  let p, k = binary n in
  let b = Buffer.create 65536 in
  add_u32 b version;
  List.iter (add_u16 b) [ n; 16 * p; k; (16 * n) - (16 * p) ];
  let head = ref 0 in
  ignore
    (List.fold_left
       (fun off (tag, data) ->
         if String.equal tag "head" then head := off;
         Buffer.add_string b tag;
         add_u32 b (checksum data);
         add_u32 b off;
         add_u32 b (String.length data);
         off + ((String.length data + 3) land lnot 3))
       (12 + (16 * n))
       tables);
  List.iter
    (fun (_, data) ->
      Buffer.add_string b data;
      Buffer.add_string b
        (String.make ((4 - (String.length data land 3)) land 3) '\000'))
    tables;
  let file = Buffer.to_bytes b in
  Bytes.set_int32_be file (!head + 8)
    (Int32.of_int
       ((0xB1B0AFBA - checksum (Bytes.unsafe_to_string file)) land 0xFFFF_FFFF));
  Bytes.unsafe_to_string file

let subset f gs =
  let keep = closure f gs in
  let count =
    let g = ref (f.glyph_count - 1) in
    while not keep.(!g) do
      decr g
    done;
    !g + 1
  in
  let tables = directory f.data in
  let find tag = Hashtbl.find_opt tables tag in
  let copy t = String.sub t.s t.off t.len in
  (* The tables [decode] required, with the fields it read. *)
  let need tag = Bytes.of_string (copy (Hashtbl.find tables tag)) in
  let head = need "head" and hhea = need "hhea" and maxp = need "maxp" in
  let hmtx, metrics =
    hmtx_table f keep count
      ~hmtx:(Hashtbl.find tables "hmtx")
      ~metrics:(Bytes.get_uint16_be hhea 34)
  in
  Bytes.set_int32_be head 8 0l;
  Bytes.set_uint16_be hhea 34 metrics;
  Bytes.set_uint16_be maxp 4 count;
  let post = Bytes.make 32 '\000' in
  Option.iter
    (fun t -> Bytes.blit_string t.s t.off post 0 (Int.min 32 t.len))
    (find "post");
  Bytes.set_int32_be post 0 0x00030000l;
  let version, outlines, hinting =
    match f.outlines with
    | Glyf glyphs ->
        let glyf, loca, long = glyf_loca glyphs keep count in
        Bytes.set_uint16_be head 50 (Bool.to_int long);
        ( 0x00010000,
          [ ("glyf", glyf); ("loca", loca) ],
          [ "cvt "; "fpgm"; "gasp"; "prep" ] )
    | Cff c ->
        (* Glyphs dropped are an [endchar] alone. *)
        let charstrings =
          Array.init count (fun g ->
              if keep.(g) then Cff.charstring c g else "\014")
        in
        let upem = Float.to_int f.upem in
        let cff = Cff.table ~name:f.postscript_name ~upem charstrings in
        (0x4F54544F, [ ("CFF ", cff) ], [])
  in
  (* CFF outlines take a [maxp] of version 0.5, which holds the count alone. *)
  let maxp =
    match f.outlines with
    | Glyf _ -> Bytes.to_string maxp
    | Cff _ ->
        let m = Bytes.create 6 in
        Bytes.set_int32_be m 0 0x00005000l;
        Bytes.set_uint16_be m 4 count;
        Bytes.to_string m
  in
  let copied =
    List.filter_map
      (fun tag -> Option.map (fun t -> (tag, copy t)) (find tag))
      ([ "OS/2"; "name" ] @ hinting)
  in
  let tables =
    outlines
    @ [
        ("cmap", cmap_table (mappings f keep));
        ("head", Bytes.to_string head);
        ("hhea", Bytes.to_string hhea);
        ("hmtx", hmtx);
        ("maxp", maxp);
        ("post", Bytes.to_string post);
      ]
  in
  font_file version
    (List.sort (fun (a, _) (b, _) -> String.compare a b) (copied @ tables))

(* Fonts

   A font is its bytes, the weight and slant that text layout ranks it by, and
   its face, decoded when a query first needs it. Two domains that need it at
   once may both decode it, to equal faces, and the first one set is kept. *)

type t = {
  data : string;
  weight : int;
  slant : slant;
  cell : face option Atomic.t;
}

let font data (face : face) =
  {
    data;
    weight = face.weight;
    slant = face.slant;
    cell = Atomic.make (Some face);
  }

let of_string s =
  match decode s with
  | face -> Ok (font s face)
  | exception Decode_error e -> Error e

let of_file path =
  match In_channel.with_open_bin path In_channel.input_all with
  | s -> of_string s
  | exception Sys_error msg -> Error (Io msg)

let face f =
  match Atomic.get f.cell with
  | Some face -> face
  | None ->
      ignore (Atomic.compare_and_set f.cell None (Some (decode f.data)) : bool);
      Option.get (Atomic.get f.cell)

let bundled data weight slant = { data; weight; slant; cell = Atomic.make None }
let fresh f = { f with cell = Atomic.make None }
let decoded f = Option.is_some (Atomic.get f.cell)
let regular = bundled Font_data.inter_regular 400 `Normal
let bold = bundled Font_data.inter_bold 700 `Normal
let italic = bundled Font_data.inter_italic 400 `Italic
let bold_italic = bundled Font_data.inter_bold_italic 700 `Italic
let math = bundled Font_data.noto_sans_math 400 `Normal
let bytes (f : t) = f.data
let equal (f : t) (f' : t) = f == f' || String.equal f.data f'.data

let compare (f : t) (f' : t) =
  if f == f' then 0 else String.compare f.data f'.data

let weight (f : t) = f.weight
let slant (f : t) = f.slant
let outlines f = outlines (face f)
let family f = family (face f)
let postscript_name f = postscript_name (face f)
let ascent f = ascent (face f)
let descent f = descent (face f)
let line_gap f = line_gap (face f)
let cap_height f = cap_height (face f)
let x_height f = x_height (face f)
let italic_angle f = italic_angle (face f)
let bounds f = bounds (face f)
let glyph_count f = glyph_count (face f)
let glyph f u = glyph (face f) u
let advance f g = advance (face f) g
let kerning f g g' = kerning (face f) g g'
let outline f g = outline (face f) g
let ink f g = ink (face f) g
let subset f gs = subset (face f) gs

let pp ppf f =
  Format.fprintf ppf "@[<1>(font %a@ %d@ %s)@]" Literal.pp (family f) f.weight
    (match f.slant with
    | `Normal -> "normal"
    | `Italic -> "italic"
    | `Oblique -> "oblique")
