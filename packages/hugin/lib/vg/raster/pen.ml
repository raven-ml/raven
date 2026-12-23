(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Hugin_gg
open Hugin_vg_instances

(* Strokes as coverage. A subpath is stroked in its own coordinates, where the
   pen is round, as the polygon of its outline: along the left of the subpath
   with a join at each corner, around its end cap, back along its right, and
   around its start cap, or, for a closed subpath, one loop along each side in
   opposite directions. A join on the inner side of a corner goes through the
   corner's point, so that the outline winds the same way around everything it
   covers, and the nonzero rule covers it exactly once. Every subpath's outline
   winds that way, so that where the outlines of two subpaths overlap their
   windings add instead of cancelling. Its vertices are mapped to the device as
   they are made. *)

type t = {
  cover : Cover.t;
  m : Affine.t;  (** From the stroke's coordinates to the device. *)
  hw : float;  (** Half the line width. *)
  cap : Stroke.cap;
  join : Stroke.join;
  miter_limit : float;
  tol : float;
      (** The flattening tolerance, a tenth of a pixel, in the stroke's
          coordinates. *)
  step : float;  (** The largest angle of an arc's chord within [tol]. *)
  reach : float;  (** How far the pen paints from the path, in pixels. *)
  pt : float array;  (** A point [far_arc] finds, or a vector [unit] does. *)
  page : Box2.t;  (** The window, in pixels. *)
  cur : float array;  (** The outline's first and last device points. *)
}

(* How far, in pixels, what is drawn may lie from a curve or a miter's tip. *)
let flatness = 0.1

(* [chord_angle r] is the largest angle whose chord on a circle of radius [r]
   pixels stays within a tenth of a pixel of its arc, [2 acos (1 - 0.1 / r)],
   computed as [4 asin (sqrt (0.05 / r))], equal in real arithmetic: the first
   form loses [0.1 / r] against 1 and is 0 past a radius of about 1e15. *)
let chord_angle r = 4. *. Float.asin (Float.sqrt (0.5 *. flatness /. r))

let create cover (clip : Surface.clip) m k s =
  let hw = 0.5 *. Stroke.width s *. k in
  let scale = Affine.stretch m in
  let reach = (Stroke.reach s *. (k *. scale)) +. 1. in
  let r = 0.5 *. Stroke.width s *. (k *. scale) in
  {
    cover;
    m;
    hw;
    cap = Stroke.cap s;
    join = Stroke.join s;
    miter_limit = Stroke.miter_limit s;
    tol = flatness /. scale;
    step = (if r <= flatness then Float.pi /. 2. else chord_angle r);
    reach;
    pt = Array.make 2 0.;
    page =
      Box2.v (float clip.x0) (float clip.y0)
        (float (clip.x1 - clip.x0))
        (float (clip.y1 - clip.y0));
    cur = Array.make 4 0.;
  }

let[@inline] dev_x p x y = (p.m.xx *. x) +. (p.m.xy *. y) +. p.m.x0
let[@inline] dev_y p x y = (p.m.yx *. x) +. (p.m.yy *. y) +. p.m.y0

(* The outline *)

let[@inline] move_to p x y =
  let dx = dev_x p x y and dy = dev_y p x y in
  p.cur.(0) <- dx;
  p.cur.(1) <- dy;
  p.cur.(2) <- dx;
  p.cur.(3) <- dy

let[@inline] line_to p x y =
  let dx = dev_x p x y and dy = dev_y p x y in
  Cover.line p.cover (Array.unsafe_get p.cur 2) (Array.unsafe_get p.cur 3) dx dy;
  Array.unsafe_set p.cur 2 dx;
  Array.unsafe_set p.cur 3 dy

let close p = Cover.line p.cover p.cur.(2) p.cur.(3) p.cur.(0) p.cur.(1)

(* [far_arc p x y nx ny sweep n] continues the outline along the arc of [arc],
   cut into [n] chords of equal angle, of which a run whose circular segment,
   the region between the arc and the run's one chord, misses the page is drawn
   as that chord, since what it leaves out shows nothing: an arc far wider than
   the page takes chords only where it crosses the page, a number of them
   bisections deep. *)
let far_arc p x y nx ny sweep n =
  let da = sweep /. n and page = p.page in
  let at t =
    let c = Float.cos t and s = Float.sin t in
    p.pt.(0) <- x +. ((nx *. c) -. (ny *. s));
    p.pt.(1) <- y +. ((nx *. s) +. (ny *. c))
  in
  (* [misses a b] is [true] iff the circular segment from angle [a] to [b], at
     most a quarter turn, lies off the page: the triangle of its chord and the
     tangents at its ends holds it. *)
  let misses a b =
    at a;
    let ax = dev_x p p.pt.(0) p.pt.(1) and ay = dev_y p p.pt.(0) p.pt.(1) in
    at b;
    let bx = dev_x p p.pt.(0) p.pt.(1) and by = dev_y p p.pt.(0) p.pt.(1) in
    (* The tangents meet on the bisector, at the radius over the cosine of half
       the angle. *)
    let h = 0.5 *. (b -. a) in
    at (a +. h);
    let k = 1. /. Float.cos h in
    let tx = x +. (k *. (p.pt.(0) -. x)) and ty = y +. (k *. (p.pt.(1) -. y)) in
    let cx = dev_x p tx ty and cy = dev_y p tx ty in
    Float.max ax (Float.max bx cx) < Box2.minx page
    || Float.min ax (Float.min bx cx) > Box2.maxx page
    || Float.max ay (Float.max by cy) < Box2.miny page
    || Float.min ay (Float.min by cy) > Box2.maxy page
  in
  (* Indices past 2{^53} are whole floats further apart than 1: a span with no
     index between its ends is one chord. *)
  let rec go i0 i1 =
    let mid = Float.floor ((i0 +. i1) /. 2.) in
    if
      mid <= i0 || mid >= i1
      || Float.abs ((i1 -. i0) *. da) <= Float.pi /. 2.
         && misses (i0 *. da) (i1 *. da)
    then begin
      at (i1 *. da);
      line_to p p.pt.(0) p.pt.(1)
    end
    else begin
      go i0 mid;
      go mid i1
    end
  in
  go 0. n

(* How many chords an arc takes before [arc] leaves out those off the page. *)
let many_chords = 1024.

(* [arc p x y nx ny sweep] continues the outline along the arc about [(x, y)]
   from [(x + nx, y + ny)], turning by [sweep] radians, cut into chords of equal
   angle, at most [p.step]. *)
let[@inline] arc p x y nx ny sweep =
  let n = Float.ceil (Float.abs sweep /. p.step) in
  if n > many_chords then far_arc p x y nx ny sweep n
  else begin
    let n = Int.max 1 (int_of_float n) in
    let da = sweep /. float n in
    let c = Float.cos da and s = Float.sin da in
    let nx = ref nx and ny = ref ny in
    for _ = 1 to n do
      let rx = (!nx *. c) -. (!ny *. s) and ry = (!nx *. s) +. (!ny *. c) in
      nx := rx;
      ny := ry;
      line_to p (x +. rx) (y +. ry)
    done
  end

(* [join p ~outer x y ax ay bx by] continues the outline, on the left of a line
   arriving at [(x, y)] along the unit vector [(ax, ay)], to the left of one
   leaving along [(bx, by)]; [outer] is whether the left is the corner's outer
   side, which draws its join. The inner side goes through the corner's point. A
   corner whose two sides' ends lie within [p.tol] of each other, and a miter's
   tip within [p.tol] of the step between them, steps straight between them on
   both sides instead. The tip lies beyond the step by half its length times the
   tangent of half the turn, [|cross| / (1 + dot)]. The test takes no fixed
   angle: a test at a right angle would draw a rectangle's corners one way or
   the other by the rounding of its sides' directions. *)
let[@inline] join p ~outer x y ax ay bx by =
  let hw = p.hw in
  let nax = -.ay *. hw and nay = ax *. hw in
  let nbx = -.by *. hw and nby = bx *. hw in
  let cross = (ax *. by) -. (ay *. bx) and dot = (ax *. bx) +. (ay *. by) in
  let gx = nbx -. nax and gy = nby -. nay in
  let g2 = (gx *. gx) +. (gy *. gy) and t2 = p.tol *. p.tol in
  let tip =
    match p.join with
    | `Miter -> g2 *. cross *. cross < 4. *. t2 *. (1. +. dot) *. (1. +. dot)
    | `Round | `Bevel -> true
  in
  if g2 < t2 && tip then line_to p (x +. nbx) (y +. nby)
  else if not outer then begin
    line_to p x y;
    line_to p (x +. nbx) (y +. nby)
  end
  else
    match p.join with
    | `Round -> arc p x y nax nay (-.Float.atan2 (Float.abs cross) dot)
    | `Miter
      when dot > -1. && 1. /. Float.sqrt ((1. +. dot) /. 2.) <= p.miter_limit ->
        let k = 1. /. (1. +. dot) in
        line_to p (x +. ((nax +. nbx) *. k)) (y +. ((nay +. nby) *. k));
        line_to p (x +. nbx) (y +. nby)
    | `Miter | `Bevel -> line_to p (x +. nbx) (y +. nby)

(* [unit p x0 y0 x1 y1] sets [p.pt] to the unit vector of the step between two
   distinct points, from [(x0, y0)] to [(x1, y1)]. The step is halved where it
   overflows, so that it keeps its direction; halving one of the least subnormal
   would make it 0. It is then scaled by its larger component: [Float.hypot] of
   subnormals keeps few of their bits, and dividing by it would not give length
   1. *)
let[@inline] unit p x0 y0 x1 y1 =
  let dx = x1 -. x0 and dy = y1 -. y0 in
  let finite = Float.is_finite dx && Float.is_finite dy in
  let dx = if finite then dx else (0.5 *. x1) -. (0.5 *. x0) in
  let dy = if finite then dy else (0.5 *. y1) -. (0.5 *. y0) in
  let s = Float.max (Float.abs dx) (Float.abs dy) in
  let dx = dx /. s and dy = dy /. s in
  let l = Float.hypot dx dy in
  p.pt.(0) <- dx /. l;
  p.pt.(1) <- dy /. l

(* [cap p x y dx dy] continues the outline from the left of a line ending at
   [(x, y)] along the unit vector [(dx, dy)] around its end to its right. *)
let cap p x y dx dy =
  let nx = -.dy *. p.hw and ny = dx *. p.hw in
  match p.cap with
  | `Butt -> line_to p (x -. nx) (y -. ny)
  | `Round -> arc p x y nx ny (-.Float.pi)
  | `Square ->
      let ex = dx *. p.hw and ey = dy *. p.hw in
      line_to p (x +. nx +. ex) (y +. ny +. ey);
      line_to p (x -. nx +. ex) (y -. ny +. ey);
      line_to p (x -. nx) (y -. ny)

(* A subpath's points, and the unit vector of the segment from each. *)
type segments = {
  xs : float array;
  ys : float array;
  ux : float array;
  uy : float array;
}

(* [forth p g k i] and [back p g k i] continue the outline to the end of segment
   [k] at point [i], along the left of the subpath and of the way back. *)
let[@inline] forth p g k i =
  line_to p (g.xs.(i) -. (g.uy.(k) *. p.hw)) (g.ys.(i) +. (g.ux.(k) *. p.hw))

let[@inline] back p g k i =
  line_to p (g.xs.(i) +. (g.uy.(k) *. p.hw)) (g.ys.(i) -. (g.ux.(k) *. p.hw))

(* [left g i j] is whether the corner from segment [i] to [j] has its outer side
   on the left: whether it turns right, or straight back. Both ways along the
   subpath ask it of the corner in this order, so that exactly one draws its
   join, whatever the rounding of the turn. *)
let[@inline] left g i j = (g.ux.(i) *. g.uy.(j)) -. (g.uy.(i) *. g.ux.(j)) <= 0.

(* [turn_forth p g j i] and [turn_back p g j i] continue the outline around the
   corner at point [i], where segment [j] ends and segment [i] starts. *)
let[@inline] turn_forth p g j i =
  forth p g j i;
  let ax = g.ux.(j) and ay = g.uy.(j) and bx = g.ux.(i) and by = g.uy.(i) in
  join p ~outer:(left g j i) g.xs.(i) g.ys.(i) ax ay bx by

let[@inline] turn_back p g j i =
  back p g i i;
  let ax = -.g.ux.(i) and ay = -.g.uy.(i) in
  let bx = -.g.ux.(j) and by = -.g.uy.(j) in
  join p ~outer:(not (left g j i)) g.xs.(i) g.ys.(i) ax ay bx by

(* [polyline p xs ys n ~closed ~starts ~stops ~dx ~dy] strokes the subpath of
   the [n] points of [xs] and [ys], no two consecutive ones equal. An open one
   has a cap at its first point if [starts] and at its last if [stops]. A single
   point has the direction [(dx, dy)], or none if both are [0.]. *)
let polyline p xs ys n ~closed ~starts ~stops ~dx ~dy =
  if n = 1 then begin
    let x = xs.(0) and y = ys.(0) in
    match p.cap with
    | `Butt -> ()
    | `Round ->
        (* Turning as a cap turns, the disc winds as every other outline. *)
        move_to p (x +. p.hw) y;
        arc p x y p.hw 0. (-2. *. Float.pi);
        close p
    | `Square ->
        if dx <> 0. || dy <> 0. then begin
          move_to p (x -. (dy *. p.hw)) (y +. (dx *. p.hw));
          cap p x y dx dy;
          cap p x y (-.dx) (-.dy);
          close p
        end
  end
  else begin
    let segs = if closed then n else n - 1 in
    let ux = Array.make segs 0. and uy = Array.make segs 0. in
    for i = 0 to segs - 1 do
      let j = if i = n - 1 then 0 else i + 1 in
      unit p xs.(i) ys.(i) xs.(j) ys.(j);
      ux.(i) <- p.pt.(0);
      uy.(i) <- p.pt.(1)
    done;
    let l = segs - 1 and g = { xs; ys; ux; uy } and hw = p.hw in
    move_to p (xs.(0) -. (uy.(0) *. hw)) (ys.(0) +. (ux.(0) *. hw));
    for i = 1 to l do
      turn_forth p g (i - 1) i
    done;
    if closed then begin
      turn_forth p g l 0;
      close p;
      move_to p (xs.(0) +. (uy.(l) *. hw)) (ys.(0) -. (ux.(l) *. hw))
    end
    else begin
      forth p g l (n - 1);
      if stops then cap p xs.(n - 1) ys.(n - 1) ux.(l) uy.(l)
      else back p g l (n - 1)
    end;
    for i = l downto 1 do
      turn_back p g (i - 1) i
    done;
    if closed then turn_back p g l 0
    else begin
      back p g 0 0;
      if starts then cap p xs.(0) ys.(0) (-.ux.(0)) (-.uy.(0))
    end;
    close p
  end

(* Points *)

(* A growable buffer of points. *)
type points = {
  mutable xs : float array;
  mutable ys : float array;
  mutable n : int;
}

let points () = { xs = Array.make 64 0.; ys = Array.make 64 0.; n = 0 }

let grow b =
  b.xs <- Array.append b.xs (Array.make (Array.length b.xs) 0.);
  b.ys <- Array.append b.ys (Array.make (Array.length b.ys) 0.)

let[@inline] push b x y =
  if b.n = Array.length b.xs then grow b;
  Array.unsafe_set b.xs b.n x;
  Array.unsafe_set b.ys b.n y;
  b.n <- b.n + 1

(* How far apart, in pixels along an axis, the points a subpath keeps are. *)
let spacing = 0.05

(* [far m x0 y0 x1 y1] is [true] iff [m] maps the vector from [(x0, y0)] to
   [(x1, y1)] more than a twentieth of a pixel along an axis. A vector that
   overflows is far, as is one that [m] maps beyond the floats. *)
let[@inline] far (m : Affine.t) x0 y0 x1 y1 =
  let dx = x1 -. x0 and dy = y1 -. y0 in
  (not (Float.abs dx < Float.infinity && Float.abs dy < Float.infinity))
  || (not (Float.abs ((m.xx *. dx) +. (m.xy *. dy)) <= spacing))
  || not (Float.abs ((m.yx *. dx) +. (m.yy *. dy)) <= spacing)

(* [apart m ~exact x0 y0 x1 y1] is [true] iff the two points differ, if [exact],
   or are [far]. *)
let[@inline] apart m ~exact x0 y0 x1 y1 =
  if exact then x0 <> x1 || y0 <> y1 else far m x0 y0 x1 y1

(* [strip p src kept ~closed ~dash ~exact] sets [kept] to the points of [src]
   but those within [spacing] of the point kept before them and, for a closed
   subpath, of its first point, or, if [exact], equal to them. The first point
   of a [dash] gives way to a point of its subpath within that distance. It is
   the direction of the first segment of [src] of positive length, or [(0., 0.)]
   if there is none. *)
let strip p src kept ~closed ~dash ~exact =
  let m = p.m in
  kept.n <- 0;
  let ux = ref 0. and uy = ref 0. in
  for i = 0 to src.n - 1 do
    let x = Array.unsafe_get src.xs i and y = Array.unsafe_get src.ys i in
    if kept.n = 0 then push kept x y
    else begin
      let px = kept.xs.(kept.n - 1) and py = kept.ys.(kept.n - 1) in
      if !ux = 0. && !uy = 0. && (x <> px || y <> py) then begin
        unit p px py x y;
        ux := p.pt.(0);
        uy := p.pt.(1)
      end;
      if apart m ~exact px py x y then push kept x y
      else if dash && kept.n = 1 && i < src.n - 1 then begin
        kept.xs.(0) <- x;
        kept.ys.(0) <- y
      end
    end
  done;
  if closed && kept.n > 1 then begin
    let l = kept.n - 1 in
    if not (apart m ~exact kept.xs.(0) kept.ys.(0) kept.xs.(l) kept.ys.(l)) then
      kept.n <- l
  end;
  (!ux, !uy)

(* Dashes *)

type dashes = {
  pattern : float array;  (** Of even length. *)
  period : float;
  offset : float;
  mutable index : int;  (** The pattern's current length: a dash if even. *)
  mutable rest : float;  (** What remains of it. *)
  spine : points;
      (** The points of the subpath that stripping it keeps: dashes are cut from
          the polyline of these alone. *)
  piece : points;  (** The dash being cut. *)
}

(* The least period of a pattern, in pixels, that is not drawn solid: pixels
   show nothing of a finer one's dashes, and walking them would take a step for
   each. *)
let least_period = 0.001

(* [dashes p k s] is the dashes of [s], their lengths multiplied by [k], stroked
   by [p], or [None] for a solid stroke. *)
let dashes p k s =
  match Stroke.dash s with
  | [] -> None
  | d ->
      let d = Array.of_list (List.map (fun l -> l *. k) d) in
      let pattern = if Array.length d mod 2 = 1 then Array.append d d else d in
      let period = Array.fold_left ( +. ) 0. pattern in
      if period *. Affine.stretch p.m < least_period then None
      else
        Some
          {
            pattern;
            period;
            offset = Stroke.dash_offset s *. k;
            index = 0;
            rest = 0.;
            spine = points ();
            piece = points ();
          }

let next d =
  d.index <- (if d.index + 1 = Array.length d.pattern then 0 else d.index + 1);
  d.rest <- d.pattern.(d.index)

(* [advance d len] moves [d] [len] along the pattern. Arriving where a length of
   the pattern ends, it moves to the next, so that a dash of zero length there
   is still to be drawn. A length beyond the floats leaves [d] where it is: no
   phase is known that far. *)
let advance d len =
  if len > 0. && len < Float.infinity then
    if len < d.rest then d.rest <- d.rest -. len
    else begin
      let len = ref (Float.rem (len -. d.rest) d.period) in
      next d;
      while !len > 0. && !len >= d.rest do
        len := !len -. d.rest;
        next d
      done;
      d.rest <- d.rest -. !len
    end

let restart d =
  d.index <- 0;
  d.rest <- d.pattern.(0);
  advance d d.offset

let is_dash d = d.index land 1 = 0

(* Subpaths *)

type subpaths = {
  pen : t;
  dashes : dashes option;
  raw : points;  (** The subpath being flattened. *)
  kept : points;  (** The points of the subpath or dash being stroked. *)
}

(* [stroke_points s pts ~closed ~dash ~starts ~stops ~dx ~dy] strokes the
   subpath of the points [pts], a [dash] along [(dx, dy)] or not, as [polyline].
   A closed subpath that would keep fewer than three points strokes them all but
   exact repeats, since its outline has no caps to stand for it. *)
let stroke_points s pts ~closed ~dash ~starts ~stops ~dx ~dy =
  let p = s.pen in
  let strip = strip p pts s.kept ~closed ~dash in
  let ddx, ddy = strip ~exact:false in
  if closed && s.kept.n < 3 then ignore (strip ~exact:true);
  (* A dash lies along the line its walk gives. Its points, from origins along
     that line or mapped back from the page, only round it: two of them within a
     twentieth of a pixel give its caps the direction of their rounding. *)
  let dx, dy =
    if dash || (ddx = 0. && ddy = 0.) then (dx, dy) else (ddx, ddy)
  in
  polyline p s.kept.xs s.kept.ys s.kept.n
    ~closed:(closed && s.kept.n > 1)
    ~starts ~stops ~dx ~dy

(* [dash_piece s d] is the functions that draw the dashes of the pieces of a
   subpath [Path.near] gives them. An end of a dash is an end of the pattern or
   of the subpath, which has a cap, or one of the piece, off the page, which has
   none. *)
let dash_piece s d =
  let p = s.pen in
  let x = ref 0. and y = ref 0. and ux = ref 0. and uy = ref 0. in
  let starts = ref true and far = ref 0. in
  let flush stops =
    if d.piece.n > 0 then
      stroke_points s d.piece ~closed:false ~dash:true ~starts:!starts ~stops
        ~dx:!ux ~dy:!uy;
    d.piece.n <- 0;
    starts := true
  in
  let start l x0 y0 =
    restart d;
    advance d l;
    far := d.offset +. l;
    x := x0;
    y := y0;
    if is_dash d then begin
      starts := l = 0.;
      push d.piece x0 y0
    end
  in
  let line x1 y1 =
    let x0 = !x and y0 = !y in
    let hx = (0.5 *. x1) -. (0.5 *. x0) and hy = (0.5 *. y1) -. (0.5 *. y0) in
    let half = Float.hypot hx hy in
    if half > 0. then begin
      let len = 2. *. half in
      ux := hx /. half;
      uy := hy /. half;
      let px_len =
        Float.hypot
          ((p.m.xx *. !ux) +. (p.m.xy *. !uy))
          ((p.m.yx *. !ux) +. (p.m.yy *. !uy))
      in
      if d.period *. px_len < least_period then begin
        if d.piece.n = 0 then push d.piece x0 y0;
        advance d len;
        push d.piece x1 y1
      end
      else begin
        if not (is_dash d) then flush true;
        let pos = ref 0. in
        let at l = push d.piece (x0 +. (!ux *. l)) (y0 +. (!uy *. l)) in
        while !pos +. d.rest <= len do
          if is_dash d then begin
            if d.piece.n = 0 then at !pos;
            at (!pos +. d.rest);
            flush true
          end;
          pos := !pos +. d.rest;
          next d
        done;
        if is_dash d then begin
          if d.piece.n = 0 then at !pos;
          push d.piece x1 y1
        end;
        d.rest <- d.rest -. (len -. !pos)
      end;
      far := !far +. len;
      x := x1;
      y := y1
    end
  in
  (* A dash that would start past the end of its subpath by no more than the
     rounding of its phase starts at it: that rounding differs between pages. *)
  let stop ends =
    if ends && (not (is_dash d)) && d.rest <= 16. *. epsilon_float *. !far then begin
      flush true;
      push d.piece !x !y
    end;
    flush ends
  in
  (start, line, stop)

(* [subpath s ~closed] strokes the flattened subpath in [s.raw]. *)
let subpath s ~closed =
  let raw = s.raw and p = s.pen in
  if raw.n > 0 then begin
    let moves = ref false in
    for i = 1 to raw.n - 1 do
      if raw.xs.(i) <> raw.xs.(0) || raw.ys.(i) <> raw.ys.(0) then moves := true
    done;
    match s.dashes with
    | Some d when !moves ->
        let spine = d.spine in
        let dx, dy = strip p raw spine ~closed ~dash:false ~exact:false in
        if spine.n = 1 then begin
          restart d;
          if is_dash d then begin
            push d.piece spine.xs.(0) spine.ys.(0);
            stroke_points s d.piece ~closed:false ~dash:true ~starts:true
              ~stops:true ~dx ~dy;
            d.piece.n <- 0
          end
        end
        else begin
          if closed then push spine spine.xs.(0) spine.ys.(0);
          let start, line, stop = dash_piece s d in
          (* Of the dashes that end beside the page, the cap of the nearest
             covers those of the others, and it ends within a period. *)
          let along =
            match p.cap with
            | `Butt -> p.tol
            | `Round | `Square -> p.tol +. Float.min p.hw d.period
          in
          Path.near ~tolerance:p.tol ~m:p.m p.page ~reach:p.reach ~along ~start
            ~line ~stop
            (Path.polyline
               (Array.sub spine.xs 0 spine.n)
               (Array.sub spine.ys 0 spine.n))
        end
    | _ ->
        stroke_points s raw ~closed:(closed && !moves) ~dash:false ~starts:true
          ~stops:true ~dx:0. ~dy:0.
  end;
  raw.n <- 0

(* [in_range p k s] is [true] iff [p], the pen of [s] with its lengths
   multiplied by [k], stays within the range of floats, in the stroke's
   coordinates and, with its reach, on the device, twice over from the edge of
   [Instances.far], where its path is cut. Transforms within a stamp that
   magnify as much as its scale shrinks take it beyond, where it draws
   nothing. *)
let in_range p k s =
  let fits l = Float.is_finite (l *. k) in
  Float.is_finite p.tol && p.tol > 0. && Float.is_finite p.hw
  && Float.is_finite (Box2.maxx Instances.far +. (2. *. p.reach))
  && fits (Stroke.dash_offset s)
  && List.for_all fits (Stroke.dash s)

(* The widest reach, in pixels, at which a solid stroke's curves are flattened
   only near the page: 65536² tenths of a pixel, where the chords near the page
   pass the 65536 of a cubic that [Path.flatten] cuts whole. *)
let widest_windowed = flatness *. 65536. *. 65536.

(* [stroke cover clip m ~pen s path] deposits in [cover] the outline of [path]
   stroked with [s], its lengths multiplied by [pen], in the coordinates that
   [m] maps to the device. The points of [path] are used as they are: as an
   instance of a stamp is the picture with its pens divided by its scale, only
   its pen's lengths change, so a stamp strokes what the instance strokes. *)
let stroke cover clip m ~pen:k s path =
  let pen = create cover clip m k s in
  if in_range pen k s then begin
    (* A cut point lies a reach beyond [far], so its cap stays outside it. *)
    let path = Path.cut ~m (Box2.grow pen.reach Instances.far) path in
    (* A dashed stroke is measured in units near a pixel, a power of two away,
       so that no length along the page leaves the floats. The greatest power of
       two is 2^1023. *)
    let pen, k, path =
      if Stroke.dash s = [] then (pen, k, path)
      else
        let _, e = Float.frexp (Affine.stretch m) in
        let u = Float.ldexp 1. (Int.min 1023 e) in
        let k = k *. u and m = Affine.(m * scale (1. /. u) (1. /. u)) in
        (create cover clip m k s, k, Path.transform (Affine.scale u u) path)
    in
    let dashes = dashes pen k s in
    let s = { pen; dashes; raw = points (); kept = points () } in
    (* A solid stroke's curves are flattened to a tenth of a pixel where the map
       takes them onto the page grown by the pen's reach, tested forward through
       the map. Near the page that takes chords in proportion to the square root
       of the reach over the tenth of a pixel, so beyond a reach of 65536²
       tenths of a pixel, where that passes the 65536 chords of a whole cubic
       cut whole, the curves are cut whole, and so are a dashed stroke's, whose
       dashes are measured along the chords. *)
    let within =
      match dashes with
      | None when pen.reach <= widest_windowed ->
          Some (m, Box2.grow pen.reach pen.page)
      | None | Some _ -> None
    in
    Path.flatten ~tolerance:pen.tol ?within Affine.id
      ~move:(fun () x y ->
        subpath s ~closed:false;
        push s.raw x y)
      ~line:(fun () x y -> push s.raw x y)
      ~close:(fun () -> subpath s ~closed:true)
      () path;
    subpath s ~closed:false
  end
