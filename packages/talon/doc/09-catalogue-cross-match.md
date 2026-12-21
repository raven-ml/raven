# Catalogue cut and cross-match

A sky survey catalogue holds one row per detected source. To find the objects
a second survey also saw, this page cuts the first catalogue to well-measured
sources, matches each to the second catalogue within a small radius on the
sphere, keeps the nearest candidate and reports what stays unmatched. It uses
the terms of [Expressions and Frames](02-expressions-and-frames.md) and
[Joins](03-joins.md).

The match here is written as a join, to show range joins and expressions at
work. For catalogues held as arrays of positions, the contrib package ymir
gives the match as one call: `Ymir.Direction.pairs` gives every pair of
directions of two catalogues within an angle, with its separation, and
`Ymir.Direction.reciprocal` keeps the pairs that are each other's nearest.

The fixtures hold six sources of an optical catalogue, `gaia`, and six of an
infrared one, `wise`. Positions `ra` and `dec` are in degrees. `parallax` and
its error are in milliarcseconds, `g`, `bp` and `rp` are optical magnitudes,
and `w1` is an infrared magnitude. The right side's columns have their own
names, since a name on both sides of a join is a problem:

```ocaml {.run}
#require "talon"
#require "nx"
```

```ocaml {.run}
open Talon

let show q = Format.printf "%a@." Talon.pp (Error.get_ok (Query.run q))
let floats a = Column.v Type.float64 a
let strings a = Column.v Type.string a

let gaia =
  Talon.v
    [
      ("source_id", strings [| "s1"; "s2"; "s3"; "s4"; "s5"; "s6" |]);
      ("ra", floats [| 100.0; 100.1; 100.2; 100.3; 100.4; 359.99995 |]);
      ("dec", floats [| -20.0; -20.1; -20.2; -20.3; -20.4; 5.0 |]);
      ("parallax", floats [| 10.; 5.; 2.; 8.; 20.; 4. |]);
      ("parallax_error", floats [| 0.2; 0.1; 0.5; 0.1; 0.1; 0.1 |]);
      ("ruwe", floats [| 1.0; 1.1; 1.2; 2.0; 0.9; 1.0 |]);
      ("g", floats [| 12.0; 14.5; 15.0; 13.0; 11.0; 16.0 |]);
      ("bp", floats [| 12.4; 15.0; 15.6; 13.4; 11.3; 16.3 |]);
      ("rp", floats [| 11.5; 13.9; 14.5; 12.5; 10.6; 15.5 |]);
    ]

let wise =
  Talon.v
    [
      ("wise_id", strings [| "w1"; "w2"; "w3"; "w4"; "w5"; "w6" |]);
      ( "ra_b",
        floats [| 100.0001; 100.0002; 100.1; 100.40035; 0.00005; 200. |] );
      ("dec_b", floats [| -20.0; -20.0001; -20.1002; -20.4; 5.0; 30. |]);
      ("w1", floats [| 11.2; 11.9; 13.1; 9.8; 15.1; 8. |]);
    ]
```

```output
val show : Talon.Query.t -> unit = <fun>
val floats : float array -> Talon.Column.t = <fun>
val strings : string array -> Talon.Column.t = <fun>
val gaia : Talon.t =
  table 6 rows × 9 columns
   source_id  ra       dec        parallax  parallax_error  ruwe      g        bp       rp
   string     float64  float64    float64   float64         float64   float64  float64  float64
   s1         100.000  -20.00000  10.00000        0.200000  1.000000  12.0000  12.4000  11.5000
   s2         100.100  -20.10000   5.00000        0.100000  1.100000  14.5000  15.0000  13.9000
   s3         100.200  -20.20000   2.00000        0.500000  1.200000  15.0000  15.6000  14.5000
   s4         100.300  -20.30000   8.00000        0.100000  2.000000  13.0000  13.4000  12.5000
   s5         100.400  -20.40000  20.00000        0.100000  0.900000  11.0000  11.3000  10.6000
   s6         360.000    5.00000   4.00000        0.100000  1.000000  16.0000  16.3000  15.5000
val wise : Talon.t =
  table 6 rows × 4 columns
   wise_id  ra_b         dec_b      w1
   string   float64      float64    float64
   w1       1.00000e+02  -20.00000  11.20000
   w2       1.00000e+02  -20.00010  11.90000
   w3       1.00100e+02  -20.10020  13.10000
   w4       1.00400e+02  -20.40000   9.80000
   w5       5.00000e-05    5.00000  15.10000
   w6       2.00000e+02   30.00000   8.00000
```

## Cuts and derived columns

Cuts are filters on measured columns. A parallax much larger than its error
gives a reliable distance, and a small `ruwe` means the astrometric fit was
good. The absolute magnitude is `g + 5 log10(parallax) - 10` for a parallax in
milliarcseconds, and a colour is a difference of two magnitudes. `Expr.nx`
applies an elementwise nx function to a column, and `log10` follows from
`Nx.log`:

```ocaml {.run}
let plx = Col.float "parallax"
let g = Col.float "g"
let ln_10 = Float.log 10.
let log10 x = Expr.(nx { f = Nx.log } x /. float ln_10)

let selected =
  Query.(
    of_table gaia
    |> filter
         Expr.(
           plx /. Col.float "parallax_error" > float 10.
           && Col.float "ruwe" < float 1.4)
    |> derive
         Expr.[
           "abs_g" := g +. (float 5. *. log10 plx) -. float 10.;
           "bp_rp" := Col.float "bp" -. Col.float "rp";
         ])
```

```output
val plx : (float, Talon.Expr.row) Talon.Expr.t = <abstr>
val g : (float, Talon.Expr.row) Talon.Expr.t = <abstr>
val ln_10 : float = 2.3025850929940459
val log10 : (float, 'a) Talon.Expr.t -> (float, 'a) Talon.Expr.t = <fun>
val selected : Talon.Query.t =
  query → source_id string, ra float64, dec float64, parallax float64, parallax_error float64, ruwe float64, g float64, bp float64, rp float64, abs_g float64, bp_rp float64
  derive ["abs_g" := g +. 5. *. (log parallax /. 2.302585092994046) -. 10.;
          "bp_rp" := bp -. rp]
  └ filter (parallax /. parallax_error > 10. && ruwe < 1.4)
    └ table (9 columns, 6 rows)
```

## The sky join

Two sources match when their angular separation is within a radius. A join's
conditions compare columns, so a range join narrows the candidates and a
filter then tests the separation. `dec_lo` and `dec_hi` bound a band of one
radius on each side of a source, and the join reads only the pairs in the
band:

```ocaml {.run}
let radius_arcsec = 1.
let radius_deg = radius_arcsec /. 3600.

let bands =
  Query.derive
    Expr.[
      "dec_lo" := Col.float "dec" -. float radius_deg;
      "dec_hi" := Col.float "dec" +. float radius_deg;
    ]
    selected

let candidates =
  Query.(
    bands
    |> join ~on:Join.(le "dec_lo" "dec_b" && ge "dec_hi" "dec_b") (of_table wise))
```

```output
val radius_arcsec : float = 1.
val radius_deg : float = 0.000277777777777777778
val bands : Talon.Query.t =
  query → source_id string, ra float64, dec float64, parallax float64, parallax_error float64, ruwe float64, g float64, bp float64, rp float64, abs_g float64, bp_rp float64, dec_lo float64, dec_hi float64
  derive ["dec_lo" := dec -. 0.0002777777777777778;
          "dec_hi" := dec +. 0.0002777777777777778]
  └ derive ["abs_g" := g +. 5. *. (log parallax /. 2.302585092994046) -. 10.;
            "bp_rp" := bp -. rp]
    └ filter (parallax /. parallax_error > 10. && ruwe < 1.4)
      └ table (9 columns, 6 rows)
val candidates : Talon.Query.t =
  query → source_id string, ra float64, dec float64, parallax float64, parallax_error float64, ruwe float64, g float64, bp float64, rp float64, abs_g float64, bp_rp float64, dec_lo float64, dec_hi float64, wise_id string, ra_b float64, dec_b float64, w1 float64
  join ~on:(le "dec_lo" "dec_b" && ge "dec_hi" "dec_b")
  ├ derive ["dec_lo" := dec -. 0.0002777777777777778;
  │         "dec_hi" := dec +. 0.0002777777777777778]
  │ └ derive ["abs_g" := g +. 5. *. (log parallax /. 2.302585092994046) -. 10.;
  │           "bp_rp" := bp -. rp]
  │   └ filter (parallax /. parallax_error > 10. && ruwe < 1.4)
  │     └ table (9 columns, 6 rows)
  └ table (4 columns, 6 rows)
```

The separation uses the haversine formula in radians, which stays accurate at
small angles:

```ocaml {.run}
let rad_per_deg = Float.pi /. 180.
let rad_per_arcsec = rad_per_deg /. 3600.
let rad x = Expr.(x *. float rad_per_deg)
let sin_ x = Expr.nx { f = Nx.sin } x
let cos_ x = Expr.nx { f = Nx.cos } x

let separation ra1 dec1 ra2 dec2 =
  Expr.(
    let half_ra = sin_ (rad (ra2 -. ra1) /. float 2.) in
    let half_dec = sin_ (rad (dec2 -. dec1) /. float 2.) in
    let a =
      (half_dec *. half_dec)
      +. (cos_ (rad dec1) *. cos_ (rad dec2) *. half_ra *. half_ra)
    in
    nx { f = Nx.asin } (nx { f = Nx.sqrt } a) *. float 2.)

let sep_arcsec =
  Expr.(
    separation (Col.float "ra") (Col.float "dec") (Col.float "ra_b")
      (Col.float "dec_b")
    /. float rad_per_arcsec)
```

```output
val rad_per_deg : float = 0.0174532925199432955
val rad_per_arcsec : float = 4.84813681109536e-06
val rad : (float, 'a) Talon.Expr.t -> (float, 'a) Talon.Expr.t = <fun>
val sin_ : ('a, 'b) Talon.Expr.t -> ('a, 'b) Talon.Expr.t = <fun>
val cos_ : ('a, 'b) Talon.Expr.t -> ('a, 'b) Talon.Expr.t = <fun>
val separation :
  (float, 'a) Talon.Expr.t ->
  (float, 'a) Talon.Expr.t ->
  (float, 'a) Talon.Expr.t ->
  (float, 'a) Talon.Expr.t -> (float, 'a) Talon.Expr.t = <fun>
val sep_arcsec : (float, Talon.Expr.row) Talon.Expr.t = <abstr>
```

Right ascension wraps at 360 degrees, and the band is on declination, which
does not wrap. `half_ra` squared repeats every 360 degrees, so a source at
`359.99995` lies `0.0001` degrees of right ascension from a candidate at
`0.00005`. The filter keeps the pairs within the radius:

```ocaml {.run}
let in_radius =
  Query.(
    candidates
    |> derive Expr.[ "sep_arcsec" := sep_arcsec ]
    |> filter Expr.(Col.float "sep_arcsec" <= float radius_arcsec))
```

```output
val in_radius : Talon.Query.t =
  query → source_id string, ra float64, dec float64, parallax float64, parallax_error float64, ruwe float64, g float64, bp float64, rp float64, abs_g float64, bp_rp float64, dec_lo float64, dec_hi float64, wise_id string, ra_b float64, dec_b float64, w1 float64, sep_arcsec float64
  filter (sep_arcsec <= 1.)
  └ derive ["sep_arcsec" :=
              asin
                (sqrt
                   (sin ((dec_b -. dec) *. 0.017453292519943295 /. 2.) *.
                      sin ((dec_b -. dec) *. 0.017453292519943295 /. 2.) +.
                      cos (dec *. 0.017453292519943295) *.
                        cos (dec_b *. 0.017453292519943295) *.
                        sin ((ra_b -. ra) *. 0.017453292519943295 /. 2.) *.
                        sin ((ra_b -. ra) *. 0.017453292519943295 /. 2.))) *.
                2. /. 0.00000484813681109536]
    └ join ~on:(le "dec_lo" "dec_b" && ge "dec_hi" "dec_b")
      ├ derive ["dec_lo" := dec -. 0.0002777777777777778;
      │         "dec_hi" := dec +. 0.0002777777777777778]
      │ └ derive ["abs_g" :=
      │             g +. 5. *. (log parallax /. 2.302585092994046) -. 10.;
      │           "bp_rp" := bp -. rp]
      │   └ filter (parallax /. parallax_error > 10. && ruwe < 1.4)
      │     └ table (9 columns, 6 rows)
      └ table (4 columns, 6 rows)
```

## The nearest candidate

A source may have several candidates inside the radius, and `s1` has two.
`over ~by` computes each source's minimum separation, and the filter keeps the
rows that reach it. Candidates at exactly equal separation both stay:

```ocaml {.run}
let sep = Col.float "sep_arcsec"

let matches =
  Query.(
    in_radius
    |> filter Expr.(sep = over ~by:[ "source_id" ] (min sep))
    |> select
         Expr.[
           keep
             Sel.(
               names
                 [ "source_id"; "wise_id"; "sep_arcsec"; "abs_g"; "bp_rp"; "w1" ]);
         ])
```

```output
val sep : (float, Talon.Expr.row) Talon.Expr.t = <abstr>
val matches : Talon.Query.t =
  query → source_id string, wise_id string, sep_arcsec float64, abs_g float64, bp_rp float64, w1 float64
  select [keep (names
            ["source_id"; "wise_id"; "sep_arcsec"; "abs_g"; "bp_rp"; "w1"])]
  └ filter (sep_arcsec = over ~by:["source_id"] (min sep_arcsec))
    └ filter (sep_arcsec <= 1.)
      └ derive ["sep_arcsec" :=
                  asin
                    (sqrt
                       (sin ((dec_b -. dec) *. 0.017453292519943295 /. 2.) *.
                          sin ((dec_b -. dec) *. 0.017453292519943295 /. 2.) +.
                          cos (dec *. 0.017453292519943295) *.
                            cos (dec_b *. 0.017453292519943295) *.
                            sin ((ra_b -. ra) *. 0.017453292519943295 /. 2.) *.
                            sin ((ra_b -. ra) *. 0.017453292519943295 /. 2.))) *.
                    2. /. 0.00000484813681109536]
        └ join ~on:(le "dec_lo" "dec_b" && ge "dec_hi" "dec_b")
          ├ derive ["dec_lo" := dec -. 0.0002777777777777778;
          │ "dec_hi" := dec +. 0.0002777777777777778]
          │ └ derive ["abs_g" :=
          │             g +. 5. *. (log parallax /. 2.302585092994046) -. 10.;
          │           "bp_rp" := bp -. rp]
          │   └ filter (parallax /. parallax_error > 10. && ruwe < 1.4)
          │     └ table (9 columns, 6 rows)
          └ table (4 columns, 6 rows)
```

```ocaml {.run}
let () = show matches
```

```output
table 3 rows × 6 columns
 source_id  wise_id  sep_arcsec  abs_g    bp_rp     w1
 string     string   float64     float64  float64   float64
 s1         w1         0.338289  7.00000  0.900000  11.2000
 s2         w3         0.720000  7.99485  1.100000  13.1000
 s6         w5         0.358630  9.01030  0.800000  15.1000
```

## The unmatched

An `Anti` join keeps each selected source with no row in `matches`:

```ocaml {.run}
let unmatched =
  Query.(
    selected
    |> join ~kind:Anti ~on:(Join.keys [ "source_id" ]) matches
    |> select Expr.[ keep Sel.(names [ "source_id"; "ra"; "dec" ]) ])
```

```output
val unmatched : Talon.Query.t =
  query → source_id string, ra float64, dec float64
  select [keep (names ["source_id"; "ra"; "dec"])]
  └ join ~on:(keys ["source_id"]) ~kind:Anti
    ├ #1 derive ["abs_g" :=
    │              g +. 5. *. (log parallax /. 2.302585092994046) -. 10.;
    │            "bp_rp" := bp -. rp]
    │ └ filter (parallax /. parallax_error > 10. && ruwe < 1.4)
    │   └ table (9 columns, 6 rows)
    └ select [keep (names
                ["source_id"; "wise_id"; "sep_arcsec"; "abs_g"; "bp_rp"; "w1"])]
      └ filter (sep_arcsec = over ~by:["source_id"] (min sep_arcsec))
        └ filter (sep_arcsec <= 1.)
          └ derive ["sep_arcsec" :=
            asin
              (sqrt
                 (sin ((dec_b -. dec) *. 0.017453292519943295 /. 2.) *.
                    sin ((dec_b -. dec) *. 0.017453292519943295 /. 2.) +.
                    cos (dec *. 0.017453292519943295) *.
                      cos (dec_b *. 0.017453292519943295) *.
                      sin ((ra_b -. ra) *. 0.017453292519943295 /. 2.) *.
                      sin ((ra_b -. ra) *. 0.017453292519943295 /. 2.))) *. 2. /.
              0.00000484813681109536]
            └ join ~on:(le "dec_lo" "dec_b" && ge "dec_hi" "dec_b")
              ├ derive ["dec_lo" := dec -. 0.0002777777777777778;
              │         "dec_hi" := dec +. 0.0002777777777777778]
              │ └ #1
              └ table (4 columns, 6 rows)
```

```ocaml {.run}
let () = show unmatched
```

```output
table 1 row × 3 columns
 source_id  ra       dec
 string     float64  float64
 s5         100.400  -20.4000
```

`w4` has `s5`'s declination and lies 1.18 arcsec away, so the filter removes
the pair. The cuts remove `s3` and `s4`, so they appear in neither table.

## Contracts

In [`talon.mli`](../lib/talon.mli):

- `Expr.nx`, the Elementwise operations section of `Expr`
- join columns and name clashes, the preamble of `Join`; comparison atoms, its
  Conditions section; the band a range join reads, its Range joins section;
  `Anti`, its Kinds and counts section
- `over`, the Frames section of `Expr`

<!-- quill 9df9690ea2916233d7678fe11ecb4bb5 -->
