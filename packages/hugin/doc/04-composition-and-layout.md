# Composition and layout

Figures combine into figures. This page covers drawing figures over one
another, arranging them in grids and facets, deciding which parts share a
scale, and the titles, sizes and themes of the result.

```ocaml {.run}
#require "hugin"
#require "nx"
```

```ocaml {.run}
open Hugin

module Data = struct
  let t = Nx.linspace Nx.float64 0. 10. 200
  let signal k = Nx.mul (Nx.exp (Nx.mul_s t (-0.1 *. k))) (Nx.sin t)
end

open Data
```

```output
module Data :
  sig
    val t : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t
    val signal : float -> (float, Nx.Dtype.float64_elt, Nx.host) Nx.t
  end
```

## Layers

`layer` draws its figures over one another, the first at the bottom. The
children of a layer share every scale, so they share their axes and
legends:

```ocaml {.run}
let layers =
  layer
    [
      area ~x:(num t) ~y:(num (signal 1.)) ~opacity:(const 0.2) ();
      line ~x:(num t) ~y:(num (signal 1.)) ();
      rule ~y:(floats [| 0. |]) ();
    ]
```

```output
val layers : Hugin.t =
```

![Figure of area, line and rule marks](04-composition-and-layout.figures/2fa029cf730e1cdc86c4519a4d1478f5.svg)

## Grids

`grid` arranges figures in rows of cells, from the top and from the left.
The data areas of a column share their left and right edges, and those of a
row their top and bottom edges, whatever the width of each cell's tick
labels:

```ocaml {.run}
let decay = line ~x:(num t) ~y:(num (signal 0.5)) ()
let fast = line ~x:(num t) ~y:(num (Nx.mul_s (signal 2.) 1000.)) ()
let hist = rect ~x:(strings [| "a"; "b" |]) ~y:(floats [| 3.; 5. |]) ()

let grid_figure =
  grid [ [ decay; fast ]; [ hist; layer [] ] ]
```

```output
val decay : Hugin.t =
```

![Figure of line marks](04-composition-and-layout.figures/e6251cc21492e4860930b48e0f11073b.svg)

```output
val fast : Hugin.t =
```

![Figure of line marks](04-composition-and-layout.figures/f9e3e97efeaecc5bc412f86510472d0a.svg)

```output
val hist : Hugin.t =
```

![Figure of rect marks](04-composition-and-layout.figures/6302e8e6393913827d992b24f30490df.svg)

```output
val grid_figure : Hugin.t =
```

![Figure of line and rect marks](04-composition-and-layout.figures/2a7625cc476087716415a3f43d260ef2.svg)

`layer []` is an empty cell. `~widths` and `~heights` weigh the columns and
rows, and `span ~cols:2 f` makes `f` a cell two columns wide:

```ocaml {.run}
let spans =
  grid ~heights:[ 2.; 1. ] [ [ span ~cols:2 decay ]; [ fast; hist ] ]
```

```output
val spans : Hugin.t =
```

![Figure of line and rect marks](04-composition-and-layout.figures/278db871c0b16576ae31be3b8d6d1261.svg)

## Which scales are shared

The cells of a grid keep their own x and y scales, and every other scale is
shared by the whole figure, so a figure has one colour legend however it is
arranged. `share` changes that for one name at one node:

```ocaml {.run}
let shared_x =
  grid [ [ decay ]; [ line ~x:(num t) ~y:(num (signal 1.)) () ] ]
  |> share [ ("x", `Shared) ]
```

```output
val shared_x : Hugin.t =
```

![Figure of line marks](04-composition-and-layout.figures/e68c8413631416bfb93d1a533e68373a.svg)

With one x scale, the two cells line up on one domain and the axis is
labelled once, below the bottom cell. `` share [ ("color", `Independent) ] ``
gives each cell of a grid its own colour scale and legend.

## Facets

The facet channels `~fx` and `~fy` split one mark into panels: each row is
drawn in the column of its `fx` category and the row of its `fy` category.
Facet panels share every scale:

```ocaml {.run}
let facets =
  let damping = Nx.create Nx.float64 [| 4; 1 |] [| 0.1; 0.2; 0.4; 0.8 |] in
  let signals = Nx.mul (Nx.exp (Nx.neg (Nx.mul damping t))) (Nx.sin t) in
  line ~x:(num t) ~y:(num signals)
    ~fx:(dim ~title:"damping" ~labels:[| "0.1"; "0.2"; "0.4"; "0.8" |] 0)
    ()
```

```output
val facets : Hugin.t =
```

![Figure of line marks](04-composition-and-layout.figures/636d951cc226ff53b61fe4609b041407.svg)

A band scale with `~wrap` wraps the panels into rows of that many:
`~fx:(dim ~scale:(Scale.band ~wrap:2 ()) 0)` puts the four panels in two rows.
A mark without facet channels, layered with a faceted one, is drawn in every
panel, so a reference line appears in each.

## Insets

`inset ~at` draws a figure over a part of a panel, given as a box of the
panel from `(0, 0)` at its lower left to `(1, 1)` at its upper right. The
figure keeps its own scales, axes, legends and title, so it can show a range
the panel is too coarse for:

```ocaml {.run}
let zoomed =
  let curve t y = line ~x:(num t) ~y:(num y) () in
  let late a = Nx.slice [ Nx.R (150, 200) ] a in
  layer
    [
      curve t (signal 5.);
      inset
        ~at:(Box2.v 0.4 0.35 0.58 0.62)
        (curve (late t) (late (signal 5.)) |> title "The tail");
    ]
```

```output
val zoomed : Hugin.t =
```

![Figure of line marks](04-composition-and-layout.figures/56ec33615cee708f9de9047ba7bd7287.svg)

It covers what lies under it, so place it where the panel is empty.

Over facets, an inset is drawn in every panel, as a mark without facet
channels is. Its own `~fx` and `~fy` put it in the panels of their categories:

```ocaml {.run}
let storm =
  let day = Nx.arange_f Nx.float64 0. 120. 1. in
  let column a = Nx.create Nx.float64 [| 2; 1 |] a in
  let seasons = Nx.sin (Nx.add (Nx.div_s day 14.) (column [| 0.; 1. |])) in
  let surge = Nx.exp (Nx.neg (Nx.div_s (Nx.square (Nx.sub_s day 75.)) 4.)) in
  let flow = Nx.add (Nx.add_s seasons 2.) (Nx.mul (column [| 0.; 5. |]) surge) in
  let stations = Nx.create Nx.int32 [| 2; 1 |] [| 0l; 1l |] in
  let days = Nx.R (70, 81) in
  layer
    [
      line ~x:(num ~title:"day" day) ~y:(num ~title:"flow (m³/s)" flow)
        ~fx:(cat ~labels:[| "north"; "south" |] stations) ();
      inset ~fx:(const "south")
        ~at:(Box2.v 0.02 0.4 0.55 0.6)
        (line ~x:(num (Nx.slice [ days ] day)) ~y:(num (Nx.slice [ Nx.I 1; days ] flow)) ());
    ]
```

```output
val storm : Hugin.t =
```

![Figure of line marks](04-composition-and-layout.figures/b09b395712aa96d159a3bd7cd8f5e87e.svg)

`~fx:(strings [| "north"; "south" |])` would draw it in both.

## Titles and coordinates

`title` sets a bold title above a figure, aligned with the left edge of its
data areas by default. The title of a cell in a grid is regular. A title
longer than its data area breaks at its spaces. Titles nest, and a grid of
titled cells labels each panel:

```ocaml {.run}
let titled =
  grid [ [ title "(a)" decay; title "(b)" fast ] ]
  |> title ~align:`Center "Two decays"
```

```output
val titled : Hugin.t =
```

![Two decays](04-composition-and-layout.figures/29a6a03226b9eaa83683416410006ac1.svg)

`coord` sets the coordinate system of a figure's panels.
`Coord.cartesian ~aspect:1. ()` makes one unit of y as long as one unit of x,
which keeps a heatmap's cells square or a trajectory's shape true:

```ocaml {.run}
let circle =
  let angle = Nx.linspace Nx.float64 0. 6.28 100 in
  line ~x:(num (Nx.cos angle)) ~y:(num (Nx.sin angle)) ()
  |> coord (Coord.cartesian ~aspect:1. ())
```

```output
val circle : Hugin.t =
```

![Figure of line marks](04-composition-and-layout.figures/3db76c1caa1a502240e5b3abb01b7a70.svg)

## Sizes

A size fixes one length per side and lets the layout derive the rest.
`Size.figure w h` fixes the page, and the panels share what the axes,
titles and legends leave. `Size.panels w h` fixes each data area, and the
page grows to hold the rest. In a grid, `Size.panels` gives each column of
weight `k` a data area `k *. w` points wide. Lengths are in points;
`Size.mm` converts millimetres.

The two sides can differ. A column of a paper has a width, and the figure
is as tall as its rows ask:

```ocaml
let column = Size.v ~width:(Page (Size.mm 85.)) ~height:(Panels 60.)
```

If the page is too small for what it must hold, layout raises
`Invalid_argument` and names a size at which the figure fits.

## Themes

A theme holds what a figure does not state: colours of ink, paper and
marks, the faces text is set in, the base size, the default colour schemes
and the locale numbers are written in. Every length derives from the base
size, so `~size:8.` sets a figure for a printed column:

```ocaml {.run}
let print = Theme.v ~size:8. ~palette:Scheme.okabe_ito ()

let () =
  grid [ [ title "(a)" decay; title "(b)" fast ] ]
  |> save ~theme:print ~size:(Size.figure (Size.mm 85.) (Size.mm 40.))
       "print-column.pdf"
```

```output
val print : Hugin.Theme.t = <abstr>
```

`Theme.dark` sets light ink on dark paper, tableau10 for categories, and a
scheme for continuous colour scales that starts at viridis's middle, since
its darkest colours would fade into the paper. The default theme's palette
is tableau10 darkened to read on white paper. `Theme.talk` and
`Theme.poster` enlarge text and every length for slides and posters.
Presets are themes like any other, combined through their accessors:

```ocaml {.run}
let slides =
  Theme.(
    v ~ink:(ink dark) ~paper:(paper dark) ~palette:(palette dark)
      ~scheme:(scheme dark) ~size:(size talk) ())

let () = decay |> save ~theme:Theme.dark "dark.png"
let () = decay |> save ~theme:slides ~size:(Size.figure 576. 384.) "slide.png"
```

```output
val slides : Hugin.Theme.t = <abstr>
```

The same figure renders in any theme, since the theme is given at
rendering.


```ocaml {.run}
(* The page's files are no longer needed. *)
let () = List.iter Sys.remove [ "print-column.pdf"; "dark.png"; "slide.png" ]
```

<!-- quill 69ce06def7d6e1507166f41eb75cf9cb -->
