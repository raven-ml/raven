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

![Figure of area, line and rule marks](04-composition-and-layout.figures/8ca50b48e71b0cf188e61c5a3d9e2100.svg)

```output

```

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

![Figure of line marks](04-composition-and-layout.figures/67b3c0868d5c8a1e94e38c5e5608e53d.svg)

```output

val fast : Hugin.t = 
```

![Figure of line marks](04-composition-and-layout.figures/dbbfc07ca67bd48b0b624edb54d5ae3e.svg)

```output

val hist : Hugin.t = 
```

![Figure of rect marks](04-composition-and-layout.figures/ea9b45c410b360b8de778a164c62d984.svg)

```output

val grid_figure : Hugin.t = 
```

![Figure of line and rect marks](04-composition-and-layout.figures/1c43de06adb6ffd755eba736a97f2313.svg)

```output

```

`layer []` is an empty cell. `~widths` and `~heights` weigh the columns and
rows, and `span ~cols:2 f` makes `f` a cell two columns wide:

```ocaml {.run}
let spans =
  grid ~heights:[ 2.; 1. ] [ [ span ~cols:2 decay ]; [ fast; hist ] ]
```

```output
val spans : Hugin.t = 
```

![Figure of line and rect marks](04-composition-and-layout.figures/0d2c790d5a3f3963f827970f59cbcc4c.svg)

```output

```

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

![Figure of line marks](04-composition-and-layout.figures/b3b08051b7af1066e57e3e74d55f88e0.svg)

```output

```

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

![Figure of line marks](04-composition-and-layout.figures/b7f89bd8ecf9d0beba6c452d31975ebb.svg)

```output

```

A band scale with `~wrap` wraps the panels into rows of that many:
`~fx:(dim ~scale:(Scale.band ~wrap:2 ()) 0)` puts the four panels in two rows.
A mark without facet channels, layered with a faceted one, is drawn in every
panel, so a reference line appears in each.

## Titles and coordinates

`title` sets a bold title above a figure, aligned with the left edge of its
data areas by default. Titles nest, and a grid of titled cells labels each
panel:

```ocaml {.run}
let titled =
  grid [ [ title "(a)" decay; title "(b)" fast ] ]
  |> title ~align:`Center "Two decays"
```

```output
val titled : Hugin.t = 
```

![Two decays](04-composition-and-layout.figures/121c79433ed5d1a2541477370b7cc16a.svg)

```output

```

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

![Figure of line marks](04-composition-and-layout.figures/ca53cb0fbbd678ac0f33a9910a3d0ef0.svg)

```output

```

## Sizes

A size fixes one length and lets the layout derive the rest.
`Size.figure w h` fixes the page, and the panels share what the axes,
titles and legends leave. `Size.panels w h` fixes each data area, and the
page grows to hold the rest. In a grid, `Size.panels` gives each column of
weight `k` a data area `k *. w` points wide. Lengths are in points;
`Size.mm` converts millimetres.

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

<!-- quill ffe7ed3a816473737e7405825b516a86 -->
