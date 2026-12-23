# Getting started

This page draws a first figure, explains how a mark turns tensors into rows,
saves figures to files, shows them in a notebook, and reads the errors and
warnings Hugin reports.

## Installation

```bash
opam install hugin
```

Add the library to your `dune` file:

```dune
(executable
 (name main)
 (libraries hugin))
```

Hugin needs no system library: it draws text with its bundled faces
and writes PNG, SVG and PDF itself.

## A first figure

```ocaml {.run}
#require "hugin"
#require "nx"
```

```ocaml {.run}
open Hugin

let x = Nx.linspace Nx.float64 0. 6.28 100

let () = line ~x:(num x) ~y:(num (Nx.sin x)) () |> save "sine.png"
```

```output
val x : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [100]
  [0, 0.063434343, 0.12686869, 0.19030303, 0.25373737, 0.31717172,
   0.38060606, 0.4440404, 0.50747475, 0.57090909, 0.63434343, 0.69777778,
   0.76121212, 0.82464646, 0.88808081, 0.95151515, 1.0149495, 1.0783838,
   1.1418182, 1.2052525, 1.2686869, 1.3321212, 1.3955556, 1.4589899,
   1.5224242, 1.5858586, 1.6492929, 1.7127273, 1.7761616, 1.839596,
   1.9030303, 1.9664646, 2.029899, 2.0933333, 2.1567677, 2.220202, 2.2836364,
   2.3470707, 2.4105051, 2.4739394, 2.5373737, 2.6008081, 2.6642424,
   2.7276768, 2.7911111, 2.8545455, 2.9179798, 2.9814141, 3.0448485,
   3.1082828, 3.1717172, 3.2351515, 3.2985859, 3.3620202, 3.4254545,
   3.4888889, 3.5523232, 3.6157576, 3.6791919, 3.7426263, 3.8060606,
   3.8694949, 3.9329293, 3.9963636, 4.059798, 4.1232323, 4.1866667, 4.250101,
   4.3135354, 4.3769697, 4.440404, 4.5038384, 4.5672727, 4.6307071,
   4.6941414, 4.7575758, 4.8210101, 4.8844444, 4.9478788, 5.0113131,
   5.0747475, 5.1381818, 5.2016162, 5.2650505, 5.3284848, 5.3919192,
   5.4553535, 5.5187879, 5.5822222, 5.6456566, 5.7090909, 5.7725253,
   5.8359596, 5.8993939, 5.9628283, 6.0262626, 6.089697, 6.1531313,
   6.2165657, 6.28]
```

`line` is a mark. Its labelled arguments are its *roles*, the slots it reads
data from, and each takes a *channel*: here `num x` and `num (Nx.sin x)`,
the elements of two tensors read as quantities. A mark is already a figure,
so it can be saved as it is. `save` picks the format from the file's
extension.

Wrappers take the figure last, so they chain with `|>`:

```ocaml {.run}
let () =
  line ~x:(num ~title:"x" x) ~y:(num ~title:"sin x" (Nx.sin x)) ()
  |> title "A sine wave"
  |> save "sine-titled.svg"
```

The `title` of a channel titles the axis or legend of the scale it reads.
Titles are strings, in Latin, Greek or mathematical notation, which the
bundled faces draw. A combining mark stands on the letter before it:
`"σ\u{0302}"` is σ̂. For styles, colours, sub- and superscripts, `title'`
and `axis'` take a `Text.t`:
`layer [ f; axis' ~title:Text.(concat [ v "x"; sup (v "2") ]) "x" ]`
titles the x axis x², and `Text.(concat [ italic (v "σ\u{0302}"); sub (v "y") ])`
sets an italic σ̂ with the subscript y; a superscript after it stacks over
the y.

## Channels

A channel says how a mark reads its data:

| Channel | Reads | Example |
|---|---|---|
| `num t` | the elements of a tensor, as quantities | `num losses` |
| `cat ~labels t` | the integer codes of a tensor, as categories | `cat ~labels:[\| "cat"; "dog" \|] ys` |
| `strings a` | the strings of an array, as categories | `strings [\| "adam"; "sgd" \|]` |
| `floats a` | the floats of an array, as quantities | `floats [\| 0.5 \|]` |
| `dim k` | the index along axis `k` of the mark's shape, as a category | `dim 0` |
| `index k` | the index along axis `k`, as a quantity | `index (-1)` |
| `const v` | one value for every row | `const Color.red` |

`num` and `cat` read nothing when the channel is made: the tensor stays where
it lives until the figure is rendered. A constant takes the range of its
role, so `~stroke:(const Color.red)` is a colour and `~x:(const 0.5)` is the
middle of the panel.

## Rows and shapes

The channels of a mark broadcast together, as the operands of an nx
operation do, into the mark's *shape*. Each element of the shape is one
*row*. One tensor holding five curves of 200 points is 1,000 rows of one
`line`:

```ocaml {.run}
module Data = struct
  let steps = Nx.linspace Nx.float64 0. 1. 200
  let rates = Nx.create Nx.float64 [| 5; 1 |] [| 2.; 2.5; 3.; 3.5; 4. |]
  let curves = Nx.exp (Nx.neg (Nx.mul rates steps))
end

open Data

let curves_figure =
  line ~x:(num steps) ~y:(num curves) ~stroke:(dim ~title:"rate" 0) ()
```

```output
module Data :
  sig
    val steps : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t
    val rates : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t
    val curves : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t
  end
val curves_figure : Hugin.t =
```

![Figure of line marks](01-getting-started.figures/bc9eb481c45c8d74ea53705c52fa8b79.svg)

`steps` has shape `[200]` and `curves` shape `[5; 200]`, so the mark has
shape `[5; 200]`. A line draws one curve per index of its leading axes, in
order along the last axis. `dim 0` reads the index along axis 0, the curve,
as a category: each curve takes its own colour and the legend lists them.
Without `~x`, a line reads `index (-1)`, the position along the last axis.

A value is *missing* if it is NaN or infinite, if the `valid` mask of its
channel is false there, or if its scale cannot place it, such as a value
that is not positive on a log scale. A row with a missing value is dropped,
and a line breaks there:

```ocaml {.run}
let positive_half =
  let wave = Nx.sin (Nx.mul_s steps 12.) in
  line ~y:(num ~valid:(Nx.greater_s wave 0.) wave) ()
```

```output
val positive_half : Hugin.t =
```

![Figure of line marks](01-getting-started.figures/e50d6fefb43ce5a21ef38784e4dc269d.svg)

## Saving

`save` writes PNG for `.png`, SVG for `.svg` and PDF for `.pdf`. A figure is
360 by 240 points by default, a point being 1/72 inch, and raster output is
drawn at 2 pixels per point. `Size` changes the page:

```ocaml {.run}
let () =
  line ~y:(num curves) ()
  |> save ~size:(Size.figure (Size.mm 85.) (Size.mm 60.)) "column.pdf"

let () =
  line ~y:(num curves) ()
  |> save ~size:(Size.panels 200. 120.) ~density:(Size.dpi 300.) "panel.png"
```

`Size.figure w h` fixes the whole page. `Size.panels w h` fixes each data
area instead, and the page grows to hold the axes, titles and legends around
it. `Size.dpi 300.` is a density of 300 pixels per inch.

## Notebooks

In a Quill notebook that declares Hugin with `#require "hugin"` in its first
cell, a cell whose value is a figure shows the figure:

```ocaml
let fig = Hugin.(line ~y:(num curves) ())
```

The notebook's runner links `hugin.top`, which installs `Hugin.pp` as the
printer of figures. `Hugin.pp` renders the figure as SVG and hands it to the
notebook, with the figure's title as its text, which can stand for the image
where it cannot be seen. The figure is as wide as the page's prose, in the
light theme or, on a screen that prefers a dark scheme, in `Theme.dark`, each
on its own paper. `Hugin.pp_with ~size ()` prints at another size. In a
terminal toplevel, `#require "hugin.top"` installs `Hugin.pp_summary`, which
prints that text alone: the title, or for an untitled figure the kinds of its
marks, as `Figure of line marks`.

After an edit below a cell that binds a figure, the notebook runs from the
edited cell, unless a cell between them changed the figure, as one that
frees or borrows a tensor the figure holds does. To tell, it hashes the data
of the tensors a figure holds, so a figure of large tensors makes each edit
slower.

## Errors and warnings

Mistakes in a figure's structure raise `Invalid_argument` as early as they
can be found: a tensor of the wrong dtype when the channel is made, channels
that do not broadcast when the mark is made, two marks putting one panel on
two different x scales when the figure is resolved. Messages name the part
of the figure at fault.

Problems with data values are *warnings*. Nothing is substituted for the
values at fault, and the figure is still drawn. `save` prints each warning
on standard error, or gives it to `~warn`:

```ocaml {.run}
let warnings = ref []

let () =
  let codes = Nx.create Nx.int32 [| 3 |] [| 0l; 1l; 7l |] in
  dot ~x:(index 0) ~y:(num (Nx.create Nx.float64 [| 3 |] [| 1.; 2.; 3. |]))
    ~fill:(cat ~labels:[| "train"; "test" |] codes) ()
  |> save ~warn:(fun w -> warnings := w :: !warnings) "codes.png"
```

```output
val warnings : '_weak1 list ref = {contents = []}
```

```ocaml {.run}
List.iter (Format.printf "%a@." pp_warning) !warnings
```

```output
root: fill: 1 code is outside its 2 labels
- : unit = ()
```

A warning names the node of the figure it concerns by its id, a path from
the root of the figure: here the root, since the figure is one mark.


```ocaml {.run}
(* The page's files are no longer needed. *)
let () =
  List.iter Sys.remove
    [ "sine.png"; "sine-titled.svg"; "column.pdf"; "panel.png"; "codes.png" ]
```

<!-- quill c2e60f0243035b713976782d58f3f432 -->
