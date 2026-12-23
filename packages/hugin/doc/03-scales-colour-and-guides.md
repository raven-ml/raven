# Scales, colour and guides

A scale maps data values to the interval `[0, 1]`, and a role maps that
interval to what it draws: a position across the panel, a colour, an area.
This page shows how channels find their scales, how to configure them, how
colours are chosen, and how axes and legends follow from the scales.

```ocaml {.run}
#require "hugin"
#require "nx"
```

```ocaml {.run}
open Hugin

module Data = struct
  let steps = Nx.linspace Nx.float64 1. 1000. 200
  let loss = Nx.add_s (Nx.div (Nx.ones_like steps) (Nx.sqrt steps)) 0.02
end

open Data
```

```output
module Data :
  sig
    val steps : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t
    val loss : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t
  end
```

## Finding a scale

Every channel reads a scale by name. Without a name, it reads the scale of
its role: a channel on `~y` reads `"y"`, one on `~fill` or `~stroke` reads
`"color"`. A scale specification given to a channel configures that scale,
so this line is drawn on a logarithmic y:

```ocaml {.run}
let log_figure =
  line ~x:(num steps) ~y:(num ~scale:(Scale.log ()) ~title:"loss" loss) ()
```

```output
val log_figure : Hugin.t =
```

![Figure of line marks](03-scales-colour-and-guides.figures/9f6787c9c1cbccb824dd5b4df46e0493.svg)

The marks of a panel read one x and one y scale, and the scale's domain is
fitted to the values of every channel that reads it. A `layer` of a line and
a dot mark therefore shares its axes.

## Scale constructors

`Hugin.Scale` makes specifications of each kind:

| Constructor | Normalises |
|---|---|
| `Scale.linear ()` | quantities, in proportion |
| `Scale.log ()` | positive quantities, by their logarithm |
| `Scale.symlog ()` | quantities of either sign, logarithmic away from zero |
| `Scale.pow ~exponent ()` | quantities, by a power |
| `Scale.time ()` | instants, in proportion |
| `Scale.band ()` | categories, one band each |

Each constructor's optional arguments set properties, and an unset property
keeps its default:

- `~domain` fixes the domain. The fitted domain is the extent of the data
  otherwise.
- `~nice:false` keeps the fitted domain at the data's extent instead of
  rounding it outward to round numbers.
- `~zero:true` widens the domain to include zero, or, on a log scale, to
  start half a power below the data.
- `~reverse:true` runs the scale from 1 to 0.
- `~clamp:true` clamps values outside the domain to its ends.
- `~padding` (band scales) is the fraction of each band left empty.
- `~ticks` fixes the values of the scale's axis ticks, legend entries and
  colour bar. On a band scale it limits the labels of an axis and the
  entries of a legend to the categories named; facet headers name every
  panel whatever the ticks.
- `~notation` writes tick labels in `Number.Plain`, `Exponent`, `Si` or
  `Percent` notation.
- `~steps` (quantitative scales) gives roles a range that is constant between
  steps, so a colour scale paints bands: between consecutive ticks with
  `` `Ticks ``, between the values `vs` with `` `At vs ``, the ticks staying
  where they are.
- `~dashes` and `~symbols` (band scales) set the patterns and symbols its
  categories are drawn with.

```ocaml {.run}
let domain_figure =
  let acc = Nx.create Nx.float64 [| 5 |] [| 0.42; 0.61; 0.7; 0.74; 0.76 |] in
  line ~y:(num ~scale:(Scale.linear ~domain:(0., 1.) ()) ~title:"accuracy" acc) ()
```

```output
val domain_figure : Hugin.t =
```

![Figure of line marks](03-scales-colour-and-guides.figures/6c027f2b2fbea52aaef404865a28f654.svg)

Ticks are chosen to be round numbers whose labels do not overlap. `~ticks`
replaces that choice, and `~notation` the way labels are written:

```ocaml {.run}
let ticks_figure =
  let lr = Nx.create Nx.float64 [| 5 |] [| 1e-4; 3e-4; 1e-3; 3e-3; 1e-2 |] in
  let acc = Nx.create Nx.float64 [| 5 |] [| 0.62; 0.71; 0.78; 0.74; 0.55 |] in
  line
    ~x:(num ~scale:(Scale.log ~ticks:[| 1e-4; 1e-3; 1e-2 |] ~notation:Number.Exponent ()) lr)
    ~y:(num ~scale:(Scale.linear ~notation:Number.Percent ()) acc)
    ()
```

```output
val ticks_figure : Hugin.t =
```

![Figure of line marks](03-scales-colour-and-guides.figures/ab3f77d4a31f396a07f570e852b5bbeb.svg)

The labels of the x axis read 10⁻⁴, 10⁻³ and 10⁻², and those of the y axis
are percentages. A tick label names a value; a label that is not the value,
such as the name of a category, belongs to a band scale.

Instants come from `time`, which reads integer counts of a resolution since
the Unix epoch, as a datetime column stores them, or from `instants`, which
reads an array of `Time.t`: `rule ~x:(instants [| release |]) ()` marks one
moment on a time axis. Their scale is temporal:
its ticks fall on calendar boundaries, from nanoseconds to centuries, and
each label names its tick in the calendar, with a second line where the
coarser part changes, such as the month under the first day of each month.
`~tz_offset_s` puts the calendar at an offset from UTC:

```ocaml {.run}
let time_figure =
  let start = 1_767_225_600L (* 2026-01-01 UTC *) in
  let days = Nx.add_s (Nx.mul_s (Nx.arange Nx.int64 0 90 1) 86_400L) start in
  let level = Nx.sin (Nx.linspace Nx.float64 0. 10. 90) in
  line ~x:(time Time.S days) ~y:(num ~title:"level" level) ()
```

```output
val time_figure : Hugin.t =
```

![Figure of line marks](03-scales-colour-and-guides.figures/f2bb23983e0edd86084625d0bc35b280.svg)

Marks imply properties too: a bar implies `~zero:true` on its length's scale
and padding on its band scale. A property set on a channel overrides what a
mark implies, and two channels setting one property to different values
raise `Invalid_argument` when the figure is resolved.

## Sharing a scale by name

A name of your own denotes one scale wherever it appears in the figure. Each
cell of a grid has its own x and y, so a heatmap and the histograms beside it
line up on two named scales:

```ocaml {.run}
let joint =
  let normal k = Nx.Rng.normal ~key:(Nx.Rng.key k) Nx.float64 [| 4_000 |] in
  let length = normal 2 in
  let width = Nx.add (Nx.mul_s length 0.6) (Nx.mul_s (normal 3) 0.8) in
  let l = Stats.histogram ~bins:30 length
  and w = Stats.histogram ~bins:30 width in
  let both = Nx.histogram [ (w.edges, width); (l.edges, length) ] in
  let by_length = num ~title:"length (mm)" ~scale:(Scale.linear ~name:"length" ()) l.edges
  and by_width = num ~title:"width (mm)" ~scale:(Scale.linear ~name:"width" ()) w.edges in
  layer
    [
      grid ~widths:[ 4.; 1. ] ~heights:[ 1.; 3. ]
        [
          [ rect ~x:(edges by_length) ~y:(num l.count) (); layer [] ];
          [
            rect ~x:(edges by_length) ~y:(edges ~axis:0 by_width)
              ~fill:(num ~title:"samples" both) ();
            rect ~x:(num w.count) ~y:(edges ~axis:0 by_width) ();
          ];
        ];
      legend ~side:`Bottom "color";
    ]
```

```output
val joint : Hugin.t =
```

![Figure of rect marks](03-scales-colour-and-guides.figures/fe3d28c94eca59711a65a8efd622fb7d.svg)

The counts of each histogram read the `"x"` or `"y"` of their own cell. Without
the names, `share [ ("x", `Shared) ]` would give one x to every cell, and the
lengths would share it with the counts at the right. Neighbours that read one
scale label its axis once, on the outer side.

`Nx.histogram` counts in several dimensions, one pair of edges and values for
each axis of its result. The rows of `both` are the bins of `width`, so
`~axis:0` lays their edges along the first axis.

A legend stands beside the figure it is written over. Left to itself, the
colour bar would stand beside the heatmap, between it and its histogram.
Layered over the grid, it stands beside the whole of it.

A name also joins roles. With a named scale `lr`, curves coloured by
`~stroke:(num ~scale:lr rates)` and dots placed at `~x:(num ~scale:lr rates)`
read one domain.

## Colours

`Color.t` is an sRGB colour with an opacity:

```ocaml {.run}
let teal = Color.v 0.1 0.5 0.55
let faded = Color.with_alpha 0.4 teal
let blend = Color.mix 0.5 teal Color.white
let brand = Result.get_ok (Color.of_hex "#e4572e")
```

```output
val teal : Hugin.Color.t = <abstr>
val faded : Hugin.Color.t = <abstr>
val blend : Hugin.Color.t = <abstr>
val brand : Hugin.Color.t = <abstr>
```

`Color.mix` interpolates in Oklab, a space where equal steps look equally
different, and `Color.contrast c` is black or white, whichever reads better
on `c`.

A colour scale paints with a *scheme*. A continuous scale reads the scheme's
continuous gradient, and a band scale gives each category the next colour of
the scheme's palette. `Hugin.Scheme` holds sequential schemes (`viridis`,
`magma`, `blues`, ...), diverging ones (`rdbu`, `brbg`, ...) and qualitative
palettes (`tableau10`, `okabe_ito`, `set2`, ...):

```ocaml {.run}
let diverging =
  let z = Nx.Rng.normal ~key:(Nx.Rng.key 1) Nx.float64 [| 10; 10 |] in
  rect ~x:(dim 1) ~y:(dim 0)
    ~fill:(num ~scale:(Scale.linear ~domain:(-3., 3.) ~scheme:Scheme.rdbu ()) z)
    ()
```

```output
val diverging : Hugin.t =
```

![Figure of rect marks](03-scales-colour-and-guides.figures/f2cc36289e4522352fb6c42718cdd6be.svg)

Without a scheme, a continuous scale takes the theme's scheme, viridis by
default, and a band scale the theme's palette. The default theme's palette
is tableau10 darkened so that each colour reads on white paper; `Theme.dark`
keeps tableau10.

`map_range` applies a function to a channel's values after its scale and
role have mapped them. Text drawn over coloured cells reads on each cell
with the contrasting colour:

```ocaml {.run}
let contrast_figure =
  let counts = Nx.create Nx.int32 [| 2; 2 |] [| 48l; 2l; 5l; 45l |] in
  let share = num (Nx.div_s (Nx.cast Nx.float64 counts) 50.) in
  layer
    [
      rect ~x:(dim 1) ~y:(dim 0) ~fill:share ();
      text ~x:(dim 1) ~y:(dim 0) ~text:(num counts) ~fill:(map_range Color.contrast share) ();
    ]
```

```output
val contrast_figure : Hugin.t =
```

![Figure of rect and text marks](03-scales-colour-and-guides.figures/d2b7e100eb72dced7291dda6b97e370a.svg)

A channel read through `map_range` still sets its scale's domain, but its
mark draws no key in the scale's legend. `unkeyed c` does that alone: in
`layer [ line ~stroke:run (); dot ~fill:(unkeyed run) () ]` the dots take
the lines' colours and the legend shows lines.

## Axes and legends

Each position scale gets an axis on its panel, and each other scale a
legend: a colour bar for a continuous colour scale, and one entry per
category or tick otherwise. A guide is titled by the `~title`s of the
channels that read its scale.

The key of an entry is drawn by the marks with a row of its category. Marks
of one category therefore share a key: here the band and its line are both
`"fit"`, and the points and their error bars both `"data"`. A constant colour
reads no scale and has no key.

`axis` and `legend` replace a generated guide. Layered with the figure, they
draw nothing themselves and configure the guide of the named scale:

```ocaml {.run}
let fit =
  let dose = Nx.linspace Nx.float64 0.5 10. 20 in
  let xs = Nx.linspace Nx.float64 0. 10.5 100 in
  let model x = Nx.add_s (Nx.mul_s x 0.8) 1. in
  let noise = Nx.Rng.normal ~key:(Nx.Rng.key 4) Nx.float64 [| 20 |] in
  let y = Nx.add (model dose) (Nx.mul_s noise 0.6) in
  let best = model xs in
  let sd = Nx.add_s (Nx.mul_s (Nx.square (Nx.sub_s xs 5.)) 0.012) 0.2 in
  let named s = strings [| s |] in
  layer
    [
      area ~x:(num xs) ~y:(num (Nx.sub best sd)) ~y2:(num (Nx.add best sd))
        ~fill:(named "fit") ~opacity:(const 0.3) ();
      line ~x:(num xs) ~y:(num best) ~stroke:(named "fit") ();
      rule ~x:(num dose) ~y:(num (Nx.sub_s y 0.6)) ~y2:(num (Nx.add_s y 0.6))
        ~stroke:(named "data") ();
      dot ~x:(num ~title:"dose (mg)" dose) ~y:(num ~title:"response" y)
        ~fill:(named "data") ();
      axis ~grid:true "y";
      legend ~side:`Bottom "color";
    ]
```

```output
val fit : Hugin.t =
```

![Figure of area, line, rule and dot marks](03-scales-colour-and-guides.figures/9de782b68910229278f0db5a194745f1.svg)

`~grid:true` draws lines across the panel at the axis's ticks, `~show:false`
hides a guide, `~side` moves it, and `~title` titles it in place of its
channels' titles. `axis'` takes the title as a `Text.t`, for styles,
colours, sub- and superscripts.

`frame ()` draws the axis line of each side of a panel that shows no axis,
in the axis line's tone and over the marks, so `layer [ f; frame () ]`
boxes the panels of `f` with one line a side. A box in another colour is a
mark: `rect ~stroke:(const c) ()`.

A legend can also lie inside its panels, in a corner with
`` ~side:(`Inside `Top_right) ``, in the middle of an edge with
`` `Inside `Top ``, or in the centre with `` `Inside `Center ``, and `~ncol`
sets its entries in columns. It is drawn under the marks and no place is
chosen for being empty, so pick one the data leaves empty:

```ocaml {.run}
let inside_legend =
  let t = Nx.linspace Nx.float64 0. 1. 50 in
  let curves = Nx.exp (Nx.neg (Nx.mul (Nx.create Nx.float64 [| 2; 1 |] [| 2.; 5. |]) t)) in
  layer
    [
      line ~x:(num t) ~y:(num curves) ~stroke:(dim ~labels:[| "slow"; "fast" |] 0) ();
      legend ~side:(`Inside `Top_right) "color";
    ]
```

```output
val inside_legend : Hugin.t =
```

![Figure of line marks](03-scales-colour-and-guides.figures/e5fe2b2513955cf48ea87c12b6becda2.svg)

<!-- quill 1513c05d28d5676d45fa0c6ed52582f3 -->
