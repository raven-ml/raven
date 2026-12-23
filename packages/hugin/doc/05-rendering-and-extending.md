# Rendering and extending

`save` hides three stages. This page opens them up: what each stage
computes, how to inspect and reuse its output, how a viewer's settings reach
a figure, and how to write a mark of your own.

```ocaml {.run}
#require "hugin"
#require "hugin.vg.raster"
#require "hugin.vg.svg"
#require "nx"
```

```ocaml {.run}
open Hugin

module Data = struct
  let steps = Nx.linspace Nx.float64 0. 100. 101
  let loss = Nx.add_s (Nx.exp (Nx.mul_s steps (-0.05))) 0.1
end

open Data

let fig = line ~x:(num steps) ~y:(num loss) ()
```

```output
module Data :
  sig
    val steps : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t
    val loss : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t
  end
val fig : Hugin.t =
```

![Figure of line marks](05-rendering-and-extending.figures/9e902f2f2fcc376599dc6206ae71dd0b.svg)

## Three stages

```text
           view                   size, theme             density
             │                         │                     │
figure ── resolve ──▶ Resolved.t ── layout ──▶ Layout.t ── draw ──▶ Drawing.t
                     fitted scales            panels, ticks        picture, warnings
```

- `resolve` fits every scale to the data and checks the figure's
  composition. It reads neither size nor theme.
- `layout` measures text in the theme's faces, chooses ticks, and places the
  panels and guides on a page of the given size.
- `draw` reads the data, reduces marks with more rows than the output has
  pixels, and paints the figure as a picture.

`save` runs the three and writes a file. Each stage is a
pure function of its arguments, so its output can be inspected:

```ocaml {.run}
let resolved = resolve fig
let y = Resolved.scale resolved (Scale.linear ~name:"y" ())
```

```output
val resolved : Hugin.Resolved.t = <abstr>
val y : float Hugin.Scale.t = <abstr>
```

```ocaml {.run}
Scale.domain y
```

```output
- : float Hugin.Scale.domain = Scale.Floats (0.1, 1.1)
```

```ocaml {.run}
let laid = layout (Size.figure 360. 240.) resolved
```

```output
val laid : Hugin.Layout.t = <abstr>
```

```ocaml {.run}
Layout.size laid
```

```output
- : float * float = (360., 240.)
```

Each stage takes its previous output as `~prev` and returns it unchanged when
its inputs are equal, so a program that redraws a figure on every event pays
only for what changed:

```ocaml {.run}
let again = resolve ~prev:resolved fig
```

```output
val again : Hugin.Resolved.t = <abstr>
```

```ocaml {.run}
again == resolved
```

```output
- : bool = true
```

## Output without files

`Drawing.renderable` is the picture on its page. The renderers of
`hugin.vg.raster`, `hugin.vg.svg` and `hugin.vg.pdf` turn it into pixels or
documents, here an RGBA tensor and an SVG string:

```ocaml {.run}
let () =
  let drawing = draw ~density:2. laid in
  let pixels = Hugin_vg_raster.render ~density:2. (Drawing.renderable drawing) in
  let svg = Hugin_vg_svg.render (Drawing.renderable drawing) in
  Format.printf "pixels %a@.%s@." Nx.pp_shape (Nx.shape pixels)
    (String.sub svg 0 (String.index svg '\n'))
```

```output
pixels [480; 720; 4]
<?xml version="1.0" encoding="UTF-8"?>
```

`Drawing.warnings` lists the warnings of all three stages.

## Views

A *view* holds values that a viewer sets on a figure, such as a slider's
position or a zoom. A key names a value, and `bind` builds the part of a
figure that reads it:

```ocaml {.run}
let smoothing = View.number "smoothing" ~init:0.5

let live =
  let noisy =
    Nx.mul loss (Nx.exp (Nx.mul_s (Nx.Rng.normal ~key:(Nx.Rng.key 0) Nx.float64 [| 101 |]) 0.2))
  in
  bind smoothing (fun alpha -> line ~y:(num (Nx.ewma ~alpha noisy)) ())

let () = save ~view:View.(set smoothing 0.1 empty) "smoothed.png" live
```

```output
val smoothing : float Hugin.View.key = <abstr>
val live : Hugin.t =
```

![Figure of line marks](05-rendering-and-extending.figures/c0785437b76b769f7cc4811f51937cd7.svg)

Every continuous scale has a zoom key without declaring one. Its value sets
the scale's domain in place of the fitted one:

```ocaml {.run}
let x_zoom = View.zoom (Scale.linear ~name:"x" ())
let () = save ~view:View.(set x_zoom (Some (0., 20.)) empty) "zoomed.png" fig
```

```output
val x_zoom : (float * float) option Hugin.View.key = <abstr>
```

Views live outside figures and keys are identified by their names, so a
figure rebuilt by the same code reads the values a viewer set on the
previous one.

## Writing a mark

A mark is a list of channel bindings and a function that draws one panel's
rows as a picture. `Mark.v` makes one, and the built-in marks are made the
same way. This mark draws a needle at each point, in the direction of an
angle that reads no scale. Its angle turns counter-clockwise on the page, as
the built-in marks' do, so the needle's end lies at x plus the cosine and y
plus the sine. Its reach, 10.5 points, the needle and half its stroke, tells
the layout how far its ink lies from its points, and each panel keeps that
room at the ends of its axes, so a needle at an end of the domain stays
inside the panel:

```ocaml {.run}
let angle = Role.value ~name:"angle"

let needles ~x ~y ~angle:a () =
  Mark.v ~name:"needles"
    ~reach:(Mark.past (fun _ -> 10.5))
    [ Mark.bind Role.x x; Mark.bind Role.y y; Mark.bind angle a ]
    (fun rows ->
      let xs, ys = Mark.points rows in
      let th = Option.get (Mark.get rows angle) in
      let ink = Theme.ink (Mark.theme rows) in
      let needle i =
        Picture.stroke (Stroke.v 1.) ink
          (Path.polyline
             [| xs.(i); xs.(i) +. (10. *. cos th.(i)) |]
             [| ys.(i); ys.(i) +. (10. *. sin th.(i)) |])
      in
      Picture.group (List.init (Mark.length rows) needle))

let needles_figure =
  let gx = Nx.reshape [| 1; 12 |] (Nx.linspace Nx.float64 0. 1. 12) in
  let gy = Nx.reshape [| 8; 1 |] (Nx.linspace Nx.float64 0. 1. 8) in
  let theta = Nx.mul_s (Nx.add gx gy) 3. in
  needles ~x:(num gx) ~y:(num gy) ~angle:(num theta) ()
```

```output
val angle : (float, float) Hugin.Role.t = <abstr>
val needles :
  x:('a, float) Hugin.channel ->
  y:('b, float) Hugin.channel ->
  angle:(float, float) Hugin.channel -> unit -> Hugin.t = <fun>
val needles_figure : Hugin.t =
```

![Figure of needles marks](05-rendering-and-extending.figures/d54a1413ac5eed5e1c7428b9b8082414.svg)

`Mark.points` gives each row's point on the page, in points, with the y
axis pointing up. A row with a missing value never reaches the mark, and one
outside the domain is at NaN, where a path leaves a gap, so the mark needs no
check of its own. The needles are a figure like any other: they layer, facet
and fit their x and y scales.


```ocaml {.run}
(* The page's files are no longer needed. *)
let () = List.iter Sys.remove [ "smoothed.png"; "zoomed.png" ]
```

<!-- quill 3783ec569c86c3416b8646a3cf00fe90 -->
