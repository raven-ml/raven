# Islands

An island is a small piece of HTML and JavaScript that a page runs in
place of a cell's figure, so that the reader can drag, hover or replay what
the figure shows. The cell computes; the island only draws what the cell
stored. A page without script, a printed page and GitHub show the figure.

## A cell, its data and its island

The island stands directly after a captioned cell, as a fenced block whose
info string is `html {.island}`. The cell draws the figure the island
replaces, its *still*, and stores the island's data with `Quill.data`:

````markdown
```ocaml {.run #fig-descent caption="Descent from (0, 0) on the loss surface."}
let () =
  Format.printf "%a@." Hugin.pp (contours loss |> overlay (path ~from:(0., 0.)));
  Quill.data (points_json xs ys)
```

```html {.island .hide}
<canvas id="bowl"></canvas>
<script src="descent.js"></script>
```
````

`Quill.data` takes a JSON text, which the cell builds as it likes; here
`points_json` prints the points as `{"xs": [...], "ys": [...]}`. Text that
is not JSON fails the cell, and JSON has no `nan`: the cell writes `null` or
leaves the point out. `quill run` stores the text byte for byte in a file
beside the figures, and the cell's outputs link it on a line of its own:

````markdown
![Descent from (0, 0)](descent.figures/8a41c07f2d9e3b6a15c4f0e7d2b98a13.svg)

[data](descent.figures/0f3a1c9be2d8476e5b1a2c3d4e5f6071.json)
````

GitHub shows that line as a link named "data", and the island as a block
of HTML code after the figure.

## The island's script

The island's scripts run in a frame of their own, after quill's helper,
which defines `quill`:

- `quill.data()` is the cell's data, parsed: an array with one element for
  each call of `Quill.data`, in order.
- `quill.ready` is a promise that resolves on the frame's first animation
  frame, once the frame has the page's colours.

`descent.js` reads the points and the page's colours, then draws:

```js
quill.ready.then(() => {
  const [{ xs, ys }] = quill.data();
  const ink = getComputedStyle(document.body).color;
  const canvas = document.getElementById("bowl");
  // ... draw the loss surface, follow the pointer, replay the descent.
});
```

The frame starts with the page's colour tokens for the light and dark
schemes, such as `--text`, `--bg` and `--accent`, and the system's fonts.
An island that reads `var(--accent)` or the body's colour matches the page
in either scheme.

Once the island's scripts and what they ran on `quill.ready` raised
nothing, the frame reports its height and takes the still's place. It
grows with its content, up to 4096 pixels. An island that throws, does what
its frame forbids or shows nothing keeps the still, and one that does so
later gives it back.

## What an island can do

The frame shows the island and nothing else: it cannot read the page,
connect anywhere, store anything or load a file. The page's policy allows
each of the frame's scripts by its hash, so an inline handler such as
`onclick="…"`, `eval` and `new Function` do not run; `quill` rejects an
attribute that starts with `on` when it reads the notebook. An island adds
its listeners in its script.

A `<script src>` names a file relative to the notebook, such as
`descent.js` or `vendor/d3.min.js`. The page holds the file's text in its
place, so the page still works offline as one file. The rules are in the
Islands paragraph of [`quill_doc.mli`](../lib/doc/quill_doc.mli), and the
frame's document and policy in the Islands section of
[`quill_html.mli`](../lib/html/quill_html.mli).

`.hide` keeps the island's source off the static page. The file and the
live page keep it.

## Checking and the live page

`quill check` runs the notebook, as for any cell, and checks that each
island follows a captioned cell that drew a figure and stored data, and
that each of its script files exists and can be inlined. It runs no island:
a test of what the island draws belongs to its script.

On the live page, `quill open`, an island shows its source and a Run
button below its cell. The island runs only when the reader presses it,
in a frame the server serves by the digest of the island's document, after
the cell's latest run.
