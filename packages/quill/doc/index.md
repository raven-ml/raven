# Quill

Quill runs notebooks that are pages. A notebook is a Markdown file whose
OCaml cells run, and whose outputs and figures are stored in the file under
each cell, so that the file reads as a finished page wherever Markdown is
shown and its diff shows what a change did.

## Quick start

A notebook of one cell, `sum.md`:

````markdown
# Sums

The first ten squares add up to:

```ocaml {.run}
let squares = List.init 10 (fun i -> (i + 1) * (i + 1))
let () = print_int (List.fold_left ( + ) 0 squares)
```
````

A fenced block whose info string is `ocaml {.run}` is a cell. An `ocaml`
block without `{.run}` is a listing, shown and never run. Every other block
is the author's text.

```sh
quill run sum.md
```

`quill run` starts a fresh runner, runs the cells from the first, and writes
what each printed after it. It prints `quill: sum.md: 1 cell, 0 figures`,
and the file then ends:

````markdown
```ocaml {.run}
let squares = List.init 10 (fun i -> (i + 1) * (i + 1))
let () = print_int (List.fold_left ( + ) 0 squares)
```

```output
val squares : int list = [1; 4; 9; 16; 25; 36; 49; 64; 81; 100]
385
```

<!-- quill 5d4c6ee48796d8e3a63d3086bb99acce -->
````

The `output` fence holds the toplevel's answers and the cell's printed text.
The last line is the stamp, a digest of every cell and output: a notebook
whose cells changed after its last run is stale. Running again changes no
byte when the outputs are the same.

```sh
quill check sum.md
```

`quill check` runs the notebook and writes nothing. It exits 0 when a run
would change no byte, and 1 with a diff of the outputs otherwise, so a test
rule keeps stored outputs true.

## How quill works

- **The first cell declares the libraries.** `#require "nx"` directives at
  the start of the first cell name the libraries every cell may use. A
  notebook that declares none runs in quill itself. For any other, quill
  builds a runner that links exactly the declared libraries and keeps it in
  its cache, under `$XDG_CACHE_HOME/quill/runners` or
  `~/.cache/quill/runners`, or uses the one `--runner EXE` names.
- **A runner is a toplevel.** Each cell's phrases are typed and run in
  order, and the toplevel's answers are part of the output. Each library
  `LIB` the runner links, declared or required by a declared one, brings its
  `LIB.top`, when installed, which installs its printers and observers: with
  `#require "hugin"`, a cell whose value is a figure shows the figure, and
  the runner links `nx.top` and `rig.top` too, since Hugin requires nx and
  rig.
- **Figures are files.** A printer that opens a display tag, such as
  `Hugin.pp`, makes a figure. `quill run` writes it to `NAME.figures/`
  beside the notebook, named by the digest of its bytes, and links it from
  the cell's outputs as an image whose alternative text is the text the
  printer gave it, a figure's title for `Hugin.pp`.
- **Islands replace figures.** An `html {.island}` block after a captioned
  cell is HTML and JavaScript that a page runs in place of the cell's
  figure, from the JSON the cell displayed with `Quill.data`. Without
  script, in print and on GitHub, the figure shows. See
  [Islands](islands.md).
- **A run writes only outputs.** The blocks after a cell that a run writes
  are its region: `output` fences, an `error` fence, figure images and
  data lines.
  Everything else is the author's, and a run never touches it.
- **Cells declare what they expect.** `{.run .fails}` is a cell that must
  fail, and stores its error. `.hide` leaves the code off pages. `#id` and
  `caption="…"` make the cell's figures one figure, numbered when it has a
  caption, and `.states` makes them a group a page shows one at a time.
- **Math** is written `` $`…`$ `` inline and as a `math` fence for a
  displayed equation. Pages draw it as MathML in a bundled font. Math
  between bare dollars, `$x$`, is an error. GitHub draws it, but drops the
  backslash of `\\` and `\{` inside it.
- **Pages run nothing.** `quill html sum.md` writes `sum.html` from the
  stored outputs. A book is an `index.md` that lists its chapters, and
  `quill html index.md -o site` writes its site, with numbered chapters,
  sections, figures and equations.
- **The live page runs cells.** `quill open sum.md` serves the notebook on
  127.0.0.1 until interrupted. Saving the file runs it again from its first
  changed cell, and a cell edited in the page writes only its source. Cells
  that read `Quill.Input` values show controls for them there. `quill open`
  is not supported on Windows.

The rules live in the interfaces: the file's format in
[`quill_doc.mli`](../lib/doc/quill_doc.mli), the command's behaviour and exit
codes in [`quill_cli.mli`](../lib/cli/quill_cli.mli), pages and books in
[`quill_html.mli`](../lib/html/quill_html.mli), the TeX that math accepts in
[`quill_math.mli`](../lib/math/quill_math.mli), and runners in
[`quill_runner.mli`](../lib/runner/quill_runner.mli).

## A package's pages

A library's guide written as notebooks is checked by the library's own tests.
`quill dune` prints, for the pages, a runner for each distinct declaration,
built by dune as quill builds it, and a rule that checks each page in its
runner. A package includes them from its `doc/dune`:

```dune
(rule
 (enabled_if
  (and %{bin-available:quill} %{lib-available:quill.runner.boot}))
 (deps
  (:pages
   (glob_files *.md))
  (glob_files %{workspace_root}/META.*))
 (action
  (with-stdout-to
   quill.inc
   (run %{bin:quill} dune --package PKG --metas %{workspace_root} %{pages}))))

(rule
 (enabled_if
  (not
   (and %{bin-available:quill} %{lib-available:quill.runner.boot})))
 (action
  (write-file quill.inc "")))

(subdir
 quill
 (dynamic_include ../quill.inc))
```

`PKG` is the package whose tests run the pages, and which lists `quill` among
its test dependencies. The pages' first cells are the only place the libraries
are named: each runner links its declaration and the `.top` of each library in
its closure, found from the `META` files dune writes at the workspace's root,
or the installed ones. For pages in `DIR`, `dune build @DIR/runtest` checks
them, and `quill run --runner _build/default/DIR/quill/runner_N.bc.exe PAGE`
stores a page's outputs, `N` being the runner `quill.inc` names for the page's
declaration.

dune reads `quill.inc` in every build of the sources, another package's
`@install` included. The second rule gives a build without quill, or with a
quill older than `quill.runner.boot`, an empty file instead. The condition
tests the installed library: under `-p PKG`, a library of another package
resolves to the installed one, while `%{version:quill}` stays the version
the sources declare. A plain `dune build` builds the runners, as it builds
every executable, and each build runs `quill dune` once in every directory
that includes its output.

## Libraries

| Library | Module | Contents |
|---|---|---|
| `quill` | `Quill` | What notebook code calls: inputs a reader sets on the live page, and data for islands |
| `quill.doc` | `Quill_doc` | Notebooks: parsing, cells, regions, the stamp |
| `quill.html` | `Quill_html` | Pages and books as HTML |
| `quill.math` | `Quill_math` | TeX formulas as MathML |
| `quill.runner` | `Quill_runner` | Runners: the programs that run cells |
| `quill.runner.boot` | `Quill_runner_boot` | A runner's initialization from the data its build links |
| `quill.protocol` | `Quill_protocol` | The wire between quill and a runner |
| `quill.cli` | `Quill_cli` | The `quill` command |

## Examples

- [hello.md](../examples/hello.md): cells, printed output and math
- [mnist.md](../examples/mnist.md): a notebook that declares raven's
  libraries, trains a classifier and draws figures
