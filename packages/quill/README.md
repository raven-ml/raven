# Quill

Notebooks that are pages, for OCaml.

Quill is part of the Raven ecosystem. A notebook is a Markdown file whose
`ocaml {.run}` blocks are cells. `quill run` stores each cell's outputs and
figures in the file, under the cell, so the notebook reads as a finished
page on GitHub and in any editor, and its diff shows what a change did.

## Features

- Notebooks are CommonMark files; every byte outside a cell's outputs is
  the author's, and a run never rewrites it
- `quill check` fails when a notebook's stored outputs are out of date, so a
  test suite or CI can hold them
- The first cell declares the libraries the notebook uses with
  `#require`, and its cells run in a program that links exactly those
- Figures stored as SVG or PNG files beside the notebook, named by their
  digest
- Math written as `` $`…`$ `` and ```` ```math ```` blocks, drawn as MathML
  with a bundled font
- `quill html` writes a notebook's page, or a book's site, as files that
  load nothing from another host
- `quill open` serves a live page that runs cells, shows outputs as they
  arrive and reruns from the first changed cell when the file is saved

## Quick Start

`hello.md`:

````markdown
# Hello

```ocaml {.run}
let square x = x * x
let () = Printf.printf "%d\n" (square 12)
```
````

```sh
quill run hello.md     # store the outputs in hello.md
quill check hello.md   # exit 1 if a run would change it
quill html hello.md    # write hello.html
quill open hello.md    # serve the live page on 127.0.0.1
```

See the [documentation](doc/index.md) and the examples,
[hello.md](examples/hello.md) and [mnist.md](examples/mnist.md).

## Contributing

See the [Raven monorepo README](../../README.md) for guidelines.

## License

ISC License. See [LICENSE](../../LICENSE) for details.
