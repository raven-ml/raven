# Hvel

Geometry of space for OCaml, built on [Nx](../../packages/nx/). A point, a
line, a plane, a sphere, a circle or a rigid motion is an Nx tensor whose last
axis holds its numbers, and the axes before it are a batch. Hvel builds and
composes motions, moves objects by them, measures distances and computes where
two objects meet. Rune differentiates, batches and compiles every function.

`Hvel.Algebra` is for the formulas the library lacks. It reads the tensors as
elements of geometric algebra, adds and multiplies them, and writes the result
back to a tensor.

[The guide](doc/index.md) starts from a first program and goes from problem to
problem, and [`examples/`](examples/README.md) holds longer programs. A call runs
one Nx operation for each term of its formula, so compile with `Rune.jit'` what
runs often.

hvel is a contrib package. It builds and tests against raven's main,
releases on its own schedule and carries no API stability guarantee.

- [`lib/hvel.mli`](lib/hvel.mli) is the API and states every rule. The
  preamble of `Algebra` explains the algebra to a reader who knows vectors.
- `test/` checks the products against products of matrices, the motions
  against 4 by 4 matrices, and the meetings against vector geometry.
  `test/test_examples.ml` holds programs that use the whole library.
