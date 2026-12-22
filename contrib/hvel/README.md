# Hvel

Geometry for OCaml, built on [Nx](../../packages/nx/). A plane or a line is
an Nx tensor whose last axis holds its numbers. `Hvel.Algebra` computes with
such tensors by formulas of geometric algebra. It reads their numbers as the
coefficients of products of vectors, adds and multiplies them, and writes the
result back to a tensor. A product that is zero by construction is never
computed. Rune differentiates, batches and compiles every formula.

hvel is a contrib package. It builds and tests against raven's main,
releases on its own schedule and carries no API stability guarantee.

- [`lib/hvel.mli`](lib/hvel.mli) is the API and states every rule. The
  preamble of `Algebra` explains the algebra to a reader who knows vectors.
- `test/` checks the products against products of matrices, and the laws of
  the algebra.
