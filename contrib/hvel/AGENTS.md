# hvel

Geometry on tensors: formulas of geometric algebra over nx. It is a project
of its own in `contrib/`: its `dune-project` declares the opam package
`hvel`, and it keeps its own `CHANGES.md`. It builds and tests against
raven's main, releases on its own schedule and carries no API stability
guarantee.

- Changes go in `contrib/hvel/CHANGES.md`.
- The same rules as raven's libraries: `docs/dev/design.md`, AGENTS.md's code
  style, and the docs follow `docs/dev/documentation.md`.

## Boundaries

- hvel links nx alone. Its tests also use rune, rig and tolk. It never calls
  `Rune.jit`: the caller compiles.
- A value is a plain `Nx.t` whose last axis holds an object's numbers. No
  wrapper type, table of products, sparse tensor or compiler pass.
- A capability hvel lacks in nx or rune is built there, never worked around
  here.

## Decisions

- `lib/algebra.ml` names only `Nx.t`. `lib/hvel.mli` holds the documentation
  and the names of the tensors' kinds, which are abbreviations.
- The metric is `dot`, and every product follows from it. A blade is a list
  of basis vectors, so an index `E i` has no bound.
- The null pair has inner product -1. In an orthonormal pair a position far
  from the origin is lost to rounding.
- A basis is data, lists of basis vectors whose order gives the sign, so one
  basis serves every dtype and device. As a list of elements it would be
  weakly typed.
- A coefficient is a float times a tensor, and the tensor is computed where
  it is made. A lazy one would keep a trace's value past the trace.
- Only a coefficient that is the float zero vanishes. `write` raises on a
  part outside its basis, `grade` and `sandwich` say what is dropped.
- An element keeps the batch of its tensors when their parts vanish, so a
  result's shape follows from shapes alone.
- `Algebra.exp` is the exponential of the textbooks. The factor -1/2 between
  a twist and its motion is written where a twist is meant.
- `Algebra.with_series` computes a function whose closed form is 0 / 0 at
  zero. Below 0.05 it is the function's power series. A comment beside each
  count of terms states the error it leaves.

## Traps

- A series' end tested by values alone passes with a far smaller range. The
  float32 derivative of `exp` at angles of 1e-4 and 1e-2 shows the loss.
- `Nx.where` passes a NaN derivative from the branch not taken unless that
  branch's argument is made safe. In `exp` both branches need it: the square
  root at zero, and the series at a great angle, where a power overflows.
- `v * v` has parts of grade 2 whose numbers are zero, since an element sees
  no cancellation between tensors.
