# Reviewing hvel

## Design

- A dependency on anything but nx, or a call to `Rune.jit`.
- A formula or a basis written in two places.
- A check of arguments outside `Kind`, but for `Motion.of_matrix`, or a message
  that names another function.
- A wrapper around tensors, or a second way to compute a formula for speed.
- A part dropped where neither the formula nor the doc says so.

## Semantics

References: the products of matrices in `test/support/dense.ml`, the vector
geometry in `test/support/space.ml`, and the identities of the algebra that
`hvel.mli` states.

Failure here is a sign or a factor of two: a blade written in another order, a
turn the other way, a half-angle, the inner product of the null pair.

- Every pair of blades, on numbers that float64 holds exactly.
- An angle of zero, on both sides of the series' end, of half and full turns,
  and great, in values and in float32 derivatives.
- Both signs of a motion, in `log` and `interpolate`.
- A miss, a tangent, equal and parallel objects, a plane among the spheres:
  values, first and second derivatives are finite.
- A new function has its row in `test/test_kinds.ml`, which checks shapes,
  messages, derivatives, `vmap`, `jit`, dtypes, devices and moved arguments.
- Batches of no axis, of extent 0, and that broadcast.
- Rounding far from the origin: a formula subtracts positions before it
  multiplies them.
