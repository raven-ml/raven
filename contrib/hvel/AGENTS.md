# hvel

Geometry on tensors: rigid motions, points, lines, planes, spheres and
circles over nx, and the geometric algebra they are written in. It is a project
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
- `lib/numbers.ml` holds the arithmetic on tensors that the other modules
  share. `lib/kind.ml` holds the blades of each kind, the check of arguments,
  `move` and `normalize`. `lib/conversions.ml` holds the conversions of
  `Algebra`, which need both the algebra and the kinds.
- `move` divides by nothing, so it is a polynomial, which the tests check
  coefficient by coefficient. Only `normalize` restores a motion.
- A formula is written in elements or on vectors, whichever is plainer and
  keeps its digits far from the origin. A builder subtracts two positions
  before it multiplies either.
- The numbers of a sphere and a circle hold squared positions, so a product of
  two of them holds cubes and more. `Sphere.meet` takes a difference first, and
  `Circle.normalize` builds a circle from what it reads.
- A meeting computes the miss first and `hit` is its negation, so a NaN counts
  as a hit. On a miss it returns a constant object, and `Line.meet_sphere` the
  point nearest to the center.
- A plane among the spheres is the opposite of the plane's element. Its
  outside is then the side of its normal, and one `signed_distance` serves
  spheres, points and planes.
- `Sphere.signed_distance` has two exact forms, `(d - r) / w` and
  `-2 (s · p) / (d + r)`, and takes the one that does not cancel. The second
  alone is 0 / 0 for a point measured from itself.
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
- A scaling multiplies each number by a power of the factor that its blade
  gives, so `Kind.scale` serves every kind. It keeps inner products, which
  divides a sphere's weight by the factor. `Circle.scale` multiplies by the
  factor once more, to keep the normal's length.
- `Sphere.normalize` is NaN where no point satisfies the numbers. A sphere put
  in their place would depend on the origin and jump where the radius is 0.
- `Algebra.exp` is the exponential of the textbooks. The factor -1/2 between
  a twist and its motion is written where a twist is meant.
- `Numbers.with_series` computes a function whose closed form is 0 / 0 at
  zero. Below 0.05 it is the function's power series. A comment beside each
  count of terms states the error it leaves.

## Traps

- A series' end tested by values alone passes with a far smaller range. The
  float32 derivative of `exp` at angles of 1e-4 and 1e-2 shows the loss.
- `Nx.where` passes a NaN derivative from the branch not taken unless that
  branch's argument is made safe. In `exp` both branches need it: the square
  root at zero, and the series at a great angle, where a power overflows.
- The radius of a point is the root of a rounding, about the distance to the
  origin times the root of the dtype's epsilon. A tolerance on a sphere's
  radius or `signed_distance` near zero must allow for it.
- A formula that loses its digits away from the origin passes every suite but
  the scenes of `Space.far`. A function that returns or reads a round object
  has one, in float32.
- `v * v` has parts of grade 2 whose numbers are zero, since an element sees
  no cancellation between tensors.
