# `08-fast-arm`

The arm of [`03-arm`](../03-arm/README.md) again, with its tool's place and its
Jacobian written in `Algebra` for one robot, and checked against the plain arm.

```bash
dune exec contrib/hvel/examples/08-fast-arm/main.exe
```

- `Motion.around` turns about any line, wherever it lies. The axes of this robot
  lie along y and z at rest, and its lengths are written in the program. `Algebra`
  drops a part whose coefficient is the float zero and multiplies floats before it
  calls nx, so the products by these axes run no operation.
- Three vectors `x`, `y` and `z` turn with the arm. A turn replaces two of them
  by sums with the cosine and the sine of its angle, and `z` runs along the links.
- A column of the Jacobian is the cross product of a hinge's axis and the way from
  the hinge to the tool. It is written as an outer product times
  `reverse (blade [ E 1; E 2; E 3 ])`.
- The function serves one robot, since each turn is written in the plane of its
  axis. Begin with `Motion.around`, and write such a function where a program
  computes many postures at each step.
