# `04-camera-pose`

A camera takes one picture of six marks whose places in the room are known. The
program finds where the camera was.

```bash
dune exec contrib/hvel/examples/04-camera-pose/main.exe
```

- Each pixel is a ray in the camera's frame. At the right pose, each ray goes
  through its mark. `Line.closest` gives the point of the ray nearest to the
  mark, and the difference is three numbers that a solver can bring to zero.
  `Line.distance` would give one,
  whose gradient is zero where it is zero.
- The unknown of each step is a twist, six free numbers. `Motion.exp` makes a
  motion of it, and the step is added at the end of the chain, so it is in the
  camera's frame.
- `Motion.normalize` removes the rounding that chains add up over many steps.
- The first step increases the error in place while it corrects the turn. The
  error then falls to zero, up to rounding.
