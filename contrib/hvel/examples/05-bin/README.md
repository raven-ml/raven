# `05-bin`

Four parts have one shape, a cloud of 128 points, and each has its own pose. The
program finds which of them stick through a side of the bin.

```bash
dune exec contrib/hvel/examples/05-bin/main.exe
```

- The four motions have shape `[4; 8]` and the points `[128; 3]`. The last axis
  of one batch meets that of the other, so 4 would meet 128 and the call would
  raise.
  `Nx.unsqueeze ~axes:[ 1 ]` makes the motions `[4; 1; 8]`, one for each part and
  all of its points.
- The planes are `[5; 4]`, so the points become `[4; 128; 1; 3]` in the same
  way.
- With as many motions as points, the call would not raise. It would move point
  `i` by motion `i`.
