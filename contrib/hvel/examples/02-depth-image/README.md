# `02-depth-image`

A camera looks at a floor, a wall and two balls. For each pixel the program
finds the first thing on its ray, draws it as a character and keeps its
distance.

```bash
dune exec contrib/hvel/examples/02-depth-image/main.exe
```

- `Line.through eye pixels` is one line for each pixel, `[15; 48; 6]`. Each
  meeting is one call for the whole image.
- `~hit` is `false` where a ray misses. The point is then a finite number that
  stands for nothing, so `depth` puts infinity there, and the least of the four
  distances is never a miss.
- A line goes both ways, and `~hit` is `true` for the wall behind a camera. The
  test `t > 0` keeps what is ahead.
- The distance is along the ray. The middle pixel sees the wall, 6.4 m ahead, at
  6.401 m, since no pixel's center is exactly in the middle of the image.
