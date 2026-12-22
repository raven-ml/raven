# `06-mirrors`

Two mirrors send a laser beam to a screen. No function of the library mirrors a
line, and `Algebra` writes one.

```bash
dune exec contrib/hvel/examples/06-mirrors/main.exe
```

- `-sandwich (of_plane mirror) (of_line beam)` is the image of the beam in the
  mirror. The minus sign keeps the image along the mirrored direction, which is
  the path of the light. `to_line` writes it back to six numbers.
- The beam leaves the upper mirror towards the screen, so `~hit` is enough. A
  mirror that sent it away would need the test of a ray, since the line of the
  beam goes through the screen behind it too.
- The upper mirror turns by 0.01 radian and the spot falls by 6 cm at 3 m, which
  is twice the angle.
