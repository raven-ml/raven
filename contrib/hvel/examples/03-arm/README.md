# `03-arm`

An arm has three hinges. The program finds where its tool is, how fast the tool
moves for given rates of the joints, and the rates that give a velocity.

```bash
dune exec contrib/hvel/examples/03-arm/main.exe
```

- A hinge is a `Line`, given where the arm is at rest. `Motion.around` turns
  about it, and `Motion.chain` lists the turns from the base to the tool.
- The six numbers of a line are also the twist that turns about it by one
  radian per second. `Twist.velocity` of a hinge at the tool is therefore a
  column of the Jacobian. The hinge must be where the arm holds it now, which is
  `Line.move` by the turns before it.
- `Rune.jacfwd'` differentiates the tool's place and gives the same matrix.
- After 0.1 s at the rates found, the tool has moved by the 1 cm asked for along
  x and by less than a millimetre across.
