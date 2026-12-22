# Hvel Examples

Each example is a program that runs with the test suite, and
`main.expected` holds what it prints. The first six each solve one of the
problems of [the guide](../doc/index.md) at a larger size. The seventh puts them
together, and the last writes an arm out for one robot.

| Example | Shows |
|---|---|
| [`01-hand-camera`](./01-hand-camera/) | A chain of motions from a camera on a robot's hand to the room, and back |
| [`02-depth-image`](./02-depth-image/) | Rays that meet planes and spheres, and the ones that miss |
| [`03-arm`](./03-arm/) | An arm of hinges, its tool's velocity and the rates that give one |
| [`04-camera-pose`](./04-camera-pose/) | A camera's pose from one picture, by steps on twists |
| [`05-bin`](./05-bin/) | One cloud of points at many poses, against many planes |
| [`06-mirrors`](./06-mirrors/) | A formula the library lacks, written with `Algebra` |
| [`07-shelf`](./07-shelf/) | An arm that reaches into a shelf without touching it |
| [`08-fast-arm`](./08-fast-arm/) | The arm of `03-arm` in `Algebra`, with fewer operations |

Run one from the repository's root:

```bash
dune exec contrib/hvel/examples/01-hand-camera/main.exe
```

The programs compute in float32. Each digit they print is the same in float64.
