# `07-shelf`

An arm of seven hinges puts its tool between two boards of a shelf. The program
finds the seven angles that keep every part of the arm away from the shelf.

```bash
dune exec contrib/hvel/examples/07-shelf/main.exe
```

- The arm is 15 balls. `placed` has the motion of each hinge, and each ball
  takes the motion of the hinge that carries it. The balls overlap, so they hold
  a cylinder around each link. For balls of 7 cm it has a radius of 5.7 cm.
- The shelf is three boxes. The library has no box, and `box_distance` is its
  distance in five lines. `Point.move (Motion.inverse room_of_box)` takes a
  point to the box's own frame, where its sides are flat along the axes.
- What must be zero is a list: the twist from the goal to the tool, the angles'
  excess over their limits, and what is missing of 3 cm between a ball and a
  box. `Rune.jacfwd'` differentiates it and `Nx.solve` gives a step.
- `Rune.vmap'` solves for three starts together, and `Rune.jit'` compiles the
  step.

The first table ignores the shelf. Each start reaches the goal, and the arm goes
through a board. In the second each posture is clear of the shelf.

A posture is a place to stop, and says nothing of the way there. The last column
is the least distance when every joint turns at a constant rate from the start.
Two of the three ways go through a board, and the third can be used. A program
that found no such way would have to search for a path.
