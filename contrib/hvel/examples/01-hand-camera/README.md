# `01-hand-camera`

A camera on a robot's hand sees a part. The program finds the part's place in
the room and the move that brings the hand in front of it.

```bash
dune exec contrib/hvel/examples/01-hand-camera/main.exe
```

- `Motion.chain` takes the motions in the order of their names:
  `room_of_hand`, `hand_of_camera`, `camera_of_part`. The chain is
  `room_of_part`, whose `Motion.translation` is the part's place.
- The second line is the same three motions with two exchanged. It is 15 cm
  from the part, and nothing in the numbers says so. The names in the program
  do.
- `Motion.inverse room_of_hand` is `hand_of_room`. Before `room_of_next` in a
  chain it gives `hand_of_next`, the same pose seen from the hand. The hand's z
  axis points down, so a move down of 32 cm is positive there.
- `Motion.interpolate` turns and slides along one line, so the hand's place at
  half of the way lies beside the segment between the two ends.
