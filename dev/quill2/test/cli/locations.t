Locations in what quill prints and stores count the notebook's lines, even
when they point into another cell, and then name the cell and its own line.
Values name the cell and count its own lines, so they do not change when
text above the cell moves.

  $ cat > types.md <<'MD'
  > # Types
  > 
  > ```ocaml {.run}
  > type t = A
  > ```
  > 
  > ```ocaml {.run}
  > let a = A
  > ```
  > 
  > ```ocaml {.run}
  > type t = B
  > ```
  > 
  > Some prose.
  > 
  > ```ocaml {.run}
  > let f (x : t) = x
  > let _ = f a
  > ```
  > MD
  $ quill2 run types.md
  File "types.md", line 19 (cell 4, line 2), characters 10-11:
  Error: The value a has type t/2 but an expression was expected of type t
         File "types.md", line 12 (cell 3, line 1), characters 0-10:
           Definition of type t
         File "types.md", line 4 (cell 1, line 1), characters 0-10:
           Definition of type t/2
  [1]

  $ cat > values.md <<'MD'
  > # Values
  > 
  > Some prose.
  > 
  > ```ocaml {.run}
  > let () = print_endline __FILE__
  > let () = print_int __LINE__
  > ```
  > 
  > ```ocaml {.run}
  > let f x =
  >   assert (x > 0)
  > let () = f 0
  > ```
  > MD
  $ quill2 run values.md
  File "values.md", line 13 (cell 2, line 3), characters 0-12:
  Exception: Assert_failure ("values.md, cell 2", 2, 2).
  [1]
