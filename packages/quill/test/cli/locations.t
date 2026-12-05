Locations in what quill prints count the notebook's lines, even when they
point into another cell, and then name the cell and its own line.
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
  $ quill run types.md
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
  $ quill run values.md
  File "values.md", line 13 (cell 2, line 3), characters 0-12:
  Exception: Assert_failure ("values.md, cell 2", 2, 2).
  [1]

A location a run stores names the cell and its own line, as values do, and
so does the error of a .fails cell whose process died, which names the
cell's code. They stay true when outputs above the cell grow and when
prose is added between cells. A page shows them at the file's lines.

  $ cat > stored.md <<'MD'
  > # Stored
  > 
  > ```ocaml {.run}
  > let x = 1
  > ```
  > 
  > ```ocaml {.run}
  > let f a = let b = x in a
  > ```
  > 
  > ```ocaml {.run .fails}
  > let () = exit 1
  > ```
  > MD
  $ quill run stored.md
  quill: stored.md: 3 cells, 0 figures
  $ grep '^File' stored.md
  File "stored.md, cell 2", line 1, characters 14-15:
  File "stored.md, cell 3", line 1:
  $ quill check stored.md
  $ awk '/^```ocaml/ && ++n == 2 { print "Some prose."; print "" } { print }' \
  >   stored.md > prose.md && mv prose.md stored.md
  $ quill check stored.md
  $ sed -n '14p;25p' stored.md
  let f a = let b = x in a
  let () = exit 1
  $ quill html stored.md
  quill: wrote stored.html
  $ grep -o 'File &quot;stored.md&quot;, line [0-9]* (cell [0-9], line 1)' stored.html
  File &quot;stored.md&quot;, line 14 (cell 2, line 1)
  File &quot;stored.md&quot;, line 25 (cell 3, line 1)
