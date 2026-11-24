A phrase that raised ran: the types it fixed stay fixed. Here the second
cell gives the weak type of r the type float list before it raises, so
the third cell cannot read r at type string.

  $ cat > weak.md <<'MD'
  > ```ocaml {.run}
  > let r = ref []
  > ```
  > 
  > ```ocaml {.run .fails}
  > let () = r := [ 1.5 ]; failwith "boom"
  > ```
  > 
  > ```ocaml {.run}
  > let n = String.length (List.hd !r : string)
  > ```
  > MD
  $ quill2 run weak.md
  File "weak.md", line 10 (cell 3, line 1), characters 23-33:
  Error: This expression has type float but an expression was expected of type
           string
  [1]

A phrase that does not type never ran: the types it fixed while typing
are undone. Here the second cell's typing fixes r's type to float list,
then fails, so the third cell may still give r another type.

  $ cat > undone.md <<'MD'
  > ```ocaml {.run}
  > let r = ref []
  > ```
  > 
  > ```ocaml {.run .fails}
  > let () = r := [ 1.5 ]; print_int "a"
  > ```
  > 
  > ```ocaml {.run}
  > let () = r := [ "s" ]
  > ```
  > MD
  $ quill2 run undone.md
  quill: undone.md: 3 cells, 0 figures
