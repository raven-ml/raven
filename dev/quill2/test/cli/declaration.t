The leading #require directives of the first cell declare the notebook's
libraries. A #require anywhere else is an error found before any cell
runs: the first cell's print never happens.

  $ export XDG_CACHE_HOME=$PWD/cache
  $ cat > late.md <<'MD'
  > ```ocaml {.run}
  > let () = print_endline "ran"
  > ```
  > 
  > ```ocaml {.run}
  > #require "nx"
  > ```
  > MD
  $ quill2 check late.md
  File "late.md", line 6, characters 0-13:
  Error: #require is not at the start of the first cell: move it to the first cell, before any other phrase
  [2]

So is a #require after another phrase of the first cell, and one whose
argument is not a findlib name in a string. As in any OCaml script, a
directive after a definition follows [;;].

  $ cat > after.md <<'MD'
  > ```ocaml {.run}
  > #require "nx"
  > let x = 1;;
  > #require "cmarkit"
  > #require nx
  > ```
  > MD
  $ quill2 run after.md
  File "after.md", line 4, characters 0-18:
  Error: #require is not at the start of the first cell: move it to the first cell, before any other phrase
  File "after.md", line 5, characters 0-11:
  Error: #require takes one findlib name in a string, as in #require "nx"
  [2]
