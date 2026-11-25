A .states cell draws a group of figures, which a page shows one at a time.
Each figure's alt text is its title, the text body of its display.

  $ export XDG_CACHE_HOME=$PWD/cache
  $ cat > prelude.ml <<'ML'
  > let show title =
  >   let svg =
  >     Printf.sprintf
  >       {|<svg xmlns="http://www.w3.org/2000/svg" width="120" height="40"><text x="4" y="24">%s</text></svg>|}
  >       title
  >   in
  >   Format.printf "%a@."
  >     (fun ppf () ->
  >       Format.pp_open_stag ppf
  >         (Format.String_tag ("quill.display\nimage/svg+xml\n\n" ^ svg));
  >       Format.pp_print_string ppf title;
  >       Format.pp_close_stag ppf ())
  >     ()
  > ML
  $ notebook () {
  >   printf '# Rates\n\n```ocaml {.run .states #fig-rates caption="The fit for each rate."}\n'
  >   cat prelude.ml
  >   printf '%s\n```\n' "$1"
  > }
  $ notebook 'let () = List.iter (fun lr -> show (Printf.sprintf "lr = %g" lr)) [ 0.05; 0.5; 0.85 ]' > rates.md
  $ quill2 run rates.md
  quill: rates.md: 1 cell, 3 figures

On GitHub, which shows the file, the group is its figures in order, each
titled inside the figure.

  $ grep '^!\[' rates.md | sed 's/[0-9a-f]\{32\}/HEX/'
  ![lr = 0.05](rates.figures/HEX.svg)
  ![lr = 0.5](rates.figures/HEX.svg)
  ![lr = 0.85](rates.figures/HEX.svg)
  $ for f in $(grep -o 'rates.figures/[0-9a-f]*.svg' rates.md); do grep -o '<text[^<]*' $f; done
  <text x="4" y="24">lr = 0.05
  <text x="4" y="24">lr = 0.5
  <text x="4" y="24">lr = 0.85

A figure of a group without a title, two figures with one title, and a
group of one figure or none are errors at the cell.

  $ notebook 'let () = show "lr = 1"; show ""' > untitled.md
  $ quill2 run untitled.md
  File "untitled.md", line 3, characters 0-67:
  Error: this .states cell draws a figure without a title: its display's text names the figure
  [1]
  $ notebook 'let () = show "lr = 1"; show "lr = 1"' > twice.md
  $ quill2 run twice.md
  File "twice.md", line 3, characters 0-67:
  Error: this .states cell draws two figures titled "lr = 1": a page names each by its title
  [1]
  $ notebook 'let () = show "lr = 1"' > one.md
  $ quill2 run one.md
  File "one.md", line 3, characters 0-67:
  Error: this .states cell draws one figure: a group switches between two or more
  [1]
  $ notebook 'let () = ()' > none.md
  $ quill2 run none.md
  File "none.md", line 3, characters 0-67:
  Error: this .states cell draws no figure: a group switches between two or more
  [1]
