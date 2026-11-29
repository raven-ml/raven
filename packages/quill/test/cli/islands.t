An island is HTML after a captioned cell that a page runs in a sandboxed
frame. The cell's data, which Quill.data displays, is stored byte for byte
in a file beside its figures, and the island reads it.

  $ export XDG_CACHE_HOME=$PWD/cache
  $ cat > plain.md <<'MD'
  > # Islands
  > 
  > A cell, its figure, its data and its island.
  > 
  > ```ocaml {.run #box caption="A box."}
  > let svg = {|<svg width="80" height="40"><rect width="80" height="40"/></svg>|}
  > let show ppf () =
  >   Format.pp_open_stag ppf
  >     (Format.String_tag ("quill.display\nimage/svg+xml\n\n" ^ svg));
  >   Format.pp_print_string ppf "a box";
  >   Format.pp_close_stag ppf ()
  > let () = Format.printf "%a@." show ()
  > let () = Quill.data {|{ "w": 80, "tag": "</script>" }|}
  > ```
  > 
  > ```html {.island}
  > <canvas></canvas>
  > <script src="lib/draw.js"></script>
  > <script>
  > quill.ready.then(() => draw(quill.data()[0]));
  > </script>
  > ```
  > MD
  $ mkdir lib
  $ echo 'function draw(d) { document.body.dataset.w = d.w; }' > lib/draw.js
  $ quill run plain.md
  quill: plain.md: 1 cell, 1 figure
  $ grep -o '^\[data\](.*)$' plain.md | sed 's/[0-9a-f]\{32\}/HEX/'
  [data](plain.figures/HEX.json)
  $ cat plain.figures/*.json
  { "w": 80, "tag": "</script>" }
  $ quill check plain.md

The page holds the island's frame after its figure, and its policy allows
the frame's scripts, the library inlined, beside its own.

  $ quill html plain.md
  quill: wrote plain.html
  $ quill-policy plain.html
  plain.html: allows exactly its scripts (4)
  $ sed 's/draw(quill/draw( quill/' plain.html > edited.html
  $ quill-policy edited.html > /dev/null
  [1]
  $ grep -c 'srcdoc=' plain.html
  1
  $ grep -o 'function draw' plain.html
  function draw
  $ grep -o '\\u003c/script' plain.html
  \u003c/script

In a book, a chapter's island reads its files beside the chapter, on its
page and on the book's one page.

  $ mkdir -p book/chapters
  $ printf '# Book\n\n1. [Islands](chapters/plain.md)\n' > book/index.md
  $ cp -r plain.md plain.figures lib book/chapters
  $ quill html book/index.md -o site
  quill: wrote site: 3 pages
  $ quill-policy site/book.html site/chapters/plain.html
  site/book.html: allows exactly its scripts (4)
  site/chapters/plain.html: allows exactly its scripts (4)
  $ grep -c 'function draw' site/book.html site/chapters/plain.html
  site/book.html:1
  site/chapters/plain.html:1

quill check runs no island; it checks that each island's scripts resolve.

  $ mv lib/draw.js lib/gone.js
  $ quill check plain.md
  File "plain.md", line 26, characters 0-17:
  Error: lib/draw.js does not exist
  [2]
  $ mv lib/gone.js lib/draw.js

A library is inlined in the frame's script element, so it may not hold
what would end that element.

  $ mkdir end
  $ cp -r plain.figures lib end
  $ printf 'let s = "</script>";\n' > end/lib/end.js
  $ sed 's|lib/draw.js|lib/end.js|' plain.md > end/plain.md
  $ quill check end/plain.md
  File "end/plain.md", line 26, characters 0-17:
  Error: the script lib/end.js holds </script, which would end its element
  [2]

An inline handler is an error, at its line: the page's policy would not
run it.

  $ mkdir handler
  $ cp -r plain.figures lib handler
  $ sed 's|<canvas></canvas>|<canvas onclick="draw()"></canvas>|' plain.md > handler/plain.md
  $ quill check handler/plain.md
  File "handler/plain.md", line 27, characters 8-24:
  Error: onclick: an island takes no inline handler, which its page's policy never runs; add a listener in its script
  [2]

An island stands after a captioned cell that stored data and drew a
figure.

  $ cat > nodata.md <<'MD'
  > # No data
  > 
  > ```ocaml {.run caption="A box."}
  > let svg = {|<svg width="80" height="40"><rect width="80" height="40"/></svg>|}
  > let () =
  >   Format.pp_open_stag Format.std_formatter
  >     (Format.String_tag ("quill.display\nimage/svg+xml\n\n" ^ svg));
  >   Format.pp_close_stag Format.std_formatter ()
  > ```
  > 
  > ```html {.island}
  > <p>
  > ```
  > MD
  $ quill run nodata.md
  File "nodata.md", line 3, characters 0-32:
  Error: an island follows this cell, which stores no data: the island reads what Quill.data displays
  [1]
  $ cat > nofigure.md <<'MD'
  > ```ocaml {.run caption="Data alone."}
  > let () = Quill.data "[1, 2]"
  > ```
  > 
  > ```html {.island}
  > <p>
  > ```
  > MD
  $ quill run nofigure.md
  File "nofigure.md", line 1, characters 0-37:
  Error: this cell has an #id or a caption and draws no figure
  [1]
  $ cat > nocaption.md <<'MD'
  > ```ocaml {.run}
  > let () = Quill.data "[]"
  > ```
  > 
  > ```html {.island}
  > <p>
  > ```
  > MD
  $ quill check nocaption.md
  File "nocaption.md", lines 5-7, characters 0-3:
  Error: an island stands at top level, directly after a captioned cell, whose figure is its still
  [2]

Data that is not JSON fails its cell.

  $ cat > nan.md <<'MD'
  > ```ocaml {.run}
  > let () = Quill.data (string_of_float Float.nan)
  > ```
  > MD
  $ quill run nan.md
  File "nan.md", line 2 (cell 1, line 1), characters 0-47:
  Exception:
  Invalid_argument "Quill.data: this is not JSON: byte 0 is not a value".
  [1]
