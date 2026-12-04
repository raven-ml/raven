A notebook that declares no library runs in quill itself, which builds
nothing.

  $ export XDG_CACHE_HOME=$PWD/cache
  $ cat > plain.md <<'MD'
  > # Plain
  > 
  > ```ocaml {.run}
  > let x = 1 + 2
  > let () = print_int x
  > ```
  > MD
  $ quill run plain.md
  quill: plain.md: 1 cell, 0 figures
  $ cat plain.md
  # Plain
  
  ```ocaml {.run}
  let x = 1 + 2
  let () = print_int x
  ```
  
  ```output
  val x : int = 3
  3
  ```
  
  <!-- quill aaf484ca35359c1f56636486d0fcf400 -->
  $ test -e cache
  [1]

The writer's lock file, .plain.md.lock, is gone once the run wrote.

  $ test -e .plain.md.lock
  [1]

check passes after a run, and fails after an edit to a cell.

  $ quill check plain.md
  $ sed -i.bak 's/1 + 2/1 + 3/' plain.md
  $ quill check plain.md
  --- plain.md:3 (stored)
  +++ plain.md:3 (this run)
  -val x : int = 3
  -3
  +val x : int = 4
  +4
  [1]

A cell that fails unexpectedly stops the run with exit code 1, and the
notebook is not written.

  $ cat > fail.md <<'MD'
  > ```ocaml {.run}
  > let y = 1 + "a"
  > ```
  > MD
  $ quill run fail.md
  File "fail.md", line 2 (cell 1, line 1), characters 12-15:
  Error: This constant has type string but an expression was expected of type
           int
  [1]
  $ cat fail.md
  ```ocaml {.run}
  let y = 1 + "a"
  ```

A .fails cell must fail. Its error is stored, located relative to the cell.

  $ cat > fails.md <<'MD'
  > ```ocaml {.run .fails}
  > let y = 1 + "a"
  > ```
  > MD
  $ quill run fails.md
  quill: fails.md: 1 cell, 0 figures
  $ sed -n '/```error/,/^```$/p' fails.md
  ```error
  Line 1, characters 12-15:
  Error: This constant has type string but an expression was expected of type
           int
  ```
  $ sed -i.bak 's/"a"/2/' fails.md
  $ quill run fails.md
  File "fails.md", line 1, characters 0-22:
  Error: this .fails cell succeeded
  [1]

A refused directive fails its cell.

  $ cat > load.md <<'MD'
  > ```ocaml {.run}
  > #load "unix.cma"
  > ```
  > MD
  $ quill run load.md
  File "load.md", line 2 (cell 1, line 1), characters 0-16:
  Error: #load is not available: a cell sees exactly what the runner links.
  [1]

A malformed notebook exits 2, and so does a malformed command line.

  $ printf '```ocaml {.run .bogus}\n1\n```\n' > bad.md
  $ quill run bad.md
  File "bad.md", line 1, characters 3-22:
  Error: unknown attribute .bogus: a cell takes .run, .hide, .fails, .states, #id and caption="…"
  [2]
  $ quill run --bogus plain.md 2>&1 | head -1
  Usage: quill run [--help] [--rebuild] [--runner=EXE] [OPTION]… FILE…
  $ quill run --bogus plain.md > /dev/null 2>&1
  [2]
  $ quill run --rebuild --runner nx-runner plain.md 2>&1 | tail -1
  quill: --rebuild builds a runner and --runner names one: give one of them

A notebook that quill's beta format wrote is refused before any cell
runs, so that its old outputs never stay behind as the author's text.

  $ cat > beta.md <<'MD'
  > <!-- quill:cell id="c_1" -->
  > ```ocaml {.run}
  > let () = print_endline "ran"
  > ```
  > <!-- quill:output -->
  > <!-- out:stdout -->
  > ran
  > <!-- /quill:output -->
  > MD
  $ cp beta.md before.md
  $ quill run beta.md
  File "beta.md", line 1, characters 0-28:
  Error: this is a marker of quill's beta format; see CHANGES.md under Quill for its replacement
  File "beta.md", line 5, characters 0-21:
  Error: this is a marker of quill's beta format; see CHANGES.md under Quill for its replacement
  File "beta.md", line 6, characters 0-19:
  Error: this is a marker of quill's beta format; see CHANGES.md under Quill for its replacement
  File "beta.md", line 8, characters 0-22:
  Error: this is a marker of quill's beta format; see CHANGES.md under Quill for its replacement
  [2]
  $ cmp beta.md before.md
