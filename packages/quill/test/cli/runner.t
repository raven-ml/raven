--runner names the runner and builds nothing. nx-runner links nx, so a
notebook may declare it; its cells see nx and print its values.

  $ export XDG_CACHE_HOME=$PWD/cache
  $ cat > nx.md <<'MD'
  > ```ocaml {.run}
  > #require "nx"
  > let t = Nx.create Nx.float32 [| 2 |] [| 1.; 2. |]
  > ```
  > MD
  $ quill run --runner nx-runner nx.md
  quill: nx.md: 1 cell, 0 figures
  $ sed -n '/```output/,/^```$/p' nx.md
  ```output
  val t : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = float32 [2] [1, 2]
  ```
  $ quill check --runner nx-runner nx.md
  $ test -e cache
  [1]

The runner links exactly the libraries the notebook declares: a declared
library it does not link, and a library it links that the notebook does
not declare, are errors naming them, before any cell runs.

  $ cat > both.md <<'MD'
  > ```ocaml {.run}
  > #require "nx"
  > #require "cmarkit"
  > ```
  > MD
  $ quill run --runner nx-runner both.md
  both.md: the runner nx-runner does not link cmarkit, which the notebook declares
  [1]
  $ cat > undeclared.md <<'MD'
  > ```ocaml {.run}
  > let t = Nx.create Nx.float32 [| 1 |] [| 1. |]
  > ```
  > MD
  $ quill run --runner nx-runner undeclared.md
  undeclared.md: the runner nx-runner links nx, which the notebook does not declare
  [1]
  $ cat > other.md <<'MD'
  > ```ocaml {.run}
  > #require "cmarkit"
  > ```
  > MD
  $ quill run --runner nx-runner other.md
  other.md: the runner nx-runner does not link cmarkit, which the notebook declares, and links nx, which it does not declare
  [1]

A runner of another protocol version, and a program that is no runner,
fail before any cell runs.

  $ cat > old-runner <<'SH'
  > #!/bin/sh
  > echo "quill-runner 0"
  > SH
  $ chmod +x old-runner
  $ quill run --runner ./old-runner nx.md
  nx.md: the runner ./old-runner speaks version 0 of quill's runner protocol and this quill speaks version 8: rebuild it against this quill
  [1]
  $ quill run --runner true nx.md
  nx.md: the runner true exited with code 0 before it was ready
  [1]
  $ nx-runner
  nx-runner is a quill runner: quill run --runner nx-runner FILE starts it.
  [2]

With room for the capture and one pipe, each failed start leaves enough
descriptors to read the next notebook and try its runner. The C library names
the error: musl's name is rewritten to the others'.

  $ (ulimit -n 6 && exec quill run --runner nx-runner nx.md both.md other.md) > out 2>&1
  [1]
  $ sed 's/No file descriptors available/Too many open files/' out
  nx.md: the runner nx-runner: Too many open files
  both.md: the runner nx-runner: Too many open files
  other.md: the runner nx-runner: Too many open files

Without --runner, a declaration is built into a runner with dune; with no
dune on PATH, that is one error.

  $ quill=$(command -v quill)
  $ PATH=/nonexistent "$quill" run nx.md
  nx.md: building a runner needs dune, and no dune is on PATH
  [1]

A runner that did not build leaves nothing in the cache, its lock
included.

  $ ls -A cache/quill/runners

A cache that cannot be written is one error, naming why.

  $ mkdir ro && chmod 555 ro
  $ XDG_CACHE_HOME=$PWD/ro quill run nx.md
  nx.md: the runner cache $TESTCASE_ROOT/ro/quill/runners: $TESTCASE_ROOT/ro/quill: Permission denied
  [1]
  $ chmod 755 ro

Without --runner, quill builds the runner for the declaration with dune,
against the installed libraries, and the notebook's cells run in it.

  $ export XDG_CACHE_HOME=$PWD/built
  $ cat > str.md <<'MD'
  > ```ocaml {.run}
  > #require "str"
  > let words = Str.split (Str.regexp " ") "a b"
  > ```
  > MD
  $ quill run str.md 2>&1 | sed -e 's|/runners/[0-9a-f]*$|/runners/DIGEST|' \
  >   -e 's/^  str .*/  str VERSION/'
  quill: building the runner for str, kept in $TESTCASE_ROOT/built/quill/runners/DIGEST
  quill: the runner for str links:
    str VERSION
  quill: str.md: 1 cell, 0 figures
  $ sed -n '/```output/,/^```$/p' str.md
  ```output
  val words : string list = ["a"; "b"]
  ```
