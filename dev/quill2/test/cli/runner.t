--runner names the runner and builds nothing. nx-runner links nx, so a
notebook may declare it; its cells see nx and print its values.

  $ export XDG_CACHE_HOME=$PWD/cache
  $ cat > nx.md <<'MD'
  > ```ocaml {.run}
  > #require "nx"
  > let t = Nx.create Nx.float32 [| 2 |] [| 1.; 2. |]
  > ```
  > MD
  $ quill2 run --runner nx-runner nx.md
  quill: nx.md: 1 cell, 0 figures
  $ sed -n '/```output/,/^```$/p' nx.md
  ```output
  val t : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = float32 [2] [1, 2]
  ```
  $ quill2 check --runner nx-runner nx.md
  $ ls cache
  ls: cache: No such file or directory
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
  $ quill2 run --runner nx-runner both.md
  both.md: the runner nx-runner does not link cmarkit, which the notebook declares
  [1]
  $ cat > undeclared.md <<'MD'
  > ```ocaml {.run}
  > let t = Nx.create Nx.float32 [| 1 |] [| 1. |]
  > ```
  > MD
  $ quill2 run --runner nx-runner undeclared.md
  undeclared.md: the runner nx-runner links nx, which the notebook does not declare
  [1]
  $ cat > other.md <<'MD'
  > ```ocaml {.run}
  > #require "cmarkit"
  > ```
  > MD
  $ quill2 run --runner nx-runner other.md
  other.md: the runner nx-runner does not link cmarkit, which the notebook declares, and links nx, which it does not declare
  [1]

A runner of another protocol version, and a program that is no runner,
fail before any cell runs.

  $ cat > old-runner <<'SH'
  > #!/bin/sh
  > echo "quill-runner 0"
  > SH
  $ chmod +x old-runner
  $ quill2 run --runner ./old-runner nx.md
  nx.md: the runner ./old-runner speaks version 0 of quill's runner protocol and this quill speaks version 1: rebuild it against this quill
  [1]
  $ quill2 run --runner true nx.md
  nx.md: the runner true exited with code 0 before it was ready
  [1]
  $ nx-runner
  nx-runner is a quill runner: quill run --runner nx-runner FILE starts it.
  [2]

Without --runner, a declaration is built into a runner with dune; with no
dune on PATH, that is one error.

  $ quill=$(command -v quill2)
  $ PATH=/nonexistent "$quill" run nx.md
  nx.md: building a runner needs dune, and no dune is on PATH
  [1]

A runner that did not build leaves nothing in the cache, its lock
included.

  $ ls -A cache/quill/runners

A cache that cannot be written is one error, naming why.

  $ mkdir ro && chmod 555 ro
  $ XDG_CACHE_HOME=$PWD/ro quill2 run nx.md
  nx.md: the runner cache $TESTCASE_ROOT/ro/quill/runners: $TESTCASE_ROOT/ro/quill: Permission denied
  [1]
  $ chmod 755 ro
