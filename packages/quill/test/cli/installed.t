A runner follows the files its libraries install. Here the library probe
gains a module whose interface is installed after its archive, as a build
that installs a library file by file leaves it in between: the run in
between cannot name the module, and the run after can.

  $ export XDG_CACHE_HOME=$PWD/cache
  $ mkdir -p src lib/probe
  $ cat > lib/probe/META <<'META'
  > version = "1"
  > archive(byte) = "probe.cma"
  > META
  $ export OCAMLPATH=$PWD/lib:$OCAMLPATH
  $ echo 'let a = 1' > src/first.ml
  $ (cd src && ocamlc -a first.ml -o probe.cma)
  $ cp src/probe.cma src/first.cmi lib/probe
  $ cat > first.md <<'MD'
  > ```ocaml {.run}
  > #require "probe"
  > let () = print_int First.a
  > ```
  > MD
  $ quill run first.md 2> build.log
  quill: first.md: 1 cell, 0 figures
  $ sed -n '/```output/,/^```$/p' first.md
  ```output
  1
  ```

  $ echo 'let c = 3' > src/third.ml
  $ (cd src && ocamlc -a first.ml third.ml -o probe.cma)
  $ cp src/probe.cma lib/probe
  $ cat > third.md <<'MD'
  > ```ocaml {.run}
  > #require "probe"
  > let () = print_int Third.c
  > ```
  > MD
  $ quill run third.md
  File "third.md", line 3 (cell 1, line 2), characters 19-24:
  Error: Unbound module Third
  Modules this runner offers: First, Quill, Quill_float_text, Std_exit, Stdlib
  [1]
  $ cp src/third.cmi lib/probe
  $ quill run third.md
  quill: third.md: 1 cell, 0 figures
  $ sed -n '/```output/,/^```$/p' third.md
  ```output
  3
  ```

The dependencies glob only installed directories, those the runner's .cmt
records as absolute, whether the root its relative ones resolve against
is relative or not.

  $ cd cache/quill/runners/*/_build/default
  $ cmt=.runner_full.eobjs/byte/dune__exe__Runner_full.cmt
  $ quill-interfaces --deps $cmt . > relative
  $ quill-interfaces --deps $cmt "$PWD" > absolute
  $ diff relative absolute
  $ grep -F "$PWD" absolute
  [1]
