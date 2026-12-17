A toplevel that loads rig a second time, as one does when [#require]
loaded it and the directives of [dune ocaml top] [#load] it again, fails
at the second load and names the cause.

  $ cat >once.ml <<'ML'
  > #load "rig_clock.cma";;
  > #load "rig_edge.cma";;
  > #load "rig_edge_primitive.cma";;
  > #load "rig_elf.cma";;
  > #load "rig_pool.cma";;
  > #load "rig.cma";;
  > ML
  $ cat once.ml once.ml >twice.ml
  $ ocaml -noinit -I ../lib/clock -I ../lib/edge -I ../lib/edge/primitive -I ../lib/elf -I ../lib/pool -I ../lib once.ml
  $ ocaml -noinit -I ../lib/clock -I ../lib/edge -I ../lib/edge/primitive -I ../lib/elf -I ../lib/pool -I ../lib twice.ml
  Exception:
  Failure
   "rig is already loaded in this process: a toplevel loads it once, by #require or by the #load directives of dune ocaml top, not both; restart the toplevel".
  [125]

An interactive toplevel, which reads its phrases from standard input,
goes on after the failure, and the collector runs to its end.

  $ cat twice.ml - >session.ml <<'ML'
  > Gc.full_major ();;
  > ML
  $ ocaml -noinit -no-version -noprompt -I ../lib/clock -I ../lib/edge -I ../lib/edge/primitive -I ../lib/elf -I ../lib/pool -I ../lib <session.ml
  Exception:
  Failure
   "rig is already loaded in this process: a toplevel loads it once, by #require or by the #load directives of dune ocaml top, not both; restart the toplevel".
  - : unit = ()
  

A fork in that toplevel returns in the parent and in the child, though
the pool's library ran its initialiser twice.

  $ cat twice.ml - >forks.ml <<'ML'
  > #directory "+unix";;
  > #load "unix.cma";;
  > match Unix.fork () with
  > | 0 -> Unix._exit 0
  > | pid -> ignore (Unix.waitpid [] pid); print_endline "forked";;
  > ML
  $ ocaml -noinit -no-version -noprompt -I ../lib/clock -I ../lib/edge -I ../lib/edge/primitive -I ../lib/elf -I ../lib/pool -I ../lib <forks.ml
  Exception:
  Failure
   "rig is already loaded in this process: a toplevel loads it once, by #require or by the #load directives of dune ocaml top, not both; restart the toplevel".
  forked
  - : unit = ()
  
