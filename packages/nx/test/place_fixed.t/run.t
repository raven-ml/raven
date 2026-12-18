place_fixed takes a walk of fixed arrays only. One compiles to a function of
any placement; a walk that reaches positions of a parameter fails to compile.

  $ ocaml -noinit include_args.ml > include.args
  $ ocamlc_nx () { ocamlc -args include.args "$@"; }
  $ ocamlc_nx -c walk.ml

A walk of fixed arrays:

  $ ocamlc_nx -i accepted.ml > accepted.mli
  $ tr -d '\r' < accepted.mli
  val steps : Nx.host Walk.steps
  val on : 'a Nx.Placement.t -> 'b Walk.steps -> 'a Walk.steps
  val placed : Nx.Host.d Walk.steps

A walk that reaches a parameter's positions:

  $ ocamlc_nx -i positions.ml 2>&1 | grep -o 'less general'
  less general
