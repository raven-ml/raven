# tolk

tolk is a port of tinygrad's compiler. `tolk` takes a sink and a target and
returns data: source, binaries, memory plans and schedules. `tolk.engine`
runs that data on rig.

## The reference

- `_tinygrad_next` at the repository root, at the commit `TINYGRAD` in
  `test/gen/generate.py` pins. Never a released tinygrad package, and no internet sources unless
  asked.
- tinygrad decides structure: which module owns a pass, the pass boundaries
  and their order, where logic lives. Keep emitted source diffable against
  tinygrad's for covered kernels.
- Numerics follow nx's documented meaning, decided in rune's lowering with a
  failing rune test. tinygrad has bugs; a value it computes is a datapoint,
  and where it computes a wrong one in the IR's own types, tolk keeps the
  correct value with a test of it.
- Each difference is an entry in `DIVERGENCES.md`, admitted only for an
  OCaml constraint, a named raven consumer, the executor's contract, a
  named workload's speed held by a fudge bench row, or correctness kept where
  tinygrad computes a wrong value or does not terminate, pinned by a test.
  Taste and unmeasured speed are not reasons.
- tolk stays at tinygrad's low-level uops: no matmul, contraction, attention
  or scan node.

## Changing it

- Prefer deletions, merges and ownership fixes to new code. A new IR, pass
  or layer needs proof that the current one cannot hold tinygrad's
  semantics.
- No special case that makes one kernel's source match. When source differs,
  look for the owner in this order: `opt/` or a late pass, the linearizer,
  the generic renderer.
- BEAM search is no answer to a performance problem.
- `.mli` and comments explain from first principles and never mention
  tinygrad. `DIVERGENCES.md` and `test/REGRESSIONS.md` do.

## Tests

- Goldens come from `uv run packages/tolk/test/gen/generate.py`, never by
  hand: each is the output of unmodified tinygrad at the pin. A failing golden
  stays failing until the compiler is fixed.
- Where tolk differs from tinygrad on purpose, `x.tolk` beside `x.golden` holds
  tolk's output and names its `DIVERGENCES.md` entries. `test/README.md` has
  its rules, `test/support/golden.mli` its format.
- `test/REGRESSIONS.md` lists the tests of tinygrad that have no counterpart in
  tolk, each with why. A test added to tinygrad is kept or gets a row there.
- A suite run by hand needs `CACHEDB=cache`. Without it, a suite walks the
  whole default disk cache and looks hung.
- A change to scheduling or the storage phase also runs the rune and jera
  suites.
