# todo

- rig, rune, talon, jera: make the tests that time out on slow opam CI hosts
  fast at their cause (rig's two-domain tests, rune's narrow floats, dirichlet
  and attention laws, talon's `Query.run` batches, jera's quasi-Newton
  tolerances).

## next

- rune: cut eager per-op cost (norn 0.64 µs an equation, jera ~30 ms an eager
  solve).
- tolk: stop the register budget overcharging contractions 2.5-4x.
- tolk: decide which kernels get lanes: LLVM's vectorizer, not tolk, gives
  gammainccinv f16 its 2-4x today, and upcasting every such kernel makes
  binomial's first call 33 s.
- nx: give Prog a bounded loop, so fixed-round kernels (samplers,
  gammainccinv's Halley steps) shrink by their round count. After the lanes
  decision, if the big kernels are still the slowest.
- tolk: replace our C renderer in Tolk with LLVM IR, which can be compiled both by
  loading `libLLVM`, or with `clang -x ir`.
- nx: a kernel over more than `max_operands` arrays frees its tables in a
  finalizer, with every domain waiting, when a device is lost mid-call; have
  the door answer a loss as a code so each caller frees them first (changes
  `nx_read` and `nx_read_each` for every kernel).
- dune: report that `-p` keeps a masked directory's `dynamic_include` while
  dropping the rules that write it (draft in
  `_plans/beta1-release/dune-dynamic-include-mask.md`).
