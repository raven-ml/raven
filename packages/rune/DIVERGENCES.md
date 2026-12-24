# Divergences

rune follows JAX for what its transformations mean and tinygrad, through
tolk, for how it lowers nx's operations. This file lists where it departs
from either: each entry names the code (file and function), what differs
and why, and the test that pins it. A reference is cited by file and line at
the version its section pins; raven code by file and function, never by line.
An entry goes when its reason goes, and its number is not reused.

A test is named by its module's suite (`packages/rune/test/test_<module>.ml`)
and its path in it.

## Transformations

The reference is JAX's `jax.lax` and `jax.vmap` at `jax-v0.12.0.1`
(`dc4af684446e`), its files under `jax/_src/`.

### T1. A switch index out of range raises

- **Reference:** `lax/control_flow/conditionals.py:70,132` (`switch`: the
  index clamped into `0 .. n-1`).
- **Raven:** `program.ml` (`default`, its `Switch` case); `compile.ml`
  (`switch`); `vmap.ml` (`switch_apart`).
- **Differs:** an index outside `0 .. n-1` raises `Invalid_argument` at the
  call, under a `jit` as the call's check (at the call on the host, at the
  next wait on its set elsewhere), naming the lane under a map.
- **Reason:** a clamped index takes the first or last branch with no error.
- **Pinned by:** `Switch › an index out of range raises`.

### T2. An iterate is bounded and differentiates in reverse

- **Reference:** `lax/control_flow/loops.py:1663` (`while_loop`, any number of
  steps), `:2131` (`_while_transpose_error`: no reverse derivative), `:2671`
  (`fori_loop`: a loop differentiated in reverse is a `scan` of fixed
  length).
- **Raven:** `rune.ml` (`iterate_named`); `trace.ml` (`scan_parts`);
  `program.ml` (`scan`); `compile.ml` (`loop`).
- **Differs:** an iterate takes a `max` and raises when `until` still fails
  after `max` steps. Reverse mode splits it into a known iterate, which stacks
  each step's residuals, and a linear scan over those rows. Where the loop
  runs at the call and reads no other transformation's value, the stacks hold
  the steps taken; inside a traced function, a map or forward mode, they hold
  `max` rows and the scan runs the steps taken, so a capture receives a zero
  cotangent from the rows not taken. `linear_transpose`
  transposes an iterate whose stop reads nothing computed from the argument.
- **Reason:** a solver's loop gets its gradient without a fixed trip count.
  Inside a traced function, a map or forward mode, every shape is fixed
  before the steps are known, so the stack needs a bound, and `max` is that
  bound.
- **Pinned by:** `Iterate › derivatives › iterate's derivatives are its
  loop's`, `› the steps taken`, `› linear_transpose over an iterate`,
  `Iterate › derivatives › reverse mode keeps the steps taken`.

### T3. Lanes that part are held

- **Reference:** under `vmap`, a `lax.switch` whose index has lanes runs every
  branch over every lane and selects (`lax/control_flow/conditionals.py:461`,
  `_cond_batching_rule`). A `lax.while_loop` whose test has lanes runs the
  body over every lane until the last stops, selecting each stopped lane's
  carry: its documentation is silent there, and its batching rule
  (`lax/control_flow/loops.py:1860`, `_while_loop_batching_rule`) does
  this.
- **Raven:** `vmap.ml` (`donors`, `lend`, `switch_apart`, `apart`,
  `masked_scan`).
- **Differs:** a branch no lane takes runs nothing. A lane that did not take a
  branch, or has stopped, is held: it computes at its donor, the first lane
  that runs, on the donor's values detached, its own discarded. Its checks
  pass, its additions to a total are dropped, and its `lane_index` is its
  donor's.
- **Reason:** `switch` promises that a branch not taken computes nothing: no
  code runs at a point no lane reached, so a held lane's checks, totals and
  values never see its untaken inputs. A shared capture still receives a held
  lane's zero cotangent times its donor's partial derivative, which is NaN
  where that partial is infinite.
- **Pinned by:** `Switch › the untaken branch computes nothing`, `› a lane
  computes only its branch`, `Iterate › maps › a stopped lane computes its
  donor's step`, `› a stopped lane keeps a non-finite carry`.

### T4. A compiled call keys on the maps its trace asked about

- **Reference:** `jax.jit`'s tracing cache keys on the whole axis
  environment, the name and size of every enclosing named map
  (`core.py:1427`, `axis_env_state`, `include_in_jit_key=True`), and
  `lax.axis_size` raises for a name no map binds (`lax/parallel.py:844`).
- **Raven:** `jit.ml` (`find`, `current`); `trace.ml` (`trace_in`, its `Bound`
  answer; `claims`); `rune.ml` (`lane_count`).
- **Differs:** a key holds, for each name the trace passed to `lanes`,
  `lane_index` or `lane_count`, the lanes of the map of that name around the
  call, or that none is. A map the trace never asked about does not retrace
  it. `lane_count` answers `None` where no map of the name is around.
- **Reason:** a function under a named map it never reads compiles once, and
  code that acts only inside a map, such as a custom rule's tangent map that
  gathers the lanes, asks without raising.
- **Pinned by:** `Jit › Keys › a call retraces iff its shape and its
  trace's answers are new`, `› a caught raise outside the map is keyed`,
  `Vmap › lane_count › is Some n inside the map of n lanes, None outside`.

### T5. A switch outside every construct differentiates its taken branch

- **Reference:** `lax/control_flow/conditionals.py:142` (`_switch_internal`:
  a concrete index picks its branch only under `disable_jit`; otherwise every
  branch is staged), `:595` (`_cond_jvp`: each branch derived with
  `instantiate=out_nz`, a zero tangent where another branch has one), `:963`
  (`_transpose_jaxpr_fancy`: `instantiate_zeros` for an operand the taken
  branch gives no cotangent).
- **Raven:** `jvp.ml` (`answer`, its `Switch` case; `switch`); `linear.ml`
  (`switch_rule`).
- **Differs:** outside every construct `switch` reads its index, and a
  differentiation applies the taken branch alone, as if written inline: an
  array that branch gives no derivative receives none. Where the index is
  traced, under `jit`, in a loop's step or a `remat`, a switch's derivative
  is the switch of its branches' derivatives with zeros as JAX's, so `jit f`
  may differ from `f` in a zero's sign, and be NaN where `f` gives a number.
- **Reason:** an eager switch reads its index to run one branch, and the
  derivative of the branch that ran is that of the code that ran. A traced
  index leaves the path to run time, so every branch's derivative is staged,
  as JAX stages it.
- **Pinned by:** `Switch › a traced switch fills a missing derivative with a
  zero`.

## Lowering

rune lowers each nx kernel operation to tolk's UOps (`lower*.ml`). Where
tinygrad's `Tensor` builds the same operation, the lowering builds tinygrad's
decomposition if it computes what nx states. This section lists every place
where it builds something else, or builds what tinygrad has no source for.

An entry is admitted for one of five reasons only:

- **(a) an OCaml constraint;**
- **(b) nx's stated meaning:** the operation's contract in `Nx_kernel`
  (`packages/nx/lib/kernel/nx_kernel.mli`, `prog.mli`), which nx's eager
  kernels compute;
- **(c) the engine's contract:** rig's submission protocol;
- **(d) measured speed:** of a named raven workload, pinned by a bench row on
  fudge whose baseline would catch the regression;
- **(e) a promise `rune.mli` states from a reference it cites,** pinned by
  its test.

A part of an entry whose reason is missing says "Reason: none" until it is
measured, withdrawn or redesigned.

Each entry also gives the reference (tinygrad `57f9e9e89cd0`, the commit
tolk follows, its files under `tinygrad/`; or none), nx's meaning, the
agreement class (exact, bit for bit as `rune.mli` defines it; an ulp bound; a
rounded sum; a stated bound) and its reason. A rounded sum's bound is
`lower_reduce.mli`'s; a matrix routine's is `lower_linalg.mli`'s.

### A1. Narrow floats compute at float32

- **Reference:** `mixin/elementwise.py`, each operation at the operands' dtype.
- **Raven:** `lower_arith.ml` (`narrow`, `decode`, `encode`, `narrowed`).
- **Differs:** an operation or comparison on `float16`, `bfloat16`, an 8-bit
  float or `float4_e2m1fn` widens its operands exactly to `float32`, computes,
  and narrows the result once, to nearest with ties to even; fma differs
  (A27). A renderer's
  half-precision intrinsics never apply. `float16` and `bfloat16` convert by
  tolk's casts, as tinygrad's do; a NaN they give is a NaN of unspecified sign
  and payload, quiet where its operand is, as nx's NaN rule allows. The rule
  departs from IEEE 754-2019 §6.2.1 as LLVM's semantics of NaN values
  (LangRef, "Behavior of Floating-Point NaN values") and Rust's (RFC 3514) do:
  no operation reads an exception flag, so a signalling NaN computes as a
  quiet one. tolk holds
  the 8- and 4-bit floats as bytes, which rune decodes and encodes by integer
  formulas on their bits.
- **nx:** `prog.mli`, Results: floats narrower than `float32` compute in
  `float32` and round once to their dtype. `dtype.mli`, Stores: the NaN rule.
- **Class:** as the operation's: exact for every real kind.
- **Reason:** (b).
- **Pinned by:** `Lower_arith › exact unary kinds give eager's bits`, `› exact
  kinds of two and three operands give eager's bits`, `› 16-bit
  casts › *` and `Lower_real › kinds › * of every narrow float gives eager's
  bits` on the host and `Jit_gpu › 16-bit casts › *` and `Jit_gpu › kinds ›
  * of every narrow float gives eager's bits` on a GPU (every code and every
  tie, the targets' casts against eager's bits).

### A2. Integer arithmetic wraps

- **Reference:** `mixin/elementwise.py:78,88,107,129,552` (`neg`, `add`,
  `sub`, `mul`, `pow`).
- **Raven:** `lower_arith.ml` (`lift`, `store`, `int_unary`, `int_pow`,
  `int_binary`).
- **Differs:** signed `Neg`, `Abs`, `Add`, `Sub`, `Mul`, `Fma` and integer
  `Pow` compute on the unsigned bit pattern: `uint32` for widths below 32
  bits, the unsigned type of the width otherwise. tinygrad computes in the
  signed type, whose overflow C leaves undefined, and so does its `Pow` where
  it multiplies out a constant exponent (`uop/symbolic.py:16`,
  `simplify_pow`). An integer `Pow` is tolk's `Pow` of the unsigned patterns,
  which squares over the exponent's bits
  (`codegen/decomp/transcendental.py:266`, `xpow_int`), and a negative
  exponent's 0, 1 or -1 is selected on the signed values; tinygrad's `pow`
  refuses a negative constant exponent of an integer
  (`mixin/elementwise.py:568`).
- **nx:** `prog.mli`, `binary`: integers wrap; `Pow` of a negative exponent is
  0, but 1 for a base of 1 and `±1` for a base of -1.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_arith › exact unary kinds give eager's bits`, `› exact
  kinds of two and three operands give eager's bits`, `› powers by
  constants give eager's bits`.

### A3. Integer reciprocal

- **Reference:** `mixin/elementwise.py:464` (`reciprocal`).
- **Raven:** `lower_arith.ml` (`int_unary`, its `Recip` case).
- **Differs:** on integers, `x` at 1 and -1, 0 elsewhere and at 0. tinygrad's
  reciprocal is a float operation (`uop/ops.py:155`).
- **nx:** `prog.mli`, `Recip`.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_arith › exact unary kinds give eager's bits`.

### A4. Absolute value

- **Reference:** `mixin/elementwise.py:914` (`x * sign x`).
- **Raven:** `lower_bits.ml` (`magnitude`), through `lower_real.ml`
  (`unary`); `lower_arith.ml` (`int_unary`).
- **Differs:** a float's sign bit is cleared, so `abs (-0.)` is `0.` and a
  NaN keeps its payload; tinygrad's product gives `-0.` at `-0.`. A signed
  integer is negated modularly (A2).
- **nx:** `prog.mli`, Results: `Abs` sets a NaN's sign bit as a number's, its
  payload kept.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › exact › abs`, `Lower_arith › exact unary kinds
  give eager's bits`.

### A5. Sign of NaN

- **Reference:** `mixin/elementwise.py:904` (`sign`).
- **Raven:** `lower_real.ml` (`sign`).
- **Differs:** `sign nan` is NaN; tinygrad gives 1.
- **nx:** `prog.mli`, `Sign`: NaN for a NaN.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › exact › sign`.

### A6. Rounding half away from zero

- **Reference:** `mixin/elementwise.py:893` (`round`, half to even).
- **Raven:** `lower_real.ml` (`round`).
- **Differs:** a half rounds away from zero, decided on the exact rest
  `x - trunc x`.
- **nx:** `prog.mli`, `Round`.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › exact › round`.

### A7. Exponentials by nx's sequence

- **Reference:** `mixin/elementwise.py:515` (`exp2 (x * 1/ln 2)`), over
  `Ops.EXP2`, the target's or `codegen/decomp/transcendental.py`'s; none for
  `expm1`.
- **Raven:** `lower_real.ml` (`nearest`, `exp_reduce`, `exp`, `exp_near`,
  `exp2`, `expm1`).
- **Differs:** rounding the product `x log2 e` costs up to about `|x|` ulps,
  and a target's `exp2` differs from nx's. The lowering builds
  `nx_kinds_real.h`'s `nx_exp`, `nx_exp2` and `nx_expm1` operation for
  operation: `x = k ln 2 + r` by a shifter and `ln 2` in two parts, nx's
  polynomial for `expm1 r`, `2^k` applied by two exact products, the
  argument clamped where the result saturates. `expm1` sums
  `(1 - 2^-k) + r + r^2 Q(r)` exactly but for its last rounding and is `x`
  below `2^-25` or `2^-54`.
- **nx:** `nx_kinds_real.h` (`nx_exp`, `nx_exp_near`, `nx_exp2`,
  `nx_expm1`).
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › kinds › exp gives eager's bits`, `› exp of
  every narrow float gives eager's bits`, `› exp of a constant gives eager's
  bits`, the same for `exp2` and `expm1`, on the host; `Jit_gpu › kinds ›
  *` on a GPU.

### A8. Sine, cosine and tangent by nx's sequence

- **Reference:** `mixin/elementwise.py:504,924` (`cos` as `sin (pi/2 - x)`,
  `tan` as `sin / cos`), over `Ops.SIN`, the target's sine or
  `codegen/decomp/transcendental.py`'s where it has none.
- **Raven:** `lower_real.ml` (`rem_cw`, `rem_big32`, `rem_big64`, `rem`,
  `sin_kernel`, `cos_kernel`, `sin`, `cos`, `tan`).
- **Differs:** the lowering builds `nx_kinds.h`'s `nx_sin`, `nx_cos` and
  `nx_tan` operation for operation: Cody and Waite's reduction by `pi/2`
  below `2^15` (`float32`) or `2^28` (`float64`), Payne and Hanek's from
  there by a window of nx's 2/pi table, nx's sine and cosine polynomials
  with their tails, and nx's pair division for the tangent. The C's branch
  past the switch is a selection: both reductions compute, Payne and Hanek's
  reading the switch's exponent on the lanes below it. tinygrad's `cos`
  rounds `pi/2 - x` first and is 0 at `f32(pi/2)`, where it is `-4.4e-8`,
  and a target's own `sin` differs from nx's in the last bit: NVIDIA's in
  8.6% of uniform `float64` bit patterns.
- **nx:** `nx_kinds_real.h` (`nx_sin`, `nx_cos`, `nx_tan`), `nx_kinds.h`
  (`nx_rem_pio2_cw_*`, `nx_rem_pio2_big_*`).
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › kinds › sin gives eager's bits`, `› sin of
  every narrow float gives eager's bits`, `› sin of a constant gives eager's
  bits`, the same for `cos` and `tan`, on the host; `Jit_gpu › kinds › *` on
  a GPU.

### A10. Arcsine and arccosine by nx's sequence

- **Reference:** `mixin/elementwise.py:934,947` (Abramowitz-Stegun 4.4.46,
  `acos = pi/2 - asin`).
- **Raven:** `lower_real.ml` (`asin_reduce`, `asin`, `acos`).
- **Differs:** tinygrad's polynomial is float32-grade, has no relative accuracy
  near 0, and `pi/2 - asin` cancels near 1. The lowering builds
  `nx_kinds_real.h`'s `nx_asin` and `nx_acos` operation for operation:
  `asin s = s + s^3 B(s^2)` up to 1/2, past it `pi/2 - 2 asin s` with
  `s = sqrt ((1 - |x|) / 2)` and its rounding kept; `acos` sums the same
  terms with `pi/2` or `pi` in two parts.
- **nx:** `nx_kinds_real.h` (`nx_asin_reduce`, `nx_asin`, `nx_acos`).
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › kinds › asin gives eager's bits`, `› asin of
  every narrow float gives eager's bits`, `› asin of a constant gives
  eager's bits`, the same for `acos`, on the host; `Jit_gpu › kinds › *` on
  a GPU.

### A11. Arctangent by nx's sequence

- **Reference:** `mixin/elementwise.py:957` (`asin (x / sqrt (1 + x^2))`).
- **Raven:** `lower_real.ml` (`atan_k32`, `atan_k64`, `atan_pos`, `atan`).
- **Differs:** `x^2` overflows past `1.8e19` in `float32`, where tinygrad's
  arctangent is 0. The lowering builds `nx_kinds.h`'s `nx_atan_f32` and
  `nx_atan_f64` operation for operation: at `float32` nx's polynomial of
  `min (|x|, 1/|x|)`, `pi/2` in two parts less it past 1; at `float64`
  `atan c + atan ((a - c) / (1 + c a))` for `c` the nearest of 0, 1/2, 1,
  3/2 and infinity, as a pair.
- **nx:** `nx_kinds.h` (`nx_atan_kernel_*`, `nx_atan_pos_f64`, `nx_atan_*`).
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › kinds › atan gives eager's bits`, `› atan of
  every narrow float gives eager's bits`, `› atan of a constant gives
  eager's bits`, on the host; `Jit_gpu › kinds › *` on a GPU.

### A12. Two-argument arctangent by nx's sequence

- **Reference:** none.
- **Raven:** `lower_real.ml` (`atan2`).
- **Differs:** the lowering builds `nx_kinds.h`'s `nx_atan2_f32` and
  `nx_atan2_f64` operation for operation: A11's arctangent of the smaller
  magnitude over the larger, added to or subtracted from 0, `pi/2` or `pi`
  as a pair by quadrant, `y`'s sign, and C's values for both zeros and both
  infinities; at `float64` the quotient's rounding error passes to the
  arctangent as a tail, and operands below `2^-960` are scaled first.
- **nx:** `nx_kinds.h` (`nx_atan2_*`).
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › kinds › atan2 gives eager's bits`, `› atan2
  of every narrow float gives eager's bits`, `› atan2 of a constant gives
  eager's bits`, on the host; `Jit_gpu › kinds › *` on a GPU.

### A13. Hyperbolic functions

- **Reference:** `mixin/elementwise.py:1037,1049` (`(e^x -+ e^-x) / 2`), `:760`
  (`2 sigmoid (2x) - 1`).
- **Raven:** `lower_real.ml` (`hyp_reduce`, `sinh`, `cosh`, `tanh`).
- **Differs:** `sinh` and `tanh` cancel near 0 (`tanh` is 0 below about
  `6e-8`), and `sinh` and `cosh` overflow for `x` in `(88.72, 89.42]` in
  `float32`. The lowering builds `nx_kinds_real.h`'s `nx_sinh`, `nx_cosh`
  and `nx_tanh` operation for operation: for `|x| = k ln 2 + r`,
  `sinh = 2^(k-1) (em + (em + 1 - 2^-2k) / w)` and
  `cosh = 2^(k-1) (w + 2^-2k / w)`, `em = expm1 r` and `w = 1 + em` as
  pairs, which cancel nowhere and overflow only with the result; `tanh` is
  nx's polynomial below `0.625` and `1 - 2 / (e^2|x| + 1)` with its
  roundings kept as tails above, `|x|` held at `9.5` or `19.5`.
- **nx:** `nx_kinds_real.h` (`nx_sinh`, `nx_cosh`, `nx_tanh`).
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › kinds › sinh gives eager's bits`, `› sinh of
  every narrow float gives eager's bits`, `› sinh of a constant gives
  eager's bits`, the same for `cosh` and `tanh`, on the host; `Jit_gpu ›
  kinds › *` on a GPU.

### A14. Error function

- **Reference:** `mixin/elementwise.py:1061` (Abramowitz-Stegun 7.1.26).
- **Raven:** `lower_real.ml` (`erf32`, `erf_near64`, `erf_far64`, `erf`).
- **Differs:** tinygrad's approximation has an absolute error of `1.5e-7` and
  no relative accuracy near 0. The lowering builds `nx_kinds.h`'s
  `nx_erf_f32` and `nx_erf_f64` operation for operation, a polynomial per
  range: at `float32`, one in `x^2` below 1 and one in `|x| - 2.5` to 4; at
  `float64`, two up to 2.5, then `1 - e^(G(a) - a^2)` by A7's `exp_near`,
  `a` held at 5.95, where `erf` rounds to 1.
- **nx:** `nx_kinds.h` (`nx_erf_f32`, `nx_erf_near_f64`, `nx_erf_far_f64`,
  `nx_erf_f64`).
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › kinds › erf gives eager's bits`, `› erf of
  every narrow float gives eager's bits`, `› erf of a constant gives eager's
  bits`, on the host; `Jit_gpu › kinds › *` on a GPU.

### A15. True division

- **Reference:** `mixin/elementwise.py:233` (`a * (1/b)`).
- **Raven:** `lower_real.ml` (`( /: )`, through `binary`).
- **Differs:** one rounding: `Ops.FDIV`, which tolk renders as `a / b`.
  tinygrad multiplies by the reciprocal, two roundings.
- **nx:** `prog.mli`, `Fdiv`: the IEEE 754 quotient.
- **Class:** exact where the target's division is correctly rounded.
- **Reason:** (b).
- **Pinned by:** `Lower_real › exact › fdiv`.

### A17. Exact float remainder

- **Reference:** `mixin/elementwise.py:220` (`x - trunc (x * (1/y)) * y`).
- **Raven:** `lower_real.ml` (`fmod`).
- **Differs:** tinygrad's composition rounds three times and fails for
  `|x/y| >= 2^24`. The lowering computes C's exact `fmod` on the significands
  as integers: `(mx 2^d) mod my`, `d` the exponent difference, reduced 40 bits
  of `d` at a time in `float32` (7 steps) and 11 in `float64` (186 steps), each
  shifted remainder in 64 bits, then scaled by `y`'s exponent in two exact
  steps. The steps are unrolled.
- **nx:** `prog.mli`, `Mod`: `fmod` on floats.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › exact › mod`, `Lower_real › kinds › mod
  gives eager's bits`, `› mod of every narrow float gives eager's bits`,
  `› mod of a constant gives eager's bits` on the host; `Jit_gpu › kinds ›
  mod *` on a GPU, against `nx_kinds.h`'s `nx_mod_f32` at `float32`.

### A18. Power by nx's sequence

- **Reference:** `mixin/elementwise.py:552` (`Ops.POW`, `xpow` =
  `exp2 (y log2 |x|)`).
- **Raven:** `lower_real.ml` (`pow_log2`, `pow`).
- **Differs:** rounding `y log2 |x|` costs up to about its magnitude in ulps.
  The lowering builds `nx_kinds_real.h`'s `nx_pow` operation for operation:
  `log2 |x|` as a pair from A24's reduction, `f` and `f / (2 + f)` carried
  as pairs, its product by `y` kept in two parts by fmas and clamped where
  the result saturates, then A7's `exp2` polynomial and scaling. A negative
  base takes the sign of an odd integral exponent, read from the bits, and
  is NaN for a fractional one, and the special values are C99 F.9.4.4's:
  `pow 1 nan` is 1, where tinygrad's `xpow`
  (`codegen/decomp/transcendental.py:256`) gives NaN.
- **nx:** `nx_kinds_real.h` (`nx_pow`).
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › kinds › pow gives eager's bits`, `› pow of
  every narrow float gives eager's bits`, `› pow of a constant gives eager's
  bits`, on the host; `Jit_gpu › kinds › *` on a GPU.

### A19. Maximum and minimum

- **Reference:** `mixin/elementwise.py:382,397` (`Ops.MAX`; `minimum` as
  `-max(-x, -y)`).
- **Raven:** `lower_real.ml` (`maximum`, `minimum`).
- **Differs:** NaN where an operand is NaN; otherwise the greater (lesser)
  operand, and of equal operands the AND (OR) of their bits, so that `-0.`
  orders below `0.`. tinygrad's `MAX` keeps the larger operand by comparison,
  which a NaN never is, and leaves a zero's sign to the target.
- **nx:** `prog.mli`, `Maximum`, `Minimum`: NaN propagates and `-0` orders
  below `+0`.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › exact › maximum`, `› minimum`.

### A20. Less than or equal

- **Reference:** `mixin/elementwise.py:334` (`not (x > y)`).
- **Raven:** `lower_real.ml` (`le`, through `compare`).
- **Differs:** `x < y or x = y`, false on NaN; tinygrad's is true on NaN.
- **nx:** `prog.mli`, Domains: every comparison with a NaN is false but
  `Not_equal`.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › exact › less_equal`.

### A21. Saturating conversion to integers

- **Reference:** `mixin/dtype.py:19` (`cast`).
- **Raven:** `lower_arith.ml` (`truncate`).
- **Differs:** a float converted to an integer is held at the integer's range
  and NaN is 0; the conversion itself sees only values in range. C leaves both
  undefined.
- **nx:** `dtype.mli`, Stores: integers truncate toward zero and saturate to
  their range.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_arith › casts give eager's values`.

### A23. A double or a wide integer narrows through float32 rounded to odd

- **Reference:** `mixin/dtype.py:19` (`cast`).
- **Raven:** `lower_arith.ml` (`store_real`), through tolk's
  `Decomp_dtype.narrow`.
- **Differs:** a `float64` converted to a narrow float is first narrowed to
  `float32` rounded to odd (truncated, its last bit set when a discarded bit
  was), so that the conversion rounds once; an integer beyond 2^24 goes
  through its `float32` rounded to odd, from its conversion to `float32` and
  that conversion's exact conversion back, in `float32` and its own type, which
  every target computes. The conversion need only land on one of the two
  `float32` values around the integer, as C11 6.3.1.4p2 and MSL 8.6 promise. tinygrad's host conversion goes through `float32`
  rounded to nearest and rounds twice near a tie: `bfloat16 (1 + 2^-8 +
  2^-30)` comes out 1.
- **nx:** `prog.mli`, `Cast`: an integer's exact value, or a float, rounded
  once.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_arith › casts give eager's values`, whose `float64`
  operands lie one ulp around each narrow format's ties; `Jit › Numerics › an
  integer cast to a float gives eager's bits` on the host and `Jit_gpu ›
  integers › an integer cast to a float gives eager's bits` on a GPU, whose
  integers lie one around each format's ties at every exponent.

### A24. Logarithms by nx's sequence

- **Reference:** `mixin/elementwise.py:833` (`log2 (x) * ln 2`), whose `log2`
  is `codegen/decomp/transcendental.py:218` (`xlog2`) on a target without it;
  none for `log1p`.
- **Raven:** `lower_real.ml` (`log_reduce`, `log_core`, `log_special`, `log`,
  `log2`, `log1p`).
- **Differs:** the product by `ln 2` adds its rounding to `log2`'s error, two
  ulps near 1, and a target's `log2` differs from nx's. The lowering builds
  `nx_kinds_real.h`'s `nx_log`, `nx_log2` and `nx_log1p` operation for
  operation: `x = 2^k (1 + f)`, `1 + f` in `[sqrt(1/2), sqrt 2)` from the
  bits, a subnormal scaled up first, and nx's polynomial in
  `(f / (2 + f))^2`; `log2` splits `log(1 + f)` so that its product by
  `1/ln 2`'s head is exact; `log1p` corrects `log (1 + x)` by `1 + x`'s
  exact error. NaN below zero, `-inf` at either zero, as nx's selections
  give them.
- **nx:** `nx_kinds_real.h` (`nx_log`, `nx_log2`, `nx_log1p`).
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_real › kinds › log gives eager's bits`, `› log of
  every narrow float gives eager's bits`, `› log of a constant gives eager's
  bits`, the same for `log2` and `log1p`, on the host; `Jit_gpu › kinds ›
  *` on a GPU.

### A26. Complex kinds

- **Reference:** none: tinygrad has no complex dtype (`dtype.py:186`).
- **Raven:** `lower_complex.ml` (`unary`, `binary`, `compare`, `mul`, `fdiv`,
  `smith`, `sign_raw`, `sqrt_raw`, `exp_raw`, `exp_times`, `exp2_raw`,
  `log_abs`, `log2_raw`, `pow_raw`, `sinh_raw`, `cosh_raw`, `tanh_raw`,
  `asin_raw`, `acos_raw`, `atanh_raw`, `unsignalled`); `lower_real.ml`
  (`rem_ln2`, `cos_near`); `lower_arith.ml` (`parts`, `of_parts`,
  `cast_parts`, `raw`).
- **No source:** a number is a pair of float nodes, its real part first, each
  kind a composition of `Lower_real`'s kinds in `nx_kinds_complex.h`'s
  sequence.
  - `Neg`, `Add` and `Sub` act on each part. `Maximum`, `Minimum` and the
    comparisons order by real part, then imaginary part, and treat a number
    with a NaN part as a NaN. The comparisons compare each part as IEEE 754
    does, `-0.` equal to `0.`; `Maximum` and `Minimum` take `-0.` below
    `0.`.
  - `Mul`, `Fdiv` and `Recip` are `nx_kinds_complex.h`'s `nx_mul`,
    `nx_fdiv` and `nx_recip` operation for operation. `Mul` is the textbook
    product, each part one fma over the other product. `Fdiv` is Smith's
    algorithm, a dividend whose parts are below the least normal over `u`
    scaled by `2^25` or `2^54` first and the quotient back. `Recip` is
    `(1 + 0i) / z`.
  - `Sqrt`, `Sign`, `Log` and `Log2` are `nx_kinds_complex.h`'s `nx_sqrt`,
    `nx_sign`, `nx_log` and `nx_log2` operation for operation, each C
    branch a selection and each NaN part of the operand made quiet first:
    `Sqrt` is Kahan's, of `z` scaled by an even power of two; `Sign` is
    `z / |z|` of `z` scaled by a power of two; `Log` is
    `log |z| + i atan2 (y, x)`, `log |z|` by `log1p` of exact products near
    the unit circle; `Log2` is `Log` times `1/ln 2` in two parts, the float
    `log2` of the modulus on the axes.
  - `Exp`, `Exp2` and `Pow` are `nx_exp`, `nx_exp2` and `nx_pow` likewise.
    `Exp` is `e^x cis y`, `e^x` past `EXP_NEAR` taken in two halves around
    each product so that a part overflows only with the result. `Exp2` is
    `2^x cis (y ln 2)`, the phase in two parts below the trigonometric
    switch and reduced from the bits of `2 ln 2 / pi` past it, a second
    table beside `2/pi`'s. `Pow` is `e^(w log z)`; a real or imaginary `w`
    multiplies `log z`'s parts alone, `z^0` is 1, and the positive real axis
    takes the float `pow`.
  - `Sinh`, `Cosh`, `Tanh`, `Sin`, `Cos` and `Tan` are `nx_sinh`, `nx_cosh`,
    `nx_tanh`, `nx_sin`, `nx_cos` and `nx_tan` likewise: the hyperbolic
    kinds take their real parts' `sinh` and `cosh` and, past `HYP_BIG`,
    `e^|x| / 2` as `Exp` takes `e^x`; `Tanh` is Kahan's. The circular kinds
    turn the hyperbolic ones by `i`.
  - `Asin`, `Acos`, `Atanh`, `Atan`, `Asinh` and `Acosh` are `nx_asin`,
    `nx_acos`, `nx_atanh`, `nx_atan`, `nx_asinh` and `nx_acosh` likewise.
    `Asin` and `Acos` are Kahan's from `sqrt (1 - z)` and `sqrt (1 + z)`,
    with their leading terms at infinity past `ASIN_BIG`, `2^13`
    (`float32`) or `2^28` (`float64`). `Atanh` is Kahan's, `x = 1` apart
    and `Re (1/z) + i pi/2` past `ATANH_BIG`. `Atan` turns `Atanh` by `i`,
    and `Asinh` and `Acosh` turn `Asin` and `Acos`.
  - A cast from a complex number reads its real part; one into it sets the
    imaginary part to `+0.`. A `complex64`'s bits are its real part's in the
    low word.
- **nx:** `prog.mli`, Domains and Results, Complex numbers;
  `nx_kinds_complex.h`.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_complex › kinds › cmul gives eager's bits`, `› cmul
  of a constant gives eager's bits` and the same for every other complex
  kind with an algorithm, and `Lower_complex › a NaN part and no infinite
  one give a NaN part, but pow's exceptions › *`, on the host; `Jit_gpu ›
  complex kinds › *` on a GPU; `Lower_arith › exact unary kinds give
  eager's bits`, `› exact kinds of two and three operands give eager's bits`,
  `› casts into complex128 give eager's values in both parts`.

### A27. A narrow float's fma rounds its exact value once

- **Reference:** none: tinygrad's `Tensor` builds no fused multiply-add.
- **Raven:** `lower_arith.ml` (`fma_narrow`, `fma_e5m2`).
- **Differs:** A1's rule, a `float32` fma then the narrowing, rounds twice:
  `3 * 683 + 2^-14` in halves is 2048, not 2050. fma at `float16` and
  `bfloat16` is a Mulacc of that type, which tolk's codegen rounds once
  (`Mulacc.pm_round_once` in `Codegen.full_rewrite_to_sink`). At
  `float8_e4m3fn` and `float4_e2m1fn` A1's rule stands: its two roundings
  equal one on every triple of codes. At `float8_e5m2`, held as bytes, the
  lowering rounds the exact value to odd in `float32` from TwoSum's error,
  and the narrowing rounds once (Boldo and Melquiond, "Emulation of FMA
  and correctly-rounded sums: proved algorithms using rounding to odd",
  IEEE Trans. Computers 57(4), 2008, Theorem 3).
- **nx:** `prog.mli`, Results: a narrow float's `Fma` rounds once from its
  exact value.
- **Class:** exact, subnormals aside on a target that flushes them.
- **Reason:** (b).
- **Pinned by:** `Jit › Numerics › fma rounds once at floats narrower than
  float32, eager and compiled` on the host and `Jit_gpu › multiply-adds ›
  fma rounds once at floats narrower than float32` on a GPU, each against
  the exact value; `Lower_arith › exact kinds of two and three operands give
  eager's bits`.

### R1. A float sum adds +0.

- **Reference:** `mixin/reduce.py:19` (`sum`), `mixin/op.py:780`
  (`_split_cumalu`).
- **Raven:** `lower_reduce.ml` (`from_zero`, `arith`, `close`,
  `negative_zeros`).
- **Differs:** the lowering adds `+0.` to each float sum it computes, once per
  output, for reductions, scans and contractions, a contraction's before its
  `init` is added. A kernel starts a loop's accumulator from `+0.`, but sums
  the terms alone when no loop is left (an axis of one element, or one it
  unrolls whole), so tinygrad's sum of `[-0.]` is `-0.`, and that sum plus an
  `init` of `-0.` is `-0.`. A running sum from a carry is `-0.` where every
  term so far and the carry are.
- **nx:** `lower_reduce.mli`: a sum whose terms are all `-0` is `+0`, and the
  sum of no term `+0`; a contraction sums its products from `+0`, then adds
  `init`.
- **Class:** rounded sum.
- **Reason:** (b).
- **Pinned by:** `Lower_reduce › reductions › float sums hold their bound`,
  `› scans › float running sums and products hold their bound`; `Jit ›
  Numerics › a sum gives eager's bits, an init's included, at every float
  dtype`.

### R2. Sums and products accumulate in the carrier, integers unsigned

- **Reference:** `mixin/reduce.py:19` (`sum`: the `sum_acc_dtype`
  accumulator, converted back for the narrow floats only), `:46` (`prod`: at
  the operand's dtype).
- **Raven:** `lower_reduce.ml` (`folded`, `lift`, `store`, `arith`, `reduce`,
  `scan`).
- **Differs:** a sum and a product both accumulate in `Nx_kernel.carrier`'s
  dtype, integers on the unsigned pattern of 32 or 64 bits, and convert once
  to the destination's dtype. tinygrad accumulates signed integers in a signed
  type, whose overflow C, Metal and CUDA leave undefined; returns an integer
  sum in its accumulator's dtype; and multiplies narrow floats and narrow
  integers at their own width.
- **nx:** `nx_kernel.mli`, `carrier` and Reductions: each result rounds once
  into its destination; integers wrap.
- **Class:** exact on integers, rounded sum on floats.
- **Reason:** (b).
- **Pinned by:** `Lower_reduce › reductions › integer sums and products wrap
  as eager's`, `› float sums hold their bound`, `› scans › integer running
  sums and products wrap as eager's`, `› cases › a uint16 product wraps past
  int`, `› a uint16 running product wraps past int`.

### R3. Extremes of reductions and scans order keys

- **Reference:** `mixin/reduce.py:72` (`max`, `Ops.MAX`), `mixin/op.py:495`
  (`min`, `-max(-x)`), `:820`, `:838` (`cummax`, `cummin`).
- **Raven:** `lower_reduce.ml` (`order`, `extreme`).
- **Differs:** a float extreme is the `Max` of order keys: the signed integer
  of the bits with a negative float's magnitude flipped, complemented for a
  minimum, and the greatest key for a NaN term, which reads back as a NaN.
  `-0.` orders below `0.`. tinygrad's `MAX` of the values keeps the larger
  operand by comparison, which a NaN never is, and leaves a zero's sign to the
  target. Integers take tinygrad's `MAX`.
- **nx:** `nx_kernel.mli`, Reductions; `prog.mli`, `Maximum`.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_reduce › reductions › extremes give eager's values`,
  `› scans › extreme scans give eager's values`.

### R4. Arg-reductions match bits

- **Reference:** `mixin/op.py:885` (`argmax`), `:912` (`argmin`), `:820`
  (`cummax`), `:838` (`cummin`).
- **Raven:** `lower_reduce.ml` (`same`, `position`, `changes`).
- **Differs:** the extreme is R3's; its position is that of the first term
  with its bits, or with a NaN where it is a NaN. tinygrad's equality with the
  maximum never holds for a NaN and holds for both zeros. A running arg is at
  each position the last one up to it where the running extreme changes its
  bits, the first term with them; tinygrad's `cummax` gives the last term up
  to it equal to the running maximum, by the same equality.
- **nx:** `nx_kernel.mli`, `Arg`: the first NaN, else the first extreme term.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_reduce › logsumexp, moments and arg › an arg gives
  eager's values and positions`, `› a running arg gives eager's values and
  positions`.

### R5. Stable sorts of packed keys

- **Reference:** `mixin/op.py:935` (`sort`: a bitonic network of the values,
  each position recovered by matching equal values and their counts), `:987`
  (`argsort`).
- **Raven:** `lower_index.ml` (`bitonic`, `ranked`, `chosen`, `rounds`,
  `cheapest`, `key`, `keys`, `sort`), `lower_reduce.ml` (`launch`).
- **Differs:** tinygrad's network sorts order keys, each the unsigned integer
  of its width with R3's ordering, every NaN the greatest, complemented for a
  descending sort, packed in an `int64` above its position. Packed integers
  are distinct, so the network gives the stable order, and the positions are
  their low bits. A key of more than 32 bits sorts in passes of 32, the least
  significant first. The sorted values are the operand's elements at those
  positions, read by I3's gather. tinygrad's recovery never matches a NaN, and
  its network compares floats. A sort that keeps the first `k` of one 32-bit
  key each takes the cheapest of three forms in comparisons, a launch costing
  `Lower_reduce.launch` of them: ranking every packed key by the keys that
  precede it, stored, then reading the positions of the first `k` ranks, two
  kernels of `n (n + k)` comparisons a slice; `k` reductions, each the least
  packed key above the last, `k` kernels of `n`; or the network, a kernel of
  `n` at each of its `s(s+1)/2` compare steps for `n <= 2^s` (tinygrad's
  `topk`, `mixin/op.py:998`, sorts then keeps `k`).
- **nx:** `nx_kernel.mli`, `sort`: stable, `-0` below `+0` and every NaN above
  `+inf`, reversed when descending, bits unchanged.
- **Class:** exact.
- **Reason:** (b) for the packed keys. (d) for the ranks and the rounds: two
  launches in place of `k`, each rank a reduce as long as a round's. By
  gpt-oss's router, the first 4 of 32 logits a token: `Cuda/top-k-4-of-1x32`
  and `Cuda/top-k-4-of-512x32` (the ranks), `Jit/top-k-4-of-512x32` (the
  rounds) in `rune.thumper`, and `decode/512` and `prefill/512` in
  `gpt_oss.thumper`; the `rune.thumper` rows'
  baselines wait for the next scheduled re-record. Over one row of 4096 on
  an RTX 5000 Ada the first 64 take 346 us of kernels by rounds and 34 by
  ranks (`Cuda/top-k-64-of-1x4096`).
- **Pinned by:** `Lower_index › sorts › sorts give eager's values and
  positions`, whose cases cover each form, `a first k whose comparisons
  overflow keeps the network`, and on a GPU `Rune.jit
  on a GPU › top k › a first k compiles to eager's values and positions`.

### R6. Complex reductions, scans and contractions by parts

- **Reference:** none: tinygrad has no complex dtype (`dtype.py:186`).
- **Raven:** `lower_reduce.ml` (`refuse`, `extreme`, `fold`, `position`,
  `products`), `lower_index.ml` (`keys`).
- **No source:**
  - A sum adds each part as a float sum, as R1 and R2.
  - An extreme orders by real part, then imaginary part, on R3's keys. With
    `float32` parts, each key is biased to unsigned and the real key packed
    above the imaginary one in a `uint64`, whose `Max` is the extreme. With
    `float64` parts, a `Max` of the real keys, then a `Max` of the imaginary
    keys of the terms whose real key is it. A term with a NaN part takes the
    greatest key, and the extreme then has two NaN parts. An arg is R4's
    position, a term matching where each part has the extreme's bits, or
    where both have a NaN part.
  - A sort orders R5's keys of the real part, then the imaginary part, a
    number with a NaN part the greatest.
  - A contraction sums, per product, `ar br - ai bi` and `ar bi + ai br`,
    each rounded before the sum takes it; otherwise as L1.
  - A `Prod` reduction or scan, and a `complex128` `Max`, `Min` or `Arg`
    scan, whose second `Max` a scan cannot take, are refused, and the
    program runs uncompiled.
- **nx:** `nx_kernel.mli`, Reductions: a complex `Sum` adds each part as a
  float sum, and to every other reduction a number with a NaN part is a NaN;
  Contraction: a complex product's terms; `prog.mli`, Domains: the order.
- **Class:** exact for extremes, args and sorts; rounded sum for sums;
  `lower_reduce.mli`'s complex bound for contractions.
- **Reason:** (b). The refusals: none.
- **Pinned by:** `Lower_reduce › reductions › extremes give eager's values`,
  `› complex sums add their parts`, `Lower_reduce › scans › extreme scans
  give eager's values`, `› complex running sums add their parts`,
  `Lower_reduce › logsumexp, moments and arg › an arg gives eager's values and
  positions`, `› a running arg gives eager's values and positions`,
  `Lower_reduce › contractions › complex contractions hold their bound`,
  `Lower_reduce › cases › a complex product is refused`, `› a complex running
  product is refused`, `› a complex128 running maximum is refused`,
  `Lower_index › sorts › sorts give eager's values and positions`.

### R7. Logsumexp in the carrier, its scan by the network

- **Reference:** `mixin/op.py:652` (`logsumexp`: `c` the maximum where finite
  and 0 elsewhere, `log Σ exp (x - c) + c`), `:852` (`logcumsumexp`).
- **Raven:** `lower_reduce.ml` (`logsumexp`, `shift`, `lse_terms`,
  `lse_combine`, `network`, `reduce`, `scan`).
- **Differs:**
  - A reduction builds tinygrad's composition, with R3's maximum, A7's `exp`,
    A24's `log`, both of nx's sequence, and R1's and R2's sum. It computes in the carrier and rounds
    once into the destination. tinygrad shifts, exponentiates and takes the
    `log` of a narrow float at its own dtype, around a `float32` sum.
  - A scan combines states of a maximum and a sum of `exp (x - c)` by the
    odd/even network, each combination rescaling both sums to the combined
    maximum: `O(n)` work in `2 log₂ n` kernels. tinygrad sums, at each
    position, the `exp`s of the whole axis against the running maximum,
    masked past the position by the dtype's least value, `-∞` where it has
    one: `n²` work, and a sum over the axis whose association tolk chooses
    from the axis's extent, so that a prefix's results can differ from the
    whole axis's.
- **nx:** `nx_kernel.mli`, `Logsumexp`: `-∞` for no term or terms all `-∞`,
  `+∞` with a `+∞` term and no NaN; `carrier`; Scans: a result is a function
  of the terms up to it, bit for bit, and the odd/even network.
- **Class:** stated bound: `lower_reduce.mli`'s `Logsumexp` rows.
- **Reason:** (b).
- **Pinned by:** `Lower_reduce › logsumexp, moments and arg › a logsumexp
  holds its bound`, `› a running logsumexp holds its bound`, which cover
  slices of `-∞` alone, NaN and infinite terms and narrow destinations. No
  test holds the prefix property.

### R8. Moments by corrected two passes, their scan by the network

- **Reference:** `mixin/op.py:518` (`mean`), `:545` (`var` with
  `correction=0`, the population variance: `Σ (x - mean)² / n`).
- **Raven:** `lower_reduce.ml` (`moments`, `moments_combine`, `network`,
  `reduce`, `scan`).
- **Differs:**
  - A reduction's variance is `(Σ d² - Σ d (Σ d / n)) / n`, `d = x - mean`
    (Chan, Golub and LeVeque's corrected two-pass algorithm), `+0.` where
    rounding makes it negative and `Σ d²` where that is `+∞`. tinygrad
    divides `Σ d²` by `n`. Its quotients are A15's. It computes in the
    carrier and rounds once into each destination; tinygrad squares a narrow
    float's deviations at its own dtype.
  - A scan has no source: states of a mean, a sum of squared deviations and
    a count, of the terms less the slice's first term (0 where not finite),
    combined by Chan, Golub and LeVeque's (1.5b), the mean weighted, over the
    odd/even network. The variance is the sum over the count, NaN where the
    mean is not finite.
- **nx:** `nx_kernel.mli`, `Moments`: the population mean and variance, NaN
  for no term or a NaN term, the variance NaN with an infinite term and
  never negative; `carrier`; Scans.
- **Class:** stated bound: `lower_reduce.mli`'s `Moments` rows.
- **Reason:** (b) for the carrier and the scan. The correction term: none.
  nx leaves the algorithm to each library; `nx_cpu.mli` (Logsumexp and
  Moments) states the same one for the eager kernel.
- **Pinned by:** `Lower_reduce › logsumexp, moments and arg › moments hold
  their bounds`, `› running moments hold their bounds`, `Lower_reduce › cases
  › a running variance that overflows is +∞`.

### I2. An assembly is views apart selected, or storage

- **Reference:** `mixin/op.py:753` (`cat`: each piece zero-padded to the whole,
  the pieces summed) and `mixin/op.py:305` (`_pad_constant`: the padded piece
  selected with `where` on its valid range).
- **Raven:** `compile.ml` (`issue`, `visible`, `selects`, `viewed`,
  `lands`, `assembled`, `order`, `complement`, `states`, `stepped`); `lower_index.ml`
  (`assemble`, `placed`).
- **Differs:** empty pieces, and those a later piece covering the value
  hides, are dropped first. On any device, an assembly whose pieces over its
  background (the fill, or a first piece whose region is the whole value)
  share no element and are each a view of storage or a constant is the
  reference's `pad` without the sum: each piece placed at its region and
  selected with `where`, floats as their bits. A device's window of an
  assembly over several devices is an assembly on that device, its pieces
  from other devices copies, which are no views. Pieces over the fill that
  tile the value, each computed by a kernel of its own into its region of
  the storage (`lands`), are stored: the storage holds no more than the
  pieces, and a result takes it. Every other assembly is storage of its own, in its row of a loop's stacked output where a trip
  stacks it: the covering piece first, where one holds every element; then the
  pieces whose regions do not meet as stores of one state, which tolk runs as
  one launch (D404, D405), beside stores of the fill into the regions no piece
  holds, where every piece is dense (where one lies by steps, the fill is a
  state of its own before them); and a piece whose region may meet an
  earlier one's in a later state. Each store writes exactly its piece's
  elements, a region by steps through a view that keeps every step-th
  element, a reversed one through a flip. On one GPU, a stack along the
  minor axis (pieces of one element along the last axis longer than one,
  after another, that hold each element once) is stored with that axis first and read through a
  permutation; a result is copied out of it. The reference's sum turns a
  `-0.` into `+0.` and quiets a signalling NaN.
- **nx:** `nx_kernel.mli`, `assemble`: the last piece holding each index, or
  the fill, bits copied.
- **Class:** exact.
- **Reason:** (b) for the selection by bits. For storage, (d): a selection
  computes each piece that computes at every element it does not hold, which
  tolk avoids only where its heuristic folds the masks, and storage costs a
  write and a read of the result. On fudge, the base's selection against
  storage, three interleaved rounds under the timing lock, load 2.1-8.2, µs a
  call: `Jit/stack-16-matvecs` 2140-2260 against 20.7-21.2 (RTX 5000
  167.8-178.5 against 11.6), `Jit/stack-64-sines-of-64` 49.7-50.4 against
  19.4-23.4 (RTX 5000 20.9-21.0 against 18.4-18.6),
  `Jit/stack-256-rows-of-64` 161.3-162.2 against 79.9-81.3,
  `Jit/cat-unequal-64-sines` 36.2-36.4 against 19.3-19.6 (RTX 5000
  45.3-45.6 against 18.7); the base evaluated the first three on the host
  uncompiled. A sum over a stack of 16 sines along its first and last axes
  took 8,319-8,323 µs selected on the RTX 5000 against 49.6-53.3 stored.
  Pieces along the minor axis, whose stores wrote one element every [p]
  where a GPU's threads write neighbouring elements as one transaction
  (CUDA C++ Best Practices Guide, 10.2.1, "Global memory loads and stores
  by threads of a warp are coalesced by the device into as few as possible
  transactions"), are stored with that axis first: on the RTX 5000 the
  stores of `Cuda/stack-4-minor-axis` take 18.3-18.4 µs of kernels a call
  against 31.6-32.6 in place, and 16 sines stacked along the last axis and
  returned 15.4-17.3 (the stores and the result's copy) against 33.8-35.8.
  The fill beside the pieces is a pass fewer: a pad of [x + 1] by a column
  on each side, doubled, takes 10.2 µs of kernels against 13.9 filled first,
  and by 16 columns 10.2 against 14.3; a pad of 8 nested sines by 960
  columns 31.7-33.8 in one launch against 29.7-31.7 in two, the fill's
  members each a call. On the host a store writes its elements one by one in
  either order, so the axes stay; the fill beside the pieces moves its
  kernel time within noise.
  Stated losses, storage against the selection, kernel time a call on the
  RTX 5000: `Cuda/stack-4-minor-axis` 18.3-18.4 against 9.2 (its bench row
  21.2 µs a call against the selection's 13.0), 16 sines stacked along the
  last axis 15.4-17.3 against 9.2, a sum of 16 stacked sines along the
  stack 26.5-28.6 against 12.0, rotary halves read by a row dot 10.3-10.4
  against 5.1, a set of a computed row 18.4-18.6 against 10.1, and a pad of
  [x + 1] by 16 columns, doubled, 10.2 against 4.1 (by one column, 10.2
  against 12.3, a gain). On the host, rotary halves read by a row dot
  55.8-59.9 against 28.5-32.1: the stores' launch and the row dot each moved
  their bytes in 8 blocks, the most D80's rule then gave bytes, against 22 for
  the selection's operations; and a pad of [x + 1] by one column 67.7-89.2
  against 46.2-63.4, a kernel and its write and read more than the
  selection. Read
  by attention (`Jit/rope-in-attention-512x128`, kaun's workload), the
  rotary halves overlap on the host and take 1.02 times as long on the RTX
  5000. Views that share no element are selected again, three views
  concatenated and doubled among them (`Jit/cat-3-views-scaled-4096x64`,
  stored 35.4-38.1 µs on the host against 28.8-29.5 selected, and on the
  RTX 5000 8.2-9.2 against 4.1 of kernels): on the host, the
  exponential of a `[64; 16384]` float32 argument's blocks of rows reversed
  takes 17.5 million instructions a call selected against 26.0 stored at 2
  blocks and 42.1 against 77.8 at 16, and of `[256; 64]` by rows 459
  million against 1,276 (callgrind); each piece adds a test of its region at
  each element of each reader; three views concatenated and doubled take
  8.7-9.5 million against 11.9 stored. A one-view selection kept
  `Jit/wide-sum-1e6`, `Jit/set-row-of-1024x1024-summed` and
  `Jit/kv-concat-decode` as they were (overlapping ranges); the last, two
  views now selected, takes 5.4-5.9 million instructions a call against
  5.4-6.0 stored.
  For copies over several devices, (e): the fully sharded bound rune.mli
  states (Fully sharded training), from ZeRO, which it cites: the most a
  step holds above its state, over 2, 4 and 8 devices at `d = 512`, is
  2,231,040, 1,774,080 and 1,544,320 bytes, against 3,082,240, 2,590,720
  and 2,346,880 with one selecting kernel per device and bounds of
  2,293,760, 1,802,240 and 1,556,480.
- **Pinned by:** `Lower_index › folds and assemblies › an assembly gives
  eager's bits`; `Jit › Compiled programs › an assembly on the host compiles to
  eager's bits`, `› a stack compiles to eager's bits at any number of rows`, `›
  a stack of computing rows holds its result alone`, `› views apart over
  their background hold no storage`, `› a concatenation of doubled rows compiles
  at any count`, `› two assemblies of alike pieces compile`; `remat › in a
  loop's step › stacks read by rows hold what separate arrays hold`;
  `Jit_gpu › attention › results stacked are written by their kernels`, `›
  assemblies › *`; `Jit_devices › compiled programs › crossed assemblies of
  computed pieces give eager's bits`; `Jit › fully sharded › *`; the rows above
  and `Jit/pad-columns-of-computed-4096x64` in `rune.thumper`, their baselines
  pending the scheduled re-record.

### I3. Gather by an index

- **Reference:** `mixin/op.py:1063` (`gather`: a one-hot selection summed).
- **Raven:** `lower_index.ml` (`gather`), `lower_bits.ml` (`take`).
- **Differs:** a gather is one tolk INDEX of the operand, flattened, at each
  element's offset. A position outside the axis, found by an unsigned
  comparison, is read at 0 and selected as zero. The read is a load, so each
  element keeps its bits; the reference sums the values, which turns a
  gathered `-0.` into `+0.`, and costs a reduction over the axis per element.
- **nx:** `nx_kernel.mli`, `gather`: a position outside the axis reads the
  element of zero bits.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower_index › gathers and scatters › gathers give eager's
  bits`.

### I4. Scatter keeps unreached positions and sets bits

- **Reference:** `mixin/op.py:1099` (`_pre_scatter`), `:1149`
  (`scatter_reduce` sum: the masked updates summed, then `x` added), `:1190`
  (`scatter` through `_masked_merge`, one `where` per update along the axis).
- **Raven:** `lower_index.ml` (`scatter`, `looped`, `walk`).
- **Differs:** every scatter combines in a kernel of its own, into storage
  that holds `x`, where the reference meets each element with each update
  in a mask, `n k` work for `n` positions and `k` updates along the axis.
  - Threads take runs of positions and walk the updates in C order,
    combining each that lands in their run, for `runs k + n` work; a
    position no update reaches keeps `x`'s bits, which the reference's sum
    of zeros turns from `-0.` into `+0.`.
  - Where the updates of a row land apart, a host combines 16 of them at a
    time as lanes, and then the rest of the row.
  - Where the targets are few, threads take chunks of the updates in C
    order, each combined apart from the combine's neutral value, and `x`
    combines with the reduction of its chunks where one of them moved.
    `Set` keeps the number of each chunk's last update, reduces them by
    their greatest and reads that update.
  - `Set`: the last update in C order that reaches a position. `Max`,
    `Min`: the extreme of `x` and those updates, as `Nx.maximum` and
    `Nx.minimum` compile.
  - `Add`: from `x`, in the carrier, each chunk's updates in C order, then
    the chunks' sums as a reduction associates them, each part of a complex
    number by itself; integers wrap on the unsigned pattern (R2).
  - The kernel reads updates that view storage through their view, as the
    reference's merge reads them in its kernel. Updates that view a
    computed value are stored first, a copy kernel the merge does not take.
- **nx:** `nx_kernel.mli`, `scatter`: `into` where no update lands, bits
  unchanged; `Add` from `x`, its association the library's.
- **Class:** exact for `Set`, `Max` and `Min`, a NaN result's bits as
  `rune.mli` states; a rounded sum within `γ(n)` for float `Add`.
- **Reason:** (b) for `Set`'s last update and `Add` from `x`; (d) for the
  kernel of its own, by `Jit/take-grad-1024-of-4096x64` (an embedding's
  gradient), `Jit/scatter-1024-rows-into-donated-4096x64` (a donated
  table), `Jit/scatter-1024x16`, `Jit/scatter-add-1048576-into-16` (host
  and `Cuda/`) and `Jit/scan-scatter-64-trips` in `rune.thumper`, the last
  three and `Jit/scatter-16-rows-into-donated-4096x64` once their
  baselines are recorded with the kernel. On fudge, interleaved, the
  comparison of every element with every update took 2.8 to 3.1 ms on the
  RTX 5000 Ada and 1.4 to 4.1 ms on the host for 2^20 updates into 16
  targets, the chunked walk 63 to 65 µs and 109 to 264 µs; on the GPU a
  scatter of a few updates costs one or two launches more than a
  comparison fused with its target and reader, and a scan's step that
  scatters into a fresh target two more a trip.
- **Pinned by:** `Lower_index › gathers and scatters › a scatter by Set, Max
  or Min gives eager's bits`, `› a scatter by Add wraps integers and holds its
  float bound`, `› a scatter keeps the bits of each element no update lands
  on`; `Jit › Numerics › a scatter compiles to eager's values`; `Rune.jit on a
  GPU › scatters › a scatter compiles to eager's values`; `Rune.jit`'s `a
  scatter keeps the bits of each element no update lands on`, on the host and
  on a GPU.

### I6. Fold

- **Reference:** none.
- **Raven:** `lower_index.ml` (`fold`, `unwindow`, `unends`, `uninterior`).
- **No source:** the adjoint of a padded load: each of its movements undone in
  reverse by its adjoint, an element summing one term of each window that
  reaches it, in the carrier and rounded once. Integers wrap on the unsigned
  pattern of 32 or 64 bits. The same movements over a mark per term, folded by
  their maximum, find where every term is `-0.`, which the sum from `+0.`
  would make `+0.`.
  A boolean fold is refused.
- **nx:** `nx_kernel.mli`, `fold`: the terms summed with no `+0` before the
  first, `+0` where there is none.
- **Class:** rounded sum.
- **Reason:** (b).
- **Pinned by:** `Lower_index › folds and assemblies › a fold wraps integers
  and holds its float bound`.

### I7. A window longer than its axis gives none

- **Reference:** `mixin/movement.py:605,610` (`_pool`).
- **Raven:** `lower.ml` (`window`).
- **Differs:** a window whose span exceeds its axis gives an axis of no
  windows; tinygrad's pool refuses it.
- **nx:** `nx_kernel.mli`, `Shape.padded`: a window longer than its axis
  gives it no window.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Lower › movements give eager's bits`, `› padded loads give
  eager's bits`, which draw window spans of up to 5 over axes of up to 4; no
  `cover` holds the case.

### L1. Products widen before they multiply

- **Reference:** `mixin/op.py:389` (`dot`: `(x * w).sum(-1)`, the products at
  the operands' dtype, summed in `sum_acc_dtype`'s).
- **Raven:** `lower_reduce.ml` (`entered`, `sum`, `contract`).
- **Differs:** each operand is stored into the accumulator's dtype, times its
  block's scale where it has one, before it is multiplied; the products and
  the init are summed there, integers on the unsigned pattern (R2), and
  rounded once to the output's dtype. A contraction of no products is its
  init, a `-0.` included. tinygrad rounds each product of `float16`,
  `bfloat16` and the 8-bit floats to their dtype before the `float32` sum, and
  multiplies and sums signed integers in a signed type.
- **nx:** `nx_kernel.mli`, `contract`.
- **Class:** rounded sum on floats, exact on integers.
- **Reason:** (b).
- **Pinned by:** `Lower_reduce › contractions › integer contractions wrap as
  eager's`, `› float contractions hold their bound`, `Lower_reduce › cases ›
  an int16 contraction wraps at the extremes`, `› a float16 contraction of no
  products in float32 is its init`.

### L2. QR by Householder reflections, R triangular

- **Reference:** `mixin/op.py:1838` (`qr`).
- **Raven:** `lower_linalg.ml` (`householder`, `triu`, `qr`).
- **Differs:** tinygrad's reflections, with LAPACK's choice of columns: a
  column already zero below the diagonal takes no reflection and keeps its
  diagonal element's sign, and leaves `q` and `r` as they are, so that a NaN
  or an infinity in it does not spread; tinygrad reflects every column that is
  not all zero. Each reflector is built from its column divided by its largest
  magnitude, so that no square, sum or quotient overflows or underflows. `r`'s
  elements below the diagonal are selected as `+0.`, where tinygrad leaves the
  rounding error of the zeros the reflections make. Each quotient is
  `Ops.FDIV`, rounded once, where tinygrad multiplies by the reciprocal. The
  columns run as one step of a tolk loop (`Loop.repeat`), where tinygrad
  unrolls them.
- **nx:** `nx_kernel.mli`, `qr`: `q` orthonormal, `r` upper triangular with
  `+0` below its diagonal.
- **Class:** stated bound: `Qr`'s.
- **Reason:** (b).
- **Pinned by:** `Lower_linalg › qr › q r reconstructs a`.

### L3. SVD sweeps to the roundoff and completes its vectors

- **Reference:** `mixin/op.py:1856` (`svd`: `4 num` rounds of one-sided Jacobi
  rotations over a round-robin pairing, the singular values sorted by
  `sort`, `U`'s columns divided by them).
- **Raven:** `lower_linalg.ml` (`sweeps`, `rounds`, `converged`, `svd`).
- **Differs:**
  - the rotations act on the `r` of the operand's QR (L2), scaled by the
    power of two of its largest magnitude, which the values take back;
  - they run `⌈p (⌈log2 num⌉ + 1) / 10⌉` sweeps of `num - 1` rounds (`num` for
    an odd `num`), `p` the dtype's precision; tinygrad's `4 num` rounds are
    about four sweeps, and the sweeps needed grow with `num`;
  - a pair whose inner product is within the roundoff of the product of its
    norms takes no rotation;
  - `u`'s columns are the reflections that triangularize the sorted rotated
    columns, each with the sign of its diagonal element. tinygrad divides each
    column by its singular value, which leaves a column of zeros for a zero
    singular value and an inaccurate one for a small one;
  - each quotient is `Ops.FDIV`, and the rounds run as one step of a tolk
    loop, as in L2;
  - a matrix holding NaN or an infinity, or whose rotated columns are not
    orthogonal within `16 num u` after the sweeps, is NaN in every result.
    tinygrad returns what its rounds reach.
- **nx:** `nx_kernel.mli`, `svd`: `s` descending and not negative, a zero one
  `+0`; NaN for a matrix that fails.
- **Class:** stated bound: `Svd`'s.
- **Reason:** (b).
- **Pinned by:** `Lower_linalg › svd › u diag s vh reconstructs a`, `› a
  matrix with an infinity is NaN`, `› graded and repeated spectra converge`,
  `› squares past the dtype's range`, `› a zero singular value is +0`,
  `› each matrix's results are its own, bit for bit`.

### L4. Cholesky

- **Reference:** none.
- **Raven:** `lower_linalg.ml` (`cholesky`).
- **No source:** a right-looking composition, one column per step of a tolk
  loop: the column's diagonal element's square root heads it, the rest is
  divided by that root, and the trailing rows lose the column's product with
  itself. Only the lower triangle is read, and `Upper`'s factor is the
  transpose. A matrix with a pivot that is not positive, NaN included, has a
  factor of NaN in every element: one flag per matrix, from the diagonal,
  selects NaN.
- **nx:** `nx_kernel.mli`, `cholesky`.
- **Class:** stated bound: `Cholesky`'s; exact, all NaN, where the matrix is
  not positive definite.
- **Reason:** (b).
- **Pinned by:** `Lower_linalg › cholesky › L Lᵀ reconstructs a`, `› a matrix
  that is not positive definite is NaN`, `› a zero pivot of either sign is
  NaN`.

### L5. Triangular solve

- **Reference:** none.
- **Raven:** `lower_linalg.ml` (`solve_triangular`).
- **No source:** the system is made lower triangular, transposed under
  `adjoint` and reversed along both axes when the triangle read is the upper
  one, and solved by substitution, one row a step of a tolk loop; the other
  triangle, and the diagonal under `unit_diagonal`, are never read. A zero on
  the diagonal read makes the solution NaN in every element: one flag per
  matrix selects NaN.
- **nx:** `nx_kernel.mli`, `solve_triangular`.
- **Class:** stated bound: `Solve_triangular`'s; exact, all NaN, where the
  matrix is singular.
- **Reason:** (b).
- **Pinned by:** `Lower_linalg › solve_triangular › x solves op(a) x = b`,
  `› a zero diagonal is NaN`.

### L6. LU with partial pivoting

- **Reference:** none.
- **Raven:** `lower_linalg.ml` (`lu`, `first_max`).
- **No source:** one column a step of a tolk loop. The pivot is the first
  element of largest magnitude on or below the diagonal, over magnitudes in
  which a NaN on the diagonal is the greatest and one below it the least; the
  rows are exchanged by an indexed read, bit for bit. The column below a
  nonzero pivot is divided by it, and the trailing rows take the rank-one
  update; a zero pivot leaves its column unscaled.
- **nx:** `nx_kernel.mli`, `lu`.
- **Class:** stated bound: `Lu`'s, the pivots exact.
- **Reason:** (b).
- **Pinned by:** `Lower_linalg › lu › L U reconstructs P a`, `› pivots follow
  the rule`.

### L7. Segmented contractions read each group's indices by position

- **Reference:** none: tinygrad has no segmented contraction. Its gather,
  `mixin/op.py:1063`, is a one-hot `where` summed over the axis, which
  `codegen/simplify.py:122` (`pm_reduce_load_collapse`, under
  `pm_load_collapse`, `:157`) rewrites into a load at the index.
- **Raven:** `lower_reduce.ml` (`route`, `budget`, `within`, `rows`,
  `block_rows`, `blocked`, `block_size`), `lower_bits.ml` (`take`).
- **Differs:** every read is a load at its index by `take`, never a one-hot
  sum. A `Rows` contraction of `n` rows over `g` groups reads `b` at each
  row's id, clamped into `[0, g - 1]`, where `n < g` or `g` passes a
  slice's elements. Otherwise it routes the rows by counting (each row's
  rank in its group, each group's count, its first block, the blocks of the
  groups before it, and each slot's row) into blocks of rows of one group.
  Each group's first block is one sum of `g²` terms a batch index where
  those are within `Lower_reduce.budget`, else a scan of the blocks; the
  ranks and the slots' rows are `n²` and `S n` comparisons where those are
  within it, else a one-hot of the ids' running sum and a binary search of
  a group's running count. A block's rows number,
  where a tensor core takes a block (`Tolk.Heuristic.core_rows`, its fewest
  rows `r`), `r` while 3 times the mean rows a group stays under `r`, then
  64, a scaled operand's as a stored one's; elsewhere 4 below 5 rows a
  group, then 8, and 16 from 32 off the host. A block reads its group's
  slice, its rows at their slots, a slot of none reading `0`, and each row reads
  its slot's stored output. Where a core takes the blocks, a row operand
  that computes elementwise, and that no movement expands, is stored first
  in its own row order, which the core's tile gathers as it stages it, and
  a slot of none is not stored. A row reads its
  own group's slice alone, its bits exact, a NaN's payload and `-0.`
  included. A `Contracting` pair is routed alike and cuts each group into
  blocks of `c` indices from its first, each position a load at its index,
  a position past its group's last reading `0`; each block sums into a
  partial result stored apart, and each group sums its own blocks' over the
  `⌈n / c⌉` places a group can take, its `i`th block at place `i`, `+0.`
  past its last. Where blocks take no fewer products and sums than `g n`,
  `c` is `n`, one block a group. Either way a group's sum is split by its
  own count, never by the other groups'.
- **nx:** `nx_kernel.mli`, `segments` and `contract`: each group's products
  alone; an output without products is its `init`.
- **Class:** exact for the `Rows` read and on integers; a rounded sum on
  floats, its association one of those the bound allows and a function of
  the shapes, the dtypes, the target's tensor cores and the group's own
  count, a zero result's sign open.
- **Reason:** (b). (d) for the comparisons in place of the scan and the
  search, which compute the same integers in fewer launches, by gpt-oss's
  routing: `Cuda/experts-bfloat16-{12,64,512}x4of32-2880x5760` in
  `rune.thumper` and `prefill/512` in `gpt_oss.thumper`.
- **Pinned by:** `Lower_reduce › contractions › segmented contractions give
  eager's integers and hold their bound`, `› contracting pairs in blocks give
  eager's integers and hold their bound`, `› rows in blocks give eager's
  integers and hold their bound`, `› rows in small blocks give eager's
  integers and hold their bound`, `Lower_reduce › work › a Rows
  contraction's work is one slice's at 128 and 256 groups`, `› a scaled
  float4 Rows contraction's work is one slice's`, `› a Rows contraction of
  fewer rows than groups is one kernel`, `› Rows of more groups than a
  slice's elements are one kernel`, `› a Rows contraction of 8 rows a
  group pads under its rows`, `› a Rows contraction in blocks works as its
  slots' at 8 groups`, `› routed rows compare within the budget, past it
  they search`, `› a Contracting contraction of 8 groups works in blocks`,
  `Lower_reduce › cases › rows over 257 groups give eager's values`, `Jit ›
  Numerics › a segmented contraction gives eager's values`, `› a segmented
  contraction's gradients give eager's values`, `› a group's weight gradient
  keeps its bits whatever the other groups' counts`, `› experts applied give
  eager's values`, `Rune.jit on a GPU › products › a routed product of exact
  sums gives eager's bits`, `› a routed pair of exact sums gives eager's bits,
  its biases added, joined as init or absent`, `› a routed product of computed
  rows holds its bound`, `Rune.jit on a GPU › quantised products › a routed
  product of float32 rows over a Q4_K or MXFP4 stack gives the gathered
  products' bits on both sides of each size of block's edge`; kaun's
  `Quant/cuda/q4_k-routed-product-*` rows.

### L8. Eigenvalues by two-sided Jacobi rotations

- **Reference:** none.
- **Raven:** `lower_linalg.ml` (`eigh`, `tangents`, `rotations`, `rotate`,
  `sweeps`, `norm_roundoff`, `diagonal_within`, `order`).
- **No source:** the symmetric matrix the lower triangle names, the upper one
  never read, divided by the power of two of its largest magnitude, which
  the eigenvalues take back. A round rotates the pairs of a round-robin
  pairing, rows and columns, each by the angle that zeroes its off-diagonal
  element; an element within `u ‖a‖_F` takes none. It runs
  `⌈p ⌈log₂ n⌉ / 10⌉` sweeps of `n - 1` rounds (`n` for an odd `n`), `p`
  the dtype's precision, and `v` accumulates the rotations. The
  eigenvalues are the diagonal in a stable ascending order, `v`'s columns in
  the same order. A matrix whose read triangle holds NaN or an infinity, or whose off-diagonal
  norm after the sweeps exceeds `16 n u ‖a‖_F`, is NaN in every result. A
  complex matrix is refused, and the program runs uncompiled.
- **nx:** `nx_kernel.mli`, `eigh`: ascending eigenvalues, orthonormal `v`,
  the lower triangle and the diagonal's real parts alone read, NaN as for
  `svd`.
- **Class:** stated bound: `Eigh`'s.
- **Reason:** (b). The refusal: none.
- **Pinned by:** `Lower_linalg › eigh › v diag w vᵀ reconstructs a`, whose
  upper triangle is garbage, `› NaN in the lower triangle is NaN`, `› norms
  past the dtype's range, and subnormals`, `› graded, clustered, dominant
  and Gram spectra converge`, `› each matrix's results are its own, bit for
  bit`, `› compiled in a scan's step`; `Lower_linalg › Nx's values alone
  compiled are eager's`.

### L9. Block scales multiply each element in the accumulator

- **Reference:** none in `Tensor`. `llm/gguf.py:30` (`ggml_data_to_tensor`)
  decodes a block-scaled weight into a `float32` tensor, each element times
  its block's scale (MXFP4 `:172`, Q8_0 `:64`), which `mixin/op.py:389`
  (`dot`) then multiplies.
- **Raven:** `lower_reduce.ml` (`entered`, `blocks`, `power`,
  `bfloat16_values`, `contract`).
- **Differs:**
  - Each element is stored into the accumulator and multiplied there by its
    block's scale, read into the accumulator, rounded once; `float64`
    included. tinygrad's decode computes in `float32`.
  - Code 255 makes its block NaN. tinygrad's MXFP4 decode reads 255 as
    `2^127` times twice the element, infinite unless the element is `±0` or
    `±0.5`.
  - A `float4_e2m1fn` element with a code scale in `float32`, against a
    `bfloat16` operand, enters as the `float32` of its `bfloat16`, the same
    value, so that both operands take tolk's `bfloat16` tensor cores. Where
    the renderer's multiplies keep subnormals at full rate
    (`Tolk.Renderer.t.full_rate_subnormals`: CUDA and NV), that `bfloat16`
    is built in `bfloat16` (`e2m1_bfloat16`): the code's bits placed as the
    code times `2^-126`, times `2^126`, times the scale's `bfloat16`, each
    step exact. Elsewhere it is rounded from the `float32` product: codes
    `±0.5` pass through the subnormal `2^-127`, which Metal may flush and
    x86 multiplies slowly.
  - A scale with an accumulator other than `float32` or `float64` is
    refused, and the program runs uncompiled.
  - Where the shape takes a tensor core (`Heuristic.core_fits`, with integer
    codes that the other operand's narrow float holds exactly and a `Value`
    scale running along every contracted axis but the last), the scale
    multiplies each block's partial sum instead of each element
    (`partial`): `x q`, exact in `float32`, is what a core multiplies.
- **nx:** `nx_kernel.mli`, `scale`: code `e` scales by `2^(e - 127)`, 255
  makes it NaN; Contraction: the library states which a scale multiplies,
  each element rounded once into the accumulator among them.
- **Class:** rounded sum: `Nx.contract`'s bound with `K + 1 + s` for `s`
  scaled operands; the partial form's `c + B` roundings for `c` values a
  block and `B` blocks are within it, barring a partial sum's overflow or
  underflow before its scale. An infinite scale may give an infinity where
  the flat form gives a NaN, and a zero sum after an `init` of `-0.` may be
  `-0.` (`rune.mli`'s Numerics).
- **Reason:** (b). The partial form: (d) by `prefill-q8_0/512`, measured as the
  former `GptOss/prefill-512-Q8_0` (random weights), a row whose baseline waited
  for the next scheduled re-record: on an RTX 5000
  Ada a 512-token prefill at Q8_0 of 24 blocks takes 104.8-107.1 ms against
  209.8-214.6 (3 interleaved rounds under the timing and GPU locks), its q, k,
  v and out projections on bfloat16 cores instead of streaming decoded
  blocks; a decode step keeps its programs and its 7.3 ms. The
  `bfloat16` entry: none, and no bench row times it now. Its build in
  `bfloat16`: (d) by `prefill/512`, measured as the former `GptOss/prefill-512`
  and `GptOss/prefill-12` (random weights), their wall baselines then pending
  the scheduled re-record: on fudge's RTX 5000 Ada, three interleaved rounds,
  the prefill takes 49.9 ms at 512 tokens against 54.1 rounded from
  `float32`, 26.6 at 12 against 29.6, 30.5 at 64 against 31.5, and the
  decode step 8.60 against 8.74, words equal; with tolk's byte words
  (tolk D482) 48.3, 26.7, 29.9 and 8.60. A decode free of subnormal
  operands, by a select for codes `±0` and `±0.5`, lost two thirds of the
  kernels' gain (the gate and up product at 512 tokens 888 us against 831,
  919 rounded from `float32`). The refusal: none.
- **Pinned by:** `Lower_reduce › contractions › scaled float contractions
  hold their bound`, which covers a NaN code; `Lower_reduce › work › a scaled
  float4 Rows contraction's work is one slice's`; `Lower_reduce › cases › a
  contraction scaled in int32 is not lowered`; `Jit › Numerics › an MXFP4
  product is within its bound of the exact one` on the host and `Jit_gpu ›
  products › an MXFP4 product is within its bound of the exact one` on a GPU,
  each over `bfloat16` operands and scale bytes up to 255; `Jit › Numerics ›
  an MXFP4 product of bfloat16 rows decodes each code at each scale exactly`
  and its `Jit_gpu › products ›` twin, every code at scale bytes 0, 1,
  126-128, 254 and 255, bit for bit; in the partial
  form on a GPU, `Jit_gpu › quantised products ›` `a NaN scale reaches
  exactly the outputs that read its block, the others eager's bits` (scales
  varying by row and block), `a weight of no blocks sums no term` and `a
  Value scale on the first operand in the partial form` (batch axes, random
  scales, within the bound).

### L10. Fourier transforms by prime factors

- **Reference:** none.
- **Raven:** `lower_fft.ml` (`twiddle`, `table`, `line`, `butterfly`,
  `dense`, `bluestein`, `c2c`, `r2c`, `c2r`).
- **No source:** a line of `n` points is `p`-point transforms of `n / p`
  interleaved lines, `p` its least prime factor, then twiddles and the
  shorter lines (Cooley and Tukey). A 2-point stage is a butterfly, a `p` up
  to 250 a sum over the `p × p` twiddle table, and a larger `p` Bluestein's
  convolution over the least power of two at least `2p - 1`. Each stage is
  stored apart: one kernel per prime factor. A twiddle's parts are sines of
  arguments at most `π/2`, from `4k = q n + s`, exact at whole quarter turns,
  by `nx_sin_near` (`Lower_real.sin_near`), nx's sine without the reduction
  past `2^15` or `2^28` that no such argument reaches.
  `r2c` transforms its points as complex numbers along the last axis first
  and keeps bins 0 to `n/2`. `c2r` completes the bins by `conj X[n - k]`,
  bin 0's and an even `n`'s bin `n/2`'s imaginary parts set to `+0.`, and
  keeps the real parts. An infinite point makes NaN results where it enters.
- **nx:** `nx_kernel.mli`, `direction`, `c2c`, `r2c`, `c2r`.
- **Class:** stated bound: `lower_fft.mli`'s.
- **Reason:** (b).
- **Pinned by:** `Lower_fft › transforms › complex transforms hold their
  bound`, `› real transforms hold their bound`, `› real inverse transforms
  hold their bound`, which cover transforms of no point, odd and mixed
  factors and a prime factor above 250.

### L11. Attention folds its keys in kernels of its own

- **Reference:** `mixin/rand.py:300-329` (`scaled_dot_product_attention`:
  the scores' product in float32, cast to the query's dtype, `softmax`,
  then the product with the values, each a kernel and the scores stored).
- **Raven:** `lower_attention.ml` (`lower`, `core`, `plan`, `classes`,
  `skipping`, `run_tiles`, `combine`, `dplan`, `delta_kernel`,
  `derivative`, `linear`).
- **Differs:** one kernel folds each query row over its keys in tiles of
  up to 64 keys, the fewest the unit's steps allow that hold its keys,
  with a running maximum, sum and accumulator in base 2 (online softmax),
  never storing a score; the rows of a group of query heads share each
  tile of keys. Its code is bounded by its tiles: it loops over
  the head's dimensions, on a tensor core the keys' in chunks of at most
  128, where a workgroup holds a block of at most 128 of the values'
  columns in registers and computes the tile's scores for itself. On a
  target whose tensor core of a narrow
  float's products into float32 chains its accumulator into its own
  operand, float16 and bfloat16 attention computes both products on the
  core and rounds each weight once to the values' dtype: CUDA's from
  sm_75 and Apple's chain it as their left operand; RDNA 4's and CDNA's
  as their right, so the kernels name the transposed core
  (`Tc.transpose`) and give the hardware each product's operands in the
  other order. sm_75's core runs here only on an sm_89 GPU, in kernels
  rendered for sm_89 with sm_75's cores; CDNA's runs on no machine here.
  Their chain is correct wherever their products are. A tile the mask's
  ranges over the tile's pairs hide is skipped; one they leave unknown
  runs where a workgroup's vote finds a visible pair. On a GPU a launch
  starts each batch row's workgroups a causal mask leaves the most pairs
  first, the last rows' and the first keys', over its heads. Few
  workgroups split each row's keys into runs, folded in order by a second
  kernel. A host computes the call as L13 says.
  Reverse mode on such a core, for keys and values whose sums take at
  most four blocks of columns, to 352 dimensions on CUDA, with no float
  capture or page table, runs three kernels in
  place of tinygrad's differentiated composition, which stores the
  scores and the weights: [δ = ō·o - l̄se] by rows, [q̄] by query rows
  over their keys and [k̄] and [v̄] by keys over their group's rows, each
  weight recomputed from [lse], the weights and the scores' cotangents
  rounded once to the operands' dtype for their products, no atomics; on
  CUDA a tile of rows of whole 16-byte words is copied into workgroup
  memory under the products of the tile before it;
  past a budget of a thread's registers, at 144 dimensions on CUDA, [k̄] and
  [v̄] run in a launch each, and a sum that alone passes it, past 224, in
  such blocks, a block a workgroup.
- **nx:** `nx_kernel.mli` (attention: the pair program, visibility,
  [o] and [lse]), `nx.mli` (`attention`: the bound, the weights rounded
  once to [v]'s dtype for float16 and bfloat16, and a skipped hidden key's
  non-finite value).
- **Class:** stated bound: `nx.mli`'s, with `rune.mli`'s compiled
  `Nx.logsumexp` for [ε]; the derivative's, `rune.mli`'s Attention
  numerics.
- **Reason:** (b): nx states attention as one operation over pairs whose
  kernels store nothing of the pair loop's shape; tinygrad's composition
  stores the scores and computes the weights in the query's dtype, which
  nx's bound does not allow. (d): rune's `Cuda/attention/*` rows on
  fudge's RTX 5000 Ada, the composition against these kernels, three
  interleaved rounds: bfloat16 8 heads of 2048 rows of 64, 2.46-2.49 ms
  to 110-115 us full and to 90-92 us causal; 4096 causal 10.94-10.97 ms
  to 276-277 us, in a window of 128 keys 10.93-10.96 ms to 60-61 us;
  float32 2048 full 2.81-2.84 to 1.62-1.63 ms; a decode step of 8 heads
  over 4096 keys 52-55 to 15 us in bfloat16 and 52.3-53.5 to 54.8-55.0
  us in float32, a row a thread folding 128 runs of 32 keys whose
  combine is a second launch of about 4 us; gpt-oss's decode, 64 heads over 8, 315-319 to 15-16 us, and
  kaun's former `GptOss/prefill-512` (random weights) 163.4-163.6 to 144.8-145.8
  ms. The gradient of a loss over 8 heads of 2048 bfloat16 rows,
  `Cuda/attention/jit-grad-bf16-8x2048x64-*`, six rounds against the
  differentiated composition: 2.31-2.56 ms to 548-567 us full and
  2.27-2.34 ms to 415-417 us causal; 128 dimensions, about 2.8 ms to
  about 1.3 ms, three to five runs on a loaded machine. On mochi's RTX
  5000 Ada, two columns of a staged row to a load and each tile's copy
  under the one before took its kernels from 537 to 356 us full and 404 to
  316 causal, and at 128 dimensions 1176 to 777 and 807 to 619.
- **Pinned by:** `rune attention › jit within nx's bound of a float64
  reference › every dtype`, `› heads of 36 to 1024 dimensions, against the
  composition` ; `Lower_attention › a kernel's code › is bounded by its tiles,
  whatever its head`; `Rune.jit on a GPU › attention › jit holds nx's bound
  against a float64 reference`, `› its compiled gradient holds rune's bound
  against a float64 reference`, `› its gradient mapped by vmap holds rune's
  bound against a float64 reference`, `› heads of 36 to 1024 dimensions hold
  nx's bound against the composition`, `› their gradient holds rune's
  bound against the composition's`, `› the gradient of heads summed in
  blocks of columns holds rune's bound against the composition's` ;
  `Lower_attention › a kernel's code › is bounded by its tiles, whatever its
  head`; the rows above.

### L12. On the process's own host a matrix routine is nx's

- **Reference:** `mixin/op.py:1838`, `:1856` (`qr` and `svd`, composed on every
  device).
- **Raven:** `lower_linalg.ml` (`hosted`); `compile.ml` (its `Linalg` case).
- **Differs:** on a device whose work is this process's code
  (`Rig.runs_on_host`), every routine is one kernel that calls nx.cpu's at its
  address, over the whole batch, at every dtype nx.cpu takes. L2 to L6 and L8
  hold on the other devices: a GPU, or another machine's host, which holds no
  such address. The address is a variable of the program, and the kernel's
  source holds the digest of the entry's header, so that a kernel kept on disk
  serves another process and is compiled again where the entry changes. The
  entry answers whether memory ran out, a check of the program.
- **nx:** `nx_kernel.mli`, the matrix routines.
- **Class:** exact.
- **Reason:** (b).
- **Pinned by:** `Linalg › *`; `Rune.jit on another machine's host › a matrix
  routine is the lowering's, not this process's`; `Rune.jit over several devices
  › loops › eigenvalues and singular values of matrices that stop apart`.

### L13. On a host attention is its composition

- **Reference:** `mixin/rand.py:300-329`, as L11.
- **Raven:** `compile.ml` (`defaulted`, `composed`); `attention.ml`
  (`forward`, `blocks`, `spans`, `all_pairs`, `pieces`).
- **Differs:** a host, which has no workgroup memory, computes a call of a
  row, a key and a key head as the reference composes it, by contractions
  and maps of the pair loop that store its scores: the scaled scores,
  the row's `lse = m + log Σ exp (x - m)` over the seen pairs, `m` their
  greatest score, `-∞` where none is seen, each weight `p = exp (x - lse)`,
  `0` where the pair is hidden or dropped, then `o = Σ p v`. Unlike the
  reference's, the scores and weights stay in the accumulator, and the call
  returns `lse`, which its derivatives read. A dense call of at least 128
  query rows whose program hides keys by their positions alone, as a causal
  mask does, splits its rows into at most 8 blocks of at least 64, each
  computed over the keys its rows may see, found by the ranges of the
  program's output 0 over blocks of rows and keys, as the tiles of L11 are
  classed, every load at its dtype's whole range. A call of no pair is
  L11's.
- **nx:** `nx_kernel.mli` (attention).
- **Class:** stated bound, L11's.
- **Reason:** (b) for the accumulator and `lse`. (d): against the host
  lowering, interleaved on mochi with 10 threads,
  `Attention/jit-f32-8x512x64-causal` 2.29 to 1.28 ms in blocks of rows,
  `Attention/jit-f32-decode-8x4096x64` 86.1 to 55.5 us,
  `Jit/rope-in-attention-512x128` 259.8 to 210.2 us and kaun's
  `Attention/causal-8x256x64-grad-compiled` 982 to 827 us.
- **Pinned by:** `rune attention › jit within the bounds of eager › *`,
  `› jit within nx's bound of a float64 reference › *`, `› starts and rows
  › compiled within the bounds of eager`.
