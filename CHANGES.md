# Changelog

All notable changes to this project will be documented in this file.

- Only document user-facing changes (features, bug fixes, performance improvements, API changes, etc.)
- Add new entries at the top of the appropriate section (most recent first)

## [1.0.0~beta1] - Unreleased

### General

- gpt-oss reads a `config.json` saved by transformers 5, its rotary schedule
  under `rope_parameters` (`Gpt_oss.config_of_json`); it refused one.
- The packages' guide pages and READMEs are quill notebooks, each cell's
  answer stored under it, and no package needs `mdx` for its tests.
- No package depends on `conf-clang`, for its tests either, since it fails to
  install on many systems. Where no Clang compiles, each test that compiles for
  the CPU skips and names why (`Tolk_engine.compiles`).
- raven's packages need dune 3.22. Under dune 3.21, `dune build -p <pkg>
  @runtest` also ran other packages' cram tests, which failed.
- brot, lz and munin build on OCaml before 5.5: release builds, which
  opam's are, no longer pass OCaml 5.5's `-set-runtime-default` flag.
- Each package declares the oldest OCaml it builds with: brot and lz 5.2,
  munin 5.4, which matrix needs, and the others 5.5, which the
  polymorphic parameters of rig, nx, rune and vega need. talon, tolk, hugin,
  norn and jera declared 5.2, and lz 5.5.
- **Breaking:** aion's `Roar` draws each object's order with
  `Nx.Rng.permutation_at`, where it sorted `float64` uniforms, and holds the
  temperature at `float32`, so `Roar.start` and `Roar.step` compile for a
  device without `float64`, as Apple's GPUs are. An order from a key
  changes.
- **Breaking:** `sowilo` is removed. `mynd`, in `contrib/mynd`, replaces it;
  its `CHANGES.md` maps each `sowilo` value to its replacement.
- **Breaking:** aion's `Codecs.decode` decodes a one-token scalar's `[b; 1]`
  tokens to `[b]` values, and redshift's class 1024 to NaN, where it raised.
  New `Scalar.values` and `Image.side`.
- **Breaking:** aion's commands compile by `Rune.jit` on the devices
  `--device` names as `Rig_gpus.open_all` reads them, `cpu` by default, and
  `--eager` computes eagerly. `--device cpu-jit` is gone: `--device cpu`, and
  no `--device`, now compile, where they ran eagerly. `--device` takes a comma
  list of devices. A run that keeps no object writes every entry with no rows,
  such as `embedding` of shape `[0; width]`.
- **Breaking:** gpt-oss's `main.exe` compiles its decode step on the host
  when `--devices` names none, where it ran eagerly; `--eager` runs it
  eagerly. `--devices` takes `cpu`, as `Rig_gpus.open_all` reads names.
- **Breaking:** tessera's commands compile by `Rune.jit` on the devices
  `--device` names as `Rig_gpus.open_all` reads them, `cpu` by default, and
  `--eager` computes eagerly. `--device cpu-jit` is gone: `--device cpu`, and
  no `--device`, now compile, where they ran eagerly. The bench reads
  `TESSERA_DEVICE` so, `cpu` by default, compiled unless `TESSERA_EAGER` is
  set.
- The gpt-oss example moves to `apps/gpt-oss`, the first of raven's apps. Its
  validators become tests in `@apps/runtest`; `main.exe` is the chat and
  takes `--repo`, `--devices`, `--prompt`, `--count` and `--show-analysis`.
- **Breaking:** nx and the packages built on it require OCaml 5.5 or later;
  alpha3 required 5.2.
- `nx-oxcaml` moves to its own repository,
  <https://github.com/raven-ml/nx-oxcaml>, and raven no longer ships it. Raven
  now uses OCaml 5.5 syntax and the newest OxCaml compiler is based on OCaml
  5.4, so the backend cannot build in this tree. It builds against the `nx`
  1.0.0~alpha3 release until OxCaml supports OCaml 5.5.
- **Breaking:** a structure of arrays is an OCaml type with one `walk` over
  an `Nx.Ptree.Walk` cursor, described by `Nx.Ptree.instantiate (module M)`
  and combined with `Nx.Ptree.tensor`, `pair`, `list`, `option` and `nest`.
  `[@@deriving ptree]` (`ppx_ptree`) derives the walk.
  - It replaces `Kaun.Ptree.t`, a dynamic tree of tensors, lists and dicts,
    whose `map`, `map2`, `fold` and `flatten` are `Nx.Ptree`'s.
  - Rune's transformations take descriptions: `Rune.grad p f x`, `vjp p q`,
    `jvp p q`, and `jit` and `vmap` on a signature
    `Nx.Ptree.(p @-> returns q)`.
  - Kaun's layers export their walk, as `Kaun.Linear.walk`, and a decoder's
    caches are `Nx.Ptree.list (Nx.Ptree.instantiate (module Attention.Cache))`.
  - `Kaun.Checkpoint.save` and `load` are `Nx_io.Archive.of_value p` and
    `to_value p ~like` with an `Nx_io` save or load. `load` cast entries and
    ignored extra keys; `to_value` raises `Failure` on both.
  - Vega's optimiser states are structures: `Vega.sgd_ptree p`,
    `adam_ptree p` and `lbfgs_ptree p`, and `Vega.Loss_scale.walk`.
- `fehu` moves to `contrib/`. It is its own
  dune project with its own version, builds against `main`, and sits outside
  the 1.0 API commitment. Changes to `fehu` are now
  recorded in `contrib/fehu/CHANGES.md`. The `raven` package no longer
  installs `fehu`; install it by name.

### Rig (new)

- `rig.cuda` copies out of the GPU on a stream of its own
  (`rig_cuda_copy_out`), so a read of one step's value no longer waits for
  the next step's work. In a loop of 130 ms of GPU work and 65 ms of host
  work a step, `Nx.item` of step s − 1 after submitting step s took 178 ms a
  step, and now 130 ms.
- A copy out of a device into memory the host pages (`Rig.Buffer.copy`,
  `Rig.Buffer.submit_copy`, `Rig.Buffer.blit_to_bytes`) waits for the work
  that writes its source and no later work where the driver has a `copy_out`
  and a `copy_out_wait`, new optional functions of `struct rig_driver`
  (`Rig_edge`): the driver fills one staging half beside its queues while the
  host moves the other. It ran on a queue, after every value submitted before
  it.
- On `rig.cuda`, `Rig.Point.wait` for a value returns once its work and the
  work before it are done, while later work runs. A commit wrote the timeline
  word after the last value submitted, so a wait waited for all of them. Each
  submit of parts or waits now writes the word on a stream of its own, three
  driver calls where it made one: about 1.35 us more host time per submit, on
  a loaded machine. A compiled step submits few values.
- `Rig.Point.wait` states Metal's bound: a wait for a value also waits for the
  rest of its command buffer, at most 255 values.
- Add `rig`, which runs work on GPUs from OCaml through Metal, CUDA, NVIDIA's
  and AMD's kernel drivers, or no kernel driver on Linux, and orders the work
  of every device by the memory it uses (`Rig.submit`, `Rig.Buffer.copy`).

### Norn

- A site or factor that `Norn_model.v` or an interpreter refuses raises inside
  the model, so its `Fun.protect`, `try` and `Mutex.protect` run.
- New `norn.top`, whose `Norn_top.observe` and `Norn_top.observe_bij` count
  the tensors a distribution or a bijector holds of its caller that have
  ended. It installs them with `#install_observer` where the toplevel has it,
  as a notebook's runner does, so a session holding a distribution restores.
- `Gaussian.t` is a private record: `mean`, `scale`, `directions` and
  `variances` read the representation the module's documentation states.
- `Dist.cauchy`, `Dist.half_cauchy` and `Dist.student_t` give a finite
  derivative in `scale`, under `Rune.grad` and `Rune.jvp` alike, far in their
  tails at scales near the least normal float, as `1e-308`, where it was `inf`.
- `Dist.mvn` refuses parameters other than float32 and float64 at the call,
  naming itself, where nx's triangular solve raised at the first eliminator.
- `Norn_model.reparam` and `Norn_model.noncentre` no longer raise on a model
  whose parameter leaves its domain at zero coordinates, and
  `Norn_model.constrain` and `Norn_model.unconstrain` name the site where a
  parameter is outside its domain.
- `Dist.sample` keeps a draw of `uniform`, `exponential`, `half_normal`,
  `half_cauchy`, `lognormal`, `gamma`, `inverse_gamma`, `beta` and
  `truncated` inside the open support: a draw that rounded onto a bound, as
  one in a few hundred does at bfloat16, had log density `-inf`.
- `Dist.student_t` keeps a finite log density far in its tails, where
  `(x - loc) / scale` or its quotient by `√df` overflows, or `scale √df`
  underflows: at `x - loc = 1`, `scale = 1e-310` and `df = 1` it was `-inf`
  and is now `-714.9`. Its derivatives stay finite where `scale √df`
  overflows.
- `Summary.of_weighted` computes the mean, standard deviation, error and
  effective size over the draws of positive weight only. A draw of weight
  zero entered the sums times zero, which gave NaN beside an infinite
  quotient and lost digits as the mean's anchor: draws `1e300; 1; 2; 3` with
  the first of no weight had the mean `0`, where it is `2.25`. With no weight
  positive every column is NaN.
- A refusal that names a tensor at the root of the structure names it as
  "the draws", "the ranks", "the values" or "the precision", where
  `Diag`, `Draws.v`, `Draws.append`, `Summary.of_weighted` and
  `Gaussian.of_precision` wrote an empty field, as in
  `Norn.Diag.rank: : 2400 draws`. `Draws.append` refuses draws of other
  visits naming itself, where `Nx.Ptree.map2` raised. `Summary.v` refuses
  `~superchains:1` as fewer than 2, where it said 1 does not divide the
  chains.
- `Gaussian.sample`, `Gaussian.log_density`, `Gaussian.variance` and
  `Gaussian.pp` refuse Gaussians stacked on a leading axis, as a fit holds
  them, naming themselves. They read the stack's axis as the directions':
  `variance` of a stack of rank-1 Gaussians summed their terms, `pp` printed
  the stack's length as the rank, and the others raised from Nx.
- `Smc.init` refuses a likelihood of `-inf` at every particle. The first
  `Smc.step` raised in its place, naming `Norn.Weighted.resample`.
- `Nuts.init`, `Hmc.init`, `Nested.init` and `Smc.init` refuse a start whose
  float tensors have two dtypes, as the fits do. Their moves cast every float
  tensor to the density's dtype and back, losing digits with no error.
- `Dist.lkj_cholesky` of a vector of concentrations reads one matrix as each
  concentration's: its factors summed the matrix's terms across the
  concentrations, or raised for `n` other than their number.
- `Hmc.warmup` starts the trajectory length at its first step size, as ChEES
  does (Hoffman, Radul and Sountsov 2021, Algorithm 1). It started from the
  state's length, and ChEES's criterion has several maxima on a Gaussian, so a
  length of 10 settled near 13 where the first maximum lies at 1.12.
- `Dist.truncated` keeps its quantile and draws inside the base's support
  where a bound lies deep in a tail: a gamma truncated above at `1e-130` gave
  the quantile `-1e-129` at `p = 1e-12`, where it is `1.6e-135`.
- `Weighted.resample` never copies a draw of weight zero. A point that
  rounding put at or past the end of the cumulative weights took the last
  draw whatever its weight: 100000 float32 draws copied a draw of log weight
  `-inf` at about one key in 700. It refuses weights none of which is
  positive, whose draws it chose arbitrarily.
- `Summary.v` and `Summary.of_weighted` give a finite mean and finite
  quantiles for draws near the largest float, where the sum of the draws or
  the difference of two of them overflowed: draws of `±1e308` had the median
  `inf`. The interface states what holds over the float range.
- `Gaussian.pathfinder` and `Gaussian.vi` refuse a start with no float element
  before they differentiate the density. They raised from `Rune`'s gradient,
  naming `Rune.value_and_grad_aux`.
- `Diag.rank` refuses `float4_e2m1fn` draws of more than 4 draws, whose
  counts the dtype cannot hold, as it refuses other float dtypes. It returned
  a rounded rank.
- `Diag.rank_uniformity`'s p-value takes in every count whose pointwise
  p-value equals the farthest count's, as its interface's "at least as far"
  states. Rounding left some of them out, so the p-value of uniform ranks came
  out low: 0.125 for three ranks at 0 of one draw, where it is 0.25.
- An exception a `Norn_model` model raises leaves `Norn_model.v` and every
  interpreter run eagerly with the backtrace of its raise, as `v`'s interface
  states. It started at the effect handler, which hid where the model failed.
- `Dist.normal`, `Dist.half_normal` and `Dist.lognormal` keep a finite log
  density where `z²` overflows and `-z² / 2` does not: at float16, `Dist.normal`
  gave `-inf` at `z = 300`, where the log density is `-45000.9`.
- `Gaussian.pathfinder` and `Gaussian.vi` refuse a start whose float tensors
  have two dtypes, as `pathfinder`'s interface stated. `vi` cast them to the
  density's dtype and back, losing digits with no error; `pathfinder` raised
  naming `Jera.Minimize.iterates`.
- `Nuts.init`, `Hmc.init`, `Ensemble.init`, `Nested.init`, `Smc.init`,
  `Gaussian.pathfinder` and `Gaussian.vi` evaluate the density on chain 0
  alone and on chain 1 alone, and refuse it where either row differs: a read
  of the other chains through their mean, largest or median changes it. They
  evaluated it on the chains reversed, which none of those reads changes.
- **Breaking:** `Norn_model.log_prior` and `Norn_model.from_prior` take the
  observations, as `log_prior m y` and `from_prior m y ~n k`, and answer the
  observed sites with them. A latent site that reads an observed value was
  scored at zero data and drawn from simulated data, so `log_density` was not
  `log_prior + log_likelihood`, and `Smc` and `Nested` started from draws of
  another prior than the one they weighed.
- The open supports of `Dist.exponential`, `Dist.half_normal`,
  `Dist.half_cauchy`, `Dist.uniform` and `Dist.truncated` exclude their bounds,
  as `Support` states: a value on a bound has log density `-inf`, where it was
  finite. `Dist.gamma ~concentration:1.` and `Dist.exponential`, one
  distribution, disagreed at `0`.
- `Nested`'s evidence stops `Remaining infinity` while every point found has
  likelihood `0`, where it gave `Remaining nan`.
- `Smc`'s next temperature keeps half the effective sample size of the
  smallest step, the number of particles whose likelihood is not `0`. With
  more than half the particles at likelihood `0` no temperature kept half of
  all of them, and a step stayed at its temperature.
- **Breaking:** `Nuts.init`, `Hmc.init` and `Ensemble.init` refuse a start
  where the density is `-inf` at a chain, naming the chain, and a position
  holding a tensor that is not of a float dtype, naming its path. From a
  `-inf` start NUTS weighed its first leaves with NaN; an integer tensor was
  carried unchanged, so every draw held its start value.
- `Support.pp` prints an empty integer interval as `{}`: one whose upper bound
  lies two or more below its lower raised `Invalid_argument "List.init"`.
- `Dist.coords` and `Dist.standardize` check the parameters, as the other
  eliminators do: `Dist.standardize (Dist.normal ~loc ~scale:(-1.))` raised
  nothing and returned a bijector of negative scale.
- `Evidence.information` of a run that stopped short of `β = 1` is the tempered
  posterior's divergence from the prior, `β E (ln L) - ln Z_β`. It was `E (ln
  L) - ln Z_β`, which is negative at small `β`: `Smc.evidence` of an `init` state
  gave the prior mean of `ln L` where the divergence is `0`.
- `Ensemble.step` names the walker at which the density is NaN or `+inf`. It
  named a row of the shuffled half the density was called on, another walker.
- `Dist.cauchy` and `Dist.half_cauchy` keep a finite log density far in their
  tails, where `(x - loc) / scale` squared or itself overflows: at `x - loc =
  1` and `scale = 1e-160` it was `-inf` and is now `-369.6`.
- `Nested` and `Smc`'s slice moves compute each trip elementwise, with the same
  results bit for bit: a compiled `Smc` slice step takes about half the time.
- The scores of `Dist.gamma`, `Dist.inverse_gamma`, `Dist.beta` and
  `Dist.dirichlet` keep their digits where a concentration lies far below its
  mean count: `Dist.beta ~a:1e8 ~b:1.`'s score in `b` at `0.5` was off by
  `1.6e-9`, an error that grew with the mean count.
- `Dist.gamma`, `Dist.inverse_gamma`, `Dist.beta` and `Dist.dirichlet` no
  longer give a log density of `-inf`, and infinite scores, where a
  concentration below about `1e-16` meets a mean count that rounds to zero,
  as `Dist.gamma ~concentration:1e-20 ~rate:1e-19` does at `1e-305`.
- Norn's messages and `Support.pp` write each float as the shortest decimal
  that reads back; `Summary.pp`, `Summary.pp_finding` and `Evidence.pp` keep
  their digits, rounded once, ties to even. The text is the same on every
  system, where Windows wrote `2e+006`, and 1.125 to two decimals as `1.13`.
- Eager `Nuts.step` allocates half the words and runs half the operations per
  leapfrog step: a leaf merges only where it completes a subtree. Compiled
  steps and builds measured faster, times pending. Draws are unchanged.
- `Dist.quantile` computes the beta's quantile, by `Nx.betaincinv`, where it
  raised, and `Dist.truncated` takes the beta.
- `Evidence.expectation`'s nested-sampling error, which counted the volumes'
  noise twice, comes from runs resampled by lineage, and each error widens by
  Student's t over the new `Evidence.effective_groups`.
- Add `Dist.von_mises`, `Dist.lkj_cholesky`, `Dist.truncated` and `Dist.hmm`,
  a hidden Markov model's observations with its states summed out.
- `Dist.membership` replaces `Dist.mixture_membership` and gives an HMM's
  per-step state posteriors as well as a mixture's components'.
- `Dist.quantile` of `Dist.cauchy`, `half_cauchy`, `half_normal` and `laplace`
  keeps its digits in the tails: cauchy's at `p = 1e-12` was off by 1.4e-5.
- Add `Support.Less` and `Bij.less`, the reals below a bound. `Norn_model`
  names such a support `(-inf, b)`, where it read as the reals.
- `Dist.gamma`, `Dist.inverse_gamma`, `Dist.beta`, `Dist.dirichlet` and
  `Dist.student_t` compute their log densities in Loader's form, within a
  stated bound: a float32 gamma(1e7, 1e7) read 0 at 1 for 7.14.
- `Dist.dirichlet` reads a point within rounding of the simplex as `x / Σ x`.
- `Summary.v`, `Summary.of_weighted`, `Diag.mcse_mean` and `Diag.loo`'s `se`
  compute spreads over the draws' scale: draws 1e-200 apart no longer get an
  `sd` of 0 and draws 1e200 apart an infinite one, the error scales with the
  draws and `ess` no longer depends on their scale.
- Add `Gaussian.pathfinder` (Pathfinder), `Gaussian.vi` (ADVI over a factor
  covariance of any rank) and `Gaussian.importance`, whose weighted draws'
  `Diag.psis` `k̂` says whether a fitted Gaussian holds.
- The log masses of `Dist.poisson`, `Dist.binomial` and `Dist.neg_binomial`
  use Loader's saddle-point form and state their bound: at float32 and
  counts near 10^6 the old sums of log-gammas were off by up to 0.8 nats.
  float16 and bfloat16 compute them at float32. They stay exact at logits
  whose sigmoid underflows, and their scores finite at means down to the
  least subnormal.
- `Dist.quantile` of `Dist.laplace` has the derivative `2 scale` in `p` at
  the median, where it was `0.`.
- The gradient of `Dist.binomial` and `Dist.bernoulli` in a logit of
  exactly `0.` is the score, where it was `0.`.
- Add `Diag.psis`, Pareto smoothed importance weights with each set's `k̂`,
  and `Diag.loo`, leave-one-out cross-validation of pointwise log likelihoods
  (`Norn_model.pointwise` over draws) with each point's `elpd_i` and `k̂`.
- Add `Summary.of_weighted`, the summary of `Weighted.t` draws; its
  `Pareto_k` finding, new in `Summary.finding`, judges the weights.
  `Summary.concat` raises on summaries whose columns differ.
- `Dist.quantile` computes the quantiles of `Dist.gamma` and
  `Dist.inverse_gamma`, which raised, with first derivatives in `p` and the
  parameters that stay finite wherever the exact ones are.
- Add `Dist.binomial ~trials ~logits`, the count of successes in `trials`
  trials of probability `sigmoid logits`, `trials` an `int32` tensor.
- Every type carries its values' device set: `('u, 'f, 'd) Nuts.state`,
  `('f, 'd) Bij.t`, `('x, 'f, 'd) Dist.t` and the like. Samplers make their
  state beside the position; `Dist.placement` is where a distribution makes
  its values, and a model lies where its run's values do, refusing a site or
  a factor on another set.
- `Nuts` runs chains cut across devices. `Hmc`, `Ensemble`, `Nested` and
  `Smc` raise on a position cut across devices, since they read across chains.
- `Gaussian.diagonal`, and `of_precision` without `~low_rank`, raise when the
  mean holds no tensor, as they have no set to make the variances on.
- `Summary.columns` are host values.
- **Breaking:** a density from `with_gradient` whose function reads its values
  no longer runs in any sampler. Samplers trace their transitions, and a rule
  reads values only where `Rune.custom_jvp` runs it on values.
- `Dist.support` of `Dist.transform (Bij.interval ~low ~high)` with
  per-element bounds holds every element's values. It mapped the base's
  support through the lowest `low` and the highest `high`.
- `Norn.Nuts`, `Norn.Hmc`, tempering's moves and nested sampling's slice
  moves work on one row per chain instead of per tensor of the position: a NUTS
  leapfrog step compiles to 210 kernels instead of 760 on eight schools, and
  compiles and runs faster. The momenta's random draws change.
- Add `Norn.Evidence.expectation`, a posterior expectation under an
  evidence's sample with its standard error: the shrinkage noise of nested
  sampling's weights and the sampling error of independent groups of draws,
  the lineages `Norn.Nested.state` now tracks or tempering's chains.
- Add `Norn.Smc`, waste-free tempered sequential Monte Carlo, which returns
  an `Evidence.t`. Particles move by Hamiltonian transitions (`Hmc`, the
  default) whose step size and length are tuned between temperatures, or by
  slice steps (`Slice`) for a likelihood without a derivative.
- Add `Norn.Nested`, nested sampling by slice moves on the prior, which
  returns an `Evidence.t`; a spent budget returns the estimate with the nats
  the live points could still add.
- Add `Norn.Ensemble`, ensemble sampling by the affine-invariant stretch
  move, without derivatives: walkers in independent ensembles move in two
  halves, one density evaluation per moving walker per transition.
- Add `Norn.Evidence`, an estimate of the evidence `ln Z` with its error,
  information and weighted posterior sample, and why its run stopped
  (`Evidence.stop`): a spent budget is a result, not an error.
- Add `Norn.Weighted`, draws with log weights, with Kish's effective sample
  size `ess` and systematic `resample`.
- Add `Norn.Hmc`, Hamiltonian Monte Carlo whose chains share one step size,
  trajectory length and geometry, so every chain takes the same number of
  leapfrog steps; `Hmc.warmup` tunes the length by ChEES.
- **Breaking:** norn is a core package again, rewritten around log densities
  over the caller's structures batched over a chain axis: `Norn.Dist`,
  `Norn.Bij`, `Norn.Gaussian`, `Norn.Nuts`, `Norn.Draws`, `Norn.Diag`,
  `Norn.Summary` and the model language `norn.model` replace the flat-vector
  `Norn.hmc` and `nuts`.

### Hugin

- `Hugin.save` writes the figure beside the file and renames it over it: a
  save that fails or is interrupted leaves the old file as it was, where it
  truncated it first. It now replaces a link at the path, and the new file has
  the permissions `0o666` less the umask.
- `Hugin.pp` names a figure by its title, or by the kinds of its marks when it
  has none, as `Figure of line marks`, in place of `hugin figure`, so a
  notebook's text for the figure says what it shows. `Hugin.pp_summary`
  prints that text alone.
- `hugin.top` installs a printer of figures: `Hugin.pp` in a notebook's
  runner, which shows the figure, and elsewhere `Hugin.pp_summary`, since the
  `ocaml` toplevel prints `Hugin.pp`'s tag as text.
- `Theme.v`'s default palette is Tableau 10 darkened to read on white paper:
  each colour keeps its hue and contrasts at 3:1 or more, where five fell below
  it and yellow to 1.6:1. `Theme.dark` keeps `Scheme.tableau10`.
- `Hugin_vg_raster` draws a subpath whose points lie a few subnormals apart with
  its pen's extent and direction. An open one drew no square caps or turned
  them, and a closed one with round joins drew a disc up to √2 too wide.
- `Hugin_vg_raster` turns the caps of a dash shorter than a twentieth of a pixel
  along its line. They took the direction of the rounding between its points,
  which turned a square dot, or drew nothing where that rounding was subnormal.
- `Hugin_vg_raster` draws a dash between the ends its pattern places. An end
  within a twentieth of a pixel of where the raster splits its walk, a pixel
  from either end of a segment or of the page's projection, moved there, so a
  dash could be that much short, and a cut of a larger page could draw it
  differently.
- `Path.crop` keeps a region with area within the box whose points lie at far
  apart scales, such as a vertex far beyond the box or a first edge a subnormal
  long. Rounding at the far points' scale made it judge the region flat and
  drop it, so filling it drew nothing where clipping drew it.
- `Hugin.pp` shows a figure in the scheme of the screen: its SVG carries
  `Theme.default` and `Theme.dark`, each on its own paper, and shows the dark
  one on screens that prefer a dark scheme. Print, and viewers without the
  preference, show the light one. A figure was a white box on a dark page.
- `Hugin.pp` draws a figure 372 points (496 px) wide, a prose column of about
  66 characters, where it drew 360. New `Hugin.pp_with ?id ?size ()`, a printer
  whose `size` sets the figure's and whose `id` lets a later display of the
  same cell replace it.
- New `?dark` on `Hugin_vg_svg.render`: a renderable that differs only in
  colours, which the document paints on screens that prefer a dark scheme.
- `Hugin_vg_raster` places the instances of a stamp that holds stamps at their
  positions, unrounded. Each stamp rounded its own to a quarter pixel, so a
  nested instance moved an eighth of a pixel per stamp, outside its bounds.
- `Hugin_vg_raster` draws a round join once where a stroke turns straight back.
  Both sides of the outline drew it, darkening its edge pixels; a dash that
  turned back drew its join once or twice by the rounding of its points.
- `Hugin_vg_raster` draws an image moved on its page alike, but for centres
  within the rounding of an edge or a line between its pixels, which its
  interface now bounds. A fixed allowance of 1e-9 pixels let rounding decide.
- `Hugin_vg_raster` shows each pixel of an image whose box is wider than the
  floats over its share, where most of the image showed one column.
- `Path.flatten ~within` flattens a cubic to the tolerance wherever it meets the
  box, however large, and the raster fills and solid strokes with it: a filled
  circle of radius 2^66 was cut into 65536 chords a quarter, 5e9 pixels inside.
- `Hugin_vg_raster` flattens round caps and joins wider than about 1e15 pixels.
  Their chord angle rounded to 0, so such a round dot was one chord and drew
  nothing; chords off the page are now merged, so any width takes few.
- `Hugin_vg_raster.render` returns on a dashed stroke whose pen is far wider
  than its pattern, or whose pattern a map shrinks below a pixel along one axis:
  every dash within the pen's reach of the page was walked, about 1e16 of them.
- The raster, SVG and PDF renderers draw a segment along its own line however
  far its points map. A fill's point mapped beyond the floats was a gap, and a
  stroke's, or any past `1e15` in SVG and PDF, was held there, bending it.
- `Path.crop ?m` cuts to what a map takes into the box, and new `Path.cut` cuts
  for stroking, keeping closed subpaths of no area. A crop of points near
  `max_float` was empty or off its segments' lines.
- `Hugin_vg_raster.render` returns on a dashed stroke whose visible part lies
  far from its segment's start: adding a dash length there left the position
  unchanged.
- `layout` draws a panel of extreme aspect in the largest box of that aspect
  its cell holds, with a warning if it has no width or height. A ratio of 2e306
  raised an internal `Box2.v` error, and one above 1e20 gave a point.
- `Hugin_vg_raster` cuts an edge with a finite end far beyond the page along its
  own direction. It clamped each coordinate to `±1e15`, which bent such an
  edge, so a fill with a far vertex covered the wrong part of the page.
- `draw` calls a mark's draw function only in the panels the mark has a row
  in, as `Mark.v` says. A mark of no rows was drawn once, with no rows.
- `Font.kerning` reads a `kern` subtable that sets the override bit as
  replacing the value the subtables before it gave a pair, as OpenType
  defines the bit. It added the value, so such a font kerned wrong.
- `Box2.mid` is the centre rounded once. It halved each corner before adding
  them, which rounded twice among subnormals: the centre of a box of zero size
  at `succ min_float` was off its corner.
- `Path.crop` of a path with a gap gives only finite points. A path whose
  drawn part lay within the box, or that drew nothing, came back whole with its
  non-finite points, which `Path.equal` and `Path.pp` see.
- `Scheme.puor` runs from orange to purple, Brewer's order, as its
  documentation says. Its tables were reversed, so its readings ran from
  purple to orange.
- `Ticks.choose` gives a continuous axis at most a hundred ticks, as it does a
  band axis, and aims for at most fifty. A long log axis from 1 to 403 had
  202 ticks, and a long linear one from 0 to 1 the 101 multiples of `0.01`.
- `Stats.histogram` makes each bin at least `min_float` wide. A narrow span
  within about `2^-974` of zero, such as `[2^-1000; succ 2^-1000]`, gave
  infinite densities, and a subnormal one bins of width `0.`.
- A y axis sets its title beyond its tick labels, centred along the axis,
  where a legend stands on its side, in place of above it, where it read as
  one heading with the legend's title.
- A facet header on the left or right reads its scale's title before its
  category, `layer 0`, in place of a title above the column of headers.
- **Breaking:** an axis of named categories (`strings`, `dim ~labels`) labels
  each one, where it labelled every k-th: its panel grows under `Size.panels`,
  and a `Size.figure` too small for the labels raises, naming a size that fits.
- **Breaking:** `Hugin.render` is removed: write
  `draw ~density (layout ?theme size (resolve ?view f))`.
- `Picture.stamp` draws the group of its instances in the raster, SVG and PDF
  renderers where it dropped or redrew them: a clip within it, a scale that
  rounds its path's points, a position rounded onto the page.
- The raster renderer paints nothing for a stroke whose pen reaches beyond the
  range of floats, where it could flood the page, and takes an image pixel at a
  boundary however the image's map was composed.
- `Affine.stretch` of a map whose linear part is zero is `0.`, where it was
  NaN.
- A stamp whose picture holds a stroke under transforms that compose to a
  map with no inverse, such as two scales of `1e-200` or of `1e200`, draws
  its instances. The SVG and PDF writers drew none of them, and so did the
  raster renderer for a stamp it draws instance by instance (one that scales
  them, holds a stamp, or is large).
- A tick label of a value equally near two shortest decimals takes the one
  whose last digit is even, as the SVG writer does: 2^50 + 0.75 reads
  `1,125,899,906,842,624.8`, where it read `…624.7`.
- The SVG writer's exact numbers (data attributes, scale, size), the reals
  of a PDF font's CFF data and `Scale.pp` take the fewest digits that read
  back, where they took the first of 15, 16 and 17 that did: `5e-324` for
  `4.94065645841247e-324`, and 2^-24 as `5.960464477539063e-08` for
  `5.9604644775390625e-08`.
- A malformed CFF charstring's message writes its number with two exponent
  digits under Windows too, as `9e+08`.
- `Font.of_string` reads fonts with CFF and CFF2 outlines, running their
  Type 2 charstrings with bounded stacks, nesting and work so that a hostile
  font is rejected, and a variable CFF2 font as its default instance.
  `Font.outlines` tells the formats apart; `Font.subset` writes a CFF font's
  subset with a CID-keyed CFF table, which PDF embeds as a `CIDFontType0`
  OpenType program and SVG as `font/otf`.
- `legend ~ncol` sets a legend's entries in rows of that many columns, and
  `` `Inside `` takes the middle of each edge and `` `Center `` besides the
  corners (`Hugin.inside`), centring the legend along the edges it does not
  meet.
- `time r counts` lifts integer counts of a `Time.resolution` as instants,
  read by a temporal scale: axes tick at calendar boundaries and label them in
  the calendar, zooms take instants, the `text` role writes RFC 3339, and `m4`
  reduces lines over time. `Hugin.Time` is the kit's `Time`.
- `rect ~stack` and `area ~stack` stack bars and areas, and `Mark.bind ~stack`
  stacks the length of any mark: rows that share the other position and panel
  are laid end to end, positive and negative lengths apart, with the offsets
  of `Stack.offset`, and the scale fits the stacked intervals.
- `dune pkg lock` and `dune build` in a project that depends on raven's
  packages from source build them: `lz`, `rig` and the other packages
  failed with "Module Marks doesn't exist" in a hugin test library.
- **Breaking:** the tensors a figure keeps are host values: `num`, `cat`, the
  `?valid` masks, `image` and `Picture.image` take `Nx.host` tensors, which
  `resolve` and `draw` compute on with nx. A tensor on another set is given
  as `Nx.place Nx.Host.on x`. `Field2.v` reads a tensor of any set once.
- **Breaking:** `Stats.histogram` and `Scale.missing` compute where their data
  lies and give results on its set: `Stats.bins` is `'d Stats.bins`. A custom
  scale's transform, an OCaml function, reads its tensor on the host.
- Channels and images take `Nx.float4_e2m1fn` tensors, and `Number.decimals`
  that dtype, as every other float dtype.
- PDF streams are compressed by `lz`'s zlib encoder: `Hugin` PDFs have
  other, slightly smaller stream bytes and `/Length` values, and read the
  same.
- Raster PNGs and the PNGs embedded in SVGs, written through `Nx_io`, have
  other bytes and decode to the same pixels.
- `Hugin_vg_raster` inks where a stroke's subpaths overlap a dot, the round caps
  of a subpath shorter than a twentieth of a pixel. The dot wound the other way,
  so the overlap cancelled to a hole, as at a line's piece cut short by its
  domain's end.
- `Hugin_vg_raster` paints nothing of a clipped primitive whose box misses its
  clip's. It painted the product of their coverages in the pixels both reach, a
  faint line beside the clip, which stamps drew for some instances only.
- On arm64, `Path.crop` drops a closed subpath that the box cuts to points on
  one line, as elsewhere: ocamlopt fused the collinearity test's products into
  one multiply-add, whose rounding could keep a subpath of two points.
- hugin writes floats the same on every system: its printers, error messages
  and the numbers of its SVG and PDF output round a float's exact value once,
  ties to even. On Windows they wrote three exponent digits (`1e+016`) and
  rounded ties up (`135.5625` as `135.563`).
- `Nx.bit` values are not real, as `Nx.bool` ones are not: `Stats.histogram`
  refuses them.
- **Breaking:** hugin is redesigned: a figure (`Hugin.t`) is marks that bind
  channels (`num`, `cat`, `dim`) to roles over named `Scale.t`s, composed with
  `layer`, `grid` and facets. `imshow`, `hstack`, `Cmap` and decorations go.
- `hugin` no longer depends on `bytesrw`: the PDF writers deflate their
  streams with `Lz.Zlib.encode_string`.
- Hugin no longer depends on cairo or SDL2. Figures render through
  `hugin.vg` with the bundled Inter font, so `opam install hugin` needs no
  system libraries and a figure produces the same bytes on every machine.
  PDF output keeps text as text with the font embedded, and SVG output embeds
  the font too.
- Remove `Hugin.show`. There is no interactive window any more; view figures
  in Quill or save them to a file.

### Vega (new)

- A compiled step over a donated state from `adafactor_init` stores its
  factored statistics in their memory: the init made views that shared it, so
  each call allocated them anew.
- `lbfgs_state` holds its pairs as a ring with the new field `newest`, which
  states made by hand need, so a compiled step over a donated state stores
  each part but `grads` in the state's memory.
- `adafactor_step` averages `g^2 + eps`, as Shazeer and Stern's Algorithms 4
  and 5 do, so a gradient of `1e-20` steps by `1e-5 * lr`, not `lr`. Each
  statistic stays at least `eps`, and an `eps` that is not normal raises.
- `adafactor_step` keeps a factored leaf's float32 accuracy wherever that dtype
  holds the sums of `g^2`: it took the root of `nu_row' * nu_col'`, which left
  float32's range below gradients of about `3e-10` and above `4e9`.
- Each store of a float16 or bfloat16 leaf draws its own word of `Nx.Rng.bits`,
  so a compiled step stores no word of draws that two stores read. Results
  differ in the last bit, and `adam_step` computes a third Threefry block.
- `muon_step` steps a real leaf cut across devices along one axis of its
  matrices where it lies, each device holding a square of the other axis's
  extent. Cut along both, or complex and cut along either, it raises.
- New `muon_step` and `muon_init`, on an `sgd_state`: Muon steps each matrix
  along its momentum's orthogonal factor, by about `0.2 * lr` an element.
  `?stacks` says how a leaf holds its matrices; other leaves are another part.
- `lars_step` and `lamb_step` take `?adapts`, a rule on each leaf's path
  and shape that leaves it out of the trust ratio, independent of
  `?decays`. A leaf it rejects steps as under momentum SGD for LARS and
  under `adamw_step` for LAMB. By default every leaf adapts, as before.
- A schedule's numbers, and `Vega.rate`'s, are data of a compiled step's
  program rather than literals: runs that differ only in a peak rate, a run
  length or a weight decay share one program, where each compiled its own.
  Every value keeps its bits, NaN for NaN, eagerly and compiled. A step's
  coefficients, such as `b1`, `b2`, `eps` and `momentum`, stay constants of
  the program.
- **Breaking:** `lars_step` takes LARS's trust coefficient as
  `?trust_coefficient` (default `0.001`), and `~lr` is the paper's global
  rate. Multiply a former `~lr` by 1000 to keep the steps of leaves with
  nonzero weights; a zero leaf now steps at `lr`, as Optax's and TensorFlow's
  LARS do, where it stepped 1000 times less. The trust ratio of `lars_step`
  and `lamb_step` drops its `1e-6` term, which biased small updates.
- `lars_step`, `adamw_step`, `lamb_step` and `adan_step` take `?decays`, a
  rule on each leaf's path and shape, to leave biases and normalisation
  parameters undecayed. A leaf it rejects steps as under `adam_step` for AdamW.
- **Breaking:** the `?weight_decay` of `lars_step`, `adamw_step`, `lamb_step`
  and `adan_step` is a function of the counter, as `~lr` is, so a scheduled
  decay is computed inside the step and a bfloat16 parameter decays under it.
  The decay applied after the step that the schedules guide taught moved none.
- **Breaking:** `Vega.lr` is `Vega.rate`, the constant for a learning rate or a
  weight decay, and raises on a negative value. `Vega.Schedule.constant` is
  removed for it. A float64 leaf decays by the float32 constant, as it steps
  by the float32 rate.
- Vega's argument errors write each float as the shortest decimal that reads
  back, the same text on every system: `got -1000000` where they wrote
  `got -1e+06`, or `-1e+006` under Windows.
- Steps store float16 and bfloat16 leaves with stochastic rounding keyed by
  the state's counter and the leaf's path, so an update below half a spacing
  moves the value in expectation instead of being lost. Thread the state.
- **Breaking:** `adam_step`, `adamw_step`, `radam_step`, `lamb_step`,
  `rmsprop_step`, `adagrad_step`, `adan_step` and `adafactor_step` raise on a
  float16 leaf, whose average of squared gradients underflows to zero.
- `lbfgs_step` steps a complex leaf as its real coordinates where a part is a
  signed zero, which it could flip.
- `lbfgs_step` computes a float16 or bfloat16 leaf at float32 and rounds it
  once, when stored, as the other steps do. It rounded its recursion, rate and
  move to the leaf's dtype at every operation.
- **Breaking:** states and structures carry the parameters' device set, as
  `('p, 'd) adam_state` over an `('p, 'd) Nx.Ptree.t`. Each `*_init` makes
  the step counter beside the parameters and raises when they hold no array.
- **Breaking:** a step's `~lr` is a function of its state's counter, which the
  step applies: pass a `Vega.Schedule` or `Vega.rate v`, no longer
  `sched st.step`. `Vega.Schedule.t` takes the set, `'d Schedule.t`.
- **Breaking:** `Vega.Loss_scale.static` and `dynamic` take the placement of
  the scale, and `Loss_scale.ptree` is `Loss_scale.walk`.
- Optimizers step complex parameters: each part is a real coordinate with its
  own state, and a step descends along the conjugate of `Rune.grad`'s
  gradient. They passed complex leaves through unchanged.
- `Vega.clip_by_global_norm` returns a structure of no array unchanged.
- **Breaking:** `Vega.global_dot` and `global_norm` are removed for
  `Nx.Ptree.dot` and `Nx.Ptree.norm`, which return scalar tensors; read one
  for logging with `Nx.item []`.
- `clip_by_global_norm` no longer scales a tensor that is not a float, which
  rounded an integer counter to zero, and its norm no longer counts such
  tensors, so a structure with a counter clips at the norm of its floats.
- `Loss_scale.step` replaces `Loss_scale.unscale`, `grads_finite` and
  `adjust`: it wraps an optimizer step, divides the gradients by the scale,
  skips the step on overflow and returns the next scale. A skipped step keeps
  the whole value it is given, so the optimizer state can no longer be left out.
- A compiled `Schedule.polynomial_decay` with a fractional `power` was NaN
  from `decay_steps` on, so training kept a NaN learning rate after the
  decay: `1 - s / steps` compiled to a value just below zero. It now takes
  the remaining fraction `(steps - s) / steps`, exactly zero there.
- `Vega.global_dot` takes each leaf's inner product with `Nx.vdot`, so a
  `bfloat16` or `float16` leaf's products are summed at `float32` and rounded
  once, as every other product of vectors is. It rounded each product first.
- `adafactor_init` gives a leaf that is not a float, such as an RNG key or a
  counter, zeros of its own shape in every part of the state, as the other
  states do. A vector leaf held a scalar zero, a value its slot's type does not
  admit.
- Steps compute at float32, or float64 for a float64 leaf, and store each leaf
  at its own dtype: `adam_step` no longer returns NaN on float16 or bfloat16
  leaves, and RAdam switches at the exact step with its rectification accurate
  in float32.
- **Breaking** (relative to earlier unreleased revisions): the per-tensor tier
  is removed. Its state was opaque, carried its own chain and covered one
  tensor, so it could neither be a compiled step's argument nor be saved by
  path. `Vega.adam lr` with `init`/`step` is `adam_init p`/`adam_step p ~lr`,
  and likewise for every alias; a chain is function application, transforming
  the gradients (`clip_by_global_norm`, `clip_by_value`) before the step, and
  a state is saved through its structure (`adam_ptree p`, ...) in place of
  `state_to_tensors`. Against the old aliases, `lars_step` scales the
  decayed gradient by its trust ratio before accumulating momentum (the
  paper's order; the rate still scales the velocity from outside, as in
  `sgd_step`), and `adafactor_step` takes its rate as `~lr` in place of a
  built-in `1e-3 / sqrt t`, with `?decay_rate` for `?b2_decay` (a constant β2
  is gone) and `?factored` moved to `adafactor_init`.
- `sgd_step`, `adam_step` and `adamw_step` raise `Invalid_argument` on a
  momentum or `b1`/`b2` outside `[0, 1)` or a non-positive `eps`, where
  `b1 = 1.` used to divide by zero and return NaNs.
- Add `lion_step`, `radam_step`, `lamb_step`, `lars_step`, `adafactor_step`,
  `adan_step`, `rmsprop_step` and `adagrad_step`, each with its `*_init` and a
  state whose structure lets it ride a `Rune.jit`-compiled step as arguments.
- **Breaking:** structural functions take `'p Nx.Ptree.t` in place of a module;
  `sgd_ptree`, `adam_ptree`, `lbfgs_ptree` and `Loss_scale.ptree` replace the
  state functors. A step raises naming the first path where its values differ.
- Add L-BFGS at a fixed rate to the structural tier: `lbfgs_step p ~lr grads
  st` takes the gradient at the state's parameters, as every step does, and
  preconditions it by the inverse Hessian the last `history` pairs of
  `lbfgs_init` define; it traces under `Rune.jit`. A deterministic objective
  minimised to a tolerance, with its derivative, is `Jera.Minimize`'s.
- Add `Vega.global_dot p dt a b`, the inner product of two parameter
  trees over all their float leaves as a scalar tensor accumulated at `dt`,
  in tensor arithmetic so it traces under `Rune.jit`.
- Optimizer state now compiles: every scalar that changes across steps is a
  tensor leaf of the state, so the state threads across compiled calls as
  ordinary leaves.
- **Breaking:** `sgd_state` is `{ velocity; step }` — every structural state
  now carries its step counter, a scalar `int32` tensor, so a schedule
  applies to `st.step` whichever optimizer is stepping; without it an SGD
  loop under `jit` had to thread a counter of its own.
- **Breaking:** `adam_state` is `{ mu; nu; step }` — `step` is a scalar
  `int32` tensor, the number of completed steps. A host `int` counter burned
  the Adam bias corrections into the trace at compile time and replayed them
  stale on every later call; the tensor counter tracks correctly under `jit`,
  and the corrections `1 - b^t` are derived from it inside each step
  (`float64` parameters keep their exact analytic corrections). The state
  carries nothing the counter does not determine, so checkpoints hold the
  moments plus one scalar.
- **Breaking:** the structural step functions take the learning rate as a
  scalar tensor: `~lr:(float, 'b) Nx.t`, cast to each leaf's dtype. `Vega.rate
  v` is the constant-rate helper (`Nx.scalar Nx.float32 v`; any float dtype
  is accepted, so `float64` loops can pass a `float64` rate); a scheduled
  rate is the schedule applied to the state's `step` leaf. The per-element
  arithmetic is otherwise unchanged.
- **Breaking:** `Schedule.t` is now a function from a scalar `int32` step
  tensor to a scalar `float32` rate tensor — pure tensor arithmetic, so one
  schedule family serves eager loops and compiled steps alike, every
  schedule included (`exponential_decay`, `polynomial_decay` and
  `cosine_decay_restarts` too). `Schedule.eval` reads a schedule at a host
  `int` for logging and eager loops that keep their own count.
  `cosine_decay_restarts` now validates `t_mul >= 1` and `m_mul > 0`, and
  `exponential_decay` validates `decay_rate > 0`.
- `clip_by_global_norm` computes its scale factor in `float32` tensor
  arithmetic and selects it with `Nx.where` — no host read — so it traces
  under `jit` on any device and can sit between a jitted backward pass and a
  jitted optimizer step. `global_norm` remains the `float64` host read for
  reporting.

- The structural optimizers (`sgd_step`, `adam_step`, `adamw_step`) pass
  non-float leaves through unchanged instead of updating them, so a structure
  carrying an `Nx.Rng.t` alongside its parameters survives a step. Adam is
  where it showed: its direction runs each leaf through a square root and a
  division.
- Add `Loss_scale` for float16 training: static and dynamic loss scales
  with `scale`/`unscale`/`grads_finite`/`adjust`; all state is scalar
  tensors updated by `Nx.where` arithmetic, so it threads through
  `Rune.jit`/`pmap` steps and adapts across compiled calls.
- `sgd_step` with `momentum = 0.` (the default) no longer reads or updates
  the velocity state; under `Rune.jit` this stops parameter-sized zero
  velocities from being captured and transferred every step.
- New package: gradient-based optimizers and learning-rate schedules. Built
  on Nx with no autodiff dependency. Equivalent to Optax in JAX.
- The primary surface is structural: `sgd_init`/`sgd_step`,
  `adam_init`/`adam_step`, `adamw_init`/`adamw_step`, `global_norm`,
  `clip_by_global_norm`, and `clip_by_value` step whole parameter
  structures, any value with an `Nx.Ptree.t`, with optimizer state
  shaped like the parameters themselves.
- Schedules are plain functions of the step counter; loops evaluate one at
  the counter and pass it as `~lr`.

### Rune

- Under `Rune.jit`, a scan's widened row or a remat's widened result that a
  remat or a scan inside computes is stored narrow, as the `bfloat16` gradient
  of `float32` weights a `Rune.remat` in a scan's step returns.
- Under `Rune.jit`, a value that a scan's step, a switch's branch or a
  differentiated remat's backward pass reads and that widens a narrower one,
  a `bool` or a float of 8 or 4 bits included, is passed at the narrower type
  wherever the program computes it: `bfloat16` rows computed for a scan took
  16,896 bytes, now 8,704, and a `float8_e4m3fn` capture cast to `float32`
  17,152, now 768.
- On the host, `Rune.jit` stores a dropout mask that several operations read as
  its bytes, as on a GPU, where it stored it at `float32`: 33,248 bytes, now
  20,960.
- `Rune.jit` stores a `Rune.remat`'s gradient or a `Rune.scan`'s output that
  widens a narrower value, moved or assembled over a fill it holds exactly, at
  the narrower type unless returned, and widens it where read: same values.
- `Rune.jit` computes a value it stores for several readers, as a dropout
  mask, into a result that returns it, and a loop or a switch reads it in
  place: such a mask returned on a GPU took 49,408 bytes and takes 33,024.
- Under `Rune.jit`, a `Rune.scan` reads a stored value's rows in place, moved,
  cast or neither, however far apart they lie, where it copied them: a dropout
  mask scanned as rows of three `float32` on a GPU took 164,096 bytes, 61,952.
- `Rune.jit` selects views that share no element over their background, as
  `Nx.pad` or `Nx.concatenate` of arguments, in their reader's kernel where
  tolk's bounds on recomputing a value allow, and builds an assembly a loop's
  trip stacks in its row, where each was stored.
- A gradient through slices, windows, transposes, flips, reshapes or
  broadcasts read in parts keeps the `-0.` one part alone gives where each part
  reads one region of the array once and no two parts share an element, in any
  order and direction, as a row of a reshape that spans two of its rows, where
  it gave `+0.`.
- A pullback through a flip returns a fresh array, as `Rune.vjp` promises,
  where it returned a view of its cotangent.
- The eager gradient and jvp of `Nx.attention` compute no tangent or
  cotangent of a query, keys or values the differentiation does not track,
  such as a captured key cache.
- A compiled assembly that holds one value at two regions, as
  `Nx.concatenate [y; y]` of a `Rune.scan`'s rows or a `Rune.remat`'s
  gradient, writes both, where it left all but one unwritten.
- A failure inside `Rune.vmap`, `Rune.jvp`, `Rune.grad` or `Rune.jit` raises
  where the function called it, running its `Fun.protect` and `Mutex.protect`;
  later eager operations no longer pass through the transformation that failed.
  A caught failure that depends on values, or that rune refuses, raises at the
  call.
- `Rune.jit` compiles a kernel once for pieces of one host array whose bytes
  start at different phases on devices of host memory, as rows of 8 `float16`s
  cut in two are, where it compiled it once per piece.
- A donated piece of a cut `Rune.jit` argument that shares its kernel with a
  piece off 16 bytes lends its memory to no result.
- A compiled `Nx.attention` over a view whose memory starts off 16 bytes reads
  it where it lies, where it raised `Invalid_argument`.
- `Rune.jit` of `Nx.contract`, `Nx.conv`, `Nx.conv_transpose`,
  `Nx_quant.apply` or `Nx_quant.apply_experts` with an `init` of `-0.` and
  products all `-0.` gives `+0.`, as eager does: over a few products, which a
  kernel unrolls, it gave `-0.`.
- A `Rune.jit` result takes a donated argument it reads at its own index,
  whatever else it reads of it, or one nothing reads, and the most results
  that can do so. A copy cuts a cycle of stores: a program may hold more.
  A call's bytes can move with field order, and pass the undonated call's
  over arrays under 256 bytes.
- An entry point, a construct inside a `Rune.jit` included, raises nx's message
  under its own name for an argument or a result of its function that every
  operation refuses, as a donated array or a value of an inert interpretation.
- `Rune.grad`, `Rune.vjp`, `Rune.jvp`, `Rune.linearize`, `Rune.linear_transpose`
  and the functions built on them raise for such a result, where they returned
  a zero derivative.
- `Rune.program`, `Rune.eval_shape`, `Rune.footprint`, `Rune.linear_transpose`
  and `Rune.check_transpose` raise for such an argument, where they answered
  for its form, and take `Rune.eval_shape`'s stand-ins.
- `Rune.jit` names the owner of a value its function captures ("the function
  captures a value Rune.grad traces; pass it as an argument"), and raises nx's
  refusal for a value every operation refuses, as after `Rune.grad` returned.
- `Rune.jit` over several devices declines a check inside `Rune.iterate`'s
  `f` or `until` as `a check in an iterate's step or stop`, since one step
  now computes both; it named the step or the stop alone.
- `Rune.vmap` reads a value that depends on no lane as it is in a gather at a
  lane's positions or runs, as `Nx.take`'s: the gradient through the map has
  the value's size, where it had one copy a lane.
- `Rune.grad` of `Nx.take` at positions of several axes adds a row's
  contributions in the order of the positions' flattening, as `Rune.jit` of it
  did: the two agree bit for bit, and the eager one's last bits change.
- `Rune.grad` and `Rune.vjp` now state that the backward pass computes no
  cotangent for an untracked operand of an elementwise operation or of a
  contraction, and that `Nx.cast` between float dtypes casts its cotangent back.
- `Rune.footprint` counts the copy a compiled call makes of a donated
  argument whose memory it is not given, as one a view shares: 4,194,304
  bytes for a `float32` argument of 2^20 elements, where it reported 0.
- `RUNE_JIT_DEBUG` reports such a copy as `a donated argument copied: the
  call is not given its memory`; it said `its memory is shared` for every
  cause.
- A compiled `Nx.attention` over fewer keys than a tile holds takes a tile of
  no more keys than it has, on a GPU's tensor core or FFMA micro-tile the
  fewest of 16, 32 or 64 that hold them, instead of 16 to 64 keys. Its kernel
  is smaller and compiles faster; results are unchanged.
- An exception raised in the function of `Rune.linear_transpose`, in
  `Rune.root`'s residual or solve, or in a custom rule's derivative, and an
  asynchronous exception through `Rune.Probe.collect`, keep the backtrace of
  their raise instead of one starting in the stdlib's effect handler.
- `Rune.jit` on the CPU needs Clang 16 or later, or Apple's 15 or later: under
  an older one, the call that compiles raises
  `Tolk.Renderer.Compiler.Compile_error` naming the Clang found and Clang 16.
- A compiled program over several devices that declines a check names the
  construct around it, as "a scan's step", "an iterate's stop" or
  "Rune.switch's branch", where it named a loop's step, and one that declines
  an addition to a total names its construct, as "a total in Rune.switch",
  where a switch or a remat read as unsupported. The reason is the one
  `RUNE_JIT_DEBUG` prints and a set without kernels raises.
- `Rune.jit` declines a program with a kernel in a data type its device's
  kernels lack, as float64 on Metal: nx evaluates it, or on a set without
  kernels the call raises `Invalid_argument` naming the data type, where
  Metal's compiler rejected the kernel's `double`.
- `Rune.jit` computes a function of constants built inside the traced
  function, such as `Nx.lgamma (Nx.scalar_like x 3.5)`, while it lowers:
  the program links its value, not the function's thousand operations.
- On a processor where rig links no host code, such as ppc64le or riscv64,
  `Rune.jit` declines a program with a kernel on a host or software device
  and evaluates it eagerly, where ppc64le said `unsupported arch` and riscv64
  failed at the load. A program that only holds or views values on the host,
  its kernels on a GPU, still compiles.
- A compiled `Nx.attention` and its derivatives drop the weights its
  `?keep` drops in attention's own kernels, past each row's sum.
- A compiled `Nx.attention` on a GPU asks whether a tile of keys holds a
  visible pair a warp at a time, then across the warps, where each thread
  read every thread's answer: 40 loads a thread at 8 warps, not 256. Under
  a mask that no tile's bounds decide, documents of 256 tokens over 8 heads
  of 2048 rows of 64, the forward takes 259 µs on an RTX 5000 Ada, against
  326.
- A compiled MXFP4 product scales a block of scale byte 0 by two normal
  factors on a GPU whose multiplies may flush subnormals, as Apple's do:
  through byte 0's subnormal `2^-127` there, its codes of magnitude 2 or more
  gave 0. The host's and CUDA's kernels are unchanged.
- `Rune.jit` states each part of a compiled complex contraction within
  `γ(β(K))` of its products' magnitudes, which implies `Nx.contract`'s bound
  at every `K`; it stated `γ(β(K) + 2)`. A real contraction on a tensor core
  of `float32` operands, as Apple's GPUs have, is within `Nx.contract`'s bound
  with `β(K) + 1` for `β(K)`.
- A compiled `Nx.scatter` of integers by `Min` or `Max` on a GPU gives the
  extreme where about 100 or more updates land on one element. It could give
  `0`: each run of updates took its first update's extreme with `0`.

- `Rune.Total.collect` inside `Rune.vmap` holds and adds to one running
  value, where it held one per lane, when every lane adds alike (a block from
  `Rune.lanes`) in a loop, jit, remat, switch or custom rule: `n` times less
  memory and work.
- `Rune.vjp`, `Rune.grad` and `Rune.linear_transpose` keep constant an
  `Nx.Prim.Reduce` or `Nx.Prim.Scan` that loads only the differentiated
  argument or tangents and reads none of them. They raised that the
  function was not linear.
- `Rune.grad` and `Rune.jvp` of `Nx.attention ~lengths`, computed eagerly,
  write each element of their results once: 15% to 35% fewer elements
  written.
- `Rune.jvp`, `Rune.vjp` and `Rune.grad` differentiate an `Nx.Prim.Scan` of no
  load continued from a carry with a tangent. They raised that a map of no
  loads names no placement.
- `Rune.vjp` and `Rune.grad` keep constant a value that one operation
  computes beside a tangent without reading it, as a `Rune.custom_jvp`
  tangent map may, or the derivative of an `Nx.Prim.Scan` whose program
  reads none of its loads, continued from a carry with a tangent. They raised
  that the tangent map was not linear.
- `Rune.vjp` and `Rune.grad` in several arguments at once return the
  pullback where a padding keeps none of an array's elements, as `Nx.conv`
  and `Nx.conv_transpose` do in both operands where a padding cuts every
  element or the input has none. They raised that an operation read another
  tangent.
- The budgets of the special functions' derivatives are measured from the
  exact derivative rounded to the dtype, as an ulp is.
- `Rune.jit`'s Numerics table states `Nx.log_softmax`'s bound,
  `(β + |d| + (2L + 2) ln n + 2E + 1) u + u|r|`, as it does `Nx.softmax`'s.
- Eagerly, `Nx.attention`'s derivative under `~lengths` computes each lead
  index over its keys before its length, rounded up to a power of two,
  where it computed every padded pair. It reads the lengths on the host.
- `Rune.jit`'s Numerics table states `Nx.softmax`'s bound,
  `(β + |d| + ln n + 4E + 3) u` relatively, on every device it names.
- A kernel searched under `beam` on one GPU is searched again on a GPU of
  the same arch with another last-level cache size or, for AMD, another
  number of compute units, where the first GPU's choice was reused.

- A compiled `Nx.scatter` reads updates that view stored values, such as a
  concatenation's, through their view, where it copied them first:
  gpt-oss-20b's decode drops a kernel a layer, the copy of its rotated keys
  before its cache write.

- `Rune.jit` computes the gradient of a float32 or float64 `Nx.attention` on
  a GPU, and of a 16-bit one that no tensor core takes, with kernels of its
  own to 160 dimensions, as it computes a 16-bit one's on tensor cores:
  they recompute each weight from `lse` and store none, where the default
  stored the weights of every pair. Past 64 dimensions, heads of 256 rows
  and keys or more, of dimensions in vectors of 4, whose weights fit 2 GiB
  keep the default, which is faster there: float32 over 8 heads of 2048
  rows of 160 takes 3.4 ms backward against the kernels' 6.9 ms.
- `Rune.jit` computes a float32 or float64 `Nx.attention` on a GPU in tiles,
  as it computes a 16-bit one on tensor cores, on fused multiply-adds of
  each lane's four rows, and so a 16-bit one that no tensor core takes: one
  accumulated in float64, or bfloat16 before NVIDIA's compute capability 8.0.
  Each value product sums in key order, the weights in the accumulator. It
  took a thread a row, the accumulator in device memory.
- A compiled `Nx.top_k` past 2 of few keys, and the routing of a compiled
  `Nx.matmul_segments` or `Nx_quant.apply_experts`, take fewer kernels on a
  GPU: gpt-oss-20b's router is 10 to 13 small kernels a layer at prefill,
  from 17 to 20.

- `Nx_quant.apply` of a Q8_0 matrix by 17 to 32 bfloat16 or float16 rows on
  a GPU, or past 32 rows padded past 6/5, takes a tensor core where it
  streamed: 0.65 ms where it took 1.59 at 17 rows of 16384 on an RTX 5000 Ada.
- Numerics states a compiled `Nx.asinh`, `Nx.acosh`, `Nx.atanh`, `Nx.rsqrt`
  and `Nx.hypot` of floats and every special function (`Nx.erfc` to
  `Nx.i1e`) eager's bits on the host and NVIDIA GPUs; it stated no bound.
- Numerics states a compiled `Nx.Rng` draw eager's bits on the host and
  NVIDIA GPUs, and a compiled integer reduction, scan or contraction exact
  in any order of its terms.
- A compiled complex `Nx.asin`, `Nx.acos`, `Nx.atan`, `Nx.asinh`,
  `Nx.acosh` and `Nx.atanh` give eager's bits on the host and NVIDIA GPUs.
  Elsewhere they hold nx's 5u, where rune stated 21u and 23u for every
  device, now only on a device that rounds division and the square root
  correctly and an fma once, where nothing computed is subnormal. On a
  device that flushes subnormals, rune.mli states complex special values
  only where no operand part is subnormal, and for `Nx.exp2` at an infinite
  `x` only where `|y ln 2|` is not subnormal.
- A compiled complex `Nx.sin`, `Nx.cos`, `Nx.tan`, `Nx.sinh`, `Nx.cosh` and
  `Nx.tanh` give eager's bits on the host and NVIDIA GPUs. Elsewhere they
  hold nx's 6u, where rune stated 57u to 73u for every device, now only on
  a device that rounds division and the square root correctly and an fma
  once, where nothing computed is subnormal.
- A compiled complex `Nx.exp`, `Nx.exp2` and `Nx.pow` give eager's bits on
  the host and NVIDIA GPUs. Elsewhere they hold nx's bounds, 4u for exp
  and exp2 where rune stated 31u and `30 + 1.4 |y|` u for every device,
  `3 + 3 |w log z|` where it stated `31 + 20 |w log z|`, now only on a
  device that rounds division and the square root correctly and an fma
  once, where nothing computed is subnormal. `Nx.exp2` reduces its phase
  `y ln 2` from the bits of `2 ln 2 / pi`. `Nx.pow` at `z = 1 ± 0i` and
  `w = NaN ± 0i` is `1 ± 0i`, as the float pow at `x = 1`.
- A compiled complex `Nx.log` and `Nx.log2` give eager's bits on the host
  and NVIDIA GPUs; `Nx.log2` multiplied by `1/ln 2` rounded and differed
  in the last bits. Elsewhere they hold nx's 4u, where rune stated 18u and
  20u for every device, now only on a device that rounds division and the
  square root correctly and an fma once, where nothing computed is
  subnormal.
- A compiled complex `Nx.sqrt` and `Nx.sign` give eager's bits on the host
  and NVIDIA GPUs, where at a NaN real part beside a zero they gave a
  number for a part. Elsewhere they hold nx's 3u, as rune stated for every
  device, now only on a device that rounds division and the square root
  correctly and an fma once, where nothing computed is subnormal.
- Numerics states a compiled complex `Nx.mul`, `Nx.div` and `Nx.recip` exact
  on the host and NVIDIA GPUs, eager's bits: they computed nx's sequence
  already.
- A compiled assembly, as `Nx.stack` and `Nx.concatenate` make, writes a
  piece that a kernel of its own or a loop computes where it lies in the
  assembly, where one more kernel copied it there: the gradient of eight
  remat'd blocks read as rows of two stacks holds 1,376,256 bytes on the
  host, from 1,409,152, below separate arrays' 1,378,048, and two
  attentions over [2; 4; 64; 64] float32 stacked hold 395,264, from
  526,368. A piece whose region starts off 16 bytes is still copied.
- A compiled `Nx.pow` gives eager's bits on the host and NVIDIA GPUs, so
  its float32 bound on the host is nx's 4 ulps, where it stated 2.
- Numerics states a compiled `Nx.erf` exact, eager's bits, where it stated
  2 and 3 ulps: its lowering follows nx's sequence.
- A compiled `Nx.asin`, `Nx.acos`, `Nx.atan` and `Nx.atan2` give eager's
  bits on the host and NVIDIA GPUs, where they were rune's forms through a
  rune arctangent and differed in the last bits.
- A compiled `Nx.exp`, `Nx.exp2`, `Nx.expm1`, `Nx.sinh`, `Nx.cosh` and
  `Nx.tanh` give eager's bits on the host and NVIDIA GPUs, where they
  differed in the last bits: they were tolk's `exp2` with rune's forms.
- A compiled `Nx.log`, `Nx.log2`, `Nx.log1p` and `Nx.log10` give eager's
  bits on the host and NVIDIA GPUs, so `Nx.log` and `Nx.log2` at float64
  are within nx's 2 ulps, where rune stated 1.
- A compiled `Nx.sin`, `Nx.cos` and `Nx.tan` compute nx's sequence where they
  used the target's sine, so give eager's bits on the host and NVIDIA GPUs;
  a first call allocates 25 times the words, NVRTC taking 2.7 times as long.
- A compiled `scan` whose carry sums the gradients of stacked layers under
  `Rune.remat` adds each layer's gradient into the carry once it is
  computed, where it held each until the step's end: eight remat'd blocks
  read as rows of two stacks hold 1,441,924 bytes on the host over one
  chunk, from 1,638,532, 1,032,340 over 2, from 1,294,484, and 667,796
  over 8, from 893,076, as separate arrays do.
- A `Rune.jit` result that takes the memory of a donated argument it does
  not read is computed there by the kernel or the loop that computes it,
  as `Nx.attention`'s is or a `scan`'s final carry, where one more kernel
  copied it over the argument: attention over [2; 4; 64; 64] float32 holds
  133,120 bytes on the host, from 264,192.
- A `Rune.jit` function reads what it captures at the trace and keeps it, as
  `rune.mli` states: one that reads a capture and then donates it computes as
  eagerly instead of raising, and a capture its caller donates after a call
  no longer raises at a call of the same key at a new layout.
- A compiled program copies a constant of another device once per run of its
  bytes, where it copied once per value: captures over one run share one copy
  in device memory and in `Rune.footprint`.
- A dead constant that a `Rune.jit` call reads, as one its function donates
  and returns, raises naming the entry point, where it named
  `Nx.Repr.shards`.
- Numerics states `Nx.log2` compiled on the host within 1 ulp at both
  dtypes, tolk's bound, where it stated 4.
- A compiled scatter on AMD and Apple GPUs launches workgroups of at most
  the target's threads (`Renderer.t.local_threads_max`), where 2^19 updates
  or more made workgroups of more than 1024 that neither launches.
- A check that `Rune.jit` compiles over several devices (`Nx.check`, a
  sampler's parameters) computes as eager computation computes one it leaves
  pending: one reduction of its flags where they lie, one element of each
  datum gathered where the datum lies, at the first false where one is false,
  and one check of the result. A datum that lies apart from its flags no
  longer moves to them on each call, and a passing check over cut flags moves
  the reduction's partials and one element of each datum where it moved one
  flag per device.
- On CUDA and NV, a compiled MXFP4 product of `bfloat16` activations
  (`Nx_quant.apply`, `apply_experts`) builds each weight's `bfloat16` from
  its code's bits by two exact multiplies, where it computed a `float32`
  value and rounded it: on an RTX 5000 Ada gpt-oss-20b's 512-token prefill
  takes 7.8% less, its 12-token prefill 10%, a decode step 1.6%; the
  values are the same. Other targets keep the `float32` route.
- A Ctrl-C ends a `Rune.jit` call on a Metal device while Metal compiles
  its pipelines; before, the call ignored it until every build finished,
  over four minutes for a program of 878 launches.
- A `Rune.jit` call over several devices allocates 4 fewer words for each
  buffer that one device borrows of another's for the call.
- A compiled routed product (`Nx.matmul_segments`, `Nx_quant.apply_experts`)
  on a GPU's tensor core stores rows it computes, such as an activation
  between two experts' projections, in their own order, which the core's tile
  gathers, and skips the stores of its padding: on an RTX 5000 Ada
  gpt-oss-20b's experts layer takes 8-11% less at 17-128 tokens and 5.5% at
  512, its 512-token prefill 3.6%, and a layer whose activation computes no
  transcendental 33-42% less. Such a layer's sums may take another order.
- A `Rune.jit` result that a kernel of its own computes, as `Nx.attention`'s,
  is the storage that kernel wrote, no longer copied once more before the call
  returns: bfloat16 attention over 4096 x 4 heads of 64 rows of 256 takes
  4.09 ms of kernels on an RTX 5000 Ada, from 6.31, and with its gradient
  19.7 ms, from 22.0.
- A `Rune.jit` call that donates no argument allocates fewer words: the end
  of its donation claim allocates nothing.
- A compiled routed product (`Nx_quant.apply_experts`, `Nx.matmul_segments`)
  takes a GPU's tensor core in blocks of its fewest rows from 1 row an
  expert, where blocks of 4 and 8 streamed: on an RTX 5000 Ada gpt-oss-20b's
  experts layer takes 11-15% less at 8-16 tokens of its own routing and
  1.2-1.3 ms at 17-127, from 1.2-3.9. A few tokens routed onto few experts
  can take up to 7% more. Results there take the core's bits.
- `Rune.jit ~beam` searches kernels on another machine's device, where it
  raised `Invalid_argument`: the candidates are timed where they run.
- `Rune.jit` states its float sums' and contractions' bounds in `β`, as
  `Nx_kernel` defines it (`Lower_reduce`): tighter past 324 terms, and
  looser below, where `β` carries a matrix unit's 5/4.
- `rune.mli` states that a `Rune.jit` variant gives the same bits at every
  call, and the same kernels when compiled again by the same raven and
  compiler in any process or domain; a searched variant is the exception.
- A compiled `Rune.scan` or `Rune.iterate` whose step casts a capture to a
  narrower float stores it once narrow and widens it where read: half the
  bytes, tensor cores on a GPU, and on the host about 1.25x the instructions.
- A compiled `Nx.scatter` by `Set` of rows on a GPU elects its rows in one
  kernel, where it split each row's comparisons over two kernels: on an RTX
  5000 Ada 1.24-1.33x faster a call at 512 to 4096 rows, 1.4-1.9x slower at
  16384 to 24576.
- A slice's cotangent, or that of windows sharing no element, reaches its
  region alone: an element one read reaches keeps its sign of zero, as the
  Sums rule states, and a stack read by `Nx.get` costs one gradient.
- `Rune.jit` adds an assembly, as `Nx.stack`'s, into a loop's carry region
  by region in the carry's storage, where it stored the assembly apart.
- `Rune.jit`'s attention compiles kernels whose code does not grow with
  `dk` and `dv`, and on a tensor core runs heads of any size, where past
  about 600 bfloat16 dimensions it ran the SIMT kernel. On an RTX 5000 Ada
  bfloat16 attention of 1024 dimensions over 40 keys compiles in 0.5 s
  where it took 445 s and runs in 2.19 ms where it took 15.3.
- `Rune.jit`'s attention over `Nx.Paged` keys reads each key's page table
  entry once a tile and decides skips from the lengths and the mask alone:
  gpt-oss's prefill of 512 rows over 1024 slots takes 48.5 µs where it took
  59.4 on an RTX 5000 Ada, and a paged call gives the bits of the dense call
  over the same rows.
- `Rune.jit`'s attention counts every buffer its kernel keeps in a
  workgroup's memory: bfloat16 keys of 272 dimensions and values of 64,
  under a mask, at 32768 rows or more failed to compile on CUDA.
- `Rune.jit` over software devices (`Rig.software`) runs each device's
  kernels on that device, where they ran on the host: a profile records
  them as the device's work.
- `Rune.jit` compiles a `Nx.top_k` of many rows, with keys of at most 32 bits
  and a small `k`, to one reduction per entry kept where it ran the sorting
  network: gpt-oss's router at 512 tokens, 4 of 32 experts, takes 4 kernels
  where it took 20.
- A compiled `Nx.scatter` by `Set` of rows on a GPU, a position for each
  row as a model writes its key and value caches, writes each row with a
  thread per element once an election has dropped the rows a later row
  overwrites, where each thread walked every update: gpt-oss-20b's prefill
  of 512 tokens writes its caches in 0.18 ms a step on an RTX 5000 Ada, from
  1.66. Results keep their bits. `Nx.set` at written positions or a window,
  which are distinct, takes the threads with no election.
- A `Rune.remat` in the step of a compiled `scan` or `iterate` of two trips
  or more saves its memory, as at one trip: four remat'd layers under
  `value_and_grad` in a scan held 87.0 MB at 2 and 4 trips, near the 92.3
  MB without remats, and hold 41.9 MB.
- A compiled loop's final carry that is a result is returned in the
  storage the loop carries it in, where it was copied into a result of its
  own: a scan summing a gradient in its carry holds one gradient, a 64 MB
  parameter's 67.4 MB where it held 134.5 MB.
- Add `Rune.footprint s f x`: for each device and the host, the bytes the
  first call of `Rune.jit s f` over `x` allocates there, its storage, loop
  words, constants' copies and results, computed by tolk's engine without
  linking or running; `x` may hold stand-ins of `Rune.eval_shape`.
- A compiled `scan` or `iterate` whose step makes storage of its own, as a
  step that takes a gradient over a chunk of a batch does, shares it among
  the step's values within each trip: 4 chunks of a remat'd 8-block
  gradient hold 213,120 bytes, where they held 1,253,504, the sum of the
  step's buffers.
- **Breaking:** under `Rune.jit`, the backward pass of `Rune.remat s f`
  computes every value of `f` again, those it computes from the program's
  arguments, constants or a loop's captures included, and keeps of `f` its
  arguments and captures alone, inside a scan's step too. Such values were
  kept, so 8 blocks over the argument held 2,392,176 bytes, more than
  without remats, where they now hold 589,936. Compute a value outside `f`
  and pass it in to keep it.
- A compiled `scan` over a strided stack of rows, as layer weights stacked and
  transposed, reads each row where it lies, and a switch branch reads a
  strided capture in place: both copied the whole stack first (852,096
  against 327,808 bytes for 8 layers of 32 by 256 weights).
- `Rune.jit ~beam` raises `Invalid_argument` for a kernel on another
  machine's device before its search's first round: it searched on times of
  zero.
- `Rune.jit`'s attention skips a mask that reads an array in tiles of keys it
  shows whole: a causal window wider than every key costs what no window
  costs (22.2 against 24.2 ms at 16384 keys on an RTX 5000 Ada).
- A compiled product of integer codes by block scales of values, as
  `Q8_0`'s, whose rows and outputs take a tensor core multiplies each
  block's partial sum by its scale. gpt-oss's attention
  projections at Q8_0 run on cores. An infinite scale may give an infinity
  where eager gives a NaN.
- `Rune.jit`'s attention bounds an integer array a mask captures along the
  queries over each tile's rows, so a mask that compares keys with
  per-query positions, as `Kaun.Cache_index.visible` does, skips hidden
  tiles without a vote.
- `Rune.jit` computes `Nx.attention`'s gradient on tensor cores for keys and
  values of up to 160 dimensions, up from 64: on an RTX 5000 Ada, 8 heads of
  2048 bfloat16 rows of 128 take about 1.3 ms against about 2.8, and of 160
  1.66-1.77 ms against 3.22-3.30, with a footprint 14 times smaller. Past 160
  the default's contractions compute it, faster unmasked.
- `Rune.jit` computes the gradient of an `Nx.attention` over values of no
  column, a call kept for its `lse`, on the same kernels, with no kernel for
  the values' cotangent, where it took the default's contractions. Its
  query's and keys' cotangents hold the bound of `Rune`'s Numerics section,
  and on the host are the bits of the call over values with a zero `o`
  cotangent.
- `Rune.jit` compiles `Nx.top_k` of few elements, with keys of at most 32 bits,
  to two kernels where a sorting network took one per stage: 2 launches
  against 20 for gpt-oss's router over 32 experts.
- `Rune.jit` over several devices compiles `Rune.switch` and `Rune.cond`.
  Each call waits on the host for each branch's flag. An index out of range
  fails at a wait on the set, as a compiled check does.
- `Rune.jit` over several devices compiles `Nx.check`, a sampler's parameter
  checks, custom rules, `Rune.remat`, calls and additions to a `Total` at the
  top level, where it evaluated them, or raised on a set without kernels. Each
  device checks its window of the flags; a failure is eager's, first false in
  C order of the whole value and its data, wherever they lie.
- `Rune.jit` on a set without kernels raises at the call for a program the
  compiler declines, naming the decline, where it raised `Nx`'s error for the
  program's first operation, whose advice was false under a compiler.
- `Rune.Probe.emit` of a value whose cut axis has one element, in a scan's
  step, no longer raises: its offer's rows keep the cut.
- `Rune.jit` over several devices compiles a scan or an iterate whose first
  value, rows or stacked output the program makes itself over cut rows, as
  `Nx.zeros_like` of a row. It raised tolk's "all buffers must be on the
  same device", and a step's constant output moved between devices.
- `Nx.fma` at `float16`, `bfloat16` and the 8- and 4-bit floats under
  `Rune.jit` rounds its exact value once, as eager does, on every target,
  Metal included, subnormals aside where a target flushes them. It rounded
  a `float32` fma to the narrow float: twice.
- `Nx.attention` under `Rune.jit` and its gradient compute float16 and
  bfloat16 on the tensor cores of RDNA 4 and Apple GPUs, and of CUDA's
  sm_75 for float16, where they ran a kernel of one row a thread: on an
  R9700, 14x faster for gpt-oss's decode attention and 8x for the
  gradient of a 2048-row prefill. CDNA 3 and 4 take their cores too,
  unchecked on hardware.
- `Nx.cast` under `Rune.jit` on Metal compiles an integer or boolean cast to
  `float16`, `bfloat16` or an 8- or 4-bit float, and an `int64` or `uint64`
  cast to `float32` or `complex64`, where its lowering computed in `float64`,
  which Metal lacks, and raised `Tolk.Renderer.Compiler.Compile_error`.
- `Rune.jit` compiles a program that places a value onto another set with
  `Nx.place`. It evaluated, and raised on a set without kernels. A place
  onto another machine's set now raises at the call, as any program over
  several machines does.
- `Rune.jit` over values whose devices span machines raises
  `Invalid_argument` at the call, naming the program's devices, where it
  raised from `Rig_program.load` while linking.
- `Nx.svd` and `Nx.svdvals` under `Rune.jit` on this process's host stop
  each matrix's Jacobi sweeps once a sweep changes nothing, giving the same
  values, where they ran a count fixed by the size: up to 3x faster at
  k = 32 to 128.
- `Nx.eigh` and `Nx.eigvalsh` under `Rune.jit` on this process's host stop
  each matrix's Jacobi sweeps once the next would rotate nothing, giving the
  same values, where they ran a count fixed by the size: 1.3-3.9x faster at
  k = 32 to 128.
- `Nx.attention` under `Rune.jit` gives `+0`, as a sum of zeros, where a
  row's weights in earlier tiles of keys underflow to zero beside a later
  tile's: a negative value there left `-0` in `o`.
- `Rune.jit` on a GPU stores a stack along the last axis with that axis
  first, so that each piece writes neighbouring elements: 4 pieces of
  `[4096; 64]` stacked along a new last axis wrote one element every 4, and
  their stores took twice as long. A stored assembly of dense pieces writes
  its fill only where no piece lies, beside the pieces, where it filled every
  element first.
- `Rune.jit` stores an assembly (`Nx.stack`, `Nx.concatenate`, `Nx.set`,
  `Nx.pad`) unless it is one view over its background: selected, every piece
  computed at each element, and the host ran 33 stacked rows uncompiled.
- `Rune.jit` raises the `Failure` that names a missing compiler library, as
  NVRTC's, and any failure inside the compiler, at the call, where it
  evaluated the program uncompiled. On a set of GPUs, which has no eager
  kernels, a missing NVRTC raised nx's "no kernels to compute" in place of its
  cause. A call is evaluated only where the compiler declines it, as for an
  operation it does not lower.
- `Rune.jit` compiles a call that adds to a `Rune.Total` under `Rune.grad`,
  and the derivative of a scan whose step gives back its carry. Both were
  evaluated uncompiled.
- `Rune.jit` walks every scatter's updates in a kernel of its own, many updates
  into few targets in chunks, where it compared each element with each update:
  2^20 updates into 16 targets take 0.06 ms on an RTX 5000 Ada, against 2.8.
- A compiled `Nx.scatter` of a float16 on the host keeps a signalling NaN
  where no update lands. One of its forms selected the target's elements in
  float32, which quieted it.
- `Rune.jit` on the host computes `Nx.attention` a vector of each row's
  columns at a time, and splits a decode step's keys across the cores:
  8 heads decoding over 4096 float32 keys take 0.10 ms where they took
  0.22.
- `Rune.jit` computes the gradient of `Nx.attention` on CUDA's tensor cores
  in kernels of its own for float16 and bfloat16 keys and values of up to
  64 dimensions, recomputing each weight from `lse`, where it ran the
  derivative's contractions over the whole pair loop: 8 heads of 2048
  bfloat16 rows take 0.55 ms where they took 2.3 ms on an RTX 5000 Ada.
- `Nx.attention` differentiates through one construct of its own, linear in
  the tangents and transposed by flipping it, which recomputes each pair's
  weight from `lse`: reverse mode keeps the call's operands, `o` and `lse`,
  where it kept the composition's weights of `[lead…; hq; tq; tk]`. Under
  `Rune.jit` over keys cut across devices the pair program reads the whole
  call's coordinates.
- `Rune.jit` computes `Nx.attention` in kernels of its own, folding each
  query row over its keys in tiles with an online softmax, where it composed
  contractions that stored the scores: nothing of the pair loop's shape is
  held, a tile the mask hides is skipped, float16 and bfloat16 run both
  products on CUDA's tensor cores, and a decode step splits its keys. On an
  RTX 5000 Ada, 8 heads of 2048 bfloat16 rows of 64 take 0.11 ms where the
  composition took 2.5 ms, and gpt-oss's decode attention 15 us where it
  took 315.
- `Rune.jit ~beam` (and `BEAM`, `JITBEAM`) compiles a program over devices
  of which none is named by its kind, such as software devices or `CUDA:1`
  alone. It evaluated such a program uncompiled, with the right values and
  no error. A search now times its candidates on a device of the kernel's
  target.
- `Rune.jit` stores a result through a view of its own shape, so its kernel
  keeps each of the result's axes: attention's scores and every batched
  contraction keep their batch axis apart from the rows, and the scores of
  8 heads at 2048 positions run 1.3 times faster on an RTX 5000 Ada.
- A compiled `Rows` segmented contraction, such as `Nx_quant.apply_experts`
  and `Nx.matmul_segments`, groups its rows itself. With fewer rows than
  experts, or more experts than a matrix has elements, each row streams its
  own expert's matrix. Otherwise it routes them by counting into blocks of
  one expert, each block reading its expert's matrix once: 4 rows below 5
  rows an expert, 8 below 16 and 64 from 16, on a tensor core where one
  takes them. On fudge's RTX 5000 Ada, gpt-oss-20b's experts at a 512-token
  prefill take 3.69-3.82 ms, from 4.63-4.72 through `Nx.map_segments`, the
  512-token prefill 171-172 ms from 183-184, one token's routed MXFP4
  product 59-67 us from 66-79, and the 12-token prefill 29 ms from 52 when
  it streamed below 4 rows an expert. The cost, until tolk
  lays such products out without a core: a float32 routed product, which
  no tensor core takes, in blocks of 64 rather than streamed in blocks of
  16, 24-25 ms from 16-17 for 512 tokens of gpt-oss's MXFP4 gate and up
  projection.
- `Rune.jit` compiles `Nx.unique ~size`, its numbering lowered to sorts and
  scatters, and `Rune.vmap` maps it, each lane's keys led by the lane.
- `Rune.jit` on a GPU, or on any set with a device whose work does not run
  on the host, compiles an assembly of many pieces, such as `Nx.stack` of
  33 or more rows: its program was declined for nx to evaluate, and such a
  set, which has no eager kernels, raised.
- A compiled `Contracting` segmented contraction, such as a grouped
  product's weight gradient, keeps each group's bits whatever the other
  groups' counts, as `Nx_kernel.S.contract` promises: a group's terms were
  summed at their positions among all groups'.
- `Rune.jit` over values cut along an axis that a fold, a scan, a gather or a
  scatter reads (`Nx.sum`, `Nx.cumsum`, `Nx.take_along_axis`, `Nx.cummax`'s
  derivatives) compiles as many programs whatever the number of devices: each
  device stored its part of the closed result at its own offset, a program per
  offset or alignment. `Nx.take_along_axis` over 8 software devices made 22
  programs, and makes 10.
- Compiled loops copy less: a nested loop's or switch's result is stored
  into its carry once, cycle or not, and a switch's branches share their
  results' buffers. `Norn.Nuts.step` on eight schools: 330 kernels, from 364.
- A compiled call over several devices runs as one program, its storage
  planned into an arena per device made for the call: on a GPU it holds at
  most what the plan places at once, where it held every value it computed
  until the GPU caught up. A data-parallel step over 16 software devices
  links the code of 11 kernels where it linked 656.
- A compiled scatter of few updates into a donated array on a GPU, such as
  a decode step's `Nx.set` of one row into its key cache, runs no more
  threads than its updates need: 8.2 µs a call on CUDA, from 12.2 µs.
- A compiled negation or absolute value of a `float16` or `bfloat16` constant
  keeps a signalling NaN's bits, as nx's sign operations do: it went through
  a float32 conversion that the compiler folded, which quieted it.
- A sum's cotangent (`Nx.Placement.partial`) lies whole, where the sum
  lies with no sum, and a contribution that is a sum, as a product of a sum
  gives, closes where the transpose gives it. Gradients through
  tensor-parallel products so lie where their parameters do.
- `Rune.Probe.collect` raises `Out_of_memory`, `Stack_overflow` and
  `Sys.Break` again where it returned them as an `Error`, which a caller could
  drop.
- `Rune.jit` on a GPU whose compiler's library is missing (NVRTC, comgr or
  MTLCompiler) evaluates each call uncompiled, as for any program tolk
  declines, and says why under `RUNE_JIT_DEBUG`; its first compile raised
  `Compile_error` naming `NVRTC_PATH` or `COMGR_PATH`.
- A `Rune.jit` call allocates 63 fewer words on a hit and 66 fewer where
  its program checks: it builds no closures for checks it does not make or
  for reading its arguments, no table of argument pieces or list of leaves
  for a program over one device, and no list of the lanes it compares with
  each traced program's.
- The gradients of `Nx.gammaincinv` and `Nx.gammainccinv` run through their
  last step alone, as the beta's inverses' do, where they ran through every
  Halley step: the compiled gradient is half the program and compiles in
  half the time. Their derivatives past the second are no longer the
  quantile's, and are 0 where the quantile is subnormal.
- `Rune.jit`'s first call lowers its program once where it donates arguments
  (`Nx.donate`) or passes strided views, such as transposed weights. It
  lowered it a second time, at that call's layouts and donation.
- `Rune.jit` multiplies MXFP4 weights by `bfloat16` activations on tensor
  cores: `Nx_quant.apply` and `Nx_quant.apply_experts` enter each scaled value
  as the `bfloat16` it is.
- `Rune.jit` converts `float16` and `bfloat16` by tolk's casts, so a product of
  these dtypes, or of operands cast from them as kaun's attention scores are,
  takes the tensor cores of CUDA, NV and AMD GPUs.
- `Rune.jit` compiles a program over several devices that places a cut
  argument whole on each device, as fully sharded training's forward and
  backward do, where it evaluated it: each call holds within RFC 0005's bound.
  The kernels such a program makes no longer stay the same over 2 devices as
  over more; they do not grow with the number of devices.
- A compiled program over several devices assembles a value from its pieces
  in storage of its own, one store per piece, a copied piece copied into its
  region, so each piece may go once it is stored; it read every piece in one
  kernel, all held beside the result. A device's window of a value gathered
  whole on it reads only the pieces within the window: the cotangent of a
  weight cut across devices and placed whole on each no longer copies every
  device's sums to every other.
- `Rune.jit` over several devices compiles a function that reads a table
  computed from constants, which it evaluated: a sum or product over a
  sub-byte `Nx.bitcast` (`Nx_quant.apply` of Q4_K and Q6_K weights by a
  vector) and an `Nx.exp2` or `Nx.sin` of an arange, as rotary embeddings use.
- A compiled real contraction (`Nx.matmul`, `Nx.dot`, `Nx.einsum`,
  `Nx.contract`) promises `Nx.contract`'s bound, `γ(K + 1, 2u)`, which a
  matrix unit that truncates its sums meets. rune stated `γ(n + 1 + s)` at
  `u`.
- `Rune.scan` over rows `[t; 1; f]` split along their batch axis runs
  eagerly, and `Rune.jit` compiles it: eager computation raised at `Nx.get`
  of a row, and a compiled call evaluated.
- `Rune.jit` over cut values compiles as many kernels whatever the number of
  devices where a loop reads its window's coordinates (`Rune.lane_index`,
  `Nx.tril`, `Nx.eye_at` at a cut placement, `Nx.argmax` along an axis no
  device cuts): each device made kernels of its own. A fold, scan, gather or
  scatter over a cut axis passes each tile's start so too (`Nx.argmax` and
  `Nx.take_along_axis` along it, the positions of `Nx.cummax`'s derivative),
  so each device's own partial kernels are one program.
- Under `Rune.vmap` over values cut along the mapped axis, `Rune.lane_index`'s
  indices lie where the lanes' rows lie, cut as they are; they were whole on
  every device.
- `check_grads` and `check_transpose` write their values as the shortest
  decimal that reads back, the same text on every system: `-1000000` where
  they wrote `-1e+06`, or `-1e+006` under Windows.
- `Rune.jit` compiles `Rune.scan` and `Rune.iterate` over values on several
  devices of one set: one loop whose trips run each device's kernels and
  moves of the step, with eager's placements and bits. Such programs were
  evaluated, trip by trip.
- `Rune.jit` compiles programs over devices of several targets, such as a GPU
  beside a software device: each device runs kernels compiled for its own
  target. Such programs were evaluated, and on a set without kernels raised.
- A compiled call over several devices given a donated argument lends each
  device's piece of it to the result's piece there, so an update of state cut
  across devices writes in place; such calls were evaluated. A program over
  several devices holds no memory between calls: what it computes on each
  device is made per call and returned once that work is done.
- A compiled program over the software devices of one set compiles kernels
  that do not grow with the number of devices, where the cut is even: each
  piece is stored into a view of its run of storage, wherever the run lies. A
  data-parallel step over 16 devices made 73 programs and makes 13.
- `Rune.jit` compiles programs over several devices of one set, values cut
  across them, whole on each or whole on one: each device computes its
  windows in kernels of its own, compiled once per target, with eager's
  placements. Such programs were evaluated. `switch`, `remat`, custom rules,
  checks and totals over several devices are still evaluated, as are
  programs that gather a cut argument, as fully sharded training gathers its
  weights.
- A loop's step that runs a construct over none of the step's values, such as
  a scan over a capture, executes its `Rune.callback`s and offers its
  `Rune.Probe` emissions every trip: the construct ran once, so a callback ran
  for one trip, and `Rune.jit` offered one trip's emissions.
- A compiled call of nested loops no longer raises or evaluates its program
  depending on how much the process compiled before it.
- A compiled loop whose step reads the result of a loop before it runs that
  loop once: it ran again in every trip, so a chain of loops took time
  exponential in its length, and the gradient of an `Ode.kvaerno5` solve in
  jera never finished.
- An evaluated `Rune.jit` call, as one over values on several devices,
  gives each donated argument, and in a program of operations alone each
  value it makes, to the operation that reads it last as a donation, so an
  optimiser update writes its state in place; a result over a donated
  argument's memory is no longer copied. A fully sharded step holds its
  share of the state, its activations and about two layers.
- An evaluated program finds the values it drops with fewer words: the eager
  gradient of a scan whose step holds a root allocates 3.2% fewer.
- Reverse mode records each operation with fewer words: kaun's MLP train
  step with Adam allocates 27,157 words where it allocated 28,073.
- A `custom_jvp` tangent map run on values, under `grad` or `jvp` with no map
  or traced function between, adds to a `Total` as one sum from `-0.`, as
  `rune.mli` states and a traced rule does: its additions reached the total one
  by one, which can round otherwise.
- A `root`'s `linear_solve` run by a held lane, in an `iterate` whose lanes
  stop apart or a `switch` whose lanes take different branches, treats it as
  held: `lanes` of the map raises, its checks pass and a callback skips it.
  It read every lane's value, raised on a check of the held lane's zero
  cotangent and ran the callback for the held lane.
- An evaluated program, such as `Rune.jit` over values on several devices,
  drops each value after its last use, as eager code does: it held every value
  until the call returned, 3.5 times the memory of a sharded optimiser update.
- A compiled loop's step that writes rows into its carry with `Nx.scatter`,
  or `Nx.set` by positions, stores those rows alone, and so does a compiled
  scatter into a donated argument whose memory its result takes, where a
  scatter of up to 16 updates along its axis rewrote every element of the
  target. It holds for `Set`, `Max`, `Min` and an `Add` other than a float
  narrower than 32 bits, at dtypes of 8 bits or more, into the carry itself
  (`rune.mli`'s Loops and rules state when). `Rune.iterate`'s docs give the
  pattern for a loop that writes a row per step.
- `Rune.lane_count a` is `Some n` inside the map named `a` of `n` lanes and
  `None` outside it, where `lanes` raises. A `jit` keys its programs on each
  answer its trace got about the maps around it, `None` included, so a
  compiled function whose trace asked about a map, traced outside it and
  called inside it, traces again.
- **Breaking:** a `jit` call's checks (`Nx.check`, a sampler's parameters, a
  `switch` index, an `iterate` past `max`) are one check of the call. Off the
  host the call compiles, returns without waiting for its device, and its
  failure raises at the next wait on its set, as an eager `Nx.check`'s does; an
  eager `switch` or `iterate` still raises at the call.
- Derivative rules allocate fewer words per operation: a reduction's
  derivative keeps its fused program, and a broadcast's and a contraction's
  transposes skip unused work. `Rune.value_and_grad` of a three-layer MLP
  allocates 13,760 words where it allocated 16,024.
- Derivatives taken on several systhreads of one domain no longer race on
  the domain's tables of derived plans: a thread that took over while another
  grew a table could miss plans and derive them again, or loop in a bucket
  being relinked.
- A function traced by `scan`, `remat`, `custom_jvp`, `custom_vjp` or
  `custom_transpose` that calls `Rune.lanes` or `Rune.lane_index` of a `vmap`
  no longer raises when a `vmap`, `grad` or `jvp` around that map holds its
  arguments. A traced `custom_jvp`'s result holds the map's lanes only where it
  is computed from a value the map holds or from `Rune.lane_index`; a traced
  `custom_vjp`'s or `custom_transpose`'s results always hold them.
- A compiled `Nx_quant.apply_experts` contracts each row with its own
  expert's matrix alone, where it computed every expert's product for every
  row and kept one: 32 experts cost 32 times the work. Its gradient in `x`
  compiles alike.
- The derivative budget of `Nx.gammaincinv` and `Nx.gammainccinv` in `p` is
  stated at the smaller tail `min (p, 1 - p)`.
- A compiled `Nx.eigh` of a matrix whose norm passes its dtype's range, such
  as `float32` `[[2.5e38, 1e38], [1e38, -2.5e38]]`, returns its eigenvalues
  and eigenvectors instead of NaN: the rotations run on the matrix scaled by
  a power of two, as a compiled `Nx.svd`'s do. An eigenvalue past the range
  is an infinity.
- **Breaking:** transformations take a structure (`Nx.Ptree.t`) for each value
  whose arrays they read, of mixed dtypes in one pass: `grad p f params`,
  `value_and_grad p f`, `jvp p q f params tangents` and `vjp p q f params`.
- **Breaking:** `value_and_grad_aux p x f` takes the auxiliary value's
  structure `x`. `grad'`, `value_and_grad'`, `jvp'` and `vjp'` take functions
  of one array, as alpha3's `grad` did.
- **Breaking:** `vjp` and `vjp'` return the result and its pullback, which
  maps the result's cotangents to the arguments' and may be applied many
  times, in place of taking the cotangent as an argument.
- **Breaking:** `custom_jvp p q rule` and `custom_vjp p q rule` take a `rule`
  returning the result with its tangent map or its pullback, closing over its
  residuals, in place of `~fwd`, `~jvp_rule` and `~bwd`.
- **Breaking:** reverse mode transposes a `custom_jvp`'s tangent map, and
  forward mode of a `custom_vjp` with a float result raises unless a reverse
  mode around it applies the pullback; both differentiated `fwd`.
- **Breaking:** `vmap s f` maps axis 0 of every array of its arguments, `s`
  being `f`'s signature (`Nx.Ptree.fn`, built with `@->` and `returns`).
  `Nx.item` of a lane raises.
- **Breaking:** `vmap`'s `?in_axes`, `?out_axes` and `?axis_size` go: a value
  every lane shares is captured, another axis is `Nx.moveaxis`, and
  `?axis_name` is `?axis` from `Rune.axis ()`.
- **Breaking:** a complex array is differentiated as its two real parts: the
  gradient of a real function of `z = x + iy` is `∂f/∂x - i ∂f/∂y`, against
  whose conjugate a step descends.
- **Breaking:** where the operands of `Nx.maximum` or `Nx.minimum` tie, each
  takes half of the derivative; the second took all of it. The `Rune`
  interface states each operation's derivative at its kinks.
- **Breaking:** `grads`, `value_and_grads`, `value_and_grads_aux`, `vjps`,
  `jvps`, `custom_vjps`, `custom_jvps` and `vmaps` are removed: use the
  structured functions with `Nx.Ptree.(list tensor)`.
- **Breaking:** `jvp_aux` is `jvp` with the auxiliary arrays in the result's
  structure. `no_grad` is removed: `detach` the values whose derivative must
  be zero.
- **Breaking:** `finite_diff`, `finite_diff_jacobian`, `check_gradient`,
  `check_gradients` and their types are removed: `check_grads p f params`
  compares a gradient with central differences.
- **Breaking:** `debug` is removed: `program` and `pp_program` print what a
  function computes.
- **Breaking:** `scan`, `scan'`, `iterate` and `iterate'` take the step as a
  positional argument, `scan c x y f ~init xs`, where they took `~f`.
- **Breaking:** a `scan` or `iterate` step is traced once, eagerly too: an
  OCaml `if` on `Nx.item` in it raises, so branch with `switch` or `Nx.where`,
  and a draw without `~key` raises. A step no longer draws from a key of its
  own taken from the scope around the loop, which shifted every draw after
  the loop by one key: it draws from a key in the carry or rows, or in a
  scope it opens at one with `Nx.Rng.with_key`.
- **Breaking:** a `custom_jvp` or `custom_vjp` rule and its derivative are
  traced at each call under `grad` of `grad`, a Hessian-vector product, a
  loop's step or a map capturing an argument, so `Nx.item` of one raises.
- **Breaking:** `lane_index a x` takes the map's name, which a map without
  `~axis` lacks, and an array whose devices hold the index. `lanes` and
  `lane_index` raise outside a map of that name, where they saw one lane.
- **Breaking:** `Nx.item` in a `root`'s `solve` of a value a transformation
  around tracks raises, since `solve` stages its operations; it read the plain
  value. Read it before the `root`, where `Nx.item` gives its primal.
- **Breaking:** a `scan` step returns a carry of the shapes it received; one
  whose shapes change raises at the trace.
- **Breaking:** under `vmap`, the gradient of an array an `iterate`'s step
  captures may be NaN where its lanes stop apart, where it was an exact zero:
  a held lane's zero cotangent meets its donor's infinite partial derivative.
- **Breaking:** `Total.add` of a value on another device set than its
  `collect`'s `init` raises, naming both sets; the addition was moved to the
  total's placement. Place the value with `Nx.place` first.
- **Breaking:** `Total.collect`'s `~zero` is `~init`.
- **Breaking:** `grad` of a complex scalar raises; it differentiated the real
  part. Take the real part with `Nx.real`, or use `vjp`.
- **Breaking:** `Jit_error` is removed: a function `jit` cannot trace raises
  `Invalid_argument`, as `Nx.item: the value is traced by Rune.jit`.
- **Breaking:** a `jit` program the compiler declines, such as one holding
  `lanes` or an operation it does not lower, is evaluated by nx. On a set
  without kernels, such as a GPU set, it raises
  `Invalid_argument "… has no kernels …"`, where one holding `lanes` compiled.

- Every operation nx computes has a derivative, `Nx.svd`, `Nx.eigh`,
  `Nx.eig`, `Nx.lu` and the special functions (`Nx.erfinv`, `Nx.lgamma`,
  `Nx.gammainc`, `Nx.betainc`, ...) included.
- rune differentiates the special functions in every argument and at every
  order, within budgets the `Rune` interface states.
- The complete factors of a tall `Nx.qr` or a non-square `Nx.svd`, and a
  block scale of `Nx.contract` that depends on the parameters, have no
  derivative: their tangents raise.
- Add `linearize`, a function's value and a tangent map that evaluates one
  forward pass's record without running `f` again, and `linear_transpose`,
  the transpose of a linear function.
- Add Jacobians `jacfwd'` and `jacrev'`.
- Add `custom_transpose`, a linear function with a given transpose, and
  `check_transpose`, which tests that transpose numerically.
- Add loops `scan c x y f ~init xs` and `iterate c ~max ~until f init` (and
  `scan'`, `iterate'`), branches `switch` and `cond` (and `cond'`), where only
  the taken branch computes.
- Add `root`, a solution differentiated through its residual by the implicit
  function theorem.
- A transformation of a loop or branch is a loop or branch of its function's
  transformation, and under `vmap` each lane stops or branches on its own.
- Add `remat s f`, whose reverse mode computes `f`'s intermediates again in
  the backward pass instead of keeping them.
- `scan`, `iterate`, `switch`, `root`, `remat` and `jit` trace their functions
  at the call, eagerly too: a loop's step runs once per trace, and `Nx.item`
  of a traced value or a draw without `~key` inside it raises.
- Add `jit s f` and `jit'`, which compile `f` through `tolk`, raven's
  compiler. A compiled function traces once per key (structure, dtypes,
  shapes, placements) and compiles once per memory layout.
- `jit`'s `?beam` searches kernels for speed and `?parallel` compiles
  candidates on several domains. Calls under `jvp`, `vmap` and reverse mode
  run programs derived from the traced one.
- A compiled call consumes the arguments donated to it (`Nx.donate`,
  `Nx.Ptree.donate`), and a result may take their memory. A failed `Nx.check`
  raises as the call returns.
- A compiled call's results match eager within the accuracy the `Rune`
  interface states; a program the compiler declines is evaluated by nx.
  `RUNE_JIT_DEBUG` reports why a call traced again.
- Transformations and compiled functions run over nx's device sets: a lane
  computes on the devices holding its row, and every tangent and cotangent
  lies at its array's placement, so a gradient lies where its parameter does
  and a backward pass runs wherever nx routed the forward pass. A tangent or
  cotangent given at another placement raises.
- Add map names `axis`, with `lanes`, every lane's value, and `lane_index`,
  the calling lane's index.
- Add `Total`, a sum code anywhere in a function adds to, and `Probe`, values
  code emits from inside a function, which the caller reads as it returns.
- Add `program`, `pp_program` and `eval_shape`, which trace a function without
  computing it and print its program or give its results' shapes.
- Rune depends on `tolk` and `rig`.

- `grad'` of `Nx.sum (Nx.cumprod x)` keeps the terms past a zero: at
  `[2; 3; 0]` it is `[4; 2; 6]`, where it was `[1; 2; 6]`.
- `Nx.cummax` and `Nx.cummin` pass each running extremum the derivative of
  the first element that reached it: `grad'` of `Nx.sum (Nx.cummax x)` at
  `[3; 1; 2]` is `[3; 0; 0]`, where it was `[1; 0; 0]`.
- `jvp` of `Nx.pow_s x 2.` at `0.` is `0`; it was NaN.
- Derivatives of `Nx.sign`, `Nx.qr`, `Nx.cholesky`, `Nx.solve` and `Nx.inv`
  are right on complex arrays. `Nx.sign`'s was zero.

### Jera (new)

- `Minimize.bfgs` and `Minimize.lbfgs` take the same steps on a problem scaled
  by a power of two whose values and gradient scale exactly. `bfgs` ended
  `Stalled` from about `x` of `2^-256`, where `1 / yᵀs` squared overflowed, and
  both fell back to steepest descent once `yᵀs` underflowed.
- Eager `Minimize.solve` with a gradient method or `levenberg_marquardt`, and
  `System.solve`, allocate up to 9 % fewer words per iteration. Results are bit
  for bit unchanged.
- A lane of `Quad.adaptive`, `Quad.cubature`, `Quad.tanh_sinh`, `Quad.qmc` or
  `Piecewise.adapt` that ends `Not_finite` holds its last finite estimate in
  `Solution.best`, as `jera.mli` states, instead of the non-finite one that
  ended it; a lane with none holds zero.
- An Ode solve stops a lane whose step falls below `eps` times its first
  step, as well as below the time's resolution, so a lane near `t = 0` ends
  `Stalled` or `Not_finite` as it does elsewhere. Near 0 the floats' spacing
  is subnormal, and a lane needed some 460 rejections to stop there: a field
  non-finite past `t0 = 0` spent its budget where the same field past
  `t0 = 1` ended `Not_finite`.
- `Ode.path`'s domain runs to `t1` itself, as `jera.mli` states: its last
  break was `t0 + (t1 − t0)`, which rounds apart from `t1` (one ulp over
  `[-7.074863082399303, 4.437342817489506]`), and `Piecewise.eval` at `t1`
  raised. Every Ode solve's search and answer now take a step's start, end
  and size from one rule, so the answer retakes the search's steps to the
  bit.
- A lane that did not converge has a zero derivative in `Quad.adaptive`,
  `Quad.cubature`, `Quad.tanh_sinh`, `Quad.qmc` and `Piecewise.adapt` wherever
  the integrand's derivative is finite at the search's first points, where it
  could be NaN. Each answer evaluated the points it drops (an unconverged
  lane's, an unused piece's, a chunk past a lane's end, padding) through the
  tracked integrand and masked the result, so a pole there gave 0 × ∞; such a
  point is now evaluated at the lane's first search point and adds zero.
  `jera.mli` states that case in Quad's solves and `Piecewise.adapt`.
- `Quad.tanh_sinh` converges on a half-line for an integrable singularity at
  its end, as `jera.mli` states, where it ended `Not_finite`: the schedule's
  padding nodes were evaluated at the end itself.
- `Root.newton` and `System.anderson` end a lane `Stalled` where a step
  overflows to `±∞` while `f` stays finite there, as `tanh` does, and keep
  its last finite estimate: `Solution.best` held the infinity.
- A `Minimize.bracket` that spends its budget advises an absolute term in
  `tol` as well as a narrower bracket: a relative tolerance at a minimum at 0
  cannot be met however narrow the bracket.
- `Minimize.bracket` ends an element `Stalled` where its ends are adjacent
  floats and half the bracket misses `tol`, as `Root.bracket` does, where it
  reported `Converged`.
- `Minimize.iterates` of `levenberg_marquardt`, `lbfgs` and `newton` on a
  start of no unknowns returns its rows of no element, as `bfgs`'s does, where
  each raised `Invalid_argument` from a reshape or a maximum of no term.
- An Ode solve whose steps fall below the time's resolution because every
  larger attempt met a non-finite field ends `Not_finite`, where it ended
  `Stalled` with a report that the solution may blow up. `jera.mli` promised
  `Not_finite` for a non-finite field at an accepted state, which never
  happens: the last stage enters the error estimate, so such an attempt is
  rejected.
- `Ode.path` raises `Invalid_argument` at the call for a state with a leaf
  that is not a float tensor, as `jera.mli`'s conventions state for static
  preconditions. It raised only after the whole solve.
- `Solution.evaluations` of `Ode.solve`, `sample`, `path`, `event` and
  `delay` counts the answer's pass, one evaluation at the start and each
  accepted step's again, as well as the search: a budget-3 `tsit5` solve
  reported 20 evaluations and made 39. kvaerno5's answer counts its stages'
  Newton iterations. The solves' Cost sentence states the counts: two to
  choose the first step and the method's evaluations per step per attempt,
  where it said one fewer.
- `Piecewise.cubic` with `` `Clamped (s0, s1) `` through two knots takes the
  slopes `s0` and `s1` at its ends, as `jera.mli` states. It drew the line
  through the two samples and ignored them.
- A step's stages at `c = 1` read the field at the step's end itself, in
  `Ode.march` and every Ode solve, as `jera.mli` states: they read it at the
  start plus the size, which rounds apart from the end where the size does.
  Over `[a, b]` with `a = -7.074863082399303` and `b = 4.437342817489506`,
  `a + (b − a)` is one ulp below `b`, so a field that switches at one of
  `at`'s times was read on the wrong side. `Ode`, `Sde` and `Split` marches
  now take each step's start, end and size from one rule. Results change in
  their last bits; `Split.march` merges a step's last kick into the next
  one's first as `h last + h first`.
- `Quad.tanh_sinh` gives an element that did not converge a zero derivative,
  as `jera.mli` states, where it could be NaN: its answer evaluated the
  integrand's derivative at nodes near a singular end, where it overflows, and
  multiplied it by zero. The answer now evaluates such an element's nodes at
  the range's midpoint or anchor, as it does nodes past a lane's final level.
- `System.lanes` on lanes of no unknowns, a guess of shape `[l; 0]`,
  converges; its answer raised `Nx.stack`'s error.
- `Solution.evaluations` of `Quad.adaptive`, `Quad.tanh_sinh`,
  `Quad.cubature`, `Quad.qmc` and `Piecewise.adapt` counts the answer's final
  pass over the partition, chunks or schedule, as well as the search, and
  `tanh_sinh` counts its chunks of 64 whole. It counted the search alone. Each
  method's Cost sentence states the pass: `qmc` evaluates all `budget` chunks
  again, `tanh_sinh` its whole schedule.
- `Minimize.iterates` of a gradient method on a start of no unknowns returns
  its rows of no element, as `Minimize.solve` converges there, where it raised
  `Invalid_argument` from `Nx.reshape`.
- `Quad.Range.v` and `Quad.Box.v` raise `Invalid_argument` naming themselves
  and their ends' shapes when the ends do not broadcast, where `Range.v`
  raised `Nx.broadcast_arrays`'s error.
- `Quad.qmc` returns the integral over a box of any size and orientation, its
  signed volume times `f`'s mean. It returned the mean alone, the integral
  over a unit box: `f = 1` over `[0, 2]²` gave 1. Its error and derivative
  scale with it, and the derivative reaches the corners.
- `Minimize.solve` with `nelder_mead` on a start of no unknowns converges at
  once, as the other methods do, where it raised `Invalid_argument` from
  `Nx.max` while writing its report.
- `Root.newton` keeps a lane's last estimate where `f` was finite, where it
  held the iterate at which `f` was not, `−∞` after a step that overflowed:
  `Solution.best` now reads a finite estimate, as `jera.mli` states.
- `Root.bracket` raises `Invalid_argument` naming itself, `lo` and `hi` and
  their shapes when its ends do not broadcast, where `Nx.broadcast_arrays`
  raised its own error.
- `Root.bracket` ends an element `Stalled`, where it reported `Converged`, when
  its bracket closes on adjacent floats whose half-width misses `tol`, as under
  `Tol.abs 1e-300` or `Tol.ulps` at a zero of 0. A zero at a given end has
  error `0`, where it was half the given bracket.
- `Minimize.solve`'s `budget` counts `nelder_mead`'s trips, the iterations
  of its simplex, as it counts every other method's iterations. It counted
  evaluations and checked them only after a trip and its restart test, so a
  lane could end several evaluations past its budget. A budget sized in
  evaluations now allows more work: one to `n + 3` evaluations per trip.
- A derivative through `Linear.solve`, `System.solve`, `Minimize.solve` or an
  implicit `Ode` method whose linear solve misses its solver's bound raises
  `Invalid_argument` naming the entry point, as `Root` and `System.lanes` do.
  It was NaN in every element.
- `Minimize.bracket` raises `Invalid_argument` naming itself, `lo` and `hi`
  and their shapes when its ends do not broadcast, where `Nx.broadcast_arrays`
  raised its own error.
- `Sde.sra1` and `Sde.reversible_heun` read a time-dependent field at each
  step's end time, where they read it at the start plus the step's size,
  which can round apart from `at`'s times.
- `Minimize.bracket` evaluates no two points closer than `√ε |x|` plus a
  third of the tolerance's scale, as Brent's `localmin` does, and ends an
  element `Stalled` when its bracket narrows to that step short of `tol`.
  It reported `Converged` where values of `f` closer than that differ only by
  their rounding: `1 + (x − c)²` under `Tol.ulps 4` converged 4.5e7 ulps from
  `c`. A tolerance finer than about `6 √ε |x|` (1e-7 relative in float64)
  now ends `Stalled`; loosen it.
- `Sde.milstein` evaluates the diffusion three times per step, as `jera.mli`
  states, where it took four. Results change in their last bits.
- `Linear.gmres` checks its answer at `r = 0` with one application of `a`,
  where an `a` that is not linear reported `Converged`, and `Linear.solve`
  applies `a` once to a system of no unknowns, checking its layout. A gmres
  solve takes one more application.
- A `Sde.Brownian` path whose finest intervals are below the floats' spacing
  near its times, as past depth 24 in float32 over `[0, 1]`, no longer returns
  wrong increments: it agrees with every shallower path of its key.
- `Minimize.bracket` ends an element whose bracket is too wide to shrink to
  `tol` within its budget `Budget_spent`, where it reported `Stalled`: golden
  steps take `[-1e100, 1e100]` past it. `jera.mli` states the budget, `3b + 9`
  evaluations for a `b`-bit dtype (201 in float64).
- An eager `Minimize.nelder_mead` solve takes about half the time: a step
  runs the restart test only once the simplex meets `tol`. Results are
  unchanged.
- `Minimize.lbfgs` and `Minimize.bfgs` stage 6 to 9% fewer operations per
  step and allocate less, taking each kept pair's `1 / yᵀs` and the gradient's
  bound once: an eager L-BFGS solve runs about 7% faster. Results are unchanged.
- `Minimize.nelder_mead` counts a value of `f` of −∞ as +∞, as it states for
  every non-finite value: it took −∞ for a minimum and reported `Converged`
  past `f`'s domain.
- `Minimize.nelder_mead` no longer reports `Converged` off the minimum where
  `f` is not finite at a convergence probe, or where its differences there
  overflow when squared, as when `f` is scaled by `1e170`.
- `Minimize.nelder_mead` under `Tol.rel` or `Tol.ulps` no longer reports
  `Converged` at 0 where 0 is no minimum: a simplex collapsed there probed
  at a step of 0. It probes at the first simplex's step instead.
- `Minimize.nelder_mead` probes both ways along each axis before it
  converges: in a box it reported `Converged` off the constrained minimum,
  as at 0 for `½ (x² + (x + 1)²)` with `x ≤ 0`, whose minimum is −1/2.
- `Minimize.bfgs` and `lbfgs` no longer spend their budget at a minimum they
  have reached: a search that spends its trials on a move within `ε |x|∞`
  and measures no curvature puts the lane at the floats' limit, so it converges
  instead of searching on.
- `Minimize.bfgs` no longer ends `Stalled` after a first step on a stretch
  where the objective is linear: the update divided by a zero `yᵀy`.
- `Minimize.bfgs` and `lbfgs` converge a lane only once their search measured
  the curvature along the step it is judged on: a soft component left after
  the stiff ones converged ended `Converged` up to 7000 times `tol` off.
  This costs a converging lane one more search.
- `jera.mli` names the absolute term `bfgs` and `lbfgs` need beside a relative
  term `r`, `√(r ε κ) |x|∞`: the resolution `ε κ |x|∞` it named could stall
  them at a minimum they had reached.
- `Minimize.bfgs` and `lbfgs` no longer converge past `tol` at a minimum
  whose tolerance scale squared is below the floats' range: the gradient's
  bound rounded to 0 there, and L-BFGS converged 12 times `tol` from a
  minimum near 1e-289 under `Tol.ulps 4`.
- `Minimize.solve` under a tolerance finer than the floats resolve ends a lane
  `Stalled` near the minimum instead of `Budget_spent`: Newton and Newton–CG
  stepped between floats for up to 31 000 evaluations. Newton's search now
  asks the gradient's norm to fall where `f` cannot show a decrease.
- `Minimize.bfgs` and `lbfgs` bound their error by the step plus the
  gradient's bound whatever their readings: BFGS stalled at an answer
  `1e-101` from a zero component under `Tol.v ~rel:1e-10 ~abs:1e-14`, its
  readings above 1.
- `Minimize.solve` counts an error of at least `ε κ |x|∞` per component, `κ`
  the condition its newest moves measured: BFGS and `levenberg_marquardt`
  converged under `Tol.ulps` with a component 4e-17 from its zero at 0,
  where the gradient rounded to 0. Under a tolerance finer than that, lanes
  now end `Stalled` even where they land on the minimum, coupled or not: a
  relative tolerance `r` fails at every component below `ε κ |x|∞ / r`, and
  an absolute term of `ε κ |x|∞` avoids it.
- `Tol.pp` and Jera's messages write each float as the shortest decimal that
  reads back, the same text on every system: `abs 1000000` where they wrote
  `abs 1e+06`, or `1e+006` under Windows.
- `Root.newton`, `System` and `Minimize.solve` converge where `|δ| / (1 − q)`
  meets `tol` at the answer `x + δ`, `q` in `tol`'s scaled norm: Broyden ended
  38× past `tol`; a map whose rate rises near its zero 245×, now at most 99×.
- `Minimize.bfgs` and `lbfgs` also bound their error by the gradient over the
  least curvature their steps measured (L-BFGS converged 264× past `tol`); they
  stall more lanes under tolerances near the floats' resolution.
- These solves resolve a step below the least normal float to the subnormals'
  spacing: one that underflowed to 0 counted as a zero, so a lane converged
  under `Tol.ulps` at a subnormal fifty spacings from its zero.
- `Root.newton`'s, `System.newton`'s and `System.lanes`' docs no longer promise
  that a wrong derivative cannot end a solve early: one wrong by orders of
  magnitude at the answer can.
- `Ode.path` takes again only its accepted steps, whatever its `budget`: it
  took a step of zero length in each slot past them. Compiled, its search
  writes each attempt's records alone, where it wrote them through a mask
  over every slot.
- `Minimize.solve` and `System.solve`'s methods and `System.lanes` add the
  matrix products that steer them, `Jᵀ J`, `Jᵀ r`, `H ∇f`, `B s` and their
  like, in a fixed pairwise order, so a compiled solve rounds them as an eager
  one: a compiled Levenberg–Marquardt fit differed from eager from its first
  step. The factorisations they call, `Nx.solve`, `Nx.qr` and `Nx.inv`, still
  round as the compiled program allows; `Tol`'s doc names the solves whose
  compiled decisions match eager.
- `System.lanes` allows for the subnormals' absolute rounding when it checks
  a lane's linear solve. A lane whose zero has an unknown below the normal
  floats failed the check and ended `Stalled`.
- `System.newton`, `System.broyden` and `Minimize.levenberg_marquardt` measure
  their merit, Jacobian update and cost on the residual or step divided by its
  largest magnitude. Below about `1e-154` the squares underflowed: Newton
  accepted every full step, Broyden never updated its Jacobian and the
  Levenberg–Marquardt ratio read `0 / 0`.
- `Sde.march` queries the Brownian path once per step instead of twice,
  carrying its value and integral from each step's end to the next step.
- `Sde.milstein` gives no NaN on a step whose span rounds to zero, as 4 steps
  over `[1, 1 + 2^-52]` make.
- `Sde.Brownian.v` raises on ends that round together in its dtype, as `1` and
  `1 + 1e-9` in float32, or whose span overflows it. Such a path made every
  query NaN.
- Each interval's last step changes in `Ode.march`, `Split.march` and
  `Sde.march`, so their results change in their last bits. Step `j` starts at
  `at.(i) + j h`, held at `at.(i+1)` where that rounds past it; every step but
  the last has size `h`, and the last runs from its start to `at.(i+1)`. It
  used to end a rounding error past `at.(i+1)`, so `Sde.march` to the path's
  end could raise, as over `[0, 0.3]` in 10 steps.
- `Ode.march`, `Split.march` and `Sde.march` accept monotone times a tiny gap
  apart. Their check multiplied each gap by the first, which underflowed to
  zero, and raised, for gaps of `1e-162` in float64.
- `System.solve`, `System.lanes` and `Minimize.solve` measure the steps of
  unknowns below about `1e-140` without underflow in their convergence test.
  Such a lane could stall at its zero, or converge farther from it than `tol`
  allows.
- `Root.newton`, `System.solve`, `System.lanes` and `Minimize.solve` end a lane
  whose step cannot move its estimate `Stalled` unless its error meets `tol`.
  It used to converge with its error past `tol` under a tolerance near an ulp
  or a slowly contracting search.
- Every function is polymorphic in its data's device set, which its types
  carry: `('a, 'd) Solution.t`, `('x, 'f, 'd) Minimize.t`, `('b, 'd) Grid.t`
  and the like. Constants are placed whole on each device the data lies on.
- `Sde.Brownian.v` takes a key of the path's set and `Brownian.walk`
  replaces `Brownian.ptree`; `Quad.qmc` takes such a key. A Rule's
  `Quad.Rule.nodes` are host values, and `Quad.Rule.nodes_at` places them.
- `Linear.dense` and `banded` bound the residual of a subnormal solution by
  `c n η (1 + ‖A‖)`, `η` the least subnormal, and `cg` and `gmres` by
  `rel ‖r‖ + n η`, so tiny well-posed systems no longer end `Stalled`.
- `System.lanes` and `System.solve` with `newton` converge a lane whose line
  search finds no decrease over a step at the floats' limit when the error
  bound of that step meets `tol`. A zero with an unknown at 0 ended `Stalled`:
  at `f`'s evaluation level a step moves that unknown by more than its ulps.
- `Minimize.solve` takes a box as `?lo` and `?hi`, an absent side no bound:
  gradient methods take Bertsekas's projected steps, `levenberg_marquardt`
  solves its damped system on the free coordinates and rejects a projected
  step its model predicts no decrease for, and `nelder_mead` clips its
  vertices; a coordinate held at a bound has the bound's derivative. A side
  unlike the start in structure or a float tensor's shape raises, naming the
  path.
- Add `System.lanes`, Newton's method over the leading axes of a tensor:
  each lane is a system of the last axis's unknowns with its own status, a
  `k × k` direct solve of the caller's Jacobian per step, and its own implicit
  derivative, so many small systems solve without `Rune.vmap`.
- Add `Ode.kvaerno5 ?mass ~linear derivative`, Kværnø's L-stable ESDIRK
  5(4) for stiff fields and, with a singular mass, index-1 DAEs. Each attempt
  prepares `M − γhJ` once with `~linear`; each stage is a simplified Newton
  solve, stated as a root in the answer. Its paths use the cubic Hermite
  extension, or with a mass the polynomial through its stage values.
- Add `Minimize.levenberg_marquardt`, for a sum of squares given by its
  residual, with its damping falling on accepted steps, and
  `Minimize.nelder_mead`, for an objective with no useful gradient, which
  restarts from its best vertex before it converges (Kelley's test) and
  returns a detached answer.
- Add `Minimize.solve` and `Minimize.iterates` with the gradient methods
  `Minimize.bfgs`, `lbfgs ~memory` (both searched to the strong Wolfe
  conditions) and `newton` (steps solved by `~linear` on Hessian-vector
  products). The minimum is stated as the zero of rune's gradient, so its
  derivative is the implicit one through the Hessian.
- Add `System.solve`, a zero of a system on a structure: `System.newton`
  with a sufficient-decrease line search (Newton–Krylov with `Linear.cg` or
  `gmres`), `System.broyden` for a residual with no usable derivative, and
  `System.anderson ~memory` for fixed points. The answer is stated through
  `Rune.root`, so its derivative is the implicit one, solved by `~linear`.
- Add `Linear.banded ~width`, for systems whose matrix has entries near its
  diagonal only: `2 width + 1` products probe the band, factored by LU with
  partial pivoting in loops of fixed-size windows.
- Add `Linear.gmres`, restarted GMRES preconditioned on the right, for
  non-symmetric systems: each cycle of `restart` Arnoldi steps is a scan,
  and the solve stops between cycles on the residual.
- Add `Linear.cg`, preconditioned conjugate gradients for symmetric
  positive-definite systems, stopped at `‖a u − r‖ ≤ rel ‖r‖` or on a
  direction of non-positive curvature.
- Add `Linear.solve` and `Linear.dense`: the `u` with `a u = r` for a linear
  function `a` on a structure, materialised from its products and solved by
  `Nx.solve`, checked against the backward error of an LU factorisation, and
  differentiated through `Rune.root` with the same solver.
- ODE solves bound the step by the span of their times: after many short
  intervals the step could grow to infinity, and a rejection then never
  shrank it, so the next long interval spent the budget.
- Add `Ode.delay`, for `y' t = f t (y t) (y (t − τ))` with constant lags
  read from the accepted steps' continuous extensions and a `history`,
  stepping onto the breakpoints the lags create.
- Add `Ode.event`, a solve that ends at the first sign change of any
  component of an event tensor, returning the time, the state and the
  component's index, with the crossing time's derivative.
- Add `Ode.path`, the solution as a `Piecewise.t` of one piece per
  accepted step, each the method's continuous extension (order 4 for
  `tsit5` and `dopri5`, 3 for `bs3`).
- A failed solve's report gives its settings, the lane's inputs, the
  budget used in its own unit and what to change; `Solution.pp` prints it
  for the first failing lane. `Ode.sample`'s times out of order end their
  lane `Stalled` instead of raising, and `Ode.solve` returns its start at
  `t0 = t1`.
- Add `Ode.solve` and `Ode.sample`, adaptive solves with the embedded
  methods `bs3`, `tsit5` and `dopri5`: a proportional–integral controller
  chooses steps on detached values, and the answer takes the accepted steps
  again, so its derivative is theirs.
- Add `Piecewise.adapt`, a piecewise Chebyshev fit of a function to a
  tolerance on a partition of at most `budget` pieces, refined where the
  series' tail is largest.
- Add `Quad.qmc`, randomised quasi-Monte Carlo over boxes of up to 1111
  dimensions: a Sobol sequence under 16 random digital shifts drawn from a
  key, stopped on the standard error at powers of two.
- Add `Quad.cubature`, Genz and Malik's adaptive rule of degree 7 over boxes
  of 2 to 10 dimensions, one problem per lane of `Quad.Box.v lo hi`.
- Add `Quad.tanh_sinh`, double-exponential integration: tanh-sinh on a
  finite range, exp-sinh on `Range.from` and sinh-sinh on `Range.line`,
  for endpoint singularities and infinite ranges.
- Add `Quad.adaptive`, Gauss–Kronrod integration on a partition refined by
  bisecting the piece of largest error, elementwise, whose answer is the rule
  over the final partition.
- Add `Minimize.bracket`, Brent's method elementwise with a forced golden
  step, its minimum stated as a zero of rune's derivative of the function.
- Add solves, which return a `Solution.t` with a status per lane:
  `Solution.get` returns an answer that converged everywhere and raises
  `Failure` with the first failing lane's report, `best` and `ok` read every
  lane. Tolerances are `Tol.v`, `rel`, `abs` and `ulps`. `Root.bracket`
  (ITP with bisection, at most 2b + 2 evaluations) and `Root.newton` find
  zeros elementwise, stated through `Rune.root` so their derivative is the
  implicit one, and zero at a lane that did not converge.
- Add `Sde.march`, fixed-step marches of stochastic differential equations
  along a `Sde.Brownian` path, a virtual tree that returns increments and
  space–time Lévy areas as a pure function of a key: `euler_maruyama`,
  `milstein` and `sra1` (Itô) and `reversible_heun` (Stratonovich). A
  compiled march takes its path as an argument, of `Sde.Brownian.ptree`.
- Add `Piecewise`, piecewise Chebyshev series closed under `eval`,
  `derivative` and `integral`: interpolants `linear`, `cubic` (`Natural`,
  `Not_a_knot` and `Clamped` ends), `steffen` (monotone) and `hermite`,
  fits by `chebyshev`, `eval_at` and `extend`. `Grid` is their tensor
  product over several axes: `linear`, `cubic` and `chebyshev`, with
  partial `derivative` and `integral`.
- Add `Ode.march`, explicit Runge–Kutta marches through the times of `at` in
  equal steps: `Ode.euler`, `rk4`, `ssprk3`, `bs3`, `tsit5` and `dopri5`, and
  `Ode.tableau` for a caller's Butcher tableau. A method's tag says which
  drivers take it.
- Add `Quad.fixed` and `Quad.cumulative`, integrals of an elementwise
  integrand by a rule: `Quad.Rule.gauss n` and the Gauss–Kronrod rules
  `Quad.Rule.kronrod 7` and `10`, on finite ranges and, by a change of
  variable, on `Quad.Range.from a` and `Quad.Range.line c`.
- Add `jera`, numerical methods over nx tensors that rune differentiates,
  maps and compiles. `Split` composes exact kicks and drifts of a separable
  Hamiltonian: `leapfrog`, `mclachlan`, Yoshida's `yoshida4`, `yoshida6` and
  `yoshida8`, and `Split.v` for palindromic coefficients, with `Split.step`
  and `Split.march`.

### Ppx_ptree (new)

- An attribute inside the type arguments of a tensor type, a key, an
  `Nx.packed` or a structure, as `(('a [@ptree.walk f]), 'd) M.t`, is an error
  at the type argument; it was dropped.
- A derived `walk` has ghost locations, except in `[@ptree.walk f]`
  expressions. Merlin took the generated code for source: refactor-open
  proposed edits over the declaration (#246).
- Add the `ppx_ptree` deriver: `[@@deriving ptree]` writes the `walk` of an
  `('a, 'd) t`, `'d t` or `t` (payload, then set), one of `Nx.Ptree.S`, and no
  description: use `Nx.Ptree.instantiate (module M)` or `Nx.Ptree.v M.walk`.
- A structure nested at another's payload, `(('a, 'd) Mlp.t, 'd) M.t`, is
  walked with `Nx.Ptree.Walk.under M.walk Mlp.walk`; a tensor, key or packed
  part lies on the set parameter.
- `[@ptree.int]` marks an integer a compiled program depends on,
  `[@ptree.skip]` data no program reads, and `[@ptree.walk f]` a part walked
  with `f`, after a field or a constructor's single argument.
- Add a runnable linear-regression example that trains a derived structure
  with `Rune.grad` under `Rune.jit`.

### Munin (new)

- The monitoring guide reads a device's `memory` and `used` from
  `Rig.capacity` on every driver that reports it, and `used` is `memory`
  less the driver's free figure, which on NVIDIA's kernel driver no longer
  counts the RM's reserve.
- `History.surviving` gives a key's samples that no resume abandoned: a
  reading logged before a resume that went back below its step is left out,
  by its place in the log whatever the clocks say.
- `Metric.ordered` tells whether no step of a series is below the one before,
  kept by the reader as it reads.
- **Breaking:** `History.best` is removed: pass `History.goal` and
  `History.stats` to `Metric.best`.
- `Store.set_notes`, `Store.remove_tags`, `Store.delete_run`, `Session.resume`
  and `Session.log_artifact` no longer fail with "Permission denied" on Windows
  when another domain or program holds the file for a moment: each waits briefly
  for the handle.

Local experiment tracking for Raven: runs, their metrics, readings of the
machine and devices, files and versioned artifacts, kept as plain JSON and
text files that `Munin.Store_format` specifies, so `jq`, `tail -f` and
shell scripts read a store as the library does. No server. A float is
written in the fewest digits that read back to it, the same on every
system: `0.1`, `5e-324`.

A run is one append-only log written by its one `Session`, under a lock
the kernel releases when the writer dies, so a run reads running, crashed
or, from another machine, silent. `Session.metric` declares a metric and
`Session.log` logs it; `Session.sample` samples readings on a thread that
`Session.finish` stops; `Session.resume` names the step it restarts from,
and the samples after it become orphans that readers leave out.
`Store.runs` lists runs from their first and last records, and `History`
folds a log and follows it at the cost of its new bytes, with statistics
over finite samples, so a NaN or an infinity is counted and never chosen
as best. An ended run keeps its statistics in a checked hint, so a listing
shows best values without folding long logs. Tags and notes change during
and after a run. Artifacts are numbered versions of content-addressed
blobs with aliases, never renumbered. Provenance records the command, the
code with its uncommitted diff, the toolchain, the machine and the seeds.

`munin.sys` gives readings of the machine and of this process, and a
device-reading constructor that fixes a device's keys; munin reads no
device itself and depends on no rig. The `munin` command lists, shows,
compares, tags, annotates, deletes, collects and checks, printing
tab-separated lines.

`munin.tui` is a terminal dashboard of a store, opened by bare `munin` on a
terminal and by `munin watch [RUN]`. It is one screen: the runs under their
experiments, each with its state glyph, its key metric drawn over its steps
and its best value; the cursor's run, its key metric in large digits over its
charts; and the run's state, progress, params, machine and source. `enter`
goes from the charts to a strip of every metric, with the difference to an
overlaid run, and of its machine's readings over the same steps, then to one
metric at a step cursor. `space` overlays up to four runs, `r` draws the
experiment's other runs in grey, and `?` lists the keys. A chart draws the
mean of each braille dot column, smoothed for `train/` metrics over steps so
that runs logging at different cadences agree, with spikes the smoothing
hides as faint dots, a hatch from the run's first non-finite sample, and y
labels that give their values exactly. Without colour, or under `NO_COLOR`,
glyphs and letters say what colour says. The store is read off the loop, one
poll at a time, and an ended run is read once. A run's state word comes from
its lock and from samples the dashboard saw arrive.

### Tolk (new)

- `Ops.v` no longer hangs after exceptions such as `Sys.Break` land in the
  growth of its node table: a growth comes before the node it makes room for.
- A host sum of products converts an operand its output rows share one run of
  lanes at a time, and the hand-coded optimisations unroll such sums further:
  a step of `bfloat16` products widened to `float32` takes 0.97 M instructions
  a call where it took 2.54 M.
- Outside a loop's or a call's body, a ready kernel that makes no storage runs
  first, so an update that writes over its arguments runs once its gradient is
  made; storage is counted by the whole buffer, through its views.
  `Schedule.create_schedule` takes a `Schedule.scope` (`Own slots`,
  `Loop_body`, `Call_body`) as its first argument.
- `Schedule.create_schedule` and `create_linear_with_vars` count storage a
  schedule is given at no step of their order: its last reader ran as one that
  frees storage. A schedule is kept per body and scope.
- On Windows, `Helpers.Diskcache` keeps entries under a `Helpers.cachedb` whose
  full path has up to 158 characters, within the 259 a Windows path holds.
- A compiler from `Compiler_cpu.clang` asks the Clang it was made under whether
  it keeps AVX-512 on and converts halves: a later `CC` changed its refusals
  and the half conversions its objects define.
- A process's first compile with `Compiler_cpu.clang` and no release hinted
  runs Clang twice before compiling, where it ran it three times under LLVM 18
  to 20 and Apple's Clang 17 for x86_64, unless AVX10.1 is on.
- `Tolk_engine.compiles d` says whether the compiler of `d`'s programs
  compiles on this machine and, where it does not, why: rig links no host code,
  the compiler's library is missing, or Clang is missing or refused.
- On FreeBSD and NetBSD, `Helpers.Diskcache.get` reads an entry that is a
  symbolic link as none, where it raised `Sys_error`: they refuse to open a
  link with `EMLINK` and `EFTYPE` where POSIX says `ELOOP`.
- `Compiler_cpu.clang` raises `Renderer.Compiler.Compile_error` before it
  compiles anything under a Clang before LLVM 16, or Apple's before 15, naming
  the Clang and the oldest that compile tolk's kernels. Such a Clang compiles
  some selections between a value and a zero into the zero of the wrong sign
  (a bfloat16 `where (c < x) c x` at `c = -0.` gave `-0.` at `x = +0.`), and
  on x86_64 Clang 14 failed on the kernels' source for want of `_Float16`.
- Under LLVM 21, on a processor with AVX10.1 such as Granite Rapids,
  `Compiler_cpu.clang` compiles `native` for the processor Clang resolves it
  to, by name and without AVX-512, where every compile raised `Compile_error`.
- `Cstyle.clang` renders a vector's square root and multiply-add lane by lane
  under a Clang without `__builtin_elementwise_sqrt` (before 18) or
  `__builtin_elementwise_fma` (before 17), so Clang 16 and 17 compile them.
- On CUDA and NV, the masked upcasts, the upcast loop, the reduce unroll and
  the upcast by 4 take no lanes whose values would pass a thread's 255
  registers (`Renderer.t.thread_registers`), so large elementwise and reduce
  kernels no longer spill: `Nx.Rng.binomial` compiles in 3.7 s, not 32, and
  runs 2x faster. The contraction rule, blocked or short (counted 341 for 128
  registers allocated), staged products, tensor cores and streams keep their
  layouts.
- On Linux, NVRTC's and comgr's worker processes start from a file in the
  cache or the temporary directory where the system refuses to run them from
  memory, as Ubuntu 26.04's opam sandbox does: every compile failed with
  "worker /proc/self/fd/N: Permission denied".
- New `Tolk.Device.Uncomputable`, raised for a kernel its device cannot
  compute. `Tolk_engine.target` raises it for a host or software device where
  rig links no host code (`Rig.Image.links`), and `Tolk_engine.compile` for a
  kernel there; a device that only holds storage compiles.
- Under a Clang before LLVM 23, or one that names no release,
  `Compiler_cpu.clang` compiles x86_64 kernels without AVX-512
  (`-mno-avx512f`): these Clangs write the wrong truth table for some masked
  bitwise selections, and compiled bfloat16 `sinh`, `atan` and `erf` were
  wrong for every input but a NaN or a zero on processors with AVX-512. Where
  Clang keeps AVX-512 on all the same, as LLVM 21 does for a named AVX10.1, a
  compile raises `Compile_error`.
- On arm64, `Cstyle.clang` holds bfloat16 as its bits, an `unsigned short`,
  as on x86: Clang 18 failed to compile a bfloat16 negation, absolute value
  or bitcast of stacked lanes ("Cannot select: bf16 = fneg").
- tolk builds on musl, as on Alpine Linux, which declares the signal mask
  functions of its worker only where a C file asks for them.
- On arm64, a select of a value and any float constant by their comparison,
  as a clamp, picks the constant at a signalling NaN, as eager does, a
  vector of constants included: clang made it `fminnm` or `fmaxnm`, which
  return a quiet NaN. On arm64 `Cstyle.clang` hides from the backend every
  float constant a comparison reads, a vector's lane by lane.
- On a GPU, a value that runs a transcendental and that its readers
  broadcast is computed where it is read when each point reads it once, as
  tinygrad computes it: gpt-oss-20b's attention sinks, `sigmoid (lse − σ)` for
  each head, run in the map that weighs attention's output, where they took a
  kernel of their own, and a decode step on an RTX 5000 Ada takes 30-40 us
  less over CUDA and NV. Such a value stays stored where a thread would
  compute an element of it again (in a reduction, as a SwiGLU's sigmoid
  before a product, or where gathers read it at more positions than it
  holds), and on the host, whose loops run a kernel's points in turn.
  **Breaking:** `Heuristic.cores` is a record of a device's tensor cores and
  whether it runs a kernel's points at once (its renderer's `has_local`), and
  the schedule's `~cores` (`Schedule.create_linear_with_vars`,
  `Rangeify.get_kernel_graph`, `Indexing.run_rangeify`) take it for each
  device; the schedule's key holds both. A value a reduction reads again no
  longer spreads through a stage that every output of a reduction reads,
  which stays stored (D77, D106).

- Independent calls beside each other at the top level of a schedule run as
  one launch on a GPU: a call of many elements joins the launch of the call
  just before it where no step from that launch's start would hold more of
  the schedule's storage than its peak. gpt-oss-20b's decode block runs 22
  kernels where it ran 25, and decodes 1.6% faster on an RTX 5000 Ada over
  CUDA and NV. A loop's trip storage no longer counts at the steps of the
  level around it (D404).

- Compiled Q8_0 products of `bfloat16` rows (`Nx_quant.apply`) run faster on
  CUDA from sm_80 to sm_89: a cast of an integer within `2^24` to `bfloat16`
  converts once, through `float32`, where CUDA's took three and a select (D499).
- A beam width (`BEAM`, `JITBEAM`, `Rune.jit ~beam`) searches the members
  of a launch too (`Realize.compile_linear`). They kept the hand-coded
  optimisations, so a concatenation's pieces and a step's one-element
  kernels ran unsearched (D404).
- A bitcast of elements that lie in the outer padding of a value padded
  twice (`Shape.pad`) compiles: the padding's value lost its type once the
  inner value folded away, and compiling raised `no unsigned integer of 100
  bytes`. `Ops.graph_rewrite` keeps a where's type when a branch becomes
  invalid (D496).
- A computed value of several inputs that a reduction reads again at its
  outputs, as a product's output columns read its rows, stays stored: a
  normalised activation before a prompt's projections is computed once,
  where each output tile computed it again. So is a value such a stage reads
  at as many points as it holds, as the activation a mixture of experts
  gathers rows of, where the gathered rows were stored, four times larger
  (D106).
- A float32 contraction on a GPU plus a bias its batches or heads do not read
  is optimised as without it: attention's scores of 32 heads at 1024
  positions plus a mask take 306 us on an RTX 5000 Ada, from 535.
- GPU kernels over buffers of different sizes, whose sources differ only in
  their parameters' names (`data0_4096`), compile to one binary: the text
  compiled names each parameter after its slot (`Codegen.to_program`).
- **Breaking:** `Search.beam_search` takes `~part`, the physical part of the
  device it times on, and keeps its result under it: a search timed on one GPU
  was served to every GPU of its arch. `Tolk_engine.part` names a device's
  part by its arch, last-level cache size and an AMD GPU's compute units.
- A GPU product of 16 or fewer rows by a matrix decoded from integer codes
  (MXFP4, Q8_0) takes a tensor core where the core's tile pads the rows
  within its bound, 14-16 on CUDA, where it streamed (`Heuristic.core_fits`).
- A float32 product on a GPU plus a bias that one of its output axes does
  not read, as `empty(2,1024,16) @ empty(2,16,768) + empty(1024,768)`'s
  batches, is optimised as the product alone: the bias's loads made that
  axis look shared by the product's, which upcast it 4 by 3 outputs a
  thread, never blocked to 8 by 8.
- A computed table that gathers read at more positions than it holds is
  stored as a broadcast value is, when it runs an exponential or as much
  arithmetic, or several inputs a sum reads it through: `Nx.take` with no
  broadcast above it computed such a table again at every read.
- A compiled host cast of an `int64` or `uint64` to `float32` rounds once:
  under Apple clang 17 and LLVM 18 and 19 on arm64, `Rune.jit` rounded
  `2^53 + 2^29 + 1` twice, to `2^53`.
- A sum of matrix products of factors decoded from integer codes, as a Q8_0
  matrix's, of 17 to 32 rows that a GPU core takes runs each product in a
  kernel of its own, where they shared one and no core took them
  (`Schedule.create_linear_with_vars ~cores`).
- A GPU product of few rows streamed along its matrix's columns, as `x @ w`
  with `w` laid out `[K; N]`, splits its reduce into as many threads as the
  workgroup's shared memory holds, where it took none when the threads it
  wanted did not fit (`Heuristic.hand_coded_optimizations`): 16 rows by 64
  columns over 2880 ran on 32 threads on CUDA, 100 times its byte bound.
- `Codegen.to_programs` compiles once a text that kernels of several keys
  render, where each worker that rendered it compiled it: tessera's cold
  training step compiled 5 of its 165 sources twice at 2 workers.
- **Breaking:** `Heuristic.core_fits`, `core_fits_shape` and `core_rows`
  take `~decoded`, whether each factor is decoded in the product's order, and
  name the products the heuristic's cores take: where the factor that
  streams is decoded and a core holds its rows, ties and two decoded factors
  included.
- A loop whose bound reads memory through a bare index, as `j < x[0]`, stays a
  loop: on a GPU target `Codegen.full_rewrite_to_sink` made it a launch
  dimension and failed verification, and a beam search timed it on storage of
  other contents. `Ops.bound_loads` counts such an index, and no longer counts
  the effects a bound is ordered after.
- A product of a Q8_0 matrix that takes a tensor core takes each block's
  values in one trip, where it took two on NVIDIA's cores
  (`Heuristic.hand_coded_optimizations`); its bits are unchanged.
  gpt-oss-20b's Q8_0 prefill on an RTX 5000 Ada takes 18.5 ms a step at 64
  tokens where it took 20.3, and 46.3 at 512 where it took 49.8.
- On NVIDIA GPUs from `sm_80`, a product past 16 rows takes a staged tensor
  core of two stages first, whatever its threads: gpt-oss-20b's router at 64
  tokens runs in 7.3 µs a layer on an RTX 5000 Ada, 19.1 streamed.
- A float32 GPU contraction that holds 8 by 8 outputs a thread takes
  workgroups of 128 threads, and holds them only where its threads give each
  of the target's compute units two workgroups
  (`Heuristic.hand_coded_optimizations`). On an RTX 5000 Ada, attention's
  scores over 8 heads of 2048 by 64 take 654 us where they took 970, and a
  product of 2048 by 16 by 768 takes 8.0 us where it took 11.8.
- Two matrix products that a device's tensor core takes, by their types
  and their shape, never share a kernel (`Indexing.run_rangeify`): of a sum
  of products, as the cotangent of an input read by three projections, the
  second and later are stored, at the narrowing cast their consumer reads,
  so each takes a core where one kernel ran all of them without. On an RTX
  5000 Ada such a kernel took 596 ms of tessera's 1.55 s training step.
  Bits equal the fused kernel's at the same optimisations; against the
  previous release they move within the contraction's bound, as each
  product's core sums in its own order. Sums of 32 rows or fewer, which
  stream without a core, and a device with no core for the products'
  types, as the host, schedule as before. On an RTX 5000 Ada the three
  products of an input gradient over 68608 tokens take 1.63 ms against
  15.2 (0.11 times), the same with its LayerNorm 6.0 against 19.4, and at
  64 tokens 0.017 against 0.054; at 33 tokens and fewer, which keep one
  kernel, the time is main's. With the Stage change below, tessera's medium
  distillation step, measured at tessera 2031061dec with one clean round a
  side, went from 1.64-1.75 s to 0.98-0.99 s a step, its kernel time from
  1556 to 915 ms, against PyTorch's 891-915 ms, and its footprint from 8.83
  to 8.63 GB. **Breaking:**
  `Schedule.create_linear_with_vars`, `Rangeify.get_kernel_graph` and
  `Indexing.run_rangeify` take `~cores`, each device's tensor cores, which
  the engine passes from `Heuristic.cores`; a caller states them, `[]` for
  a schedule of no cores. `Tc.factor` and `Tc.takes` state what a core
  multiplies, `Heuristic.cores` the cores `Opt.Tc` takes, and
  `Heuristic.core_fits_shape` the shape `core_fits` asks a core to fit.
- `Renderer.takes_core` states which tensor cores a target's kernels may
  compute on, a float32 core of CUDA or NV only under `ALLOW_TF32`: the one
  rule `Opt.Tc` and the heuristic's choice of a core both read, where each
  stated it.
- A tensor core whose operand is computed from loads, as a projection reads
  a LayerNorm's `bf16(x̂·γ + β)`, is staged where a load the operand reads
  has no tile of its own but reads fewer of the threads' and lanes' elements
  than its largest copied tile: the normalised rows are copied and the scale
  and shift stay loads (`Stage.operands`, `Stage.admits`). At 440 features,
  whose sum pads to 448, the projection and its weight gradient took the
  unstaged core of one warp a workgroup. Their bits move within the
  contraction's bound, as the staged tile's splits replace the unstaged
  ones. On an RTX 5000 Ada the forward projection over 68608 tokens takes
  0.585 ms against 0.708 and its weight gradient 0.654 against 0.785
  (0.81-0.87 times main at 45056 and 68608 tokens), and a feed-forward
  layer's affine product 0.94 times. With matrix products kept apart
  (above), tessera's medium distillation step, measured at tessera
  2031061dec with one clean round a side, went from 1.64-1.75 s to
  0.98-0.99 s a step, its kernel time from 1556 to 915 ms, against
  PyTorch's 891-915 ms, and its footprint from 8.83 to 8.63 GB.
- A value read where it is broadcast stays stored when computing it takes at
  least the elementwise operations of tolk's float32 exponential, as rune's
  compiled `Nx.exp`, `Nx.sigmoid`, `Nx.sin` and `Nx.log` do, except at a
  read in a sum that selects one trip (`Rangeify.get_kernel_graph`). Since
  rune compiles them to nx's sequence, gpt-oss's decode computed its MoE
  activation again in each of the down projection's 720 workgroups.
- A GPU product whose operand is decoded from integer codes, such as MXFP4,
  takes a tensor core of its types past 16 rows, the rows padded to the
  core's tile, where it streamed the codes in a pass per 16 rows
  (`Heuristic.hand_coded_optimizations`), and on CUDA decodes each value once.
  On an RTX 5000 Ada, 17 and 32 bfloat16 rows by an MXFP4 matrix of 16384
  by 16384 take 393 and 416 us, where they took 936 us and 1.38 ms.
- A call in a loop's body that makes storage of one element joins an
  earlier launch as at the top level, where the loop rule counted it as a
  256-byte block: jera's ODE suite's loop bodies dispatch 774 launches as
  for CUDA, from 832, with no byte of any measured footprint moved.
- A CUDA or HIP kernel declares the type of every parameter it names, read
  or not. A 16-bit or 8-bit float buffer whose store no thread reaches left
  its type undeclared, and NVRTC rejected the kernel (`attribute
  "__global__" does not apply here`): on CUDA, `Rune.jit` failed to compile
  the gradient of a bfloat16 `Nx.attention` over values of no column whose
  keys it splits and combines.
- A call compiled on its own, a kernel given as code or a precompiled call,
  takes a run of storage as it is, through any movements, wherever it starts
  on its parameter's boundary, where it took a run from the first element
  and a loop's row: a call writing `a[4:8]` writes it in place where it was
  refused, and a kernel reading it reads no copy.
- A first call that compiles its kernels takes less: a kernel's devectorizing
  rewrite moves each lane's index through a movement once
  (`Codegen.full_rewrite_to_sink`, `Indexing.apply_movement_op ~memo`).
  gpt-oss-20b's kernels render with 14% fewer allocated words, and its cold
  first call takes 4-5% less on an RTX 5000 Ada.
- A GPU kernel that groups a reduce, with no output axis split across it,
  takes 32 threads along a reduce of more than 512 values, and 64 past 2048
  on a SIMD group of 64, where it took 16
  (`Heuristic.hand_coded_optimizations`): on CUDA, a top-64 of 4096 values
  and a scatter of 16384 rows take a third less time.
- **Breaking:** `Ops.call_info` gains `loop`, which `Schedule` sets on a call
  that an end over loop ranges holds, a loop of one trip included. In such a
  call's body the storage order counts no parameter as made or freed, as the
  memory plan and the loop's launch rule already did, and a body so held and
  one called once are scheduled apart.
- `Search.beam_search` times each candidate as the program its optimisations
  compile to: staged on CUDA, in blocks on all of the host's cores, where it
  timed them unstaged and on one core and then shipped another program.
  `Codegen.linearize` takes `~optimize`.
- A kernel whose sum a gate read from memory selects, as a routed expert
  product's, is not searched and takes the heuristic's optimisations: its
  loop's trips follow routing data the search does not have.
- `Postrange.Scheduler.apply_opt` refuses a local split, or a pad of a local
  axis, that makes a workgroup of more threads than the target launches
  (`Renderer.t.local_threads_max`), or a group adding more than 256 partials
  of a float sum, past `Nx_kernel`'s error bound. A hand-given opt doing
  either raises from `Postrange.apply_opts`.
- A float sum nested in blocks of 256 terms whose range no block divides,
  as a float32 contraction over 1571 terms on CUDA, no longer reads past
  its buffers in the padded trips of its last block (`Codegen`'s blocks),
  global, shared or register: a held tile of MXFP4 scales on CUDA and a
  decoded panel on the host included.
- A tensor core pads the extents its tile does not divide by default
  (`TC_OPT` defaults to 2), where the core's padding adds at most a fifth of
  the product's work, and a staged core pads N to its tile beside that
  bound: on an RTX 5000 Ada tessera's 440-wide bfloat16 products of 68608
  rows take 2.26 ms where they took 25.6 (the weight gradient) and 1.07
  where they took 3.29 (the input gradient), and gpt-oss-20b's query
  projection at 127 tokens 56 µs where it took 2070. A kernel some axis's
  core divides takes the core it took. `Heuristic.core_fits` and `core_rows`
  read the same bound in place of divisibility. A kernel that newly pads
  computes other bits, within `Nx.contract`'s bound; at `TC_OPT=0` the
  tensor cores and staged tiles are the former ones.
- A sum of products padded along its sum multiplies its factors gated to
  zero, so it keeps its multiply-adds and computes the bits of the same sum
  with zeros appended.
- On CUDA, MXFP4 tensor-core operands are staged, codes 32 bytes a row a
  trip (`Stage.steps`): on an RTX 5000 Ada `GptOss/prefill-512` takes 6%
  less, a dense `Nx_quant.apply` 16-29% less, a routed 64-token down 10% more.
- A GPU kernel outside a blocked contraction whose workgroup spans two
  output axes runs its consecutive threads along the output's unit stride
  (`Heuristic.hand_coded_optimizations`), where they stepped along the
  rows: `Nx.rms_norm` at bfloat16 [512; 2880] takes 35% less time on CUDA.
- `Tolk_engine.link` keeps the low bits of a cast to a narrower integer type
  wherever it sits in a scalar argument, a grid or a loop's trips, where it
  dropped the cast: the cast to `int32` of `0x1_0000_0004`, halved, is 2. It
  refuses such a cast of a value that moves with a loop's trips.
  `Tolk_engine.link`, for a constant, and `Tolk_engine.run` raise
  `Invalid_argument` where a cast to `uint64` of a negative value, which
  holds a value past an `int`, is read as a number: under another operation,
  such as its quotient by 2^32, or as a scalar argument of fewer than 8
  bytes, an offset, which stored before its buffer, a loop's trips, a grid
  or a split loop's count. A scalar argument whose value its bytes hold
  neither signed nor unsigned raises `Invalid_argument`, where it passed the
  low bits: from `Tolk_engine.link` where the value is constant, and from
  `Tolk_engine.run` where a value of 4 bytes changes per run.
- `Tolk_engine.run` and `Tolk_engine.time` raise `Invalid_argument` for a
  value of `vars` outside its variable's bounds. The bounds decide whether a
  cast of the variable narrows, so such a value could reach a kernel
  untruncated.
- A call's grid and a loop's trips may move with an enclosing loop's trips by
  a constant factor, which `Tolk_engine.link` refused.
- On a GPU, a float32 projection into heads whose upcast takes the heads whole
  lends their second upcast to the width also when a bias of each head follows
  the product, holding 8 by 8 outputs a thread: the bias's loads kept it at 4
  by 4. GPU time not re-measured.
- On a GPU, a float32 contraction that the masked upcasts already took, such
  as attention's scores under a materialised mask of a few heads, keeps the
  upcast loop's 4 by 4 outputs a head, or 3 by 3 with its reduce unrolled
  where 3 divides its axes, where it was blocked to 8 by 8 (a thread held 256
  accumulators) or taken by 4 for a block that never came. GPU time not
  measured.
- A renderer states the threads of its SIMD group (`Renderer.t.simd_threads`,
  64 on CDNA's gfx9, 32 on other GPUs) and the most threads a workgroup holds
  (`Renderer.t.local_threads_max`), which the heuristic's layouts and
  `Search.get_kernel_actions` read: on CDNA a streamed product's threads
  take a wave of 64, and on Apple2 and Apple3 a workgroup holds at most 512
  threads. `Postrange.Scheduler.upcast_max` and `Stage.warp_tile` are
  exported.
- A program whose output is a maximum of a broadcast reduction, such as
  `max (expand (sum x))`, writes its output: `Rangeify.get_kernel_graph`
  dropped the store into the output with the copy it spared. A value read
  through a gather and then broadcast, where the broadcast rows would
  compute more of it than it holds, stays stored where it computes a
  transcendental function or reads more than three buffers, as a value
  broadcast directly does, instead of being computed again along each row.
- On CUDA and NV, adjacent byte loads merge into loads of 2 and 4 bytes,
  each held as one integer word whose bytes are read by shifts
  (`Renderer.t.byte_words`): with rune's `bfloat16` decode, gpt-oss-20b's
  512-token prefill takes another 3.2% less on an RTX 5000 Ada, 3.9% at
  Q8_0. `Renderer.t.full_rate_subnormals` states whether a target's float
  multiplies take subnormal operands unflushed at full rate.
- A staged tensor core copies through a nest of loops in two stages, and on
  sm_89 spreads small grids and deepens trips (`Stage.tile`, `Renderer.t.units`,
  `in_flight`): a cold 64-token key projection takes 15.7 µs, not 39.7.
- On Metal, a program of a few hundred small stores into one buffer, such as
  an `Nx.set` at 878 listed positions under `Rune.jit`, no longer takes
  minutes to compile: a launch there holds at most 40 members
  (`Cstyle.metal`).
- `Helpers.Diskcache.get` reads an entry only from a file of this user's
  that no other user can write, reached through no link
  (`Helpers.open_owned`), and only as the table, version and generation it
  was written for. A `CACHEDB` that others can write no longer runs or
  reads what they planted or moved. Entries of earlier tolk versions are
  not read.
- Kernels whose sources differ only in their names and comments compile to
  one binary, in which every kernel is `Codegen.symbol`: a compiled
  function's new extent on the host compiles none of the binaries an
  earlier extent made. Programs keep the renderer's source, and profiles
  name each launch after its kernel.
- `Rangeify.get_kernel_graph` inlines a value of more than three buffers
  into readers stored as they are, where it is computed once an element
  outside reductions: gpt-oss-20b's MoE block at 512 prefill tokens drops
  a kernel, 5.4% faster on an RTX 5000 Ada.
- A tensor core's operand that the kernel computes from loads, such as an
  attention output scaled by its sink, stages those loads through shared
  memory (`Stage.operands`): on an RTX 5000 Ada gpt-oss-20b's output
  projection takes 72 µs at 64 tokens where it took 113, and 134 µs at 512
  where it took 180, whose bits change as its sum runs in one chain.
- `Tolk.Heuristic.core_rows` gives the fewest rows of a contraction that a
  target's tensor core takes, for a caller that cuts rows into blocks.
- A tensor core reading rows through a row map, as routed products do, stages
  them once a workgroup (`Stage.operands`): gpt-oss-20b's MXFP4 gate and up
  projection at 512 tokens takes 931 µs where it took 1271 on an RTX 5000 Ada.
- `Tolk_engine.time` times a schedule whose kernels run on another machine's
  device, where it raised `Invalid_argument`: that machine times the run and
  sends the times back (`Rig_program.time`).
- `Tolk_engine.time` times only its run's submits (`Rig_program.time`). It
  took a profile, which times every domain's submits while it runs, so other
  domains' work paid for a search, and a loss of their devices raised
  `Rig.Lost` in it.
- An operand counts as decoded only where it converts integers loaded from
  integer storage: ReLU of a bfloat16, a float's bits through an integer, no
  longer sends a product to the stream a decoded matrix takes on a GPU.
- On a GPU, a reduce other than a matrix product, of at least 256 values an
  output over 2049 outputs to fewer than the renderer's `stream_threads`,
  takes 16 threads an output: on an RTX 5000 Ada `Nx.logsumexp` of 4096 rows
  of 2880 runs 5.9x faster and a float32 sum of 4096 rows of 4096 6.1x. A
  float sum's bits change there.
- A float sum adds at most 256 terms into one running sum, then adds that
  sum into an outer one in order, after the kernel's optimisations: a
  64 × 64 float32 weight gradient over 16384 rows errs 5 times less
  (1.1e-6 to 2.1e-7). On a GPU, a sum whose running sums pass 320 bytes a
  thread, as a staged tensor core's tile's do, keeps one, as does a sum over
  a range whose trip count is not a constant.

- `Tolk_engine.link` launches a software device's kernels (`Rig.software`)
  on that device, where it launched them on the host, so `Tolk_engine.time`
  times them there.
- On a GPU, float32 contractions of at least 2^20 outputs whose output axes
  3 divides hold 8 by 8 outputs a thread, blocked products whose halved axis
  holds no power of two of threads are padded to them, and one whose upcast
  takes an output axis whole is blocked over the output axis the same
  operands read, as a projection into attention's heads over their width. On
  an RTX 5000 Ada fused attention projections of 262144 rows into 432 to 1920
  columns run 3.3-4.2x faster in GPU time, at 19-24 TFLOP/s, and a projection
  into 4 heads of 110 runs 2.6x faster.
- On a GPU a float32 contraction whose upcasts take one of its output axes
  whole, as attention's scores over 4 heads plus a bias of each key, compiles.
  It raised `Invalid_argument` naming an UPCAST axis, so `Rune.jit` of
  `Rune.grad` over a dense attention layer failed on CUDA.
- A loop's calls run as one launch only where the trip then holds no more
  memory at its peak, so a remat in a compiled loop's step keeps its saving;
  a NUTS transition's loops run as many launches as before.
  `Schedule.create_linear_with_vars` takes `?held`, the storage a capturer
  holds, which the launches leave out of what a trip holds.
- On x86_64 a selection against a zero, whose comparison or arm converts
  the value, gives the arm it selects, a zero's sign included. LLVM rebuilt
  it as a minimum or maximum: under `Rune.jit`, `Nx.where (Nx.less z x) z x`
  gave `0.` at a float16 `-0.`.
- Add `Tolk_engine.footprint`, the bytes a link of a compiled schedule and
  its runs make on each device, without linking.
- **Breaking:** `Schedule.create_schedule`, `create_linear_with_vars` and
  `Tolk_engine.compile` lose `~by_storage`: every schedule runs ready kernels
  by their number, one that frees storage first.
- `Memory.memory_plan_rewrite` places buffers largest first, each in the
  smallest gap that holds it, so an arena is mostly the bytes live at once;
  `Support_memory.Tlsf_allocator` is removed.
- `Memory.memory_plan_rewrite` plans the buffers that only one loop's calls
  take within a trip: such buffers share bytes where their lives in a trip
  do not overlap, where every buffer a loop took lived for the whole loop.
- A value stored for its readers and returned whole is stored once, into
  the output: `Rune.jit` of a contraction and its sum, or of logits and
  their loss, copied it into the output with a kernel of its own.
- An `Ops.end_` of an `Ops.group` of stores outside a kernel raises the
  message of a loop that runs more than one call: it was refused as two
  writes over one state, or raised "ranges leak out of the called body".
- `Tolk_engine.time` raises `Invalid_argument` for a schedule with a kernel
  on another machine's device, and `Failure` where a device recorded no work
  for a kernel's submission. It summed what it found, so `Rune.jit ~beam` on
  another machine's host searched on times of zero; that search now raises.
- `Tolk_engine.time` raises `Invalid_argument` for a schedule with a loop,
  where it returned the time of one trip.
- `Ops.key`, `Graph` and the program, search and schedule cache keys tell every
  argument and target apart (`Helpers.Target.key`): graphs differing only in a
  NaN's bits, an `Argument` stage or a target's fields could share a schedule.
- A store through a run of bytes viewed as a narrower type, from a constant
  start, writes those bytes where the run begins or ends inside an element:
  it failed verification. A store through other bytes that are no run of its
  storage, below a bitcast that resizes, raises `Invalid_argument` naming the
  mistake.
- A loop outside a kernel that runs anything but one call (an `Ops.end_` of
  an `Ops.backedge`, of a group or of an `Op.Linear`, a back edge of an end
  or a store), or a call over a range that is no `Axis_type.Loop`, raises
  `Invalid_argument` when scheduled, naming what it runs: it raised
  `Not_found` or a verification failure, or dropped the loop.
- A loop of an inlined call, an `Ops.end_` or `Ops.backedge` around it, and an
  end of an end of a call run the call once per trip: they raised a
  verification failure.
- A precompiled body that calls an inlined body writes what the inlined body
  writes: the write was dropped, or raised a verification failure.
- Two writes over one state of storage, neither of which runs after the
  other, raise `Invalid_argument` when scheduled, naming both; a store no
  `After` lists is over the state its destination names. Results no longer
  depend on a sink's order; a store listed twice lands at its first place.
- A loop in the body of a call, precompiled or inlined, reads the runs and
  values of its parameters as each trip starts: it read them once, before the
  first trip.
- A reduction of 2^21 terms or more, and of more than 32 an element, that
  another reduction reads inside the ranges it reduces is stored: inlined,
  its terms ran inside the other's loop, which no thread split, tile or
  tensor core takes. On an RTX 5000 Ada
  `Nx.sum` of a weighted 4096 x 512 x 4096 float32 contraction takes 1.0 ms
  against 46.8, the sum of the squared row sums of 4096 x 4096 0.12 against
  5.4, and `Rune.jvp` of `Nx.attention` over 8 heads of 2048 bfloat16 rows
  2.0 ms against 25. On the host a sum over 64 of many row sums runs 1.4x
  slower.
- A tensor core over a decoded 4-bit operand reads a byte's two codes in one
  trip: the activations its fragment holds are adjacent, one load where two
  trips read them apart. gpt-oss-20b's 512-token prefill on an RTX 5000 Ada
  takes 78.5 ms, from 85.0.
- On gfx12 GPUs, `Cstyle.hip` reads a gated scalar load in a loop, at an
  address a workgroup shares, ungated, and then selects the alternative: a
  trip's loads issue together, where each waited for memory in a branch of
  its own. Float32 decode attention of 8 heads over 4096 keys runs in 174 µs
  on an R9700, 468 before; bfloat16 attention, gpt-oss's decode included,
  loads keys as vectors and is unchanged.
- A kernel that reads variables of one name stating different ranges or
  types compiles on CUDA and HIP: it declared the name twice, which their
  compilers refuse. Variables of one name are one value, and now one
  parameter.

- Ordering and rendering a long chain of operations, each read once by the
  next, no longer takes time growing with the square of the chain: 25,000
  operations order in 0.04 s (6.7 s), a sum of 25,000 loads renders in 0.35 s
  (15 s). A chain of calls of code written into their readers still does. New
  `Ops.structure_ranks`.
- On a GPU, a compiled reduction to few outputs over an axis longer than 32
  that 16 does not divide is padded and shared by a workgroup's threads.
  `Nx.argmax` over gpt-oss's 201088 logits under `Rune.jit` took 272 us in one
  workgroup; it takes 30 us.
- Tensor cores are tried on a kernel of any number of reduce axes, as
  `TC_OPT=1` allowed; `TC_OPT` keeps only padding. gpt-oss's attention out
  projection now runs on them. On AMD and Metal, unmeasured.
- A float32 cast of an integer that a narrow core input holds exactly enters a
  tensor core, so an `int8` times a `bfloat16` sums on one.
- A store through movements and bitcasts of storage, or of a state of it
  (`Ops.after`), whose target is a run of whole elements writes the value's
  bits into them. Through a bitcast that changes the element size, code
  generation failed verification with "STORE ... CAST u8", as it still does
  for strided or reversed bytes.
- A tensor core staged in two stages under another serial loop, as a `Loop`
  range, a weak range whose bound is read from memory, or a range its sum
  closes outside the core's loop, now computes correct values on CUDA: its
  first tile was copied once, so later trips of that loop read a stale tile.
- A later process's first call of a compiled function reads its compiled
  schedule whole from the disk cache (`Tolk_engine.compile`): it schedules
  nothing and reads no kernel, with a third fewer allocated words on
  gpt-oss's 12-token call.
- A store through a view that a call also reads lands in the storage instead
  of a copy, and a read of an `After` over the whole of a buffer holds only its
  own stores, not those of an `After` over a view of the same state: both gave
  silent wrong values.
- An `After` of a bitcast of storage is that bitcast of a state of the storage
  (`Ops.after`): programs storing and reading through bitcast states compile and
  run instead of raising internal errors, and a loop's call reads a run of such
  a state each trip.
- A constant stored at several states no longer reaches Clang as an indexed
  constant (a `subscripted value` error on a valid graph), and one value stored
  into storages of different sizes is written whole into each.
- Metal compiles run in worker processes, several at once, where a lock ran
  them in turn; a compiler crash or an MTLCompiler that won't load raises
  `Compile_error`. Off Linux a worker may run from the temporary directory.
- Metal streams few outputs on 16384 threads (`Renderer.t.stream_threads`),
  and rune's attention decode on Metal splits differently: a vector times a
  16384 by 8192 matrix runs 1.74x faster, a decode key projection 1.38x slower.
- `Renderer.t.core_threads` (new) floors a tensor core's splits per target:
  16384, and 32768 on Metal, fitted on an M1 Max. A float32 product of 1024
  squared runs 1.18x faster there; 11 other products swept run within noise.
- A loop's call reads a flip, a strided view or a value computed from states it
  writes as each trip starts, each read taking its own state; a read of a state
  older than the loop's listing reads it as it was. These raised "reads storage
  the call writes" in `Schedule`. A run of a join over other writes of the
  storage it writes still raises, with a message naming what to read instead.
- A loop's call reads a fixed run of an `After` state it writes, or a later one,
  as each trip starts: the run raised "reads storage the call writes" in
  `Schedule`.
- A host kernel of more than 20000 operations compiles as several functions,
  so that Clang's time grows about linearly in the program: 400 steps of an
  elementwise pendulum under `Rune.jit'` compile in 14 s against 308 s, and
  run about 1% slower.
- An `arm64+fp16` host (`Rig.arch`) compiles for `arm64,generic,fp16`: half
  vectors compute in halves and a half `Op.Mulacc` is one `fmla` or `fmadd`.
  Results keep their bits, NaN payloads aside.
- `Compiler_cpu.has_feature` tells whether an arch's flags enable a feature.
- A cast of a boolean to `bfloat16` compiles on AMD GPUs, where comgr aborted
  with "Cannot select ... bf16 = uint_to_fp". `Cstyle.hip` converts to and from
  `bfloat16` on the bits.
- A loop's call reads a fixed run of storage it writes as each trip starts:
  `Schedule` made the read once, before the loop, and `end_ (call [row r; row 1])`
  read row 1 as it was. Runs off their parameter's start are copied each trip; a
  read of the loop's written storage that is no run raises at scheduling.
- `after x1 [store (x 2..4) (x1[0:2] + 1)]` stores into `x1`, where it raised
  "two writes over one state"; `after x [store y v]` is `x` as it was, read once
  the store has landed, where it failed verification.
- A cast from a double to half rounds once on the CPU: `1 + 2^-11 + 2^-40`
  is `1 + 2^-10`, and `65520 - 2^-20` is `65504`, where the cast through a
  float32 gave `1` and infinity.
- `Ops.after` lands the stores it lists in that order, each reading the states
  the graph names and older states as they were, so a later store wins where
  stores overlap: `after x [store (x 0..5) 1; store (x 3..8) 2]` holds 2 at 3.
  A store into a run of a buffer no longer lets a reader of the buffer as it
  was read the store's value (`x[1:6] = 7` beside `y[:5] = x[1:6]`).
  `Ops.after_disjoint` keeps any order, on its promise that its stores write
  disjoint elements and read none another writes. An element two `Ops.after`s
  over views of one state both write holds an unspecified value.
- CUDA kernels that copy `bfloat16` before sm_80, OCP 8-bit floats before
  sm_89, or fnuz 8-bit floats on any GPU compile: the copy moves vectors of the
  emulated float's storage, which `Cstyle.cuda` now declares.
- `Tc.transpose` gives the core of `Dᵀ = Bᵀ Aᵀ + Cᵀ`, whose accumulator
  chains as `A` where the core's chains only as `B`, as RDNA 4's and CDNA's.
- A Metal kernel whose bfloat16 tensor-core product has an operand the
  compiler knows, such as literal zeros, compiles, where Apple7's compiler
  service crashed and Metal made no pipeline: a product into float32
  multiplies float matrices of the same values, one into bfloat16 is never
  inlined.
- One pass over the finished schedule runs independent calls as launches of
  their kernels (`Schedule.create_linear_with_vars`); a launch's members keep
  their bodies, where independent calls of one domain were fused into one
  kernel, and `Ops.after_disjoint` states that a write's stores are disjoint.
  Limits a target imposes split a launch in `Realize.lower_and_compile`
  (`Renderer.t.launch_args`, `launch_locals`).
- `Ops.new_buffer ~slot`, `Shape.alloc ~slot` and `Shape.placeholder ~slot` take
  their number, so storage made later without a slot is no longer the same node
  as one given that slot.
- `Search.beam_search` decides whether to go on, and what it keeps, by timing
  the beam's first kernel and the round's fastest again, in turn, after each
  round. Comparing times taken rounds apart, a GPU whose clock fell between
  rounds stopped searches early: a 1024² float32 product on an AMD R9700 now
  keeps a kernel of 137 us per call, where it kept one of 156-172 us.
- An integer literal under an operation on a committed integer, or a cast to
  one, holds that type's value from construction (`Ops.v`): rules read the
  machine's value without knowing to wrap, and `x:i32 * 2^32` and `x & 2^32` no
  longer fail to compile. Shift counts and exponents keep their value.
- `Ops.shl`, `Ops.shr` and `O.lsl`, `O.lsr` no longer wrap a weak count
  expression at their operand's type. Compiling a shift or power of a committed
  integer by a weak expression whose known bounds no 64-bit integer type holds
  now raises `Invalid_argument`, unless every count is past the width: no kernel
  can compute it.
- AMD GPU kernels compile without LLVM's loop idiom recognition
  (`Compiler_amd.hip`), as host kernels do: a comgr built on LLVM 22 or 23
  would take seconds to forever on a chain of float maxima.
- An `Op.Mulacc` of a half, bfloat16 or 8-bit float rounds once, as its fold
  does: by the target's fused multiply-add where it rounds once
  (`Renderer.t.fma`: CUDA's `__hfma`, HIP's `__builtin_fmaf16`, Metal's half
  `fma`), and through a float32 rounded to odd elsewhere. It rounded twice,
  and a half vector's bits on the CPU depended on the host's Clang. A
  bfloat16 one compiles on Metal. On a target that flushes subnormals, such
  as Metal, a lane with a subnormal operand, product, sum or result is not
  promised one rounding.
- A kernel whose reduce and whose loads one condition gates compiles: folding
  the condition inside a selection's arms rewrote the bound of the loop it
  gates, forking a second loop of one identity, which Clang refused.
- Rune's routed rows (`Nx.matmul_segments`, `Nx_quant.apply_experts`)
  compile for an x86-64 host of AVX2 or AVX-512 under Apple's Clang 17,
  which raised `Compile_error` on invalid IR: `Compiler_cpu.clang` compiles
  x86_64 without the straight-line vectorizer under it, as under LLVM 19.
- comgr and NVRTC workers keep their temporary files in a directory of their
  own, which the worker removes when it ends and the process that started it
  removes after a crash: a HIP compile that LLVM aborts, or a program killed
  during a compile, no longer leaves a `comgr-XXXXXX` directory in `/tmp`.
- A comgr or NVRTC worker process whose compile does not return now ends
  when the process that started it ends, killed or not, also on macOS and
  while a process forked from it lives, where it lived on holding its
  memory.
- `Compiler_amd.hip`'s `Compile_error` for a source that code generation or
  linking rejects carries comgr's log, as it did for a rejected compile,
  where it said only `comgr fail 1, ERROR`.
- `Compiler_amd.hip` turns off comgr's own cache of generated code, which
  ROCm 7.0's comgr keeps by default under `~/.cache/comgr` up to 5 GB:
  tolk's cache table is the one kept, and comgr's saved no measurable time.
- `Compiler_amd.hip`'s cache table is named by the program that runs comgr
  too, as `Compiler_cuda.nvrtc`'s is: a code object compiled by an earlier
  tolk, whose program asked comgr for other steps, is compiled again.
- `Compiler_amd.hip` compiles in comgr processes that serve compiles in
  turn, as `Compiler_cuda.nvrtc`'s do, where each compile started a process
  and loaded comgr: a beam search over a float32 product on an R9700
  finishes 22% sooner, and gpt-oss-20b's first prefill and step 9% and 20%
  sooner over an empty cache. Each idle process holds about 15 MB.
- `Compiler_amd.hip` runs LLVM's IR verifier, which a release comgr turns
  off, from comgr 2.8 (ROCm 6.2): IR that an optimization makes invalid
  raises `Compile_error` instead of compiling into wrong values. Compiles
  take about 2% longer.
- A 64-bit shift on a target that emulates 64-bit integers (`EMULATED_DTYPES`)
  reads its whole count: a count of `2^32` no longer shifts by 0, and a count
  at or past 64 is past the width. A `Uint32` count compiles.
- A weak integer exponent of a `Pow` keeps its value past its base's type:
  `Symbolic.sym` folds `0 ** 65536` at `Uint16` to `0`, where it folded to `1`,
  and a compiled kernel computes it with its whole exponent.
- A shift by a weak literal or expression count at or past its operand's
  width computes the shift, where the count wrapped at the operand's type:
  `x:u8 << 256` is `0`, where it was `x`.
- `Symbolic.sym` folds a shift of constants by its count as a number, whatever
  the operand's width: `1 << 65536` at `Uint16` is `0`, where it was `1`.
- Compiling a shift by a count an `int` cannot hold, such as `2^63-1`, no longer
  raises `Bigint.Overflow`, and a huge count no longer allocates its exact
  value: `Ops.exec_alu` takes a count of any size, and a left shift at no
  width past `Ops.max_exact_shift` bits has no value.
- A compiled running sum of a widening `Nx.bitcast` of flipped bytes no longer
  reads the wrong byte on the host: a kernel's byte loads read one lane at a
  time are no longer merged into vectors, whose reversed bytes LLVM's load
  combine read from the wrong address.
- `(!x | y) & x` of booleans simplifies to `y & x` (`Shape.symbolic`).
- A value ordered after effects keeps them through folds: `x * 0` of a value
  after a store, a gate after a store, and a stack's lane read at an index
  after a store run the store (`Shape.symbolic_simple`, `Codegen`).
- A stack read at a runtime index, at two indices, or at an index then
  another compiles, and so does a bitcast of a value to a type of another
  size in a hand-written kernel (`Codegen.full_rewrite_to_sink`).
- A reader of a state ordered after a kernel the state under it already
  follows reads after every write under it (`Schedule.create_schedule`).
- `Indexing.run_rangeify` takes no `~debug`, and `Setting.debug_rangeify`
  (`DEBUG_RANGEIFY`) is gone.
- Lowering a kernel allocates 1.5-17% fewer words and runs 1.6-6% fewer
  instructions: the decomposition patterns are made once per target, and
  `Ops.Pattern_matcher.with_ctx` shares its matcher's rules.
- Another machine's x86-64 host compiles for its psABI level (`Rig.arch`)
  where it compiled for the baseline: 1.3x to 5x fewer instructions, 13.6x
  on a half convolution. This machine's compiles at its level, on arm64
  `generic`, with `tune=native` (a new `Compiler_cpu.clang` field) instead
  of `native`.
- Code in the target's language is a call of a custom function
  (`Ops.custom_function ~fmt:true`, `Ops.call ~inline`), an effect like any
  call: `Op.Custom` and `Op.Customi` are gone.
- A custom function returning a value states its shape
  (`Ops.custom_function ~shape`).
- A sum of leading axes keeps its own ranges, and a stage stores each slice at
  its ranges' coordinates.
- A shrink whose start waits on effects keeps them (`Shape.shrink`).
- A value ordered after a store with no storage to hold it is refused
  (`Rangeify.get_kernel_graph`).
- Compiled kernels no longer fold a float comparison to `true` from its
  operands' bounds (`Ops.vmin`): a NaN compares false.
- A padded range (`Opt.Padto`) stores nothing on its padding, its loops' back
  edges included; a pad of a range an unguarded effect runs along is refused.
- A loop ordered after a load stores after it, and a sum read as an index
  compiles.
- Compiling runs about 8% fewer instructions and allocates about 4% fewer
  words: `Pattern_matcher` compiles a rule's pattern on its first try into
  closures that test only the fields the pattern has.
- Compiling promotes about 8% fewer words: a node keeps each property it has
  computed without an option box.
- A kernel that shifts vectors of integers left, or unsigned ones right, by
  a constant count at or past their width compiles, storing 0: the guard of
  `Cstyle.pm_defined_div_shift` selected a scalar 0 that a vector store
  cannot take.
- `Linearizer.linearize` allocates half as much as it did, keeping the nodes
  ready to place in a heap of ints and their counts in arrays: compiling
  float64 `Nx.betaincinv`'s gradient allocates 199 M words against 210 M and
  runs 2% fewer instructions. Outputs are unchanged.
- A host program with a half cast links on an x86_64 processor without F16C,
  as another machine's host compiles for: the object defines the conversions
  Clang calls there (`Compiler_cpu.clang`), which no library of the process
  defined.
- A compiled program runs on another machine's host (`Rig.open_host`), where
  Clang rejected an x86_64 host's processor (`Tolk_engine.target`). It
  compiles for its instruction set's baseline, `x86-64` or arm64's
  `generic`.
- `Nx.attention` with an ALiBi score under `Rune.jit` gives float32 rows'
  values on an AVX2 host with a Clang of LLVM 20, where `lse` was off by
  about 2^32 slopes: `Compiler_cpu.clang` compiles without the straight-line
  vectorizer under LLVM 20 as under 18 and 19, since it narrowed unsigned
  lanes converted to float.
- Host kernels compile without LLVM's loop idiom recognition
  (`Compiler_cpu.clang`): under Clang 22 and 23 its CRC recogniser took
  seconds to forever on a chain of float maxima, so `Rune.jit` of `Nx.eigh`
  on a float64 matrix of 24 or 32 rows took 8.5 s or never finished.
- A GPU kernel whose few outputs each sum by a workgroup's threads reads
  consecutive addresses across them (`Heuristic.hand_coded_optimizations`):
  a compiled row sum of 2048 rows of 8192 float32 runs 3.0x faster on an RTX
  5000 Ada, a column sum of 16384 rows of 2048 2.9x.
- `Ops.vmin` and `Ops.vmax` of a gated load of a constant table hold its
  alternative, which it reads where its gate fails; they held the table's
  values alone.
- A kernel that reads a constant table (`Op.Binary`) compiles, where it
  raised `Failure "tl"`, or failed verification when it read the table in
  vectors.
- A custom kernel (`Shape.custom_kernel`) in a precompiled call's body whose
  code closes over a bound variable reads that variable's value, where it
  could read another scalar the call passes.
- `Tolk_engine.run ~vars` binds a custom kernel's variable
  (`Shape.custom_kernel`) to the run's value, where the kernel read the value
  its call bound.
- Custom kernels (`Shape.custom_kernel`) that pass one variable two values
  and run as one merged kernel read each its own value, where both read one.
- Compiling float64 `Nx.betaincinv`'s gradient allocates 207 M words
  against 228 M and runs 12% fewer instructions, with unchanged output;
  rune's other compiles allocate 4-22% fewer words.
- `Bigint.of_string` refuses a decimal of more than 4300 digits with
  `Invalid_argument`, as `Bigint.to_string` does: reading one takes time
  quadratic in its length.
- An integer division by 0 gives 0 and its remainder the dividend, as
  `Ops.exec_alu` computes them (`Cstyle.clang`, `Cstyle.cuda`, `Cstyle.hip`,
  `Cstyle.metal`): C leaves it undefined, a host kernel died with SIGFPE, and
  CUDA's `uint8` quotient of 0 by 0 was 255.
- On the host, consecutive `int8` and `uint8` loads and stores merge into
  vectors of up to one register (`Coalesce.memory_coalescing`): a 1-token MXFP4
  product, which read its codes a byte at a time, runs 1.5 times as fast.
- A kernel given as code or a precompiled call reads a view at any offset,
  such as `a[1:5]`, or storage off its parameter's 16-byte boundary,
  through a copy, where scheduling failed a specification check. An
  argument it cannot take, a write off that boundary, a loop's column or
  rows off it, raises `Invalid_argument` naming the argument and why; with
  checks off, a precompiled call took such rows.
- `Schedule.create_linear_with_vars` passes the variables a call's body
  binds from the call, as it passes its own: stores and calls of a loop's
  body that bind one name to several values run as one kernel, bodies that
  differ in their bound values alone are one program, and a name of one value
  read only in a loop no longer raises that the variable is unbound.
- `Tolk_engine.run` allocates nothing for the variables a call binds: it
  allocated two words for each, as `Rune.jit`'s calls of programs whose
  stores bind a region's start did.
- A kernel given as code (`Shape.custom_kernel`) or a precompiled call
  (`Ops.call ~precompile:true`) that writes an argument other than storage,
  a run of it from the first element or a row a loop moves along raises
  `Invalid_argument` when scheduled: the write landed in a copy. So does one
  whose body hides its writes and takes such an argument, one that reads a
  constant, which reached a kernel as no storage, and one in a loop that
  reads another value the loop moves along. A precompiled call reads a view
  at its elements: one at an offset read the storage's first elements.
- On the host, a product with a decoded operand, such as an MXFP4 or Q8_0
  matrix, decodes each value once for all its row tiles (`Stage.decodes`):
  64 float32 rows by an MXFP4 matrix of 1024 by 1024 took 13.2 ms and take
  9.8-10.4 ms on one core, as fast as storing the decoded matrix first.
- A store through a broadcast, an expand that stretches an axis or a view of
  one, raises `Invalid_argument` when its graph is prepared
  (`Prepare.prepare_rangeify`), through an inline call's argument too: its
  elements share cells, so the store wrote each cell once per element, in no
  order.
- A signed division of the least value by -1, and a shift by a count at or
  past the width, compute what `Ops.exec_alu` gives (`Cstyle.clang`,
  `Cstyle.cuda`, `Cstyle.hip`, `Cstyle.metal`): C leaves both undefined,
  and such a division killed a host kernel with SIGFPE.
- A host launch of a kernel that does more operations than it moves bytes
  splits its loop into a block for each 2^16 operations, where it took 2^18
  (`Tolk_engine.link`): such a kernel of a million operations ran on 3
  cores, and rune's `Jit/matmul-64` runs in 8.7 us where it took 24.
- `Setting.parallel` defaults to the cores the process may occupy as rig's
  host pool counts them: a CPU quota on the process's own cgroup or an
  ancestor, such as a systemd slice, now bounds it, a quota of 1.5 CPUs
  counts 2, and on macOS it counts physical cores.
- Stores of one state into many regions of its storage write the storage
  (`Rangeify.get_kernel_graph`): past some dozens of regions, a view of the
  storage that the stores share was kept as a copy, which the stores wrote
  instead, leaving the storage as it was.
- A host program splits a loop into blocks only when every store to memory,
  call and piece of custom code depends on it (`Postrange.misses`): code
  beside the loop ran once per block, an atomic counter counting 8 for 1.
- `Ops.range` requires `~axis_type`: a range left untyped was `Weak`, which
  promises independent trips the builder never stated. A loop whose trips
  read each other's writes is a `Loop`.
- A sum, difference, product, negation or left shift of a signed integer
  that may overflow computes in the unsigned integer of `int`'s width, or of
  `long long`'s for a 64-bit one (`Cstyle.clang`, `Cstyle.cuda`,
  `Cstyle.hip`, `Cstyle.metal`): C leaves signed overflow undefined, and
  NVRTC compiled `x + y < x` of int32 as `y < 0`. Such values now wrap as
  `Ops.exec_alu` computes them.
- `Bigint.to_string` refuses an integer of more than 4300 digits with
  `Invalid_argument`, and so do `Dtype.pp_const` and `Render.render`, which
  hung for minutes on an expression that folds to millions of bits.
- The stores of one state, as an assembly's pieces into the regions of one
  buffer, run as one launch whose members are their kernels
  (`Shape.launch`), each lowered and optimised as its own; alike pieces share
  one body, called out of line. A member that reduces or fixes its
  threads joins only members of its kernel. 16 products of a matrix and a
  vector run in one launch where they took 16.
- Clang computes a vector operation of more than 64 lanes as vectors of 64
  (`Cstyle.clang`), and `Renderer.t`'s `vector_alu` becomes `vector_lanes`,
  the most lanes an operation computes at once: Clang's time grew far faster
  than the lanes, and rune's contraction of 8 groups now compiles in 0.11 s
  instead of 1.06 s, its run time the same.
- `Postrange.Scheduler.shift_to` refuses lanes a register store depends on
  (upcast scratch stored `[4; 4; 4; 4; 8; …]` for `[1; …; 8]`); `threadless`
  keeps off GPU threads a weak range sharing storage with code outside it.
- A weak range promises its trips never meet in memory: `Postrange.apply_opts`
  refuses a store that visibly breaks it (`C[r // 8] += 1` counted 2 for 8 on
  lanes). Carried values need a `Loop`; pads guard every access along them.
- `Shape.arange` is exact in integer types at any length up to `max_int - 2^30`:
  past 1518500249 elements it raised, so rune's `Unique` did, and bounds near an
  int's range or a last element past `stop - step` gave wrong elements.
- A host launch splits its loop into blocks by the bytes it moves as well as
  its operations, up to 8 blocks (`Tolk_engine.link`): a copy or a cheap
  elementwise kernel of a few MiB, such as an embedding's gradient or a
  running sum's chunks, ran on one core.

- A kernel indexed in a typed integer, such as `Int32`, shrinks a range to
  its guard and merges loads and stores at constant offsets into vectors, as
  one indexed in the weak integer does.
- Kernels built by hand whose reduce runs one trip, or whose rows, columns
  or reduce are empty, compile and run: a sum over one trip raised "some
  reduce srcs aren't ranges", a product of no row did not terminate, and
  `Heuristic.hand_coded_optimizations` upcast an empty kernel into vectors
  past its storage. A kernel holding a range of no trip takes no hand-coded
  optimisation.
- A store that reads its destination at another index, beside a call whose
  argument another kernel reads, schedules: `Rangeify.get_kernel_graph`
  indexed its stage by that kernel's ranges and failed its kernel-graph
  check, so `Rune.jit` evaluated such a program, as a vmap of SMC,
  uncompiled.
- Clang selects a half by its bits, in a selection and in a gated load
  (`Cstyle.clang`): C computed `c ? a : b` of two `__fp16`s in float, which
  could quiet a signalling NaN. A `__bf16` takes the same form.
- Kernels that each store into regions of the same two buffers, as the
  stores of crossed assemblies `[a; b]` and `[b; a]` over several devices
  do, schedule: `Schedule.create_schedule` ordered each before the other and
  raised "cycle detected in assign graph", so `Rune.jit` evaluated such a
  program uncompiled, and over a set of GPUs raised.
- `Renderer.t` gains `stream_threads` and `local_workgroups`, the threads
  that keep a part's memory busy and the fewest workgroups a split leaves,
  which `Heuristic` read as constants and rune's attention lowering reads too.
- On the host, `Heuristic.hand_coded_optimizations` keeps an iteration within
  512 lanes, its unroll's among them: rune's contraction of 8 groups of
  data-chosen rows compiled in 5.3 s at 1024 lanes, and now in 1.1 s.
- A kernel whose index computes in a typed integer, such as `Int32`, takes
  the optimisations of the same kernel in the weak integer: `Heuristic` read
  a stride, tile or divisor of a typed constant as unknown, so 119 of its
  431 recorded kernels chose otherwise, a matmul's upcasts among them.
- A store to global memory whose index uses no workgroup index runs in one
  workgroup (`Gpudims.group_gpudims`). `n[0] = n[0] + 1` beside a store
  over 2^20 elements on CUDA ran in each of 8192 workgroups and counted
  10. `Ops.Axis_type.Weak` states that a range's trips may run at once.
- An axis that an expression in the target's language (`Op.Customi`) reads
  takes no lanes or padding, as one a call reads: an upcast rendered the
  expression with a vector, which `__builtin_popcount({0})` cannot take
  (`Postrange.Scheduler.read_by_opaque`).
- A reduce whose result a gate the same for a whole workgroup selects or
  stores runs its loop only where the gate holds (`Codegen`, through
  `Uniform.varying`): a routed product's blocks of padding skip their
  products, and a 2048-cubed bfloat16 product with 5 of its 16 blocks off
  runs in 83 µs against 120 on an RTX 5000 Ada.
- A stage read through a sum that selects one trip counts its copies at the
  ranges of the selected index: a factor over another range inside the sum
  no longer stores a value each row reads once (`Rangeify.get_kernel_graph`).

- A product streams its matrix where an argmax in the same kernel finds
  each row's expert (`Heuristic.hand_coded_optimizations`); the general
  rules took it before: 16 bfloat16 rows over gpt-oss-20b's experts run 2.5
  times faster on CUDA.

- The CUDA device's kernels compile to cubins (`Cstyle.cuda`), which the disk
  cache keeps and the driver loads as they are: a later process no longer
  waits for the driver to translate PTX where its own cache misses (a
  two-layer gpt-oss-20b prefill's first call, 713 ms to 94 ms on an RTX 5000
  Ada).
- On arm64, `Compiler_cpu.clang` compiles without LLVM's interleaved load
  combine, whose time grows much faster than the lanes a kernel gathers
  from loads: rune's contraction of 8 groups of data-chosen rows took Clang
  minutes on a Mac and timed out, and now compiles in seconds.

- A process runs Clang once to learn its command (`Compiler_cpu.clang`),
  where it ran it three times: the options for its LLVM release come from
  the release the last process found (the disk cache's table `clang_llvm`),
  and a long source's command is the short one without `-vectorize-loops`.
  A later process's first call on the CPU takes about 30 ms less.

- An entry of the disk cache that the process may not read, as in a cache
  another user shares, is a miss for programs, schedules, binaries and
  searches (`Graph.cached`, `Renderer.Compiler.kept`, `Search.beam_search`),
  where it raised `Sys_error`.

- An entry of the disk cache damaged on disk, cut short or with a byte
  changed, reads as a miss (`Helpers.Diskcache` keeps a digest of each
  entry, and `Search.beam_search` searches again), where a changed byte could
  serve another program, binary or search; a
  graph holding a huge slot reads at once (`Graph.of_string`, which hung
  counting up to it), and one of `max_int` fails (`Ops.take_unique`).

- On a GPU, a streamed product of a packed weight with float32 activations
  loads each byte's pair of activations at once (`Heuristic`): gpt-oss-20b's
  routed MXFP4 gate and up projection at 512 float32 tokens takes 12.6-12.9
  ms against 24.4-25.9 on an RTX 5000 Ada, 64 rows of a 16384-square MXFP4
  matrix 2.7 against 4.8-5.0 ms.
- A store, a call or code in the target's language runs once per step of the
  loops its index or value reads even where these fold to a constant:
  `C[r / 8] += 1` over 8 steps counts 8 where it counted 1, and such a store in
  a loop of no step writes nothing (`Simplify.pin_effects`).
- A device's copies and kernels share one arena in every schedule, where
  copies had one of their own in a schedule linked `Linked`: on one device
  a copy lane ordered nothing more and held its own peak. Where a memory
  device's work reuses bytes a GPU copy touched, the run waits for the
  GPU's earlier work.
  `Memory.memory_plan_rewrite` loses `per_run`, `Jit.jit_lower` loses
  `storage`, and `Tolk_engine.storage` is a type of its own.
- A kernel's parameters name no device: the device is its call's
  arguments', so one expression on several devices of a target is one
  kernel, one program and one beam search, in memory and on disk
  (`Codegen.program_key`, `Search.beam_search`). `Spec.program` refuses a
  parameter that names a device.
- A tensor core's operands are staged through shared memory
  (`Stage.operands`): the workgroup copies each tile 16 bytes a thread into a
  swizzled layout, in two stages with `cp.async` on CUDA from sm_80, and a
  staged core takes 2 by 2 warps of 64 by 64 with K unrolled to 32. bfloat16
  products on an RTX 5000 Ada run 1.35 to 3 times faster (2048 cubed 188 to
  137 us). `STAGE=0` (`Setting.stage`) keeps the unstaged kernels.

- On CUDA and HIP, adjacent `float16` and `bfloat16` elements copied from
  global into shared memory merge into 16-byte vectors (`Renderer.t.half8`),
  other accesses of them into 8-byte ones; the `ALLOW_HALF8` setting
  (`Setting.allow_half8`) is removed.

- A tensor core accumulates a contraction's running sum whatever its lanes'
  arrangement, and the cores of a K axis unrolled past the core chain in K
  order (`Codegen.full_rewrite_to_sink`): a contraction's bits no longer
  change with its unroll. On Ada, whose cores truncate, the error stays
  within `Nx.contract`'s bound, at half of it on adversarial rows.
- A later process's first call of a compiled function that tolk's disk cache
  holds allocates 41-49% fewer words and takes about half the time
  (`Graph.of_string`, `Shape.kernel_params`, `Tolk_engine.link`).
- Lowering a kernel raises `Invalid_argument`, naming it, where a barrier or
  a tensor core runs in a loop whose trips may differ between a workgroup's
  threads (`Uniform.check`), which hung the GPU or read unwritten memory.
- `Postrange.apply_opts` no longer applies the heuristic or BEAM to a kernel
  that holds workgroup or register storage, a barrier, a tensor core or
  custom code, which it split into threads its buffers were not sized for,
  giving wrong values; the optimisations such a kernel lists still apply.
- On the host, a product with a decoded matrix (MXFP4, Q8_0) shares each
  decode over as many rows as the registers hold, up to 16, where 4 rows
  each decoded it again: 10 and 64 rows by an MXFP4 matrix of 1024 by 1024
  run 1.5x and 1.2-1.35x faster on one core of AVX2, a prompt's routed
  experts 1.3x (`Heuristic.hand_coded_optimizations`).
- Compiling float64 `Nx.betaincinv`'s gradient allocates 221 M words
  against 234 M and runs 10% fewer instructions, with unchanged output.
- On a GPU, a call or custom code runs once for each point of the axes its
  sources read: an axis it does not read takes no threads, which ran it once
  in each (`Postrange.Scheduler.unread_by_opaque`). `n[0] += 1` beside a
  store over 64 elements counted 16.
- Code in the target's language (`Op.Custom`) is kept scalar and unpadded as
  a call is: an upcast of an axis it reads rendered it with a vector Clang
  rejects, and a pad ran it on the padded point, once more on the first
  element (`Postrange.Scheduler.read_by_opaque`).
- A range of a typed integer, such as `Int32`, is split, padded and given
  threads as one of the weak integer: the heuristic raised ("16 does not
  divide 16") where a split read the range's bound, a cast constant, as no
  constant (`Ops.is_literal`, `Shape.divides`).
- A host compile abandoned by an exception, as a test's time limit or
  Ctrl-C raises, ends its Clang and removes its files before the exception
  goes on, where Clang ran on and the cleanup raised `Fun.Finally_raised`
  ("Directory not empty") in its place (`Helpers.run_program`).
- A kernel that calls a function on an element of each point compiles when
  optimised: no axis a call's argument reads is upcast or padded, which made
  a vector pointer Clang rejects, or ran the call on a padded point
  (`Postrange.Scheduler.read_by_opaque`).
- `Compiler_cpu.clang` runs LLVM's IR verifier, which a release Clang turns
  off: a host kernel that an optimization makes invalid raises
  `Compile_error` naming the kernel instead of compiling into wrong values.
  Compiles take about 1-2% more instructions.
- Compiling float64 `Nx.betaincinv`'s gradient allocates 238 M words
  against 365 M and runs 17% fewer instructions, with unchanged output.
- On the host, `Heuristic` upcasts a reduce kernel's outputs however few
  remain, where 1024 elements gated every upcast, and keeps each conversion
  within 64 lanes: gpt-oss's bfloat16 key and value projection runs 17x
  faster on a core, lorenz's step kernel 1.9x, and `conv_half` compiles in
  0.06 s where Clang took 6.5 s.
- `Nx.matmul_segments` and `Nx_quant.apply_experts` under `vmap` and `jit`
  give every row on an AVX2 host with a Clang of LLVM 19, where some rows were
  `0`: `Compiler_cpu.clang` compiles without the straight-line vectorizer under
  LLVM 19 as under 18, since it wrote invalid code for a search of the rows.
- A host operation that reads a broadcast or a permutation of a computed
  vector's lanes stays a vector, its operand put together by a shuffle
  (`Codegen.do_devectorize`): it and every operation after it went lane by
  lane. A float8 loop of 36 lanes that stop apart compiled to 0.8 MB of C,
  which Clang took 2.4-4.5 s on; it is now 38 KB and 0.2-0.3 s.
- On a GPU without a tensor core for it, a contraction whose two upcast
  output axes are each reused holds 8 by 8 outputs a thread in a workgroup
  of 128 threads (`Heuristic.hand_coded_optimizations`): float32 products on
  an RTX 5000 Ada run 2.4 to 3.3 times faster.
- After a tensor core, N's local split takes the largest of 4 and 2 that
  leaves 256 workgroups, where it took the first that divides and kept 512:
  a prompt's projections on an RTX 5000 Ada run up to 1.2 times faster.
- On GPUs, adjacent `bfloat16` loads and stores merge into vectors of 2 and 4
  as `float16`'s do (`Coalesce.memory_coalescing`): bfloat16 products on an
  RTX 5000 Ada's tensor cores run about 1.5 times faster.
- Two stores of one value into one storage are two states, each a kernel: a
  loop given both, writing the later, reads the earlier as it was, where it
  read what each trip left (`Schedule.create_linear_with_vars`).
- A store reading its destination is staged only where its kernel reads other
  elements than it writes, or writes one element twice: `p := p - lr * g` is
  one kernel beside other readers of `p` (`Rangeify.get_kernel_graph`).
- `Schedule.create_schedule` copies a state only where its kernels form a
  cycle: swaps, rotations and crossed updates in one realize compute, and two
  writes over one state raise. `Shape.custom_kernel` orders only what it writes.
- A call given one state at an argument it writes and at another reads it as
  it was, as `memmove` does (`Shape.written_params`); a call whose body hides
  its writes, given one state twice, raises.
- A copy or a stage of a run of a buffer the same realize overwrites reads the
  run as it was (`Schedule.create_linear_with_vars`).
- A read through a join (`Ops.is_join`) reads the state under it and waits for
  that state's writers (`Schedule.create_linear_with_vars`).
- `Renderer.t.per_byte_first` holds a target's bound of multiply-adds per
  byte up to which a contraction streams before a tensor core is tried, where
  `Heuristic` held one constant: 64 on every target, sm_89's measured
  crossover, until another target's is placed.
- On a GPU, `Heuristic` streams a decoded operand past 32 rows where no
  tensor core applies, where the other rules decoded each value once every
  4 rows: an MXFP4 product of 64 float32 rows runs 3 times faster on an RTX
  5000 Ada, faster than storing the decoded matrix.
- On a GPU, `Heuristic` decodes a value that `R` rows read at one index at
  most `ceil(R / 16)` times where it streams, padding the rows where 16
  divides them unevenly: an MXFP4 product of 17 bfloat16 rows runs 3 to 4
  times faster on an RTX 5000 Ada.
- `Tc.chain` says whether a product's accumulator is the next product's
  operand without leaving its lanes, the permutation of `K` that takes, and
  whether both accumulators hold the same lines in each lane, as a fused
  attention kernel needs.
- A kernel with two copies ended over the same loops, or over upcast loops,
  one reading what the other stored, lowers with each copy in a loop of its
  own, where `Codegen.to_program` raised "a node's rewrite depends on
  itself".
- A tensor core takes an operand bitcast from words of another width, such as
  four `Uint32` read as eight `Bfloat16`, where lowering never ended; CUDA
  renders a bitcast of a vector with vector types, where the source did not
  compile.
- A kernel holding a tensor core raises `Invalid_argument` in
  `Gpudims.group_gpudims`, and so in `Codegen.to_program`, unless its first
  thread loop is a warp of the core's threads. A kernel that numbered its
  lanes with a local loop computed a product from other lanes' elements.
- A loop bounded by a loaded value, as `j < x[i]`, compiles and runs, where
  it failed at `Spec`, the C compiler or launch: no axis its bound reads is
  upcast (`Postrange.Scheduler.read_by_bounds`, `Ops.known_at_launch`). Its
  kernel takes the heuristic's optimisations under a beam search, whose
  samples cannot know its trips (`Postrange.apply_opts`, `Ops.bound_loads`).
- A beam search times each sample from a clean, cold cache:
  `Tolk_engine.scrub` makes a buffer of twice each timed device's last-level
  cache (`Rig.cache_bytes`), which `Tolk_engine.time ~scrub` reads before each
  run, outside the time. Searched programs are chosen for operands that other
  kernels evicted, as in a model's step; a Metal device is still timed warm.
- After a tensor core, `Heuristic` upcasts and splits only while 16384 threads'
  workgroups remain, where it kept 100 workgroups: a decode step's keys and a
  prefill's key projection on an RTX 5000 Ada run 1.15-2.2x faster. The floor
  and the columns layout's 32768 threads are fixed per target, never read
  from a device, so every device of a target runs one program.
- `Schedule.create_linear_with_vars` works in time linear in a program's
  outputs where each reads an earlier one: a store's check for a read of its
  own buffer stops at other storage. 4,000 one-element outputs allocate a
  quarter of the words they did; each doubling cost about three times as much.
- `Schedule.create_linear_with_vars` runs kernel calls that can run in
  either order as one call: in a loop's body when their domains match, at the
  top level when each computes one element. NUTS on eight schools on CUDA
  launches 498 kernels a transition where it launched 1,305, its step 1.4 ms
  from 2.4.
- `Rangeify.get_kernel_graph` stores once a value of no range that several
  kernels compute past 360 nodes of work done again, and computes it in each
  under that: ymir's aperture gradient compiles cold in 23-26 CPU-s from
  32-37, and a chain of scalars, each read by its own kernel, schedules in
  time linear in its length where it was quadratic.
- A store whose value reads its destination only at the element it writes,
  as a loop's carry `c := c * 2 + exp2 c` does, runs as one kernel where a
  sum or more than three buffers in the value made it a kernel and a copy:
  NUTS on eight schools runs 10 kernels a doubling where it ran 17.
- On a tensor core, `Heuristic.hand_coded_optimizations` keeps a warp's rows
  within a run of rows that read one value of an operand, as blocks of rows
  read their expert's matrix, where an upcast of the core's rows does: at
  blocks of 64 rows it upcasts them by 4 where it took 5, whose warps crossed
  two blocks.
- `Rangeify.get_kernel_graph` inlines the positions a one-hot gather compares
  with, read in a product's sum past 181 values: they were stored, so that
  each row multiplied every expert's matrix. `Nx_quant.apply_experts`,
  compiled, of gpt-oss-20b's gate and up projection at 512 tokens takes 27 ms
  on fudge's RTX 5000 Ada, where it took 1.49 s.
- `Prepare.contiguous_view` gives its offset as an `Ops.sint`, of bound
  variables where a run starts at them, and a store into such a run stores
  into a view of it (`Schedule.contiguous_mops_to_view`). Kernels that differ
  only in the order the schedule met their bound variables, or in the order of
  a commutative index operation's operands, are one program
  (`Codegen.program_key`).
- A schedule linked `Per_run` runs as one rig program, its storage made before
  the run's first call: each image loads once per device, and a GPU no longer
  holds every buffer of a run while its work is pending. `Jit.jit_lower
  ~arenas` is gone.
- `Realize.lower_and_compile` compiles a schedule's host kernels in one Clang
  run per domain (`Codegen.to_programs`, `Renderer.Compiler.compile_all`),
  not one process per kernel, whose start cost what a small kernel's compile does.
- `Cstyle.clang` writes a bitcast between vectors as a vector cast, one
  instruction to Clang: rune's float64 `betaincinv` gradient takes 2.7-4.8 s
  of Clang from 6.8-11.9 s, to the same object.
- `Shape.cumalu` scans chunks of 16 from the axis's first element, and their
  last elements the same way, so a running operation's work is linear in its
  axis and a prefix's result is the result's prefix: compiled float64
  `Nx.cumsum` over 100 × 50500 takes 8-36 ms against 45-65, over 100 × 400 50
  times less.
- Kernel code generation runs about 2-3% faster: tolk tests membership in a
  list of data types with the new `Dtype.mem`, which compares them as
  integers, where `List.mem` called the runtime's generic comparison.
- A later process's first call of a compiled function reads the programs
  tolk's disk cache keeps on the calling domain, and spawns domains only for
  the programs it must compile. `Codegen.read`, which replaces `Codegen.made`,
  reads one back without compiling; `Renderer.Compiler.kept` is the binary a
  compiler's table holds; `Helpers.Memo.try_get` replaces `Memo.find`. On
  fudge under load, gpt-oss-20b's 12-token prefill's first call on CUDA took
  0.37-0.39 s against 0.79-0.88 s, and rune's eight-schools sampler's 0.09-0.12
  s of CPU against 0.20-0.23 s.
- `Heuristic.hand_coded_optimizations` tries the tensor cores first for a
  contraction past 64 multiply-adds per byte of its streamed operand, as routed
  blocks sharing experts are: gpt-oss-20b's 512-token prefill 0.19 s from 0.45.
- Outside Windows, a signal during a compile, such as Ctrl-C under
  `Sys.catch_break`, no longer crashes the process or fails a compile on
  another domain: `Worker.map` and `Worker.iter` spawn their domains with every
  signal but a fault's blocked, and `Helpers.run_program` starts its program
  with none blocked.
- `Worker.map` and `Worker.iter` raise a handler's exception that comes while
  they wait for their domains, or a domain's own, once every domain has ended.
  They raised `Fun.Finally_raised` and kept the domains from later calls.

- `Ops.exec_alu` folds `Log2`, `Exp2` and a float `Pow` correctly rounded on
  every host, where it took the C library's value, which glibc rounds one unit
  off for about one operand in 320 to 1,250; `c ** x` rewrites with `log2 c`
  correctly rounded.
- `Codegen.to_program` and `Codegen.linearize` order a call's accesses to
  LOCAL memory with workgroup barriers, as a kernel's own: a kernel read what a
  call wrote, and a call read what the loop around it wrote, before other warps
  had written it.
- A kernel whose estimated operations fit no `int`, as over a loop bounded by
  an int64 value loaded from memory, compiles, runs split on the host, is
  searched and is reported at DEBUG=2: each raised `Invalid_argument`.
  `Shape.sym_compile_z` evaluates a symbolic integer of any size.
- `Renderer.Estimates.of_uops` counts a loop bounded by a value loaded outside
  any range at its type's greatest trips, as one bounded by a value loaded in
  a range: its count read the load, which no search or host launch could
  evaluate.
- `Compiler_cpu.clang` compiles for x86_64 without AVX10.1 and AVX-512's half
  arithmetic under a Clang of LLVM 18, which crashed on float16 casts for such
  processors, as Ubuntu 24.04's did with `native`. `Compiler_cpu.flags` states
  the arguments.
- `Rangeify.get_kernel_graph` counts no copy for outputs that read a value at
  one index through a quotient or remainder of their range, as rows in blocks
  or merged with a product's columns do: a decoded weight stays in its product.
  On an RTX 5000 Ada, gpt-oss-20b's 512-token prefill takes 0.45 s from 1.19,
  an MXFP4 product of 64 bfloat16 rows past L2 1.5 ms from 6.0; of float32
  rows 1.3 times slower, and on the host 2 to 5 times slower.
- Compiling allocates 7 to 27% less on rune's compile bench, float64
  `Nx.betaincinv`'s gradient 382 M words against 524 M: `Op.Set` holds its
  operations in two words, and `Ops.graph_rewrite`, `Ops.toposort` and
  `Ops.Nodes` key their nodes by id in int arrays. Outputs are unchanged.
- A kernel's stores, calls and code in the target's language
  (`Op.Set.effectful`) run as often, and in the order, they are written: two
  loops merge (`Simplify.pm_simplify_ranges`) only where each runs as often
  as before, a loop shrinks to its guards only where every effect is guarded
  and never past its own end, a sum holding one is not collapsed, and
  `Coalesce.memory_coalescing` no longer merges stores whose values wait on
  each other.
- An int64 shift right by 32 or more, and an int64 remainder of the least
  int32 by -1, are no longer computed at int32, where C gives them no value.
- A store whose value reads another buffer after that buffer's own store no
  longer stores its value in a kernel of its own; a kernel of a buffer and a
  variable is no copy between devices.
- A gather of a comparison of two elements, `b[i] + 1 = a[i]`, compiles:
  `Simplify.load_collapse` no longer rewrites it without end.
- On the host, `Heuristic.hand_coded_optimizations` counts a kernel's lanes in
  the target's vector registers (`Renderer.registers`): a reduce kernel's
  stored axis takes a 64-byte vector first, and its accumulators then take up
  to half the registers;
  `Coalesce.memory_coalescing` merges accesses up to one register, doubles
  included. A float32 matmul on fudge runs 2.3 times as fast, a conv 1.7.
  `Heuristic.held_registers` states the count.
- A sum gated on an index read at its own range, as `b.(r) = r`, compiles and
  adds each trip it selects; `Simplify.load_collapse` raised
  `Invalid_argument`, failing rune's blocked contractions.
- On a GPU, `Heuristic.hand_coded_optimizations` streams a contraction's
  operand of least reuse: lanes along its unit-stride range, its reuse held in
  registers, before the tensor cores up to a reuse of 32. A Q8_0 token's
  product on an RTX 5000 Ada takes 27 us from 408, Q6_K 0.57 ms from 3.4.
- Making a compiler finds its library: `Compiler_cuda.nvrtc`,
  `Compiler_amd.hip` and `Compiler_metal.compiler`, and so `Cstyle.cuda`,
  `Cstyle.hip`, `Cstyle.metal` and `Device.renderer`, raise `Failure` naming
  `NVRTC_PATH`, `COMGR_PATH` or `MTLCOMPILER_PATH` on a machine without
  NVRTC, comgr or MTLCompiler.
- `Search.beam_search` times each candidate as its compilation ends, on every
  device, while other domains compile the rest (`Worker.iter`, which hands
  each result to its consumer in the order the applications end). A
  candidate's program is kept nowhere (`Codegen.linearize`, then
  `Codegen.compile`), and its binary is kept in its compiler's disk cache,
  which `CACHESIZE` bounds.
- An operation on an emulated narrow float rounds its result only at the
  store.
- Compiling a long program allocates about 30% less: float64
  `Nx.betainccinv`'s gradient, one kernel of 42k instructions, 424 M words
  against 608 M. `Renderer.Estimates.of_uops`, `Linearizer.linearize`,
  `Codegen.split_blocks`, `Ops.key` and `Graph.to_string` did more work per
  node than their outputs need; the outputs are unchanged.
- `Rangeify.get_kernel_graph` stores a value whose copies past the first, one
  per index it is read at and one per reduction trip that computes an element
  again, would compute more than 360 nodes, and counts once the trips of
  a sum that selects one, as a routed product's rows select their expert. A
  compiled `Nx.cumsum` of `Nx.log` of uniform draws computes each once, not up
  to 256 times; an `Nx.associative_scan` solve compiled in 62 s, now 2.4 s; a
  compiled `Nx.sin` read by two kernels is computed once; rows of few per
  expert decode their expert's weights in place.
- `Memory.memory_plan_rewrite` plans a buffer that a call reaches through a
  view, that call one of its uses, where it left the buffer memory of its own
  for the whole schedule: a store into a run of a buffer stores through a view
  of it. `Schedule.create_linear_with_vars` holds the buffers its call views.
- A store into a contiguous run of a buffer stores into a view of the run:
  stores of one shape at other offsets of one buffer are one program.
- `Schedule.create_schedule ~by_storage` and
  `Schedule.create_linear_with_vars ~by_storage` run ready kernels in the
  order the program reaches them, and first one that frees storage without
  making any, then one that frees what it makes, for a schedule whose storage
  is made at each run: a value is read soon after it is made, so a run holds
  less at once. Other schedules keep their order.
- A copy stored into a run of consecutive elements of storage on its device
  copies into the run, where it copied into storage of its own and a kernel
  stored that: the two are no longer live at once.
- `Memory.memory_plan_rewrite` frees a copy's buffer from the call after its
  last, as a kernel's: rig runs a later write of its bytes after the copy, so
  a schedule of copies needs less memory.
- `Codegen.to_program` compiles a tensor-core product that one step of the
  core sums plus a scalar, such as a 16 by 16 float16 matmul plus its initial
  value on CUDA, where it raised `Invalid_argument` in lowering.
- A value of no device that a schedule stores, such as an arange, lives on the
  device of each kernel that reads it, stored once per device; it lived on the
  sink's first device, and kernels on the others refused to read it.
- `Compiler_cpu.clang` compiles a source of more than 400 000 bytes without
  Clang's loop vectorizer: float64 `Nx.betainccinv`'s gradient takes Clang
  5.7 s, from 19.7 s, its loop unpacked. Cached objects compile again once.
- A CPU or Metal kernel loads its arguments from one byte parameter, eight
  bytes each, a buffer's address read as an `Op.Refparam`
  (`Renderer.t.packed_args`, `Codegen.pack_args`).
- **Breaking:** `Ops.param_arg` and `Ops.variable` take no `~multiple_of`,
  and the `param_arg` record has no such field; a value known to be a multiple
  of `k` is written `v * k`.
- A float constant cast to an integer type is 0 for NaN and the type's least
  or greatest value for an infinity, where `Dtype.const` raised.
- `1 ** x` folds to 1 of the power's type, where it took the base's.
- A kernel whose loop is bounded by a value read from memory is ordered as
  one bounded by its type: run counts are exact, where their product
  overflowed and placed loads inside the loops that use them.
- An index of a computed value by scalars compiles, where rangeify raised.
- Estimates count a range whose end reads another range at its greatest
  trips, and every count exactly, where one past an `int` raised.
- `-(x + y)` and `(x & m) // c` are no longer rewritten, `x // d < c` folds
  for positive `d` only, and like terms regroup integers, not booleans.
- `(x * -1) * y` regroups floats, and `where (a < b) c (a + (c - b))` of a
  signed `a` is a maximum where `a + (c - b)` does not wrap.
- A CPU kernel on x86_64 Windows calls the process's functions, those it
  names and those Clang calls itself, by Windows' convention, where `frexp`
  crashed, and rig calls the kernel by System V's: `Tolk_engine.target` names
  Windows (`x86_64-windows,native`).
- `Schedule.create_linear_with_vars` takes variables of one name bound to
  several values: each kernel that reads one takes it from its own call, so
  kernels that differ in that value alone are one program. It raised "bind
  mismatch".
- A folded `Op.Where` or `Op.Neg` keeps a NaN's payload, a signalling NaN's
  included, where it quieted one: a selection and a negation convert nothing.
- A conversion to `Fp8e4m3` or `Fp8e5m2`, folded (`Dtype.truncate`), emulated
  (`Decomp_dtype.f2f`) or on CUDA and HIP, stores as nx does: past the
  greatest finite value e4m3 saturates to ±448, an infinity included, and
  e5m2 gives an infinity from 61440.
- An 8-bit float's NaN folds as its format's NaN of its sign, the positive one
  in e4m3 and the fnuz formats, and an emulated cast to a narrow float gives
  its quiet NaN: a NaN result's sign and payload are unspecified.
- `Heuristic.hand_coded_optimizations` upcasts a tensor-core kernel only
  while it keeps 100 workgroups: a product of a few hundred rows, such as a
  128 by 128 half-precision matmul, ran in a few workgroups and left most of
  a GPU's compute units idle.
- A Metal or CUDA kernel that calls a body compiles: it defines the body's
  function, where it dropped it. A call of a compiled program inside a kernel
  raises `Invalid_argument`.
- A fold that would make a signed constant its type does not hold, of two
  constants, like terms or `(x + y) * c`, is no longer made.
- A call body inside a kernel is named in its lowering, numbered apart from
  other bodies of its name, and a call of a program not yet compiled is
  inlined too.
- A reduction of a gated value selects its identity in symbolic, and storing
  `where g (load index) alt` stores `alt` where `g` does not hold.
- `(x ^ y) ^ y` folds to `x` only for a weak `y`, where a typed `y` committed
  a weak `x` to its type.
- **Breaking:** `Ops.eq` builds `Op.Cmpeq`, and `Ops.ne` and `Ops.logical_not`
  are equalities to false; a negated equality renders as `!=` where the
  renderer has `Op.Cmpne`.
- **Breaking:** `Op.Floordiv`, `Op.Floormod`, `Op.Cdiv`, `Op.Cmod` and
  `Op.Reciprocal` are `Op.Div`, `Op.Mod`, `Op.Truncdiv`, `Op.Truncmod` and
  `Op.Recip`, and printed graphs name them so.
- A CPU program split into blocks over many buffers gives its values on
  x86_64 Windows, where they were garbage: its entry copies its parameters
  inline, where Clang called the process's `memcpy`, of another convention.
- `Tolk_engine.link ~storage:Per_run` makes a schedule's storage at each run
  and returns it after, so the schedule holds none between runs. A run keeps
  none of the buffers it was given once it returns.
- `Dtype.const` wraps an integer to a signed type too: 300 as an `Int8` is
  44, as it was through `Ops`' reads at the width.
- A HIP kernel that calls a body compiles: its program defines the body's
  function, as a device function, where it dropped it.
- A store whose value reads its destination elsewhere, as a flip, a roll
  or a row of it, stores the value staged in `Rangeify`, by indices, where
  `Prepare` staged it by movements.
- **Breaking:** `Decomp_dtype.f2f_clamp` is gone: `Decomp_dtype.f2f`
  narrows with its overflow and saturation itself. Without saturation,
  e4m3's greatest value plus half an ulp now rounds to the greatest value.
- `Gater` no longer moves a selection into a converted gated load, and no
  longer has rules for two-index image accesses.
- A reduction over ranges its value ignores folds once over the product of
  their sizes, selecting its identity where the product is not positive.
- A stack of `Invalid` lanes folds to an `Invalid` expanded to its width.
- The high half of `(x << 32) | y` folds to `x`'s low half for any `uint64`
  `x`.
- `Codegen.program_key` gives the key a program is kept under, and
  `Codegen.programs` counts the programs made. `Realize.lower_and_compile`
  compiles one kernel of each key, so kernels that differ in their
  parameters' devices alone no longer wait for one another's compilation.
- Scheduling a graph of many copies between devices walks less of it: a
  store's check for reading its destination enters only the nodes after the
  destination.
- `Codegen.to_program` gives a kernel the program made for another device of
  its target, in memory and on disk: a program's key no longer holds its
  parameters' devices, so the devices of a set compile each kernel once.
- `Ops.vmin` and `Ops.vmax` of a cast into a weak float round to doubles, as
  the value does: a `uint64` cast held `2^64 - 1` where its value is `2^64`.
- **Breaking:** nodes have no tag: `Ops.Tag`, `Ops.tag`, `Ops.rtag`,
  `Ops.remove_all_tags` and the `?tag` of `Ops.v`, `replace`, `sink`, `index`,
  `load`, `store`, `after`, `ins`, `Ops.Upat.v` and `Ops.Upat.op` are gone, and
  the graph format has no `tag=`.
- **Breaking:** a permute holds its order in its second source, a stack of
  weak integer constants; the `Axes` argument is gone.
- **Breaking:** `Shape.placeholder` takes no `?device`, `Shape.placeholder_like`
  no `?addrspace` and `Shape.param` no `?multiple_of`.
- `x // -1` stays a division when `x` is unsigned, where a weak `-1` is the
  type's greatest value; it was `-x`, wrong for every `x` but `0` and the
  greatest.
- `-x < -y` and `-x < c` become `y < x` and `-c < x` for signed integers only
  where no negation wraps at the comparison's width, and the late rules that
  did so without asking go.
  `not (x < c)` becomes `c - 1 < x` for unsigned integers too, unless `c` is
  the type's least value.
- Two stage constant folding, `(x + 1) + 2` to `x + 3`, runs in
  `Shape.symbolic_simple`, so the late decompositions fold too.
- A kernel lowers the body of a call once per renderer and settings.
- `Dtype.const` wraps an integer to an unsigned type: -1 as a `Uint8` is
  255. The negation and masked-shift rules read -1 at their operand's type,
  so they apply to unsigned constants.
- `c0 + x < c1` (`Shape.symbolic`) and the comparisons `pm_reduce_collapse`
  solves (`x + y < c`, `x * y < c`) apply to signed and index integers only,
  `(x // c + a) // d` to index integers only, and `Symbolic.reduce_mul_chain`
  moves no factor out of an unsigned maximum: unsigned arithmetic wraps.
- C-style sources compute an addition, subtraction, product, negation, left
  shift or multiply-add on an unsigned char or short in an unsigned int and
  narrow after: C computes them in `int`, where `65535 * 65535` overflows,
  which is undefined.
- HIP writes bfloat16 as `__bf16` on every AMD target.
- `Coalesce.memory_coalescing` merges the CPU device's loads and stores as if
  every buffer started on a 16-byte boundary, since its vector types are
  aligned to their element; the start a buffer is known at decides the merges
  of the GPU targets only.
- Repeated stores into a shrink of their own destination, such as
  `x[0] += 1`, each store in place, without a copy.
- `Ops.storage_base` remembers what it finds: the storage of n stores into one
  buffer takes n steps in all, where it took n²/2.
- `Jit.jit_lower` makes each buffer it does not hold storage of the program
  (`Shape.alloc`), which `Tolk_engine.link` allocates.
- **Breaking:** the `ALIGNED` setting (`Setting.aligned`) is gone: Clang's
  vector types are aligned to their size, a bool vector's to one byte, and on
  the CPU device to their element, so that they load from any element.
- **Breaking:** `Ops.kernel_info` has `optimized`, which
  `Postrange.Scheduler.get_optimized_ast` sets and `Postrange.apply_opts` and
  `Codegen.linearize` read, where the optimiser tagged the kernel's sink `1`.
- **Breaking:** a call ends none of its arguments' ranges (`Ops.range_start`):
  it runs inside them.
- A store that folds away, of a load of its own element or through an invalid
  index or value, keeps its sources as dependencies (`Shape.symbolic_simple`,
  `Symbolic.sym`), and a constant ordered after a store no longer folds to a
  bare constant (`Shape.symbolic`). A kernel dropped the stores either waited
  on.
- `C.findlib` no longer looks for `p.dll` on Windows.
- **Breaking:** a program takes its parameters in slot order, buffers and
  scalars interleaved. `Ops.program_info.vars` is `params`, every parameter by
  slot; `Shape.kernel_params` is the order a kernel takes them;
  `Device.Tiny_elf.param` carries its `addrspace` in place of a compact slot;
  `Realize.get_call_var_uops` is `get_call_kernel_args`, one value per
  parameter; `Ops.vals` is gone. A custom kernel's variable argument stays a
  variable in its own slot (`Shape.custom_kernel`), and the engine lays out a
  launch's parameters in that order.
- **Breaking:** `Jit.jit_lower` takes `~input_vars`, the capture's variables:
  it unbinds them, so each run reads the value it binds, and keeps any other
  binding.
- **Breaking:** `Ops.param_arg.addrspace` is a `Dtype.addr_space`, no option.
- `Dtype.can_lossless_cast` decides by the types' bounds and widths: `Int8`,
  `Uint8` and the 8-bit floats now cast to `Bfloat16` without loss.
- A bool sum or product over a range its value ignores is the value, where it
  multiplied the value by the range's size (`Simplify.pm_reduce_unparented`).
- `Spec.shared` refuses a store whose value is not of its target's type, and a
  weak operand of another kind than its result's.
- A comparison of a sum of multiples with a constant folds for any constant
  and any common factor (`Shape.symbolic`); an exclusive or of non-negative
  integers is bounded by the wider operand's next power of two.

- **Breaking:** `Op.Flip`, the argument `Ops.Flips` and the movement `Flip`
  are gone. `Shape.flip` reverses an axis with pads, reshapes, shrinks and
  permutes, whose index folds to `n - 1 - i` on an axis of known size; a store
  through a padded view gates its destination index (`Prepare.pm_mops`).
- HIP on RDNA 4 multiplies int8 matrices into int32 on its tensor cores
  (`Tc.amd_rdna4`).
- `Codegen.full_rewrite_to_sink` decomposes the types a target lacks after the
  transcendental functions, so those they make, such as Payne-Hanek's
  `uint64`, are decomposed too.
- `Linearizer.linearize` places a node in more loops after one in fewer that
  runs as often.
- `Shape.alloc` takes `?vmin_vmax`, the bounds of the values it holds.
  `Shape.view_as` reshapes a flat node to a 1-d shape too, and refuses a size
  other than the shape's greatest.
- `Shape.repeat` refuses a negative repeat, and `Shape.flip` an axis of a
  scalar, with `Invalid_argument`.
- A kernel that calls a sink no longer runs its loops nested wrongly where the
  body has a loop of the size and identity of one of its own
  (`Codegen.to_program`).
- A value staged into local memory under a thread index gets a row of the
  buffer per thread, where the threads of a group shared one and overwrote each
  other's elements (`Codegen.full_rewrite_to_sink`).
- `Render.render_uir` writes a range's identity as words, `LOOP 1 2`, where it
  wrote `LOOP r1_2`.
- An integer `Op.Pow` computes by wrapping products (`Transcendental.xpow_int`,
  `Ops.exec_alu`), not float logarithms; a negative exponent gives 0, but `±1`
  for a base of 1 or -1, and is the one `Ops.pow` refuses for an integer base.
- **Breaking:** tolk compiles for one device. The multi-device rewrite is
  gone: `Multi`, `Allreduce`, their operations and settings, `Axis_type.Device`
  and the sharding functions of `Ops` and `Shape`; the type `Ops.device` is a
  device's name. nx partitions a value placed over several devices.
- **Breaking:** `Tolk_engine.link ~bound` binds one buffer per storage node, and
  `Tolk_engine.run`, `time` and `slots` take one buffer per slot, `None` where
  no parameter takes it (`Rig.Buffer.t option array`).
- Two variables of one name, such as one read under two bounds, take one
  parameter slot.
- **Breaking:** `Ops.Axis_type` loses `Reduce` and `Unroll` and orders `Global`,
  `Local`, `Warp`, `Weak`, `Loop`, `Upcast`, `Placeholder`: a range is a reduce
  axis when a reduction closes it. Its argument prints the type first.
- **Breaking:** `Opt.target` loses `Unroll`: an `Upcast` of a reduce axis
  unrolls it. `Axis_type.position`, `Scheduler.ranges_of`, `reduce_axes`,
  `unrollable_dims` and `upcasted` give way to `Scheduler.reduce_ranges`,
  `axes_of ~reduce` and `upcastable_dims ~reduce`.
- **Breaking:** a tensor core's `upcast_axes` (`Ops.wmma`) are `Ops.wmma_axis`
  values, which name each axis's type; `Ops.compare_range_arg` orders ranges.
- **Breaking:** `Gpudims.add_gpudims` and `pm_add_gpudims` become
  `group_gpudims` and `pm_group_gpudims`, whose hardware indices are global and
  local ranges lowered as other indices are; `Gpudims.pm_range_to_special`
  makes them `Special` nodes once barriers are placed.
- **Breaking:** `Op.Group` is gone: `Ops.group` is the empty stack ordered after
  its effects (`Ops.after`), and only a sink splices the effects of its sources
  (`Symbolic.pm_clean_up_group_sink`).
- **Breaking:** `Dtype.name` is a data type's short name (`i8`, `u32`, `f16`,
  `bf16`, `f32`, `fp8e4m3`) and `Dtype.pp` prints `dtypes.<name>`, where both
  used C names (`signed char`, `half`). `Dtype.of_string` reads the short names
  and the older ones. WMMA functions are named by them (`WMMA_8_8_8_f16_f32`).
- **Breaking:** a parameter, buffer or allocation holds its number of elements
  as its first source (`Ops.size_src`), a weak integer constant or the empty
  stack of a scalar; `Ops.param_arg` has no `size` field or `?size`.
- **Breaking:** `Ops.range` takes no `?src`: a range has one source, its bound,
  and a loop ordered after effects has its bound ordered after them
  (`Ops.after`).
- **Breaking:** `Shape.placeholder` takes no `?tag` or `?volatile`: a named or
  volatile parameter is made with `Shape.param`.
- `Shape.param_like` takes an optional `~name` for the parameter it makes.
- `Prepare.contiguous_view` finds a view of a constant or a computed value:
  the value itself, at offset 0. It found none before.
- `Cstyle.hip` for RDNA 4 (`gfx1200`, `gfx1201`) has native 8-bit floats and
  their tensor cores (`Tc.amd_rdna4`), whose operands it passes as 32-bit
  words (`Tc.pm_wmma_fp8`).
- **Breaking:** `Render.render_uir` replaces `Render.pp_uops`: it writes a
  graph one node a line, `%i = op srcs : arg`, constants inline, as the
  `DEBUG` and `BEAM_DEBUG` prints now do.
- **Breaking:** `Helpers.colored` takes 24-bit colours (`Helpers.Rgb`).
- **Breaking:** `Realize.get_call_written_bufs` is removed: nothing read it
  but its tests.
- A kernel can call a sink: `Codegen.to_program` lowers its body alone,
  unoptimised, and `Cstyle.clang` writes it as a function of the program, each
  body once, before the kernel.
- A call of an external function calls its symbol, which `Cstyle.clang`
  declares and the host links against, where it called a pointer the
  function's body held: a kernel can call `sqrt` or `frexp` of the C library.
- **Breaking:** A call has the type and shape of its body: `Ops.call` loses
  `?ret_dtype`, and an external function states the type it returns
  (`Ops.custom_function ~dtype`, the `Custom_function` argument).
- `Shape.program_info_of_sink` reads no parameter of a call's body.
- A jitted chain of 4 float32 `Nx.betainc` over 4 values compiles in 2.9 s
  instead of 172 s: `Shape.symbolic` leaves a selection whose condition or
  branch reads a load as it leaves one that reads an index, so kernels that
  load their inputs as vectors no longer copy a chain's earlier links into
  each later one.
- An exception raised inside `Ops.v`, as a test runner's timeout or Ctrl-C's
  `Sys.Break` is at an allocation, no longer leaves a lock of its node table
  held, after which every later node failed with "Resource deadlock avoided".
- `Schedule.create_linear_with_vars` called from several domains at once
  schedules each body once, the others waiting for it, as `Codegen.to_program`
  compiles each program once.
- `Device.renderer` gives each device's one renderer, and a target naming another
  fails with `D has no renderer 'R'`, no longer followed by a suggested spelling.
  `Helpers.select_by_name` and `Helpers.select_first_inited` are removed.
- `Ops.pp_arg` prints the record arguments that `Ops.pp_param_arg`,
  `pp_kernel_info`, `pp_program_info`, `pp_bufferize_opts` and `pp_call_info`
  printed. `Dtype.sum_acc` and eight test-only `Bigint` functions are removed.
- **Breaking:** `Ops.hcq_info`, `Ops.hcq_kernel`, `Ops.pp_hcq_info`,
  `Ops.getaddr`, `Spec.hcq`, `call_info.aux` with the `?aux` of `Ops.call` and
  `Shape.call_with_outputs`, and the `Queue` and `Region` arguments are gone:
  rig encodes the queues they described. `Spec.full` no longer accepts a
  program over a buffer. A `Linear`'s name is a `String` argument.
- `Rangeify.get_kernel_graph` schedules two pairs of outputs that each share a
  computation and each read an output of the other pair, where it raised
  "graph_rewrite does not terminate" and rune evaluated the program uncompiled.
- A host sum of an unrolled product multiplies no vector for its first term
  alone (`Codegen.to_program`): rune's compiled 64 by 64 matmul replays in
  8.9 us where it took 12.4 us, and tolk lowers a matmul kernel 25% faster.
- `Compiler_cpu.clang` compiles without the straight-line vectorizer under a
  Clang of LLVM 18, which wrote invalid code for clamped gathers on AVX-512
  processors and crashed ("SmallVector unable to grow"), as Ubuntu 24.04's did.
- A compiled minimum of a minimum against one value, or maximum of a maximum,
  picks what eager evaluation picks at a tie or a NaN, where LLVM folded it to
  the inner one: `Nx.where (Nx.less m c) m c`, `m = Nx.minimum c x`, gave `-0.`
- On riscv64 a selection against a float zero keeps the zero's sign, as
  `Cstyle.clang` already did on arm64, and on x86_64 at float16 with any C
  library.
- `Helpers.Diskcache.clear` empties every table at one step: a `put` or `get`
  meanwhile comes wholly before or after it, where a put could outlive it. An
  older tolk sharing the cache reads later entries as writes in progress.
- On Windows, `Helpers.Diskcache.put` replaces an entry that a `get` holds
  open, where it kept the old value. It renames its entry into place with
  POSIX semantics, which replace a file open shared for deletion.
- A maximum over a weak integer compiles. rune's Fold of a padded float window
  takes one where no term reaches an element. Its identity was a value no
  integer holds, and is the least value of its accumulator's width
  (`Ops.identity_element`).
- A reduction to which no lane adds, as an int16 fold that sums no term into
  some elements, gives its identity. Its program read the accumulator's
  registers without storing the identity there (`Codegen.to_program`).
- `Rangeify.get_kernel_graph` no longer runs two outputs as one kernel where
  one reads a storage before a write over it and the other after. The kernel
  read one state for both, a wrong value with no error, as for `v + a` and
  `v * v + a'`, where `a'` is `a` once assigned.
- `Decomp_op`'s division rules read a weak divisor in the dividend's type: on
  int8, `x // 128` skipped the sign correction for -128, and `1 // 128` gave 0
  for -1.
- A kernel that reads a buffer state and depends on a kernel that overwrites
  it reads a copy of the state made before the overwrite
  (`Schedule.create_schedule`). It ran after the overwrite and read the new
  values, as `b + (a * 3)` did where `b` read `a` before `a` was assigned.
- A compiled integer product or quotient by a power of two shifts only by less
  than its type's width, and folded constants wrap to it. On int32,
  `(y * 65536) * (y * 65536)` was a shift by 32, which C leaves undefined: its
  values varied by run where they are 0.
- A compiled integer maximum of products moves a factor out of the maximum only
  where no product wraps: the uint32 maximum of a running sum over the greatest
  value twice was one less than that value.
- A compiled sum over a selection with a conjunct free of its range, as rune's
  `Fold` of a padded float builds, is `+0` where that conjunct is false. The sum
  times the conjunct's cast gave `-0` at a negative sum and NaN at an infinity.
- The C-style renderers (`Cstyle`) declare a value read once when its
  expression would nest past 64 brackets, so a long chain of operations, such
  as rune's float64 `fmod`, compiles where Clang and Metal rejected it.
- `Compiler_cuda.nvrtc` compiles in processes of its own, which serve compiles
  in turn, so a source that crashes NVRTC 13.3 or 13.4's assembler raises
  `Compile_error` naming the signal, which a search skips, where it ended the
  program. NVRTC's own cache of binaries is disabled there: its key ignores
  `--use_fast_math`, `-I` and other options, so it could serve a binary built
  under others.
- `Tolk_engine.link` links a copy between a GPU and the host whose offset
  into storage made at link depends on the run's values, or whose offset into
  an input moves with a range's trips, which raised. Such a copy is a move of
  the program (`Rig_program.Move`), which takes offsets each step computes.
- A kernel reducing over a variable size computes the reduction's identity
  where the size is 0. A sum read its accumulator unwritten; over a value the
  range does not change, a sum of an infinity was NaN and a maximum the value.
- `Codegen.made` is the program `to_program` has made of a kernel in this
  process, if any, without waiting; `Realize.lower_and_compile` compiles only
  the kernels without one.
- The disk cache keeps a `Codegen.to_program` program up to its source and
  takes its binary from the compiler's table, so each binary is stored once.
- A `Tolk_engine.link` that raises ends the keeps it took on bound buffers
  (`Rig.Buffer.release`), so a donation right after it reuses their memory.
- `Tolk_engine.link` keeps the memory of every bound buffer a kernel or
  copy accesses (`Rig.Buffer.keep`) while the schedule is reachable, so no
  call takes it between runs. A bound buffer that died between two runs
  made the next one raise.
- `Tolk_engine.run`, `time` and `link` raise `Invalid_argument` for a buffer
  a kernel accesses that does not start at its parameter's phase, such as
  `Rig.Buffer.view b ~first:4` for a phase-0 parameter, whose vector accesses
  faulted on x86. `Tolk_engine.slots`, storage made at link and
  `Memory.memory_plan_rewrite` start buffers at their phase.
- `Tolk_engine.time` sums only the work of the run it times, which it finds
  by the points the run's steps report, so neither a kernel that another
  domain runs meanwhile nor a profile taken around a search changes what it
  measures or the kernels a search picks. A submission of several kernels
  counts once, and one of copies alone counts nothing.
- `Transcendental.payne_hanek_reduction` takes the words of `1/(2pi)` by the
  bits of their index, in 111 selections from 345 in float64: a scalar float64
  sine or cosine compiles in 0.05 s, from 0.08 s. A host kernel of float64
  sines over an array now takes 8 lanes: it runs 4.5 times as fast and
  compiles longer, 2.2 s from 1.4 s for 8 nested sines over 1024 values.
- `Helpers.Diskcache` holds at most `Setting.cachesize` bytes (`CACHESIZE`,
  5 GiB by default, `0` for no bound), removing the entries used least
  recently. It grew without end: each change of tolk's sources leaves its
  programs and schedules unread.
- On x86, kernels with a float16 negation, absolute value or copysign of
  more than 16 lanes (`Nx.neg`, `Nx.abs`, a minimum) compile with Clang 18 for
  processors with AVX-512, where Clang crashed. The Clang renderer marks x86
  kernels `__attribute__((min_vector_width(512)))`.
- `Simplify.pm_simplify_ranges` merges two ranges in every reduction that
  closes them or in none, at the kernel's sink. It merged them in one of the
  reductions that share their loops, which the linearizer then refused.
- On Windows, a CUDA or AMD compile whose library does not load names the
  library's file and Windows' reason, as elsewhere. It said only
  `LoadLibrary failed`.
- `Helpers.system` runs its program directly, without a shell. On Windows
  cmd.exe ran its built-in `echo` in place of the program and printed the
  quotes around each argument.
- On Windows, tolk reads an empty environment variable as empty, where it
  read it as unset: an empty `DEBUG` was refused elsewhere and took the
  default there.
- `Ops.exec_alu` computes `Op.Sin` correctly rounded on every system, by its
  own exact argument reduction. It called the C library's sine, whose
  mingw-w64 version folded `sin 1e300` to a value of the wrong sign.
- `Dtype.pp_const` prints a float's shortest round-tripping digits on every
  system. It used the C library's conversions, which printed
  `-9.564275832644383e-25` for `-0x1.28p-80` on Windows.
- On Windows, `Helpers.Diskcache.get` reads an entry while another domain or
  process renames one into place, where it raised `Sys_error "...: Permission
  denied"`. The cache's entries and comgr's worker program are read shared for
  deletion.
- On Windows, compiles on several domains at once no longer raise
  `Sys_error "...: Permission denied"` removing Clang's or comgr's temporary
  files. A process another domain started meanwhile inherits them, so they are
  opened shared for deletion.
- `Shape.symbolic` keeps a selection that guards a float-to-integer
  conversion or an integer divisor. Removing it let a compiled vector
  kernel on x86 read any value in lanes it discarded.
- On x86 hosts without AVX512-BF16, compiled bfloat16 kernels that select
  between vectors, merge a gated load or bitcast stacked lanes compile and
  link: the Clang renderer holds bfloat16 as `unsigned short` there. They
  aborted clang or failed to link `__truncsfbf2`.
- Compiled kernels that pad or concatenate an integer quotient no longer die
  with SIGFPE on x86, as `Norn.Nuts`'s compiled transition did: the padding
  divides by the zeros it loads, a division now defined.
- `Search.beam_search` takes `~link` and `~time`, which
  `Tolk_engine.link_call`, `Tolk_engine.slots` and `Tolk_engine.time` provide,
  and accepts positional scalar arguments, so `Rune.jit ~beam` searches a loop
  that reads its index. A search allocates its buffers once, and not at all
  when its result is cached, links each candidate once, runs each sample once
  and silently, and compiles no candidate past
  `BEAM_UOPS_MAX` (`Codegen.linearize`). A candidate's setup on Metal takes
  about 1.2 ms, from about 3.9 ms.
- Reductions over one domain that read none of each other share their loop
  and compute what their sources share once. A compiled gradient in a
  parameter that many operations broadcast sums one reduction per broadcast,
  and each recomputed the whole graph: over a 104 x 104 grid such a gradient
  took 650 ms compiled against 130 ms eagerly, and takes 31 ms.
- A schedule kept on disk now serves a later process that builds the same
  function: its key no longer holds the slots a process counter gives a staged
  loop's carry or renamed call-local storage. A body that hits the schedule
  cache under other range numbers keeps its own loops.
- On the host, a compiled product of MXFP4 codes in a checkpoint's layout
  (`Nx_quant.mxfp4`) decodes them as vectors, 16 at a time, where it decoded
  each code alone and branched on it on x86: its time no longer depends on the
  codes, and on an M1 it runs 1.7-3.6 times as fast, as fast as GGUF's blocks.
- A precompiled call inside a loop may pass a scalar parameter of its body a
  weak integer expression of the loop's ranges, such as `2r + 1`: each trip's
  kernels read it, and their programs compile once for any loop.
  `Realize.get_call_arg_uops` leaves out every scalar argument.
- tolk is no longer linked with `-linkall`: a program links only the modules
  it reaches. tolk's test of `Op` shrinks from 8.3 MB to 4.4 MB.
- **Breaking:** the rules `Shape.simplify` rewrites with are `Shape`'s:
  `symbolic`, `symbolic_simple`, `commutative`, `invalid_gate` and
  `pm_remove_invalid` from `Symbolic`, `div_and_mod_symbolic` and its
  `number`, `rule` and `Not_a_number` from `Divandmod`, `mop_cleanup` from
  `Movement`, and `pm_uncast_const` from `Uop_weak`. `Divandmod` and
  `Movement` are removed, and so is `Shape.Private.set_symbolic`: `Shape`
  sets its own rules, so `simplify` works in a program that does not link
  `Symbolic`.
- **Breaking:** `Ops` keeps the node language: arguments, construction,
  bounds, ranges, patterns and rewriting. What reads a shape needs
  simplification and moves to the new module `Shape`, with shapes and
  simplification, which call each other: `Shape.shape`, the movements
  (`Shape.reshape`, `Shape.mop`, ...), `Shape.simplify`, `Shape.resolve`,
  `Shape.Sint`, divisibility and `Shape.sym_infer`, then what calls take and
  the calls: storage (`Shape.param`, `Shape.alloc`, ...), the bindings of
  variables, `Shape.call_with_outputs` and `Shape.program_info_of_sink`.
- **Breaking:** `SPEC=2` and `SPEC=3` no longer check each node as
  `Ops.v` builds it; any nonzero `SPEC` checks the graphs passed between
  stages. The check needed every module of tolk linked into every program.
  `Ops.Private.set_spec` is removed.
- A compiled gather through a pad, such as `Nx.concatenate` of a buffer and an
  `Nx.take`, no longer reads its indices before their buffer and faults: the
  index's simplification under the pad's gate dropped the gate of the loads
  inside it.
- Stored values of one shape that share a computation, and do not read each
  other, run as one kernel that writes them all: a compiled `Nx_wide.add`
  runs one kernel, from six, and computes its chain once. Slices of one
  computation, stored through two views of it, run as kernels of their own.
- On the host, a kernel without a reduce computes 64 bytes of elements at
  once as Clang vectors, 16 float32 or 8 float64, and Clang compiles its body
  once: `Nx.erf`, `Nx.erfc`, `Nx.erfinv` and `Nx.ndtri` replay 1.2 to 1.6
  times as fast on a core as without the upcast, with the same bits. A kernel
  whose own operations already run 5 at a time, such as float64
  `Nx.log_betainc`, stays scalar and compiles in a fraction of the time.
- A host program's variables take slots past its blocks' bounds when its
  buffers skip a slot; a variable could take `block_hi`'s slot and read it.
- A cast of an unsigned mask, or of a right shift by less than the operand's
  width, to a wider unsigned type widens the operands first, so a 4-bit value
  unpacked from its byte decodes at its consumer's width: the host kernel of a
  4096 x 4096 MXFP4 product runs in 22.7 ms instead of 43.0 ms on one core.
- A schedule runs a loop of calls while a flag holds: `Ops.backedge` around a
  call, with a range bounding its trips and one boolean of storage the calls
  write. The engine reads the flag before each trip; on devices with command
  queues each trip is one batch. `Rune.iterate` compiles to it.
- `Tolk_engine.time` raises `Rig.Lost` when a device that runs the
  timed kernels is lost during the run, where it raised `Invalid_argument`
  "no span": a search on NV that a GPU co-tenant held past the hang timeout
  died naming a missing span instead of the lost device.
- `Compiler_cpu.clang` runs Clang as a process of its own, waited for with
  the runtime released, instead of through the C library's `system`, which
  macOS runs one at a time: 16 compiles on 8 domains take 0.11 s, from
  0.66 s.
- Lowering a kernel allocates 22% less again: a graph walk pushes its work
  without allocating, and looking a node up builds a smaller probe. 8 domains
  lowering lorenz_simple's candidates collect 25% less often.
- **Breaking:** `Codegen.to_program` takes only a kernel's sink, and `Codegen.compile` only
  what `Codegen.linearize` returns; `Realize.lower_and_compile` no longer
  completes a program compiled in part.
- `ASSERT_COMPILE` no longer stops a beam search at its first candidate: a
  search that is not kept compiles its candidates, and the kernel compiled
  with its result raises at its own compilation.
- **Breaking:** `Ops.toposort`, `Ops.reaches`, `Ops.graph_rewrite`,
  `Ops.substitute` and `Spec.type_verify` take a required
  `~calls:(Enter | Skip)` (new `Ops.calls`) in place of `?enter_calls`, whose
  default entered call bodies in the first two and `type_verify` and skipped
  them in the others.
- **Breaking:** `Ops.backward_slice`, `Ops.backward_slice_with_self` and
  `Ops.op_in_backward_slice_with_self` take the required `~calls`, as their
  sibling walks do; they always left call bodies out.
- **Breaking:** `Ops.graph_rewrite` takes its rules as an `Ops.rules`
  (`After_sources`, `Before_sources` or `Around_sources`) and a required
  `~pass:(Fixed_point | Once)` in place of `?bottom_up`, `?bpm` and `?walk`,
  so a rewrite before the sources with a second matcher, which raised, cannot
  be written. `Ops.substitute` takes `~pass` in place of `?walk`.
- **Breaking:** `Search.get_kernel_actions` takes no `?include_0` and returns
  each candidate with the action that made it, `(Opt.t * Scheduler.t)`, in
  place of positions in the action table.
- `Symbolic.sym` folds the constants of nested integer maxima at the
  maximum's width: on uint8, `max(max(w, 1), -3)` became `max(w, 1)`, where
  the machine computes `max(w, 253)`.
- `Transcendental.xexp2`, `xlog2` and `xsin` are within one unit in the last
  place of the correctly rounded result in every float; float16 now computes
  at float32 and rounds once, and the functions refuse it. `xsin` was 205266
  units off in float32 near multiples of pi below 30, where its Cody-Waite
  reduction subtracted a wrong part of pi, and up to two units elsewhere;
  `xlog2` was up to five units off. `cody_waite_reduction` removes quarter
  turns.
- Lowering a kernel allocates 2.4 to 2.9 times less: a pattern that fails to
  match allocates nothing, and a rewrite walk no longer builds a table per
  node. A beam search's candidates collect less often across its domains: 8
  domains lowering lorenz_simple's candidates take 2.9 s, from 6.1 s.
- `BEAM_DEBUG`'s compile time of a candidate counts its rendering and its
  compiler, which it left out.
- On arm64 the host hides a float zero from clang only where a comparison
  reads it, which is all its select-to-`fminnm` lowering needs, so a select of
  a zero by another condition compiles to a mask again. A routed MXFP4 product
  whose rows are selected by their validity ran 1.17 times as long as without
  the select, and runs 1.05 times as long.
- `Compiler_amd.hip` compiles each source in a process of its own, from a
  small program the library carries, so compiles from several domains run at
  once: comgr serialises the compiles of a process. A source that crashes
  LLVM raises `Compile_error` instead of ending the program. A beam search of GNODE's step on an R9700
  takes 19 s at `PARALLEL=8`, from 43 s.
- Every environment variable is one setting of the new module `Tolk.Setting`,
  declared and documented there with its reach, so each can be bound with
  `Setting.context` (`Ops.rewrite_stack_limit` is `Setting.rewrite_stack_limit`).
  `Helpers.getenv*` and `variable*` are removed, so the caches key on every
  variable that changes compiled output (`Setting.shaping`). A setting reaches
  output when a change of it alone can change what a compilation returns:
  `BEAM` and `JITBEAM` do; `CC` and `CUDA_PATH`, which a compiler's cache key
  names, do not.
- `TC_OPT` is the level of hand-coded optimizations alone, default 0; the
  search's tensor-core candidates always take level 2, which admits every
  kernel. `Search.actions` reads `TC` and `BEAM_PADTO` as bound.
- A compiler's cache key names it whatever `CCACHE` holds, so programs and
  searches key on it; `CCACHE`, now read when compiling, decides only whether
  binaries and programs go to disk. With `CCACHE=0`, two compilers differing in
  their options alone shared in-memory programs.
- Scheduling a large graph no longer grows with the square of its kernels:
  weighing whether a stage could be inlined walked every kernel upstream of
  it, and the where-closure rule searched branches its INDEX gate rejects.
  An unrolled training step of 2031 kernels schedules in 5.3 s, from 27 s.
  `Ops.reaches` stops at the node it looks for.
- A beam search is read back from the disk cache only for the candidates it
  chose among, so `TC_OPT=0` no longer reads back a search made with `TC_OPT`
  unset. The search's `BEAM_*` variables are declared, and `NO_MEMORY_PLANNER`
  reaches results, so the caches key on them too.
- A function with two loops or reductions of one length, such as a scan body
  of `sum (mul x (matmul x c))`, schedules again: numbering its ranges for the
  schedule cache's key raised "a bottom-up rewrite cycles" when two ranges
  traded numbers, and merged them when one took the other's (#236).
- A compiled binary is read back from the disk cache only for the compiler,
  version and options that made it: `Renderer.Compiler.v` takes the table as a
  function, which Clang's, Metal's, NVRTC's and comgr's compilers derive from
  their toolchain. A changed flag or an upgraded toolchain was answered with a
  stale binary. Beam searches are kept under their settings and compiler too.
- A matrix-vector product with few outputs, along a matrix laid out by
  columns, spreads them over more workgroups with fewer threads across each.
  gpt-oss-20b's key and value projections, 512 outputs, ran on 8 of an RTX
  5000 Ada's 100 multiprocessors: 7.8 us each instead of 9.05 us, and its
  router 3.7 us instead of 6.7 us.
- A value that every output of a reduction reads, such as the normalised
  vector of a matrix-vector product, is stored once instead of computed again
  for each output when it reads more than one buffer. gpt-oss-20b's decode
  step on an RTX 5000 Ada spends 9.7 ms in kernels, from 11.9 ms.
- On the host, the hand-coded optimisations fill a kernel's 32 lanes with an
  upcast by 2 when 3 or 4 overflow, and a kernel of several reduces is not
  unrolled past them. sofo-raven's lorenz_simple step without a beam search
  goes from 117 ms to 83 ms on 6 cores (80 ms with `BEAM=2`).
- A value that kernels read widened to a type holding each of its values, as
  `bfloat16` to `float32`, is stored at its own type and widened as it is
  read: half the bytes, and a `float32` product of such values runs on the
  tensor cores. gpt-oss-20b's attention output projection of a 512-token
  prefill on an RTX 5000 Ada takes 0.30 ms, from 2.34 ms.
- The tensor cores take a product whose rows share the other operand by
  blocks, as `Nx_quant.apply ~ids` on a prompt multiplies each block of
  positions by its expert's matrix, with either operand as the core's first,
  and a product of decoded weights whatever its number of reduce axes.
  gpt-oss-20b's 512-token prefill on an RTX 5000 Ada takes 0.22 s, from
  0.71 s.
- A value of no axes that its consumers broadcast, such as a reduction of a
  whole tensor, is computed once. Each consumer computed it again for each
  of its elements: `x - Nx.sum x` summed `x` once per element, and
  `Vega.Loss_scale.step` checked every gradient in five kernels.
- A kernel's independent reductions share the threads of its workgroup. A
  check of many values, such as `Vega.Loss_scale`'s, ran all but its first
  reduction in each thread: in GPT-2 124M's float16 step on an M1 Max's
  Metal it takes 0.77 ms, from 3.1 ms.
- The C-style renderers write an integer constant as the value its type
  holds, the integer part of a float wrapped to the type's width. A constant
  past 64 bits, such as a large float padding value converted to an integer,
  was written as a literal C refuses.
- A matrix-vector product's workgroup takes rows of its matrix, which share
  the vector's loads, before rows that each read a vector of their own.
  `Nx_quant.apply ~ids` on a prompt laid its workgroups over blocks of
  positions: gpt-oss-20b's 512-token gate and up product takes 162 ms on an
  M1 Max's Metal, from 224 ms, and 21.9 ms on an RTX 5000 Ada, from 56.6 ms,
  in blocks of 4.
- A decoded operand of a summed product that an output axis reads only
  through its quotient by a block is decoded once per block. `Nx_quant.apply
  ~ids` on a prompt decodes each expert's matrix once per block of 4
  positions: gpt-oss-20b's 512-token prefill on an RTX 5000 Ada takes 0.71 s,
  from 1.49 s.
- A host kernel of more than 2^31 operations runs on all the host's cores.
  Its count of operations wrapped in 32 bits, sometimes below one block's
  worth, and it ran as one block.
- Compiling a long chain of operations no longer takes time growing with the
  square of its length: a jitted chain of 100 `Nx.sin` compiles from a cold
  cache in 21 s on an M1 Max, from 698 s. The node table's shards grew to 22
  buckets and stopped, the where-closure rule built each node's set of
  booleans, and `Ops.op_in_backward_slice_with_self` each node's slice.
  `Ops.reaches` replaces `Ops.bool_slice`.
- On the host, the hand-coded optimisations stop upcasting at 32 lanes, past
  which a kernel's values spill out of registers: a lorenz_simple tangent
  kernel without a beam search takes 1.51 ms instead of 2.12 ms.
- A sum unrolled beside upcast axes adds its products as multiply-adds, as
  other sums of products do. The unrolled products reached the reduce through
  a permuted view, which the fusion rule did not look through.
- `Tolk_engine.link` resolves each host program's launch once: the buffers,
  offsets and variables a run passes it, including those that move with the
  trips of a range, are not looked up and simplified again on each run. A
  jitted scan of 256 small steps on the host went from 5.1 ms to 0.27 ms on an
  M1 Max. `Shape.sym_compile` computes a symbolic integer as `Shape.sym_infer` does,
  simplified once.
- GPU matrix-vector products take their layout from the matrix's and split
  the reduce, also one inside another reduce, until the GPU is busy: gpt-oss-20b
  decodes in 11.1 ms on an RTX 5000 Ada, from 45.5 ms. `MV_BLOCKSIZE`,
  `MV_THREADS_PER_ROW` and `MV_ROWS_PER_THREAD` are removed.
- A process reads back the schedules of a function with loops, such as a
  staged scan, that an earlier process kept on disk. The loop's range was
  numbered from a counter that depends on what the process did before, so a
  warm run missed the schedules made after its first miss or hit.
- A program cached under one host compiler (`CC`) is compiled again under
  another, in the compile cache and the program cache: the object the first
  compiler made was served.
- `DEBUG` 4 and 7 print the source and instructions of a program read back
  from the disk cache, as of one compiled; they printed nothing.
- A program kept on disk or in memory is made again under another value of
  `DMC`, `ALLOW_HALF8` or, within a process, `TUPLE_ORDER`, and a schedule
  under another value of any setting that shapes it: a cached one made under
  the old value was returned.
- A float `Mulacc` that a graph states folds and evaluates rounded once, as
  every target computes it, where it rounded twice, and an Invalid gate around
  one of its operands moves out of it, where it reached verification.
- A compiled CPU kernel runs on every compute core: its launch splits the
  largest output loop that every store reads into blocks the host's threads
  run at once, when the kernel does enough work to repay waking them.
  `Ops.kernel_info.split` is the loop a launch splits.
- A compiled matrix-vector product whose vector is converted, or whose matrix
  is decoded, such as `Nx_quant.apply`'s, spreads each row's reduction over a
  group of threads: it ran each row in one thread.
- tolk's exact integers, the values of integer constants, dtype limits and
  bounds, are `Bigint.t`, an arbitrary-precision integer in pure OCaml, so
  tolk needs no GMP on the system.
- Add `tolk`, a port of tinygrad's compiler at the tinygrad commit its test
  generator pins, in the libraries `tolk` and `tolk.engine` (modules `Tolk`
  and `Tolk_engine`). `Tolk_engine` runs compiled schedules as programs of
  rig (`Rig_program`) over rig's devices and buffers. rune compiles through
  it.

### Lz (new)

- lz builds with GCC 7 to 10, which know no `"lzcnt"` for
  `__builtin_cpu_supports`: Zstandard's BMI2 paths read BMI1, BMI2 and LZCNT
  from CPUID, as the checksums already did.
- A Zstandard decoder (`Lz.Zstd.decoder`) sizes the block and literals it
  holds outside the OCaml heap to the frame's Block_Maximum_Size, 128 KiB for
  a 64 KiB frame where it took 256 KiB, and tells the collector of them.
- A Zstandard encoder (`Lz.Zstd.encoder`) tells the collector of the memory
  it holds as it allocates it: about 1.5 MiB for a 64 KiB stream, where it
  told of its level's largest, up to 49 MiB, when made. A program that makes
  an encoder for each short stream runs far fewer major cycles.
- `lz.bytesrw` needs bytesrw 0.4.1, for `Bytes.Writer.make'`.
- Add `Lz.Lzf.decode`, LZF as liblzf's decoder reads it, the compression
  of h5py's HDF5 filter 32000. A match before the block's start is
  `Malformed`.
- Add `Lz.Lzw.decode`, TIFF 6.0's LZW: codes of 9 to 12 bits, most
  significant bit first, widened one entry before the encoder widens.
  Streams of codes least significant bit first are `Unsupported`.
- Add `lz`, compression between bigarrays by raven's own C kernels, held to
  the reference implementations' single-threaded speed: deflate, zlib and
  gzip (levels 1-9), Zstandard (levels 1-12), LZ4 blocks and frames, Snappy,
  and `Lz.Crc32`. `decode` writes into a destination the caller sizes and
  `encode` into one `bound` sizes; `Lz.Decoder.step` and `Lz.Encoder.step`
  stream, lending each run out of the codec's own memory. Errors are
  `Lz.error` values with a kind and the input offset. `lz.bytesrw` adds
  bytesrw filters. It replaces the unreleased `compress` package.

### Nx

- A read of a strided value on a device the host does not address
  (`Nx.to_array`, `Nx.item`, `Nx.place` onto the host) copies its runs in one
  copy that rig gathers through staging memory. The device packed them first,
  which waited for its later work.
- A result an operation moves from memory it computed owns that memory, also
  cut across devices, so a donation of it writes in place: `~keepdims:true`
  reductions, scans, `eye`, `diag`, `kron`, `Nx.complex` and others shared it.
- `Nx.bitcast` of a donated value passes the handle on, as a movement does,
  so its consumer may write into the memory.
- **Breaking:** `nx.io` opens no file, so it builds without `unix`, and
  each format is a module of decoders and encoders: `Nx_io.Npy.decode`,
  `Npy.encode`, `Image.encode_png`, `Tiff.decode_partial` and so on replace
  `load_npy`, `save_npy`, `save_png` and `decode_tiff`. A decoder takes a
  `~name` its errors start with, then a file's bytes as a `Rig.Buffer.t`;
  an encoder writes to a sink, `Nx_io.sink = Lz.bigbytes -> unit`, so it
  writes straight to a file or through `lz`, and `Nx_io.to_string` collects
  the pieces. Bytes that break their format give `Error msg` where they
  raised `Failure`, from decoders and from later reads (`Tiff.samples`,
  `Hdf5.values`, `Audio.blocks`...); partial reads give `` `Missing `` ranges
  or `` `Malformed `` (`Nx_io.Partial.error`). Add `|> Result.error_to_failure`
  to keep the old behaviour. The new library `nx.io.unix` joins them to
  files with the old crash promise, its own failures as `Error` starting with
  the path: `Nx_io_unix.load path Nx_io.Npy.decode` and
  `Nx_io_unix.save path (Nx_io.Npy.encode x)`. `Npy.encode_concat` takes the
  whole shape and refuses blocks that do not fill it.
- `Nx_metal` sorts slices of more than 4096 elements, up to 2^31, by runs
  sorted in a group and merges of pairs of runs, where the estimate is less
  than the radix sort's: 2^24 float32 keys sort in 22 ms on the M1 Max,
  from 27, and int64 keys in 26 ms, from 68.
- On Windows, nx.cpu sizes its kernels' blocks to the caches the system
  reports, where it assumed fixed sizes.
- `Nx.item` of a partial value inside a `Rune.jit` or another `Extent`
  interpretation reads its element. It raised that a traced value reached
  eager execution, since the interpretation received the sum's closing.
- `Nx.Placement.uncut ~axis p` makes one axis whole, the mesh axes that cut it
  holding copies, for a value that shares the other axes of one at `p`.
  `Nx.Placement.uncut p` no longer closes a sum: write
  `Nx.Placement.(closed (uncut p))` for the whole value on each device, which
  `Nx.beside` gives. An axis negative or not below `max_rank` raises.
- An `Nx_metal` scan whose term is one kind, `Where` or cast runs a GPU
  function specialised to its kind, dtypes, reduction and path: on an M1 Max,
  a float32 cumsum of squares over 1024x1024 takes 0.43 ms from its call to
  its end, where it took 1.16 ms, and 73 us a call issued back to back, where
  it took 262. Each compiles in about 0.2 s the first time a machine runs it.
- `Nx.Prim.refusal ~by x` is the message with which every operation named `by`
  refuses `x`, if `x` has ended or its interpretation has returned or is inert,
  and `Nx.Prim.named` an interpretation's name, for a library's own refusals.
- An operation refuses a donated traced value as donated outside its
  interpretation's extent too, where it said the value was used outside it.
- **Breaking:** `Nx.take` at positions of several axes reads its value as it
  is, so a gradient through it has the value's size. `Nx.Prim.Gather`'s `idx`
  has the result's shape, as `Nx_kernel.S.gather` takes it.
- **Breaking:** a `take` whose result has `Nx_array.Layout.max_rank` axes raises
  over a value cut along `axis`, where it read its positions flattened, and
  keeps a cut of its positions, where it raised.
- `Nx.Prim.Scatter` takes positions and updates of several axes for `into`'s
  one. `Nx.scatter` raises on updates of another rank than its value's.
- `Nx.Prim.inert ~name refusal` makes an interpretation that only owns traced
  values: every function of nx that refuses one raises `by ^ ": " ^ refusal`.
  `Nx.check`'s stand-ins raise that way, and `Nx.Prim.twinned` refuses one.
- A product keeps an `init` that is a sum (`Placement.partial`), in
  `Nx.contract`, `Nx.conv`, `Nx.conv_transpose`, `Nx_quant.apply` and
  `Nx_quant.apply_experts`: each device adds its own term of it to its
  products. It raised, and so did `Rune.grad` of both operands of a
  `~sum:true` product, whose tangent adds one product onto the other through
  `init`.
- On nx.metal, a program runs in parts where it computes complex64 kinds beside
  64-bit integer kinds; complex64's unary kinds but `Neg` beside complex64
  arithmetic or float32's costly kinds (transcendentals, roots, divisions), or
  in a reduction or scan; or, in a reduction or scan, float32's costly kinds
  beside complex64 or 64-bit integer kinds. Its first call compiles the parts'
  pipelines together and waits about as long as for the slowest: 900 ms on an
  M1 Max for complex64's `exp` beside complex64's product and float32's `sin`,
  whose pipelines take 860 and 770 ms alone.
- Add `Nx.Prim.Consumer.takes`: whether `Consumer.take` would give a
  consumer an operand's memory, asked before one runs. `nx.mli` now names
  what shares a value's memory and what leaves it unshared, as `Repr.read`.
- An `Nx_metal` `Monoid` or `Arg` scan of one kind, `Where` or cast of plain
  loads into `float32`, `int32` or `uint32` takes its terms in registers,
  a SIMD-group 8 chunks where results step by one, with the same bits.
- `nx.metal` estimates a launch of fewer groups than its GPU's cores by its
  most loaded core, as it does a larger one: their bytes at a core's share of
  the bandwidth, 7.08 GB/s, where it took the whole GPU's 58 GB/s, which a
  lone group does not reach (19.9 GB/s copied by one on an M1 Max). Such a
  launch could run past its budget. Calls of few groups split into more
  launches: a 1-D scan of 2^24 terms takes at most 0.44 s by the estimate,
  from 0.43. An unscaled vector `contract` of `float32`, `float16` or
  `bfloat16` takes the vector kernels to `K` of 2^20, from 2^23 and 2^22, past
  which one column group no longer fits a launch: a call with `K` between
  takes the tiles, and their bits.
- `nx.metal`'s FFT runs a line of one step side by side wherever no side is
  scattered or wide, where it moved the lines into rows when its estimate
  preferred that: moving takes a pass over memory each way, and side by side
  took 1.1 to 2.8 times less on an M1 Max from 64 x 3 to 1024 x 4096.
- `nx_metal.mli` no longer states that a `float32` `Logsumexp` declines from
  about 2^30 elements down 8192 columns, 2^30.8 along rows of 4 and 2^32.8
  along rows of 8192: planned before and after this change, each shape plans
  to at least 2^30.5 elements, the most measured.
- `nx.metal` bounds each launch's time by its most loaded core, so a
  `Contracting` `contract` at batch 1 declines from 7-15 % fewer terms, where
  its prepass's listing passes a launch's time: from 7.59e7 terms at 16 output
  groups, where it was 8.21e7. None of the 3,814 calls of nx's Metal suites
  newly declines.
- `Nx_metal.computes_on` is true on every Apple GPU family from Apple7 on,
  so an M2 or a later Mac computes with nx.metal's kernels, where only the
  M1's did. They are checked on M1 and M2 GPUs; on a later family the GPU may
  keep `float32` and `bfloat16` subnormals and order the sums of a
  contraction, a matrix routine or attention differently.
- A kernel call or `Nx_array.door` over more than `Nx_array.max_operands`
  arrays allocates its tables with the domain lock released, and
  `Nx_array.door` frees its own released when it raises `Rig.Lost`. Other
  domains no longer wait on an allocator whose time grows with the arrays, as
  AddressSanitizer's does.
- `Nx.pp` and the messages that name a set print it as its devices,
  `on set [CUDA:0]`, without the number of its mint: a print depends on the
  value alone, so a notebook that mints a set again prints as a fresh run.
- `nx.top` offers `Nx_top.observe_devices`, the state of a device set's
  devices, and installs it as the observer of `Nx.Devices.t`; it links
  `rig.top`, which observes `Rig.t`.
- `nx.top` offers `Nx_top.observe`, whether an array has ended, and
  `Nx_top.wait`, which is `Nx.wait_checks`, and installs them with
  `#install_observer` and `#install_wait` where the toplevel has them, as a
  notebook's runner does: sessions holding arrays then restore, and a failed
  check fails the cell that issued it.
- An eager map, reduction or scan of a program too wide for one launch on
  nx.cuda, such as an `Nx.Rng.binomial` draw, plans its parts in a launch's
  width: a warm binomial allocates 18M words in 36 ms where it took 46M in
  113 ms. The parts and their bits are unchanged.
- `Nx.combine_patches` and `Nx.istft` add each position's sum from `+0`, as
  nx.mli states, where a sum that was one `-0.` term stayed `-0.`; among
  them `istft`'s samples that no taper holds.
- `Nx_wide.v` holds words near the largest float as their sum exactly, where
  `max_float` with a low word of `-0.375 max_float` lost the low word.
- `Nx_io.load_image` refuses a PNG whose scanlines take more than 1032 times
  its image data's bytes, where up to 1032 bytes more passed the check, and
  states this bound and JPEG's.
- `Nx.Rng.beta` at `float4_e2m1fn` draws inside (0, 1): a draw that rounds
  to 1 is 0.5, the largest value below 1, where it was 1. Other draws keep
  their bits.
- `Nx_io.Tiff.window` and `Tiff.samples` refuse chunks whose byte counts sum
  past the file's length for a partial file of any length, where a sum past
  `max_int` wrapped and passed the check.
- `Nx_io.Tiff.samples` and `Tiff.window` refuse a compressed chunk whose
  rows take more than 2560 (LZW) or 1032 (Deflate) times its bytes before
  allocating its raster, where up to the ratio's bytes more passed the check.
- `Nx_ragged.concat` refuses parts whose rows hold more than `max_int` cells,
  naming itself, where the count wrapped and `Nx.concatenate` refused a
  negative extent.
- `Nx_ragged.unique` and `Nx_ragged.rank` order rows of cells with no element
  by their number of cells, where every such row compared equal, so a group
  held rows of different lengths.
- `Nx_array.transfer` into a destination with no element refuses read-only
  memory, and raises `Rig.Lost` for a lost device's array, wherever its
  memory lies, where off the host it returned.
- `Nx_io.load_npy`, `load_npy_rows` and `load_npz` read an npy header of any
  length its version allows, up to 4 GiB in 2.0 and 3.0, where they refused one
  past 1 MiB. A header length past the file still fails as a short file.
- `Nx.quantile` and `Nx_ragged.quantile` interpolate as `(1 - f) a + f b`
  where `b - a` overflows, so the median of `[-max_float; max_float]` is `0`
  where it was `inf`, and give an infinity beside a finite statistic, where
  it was NaN. Other results keep their bits. The interpolation's accuracy is
  stated.
- `Nx.conv`, `Nx.conv_transpose` and `Nx.correlate` refusals name their
  argument (`x`, `w`, `init`, `kernel`) and the `place` of it, where a cut
  the groups or taps cannot read named an internal operand `y` and an axis
  the argument lacks.
- Operations over a value cut along an axis of one element keep that cut on
  the axis it becomes, as a batch of two keeps it, where they raised naming a
  `place`: `Nx.tile`, `Nx.repeat`, `Nx.take ~axis` and `Nx.slice [T p]` by
  positions cut along any axis, `Nx.take ~axis` by a 0-d position, `Nx.matmul`
  of an operand whose dropped leading axis sits beside a kept one of one
  element, `Nx.set` by a 0-d position, `Nx.outer` with
  a `b` of one element, `Nx.kron`, `Nx.unravel_index`, `Nx.pad` of an axis
  of no element, `Nx.contract` and `Nx.einsum` with a written `1` in an
  operand, `Nx.conv` and `Nx.conv_transpose` of one input channel a group,
  and the `Nx.Rng` samplers given parameters beside a cut batch of keys. A
  window of size 1 and step 1 keeps its axis's cut, so `Nx.sliding_window
  ~window:1`, `Nx.correlate` and a convolution of one tap compute over it.
- These now place such a cut on the axis it becomes, where it lay on another:
  `Nx.tile` with more reps than axes, `Nx.take ~axis` and `Nx.slice` by
  positions with an axis of one element, `Nx.slice` by a 0-d mask,
  `Nx.contract` and `Nx.einsum` with a written `1` in the result, and
  `Nx.matmul_segments` with ids ending in an axis of one element.
  `Nx.conv_transpose` cut along its groups names `w`'s split along them as
  its `place`, which computes, where it named `w` whole.
- `Nx.outer` of an operand cut along an axis of one element that its flatten
  merges, as `[1; 1]` split along axis 1, raises as `Nx.flatten` does, where
  it computed with the cut on the other operand's axis.
- `Nx.geomspace` takes the logarithms of ends whose ratio leaves float64's
  range through nx's own kinds, where it called the C library's `log`, so
  its bits match on every host; on glibc no value checked changes. Its
  accuracy is stated: within `(7 + 10 |ln (stop / start)|) u`.
- `Nx.linspace` starts at `start` bit for bit, `-0.` included, and gives
  finite values between finite ends whose difference overflows, where the
  first was NaN for `1. infinity` and `-.max_float max_float`; `Nx.logspace`
  takes its powers from the same values.
- `Nx.slogdet` of a complex matrix whose pivot's modulus is past the largest
  float gives a unit sign and its logarithm, where it gave sign `0` and logabs
  `neg_infinity`; an infinite pivot's sign is its direction, where it was NaN.
- `Nx.pp`, `Nx.to_string` and `Nx.print` write floats to at most 8
  significant digits, as `0.33333333`, where a `float64` took up to 17 and
  buried the array. An integer of at most 8 digits prints whole, and a float
  whose positional form would show a digit below the last rounded place takes
  an exponent,
  as `1.2345679e+08` for `123456789.`.
- `Nx.Dtype.pp_value` prints an integer below 10^16 whole, where it printed its
  shortest form padded with zeros: a float32 `100000008.` printed `100000010`
  and a float16 `65504.` `65500`. New `?digits` on `Nx.Dtype.pp_value`.
- `Nx.pp` cuts a long axis of empty rows, such as `[2000; 0]`'s, past 1000
  rows as it cuts one of elements, where it printed every row.
- Add `nx.metal` (`Nx_metal`), kernels of `Nx_kernel.S` for Apple GPUs of the
  Apple7 family (M1, M1 Pro, M1 Max, M1 Ultra), compiled ahead of time into
  one metallib: `Nx.devices ~kernels:(module Nx_metal)` computes a set of them
  eagerly. It computes no `float64` or `complex128` value, and reads and gives
  subnormal `float32` and `bfloat16` numbers as zeros. Within that, `map`,
  `reduce` and `scan` compute every program with nx.cpu's bits, `fold` every
  dtype, and `gather`, `gather_ranges`, `assemble`, `sort` and `unique` move
  bits at every dtype. `contract` computes into `float32` on the matrix units,
  scaled MXFP4 and int8 weights (Q8_0, Q6_K) read where they lie, and
  `complex64` and integer contractions, unsegmented or of `Rows` or
  `Contracting` segments. `c2c`, `r2c` and `c2r` compute `complex64` and
  `float32` transforms of lines of any length up to 524,288 points.
  `cholesky`, `lu`, `solve_triangular`, `qr`, `eigh`, `svd` of up to 32 rows
  and columns and its values past them, and `eig`, its vectors included,
  compute at `float32` and `complex64`. `attention` computes at a `float32`
  accumulator of `float16`, `bfloat16` or `float32` operands, dense or paged,
  and declines a keep other than the constant true. A call estimated past 10 s
  runs as several submissions. `nx_metal.mli` states each kernel's
  association, bounds, workspace and declines.
- On an M1 Max, `nx.metal` runs at under half the speed of the faster of
  PyTorch and MLX on: windowed reductions and maps over padded views (0.02 to
  0.16), a chain of four fused maps (0.23 to 0.37), `where` and squared
  differences of 1M elements (0.26 to 0.30), `uint8` transposed adds of
  1024^2 (0.48), two-axis and real-output FFTs over 1024^2 (0.48 to 0.50),
  `svd`'s values (0.23 to 0.44) and vectors (0.49 to 0.50), `eig` and
  `eigvals` against PyTorch on the CPU, which has no Metal kernel for them
  (0.085 to 0.30 at order 256; at `float32`, 0.17 to 0.21 at order 1024 and
  0.24 to 0.29 on 40 matrices of order 256), and attention:
  0.43 to 0.48 at Whisper's encoder shapes, 0.36 to 0.44 at other unmasked
  prefills, 0.06 to 0.10 under a causal or windowed mask, and 0.06 to 0.26 on
  decode steps. A process's first call of a kernel that Metal's shader cache
  does not hold compiles its pipeline: 11 of the 31 timed loop kernels take
  over 1.03 s, the wide scan 5.8 s, and attention's family 22.7 s.
- `Nx.eig` and `Nx.eigvals` on nx.cuda and nx.amd answered NaN when the QR
  iteration stalled, as on two rotation blocks coupled by 2^-43. A block left
  whole at the iteration limit now splits, as on nx.cpu.
- `Nx_kernel.Prog.bits` stores a float as `Nx.Dtype.of_float` does: a
  signalling float64 NaN is quiet, and on RISC-V a float32 NaN keeps its sign
  and payload.
- On RISC-V and POWER, a NaN stored from OCaml (`Nx.Dtype.of_float`,
  `Nx_array.of_array`, `Nx_array.set`) keeps its sign and the top of its
  payload, and one read back keeps them and is quiet, as on other machines.
  RISC-V's conversions gave every NaN positive and without payload, and
  POWER's read a signalling float32 NaN back signalling.
- nx.cpu built by gcc 12 on x86-64 (Debian 12's) gives every other target's
  bits: that gcc fused multiplies and adds despite `-ffp-contract=off` (gcc bug
  107647). Under it nx.cpu builds without the vectoriser, which is slower.
- `Nx.eig` and `Nx.eigvals` on nx.cpu answered NaN when the QR iteration
  stalled, as on a normal matrix whose pair ±i repeats. A block left whole at
  the iteration limit now splits where a subdiagonal is below u times its norm.
- `Nx.searchsorted`, `Nx.searchsorted_along_axis` and `Nx.unique` of float
  keys narrower than float64 compile on Metal. They keyed each float as a
  float64, which Metal lacks, and now key it at its own width.
- `Nx_ragged.unique` tells apart rows that share a long prefix in rounds that
  double in width, so a prefix of `p` bytes takes about `log2 (p / 64)` rounds
  instead of `p / 64`: 64 texts of 64 KiB differing in their last byte took
  1024 rounds of a dozen operations each.
- `Nx.Repr.read` and `Nx.Host.read` hold a read claim on the array instead of a
  `Rig.Buffer.keep`: a read allocates no finalised value or global root, 46 ns
  for a one-element value on fudge where it took 372.
- Small calls on nx.cpu take less time: on fudge, `Nx.any` of 16 elements 1095
  ns where it took 1290 (as `Nx.all`, `Nx.std` and `Nx.softmax`), a concatenation
  of two 16-element pieces 695 where it took 743, and `Nx.add` of one element 229
  where it took 240.
- On nx.cpu, complex64 arrays at a 4-byte offset, as views and slices make,
  are moved at their own alignment by `Nx.where`, `Nx.take`, `Nx.scatter`,
  fills, `Nx.sort` and arm64's copies. Their 8-byte accesses were undefined
  C, and trap where a misaligned load does, as on riscv64.
- On nx.cpu, `Nx.concatenate` and `Nx.stack` of over 17 pieces, maps of over 18
  operands or of 18 reading a coordinate, and `Nx.attention` of long programs or
  many loads no longer leak a table or free it twice when other domains collect.
- nx builds with GCC 11, as on Ubuntu 22.04 and CentOS Stream 9. nx.cpu
  called `__builtin_shufflevector`, which GCC gained in 12, and passed an
  unroll pragma through a macro argument, which GCC 11 emits ahead of the
  whole expansion.
- nx builds on compilers without flat float arrays
  (`ocaml-option-no-flat-float-array`), where it stopped with `#error`:
  `Nx_array.of_array` reads a boxed `float array` and `to_array` returns
  one.
- On Windows, an `Nx_io` save over a file a load read replaces it, as on Linux
  and macOS, and the loaded values keep their elements: it was refused, even
  once they were collected. A file system without POSIX renames, such as FAT,
  still refuses while they live.
- `Nx.wait_checks ()` is a wait on every set: it waits for the checks issued
  before the call, oldest first in issue order, and raises the first failure.
  Where it returns, each of their failures has raised at some wait.
- `Nx.Prim.dead x` is why `x` has ended, if it has: `Some "donated"` after
  `Nx.donate x`, and for a handle, the consumer that took or freed its memory,
  as `Some "donated to Nx.mul"`. A use of `x` then refuses it, while its
  shape, dtype and placement still answer.
- nx builds on ppc64le, riscv64 and loongarch64: `nx_kinds.h` stopped with an
  error there, finding no fused multiply-add.
- `Nx.conv` of one channel a group over few channels last, such as a blur's
  pass over an RGB image, reads the image in place on nx.cpu: a 1080p
  image's 1 x 5 pass takes about a third of the time. Results keep their bits.
- `Nx.attention` on nx.cuda sums each block of 64 keys' value products from
  `+0`, then adds them to the rescaled accumulator in one fused multiply-add,
  and fuses the weights' sum likewise, as nx.cpu does: its fused multiply-add
  path gives nx.cpu's bits again past 64 keys, and on the matrix units a
  product passes one rounding a later block, where it passed one a later key.
  Results' bits change.
- **Breaking:** `Nx.attention` takes `?keep`, the visible pairs whose
  values count after the softmax: `o` sums their values at their weights,
  and `lse` stays the log-sum-exp of every visible pair. Dropout of the
  attention weights is `keep` a draw, `o` scaled after the call. The pair
  program of `Prim.Attention` has three outputs, the third `keep`'s, `true`
  without one, which nx.cpu and nx.cuda compute.
- New `Nx.Placement.cut_axes p`, the axes that the placement `p` cuts across
  its devices, in increasing order. A function of several operations reads it
  to choose the operations that compute where its argument lies.
- **Breaking:** `Nx_io.Hdf5` reads h5py's booleans, an enumeration of
  `FALSE = 0` and `TRUE = 1` over a byte, as `bool`, where it read `int8`.
- `Nx.log10` states 4 ulps at float64, the bound `Nx.log2`'s 2 ulps
  derive; it stated 2, which nothing derived. Measured, it is within 1.
- `Nx_quant`'s MXFP4 values scale a block of scale byte 0 by two normal
  factors off the host, so a device that flushes subnormals, as Apple's GPUs
  do, keeps its codes of magnitude 2 or more, which gave 0 there.
- New `Nx.nan_to_num`: NaN to `0.` and the infinities to the dtype's
  greatest and least finite values, or to values given, a complex number's
  parts each.
- New `Nx.sinc`, `sin (πx) / (πx)`: a polynomial below `|x| = ½`, so its
  derivatives at and near `0` are accurate, and exactly `0` at every nonzero
  integer.
- `Nx.attention` on nx.cpu sums each block of 64 keys' value products
  apart, then adds them to the rescaled accumulator, where it chained them
  over every key: a float32 row of 1500 keys errs about 5 times less, and
  `o`'s sum is within `γ(min (t, 64) + ⌈t/64⌉)`. Results' bits change.
- Add `Nx.Ptree.place_fixed walk p x`, which places a structure of fixed
  arrays only, a `'d t` such as `Nx_quant.t`, from its walk, with no module
  that names a payload it does not hold.
- `Nx_io.Archive.tensor` and `Nx_io.Archive.float` take `~shape` as optional:
  without it, an entry is read at the shape the file stores, still checked by
  dtype, and a missing entry still raises `Failure` naming it.
- Fix `Nx_cpu` scans of `bool` and `bit` from a carry: a carry byte other than
  0 or 1 read as false where `Min` folds it with a true term. A boolean byte
  is true wherever it is not 0.
- `Nx_io.save_safetensors ~metadata` writes a SafeTensors file's string
  metadata, such as a model's configuration, and
  `Nx_io.load_safetensors_metadata` reads it back from the header alone.
  Loads checked the metadata and dropped it.
- Add `Nx.Host.read x f`, a host value's elements as a flat bigarray in C
  order, over its memory where it is C-contiguous, and `Nx.Host.wrap s b`,
  the host value of shape `s` over a flat bigarray's memory: loops in OCaml
  over a value's elements without copies or `Nx.Repr`.
- Add `Nx.Rng.reshape b k`, `k`'s keys as a batch of shape `b`, so keys
  align with a sampler's parameters without a round trip through
  `to_tensor` and `of_tensor`.
- Add `Nx.searchsorted_along_axis ~axis ~side s v`, `Nx.searchsorted` in
  each lane along `axis`, the shapes off `axis` broadcast as
  `Nx.take_along_axis` takes them: one search for a batch of key sets.
- `Nx_io.Hdf5.rows d ~row ~rows` reads windows of a dataset's rows, joined,
  decoding each chunk that holds one of their rows once, where a `window`
  per run decoded a chunk once per run. `Nx_io.Hdf5.strings` cuts the bytes
  of fixed-length strings by the padding their datatype states.
- `Nx_io.Archive.import ?unread f a` runs an importer `f` and raises if it
  left an entry of `a` unread, naming it, so a file with an extra or misnamed
  layer is refused. `unread` names the entries skipped on purpose.
- `Nx_io.Pytorch.find` reads a checkpoint's value by a path of dict keys, as
  `find [ "args"; "dim" ] ckpt`, through the `Shared` and `Ref` a file that
  holds a dict twice loads as, which a hand walk of `Dict` lists missed.
- **Breaking:** `Nx.Prim.Reduce` and `Nx.Prim.Scan` take `at`, as `Map`
  does: `Some p` exactly for a loop of no loads, which lies and computes as
  one over a load at `p` would. A reduction of no loads, or a scan of no
  loads or carry, lay on the host whatever set it came from.
- `Nx_array.to_array` of elements that do not box releases the domain lock
  while it reads an array in borrowed memory, such as a file's mapped pages,
  where it held it for the whole read. It holds it to copy from a buffer as
  large as the OCaml array.
- An nx.amd call's submissions count `32 (8 + r)` bytes for each launch of
  `r` buffers toward the 64 MiB a device keeps. Its launches' grids and
  words, `32 (2 + ⌈w / 2⌉)` bytes a launch of `w` words, stay in memory that
  rig keeps for the life of the process (`Nx_amd`).
- Add `Nx.zoom_fft ~start ~step m x`, the transform at `m` equally spaced
  frequencies on the unit circle by Bluestein's convolution, with its chirp
  phases reduced exactly at any length and its error bound stated.
- **Breaking:** `Nx.correlate` conjugates its kernel on complex dtypes, as
  `numpy.correlate` and `Nx.vdot` do. It summed `x k` there, so a port of
  complex cross-correlation got wrong values without an error. Real dtypes
  keep their bits.
- An assembly of many pieces, such as `Nx.concatenate` of many arrays,
  decides whether they cover the result in O(n log n), where it compared
  each pair: 4096 pieces took 1.2-2.5 ms in place of 12 ms on nx.cpu.
- `Nx.standardize`, `Nx.rms_norm` and other `Reduce`s of several reductions of
  one program compute faster on nx.cpu across rows, over outputs of 16 terms or
  fewer, and with `Moments` or `Logsumexp`: the program runs once a term for
  them all. The bits are unchanged.
- A `Reduce` of a program over leading axes, as a depthwise convolution's
  kernel gradient, runs about 10x faster on nx.cpu through a padded or
  strided load: its rows follow the loads' steps. The bits are unchanged.
- `Nx_cuda.reduce` and `Nx_amd.reduce` write a destination that is not
  C-contiguous at its layout's positions; they wrote their results side
  by side from the destination's first element.
- `Nx_kernel.S.map`, `reduce` and `scan` take strided destinations, at any
  offset and with negative strides, that reach no element twice. Every
  other kernel raises `Invalid_argument` for a destination that is not
  C-contiguous, naming its layout (`Nx_kernel.check_dst`), where a strided
  one could write wrong elements or past its view; nx.cpu's, nx.cuda's,
  nx.amd's and nx.metal's `contract` still take a destination of any
  layout.
- `Nx.standardize` and the mean of integers compute faster on nx.cpu along
  the innermost axes: a `Reduce` runs its program once a term for all its
  monoid and `Arg` reductions there, where each ran it again for its own
  output. The bits are unchanged.
- `Nx.Rng.truncated_normal`'s bound is measured from the exact solution
  rounded to the dtype: a draw is within 2 ulps at float32, or 3 at float64,
  of a value within `6ε` of it.
- `Nx.log_softmax` states its error bound, `(b + |d| + 6 ln n + 5) u + u |r|`
  for an element `r`, in `Nx.softmax`'s terms.
- `Nx.softmax` and `Nx.log_softmax` take each exponent as `scale (x - e)`,
  `e` the lane's element of greatest `scale x`, so inputs far from 0 keep
  their digits under a scale that is not a power of two.
- The special functions' absolute error bounds, such as `Nx.lbeta`'s `512ε`,
  are measured from the exact value rounded to the dtype, as their bounds in
  ulps are; narrow floats' from the exact value rounded to `float32`.
- `Nx.rms_norm` under a trace passes over its input once: its sums of
  squares, plain and scaled by a power of two for a lane that overflows, run
  in one loop, where a pass for each lane's greatest magnitude came first.
  The bits are unchanged.
- `Nx.softmax` states its error bound, relative to each element:
  `(b + |d| + ln n + 11) u`, `d` the element's shifted exponent and `b` its
  sum's rounding count, and that an element whose `scale x` is `-∞` is `+0.`.
- `Nx.extension_index e n p` is the sample `Nx.extend` reads at each
  position of `p` under a copying rule, or `-1` for a zero, folded at any
  `int64`, so `Nx.take` at it reads as `Nx.extend` does at positions held
  in data.
- `Nx_quant.apply` and `Nx_quant.apply_experts` take `?init`, as
  `Nx.contract` does: broadcast to the result's shape and added to the
  products' sum in the accumulator, so a biased packed product rounds once.
  Adding the bias to the product rounded the product, then the sum. A
  position of `apply_experts` whose id is out of range is its row of
  `init`. gpt-oss's packed Q8_0 projections take their biases so.
- `Nx_io.save_wav ?bits ?channel_mask path ~rate x` writes an `[|n; c|]` array
  as a WAV file that loads back as it, `~bits` its samples' significant bits,
  RF64 past 4 GiB; `int8` is refused, since WAV stores 8 bits unsigned.
- `Nx_io.Audio.window` and `Nx_io.Audio.blocks` read an audio file's rows in
  pieces, each frame of a FLAC pass decoded once, and starting at the seek
  point nearest before the first row whose frame confirms it.
- A FLAC load checks the samples against the MD5 the file states when it
  decodes every frame.
- `Nx_io.load_audio` reads FLAC files, every stream RFC 9639 defines of 4 to
  32 bits and 1 to 8 channels, and refuses those it forbids, naming the
  frame; each frame's CRCs are checked, and 8-bit samples load as `int8`.
- `Nx_io.load_audio` reads WAV files, PCM of 1 to 8 bytes, float, A-law,
  μ-law and RF64: `Nx_io.Audio.samples` is the `[|n; c|]` array, each sample
  in the top bits of its dtype, beside its rate, valid bits and channel mask.
- A TIFF or HDF5 window of a file the system cannot map copies the bytes it
  reads, where it copied the whole file for each read.
- `Nx.conv` with one input channel a group and several output channels is
  a contraction: 32 images of 28 x 28 into 8 channels take 0.15 ms on two
  fudge cores where they took 2.9, and their weight gradient under `Rune` 0.3
  where it took 3.5. Its floats, and `Nx.conv_transpose`'s alike, change bits
  within the same bound.
- `Nx.attention`'s window and ALiBi example measures from the query's
  position, `p.q + (p.len - p.tq)`: from `p.q`, its window hid nothing when
  decoding. `Nx.causal`'s doc states that right-padded rows need `p.k <= p.q`.
- Add HDF5 to `Nx_io`, read-only: `load_hdf5` and `decode_hdf5` read the
  groups and datasets of a file in libhdf5's default format, following
  hard and soft links, and `Nx_io.Hdf5.values`, `window`, `chunk` and
  `attribute` read a dataset, locally or by byte ranges, through deflate,
  shuffle, Fletcher-32 and LZF. A datatype or filter it does not read
  raises when that dataset is read, naming it; an external link raises at
  load.
- `Nx.extend` widens an axis by samples read under an `Nx.extension` rule:
  `` `Zero ``, `` `Replicate ``, `` `Symmetric_whole ``, `` `Symmetric_half ``,
  `` `Antisymmetric_whole `` or `` `Periodic ``, folding as often as a short
  signal needs. It composes views and `Nx.fma`: no new backend operation.
- `Nx.pad` raises naming its widths when their sum with an extent passes an
  `int`, where it named a negative extent or an internal slice.
- `Nx.log` at float32 promises one of the two floats around the exact value
  (`0.` at `1.`), and `Nx_kernel.Prog`'s `Log` with it; `Nx.asinh` promises
  2 ulps at float32, where it promised 3. nx.cpu already met both.
- `Nx.ceil_padding` gives the padding under which `Nx.conv` has
  `⌈n / stride⌉` windows along each axis, its total split with the extra
  element after, which a model trained under such padding needs for each
  input's extents.
- `Nx.conv` and `Nx.conv_transpose` take `?init`, broadcast to the result's
  shape and added to the products' sum in the accumulator, so a bias at
  float16 or bfloat16 rounds once with the sum. An output without products
  is `init`. `Nx.contract`'s `init` broadcasts to the result's shape too.
- An eager creation at a set without kernels whose bytes are one byte
  repeated, such as `Nx.zeros_at`, `Nx.ones_at` of an integer, or any
  `Nx.full_at` of a one-byte or sub-byte dtype, sets the bytes on the
  device (`Rig.Buffer.submit_fill`), with no host memory and no copy. Eager
  optimiser moments made at a GPU set outside a compiler no longer pay a
  host fill of their size and its copy.
- An eager creation at a set without kernels makes its value on the
  device. Off the host it computes slabs of at most 32 MiB on the host and
  copies each into place, where it held the whole window on the host before
  one copy, so a creation larger than host memory, or than a process's
  memory limit, fits where the device holds it. On a device whose
  memory the host addresses, such as a software device, the host computes
  straight into the device's memory, which counts in that device's budget
  and no longer in the host's.
- nx.cpu reads a `Reduce`'s operand once for all its reductions whose
  outputs' units are laid out alike: each unit of outputs runs every
  reduction in turn, the later ones reading its terms from the caches, and
  each reduction keeps the bits it has alone. Two sums and an integer
  maximum of one 8192 x 4096 float32 operand took 7.6 ms on two fudge
  cores where they took 12.4, and the deviations' two sums of a variance
  7.1 where they took 9.8. Over an axis cut across devices, a `Reduce`
  runs one loop on each device for all its reductions but `Moments`, where
  it ran one for each, and a device holds their partials at once.
- `Nx.Rng.dirichlet` adds each row's sum in integers, so a draw has the
  same bits on every kernel library, at every placement and compiled by
  `Rune.jit`. Draws change in their last bits.
- Complex `Nx.pow` is `+0 + 0i` where `w log z` is `-inf` plus a NaN
  imaginary part, as at `0 ** inf` and `(inf + NaN i) ** -2`, on every
  target. Its zero imaginary part took that NaN's sign, which each target
  sets its own way, so kernel libraries and targets disagreed on it.
- `Nx_io.load_npy_rows path ~row ~rows` reads windows of an npy file's rows,
  `rows.(j)` from `row.(j)`, joined along axis 0 into memory of its own. It
  reads their byte ranges at once in one copy, never through a mapping, so a
  random read of rows from a file larger than memory reads from storage only
  the pages that hold them.
- nx.array's host copies (`Nx_array.transfer`, `copy`, and `to_array` of
  elements that box) release the domain lock past 256 KiB and over an array
  in borrowed memory, such as a file's mapped pages, where they held it
  whatever the size.
- nx.cpu releases the domain lock in any call over an operand that lies
  over memory something other than its device holds, such as a file's
  pages a load maps or a bigarray, however small the call: such a read may
  wait for storage, which held other domains' collections for tens of ms.
- A scalar form (`Nx.add_s`, `Nx.mul_s`, `Nx.rsub_s`, `Nx.less_s`, ...)
  builds its program on each call and keeps none between calls: an eager
  call allocates 70 words whatever call came before, in any domain, where
  it allocated 51 after a call of its kind, dtype and side with the same
  literal and 90 after one with another. The process's first call at each
  dtype allocates 80, making that dtype's operand program once.
- `Nx.vdot` is the `Nx.matmul` of its flattened operands, the same kernel
  call, and no longer parses a pattern on each call: it allocates 154
  words a call where it allocated 823.
- An eager `Nx.contract` lowers its pattern without lists: a call allocates
  153 to 185 fewer words, 185 against 338 for a float32 product of two 4×4
  matrices, `Kaun.Linear.apply` with a bias 256 against 409, and
  `Nx.einsum` of two operands 92 to 108 fewer. `Nx_kernel.Prog.v` checks a
  program without closures: 8 words against 21 for three nodes.
- **Breaking:** `Nx.Repr.array` and `Nx.Repr.shards` take `~by`, the function
  the arrays are for, which their refusal of a dead or traced value names in
  place of their own: a library names the function its user called.
- A keyed draw at a set without kernels by a sampler without array
  parameters, such as `Nx.Rng.normal_at p ~key`, raises naming
  `Nx.Rng.with_key`, where it advised "place the value on a set with
  kernels, mint the set with kernels, or apply the function where a
  compiler stages it", though no sampler takes a placed value. A keyless
  draw in `with_key` at a host key is a creation there, made on the host
  and placed, as nx.mli now shows.
- Add `Nx.log10`, exact at each power of ten the dtype holds: `log10 1000.`
  is `3.`, which `log x / log 10` misses. It is within 1 ulp at float32,
  measured at every float32, eagerly and under `Rune.jit` on the host; and
  within 2 at float64, measured eagerly and, under `Rune.jit` on the host,
  following from tolk's `log2`, within 1 ulp. The powers of ten are
  measured.
- Add `Nx.roundeven`, which rounds to the nearest integer with halves to the
  even one, as C's `roundeven` and the `round` of NumPy, PyTorch and the
  Array API do. `Nx.round` keeps halves away from zero, as C's `round` and
  `Float.round` do.
- `Nx.cumsum` states a float result within a chain's `γ(n - 1) Σ|x|`, on one
  device and over cut axes, where it claimed a reduction's `γ(β(n))`.
- Over cut axes, `Nx.sum`, `var` and `rms_norm`, eager and compiled, state
  `β(m) + t - 1` for `β(n)`, `contract` and `conv` for `β(K)` (`β(2m) + t - 1`
  complex): `m` a window's most terms, `t` the windows holding terms.
- Written positions (`L`) of `Nx.slice` and `Nx.set`, and `Nx.quantile`'s
  probabilities, add no kernel each: they are copied once to each device,
  and not at all on the host. `Nx.slice` with `L []` and `Nx.quantile [||]`
  off the host no longer raise.
- Add `nx.amd` (`Nx_amd`), kernels of `Nx_kernel.S` for AMD RDNA4 GPUs
  (`gfx1200`, `gfx1201`). A set made by `Nx.devices ~kernels:(module Nx_amd)`
  computes on the GPU without `Rune.jit`. Every kernel but `contract` and
  `attention` computes every case `Nx_kernel.S` offers, the transforms
  `c2c`, `r2c` and `c2r` included, and `map`, `reduce` and `scan` have
  nx.cpu's bits for kinds, sums and chunked scans. `contract` declines a
  scale with an integer or complex accumulator, and `attention` declines
  every call. A float contraction adds each range of its products into one
  running sum, so its bound is `Nx_kernel`'s for a single chain, with an
  error factor up to `γ(2K + 1)`, and adds `init` after the products.
- **Breaking:** `Nx.donate x` ends `x` at the call: a later use raises, where
  whether it did depended on what read the handle. A handle is for one use,
  and `add (donate x) x` raises.
- `Nx.Prim.partition` takes a `Check`, where it raised, and computes it as a
  check of one flag on one device, which the engine's `run` receives: an `Arg`
  reduction of the flags gives the flag and a position, the first false where
  one is false, and gathers give each datum's element there, passing or not.
  Eager execution computes so each check it leaves pending.
- `Nx.Prim.outputs` and its type `Nx.Prim.outputs` are public: the outs of a
  `Map` whose dtypes are known only at run time, with the reader of its
  result as a list of values.
- **Breaking:** a failed check off the host (`Nx.check`, an `Nx.Rng`
  parameter, `Nx.Prim.Check`) raises at a wait on its set from any domain,
  one failure per wait, oldest first; none is dropped. A pending check copies
  its failing elements at issue, so `Nx.donate` of checked data reuses its
  memory.
- A read of a traced value by `Nx_ragged.take`, `concat`, `unique`, `rank`
  or `to_strings` raises naming that function alone, without
  `Nx.to_bigarray:` after it. `Nx_ragged.to_strings` reads the bytes in
  place where they lie in C order on memory the host addresses, without a
  copy.
- A save (`Nx_io.save_npy`, `save_npz`, `save_safetensors`, `save_txt`,
  `encode_txt`, the image saves and encoders) raises a failed check pending
  on its value as the check raised it, where it rewrote the message to name
  the save.
- **Breaking:** `Nx.Repr.read` takes `~by`, the function the read is for,
  which its refusal of a dead or traced value names in place of
  `Nx.Repr.read`: a library names the function its user called.
- `Nx.Prim` is documented, under a warning: a rule giving operations their
  own meanings must match every one, and the set may change before 1.0.
- **Breaking:** `Nx.Prim.has_kernels` is `Nx.Devices.has_kernels`, `layouts`
  is `Nx.Repr.layouts`, and `composite` is `Nx.composite`, which tests
  itself whether its arguments lie apart; `Prim.apart` is removed.
- **Breaking:** `Nx.Prim.quiet` is removed: no interpretation asks it.
- **Breaking:** `Nx.Prim.reach` loses `Adopting`; a nested interpretation
  binds outer values as captures. A traced operation allocates a word less.
- nx.cuda's `qr` accepts an operand whose memory admits only reads where
  it reads the operand in place: C-contiguous, of at most 32 columns (16
  at `complex128`) and 1024 rows, within the 48 KiB that `nx_cuda.mli`'s
  Memory section states. It declared the operand written, and the submit
  refused it with `Invalid_argument` after the call was accepted.
- A small nx.cuda `svd` stops rotating once its own matrix converges, so
  its bits no longer depend on the other matrices of its batch.
- nx.cuda's `eigh` keeps a secular equation's root that converges on its
  last allowed iterate; it discarded it and returned NaN for the matrix.
- nx.cuda's `eigh` no longer reads eigenvectors at stale workspace
  positions when a divide and conquer leaf fails to converge: the leaf's
  NaN values rank last, by index.
- `Nx.place`, and operations over arrays placed on several devices,
  allocate 4 fewer words for each piece one device shares of another's
  memory where the host addresses both.
- `Nx_kernel`'s error bounds let a kernel library keep one running sum for
  the sums its interface names, within a single chain's bound: `γ(n - 1)`
  for a reduction, and an error factor up to `γ(2K + 1)` for a real
  contraction.
- A product over summed axes cut across devices (`Nx.contract`,
  `Nx.matmul`, `Nx.einsum`, `Nx.dot`, `Nx.tensordot`, `Nx.inner`,
  `Nx.vecdot`, `Nx.matmul_segments`, `Nx_quant.apply`,
  `Nx_quant.apply_experts`) allocates 31 fewer words a call where its
  result is closed, and 18 fewer a device where it stays a sum.
- **Breaking:** a contraction adds its `init` after summing its products,
  on every kernel library and over cut summed axes, where nx.cpu's chain
  order, nx.cuda and the first device's partial started the sum from it: a
  large `init` no longer costs the products their low bits. A donated
  `init` past 256 products sums through scratch of the result's size on
  nx.cpu (`Nx_cpu`'s contractions).
- Float sums and contractions add at most 256 terms in one chain before the
  chain's sum joins the next, on nx.cpu and nx.cuda. The bounds of
  `Nx.sum`, `contract`, `var`, `std`, `rms_norm`, `standardize` and the
  convolutions are one function of the term count on every library,
  `γ(β(n))` (`Nx_kernel`'s error bounds): a 64 × 64 float32 weight gradient
  over 16384 rows errs 7 times less on nx.cpu (2.2e-6 to 3.2e-7). Below
  325 terms the stated bound is looser than `γ(n - 1)`, as `β` carries a
  matrix unit's 5/4. Float results change in their last bits. nx.cuda holds a sum's
  partials past 256 terms in workspace, about the result's size in
  float32.
- `Nx_array.answer` loses `Held_exclusive`, and `nx_array.h` loses
  `NX_EXCLUSIVE`: a kernel that meets memory a donation is taking waits for
  the take, and refuses the operand as `Dead_buffer` if the take took it.
- Add `Nx_io.Partial`, a file read by byte ranges such as a cloud-optimised
  GeoTIFF: `decode_tiff` and `Nx_io.Tiff.window` return IFDs and a window's
  samples, or the ranges they lack.
- `Nx_io.Tiff.samples` reads unsigned samples of 1 to 32 bits but 24,
  packed as TIFF 6.0 states, into the narrowest unsigned dtype, so
  Sentinel-2's 15-bit bands since 2025 load as `uint16`.
- `Nx.attention` reads `Paged` pools cut along their key heads in place, and
  pools cut along their pages as a dense call over the keys the table names;
  both raised before.
- A set of the host and software devices (`Rig.software`) is of one
  architecture: a window several of them hold is computed on each, where the
  first computed it and copied it to the others.
- Add TIFF to `Nx_io`: `load_tiff` reads a file's IFDs, `Nx_io.Tiff.tags`
  each one's tags as `Nx_io.Tiff.value`s and `Nx_io.Tiff.samples` its
  raster, from classic TIFF or BigTIFF, strips or tiles, compressed with
  LZW or Deflate after any of TIFF's three predictors, in seven sample
  types. Any other value is refused, naming its tag. `save_tiff` writes a
  raster in strips or tiles, uncompressed or Deflate, with extra tags.
- `Nx_io.load_pytorch` and `Nx_io.load_npz` read a data descriptor whose
  sizes take 4 or 8 bytes each, whichever agrees with the central directory,
  and failed before with an error naming the descriptor on the 8-byte ones
  torch writes past 4 GiB and Java writes from 0xFFFFFFFF bytes on.
- Add `Nx.standardize ?axes ?eps ?scale ?shift`, which standardises along
  `axes` (layer normalisation): the biased variance, `eps` inside the root,
  computed at float32 for narrow floats and rounded once, the affine
  included. Its error follows the lane's spread, whatever its mean, and a
  lane of equal elements is exactly `+0.` before the affine.
- `Nx.rms_norm` takes `?scale`, applied before its one rounding, and
  normalises a lane whose squares overflow or underflow at a power-of-two
  scale, where it gave zeros or infinities.
- Add `Nx.Repr.layouts`, the layout of each of a value's arrays, a cut
  value's pieces' own, reading no byte.
- Add `nx.cuda` (`Nx_cuda`), kernels of `Nx_kernel.S` for NVIDIA `sm_89`
  GPUs. A set made by `Nx.devices ~kernels:(module Nx_cuda)` computes on
  the GPU without `Rune.jit`.
- nx.cuda's results depend on its operands' values and extents, never on
  their layouts, and its `Sum` and `Prod` reductions associate as nx.cpu's.
  `nx_cuda.mli` states each kernel's association, bound and GPU memory.
- `Nx_io.load_pytorch` reads the files `torch.save` writes without running
  their code, as an `Nx_io.Pytorch.value` whose tensors map the file;
  `Nx_io.Pytorch.tensors` names them by their state dict's keys.
- `Nx_io.load_npz` loads an entry whose stated CRC-32 is 0 unchecked, as
  writers told to compute no checksum state it, and refused it before.
- **Breaking:** a batch of keys broadcasts with a sampler's array
  parameters, as `Nx.Rng.permute`'s does with its indices, where it drew the
  batch followed by the parameters' shape, so a key per element draws each
  element from its own key. `bernoulli`, `randint`, `gamma`, `beta`,
  `von_mises`, `poisson`, `binomial`, `truncated_normal`, `dirichlet` and
  `categorical` change; keys reshaped to `[b; 1; …]` draw what they drew.
  A sampler without parameters keeps the batch, then its shape.
- `Nx_io.save_npy_concat path dt cell blocks` writes one npy file from a
  sequence of blocks joined along axis 0, holding one block at a time, so a
  file larger than memory is written from blocks that fit, mapped ones
  included.
- `Nx.Rng.permute ~n i` maps each position of `i` through a bijection of
  `[0, n)` the key selects, the swap-or-not shuffle, computed per element at
  any placement and under `Rune.jit`: the order of an epoch of `n` examples,
  read a batch at a time without holding it.
- **Breaking:** `Nx.Rng.randint ?low high` takes its bounds as arrays, one
  per element, of any integer dtype, and draws where they lie; `randint_at`
  goes. A draw is a 128-bit multiply-shift, within 2^-128 of uniform per
  value, where the int32 draw's second block left a bias up to 2^-96. An
  int32 draw keeps its value except in at most one draw in 2^31.
- **Breaking:** `Nx.Rng.fold_in_tensor` takes its indices as `int64`, so a
  count of examples past 2^31 folds into a key. An index below 2^31 gives
  the key it gave as `int32`.
- **Breaking:** `Nx_cpu` no longer promises `Wrong_dtype` or
  `Shape_mismatch` for a call that does not fit, only some refusal.
- `Nx_kernel.S`'s caller must pass a call that fits; for one that does
  not, a library answers a refusal or `Declined`, never `Done`, touches
  nothing outside its arrays, and chooses which refusal.
- **Breaking:** `Nx_kernel.S.map`, `reduce`, `scan`, `assemble` and
  `attention` take their destinations, loads, reductions, loop shape and
  pieces as `iarray`s, and `Nx_array.door` its `written` and `read`. A
  library's check of them then holds for what it reads: another domain
  can no longer swap an array in after it. An array literal still builds
  one at the call.
- `Nx_cpu.c2r`'s error bound is stated against `√2` times its operand's
  norm. Against the completed bins' norm it was false: the other axes
  transform bins 0 and n/2 before their imaginary parts drop, and round.
- A large host result dropped before the next minor collection returns then,
  instead of waiting for a major cycle over the program's live OCaml heap:
  `Nx.take` and `Talon.take` beside a 128 MiB live heap run about 2x faster.
- A placement between a GPU and host memory copies through rig's staging
  memory and locks none of it: an array uploaded many times uploads at the
  borrowed rate through `Nx_array.borrow` of it on the GPU.
- `Nx_array.create ~memory:Pinned` raises `Invalid_argument` on a device
  whose memory the host addresses, as `Rig.Buffer.create` now does.
- `Nx_kernel.S.attention` bounds `q·k` and `o`'s weighted sum normwise,
  states what a library's `ε` bounds, and may round weights to float16 or
  bfloat16, so matrix units can compute it. nx.cpu's `ε` and
  `Nx.attention`'s rounded-weight term hold exactly, not to first order.
- `Nx.fma` at `float16`, `bfloat16` and the 8- and 4-bit floats rounds its
  exact value once, as `nx.mli` states. nx.cpu rounded a `float32` fma to the
  narrow float, twice: `3 * 683 + 2^-14` in halves gave 2048, not 2050.
- `Nx.betaincinv` and `Nx.betainccinv` keep their bound at float32 and the
  narrower floats at large shapes with `p` near 1/2, where the guess's Newton
  steps divided a rounding error by a slope near 0.
- `Nx.betaincinv` and `Nx.betainccinv` stay in \[0, 1\] on a flat tail, at
  shapes far below 1 such as `a = 2.3e-17`, `b = 1.6e-17`, where the last
  correction's series could leave the interval.
- The kernel contract (`Nx_kernel`) bounds a float or complex contraction
  normwise, by `(|init| + Σ|a||b|)` times an error factor each library
  states, at most `γ(2K + 2)`, in place of a bound on each fused
  multiply-add, which hardware summing products in groups cannot keep.
  nx.cpu states its factor, `γ(K + 1)` real and `γ(2K + 2)` complex.
- A contraction cut along its summed axes starts the first window's sum
  from `init`, where it added `init` after closing: it keeps
  `Nx.contract`'s bound with `init`, and one window holding every product
  gives one device's bits.
- `Nx_kernel.map_refusal`, `reduce_refusal` and `scan_refusal` give the
  refusal a kernel library's loops answer, and why, reading the arrays in
  place through `Nx_kernel.dtypes` and `reductions`; nx and nx.cpu refuse
  through them, and `Nx_kernel.Shape.carry` gives a scan's carry's shape.
  nx.cpu's `reduce` and `scan` answer `Shape_mismatch` for an output the
  program lacks, where they raised `Invalid_argument`.
- `Nx_kernel.attention_refusal` gives the refusal a kernel library's
  `attention` answers for its program and dtypes, and why, reading the
  loads in place through an `Nx_kernel.dtypes`; nx and nx.cpu both refuse
  through it. nx.cpu now refuses a plain program over a score
  or loads of other dtypes, and a coordinate past a query of no rows,
  where it computed.
- `Nx.var` is `+∞` only where the variance passes the dtype's greatest value,
  and `Nx.std` keeps its precision at both ends of the range: `var [1e154;
  -1e154; 0.]` was `+∞` and is `6.67e307`, `var [1e308; 1e308]` was `+∞` and is
  `0`, `std [1e200; -1e200]` was `+∞`, and `std [1e-170; -1e-170]` was `0`.

- Add `Nx.moments_ranges`: the mean and variance of many ranges of rows in
  O((n + m) log n), each range shifted by its first row so a level far from
  zero keeps its digits, infinite only past the dtype's greatest value.
- Calls allocate nothing for features they do not use (`Nx.softmax` without
  `~where`, `Nx.contract`'s exactness check, creations), and comparing or
  placing values cut across devices allocates fewer words.
- nx.cpu checks SSE4.2 and POPCNT, which its x86-64 code may run, before
  it starts, and names its floor for its features where it said x86-64-v3;
  the flags it installs are `cpu/avx2_flags.sexp`.
- `Nx.positions` without `~size` raises `Invalid_argument` when the counts'
  sum passes `max_int`, where it wrapped and returned a result of the wrong
  length or failed naming a negative extent.
- `Nx.unique` on nx.cpu skips the hash for a row of the previous row's key
  and merges its threads' tables without growing them: talon's joins in
  decision-support query 5 number keys in 31% fewer instructions on 14
  threads and 28% fewer on one.
- `Nx.positions`, and so `Nx.argwhere`, `Nx.extract` and masks, runs in five
  passes where it ran ten, 0.35 to 0.6 of its instructions. With `~size`,
  counts summing past int64's range now give the first positions.
- **Breaking:** `Nx.histogram` returns exact `int64` counts; it rounded them
  into the coordinates' dtype, float16 past 2048 and bfloat16 past 256.
  Weighted sums are `Nx.weighted_histogram ~weights`, in the weights' dtype.
- **Breaking:** `Nx.contract` and `Nx.einsum` lose `?acc` and sum in the result
  dtype's carrier. `contract dt` raises for an operand not `Nx.Dtype.exact`
  into `dt`, such as floats into an integer result, which `~acc` truncated.
- `Nx.take` and `Nx.take_along_axis` on nx.cpu cost about half the
  instructions per position into byte-wide dtypes and a sixth into `bit` and
  4-bit ones, from small tables.
- `Nx_ragged.take` copies runs of one-byte rows, as text's bytes are, in a
  loop of their own: a take of 1M short texts runs 70 instructions a row where
  it ran 83. `Nx.unique` numbers keys by its hash table in about 10% fewer
  instructions.
- `Nx.Dtype.pp_value`, and so every float in a message, computes its
  digits exactly in OCaml, so floats print the same on every system. Output
  on glibc is unchanged.
- `Nx.Dtype.pp_value` raises `Invalid_argument` on a float that is not a value
  of the dtype, as `0.1` for `Float32`, where it printed digits of a nearby
  value.
- **Breaking:** `Nx_kernel.S` gains `gather_ranges`, which every kernel
  library implements, and `Nx.Prim.t` gains `Gather_ranges`: runs of an
  array packed along an axis. `Nx_ragged.take` copies each row's elements
  once through it, where it built an int64 position for every element: a
  take of 64K texts of 4 to 20 bytes allocates 1,615 words where it
  allocated 2,667. Rune compiles, differentiates and maps it as a gather at
  the positions its runs read.
- A take of rows shorter than the axis they are taken along, as a take of
  rows of two int64s, copies each row whole where it gathered element by
  element: 12 instructions a row of two int64s where it took 26.
- `Nx.attention` on nx.cpu gives `+0`, as a sum of zeros, where a row's
  weights in earlier blocks of keys underflow to zero beside a later
  block's: a negative value there left `-0` in `o`.
- **Breaking:** `Nx_ragged.unique` groups equal rows as `Nx.unique` groups
  keys, each group's first row and count with its ids, and replaces
  `Nx_ragged.ids`, which is `(Nx_ragged.unique ~size:0 r).ids`.
- A take of whole rows picks its copy once a run of rows in place of once a
  row: the 8-byte windows `Nx_ragged.unique` packs short text into take 12
  instructions a row where they took 28, and talon's H2O group-by q01 at
  1e6 rows takes 95 instructions a row where it took 111.
- `Nx.reduce_segments` and `Nx.scatter` of floats and narrow floats by
  `Max` or `Min` into few targets fold each thread's share of the updates
  into targets of its own, as integers' do, in place of sorting them by
  target: 1M float64 maxima into 100 segments take 25 instructions an
  update where they took 62. Complex numbers still sort: a NaN result keeps
  the first NaN's other part, which a fold would not.
- `Nx.reduce_segments` and `Nx.scatter` of floats, narrow floats and
  complex numbers by `Add`, over fewer slices than threads whose targets fit
  the host's largest cache, sum each slice in row order on one thread in
  place of sorting the updates by target on every thread, with the same
  bits: 1M float64 sums into 100 segments take 13 instructions an update
  where they took 49, bfloat16 15 where 80, complex128 18 where 57.
- `Nx_ragged.ids` packs rows of one length with one row of masks, and
  takes an unsigned integer's elements as their own order keys, in place
  of a gather of masks and a copy: talon's H2O group-by q01 at 1e6 rows
  takes 150 instructions a row where it took 164.
- A take of whole rows, as `Nx.take ~axis:0` of a matrix, copies each row
  in place of a call a row: rows of 8 to 64 bytes, the windows that
  `Nx_ragged.ids` and `Nx_ragged.rank` pack text into, cost a few loads and
  stores each. Talon's H2O group-by q01 at 1e6 rows takes 164 instructions
  a row where it took 229, and q10 1,365 where it took 1,559.
- `Nx.reduce_segments` and `Nx.scatter` of integers by `Add`, `Max` or
  `Min` into few targets fold each thread's share of the updates into
  targets of its own, in place of sorting them by target: 1M int64 sums
  into 100 segments take 11 instructions an update where they took 47, and
  10M 2.4 ms where they took 12.9 on fudge's 14 threads.
- `Nx_io.save_npz` saves an archive of many small arrays faster: 4096
  one-element arrays take 0.72 of the instructions.
- Add `Nx_kernel.Prog.ranges`, the program of a program's ranges over a
  box of its leaves, sound under wrap-around. nx.cpu's attention takes a
  mask's ranges over each block of a unit's rows, and skips, or reads
  without the mask, blocks of masks reading heads, captures or lengths:
  a window per head at 2048 keys takes 0.36 of the instructions.
- **Breaking:** `Nx.attention` takes `~acc`, float32 or float64 and not
  narrower than `q`, in which its scores, weights, `score` and `lse`
  compute, and accepts a float64 `q`, whose results and derivatives then
  hold float64's bound. `Nx.Prim.Attention` gains `acc`.
- `Nx.matmul_segments ids x w` multiplies each position's row of `x` by the
  matrix of `w`, `[| e; k; n |]`, its id names, zeros where the id is out of
  range, in one contraction whose rows the kernels group by id: a
  mixture of experts' float projection, with gradients in both operands.
- **Breaking:** the kernel contract's segmented contraction takes a group id
  per index, `Nx_kernel.Rows { ids; a_axis; b_axis }` and
  `Contracting { ids; groups; pair }`, where it took sorted offsets. Unsorted
  ids, and ids out of range, need no sort; ids cut with the rows they name
  are computed where they lie. nx.cpu groups the rows by counting.
- `Nx_quant.apply_experts` is one segmented contraction, with no sort and no
  gather of the rows in or out, and reads Q8_0 and Q6_K weights where they
  lie at float32, as `Nx_quant.apply` does, where it decoded them at
  float32 first. `ids` and `x` cut along the positions are computed where
  they lie, where they raised.
- **Breaking:** `Nx.attention` is one operation, `Nx.Prim.Attention`;
  nx.cpu runs it by blocks of keys and a hidden value no longer reaches
  `o`, which `Rune.jit` and rune's derivatives still make NaN.
- `Nx.unique` numbers keys in one call of the new kernel operation
  `Nx_kernel.S.unique` (`Nx.Prim.Unique`), in place of a stable sort and
  passes of random access over the keys. nx.cpu finds each key in a hash
  table, or in a direct table where the columns' spans are small, in one
  pass over the keys; `int64` and `uint64` keys are read as they are. A
  million int32 keys of 100 values take 20 instructions a row where they
  took 61, and one-word texts 48 where they took 277. `Nx_ragged.ids`
  numbers its words through it, asking for no first rows or counts.
- Add `Nx.Rng.placement`, where a key's words lie. Draw from `k` at
  `Nx.Rng.placement k`, and make a cut batch's constants of other shapes at
  `Nx.Placement.uncut (Nx.Rng.placement k)`.
- Add `Nx.Ptree.triple` and `Nx.Ptree.quad`, which walk a tuple's
  components at `0` to `3`, as a derived walk of a tuple does. Nested pairs
  put a triple's last part at `1.1`; `triple` puts it at `2`.
- **Breaking:** `Nx.softmax` and `Nx.log_softmax` take `~where`, as JAX's
  do: a lane holds the elements the mask selects; one outside it is exactly
  `0.` (`-∞`), whatever its value, and a lane holding none is all `0.`
  (`-∞`). A partial application that gives every other optional argument,
  as `Nx.softmax ~axes:[ 1 ] ~scale:1.` in a list beside `Nx.sigmoid`,
  needs its array named: `fun x -> Nx.softmax ~axes:[ 1 ] ~scale:1. x`.
- On nx.cpu, a fused map of several kinds takes fewer instructions, and
  one written over a donated operand reads it in place instead of copying
  it first. Over 32 Mi float32, `exp (x - m)` by a broadcast `m` takes
  0.94 of the instructions, `e / s` written over `e` 0.60. NaN payloads may
  differ, as `Nx_kernel.Prog` allows.
- `Nx_kernel.Prog.E.cast` into an expression's own dtype is that
  expression, so a program holds no Cast that computes nothing: a kind
  cast into its own dtype is one node, which a kernel library may run as
  its kind alone.
- `Nx.unique` without `~size`, on keys of few values, ranks the values by
  their first keys and numbers the keys from those ranks, in four passes over
  the keys where it took thirteen. Grouping a million int32 keys of 100
  values takes 57% fewer instructions and 70% fewer cache bytes, and
  talon's group-by on H2O's `id4` and `id6` about 40% fewer instructions.
- `Nx_ragged.ids` packs each row's keys into 64-bit words and numbers the
  words with `Nx.unique`, with no per-byte select and no flip: a row of at
  most 7 bytes is one word, its length folded in where lengths differ. Ids
  of short texts take half the instructions or fewer, and talon's group-by
  on H2O's `id1` and `id3` 50% and 63% fewer.
- `Nx.softmax` at float32 and float64 takes one exponential per element,
  where it took two: it stores `exp (scale x - m)`, sums it, and divides it
  in place. Values keep their bits; gradients change by rounding.
- On nx.cpu, few rows by a `[k × n]` operand sum in registers and products of
  depth one write each output once, bits unchanged: a float32 token by 4096
  values of 64 takes 0.07 of the instructions, an outer product 0.54.
- On nx.cpu, a kind whose operands all repeat one element along a row
  computes the row's value once, and Where and Fma read any such operand
  once: `Nx.where c t 0` with `t` broadcast along the last axis ran a scalar
  loop of about 24 instructions an element. A fused map holds a value of
  such operands, or a coordinate constant along a row, one element a row,
  and writes a result cast into its own dtype in place instead of copying
  it. On one thread `Nx.attention`'s causal forward at 8 x 2048 x 2048 runs
  29% fewer instructions, its causal gradient at 8 x 512 x 512 21%.
  Results keep their bits.
- A function that computes by several operations raises, where one of them
  refuses a value derived from an argument, naming the function, the
  argument and the `Nx.place` of it that resolves the refusal, where it
  named an internal operation's operand: `Nx.reduce_segments`,
  `Nx.reduce_ranges`, `Nx.map_segments`, and `Nx_quant.dequant`, `apply`,
  `apply_experts`, `take` and `quantize_q8_0`, whose weight is `w`, placed
  by `Nx_quant.place`. `Nx.composite` declares a function's arguments
  so: a call over arguments whole at one placement records nothing, and
  allocates its arguments' list and body, 20 words for `Nx.reduce_segments`.
- `Nx.scatter` with positions and updates cut along its axis computes
  `Set`, `Max` and `Min` by partials, as `Add`: each device combines the
  updates it holds, and the partial results close in tile order, `Set`
  keeping the last update in C order and `Max` and `Min` the bits of one
  device. They raised, naming the `Nx.place` that puts the updates whole.
- `Nx.reduce_segments` computes over `ids` or `x` split along the rows for
  every combine, folding each device's rows by partials; it raised for every
  combine, naming an operand the caller never made. `ids` split beside `x`
  cut along its columns move where the rows are read. With no row or no
  segment it returns the identity rows without reading `ids` or `x`.
- `Nx.reduce_ranges` with `lo` or `hi` cut over the devices that cut `x`'s
  columns raises naming `x` or the bound and the `Nx.place` that reads it
  beside the other, where it named an internal operand. The remedy may now
  move `x` off its cut of the columns, where the bound's placement named
  the bound.
- `Nx.map_segments` computes over one-axis `ids` split in windows of unequal
  extents, as five ids over two devices, each index its own group; it raised
  from an internal reshape. Ids of several axes so split raise at the call,
  naming the `Nx.place` that puts `ids` and `x` whole.
- `Nx_quant.apply_experts` computes with `x` cut where flattening its
  leading axes cannot keep the cut, along a later axis of more than one
  index or into windows of unequal extents, gathering its rows along each
  axis where they lie; it raised from `Nx.reshape`.
- `Nx_ragged.of_strings` fills its offsets and bytes in place, where it
  copied them from bigarrays the OCaml heap alone paced the collector by.
- `Nx_array.host` makes a host array of a dtype and shape, and
  `Nx_array.write`, the mirror of `Nx_array.read`, fills one under a write
  claim. `Nx_array.read`, `Nx_array.bigarray` and `Nx_array.write` take the
  Bigarray kind from the array's dtype, which fixes it, and no longer take one.
- On nx.cpu, a product of fewer columns than rows, as attention's `p · v`
  and `pᵀ · do`, writes its tiles in place, where it copied each through a
  buffer.
- On nx.cpu, a fold with no window or interior padding, as rune's
  transpose of a slice, runs as a pad at a copy's speed, where it took about
  250 instructions an element.
- Under a differentiation, `Nx.softmax` and `Nx.log_softmax` pass no
  derivative through the greatest element each lane is shifted by, whose
  terms cancel. Values keep their bits; gradients change by rounding.
- A value may lie as a sum of terms across devices: `Nx.Placement.partial`
  names a placement whose devices along some mesh axes each hold a term,
  and `Nx.Placement.closed` drops a placement's sum. `Nx.place` closes a
  sum, by a reduce-scatter onto a placement that cuts an axis over the
  summed axes, by an all-reduce elsewhere, and a read closes it too,
  `Nx.item` included. Placing or making a value at a sum puts it on the
  first device of each group and `-0` on the others.
- A product over an axis cut across devices given `~sum:true` keeps the
  devices' terms and moves nothing: `Nx.contract`, `Nx.matmul`, `Nx.dot`,
  `Nx.vdot`, `Nx.inner`, `Nx.tensordot`, `Nx.vecdot`, `Nx.einsum`,
  `Nx_quant.apply` and `Nx_quant.apply_experts`. Each term rounds into the
  result's dtype. Without it a product closes in its accumulator, as before.
- An operation linear in a sum keeps it one: `Nx.add` and `Nx.sub` with a
  sum or a whole value, which joins on each group's first device, `Nx.neg`,
  `Nx.mul` and `Nx.div` by a whole value, `Nx.where` by a whole condition,
  `Nx.cast` between floats, `Nx.sum` and float `Nx.mean` along uncut axes,
  movements, `Nx.copy` and `Nx.take`. Any other raises, naming the
  `Nx.place` that closes the sum.
- On x86-64, nx.cpu's float32 and float64 contractions in chain order run
  their tiles of 6 rows four steps of k an iteration: 1.78 instructions per
  vector FMA where they ran 2.14. On one thread a 2048³ float32 `Nx.matmul`
  runs 17% fewer instructions, attention's `[8; 2048; 64]` scores 21%.
  Results keep their bits.
- `Nx.unique` without `~size` numbers keys whose rows take at most as many
  values as there are rows, read from each column's least and greatest order
  keys, in a few passes and no sort: a million int64 keys of 100 values take
  40% fewer instructions. `Nx_ragged.ids` numbers its codes directly, with no
  sort.
- `Nx.betaincinv` and `Nx.betainccinv` take each logistic point's two
  logarithms with one `exp` and one `log1p`, where they took two of each: at
  float64 their program is 6% smaller and their gradient's 4%, which
  `Rune.jit` compiles in proportion. Results keep their bits.
- On nx.cpu, a contraction in lane order against an operand whose
  contracted axis is contiguous, as a decoded token against attention's keys
  or a weight stored `[n × k]`, takes up to 16 of that operand's rows against
  one row of the other and sums each block in registers. On one thread a
  float32 token's scores against 4096 keys of 64 take 0.07 of the
  instructions they took, its 2880-to-4096 projection 0.33, in bfloat16 0.27
  and 0.81. Results keep their bits.
- On nx.cpu, a fused map reads an operand broadcast along its rows, as
  `Nx.softmax`'s and `Nx.log_softmax`'s lane maxima and sums are, where it
  lies instead of copying it: `Nx.softmax` over 8 x 512 x 512 float32 runs
  42% fewer instructions, `Nx.log_softmax` 54%. Results keep their bits.
- `Nx.rshift` computes with integers at every width, where integers of 32
  bits or fewer went through float64: a kernel that shifts needs no float64,
  and a compiled one-token Q6_K product's kernel takes 0.53 ms where it took
  3.3 ms on an RTX 5000 Ada. Results keep their bits.
- Under `Rune.jit`, `Nx.map_segments` over ids the compiler knows are all in
  range, as `Nx.top_k`'s are, gives `f` rows with no reduction inside them, so
  a product in `f` streams its matrix. gpt-oss-20b's 12-token prefill takes
  0.40-0.48 s on an RTX 5000 Ada, from 0.82-0.89 s.
- On Windows, a bytecode program or a toplevel, such as `quill`'s or mdx's,
  loads nx's stub libraries and rig's: their calls into winpthreads, the OCaml
  runtime, `unix` and each other go through import pointers, which flexdll
  links at any distance.
- `Nx.item` allocates 21 fewer words: it fills the index in place, where it
  built lists of positions and windows and two closures on every call.
- An operation that writes its result over a donated operand allocates 5
  fewer words: the option and the array choice it built on every call.
- `Nx.betaincinv`, `Nx.betainccinv`, `Nx.gammaincinv` and `Nx.gammainccinv`
  take one Halley step at float64 where they took two, and a last step of
  fifth order: each is one incomplete beta or gamma shorter. At float64
  `Rune.jit` compiles the beta's quantile in some 40% less time and its
  gradient in 25% less. Results move by an ulp or so.
- A NaN result's sign and payload are unspecified, and it is signalling only
  where an operand is a signalling NaN (`Nx.Dtype`, Stores). Casts and kernels
  no longer promise to quiet a signalling NaN; `Nx.Dtype.of_float` still does,
  and now quiets a `float64` and `complex128` one too, as does a store of an
  OCaml float into such an array, which kept it signalling.
- A fold over a cut axis closes each piece by folding its slots one at a time,
  in C order of their indices, where one `Reduce` read all of them: a device
  holds two slots of a piece at a time, so a fully sharded step's closing fits
  RFC 0005's bound. A float result's association over the slots changes.
- `Nx_quant.apply` sums a Q6_K weight's int8 quants times their scales, and
  reads Q8_0 where it lies at a float64 input, where it decoded both first;
  float64 products decode other weights at float32. Results keep their bits.
- `Nx.rearrange` keeps the cut of a name that is an axis of its own on both
  sides, whatever its extent: `"b f -> 1 b f"` of `[1; 4]` split along `b`
  lay on the new literal axis, as its reshapes paired axes of one element
  front to back.
- `Nx.get`, `Nx.squeeze`, `Nx.unsqueeze` and `Nx.slice`'s `I` and `N` keep
  each kept axis's cut on the axis it becomes, whatever its extent, so a
  batch of one split across devices lies, sums and scans as a batch of two
  does. They went through a reshape that paired axes of one element front to
  back, and so raised, or moved a cut onto another axis.
- **Breaking:** `Nx.squeeze` and `Nx.get` of a cut axis of one element raise
  naming `Nx.place (Placement.on s) x`, as `Nx.get` along a cut axis of two
  elements does: `Nx.squeeze ~axes:[ 0 ]` and `Nx.get [ 0 ]` of `[1; 1; 4]`
  split 0 computed, moving the cut onto the remaining axis of one element.
- `Nx_array.Move.Permute` is an axis map: it may leave out axes of one
  element and add new ones, written as negative entries. It stays a view.
- `Nx_quant.dequant`, `apply` and `apply_experts` raise at the call, naming
  `Nx.place (Placement.on s) w`, where the weight lies cut along `k` inside its
  blocks or with MXFP4 scales apart from their codes; the raise came from an
  operation of the decoding.
- `Nx_quant.apply_experts` computes with its weight cut along `k`, where it
  raised: each device sums its window of every row and the sums close by
  partials, as `Nx.contract`'s do. The cut keeps whole blocks where the devices
  divide them; an MXFP4 weight read in place, by a float32, bfloat16 or float16
  input, may instead cut its codes where the devices divide `k / 2`, its scales
  whole on each device.
- **Breaking:** `Nx.reduce_ranges` with `Add`, `Max` or `Min` raises on rows
  cut across devices, naming the `Nx.place` that keeps the other cuts; eight
  rows in two tiles used to compute. `Set` computes where the rows lie.
- On a set of devices of several architectures, each window that several
  devices hold, of a result, a fold's partials or a part of its closing, is
  computed by the devices of its first holder's architecture and copied to the
  others, so replicas hold equal bits.
- `Nx_quant.apply` reads a Q8_0 weight where it lies at float32,
  bfloat16 and float16 inputs, as it reads MXFP4: it decoded the whole
  weight at float32 on every call. `Nx_quant.quantize_q8_0` stores a float
  weight as Q8_0, its bytes ggml's `quantize_row_q8_0_ref`'s outside a
  block holding a NaN, which makes its block's scale NaN.
- nx.cpu reads a scaled contraction operand whose axes make several runs
  where it lies, scaling each run of a block once: it copied the operand
  whole, scaled, on every call.
- On Linux, `Nx.fft` and `Nx.ifft` of a complex line, and `Nx.rfft` and
  `Nx.irfft` of an even one, of at least 32 MiB and past the largest cache
  keep the four-step grid in their result. They took scratch that the C
  library mapped and faulted in afresh on every call.
- `Nx.Prim.Consumer.take` takes `~piece`, the device of the operand's
  placement whose memory a result takes, so a compiler that runs an operation
  per device lends each device's memory apart. `Nx.Repr.unsafe_of_shards`
  makes a value cut across devices that owns its arrays' memory.
- `Nx.Rng.split`, `split_batch`, `fold_in` and `fold_in_tensor` of a key on
  a set without kernels, such as a GPU's outside `Rune.jit`, raise naming
  the host, where such keys are derived, and `Nx.Rng.place Nx.Host.on key`.
  `Nx.Rng`'s docs show the idiom: derive on the host, place at the call.
- `Nx.donate` of a value cut across devices lets the operation that
  consumes it write its result over each device's window where the result
  lies as the donor does, as it did for a value on one device.
  `Nx.Prim.Consumer.value` gives a consumer's operand as a value that
  owns its memory where a donation of it may write there.
- A reduction, `Nx.matmul`, `Nx.contract`, `Nx.take` or `Nx.scatter`'s
  `Add` over an axis cut across devices reduces each device's share of the
  result in pieces of at most 256 KiB of every device's partials, its own
  included, with the same bits. An `Nx.sum` whose result is whole on every
  device, with an axis of an element per window of the reduced axes,
  holds beside its operand its partials, a share of the result and one
  piece at a time, where it held twice the result; `Nx.argmax`,
  `Nx.var` and `Nx.scatter`'s `Add` hold their partials once, not twice.
- `Nx.place` onto devices and the moves of operations across devices return
  as `Rig.Buffer.submit_copy` returns, where they waited for each device's
  earlier work, and a window gathered into a device moves in one copy.
- Until a wait, a placement's copy may read the memory a value wraps
  (`Nx.Repr.of_array`), and a device lost meanwhile raises at the next use of
  what it wrote.
- `Nx_array.transfer` refuses views of one memory that share bytes off the
  host too, where a device copied them in an order that could read a written
  element, and a transfer of an array onto itself does nothing.
- `Nx.check` on another machine's device copies its result to the host at
  issue, so settling it no longer waits for the work submitted after it.
- Add `Nx.betaincinv` and `Nx.betainccinv`, the beta distribution's
  quantiles from either tail, within `4 + κ (64 (1 + |log m|) + 4)` ulps for
  shapes up to `2^20`. Rune differentiates them in the probability and in both
  shapes.
- An operation on a traced value allocates fewer words: `Nx.Prim.results`
  builds no route where its operands lie at one placement that cuts no axis,
  and `Nx.Prim.iteri` of a contraction or a transform allocates nothing.
- `Rng.beta` draws inside `(0, 1)`: a draw that rounded to `0.` or `1.` is the
  dtype's least positive value or the largest below `1.`.
- `Nx_ragged.take` costs one int64 write, one scan and one gather per value
  it copies, where it built each value's position from `Nx.positions`, an
  `arange`, an add and a second gather. Talon's joins, which take their
  string columns this way, allocate 11% fewer words.
- `Nx.place` of a value on one device onto one other device takes half the
  time it did and a quarter of the words; `Nx.place` onto several devices and
  `Nx.item` of a split value allocate a fifth less.
- An operation over several devices runs nothing on a device whose windows
  of its results are all empty, as an uneven split leaves where an axis has
  fewer elements than devices; it called the kernels there on empty arrays.
- `Nx.Prim.iteri` applies a function to an operation's operands without
  building their list, for interpreters that walk many operations.
- `Nx.softplus`'s gradient at `0.` is `0.5`, where it was `0.`.
- The second derivative of `Nx.hypot x y` and `Nx.magnitude` computed at
  float64 is right where `|x| = |y|`, where it was zero, and the tangent is
  right where both magnitudes are subnormal. The gradient at a NaN operand is
  NaN, as the forward tangent is, where it was zero. Values are unchanged
  except where both magnitudes are subnormal, where about one result in 120
  differs by one subnormal unit.
- Eager operations allocate fewer words per call: `Nx.reshape` and
  `Nx.slice` about a third of what they did, `Nx.sum`, `Nx.cumsum` and
  `Nx.take` about half, composites such as `Nx.unique` about two thirds.
- `Nx.Prim.owner` and `Nx.Prim.payload` allocate nothing.
- `Nx.Rng.with_key` takes any key, traced included, so code that draws
  without `~key` runs inside `Rune.jit` and a loop's step in a scope at a key
  the function receives. Such a scope draws only on its key's set, as `~key`
  does. `Nx.Rng.next_key` raises in a scope at a traced key or one off the
  host.
- `Nx.Rng.ptree` describes a key at every set, for signatures such as
  `Nx.Ptree.(Nx.Rng.ptree @-> returns tensor)`. A binding of
  `Nx.Ptree.v Nx.Rng.walk` had its set fixed by its first use.
- Add `Nx_io.encode_txt`, the text `save_txt` writes, as a string, so rows can
  be appended to a file opened with `Out_channel.open_gen [ Open_append; … ]`.
- `Nx.attention` states its error bound for each element of `o` and for `lse`.
- A compiled `Nx_wide.sum` of 10^6 float64 numbers makes its first call in
  1.8 s, from 2.2 s: it stores its tree's partial sums every five levels, from
  three. The association changes with them, so a sum may differ in its last
  bits, within the same bound.
- `gammaincinv` and `gammainccinv` state their error bound at the smaller
  tail `min (p, 1 - p)`, the precision they keep as `p` nears `1`.
- `#require "nx.top"` no longer loads `compiler-libs.toplevel`, which the
  toplevel already holds: loading it printed an `Invalid_argument`
  exception on OCaml 5.5. When it cannot install `Nx.pp`, `nx.top` raises
  `Failure` naming the printer, where it printed an error and loaded.
- Other packages' C compiles as nx.cpu's does by including
  `%{lib:nx.cpu:vector_flags.sexp}` and `%{lib:nx.cpu:v3_flags.sexp}`.
- **Breaking:** a value is `('v, 's, 'd) Nx.t` on the device set `'d` that
  `Nx.devices` mints over `Rig.t` devices, and `Nx.place` moves it. A set is
  a `'d Nx.Devices.t`, and `Nx.Devices.to_list` lists its devices. A value
  made from numbers is on `Nx.host`; the `_at` forms make it at a placement.
- **Breaking:** aliases take the set: `Nx.float32_t` is `'d Nx.float32_t`.
- **Breaking:** nothing changes a value. `?out`, `blit`, `set_item`,
  `set_slice`, `put`, `index_put`, `put_along_axis`, `.%{}<-` and `.${}<-`
  go: `Nx.set` and `Nx.scatter ?combine ~axis p u x` return the result.
- **Breaking:** `Nx.set idx x v`, which wrote `v` into `x`, is
  `Nx.set idx v x`, value before target, over an `index` list (`I i` for a
  position). `fill v x` is `full_like x v`.
- **Breaking:** the libraries change: `nx.core` and `nx.buffer` are
  `nx.array` (`Nx_array`, dtypes as `Nx.Dtype`), `nx.backend` is `nx.kernel`
  (`Nx_kernel.S`), and `nx.c` is `nx.cpu` (`Nx_cpu`).
- **Breaking:** `nx.effect`, `nx.zip`, `nx.pocketfft`, `nx.io.stb_image` and
  `nx.io.stb_image_write` are removed. nx depends on `rig` and `lz`,
  and needs neither zlib, pkg-config nor logs.
- **Breaking:** on x86-64, `nx.cpu` requires x86-64-v3 (AVX2, FMA, F16C and
  BMI2), and raises `Failure` when it initialises on a host without it.
- **Breaking:** dtype constructors are `Nx.Dtype`'s, no longer re-exported
  by `Nx`: `Nx.Dtype.Float32`, `Bfloat16`, `Uint8`, `Float8_e4m3fn`. The new
  `Float4_e2m1fn` and `Bit` break exhaustive matches.
- **Breaking:** element types are `int8_unsigned_elt`, `int8_signed_elt`,
  `int16_signed_elt`, `int16_unsigned_elt` and `float8_e4m3fn_elt`, and the
  dtype `float8_e4m3` is `float8_e4m3fn`.
- **Breaking:** positions are `int64`: `take` and `take_along_axis` take
  `'d Nx.int64_t`, and `argmax`, `argmin`, `sort`, `argsort`, `argwhere`,
  `nonzero` (now a list), `matrix_rank` and `lstsq`'s rank return it.
- **Breaking:** a position held in data outside its axis reads zero and
  writes nothing; `take`'s `?mode` goes.
- **Breaking:** `extract ~condition x` is `extract c x`, and `compress` goes
  for `extract` or `take`. `concatenate`'s `~axis` and `unsqueeze`'s `~axes`
  are required.
- **Breaking:** `Nx.Infix`'s `~-` is `neg`, where it was `logical_not`, and
  `&&` and `||` take booleans only. `@@` is `*@`.
- **Breaking:** the operators `<.>`, `/@`, `**@`, `@=`, `@||`, `%`, `mod`,
  `%$` and `^` go: use `dot`, `solve`, `matrix_power`, `concatenate`,
  `mod_`, `mod_s` and `logical_xor`.
- **Breaking:** draws are `Nx.Rng`'s, from `~key` or the scope's key:
  `Nx.rand`, `randn`, `randint`, `bernoulli`, `categorical`, `permutation`
  and `truncated_normal` are `Nx.Rng.uniform`, `normal` and the same names.
- **Breaking:** `Rng.randint ?low ~high shape` draws `int32` without a dtype,
  `Rng.bernoulli p` takes its probabilities as an array, and `shuffle x` is
  `take ~axis:0 (Rng.permutation (dim 0 x)) x`.
- **Breaking:** a key is `'d Nx.Rng.key`, two 32-bit Threefry-2x32 words,
  where it was an `int`. `Rng.run ~seed f` is `Rng.with_key (Rng.key seed) f`
  and `Rng.to_int` is `Rng.to_tensor`. A seed draws other numbers.
- **Breaking:** `svd`, `svdvals`, `eig`, `eigvals`, `eigh`, `eigvalsh`,
  `slogdet`, `lstsq`, `cond`, `rfft`, `irfft`, `fftfreq` and `rfftfreq` take
  their real or complex result's dtype first, where some returned `float64`.
- **Breaking:** `norm` is `vector_norm` and `matrix_norm`.
- **Breaking:** `lstsq ?rcond` is `?rtol`, `matrix_rank` keeps `?rtol` alone,
  dropping `?tol` and `?hermitian`, and `cond ?p` drops `Fro` and the
  negative norms.
- **Breaking:** options are variants: `cholesky ?upper`, `eigh ?uplo` and
  `eigvalsh ?uplo` are `?triangle:(Lower | Upper)`, `qr ?mode` and
  `svd ?full_matrices` are `?factors:(Reduced | Complete)`, and `fft_norm`
  is a variant.
- **Breaking:** `fft ?axis ?n` is `fft ?axes ?s`, and `fft2`, `fftn`,
  `ifft2`, `ifftn`, `rfft2`, `rfftn`, `irfft2` and `irfftn` are `fft`,
  `ifft`, `rfft` and `irfft` over `~axes`.
- **Breaking:** `einsum "ij,jk->ik" [| a; b |]` is
  `einsum (Nx.Pattern.v "i j, j k -> i k | j") [ a; b ]`, naming summed
  axes after `|`.
- **Breaking:** `multi_dot` takes a list, and `meshgrid` a list with a
  required `~indexing:(`Xy | `Ij)`.
- **Breaking:** `erf`, `sigmoid`, `softmax`, `log_softmax`, `var`, `std` and
  `lerp` take float values only.
- **Breaking:** `of_bigarray` copies its bigarray, which it shared;
  `Nx.Repr.of_array Nx.Host.v (Nx_array.of_bigarray dt b)` reads it in place.
  `to_bigarray` takes the kind, and `map_item` returns a host value.
- **Breaking:** `Nx_io` reads named arrays as `Nx_io.Archive.t`, one array as
  `Nx.packed`: `packed`, `archive`, `to_typed`, `packed_dtype` and
  `packed_shape` are `Nx.packed`, `Nx.unpack` and `Archive.find` or `tensor`.
- **Breaking:** `Nx_io` reads and writes PNG and JPEG images only:
  `save_image` is `save_png` and `save_jpeg`, for `[| h; w; c |]` images, and
  `load_image` keeps the file's channels, without `?grayscale`.
- **Breaking:** saves drop `?overwrite` and replace their path atomically.
  `load_npz_entry` goes. `load_txt` takes the dtype before the path and drops
  `?max_rows`; `save_txt` takes `?sep` alone. In place of `~append:true`,
  write `encode_txt`'s text to a file opened with `Open_append`.
- **Breaking:** removed, with their replacements:
  - `dims`, `size`: `shape`, `numel`. `itemsize`:
    `Nx.Dtype.bits (Nx.dtype x)`, in bits. `data`, `strides`, `stride`,
    `offset`, `is_c_contiguous`, `contiguous`, `to_buffer` and `of_buffer`:
    `Nx.Repr` over `Nx_array.t`, and `copy`.
  - `empty`, `empty_like`, `identity`: `zeros`, `zeros_like`, `eye`.
  - `expand`, `expand_dims`, `unsqueeze_axis`, `squeeze_axis`, `ravel`,
    `unflatten`, `shrink`, `broadcasted`, `astype`: `broadcast_to`,
    `unsqueeze`, `squeeze`, `flatten`, `reshape`, `slice`,
    `broadcast_arrays`, `cast`.
  - `vstack`, `hstack`, `dstack`, `array_split`: `concatenate`, `stack`,
    `split`, `split_at`.
  - `cmplt`, `cmpne`, `cmpeq`, `cmpgt`, `cmple`, `cmpge`, `clip`, `invert`:
    `less`, `not_equal`, `equal`, `greater`, `less_equal`, `greater_equal`,
    `clamp`, `bitwise_not`.
  - `radd_s`, `rmul_s`, `rmaximum_s`, `rminimum_s`: `add_s`, `mul_s`,
    `maximum_s`, `minimum_s`. `rmod_s s x`: `mod_ (scalar_like x s) x`.
    `lerp_scalar_weight`: `lerp` of a `scalar_like`.
  - `relu`: `Kaun.Fn.relu`, or `maximum_s x 0.`. `standardize`: `mean`,
    `var` and `rsqrt`. `convolve`: `correlate` with a `flip`ped kernel,
    `conjugate`d for complex values.
    `maximum_filter`, `minimum_filter`, `uniform_filter`: `sliding_window`
    with `max`, `min` or `mean`. `tensorsolve`, `tensorinv`: `reshape` with
    `solve` or `inv`.
  - `map`, `iter`, `fold`, `iter_item`, `fold_item`: `to_array`.
  - `pp_data`, `print_data`, `data_to_string`, `format_to_string`,
    `print_with_formatter`, `dtype_to_string`, `shape_to_string`: `pp`,
    `print`, `to_string`, `pp_dtype`, `pp_shape`, `Nx.Dtype.name`.

- An operation computes where its operands lie and returns once its work is
  submitted; operands that do not lie together raise, naming the `Nx.place`
  to write. `Nx.sync`, a read and a `place` onto `Nx.Host` wait.
- Without `?kernels`, a set of GPU devices computes only under `Rune.jit`.
- Placements cut values across devices: `Nx.Placement.on`, `device`,
  `split ~axis` and `mesh` over an `Nx.Mesh`. An operation moves bytes
  between devices only for a fold over a cut axis: its partial results and
  the parts of the result they close into.
- `Nx.donate x` gives `x` up to the one operation that reads it, which may
  write its result into `x`'s memory.
- Add `Nx.Ptree`, structures of arrays described by their `walk`: map, fold,
  place, cast and flatten a model's parameters or an optimiser's state.
- Add `Nx.check`, which raises the caller's exception where a condition on
  data fails, and `Nx.associative_scan`, which scans a structure.
- Add the `float4_e2m1fn` and `bit` dtypes, and `Nx.bitcast` between widths.
- Add the `T` and `D` indices, positions held in data.
- Add `Nx.contract` and `Nx.rearrange` over `Nx.Pattern`, `Nx.conv` and
  `conv_transpose`, and `Nx.attention` over dense or paged keys and values.
- Add special functions: `erfc`, `erfinv`, `ndtr`, `log_ndtr`, `ndtri`,
  `lgamma`, `digamma`, `lbeta`, `gammainc` and `gammaincc` with their
  logarithms and inverses, `betainc` and `betaincc` with their logarithms.
- Add `i0e`, `i1e`, `expm1`, `log1p`, `fma`, `softplus`, `rms_norm`,
  `logcumsumexp` and `ewma`.
- Add complex parts: `real`, `imag`, `magnitude`, `angle` and `complex`.
- Add `lu` and `solve_triangular`; `dct`, `idct`, `dst`, `idst`, `stft`,
  `istft` and `hann`.
- Add `top_k`, `lexsort`, `searchsorted`, `unique`, `quantile`, `histogram`,
  `positions`, `count` and `order_key`; and `reduce_segments`,
  `reduce_ranges`, `map_segments` and `sliding_window`.
- Add `Nx.Rng` samplers `exponential`, `gumbel`, `gamma`, `beta`,
  `von_mises`, `poisson`, `binomial` and `dirichlet`; `split_batch`,
  `fold_in_tensor`, `Rng.walk` and `Rng.refusing`.
- `Nx_io` maps the files it loads where the system can, and adds
  `load_gguf` (`Nx_io.Gguf`), `encode_png`, `Archive.float`, and
  `Archive.of_value` and `to_value`, which save and read back a structure.
- `Nx_io` loads a PNG whose image data has bytes after its zlib stream, which
  the PNG specification says to ignore, and its decode errors give the failing
  byte's offset and the format's message.
- Add `nx.quant`: weights in GGUF's Q8_0, Q4_K and Q6_K block formats and in
  MXFP4, with `Nx_quant.dequant`, `apply`, `apply_experts` and `take`.
- Add `nx.ragged` (`Nx_ragged`), rows of varying lengths as int64 offsets
  over an array of values, and `nx.wide` (`Nx_wide`), double-word numbers
  of 106 significand bits at float64.
- An integer `Nx.mean` is the exact mean truncated toward zero, so it never
  wraps. It divided a sum that wraps in the dtype.
- An error names the function the user called and the operands as
  `dtype shape on set`, as in
  `Nx.add: shapes [2; 3] and [4] do not broadcast`.

### Kaun

- The GPT-2 example's `train.exe` trains on a text file, `--corpus`, which brot
  tokenizes once, with `--tokenizer` or GPT-2's, into a token file, `--tokens`
  (a `tokens.json` grid before), and reads each step's `--batch-size` windows
  of `--seq-len` tokens from it. `--checkpoint` saves and resumes a run, its
  position in the corpus included; `--config` gives `--model`'s shape;
  `--resident`, `--profile` and `--loss-first` time the steps. `--metrics-out`
  and `--save-weights` are gone.
- The Llama example's `finetune.exe --merged DIR` writes each file it copies
  beside its name and renames it into place, so a failed copy leaves no torn
  `tokenizer.json`. It wrote over the file in place.
- `Kaun_hf.Peft.save` keeps the new `adapter_config.json` when its rename is
  refused, and the `Failure` names it, where it removed it.
- `Lora.make`, `Lora.place` and `Kaun_hf.Peft.to_adapters` lay the factors of
  a matrix that devices cut along both of its axes, each as the matrix along
  the axis it shares, where they raised.
- `Kaun_hf.Peft.save`, when it can write neither the factors nor the old config
  back, raises a `Failure` naming both; it raised the first alone.
- `Kaun_hf.Peft.merge_files` refuses, before it writes, two files whose names
  differ only in ASCII case, which a case-insensitive file system writes to one.
- The Llama example's `finetune.exe --merged DIR` copies the checkpoint's
  `tokenizer.json` into `DIR`, so that `--dir DIR` reads the merged checkpoint.
- Add `Kaun_hf.rope_parameters`, the rotary schedule of a transformers
  `config.json` in either of its layouts, read as transformers 5 reads it.
- `Llama.config_of_json` in the Llama example reads it: it read the schedule of
  a file written by transformers 5 as the standard one at theta 10000.
- The Llama example fine-tunes with low-rank adapters (`finetune.exe`), from
  the Hub or a directory (`--dir`): training, resuming, PEFT files, merging.
  A guide page, `doc/06-lora.md`, follows the same steps.
- Add `Kaun_hf.Peft.merge_files`, which checks a checkpoint's files against
  the adapters before it writes any, then merges them file by file.
- Add `Kaun_hf.Peft.with_base`, the entries a model is built from when a PEFT
  directory stores base parameters, as a tied model's head.
- Add `Kaun_hf.local_safetensors_files`, the files of a checkpoint on disk.
- `Kaun_hf.Peft.of_adapters` takes a record in place of `~scale` and keeps all
  but its factors, so a directory written after training keeps its base,
  revision and dropout. `Kaun_hf.Peft.empty` makes a record.
- Add `Kaun_hf.Peft`, which reads and writes PEFT directories of low-rank
  adapters (`load`, `save`), lays them on a model (`to_adapters`) and merges
  them into a checkpoint's entry (`merge`). It refuses a variant, as DoRA.
- Add `Kaun_hf.safetensors_files`, the names of the files that hold a
  repository's weights, so a program can rewrite a checkpoint shard by shard.
- `Kaun_hf.load_safetensors` refuses an index whose shard is not a plain file
  name. A shard named with a `..` component was fetched to a path outside the
  cache, and one with a separator could share its cache path with another.
- Add `Lora.place`, which lays an adapter for a matrix as `Lora.make` lays
  one, so factors read from a file enter a model on devices.
- Add `Kaun.Lora`, low-rank adapters of a model's matrices. `Lora.make` makes
  them, `Lora.adapted` gives the model whose `Linear.apply` and
  `Embedding.apply` add each adapter's part, and `Lora.merged` merges them.
- The Llama example exports `Llama.block`, the function `Llama.cached` folds
  over the blocks, so a training step can write the fold itself and stage each
  block, as under `Rune.remat`.
- `Kaun_datasets.cifar10` reads its batches from the downloaded archive in
  the process and needs no `tar`. On Windows the system's `tar.exe` ran ahead
  of `PATH`'s, and a GNU tar took the archive's `C:` for a remote host. Each
  load checks the archive's gzip checksum, so a corrupt archive fails every
  load, where a partial extraction was taken for data.
- `Kaun_hf` and `Kaun_datasets` run the first `curl` of `PATH`, where on
  Windows the system's own `curl.exe` ran ahead of it. With `PATH` unset no
  curl is found, where Linux and macOS fell back to `/bin` and `/usr/bin`.
- `Kaun_hf` raises `Failure` naming the URL for a file in the cache path's
  directories, not `Sys_error` or `Unix_error`.
- `Kaun_datasets` raises `Failure` naming the URL when curl cannot be run
  for a reason other than its absence, or the download's file cannot be
  made, where `Unix_error` escaped. Decompressing keeps a file another
  process completed meanwhile when the rename fails, as Windows's does while
  that process holds the file open, where `Unix_error` escaped.
- `Kaun_hf` raises `Failure` naming the URL when curl cannot be run, as for
  a repo id, revision, file or URL holding a NUL, or a `curl` on `PATH`
  that cannot be executed, and when a download cannot be renamed into
  place: it raised `Unix_error` or `Sys_error`.
- `Kaun_datasets` downloads to a file beside the cache path and renames it
  once complete: a download killed midway left a partial file that every
  later load took for the dataset and failed on.
- `Kaun.Attention.cached` attends under a `Cache_index.select` index: it
  raised on any selection. `Attention.attend` takes dense keys of a row per
  query, `batch * n` rows, which `Attention.Cache.extend` returns under a
  selection.
- `Kaun_datasets` runs curl with `-q` first, so its downloads read no
  `~/.curlrc`: an `-o` there wrote the file elsewhere and the load failed.
  A proxy or CA bundle set there no longer applies; set `https_proxy` or
  `CURL_CA_BUNDLE` instead.
- `Kaun.Batch_norm.apply` takes running statistics of their own float
  dtype, independent of the parameters' and the input's, so a
  half-precision model can keep float32 statistics, as `Batch_norm.Stats`
  advised and the type forbade: a half-precision moving average stalls up to
  5% (float16) or 39% (bfloat16) short of its target. Training casts the
  batch statistics to the statistics' dtype; eval casts the statistics once
  to the dtype it computes in.
- `Kaun_hf` runs curl with `-q` first, so it reads no `~/.curlrc`: an
  option there, such as `--location-trusted`, sent the token on to the
  hosts the Hub redirects to.
- `Kaun_hf.download_file` gives curl the token on its standard input
  (`-H @-`), never on its command line, where every user of the machine
  could read it in `/proc` while a download ran. A token holding a CR, an
  LF or a NUL, which would end its header, or longer than 1001 bytes,
  raises `Invalid_argument`. Sending a token needs curl 7.55 or later.
- `Kaun.Fn.keep_top_k` keeps the row's maximum at `~k:Int64.min_int`, as
  at any `k <= 1`. It subtracted 1 from `k` before clamping, which wrapped
  to the top and kept every entry.
- `Kaun.Batch_norm.apply` refuses a training batch with no element. Its
  statistics were NaN, and the running statistics became NaN with no
  error.
- `Kaun.Batch_norm.apply` refuses a NaN `momentum` or `eps`, and
  `Kaun.Rope.make`, `llama3` and `yarn` a NaN argument, as they refuse one
  out of range. A NaN momentum made every running statistic NaN without an
  error, and a NaN `theta` at `head_dim` 2 gave a frequency of 1.
- `Kaun.Init.uniform`, `normal` and `variance_scaling` refuse a scale or
  standard deviation that is NaN or infinite, which drew NaN weights.
- `Kaun.Attention.attend ~dropout` computes one `Nx.attention`, keeping the
  pairs its mask keeps, where it computed two, over the kept pairs and, for
  their share of the softmax, over the dropped ones. Results' bits change.
- `Kaun.Attention.attend` takes `?dropout` and `?key`, dropping the
  attention weights without an array of them, and `?bias`, added to the
  scores in the accumulator. `Kaun.Dropout.apply` refuses keys whose batch
  would widen `x`, and `Kaun.Dropout.mask` is the mask it keeps by.
- **Breaking:** the gpt2 and llama examples compile by default, on the
  devices their flags name as `Rig_gpus.open_all` reads them, `cpu` by
  default, and take `--eager` to compute eagerly. gpt2's `main.exe` and
  llama's `validate.exe` take `--device D` in place of `--jit DEVICE`, and
  llama's `main.exe` compiles on the host when `--devices` names none.
- Add `Kaun_hf.download_url ~sha256 url`, which downloads the file at a
  pinned URL into raven's cache, under `$RAVEN_CACHE_ROOT/sha256/<digest>/`
  (else `$XDG_CACHE_HOME/raven/sha256/`), and keeps it only if its SHA-256
  digest is `sha256`. The digest is computed as the file is written, and a
  cached file is returned without being read. A checkpoint its publisher
  names by digest, such as Whisper's on openaipublic, is fetched by name.
- `Attention.attend` takes dense keys and values whose rows divide the
  queries' batch: row `r` serves `batch / rows` consecutive lanes, as a
  key-value head serves a group of query heads, and each lane's result is
  the one it has over a copy of its row. The beams or samples of one input
  share its keys with no copy: a row's lanes attend as one lane holding all
  their queries, so each key is read once for them all. Such a call takes
  no mask and no lengths, which would tell its lanes apart.
- **Breaking:** `Linear`'s weight is `[outputs; inputs]`, the layout of
  PyTorch's and MLX's `Linear` and of the checkpoint files, where it was
  `[inputs; outputs]`: `Linear.apply p x` is `x @ p.wᵀ + p.b`, one
  `Nx.contract` that reads `p.w` where it lies, and `Linear.make` draws the
  weight at `[outputs; inputs]`, so a layer made from a given key holds
  other values. The examples' Llama and gpt-oss loaders take each
  projection as the file stores it, with no transpose; GPT-2's file stores
  `Conv1D` weights `[inputs; outputs]`, so its loader now transposes them,
  a view. gpt-oss keeps its head copy in `[inputs; outputs]` memory, seen
  through a transpose, until that layout's matrix-vector kernel is timed
  against the file's.
  Migration: a layer built by hand from an `[inputs; outputs]` matrix `w`
  is `{ Linear.w = Nx.matrix_transpose w; b }`, and one built from a file's
  `[outputs; inputs]` weight drops its `Nx.matrix_transpose`. A layer's
  outputs are `Nx.dim 0 p.w` and its inputs `Nx.dim 1 p.w`. A placement or
  `Nx.split` along a layer's outputs moves from axis 1 to axis 0 (a column
  projection's cut), and one along its inputs from axis 0 to axis 1 (a row
  projection's). A checkpoint saved before holds each weight `[inputs;
  outputs]`: `Nx_io.Archive.to_value` refuses it, naming the shape, but a
  square weight reads without error, transposed. Transpose each `w` of an
  old checkpoint once and save it again, and so each optimizer moment of a
  `w` saved beside it (`mu.….w`, `nu.….w` of `Vega.adam_ptree`), whose
  square ones would otherwise pair silently with the wrong weights.
- `Cache_index.resolve` computes an index's addressing, the slots its
  tokens store at and its `pages`, once: a model whose layers run as
  separate compiled programs passes the resolved index to each, and no
  layer recomputes it. The gpt-oss example resolves once a call.
- `Attention.apply`, `attend` and `scaled_dot_product_attention` take
  `?lengths`, each lane's number of real tokens, passed to `Nx.attention`.
  Unlike a mask of padded keys, a NaN past a length never reaches a real
  token under `Rune.jit`, and compiled attention need not compute there.
- **Breaking:** `Layer_norm.t` and `Batch_norm.t` hold `beta : 'a option`,
  and `Layer_norm.make`, `Layer_norm.init` and `Batch_norm.init` take
  `?shift`, as `Linear` takes `?bias`. A norm made with `~shift:false` has
  no shift parameter to train, decay or save, and a checkpoint loads only
  into a norm of its own shift.
- `Fn.elu`, the exponential linear unit. Its derivative is `alpha` at `0`
  and finite for large inputs, where `exp x` overflows.
- **Breaking:** `Batch_norm.apply` normalizes the last axis and loses
  `?axis`, as `Layer_norm` and `Rms_norm` do. `Kaun_datasets.mnist` and
  `cifar10` lose `?data_format` and give images channels last,
  `[N; 28; 28; 1]` and `[N; 32; 32; 3]`, the layout `Conv` takes.
- **Breaking:** `Pool.max` and `Pool.avg` pool over any number of spatial
  axes, channels last, with `(lo, hi)` padding pairs; they replace
  `max_pool2d` and `avg_pool2d`, which pooled the last two axes unpadded.
  `max` pads with the dtype's least value; `avg` counts the padding.
- `Conv_transpose`, the transposed convolution layer over
  `Nx.conv_transpose`, channels last, `w` `[in; k…; out]`. PyTorch's
  `output_padding a` beside padding `p` is the pair `(p, p - a)`.
- **Breaking:** `Conv` convolves over any number of spatial axes through
  `Nx.conv`, channels last: `w` is `[o; k…; c / groups]`, `kernel_size` an
  array, and `apply` takes `?stride`, `?padding` as `(lo, hi)` pairs,
  `?dilation` and `?groups`, where it was 2-D NCHW with `` `Same ``/`` `Valid ``.
  `make` takes `?groups` and counts fans per group. The bias joins the sum
  before its one rounding. `` `Same `` split its padding by the input's
  extent, so a model ported with PyTorch's fixed pads was wrong at even
  extents under a stride; `Nx.ceil_padding` computes that split for
  models trained with it.
- The examples and benches, and munin's MNIST example, take rig's device
  names (`Rig_gpus.open_`): a `--jit` or `--device` flag takes one name,
  where a comma-separated list opened its first device that opened, and a
  `--devices` flag a comma-separated list of names.
- The gpt-oss example computes its attention's query, key and value in one
  product, `Gpt_oss.attn`'s `qkv`, which `Gpt_oss.of_hf` joins grouped by
  key-value head: on an RTX 5000 Ada gpt-oss-20b's 12-token prefill takes
  3-4% less and a Q8_0 64-token prefill 7.5% less.
- `Linear.apply` rounds `x · w + b` once, the bias added to the products'
  sum in the accumulator, where at bfloat16 and float16 it rounded the
  product and then the sum. float32 and float64 results keep their bits.
- **Breaking:** `Attention.Cache.extend` returns an `Nx.kv`, read in place
  through the new `Cache_index.pages` over a table, and `Attention.attend`
  takes one. `Cache_index.store` is `extend`'s write alone.
- **Breaking:** a hole (an unallocated column) and a draft token stored at
  `-1` take no weight where they were zero keys, and `Cache_index.mask` hides
  them. Under a draft, `Cache_index.extend` reads the draft's slots.
- A gradient through `Attention.cached` over a table is slower: 2.69 to 3.01
  ms a compiled step at 4 lanes of 256 tokens, 8 heads of 64, RTX 5000 Ada.
  `Cache_index.whole` keeps dense attention.
- **Breaking:** `Layer_norm.apply` is `Nx.standardize` and `Rms_norm.apply`
  is `Nx.rms_norm`, their affine applied before the one rounding to the
  input's dtype. Results change at every dtype; a constant vector now maps
  to `beta` whatever its float32 mean, and a NaN `eps` raises.
  `Batch_norm.apply` trains through `Nx.standardize` over the batch's axes,
  and its eval mode applies `gamma` and `beta` before its one rounding at a
  narrow dtype.
- `Kaun.Cache_index.window`'s size is a tensor of the index: windows of any
  size share one compiled program, so gpt-oss's cold first call takes 0.87 s
  against 1.25 s on an RTX 5000 Ada. Full layers, `window max_int`, pay a
  comparison per key: prefill +1.6% at 16,384 tokens (about +5% estimated at
  131,072), +3% words per step. `Rune.vmap` refuses a windowed index.
- **Breaking:** `Data.batches` and `batches2` cut in order and lose
  `?shuffle`, which drew each traversal's order from the ambient scope and so
  resumed only by replaying every draw before it. Take the examples in an
  order from `Nx.Rng.permutation` first, as `Data`'s preamble shows.
- `Cache_index.visible` reads each key's column from the attention's pair,
  so a compiled attention skips the tiles a cache's causal mask hides: an
  8-head, 4096-token prefill's attention takes 278 us on an RTX 5000 Ada,
  down from 647.
- `kaun` no longer links `nx.io`: a program that uses `Nx_io` names `nx.io` in
  its own libraries.
- **Breaking:** `Kaun.Attention`'s attention is `Nx.attention`, one
  operation whose nx.cpu kernel stores no score matrix. The `?mask` of
  `scaled_dot_product_attention`, `attend` and `apply` is `Nx.attention`'s,
  Nx code over a pair's coordinates: `Nx.causal`; an `[n; m]` array `b` is
  `fun _ -> b`, and a `[batch; n; m]` one, `Cache_index.mask`'s included,
  `fun _ -> Nx.reshape [| batch; 1; n; m |] b`, as masks align on the right;
  `causal_mask` is removed. It computes in float64 for float64 inputs and in
  float32 otherwise; the float8 and float4 formats, and `q` and `k` cut
  along their features, raise. Sinks scale the result by
  `sigmoid (lse - sink)`.
- `Kaun.Cache_index.visible` is `Cache_index.mask` as `Nx.attention`'s mask.
  `Attention.cached` attends under it, and outside drafts and selections
  stores no `[batch; seq; context]` mask.

- `Kaun.Attention.scaled_dot_product_attention` under a mask without sinks
  takes `Nx.softmax ~where`, with no derivative through each query's
  greatest score: its gradient takes 3-7.5% fewer instructions, its forward
  1-4% more. A query whose visible scores are all `-∞` is NaN on its
  visible keys, where it was all `0.`; a row holding a NaN has masked
  weights `0.`, where they were NaN, as unmasked `Nx.softmax` and JAX give.
- `Kaun.Linear.apply`, `Kaun.Attention.apply`, `Kaun.Attention.cached` and
  `Kaun.Attention.merge` take `~sum`: a row-parallel output projection
  keeps the devices' terms, and the caller closes them once after the
  residual add.
- `Kaun.Dropout.apply` of a sum (`Nx.Placement.partial`) keeps it, its
  mask drawn whole on each device.
- Kaun's argument errors write each float as the shortest decimal that reads
  back, the same text on every system: `got -1000000` where they wrote
  `got -1e+06`, or `-1e+006` under Windows.
- The gpt-oss example packs its attention projections and untied head as
  Q8_0 when asked (`Gpt_oss.of_hf ~pack:Q8_0`, `main.exe --q8_0`), as GGUF
  files of the model do: 53% of bfloat16's bytes, about twice its logit
  error. A projection is a `Gpt_oss.projection`, a block's attention a
  `Gpt_oss.attn`.
- The Llama example reads GGUF checkpoints (`Llama.of_gguf`,
  `Llama.config_of_gguf`, `main.exe --gguf`), decoding Q8_0, Q4_K and Q6_K
  weights with `Nx_quant.dequant`. `validate.exe` matches TinyLlama's Q8_0,
  Q6_K and Q4_K_M files to the reference's logits at float32's tolerance.
- The Llama example's `main.exe` decodes the prompt with its continuation:
  with a SentencePiece tokenizer the continuation lost its first space.
- A compiled step whose key-value pools are donated, or carried by a loop,
  stores each call's tokens alone into a pool of 8 bits or more per element
  (`Cache_index.extend`): up to 16 tokens a call rewrote the whole pool.
- The gradients of `Fn.softplus` and `Loss.sigmoid_bce` at `0.` are `0.5`
  and `0.5 - y`, where they were `-0.5` and `-y`: both now compute through
  `Nx.softplus`. `Loss.sigmoid_bce` keeps its precision where the loss is
  small: at a logit of 14 and a target of 1 it was 0.35% off at float32.
- **Breaking:** layers carry their arrays' device set, as `('a, 'd) Linear.t`.
  Drawn layers' `init` and `make` take `~key` and place the parameters where
  the key lies; `Init.t` draws from a key.
- **Breaking:** `Layer_norm`, `Rms_norm` and `Batch_norm.init`,
  `Attention.Cache.make` and `Attention.causal_mask` take the placement of
  the arrays they make.
- **Breaking:** `Rope.t` and `Cache_index.t` take their set, are built on the
  host, and move whole onto a model's devices with `Rope.place` and
  `Cache_index.place`. `Cache_index.ptree` is `Cache_index.walk`.
- **Breaking:** `Fn.gelu_approx`, `silu` and `softplus` take float tensors
  only, as the `Nx.exp` they compute with does.
- **Breaking:** `Kaun_datasets` loaders and `Metric.confusion_matrix` return
  host values; `Data`'s shuffle permutes where the data lies, and
  `Dropout.apply`'s `?key` is a key at the input's set.
- `Kaun_datasets` decompresses in bounded memory and removes a partial file
  when decompression fails.
- `Kaun_datasets` creates its cache directory under an absolute Windows path
  such as `C:\Users\…`; loaders raised `Unix_error (EINVAL, "mkdir", ".\C:")`.
- `Kaun_datasets.cifar10` raises `Failure` naming the file when a batch does
  not hold 10,000 entries. A longer batch wrote past its arrays, and a shorter
  one returned uninitialised bytes.
- `Kaun_hf.download_file` writes a download through the descriptor that created
  its temporary file. curl reopened it by name, so a link put there meanwhile
  redirected the write, and a umask without the owner's write bit failed it.
- **Breaking:** `Fn.gelu` takes and returns float tensors only, as `Nx.erf`
  does.
- **Breaking:** `Fn.sigmoid`, `Fn.tanh`, `Fn.softmax` and `Fn.log_softmax` are
  removed: use `Nx.sigmoid`, `Nx.tanh`, `Nx.softmax` and `Nx.log_softmax`, whose
  `~axes:[ a ]` is the old `~axis:a`.
- **Breaking:** `Kaun.Checkpoint` is removed. A model's structure saves and
  reads it back through `Nx_io.Archive.of_value` and `to_value`, sections are
  `Nx.Ptree.field`s joined with `Archive.union`, and an importer reads entries
  with `Archive.float` and `tensor`. Reading back now refuses an entry under
  the structure's fields that the value does not name.
- **Breaking:** `Kaun_hf.load_checkpoint` is `Kaun_hf.load_safetensors`, which
  returns an `Nx_io.Archive.t`; `kaun.hf` no longer depends on `kaun`.
- The `kaun` library depends on nx alone, no longer on rune: add rune to your
  project to differentiate. `Batch_norm.apply` no longer detaches the running
  statistics; `Rune.value_and_grad_aux` returns them undifferentiated.
- Add `Cache_index.draft ~slots ~sees` to verify a tree of draft tokens in one
  call: each stores at a chosen slot and sees the cache and the draft tokens
  `sees` names. A kept path's slots go in the next call's table.
- Add `Cache_index.packed ~seq lens` for several sequences per lane: positions
  restart at each sequence and a token sees only its own.
- **Breaking:** `Rope` schedules hold the cosines and sines of every position
  below a context, and `Rope.apply` reads the rows at its positions. The
  constructors take `~context`; `Rope.context` returns it. Compiled attention
  no longer computes sines and cosines, and long positions turn by their angle
  rounded once instead of a float32 product.
- **Breaking:** `Embedding.apply`'s ids, the labels of
  `Loss.softmax_cross_entropy_sparse`, `Metric` and `Kaun_datasets`,
  `Rope.apply`'s positions, `Fn.keep_top_k`'s `k` and every tensor of
  `Cache_index` are `int64`, nx's index type, so `Nx.argmax` and `Nx.top_k`
  feed them without a cast. Widen brot's `int32` token ids once with
  `Nx.cast Nx.int64`.
- `Kaun_datasets` downloads and extracts on Windows. It found curl and ran
  curl and tar through the shell with `command -v`, which `cmd.exe` lacks; it
  now runs them directly. `Kaun_datasets` and `Kaun_hf` find the cache under
  `USERPROFILE` when `HOME` is unset, where they raised `Not_found`.
- The gpt-oss example's `main.exe` and `validate.exe` take `--devices` in place
  of `--jit` and run expert-parallel over several devices
  (`Gpt_oss.expert_parallel`): each device holds an equal share of the
  experts, the rest a copy on each. `Layer_loop.cached` and `greedy` take
  `~devices`, a list.
- The Llama example's `--devices` (a device, a CPU count or a comma-separated
  list) replaces `--jit` and compiles the decode step tensor-parallel over
  several devices: projections split into and out of the heads, caches on
  their kv-heads, the rest a copy on each device.
- **Breaking:** `Embedding.apply` returns a row of zeros for an id outside
  `[0, vocab)`, and `Loss.softmax_cross_entropy_sparse` takes zero loss for a
  label outside the classes (still counted by `` `Mean ``), eagerly as under
  `Rune.jit`, following `Nx.take`. Both used to raise `Invalid_argument`
  eagerly.
- The GPT-2, Llama and gpt-oss examples' structures (`Params`, and gpt-oss's
  `Block` and `Moe`) are one `walk` each; their `Cache` modules and
  `Gpt_oss.map`, `ptree` and `block_ptree` go. `generate` takes one `?device`,
  for which the step compiles and on which the caches are placed.
- **Breaking:** a layer's structure, and `Attention.Cache`'s, is its one `walk`,
  which walks an `Nx.Ptree.Walk` cursor. `Kaun.ptree` is `Nx.Ptree.instantiate`
  and `Attention.Cache.List` is `Nx.Ptree.list`.
- **Breaking:** a layer's `map`, `map2`, `iter`, `fold`, `fold2` and `names` are
  `Nx.Ptree.Payload.map`, `map2` and `fold` over `(module L)`, whose functions
  take each payload's path, or `Nx.Ptree.map`, `map2`, `fold` and `cast` for
  tensors.
- **Breaking:** `Checkpoint.of_params (module P)` and `of_packed` are
  `Checkpoint.of_value p`, `to_params` and `to_packed` are `to_value p`, and
  `find` and `get` return `Nx.packed`. Names are unchanged, except that a fixed
  tensor now has an entry.
- **Breaking:** `Cache_index.map`, `map2` and `iter` are `Nx.Ptree.map`, `map2`
  and `fold` over `Cache_index.ptree`, which also reports the tokens' case,
  `every`, block sizes, window and selection, so a compiled step sees them.
- The GPT-2, Llama and gpt-oss examples' importers and cache builders take
  `?placement : role -> axis:int -> Nx.Placement.t` and place each leaf and
  cache pool with it as they build it, naming each leaf's tensor-parallel cut.
- `Metric` functions read placed predictions, labels and scores to the host
  once and compute there. They ran on the device and placed every
  intermediate, and raised on Metal, which cannot hold the float64 they sum.
- Add `Cache_index.every m index` for layers that keep one entry per block of
  `m` positions, such as a compressed key: `make ~every` and `rows ~every` give
  the index a table of blocks, and a block is stored by its last token and seen
  from that token on.
- Add `Cache_index.select columns index`: each token reads only the columns it
  chose, so `extend` returns `[batch; seq; k; ...]` rows and a sparse or
  windowed layer's read costs `k` rows per token whatever the context.
- `Kaun_hf.load_checkpoint` no longer asks the Hub for a shard index when the
  repository is already cached as a single `model.safetensors`: a cached model
  used to make one network request on every start, and to stall without a
  connection. `Kaun_hf.download_file` now runs `curl` directly instead of
  through a shell: the previous detection was a POSIX shell command, which
  `cmd.exe` cannot run, so downloads failed on Windows with "curl not found".
- The gpt-oss example takes text: `--prompt` (with `--system`, `--reasoning`
  and `--show-analysis`) renders a harmony conversation with the checkpoint's
  tokenizer, streams the model's final answer as it decodes and stops when the
  model closes its turn. Its `Harmony` module renders and parses the format,
  checked against `openai-harmony` by `validate_text.exe`.
- Remove `Kaun_hf.rename`, `transpose` and `split`. They existed because a
  template found entries by its own paths; an importer now asks for each entry
  by the file's name, so a rename is the name at the field, a transpose is
  `Nx.matrix_transpose` and a fused tensor is `Nx.split ~axis n`, all views.
- Add `Checkpoint.to_tensor ~shape dtype name` and `Checkpoint.to_float ~shape
  dtype name`, which read one entry by name and check its shape. A model's
  importer is now an ordinary function that builds the parameter record from
  them, so no template is allocated, leaves may have different dtypes, and a
  wrong configuration fails at import with the entry's name. `to_tensor` is
  strict and returns the entry as stored, a view of the file; `to_float` casts
  between `float16`, `bfloat16`, `float32` and `float64` and refuses anything
  else.
- `Checkpoint.to_value` raises on any dtype mismatch, so a restart that names
  the wrong dtype fails instead of narrowing its state. To convert, read the
  entry with `Checkpoint.to_float`.
- `Checkpoint.load` and `Kaun_hf.load_checkpoint` map their files, as
  `Nx_io.load_safetensors` now does: loading reads headers only, entries are
  views of the file, and entries whose dtype nx lacks arrive as `uint8` bytes
  instead of being skipped. A loaded file must not be modified in place while
  its entries are alive; `Checkpoint.save` replaces its destination atomically.
- `Kaun_hf.download_file` downloads to a uniquely named temporary file beside
  the cache path and renames it once complete. An interrupted download used to
  leave a partial file at the cache path, which later runs served as cached,
  and two processes fetching one file wrote over each other.
  `Kaun_hf.clear_cache` runs a major collection and retries once when a file
  cannot be removed.
- The pieces `Attention.apply` and `Attention.cached` are made of are public:
  `Attention.split` projects and splits into heads, `Attention.attend` is
  grouped-query attention with `?mask`, `?scale` and `?sinks`,
  `Attention.merge` concatenates heads through the output projection, and
  `Attention.Cache.extend` stores a call's keys and values and returns what its
  tokens attend over. A model with its own attention variant composes a layer
  in a dozen lines. `apply` and `cached` compute what they did, bit for bit.
- `Attention.scaled_dot_product_attention` takes `?scale`, which replaces
  `1 / sqrt d`, and `?sinks`, attention-sink logits that join each query's
  softmax as one more key of value zero, as gpt-oss needs. With sinks a query
  that sees no key yields zero. Without the options the computation is
  unchanged.
- Add `Rope.of_frequencies`, a schedule from one head's inverse frequencies,
  for schedules the module does not name, and `Rope.yarn`, the YaRN
  long-context frequencies with an untruncated correction range, as gpt-oss
  uses them. `Rope.apply` keeps norms: YaRN's attention temperature is a
  number the model passes to the attention core, not part of the schedule.
- **Breaking**: the sampling masks `Fn.top_k` and `Fn.top_p` are now
  `Fn.keep_top_k` and `Fn.keep_top_p`. They return the logits with everything
  outside the kept set at negative infinity, where `Nx.top_k` returns the `k`
  greatest entries: one name, one meaning.
- **Breaking**: a sliding window is part of the cache index.
  `Cache_index.window w index` is `index` seeing the last `w` positions, and
  `Cache_index.extend` and `Cache_index.mask` lose `?window` and read the
  index's, so a layer can no longer zero with one window and mask with
  another. `Attention.cached` loses `?window` too: a layer with a window is
  `cached p cache (Cache_index.window w index) x`.
- `Attention.apply` and `Attention.cached` no longer copy the keys and values
  to group them under their query heads. The decode step of
  `kaun/bench/decode` runs 24 fewer kernels and allocates 9% fewer host words;
  on Metal it takes 8.0 ms against 8.5 ms at a cache of 256, and the same 8.9
  ms at 1024.
- **Breaking**: a decoder has one forward pass. `Attention.cached` takes a
  `Kaun.Cache_index.t`; over `Cache_index.whole`, which
  reads and keeps nothing, it is plain causal attention and returns its cache
  untouched. A model's `hidden` is
  `fst (cached ... (Cache_index.whole ~batch ~seq ()) ids)`, the second fold
  over `Attention.apply` is gone from the `04-gpt2` and `05-llama` examples,
  and its compiled gradient costs what that fold did.
- **Breaking**: `Kaun.Cache_index` replaces `Attention.Span`, the `route` type
  and `Attention.route ~slots`; a model resolves nothing. A cache index is
  opaque: `Cache_index.make ?row ~pos ~table ()` takes the tokens' positions
  and the slots holding each sequence, and `?row` names the sequence of each
  lane. A token stores at the slot its table names at its position.
  `Cache_index.rows`, `advance` and `positions` keep the meaning they had on
  `Span`. A layer calls `Cache_index.extend index values pool`, which stores
  the call's values and returns what its tokens attend over, and attends under
  `Cache_index.mask`.
- `-1` addresses nothing everywhere, so the cache write is one
  `Nx.scatter ~unique_indices:true` over the call's tokens with no pass over
  the pool: a token that stores nothing targets `-1`, whose store is dropped,
  and an unallocated column reads zero. A pool of `slots` slots has `slots`
  rows. On Metal, measured with an extra row after the slots that such
  writes used to target, a two-layer decode step compiled with `Rune.jit` and
  consuming its caches takes 3.6 ms at a context of 256 over 4096 slots and
  3.8 ms over 131072, where it took 3.8 ms and 24.6 ms; the GPT-2 124M shaped
  step of `kaun/bench/decode` takes 8.4 ms and 8.7 ms at caches of 256 and
  1024 against 9.1 ms and 10.3 ms.
- Attention is total. A query whose mask hides every key yields zero from
  `Attention.scaled_dot_product_attention`, `Attention.apply` and
  `Attention.cached`, with zero gradients, where it yielded `nan`.
- **Breaking**: `Attention.causal_mask ~valid` no longer keeps the diagonal of
  a padded query. The kept key existed to avoid that `nan`; a padded query's
  output is now the projection of zero.
- The `05-llama` example's `validate` checks the residual stream after every
  block, a ragged batch through the key-value caches, half precision
  (`--dtype`) and compiled runs (`--jit`), and ships a second fixture,
  TinyLlama 1.1B, which covers an untied head and the standard rotary
  schedule on real weights.
- New example `05-llama`: Llama 3.2 1B written on the decode contract
  (grouped-query attention, rotary positions with the Llama 3 schedule,
  RMS norm, SwiGLU), loaded from an ungated mirror whose weights are
  byte-identical to Meta's, with sampled generation through key-value caches
  and a `validate` program that checks the import against the reference
  implementation's float32 logits, block by block.
- `Kaun.Fn.keep_top_k` and `Kaun.Fn.keep_top_p` mask next-token logits for
  sampling: entries outside the kept set become negative infinity and the
  shape is unchanged, so they compose with a temperature division and
  `Nx.Rng.categorical` in any order and compile. `k` and `p` are tensors, a
  scalar or one entry per row, so a batch can mix requests.
- `Loss.softmax_cross_entropy` and `softmax_cross_entropy_sparse` compute
  their log-probabilities and reduction in a float32 island for half and
  quarter precision logits and cast the result back: a bfloat16 log-sum-exp
  over a large vocabulary biases the gradient.
- **Breaking**: cached decoding is addressed by positions and slots.
  `Attention.cached ~head_dim ?rope p cache route x` replaces `apply_cached`
  and its single scalar position. A cache is a flat pool of slots with no
  batch axis, so `Attention.Cache.make ~slots ~kv_heads ~head_dim` replaces
  `?batch ~num_heads ~head_dim ~len`, and a model's per-block caches are a
  list of them. An `Attention.Span.t` (`make`, `rows`, `advance`,
  `positions`) carries each token's position and the slot holding each
  position of each row's sequence, and `Attention.route ~slots span` resolves
  it once per call for every block. Rows at different positions share a
  batch; paging, shared prefixes and beams are values of the slot map rather
  than cache types; an address outside its range addresses nothing (`-1` is
  padding); a prompt fed whole or in chunks gives the same outputs; and
  admitting a sequence changes values, never the compiled program. See RFC
  0002.
- **Breaking**: `Attention.apply` requires `~head_dim` and takes `?mask` in
  place of `?num_heads` and `?causal:bool`, so causality and padding
  intersect; `Attention.causal_mask ~seq ?valid ()` builds the mask and keeps
  the diagonal, so a padded query never yields `nan`. `?rope` rotates queries
  and keys, and `Attention.make ?q_dim ?kv_dim` sizes the projections for
  grouped-query attention, where the keys broadcast over their group.
- `Kaun.Rope` adds rotary position embeddings: a schedule is the inverse
  frequencies of one head (`Rope.make`, and `Rope.llama3` for the Llama 3.1
  long-context bands) and `Rope.apply` rotates queries or keys at per-token
  positions, forming the angles at float32 whatever the activation dtype.
- `Kaun.Rms_norm` adds root mean square normalization, the norm of
  Llama-class models, with the float32 island `Layer_norm` has for half and
  quarter precision inputs.
- Seeded `glorot_normal`, `he_normal` and `lecun_normal` initialisers produce
  different values for a given key: they draw through
  `Nx.truncated_normal`, whose bounds are now tensors and whose draw changed
  with them. `Dropout` masks are unchanged.
- `Loss.huber`, `Loss.sigmoid_bce`, and `Fn.leaky_relu` compare against a
  scalar rather than a materialized constant tensor.
- The MNIST CNN example now saves and restores model parameters with both
  AdamW moment trees and the step counter, demonstrating how to resume
  momentum-based optimization without resetting its history.
- The `kaun` bench suite is broader: alongside the MLP Adam train step and
  forward pass it now covers an SGD train step, a small CNN train step
  (conv + max-pool blocks with `Conv`/`Pool`), and a single `Linear` layer
  forward and forward+backward in isolation.
- `Dropout.apply` takes an optional `?key:Nx.Rng.t`: the mask becomes a
  pure function of the key and the input's shape, so dropout composes with
  `Rune.jit` (pass the key as an input leaf; keyless dropout under jit
  raises `Jit_error`) and with `vmap` via per-lane keys.
- The gpt2 example trains stochastically: `Gpt2.logits` takes
  `?dropout:(rate, key)` enabling the canonical dropout sites, and
  `train.exe` gains `--dropout` and `--seed`, deriving per-step mask keys
  with `Rune.Rng.fold_in` for seed-reproducible runs.
- The gpt2 example is dtype-generic: `main.exe --dtype float16|bfloat16`
  for half-precision generation (float16 greedy tokens match float32 at
  half the weight memory), `train.exe --compute-dtype bfloat16|float16` for
  mixed-precision training with float32 master weights (bfloat16 engages
  tensor cores).
- Add `astype` to every layer (`Linear`, `Embedding`, `Conv`, `Layer_norm`,
  `Attention` and its `Cache`, `Batch_norm` and its `Stats`): cast parameter
  trees to another float dtype; gradients flow back at each leaf's original
  dtype, so casting float32 parameters inside a loss yields float32
  gradients.
- Half-precision inputs now compute attention scores/softmax and
  layer/batch-norm statistics in float32 islands; float32 and float64
  graphs are unchanged.
- `Batch_norm` is now dtype-generic (`'b params`, `'b Stats.stats`) like the
  other layers; `Batch_norm.t` and `Stats.t` remain the float32 aliases.
- The GPT-2 training example gains `--devices` for data-parallel training
  through `Rune.pmap` — a CPU device count (`--devices 4`) or an explicit
  tuple (`--devices CUDA:0,CUDA:1`). Parameters replicate, the batch shards
  on axis 0, gradients allreduce automatically; per-step losses match the
  single-device step within fp32 reduction order.
- `Attention.apply_cached` updates the cache with a gather instead of a
  one-hot matmul, cutting the per-step update from O(len*seq*head_dim) to
  O(len*head_dim).
- **Breaking.** The attention KV cache moved into an `Attention.Cache`
  submodule: `Attention.cache` and `map_cache` are now `Attention.Cache.make`
  and `Attention.Cache.walk` on `'b Attention.Cache.t`.
- New GPT-2 training example (`examples/04-gpt2/train.ml`): jitted
  forward+backward+SGD via `Rune.jit` and `Vega.sgd_step` with the tied
  `wte` LM head, exporting per-step metrics and final weights as
  safetensors.
- Add key-value cache decoding to `Attention`: `cache`, `apply_cached`, and
  `map_cache`/`map2_cache`/`iter_cache`. The cache is functional and
  addresses slots with tensor arithmetic on the position, so a single-token
  decode step compiles once under `Rune.jit`; the GPT-2 example decodes
  through it (~85x faster jitted CUDA decode).
- The GPT-2 example loads a local safetensors checkpoint when one is cached
  (`Gpt2.from_file`, `Gpt2.of_checkpoint`), tokenizes via `tokenizer.json`,
  and can compile its forward pass with `Rune.jit` on CPU or CUDA
  (`--jit DEVICE`).
- **Breaking.** Ground-up rewrite on typed parameter structures. There is
  no `Layer.t` and no `Train` driver anymore: a layer is a plain record of
  tensors with a pure `apply` function (`Linear`, `Conv`, `Embedding`,
  `Attention`, `Layer_norm`, `Batch_norm`, `Dropout`, ...), a model is a
  record of layers with a hand-written `Nx.Ptree.S` traversal, and a
  training step is code you own: `Rune.value_and_grad` composed with a
  structural Vega optimizer update. Losses, initializers, activations
  (`Fn`), data batching, metrics, checkpoints, and HuggingFace Hub
  integration (`kaun.hf`, `kaun.datasets`) are provided as plain functions
  over these records.

### Brot

- **Breaking:** brot works on texts without `unix` (`of_string`, `to_string`,
  `model_files`, trainers over `string Seq.t`); files move to `brot.unix`
  (`Brot_unix.from_file`, `save_pretrained`, and `lines` for `` `Files ``).
- `Brot_unix.save_pretrained` and `save_model_files` write each file beside its
  name and rename it into place, so a failed or interrupted save keeps the
  previous file. They wrote over it in place.
- **Breaking:** `train_unigram` is removed. It ran no EM training: it kept the
  most frequent whole words, so its model covered no word it had not seen.
  Train a Unigram model with Hugging Face's tokenizers and load it with
  `from_file`.
- A model other than BPE behind a byte-level pre-tokenizer places each token
  at its own bytes, as Hugging Face does: WordPiece's `Ġab` and `##b` in "abb"
  span (0, 2) and (2, 3), where both spanned the whole word.
- `Post_processor.process` processes each window of `Encoding.overflowing`
  as Hugging Face does; it dropped them or passed them through unprocessed.
  `Brot.encode`'s windows are unchanged.
- Tokenizer files are read and written in binary mode, so `from_file` reads
  a CRLF `tokenizer.json` on Windows, and `from_model_file` a `merges.txt`
  whose lines end in CRLF, as Hugging Face does.
- `Brot.save_pretrained` and `Brot.save_model_files` raise `Invalid_argument`
  on a token that is not valid UTF-8. They wrote it as raw bytes, a file that
  is not JSON and that `from_file` then refused.
- `Brot.save_model_files` writes WordLevel and Unigram models as Hugging Face
  does, to `[<prefix>-]vocab.json` and `[<prefix>-]unigram.json`, and returns
  their paths, where it ignored `prefix` and returned bare names.
- `Brot.pp` shows `vocab_size`, added tokens included, where it showed the
  model's vocabulary alone.
- `Brot.encode` and the other encoders take a `pair` on a tokenizer without a
  post-processor, as Hugging Face does: the pair's tokens follow the text's,
  with type ID 1. They raised `Invalid_argument`.
- Every encoder resolves a `padding` at the call, so `encode_ids` raises
  without a pad token as `encode` does, and a `pad_token` named without
  `pad_id` pads with its own id, not the tokenizer's pad token's.
- `Brot.encode` pads the overflowing windows of an encoding already at its
  padding length, as Hugging Face does. With truncation and padding to the same
  length, the usual sliding-window setup, the windows came out ragged.
- Every encoder checks a `truncation`'s stride as `encode` does, and a stride
  over the room a single text leaves for content raises whatever the text.
  The room counts only the special tokens the call adds.
- `Brot.Encoding.truncate` raises `Invalid_argument` on a negative `stride` or
  `max_length`. A negative stride lost tokens between windows.
- **Breaking:** `train_wordpiece` drops `?end_of_word_suffix`. The WordPiece
  model matches no suffix, so a word whose trained last piece carried it
  encoded as the unknown token.
- Trainers count `bos_token`, `eos_token` and `pad_token` in `vocab_size` and
  number them first with the added tokens, as special tokens. They took ids
  past the trained vocabulary.
- A trainer's `~init` carries its added tokens with their flags, and its
  `bos_token`, `eos_token`, `pad_token` and `unk_token` where the call gives
  none. Every token came back special, and the roles were dropped.
- `Post_processor.template` and `of_json` keep the last of several special
  tokens of the same text, as tokenizers does. `process` used the first,
  `added_tokens` counted the last, and `to_json` wrote both.
- `Post_processor.template` refuses a type ID of 2^32 or more, which
  tokenizers cannot hold, as does `of_json` in a template string.
- `Post_processor.sequence` keeps a pair's sequences apart until its last
  processor merges them, and a template gives each piece as a sequence, as
  tokenizers does. `[bert; bert]` gave a pair 5 special tokens, not 6.
- `encode_ids` and `encode_batch_ids` raise `Invalid_argument` where `encode`
  does, as for a template whose `single` names `$B`. They returned ids.
- `Post_processor.process` types the first sequence 0 whatever type IDs it
  arrives with, as `bert`'s doc states. `bert` and `byte_level` kept them.
- `Brot.train_word_level` keeps, of equally frequent words, the first in byte
  order, as Hugging Face's trainer does, where hash order decided.
- `Brot.to_json` writes a WordPiece's own `max_input_chars_per_word`, where it
  wrote 100, so a reloaded tokenizer split words its limit made unknown.
- A SentencePiece BPE model without an unknown token or fallback tokens merges
  across a character it has no piece for, as Hugging Face does: `"▁ü▁▁▁a▁a"`
  gave `[0; 31; 30; 30]` where tokenizers gives `[31; 31; 1; 30]`.
- `Brot.bpe` takes `?rng`, the `Random.State.t` its `dropout` draws from;
  without it, and from `of_json`, a tokenizer draws from its own state of a
  constant seed. Dropout drew from the encoding domain's default `Random`.
- An added token the model does not hold takes the next free id, one past the
  largest in use, where it was numbered from `vocab_size` and could take an id
  the model holds over gapped ids. Hugging Face keeps the collision.
- `Brot.bpe` raises `Invalid_argument` for a merge that names or makes a token
  `vocab` lacks, as for its other arguments, where it raised `Failure`.
- `Brot.from_model_file` reads a `vocab.txt` line as Hugging Face does,
  dropping only the white space that ends it, every Unicode White_Space
  character: it trimmed ASCII spaces at both ends, so `" c"` became `"c"`.
- `Brot.bpe ~dropout` raises `Invalid_argument` outside [0, 1], NaN included,
  and `of_json` gives an `Error`, as Hugging Face does. NaN and negative values
  merged every pair, values past 1 skipped them all.
- A `word_level` vocabulary that gives a word twice keeps its last pair, as
  `bpe` and `wordpiece` do: `id_to_token` answered the earlier id too.
- `Brot.vocab` of a `chars` tokenizer lists its 256 one-byte tokens, which
  `vocab_size` counted and `vocab` left out.
- `Brot.unk_token` is the model's unknown token, defaults included, and
  `~unk_token` reaches the model from `from_model_file`, the trainers and
  `to_json`, which dropped it.
- **Breaking:** a WordPiece, word-level or BPE model whose vocabulary lacks its
  unknown token raises `Failure` at the word that needs it, as Hugging Face
  does, where the others dropped the word and WordPiece refused to load.
- **Breaking:** `train_wordpiece` adds no `[UNK]` of its own, so trained ids
  change; the vocabulary holds the unknown token when the added tokens do.
- **Breaking:** `Brot.chars` takes no `?unk_token`: every byte has a token.
- `train_bpe` reads a byte that opens no character as a character of one byte,
  as encoding does. It skipped the byte and merged across it: `"a\xffb"`
  taught it `ab`.
- `of_json`, `from_file` and `from_model_file` reject a member of the wrong
  type, or an id or count that is no integer from 0 to 2^31 - 1, naming it:
  `"lowercase":"false"` lowercased and `{"a":1.5}` gave `a` the id 1.
- A `FixedLength` pre-tokenizer without `length` has length 5, as in Hugging
  Face, and a `BertProcessing` or `RobertaProcessing` needs `sep` and `cls`.
- Scripts (`Pre_tokenizer.unicode_scripts`, `\p{..}`) and grapheme clusters
  (`Normalizer.precompiled`) are Unicode 18.0.0's, as are brot's other character
  properties; text with characters new in 18.0.0 splits unlike in Hugging Face.
- `Normalizer.nfc` and `Normalizer.nfkc` compose a starter with the next one
  when that one decomposes to a character composing backward, as Unicode asks:
  `"\u{1611E}\u{16123}"` gives `"\u{16126}"`. It came out unchanged.
- An empty `Decoder.bpe` suffix, `Decoder.ctc` delimiter or `Decoder.replace`
  pattern occurs before every character and at the end of a token, as in
  Hugging Face; it occurred nowhere.
- `Decoder.metaspace` raises `Invalid_argument` unless its replacement is one
  character, as `Pre_tokenizer.metaspace` does; `Decoder.of_json` errors.
- `Decoder.strip` raises `Invalid_argument` for a negative `start` or `stop`,
  which stripped nothing.
- `Pre_tokenizer.fixed_length` raises `Invalid_argument` if its length is not
  positive. It gave no pretoken, dropping the text.
- Normalizers keep a byte that opens no character as a character of one byte,
  as `encode` promises: `lowercase`, `strip_accents` and `bert` dropped it, and
  `nfc`, `nfd`, `nfkc`, `nfkd` and `bert ~strip_accents` turned it into U+FFFD.
- `Pre_tokenizer.byte_level` gives a byte that opens no character a pretoken
  of its own, as GPT-2's pattern does: it joined the punctuation run before
  it, so `"$\xc3"` was one pretoken.
- `Pre_tokenizer.char_delimiter` and `Pre_tokenizer.metaspace` raise
  `Invalid_argument` for a byte that opens no character, such as `"\x81"`,
  which cut the text inside other characters.
- Pre-tokenizers, models and offsets read each byte of an overlong form, a
  surrogate or a value above U+10FFFF as a character of one byte, as RFC 3629
  asks: `whitespace_split` cut `"a\xe0\x80\xa0b"` at an overlong space.
- Pre-tokenizers split runs of letters where they end on big-endian machines,
  such as s390x. The scan of eight bytes at a time took a word's highest byte
  for its first.
- brot needs re 1.14.0, from which a compiled regex is safe to share
  between domains, as a tokenizer's are, and uunf and uucp 18.0.0, the
  Unicode version of the decompositions and general categories `Brot` states.
- **Breaking:** `Brot.export_tiktoken` is removed. It wrote the `vocab.json`
  and `merges.txt` that `save_model_files` writes, not a tiktoken rank file,
  and raised `Invalid_argument` where its doc said `Failure`.
- `Brot.of_tiktoken` reads a tiktoken rank file, such as Whisper's,
  cl100k_base's or o200k_base's, with its pattern and its special tokens at
  their ids, and gives tiktoken's ids.
- A BPE model gives the right ids for a vocabulary with an id of 2^21 or more
  and for a pretoken over 2^21 bytes, which packed into 21 bits and gave other
  ids silently. In BPE, WordPiece and word-level vocabularies the ids may leave
  gaps of any size: memory follows the number of tokens, where one id near
  2^31 allocated 16 GB. An id outside [0, 2^31), the range of `Brot.ids`,
  raises `Invalid_argument`, where a negative one wrote outside an array, and
  so does an added token that would be numbered past 2^31 - 1.
- **Breaking:** `Brot.bpe` raises `Invalid_argument` where OCaml's integers
  have fewer than 63 bits (js_of_ocaml, wasm_of_ocaml), where its merges gave
  wrong ids.
- Encoding scans for an added token with a single anchor byte with `memchr` in
  native code: about 5% fewer instructions on a GPT-2 pass over prose.
- `Brot.from_model_file` numbers a `vocab.txt` by line, a blank line included.
  It skipped blank lines, so every later token had the wrong ID.
- **Breaking:** `Brot.decode_batch` is removed: write
  `List.map (Brot.decode t) ids_list`.
- A token given twice in a BPE or WordPiece `vocab` keeps only its last pair,
  on every path: byte-level models and `wordpiece` encoded it by another id
  than `token_to_id` gave. `id_to_token` is `None` at an id no token holds,
  where it was `Some ""`, and `vocab` and `vocab_size` count the token once.
- `save_pretrained` and `save_model_files` write Unigram scores and BPE
  dropouts as the shortest decimal that reads back, laid out as tokenizers
  writes them (`0.1`, `0.0`, `1e+16`), the same on every system.
- `from_file` reads a Unigram model's scores from their text as
  HuggingFace's tokenizers does, which puts some one unit in the last place
  off the double the text names, so T5 now cuts runs of `-` as tokenizers
  does (`---` `---` `-`). A BPE dropout is held in single precision, as there.
- A byte that opens no whole character, a lead byte without the continuation
  bytes it asks for or a continuation byte with no lead, is a character of
  one byte to BPE, Unigram and WordPiece models, as it is to the
  pre-tokenizers and to offsets: BPE and Unigram took the next one to three
  bytes in with it, a space or a `▁` among them, which changed the ids and
  dropped text from the decode, and BPE with a `continuing_subword_prefix` or
  an `end_of_word_suffix` dropped a lone continuation byte.
- A BPE model's pretoken cache starts small and doubles as it fills, as
  WordPiece's and Unigram's do, up to `cache_capacity` entries, whose default
  for BPE rises from 262,144 to 1,048,576 (32 MB at most a cache): a BPE cache
  took 8 MB from its first encoding, and over a large corpus merged again the
  pretokens it had evicted. Over 100 MB of OpenWebText, GPT-2's passes after
  the first take a third less time.
- SentencePiece BPE models behind Llama's normalizer or a metaspace that does
  not split read the text with its spaces in place of `▁`, so encoding no
  longer copies the text to mark them: Llama and Mistral take 29% fewer
  instructions and 30% fewer cache misses per byte of OpenWebText, with the
  same ids, tokens and offsets.
- `encode_batch_ids` with GPT-2's pattern takes 25% fewer instructions, 83%
  fewer mispredicted branches and 60% fewer cache misses per byte of
  OpenWebText, and SentencePiece models 31% fewer mispredictions: spans are
  taken a 64-byte batch at a time, the pretoken cache is probed without a
  branch, and a domain keeps one ids buffer from batch to batch.
- `Encoding.offsets` give a byte of text that is no part of a character, such
  as a continuation byte with no lead byte before it, a span of its own; it
  took the span of the character before it, which spanned it too.
- Encoding new text takes fewer instructions behind the cl100k pattern and
  under `ignore_merges`: 41% fewer for Llama 3, 25% for Mistral NeMo, 24% for
  gpt-oss and 10% for Qwen 2.5 on a first pass over OpenWebText. The cl100k
  walker tests text 64 bytes at a time, as the GPT-2 one does, and a pretoken
  the cache misses is looked up whole and merged in C.
- **Breaking:** `encode_batch*` run on the calling domain unless given
  `~exec` (`Brot.exec`), which replaces `?domains`: placement is the program's,
  and brot no longer spawns domains whose signals it cannot mask.
- A tokenizer holds its caches, at most `Domain.recommended_domain_count ()`,
  and frees them with itself; before, each domain kept one and the model alive.
- A batch encoder whose document raises on one domain stops its other domains
  at their next chunk; they used to encode the rest of the batch before the
  failure reached the caller.
- The pretoken cache of BPE, WordPiece and Unigram models no longer sends the
  words that agree in their first five bytes to one place, where `▁the`,
  `▁they`, `▁them` and `▁their` evicted each other: Mistral merged 169k words
  over 5 MB of OpenWebText, now 62k.
- `encode_batch_ids` moves each row's ids into its result with one block copy
  rather than an id at a time.
- Byte-level BPE (GPT-2 and the cl100k and o200k pipelines) and SentencePiece
  BPE encode with a fifth to a quarter fewer instructions: the fused kernels walk
  64 pretokens ahead of their cache probes, test text sixteen bytes at a time on
  x86-64, and spell a character without a piece through byte fallback in C.
- On a big-endian machine brot encodes through its OCaml code: the C
  kernels' walkers read native words as little-endian and cut text wrong
  there.
- An added token matched against normalized text whose content normalizes to
  the empty text is refused with `Invalid_argument`, as Hugging Face refuses
  it; it used to be dropped silently.
- WordPiece and Unigram tokenizers keep a pretoken cache per domain, as BPE
  ones do, so a word seen before is not cut again: about a fifth fewer
  instructions for BERT-base and T5-base on OpenWebText. The cache starts at
  144 KB and grows to `~cache_capacity` entries (`wordpiece`, `unigram`;
  default 262144, 8 MB; 0 disables it).
- Added tokens that match the same text, such as two normalized ones whose
  contents normalize alike, are refused with `Invalid_argument`, as Hugging
  Face refuses them; the last of them used to win.
- `Normalizer.replace` with a one-byte pattern, the Bert normalizer and the
  Bert pre-tokenizer go through ASCII text eight bytes or a run at a time:
  SentencePiece's `▁` rewrite costs a quarter of what it did, and BERT-base
  encodes with about 23% fewer instructions.
- Added tokens are found by one walk of a trie of all of them, which seeks the
  last byte of the prefix they share: tokens such as SentencePiece's `▁<s>`,
  matched against normalized text, no longer stop the scan at every word.
  Llama 2 encodes with about a third fewer instructions.
- `decode_stream`, `decode_step` and `decode_finish` decode ids one at a time,
  as a model generates them, giving each piece of text once no later id can
  change it. Their texts make up `decode` of the ids, and none ends inside a
  character or an open run of byte-fallback tokens.
- `encode` and the other encode functions take `~match_special_tokens:false`,
  which encodes the text of special tokens in the input as ordinary text, as
  Hugging Face's `encode_special_tokens`. Text from a user must be encoded with
  it; the model can still give a special token's id when its vocabulary holds
  that text as a piece.
- `decode` on a tokenizer without a decoder joins the tokens with spaces for
  every model, as Hugging Face does; it joined them with nothing except for
  word-level models.
- `Pre_tokenizer.unicode_scripts` reads scripts from Unicode 17.0.0, the data
  of `\p{..}` in `split_regex`, rather than from uucp's Unicode 18.0.0: a
  character assigned in 18.0.0, such as U+0558, now joins the piece around it
  as Hugging Face's tokenizers has it.
- Kimi K2's pattern loads: `Pre_tokenizer.split_regex` and
  `Normalizer.replace_regex` accept nested bracket classes, their
  intersection with `&&`, and scripts as `\p{Han}` (Unicode 17.0.0).
- Fix `split_regex` and `replace_regex` matching alternatives that open alike
  as one: `x?x|x?y` matched `"xy"` on `"xy"` where Hugging Face matches `"x"`,
  and o200k's pattern took a mark and the capitals after it as one word.
- GPT-4o, gpt-oss (o200k), Mistral NeMo and Ministral (Tekken) tokenizers
  pre-tokenize with a walker for their pattern and encode through the fused C
  kernel, in place of the regular expression.
- Tokenizer files with a `Precompiled` normalizer (T5, ALBERT, XLNet and other
  SentencePiece models) load: `Normalizer.precompiled` reads the SentencePiece
  charsmap and normalizes, with offsets, as Hugging Face's tokenizers does,
  cutting grapheme clusters as UAX #29 does at Unicode 17.0.0.
- OLMo 2 and Phi-4 take the cl100k scanner too: they ask for the pattern's
  matches as `Removed` with `invert`, which is now recognised as the same
  pieces (Phi-4 24 → 45 MB/s single-threaded; not through the fused kernel).
- Llama 3, GPT-4 (cl100k), Qwen2 and Qwen3.5 tokenizers encode through the
  fused C kernel that GPT-2 uses, with a walker for their pattern: Llama 3
  43 → 79 MB/s and Qwen2.5 40 → 90 MB/s single-threaded on OpenWebText
  (GPT-2 is unchanged at 155 MB/s).
- Llama 3, OLMo, GPT-4 (cl100k), Qwen2 and Qwen3.5 tokenizers pre-tokenize
  about twice as fast: their `Split` patterns are recognised and run by a
  scanner checked against the regular expression (Llama 3 27 → 43 MB/s
  single-threaded). Such a pipeline can also be cut across domains by
  `encode_batch_ids`. `Pre_tokenizer.pp` shows `walker=cl100k(...)` for them.
- Tokenizer files whose `Split` pre-tokenizer carries a regular expression now
  load and tokenize as HuggingFace does: Llama 3, Qwen2.5, DeepSeek-V3 and
  gpt-oss (o200k) where `Brot.from_file` used to fail with "regular expression
  'pattern' is not supported". `Pre_tokenizer.split_regex` builds one directly.
- Regular expressions from tokenizer files now accept the case-insensitive
  option (`(?i)`, `(?i:..)`) and a lookahead (`(?=..)`, `(?!..)`) that ends the
  pattern or one of its alternatives, so `Normalizer.replace_regex` and
  `Replace` normalizers using them load instead of being rejected.
- **Breaking:** the stage modules' internal plumbing is no longer exported:
  `Brot` is now published from a single signature, so
  `Pre_tokenizer.plan`/`fill`/`lead_class`,
  `Encoding.token`/`of_run`/`with_overflowing` and `Post_processor.affixes`
  are gone from the public API. The documented API is unchanged.
- `encode_batch_ids` is ~3–5% faster: the fused C kernels now write each
  chunk's ids straight into its int32 result buffer instead of filling an
  int buffer that was copied per document (GPT-2 batch 179 → 186 MB/s
  single-threaded, 810 → 845 MB/s across domains; Mistral 58 → 60 MB/s).
- SentencePiece-style BPE tokenizers (Llama 1/2, Mistral, Gemma 2) encode
  another ~1.2–1.35× faster on native code (llama 33 → 40 MB/s, mistral
  44 → 58 single-threaded): the `▁`/punctuation unit walk, the pretoken-cache
  probe and the short merge run fused in the C kernel, as the byte-level path
  already does. Bytecode and js_of_ocaml keep the OCaml path.
- SentencePiece word units also end before the eight frequent punctuation
  bytes no vocabulary piece or merge reaches across, shrinking the distinct
  units the pretoken cache holds: another ~1.3× on Llama and Mistral. The
  same split applies to any non-byte-level BPE vocabulary that passes the
  safety scan, `▁`-free ones included, on pretokens longer than a cache key.
- SentencePiece-style BPE tokenizers (Llama 1/2, Mistral, Gemma 2) encode
  4–5× faster: when a creation-time vocabulary scan proves no piece or merge
  can cross a `▁`-opened word boundary, `encode`/`encode_ids`/
  `encode_batch_ids` cut a whole-document span into `▁`-run word units that
  take the pretoken cache and the linear merge instead of one whole-document
  heap merge. Ids, offsets and tokens are unchanged; a vocabulary that fails
  the scan (Gemma 3) keeps the previous path.
- Honour a `stride` when truncation overflows: `truncation` gains a `stride`
  field and `?stride` argument, successive overflow windows overlap by it,
  and windows now match HuggingFace exactly — a pair's windows are the same
  combinations `tokenizers` produces (they were dropped before), and windows
  cover the tokenized pretokens rather than the whole excess, since
  HuggingFace stops tokenizing once truncation's `max_length` is reached.
- `Encoding.truncate`'s `~stride` and `~direction` are now optional,
  defaulting to `0` and `` `Right``; a stride at or past `max_length` raises
  `Invalid_argument` when the encoding is actually truncated.
- **Breaking:** Tidy the public API: `encode_pairs_batch` is now
  `encode_batch_pairs`, `from_json` is `of_json` and `train_wordlevel` is
  `train_word_level`; `Pre_tokenizer.whitespace`, `whitespace_split`, `bert`,
  `unicode_scripts` and `Decoder.byte_level`, `byte_fallback`, `fuse` are
  plain values; `Post_processor.bert` drops its `unit`; `Encoding.concat`
  takes a list, replacing `concat_list`; `save_model_files` is
  `?prefix -> t -> folder:string -> string list`, dropping its `unit`.
- **Breaking:** Remove the trainer options that did nothing: `?show_progress`
  on every trainer.
- `Encoding.create` now validates that its seven arrays share one length and
  raises `Invalid_argument`, instead of crashing later on mismatched arrays.
- Add `Encoding.pp`, formatting an encoding as a table of tokens, ids,
  offsets, word ids and masks.
- The BPE pretoken cache gained a small resident front table (128 KB,
  direct-mapped, filled by promoting the main table's hits) probed before the
  8 MB main table, cutting its memory traffic on large corpora.
  `cache_capacity 0` disables both tables.
- Faster GPT-2 byte-level encoding: the C kernel now classifies text in
  64-byte batches (NEON on arm64, SWAR elsewhere) and derives pretoken
  boundaries with bitmask algebra, walking only non-ASCII neighbourhoods and
  batch edges byte by byte. `encode_ids` on wiki-64k drops ~12.7 to
  ~10.3 ns/pretoken; single-domain OpenWebText throughput rises ~10%.
- Faster byte-level batch encoding on real text: the C kernel's
  pretoken-cache probe is software-pipelined, fetching each span's cache line
  while the next span is walked — ~12% faster single-domain and ~7%
  multi-domain `encode_batch_ids` (GPT-2/RoBERTa over OpenWebText), at a
  small cost on single small documents.
- Tokenizers with added tokens configured encode faster: the scan for
  added-token occurrences now seeks candidate first bytes a word at a time
  instead of probing a table per byte, lifting single-domain GPT-2
  `encode_batch_ids` from ~99 to ~122 MB/s, with similar gains for RoBERTa and
  BERT.
- Tokenizers with added tokens configured encode faster: the scan for
  added-token occurrences now seeks candidate first bytes a word at a time
  instead of probing a table per byte, lifting single-domain GPT-2
  `encode_batch_ids` from ~99 to ~122 MB/s, with similar gains for RoBERTa and
  BERT.
- On native code, byte-level BPE (GPT-2, RoBERTa) now encodes through a fused
  C kernel: the byte-level pattern walk, the pretoken-cache probe and the
  merging of pretokens up to 15 bytes run in one pass over the text, roughly
  halving `encode_ids`/`encode_batch_ids` time on English text. Results are
  identical to the pure-OCaml path, which bytecode and js_of_ocaml keep using.
- BPE's pretoken cache is now two-way set-associative in the same 8 MB: a
  colliding pair of pretokens no longer evict each other, cutting the miss
  rate from 7.9% to 4.8% on real text (`encode_batch_ids` on OpenWebText runs
  ~9% faster). `cache_capacity` keeps its meaning — entries, rounded up to a
  power of two, `0` disables.
- BERT-style normalization (`Normalizer.bert`) runs as one pass with an ASCII
  fast lane: 24× faster on English text (18 → 440 MB/s), 2–3× on non-Latin
  scripts, identical output and offsets. `Brot.encode` with offsets on
  bert-base goes from 14.7 to 3.4 ms per 64 KB document, `encode_ids` from
  5.0 to 1.6.
- Unicode normalization (`nfc`, `nfd`, `nfkc`, `nfkd`) is streamed with a fast
  lane for ASCII and for characters already in normal form: 6–7× faster on
  mostly-ASCII text and 10–40% faster on Cyrillic, Greek, Vietnamese, Korean,
  Arabic and CJK; `lowercase`, `strip_accents`, `nmt` and `strip` are 3–5×
  faster; `apply_aligned` costs 1.3–1.5× `apply` instead of 2–7×, so offsets
  on normalized text are 3–35× cheaper, and `prepend`/`strip` track
  alignments for free.
- Fixed `apply_aligned` under `nfc`/`nfkc` composing an LV Hangul syllable
  with the following U+11C3 (a plain starter, not a trailing jamo); `apply`
  and HuggingFace never did.
- Offsets are exact through pre-tokenizer sequences that rewrite after
  splitting (`Sequence [WhitespaceSplit; Metaspace]` as in T5/ALBERT/XLNet,
  `Sequence [Split; ByteLevel]`): each token now reports its own bytes instead
  of the whole word's, and `Pre_tokenizer.pre_tokenize` places the pieces of
  later members exactly. Such pipelines also encode faster (T5 `encode_ids`
  ~1.6×) and take part in cut-document parallel batches.
- `Pre_tokenizer.metaspace ~prepend_scheme:`First` is honoured: the marker is
  prepended only to the piece that opens the document — not after white
  space, an added token, or bytes a normalizer removed — as HuggingFace does
  (`Always` was used before).
- Offsets of unknown tokens and byte-fallback runs match HuggingFace: a fused
  unknown run and every byte token of a fallback run stand for the run's
  bytes, so the tokens after them are no longer shifted (`Encoding.offsets`
  on Unigram/BPE models).
- A Unigram, WordPiece or WordLevel model behind a byte-level pre-tokenizer
  (`Pre_tokenizer.byte_level`, alone or in a sequence) is now handed
  byte-level-encoded pieces and matches its vocabulary in that form, as
  HuggingFace does; before, its ids were wrong.
- Add `Brot.encode_batch_ids`, the throughput path: the ids of a whole batch
  in one `int32` Bigarray (`Brot.ids`) plus per-row lengths, straight into
  `Nx` via `Nx.of_bigarray`; no `Encoding.t` and nothing allocated per token,
  and a long text is spread over domains when its pipeline allows. 7–8× over
  one domain on 8+ cores.
- `Brot.encode_batch` and `Brot.encode_pairs_batch` take `?domains` and split
  work by bytes rather than by document count, so one long text no longer
  leaves the other domains idle and small batches no longer pay for spawning
  domains (a 32-document batch went from 3.7 ms to 0.6 ms).
- Unigram tokenization now finds the segmentation whose scores add up to the
  most, as SentencePiece and HuggingFace do, instead of the longest match at
  each position, which mis-cut e.g. `traces` as `▁trace`+`s`; a run of
  characters the vocabulary does not hold is one unknown token, or its bytes
  under `byte_fallback`, and white space inside a pretoken is no longer
  dropped. `Brot.unigram` gains `?unk_id` and `?byte_fallback` (`unk_token`
  names the unknown entry when the vocabulary holds it; without one an
  uncovered character raises `Failure`); T5-style `tokenizer.json` (`unk_id`,
  `byte_fallback`) loads and saves faithfully.
- Unigram encoding is at least as fast as the greedy encoder it replaces
  (about 1.2×) and model loading about twice as fast, through a double-array
  trie.
- `Decoder.byte_level` now decodes as HuggingFace does: a token whose
  characters are not all in the byte-level alphabet stands for its own bytes as
  a whole rather than character by character, and the bytes of every token are
  read as one text. A character spelled across two tokens now decodes, and
  every maximal ill-formed byte sequence becomes one `U+FFFD` instead of being
  returned as invalid UTF-8.
- `Pre_tokenizer.pre_tokenize` now reports offsets into the text it was given
  for every pre-tokenizer. A `metaspace`, alone or in a `sequence`, reported
  offsets into the marked text, which could run past the end of the input —
  `Sequence [WhitespaceSplit; Metaspace]` placed the second piece of
  `"Hello world"` at `(6, 14)` instead of `(6, 11)`.
- `Pre_tokenizer.metaspace ~split:false` now gives every token exact byte
  offsets. Its pre-tokenizer joined the walking path, where before it fell
  back to whole pieces and every token of a document reported the document's
  span.
- `Encoding.offsets` reports byte spans of the text as it was passed in rather
  than of the normalized text: a token of `"café"` under an accent-stripping
  normalizer spans the accented bytes. They were in normalized coordinates
  before, which for BERT- and LLaMA-style pipelines pointed at the wrong bytes.
  Reading `offsets` on a pipeline with a normalizer costs a second
  normalization pass; reading only `ids` costs none.
- `Encoding.word_ids` is `Some` for every content token, numbering the
  pretokens of a sequence from `0`, an added token counting as one. It was
  `None` throughout.
- `Encoding.tokens`, `Encoding.offsets` and `Encoding.word_ids` are worked out
  when first read, so `encode` costs no more than `encode_ids` for a caller
  that only wants the ids.
- `Brot.encode` truncates before the post-processor runs, on a budget of
  `max_length` minus the special tokens it will add, and a pair gives up
  tokens the way HuggingFace's `LongestFirst` does. Truncation ran on the
  finished encoding before, so special tokens pushed content past
  `max_length`.
- `Brot.encode` truncates from the left by keeping the last `max_length`
  tokens, matching HuggingFace; it previously kept the first and left the rest
  in `overflowing`.
- `Brot.encode_ids` is ~5.9× faster on a 64 KB GPT-2 document and allocates
  about a thousandth of what it did (330 → 56 ns per pretoken, 778k → 0.9k
  minor words); `Encoding.with_type_id`, `Encoding.with_overflowing` and
  `Post_processor.affixes` are new.
- **Breaking:** `Normalizer.replace ~pattern ~replacement` now replaces a
  literal string with a plain scan (2.3× faster and 2.2× less allocation than
  through the regex engine). Regular expressions move to the new
  `Normalizer.replace_regex`, which reads the Unicode-aware dialect of
  tokenizer files (`\s`, `\d`, `\w`, `\p{..}` by short or long general
  category name; `.` and negated classes match characters, not bytes) and
  rejects unsupported constructs (`(?i)`, lookaround, backreferences, `\b`,
  ...) with a message saying which.
- **Breaking:** `Normalizer.byte_level` is a plain value: it dropped
  `add_prefix_space`, which HuggingFace's `ByteLevel` normalizer has no field
  for, so the JSON is canonical and the behaviour identical.
- Add `Normalizer.nmt`, the `Nmt` control-character cleanup, matching
  HuggingFace character for character.
- Normalizer JSON now round-trips `Replace` patterns written as `{"String":..}`
  or `{"Regex":..}`, `{"type":"ByteLevel"}` and `{"type":"Nmt"}`, so
  CLIP-style tokenizer files load; an unsupported regex is reported as
  `invalid regular expression "...": <why>`.
- Fix regex `Replace` splitting a multibyte character when stepping over an
  empty match: empty matches now advance by whole characters and one right
  after a match is skipped, as HuggingFace does.
- `Pre_tokenizer.punctuation ~behavior:`Merged_with_previous`` and
  `Pre_tokenizer.split ~behavior:`Contiguous`` returned the whole text as one
  piece instead of splitting it. They now match HuggingFace: the first keeps
  each delimiter with the text before it, the second keeps neighbours that are
  both delimiters, or both not, as one piece.
- `Pre_tokenizer.split ~invert:true` treated every byte outside the pattern as
  a delimiter of its own. It now inverts whole segments as HuggingFace does, so
  `~pattern:","` inverted splits `"a,,b"` into the two commas rather than into
  single bytes.
- `Pre_tokenizer.split ~pattern:""` returned the whole text. An empty pattern
  now makes every character a piece, and no pieces at all with `~invert:true
  ~behavior:`Removed``.
- `Post_processor.process` keeps both sequences of a pair when
  `~add_special_tokens:false`. It used to return only the first, silently
  dropping the second sentence. The second sequence gets type ID `1`, except
  under `roberta`, which has a single segment and puts every type ID at `0`
  with or without special tokens.
- A `template` post-processor applies its template when
  `~add_special_tokens:false`, dropping only the special pieces, so the order
  and type IDs a pair template assigns to `$A` and `$B` are honoured. Building
  the processed encoding is 8× faster.
- `train_bpe`, `train_wordpiece` and `train_wordlevel` count
  the pre-tokens their own pipeline produces: every text goes through
  `?normalizer` then `?pre`, and each piece is one word, as in HuggingFace.
  Training used to split on spaces whatever the pipeline was, so a byte-level
  model learned merges over words it would never meet. With no `?pre` a whole
  text is one word — pass `~pre:(Pre_tokenizer.whitespace_split ())` for the
  old behaviour. Training from `` `Files`` keeps each line's newline, as
  HuggingFace does, so a byte-level model trained from a file learns a token
  for it and blank lines count as a `"\n"` word.
- `initial_alphabet` entries are code points, not bytes:
  `train_bpe ~initial_alphabet:["é"]` now puts `é` in the vocabulary instead
  of the raw byte `"\xc3"`. Each string contributes the code point it starts
  with; empty or invalid entries are dropped.
- `train_bpe` and `train_wordpiece` no longer cap the alphabet at 1000
  characters when `limit_alphabet` is omitted, matching HuggingFace and the
  documented default of keeping every character.
- `train_wordlevel` numbers words after the special tokens instead of reusing
  ids `0..n-1` for both, which produced a vocabulary with two tokens per id;
  special tokens now count against `vocab_size`, as in HuggingFace.
- The `train_*` documentation now matches the code: `init` carries added and
  special tokens but never the model, `show_progress` displays nothing,
  `max_token_length` counts characters and holds a merge back once the joined
  run reaches it.
- `save_pretrained` writes a post-processor HuggingFace can read. The
  `ByteLevel` post-processor was missing `add_prefix_space`, which HuggingFace
  requires alongside `trim_offsets`, so a saved GPT-2 tokenizer failed to load
  at all; `TemplateProcessing` wrote `"pair": null`, which HuggingFace also
  rejects, and now writes the pair template.
- `Post_processor.roberta` honours `trim_offsets` and `add_prefix_space`, which
  it stored and ignored, and `Post_processor.byte_level` takes
  `?add_prefix_space`. Trimming now matches HuggingFace: it counts the space
  marker and whitespace in the encoded token, so a byte-level encoded tab or
  newline keeps its offsets, and a token that is only whitespace loses both
  ends.
- `Post_processor.template` without `~pair` uses HuggingFace's default
  `$A:0 $B:1` instead of raising when a pair is processed, `to_json` writes it,
  and `added_tokens ~is_pair:true` counts that pair rather than the single
  template's special tokens.
- Pre-tokenizers walk byte spans instead of building intermediate pieces:
  `Pre_tokenizer.pre_tokenize` is 1.2–2.1× faster and the byte-level (GPT-2)
  split runs at ~245 MB/s allocating nothing.
- `Pre_tokenizer.metaspace`'s `?replacement` is a `string` defaulting to `"▁"`
  (U+2581), which a `char` could not hold, and must be exactly one character.
  The marker is prepended only when the marked text does not already start
  with one, and `~split:false` reports the offsets of the text as given — both
  matching HuggingFace, which brot diverged from on text already containing the
  marker.
- `Pre_tokenizer.char_delimiter` takes a `string` of one character, so a
  multi-byte delimiter such as `"▁"` now works; HuggingFace's
  `CharDelimiterSplit` allows one.
- `Pre_tokenizer.pre_tokenize` returns no piece for an empty text, as
  HuggingFace does; `Byte_level ~use_regex:false`, `metaspace ~split:false` and
  `split ~pattern:""` used to return one empty piece.
- `Pre_tokenizer.pre_tokenize` no longer raises or reads past the input on
  malformed UTF-8: a truncated sequence, a byte that cannot lead one, and a
  surrogate encoding are each one byte of no category. It used to raise
  `Invalid_argument` on WTF-8 input.
- `Pre_tokenizer.split ~behavior:`Merged_with_previous`` reports the offsets of
  a delimiter that follows another delimiter instead of repeating the previous
  piece's; this matches HuggingFace.
- `Pre_tokenizer.to_json` writes a `Split` pattern as `{"String": …}` and a
  `Metaspace` `prepend_scheme` in lower case, the shapes HuggingFace requires;
  it used to write a bare string and `"Always"`, which HuggingFace refused to
  load. `of_json` reads both, defaults `prepend_scheme`, `split` and
  `Punctuation`'s `behavior` when absent, and reports a clear error for a
  `{"Regex": …}` pattern, which has no equivalent in brot.
- `Normalizer.to_json` writes `BertNormalizer`, the type name HuggingFace uses,
  so a saved tokenizer round-trips unchanged; it previously wrote `Bert`, which
  HuggingFace accepts but rewrites. Reading a `Strip` normalizer with a missing
  `strip_left` or `strip_right` now defaults it to `true`, matching
  `Normalizer.strip`, instead of stripping only on the right.
- `Normalizer.apply_aligned` returns the normalized text together with an
  `alignment` mapping its bytes back to the input, and
  `Normalizer.original_span` reads a span off it. Inserted characters take the
  span of the character they were placed next to and removed ones take none,
  matching what HuggingFace reports, so token offsets can be given in the
  coordinates of the original text.
- BPE tokenization now answers a repeated pretoken from a direct-mapped cache
  seeded with the whole vocabulary. `bpe`'s `cache_capacity` is the slot count
  of that cache (32 bytes a slot, one table per domain), default `262144`
  instead of `10000`; short words merge by a linear rank scan rather than a
  binary heap, which is 2x faster on a miss.
- Fixed a heap overflow in `bpe` with `byte_fallback` and
  `continuing_subword_prefix` or `end_of_word_suffix`: byte fallback spells a
  character out with its affixes, so one source byte becomes several tokens
  and the merge buffers were sized for the bytes. Words of more than a few
  characters corrupted the heap.
- Fixed the placement of `unk_token` around byte fallbacks in `bpe`. A
  fallback no longer lets a pending unknown token out first, so `"za"` with
  `<0x7A>` absent gives the fallback tokens of `a` followed by `<unk>`, as
  HuggingFace does, rather than the reverse.
- Fixed `bpe` reading past the end of a pretoken whose last UTF-8 sequence is
  cut short; with `continuing_subword_prefix` or `end_of_word_suffix` this
  raised `Invalid_argument`. The bytes that remain are now taken as one unit
  and fall through to the byte fallback or the unknown token.
- Loading and saving a tokenizer now carry the BPE model's `byte_fallback`,
  `fuse_unk`, `ignore_merges` and `dropout`. LLaMA and other SentencePiece
  models were dropping `byte_fallback` on load, so every character outside the
  vocabulary became `<unk>` instead of its `<0xNN>` byte tokens, and
  `save_pretrained` wrote the flags back as `false`.
- Decoders rewrite each token instead of joining the list first.
  `Decoder.replace`, `Decoder.strip`, `Decoder.wordpiece` and `Decoder.ctc`
  were collapsing, which stopped a later `Decoder.byte_fallback` in a
  `Decoder.sequence` from ever seeing a byte token — LLaMA decoded `<0x0A>`
  literally.
- `Decoder.ctc` cuts `pad_token` out of a token wherever it occurs rather than
  only dropping tokens equal to it, and drops the tokens left empty:
  `["x<pad>y"]` decodes to `"xy"`.
- `Decoder.strip` takes `~content:string ~start:int ~stop:int`, the counts
  HuggingFace serializes, instead of `~left ~right` booleans; `~content` was a
  `char` and could not hold a marker like `▁`.
- `Decoder.metaspace` takes `~replacement:string` and `~prepend_scheme` instead
  of a `char` and `~add_prefix_space`, and drops every marker in the first
  token rather than one leading space.
- `Decoder.bpe` turns every occurrence of its suffix into the space that
  follows the word, and `~suffix` now defaults to `"</w>"`. It no longer
  inserts a space after a token that has no suffix.
- `Decoder.byte_fallback` decodes a run of byte tokens that is not valid UTF-8
  as one U+FFFD per byte, instead of returning invalid bytes.
- `Decoder.to_json` writes the type names and the `Replace` pattern shape
  HuggingFace reads; the files it produced before were rejected by
  `tokenizers` for `byte_level`, `byte_fallback` and `wordpiece` decoders.
- `Decoder.of_json` reads only HuggingFace's spellings; the brot-only
  `"Byte_level"`, `"Byte_fallback"`, `"Word_piece"` and bare-string `Replace`
  pattern are gone. A tokenizer saved by an earlier brot carries them and must
  be re-saved to load again — those files were never readable by `tokenizers`
  either.
- `Brot.id_to_token` and `Brot.decode` give an added token matched against
  normalized text its normalized form, as HuggingFace does: `id_to_token t 2`
  on LLaMA is `"▁</s>"` while `token_to_id` still takes `"</s>"`, and a `<s>`
  written literally in the input round-trips through encode and decode.
- `train_bpe` now applies `end_of_word_suffix` and `continuing_subword_prefix`
  while learning: the vocabulary gains the affixed characters (`w</w>`) and the
  merges are written over them (`lo w</w>`). A model trained with a suffix
  previously held no suffixed entry at all, so every word-final character
  missed at encode time.
- `train_bpe` now drops characters excluded by `limit_alphabet` from the words
  instead of merging them, counts `max_token_length` in characters rather than
  bytes, settles equally frequent pairs by vocabulary id, and can merge a pair
  a second time when it reappears, recording it once at its later rank. Trained
  vocabularies and merges match HuggingFace's `BpeTrainer` exactly wherever
  that trainer is deterministic.
- `train_bpe` learns merges from an incremental pair index instead of
  recounting every pair each round: a 1 MB corpus trains in 0.03 s instead of
  3.0 s.
- A merge pair listed twice in a `merges.txt` or `tokenizer.json` now takes the
  rank of its last occurrence, as HuggingFace does; the first occurrence used
  to win.
- `Brot.special` is now `Brot.added_token` and the record it builds is
  `added_token`, its `token` field renamed to `content`; `?specials` is
  `?added_tokens` on every constructor and `specials` is `added_tokens`. The
  type covers HuggingFace's added tokens, of which special ones are a subset,
  so the old names described only half of what it holds.
- `add_tokens` takes an `added_token list` and works for every model, not just
  the word-level one: it registers added tokens exactly as passing them at
  construction would, and no longer raises `Invalid_argument`. Added tokens no
  longer enter the model's own vocabulary — they are numbered from the end of
  it, as HuggingFace does — so registering the same token twice no longer
  drifts the identifiers it hands out. To build a model vocabulary, pass
  `vocab` to the constructor.
- `Pre_tokenizer.unicode_scripts` now matches HuggingFace on whitespace and
  unknown scripts. A leading run of spaces used to be emitted as a piece of its
  own; it is now dropped, since the first piece opens at the first script
  change. Only U+0020 and characters of no known script join the surrounding
  run — the other whitespace characters (`\t`, `\n`, U+00A0, U+3000, …) carry
  their own script and split.
- `encode` now splits added and special tokens out of the input ahead of the
  pre-tokenizer and the model, matching HuggingFace: `"a<|endoftext|>b"` with
  GPT-2 gives `[64; 50256; 65]` instead of tokenizing the marker as text. At a
  given position the longest token wins; `~single_word`, `~lstrip`, `~rstrip`
  and `~normalized` on `Brot.added_token` all take effect.
- `Brot.added_token` takes `?special` (default `true`); `?normalized` now
  defaults to `not special`, so `added_token c` matches HuggingFace's
  `add_special_tokens([c])` and `added_token ~special:false c` matches
  `add_tokens([c])`. `decode ~skip_special_tokens:true` drops only the tokens
  with `special` set, so a plain added token survives decoding.
- A `bos_token`, `eos_token` or `pad_token` is now a special token in its own
  right: matched atomically in the input, numbered from the end of the
  vocabulary when the model does not hold it, and skipped when decoding. This
  makes `padding` work with a pad token that is not in the model vocabulary.
  `unk_token` is unaffected — it configures the model's unknown handling and is
  never matched in the input.
- `token_to_id`, `id_to_token`, `vocab` and `vocab_size` now cover added tokens
  the model does not hold; those are numbered from the end of the model
  vocabulary, as HuggingFace does. `added_tokens` reports the same set that
  `to_json` writes, with real ids and `special` flags.
- BPE `end_of_word_suffix` is now appended to the last character of a word
  instead of the first, and a one-character word takes it too;
  `continuing_subword_prefix` goes on every character but the first. Models
  such as CLIP that set a suffix previously produced wrong tokens for every
  word. Byte fallback now covers the affixed character, prefix and suffix bytes
  included.
- `Decoder.wordpiece ~cleanup:true` now applies HuggingFace's detokenization
  cleanup: the space before `.`, `?`, `!`, `,` and the English contractions is
  taken back and `" do not"` becomes `" don't"`, so `["hello"; ","; "world"]`
  decodes to `"hello, world"`. It no longer trims or collapses whitespace.
- `Decoder.ctc ~cleanup:true` now applies the same cleanup to each token before
  replacing the word delimiter, as HuggingFace does. Previously only the
  delimiter was replaced.
- Fix BERT tokenization to match HuggingFace: the `Bert` and `Punctuation`
  pre-tokenizers now treat all 32 printable ASCII non-alphanumerics as
  punctuation. `$ + < = > ^ ` | ~` were missing, so `==` tokenized as one word
  instead of two.
- `Normalizer.bert` now strips only nonspacing marks after NFD, keeping spacing
  and enclosing marks. Stripping every mark dropped the vowel signs of abugidas,
  so `नमस्ते हिन्दी` lost two characters.
- `Normalizer.lowercase` and `Normalizer.bert ~lowercase:true` now apply the
  Unicode lowercase mapping instead of case folding: `ß` and `ﬁ` lowercase to
  themselves rather than expanding to `ss` and `fi`.
- `Normalizer.strip_accents` no longer decomposes to NFD on its own, matching
  HuggingFace's `StripAccents`. Compose it after `Normalizer.nfd` to strip the
  accents of precomposed characters.
- `Normalizer.bert ~clean_text:true` keeps unassigned codepoints instead of
  discarding them as control characters, so they reach the model and become its
  unknown token.
- Fix `encode` returning stale tokens from a previously encoded word, or
  crashing, when a word is made only of characters with no id and the model
  has no `unk_token` or `byte_fallback`. Such a word now yields no tokens,
  matching HuggingFace.
- Fix `encode_batch` returning wrong tokens in rare cases: domains racing on
  the BPE word cache could pair one word's key with another word's tokens, so a
  cache hit returned the wrong ids. Merge scratch buffers are now held per
  domain, so parallel encoding no longer allocates a fresh word and merge queue
  per token.
- Fix GPT-2 (`ByteLevel`) pre-tokenization of whitespace: a run followed by
  text keeps all but its last character, so `"\n\nNot"` splits as `"\n"`,
  `"\n"`, `"Not"` and `"x  y"` as `"x"`, `" "`, `" y"`, as HuggingFace has it.
- Fix the optional leading character of a letter, number or symbol run in that
  same pattern: it is a space, not any whitespace, so `"\tab"` splits as `"\t"`
  then `"ab"`. `add_prefix_space` likewise only skips a leading space.
- Fix letters in that pattern being the Alphabetic property instead of the
  Unicode Letter category, which wrongly joined a combining mark to the letter
  it follows.
- Fix the `Whitespace` pre-tokenizer's word class, which now holds for
  combining marks and connector punctuation and no longer for numbers such as
  `"½"`, matching `\w`.
- Fix `Bpe` emitting any pre-token found in the vocabulary as a single token.
  That shortcut is what `ignore_merges` selects, and it never applies under
  `dropout`; without it the merges decide, and a vocabulary entry no merge can
  build comes out as its decomposition.
- Fix `Bpe` reusing cached merges under `dropout`, which replayed the first
  result for every later occurrence of a word instead of drawing again.
- `Bpe.create` now reads `""` for `continuing_subword_prefix` and
  `end_of_word_suffix` as no affix, which is how tokenizer files spell it: the
  accessors return `None` for those models, and GPT-2 no longer takes the
  allocating affix path when encoding.

### Talon

- New `talon.top`, which installs `Talon.pp` and `Talon.Query.pp` as the
  toplevel printers of tables and queries. Its `Talon_top.observe` and
  `observe_column` observe a table and a column as never changing, since
  columns are immutable. It installs them with `#install_observer` where the
  toplevel has it, as a notebook's runner does, so a session holding a table
  or a column restores after reads that count its nulls.
- `Expr.median` and `Expr.quantile` interpolate as `Nx.quantile` does. Between
  an infinite and a finite value they give the infinity, where they gave NaN,
  and the median of `[-max_float; max_float]` is `0`, where it was `inf`.
- `Column.parse` and `Expr.Temporal.parse`'s `%Y` refuse a signed year in
  `0000` to `9999`, such as `+2024-02-29` or `-0000-01-01`, as their grammar
  excludes. They read them.
- `Talon_arrow.sniff`'s refusal of a field type talon cannot hold reads
  `column "bad" has the Arrow type interval, which talon cannot hold`, where it
  read `column "bad" is a interval`.
- A JSON row that is not an object fails with its text, as a value of another
  type does, and one whose bytes break the syntax fails at the byte that
  breaks it. Both failed at the row's first byte, named by that byte alone.
- `Talon_arrow.sniff` names the column of a type the Arrow format does not
  define, such as a `decimal32` of precision 10, as its interface says:
  `column "d": a decimal of 32 bits has precision 10`. It named only the file.
- `Talon_parquet.with_type`'s refusal of a column of lists names the tensors
  it reads as too, in a record's fields as well: `reads as
  list[list[list[float32]]] (or a tensor over float32 in place of its 1 to 3
  innermost lists)`. It named the lists alone.
- A Parquet read's list, record or tensor column with no null row in a row
  group has no validity, so `Talon.column` takes the batch's column as it is.
  It carried an all-valid validity, which `Talon.column` copied away.
- `Talon_json.file ~format` on a path where no file is gives an `Error` at the
  call, as without a format, where the error came at the first read. The call
  opens nothing, so a named pipe is still read once.
- A JSON value of another type than its column's fails with its text, as the
  `.mli` says: `"\"1.5\"": column "a": a string does not read as float64`. The
  error of `Talon_json.decode`, `source` and `file` gave its place alone.
- `Query.optimize`, a run and `Query.equal` handle a step that a plan
  reaches from several places once for each set of conjuncts, slices and
  columns those places ask of it, and `Query.equal` once per pair of steps,
  where they did once per path to it: the work doubled with each level of
  such steps, as in `q |> append q` repeated.
- A JSON row that is `null` fails naming it null; `Talon_json.decode` and
  `Talon_json.sniff` called it a number. A row that starts with no JSON value
  fails as a syntax error at that byte, where it was also called a number.
- `Expr.Str.regex` names the first byte of a pattern that is not valid
  UTF-8, as it does for every other refusal.
- `Expr.Str.regex` reads a property name or value without an initial `is`,
  as UAX #44's loose matching says: `\p{IsGreek}` is `\p{Greek}`, and
  `\p{isc}` is `\p{C}`. Such names were refused.
- A failure to decode a flat Parquet column chunk names the column, as a
  nested leaf's names its path: `row group 0: bytes 4-48: column "x": the page
  fails its CRC-32 checksum`. In a file of several columns it named only the
  row group.
- `Talon_csv.file ~format` on a path where no file is gives an `Error` at the
  call, as without a format, where the error came at the first read. The call
  opens nothing, so a named pipe is still read once.
- `Talon_csv.encode`'s error for a null in a format of one column without a
  null token gives the null's line when a field or a header name before it
  holds a line break; it counted one line per record.
- In a format of one column, `Talon_csv.encode` writes a null as the first
  null token that is not empty and does not start with a UTF-8 byte order
  mark. With `~nulls:[""; "NA"]` it wrote an empty line, which
  `Talon_csv.decode` skips, so the row was lost; a token led by the mark, as
  the file's first field, read back as text.
- `Talon_csv.encode` quotes a field that starts with a UTF-8 byte order mark.
  Written unquoted as a file's first field, the mark was skipped by
  `Talon_csv.decode`, so the value or the header did not read back.
- Under `Query.slice ~offset ~length` with `offset >= 0`, or `Query.head`,
  with no filter between, `Talon_parquet.source` and `Talon_parquet.file`
  read the first `offset + length` rows alone: the row groups that hold them
  and, of the last, the pages up to the end of its last row, with memory for
  those pages only. A filter the source applies itself still reads whole row
  groups. The first 64 rows of a row group of large images no longer decode
  or hold the whole group.
- `Talon_parquet.with_type` declares a column of `k` nested lists over
  numbers as `Type.tensor dt shape` of `k` dimensions, and one of `k + 1` as a
  list of such tensors; `Talon_parquet.source` and `Talon_parquet.file` then
  read it as one. Each row is checked against the shape, and the first that
  breaks it fails the read, naming its row group, row and list level. A tensor
  `Talon_parquet.encode` wrote now reads back as a tensor.
- `Column.of_tensor`, `Column.of_ragged` and `Column.of_layout` given a dead
  tensor raise naming themselves, where they named `Nx.Repr.array`.
- `Column.of_layout`'s refusal of the offsets of `string` or `binary` names
  `Nx_ragged.v`, which checks them, at the call as under `Rune.jit`; at the
  call it named `Column.of_layout`.
- A function that reads a traced column's bytes, such as `Expr.hash` under
  `Rune.jit`, raises `Expr.hash: the value is traced by Rune.jit`, without
  `Nx.Repr.read:` in the middle.
- `Talon_arrow.encode` and `Talon_parquet.encode` name themselves for a
  traced column they read, where they named `Nx.Repr.read`.
- `Str.regex` compiles a regular expression, RE2 and Perl syntax with UTS #18
  Level 1 semantics for Unicode 18.0.0, matching in time linear in the row:
  `Str.matches` filters by it, `Str.extract` and `Str.find_all` read its
  matches, and `Str.quote` builds patterns from data. A byte-level engine
  splits scalars; here `\w+` on `café` is `café`.
- **Breaking:** `Str.split` and `Str.replace` take a `Str.pattern` instead of
  a literal string: write `Str.split (Str.literal "_")`. With a regex
  pattern, `Str.replace`'s `by` is a template (`$1`, `${name}`, `$$`).
- `Talon_arrow.sniff` no longer refuses a file because of a `decimal` field:
  it reads as in Parquet, undeclared until `Talon_arrow.with_type` gives it
  `float64` or, up to 18 digits, `int64`, and a list, struct or dictionary of
  decimals alike. A negative scale is read.
- A Parquet or Arrow format that declares a decimal `int64` fails on a file whose
  column has another scale, where it read integers meaning other numbers.
- **Breaking:** `Talon_parquet.format` raises `Invalid_argument` on a duration,
  which it wrote as bare `int64` ticks whose unit no reader could recover. Write
  `Expr.cast Type.int64 (Col.span "d")`, its ticks of its own unit, first.
- `Expr.cast` converts between a duration and `int64`: the integer is the
  duration's ticks of its unit, exact for every `int64`, so a duration keeps past
  2^53 ticks what `Temporal.div` would round.
- `Talon_parquet.file` names a file that cannot be mapped once in its error, where
  a mapping failure wrote the path twice.
- New `Source.hive`, a pure decoder of Hive partition paths: one row per path,
  a `path` column and one string column per `key=value` directory, percent-decoded,
  `__HIVE_DEFAULT_PARTITION__` as null. A file name is never a key; a repeated or
  empty key, invalid UTF-8 after decoding, and paths whose keys differ are errors.
  Partition values stay text, typed by the caller.
- New `Kit.union_all`, a list of queries appended at each column's
  `Type.common` over every branch, so the result's types do not depend on the
  order of the branches, and a filter on a column stored at its common type
  reaches every such branch. Its plan is a balanced tree of appends.
- A conjunct over a `derive` or `select` of literals is read as those literals
  and simplified, so a filter on a constant column empties the branches it
  excludes before their sources are opened, and `false || x` reaches the source
  as `x`. Filters mixing constant and file columns, under Kleene's logic for
  null columns, keep their results.
- `Query.optimize` over a left fold of `Query.append` takes work linear in the
  branches, where it was cubic: optimizing 1,000 branches fell from 4.0e9 words
  allocated to under 1e7.
- `Talon_parquet` reads a column chunk whose first page is a type it skips
  before a dictionary page; it raised `Invalid_argument`.
- `Talon_parquet` gathers dictionary-encoded byte strings of one length, such
  as one-byte flags, as rows of that length, instead of copying each word.
- `Query.filter`, and a filter that a Parquet scan applies itself, copy whole
  runs when the rows they keep lie in long runs, instead of gathering each row
  of each column: a filter keeping 98% of its rows costs much less.
- `Kit.longer` and `Kit.wider` reshape tables between wide and long, over the new
  `Expr.list` and `Expr.pivot`. `wider`'s columns are its key's dictionary, so its
  schema needs no data; a value in no cell, or two in one, is a data error.
- `Expr.Str.lower` and `Expr.Str.upper` map text by Unicode 18.0.0's full case
  mappings, with final sigma and without any language's tailoring. A mapping
  can change a row's byte length.
- New `talon.json` library: `Talon_json` reads and writes JSON and NDJSON from
  `Bytesrw` readers, with `sniff`, `format`, `with_type`, `decode`, `source`,
  `file` and `encode`. Objects read as records and arrays as lists, batches
  stream without holding a top-level array, and a value's error names its
  line, column and byte. It adds no dependency.
- `Talon_arrow` reads every dictionary-encoded Arrow column, as its values when
  it cannot be one `categorical` (a dictionary replaced between batches, one
  with a repeat or a null, or one over another type). A column whose rows take
  no bytes, such as `fixed_size_binary(0)`, reads as a tensor of no elements,
  whatever its number of rows; it was refused past eight rows per byte of body.
- `Query.aggregate` streams `var` and `std` over batches in O(groups + a batch)
  memory. Every eager run of them folds each frame's values once, by the shifted
  updating form of Chan, Golub and LeVeque, so their bits depend only on the
  values in row order, and a batching never changes them. A compiled or
  differentiated run keeps a two-pass form, equal within rounding, and a
  `float64` operand under `Rune.jit`, or traced `float64` values under
  `Rune.vmap`, still raise. A traced batch after two untraced batches raises
  `Invalid_argument`.

- `Talon_arrow` reads and writes Arrow IPC files and streams: `Talon_arrow.file`
  and `source` map a file's buffers into columns, with no copy where the layouts
  agree, `encode` writes a query's rows with buffer compression and custom
  metadata, and a file's bytes depend only on its rows and format. Categoricals,
  tensors and extensions read and write; decimals are refused for now.
- `Talon_parquet.format` raises `Invalid_argument`, naming the column, for a
  column whose highest definition level passes the 16 bits that hold a level,
  which wrote a wrong file.
- `Talon_parquet` reports a footer whose counts exceed memory as an `Error` of
  the read, where it raised `Rig.Out_of_memory` or `Out_of_memory`.
- `Talon_parquet` writes Parquet files: `Talon_parquet.encode` runs a query and
  writes its rows in row groups, in a format that `Talon_parquet.format` states
  from a schema, with its codec (Snappy by default) and row-group size. Every
  column type writes, lists, records and tensors as Parquet groups, with
  statistics that talon's reads prune on, and a file's bytes depend only on its
  rows and format.

- `talon.parquet` reads nested columns: `sniff` and `source` read a list, a
  record and a map, null at any level, as `Type.list`, `Type.record` and a list
  of key and value records. Repeated fields, the legacy list shapes of the
  Parquet format, data page v1 and v2 and dictionary pages all follow one
  decoding of a leaf's repetition and definition levels.

- `Expr.window`'s `var` and `std` without `before` keep their digits far from
  zero, as those of other frames do: a running window's scan takes each value
  less its partition's first. Their bits change.
- `Expr.window`'s `var` and `std` with `before` take O(n log n) for n rows
  whatever the window's size, through `Nx.moments_ranges`, instead of
  reducing every window's rows; their bits change. A window that excludes
  its key and has `after` still reduces its rows.
- `Query.aggregate` over several batches holds a state of one row per group
  and at most a batch and the groups so far of held rows, for `rows`,
  `count`, `sum`, `mean`, `min`, `max`, `first`, `last`, `only`, `arg_min` and
  `arg_max`. Its values and failures do not depend on the batches. Other
  outputs block as before.
- `Expr.var` and `Expr.std` of aggregates, gathered windows and `per_list`
  take the rounding of the mean out of the squared deviations (the corrected
  two-pass), so they keep their digits for values far from zero. Their last
  bits change on most data.
- `Expr.std` of float64 values whose squares underflow is no longer `0`, for
  a group of them or a window of them, and `Expr.var`
  of equal values near `max_float` is `0` rather than `infinity`.
- Add `Expr.hash ?seed`: a frozen, per-kind xxHash64 of each row's value,
  defined for every width, float, date, time, text, null and record.
- Add `Kit.shuffle`, `Kit.sample` and `Kit.folds` from `Expr.hash`, each with
  a pinnable seed. `folds` balances groups by the quantile of their hash rank.
- Add `Kit.time_range`, half-open and counted from `start` with no drift;
  `Talon.to_dense` and `Talon.of_dense`, zeros under absent cells; and
  `Expr.Temporal.div`, the float ratio of two durations.
- `Talon_csv` sizes its scanner's arrays once per batch instead of doubling
  them, from the batch's line feeds and first record's width: decoding a 147 KB
  column of 2^14 rows allocates 69k words instead of 224k, and a decode of two
  rows none in the major heap.
- Add `Query.unnest`, which turns list columns into rows, zipping several.
  A null or empty list gives no row unless `~keep_empty:true`; lists of unequal
  lengths are a data error.
- Add `Expr.record`, `Expr.field` and `Expr.within`, which build, read and
  spread record columns, and `Expr.collect`, which gathers a frame's values
  into a list.
- Breaking: time zones leave column types. A datetime column holds instants
  (`Type.instant`, printed `datetime[us, UTC]`) or wall clocks (`Type.wall`,
  `datetime[us]`); `Type.datetime ?zone` is gone, `Time.stamp` and
  `Type.Datetime` are indexed by a phantom clock, and `Kind`, `Col` and `Expr`
  gain `wall`. An instant compared with a wall-clock literal no longer
  compiles, and `Kind.instant` reads UTC columns only: a wall-clock column read
  as `Col.instant`, or the reverse, is now a problem at binding.
- Breaking: `Temporal.field`, and `Temporal.floor` and `Temporal.offset` by a
  calendar step, read wall clocks only; an instant is a problem naming
  `Temporal.wall`. An exact step still moves an instant.
- Add `Temporal.wall`, an instant's reading on a zone's clock; `Temporal.localize
  ~ambiguous ~gap`, a wall clock's instant, both policies required; and
  `Temporal.localize_ordered`, which reads a repeated hour from a frame's row
  order at a cadence at or below the fold's length.
- Add `Tz.fixed`, a zone of one offset, and `Tz.equal`. Past a zone's last
  transition, `Tz.offset_s` and `Tz.local` no longer rebuild its rule per call.
- Add `Expr.per_list ls r`, the reduction `r` over the elements of each row's
  lists, read in lockstep and beside the row's columns: `per_list [ "t" := ts ]
  (mean (t -. shift 1 t))`. A null list gives null. It streams.
- `Expr.mean` of integers of at most 32 bits sums exactly in each frame of
  fewer than 2^31 values, however many rows its batch holds, and a duration
  `sum` over 2^31 values or more no longer wraps to a wrong value.
- Add `Kit.join_asof`, which pairs each left row with the last right row at or
  before its key, the first at or after it, or the nearer of the two by exact
  distance, within equal `~by` keys. Ties follow the right side's order.
- Add `Kit.merge_intervals`, `Kit.intersect_intervals` and
  `Kit.subtract_intervals`, set operations on periods that return them sorted,
  disjoint and not touching, each period starting at its lesser value, as
  `Join.overlaps` reads it. A zero-length period adds nothing to a set.
- `Expr.var` and `Expr.std` are infinite only where the result passes
  `max_float`. A sum of the values or of their squared deviations that
  overflowed made them infinite, and a running `Expr.window` of them over a
  null among values past 1.3e154 gave NaN.
- Add `Expr.window`, a reduction over each row's window: the rows of its frame
  whose key, `~on`'s value or the row's place, lies within `~before` and
  `~after` of the row's, the row's key left out with `~exclude_key:true`.
  `Kit.cumulative`, `Kit.fill_forward`, `Kit.fill_backward` and
  `Kit.interpolate` compose it.
- `Expr.min` and `Expr.max` of an integer or `bool` column fold its values in
  one pass, and `mean`, `var`, `std`, `sum` and `count` of one column in one
  `aggregate` share its count, sums and mean. H2O group-by q07 takes 26% fewer
  instructions, q09 10%.
- `Join.lt`, `Join.le`, `Join.gt`, `Join.ge`, `Join.inside` and
  `Join.overlaps` join on order and time: a join keeps the pairs its
  condition holds on, comparing as `Expr` does and reading `overlaps` as
  SQL-92's OVERLAPS. A join sorts one side by one column and reads only
  the pairs that column's bounds allow, so spikes in trial windows read the
  spikes in each window.
- A Parquet source applies a filter on one `string` or `binary` column as it
  reads, once per value of a dictionary-encoded column chunk, and answers
  `Source.Exact` for it, so the filter leaves the plan. Reads also decode
  dictionary indices, definition levels and Snappy pages faster.
  Decision-support query 19 at scale factor 1 takes 1.9 billion instructions
  where it took 3.5, query 12 2.1 where 3.0, query 5 2.7 where 3.2 and query 1
  5.0 where 5.4.
- Add `Source.Pred.filter`, a source's predicate as the filter it means, so
  that a source can apply a conjunct it answers `Exact` with talon's own
  evaluator.
- A list column takes each row's elements, and their nulls, as one run at
  every depth in `Talon.take`, a join, a filter or a sort, where it built a
  position for each element, and reads none of the rows it does not take: a
  take of 2^10 of 2^18 rows of a `list[string]` runs 0.55 million
  instructions where it ran 9.2, and of 2^18 rows of a `list[int64]` half.
- An equality join numbers its keys without each group's first row and
  count, and counts and orders only the right rows whose key a left row
  has: decision-support query 5 at scale factor 1 runs 3.3 billion
  instructions where it ran 4.1, and query 3 3.1 where 3.6.
- Filtering text by a literal or `Expr.is_in`, and reading dictionary-encoded
  Parquet text, run faster: decision-support query 19 at scale factor 1 takes
  3.7 billion instructions where it took 4.7, and query 12 3.1 where 3.7.
- A join to distinct right keys reads each left row's match with one gather,
  and a left join whose rows match once at most keeps the left's columns
  uncopied: H2O join question 3 at 10^7 rows runs 2.4 G instructions, not 7.8.
- Gathering text (a join's output, a filter, a sort, `Talon.take`) copies
  each row's bytes once: decision-support query 2 at scale factor 1 runs
  1.6 billion instructions where it ran 4.7, and each bench row that
  gathers a text column allocates 1,052 fewer words.
- A group-by on one text, tensor, list or record column without nulls
  takes its groups from `Nx_ragged.unique`, in place of two segment
  scatters over its ids: H2O group-by q01 at 1e6 rows takes 111
  instructions a row where it took 148.
- Reading text from Parquet, and `Column.of_layout` on text, check the
  offsets once, through the ragged array they make, and the UTF-8 of all
  rows at once when their bytes are ASCII: decision-support query 19 at scale
  factor 1 runs 4.9 billion instructions a run where it ran 6.3, and query 12
  3.8 where it ran 4.7. Text offsets that `Column.of_layout` refuses name the
  offset that is out of place, as in `offset 2 is 1, below the 2 before it`.
- `Expr.mean` of integers of at most 32 bits sums them exactly in int64
  and rounds the sum once, so a mean of many large values no longer
  carries a float64 sum's rounding; where that sum was exact the result is
  the same. Group-bys number a lone key column without copying it, and
  find each group's first row by a segment minimum. With nx's integer
  segment sums and row takes, H2O group-by q04 at 1e7 rows takes 35 ms
  where it took 56 on fudge's 14 threads, and q01 61 where it took 86.
- Group-bys, joins, `distinct` and `n_unique` number their keys in one pass
  over them through `Nx.unique`'s hash or direct table, in place of a sort:
  at a million rows, H2O group-by q01 takes 317 instructions a row where it
  took 547, and q10 1,604 where it took 3,112.
- Reading Parquet runs a sixth of the major collections it ran (309 to 54 on
  decision-support q06 at scale factor 1): columns, and the arrays of
  `Talon_csv` text columns, text kernels, `Column.parse` and `Column.print`,
  are host arrays that pace the collector by the program's memory, where a
  bigarray paced it by the OCaml heap alone. A Parquet source reuses its
  decompression buffer across reads.
- `Expr.is_in` over at most eight texts compares the rows' bytes with each
  text instead of coding the column, which sorted it: decision-support
  queries 12 and 19 take less than half the instructions. Parquet reads
  unpack bit-packed dictionary indices with one load per value, aggregates
  take counts and means from their groups' sizes, and nullable integer keys
  are numbered without a sort.
- A comparison of a text column with a text of one row gives its null rows
  the bits a comparison of two columns gives them, so that a result's layout
  no longer depends on how its input is batched.
- `Str.trim` removes Unicode white space at both ends of text, and
  `Str.concat` joins texts with a separator.
- `Temporal.field` of a datetime within a day of its least tick read a day
  near its greatest: the first instant of a datetime[ns] read as 2262.
  `Temporal.floor` there gave a time of that day; a period that starts below
  the least tick is now a data error.
- `Expr.cast` converts between dates and datetimes without a zone, a datetime
  becoming the day it falls on, and between clocks and durations.
- `Expr.cut` gives the bin of a value among ascending edges, as an index,
  null outside them.
- Queries run under `Rune.grad`, and under `Rune.jit` and `Rune.vmap` where
  every size a step computes follows from its inputs' sizes; `Query.run` and
  `Talon.column` raised there. Steps such as `filter` raise at a trace.
- **Breaking:** `Column.of_tensor`, `to_tensor`, `validity`, `ragged`,
  `of_ragged`, `layout`, `Talon.take`, `Talon.to_tensor`, `Kind.tensor`,
  `Type.tensor` and `Expr.fn` use `Nx.host` values, as columns are host data.
- `Expr.nx` and `nx2` run each map nx performs in one pass, so fused functions
  such as `Nx.fma`, `Nx.hypot` and `Nx.acosh` lift. A refusal names the
  function: `performs Nx.sum`.
- `Talon_parquet` reads compressed pages with `lz`. A page that fails to
  decompress reports the kind of error (malformed, truncated, output too
  long, unsupported) and the byte of the page's compressed data where it
  happened; a page that decodes short of its header's size says how many
  bytes it produced.
- On Windows, `Column.parse`, `Expr.Str.parse` and `talon.csv` read a float as
  the nearest value of its type, as elsewhere. msvcrt's strtod misread some
  float64 texts near a power of two, and texts close to halfway between two
  `float32` or `float16` values rounded the wrong way. A float text of more
  than 15 digits or a far exponent no longer goes through strtod, and reads
  in about 0.6 of the time.
- On Windows, a table shows its floats with two exponent digits and rounded
  once, ties to even (`1.00000e+16`, not `1.00000e+016`), as on other systems.
  `Expr.pp` writes a float literal in the text `Column.print` writes, with a
  point when it has neither point nor exponent: `1e20` is
  `100000000000000000000.`, which was `1e+20`.
- **Breaking:** `Talon_parquet.sniff` and `source` take a `Rig.Buffer.t`; open
  a file with `Rig_disk.of_file`.
- `talon.parquet` decodes definition levels and booleans straight into bits
  and puts a page's values on its rows in one C pass: a 2^20-row file of
  nullable columns reads in 0.6 of the time.
- **Breaking:** a `bool` column stores its values as `Nx.bit`:
  `Column.to_tensor Nx.bit` and `Column.ragged Nx.bit` read them, and
  `Nx.cast Nx.bool` gives bytes. `Column.of_tensor` shares a 1-D `bit`
  tensor and packs a `bool` one.
- A column's validity is an `Nx.bit_t` (`Column.validity`, `of_tensor`,
  `of_ragged`, `layout`), and its null count is read at the first
  `Column.null_count`, then kept: derived columns, filters, takes and joins
  read no count, and a filter gathers each validity once. A validity may have
  no null. The values under a null are unspecified, so a reader of
  `Column.layout` masks them; `Query.optimize` changes no value and no null.
- **Breaking:** talon is rewritten, and the previous API (`Col`, `Row`, `Agg`,
  `pp_display`, `to_html` and the old `Talon_csv`) is removed. A `Talon.t` holds
  typed columns in Arrow layouts over nx buffers, with nulls as validity, never
  as sentinels. A `Talon.Query.t` is built by verbs (`select`, `filter`,
  `sort`, `slice`, `aggregate`, `join`, `append`, `derive`) over expressions
  `('a, 's) Talon.Expr.t`, whose type says whether they hold a value per row or
  per group. Each verb checks its input's schema when applied and reports every
  problem at once, before any data is read; `Query.run` runs the plan as nx
  operations over batches.
- The rewrite fixes the old talon's wrong answers: duplicates and pivots
  compared rows by their printed text, `sort_values` put nulls first,
  `cumsum`, `diff` and `shift` dropped nulls, and the CSV reader split lines
  before quotes, read `0` and `1` as booleans and read a bad field as null.
  `talon.csv` now reads RFC 4180 strictly, fails with the line and column of a
  bad field, and writes with `Talon_csv.encode`.
- Add `talon.parquet`, which reads flat Parquet files mapped in memory, with
  row-group pruning from statistics.
- Later releases add windows, `ewm` and `cut`; ordered, as-of and interval
  joins; zoned time; hashing, sampling and folds; nested columns, `unnest`
  and records; Parquet writing; Arrow IPC and JSON; and Unicode case
  mapping.

### Quill

- An answer whose value displays, such as a figure, stores `val f : Hugin.t =`
  without a trailing space and no empty `output` after the figure: the text
  before a display drops the blanks that end it, and the display takes the
  line feed after it.
- An island whose `ResizeObserver` resizes what it observes keeps its frame:
  the browser's resize-loop notification is not an error the island raised.
- Add islands: an `html {.island}` block after a captioned cell runs on the
  page in a sandboxed frame in place of the cell's figure, from the JSON the
  cell displayed with the new `Quill.data`, stored as `NAME.figures/HEX.json`.
- Cells' answers, exceptions and errors name a wrapped library's public module
  where the compiler names its alias module: `Lib__.M.t` and `Lib__M.E` print
  as `Lib.M.t` and `Lib.M.E` when the cell's `Lib.M` is an alias of that module.
- Cells see each library as its installed toplevel does, including the
  libraries a runner links only because another requires them: a private
  module is unbound, and a type defined as one of its types prints as
  `<abstr>`.
- When done with a runner, quill closes its requests and lets it exit, so the
  `at_exit` functions of its cells run, such as one that removes a temporary
  directory. It kills a runner still running 2 seconds later, and kills it at
  once when quill is told to stop.
- `quill.runner.boot` initializes a runner from C data its build links,
  which `quill-interfaces --c` writes, so a runner needs no library of its
  own.
- `Quill_html.natural_width` measures an SVG or PNG, so a site's `link`
  function gives authored figures their width, and phones keep their text
  legible as on quill's own pages.
- Code in a table cell no longer breaks mid-word: a table too wide for its
  column scrolls in its box, shaded at the edge where more lies, as a
  displayed formula is.
- Tables read as GitHub reads them: a table's second row alone can be its
  delimiter row, blanks around its dashes included (`| --- |`), and a row of
  dashes in the body stays data.
- A heading's anchor follows GitHub's rule for every character: lowercase,
  then letters, marks, numbers, spaces, `-` and `_` kept, so `z = ±1` is
  `z--1` and links to headings work on GitHub and on quill's pages alike.
- `quill.css` colours follow the `color-scheme` of the element of class
  `quill`, so a site keeps pages dark on screens with
  `@media screen { .quill { color-scheme: dark } }`;
  its root rule yields to a site's rules on the root, and a browser without
  `light-dark()` shows the light colours.
- `#install_instances M.f`, for `f : unit -> t list` and a type `t` with an
  observer, makes the runner observe the values `f` lists wherever it meets
  them, in closures and below abstract types too. `rig.top` lists the
  devices, so an edit below a cell that binds a Hugin figure, or a closure
  holding a tensor, no longer runs again from that cell.
- **Breaking:** quill is rewritten around notebooks that are pages. A
  notebook is a Markdown file whose ```` ```ocaml {.run} ```` blocks are
  cells. `quill run FILE…` stores each cell's outputs under it, figures in
  `NAME.figures/`, and a stamp on the last line; `quill check FILE…` fails
  when a run would change the file; `quill html` writes a page, or a book's
  site from an `index.md` that lists its chapters, without running cells;
  `quill open FILE` serves a live page that reruns from the first changed
  cell on save.
- **Breaking:** A notebook's first cell declares its libraries with
  `#require "LIB"`, and its cells run in a runner that links exactly those,
  which quill builds and caches or `--runner EXE` names. quill builds a
  runner with the `dune` on `PATH` at run time and the `quill-interfaces`
  executable it installs; a notebook that declares no library runs in quill
  itself and needs neither. quill no longer loads raven's packages and their
  printers into every notebook; the `LIB.top` of each library the runner
  links, declared or required by a declared one, installs its own.
- Math is written `` $`…`$ `` inline and as a ```` ```math ```` fence, and
  pages draw it as MathML in a bundled subset of STIX Two Math. Math between
  bare dollars is an error. KaTeX and its CDN are gone.
- **Breaking:** Removed: the terminal notebook and REPL (`quill`,
  `quill FILE`), `quill serve` (now `quill open`, without `--port` or
  directories), `quill build` (now `quill html`), `quill clean`, `quill.conf`
  projects, and `quill run`'s printing to standard output (now `check`),
  `--inplace` (the default), `--watch` (now `quill open`), `--prelude` (now
  the first cell's `#require`s) and `--figures` (always). The libraries
  `quill.markdown`, `quill.project`, `quill.top`, `quill.tui`,
  `quill.server`, `quill.book` and `Quill`'s `Cell`, `Doc`, `Kernel`, `Eval`
  and `Session` are removed. `quill` is now what cells call (`Quill.Input`),
  beside `quill.doc`, `quill.html`, `quill.math`, `quill.runner`,
  `quill.protocol` and `quill.cli`.
- `quill open` is not supported on Windows, where `quill serve` ran.
  `quill run`, `check` and `html` are.
- **Breaking:** quill needs OCaml 5.5, where it built on 5.4: the runner
  counts domains with `Domain.count`.
- quill depends on cmarkit 0.4.0 and cmdliner 2.0.0 or later, and no longer
  on ocamlfind, bytesrw, jsont, mosaic, matrix, toffee or tree-sitter.
- quill reads no old marker. To migrate a notebook, delete its stored
  outputs and run `quill run`:
  - `<!-- quill:cell id="…" -->` goes; `{.run #id}` anchors a cell's figure.
  - `<!-- quill:output -->`…`<!-- /quill:output -->` and
    `<!-- out:stdout -->` become the `output` and `error` fences a run
    writes after the cell.
  - `<!-- out:display MIME -->` becomes an image of `NAME.figures/` in the
    cell's outputs, and `<!-- quill:figures … -->` goes.
  - `$x$` and `$$x$$` become `` $`x`$ `` and a ```` ```math ```` fence.
  - A `quill.conf` table of contents becomes a book's `index.md`.

## [1.0.0~alpha3] - 2026-03-14

This release reshapes raven's foundations. Every package received API
improvements, several were rewritten, and two new packages — nx-oxcaml and
kaun-board — were built as part of our Outreachy internships.

### Highlights

- **Unified tensor type** — `Nx.t` and `Rune.t` are now the same type.
  Downstream packages no longer need to choose between them or convert at
  boundaries. Rune is now a pure transformation library (grad, vjp, vmap)
  over standard Nx tensors.
- **nx-oxcaml** (new, Outreachy) — Pure-OCaml tensor backend using OxCaml's
  unboxed types and SIMD intrinsics. Performance approaches the C backend —
  in pure OCaml.
- **kaun-board** (new, Outreachy) — TUI dashboard for monitoring training
  runs in the terminal. Live metrics, loss curves, and system stats.
- **quill** — Rewritten from the ground up with two interfaces: a terminal UI
  with syntax highlighting and code completion, and a web frontend via
  `quill serve` with a CodeMirror 6 editor, WebSocket-based execution,
  autocompletion, and diagnostics.
- **brot** — The tokenization library formerly known as saga. Complete rewrite
  with a cleaner API. [1.3-6x faster than HuggingFace Tokenizers](packages/brot/bench/)
  on most benchmarks.
- **nx** — Redesigned backend interface, RNG with effect-based scoping.
  Einsum **8-20x** faster, matmul dispatch at BLAS parity with NumPy.

### Breaking changes

- **nx**: Redesigned backend interface with new `Nx_buffer` type. Removed
  `nx.datasets` library. Moved NN functions to Kaun (use `Kaun.Fn`). Renamed
  `im2col`/`col2im` to `extract_patches`/`combine_patches`. RNG uses
  effect-based implicit scoping instead of explicit key threading. Removed
  in-place mutation operations (`ifill`, `iadd`, `isub`, `imul`, `idiv`,
  `ipow`, `imod`, `imaximum`, `iminimum` and `_s` variants). Removed
  `Symbolic_shape` module; shapes are concrete `int array` throughout.
  Removed `Instrumentation` module.
- **rune**: `Rune.t` no longer exists — use `Nx.t` everywhere. `Rune` no
  longer re-exports tensor operations; use `open Nx` for tensor ops and
  `Rune.grad`, `Rune.vjp`, etc. for autodiff. Remove any `Rune.to_nx` /
  `Rune.of_nx` calls. Removed `enable_debug`, `disable_debug`, `with_debug`;
  use `Rune.debug f x` instead.
- **rune**: Removed JIT/LLVM backend. This will come back in a future
  release with a proper ML compiler.
- **kaun**: Rewritten core modules API, datasets, and HuggingFace integration.
  Removed `kaun-models`.
- **brot**: Renamed from saga. Rewritten API focused on tokenization.

### Nx

- Unify `Nx.t` and `Rune.t` into a single tensor type. A new `nx.effect` library (`Nx_effect`) implements the backend interface with OCaml 5 effects: each operation raises an effect that autodiff/vmap/debug handlers can intercept, falling back to the C backend when unhandled. `Nx.t` is now `Nx_effect.t` everywhere — no more type conversions between Nx and Rune.
- Make transcendental, trigonometric, and hyperbolic operations (`exp`, `log`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `erf`, `sigmoid`) polymorphic over all numeric types including complex, matching the backend and effect definitions.
- Make `isinf`, `isfinite`, `ceil`, `floor`, `round` polymorphic (non-float dtypes return all-false/all-true or no-op as appropriate).
- Redesign backend interface with more granular operations (e.g. dedicated unary and binary kernels). This improves performance by letting backends optimize individual ops directly, and prepares for the JIT pipeline which will decompose composite operations at the compiler level instead of the frontend.
- Rewrite `Nx_buffer` module with new interface. The backend now returns `Nx_buffer.t` instead of raw bigarrays.
- Add new C kernels for unary, binary, and sort operations, and route new backend ops to C kernels.
- Add scipy-style `correlate`, `convolve`, and sliding window filters.
- Generalize `unfold`/`fold` to arbitrary leading dimensions.
- Remove neural-network functions from Nx (softmax, log_softmax, relu, gelu, silu, sigmoid, tanh). These now live in `Kaun.Fn`.
- Rename `im2col`/`col2im` to `extract_patches`/`combine_patches`.
- Remove `nx.datasets` module. Datasets are now in `kaun.datasets`.
- Simplify `Nx_io` interface. Inline vendor libraries (safetensors, and npy) directly into nx_io.
- Move the `Rng` module from Rune into Nx with effect-based implicit scoping. Random number generation uses `Nx.Rng.run` to scope RNG state instead of explicit key threading.
- Reduce matmul dispatch overhead to reach BLAS parity with NumPy.
- Fix Threefry2x32 to match the Random123 standard.
- Fix `save_image` crash on multi-dimensional genarray.
- Pre-reduce independent axes in einsum to avoid OOM on large contractions.
- Make Nx backends pluggable via Dune virtual libraries. The new `nx.backend` virtual library defines the backend interface, with the C backend (`nx.c`) as the default implementation. Alternative backends (e.g., `nx-oxcaml`) can be swapped in at link time. The `Nx_c` module is renamed to `Nx_backend`.
- Fix `.top` libraries failing to load in utop with "Reference to undefined compilation unit `Parse`".
- Fix OpenMP flag filtering in `discover.ml`: strip `-Xpreprocessor -fopenmp` as a pair on macOS to prevent dangling `-Xpreprocessor` from consuming subsequent flags and causing linker failures. (@Alizter)
- Add missing bool→low-precision cast support (f16/bf16/fp8) in the C backend.
- Add UInt32/UInt64 dtypes, rename complex dtypes to Complex64/Complex128, and drop Complex16/QInt8/QUInt8/Int/NativeInt as tensor element dtypes.
- Remove in-place mutation operations (`ifill`, `iadd`, `isub`, `imul`, `idiv`, `ipow`, `imod`, `imaximum`, `iminimum` and `_s` variants). Use functional operations instead.
- Remove `Symbolic_shape` module; shapes are now concrete `int array` throughout.
- Remove `Instrumentation` module. Nx no longer wraps operations in tracing spans. Debugging tensor operations is handled by Rune's effect-based debug handler.
- Fix critical correctness issue in fancy slicing (`L`) where permutations were ignored if the number of indices matched the dimension size (e.g., `slice [L [1; 0]] x` returned `x` unmodified).
- Rewrite `slice` implementation to use `as_strided` for contiguous operations, reducing overhead to **O(1)** for view-based slices and separating gather operations for better performance.
- Optimize `set_slice` by replacing scalar-loop index calculations with vectorized coordinate arithmetic, significantly improving performance for fancy index assignments.
- Improve `einsum` performance **8–20×** with greedy contraction path optimizer (e.g., MatMul 100×100 f32 207.83 µs → 10.76 µs, **19×**; BatchMatMul 200×200 f32 8.78 ms → 435.39 µs, **20×**)
- Rewrite `diagonal` using flatten + gather approach instead of O(N²) eye matrix masking, reducing memory from O(N²) to O(N)
- Improve error messages for shape operations (`broadcast`, `reshape`, `blit`) with per-dimension detail and element counts.

### nx-oxcaml (new)

New pure-OCaml tensor backend that can be swapped in at link time via Dune virtual libraries. Uses OxCaml's unboxed types for zero-cost tensor element access, SIMD intrinsics for vectorized kernels, and parallel matmul. Performance approaches the native C backend — in pure OCaml. Supports the full Nx operation set: elementwise, reductions, matmul, gather/scatter, sort/argsort, argmax/argmin, unfold/fold, pad, cat, associative scan, and threefry RNG. (@nirnayroy, @tmattio)

### Rune

- `Rune.jit`'s Numerics table states `Nx.log_softmax`'s bound,
  `(β + |d| + (2L + 2) ln n + 2E + 1) u + u|r|`, as it does `Nx.softmax`'s.
- Unify tensor types: `Rune.t` is now `Nx.t`. Rune no longer re-exports the Nx frontend — it is a pure transformation library exporting only `grad`, `grads`, `value_and_grad`, `vjp`, `jvp`, `vmap`, `no_grad`, `detach`, and debugging/gradcheck utilities. All tensor creation and manipulation uses `Nx` directly.
- Remove `Tensor` module and `Nx_rune` backend. Effect definitions moved to the new `nx.effect` library shared with Nx.
- Remove `Rune.to_nx` / `Rune.of_nx` (no longer needed — types are identical).
- Remove `Rune.enable_debug`, `Rune.disable_debug`, `Rune.with_debug`. Use `Rune.debug f x` to run a computation with debug logging enabled.
- Remove JIT compilation support from Rune. The `Rune.Jit` module and LLVM/Metal backends have been removed and will be re-introduced later as a standalone package.
- Update to new `Nx_buffer.t` type.
- Propagate new backend operations through effects and autodiff.
- Rewrite `Autodiff` module to fix critical JVP correctness issues, enable higher-order derivatives (nested gradients), and introduce `vjp` as a first-class primitive.
- Fix pointer-based hashing in autodiff, correcting nested JVP handler behavior.
- Add autodiff support for `as_strided`, enabling gradients through slicing and indexing operations
- Add autodiff support for `cummax` and `cummin` cumulative operations
- Add autodiff support for FFT operations
- Add autodiff support for some linear algebra operations: QR decomposition (`qr`), Cholesky decomposition (`cholesky`), and triangular solve (`triangular_solve`).

### Kaun

- Simplify and redesign the core API for better discoverability and composability. Layers, optimizers, and training utilities now follow consistent patterns and compose more naturally.
- Add `Fn` module with `conv1d`, `conv2d`, `max_pool`, `avg_pool` — neural network operations that were previously in Nx now live here with a cleaner, more focused API.
- Redesign datasets and HuggingFace integration with simpler, more composable APIs.
- Remove `kaun-models` library. Pre-built models now live in examples.
- Reinitialize dataset each epoch to avoid iterator exhaustion (#147, @Shocker444, @tmattio)

### kaun-board (new)

TUI dashboard for monitoring training runs in the terminal. Displays live metrics, loss curves, and system stats. Extracted from kaun's console module into a standalone package. (#166, #167, #170, @Arsalaan-Alam)

### Brot

- Rename the library from saga to brot.
- Simplify brot to a tokenization-only library. Remove the sampler, n-gram models, and I/O utilities. The sampler is rewritten with nx tensors and moved to `dev/mimir` as the seed of an experimental inference engine.
- Merge `brot.tokenizers` sub-library into `brot`.
- Remove dependency on Nx.
- Use `Buffer.add_substring` instead of char-by-char loop in whitespace pre-tokenizer.
- Compact BPE symbols in-place after merges, avoiding an intermediate array allocation.
- Replace list cons + reverse with forward `List.init` in BPE `word_to_tokens`.
- Use pre-allocated arrays with `Array.blit` instead of `Array.append` in encoding merge and padding, halving per-field allocations.
- Avoid allocating an unused `words` array in post-processor encoding conversion.
- Reduce WordPiece substring allocations from O(n²) to O(n) per word by building the prefixed candidate string once per position.
- Add `encode_ids` fast path that bypasses `Encoding.t` construction entirely when only token IDs are needed.
- Add ASCII property table for O(1) character classification in pre-tokenizers, replacing O(log n) binary search for `is_alphabetic` (600 ranges), `is_numeric` (230 ranges), and `is_whitespace` (10 ranges). Yields 12-27% speedup on encode benchmarks with ~30% allocation reduction.
- Add inline ASCII fast paths in all pre-tokenizer loops, skipping UTF-8 decoding and using `Buffer.add_char` instead of `String.sub` for single-byte characters. Combined with the property table, yields 20-30% total speedup and 36-55% allocation reduction vs baseline.
- Parallelize batch encoding with OCaml 5 domains.
- Optimize BPE merge loop with open-addressing hash, flat arrays, and shift-based heap.
- Add trie-based WordPiece lookup and normalizer fast path.
- Remove dependency on `str` library.
- Generate unicode data offline, removing runtime dependency on `uucp`.
- Remove unused `Grapheme` module. Grapheme cluster segmentation is not needed for tokenization.
- Remove `uutf` dependency in favour of OCaml `Stdlib` unicode support.

### Fehu

- Simplify and redesign the core API. Environments and training utilities now follow consistent functional patterns that are easier to use and compose.
- Remove `fehu.algorithms` — fehu now only depends on rune, and users bring their own algorithms. Examples provided for well-known RL algorithms like DQN and REINFORCE.

### Sowilo

- Cleaner public API — internal implementation split into focused submodules while the public surface stays small.
- Faster grayscale conversion, edge detection, and gaussian blur.

### Quill

Rewritten from the ground up. Terminal UI with syntax highlighting, code completion, and a compact single-line footer. Web frontend via `quill serve` with a CodeMirror 6 editor, WebSocket-based execution, autocompletion, and diagnostics. Markdown notebook format shared across both interfaces.

Interactive REPL: `quill` with no file argument launches a toplevel with syntax highlighting, tab completion, persistent history, smart phrase-aware submission, and piped mode.

### Hugin

Rewritten from the ground up with a declarative, composable API. Plots are
built by combining inert mark descriptions (`line`, `point`, `bar`, `hist`,
`heatmap`, `contour`, `errorbar`, etc.) with `layers`, decorating them
(`title`, `xlabel`, `legend`, etc.), and laying them out (`grid`, `hstack`,
`vstack`). A compilation pass resolves data to a Scene IR that separate
backends render.

- New declarative specification API replacing the imperative figure/axes/artist
  architecture. Marks compose with `layers`, decorations chain functionally,
  and grid layouts nest arbitrarily.
- **ucairo** — Minimal Cairo FFI bindings (36 C stubs) replacing the `cairo2`
  opam dependency.
- Dual-backend rendering: Cairo (PNG, PDF, interactive SDL window) and SVG from
  a shared Scene IR.
- OKLCH perceptual color space with `Color.oklch`, `Color.hex`, named CSS
  colors, and alpha support.
- Curated colormaps (`Cmap.viridis`, `plasma`, `inferno`, `magma`, `cividis`,
  `turbo`, `coolwarm`, `spectral`).
- Theme system with `light`, `dark`, and `minimal` presets.
- Linear, log, and symlog axis scaling with automatic tick generation.
- Legend placement with configurable location and multi-column layout.
- Interactive `show` with SDL window resizing, Escape/Q to close.
- Rewritten examples and documentation.

### Talon

- Remove `jsont`, `bytesrw`, and `csv` dependencies from Talon. CSV support is now built-in via the `talon.csv` sub-library with a minimal RFC 4180 parser.
- Remove `talon.json` sub-library.

## [1.0.0~alpha2] - 2025-11-03

We're excited to announce the release of Raven 1.0.0~alpha2! Less than a month after alpha1, this release notably includes contributions from Outreachy applicants in preparation for the upcoming _two_ internships.

Some highlights from this release include:

- NumPy-compatible text I/O with `Nx_io.{save,load}_text`
- Lots of new functions in Nx/Rune, including neural-net ones `dropout`, `log_softmax`, `batch_norm`, `layer_norm`, and activation functions like `celu` and `celu`, and generic ones like `conjugate`, `index_put`, and more.
- Addition of `.top` libraries for `nx`, `rune`, and `hugin` that auto-install pretty-printers in the OCaml toplevel. You can run e.g. `#require "nx.top"`.
- Addition of a visualization API in Fehu via the new `fehu.visualize` library, supporting video recording.
- Redesign of Kaun core datastructure and checkpointing subsystem for complete snapshotting.
- Many, many bug fixes and correctness improvements.

We've also made numerous performance improvements across the board:

- Nx elementwise ops: 5–50× faster (e.g., Add 50×50 f32 88.81 µs → 1.83 µs, **48×**; Mul 100×100 f32 78.51 µs → 2.41 µs, **33×**).
- Nx conv2d: **4–5×** faster on common shapes; up to **115×** on heavy f64 batched cases (e.g., B16 C64→128 16×16 K3 f64 1.61 s → 13.96 ms).
- Rune autodiff: **1.2–3.7×** faster on core grads (e.g., MatMulGrad Medium 34.04 ms → 11.91 ms, **2.86×**; Large 190.19 ms → 50.97 ms, **3.73×**).
- Talon dataframes: big wins in joins and group-bys (Join 805.35 ms → 26.10 ms, **31×**; Group-by 170.80 ms → 19.03 ms, **9×**; Filter 9.93 ms → 3.39 ms, **3×**).
- Brot tokenizers: realistic workloads **4–17%** faster (e.g., WordPiece encode single 136.05 µs → 115.92 µs, **1.17×**; BPE batch_32 24.52 ms → 22.27 ms, **1.10×**)

We're closing 8 user-reported issues or feature requests and are totalling 30 community contributions from 8 unique contributors.

### Nx

- Fix einsum output axis ordering for free axes (e.g., `i,jk->jki`, `ij,klj->kli`) by correcting final transpose permutation and intermediate left-axis reordering.
- Add `Nx_io.Cache_dir` module with consolidated cache directory utilities respecting `RAVEN_CACHE_ROOT`, `XDG_CACHE_HOME`, and `HOME` fallback, replacing project-specific cache logic across the whole raven ecosystem (#134, @Arsalaan-Alam)
- Add `Nx_io.save_txt` / `Nx_io.load_txt` with NumPy-compatible formatting, comments, and dtype support (#120, @six-shot)
- Optimize `multi_dot` for matrix chains, reducing intermediate allocations and improving performance
- Add public `index_put` function for indexed updates
- Clarify `reshape` documentation to match its view-only semantics
- Provide `nx.top`, `rune.top`, and `hugin.top` libraries that auto-install pretty printers in the OCaml toplevel and update Quill to load them
- Add `ifill` for explicit in-place fills and make `fill` return a copied tensor
- Speed up contiguous elementwise ops via vectorized loops
- Fast-path contiguous single-axis reductions to avoid iterator fallback
- Speed up float reductions with contiguous multi-axis fast paths
- Fast-path padding-free `unfold` to lower conv2d overhead
- Move neural-network operations (softmax, log_softmax, relu, gelu, silu, sigmoid, tanh) from Kaun to Nx
- Add public `conjugate` function for complex number conjugation (#125, @Arsalaan-Alam)
- Fix complex vdot to conjugate first tensor before multiplication, ensuring correct mathematical behavior (#123, @Arsalaan-Alam)
- Update comparison and conditional operations to use boolean tensors (#115, @nirnayroy)
- Add support for rcond parameter and underdetermined systems to `lstsq` (#102, @Shocker444)
- Fix `matrix_rank`/`pinv` Hermitian fast paths to use eigen-decomposition and match NumPy for complex inputs (#96, @six-shot, @tmattio)
- Optimize matmul BLAS dispatch for strided tensors, improving matrix multiplication performance
- Fix slow builds reported since alpha1 (#88, @tmattio)
- Fix macOS ARM crash when loading extended bigarray kinds
- Add float16 and bfloat16 support to safetensors I/O, including precise conversions that preserve denormals/NaNs (#84, @six-shot, @tmattio)
- Refined `View` internals for leaner contiguity checks and stride handling, cutting redundant materialization on hot paths
- Merge `Lazy_view` into the core `View` API so movement ops operate on a single composed view
- Documented the reworked `View` interface
- Documented the `Symbolic_shape` interface
- Added Accelerate framework flag when compiling on macOS, fixing issues in some environments (#129, @nirnayroy)

### Hugin

- Fix random `SIGBUS`/bus errors on macOS when closing `Hugin.show` windows by
  destroying SDL windows with the correct pointer in the finalizer.
- Let `Hugin.show` windows close cleanly via the window button or `Esc`/`q`, avoiding frozen macOS REPL sessions

### Rune

- `Rune.jit`'s Numerics table states `Nx.log_softmax`'s bound,
  `(β + |d| + (2L + 2) ln n + 2E + 1) u + u|r|`, as it does `Nx.softmax`'s.
- Add `Rune.no_grad` and `Rune.detach` to mirror JAX stop-gradient semantics
- Improve gradient performance slightly by replace the reverse-mode tape's linear PhysicalTbl with an identity hash table
- Fix `Rune.Rng.shuffle` flattening outputs for multi-dimensional tensors; the
  shuffle now gathers along axis 0 and keeps shapes intact
- Replace `Rune.Rng.truncated_normal` clipping with rejection sampling so
  samples stay inside the requested interval without boundary spikes
- Add support for categorical sampling with `Rune.Rng.categorical` (#89, @nirnayroy)
- Allow plain `llvm-config` in discovery, fixing build in some platforms (#71, @stepbrobd)

### Kaun

- Added Similarity and Polysemy analysis to the BERT example (#137, @nirnayroy)
- Support attention masks via the new `Kaun.Attention` module
- Support loading sharded Hugging Face safetensors
- Fix BERT and GPT‑2 model loading
- API simplification: removed type parameters from public types; `Ptree` now supports mixed‑dtype trees via packed tensors with typed getters.
- Checkpointing overhaul: versioned `Train_state` with schema tagging, explicit `Checkpoint.{Snapshot,Artifact,Manifest,Repository}` (retention, tags, metadata), and simple save/load helpers for snapshots and params.
- Overhaul dataset combinators: derive tensor specs from Rune dtype, fix sampling/window bugs, validate weighted sampling, and respect `drop_remainder`
- Make dataset `prefetch` truly asynchronous with background domains and allow reusing an external Domainslib pool via `parallel_map ~pool`
- Use `Dataset.iter` for epoch batches to reduce overhead
- Update BERT and GPT-2 tokenizer cache to use `Nx.Cache` for consistent cache directory resolution (#134, @Arsalaan-Alam)
- Honor text dataset encodings via incremental Uutf decoding (#122, @Satarupa22-SD).
- Preserve empty sequential modules when unflattening so indices stay aligned for checkpoint round-tripping
- Prevent `Training.fit`/`evaluate` from consuming entire datasets eagerly and fail fast when a dataset yields no batches, avoiding hangs and division-by-zero crashes
- Allow metric history to tolerate metrics that appear or disappear between epochs so dynamic metric sets no longer raise during training
- Make `Optimizer.clip_by_global_norm` robust to zero gradients and empty parameter trees to avoid NaNs during training
- Split CSV loader into `from_csv` and `from_csv_with_labels` to retain labels when requested (#114, @Satarupa22-SD)
- Implement AUC-ROC and AUC-PR in Kaun metrics and simplify their signatures (#124, #131, @Shocker444)
- Add mean absolute percentage error, explained variance, R² (with optional adjustment), KL-divergence, and top-k accuracy to Kaun metrics
- Add NDCG, MAP, and MRR ranking metrics to Kaun metrics
- Add BLEU, ROUGE, and METEOR metrics to Kaun for pre-tokenized sequences, removing tokenizer dependencies
- Add SSIM, IoU, and Dice metrics for vision workloads in Kaun

### Talon

- Remove automatic sentinel-based null detection for numeric columns; explicit masks (via [_opt] constructors) now define missing data semantics
- Replace join nested loops with hashed join indices, cutting lookup from O(n·m) to near O(n)
- Reuse a shared Nx-based column reindexer so filter/sample paths avoid repeated array copies
- Fix `fillna` to honor column null masks and replacements, restoring expected nullable semantics
- Preserve null masks when reindexing during joins so sentinel values remain valid data
- Handle numeric index columns in `pivot`, preventing distinct keys from collapsing into a single bucket
- Respect null masks when serializing numeric columns to JSON, emitting JSON `null` instead of sentinel values
- Detect big integers as int64 in Talon CSV loader (#121, @Arsalaan-Alam)
- Allow forcing column types in Talon JSON loader (#104, @nirnayroy)
- Add documentation to compare Talon and Pandas (#154, Satarupa22-SD)

### Saga

- Remove legacy `Normalizers.nmt` and `Normalizers.precompiled` constructors (and their JSON serializers) so the public surface only advertises supported normalizers
- Tighten template processor JSON parsing: require integer type ids, drop the legacy special-token list format, and ensure multi-id special tokens round-trip with the new record fields
- Make tokenizer JSON loading tolerant of HuggingFace quirks (missing `model.type`, string-encoded merges), restoring compatibility with upstream `tokenizer.json` files
- Cache byte-level encode/decode lookup tables to avoid rebuilding them during tokenization, trimming avoidable allocations
- Skip BPE dropout sampling when dropout is disabled, removing redundant RNG work on common hot paths
- Fix Unigram tokenization so longest matches are emitted without aborting the sequence when a vocab hit occurs
- Recompute pad token ids when the pad special string changes, preventing padding with stale ids
- Fix Unigram `token_to_id`/`id_to_token` vocabulary lookups (#117, @RidwanAdebosin)
- Optimize `Pre_tokenizers.whitespace` to reduce allocations and improve tokenization performance
- Simplify tokenizers interface

### Sowilo

- Add `resize` (nearest & bilinear) that works for 2D, batched, and NHWC tensors
- Update grayscale conversion and RGB/BGR channel swaps to run entirely on Rune ops, keeping batched inputs compatible with JIT backends
- Make `median_blur` compute the true median so salt-and-pepper noise is removed as expected
- Fix `erode`/`dilate` so custom structuring elements (e.g. cross vs. square) and batched tensors produce the correct morphology result

### Fehu

- Added snapshot-based save/load for DQN and REINFORCE agents (#127, @RidwanAdebosin, @tmattio)
- Added typed `Render` payloads with enforced `render_mode` selection in `Env.create`, auto human-mode rendering, and vectorized `Env.render` accessors so environments consistently expose frames for downstream tooling
- Introduced the `Fehu_visualize` library with ffmpeg/gif/W&B sinks, overlay combinators, rollout/evaluation recorders, and video wrappers for single and vectorized environments, providing a cohesive visualization stack for Fehu
- Added a `Fehu.Policy` helper module (random/deterministic/greedy) and sink `with_*` guards so visualization sinks handle directory creation and cleanup automatically
- Added `Buffer.Replay.sample_tensors` to streamline batched training loops and exploration handling
- Reworked `Fehu_algorithms.Dqn` around `init`/`step`/`train` primitives with functional state, warmup control, and snapshotting helpers
- Rebuilt `Fehu_algorithms.Reinforce` on the same `init`/`step`/`train` interface with optional baselines, tensor-based rollouts, snapshot save/load, and updated tests/examples/docs using the new workflow
- Upgraded the GridWorld environment to return ANSI and RGB-array frames using the new render types, and updated the DQN example to optionally record pre- and post-training rollouts via `FEHU_DQN_RECORD_DIR` using `Fehu_visualize` sinks
- Reworked space sampling to return `(value, next_rng)` and split keys internally, fixing correlated draws in Box/Multi-discrete/Tuple/Dict/Sequence/Text samplers while adding `Space.boundary_values` for deterministic compatibility checks
- Extended vectorized environments to reuse space boundary probes and now store structured `final_observation` payloads in `Info`, improving downstream consumption
- Added `Buffer.Replay.add_many` and `Buffer.Replay.sample_arrays`, preserved backing storage on `clear`, and exposed struct-of-arrays batches for vectorised learners
- Tightened `Env.create` diagnostics with contextual error messages and an optional `~validate_transition` hook for custom invariants
- Enriched `Wrapper` utilities with `map_info`, Box `clip_action`/`clip_observation`, and time-limit info reporting elapsed steps
- Upgraded `Info` values to carry int/float/bool arrays with stable JSON round-tripping (handling NaN/∞) and sorted metadata serialization for deterministic diffs
- Improved training helpers: Welford-based normalization with optional unbiased variance, documented `done = terminated || truncated`, and returned `nan` when explained variance is undefined
- Treat time-limit truncations as terminals when computing rollout advantages and expose the `truncated` flag in buffer steps
- Require callers of `Training.compute_gae` to pass final bootstrapping values and ensure `Training.evaluate` feeds the current observation to policies
- Allow `Space.Sequence.create` to omit `max_length`, keeping sequences unbounded above while preserving validation and sampling semantics
- Validate vectorized environments by round-tripping sample actions/observations across every instance, preventing incompatible spaces from slipping through
- Finish clipped value loss support in Fehu.Training (#119, @nirnayroy)

### Nx-datasets

- Migrate to `Nx.Cache` for cache directory resolution, enabling consistent behavior. (#133, @Arsalaan-Alam)
- Fix cache directory resolution to respect `RAVEN_CACHE_ROOT` (or fall back to `XDG_CACHE_HOME`/`HOME`), allowing custom cache locations. (#128, @Arsalaan-Alam)
- Switch CIFAR-10 loader to the binary archive so parsing succeeds again
- Add a CIFAR-10 example
- Standardize dataset examples on `Logs`
- Use `Logs` for dataset loader logging (#95, @Satarupa22-SD)

## [1.0.0~alpha1] - 2025-10-02

This release expands the Raven ecosystem with three new libraries (Talon, Saga, Fehu) and significant enhancements to existing ones. `alpha1` focuses on breadth—adding foundational capabilities across data processing, NLP, and reinforcement learning—while continuing to iterate on core infrastructure.

### New Libraries

#### Talon - DataFrame Processing
We've added Talon, a new DataFrame library inspired by pandas and polars:
- Columnar data structures that support mixed types (integers, floats, strings, etc.) within a single table (aka heterogeneous datasets)
- Operations: filter rows, group by columns, join tables, compute aggregates
- Load and save data in CSV and JSON formats
- Seamless conversion to/from Nx arrays for numerical operations

#### Saga - NLP & Text Processing
Saga is a new text processing library for building language models. It provides:
- Tokenizers: Byte-pair encoding (BPE), WordPiece subword tokenization, and character-level splitting
- Text generation: Control output with temperature scaling, top-k filtering, nucleus (top-p) sampling, and custom sampling strategies
- Language models: Train and generate text with statistical n-gram models (bigrams, trigrams, etc.)
- I/O: Read large text files line-by-line and batch-process corpora

#### Fehu - Reinforcement Learning
Fehu brings reinforcement learning to Raven, with an API inspired by Gymnasium and Stable-Baselines3:
- Standard RL environment interface (reset, step, render) with example environments like Random Walk and CartPole
- Environment wrappers to modify observations, rewards, or episode termination conditions
- Vectorized environments to collect experience from multiple parallel rollouts
- Training utilities: Generalized advantage estimation (GAE), trajectory collection and management
- RL algorithms: Policy gradient method (REINFORCE), deep Q-learning (DQN) with replay buffer
- Use Kaun neural networks as function approximators for policies and value functions

### Major Enhancements

#### Nx - Array Computing
We've significantly expanded Nx's following early user feedback from alpha0:
- Complete linear algebra suite: LAPACK-backed operations matching NumPy including singular value decomposition (SVD), QR factorization, Cholesky decomposition, eigenvalue/eigenvector computation, matrix inverse, and solving linear systems
- FFT operations: Fast Fourier transforms (FFT/IFFT) for frequency domain analysis and signal processing
- Advanced operations: Einstein summation notation (`einsum`) for complex tensor operations, extract/construct diagonal matrices (`diag`), cumulative sums and products along axes
- Extended dtypes: Machine learning-focused types including bfloat16 (brain floating point), complex16, and float8 for reduced-precision training
- Symbolic shapes: Internal infrastructure for symbolic shape inference to enable dynamic shapes in future releases (not yet exposed in public API)
- Lazy views: Array views only copy and reorder memory when stride patterns require it, avoiding unnecessary allocations

#### Rune - Autodiff & JIT
We've continued iterating on Rune's autodiff capabilities, and made progress on upcoming features:
- Forward-mode AD: Compute Jacobian-vector products (`jvp`) for forward-mode automatic differentiation, complementing existing reverse-mode
- JIT: Ongoing development of LLVM-based just-in-time compilation for Rune computations (currently in prototype stage)
- vmap: Experimental support for vectorized mapping to automatically batch operations (work-in-progress, not yet stable)
- LLVM backend: Added compilation backend with support for LLVM versions 19, 20, and 21
- Metal backend: Continued work on GPU acceleration for macOS using Metal compute shaders

#### Kaun - Deep Learning
We've expanded Kaun with high-level APIs for deep learning. These APIs are inspired by popular Python frameworks like TensorFlow, PyTorch, and Flax, and should feel familiar to users building models in Python:
- High-level training: Keras-style `fit()` function to train models with automatic batching, gradient computation, and parameter updates
- Training state: Encapsulated training state (TrainState) holding parameters, optimizer state, and step count; automatic history tracking of loss and metrics
- Checkpoints: Save and load model weights to disk for model persistence and transfer learning
- Metrics: Automatic metric computation during training including accuracy, precision, recall, F1 score, mean absolute error (MAE), and mean squared error (MSE)
- Data pipeline: Composable dataset operations (map, filter, batch, shuffle, cache) inspired by TensorFlow's `tf.data` for building input pipelines
- Model zoo: Reference implementations of classic and modern architectures (LeNet5 for basic CNNs, BERT for masked language modeling, GPT2 for autoregressive generation) including reusable transformer components
- Ecosystem integration: Load HuggingFace model architectures (`kaun.huggingface`), access common datasets like MNIST and CIFAR-10 (`kaun.datasets`), and use standardized model definitions (`kaun.models`)

### Contributors

Thanks to everyone who contributed to this release:

- @adamchol (Adam Cholewi) - Implemented the initial `associative_scan` native backend operation for cumulative operations
- @akshay-gulab (Akshay Gulabrao)
- @dhruvmakwana (Dhruv Makwana) - Implemented `einsum` for Einstein summation notation
- @gabyfle (Gabriel Santamaria) - Built PocketFFT bindings that replaced our custom FFT kernels
- @lukstafi (Lukasz Stafiniak) - Major contributions to Fehu and FunOCaml workshop on training Sokoban agents
- @nickbetteridge
- @sidkshatriya (Sidharth Kshatriya)

## [1.0.0~alpha0] - 2025-07-05

### Initial Alpha Release

We're excited to release the zeroth alpha of Raven, an OCaml machine learning ecosystem bringing modern scientific computing to OCaml.

### Added

#### Core Libraries

- **Nx** - N-dimensional array library with NumPy-like API
  - Multi-dimensional tensors with support for several data types.
  - Zero-copy operations: slicing, reshaping, broadcasting
  - Element-wise and linear algebra operations
  - Swappable backends: Native OCaml, C, Metal
  - I/O support for images (PNG, JPEG) and NumPy files (.npy, .npz)

- **Hugin** - Publication-quality plotting library
  - 2D plots: line, scatter, bar, histogram, step, error bars, fill-between
  - 3D plots: line3d, scatter3d
  - Image visualization: imshow, matshow
  - Contour plots with customizable levels
  - Text annotations and legends

- **Quill** - Interactive notebook environment
  - Markdown-based notebooks with live formatting
  - OCaml code execution with persistent session state
  - Integrated data visualization via Hugin
  - Web server mode for browser-based editing

#### ML/AI Components

- **Rune** - Automatic differentiation and JIT compilation framework
  - Reverse-mode automatic differentiation
  - Functional API for pure computations
  - Basic JIT infrastructure (in development)

- **Kaun** - Deep learning framework (experimental)
  - Flax-inspired functional API
  - Basic neural network components
  - Example implementations for XOR and MNIST

- **Sowilo** - Computer vision library
  - Image manipulation: flip, crop, color conversions
  - Filtering: gaussian_blur, median_blur
  - Morphological operations and edge detection

#### Supporting Libraries

- **Nx-datasets** - Common ML datasets (MNIST, Iris, California Housing)
- **Nx-text** - Text processing and tokenization utilities

### Known Issues

This is an alpha release with several limitations:
- Quill editor has UI bugs being addressed
- APIs may change significantly before stable release

### Contributors

Initial development by the Raven team. Special thanks to all early testers and contributors.

@axrwl
@gabyfle
@hesterjeng
@ghennequin
@blueavee

And to our early sponsors:

@daemonfire300
@gabyfle
@sabine

[1.0.0~alpha0]: https://github.com/raven-ocaml/raven/releases/tag/v1.0.0~alpha0
[1.0.0~alpha1]: https://github.com/raven-ocaml/raven/releases/tag/v1.0.0~alpha1
[1.0.0~alpha2]: https://github.com/raven-ocaml/raven/releases/tag/v1.0.0~alpha2
