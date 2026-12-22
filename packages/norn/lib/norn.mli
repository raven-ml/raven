(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Probabilistic inference.

    Norn turns a log density over a structure of the caller's own type into
    draws and their diagnostics. A {e point} is a value of a structure ['u]
    ({!Nx.Ptree.t}), and a {!type-density} gives its log density. A {e position}
    holds [c] points, the {e chains}: a value of ['u] whose every tensor has a
    leading axis of length [c], the {e chain axis}. A sampler or fit raises
    [Invalid_argument] if its start has no tensor, if its tensors do not share a
    positive chain count, or if a point has more than [max_int] float elements.
    A {e run} is the calls from one [init] on its states, or one {!Smc.run} or
    {!Nested.run}. Its chains are draws of one target, its {e problem}; what
    differs between problems, as each object's data in a survey, belongs to
    separate runs ({!section-problems}).

    Every algorithm takes the structure, the density, then the key. Gradient
    samplers differentiate the density with {!Rune}; a density with a gradient
    of its own states it with {!with_gradient}. Continuous values live in
    supports ({!Support}), and samplers move in unconstrained coordinates that a
    bijector ({!Bij}) maps onto them.

    {b Device sets.} A position lies on one device set, ['d]. A sampler's
    state and draws lie where its start does, and a key may lie anywhere on the
    set: each draw is made where the state lies. {!Nuts} runs chains cut across
    devices along the chain axis. {!Hmc}, {!Ensemble}, {!Nested} and {!Smc}
    read across chains, so each device must hold whole tensors of the
    position, as {!Nx.beside} places them; they raise naming the tensor
    otherwise.

    {1:problems Many problems}

    Every function of norn runs under {!Rune.val-jit} and
    {!Rune.val-vmap}, a whole run included, but for those that read values on
    the host, which say so and raise inside a compiled or mapped function.
    {!Rune.val-vmap} of a run over the problems' data, keys and starts gives
    each lane its own run: lane [i]'s run is problem [i]'s, computed as a lone
    run is but for the order in which float reductions associate. A last-bit
    difference can change an acceptance, so its draws may part from a lone
    run's while following the same law. Pass a problem's data as a mapped
    argument: a captured value is the same in every lane. A check that fails
    in one lane raises for the whole call, naming its lane.

    The lanes move in lock step: every loop of a run lasts as long as its
    slowest lane's, a transition's leapfrog steps and a step-size search as a
    tempering run's temperatures, each move's trajectory and each
    temperature's root search. Map problems of like difficulty together, or
    run them apart.

    The problems' axis may be cut across devices: each device runs its own
    problems, and the map hides the cut axis, so {!Smc}, which refuses
    particles cut across devices, runs problems cut so.

    Outside the map a result leads with the lanes. An evidence estimate is a
    batch whose numbers are one per run, and whose readers of one run's
    axes, such as {!Evidence.sample}, refuse it ({!Evidence}). Other functions
    of one run's result read the lanes as chains, draws or particles: Diag's
    and Summary's host readers, and tensor functions such as {!Diag.ebfmi},
    {!Diag.divergent_shift} and {!Weighted.ess}, which mix problems without
    raising. Apply them inside the map, or to lane [i],
    [Nx.Ptree.map p (fun _ t -> Nx.get [ i ] t) r], [p] the result's
    structure. *)

(** {1:densities Densities} *)

type ('u, 'f, 'd) density = 'u -> (float, 'f, 'd) Nx.t
(** The type for log densities over points of ['u]: the log density at a
    point, up to a constant that does not depend on the point, a 0-d tensor,
    finite or [-inf]; {!Smc} and {!Nested} read their priors as normalised.
    An algorithm applies a density to the points it needs under a
    {!Rune.val-vmap} that no code names, so its nx code sees one point and
    reads no other. What it captures, such as its data, is the same for
    every point, and so is a draw without [~key]: a density is a function of
    its point. A {!Rune.callback} in a density runs OCaml code outside that
    guarantee: with [~lanes] it receives every point of the evaluation, and
    those of the caller's maps, on one leading axis, and computes each
    point's result from that point's row alone; without [~lanes] it runs
    once a point and carries no state from one point to the next.

    A function that takes a density raises [Invalid_argument] if it returns
    other than a 0-d tensor, as in
    [Norn.Nuts.init: the density returned shape [248] at a point; a density
     returns one log density, shape [], and what it captures is the same at
     every point: give each problem's data to a map around the run]. *)

val with_gradient :
  ('u, 'd) Nx.Ptree.t -> ('u -> (float, 'f, 'd) Nx.t * 'u) -> ('u, 'f, 'd) density
(** [with_gradient u f] is the density [fun x -> fst (f x)] whose gradient is
    [snd (f x)]: a tangent [dx] moves the log density by the inner product of
    the gradient and [dx] over every float tensor. {!Rune.grad} and
    {!Rune.jvp} follow it. [f] is a {!Rune.custom_jvp} rule, traced under the
    algorithms' map, so it reads no value; code outside nx, such as an
    adjoint solver, runs in [f] through {!Rune.callback}, on the terms
    above.

    The density raises [Invalid_argument] naming [Norn.with_gradient] if
    [fst (f x)] is other than a 0-d tensor. *)

(** {1:modules Modules} *)

module Support : sig
  (** Sets of values a distribution gives positive density.

      A support names the set; it carries the bounds that do not depend on a
      tensor. Each continuous support has one bijector ({!Norn.Bij}) whose
      coordinates cover it. *)

  (** The type for supports. *)
  type t =
    | Real  (** The real numbers. *)
    | Greater of float  (** The reals above a bound, exclusive. *)
    | Less of float  (** The reals below a bound, exclusive. *)
    | Interval of float * float  (** The reals between two bounds, exclusive. *)
    | Simplex of int  (** Vectors of [n] positive components that sum to one. *)
    | Ordered  (** Vectors whose components strictly increase. *)
    | Correlation_cholesky of int
        (** Lower-triangular [n × n] matrices with a positive diagonal and rows
            of unit norm: Cholesky factors of correlation matrices. *)
    | Sum_to_zero  (** Vectors whose components sum to zero. *)
    | Integers_from of int  (** The integers from a bound, inclusive. *)
    | Integer_interval of int * int
        (** The integers between two bounds, inclusive. *)
    | Boolean  (** [false] and [true]. *)

  val equal : t -> t -> bool
  (** [equal s s'] is [true] iff [s] and [s'] are the same constructor with
      equal arguments, floats compared with [Float.equal]. *)

  val pp : Format.formatter -> t -> unit
  (** [pp ppf s] formats [s] as a set: [(-inf, inf)], [(0, inf)], [(-inf, 0)],
      [(0, 1)], [{0, 1, 2, ...}], [{0, 1, ..., 10}], [{false, true}], or a
      phrase such as [simplex of 3]. An interval of at most three integers lists
      them, as [{0, 1}], and an empty one is [{}]. A bound is the shortest
      decimal that reads back as it ({!Nx.Dtype.pp_value}). *)
end

module Bij : sig
  (** Bijectors: maps from unconstrained coordinates onto a support.

      A bijector maps a tensor of coordinates, any real numbers, to a value in
      its support and back. Samplers and optimisers move in coordinates; a
      model's density over its values is pulled back to them by adding the
      log-determinant of the map's Jacobian.

      A bijector acts on {e units} of its trailing axes: one element for the
      elementwise bijectors, one vector for {!simplex}, {!ordered} and
      {!sum_to_zero}, one matrix for {!cholesky_corr}. Leading axes are batch
      axes, and the log-determinant has one element per unit.

      A unit's log-determinant is that of the map onto its free components, the
      ones that determine the rest: all but the last for {!simplex} and
      {!sum_to_zero}, the strict lower triangle for {!cholesky_corr}.

      {b Totality.} For every finite coordinate, {!forward} lands in the open
      support at the dtype's precision: [exp] never returns [0] nor [inf], and
      [interval] never returns a bound. Beyond the points where the map
      saturates, it returns the saturated value, the nearest value of the
      support, with a log-determinant of [-inf], so the pulled-back density
      counts no value twice: its mass is the target's mass between the
      saturation points. For a vector unit, the dtype's precision is the
      tolerance {!Dist} reads its supports with: a simplex's [K] components sum
      to one within [4 K ε], a sum-to-zero vector's [K] components sum to zero
      within [4 K ε] times their largest magnitude, and each row of a Cholesky
      factor of [n × n] has a squared norm within [4 n ε] of one, [ε] the
      epsilon of the dtype. *)

  type ('f, 'd) t
  (** The type for bijectors over tensors of element type ['f]. *)

  (** {1:constructors Constructors} *)

  val identity : ('f, 'd) t
  (** [identity] maps [u] to [u], onto the reals. *)

  val exp : ('f, 'd) t
  (** [exp] maps [u] to [exp u], onto [(0, inf)]. It saturates at the dtype's
      smallest positive normal number and at its largest finite one. *)

  val greater : low:(float, 'f, 'd) Nx.t -> ('f, 'd) t
  (** [greater ~low] maps [u] to [low + exp u], onto [(low, inf)]. [low]
      broadcasts against the coordinates. *)

  val less : high:(float, 'f, 'd) Nx.t -> ('f, 'd) t
  (** [less ~high] maps [u] to [high - exp u], onto [(-inf, high)]. [high]
      broadcasts against the coordinates. *)

  val interval : low:(float, 'f, 'd) Nx.t -> high:(float, 'f, 'd) Nx.t -> ('f, 'd) t
  (** [interval ~low ~high] maps [u] to [low + (high - low) sigmoid u], onto
      [(low, high)]. The bounds broadcast against the coordinates. *)

  val affine : loc:(float, 'f, 'd) Nx.t -> scale:(float, 'f, 'd) Nx.t -> ('f, 'd) t
  (** [affine ~loc ~scale] maps [u] to [loc + scale u], onto the reals. The
      parameters broadcast against the coordinates; [scale] must have no zero
      element. *)

  val affine_tril : loc:(float, 'f, 'd) Nx.t -> scale_tril:(float, 'f, 'd) Nx.t -> ('f, 'd) t
  (** [affine_tril ~loc ~scale_tril] maps a vector [u] to [loc + L u], [L] the
      lower triangle of [scale_tril], onto the reals. [scale_tril]'s last two
      axes are a matrix, its leading axes batch axes; its diagonal must have no
      zero element. Its log-determinant is the sum of the logarithms of
      [|L(i,i)|]. *)

  val simplex : ('f, 'd) t
  (** [simplex] maps a vector of [K - 1] coordinates to a vector of [K] positive
      components summing to one, by the isometric log-ratio: the coordinates are
      the value's centred logarithms in an orthonormal basis of the vectors
      summing to zero. *)

  val ordered : ('f, 'd) t
  (** [ordered] maps a vector [u] of [K] coordinates to the strictly increasing
      vector [x] with [x0 = u0] and [xk = x(k-1) + exp uk]. *)

  val cholesky_corr : ('f, 'd) t
  (** [cholesky_corr] maps a vector of [n (n - 1) / 2] coordinates to the
      Cholesky factor of an [n × n] correlation matrix. Coordinate [k] is the
      hyperbolic arctangent of the canonical partial correlation of the [k]-th
      element of the strict lower triangle, read row by row. *)

  val sum_to_zero : ('f, 'd) t
  (** [sum_to_zero] maps a vector of [K - 1] coordinates to a vector of [K]
      components summing to zero, by an orthonormal basis of that subspace. *)

  val compose : ('f, 'd) t -> ('f, 'd) t -> ('f, 'd) t
  (** [compose b c] maps [u] to [b]'s image of [c]'s image of [u]. Its
      log-determinant is the sum of theirs, the one with finer units summed to
      the other's units. *)

  (** {1:maps Maps} *)

  val forward : ('f, 'd) t -> (float, 'f, 'd) Nx.t -> (float, 'f, 'd) Nx.t * (float, 'f, 'd) Nx.t
  (** [forward b u] is [(x, ld)]: the value [x] that [b] maps the coordinates
      [u] to, and [log |det J|] of the map at [u], one element per unit. Both
      come from one computation. *)

  val inverse : ('f, 'd) t -> (float, 'f, 'd) Nx.t -> (float, 'f, 'd) Nx.t
  (** [inverse b x] is the coordinates that [b] maps to [x], for [x] in the
      support. *)

  val shape : ('f, 'd) t -> int array -> int array
  (** [shape b s] is the shape of the coordinates of a value of shape [s]: [s]
      for the elementwise bijectors, {!affine_tril} and {!ordered}, [s] with its
      last axis one shorter for {!simplex} and {!sum_to_zero}, and [s] with its
      last two axes of [n] replaced by one of [n (n - 1) / 2] for
      {!cholesky_corr}. [compose b c]'s is [c]'s shape of [b]'s.

      Raises [Invalid_argument] if [s] has fewer axes than a unit, if a vector
      unit is empty, or if {!cholesky_corr}'s last two axes are not square. *)

  val pp : Format.formatter -> ('f, 'd) t -> unit
  (** [pp ppf b] formats [b]'s name, such as [exp] or [compose(exp, affine)]. *)

  (**/**)

  (** For [norn.top]'s observer. *)

  val ended : ('f, 'd) t -> int
  (** [ended b] is the number of the values [b] holds of its caller, the tensors
      its constructor took and its parts', that have ended ({!Nx.Prim.dead}),
      each counted once per place it holds it. *)

  (**/**)
end

module Stats : sig
  (** Statistics of Hamiltonian transitions.

      Each field holds one element per chain, with the axes of the chains it
      describes: a sampler's state holds [[chain]], and its draws
      [[chain; draw]]. *)

  type ('f, 'd) t = {
    lp : (float, 'f, 'd) Nx.t;  (** The log density at the transition's end. *)
    acceptance : (float, 'f, 'd) Nx.t;
        (** The acceptance statistic warmup aims for, of
            [min (1, exp (H0 - H))], [H0] the Hamiltonian after the momentum
            draw: its mean over the trajectory for {!Norn.Nuts}, its value at
            the trajectory's end, the Metropolis probability, for {!Norn.Hmc}.
        *)
    step_size : (float, 'f, 'd) Nx.t;  (** The step size the transition took. *)
    n_steps : 'd Nx.int32_t;  (** The leapfrog steps it took. *)
    diverging : 'd Nx.bool_t;
        (** Whether the energy error exceeded 1000 or a position was not finite.
        *)
    saturated : 'd Nx.bool_t;
        (** Whether the trajectory reached its maximum length before it turned.
        *)
    energy : (float, 'f, 'd) Nx.t;
        (** The Hamiltonian after the momentum draw, [H0]. *)
  }
  (** The type for statistics of transitions over element type ['f]. *)

  val ptree : (float, 'f) Nx.dtype -> (('f, 'd) t, 'd) Nx.Ptree.t
  (** [ptree dtype] is the structure of statistics at [dtype], with tensors at
      [lp], [acceptance], [step_size], [n_steps], [diverging], [saturated] and
      [energy]. *)
end

module Draws : sig
  (** Equal-weight draws from chains.

      Draws of a structure ['u] are a value of ['u] whose every tensor has two
      leading axes, [[chain; draw]], of one length each across tensors. A
      sampler returns them, and {!v} checks a value for them. Chain diagnostics
      ({!Norn.Diag}) take draws, so they apply to equal-weight chains only. *)

  type 'u t = private 'u
  (** The type for draws of ['u]. [(d :> 'u)] reads draws as a value. *)

  val v : ('u, 'd) Nx.Ptree.t -> 'u -> 'u t
  (** [v u x] is [x] as draws.

      Raises [Invalid_argument] if a tensor of [x] has fewer than two axes, or
      if two tensors differ in the length of one of their first two axes, naming
      the path. *)

  val ptree : ('u, 'd) Nx.Ptree.t -> ('u t, 'd) Nx.Ptree.t
  (** [ptree u] is the structure of draws of [u]: [u]'s, with the same paths. *)

  val map : ('a, 'd) Nx.Ptree.t -> ('b, 'd) Nx.Ptree.t -> ('a -> 'b) -> 'a t -> 'b t
  (** [map a b f d] is [f] applied to every draw of [d], a point of ['a], the
      results stacked on the two leading axes. [f] runs under
      {!Rune.val-vmap}, once for all draws. *)

  val simulate :
    ('a, 'd) Nx.Ptree.t ->
    ('b, 'd) Nx.Ptree.t ->
    ('d Nx.Rng.key -> 'a -> 'b) ->
    'd Nx.Rng.key ->
    'a t ->
    'b t
  (** [simulate a b f k d] is [map a b] of [f k_ij] over [d], where the draw [j]
      of chain [i] has the key [Nx.Rng.fold_in k (i * n + j)], [n] being the
      number of draws per chain.

      Raises [Invalid_argument] if [d] holds no tensor. *)

  val append : ('u, 'd) Nx.Ptree.t -> 'u t -> 'u t -> 'u t
  (** [append u d d'] is the draws of [d] followed, in every chain, by those of
      [d'].

      Raises [Invalid_argument] if [d] and [d'] differ in their visits
      ({!Nx.Ptree.val-visits}), in their number of chains, or in the shape of a
      tensor past its first two axes. *)

  val thin : ('u, 'd) Nx.Ptree.t -> every:int -> 'u t -> 'u t
  (** [thin u ~every d] is every [every]-th draw of each chain of [d], from the
      first.

      Raises [Invalid_argument] if [every < 1]. *)
end

module Weighted : sig
  (** Weighted draws.

      Weighted draws of a structure ['u] are a value of ['u] whose every tensor
      has one leading axis of [n] draws, and a log weight per draw. The weights
      need not be normalised, and a draw of log weight [-inf] has none.
      Importance sampling, sequential Monte Carlo and nested sampling return
      them. *)

  type ('u, 'f, 'd) t = {
    values : 'u;  (** The draws, on a leading axis of [n]. *)
    log_weights : (float, 'f, 'd) Nx.t;  (** Their log weights, shape [[n]]. *)
  }
  (** The type for weighted draws of ['u]. *)

  val ptree : ('u, 'd) Nx.Ptree.t -> (('u, 'f, 'd) t, 'd) Nx.Ptree.t
  (** [ptree u] is the structure of weighted draws of [u]: [values], walked as
      [u], and [log_weights]. *)

  val ess : ('u, 'f, 'd) t -> (float, 'f, 'd) Nx.t
  (** [ess w] is Kish's effective sample size [(Σ w)² / Σ w²], a scalar from [1]
      to [n]. It is NaN if no weight is positive. *)

  val resample : ('u, 'd) Nx.Ptree.t -> 'd Nx.Rng.key -> n:int -> ('u, 'f, 'd) t -> 'u
  (** [resample u k ~n w] is [n] equal-weight draws of [w], by systematic
      resampling: one uniform [v] places the points [(i + v) / n] on the
      cumulative normalised weights, so a draw of normalised weight [w_i] is
      copied [floor (n w_i)] or [ceil (n w_i)] times.

      Raises [Invalid_argument] if [n < 1], and through {!Nx.check} if a log
      weight is NaN or [+∞] or no weight is positive. *)
end

module Diag : sig
  (** Diagnostics of draws.

      A chain diagnostic of draws of ['u] is a value of ['u] holding one number
      per element, at the element's dtype: [(rhat schools post).tau] is the
      R-hat of [tau]. The importance sampling diagnostics take one tensor, of
      log ratios or log likelihoods, and return numbers at its dtype.
      The chain and importance diagnostics read their draws on the host and
      compute at float64, and {!rank_uniformity} reads its ranks there;
      {!ebfmi}, {!divergent_shift} and {!rank} are tensor code at the draws'
      dtype. Diagnostics take float tensors.

      The chain diagnostics follow Vehtari, Gelman, Simpson, Carpenter and
      Bürkner (2021). Each splits every chain into its two halves, dropping the
      middle draw of an odd count, and ranks the pooled draws, ties at their
      average rank [r]; the normal scores [ndtri ((r - 3/8) / (S + 1/4))], [S]
      the number of draws, make them insensitive to the draws' scale and tails.
      An element whose draws are all equal, or not all finite, or a chain of
      fewer than four draws, has no diagnostic: it is NaN.

      Raises [Invalid_argument] naming the path for a tensor that is not of a
      float dtype. *)

  (** {1:convergence Convergence} *)

  val rhat : ('u, 'd) Nx.Ptree.t -> 'u Draws.t -> 'u
  (** [rhat u d] is the rank-normalised split R-hat of each element: the larger
      of the R-hat of the split chains' normal scores (bulk) and of the normal
      scores of their distance to the median (tails). Near [1] the chains agree;
      above [1.01] they have not mixed. *)

  val nested_rhat : ('u, 'd) Nx.Ptree.t -> superchains:int -> 'u Draws.t -> 'u
  (** [nested_rhat u ~superchains d] is the rank-normalised nested R-hat
      (Margossian, Hoffman, Sountsov, Riou-Durand, Vehtari and Gelman 2024) of
      each element, for many short chains: the chains form [superchains]
      consecutive groups of equal size, each started from one point, and the
      statistic compares the variance between groups with the variance within
      them, chains split and scored as for {!rhat}.

      Raises [Invalid_argument] if [superchains < 2] or if it does not divide
      the number of chains. *)

  val ess_bulk : ('u, 'd) Nx.Ptree.t -> 'u Draws.t -> 'u
  (** [ess_bulk u d] is the effective sample size of each element's normal
      scores, by Geyer's initial monotone sequence over the autocorrelations of
      the split chains. It measures how well the draws estimate the centre of
      the distribution. *)

  val ess_tail : ('u, 'd) Nx.Ptree.t -> 'u Draws.t -> 'u
  (** [ess_tail u d] is the smaller of the effective sample sizes of the
      indicators of each element being at most its 5% and its 95% quantile. It
      measures how well the draws estimate the tails. *)

  val mcse_mean : ('u, 'd) Nx.Ptree.t -> 'u Draws.t -> 'u
  (** [mcse_mean u d] is the Monte Carlo standard error of each element's mean:
      its standard deviation over the square root of the effective sample size
      of the split chains' draws. *)

  (** {1:hamiltonian Hamiltonian transitions} *)

  val ebfmi : ('f, 'd) Stats.t Draws.t -> (float, 'f, 'd) Nx.t
  (** [ebfmi s] is each chain's energy Bayesian fraction of missing information,
      shape [[chain]]: the sum of the squared changes of the energy between
      draws over the sum of its squared deviations from its mean (Betancourt
      2016, section 3.1). Below [0.3] the momentum resampling explores the
      energy poorly.

      Raises [Invalid_argument] if the chains have fewer than two draws. *)

  val divergent_shift : ('u, 'd) Nx.Ptree.t -> ('f, 'd) Stats.t Draws.t -> 'u Draws.t -> 'u
  (** [divergent_shift u s d] is, for each element, the mean of the draws whose
      transition diverged minus the mean of all draws, in standard deviations of
      all draws, of one degree of freedom less than the draws. Where divergences
      gather, it is far from [0]; with no divergence it is NaN.

      Raises [Invalid_argument] naming both shapes if [s] and [d] differ in
      their chains or draws. *)

  (** {1:calibration Calibration} *)

  val rank : ('u, 'd) Nx.Ptree.t -> truth:'u -> 'u Draws.t -> 'u
  (** [rank u ~truth d] is, for each element, the number of draws of [d] below
      the element of [truth]: from [0] to the number of draws. With [truth]
      drawn from the prior, data simulated from it and [d] exact posterior
      draws, each rank is uniform (Talts, Betancourt, Simpson, Vehtari and
      Gelman 2018).

      Raises [Invalid_argument] naming the path if there are more draws than the
      element's dtype holds exact integers. *)

  val rank_uniformity : ('u, 'd) Nx.Ptree.t -> draws:int -> 'u list -> 'u
  (** [rank_uniformity u ~draws ranks] is, for each element, the simultaneous
      p-value of its ranks against the uniform distribution on [0], ..., [draws]
      (Säilynoja, Bürkner and Vehtari 2022), computed exactly, with no
      simulation: the probability, under uniformity, that the count of ranks
      below some point [i / (draws + 1)] strays from its expectation at least as
      far, in pointwise p-value, as the ranks' farthest count. A count's
      pointwise p-value is twice the smaller of its binomial tails, at most [1].
      Below [alpha] rejects uniformity at level [alpha].

      Raises [Invalid_argument] if [ranks] is empty, if [draws < 1], or if a
      rank is not an integer in [0], ..., [draws]. *)

  (** {1:importance Importance sampling}

      Draws [θ_s] of a proposal [g] estimate expectations under a target [p]
      once each is weighted by its {e importance ratio}
      [r_s = p(θ_s) / g(θ_s)], known up to a constant factor. When the ratios
      have a heavy right tail, a few draws dominate the estimate. Pareto
      smoothed importance sampling (Vehtari, Simpson, Gelman, Yao and Gabry
      2024) replaces the [M] largest ratios by the values a generalized Pareto
      tail fitted to them predicts, and the tail's shape [k̂] says whether the
      estimate can be trusted: the ratios have about [1 / k̂] finite moments,
      and from [S] draws the estimate is reliable when
      [k̂ <= min (1 - 1 / log10 S, 0.7)], [0.7] from about 2000 draws.

      [k̂] is [-inf] when the [M] largest ratios are equal, a bounded tail, as
      when every ratio is equal; they are left as they are. It is NaN, and the
      ratios are left as they are, when no tail can be fitted: fewer than 25
      draws, a ratio NaN or [+inf], every ratio [-inf], or the tail's first
      quartile at the largest of the other ratios. A ratio of [-inf] is a
      weight of zero, which stays zero unless it is among the [M] largest. *)

  type ('f, 'd) psis = {
    log_weights : (float, 'f, 'd) Nx.t;
        (** The smoothed log weights, of the ratios' shape, not normalised. *)
    khat : (float, 'f, 'd) Nx.t;  (** Each set's [k̂]. *)
  }
  (** The type for smoothed importance weights. *)

  val psis : (float, 'f, 'd) Nx.t -> ('f, 'd) psis
  (** [psis lr] smooths the log importance ratios [lr]. Axis 0 of [lr] holds
      [S] independent draws, and each index of the other axes is a set of [S]
      ratios smoothed on its own: [khat] has the other axes' shape.
      [{ w with log_weights = (psis w.log_weights).log_weights }] smooths
      {!Weighted.t} draws.

      Of each set, the [M = floor (min (S / 5, 3 sqrt S))] largest ratios are
      replaced. A generalized Pareto distribution is fitted to their excesses
      over [u], the largest of the others, by Zhang and Stephens' (2009)
      posterior mean, its shape [k] then shrunk toward [1/2] as
      [k̂ = (M k + 5) / (M + 10)]. The [z]-th smallest of the [M] becomes [u]
      plus the fitted quantile of [(z - 1/2) / M], capped at the largest
      ratio. The others are unchanged, the order of the ratios is kept, and
      adding a constant to [lr] adds it to the weights.

      Raises [Invalid_argument] if [lr] is a scalar. *)

  type ('f, 'd) loo = {
    elpd : (float, 'f, 'd) Nx.t;
        (** [elpd_loo], the sum of [pointwise], a scalar. *)
    se : (float, 'f, 'd) Nx.t;
        (** The standard error of [elpd] from the spread of the [n] points'
            terms, [sqrt (n var elpd_i)] with the variance of [n - 1] degrees of
            freedom: the points taken as a sample of the data. It omits the
            Monte Carlo error. NaN for fewer than two points. *)
    p : (float, 'f, 'd) Nx.t;
        (** [p_loo], the effective number of parameters, [lpd - elpd]:
            [lpd = Σ_i log ((1/S) Σ_s p(y_i | θ_s))] is the log density of
            each point given all of the data, summed. *)
    pointwise : (float, 'f, 'd) Nx.t;
        (** [elpd_i], the estimate of [log p(y_i | y_-i)] of each point given
            the others, on the points' axes. *)
    khat : (float, 'f, 'd) Nx.t;
        (** The [k̂] of each point's ratios ({!val-psis}), on the points'
            axes. *)
  }
  (** The type for leave-one-out cross-validations. *)

  val loo : (float, 'f, 'd) Nx.t Draws.t -> ('f, 'd) loo
  (** [loo ll] is the Pareto-smoothed leave-one-out cross-validation (Vehtari,
      Gelman and Gabry 2017) of the log likelihoods [ll], of shape
      [[chain; draw; ...]]: [log p(y_i | θ_s)] of each point [y_i] at each
      posterior draw [θ_s], as {!Draws.map} of [Norn_model.pointwise] gives
      them.

      The draws are importance draws of each posterior that leaves one point
      out, the points independent given [θ]: point [i]'s ratios
      [1 / p(y_i | θ_s)] are smoothed as {!val-psis} does into [w_s], and
      [elpd_i = log (Σ_s w_s p(y_i | θ_s) / Σ_s w_s)]. Autocorrelated chains
      widen the tail to [M = floor (min (S / 5, 3 sqrt (S / r)))], [r] the
      ratios' bulk effective sample size ({!ess_bulk}) over [S], or [1] where
      they have none; the threshold on [k̂] stays that of [S] draws.

      A point's [elpd_i] is unreliable when its [k̂] is above the threshold.
      A point whose log likelihood is NaN or infinite at some draw has NaN
      [elpd_i], [k̂] and term of [p]. *)
end

module Summary : sig
  (** Summaries of draws, with their findings.

      A summary has a row per element of the draws, such as [theta[3]], and a
      column per statistic: the mean, the standard deviation, the 5%, 50% and
      95% quantiles, the Monte Carlo standard error of the mean, the bulk and
      tail effective sample sizes and R-hat ({!Norn.Diag}). Its findings are the
      problems those numbers and the transitions' statistics show, as data:
      there are no warnings. A summary of weighted draws ({!of_weighted}) has
      the columns that weights allow, and judges the weights instead of the
      chains.

      A statistic overflows only where its value does, and a standard deviation
      or an error of the mean whose value is normal does not underflow. A
      summary reads its values on the host.

      {[
      Format.printf "%a@." Norn.Summary.pp (Norn.Summary.v schools ~stats post)
      ]} *)

  type t
  (** The type for summaries. *)

  (** The type for findings. A finding about an element names it by the path of
      its tensor and its index in the tensor. *)
  type finding =
    | Rhat_high of { path : Nx.Ptree.Path.t; index : int array; rhat : float }
        (** R-hat above [1.01]: split R-hat without superchains, nested R-hat
            with them. *)
    | Ess_low of {
        path : Nx.Ptree.Path.t;
        index : int array;
        bulk : float;
        tail : float;
      }
        (** A bulk or tail effective sample size below [100] per chain, or below
            [400] in total with superchains. *)
    | Not_finite of { path : Nx.Ptree.Path.t; index : int array; count : int }
        (** [count] of the element's draws are NaN or infinite: it has no
            diagnostic. *)
    | Constant of { path : Nx.Ptree.Path.t; index : int array }
        (** Every draw of the element is equal: it has no R-hat nor effective
            size. *)
    | Divergent of { count : int; total : int; regions : region list }
        (** [count] of the [total] transitions diverged. *)
    | Saturated of { count : int; total : int }
        (** [count] of the [total] transitions reached their maximum length
            before they turned. *)
    | Ebfmi_low of { chain : int; ebfmi : float }
        (** A chain's E-BFMI is below [0.3]. *)
    | Pareto_k of { khat : float; threshold : float }
        (** The [k̂] of the raw weights ({!Norn.Diag.val-psis}) is above
            [threshold], [min (1 - 1 / log10 S, 0.7)] for [S] draws, or NaN,
            so that estimates from them are unreliable or cannot be judged. *)

  and region = { path : Nx.Ptree.Path.t; index : int array; shift : float }
  (** The type for where divergences gather: an element whose draws from
      transitions that diverged have a mean [shift] standard deviations from its
      mean, by more than one ({!Norn.Diag.divergent_shift}). *)

  val v :
    ('u, 'd) Nx.Ptree.t ->
    ?stats:('f, 'd) Stats.t Draws.t ->
    ?superchains:int ->
    'u Draws.t ->
    t
  (** [v u ?stats ?superchains d] summarises the draws [d] of [u]. [stats], the
      transitions' statistics, adds the findings on divergences, depth and
      E-BFMI. [superchains] takes the chains as that many consecutive groups for
      {!Norn.Diag.nested_rhat}, which then fills the [rhat] column.

      A quantile [q] of the [S] pooled draws in order, from [0], interpolates
      linearly between the draws at [floor (q (S - 1))] and the next. The
      statistics are computed at float64, whatever the draws' dtype.

      Raises [Invalid_argument] if the chains have fewer than 4 draws, if
      [superchains < 2] or does not divide the chains, and as {!Norn.Diag} does
      for a tensor that is not of a float dtype. *)

  val of_weighted : ('u, 'd) Nx.Ptree.t -> ('u, 'f, 'd) Weighted.t -> t
  (** [of_weighted u w] summarises the weighted draws [w] of [u], their log
      weights raw: it smooths them as {!Norn.Diag.val-psis} does, and judges
      them by the raw weights' [k̂]. With [x_s] an element's draws and [w̃_s] the
      smoothed weights normalised, its columns are the mean [μ = Σ w̃_s x_s], the
      standard deviation [sqrt (Σ w̃_s (x_s - μ)²)], the 5%, 50% and 95%
      quantiles, the Monte Carlo standard error of the mean of independent draws
      [sqrt (Σ w̃_s² (x_s - μ)²)], and the mean's effective sample size, the
      variance over that error squared. A quantile interpolates linearly between
      the draws of positive weight in order, the [j]-th at the middle of its
      weight, [w̃_1 + ... + w̃_(j-1) + w̃_j / 2]; below the first draw's middle it
      is the first draw, above the last's the last. Its findings are each
      element's [Not_finite] and [Constant], in row order, then [Pareto_k]. The
      statistics are computed at float64.

      Raises [Invalid_argument] if [w.log_weights] is not of shape [[n]], or if
      a tensor of [w.values] has no leading axis of [n], naming the path. *)

  val concat : t list -> t
  (** [concat ss] is the rows and findings of [ss], in order: derived quantities
      summarised beside parameters.

      Raises [Invalid_argument] if the summaries' columns differ, as those of
      chains and of weighted draws do. *)

  val findings : t -> finding list
  (** [findings s] is [s]'s findings, the elements' in row order, then the
      transitions'. *)

  val labels : t -> string array
  (** [labels s] is [s]'s row labels: an element's path, then its index in
      brackets for a tensor that is not a scalar, as [theta[3]] or [b[1,0]]. At
      the root path, a tensor is labelled by its index alone, and a scalar
      [value]. *)

  val columns : t -> (string * Nx.host Nx.float64_t) list
  (** [columns s] is [s]'s columns, each a vector with one element per row:
      [mean], [sd], [q5], [median], [q95], [mcse], then [ess_bulk], [ess_tail]
      and [rhat] for chains, [ess] for weighted draws. *)

  val pp_finding : Format.formatter -> finding -> unit
  (** [pp_finding ppf f] formats [f] as a sentence. *)

  val pp : Format.formatter -> t -> unit
  (** [pp ppf s] formats [s] as a table, then its findings, one per line.

      Here and in {!pp_finding}, a number is rounded once from its exact value,
      to nearest, ties to even, so the text is the same on every system. *)
end

module Dist : sig
  (** Probability distributions over tensors.

      A distribution describes one whole tensor value: its log density is a
      scalar, and {!iid} adds independent copies. Each family has one
      parameterisation, named by labels; parameters are tensors and broadcast.
      Event axes belong to the family: {!normal} has none, {!dirichlet}'s and
      {!mvn}'s value is a vector along the last axis, {!lkj_cholesky}'s a
      matrix along the last two.

      {[
      let prior = Norn.Dist.normal ~loc:(f64 0.) ~scale:(f64 5.)
      let lp = Norn.Dist.log_density prior (f64 1.2)
      ]}

      {b Validation on use.} Constructors are total: they check shapes, raising
      [Invalid_argument] naming the function, and record their parameters'
      domain checks. Every eliminator runs them with {!Nx.check}, as a check
      does: at once on the host, at the next wait on another set, eagerly or in
      a compiled function. A parameter outside its domain raises
      [Invalid_argument] naming its index and value, as in
      [Norn.Dist.log_density: normal: scale at [3] is -1, not in (0, inf)]. A
      value outside the support has density [-inf] and raises nothing. {!valid}
      reads the same checks as data, for a density that must be total:

      {[
      let ok = Norn.Dist.valid d in
      let d = Norn.Dist.check ~unless:(Nx.scalar Nx.bool true) "" d in
      Nx.where ok (Norn.Dist.log_density d x) (Nx.scalar dt Float.neg_infinity)
      ]} *)

  type ('x, 'f, 'd) t
  (** The type for distributions over values ['x] whose log densities have
      element type ['f]. ['x] is [(float, 'f, 'd) Nx.t] for continuous families,
      {{!Nx.int32_t}['d Nx.int32_t]} for counts,
      {{!Nx.int64_t}['d Nx.int64_t]} for categories and
      {{!Nx.bool_t}['d Nx.bool_t]} for {!bernoulli}. *)

  (** The type for the values of a distribution: a witness of ['x]. *)
  type ('x, 'f, 'd) kind =
    | Continuous : ((float, 'f, 'd) Nx.t, 'f, 'd) kind  (** Float tensors. *)
    | Counts : ('d Nx.int32_t, 'f, 'd) kind  (** Counts, from [0]. *)
    | Categories : ('d Nx.int64_t, 'f, 'd) kind  (** Category indices, from [0]. *)
    | Booleans : ('d Nx.bool_t, 'f, 'd) kind  (** Booleans. *)

  (** {1:continuous Continuous families}

      The log densities of {!gamma}, {!inverse_gamma}, {!beta}, {!dirichlet}
      and {!student_t} are Poisson, binomial and multinomial masses at real
      counts, rescaled, in Loader's saddle-point form
      ({{!section-discrete}discrete families}): no term grows faster than
      the logarithm of a parameter. A log density [f] is within
      [ε (16 |f| + 48 Λ + 12 M)] of the exact one, [ε] the epsilon of the
      parameters' dtype, where [Λ] sums the magnitudes of the logarithms the
      family takes and [M] measures how far its counts lie from their means:
      - {!gamma}: [Λ = 1 + |log α| + |log x|] and [M = |rate x - α|];
      - {!inverse_gamma}: the same [Λ] and [M = |scale / x - α|];
      - {!dirichlet}, of [K] concentrations [α_k] summing to [A]:
        [Λ = K + |log A| + Σ_k (|log α_k| + |log x_k|)] and
        [M = Σ_k |α_k - A x_k|]; {!beta} is the dirichlet of [(a, b)] at
        [(x, 1 - x)];
      - {!student_t}: [Λ = 1 + |log df| + |log scale|] and [M = 0].

      [ε M] is near the change in [f] that rounding the point by [ε] makes. A
      dtype narrower than float32 computes at float32 and rounds once: within
      the float32 bound plus half its own ulp. These bounds hold on a faithful
      device, as {!Rune} defines one, the host among them: a device that flushes
      subnormals may break them where a value lies below the least normal float.
      Compiled by {!Rune.val-jit}, a density holds the same bound there, though
      its bits may differ from eager's: a compiled sum may add its terms in
      another order. At float64 the densities' derivatives in the parameters are
      finite wherever the exact ones are, at concentrations and degrees of
      freedom from [1e-300]. A derivative in a concentration, rate, scale or
      degrees of freedom is within [64 ε (1 + Σ |t|)] of the exact one, the [t]
      the terms its closed form sums, each a logarithm, a digamma or a ratio of
      the parameters and the point: [log (rate x)] and [ψ(α)] for {!gamma}'s
      concentration, [α / rate] and [x] for its rate. The closed form cancels
      where a derivative nears [0], so the bound is on its terms.

      The other continuous families' log densities are closed forms. Each is
      within [8 ε Σ |t|] of the exact one, and the least subnormal where it
      underflows, [ε] the epsilon of the parameters' dtype, the [t] the terms of
      the log density as the family writes it, [z = (x - loc) / scale]:
      - {!normal}: [z² / 2], [log scale] and [log √(2π)]; {!half_normal} the
        same and [log 2];
      - {!lognormal}: the normal's at [log x], [log x], and [z log x / scale],
        the rounding of [log x] carried through [z];
      - {!cauchy}: [log1p z²], [log scale] and [log π]; {!half_cauchy} the same
        and [log 2];
      - {!laplace}: [z], [log scale] and [log 2];
      - {!logistic}: [z], [2 log1p (exp (-z))] and [log scale];
      - {!exponential}: [log rate] and [rate x];
      - {!uniform}: [log (high - low)];
      - {!von_mises}: [2κ sin² ((x - loc) / 2)], [log (2π i0e κ)] and
        [κ (x - loc) sin (x - loc)], the rounding of [x - loc] carried through
        the sine;
      - {!mvn}: [|w|² / 2], [log L_ii] and [log √(2π)] per component, and
        [4 κ |w|²], [w = L⁻¹ (x - loc)] and [κ = ‖ |L⁻¹| |L| ‖∞] the condition
        number of [L] for its triangular solve.

      {!lkj_cholesky}'s log density is within
      [16 ε (|f| + Σ_i |(n - i + 2η - 2) log L_ii|)]. These bounds hold on a
      faithful device and compiled, as those above. *)

  val normal :
    loc:(float, 'f, 'd) Nx.t -> scale:(float, 'f, 'd) Nx.t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [normal ~loc ~scale] has density [exp (-z²/2) / (scale sqrt (2π))],
      [z = (x - loc) / scale]. [scale] is in [(0, inf)] and [loc] finite. *)

  val half_normal : scale:(float, 'f, 'd) Nx.t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [half_normal ~scale] is the distribution of [|x|], [x] normal with
      location [0], on [(0, inf)]. *)

  val lognormal :
    loc:(float, 'f, 'd) Nx.t -> scale:(float, 'f, 'd) Nx.t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [lognormal ~loc ~scale] is the distribution of [exp x], [x] normal. *)

  val student_t :
    df:(float, 'f, 'd) Nx.t ->
    loc:(float, 'f, 'd) Nx.t ->
    scale:(float, 'f, 'd) Nx.t ->
    ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [student_t ~df ~loc ~scale] is Student's t with [df] degrees of freedom,
      in [(0, inf)], located and scaled. With [loc] [0.] and [scale] [1.] it is
      the null distribution of a [t] statistic ({!section-tails}). *)

  val cauchy :
    loc:(float, 'f, 'd) Nx.t -> scale:(float, 'f, 'd) Nx.t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [cauchy ~loc ~scale] has density [1 / (π scale (1 + z²))]. *)

  val half_cauchy : scale:(float, 'f, 'd) Nx.t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [half_cauchy ~scale] is the distribution of [|x|], [x] Cauchy with
      location [0], on [(0, inf)]. *)

  val laplace :
    loc:(float, 'f, 'd) Nx.t -> scale:(float, 'f, 'd) Nx.t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [laplace ~loc ~scale] has density [exp (-|z|) / (2 scale)]. *)

  val logistic :
    loc:(float, 'f, 'd) Nx.t -> scale:(float, 'f, 'd) Nx.t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [logistic ~loc ~scale] has density [exp (-z) / (scale (1 + exp (-z))²)].
  *)

  val exponential : rate:(float, 'f, 'd) Nx.t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [exponential ~rate] has density [rate exp (-rate x)] on [(0, inf)]. *)

  val gamma :
    concentration:(float, 'f, 'd) Nx.t ->
    rate:(float, 'f, 'd) Nx.t ->
    ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [gamma ~concentration ~rate] has density proportional to
      [x^(α - 1) exp (-rate x)] on [(0, inf)], [α] the concentration. The
      chi-squared (chi2) distribution with [k] degrees of freedom is the gamma
      of concentration [k / 2] and rate [1 / 2], a chi-squared statistic's null
      distribution ({!section-tails}). *)

  val inverse_gamma :
    concentration:(float, 'f, 'd) Nx.t ->
    scale:(float, 'f, 'd) Nx.t ->
    ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [inverse_gamma ~concentration ~scale] is the distribution of [1 / x], [x]
      gamma with rate [scale]. *)

  val beta :
    a:(float, 'f, 'd) Nx.t -> b:(float, 'f, 'd) Nx.t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [beta ~a ~b] has density proportional to [x^(a - 1) (1 - x)^(b - 1)] on
      [(0, 1)]. *)

  val uniform :
    low:(float, 'f, 'd) Nx.t -> high:(float, 'f, 'd) Nx.t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [uniform ~low ~high] has density [1 / (high - low)] on [(low, high)]. Each
      element of [high - low] is in [(0, inf)]. *)

  val dirichlet : concentration:(float, 'f, 'd) Nx.t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [dirichlet ~concentration] is over vectors along the last axis of
      [concentration], of positive components summing to one, with density
      proportional to [prod_k x_k^(α_k - 1)]. A matrix of concentrations is
      independent rows. A vector whose sum is within [4 K ε] of one, [K] its
      length, is read as [x / Σ x], the point of the simplex on its ray, so the
      rounding that keeps it off the simplex does not move its density.
      Draws are {!Nx.Rng.dirichlet}'s, made at float32 for a narrower dtype,
      each component at least the dtype's least positive value.

      Raises [Invalid_argument] if the last axis has fewer than two components.
  *)

  val mvn :
    loc:(float, 'f, 'd) Nx.t ->
    scale_tril:(float, 'f, 'd) Nx.t ->
    ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [mvn ~loc ~scale_tril] is the multivariate normal of vectors along the
      last axis, with mean [loc] and covariance [L Lᵀ], [L] the lower triangle
      of [scale_tril]. [L] is finite, its diagonal in [(0, inf)].

      Its parameters are float32 or float64.

      Raises [Invalid_argument] if [scale_tril]'s last two axes are not square
      or not of [loc]'s length, or if its dtype is another. *)

  val von_mises :
    loc:(float, 'f, 'd) Nx.t ->
    concentration:(float, 'f, 'd) Nx.t ->
    ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [von_mises ~loc ~concentration] is the distribution of angles on \[[-π],
      [π]\] with density [exp (κ cos (x - loc)) / (2π I₀(κ))], [κ] the
      concentration, in [\[0, inf)]: uniform at [κ = 0], near a normal of
      variance [1 / κ] about [loc] for a large [κ]. The log density is
      [-2κ sin² ((x - loc) / 2) - log (2π i0e κ)] ({!Nx.i0e}), finite at every
      finite [κ]. [loc] is finite and may lie off \[[-π], [π]\]: the density is
      periodic in it. Draws are {!Nx.Rng.von_mises}'s, Best and Fisher's
      rejection, moved by [loc] and wrapped onto \[[-π], [π]\]. Its density is
      finite on the closed interval, at [±π] rounded to the dtype too, which its
      draws reach. *)

  val lkj_cholesky :
    int -> concentration:(float, 'f, 'd) Nx.t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [lkj_cholesky n ~concentration] is the distribution of the Cholesky
      factor [L] of an [n × n] correlation matrix [C = L Lᵀ] whose density is
      proportional to [det C^(η - 1)], [η] the concentration in [(0, inf)]
      (Lewandowski, Kurowicka and Joe, Generating random correlation matrices
      based on vines and extended onion method, 2009): uniform over
      correlation matrices at [η = 1], concentrated about the identity
      above. Over [L]'s strict lower triangle the density is
      [Π_(i = 2)^n L_ii^(n - i + 2η - 2)] over their normalising constant,
      whose factors are formed from beta densities at their mode, which keep
      their digits at a large [η]. A matrix of concentrations' leading axes
      are batch axes, the value's last two axes the matrix. Draws follow the
      onion method; each off-diagonal [C_ij] has [(C_ij + 1) / 2] beta of
      shapes [η - 1 + n / 2] and [η - 1 + n / 2]. A matrix whose rows'
      squared norms are within [4 n ε] of one counts as in the support.

      Raises [Invalid_argument] if [n < 2]. *)

  (** {1:discrete Discrete families}

      The log masses of {!poisson}, {!binomial} and {!neg_binomial} follow
      Loader's saddle-point form (Fast and Accurate Computation of Binomial
      Probabilities, 2000), whose terms do not cancel. At a count [x] of mean
      [m], a log mass [f] is within [ε (c_f |f| + c_m |x - m|)] of the exact
      one, and half the least subnormal where it underflows, [ε] the epsilon of
      the parameters' dtype, for [x] and [trials] below [2{^24}] at float32:
      [c_f = 24] and [c_m = 1] for {!poisson}, [24] and [9] for {!binomial},
      [64] and [6] for {!neg_binomial}. The second term is the rounding of the
      means the family computes from its parameters, or of [x / m]. A dtype
      narrower than float32 computes at float32 and rounds once: within the
      float32 bound plus half its own ulp. These bounds hold on a faithful
      device, as {!Rune} defines one, the host among them: a device that flushes
      subnormals may break them where a value lies below the least normal float.
      Compiled by {!Rune.val-jit}, a mass holds the same bound there, though its
      bits may differ from eager's: a compiled sum may add its terms in another
      order. The masses' derivatives in the parameters are finite wherever the
      exact ones are, at means and dispersions down to the least subnormal. At
      float64 the derivatives in {!poisson}'s rate, {!binomial}'s logits and
      {!neg_binomial}'s mean are within [16 ε Σ |t|] of the exact ones, the [t]
      the terms their closed forms sum: [x / rate] and [1] for the rate, [x] and
      [trials sigmoid logits] for the logits, [x / mean] and
      [(x + r) / (r + mean)] for the mean, [r] the dispersion.

      {!bernoulli}'s log mass [f] is within [8 ε |f|], and the least subnormal
      where it underflows; {!categorical}'s within
      [8 ε (|logits_k| + |logsumexp logits| + log K)] at category [k] of [K]. *)

  val bernoulli : logits:(float, 'f, 'd) Nx.t -> ('d Nx.bool_t, 'f, 'd) t
  (** [bernoulli ~logits] is [true] with probability [sigmoid logits]. A logit
      may be infinite. *)

  val poisson : rate:(float, 'f, 'd) Nx.t -> ('d Nx.int32_t, 'f, 'd) t
  (** [poisson ~rate] is the count with probability [rate^x exp (-rate) / x!],
      [rate] non-negative and finite. Its tails are {!log_mass}'s. *)

  val neg_binomial :
    mean:(float, 'f, 'd) Nx.t -> dispersion:(float, 'f, 'd) Nx.t -> ('d Nx.int32_t, 'f, 'd) t
  (** [neg_binomial ~mean ~dispersion] is the count of mean [mean] and variance
      [mean + mean² / dispersion], a Poisson whose rate is gamma with
      concentration [dispersion]. [mean] is non-negative and finite,
      [dispersion] in [(0, inf)]. *)

  val binomial :
    trials:'d Nx.int32_t -> logits:(float, 'f, 'd) Nx.t -> ('d Nx.int32_t, 'f, 'd) t
  (** [binomial ~trials ~logits] is the number of successes in [trials]
      independent trials, each a success with probability [p = sigmoid logits]:
      the count [x] in [{0, ..., trials}] with probability
      [C(trials, x) p^x (1 - p)^(trials - x)]. [trials] is non-negative. A logit
      may be infinite: [-inf] puts all mass at [0], [inf] at [trials]. A
      probability [p0]'s logit is [log p0 - log1p (-p0)]. Its tails are
      {!log_mass}'s. Draws are {!Nx.Rng.binomial}'s, within the limits it
      states; on a faithful device, as {!Rune} defines one, a draw compiled by
      {!Rune.val-jit} is the eager one, bit for bit. *)

  val categorical : logits:(float, 'f, 'd) Nx.t -> ('d Nx.int64_t, 'f, 'd) t
  (** [categorical ~logits] is the index [k] with probability [softmax logits]
      along the last axis. A logit may be [-inf], a category of probability
      zero.

      Raises [Invalid_argument] if [logits] is a scalar or its last axis is
      empty. *)

  (** {1:combinators Combinators} *)

  val iid : int array -> ('x, 'f, 'd) t -> ('x, 'f, 'd) t
  (** [iid s d] is [s] independent draws of [d], its value of shape [s] followed
      by [d]'s.

      Raises [Invalid_argument] if a length of [s] is negative. *)

  val sorted : int -> ((float, 'f, 'd) Nx.t, 'f, 'd) t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [sorted n d] is [n] independent draws of the scalar [d] sorted along a new
      last axis, with the exact density [n!] times the product of [d]'s on
      nondecreasing vectors.

      Raises [Invalid_argument] if [d] is not over scalars or [n < 1]. *)

  val transform :
    ('f, 'd) Bij.t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t -> ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [transform b d] is the distribution of [b]'s image of a draw of [d], with
      the density of [d] at the preimage less [b]'s log-determinant there. A
      value outside [b]'s image has density [-inf]. *)

  val truncated :
    ?low:(float, 'f, 'd) Nx.t ->
    ?high:(float, 'f, 'd) Nx.t ->
    ((float, 'f, 'd) Nx.t, 'f, 'd) t ->
    ((float, 'f, 'd) Nx.t, 'f, 'd) t
  (** [truncated ?low ?high d] is [d] conditioned on lying strictly between
      [low] and [high], elementwise, a missing bound leaving its side as [d]'s:
      the density of [d] over its mass [F(high) - F(low)] there, [-inf] outside.
      The bounds are finite, broadcast against [d]'s shape, and clip to [d]'s
      support. The mass must be positive, a check like a parameter's, which
      bounds a few floats apart may fail ({!log_mass}). The log density is [d]'s
      less [log_mass ?low ?high d], within [64 ε (1 + |log f|)] and that
      function's error of the exact one, [f] [d]'s density. A truncation can be
      truncated again. {!Rune} differentiates it in the bounds. Its {!quantile}
      and its draws lie between them, and its coordinates map onto the interval,
      or the half-line, between them and [d]'s support.

      A {!beta} or {!student_t} cut to a tail below [e^-9000] at float32, or
      [e^-1e6] at float64, has draws and quantiles of no stated precision.

      Raises [Invalid_argument] if neither bound is given, or for a [d] that
      {!quantile} refuses. *)

  val mixture : logits:(float, 'f, 'd) Nx.t -> ('x, 'f, 'd) t -> ('x, 'f, 'd) t
  (** [mixture ~logits d] draws one component [k] with probability
      [softmax logits] for the whole value, then the value from [d_k], the slice
      of [d] at [k] on its leading axis: the log density is
      [logsumexp_k (log_softmax logits_k + log_density d_k x)]. A component per
      point is [iid [| n |] (mixture ~logits d)]. A logit may be [-inf], a
      component of probability zero; [inf] is outside its domain. Its
      coordinates map onto the hull of its components' supports, read on the
      host.

      Raises [Invalid_argument] if [logits] is not a vector or [d]'s leading
      axis is not its length. *)

  val hmm :
    initial:(float, 'f, 'd) Nx.t ->
    transition:(float, 'f, 'd) Nx.t ->
    int ->
    ('x, 'f, 'd) t ->
    ('x, 'f, 'd) t
  (** [hmm ~initial ~transition n d] is [n] observations of a hidden Markov
      chain over [k] states, its states summed out: state [z_1] is [j] with
      probability [softmax initial], state [z_(t+1)] is [j] with probability
      [softmax transition_i] after [z_t = i], and observation [t] is a draw
      of [d_(z_t)], the slice of [d] at [z_t] on its leading axis. The value
      has shape [[n]] followed by [d]'s components'. The log density is the
      forward algorithm's in logs (Rabiner, A Tutorial on Hidden Markov
      Models, 1989, §III-A), [logsumexp_j α_n(j)], its [n - 1] products of
      [k × k] matrices multiplied pairwise in [⌈log₂ n⌉] rounds.
      {!membership} gives each step's state's posterior from the forward and
      backward variables, scanned in [2 log₂ n] rounds
      ({!Nx.associative_scan}). A logit may be
      [-inf], a state or a transition of probability zero. Its coordinates
      are those of a {!mixture} of [d].

      Raises [Invalid_argument] if [initial] is not a vector of [k],
      [transition] not a [k × k] matrix, [d]'s leading axis not [k], or
      [n < 1]; its eliminators raise on a value whose step axis is not of
      [n]. *)

  (** {1:eliminators Eliminators} *)

  val log_density : ('x, 'f, 'd) t -> 'x -> (float, 'f, 'd) Nx.t
  (** [log_density d x] is [Nx.sum (factors d x)], a scalar. *)

  val factors : ('x, 'f, 'd) t -> 'x -> (float, 'f, 'd) Nx.t
  (** [factors d x] is the log density of each independent unit of [x]: one per
      element for the elementwise families, per row for {!dirichlet} and {!mvn},
      per matrix for {!lkj_cholesky}, one for {!sorted}, {!mixture} and {!hmm},
      with {!iid}'s axes in front. [x]
      broadcasts against the parameters. A unit outside the support has factor
      [-inf]. *)

  val sample : 'd Nx.Rng.key -> ('x, 'f, 'd) t -> 'x
  (** [sample k d] is a draw of [d] from the key [k]. It is reparameterised,
      differentiable in the parameters, wherever rune differentiates the
      {!Nx.Rng} sampler it uses. A draw of a family on an open interval lies
      inside it: one that rounds onto a finite bound, as one in a few hundred
      does at bfloat16, is the float next to the bound, and one that overflows
      is the largest finite float. *)

  val coords : ((float, 'f, 'd) Nx.t, 'f, 'd) t -> ('f, 'd) Bij.t
  (** [coords d] is the bijector onto [d]'s support, from coordinates in which
      samplers and optimisers move: {!Bij.identity} on the reals, {!Bij.exp} on
      [(0, inf)], {!Bij.interval} for {!beta}, {!uniform} and {!von_mises},
      {!Bij.simplex} for {!dirichlet}, {!Bij.cholesky_corr} for
      {!lkj_cholesky}, {!Bij.interval}, {!Bij.greater} or {!Bij.less} for
      {!truncated}, and for {!sorted} [d]'s bijector after {!Bij.ordered}. *)

  val standardize : ((float, 'f, 'd) Nx.t, 'f, 'd) t -> ('f, 'd) Bij.t
  (** [standardize d] is the bijector whose coordinates are [d]'s draws
      standardised: [(x - loc) / scale] for {!normal}, {!student_t}, {!cauchy},
      {!laplace} and {!logistic}, [(log x - loc) / scale] for {!lognormal},
      [L⁻¹ (x - loc)] for {!mvn}, and the same for {!iid} of these.

      Raises [Invalid_argument] naming another family. *)

  val membership : ('x, 'f, 'd) t -> 'x -> (float, 'f, 'd) Nx.t
  (** [membership d x] is the posterior probability of each value of [d]'s
      discrete latent variables given [x]: of shape [[k]], each component's,
      for a {!mixture} of [k] components; of shape [[n; k]], each step's
      state's, for an {!hmm} of [n] steps over [k] states, from the forward
      and backward variables ([γ_t ∝ α_t β_t], Rabiner 1989, eq. 27); and
      [s] followed by either for [iid s] of one.

      Raises [Invalid_argument] if [d] is not one of those. *)

  (** {1:tails Tails and quantiles}

      The probability that a value falls between two bounds, and the bounds that
      hold a given probability. The {e distribution function}, or CDF, of [d] at
      [x] is [P(X ≤ x)], the exponential of [log_mass ~high:x d]. The
      {e p-value} of a statistic [x], for a test that rejects large values, is
      [P(X ≥ x)], the exponential of [log_mass ~low:x d], [d] being its
      distribution under the null hypothesis. For a statistic symmetric about
      [0.], the two-sided p-value is twice that at [|x|]. The
      {e survival function} [P(X > x)] is [P(X ≥ x)] for a continuous family,
      and [P(X ≥ x + 1)] for a count. The logarithm stays finite where the
      probability underflows.

      {[
      (* P(X > 40) = 3.7e-350 for a standard normal. *)
      let l = Norn.Dist.log_mass ~low:(f64 40.) d (* -804.6 *)

      (* The ends of a two-sided 95% interval. *)
      let low = Norn.Dist.quantile d (f64 0.025)
      let high = Norn.Dist.quantile d (f64 0.975)
      ]}

      Every function here is elementwise, and {!Rune} differentiates it in [d]'s
      parameters and in the bounds or the probability. A derivative past the
      largest float is infinite or NaN. *)

  val log_mass : ?low:'x -> ?high:'x -> ('x, 'f, 'd) t -> (float, 'f, 'd) Nx.t
  (** [log_mass ?low ?high d] is [log P(low ≤ X ≤ high)], of the shape of [d]
      and the bounds broadcast. A missing bound leaves its side open, as an
      infinite one does. It is [-inf] where [low] exceeds [high] or both lie on
      one side of [d]'s support, and NaN where a bound is.

      It is within [64 ε (1 + |log t|) t / P] of the exact one, [ε] the epsilon
      of [d]'s dtype, [P] the probability and [t] the larger of the bounds'
      smaller tails, a bound's tails being the masses on its two sides. What
      moving either bound by a few [ε] of itself, or a parameter at either bound
      alone, changes comes on top. Where the error so counted reaches [1.], the
      log mass may be [-inf], and {!truncated} may raise. A {!truncated}'s is
      the difference of two log masses of the distribution it truncates, each
      within its own bound.

      This holds for concentrations, shapes, degrees of freedom, dispersions,
      trials and a count's bounds up to [2{^20}], and where neither the result
      nor [(x - loc) / scale], [rate x] or [scale / x] overflows or underflows.

      The derivative in a bound at or past the end of [d]'s support is [0.], but
      at a bound of a {!truncated} half the one from inside, as {!Nx.maximum}'s
      at a tie.

      Raises [Invalid_argument] if [d] is a {!von_mises}, a {!bernoulli}, a
      {!categorical}, a vector or matrix family or a combinator other than
      {!iid} and {!truncated}. *)

  val quantile :
    ((float, 'f, 'd) Nx.t, 'f, 'd) t ->
    (float, 'f, 'd) Nx.t ->
    (float, 'f, 'd) Nx.t
  (** [quantile d p] is the [x] with [P(X ≤ x) = p], the inverse of the CDF, of
      the shape of [d] and [p] broadcast. At [p = 0.] and [p = 1.] it is the end
      of [d]'s support, with derivative [0.] in [p], and it is NaN for a [p]
      outside \[[0.], [1.]\]. It lies in [d]'s closed support.

      For a [p] that is not subnormal, it is within
      [64 ε (|x| + (1 + |log m|) m / f)] of the exact [x], [m = min p (1 - p)]
      and [f] the density at [x]: [m / f] is how far [x] moves as [m] moves by
      itself. {!lognormal}, {!gamma}, {!inverse_gamma} and {!student_t} add
      [4 ε |x| (|log |x|| + |log s|)], [s] their rate or scale, or a
      {!lognormal}'s [exp loc], and [x - loc] in place of [x] for a
      {!student_t}. For {!truncated} [m] is the smaller tail of the distribution
      it truncates.

      Raises [Invalid_argument] for a [d] that {!log_mass} refuses. *)

  val upper_quantile :
    ((float, 'f, 'd) Nx.t, 'f, 'd) t ->
    (float, 'f, 'd) Nx.t ->
    (float, 'f, 'd) Nx.t
  (** [upper_quantile d q] is the [x] with [P(X ≥ x) = q], the critical value of
      a test at level [q]. It is [quantile d (1 - q)] without the digits that
      [1 - q] rounds away from a small [q]: a normal's at [q = 1e-20] is [9.26].
  *)

  (** {1:observers Observers} *)

  val family : ('x, 'f, 'd) t -> string
  (** [family d] is [d]'s family, such as ["normal"]. {!iid} keeps its
      argument's; the other combinators' are ["sorted"], ["transform"],
      ["truncated"], ["mixture"] and ["hmm"]. *)

  val kind : ('x, 'f, 'd) t -> ('x, 'f, 'd) kind
  (** [kind d] is the type of [d]'s values. *)

  val dtype : ('x, 'f, 'd) t -> (float, 'f) Nx.dtype
  (** [dtype d] is the dtype of [d]'s log densities, and of its values for a
      continuous [d]. *)

  val shape : ('x, 'f, 'd) t -> int array
  (** [shape d] is the shape of [d]'s values. *)

  val placement : ('x, 'f, 'd) t -> 'd Nx.Placement.t
  (** [placement d] is {!Nx.beside} of [d]'s first parameter: where its bounds
      lie, and where {!sample} places its key, so a draw lies where the
      parameters do whatever the key's placement. A transformation, a mixture
      or [iid] keeps its base's. *)

  val support : ('x, 'f, 'd) t -> Support.t
  (** [support d] is the set of [d]'s values. Bounds given by parameters are
      read on the host, as the interval holding every element's support. Inside
      a function {!Rune.val-jit} compiles, reading one raises
      [Invalid_argument], and inside a mapped function, reading one that
      depends on the function's arguments does. {!bounds} reads nothing. *)

  val bounds : ('x, 'f, 'd) t -> (float, 'f, 'd) Nx.t * (float, 'f, 'd) Nx.t
  (** [bounds d] is the least and greatest value each element of [d]'s values
      may take, of [d]'s shape: [-inf] and [inf] where unbounded, the support's
      interval for an element of a vector. It reads nothing on the host, so it
      serves inside compiled and mapped functions. *)

  val pp : Format.formatter -> ('x, 'f, 'd) t -> unit
  (** [pp ppf d] formats [d]'s family and its parameters' dtypes and shapes, as
      [normal(loc: float64 [], scale: float64 [8])]. *)

  (** {1:checks Checks} *)

  val check : ?unless:'d Nx.bool_t -> string -> ('x, 'f, 'd) t -> ('x, 'f, 'd) t
  (** [check ?unless what d] is [d] whose parameters are checked now, and whose
      eliminators then check none: a caller that computes parameters names
      itself in the refusal. A parameter outside its domain raises
      [Invalid_argument] with the message
      [what: family: param at [i] is v, not in domain]. Where [unless] holds, a
      parameter is taken whatever its value: [unless] broadcasts against the
      parameters. *)

  val valid : ('x, 'f, 'd) t -> 'd Nx.bool_t
  (** [valid d] is whether every element of every parameter of [d] is in its
      domain, a scalar over all of [d]'s parameters: under {!Rune.val-vmap}, one
      per lane. NaN is in no domain. It reads the checks {!check} runs, raises
      nothing and ignores whether [d] was checked. *)

  (**/**)

  (** For [norn.top]'s observer. *)

  val ended : ('x, 'f, 'd) t -> int
  (** [ended d] is the number of the values [d] holds of its caller, the tensors
      its constructor and its combinators took and its bijectors', that have
      ended ({!Nx.Prim.dead}), each counted once per place it holds it. *)

  (**/**)
end

module Gaussian : sig
  (** Gaussians over structures, diagonal plus low rank.

      A Gaussian over a structure ['u] has a mean [m], a positive scale [S] per
      element, orthonormal directions [u_j] and variances [v_j > 0] along them:
      its covariance is [S (I + Σ_j (v_j - 1) u_j u_jᵀ) S], with the elements of
      every float tensor of ['u] taken together as one vector. No matrix over
      all the elements exists: each product is leafwise, then summed over
      leaves, at [O(k d)] for [k] directions and [d] elements.

      A Gaussian describes one point, so its tensors have no chain axis;
      {!sample} draws points on a new leading axis and {!log_density} reads
      one point. A sampler whose geometry differs per chain stacks Gaussians
      on the chain axis and applies chain [i]'s inside the map over chains.
      {!val-mean} and {!importance} also take Gaussians stacked on a leading
      axis, as a {!fit} holds them.

      {b Preconditioning is a pullback.} The map [color z = m + S A z],
      [A = I + Σ_j (sqrt v_j - 1) u_j u_jᵀ], takes standard normal coordinates
      [z] to the Gaussian. A kernel moving with unit metric on
      [fun z -> lp (color z) + log |det|] moves with covariance [Σ] on [lp]. *)

  type ('u, 'f, 'd) t = private {
    mean : 'u;  (** The mean [m]. *)
    scale : 'u;  (** The scale [S]. *)
    directions : 'u;
        (** The directions [u_j], each tensor with a leading axis of [k]. *)
    variances : (float, 'f, 'd) Nx.t;  (** The variances [v_j], shape [[k]]. *)
  }
  (** The type for Gaussians over ['u] whose log densities have element type
      ['f]. Gaussians stacked on the chain axis have it before each of these
      axes. *)

  (** {1:constructors Constructors} *)

  val diagonal :
    ('u, 'd) Nx.Ptree.t -> (float, 'f) Nx.dtype -> mean:'u -> scale:'u -> ('u, 'f, 'd) t
  (** [diagonal u dtype ~mean ~scale] is the Gaussian of mean [mean] and
      standard deviation [scale], element by element. [scale]'s elements are
      positive.

      Raises [Invalid_argument] if [mean] holds no tensor. *)

  val low_rank :
    ('u, 'd) Nx.Ptree.t ->
    mean:'u ->
    scale:'u ->
    directions:'u ->
    variances:(float, 'f, 'd) Nx.t ->
    ('u, 'f, 'd) t
  (** [low_rank u ~mean ~scale ~directions ~variances] is the Gaussian whose
      directions are [directions], each tensor with a leading axis of [k], from
      [0] to the number of elements, orthonormalised, and whose variances along
      them are [variances], of shape [[k]].

      Raises [Invalid_argument] if [variances] is not of shape [[k]], if [k]
      exceeds the number of float elements, and through {!Nx.check} if one is
      not positive and finite. *)

  val of_precision :
    ('u, 'd) Nx.Ptree.t ->
    (float, 'f) Nx.dtype ->
    ?low_rank:'u * (float, 'f, 'd) Nx.t ->
    mean:'u ->
    'u ->
    ('u, 'f, 'd) t
  (** [of_precision u dtype ?low_rank ~mean p] is the Gaussian of mean [mean]
      whose precision is the diagonal [p] plus, with [~low_rank:(w, l)], the sum
      of [l_j w_j w_jᵀ] over the directions [w_j], the leading axis of [w]'s
      tensors. The form is closed under inversion: a Laplace approximation is
      the precision at a mode.

      Raises [Invalid_argument] naming the path at an element of [p] that is not
      positive and finite, or at an [l_j] that is negative or not finite, and
      [Invalid_argument] if [low_rank] is absent and [mean] holds no tensor. *)

  (** {1:fitting Fitting a density}

      A fit is a Gaussian [q] per chain close to a density [lp], by the
      evidence lower bound [E_q (lp - log q)]: [lp]'s log normaliser less the
      Kullback-Leibler divergence [KL (q ‖ p)] of [lp]'s distribution [p] from
      [q]. A larger bound is a closer [q]. The divergence weighs [q]'s mass
      where [p] has little, so [q] errs narrow: a [q] that cannot match [p],
      as a diagonal one of a correlated [p], has the variances of [p]'s
      conditionals, not of its marginals, and misses heavier tails. The bound
      says nothing of how close: {!importance} weighs [q]'s draws for [lp],
      and {!Diag.val-psis}'s [k̂] of their weights judges [q] (Yao, Vehtari,
      Simpson and Gelman 2018).

      A fit takes a start of [c] chains and fits each on its own: chain [i]
      draws from row [i] of [Nx.Rng.split_batch ~n:c k], so its fit does not
      depend on the others. A draw outside the reals has log density [-inf],
      and [lp] reads zeros in its place. *)

  type ('u, 'f, 'd) fit = {
    gaussian : ('u, 'f, 'd) t;
        (** The chains' Gaussians, stacked on the chain axis. Chain [i]'s is
            [Nx.Ptree.map (ptree u) (fun _ t -> Nx.get [ i ] t) gaussian]. *)
    elbo : (float, 'f, 'd) Nx.t;
        (** Each chain's estimate of its Gaussian's bound from 100 draws of
            their own, not those that chose or fitted it, shape [[c]];
            [-inf] where the fit failed. *)
  }
  (** The type for fits of Gaussians to a density. *)

  val pathfinder :
    ('u, 'd) Nx.Ptree.t ->
    ?history:int ->
    ?elbo_draws:int ->
    steps:int ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    'u ->
    ('u, 'f, 'd) fit
  (** [pathfinder u ?history ?elbo_draws ~steps lp k start] fits each chain
      along its path to a mode (Pathfinder; Zhang, Carpenter, Gelman and
      Vehtari 2022). The path is the first [steps] iterates
      [θ_0, ..., θ_L] of L-BFGS of memory [history] on [-lp]
      ({!Jera.Minimize.iterates}). Iterate [θ_l] has the Gaussian of mean
      [θ_l + Σ_l ∇lp (θ_l)], [Σ_l] L-BFGS's inverse Hessian from its last
      [history] pairs of step [s] and gradient change [z] with
      [sᵀz > 10⁻¹² |z|²], over a diagonal each pair updates (Gilbert and
      Lemaréchal 1989) from the identity. The fit is the Gaussian of
      [θ_1, ..., θ_L] of the largest bound, estimated from [elbo_draws]
      draws, among those whose covariance is positive definite and whose
      iterate differs from the one before. A chain with none failed: its
      Gaussian has unit covariance at [θ_0]. [history] defaults to [6] and
      [elbo_draws] to [5]; the chosen Gaussian's [elbo] is estimated anew,
      since the largest of many estimates is biased high. Several chains are
      multi-path Pathfinder's paths.

      Raises [Invalid_argument] if a count is not positive, if [start] has no
      float element or float tensors of two dtypes, if [lp] or its gradient
      is not finite at a chain of [start], or if [lp] returns other than a
      0-d tensor ({!type-density}). *)

  val vi :
    ('u, 'd) Nx.Ptree.t ->
    ?rank:int ->
    ?draws:int ->
    steps:int ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    'u ->
    ('u, 'f, 'd) fit
  (** [vi u ?rank ?draws ~steps lp k start] ascends the bound in [steps]
      stochastic gradient steps (ADVI; Kucukelbir et al. 2017) over
      [q = N (μ, B Bᵀ + D²)], [D] diagonal and [B] of [rank] columns, upper
      triangle zero (Ong, Nott and Smith 2018). [rank = 0], the default, is
      mean field; [d], a chain's float elements, any covariance; a larger
      rank is [d]. Near [d], [D] is not identified and may drift toward [0],
      where a component's step size can stall. A chain starts at its
      position with unit covariance. Step [i] estimates the gradient [g_i]
      from [draws] draws, by default [1] (Ong et al., eqs. 6, 9, 10), and
      adds [η i^(-1/2 + 10⁻¹⁶) g_i / (1 + sqrt s_i)] to each parameter,
      [s_i = 0.1 g_i² + 0.9 s_(i-1)] from [s_1 = g_1²], with a scale [η] the fit
      chooses by trial runs of its first steps. A chain whose bound estimate,
      gradient or step is not finite stays put.

      Raises [Invalid_argument] if [steps] or [draws] is not positive, [rank] is
      negative, [start] has no float element or float tensors of two dtypes, or
      as {!pathfinder} does for [lp]. *)

  (** {1:eliminators Eliminators} *)

  val sample : ('u, 'd) Nx.Ptree.t -> 'd Nx.Rng.key -> n:int -> ('u, 'f, 'd) t -> 'u
  (** [sample u k ~n g] is [n] draws of [g] on a new leading axis.

      Raises [Invalid_argument] if [n < 0] or if [g] is Gaussians stacked on a
      leading axis. *)

  val log_density : ('u, 'd) Nx.Ptree.t -> ('u, 'f, 'd) t -> 'u -> (float, 'f, 'd) Nx.t
  (** [log_density u g x] is [g]'s log density at the point [x], a 0-d tensor,
      so [Gaussian.log_density u g] is a density as written.

      Raises [Invalid_argument] if [g] is Gaussians stacked on a leading axis.
  *)

  val mean : ('u, 'd) Nx.Ptree.t -> ('u, 'f, 'd) t -> 'u
  (** [mean u g] is [g]'s mean. *)

  val variance : ('u, 'd) Nx.Ptree.t -> ('u, 'f, 'd) t -> 'u
  (** [variance u g] is the diagonal of [g]'s covariance, element by element.

      Raises [Invalid_argument] if [g] is Gaussians stacked on a leading axis.
  *)

  val importance :
    ('u, 'd) Nx.Ptree.t ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    n:int ->
    ('u, 'f, 'd) t ->
    ('u, 'f, 'd) Weighted.t
  (** [importance u lp k ~n g] is [n] draws [x_s] of [g] weighted for the
      density [lp], each log weight the raw log importance ratio
      [lp x_s - log g (x_s)]. [g] may be Gaussians stacked on a leading axis
      of [c], as a {!fit} holds them: Gaussian [i] draws rows [i n] to
      [i n + n - 1], each weighted by the Gaussian that drew it, so the [c n]
      draws come from the Gaussians' equal mixture (Zhang et al. 2022,
      section 2.2).

      The weights' [k̂] ({!Diag.val-psis}) below [0.5] means [g] is close to
      [lp] (Yao et al. 2018); above {!Diag.val-psis}'s threshold the draws'
      estimates are unreliable. {!Summary.of_weighted} reports it, and
      {!Weighted.resample} of the smoothed draws completes multi-path
      Pathfinder:

      {[
      let k0 = Nx.Rng.fold_in k 0 and k1 = Nx.Rng.fold_in k 1 in
      let f = Norn.Gaussian.pathfinder u ~steps:100 lp k0 start in
      let w = Norn.Gaussian.importance u lp k1 ~n:250 f.gaussian in
      let s = Norn.Diag.psis w.log_weights in
      let draws =
        Norn.Weighted.resample u (Nx.Rng.fold_in k 2) ~n:100
          { w with log_weights = s.log_weights }
      ]}

      Under {!Rune.val-jit} it draws and weighs as it does eagerly.

      Raises [Invalid_argument] if [n < 1], or if [lp] returns other than a
      0-d tensor. *)

  val ptree : ('u, 'd) Nx.Ptree.t -> (('u, 'f, 'd) t, 'd) Nx.Ptree.t
  (** [ptree u] is the structure of Gaussians over [u]: [mean], [scale] and
      [directions], each walked as [u], and [variances]. *)

  val pp : ('u, 'd) Nx.Ptree.t -> Format.formatter -> ('u, 'f, 'd) t -> unit
  (** [pp u ppf g] formats [g]'s dimension and rank.

      Raises [Invalid_argument] if [g] is Gaussians stacked on a leading axis.
  *)
end

module Nuts : sig
  (** The No-U-Turn sampler over many chains.

      Multinomial NUTS with biased progressive sampling and the generalised
      U-turn criterion (Betancourt 2017), checked around each merged subtree and
      between its two halves, as Stan has since 2019. A transition diverges when
      the energy error exceeds [1000] or a position is not finite.

      Every chain has its own step size and geometry ({!Gaussian}), and moves
      with unit metric in its geometry's whitened coordinates. The chains move
      in lock step: one loop over leapfrog steps, each one density evaluation
      over all chains, until every chain has turned, diverged or filled its
      depth. The tree is built iteratively (Phan, Pradhan and Jankowiak 2019),
      with a checkpoint per level. A chain that has stopped is held: the density
      is evaluated again at its last point and its results are discarded, so no
      density is evaluated at a point a chain did not reach.

      {b Keys.} A transition gives chain [i] row [i] of
      [Nx.Rng.split_batch ~n:chains k], so a chain's randomness does not depend
      on the chain count. {!warmup} and {!sample} fold the state's draw counter
      into their key and advance it, so [a + b] draws are [a] draws then [b],
      and no two transitions of a run share a key.

      A chain of key [c] draws its momentum, in its geometry's whitened
      coordinates over its float elements in walk order, as
      [Nx.Rng.normal ~key:(fold_in (fold_in c 0) 0)], [fold_in] being
      {!Nx.Rng.fold_in}. Doubling [j] of its tree draws
      [u id = Nx.Rng.uniform ~key:(fold_in (fold_in (fold_in c 1) j) id)], [D]
      the [max_depth]. It runs forward where [u 0 > 0.5]. Node [m] of level [l]
      of its subtree, counted from [1], takes its later half's proposal where
      [u (l 2^D + m)] is below that half's share of its weight. The subtree's
      proposal replaces the trajectory's where its log weight exceeds the
      trajectory's or [u ((D + 1) 2^D)] is below the ratio of their weights. A
      step-size search before a warmup transition draws its trial [t]'s momentum
      as a transition does, from [fold_in (fold_in c 2) t]. *)

  type ('u, 'f, 'd) state = private {
    position : 'u;  (** Each chain's position. *)
    lp : (float, 'f, 'd) Nx.t;  (** The log density there, shape [[chain]]. *)
    grad : 'u;  (** Its gradient there. *)
    step_size : (float, 'f, 'd) Nx.t;  (** Each chain's step size. *)
    geometry : ('u, 'f, 'd) Gaussian.t;
        (** Each chain's Gaussian, stacked on the chain axis. *)
    stats : ('f, 'd) Stats.t;  (** The last transition's statistics. *)
    draw : 'd Nx.int32_t;  (** The number of transitions taken. *)
    accept : (float, 'f, 'd) Nx.t;  (** The acceptance warmup aims for. *)
    max_depth : int;  (** The deepest tree a transition builds. *)
  }
  (** The type for states of chains over positions ['u]. *)

  val ptree : ('u, 'd) Nx.Ptree.t -> (('u, 'f, 'd) state, 'd) Nx.Ptree.t
  (** [ptree u] is the structure of states over [u]. It reports [max_depth]. *)

  val stats : (float, 'f) Nx.dtype -> (('f, 'd) Stats.t, 'd) Nx.Ptree.t
  (** [stats dtype] is {!Stats.ptree}[ dtype]. *)

  val init :
    ('u, 'd) Nx.Ptree.t ->
    ?max_depth:int ->
    ?accept:float ->
    ?rank:int ->
    ?geometry:('u, 'f, 'd) Gaussian.t ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'u ->
    ('u, 'f, 'd) state
  (** [init u ?max_depth ?accept ?rank ?geometry lp start] is the state of
      chains at [start], a position. [max_depth] defaults to [10], [accept], the
      acceptance warmup aims for, to [0.8], and [rank], the fewest directions
      warmup fits beside the diagonal, to [2]. Two directions help correlated
      posteriors, at a cost linear in the dimension; a rank above a chain's
      number of float elements is that number. Each chain's geometry starts as
      [geometry], one Gaussian, or by default as a diagonal centred on the
      chain's start whose variance is the inverse of the absolute gradient
      there, clipped to [[1e-20, 1e20]]. Warmup fits the larger of [rank] and
      [geometry]'s directions beside the diagonal; those a geometry or a fit
      lacks have variance [1], which changes no covariance. Each chain's step
      size is [1].

      Raises [Invalid_argument] if [max_depth < 1], [accept] is not in [(0, 1)],
      [rank < 0], if a tensor of [start] is not of a float dtype or not of its
      first float tensor's, naming its path, if [lp] is NaN, [+inf] or [-inf]
      or its gradient is not finite at a chain, naming it, if a tensor of
      [geometry]'s mean is not of a point's shape, naming its path, or
      [geometry] is Gaussians stacked on a leading axis, as in
      [Norn.Nuts.init: the geometry holds 4 Gaussians; pass one, and give each
       problem its own in a map over runs], or if [lp] returns other than a
      0-d tensor, as in
      [Norn.Nuts.init: the density returned shape [8] at a point; a density
       returns one log density, shape [], and what it captures is the same at
       every point: give each problem's data to a map around the run]. *)

  val step :
    ('u, 'd) Nx.Ptree.t ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    ('u, 'f, 'd) state ->
    ('u, 'f, 'd) state
  (** [step u lp k s] is one transition of every chain from [s].

      Raises [Invalid_argument] if [lp] is NaN or [+inf] at a finite position,
      naming the chain. *)

  val warmup :
    ('u, 'd) Nx.Ptree.t ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    steps:int ->
    ('u, 'f, 'd) state ->
    ('u, 'f, 'd) state
  (** [warmup u lp k ~steps s] is [s] after [steps] transitions that tune each
      chain's step size and geometry, by Stan's schedule scaled to [steps]: an
      initial buffer, windows that double in length, and a final buffer; fewer
      than [20] steps tune the step size alone. Dual averaging (Nesterov 2009;
      Hoffman and Gelman 2014) aims each chain's step size at an acceptance of
      [s.accept], restarting at each window from a search for a step size
      accepting [0.8]. The step size warmup ends with is the averaging's mean
      over the final buffer. A short warmup meets a target above [0.8] and
      overshoots one below it: at [300] steps on a Gaussian a target of [0.95]
      accepts about [0.96] and one of [0.6] about [0.76]. At each window's end
      each chain's geometry is refitted to its window's draws and gradients by
      the Fisher divergence (Seyboldt, Carlson and Carpenter 2026): a diagonal
      scale [sqrt (sd x / sd score)] per element, then its directions. An
      element that did not vary during a window keeps its chain's scale, and a
      direction neither the window's draws nor its scores span has variance
      [1]; warmup raises for no value but its density's. Transition [n] of the
      run, counted by [s.draw], has the key [Nx.Rng.fold_in k n], as in
      {!sample}, so warmup and sampling may share a key.

      Raises [Invalid_argument] if [steps < 0]. *)

  val sample :
    ('u, 'd) Nx.Ptree.t ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    draws:int ->
    ('u, 'f, 'd) state ->
    ('u, 'f, 'd) state * 'u Draws.t * ('f, 'd) Stats.t Draws.t
  (** [sample u lp k ~draws s] is the state after [draws] transitions, their
      positions and their statistics. Transition [n] of the run, counted by
      [s.draw], has the key [Nx.Rng.fold_in k n].

      Raises [Invalid_argument] if [draws < 1]. *)
end

module Hmc : sig
  (** Hamiltonian Monte Carlo over many chains, with one trajectory length.

      Every chain shares one step size, one trajectory length and one geometry
      ({!Gaussian}), and moves with unit metric in the geometry's whitened
      coordinates. A transition draws each chain's momentum, takes [n] leapfrog
      steps, and accepts the trajectory's end with the Metropolis probability
      [min (1, exp (H0 - H))]. [n] is the length, jittered uniformly in [(0, 2)]
      times its value by one draw the chains share, over the step size, rounded
      up and at most [1024], so every chain takes the same number of steps
      (Sountsov, Carroll and Hoffman 2024). A chain whose step leaves the reals
      or whose energy error exceeds [1000] diverges: it is held at its last
      point, the density evaluated again there, and rejected.

      {b Posteriors it suits.} The shared step size, length and geometry fit a
      posterior whose scale is much the same wherever the chains are. A chain in
      a region of another scale moves with values tuned for the others. One that
      warmup leaves far in a tail, where the density is flatter than in the
      bulk, takes steps and trajectories too short for it. It accepts nearly
      every transition and drifts toward the bulk over many of them. Its log
      density trends across its draws, so its energy changes little from one
      draw to the next against its spread over the run, and its E-BFMI
      ({!Diag.ebfmi}) can fall below [0.3], which {!Summary.v} reports as
      [Ebfmi_low], with R-hat above [1.01]. {!Nuts} tunes a step size and
      geometry for each chain and extends each trajectory until it turns, so it
      suits a posterior whose scale varies, and chains that start far from its
      bulk.

      {b Keys.} Transition [n] of a run has the key [k = Nx.Rng.fold_in run n].
      Chain [i] has row [i] of
      [Nx.Rng.split_batch ~n:chains (Nx.Rng.fold_in k 0)], so its randomness
      does not depend on the chain count; the jitter draws from
      [Nx.Rng.fold_in k 1]. {!warmup} and {!sample} fold the state's draw
      counter into their key and advance it, so [a + b] draws are [a] draws then
      [b], and no two transitions of a run share a key.

      The jitter is twice [Nx.Rng.uniform ~key:(Nx.Rng.fold_in k 1)]. A chain of
      key [c] draws its momentum, in the whitened coordinates over its float
      elements in walk order, as
      [Nx.Rng.normal ~key:(Nx.Rng.fold_in (Nx.Rng.fold_in c 0) 0)], and accepts
      where [Nx.Rng.uniform ~key:(Nx.Rng.fold_in c 1)] is below the Metropolis
      probability. A step-size search before a warmup transition draws its trial
      [t]'s momentum as a transition does, from
      [Nx.Rng.fold_in (Nx.Rng.fold_in c 2) t]. *)

  type ('u, 'f, 'd) state = private {
    position : 'u;  (** Each chain's position. *)
    lp : (float, 'f, 'd) Nx.t;  (** The log density there, shape [[chain]]. *)
    grad : 'u;  (** Its gradient there. *)
    step_size : (float, 'f, 'd) Nx.t;  (** The step size, a scalar. *)
    length : (float, 'f, 'd) Nx.t;
        (** The trajectory length in whitened coordinates, a scalar. *)
    geometry : ('u, 'f, 'd) Gaussian.t;  (** The chains' Gaussian. *)
    stats : ('f, 'd) Stats.t;  (** The last transition's statistics. *)
    draw : 'd Nx.int32_t;  (** The number of transitions taken. *)
    accept : (float, 'f, 'd) Nx.t;  (** The acceptance warmup aims for. *)
  }
  (** The type for states of chains over positions ['u]. *)

  type ('f, 'd) stats = ('f, 'd) Stats.t
  (** The type for statistics of transitions. [acceptance] is the Metropolis
      probability of the trajectory's end, [0] at a divergence, and [saturated]
      is [false]. *)

  val ptree : ('u, 'd) Nx.Ptree.t -> (('u, 'f, 'd) state, 'd) Nx.Ptree.t
  (** [ptree u] is the structure of states over [u]. *)

  val stats : (float, 'f) Nx.dtype -> (('f, 'd) stats, 'd) Nx.Ptree.t
  (** [stats dtype] is {!Stats.ptree}[ dtype]. *)

  val init :
    ('u, 'd) Nx.Ptree.t ->
    ?accept:float ->
    ?rank:int ->
    ?geometry:('u, 'f, 'd) Gaussian.t ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'u ->
    ('u, 'f, 'd) state
  (** [init u ?accept ?rank ?geometry lp start] is the state of chains at
      [start], a position. [accept], the harmonic mean acceptance warmup aims
      for, defaults to [0.8], and [rank], the fewest directions warmup fits
      beside the diagonal, to [2]; a rank above a chain's number of float
      elements is that number. The geometry starts as [geometry], one
      Gaussian, or by default as a diagonal centred on the chains' mean whose
      variance is the inverse of the gradient's root mean square over the
      chains at the start, clipped to [[1e-20, 1e20]]. Warmup fits the larger
      of [rank] and [geometry]'s directions, as {!Nuts.init} states. The step
      size and the length are [1].

      Raises [Invalid_argument] if [accept] is not in [(0, 1)], [rank < 0], if a
      tensor of [start] is not of a float dtype or not of its first float
      tensor's, naming its path, if [lp] is NaN, [+inf] or [-inf] or its
      gradient is not finite at a chain, naming it, if [geometry] is not one
      Gaussian of a point's shape, or if [lp] returns other than a 0-d tensor,
      as {!Nuts.init} does. *)

  val step :
    ('u, 'd) Nx.Ptree.t ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    ('u, 'f, 'd) state ->
    ('u, 'f, 'd) state
  (** [step u lp k s] is one transition of every chain from [s].

      Raises [Invalid_argument] if [lp] is NaN or [+inf] at a finite position,
      naming the chain. *)

  val warmup :
    ('u, 'd) Nx.Ptree.t ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    steps:int ->
    ('u, 'f, 'd) state ->
    ('u, 'f, 'd) state
  (** [warmup u lp k ~steps s] is [s] after [steps] transitions that tune the
      step size, the length and the geometry, by Stan's schedule scaled to
      [steps]: an initial buffer, windows that double in length, and a final
      buffer; fewer than [20] steps tune the step size and the length alone.

      - Dual averaging (Nesterov 2009; Hoffman and Gelman 2014) aims the step
        size at a harmonic mean acceptance over the chains of [s.accept],
        restarting at each window from a search for a step size accepting [0.8].
        A chain that never accepts drives the mean to [0], so the step shrinks
        until every chain moves. The step size warmup ends with is the
        averaging's mean over the final buffer. A short warmup meets a target
        above [0.8] and overshoots one below it: at [300] steps on a Gaussian a
        target of [0.95] accepts about [0.95] and one of [0.6] about [0.84].
      - The length starts at the first step size, whatever [s.length] (Hoffman,
        Radul and Sountsov 2021, Algorithm 1), and climbs the change in the
        chains' expected squared jumped distance (ChEES) in whitened
        coordinates: each transition estimates the criterion's gradient in log
        length from the chains, weighted by acceptance, and Adam takes a step of
        [0.025] along it. Where the criterion has several maxima, as on a
        Gaussian, the length settles at the first. The final length is the
        iterates' polynomial average.
      - At each window's end the geometry is refitted to every chain's draws and
        gradients of the window by the Fisher divergence (Seyboldt, Carlson and
        Carpenter 2026): a diagonal scale [sqrt (sd x / sd score)] per element,
        then its directions. An element that did not vary during a window
        keeps its scale, and a direction neither the window's draws nor its
        scores span has variance [1]; warmup raises for no value but its
        density's.

      Transition [n] of the run, counted by [s.draw], has the key
      [Nx.Rng.fold_in k n], as in {!sample}, so warmup and sampling may share a
      key.

      Raises [Invalid_argument] if [steps < 0]. *)

  val sample :
    ('u, 'd) Nx.Ptree.t ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    draws:int ->
    ('u, 'f, 'd) state ->
    ('u, 'f, 'd) state * 'u Draws.t * ('f, 'd) stats Draws.t
  (** [sample u lp k ~draws s] is the state after [draws] transitions, their
      positions and their statistics. Transition [n] of the run, counted by
      [s.draw], has the key [Nx.Rng.fold_in k n].

      Raises [Invalid_argument] if [draws < 1]. *)
end

module Ensemble : sig
  (** Ensemble sampling by the stretch move, without derivatives.

      Walkers lie on the chain axis in independent ensembles of equal size,
      consecutive on the axis. A transition splits each ensemble at random into
      two halves, which mixes faster than fixed halves, and updates them in
      turn: a walker [x] of the moving half draws a walker [w] of the other half
      and a stretch [z] of density proportional to [1 / sqrt z] on [[1 / 2, 2]],
      and moves to [w + z (x - w)] with probability
      [min (1, z^(d - 1) p(y) / p(x))], [d] its float elements (Goodman and
      Weare 2010). A walker's move depends only on the half that does not move,
      as detailed balance requires, and on no scale: the move is unchanged by an
      affine map of the coordinates, so a correlated posterior costs what an
      isotropic one does. Nothing is tuned.

      The density is evaluated twice per transition, once for each half's move,
      on that half of every ensemble: a call of [walkers / 2] rows when
      ensembles have an even size.

      The walkers move along lines through each other, so they explore the
      region their spread spans. Walkers that start far from a narrow,
      correlated posterior, spread over a region of another shape, come back to
      it only over many transitions: start them where a warmed sampler or the
      posterior's approximation leaves them.

      {b Posteriors it suits.} The move suits a posterior that one affine map
      brings close to a Gaussian. Where the posterior's shape changes from
      region to region, as when a hyperparameter sets the scale of other
      elements in a hierarchical model, no such map exists. A move along the
      line between two walkers then stays where the density is high only when it
      is short, and the elements whose value shapes the rest, such as the
      hyperparameters, move slowest. Their effective sizes ({!Diag.ess_bulk})
      grow far slower than the draws, which {!Summary.v} can report as
      [Ess_low], and their nested R-hat may exceed [1.01]. {!Nuts} follows the
      gradient, so its trajectories bend with the posterior. Use it when the
      density has a gradient.

      {b Keys.} Transition [n] of a run has the key [k = Nx.Rng.fold_in run n],
      and walker [i] row [i] of [Nx.Rng.split_batch ~n:walkers k]; an ensemble's
      split draws from its first walker's key. So with ensembles of a fixed size
      a walker's randomness does not depend on the number of ensembles.
      {!warmup} and {!sample} fold the state's draw counter into their key and
      advance it, so [a + b] draws are [a] draws then [b].

      An ensemble of [n] walkers whose first walker has the key [c] orders its
      walkers by {!Nx.argsort} of [n] [float32] draws of
      [Nx.Rng.uniform ~key:(Nx.Rng.fold_in c 2)]; the first [n / 2] in that
      order move first, then the others. In move [h], [0] or [1], a walker of
      key [c] draws [u m = Nx.Rng.uniform ~key:(fold_in (fold_in c h) m)],
      [fold_in] being {!Nx.Rng.fold_in}: its partner is the walker at
      [floor (o u 0)] in that order of the [o] walkers that do not move, its
      stretch is [z = (1 + u 1)² / 2], and it moves where [log (u 2)] is below
      the log of [z^(d - 1) p(y) / p(x)]. *)

  type ('f, 'd) stats = {
    lp : (float, 'f, 'd) Nx.t;  (** The log density at the transition's end. *)
    acceptance : (float, 'f, 'd) Nx.t;
        (** The probability with which the walker's move was accepted. *)
  }
  (** The type for statistics of transitions, one element per walker. *)

  type ('u, 'f, 'd) state = private {
    position : 'u;  (** Each walker's position. *)
    lp : (float, 'f, 'd) Nx.t;  (** The log density there, shape [[walker]]. *)
    stats : ('f, 'd) stats;  (** The last transition's statistics. *)
    draw : 'd Nx.int32_t;  (** The number of transitions taken. *)
    ensembles : int;  (** The number of ensembles. *)
  }
  (** The type for states of walkers over positions ['u]. *)

  val ptree : ('u, 'd) Nx.Ptree.t -> (('u, 'f, 'd) state, 'd) Nx.Ptree.t
  (** [ptree u] is the structure of states over [u]. It reports [ensembles]. *)

  val stats : (float, 'f) Nx.dtype -> (('f, 'd) stats, 'd) Nx.Ptree.t
  (** [stats dtype] is the structure of statistics at [dtype]. *)

  val init :
    ('u, 'd) Nx.Ptree.t ->
    ?ensembles:int ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'u ->
    ('u, 'f, 'd) state
  (** [init u ?ensembles lp start] is the state of walkers at [start], a
      position, in [ensembles] ensembles, by default [1].

      Raises [Invalid_argument] if [ensembles < 1], if the walkers do not split
      into [ensembles] ensembles of equal size, if an ensemble has fewer than
      two walkers or fewer than twice a walker's float elements, if a tensor of
      [start] is not of a float dtype, naming its path, if [lp] is NaN, [+inf]
      or [-inf] at a walker, naming it, or if [lp] returns other than a 0-d
      tensor. *)

  val step :
    ('u, 'd) Nx.Ptree.t ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    ('u, 'f, 'd) state ->
    ('u, 'f, 'd) state
  (** [step u lp k s] is one transition of every walker from [s].

      Raises [Invalid_argument] if [lp] is NaN or [+inf] at a walker, naming it.
  *)

  val warmup :
    ('u, 'd) Nx.Ptree.t ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    steps:int ->
    ('u, 'f, 'd) state ->
    ('u, 'f, 'd) state
  (** [warmup u lp k ~steps s] is [s] after [steps] transitions, whose draws are
      discarded. Transition [n] of the run, counted by [s.draw], has the key
      [Nx.Rng.fold_in k n], as in {!sample}.

      Raises [Invalid_argument] if [steps < 0]. *)

  val sample :
    ('u, 'd) Nx.Ptree.t ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    draws:int ->
    ('u, 'f, 'd) state ->
    ('u, 'f, 'd) state * 'u Draws.t * ('f, 'd) stats Draws.t
  (** [sample u lp k ~draws s] is the state after [draws] transitions, the
      walkers' positions and their statistics, each walker a chain of the draws.
      A walker's moves read the other walkers of its ensemble, so the chains of
      one ensemble are dependent and those of two independent: their R-hat is
      {!Diag.nested_rhat} with a superchain per ensemble ({!Summary.v}'s
      [superchains] at [s.ensembles]). Transition [n] of the run, counted by
      [s.draw], has the key [Nx.Rng.fold_in k n].

      Raises [Invalid_argument] if [draws < 1]. *)
end

module Evidence : sig
  (** Evidence: the normalising constant of a posterior, with its draws.

      For a prior [π] and a likelihood [L] the evidence is [Z = ∫ L π], the
      posterior's normaliser and the probability of the data under the model.
      {!Norn.Nested} and {!Norn.Smc} estimate it, and their particles weighted
      by the posterior are its {!sample}.

      A map over runs, such as {!Rune.val-vmap} around {!Norn.Smc.run}, gives
      a batch of estimates, its tensors stacked on the runs' axes. The numbers
      of a run, {!log_evidence}, {!error}, {!information},
      {!effective_groups} and {!converged}, are one value per run, of the
      runs' shape. The readers of one run's axes, {!sample}, {!expectation},
      {!stop} and {!pp}, refuse a batch: read one run with [Nx.Ptree.map
      (Evidence.ptree u) (fun _ t -> Nx.get [ i ] t) z]. *)

  type ('u, 'f, 'd) t
  (** The type for evidence estimates over positions ['u]. *)

  val log_evidence : ('u, 'f, 'd) t -> (float, 'f, 'd) Nx.t
  (** [log_evidence z] is the estimate of [ln Z]: a scalar, or one per run of
      a batch. *)

  val error : ('u, 'f, 'd) t -> (float, 'f, 'd) Nx.t
  (** [error z] is the estimate's standard error in [ln Z], of
      {!log_evidence}'s shape. *)

  val information : ('u, 'f, 'd) t -> (float, 'f, 'd) Nx.t
  (** [information z] is [H], the posterior's Kullback-Leibler divergence from
      the prior in nats, [E_post (ln L) - ln Z]: how much the data narrowed the
      prior, of {!log_evidence}'s shape. At a {!Temperature} stop it is the
      tempered posterior's, with [L^β] for [L]. *)

  val sample : ('u, 'f, 'd) t -> ('u, 'f, 'd) Weighted.t
  (** [sample z] is draws weighted by the posterior, their log weights
      normalised.

      Raises [Invalid_argument] if [z] is a batch of runs, as in
      [Norn.Evidence.sample: the estimate is a batch of [62; 4] runs; read one
       with Nx.Ptree.map (Evidence.ptree u) (fun _ t -> Nx.get [ i; j ] t) z,
       or all with Evidence.converged]. *)

  val expectation :
    ('u, 'd) Nx.Ptree.t ->
    ('u -> (float, 'f, 'd) Nx.t) ->
    ('u, 'f, 'd) t ->
    (float, 'f, 'd) Nx.t * (float, 'f, 'd) Nx.t
  (** [expectation u f z] is the posterior expectation of [f], a map of one
      point to a tensor, under [z]'s {!sample}, and its standard error, element
      by element. [f] runs under {!Rune.val-vmap}, once for all draws.

      The error starts from a standard deviation. For tempering it is the
      variance between [M] chains, with its factor [M / (M - 1)]. For nested
      sampling it is the spread of the expectation over 100 runs resampled by
      lineage, the draws that descend from one starting point
      ({!Norn.Nested.type-state}'s [lineage]) taken together, each resample's
      volumes recomputed from the draws it holds: slice moves correlate a
      replacement with the point it starts from, and the resampling keeps those
      draws together. This construction is our own and its calibration is
      measured, not proven; 100 resamples leave the standard deviation about 7%
      Monte Carlo error.

      A spread over resampled lineages is scaled by [K / (K - 1)], [K] the
      {!effective_groups}, the small-sample factor the variance between groups
      carries (Cameron and Miller 2015, §VI). The error is the standard
      deviation times [t / 1.96], [t] the 0.975 quantile of Student's t with
      [K - 1] degrees of freedom, so [± 1.96] errors is the 95% interval of
      that t pivot; [K - 1] degrees of freedom is a heuristic for groups of
      unequal mass. At [K <= 1] the error is [inf]. A small [K] means few
      groups carry the posterior and the interval is wide: for nested
      sampling, double the live points until [K] is large, as Lee and Whiteley
      (2018, §6.2) double a particle filter's particles until its estimated
      variance is small enough.

      Raises [Invalid_argument] if [z] is a batch of runs, as {!sample}
      does. *)

  val effective_groups : ('u, 'f, 'd) t -> (float, 'f, 'd) Nx.t
  (** [effective_groups z] is [K = (Σ_g W_g)² / Σ_g W_g²], of
      {!log_evidence}'s shape, [W_g] the
      posterior mass of the independent group [g]: nested sampling's lineages,
      tempering's chains. It is [1] when one group carries the whole sample and
      the number of groups when they carry equal mass. For tempering every
      chain carries [1 / M] of the mass, so [K = M]: it counts the chains the
      error comes from, not the modes the particles hold. *)

  (** {1:stop Why a run stopped} *)

  (** The type for the reasons a run stopped. A spent budget is a result, not an
      error: the estimate so far, with how far it fell short. *)
  type stop =
    | Converged
        (** The run finished: nested sampling's live points could add less than
            its tolerance to [ln Z], tempering reached [β = 1]. *)
    | Remaining of float
        (** Nested sampling's budget ran out while its live points could still
            add up to this many nats to [ln Z]. *)
    | Temperature of float
        (** Tempering's budget ran out at this temperature [β < 1]: the estimate
            is of [ln ∫ L^β π], the sample of its tempered posterior. *)

  val stop : ('u, 'f, 'd) t -> stop
  (** [stop z] is why the run that gave [z] stopped. It reads [z]'s tensors, so
      it waits for a computation that produces them.

      Raises [Invalid_argument] if [z] is a batch of runs, as {!sample}
      does. *)

  val converged : ('u, 'f, 'd) t -> 'd Nx.bool_t
  (** [converged z] is whether [stop z] is {!Converged}, as data: one boolean
      per run, of the runs' shape, [[]] for one run. *)

  (** {1:structure Structure and formatting} *)

  val ptree : ('u, 'd) Nx.Ptree.t -> (('u, 'f, 'd) t, 'd) Nx.Ptree.t
  (** [ptree u] is the structure of evidence estimates over [u], so a compiled
      function may return one. *)

  val pp : Format.formatter -> ('u, 'f, 'd) t -> unit
  (** [pp] formats an estimate as [ln Z = -412.31 ± 0.08, H = 5.20 nats],
      followed, for a spent budget, by [, budget spent with 0.52 nats left] or
      [, budget spent at β = 0.73]. It reads its values on the host.

      Raises [Invalid_argument] if [z] is a batch of runs, as {!sample}
      does. *)
end

module Nested : sig
  (** Nested sampling, by slice moves on the prior.

      Nested sampling (Skilling 2006) estimates the evidence [Z = ∫ L π] as a
      sum over shells of prior volume. It keeps [n] live points drawn from the
      prior; each step deletes the [batch] of lowest likelihood and replaces
      each by a draw from the prior above the highest deleted likelihood. Here a
      replacement starts at a surviving live point drawn at random and takes
      three hit-and-run slice moves (Neal 2003) per float element of a point on
      the prior, constrained above that likelihood, along directions of unit
      length in the coordinates whitened by the survivors' mean and covariance
      (nested slice sampling; Yallup et al. 2026). Fewer moves leave the
      replacements correlated with their starts: on a Gaussian in ten dimensions
      one move per element biases [ln Z] by [+0.39] nats, two by [+0.14], and
      three by no measurable amount. Likelihoods compare with a rank, uniform
      per point, as a second key, so ties keep the live set uniform (Fowlie,
      Handley and Su 2021).

      {b Volumes.} Deleting the [k] lowest of [n] live points shrinks the prior
      volume by the order statistics of [n] uniforms: the [j]-th deleted, from
      the lowest, lowers [ln X] by [1 / (n - j + 1)] in expectation. When the
      live points' largest possible contribution, the highest live likelihood
      times the volume left, would change [ln Z] by less than [tolerance], the
      run stops and adds them as dead points with their order statistics'
      volumes, the highest taking all the volume left. {!Evidence.error} is the
      spread of [ln Z] over 100 simulated shrinkage sequences; [sqrt (H / n)]
      (Skilling 2006) is its limit at a constant count. {!Evidence.expectation}
      says how an expectation's error is resampled by lineage.

      {b Densities.} [prior] and [likelihood] are densities over positions of
      the same structure, evaluated on the [batch] points being replaced. The
      prior is normalised, so the evidence is the data's probability.

      {b Keys.} {!run}'s step [s] has the key
      [Nx.Rng.fold_in (Nx.Rng.fold_in k 0) s], and its {!evidence} the key
      [Nx.Rng.fold_in k 1]. A step draws from its key alone. *)

  type ('u, 'f, 'd) state = private {
    live : 'u;  (** The live points, on a leading axis of [n]. *)
    prior : (float, 'f, 'd) Nx.t;  (** Their prior log densities, shape [[n]]. *)
    likelihood : (float, 'f, 'd) Nx.t;  (** Their log likelihoods. *)
    rank : (float, 'f, 'd) Nx.t;  (** Their ranks, in [(0, 1)]. *)
    lineage : 'd Nx.int32_t;
        (** The starting point each descends from, by the slice moves that
            replaced its ancestors: an index of the initial live points. *)
    born : 'd Nx.int32_t;
        (** The number of dead points when each was drawn. *)
    dead : 'u;
        (** The dead points, lowest first, on a leading axis of
            [budget * batch]; the rows past [deaths] are padding. *)
    dead_likelihood : (float, 'f, 'd) Nx.t;
        (** Their log likelihoods, [-inf] in the padding. *)
    shrinkage : (float, 'f, 'd) Nx.t;
        (** The expected fall in [ln X] at each, [0] in the padding. *)
    dead_lineage : 'd Nx.int32_t;  (** Their lineages. *)
    dead_born : 'd Nx.int32_t;
        (** The number of dead points when each was drawn. *)
    deaths : 'd Nx.int32_t;  (** The number of dead points. *)
    log_volume : (float, 'f, 'd) Nx.t;  (** The expected [ln X] left. *)
    log_evidence : (float, 'f, 'd) Nx.t;  (** [ln Z] of the dead points. *)
    steps : 'd Nx.int32_t;
        (** The steps taken, at most [budget]: at [budget] the dead buffer is
            full and {!step} leaves the state as it is. *)
    tolerance : (float, 'f, 'd) Nx.t;  (** The stopping tolerance in [ln Z]. *)
    batch : int;  (** The points a step deletes. *)
    budget : int;  (** The steps the dead buffer holds. *)
  }
  (** The type for states of nested sampling over positions ['u]. *)

  val ptree : ('u, 'd) Nx.Ptree.t -> (('u, 'f, 'd) state, 'd) Nx.Ptree.t
  (** [ptree u] is the structure of states over [u]. It reports [batch] and
      [budget]. *)

  val init :
    ('u, 'd) Nx.Ptree.t ->
    ?batch:int ->
    ?tolerance:float ->
    budget:int ->
    prior:('u -> (float, 'f, 'd) Nx.t) ->
    likelihood:('u -> (float, 'f, 'd) Nx.t) ->
    'u ->
    ('u, 'f, 'd) state
  (** [init u ?batch ?tolerance ~budget ~prior ~likelihood live] is the state
      with the live points [live], [n] independent draws of the prior. [batch]
      defaults to [n / 2] and [tolerance] to [1e-3]; the dead buffer holds
      [budget] steps.

      Raises [Invalid_argument] if [batch < 1] or [batch >= n], [budget < 1],
      [tolerance] is not positive, [live] holds no tensor or float tensors of
      two dtypes, or if a density returns other than a 0-d tensor or is NaN or
      [+inf] at a point. *)

  val step :
    ('u, 'd) Nx.Ptree.t ->
    prior:('u -> (float, 'f, 'd) Nx.t) ->
    likelihood:('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    ('u, 'f, 'd) state ->
    ('u, 'f, 'd) state
  (** [step u ~prior ~likelihood k s] deletes [s.batch] live points and replaces
      them, or is [s] if [s] has taken [s.budget] steps.

      Raises [Invalid_argument] through {!Nx.check} if [likelihood] is NaN or
      [+inf] at a point. *)

  val evidence :
    ('u, 'd) Nx.Ptree.t -> 'd Nx.Rng.key -> ('u, 'f, 'd) state -> ('u, 'f, 'd) Evidence.t
  (** [evidence u k s] is the evidence of the dead points of [s] and of its live
      points added as dead, [k] simulating the shrinkage sequences of its error
      and resampling its lineages. Its {!Evidence.sample} is every dead point,
      padding included at weight zero, and its {!Evidence.val-stop} is
      [Converged], or [Remaining r] if the live points could still add [r] nats,
      the tolerance or more, to [ln Z]: [infinity] while every point found has
      likelihood [0], since the volume left may hold all of [Z]. *)

  val run :
    ('u, 'd) Nx.Ptree.t ->
    ?batch:int ->
    ?tolerance:float ->
    budget:int ->
    prior:('u -> (float, 'f, 'd) Nx.t) ->
    likelihood:('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    'u ->
    ('u, 'f, 'd) Evidence.t
  (** [run u ?batch ?tolerance ~budget ~prior ~likelihood k live] steps from
      [init] until the live points' largest possible contribution changes [ln Z]
      by less than [tolerance], or for [budget] steps, and is the evidence then.
      At the default batch a step lowers [ln X] by about [0.69], so a posterior
      [H] nats from the prior needs about [H / 0.69] steps and a few more.

      Raises [Invalid_argument] as {!init} does. *)
end

module Smc : sig
  (** Sequential Monte Carlo by tempering.

      The particles move from the prior to the posterior through the tempered
      densities [prior + β likelihood], [β] rising from [0] to [1], and the
      product of their mean incremental weights estimates the evidence.

      {b Temperatures.} From [β] the next temperature is [1] if the incremental
      weights [exp ((1 - β) L)] keep half the effective sample size of the
      smallest step, the number of particles whose likelihood is not [0];
      otherwise it is the [β'] above [β] and below [1] where they keep exactly
      half, found by {!Jera.Root.bracket} to a relative [10⁻³].

      {b Moves.} Each step is waste-free (Dau and Chopin 2022): it resamples
      [resampled] ancestors, [M], from the [N] particles systematically by their
      incremental weights and runs [N / M - 1] moves from each on the tempered
      density, keeping every state, so the [N] particles are [M] chains of
      [N / M] states, equally weighted. Moves are in the coordinates whitened by
      the reweighted particles' mean and covariance, by one of two kernels
      ({!type-move}):

      - [Hmc], Hamiltonian transitions of one step size and one length, the
        length jittered uniformly in [(0, 2)] times its value, as {!Hmc.step}
        takes them. Both start at [1] and are tuned between temperatures, which
        are close, and fixed within one. The step size takes one Robbins-Monro
        step on its log toward a mean acceptance of [0.8]: [log eps] gains the
        mean acceptance less [0.8]. The length takes one Adam step of the ChEES
        criterion per move, as {!Hmc.warmup} tunes it, one search across the
        run, each gradient estimated from the [M] chains. The densities need a
        gradient.
      - [Slice], hit-and-run slice steps (Neal 2003) along directions of unit
        length; nothing is tuned and the densities need no derivative.

      {b Particles and ancestors.} The [N] particles of [start] and the [M]
      ancestors a step resamples, [resampled], are the run's two choices, and
      each chain's [N / M] states follow. Systematic resampling gives a
      particle [M w] copies in expectation, so a region holding a share
      [w < 1 / M] of the reweighted mass keeps an ancestor with probability at
      most [M w], and moves from the ancestors seldom reach a mode none of
      them is in. More particles keep more ancestors at the same chain length.

      {b Error.} Each temperature's mean incremental weight has a variance
      estimated from its [M] chains read as one stationary chain: their pooled
      autocovariances summed by Geyer's initial monotone sequence (Dau and
      Chopin 2022). {!Evidence.error} is the root of the relative variances
      summed over temperatures: the Monte Carlo error given the regions the
      particles reached, low when the chains are short beside their
      autocorrelation. A mode the particles lost is missing from [ln Z] and
      from the error alike. Independent runs, each with its own key and its
      own start of [N] prior draws, show it as estimates that disagree beyond
      their errors, but only where one of them kept the mode: [r] runs that
      each meet a region of share [w < 1 / M] all lose it with probability at
      least [(1 - M w)^r]. Map {!run} with {!Rune.val-vmap} over pairs of a
      key and a start.

      {b Densities.} [prior] and [likelihood] are densities over positions of
      the same structure, evaluated on the [M] chains of a move. The prior is
      normalised, so the evidence is the data's probability.

      {b Keys.} {!run}'s step [s] has the key [Nx.Rng.fold_in k s]. A step's
      resampling and its moves draw from its key alone. *)

  (** The type for the kernels that move the particles. *)
  type move =
    | Hmc  (** Hamiltonian transitions; the densities need a gradient. *)
    | Slice  (** Hit-and-run slice steps; no derivative. *)

  type ('u, 'f, 'd) state = private {
    particles : 'u;
        (** The particles, on a leading axis of [N]: particle [i] is state
            [i / M] of chain [i mod M]. *)
    prior : (float, 'f, 'd) Nx.t;  (** Their prior log densities, shape [[N]]. *)
    likelihood : (float, 'f, 'd) Nx.t;  (** Their log likelihoods. *)
    beta : (float, 'f, 'd) Nx.t;  (** The temperature, a scalar in [[0, 1]]. *)
    log_evidence : (float, 'f, 'd) Nx.t;  (** [ln Z] of the tempered density. *)
    variance : (float, 'f, 'd) Nx.t;  (** The variance of [log_evidence]. *)
    steps : 'd Nx.int32_t;  (** The temperatures taken. *)
    step_size : (float, 'f, 'd) Nx.t;
        (** The Hamiltonian moves' step size in whitened coordinates, a scalar.
        *)
    length : (float, 'f, 'd) Nx.t;
        (** Their trajectory length in whitened coordinates, a scalar. *)
    length_moment : (float, 'f, 'd) Nx.t;
        (** The second moment of the length's Adam search, a scalar. *)
    resampled : int;  (** [M], the chains of a step. *)
    move : move;  (** The kernel that moves the particles. *)
  }
  (** The type for states of tempering over positions ['u]. *)

  val ptree : ('u, 'd) Nx.Ptree.t -> (('u, 'f, 'd) state, 'd) Nx.Ptree.t
  (** [ptree u] is the structure of states over [u]. It reports [resampled] and
      [move], so a compiled function returns a state with both. *)

  val init :
    ('u, 'd) Nx.Ptree.t ->
    ?move:move ->
    ?resampled:int ->
    prior:('u -> (float, 'f, 'd) Nx.t) ->
    likelihood:('u -> (float, 'f, 'd) Nx.t) ->
    'u ->
    ('u, 'f, 'd) state
  (** [init u ?move ?resampled ~prior ~likelihood start] is the state at [β = 0]
      of the particles [start], [N] independent draws of the prior. [move]
      defaults to [Hmc]. [resampled] defaults to the largest divisor of [N] not
      above [sqrt N]: the evidence's error is consistent when the chains are
      long beside their number, [M] small beside [sqrt N] (Dau and Chopin 2022,
      theorem 2), and a thousand particles make 25 chains of 40.

      Raises [Invalid_argument] if [resampled] does not divide [N] into chains
      of two states or more, [start] holds no tensor or float tensors of two
      dtypes, or if a density returns other than a 0-d tensor or is NaN or
      [+inf] at a particle, or if the likelihood is [-inf] at every particle.
      Under {!run} a refusal names [Norn.Smc.init]. *)

  val step :
    ('u, 'd) Nx.Ptree.t ->
    prior:('u -> (float, 'f, 'd) Nx.t) ->
    likelihood:('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    ('u, 'f, 'd) state ->
    ('u, 'f, 'd) state
  (** [step u ~prior ~likelihood k s] moves the particles of [s] to the next
      temperature. At [β = 1] it moves them on the posterior and leaves the
      evidence as it is.

      Raises [Invalid_argument] through {!Nx.check} if a density is NaN or
      [+inf] at a particle. *)

  val evidence : ('u, 'f, 'd) state -> ('u, 'f, 'd) Evidence.t
  (** [evidence s] is the evidence of the tempered density at [s.beta], the
      posterior's at [β = 1], with the particles as its sample. Its
      {!Evidence.val-stop} is [Converged] at [β = 1], else [Temperature s.beta].
  *)

  val run :
    ('u, 'd) Nx.Ptree.t ->
    ?move:move ->
    ?resampled:int ->
    budget:int ->
    prior:('u -> (float, 'f, 'd) Nx.t) ->
    likelihood:('u -> (float, 'f, 'd) Nx.t) ->
    'd Nx.Rng.key ->
    'u ->
    ('u, 'f, 'd) Evidence.t
  (** [run u ?move ?resampled ~budget ~prior ~likelihood k start] steps from
      [init] until [β = 1], or for [budget] temperatures, and is the evidence
      then.

      Raises [Invalid_argument] as {!init} does, and if [budget < 1]. *)
end

(**/**)

module Float_print : sig
  (** The numbers in summaries and evidence, for tests. Each rounds once from
      the exact value, to nearest, ties to even. Negative zero keeps its sign.
      NaNs print as [nan] and infinities as [inf] and [-inf]. *)

  val g : int -> float -> string
  (** [g p x] writes [x] with [p] significant digits (at least one), omitting
      trailing fractional zeros. For a decimal exponent below [-4] or at least
      the precision it uses exponential notation, as [g 6 1.5e-5] gives
      [1.5e-05]. *)

  val f : int -> float -> string
  (** [f n x] writes [x] with [n] digits after the point (at least zero).
      [f 2 0.125] is [0.12]. *)
end
