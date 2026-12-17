(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Gradient-descent optimizers.

    Vega is the optimizer layer of the Raven ecosystem. Its optimizers step
    whole parameter structures, any value with an {!Nx.Ptree.t}. Optimizer state
    has the shape of the parameters themselves: each algorithm keeps its
    per-parameter accumulators as values of the user's own structure type, in a
    small record the training loop threads explicitly ({!type:sgd_state},
    {!type:adam_state}). Steps are pure: a step takes a state and returns the
    next one, so a training step is an ordinary function of [(params, state)],
    and checkpointing an optimizer means saving a record of parameter-shaped
    values.

    There is no optimizer object; composition is function application. Transform
    gradients before the step (for example {!clip_by_global_norm}) and derive
    the step's learning rate from the state's step counter with a schedule
    ({!Schedule}). Each state record is a structure itself ({!adam_ptree},
    {!sgd_ptree}), so a whole training step (forward, backward and update) is
    one function of [(params, state)] that one [Rune.jit] call compiles into a
    single program on any device, the state riding it as ordinary argument and
    result leaves:

    {[
    let model = Nx.Ptree.instantiate (module Model)
    let state = Nx.Ptree.pair model (Vega.adam_ptree model)
    let sched = Vega.Schedule.cosine_decay ~init_value:1e-3 ~decay_steps:1000 ()

    let step =
      Rune.jit
        Nx.Ptree.(tensor @-> tensor @-> state @-> returns (pair tensor state))
        (fun inputs targets (params, opt) ->
          let loss, grads =
            Rune.value_and_grad model (objective inputs targets) params
          in
          let grads = Vega.clip_by_global_norm model ~max_norm:1.0 grads in
          let params, opt =
            Vega.adamw_step model ~lr:sched opt ~params ~grads
          in
          (loss, (params, opt)))

    let loss, s = step inputs targets (Nx.Ptree.donate state s)
    ]}

    Hyperparameters that do not change across steps, each step's scalar
    coefficients ([b1], [b2], [eps], [momentum], [trust_coefficient],
    {!rmsprop_step}'s [decay], {!adan_step}'s [b3], {!adafactor_step}'s
    [decay_rate]) and {!clip_by_global_norm}'s [max_norm], are compile-time
    constants, so a sweep over any of them compiles once per value.
    Everything that does (the moments, the step counter, the learning rate
    and the weight decay) is a tensor leaf or derived from one, so the
    compiled program replays correctly on every call, with no retracing. A rate's numbers are data ({!Schedule}), so runs
    that differ only in their rates share one program. A caller that donates
    the state ({!Nx.Ptree.donate}) lets the step write the next one into its
    memory.

    Every function over parameters takes their structure first, a
    [('p, 'd) Nx.Ptree.t] built with [Nx.Ptree.instantiate], ['d] the set the
    parameters lie on; see {!section-structures} for what it checks.

    The optimizers are {!sgd_step}, {!lars_step}, {!muon_step}, {!adam_step},
    {!adamw_step}, {!radam_step}, {!lamb_step}, {!rmsprop_step},
    {!adagrad_step}, {!adan_step}, {!lion_step}, {!adafactor_step} and
    {!lbfgs_step}, each with its [*_init]. *)

(** {1:structures Parameters and states}

    A function over parameters walks its values with their structure [p]. Seven
    rules hold:

    - {b One skeleton.} The parameters, the gradients and each part of a state
      that has the parameters' shape visit the same leaves and reports under [p]
      (the same {!Nx.Ptree.val-visits}) and have equal dtypes leaf by leaf. At
      each leaf a step moves, they have equal shapes too, except that the parts
      of an {!type-adafactor_state} and the [s] and [y] of an
      {!type-lbfgs_state} have the shapes those types state. Every step raises
      [Invalid_argument] naming itself, the first path at which a value differs,
      what the value holds there and what it should, for example
      ["Vega.adam_step: the root: length 1 in the gradients, length 2 in the
       parameters"] or
      ["Vega.adam_step: w: shape [3] in the gradients, expected [2; 3]"]. A
      skeleton mismatch raises before any leaf is stepped or any rule asked
      ({!section-decay}); a dtype or a shape mismatch raises at its leaf. The
      other functions that take two values raise as {!Nx.Ptree.map2} does.
    - {b Non-parameter leaves.} A structure may carry tensors that are not
      parameters: an {!Nx.Rng.type-key} threaded through a compiled step, a
      counter, a batch of indices. [Rune.grad] does not differentiate them, and
      a step passes every leaf whose dtype is neither a float nor a complex one
      through unchanged, in the parameters and in the state. Its shape may
      change from one step to the next, as a last batch's does, but not under
      {!lbfgs_step}, whose history holds every leaf. So one structure serves the
      objective, the gradient and the update.
    - {b Complex leaves.} A complex parameter is two real coordinates per
      element, its real and imaginary parts, and a step moves them as it moves
      real parameters, each part with its own state: Adam's second moment of
      a complex leaf holds the real part's average in its real part and the
      imaginary part's in its imaginary part. The coordinates' gradient is the
      conjugate of the [Rune.grad] of a real objective, [∂f/∂x - i ∂f/∂y] for
      [z = x + iy], so a step descends along that conjugate: [sgd_step] moves
      [z] to [z - lr * conj g], and its velocity holds [conj g]. A norm over
      a leaf ({!lars_step}, {!lamb_step}, {!adafactor_step}'s clipping) sums
      both parts, and {!adafactor_step} factors each part as a leaf of the
      complex leaf's shape. {!muon_step} steps the two parts together, as one
      real matrix ({!section-muon}). The parts compute at float32 for
      complex64 and at float64 for complex128.
    - {b States are structures.} {!sgd_ptree}, {!adam_ptree}, {!rmsprop_ptree},
      {!adagrad_ptree}, {!adan_ptree}, {!lion_ptree}, {!adafactor_ptree} and
      {!lbfgs_ptree} are a state's structure over [p]. A state's leaf paths are
      its field name followed by the parameter's path ([mu.blocks.0.w]), and the
      field's name for a scalar: [step] for the counter, and L-BFGS's [newest].
      So a state is named in a compiled step's signature and saved with its
      paths as the names of its tensors.
    - {b Precision.} A step computes each leaf at float32, or at float64 for a
      float64 or complex128 leaf, and returns the parameters and the state at
      their own dtypes, so a float16 or bfloat16 leaf is rounded once, when
      stored, as {!section-half} states. Constants that depend only on
      hyperparameters are computed on the host in float64; scalars of the step
      counter, once per step at the leaf's compute dtype, [1 - b^t] without
      cancellation.
    - {b Placement.} A state lies with the parameters: its parts beside their
      leaves, its scalars (the counter, L-BFGS's [newest]) whole on each device
      of the parameters' set. Every [*_init] raises [Invalid_argument] naming
      itself if the parameters hold no array, which leaves no placement for the
      scalars.
    - {b Memory.} Each new parameter and each part of a new state reads the one
      it replaces at each element's own index, or is it, but for a part that
      keeps the gradients ({!adan_step}'s [prev_grads], {!lbfgs_step}'s [grads])
      and, in every step but {!lbfgs_step}, a complex leaf's parameter and
      parts, which the step splits into their real and imaginary parts and joins
      again, reading no element at its own index. So under [Rune.jit] with the
      parameters and the state donated ({!Nx.Ptree.donate}), each of the others
      takes a donated leaf's memory, as [Rune]'s donation rule states, and the
      step allocates none of them. A part that keeps the gradients takes their
      memory where they are donated too, and may take new memory otherwise, as a
      complex leaf's may. What else the step holds, values computed apart and
      copies that order its stores, is the compiler's ([Rune.footprint]). *)

(** {1:half Half-Precision Leaves}

    A step stores a float16 or bfloat16 leaf, parameter or state, with
    stochastic rounding: a computed value [x] between two neighbouring values
    [lo < x < hi] of the dtype is stored as [hi] with probability
    [(x - lo) / (hi - lo)] and as [lo] otherwise. Each store errs by less than
    one spacing and is [x] in expectation, so an update or a decay below half
    a spacing still moves its value on average, where rounding to nearest
    would lose it at every step; where nothing pulls a value back, the errors
    add as a random walk. The probability is exact for bfloat16 and for
    float16's normal values, and within [2^-16] at float16's subnormal ones. A
    value the dtype holds is stored exactly, a zero with [x]'s sign; NaN, an
    infinity and a value beyond the largest finite one are stored as
    {!Nx.cast} stores them.

    Each store draws its own word per element from {!Nx.Rng.bits} and takes 16
    random bits of it, so a leaf's stores, a parameter's and its moments', round
    independently. The draws are a function of the state's counter, the leaf's
    path and the part stored, the same at every placement. So a step is
    deterministic: equal inputs give equal bits wherever they lie, a checkpoint
    resumes bit for bit at any placement, copies of one state stepped with equal
    gradients stay equal, and a leaf added to the structure changes no other
    leaf's draws. Under a step that sums over a leaf ({!lars_step},
    {!muon_step}, {!lamb_step}, {!adafactor_step}), a leaf cut across devices is
    the exception. Its bits depend on its placement, since a float sum over a
    cut axis rounds as {!Nx.section-reductions} and {!Nx.section-contraction}
    state, and {!muon_step} chooses its product by the cut ({!section-muon}).
    Two states stepped at equal counters draw alike at equal paths, as identical
    sub-models with a state each, or two models in one process, do: each store
    is still unbiased, but their rounding errors correlate. The counter is an
    input of every step: a state re-made at each step, by its [*_init], repeats
    its draws, and a value whose update is below half a spacing then stalls as
    under rounding to nearest. Thread the state from step to step. Under
    [Rune.jit] the draws are the same, so a compiled step stores an element
    apart from an eager one only where its float32 value differs, and then by
    one spacing. No two stores read one word of draws, so a compiled step
    computes each store's draws where it stores.

    A step raises [Invalid_argument] on a parameter of 8 or 4 bits. Stored
    rounded to nearest, it would lose every update below half a spacing, and
    training would stop with nothing to show it. A frozen one, such as a
    quantised base under trained adapters, is left out of the structure the step
    takes ({!section-parts}). Float16 cannot hold an average of squared
    gradients: below its least subnormal, [2^-24], the average is zero, and the
    steps that keep one divide by its root. {!adam_step}, {!adamw_step},
    {!radam_step}, {!lamb_step}, {!rmsprop_step}, {!adagrad_step}, {!adan_step}
    and {!adafactor_step} raise on a float16 leaf too. Bfloat16 has float32's
    range.

    To follow the float32 trajectory, keep the parameters at float32 and cast
    them to the compute dtype inside the objective: [Rune.grad] then returns
    float32 gradients, and the state is float32.

    {[
    let objective p = loss (Nx.Ptree.cast (module Model) Nx.bfloat16 p)
    ]} *)

(** {1:schedules Schedules}

    A schedule maps a step counter to a rate ({!section-rates}); it is a plain
    function from a scalar [int32] step tensor to a scalar [float32] rate
    tensor beside it. A step takes a schedule as [~lr], or as [~weight_decay]
    for a step that decays, and applies it to its state's counter — tensor
    arithmetic, so the same code runs eagerly and inside a compiled step. *)

module Schedule = Schedule

(** {1:gradients Gradient Transformations}

    Pure functions on gradient structures, applied between the backward pass and
    the optimizer step. *)

val clip_by_global_norm : ('p, 'd) Nx.Ptree.t -> max_norm:float -> 'p -> 'p
(** [clip_by_global_norm p ~max_norm grads] scales [grads] so that their norm,
    {!Nx.Ptree.norm} at float32, does not exceed [max_norm]. Gradients within
    the bound (including all-zero gradients and a structure of no array) are
    returned unchanged; larger ones are scaled by [max_norm /. norm],
    preserving their direction. Leaves that are neither floats nor complex are
    returned unchanged.

    The scale factor is computed in float32 tensor arithmetic and selected with
    {!Nx.where} — no host read — so the transform traces under [Rune.jit] on any
    device and can sit between a jitted backward pass and a jitted optimizer
    step.

    Raises [Invalid_argument] if [max_norm] is not positive. *)

val clip_by_value : ('p, 'd) Nx.Ptree.t -> max:float -> 'p -> 'p
(** [clip_by_value p ~max grads] clips every gradient element to the interval
    \[[-. max];[max]\], each part of a complex one, with [max] rounded to the
    leaf's dtype (or its parts'). A NaN element stays NaN. Leaves that are
    neither floats nor complex are returned unchanged.

    Raises [Invalid_argument] if [max] is not positive. *)

(** {1:loss_scaling Loss Scaling}

    Float16 gradients underflow: activations and gradients that fit float16
    still produce per-element gradient contributions below [2^-24], which round
    to zero. Loss scaling multiplies the loss by a large factor before the
    backward pass, scaling every gradient with it, and divides the gradients
    back down in the optimizer step. A {!Loss_scale.dynamic} scale also adapts
    itself: a step whose gradients overflowed (hold a NaN or an infinity) is
    skipped and the scale backs off; long runs of finite steps grow it back.

    An overflow is seen only as an infinity or a NaN. [float8_e4m3fn] and
    [float4_e2m1fn] have no infinity: {!Nx.cast} and every operation store a
    value past their range as the largest they hold, and a gradient computed
    from it is finite and wrong. So no value between the loss and the gradients
    may have such a dtype. {!Loss_scale.scale} raises on a loss that has one,
    and nothing sees the values after it: an objective that casts its weights to
    [float8_e4m3fn] and computes with them must be differentiated without a
    scale.

    {!Loss_scale.step} wraps one optimizer step, here Adam's over the parameters
    and its state, with a scale made where the parameters lie
    ([Vega.Loss_scale.dynamic Nx.Host.on] on the host):

    {[
    let model_state = Nx.Ptree.pair model (Vega.adam_ptree model)

    let step ((params, opt), ls) =
      let objective p = Vega.Loss_scale.scale ls (loss p) in
      let _, grads = Rune.value_and_grad model objective params in
      Vega.Loss_scale.step model model_state ls ~grads
        (fun grads -> Vega.adam_step model ~lr opt ~params ~grads)
        (params, opt)
    ]}

    Bfloat16 shares float32's exponent range and needs no scale. Under
    [Loss_scale.static at 1.0], {!Loss_scale.step} only skips the steps whose
    gradients are not finite. *)

(** Loss scales for float16 training, after JAX's [jmp]. *)
module Loss_scale : sig
  type 'd t = { scale : 'd Nx.float32_t; good_steps : 'd Nx.int32_t }
  (** The type for loss scales on the set ['d]: the current scale factor and
      the number of consecutive finite steps since it last changed, both
      scalar tensors. [good_steps] is [-1] for a {!static} scale. Both are
      tensors so that a compiled step takes them as arguments and returns them
      ({!walk}); a captured float would be a constant of the program. *)

  val static : 'd Nx.Placement.t -> float -> 'd t
  (** [static at s] is the fixed scale [s] at [at], whole on each of its
      devices: {!val-step} never changes it.

      Raises [Invalid_argument] if [s] is not positive. *)

  val dynamic : ?init:float -> 'd Nx.Placement.t -> 'd t
  (** [dynamic at] is a fresh adaptive scale at [at], whole on each of its
      devices, adjusted by {!val-step}. [init] defaults to [32768.] ([2^15]).

      Raises [Invalid_argument] if [init] is not positive. *)

  val scale : 'd t -> (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t
  (** [scale ls x] is [x] times the current scale, at [x]'s dtype. Apply it to
      the loss, inside the differentiated objective.

      Raises [Invalid_argument] if [x]'s dtype has no infinities. *)

  val step :
    ?growth_interval:int ->
    ?growth_factor:float ->
    ?backoff_factor:float ->
    ('p, 'd) Nx.Ptree.t ->
    ('s, 'd) Nx.Ptree.t ->
    'd t ->
    grads:'p ->
    ('p -> 's) ->
    's ->
    's * 'd t
  (** [step p s ls ~grads update x] is one optimizer step from [x] under the
      loss scale [ls], and the scale for the next step. [grads] are gradients of
      the scaled loss, with structure [p]; [x], typically the parameters and the
      optimizer state, has structure [s].

      [step] divides every float or complex leaf of [grads] by the current
      scale, a float leaf narrower than float32 at float32 and rounded back to
      its dtype, any other at its own dtype, and checks that every element of
      the result is finite. A leaf that is neither float nor complex passes
      through.
      - If it is, the step is [update grads'] for the divided gradients
        [grads']. A {!dynamic} scale counts the finite step; once its count of
        consecutive finite steps, this one included, is at least
        [growth_interval] (default [2000]), it is multiplied by [growth_factor]
        (default [2.]) and the count restarts.
      - Otherwise the step is skipped: it is [x], every tensor of it, the
        optimizer's counters included. A {!dynamic} scale is multiplied by
        [backoff_factor] (default [0.5]) and the count restarts.

      A {!static} scale is returned unchanged. [step] is tensor arithmetic: it
      always computes [update grads'] and selects with {!Nx.where}, so it
      compiles under [Rune.jit] into one program whatever the gradients.

      Raises [Invalid_argument] if [growth_interval], [growth_factor] or
      [backoff_factor] is not positive, or as {!Nx.Ptree.map2} does if
      [update grads'] and [x] differ in structure. *)

  val walk : ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> 'd t -> 'e t
  (** [walk c ls] walks a loss scale at [c]'s path: the fixed tensors [scale]
      then [good_steps], at those fields, reporting nothing. Its structure is
      [Nx.Ptree.v Vega.Loss_scale.walk], and a structure holding one walks it
      with [Nx.Ptree.Walk.field c "loss_scale" Vega.Loss_scale.walk]. *)
end

(** {1:rates Rates}

    A step's [~lr], and the [~weight_decay] of a step that decays
    ({!section-decay}), is a function of the step counter, as a {!Schedule}
    is: the step applies it to its state's counter of completed steps and
    casts the scalar float tensor it gives to the dtype each leaf computes at
    ({!section-structures}). A constant rate is {!val-rate}; a rate exact at
    float64 is one at that dtype placed beside the counter,
    [let r = Nx.scalar Nx.float64 0.1 in fun step -> Nx.place (Nx.beside
    step) r]. Either is tensor arithmetic beside the counter, which is what
    makes the rate track correctly under [Rune.jit]. A number made outside
    the rate's function, as [r] is, is data of a compiled step, so runs that
    differ in it share one program; one made inside it, such as
    [Nx.scalar_at (Nx.placement step) Nx.float64 0.1], is a constant of the
    program.

    Every step raises [Invalid_argument] naming itself if its state's counter,
    L-BFGS's [newest] or a rate is not a scalar, for example
    ["Vega.adam_step: expected a scalar lr, got shape [2; 1]"]. *)

val rate : float -> 'd Schedule.t
(** [rate v] is the schedule that always returns [v], which serves any
    parameter dtype and set, as a learning rate or as a weight decay:
    [Vega.adamw_step p ~lr:(Vega.rate 1e-3) ~weight_decay:(Vega.rate 0.01)].
    Its number is data, as a {!Schedule}'s are.

    Raises [Invalid_argument] if [v] is negative or NaN. *)

(** {1:decay Weight Decay}

    {!lars_step}, {!muon_step}, {!adamw_step}, {!lamb_step} and {!adan_step}
    decay the parameters. A step adds [wd * p] to a leaf's direction before
    its rate scales it, as each step's formula shows, where [wd] is the
    [~weight_decay] rate at the state's counter ({!section-rates}). The decay
    is decoupled (Loshchilov and Hutter, 2019). It acts on the parameters
    directly rather than through the gradient, so an adaptive step does not
    rescale it by the gradient history. It is computed inside the step, with
    the update, so a half-precision leaf stores both in its one rounding
    ({!section-half}) and a decay below half a spacing still moves it on
    average.

    The decay is scaled by the whole learning rate, with the rest of the
    direction. At counter [t], {!adamw_step} decays a leaf [p] by
    [lr t * weight_decay t * p], so a learning rate that falls over training
    lowers the decay with it. Loshchilov and Hutter's decay [λ] is
    multiplied by the schedule's multiplier [η_t] alone, of a rate
    [lr = η_t α], so their [λ] is [weight_decay * α].

    [~decays path shape] says whether the leaf at [path], of shape [shape],
    decays; by default every leaf does. A step asks it on the host while the
    step is built, once for each float or complex leaf, with the parameter's
    own shape, so under [Rune.jit] its answers are constants of the program
    as [b1] is. A leaf it rejects leaves the term out of its direction, so
    it steps as it would with no decay. Under {!adamw_step} it steps as
    {!adam_step} steps it, bit for bit. The state's structure does not
    depend on the rule, so a checkpoint resumes under another rule.

    A layer's weights, its matrices and embeddings, are commonly decayed,
    and its shifts and scales are not. Which leaf is which is its role, and
    a model's field names hold it. For layers that name their weights [w]
    and [table], and their biases and normalisation parameters [b], [gamma]
    and [beta]:

    {[
    let decays path _ =
      match List.rev (Nx.Ptree.Path.segments path) with
      | Nx.Ptree.Path.Field ("w" | "table") :: _ -> true
      | _ -> false

    let params, opt =
      Vega.adamw_step model ~lr ~weight_decay:(Vega.rate 1e-6) ~decays opt
        ~params ~grads
    ]}

    A rule on the rank, [Array.length shape >= 2], also decays each bias and
    normalisation scale of a model that stacks its blocks along a new axis to
    scan over them. Nothing checks a rule against the model, so a name the
    model does not use matches no leaf, silently.

    {!lars_step} and {!lamb_step} also take [~adapts], a rule of the same
    kind for their trust ratio, independent of [~decays]. A recipe that
    leaves the same leaves out of both passes the rule twice:
    [Vega.lars_step model ~lr ~decays ~adapts:decays opt ~params ~grads]. *)

(** {1:parts Settings that differ across parameters}

    A part of the model that takes its own rate, its own optimizer or no step
    at all is a part of the value. Each part is stepped by a call of its own,
    with its own description and state.

    A part that follows the model's structure, such as a trunk or a head, is
    a record field or a list element. Its description made with [Nx.Ptree.v]
    and {!Nx.Ptree.Walk.structure} keeps each leaf's path from the root of
    the model, such as [trunk.fc.w], so the part's half-precision draws
    ({!section-half}) are those of an unsplit step at equal counters, and two
    parts with equal paths inside them draw apart:

    {[
    let part name p =
      Nx.Ptree.v (fun c x -> Nx.Ptree.Walk.(field c name (structure p)) x)

    let trunk = part "trunk" trunk_p and head = part "head" head_p
    ]}

    A part that follows the kind of leaf across every layer, such as the
    matrices {!muon_step} takes where {!adamw_step} takes the other leaves,
    is the model itself over optional arrays, [None] at the leaves outside
    the part. For a model of structure [M] its description is
    [Nx.Ptree.nest (module M) Nx.Ptree.(option tensor)], which keeps every
    leaf's path and so its draws. One function [kind] from a leaf's path to
    its part cuts the model, so that each leaf is in one part. [only k x] is
    the part [k] of [x], and [over part x] lays a stepped part back over the
    parameters [x]:

    {[
    let only k x =
      Nx.Ptree.Payload.map (module M)
        (fun path a -> if kind path = k then Some a else None)
        x

    let over part x =
      Nx.Ptree.Payload.map2 (module M)
        (fun _ a x -> Option.value a ~default:x)
        part x
    ]}

    The gradients are cut as the parameters are. A part's state holds an
    array for each leaf of the part and none for the others. A step given
    one part's state and another part's parameters raises as
    {!section-structures} states. Three limits hold:

    - Nothing checks the function against the model, so a name the model
      does not use matches no leaf, silently.
    - A structure's fixed arrays ({!Nx.Ptree.Walk.tensor}) belong to no
      part. Every part and its state hold them, and each part's call steps
      the float and complex ones. A structure stepped by kind must hold no
      float or complex one.
    - A description made with {!Nx.Ptree.v} holds arrays alone, with no
      position to leave empty, so its parts follow its fields.

    The gradient is clipped whole, before it is split, so that its norm spans
    every part. The decay is scaled by the learning rate ({!section-decay}),
    so a part stepped at a tenth of the rate also decays at a tenth. A frozen
    part is left out of what is differentiated and stepped. The objective
    takes the trainable part and reads the frozen one as a value it is given,
    as in [Rune.grad head (fun h -> loss { params with head = h }) params.head].

    A setting of one step that a leaf's path and shape decide, whether it
    decays ({!section-decay}), whether its trust ratio applies ({!lars_step})
    or how it holds its matrices ({!section-muon}), is a rule on the leaf. A
    step asks its rules while it is built, and its state's structure does not
    depend on their answers. A rate is a function of a state's counter and
    another optimizer keeps another state, so each is another call, over a
    part. *)

(** {1:sgd Stochastic Gradient Descent} *)

type ('p, 'd) sgd_state = { velocity : 'p; step : 'd Nx.int32_t }
(** The state for {!sgd_step}, {!lars_step} and {!muon_step}: the momentum
    velocity, with the shape of the parameters, and the number of completed
    steps as a scalar tensor. Every
    state carries its counter, so a {!Schedule} applies to [st.step] whichever
    optimizer is stepping. *)

module Sgd_state : Nx.Ptree.S with type ('p, 'd) t = ('p, 'd) sgd_state
(** The structure of SGD states. Its [walk] visits [velocity] at the field
    ["velocity"] as a position of the parameter, then [step] at ["step"] as a
    fixed [int32] tensor. Use it with {!Nx.Ptree.Payload} and {!Nx.Ptree.cast};
    transformations take {!sgd_ptree}. *)

val sgd_ptree : ('p, 'd) Nx.Ptree.t -> (('p, 'd) sgd_state, 'd) Nx.Ptree.t
(** [sgd_ptree p] is [Nx.Ptree.nest (module Sgd_state) p], the structure of an
    SGD state over parameters of structure [p]. It visits [velocity.]{e path}
    for each of [p]'s visits, in [p]'s order, then [step]. A compiled step names
    it beside the parameters:

    {[
    let state = Nx.Ptree.pair model (Vega.sgd_ptree model)
    ]} *)

val sgd_init : ('p, 'd) Nx.Ptree.t -> 'p -> ('p, 'd) sgd_state
(** [sgd_init p params] is the initial state for optimizing [params]: an
    all-zero velocity of [params]' shape and [step = 0]. *)

val sgd_step :
  ('p, 'd) Nx.Ptree.t ->
  lr:('d Nx.int32_t -> (float, 'b, 'd) Nx.t) ->
  ?momentum:float ->
  ('p, 'd) sgd_state ->
  params:'p ->
  grads:'p ->
  'p * ('p, 'd) sgd_state
(** [sgd_step p ~lr st ~params ~grads] is [(params', st')] after one step of
    gradient descent with heavy-ball momentum. Per element:

    {v
    v' = momentum * v + g
    p' = p - lr * v'
    v}

    [lr] gives the rate at the counter ({!section-rates}); [momentum] defaults
    to [0.], plain gradient descent: the velocity is then the last gradient,
    and the input velocity is not read at all. The counter is read, for the rate
    and for the draws of half-precision leaves ({!section-half}), and advances
    by one. The whole step is tensor arithmetic over [(params, st)], so it
    traces under [Rune.jit].

    Raises [Invalid_argument] if [momentum] is outside \[[0];[1]\), or as
    {!section-structures} states if [grads], or [st.velocity] when [momentum] is
    not [0.], does not have [params]' skeleton. *)

(** {1:lars LARS} *)

val lars_init : ('p, 'd) Nx.Ptree.t -> 'p -> ('p, 'd) sgd_state
(** [lars_init] is {!sgd_init}: LARS keeps SGD's momentum velocity. *)

val lars_step :
  ('p, 'd) Nx.Ptree.t ->
  lr:('d Nx.int32_t -> (float, 'b, 'd) Nx.t) ->
  ?momentum:float ->
  ?trust_coefficient:float ->
  ?weight_decay:('d Nx.int32_t -> (float, 'c, 'd) Nx.t) ->
  ?decays:(Nx.Ptree.Path.t -> int array -> bool) ->
  ?adapts:(Nx.Ptree.Path.t -> int array -> bool) ->
  ?nesterov:bool ->
  ('p, 'd) sgd_state ->
  params:'p ->
  grads:'p ->
  'p * ('p, 'd) sgd_state
(** [lars_step p ~lr st ~params ~grads] is [(params', st')] after one LARS step
    (You, Gitman and Ginsburg, 2017), for large-batch SGD: each leaf is a layer
    whose step is scaled by the ratio of its weights' norm to its update's norm.
    Per leaf, with [|x|] the L2 norm over the leaf's elements and [eta] the
    trust coefficient:

    {v
    u  = g + wd * p
    r  = eta * |p| / |u|, or 1 if |p| = 0 or |u| = 0
    v' = momentum * v + r * u
    p' = p - lr * v'
    v}

    With [nesterov], the last line is [p' = p - lr * (r * u + momentum * v')].
    [wd] is the weight decay at the counter ({!section-decay}); a leaf that does
    not decay takes [u = g], in the ratio as in the step. The ratio takes the
    norm of the decayed update, as LAMB does (You et al., 2020), where the 2017
    paper's eq. 6 divides by [|g| + wd * |p|]; the two agree where the decay is
    small against the gradient. A leaf whose weights are zero, such as a bias at
    initialisation, takes [r = 1], the momentum SGD step at [lr], and a zero
    update stays zero.

    [~adapts path shape] says whether the leaf takes the trust ratio; by
    default every leaf does, as the paper's LARS adapts its biases too
    (Fig. 2). It is asked as [~decays] is ({!section-decay}), on the host
    while the step is built, and is independent of it. A leaf it rejects
    takes [r = 1]: without [nesterov], one that does not decay steps as
    {!sgd_step} with the same positive [momentum] steps it, bit for bit.
    Recipes that leave biases and normalisation parameters out of both the
    adaptation and the decay, as BYOL (Grill et al., 2020, §3.3) and Barlow
    Twins (Zbontar et al., 2021) do, pass one rule to both:
    [~decays:r ~adapts:r].

    [lr] is the paper's global rate and [trust_coefficient] its [eta],
    defaulting to [0.001]. [momentum] defaults to [0.9], [weight_decay] to
    [Vega.rate 0.01], [nesterov] to [false]. The learning rate scales the
    velocity rather than entering it, as in {!sgd_step}.

    Raises [Invalid_argument] if [momentum] is outside \[[0];[1]\), if
    [trust_coefficient] is not positive and finite, or as {!section-structures}
    states if [grads] or [st.velocity] does not have [params]' skeleton. *)

(** {1:muon Muon}

    Muon (Jordan et al., 2024) steps a matrix along the orthogonal factor of
    its momentum [d]. For [d = u s vᵀ] that factor is [u vᵀ], whose singular
    values are all [1]. [orth d] approximates it by five steps of an
    iteration from [d / |d|], [|d|] the Frobenius norm. It keeps [d]'s
    singular vectors. Up to rounding, a singular value of at least
    [|d| / 300] becomes one in \[[0.68];[1.21]\], no value exceeds [1.21],
    and a zero one stays zero, so a [d] of low rank steps along its own
    directions alone.

    [orth d] is zero where [d]'s greatest magnitude is below the least
    positive normal float of the dtype the leaf computes at
    ({!section-structures}). Where [d] and [c * d], [c] positive, are both
    above that bound, it is the same for both up to rounding, and bit for bit
    where [c] is a power of two and no element of either overflows or is
    subnormal. A step does not shrink with the velocity. So a matrix the
    objective stops reading, or reads at some steps only, keeps moving along
    its last direction at the full rate until [d] decays below that bound,
    over a thousand steps at float32 and the default [momentum]. Such a
    matrix must stay out of what {!muon_step} steps. A NaN or an infinity in
    [d] makes every element of its matrix NaN.

    A leaf holds its matrices as [~stacks] says. [stacks path shape] is the
    number of leading axes along which the leaf at [path] stacks them. Each
    matrix has the next axis as its rows and the axes after it, merged, as
    its columns. So [~stacks:(fun _ _ -> 0)] reads a leaf of two axes as one
    matrix and a convolution kernel [[out; k…; in]] as one matrix of [out]
    rows, and [~stacks:(fun _ shape -> Array.length shape - 2)] reads a batch
    of matrices over its last two axes ({!Nx.section-matrices}). The rule
    cannot give a matrix rows of several axes, as [[heads; d; out]] read as
    one matrix of [out] columns. It is asked as [~decays] is
    ({!section-decay}), of each leaf of two axes or more. A stack of vectors,
    such as the biases of blocks stacked along a new axis, has two axes and
    no matrix. It must stay out by its path ({!section-parts}), and a rule
    that answers [1] for it raises. Without [~stacks], a leaf of two axes is
    one matrix and a leaf of more raises.

    A complex leaf of [m] rows and [n] columns steps as the real matrix by
    which it acts on its real coordinates, [[[re, -im]; [im, re]]] of [2m]
    rows and [2n] columns, so its step scales by [0.2 * sqrt (2 * max m n)].
    The orthogonal factor of that matrix is the matrix of the leaf's complex
    factor [u vᴴ]. The velocity holds the leaf's two parts, as every state
    does ({!section-structures}).

    A leaf cut across devices ({!Nx.section-devices}) along an axis that
    stacks its matrices steps where it lies, each device stepping the
    matrices it holds. So does a real leaf cut along the rows or along the
    columns of its matrices. Each step of the iteration then multiplies the
    matrix by its transpose in the product that sums over the cut axis, a
    square whose side is the extent of the axis that is not cut. Each device
    holds that square whole, multiplies it by itself and moves one partial
    sum of it at each step of the iteration ({!Nx.section-contraction}), so
    a leaf is best cut along the longer axis of its matrices. A leaf cut
    along neither sums over its longer axis, which gives the smaller square.
    The step of a leaf cut along an axis of its matrices differs by rounding
    from the step of the same leaf uncut or cut along the other axis. Up to
    rounding each has the properties of [orth d] stated above.

    A cut along an axis merged into the columns is a cut along the columns
    where a reshape keeps it ({!Nx.section-shapes}). A real leaf must be cut
    along at most one axis of its matrices and a complex leaf along neither,
    since its real matrix joins its parts along both. {!muon_step} raises on
    any other cut. Before the step, place such a leaf, its gradient and its
    velocity at a placement the step takes ({!Nx.place}).

    Muon is a step for the matrices of a network's hidden layers. An
    embedding table and an output layer are matrices by their shape and
    commonly take another optimizer. Nothing here tells them apart, so they
    are another part by their paths ({!section-parts}), as the leaves of
    fewer than two axes are. *)

val muon_init : ('p, 'd) Nx.Ptree.t -> 'p -> ('p, 'd) sgd_state
(** [muon_init] is {!sgd_init}: Muon keeps SGD's momentum velocity, and the
    structure of its state over [p] is [sgd_ptree p]. *)

val muon_step :
  ('p, 'd) Nx.Ptree.t ->
  lr:('d Nx.int32_t -> (float, 'b, 'd) Nx.t) ->
  ?momentum:float ->
  ?weight_decay:('d Nx.int32_t -> (float, 'c, 'd) Nx.t) ->
  ?decays:(Nx.Ptree.Path.t -> int array -> bool) ->
  ?stacks:(Nx.Ptree.Path.t -> int array -> int) ->
  ?nesterov:bool ->
  ('p, 'd) sgd_state ->
  params:'p ->
  grads:'p ->
  'p * ('p, 'd) sgd_state
(** [muon_step p ~lr st ~params ~grads] is [(params', st')] after one Muon
    step. Per matrix of [m] rows and [n] columns ({!section-muon}):

    {v
    v' = momentum * v + g
    d  = g + momentum * v'
    p' = p - lr * (0.2 * sqrt (max m n) * orth d + wd * p)
    v}

    Without [nesterov], [d = v']. [wd] is the weight decay at the counter
    ({!section-decay}), and a leaf that does not decay leaves [wd * p] out. A
    matrix whose [orth d] is zero steps by its decay alone. [momentum]
    defaults to [0.95] and [weight_decay] to [Vega.rate 0.01]. [nesterov]
    defaults to [true], where {!lars_step}'s defaults to [false].

    The elements of a step of full rank have a root mean square of about
    [0.2 * lr], whatever the matrix's shape (Liu et al., 2025). Jordan et
    al.'s implementation scales [orth d] by [sqrt (max 1 (o / i))] instead,
    for a layer of [o] outputs and [i] inputs. A recipe at one rate [r] and
    decay [w] under that scaling steps the leaves of [i] inputs here at the
    rate [r / (0.2 * sqrt i)] and the decay [0.2 * sqrt i * w], so it is one
    part for each count of inputs ({!section-parts}).

    Raises [Invalid_argument] if [momentum] is outside \[[0];[1]\); naming
    the leaf's path, on a float or complex leaf of fewer than two axes, on
    one of more than two axes without [stacks], if [stacks] gives a leaf of
    [r] axes a number outside \[[0];[r - 2]\], on a leaf cut across devices
    along both axes of its matrices, or on a complex leaf cut along either
    ({!section-muon}); as a reshape does ({!Nx.section-shapes}) on a leaf
    cut along an axis merged into its columns whose cut the reshape does not
    keep; or as {!section-structures} states if [grads] or [st.velocity]
    does not have [params]' skeleton. *)

(** {1:adam Adam and AdamW} *)

type ('p, 'd) adam_state = {
  mu : 'p;
      (** Exponential moving average of gradients (biased; the correction
          applies when computing the update), with the parameters' shape. *)
  nu : 'p;
      (** Exponential moving average of squared gradients, with the parameters'
          shape. *)
  step : 'd Nx.int32_t;
      (** Completed steps, a scalar tensor — not a host [int], which would be
          burned into a compiled trace as a constant and replayed stale. The
          steps derive their bias corrections from it, and it is the counter
          schedules take. *)
}

module Adam_state : Nx.Ptree.S with type ('p, 'd) t = ('p, 'd) adam_state
(** The structure of Adam states. Its [walk] visits [mu] then [nu] at those
    fields as positions of the parameter, then [step] at ["step"] as a fixed
    [int32] tensor. Transformations take {!adam_ptree}. *)

val adam_ptree : ('p, 'd) Nx.Ptree.t -> (('p, 'd) adam_state, 'd) Nx.Ptree.t
(** [adam_ptree p] is [Nx.Ptree.nest (module Adam_state) p], the structure of an
    Adam state over parameters of structure [p]. It visits [mu.]{e path} for
    each of [p]'s visits, in [p]'s order, then [nu.]{e path} likewise, then
    [step]. *)

val adam_init : ('p, 'd) Nx.Ptree.t -> 'p -> ('p, 'd) adam_state
(** [adam_init p params] is the initial state for optimizing [params]: all-zero
    moments and [step = 0]. *)

val adam_step :
  ('p, 'd) Nx.Ptree.t ->
  lr:('d Nx.int32_t -> (float, 'b, 'd) Nx.t) ->
  ?b1:float ->
  ?b2:float ->
  ?eps:float ->
  ('p, 'd) adam_state ->
  params:'p ->
  grads:'p ->
  'p * ('p, 'd) adam_state
(** [adam_step p ~lr st ~params ~grads] is [(params', st')] after one Adam step
    (Kingma and Ba, 2015). Per element, with [t = st.step + 1]:

    {v
    mu' = b1 * mu + (1 - b1) * g
    nu' = b2 * nu + (1 - b2) * g^2
    d   = (mu' / (1 - b1^t)) / (sqrt (nu' / (1 - b2^t)) + eps)
    p'  = p - lr * d
    v}

    [lr] gives the rate at the counter ({!section-rates}). [b1] defaults to
    [0.9], [b2] to [0.999], [eps] to [1e-8]; they are compile-time constants,
    safe captures under [Rune.jit]. The bias corrections are derived from the
    state's counter in tensor arithmetic (see {!section-structures} for their
    precision), so the whole step traces and the returned state feeds the next
    call.

    Raises [Invalid_argument] if [b1] or [b2] is outside \[[0];[1]\) or [eps] is
    not positive, on a float16 leaf ({!section-half}), or as
    {!section-structures} states if [grads], [st.mu] or [st.nu] does not have
    [params]' skeleton. *)

val adamw_init : ('p, 'd) Nx.Ptree.t -> 'p -> ('p, 'd) adam_state
(** [adamw_init] is {!adam_init}: AdamW shares Adam's state. *)

val adamw_step :
  ('p, 'd) Nx.Ptree.t ->
  lr:('d Nx.int32_t -> (float, 'b, 'd) Nx.t) ->
  ?b1:float ->
  ?b2:float ->
  ?eps:float ->
  ?weight_decay:('d Nx.int32_t -> (float, 'c, 'd) Nx.t) ->
  ?decays:(Nx.Ptree.Path.t -> int array -> bool) ->
  ('p, 'd) adam_state ->
  params:'p ->
  grads:'p ->
  'p * ('p, 'd) adam_state
(** [adamw_step p ~lr st ~params ~grads] is like {!adam_step} with decoupled
    weight decay ({!section-decay}): with [d] Adam's bias-corrected direction
    and [wd] the weight decay at the counter, the update of a leaf that
    decays becomes

    {v p' = p - lr * (d + wd * p) v}

    and a leaf that does not decay steps as {!adam_step} steps it.
    [weight_decay] defaults to [Vega.rate 0.01].

    Raises [Invalid_argument] as {!adam_step} does. *)

(** {1:radam RAdam} *)

val radam_init : ('p, 'd) Nx.Ptree.t -> 'p -> ('p, 'd) adam_state
(** [radam_init] is {!adam_init}: RAdam shares Adam's state. *)

val radam_step :
  ('p, 'd) Nx.Ptree.t ->
  lr:('d Nx.int32_t -> (float, 'b, 'd) Nx.t) ->
  ?b1:float ->
  ?b2:float ->
  ?eps:float ->
  ('p, 'd) adam_state ->
  params:'p ->
  grads:'p ->
  'p * ('p, 'd) adam_state
(** [radam_step p ~lr st ~params ~grads] is [(params', st')] after one rectified
    Adam step (Liu et al., 2020). Early on, too few squared gradients have been
    averaged for Adam's adaptive scaling to be reliable; RAdam takes plain
    momentum steps until the variance of that scaling is bounded, then Adam's
    steps scaled by a rectification factor that rises towards [1]. Per element,
    with [t = st.step + 1] and Adam's [mu'], [nu'] and bias-corrected [mu_hat],
    [nu_hat] ({!adam_step}):

    {v
    rho_inf = 2 / (1 - b2) - 1
    rho     = rho_inf - 2 t b2^t / (1 - b2^t)
    r       = sqrt ((rho - 4) (rho - 2) rho_inf
                    / ((rho_inf - 4) (rho_inf - 2) rho))
    d       = r * mu_hat / (sqrt nu_hat + eps)   if t >= t*
              mu_hat                             otherwise
    p'      = p - lr * d
    v}

    where [t*] is the first step at which [rho] reaches [5]. [t*] depends on
    [b2] alone: it is found on the host in float64 and compared with the integer
    counter, so the switch is exact at any leaf dtype, and the choice between
    the two forms is a tensor [where] that traces under [Rune.jit]. Defaults and
    the counter's role are {!adam_step}'s.

    Raises [Invalid_argument] as {!adam_step} does. *)

(** {1:lamb LAMB} *)

val lamb_init : ('p, 'd) Nx.Ptree.t -> 'p -> ('p, 'd) adam_state
(** [lamb_init] is {!adam_init}: LAMB shares Adam's state. *)

val lamb_step :
  ('p, 'd) Nx.Ptree.t ->
  lr:('d Nx.int32_t -> (float, 'b, 'd) Nx.t) ->
  ?b1:float ->
  ?b2:float ->
  ?eps:float ->
  ?weight_decay:('d Nx.int32_t -> (float, 'c, 'd) Nx.t) ->
  ?decays:(Nx.Ptree.Path.t -> int array -> bool) ->
  ?adapts:(Nx.Ptree.Path.t -> int array -> bool) ->
  ('p, 'd) adam_state ->
  params:'p ->
  grads:'p ->
  'p * ('p, 'd) adam_state
(** [lamb_step p ~lr st ~params ~grads] is [(params', st')] after one LAMB step
    (You et al., 2020), for large-batch training: {!adamw_step}'s update, scaled
    per leaf by the trust ratio ({!lars_step}). With [d] Adam's bias-corrected
    direction:

    {v
    u  = d + wd * p
    r  = |p| / |u|, or 1 if |p| = 0 or |u| = 0
    p' = p - lr * r * u
    v}

    [wd] is the weight decay at the counter ({!section-decay}); a leaf that
    does not decay takes [u = d], in the ratio as in the step. Defaults are
    {!adam_step}'s, and [weight_decay] defaults to [Vega.rate 0.01].

    [~adapts] says whether a leaf takes the trust ratio, as for {!lars_step}:
    by default every leaf does, as in optax's [lamb]. A leaf it rejects takes
    [r = 1] and steps as {!adamw_step} steps it, bit for bit. NVIDIA apex's
    [FusedLAMB] (unless [use_nvlamb]) and TensorFlow Addons' [LAMB] instead
    tie adaptation to decay by default: a leaf they do not decay is not
    adapted either. A port of a recipe written for them, such as BERT's,
    which decays neither biases nor normalisation parameters, passes its rule
    to both, [~decays ~adapts:decays]. apex ties adaptation to the decay's
    value, so a port whose decay is zero throughout adapts no leaf and
    passes [~adapts:(fun _ _ -> false)].

    Raises [Invalid_argument] as {!adam_step} does. *)

(** {1:rmsprop RMSprop} *)

type ('p, 'd) rmsprop_state = { nu : 'p; velocity : 'p; step : 'd Nx.int32_t }
(** The state for {!rmsprop_step}: the moving average of squared gradients and
    the momentum velocity, both with the shape of the parameters, and the number
    of completed steps as a scalar tensor. *)

module Rmsprop_state : Nx.Ptree.S with type ('p, 'd) t = ('p, 'd) rmsprop_state
(** The structure of RMSprop states. Its [walk] visits [nu] then [velocity] at
    those fields as positions of the parameter, then [step] at ["step"] as a
    fixed [int32] tensor. Transformations take {!rmsprop_ptree}. *)

val rmsprop_ptree :
  ('p, 'd) Nx.Ptree.t -> (('p, 'd) rmsprop_state, 'd) Nx.Ptree.t
(** [rmsprop_ptree p] is [Nx.Ptree.nest (module Rmsprop_state) p]. *)

val rmsprop_init : ('p, 'd) Nx.Ptree.t -> 'p -> ('p, 'd) rmsprop_state
(** [rmsprop_init p params] is the initial state for optimizing [params]:
    all-zero averages and velocity, and [step = 0]. *)

val rmsprop_step :
  ('p, 'd) Nx.Ptree.t ->
  lr:('d Nx.int32_t -> (float, 'b, 'd) Nx.t) ->
  ?decay:float ->
  ?eps:float ->
  ?momentum:float ->
  ('p, 'd) rmsprop_state ->
  params:'p ->
  grads:'p ->
  'p * ('p, 'd) rmsprop_state
(** [rmsprop_step p ~lr st ~params ~grads] is [(params', st')] after one RMSprop
    step (Tieleman and Hinton, 2012). Per element:

    {v
    nu' = decay * nu + (1 - decay) * g^2
    v'  = momentum * v + g / (sqrt nu' + eps)
    p'  = p - lr * v'
    v}

    [decay] defaults to [0.9], [eps] to [1e-8], [momentum] to [0.], where the
    velocity is the last scaled gradient.

    Raises [Invalid_argument] if [decay] or [momentum] is outside \[[0];[1]\) or
    [eps] is not positive, on a float16 leaf ({!section-half}), or as
    {!section-structures} states if [grads], [st.nu] or [st.velocity] does not
    have [params]' skeleton. *)

(** {1:adagrad Adagrad} *)

type ('p, 'd) adagrad_state = { sum_of_squares : 'p; step : 'd Nx.int32_t }
(** The state for {!adagrad_step}: the sum of all squared gradients so far, with
    the shape of the parameters, and the number of completed steps as a scalar
    tensor. *)

module Adagrad_state : Nx.Ptree.S with type ('p, 'd) t = ('p, 'd) adagrad_state
(** The structure of Adagrad states. Its [walk] visits [sum_of_squares] at that
    field as a position of the parameter, then [step] at ["step"] as a fixed
    [int32] tensor. Transformations take {!adagrad_ptree}. *)

val adagrad_ptree :
  ('p, 'd) Nx.Ptree.t -> (('p, 'd) adagrad_state, 'd) Nx.Ptree.t
(** [adagrad_ptree p] is [Nx.Ptree.nest (module Adagrad_state) p]. *)

val adagrad_init : ('p, 'd) Nx.Ptree.t -> 'p -> ('p, 'd) adagrad_state
(** [adagrad_init p params] is the initial state for optimizing [params]: an
    all-zero sum and [step = 0]. *)

val adagrad_step :
  ('p, 'd) Nx.Ptree.t ->
  lr:('d Nx.int32_t -> (float, 'b, 'd) Nx.t) ->
  ?eps:float ->
  ('p, 'd) adagrad_state ->
  params:'p ->
  grads:'p ->
  'p * ('p, 'd) adagrad_state
(** [adagrad_step p ~lr st ~params ~grads] is [(params', st')] after one Adagrad
    step (Duchi, Hazan and Singer, 2011). Per element:

    {v
    s' = s + g^2
    p' = p - lr * g / (sqrt s' + eps)
    v}

    [eps] defaults to [1e-8].

    Raises [Invalid_argument] if [eps] is not positive, on a float16 leaf
    ({!section-half}), or as {!section-structures} states if [grads] or
    [st.sum_of_squares] does not have [params]' skeleton. *)

(** {1:adan Adan} *)

type ('p, 'd) adan_state = {
  mu : 'p;  (** Moving average of the gradients. *)
  delta : 'p;  (** Moving average of the differences of successive gradients. *)
  nu : 'p;
      (** Moving average of the squared look-ahead gradients
          [g + b2 * (g - prev_grads)]. *)
  prev_grads : 'p;  (** The gradients of the last step, zero initially. *)
  step : 'd Nx.int32_t;  (** Completed steps, a scalar tensor. *)
}
(** The state for {!adan_step}. Every part but [step] has the shape of the
    parameters. *)

module Adan_state : Nx.Ptree.S with type ('p, 'd) t = ('p, 'd) adan_state
(** The structure of Adan states. Its [walk] visits [mu], [delta], [nu] then
    [prev_grads] at those fields as positions of the parameter, then [step] at
    ["step"] as a fixed [int32] tensor. Transformations take {!adan_ptree}. *)

val adan_ptree : ('p, 'd) Nx.Ptree.t -> (('p, 'd) adan_state, 'd) Nx.Ptree.t
(** [adan_ptree p] is [Nx.Ptree.nest (module Adan_state) p]. *)

val adan_init : ('p, 'd) Nx.Ptree.t -> 'p -> ('p, 'd) adan_state
(** [adan_init p params] is the initial state for optimizing [params]: every
    part zero and [step = 0]. *)

val adan_step :
  ('p, 'd) Nx.Ptree.t ->
  lr:('d Nx.int32_t -> (float, 'b, 'd) Nx.t) ->
  ?b1:float ->
  ?b2:float ->
  ?b3:float ->
  ?eps:float ->
  ?weight_decay:('d Nx.int32_t -> (float, 'c, 'd) Nx.t) ->
  ?decays:(Nx.Ptree.Path.t -> int array -> bool) ->
  ('p, 'd) adan_state ->
  params:'p ->
  grads:'p ->
  'p * ('p, 'd) adan_state
(** [adan_step p ~lr st ~params ~grads] is [(params', st')] after one Adan step
    (Xie et al., 2022), an adaptive Nesterov momentum. Per element, with
    [dg = g - prev_grads]:

    {v
    mu'    = b1 * mu + (1 - b1) * g
    delta' = b2 * delta + (1 - b2) * dg
    nu'    = b3 * nu + (1 - b3) * (g + b2 * dg)^2
    d      = (mu' + b2 * delta') / (sqrt nu' + eps) + wd * p
    p'     = p - lr * d
    v}

    and [prev_grads' = g], with [wd] the weight decay at the counter
    ({!section-decay}); a leaf that does not decay leaves [wd * p] out of
    [d]. There is no bias correction. [b1] defaults to [0.98],
    [b2] to [0.92], [b3] to [0.99], [eps] to [1e-8], [weight_decay] to
    [Vega.rate 0.02].

    Raises [Invalid_argument] if [b1], [b2] or [b3] is outside \[[0];[1]\),
    [eps] is not positive, on a float16 leaf
    ({!section-half}), or as {!section-structures} states if [grads] or a part
    of [st] other than [step] does not have [params]' skeleton. *)

(** {1:lion Lion} *)

type ('p, 'd) lion_state = { mu : 'p; step : 'd Nx.int32_t }
(** The state for {!lion_step}: the moving average of the gradients, with the
    shape of the parameters, and the number of completed steps as a scalar
    tensor. *)

module Lion_state : Nx.Ptree.S with type ('p, 'd) t = ('p, 'd) lion_state
(** The structure of Lion states. Its [walk] visits [mu] at that field as a
    position of the parameter, then [step] at ["step"] as a fixed [int32]
    tensor. Transformations take {!lion_ptree}. *)

val lion_ptree : ('p, 'd) Nx.Ptree.t -> (('p, 'd) lion_state, 'd) Nx.Ptree.t
(** [lion_ptree p] is [Nx.Ptree.nest (module Lion_state) p]. *)

val lion_init : ('p, 'd) Nx.Ptree.t -> 'p -> ('p, 'd) lion_state
(** [lion_init p params] is the initial state for optimizing [params]: an
    all-zero average and [step = 0]. *)

val lion_step :
  ('p, 'd) Nx.Ptree.t ->
  lr:('d Nx.int32_t -> (float, 'b, 'd) Nx.t) ->
  ?b1:float ->
  ?b2:float ->
  ('p, 'd) lion_state ->
  params:'p ->
  grads:'p ->
  'p * ('p, 'd) lion_state
(** [lion_step p ~lr st ~params ~grads] is [(params', st')] after one Lion step
    (Chen et al., 2023). Every element moves by exactly [lr], in the direction
    of the sign of an interpolation between the average and the gradient:

    {v
    p'  = p - lr * sign (b1 * mu + (1 - b1) * g)
    mu' = b2 * mu + (1 - b2) * g
    v}

    [b1] defaults to [0.9], [b2] to [0.99]. Since every step has the same size,
    Lion wants a smaller rate than Adam, typically 3 to 10 times.

    Raises [Invalid_argument] if [b1] or [b2] is outside \[[0];[1]\), or as
    {!section-structures} states if [grads] or [st.mu] does not have [params]'
    skeleton. *)

(** {1:adafactor Adafactor} *)

type ('p, 'd) adafactor_state = {
  nu_row : 'p;
      (** For a factored leaf of shape [[...; m; n]], the moving average of the
          squared gradients' means over the last axis, of shape [[...; m; 1]]. A
          scalar zero for other float or complex leaves. *)
  nu_col : 'p;
      (** For a factored leaf, the moving average of the squared gradients'
          means over the second-to-last axis, of shape [[...; 1; n]]. A scalar
          zero for other float or complex leaves. *)
  nu : 'p;
      (** For a leaf that is not factored, the moving average of the squared
          gradients, of the leaf's shape. A scalar zero for factored leaves. *)
  step : 'd Nx.int32_t;  (** Completed steps, a scalar tensor. *)
}
(** The state for {!adafactor_step}. A leaf of two or more axes is factored: its
    second moment is estimated from a row and a column statistic, in [m + n]
    numbers rather than [m * n]. {!adafactor_init} decides which leaves are
    factored, and the state records it. A leaf that is neither float nor complex
    holds zeros of its own shape in every part, as in every state. A leaf of no
    element starts from zero statistics, steps to itself and keeps its state,
    where a mean over an empty axis would be NaN. *)

module Adafactor_state :
  Nx.Ptree.S with type ('p, 'd) t = ('p, 'd) adafactor_state
(** The structure of Adafactor states. Its [walk] visits [nu_row], [nu_col] then
    [nu] at those fields as positions of the parameter, then [step] at ["step"]
    as a fixed [int32] tensor. Transformations take {!adafactor_ptree}. *)

val adafactor_ptree :
  ('p, 'd) Nx.Ptree.t -> (('p, 'd) adafactor_state, 'd) Nx.Ptree.t
(** [adafactor_ptree p] is [Nx.Ptree.nest (module Adafactor_state) p]. *)

val adafactor_init :
  ('p, 'd) Nx.Ptree.t -> ?factored:bool -> 'p -> ('p, 'd) adafactor_state
(** [adafactor_init p params] is the initial state for optimizing [params]: zero
    statistics and [step = 0]. With [factored] (the default, [true]), leaves of
    two or more axes are factored; without, no leaf is. *)

val adafactor_step :
  ('p, 'd) Nx.Ptree.t ->
  lr:('d Nx.int32_t -> (float, 'b, 'd) Nx.t) ->
  ?decay_rate:float ->
  ?eps:float ->
  ?clipping_threshold:float ->
  ('p, 'd) adafactor_state ->
  params:'p ->
  grads:'p ->
  'p * ('p, 'd) adafactor_state
(** [adafactor_step p ~lr st ~params ~grads] is [(params', st')] after one
    Adafactor step (Shazeer and Stern, 2018): an adaptive step that keeps no
    first moment and, for a factored leaf of [m] rows and [n] columns, estimates
    the second moment from [m + n] numbers rather than [m * n]. With
    [t = st.step + 1], the averages decay by [b = 1 - t^(-decay_rate)], which
    rises towards [1]. Per element of a leaf that is not factored:

    {v
    nu' = b * nu + (1 - b) * (g^2 + eps)
    u   = g / sqrt nu'
    v}

    and of a factored leaf, with [mean_r] and [mean_c] the means over the last
    and the second-to-last axis:

    {v
    nu_row' = b * nu_row + (1 - b) * mean_r (g^2 + eps)
    nu_col' = b * nu_col + (1 - b) * mean_c (g^2 + eps)
    u       = g / sqrt (nu_row' * nu_col' / mean_c nu_row')
    v}

    [eps] enters each square before the averages, as in the paper's Algorithms 4
    and 5, so a gradient far below [sqrt eps] steps by about [g / sqrt eps].
    Since the weights [b] and [1 - b] sum to [1], each average is computed as
    [eps + b * (s - eps) + (1 - b) * g^2] for its statistic [s] and its square
    or mean of squares [g^2]: every statistic a step returns is at least [eps],
    however many steps decay it and wherever a device rounds or flushes its
    products, for a state from {!adafactor_init} or one whose statistics are at
    least [eps]. A factored [u] is computed as
    [g / sqrt nu_row' * (sqrt (mean_c nu_row') / sqrt nu_col')], whose every
    factor lies in the compute dtype's range wherever that dtype holds the sums
    of [g^2] along each axis: at float32 the product [nu_row' * nu_col'], about
    [g^4], would leave the range below gradients of about [3e-10] and above
    [4e9].

    The update is then clipped so that its root mean square over the leaf is at
    most [clipping_threshold]:

    {v p' = p - lr * u * min (1, clipping_threshold / rms u) v}

    [decay_rate] defaults to [0.8], [eps] to [1e-30], [clipping_threshold] to
    [1.0]; [infinity] disables the clipping. Adafactor is usually run with a
    rate that decays with the counter, a schedule of tensor arithmetic, here
    [1e-3 / sqrt t]:

    {[
    let lr step =
      Nx.mul_s (Nx.rsqrt (Nx.cast Nx.float32 (Nx.add_s step 1l))) 1e-3

    let params', st' = Vega.adafactor_step p ~lr st ~params ~grads
    ]}

    Raises [Invalid_argument] if [decay_rate], [eps] or [clipping_threshold] is
    not positive, if [eps] is not a normal number of the dtype a leaf computes
    in (float32, or float64 for a float64 or complex128 leaf), on a float16 leaf
    ({!section-half}), or as {!section-structures} states if [grads] or a part
    of [st] other than [step] does not have [params]' skeleton. *)

(** {1:lbfgs L-BFGS}

    Limited-memory BFGS (Liu and Nocedal, 1989) at a fixed rate: the gradient
    preconditioned by the inverse Hessian that the last [history] pairs of
    parameter and gradient differences define. It is a training step: it takes
    the gradient at the state's parameters, as every step does, and moves by
    [lr] along the preconditioned direction. A deterministic problem, a minimum
    to a tolerance with its derivative, is [Jera.Minimize]'s, whose L-BFGS
    searches its step length.

    {[
    let st = Vega.lbfgs_init model params in
    let st =
      Vega.lbfgs_step model ~lr:(Vega.rate 0.1)
        (Rune.grad model loss st.params)
        st
    in
    st.params
    ]}

    The history is held at a fixed size, so the state is a parameter tree of
    static shape ({!lbfgs_ptree}) and the step traces under [Rune.jit]. Its
    vectors compute leaf by leaf as {!section-structures} states, a float16 or
    bfloat16 leaf at float32 and stored as {!section-half} states. The inner
    products of the two-loop recursion are at float64 when every float leaf is
    float64, and at float32 otherwise. *)

type ('p, 'd) lbfgs_state = {
  params : 'p;  (** The current point. *)
  grads : 'p;
      (** The gradient the last step received, at the point before [params];
          zeros before the first step. *)
  s : 'p;
      (** The last parameter differences, stacked along a new leading axis of
          length [history] on every leaf as a ring: the newest, the last step's,
          at slot [newest], and the [i]-th before it at slot
          [(newest - i) mod history]. A difference is between [params] as stored
          before and after a step, so it holds the rounding of both. *)
  y : 'p;
      (** The matching gradient differences, laid out like [s]. The newest is
          zeros until the next step completes it. A pair whose curvature [y . s]
          is not positive, an empty slot among them, enters no direction, and
          leaves no trace in it ({!lbfgs_step}). *)
  newest : 'd Nx.int64_t;
      (** The slot of [s] and [y] holding the newest pair, a scalar tensor in
          \[[0];[history]\). *)
  step : 'd Nx.int32_t;  (** Completed steps, a scalar tensor. *)
}

val lbfgs_ptree : ('p, 'd) Nx.Ptree.t -> (('p, 'd) lbfgs_state, 'd) Nx.Ptree.t
(** [lbfgs_ptree p] is the structure of an L-BFGS state over parameters of
    structure [p]. It visits [params.]{e path} for each of [p]'s visits, then
    [grads.]{e path}, [s.]{e path}, [y.]{e path}, [newest] and [step]. *)

val lbfgs_init :
  ('p, 'd) Nx.Ptree.t -> ?history:int -> 'p -> ('p, 'd) lbfgs_state
(** [lbfgs_init p params] is the initial state at [params], with an empty
    history of [history] pairs (default [10]) and [newest = 0].

    Raises [Invalid_argument] if [history < 1]. *)

val lbfgs_step :
  ('p, 'd) Nx.Ptree.t ->
  lr:('d Nx.int32_t -> (float, 'b, 'd) Nx.t) ->
  'p ->
  ('p, 'd) lbfgs_state ->
  ('p, 'd) lbfgs_state
(** [lbfgs_step p ~lr grads st] is the state after one step from [st.params],
    where the objective's gradient is [grads]. It completes the newest pair with
    [grads - st.grads], computes the direction [d] by the two-loop recursion of
    Nocedal (1980) applied to the negated gradient, with the initial inverse
    Hessian scaled by [(s . y) / (y . y)] of the newest pair that enters, and
    moves to [st.params + lr * d]. A pair enters where its curvature [y . s] is
    positive, and [1 / (y . s)] and [(s . y) / (y . y)] are finite and not zero.
    If the completed pair enters, the parameters' difference is the newest pair,
    at the next slot of the ring over the oldest, which is dropped; otherwise it
    replaces the completed pair at its slot and nothing is dropped, so a pair
    that fails the test never enters the memory. This is the skipped update,
    [H_{k+1} = H_k], that Nocedal and Wright describe
    ({e Numerical Optimization}, §6.1). The test is made on the pair as
    completed, at the inner products' dtype; a leaf narrower than float32 stores
    its [y] rounded, and a pair whose stored curvature then fails the test
    enters no direction though it keeps its slot. With no pair that enters, [d]
    is [-grads].

    Raises [Invalid_argument] as {!section-structures} states if [grads],
    [st.grads], [st.s] or [st.y] does not have [st.params]' skeleton. *)
