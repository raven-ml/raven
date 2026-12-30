(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Derivatives, maps, loops and compilation of functions over nx values.

    rune transforms OCaml functions whose arguments and results hold nx arrays.
    A {e structure} ({!Nx.Ptree.t}) enumerates the arrays of a value, so each
    transformation and construct takes one for each value whose arrays it reads,
    and a {e signature} ({!Nx.Ptree.fn}) is one structure per argument of a
    function and one for its result. A value a function uses without receiving
    it is {e captured}. An array is {e fresh} when it has memory of its own in C
    order, from the start of its buffer, and is no view of another.

    A {e transformation} ({!jvp}, {!grad}, {!vjp}, {!linearize}, {!vmap} and the
    functions built on them, {!check_grads} aside) runs its function once per
    call, over values that carry more than their elements. Under {!jvp} each
    value carries a tangent ({!section-tangents}), and under {!vmap} one row per
    lane of a map ({!section-maps}). Code is {e around} a call when the call
    runs inside it, as the function of a transformation runs inside the
    transformation. Transformations nest ({!section-derivatives}).

    A {e construct} ({!scan}, {!iterate}, {!switch}, {!root}, {!val-remat} and
    {!val-jit}) {e traces} its functions. Their OCaml code runs over {e stand-ins},
    values with a dtype, a shape and a placement but no elements. What they
    compute from them is recorded as a {e program}, which the construct then
    runs ({!section-tracing}). {!linear_transpose}, {!val-program} and {!eval_shape}
    trace their function too. A transformation of a loop, a {!switch}, a
    {!val-remat} or a {!val-jit} is that construct over the transformation of its
    program: the derivative of a {!scan} is a scan of its step's derivative. A
    custom rule and a {!root} have the derivatives their sections state. A
    {!callback}'s function is never traced. It runs on values, once each time
    its call executes ({!section-callbacks}).

    Two arrays agree {e bit for bit} when their elements have the same bits,
    except for what nx's NaN rule leaves unspecified
    ({!Nx.Dtype.section-stores}): a NaN's sign and payload, and whether a NaN
    made from a signalling NaN is signalling. Outside every transformation a
    construct other than {!val-jit} agrees bit for bit with its functions applied
    eagerly: a {!scan} is the fold of its step. A {!val-jit}
    computes to the accuracy {!section-numerics} states. A value rune makes
    lies where nx places it ({!Nx.section-routing}): a zero beside an array lies
    at that array's placement, an operation's result where nx routes it, and a
    tangent or cotangent at its array's placement ({!section-tangents}).

    The life cycle of a compiled function goes like this:
    + [let g = jit s f] makes a compiled function with no program. [g] must be
      bound once: [jit s f x] written at each call makes a new [g] and traces
      every call.
    + The first call of [g] with a new key ({!section-keys}), the dtypes, shapes
      and placements of its arguments among others, traces [f] into a program.
    + The first call that runs the program compiles it for the call's variant
      ({!section-compiled}), the layout of its arguments in memory among others.
    + Later calls with that key and variant run the compiled program.
    + A transformation around a call derives programs from its key's, once per
      derivation ({!section-derived}), and compiles them as it does the key's.

    Unless a function's doc says otherwise:
    - any domain may call it, concurrently with other domains;
    - misuse raises [Invalid_argument] with a message that starts with the entry
      point, at a moment {!section-errors} names;
    - an exception the function it transforms raises passes through it
      unchanged, with the backtrace of its raise;
    - a tangent, a gradient and a pullback's result are fresh, and under another
      transformation they are that transformation's values;
    - integer and boolean arrays have no derivative, so a derivative is zero
      there.

    Here [loss] is traced once for the key of [w], and {!grad'} derives and
    compiles its reverse programs from that trace:

    {[
    let loss = Rune.jit' (fun w -> Nx.sum Nx.Infix.(w * w))
    let g = Rune.grad' loss (Nx.create Nx.float64 [| 3 |] [| 1.; 2.; 3. |])
    ]} *)

(** {1:tracing Tracing}

    A construct other than {!val-jit} traces its functions each time it is called:
    at each call outside a {!val-jit}, and inside one at each trace of the {!val-jit}. A
    custom rule's functions run on values where {!section-custom} says so, and
    are traced elsewhere. A {!val-jit} itself traces once per key. A loop's step is
    traced once per trace of the loop, whatever its number of steps, so its code
    and its side effects run once per trace too. Inside a traced function
    {!Nx.item} of a stand-in, or of a value computed from one, raises, naming
    the construct, as [Nx.item: the value is traced by Rune.scan] in a {!scan}'s
    step, so a branch on a value is a {!switch}, {!Nx.where} or a nested
    {!iterate}. A draw without [~key] raises, naming the construct: a function
    traced once would take one key of a scope around it for every step and
    every call. It draws from a key it receives, captures or computes, with
    [~key] or inside a scope it opens at that key ({!Nx.Rng.with_key}).

    An operation that reads no stand-in computes once, at the call, except in
    {!switch}, {!val-remat}, a {!root}'s [solve] and {!val-jit}. These {e stage} every
    operation their functions apply: they record it in the program, operations
    on captured values included. A traced function reads what it captures when
    it is traced, so it sees a [ref]'s contents at the trace: under {!val-jit}, at
    the first call of each key. So does any state it reads other than its
    arguments and rune's own extents: a mutable value, a handler of the caller's
    own effect, domain-local state. Whether a map, a {!Total.collect} or a
    {!Probe.collect} is around is rune's, and a {!val-jit} keys its programs on what
    its trace asked of them; a function that must act otherwise inside a map
    asks {!lane_count}.

    The arrays a traced function captures are data of its program, not
    constants: the program keeps their dtype, shape, layout and placement,
    never their elements, so two traces that differ only in a capture's
    elements are one program. A capture on another device is copied where the
    program computes ({!section-compiled}). A value fixed for the life of a
    compiled function may be captured; one that changes from call to call is
    an argument.

    {b Extents.} A transformation, a {!Total.collect} or a {!Probe.collect} is
    around all code its function runs, on whichever domain that code resumes,
    including the fibers of a scheduler the function installs while they run on
    its domain. It is not around a systhread or a domain the function starts,
    nor around a fiber such a scheduler resumes on another domain: there
    {!lanes} and {!lane_index} raise, {!lane_count} is [None], an addition to a
    {{!section-totals}total} and an emission to a {{!section-probes}probe} are
    dropped, and a {!root} has no derivative: it is what its [solve] returns. *)

(** {1:errors Errors}

    Every message starts with the entry point the caller applied, under the
    module name [Rune], as ["Rune.scan"] for {!scan} and ["Rune.scan'"] for
    {!scan'}. Misuse of an entry point raises [Invalid_argument] at one of four
    moments:
    - when a signature is applied, as [jit s], [vmap s] or [remat s] with an [s]
      of no argument;
    - at the call, for arguments that do not fit the entry point;
    - at the trace, for a traced function's misuse, as a step's carry that
      changes shape ({!section-tracing} says when each construct traces);
    - when a function rune hands out is applied after its call, as {!vjp}'s
      pullback, {!linearize}'s tangent map or the [op] a {!root} passes to its
      [linear_solve].

    An entry point that takes a function raises [Invalid_argument] if every
    operation refuses an array among its arguments, or among its function's
    results in the structure its signature gives ({!Nx.Prim.refusal}), as an
    array that has ended ({!Nx.donate}) or a value of code that has returned or
    that only owns its values ({!Nx.Prim.inert}). It raises for an argument at
    the call, before the function runs, and for a result when the function
    returns it. {!jvp}'s tangents, {!switch}'s index and {!cond}'s predicate are
    arguments, and so is the argument of a function rune hands back, as {!vjp}'s
    pullback, when it is applied. The message is the operation's under the entry
    point's name, a construct's inside a {!val-jit} included, as
    ["Rune.grad: float32 [2] was donated"]. Two such arrays are taken. A traced
    value that the function donated and returns reads as it was traced
    ({!section-donation}). A variable of a trace that has returned, as each of
    {!eval_shape}'s stand-ins is, is an argument where an entry point reads
    forms alone, and a result of {!linear_transpose}'s function ({!eval_shape}).

    An array traced by code that has not returned is an argument as any other,
    so transformations nest. Where that code is not around the call, the
    function's first operation on the array raises under its own name, and an
    entry point that reads forms alone answers for its form.

    A failure that depends on the values, as an {!iterate} still running after
    [max] steps or a {!switch} index out of range, raises at the call, and under
    a {!val-jit} as the call's check does ({!section-checks}). A later operation on
    an argument whose memory a {!val-jit} took raises in nx, naming the entry
    point ({!section-donation}). A {!val-jit} whose trace raises keeps no
    program for the key.

    An operation, a construct, an addition, an emission or a callback that fails
    inside a function rune runs raises where the function calls it, as any OCaml
    code there would: the function's handlers run, and an exception that leaves
    the function leaves the entry point. Under a transformation ({!jvp},
    {!grad}, {!vmap}, {!val-jit}, those built on them, and a construct's trace)
    one run of the function stands for others, as every lane of a map or every
    later call of a compiled program. A failure that depends on the values it
    stands for, or that the transformation refuses, is raised at the
    transformation's call as the function returns, even where the function
    catches it. The additions and emissions the function makes after it catches
    such a failure still reach the collects around the transformation. A failure
    nx raises before an operation reaches the transformation, as a shape, dtype
    or axis it refuses or an array used after its entry point returned, and a
    failure of the function's own OCaml code are the same in every lane and run:
    the function may catch them as it would eagerly. *)

(** {1:derivatives Derivatives}

    A {e differentiation} ({!jvp}, {!grad}, {!vjp}, {!linearize} and the
    functions built on them) {e tracks} the values it passes to its function in
    place of the float and complex arrays of its arguments, and the values
    computed from them. An array the function captures is not tracked, even one
    its arguments hold. A tracked value's {e primal} is its array without the
    derivative it carries. Every operation nx computes has a derivative, except
    a block scale of {!Nx.contract} that depends on the parameters and the
    complete factors that {!section-kinks} names, whose tangents raise
    [Invalid_argument].

    {b Reads.} {!Nx.item} of a value a differentiation tracks reads its primal,
    so an OCaml [if] on it differentiates the path taken. A traced function that
    captures the value reads it so too, and takes that path wherever its program
    runs: a loop's step at every step. A custom rule may read so a value its
    differentiation tracks: a read is not one of the uses {!section-custom}
    refuses. A pullback that runs in the backward pass may not read such a value
    ({!section-custom}). Where a construct that stages ({!section-tracing}) lies
    between the read and the differentiation, it stages the read, which raises.

    {b Attention.} {!Nx.val-attention}'s derivative recomputes each pair's
    weight from [lse], [0] in the value products at a pair its [keep] drops.
    Given lengths no transformation traces, on one device, and outside every
    construct that stages, it reads them on the host, a wait on their set, and
    computes each lead index over its keys before its length rounded up to a
    power of two and to whole pages: a row of [n] keys over at most
    [max (2n) page] keys, in at most [⌈log₂ tk⌉ + 2] groups of lead indices.
    Otherwise it computes the whole pair loop, except in the compiled kernels
    {!section-numerics} names, which skip a tile past every row's length.

    {b Nesting.} Each differentiation tracks the values of its own function
    alone: in
    [jvp' (fun x -> Nx.mul x (snd (jvp' (fun y -> Nx.add x y) one one))) one
     one], the inner tangent is a constant to the outer differentiation, and the
    result's tangent is [1]. *)

(** {2:tangents Tangents and cotangents}

    {b Tangents.} A {e tangent} is a displacement: move the parameters by [h]
    times the tangent and the result moves by [h] times its tangent, to first
    order. A complex array is two real parts per element, and its tangent the
    displacement of both, packed as [dre + i dim]: the tangent of a
    complex-differentiable [f] is [f'(z) t], and that of any other is the
    derivative of the real function of the parts, so the tangent of
    [Nx.conjugate] is the conjugate of the tangent.

    {b Cotangents.} A {e cotangent} pairs with a tangent of its array by
    [<w, t> = Re Σ w t], element by element, unconjugated on complex arrays. A
    {e pullback} maps a cotangent [w] of the result to the cotangent [u] of the
    arguments such that [<u, t> = <w, dy>] for every tangent [t] of the
    arguments and its result's tangent [dy]: the transpose of the tangent map.
    So the pullback of a complex-differentiable [f] applies [f'(z)] to [w], and
    the gradient of a real [f] of [z = x + iy] is [∂f/∂x - i ∂f/∂y], against
    whose conjugate a step descends.

    {b Sums.} A cotangent is the sum of the contributions its array receives,
    element by element, each added to those before with no zero before the
    first. An element that receives one contribution through elementwise
    functions, reductions, scans, movements, pads and windows is that
    contribution, sign of zero included: [grad' (fun x -> Nx.sum (Nx.mul x x))]
    at [-0.] is [-0.]. The contributions through a gather, as [Nx.take]'s, and
    the copies of a broadcast are summed from [+0.], as [Nx.sum] sums. A gather
    at positions of several axes sums with those axes as one: outside a compiled
    program, positions or a cotangent that lie in memory as no single axis lays
    them, as under a transpose, are first copied on their device
    ({!Nx.Prim.Scatter}). A read of windows that share elements, as
    [Nx.sliding_window]'s whose step is below its window, contributes [+0.] to
    each element no window reads. A movement whose result is read in parts
    contributes [+0.] through each element of its result no part reads, to the
    element of its operand that element reads, where a part is not a region of
    the operand, or where two different parts share elements. A part is a region
    of the operand where it reads each element of one region once, in any order
    and direction along its axes. [Nx.get [0]] of a [[4; 6]] array reshaped
    [[2; 3; 4]] is one, the array's rows [0] and [1], and so are rows [1:3] of
    an [[8]] array reshaped [[4; 2]] and flipped along its rows, which read
    [4:6] then [2:4]. Elements [2:6] of a flattened [[4; 4]] array are not one,
    nor are windows that share elements. On an operand cut across devices it
    does so too where a part's region holds a cut axis in part, a broadcast
    repeats its elements, or the part's axes are not the region's in some order,
    two of them joined into one or one split over several. So do a loop, a
    {!switch} whose index is traced, a {!val-remat} and a compiled call, to each
    element their function does not read of an array it takes as a stand-in or
    stages as a capture ({!section-tracing}). A [-0.] that another read
    contributes to such an element sums to [+0.]. An element that receives none
    is [+0.]. Where data chooses the path, a derivative may also receive zeros
    the path written out does not give ({!section-joins}).

    {b Selections.} Under reverse mode the cotangent of the operand {!Nx.where}
    does not select is [+0.] there; where that operand's derivative is infinite
    or NaN, as {!Nx.log}'s at [0.], the gradient is NaN, [0 × ∞]. Compute such
    an operand on its domain, as [Nx.log (Nx.where c x one)], or as
    [Nx.where c x (detach x)] on its input, or branch with {!cond}, per element
    under {!val-vmap}.

    {b Casts.} The tangent of [Nx.cast dt x] from one float dtype to another is
    [x]'s tangent cast to [dt], and the contribution [x] receives is the
    result's cotangent cast to [x]'s dtype, each rounded as {!Nx.cast} rounds.
    Each contribution to a [float32] parameter cast to [bfloat16] is computed at
    [bfloat16], and its cast back is exact.

    {b Placement.} Every tangent and cotangent lies at its array's placement, so
    the transposed operations of a forward pass nx routes are routed too
    ({!Nx.section-routing}), and a gradient lies where its parameter does,
    but a sum's cotangent ({!Nx.Placement.partial}), which lies there no sum
    ({!Nx.Placement.closed}): each device's term reads it alike. A
    contribution an operation's transpose puts elsewhere is placed there: one
    cut where its array is whole is gathered, one whole where its array is
    cut is read by each device's window, and one that is a sum, as a
    product of a sum and a cotangent gives, closes where it lies. A
    broadcast's cotangent is first summed over the axes the broadcast
    repeats, by partials where they are cut, so the gradient of a bias added
    to a batch cut across devices moves no activation. So
    [grad' (fun x -> Nx.sum (Nx.mul x w)) x], where [x] is whole
    on each device of a set and [w] is cut along axis 0 across them, lies whole
    on each device, its products' windows gathered. A tangent given at
    another placement than its array's raises, and so does a cotangent
    given at another than its array's closed ({!Nx.Placement.closed}). *)

(** {2:joins Paths chosen by data}

    A {!switch} whose index is traced, a loop, whose step is one program for
    every step, and a map whose lanes take different branches or stop apart
    ({{!section-maps}held lanes}) each compute one derivative for paths that
    data tells apart at run time: branches, steps or lanes. An array that the
    path taken gives no derivative, where another path gives one, receives a
    zero in its place:
    - Under forward mode, a switch's result has the tangent [+0.] where the
      taken branch gives it none, and a loop's carry has the tangent [-0.] where
      the call or a step gives it none.
    - Under reverse mode, an array a switch's branches read receives [+0.] from
      a taken branch that gives it no cotangent. A loop's carry holds the
      cotangent [-0.] at a step that gives it none, and an array the step
      captures receives [-0.] from an {!iterate} that takes no step where it
      keeps room for [max] steps ({!section-loops}).
    - Around a map whose lanes part, a held lane computes with a zero
      derivative. Under reverse mode its row of an array of the map's lanes
      receives [+0.] from a branch it did not take and [-0.] from an iterate's
      step, and an array every lane shares receives the held lane's zero
      cotangent times its donor's partial derivative.

    Written out, the path gives such an array nothing, which reads [+0.] where a
    differentiation returns it ({!section-tangents}). The zero changes a
    derivative in two ways. A zero derivative may have either sign, since
    [-0. + +0.] is [+0.]. And where the zero meets an infinite partial
    derivative, as {!Nx.log}'s or {!Nx.sqrt}'s at [0.], the derivative is NaN,
    [0 × ∞], where the path written out gives a number.

    A {!switch} that no construct traces reads its index and, but for a map's
    held lanes, is differentiated as its taken branch written out. Under
    {!val-jit}, in a loop's step or a {!val-remat}, its index is traced, so
    [jit f] may differ from [f] at a switch in those two ways. With

    {[
    let f x =
      let u = Nx.sqrt x in
      Rune.cond' (Nx.less_s x 1.) (fun () -> Nx.ones_like u) (fun () -> u)
    ]}

    [Rune.grad' f] at [0.] is [+0.] and [Rune.jit' (Rune.grad' f)] is NaN, since
    [u] receives [+0.] from the first branch and {!Nx.sqrt}'s partial derivative
    at [0.] is [∞]. A loop traces its step eagerly too, so its zeros are the
    same eagerly and compiled, but for an iterate's captures, which receive
    theirs only where the iterate keeps room for [max] steps. *)

(** {2:kinks Kinks and factorisations}

    {b Kinks.} Where an operation has no derivative: [Nx.abs] passes the tangent
    at [0.] and [-0.]; where the operands of [Nx.maximum] or [Nx.minimum] tie,
    each takes half of each tangent, and where one is a NaN the tangent is zero;
    the tied elements along the axes of [Nx.max] and [Nx.min] share their
    tangents equally, as a target of [Nx.scatter ~combine:Max] or [Min] and the
    updates that tie with it do; a running extreme, as [Nx.cummax]'s, takes the
    tangent of the first element that reaches it; where a log-sum-exp, as
    [Nx.logsumexp]'s or [Nx.logcumsumexp]'s, is an infinity, the terms equal to
    it share its tangent equally; a real [Nx.sign], [Nx.floor], [Nx.ceil],
    [Nx.round] and [Nx.trunc] have a zero tangent, and [Nx.pow x y] has a zero
    tangent along [x] where [y] is zero and along [y] where [x] is zero. A
    function nx composes of others takes these rules at its parts' kinks.
    [Nx.softplus] is smooth, and its derivative is the logistic function,
    exactly [1/2] at [0.] and [-0.]. rune computes that derivative from the
    parts nx composes softplus of, so its last bits may differ from
    [Nx.sigmoid]'s. [Nx.softmax] and [Nx.log_softmax] shift each lane by its
    element of greatest [scale x], on which their values do not depend, and
    pass no tangent through it. [Nx.Rng.dirichlet]'s derivative in its
    concentrations is that of its gamma draws divided by their row's sum,
    so a row's tangents sum to zero.

    {b Factorisations.} The tangents of [Nx.cholesky], [Nx.lu], [Nx.qr],
    [Nx.svd], [Nx.eigh] and [Nx.eig] are the derivatives of the factors nx
    computes, where those are differentiable. [Nx.qr ~factors:Complete] of a
    tall matrix and [Nx.svd ~factors:Complete] of a non-square one have none:
    their tangents raise [Invalid_argument]. The tangents of singular vectors
    and eigenvectors are not finite where two singular values or eigenvalues are
    equal. A vector is defined up to its sign, or a complex one's phase, which
    nx leaves open and the tangent fixes: the tangent of each eigenvector of
    [Nx.eigh] and [Nx.eig] is orthogonal to it, so a vector of [Nx.eig] keeps
    its unit norm, and the tangent of each right singular vector of [Nx.svd] is
    orthogonal to it, the left one carrying the change of phase that keeps
    [a = u diag(s) vh]. A factorisation's values alone, as [Nx.svdvals]',
    take their tangents from the vectors the full routine computes. Where a
    differentiation tracks its operand, [Nx.eigvals] is [Nx.eig]'s values, in
    the order of the vectors their tangents come from, which may differ from
    its value outside one in order and in the last bits. *)

(** {2:forward Forward mode} *)

val jvp :
  ('p, 'd) Nx.Ptree.t ->
  ('q, 'd) Nx.Ptree.t ->
  ('p -> 'q) ->
  'p ->
  'p ->
  'q * 'q
(** [jvp p q f params tangents] is [(f params, dy)], [dy] the tangent of
    [f params] where [params] moves along [tangents]: the Jacobian-vector
    product of [f] at [params], computed in one forward pass. [tangents] has
    [params]' structure, dtypes and shapes; [dy] has the result's structure [q],
    one tangent per array, zeros of its dtype and shape for an integer or
    boolean array and for one not computed from [params]
    ({!section-derivatives}). The tangent of an integer or boolean parameter is
    ignored.

    Raises [Invalid_argument] if [params] holds no float or complex array
    (["Rune.jvp: the parameters hold no real or complex tensor"]), if [tangents]
    and [params] differ in their {!Nx.Ptree.val-visits}, naming the first path
    where they differ, or if a tangent differs from its parameter in dtype,
    shape or placement
    (["Rune.jvp: 1: shape [2] in the parameters, [3] in the tangents"]). *)

(** {1:special Derivatives of nx's special functions}

    rune differentiates {!Nx.erfinv}, {!Nx.erfc}, {!Nx.ndtr}, {!Nx.log_ndtr},
    {!Nx.ndtri}, {!Nx.lgamma}, {!Nx.digamma}, {!Nx.lbeta}, {!Nx.i0e}, {!Nx.i1e},
    the incomplete gamma family ({!Nx.gammainc}, {!Nx.gammaincc} and
    {!Nx.gammaincinv}), the incomplete beta family ({!Nx.betainc},
    {!Nx.betaincc} and {!Nx.betaincinv}) and the log odds {!Nx.logit_ndtr},
    {!Nx.logit_gammainc} and {!Nx.logit_betainc} with their inverses through the
    operations nx computes them with, in every argument and at every order, but
    the inverses' past the second (see below). Each derivative's error, measured
    from the exact derivative rounded to the dtype ({!section-numerics}), is
    within the budget below, at [float32] and [float64], eagerly and compiled,
    where the function and its derivative are finite, which leaves out such
    points as {!Nx.erfinv} at [±1] and {!Nx.ndtri} at [0] and [1]. At [±0],
    {!Nx.i0e}'s derivative is its right-hand one, [-1]; {!Nx.i1e}'s is [1/2]. An
    absolute budget bounds the magnitude of the difference from that rounded
    derivative, and a relative one that magnitude over the rounded derivative's.
    [ε] is the distance from 1 to the next float of the dtype. The budgets of
    the first derivatives are:

    - {!Nx.erfinv}: 64 ulps.
    - {!Nx.erfc}: 128 ulps.
    - {!Nx.ndtr}: 256 ulps.
    - {!Nx.log_ndtr}: 512 ulps.
    - {!Nx.ndtri}: 64 ulps.
    - {!Nx.logit_ndtr}, {!Nx.logit_ndtri}: 64 ulps.
    - {!Nx.lgamma}: for [x > 0], 256 ulps, or [256ε] absolutely where it
      rounds below 1 in magnitude; below 0, 256 ulps or
      [256ε (1 + |ψ(1 - x)| + |π cot (πx)|)] absolutely.
    - {!Nx.digamma}: for [x > 0], 256 ulps; below 0, 256 ulps or
      [256ε (1 + ψ'(1 - x) + π² / sin² (πx))] absolutely.
    - {!Nx.lbeta}, in either argument: 4096 ulps, or [8192ε] absolutely where
      it rounds below 1 in magnitude.
    - {!Nx.i0e}: 128 ulps.
    - {!Nx.i1e}: 128 ulps, or [128ε] absolutely for [1 ≤ |x| ≤ 2], about its
      zero at [±1.545].
    - {!Nx.gammainc}, {!Nx.gammaincc}, in [x]: [512 (1 + |log f|) + 64] ulps.
    - The two, in [a]: [2^-40 (1 + |log f|)] relative at [float64],
      [2^-16 (1 + |log f|)] at [float32].
    - {!Nx.gammaincinv}, in [p]: [64 + 16κ (32 (1 + |log m|) + 4)] ulps, [m] the
      smaller tail [min (p, 1 - p)]; in [a]: [2^-40] relative at [float64],
      [2^-16] at [float32].
    - {!Nx.betainc}, {!Nx.betaincc}, in [x]: [1024 (1 + |log f|) + 64] ulps.
    - The two, in [a] or [b]: [2^-40 (1 + |log f|)] relative at [float64],
      [2^-16 (1 + |log f|)] at [float32].
    - {!Nx.betaincinv}, in [p]:
      [64 (1 + |log (x ∂ₓI)|) + 16κ (64 (1 + |log m|) + 4)] ulps, [m] the
      smaller tail: the derivative is [1 / ∂ₓI], the exponential of a logarithm,
      and [x ∂ₓI = m / κ] at the quantile; in [a] or [b]: [2^-40 (1 + |log m|)]
      relative at [float64], [2^-16 (1 + |log m|)] at [float32].
    - {!Nx.logit_gammainc} in [x]: 64 ulps. {!Nx.logit_betainc} in [z]: 256
      ulps. Both in a shape: as {!Nx.gammainc} and {!Nx.betainc} in theirs.
    - {!Nx.logit_gammaincinv}, {!Nx.logit_betaincinv}, in [h]: [64 (1 + |h|)]
      ulps; in a shape: [2^-40 (1 + |h|)] relative at [float64],
      [2^-16 (1 + |h|)] at [float32].

    Where {!Nx.betaincinv}'s tail is flat between its two masses, at shapes far
    below 1, its result and so its derivatives may lie anywhere between them,
    and no budget holds there.

    The gamma's and the beta's inverses differentiate their last step alone, a
    step of fifth order from an iterate held constant, and those derivatives
    past the second are not the quantile's. Their second derivatives in [p] are
    within about [√ε] of their terms, [(|a - 1| / x + 1 + 1 / x) / f(x)^2] for
    the gamma's and
    [(|a - 1| / x + |b - 1| / (1 - x) + 1 / x + 1 / (1 - x)) / f(x)^2] for the
    beta's, [f] the density. [p] enters through the logarithm of the smaller
    tail [m], and the derivative through [log m] cancels terms of size [1 / x],
    or [1 / (1 - x)] where [m] is the upper tail: where [a] is near 1, or [b]
    for the upper tail, and [m] is small, the second derivative holds to that
    scale and is not relatively precise.

    [f] is the smaller of [P] and [Q], or of [I_x(a, b)] and its complement: a
    tail and its complement share one derivative up to sign, computed from the
    smaller tail. [κ] is the inverse's condition number. The incomplete gamma's
    budgets hold for [0 < a ≤ 2^20]: those of {!Nx.gammainc} and {!Nx.gammaincc}
    where [f] is a normal number, below which the derivative underflows, and an
    inverse's where its quantile is normal. The incomplete beta's hold for
    [0 < a, b ≤ 2^20] where the function is a normal number, and an inverse's
    where its quantile and one minus it are. At [x = 0], [∂P/∂a = 0] and [∂P/∂x]
    is its one-sided limit [x^{a-1} e^{-x} / Γ(a)]: [1] at [a = 1], [0] above
    and infinite below. At [a = 0], where [P = 1 - a E₁(x) + O(a²)] for [x > 0],
    [∂P/∂a] is its one-sided limit [-E₁(x)], [E₁(x) = ∫ₓ^∞ e^{-t}/t dt], and
    [∂P/∂x = 0]. At an end of [x] the incomplete beta's derivatives in [a] and
    [b] are [0], and in [x] its one-sided limit
    [x^{a-1} (1 - x)^{b-1} / B(a, b)]: [b] at [x = 0] for [a = 1], [0] above and
    infinite below; at [x = 1] likewise with [a] and [b] exchanged. At [a = 0]
    its upper tail vanishes as [a g], [g = ∫ₓ¹ (1 - t)^{b-1} / t dt], and at
    [b = 0] its lower tail as [b h], [h = ∫₀ˣ t^{a-1} / (1 - t) dt]: for [x]
    inside (0, 1) its derivatives there are those of these forms, within [2^-40]
    relative at [float64] and [2^-16] at [float32]. An inverse's derivative in
    [a] is the implicit one, [-(∂P/∂a) / (∂P/∂x)] at the quantile, as is a beta
    inverse's in [a] or [b]; at [a = 0], where the gamma's quantile is [0] away
    from its upper end, both its derivatives are [0].

    Second derivatives of {!Nx.lgamma} and {!Nx.lbeta} are within [2^-40]
    relative at [float64] and [2^-16] at [float32]. Those of {!Nx.lbeta} hold
    where both arguments are at least the cube root of the largest float's
    reciprocal ([1.4e-13] at [float32], [1.8e-103] at [float64]); below, the
    terms they subtract pass the largest float and the result may be NaN. *)

(** {1:reverse Reverse mode}

    Reverse mode runs the function once in forward mode, recording the
    operations on tangents, then transposes them from the result's cotangents
    back to the arguments'. The record keeps the values those operations read:
    of an elementwise function computed in one loop, its operands, from which
    the backward pass computes its intermediates again.

    A {!scan}'s or an {!iterate}'s step, a compiled call ({!val-jit}) and a
    {!switch} that a traced function records ({!section-tracing}) keep each such
    value once. A value that movements (a transpose, a reshape, a slice, a flip,
    a broadcast) or bitcasts make of another is read through them, and the
    backward pass makes it again. A read starts at the smallest value its
    movements pass through, the first of equals, or at an earlier value on its
    way that is another read's smallest. Where the values that the reads of one
    value start at take at least its bytes, those reads start at that value. A
    kept value smaller than the value its movements start from is stored afresh.
    So a step that reads [w] and its transpose keeps [w] once, one that reads a
    broadcast of a sum keeps the sum, one that reads a row of a value it
    computes and nothing else of it keeps the row, and one that reads two
    overlapping slices of a value keeps the value.

    A step, a call and a switch keep no constant they read. A read whose
    movements start from a row or a capture of the step, an argument of a call
    that consumes no donated argument ({!section-donation}), or a capture of the
    switch keeps nothing either. The scope around makes the value the read
    starts at, for rows the stack of them, and keeps it by the same rule. So a
    step whose switch reads a row of a value the step computes keeps the row.
    Elsewhere the record keeps a moved value as a view, and so the value it
    views.

    The backward pass computes no cotangent for an operand of an elementwise
    operation or of a contraction that the differentiation does not track
    ({!section-derivatives}), as a matrix the function captures, and allocates
    no array of its shape for one. So the transpose of a product of a tracked
    array and a captured matrix is one product, which gives the tracked operand
    its cotangent. A parameter that is not tracked, an integer or boolean array,
    has the zero gradient {!grad} states.

    Computed eagerly, some derivatives compute a cotangent for each of their
    operands, tracked or not: a {!custom_vjp}'s and a {!custom_transpose}'s, for
    their arguments ({!section-custom}); {!Nx.val-attention}'s, for its query,
    keys and values, each of which also has a zero tangent of its shape in the
    record where it is not tracked; and a {!root}'s, for each array of [b] in
    its linear solve and of the argument of [op] ({!section-roots}). *)

val grad : ('p, 'd) Nx.Ptree.t -> ('p -> ('v, 's, 'd) Nx.t) -> 'p -> 'p
(** [grad p f params] is the gradient of the real scalar [f params] at [params]:
    the pullback of [1], a value of [params]' structure, dtypes and shapes. Its
    pairing with a tangent of [params] is [f]'s derivative along that tangent,
    as {!jvp} computes it. The gradient of an integer or boolean array, and of
    an array [f params] is not computed from ({!section-derivatives}), is zero:
    [grad p (fun _ -> loss model) model] is zero, since the arrays of [model]
    that [f] captures are not tracked, though [params] holds them.

    Raises [Invalid_argument] as {!jvp} does for [params], and if [f params] is
    not one float element, of any shape, naming its dtype and shape
    (["Rune.grad: the objective must return a real scalar, got complex128 []"]);
    {!vjp} differentiates any other result. *)

val value_and_grad :
  ('p, 'd) Nx.Ptree.t ->
  ('p -> ('v, 's, 'd) Nx.t) ->
  'p ->
  ('v, 's, 'd) Nx.t * 'p
(** [value_and_grad p f params] is [(f params, grad p f params)], from one
    forward and one backward pass. It raises as {!grad} does. *)

val value_and_grad_aux :
  ('p, 'd) Nx.Ptree.t ->
  ('x, 'd) Nx.Ptree.t ->
  ('p -> ('v, 's, 'd) Nx.t * 'x) ->
  'p ->
  ('v, 's, 'd) Nx.t * 'p * 'x
(** [value_and_grad_aux p x f params] is [(y, g, aux)], where
    [(y, aux) = f params] and [g] is the gradient of [y] at [params]. [aux], of
    structure [x], is a value of [f] that contributes nothing to [g]. It raises
    as {!grad} does. *)

val vjp :
  ('p, 'd) Nx.Ptree.t ->
  ('q, 'd) Nx.Ptree.t ->
  ('p -> 'q) ->
  'p ->
  'q * ('q -> 'p)
(** [vjp p q f params] is [(f params, pullback)], [pullback] mapping the
    result's cotangents to [params]' ({!section-derivatives}). Its argument has
    the result's structure [q], one cotangent per array, of that array's dtype
    and shape, and the cotangent of an integer or boolean array is ignored.
    [pullback] runs no part of [f] again, except the pullbacks of the
    {!custom_vjp} rules [f] calls on values ({!section-custom}), each at every
    application, on the domain applying it. When [vjp] runs outside every
    transformation, [pullback] may be applied any number of times, from any
    domain.

    Raises [Invalid_argument] as {!jvp} does for [params]. [pullback] raises
    [Invalid_argument] if its argument and the result differ in their
    {!Nx.Ptree.val-visits}, dtypes, shapes or placements, naming the first path
    where they differ
    (["Rune.vjp: 0: shape [2] in the result, [3] in the cotangents"]). *)

val linearize :
  ('p, 'd) Nx.Ptree.t ->
  ('q, 'd) Nx.Ptree.t ->
  ('p -> 'q) ->
  'p ->
  'q * ('p -> 'q)
(** [linearize p q f params] is [(f params, jvp_at)], [jvp_at] mapping a tangent
    of [params] to the result's tangent, as {!jvp} computes it at [params]: [f]
    runs once, in forward mode, recording the operations on tangents, and
    [jvp_at] evaluates that record, as often as it is applied, without running
    [f] again. Its argument has [params]' structure, dtypes and shapes; the
    tangent of an integer or boolean parameter is ignored. When [linearize] runs
    outside every transformation, [jvp_at] may be applied any number of times,
    from any domain.

    Raises [Invalid_argument] as {!jvp} does for [params], and [jvp_at] as
    {!jvp} does for its tangents. *)

val linear_transpose :
  ('p, 'd) Nx.Ptree.t -> ('q, 'd) Nx.Ptree.t -> ('p -> 'q) -> 'p -> 'q -> 'p
(** [linear_transpose p q f params] is the transpose of [f], a function linear
    in its argument: the function that maps a cotangent [w] of the result to [u]
    such that [<u, v> = <w, f v>] for every [v] ({!section-derivatives}).
    [params] gives the argument's structure, dtypes, shapes and placements; no
    element of it is read. [f] runs once, at the call, over stand-ins of its
    arrays, so a value [f] uses as a constant is one it captures. A term [f]
    adds that does not depend on its argument, as an affine function has, is
    dropped. The cotangent of an integer or boolean array is zero.

    An {!iterate} over the argument is the steps it takes, transposed, where its
    stop reads no value computed from the argument, so that the number of steps
    does not depend on it.

    Raises [Invalid_argument] at the call for an {!iterate} whose stop reads a
    value computed from the argument
    (["Rune.linear_transpose: an iterate's stop reads the function's argument"]),
    and as {!iterate} raises at the call. When the transpose is applied, it
    raises as {!vjp}'s pullback does for its argument, and naming an operation
    of [f] that is not linear in its argument, as in
    ["Rune.linear_transpose: Sin is not linear in the function's argument"], and
    where [f] holds a {!root} that depends on its argument, which has no
    transpose yet (["Rune.linear_transpose: a loop has no transpose yet"]). *)

val check_grads :
  ?eps:float ->
  ?tol:float ->
  ('p, 'd) Nx.Ptree.t ->
  ('p -> ('v, 's, 'd) Nx.t) ->
  'p ->
  (unit, string) result
(** [check_grads p f params] compares the gradient [g] of the real scalar [f] at
    [params] with central differences of step [eps] (default [1e-4]) along two
    fixed directions [v], ones and [sin params + 1.1] on the float and complex
    arrays: it is [Ok ()] if [Re Σ g v], the derivative [g] predicts, is within
    [tol] (default [1e-2]) of each difference, relative to its magnitude where
    above [1], and [Error msg] naming the direction and both derivatives
    otherwise. It reads [f]'s result, so [f] must not be traced. float64
    parameters give reliable differences.

    Raises [Invalid_argument] as {!grad} does. *)

(** {1:control Controlling differentiation} *)

val detach : ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t
(** [detach x] is [x] with a zero derivative under every differentiation around
    the call: its tangent is zero. Outside every transformation it is [x]
    itself. *)

(** {1:custom Custom differentiation rules}

    A custom rule gives a function the derivative a differentiation uses for it,
    in the form of that differentiation's answer: a tangent map for forward
    mode, a pullback for reverse mode, or a linear function's transpose.

    A value {e belongs} to a differentiation that tracks it, to a map whose
    lanes it holds, and, as a stand-in or a value computed from one, to the
    function traced over it.

    {b Values.} A {!custom_jvp} or {!custom_vjp} runs its rule {e on values},
    its arguments' or their primals', in two cases, so the rule may read them
    with {!Nx.item}, as an iteration tests its tolerance. Where no argument
    belongs to any code and no construct stages the call ({!val-jit}, {!val-remat},
    {!switch}, a {!root}'s [solve]), the call is [fst (rule args)] and the
    derivative never runs. Under one differentiation that tracks an argument,
    where the arguments' primals belong to no other code and no transformation
    or traced function lies between the differentiation and the call, the rule
    runs on the primals and the derivative runs where the differentiation
    applies it. The rule's code runs once per call. Without a differentiation
    the derivative's closure never runs, so work only the derivative needs goes
    in it.

    {b Derivatives on values.} A tangent map runs at the call, once per
    differentiation that applies it, on the tangents: values under {!jvp}, so it
    may read them too. Under {!grad} reverse mode traces it to transpose it, so
    its tangents are stand-ins and a read of one raises. A pullback runs in each
    backward pass that applies it, on that pass's cotangents, so a {!vjp}
    pullback applied twice runs it twice. The cotangents are values where the
    backward pass runs outside every transformation, so the pullback may read
    them. Where a differentiation tracks them, as a {!grad} of a {!vjp}
    pullback, a read gives their primals. Where a construct stages the read, or
    the cotangents belong to a map or a traced function, as in {!jacrev'}'s map
    of the pullback, a read raises. The backward pass runs after the
    differentiation has returned, so such a pullback must neither use nor read a
    value that differentiation tracks. The rule may read such a value, and the
    pullback may use what it read.

    {b Traced rules.} Elsewhere the rule is traced at the call with its
    derivative. That is the case inside a construct that stages the call, and
    where an argument belongs to a map, a traced function or a second
    differentiation. It is the case too where a transformation or a traced
    function lies between the call and the differentiation that tracks an
    argument: an inner {!grad} over other values, or a map or a loop's step that
    captures the argument. There a read of an argument raises, naming the entry
    point, as [Nx.item: the value is traced by Rune.custom_jvp]. The
    derivative's code runs once per trace, whether a differentiation applies it
    or not, so a tangent map that calls {!lanes} of a map it does not run in
    raises at every trace: such a tangent map asks {!lane_count} first.

    {b Errors.} A draw without [~key] in the rule or its derivative raises
    wherever it runs. An error the derivative raises reaches the code that runs
    it: the call for a tangent map and a traced pullback, the backward pass for
    a pullback on values.

    {b Arguments.} A differentiation applies the rule where it tracks one of the
    rule's arguments. The rule receives them without their derivatives, and must
    not use another value that differentiation tracks: pass such a value as an
    argument. A read of one with {!Nx.item} is not a use: it reads the primal,
    as {!section-derivatives} states under Reads. A differentiation that tracks
    only values the rule captures differentiates the rule's code, as it does any
    other code.

    {b Orders.} A differentiation around another differentiates the derivative's
    code, with the arrays it reads, which the rule computes: the second
    derivative of a {!custom_jvp} is the derivative of its tangent map along the
    arguments, and that of a {!custom_vjp} the derivative of its rule and
    pullback. A {!custom_jvp} or {!custom_vjp} called in a tangent map on its
    tangents is, under reverse mode, its function: reverse mode records the
    function's operations, and a differentiation around reverse mode
    differentiates their code. Around forward mode, a differentiation applies
    that rule.

    {b Reverse mode} transposes a tangent map's operations on tangents, so a
    tangent map must be linear in its tangents: one applying [Nx.exp] to a
    tangent raises, naming the entry point, when the derivative is transposed
    (in {!grad}, or as a {!vjp} pullback is applied), as in
    ["Rune.grad: a custom_jvp tangent map applies Exp to a tangent; a tangent
     map must be linear in its tangents"]. An {!iterate} in a tangent map whose
    stop reads a tangent takes steps that depend on it, and raises at the call
    of {!grad}, {!vjp} or {!linearize} (in a {!root}'s [residual], as its
    section says), as in
    ["Rune.grad: a custom_jvp tangent map applies an iterate's stop to a
     tangent; a tangent map must be linear in its tangents"]. Reverse mode
    transposes the linear part: a value a tangent map adds to a tangent, or
    selects beside one with {!Nx.where}, counts as zero. A pullback or a
    transpose reads a result's cotangent at the result's set.

    {b Maps.} {!vmap} batches a rule over an argument that belongs to the map,
    and a traced rule whose code reads the map's {!lanes} or {!lane_index}: the
    rule and its derivative are traced and evaluated over the lanes, and a
    differentiation around the map applies the rule to every lane. A traced
    {!custom_jvp}'s result holds the lanes where the rule or its tangent map
    computes it from a value that belongs to the map or from {!lane_index}, and
    is otherwise one value every lane shares, on which a {!switch} takes one
    branch for all of them. A traced {!custom_vjp}'s or {!custom_transpose}'s
    results always hold the lanes, so that its pullback or transpose receives
    each lane's cotangent: a {!switch} on them is per lane, as {b Held lanes} in
    {!section-maps} says. A rule whose arguments belong to no code runs on them
    inside the map, which batches the operations it applies to the lanes it
    captures, and its results are values every lane shares. So a {!switch} on
    the result of a rule that reads the lanes may take one branch eagerly and
    run per lane under {!val-jit}, which traces the rule. One over an argument that
    a differentiation outside the map tracks is traced, as {b Traced rules}
    says.

    {b Totals.} The additions a rule makes reach the innermost open
    {!Total.collect} of their total around the call, once per call. A tangent
    map's are made once per differentiation that applies it, none without one,
    summed from a negative zero and that sum added as one addition, each lane's
    in turn under a map; a pullback's once per backward pass that applies it, to
    the {!Total.collect} around that pass. Under reverse mode a tangent map that
    adds a tangent to a total raises at the call. *)

val custom_jvp :
  ('p, 'd) Nx.Ptree.t ->
  ('q, 'd) Nx.Ptree.t ->
  ('p -> 'q * ('p -> 'q)) ->
  'p ->
  'q
(** [custom_jvp p q rule args] is [fst (rule args)], a value of structure [q],
    whose derivative is the tangent map [map = snd (rule args)]: [map dargs] is
    the result's tangent for the arguments' tangents [dargs], of structure [p],
    zeros for an array the differentiation does not track. Forward mode applies
    [map] and reverse mode transposes it, at every order: the first derivative
    of [softplus] below is [Nx.sigmoid x] whatever [stable] computes.

    {[
    let stable x = Nx.Infix.(Nx.maximum_s x 0. + Nx.log1p (Nx.exp (-Nx.abs x)))

    let softplus =
      Rune.custom_jvp Nx.Ptree.tensor Nx.Ptree.tensor (fun x ->
          (stable x, fun dx -> Nx.Infix.(Nx.sigmoid x * dx)))
    ]}

    Where the result has no float or complex array, reverse mode does not apply
    [map], so such a rule observes the tangents under forward mode alone.

    Raises [Invalid_argument] at the call where [map] runs or is traced
    ({!section-custom}) if its result differs from the result in its
    {!Nx.Ptree.val-visits}, dtypes, shapes or placements, naming the first
    path where they differ, as in
    ["Rune.custom_jvp: the root: shape [] in the tangent map's result, [3] in
     the result"], and if [rule] uses a value that a differentiation applying it
    tracks
    (["Rune.custom_jvp: the rule uses a value its own differentiation tracks;
      pass it as an argument"]). *)

val custom_vjp :
  ('p, 'd) Nx.Ptree.t ->
  ('q, 'd) Nx.Ptree.t ->
  ('p -> 'q * ('q -> 'p)) ->
  'p ->
  'q
(** [custom_vjp p q rule args] is [fst (rule args)], a value of structure [q],
    whose reverse-mode derivative is the pullback [pb = snd (rule args)]:
    [pb cts] is the arguments' cotangents, of structure [p], for the result's
    cotangents [cts], as {!vjp}'s pullback computes them
    ({!section-derivatives}). [cts] holds zeros for an array of the result that
    nothing the differentiation tracks depends on.

    {[
    let clip_grad c =
      Rune.custom_vjp Nx.Ptree.tensor Nx.Ptree.tensor (fun x ->
          (x, fun g -> Nx.clamp ~min:(-.c) ~max:c g))
    ]}

    Every reverse mode tracking one of [args] applies [pb]. Forward mode has no
    rule for the result: around a reverse mode that applies [pb], as in a
    Hessian-vector product, it differentiates the code of [rule] and [pb].

    Raises [Invalid_argument] at the call where [pb] is traced
    ({!section-custom}) if its result differs from [args] in its
    {!Nx.Ptree.val-visits}, dtypes, shapes or placements, naming the first
    path where they differ; if [rule] uses a value that a differentiation
    applying it tracks, as {!custom_jvp} does; and under forward mode around no
    such reverse mode, if the result has a float or complex array
    (["Rune.jvp: a custom_vjp rule has no forward derivative; give the function
      a custom_jvp rule"]). Where [pb] runs on values, the check of its result
    raises in the backward pass, as does a [pb] that uses or reads a value its
    differentiation tracks
    (["Nx.mul: a value of Rune.grad', used after Rune.grad' returned"]). *)

val custom_transpose :
  ('p, 'd) Nx.Ptree.t ->
  ('q, 'd) Nx.Ptree.t ->
  ('p -> 'q) ->
  transpose:('q -> 'p) ->
  'p ->
  'q
(** [custom_transpose p q f ~transpose args] is [f args], for an [f] linear in
    [args] whose transpose is [transpose]: [<w, f v> = <transpose w, v>] for
    every [v] and [w] ({!section-derivatives}). Both may read other values, the
    {e residuals}, in which they need not be linear. That they are linear and
    transposes is the caller's promise, which {!check_transpose} tests. It gives
    a tangent map whose transpose has a better form than its operations'
    transposes:

    {[
    let solve =
      Rune.custom_jvp
        Nx.Ptree.(pair tensor tensor)
        Nx.Ptree.tensor
        (fun (a, b) ->
          let x = Nx.solve a b in
          let along v =
            Rune.custom_transpose Nx.Ptree.tensor Nx.Ptree.tensor
              (fun v -> Nx.solve a v)
              ~transpose:(fun w -> Nx.solve (Nx.matrix_transpose a) w)
              v
          in
          (x, fun (da, db) -> along Nx.Infix.(db - Nx.matmul da x)))
    ]}

    Where no argument belongs to any code ({!section-custom}) and no construct
    stages the call, [f] runs on the arguments' values, so it may read them with
    {!Nx.item}, and [transpose] never runs. That is the case eagerly, and in a
    {!custom_jvp} tangent map that {!jvp} runs on its tangents. Elsewhere, as in
    a tangent map that {!grad} runs on its stand-ins, [f] and [transpose] are
    traced at the call, apart, and a read of an argument raises. A
    differentiation applies [f] to the tangents, and differentiates [f]'s code
    along the values [f] captures. Reverse mode transposes the application to
    the tangents by applying [transpose], never by transposing [f]'s operations,
    and a transpose of [transpose] applies [f]. A draw without [~key] in either
    raises.

    Raises [Invalid_argument] where [transpose] is traced, if its result differs
    from [args] in its {!Nx.Ptree.val-visits}, dtypes, shapes or placements,
    naming the first path where they differ, as in
    ["Rune.custom_transpose: the root: shape [2] in the transpose's result, [3]
     in the arguments"]. Raises it too if [f] or [transpose] adds to a total, at
    the addition where [f] runs on values and at the call where they are traced:
    each also runs as the other's transpose, away from the call, so its
    additions would have no single place. *)

val check_transpose :
  ?tol:float ->
  ('p, 'd) Nx.Ptree.t ->
  ('q, 'd) Nx.Ptree.t ->
  ('p -> 'q) ->
  transpose:('q -> 'p) ->
  'p ->
  (unit, string) result
(** [check_transpose p q f ~transpose args] tests that [transpose] is [f]'s
    transpose on three pairs of standard normal [v], of [args]' structure,
    dtypes, shapes and placements, and [w], of [f v]'s, drawn from fixed keys
    (both parts of a complex array, zeros in an integer or boolean one): it is
    [Ok ()] if [<w, f v> = Re Σ w (f v)] is within [tol] (default [1e-5]) of
    [<transpose w, v>], relative to the larger sum of the products' magnitudes
    where it is above [1], and [Error msg] naming the pair and both pairings
    otherwise. It reads the results, so [f] and [transpose] must not be traced.

    Raises [Invalid_argument] if [f v] and [w], or [transpose w] and [args],
    differ in their {!Nx.Ptree.val-visits}, dtypes or shapes. *)

(** {1:maps Maps}

    A {e map} applies a function once per {e lane}. Its arguments' arrays share
    a leading length [n], and lane [k] receives row [k] of each. The function
    runs once, over values that stand for all [n] lanes, and the lanes' results
    are stacked along a new axis 0. A value it captures is the same in every
    lane, and so is a draw without [~key]. Lanes draw apart from a key that
    differs per lane: a row of [Nx.Rng.split_batch], or
    [Nx.Rng.fold_in_tensor k (Nx.cast Nx.int64 (lane_index a x))]. A lane's
    values have no elements to read: {!Nx.item} of one raises
    ([Nx.item: the value is traced by Rune.vmap]), so an OCaml [if] cannot take
    one branch per lane: {!switch} does, and {!Nx.where} selects per lane.

    {b Failures.} A check that fails in a lane, as {!Nx.check}'s, raises its
    [Invalid_argument] with [", in lane k"] for each map around it, outermost
    first ({!Nx.Prim.failure}): [x = 14 at 2, in lane 1, in lane 0].

    {b Held lanes.} Where an {!iterate}'s lanes stop apart, or a {!switch}'s
    lanes take different branches, a lane may be {e held}: it computes at its
    {e donor}, the first lane that runs, on the donor's values detached, its own
    discarded, so that no code runs at a point no lane reached. A held lane's
    {!Nx.check}s pass, its {!lane_index} is its donor's, its additions to a
    {!Total} are dropped, and {!lanes} of the map raises. Under a
    differentiation its derivatives are the zeros {!section-joins} states.

    A map's lanes are named by an axis, so that code inside nested maps reads
    the lanes of the map it names: {!lanes} gathers every lane's value and
    {!lane_index} gives the calling lane's position. {!lane_count} says whether
    a map of the name is around, and of how many lanes. An inner map of the same
    name hides an outer one. A map applied without [~axis] has a fresh name, so
    no code reads its lanes. *)

type axis
(** The type for names of maps. *)

val axis : unit -> axis
(** [axis ()] is a fresh name, distinct from every other. *)

val vmap : ?axis:axis -> ('a -> 'b, 'd) Nx.Ptree.fn -> ('a -> 'b) -> 'a -> 'b
(** [vmap ?axis s f] is [f] mapped over axis 0 of its arguments' arrays, [s]
    being its signature, one structure per argument and one for the result. Each
    array of the result is the lanes' arrays at its path stacked along a new
    axis 0, as {!Nx.stack} stacks [f] applied to each lane's rows; one that
    depends on no lane is broadcast along that axis. [axis] names the map. A
    gather of a value that depends on no lane, as {!Nx.take}'s at a lane's
    positions, reads the value as it is, with no copy per lane: its gradient
    through the map has the value's size.

    Each lane computes what [f] computes on its rows, the elements of its arrays
    bit for bit, but for the order in which a float reduction or contraction
    associates its terms, which nx lets depend on the shape of the arrays it
    reads. A lane lies where its rows lie: an argument cut along axis 0 across
    devices computes each lane on the devices that hold its row, and [Nx.place]
    of a lane at its own placement moves nothing. The lanes of an {!iterate}
    stop apart where its [until] depends on them.

    Raises [Invalid_argument] when applied to [s] if [s] has no argument, and at
    a call if the arguments hold no array
    (["Rune.vmap: the arguments hold no array"]), a 0-d one, or arrays of
    different leading lengths, naming their paths
    (["Rune.vmap: 1: 3 rows along axis 0, 0: 2"]). *)

val lanes : axis -> ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t
(** [lanes a x], inside the map named [a] of [n] lanes, is every lane's [x]
    stacked on a new leading axis of length [n].

    [lanes a] is linear. The tangent of [lanes a x] is [lanes a] of [x]'s
    tangent, and under reverse mode the cotangent of [x] is the calling lane's
    row of the sum over the lanes of their cotangents of [lanes a x], so a
    lane's gradient collects every lane's use of its [x].

    Raises [Invalid_argument] with no map named [a] around the call
    (["Rune.lanes: no map named by the axis is around the call"]). *)

val lane_index : axis -> ('v, 's, 'd) Nx.t -> 'd Nx.int32_t
(** [lane_index a x], inside the map named [a], is the calling lane's index in
    it, a 0-d [int32] from [0] to the map's number of lanes minus one, whole on
    each of [x]'s devices. Where [x] is a lane of the map, the lanes' indices,
    stacked, are cut as [x]'s rows are along axis 0, so that each lane's index
    lies where its row does. Where [x] is a value that a function traced by a
    construct other than {!val-jit} computes, such as a loop's carry inside its
    step, or a tangent under reverse mode, they are whole on each device.

    Raises [Invalid_argument] with no map named [a] around the call. *)

val lane_count : axis -> int option
(** [lane_count a] is [Some n] inside the map named [a] of [n] lanes, and [None]
    with no map named [a] around the call, as where {!lanes} raises. It reads no
    value, so it is the same in every lane, a held one's included, and a traced
    function reads it as it is traced: a {!val-jit} keys its programs on it
    ({!section-keys}). A custom rule's tangent map that gathers a map's lanes
    asks first, since it is traced wherever the rule is ({!section-custom}).
    [mark y] below adds every lane's tangent of [y] to the total [t] inside the
    map named [a], and nothing elsewhere:

    {[
    let mark =
      Rune.custom_jvp Nx.Ptree.tensor Nx.Ptree.unit (fun _ ->
          ( (),
            fun dy ->
              if Option.is_some (Rune.lane_count a) then
                Rune.Total.add t (Nx.sum (Rune.lanes a dy)) ))
    ]} *)

(** {1:totals Totals}

    A {e total} is a write-only sum, which code anywhere inside a function adds
    to and the caller reads when the function returns:
    {!Total.collect}[ t ~init f] is [f ()] with [init] plus the additions to [t]
    that reach it. Nothing reads a total before its [collect] returns, so an
    addition never changes a value the function computes, and with no [collect]
    of [t] open it does nothing.

    An addition reaches the innermost open [collect] of its total around the
    call, once per execution of the code that makes it. A [collect]'s
    {e running value} is its [init] plus the additions that have reached it so
    far. The additions a traced function makes reach it when the construct that
    traced the function returns, so a construct that raises adds none: a {!val-jit}
    adds its function's additions once per call, as the call returns. An
    addition of another shape than its [collect]'s [init], or on another device
    set, raises where it is made, inside a traced function as the function is
    traced. A step of {!scan} or {!iterate}, and an [until] once per test, makes
    its additions once per step. A construct adds its additions to the running
    value in the order they are made, at any depth: a loop inside another loop's
    step, a {!val-remat} or a custom rule in a step, and a {!val-jit}, which computes
    the sums in its program. So the total equals the sum of the same additions
    made one after another, under every differentiation too, but for a
    {!custom_jvp} tangent map's, which that function states. Under a
    differentiation an addition adds its value's primal. A construct that makes
    no addition leaves a running value as it is. Over several devices each
    addition is the operation it is eagerly, so an addition that folds over a
    cut axis, as {!Nx.sum} there, has eager's bits at its placement, which may
    differ from one device's within {!Nx.sum}'s bound.

    Inside a {!vmap}, each lane makes the additions of the code it runs. A
    [collect] inside the map receives its lane's. One outside it receives the
    additions one after another, in the order the map makes them, and each
    addition's lanes in turn, in C order of their indices, an outer map's
    varying slowest. A loop, a {!val-jit}, a {!val-remat} or a custom rule's function
    inside the map adds each of its additions to the running value around the
    map as it is made. Where an {!iterate}'s lanes stop apart, each step adds
    the lanes still running; where a {!switch}'s lanes take different branches,
    the branches add one after another, the lowest index first. So with one lane
    the total equals the one the code makes without the map, and a map of no
    lane adds nothing.

    A [collect] inside the map holds its running value once per lane only where
    its [init] or an addition depends on the lane, a {!callback}'s result
    included, or where the lanes may run apart: in an {!iterate} whose stop
    depends on the lane, a {!switch} whose index depends on the lane, and the
    constructs inside them. Otherwise a loop, a {!val-jit}, a {!val-remat}, a
    {!switch} or a custom rule inside the map holds it once, as a loop's carry
    that no lane changes ({!section-loops}): a sum of blocks every lane gathers
    with {!lanes} costs one block, whatever the number of lanes. *)

(** Write-only sums. *)
module Total : sig
  type ('v, 's, +'d) t
  (** The type for totals of [('v, 's, 'd) Nx.t] values. ['d] is covariant, so a
      total made at a library's top level serves every device set:
      [let t : (float, Nx.float64_elt, 'd) Rune.Total.t = Rune.Total.make ()].
      A collect's [init] fixes the set of the additions it receives. *)

  val make : unit -> ('v, 's, 'd) t
  (** [make ()] is a fresh total, distinct from every other. *)

  val add : ('v, 's, 'd) t -> ('v, 's, 'd) Nx.t -> unit
  (** [add t v] adds [v] to the innermost open {!collect} of [t], and does
      nothing if none is open.

      Raises [Invalid_argument] naming both sets if [v] lies on another set than
      the [init] of the [collect] it reaches, or naming both shapes if [v]'s
      shape is not [init]'s. *)

  val collect :
    ('v, 's, 'd) t ->
    init:('v, 's, 'd) Nx.t ->
    (unit -> 'r) ->
    'r * ('v, 's, 'd) Nx.t
  (** [collect t ~init f] is [(f (), total)], [total] being [init] plus each
      addition to [t] that reaches it, in the order they reach it, and [init]
      itself if none does. If [f] raises, [collect] raises the same exception,
      with the backtrace of its raise. *)
end

(** {1:probes Probes} *)

(** Values observed inside functions.

    A probe receives values that code anywhere inside a function emits, and the
    caller reads them when the function returns or raises:
    {!Probe.collect}[ p f] is [f ()]'s outcome beside the {e offers} that
    reached it. Nothing reads an offer before [collect] returns, so an emission
    never changes a value the function computes.

    {b Sites and offers.} An emission's {e site} is an [emit] call. Outside
    every traced function each call is a site run once, its offer the value with
    each array given a leading axis of one row. Inside a traced function each
    [emit] made as the function is traced is a site, and each call of the
    outermost construct or map inside the [collect] offers once per site that
    ran, one row per execution along a new axis 0. Enclosing rows, steps and
    lanes merge into that axis, the outer one major: a {!scan} of [n] rows whose
    step emits a [[3]] value offers [[n; 3]]; a {!vmap} of [4] lanes around it
    offers [[4n; 3]], lane [0]'s rows first. A step or branch not taken and a
    held lane ({{!section-maps}held lanes}) offer no row, and a site with no row
    no offer.

    {b Differentiation.} Emissions offer primals, once per execution: under
    reverse mode those of the forward pass. A backward pass, a transpose, a
    {!val-remat}'s computing again, a {!root}'s derivative, and a custom rule's
    function derived again or applied to tangents offer nothing. A {!custom_jvp}
    tangent map's emissions are offered under forward mode. *)
module Probe : sig
  type 'a t
  (** The type for probes of ['a] values. *)

  val make : ('a, 'd) Nx.Ptree.t -> 'a t
  (** [make s] is a fresh probe of values of [s]'s structure, distinct from
      every other. *)

  val emit : 'a t -> 'a -> unit
  (** [emit p v] offers [v] to the innermost open {!collect} of [p]. With none
      open it does nothing, at the cost of one effect, walking nothing; one that
      reaches a [collect] reshapes [v]'s arrays.

      Raises [Invalid_argument] while a [collect] of [p] is open: naming
      [Rune.Probe.emit] for a tangent under reverse mode, and naming the entry
      point in an {!iterate}'s [until], whose tests transformations make apart.
  *)

  val collect :
    'a t -> (unit -> 'r) -> ('r, exn * Printexc.raw_backtrace) result * 'a list
  (** [collect p f] is [f ()]'s result, or the exception it raised with its
      backtrace, and the offers to [p] that reached it. Outside every
      transformation they reach it in the order their emits and constructs
      return, a construct's in the order its sites were made; a transformation
      around a map may deliver a site's offer before another's. When [f] raises,
      the offers are those of the emits that ran before the raise: an
      {!Nx.check} failing in row [k] of a scan's step offers the rows up to [k],
      row [k]'s emits before the check included.

      Offers are arrays left unread on the sets their values lie on, except
      where lanes were held: [collect] then reads on the host which rows ran,
      once per offer, and gathers them.

      [Out_of_memory], [Stack_overflow] and [Sys.Break] from [f] are raised
      again, with their backtrace, and the offers dropped.

      Raises [Invalid_argument] inside a traced function, a map or a
      differentiation, where a construct could be answered outside it. *)
end

(** {1:loops Loops}

    A loop applies a {e step} [f] to a {e carry}, a value of structure [c], from
    [init]. A {!scan} passes each step a row of its [xs] as well and stacks the
    outputs the steps return, and an {!iterate} runs until a test holds. The
    step is traced once, at the call, over stand-ins of [init]'s arrays and of a
    row's ({!section-tracing}). The carry the step returns must have the
    received carry's {!Nx.Ptree.val-visits}, dtypes and shapes, and lies where
    the step returns it.

    A transformation of a loop is a loop of its step's transformation, whose
    carry gains a tangent, under {!jvp}, or lanes, under {!vmap}, only for the
    carry arrays that have one at the call or that a step gives one. Reverse
    mode runs the loop once forward, keeping of each step the values its
    tangent's operations read (of an elementwise function computed in one loop,
    its operands), then runs the step's transpose in reverse. The transpose
    reads a row or a capture where it lies, and a value read through movements
    from the fewest bytes they pass through ({!section-reverse}). A captured
    array's cotangent is the sum over the steps of each step's, added in reverse
    order of the steps.

    {b Draws.} A key the step captures is the same at every step, and so are
    its draws. Fresh draws come from a key that differs per step: a row of
    [Nx.Rng.split_batch ~n k] among the rows, or [Nx.Rng.fold_in_tensor k i]
    for an [int64] step index [i], a row of [Nx.arange] in a {!scan} and a
    count in an {!iterate}'s carry. A key kept with its row goes with it, so
    a scan of rows in reverse draws each row's values in reverse. Code that
    draws without [~key] runs in a scope the step opens:

    {[
    let walk k x0 n =
      Rune.scan Nx.Ptree.tensor Nx.Ptree.tensor Nx.Ptree.tensor
        (fun x i ->
          Nx.Rng.with_key (Nx.Rng.fold_in_tensor k i) (fun () ->
              let x = Nx.add x (Nx.Rng.normal Nx.float32 [| 3 |]) in
              (x, x)))
        ~init:x0
        (Nx.arange Nx.int64 0 n 1)
    ]}

    Step [i] of [walk k] draws what the step's code draws in
    [Nx.Rng.with_key (Nx.Rng.fold_in k i)], eagerly, compiled, mapped and
    differentiated. A step's scope is at a traced key, so its draws lie on
    that key's set: a step that draws on a device set takes [k] placed
    there ({!Nx.Rng.place}).

    {b Rows.} A step that produces a row, as a {!scan}'s outputs are, but in
    an {!iterate} or at a position known only in data, writes it into an array
    of the carry: [Nx.scatter ~axis:0 p row a], with [p] the step's count held
    in the carry, writes row [p] of [a], and a position outside [a] writes
    nothing, so a step that writes no row passes such a position. The rows
    past the steps taken keep [init]'s. Compiled, such a scatter writes only its
    updates where {!section-rules} says.

    {b Iterates.} The derivative of an {!iterate} is that of the steps taken;
    its test has none. Where the loop runs at the call and reads no value of
    another transformation, reverse mode keeps the steps taken. Inside a traced
    function ({!val-jit}, a {!scan}'s step, a {!val-remat}), a map, or forward mode
    around it, it keeps room for [max] steps and transposes only the steps
    taken, but a value the step captures receives the zero {!section-joins}
    states where the loop takes no step.

    Under {!vmap}, where the test depends on the lanes, each lane stops on its
    own test, and the loop runs until the last lane stops. A lane that has
    stopped keeps its carry bit for bit and is held
    ({{!section-maps}held lanes}) on the step of its donor, the first lane still
    running, and its row of every array the step captures with lanes. Where the
    test does not depend on the lanes, they stop together. *)

val scan :
  ('c, 'd) Nx.Ptree.t ->
  ('x, 'd) Nx.Ptree.t ->
  ('y, 'd) Nx.Ptree.t ->
  ('c -> 'x -> 'c * 'y) ->
  init:'c ->
  'x ->
  'c * 'y
(** [scan c x y f ~init xs] folds the step [f] over the rows of [xs], a value of
    structure [x] whose arrays share a leading length [n]: step [i] passes [f]
    row [i] of every array. [f carry row] returns the next carry and the step's
    outputs, of structure [y]. The result is the final carry and the outputs,
    each array stacked along a new axis 0 and lying where [f] returns it. With
    [n = 0] it is [init] and outputs of leading length [0]. Under reverse mode a
    row's cotangent is stacked as the outputs are.

    Raises [Invalid_argument] if [xs] has no array
    (["Rune.scan: xs has no leaf"]), a 0-d array, or arrays of different leading
    lengths, naming their paths (["Rune.scan: xs: 1: 3 rows, 0: 2"]), and, at
    the trace, if the carry [f] returns differs from the one it received, naming
    the first path where they differ, as in
    ["Rune.scan: 0: shape [3] in the carry the step returned, [2] in the carry
     it received"]. *)

val iterate :
  ('c, 'd) Nx.Ptree.t ->
  max:int ->
  until:('c -> 'd Nx.bool_t) ->
  ('c -> 'c) ->
  'c ->
  'c
(** [iterate c ~max ~until f init] applies the step [f] to the carry, from
    [init], until [until carry] holds, and returns that carry. [until] returns
    one boolean and is tested before each step, so an [init] that satisfies it
    is returned unchanged. [until] is traced as [f] is.

    Raises [Invalid_argument] if [max < 0]
    (["Rune.iterate: max = -1 is negative"]), if [until] returns other than one
    element, at the trace if [f]'s carry differs from the one it received as
    {!scan} says, and if [until] is still false after [max] steps
    (["Rune.iterate: until is still false after max = 50 steps"]), naming under
    a map the first lane still running
    (["Rune.iterate: until is still false after max = 50 steps, in lane 3"]). *)

(** {1:branches Branches} *)

val switch : ('b, 'd) Nx.Ptree.t -> 'd Nx.int32_t -> (unit -> 'b) list -> 'b
(** [switch b i branches] is [f ()], [f] the branch at position [i] of
    [branches], a 0-d [int32]: that branch alone computes. Every branch is
    traced at the call, each operation it applies staged, those on values it
    captures included, so a branch not taken computes nothing: no work, no
    check, no addition to a {!Total}, no NaN of its own reaching a value or a
    derivative. Each branch's code runs once per call; {!Nx.item} inside one
    raises. Outside every construct [switch] reads [i], a wait on its device set
    ({!Nx.section-devices}).

    {[
    let safe_log x =
      Rune.cond' (Nx.greater_s x 0.) (fun () -> Nx.log x) (fun () -> x)
    ]}

    The derivative is the taken branch's, [i] having none, at a boundary too:
    the comparison that computes [i] chooses the side. Where [i] is traced, an
    array the taken branch gives no derivative and another branch gives one
    receives a zero ({!section-joins}). Under {!val-vmap} with [i] the same in
    every lane, the branch runs over the lanes. With [i] per lane, the lanes'
    indices are read once where they are values, and otherwise each branch reads
    whether some lane takes it; each branch some lane takes runs over every
    lane, a lane that did not take it held ({{!section-maps}held lanes}) on the
    first lane that did, and each lane receives its own branch's results and
    derivatives. A branch no lane takes runs nothing.

    Raises [Invalid_argument] if [branches] is empty, if [i] is not 0-d, at the
    call if two branches' results differ in their visits, dtypes, shapes or
    device sets, naming the first path where they differ, as in
    ["Rune.switch: 0: shape [3] in branch 1, [2] in branch 0"], and if [i] is
    outside [0 .. n-1], as in ["Rune.switch: index 3 outside 0 .. 2"], naming
    the lane under a map. *)

val cond :
  ('b, 'd) Nx.Ptree.t -> 'd Nx.bool_t -> (unit -> 'b) -> (unit -> 'b) -> 'b
(** [cond b p t f] is [t ()] where the 0-d [p] holds and [f ()] where it does
    not, as {!switch} on [p]. A NaN compares false:
    [cond b (Nx.greater_s x 0.) t f] takes [f] at NaN and at [0.]. *)

(** {1:roots Roots}

    A {!root} states that the value its [solve] returns is a zero of a
    [residual], and differentiates that statement. Under differentiation the
    result's tangent is the [u] with [J u + r = 0], [J] the derivative of
    [residual] at the result and [r] the tangent of [residual] there with the
    result held: every tracked value [residual] captures contributes to [r]. The
    derivative is taken at the returned point, whether or not [residual]
    vanishes there. [solve] has no derivative: a tracked value it reads is its
    value alone.

    [solve] is traced at the call and stages every operation it applies
    ({!section-tracing}), over the values it captures detached, so {!Nx.item}
    inside it of a value a transformation around tracks raises.

    {b Work for the derivative.} Where no differentiation is around the call,
    the root is [solve ()], with no derivative: neither [residual] nor
    [linear_solve] runs, so work only the derivative needs goes in them. That is
    so where a differentiation's extent does not reach ({!section-tracing}), and
    in a {!callback}'s function, whatever tracked value [residual] captures.
    Inside a differentiation, whatever values it tracks, or {!linear_transpose},
    both are traced at the call, and {!Nx.item} of a value they compute from
    their argument raises. A {!custom_jvp} in [residual] whose tangent map is
    not linear in its tangents raises, naming the entry point, only when reverse
    mode transposes the root's derivative: in {!grad}, as a {!vjp} pullback is
    applied, or at the call when [linear_solve] transposes [op]. That holds for
    an {!iterate} in the tangent map whose stop reads a tangent too.

    {b Linear solves.} [linear_solve op b] returns a [v] with [op v = b] for the
    linear [op]. It is traced once, against an abstract [op], which a derivative
    fills in with [J], and reverse mode with [J]'s transpose: the solve is
    linear in [b], and its transpose solves the transposed system. It may apply
    [op] under {!jvp}, {!grad} or {!val-vmap} opened inside it, as in
    [Nx.solve (Rune.jacfwd' op b) b], but not under a {!val-jit}, whose function
    may not capture [op]'s stand-ins. Without it, a derivative builds [J]'s
    matrix, its columns [J] of the unit vectors in one map, and solves it with
    {!Nx.solve}, which suits small systems; the arrays of [x] must then share a
    dtype. A complex [J] need only be real-linear: its matrix is then the real
    system's over the real and imaginary parts. Under {!val-vmap}, each lane
    solves its own system: [op] gives each lane its own product, whatever maps
    [linear_solve] opens.

    The derivative of the solve itself, along [J]'s dependence on the solution
    and the values [residual] captures, is the solve of the system's derivative:
    of [v = S b], [S (db - dJ v)]. A derivative never differentiates
    [linear_solve]'s code. So a second derivative solves twice more, whatever
    [linear_solve] iterates; a tracked value [linear_solve] captures has no
    derivative. With the default linear solve, a singular [J] at the result, as
    {!Nx.solve} defines it, gives a NaN derivative.

    Additions to a {!Total} that [solve] makes count once per call; those of
    [residual] and [linear_solve], which only derivatives evaluate, are dropped.
*)

val root :
  ?linear_solve:(('x -> 'x) -> 'x -> 'x) ->
  ('x, 'd) Nx.Ptree.t ->
  residual:('x -> 'x) ->
  (unit -> 'x) ->
  'x
(** [root x ~residual solve] is [solve ()], a value of structure [x] stated to
    be a zero of [residual]. The system must be square: [residual]'s result has
    [x]'s structure, dtypes and shapes.

    {[
    (* The square root of [a] by Newton's method, whose derivative [1 / (2 sqrt
       a)] comes from the residual *)
    let sqrt_newton a =
      let residual x = Nx.Infix.((x * x) - a) in
      Rune.root Nx.Ptree.tensor ~residual (fun () ->
          Rune.iterate' ~max:50
            ~until:(fun x -> Nx.all (Nx.less_s (Nx.abs (residual x)) 1e-12))
            (fun x -> Nx.Infix.((x + (a / x)) /$ 2.))
            a)
    ]}

    A value found by a search may be known by a computation instead of an
    equation: an integral is a fixed rule over the partition the search settled
    on. Such a [y] is the zero of [y - f ()], whose [J] is the identity. Its
    derivative is [f ()]'s, and a call without one costs the search alone:

    {[
    (* ∫ x^a over [0, 1] by the midpoint rule, its size searched *)
    let integral a =
      let rule n =
        let x = Nx.div_s (Nx.add_s (Nx.arange_f Nx.float64 0. n 1.) 0.5) n in
        Nx.mean (Nx.pow x a)
      in
      let rec search n =
        let y = Rune.detach (rule n) in
        let finer = Rune.detach (rule (2. *. n)) in
        if Float.abs (Nx.item [] (Nx.sub y finer)) < 1e-6 then (n, y)
        else search (2. *. n)
      in
      let n, y = search 16. in
      Rune.root Nx.Ptree.tensor
        ~linear_solve:(fun _ b -> b)
        ~residual:(fun y -> Nx.sub y (rule n))
        (fun () -> y)
    ]}

    Inside a differentiation, raises [Invalid_argument] at the call if
    [residual]'s result differs from the solution, naming the first path where
    they differ, as in
    ["Rune.root: 0: shape [3] in the residual's result, [4] in the solution"];
    without [linear_solve], if [x]'s arrays differ in dtype; if [residual] reads
    the {!lanes} of a map from a value it computes from its argument, which
    joins the lanes' systems (the lanes of a value it captures compute at the
    call, so each lane's system stays its own); if [linear_solve] applies [op]
    after it returned; and, naming the {!val-jit}'s entry point, if it applies
    [op] inside a {!val-jit}. *)

(** {1:callbacks Callbacks}

    A {e callback} runs an OCaml function on the values of a function that rune
    traces or transforms. The function receives arrays with elements, each where
    it lies. A call {e executes} at the points {!section-executions} lists, and
    the function runs once per execution, in the order of the executions, so it
    may have effects, such as a run of a solver outside nx.

    A callback has no derivative. A differentiation that tracks an argument of a
    call with a float or complex result raises, naming the transformation, at
    the call, at the trace of a step holding it or in {!grad}'s forward pass. A
    {!linear_transpose} that tracks an argument raises whatever the result. A
    custom rule around the call ({!section-custom}) gives a derivative, which
    may call a callback in turn, and a second derivative through that callback
    raises alike. On a set other than the host, the function places its
    arguments where it computes ({!Nx.place}). An exception it raises passes
    through unchanged, with its backtrace. *)

(** {2:executions Executions}

    A call executes:
    - eagerly, once, where it is made;
    - in a {!scan}'s step, once per row that runs, and in an {!iterate}, once
      per step taken and in [until] once per test; where its arguments read no
      stand-in, once per execution of the loop's call, as such an operation
      computes ({!section-tracing});
    - in a {!switch}, in the taken branch alone;
    - under {!vmap}, once per lane that runs, in lane order, skipping a held
      lane ({!section-maps});
    - under a differentiation, as the code around it does, on the primals; in a
      custom rule, once per run of the rule's function and of its derivative, a
      pullback's on the cotangents too;
    - in a {!root}'s [solve], as the code around the root does, and in its
      [linear_solve], once per run a derivative makes ({!section-roots});
    - in a {!val-remat}, as {!val-remat} states;
    - under {!val-jit}, once per call of the compiled function, never at a trace or
      a compile ({!section-evaluated});
    - in {!eval_shape} and {!val-program}, never. *)

(** {3:callback_lanes Lanes}

    With [~lanes:g], a map runs [g] in the function's place, once per execution
    of the map, on arrays that lead with an axis of the lanes. The map
    broadcasts along it an argument it does not hold, merges the lanes of nested
    maps into it, outer lanes major, and gives a held lane its donor's rows.
    [g]'s results lead with that axis. *)

val callback :
  ?lanes:('a -> 'b) -> ('a -> 'b, 'd) Nx.Ptree.fn -> like:'b -> ('a -> 'b) -> 'a -> 'b
(** [callback ~lanes s ~like f x] is [f x], run on [x]'s values once per
    execution of the call ({!section-executions}). [s] is [f]'s signature, of
    one argument. [f] must return arrays of the dtypes, shapes and placements of
    [like]'s, whose elements are never read, so [like] may be an argument or a
    value of {!eval_shape}. With [~lanes:g], a {!vmap} runs [g] in [f]'s place
    ({!section-callback_lanes}). A collect that [f] opens receives [f]'s
    additions and emissions, and one that would reach no collect is dropped.

    Raises [Invalid_argument] at the call if [s] has no argument or more than
    one. At an execution, it raises if a result of [f] differs from [like]'s,
    naming its path, as in
    ["Rune.callback: the root: shape [3], where like has [2]"], if [f] adds to a
    total or emits to a probe collected around the call, and if [f] draws
    without a key. A differentiation raises as {!section-callbacks} states. *)

(** {1:remat Rematerialization} *)

val remat : ('a -> 'b, 'd) Nx.Ptree.fn -> ('a -> 'b) -> 'a -> 'b
(** [remat s f] is [f], [s] its signature as for {!val-jit}, whose reverse mode
    keeps [f]'s arguments and the values it captures, and computes [f]'s
    intermediate values again in the backward pass: it trades computation for
    memory. [f] is traced at each call over stand-ins of its arguments' arrays,
    every operation it applies staged, those over values it captures included,
    and its program evaluated, so outside every transformation [remat s f x] is
    [f x], bit for bit. Every transformation sees [remat s f] as it sees [f]:
    its map is [f]'s, and its derivatives in either mode are [f]'s at the values
    the backward pass computes again, which may differ from the forward pass's
    within the bound of {!section-numerics}. An addition to a {!Total} that [f]
    makes counts once, however often the backward pass computes [f] again.
    Inside a {!val-jit}, from one pass to the other the program keeps of [f] its
    arguments and the values it captures alone, and the backward pass computes
    every other value of [f] again once the cotangents of [f]'s results are
    computed, those [f] computes from the program's arguments, constants or a
    loop's captures included. A value the caller wants kept is computed outside
    [f] and passed to it. A remat in a {!scan}'s or an {!iterate}'s step
    computes again in each trip. The backward pass is a call compiled on its
    own, whose results that widen a narrower value are stored narrow
    ({!section-compiled}). The backward pass may combine a float reduction's or
    a contraction's terms in another order than the forward pass, so a
    comparison or an extreme over such a value may select otherwise there, and
    the gradient then differentiates the other side ({!section-numerics}).

    A {!callback} that [f] calls outside a custom rule's derivative runs once:
    the backward pass keeps the results of each construct of [f] that runs
    one, and computes the rest again from them. Where such a construct reads
    a value a differentiation tracks, adds to a total or emits, the backward
    pass keeps every value [f] computes instead.

    Raises [Invalid_argument] when applied to [s] if [s] has no argument. *)

(** {1:jit Compilation}

    A {e compiled function} [jit s f] runs [f] as a program compiled through
    tolk, raven's compiler. A call traces [f] over stand-ins of its arguments'
    arrays, staging every operation [f] applies ({!section-tracing}), and runs
    the program compiled. The compiled function keeps the programs of its calls,
    one per key, and compiles each once per variant, so a call that finds its
    key and variant runs the compiled program without tracing [f] or compiling.
*)

val jit :
  ?beam:int ->
  ?parallel:int ->
  ('a -> 'b, 'd) Nx.Ptree.fn ->
  ('a -> 'b) ->
  'a ->
  'b
(** [jit ~beam ~parallel s f] is [f] compiled, [s] its signature, its kernels
    searched as {!section-search} states. Its results are fresh, at the
    placement eager computation gives them ({!section-compiled}), except a
    result that takes a donated argument's memory ({!section-donation}).

    Raises [Invalid_argument] when applied to [s] if [s] has no argument; at a
    trace if [f] captures a value that code around the call traces (a
    transformation, a traced function or another {!Nx.Prim} interpretation),
    naming that code
    (["Rune.jit: the function captures a value Rune.grad traces; pass it as an
      argument"]); at a trace if [f] returns a value every operation refuses,
    with {!Nx.Prim.refusal}'s message under [Rune.jit]'s name, as for a value of
    a transformation that has returned
    (["Rune.jit: a value of Rune.grad, used after Rune.grad returned"]); and at
    a call whose program would compute on devices of several machines
    ({!Rig.host_of}), a place onto another machine's set included, naming those
    devices: a compiled program runs on one machine. *)

(** {2:keys Keys}

    [jit s f] keeps a program per {e key}, the abstract value of a call's
    arguments:
    - their {!Nx.Ptree.val-visits}, the integers and cases their walk reports
      included;
    - each array's dtype, shape and placement;
    - for each name [f] passes to {!lanes}, {!lane_index} or {!lane_count} as it
      is traced, the number of lanes of the map of that name around the call, or
      that none is;
    - the placement of the running value of each {!Total} [f] adds to, where a
      call finds it elsewhere than the key's first trace did;
    - whether a {!Probe.collect} of each probe [f] emitted to is open;
    - where [f] calls a {!root}, whether a differentiation is around the call.

    Whether an argument is donated is not part of the key. A call retraces
    exactly when its key is new to [jit s f], over stand-ins in C order, so
    [f]'s code and its side effects run once per key, except as below. Domains
    share the programs. A call whose key is being traced waits for that trace,
    another systhread of the tracing domain included, except on the tracing
    thread itself, from inside the trace or a fiber it resumes meanwhile, where
    it traces again.

    A size computed from the elements of a call's arrays, as the number of terms
    a tolerance asks of a series, can differ between calls of one key, between
    the trips of a loop and between the lanes of a map. Compute what depends on
    it at a bound, over arrays whose shapes the bound fixes. One program then
    serves every size up to the bound, and each call does the bound's work. The
    elements past a call's size are computed too, and must leave the result as
    accurate as the size makes it. A series' terms past its truncation do where
    they stay finite. Select other elements away with {!Nx.where}, whose
    derivative {!section-tangents} states.

    With the variable [RUNE_JIT_DEBUG] holding a nonzero integer in the
    environment when rune is initialised, each retrace prints on standard error
    the first difference between its key and that of the latest call that
    returned, on any domain, the first call to find its program or a variant of
    it declined ({!section-evaluated}) prints why, and a call prints
    [rune.jit: a donated argument copied: the call is not given its memory] for
    each donated argument, or piece of one over several devices, that it copies
    ({!section-donation}). *)

(** {2:compiled Compiled programs}

    A program compiles the first time a call runs it, then once per {e variant}:
    for each argument, its strides and its offset counted from its lowest
    element, or for a dtype of fewer than eight bits from the first element of
    that element's byte, the {e phase} of that element (the number of bytes by
    which its first byte lies past an address that is a multiple of 16), and
    whether the caller donated it; together with tolk's settings that shape what
    it compiles, the search widths [BEAM] and [JITBEAM] among them where no
    [beam] is given and the renderers that [GPU_RENDERERS] names
    ({!Tolk.Setting.gpu_renderers}), and whether tolk's [DEBUG] is 2 or more. A
    view thus reads in place, without a copy, from a program compiled for its
    layout and phase. Pieces of an argument cut over several devices that have
    one layout, on devices for which tolk compiles one program (the host's
    processors, or GPUs of one vendor and architecture), start at their phase
    modulo the greatest power of two up to 16 modulo which their phases agree.
    Such pieces at different phases, as views of one host value cut evenly are
    on devices of host memory, run one compiled kernel. Each result that takes
    no donated argument's memory is fresh, at the placement eager computation
    gives it. A value [f] captures on another device, which [f] places where the
    program computes, is copied there once per program, which holds the copy. A
    program on one device holds the storage of the values it computes from its
    first call on, so that a call allocates only its results, and a call of it
    returns once its work is submitted, as an operation does
    ({!Nx.section-waiting}), except that it waits where the host reads a flag, a
    {!switch}'s before each branch ({!section-rules}) and an {!iterate}'s stop
    before each trip, and where it runs a {!callback} ({!section-evaluated}). A
    result that a kernel of its own computes, as {!Nx.val-attention}'s and a
    scatter's are, is the storage that kernel writes, once: a second result of
    that value is a copy. Where such a result, or a loop's final carry, takes
    the memory of a donated argument it does not read ({!section-donation}), it
    is computed there; a carry of a dtype of fewer than eight bits, which the
    loop holds unpacked, is stored there packed.

    A value of eight bits or more that the program stores, to compute it once
    for several readers, or for a loop that reads it in storage
    ({!section-rules}), is computed into the
    storage of a result on its device that returns it, directly or through a
    copy or a reshape, fresh or a donated argument's memory it takes, and its
    readers read it there; a second such result is a copy.

    A {!scan}'s or an {!iterate}'s step, a {!switch}'s branch and a
    {!val-remat}'s backward pass are each a call compiled on its own, which
    values cross in storage: on the way in, the values each reads from the
    program, a scan's rows included; on the way out, the rows a scan's step
    stacks and the backward pass's results. Such a value that is a cast of a
    narrower value to a type holding every value of it, a [bool] or a float of 8
    or 4 bits included, then moved, reshaped, or assembled with other such
    pieces over a fill the narrower type holds exactly, crosses at the narrower
    type and is cast where it is read. A NaN fill is not held exactly, nor one
    the narrower type rounds, saturates or wraps. A row a scan's step stacks and
    a backward pass's result cross so where a remat or a scan in that step or
    pass computes them, as a remat's gradient that a scan's step returns. A
    value keeps its type where a call returns it at its type, directly or
    through a copy or a reshape, and returns it nowhere else narrow: the
    function {!val-jit} compiles returns its results so, a step its carry, a
    switch's branch its results, a backward pass what it adds to a {!Total}, and
    the function of a construct other than a remat, a scan or a switch, as a
    {!custom_vjp}'s, its results. Where a call returns a value both ways, its
    result at its type is the narrow one's cast. The gradient of a [float32]
    weight that a remat casts to [bfloat16], read by an update, is so held in
    two bytes an element, its values the same, and so is a dropout mask cast to
    [float32] that a scan's step reads, wherever the program computes it.

    An {e assembly} is a value made of pieces at regions of it, as {!Nx.stack},
    {!Nx.concatenate}, {!Nx.set} and {!Nx.pad} make one. An assembly whose
    pieces over its background, the fill or a first piece that holds every
    element, share no element and are each a view of an argument, a capture or a
    stored value, or a constant, is selected in its reader's kernel: each
    element loads at most two values and computes only its background, and tests
    its index against each piece's region, so each piece adds index arithmetic
    to every reader. Where it has several readers, or one that reads an element
    at several positions, as [Nx.add a (Nx.flip a)] or a matrix product does,
    tolk may store it all the same, by the bounds it sets on what copies of a
    value load and compute again ({!Tolk.Rangeify.get_kernel_graph}). Pieces
    over the fill that hold every element, each computed there (below), are the
    exception: storage of their own holds no more than the pieces would. Every
    other assembly is storage of its own: first the covering piece, where one
    holds every element, then its pieces, each computed once and written to
    exactly its elements, those whose regions do not meet together, a piece over
    an earlier one's elements after them. A piece that a kernel of its own or a
    loop computes into storage of its own, that nothing else reads, another
    piece included, whose region is a run of the assembly's storage, not
    reversed, starting on 16 bytes, is computed there by that kernel, in an
    assembly stored unpermuted, of a dtype of one part, that no update of a
    loop's carry reads piece by piece; every other piece, a region off 16 bytes
    among them, is copied there. An assembly a loop's trip stacks, as a
    {!val-remat}'s backward pass returns a slice's gradient, is built in its row
    of the stacked output. Where the pieces do not hold every element once, the
    fill is written to the elements no piece holds, beside the pieces, or, where
    a piece lies by steps, to every element before them. A program on one GPU
    stores a stack along the last axis longer than one with that axis first, so
    that each piece's store writes neighbouring elements, and reads it permuted;
    a result is then copied out of it. A stack of [p] computed rows so costs
    their work once and a write and a read of the result, where selecting every
    row at each element would cost [p] times their work. Where few pieces
    compute little, as a few pieces stacked along a new last axis, the write and
    the read can cost more than the selection would.

    {b Several devices.} A program whose values lie on several devices of one
    set, cut across them ({!Nx.Placement.split}, {!Nx.Placement.mesh}), whole on
    each ({!Nx.Placement.on}) or each whole on one of them, computes each
    operation as eager computation does ({!Nx.section-routing}): every device
    computes its windows of the results from its windows of the operands, in
    kernels of its own, a reduction over a cut axis closes to a whole value, as
    a contraction does unless asked for its sum ({!Nx.section-sums}), and a
    window moves from one device to another only where eager computation moves
    it and the program's results, checks or loop carries depend on the copy.
    Each value's placement is eager's, uneven windows included, and a device
    whose windows of an operation's results are all empty computes nothing for
    it. A program for one device serves every device of its target, so the
    devices of a set compile each kernel once: a window moves between devices,
    and a kernel reads the coordinates of its window, from a start each device's
    launch of it passes. Each device's window of an assembly is an assembly of
    the pieces' windows there, selected or stored by the rule of one device: a
    piece another device holds arrives as a copy, which is no view, so a closing
    or a gather is storage of its own, each piece stored or copied into its
    region and freed by its last reader. Where every window of a cut has one
    shape, the kernels a program makes do not grow with the number of devices:
    they are the same from 4 devices on, and over 2 or 3 at most those. A
    {!scan} or an {!iterate} over such values is one loop, each trip running
    every device's kernels and moves of its step; each device reads its piece of
    a row from its piece of the rows. Each argument's piece on a device is an
    argument of its own for the variant, which a donated argument's piece lends
    to the result's piece on that device ({!section-donation}). Such a program
    holds no memory between calls but the copies of its constants: each call
    makes on each device the storage of what it computes there, which returns to
    the device once that work is done. The call returns once its work is
    submitted, as on one device, except where a move or an order between devices
    runs on the host ([Rig_program.run]), where the host reads an {!iterate}'s
    or a {!switch}'s flag, and where it runs a {!callback}. With
    [RUNE_JIT_DEBUG] set, the first call prints each move between devices, the
    function that makes it and its bytes. A set may hold devices of several
    targets, such as a GPU beside a software device ({!Rig.software}): each
    device runs kernels compiled for its own target. Where devices of several
    architectures ({!Rig.arch}) hold one window of a value, as of one whole on
    each device, the devices of the architecture of the first device holding it
    compute it at each step and the others receive a copy, as eager computation
    does ({!Nx.section-routing}), so the replicas are equal bit for bit.
    {!Nx.place} onto another set moves each window as it moves one within a set:
    the program computes on the devices of every set it reaches, in kernels
    compiled for each one's target, and a value on the other set computes there
    as it would on its own, a set without kernels ({!Nx.val-devices}) included.

    A map over an axis cut one row per device is per-device code: each device
    computes its lane, {!lanes} gathers every device's row onto each device, a
    sum over the lane axis closes as any reduction over a cut axis does, and
    each device computes its lane's {!lane_index}. The lanes' gradients, stacked
    along the lane axis without that sum, stay on the devices that compute them
    and move nothing; one sum over that axis closes them. Wherever a loop over a
    cut value reads its window's coordinates, as {!Nx.tril}, a creation at the
    cut placement or {!Nx.argmax} along an axis no device cuts does, its launch
    on each device passes the window's start, so that its program is every
    device's. A reduction, contraction, scan, gather or scatter over a cut axis
    passes so its tile's start, and the start of each device's part of the
    result it gathers, so that its programs are every device's too. *)

(** {2:search Search}

    A [beam] above [0] searches each kernel of a program, and of the programs
    derived from it, for the optimisations that run it fastest, keeping the
    [beam] fastest candidates of each round and timing them on its device, which
    makes the first call of a variant much longer; [0] searches none. A kernel
    with a loop whose trip count is read from memory is not searched, since its
    time depends on the values it reads, and takes the default optimisations.
    A search times the candidates on the first of the call's devices that
    compiles for the kernel's target, on another machine where that device is
    ({!Rig.host_of}). [parallel] compiles the candidates on at most that many
    domains, and on one where it is below [2]. An explicit [beam] stands for the
    [BEAM] and [JITBEAM] settings, and [parallel] for the [PARALLEL] setting,
    which decide otherwise: a change of [BEAM] or [JITBEAM] around a call of a
    function given [beam] compiles nothing, and functions given different widths
    share no program. A call inlined in an enclosing [jit] compiles as that
    one's program does. With [RUNE_JIT_DEBUG] set ({!section-keys}), each
    kernel a search optimises prints [rune.jit: searched a kernel at width n]
    on standard error, where [n] is the width it searches at. *)

(** {2:donation Donation}

    A call consumes the handles among its arguments ({!Nx.section-moving}), as
    one operation consumes its operands, and a later use of a handle reads its
    elements or raises [Invalid_argument] naming the entry point.
    A result takes a donated argument's memory instead of fresh memory where
    the two have one dtype, element count and placement, no check reads the
    argument, and the result reads it at each element's own index (through
    elementwise functions, casts and bitcasts that keep the width, reshapes
    in C order, copies, placements, a scatter's target or a contraction's
    [init]) whatever else it reads of it, is the argument itself, or the
    argument is one nothing reads.
    A result that takes an argument's memory is stored over it: each other value
    of the call that reads the result reads it there, after the store, and each
    that reads the argument as it was reads it before. Where no order of the
    stores holds both, as for two results that each read the other's argument,
    one argument of the cycle is copied before its store, and what read it as
    it was reads the copy. A result whose store reads its argument at another
    element's index is computed in memory of its own first, then stored. On
    one device the program holds the copy and that memory between calls;
    over several, each call makes them and returns them once its work is done
    ({!section-compiled}). A donated argument that is a view off 16 bytes or
    out of C order lends nothing, nor does a piece of a cut one whose kernel
    it shares with a piece off 16 bytes, and its result is fresh. One whose
    memory nx gives no consumer ({!Nx.section-moving}), as one whose memory is
    shared, lends nothing either, and so does one that another argument of
    the call lies over, as a handle passed twice. Where a result would take
    such an argument's memory, the call copies the argument into fresh
    memory and stores the result in the copy, and {!footprint} counts the
    copy. Over several devices each piece of a donated argument lends its
    device's memory apart, to a piece of a result on that device.

    Each donated argument lends to one result at most, and as many results
    take an argument as the fitting pairs allow. Among such choices, the one
    with the most results that are their argument, read it at its own index
    alone, or take an argument nothing reads. The order of a structure's
    fields chooses only among choices equal in both counts. A scatter whose
    result takes its target's memory writes only its updates there.

    The bytes a donated call takes are the compiler's, and can move with the
    order of a structure's fields. A result computed apart first and a
    cycle's copy lie in memory the program reserves in blocks of 256 bytes:
    for arrays smaller than a block, a donated call can take more bytes than
    the undonated one, which computes each result into fresh memory of its
    size.

    A call with a donated argument is a variant of its own
    ({!section-compiled}): its kernels may combine a sum's terms in another
    order than the undonated call's. Its results hold the accuracy
    {!section-numerics} states, and are the undonated call's bit for bit
    where every function is exact.

    A traced function reads a handle it captures as its arrays and consumes
    nothing: its memory is shared from then on ({!Nx.section-moving}), so its
    program reads those arrays at every evaluation. A compiled function holds
    every array it captures from its trace on, and its memory is shared from
    then on, as a handle's is. A later donation of a capture computes into
    fresh memory, and a call of a key
    traced before it reads what that trace read, at any layout; a call of a
    new key traces again, where a read of the dead capture raises.

    A donation inside a function a transformation traces ends the value it
    is given there. A traced argument is a stand-in for the caller's: with
    [f x = Nx.exp (Nx.donate x)], [f a] ends [a], while [jit], [grad] or
    [vmap] of [f] leave [a] alive. A result its function donated reads as
    it was traced: [jit'], [vmap'], [jvp'] and [grad'] of
    [fun x -> ignore (Nx.donate x); x] give [x]'s value, where the function
    applied eagerly gives a dead value; one the function captures raises, as
    a read of it does. A donation
    happens once per trace of the function that makes it. A construct traces
    at each call, in every branch of a {!switch}, taken or not, and in a
    loop's step whatever its number of steps; {!val-jit} traces at the first
    call of each key, so a function that donates a value it captures raises
    when a new shape or device retraces it. *)

(** {2:checks Checks}

    The checks a function makes, by {!Nx.check}, a sampler's parameters
    ({!Nx.Rng}), an {!iterate} still running after [max] steps or a {!switch}
    index out of range, are computed with the program, on its device. They are
    one {{!Nx.section-waiting}check} of the call, made as it returns: it fails
    where one of them fails, with the exception of the first that fails in the
    order the function made them and the data at its first failing index, as
    eagerly. On the host it raises as the call returns, and the call's results
    are lost. On another set the call returns its results, and the failure
    raises at a wait on that set as {{!Nx.section-waiting}nx's waiting}
    states, so that no check makes a call wait for its device, where an
    {!iterate} or a {!switch} applied eagerly raises at the call. There a
    later check of the call that fails raises nothing, where eagerly it raises
    at a later wait.

    Over several devices a check computes as eager computation computes one
    it leaves pending ({!Nx.section-waiting}), as the check of one flag on
    one device that [Nx.Prim.partition] states, and that flag alone then
    reaches the program's device. *)

(** {2:numerics Numerics}

    A compiled call computes each nx function to the accuracy this section
    states for the devices it names. The {e unit roundoff} [u] of a float
    dtype is [2{^-24}] for [float32] and [2{^-53}] for [float64], that of
    its parts for a complex one. An {e ulp} is one rank in the order of a
    dtype's bit patterns, [-0.] and [+0.] one rank apart, and an error of
    [n] ulps is a distance of [n] ranks from the correctly rounded result.
    [γ(k)] is [k u / (1 - k u)].
    A function is {e exact} when it agrees with eager bit for bit, except
    that a NaN result may be any NaN where nx leaves which NaN unspecified
    ({!Nx.section-transcendental}).

    A derivative through a {!switch} may differ from eager's in a zero's sign,
    and be NaN where eager's is a number, as {!section-joins} states. One around
    a compiled call may give [+0.] where its function called eagerly gives [-0.]
    ({!section-tangents}).

    A variant ({!section-compiled}) gives the same bits at every call with the
    same arguments: its kernels fix the order in which each sum combines its
    terms. Compiled again, in this process or another, on any domain, for any
    device of its target, whatever its compute units or caches, and whatever the
    process compiled before, it has the same kernels where the same version of
    raven and the same compiler compile it: raven itself on an x86-64 host, the
    system's Clang on another, NVRTC on NVIDIA GPUs, MTLCompiler on Apple's and
    comgr on AMD's, each at one version, or as {!Tolk.Setting.machine_code} and
    {!Tolk.Setting.gpu_renderers} say. A variant whose kernels are searched
    ({!section-search}) is the exception: a search chooses by timing, so two
    searches may choose kernels that combine a sum's terms in different
    orders.

    Another function that computes the same sum may give it other bits, within
    the bounds below, were its only difference one more value that it returns:
    [fun x -> Nx.sum (f x)] and [fun x -> let y = f x in (Nx.sum y, y)] may
    combine the terms in different orders, and one may add a product and round
    once where the other rounds the product first.

    Every operation of a compiled call that reads a value reads the same bits,
    as each reader of an eager array does, except that a NaN may be any NaN
    where nx leaves which NaN unspecified:
    [let v = Nx.sum x in (Nx.mul v two, Nx.greater v zero)] gives a product and
    a test of one [v]. Two exceptions. A {!val-remat}'s backward pass computes
    [f]'s values again as a call of its own, and may combine a float reduction's
    or a contraction's terms in another order than the forward pass: there it
    reads other bits of the value, each within the bound below, and a comparison
    or an extreme in [f] that tests it may select otherwise, as
    [Nx.maximum v zero] differentiated as if [v] were negative where the forward
    pass found it positive. And a value computed from constants and positions
    alone that kernels on several devices read is computed on each, and its bits
    may differ between devices.

    Moves of elements, such as {!Nx.take}, {!Nx.concatenate}, {!Nx.sort} and a
    {!Nx.scatter} by [Set], keep a NaN's bits. Casts, bitcasts, {!Nx.where},
    comparisons, extremes ({!Nx.max}, {!Nx.argmax}) and integer and boolean
    arithmetic are exact, as are {!Nx.neg}, {!Nx.abs}, {!Nx.sign}, {!Nx.floor},
    {!Nx.ceil}, {!Nx.round}, {!Nx.roundeven}, {!Nx.trunc}, {!Nx.mod_},
    {!Nx.maximum}, {!Nx.minimum} and IEEE 754's correctly rounded {!Nx.add},
    {!Nx.sub}, {!Nx.mul} and {!Nx.fma}. {!Nx.div}, {!Nx.recip} and {!Nx.sqrt}
    are exact on a device that rounds division and the square root correctly.
    Of the complex functions, {!Nx.neg}, {!Nx.add}, {!Nx.sub}, the extremes
    and the comparisons are exact.

    {b Devices.} The real and complex functions and the draws below compute
    nx's own sequence of operations for them, each fused multiply-add rounded
    once and no other product contracted into a sum. A device is {e faithful}
    when it keeps subnormal numbers and rounds division, the square root and
    a fused multiply-add correctly, and there each of them is exact as stated
    below. The host CPU and NVIDIA GPUs are faithful. Apple's GPUs
    flush [float32]'s subnormals. Whether AMD's GPUs are faithful is not
    measured. On a device that flushes subnormals, a function stated exact or
    within a bound in this section may be inexact or break its bound where
    an operand, a result or an intermediate is below the least normal float.
    A float narrower than [float32] computes at [float32] and rounds once, so
    a real function exact at [float32] is exact there too.

    {b Real functions.} {!Nx.exp}, {!Nx.exp2}, {!Nx.expm1}, {!Nx.log},
    {!Nx.log2}, {!Nx.log1p}, {!Nx.sin}, {!Nx.cos}, {!Nx.tan}, {!Nx.asin},
    {!Nx.acos}, {!Nx.atan}, {!Nx.atan2}, {!Nx.sinh}, {!Nx.cosh}, {!Nx.tanh},
    {!Nx.erf} and {!Nx.pow} are exact on a faithful device and hold the
    bounds their [Nx] docs state. On every device, where every operand is
    [±0.], [±inf] or a NaN, each of them and {!Nx.log10} gives the value of
    C99 Annex F (ISO/IEC 9899, F.9), a zero's sign included: [sin (-0.)] is
    [-0.] and [log 0.] is [-inf]; {!Nx.pow} is [1.] where [y] is [±0.] or [x]
    is [1.], NaN included, and where [x] is [-1.] and [y] is infinite. On a
    device that flushes subnormals, {!Nx.exp} is within 9 ulps of the
    correctly rounded result at [float32] where that result is normal, and
    within one ulp at [float16] and [bfloat16] where it is normal; rune
    states nothing more for these functions there.

    Of floats, {!Nx.log10}, {!Nx.asinh}, {!Nx.acosh}, {!Nx.atanh},
    {!Nx.rsqrt}, {!Nx.hypot} and the special functions
    ({!Nx.section-special}), which nx composes from these and exact
    functions, are exact on a faithful device. Another function nx composes
    from these computes as nx composes it.

    {b Complex functions.} {!Nx.mul}, {!Nx.div}, {!Nx.recip}, {!Nx.sqrt},
    {!Nx.sign}, {!Nx.log}, {!Nx.log2}, {!Nx.exp}, {!Nx.exp2}, {!Nx.pow}, the
    circular and hyperbolic functions and their inverses are exact on a
    faithful device. On a device that flushes subnormals but rounds as a
    faithful one does, each of them but {!Nx.mul}, {!Nx.div} and {!Nx.recip}
    holds the bound its [Nx] doc states where no value computed for it is
    subnormal; on another device rune states no bound for them. On every
    device, a result [z'] of exact value [z] of {!Nx.mul} holds a
    {e normwise} bound of [2u], in the sense that [|z' - z| / |z| <= 2u] to
    first order, and one of {!Nx.div} or {!Nx.recip} a bound of [4u], where
    the operands' parts are finite, the result's modulus is normal, no value
    computed for it, a part of it included, is subnormal, and for {!Nx.div}
    and {!Nx.recip} the parts are below half the greatest float and the
    divisor's larger part is normal.

    On every device, a NaN part and no infinite one give a NaN part, except
    [z{^w}] at [w = 0], which is [1], and at [z = 1 ± 0i] with [w]'s imaginary
    part zero, which is [1 ± 0i], as the float {!Nx.pow} is [1.] at [x = 1.].
    At an infinite part, each part of a transcendental function's result is a
    NaN, an infinity, a zero or finite as Annex G (G.6) gives it, an infinite
    part with Annex G's sign. There, where no part is a NaN, {!Nx.sign} gives
    the direction of the infinite parts, one of [±1], [±i] and
    [(±1 ± i) / √2], and {!Nx.recip} the sorts of [(1 + 0i) / z] by Smith's
    division, which divides by the divisor's larger part. Zeros' signs are
    unspecified, and so is an infinity's sign that comes from a NaN part or
    that Annex G leaves open. On a device that flushes subnormals these
    special values hold where no part of an operand is below the least
    normal float, and for {!Nx.exp2} at an infinite [x] where [|y ln 2|] is
    not below it either. On a device where they are not exact, {!Nx.mul},
    {!Nx.div} and {!Nx.pow} are unspecified at an infinite part, and
    {!Nx.exp2} at [x = +inf] may give an infinite part the wrong sign where
    [y ln 2] lies within a relative [2u] of a non-zero multiple of [π/2].

    {b Random draws.} A draw of {!Nx.Rng} computes the generator's integer
    arithmetic, casts, integer reductions, and the real and special functions
    above, a rejection sampler's rounds each computed and the first accepted
    selected. So every draw is exact on a faithful device.

    {b Reductions.} An integer reduction, scan or contraction wraps and is
    exact, whatever order the compiler combines its terms in. A float
    reduction, scan, contraction or scatter by [Add] computes in its
    {e accumulator}, the one its [Nx] function states: [float32] for a
    narrower float and the dtype otherwise, as {!Nx.contract}'s, and [u] is
    the accumulator's. It combines terms in an order the compiler chooses
    and rounds once into its dtype, which adds its own error. Barring
    overflow and underflow, a result of [n] terms is within this bound of
    the exact one, [β = β(n)] as {!Nx_kernel.section-bounds} defines it:

    {v
      function             bound
      Nx.sum               γ(β) Σ|x|
      Nx.cumsum            γ(n - 1) Σ|x|
      Nx.prod, Nx.cumprod  relative γ(n - 1)
      Nx.matmul, ...       Nx.contract's
        complex real       u|r| + (1 + u) γ(β) Σ(|ar br| + |ai bi|)
        complex imaginary  u|r| + (1 + u) γ(β) Σ(|ar bi| + |ai br|)
      Nx.scatter by Add    γ(n) (|x| + Σ|ui|)
      Nx.combine_patches   γ(n - 1) Σ|x|
      Nx.logsumexp r       (1.37 β + 2E + 1 + (2L + 1) ln n) u + u|r|
      Nx.logcumsumexp r    ((2E + 3) D + (2L + 2) ln n) u + u|r|
      Nx.var V             (β + 5) u V + 2 (β + 1) u B √V + 3 (β + 3) u B²
      Nx.standardize y     (F / 2s + 11u/2) |y| + (β + 1) u A / √s
      Nx.rms_norm          relative k u / (1 - 4 k u)
      Nx.softmax           relative (β + |d| + ln n + 4E + 3) u
      Nx.log_softmax r     (β + |d| + (2L + 2) ln n + 2E + 1) u + u|r|
    v}

    A cumulative output's [n] counts the terms up to it, a contraction's its
    products, a complex one's its complex products. A real contraction
    ({!Nx.matmul}, {!Nx.dot}, {!Nx.einsum}, {!Nx.contract}) holds
    {!Nx.contract}'s bound, with [β(K) + 1] for [β(K)] on a tensor core of
    [float32] operands, as Apple's GPUs have, and each part of a complex one the
    bound of its row, which implies {!Nx.contract}'s. A scatter adds [n] updates
    [ui] to [x]. [E] and [L] are the ulp bounds of {!Nx.exp} and {!Nx.log}, an
    exact function's that of its [Nx] doc, [D = max 0 (2⌈log₂ n⌉ - 1)],
    [B = (β + 2) u M] for [M] the mean of the terms' magnitudes. A part [r] of a
    complex result is that part with [init]. {!Nx.logcumsumexp}'s bound needs
    [n] exact in the accumulator, and {!Nx.var}'s [V] precedes its [ddof] scale,
    which rounds once more. {!Nx.standardize}'s [F] is {!Nx.var}'s bound, and
    its [s], [A] and affine terms, {!Nx.rms_norm}'s [k], and the [d], [n] and
    [scale] term of {!Nx.softmax} and {!Nx.log_softmax} are as their docs state.
    The compiler adds at most 256 terms of a float sum, a tensor core's products
    counted, into one running sum before adding that sum into another, in order.
    Two kinds of sum keep one running sum: a sum over a range whose trip count
    is not a constant, as one read from memory (a gate that runs a range's trips
    or none counts them), and, on a GPU, any sum whose accumulators pass 320
    bytes a thread, [float32] past 80 accumulators and [float64] past 40, a
    staged tensor core's tile among them. Their bounds are a single chain's:
    those stated here with [n - 1] in place of [β(n)] and [2K + 1] in place of
    [β(K)]. Over axes cut across devices, each device sums the terms or products
    of its window, at most [m], and the partial sums of the [t] windows holding
    any are added in turn, as eager computation adds them
    ({!Nx.section-closing}): the bounds of {!Nx.sum}, a contraction, {!Nx.var}
    and {!Nx.standardize} hold with [m] in place of [n] and [K] and with [t - 1]
    added to [β], and {!Nx.softmax}'s and {!Nx.log_softmax}'s with
    [β(m) + t - 1] in place of [β]. {!Nx.logsumexp} over cut axes is within
    [ε + ε{_t}], as {!Nx.section-closing} states, [ε] the largest of its row's
    bounds for the windows' terms and [ε{_t}] its row's bound for [t] terms. A
    product asked for its sum ([~sum:true], {!Nx.section-sums}) rounds each of
    its [t] terms into its dtype, and its closing adds them there: closed, it is
    within the contraction's bound plus [γ(t, v) Σ|term|], [v] the dtype's unit
    roundoff, as eager computation's is. A complex sum adds each part as a real
    one. A sum, product or extreme with a NaN term is NaN. Terms all [-0.] sum
    to [+0.], or to [-0.] in a scatter. Special values are eager's, and a
    variance is never negative. A product of integer codes by block scales of
    values, as [Q8_0]'s, that a device's tensor cores take multiplies each
    block's partial sum by its scale: an operand times a code, or a partial sum,
    may overflow or underflow before the scale reduces or raises it, giving NaN
    or an infinity where eager, scaling each element, gives a value, and an
    infinite scale may give an infinity where eager gives a NaN.

    {b Attention.} A compiled {!Nx.val-attention} on a GPU folds each query row
    over its keys in tiles, with a running maximum, sum and accumulator, and on
    a host computes the row's [lse] and then [o] by contractions and maps of the
    pair loop, which store its scores: a dense call whose mask hides keys by
    their positions alone, as a causal one, in blocks of query rows, each over
    the keys its rows may see; so its results
    hold {!Nx.val-attention}'s bound with [ε] the bound of a compiled
    {!Nx.logsumexp} of [tk] terms above; a pair its [keep] drops counts in the
    row's sum and weighs [0] in the value product. On a tensor core, float16 and
    bfloat16 weights are rounded once to [v]'s dtype for the value product, as
    {!Nx.val-attention} allows. On one GPU, a paged call's [o] and [lse] have
    the bits of a dense call's whose keys and values are the pool entries its
    table names and whose mask hides the keys of entries out of range, where the
    values at the keys either call hides within a row's length are finite. On a
    host the compiler orders a row's sums for the program that gathers its keys,
    so a paged call and a call whose [rows] read its table hold the bound
    alone, apart from the dense call and from the call over the table the rows
    gather. Its derivatives recompute each pair's weight from [lse] and sum
    their products by contractions and maps of the whole pair loop, each within
    its row above.
    On a GPU, for keys and values of at most a width each unit sets (below),
    [o] in the query's dtype, no float capture and no page table, reverse mode
    sums them in kernels of its own instead, on the forward's unit. On a tensor
    core (float16 and bfloat16 keys and values, a float32 accumulator) each
    weight and each score's cotangent rounds once to the operands' dtype before
    its product, which adds that dtype's unit roundoff times the product's
    magnitude, and for float16 at most [2{^-25}] times the other factor's for a
    value below [2{^-14}]. On an FFMA micro-tile (float32 and float64, and a
    16-bit query that no tensor core takes) they stay in the accumulator, and
    each sum adds its terms in a fixed order. There, past 64 dimensions of keys
    or values, a call whose dimensions are multiples of 4, of at least 256 keys
    and at least 256 query rows over the heads that share a key head, and whose
    weights, rows by keys over every lead index and head in the accumulator,
    hold at most 2 GiB takes the contractions instead. Past 160 dimensions
    there, and on a tensor core where a sum takes more than four blocks of
    columns, past 352 on CUDA, the contractions compute it, and store the
    weights. A NaN or an infinity in a value at a key hidden from a row within
    its length may make that row's [o] a NaN, where nx.cpu's eager result is
    finite: a GPU skips only a tile of keys that the mask hides from every row a
    workgroup computes, and the contractions take every key; the derivatives
    make it one.

    {b Matrices.} On this process's host and its software devices a routine is
    nx's own, at every dtype it takes: its results have eager computation's bits
    and {!Nx_cpu}'s bounds, and a call for which memory runs out raises
    [Out_of_memory] as its checks raise. On any other device, a GPU or another
    machine's, a routine computes each matrix of a [float32] or [float64]
    operand, of [m] rows, [n] columns and [k = min m n], to first order in [u]
    barring overflow and underflow. [|·|] is elementwise and [‖·‖_F] the
    Frobenius norm. [a] is the matrix read, symmetric from its triangle for
    {!Nx.cholesky}, {!Nx.eigh} and {!Nx.eigvalsh}, and for
    {!Nx.solve_triangular} the triangle, transposed under [adjoint], unit on
    its diagonal under [unit_diagonal]. [P] is {!Nx.lu}'s permutation, its
    rule applied to the computed columns. For [b]
    the dtype's bits of precision, [R] is the rounds of rotations: [S] sweeps of
    [k - 1] rounds for an even [k] or [k] for an odd one, and [0] for [k < 2],
    where
    [S = ⌈b ⌈log₂ k⌉ / 10⌉] for {!Nx.eigh} and
    [S = ⌈b (⌈log₂ k⌉ + 1) / 10⌉] for {!Nx.svd}:

    {v
      Nx.cholesky          L Lᵀ = a + Δ, |Δ| <= γ(n + 1) |L| |Lᵀ|
      Nx.lu                L U = P a + Δ, |Δ| <= γ(k) |L| |U|
      Nx.solve_triangular  |a x - b| <= γ(n) |a| |x| for each column
      Nx.qr                ‖a_j - q r_j‖₂ <= g ‖a_j‖₂ for each column,
                           each element of qᵀ q - I at most g,
                           g = γ(k (2m + 10))
      Nx.eigh              each eigenvalue within γ(16 (R + n)) ‖a‖_F,
                           ‖a - v diag w vᵀ‖_F <= g ‖a‖_F,
                           ‖vᵀ v - I‖_F <= g,
                           g = γ(16 (R + n) (1 + √n))
      Nx.svd               ‖a - u diag s vh‖_F <= g ‖a‖_F,
                           ‖uᵀ u - I‖_F <= g, ‖vh vhᵀ - I‖_F <= g,
                           each singular value within 3 g ‖a‖_F,
                           g = γ(8 k (p (p + 6) + 8 R)), p = max m n
    v}

    {!Nx.eigvalsh}'s and {!Nx.svdvals}' values have {!Nx.eigh}'s and
    {!Nx.svd}'s bounds on each value. {!Nx.svd}'s bound is over [u]'s first
    [k] columns and [vh]'s first [k] rows, and is vacuous from [k = p = 68]
    at [float32] and [k = p = 82313] at [float64], and at a smaller [k] where
    [p > k]. {!Nx.cholesky}'s [Upper]
    factor is the transpose of [Lower]'s, bit for bit, and {!Nx.qr}'s [r] has a
    diagonal of either sign. A matrix that holds NaN or an infinity, or whose
    iteration does not converge, makes only its own results NaN.

    {b Fourier transforms.} A transform [ŷ] of [N] points in all, before
    [norm]'s scaling, which rounds once more, has [‖ŷ - y‖₂ <= ε u √N ‖x‖₂] for
    the exact transform [y] and the operand's norm [‖x‖₂], [√2] times that for
    {!Nx.irfft} and {!Nx.hfft}. [ε] is the sum over [axes] of [e(n)] for an axis
    of [n] points:

    {v
      e(n) = Σ c(p) + 15 (r - 1)   over n's r prime factors p, repeated
      c(2) = 1
      c(p) = (2p + 15) √p          for 2 < p <= 250
      c(p) = (2 e(m) + 18) m / √p + (e(m) + 12) √m + 15   for p > 250
    v}

    where [m] is the least power of two at least [2p - 2], so
    [e(m) = 16 log₂ m - 15]. A NaN or infinite point makes the results it enters
    NaN. *)

(** {2:derived Transformations of compiled calls}

    Under {!jvp}, {!vmap} and reverse mode, a call is a call of a program
    derived from its key's program. Under {!jvp} it is that program's
    derivative, and under {!vmap} its map. Under reverse mode it is the part
    that reads no tangent, which computes at the call and returns the values the
    rest reads; the backward pass transposes the rest, linear in the tangents,
    into one more program. The rest reads an argument without a tangent, or a
    value [f] captures, as it is, uncopied, unless the call has a donated
    argument. The part computed at the call consumes it and then returns each
    value the rest reads. Each derived program compiles as the key's does. A
    {e derivation} is a value: its kind, which arguments have a tangent or
    lanes, which are donated under reverse mode, their dtypes, shapes and
    placements, the number of lanes of each map the program reads, and the name
    of the map it is derived under where it reads that name. A call keeps one
    program per derivation of its key's, so two calls share a derived program
    only when their derivations are equal, and [f] runs once per key, whatever
    is derived from it.

    Inside an enclosing [jit], a call is inlined: its program's operations, or
    its derived program's, are staged there. Inside a {!scan}'s or an
    {!iterate}'s step, a {!val-remat}'s function or a custom rule, the call stays a
    compiled call of its own, which computes the bits it computes outside the
    construct. *)

(** {2:rules Loops and rules}

    A {!scan} or an {!iterate} compiles as one loop of the program, its step
    compiled once whatever its number of steps: each step reads its row, writes
    its outputs' row, and updates the carry in its own storage. A carry whose
    next value is a scatter ({!Nx.scatter}, or {!Nx.set} by positions) into the
    carry itself as the step received it, or a run of scatters, each into the
    result of the one before, a reshape of either but no other view of it
    included, is updated there with the scatters' updates alone, whatever its
    number of rows, where its dtype has 8 bits or more and no scatter is an
    [Add] of a float narrower than 32 bits. Updates that read the carry, as a
    heap's or a partition's do, or a carry whose next value reads this one, are
    computed into storage of their own before the scatter writes. A step that
    reads such a carry's old value after work that needs its new one reads a
    copy of the whole carry. Otherwise each step writes the whole carry. A carry
    or an output takes storage, and the step work for it, only where it is read:
    by the program, the stop, a check, an addition to a
    {{!section-totals}total}, or another carry or output that is read. A nested
    {!iterate}'s stop and a {!switch}'s index are checks. A step reads its rows,
    however far apart they lie, and the other values it reads from the program,
    as a {!switch}'s branch and a {!val-remat}'s backward pass do, where the
    program holds them, moved or not: an argument, a capture, a value it stores
    for several readers, or another loop's result, at the narrower type where it
    widens a narrower one ({!section-compiled}). It reads any other value from
    storage of its own, which the program computes once. Of its own work, what
    no step changes is computed once, before the loop, but for a cast to a type
    that holds each of its operand's values in more bytes, which the step
    computes where it reads the operand. A check in a step fails as the call's
    check does ({!section-checks}), with the first failure of the first step
    that fails, as the steps written out would, and an {!iterate} stops at the
    first failure. A map's {!iterate} whose lanes stop apart runs while any lane
    runs on, a lane that has stopped {{!section-maps}held}. The work computed
    before the loop is stored once along each axis an expansion
    ({!Nx.broadcast_to}) adds, followed through elementwise operations,
    transposes and reshapes that add or drop axes of one element: a step over a
    row broadcast [k] times, or a held lane's copy of it, holds storage of the
    row's size. Under reverse mode or {!linearize} an {!iterate} stacks what its
    steps keep in room for [max] steps, rows past the steps taken zeros, and its
    derivative is a loop over the steps taken. Under reverse mode that loop runs
    from the last step, reading and writing its rows through copies in reverse
    order. A {!switch} compiles as one loop per branch of at most one trip,
    which runs where the index names its branch, so a branch not taken computes
    nothing, each loop updating the results in the storage of the one before.
    Its index, and each branch's flag, is one value on one device: the host
    reads each flag before that branch's loop, so that the call waits there for
    the work the flag depends on, a blocking read per branch per call. Over
    several devices the index is the copy on the program's device, its first
    argument's, the element copied there where it lies whole on another. A
    {!val-remat}, a {!custom_jvp}, a {!custom_vjp} and a {!custom_transpose}
    compile as their function's operations, the program's own. So does a
    {!root}'s solve, and its derivative compiles as its linear solve's
    operations, each application of the operator compiled as the residual's
    derivative, or in reverse mode its transpose. *)

(** {2:emissions Emissions}

    A call offers its function's emissions ({!Probe}) once it returns. A
    compiled program returns them as more results: those its function makes, and
    those of a {!scan}'s step, a call, a {!val-remat} and a custom rule inside it, a
    scan's stacked over its rows. A program whose emissions lie in another
    construct, or that both emits and checks on the host, is evaluated, so that
    a failing check keeps the offers made before it. Off the host the call's
    check raises at a later wait, so the call offers every emission: as eagerly
    for a check of {!Nx.check} or a sampler, while an {!iterate} or a {!switch}
    that fails eagerly raises at the call, before the emissions after it. *)

(** {2:evaluated Evaluated programs}

    An {e evaluated} program runs as its operations evaluated by nx, giving
    eager's values. A program whose values lie on one device has that {e
    device}: the one its first argument, or else its first result, lies whole
    on. The compiler declines, and so evaluates, a program that holds:
    - a map's {!lanes} or {!lane_index}, which a call inside the map never
      runs: it runs the program derived for the map ({!section-derived}),
      which answers them;
    - an emission {!section-emissions} names as evaluated;
    - the tangents of a {!custom_vjp}'s results, which a {!jvp} of it makes and
      which then raise as eagerly;
    - an operation the compiler does not lower, as {!Nx.prod} of a complex
      array;
    - a kernel its device cannot compute ({!Tolk.Renderer.Uncomputable}): one of
      values in a data type the device's kernels lack
      ({!Tolk.Decomp_dtype.computes}), as float64 and complex128 on Metal, or
      one on a host or software device, such as an operation computed there or a
      copy into a result's memory, where rig links no host code
      ({!Rig.Image.links}), as on ppc64le, or whose processor lacks instructions
      the device's kernels use, as an x86-64 one below x86-64-v3, unless
      {!Tolk.Setting.machine_code} names Clang;
    - a check whose flags lie on another set than the program's first argument,
      or else its first result, which raises at a wait on that set;
    - operations but no value, or an argument or a result with an element on a
      device other than the program's device. A result the function returns
      without computing it, a constant with an element that lies whole on
      another device, its elements in C order from a byte boundary, is no such
      result: each call copies it into fresh memory of its own device.

    Over several devices a program's {!Nx.check}s, additions to a {!Total},
    {!switch}es, {!val-remat}s, custom rules and calls compile, each as on one
    device, over its values' pieces. It declines a program that holds another
    construct than {!detach}, a {!scan} or an {!iterate}; a scan over rows cut
    along axis 0, an iterate that stacks its steps, an iterate inside a {!vmap}
    whose lanes' stops lie in pieces on several devices, a loop whose step gives
    a carry another placement, and a switch whose branches give their results
    other placements, as a map's untaken lanes do; a check inside a loop's step,
    an iterate's stop or a switch's branch; and an addition inside a loop's
    step, a branch or a function a construct runs, or at another placement than
    its {!Total}'s running value. An emission compiles as on one device
    ({!section-emissions}). It also declines a program with a value on a device
    that computes nothing ({!Rig.computes}). A program whose values a host
    without linked code only holds or views, its kernels on others, compiles. On
    a set without kernels ({!Nx.val-devices}), and on every set where the
    variable [RUNE_JIT_EVALUATE] holds [0] when rune is initialised, nothing
    evaluates a declined program: it raises [Invalid_argument] at the call,
    naming what the compiler declines, as does each part of a program split
    around a callback that the compiler declines. The compiler declines nothing
    else: one that fails on a program it takes, as one whose library or program
    is missing, that rejects its source or that ends before answering, raises
    its failure at the call that compiles, [Failure] or
    {!Tolk.Renderer.Compiler.Compile_error} naming that compiler, on every set,
    as does any other failure to compile. {!Tolk_engine.compiles} tells
    beforehand whether a device's compiler runs on this machine. An evaluated
    call's results are fresh, as a compiled call's are, and a call with donated
    arguments consumes them. It holds each value of the program from the
    operation that makes it until the last that reads it, as the function
    applied eagerly lets each go. With donated arguments, it gives each of them
    whose memory no other argument shares, and in a program of operations alone
    each value one of its operations made, to the operation that reads it last
    as {!Nx.donate} of it, where that operation reads it once and no other value
    is it, so that its result may take that memory as nx's donation allows
    ({!Nx.section-moving}). As a compiled call's, a donated argument's memory
    goes to one result at most, the first that took it, and any other result
    over it is a copy.

    A declined program that runs a {!callback} is {e split} around it. Each
    maximal {e stretch} of its operations that runs no callback and adds to no
    total is a compiled call of its own, compiled once per variant as a program
    is, which computes as a compiled call does ({!section-numerics}). The
    callbacks and additions between the stretches are evaluated. A loop, a
    switch, a {!val-remat} or a custom rule whose function runs a callback is
    evaluated, its step, branch or function split alike. A result that no
    stretch computes, that repeats an earlier result or that a callback receives
    passes through one more compiled call, which returns it in fresh memory.
    Each compiled call costs a dispatch, a loop holding a callback runs step by
    step, and a switch holding one reads its index on the host. A linear solve
    of a {!root} that runs a callback is not split: the compiler declines it
    whole. Such a solve, or a stretch the compiler declines, raises where
    nothing evaluates a declined program and is evaluated elsewhere, and on a
    set without kernels a call with donated arguments and a loop holding a
    callback whose outputs it stacks raise too, since nx stacks the rows. With
    [RUNE_JIT_EVALUATE=0], a call that returns ran compiled, but for what a
    split evaluates.

    {b Fully sharded training.} Rajbhandari et al., "ZeRO: Memory Optimizations
    Toward Training Trillion Parameter Models" (SC 2020, §5), partition the
    parameters [P], gradients [G] and optimiser state [O] over [n] devices,
    gather each layer's parameters where it runs, reduce each gradient onto the
    device that updates it and update in place. Written with placement, the
    three cut along axis 0 and each layer's weights placed whole on every device
    inside its calls, one call forward, one backward by {!vjp} and one update
    per layer, its state donated ({!Nx.donate}), each call of such a step
    compiles over the devices, its forward and backward calls gathering a cut
    argument. A gathered value is an assembly, storage of its own, each piece
    freed by its last reader ({!section-compiled}); a call reduces each
    gradient's partial sums in pieces of at most [C = 256] KiB, as nx does
    ({!Nx.section-closing}); and the update writes each piece of its results
    over the piece of the state it is donated on that device
    ({!section-donation}), with the bits it gives undonated. Adam's update,
    written elementwise, so holds beside the state at most one temporary of
    a share. For layers [relu (h w)] of [L] bytes of weights, a step so
    holds on each device at most [(P + G + O) / n], its share of the
    activations it keeps and of the cotangent it carries back, and what
    closing a layer's gradient holds, its partial sum, its share and a
    piece: [(1 + 1 / n) (L + min (L, C))], under two layers where [L] holds
    [C (n + 1) / (n - 1)] or more. Each call allocates the storage of each
    value it assembles afresh. *)

(** {2:inspect Inspecting a trace} *)

type program
(** The type for traced programs. *)

val program :
  ('a, 'd) Nx.Ptree.t -> ('b, 'd) Nx.Ptree.t -> ('a -> 'b) -> 'a -> program
(** [program a b f x] is the program that {!val-jit} traces of [f], a function of
    structure [a] to structure [b], at a call over [x], without compiling or
    computing it: [f] runs once, over stand-ins of [x]'s arrays in C order. The
    program holds what [f] stages, from {!jvp}, a {!scan}'s step or another
    construct, every construct with the programs it carries. [program] is for
    reading what a function computes.

    Raises what {!val-jit} raises at a call that traces. *)

val pp_program : Format.formatter -> program -> unit
(** [pp_program] formats a program: the dtype, shape and placement of each
    constant it reads, its parameters, each equation with its results' dtypes,
    shapes and placements and its operands, a construct with the programs it
    carries indented, and its outputs. The top program's variables are numbered
    as traced, and each carried program's follow its parent's, so a function
    prints alike at every trace. *)

val eval_shape :
  ('a, 'd) Nx.Ptree.t -> ('b, 'd) Nx.Ptree.t -> ('a -> 'b) -> 'a -> 'b
(** [eval_shape a b f x] is [f x]'s structure with each array a stand-in of its
    dtype, shape and placement, as {!val-jit} traces it, computing nothing:
    {!Nx.shape}, {!Nx.val-dtype} and {!Nx.placement} work on it, and an
    operation on it or a read raises [Invalid_argument]. An array [f] captured
    and returns unchanged is that array. A stand-in is an argument for
    [eval_shape], {!val-program}, {!footprint}, {!linear_transpose},
    {!check_transpose} and {!callback}'s [like], which read their arguments'
    dtypes, shapes and placements alone, and for no other entry point
    ({!section-errors}). A stand-in that {!linear_transpose}'s function returns
    is a term that does not depend on the argument.

    Raises what {!val-jit} raises at a call that traces. *)

val footprint :
  ('a -> 'b, 'd) Nx.Ptree.fn -> ('a -> 'b) -> 'a -> (Rig.t * int) list
(** [footprint s f x] is, for each device the program of [jit s f] at [x]
    computes on and the host, the bytes the first call of [jit s f] over [x]
    allocates there, each allocation as its device counts it
    ({!Rig.allocation}): the storage its program makes, in which values whose
    lives do not overlap share bytes ({!section-compiled}), the words a program
    keeps for its loops' trips, the copies of constants of other devices it
    reads, and its results, a result that takes a donated argument's memory
    counting none. A donated argument that the call copies ({!section-donation})
    counts its copy, which holds the result. The count is for the arguments'
    memory as it stands when [footprint] is asked. [s] has one argument, a
    structure that may hold several arrays. [footprint] traces [f] as {!val-jit}
    does at [x]'s key, lowers the variant a call over [x] links, each argument's
    buffer taken to start on 16 bytes, and schedules and compiles it as that
    call would, from tolk's caches where they hold it; it links nothing, runs
    nothing, consumes no argument, leaves each argument's memory unshared and
    keeps no program. [x] may hold stand-ins of {!eval_shape}, read in C order.
    A stand-in has no memory and {!Nx.donate} of one is a stand-in, so it counts
    as an argument the caller keeps, and [footprint] over stand-ins, donated or
    not, is that of the call with those arguments undonated. Its lowering copies
    a constant of another device that the program reads there, as a first call
    does.

    On one device, the first call holds the storage from then on; over several,
    each call makes it, and it returns to the device once the call's work is
    done, so a device whose budget is what it holds plus its footprint runs the
    call. A donated argument that the call lends to no result is freed by it
    ({!section-donation}), so a budget check counts its memory once, as the
    argument's. The memory of one the call copies stays with what else reads it,
    and returns to its device where nothing does. A loaded image's code is not
    counted.

    Raises [Invalid_argument] if [s] has no argument or more than one, or
    where the compiler declines the program ({!section-evaluated}), and what
    {!val-jit} raises at a call that traces. *)

(** {1:one Functions of one array} *)

val jvp' :
  (('v, 's, 'd) Nx.t -> ('w, 'r, 'd) Nx.t) ->
  ('v, 's, 'd) Nx.t ->
  ('v, 's, 'd) Nx.t ->
  ('w, 'r, 'd) Nx.t * ('w, 'r, 'd) Nx.t
(** [jvp' f x t] is {!jvp} of one array. It raises as {!jvp} does. *)

val jacfwd' :
  (('v, 's, 'd) Nx.t -> ('w, 'r, 'd) Nx.t) ->
  ('v, 's, 'd) Nx.t ->
  ('w, 'r, 'd) Nx.t
(** [jacfwd' f x] is the Jacobian of [f] at [x], of shape
    [shape (f x) @ shape x] and [f x]'s dtype: its column [k] is the tangent of
    [f] along element [k] of [x] in C order. Every column is computed in one
    forward pass, a {!vmap} of {!jvp'} over the elements' unit tangents.

    Raises [Invalid_argument] as {!jvp'} does. *)

val grad' :
  (('v, 's, 'd) Nx.t -> ('w, 'r, 'd) Nx.t) ->
  ('v, 's, 'd) Nx.t ->
  ('v, 's, 'd) Nx.t
(** [grad' f x] is {!grad} of one array. It raises as {!grad} does. *)

val value_and_grad' :
  (('v, 's, 'd) Nx.t -> ('w, 'r, 'd) Nx.t) ->
  ('v, 's, 'd) Nx.t ->
  ('w, 'r, 'd) Nx.t * ('v, 's, 'd) Nx.t
(** [value_and_grad' f x] is {!value_and_grad} of one array. *)

val vjp' :
  (('v, 's, 'd) Nx.t -> ('w, 'r, 'd) Nx.t) ->
  ('v, 's, 'd) Nx.t ->
  ('w, 'r, 'd) Nx.t * (('w, 'r, 'd) Nx.t -> ('v, 's, 'd) Nx.t)
(** [vjp' f x] is {!vjp} of one array. *)

val jacrev' :
  (('v, 's, 'd) Nx.t -> ('w, 'r, 'd) Nx.t) ->
  ('v, 's, 'd) Nx.t ->
  ('v, 's, 'd) Nx.t
(** [jacrev' f x] is the Jacobian of [f] at [x], of shape
    [shape (f x) @ shape x] and [x]'s dtype: its row [k] is the pullback of
    element [k] of the result in C order. Every row is computed in one backward
    pass, a {!vmap} of {!vjp'}'s pullback over the elements' unit cotangents.
    For a complex-differentiable [f] it is the complex derivative, as {!jacfwd'}
    computes it.

    Raises [Invalid_argument] as {!vjp'} does, and if [x] is real and [f x]
    complex, whose Jacobian [x]'s dtype cannot hold. *)

val scan' :
  (('a, 'b, 'd) Nx.t ->
  ('c, 'e, 'd) Nx.t ->
  ('a, 'b, 'd) Nx.t * ('g, 'h, 'd) Nx.t) ->
  init:('a, 'b, 'd) Nx.t ->
  ('c, 'e, 'd) Nx.t ->
  ('a, 'b, 'd) Nx.t * ('g, 'h, 'd) Nx.t
(** [scan' f ~init xs] is {!scan} of one array each for the carry, the rows and
    the outputs. *)

val cond' :
  'd Nx.bool_t ->
  (unit -> ('v, 's, 'd) Nx.t) ->
  (unit -> ('v, 's, 'd) Nx.t) ->
  ('v, 's, 'd) Nx.t
(** [cond' p t f] is {!cond} over one array. *)

val iterate' :
  max:int ->
  until:(('v, 's, 'd) Nx.t -> 'd Nx.bool_t) ->
  (('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t) ->
  ('v, 's, 'd) Nx.t ->
  ('v, 's, 'd) Nx.t
(** [iterate' ~max ~until f x] is {!iterate} of one array. *)

val vmap' :
  ?axis:axis ->
  (('v, 's, 'd) Nx.t -> ('w, 'r, 'd) Nx.t) ->
  ('v, 's, 'd) Nx.t ->
  ('w, 'r, 'd) Nx.t
(** [vmap' ?axis f x] is {!vmap} of a function of one array. *)

val jit' :
  ?beam:int ->
  ?parallel:int ->
  (('v, 's, 'd) Nx.t -> ('w, 'r, 'd) Nx.t) ->
  ('v, 's, 'd) Nx.t ->
  ('w, 'r, 'd) Nx.t
(** [jit' ~beam ~parallel f] is {!val-jit} of a function of one array. *)

(**/**)

(** The lowering to tolk, for its suites. *)

module Lower = Lower
module Lower_arith = Lower_arith
module Lower_real = Lower_real

module Loop : sig
  val cut :
    ?hoist:bool ->
    own:unit Tolk.Ops.Tbl.t ->
    (unit -> int) ->
    (int * Tolk.Ops.t) list ref ->
    Tolk.Ops.t ->
    Tolk.Ops.t
  (** [cut] is the cut of a loop's body into the parts computed once before
      the loop and the rest, for its suites. *)
end

val attention_tile : Tolk.Tc.t -> wide:bool -> int
(** [attention_tile tc ~wide] is the keys or rows a tile of attention's
    derivative kernels holds on the tensor core [tc], for the suites. *)

val attention_tiles :
  Tolk.Renderer.t ->
  Nx.Dtype.any ->
  q:int array ->
  k:int array ->
  dv:int ->
  (int * int) option
(** [attention_tiles r dt ~q ~k ~dv] is the keys a tile of a compiled
    {!Nx.val-attention} holds on [r]'s tensor core and the runs each row's
    keys split into, for dense queries and keys of [dt] shaped [q] and [k]
    and values of [dv] columns, accumulated in float32; [None] where it takes
    no core, for the suites. *)

val attention_linear :
  device:Tolk.Ops.device ->
  renderer:Tolk.Renderer.t ->
  transposed:bool ->
  ('v 's 'd. ('v, 's, 'd) Nx.t -> Tolk.Ops.t) ->
  'r Nx.Prim.t ->
  Tolk.Ops.t array option
(** [attention_linear ~device ~renderer ~transposed node op] is the nodes that
    an [Nx.attention]'s compiled derivative computes on [renderer]'s kernels of
    attention's own, at the call's results, each operand [x] read from
    [node x]: where [transposed], the gradient's cotangents of its query, keys
    and values at cotangents of ones, else the jvp's tangents of its [o] and
    [lse] at tangents of ones; [None] where it takes the derivative's default.
    So that the suites render those kernels without a device. *)

val derivations : unit -> int
(** [derivations ()] is the number of programs that transformations of compiled
    calls derived on the calling domain, for the suites. *)

val evaluations : unit -> int
(** [evaluations ()] is the number of compiled calls on the calling domain that
    ran their program evaluated by nx or split around a callback
    ({!section-evaluated}), the compiler having declined it, for the suites. *)

val evaluating : bool Tolk.Setting.t
(** [evaluating] is whether a declined program is evaluated, from
    [RUNE_JIT_EVALUATE] ({!section-evaluated}), for the suites. *)

val variants : unit -> int
(** [variants ()] is the number of compiled variants that calls on the calling
    domain lowered and linked, or that the compiler declined, for the suites. A
    compiled program makes one variant per layout, phase and donation of its
    arguments and value of tolk's settings and its [DEBUG]. *)

val lowerings : unit -> int
(** [lowerings ()] is the number of times compiled programs were lowered to
    tolk's graphs on the calling domain, for the suites. A compiled program is
    lowered once to find whether the compiler declines it, and once more for
    each variant other than the one that lowering was made at: its first call's
    layouts and donation, each buffer taken to start on 16 bytes, for a program
    on one device, and C-contiguous pieces at phase [0] that none donates for a
    program split over several. *)

(**/**)
