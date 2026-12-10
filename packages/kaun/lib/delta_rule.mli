(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The gated delta rule (Yang, Kautz and Hatamizadeh, 2025).

    The rule reads a sequence of tokens through a {e state}, a matrix [s] of
    shape [[| dk; dv |]], [dk] key features by [dv] value features, that holds
    values at keys, whatever the sequence's length. Each token decays the state
    by [exp g], writes at its key [k] the share [beta] of the difference between
    its value [v] and what the state holds there, then reads the state at its
    query [q]:

    {v
    u = beta (v - exp g (sᵀ k))
    s <- exp g s + k uᵀ
    o = sᵀ q
    v}

    A layer computes [g], [beta], [q], [k] and [v] from its tokens and keeps [s]
    between calls, one state for each sequence and each {e head}, where a head
    is one index of {!apply}'s leading axes. The rule has no parameters. A
    head's outputs and state have the bits of a function of the shapes and of
    that head's arguments alone: another head's, NaN and infinities included,
    change none of them ({!Nx.section-alone}).

    {b Positions.} A token's {e position} is its index in its sequence. The
    token at position [0] starts its sequence. It reads the state as zero,
    whatever the state holds, and so do the tokens after it. A token at a
    negative position is {e padding}. It changes neither the state nor another
    token's output, whatever its other arguments hold, and a sequence whose
    tokens in a call are all padding keeps its state bit for bit.

    {b Accuracy.} {!apply} computes the tokens of a call together, and its
    result is the recurrence's to rounding. Let [g] be at most [0], each key
    have a norm of at most [1] and [beta] lie in \[[0];[1]\]. Then, barring
    overflow and to first order in [ε], each output of a call of one token is
    within [(2¹⁰ + 8 dk) ε ‖q‖ m + η] of the recurrence computed exactly from
    the state given, and each output of a call of [t ≥ 2] tokens within
    [⌈t / 64⌉ (2¹³ (dk + 2⁷) ε ‖q‖ m + η)]. The terms of the bounds are:

    - [ε] is half the gap between [1] and the next value of the state's dtype,
      so [2¹⁰ ε] is [2⁻¹⁴] in float32 and [2⁻⁴³] in float64.
    - [‖q‖] is the norm of the token's query.
    - [m] is the largest Frobenius norm the head's state takes under that
      recurrence, from the state given or the sequence's last start through that
      token.
    - [η] is [(dk + 1) (1 + ‖q‖) (1 + m + ν) tiny], what underflow adds, where
      [ν] is the largest magnitude of the values [v] of the head's tokens in the
      call, padding aside, and [tiny] the dtype's least positive normal number.
      A device that flushes subnormal numbers to zero may break the bounds where
      a value the call computes is below [tiny].

    The bounds are worst cases, which need roundings that align. The second
    grows with the blocks of 64 tokens a call computes together ({!apply}),
    since each block leaves its rounding in the state for the blocks after it.
    In float32 it bounds little. At 128 key features it reaches [‖q‖ m] at 512
    tokens. The bounds are in terms of the state the tokens went through and may
    exceed an output, since a write that erases what the state held at a key
    leaves the rounding of what it held. The errors of successive calls add.
    {!apply} uses [q] and [k] as given and normalises neither. *)

val apply :
  pos:'d Nx.int64_t ->
  g:(float, 'c, 'd) Nx.t ->
  beta:(float, 'c, 'd) Nx.t ->
  (float, 'c, 'd) Nx.t ->
  (float, 'c, 'd) Nx.t ->
  (float, 'c, 'd) Nx.t ->
  (float, 'c, 'd) Nx.t ->
  (float, 'c, 'd) Nx.t * (float, 'c, 'd) Nx.t
(** [apply ~pos ~g ~beta q k v s] is [(o, s')], the rule applied from the state
    [s] to the tokens of the next-to-last axis, in order. [o] holds each token's
    output and [s'] is the state after the last token.

    [q] and [k] have shape [[| …; seq; dk |]], [v] has [[| …; seq; dv |]], [g],
    [beta] and the positions [pos] have [[| …; seq |]], and [s] has
    [[| …; dk; dv |]]. The leading axes broadcast, and [o], of shape
    [[| …; seq; dv |]], and [s'] have them all. [seq] may be [0]. A padding
    token's row of [o] is unspecified.

    A call computes its tokens in blocks of 64, or in one block when they are
    fewer. It solves a unit triangular system for each block, with one row for
    each of the block's tokens, all blocks in one solve. Each block reads the
    state once and writes it once. A call of one token solves no system: it
    reads the state at its key and at its query, and writes it once.

    Raises [Invalid_argument] if [s]'s dtype is narrower than float32 or the
    shapes do not agree. *)
