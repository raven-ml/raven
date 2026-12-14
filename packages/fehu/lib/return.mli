(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** λ-returns and V-trace targets, computed from rows.

    Each function takes rows [[T; …]], time first ({!Transition}), as one
    array per field, named after {!Transition.t}'s field and with its
    meaning. A program passes a rollout's rows, a ring's windows ({!Replay})
    or a dataset's columns field by field. Each function accepts any
    elements in them, and computes from the last row back.

    A row's {e value} is the program's estimate of the discounted sum of
    the rewards from that row on. A row's {e next value} is the value of its
    own [next_observation], which the program passes for every row, even
    where the following row continues the episode. A row ends its
    {e segment} where [last] holds, where [discount] is [0], or at row
    [T − 1]. A row that ends its segment where [discount] is not [0]
    {e bootstraps}, in the sense that it takes its next value in place of
    the rewards after it. So a row that a limit cut bootstraps from its own
    cut state, wherever it falls. A row reads nothing past its segment's
    end, and no next value where [discount] is [0], so a NaN there, or in a
    later episode, reaches no other row. Below, γ{_t} is [gamma] times row
    [t]'s [discount]. Each function is a scan of at most [2⌈log₂ T⌉] rounds.

    Gradients flow through every input into the results. A loss must
    therefore hold the results fixed. It passes each input it computes from
    the parameters, such as [next_value], through [Rune.detach] before the
    call, or detaches every result it uses.

    Each function raises [Invalid_argument] if its arrays' shapes differ or
    have no axis. *)

val lambda :
  gamma:float ->
  lambda:float ->
  reward:(float, 'b, 'd) Nx.t ->
  discount:(float, 'b, 'd) Nx.t ->
  last:'d Nx.bool_t ->
  next_value:(float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [lambda ~gamma ~lambda ~reward ~discount ~last ~next_value] is the
    λ-return G{_t} = r{_t} + γ{_t}((1 − λ{_t})v'{_t} + λ{_t}G{_t+1}), where
    v'{_t} is [next_value] and λ{_t} is [lambda] except [0] where the row
    ends its segment. [lambda:1.] gives the discounted return bootstrapped
    at each segment's end, and [lambda:0.] the one-step target. A return
    reads no term it weighs [0], so a NaN there reaches no row. At
    [lambda:1.] it reads [next_value] only where a row ends its segment.
    Over a {!Replay} window of [window] rows, row 0 of the [lambda:1.]
    return is the [window]-step return, which stops at a termination and
    bootstraps at a cut or at row [window − 1].

    With v{_t} the rows' values, the {e advantage} G{_t} − v{_t} is
    generalised advantage estimation, Σ{_k}(γλ){^k}δ{_t+k}, where
    δ{_t} = r{_t} + γ{_t}v'{_t} − v{_t} is the row's {e TD error}, when each
    continuing row's next value is the following row's value. Otherwise
    G{_t} − v{_t} exceeds it by Σ{_k≥1}(γλ){^k}(v{_t+k} − v'{_t+k−1}),
    summed within the segment. A policy loss that computes v{_t} from the
    parameters must detach the advantage. *)

val vtrace :
  ?rho_max:float ->
  ?c_max:float ->
  gamma:float ->
  reward:(float, 'b, 'd) Nx.t ->
  discount:(float, 'b, 'd) Nx.t ->
  last:'d Nx.bool_t ->
  value:(float, 'b, 'd) Nx.t ->
  next_value:(float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t ->
  targets:(float, 'b, 'd) Nx.t * advantages:(float, 'b, 'd) Nx.t
(** [vtrace ~gamma ~reward ~discount ~last ~value ~next_value log_ratio] is
    IMPALA's V-trace targets and policy-gradient advantages (Espeholt et
    al., {{:https://arxiv.org/abs/1802.01561}2018}, §4), where [log_ratio]
    is log π/μ of each row's action under the learner's policy π and the
    actor's μ. With ρ{_t} = min([rho_max], e{^log_ratio}) and
    c{_t} = min([c_max], e{^log_ratio}), both bounds [1.] by default:

    - δ{_t} = ρ{_t}(r{_t} + γ{_t}v'{_t} − v{_t});
    - [targets]{_t} = v{_t} + A{_t}, where A{_t} = δ{_t} + γ{_t}c{_t}A{_t+1},
      and A{_t} = δ{_t} where the row ends its segment;
    - [advantages]{_t} = ρ{_t}(r{_t} + γ{_t}u{_t} − v{_t}), where u{_t} is
      the following row's target, or v'{_t} where the row ends its segment.

    With every ratio [1] and both bounds at least [1], A{_t} is {!lambda}'s
    generalised advantage estimate at [lambda:1.], so the targets are its
    [lambda:1.] returns when each continuing row's next value is the
    following row's value.

    [advantages] depends on [log_ratio] through ρ{_t}, and on [value]. A
    policy loss that does not detach the inputs must detach [advantages]. *)
