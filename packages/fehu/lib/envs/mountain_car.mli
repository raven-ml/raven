(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** A car in a valley, as Gymnasium's MountainCar-v0.

    The car's engine is too weak to climb the right hill directly, so a
    policy swings it back and forth to gain momentum. Each step adds the
    engine's push and the slope's pull to the velocity, then the velocity
    to the position, each clipped to its range ({!type-state}). A car that
    reaches the left end stops there.

    {b Actions.} [0] accelerates the car left, [1] not at all and [2] right
    ({!actions}).

    {b Observation.} [[position; velocity]], float32 [[2]].

    {b Reward.} [-1] on every step.

    {b Initial state.} The position drawn uniformly from [\[-0.6, -0.4)],
    at rest.

    {b Termination.} When the position reaches [0.5] with a non-negative
    velocity. Gymnasium's limit is [Fehu.Lane.start ~limit:200]. *)

type 'd state = {
  position : 'd Nx.float32_t;  (** In \[[-1.2], [0.6]\]. *)
  velocity : 'd Nx.float32_t;  (** In \[[-0.07], [0.07]\]. *)
}
(** The type for states, each part rank 0. *)

val walk_state :
  ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> 'd state -> 'e state
(** [walk_state] walks a state, in field order. *)

val actions : int
(** [actions] is [3], the number of actions. An action is a rank-0 int64,
    [0], [1] or [2]. *)

val env : ('d state, 'd Nx.float32_t, 'd Nx.int64_t, 'd) Fehu.Env.t
(** [env] is the environment. Its step fails an {!Nx.check} on an action
    outside [\[0, 3)]. *)
