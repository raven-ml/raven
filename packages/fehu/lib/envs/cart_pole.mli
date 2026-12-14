(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Cart-pole balancing, as Gymnasium's CartPole-v1.

    A pole is hinged to a cart on a track. Each step pushes the cart left
    or right with a fixed force and advances the cart and the pole by
    0.02 s, and the pole falls unless the pushes keep it upright.

    {b Actions.} [0] pushes the cart left and [1] right ({!actions}).

    {b Observation.} [[x; dx; th; dth]], float32 [[4]], the state's parts in
    order.

    {b Reward.} [1] on every step, the terminal one included.

    {b Initial state.} Each part drawn uniformly from [\[-0.05, 0.05)].

    {b Termination.} When the cart leaves [\[-2.4, 2.4\]] or the pole tilts
    more than 12 degrees from upright. Gymnasium's limit is
    [Fehu.Lane.start ~limit:500]. *)

type 'd state = {
  x : 'd Nx.float32_t;  (** The cart's position. *)
  dx : 'd Nx.float32_t;  (** Its velocity. *)
  th : 'd Nx.float32_t;  (** The pole's angle from upright, in radians. *)
  dth : 'd Nx.float32_t;  (** Its angular velocity, in radians per second. *)
}
(** The type for states, each part rank 0. *)

val walk_state :
  ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> 'd state -> 'e state
(** [walk_state] walks a state, in field order. *)

val actions : int
(** [actions] is [2], the number of actions. An action is a rank-0 int64,
    [0] or [1]. *)

val env : ('d state, 'd Nx.float32_t, 'd Nx.int64_t, 'd) Fehu.Env.t
(** [env] is the environment. Its step fails an {!Nx.check} on an action
    other than [0] or [1]. *)
