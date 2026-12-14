(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** A pendulum to swing up, as Gymnasium's Pendulum-v1.

    A pendulum hangs from a pivot, its angle [0] upright. Each step applies
    a torque for 0.05 s, and the speed is clipped to [\[-8, 8\]]. The torque
    alone cannot lift the pendulum from below, so a policy swings it up,
    then holds it.

    {b Actions.} A float32 torque of shape [[1]], which acts clipped to
    [\[-2, 2\]] ({!max_torque}).

    {b Observation.} [[cos θ; sin θ; θ̇]], float32 [[3]], where θ is the angle
    and θ̇ the speed.

    {b Reward.} [-(θ² + 0.1 θ̇² + 0.001 u²)] of the state before the step,
    where θ is the angle wrapped to [\[-π, π)] and [u] the clipped torque.
    It is [0] at best and about [-16.3] at worst.

    {b Initial state.} The angle drawn uniformly from [\[-π, π)], and the
    speed from [\[-1, 1)].

    {b Termination.} Never. Gymnasium's limit is
    [Fehu.Lane.start ~limit:200]. *)

type 'd state = {
  angle : 'd Nx.float32_t;
      (** In radians from upright. It accumulates as the pendulum turns,
          and the observation and the reward wrap it. *)
  speed : 'd Nx.float32_t;  (** In radians per second, in \[[-8], [8]\]. *)
}
(** The type for states, each part rank 0. *)

val walk_state :
  ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> 'd state -> 'e state
(** [walk_state] walks a state, in field order. *)

val max_torque : float
(** [max_torque] is [2.], the largest torque that acts. A torque beyond
    [±2] acts as [±2]. *)

val env : ('d state, 'd Nx.float32_t, 'd Nx.float32_t, 'd) Fehu.Env.t
(** [env] is the environment. Its step raises [Invalid_argument] on an
    action not of shape [[1]], and fails an {!Nx.check} on a NaN or infinite
    one. *)
