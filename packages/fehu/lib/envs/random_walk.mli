(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** A walk on a line.

    The position moves by [-1] or [+1] each step, within \[[-10], [10]\].

    {b Actions.} [0] moves by [-1] and [1] by [+1] ({!actions}).

    {b Observation.} The position, float32 [[1]].

    {b Reward.} Minus the distance from [0] of the position the step
    reaches.

    {b Initial state.} Position [0].

    {b Termination.} When the walk reaches [-10] or [10]. *)

type 'd state = 'd Nx.float32_t
(** The type for states, the position as a rank-0 float32. *)

val walk_state :
  ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> 'd state -> 'e state
(** [walk_state] walks a state. *)

val actions : int
(** [actions] is [2], the number of actions. An action is a rank-0 int64,
    [0] or [1]. *)

val env : ('d state, 'd Nx.float32_t, 'd Nx.int64_t, 'd) Fehu.Env.t
(** [env] is the environment. Its step fails an {!Nx.check} on an action
    outside [\[0, 2)]. *)
