(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** A walk to a corner of a 5 × 5 grid.

    A cell is [row · 5 + column]. The goal is cell [24], the bottom-right
    corner, and a wall stands on cell [12], the centre. A move into the wall
    or off the grid stays put. The shortest walks to the goal take 8 steps
    and score [3].

    {b Actions.} [0] moves up, [1] down, [2] left and [3] right
    ({!actions}).

    {b Observation.} The cell, int64 rank 0, which is the state.

    {b Reward.} [-1] on each step, and [10] on the step that reaches the
    goal.

    {b Initial state.} Cell [0], the top-left corner.

    {b Termination.} When the walk reaches the goal. *)

type 'd state = 'd Nx.int64_t
(** The type for states, the cell as a rank-0 int64. *)

val walk_state :
  ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> 'd state -> 'e state
(** [walk_state] walks a state. *)

val size : int
(** [size] is [5], the grid's side. *)

val cells : int
(** [cells] is [25], the number of cells. An observation is an int64 in
    [\[0, 25)]. *)

val actions : int
(** [actions] is [4], the number of actions. An action is a rank-0 int64 in
    [\[0, 4)]. *)

val env : ('d state, 'd Nx.int64_t, 'd Nx.int64_t, 'd) Fehu.Env.t
(** [env] is the environment. Its step fails an {!Nx.check} on an action
    outside [\[0, 4)]. *)
