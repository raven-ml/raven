(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Three control tasks and two small walks, written as fehu environments.

    Each module is one environment ({!Fehu.Env}). It exports its state type
    and [walk_state], its action domain, and [env]. A discrete task's
    domain is [actions], the number of its actions, and {!Pendulum}'s is
    [max_torque]. No task here ends after a fixed time, and a program that
    bounds an episode's length gives a limit to [Fehu.Lane.start]. Each
    module's preamble gives, in this order, the task's Actions, Observation,
    Reward, Initial state and Termination. *)

module Cart_pole = Cart_pole
module Mountain_car = Mountain_car
module Grid_world = Grid_world
module Random_walk = Random_walk
module Pendulum = Pendulum
