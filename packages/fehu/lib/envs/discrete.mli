(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Discrete action domains. *)

val check : env:string -> actions:int -> 'd Nx.int64_t -> unit
(** [check ~env ~actions a] fails an {!Nx.check} with [Invalid_argument],
    whose message begins ["Fehu_envs." ^ env], if an element of [a] is
    outside [\[0, actions)]. *)
