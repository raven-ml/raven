(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** gpt-oss serving many requests at once through {!Kaun_engine}.

    A {e server} holds the model's state, an engine that keeps its books, and
    the programs that run the engine's calls. A {e job} is one request: the
    tokens it starts from, its scope, its seed and temperature, and the
    functions that take each token chosen for it and its end. {!serve} admits
    the jobs a caller hands over, plans a call over the live ones, runs it and
    gives each job its token, until no job is live and none arrives.

    A call's programs are compiled one block at a time, as {!Layer_loop}'s are:
    a program sets the call's cells in the tables through {!Kaun_engine.apply}
    and makes the index, a program per store runs a block, and a program chooses
    each lane's token. {!make} compiles every program for every shape before it
    returns.

    A lane's token is the most likely one at temperature [0], and otherwise a
    draw from the logits divided by the temperature, its noise from the job's
    seed and the token's position: a draw is the same whatever call feeds it. A
    server is not safe to share between domains. *)

type t
(** The type for servers. *)

val make :
  cut:(Gpt_oss.role -> axis:int -> 'd Nx.Placement.t) ->
  at:'d Nx.Placement.t ->
  memory:int ->
  rows:int ->
  width:int ->
  shapes:Kaun_engine.shape list ->
  'd Gpt_oss.config ->
  ((float, 'b, 'd) Nx.t, 'd) Gpt_oss.params ->
  (float, 'b) Nx.dtype ->
  t
(** [make ~cut ~at ~memory ~rows ~width ~shapes cfg p dt] is a server of the
    model [p], at dtype [dt], whose state's pools take [memory] bytes,
    {!Kaun_engine.sizes} splitting them among its stores, for [rows] sequences
    of up to [width] tokens, in calls of [shapes]. The pools lie where
    {!Gpt_oss.state}'s room places them with [cut], and the calls' inputs at
    [at]. [cfg] is placed where [p] is ({!Gpt_oss.place_config}).

    Raises [Invalid_argument] as {!Kaun_engine.sizes} and {!Kaun_engine.make}
    do. *)

val counts : t -> Kaun_engine.counts
(** [counts t] is [t]'s engine's counts ({!Kaun_engine.counts}). They include
    the calls of no sequence that {!make} runs to compile each shape. *)

val context : t -> int
(** [context t] is the longest sequence [t] holds ({!Kaun_engine.context}). *)

(** {1:serving Serving} *)

type choice = {
  token : int;  (** The token chosen. *)
  best : float;  (** The largest logit. *)
  second : float;
      (** The largest logit once the first position holding [best] is set aside.
      *)
}
(** The type for a lane's choice. The logits are at float32. *)

(** The type for why a job ended. *)
type ending =
  | Ended  (** Its [chosen] returned [false]. *)
  | Length  (** Its tokens reached {!Kaun_engine.context}. *)
  | Busy  (** Every row was taken when it arrived. *)
  | Refused  (** Its temperature was negative or NaN. *)
  | Cancelled  (** Its [cancel] was set. *)
  | Bad_logits  (** Its logits had no finite largest. *)
  | Failed  (** Three calls in a row raised. *)

type job = {
  scope : string;
      (** Jobs of one scope share entries by prefix ({!Kaun_engine.admit}). *)
  seed : int;
  temperature : float;
      (** At least [0.]; [0.] chooses the most likely token. *)
  cancel : bool Atomic.t;  (** Read before each call. *)
  chosen : choice -> bool;
      (** Given each token chosen; [false] ends the job, and its token is the
          last. *)
  close : ending -> unit;  (** Called once, at the job's end. *)
}
(** The type for jobs. *)

val serve : t -> take:(block:bool -> (int array * job) list) -> unit
(** [serve t ~take] runs jobs until no job is live and [take ~block:true] gives
    none. Before each call it admits the jobs [take] gives, each with the tokens
    it starts from, in order; [take] is called with [~block:true] when nothing
    is due, and may wait for a job then. It then closes the cancelled jobs, and
    runs the call {!Kaun_engine.plan} makes over the live jobs in order of
    arrival. A lane ending at its sequence's last token gives its job the token
    chosen, and the token is pushed unless the job ends.

    A call that raises is undone ({!Kaun_engine.abandon}) and the state kept; a
    second in a row resets the engine and makes a fresh state, so every live job
    is fed again; a third closes every live job with [Failed]. Each exception is
    printed on standard error. *)
