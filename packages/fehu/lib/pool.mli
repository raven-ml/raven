(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Simulators with effects, stepped together behind a handle that owns
    them.

    A {e simulator} is a task with effects that cannot be traced or mapped,
    such as a C library, a process or a level generator in OCaml. A
    {e binding} is the record a program writes for a pool's simulators, one
    simulator per lane. Its [step] advances every simulator in one call, and
    its [reset] restarts the simulators the pool masks. A {e pool} owns a
    binding and steps its simulators as lanes. It keeps the episodes'
    bookkeeping and keys as {!Lane} does ({!Lane.section-keys}) and makes
    its rows with {!Transition.v}, so a row's fields mean what a lane's
    mean, with the simulators' observations, rewards and flags in place of
    an environment's.

    Unlike the rest of fehu, a pool changes as it steps, its arrays lie on
    the host, and it must be used by one OCaml domain at a time. A program
    whose policy runs on a device places the observations and keys there
    and the actions back, and moves rows with {!Transition.walk}. A pool's
    rollout is [Nx.Ptree.stack] of its steps' rows.

    The life cycle of a pool is:
    + write a binding;
    + {!start} the pool, which calls the binding's [reset] to restart every
      simulator and owns the binding from that call on, closing it if
      [start] raises after the call;
    + read {!observation} and {!policy_keys}, let the policy choose the
      actions, and {!val-step}, which returns the rows and restarts the
      lanes that ended, as many times as the program needs;
    + {!val-close} the pool, from [Fun.protect ~finally].

    A step that raises leaves the pool {e failed}. Its simulators and its
    bookkeeping may then disagree, and it must only be closed.

    This steps a pool of a binding [b] for 100 steps of a policy [act] and
    closes it however the loop ends.
    {[
    let pool = Fehu.Pool.start ~limit:200 b (Nx.Rng.key 0)
    let () =
      Fun.protect ~finally:(fun () -> Fehu.Pool.close pool) (fun () ->
          for _ = 1 to 100 do
            let o = Fehu.Pool.observation pool in
            let a = act o (Fehu.Pool.policy_keys pool) in
            ignore (Fehu.Pool.step pool a)
          done)
    ]} *)

(** {1:bindings Bindings}

    A pool calls its binding's functions one at a time, from the OCaml
    domain using the pool, with host arrays. {!start} calls [reset] once,
    with every lane masked. Each {!val-step} calls [step] once, then, if a
    lane ended, [reset] once with the mask of the lanes that ended, those
    the limit cut included.

    A {e seed} is the int64 a pool passes [reset] for one lane's episode.
    Lane [i]'s seed for episode [e] is [(w0 lsl 32) lor w1], where [w0] and
    [w1] are the words of [Nx.Rng.fold_in] k{_0} [1] of that episode
    ({!Lane.section-keys}), each read as an unsigned 32-bit integer. A
    simulator that takes 32 bits takes [w1]. *)

type ('o, 'a) binding = {
  lanes : int;  (** The number of simulators, at least [1]. *)
  walk_observation :
    'p 'q. ('p, 'q, Nx.host, Nx.host) Nx.Ptree.Walk.cursor -> 'o -> 'o;
      (** [walk_observation] walks observations, [[lanes; …]] arrays. A
          pool selects the restarted lanes' observations part by part with
          it. *)
  reset : Nx.host Nx.bool_t -> Nx.host Nx.int64_t -> 'o;
      (** [reset mask seeds] restarts the simulator of each lane [i] where
          [mask] holds, from element [i] of [seeds], and returns the
          observations, which must be shaped as [step]'s. It must leave the
          other simulators untouched, and a pool ignores its result's rows of
          the other lanes.

          The binding must not donate [mask], which may be the row's [last]. Use
          [Nx.copy] to keep it independently of the row. *)
  step :
    'a ->
    observation:'o
    * reward:Nx.host Nx.float32_t
    * terminated:Nx.host Nx.bool_t
    * truncated:Nx.host Nx.bool_t;
      (** [step a] advances every lane's simulator by one step of its
          episode with its row of [a]. [terminated] reports a termination
          ({!Env}) and [truncated] a cut ({!Transition}). It must never
          restart a simulator, so a simulator that restarts by itself after
          an end must be bound with that mode off. [reward], [terminated]
          and [truncated] must be of shape [[lanes]], and the observation
          shaped as the previous one. *)
  close : unit -> unit;  (** [close ()] releases the simulators. *)
}
(** The type for bindings of [lanes] simulators with observations ['o] and
    actions ['a]. *)

(** {1:pools Pools}

    Every function but {!val-close} raises [Invalid_argument] naming itself
    once the pool is closed or failed. *)

type ('o, 'a) t
(** The type for pools with observations ['o] and actions ['a]. *)

val start : ?limit:int -> ('o, 'a) binding -> Nx.host Nx.Rng.key -> ('o, 'a) t
(** [start ~limit b key] restarts every simulator of [b] and is the pool,
    which owns [b] from then on. Lane [i]'s key ℓ is row [i] of
    [Nx.Rng.split_batch ~n:b.lanes key], which spends [key], and its seeds
    are those of {!section-bindings}. The step that makes an episode's row
    of length [limit] cuts it, and without [limit] only the simulators cut
    episodes.

    Raises [Invalid_argument] if [limit < 1], [b.lanes < 1] or [key] is a
    batch, before calling [b], and the program must then close [b] itself.
    If [b.reset] raises, [start] closes [b] and passes the exception on. If
    [b.reset] returns an observation array with no axis, or whose leading
    extent is not [b.lanes], [start] closes [b] and raises
    [Invalid_argument]. *)

val observation : ('o, 'a) t -> 'o
(** [observation t] is the observations the next actions are taken in,
    [[lanes; …]]. *)

val policy_keys : ('o, 'a) t -> Nx.host Nx.Rng.key
(** [policy_keys t] is the policy keys of the next step, a batch of
    [lanes], the keys {!Lane.policy_key} would give. *)

val step : ('o, 'a) t -> 'a -> ('o, 'a, Nx.host) Transition.t
(** [step t a] advances every simulator with its row of [a] and is the
    step's rows, [[lanes; …]]. A row is [last] where the binding's
    [terminated] or [truncated] holds or the limit cut the episode. It
    returns once the binding's [step], and its [reset] if a lane ended, have
    returned. When each simulator's episode is a function of its seed and
    actions, a lane's rows are a function of its key ℓ and its actions,
    whatever the number of simulators and the order in which the binding
    steps them. Beyond the binding's work, it runs {!Lane.step}'s
    bookkeeping over [[lanes]] arrays and reads on the host whether a lane
    ended. If one did, it derives the next episodes' seeds and runs one
    [Nx.where] per observation array.

    Raises [Invalid_argument] if the binding's reward, termination or
    truncation is not of shape [[lanes]], or if its [step]'s observation is
    shaped otherwise than the previous one or its [reset]'s otherwise than
    its [step]'s. Passes on what the binding raises. A raise fails [t]. *)

val close : ('o, 'a) t -> unit
(** [close t] releases the simulators with the binding's [close], once.
    Closing a closed pool does nothing. If the binding's [close] raises,
    [t] is closed all the same and [close] passes the exception on. *)
