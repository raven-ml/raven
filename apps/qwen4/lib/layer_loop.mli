(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Qwen4 compiled one layer at a time, over the books of many sequences.

    A {e runner} holds the programs that compute {!Qwen4.cached} and the logits
    of each lane's last token, and an engine ({!Kaun_engine}) that keeps the
    books of the sequences the model's state serves: their rows, slots, shared
    prefixes and the calls that feed them. The caller admits and extends
    sequences through {!engine} and runs each call the engine plans with {!run}:

    {[
    let r = Layer_loop.make ~at ~rows:1 ~width ~batch:1 cfg p dt
    let e = Layer_loop.engine r
    let s = Result.get_ok (Kaun_engine.admit e ~scope:"" prompt)

    let rec go st =
      match Kaun_engine.plan e shapes [ s ] with
      | None -> st
      | Some c ->
          let logits, st = Layer_loop.run r st c in
          (* Choose each lane's next token from [logits] and push it. *)
          go st

    let _ = go (Layer_loop.state r)
    ]}

    A prompt longer than the largest [seq] of the shapes goes in several calls,
    its last padded on the left, so one program serves every piece.

    {b The state.} A call's state ({!type-state}) lies in two places. On the
    model's devices: the model's ({!Qwen4.State.t}) and the engine's books. On
    the host: the n-gram ids' state ({!Ngram.state}), beside books of its own
    for its slots. A call first works on the host: it sets the call's cells in
    the host's books, makes the host's index, hashes the tokens' n-grams, reads
    their rows from the table, places them on the devices in one copy and reads
    from the positions whether an attention layer chooses
    ({!Sparse_attention.selects}). Then it launches the programs and waits for
    nothing: reading the logits waits.

    {b Programs.} A program sets a call's cells in the books and makes the index
    ({!Kaun_engine.apply}, {!Kaun.Cache_index.make}) and the streams
    ({!Qwen4.streams}); one runs the n-gram layer, before layer [ple_layer]; one
    runs a layer ({!Qwen4.layer}) of each kind, with and without [select]; one
    computes the logits. A layer's program reads its layer's weights where
    {!Load.of_safetensors} placed them and the index, and is given its layer's
    state and the streams donated ({!Nx.Ptree.donate}), so it writes the state
    after the call into the memory of the one it is given. Each program compiles
    once per call shape, at the first call of that shape.

    A call's n-gram rows are one copy of [batch * seq * ple_dim] values of the
    model's dtype. A copy to a device of more than 32 MiB waits for the device's
    earlier work, which happens past [seq = 4096] at float32 for one lane of
    Qwen4's 2,048 values. *)

type ('b, 'd) t
(** The type for runners of a model at dtype ['b] on the devices ['d]. *)

type ('b, 'd) state
(** The type for the states a runner's calls go through. *)

val make :
  at:'d Nx.Placement.t ->
  rows:int ->
  width:int ->
  batch:int ->
  Config.t ->
  ((float, 'b, 'd) Nx.t, 'd) Qwen4.t ->
  (float, 'b) Nx.dtype ->
  ('b, 'd) t
(** [make ~at ~rows ~width ~batch cfg p dt] is a runner of the model [p] at
    dtype [dt] for [rows] sequences of up to [width] tokens each, fed in calls
    of up to [batch] lanes: each store of positions has a slot for each column
    of each row's table ({!Kaun_engine.make}), and the store of sequences a slot
    for each row and each lane. The model's state, the books and the calls'
    inputs lie at [at], where [p] lies, and the n-gram ids' state on the host;
    the rotary schedule covers [width] positions.

    Raises [Invalid_argument] as {!Kaun_engine.make} does. *)

val engine : ('b, 'd) t -> Kaun_engine.t
(** [engine r] is [r]'s engine, through which the caller admits, extends and
    finishes sequences and plans calls. *)

val state : ('b, 'd) t -> ('b, 'd) state
(** [state r] is an empty state with fresh books ({!Kaun_engine.books}): the
    state of a new engine, or of one after {!Kaun_engine.reset}. *)

val run :
  ('b, 'd) t ->
  ('b, 'd) state ->
  Kaun_engine.call ->
  (float, 'b, 'd) Nx.t * ('b, 'd) state
(** [run r st c] runs the call [c] of [r]'s engine, its fixes then its step, on
    [st]: it is [(logits, st')], the logits after each lane's last column,
    [[| batch; vocab |]] at [at], and the state after the call. A lane of
    padding has logits of no meaning.

    [st] is consumed as [run] starts: its arrays on the devices are donated
    ({!Nx.Ptree.donate}) and the programs write into their memory. A state given
    to [run] again raises [Invalid_argument] naming [Nx.Ptree.donate] before
    anything runs. A call that raises otherwise has lost [st]: the caller resets
    the engine ({!Kaun_engine.reset}) and takes a fresh {!state}.

    Raises [Invalid_argument] as {!Kaun.Cache_index.make}, {!Ngram.ids} and the
    model's layers ({!Qwen4.layer}) do, and at a wait ({!Nx.check}) as
    {!Kaun_engine.apply} does. *)

(**/**)

val model : ('b, 'd) state -> ((float, 'b, 'd) Nx.t, 'd) Qwen4.State.t
(** [model st] is the model's state in [st], for the tests to see where its
    arrays lie. *)
