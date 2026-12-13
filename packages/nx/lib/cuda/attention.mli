(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Attention's launches of attention.cu.

    A plan takes a call nx.cuda found nothing to refuse in, chooses its
    path by the dtypes and [dk] (attention.cu's header), cuts its keys into
    parts where its units are few, and lowers each output of its pair program
    to a tape that a launch runs on planes it fills: outputs 0 and 2 into words
    of bits that the attention kernel reads, output 1 in that kernel. Where the
    words pass a constant, it cuts the call into bands of rows, or of key heads,
    whose words take the same place in turn. An output whose tape does not fit a
    launch computes in part through {!Loop.map} first, into temporaries the
    launch reads as loads. *)

val attention :
  Nx_kernel.Prog.t ->
  scale:float ->
  o:('w, 'r) Nx_array.t ->
  lse:(float, 'c) Nx_array.t ->
  ?lengths:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  ?starts:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  ('v, 's) Nx_array.t ->
  ( ('v, 's) Nx_array.t,
    (int64, Nx_array.Dtype.int64_elt) Nx_array.t )
  Nx_kernel.kv ->
  Nx_array.any iarray ->
  Launch.plan
(** [attention p ~scale ~o ~lse ?lengths ?starts q kv loads] plans
    {!Nx_kernel.S.attention} of a call whose dtypes and shapes fit: maps
    into temporaries of their own, then calls of attention.cu, whose words of
    bits and parts' states lie in the workspace between a call's launches. It is
    an [Error] only where {!Loop.map} is.

    Raises {!Rig.Out_of_memory} where the device has no memory for its
    temporaries. *)

val set_bits_most : int -> unit
(** [set_bits_most n] cuts calls into bands past [n] bytes of words, at least 0
    and at most 64 MiB, the initial limit. It is {!Nx_cuda.attention_bits}. *)
