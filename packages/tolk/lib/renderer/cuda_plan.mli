(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** How kernels are planned for NVIDIA's GPUs, whoever writes their code.

    A plan fixes the order of a sum, so two renderers of one GPU that share it
    compute the same bits. *)

(**/**)

val capability : Helpers.Target.t -> int
(** [capability target] is the compute capability of [target]: [89] for
    ["sm_89"].

    Raises [Invalid_argument] if its architecture names none. *)

val async_bytes : Ops.t -> int option
(** [async_bytes u] is the bytes that [u] copies while its thread goes on, where
    a renderer that has [async_copy] writes it so: a store to shared memory of
    all that a load from global memory reads, 8 or 16 bytes, which is not gated
    or is zeros where its gate fails. A barrier of a kernel with one waits for
    the thread's copies, then for the workgroup. *)

val renderer :
  name:string ->
  async_copy:bool ->
  launch_members:int ->
  ?seeds:Renderer.seeds ->
  extra_matcher:(unit, Ops.t) Ops.Pattern_matcher.t ->
  code_for_op:(Op.t * (string list -> Dtype.t -> string)) list ->
  render:(Ops.t list -> string) ->
  ?isa:Isa.t ->
  compiler:Renderer.Compiler.t ->
  Helpers.Target.t ->
  Renderer.t
(** [renderer ... target] is the renderer of [target] with these fields
    ({!Renderer.t}), and those that follow from its capability. One without
    [async_copy] stages the operands of a contraction otherwise, and so may
    order its sums otherwise. *)
