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
    ({!Renderer.t}), and those that follow from its capability. *)
