(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** How kernels are planned for AMD's GPUs, whoever writes their code.

    A plan fixes the order of a sum, so two renderers of one GPU that share it
    compute the same bits, but where [thread_registers] keeps one from unrolling
    a sum that the other unrolls. *)

(**/**)

val fp8s : string -> Dtype.t list
(** [fp8s arch] is the 8-bit floats that the GPU [arch] converts and multiplies.
*)

val renderer :
  name:string ->
  ?thread_registers:int ->
  ?launch_members:int ->
  ?seeds:Renderer.seeds ->
  extra_matcher:(unit, Ops.t) Ops.Pattern_matcher.t ->
  code_for_op:(Op.t * (string list -> Dtype.t -> string)) list ->
  render:(Ops.t list -> string) ->
  ?isa:Isa.t ->
  compiler:Renderer.Compiler.t ->
  Helpers.Target.t ->
  Renderer.t
(** [renderer ... target] is the renderer of [target] with these fields
    ({!Renderer.t}), and those that follow from its architecture. *)
