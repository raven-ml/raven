(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Launches of kernels listed by hand, on a GPU.

    A GPU that is lost ends the process, in each function here ({!On_card}). *)

type loaded
(** The type for kernels loaded on a GPU. *)

val load : Rig.t -> string -> name:string -> listing:string -> loaded
(** [load d image ~name ~listing] is the kernel [name] of [image], on [d]. It
    prints [listing], what the kernel is, and the GPU ({!Vendor.about}), which a
    test that fails then shows. *)

val buffer : Rig.t -> string -> Rig.Buffer.t
(** [buffer d s] is a new buffer of [d] that holds [s]. *)

val fill : Rig.Buffer.t -> string -> unit
(** [fill b s] writes [s] at the start of [b]. *)

val launch :
  loaded ->
  blocks:int ->
  threads:int ->
  params:string ->
  outs:Rig.Buffer.t list ->
  Rig.Buffer.t list ->
  string list
(** [launch k ~blocks ~threads ~params ~outs ins] runs [k] once, in [blocks]
    groups of [threads], and is what each of [outs] then holds. The first
    parameters of [k] are the addresses of [outs] and of [ins], and the bytes of
    the others are [params]. The kernel runs, and [outs] are read, as {!On_card}
    says. *)
