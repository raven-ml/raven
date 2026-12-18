(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Images: the implementation of {!Rig.Image}.

    An image's record and token are made before each driver call that may make
    the image, and hold its code memory ({!Memory.code_entry}). A failure puts
    the token's record on the device's release list at once, and so does the
    image's collection; a drain then unloads the image once the work submitted
    on the device until then is done, and gives back its code memory
    ({!Memory.drain}). A submission keeps the images of its launches reachable,
    since its prepared form names their code. *)

type t = Def.image
(** {!Rig.Image.t}. *)

val load : Def.device -> string -> (t, string) result
(** [load d binary] is {!Rig.Image.load}. It records a [Load] event in the
    profiles being taken. *)

val links : Def.device -> bool
(** [links d] is {!Rig.Image.links}. *)

val device : t -> Def.device
(** [device i] is the device [i] is loaded on. *)

type func = Def.func
(** {!Rig.Image.func}. *)

val resolve : t -> string -> func option
(** [resolve i f] is {!Rig.Image.resolve}: the driver's entry for [f]
    ({!Memory.kernel_entry}), kept with [i] and [f]. *)

val prepare : t -> string -> unit
(** [prepare i f] is {!Rig.Image.prepare}: the driver's prepare of [f]
    ({!Memory.kernel_prepare}). *)

val name : func -> string
(** [name fn] is {!Rig.Image.name}. *)

val image : func -> t
(** [image fn] is {!Rig.Image.image}. *)

val params : func -> int option
(** [params fn] is {!Rig.Image.params}: the [params] of the driver's entry. *)

val threads : func -> int option
(** [threads fn] is {!Rig.Image.threads}: the [threads] of the driver's
    entry. *)

val entry : func -> int
(** [entry fn] is {!Rig.Image.entry}: the [code] of the driver's entry. *)
