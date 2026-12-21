(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Register programs: the PM4 packets that write a GC's registers by name,
    which {!Counter} and {!Thread_trace} build their programs from.

    A name is the register's without its ["reg"] prefix, such as
    ["GRBM_GFX_INDEX"]. A register the GPU's GC lacks raises {!Missing} with its
    name, which {!guard} turns into its caller's misuse. A field the register
    lacks raises as {!Register.encode} does. *)

exception Missing of string
(** The register a program writes or reads and the GC lacks. *)

val register : Gpu.t -> string -> Register.t
(** [register g name] is the register [name] of [g]. *)

val address : Gpu.t -> string -> int
(** [address g name] is the address PM4 packets give register [name]
    ({!Register.address}). *)

val set : Gpu.t -> string -> (string * int) list -> 'v Packet.t
(** [set g name fields] writes the word of register [name] with [fields] set
    ({!Register.encode}). *)

val write : Gpu.t -> string -> 'v Packet.t -> 'v Packet.t
(** [write g name ws] writes the words [ws] to register [name] and those after
    it. *)

val grbm : Gpu.t -> ?se:int -> ?sa:int -> ?instance:int -> unit -> 'v Packet.t
(** [grbm g ~se ~sa ~instance ()] makes the register writes and reads after it
    reach shader engine [se], its shader array [sa] and the block instance
    [instance], each given, and every engine, array or instance for each not
    given ([GRBM_GFX_INDEX]). *)

val guard : string -> Gpu.t -> (unit -> 'a) -> 'a
(** [guard fn g f] is [f ()].

    Raises [Invalid_argument] naming [fn] and the register if [f] raises
    {!Missing}. *)
