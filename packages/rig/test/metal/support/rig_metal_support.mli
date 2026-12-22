(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What the Metal suite and bench share. *)

(** {1:gpu The GPU} *)

include Rig_gpu_support.Conformance with module D = Rig_metal
(** Metal's device [0]; its second device is device [0] opened again. *)

(** {1:code Code} *)

val answered : Rig_metal.image -> string -> unit
(** [answered i f] returns once a {!Rig_metal.prepare} of [f], waiting
    200 ms at a time as rig's resolve does, answered [true]. *)

val entry : Rig_metal.image -> string -> Rig_edge.entry_answer
(** [entry i f] is {!Rig_metal.entry}[ i f] after {!answered}[ i f], as rig
    asks for a function. *)

(** {1:c_calls C calls} *)

type c_call
(** The type for C calls and their arguments, which live as long as the value.
*)

val part : c_call -> Rig_gpu_support.work
(** [part f] is [f] as work on a Metal device’s queue, with its parameters
    the values its submits pass. *)

val failing : int -> c_call
(** [failing code] returns [code] and encodes nothing. *)

val dispatch :
  pipeline:int ->
  ?offset:int ->
  Rig_metal.region ->
  groups:int ->
  threads:int ->
  c_call
(** [dispatch ~pipeline ~offset args ~groups ~threads] dispatches [pipeline]
    over [groups] threadgroups of [threads] threads, with [args] at [offset]
    (defaults to [0]) as its kernel buffer [0]. *)

val split : c_call -> Rig_metal.t -> int -> times:int -> unit
(** [split f d k ~times] makes the dispatch [f] split [k] times through [d]'s
    [split], dispatching again after each, and write the times of split [i] at
    the 64-bit words [2i] and [2i + 1] at [times], unless [times] is [0]. *)

val execute : Rig_metal_abi.icb -> c_call
(** [execute b] runs every command of [b]. *)

val hold : Rig_metal.gate -> c_call
(** [hold g] is {!Rig_metal.hold} at [g]: the work after it waits until
    {!Rig_metal.open_gate}[ g]. *)

val watching : unit -> c_call * nativeint
(** [watching ()] is [(f, w)] with [f] a C call that encodes nothing and makes
    [w] a weak reference to its command buffer, read with {!alive}. *)

val marking : unit -> c_call * nativeint
(** [marking ()] is [(f, m)] with [f] a C call that encodes nothing and keeps
    its encoder at [m], retained until {!unmark}[ m], so that no other object
    takes its address meanwhile. A command buffer has one encoder, so two such C
    calls keep one encoder iff they ran in one command buffer. *)

val marked : nativeint -> nativeint
(** [marked m] is the address of the encoder [m] keeps, [0n] before its C call
    ran. *)

val unmark : nativeint -> unit
(** [unmark m] gives back the encoder [m] keeps, and [m]. *)

val resize : nativeint -> groups:int -> threads:int -> unit
(** [resize c ~groups ~threads] makes the indirect compute command [c] dispatch
    [groups] threadgroups of [threads] threads. *)

(** {1:probes Probes} *)

val macos : bool
(** [macos] is [true] iff the suite was built for macOS. *)

val room :
  Rig_metal.t -> Rig_edge.entry -> params:int -> [ `Fits | `Later | `Never | `Grow ]
(** [room g e ~params] is what [g]'s room answers for one launch of [e], over
    one thread, with [params] bytes of parameters. *)

val virtual_mac : bool
(** [virtual_mac] is [true] iff this Mac is a virtual machine
    ([kern.hv_vmm_present]), whose paravirtual GPU has no residency sets: the
    GPU suites count no GPU there. *)

val fixture : dir:string -> string -> string
(** [fixture ~dir f] is the metallib [f.metallib] of the directory [dir]. *)

val weak : nativeint -> nativeint
(** [weak o] is a weak reference to the Metal object [o]. *)

val alive : nativeint -> bool
(** [alive w] is [true] iff the object of the weak reference [w] lives. *)

val uptime : unit -> int
(** [uptime ()] is the host clock of Metal's times, in nanoseconds. *)
