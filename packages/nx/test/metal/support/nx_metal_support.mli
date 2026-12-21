(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What the Metal suite shares: the GPU and the harness's kernels, each run as
    one launch of rig's. *)

(** {1:gpu The GPU} *)

val backend : unit -> Nx_kernels_support.backend
(** [backend ()] is {!Nx_kernels_support.metal}[ ()]: nx.metal on the machine's
    Metal GPU 0, opened at the first call. It skips the test where there is
    none. *)

val device : unit -> Rig.t
(** [device ()] is the device of {!backend}[ ()]. *)

val declared : Nx_metal.Plan.gpu
(** [declared] is a GPU of {!Nx_metal.Plan.fewest_cores} cores on which a group
    of each kernel has its declared threads ({!Nx_metal.Kernels.threads}): the
    GPU of tests that plan without a device. *)

(** {1:launches Launches} *)

(** The type for a harness kernel's parameters, laid out in order as 8-byte
    words. *)
type word =
  | A of Rig.Buffer.t  (** The GPU address of a buffer's first byte. *)
  | W of int  (** A 64-bit word. *)

val launch :
  string -> groups:int -> threads:int -> shared:int -> word list -> unit
(** [launch k ~groups ~threads ~shared ws] runs the harness kernel [k] over
    [groups] groups of [threads] threads along x, each with [shared] bytes of
    threadgroup memory, with parameters [ws], every buffer it addresses written,
    on {!device}[ ()], and returns once it is done.

    Raises [Invalid_argument] if the harness has no kernel [k]. *)

(** {1:parts Parts} *)

val parted :
  ?budget:float -> ?launches:int -> ?seconds:float -> (unit -> 'a) -> 'a
(** [parted ~budget ~launches ~seconds f] is [f ()] with nx.metal's calls cut
    into parts of at most [launches] launches (defaults to
    {!Nx_metal.Plan.part_launches}) and [seconds] seconds together (defaults to
    {!Nx_metal.Plan.part_budget}) ({!Nx_metal.Plan.bound_parts}), each launch
    within [budget] seconds where given ({!Nx_metal.Plan.bound_budget}), and the
    library's bounds restored once no [parted] runs. Domains that run [parted]
    at once share the bounds of the first, so each must give the same. *)

(** {1:budgets Budgets} *)

val at_budgets : (unit -> string array array) -> unit
(** [at_budgets f] checks that [f], a call answering its destinations' elements
    ({!Nx_kernels_support.elements}), runs under {!parted} at each budget its
    launches' groups fit, no launch refused, with the elements of [f] unbounded.
    The budgets, at {!Nx_metal.gpu}[ (device ())], are a group's time, that of a
    launch of [cores - 1], [cores] and [cores + 1] groups of its cores, and the
    longest of [f]'s launches. A group's cost is its launch's over its groups,
    the last counted whole, with the launch's [lone] and at most one of its
    [lones], as a launch costs its groups' count times a group's. It covers a
    call cut into more launches than unbounded, within a property. *)
