(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Kernels lowered once.

    A launch's split reads the threads of its members from their lowered kernels
    ({!Codegen.workgroup}), and each member is lowered again after, as its
    launch's or alone. A store of lowered kernels keeps the first lowering for
    the second to take, so that a kernel is optimised and lowered once. A
    compile makes its own store, so what nothing took goes with it. *)

type t
(** The type for stores of lowered kernels, which several domains may share. *)

val create : unit -> t
(** [create ()] is an empty store. *)

val keep : t -> Renderer.t -> Ops.t -> Ops.t -> unit
(** [keep t ren ast low] keeps [low], the kernel [ast] lowered for [ren] under
    the present settings ({!Setting.shaping}). [low] must read nothing else:
    [ast] calls nothing and asks for no beam search. *)

val take : t -> Renderer.t -> Ops.t -> Ops.t option
(** [take t ren ast] is what [t] keeps for [ast] lowered for [ren] under the
    present settings, if anything, which [t] then keeps no more. *)
