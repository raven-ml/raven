(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** A library that quill_test_box requires, whose type is defined in its private
    module [Hidden]. *)

type t = Hidden.t
(** The type for values of [Hidden]. *)

val make : int -> t
(** [make n] is a value of {!t}. *)
