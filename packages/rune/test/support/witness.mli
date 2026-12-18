(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Results as values that tell every two results apart, and print them. *)

(** {1:outcomes Outcomes} *)

(** The type for a call's outcome: its value, or the message of the
    [Invalid_argument] it raised. *)
type 'a outcome = Value of 'a | Raised of string

val outcome : (unit -> 'a) -> 'a outcome
(** [outcome f] is [f ()]'s outcome. Another exception propagates. *)

val outcome_t : 'a Windtrap.Testable.t -> 'a outcome Windtrap.Testable.t
(** [outcome_t t] compares values by [t] and messages exactly. *)

val raised_at : exn -> (unit -> 'a) -> (string * int) option
(** [raised_at e f] is the file name and line of the first frame when [f ()]
    raises [e], or [None] if that frame has no location. It records backtraces
    during the call. A return or a different exception fails the test. *)

val site_t : (string * int) option Windtrap.Testable.t
(** [site_t] compares the locations from {!raised_at}. *)

(** {1:bits Bits} *)

val code : float -> int64
(** [code x] is [x]'s bits, [-1L] for every NaN: nx leaves a NaN result's sign
    and payload unspecified. *)

type bits = int array * int64 array
(** The type for a float array's shape and {!code}s. *)

val bits : (float, 's, 'd) Nx.t -> bits
(** [bits x] is [x]'s shape and codes. *)

val bits_t : bits Windtrap.Testable.t
(** [bits_t] compares bits exactly and prints elements as [%h]. *)

val loop_bits : nan:bool -> bits Windtrap.Testable.t
(** [loop_bits ~nan] compares a loop derivative with the steps written out,
    ignoring the sign of zero. With [nan:true], it also accepts a NaN in the
    actual result. A loop carries a zero tangent or cotangent where the steps
    have no term. Its product with an infinite partial derivative gives NaN. *)

type codes = int array * string array
(** The type for an array's shape and elements as text. *)

val codes : ('v, 's, 'd) Nx.t -> codes
(** [codes x] is [x]'s shape and elements: a float's {!code}, a complex number's
    two parts' codes, other values as {!Nx.Dtype.pp_value} prints them. *)

val codes_t : codes Windtrap.Testable.t
(** [codes_t] compares codes exactly. *)

(** {1:errors Errors} *)

val error : float Windtrap.Testable.t
(** [error] is {!Windtrap.float_exact} ordered with NaN above every float, as an
    error is: [less error ~than:b e] fails where [e] is NaN, which
    [float_exact]'s order puts below every float. *)

val below :
  ?__POS__:Windtrap.pos -> msg:(unit -> string) -> than:float -> float -> unit
(** [below ~msg ~than e] is [less error ~msg:(msg ()) ~than e], [msg] called
    only where [e] is not below [than]: a check of every element of a large
    result makes no message for an element that holds. *)
