(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What each instruction of a finished list waits for.

    A GPU runs a thread's instructions without watching its registers: an
    instruction that starts before an earlier one is done with a register they
    share reads or leaves a wrong value. {!settle} says how long each one waits,
    and for which, from a machine's table of times. Nothing may move a line
    afterwards. *)

(**/**)

type 'use touched = {
  reads : (int * 'use) list;  (** The units a line reads, each with how. *)
  writes : (int * 'use) list;  (** Those it may write. *)
  closes : bool;
      (** Whether any line may run next, as after a label or a jump. What such a
          line reads or writes must leave a later one nothing to wait for: one
          that it jumps to would not. *)
}
(** The type for what a line touches. A {e unit} is what two lines may share, by
    a number of its own: a register, or an order the machine does not keep. A
    {e use} is what a time depends on, as which part of the processor reads the
    unit. *)

(** The type for why a line waits for an earlier one. *)
type dependence = Read_after_write | Write_after_read | Write_after_write

(** The type for what a line waits for. *)
type need =
  | Cycles of int  (** To start that many cycles after the earlier line does. *)
  | Finished of int
      (** For the earlier line to be done with the unit they share, which takes
          any time, and to start no sooner than that many cycles after it. *)

type wait = {
  cycles : int;  (** Between the start of the line before and this one's. *)
  written : int list;
      (** The lines that are to have written first, by their place in the list,
          in order. *)
  read : int list;
      (** Those that are to have read first, which may be long before they have
          written. *)
}
(** The type for what a line of a settled list waits for. *)

val settle :
  touches:('line -> 'use touched) ->
  need:(dependence -> 'use -> 'use option -> need) ->
  'line list ->
  ('line * wait) list
(** [settle ~touches ~need lines] is [lines], each with its wait, the shortest
    that gives every two lines that share a unit what [need] says.

    [need d u (Some v)] is what a line that uses a unit as [v] needs of an
    earlier one that uses it as [u], where the two depend by [d].
    [need d u None] is what any later line may need. It must be no less than any
    of those, in cycles and in being {!Finished}: where it is less, a line that
    comes after a label starts too soon.

    A line that closes leaves nothing to wait for: what lines before it and
    lines after it need of each other is settled at the line that closes, so the
    waits hold whichever way the kernel came to a label. Every line starts at
    least one cycle after the one before it. *)
