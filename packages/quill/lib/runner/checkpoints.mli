(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The cells a runner ran, and a checkpoint after each.

    A checkpoint holds the toplevel's environment, the value of each toplevel
    name, the state {!Globals} saves, and the fingerprint of every value a
    toplevel name was bound to, in the order they were bound ({!Walk}). Names a
    later cell shadows are kept: a closure may still reach them.

    {!restore} goes back to the latest checkpoint above a change once the values
    the cells below it read are as that checkpoint left them. The reads of those
    cells are their own ({!Reads}), those of the cells that bound the names they
    read, transitively, the installed printers' and waits', and the printers
    registered with [Printexc], which any cell may call, walked with what they
    hold. A value read brings the earlier values it shares blocks with, which
    hold those blocks' state ({!Walk.names}), transitively. A value that
    changed, or that the walk cannot read, moves the restore point to the
    checkpoint before the cell that bound it, and so does a weak type variable
    of that cell's that a later cell fixed; the reads are then those of the
    cells below that point, and it repeats. A restore never undoes the types a
    phrase that ran fixed.

    A restore can leave a discarded write in a value no remaining cell reads.
    Later checkpoints keep the fingerprints of that value and its aliases from
    the restore point. An append checks only these changes. It need not inspect
    the heap unless a new read takes it back to an earlier checkpoint.

    Values change only while a cell runs. A thread that a cell started and that
    runs on after it can write them between cells, after the walk that a
    checkpoint or a restore takes: {!restore} does not detect such a thread, and
    a session with one need not equal a fresh run. Another domain that runs is
    detected ({!Walk.alone}).

    A restore never resets a library's globals, such as counters and caches: an
    output that shows one, such as a printer that numbers the objects made so
    far, need not equal a fresh run's after a restore. The fix belongs in the
    printer. *)

type t
(** The type for a runner's cells and checkpoints. *)

val create : Eval.capture -> (t, string) result
(** [create capture] is the runner's session, with checkpoint [0] of the
    toplevel as it is now; its cells print to [capture]. [Error] is
    {!Globals.init}'s. *)

val run :
  t ->
  values:(string * string) list ->
  Quill_protocol.cell ->
  Quill_protocol.ended
(** [run t ~values c] runs [c] as the cell below the latest checkpoint, with the
    values of inputs [values] ({!Eval.cell}), and keeps a checkpoint after it,
    of what its phrases computed even when one failed or it was stopped. *)

val restore : t -> cell:int -> cells:string list -> Quill_protocol.reply
(** [restore t ~cell ~cells] goes back for a change at cell [cell], the
    notebook's cells being now [cells], and discards the later checkpoints. It
    is [Restored] with the checkpoint it went back to, or [Replace], with [t]
    unchanged, when it must go back while another domain runs ({!Walk.alone}),
    when the checkpoint it needs was forgotten, or when state without an inverse
    changed since that checkpoint was taken. *)

val forget : t -> int -> unit
(** [forget t k] drops the checkpoints before checkpoint [k - 1]. *)
