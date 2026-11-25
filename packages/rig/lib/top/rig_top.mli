(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Devices in the toplevel.

    Linking [rig.top], or [#require "rig.top"] in a toplevel, installs
    {!observe} with the directive [#install_observer] where the toplevel has it,
    as a notebook's runner does. Elsewhere it does nothing. *)

val observe : Rig.t -> int
(** [observe d] is [-1] once [d] is lost ({!Rig.lost}), and its budget
    ({!Rig.budget}) while it is not. A device's properties are fixed when it
    opens, so its loss and its budget are its state that a later use of [d] can
    find changed: a use of a lost device raises {!Rig.Lost}, and an allocation
    reclaims or fails against the budget. [observe d] leaves out what moves as
    work runs, the values of [d]'s timeline ({!Rig.submitted}) and the memory it
    holds ({!Rig.allocated}), and reads neither [d]'s memory nor its driver. *)
