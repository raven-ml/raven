(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Figures in the toplevel.

    Linking [hugin.top], or [#require "hugin.top"] in a toplevel, installs a
    printer of figures. Where the toplevel has the directive
    [#install_observer], as a notebook's runner does, the printer is
    {!Hugin.pp}, and an answer whose value is a figure shows the figure.
    Elsewhere it is {!Hugin.pp_summary}: the [ocaml] toplevel prints a tag as
    text, and {!Hugin.pp}'s would print the figure's SVG document.

    It installs no observer of figures. A notebook's runner reads a figure by
    its representation, which reaches the devices of the tensors it reads, and
    cannot tell whether it changed: after an edit below a cell that binds a
    figure, the runner runs again from that cell, not from the edited one. *)
