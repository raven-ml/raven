(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Distributions and bijectors in the toplevel.

    Linking [norn.top], or [#require "norn.top"] in a toplevel, installs
    {!observe} and {!observe_bij} with the directive [#install_observer] where
    the toplevel has it, as a notebook's runner does. Elsewhere it does nothing.
*)

val observe : ('x, 'f, 'd) Norn.Dist.t -> int
(** [observe d] is the number of the tensors [d] holds of its caller that have
    ended ({!Nx.Prim.dead}): its parameters, those its combinators took, such as
    {!Norn.Dist.mixture}'s [logits], and its bijectors'. A distribution is its
    family's maps over those tensors, fixed when it is made, and a tensor's
    elements never change, so the end of one, by a donation, is the one change a
    later use of [d] can see: it then raises. A tensor ends once and for good,
    so [observe d] changes exactly when one does. It reads no tensor's elements.
*)

val observe_bij : ('f, 'd) Norn.Bij.t -> int
(** [observe_bij b] is the number of the tensors [b] holds of its caller that
    have ended, those its constructor took, such as {!Norn.Bij.affine}'s [loc]
    and [scale], and its parts': [observe] for a bijector. *)
