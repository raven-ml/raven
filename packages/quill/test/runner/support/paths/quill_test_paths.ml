(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A wrapped library whose public interface names a sibling module's type: dune
   compiles Canvas with -open Quill_test_paths__, so Canvas.area's type names
   Quill_test_paths__.Shape.t in its interface. *)

module Shape = Shape
module Canvas = Canvas
