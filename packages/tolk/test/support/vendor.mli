(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Kernels written in a GPU's instructions, against the code that its vendor's
    compiler makes of them, both run on the GPU.

    A test prints the listing of each kernel it runs, and runs it as {!On_card}
    says. *)

val agrees : string -> Selection_kernels.kernel -> Windtrap.test
(** [agrees kind k] is the test that [k], in the instructions of the first GPU
    of [kind], writes the values that its vendor's code does, on drawn buffers.
    It skips as {!Gpus.gpu} does. *)
