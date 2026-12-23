(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Kernels in a GPU's own instructions, on the GPU.

    A test prints the listing of each kernel it runs, and runs it as {!On_card}
    says. *)

val about : Rig.t -> string
(** [about d] names the GPU [d], its architecture, the version of comgr if it is
    AMD's, and that of Linux, whose driver runs it. *)

val machine :
  string -> widths:int list -> threads:int list -> Selection_suite.machine
(** [machine kind ~widths ~threads] is the first GPU of [kind] running kernels
    in its own instructions, each list it allocates checked
    ({!Allocation.checked}). It skips as {!Gpus.without_compiler} does. *)

val agrees : string -> Selection_kernels.kernel -> Windtrap.test
(** [agrees kind k] is the test that [k], in the instructions of the first GPU
    of [kind], writes the values that the code of its vendor's compiler does, on
    drawn buffers. It skips as {!Gpus.gpu} does. *)
