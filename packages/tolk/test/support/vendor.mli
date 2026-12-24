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

val differences :
  given:(int * Tolk.Dtype.value array) list ->
  (int * Tolk.Dtype.value array) list ->
  (int * Tolk.Dtype.value array) list ->
  string list
(** [differences ~given want got] is how [got], buffers by their slots, differs
    from [want]: a line for each buffer that does, with its size, how many of
    its elements differ and the first of them, then a line for each buffer
    [given], with its size and first elements. It is empty where none differs.
*)

val agrees :
  ?under:Tolk.Setting.binding list ->
  string ->
  Selection_kernels.kernel ->
  Windtrap.test
(** [agrees kind k] is the test that [k], in the instructions of the first GPU
    of [kind], writes the values that the code of its vendor's compiler does, on
    buffers made from drawn seeds. Both are compiled with the settings [under]
    (none by default). It fails with the {!differences}. It skips as {!Gpus.gpu}
    does. *)
