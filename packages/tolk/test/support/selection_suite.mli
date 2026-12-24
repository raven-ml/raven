(** What an instruction set's kernels compute, on the machine that runs them.

    The suite of every renderer that writes a machine's instructions: kernels of
    one operation, of lanes, of registers, of a frame and of loops
    ({!Selection_kernels}) run on drawn values and write what {!Interpreter}
    computes. *)

open Tolk

type machine = {
  renderer : unit -> Renderer.t;
      (** The renderer to test. It skips the running test ({!Windtrap.skip})
          where the machine is missing. *)
  run :
    Ops.t -> (int * Dtype.value array) list -> (int * Dtype.value array) list;
      (** [run prg buffers] is what the buffers of [prg] hold after a run, as
          {!Run.on} gives them. *)
  widths : int list;
      (** The lanes to compute an operation in, among
          {!Selection_kernels.widths}. *)
  threads : int list;
      (** The threads of a group to compute an operation in, each dividing the
          kernel's trips in every one of [widths]. A value that is the same in a
          group's threads may be computed once for all, by other instructions
          than one that differs: a GPU tests both with [1] and more. A host has
          [1]. *)
}
(** The type for machines that run a renderer's kernels. *)

val selected : string -> (unit -> Tolk.Renderer.t) -> Windtrap.test
(** [selected name ren] is the law that each store and call of a drawn kernel's
    branches depends on its branch once selected for [ren], a renderer of
    instructions called [name]. It runs nothing, so it needs no machine. *)

val kernels : machine -> Windtrap.test list
(** [kernels m] is {!tests}[ m] but for the kernels of one operation. *)

val tests : machine -> Windtrap.test list
(** [tests m] is the suite on [m]. *)
