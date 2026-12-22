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
}
(** The type for machines that run a renderer's kernels. *)

val tests : machine -> Windtrap.test list
(** [tests m] is the suite on [m]. *)
