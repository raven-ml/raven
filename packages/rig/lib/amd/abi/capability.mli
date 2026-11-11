(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What compiled code needs from an AMD device.

    Code compiled for an AMD device reads here what it needs of the device:
    the GPU its code objects must run on ({!Code_object.runs_on}), the clock
    of the times the GPU writes, what its compute queue reads, and what its
    thread traces take ({!Thread_trace}). The device's driver declares these
    as a {!t} when it opens the device ({!declare}), and compiled code finds
    them under {!key}.

    {b Times.} The GPU writes times (the stamps its queues write, the
    markers of a {!Thread_trace}) as counts of its clock, which runs at
    {!field-clock_hz}. A reader converts them to the
    host clock ([CLOCK_MONOTONIC]) by that frequency and an offset, measured
    with a time the GPU writes between two readings of the host clock. *)

(** The type for the packets a device's compute queue reads. *)
type compute =
  | Pm4
      (** PM4 packets, which one die runs. Each dispatch names its scratch
          buffer. *)
  | Aql of { scratch : int -> (unit, string) result }
      (** AQL packets, 64 bytes each, which every die runs. The queue hands
          every kernel it dispatches one scratch buffer, the driver's.
          [scratch n] makes it serve kernels of up to [n] bytes per lane. It
          does nothing if the buffer already does, and otherwise replaces it
          with a larger one, keeping the old one until the work placed
          before the call completes. Any domain may call it. The result is
          [Error msg] if the device cannot allocate the buffer. Raises
          [Invalid_argument] if [n] is more than a code object may take on
          the GPU ({!Code_object.of_string}), if the buffer would hold
          [2{^32}] bytes or more per die, and, having changed nothing, from
          a callback inside a lock ([Rig]'s domains section). *)

type trace = {
  buffers : int;  (** The GPU address of the trace windows. *)
  buffers_host : int;  (** Their host address. *)
  window : int;  (** The bytes of a run's trace of one shader engine. *)
  slots : int;  (** The runs the buffers hold. *)
  engines : int;  (** The shader engines, numbered across dies. *)
  ends : int;  (** The GPU address of the end words. *)
  ends_host : int;  (** Their host address. *)
}
(** The type for a device's thread trace buffers, which every program that
    traces on the device writes ({!Thread_trace}). The buffers hold
    [slots] runs, and each run traces each shader engine into a window of
    its own. Shader engine [e] of the run in slot [s] writes the [window]
    bytes at [buffers + ((s * engines) + e) * window], and its end at the
    32-bit word at [ends + 4 * ((s * engines) + e)]. So the run in slot [s]
    takes {!Thread_trace.val-start}[ g ~wgps ~size:window
    ~address:(buffers + (s * engines * window))] and
    {!Thread_trace.val-stop}[ g ~wgps ~address:(ends + (4 * s * engines))].
    The programs that trace share the slots: a run whose trace has not been
    read holds its slot, and the reader must read a slot's trace before a
    later run takes it.

    The windows may lie in the GPU's memory, which the host may reach
    through a write-combined mapping, and the end words lie in host memory.
    The host must only read the windows. Nothing flushes its stores there,
    so a store may reach the GPU's memory after the trace's own writes. A
    reader reads a run's ends and windows once the work that ran its stop
    has completed. The processor may load from write-combined memory ahead
    of the loads before it, so the reader fences its loads between the load
    that saw the work complete and its first load from a window, with
    [LFENCE] on x86-64 and [DSB LD] on arm64. *)

type t = {
  gpu : Gpu.t;  (** The device's GPU, as this library's formats take it. *)
  clock_hz : int;  (** The frequency of the GPU's clock, in hertz. *)
  compute : compute;  (** What its compute queue reads. *)
  wgps : int array array;
      (** The work-group processors that run work: [wgps.(e).(a)] has bit
          [w] set iff processor [w] of shader array [a] of shader engine [e]
          does, engines numbered across dies. On a die whose processors the
          driver cannot read, every processor of its arrays is set. A
          counter's value for a processor that runs no work stays [0]
          ({!Counter}). *)
  trace : trace option;
      (** The device's trace buffers, as the device's opener states, or
          [None] for a device opened without them. A device with buffers
          holds them, and its GPU's clocks and shader engines steady, as
          tracing needs, while it is open. *)
}
(** The type for what compiled code needs from an AMD device. *)
