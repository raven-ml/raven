(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What a path gives a NIC.

    A {e path} reaches a NIC one way, as {!Rig_mlx5.open_} does through Linux's
    RDMA subsystem: it has the kernel make the NIC's objects and gives them to
    {!Rig_mlx5.make}. Each object the kernel makes carries {e driver data},
    bytes the kernel's [mlx5] driver reads when it makes the object and bytes it
    writes back. {!Rig_mlx5} writes and reads the driver data, and a path passes
    it to and from the kernel unchanged.

    The types live here, apart from {!Rig_mlx5} and {!Uverbs}, because both use
    them: {!Uverbs} makes the path, and {!Rig_mlx5} drives the NIC through it.
*)

(** {1:shared Types of the NIC's interface}

    {!Rig_mlx5.Region} and {!Rig_mlx5.Qp} say what these are. *)

type memory =
  | Host of Rig_mlx5_abi.buffer
  | Dmabuf of { fd : int; offset : int; bytes : int }

type access = Local | Remote_write | Remote
type order = In_order | Any_order
type address = Lid of int | Gid of string
type endpoint = { qp : int; psn : int; address : address; mtu : int }

(** {1:paths Paths} *)

(** The type for the kernel's events. *)
type kernel_event =
  | Completed of int  (** An armed completion queue, by its tag. *)
  | Cq_error of int  (** A completion queue overflowed, by its tag. *)
  | Qp_failed of int * string
      (** A queue pair failed, by its tag, and the kernel's kind. *)
  | Nic_failed  (** The NIC failed. *)
  | Port_changed of string  (** The port's state changed, to this state. *)

(** The type for a queue pair's state changes, in the order
    {!Rig_mlx5.Qp.connect} makes them, after a [Reset] of a queue pair an
    earlier connect moved. *)
type transition =
  | Reset  (** Back to reset, from any state. *)
  | Init of { access : access }
      (** To initialised, on port 1, with the peer allowed [access] through the
          queue pair. *)
  | Ready_to_receive of {
      peer : endpoint;
      mtu : int;  (** In bytes. *)
      gid : int option;
          (** The index of the port's global identifier the queue pair sends
              from, on Ethernet. *)
      served : int;  (** The peer's reads in flight it serves concurrently. *)
    }
  | Ready_to_send of {
      psn : int;  (** The packet sequence number it sends from. *)
      timeout : int;  (** The acknowledgement timeout's exponent. *)
      retries : int;  (** The times an unacknowledged request is retried. *)
      reads : int;  (** The reads in flight it starts concurrently. *)
    }

type context = {
  answer : string;  (** The driver's answer. *)
  port : [ `Infiniband of int | `Ethernet of (int * string) list ];
      (** The NIC's port: on InfiniBand, its local identifier; on Ethernet, its
          RoCE v2 global identifiers, each with its index in the port's table.
      *)
  mtu : int;  (** The port's active MTU, in bytes. *)
  reads : int;
      (** The most reads in flight a queue pair starts concurrently. *)
  served : int;
      (** The most of the peer's reads in flight a queue pair serves
          concurrently. *)
  cqes : int;  (** The most completions a completion queue holds. *)
  message : int;  (** The most bytes one message of the port carries. *)
}
(** The type for what a path reads of a NIC once it has made the process's
    {e context} of it, the kernel object that holds the process's other objects
    of that NIC. *)

type registered = {
  handle : int;  (** The kernel's handle of the region. *)
  local : int;  (** Its local key. *)
  remote : int;  (** Its remote key. *)
}
(** The type for memory a path registered. *)

type t = {
  name : string;  (** The kernel's name of the NIC. *)
  bus : string;  (** The bus address of its PCI function. *)
  page : int;  (** The host's page size, in bytes. *)
  context : string -> int -> (context, string) result;
      (** [context d n] makes the process's context of the NIC and its
          protection domain, giving the driver [d], and reads the NIC's port and
          limits. The driver's answer is [n] bytes, [0] past what the driver
          wrote. {!Rig_mlx5.make} calls it first, once. *)
  map : int -> int -> (int, string) result;
      (** [map off n] maps the [n] bytes at offset [off] of the NIC's file and
          is their host address. *)
  register : access -> order -> memory -> (registered, string) result;
      (** [register a o m] registers [m] for [a] and [o]. The NIC knows the
          first byte of [Host] memory by its host address, and of [Dmabuf]
          memory by its offset. *)
  cq :
    entries:int ->
    tag:int ->
    string ->
    int ->
    (int * (unit -> int) * string, string) result;
      (** [cq ~entries ~tag d n] makes a completion queue of [entries]
          completions, a power of two, whose events carry [tag], giving the
          driver [d]. It is the queue's handle, a function that is the number of
          the queue's events [wait] took from the kernel, and the driver's
          answer, of [n] bytes. The path's [wait] is the count's only writer,
          and counts each event once. *)
  qp :
    cq:int ->
    sends:int ->
    receives:int ->
    tag:int ->
    string ->
    int ->
    (int * int * string, string) result;
      (** [qp ~cq ~sends ~receives ~tag d n] makes a reliable-connected queue
          pair with [sends] send entries and [receives] receives of one scatter
          segment each, or no receive ring if [receives] is [0], completing into
          the queue of handle [cq], whose events carry [tag], giving the driver
          [d]. It is the pair's handle, its number and the driver's answer, of
          [n] bytes. *)
  modify : int -> transition -> (unit, string) result;
      (** [modify h t] changes the state of the queue pair of handle [h]. *)
  destroy : [ `Region | `Cq | `Qp ] -> int -> (unit, string) result;
      (** [destroy k h] destroys the object of kind [k] and handle [h]. *)
  wait : int -> kernel_event list;
      (** [wait ms] is the kernel's events once there is one, or [[]] after [ms]
          milliseconds, or sooner if a signal or the system's own bound on a
          wait ends it. The events stay the path's until [reported]: each [wait]
          returns them again, with those that came since. *)
  reported : unit -> unit;
      (** [reported ()] drops the events the last [wait] returned, which their
          caller now holds. It allocates nothing and polls nowhere, so a caller
          that calls it as its last step loses no event to an exception, and an
          exception before it leaves them to the next [wait]. *)
  close : unit -> unit;
      (** [close ()] unmaps what [map] mapped and closes the NIC's file, and the
          kernel then destroys every object. Called again, it does what an
          exception kept the last call from, and nothing twice. *)
}
(** The type for what a path gives a NIC. Each function but [wait], [reported]
    and [close] returns the kernel's refusal as [Error msg], naming the call and
    the reason. Any domain may call them concurrently, except [wait] and
    [reported], which one domain calls at a time, and [close], which runs last.
*)
