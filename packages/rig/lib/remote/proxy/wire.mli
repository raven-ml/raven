(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The protocol between the processes of a job.

    A job's processes are its controller and an agent on each other machine
    ({!process}, [Rig_remote]). Each pair of them
    has one TCP connection, which one end {e dials} and the other
    {e accepts}. The controller dials every agent, and each agent dials the
    agents after it. The protocol's values are encoded so:
    - an integer is little-endian;
    - a u64 above [2]{^ 62}[ - 1], OCaml's largest int, is malformed;
    - a process is a u32, [0] for the controller and [i] for agent [i], from
      [1] to [2]{^ 32}[ - 1];
    - a string is its length (u32) and its bytes.

    {1:handshake Handshake}

    The accepting end speaks first. Then each end proves that it holds the
    job's key over both ends' nonces, the dialing end first:

    {v
     accepting: "rig-job\n", version 19 (u32), 0, its nonce (32 bytes)
                or "rig-job\n", version 19 (u32), 1 and why
     dialing:   its nonce (32 bytes), its process, the accepting end's
                process, its proof (32 bytes)
     accepting: 0 and its proof (32 bytes)
                or 1 and why
    v}

    The first [why] refuses a connection before any proof, such as one beyond
    those the accepting end can serve. The second refuses a dialing end that
    does not prove the key, or that the accepting end does not admit, such as
    a second controller. A reason has at most 4096 bytes. A longer one is cut
    there, and one announced longer is malformed.

    A proof is HMAC-BLAKE2b-256, keyed by the BLAKE2b-256 hash of the job's
    key, over its end's label (["rig-job dialing"] or ["rig-job accepting"]),
    the dialing end's process, the accepting end's process, the accepting
    end's nonce and the dialing end's nonce. The two ends' labels differ, so
    neither proof can stand for the other. The key itself never crosses the
    connection.

    {1:messages Messages}

    After the handshake, each direction is a sequence of {e messages}, each
    its payload's length (u64), its kind (u8) and its payload. A message whose
    kind is unknown or not expected from its sender, or whose payload is
    malformed, fails the job, and so does one longer than the receiving
    process can hold.

    A request that names an unknown id, or an id of the wrong kind, is refused
    in its answer, and the job goes on. A [handover] or a [drop] that does so
    fails the job, since neither has an answer. A [rail] message for a rail
    the receiving process does not hold on that connection is discarded, and
    the job goes on. Messages carry no integrity check after the handshake
    ([Rig_remote]'s keys section states what a job trusts).

    {v
     kind  name      sent by     payload
     1     request   controller  a request ({!request})
     2     answer    agent       0 and the answer, or 1 and why
     3     handover  controller  a {!handover}, then the bytes of its copies
                                 from the controller's memory
     4     drop      controller  id (u64)
     5     word      agent       device (u64), value (u64)
     6     bytes     agent       device (u64), value (u64), bytes of a copy
     7     rail      any         rail (u64), count (u64), the transfer's bytes
     8     beat      any         nothing
     9     abort     any         why
     10    close     any         nothing
    v}

    The agent sends the answers to requests in the order the requests came,
    and applies the controller's messages in that order. The bytes of a
    [handover]'s copies into the controller's memory come back as [bytes]
    messages, one per copy, in its parts' order, before the [word] message of
    its value.

    A process sends a [beat] after a second in which it sent nothing on a
    connection, and fails the job when no byte has come on one for 10
    seconds. An [abort] carries its sender's root cause, at most 4096 bytes,
    and fails the receiver's job. A connection ends in order once each end
    has sent a [close] and received the other's, and one that ends otherwise
    fails the job.

    {1:references References}

    - H. Krawczyk, M. Bellare and R. Canetti.
      {{:https://www.rfc-editor.org/rfc/rfc2104}RFC 2104},
      {e HMAC: Keyed-Hashing for Message Authentication}: the proof, over a hash
      of 128-byte blocks.
    - M-J. Saarinen and J-P. Aumasson.
      {{:https://www.rfc-editor.org/rfc/rfc7693}RFC 7693},
      {e The BLAKE2 Cryptographic Hash and Message Authentication Code}:
      BLAKE2b, its block and digest sizes. *)

(** {1:handshakes Handshakes} *)

val version : int
(** [version] is the protocol's version, the handshake's: 19. Ends at other
    versions refuse each other, so a request kind an end does not know never
    reaches it. Adding or removing a level of an x86-64
    host's [Rig.arch], which an account carries and [Rig_program.load]
    orders, changes the version, so that no end reads a level its rig does
    not know. An arm64 feature does not: [Rig_program.load] compares
    features by name. So does a change to the words of a program's run
    ([Rig_program]'s machines section), which an agent decodes. *)

val min_key : int
(** [min_key] is the fewest bytes of a job's key: 16. *)

val max_key : int
(** [max_key] is the most bytes of a job's key: 4096. *)

(** The type for the processes of a job. *)
type process =
  | Controller  (** The controller, on its own machine. *)
  | Agent of int  (** Agent [i], from [1]. *)

val dial :
  ?until:int ->
  Unix.file_descr ->
  key:string ->
  self:process ->
  peer:process ->
  (unit, string) result
(** [dial ~until fd ~key ~self ~peer] runs the dialing end's handshake on the
    connected socket [fd], as [self], to [peer]. It waits at most 10 seconds for
    each reply and, given [until], a time in nanoseconds on
    {!Rig_edge_primitive.now}'s clock, never past it. Once a wait has passed, it
    still takes a reply the socket holds, so an end that stalls past the wait
    keeps an answer that came meanwhile.

    [Error why] if the accepting end refuses, before the proofs or after
    them, [why] its reason; speaks another version, [why] naming both; is not
    a process of a job; proves another key; sends a malformed handshake; or
    does not reply in time, or if the stream fails.

    Raises [Invalid_argument] if [key] has fewer than {!min_key} or more than
    {!max_key} bytes, [self] or [peer] is an agent outside [1] to
    [2]{^ 32}[ - 1], or [peer] is [Controller] or [self]. *)

val accept :
  Unix.file_descr ->
  key:string ->
  admit:(process -> (unit, string) result) ->
  (process * process, string) result
(** [accept fd ~key ~admit] runs the accepting end's handshake on the connected
    socket [fd], and is the dialing end's process and this end's, as the dialing
    end names it. Once the dialing end has proved [key], [admit p] decides,
    where [p] is the dialing end's process, and its [Error why] refuses it
    with [why], cut to 4096 bytes. It waits at most 10 seconds for each
    reply.

    [Error why] if the dialing end proves another key, is not admitted, sends a
    malformed handshake, or fails to answer in time, or the stream fails.

    Raises [Invalid_argument] if [key] has fewer than {!min_key} or more than
    {!max_key} bytes. *)

val refuse : Unix.file_descr -> string -> unit
(** [refuse fd why] sends the refusal [why], cut to 4096 bytes, in place of a
    greeting, then closes [fd]. It raises nothing: a failed send is the peer's
    loss. *)

(** {1:requests Requests} *)

type account = {
  id : int;
      (** Its id on its machine: [0] for the host, increasing as devices open.
      *)
  name : string;  (** Its name on its machine, such as ["CUDA:3"]. *)
  arch : string;  (** Its [Rig.arch] there. *)
  budget : int;  (** Its [Rig.budget] there when it opened. *)
  alignment : int;  (** Its [Rig.alignment] there. *)
  granules : (int * int) list;  (** Its [Rig.granules] there. *)
  cache_bytes : int option;
      (** Its [Rig.cache_bytes] there, which crosses as a u64, [0] for
          [None]. *)
  compute_units : int option;
      (** Its [Rig.compute_units] there, which crosses as a u64, with [0] for
          [None]. *)
  reaches : int list;
      (** The smaller ids of devices whose own memory it reaches there
          ([Rig.reaches]). *)
  reached_by : int list;
      (** The smaller ids of devices that reach its own memory there. *)
}
(** The type for an agent's account of one of its devices. Between two devices,
    the account with the larger id describes both directions of reachability.
    Accounts remain unchanged when more devices open. *)

type agent = {
  name : string;
      (** Its machine's name, which the controller gives it: every process of
          the job names the machine by it. *)
  host : string;  (** The host the agent listens at. *)
  port : int;  (** The port the agent listens at. *)
}
(** The type for the agents of a job, as a join names them. *)

(** The type for requests, each answered by a value of its parameter. The ids
    of memory, images and rails are the controller's, from one count: each names
    one object of the job on the agent from its request until the controller
    drops it ([Drop]). *)
type _ request =
  | Join : { agents : agent list; silence_ns : int } -> account request
      (** Makes the agent one of [agents], the job's agents in the order of
          their processes from [1], its job's silence bound [silence_ns]
          nanoseconds ([Link.set_silence]). A Join whose seconds,
          [Float.of_int silence_ns /. 1e9], are not [Link.valid_silence], is
          malformed. Its answer is its host's account, once it is connected to
          every other agent. *)
  | Open : string -> account list request
      (** Opens the agent's devices of a kind, such as ["CUDA"]. Its answer
          is their accounts, in the agent's index order. *)
  | Alloc : {
      id : int;
      device : int;
      memory : Rig_edge.memory;
      bytes : int;
    }
      -> bool request
      (** Allocates [bytes] of [device]'s [memory] as [id]: [false] if the
          device lacks the room. *)
  | Map : { id : int; device : int; region : int } -> bool request
      (** Maps the memory [region], of another device of the machine, on
          [device] as [id]: [false] if [device] cannot map it. *)
  | Load : { id : int; binary : string } -> unit request
      (** Loads the program [binary] on the machine's host as [id]. *)
  | Entry : { image : int; name : string } -> int option request
      (** The function [name] of the image [image]: [None] if it has none. *)
  | Rail : {
      id : int;
      peer : process;
      send : Rig_remote_abi.transfer array;
      receive : Rig_remote_abi.transfer array;
    }
      -> unit request
      (** Makes the agent's end of the rail [id] to [peer]: its transfers [send]
          from the agent's machine and [receive] to it. *)
  | Capacity : int -> Rig_edge.capacity option request
      (** The memory of the device [i] as its driver reports it at the agent,
          its [Rig.capacity] there. *)

(** {1:handovers Work} *)

(** The type for the memory on one side of a copy. *)
type side =
  | Region of { id : int; offset : int }
      (** Memory of the agent's machine: the object [id], from its byte
          [offset]. *)
  | Local  (** Memory of the controller's process. *)

(** The type for the parts of a {!handover}, which the agent runs in order. *)
type part =
  | Words of string  (** A run's 32-bit words, little-endian. *)
  | Copy of {
      src : side;
      dst : side;
      width : int;
      rows : int;
      src_pitch : int;
      dst_pitch : int;
    }
      (** A copy of [rows] rows of [width] bytes, row [i] from
          [i * src_pitch] bytes past [src] to [i * dst_pitch] bytes past
          [dst], [src] and [dst] not both [Local]. Each pitch is at least
          [width]. *)
  | Fill of { dst : side; bytes : int; byte : char }
      (** Sets [bytes] bytes of [dst], which is not [Local], to [byte]. *)

type handover = {
  device : int;  (** The device whose work it is. *)
  value : int;  (** The value on its device's timeline it is the work of. *)
  parts : part array;  (** Its work. *)
}
(** The type for handovers: the work of one value on a device's timeline.

    {v
     device (u64), value (u64), parts (u32) and each part:
       0, words (u32) and the words
       1, width (u64), rows (u64), src pitch (u64), dst pitch (u64),
          src side, dst side
       2, bytes (u64), byte (u8), dst side
     side: 0, id (u64), offset (u64)   or   1
    v}

    The bytes of a copy from [Local] follow the handover, and those of a
    copy into [Local] come back in a [bytes] message: [width * rows] bytes,
    its rows one after another. *)

(** {1:commands Commands} *)

(** The type for the messages an agent reads from its controller. *)
type command =
  | Request : 'a request -> command
      (** A request, whose answer the agent sends in the order the requests
          came. *)
  | Handover : handover * Rig_remote_abi.area array -> command
      (** A {!handover} and the bytes of its copies from [Local], one area per
          such copy, its rows one after another, in its parts' order. *)
  | Drop : int -> command
      (** Releases the object [id] once the work submitted before no longer
          needs it. *)
  | Close : command
      (** Ends the job in order, after the work submitted before. *)

(**/**)

val ready :
  Unix.file_descr list ->
  [ `Read | `Write ] ->
  float ->
  Unix.file_descr option
(** [ready fds dir s] is the first of the descriptors [fds], sockets on
    Windows, ready to [dir] within [s] seconds, waiting without bound if [s]
    is negative; [None] once [s] passed. A descriptor in error, or whose peer
    hung up, is ready, so that the call that follows reports it. Unlike
    [Unix.select], it takes descriptors of any number and count.

    Raises [Unix.Unix_error] if the wait fails, [EINTR] included, and
    [Invalid_argument] if [fds] is empty. *)
