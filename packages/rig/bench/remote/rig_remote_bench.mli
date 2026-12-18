(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Loopback agents for the remote and program benchmarks, and the operations
    shared with the two-machine measurement.

    [ask], [echo] and [rail_run] release the runtime while they wait. A negative
    result from [ask] or [echo] is the negated [errno] or, on Windows,
    [WSAGetLastError]. *)

(** {1:sockets Sockets} *)

external tune : Unix.file_descr -> unit = "rig_remote_bench_tune"
(** [tune fd] sets on [fd] the options a link sets on its socket: no delay for
    small segments and, where the system needs an option for it, no SIGPIPE. *)

(** {1:floors Floors} *)

external ask : Unix.file_descr -> Rig_remote_abi.area -> int -> int -> int
  = "rig_remote_bench_ask"
(** [ask fd buf out back] sends [out] bytes of [buf] on [fd] and receives [back]
    into it: [0], [1] if the stream ended, or a negated code. *)

external echo : Unix.file_descr -> Rig_remote_abi.area -> int -> int -> int
  = "rig_remote_bench_echo"
(** [echo fd buf in out] answers each [in] bytes received on [fd] with [out]
    bytes, through [buf], until the stream ends: [1] then, or a negated code. *)

(** {1:rails Rail runs} *)

val rail_run : Rig_remote_abi.end_ -> Rig_remote_abi.end_ -> int -> int
(** [rail_run sender receiver c] advances [sender]'s [ready] to [c] through its
    C function and waits until [receiver]'s [arrived] reaches [c]: [0], or [1]
    if the job failed meanwhile. *)

(** {1:requests Requests} *)

val alloc : bool Rig_remote_proxy.Wire.request
(** [alloc] is the request the rows time: 4 KiB of an agent's device. *)

val request_bytes : int
(** [request_bytes] is the bytes of {!alloc}'s frame: 35. *)

val answer_bytes : int
(** [answer_bytes] is the bytes of its answer's frame: 11. *)

(** {1:agents Loopback agents}

    Start agents one at a time in a dedicated worker. Each start sets [TMPDIR]
    for the process and returns it to OCaml's temporary directory. *)

val on_host : ?agent:string -> (Rig.t -> 'a) -> unit -> 'a * (unit -> unit)
(** [on_host ?agent setup ()] starts a private [rig agent], connects and calls
    [setup host] with its host. [~agent] instead runs the named executable
    beside the bench with no arguments. It must read the key and print the
    listening line as [rig agent] does, and exit when its input ends, even
    before a connection. The result pairs the row's state with its cleanup. A
    failed setup closes both the job and the agent. *)

val finish : 'a * (unit -> unit) -> unit
(** [finish state] closes the job and waits for the agent of [state] to exit. *)

val connect_two : unit -> unit
(** [connect_two ()] starts two agents, connects, closes the job and waits for
    both agents to exit. *)
