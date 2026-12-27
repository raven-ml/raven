(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Launches as programs.

    The kernel that runs a launch's members in parallel, as
    {!Codegen.to_program} states: it calls a body for each member ({!program}),
    members of one kernel sharing one. In instructions a body is the program
    that the member's kernel is alone ({!of_program}). In text it is the
    member's lowered kernel, which takes its hardware indices as parameters
    ({!val-indexed}, {!val-member}).

    On a target with workgroups, member [i] of [nb_i] workgroups and [nt_i]
    threads runs inside a loop of one trip where the workgroup index [g] falls
    in its workgroups and the thread index [l] is not past its threads:

    {v
    g:  0 .. nb_0 - 1 | nb_0 .. nb_0 + nb_1 - 1 | ...
        member 0       member 1
    for r < (o_i <= g < o_i + nb_i && l < nt_i) { member_i (g - o_i + r, l) }
    v}

    In a GPU's instructions the members of one program are one such range of
    workgroups, end to end: one loop calls the program for all of them, which
    finds a member's arguments by the member's number. *)

type indexed
(** The type for lowered kernels whose hardware indices are parameters. *)

val indexed : nargs:int -> Ops.t -> indexed
(** [indexed ~nargs low] is the lowered kernel [low], whose calls pass [nargs]
    arguments, with a parameter for each of its hardware indices, in the slots
    after those of its arguments and parameters.

    Raises [Invalid_argument] if a launch dimension of [low] is symbolic. *)

val sink : indexed -> Ops.t
(** [sink i] is the kernel [i] as a sink, to linearize. *)

type member
(** The type for members: a lowered kernel as a body, and what its calls pass
    it. *)

val member : indexed -> Ops.t -> member
(** [member i body] is the member whose kernel is [i] and whose body is [body],
    the {!Op.Linear} of the instructions of [sink i]. *)

val of_program : nargs:int -> Ops.t -> member
(** [of_program ~nargs prg] is the member that is the compiled program [prg], in
    instructions, whose calls pass [nargs] arguments, then on a GPU its hardware
    indices. The launch's code holds the program's once. *)

val argument_bytes : Ops.t -> int
(** [argument_bytes prg] is the bytes that the arguments of the {!Op.Program}
    [prg] take in a GPU's launch that runs it: those it takes alone, up to a
    multiple of 8. *)

val program :
  Renderer.t -> Ops.t -> member list -> Ops.t * Ops.program_info option
(** [program ren launch members] is the kernel that runs the launch [launch],
    [members] its calls' members, in their order. It holds its estimates and is
    [optimized].

    Where [members] are programs and [ren] a GPU's, it calls each program once,
    with the byte where the program's arguments start among the launch's, then
    the program's indices. The kernel then names no argument, and beside it is
    what the launch takes: the buffers it writes and reads, and its parameters
    in their order. Those are the arguments of each of the program's calls after
    another's, laid as the program alone lays them, from a multiple of 8 bytes;
    one that several calls pass is there for each. The launch sizes are the
    kernel's to say.

    Raises [Invalid_argument] if a member's split is symbolic, or if a program
    cannot run in a GPU's workgroups of the most threads of any
    ({!Isa.t.joins}). *)
