(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Launches as programs.

    The kernel that runs a launch's members in parallel, as
    {!Codegen.to_program} states. A member's lowered kernel takes its hardware
    indices as parameters ({!val-indexed}), its instructions become a body
    ({!val-member}), and the launch's kernel calls the bodies ({!program}),
    members of one kernel sharing one.

    On a target with workgroups, member [i] of [nb_i] workgroups and [nt_i]
    threads runs inside a loop of one trip where the workgroup index [g] falls
    in its workgroups and the thread index [l] is not past its threads:

    {v
    g:  0 .. nb_0 - 1 | nb_0 .. nb_0 + nb_1 - 1 | ...
        member 0       member 1
    for r < (o_i <= g < o_i + nb_i && l < nt_i) { member_i (g - o_i + r, l) }
    v} *)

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
    instructions, whose calls pass [nargs] arguments. The launch's code holds
    its code as it is. *)

val program : Renderer.t -> Ops.t -> member list -> Ops.t
(** [program ren launch members] is the kernel that runs the launch [launch],
    [members] its calls' members, in their order. It holds its estimates and is
    [optimized].

    Raises [Invalid_argument] if a member's split is symbolic. *)
