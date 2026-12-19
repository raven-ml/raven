(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Reduces under a uniform gate.

    A reduce whose result is read only where a gate holds need not run where it
    fails: [where (g, Σ, e)] reads [Σ] only where [g] holds, and a store through
    [where (g, i, Invalid)] writes it only there. When some clauses of [g] are
    the same for every thread of a workgroup ({!Uniform.varying}) and known
    outside the reduce, the reduce's outermost serial loop is bounded to run
    only where they hold: a workgroup with nothing to compute skips the loop and
    its loads, and the value it then holds, the reduce's identity, is never
    read.

    {v out[i] = where (fl[i / 64] <> 0 && i % 64 < m, Σ_ρ<n a·b, Invalid) v}

    becomes, [fl[i / 64] <> 0] uniform over a workgroup of 64 rows,

    {v out[i] = where (..., Σ_ρ<where (fl[i / 64] <> 0, n, 0) a·b, Invalid) v}
*)

val lift : Ops.t -> Ops.t
(** [lift sink] is the kernel [sink] with the outermost serial loop of each such
    reduce bounded by the uniform clauses of its gate. It runs after the
    optimisations, which decide what a workgroup holds: a gate of blocks of 64
    rows is uniform over a workgroup of 64 rows and varies over one of 128.

    The result is one that only a selection or a store reads, and that casts and
    arithmetic compute from one reduce that nothing else reads. The loop is the
    reduce's alone: one another reduce runs over too keeps its bound, as does a
    loop that those clauses already bound. *)

val by_memory : Ops.t -> bool
(** [by_memory sink] is whether some optimisations of the kernel [sink] may have
    {!lift} bound a loop by a value that reads memory ({!Ops.bound_loads}), so
    that its trips are what memory holds: whether it does with every value taken
    as uniform. *)
