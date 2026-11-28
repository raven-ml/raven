(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Fingerprints of the state values reach.

    A fingerprint hashes what a value reaches that may change in place: the
    contents of its mutable blocks, the closures it holds, by code and
    environment, and which blocks it shares. A value whose type holds no mutable
    state ([int], [string], a list or record of such) cannot change, by OCaml's
    type safety, and is not read.

    Only a value bound to a name or in a module may be skipped by its type.
    Below a mutable place, a mutable field or an array element, a write can
    replace an immutable value with another, so the walk reads it for its
    contents. Two such values with equal contents have one fingerprint, though
    [==] between them, which the manual leaves to the implementation, can differ
    from a fresh run's.

    The walk follows a value's type, and reads a private abbreviation as the
    type it abbreviates. At an abstract type that has an {{!observers}observer},
    it calls the observer instead of reading the value; below an abstract type
    without one, and inside closures, where values carry no type, it reads the
    representation, but for the values an observer's {!instances} list, which it
    observes. What the representation does not show (weak arrays, ephemerons,
    continuations, custom blocks other than bigarrays, boxed integers and the
    standard channels) makes a fingerprint {e opaque}: always changed. *)

(** {1:observers Observers} *)

val observe : (Path.t * (Obj.t -> int)) list -> unit
(** [observe observers] makes the walk call [f v], for each [(p, f)] of
    [observers], on each value [v] of the abstract type [p] it reaches, and hash
    the result instead of reading [v]. [f v] changes exactly when the state of
    [v] that results depend on changes. [p] is normalized, as
    {!Env.normalize_type_path} makes it. An observer that raises makes the
    fingerprint opaque.

    A fingerprint also keeps the values it gave observers, weakly, in walk
    order: one equals another only where each holds the same value, by [==], so
    another value of [p] with the same [f v] counts as a change, and so does a
    value the GC collected. Holding them weakly keeps no value alive, nor the
    device memory it holds. *)

val instances : (Path.t * (unit -> Obj.t list)) list -> unit
(** [instances lists] makes the walk observe, for each [(p, f)] of [lists], the
    values [f ()] lists, by identity, wherever it reads one by representation,
    as it observes a value of [p] it reaches by its type. The walk calls each
    [f] before it reads anything. [p] is normalized and has an observer
    ({!observe}); the [lists] of a [p] that has none are ignored. A value no [f]
    lists is read by representation, and so are the values of an [f] that
    raises. *)

(** {1:shapes Shapes} *)

type shape
(** The type for how the walk reads a value of some type. *)

val shape : Env.t -> Types.type_expr -> shape option
(** [shape env ty] is how the walk reads values of type [ty] in [env], or [None]
    when [ty] holds no mutable state. A type it cannot follow, such as a type
    variable, a function or an object, is read by representation. *)

val module_shape : Env.t -> Path.t -> shape option
(** [module_shape env p] is how the walk reads the module [p] in [env], or
    [None] when it holds no mutable state: each value of its signature, its
    modules' included, is read as {!shape} reads a value of its type. A functor
    and a module of an abstract module type are read by representation. *)

val representation : shape
(** [representation] reads a value by its representation alone. *)

(** {1:fingerprints Fingerprints} *)

type fingerprint
(** The type for the fingerprint of one value among others. *)

val fingerprints : (Obj.t option * shape) array -> fingerprint array
(** [fingerprints roots] are the fingerprints of [roots], in one walk over them,
    in order. [None] is a root that the GC collected.

    A root's fingerprint covers what it reaches, except blocks an earlier root
    reached first, which it names by that visit; those blocks' contents and
    readability are in that root's fingerprint. Comparing a root compares the
    roots it names, transitively ({!names}). Fingerprints compare only between
    walks over the same roots in the same order; roots added after them change
    no earlier root's fingerprint.

    The walk calls the lists of {!instances} and empties the minor heap first,
    then runs without allocating on the OCaml heap or running OCaml code; the
    observers run after it. No other thread may run OCaml code meanwhile. While
    another domain runs, the walk does not run and every fingerprint is opaque
    (see {!alone}). *)

val alone : unit -> bool
(** [alone ()] is [true] when no domain but the calling one runs: every other
    domain spawned has terminated, as {!Domain.join} waits for. Another domain
    could run OCaml code during the walk and move a block it reads. *)

val unchanged : was:fingerprint -> fingerprint -> bool
(** [unchanged ~was now] is [true] when the value whose fingerprint was [was] is
    as it was, given its fingerprint [now] in a walk over the same roots with
    the same shapes, apart from the roots it {!names}. A collected value is
    unchanged, since nothing can read it; an opaque one never is. *)

val names : fingerprint -> int list
(** [names f] are the indices of the earlier roots whose first visits [f]'s root
    reached. *)

val opaque : fingerprint -> bool
(** [opaque f] is [true] when the walk could not read all that [f]'s value
    reaches. *)
