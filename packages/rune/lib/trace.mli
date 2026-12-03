(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Interpretations that record a function as a program.

    A {e tracer} is an [Nx.Prim] interpretation whose traced values are a
    program's variables ({!Program}), with a handler of constructs just outside
    it, so that what the handler computes goes to the interpretations around the
    tracer. {!trace} runs a function once over variables of the forms given and
    returns its program and its captures. The trace's {e extent} is the code
    that runs while the function runs. A tracer {e receives} an operation or a
    construct when it takes it instead of letting it run, to record it as an
    equation or, for a call or a custom rule, to run its default inside the
    trace. The four kinds ({!kind}) differ in what they receive.

    Every kind receives an operator ({!Program.Operator}), whatever it reads. A
    map's [Lanes] and [Lane_index] reach a tracer only inside that map. Outside
    it their default raises. The jit and staged tracers answer
    {!Program.Staging} with [true].

    The body, jit and staged tracers record every emission ({!Program.Emit}) of
    their extent, so that the program offers it each time it runs. The tape
    tracer raises [Invalid_argument] for an emission of one of its variables
    while a collect of its probe is open, and drops it otherwise; it passes the
    others on. Every tracer passes {!Program.Open} on, and answers
    {!Program.Within}. *)

type kind =
  | Body
      (** The tracer of a construct's functions. It receives the operations and
          constructs that read its variables, and the constructs whose programs
          emit or hold a callback, whose emissions each run of the body offers
          and whose callbacks it executes. Another that reads none runs at the
          call, under the interpretations around the tracer, so a body holds
          only what depends on its parameters, emits or calls back. A call
          over its variables is recorded as an equation, which runs its default
          ({!Program.Call}) where the program is evaluated. *)
  | Jit
      (** The tracer of a compiled function. It receives every operation and
          construct of its extent, those over constants included, and inlines
          each call. The call runs its default where it was performed
          ({!Program.Evaluate}), which issues the call's equations to the
          tracer. *)
  | Tape
      (** The tracer of the linear part of a function whose other part runs at
          the call, as linearization and reverse mode need. What reads none of
          its variables runs at the call, and the rest is recorded over the
          values it reads. A loop, a switch, a remat or a call over its
          variables is split in two the same way, a call's two parts derived at
          its site ({!Program.derive}). A custom rule over its variables runs
          its primal where it was performed, so that its operations are
          recorded. The tangents of a pullback ({!Program.Linear} without
          [apply]) that read none of its variables are zeros. *)
  | Staged
      (** The tracer of a function whose every operation is recorded, such as a
          remat's function, a switch's branches or a root's [solve]. It receives
          every operation and construct of its extent, as the jit tracer does,
          and records each call as an equation. *)

(** {1:tracing Tracing}

    {e Captures.} A value of another interpretation that an equation or an
    output reads is a {e capture}. The body, staged and tape tracers bind each
    to a parameter after the function's arguments, once per value, and return
    it, so that the construct names it as an operand and its owner sees it. The
    jit tracer raises [Invalid_argument] for one. Where every operation refuses
    the value, the message is {!Nx.Prim.refusal}'s under the trace's name.
    Elsewhere the value's owner is live and the message names it, since a
    compiled function must receive such a value as an argument.

    {e Results.} With [~entry:true], [f] is the function an entry point was
    given: a result that is no value of the trace and that every operation
    refuses raises [Invalid_argument] under [name] ({!Program.returned}), where
    the tracer would bind it as a capture and the program return it as it is.
    Without it (the default) a result is a capture as any other: a
    transformation's own traces return values of interpretations that have
    returned, where they trace again.

    {e Totals.} The body, jit and staged tracers thread each total that their
    extent adds to and that no collect inside the extent takes ({!Program.t}).
    They answer {!Program.Running} with a variable holding the total's running
    value where the call is, the running value in being a parameter, and
    {!Program.Replace} by making the value given the running value, which the
    program returns once the function has returned. The tape tracer raises
    [Invalid_argument] where a running value would become one of its variables,
    as for a tangent added to a total.

    {e Draws.} The body, jit and staged tracers run the function under
    [Nx.Rng.refusing], so a draw without a key raises [Invalid_argument] with a
    message naming the tracer. A tape's draws are those of the code around it,
    since its known part runs at the call. *)

exception Stop_reads
(** Raised by a tape's trace of an iterate whose stop reads a value computed
    from the tape's variables, through its carry or its captures: its number of
    steps depends on them, so it has no transpose. *)

(** How a tracer records the constants its program reads. *)
type constants =
  | Keep
      (** Read once and kept, for a program that outlives the trace, as a
          compiled function's does. *)
  | Inherit  (** As a keeping tracer around the trace records them. *)
  | As_is  (** As they are, by the tracer and every tracer inside it. *)

val trace :
  ?totals:Program.addition array ->
  ?asked:Program.asked list ref ->
  ?constants:constants ->
  ?entry:bool ->
  kind ->
  name:string ->
  Program.form array ->
  (Program.value array -> Program.value array) ->
  Program.t * Program.value array
(** [trace ~totals ~constants ~entry k ~name forms f] is the program of [f] over
    variables of [forms], and its captures, in order. The interpretation is
    named [name] in messages, as ["Rune.scan"]. A total's running value in lies
    where [totals] places it. Without that, it lies where the first value asked
    of it ({!Program.Running}) or added to it lies. [asked] receives, in order,
    each probe [f] asked about ({!Program.Open}), which the tracer passes on,
    and the answer. Raises what [f] raises.

    {e Constants.} With [Keep], the tracer reads each constant once, the first
    time it or a tracer inside its extent meets it, and records a value over
    the constant's arrays, whose memory is shared from then on
    ({!Program.Keeping}). The program then reads those arrays whatever becomes
    of the constant, a donation included. A constant that is dead where the
    trace meets it raises [Invalid_argument] naming [name], met again after
    the first time included. A keeping trace inside another keeps its
    constants as the other does, so that one constant is one value. With
    [Inherit] (the default), a tracer records a constant as a keeping tracer
    around it does, and as it is with none. With [As_is], it and the tracers
    inside it record constants as they are. *)
