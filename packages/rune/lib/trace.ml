(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Program
module P = Nx_kernel.Prog
module Prim = Nx.Prim

type kind = Body | Jit | Tape | Staged

exception Stop_reads

(* A total the program threads: the variable of its running value in, and its
   running value where the trace is. *)
type thread =
  | Thread : {
      total : ('v, 's, 'd) total;
      into : ('v, 's, 'd) Nx.Prim.form;
      var : int;
      mutable now : ('v, 's, 'd) Nx.t;
    }
      -> thread

type constants = Keep | Inherit | As_is

(* How a trace records a constant: as the value a compiled function's trace
   keeps for it ({!Program.Keeping}), or as it is. An inheriting tracer asks
   the first time it meets one. *)
type held = Unasked | Plain | Taken of map

type state = {
  kind : kind;
  name : string;
  mutable constants : held;
  mutable next : int;  (** The next variable's number. *)
  mutable eqns : eqn list;  (** Newest first. *)
  mutable captures : (value * int) list;
      (** Each capture and its variable's number, newest first. *)
  mutable threads : thread list;  (** Newest first. *)
  hints : addition array;
      (** Where a total's running value in lies, where the caller knows. *)
  mutable asked : Program.asked list;
      (** Each probe a site asked about, whether a collect of it was open, each
          map the trace asked about, with its lanes, and whether a
          differentiation was around each root, newest first. *)
}

let fresh st i form =
  let n = st.next in
  st.next <- n + 1;
  Nx.Prim.traced i form (Var n)

(* The number of [x]'s variable, if [x] is a capture already. *)
let captured st x =
  List.find_map (fun (y, n) -> if same y x then Some n else None) st.captures

(* The function by which a compiled function's trace keeps each constant: a
   value over its arrays, read the first time the trace meets it, so that the
   program reads them however long it lives, whatever becomes of the constant.
   A dead constant raises naming [name], met again too: a value the trace read
   and the function then donated raises where the trace meets it next other
   than through an operation, as a result or a loop's init. A value kept is
   its own, so that a program the trace evaluates again keeps its constants
   as they are. *)
let taking ~name =
  let taken = ref [] in
  let f (type v s d) (x : (v, s, d) Nx.t) : (v, s, d) Nx.t =
    match List.find_opt (fun (y, _) -> same y (V x)) !taken with
    | Some (_, t) ->
        let t = like x t in
        if t != x then ignore (Nx.Repr.shards ~by:name x);
        t
    | None ->
        let arrays = Nx.Repr.shards ~by:name x in
        let t = Nx.Repr.of_shards (Nx.placement x) arrays in
        taken := (V t, V t) :: (V x, V t) :: !taken;
        t
  in
  { f }

(* [x], a constant, as [st]'s program records it. *)
let rec constant : type v s d. state -> (v, s, d) Nx.t -> (v, s, d) Nx.t =
 fun st x ->
  match st.constants with
  | Taken m -> m.f x
  | Plain -> x
  | Unasked ->
      st.constants <- (match keeping () with Some m -> Taken m | None -> Plain);
      constant st x

(* A compiled function's program holds its own variables and constants, so its
   trace refuses [x], a value that [o] owns. Every operation refuses [x] too
   where [o] has returned or is inert, or [x] has ended: the message is then
   nx's, under the function's name. Elsewhere [o] is live and the message names
   it: around the trace, as it mostly is, its caller can pass [x] instead. *)
let refuse st o x =
  match Nx.Prim.refusal ~by:st.name x with
  | Some message -> invalid_arg message
  | None ->
      invalid_arg
        (Printf.sprintf
           "%s: the function captures a value %s traces; pass it as an argument"
           st.name (Nx.Prim.named o))

(* [x] as an equation of [i]'s reads it: [i]'s variable, a constant, or the
   variable of a capture. *)
let operand (type v s d) st i (x : (v, s, d) Nx.t) : (v, s, d) Nx.t =
  match Nx.Prim.owner x with
  | None -> constant st x
  | Some j when j == i -> x
  | Some o -> (
      match st.kind with
      | Jit -> refuse st o x
      | Body | Tape | Staged -> (
          match captured st (V x) with
          | Some n -> Nx.Prim.traced i (Nx.Prim.form x) (Var n)
          | None ->
              st.captures <- (V x, st.next) :: st.captures;
              fresh st i (Nx.Prim.form x)))

let record_op (type r) st i ~by (op : r Nx.Prim.t) : r =
  let op = Nx.Prim.map (fun x -> operand st i x) op in
  (* The results take the variables from [base] on, [st.next] past the last
     made. *)
  let base = st.next in
  let r =
    Nx.Prim.results ~by
      (fun k form ->
        st.next <- Int.max st.next (base + k + 1);
        Nx.Prim.traced i form (Var (base + k)))
      op
  in
  st.eqns <- Op { by; op; base } :: st.eqns;
  r

(* Partial evaluation

   The tape tracer records only what reads its variables. A loop's outputs that
   read none of them compute at the call, outward, over the loads they read; the
   others are recorded over theirs, the values they recompute. *)

let owns i x = match Nx.Prim.owner x with Some j -> j == i | None -> false

let load_owned i : 'd Prim.load -> bool = function
  | Plain x -> owns i x
  | Padded { x; _ } -> owns i x

(* Outputs [outs] of a program over the loads they read, the loads [kept]. *)
type part = { prog : P.t; outs : int array; kept : int array }

(* [anchor], where the outputs read no load, is kept all the same: a load they
   lie beside. *)
let part ?anchor (p : P.t) outs =
  let keep = Scalar.reads p ~outs in
  (match anchor with
  | Some j when not (Array.mem true keep) -> keep.(j) <- true
  | _ -> ());
  let kept =
    Array.of_list
      (List.filter (fun j -> keep.(j)) (List.init (Array.length keep) Fun.id))
  in
  { prog = Scalar.prune p ~keep ~outs; outs; kept }

(* A program's outputs split by whether they read a load of [mask]:
   [unknown.(k)] for output [k], and the parts of each side, where it has
   outputs. A known part that reads no load keeps the first load the tape does
   not own, where there is one, so that it computes at the call beside it: a
   constant beside a tangent stays a constant. *)
type plan = {
  unknown : bool array;
  known : part option;
  recorded : part option;
}

let plan (p : P.t) owned =
  let deps = Scalar.depends p owned in
  let unknown = Array.map (fun o -> deps.(o)) (Iarray.to_array p.outs) in
  let anchor = Array.find_index not owned in
  let side flag =
    let outs =
      List.filter
        (fun k -> unknown.(k) = flag)
        (List.init (Array.length unknown) Fun.id)
    in
    let anchor = if flag then None else anchor in
    match outs with
    | [] -> None
    | outs -> Some (part ?anchor p (Array.of_list outs))
  in
  { unknown; known = side false; recorded = side true }

(* Plans by their program and its owned loads. *)
let plans = Memo.create ()
let make_plan (k : Memo.key) = plan k.prog (Memo.operands k)

let plan_of i (p : P.t) (loads : 'd Prim.load iarray) =
  let n = Iarray.length loads in
  if not (Memo.fits n) then
    plan p (Array.init n (fun j -> load_owned i (Iarray.get loads j)))
  else
    let m = ref 0 in
    for j = n - 1 downto 0 do
      m := (!m lsl 1) lor Bool.to_int (load_owned i (Iarray.get loads j))
    done;
    Memo.plain plans p !m ~make:make_plan

let kept part loads =
  Iarray.init (Array.length part.kept) (fun j -> Iarray.get loads part.kept.(j))

(* A map's outputs split in two maps' and how their results give its own. *)
type ('d, 'r) outs_split =
  | O :
      ('d, 'k) Prim.outs * ('d, 'u) Prim.outs * ('k -> 'u -> 'r)
      -> ('d, 'r) outs_split

let rec split_outs : type d r.
    (d, r) Prim.outs -> bool array -> int -> (d, r) outs_split =
 fun outs unknown k ->
  match outs with
  | [] -> O ([], [], fun () () -> ())
  | dt :: rest ->
      let (O (ko, uo, f)) = split_outs rest unknown (k + 1) in
      if unknown.(k) then O (ko, dt :: uo, fun kr (y, ur) -> (y, f kr ur))
      else O (dt :: ko, uo, fun (y, kr) ur -> (y, f kr ur))

(* A reduction's reductions split likewise, each renumbered to its side's
   program by [index]. *)
type ('d, 'r) reds_split =
  | R :
      ('d, 'k) Prim.reductions * ('d, 'u) Prim.reductions * ('k -> 'u -> 'r)
      -> ('d, 'r) reds_split

let output : type d a. (d, a) Prim.reduction -> int = function
  | Monoid (_, k, _) | Logsumexp (k, _) | Moments (k, _) | Arg (_, k, _) -> k

let renumber : type d a. int -> (d, a) Prim.reduction -> (d, a) Prim.reduction =
 fun k -> function
  | Monoid (m, _, dt) -> Monoid (m, k, dt)
  | Logsumexp (_, dt) -> Logsumexp (k, dt)
  | Moments (_, dt) -> Moments (k, dt)
  | Arg (e, _, dt) -> Arg (e, k, dt)

let rec split_reds : type d r.
    (d, r) Prim.reductions -> bool array -> (int -> int) -> (d, r) reds_split =
 fun rs unknown index ->
  match rs with
  | [] -> R ([], [], fun () () -> ())
  | r :: rest ->
      let (R (kr, ur, f)) = split_reds rest unknown index in
      let k = output r in
      let r = renumber (index k) r in
      if unknown.(k) then R (kr, r :: ur, fun kv (y, uv) -> (y, f kv uv))
      else R (r :: kr, ur, fun (y, kv) uv -> (y, f kv uv))

(* The position of each output of [part] among its outputs. *)
let positions n = function
  | None -> Array.make n (-1)
  | Some part ->
      let a = Array.make n (-1) in
      Array.iteri (fun i o -> a.(o) <- i) part.outs;
      a

(* Where a map's known part lies: a part that reads no load is a creation, at
   the map's own placement where it has no loads, else whole beside its first
   load. *)
let known_at part (loads : 'd Prim.load iarray) at : 'd Nx.Placement.t option =
  if Array.length part.kept > 0 then None
  else if Iarray.length loads = 0 then at
  else
    match Iarray.get loads 0 with
    | Plain x -> Some (Nx.beside x)
    | Padded { x; _ } -> Some (Nx.beside x)

let map_parts (type d r) st i ~by layout prog (outs : (d, r) Prim.outs)
    (loads : d Prim.load iarray) at : r =
  let plan = plan_of i prog loads in
  match (outs, plan.known, plan.recorded) with
  | [ a; b ], Some k, Some u when not plan.unknown.(0) ->
      (* A primal and its tangent, as forward mode makes them: without the
         general split. *)
      let y, () =
        Prim.eval ~by
          (Map
             {
               layout;
               prog = k.prog;
               outs = [ a ];
               loads = kept k loads;
               at = known_at k loads at;
             })
      in
      let t, () =
        record_op st i ~by
          (Map
             {
               layout;
               prog = u.prog;
               outs = [ b ];
               loads = kept u loads;
               at = None;
             })
      in
      (y, (t, ()))
  | _ ->
      let (O (ko, uo, f)) = split_outs outs plan.unknown 0 in
      let known : type k. (d, k) Prim.outs -> k = function
        | [] -> ()
        | _ :: _ as ko ->
            let part = Option.get plan.known in
            Prim.eval ~by
              (Map
                 {
                   layout;
                   prog = part.prog;
                   outs = ko;
                   loads = kept part loads;
                   at = known_at part loads at;
                 })
      in
      let recorded : type u. (d, u) Prim.outs -> u = function
        | [] -> ()
        | _ :: _ as uo ->
            let part = Option.get plan.recorded in
            record_op st i ~by
              (Map
                 {
                   layout;
                   prog = part.prog;
                   outs = uo;
                   loads = kept part loads;
                   at = None;
                 })
      in
      let kr = known ko in
      f kr (recorded uo)

(* Where a reduction's or a scan's known part lies: one that reads no load
   at the loop's own placement where it has no loads, else where it would over
   its first load, which the tape may own: at that load's placement, no sum, or
   whole beside a padded one, whose placement cuts the load's own shape. So a
   constant the tape's loads do not feed stays a constant. *)
let loop_at part (loads : 'd Prim.load iarray) at : 'd Nx.Placement.t option =
  if Array.length part.kept > 0 then None
  else if Iarray.length loads = 0 then at
  else
    match Iarray.get loads 0 with
    | Plain x -> Some (Nx.Placement.closed (Nx.placement x))
    | Padded { x; _ } -> Some (Nx.beside x)

let reduce_parts (type d r) st i ~by layout axes prog
    (reductions : (d, r) Prim.reductions) (loads : d Prim.load iarray) at : r =
  let plan = plan_of i prog loads in
  let n = Array.length plan.unknown in
  let k_at = positions n plan.known and u_at = positions n plan.recorded in
  let index k = if plan.unknown.(k) then u_at.(k) else k_at.(k) in
  let (R (kr, ur, f)) = split_reds reductions plan.unknown index in
  let known : type k. (d, k) Prim.reductions -> k = function
    | [] -> ()
    | _ :: _ as kr ->
        let part = Option.get plan.known in
        Prim.eval ~by
          (Reduce
             {
               layout;
               axes;
               prog = part.prog;
               reductions = kr;
               loads = kept part loads;
               at = loop_at part loads at;
             })
  in
  let recorded : type u. (d, u) Prim.reductions -> u = function
    | [] -> ()
    | _ :: _ as ur ->
        let part = Option.get plan.recorded in
        record_op st i ~by
          (Reduce
             {
               layout;
               axes;
               prog = part.prog;
               reductions = ur;
               loads = kept part loads;
               at = None;
             })
  in
  let kv = known kr in
  f kv (recorded ur)

let scan_part (type d r) st i ~by layout axis prog
    (reduction : (d, r) Prim.reduction) (loads : d Prim.load iarray)
    (carry : d Prim.any option) at : r =
  let plan = plan_of i prog loads in
  let carried = match carry with Some (Any c) -> owns i c | None -> false in
  if carried || plan.unknown.(output reduction) then
    record_op st i ~by
      (Scan { layout; axis; prog; reduction; loads; carry; at })
  else
    let part = Option.get plan.known in
    let index = positions (Array.length plan.unknown) plan.known in
    let reduction = renumber index.(output reduction) reduction in
    (* A known part of no load from a carry lies where the carry does. *)
    let at =
      match (carry, loop_at part loads at) with
      | Some (Any c), Some _ -> Some (Nx.placement c)
      | _, at -> at
    in
    Prim.eval ~by
      (Scan
         {
           layout;
           axis;
           prog = part.prog;
           reduction;
           loads = kept part loads;
           carry;
           at;
         })

let rule (type r) st i ~by (op : r Nx.Prim.t) : r =
  match (st.kind, op) with
  | Tape, Map { layout; prog; outs; loads; at } ->
      map_parts st i ~by layout prog outs loads at
  | Tape, Reduce { layout; axes; prog; reductions; loads; at } ->
      reduce_parts st i ~by layout axes prog reductions loads at
  | Tape, Scan { layout; axis; prog; reduction; loads; carry; at } ->
      scan_part st i ~by layout axis prog reduction loads carry at
  (* A program holds a range gather as the gather at its positions, which
     the compiler lowers; a tape keeps the operation, so that a derivative
     builds no position on it ({!Ranges}). *)
  | (Body | Jit | Staged), Gather_ranges { size; starts; ends; x } ->
      Ranges.compose
        { eval = (fun op -> record_op st i ~by op) }
        ~size starts ends x
  | _ -> record_op st i ~by op

let owned i (V x) = owns i x

(* The lanes of the map named [a] around the tracer, recorded as a question the
   trace asked. The handler runs outside its own extent, so its own answer to
   [Bound] does not see this one. *)
let lanes_around st a =
  let n = bound a in
  st.asked <- Bound_asked (a, n) :: st.asked;
  n

(* Whether [i]'s handler answers [c]: a construct over its variables, or any of
   the extent of a tracer that stages every operation. A map's operation with no
   such map around is left to its default, which raises. An addition no running
   value takes reaches only a tape, which refuses it: the others answer for the
   totals' running values ({!thread}) and record the additions to them. A body
   answers a construct whose programs emit or hold a callback, as it records an
   emission: each run of the body offers its emissions and executes its
   callbacks. *)
let claims st i = function
  | Add (_, x) -> st.kind = Tape && owns i x
  (* An abstract operator is recorded, to be filled in, whatever it reads. *)
  | Operator _ -> true
  | (Lanes (a, _) | Lane_index (a, _, _)) when lanes_around st a = None -> false
  | c ->
      st.kind = Jit || st.kind = Staged
      || List.exists (owned i) (operands c)
      || st.kind = Body
         && List.exists
              (fun (p : Program.t) -> p.emits || Program.holds Program.calls p)
              (Program.carried c)

(* The running value of [t] at the shape of [f] where the trace is: its
   thread's, made where the trace has none, its running value in a parameter of
   [f]'s shape. The parameter lies where the trace's hints place it, as a jit
   does where a call found the running value, and otherwise where [f], the first
   addition, does. *)
let thread (type v s d) st i (t : (v, s, d) total) (f : (v, s, d) Nx.Prim.form)
    : (v, s, d) Nx.t =
  let shape = Iarray.to_array (Nx_array.Layout.shape f.layout) in
  let rec find : thread list -> (v, s, d) Nx.t option = function
    | [] -> None
    | Thread th :: rest -> (
        match same_total th.total th.into.placement t f.placement with
        | Some Type.Equal
          when Iarray.to_array (Nx_array.Layout.shape th.into.layout) = shape ->
            Some th.now
        | _ -> find rest)
  in
  match find st.threads with
  | Some x -> x
  | None ->
      let rec hinted : addition list -> d Nx.Placement.t option = function
        | [] -> None
        | Addition (u, into, _) :: rest -> (
            match same_total u into.placement t f.placement with
            | Some Type.Equal
              when Iarray.to_array (Nx_array.Layout.shape into.layout) = shape
              ->
                Some into.placement
            | _ -> hinted rest)
      in
      let placement =
        match hinted (Array.to_list st.hints) with
        | Some p -> p
        | None -> f.placement
      in
      let into =
        {
          f with
          layout = Nx_array.Layout.contiguous (Iarray.of_array shape);
          placement;
        }
      in
      let var = st.next in
      let now = fresh st i into in
      st.threads <- Thread { total = t; into; var; now } :: st.threads;
      now

(* Where the trace holds a running value of [t] on [p]'s set. *)
let placement_of (type v s d) st (t : (v, s, d) total) (p : d Nx.Placement.t) :
    d Nx.Placement.t option =
  let rec go : thread list -> d Nx.Placement.t option = function
    | [] -> None
    | Thread th :: rest -> (
        match same_total th.total th.into.placement t p with
        | Some Type.Equal -> Some (Nx.placement th.now)
        | None -> go rest)
  in
  go st.threads

(* [t]'s running value asked at [f] becomes [x], [x] as the trace reads it,
   at whatever form [x] has. *)
let replace (type v s d) st i (t : (v, s, d) total)
    (f : (v, s, d) Nx.Prim.form) (x : (v, s, d) Nx.t) =
  let shape = Iarray.to_array (Nx_array.Layout.shape f.layout) in
  let rec find = function
    | [] ->
        invalid_arg "Rune: a running value of a total the trace does not hold"
    | Thread th :: rest -> (
        match same_total th.total th.into.placement t f.placement with
        | Some Type.Equal
          when Iarray.to_array (Nx_array.Layout.shape th.into.layout) = shape ->
            th.now <- operand st i x
        | _ -> find rest)
  in
  find st.threads

let record st i = function
  | Add _ -> invalid_arg (st.name ^ ": a tangent is added to a total")
  | c ->
      let c = map_operands { f = (fun x -> operand st i x) } c in
      let forms = forms c in
      let base = st.next in
      let r = Array.map (fun (F f) -> V (fresh st i f)) forms in
      st.eqns <- Do { c; base } :: st.eqns;
      r

(* Partial evaluation of programs

   The tape tracer splits a loop or a remat over its variables as it splits a
   map: what reads none of them computes at the call, the rest is recorded. *)

let nots = Array.map not

(* Residuals

   A construct's known part returns the values its linear part reads, its
   residuals. A residual that movements or bitcasts make of another value, which
   compute nothing, is read through them from a value the known part keeps, and
   the linear part makes the rest of it. Each residual's movements take it from
   the smallest value they pass through, the first of equals, and the residual
   is read at the first value on its way that some residual is read at. Where
   the values read of one value sum to at least its bytes, its residuals are
   read at it instead. So a step that reads [w] and its transpose keeps [w]
   once, one that reads a broadcast of a sum keeps the sum, one that reads a row
   of a value it computes, and nothing else of it, keeps the row, and one that
   reads two overlapping halves of a value keeps the value. A kept value smaller
   than the value its movements start from is stored afresh, as a view of it
   would keep that value. A placement moves data between devices, so a value
   placed is kept where it is read.

   A construct reads a constant in place, through the links from it. It reads in
   place an argument of its known part that the trace around holds, and the
   trace around makes the value read of it, through the links to that value
   ({!through}), so that the construct around keeps the fewest bytes by the same
   rule: a switch in a scan's step that reads a row of a value the step computes
   makes the scan keep the row. *)

(* Where a linear part reads a residual from: argument [k] of the known part
   through [links], made in the scope around the construct, or the [k]th value
   the known part keeps. *)
type source = Param of int * (string * Program.link) list | Kept of int

(* What a known part keeps for its residuals: the values it keeps, each once,
   with the name of the movement or bitcast that makes one, which it stores
   afresh; the arguments the linear part reads, each once, and each one's value
   in the known part; each residual's origin and the links that make it from
   there; and whether a residual is read through a link, so that the equations
   making it from its origin may be dead. *)
type residuals = {
  kept : (value * string option) array;
  sources : source array;
  points : value array;
  reads : (Program.origin * (string * Program.link) list) array;
  moves : bool;
}

(* The movement or bitcast that makes [p]'s variable [n], with its name, and its
   operand. [p]'s bases increase, so a binary search finds the equation. *)
let link_of (p : Program.t) n =
  let base = function Op { base; _ } | Do { base; _ } -> base in
  let rec after lo hi =
    if lo >= hi then lo
    else
      let mid = (lo + hi) / 2 in
      if base p.eqns.(mid) <= n then after (mid + 1) hi else after lo mid
  in
  let i = after 0 (Array.length p.eqns) - 1 in
  if i < 0 then None
  else
    match p.eqns.(i) with
    | Op { by; op = Move (mv, x); base } when base = n ->
        Some ((by, Program.Moved mv), V x)
    | Op { by; op = Bitcast (dt, x); base } when base = n ->
        Some ((by, Program.Bitcast dt), V x)
    | Op _ | Do _ -> None

(* [residuals kprog ~first ~count ~in_place] reads [kprog]'s results [first] to
   [first + count - 1], its residuals, where [in_place k] says whether the
   linear part reads [kprog]'s argument [k] where it lies, through the links
   that make the value read of it. *)
let residuals (kprog : Program.t) ~first ~count ~in_place =
  let owner = kprog.owner in
  let link n = link_of kprog n in
  let params = kprog.params in
  let np = Array.length params in
  (* A traced program's arguments are its first variables; otherwise a table
     finds them. *)
  let param =
    let rec first k = k = np || (params.(k) = k && first (k + 1)) in
    if first 0 then fun n -> if n >= 0 && n < np then n else -1
    else begin
      let at = Hashtbl.create np in
      Array.iteri (fun k n -> Hashtbl.replace at n k) params;
      fun n -> Option.value (Hashtbl.find_opt at n) ~default:(-1)
    end
  in
  let var (V x) =
    match Nx.Prim.payload owner x with
    | Some (Var n) -> n
    | None -> -1
    | Some _ -> invalid_arg "Rune: a construct's residual"
  in
  let free v = var v < 0 in
  let lies v =
    let k = param (var v) in
    k >= 0 && in_place k
  in
  let bits (V x) =
    Array.fold_left ( * ) (Nx.Dtype.bits (Nx.dtype x)) (Nx.shape x)
  in
  (* The values a residual's links pass through, the first the one they start
     from, each with its bits and the links from it to the residual. *)
  let chain v =
    let rec go v links acc =
      let acc = (v, bits v, links) :: acc in
      match link (var v) with
      | Some (l, y) -> go y (l :: links) acc
      | None -> acc
    in
    go v [] []
  in
  let chains = Array.init count (fun j -> chain kprog.outputs.(first + j)) in
  let start c =
    let v, _, _ = List.hd c in
    v
  and start_bits c =
    let _, b, _ = List.hd c in
    b
  in
  (* Each chain's smallest value, the first of equals. *)
  let rec smallest v b = function
    | [] -> v
    | (w, n, _) :: rest ->
        if n < b then smallest w n rest else smallest v b rest
  in
  let smallest c = smallest (start c) (start_bits c) c in
  let chosen = Hashtbl.create count in
  Array.iter
    (fun c ->
      if not (free (start c)) then Hashtbl.replace chosen (var (smallest c)) ())
    chains;
  let reads =
    Array.map
      (fun c ->
        if free (start c) then List.hd c
        else List.find (fun (v, _, _) -> Hashtbl.mem chosen (var v)) c)
      chains
  in
  (* The bytes read of each value chains start from. *)
  let total = Hashtbl.create count and counted = Hashtbl.create count in
  Array.iteri
    (fun j c ->
      let v, b, _ = reads.(j) in
      if (not (free (start c))) && not (Hashtbl.mem counted (var v)) then begin
        Hashtbl.replace counted (var v) ();
        let n = var (start c) in
        let t = Option.value (Hashtbl.find_opt total n) ~default:0 in
        Hashtbl.replace total n (t + b)
      end)
    chains;
  let reads =
    Array.mapi
      (fun j c ->
        match Hashtbl.find_opt total (var (start c)) with
        | Some t when t >= start_bits c -> List.hd c
        | Some _ | None -> reads.(j))
      chains
  in
  (* Each value read once, a constant read as itself, and an argument read in
     place through the links from it. *)
  let at = Hashtbl.create count in
  let sources = ref [] and points = ref [] and kept = ref [] in
  let nsources = ref 0 and nkept = ref 0 in
  let moves = ref false in
  let reads =
    Array.mapi
      (fun j (v, _, links) ->
        let c = chains.(j) in
        if links <> [] || (lies (start c) && var v <> var (start c)) then
          moves := true;
        let n = var v in
        if n < 0 then (Program.Value v, links)
        else
          match Hashtbl.find_opt at n with
          | Some s -> (Program.Arg s, links)
          | None ->
              let s = !nsources in
              incr nsources;
              Hashtbl.replace at n s;
              let source =
                if lies (start c) then begin
                  let _, _, all = List.hd c in
                  let before = List.length all - List.length links in
                  Param
                    ( param (var (start c)),
                      List.filteri (fun i _ -> i < before) all )
                end
                else begin
                  let k = !nkept in
                  incr nkept;
                  let by = Option.map (fun ((by, _), _) -> by) (link n) in
                  kept := (v, by) :: !kept;
                  Kept k
                end
              in
              sources := source :: !sources;
              points := v :: !points;
              (Program.Arg s, links))
      reads
  in
  let array l = Array.of_list (List.rev l) in
  {
    kept = array !kept;
    sources = array !sources;
    points = array !points;
    reads;
    moves = !moves;
  }

(* The copies that store afresh each value of [kept] a movement or bitcast
   makes, as [kprog]'s equations after its own and its variable count after
   them, and the values [kprog] returns for [kept]. *)
let store (kprog : Program.t) kept =
  let owner = kprog.owner in
  let copies = ref [] and slots = ref kprog.slots in
  let stored =
    Array.map
      (fun ((V x as v), by) ->
        match by with
        | None -> v
        | Some by ->
            let base = !slots in
            incr slots;
            let op = Nx.Prim.Copy x in
            let y =
              Nx.Prim.results ~by
                (fun _ form -> Nx.Prim.traced owner form (Var base))
                op
            in
            copies := Op { by; op; base } :: !copies;
            V y)
      kept
  in
  ((List.rev !copies, !slots), stored)

(* The forms of the arguments the linear part reads, given the values the known
   part returns for [r]'s kept ones. *)
let arg_forms r stored =
  Array.mapi
    (fun s -> function
      | Param _ -> form r.points.(s) | Kept k -> form stored.(k))
    r.sources

(* [v] through each of [links] in turn, made in the trace around a construct, so
   that the residuals of that trace's own construct keep the fewest bytes of
   them. With [rows], [v] stacks rows along its leading axis, and each row is
   taken through [links]. *)
let through ~rows v links =
  let move by mv (V x) = V (Prim.eval ~by (Move (mv, x))) in
  List.fold_left
    (fun (V x as v) (by, link) ->
      match link with
      | Program.Moved mv when rows ->
          List.fold_left
            (fun v m -> move by m v)
            v
            (Loops.lifted (Nx.dim 0 x) ~rank:(Nx.ndim x - 1) mv)
      | Moved mv -> move by mv v
      | Bitcast dt -> V (Prim.eval ~by (Bitcast (dt, x))))
    v links

(* Whether two lists of links make the same value of one value. *)
let same_links a b =
  let same (_, l) (_, l') =
    match (l, l') with
    | Program.Moved m, Program.Moved m' -> m = m'
    | Bitcast d, Bitcast d' -> Nx.Dtype.equal d d'
    | Moved _, Bitcast _ | Bitcast _, Moved _ -> false
  in
  List.equal same a b

(* [p] with [copies] after its equations ({!store}), returning [outputs] in its
   results' place, its running values out after them. Its equations are pruned
   where they may be dead: where [moves] says a residual is read through a link,
   or where copies are made. *)
let returning ?copies ~moves (p : Program.t) outputs =
  let eqns, slots = Option.value copies ~default:([], p.slots) in
  let na = Array.length p.adds and n = Array.length p.outputs in
  (* Where [outputs] are among [p]'s, found by variable, as a switch renames the
     values a branch keeps. *)
  let var (V x) =
    match Nx.Prim.payload p.owner x with Some (Var m) -> m | _ -> -1
  in
  let index v =
    let m = var v in
    let rec go k =
      if k = n - na then -1
      else
        let u = p.outputs.(k) in
        if u == v || (m >= 0 && var u = m) then k else go (k + 1)
    in
    go 0
  in
  let at = Array.map index outputs in
  if eqns = [] && Array.for_all (fun k -> k >= 0) at then
    if moves then Program.prune p ~outputs:at else Program.select p ~outputs:at
  else
    let all = Array.append outputs (Array.sub p.outputs (n - na) na) in
    Program.prune
      (Program.make ~owner:p.owner ~params:p.params
         (Array.fold_right List.cons p.eqns eqns)
         ~outputs:all ~adds:p.adds ~slots)
      ~outputs:(Array.init (Array.length outputs) Fun.id)

let rec answer st i c =
  match (st.kind, c) with
  | Tape, Scan { step; length; trips; reverse; stop; init; xs; captures; seeds }
    ->
      scan_parts st i step ~length ~trips ~reverse ~stop ~init ~xs ~captures
        ~seeds
  | Tape, Remat { body; args; seeds; _ } -> remat_parts st i body args ~seeds
  | Tape, Call { body; args; site; seeds } ->
      call_parts st i body args site ~seeds
  | Tape, Switch _ -> switch_parts st i c
  (* A tape's variables are linear, as a transpose traces them: a callback over
     one has no transpose. *)
  | Tape, Callback _ ->
      invalid_arg
        ("Rune.callback: " ^ st.name
       ^ " tracks an argument of a call with a float result; a custom rule \
          around the call gives its derivative")
  | _ -> record st i c

(* A scan over the tape's variables is two scans, as JAX's partial evaluation of
   a scan gives: a known scan, computed at the call, of the carries and outputs
   that read none of them, which stacks the step's residuals as more outputs;
   and a recorded linear scan of the others, reading the residuals as rows. A
   carry is unknown where its init is or where the step makes it so, a fixpoint.

   A capture or a row of the step is read where it lies, and the known scan
   stacks each other value the linear step reads its residuals from
   ({!residuals}).

   A stopped scan's flag is a known carry: its known scan stops, and its linear
   scan runs the rows of the steps taken. The stacks hold those steps where the
   known scan runs at the call, its operands no tracer's and no map read in its
   step; and otherwise [length] rows. *)
and scan_parts st i (step : Program.t) ~length ~trips ~reverse ~stop ~init ~xs
    ~captures ~seeds =
  let name = st.name in
  let nc = Array.length init and nx = Array.length xs in
  let ny = Array.length step.outputs - nc - Array.length step.adds in
  let ux = Array.map (owned i) xs and ucap = Array.map (owned i) captures in
  let rows = Array.map Loops.row xs and cforms = Array.map form captures in
  let rec fix u (cf : form array) =
    let gained = Array.make nc false and uy = ref [||] in
    let tape = ref None in
    let kforms =
      Array.concat
        [
          Loops.pick (nots u) cf;
          Loops.pick (nots ux) rows;
          Loops.pick (nots ucap) cforms;
        ]
    and uforms =
      Array.concat
        [ Loops.pick u cf; Loops.pick ux rows; Loops.pick ucap cforms ]
    in
    let count m = Array.length (Loops.pick m m) in
    let known kvs =
      match
        Loops.split
          [ nc - count u; nx - count ux; Array.length captures - count ucap ]
          kvs
      with
      | [ kc; kr; kk ] ->
          let stash = ref [||] in
          let p, res =
            trace_in Tape ~name uforms (fun inner uvs ->
                match Loops.split [ count u; count ux; count ucap ] uvs with
                | [ uc; ur; uk ] ->
                    let args =
                      Array.concat
                        [
                          Loops.merge u uc kc;
                          Loops.merge ux ur kr;
                          Loops.merge ucap uk kk;
                        ]
                    in
                    (* The totals' running values are the known trace's: a
                       tangent added to one raises as it is handed back. *)
                    let out =
                      threaded step (fun totals -> eval ~totals step args)
                    in
                    let mine (V y) = owns inner y in
                    let c = Array.sub out 0 nc and y = Array.sub out nc ny in
                    Array.iteri
                      (fun k v -> gained.(k) <- (not u.(k)) && mine v)
                      c;
                    uy := Array.map mine y;
                    (* A carry that gained a variable is traced again: its known
                       output stands in meanwhile. *)
                    let kc' =
                      Array.mapi
                        (fun k v -> if gained.(k) then args.(k) else v)
                        c
                    in
                    stash :=
                      Array.append
                        (Loops.pick (nots u) kc')
                        (Loops.pick (nots !uy) y);
                    Array.append (Loops.pick u c) (Loops.pick !uy y)
                | _ -> invalid_arg "Rune: a scan's parts")
          in
          tape := Some p;
          Array.append !stash res
      | _ -> invalid_arg "Rune: a scan's parts"
    in
    let kprog, own = trace Body ~name kforms known in
    if Array.exists Fun.id gained then fix (Array.map2 ( || ) u gained) cf
    else (u, !uy, kprog, own, Option.get !tape)
  in
  let u = Array.map (owned i) init in
  let u, uy, kprog, own, tape = fix u (Array.map form init) in
  let ku = nots u and kuy = nots uy in
  let kcaps = Loops.pick (nots ucap) captures in
  let kxs = Loops.pick (nots ux) xs in
  let kinit = Loops.pick ku init in
  let nkc = Array.length kinit and nky = Array.length (Loops.pick kuy kuy) in
  let nkx = Array.length kxs and whole = Array.append kcaps own in
  (* A row or a capture is read where it lies, through movements the trace
     around makes; a carry, which each step changes, is stacked. *)
  let r =
    residuals kprog ~first:(nkc + nky)
      ~count:(Array.length kprog.outputs - nkc - nky - Array.length kprog.adds)
      ~in_place:(fun k -> k >= nkc)
  in
  let copies, kept = store kprog r.kept in
  let sources = r.sources and forms = arg_forms r kept in
  let kprog =
    returning ~copies ~moves:r.moves kprog
      (Array.append (Array.sub kprog.outputs 0 (nkc + nky)) kept)
  in
  let nst = Array.length kept in
  (* The known carry that is carry [j]. *)
  let known j =
    let before = Array.sub ku 0 j in
    Array.length (Loops.pick before before)
  in
  let kstop =
    Option.map
      (fun (s : stop) ->
        if u.(s.flag) then raise Stop_reads;
        let rows =
          match s.rows with
          | Some r -> r
          | None ->
              let untraced (V x) = Option.is_none (Nx.Prim.owner x) in
              if
                Array.for_all untraced
                  (Array.concat [ kinit; kcaps; own; seeds ])
                && (not (staging ()))
                && not (reads_lanes kprog)
              then Taken
              else Max
        in
        {
          s with
          flag = known s.flag;
          rows = Some rows;
          stopped = Option.map known s.stopped;
        })
      stop
  in
  let kr =
    perform
      (Scan
         {
           step = kprog;
           length;
           trips;
           reverse;
           stop = kstop;
           init = kinit;
           xs = kxs;
           captures = Array.append kcaps own;
           seeds;
         })
  in
  let nk = if Option.is_some kstop then 1 else 0 in
  let stacked = Array.sub kr (nkc + nk + nky) nst in
  let sums =
    Array.sub kr (nkc + nk + nky + nst) (Array.length kr - nkc - nk - nky - nst)
  in
  (* A stopped scan's linear scan runs the known scan's steps: its rows, where
     the stacks hold them, or the first of [length]. *)
  let length, trips =
    match kstop with
    | Some { rows = Some Taken; _ } -> (count kr.(nkc), None)
    | Some _ -> (length, Some kr.(nkc))
    | None -> (length, trips)
  in
  let nuc = Array.length (Loops.pick u u)
  and nuy = Array.length (Loops.pick uy uy) in
  let lr =
    if nuc + nuy = 0 then [||]
    else begin
      (* The tape's parameters: its unknown carries, rows and captures, then the
         residuals, which it makes of their sources instead; the linear step's:
         the carries, the sources read by rows and the unknown rows, then the
         unknown captures and the sources read whole. *)
      let nur = Array.length (Loops.pick ux ux) in
      let nuk = Array.length (Loops.pick ucap ucap) in
      let nu = nuc + nur + nuk in
      let by_rows s =
        match sources.(s) with Kept _ -> true | Param (k, _) -> k < nkc + nkx
      in
      let res p = List.filter p (List.init (Array.length sources) Fun.id) in
      let rows_r = res by_rows and whole_r = res (fun s -> not (by_rows s)) in
      let range a n = List.init n (fun j -> a + j) in
      let order =
        List.concat
          [
            range 0 nuc;
            List.map (fun s -> nu + s) rows_r;
            range nuc nur;
            range (nuc + nur) nuk;
            List.map (fun s -> nu + s) whole_r;
          ]
      in
      let at s =
        match sources.(s) with
        | Kept k -> stacked.(k)
        | Param (k, links) when k < nkc + nkx ->
            through ~rows:true kxs.(k - nkc) links
        | Param (k, links) -> through ~rows:false whole.(k - nkc - nkx) links
      in
      let step = Program.moved tape ~first:nu ~args:forms ~reads:r.reads in
      let linear =
        Scan
          {
            step = Loops.reorder step (Array.of_list order);
            length;
            trips;
            reverse;
            stop = None;
            init = Loops.pick u init;
            xs =
              Array.append
                (Array.of_list (List.map at rows_r))
                (Loops.pick ux xs);
            captures =
              Array.append (Loops.pick ucap captures)
                (Array.of_list (List.map at whole_r));
            seeds = [||];
          }
      in
      record st i linear
    end
  in
  let next a =
    let k = ref (-1) in
    fun () ->
      incr k;
      a.(!k)
  in
  let kn = next kr and un = next lr in
  let carry = Array.map (fun u -> if u then un () else kn ()) u in
  let count = if nk = 1 then [| kn () |] else [||] in
  let ys = Array.map (fun u -> if u then un () else kn ()) uy in
  match stop with
  | Some { rows = Some _; _ } -> Array.concat [ carry; count; ys; sums ]
  | Some { rows = None; _ } | None -> Array.concat [ carry; ys; sums ]

(* A switch over the tape's variables is two switches on its index, as JAX's
   partial evaluation of a cond gives: a known switch, computed at the call, of
   the results no branch computes from them and the values every branch keeps
   for its residuals; and a recorded linear switch of the others over those
   values and the values it reads of the known captures, which the trace around
   makes ({!through}). The values the branches keep share slots by form, only
   the taken branch's being live, and a branch leaves the slots it does not fill
   zeros. Each branch is split traced as the switch's are, every operation
   staged. *)
and switch_parts st i (c : construct) =
  match c with
  | Switch sw ->
      let name = st.name in
      let branches = sw.branches in
      let ucap = Array.map (owned i) sw.captures in
      let cforms = Array.map form sw.captures in
      let kforms = Loops.pick (nots ucap) cforms
      and uforms = Loops.pick ucap cforms in
      let no = Array.length (switched branches) in
      (* Branch [b] split, the results [unknown] says unknown so: its known
         program over the known captures, to its known results, its residuals
         and its running totals out, and its own captures; its linear program
         over the unknown captures then its residuals; which results it leaves
         unknown; and how many known results and residuals it has. With [fill =
         slots], the known program returns zeros of [slots] after its
         residuals. *)
      let split ?(fill = [||]) (b : Program.t) ~unknown =
        let lin = ref None and uy = ref [||] and nkn = ref 0 and nr = ref 0 in
        let known kvs =
          let kn = ref [||] in
          let p, res =
            trace_in Tape ~name uforms (fun inner uvs ->
                let args = Loops.merge ucap uvs kvs in
                let out = threaded b (fun totals -> eval ~totals b args) in
                let y = Array.sub out 0 no in
                uy := Array.mapi (fun j (V v) -> unknown.(j) || owns inner v) y;
                kn := Loops.pick (nots !uy) y;
                Loops.pick !uy y)
          in
          lin := Some p;
          nkn := Array.length !kn;
          nr := Array.length res;
          Array.concat [ !kn; res; Array.map (Loops.filled ~zero:true) fill ]
        in
        let kprog, own = trace Staged ~name kforms known in
        (kprog, own, Option.get !lin, !uy, !nkn, !nr)
      in
      let none = Array.make no false in
      let unknown =
        Array.fold_left
          (fun acc b ->
            let _, _, _, uy, _, _ = split b ~unknown:none in
            Array.map2 ( || ) acc uy)
          none branches
      in
      let nk = Array.length (Loops.pick (nots unknown) unknown) in
      (* Each branch's residuals ({!residuals}): the linear switch reads the
         known captures in place. *)
      let analysed =
        Array.map
          (fun b ->
            let ((kprog, _, _, _, nkn, nr) as part) = split b ~unknown in
            let r =
              residuals kprog ~first:nkn ~count:nr ~in_place:(fun _ -> true)
            in
            (part, r, snd (store kprog r.kept)))
          branches
      in
      (* The slots: each a form, a value a branch keeps taking the first slot of
         its form it has not filled. *)
      let slots = ref [] in
      let same_form (F a) (F b) =
        Nx.Dtype.equal a.dtype b.dtype
        && Nx_array.Layout.shape a.layout = Nx_array.Layout.shape b.layout
        && Nx.Placement.equal a.placement b.placement
      in
      let assign (_, _, stored) =
        let used = ref [] in
        Array.map
          (fun v ->
            let f = form v in
            let rec go j = function
              | [] ->
                  slots := !slots @ [ f ];
                  j
              | g :: rest ->
                  if same_form f g && not (List.mem j !used) then j
                  else go (j + 1) rest
            in
            let j = go 0 !slots in
            used := j :: !used;
            j)
          stored
      in
      let at = Array.map assign analysed in
      let slots = Array.of_list !slots in
      let nslot = Array.length slots in
      (* Each known program to its known results, the slots, value [r] at slot
         [at.(r)] and zeros in the others, then its running totals out; each
         linear one over the unknown captures then the values it reads. Traced
         again to make its zeros, the known program's values are the first
         trace's, under the same names. *)
      let parts =
        Array.mapi
          (fun k b ->
            let (kprog0, _, _, _, nkn, nr), r, _ = analysed.(k) in
            let kprog, own, lin, _, _, _ = split ~fill:slots b ~unknown in
            let var (p : Program.t) (V x) =
              match Nx.Prim.payload p.owner x with Some (Var n) -> n | _ -> -1
            in
            for j = 0 to nkn + nr - 1 do
              if var kprog kprog.outputs.(j) <> var kprog0 kprog0.outputs.(j)
              then invalid_arg "Rune: a switch's parts"
            done;
            let renamed ((V x as v), by) =
              let n = var kprog0 v in
              (V (Nx.Prim.traced kprog.owner (Nx.Prim.form x) (Var n)), by)
            in
            let copies, kept = store kprog (Array.map renamed r.kept) in
            let lin =
              Program.moved lin ~first:(Array.length uforms)
                ~args:(arg_forms r kept) ~reads:r.reads
            in
            let filled =
              Array.init nslot (fun j -> kprog.outputs.(nkn + nr + j))
            in
            Array.iteri (fun r j -> filled.(j) <- kept.(r)) at.(k);
            let kprog =
              returning ~copies ~moves:r.moves kprog
                (Array.append (Array.sub kprog.outputs 0 nkn) filled)
            in
            (kprog, own, (lin, r)))
          branches
      in
      let known = Array.map (fun (kprog, own, _) -> (kprog, own)) parts in
      let kprogs, kown = unite known ~params:(Array.length kforms) in
      let kcaps = Loops.pick (nots ucap) sw.captures in
      let kr =
        perform
          (Switch
             { sw with branches = kprogs; captures = Array.append kcaps kown })
      in
      let ky = Array.sub kr 0 nk and sv = Array.sub kr nk nslot in
      let sums = Array.sub kr (nk + nslot) (Array.length kr - nk - nslot) in
      let nu = Array.length uforms in
      let results =
        if nk = no then ky
        else
          (* The known values the linear branches read in place, each through
             the links a branch reads it by, after the slots. The branches share
             each, but a branch that reads one twice, as two parameters, takes
             an argument for each: [taken] are those it has. *)
          let read = ref [] and nread = ref 0 in
          let position taken v links =
            let rec go j = function
              | [] ->
                  read := (v, links, through ~rows:false v links) :: !read;
                  incr nread;
                  !nread - 1
              | (u, l, _) :: rest ->
                  let at = !nread - 1 - j in
                  if same u v && same_links l links && not (List.mem at !taken)
                  then at
                  else go (j + 1) rest
            in
            let at = go 0 !read in
            taken := at :: !taken;
            at
          in
          let nkf = Array.length kforms in
          let lins =
            Array.mapi
              (fun k (_, own, (lin, r)) ->
                let taken = ref [] in
                let arg = function
                  | Kept j -> nu + at.(k).(j)
                  | Param (p, links) ->
                      let v = if p < nkf then kcaps.(p) else own.(p - nkf) in
                      nu + nslot + position taken v links
                in
                ( lin,
                  Array.append (Array.init nu Fun.id) (Array.map arg r.sources)
                ))
              parts
          in
          let n = nu + nslot + !nread in
          let lins = Array.map (fun (lin, at) -> widen lin ~at n) lins in
          let lr =
            record st i
              (Switch
                 {
                   name = sw.name;
                   index = sw.index;
                   branches = lins;
                   captures =
                     Array.concat
                       [
                         Loops.pick ucap sw.captures;
                         sv;
                         Array.of_list (List.rev_map (fun (_, _, x) -> x) !read);
                       ];
                   seeds = [||];
                 })
          in
          Loops.merge unknown lr ky
      in
      Array.append results sums
  | _ -> invalid_arg "Rune: a switch's parts"

(* A remat over the tape's variables computes at the call the outputs that read
   none of them, its function partially evaluated once, and records itself over
   its arguments: transposing it evaluates its function again, as JAX's
   checkpoint keeps its inputs as residuals. The record of that first evaluation
   is dropped, so the tape keeps the arguments alone. *)
and remat_parts st i (body : Program.t) args ~seeds =
  let ua = Array.map (owned i) args in
  (* A callback's results are kept and the rest of the body is computed again,
     so that the backward pass runs no callback. *)
  let keeping, replay =
    if not (Program.holds Program.calls body) then (body, body)
    else
      match Program.replayed body ~unknown:ua with
      | Some kr -> kr
      | None -> invalid_arg "Rune: a remat's callbacks"
  in
  let na = Array.length body.adds in
  let no = Array.length body.outputs - na in
  let nk = Array.length keeping.outputs - na - no in
  let known = ref [||] and kept = ref [||] in
  let _ =
    trace_in Tape ~name:st.name
      (Array.map form (Loops.pick ua args))
      (fun inner uvs ->
        let out =
          eval_seeded keeping ~seeds
            (Loops.merge ua uvs (Loops.pick (nots ua) args))
        in
        kept := Array.sub out no nk;
        let out = Array.append (Array.sub out 0 no) (Array.sub out (no + nk) na) in
        known :=
          Array.map
            (fun (V y as v) -> if owns inner y then None else Some v)
            out;
        [||])
  in
  if Array.for_all Option.is_some !known then Array.map Option.get !known
  else
    let args = Array.append args !kept in
    (* The replay hands back no sum, so it reads no running value. *)
    let r =
      record st i
        (Remat { body = replay; args; seeds = [||]; differentiated = true })
    in
    Array.mapi (fun k v -> match v with Some v -> v | None -> r.(k)) !known

(* A call over the tape's variables is two calls, as JAX's partial evaluation of
   a compiled call gives: a known call, computed at the call, of the results
   that read none of them, which returns the residuals the rest reads as more
   results and threads the call's totals; and a recorded call of the rest,
   linear in the tape's variables, over them and the residuals. Both are derived
   once per derivation at the call's site and compiled. *)
and call_parts st i (body : Program.t) args site ~seeds =
  let name = st.name in
  let ua = Array.map (owned i) args in
  let kargs = Loops.pick (nots ua) args and uargs = Loops.pick ua args in
  let donated = Array.map (fun (V x) -> Nx.Prim.donated x) args in
  let kdonated = Loops.pick (nots ua) donated in
  let made () =
    let unknown = ref [||] and tape = ref None and nky = ref 0 in
    let known kvs =
      let kys = ref [||] in
      let p, res =
        trace_in Tape ~name (Array.map form uargs) (fun inner uvs ->
            (* The totals' running values are the known trace's: a tangent added
               to one raises as it is handed back. *)
            let ys =
              threaded body (fun totals ->
                  eval ~totals body (Loops.merge ua uvs kvs))
            in
            let mine (V y) = owns inner y in
            unknown := Array.map mine ys;
            kys := Loops.pick (nots !unknown) ys;
            Loops.pick !unknown ys)
      in
      tape := Some p;
      nky := Array.length !kys;
      Array.append !kys res
    in
    let kprog, _ = trace Jit ~name (Array.map form kargs) known in
    (* A residual read from an argument of the known part is made of that
       argument in the trace around, as JAX's partial evaluation forwards a
       known input: the known part would return a copy of it. Where the known
       part consumes a donated argument, it returns every residual: no value
       tells which other argument shares the donated one's memory, which the
       known part may take. *)
    let consumes = Array.exists Fun.id kdonated in
    let r =
      residuals kprog ~first:!nky
        ~count:(Array.length kprog.outputs - !nky - Array.length kprog.adds)
        ~in_place:(fun _ -> not consumes)
    in
    let copies, kept = store kprog r.kept in
    let forms = arg_forms r kept in
    let kprog =
      returning ~copies ~moves:r.moves kprog
        (Array.append (Array.sub kprog.outputs 0 !nky) kept)
    in
    let nu = Array.length uargs in
    let linear =
      Option.map
        (fun tape ->
          ( Program.moved tape ~first:nu ~args:forms ~reads:r.reads,
            Array.append (Array.map form uargs) forms,
            Array.map
              (function Param (k, links) -> Some (k, links) | Kept _ -> None)
              r.sources ))
        !tape
    in
    ((kprog, Array.map form kargs), !unknown, linear)
  in
  let d =
    Program.derive site
      (Known { unknown = ua; donated })
      (Array.map form args) made
  in
  let kr =
    perform (Call { body = d.program; args = kargs; site = d.at; seeds })
  in
  let nk = Array.length (Loops.pick (nots d.flags) d.flags) in
  let ns = Array.length d.program.adds in
  let nres = Array.length kr - nk - ns in
  let res = Array.sub kr nk nres and sums = Array.sub kr (nk + nres) ns in
  let ur =
    match d.linear with
    | Some (l, at, forwarded) when Array.exists Fun.id d.flags ->
        let next = ref (-1) in
        let residual = function
          | Some (k, links) -> through ~rows:false kargs.(k) links
          | None ->
              incr next;
              res.(!next)
        in
        let args = Array.append uargs (Array.map residual forwarded) in
        record st i (Call { body = l; args; site = at; seeds = [||] })
    | _ -> [||]
  in
  Array.append (Loops.merge d.flags ur (Array.sub kr 0 nk)) sums

(* An entry point's function is checked by a closure of [f] alone, as the
   unchecked one is: the interpretation gives the trace's name. *)
and trace ?totals ?asked ?constants ?(entry = false) kind ~name inputs f =
  trace_in ?totals ?asked ?constants kind ~name inputs
    (if not entry then fun _ vs -> f vs
     else fun i vs ->
       let outs = f vs in
       for k = 0 to Array.length outs - 1 do
         let (V y) = outs.(k) in
         Program.returned ~by:(Nx.Prim.named i) i y
       done;
       outs)

and trace_in ?(totals = [||]) ?asked ?(constants = Inherit) kind ~name inputs f
    =
  (* A keeping trace inside another keeps its constants in the other's map, so
     that one constant is one value in the program that inlines it. *)
  let constants =
    match constants with
    | Keep -> (
        match keeping () with Some m -> Taken m | None -> Taken (taking ~name))
    | Inherit -> Unasked
    | As_is -> Plain
  in
  let st =
    {
      kind;
      name;
      constants;
      next = Array.length inputs;
      eqns = [];
      captures = [];
      threads = [];
      hints = totals;
      asked = [];
    }
  in
  let owner = ref None in
  let body i =
    owner := Some i;
    let params =
      Array.mapi (fun k (F form) -> V (Nx.Prim.traced i form (Var k))) inputs
    in
    let outs = f i params in
    Array.map (fun (V y) -> V (operand st i y)) outs
  in
  (* The handler lies outside the interpretation, as its rule does: what it
     computes goes to the interpretations around the tracer. *)
  let answer (type a) (e : a Effect.t) : a option =
    match (e, !owner) with
    | Within, _ -> Some true
    | Differentiated, _ ->
        (* A tape's program is transposed, so a root in it needs its system. *)
        let d = st.kind = Tape || Program.differentiated () in
        st.asked <- Differentiated_asked d :: st.asked;
        Some d
    | Bound a, _ ->
        (* The lanes of a map around the trace, which a jit's key records,
           [None] included. *)
        Some (lanes_around st a)
    | Open p, Some _ ->
        (* Whether a collect of the probe is open around the trace, which a
           jit's key records. *)
        let opened = Program.opened p in
        st.asked <- Asked (p, opened) :: st.asked;
        Some opened
    | Construct { c = Some (Emit (Emission em) as c) }, Some i -> (
        match st.kind with
        | Tape when List.exists (owned i) (operands c) ->
            (* A tangent under reverse mode has no value to offer. *)
            if Program.opened em.probe then
              invalid_arg
                "Rune.Probe.emit: a tangent is emitted under reverse mode"
            else Some [||]
        | Tape -> None
        | Body | Jit | Staged ->
            (* A site of the traced function, offered each time its program
               runs. *)
            Some (record st i c))
    | Construct { c = Some (Custom _ as c) }, Some i
      when st.kind = Tape && List.exists (owned i) (operands c) ->
        (* A custom rule over a tape's variables, as a tangent map that applies
           one to its tangents: its primal runs where it was performed, and its
           operations are recorded. *)
        raise Evaluate
    | Construct { c = Some (Accumulate _ as c) }, Some i
      when st.kind = Tape && claims st i c ->
        (* A collect's running value plus a tangent, as a tangent map's collect
           makes it: its operations are recorded, which transpose. *)
        raise Evaluate
    | Construct { c = Some (Call _ as c) }, Some i
      when claims st i c && st.kind = Jit ->
        (* Inlined: the default runs where the call was performed, which issues
           the call's equations here. *)
        raise Evaluate
    | Construct { c = Some (Remat { body; args; _ } as c) }, Some i
      when st.kind = Tape && claims st i c && Program.holds Program.calls body
           && Option.is_none
                (Program.replayed body ~unknown:(Array.map (owned i) args)) ->
        (* A remat whose callback reads the tape's variables, or adds or emits,
           is inlined: the backward pass keeps all its values and runs no
           callback again. *)
        raise Evaluate
    | Construct { c = Some (Lane_index (a, p, Some x)) }, Some i
      when (st.kind = Body || st.kind = Tape) && owns i x ->
        (* A body's or a tape's value is known to no handler outside: the
           index passes outward by its placement alone, where the map answers
           it as the trace runs. *)
        Some (Program.perform (Lane_index (a, p, None)))
    | Construct { c = Some c }, Some i when claims st i c ->
        Some (answer st i c)
    | Construct { c = Some (Linear { apply = None; forms; _ }) }, Some _
      when st.kind = Tape ->
        (* A pullback's tangents over none of the tape's variables: linear in
           its tangents, which are known, so zeros. A loop's step derived under
           reverse mode makes them where a carry's tangent is a zero it
           instantiated. *)
        Some (Array.map (Loops.filled ~zero:false) forms)
    (* A tracer inside a compiled function's trace records the constants it
       keeps, so that each is one value wherever the program reads it; one
       inside a trace that keeps none records them as they are. *)
    | Keeping, _ -> (
        match st.constants with
        | Taken m -> Some (Some m)
        | Plain -> Some None
        | Unasked -> None)
    | Staging, Some _ when st.kind = Jit || st.kind = Staged -> Some true
    (* No differentiation around the tracer runs a custom rule called inside it:
       the rule may capture stand-ins, which its traced call records. *)
    | Rule _, Some _ -> Some None
    (* A traced program threads the totals its extent adds to. *)
    | Running (t, f), Some i when st.kind <> Tape ->
        Some (Some (thread st i t f))
    (* A trace holds a total's running value where one around it lies, at its
       own where it threads one; a jit's program, kept for later calls, holds it
       where none does. *)
    | Where (t, p), Some _ when st.kind <> Tape -> (
        match Program.where t p with
        | Nowhere when st.kind = Jit -> Some (At None)
        | Nowhere -> Some Nowhere
        | At _ as a -> (
            match placement_of st t p with
            | Some q -> Some (At (Some q))
            | None -> Some a))
    | Replace (t, f, x), Some i when st.kind <> Tape ->
        Some (replace st i t f x)
    | Replace (_, _, x), Some i when st.kind = Tape && owns i x ->
        invalid_arg (st.name ^ ": a tangent is added to a total")
    | _ -> None
  in
  let reach =
    match kind with Body | Tape -> Nx.Prim.Values | Jit | Staged -> Extent
  in
  let failed = Program.failure () in
  let traced () =
    Program.transform failed { answer }
      (fun () ->
        Nx.Prim.interpret ~name reach
          (fun i ~by op ->
            match rule st i ~by op with
            | r -> r
            | exception x -> Program.failed failed x)
          body)
      ()
  in
  (* A tape's primal computes at the call, so its draws are the scope's. *)
  let outs =
    match kind with
    | Tape -> traced ()
    | Body | Jit | Staged -> Nx.Rng.refusing name traced
  in
  let owner = Option.get !owner in
  Option.iter (fun r -> r := List.rev st.asked) asked;
  let captures = List.rev st.captures and threads = List.rev st.threads in
  let params =
    Array.concat
      [
        Array.init (Array.length inputs) Fun.id;
        Array.of_list (List.map snd captures);
        Array.of_list (List.map (fun (Thread th) -> th.var) threads);
      ]
  in
  let outs =
    Array.append outs
      (Array.of_list (List.map (fun (Thread th) -> V th.now) threads))
  in
  let adds =
    Array.of_list
      (List.map
         (fun (Thread th) ->
           let out = Nx.Prim.form th.now in
           Addition
             ( th.total,
               th.into,
               {
                 out with
                 layout =
                   Nx_array.Layout.contiguous (Nx_array.Layout.shape out.layout);
               } ))
         threads)
  in
  let program =
    Program.make ~owner ~params (List.rev st.eqns) ~outputs:outs ~adds
      ~slots:st.next
  in
  (program, Array.of_list (List.map fst captures))
