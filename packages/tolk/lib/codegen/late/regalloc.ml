(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
module Lines = Set.Make (Int)
module Spans = Map.Make (Int)

let first_from i lines = Lines.find_first_opt (fun l -> l >= i) lines

(* Disjoint runs of lines, by the first of each to its last. *)

let is_in i spans =
  match Spans.find_last_opt (fun first -> first <= i) spans with
  | Some (_, last) -> i <= last
  | None -> false

let rec add_span first last spans =
  match Spans.find_last_opt (fun first' -> first' <= last) spans with
  | Some (first', last') when last' >= first ->
      add_span (Int.min first first') (Int.max last last')
        (Spans.remove first' spans)
  | _ -> Spans.add first last spans

(* Lists

   A list is numbered from 0. A loop is the lines from its range to the last
   that reads the range, which ends it. A branch is the lines from its If to its
   Endif, a loop that may run no trip and runs no second.

   [read_lines] finds the registers, [find_lives] where each is live,
   [merge_copies] makes some of them one, [scan] gives each a physical register
   line by line, and [allocate] writes the lines anew. *)

(* How often a loop runs: a branch, a range that an End closes, and one that a
   jump back does. *)
type trips = At_most_once | Any | At_least_once
type loop = { first : int; last : int; outer : loop option; trips : trips }

let may_skip loop = loop.trips <> At_least_once
let repeats loop = loop.trips <> At_most_once

(* A register of the list, with the lines that read it, that write it, from
   which it is read before it is written, and that the scan counts as its
   mentions. *)
type register = {
  id : int;
  choices : t list;
  mutable merged : register option; (* the register it became one with *)
  mutable reads : Lines.t;
  mutable writes : Lines.t;
  mutable live : int Spans.t;
  mutable size : int; (* how many lines read it and write it *)
  mutable mentions : Lines.t;
  mutable real : t option; (* the physical register that holds it *)
  mutable slot : int option;
}

type line = {
  node : t;
  operands : register option list; (* what holds each operand it reads *)
  defs : register list;
  loop : loop option;
      (* the innermost around it, a range being outside its own *)
  opens : loop option; (* the loop a range or an If starts *)
}

let rec root r = match r.merged with Some r -> root r | None -> r

(* The lines that run: instructions, where a register is stated, and where a
   loop starts and ends. The others state orders and constants. *)
let runs u =
  match op u with
  | Op.Call | Op.Buffer | Op.Range | Op.End | Op.If | Op.Endif -> true
  | _ -> false

let opens_loop u = is Op.Range u || is Op.If u

(* A copy between two registers that became one. *)
let is_merged l =
  match (l.operands, l.defs) with
  | [ Some s ], [ d ] -> Isa.is_copy l.node && root s == root d
  | _ -> false

let real_of r = (root r).real
let uses l = List.filter_map (Option.map root) l.operands
let defs l = List.map root l.defs

(* The operand that an instruction writes its first result over, if it does, and
   those whose registers the result may not take. The first may be one of
   them. *)
let written_over (isa : Isa.t) l =
  match (isa.writes l.node, l.operands) with
  | Over_first, first :: others ->
      let is_first r =
        Option.equal ( == ) (Option.map root r) (Option.map root first)
      in
      (first, List.filter (Fun.negate is_first) others)
  | Over_first_alone, first :: others -> (first, others)
  | Apart, operands -> (None, operands)
  | _ -> (None, [])

let ends_loop i l = match l.loop with Some l -> l.last = i | None -> false

(* The innermost loop around each line, and the loop it opens. *)
let loops nodes =
  let n = Array.length nodes in
  let first = Tbl.create 8 and last = Array.make n (-1) in
  let reads i s =
    match Tbl.find_opt first s with Some f -> last.(f) <- i | None -> ()
  in
  Array.iteri
    (fun i u ->
      if opens_loop u then Tbl.replace first u i
      else if runs u then List.iter (reads i) (src u))
    nodes;
  let current = ref None in
  Array.mapi
    (fun i u ->
      let outer = !current in
      (match outer with
      | Some l when l.last = i -> current := l.outer
      | _ -> ());
      if not (opens_loop u) then (outer, None)
      else begin
        if last.(i) < i then invalid_argf "line %d of a list opens no loop" i;
        let last = last.(i) in
        let trips =
          match op nodes.(last) with
          | Op.Endif -> At_most_once
          | Op.End -> Any
          | _ -> At_least_once
        in
        current := Some { first = i; last; outer; trips };
        (outer, !current)
      end)
    nodes

let read_lines (isa : Isa.t) nodes =
  let nodes = Array.of_list nodes in
  let registers = Tbl.create 64 and count = ref 0 in
  let define i { Isa.name; choices } =
    let r =
      match Option.bind name (Tbl.find_opt registers) with
      | Some r -> r
      | None ->
          let none = Lines.empty in
          let r =
            {
              id = !count;
              choices;
              merged = None;
              reads = none;
              writes = none;
              live = Spans.empty;
              size = 0;
              mentions = none;
              real = None;
              slot = None;
            }
          in
          incr count;
          Option.iter (fun name -> Tbl.replace registers name r) name;
          r
    in
    r.writes <- Lines.add i r.writes;
    r.size <- r.size + 1;
    r
  in
  let defs =
    Array.mapi
      (fun i u ->
        if runs u then List.map (define i) (Isa.defined isa u) else [])
      nodes
  in
  let read i s =
    let name = Isa.vdef s in
    match Option.bind name (Tbl.find_opt registers) with
    | Some r ->
        r.reads <- Lines.add i r.reads;
        r.size <- r.size + 1;
        Some r
    | None when Option.fold name ~none:true ~some:(is Op.Buffer) -> None
    | None -> invalid_argf "line %d of a list reads a register no line writes" i
  in
  let loops = loops nodes in
  Array.mapi
    (fun i node ->
      let operands =
        if is Op.Call node then List.map (read i) (src_without_body node)
        else []
      in
      let loop, opens = loops.(i) in
      let l = { node; operands; defs = defs.(i); loop; opens } in
      if ends_loop i l && (uses l <> [] || l.defs <> []) then
        invalid_argf "line %d of a list ends a loop and has registers" i;
      l)
    nodes

(* Lives

   A register is live at a line if a path from it reads the register before it
   writes it. A path may run no trip of a loop that an End closes, and from the
   end of any loop it runs the loop again or leaves it. *)

(* The registers each loop reads before it writes them, by its last line. *)
let read_first lines =
  let module Registers = Map.Make (Int) in
  let found = Array.make (Array.length lines) [] in
  (* What is live, by the loop whose lines read it: the innermost first, each
     with whether it may be skipped, and the list itself last. A write in a loop
     that runs is one for the loops around it. *)
  let rec write r = function
    | [] -> []
    | (may_skip, live) :: around ->
        let around = if may_skip then around else write r around in
        (may_skip, Registers.remove r.id live) :: around
  in
  let read r = function
    | [] -> []
    | (may_skip, live) :: around ->
        (may_skip, Registers.add r.id r live) :: around
  in
  let leave loop = function
    | (_, live) :: (may_skip, outer) :: around ->
        if repeats loop then
          found.(loop.last) <- List.map snd (Registers.bindings live);
        let either _ r _ = Some r in
        (may_skip, Registers.union either live outer) :: around
    | live -> live
  in
  let step i l live =
    let live =
      match l.loop with
      | Some loop when loop.last = i -> (may_skip loop, Registers.empty) :: live
      | _ -> live
    in
    let live = List.fold_right write (defs l) live in
    let live = List.fold_right read (uses l) live in
    Option.fold l.opens ~none:live ~some:(fun loop -> leave loop live)
  in
  let live = ref [ (true, Registers.empty) ] in
  for i = Array.length lines - 1 downto 0 do
    live := step i lines.(i) !live
  done;
  found

let find_lives lines =
  let n = Array.length lines in
  let clear l = List.iter (fun r -> r.live <- Spans.empty) (defs l) in
  Array.iter clear lines;
  let read_first = read_first lines in
  (* What is live, with the last line of the span the pass is in, and what is
     live after each loop that may be skipped and written in it, which its range
     is reached with. *)
  let live = Hashtbl.create 64 and over = Array.make n [] in
  let reach i r =
    if not (Hashtbl.mem live r.id) then Hashtbl.replace live r.id (r, i)
  in
  let rec leave last r = function
    | Some loop when loop.last <= last ->
        if may_skip loop then over.(loop.last) <- r :: over.(loop.last);
        leave last r loop.outer
    | _ -> ()
  in
  let define i l r =
    match Hashtbl.find_opt live r.id with
    | None -> ()
    | Some (_, last) ->
        Hashtbl.remove live r.id;
        if last > i then r.live <- add_span (i + 1) last r.live;
        leave last r l.loop
  in
  for i = n - 1 downto 0 do
    let l = lines.(i) in
    if ends_loop i l then List.iter (reach i) read_first.(i);
    List.iter (define i l) (defs l);
    List.iter (reach i) (uses l);
    Option.iter (fun loop -> List.iter (reach i) over.(loop.last)) l.opens
  done;
  let is_read_unwritten _ (r, _) =
    invalid_argf
      "line %d of a list is the first to write a register that a path reads \
       without it"
      (Lines.min_elt r.writes)
  in
  Hashtbl.iter is_read_unwritten live

(* Merging copies

   The two registers of a copy become one where neither is written while the
   other holds a value still to be read. A copy between the two leaves both with
   one value, so it is no such write. The copy is then gone from the list.

   So do, once the copies are merged, the first operand of an instruction that
   writes over it and its result, where either is written more than once: a sum
   that takes several steps between its copies stays in one register. Where
   neither is, the scan gives the result the operand's register, and the two
   keep their own slots. *)

let merge_copies (isa : Isa.t) lines =
  (* An instruction that writes over its first operand may have it copied there
     before it reads the others. *)
  let is_before_others a b l =
    let holds = function Some r -> root r == b | None -> false in
    match defs l with
    | d :: _ -> d == a && List.exists holds (snd (written_over isa l))
    | [] -> false
  in
  (* Whether a line writes [a] while [b] holds a value still to be read. It goes
     over the lines of the smaller. *)
  let is_written_over a b =
    let at i =
      let l = lines.(i) in
      (not (Isa.is_copy l.node && List.memq b (uses l)))
      && (is_in (i + 1) b.live || List.memq b (defs l) || is_before_others a b l)
    in
    let in_span first last =
      Lines.to_seq_from (first - 1) a.writes
      |> Seq.take_while (fun i -> i < last)
      |> Seq.exists at
    in
    let at_write i = Lines.mem i a.writes && at i in
    if a.size <= b.size then Lines.exists at a.writes
    else
      Spans.exists in_span b.live
      || Lines.exists at_write b.reads
      || Lines.exists at_write b.writes
  in
  let become_one s d =
    let small, large = if s.size <= d.size then (s, d) else (d, s) in
    small.merged <- Some large;
    let is_gone i = is_merged lines.(i) in
    let gone = Lines.filter is_gone (Lines.union small.reads small.writes) in
    large.reads <- Lines.diff (Lines.union large.reads small.reads) gone;
    large.writes <- Lines.diff (Lines.union large.writes small.writes) gone;
    large.live <- Spans.fold add_span small.live large.live;
    large.size <- large.size + small.size
  in
  let merge is_joined l =
    match (l.operands, defs l) with
    | Some s :: _, d :: _ ->
        let s = root s in
        if
          s != d && is_joined l s d
          && List.equal ( == ) s.choices d.choices
          && not (is_written_over s d || is_written_over d s)
        then become_one s d
    | _ -> ()
  in
  let is_rewritten r = Lines.min_elt r.writes < Lines.max_elt r.writes in
  let is_step l s d =
    Isa.is_over_first (isa.writes l.node) && (is_rewritten s || is_rewritten d)
  in
  Array.iter (merge (fun l _ _ -> Isa.is_copy l.node)) lines;
  Array.iter (merge is_step) lines;
  let without_merged l =
    if is_merged l then { l with node = v Op.Noop; operands = []; defs = [] }
    else l
  in
  Array.map without_merged lines

(* The scan *)

(* Counts as a register's mentions the lines that read or write it, by which the
   scan orders evictions. The end of each loop that reads it before writing it
   is one too: what the next trip reads is wanted sooner than what no trip
   does. *)
let count_mentions lines =
  let read_first = read_first lines in
  let count i l =
    let mention r = r.mentions <- Lines.add i r.mentions in
    List.iter mention (defs l);
    List.iter mention (uses l);
    List.iter mention read_first.(i)
  in
  Array.iteri count lines

(* The physical register of each register a line reads and of each it writes,
   and the registers filled before the line, in order. *)
type allocated = {
  mutable read : (register * t) list;
  mutable written : (register * t) list;
  mutable filled : (register * t) list;
  mutable in_slot : (register * int) option;
      (* the one read from its slot, and which operand it is *)
}

(* The instruction [u] with its operand [k], the register [r], read from the
   slot that [r] is spilled to. *)
let from_slot (isa : Isa.t) u (r, k) =
  let fill slot = isa.fill slot (List.hd r.choices) in
  Option.bind r.slot (fun slot -> isa.from_memory u k (fill slot))

let scan (isa : Isa.t) ctx lines =
  let n = Array.length lines in
  let result =
    Array.init n (fun _ ->
        { read = []; written = []; filled = []; in_slot = None })
  in
  (* The register in each physical one, and those with a slot. *)
  let held = Tbl.create 64 and spilled = ref [] in
  let next r i = Option.value (first_from i r.mentions) ~default:n in

  let hold r p =
    Option.iter (Tbl.remove held) r.real;
    r.real <- p;
    Option.iter (fun p -> Tbl.replace held p r) p
  in
  let give_slot r p =
    if Option.is_none r.slot then begin
      r.slot <- Some (isa.assign_spill_slot ctx p);
      spilled := r :: !spilled
    end
  in

  (* Until which line the register [r] is wanted from line [i] on, and until
     which what [p] holds is: one that is not live is wanted less than any that
     is, and one that no line mentions less still. *)
  let wanted r i = if is_in i r.live then next r i else n + next r i in
  let until i p =
    Option.fold (Tbl.find_opt held p) ~none:(2 * n) ~some:(fun r -> wanted r i)
  in

  (* The one of [choices] that holds no register mentioned from line [i] on,
     [preferred] if it is one, or else one whose register is not live, or else
     any: each time the one mentioned furthest, and of equals the first. What it
     held is evicted, and if it is live it is stored wherever it is written, as
     what is read next may have been written before the eviction, or after it in
     a loop that runs no trip. *)
  let take i ?preferred choices =
    let until = until i in
    let further (p0, u0) p =
      let u = until p in
      if u > u0 then (p, u) else (p0, u0)
    in
    let p =
      match (preferred, choices) with
      | Some p, _ when List.memq p choices && until p = 2 * n -> p
      | _, p :: rest -> fst (List.fold_left further (p, until p) rest)
      | _, [] -> invalid_argf "line %d of a list has no register left to take" i
    in
    let evict r =
      if is_in i r.live then give_slot r p;
      hold r None
    in
    Option.iter evict (Tbl.find_opt held p);
    p
  in
  let fill i r choices =
    let p = take i choices in
    give_slot r p;
    hold r (Some p);
    result.(i).filled <- result.(i).filled @ [ (r, p) ]
  in
  let without taken = List.filter (fun p -> not (List.memq p taken)) in

  (* The operands of the fewest choices come first, so that each leaves the next
     what it needs. *)
  let read i l =
    let now = result.(i) in
    let order r = (List.length r.choices, r.id) in
    let in_order r0 r1 = Stdlib.compare (order r0) (order r1) in
    let roots = List.map (Option.map root) l.operands in
    (* An operand that no register holds is read from its slot, if the
       instruction can, where each register it could take holds one wanted
       before it is again. *)
    let in_slot r choices =
      let is_it k s = if Option.exists (( == ) r) s then Some k else None in
      let again = wanted r (i + 1) in
      match List.filter_map Fun.id (List.mapi is_it roots) with
      | [ k ]
        when Option.is_none now.in_slot
             && Option.is_some (from_slot isa l.node (r, k))
             && List.for_all (fun p -> until i p <= again) choices ->
          Some (r, k)
      | _ -> None
    in
    let operand r =
      let choices = without (List.map snd now.read) r.choices in
      let slot = if Option.is_none r.real then in_slot r choices else None in
      if Option.is_some slot then now.in_slot <- slot
      else begin
        if Option.is_none r.real then fill i r choices;
        now.read <- (r, Option.get r.real) :: now.read
      end
    in
    List.iter operand (List.sort_uniq in_order (uses l))
  in

  (* What a line writes may take the registers it reads last. What a register
     held is gone once it is written, so it is given one anew, its own if it
     can: those of the fewest choices first, as for operands, and of equals
     those that have one to keep. An instruction that writes over its first
     operand takes that operand's if it can, and no other's, and one that writes
     apart none's. *)
  let write i l =
    let now = result.(i) in
    let first, others = written_over isa l in
    let first = Option.bind first real_of in
    let others = List.filter_map (Fun.flip Option.bind real_of) others in
    let release k r =
      let own = r.real in
      hold r None;
      (r, k, own)
    in
    let order (r, k, own) = (List.length r.choices, Option.is_none own, k) in
    let in_order d0 d1 = Stdlib.compare (order d0) (order d1) in
    let define (r, k, own) =
      let preferred = if k = 0 && Option.is_none own then first else own in
      let taken = List.map snd now.written @ if k = 0 then others else [] in
      let p = take (i + 1) ?preferred (without taken r.choices) in
      hold r (Some p);
      now.written <- (r, p) :: now.written
    in
    List.mapi release (defs l) |> List.sort in_order |> List.iter define
  in

  (* Before a loop, what it mentions is given a register, the soonest mentioned
     first and then that of the fewest choices: no trip fills what one fill
     before the loop can hold, and the test a loop starts with fills nothing,
     since what follows the loop is reached from there. *)
  let start i loop =
    let order r = (next r i, List.length r.choices, r.id) in
    let in_order r0 r1 = Stdlib.compare (order r0) (order r1) in
    let keep taken r =
      match without taken r.choices with
      | [] -> taken
      | choices ->
          if Option.is_none r.real then fill i r choices;
          Option.get r.real :: taken
    in
    let is_wanted r = repeats loop && next r i < loop.last && is_in i r.live in
    List.of_seq (Tbl.to_seq_values held) @ !spilled
    |> List.filter is_wanted |> List.sort_uniq in_order
    |> List.fold_left keep [] |> ignore;
    Tbl.fold (fun p r entered -> (r, p) :: entered) held []
    |> List.sort (fun (r0, _) (r1, _) -> Int.compare r0.id r1.id)
  in
  (* A loop ends with the registers its start [entered] with, for the next trip.
     One that may run no trip is left from its start, where what was filled
     elsewhere since is not there. *)
  let finish i entered =
    let loop = Option.get lines.(i).loop in
    let is_at p r = Option.equal ( == ) r.real (Some p) in
    let restore (r, p) =
      if next r loop.first < i && is_in i r.live && not (is_at p r) then
        fill i r [ p ]
    in
    if repeats loop then List.iter restore entered;
    let moved (p, r) =
      Option.is_some r.slot
      && not (List.exists (fun (r', p') -> r' == r && p' == p) entered)
    in
    if may_skip loop then
      List.of_seq (Tbl.to_seq held)
      |> List.filter moved
      |> List.iter (fun (_, r) -> hold r None)
  in

  (* What each loop started with, by its last line. *)
  let entered = Array.make n [] in
  let step i l =
    read i l;
    write i l;
    Option.iter (fun loop -> entered.(loop.last) <- start i loop) l.opens;
    if ends_loop i l then finish i entered.(i)
  in
  Array.iteri step lines;
  result

(* Rewriting *)

let allocate (isa : Isa.t) ctx nodes =
  let lines = read_lines isa nodes in
  find_lives lines;
  let lines = merge_copies isa lines in
  (* again, since a copy that is gone reads nothing *)
  find_lives lines;
  count_mentions lines;
  let allocated = scan isa ctx lines in
  let rewrite i u =
    let l = lines.(i) and { read; written; filled; in_slot } = allocated.(i) in
    let real r = List.assq (root r) written in
    let operand held s =
      match held with
      | Some r when List.mem_assq (root r) read ->
          cast (List.assq (root r) read) (dtype s)
      | _ -> s
    in
    let on_registers u =
      let operands = List.map2 operand l.operands (src_without_body u) in
      match (l.defs, operands) with
      | _ :: _, first :: rest ->
          let regs = List.map real l.defs in
          ins ~dtype:(dtype u) ~regs first (Option.get (Isa.code u)) rest
      | _ -> replace u ~src:(body u :: operands)
    in
    let slot r = Option.get r.slot in
    let fills = List.map (fun (r, p) -> isa.fill (slot r) p) filled in
    let spill r = Option.map (fun slot -> isa.spill slot (real r)) r.slot in
    let is_call = is Op.Call u in
    if is_call && is Op.Noop l.node then
      Some (List.hd (src_without_body u), [ l.node ])
    else
      let u = if is_call then on_registers u else u in
      let u =
        Option.fold in_slot ~none:u ~some:(fun r ->
            Option.get (from_slot isa u r))
      in
      Some (u, fills @ (u :: List.filter_map spill (defs l)))
  in
  Linearizer.rewrite_lines rewrite nodes
