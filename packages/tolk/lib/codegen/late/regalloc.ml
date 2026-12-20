(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
module Lines = Set.Make (Int)

(* Disjoint runs of lines, by the first of each to its last. *)
module Spans = Map.Make (Int)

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

   [read_lines] finds the registers and [find_lives] the lines of each and where
   it is live, [merge_copies] makes some of them one, [scan] gives each a
   physical register line by line, and [allocate] writes the lines anew. *)

(* How often a loop runs: a branch, a range that an End closes, and one that a
   jump back does. *)
type trips = At_most_once | Any | At_least_once
type loop = { first : int; last : int; outer : loop option; trips : trips }

let may_skip loop = loop.trips <> At_least_once
let repeats loop = loop.trips <> At_most_once

(* Where the value of a register is found once another takes its place: in a
   slot, or in what the instruction that made it makes again. *)
type home = Slot of int | Made of t

let is_made = function Some (Made _) -> true | _ -> false

(* A register of the list. A step that finds something of each register keeps it
   in an array by [id]. Physical registers are numbered, and [-1] is none. *)
type register = {
  id : int;
  choices : int array;
  mutable merged : register option; (* the register it became one with *)
}

type line = {
  node : t;
  operands : register option list; (* what holds each operand it reads *)
  defs : register list;
  loop : loop option;
      (* the innermost around it, a range being outside its own *)
  opens : loop option; (* the loop a range or an If starts *)
  is_gone : bool; (* a copy whose registers became one *)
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
    if opens_loop s then
      Option.iter (fun f -> last.(f) <- i) (Tbl.find_opt first s)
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

(* The physical registers that the registers of a list may take, numbered as
   they are met, and the lists of choices that name them. Few lists do. *)
type file = {
  numbers : int Tbl.t;
  mutable nodes : t list; (* the last first *)
  mutable lists : (t list * int array) list;
}

let numbers file choices =
  let number r =
    match Tbl.find_opt file.numbers r with
    | Some n -> n
    | None ->
        let n = Tbl.length file.numbers in
        Tbl.replace file.numbers r n;
        file.nodes <- r :: file.nodes;
        n
  in
  match List.assq_opt choices file.lists with
  | Some numbers -> numbers
  | None ->
      let numbers = Array.of_list (List.map number choices) in
      let is_it (_, ns) = ns = numbers in
      let numbers =
        Option.fold (List.find_opt is_it file.lists) ~none:numbers ~some:snd
      in
      file.lists <- (choices, numbers) :: file.lists;
      numbers

let read_lines (isa : Isa.t) nodes =
  let nodes = Array.of_list nodes in
  let file = { numbers = Tbl.create 32; nodes = []; lists = [] } in
  let named = Tbl.create (Array.length nodes) in
  let count = ref 0 in
  let define { Isa.name; choices } =
    match Option.bind name (Tbl.find_opt named) with
    | Some r -> r
    | None ->
        let id = !count and choices = numbers file choices in
        let r = { id; choices; merged = None } in
        incr count;
        Option.iter (fun name -> Tbl.replace named name r) name;
        r
  in
  let defs =
    Array.map
      (fun u -> if runs u then List.map define (Isa.defined isa u) else [])
      nodes
  in
  let read i s =
    let name = Isa.vdef s in
    match Option.bind name (Tbl.find_opt named) with
    | Some r -> Some r
    | None when Option.fold name ~none:true ~some:(is Op.Buffer) -> None
    | None -> invalid_argf "line %d of a list reads a register no line writes" i
  in
  let loops = loops nodes in
  let line i node =
    let operands =
      if is Op.Call node then List.map (read i) (src_without_body node) else []
    in
    let loop, opens = loops.(i) in
    let defs = defs.(i) and is_gone = false in
    let l = { node; operands; defs; loop; opens; is_gone } in
    if ends_loop i l && (uses l <> [] || l.defs <> []) then
      invalid_argf "line %d of a list ends a loop and has registers" i;
    l
  in
  (Array.mapi line nodes, !count, Array.of_list (List.rev file.nodes))

(* Lives

   A register is live at a line if a path from it reads the register before it
   writes it. A path may run no trip of a loop that an End closes, and from the
   end of any loop it runs the loop again or leaves it. *)

(* What is found of the registers, in order: by register, the lines that read it
   and that write it and the spans it is live in, and by the last line of each
   loop, the registers it reads before it writes them. *)
type lives = {
  reads : int list array;
  writes : int list array;
  live : (int * int) list array;
  read_first : register list array;
}

(* The lines of each of [count] registers that [of_line] gives it. *)
let lines_of count lines of_line =
  let found = Array.make count [] in
  for i = Array.length lines - 1 downto 0 do
    let add r =
      match found.(r.id) with
      | i' :: _ when i' = i -> ()
      | is -> found.(r.id) <- i :: is
    in
    List.iter add (of_line i lines.(i))
  done;
  found

(* The registers each loop reads before it writes them, by its last line. *)
let read_first lines =
  let module Registers = Map.Make (Int) in
  let found = Array.make (Array.length lines) [] in
  (* What is live, by the loop whose lines read it: the innermost first, each
     with whether it may be skipped. What no loop reads is left out. A write in
     a loop that runs is one for the loops around it. *)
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
  let leave loop live around =
    if repeats loop then
      found.(loop.last) <- List.map snd (Registers.bindings live);
    match around with
    | [] -> []
    | (may_skip, outer) :: around ->
        let either _ r _ = Some r in
        (may_skip, Registers.union either live outer) :: around
  in
  let step i l live =
    let live =
      match l.loop with
      | Some loop when loop.last = i -> (may_skip loop, Registers.empty) :: live
      | _ -> live
    in
    match live with
    | [] -> []
    | _ -> (
        let live = List.fold_right write (defs l) live in
        let live = List.fold_right read (uses l) live in
        match (l.opens, live) with
        | Some loop, (_, own) :: around -> leave loop own around
        | _ -> live)
  in
  let live = ref [] in
  for i = Array.length lines - 1 downto 0 do
    live := step i lines.(i) !live
  done;
  found

let find_lives lines count =
  let n = Array.length lines and read_first = read_first lines in
  let reads = lines_of count lines (fun _ l -> uses l) in
  let writes = lines_of count lines (fun _ l -> defs l) in
  (* The end of the span being found of each register, or -1. *)
  let live = Array.make count [] and until = Array.make count (-1) in
  (* What is live after each loop that may be skipped and written in it, which
     its range is reached with. *)
  let over = Array.make n [] in
  let reach i r = if until.(r.id) < 0 then until.(r.id) <- i in
  let rec leave last r = function
    | Some loop when loop.last <= last ->
        if may_skip loop then over.(loop.last) <- r :: over.(loop.last);
        leave last r loop.outer
    | _ -> ()
  in
  let define i l r =
    let last = until.(r.id) in
    if last >= 0 then begin
      until.(r.id) <- -1;
      (if last > i then
         match live.(r.id) with
         | (first, last') :: rest when first <= last + 1 ->
             live.(r.id) <- (i + 1, last') :: rest
         | spans -> live.(r.id) <- (i + 1, last) :: spans);
      leave last r l.loop
    end
  in
  for i = n - 1 downto 0 do
    let l = lines.(i) in
    if ends_loop i l then List.iter (reach i) read_first.(i);
    List.iter (define i l) (defs l);
    List.iter (reach i) (uses l);
    Option.iter (fun loop -> List.iter (reach i) over.(loop.last)) l.opens
  done;
  let check id last =
    if last >= 0 then
      invalid_argf
        "line %d of a list is the first to write a register that a path reads \
         without it"
        (List.hd writes.(id))
  in
  Array.iteri check until;
  { reads; writes; live; read_first }

(* Merging copies

   The two registers of a copy become one where neither is written while the
   other holds a value still to be read. A copy between the two leaves both with
   one value, so it is no such write. The copy is then gone from the list.

   So do, once the copies are merged, the first operand of an instruction that
   writes over it and its result, where either is written more than once: a sum
   that takes several steps between its copies stays in one register. Where
   neither is, the scan gives the result the operand's register, and the two
   keep their own homes. *)

(* The lines of a register that may become one with others. *)
type web = {
  read_on : Lines.t;
  written_on : Lines.t;
  spans : int Spans.t;
  size : int; (* how many lines read it and write it *)
}

let web_of lives id =
  let reads = lives.reads.(id) and writes = lives.writes.(id) in
  {
    read_on = Lines.of_list reads;
    written_on = Lines.of_list writes;
    spans = Spans.of_list lives.live.(id);
    size = List.length reads + List.length writes;
  }

(* The lines with their copies merged, and whether any two registers became
   one. *)
let merge_copies (isa : Isa.t) lines lives =
  let webs = Hashtbl.create 16 and is_any = ref false in
  let web r =
    match Hashtbl.find_opt webs r.id with
    | Some w -> w
    | None ->
        let w = web_of lives r.id in
        Hashtbl.replace webs r.id w;
        w
  in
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
    let wa = web a and wb = web b in
    let at i =
      let l = lines.(i) in
      (not (Isa.is_copy l.node && List.memq b (uses l)))
      && (is_in (i + 1) wb.spans
         || List.memq b (defs l)
         || is_before_others a b l)
    in
    let in_span first last =
      Lines.to_seq_from (first - 1) wa.written_on
      |> Seq.take_while (fun i -> i < last)
      |> Seq.exists at
    in
    let at_write i = Lines.mem i wa.written_on && at i in
    if wa.size <= wb.size then Lines.exists at wa.written_on
    else
      Spans.exists in_span wb.spans
      || Lines.exists at_write wb.read_on
      || Lines.exists at_write wb.written_on
  in
  let become_one s d =
    let is_smaller = (web s).size <= (web d).size in
    let small, large = if is_smaller then (s, d) else (d, s) in
    let one = web small and other = web large in
    small.merged <- Some large;
    is_any := true;
    let is_gone i = is_merged lines.(i) in
    let gone = Lines.filter is_gone (Lines.union one.read_on one.written_on) in
    let without_gone a b = Lines.diff (Lines.union a b) gone in
    Hashtbl.replace webs large.id
      {
        read_on = without_gone other.read_on one.read_on;
        written_on = without_gone other.written_on one.written_on;
        spans = Spans.fold add_span one.spans other.spans;
        size = other.size + one.size;
      }
  in
  let merge is_joined l =
    match (l.operands, defs l) with
    | Some s :: _, d :: _ ->
        let s = root s in
        if
          s != d && s.choices == d.choices && is_joined l s d
          && not (is_written_over s d || is_written_over d s)
        then become_one s d
    | _ -> ()
  in
  let is_rewritten r =
    match Hashtbl.find_opt webs r.id with
    | Some w -> Lines.min_elt w.written_on < Lines.max_elt w.written_on
    | None -> List.compare_length_with lives.writes.(r.id) 1 > 0
  in
  let is_step l s d =
    Isa.is_over_first (isa.writes l.node) && (is_rewritten s || is_rewritten d)
  in
  Array.iter (merge (fun l _ _ -> Isa.is_copy l.node)) lines;
  Array.iter (merge is_step) lines;
  let without_merged l =
    if is_merged l then { l with is_gone = true; operands = []; defs = [] }
    else l
  in
  (Array.map without_merged lines, !is_any)

(* The scan *)

(* The home of each register whose instruction can be run again for what it
   holds: it reads none that a line writes, and no other line writes it. *)
let find_made lines lives =
  let homes = Array.make (Array.length lives.writes) None in
  let is_constant s =
    let s = without_after s in
    is_literal s || is Op.Binary s || is Op.Buffer s
  in
  let find l =
    match defs l with
    | [ r ]
      when is Op.Call l.node
           && List.compare_length_with lives.writes.(r.id) 1 = 0
           && (not (Isa.is_copy l.node))
           && List.for_all Option.is_none l.operands
           && List.for_all is_constant (src_without_body l.node) ->
        homes.(r.id) <- Some (Made l.node)
    | _ -> ()
  in
  Array.iter find lines;
  homes

(* Counts as a register's mentions the lines that read or write it, by which the
   scan orders evictions. The end of each loop that reads it before writing it
   is one too: what the next trip reads is wanted sooner than what no trip
   does. *)
let count_mentions lines lives =
  let mentioned i l = defs l @ uses l @ lives.read_first.(i) in
  lines_of (Array.length lives.live) lines mentioned

(* The physical register of each register a line reads and of each it writes,
   and the registers filled before the line, in order. *)
type allocated = {
  mutable read : (register * int) list;
  mutable written : (register * int) list;
  mutable filled : (register * int) list;
  mutable from_memory : (register * int) option;
      (* the one read from its home, and which operand it is *)
}

(* The instruction that puts what [home] holds in the physical register [p]. *)
let fill_of (isa : Isa.t) home p =
  match Option.get home with
  | Slot slot -> isa.fill slot p
  | Made u ->
      let operands = List.map without_after (src_without_body u) in
      let code = Option.get (Isa.code u) in
      ins ~dtype:(dtype u) ~regs:[ p ] (List.hd operands) code
        (List.tl operands)

(* What each line was given, and each register's home. *)
let scan (isa : Isa.t) ctx lines lives file =
  let n = Array.length lines and count = Array.length lives.live in
  let result =
    Array.init n (fun _ ->
        { read = []; written = []; filled = []; from_memory = None })
  in
  (* The physical register that holds each register, and the register in each
     physical one. *)
  let real = Array.make count (-1) in
  let held = Array.make (Array.length file) None in
  (* The home of each register, and those with one. *)
  let homes = find_made lines lives and housed = ref [] in

  (* Lines before the scan's are dropped from what is asked of a register, so
     that each is passed once: the mentions and the spans ahead, and the last
     mention passed. *)
  let now = ref 0 in
  let mentions = count_mentions lines lives and live = Array.copy lives.live in
  let mentioned = Array.make count (-1) in
  let rec pass r =
    match mentions.(r.id) with
    | i :: rest when i < !now ->
        mentioned.(r.id) <- i;
        mentions.(r.id) <- rest;
        pass r
    | _ -> ()
  in
  let next r i =
    let rec from = function
      | i' :: rest -> if i' >= i then i' else from rest
      | [] -> n
    in
    pass r;
    from mentions.(r.id)
  in
  let is_live i r =
    let rec within = function
      | (first, last) :: rest -> first <= i && (i <= last || within rest)
      | [] -> false
    in
    let rec drop = function
      | (_, last) :: rest when last < !now -> drop rest
      | spans -> spans
    in
    live.(r.id) <- drop live.(r.id);
    within live.(r.id)
  in

  (* What each loop started with, by its last line, and which of those a trip
     has evicted before anything in the loop needed them where they were. *)
  let entered = Array.make n [] and unneeded = Array.make n [] in
  let rec leave_unneeded r = function
    | Some loop when mentioned.(r.id) < loop.first ->
        unneeded.(loop.last) <- r :: unneeded.(loop.last);
        leave_unneeded r loop.outer
    | _ -> ()
  in
  let rec need r = function
    | Some loop ->
        unneeded.(loop.last) <- List.filter (( != ) r) unneeded.(loop.last);
        need r loop.outer
    | None -> ()
  in

  let hold r p =
    if real.(r.id) >= 0 then held.(real.(r.id)) <- None;
    real.(r.id) <- p;
    if p >= 0 then held.(p) <- Some r
  in
  let give_home r p =
    if Option.is_none homes.(r.id) then begin
      homes.(r.id) <- Some (Slot (isa.assign_spill_slot ctx file.(p)));
      housed := r :: !housed
    end
  in

  (* Until which line the register [r] is wanted from line [i] on, and until
     which what [p] holds is: one that is not live is wanted less than any that
     is, and one that no line mentions less still. *)
  let wanted r i = if is_live i r then next r i else n + next r i in
  let until i p = match held.(p) with None -> 2 * n | Some r -> wanted r i in

  (* The one of [choices] but [taken] that holds no register mentioned from line
     [i] on, [preferred] if it is one, or else one whose register is not live,
     or else any: each time the one mentioned furthest, and of equals the first.
     What it held is evicted, and if it is live and has no home it is stored
     wherever it is written, as what is read next may have been written before
     the eviction, or after it in a loop that runs no trip. *)
  let take i ?(preferred = -1) ~taken choices =
    let is_free p = not (List.mem p taken) in
    let rec furthest best most k =
      if k = Array.length choices || most = 2 * n then best
      else
        let p = choices.(k) in
        let u = if is_free p then until i p else -1 in
        if u > most then furthest p u (k + 1) else furthest best most (k + 1)
    in
    let is_preferred =
      preferred >= 0
      && Array.mem preferred choices
      && is_free preferred
      && until i preferred = 2 * n
    in
    let p = if is_preferred then preferred else furthest (-1) (-1) 0 in
    if p < 0 then
      invalid_argf "line %d of a list has no register left to take" i;
    let evict r =
      if is_live i r then begin
        give_home r p;
        if next r !now > !now then leave_unneeded r lines.(!now).loop
      end;
      hold r (-1)
    in
    Option.iter evict held.(p);
    p
  in
  let fill ?(taken = []) i r choices =
    let p = take i ~taken choices in
    give_home r p;
    hold r p;
    result.(i).filled <- result.(i).filled @ [ (r, p) ]
  in

  (* The operands of the fewest choices come first, so that each leaves the next
     what it needs. *)
  let read i l =
    let now = result.(i) in
    let order r = (Array.length r.choices, r.id) in
    let in_order r0 r1 = Stdlib.compare (order r0) (order r1) in
    (* An operand that no register holds is read from its home, if the
       instruction can, where each register it could take holds one wanted
       before it is again. *)
    let from_memory r ~taken =
      let is_it s = match s with Some s -> root s == r | None -> false in
      let is_sooner again p = List.mem p taken || until i p <= again in
      match List.find_index is_it l.operands with
      | Some k
        when Option.is_none now.from_memory
             && Option.is_some homes.(r.id)
             && Array.for_all (is_sooner (wanted r (i + 1))) r.choices
             && List.length (List.filter is_it l.operands) = 1
             && Option.is_some
                  (isa.from_memory l.node k
                     (fill_of isa homes.(r.id) file.(r.choices.(0)))) ->
          Some (r, k)
      | _ -> None
    in
    let operand r =
      let taken = List.map snd now.read in
      let is_held () = real.(r.id) >= 0 in
      let from = if is_held () then None else from_memory r ~taken in
      if Option.is_some from then now.from_memory <- from
      else begin
        if not (is_held ()) then fill i r ~taken r.choices;
        now.read <- (r, real.(r.id)) :: now.read
      end
    in
    match uses l with
    | [] -> ()
    | [ r ] -> operand r
    | rs -> List.iter operand (List.sort_uniq in_order rs)
  in

  (* What a line writes may take the registers it reads last. What a register
     held is gone once it is written, so it is given one anew, its own if it
     can: those of the fewest choices first, as for operands, and of equals
     those that have one to keep. An instruction that writes over its first
     operand takes that operand's if it can, and no other's, one that writes
     apart none's, and a copy its operand's. One that can be run again is, where
     its result is read. *)
  let write i l =
    let now = result.(i) in
    let real_of = function Some r -> real.((root r).id) | None -> -1 in
    let first, others =
      match l.operands with
      | [ s ] when Isa.is_copy l.node -> (s, [])
      | _ -> written_over isa l
    in
    let first = real_of first and others = List.map real_of others in
    let release k r =
      let own = real.(r.id) in
      hold r (-1);
      (r, k, own)
    in
    let order (r, k, own) = (Array.length r.choices, own < 0, k) in
    let in_order d0 d1 = Stdlib.compare (order d0) (order d1) in
    let define (r, k, own) =
      let preferred = if k = 0 && own < 0 then first else own in
      let taken = List.map snd now.written @ if k = 0 then others else [] in
      let p = take (i + 1) ~preferred ~taken r.choices in
      hold r p;
      now.written <- (r, p) :: now.written
    in
    match defs l with
    | [] -> ()
    | [ r ] when is_made homes.(r.id) -> housed := r :: !housed
    | [ r ] -> define (release 0 r)
    | rs -> List.mapi release rs |> List.sort in_order |> List.iter define
  in

  (* Before a loop, what it mentions is given a register, the soonest mentioned
     first and then that of the fewest choices: no trip fills what one fill
     before the loop can hold, and the test a loop starts with fills nothing,
     since what follows the loop is reached from there. *)
  let start i loop =
    let order r = (next r i, Array.length r.choices, r.id) in
    let in_order r0 r1 = Stdlib.compare (order r0) (order r1) in
    let keep taken r =
      if Array.for_all (fun p -> List.mem p taken) r.choices then taken
      else begin
        if real.(r.id) < 0 then fill i r ~taken r.choices;
        real.(r.id) :: taken
      end
    in
    let is_wanted r = repeats loop && next r i < loop.last && is_live i r in
    let held_now () = List.filter_map Fun.id (Array.to_list held) in
    held_now () @ !housed
    |> List.filter is_wanted |> List.sort_uniq in_order
    |> List.fold_left keep [] |> ignore;
    List.map (fun r -> (r, real.(r.id))) (held_now ())
    |> List.sort (fun (r0, _) (r1, _) -> Int.compare r0.id r1.id)
  in
  (* A loop ends with the registers its start [entered] with, for the next trip,
     but the unneeded. One that may run no trip is left from its start, where
     what was filled elsewhere since is not there: what is back in its place
     needs the loops around to have started with it there. *)
  let finish i =
    let loop = Option.get lines.(i).loop in
    let entered = entered.(i) in
    let is_unneeded r = List.memq r unneeded.(i) in
    let restore (r, p) =
      pass r;
      if
        mentioned.(r.id) >= loop.first
        && is_live i r
        && real.(r.id) <> p
        && not (is_unneeded r)
      then fill i r [| p |]
    in
    if repeats loop then List.iter restore entered;
    let leave p = function
      | Some r when Option.is_some homes.(r.id) ->
          if not (List.exists (fun (r', p') -> r' == r && p' = p) entered) then
            hold r (-1)
          else if is_unneeded r then need r loop.outer
      | _ -> ()
    in
    if may_skip loop then Array.iteri leave held
  in

  let step i l =
    now := i;
    read i l;
    write i l;
    Option.iter (fun loop -> entered.(loop.last) <- start i loop) l.opens;
    if ends_loop i l then finish i
  in
  Array.iteri step lines;
  (result, homes)

(* Rewriting *)

let allocate (isa : Isa.t) ctx nodes =
  let lines, count, file = read_lines isa nodes in
  let lives = find_lives lines count in
  let lines, is_merged = merge_copies isa lines lives in
  (* A copy that is gone reads nothing. *)
  let lives = if is_merged then find_lives lines count else lives in
  let allocated, homes = scan isa ctx lines lives file in

  let replaced = Tbl.create (Array.length lines) in
  let find u = Option.value (Tbl.find_opt replaced u) ~default:u in
  (* The instruction [l] on the registers it was given. *)
  let instruction { read; written; from_memory; _ } l =
    let u = l.node in
    let operand held s =
      match held with
      | Some r when List.mem_assq (root r) read ->
          cast file.(List.assq (root r) read) (dtype s)
      | _ -> find s
    in
    let srcs = List.map2 operand l.operands (src_without_body u) in
    let u =
      match (defs l, srcs) with
      | (_ :: _ as defs), first :: rest ->
          let regs = List.map (fun r -> file.(List.assq r written)) defs in
          ins ~dtype:(dtype u) ~regs first (Option.get (Isa.code u)) rest
      | _ -> replace u ~src:(body u :: srcs)
    in
    match from_memory with
    | Some (r, k) ->
        let load = fill_of isa homes.(r.id) file.(r.choices.(0)) in
        Option.get (isa.from_memory u k load)
    | None -> u
  in
  let gone = v Op.Noop in
  (* What the readers of the line [i] take for it, and the lines in its
     place. *)
  let line i l =
    let u = l.node and now = allocated.(i) in
    let fill (r, p) = fill_of isa homes.(r.id) file.(p) in
    let fills = List.map fill now.filled in
    let spill (r, p) =
      match homes.(r.id) with
      | Some (Slot slot) -> Some (isa.spill slot file.(p))
      | _ -> None
    in
    let placed u = (u, fills @ (u :: List.filter_map spill now.written)) in
    let u', lines =
      if l.is_gone then (find (List.hd (src_without_body u)), [ gone ])
      else if List.exists (fun r -> is_made homes.(r.id)) (defs l) then
        (u, [ gone ])
      else if is Op.Call u then placed (instruction now l)
      else placed (replace u ~src:(List.map find (src u)))
    in
    if u' != u then Tbl.replace replaced u u';
    lines
  in
  List.concat (List.mapi line (Array.to_list lines))
