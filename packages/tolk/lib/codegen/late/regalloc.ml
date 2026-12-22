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

(* A list refused at a line of the list a file is allocated in, which [allocate]
   names by its line in the list it was given. *)
exception Refused_at of int * string

let refuse i fmt = Printf.ksprintf (fun s -> raise (Refused_at (i, s))) fmt
let slot r = (param_arg_of r).slot

let is_physical r =
  is Op.Buffer r && addrspace r = Some Dtype.Reg && slot r >= 0

(* The units of the physical register [r], each as a register. *)
let units_of r = List.init (Isa.units r) (Isa.part r)

(* Lists

   A list is numbered from 0. A loop is the lines from its range to the last
   that reads the range, which ends it. A branch is the lines from its If to its
   Endif, a loop that may run no trip and runs no second.

   Each file is allocated in turn. [read_lines] finds the units of its registers
   and [find_lives] the lines of each and where it is live, [merge_copies] makes
   some of them one, [scan] gives each a physical unit line by line, and
   [rewrite] writes the lines anew. The units of a register are read, written,
   live and stored apart. Only where each goes is one choice. *)

(* [exit] is the last line but [last] that leaves the loop, or [first] where
   none does: that loop runs once at least. *)
type loop = {
  first : int;
  exit : int;
  last : int;
  outer : loop option;
  is_branch : bool;
}

let may_skip loop = loop.is_branch || loop.exit > loop.first

(* Where the value of a unit is found once another takes its place: in a slot,
   in what the instruction that made it makes again, or in a register of a file
   allocated later. *)
type home = Slot of int | Made of t | Register of t

let is_made = function Some (Made _) -> true | _ -> false

(* A unit of a register of the list. A step that finds something of each unit
   keeps it in an array by [id]. Physical units are numbered by their slots, and
   [-1] is none. *)
type register = {
  id : int;
  mutable run : run;
  mutable at : int; (* its place in the run *)
  mutable merged : register option; (* the unit it became one with *)
}

(* Units in a row, and where the first may be. *)
and run = { choices : choices; mutable units : register array }

(* The first units of the choices that the file holds whole, one record for
   equal lists, numbered by [key], and whether each physical unit is one. *)
and choices = { firsts : int array; key : int; member : bool array }

type line = {
  node : t;
  operands : register list list;
      (* the units of each operand it reads, none for another file's *)
  results : register list list; (* those of each register it writes *)
  reads_others : bool; (* whether it reads what another file's lines write *)
  loop : loop option;
      (* the innermost around it, a range being outside its own *)
  opens : loop option; (* the loop a range or an If starts *)
  is_gone : bool; (* a copy whose registers became one *)
}

(* The units that a line reads, and those that it writes. *)
let uses l = List.concat l.operands
let defs l = List.concat l.results
let rec root r = match r.merged with Some r -> root r | None -> r

(* The lines that run: instructions, where a register is stated, and where a
   loop starts and ends. The others state orders and constants. *)
let runs u =
  match op u with
  | Op.Call | Op.Buffer | Op.Range | Op.End | Op.If | Op.Endif -> true
  | _ -> false

let opens_loop u = is Op.Range u || is Op.If u

(* A copy between two units that became one. *)
let is_merged l =
  match (uses l, defs l) with
  | [ s ], [ d ] -> Isa.is_copy l.node && root s == root d
  | _ -> false

(* Whether [r] is one of [units], or became one with it. *)
let is_among r units = List.exists (fun r' -> root r' == root r) units

(* The units of the operand that an instruction writes its first result over, if
   it does, and those whose registers the result may not take. The first may be
   one of them. *)
let written_over (isa : Isa.t) l =
  match (isa.writes l.node, l.operands) with
  | Over_first, first :: _ ->
      (first, List.filter (fun r -> not (is_among r first)) (uses l))
  | Over_first_alone, first :: others -> (first, List.concat others)
  | Apart, _ -> ([], uses l)
  | _ -> ([], [])

(* The operands of the lines up to the last jump out of the loop that [l]
   opens. *)
let ahead lines l =
  match l.opens with
  | Some { first; exit; _ } ->
      let operands k = lines.(first + 1 + k).operands in
      List.concat (List.init (exit - first) operands)
  | None -> []

let ends_loop i l = match l.loop with Some l -> l.last = i | None -> false

(* The innermost loop around each line, and the loop it opens. *)
let loops nodes =
  let n = Array.length nodes in
  let opened = Tbl.create 8 in
  let exit = Array.init n Fun.id and last = Array.make n (-1) in
  let read i s =
    if opens_loop s then
      match Tbl.find_opt opened s with
      | Some first when last.(first) < i ->
          if last.(first) >= 0 then exit.(first) <- last.(first);
          last.(first) <- i
      | _ -> ()
  in
  Array.iteri
    (fun i u ->
      if opens_loop u then Tbl.replace opened u i
      else if runs u && not (Isa.is_label u) then List.iter (read i) (src u))
    nodes;
  let current = ref None in
  Array.mapi
    (fun first u ->
      let outer = !current in
      (match outer with
      | Some l when l.last = first -> current := l.outer
      | _ -> ());
      if not (opens_loop u) then (outer, None)
      else begin
        let last = last.(first) in
        if last < first then refuse first "opens no loop";
        let exit = exit.(first) and is_branch = is Op.If u in
        current := Some { first; exit; last; outer; is_branch };
        (outer, !current)
      end)
    nodes

(* The choices of a register in the file of [size] units where [has] holds, one
   record for equal lists. Where none is whole in the file but one meets it, the
   line [i] is refused. Where none meets it, the register is another file's. Few
   lists are met. *)
let choices_where ~size has =
  let lists = ref [] in
  let is_whole c = List.for_all has (units_of c) in
  let meets c = List.exists has (units_of c) in
  fun i choices ->
    match List.assq_opt choices !lists with
    | Some c -> c
    | None ->
        let firsts =
          Array.of_list (List.map slot (List.filter is_whole choices))
        in
        if firsts = [||] && List.exists meets choices then
          refuse i "writes a register that its file holds no choice of whole";
        let c =
          match List.find_opt (fun (_, c) -> c.firsts = firsts) !lists with
          | Some (_, c) -> c
          | None ->
              let member = Array.make size false in
              Array.iter (fun p -> member.(p) <- true) firsts;
              { firsts; key = List.length !lists; member }
        in
        lists := (choices, c) :: !lists;
        c

(* The lines of a list and how many units they have. A register goes by its
   name: a virtual one by its own, an instruction's by the instruction, and a
   physical one by those of its units. *)
let read_lines (isa : Isa.t) ~size has nodes =
  let nodes = Array.of_list nodes in
  let choices_where = choices_where ~size has in
  (* The units of each register, none for another file's. *)
  let named = Tbl.create (Array.length nodes) and count = ref 0 in
  let new_run i choices =
    let ({ firsts; _ } as own) = choices_where i choices in
    if firsts = [||] then []
    else begin
      let run = { choices = own; units = [||] } in
      let unit at =
        incr count;
        { id = !count - 1; run; at; merged = None }
      in
      run.units <- Array.init (Isa.units (List.hd choices)) unit;
      Array.to_list run.units
    end
  in
  let state i name choices =
    if not (Tbl.mem named name) then Tbl.replace named name (new_run i choices)
  in
  let define i { Isa.name; choices } =
    match Isa.part_of name with
    | Some (whole, _, _) -> state i whole choices
    | None when is_physical name ->
        List.iter (fun p -> state i p [ p ]) (units_of name)
    | None -> state i name choices
  in
  (* The units that [name] stands for, [None] if no line writes it. *)
  let units i name =
    match Isa.part_of name with
    | Some (whole, first, k) ->
        let part units =
          if units <> [] && first + k > List.length units then
            refuse i "names a part past its register";
          List.take k (List.drop first units)
        in
        Option.map part (Tbl.find_opt named whole)
    | None when is_physical name -> (
        match List.filter_map (Tbl.find_opt named) (units_of name) with
        | [] -> None
        | units -> Some (List.concat units))
    | None -> Tbl.find_opt named name
  in
  let defined =
    Array.map (fun u -> if runs u then Isa.defined isa u else []) nodes
  in
  Array.iteri (fun i -> List.iter (define i)) defined;
  let read i s =
    match Isa.vdef s with
    | None -> None
    | Some name ->
        let units = units i name in
        if Option.is_none units && not (is_physical name) then
          refuse i "reads a register no line writes";
        units
  in
  let loops = loops nodes in
  let line i node =
    let read =
      if is Op.Call node then List.map (read i) (src_without_body node) else []
    in
    let operands = List.map (Option.value ~default:[]) read in
    let write (d : Isa.defined) = Option.get (units i d.name) in
    let results = List.map write defined.(i) in
    let is_others = function Some [] -> true | _ -> false in
    let reads_others = List.exists is_others read and is_gone = false in
    let loop, opens = loops.(i) in
    let l = { node; operands; results; reads_others; loop; opens; is_gone } in
    let rec is_ahead = function
      | Some l -> i <= l.exit || is_ahead l.outer
      | None -> false
    in
    if ends_loop i l && (uses l <> [] || defs l <> []) then
      refuse i "ends a loop and has registers";
    if is_ahead loop && defs l <> [] then
      refuse i "writes a register before a jump out of a loop around it";
    l
  in
  (Array.mapi line nodes, !count)

(* Lives

   A unit is live at a line if a path from it reads the unit before it writes
   it. A path may skip a branch, and a loop that a line leaves from its first
   lines. From the end of any loop it runs the loop again or leaves it. *)

(* What is found of the units, in order: by unit, the lines that read it and
   that write it and the spans it is live in, and by the last line of each loop,
   the units it reads before it writes them. *)
type lives = {
  reads : int list array;
  writes : int list array;
  live : (int * int) list array;
  read_first : register list array;
}

(* The lines of each of [count] units that [of_line] gives it. *)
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

(* The units each loop reads before it writes them, by its last line. *)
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
    if not loop.is_branch then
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
  (* The end of the span being found of each unit, or -1. *)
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
      match (writes.(id), reads.(id)) with
      | i :: _, _ ->
          refuse i
            "is the first to write a register that a path reads without it"
      | [], reads -> refuse (List.hd reads) "reads a register no line writes"
  in
  Array.iteri check until;
  { reads; writes; live; read_first }

(* Merging copies

   The two units of a copy become one where neither is written while the other
   holds a value still to be read. A copy between the two leaves both with one
   value, so it is no such write. The copy is then gone from the list. Two
   registers of one length become one where they have the same choices. A
   shorter becomes a part of a longer where it may take that part wherever the
   longer may be, and each unit of the one becomes one with the unit at its
   place in the other.

   So do, once the copies are merged, the first operand of an instruction that
   writes over it and its result, where either is written more than once and
   both have one length: a sum that takes several steps between its copies stays
   in one register. Where neither is, the scan gives the result the operand's
   register, and the two keep their own homes. *)

(* The lines of a unit that may become one with others. *)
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

(* The most units that the registers of a line keep from one more: each is as
   wide as the widest at most, and keeps the places that its block meets. *)
let most_taken lines =
  let registers l =
    List.filter (( <> ) []) (ahead lines l @ l.operands @ l.results)
  in
  (* The units of a physical register are each a run. *)
  let block units =
    let run = (List.hd units).run in
    Isa.block (Int.max (List.length units) (Array.length run.units))
  in
  let count (most, widest) l =
    let registers = registers l in
    ( Int.max most (List.length registers),
      List.fold_left (fun w units -> Int.max w (block units)) widest registers
    )
  in
  let most, widest = Array.fold_left count (1, 1) lines in
  (most - 1) * widest

(* The lines with their copies merged, and whether any two units became one. *)
let merge_copies (isa : Isa.t) lines lives =
  let webs = Hashtbl.create 16 and is_any = ref false in
  let taken = lazy (most_taken lines) in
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
    match l.results with
    | d :: _ -> is_among a d && is_among b (snd (written_over isa l))
    | [] -> false
  in
  (* Whether a line writes [a] while [b] holds a value still to be read. It goes
     over the lines of the smaller. *)
  let is_written_over a b =
    let wa = web a and wb = web b in
    let at i =
      let l = lines.(i) in
      (not (Isa.is_copy l.node && is_among b (uses l)))
      && (is_in (i + 1) wb.spans
         || is_among b (defs l)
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
  (* Whether the first unit of a run of [short] may be [first] units into one of
     [long] wherever that is, by the lists of choices. *)
  let fits = Hashtbl.create 16 in
  let may_take short long first =
    let key = (short.key, long.key, first) in
    match Hashtbl.find_opt fits key with
    | Some fit -> fit
    | None ->
        let member = short.member in
        let is_choice p =
          p + first < Array.length member && member.(p + first)
        in
        let fit = Array.for_all is_choice long.firsts in
        Hashtbl.replace fits key fit;
        fit
  in
  (* The unit [s] becomes one with the unit [d], and with it each other unit of
     the shorter run with the one at its place in the longer. *)
  let merge_runs s d =
    let length r = Array.length r.run.units in
    let is_within = length s <= length d and is_same = length s = length d in
    let short, long = if is_within then (s, d) else (d, s) in
    let first = long.at - short.at in
    (* The shorter is then fixed to the places of the longer, which must be more
       than any line's others take. *)
    let is_fit () =
      if is_same then s.run.choices == d.run.choices
      else
        let choices = long.run.choices in
        Array.length choices.firsts * Isa.block (length long) > Lazy.force taken
        && may_take short.run.choices choices first
    in
    let pair k r =
      let r' = long.run.units.(first + k) in
      if is_within then (r, r') else (r', r)
    in
    let is_apart (s, d) = not (is_written_over s d || is_written_over d s) in
    if first >= 0 && first + length short <= length long && is_fit () then begin
      let pairs = Array.mapi pair short.run.units in
      if Array.for_all is_apart pairs then begin
        let run = long.run in
        Array.iter (fun (s, d) -> become_one s d) pairs;
        run.units <- Array.map root run.units;
        Array.iteri
          (fun at r ->
            r.run <- run;
            r.at <- at)
          run.units
      end
    end
  in
  let merge is_joined l =
    match (l.operands, l.results) with
    | (s :: _ as operand) :: _, (d :: _ as result) :: _ ->
        let s = root s and d = root d in
        if
          s.run != d.run && is_joined l s d
          && List.compare_lengths operand result = 0
        then merge_runs s d
    | _ -> ()
  in
  let is_rewritten r =
    match Hashtbl.find_opt webs r.id with
    | Some w -> Lines.min_elt w.written_on < Lines.max_elt w.written_on
    | None -> List.compare_length_with lives.writes.(r.id) 1 > 0
  in
  (* Within a longer run the result would have fewer registers to take. *)
  let is_step l s d =
    Isa.is_over_first (isa.writes l.node)
    && Array.length s.run.units = Array.length d.run.units
    && (is_rewritten s || is_rewritten d)
  in
  Array.iter (merge (fun l _ _ -> Isa.is_copy l.node)) lines;
  Array.iter (merge is_step) lines;
  let is_renamed r = Option.is_some r.merged in
  let merged l =
    if is_merged l then { l with is_gone = true; operands = []; results = [] }
    else if
      not (List.exists is_renamed (uses l) || List.exists is_renamed (defs l))
    then l
    else
      let operands = List.map (List.map root) l.operands in
      let results = List.map (List.map root) l.results in
      { l with operands; results }
  in
  if !is_any then (Array.map merged lines, true) else (lines, false)

(* The scan *)

(* The home of each unit whose instruction can be run again for what it holds:
   it reads none that a line writes, it is a register of one unit, and no other
   line writes it. *)
let find_made lines lives =
  let homes = Array.make (Array.length lives.writes) None in
  let is_constant s =
    let s = without_after s in
    is_literal s || is Op.Binary s || is Op.Buffer s
  in
  let find l =
    match l.results with
    | [ [ r ] ]
      when is Op.Call l.node
           && uses l = []
           && Array.length r.run.units = 1
           && List.compare_length_with lives.writes.(r.id) 1 = 0
           && (not (Isa.is_copy l.node))
           && (not l.reads_others)
           && List.for_all is_constant (src_without_body l.node) ->
        homes.(r.id) <- Some (Made l.node)
    | _ -> ()
  in
  Array.iter find lines;
  homes

(* Counts as a unit's mentions the lines that read or write it, by which the
   scan orders evictions. The end of each loop that reads it before writing it
   is one too: what the next trip reads is wanted sooner than what no trip
   does. *)
let count_mentions lines lives =
  let mentioned i l = defs l @ uses l @ lives.read_first.(i) in
  lines_of (Array.length lives.live) lines mentioned

(* The physical unit of each unit a line reads and of each it writes, and the
   units filled before the line, in order. *)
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
  | Register r -> Isa.copy ~reg:p r

(* [units] by the run they are of, in the order the first of each is. *)
let rec by_run = function
  | [] -> []
  | r :: _ as units ->
      let own, others = List.partition (fun r' -> r'.run == r.run) units in
      own :: by_run others

(* What each line was given, and each unit's home, of a file of [size] units.
   [new_home ~restoring i p] is a home for what the physical unit [p] holds at
   the line [i], which ends a loop and puts registers back if [restoring]. *)
let scan (isa : Isa.t) ~size ~new_home lines lives =
  let n = Array.length lines and count = Array.length lives.live in
  let result =
    Array.init n (fun _ ->
        { read = []; written = []; filled = []; from_memory = None })
  in
  (* The physical unit that holds each unit, and the unit in each physical
     one. *)
  let real = Array.make count (-1) in
  let held = Array.make size None in
  (* The home of each unit, and those with one. *)
  let homes = find_made lines lives and housed = ref [] in

  (* Lines before the scan's are dropped from what is asked of a unit, so that
     each is passed once: the mentions and the spans ahead, and the last mention
     passed. *)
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
  let rec from (i : int) = function
    | i' :: rest -> if i' >= i then i' else from i rest
    | [] -> n
  in
  let next r i =
    pass r;
    from i mentions.(r.id)
  in
  let rec within (i : int) = function
    | (first, last) :: rest -> first <= i && (i <= last || within i rest)
    | [] -> false
  in
  let rec drop = function
    | (_, last) :: rest when last < !now -> drop rest
    | spans -> spans
  in
  let is_live i r =
    live.(r.id) <- drop live.(r.id);
    within i live.(r.id)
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
      let restoring = ends_loop !now lines.(!now) in
      homes.(r.id) <- Some (new_home ~restoring !now p);
      housed := r :: !housed
    end
  in

  (* Until which line the unit [r] is wanted from line [i] on, and until which
     what [p] holds is: one that is not live is wanted less than any that is,
     and one that no line mentions less still. *)
  let wanted r i = if is_live i r then next r i else n + next r i in
  let until i p = match held.(p) with None -> 2 * n | Some r -> wanted r i in

  (* What [r] held is evicted. If it is live and has no home it is stored
     wherever it is written, as what is read next may have been written before
     the eviction, or after it in a loop that runs no trip. *)
  let evict i r =
    if is_live i r then begin
      give_home r real.(r.id);
      if next r !now > !now then leave_unneeded r lines.(!now).loop
    end;
    hold r (-1)
  in

  (* Where a run starts, if one of its units is in a register. *)
  let start_of run =
    let start r = if real.(r.id) < 0 then None else Some (real.(r.id) - r.at) in
    Option.value (Array.find_map start run.units) ~default:(-1)
  in

  (* The physical unit that the run of [units] starts from, where they are in
     none of [taken]: where it is, if one of its units there is live. If not,
     the one of its choices where no unit holds a register mentioned from line
     [i] on, [preferred] if it is one, or else no live one, or else any: each
     time the one mentioned furthest, and of equals the first. It is [-1] where
     each meets [taken]. *)
  let take i ?(preferred = -1) ~taken units =
    let run = (List.hd units).run in
    let { firsts; member; _ } = run.choices in
    let rec is_open_to units p =
      match units with
      | r :: rest -> (not (List.mem (p + r.at) taken)) && is_open_to rest p
      | [] -> true
    in
    let is_open = is_open_to units in
    let is_own p =
      match held.(p) with Some r -> r.run == run | None -> false
    in
    let until p = if is_own p then 2 * n else until i p in
    let later =
      if Array.length run.units = 1 then units
      else
        let is_later r = List.memq r units || next r i < n in
        List.filter is_later (Array.to_list run.units)
    in
    let rec until_first units p =
      match units with
      | r :: rest -> Int.min (until (p + r.at)) (until_first rest p)
      | [] -> 2 * n
    in
    let rec furthest best most k =
      if k = Array.length firsts || most = 2 * n then best
      else
        let p = firsts.(k) in
        let u = if is_open p then until_first later p else -1 in
        if u > most then furthest p u (k + 1) else furthest best most (k + 1)
    in
    let is_there r = real.(r.id) >= 0 && is_live i r in
    let start = start_of run in
    let is_free p = List.for_all (fun r -> until (p + r.at) = 2 * n) units in
    let is_preferred p =
      p >= 0 && p < size && member.(p) && is_open p && is_free p
    in
    if start >= 0 && Array.exists is_there run.units && is_open start then start
    else if is_preferred preferred then preferred
    else furthest (-1) (-1) 0
  in
  let take_or_refuse i ?preferred ~taken units =
    let p = take i ?preferred ~taken units in
    if p < 0 then refuse !now "has no register left to take";
    p
  in

  (* Puts [units] where their run starts from [p]. Its others leave the
     registers they are in elsewhere, and where one is still to be written its
     place is kept, if nothing else wants it. *)
  let put i p units =
    let all = (List.hd units).run.units in
    let leave r =
      if real.(r.id) >= 0 && real.(r.id) <> p + r.at then evict i r
    in
    let enter r =
      if real.(r.id) <> p + r.at then begin
        Option.iter (evict i) held.(p + r.at);
        hold r (p + r.at)
      end
    in
    let is_kept r =
      real.(r.id) < 0
      && (not (is_live i r))
      && next r i < n
      && until i (p + r.at) = 2 * n
    in
    if Array.length all > 1 then Array.iter leave all;
    List.iter enter units;
    if Array.length all > 1 then
      Array.iter (fun r -> if is_kept r then enter r) all
  in
  let fill_at i p units =
    let absent = List.filter (fun r -> real.(r.id) <> p + r.at) units in
    put i p units;
    let fill r =
      give_home r (p + r.at);
      result.(i).filled <- result.(i).filled @ [ (r, p + r.at) ]
    in
    List.iter fill absent
  in
  let is_absent r = real.(r.id) < 0 in
  let places units = List.map (fun r -> real.(r.id)) units in

  (* By the fewest units that a register may take, those of a run together. *)
  let room run = Array.length run.choices.firsts * Array.length run.units in
  let order r = (room r.run, r.run.units.(0).id, r.at) in
  let in_order r0 r1 = Stdlib.compare (order r0) (order r1) in

  (* What a line reads, a loop's start also what the lines up to its jump out
     do: they then fill nothing, and every way out finds the registers that the
     loop started with. The operands that may take the fewest units come first,
     so that each leaves the next what it needs. *)
  let read i l =
    let now = result.(i) in
    (* An operand of one unit that no register holds is read from its home, if
       the instruction can, where each register it could take holds one wanted
       before it is again. *)
    let from_memory r ~taken =
      let is_it s = List.memq r s in
      let is_sooner again p = List.mem p taken || until i p <= again in
      let places = Array.map (fun p -> p + r.at) r.run.choices.firsts in
      match (homes.(r.id), List.find_index is_it l.operands) with
      | (Some (Slot _ | Made _) as home), Some k
        when Option.is_none now.from_memory
             && Array.for_all (is_sooner (wanted r (i + 1))) places
             && List.compare_length_with (List.filter is_it l.operands) 1 = 0
             && List.compare_length_with (List.nth l.operands k) 1 = 0
             && Option.is_some
                  (isa.from_memory l.node k
                     (fill_of isa home (Isa.reg places.(0)))) ->
          Some (r, k)
      | _ -> None
    in
    let operand units =
      let taken = List.map snd now.read in
      let from =
        match units with
        | [ r ] when is_absent r -> from_memory r ~taken
        | _ -> None
      in
      if Option.is_some from then now.from_memory <- from
      else begin
        if List.exists is_absent units then
          fill_at i (take_or_refuse i ~taken units) units;
        now.read <- List.map (fun r -> (r, real.(r.id))) units @ now.read
      end
    in
    let reads = List.concat (ahead lines l) @ uses l in
    List.iter operand (by_run (List.sort_uniq in_order reads))
  in

  (* What a line writes may take the registers it reads last. What a register
     held is gone once it is written, so it is given one anew, its own if it
     can: those that may take the fewest units first, as for operands, and of
     equals those that have one to keep. An instruction that writes over its
     first operand takes that operand's if it can, and no other's; one that
     writes apart takes none's, and a copy its operand's. One that can be run
     again is, where its result is read. The units of a physical register are
     each a run. *)
  let write i l =
    let now = result.(i) in
    let first, others =
      match l.operands with
      | [ s ] when Isa.is_copy l.node -> (s, [])
      | _ -> written_over isa l
    in
    let others = places others in
    let over_first = match places first with p :: _ -> p | [] -> -1 in
    let release k units =
      let own = start_of (List.hd units).run in
      List.iter (fun r -> hold r (-1)) units;
      (units, k, own)
    in
    let order (units, k, own) = (room (List.hd units).run, own < 0, k) in
    let in_order d0 d1 = Stdlib.compare (order d0) (order d1) in
    let result = match l.results with d :: _ -> d | [] -> [] in
    let define (units, _, own) =
      let is_result = List.exists (fun r -> List.memq r result) units in
      let over =
        if over_first < 0 then -1 else over_first - (List.hd units).at
      in
      let preferred = if is_result && own < 0 then over else own in
      let taken = List.map snd now.written @ if is_result then others else [] in
      put (i + 1) (take_or_refuse (i + 1) ~preferred ~taken units) units;
      now.written <- List.map (fun r -> (r, real.(r.id))) units @ now.written
    in
    match defs l with
    | [ r ] when is_made homes.(r.id) -> housed := r :: !housed
    | defs ->
        by_run defs |> List.mapi release |> List.sort in_order
        |> List.iter define
  in

  (* Before a loop, what it mentions is given a register where one is left by
     what its first lines read, which stays: the soonest mentioned first, then
     that of the fewest units. No trip fills what one fill before the loop can
     hold. *)
  let start i loop =
    let order r = (next r i, order r) in
    let in_order r0 r1 = Stdlib.compare (order r0) (order r1) in
    let keep taken units =
      let is_own p = List.exists (fun r -> real.(r.id) = p) units in
      let others = List.filter (Fun.negate is_own) taken in
      if List.exists is_absent units then begin
        let p = take i ~taken:others units in
        if p >= 0 then fill_at i p units
      end;
      places units @ others
    in
    let is_wanted r =
      (not loop.is_branch) && next r i < loop.last && is_live i r
    in
    let held_now () = List.filter_map Fun.id (Array.to_list held) in
    held_now () @ !housed
    |> List.filter is_wanted |> List.sort_uniq in_order |> by_run
    |> List.fold_left keep (List.map snd result.(i).read)
    |> ignore;
    List.map (fun r -> (r, real.(r.id))) (held_now ())
    |> List.sort (fun (r0, _) (r1, _) -> Int.compare r0.id r1.id)
  in
  (* The ways out of a loop, and into its next trip, all find what its start
     [entered] with. What the next trip reads is put back, but the unneeded.
     What a loop that may run no trip holds elsewhere than it started with is
     not there on every way: it leaves its register, and is stored if it is
     live. *)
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
      then fill_at i (p - r.at) [ r ]
    in
    if not loop.is_branch then List.iter restore entered;
    let leave p r =
      if not (List.exists (fun (r', p') -> r' == r && p' = p) entered) then
        evict i r
      else if is_unneeded r then need r loop.outer
    in
    if may_skip loop then Array.iteri (fun p r -> Option.iter (leave p) r) held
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

(* The lines of a file's allocation, each followed by the line of the list given
   to [allocate] that it comes of. *)
let rewrite (isa : Isa.t) (ctx : Isa.linear_ctx) lines allocated homes origins =
  let replaced = Tbl.create (Array.length lines) in
  let find u = Option.value (Tbl.find_opt replaced u) ~default:u in
  (* Each physical register is made once. *)
  let made = Hashtbl.create 32 in
  let reg ?(units = 1) p =
    match Hashtbl.find_opt made (units, p) with
    | Some r -> r
    | None ->
        let r = Isa.reg ~units p in
        Hashtbl.replace made (units, p) r;
        r
  in
  (* What an instruction reads for its operand [u] of another file's register. A
     part, an order or a cast of a line that was replaced is of the new line, as
     the next file's lines name its registers so. *)
  let rec operand_of u =
    match Tbl.find_opt replaced u with
    | Some u' -> u'
    | None -> (
        match op u with
        | Op.Shrink | Op.After | Op.Cast | Op.Bitcast ->
            let srcs = src u in
            let srcs' = List.map operand_of srcs in
            let u' =
              if List.for_all2 ( == ) srcs srcs' then u
              else replace u ~src:srcs'
            in
            Tbl.replace replaced u u';
            u'
        | _ -> u)
  in
  (* The physical register of [units], a run that starts with their first. *)
  let real held units =
    let p = List.assq (List.hd units) held in
    reg ~units:(List.length units) p
  in
  (* The instruction [l] on the registers it was given. *)
  let instruction { read; written; from_memory; _ } l =
    let u = l.node in
    let operand units s =
      match units with
      | r :: _ when List.mem_assq r read -> cast (real read units) (dtype s)
      | _ -> operand_of s
    in
    let srcs = List.map2 operand l.operands (src_without_body u) in
    let define r = function
      | [] -> r
      | _ when is_physical r -> r
      | units -> real written units
    in
    (* A register that goes by its instruction, and that a later file places, is
       named: two instructions that read one physical register at two times
       would be one node. *)
    let own = function
      | [] -> Isa.vreg (ctx.vregs ()) (dtype u) (isa.choices u)
      | units -> real written units
    in
    let u =
      match (l.results, srcs) with
      | _ :: _, first :: rest ->
          let regs =
            match Isa.regs u with
            | [] -> List.map own l.results
            | stated -> List.map2 define stated l.results
          in
          ins ~dtype:(dtype u) ~regs first (Option.get (Isa.code u)) rest
      | _ -> replace u ~src:(body u :: srcs)
    in
    match from_memory with
    | Some (r, k) ->
        let at = r.run.choices.firsts.(0) + r.at in
        let load = fill_of isa homes.(r.id) (reg at) in
        Option.get (isa.from_memory u k load)
    | None -> u
  in
  let gone = v Op.Noop in
  (* What the readers of the line [i] take for it, and the lines in its
     place. *)
  let line i l =
    let u = l.node and now = allocated.(i) in
    let fill (r, p) = fill_of isa homes.(r.id) (reg p) in
    let fills = List.map fill now.filled in
    let spill (r, p) =
      match homes.(r.id) with
      | Some (Slot slot) -> Some (isa.spill slot (reg p))
      | Some (Register home) -> Some (Isa.copy ~reg:home (reg p))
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
    List.map (fun u -> (u, origins.(i))) lines
  in
  let lines = List.concat (List.mapi line (Array.to_list lines)) in
  (List.map fst lines, Array.of_list (List.map snd lines))

(* Files *)

(* A home for what the physical unit [p] of [file] holds at the line [i]. *)
let new_home (isa : Isa.t) (ctx : Isa.linear_ctx) (file : Isa.file) ~restoring i
    p =
  match file.overflow with
  | Frame -> Slot (isa.assign_spill_slot ctx (Isa.reg p))
  | Into next -> Register (Isa.vreg (ctx.vregs ()) Dtype.Uint64 next.registers)
  | Refused when restoring ->
      refuse i
        "ends a loop whose ways out leave a register in two places, and its \
         file overflows nowhere"
  | Refused -> refuse i "needs more registers than its file has"

let allocate_file (isa : Isa.t) (ctx : Isa.linear_ctx) (nodes, origins)
    (file : Isa.file) =
  let size =
    List.fold_left (fun n r -> Int.max n (slot r + 1)) 0 file.registers
  in
  let in_file = Array.make size false in
  List.iter (fun r -> in_file.(slot r) <- true) file.registers;
  let has r = slot r < size && in_file.(slot r) in
  let new_home = new_home isa ctx file in
  try
    let lines, count = read_lines isa ~size has nodes in
    let lives = find_lives lines count in
    let lines, is_merged = merge_copies isa lines lives in
    (* A copy that is gone reads nothing. *)
    let lives = if is_merged then find_lives lines count else lives in
    let allocated, homes = scan isa ~size ~new_home lines lives in
    rewrite isa ctx lines allocated homes origins
  with Refused_at (i, s) -> raise (Refused_at (origins.(i), s))

(* Whether a line writes a register that no file gave a physical one. *)
let is_left u =
  is Op.Call u
  &&
  match Isa.regs u with
  | [] -> Isa.code u <> None && dtype u <> Dtype.Void
  | regs -> not (List.for_all is_physical regs)

let allocate ~threads (isa : Isa.t) ctx nodes =
  let origins = Array.init (List.length nodes) Fun.id in
  try
    let nodes, origins =
      List.fold_left (allocate_file isa ctx) (nodes, origins)
        (isa.files threads)
    in
    List.iteri
      (fun i u ->
        if is_left u then refuse origins.(i) "writes a register no file holds")
      nodes;
    nodes
  with Refused_at (i, s) -> invalid_argf "line %d of a list %s" i s
