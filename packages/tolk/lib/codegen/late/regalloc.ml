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

(* Refuses a list at its line [i]. *)
let refuse i fmt = Printf.ksprintf (invalid_argf "line %d of a list %s" i) fmt
let slot r = (param_arg_of r).slot

let is_physical r =
  is Op.Buffer r && addrspace r = Some Dtype.Reg && slot r >= 0

(* The units of the physical register [r], each as a register. *)
let units_of r = List.init (Isa.units r) (Isa.part r)

(* Lists

   A list is numbered from 0. A loop is the lines from its range to the one that
   reads the range, which ends it. A branch is the lines from its If to its
   Endif, a loop that may run no trip and runs no second.

   [read_lines] finds the units of the registers that each line names, each unit
   of one file. Each file is then allocated in turn: [find_lives] finds the
   lines of its units and where each is live, [merge_copies] makes some of them
   one, [scan] gives each a physical unit line by line, and [find_stores] finds
   the lines after which a unit is stored in its home. The moves beside a line,
   which fill units before it and store them after it, are of the line, so that
   the lines and their numbers stay. Where a file moves a unit from or to a
   later one, that file's allocation takes the move for what the line reads or
   writes, in its turn. [rewrite] then writes the list. The units of a register
   are read, written, live and stored apart. Only where each goes is one
   choice. *)

type loop = {
  first : int;
  last : int;
  outer : loop option;
  is_branch : bool; (* a loop that is none runs once at least *)
}

(* A unit of a register of the list. A step that finds something of each unit
   keeps it in an array by [id]. Physical units are numbered by their slots, and
   [-1] is none. *)
type register = {
  id : int;
  mutable run : run;
  mutable at : int; (* its place in the run *)
  mutable merged : register option; (* the unit it became one with *)
  mutable home : home option;
}

(* Where the value of a unit is found once another takes its place: in a slot,
   in what the instruction that made it makes again, or in a unit of a file
   allocated later. *)
and home = Slot of int | Made of t | Unit of register

(* Units in a row, and where the first may be. *)
and run = { choices : choices; mutable units : register array }

(* The first units of the choices that the file holds whole, one record for
   equal lists, numbered by [key], and whether each physical unit is one. *)
and choices = {
  file : int; (* its place among the files, or -1 if none holds a unit *)
  firsts : int array;
  key : int;
  member : bool array;
}

(* A unit put in the physical unit [into] from its home. Where that is a unit of
   a later file, [from] is the physical one it is in, once that file has it. *)
type fill = { unit : register; into : int; from : int }

(* What the files allocated so far leave of a line for those after them and for
   [rewrite], with the homes of its units and the units they became one with. *)
type placed = {
  mutable read : (register * int) list;
      (* the physical unit of each unit that the node reads *)
  mutable from_memory : (register * int) option;
      (* the one that it reads from its home, and which operand it is *)
  mutable fills : fill list; (* before the line, in order *)
  mutable written : (register * int) list;
      (* the physical unit of each unit that the node writes, and of each home
         that is a unit after what it keeps, in the order they are stored *)
  mutable stored : (register * int) list;
      (* those of [written] that are put in their homes *)
}

type line = {
  node : t;
  operands : register list list;
      (* the units of each operand it reads, none for what no line writes *)
  results : register list list; (* those of each register it writes *)
  loads : register list;
  stores : register list;
      (* the units that the moves of the files before read and write beside
         it *)
  is_constant : bool; (* whether it reads nothing that a line writes *)
  loop : loop option;
      (* the innermost around it, a range being outside its own *)
  opens : loop option; (* the loop a range or an If starts *)
  placed : placed; (* one for the line, whichever file sees it *)
}

let unplaced () =
  { read = []; from_memory = None; fills = []; written = []; stored = [] }

(* What stands for a line that left its list. *)
let gone = v Op.Noop

let no_line =
  {
    node = gone;
    operands = [];
    results = [];
    loads = [];
    stores = [];
    is_constant = true;
    loop = None;
    opens = None;
    placed = unplaced ();
  }

(* The units that a line reads, and those that it writes. *)
let uses l = l.loads @ List.concat l.operands
let defs l = List.concat l.results @ l.stores
let rec root r = match r.merged with Some r -> root r | None -> r
let is_made r = match (root r).home with Some (Made _) -> true | _ -> false
let opens_loop u = is Op.Range u || is Op.If u

(* A copy from a unit to itself, as one between two that became one is. *)
let is_merged l =
  match (l.operands, l.results) with
  | [ [ s ] ], [ [ d ] ] -> Isa.is_copy l.node && root s == root d
  | _ -> false

(* Whether [r] is one of [units], or became one with it. *)
let is_among r units = List.exists (fun r' -> root r' == root r) units

(* The operands that an instruction may write its first result over, by their
   units, if it must write over one, and the units whose registers the result
   may not take. The first operand may be one of them. *)
let written_over (isa : Isa.t) l =
  let read = List.concat l.operands in
  let over operands =
    let is_other r = not (List.exists (is_among r) operands) in
    (operands, List.filter is_other read)
  in
  match (isa.writes l.node, l.operands) with
  | Over_first, first :: _ -> over [ first ]
  | Over_either, first :: second :: _ -> over [ first; second ]
  | Over_first_alone, first :: others -> ([ first ], List.concat others)
  | Apart, _ -> ([], read)
  | _ -> ([], [])

let ends_loop i l = match l.loop with Some l -> l.last = i | None -> false

(* The innermost loop around each line, and the loop it opens. *)
let loops nodes =
  let n = Array.length nodes in
  let opened = Tbl.create 8 in
  let last = Array.make n (-1) in
  let read i s =
    if opens_loop s then
      match Tbl.find_opt opened s with
      | Some first when last.(first) < i ->
          if last.(first) >= 0 then
            refuse last.(first) "reads a loop that a later line ends";
          last.(first) <- i
      | _ -> ()
  in
  Array.iteri
    (fun i u ->
      if opens_loop u then Tbl.replace opened u i
      else if not (Isa.is_label u) then List.iter (read i) (src u))
    nodes;
  let current = ref None in
  Helpers.init_array n ~fill:(None, None) (fun first ->
      let u = nodes.(first) in
      let outer = !current in
      (match outer with
      | Some l when l.last = first -> current := l.outer
      | _ -> ());
      if not (opens_loop u) then (outer, None)
      else begin
        let last = last.(first) in
        if last < first then refuse first "opens no loop";
        current := Some { first; last; outer; is_branch = is Op.If u };
        (outer, !current)
      end)

let is_of file = function r :: _ -> r.run.choices.file = file | [] -> false

(* How many physical units the numbers of [file]'s reach over. *)
let size (file : Isa.file) =
  List.fold_left (fun n r -> Int.max n (slot r + 1)) 0 file.registers

(* A maker of the units of registers, numbered by [count]. Where the file of a
   register's choices holds none whole, the line [i] is refused. Few lists of
   choices are met, and equal ones have one record. *)
let units_in files count =
  let held file =
    let size = size file in
    let in_file = Array.make size false in
    List.iter (fun r -> in_file.(slot r) <- true) file.registers;
    (size, fun r -> slot r < size && in_file.(slot r))
  in
  let file_of = Isa.file_of files in
  let files = List.map held files and lists = ref [] in
  let record file ~size firsts =
    let is_it (_, c) = c.file = file && c.firsts = firsts in
    match List.find_opt is_it !lists with
    | Some (_, c) -> c
    | None ->
        let member = Array.make size false in
        Array.iter (fun p -> member.(p) <- true) firsts;
        { file; firsts; key = List.length !lists; member }
  in
  let find i choices =
    match file_of choices with
    | None -> record (-1) ~size:0 [||]
    | Some file ->
        let size, has = List.nth files file in
        let is_whole c = List.for_all has (units_of c) in
        let firsts = List.map slot (List.filter is_whole choices) in
        if firsts = [] then
          refuse i "writes a register that its file holds no choice of whole";
        record file ~size (Array.of_list firsts)
  in
  fun i choices ->
    let own =
      match List.assq_opt choices !lists with
      | Some c -> c
      | None ->
          let c = find i choices in
          lists := (choices, c) :: !lists;
          c
    in
    let run = { choices = own; units = [||] } in
    let unit at =
      incr count;
      { id = !count - 1; run; at; merged = None; home = None }
    in
    run.units <- Array.init (Isa.units (List.hd choices)) unit;
    Array.to_list run.units

(* The lines of a list, [new_units] making the units of each register. A
   register goes by its name: a virtual one by its own, an instruction's by the
   instruction, and a physical one by those of its units. *)
let read_lines (isa : Isa.t) new_units nodes =
  let named = Tbl.create (Array.length nodes) in
  let state i name choices =
    if not (Tbl.mem named name) then
      Tbl.replace named name (new_units i choices)
  in
  let define i { Isa.name; choices } =
    match Isa.part_of name with
    | Some (whole, _, _) -> state i whole choices
    | None when is_physical name ->
        List.iter (fun p -> state i p [ p ]) (units_of name)
    | None -> state i name choices
  in
  (* The units that [name] stands for, none if no line writes it. *)
  let units i name =
    match Isa.part_of name with
    | Some (whole, first, k) ->
        let units = Option.value (Tbl.find_opt named whole) ~default:[] in
        if units <> [] && first + k > List.length units then
          refuse i "names a part past its register";
        List.take k (List.drop first units)
    | None when is_physical name ->
        List.concat (List.filter_map (Tbl.find_opt named) (units_of name))
    | None -> Option.value (Tbl.find_opt named name) ~default:[]
  in
  let count = Array.length nodes in
  let defined =
    Helpers.init_array count ~fill:[] (fun i -> Isa.defined isa nodes.(i))
  in
  Array.iteri (fun i -> List.iter (define i)) defined;
  let read i s =
    match Isa.vdef s with
    | None -> []
    | Some name ->
        let units = units i name in
        if units = [] && not (is_physical name) then
          refuse i "reads a register no line writes";
        units
  in
  let loops = loops nodes in
  let line i =
    let node = nodes.(i) in
    let operands =
      if is Op.Call node then List.map (read i) (src_without_body node) else []
    in
    let write (d : Isa.defined) = units i d.name in
    let results = List.map write defined.(i) in
    let is_constant = List.for_all (( = ) []) operands in
    let loop, opens = loops.(i) in
    let placed = unplaced () in
    let l =
      { no_line with node; operands; results; is_constant; loop; opens; placed }
    in
    let is_in_file r = r.run.choices.file >= 0 in
    if ends_loop i l && List.exists is_in_file (uses l @ defs l) then
      refuse i "ends a loop and has registers";
    l
  in
  Helpers.init_array count ~fill:no_line line

(* Lives

   A unit is live at a line if a path from it reads the unit before it writes
   it. A path may skip a branch. From the end of a loop it runs the loop again
   or leaves it. *)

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
     with whether it is a branch. What no loop reads is left out. A write in a
     loop, which runs, is one for the loops around it. *)
  let rec write r = function
    | [] -> []
    | (is_branch, live) :: around ->
        let around = if is_branch then around else write r around in
        (is_branch, Registers.remove r.id live) :: around
  in
  let read r = function
    | [] -> []
    | (is_branch, live) :: around ->
        (is_branch, Registers.add r.id r live) :: around
  in
  let leave loop live around =
    if not loop.is_branch then
      found.(loop.last) <- List.map snd (Registers.bindings live);
    match around with
    | [] -> []
    | (is_branch, outer) :: around ->
        let either _ r _ = Some r in
        (is_branch, Registers.union either live outer) :: around
  in
  let step i l live =
    let live =
      match l.loop with
      | Some loop when loop.last = i ->
          (loop.is_branch, Registers.empty) :: live
      | _ -> live
    in
    let live =
      match (l.opens, live) with
      | Some loop, (_, own) :: around -> leave loop own around
      | _ -> live
    in
    List.fold_right read (uses l) (List.fold_right write (defs l) live)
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
  (* What is live after each branch and written in it, which its If is reached
     with. *)
  let over = Array.make n [] in
  let reach i r = if until.(r.id) < 0 then until.(r.id) <- i in
  let rec leave last r = function
    | Some loop when loop.last <= last ->
        if loop.is_branch then over.(loop.last) <- r :: over.(loop.last);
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

   So do, once the copies are merged, the result of an instruction and an
   operand it may write over, the first that can, where the operand is written
   more than once and both have one length: a sum that takes several steps
   between its copies stays in one register. An instruction that must write over
   its first operand would copy it, so there the result may be the one written
   more than once. Where neither is, the scan gives the result that operand's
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
  let registers l = List.filter (( <> ) []) (l.operands @ l.results) in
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

(* Merges the copies of [lines], and is whether any is gone. *)
let merge_copies (isa : Isa.t) lines lives =
  let webs = Hashtbl.create 16
  and is_any = ref (Array.exists is_merged lines) in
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
  let merge is_joined writes l =
    let onto result operand =
      match (operand, result) with
      | s :: _, d :: _ ->
          let s = root s and d = root d in
          if
            s.run != d.run && is_joined s d
            && List.compare_lengths operand result = 0
          then merge_runs s d
      | _ -> ()
    in
    match (writes, l.operands, l.results) with
    | (Isa.Over_first | Over_first_alone), first :: _, result :: _ ->
        onto result first
    | Over_either, first :: second :: _, result :: _ ->
        List.iter (onto result) [ first; second ]
    | Over_any, operands, result :: _ -> List.iter (onto result) operands
    | _ -> ()
  in
  let is_rewritten r =
    match Hashtbl.find_opt webs r.id with
    | Some w -> Lines.min_elt w.written_on < Lines.max_elt w.written_on
    | None -> List.compare_length_with lives.writes.(r.id) 1 > 0
  in
  (* Within a longer run the result would have fewer registers to take. *)
  let is_step writes s d =
    Array.length s.run.units = Array.length d.run.units
    && (is_rewritten s || (Isa.is_over_first writes && is_rewritten d))
  in
  let merge_copy l =
    if Isa.is_copy l.node then merge (fun _ _ -> true) (isa.writes l.node) l
  in
  let merge_step l =
    let writes = isa.writes l.node in
    merge (is_step writes) writes l
  in
  Array.iter merge_copy lines;
  Array.iter merge_step lines;
  let is_renamed r = Option.is_some r.merged in
  let merged l =
    if is_merged l then { l with operands = []; results = [] }
    else if
      not (List.exists is_renamed (uses l) || List.exists is_renamed (defs l))
    then l
    else
      let operands = List.map (List.map root) l.operands in
      let results = List.map (List.map root) l.results in
      { l with operands; results }
  in
  if !is_any then Array.map_inplace merged lines;
  !is_any

(* The scan *)

(* Gives a home to each unit whose instruction can be run again for what it
   holds: it reads none that a line writes, it is a register of one unit, and no
   other line writes it. *)
let find_made lines lives =
  let is_constant s =
    let s = without_after s in
    is_literal s || is Op.Binary s || is Op.Buffer s
  in
  let find l =
    match l.results with
    | [ [ r ] ]
      when is Op.Call l.node && l.is_constant
           && Array.length r.run.units = 1
           && List.compare_length_with lives.writes.(r.id) 1 = 0
           && (not (Isa.is_copy l.node))
           && List.for_all is_constant (src_without_body l.node) ->
        r.home <- Some (Made l.node)
    | _ -> ()
  in
  Array.iter find lines

(* Counts as a unit's mentions the lines that read or write it, by which the
   scan orders evictions. The end of each loop that reads it before writing it
   is one too: what the next trip reads is wanted sooner than what no trip
   does. *)
let count_mentions lines lives =
  let mentioned i l = defs l @ uses l @ lives.read_first.(i) in
  lines_of (Array.length lives.live) lines mentioned

(* The instruction that puts what [home] holds in the physical register [p]. *)
let fill_of (isa : Isa.t) home ~from p =
  match home with
  | Slot slot -> isa.fill slot p
  | Made u ->
      let operands = List.map without_after (src_without_body u) in
      let code = Option.get (Isa.code u) in
      ins ~dtype:(dtype u) ~regs:[ p ] (List.hd operands) code
        (List.tl operands)
  | Unit _ -> Isa.copy ~reg:p (Isa.reg from)

(* The unit of [file] that is [r]'s home. *)
let home_in file r =
  match r.home with Some (Unit u) when is_of file [ u ] -> Some u | _ -> None

(* [units], none of which became one with another, by the run they are of, in
   the order the first of each is. A run is told by its first unit. *)
let by_run = function
  | [] -> []
  | [ r ] -> [ [ r ] ]
  | units ->
      let runs = Hashtbl.create 16 in
      let first r = r.run.units.(0).id in
      let own r = Option.value (Hashtbl.find_opt runs (first r)) ~default:[] in
      let add r = Hashtbl.replace runs (first r) (r :: own r) in
      List.iter add (List.rev units);
      let take r =
        let units = own r in
        Hashtbl.remove runs (first r);
        match units with [] -> None | _ -> Some units
      in
      List.filter_map take units

(* Gives the units of [file] that the lines name physical ones, of [size], in
   what is [placed] of each. Some units then have homes: [new_home ~restoring i
   p] is one for what the physical unit [p] holds at the line [i], which ends a
   loop and puts registers back if [restoring]. *)
let scan (isa : Isa.t) ~file ~size ~banks ~new_home lines lives =
  let n = Array.length lines and count = Array.length lives.live in
  (* The physical unit that holds each unit, the unit in each physical one, and
     whether each physical one has held any. *)
  let real = Array.make count (-1) in
  let held = Array.make size None and named = Array.make size false in
  (* The units with a home whose lines were passed. *)
  let housed = ref [] in
  find_made lines lives;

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
  let rec last_from (i : int) = function
    | (first, last) :: rest when first <= i ->
        if i <= last then last else last_from i rest
    | _ -> -1
  in
  let rec drop = function
    | (_, last) :: rest when last < !now -> drop rest
    | spans -> spans
  in
  (* The line that ends the span in which [r] is live at the line [i], or -1. *)
  let live_until i r =
    live.(r.id) <- drop live.(r.id);
    last_from i live.(r.id)
  in
  let is_live i r = live_until i r >= 0 in

  (* The lines ahead that write each physical unit for one that may take no
     other. *)
  let claims = Array.make size [] in
  let claim i r =
    let { firsts; _ } = r.run.choices in
    if Array.length firsts = 1 then begin
      let p = firsts.(0) + r.at in
      match claims.(p) with
      | i' :: _ when i' = i -> ()
      | is -> claims.(p) <- i :: is
    end
  in
  for i = n - 1 downto 0 do
    List.iter (claim i) (defs lines.(i))
  done;
  let rec claimed i p =
    match claims.(p) with
    | i' :: rest when i' < !now ->
        claims.(p) <- rest;
        claimed i p
    | ahead -> from i ahead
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
    if p >= 0 then begin
      held.(p) <- Some r;
      named.(p) <- true
    end
  in
  let give_home r p =
    if Option.is_none r.home then begin
      let restoring = ends_loop !now lines.(!now) in
      r.home <- Some (new_home ~restoring !now p);
      housed := r :: !housed
    end
  in

  (* Until which line the unit [r] is wanted from line [i] on, and until which
     what [p] holds is, by ranks of [n]: one that is live, a register claimed
     while the units that would take it are read ([take]), one that is not live
     but mentioned again, and what is [free]. *)
  let free = 3 * n in
  let wanted r i = if is_live i r then next r i else (2 * n) + next r i in
  let until i p = match held.(p) with None -> free | Some r -> wanted r i in

  (* What [r] held is evicted. If it is live it has a home from then on, where
     [find_stores] has it stored: what is read next may be what a line before
     the eviction wrote, or what one after it did, in a branch that may be
     skipped or on the trip before. *)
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

  (* How many units of a physical one's bank the next line to read the unit [r],
     from line [i] on, reads beside it. *)
  let clashes i r =
    let beside =
      match next r i with
      | i when i = n -> []
      | i ->
          let read = List.concat lines.(i).operands in
          let is_beside r' = r' != r && real.(r'.id) >= 0 in
          if List.memq r read then List.filter is_beside read else []
    in
    let shares p r' = (p - real.(r'.id)) mod banks = 0 in
    fun p -> List.length (List.filter (shares p) beside)
  in

  (* Of the free [p] and the [firsts] that are free and were named before, the
     one of fewest clashes for the unit [r], and of equals [p]. *)
  let apart i ~is_free ~firsts r p =
    let clashes = clashes i r in
    let better best q =
      if named.(q) && is_free q && clashes q < clashes best then q else best
    in
    if clashes p = 0 then p else Array.fold_left better p firsts
  in

  (* The physical unit that the run of [units] starts from, where they are in
     none of [taken]: where it is, if one of its units there is live. If not,
     the one of its choices where no unit holds a register mentioned from line
     [i] on, or is claimed while the units are read, the first [preferred] that
     is one, or else no live one, or else any: each time the one mentioned or
     claimed furthest, and of equals the first. Where that one is free, a run of
     one unit may take another for its bank ([apart]). It is [-1] where each
     meets [taken]. *)
  let take i ?(preferred = []) ~taken units =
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
    (* A register is claimed that must hold another value while the units are
       read. To evict one that is made again costs nothing. What the next trip
       of a loop reads is not seen past a claim that stands before its write. *)
    let read_until last r =
      if is_made r then last else Int.max last (live_until i r)
    in
    let last = List.fold_left read_until i units in
    let until p =
      let claimed = claimed i p in
      if is_own p then free
      else if claimed < last then Int.min (until i p) (n + claimed)
      else until i p
    in
    let later =
      if Array.length run.units = 1 then units
      else
        let is_later r = List.memq r units || next r i < n in
        List.filter is_later (Array.to_list run.units)
    in
    let rec until_first units p =
      match units with
      | r :: rest -> Int.min (until (p + r.at)) (until_first rest p)
      | [] -> free
    in
    let rec furthest best most k =
      if k = Array.length firsts || most = free then best
      else
        let p = firsts.(k) in
        let u = if is_open p then until_first later p else -1 in
        if u > most then furthest p u (k + 1) else furthest best most (k + 1)
    in
    let is_there r = real.(r.id) >= 0 && is_live i r in
    let start = start_of run in
    let is_free p = List.for_all (fun r -> until (p + r.at) = free) units in
    let is_preferred p =
      p >= 0 && p < size && member.(p) && is_open p && is_free p
    in
    if start >= 0 && Array.exists is_there run.units && is_open start then start
    else
      match List.find_opt is_preferred preferred with
      | Some p -> p
      | None ->
          let p = furthest (-1) (-1) 0 in
          let is_alone = Array.length run.units = 1 in
          if banks = 1 || p < 0 || not (is_alone && is_free p) then p
          else
            let is_free p = is_open p && is_free p in
            apart i ~is_free ~firsts run.units.(0) p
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
      && until i (p + r.at) = free
    in
    if Array.length all > 1 then Array.iter leave all;
    List.iter enter units;
    if Array.length all > 1 then
      Array.iter (fun r -> if is_kept r then enter r) all
  in
  (* Fills those of [units] that are not where their run starts from [p]. *)
  let fill i p units =
    let absent = List.filter (fun r -> real.(r.id) <> p + r.at) units in
    put i p units;
    let filled r =
      give_home r (p + r.at);
      { unit = r; into = p + r.at; from = -1 }
    in
    let now = lines.(i).placed in
    now.fills <- now.fills @ List.map filled absent
  in
  let is_absent r = real.(r.id) < 0 in
  let places units = List.map (fun r -> real.(r.id)) units in
  let with_real r = (r, real.(r.id)) in

  (* By the fewest units that a register may take, those of a run together. *)
  let room run = Array.length run.choices.firsts * Array.length run.units in
  let order r = (room r.run, r.run.units.(0).id, r.at) in
  let in_order r0 r1 = Stdlib.compare (order r0) (order r1) in

  (* A fill of a file before runs in its turn, ahead of what the line reads: it
     needs the unit it copies until then. *)
  let take_turn i f =
    let load r =
      if is_absent r then fill i (take_or_refuse i ~taken:[] [ r ]) [ r ];
      real.(r.id)
    in
    let from = Option.fold (home_in file f.unit) ~none:f.from ~some:load in
    let now = lines.(i).placed in
    now.fills <- now.fills @ [ { f with from } ]
  in

  (* The operands that may take the fewest units come first, so that each leaves
     the next what it needs. *)
  let read i l =
    let now = l.placed and taken = ref [] in
    let before = now.fills in
    now.fills <- [];
    List.iter (take_turn i) before;
    (* An operand of one unit that no register holds is read from its home, if
       the instruction can, where each register it could take holds one wanted
       before it is again. What the line writes anew is not. *)
    let from_memory r =
      let again = if List.memq r (defs l) then free else wanted r (i + 1) in
      let is_it s = List.memq r s in
      let is_sooner p = List.mem p !taken || until i p <= again in
      let places = Array.map (fun p -> p + r.at) r.run.choices.firsts in
      match (r.home, List.find_index is_it l.operands) with
      | Some ((Slot _ | Made _) as home), Some k
        when Option.is_none now.from_memory
             && Array.for_all is_sooner places
             && List.compare_length_with (List.filter is_it l.operands) 1 = 0
             && List.compare_length_with (List.nth l.operands k) 1 = 0
             && Option.is_some
                  (isa.from_memory l.node k
                     (fill_of isa home ~from:(-1) (Isa.reg places.(0)))) ->
          Some (r, k)
      | _ -> None
    in
    let operand units =
      let from =
        match units with [ r ] when is_absent r -> from_memory r | _ -> None
      in
      if Option.is_some from then now.from_memory <- from
      else begin
        if List.exists is_absent units then
          fill i (take_or_refuse i ~taken:!taken units) units;
        now.read <- List.map with_real units @ now.read;
        taken := places units @ !taken
      end
    in
    List.concat l.operands |> List.sort_uniq in_order |> by_run
    |> List.iter operand
  in

  (* What a line writes may take the registers it reads last. What a register
     held is gone once it is written, so it is given one anew, its own if it
     can: those that may take the fewest units first, as for operands, and of
     equals those that have one to keep. An instruction that writes over an
     operand takes that one's if it can, the first's before the second's where
     it may be either, and no other operand's; one that writes apart takes
     none's, and a copy its operand's. One that can be run again is, where its
     result is read. The units of a physical register are each a run. The stores
     of the files before then run in turn, and a home that is a unit of this
     file is stored in its own before the next. *)
  let write i l =
    let now = l.placed and own = ref [] in
    let result = match l.results with d :: _ -> d | [] -> [] in
    let over, others =
      match l.operands with
      | [ s ] when Isa.is_copy l.node -> ([ s ], [])
      | _ -> written_over isa l
    in
    let others = places others in
    let over = List.concat_map (fun units -> List.take 1 (places units)) over in
    let release k units =
      let kept = start_of (List.hd units).run in
      List.iter (fun r -> hold r (-1)) units;
      (units, k, kept)
    in
    let order (units, k, kept) = (room (List.hd units).run, kept < 0, k) in
    let in_order d0 d1 = Stdlib.compare (order d0) (order d1) in
    let define (units, _, kept) =
      let is_result = List.exists (fun r -> List.memq r result) units in
      let start p = p - (List.hd units).at in
      let preferred =
        if is_result && kept < 0 then List.map start over else [ kept ]
      in
      let taken = List.map snd !own @ if is_result then others else [] in
      put (i + 1) (take_or_refuse (i + 1) ~preferred ~taken units) units;
      own := List.map with_real units @ !own
    in
    let store ((r, _) as written) =
      match home_in file r with
      | Some home when List.memq written now.stored ->
          let units, _, kept = release 0 [ home ] in
          let p = take_or_refuse (i + 1) ~preferred:[ kept ] ~taken:[] units in
          put (i + 1) p units;
          [ written; with_real home ]
      | _ -> [ written ]
    in
    (match List.concat l.results with
    | [ r ] when is_made r -> housed := r :: !housed
    | results ->
        by_run results |> List.mapi release |> List.sort in_order
        |> List.iter define);
    now.written <- !own @ List.concat_map store now.written
  in

  (* Before a loop, what it mentions is given a register where one is left by
     what its first lines read, which stays: the soonest mentioned first, then
     that of the fewest units. No trip fills what one fill before the loop can
     hold. *)
  let start i loop =
    let order r = (next r (i + 1), order r) in
    let in_order r0 r1 = Stdlib.compare (order r0) (order r1) in
    let keep taken units =
      let is_own p = List.exists (fun r -> real.(r.id) = p) units in
      let others = List.filter (Fun.negate is_own) taken in
      if List.exists is_absent units then begin
        let p = take i ~taken:others units in
        if p >= 0 then fill i p units
      end;
      places units @ others
    in
    let is_wanted r =
      (not loop.is_branch) && next r (i + 1) < loop.last && is_live (i + 1) r
    in
    let held_now () = List.filter_map Fun.id (Array.to_list held) in
    held_now () @ !housed
    |> List.filter is_wanted |> List.sort_uniq in_order |> by_run
    |> List.fold_left keep [] |> ignore;
    List.map (fun r -> (r, real.(r.id))) (held_now ())
    |> List.sort (fun (r0, _) (r1, _) -> Int.compare r0.id r1.id)
  in
  (* The next trip of a loop finds what its start [entered] with: what it reads
     is put back, but the unneeded. What a branch holds elsewhere than it
     started with is not there on the way past it: it leaves its register, and
     is stored if it is live. *)
  let finish i =
    let loop = Option.get lines.(i).loop in
    let entered = entered.(i) in
    let is_unneeded r = List.memq r unneeded.(i) in
    let restore (r, p) =
      pass r;
      if is_live i r && real.(r.id) <> p && not (is_unneeded r) then
        fill i (p - r.at) [ r ]
    in
    let leave p r =
      if not (List.exists (fun (r', p') -> r' == r && p' = p) entered) then
        evict i r
      else if is_unneeded r then need r loop.outer
    in
    if loop.is_branch then Array.iteri (fun p r -> Option.iter (leave p) r) held
    else List.iter restore entered
  in

  let step i l =
    now := i;
    read i l;
    write i l;
    Option.iter (fun loop -> entered.(loop.last) <- start i loop) l.opens;
    if ends_loop i l then finish i
  in
  Array.iteri step lines

(* Stores

   A unit with a home is stored after the lines that write it from which a path
   reaches a fill before another such line. The homes of the units of [file] are
   thus live as registers are, with the fills for reads. The last line of a
   loop, whose next trip may read what it stores, writes no register
   ([read_lines]). Where no unit of [file] has a home, nothing is stored. *)
let find_stores ~file lines count =
  let is_stored r =
    r.run.choices.file = file
    && match r.home with Some (Slot _ | Unit _) -> true | _ -> false
  in
  let writes_stored l =
    List.exists (fun (r, _) -> is_stored r) l.placed.written
  in
  let at_home l =
    let now = l.placed in
    let filled =
      List.map (fun f -> f.unit) now.fills
      @ List.map fst (Option.to_list now.from_memory)
    in
    let written = List.map fst now.written in
    {
      l with
      operands = [ List.filter is_stored filled ];
      results = [ List.filter is_stored written ];
      loads = [];
      stores = [];
    }
  in
  if Array.exists writes_stored lines then begin
    let lives = find_lives (Array.map at_home lines) count in
    let live = Array.map Spans.of_list lives.live in
    let is_read i (r, _) = is_stored r && is_in (i + 1) live.(r.id) in
    let store i l =
      let now = l.placed in
      let is_put w = List.memq w now.stored || is_read i w in
      now.stored <- List.filter is_put now.written
    in
    Array.iteri store lines
  end

(* Fills from the frame

   A thread that waits for what a line reads starts nothing meanwhile. A unit is
   then filled from its slot as soon as the slot holds it and no line before its
   reader names its physical unit, so that the lines from there to the reader
   run during the load. A fill stays where the same threads run it as often:
   after the last line at which ways part or meet. Where threads meet again,
   that is the label that follows {!Isa.meeting}'s [leave]. *)
let raise_fills lines =
  let start = ref 0 in
  (* The last line that names a physical unit, or that stores in a slot. *)
  let named = Hashtbl.create 64 and stored = Hashtbl.create 64 in
  let after last k =
    match Hashtbl.find_opt last k with Some i -> i + 1 | None -> 0
  in
  let line i l =
    let now = l.placed in
    let name p = Hashtbl.replace named p i in
    let place f =
      let first =
        match f.unit.home with
        | Some (Slot slot) ->
            Int.max !start (Int.max (after named f.into) (after stored slot))
        | _ -> i
      in
      name f.into;
      name f.from;
      let above = lines.(Int.min i first).placed in
      above.fills <- above.fills @ [ f ]
    in
    let store (r, _) =
      match r.home with
      | Some (Slot slot) -> Hashtbl.replace stored slot i
      | _ -> ()
    in
    let fills = now.fills in
    now.fills <- [];
    List.iter place fills;
    List.iter (fun (_, p) -> name p) (now.read @ now.written);
    List.iter store now.stored;
    if Isa.is_label l.node || Option.is_some l.opens || ends_loop i l then
      start := i + 1
  in
  Array.iteri line lines

(* Rewriting *)

(* What the allocation of [file] sees of a line, after the files before: the
   file's own, of the units it names and of those that the moves beside it
   do. *)
let seen_by file l =
  let own units = if is_of file units then units else [] in
  let now = l.placed in
  {
    l with
    operands = List.map own l.operands;
    results = List.map own l.results;
    loads = List.filter_map (fun f -> home_in file f.unit) now.fills;
    stores = List.filter_map (fun (r, _) -> home_in file r) now.stored;
  }

(* The list on the registers that the files gave its lines. *)
let rewrite (isa : Isa.t) lines =
  let replaced = Tbl.create (Array.length lines) in
  (* What a line reads for its source [u], but for a register. A part, an order,
     a cast or a place that names a line that was replaced is of the new
     line. *)
  let rec operand_of u =
    match Tbl.find_opt replaced u with
    | Some u' -> u'
    | None -> (
        match op u with
        | Op.Shrink | Op.After | Op.Cast | Op.Bitcast | Op.Noop ->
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
  (* The physical register of [units], a run that starts with their first, if
     they were given one. *)
  let given held = function
    | [] -> None
    | r :: _ as units ->
        List.assq_opt (root r) held
        |> Option.map (Isa.reg ~units:(List.length units))
  in
  let instruction i l ~real ~put =
    let u = l.node in
    let operand units s =
      match real units with Some r -> cast r (dtype s) | None -> operand_of s
    in
    let define r units =
      match put units with
      | _ when is_physical r -> r
      | Some r -> r
      | None -> refuse i "writes a register no file holds"
    in
    match (l.results, List.map2 operand l.operands (src_without_body u)) with
    | _ :: _, first :: rest ->
        let regs = match Isa.regs u with [] -> [ u ] | regs -> regs in
        let regs = List.map2 define regs l.results in
        ins ~dtype:(dtype u) ~regs first (Option.get (Isa.code u)) rest
    | _, srcs -> replace u ~src:(body u :: srcs)
  in
  (* What the readers of the line [i] take for it, and the lines in its
     place. *)
  let line i l =
    let u = l.node and now = l.placed in
    let real = given now.read and put = given now.written in
    let fill { unit; into; from } =
      fill_of isa (Option.get unit.home) ~from (Isa.reg into)
    in
    let store (r, p) =
      match r.home with
      | Some (Slot slot) -> Some (isa.spill slot (Isa.reg p))
      | Some (Unit home) ->
          Some (Isa.copy ~reg:(Option.get (put [ home ])) (Isa.reg p))
      | Some (Made _) | None -> None
    in
    let in_memory u (r, k) =
      let into = r.run.choices.firsts.(0) + r.at in
      Option.get (isa.from_memory u k (fill { unit = r; into; from = -1 }))
    in
    let placed u =
      let u = Option.fold now.from_memory ~none:u ~some:(in_memory u) in
      (u, u :: List.filter_map store now.stored)
    in
    let u', lines =
      if is_merged l then (operand_of (List.hd (src_without_body u)), [ gone ])
      else if List.exists is_made (defs l) then (gone, [ gone ])
      else if is Op.Call u then placed (instruction i l ~real ~put)
      else placed (replace u ~src:(List.map operand_of (src u)))
    in
    if u' != u then Tbl.replace replaced u u';
    List.map fill now.fills @ lines
  in
  List.concat (List.mapi line (Array.to_list lines))

(* Files *)

let allocate ~threads (isa : Isa.t) ctx nodes =
  let files = isa.files threads and count = ref 0 in
  let new_units = units_in files count in
  (* A home for what the physical unit [p] of [file] holds at the line [i]. *)
  let new_home (file : Isa.file) ~restoring i p =
    match file.overflow with
    | Frame -> Slot (isa.assign_spill_slot ctx (Isa.reg p))
    | Into next -> Unit (List.hd (new_units i next.registers))
    | Refused when restoring ->
        refuse i
          "ends a loop or a branch whose ways leave a register in two places, \
           and its file overflows nowhere"
    | Refused -> refuse i "needs more registers than its file has"
  in
  let lines = read_lines isa new_units (to_array nodes) in
  let allocate_file index file =
    let seen i = seen_by index lines.(i) and count = !count in
    let lines = Helpers.init_array (Array.length lines) ~fill:no_line seen in
    let lives = find_lives lines count in
    let is_merged = merge_copies isa lines lives in
    (* A copy that is gone reads nothing. *)
    let lives = if is_merged then find_lives lines count else lives in
    let new_home = new_home file in
    scan isa ~file:index ~size:(size file) ~banks:file.banks ~new_home lines
      lives;
    find_stores ~file:index lines count
  in
  List.iteri allocate_file files;
  (match isa.pace with
  | Some (Waits _) -> raise_fills lines
  | Some (Holds _) | None -> ());
  rewrite isa lines
