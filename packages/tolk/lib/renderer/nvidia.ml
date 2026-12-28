(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Listing

let strf = Printf.sprintf

(* Instructions *)

type kind =
  | Rd of int
  | R of int * int
  | Pd
  | P
  | Bd
  | B
  | Constant
  | Bits of int
  | Halves
  | In_order of string
  | Signed of int
  | Signs of string
  | Sum_signs of string
  | Compare
  | Special
  | When
  | Target

type time =
  | Alu
  | Fma
  | Wide
  | Half
  | Half_alu
  | Half_f32
  | Product of int
  | Double
  | Late
  | Memory
  | Commit
  | Barrier
  | Jump
  | Control
  | Sync

type row = (kind, time) Word.row
type arg = Register of int | Immediate of int | Label of int
type line = (kind Word.operand, time Word.code, arg) Listing.line

(* Every word has 16 bytes: the opcode in bits 0 to 8 and where its operands
   come from in 9 to 11, a guard in 12 to 15, and how it is scheduled from bit
   105. *)
let bytes = 16

(* Registers of the three files, then one for the order of copies. *)
let zero = 255
let predicate n = 256 + n
let always = predicate 7
let convergence n = 264 + n
let copies = 280

(* The special registers of a thread's place in its block and of its block's in
   the grid, the first of three each. *)
let tid = 33
let ctaid = 37

(* Uses *)

type use = Plain of time | Flag of time | Guard

(* The units that [arg] names as the operand [kind] of an instruction of [time],
   each with its use. The processor tracks the convergence registers itself. *)
let units time kind arg =
  match (kind, arg) with
  | (R (units, _) | Rd units), Register n when n < zero ->
      List.init units (fun i -> (n + i, Plain time))
  | Pd, Register n when n <> always -> [ (n, Flag time) ]
  | P, Register n when n <> always ->
      [ (n, if time = Alu then Flag time else Guard) ]
  | _ -> []

(* Memory is no unit: a thread's accesses are made in their order, on both sides
   of a barrier too. Its asynchronous copies alone are not, so [commit] writes a
   unit that the barrier reads. A guarded instruction may leave its register as
   it was, and what reads the register then waits for who wrote it, as for the
   instruction. *)
let touches = function
  | Mark _ | Align _ | Data _ ->
      { Settle.reads = []; writes = []; closes = true }
  | Ins ((row : row), args) ->
      let time = row.code.time in
      let add (reads, writes) { Word.kind; _ } arg =
        let units = units time kind arg in
        match kind with
        | Rd _ | Pd -> (reads, units @ writes)
        | _ -> (units @ reads, writes)
      in
      let reads, writes = fold_args add ([], []) row args in
      let order = (copies, Plain time) in
      let reads = if time = Barrier then order :: reads else reads in
      let writes = if time = Commit then order :: writes else writes in
      { reads; writes; closes = time = Jump }

let registers lines =
  let highest most line =
    let { Settle.reads; writes; _ } = touches line in
    let general most (n, _) = if n < zero then max most (n + 1) else most in
    List.fold_left general most (reads @ writes)
  in
  List.fold_left highest 0 lines

(* Times

   The cycles from one instruction to the next that shares a register with it,
   on Ampere and Ada: NVIDIA's own, by the part of the processor that writes it
   and the one that reads or writes it next, as Mesa's compiler has them
   (src/nouveau/compiler/nak/sm80_instr_latencies.rs). [Late], [Memory] and
   [Commit] take no fixed time. An instruction of float64 takes one where the
   processor has many units for them and none where it has few, so what waits
   for it waits for both, as ptxas has it.

   A table has a row for each later use and a column for each earlier writer. A
   use it lacks has no time. [longest] is the longest time of each writer. *)

type table = {
  rows : (use * (time * int) list) list;
  longest : (time * int) list;
}

let table writers rows =
  let by_writer = List.combine writers
  and none = List.map (Fun.const 0) writers in
  let longest = List.fold_left (List.map2 max) none (List.map snd rows) in
  {
    rows = List.map (fun (use, times) -> (use, by_writer times)) rows;
    longest = by_writer longest;
  }

let register_table =
  table
    [ Alu; Fma; Wide; Half; Half_alu; Half_f32; Product 2; Product 4; Double ]

let flag_table = table [ Alu; Fma; Half_alu; Double ]

(* Mesa has 4 for a [Wide] that adds what another wrote. ptxas leaves 6. *)
let read_after_write =
  register_table
    [
      (Plain Alu, [ 4; 5; 5; 5; 5; 5; 16; 24; 10 ]);
      (Plain Fma, [ 5; 4; 4; 5; 5; 5; 16; 24; 10 ]);
      (Plain Wide, [ 5; 4; 6; 5; 5; 5; 16; 24; 10 ]);
      (Plain Half, [ 5; 5; 5; 4; 5; 5; 16; 24; 10 ]);
      (Plain Half_alu, [ 5; 5; 5; 5; 4; 5; 16; 24; 10 ]);
      (Plain Half_f32, [ 5; 5; 5; 5; 5; 5; 16; 24; 10 ]);
      (Plain (Product 2), [ 7; 7; 7; 7; 7; 7; 16; 24; 11 ]);
      (Plain (Product 4), [ 7; 7; 7; 7; 7; 7; 16; 24; 11 ]);
      (Plain Double, [ 6; 6; 6; 6; 6; 6; 16; 24; 6 ]);
      (Plain Late, [ 4; 4; 4; 4; 4; 4; 14; 22; 6 ]);
      (Plain Memory, [ 5; 5; 5; 5; 5; 5; 15; 23; 7 ]);
    ]

(* Where a guard may keep the earlier writer from writing, what it would have
   written over is due too, and these are for that. *)
let write_after_write =
  register_table
    [
      (Plain Alu, [ 1; 1; 1; 1; 1; 1; 12; 20; 6 ]);
      (Plain Fma, [ 1; 1; 2; 1; 1; 1; 12; 20; 6 ]);
      (Plain Wide, [ 3; 2; 2; 3; 3; 3; 14; 22; 8 ]);
      (Plain Half, [ 1; 1; 1; 1; 1; 1; 12; 20; 6 ]);
      (Plain Half_alu, [ 1; 1; 1; 1; 1; 1; 12; 20; 6 ]);
      (Plain Half_f32, [ 1; 1; 1; 1; 1; 1; 11; 19; 5 ]);
      (Plain (Product 2), [ 2; 2; 2; 2; 2; 2; 8; 16; 2 ]);
      (Plain (Product 4), [ 2; 2; 2; 2; 2; 2; 8; 16; 2 ]);
      (Plain Double, [ 1; 1; 1; 1; 1; 1; 10; 18; 2 ]);
      (Plain Late, [ 6; 6; 6; 6; 6; 6; 15; 23; 10 ]);
      (Plain Memory, [ 6; 6; 6; 6; 6; 6; 15; 23; 10 ]);
    ]

(* A predicate is read sooner by what computes with it than by a guard. *)
let flag_read_after_write =
  flag_table
    [
      (Flag Alu, [ 4; 5; 5; 6 ]);
      (Flag Fma, [ 5; 4; 5; 6 ]);
      (Guard, [ 13; 13; 13; 14 ]);
    ]

let flag_write_after_write =
  flag_table
    [
      (Flag Alu, [ 1; 1; 1; 2 ]);
      (Flag Fma, [ 1; 1; 1; 2 ]);
      (Flag Half_alu, [ 9; 9; 1; 10 ]);
      (Flag Double, [ 7; 7; 7; 1 ]);
      (Flag Late, [ 12; 12; 12; 13 ]);
    ]

let timed { rows; longest } earlier later =
  let times =
    match later with
    | Some later -> List.assoc_opt later rows
    | None -> Some longest
  in
  match Option.bind times (List.assoc_opt earlier) with
  | Some cycles -> cycles
  | None -> invalid_arg "two instructions that share a register have no time"

(* A product that reads 4 registers of its first factor reads its sources for
   longer. After one, another product and what takes no fixed time may write at
   once. *)
let write_after_read earlier later =
  match (earlier, later) with
  | Plain (Product 4), None -> 7
  | Plain (Product _), Some (Plain (Product _ | Double | Late | Memory)) -> 1
  | Plain (Product 4), Some _ -> 7
  | Plain (Product _), None | (Flag _ | Guard), _ -> 1
  | Plain _, (None | Some (Plain (Product _ | Late | Memory))) -> 2
  | Plain _, Some _ -> 1

(* A counter is up this many cycles after the instruction that raises it
   starts. *)
let raised = 2

let need dependence earlier later =
  let after_write time ~register ~flag =
    let table = match earlier with Flag _ -> flag | _ -> register in
    let cycles = timed table time later in
    if time = Double then Settle.Finished (max raised cycles) else Cycles cycles
  in
  match (dependence, earlier) with
  | _, (Plain (Late | Memory | Commit) | Flag (Late | Memory | Commit))
  | Settle.Write_after_read, (Plain Double | Flag Double) ->
      Settle.Finished raised
  | Write_after_read, _ -> Cycles (write_after_read earlier later)
  | Read_after_write, (Plain time | Flag time) ->
      after_write time ~register:read_after_write ~flag:flag_read_after_write
  | Write_after_write, (Plain time | Flag time) ->
      after_write time ~register:write_after_write ~flag:flag_write_after_write
  | (Read_after_write | Write_after_write), Guard ->
      invalid_arg "a guard is written by no instruction"

(* What an instruction takes at least, whatever follows: what ptxas leaves after
   a barrier and after what may send a thread elsewhere. *)
let least = function Barrier -> 6 | Jump | Control -> 5 | _ -> 1

(* Words *)

type control = {
  cycles : int;
  yields : bool;
  waits : int list;
  written : int option;
  read : int option;
  kept : int list;
}

type word = { row : row; args : arg list; control : control }
type item = At of int | Word of word

let longest_delay = 15

(* Letting another thread run takes 6% off a loop of arithmetic on an RTX 5000
   Ada. In a delay of these cycles or more it may not: the next word would then
   start sooner than the delay says. *)
let no_yield = 12

let delay cycles =
  {
    cycles;
    yields = cycles < no_yield;
    waits = [];
    written = None;
    read = None;
    kept = [];
  }

(* Sources kept

   A word that computes reads its registers by three slots, and may keep what it
   read by each for the next word. A register is read by one word at a time, so
   a word whose sources are kept starts sooner: a large product of matrices
   takes a third longer where none is. *)

(* Whether an instruction of the time [later] takes what one of [earlier] kept
   for it by [slot]. What it does not take stays, and a later word that names
   the register by that slot reads it, though the register was written in
   between. These are the pairs between which ptxas keeps a source. *)
let takes_kept earlier later slot =
  match (earlier, later) with
  | (Alu | Fma), (Alu | Fma | Wide) | Half_f32, Half_f32 -> true
  | Wide, Alu -> slot = 0
  | Half, Half | Product 4, Product 4 -> slot < 2
  | _ -> false

let kept line next =
  match (line, next) with
  | Ins ((row : row), args), Ins ((after : row), next_args) ->
      let source sources { Word.kind; _ } arg =
        match (kind, arg) with
        | R (units, slot), Register n when n <> zero ->
            (slot, n, units) :: sources
        | _ -> sources
      in
      let read = fold_args source [] after next_args in
      let written = List.map fst (touches line).writes in
      let is_kept ((slot, n, units) as source) =
        takes_kept row.code.time after.code.time slot
        && List.mem source read
        && not (List.exists (fun w -> n <= w && w < n + units) written)
      in
      List.filter is_kept (fold_args source [] row args)
      |> List.map (fun (slot, _, _) -> slot)
      |> List.sort Int.compare
  | _ -> []

(* Counters *)

(* A thread has six counters, which it waits for by number. *)
let counters = List.init 6 Fun.id

(* What a counter is raised until: that a line has written its result, or only
   that it has read its sources. *)
type until = Written | Read

(* What one counter is raised for: lines, each with the cycle it starts at, that
   later ones wait for. *)
type group = { id : int; until : until; by : (int * int) list }

(* Two groups in one, under the number of the first: those raised for the same
   that are waited for nearest to each other. [waiter g] is the first line to
   wait for [g]. Past six groups, some two are raised for the same. *)
let join_nearest ~waiter groups =
  let place g = (g.until, waiter g) in
  let groups = List.sort (fun a b -> compare (place a) (place b)) groups in
  let distance (a, b) =
    if a.until = b.until then waiter b - waiter a else max_int
  in
  let firsts = List.take (List.length groups - 1) groups in
  let pairs = List.combine firsts (List.tl groups) in
  let nearer best pair = if distance pair < distance best then pair else best in
  let a, b = List.fold_left nearer (List.hd pairs) pairs in
  let others = List.filter (fun g -> g != a && g != b) groups in
  (a, b, { a with by = a.by @ b.by } :: others)

(* The groups that each line raises and waits for, by number, at most six at a
   time. A counter counts, and is down once it is for every line that raised it,
   so lines share one where more would be up.

   The two groups to join are those waited for nearest to each other, so that
   little waits for a line it does not need, and raised for the same, so that a
   wait for sources never waits for a result.

   Of seven loads, each then read in turn, the last makes a seventh group. Any
   two in turn are waited for as near to each other, and the first two share a
   counter, so that the last takes the one left. The first reader then waits for
   both loads, and the second for nothing. *)
let group waits =
  let waiters = Hashtbl.create 64 in
  let await at (w : Settle.wait) =
    List.iter (fun line -> Hashtbl.replace waiters (line, Written) at) w.written;
    List.iter (fun line -> Hashtbl.replace waiters (line, Read) at) w.read
  in
  List.iteri await waits;
  let waiter g =
    let of_line (line, _) = Hashtbl.find waiters (line, g.until) in
    List.fold_left min max_int (List.map of_line g.by)
  in
  let joined = Hashtbl.create 16 in
  let rec number id =
    match Hashtbl.find_opt joined id with
    | Some other -> number other
    | None -> id
  in
  let add (line, now, groups) (w : Settle.wait) =
    let start = now + w.cycles in
    let is_due { until; by; _ } =
      let awaited = if until = Written then w.written else w.read in
      List.exists (fun (line, _) -> List.mem line awaited) by
    in
    let due = List.filter is_due groups in
    (* A line whose count is not up yet is not waited for. *)
    let left g =
      match List.filter (fun (_, at) -> at + raised > start) g.by with
      | [] -> None
      | by -> Some { g with by }
    in
    let raise_until until id groups =
      if not (Hashtbl.mem waiters (line, until)) then (groups, None)
      else
        let groups = { id; until; by = [ (line, start) ] } :: groups in
        if List.compare_lengths groups counters <= 0 then (groups, Some id)
        else
          let a, b, groups = join_nearest ~waiter groups in
          Hashtbl.add joined b.id a.id;
          (groups, Some id)
    in
    let groups =
      List.filter_map (fun g -> if is_due g then left g else Some g) groups
    in
    let groups, written = raise_until Written (2 * line) groups in
    let groups, read = raise_until Read ((2 * line) + 1) groups in
    let waits = List.map (fun g -> g.id) due in
    ((line + 1, start, groups), { (delay 1) with waits; written; read })
  in
  let _, grouped = List.fold_left_map add (0, 0, []) waits in
  let numbered c =
    let one = Option.map number in
    let waits = List.map number c.waits in
    { c with waits; written = one c.written; read = one c.read }
  in
  List.map numbered grouped

(* Each group takes the lowest counter that is free from its first line to its
   last wait. *)
let count waits =
  let grouped = group waits in
  let last_wait = Hashtbl.create 64 in
  let await at c =
    List.iter (fun id -> Hashtbl.replace last_wait id at) c.waits
  in
  List.iteri await grouped;
  (* [taken] is the counter of each group that is waited for later. *)
  let add (line, taken) c =
    let waits = List.map (fun id -> List.assoc id taken) c.waits in
    let is_taken (id, _) = Hashtbl.find last_wait id > line in
    let take taken id =
      if List.mem_assoc id taken then taken
      else
        let is_free n = List.for_all (fun (_, counter) -> counter <> n) taken in
        (id, List.find is_free counters) :: taken
    in
    let raised = List.filter_map Fun.id [ c.written; c.read ] in
    let taken = List.fold_left take (List.filter is_taken taken) raised in
    let counter = Option.map (fun id -> List.assoc id taken) in
    ( (line + 1, taken),
      {
        c with
        waits = List.sort_uniq Int.compare waits;
        written = counter c.written;
        read = counter c.read;
      } )
  in
  snd (List.fold_left_map add (0, []) grouped)

(* Encoding *)

(* The bits of an argument, and the argument of bits. [distance l] is that of
   the label [l] from the next instruction, in bytes. *)
let to_bits row ~distance ({ Word.kind; _ } as operand) arg =
  let signed = Word.signed row operand in
  match (kind, arg) with
  | (R (units, _) | Rd units), Register n ->
      let is_run = 0 <= n && n + units <= zero && n mod units = 0 in
      if is_run || n = zero then n
      else refuse row (strf "%d does not start its registers" n)
  | (P | Pd), Register n when n >= predicate 0 && n <= always -> n - predicate 0
  | (Bd | B), Register n when n >= convergence 0 && n < copies ->
      n - convergence 0
  | Constant, Immediate n ->
      if n land 3 <> 0 then refuse row (strf "%d is no multiple of 4" n);
      n
  | Bits 32, Immediate n when n < 0 -> signed n
  | Halves, Immediate n ->
      if n lsr 16 <> 0 then refuse row (strf "%d is no half" n);
      (n lsl 16) lor n
  | In_order letters, Immediate n ->
      (* The word has a bit where a source gives its low half to both lanes. *)
      lnot n land ((1 lsl String.length letters) - 1)
  | Signed _, Immediate n -> signed n
  | Sum_signs letters, Immediate n ->
      if String.starts_with letters ~prefix:"ab" && n land 3 = 3 then
        refuse row "its first two sources are both negated";
      n
  | (Bits _ | Signs _ | Compare | Special | When), Immediate n -> n
  | Target, Label l -> signed (distance l asr 2)
  | _ -> refuse_kind row

let of_bits ~next ({ Word.kind; _ } as operand) bits =
  let signed = Word.of_signed operand bits in
  match kind with
  | R _ | Rd _ -> Register bits
  | P | Pd -> Register (predicate bits)
  | Bd | B -> Register (convergence bits)
  | Halves -> Immediate (bits land 0xffff)
  | In_order letters ->
      Immediate (lnot bits land ((1 lsl String.length letters) - 1))
  | Signed _ -> Immediate signed
  | Constant | Bits _ | Signs _ | Sum_signs _ | Compare | Special | When ->
      Immediate bits
  | Target -> Label (next + (4 * signed))

(* The places of a word's control: the cycles to the next word, whether another
   thread may run in them, the counters it raises until it has written and until
   it has read, those it waits for, and the slots it keeps. *)
let first_control = 105
let cycles_at = (105, 4)
let yields_at = (109, 1)
let written_at = (110, 3)
let read_at = (113, 3)
let waits_at = (116, 6)
let kept_at = (122, 3)
let no_counter = 7
let slots = [ 0; 1; 2 ]

let reschedule code at c =
  let put (bit, n) v =
    if v < 0 || v lsr n <> 0 then
      invalid_arg (strf "%d has no place in a word's control" v);
    Word.put code ((8 * at) + bit, n) v
  in
  let raised = Option.value ~default:no_counter in
  let mask = List.fold_left (fun mask n -> mask lor (1 lsl n)) 0 in
  put cycles_at c.cycles;
  put yields_at (Bool.to_int c.yields);
  put written_at (raised c.written);
  put read_at (raised c.read);
  put waits_at (mask c.waits);
  put kept_at (mask c.kept)

let control code at =
  let get (bit, n) = Word.get code ((8 * at) + bit, n) in
  let raised place =
    match get place with n when n = no_counter -> None | n -> Some n
  in
  let set all place =
    let mask = get place in
    List.filter (fun n -> mask land (1 lsl n) <> 0) all
  in
  {
    cycles = get cycles_at;
    yields = get yields_at = 1;
    waits = set counters waits_at;
    written = raised written_at;
    read = raised read_at;
    kept = set slots kept_at;
  }

let assemble items =
  let labels = labels () in
  let place at = function
    | At l ->
        Listing.place labels l at;
        at
    | Word _ -> at + bytes
  in
  let code = Buffer.create (List.fold_left place 0 items) in
  let add = function
    | At _ -> ()
    | Word { row; args; control } ->
        let next = Buffer.length code + bytes in
        let distance l = find labels l - next in
        let word = Word.write row (to_bits row ~distance) args in
        reschedule word 0 control;
        Buffer.add_bytes code word
  in
  List.iter add items;
  Buffer.contents code

let reader rows =
  let read = Word.reader rows in
  fun code at ->
    let word = Bytes.of_string (String.sub code at bytes) in
    Word.put word (first_control, (8 * bytes) - first_control) 0;
    let of_row ((row : row), bits) =
      let args = List.map2 (of_bits ~next:(at + bytes)) row.operands bits in
      { row; args; control = control code at }
    in
    Option.map of_row (read (Bytes.unsafe_to_string word) 0)

(* Printing *)

let comparisons =
  [
    "f";
    "lt";
    "eq";
    "le";
    "gt";
    "ne";
    "ge";
    "num";
    "nan";
    "ltu";
    "equ";
    "leu";
    "gtu";
    "neu";
    "geu";
    "t";
  ]

let specials =
  [
    (tid, "tid.x");
    (tid + 1, "tid.y");
    (tid + 2, "tid.z");
    (ctaid, "ctaid.x");
    (ctaid + 1, "ctaid.y");
    (ctaid + 2, "ctaid.z");
  ]

let add_arg b row { Word.kind; _ } arg =
  let add fmt = Printf.bprintf b fmt in
  match (kind, arg) with
  | (R _ | Rd _), Register n -> if n = zero then add "rz" else add "r%d" n
  | (P | Pd), Register n ->
      if n = always then add "pt" else add "p%d" (n - predicate 0)
  | (Bd | B), Register n -> add "b%d" (n - convergence 0)
  | Constant, Immediate n -> add "c[%#x]" n
  | (Signs letters | Sum_signs letters | In_order letters), Immediate n ->
      let is_named (i, _) = n land (1 lsl i) <> 0 in
      let named =
        String.to_seqi letters |> Seq.filter is_named |> Seq.map snd
        |> String.of_seq
      in
      let none, some =
        match kind with In_order _ -> ("low", "") | _ -> ("+", "-")
      in
      if n = 0 then add "%s" none else add "%s%s" some named
  | Compare, Immediate n -> add "%s" (List.nth comparisons n)
  | Special, Immediate n -> (
      match List.assoc_opt n specials with
      | Some name -> add "%s" name
      | None -> add "sr%d" n)
  | When, Immediate n -> add "%s" (if n = 0 then "if" else "unless")
  | Signed _, Immediate n -> add "%d" n
  | Bits 32, Immediate n -> add "%#x" (n land 0xffffffff)
  | (Bits _ | Halves), Immediate n -> add "%#x" n
  | Target, Label l -> add "%s" (label_name l)
  | _ -> refuse_kind row

(* The column that a word's schedule starts at. *)
let schedule_column = 56

let print items =
  let schedule { cycles; waits; written; read; kept; _ } =
    let slots = String.concat " " (List.map string_of_int kept) in
    List.concat
      [
        List.map (strf "wait sb%d") waits;
        List.map (strf "write sb%d") (Option.to_list written);
        List.map (strf "read sb%d") (Option.to_list read);
        (if kept = [] then [] else [ "keep " ^ slots ]);
        (if cycles = 1 then [] else [ strf "stall %d" cycles ]);
      ]
  in
  let text = function
    | At l -> Listing.print add_arg [ Mark l ]
    | Word { row; args; control } -> (
        let line = Listing.print add_arg [ Ins (row, args) ] in
        match schedule control with
        | [] -> line
        | parts ->
            let line = String.sub line 0 (String.length line - 1) in
            strf "%-*s ; %s\n" schedule_column line (String.concat ", " parts))
  in
  String.concat "" (List.map text items)

(* Rows *)

let kind_name { Word.kind; _ } =
  match kind with
  | Rd 1 | R (1, _) -> "r"
  | Rd n | R (n, _) -> strf "r%d" (32 * n)
  | Pd | P -> "p"
  | Bd | B -> "b"
  | Constant -> "c[]"
  | Bits _ | Halves | Signed _ -> "imm"
  | Signs _ | Sum_signs _ -> "signs"
  | In_order _ -> "lanes"
  | Compare -> "cmp"
  | Special -> "sr"
  | When -> "when"
  | Target -> "label"

module type S = sig
  val rows : row list
  val settle : line list -> item list
  val renderer : Helpers.Target.t -> Renderer.t
end

(* The rows are made when a kernel first asks for them, as arm64's are. *)
module Make () : S = struct
  (* Registers have bytes of their own: the one written at 16, then those read
     at 24, 32 and 64. *)
  let bit n = (n, 1, 1)
  let field at n v = (at, n, v)
  let operand kind places = { Word.kind; places }
  let rd ?(units = 1) () = operand (Rd units) [ (16, 8) ]
  let r ?(units = 1) ~slot at = operand (R (units, slot)) [ (at, 8) ]
  let a ?units () = r ?units ~slot:0 24
  let b ?units () = r ?units ~slot:1 32
  let c ?units () = r ?units ~slot:2 64
  let ra = a ()
  let rb = b ()
  let rc = c ()
  let pd = operand Pd [ (81, 3) ]
  let p at = operand P [ (at, 3) ]
  let immediate ?(at = 32) n = operand (Bits n) [ (at, n) ]
  let offset = operand (Signed 24) [ (40, 24) ]

  (* The guard that lets every thread run the instruction, and one that asks a
     predicate, or its inverse. *)
  let unguarded = field 12 3 7
  let guard = [ operand When [ (15, 1) ]; p 12 ]

  (* A guarded row's result is written over what its register held, which stays
     where the guard fails. A predicate that an [Alu] row reads is timed as one
     it computes with ([units]), too soon for a guard. *)
  let row ?(guarded = false) mnemonic time opcode fixed operands =
    if guarded && time = Alu then
      invalid_arg (strf "%s: no guard is timed for it" mnemonic);
    let is_written o =
      match o.Word.kind with Rd _ | Pd | Bd -> true | _ -> false
    in
    let results = List.length (List.filter is_written operands) in
    let fixed = field 0 12 opcode :: fixed in
    let fixed, operands =
      if guarded then (fixed, operands @ guard)
      else (unguarded :: fixed, operands)
    in
    let writes = if guarded && results > 0 then Isa.Over_first else Over_any in
    Listing.row ~writes ~results ~kind:kind_name mnemonic operands
      { Word.bytes; fixed; time }

  (* A predicate that is true, or false, where an instruction takes one that its
     row does not name; and the one written that nothing reads. *)
  let is_true at = field at 4 7
  let is_false at = field at 4 15
  let no_result at = field at 3 7

  (* Sources

     An instruction of two or three sources takes one of them from a register,
     an immediate of 32 bits or the constants of the kernel. One that is no
     register stands in bits 32 to 63 wherever it is in the text, and the
     register that stood there moves to 64.

     The selection reads the constants by [mov], and by the [imad.wide] that
     adds an index to a parameter. The other rows of a constant are there to
     read what NVIDIA's compiler writes. *)

  type source = Reg | Imm | Const

  let sources = [ Reg; Imm; Const ]
  let from_constants = operand Constant [ (38, 16) ]
  let word = immediate 32

  (* The second of two, with the bits 9 to 11 of the opcode. *)
  let second ?(word = word) = function
    | Reg -> (0x200, rb)
    | Imm -> (0x800, word)
    | Const -> (0xa00, from_constants)

  (* The same, of an instruction that would take it as the third, and reads it
     by the third slot. *)
  let as_third ?(register = r ~slot:2 32) ?(word = word) = function
    | Reg -> (0x200, register)
    | Imm -> (0x400, word)
    | Const -> (0x600, from_constants)

  (* The second and the third of three, and which of the two is no register. *)
  type sources = Registers | Second of source | Third of source

  let all_sources =
    [ Registers; Second Imm; Second Const; Third Imm; Third Const ]

  let second_and_third ?(word = word) ?units =
    let moved = r ~slot:1 64 in
    function
    | Registers | Second Reg | Third Reg -> (0x200, rb, c ?units ())
    | Second Imm -> (0x800, word, c ?units ())
    | Second Const -> (0xa00, from_constants, c ?units ())
    | Third Imm -> (0x400, moved, word)
    | Third Const -> (0x600, moved, from_constants)

  (* A bit for each of the sources [named], by where it stands: at 24, 32 or 64.
     An immediate has none. *)
  let bit_each kind (at24, at32, at64) named =
    let place (letter, { Word.kind; places }) =
      match (kind, places) with
      | (R _ | Constant), (at, _) :: _ ->
          let bit = if at = 24 then at24 else if at = 64 then at64 else at32 in
          Some (letter, (bit, 1))
      | _ -> None
    in
    let letters, places = List.split (List.filter_map place named) in
    operand (kind (String.concat "" letters)) places

  (* Which sources are negated. *)
  let signs ?(kind = fun letters -> Signs letters) ?(at64 = 75) named =
    bit_each kind (72, 63, at64) named

  (* Moves *)

  let mov =
    family sources (fun s ->
        let form, b = second s in
        row "mov" Alu (form lor 0x002) [ field 72 4 15 ] [ rd (); b ])

  (* [d, a, b, p] is [a] where [p] holds and [b] elsewhere. *)
  let sel =
    family sources (fun s ->
        let form, b = second s in
        row "sel" Alu (form lor 0x007) [] [ rd (); ra; b; p 87 ])

  let s2r = row "s2r" Late 0x919 [] [ rd (); operand Special [ (72, 8) ] ]

  (* Integers *)

  (* A sum of three, that of two with its carry, and that of two with one: the
     halves of a sum of 64 bits. A difference negates a source in the low half,
     which the high one, whose signs invert the bits, completes. *)
  let sum_signs = signs ~kind:(fun letters -> Sum_signs letters)

  let iadd3 =
    family sources (fun s ->
        let form, b = second s in
        row "iadd3" Alu (form lor 0x010)
          [ is_false 77; no_result 81; no_result 84; is_false 87 ]
          [ rd (); ra; b; rc; sum_signs [ ("a", ra); ("b", b); ("c", rc) ] ])

  let iadd_carry =
    family sources (fun s ->
        let form, b = second s in
        row "iadd.co" Alu (form lor 0x010)
          [ field 64 8 zero; is_false 77; no_result 84; is_false 87 ]
          [ rd (); pd; ra; b; sum_signs [ ("a", ra); ("b", b) ] ])

  let iadd_carried =
    family sources (fun s ->
        let form, b = second s in
        row "iadd.x" Alu (form lor 0x010)
          [ field 64 8 zero; bit 74; is_false 77; no_result 81; no_result 84 ]
          [ rd (); ra; b; p 87; sum_signs [ ("a", ra); ("b", b) ] ])

  (* [d, a, b, c]: [d = a * b + c], its low 32 bits, or all 64 with [c] of
     64. *)
  let imad =
    family all_sources (fun s ->
        let form, b, c = second_and_third s in
        row "imad" Fma (form lor 0x024)
          [ bit 73; no_result 81; is_false 87 ]
          [ rd (); ra; b; c ])

  let signedness = [ false; true ]

  let int_type is_signed bits =
    strf "%c%d" (if is_signed then 's' else 'u') bits

  let imad_wide =
    family
      (pairs signedness [ Registers; Second Imm; Third Const ])
      (fun (is_signed, s) ->
        let form, b, c = second_and_third ~units:2 s in
        row
          ("imad.wide." ^ int_type is_signed 32)
          Wide (form lor 0x025)
          [ field 73 1 (Bool.to_int is_signed); no_result 81; is_false 87 ]
          [ rd ~units:2 (); ra; b; c ])

  (* [d, a, b, c, table]: bit [4a + 2b + c] of [table], for each bit of the
     three. *)
  let lop3 =
    family sources (fun s ->
        let form, b = second s in
        row "lop3" Alu (form lor 0x012)
          [ no_result 81; is_false 87 ]
          [ rd (); ra; b; rc; immediate 8 ~at:72 ])

  (* [d, low, count, high] shifts the 64 bits of the two registers and keeps the
     half written. A count past the type's width shifts every bit out. By the
     number of the type, whether it shifts right, and whether it keeps the high
     half. *)
  let shf =
    let kinds =
      [
        ("shf.l.u32", (3, false, false));
        ("shf.l.u64.hi", (1, false, true));
        ("shf.r.u64", (1, true, false));
        ("shf.r.s64", (0, true, false));
        ("shf.r.u32.hi", (3, true, true));
        ("shf.r.s32.hi", (2, true, true));
      ]
    in
    family
      (pairs (List.map fst kinds) [ Reg; Imm ])
      (fun (mnemonic, s) ->
        let of_type, right, high = List.assoc mnemonic kinds in
        let form, count = second s in
        row mnemonic Alu (form lor 0x019)
          [
            field 73 2 of_type;
            field 76 1 (Bool.to_int right);
            field 80 1 (Bool.to_int high);
          ]
          [ rd (); ra; count; rc ])

  (* The low bits of a register, as many as the count, with their sign. *)
  let sgxt = row "sgxt" Alu 0x81a [ bit 73 ] [ rd (); ra; word ]

  (* [d, a, places, b]: each byte of [d], from the lowest, is the byte of the
     eight of [a], then [b], that four bits of [places] number. *)
  let prmt = row "prmt" Alu 0x816 [] [ rd (); ra; immediate 16; rc ]

  (* Predicates

     A compare writes one. Those of floats are ordered, but for those that end
     in [u], which hold for a NaN. *)

  let compare_at at n = operand Compare [ (at, n) ]

  let isetp =
    family (pairs signedness sources) (fun (is_signed, s) ->
        let form, b = second s in
        row
          ("isetp." ^ int_type is_signed 32)
          Alu (form lor 0x00c)
          [
            is_true 68;
            field 73 1 (Bool.to_int is_signed);
            no_result 84;
            is_true 87;
          ]
          [ pd; ra; b; compare_at 76 3 ])

  (* A compare and a boolean, of which both hold, or either. *)
  let joins = [ (Op.And, ("and", 0)); (Op.Or, ("or", 1)) ]

  let isetp_joined =
    family
      (pairs (List.map fst joins) (pairs signedness sources))
      (fun (join, (is_signed, s)) ->
        let form, b = second s and name, number = List.assoc join joins in
        row
          (Printf.sprintf "isetp.%s.%s" name (int_type is_signed 32))
          Alu (form lor 0x00c)
          [
            is_true 68;
            field 73 1 (Bool.to_int is_signed);
            field 74 2 number;
            no_result 84;
          ]
          [ pd; ra; b; p 87; compare_at 76 3 ])

  (* The least or the greatest of two integers. *)
  let imnmx =
    let which = function
      | Selection.Least -> ("min", is_true 87)
      | Greatest -> ("max", is_false 87)
    in
    family
      (pairs Selection.[ Least; Greatest ] (pairs signedness sources))
      (fun (extremum, (is_signed, s)) ->
        let form, b = second s and name, chosen = which extremum in
        row
          (strf "imnmx.%s.%s" name (int_type is_signed 32))
          Alu (form lor 0x017)
          [ field 73 1 (Bool.to_int is_signed); chosen ]
          [ rd (); ra; b ])

  (* The compare of the high halves of 64 bits, given that of the low ones. *)
  let isetp_ex =
    family (pairs signedness sources) (fun (is_signed, s) ->
        let form, b = second s in
        row
          ("isetp.ex." ^ int_type is_signed 32)
          Alu (form lor 0x00c)
          [
            bit 72; field 73 1 (Bool.to_int is_signed); no_result 84; is_true 87;
          ]
          [ pd; ra; b; p 68; compare_at 76 3 ])

  (* [d, a, b, c, table]: whether [lop3] of the three sets a bit. Mesa's tables
     have no class for this predicate, which takes that of [iadd3]'s carry and
     of [isetp]'s. *)
  let lop3_ne =
    family sources (fun s ->
        let form, b = second s in
        row "lop3.ne" Alu (form lor 0x012)
          [ field 16 8 zero; is_false 87 ]
          [ pd; ra; b; rc; immediate 8 ~at:72 ])

  (* [d, a, b, c, table], as [lop3] of predicates. *)
  let plop3 =
    row "plop3" Alu 0x81c
      [ no_result 84 ]
      [ pd; p 87; p 77; p 68; operand (Bits 8) [ (64, 3); (72, 5) ] ]

  (* Float32 *)

  (* The rows of [keys], and each with the one that does the same under a
     guard. *)
  let and_guarded keys row =
    let rows = family keys (row ~guarded:false) in
    let pair (_, plain) (_, guarded) = (plain, guarded) in
    (rows, List.map2 pair rows (family keys (row ~guarded:true)))

  let fadd, guarded_fadd =
    and_guarded sources (fun ~guarded s ->
        let form, b = as_third s in
        row ~guarded "fadd" Fma (form lor 0x021) []
          [ rd (); ra; b; signs [ ("a", ra); ("b", b) ] ])

  let fmul, guarded_fmul =
    and_guarded sources (fun ~guarded s ->
        let form, b = second s in
        row ~guarded "fmul" Fma (form lor 0x020) [ bit 86 ] [ rd (); ra; b ])

  (* [d, a, b, c]: [d = a * b + c], rounded once. The sign of [b] is the
     product's. *)
  let ffma, guarded_ffma =
    and_guarded all_sources (fun ~guarded s ->
        let form, b, c = second_and_third s in
        row ~guarded "ffma" Fma (form lor 0x023) []
          [ rd (); ra; b; c; signs [ ("b", b); ("c", c) ] ])

  let guarded_rows = guarded_fadd @ guarded_fmul @ guarded_ffma

  let fsetp =
    family sources (fun s ->
        let form, b = second s in
        row "fsetp" Alu (form lor 0x00b)
          [ no_result 84; is_true 87 ]
          [ pd; ra; b; compare_at 76 4 ])

  let fsetp_joined =
    family
      (pairs (List.map fst joins) sources)
      (fun (join, s) ->
        let form, b = second s and name, number = List.assoc join joins in
        row ("fsetp." ^ name) Alu (form lor 0x00b)
          [ field 74 2 number; no_result 84 ]
          [ pd; ra; b; p 87; compare_at 76 4 ])

  (* Estimates of a power of two, a zero where that is subnormal, of a
     reciprocal and of a square root's, which take a subnormal for zero. Those
     of a float64 read and write its high half, and are in bounds over a low
     half of zeros. *)
  let estimate mnemonic kind =
    row mnemonic Late 0x308 [ field 74 6 kind ] [ rd (); rb ]

  let ex2 = estimate "mufu.ex2" 2
  let rcp = estimate "mufu.rcp" 4
  let rsq = estimate "mufu.rsq" 5
  let rcp64h = estimate "mufu.rcp64h" 6
  let rsq64h = estimate "mufu.rsq64h" 7

  (* Float64. An immediate is the high half of one, whose low half is zeros. *)

  let pair = a ~units:2 ()

  let dadd =
    family sources (fun s ->
        let form, b = as_third ~register:(c ~units:2 ()) s in
        row "dadd" Double (form lor 0x029) []
          [ rd ~units:2 (); pair; b; signs [ ("a", ra); ("b", b) ] ])

  let second_pair s =
    match s with Reg -> (0x200, b ~units:2 ()) | Imm | Const -> second s

  let dmul =
    family sources (fun s ->
        let form, b = second_pair s in
        row "dmul" Double (form lor 0x028) [] [ rd ~units:2 (); pair; b ])

  let dfma =
    let widen operand =
      match operand.Word.kind with
      | R (_, slot) -> { operand with kind = R (2, slot) }
      | _ -> operand
    in
    family all_sources (fun s ->
        let form, b, c = second_and_third s in
        let b = widen b and c = widen c in
        row "dfma" Double (form lor 0x02b) []
          [ rd ~units:2 (); pair; b; c; signs [ ("b", b); ("c", c) ] ])

  let dsetp =
    family sources (fun s ->
        let form, b = as_third ~register:(r ~units:2 ~slot:2 32) s in
        row "dsetp" Double (form lor 0x02a)
          [ no_result 84; is_true 87 ]
          [ pd; pair; b; compare_at 76 4 ])

  (* Float16 and bfloat16, a lane in each half of a register

     These compute two lanes. A register gives each lane its own half, or its
     low half to both. The halves of a scalar's result are alike. *)

  let low_a = field 74 2 2
  let low_b = field 60 2 2
  let in_halves = operand Halves [ (32, 32) ]

  (* Which sources give each lane its own half. *)
  let in_order = bit_each (fun letters -> In_order letters) (75, 61, 82)

  let hadd2 =
    family [ Reg; Imm ] (fun s ->
        let form, b = as_third ~word:in_halves s in
        let named = [ ("a", ra); ("b", b) ] in
        row "hadd2" Half (form lor 0x030) []
          [ rd (); ra; b; signs named; in_order named ])

  let hmul2 =
    family [ Reg; Imm ] (fun s ->
        let form, b = second ~word:in_halves s in
        row "hmul2" Half (form lor 0x032) []
          [ rd (); ra; b; in_order [ ("a", ra); ("b", b) ] ])

  let hfma2 mnemonic fixed =
    family [ Registers; Second Imm; Third Imm ] (fun s ->
        let form, b, c = second_and_third ~word:in_halves s in
        let named = [ ("b", b); ("c", c) ] in
        row mnemonic Half (form lor 0x031) fixed
          [
            rd (); ra; b; c; signs ~at64:84 named; in_order (("a", ra) :: named);
          ])

  let hfma2_f16 = hfma2 "hfma2" []
  let hfma2_bf16 = hfma2 "hfma2.bf16" [ bit 85 ]

  let hsetp2 =
    row "hsetp2" Half_alu 0x234
      [ low_a; low_b; no_result 84; is_true 87 ]
      [ pd; ra; rb; compare_at 76 4 ]

  (* Conversions *)

  (* The float32 of a half, as its sum with a negative zero. *)
  let f32_of_f16 =
    row "hadd2.f32" Half_f32 0x230
      [ field 24 8 zero; bit 72; low_b; bit 78 ]
      [ rd (); r ~slot:2 32 ]

  (* The halves nearest two float32: the high one, then the low one. *)
  let pack mnemonic fixed =
    row mnemonic Alu 0x23e (field 64 8 zero :: fixed) [ rd (); ra; rb ]

  let f2fp_f16 = pack "f2fp.f16" []
  let f2fp_bf16 = pack "f2fp.bf16" [ bit 76 ]

  (* The halves equal to the lowest two bytes. *)
  let f16_of_f8 =
    let unpack name fixed =
      let fixed = field 24 8 zero :: field 64 8 zero :: bit 74 :: fixed in
      row ("f2fp.f16." ^ name) Alu 0x23e (bit 89 :: fixed) [ rd (); rb ]
    in
    [ (Dtype.Fp8e4m3, unpack "e4m3" [ bit 73 ]); (Fp8e5m2, unpack "e5m2" []) ]

  (* The others say the base-2 logarithm of the bytes they write from bit 75,
     and of those they read from 84. One that moves 64 bits has an opcode of its
     own, 12 more. *)
  let log2_bytes = function 32 -> 2 | _ -> 3

  let convert mnemonic opcode fixed ~into ~from =
    let wide = into = 64 || from = 64 in
    let units bits = if bits = 64 then 2 else 1 in
    row mnemonic Late
      (0x300 lor if wide then opcode + 12 else opcode)
      (field 75 2 (log2_bytes into) :: field 84 2 (log2_bytes from) :: fixed)
      [ rd ~units:(units into) (); b ~units:(units from) () ]

  (* By the width written, then the one read. *)
  let f2f =
    family
      [ (32, 64); (64, 32) ]
      (fun (into, from) ->
        convert (strf "f2f.f%d.f%d" into from) 0x104 [] ~into ~from)

  let toward_zero = field 78 2 3
  let widths = [ 32; 64 ]
  let integers = pairs signedness widths

  (* To the nearest integer there is for a float out of range. A NaN gives zero
     within 32 bits, and the highest bit alone where either side has 64. *)
  let f2i =
    family (pairs integers widths) (fun ((is_signed, into), from) ->
        (* Bit 77 of a conversion within 32 bits gives a NaN zero. *)
        let nan = if into = 32 && from = 32 then [ bit 77 ] else [] in
        convert
          (strf "f2i.%s.f%d" (int_type is_signed into) from)
          0x105
          (toward_zero :: field 72 1 (Bool.to_int is_signed) :: nan)
          ~into ~from)

  let i2f =
    family (pairs widths integers) (fun (into, (is_signed, from)) ->
        convert
          (strf "i2f.f%d.%s" into (int_type is_signed from))
          0x106
          [ field 74 1 (Bool.to_int is_signed) ]
          ~into ~from)

  let trunc =
    family widths (fun w ->
        convert (strf "frnd.trunc.f%d" w) 0x107 [ toward_zero ] ~into:w ~from:w)

  (* Memory

     An address is a register and a displacement in bytes: 64 bits of global
     memory, 32 of a group's shared memory and of a thread's own. A guarded load
     leaves its register as it was where its thread is not let in. *)

  type width = U8 | S8 | U16 | S16 | B32 | B64 | B128

  let load_widths = [ U8; S8; U16; S16; B32; B64; B128 ]
  let store_widths = [ U8; U16; B32; B64; B128 ]

  let width = function
    | U8 -> ("u8", 0, 1)
    | S8 -> ("s8", 1, 1)
    | U16 -> ("u16", 2, 1)
    | S16 -> ("s16", 3, 1)
    | B32 -> ("b32", 4, 1)
    | B64 -> ("b64", 5, 2)
    | B128 -> ("b128", 6, 4)

  let load mnemonic opcode fixed address =
    family
      (pairs load_widths [ false; true ])
      (fun (w, guarded) ->
        let name, code, units = width w in
        row ~guarded
          (mnemonic ^ "." ^ name)
          Memory opcode (field 73 3 code :: fixed)
          [ rd ~units (); address; offset ])

  let store mnemonic opcode fixed address =
    family
      (pairs store_widths [ false; true ])
      (fun (w, guarded) ->
        let name, code, units = width w in
        row ~guarded
          (mnemonic ^ "." ^ name)
          Memory opcode (field 73 3 code :: fixed)
          [ address; offset; b ~units () ])

  (* An address of global memory is whole in its registers: no uniform register
     is added to it, where 63 stands, and no descriptor bounds it. *)
  let no_uniform at = field at 6 63
  let global = [ bit 72; bit 84; bit 91 ]

  let ldg =
    load "ldg" 0x981 (no_uniform 32 :: no_result 81 :: bit 90 :: global) pair

  let stg = store "stg" 0x986 (no_uniform 64 :: bit 90 :: global) pair

  (* [d, a, n]: the constant at [n] past [a]. *)
  let ldc =
    family [ B32; B64 ] (fun w ->
        let name, code, units = width w in
        row ("ldc." ^ name) Memory 0xb82
          [ field 73 3 code ]
          [ rd ~units (); ra; from_constants ])

  let lds = load "lds" 0x984 [] ra
  let sts = store "sts" 0x388 [] ra
  let ldl = load "ldl" 0x983 [ bit 84 ] ra
  let stl = store "stl" 0x387 [ bit 84 ] ra

  (* [shared, offset, global, offset, p] copies global memory to the group's
     while the thread goes on, and zeros where [p] does not hold. [commit] is
     done once every copy before it is, and a barrier waits for it. *)
  let ldgsts =
    family
      (pairs [ B64; B128 ] [ false; true ])
      (fun (w, guarded) ->
        let name, code, _ = width w in
        (* 16 bytes go past the first cache, which 8 cannot. *)
        row ~guarded ("ldgsts." ^ name) Memory 0xfae
          [
            no_uniform 64;
            bit 70;
            field 73 3 code;
            field 81 1 (6 - code);
            bit 84;
            bit 91;
          ]
          [
            r ~slot:0 16;
            operand (Signed 20) [ (44, 20) ];
            pair;
            operand (Signed 12) [ (32, 12) ];
            p 87;
          ])

  let commit = row "ldgdepbar" Commit 0x9af [] []

  (* Products of a tensor core

     [d, a, b, c] adds to [c] the product of a warp's 16 rows and 8 columns. By
     the type of the factors, the elements summed over and the type of the sum,
     one for each core that [sm_89] has, the most of the capabilities here. *)
  let products =
    let key (core : Tc.t) =
      match Tc.dims core with
      | 8, 16, k -> (core.dtype_in, k, core.dtype_out)
      | _ -> invalid_arg "a tensor core that has no row"
    in
    let keys = List.map key (Tc.cuda "sm_89") in
    family keys (fun (factor, k, sum) ->
        let units = k * Dtype.itemsize factor / 8 in
        let sum_units = Dtype.itemsize sum in
        let name, source =
          match factor with
          | Dtype.Float16 -> ("f16", 0)
          | Bfloat16 -> ("bf16", 1)
          | Float32 -> ("tf32", 2)
          | _ -> invalid_arg "a tensor core that has no row"
        in
        row
          (strf "hmma.16.8.%d.f%d.%s" k (8 * sum_units) name)
          (Product units) 0x23c
          [
            field 75 1 (Bool.to_int (k = 16));
            field 76 1 (Bool.to_int (sum_units = 4));
            field 82 2 source;
          ]
          [
            rd ~units:sum_units ();
            a ~units ();
            b ~units:(units / 2) ();
            c ~units:sum_units ();
          ])

  (* Control *)

  let jump_distance = operand Target [ (34, 48) ]

  let bra =
    family [ false; true ] (fun guarded ->
        row ~guarded "bra" Jump 0x947 [ is_true 87 ] [ jump_distance ])

  (* The threads that run [bssy b, l] meet again at the [bsync b] before [l]. *)
  let convergence_register kind = operand kind [ (16, 4) ]

  let bssy =
    row "bssy" Sync 0x945
      [ is_true 87 ]
      [ convergence_register Bd; operand Target [ (34, 30) ] ]

  let bsync =
    row "bsync" Control 0x941 [ is_true 87 ] [ convergence_register B ]

  let exit = row "exit" Control 0x94d [ is_true 87 ] []
  let bar_sync = row "bar.sync" Barrier 0xb1d [ bit 80 ] []
  let nop = row "nop" Alu 0x918 [] []

  let rows =
    let all families = List.concat_map (List.map snd) families in
    List.concat
      [
        all [ mov; sel; iadd3; iadd_carry; iadd_carried; lop3; lop3_ne ];
        all [ fadd; fmul; fsetp; dadd; dmul; dsetp; hadd2; hmul2 ];
        all [ imad; ffma; dfma; hfma2_f16; hfma2_bf16 ];
        List.map snd guarded_rows;
        all [ imad_wide ];
        all [ shf ];
        all [ isetp; isetp_ex ];
        all [ isetp_joined ];
        all [ imnmx ];
        all [ fsetp_joined ];
        all [ f2f ];
        all [ f2i ];
        all [ i2f ];
        all [ trunc ];
        [ s2r; sgxt; prmt; plop3; ex2; rcp; rsq; rcp64h; rsq64h; hsetp2 ];
        [ f32_of_f16; f2fp_f16; f2fp_bf16 ];
        all [ f16_of_f8 ];
        all [ ldg; stg; lds; sts; ldl; stl ];
        all [ ldc ];
        all [ ldgsts ];
        all [ products ];
        all [ bra ];
        [ commit; bssy; bsync; exit; bar_sync; nop ];
      ]

  (* Settling *)

  let is_copy (row : row) = List.exists (fun (_, r) -> r == row) ldgsts

  (* A load that no thread makes. *)
  let no_load =
    Ins
      ( List.assoc (B32, true) lds,
        [
          Register zero;
          Register zero;
          Immediate 0;
          Immediate 1;
          Register always;
        ] )

  (* ptxas has three such loads before the first copy that follows a barrier, a
     jump or a label. What they are for is not known. *)
  let before_copies lines =
    let add is_first line =
      match line with
      | Ins (row, _) when is_copy row ->
          let before = if is_first then [ no_load; no_load; no_load ] else [] in
          (false, before @ [ line ])
      | Mark _ | Ins ({ code = { Word.time = Barrier | Jump; _ }; _ }, _) ->
          (true, [ line ])
      | _ -> (is_first, [ line ])
    in
    List.concat (snd (List.fold_left_map add false lines))

  (* Words that do nothing, for that many cycles. *)
  let rec pads cycles =
    if cycles <= 0 then []
    else
      let control = delay (min cycles longest_delay) in
      Word { row = nop; args = []; control } :: pads (cycles - longest_delay)

  (* A line says how long after the one before it it starts, and a word how long
     before the one after it. What a label waits for, the word after it does. *)
  let settle lines =
    let settled = Settle.settle ~touches ~need (before_copies lines) in
    let counted = count (List.map snd settled) in
    let rec words waited = function
      | [] -> []
      | (((Align _ | Data _), _), _) :: _ ->
          invalid_arg "a kernel's code holds no data"
      | ((Mark l, _), c) :: rest -> At l :: words (c.waits @ waited) rest
      | (((Ins ((row : row), args) as line), _), c) :: rest ->
          let after, next =
            match rest with
            | [] -> (1, [])
            | ((next, (w : Settle.wait)), _) :: _ -> (w.cycles, [ next ])
          in
          let cycles = max after (least row.code.time) in
          let here = min cycles longest_delay in
          let next = if cycles = here then next else [] in
          let control =
            {
              (delay here) with
              waits = List.sort_uniq Int.compare (c.waits @ waited);
              written = c.written;
              read = c.read;
              kept = List.concat_map (kept line) next;
            }
          in
          (Word { row; args; control } :: pads (cycles - here)) @ words [] rest
    in
    words [] (List.combine settled counted)

  (* Registers

     A general register holds 32 bits. A value of 64 is in two of them, its low
     half first. Any other is in one, whose bits above the value's own are
     unspecified, and a boolean is a predicate. A vector, which accesses of
     memory and products of a tensor core alone take, is in as many registers as
     its bytes fill. *)

  open Selection

  let is = Ops.is
  let nth = Ops.nth
  let dtype = Ops.dtype
  let rz = Isa.reg zero
  let holds = Isa.reg always
  let stack_pointer = Isa.reg 1

  (* What a jump reads. It is in no file, so that no value takes it. *)
  let test = Isa.reg (predicate 6)
  let predicate_file = List.init 6 (fun n -> Isa.reg (predicate n))

  (* Of a thread's registers, the processor keeps two. *)
  let kept_by_processor = 2

  let registers_left ~threads =
    Rig_nv_abi.Launch.max_registers ~threads - kept_by_processor

  let thread_registers = registers_left ~threads:1

  (* The runs of [units] registers. *)
  let runs =
    let starting units n =
      if
        n mod Isa.block units = 0
        && n + units <= thread_registers
        && n <> 1
        && not (n = 0 && units > 1)
      then Some (Isa.reg ~units n)
      else None
    in
    let of_units units =
      let all = List.init thread_registers Fun.id in
      (units, List.filter_map (starting units) all)
    in
    let made = List.map of_units (List.init 16 succ) in
    fun units ->
      match List.assoc_opt units made with
      | Some runs -> runs
      | None ->
          Printf.ksprintf invalid_arg "NVIDIA has no value of %d registers"
            units

  let general_file = runs 1

  (* A thread reads one register a cycle of the even ones and one of the odd,
     and none for a source that was kept. Loops of [fmul], [fadd] and [ffma] on
     an RTX 5000 Ada take as long as that says, within 2%. *)
  let banks = 2
  let units_of dt n = ((n * bits dt) + 31) / 32

  let registers_of dt n =
    if Dtype.is_bool dt then predicate_file else runs (units_of dt n)

  (* Selected instructions *)

  let by_name = Lines.by_name rows
  let row_of = Lines.row_of by_name
  let ins = Lines.ins
  let of_width = Lines.of_width
  let none = imm 0
  let as_is = none (* no source negated *)
  let join dt n us = Isa.join dt ~reg:(Isa.one_of (runs n)) us

  (* The bits [32 * k] to [32 * k + 31] of [v], with their sign. *)
  let half k v = Int64.(shift_right (shift_left v (32 - (32 * k))) 32)
  let constant v = ins Dtype.Uint32 (of_width Imm mov) [ imm64 v ]

  (* The constant [v] of type [dt]. *)
  let constant_of dt v =
    if Dtype.is_bool dt then
      let table = if Int64.equal v 0L then 0 else 0xff in
      ins dt plop3 [ holds; holds; holds; imm table ]
    else if bits dt = 64 then
      join dt 2 [ constant (half 0 v); constant (half 1 v) ]
    else if Int64.equal v 0L then rz
    else constant v

  (* [x] in registers. *)
  let rec general x =
    match literal x with
    | Some v -> constant_of (dtype x) v
    | None when is Op.After x && Ops.is_literal (Ops.without_after x) ->
        Ops.after (general (nth x 0)) (List.tl (Ops.src x))
    | None -> x

  (* A source that is a register or an immediate, and its operand. Zero is a
     register. *)
  let of_literal v = if Int64.equal v 0L then (Reg, rz) else (Imm, imm64 v)

  (* [x], of 32 bits or fewer. *)
  let source x =
    match literal x with Some v -> of_literal v | None -> (Reg, general x)

  let is_immediate x =
    match literal x with Some v -> not (Int64.equal v 0L) | None -> false

  (* [x] and [y], the constant last. A zero is a register, and stays. *)
  let constant_last x y = if is_immediate x then (y, x) else (x, y)

  (* The second and the third source of three, by [source]. One of the two may
     be an immediate. *)
  let two_sources source b c =
    match (source b, source c) with
    | (Reg, b), (Reg, c) -> (Registers, b, c)
    | (Imm, b), (Reg, c) -> (Second Imm, b, c)
    | (Reg, b), (_, c) -> (Third Imm, b, c)
    | _, (_, c) -> (Third Imm, general b, c)

  (* The bits of three sources by which [lop3] and [plop3] name a table. *)
  let both = 0xc0
  let first = 0xf0
  let second = 0xcc
  let third = 0xaa
  let chosen = 0xca
  let logic dt table a (s, b) = ins dt (of_width s lop3) [ a; b; rz; imm table ]
  let from_zero = [ none; imm (less + greater) ]
  let not_zero x = ins Dtype.Bool (of_width (false, Imm) isetp) (x :: from_zero)

  let of_bool p =
    ins Dtype.Uint32 (of_width Reg iadd_carried) [ rz; rz; p; as_is ]

  (* 64 bits

     The halves of a value are its two registers, the low one first. *)

  let shift dt mnemonic low count high =
    let s, count = count in
    ins dt (of_width (mnemonic, s) shf) [ low; count; high ]

  let word32 v = Ops.cconst Dtype.Uint32 (`Int (Bigint.of_int64 v))

  (* A register that has the bits [read] of a field, and the mask that clears
     the others of [read] in it, if one is not clear. *)
  let masked ~read { Gpu.word; left; mask } =
    let may_be_set =
      let w = bits (dtype word) in
      let is_clear_past_w =
        lanes word = 1 && Dtype.is_unsigned (dtype word) && Gpu.is_extended word
      in
      Gpu.ones (if is_clear_past_w then w else 32)
    in
    let word = general word and dt = Dtype.Uint32 in
    let moved, filled =
      if left > 0 then
        ( shift dt "shf.l.u32" word (Imm, imm left) rz,
          Int64.shift_left may_be_set left )
      else if left < 0 then
        ( shift dt "shf.r.u32.hi" rz (Imm, imm (-left)) word,
          Int64.shift_right may_be_set (-left) )
      else (word, may_be_set)
    in
    let others = Int64.(logand (logand read filled) (lognot mask)) in
    (moved, if Int64.equal others 0L then None else Some (word32 mask))

  let of_field dt field =
    match masked ~read:(Gpu.ones 32) field with
    | x, None -> x
    | x, Some mask -> logic dt both x (source mask)

  (* An integer of 32 bits with the value of [x], of fewer. What [x] is computed
     from is a register, as others may read it: this doesn't ask. *)
  let extended x =
    let dt = dtype x in
    if Gpu.is_extended x then general x
    else if signed dt then ins Dtype.Int32 sgxt [ general x; imm (bits dt) ]
    else of_field Dtype.Uint32 (Gpu.field ~opens:(Fun.const false) x)

  let sign_of x = shift Dtype.Int32 "shf.r.s32.hi" rz (Imm, imm 31) x

  (* The halves of [x], as registers. *)
  let halves x =
    match (literal x, Gpu.narrower x) with
    | Some v, _ ->
        let of_half k =
          if Int64.equal (half k v) 0L then rz else constant (half k v)
        in
        (of_half 0, of_half 1)
    | None, Some y ->
        let low = extended y in
        (low, if signed (dtype y) then sign_of low else rz)
    | None, None ->
        let x = general x in
        (Isa.part x 0, Isa.part x 1)

  (* The same as sources. *)
  let half_sources x =
    match literal x with
    | Some v -> (of_literal (half 0 v), of_literal (half 1 v))
    | None ->
        let low, high = halves x in
        ((Reg, low), (Reg, high))

  let of_halves dt (low, high) = join dt 2 [ low; high ]

  (* The low 32 bits of the integer [x]. *)
  let low x =
    match (Ops.op x, Ops.src x) with
    | _ when bits (dtype x) < 64 -> general x
    | Op.Shr, [ y; k ] when literal k = Some 32L -> snd (halves y)
    | _ -> fst (halves x)

  (* The integer [x] in 32 bits: the low ones of 64. *)
  let in_word x = if bits (dtype x) = 64 then low x else extended x

  (* A sum of 64 bits, or a difference: the high half takes the low one's
     carry. *)
  let sum64 dt ~negated a b =
    let al, ah = halves a in
    let (sl, bl), (sh, bh) =
      if negated then
        let l, h = halves b in
        ((Reg, l), (Reg, h))
      else half_sources b
    in
    let signs = imm (if negated then 2 else 0) in
    let regs = [ Isa.one_of general_file; Isa.one_of predicate_file ] in
    let low =
      ins ~regs Dtype.Uint32 (of_width sl iadd_carry) [ al; bl; signs ]
    in
    let carry = Isa.result low 1 in
    let high =
      ins Dtype.Uint32 (of_width sh iadd_carried) [ ah; bh; carry; signs ]
    in
    of_halves dt (low, high)

  (* Memory *)

  (* The place of the parameter [p] among the kernel's constants. *)
  let params_at = 0x160

  let places sink =
    let place = Gpu.places sink in
    fun p -> params_at + place p

  (* Constants are read by words. *)
  let of_constants dt at =
    let word at = ins Dtype.Uint32 (of_width Const mov) [ imm at ] in
    if bits dt = 64 then join dt 2 [ word at; word (at + 4) ]
    else
      let whole = word (at land -4) and past = 8 * (at land 3) in
      let x =
        if past = 0 then whole
        else shift Dtype.Uint32 "shf.r.u32.hi" rz (Imm, imm past) whole
      in
      if Dtype.is_bool dt then
        not_zero (logic Dtype.Uint32 both x (Imm, imm 0xff))
      else x

  (* What selection reads of the kernel: where its parameters and its shared
     buffers are, and what its barriers wait for. *)
  type places = {
    param : Ops.t -> int;
    shared : Gpu.shared;
    copies : bool; (* whether a store copies while its thread goes on *)
  }

  (* The base of an address of global memory in a pair, which a parameter is not
     yet: its node has its buffer's type and length. *)
  let paired places base =
    if is Op.Param base then of_constants Dtype.Uint64 (places.param base)
    else base

  (* A memory: the rows of its loads and stores, by width and whether they have
     a guard, and its addresses, [scaled base scale index] and [moved base n],
     [n] bytes past [base]. *)
  type memory = {
    loads : ((width * bool) * row) list;
    stores : ((width * bool) * row) list;
    scaled : Ops.t -> int -> Ops.t -> Ops.t;
    moved : Ops.t -> int64 -> Ops.t;
  }

  (* An address in a pair, and an index of 32 bits or 64. *)
  let global places =
    let sum = sum64 Dtype.Uint64 ~negated:false in
    let scaled base scale index =
      if bits (dtype index) = 64 && Gpu.narrower index = None then
        let scale = `Int (Bigint.of_int scale) in
        sum Ops.O.(index * Ops.cconst (dtype index) scale) (paired places base)
      else
        let index = Option.value (Gpu.narrower index) ~default:index in
        let i = extended index in
        let wide s = of_width (signed (dtype index), s) imad_wide in
        if is Op.Param base then
          let scale = constant (Int64.of_int scale) in
          ins Dtype.Uint64 (wide (Third Const))
            [ i; scale; imm (places.param base) ]
        else ins Dtype.Uint64 (wide (Second Imm)) [ i; imm scale; base ]
    in
    let moved base n =
      let n = Ops.cconst Dtype.Uint64 (`Int (Bigint.of_int64 n)) in
      sum (paired places base) n
    in
    { loads = ldg; stores = stg; scaled; moved }

  (* An address in a register, which takes the low halves of an index of 64 bits
     and of what is added to it. *)
  let near loads stores =
    let scaled base scale index =
      let row = of_width (Second Imm) imad in
      ins Dtype.Uint32 row [ in_word index; imm scale; base ]
    in
    let moved base n =
      let n = Int64.(of_int32 (to_int32 n)) in
      ins Dtype.Uint32 (of_width Imm iadd3) [ base; imm64 n; rz; as_is ]
    in
    { loads; stores; scaled; moved }

  let memory_of places at =
    match Ops.addrspace at with
    | Some Dtype.Local -> near lds sts
    | Some Dtype.Private -> near ldl stl
    | _ -> global places

  (* Whether a displacement of [bits] holds [n]. *)
  let displaces ~bits n =
    let past = 64 - bits in
    Int64.(equal n (shift_right (shift_left n past) past))

  (* The address [m], a base in registers and a displacement of [bits] at most,
     which an access has 24 of. A parameter stays itself: it is read from the
     constants where its index is added to it. A shared buffer is a
     displacement, and stays a source of what reads it, by which the list knows
     of it. *)
  let displaced ?(bits = 24) places memory (m : Selection.memory) =
    let base, deps = Ops.with_deps m.base in
    let base, disp =
      if Gpu.is_shared base then
        ( ordered rz [ base ],
          Int64.(add m.disp (of_int (places.shared.place base))) )
      else (base, m.disp)
    in
    let base =
      match m.index with Some i -> memory.scaled base m.scale i | None -> base
    in
    let base, disp =
      if displaces ~bits disp then (base, disp) else (memory.moved base disp, 0L)
    in
    (ordered base deps, disp)

  (* The address [at], as {!displaced} gives one. *)
  let reached ?bits places at =
    let memory = memory_of places at in
    let pointer m =
      match displaced places memory m with
      | base, 0L -> base
      | base, disp -> memory.moved base disp
    in
    displaced ?bits places memory (Selection.address ~pointer at)

  let access ~is_signed b =
    match b with
    | 8 -> if is_signed then S8 else U8
    | 16 -> if is_signed then S16 else U16
    | 32 -> B32
    | 64 -> B64
    | 128 -> B128
    | _ -> invalid_arg (strf "an access of %d bits" b)

  (* The scalars [xs] in a run, those of fewer than 32 bits side by side. *)
  let packed dt xs =
    let pick low places high =
      let nibbles = List.fold_right (fun k n -> (n lsl 4) lor k) places 0 in
      ins Dtype.Uint32 prmt [ low; imm nibbles; high ]
    in
    let place x =
      let register, byte = Gpu.place x in
      (general register, byte)
    in
    let words =
      if bits dt = 64 then
        let parts x = [ Isa.part x 0; Isa.part x 1 ] in
        List.concat_map (fun x -> parts (general x)) xs
      else Gpu.words ~pick (bits dt) (List.map place xs)
    in
    join dt (units_of dt (List.length xs)) words

  (* The value a gated load has where its gate fails, in a run of its own that
     the load writes over. *)
  let alternative u alt =
    let dt = dtype u and n = lanes u in
    if Dtype.is_bool dt then of_bool (general alt)
    else if n > 1 then packed dt (List.init n (fun k -> Selection.lane k alt))
    else if bits dt < 64 && literal alt = Some 0L then constant 0L
    else general alt

  let loaded places u =
    let at = nth u 0 and dt = dtype u in
    match Isa.register_of at with
    | Some buf -> Isa.copy buf
    | None ->
        let base, disp = reached places at in
        (* A load of shared memory at a constant place reads [rz] and constants
           alone, and still never runs again past a store:
           [Linearizer.linearize] gives each source a line, [rz] too, and the
           allocator takes a register that has one for one that changes. *)
        let { loads; _ } = memory_of places at in
        let w = access ~is_signed:(signed dt) (lanes u * bits dt) in
        let dt' = if Dtype.is_bool dt then Dtype.Uint8 else dt in
        let from = [ base; imm64 disp ] in
        let x =
          match Ops.src u with
          | [ _; alt; gate ] ->
              ins dt'
                (of_width (w, true) loads)
                ((alternative u alt :: from) @ [ none; general gate ])
          | _ -> ins dt' (of_width (w, false) loads) from
        in
        if Dtype.is_bool dt then not_zero x else x

  (* The copy of what [from] loads to the shared memory [at]. *)
  let copied places ~bytes at from guard =
    let into, past = reached ~bits:20 places at in
    let source, disp = reached ~bits:12 places (nth from 0) in
    let gate =
      match Ops.src from with [ _; _; gate ] -> general gate | _ -> holds
    in
    ins Dtype.Void
      (of_width (access ~is_signed:false (8 * bytes), guard <> []) ldgsts)
      ([ into; imm64 past; source; imm64 disp; gate ] @ guard)

  let stored_value places at x guard =
    let dt = dtype x and n = lanes at in
    match Isa.register_of at with
    | Some buf -> Lines.store_register buf (registers_of dt n) (general x)
    | None ->
        let base, disp = reached places at in
        let { stores; _ } = memory_of places at in
        let x = if Dtype.is_bool dt then of_bool (general x) else general x in
        let w = access ~is_signed:false (n * bits dt) in
        let into = [ base; imm64 disp; x ] in
        ins Dtype.Void (of_width (w, guard <> []) stores) (into @ guard)

  let stored places u =
    let at = nth u 0 and x = nth u 1 in
    let guard =
      match List.drop 2 (Ops.src u) with
      | [] -> []
      | gate :: _ -> [ none; general gate ]
    in
    match Cuda_plan.async_bytes u with
    | Some bytes -> copied places ~bytes at x guard
    | None -> stored_value places at x guard

  let indexed u =
    let v = nth u 0 and k = nth u 1 in
    if lanes v = 1 then v
    else
      match Lanes.lane_of u with
      | None -> Selection.indexed (fun i -> lane i v) (lanes v) k
      | Some (v, k) ->
          let w = bits (dtype v) in
          if w >= 32 then
            let units = w / 32 in
            Isa.part ~units v (k * units)
          else
            let word, byte = Gpu.place u in
            if byte = 0 then word
            else shift (dtype u) "shf.r.u32.hi" rz (Imm, imm (8 * byte)) word

  let reinterpreted u =
    let x = nth u 0 in
    if is_bool x <> is_bool u then Ops.cast x (dtype u) else general x

  (* Integers *)

  let logic_half op table a b =
    let in_register (_, x) = Option.fold ~none:x ~some:constant (literal x) in
    let a, b = if a == rz then (in_register b, (Reg, rz)) else (a, b) in
    let value = if snd b == rz then Some 0L else literal (snd b) in
    let decided v = Gpu.decided op v ~constant:(in_register b) ~other:a in
    match Option.bind value decided with
    | Some x -> x
    | None -> logic Dtype.Uint32 table a b

  let on_halves f a b =
    let al, ah = halves a and bl, bh = half_sources b in
    (f al bl, f ah bh)

  let product64 dt a b =
    let wide is_signed a b =
      ins dt (of_width (is_signed, Registers) imad_wide) [ a; b; rz ]
    in
    match Gpu.factors a b with
    | Some (is_signed, a, b) -> wide is_signed (extended a) (extended b)
    | None ->
        let al, ah = halves a and bl, bh = halves b in
        let lows = wide false al bl in
        let add a b c =
          ins Dtype.Uint32 (of_width Registers imad) [ a; b; c ]
        in
        let high = add al bh (Isa.part lows 1) in
        of_halves dt (Isa.part lows 0, add ah bl high)

  (* The function of two bits that [x] is, of integers or of booleans. *)
  let of_two_bits x =
    match Ops.op x with
    | Op.And -> Some ( land )
    | Op.Or -> Some ( lor )
    | Op.Xor -> Some ( lxor )
    | _ when not (is_bool x && List.for_all is_bool (Ops.src x)) -> None
    | Op.Mul -> Some ( land )
    | Op.Add -> Some ( lor )
    | Op.Cmpne -> Some ( lxor )
    | Op.Cmpeq -> Some (fun a b -> a lxor b lxor 0xff)
    | Op.Cmplt -> Some (fun a b -> a lxor 0xff land b)
    | _ -> None

  (* How [x] is computed bit by bit: by a function of two values, one the mask
     of a field where [x] is one, or by moving another's bits alone. One that
     rotates a word is none of these: one instruction computes it. *)
  type bitwise =
    | Joined of (int -> int -> int) * Ops.t * Ops.t
    | Moved of Ops.t
    | Neither

  let bitwise ~is_read_once x =
    let dt = dtype x in
    let field = lazy (Gpu.field ~opens:is_read_once x) in
    if Option.is_some (rotation x) then Neither
    else if Dtype.is_int dt && bits dt <= 32 && (Lazy.force field).word != x
    then
      let read = Gpu.ones (if Gpu.is_extended x then 32 else bits dt) in
      match masked ~read (Lazy.force field) with
      | moved, Some mask -> Joined (( land ), moved, mask)
      | moved, None -> Moved moved
    else
      match of_two_bits x with
      | Some f -> Joined (f, nth x 0, nth x 1)
      | None -> Neither

  let count k =
    match literal k with Some v -> (Imm, imm64 v) | None -> (Reg, in_word k)

  (* How far past a half a constant count of a shift goes. *)
  let past_half k =
    match literal k with
    | Some k when 32L <= k && k < 64L -> Some (Int64.to_int k - 32)
    | _ -> None

  let on_integers64 u =
    let dt = dtype u and a = nth u 0 in
    let b () = nth u 1 in
    match Ops.op u with
    | Op.Add ->
        let a, b = constant_last a (b ()) in
        Some (sum64 dt ~negated:false a b)
    | Op.Sub -> Some (sum64 dt ~negated:true a (b ()))
    | Op.Neg ->
        Some (sum64 dt ~negated:true (Ops.cconst dt (`Int Bigint.zero)) a)
    | Op.Mul -> Some (product64 dt a (b ()))
    | Op.Mulacc -> Some Ops.O.((a * b ()) + nth u 2)
    | (Op.And | Op.Or | Op.Xor) as o ->
        let of_two = Option.get (of_two_bits u) in
        let a, b = constant_last a (b ()) in
        let half = logic_half o (of_two first second) in
        Some (of_halves dt (on_halves half a b))
    | Op.Shl ->
        let l, h = halves a in
        let into_low k = shift Dtype.Uint32 "shf.l.u32" l k rz in
        let halves =
          match past_half (b ()) with
          | Some k -> (rz, if k = 0 then l else into_low (Imm, imm k))
          | None ->
              let k = count (b ()) in
              (into_low k, shift Dtype.Uint32 "shf.l.u64.hi" l k h)
        in
        Some (of_halves dt halves)
    | Op.Shr ->
        let l, h = halves a in
        let s = if signed dt then "s" else "u" in
        let of_high k = shift Dtype.Uint32 (strf "shf.r.%s32.hi" s) rz k h in
        let halves =
          match past_half (b ()) with
          | Some k ->
              ( (if k = 0 then h else of_high (Imm, imm k)),
                if signed dt then of_high (Imm, imm 31) else rz )
          | None ->
              let k = count (b ()) in
              (shift Dtype.Uint32 (strf "shf.r.%s64" s) l k h, of_high k)
        in
        Some (of_halves dt halves)
    | _ -> None

  (* The terms of a sum, each with whether it is subtracted. A sum that rotates
     a word is one term: an instruction computes it. *)
  let terms (u, is_minus) =
    match Ops.op u with
    | _ when Option.is_some (rotation u) -> [ (u, is_minus) ]
    | Op.Add -> [ (nth u 0, is_minus); (nth u 1, is_minus) ]
    | Op.Sub -> [ (nth u 0, is_minus); (nth u 1, not is_minus) ]
    | _ -> [ (u, is_minus) ]

  (* A sum or difference of 32 bits at most, of three terms where a side is one
     itself. The first two sources are never both subtracted, which no word can
     say: the first term is not, and a constant, which goes second, is negated
     instead. *)
  let sum u =
    let dt = dtype u in
    let constant v = Ops.cconst dt (`Int (Bigint.of_int64 v)) in
    let without_minus (x, is_minus) =
      match literal x with
      | Some v when is_minus -> (constant (Int64.neg v), false)
      | _ -> (x, is_minus)
    in
    let three =
      match List.map (fun side -> (side, terms side)) (terms (u, false)) with
      | [ (_, [ a ]); (_, b) ] -> a :: b
      | sides -> snd (List.hd sides) @ List.map fst (List.tl sides)
    in
    let is_constant (x, _) = is_immediate x in
    let sources =
      let three = List.map without_minus three in
      match List.partition is_constant three with
      | [ k ], a :: rest -> a :: k :: rest
      | _ -> three
    in
    let term i =
      Option.fold ~none:(constant 0L) ~some:fst (List.nth_opt sources i)
    in
    let s, b = source (term 1) in
    (* An immediate has no sign, nor a bit for one. *)
    let signed = List.filteri (fun i _ -> s = Reg || i <> 1) sources in
    let sign i (_, is_minus) = if is_minus then 1 lsl i else 0 in
    let signs = List.fold_left ( + ) 0 (List.mapi sign signed) in
    ins dt (of_width s iadd3)
      [ general (term 0); b; general (term 2); imm signs ]

  (* A function of bits and its two operands, as the table that [lop3] and
     [plop3] look up and the three sources they look it up by, a constant
     second. A source that is itself such a function, and that [opens] admits,
     gives way to its own operands where there is room. *)
  let looked_up ~is_read_once ~opens (f, a, b) =
    let same_everywhere x =
      match literal x with
      | Some 0L -> Some 0
      | Some v when Int64.equal v (if is_bool x then 1L else -1L) -> Some 0xff
      | _ -> None
    in
    let in_order sources =
      let vary x = Option.is_none (same_everywhere x) in
      let sources = List.filter vary (Ops.dedup_nodes sources) in
      match List.partition is_immediate sources with
      | [], ([] | [ _ ] | [ _; _ ] | [ _; _; _ ]) -> Some sources
      | [ k ], (([ x ] | [ x; _ ]) as others) -> Some (x :: k :: List.tl others)
      | _ -> None
    in
    let operands x =
      match if opens x then bitwise ~is_read_once x else Neither with
      | Joined (f, a, b) -> Some (f, a, b)
      | Moved _ | Neither -> None
    in
    let rec opened sources =
      let without x =
        let within (_, a, b) y = if y == x then [ a; b ] else [ y ] in
        let open_ op = in_order (List.concat_map (within op) sources) in
        Option.bind (operands x) open_
      in
      Option.fold ~none:sources ~some:opened (List.find_map without sources)
    in
    let sources = opened (Option.value (in_order [ a; b ]) ~default:[ a; b ]) in
    let rec table x =
      match (List.find_index (( == ) x) sources, same_everywhere x) with
      | Some i, _ -> List.nth [ first; second; third ] i
      | None, Some bits -> bits
      | None, None ->
          let f, a, b = Option.get (operands x) in
          f (table a) (table b)
    in
    (f (table a) (table b), List.nth_opt sources)

  (* The row [family] of [lop3]'s sources that computes a function of bits. *)
  let of_table ~is_read_once dt family op =
    let table, nth_source = looked_up ~is_read_once ~opens:is_read_once op in
    let source i = Option.fold ~none:(Reg, rz) ~some:source (nth_source i) in
    let s, b = source 1 in
    ins dt (of_width s family) [ snd (source 0); b; snd (source 2); imm table ]

  let on_bits ~is_read_once u =
    match bitwise ~is_read_once u with
    | Joined (f, a, b) -> Some (of_table ~is_read_once (dtype u) lop3 (f, a, b))
    | Moved x -> Some x
    | Neither -> None

  let on_integers u =
    let dt = dtype u and a = nth u 0 in
    let b () = nth u 1 in
    match Ops.op u with
    | Op.Add | Op.Sub -> Some (sum u)
    | Op.Neg -> Some (ins dt (of_width Reg iadd3) [ rz; general a; rz; imm 2 ])
    | Op.Mul ->
        let a, b = constant_last a (b ()) in
        let s, b = source b in
        let s = if s = Reg then Registers else Second s in
        Some (ins dt (of_width s imad) [ general a; b; rz ])
    | Op.Mulacc ->
        let a, b = constant_last a (b ()) in
        let s, b, c = two_sources source b (nth u 2) in
        Some (ins dt (of_width s imad) [ general a; b; c ])
    | Op.Shl -> Some (shift dt "shf.l.u32" (general a) (count (b ())) rz)
    | Op.Shr ->
        let name = if signed dt then "shf.r.s32.hi" else "shf.r.u32.hi" in
        Some (shift dt name rz (count (b ())) (extended a))
    | _ -> None

  let rotated u =
    let by (x, k) =
      let x = general x in
      shift (dtype u) "shf.l.u64.hi" x (Imm, imm (32 - k)) x
    in
    Option.map by (rotation u)

  (* Floats *)

  (* A source of float64: the high half stands for the whole where the low one
     is zeros. *)
  let source64 x =
    match literal x with
    | Some v when Int64.equal (half 0 v) 0L && not (Int64.equal v 0L) ->
        (Imm, imm64 (half 1 v))
    | _ -> (Reg, general x)

  (* One of 16 bits, in both halves of an immediate. *)
  let source16 x =
    match literal x with
    | Some v when not (Int64.equal v 0L) -> (Imm, imm64 (Int64.logand v 0xffffL))
    | _ -> (Reg, general x)

  let negated_second = imm 2

  (* What a row of [family] reads past its sources: of the wider floats nothing,
     and of 16 bits which of the registers [xs] give each lane its own half. *)
  let alone _ = []

  let by_lanes xs =
    let own i x = if lanes x > 1 then 1 lsl i else 0 in
    [ imm (List.fold_left ( + ) 0 (List.mapi own xs)) ]

  (* The sum of [a] and [b], or their difference. An immediate has no sign of
     its own to change. *)
  let float_sum source halves family dt ~negated a b =
    let a, b = if negated then (a, b) else constant_last a b in
    let s, second = if negated then (Reg, general b) else source b in
    let signs = if negated then negated_second else as_is in
    let read = halves (if s = Reg then [ a; b ] else [ a ]) in
    ins dt (of_width s family) (general a :: second :: signs :: read)

  let float_product source halves family dt a b =
    let a, b = constant_last a b in
    let s, second = source b in
    let read = halves (if s = Reg then [ a; b ] else [ a ]) in
    ins dt (of_width s family) (general a :: second :: read)

  (* The row changes the sign of the product and of [c], but none of an
     immediate, whose operand is then negated before. *)
  let float_mulacc source halves family dt u =
    let of_ (a, b, c) signs =
      let a, b = constant_last a b in
      let s, second, third = two_sources source b c in
      let read =
        halves
          (match s with
          | Registers -> [ a; b; c ]
          | Second _ -> [ a; c ]
          | Third _ -> [ a; b ])
      in
      let of_signs signs =
        ins dt (of_width s family)
          (general a :: second :: third :: imm signs :: read)
      in
      Option.map of_signs (signs s)
    in
    let (product, addend), operands = Selection.multiply_add u in
    let product = Bool.to_int product and addend = Bool.to_int addend in
    let signs = function
      | Registers -> Some (product lor (addend lsl 1))
      | Second _ -> if product = 0 then Some addend else None
      | Third _ -> if addend = 0 then Some product else None
    in
    match of_ operands signs with
    | Some _ as folded -> folded
    | None -> of_ (nth u 0, nth u 1, nth u 2) (fun _ -> Some 0)

  let on_floats ?(halves = alone) ~source ~sum ~product ~mulacc u =
    let dt = dtype u and a = nth u 0 in
    match Ops.op u with
    | Op.Add -> Some (float_sum source halves sum dt ~negated:false a (nth u 1))
    | Op.Sub -> Some (float_sum source halves sum dt ~negated:true a (nth u 1))
    | Op.Mul -> Some (float_product source halves product dt a (nth u 1))
    | Op.Mulacc -> float_mulacc source halves mulacc dt u
    | _ -> None

  let bf16_one = imm 0x3f80

  (* Bfloat16 has one instruction: a sum multiplies by one, and a product
     subtracts zero, which leaves every number as it is. *)
  let on_bf16 u =
    let a = nth u 0 and b = nth u 1 and dt = Dtype.Bfloat16 in
    let sum signs =
      let srcs = [ general a; bf16_one; general b; imm signs ] in
      let row = of_width (Second Imm) hfma2_bf16 in
      Some (ins dt row (srcs @ by_lanes [ a; b ]))
    in
    match Ops.op u with
    | Op.Add -> sum 0
    | Op.Sub -> sum 1
    | Op.Mul ->
        let a, b = constant_last a b in
        let s, second = source16 b in
        let sources, minus_zero, read =
          if s = Reg then (Registers, 2, [ a; b ]) else (Second s, 1, [ a ])
        in
        let srcs = [ general a; second; rz; imm minus_zero ] in
        Some (ins dt (of_width sources hfma2_bf16) (srcs @ by_lanes read))
    | Op.Mulacc -> float_mulacc source16 by_lanes hfma2_bf16 dt u
    | _ -> None

  let truncated u =
    let dt = dtype u and x = nth u 0 in
    if bits dt = 16 then
      let wide = Ops.cast x Dtype.Float32 in
      Some (Ops.cast (Ops.alu wide Op.Trunc []) dt)
    else Some (ins dt (of_width (bits dt) trunc) [ general x ])

  let on_float u =
    match (Ops.op u, dtype u) with
    | Op.Neg, _ -> Some (negate_bits u)
    | Op.Trunc, _ -> truncated u
    | _, Dtype.Float32 ->
        on_floats u ~source ~sum:fadd ~product:fmul ~mulacc:ffma
    | _, Float64 ->
        on_floats u ~source:source64 ~sum:dadd ~product:dmul ~mulacc:dfma
    | _, Float16 ->
        on_floats u ~halves:by_lanes ~source:source16 ~sum:hadd2 ~product:hmul2
          ~mulacc:hfma2_f16
    | _, Bfloat16 -> on_bf16 u
    | _ -> None

  (* The function of bits that the comparison [c] finds to set one, or to set
     none, and which of the two: [lop3.ne] computes and tests them at once,
     where nothing else reads them. Those of a field are tested in their
     places. *)
  let tested ~is_read_once c =
    let { dt; a; b; holds } = comparison c in
    let is_test =
      Dtype.is_int dt
      && bits dt < 64
      && literal b = Some 0L
      && (holds = equal || holds = less + greater)
    in
    let of_bits () =
      let { Gpu.word; left; mask } = Gpu.field ~opens:is_read_once a in
      let in_place =
        if left > 0 then Int64.shift_right mask left
        else Int64.shift_left mask (-left)
      in
      if word != a || not (Gpu.is_extended a) then
        Some (( land ), general word, word32 in_place)
      else
        match bitwise ~is_read_once a with
        | Joined (f, a, b) -> Some (f, a, b)
        | Moved _ | Neither -> None
    in
    if is_test && is_read_once a then
      Option.map (fun f -> (f, holds = less + greater)) (of_bits ())
    else None

  (* The condition [c] as one that a reader of either side has by fewer
     instructions, with whether that holds where [c] fails. *)
  let sided ~is_read_once c =
    match tested ~is_read_once c with
    | Some (_, false) when is_read_once c ->
        let { a; b; _ } = comparison c in
        (Ops.alu a Op.Cmpne [ b ], true)
    | _ -> (c, false)

  (* [where c v x], for a float32 sum, product or multiply-add [v], is [v]'s
     instruction under a guard, written over [x], where nothing else reads
     either. Where [v] is read again, every thread computes it anyway. Where [x]
     is, by a loop's next step too, it would be copied first. Each takes as many
     instructions as a select, which waits less for [c]. *)
  let under_guard ~is_read_once readers u =
    let written ~unless c v x =
      let reads_x r = List.memq x (Ops.src r) in
      let is_of_x range = Ops.Nodes.mem range (Ops.ranges x) in
      let ends_here () =
        readers v = 1
        && readers x = List.length (List.filter reads_x [ u; c; v ])
        && List.for_all is_of_x (Ops.Nodes.to_list (Ops.ranges u))
      in
      let guarded v =
        let over row =
          let c, fails = sided ~is_read_once c in
          let guard = [ imm (Bool.to_int (unless <> fails)); general c ] in
          ins Float32 row ((general x :: Ops.src_without_body v) @ guard)
        in
        let held row = List.assq_opt row guarded_rows in
        Option.map over (Option.bind (row_of v) held)
      in
      if Ops.is_elementwise v && (not (Ops.is_literal x)) && ends_here () then
        Option.bind (on_float v) guarded
      else None
    in
    match (Ops.op u, Ops.src u) with
    | Op.Where, [ c; a; b ] when Dtype.equal (dtype u) Float32 && lanes u = 1
      -> (
        match written ~unless:false c a b with
        | Some _ as guarded -> guarded
        | None -> written ~unless:true c b a)
    | _ -> None

  (* Comparisons *)

  (* Two integers of 32 bits or fewer, extended to 32, and what the second
     is. *)
  let integer_sides a b =
    let s, b =
      match literal b with
      | Some _ -> source (Selection.wide b)
      | None -> (Reg, extended b)
    in
    (s, [ extended a; b ])

  (* What compares in 32 bits: its row alone, its row joined to a boolean, and
     the sides. *)
  let rec in_32_bits (c : comparison) =
    let { dt; a; b; _ } = c in
    match dt with
    | Dtype.Bfloat16 ->
        let wide x = Ops.cast x Dtype.Float32 in
        in_32_bits { c with dt = Float32; a = wide a; b = wide b }
    | Float32 ->
        let s, b = source b in
        let joined join = of_width (join, s) fsetp_joined in
        Some (of_width s fsetp, joined, [ general a; b ])
    | dt when Dtype.is_int dt && bits dt < 64 ->
        let s, sides = integer_sides a b in
        let joined join = of_width (join, (signed dt, s)) isetp_joined in
        Some (of_width (signed dt, s) isetp, joined, sides)
    | _ -> None

  let set ~is_read_once u =
    match tested ~is_read_once u with
    | Some (f, true) -> Some (of_table ~is_read_once Dtype.Bool lop3_ne f)
    | Some (_, false) | None -> None

  let compared u =
    let ({ dt; a; b; holds } as c) = comparison u in
    let of_ row srcs = Some (ins Dtype.Bool row (srcs @ [ imm holds ])) in
    match dt with
    | Dtype.Float64 ->
        let s, b = source64 b in
        of_ (of_width s dsetp) [ general a; b ]
    | Float16 -> of_ hsetp2 [ general a; general b ]
    | _ when bits dt = 64 ->
        let al, ah = halves a and (sl, bl), (sh, bh) = half_sources b in
        let low = of_width (false, sl) isetp in
        let low = ins Dtype.Bool low [ al; bl; imm holds ] in
        of_ (of_width (signed dt, sh) isetp_ex) [ ah; bh; low ]
    | _ -> Option.bind (in_32_bits c) (fun (row, _, sides) -> of_ row sides)

  (* Both or either of two booleans, by the compare that computes one of them
     where there is one. *)
  let joined u =
    let onto join other c =
      let c = comparison c in
      let of_ (_, joined, sides) =
        let srcs = sides @ [ general other; imm c.holds ] in
        ins Dtype.Bool (joined join) srcs
      in
      Option.map of_ (in_32_bits c)
    in
    let by join =
      match onto join (nth u 0) (nth u 1) with
      | Some _ as joined -> joined
      | None -> onto join (nth u 1) (nth u 0)
    in
    match Ops.op u with
    | Op.And | Op.Mul -> by Op.And
    | Op.Or | Op.Add -> by Op.Or
    | _ -> None

  (* A boolean that a compare is joined to takes no instruction of its own. *)
  let on_booleans ~is_read_once u =
    let opens x = is_read_once x && Option.is_none (joined x) in
    let of_ (table, nth_source) =
      let source i = Option.fold ~none:holds ~some:general (nth_source i) in
      ins Dtype.Bool plop3 [ source 0; source 1; source 2; imm table ]
    in
    match bitwise ~is_read_once u with
    | Joined (f, a, b) -> Some (of_ (looked_up ~is_read_once ~opens (f, a, b)))
    | Moved _ | Neither -> None

  let selected ~is_read_once u =
    let dt = dtype u and a = nth u 1 and b = nth u 2 in
    let c, fails = sided ~is_read_once (nth u 0) in
    let a, b = if fails then (b, a) else (a, b) in
    let choose dt a (s, b) = ins dt (of_width s sel) [ a; b; general c ] in
    if Dtype.is_bool dt then
      ins dt plop3 [ general c; general a; general b; imm chosen ]
    else if bits dt = 64 then of_halves dt (on_halves (choose Dtype.Uint32) a b)
    else
      match Selection.extremum u with
      | Some extremum when Dtype.is_int dt ->
          let a, b = constant_last a b in
          let s, sides = integer_sides a b in
          ins dt (of_width (extremum, (signed dt, s)) imnmx) sides
      | _ -> choose dt (general a) (source b)

  (* Conversions *)

  let converted u =
    let x = nth u 0 in
    let dt = dtype u and dx = dtype x in
    let w = bits dt and wx = bits dx in
    let through dt' = Ops.cast (Ops.cast x dt') dt in
    let number n = Ops.cconst dt (`Int (Bigint.of_int n)) in
    match (Dtype.is_float dx, Dtype.is_float dt) with
    | _ when Dtype.equal dt dx -> general x
    | _, true when Dtype.is_bool dx -> Ops.where x (number 1) (number 0)
    | _, false when Dtype.is_bool dx ->
        let x = of_bool (general x) in
        if w = 64 then of_halves dt (x, rz) else x
    | false, false when w = 64 && wx = 64 -> general x
    | false, false when w = 64 -> of_halves dt (halves u)
    | false, false -> if w > wx then extended x else low x
    | false, true ->
        let x = if wx = 64 then general x else extended x in
        ins dt (of_width (w, (signed dx, max 32 wx)) i2f) [ x ]
    | true, false when w < 32 -> through Dtype.Int32
    | true, false -> ins dt (of_width ((signed dt, w), wx) f2i) [ general x ]
    | true, true -> (
        match (dx, dt) with
        | Dtype.Float16, Dtype.Float32 -> ins dt f32_of_f16 [ general x ]
        | (Fp8e4m3 | Fp8e5m2), Float32 ->
            let half = ins Float16 (of_width dx f16_of_f8) [ general x ] in
            ins dt f32_of_f16 [ half ]
        | Bfloat16, Float32 ->
            let word, byte = Gpu.place x in
            let mask = Int64.shift_left (Gpu.ones 16) 16 in
            of_field dt { word; left = 16 - (8 * byte); mask }
        | Float32, Float16 -> ins dt f2fp_f16 [ rz; general x ]
        | Float32, Bfloat16 -> ins dt f2fp_bf16 [ rz; general x ]
        | _ -> ins dt (of_width (w, wx) f2f) [ general x ])

  let computed ~is_read_once u =
    let dt = dtype u in
    (* Two halves, which one instruction computes. *)
    let is_pair = lanes u = 2 && Dtype.mem dt Dtype.[ Float16; Bfloat16 ] in
    match Ops.op u with
    | Op.Cast when is_pair && Dtype.equal (dtype (nth u 0)) Float32 ->
        let half k = general (Selection.lane k (nth u 0)) in
        let row = if Dtype.equal dt Bfloat16 then f2fp_bf16 else f2fp_f16 in
        Some (ins dt row [ half 1; half 0 ])
    | _ when lanes u > 1 -> if is_pair then on_float u else None
    | Op.Cast -> Some (converted u)
    | Op.Where -> Some (selected ~is_read_once u)
    | _ when Dtype.is_bool dt ->
        List.find_map
          (fun by -> by u)
          [ set ~is_read_once; compared; joined; on_booleans ~is_read_once ]
    | _ when Dtype.is_float dt -> on_float u
    | _ when bits dt = 64 -> on_integers64 u
    | _ ->
        List.find_map
          (fun by -> by u)
          [ rotated; on_bits ~is_read_once; on_integers ]

  (* What a jump reads, which gives the boolean [c]: the instruction that
     computes [c], if one does, or a copy. None computes a cast. *)
  let test_of ~is_read_once c =
    let is_computed = Ops.is_elementwise c && not (is Op.Cast c) in
    let computing = if is_computed then computed ~is_read_once c else None in
    let row, srcs =
      match
        Option.map (fun u -> (row_of u, Ops.src_without_body u)) computing
      with
      | Some (Some row, srcs) -> (row, srcs)
      | _ -> (plop3, [ general c; holds; holds; imm first ])
    in
    ins ~regs:[ test ] Dtype.Void row srcs

  (* The jump to [place] where the boolean [c] holds, or where it fails. *)
  let jump ~is_read_once ~holds c place =
    let c, fails = sided ~is_read_once c in
    let unless = imm (Bool.to_int (holds = fails)) in
    ins Dtype.Void (of_width true bra)
      [ place; unless; test_of ~is_read_once c ]

  (* Threads *)

  let index_of u =
    let register =
      match Gpu.index u with Thread n -> tid + n | Block n -> ctaid + n
    in
    ins (dtype u) s2r [ imm register ]

  (* Seeds: those of any GPU, and a power of two's. *)

  let exp2 = "exp2"

  let seeds =
    let named x = Ops.ins ~dtype:(dtype x) x exp2 [] in
    { Gpu.seeds with exp2 = Some named }

  (* The estimate of a float64 is the high half of its result, whose low half is
     zeros. *)
  let seeded (seed, x) =
    let estimate, of_high =
      match (seed : Gpu.seed) with
      | Reciprocal -> (rcp, rcp64h)
      | Reciprocal_sqrt -> (rsq, rsq64h)
    in
    let dt = dtype x in
    if bits dt = 64 then
      of_halves dt (rz, ins Dtype.Uint32 of_high [ snd (halves x) ])
    else ins dt estimate [ general x ]

  (* A product of a tensor core, whose operands and sum are in runs. *)
  let product u =
    match Ops.arg u with
    | Ops.Wmma { dims = 8, 16, k; dtype_in; _ } ->
        let row = of_width (dtype_in, k, dtype u) products in
        Some (ins (dtype u) row (List.map general (Ops.src u)))
    | _ -> None

  (* Launches

     A launch jumps to the program that a block runs. The program's code is as
     it is alone, but for what differs by launch: where its arguments start, by
     which it loads them, and its indices, which the launch puts in registers
     past the program's own. Members of one program then share its code. *)

  let taken_by = Gpu.past ~from:0 ~until:zero

  (* The jump to a program, by which its caller's thread ends there. *)
  let enter u =
    match Ops.src_without_body u with
    | [] -> u
    | start :: indices ->
        let first = taken_by (Ops.body u) in
        let given k x =
          Isa.copy ~reg:(Isa.one_of [ Isa.reg (first + k) ]) (general x)
        in
        let at, before = Ops.with_deps start in
        let from, at =
          if Ops.is_literal at then (Imm, imm (Int64.to_int (integer at)))
          else (Reg, general at)
        in
        let start =
          ins Dtype.Uint32 (of_width from mov) [ at; ordered rz before ]
        in
        ins Dtype.Void (of_width false bra)
          (Lines.code_of u :: List.mapi given (start :: indices))

  let own places u =
    match Ops.op u with
    | Op.Param ->
        (* A buffer's is its address, whatever its elements are. *)
        let is_scalar = Ops.addrspace u = Some Dtype.Alu in
        let dt = if is_scalar then dtype u else Dtype.Uint64 in
        Some (of_constants dt (places.param u))
    | Op.Special -> Some (index_of u)
    | Op.Barrier ->
        (* A store last among an instruction's sources is a compare it reads. *)
        let wait row before = ins Dtype.Void row [ ordered rz before ] in
        let before = Ops.src u in
        let before = if places.copies then [ wait commit before ] else before in
        Some (wait bar_sync before)
    | Op.Call when Lines.calls_program u -> Some (enter u)
    | Op.Call when Isa.code u = Some exp2 ->
        Some (ins (dtype u) ex2 (List.map general (Ops.src_without_body u)))
    | Op.Call -> Option.map seeded (Gpu.seed u)
    | Op.Wmma -> product u
    (* An address reads its place. *)
    | Op.Buffer -> Some places.shared.segment
    | _ -> None

  (* Two halves at once

     The instructions on halves compute two. Where a stack reads two results of
     one operation side by side, one instruction computes both, and their
     operands are put side by side instead, by the same rule, where that takes
     fewer lines. A result that something else reads too is computed alone: all
     that it is computed from would be computed twice. *)
  let by_two ~is_read_once =
    let known = Ops.Tbl.create 64 in
    let are_alike a b =
      Ops.op a = Ops.op b
      && Dtype.equal (dtype a) (dtype b)
      && Dtype.mem (dtype a) Dtype.[ Float16; Bfloat16 ]
      && lanes a = 1
      && lanes b = 1
    in
    let is_float32 u = Dtype.equal (dtype u) Dtype.Float32 in
    (* What [a] and [b] negate, if they are negations that one node reads. *)
    let negated a b =
      let is_own x = is Op.Neg x && is_read_once x in
      if is_own a && is_own b then Some (nth a 0, nth b 0) else None
    in
    let rec are_paired a b =
      a != b && are_alike a b && is_read_once a && is_read_once b
      &&
      match Ops.op a with
      | Op.Cast -> is_float32 (nth a 0) && is_float32 (nth b 0)
      | Op.Add | Op.Sub | Op.Mul | Op.Mulacc ->
          (* The pair saves an instruction and a permutation. *)
          let lines = List.map2 joining (Ops.src a) (Ops.src b) in
          List.fold_left ( + ) 0 lines < 2
      | _ -> false
    and is_paired a b =
      match List.assq_opt b (Ops.Tbl.listed known a) with
      | Some answer -> answer
      | None ->
          let answer = are_paired a b in
          Ops.Tbl.push known a (b, answer);
          answer
    (* The lines that [a] and [b] take side by side beyond those that they take
       apart: a permutation, but where they lie so already. Apart, a constant
       takes none, nor does a multiply-add's negation, where each takes one to
       be put in a register, or one for two constants. The upper half of a
       register takes a shift apart, which is there anyway for another
       reader. *)
    and joining a b =
      let taken x = Bool.to_int (Ops.is_literal x || is Op.Neg x) in
      let (v, i), (w, j) = (Gpu.place a, Gpu.place b) in
      let shift x at = Bool.to_int (at > 0 && is_read_once x) in
      let shifts = shift a i + shift b j in
      match negated a b with
      | _ when a == b -> 0
      | _ when (v == w && i = 0 && j = 2) || is_paired a b -> -shifts
      | Some (a, b) -> joining a b
      | None when Ops.is_literal a && Ops.is_literal b -> 1
      | None when taken a + taken b > 0 -> 1 + taken a + taken b
      | None -> 1 - shifts
    in
    let rec side_by_side a b =
      match (literal a, literal b, negated a b) with
      | _ when a == b -> a
      | Some low, Some high, _ ->
          let bits x = Int64.logand x 0xffffL in
          let word = Int64.(logor (bits low) (shift_left (bits high) 16)) in
          let word = Ops.const ~dtype:Uint32 (`Int (Bigint.of_int64 word)) in
          Ops.bitcast (Shape.stack [ word ]) (dtype a)
      | _, _, Some (a, b) -> Ops.alu (side_by_side a b) Op.Neg []
      | _ -> Shape.stack [ a; b ]
    in
    let rec paired = function
      | a :: b :: rest when is_paired a b ->
          (* A conversion reads two registers, and is given both. *)
          let join a b =
            if is_float32 a then Shape.stack [ a; b ] else side_by_side a b
          in
          let src = List.map2 join (Ops.src a) (Ops.src b) in
          let both = Ops.replace a ~src in
          Lanes.at both [ 0 ] :: Lanes.at both [ 1 ] :: paired rest
      | a :: b :: rest -> a :: b :: paired rest
      | rest -> rest
    in
    paired

  let selection sink =
    let is_copy u = Option.is_some (Cuda_plan.async_bytes u) in
    let places =
      {
        param = places sink;
        shared = Gpu.shared sink;
        copies = List.exists is_copy (Ops.toposort ~calls:Skip sink);
      }
    in
    let readers = Selection.readers sink in
    let is_read_once x = readers x = 1 in
    let paired = by_two ~is_read_once in
    {
      Lines.name = "NVIDIA";
      as_c = "GPU_RENDERERS=CUDA";
      rows = by_name;
      loaded = loaded places;
      stored = stored places;
      indexed;
      reinterpreted;
      computed =
        (fun u ->
          match under_guard ~is_read_once readers u with
          | Some _ as guarded -> guarded
          | None when is Op.Stack u ->
              Some (packed (dtype u) (paired (Ops.src u)))
          | None -> computed ~is_read_once u);
      jump = jump ~is_read_once;
      own = own places;
    }

  (* Lists *)

  let is_predicate r =
    let n = (Ops.param_arg_of r).slot in
    predicate 0 <= n && n <= always

  let move x r =
    let ins row srcs = ins ~regs:[ r ] (dtype x) row srcs in
    match (is_predicate (Isa.rdef x), is_predicate r) with
    | false, false -> ins (of_width Reg mov) [ x ]
    | true, false -> ins (of_width Reg iadd_carried) [ rz; rz; x; as_is ]
    | false, true -> ins (of_width (false, Imm) isetp) (x :: from_zero)
    | true, true -> ins plop3 [ x; holds; holds; imm first ]

  let set : _ Lines.set =
    {
      row_of;
      general = general_file;
      choices =
        (fun operand ->
          match operand.Word.kind with
          | Rd units -> runs units
          | Pd -> predicate_file
          | _ -> general_file);
      buffer_choices = (fun u -> registers_of (dtype u) (lanes u));
      is_read_in_place =
        (fun u ->
          match row_of u with
          | Some { operands = { kind = Target; _ } :: _; _ } ->
              not (Lines.calls_program (nth u 1))
          | _ -> dtype u = Dtype.Void && Isa.regs u <> []);
      reserve = Gpu.reserve;
      unit_bytes = Fun.const 4;
      frame_address =
        (fun at ->
          ins Dtype.Uint32 (of_width Imm iadd3)
            [ stack_pointer; imm at; rz; as_is ]);
      move;
    }

  (* The threads that enter a loop or a branch that some leave before others are
     kept in a convergence register, which nothing stores elsewhere. *)
  let convergence_file = List.init 16 (fun n -> Isa.reg (convergence n))

  let enter place =
    ins ~regs:[ Isa.one_of convergence_file ] Dtype.Uint32 bssy [ place ]

  let leave entry = ins Dtype.Void bsync [ entry ]

  let spill at r =
    ins Dtype.Void (of_width (B32, false) stl) [ stack_pointer; imm at; r ]

  let fill at r =
    ins ~regs:[ r ] (dtype r)
      (of_width (B32, false) ldl)
      [ stack_pointer; imm at ]

  (* The top of a thread's stack is a constant. The frame is below it. *)
  let stack_top = 0x28

  let framed (ctx : Isa.linear_ctx) lines =
    let frame = Gpu.frame ctx in
    let bytes = Gpu.bytes Private frame in
    let into row srcs = ins ~regs:[ stack_pointer ] Dtype.Uint32 row srcs in
    let enter =
      if bytes = 0 then []
      else
        [
          into (of_width Const mov) [ imm stack_top ];
          into (of_width Imm iadd3) [ stack_pointer; imm (-bytes); rz; as_is ];
        ]
    in
    frame @ enter @ lines @ [ ins Dtype.Void exit [ rz ] ]

  let arguments ~label (row : row) srcs =
    let of_node kind u =
      match kind with
      | Rd _ | R _ | Pd | P | Bd | B ->
          Register (Ops.param_arg_of (Isa.rdef u)).slot
      | Target -> Label (label u)
      | _ -> Immediate (Int64.to_int (integer u))
    in
    let argument { Word.kind; _ } = function
      | [] -> None
      | u :: srcs -> Some (of_node kind u, srcs)
    in
    Lines.arguments argument row srcs

  (* Past 128 KiB of lines threads wait for their instructions, those that they
     skip among them. *)
  let aside =
    let guarded = of_width true bra in
    let turned jump place =
      match (row_of jump, Ops.src_without_body jump) with
      | Some row, _ :: unless :: test when row == guarded ->
          let unless = imm (1 - Int64.to_int (integer unless)) in
          Ops.replace jump ~src:(Ops.body jump :: place :: unless :: test)
      | _ -> invalid_arg "a branch has no jump past it"
    in
    let always place = ins Dtype.Void (of_width false bra) [ place ] in
    { Lines.turned; always }

  (* The registers past the program's own: where its arguments start, then its
     indices, in their order, then a pair for an address among its arguments. *)
  let past_own prg =
    let start = taken_by prg in
    let indices = List.length (Gpu.indices prg) in
    (start, Helpers.round_up (start + 1 + indices) 2)

  let entered place lines =
    let prg = Ops.body place in
    let start, pair = past_own prg and given = List.map fst (Gpu.indices prg) in
    let index from =
      let is_read = function
        | Gpu.Thread n -> from = tid + n
        | Block n -> from = ctaid + n
      in
      let is_index first = from >= first && from < first + 3 in
      match List.find_index is_read given with
      | Some k -> (of_width Reg mov, Register (start + 1 + k))
      | None when is_index tid || is_index ctaid ->
          (of_width Imm mov, Immediate 0)
      | None -> invalid_arg "a launch passes its programs no such register"
    in
    let loaded w d at =
      Ins (of_width w ldc, [ d; Register start; Immediate at ])
    in
    let wide row =
      let is_row is_signed =
        row == of_width (is_signed, Third Const) imad_wide
      in
      List.find_opt is_row signedness
      |> Option.map (fun is_signed -> of_width (is_signed, Registers) imad_wide)
    in
    let is_argument { Word.kind; _ } = function
      | Immediate at -> kind = Constant && at >= params_at
      | _ -> false
    in
    (* The rows that selection reads an argument by. *)
    let line = function
      | Ins (row, [ d; Immediate from ]) when row == s2r ->
          let row, x = index from in
          [ Ins (row, [ d; x ]) ]
      | Ins (row, _) when List.exists (fun (_, r) -> r == row) ldc ->
          invalid_arg (row.name ^ " may read a launch's argument")
      | Ins (row, args) when List.exists2 is_argument row.operands args -> (
          match (args, wide row) with
          | [ d; Immediate at ], _ when row == of_width Const mov ->
              [ loaded B32 d at ]
          | [ d; a; b; Immediate at ], Some sum ->
              let from = Register pair in
              [ loaded B64 from at; Ins (sum, [ d; a; b; from ]) ]
          | _ -> invalid_arg (row.name ^ " cannot read a launch's argument"))
      | line -> [ line ]
    in
    List.concat_map line lines

  let joins prg =
    let _, pair = past_own prg in
    let is_barrier u =
      match row_of u with Some row -> row == bar_sync | None -> false
    in
    let may_have = Gpu.may_have ~is_barrier prg in
    fun ~threads -> pair + 2 <= registers_left ~threads && may_have ~threads

  let listing = Lines.listing ~aside ~entered ~row_of ~arguments

  let asm prg lines =
    let stack_bytes = Gpu.bytes Private lines in
    let shared_bytes = Gpu.bytes Local lines in
    let lines = listing lines in
    let info =
      match Ops.arg prg with
      | Ops.Program info -> info
      | _ -> invalid_arg "no program"
    in
    let entry =
      {
        Rig_nv_abi.Cubin.registers = registers lines + kept_by_processor;
        stack_bytes;
        shared_bytes;
        params = Gpu.argument_sizes prg;
      }
    in
    let sm = Cuda_plan.capability info.target in
    Rig_nv_abi.Cubin.of_code ~sm ~name:Renderer.symbol entry
      (assemble (settle lines))

  (* What takes no fixed time has a typical one: that of global memory, or of
     anything nearer. A copy is a move. 200 or 800 for [global] leave 200
     recorded kernels as fast on an RTX 5000 Ada, within 1% in the mean. *)
  let latency =
    let global = 400 and nearer = 30 in
    let is_global row = List.exists (fun (_, r) -> r == row) ldg in
    fun u ->
      let row = row_of u in
      let time =
        Option.fold row ~none:Alu ~some:(fun (r : row) -> r.code.time)
      in
      let use = if Dtype.is_bool (Ops.dtype u) then Flag time else Plain time in
      match need Read_after_write use None with
      | Settle.Cycles n -> n
      | Finished _ when Option.fold row ~none:false ~some:is_global -> global
      | Finished _ -> nearer

  (* A warp's accesses take turns on its way to memory: 2 cycles for each
     register a thread that one loads or stores, by the processor's clock on an
     RTX 5000 Ada, one warp alone, for loads of neighbouring values.

     A global load that the cache has goes in parts of as many threads as 128
     bytes hold. A part takes 2 cycles for each line of 128 bytes that its
     threads touch, and a load at least 4: 64 where each thread has a line of
     its own. One that misses takes 6, 10 and 23 cycles for 4, 8 and 16 bytes
     while all processors ask, and a copy into shared memory takes 6. Stores
     take up to 6 cycles more than counted here, global ones of 16 bytes up to
     9. To count the 4 for each global load makes five kernels it moves most no
     faster, and one 2% slower.

     The warps of a processor also share a port at most twice as wide: once they
     ask for all of its time it bounds them, in whatever order. *)
  let busy =
    let registers ((w, _), row) =
      let _, _, registers = width w in
      (row, registers)
    in
    let accesses = List.map registers (lds @ ldg @ sts @ stg) in
    fun u ->
      let registers =
        Option.bind (row_of u) (fun r -> List.assq_opt r accesses)
      in
      2 * Option.value registers ~default:0

  (* The sources of the words of 32 bits, which keep them for each other
     ([takes_kept]). A compare is left out: compares in a row fill the few
     predicates. *)
  let kept u =
    let operand { Word.kind; _ } = function
      | [] -> None
      | u :: nodes -> Some ((kind, u), nodes)
    in
    let source = function
      | R (_, slot), s when not (Ops.is Op.Buffer s) -> Some (slot, s)
      | _ -> None
    in
    match row_of u with
    | Some ({ code = { time = Alu | Fma; _ }; _ } as row)
      when not (Dtype.is_bool (Ops.dtype u)) ->
        Lines.arguments operand row (Lines.nodes row u)
        |> List.filter_map source
    | _ -> []

  (* A quarter of a processor runs up to [most_groups] and has
     [quarter_registers] for each thread of a group, which takes them by
     [registers_step]. Among a thread's is the stack pointer, which no file
     holds. *)
  let most_groups = 12
  let quarter_registers = 512
  let registers_step = 8

  (* The most processors of a chip that runs these instructions, among which a
     launch shares its workgroups: the 144 of the full AD102 (NVIDIA Ada GPU
     Architecture, Ada AD102 GPU). One value serves all the set's architectures,
     so that a kernel's code is the same for every card. The full GA100 has 128
     (NVIDIA A100 Tensor Core GPU Architecture). *)
  let most_processors = 144
  let quarters = 4
  let threads_in_step = 32

  let room lines ~workgroups ~threads = function
    | [ _; _; general ] ->
        let kept = 1 + kept_by_processor in
        let registers = Helpers.round_up (general + kept) registers_step in
        let shared_bytes = Gpu.bytes Local lines in
        let at_once =
          Int.max 1 (Rig_nv_abi.Launch.max_blocks ~shared_bytes)
          |> Int.min (Helpers.ceildiv workgroups most_processors)
        in
        let given = at_once * Helpers.ceildiv threads threads_in_step in
        let groups =
          Int.min most_groups (quarter_registers / registers)
          |> Int.min (Helpers.ceildiv given quarters)
          |> Int.max 1
        in
        let most = quarter_registers / groups in
        [ max_int; max_int; most - (most mod registers_step) - kept ]
    | _ -> invalid_arg "held registers are not of the set's three files"

  let isa =
    let files threads =
      let most = registers_left ~threads in
      let has r = (Ops.param_arg_of r).slot < most in
      let registers = List.filter has general_file in
      let general = { Isa.registers; overflow = Frame; banks } in
      (* The registers that threads meet by are made only as a list is readied
         for allocation. None else is in their file, so a list made before then
         counts the others right. *)
      [
        { Isa.registers = convergence_file; overflow = Refused; banks = 1 };
        { registers = predicate_file; overflow = Into general; banks = 1 };
        general;
      ]
    in
    Lines.isa ~reads_lanes:false ~any_length:false ~selection ~guards:true
      ~meeting:(Some { enter; leave; waits = true })
      ~files ~spill ~fill ~framed
      ~pace:(Waits { latency; busy; kept; room })
      ~joins ~asm set

  let extra_matcher =
    Ops.Pattern_matcher.concat
      [
        Decomp_op.pm_defined_shift;
        Gpu.pm_held_floats Dtype.fp8_ocp;
        Decomp_dtype.pm_through_float32 Dtype.[ Bfloat16; Float16 ];
        pm_stacked_lanes;
      ]

  let renderer (target : Helpers.Target.t) =
    let sm = Cuda_plan.capability target in
    if not (List.mem sm [ 80; 86; 87; 89 ]) then
      Printf.ksprintf failwith
        "kernels in NVIDIA instructions need a compute capability of 8.0, 8.6, \
         8.7 or 8.9, and this one is %s: NVRTC compiles for it once \
         GPU_RENDERERS is unset"
        target.arch;
    Cuda_plan.renderer ~name:"NVIDIA" ~staging:Async ~launch_members:64 ~seeds
      ~extra_matcher ~operations:Gpu.operations
      ~render:(fun lines -> print (settle (listing lines)))
      ~output:(Instructions isa) target
end

let set = Helpers.once (fun () : (module S) -> (module Make ()))

let rows () =
  let (module Set) = set () in
  Set.rows

let settle lines =
  let (module Set) = set () in
  Set.settle lines

let renderer target =
  let (module Set) = set () in
  Set.renderer target
