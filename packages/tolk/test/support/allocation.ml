open Tolk
module Tbl = Ops.Tbl
module Ints = Set.Make (Int)
module Places = Map.Make (Int)

exception Broken of string

let broken fmt = Printf.ksprintf (fun s -> raise (Broken s)) fmt

(* Lists

   Allocation keeps the lines of a list, writes fills before them and spills
   after them, and leaves a [Noop] for a copy whose registers became one and for
   an instruction of constants, which fills a register where one is needed. *)

type source = Slot of int | Constants of Ops.t

type move =
  | Fill of source * Ops.t
  | Spill of int * Ops.t
  | From_memory of source * Ops.t * int

(* Places

   A place is a physical unit or a slot of the frame. It holds the values of a
   set of registers. A unit of a file that another overflows into is a place for
   what that one has no room for. *)

let slot r = (Ops.param_arg_of r).slot
let in_register p = 2 * slot p
let in_slot s = (2 * s) + 1
let is_register place = place mod 2 = 0

(* Where a filled value comes from: a place it was stored in, another register
   of its own file, or an instruction of constants that any line can run
   again. *)
type from = Place of int | Beside of Ops.t | Made of Ops.t

let from_of = function Slot s -> Place (in_slot s) | Constants x -> Made x

(* The fills of a line are from a place to a unit, and its spills from a unit to
   a place. *)
type line = {
  before : Ops.t;
  after : Ops.t;
  fills : (from * Ops.t) list;
  spills : (int * Ops.t) list;
}

type block = Line of int | Loop of Ops.t * block list

let is_call = Ops.is Op.Call
let operands u = if is_call u then Ops.src_without_body u else []

(* What an instruction of constants alone computes, whatever its register.
   [is_fixed] holds for the physical registers that no line writes. *)
let constants ~is_fixed u =
  let is_constant x =
    Ops.is_literal x || Ops.is Op.Binary x || (Ops.is Op.Buffer x && is_fixed x)
  in
  match List.map Ops.without_after (operands u) with
  | x :: rest
    when (not (Isa.is_copy u))
         && Ops.dtype u <> Void
         && List.for_all is_constant (x :: rest) ->
      let code = Option.get (Isa.code u) in
      Some (Ops.ins ~dtype:(Ops.dtype u) x code rest)
  | _ -> None

(* A copy from a file into the one it overflows into, or back: the slots of the
   first registers of the two files. [unit r] is a physical unit that the unit
   [r] may be. *)
let crossing (isa : Isa.t) ~unit u =
  let file r =
    List.find_opt (fun (f : Isa.file) -> List.memq r f.registers) (isa.files 1)
  in
  let key (f : Isa.file) = slot (List.hd f.registers) in
  let into (from : Isa.file) (f : Isa.file) =
    match from.overflow with Into next -> key next = key f | _ -> false
  in
  match (operands u, Isa.regs u) with
  | [ s ], [ d ] when Isa.is_copy u -> (
      let file x = Option.bind (Option.bind (Isa.vdef x) unit) file in
      match (file s, file d) with
      | Some s, Some d when into s d -> Some (`Down (key s, key d))
      | Some s, Some d when into d s -> Some (`Up (key s, key d))
      | _ -> None)
  | _ -> None

let opens_loop u = Ops.is Op.Range u || Ops.is Op.If u

(* A loop ends at the line that reads its range, and a branch at the one that
   reads its If. *)
let ends_loop u = List.exists opens_loop (Ops.src u)

let rec while_some f = function
  | [] -> []
  | x :: rest -> (
      match f x with Some y -> y :: while_some f rest | None -> [])

(* The lines of [after] by those of [before] they come of.

   A fill or a spill between two files is a copy, and so is a line of the list
   that moves a value between them. The spills of a line follow it, each of a
   unit that it writes or that one of them does. A copy is one if those after
   it, up to the next line that is none, still hold the list's in their order.
   The fills of a copy between files go another way than it does. The end of a
   loop puts registers back by copies within a file too. *)
let lines_of isa ~constants ~unit move before after =
  let of_list = crossing isa ~unit in
  let given = crossing isa ~unit:Option.some in
  let rec holds ways found =
    match (ways, found) with
    | [], _ -> true
    | _, [] -> false
    | way :: rest, way' :: found ->
        holds (if way = way' then rest else ways) found
  in
  let copied u = Option.get (Isa.vdef (List.hd (operands u))) in
  let fill ~at_end u =
    let noted = function Fill (s, r) -> Some (from_of s, r) | _ -> None in
    match (List.find_map noted (move u), given u) with
    | (Some _ as fill), _ -> fill
    | None, Some (`Up _) -> Some (Place (in_register (copied u)), Isa.rdef u)
    | None, None when at_end && Isa.is_copy u ->
        Some (Beside (copied u), Isa.rdef u)
    | _ -> None
  in
  (* A line of constants looks like a fill, and has none that does. *)
  let rec fills ~at_end ~is_constant way = function
    | u :: rest as after when way = None || given u <> way -> (
        match fill ~at_end u with
        | Some (Made _, _) when is_constant -> ([], after)
        | Some fill ->
            let found, after = fills ~at_end ~is_constant way rest in
            (fill :: found, after)
        | None -> ([], after))
    | after -> ([], after)
  in
  let is_move u = move u <> [] || given u <> None in
  let spill ~before ~rest u =
    let noted = function Spill (s, r) -> Some (in_slot s, r) | _ -> None in
    let is_extra () =
      let moves = while_some (fun u -> if is_move u then Some u else None) in
      holds (while_some of_list before) (List.filter_map given (moves rest))
    in
    match (List.find_map noted (move u), given u) with
    | (Some _ as spill), _ -> spill
    | None, Some (`Down _) when is_extra () ->
        Some (in_register (Isa.rdef u), Isa.rdef (List.hd (operands u)))
    | _ -> None
  in
  let rec spills ~before written after =
    match after with
    | u :: rest -> (
        match spill ~before ~rest u with
        | Some (place, p) when List.mem (in_register p) written ->
            let written = List.filter (( <> ) (in_register p)) written in
            let found, after = spills ~before (place :: written) rest in
            ((place, p) :: found, after)
        | _ -> ([], after))
    | [] -> ([], [])
  in
  let written u =
    let units r =
      List.init (Isa.units r) (fun k -> in_register (Isa.part r k))
    in
    List.concat_map units (Isa.regs u)
  in
  let rec go acc before after =
    match before with
    | [] when after = [] -> List.rev acc
    | [] -> broken "allocation added or dropped a line"
    | u :: before -> (
        let is_constant = Option.is_some (constants u) in
        let at_end = ends_loop u in
        let fills, after = fills ~at_end ~is_constant (of_list u) after in
        if fills <> [] && Isa.is_label u then
          broken "a fill before a label, which a jump to it doesn't run";
        match after with
        | [] -> broken "allocation added or dropped a line"
        | u' :: after ->
            let spills, after = spills ~before (written u') after in
            go ({ before = u; after = u'; fills; spills } :: acc) before after)
  in
  Array.of_list (go [] before after)

(* A loop is the lines after its range, to the one that reads the range, and a
   branch those after its If, which the jump before it can skip. *)
let is_branch = Ops.is Op.If

(* The first and last line of each loop that is no branch, inner ones first. *)
let rec repeated blocks =
  let rec lines = function
    | Line i -> [ i ]
    | Loop (_, body) -> List.concat_map lines body
  in
  let of_block = function
    | Line _ -> []
    | Loop (range, body) when is_branch range -> repeated body
    | Loop (_, body) as loop ->
        let lines = lines loop in
        repeated body @ [ (List.hd lines, List.hd (List.rev lines)) ]
  in
  List.concat_map of_block blocks

let blocks lines =
  let last = Tbl.create 8 in
  let read i s = if opens_loop s then Tbl.replace last s i in
  Array.iteri (fun i l -> List.iter (read i) (Ops.src l.before)) lines;
  let rec upto i stop =
    if i > stop then []
    else
      let u = lines.(i).before in
      if opens_loop u then
        let last = Tbl.find last u in
        Line i :: Loop (u, upto (i + 1) last) :: upto (last + 1) stop
      else Line i :: upto (i + 1) stop
  in
  upto 0 (Array.length lines - 1)

(* Threads part at a loop or branch that names the place where they meet. *)
let check_threads ~together lines blocks =
  let rec check ~parted = function
    | Line i ->
        if parted && together lines.(i).before then
          broken "line %d is for all threads, and some may not run it" i
    | Loop (u, body) ->
        let parted = parted || List.compare_length_with (Ops.src u) 3 = 0 in
        List.iter (check ~parted) body
  in
  List.iter (check ~parted:false) blocks

(* The registers a line writes, each with its choices. *)
let stated (isa : Isa.t) u =
  let named (d : Isa.defined) = (d.name, d.choices) in
  if is_call u || Ops.is Op.Buffer u then List.map named (Isa.defined isa u)
  else []

(* A unit a line writes: the units it may be, which register of the line it is
   of, its place in that register, and whether that register is of one unit. *)
type def = { r : Ops.t; cs : Ops.t list; k : int; alone : bool }

(* [f], run once for each node. *)
let once f =
  let found = Tbl.create 64 in
  fun u ->
    match Tbl.find_opt found u with
    | Some x -> x
    | None ->
        let x = f u in
        Tbl.replace found u x;
        x

(* [f], run once for each list, of which the registers of a file share few. *)
let once_a_list f =
  let found = ref [] in
  fun l ->
    match List.assq_opt l !found with
    | Some x -> x
    | None ->
        let x = f l in
        found := (l, x) :: !found;
        x

let written_units stated units =
  let from =
    once_a_list (fun choices ->
        let at = Hashtbl.create 4 in
        fun k ->
          match Hashtbl.find_opt at k with
          | Some cs -> cs
          | None ->
              let cs = List.map (fun c -> Isa.reg (slot c + k)) choices in
              Hashtbl.replace at k cs;
              cs)
  in
  fun u ->
    let of_register k (r, choices) =
      let first = Units.offset r and units = units r in
      let alone = match choices with c :: _ -> Isa.units c = 1 | [] -> true in
      let unit j r =
        let cs = from choices (first + j) in
        { r; cs; k; alone }
      in
      List.mapi unit units
    in
    List.concat (List.mapi of_register (stated u))

(* The lines whose fills change once each fill that stands early is back at its
   reader, with those they have then, and whether one came back there. The
   reader is the first line from the fill on that names its register, or the
   last of its block, where a loop puts back what it started with. *)
let at_readers lines =
  let is_bound u = Isa.is_label u || opens_loop u || ends_loop u in
  let units r = List.init (Isa.units r) (Isa.part r) in
  let names p l =
    let u = l.after in
    let read = List.filter_map Isa.vdef (operands u) in
    let registers = if is_call u then Isa.regs u @ read else [] in
    let copies = function
      | Place place, _ -> place = in_register p
      | Beside p', _ -> p' == p
      | Made _, _ -> false
    in
    List.exists (fun r -> List.memq p (units r)) registers
    || List.exists copies l.fills
  in
  let last = Array.length lines - 1 in
  let rec reader p i =
    if i = last || names p lines.(i) || is_bound lines.(i).before then i
    else reader p (i + 1)
  in
  let fills = Array.make (Array.length lines) [] in
  let changed = ref [] and joined = ref [] in
  let lower i l =
    let place ((_, p) as fill) =
      let j = reader p i in
      if j > i then begin
        changed := i :: j :: !changed;
        joined := j :: !joined
      end;
      fills.(j) <- fill :: fills.(j)
    in
    List.iter place l.fills
  in
  Array.iteri lower lines;
  List.sort_uniq Int.compare !changed
  |> List.map (fun i -> (i, List.rev fills.(i), List.mem i !joined))

let is_merged l = Isa.is_copy l.before && Ops.is Op.Noop l.after
let is_gone l = is_call l.before && Ops.is Op.Noop l.after

(* The branch a line jumps past, whose If reads the place it jumps to. *)
let skipped_by ~branch_of u =
  match operands u with
  | place :: _ when not (Isa.is_label u) -> branch_of place
  | _ -> None

(* The compare whose flags a line reads: its last operand, of no type. *)
let compare_of u =
  match List.rev (operands u) with
  | c :: _
    when is_call c
         && Ops.dtype c = Void
         && not (Isa.is_label c || Isa.is_label u) ->
      Some c
  | _ -> None

(* A last operand of no type is a compare, listed before each of its readers and
   nowhere else. A store there that is also listed where it stands runs
   twice. *)
let check_compares lines =
  let compares = Tbl.create 16 in
  let rec check i = function
    | u :: rest ->
        let is_read =
          match rest with
          | next :: _ -> Option.equal ( == ) (compare_of next) (Some u)
          | [] -> false
        in
        if is_call u then begin
          if Tbl.find_opt compares u = Some (not is_read) then
            broken "line %d is listed in its place and as a compare" i;
          Tbl.replace compares u is_read
        end;
        check (i + 1) rest
    | [] -> ()
  in
  check 0 lines

(* A register's number in messages. *)
let name r =
  if Ops.is Op.Param r || Ops.is Op.Buffer r then slot r else Ops.hash r

(* Registers

   A register here is a unit. Those merged are one, named by one number, and may
   take the units that each may. *)

let same_choices cs cs' = cs == cs' || List.equal ( == ) cs cs'

let registers_of written units lines =
  let one_with = Tbl.create 16 and choices = Tbl.create 64 in
  let allowed = Tbl.create 16 in
  let rec root r =
    match Tbl.find_opt one_with r with Some r -> root r | None -> r
  in
  let state { r; cs; _ } =
    match Tbl.find_opt choices r with
    | Some cs' when not (same_choices cs cs') ->
        broken "r%d is given two lists of choices" (name r)
    | _ -> Tbl.replace choices r cs
  in
  Array.iter (fun l -> List.iter state (written l.before)) lines;
  let allowed_of r =
    match Tbl.find_opt allowed r with
    | Some cs -> cs
    | None -> Tbl.find choices r
  in
  let merge l =
    if is_merged l then
      let s =
        match units (Option.get (Isa.vdef (List.hd (operands l.before)))) with
        | [ s ] -> s
        | _ -> broken "a copy of several units became one"
      and d = (List.hd (written l.before)).r in
      let s = root s and d = root d in
      let both =
        List.filter (Fun.flip List.memq (allowed_of d)) (allowed_of s)
      in
      if both = [] then
        broken "r%d and r%d are one and may not take the same" (name s) (name d)
      else if s != d then begin
        Tbl.replace one_with d s;
        Tbl.replace allowed s both
      end
  in
  Array.iter merge lines;
  (choices, root, fun r -> allowed_of (root r))

(* What places hold *)

let at held place =
  Option.value (Places.find_opt place held) ~default:Ints.empty

let at_register held p = at held (in_register p)

let meet =
  let both _ a b =
    match (a, b) with
    | Some a, Some b ->
        let ns = Ints.inter a b in
        if Ints.is_empty ns then None else Some ns
    | _ -> None
  in
  Places.merge both

(* What each register holds, if every line that writes it writes the value of
   one instruction of constants: that instruction, or copies of a register that
   holds the same. *)
let computed ~constants written units lines =
  let held = Tbl.create 64 in
  let write u { r; alone; _ } =
    let x =
      match operands u with
      | _ when not alone -> Some None
      | [ s ] when Isa.is_copy u -> (
          match units (Option.get (Isa.vdef s)) with
          | [ s ] -> Tbl.find_opt held s
          | _ -> Some None)
      | _ -> Some (constants u)
    in
    match (x, Tbl.find_opt held r) with
    | None, _ -> false
    | Some x, None ->
        Tbl.replace held r x;
        true
    | Some x, Some x' when Option.equal ( == ) x x' || x' = None -> false
    | _ ->
        Tbl.replace held r None;
        true
  in
  let pass changed u =
    List.fold_left (fun changed w -> write u w || changed) changed (written u)
  in
  let rec settle () = if List.fold_left pass false lines then settle () in
  settle ();
  held

(* Of what the operands hold, what a result may be written over, each operand
   apart, and what of the others it may not. *)
let written_over writes held =
  let without ps = List.filter (fun p -> not (List.memq p ps)) in
  match (writes, held) with
  | Isa.Over_first, first :: rest ->
      ([ first ], without first (List.concat rest))
  | Over_either, first :: second :: rest ->
      ([ first; second ], without (first @ second) (List.concat rest))
  | Over_first_alone, first :: rest -> ([ first ], List.concat rest)
  | Apart, read -> ([], List.concat read)
  | Over_any, read -> (read, [])
  | _ -> ([], [])

let check ?(threads = 1) ?(together = Fun.const false) ~sets_flags (isa : Isa.t)
    ~move before after =
  check_compares before;
  let of_physical = once (fun r -> List.init (Isa.units r) (Isa.part r)) in
  (* A choice past the registers that the group leaves a thread is none. *)
  let registers n =
    List.concat_map (fun (f : Isa.file) -> f.registers) (isa.files n)
  in
  let held = registers threads in
  let past = List.filter (fun r -> not (List.memq r held)) (registers 1) in
  let is_left c = not (List.exists (Fun.flip List.memq past) (of_physical c)) in
  let is_left = once is_left in
  let left (r, choices) =
    (r, if past = [] then choices else List.filter is_left choices)
  in
  let stated = once (fun u -> List.map left (stated isa u)) in
  let units = Units.of_list isa before in
  let written = once (written_units stated units) in
  let given = Tbl.create 32 in
  let give r = List.iter (fun p -> Tbl.replace given p ()) (of_physical r) in
  let give_all = once_a_list (List.iter give) in
  let give_line u =
    if Ops.is Op.Buffer u then
      if slot u >= 0 then give u else Tbl.replace given u ();
    List.iter (fun (_, choices) -> give_all choices) (stated u)
  in
  List.iter give_line before;
  let is_fixed r =
    let units = if slot r >= 0 then of_physical r else [ r ] in
    not (List.exists (Tbl.mem given) units)
  in
  let constants = constants ~is_fixed in
  let computed = computed ~constants written units before in
  let made = Tbl.create 16 in
  Tbl.iter (fun r x -> Option.iter (fun x -> Tbl.push made x r) x) computed;
  let move u =
    match (move u, constants u) with
    | [], Some x when Tbl.mem made x -> [ Fill (Constants x, Isa.rdef u) ]
    | moves, _ -> moves
  in
  let first_choice = Tbl.create 64 in
  let note_choice { r; cs; _ } =
    match cs with c :: _ -> Tbl.replace first_choice r c | [] -> ()
  in
  List.iter (fun u -> List.iter note_choice (written u)) before;
  let unit r = Tbl.find_opt first_choice (List.hd (units r)) in
  let lines = lines_of isa ~constants ~unit move before after in
  let blocks = blocks lines in
  check_threads ~together lines blocks;
  let skipped_by =
    let branches = Tbl.create 8 in
    let place l =
      match Ops.src l.before with
      | p :: _ when is_branch l.before -> Tbl.replace branches p l.before
      | _ -> ()
    in
    Array.iter place lines;
    skipped_by ~branch_of:(Tbl.find_opt branches)
  in
  let choices, root, allowed = registers_of written units lines in
  let numbers = Tbl.create 64 and registers = Hashtbl.create 64 in
  let number r =
    match Tbl.find_opt numbers r with
    | Some n -> n
    | None ->
        let n = Tbl.length numbers in
        Tbl.replace numbers r n;
        Hashtbl.replace registers n r;
        n
  in
  let one r = number (root r) in
  (* The run that each register is in: the units it may be, and its registers,
     each with its place. Two runs that have a register in common are one, as
     the shorter is then a part of the longer. Each unit of a physical run goes
     by itself, where it must. *)
  let runs = Hashtbl.create 64 in
  let state_run (r, choices) =
    let whole =
      Option.fold (Isa.part_of r) ~none:r ~some:(fun (r, _, _) -> r)
    in
    let members = List.mapi (fun at u -> (one u, at)) (units whole) in
    let choices =
      match members with
      | [ _ ] -> List.map (fun c -> [ c ]) (allowed whole)
      | _ -> List.map of_physical choices
    in
    let length (choices, _) = List.length (List.hd choices) in
    let unite run (n, _) =
      match Hashtbl.find_opt runs n with
      | None -> run
      | Some run' ->
          let long, short =
            if length run' > length run then (run', run) else (run, run')
          in
          let along = List.assoc n (snd long) - List.assoc n (snd short) in
          let moved = List.map (fun (n, at) -> (n, at + along)) (snd short) in
          (fst long, List.sort_uniq Stdlib.compare (snd long @ moved))
    in
    let run = List.fold_left unite (choices, members) members in
    List.iter (fun (n, _) -> Hashtbl.replace runs n run) (snd run)
  in
  let state_runs (r, choices) =
    if Ops.is Op.Buffer r then
      List.iter (fun p -> state_run (p, [ p ])) (of_physical r)
    else state_run (r, choices)
  in
  List.iter (fun u -> List.iter state_runs (stated u)) before;
  (* A physical register that no line writes is outside the allocation. *)
  let is_allocated r = Tbl.mem choices r || not (Ops.is Op.Buffer r) in
  let held_in s = Option.fold (Isa.vdef s) ~none:[] ~some:units in
  let read u =
    List.filter is_allocated (List.concat_map held_in (operands u))
  in
  let defined u = List.map (fun d -> d.r) (written u) in

  (* The registers that hold a value still to be read before each line and after
     it. *)
  let n = Array.length lines in
  let live_before = Array.make n Ints.empty in
  let live_after = Array.make n Ints.empty in
  let ones rs = Ints.of_list (List.map one rs) in
  let rec flow beyond block live =
    match block with
    | Line i ->
        let l = lines.(i) in
        let past = Option.bind (skipped_by l.before) (Tbl.find_opt beyond) in
        let live = Ints.union live (Option.value past ~default:Ints.empty) in
        live_after.(i) <- live;
        if not (is_merged l) then
          live_before.(i) <-
            Ints.diff live (ones (defined l.before))
            |> Ints.union (ones (read l.before))
        else live_before.(i) <- live;
        live_before.(i)
    | Loop (range, body) ->
        Tbl.replace beyond range live;
        (* after its last line the loop starts again or is over *)
        let rec settle start =
          let last = Ints.union live start in
          let start' = List.fold_right (flow beyond) body last in
          if is_branch range || Ints.equal start start' then start'
          else settle start'
        in
        settle Ints.empty
  in
  ignore (List.fold_right (flow (Tbl.create 8)) blocks Ints.empty);

  (* The physical unit each register is in, and whose each place it is stored in
     is. A value still to be read is evicted only where each register that could
     be taken holds one. *)
  let homes = Hashtbl.create 64 and owners = Hashtbl.create 16 in
  (* The last line where each register left a physical one. A fill is of one
     that left, even where the lists do not show it. One that nothing reads any
     more counts as having left too, which only makes [judge_choice] pass
     more. *)
  let here = ref 0 in
  let left_at = Hashtbl.create 16 in
  let left_line n = Option.value (Hashtbl.find_opt left_at n) ~default:(-1) in
  let in_home p n = Hashtbl.find_opt homes n = Some p in
  (* The units that the run of the register [n] leaves where it is placed with
     [n] in [p]. *)
  let left_behind (n, p) =
    let run = snd (Hashtbl.find runs n) in
    let first = slot p - List.assoc n run in
    let left (n', at) =
      match Hashtbl.find_opt homes n' with
      | Some p' when slot p' <> first + at -> Some p'
      | _ -> None
    in
    List.filter_map left run
  in
  let keep_homes stays =
    let keep n p =
      if stays n p then Some p
      else begin
        Hashtbl.replace left_at n !here;
        None
      end
    in
    Hashtbl.filter_map_inplace keep homes
  in
  let clear ps = keep_homes (fun _ p -> not (List.memq p ps)) in
  let settle_in ?n p =
    Option.iter (fun n -> clear (left_behind (n, p))) n;
    clear [ p ];
    Option.iter (fun n -> Hashtbl.replace homes n p) n
  in
  (* A loop is left with what it [held], and a branch with what both ways past
     it did. A branch leaves in its place only what was [there] when it started:
     another register may have held the same value by a copy. *)
  let holds held p n =
    let is_one n' = one (Hashtbl.find registers n') = n in
    Ints.exists is_one (at_register held p)
  in
  let leave_loop ~there held =
    keep_homes (fun n p -> there n p && holds held p n)
  in
  let is_made n =
    Option.is_some (Tbl.find computed (Hashtbl.find registers n))
  in
  let reads = Hashtbl.create 64 and writes = Hashtbl.create 64 in
  let lines_with mentions n =
    Option.value (Hashtbl.find_opt mentions n) ~default:[]
  in
  for i = Array.length lines - 1 downto 0 do
    let l = lines.(i) in
    let note table r =
      let n = one r in
      Hashtbl.replace table n (i :: lines_with table n)
    in
    if not (is_merged l) then begin
      List.iter (note reads) (read l.before);
      List.iter (note writes) (defined l.before)
    end
  done;
  (* The registers that are one with each: a result with the operand that it is
     written over, as the steps of a sum are. Their runs are of one length. One
     of the two is written again, and neither while the other is still to be
     read. *)
  let steps = Hashtbl.create 16 in
  let steps_of n = Option.value (Hashtbl.find_opt steps n) ~default:[ n ] in
  let over u = written_over (isa.writes u) (List.map held_in (operands u)) in
  let is_rewritten ns =
    List.compare_length_with (List.concat_map (lines_with writes) ns) 1 > 0
  in
  (* A copy of one of [ns'] leaves both with one value, so it is no such
     write. *)
  let is_written_over ns ns' =
    let is_at i =
      let u = lines.(i).before in
      let is_between =
        Isa.is_copy u && List.exists (fun r -> List.mem (one r) ns') (read u)
      in
      let is_result { r; k; _ } = k = 0 && List.mem (one r) ns in
      let others =
        if List.exists is_result (written u) then snd (over u) else []
      in
      let beside = List.map one (others @ defined u) in
      let is_held n = Ints.mem n live_after.(i) || List.mem n beside in
      (not is_between) && List.exists is_held ns'
    in
    List.exists is_at (List.concat_map (lines_with writes) ns)
  in
  let is_alone n = List.compare_length_with (snd (Hashtbl.find runs n)) 1 = 0 in
  let judge_copy i l =
    match (read l.before, defined l.before) with
    | [ s ], [ d ] when Isa.is_copy l.before && not (is_merged l) ->
        let n = one s and n' = one d in
        if
          n <> n' && is_alone n && is_alone n'
          && same_choices (allowed s) (allowed d)
          && not (is_written_over [ n ] [ n' ] || is_written_over [ n' ] [ n ])
        then
          broken "line %d copies r%d into r%d, which could be one with it" i
            (name s) (name d)
    | _ -> ()
  in
  Array.iteri judge_copy lines;
  let length n = List.length (List.hd (fst (Hashtbl.find runs n))) in
  let join l =
    let u = l.before in
    let onto d = function
      | [ s ] ->
          let ns = steps_of (one s) and ns' = steps_of (one d) in
          let is_step =
            is_rewritten ns
            || (Isa.is_over_first (isa.writes u) && is_rewritten ns')
          in
          if
            is_step
            && (not (List.mem (one d) ns))
            && length (one s) = length (one d)
            && same_choices (allowed s) (allowed d)
            && not (is_written_over ns ns' || is_written_over ns' ns)
          then
            let all = ns @ ns' in
            List.iter (fun n -> Hashtbl.replace steps n all) all
      | _ -> ()
    in
    match List.filter (fun d -> d.k = 0) (written u) with
    | [ d ] when not (is_merged l) -> List.iter (onto d.r) (fst (over u))
    | _ -> ()
  in
  Array.iter join lines;
  let first_in (first, last) table n =
    List.find_opt (fun i -> first <= i && i <= last) (lines_with table n)
  in
  let loops = repeated blocks in
  let loops_at i =
    List.filter (fun (first, last) -> first <= i && i <= last) loops
  in
  (* The next line from [i] on that wants what the register [n] holds: one that
     reads it, or the end of a loop whose next trip does. None where a line that
     writes it comes first, which may be in a branch. *)
  let next_wanted i n =
    let upto = (i, Array.length lines) in
    let before i j = Option.fold j ~none:true ~some:(( < ) i) in
    let rec ends read = function
      | (first, last) :: outer when before last read -> (
          let loop = (first, last) in
          match (first_in loop reads n, first_in loop writes n) with
          | None, None -> ends read outer
          | Some r, Some w when w < r -> None
          | Some _, _ -> Some last
          | None, Some _ -> None)
      | _ -> read
    in
    let wanted = ends (first_in upto reads n) (loops_at i) in
    match (wanted, first_in upto writes n) with
    | Some j, Some w when w < j -> None
    | _ -> wanted
  in
  (* Is run again wherever it is read: its own line is gone. *)
  let is_constant n =
    is_made n && List.for_all (fun i -> is_gone lines.(i)) (lines_with writes n)
  in
  (* The registers of [n]'s unit: runs that share a register lie over each
     other, and what is stored is the unit. *)
  let sharing n =
    let run = snd (Hashtbl.find runs n) in
    let at = List.assoc n run in
    List.filter_map (fun (n', at') -> if at' = at then Some n' else None) run
    |> List.concat_map steps_of
  in
  (* Each unit has a slot of its own. So of the registers of one unit, those
     that are stored in one slot are one, and those that are one in no two. *)
  let slot_of = Hashtbl.create 16 and stored_in = Hashtbl.create 16 in
  let judge_slot i n place =
    let named n = name (Hashtbl.find registers n) in
    let is_one n' = List.mem n' (steps_of n) in
    let judge_one n' =
      if is_alone n' && not (is_one n') then
        broken "line %d stores r%d in the slot of r%d, which is not one with it"
          i (named n) (named n')
    in
    let judge_two n' =
      match Hashtbl.find_opt slot_of n' with
      | Some place' when place' <> place ->
          broken "line %d stores r%d in another slot than r%d, one with it" i
            (named n) (named n')
      | _ -> ()
    in
    if is_alone n && not (is_register place) then begin
      Option.iter judge_one (Hashtbl.find_opt stored_in place);
      List.iter judge_two (steps_of n);
      Hashtbl.replace stored_in place n;
      Hashtbl.replace slot_of n place
    end
  in
  (* The innermost loop around the line [i] and the outermost, or the list. *)
  let around i =
    match loops_at i with
    | [] -> ((0, Array.length lines), (0, Array.length lines))
    | inner :: _ as loops -> (inner, List.hd (List.rev loops))
  in
  (* A register [n] of one unit does not leave the one it is in, [p], where what
     another of its [choices] holds is wanted later and is no dearer to put out:
     surely it costs no store, or [n] surely costs one. A store costs where what
     it follows is in the loop, and no value from there has been stored. A fill
     and a store are twice a fill, the most by which two prices differ: what is
     wanted more than twice as late is the better to put out, whatever either
     costs. *)
  let judge_choice i what choices (n, p) ~from ~live ~held ~shut =
    let loop, outermost = around i in
    let left_since (first, _) n =
      List.exists (fun n' -> left_line n' >= first) (sharing n)
    in
    let writes_in (first, last) n =
      List.concat_map (lines_with writes) (sharing n)
      |> List.filter (fun i -> first <= i && i <= last)
    in
    let costs_store =
      (not (is_constant n))
      && writes_in loop n <> []
      && not (left_since outermost n)
    in
    let costs_none n' = is_constant n' || writes_in loop n' = [] in
    let is_better j n' =
      let is_later j' =
        (j < j' && (costs_store || costs_none n')) || j' - i > 2 * (j - i)
      in
      Option.fold (next_wanted from n') ~none:false ~some:is_later
    in
    let is_store c =
      match Hashtbl.find_opt owners (in_register c) with
      | Some (n', _) -> Ints.mem n' live && holds held c n'
      | None -> false
    in
    let is_free_to_go j c =
      let own n = one (Hashtbl.find registers n) in
      let there = Ints.inter live (Ints.map own (at_register held c)) in
      (not (c == p || List.memq c shut || Ints.is_empty there || is_store c))
      && Ints.for_all (is_better j) there
    in
    let judge j =
      let refuse c =
        broken
          "line %d: a %s evicts what register %d holds, and what %d holds is \
           wanted later and no dearer to evict"
          i what (slot p) (slot c)
      in
      Option.iter refuse (List.find_opt (is_free_to_go j) choices)
    in
    Option.iter judge (next_wanted from n)
  in
  (* Placing [placed], registers of one run and the units they are given, evicts
     a value only where each place that the run could take holds one too. Where
     it was in registers and stays there it could take no other, nor one that
     has a unit in [shut]. It stays too where a unit of another run as long is
     there: an instruction written over its first operand can make the two
     one. *)
  let judge_eviction i what (choices, run) placed ~from ~live ~held ~shut =
    let first (n, p) = slot p - List.assoc n run in
    let holds_value p =
      let is_there n = (not (List.mem_assoc n run)) && in_home p n in
      Ints.exists is_there live
    in
    (* A register made of constants has no home: which of those that hold one
       value a line makes, its instruction does not say. *)
    let holds_made p =
      let is_held n = is_made n && Ints.mem n (at_register held p) in
      Ints.exists is_held live
    in
    (* A register of another file can store a value spilled into it. *)
    let holds_stored p =
      match Hashtbl.find_opt owners (in_register p) with
      | Some (n, _) ->
          (not (List.mem_assoc n run)) && Ints.mem n live && holds held p n
      | None -> false
    in
    let is_held p = holds_value p || holds_made p || holds_stored p in
    let stays () =
      let start = first (List.hd placed) in
      let length (choices, _) = List.length (List.hd choices) in
      let is_there n =
        match Hashtbl.find_opt homes n with
        | None -> false
        | Some p when List.mem_assoc n run -> first (n, p) = start
        | Some p ->
            let choices', run' = Hashtbl.find runs n in
            length (choices', run') = length (choices, run)
            && slot p - List.assoc n run' = start
            && not (List.exists (fun (_, p') -> p' == p) placed)
      in
      Ints.exists is_there live
    in
    let is_free = List.for_all (fun p -> not (is_held p || List.memq p shut)) in
    match List.find_opt (fun (_, p) -> holds_value p) placed with
    | Some (_, p) when not (stays ()) -> (
        match List.find_opt is_free choices with
        | Some c ->
            broken "line %d: a %s evicts what register %d holds, and %d is free"
              i what (slot p)
              (slot (List.hd c))
        | None ->
            (* What a loop starts with is chosen for all its trips. *)
            let is_start = Ops.is Op.Range lines.(i).before in
            let is_there n = (not (List.mem_assoc n run)) && in_home p n in
            let judge n =
              judge_choice i what (List.concat choices) (n, p) ~from ~live ~held
                ~shut
            in
            if List.compare_length_with run 1 = 0 && not is_start then
              Ints.iter judge (Ints.filter is_there live))
    | _ -> ()
  in

  (* What each branch is skipped with. *)
  let skipped = Tbl.create 8 in

  (* A copy between two registers that are one writes nothing: where its source
     was, its result is. *)
  let merged u held =
    match (read u, defined u) with
    | [ s ], [ d ] ->
        let s = number s and d = number d in
        let name ns =
          if Ints.mem s ns then Ints.add d ns else Ints.remove d ns
        in
        Places.map name held
    | _ -> broken "a copy reads a register and writes one"
  in

  (* A physical register with a line of its own holds its value from the
     start. *)
  let is_own = Ops.is Op.Buffer in
  let check_own given l =
    let defs = defined l.after in
    let given = List.rev_append (List.map snd l.fills) given in
    if is_own l.before && List.exists (fun p -> List.memq p given) defs then
      broken "register %d is written before its own line" (slot l.after);
    List.rev_append defs given
  in
  ignore (Array.fold_left check_own [] lines);

  let found held = function
    | Place place -> at held place
    | Beside p -> at_register held p
    | Made x -> Ints.of_list (List.map number (Tbl.listed made x))
  in
  let place held (s, p) = Places.add (in_register p) (found held s) held in

  (* Fills. Those that end a loop restore what it started with. One into another
     file's register puts it on its way back. *)
  let moved = at_readers lines in
  let is_joined i =
    List.exists (fun (i', _, joined) -> i' = i && joined) moved
  in
  (* What a register holds where a loop's fills begin is copied from there. Each
     of [fills] puts the value [n] back in [p], from memory if [is_load]. Where
     the places of some form a ring, each holding the next one's, one of them
     has to leave for its home first, as what stands in a register [through]
     which another file's go has to. *)
  let judge_put_back i fills ~through =
    let in_place_of p (n, _, _) = in_home p n in
    (* The fills from [first] on, each into the place the next one's is in, if
       they come back to it. *)
    let rec ring first found (_, p, _) =
      match List.find_opt (in_place_of p) fills with
      | Some next when next == first -> found
      | Some next when not (List.memq next found) ->
          ring first (next :: found) next
      | _ -> []
    in
    let is_load (_, _, is_load) = is_load in
    let judge ((n, p, _) as fill) =
      let loads = List.filter is_load (ring fill [ fill ] fill) in
      match Hashtbl.find_opt homes n with
      | Some q
        when (not (List.memq q through))
             && (q == p || List.compare_length_with loads 1 <> 0) ->
          broken
            "line %d: a fill puts back in register %d what register %d holds" i
            (slot p) (slot q)
      | _ -> ()
    in
    List.iter judge (List.filter is_load fills)
  in
  let fill_line ~judge ~ends_loop ~read held i =
    let fills = lines.(i).fills in
    (* The register a fill puts back, its choices and its run. *)
    let value_of held (s, p) =
      match s with
      | Made x ->
          (* One made of constants is of no register in particular. *)
          let each = List.map (Tbl.find choices) (Tbl.listed made x) in
          let in_each c = List.for_all (List.memq c) each in
          let choices = List.filter in_each (List.hd each) in
          (None, choices, (List.map (fun c -> [ c ]) choices, [ (-1, 0) ]))
      | Beside from -> (
          (* a register of this file, or what another file stored there *)
          let own n = one (Hashtbl.find registers n) in
          let may_take n = List.memq p (allowed (Hashtbl.find registers n)) in
          let there = Ints.map own (at_register held from) in
          let there = Ints.elements (Ints.filter may_take there) in
          let is_owner (n, _) = holds held from n in
          let owner = Hashtbl.find_opt owners (in_register from) in
          let is_from n = in_home from n in
          let own_register n =
            (Some n, allowed (Hashtbl.find registers n), Hashtbl.find runs n)
          in
          match (List.find_opt is_from there, owner, there) with
          | Some n, _, _ -> own_register n
          | None, Some ((n, r) as owner), _ when is_owner owner ->
              Hashtbl.replace owners (in_register p) owner;
              (Some n, Tbl.find choices r, Hashtbl.find runs n)
          | None, _, n :: _ -> own_register n
          | None, _, [] ->
              broken "line %d: a register put back is of another value" i)
      | Place place -> (
          match Hashtbl.find_opt owners place with
          | Some (n, r) ->
              Hashtbl.replace owners (in_register p) (n, r);
              (Some n, Tbl.find choices r, Hashtbl.find runs n)
          | None -> broken "line %d: a fill reads a place no line spills to" i)
    in
    let value held fill = (place held fill, value_of held fill) in
    let values = snd (List.fold_left_map value held fills) in
    (* Fills that are back at their reader are in the order of the lines they
       stood at, and which was chosen first is not known. A register that one
       moves a value out of is then neither evicted by another nor free for
       it. *)
    let left (_, p) (n, choices, _) =
      match n with
      | Some n when List.memq p choices -> left_behind (n, p)
      | _ -> []
    in
    let left =
      if judge && is_joined i then List.concat (List.map2 left fills values)
      else []
    in
    let put_back (s, p) (n, choices, _) =
      let is_load =
        match s with Place _ -> true | Beside _ | Made _ -> false
      in
      match n with
      | Some _ when not (List.memq p choices) -> Either.Right p
      | n -> Left (Option.map (fun n -> (n, p, is_load)) n)
    in
    if judge && ends_loop then begin
      let back = List.map2 put_back fills values in
      let back, through = List.partition_map Fun.id back in
      judge_put_back i (List.filter_map Fun.id back) ~through
    end;
    clear left;
    let shut = left @ List.map snd fills @ read in
    let fill held ((_, p) as fill) (n, choices, run) =
      if judge then
        if not (List.memq p choices) then
          (* the value stays where it is in its own file *)
          settle_in p
        else begin
          if not ends_loop then
            judge_eviction i "fill" run
              [ (Option.value n ~default:(-1), p) ]
              ~from:i ~live:live_before.(i) ~held ~shut;
          Option.iter (fun n -> Hashtbl.replace left_at n i) n;
          settle_in ?n p
        end;
      place held fill
    in
    List.fold_left2 fill held fills values
  in

  let allocated ~judge held i ~ends_loop =
    let { before = u; after = u'; fills; spills } = lines.(i) in
    let pair s s' =
      match held_in s with
      | [] -> []
      | rs ->
          let ps = units (Isa.rdef s') in
          if List.compare_lengths rs ps <> 0 then
            broken "line %d reads %d units for a register of %d" i
              (List.length ps) (List.length rs);
          List.combine rs ps
    in
    let is_allocated (r, _) = List.memq r (read u) in
    let defs =
      let ws = written u and ps = defined u' in
      if List.compare_lengths ws ps <> 0 then
        broken "line %d writes %d units for registers of %d" i (List.length ps)
          (List.length ws);
      List.combine ws ps
    in
    let is_held held (r, p) = Ints.mem (number r) (at_register held p) in

    (* The registers the instruction reads, and the operand it reads from memory
       instead, which its form on registers tells. *)
    let reading (on_registers, stored) =
      if Isa.code on_registers <> Isa.code u then
        broken "line %d is another instruction" i;
      let in_registers srcs =
        let is_stored k = Option.map snd stored = Some k in
        List.filteri (fun k _ -> not (is_stored k)) srcs
      in
      List.map2 pair
        (in_registers (operands u))
        (in_registers (operands on_registers))
      |> List.concat |> List.filter is_allocated
    in
    let form = function
      | From_memory (s, u', k) -> Some (u', Some (from_of s, k))
      | Fill _ | Spill _ -> None
    in
    let forms =
      match List.filter_map form (move u') with
      | [] -> [ (u', None) ]
      | forms -> forms
    in
    let is_right form =
      List.for_all (is_held (List.fold_left place held fills)) (reading form)
    in
    let form =
      Option.value (List.find_opt is_right forms) ~default:(List.hd forms)
    in
    let reads = reading form and stored = snd form in
    let held = fill_line ~judge ~ends_loop ~read:(List.map snd reads) held i in

    (* Operands *)
    let check_held (r, p) =
      if not (is_held held (r, p)) then
        broken "line %d reads register %d for r%d, which is not there" i
          (slot p) (name r)
    in
    List.iter check_held reads;
    let is_in_memory (s, k) =
      let r = Option.get (Isa.vdef (List.nth (operands u) k)) in
      if
        not
          (List.for_all (fun r -> Ints.mem (number r) (found held s)) (units r))
      then broken "line %d reads memory for r%d, which is not there" i (name r)
    in
    Option.iter is_in_memory stored;
    Option.iter (fun range -> Tbl.replace skipped range held) (skipped_by u);

    (* Definitions *)
    let avoided =
      let units s = Option.fold (Isa.vdef s) ~none:[] ~some:units in
      snd (written_over (isa.writes u) (List.map units (operands u')))
    in
    let judge_results () =
      let given (d, p) = (one d.r, p) in
      (* What the results' own registers held is gone. Which of them leaves the
         units it was in before another is placed is not known: those are judged
         neither evicted nor free. *)
      List.iter (fun (d, _) -> Hashtbl.remove homes (one d.r)) defs;
      let left = List.concat_map (fun d -> left_behind (given d)) defs in
      clear left;
      let judge k =
        let mine, others = List.partition (fun (d, _) -> d.k = k) defs in
        let run = Hashtbl.find runs (one (fst (List.hd mine)).r) in
        let is_first (d, _) = d.k = 0 && List.mem_assoc (one d.r) (snd run) in
        let avoided = if List.exists is_first defs then avoided else [] in
        judge_eviction i "definition" run (List.map given mine) ~from:(i + 1)
          ~live:live_after.(i) ~held
          ~shut:(List.map snd others @ avoided @ left)
      in
      let is_virtual (d, _) = not (Ops.is Op.Buffer d.r) in
      List.filter is_virtual defs
      |> List.map (fun (d, _) -> d.k)
      |> List.sort_uniq Int.compare |> List.iter judge;
      List.iter (fun (d, p) -> settle_in ~n:(one d.r) p) defs
    in
    let define (d, p) =
      let taken =
        List.filter_map (fun (d', p) -> if d' == d then None else Some p) defs
      in
      let others = if d.k = 0 then avoided else [] in
      if not (List.memq p (allowed d.r)) then
        broken "line %d gives r%d register %d, not of its choices" i (name d.r)
          (slot p);
      if List.memq p taken then broken "line %d writes a register twice" i;
      if List.memq p others then
        broken "line %d writes over an operand before it reads it" i
    in
    List.iter define defs;
    if judge then judge_results ();
    let value held s = Ints.mem (number s) held in
    let name held (d, p) =
      let n = number d.r in
      let copied =
        match reads with
        | [ (s, p') ] when Isa.is_copy u && value (at_register held p') s ->
            Some (number s)
        | _ -> None
      in
      (* a copy's result is its source's value, wherever that is *)
      let renamed ns =
        if Option.fold copied ~none:false ~some:(Fun.flip Ints.mem ns) then
          Ints.add n ns
        else Ints.remove n ns
      in
      let result =
        match reads with
        | [ (_, p') ] when Option.is_some copied ->
            Ints.add n (at_register held p')
        | _ -> Ints.singleton n
      in
      Places.add (in_register p) result (Places.map renamed held)
    in
    let held = List.fold_left name held defs in
    (* A spill stores what the line writes, or what an earlier spill of the line
       put in another file's register. *)
    let spill (held, stored) (place, p) =
      let owner =
        match List.find_opt (fun (_, p') -> p' == p) defs with
        | _ when List.mem (in_register p) stored ->
            Hashtbl.find owners (in_register p)
        | Some (d, _) -> (one d.r, d.r)
        | None -> broken "line %d spills a register it does not write" i
      in
      Hashtbl.replace owners place owner;
      if judge then judge_slot i (fst owner) place;
      (* one into another file's register evicts what was there *)
      if judge && is_register place then begin
        let there _ p' ps = if in_register p' = place then p' :: ps else ps in
        clear (Hashtbl.fold there homes [])
      end;
      (Places.add place (at_register held p) held, place :: stored)
    in
    fst (List.fold_left spill (held, []) spills)
  in

  (* What is made of constants alone may run elsewhere. *)
  let gone held i =
    if Option.is_none (constants lines.(i).before) then
      broken "line %d is gone" i;
    held
  in

  let rec trip ?(in_loop = false) ~judge held = function
    | [] -> held
    | Line i :: rest ->
        here := i;
        let held =
          if is_gone lines.(i) then
            let held = fill_line ~judge ~ends_loop:false ~read:[] held i in
            if is_merged lines.(i) then merged lines.(i).before held
            else gone held i
          else allocated ~judge held i ~ends_loop:(in_loop && rest = [])
        in
        trip ~in_loop ~judge held rest
    | Loop (range, body) :: rest ->
        (* Every trip starts with what the first does and each leaves. *)
        let rec settle ~judge start =
          let left = trip ~in_loop:true ~judge start body in
          let start' = if is_branch range then start else meet start left in
          if Places.equal Ints.equal start start' then left
          else settle ~judge:false start'
        in
        let homes_before = Hashtbl.copy homes in
        let left = settle ~judge held in
        let past = Tbl.find_opt skipped range in
        let held = Option.fold past ~none:left ~some:(meet left) in
        let there n p =
          Option.is_none past || Hashtbl.find_opt homes_before n = Some p
        in
        if judge then leave_loop ~there held;
        trip ~in_loop ~judge held rest
  in
  (* An eviction is judged where it was chosen, at the fill's reader. *)
  if moved <> [] then begin
    ignore (trip ~judge:false Places.empty blocks);
    Hashtbl.reset owners;
    let put_back (i, fills, _) = lines.(i) <- { (lines.(i)) with fills } in
    List.iter put_back moved
  end;
  ignore (trip ~judge:true Places.empty blocks);

  (* Definitions are judged above, and fills and copies here. *)
  let judge_left u =
    let is_past r = List.exists (Fun.flip List.memq past) (of_physical r) in
    if List.exists is_past (Isa.regs u) then
      broken "a line writes a register that its group leaves no thread"
  in
  List.iter judge_left after;

  (* Only fills and copies that set no flag stand between a compare and its
     reader. *)
  let rec check_flags ~of_ = function
    | u :: _ when u == of_ -> ()
    | u :: _ when sets_flags u ->
        broken "a line sets flags between a compare and its reader"
    | u :: above when Isa.is_copy u || Ops.is Op.Noop u || move u <> [] ->
        check_flags ~of_ above
    | _ -> broken "a line reads the flags of a compare that is not before it"
  in
  let follow above u =
    Option.iter (fun c -> check_flags ~of_:c above) (compare_of u);
    u :: above
  in
  ignore (List.fold_left follow [] after)

(* Finished lists *)

let check_finished lin =
  let is_line u =
    if not (Isa.is_line u) then
      broken "a finished list has a %s" (Op.name (Ops.op u))
  in
  List.iter is_line (Ops.src lin);
  let is_physical r =
    match Isa.rdef r with exception Invalid_argument _ -> false | _ -> true
  in
  (* Orders still name register buffers, which are no instruction's. *)
  let rec is_made u =
    match (Ops.op u, Ops.src u) with
    | (Op.After | Op.Cast | Op.Bitcast | Op.Shrink), u :: _ -> is_made u
    | o, _ -> o = Op.Call
  in
  let is_placed u =
    let value = if is_made u && Isa.vdef u <> None then [ u ] else [] in
    if not (List.for_all is_physical (value @ Isa.regs u)) then
      broken "a finished list reaches %s as it was before allocation"
        (Option.value (Isa.code u) ~default:(Op.name (Ops.op u)))
  in
  List.iter is_placed (Ops.toposort ~calls:Skip lin)

(* Checked instruction sets *)

(* The list a domain is allocating, as it was ready for it, reversed, the
   threads of its workgroup, and the fills and spills written since. *)
type current = {
  mutable ctx : Isa.linear_ctx option;
  mutable ready : Ops.t list;
  mutable threads : int;
  moves : move list Tbl.t;
}

let current =
  Domain.DLS.new_key (fun () ->
      { ctx = None; ready = []; threads = 1; moves = Tbl.create 16 })

let any = Ops.Upat.v ~op:Op.Set.all ~name:"u" ()

let checked ?together ~sets_flags (isa : Isa.t) =
  let ready ctx m =
    let l = Domain.DLS.get current and u = m "u" in
    if not (Option.fold l.ctx ~none:false ~some:(( == ) ctx)) then begin
      l.ctx <- Some ctx;
      l.ready <- [];
      Tbl.reset l.moves
    end;
    (* [Isa] gives the lines of loops and branches, for which a set has none. *)
    let rewrite m = Ops.Pattern_matcher.rewrite m ctx u in
    let own = rewrite isa.pre_regalloc_matcher in
    let rewritten =
      if Option.is_some own then own else rewrite (Isa.before_allocation isa)
    in
    let lines = Option.fold rewritten ~none:[ u ] ~some:snd in
    l.ready <- List.rev_append (List.filter Isa.is_line lines) l.ready;
    own
  in
  let note move u =
    Tbl.push (Domain.DLS.get current).moves u move;
    u
  in
  let check_then_insert ctx lines =
    let l = Domain.DLS.get current in
    check ~threads:l.threads ?together ~sets_flags isa
      ~move:(Tbl.listed l.moves) (List.rev l.ready) lines;
    isa.insert_linearized ctx lines
  in
  let files threads =
    (Domain.DLS.get current).threads <- threads;
    isa.files threads
  in
  {
    isa with
    files;
    pre_regalloc_matcher =
      Ops.Pattern_matcher.(fold (fun () -> [ rule_ctx any ready ]));
    spill = (fun s r -> note (Spill (s, r)) (isa.spill s r));
    fill = (fun s r -> note (Fill (Slot s, r)) (isa.fill s r));
    from_memory =
      (fun u k load ->
        let moves = (Domain.DLS.get current).moves in
        let source =
          match
            (Tbl.listed moves load, constants ~is_fixed:(Fun.const true) load)
          with
          | Fill (s, _) :: _, _ -> s
          | _, Some x -> Constants x
          | _ -> broken "an operand is read from no load"
        in
        let noted u' = note (From_memory (source, u, k)) u' in
        Option.map noted (isa.from_memory u k load));
    insert_linearized = check_then_insert;
    asm =
      (fun prg lin ->
        check_finished lin;
        if Ops.src (Ops.nth prg 0) <> [] then
          broken "a finished program's sink has sources";
        isa.asm prg lin);
  }

let allocate ~sets_flags isa lines =
  let isa = checked ~sets_flags isa in
  let finished = Codegen.allocate_registers ~threads:1 isa lines in
  (List.rev (Domain.DLS.get current).ready, finished)
