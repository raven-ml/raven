(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops

(* Linearizing *)

(* A node's place in the ideal order: its depth, the number of ranges and
   branches it runs inside, then its kind, then a parameter's slot. *)
type priority = { depth : int; kind : int; slot : int option }

(* The kinds, a smaller one earlier in the ideal order: definitions first, in a
   fixed order; a loop's end before the other nodes of its depth, so that the
   loop closes as soon as its body is done; a range after them, so that it opens
   just before its body. *)
let priority ~branches u =
  let kind, slot =
    match (op u, arg u) with
    | Op.Param, Param p -> (-20, Some p.slot)
    | Op.Buffer, _ -> ((if addrspace u = Some Dtype.Reg then -18 else -17), None)
    | (Op.End | Op.Backedge), _ -> (-5, None)
    | Op.Load, _ -> (-1, None)
    | Op.Store, _ -> (1, None)
    | Op.Range, _ -> (5, None)
    | _ -> (0, None)
  in
  { depth = Nodes.cardinal (ranges u) + List.length branches; kind; slot }

let compare_priority p0 p1 =
  let c = Int.compare p0.depth p1.depth in
  if c <> 0 then c
  else
    let c = Int.compare p0.kind p1.kind in
    if c <> 0 then c else Option.compare Int.compare p0.slot p1.slot

(* As tinygrad prints its priority tuples. *)
let pp_priority ppf { depth; kind; slot } =
  let pp_slot ppf = function
    | None -> Format.pp_print_string ppf "None"
    | Some slot -> Format.pp_print_int ppf slot
  in
  Format.fprintf ppf "(%d, %d, %a)" depth kind pp_slot slot

(* A heap of distinct ints in [a.(0)] to [a.(n - 1)], the greatest at the
   root. *)
let rec sift_up (a : int array) i =
  let parent = (i - 1) / 2 in
  if i > 0 && a.(parent) < a.(i) then begin
    let x = a.(i) in
    a.(i) <- a.(parent);
    a.(parent) <- x;
    sift_up a parent
  end

let rec sift_down (a : int array) n i =
  let l = (2 * i) + 1 in
  if l < n then begin
    let c = if l + 1 < n && a.(l + 1) > a.(l) then l + 1 else l in
    if a.(c) > a.(i) then begin
      let x = a.(i) in
      a.(i) <- a.(c);
      a.(c) <- x;
      sift_down a n c
    end
  end

(* Branches *)

(* The nodes of [nodes] that read each node, once for each source that it is. *)
let readers nodes =
  let readers = Tbl.create 256 in
  let read u s = Tbl.push readers s u in
  List.iter (fun u -> List.iter (read u) (src_without_body u)) nodes;
  Tbl.listed readers

let uses nodes =
  let uses = Tbl.create 256 in
  let found u = Option.value (Tbl.find_opt uses u) ~default:0 in
  let use s = Tbl.replace uses s (found s + 1) in
  List.iter (fun u -> List.iter use (src_without_body u)) nodes;
  found

let read_only_by ~stays ~uses us =
  let found = Tbl.create 64 and unmet = Tbl.create 64 and order = ref [] in
  let rec add u =
    if not (Tbl.mem found u) then begin
      Tbl.replace found u ();
      order := u :: !order;
      List.iter read (src_without_body u)
    end
  and read s =
    let n = Option.value (Tbl.find_opt unmet s) ~default:(uses s) - 1 in
    Tbl.replace unmet s n;
    if n = 0 && not (stays s) then add s
  in
  List.iter add us;
  Nodes.of_list (List.rev !order)

(* The branches that each of [nodes] runs in without depending on them: those
   that all its readers run in, where it runs in the loops around them. What
   others are ordered after stays outside, as a store whose memory is read once
   the kernel is over, and a buffer has its place from the kernel's start. *)
let run_in nodes =
  match List.filter Isa.is_branch nodes with
  | [] -> Fun.const []
  | branches ->
      let inside = Tbl.create 16 in
      let found = Tbl.listed inside in
      let readers = readers nodes and ordered = Tbl.create 16 in
      let order u =
        if is Op.After u then
          List.iter (fun s -> Tbl.replace ordered s ()) (List.tl (src u))
      in
      List.iter order nodes;
      (* The place of each branch, one after those around it. *)
      let places = Tbl.create 16 in
      List.iteri (fun i b -> Tbl.replace places b i) branches;
      let place b = Tbl.find places b in
      let runs_in r u = Nodes.mem r (ranges u) || List.memq r (found u) in
      let around b = List.filter (( != ) b) (Nodes.to_list (ranges b)) in
      (* A node's readers come after it, so what they run in is found. *)
      let visit u =
        let is_in b reader = reader != b && runs_in b reader in
        let shared =
          match readers u with
          | [] -> []
          | first :: rest ->
              List.filter (Tbl.mem places) (Nodes.to_list (ranges first))
              @ found first
              |> List.filter (fun b ->
                  u != b && b != first && List.for_all (is_in b) rest)
              |> List.sort (fun b b' -> Int.compare (place b) (place b'))
        in
        let add b =
          let is_within = List.for_all (fun r -> runs_in r u) (around b) in
          if is_within && not (Nodes.mem b (ranges u)) then Tbl.push inside u b
        in
        if not (is Op.Buffer u || Tbl.mem ordered u) then List.iter add shared
      in
      List.iter visit (List.rev nodes);
      found

let linearize sink =
  let nodes = toposort ~calls:Skip sink in
  let lst = to_array nodes and run_in = run_in nodes in
  let sources u = run_in u @ src_without_body u in
  let n = Array.length lst in
  let index = Tbl.create n in
  Array.iteri (fun i u -> Tbl.replace index u i) lst;
  let out_degree = Array.make n 0 in
  let rec count = function
    | [] -> ()
    | s :: rest ->
        let i = Tbl.find index s in
        out_degree.(i) <- out_degree.(i) + 1;
        count rest
  in
  Array.iter (fun u -> count (sources u)) lst;
  let priorities =
    Helpers.init_array n ~fill:{ depth = 0; kind = 0; slot = None } (fun i ->
        priority ~branches:(run_in lst.(i)) lst.(i))
  in
  (* Number the nodes in the ideal order. *)
  let structure =
    if Setting.value Setting.tuple_order then structure_ranks sink lst
    else Array.make n 0
  in
  let ideal i0 i1 =
    match compare_priority priorities.(i0) priorities.(i1) with
    | 0 -> Int.compare structure.(i0) structure.(i1)
    | c -> c
  in
  let by_nkey = Array.init n Fun.id in
  Array.stable_sort ideal by_nkey;
  let nkey = Array.make n 0 in
  Array.iteri (fun k i -> nkey.(i) <- k) by_nkey;
  (* Then place them in the topological order closest to it, from the end:
     [ready] is a heap of the numbers of the nodes whose consumers are all
     placed. *)
  let ready = Array.make n 0 and len = ref 1 and placed = ref [] in
  let rec release = function
    | [] -> ()
    | v :: rest ->
        let i = Tbl.find index v in
        out_degree.(i) <- out_degree.(i) - 1;
        if out_degree.(i) = 0 then begin
          ready.(!len) <- nkey.(i);
          incr len;
          sift_up ready (!len - 1)
        end;
        release rest
  in
  ready.(0) <- nkey.(n - 1);
  while !len > 0 do
    let u = lst.(by_nkey.(ready.(0))) in
    decr len;
    ready.(0) <- ready.(!len);
    sift_down ready !len 0;
    placed := u :: !placed;
    release (sources u)
  done;
  let order = !placed in
  if Setting.value Setting.debug_linearize then
    List.iteri
      (fun i u ->
        Format.printf "%4d %-20s %s %a@." i
          (Format.asprintf "%a" Op.pp (op u))
          (multirange_str ~color:true ~pad:10 (Nodes.to_list (ranges u)))
          pp_priority
          priorities.(Tbl.find index u))
      order;
  order

(* Registers *)

module Places = Set.Make (Int)

(* A loop or a branch starts or ends on these, which keep their places. A branch
   that gives a value is one line, its end, and may move. *)
let is_bound u =
  match op u with
  | Op.Range | Op.End | Op.Backedge | Op.If | Op.Endif | Op.Sink ->
      not (Isa.gives_value u)
  | _ -> false

(* [lines] with each branch that gives a value as one line, its end, and by line
   the lines it stands for, a branch's body listed by [list], and what they read
   of others. *)
let folded ~list lines =
  let branches = Tbl.create 16 and within = Tbl.create 16 in
  let rec body_of r body = function
    | u :: before when u == r -> (body, before)
    | u :: before -> body_of r (u :: body) before
    | [] -> invalid_arg "a branch ends before its start"
  in
  let rec fold after = function
    | [] -> after
    | e :: before when Isa.gives_value e ->
        let r = nth e 1 in
        let body, before = body_of r [] before in
        List.iter (fun u -> Tbl.replace within u ()) body;
        Tbl.replace branches e ((r :: list body) @ [ e ]);
        fold (e :: after) before
    | u :: before -> fold (u :: after) before
  in
  let lines = fold [] (List.rev lines) in
  let reads = Tbl.create 16 in
  let read_by e own =
    let is_own = Tbl.create 16 in
    List.iter (fun u -> Tbl.replace is_own u ()) own;
    List.concat_map src_without_body own
    |> List.filter (Fun.negate (Tbl.mem is_own))
    |> Helpers.dedup (module Ops)
    |> Tbl.replace reads e
  in
  Tbl.iter read_by branches;
  let sources u =
    match Tbl.find_opt reads u with Some us -> us | None -> src_without_body u
  in
  if List.exists (fun u -> List.exists (Tbl.mem within) (sources u)) lines then
    invalid_arg "a line reads what only a branch computes";
  let own u = Option.value (Tbl.find_opt branches u) ~default:[ u ] in
  (lines, own, sources)

(* What lines name, whatever their order. A register's units are one name unless
   a line names a part of it. [file] is the file of each name and how many of
   its units the name is, and [named_by u] the names that [u] reads, and that it
   writes. Only an instruction reads, through what orders it too. *)
type names = {
  file : (int * int) array;
  named_by : Ops.t -> int list * int list;
}

let names_of ~files (isa : Isa.t) lines =
  let file_of = Isa.file_of files and file = Dynarray.create () in
  let is_wide = ref false in
  let new_units _ choices =
    let add k =
      let first = Dynarray.length file and n = Isa.units (List.hd choices) in
      if n > 1 then is_wide := true;
      Dynarray.append_list file (List.init n (Fun.const (k, 1)));
      List.init n (( + ) first)
    in
    Option.fold (file_of choices) ~none:[] ~some:add
  in
  let lines = to_array lines in
  let defined = Array.map (Isa.defined isa) lines in
  let units = Lives.named_units new_units defined in
  let read u =
    let operands u = if is Op.Call u then src_without_body u else [] in
    List.concat_map operands (u :: Isa.listed_again u)
    |> List.filter_map Isa.vdef
  in
  let written ds = List.map (fun d -> d.Isa.name) ds in
  let named = Array.map2 (fun u ds -> (read u, written ds)) lines defined in
  let whole r = match Isa.part_of r with Some (r, _, _) -> r | None -> r in
  let in_parts = Tbl.create 16 in
  let split r = if whole r != r then Tbl.replace in_parts (whole r) () in
  if !is_wide then
    Array.iter (fun (reads, writes) -> List.iter split (reads @ writes)) named;
  let names r =
    match units r with
    | first :: _ :: _ as all
      when not (Isa.is_physical r || Tbl.mem in_parts (whole r)) ->
        Dynarray.set file first (fst (Dynarray.get file first), List.length all);
        [ first ]
    | all -> all
  in
  let named_by = Tbl.create (Array.length lines) in
  let add u (reads, writes) =
    Tbl.replace named_by u
      (List.concat_map names reads, List.concat_map names writes)
  in
  Array.iter2 add lines named;
  { file = Dynarray.to_array file; named_by = Tbl.find named_by }

(* A name through a run of lines that it is live at ({!Lives}): [units] of a
   file, held from the line that writes it to the last of its [readers], the
   last first. A loop's end is a reader where what follows it, the next trip
   among that, reads it. *)
type value = {
  id : int;
  file : int;
  units : int;
  readers : line list;
  uses : int; (* how many readers *)
}

(* The line [at] of a list, which is [u], and what it names. *)
and line = {
  u : Ops.t;
  at : int;
  mutable reads : value list;
  mutable writes : value list;
}

(* The [count] values of a list: those held before its first line, and those
   that each line names. *)
type values = { count : int; entering : value list; line : Ops.t -> line }

(* The values of [lines], some of those that [names] tells the names of. A unit
   that none of them writes is left out: what a branch's body reads of the lines
   around it isn't among its values. *)
let values_of (lazy { file; named_by }) ~own lines =
  (* Lives are of the lines that the list's stand for: a branch may skip what it
     writes. *)
  let all = to_array (List.concat_map own lines) in
  let listed = Tbl.create (List.length lines) in
  let stands_for at u =
    let line = { u; at; reads = []; writes = [] } in
    Tbl.replace listed u line;
    List.map (Fun.const line) (own u)
  in
  let line_of = Array.of_list (List.concat (List.mapi stands_for lines)) in
  let named = Array.map named_by all and loops = Lives.loops all in
  (* The units written lie from [least] up to [past]: those of lines that follow
     each other do too. *)
  let bound (least, past) (_, writes) =
    let widen (least, past) id = (Int.min least id, Int.max past (id + 1)) in
    List.fold_left widen (least, past) writes
  in
  let least, past = Array.fold_left bound (Array.length file, 0) named in
  let place id = if id < least || id >= past then None else Some (id - least) in
  let places = List.filter_map place in
  let live i (reads, writes) =
    let loop, opens = loops.(i) in
    { Lives.reads = places reads; writes = places writes; loop; opens }
  in
  let lives = Lives.find (Array.mapi live named) (Int.max 0 (past - least)) in
  let count = ref 0 and entering = ref [] in
  let add i (first, last) =
    let writer = if first = 0 then None else Some line_of.(first - 1) in
    let read_at readers i =
      let line = line_of.(i) in
      match readers with
      | line' :: _ when line' == line -> readers
      | _ when i < first || i > last || Option.exists (( == ) line) writer ->
          readers
      | _ -> line :: readers
    in
    let readers = List.fold_left read_at [] lives.reads.(i) in
    let readers = read_at readers last in
    if readers <> [] then begin
      let file, units = file.(least + i) and uses = List.length readers in
      let r = { id = !count; file; units; readers; uses } in
      incr count;
      if Option.is_none writer then entering := r :: !entering;
      Option.iter (fun line -> line.writes <- r :: line.writes) writer;
      List.iter (fun line -> line.reads <- r :: line.reads) readers
    end
  in
  let add_unit i spans =
    if lives.writes.(i) <> [] then List.iter (add i) spans
  in
  Array.iteri add_unit lives.spans;
  { count = !count; entering = List.rev !entering; line = Tbl.find listed }

(* The units of each of [files] that are held before the first of [lines], and
   that each line adds, where they are placed in the order of the list. *)
let added ~files values lines =
  let count = List.length files in
  let before = Array.make count 0 in
  let added = Array.make_matrix count (List.length lines) 0 in
  let add by_place at n r =
    by_place.(r.file).(at) <- by_place.(r.file).(at) + (n * r.units)
  in
  let enter r = before.(r.file) <- before.(r.file) + r.units in
  List.iter enter values.entering;
  let add_line u =
    let { at; reads; writes; _ } = values.line u in
    let is_last r = (List.hd r.readers).u == u in
    List.iter (add added at 1) writes;
    List.iter (add added at (-1)) (List.filter is_last reads)
  in
  List.iter add_line lines;
  (before, added)

(* The most units of each of [files] held after one of [lines]. *)
let most ~files values lines =
  let most_of before added =
    let add (now, most) n = (now + n, Int.max most (now + n)) in
    snd (Array.fold_left add (before, before) added)
  in
  let before, added = added ~files values lines in
  Array.map2 most_of before added

(* Files followed line by line

   What a line names is in the registers after it. If a file has too few, the
   value named longest ago goes outside, until a line names it. The allocator
   looks ahead for what to put out, which would take a search through the file
   for each. *)

module Ints = Map.Make (Int)

(* A file of [size] units, of which values take those [used], and the units of
   values that are [outside] of it. [first] and [last] are a queue of what lines
   named and when, the oldest first: a value named again since, or read for the
   last time, is passed over there. *)
type registers = {
  size : int;
  mutable used : int;
  mutable outside : int;
  mutable first : (value * int) list;
  mutable last : (value * int) list;
}

(* A value that [to_read] lines are still to read, last named at [named_at]. *)
type held = { to_read : int; named_at : int; is_outside : bool }

(* The files after some lines, which named [names] values. [held] is what is
   held, by value, and [found] how many units lines read outside. *)
type state = {
  registers : registers array;
  held : (int, held) Hashtbl.t;
  mutable names : int;
  mutable found : int;
}

(* The files of [st], after which nothing is read yet. *)
let copy st =
  let registers = Array.map (fun f -> { f with used = f.used }) st.registers in
  { registers; held = Hashtbl.copy st.held; names = st.names; found = 0 }

(* [r] in a register, named now, which [to_read] lines are still to read. *)
let enter st r ~to_read =
  let f = st.registers.(r.file) and named_at = st.names in
  f.used <- f.used + r.units;
  f.last <- (r, named_at) :: f.last;
  Hashtbl.replace st.held r.id { to_read; named_at; is_outside = false };
  st.names <- named_at + 1

(* The room that [r] takes, in a register or outside, given up. *)
let leave st r { is_outside; _ } =
  let f = st.registers.(r.file) in
  if is_outside then f.outside <- f.outside - r.units
  else f.used <- f.used - r.units

let rec make_room st f =
  if f.used > f.size then begin
    (match f.first with
    | [] ->
        f.first <- List.rev f.last;
        f.last <- []
    | (r, at) :: first -> (
        f.first <- first;
        match Hashtbl.find_opt st.held r.id with
        | Some h when h.named_at = at ->
            leave st r h;
            f.outside <- f.outside + r.units;
            Hashtbl.replace st.held r.id { h with is_outside = true }
        | _ -> ()));
    make_room st f
  end

(* [r] in a register, written now. *)
let write st r = enter st r ~to_read:r.uses

(* The files of [values], before the first line. *)
let start ~files values =
  let empty (file : Isa.file) =
    {
      size = List.length file.registers;
      used = 0;
      outside = 0;
      first = [];
      last = [];
    }
  in
  let registers = Array.of_list (List.map empty files) in
  let st = { registers; held = Hashtbl.create 256; names = 0; found = 0 } in
  List.iter (write st) values.entering;
  st

let held_value st r =
  match Hashtbl.find_opt st.held r.id with
  | Some h -> h
  | None -> invalid_arg "a line reads a register before it is written"

(* Follows the line [u] too. *)
let place values st u =
  let { reads; writes; _ } = values.line u in
  let read r =
    let h = held_value st r in
    if h.is_outside then st.found <- st.found + r.units;
    leave st r h;
    enter st r ~to_read:(h.to_read - 1)
  in
  let pass r =
    let h = held_value st r in
    if h.to_read = 0 then begin
      leave st r h;
      Hashtbl.remove st.held r.id
    end
  in
  List.iter read reads;
  Array.iter (make_room st) st.registers;
  List.iter pass reads;
  List.iter (write st) writes;
  Array.iter (make_room st) st.registers

(* How many reads found their value outside of the registers, and one of each
   value that is outside now. *)
let reads_from st =
  Array.fold_left (fun n f -> n + f.outside) st.found st.registers

(* The fewest that [reads_from] can give for an order of the lines [us], one of
   which leads from [st] to [st']: a read of each value of theirs that is
   outside at [st], and what no file has room for at [st']. *)
let fewest values st us st' =
  let past n f = n + Int.max 0 (f.used + f.outside - f.size) in
  let read met r =
    match Hashtbl.find_opt st.held r.id with
    | Some { is_outside = true; _ } -> Ints.add r.id r.units met
    | _ -> met
  in
  let read_by met u = List.fold_left read met (values.line u).reads in
  let met = List.fold_left read_by Ints.empty us in
  Array.fold_left past (Ints.fold (fun _ -> ( + )) met 0) st'.registers

(* The first of [orders] of the same lines of which the fewest reads find their
   value outside of the registers, and the files after it. Those after an order
   that none can better aren't made. *)
let least values st orders =
  let rec go best = function
    | [] -> best
    | (lazy us) :: orders -> (
        let st' = copy st in
        List.iter (place values st') us;
        let n = reads_from st' in
        match (best, orders) with
        | Some (least, _, _), _ when least <= n -> go best orders
        | _, _ :: _ when n > 0 && n > fewest values st us st' ->
            go (Some (n, us, st')) orders
        | _ -> Some (n, us, st'))
  in
  match go None orders with
  | Some (_, us, st) -> (us, st)
  | None -> invalid_arg "no order"

(* Moving a line of [lines] up, where files have [size] units and the lines not
   yet placed follow in the order of the list. [freed u] is the units of each
   file that placing [u] next frees. [fits freed u] is whether each file for
   which [u] frees less than none has that many left there and after each line
   that [u] passes, and [lacks freed u] whether one of [growing] does not. [hold
   u] places [u], and is the lines that free more for it: each is now the last
   to read a register. *)
let moving ~files ~size ~growing values lines =
  let now, added = added ~files values lines in
  let lines = to_array lines in
  let to_read = Array.make values.count 0 in
  (* The readers from the last that is not yet placed on. *)
  let unread = Array.make values.count [] in
  let count r =
    to_read.(r.id) <- r.uses;
    unread.(r.id) <- r.readers
  in
  List.iter count values.entering;
  Array.iter (fun u -> List.iter count (values.line u).writes) lines;
  let is_placed = Array.make (Array.length lines) false in
  let is_left line = not is_placed.(line.at) in
  (* The first line not yet placed: those before it add nothing. *)
  let first = ref 0 in
  let freed u =
    let { reads; writes; _ } = values.line u in
    let by_file = Array.make (Array.length now) 0 in
    let add n r = by_file.(r.file) <- by_file.(r.file) + (n * r.units) in
    List.iter (fun r -> if to_read.(r.id) = 1 then add 1 r) reads;
    List.iter (add (-1)) writes;
    by_file
  in
  let has_room freed u k =
    let { at; _ } = values.line u and n = freed.(k) in
    let rec has added i left =
      left >= 0 && (i >= at || has added (i + 1) (left - added.(i)))
    in
    n >= 0 || has added.(k) !first (size.(k) - now.(k) + n)
  in
  let every = List.init (Array.length size) Fun.id in
  let fits freed u = List.for_all (has_room freed u) every in
  let lacks freed u = not (List.for_all (has_room freed u) growing) in
  (* Where a value's last reader in the list comes before others, the last of
     those frees it. *)
  let hold u =
    let { at; reads; writes; _ } = values.line u in
    Array.iteri (fun k n -> now.(k) <- now.(k) - n) (freed u);
    List.iter (fun r -> to_read.(r.id) <- to_read.(r.id) - 1) reads;
    is_placed.(at) <- true;
    Array.iter (fun added -> added.(at) <- 0) added;
    while !first < Array.length lines && is_placed.(!first) do
      incr first
    done;
    let free_at r line =
      let added = added.(r.file) in
      added.(line.at) <- added.(line.at) - r.units
    in
    let pass r =
      let is_last =
        match unread.(r.id) with v :: _ -> v.u == u | [] -> false
      in
      unread.(r.id) <- List.drop_while (Fun.negate is_left) unread.(r.id);
      if is_last && to_read.(r.id) > 0 then
        List.iter (free_at r) (List.take 1 unread.(r.id));
      if to_read.(r.id) <> 1 then None
      else List.find_opt is_left r.readers |> Option.map (fun line -> line.u)
    in
    List.filter_map pass (reads @ writes)
  in
  (freed, fits, lacks, hold)

(* The instructions of a part of [lines] that are there for their effects, which
   keep their order: each with the one before it in that part. *)
let effects ~own lines =
  (* A compare is listed again before each of its readers. *)
  let compares = Tbl.create 16 in
  let find_compare u =
    if is Op.Call u then
      Isa.compare_of (src_without_body u)
      |> Option.iter (fun c -> Tbl.replace compares c ())
  in
  List.iter (fun u -> List.iter find_compare (own u)) lines;
  let is_effect u =
    is Op.Call u && dtype u = Dtype.Void && not (Tbl.mem compares u)
  in
  fun us ->
    let before = Tbl.create 16 and last = ref None in
    let find u =
      if List.exists is_effect (own u) then begin
        Tbl.replace before u !last;
        last := Some u
      end
    in
    List.iter find us;
    before

(* Places lines beside each other, as many as keep a processor busy that holds
   [held] instructions of these latencies and starts [starts] a cycle: of the
   lines it is given, which are of [lines], those that [is_left]. [sequence]
   lists lines, each after its [operands], or what it reads [in_order], and
   [place] places one of some lists. *)
let beside ~latency ~held ~starts ~own ~in_order ~operands ~with_ ~is_left
    ~sequence ~place lines =
  (* The cycle by which each line ends, where the lines that no other reads end
     as soon as their longest chains let them, and the others as late as that
     allows. *)
  let soonest = Tbl.create 256 and latest = Tbl.create 256 in
  let instructions u = List.filter (is Op.Call) (own u) in
  let cycles u =
    let returns u = dtype u <> Dtype.Void in
    let add n u = if returns u then n + latency u else n in
    List.fold_left add 0 (instructions u)
  in
  let end_soonest u =
    let after n s = Int.max n (Tbl.find soonest s) in
    let start = List.fold_left after 0 (operands u) in
    Tbl.replace soonest u (start + cycles u)
  in
  List.iter end_soonest lines;
  let ends u =
    match Tbl.find_opt latest u with Some n -> n | None -> Tbl.find soonest u
  in
  let end_before u =
    let start = ends u - cycles u in
    let bound s =
      let n = Option.value (Tbl.find_opt latest s) ~default:start in
      Tbl.replace latest s (Int.min n start)
    in
    List.iter bound (operands u)
  in
  List.iter end_before (List.rev lines);
  (* The cycles in which a processor starts all that it holds. *)
  let span = held / starts in
  let earliest a b = Int.compare (ends a) (ends b) in
  (* The first of [us], as few as have last cycles that keep a processor busy,
     and one at least, and what they need of the lines that end before those
     cycles, what must end first before the rest. *)
  let row us =
    let met = Tbl.create 64 and work = ref 0 and before = ref [] in
    let rec add ~since u =
      if is_left u && not (Tbl.mem met u) then
        if ends u <= since then before := u :: !before
        else begin
          Tbl.replace met u ();
          work := !work + List.length (instructions u);
          List.iter (add ~since) (operands u)
        end
    in
    let rec take us =
      match Seq.uncons us with
      | None -> []
      | Some (u, us) ->
          add ~since:(ends u - span) u;
          u :: (if !work < held then take us else [])
    in
    let row = take us in
    (row, List.stable_sort earliest (List.rev !before))
  in
  let effects = effects ~own lines in
  (* The lines [us], listed by need, by time, those for their effects as in
     [stored]. One with cycles to spare, or that waits for nothing, as a load,
     comes where it is read: listed earlier, it would only hold a register. *)
  let by_time us ~stored =
    let effects = effects stored in
    let operands u =
      operands u @ Option.to_list (Option.join (Tbl.find_opt effects u))
    in
    let is_pressed u =
      let start = Tbl.find soonest u - cycles u in
      start > 0 && ends u = start + cycles u
    in
    let pressed = List.stable_sort earliest (List.filter is_pressed us) in
    sequence ~operands (pressed @ us)
  in
  (* By need, a row's chains come one after another. By time they come beside
     each other, which takes registers. Its stores leave nothing held to sort
     them by, so they keep the kernel's order. Where they share values, that may
     take registers too. A row of one axis then goes up in memory, as a
     processor fetches ahead. *)
  let place_row row =
    let needed = sequence ~operands row in
    let timed stored = by_time needed ~stored in
    place
      [
        lazy (timed (sequence ~operands:in_order row));
        lazy (timed needed);
        lazy needed;
      ]
  in
  let rec list = function
    | [] -> ()
    | u :: us when not (is_left u) -> list us
    | u :: _ as us ->
        let left = Seq.filter is_left (List.to_seq us) in
        let row, before = row (Seq.take_while (with_ u) left) in
        list before;
        place_row row;
        list us
  in
  list

exception Waits_for of Ops.t

(* The lines [needed] for [goals], which [sequence] lists, one of which may come
   before what it is computed for: one that is the last to read as many units as
   it writes for others. Of those lines and the goals, the one after which the
   fewest units are held comes next, with what computes it. [held] is what is
   held before them.

   A line placed has the computations that rest on it weighed again, and a
   weight lists its computation. So the cost grows with the lines, times the
   computations that share a line or a value, which are few unless many values
   are held at once. *)
let ended_first values held ~is_left ~sequence ~needed goals =
  let lines = to_array needed and place_of = Tbl.create 256 in
  Array.iteri (fun i u -> Tbl.replace place_of u i) lines;
  let placed = Tbl.create 256 in
  let is_left u = is_left u && not (Tbl.mem placed u) in
  (* How many lines are to read each value held. *)
  let to_read = Hashtbl.create 256 in
  Hashtbl.iter (fun id (h : held) -> Hashtbl.replace to_read id h.to_read) held;
  let next = ref Places.empty in
  let is_next u = is_left u && Places.mem (Tbl.find place_of u) !next in
  let come u =
    if is_left u then
      Option.iter
        (fun i -> next := Places.add i !next)
        (Tbl.find_opt place_of u)
  in
  let is_last r = Hashtbl.find_opt to_read r.id = Some 1 in
  let come_early u =
    let { reads; writes; _ } = values.line u in
    let ended = List.filter is_last reads in
    let units = List.fold_left (fun n (r : value) -> n + r.units) 0 in
    if ended <> [] && units writes <= units ended then come u
  in
  (* What each of [next] and what computes it add to the units held, or [None]
     if it waits for another of them that its computation takes. That stands
     until a line it rests on is placed: [rests] is, by line, what rests on
     it. *)
  let weights = Hashtbl.create 64 in
  let rests = Array.make (Array.length lines) [] in
  (* A computation rests on its lines, and for each value that others read too
     on one of those past it: the computation frees the value once all of them
     are placed. By then a line it rests on is placed too where a line of its
     own has become the last to read a value, and may come next itself. *)
  let weigh i =
    let u = lines.(i) and own = Tbl.create 16 in
    let rest_on s =
      let add k = rests.(k) <- i :: rests.(k) in
      Option.iter add (Tbl.find_opt place_of s)
    in
    let is_needed s =
      if s != u && is_next s then raise_notrace (Waits_for s);
      is_left s
    in
    let is_past { u; _ } = is_left u && not (Tbl.mem own u) in
    let read = Hashtbl.create 16 in
    let add_read n r =
      let k = 1 + Option.value (Hashtbl.find_opt read r.id) ~default:0 in
      Hashtbl.replace read r.id k;
      if k = 1 then
        Option.iter
          (fun line -> rest_on line.u)
          (List.find_opt is_past r.readers);
      let left = Option.value (Hashtbl.find_opt to_read r.id) ~default:r.uses in
      if k = left then n - r.units else n
    in
    let add n u =
      let { reads; writes; _ } = values.line u in
      let n = List.fold_left add_read n reads in
      List.fold_left (fun n (r : value) -> n + r.units) n writes
    in
    match sequence ~is_left:is_needed [ u ] with
    | us ->
        List.iter (fun u -> Tbl.replace own u ()) us;
        List.iter rest_on us;
        Some (List.fold_left add 0 us)
    | exception Waits_for s ->
        rest_on s;
        None
  in
  let least i best =
    if not (Hashtbl.mem weights i) then Hashtbl.replace weights i (weigh i);
    match (Hashtbl.find weights i, best) with
    | None, _ -> best
    | Some n, Some (least, _) when least <= n -> best
    | Some n, _ -> Some (n, i)
  in
  let order = ref [] in
  let place u =
    let i = Tbl.find place_of u and { reads; writes; _ } = values.line u in
    let read r =
      match Hashtbl.find to_read r.id with
      | 1 -> Hashtbl.remove to_read r.id
      | n -> Hashtbl.replace to_read r.id (n - 1)
    in
    List.iter read reads;
    List.iter (fun r -> Hashtbl.replace to_read r.id r.uses) writes;
    Tbl.replace placed u ();
    order := u :: !order;
    next := Places.remove i !next;
    List.iter (Hashtbl.remove weights) rests.(i);
    let free r =
      if is_last r then
        List.find_opt (fun line -> is_left line.u) r.readers
        |> Option.iter (fun { u; _ } -> if Tbl.mem place_of u then come_early u)
    in
    List.iter free (reads @ writes)
  in
  (* One alone needs no weight. *)
  let best () =
    match (Places.min_elt_opt !next, Places.max_elt_opt !next) with
    | Some i, Some last when i < last ->
        Option.map snd (Places.fold least !next None)
    | alone, _ -> alone
  in
  let rec go () =
    match best () with
    | Some i ->
        List.iter place (sequence ~is_left [ lines.(i) ]);
        go ()
    | None -> ()
  in
  List.iter come_early needed;
  List.iter come goals;
  go ();
  List.rev !order

(* Whether [lines] write no more units than each of [files] has, of which none
   can then be outside. *)
let fit ~files (lazy { file; named_by }) lines =
  let left =
    Array.of_list
      (List.map (fun (f : Isa.file) -> List.length f.registers) files)
  in
  let write unit =
    let k, units = file.(unit) in
    left.(k) <- left.(k) - units
  in
  List.iter (fun u -> List.iter write (snd (named_by u))) lines;
  Array.for_all (fun n -> n >= 0) left

let rec need ~files (isa : Isa.t) names lines =
  let list = need ~files isa names in
  let lines, own, sources = folded ~list lines in
  (* The lines between two bounds are a block, and a bound is one by itself. *)
  let block = Tbl.create 256 and blocks = ref 0 in
  let number u =
    if is_bound u then incr blocks;
    Tbl.replace block u !blocks;
    if is_bound u then incr blocks
  in
  List.iter number lines;
  let with_ u s = Tbl.find_opt block s = Tbl.find_opt block u in
  let is_held u = dtype u <> Dtype.Void && not (is_literal u) in
  let need = Tbl.create 256 and read = Tbl.create 256 in
  let needed u = Option.value (Tbl.find_opt need u) ~default:0 in
  let most_first a b = Int.compare (needed b) (needed a) in
  let in_order u =
    if is_bound u then [] else List.filter (with_ u) (sources u)
  in
  let sorted = Tbl.create (List.length lines) in
  let operands u = Tbl.find sorted u in
  let holds u = if is_held u then 1 else 0 in
  (* An operand is computed while those before it are held. *)
  let count u =
    Tbl.replace sorted u (List.stable_sort most_first (in_order u));
    let add (held, most) s =
      Tbl.replace read s ();
      (held + holds s, Int.max most (held + needed s))
    in
    let _, most = List.fold_left add (0, 0) (operands u) in
    Tbl.replace need u (Int.max (holds u) most)
  in
  List.iter count lines;
  (* The lines for [goals] that [is_left], and they, each after its
     [operands]. *)
  let sequence ~is_left ~operands goals =
    let met = Tbl.create 64 in
    let rec add listed u =
      if Tbl.mem met u || not (is_left u) then listed
      else begin
        Tbl.replace met u ();
        u :: List.fold_left add listed (operands u)
      end
    in
    List.rev (List.fold_left add [] goals)
  in
  let is_last u = is_bound u || not (Tbl.mem read u) in
  let goals = List.filter is_last lines in
  (* A register that holds a value before the list starts does from the
     start. *)
  let first = List.filter (is Op.Buffer) lines in
  let by_need () =
    sequence ~is_left:(Fun.const true) ~operands (first @ goals)
    |> List.concat_map own
  in
  match isa.pace with
  | None -> by_need ()
  | Some (Waits _) when fit ~files names (List.concat_map own lines) ->
      by_need ()
  | Some pace ->
      let values = values_of names ~own lines in
      let now = ref (start ~files values) and order = ref [] in
      let placed = Tbl.create (List.length lines) in
      let is_left u = not (Tbl.mem placed u) in
      let place orders =
        let us, st = least values !now orders in
        now := st;
        List.iter (fun u -> Tbl.replace placed u ()) us;
        order := List.rev_append (List.concat_map own us) !order
      in
      place [ lazy (sequence ~is_left ~operands first) ];
      (match pace with
      | Holds { latency; held = most; starts } ->
          let sequence = sequence ~is_left in
          beside ~latency ~held:most ~starts ~own ~in_order ~operands ~with_
            ~is_left ~sequence ~place lines goals
      | Waits _ ->
          let sequence = sequence ~operands in
          let rec list = function
            | [] -> ()
            | u :: _ as us ->
                let goals = List.take_while (with_ u) us in
                let needed = sequence ~is_left goals in
                let early () =
                  ended_first values !now.held ~is_left ~sequence ~needed goals
                in
                place [ lazy needed; lazy (early ()) ];
                list (List.drop_while (with_ u) us)
          in
          list goals);
      List.rev !order

(* Waits

   A pass of its own, after [by_need]. That takes as many chains as keep a
   processor busy that holds instructions, even past its registers, as the stack
   costs less than the wait. Registers only choose the order of the lines taken.
   A thread gains nothing past its registers: a line may come up into a wait
   only if those held there allow, and only a list tells that. *)

module Times = Set.Make (struct
  type t = int * int

  let compare (t0, i0) (t1, i1) =
    match Int.compare t0 t1 with 0 -> Int.compare i0 i1 | c -> c
end)

(* The order of [lines], none a bound. [freed], [fits], [lacks] and [hold] are
   what [moving] says of the whole list, once the lines before them are placed.
   A line is named by its place among them. An instruction moves the clock by a
   cycle. A line goes from [left], the lines it has to follow, to [coming], by
   the cycle at which it can read them, and once the clock is there to [ready],
   where lines that free the same are asked as one whether they fit. The [first]
   line not yet placed is always in one of the two and always fits, so that
   waiting for what is coming ends. [refused] is told where the thread waits
   while a line that would not [lacks] room. *)
let spread ~own ~sources ~latency ~busy ~kept ~refused
    (freed, fits, lacks, hold) lines =
  let effects = effects ~own lines lines in
  let lines = to_array lines in
  let count = Array.length lines in
  let follows = Array.make count 0 in
  let followers = Array.make count [] in
  let follow i first =
    follows.(i) <- follows.(i) + 1;
    followers.(first) <- i :: followers.(first)
  in
  let instructions u = List.length (List.filter (is Op.Call) (own u)) in
  let cycles = Array.map instructions lines in
  let place_of = Tbl.create count in
  let link i u =
    let follow_source s = Option.iter (follow i) (Tbl.find_opt place_of s) in
    List.iter follow_source (sources u);
    Option.join (Tbl.find_opt effects u) |> Option.iter follow_source;
    Tbl.replace place_of u i
  in
  Array.iteri link lines;
  let left = Array.copy follows and cycle = Array.make count 0 in
  let clock = ref 0 and order = ref [] in
  (* The cycle from which the way to memory is free. *)
  let served = ref 0 in
  let first = ref 0 and placed = Array.make count false in
  let coming = ref Times.empty in
  (* The ready lines, by what placing one frees: all of them, and those that
     keep one source by one place. [groups] is those that a line is in, none if
     it is not ready. *)
  let ready = ref [] in
  let keeping = Tbl.create 16 in
  let that_keep (place, s) =
    let places = Option.value ~default:[] (Tbl.find_opt keeping s) in
    match List.assoc_opt place places with
    | Some ready -> ready
    | None ->
        let ready = ref [] in
        Tbl.replace keeping s ((place, ready) :: places);
        ready
  in
  let keep_same =
    Helpers.init_array count ~fill:[] (fun i ->
        List.map that_keep (kept lines.(i)))
  in
  let groups = Array.make count [] in
  let leave i =
    List.iter (fun group -> group := Places.remove i !group) groups.(i);
    groups.(i) <- []
  in
  let enter i =
    let freed = freed lines.(i) in
    let group ready =
      match List.assoc_opt freed !ready with
      | Some group ->
          group := Places.add i !group;
          group
      | None ->
          let group = ref (Places.singleton i) in
          ready := (freed, group) :: !ready;
          group
    in
    leave i;
    groups.(i) <- List.map group (ready :: keep_same.(i))
  in
  (* The last reader of a register may be past the bound that ends [lines]. *)
  let enter_again u =
    match Tbl.find_opt place_of u with
    | Some i when groups.(i) <> [] -> enter i
    | _ -> ()
  in
  (* The ready lines that keep what the last line did. *)
  let kept_too = ref [] in
  let come i =
    let at = if cycles.(i) > 0 then cycle.(i) else 0 in
    coming := Times.add (at, i) !coming
  in
  let place i =
    let u = lines.(i) in
    order := List.rev_append (own u) !order;
    leave i;
    kept_too := keep_same.(i);
    List.iter enter_again (hold u);
    placed.(i) <- true;
    while !first < count && placed.(!first) do
      incr first
    done;
    (* What a compare reads, or a line that is no instruction, is read by its
       readers. *)
    let start =
      match if is Op.Call u then busy u else 0 with
      | 0 -> !clock
      | n ->
          let start = Int.max !clock !served in
          served := start + n;
          start
    in
    let read_at =
      if not (is Op.Call u) then !clock + cycles.(i) |> Int.max cycle.(i)
      else if Tbl.mem effects u then !clock
      else if dtype u <> Dtype.Void then start + latency u
      else cycle.(i)
    in
    clock := !clock + cycles.(i);
    let pass j =
      cycle.(j) <- Int.max cycle.(j) read_at;
      left.(j) <- left.(j) - 1;
      if left.(j) = 0 then come j
    in
    List.iter pass followers.(i)
  in
  let next () =
    let earlier found (freed, places) =
      match Places.min_elt_opt !places with
      | Some i when i < found && (i = !first || fits freed lines.(i)) -> i
      | _ -> found
    in
    let earliest found ready = List.fold_left earlier found !ready in
    let first = List.fold_left earliest count in
    match first !kept_too with i when i < count -> i | _ -> first [ ready ]
  in
  (* Whether the ready lines that free the same lack room. The first of them
     passes the fewest lines, so where it lacks room they all do. *)
  let is_short (freed, places) =
    match Places.min_elt_opt !places with
    | Some i -> lacks freed lines.(i)
    | None -> false
  in
  let rec go () =
    match Times.min_elt_opt !coming with
    | Some ((at, i) as soonest) when at <= !clock ->
        coming := Times.remove soonest !coming;
        enter i;
        go ()
    | soonest -> (
        match (next (), soonest) with
        | i, _ when i < count ->
            place i;
            go ()
        | _, Some (at, _) ->
            if List.exists is_short !ready then refused ();
            clock := at;
            go ()
        | _, None -> ())
  in
  Array.iteri (fun i n -> if n = 0 then come i) left;
  go ();
  List.rev !order

let line_by_line isa ~files ~lines order =
  values_of (lazy (names_of ~files isa lines)) ~own:(fun u -> [ u ]) order

let most_held ~threads (isa : Isa.t) lines =
  let files = isa.files threads in
  Array.to_list (most ~files (line_by_line isa ~files ~lines lines) lines)

let reads_outside ~threads (isa : Isa.t) ~lines order =
  let files = isa.files threads in
  let values = line_by_line isa ~files ~lines order in
  let st = start ~files values in
  List.iter (place values st) order;
  reads_from st

let wait ~workgroups ~threads ~files (isa : Isa.t) names lines =
  match isa.pace with
  | Some (Waits { latency; busy; kept; room }) ->
      (* What files hold is of all lines, those of a branch among them. *)
      let whole = values_of names ~own:(fun u -> [ u ]) lines in
      let held = Array.to_list (most ~files whole lines) in
      let had =
        List.map (fun (f : Isa.file) -> List.length f.registers) files
      in
      (* What they may hold: as many as they have and the launch lets them in
         [few], or all that they have in [all], and as many as they do in both.
         Only a file [growing] from one to the other can lack in the first what
         the second gives. *)
      let size most = Array.of_list (List.map2 Int.max held most) in
      let few =
        size (List.map2 Int.min had (room lines ~workgroups ~threads held))
      and all = size had in
      let grows k = few.(k) < all.(k) in
      let growing = List.filter grows (List.init (Array.length all) Fun.id) in
      let is_folded = List.exists Isa.gives_value lines in
      let rec list ~size ~refused lines =
        let list = list ~size ~refused in
        let lines, own, sources = folded ~list lines in
        let values = if is_folded then values_of names ~own lines else whole in
        let ((_, _, _, hold) as moving) =
          moving ~files ~size ~growing values lines
        in
        let spread = spread ~own ~sources ~latency ~busy ~kept ~refused in
        let close (order, block) =
          List.rev_append (spread moving (List.rev block)) order
        in
        let add (order, block) u =
          if is_bound u then begin
            let order = close (order, block) in
            ignore (hold u : Ops.t list);
            (u :: order, [])
          end
          else (order, u :: block)
        in
        List.rev (close (List.fold_left add ([], []) lines))
      in
      let listed size =
        let has_room = ref true in
        let refused () = has_room := false in
        let lines = list ~size ~refused lines in
        (lines, !has_room)
      in
      let ordered, has_room = listed few in
      if has_room then ordered
      else
        let fewer_groups, has_room = listed all in
        if has_room then fewer_groups else ordered
  | Some (Holds _) | None -> lines

let by_need ~threads (isa : Isa.t) lines =
  let files = isa.files threads in
  need ~files isa (lazy (names_of ~files isa lines)) lines

let by_wait ~workgroups ~threads (isa : Isa.t) lines =
  let files = isa.files threads in
  wait ~workgroups ~threads ~files isa (lazy (names_of ~files isa lines)) lines

let order ~workgroups ~threads (isa : Isa.t) lines =
  let files = isa.files threads in
  let names = lazy (names_of ~files isa lines) in
  need ~files isa names lines |> wait ~workgroups ~threads ~files isa names

(* Chaining loops *)

(* There are three relationships between the loops x and y: nested, when ending
   x depends on ending y and ending y depends on range x; dependent, when ending
   x depends on ending y and ending y does not depend on range x; independent,
   when ending x does not depend on ending y. Everything is nested inside the
   sink. *)

let is_loop u = match op u with Op.End | Op.Backedge -> true | _ -> false

let rec pairs = function
  | x :: (y :: _ as rest) -> (x, y) :: pairs rest
  | _ -> []

let add_control_flow sink =
  let nodes = toposort ~calls:Skip sink in
  let loops = List.filter is_loop nodes in
  (* The loops that run inside each range, in the order they are met. *)
  let inside = Tbl.create 64 in
  let enter x =
    List.iter (fun r -> Tbl.push inside r x) (Nodes.to_list (ranges x))
  in
  List.iter enter (List.rev loops);
  (* The loops each node is or depends on, as a set of bits. *)
  let bits = Tbl.create 64 and before = Tbl.create 256 in
  List.iteri (fun i x -> Tbl.replace bits x Bigint.(shift_left one i)) loops;
  let bit u = Option.value (Tbl.find_opt bits u) ~default:Bigint.zero in
  let union f = List.fold_left (fun set u -> Bigint.logor set (f u)) in
  let visit u =
    let set = union (Tbl.find before) (bit u) (src_without_body u) in
    Tbl.replace before u set
  in
  List.iter visit nodes;
  let nested = Tbl.create 64 and subs = ref [] in
  (* A loop's or the sink's children run one after another, those that depend on
     fewer of their siblings first, the first inside the loop's range. The
     ordering dependency goes on the range's bound, wrapped in an AFTER, so that
     a range keeps one source. *)
  let chain parent =
    let is_sink = op parent = Op.Sink in
    let operations, children =
      (if is_sink then loops else Tbl.listed inside (nth parent 1))
      |> List.filter (fun x -> not (Tbl.mem nested x))
      |> List.partition Isa.gives_value
    in
    List.iter (fun x -> Tbl.replace nested x ()) (operations @ children);
    let family = union bit Bigint.zero children in
    let siblings_before x =
      Bigint.(popcount (logand (Tbl.find before x) family))
    in
    let order =
      List.map (fun x -> (siblings_before x, x)) children
      |> List.stable_sort (fun (n0, _) (n1, _) -> Int.compare n0 n1)
      |> List.map snd
    in
    let after_previous (x, y) =
      let r = nth y 1 in
      if Nodes.mem r (ranges x) || (is_loop x && nth x 1 == r) then
        invalid_arg
          (Printf.sprintf "range %s would run after a loop that depends on it"
             (range_str r));
      subs := (r, replace ~src:[ after (nth r 0) [ x ] ] r) :: !subs
    in
    List.iter after_previous
      (pairs (if is_sink then order else nth parent 1 :: order));
    (* An operation runs where what reads it needs it, but in its loop. *)
    let is_in r x = Nodes.mem r (ranges (nth x 1)) in
    if not is_sink then
      let r = nth parent 1 in
      List.filter (fun x -> not (is_in r x)) operations
      |> List.iter (fun x -> after_previous (r, x))
  in
  List.iter chain (loops @ [ sink ]);
  substitute ~calls:Skip ~pass:Fixed_point sink (List.rev !subs)

(* Splitting ends *)

let do_split_ends e =
  let close ret r = end_ ret [ r ] in
  Some (List.fold_left close (nth e 0) (closed_ranges e))

let pm_split_ends =
  Pattern_matcher.(
    v (fun () ->
        [ rule (Upat.op Op.End ~name:"e") (fun m -> do_split_ends (m "e")) ]))
