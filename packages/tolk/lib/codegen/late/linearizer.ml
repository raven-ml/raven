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

(* The register that [r] is, or is a part of. *)
let whole r = match Isa.part_of r with Some (r, _, _) -> r | None -> r

(* A register, held while a placed line writes it and [to_read] of [readers],
   the lines that read it, are not placed. *)
type register = {
  file : int;
  units : int;
  mutable first : Ops.t option; (* the first line to name it *)
  mutable readers : Ops.t list; (* the last first *)
  mutable unread : Ops.t list; (* those from the last not yet placed on *)
  mutable to_read : int;
  mutable is_held : bool;
}

(* What files hold as lines are placed one after another, those not yet placed
   to follow in the order of the list. [freed u] is the units of each file that
   placing [u] frees. [fits freed u] is whether a file for which [u] frees less
   than none has that many left there and after each line that [u] passes. [hold
   u] places [u], and is the lines that free more for it: each is now the last
   to read a register. *)
type held = {
  freed : Ops.t -> int array;
  fits : int array -> Ops.t -> bool;
  hold : Ops.t -> Ops.t list;
}

(* The most units that each of [files] holds of [lines] of [isa] in an order of
   them, and what files of given units hold of them, from none placed. *)
let holding ~files (isa : Isa.t) ~own ~sources lines =
  let file_of = Isa.file_of files and count = List.length files in
  (* The registers of no file, as flags, are [None]. *)
  let registers = Tbl.create 256 in
  let register name = Option.join (Tbl.find_opt registers (whole name)) in
  let define { Isa.name; choices } =
    let of_file file =
      let units = Isa.units (List.hd choices) in
      let first = None and readers = [] and unread = [] in
      { file; units; first; readers; unread; to_read = 0; is_held = false }
    in
    if not (Tbl.mem registers (whole name)) then
      Tbl.replace registers (whole name) (Option.map of_file (file_of choices))
  in
  let defined u = List.concat_map (Isa.defined isa) (own u) in
  List.iter (fun u -> List.iter define (defined u)) lines;
  let distinct rs =
    let add rs r = if List.memq r rs then rs else r :: rs in
    List.fold_left add [] rs
  in
  (* The registers a line names, each with how many of its readers the line
     is. *)
  let named = Tbl.create 256 in
  let name u =
    let read s = Option.bind (Isa.vdef s) register in
    let again = List.concat_map Isa.listed_again (own u) in
    let operands = sources u @ List.concat_map src_without_body again in
    let reads = distinct (List.filter_map read operands) in
    let writes = List.filter_map (fun d -> register d.Isa.name) (defined u) in
    let names = distinct (reads @ writes) in
    List.iter (fun r -> r.readers <- u :: r.readers) reads;
    let with_reads r = (r, Bool.to_int (List.memq r reads)) in
    Tbl.replace named u (List.map with_reads names)
  in
  List.iter name lines;
  let unplaced () =
    let unplaced r =
      r.unread <- r.readers;
      r.to_read <- List.length r.readers;
      r.is_held <- false
    in
    Tbl.iter (fun _ r -> Option.iter unplaced r) registers
  in
  let freed u =
    let by_file = Array.make count 0 in
    let free (r, reads) =
      let is_held = Bool.to_int (r.to_read > reads) in
      by_file.(r.file) <-
        by_file.(r.file) + (r.units * (Bool.to_int r.is_held - is_held))
    in
    List.iter free (Tbl.find named u);
    by_file
  in
  let read (r, reads) =
    r.to_read <- r.to_read - reads;
    r.is_held <- r.to_read > 0
  in
  (* What each line adds to what each file holds, in the order of the list. *)
  let added lines =
    unplaced ();
    let add u =
      let freed = freed u in
      List.iter read (Tbl.find named u);
      Array.map Int.neg freed
    in
    let added = Array.of_list (List.map add lines) in
    Array.init count (fun k -> Array.map (fun by_file -> by_file.(k)) added)
  in
  let most_of added =
    let add (held, most) n = (held + n, Int.max most (held + n)) in
    snd (Array.fold_left add (0, 0) added)
  in
  let most lines = Array.map most_of (added lines) in
  let hold_in size =
    let place_of = Tbl.create 256 in
    let place i u =
      let begins (r, _) = if Option.is_none r.first then r.first <- Some u in
      Tbl.replace place_of u i;
      List.iter begins (Tbl.find named u)
    in
    List.iteri place lines;
    let added = added lines in
    unplaced ();
    let room = Array.copy size and lines = Array.of_list lines in
    let placed = Tbl.create 256 in
    let is_left u = not (Tbl.mem placed u) in
    (* The first line not yet placed: those before it add nothing. *)
    let first = ref 0 in
    let fits freed u =
      let place = Tbl.find place_of u in
      let fits k n =
        let rec has i left =
          left >= 0 && (i >= place || has (i + 1) (left - added.(k).(i)))
        in
        n >= 0 || has !first (room.(k) + n)
      in
      Array.for_all Fun.id (Array.mapi fits freed)
    in
    (* Where a register is held from an earlier line on than in the list, or
       until an earlier one, its [first] line or its last reader left no longer
       adds what it did. *)
    let hold u =
      let held = List.map (fun (r, _) -> r.is_held) (Tbl.find named u) in
      let free k n =
        room.(k) <- room.(k) + n;
        added.(k).(Tbl.find place_of u) <- 0
      in
      Array.iteri free (freed u);
      Tbl.replace placed u ();
      while !first < Array.length lines && not (is_left lines.(!first)) do
        incr first
      done;
      let less r v =
        let i = Tbl.find place_of v and added = added.(r.file) in
        added.(i) <- added.(i) - r.units
      in
      let place was_held (r, reads) =
        read (r, reads);
        if r.is_held && not was_held then
          Option.iter (fun v -> if is_left v then less r v) r.first;
        let is_last = match r.unread with v :: _ -> v == u | [] -> false in
        r.unread <- List.drop_while (Fun.negate is_left) r.unread;
        if is_last && r.is_held then less r (List.hd r.unread);
        if r.to_read = 1 then List.find_opt is_left r.readers else None
      in
      List.filter_map Fun.id (List.map2 place held (Tbl.find named u))
    in
    { freed; fits; hold }
  in
  (most, hold_in)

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
   lists lines, each after its [operands], or what it reads [in_order], [place]
   places a list, and [fits] compares the registers that two orders of the same
   lines take. *)
let beside ~latency ~held ~starts ~own ~in_order ~operands ~with_ ~is_left
    ~sequence ~fits ~place lines =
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
     processor fetches ahead. That list comes first, as one that fits is taken
     whatever the others hold. *)
  let place_row row =
    let needed = sequence ~operands row in
    let fits = fits needed in
    let timed stored best =
      let us = by_time needed ~stored in
      if fits us ~than:best then us else Lazy.force best
    in
    let by_need = lazy (timed needed (lazy needed)) in
    place (timed (sequence ~operands:in_order row) by_need)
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

let rec by_need ~threads (isa : Isa.t) lines =
  let lines, own, sources = folded ~list:(by_need ~threads isa) lines in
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
  let placed = Tbl.create 256 and order = ref [] in
  let is_left u = not (Tbl.mem placed u) in
  (* What is left to place for [goals], and they, each after its [operands]. *)
  let sequence ~operands goals =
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
  let place =
    List.iter (fun u ->
        Tbl.replace placed u ();
        order := List.rev_append (own u) !order)
  in
  (* Whether the order [us] of [lines] holds no more registers of a file than
     there are, or than the order [than]. *)
  let files = isa.files threads in
  let count (file : Isa.file) = List.length file.registers in
  let size = Array.of_list (List.map count files) in
  let fits lines =
    let most, _ = holding ~files isa ~own ~sources lines in
    fun us ~than ->
      let held = most us in
      Array.for_all2 ( <= ) held size
      || Array.for_all2 ( <= ) held
           (Array.map2 Int.max size (most (Lazy.force than)))
  in
  (* A register that holds a value before the list starts does from the
     start. *)
  place (sequence ~operands (List.filter (is Op.Buffer) lines));
  let is_last u = is_bound u || not (Tbl.mem read u) in
  let list =
    match isa.pace with
    | Some (Holds { latency; held; starts }) ->
        beside ~latency ~held ~starts ~own ~in_order ~operands ~with_ ~is_left
          ~sequence ~fits ~place lines
    | Some (Waits _) | None -> fun us -> place (sequence ~operands us)
  in
  list (List.filter is_last lines);
  List.rev !order

(* Waits

   A pass of its own, after [by_need]. That takes as many chains as keep a
   processor busy that holds instructions, even past its registers, as the stack
   costs less than the wait. Registers only choose the order of the lines taken.
   A thread gains nothing past its registers: a line may come up into a wait
   only if those held there allow, and only a list tells that. *)

module Places = Set.Make (Int)

module Times = Set.Make (struct
  type t = int * int

  let compare (t0, i0) (t1, i1) =
    match Int.compare t0 t1 with 0 -> Int.compare i0 i1 | c -> c
end)

(* The order of [lines], none a bound, for each [kept] and what is held as they
   start. A line is named by its place among them. An instruction moves the
   clock by a cycle. A line goes from [left], the lines it has to follow, to
   [coming], by the cycle at which it can read them, and once the clock is there
   to [ready], where lines that free the same are asked as one whether they fit.
   The [first] line not yet placed is always in one of the two and always fits,
   so that waiting for what is coming ends. *)
let spread ~own ~sources ~latency lines =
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
  let place_of = Tbl.create count and writer = Tbl.create 16 in
  let link i u =
    let follow_source s = Option.iter (follow i) (Tbl.find_opt place_of s) in
    List.iter follow_source (sources u);
    Option.join (Tbl.find_opt effects u) |> Option.iter follow_source;
    let write r =
      let r = whole r in
      let earlier = Tbl.find_opt writer r in
      if earlier <> Some i then Option.iter (follow i) earlier;
      Tbl.replace writer r i
    in
    List.iter write
      (List.filter_map Isa.vdef (List.concat_map Isa.regs (own u)));
    Tbl.replace place_of u i
  in
  Array.iteri link lines;
  fun ~kept { freed; fits; hold } ->
    let left = Array.copy follows and cycle = Array.make count 0 in
    let clock = ref 0 and order = ref [] in
    let first = ref 0 and placed = Array.make count false in
    let coming = ref Times.empty in
    (* The ready lines, by what placing one frees: all of them, and those that
       keep one source by one place. [groups] is those that a line is in, none
       if it is not ready. *)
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
      let read_at =
        if not (is Op.Call u) then !clock + cycles.(i) |> Int.max cycle.(i)
        else if Tbl.mem effects u then !clock
        else if dtype u <> Dtype.Void then !clock + latency u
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
              clock := at;
              go ()
          | _, None -> ())
    in
    Array.iteri (fun i n -> if n = 0 then come i) left;
    go ();
    List.rev !order

let by_wait ~workgroups ~threads (isa : Isa.t) lines =
  match isa.pace with
  | Some (Waits { latency; kept; room }) ->
      let files = isa.files threads in
      (* What a launch lets files hold is of all its lines, those of a branch
         among them. *)
      let size =
        let own u = [ u ] and sources = src_without_body in
        let count (file : Isa.file) = List.length file.registers in
        let most, _ = holding ~files isa ~own ~sources lines in
        Array.to_list (most lines)
        |> room lines ~workgroups ~threads
        |> List.map2 Int.min (List.map count files)
        |> Array.of_list
      in
      let rec list lines =
        let lines, own, sources = folded ~list lines in
        let held = snd (holding ~files isa ~own ~sources lines) size in
        (* Each part, a bound or the lines between two, lists itself after the
           lines before it. *)
        let close (parts, block) =
          let walk = spread ~own ~sources ~latency (List.rev block) in
          (fun order -> List.rev_append (walk ~kept held) order) :: parts
        in
        let bound u order =
          ignore (held.hold u : Ops.t list);
          u :: order
        in
        let add (parts, block) u =
          if is_bound u then (bound u :: close (parts, block), [])
          else (parts, u :: block)
        in
        let parts = List.rev (close (List.fold_left add ([], []) lines)) in
        List.rev (List.fold_left (fun order part -> part order) [] parts)
      in
      list lines
  | Some (Holds _) | None -> lines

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
