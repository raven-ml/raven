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

let readers nodes =
  let readers = Tbl.create 256 in
  let read u s = Tbl.push readers s u in
  List.iter (fun u -> List.iter (read u) (src_without_body u)) nodes;
  Tbl.listed readers

let read_only_by ~stays ~readers nodes is_in =
  let found = Tbl.create 64 in
  let visit u =
    let is_found () =
      let readers = readers u in
      readers <> [] && List.for_all (Tbl.mem found) readers && not (stays u)
    in
    if is_in u || is_found () then Tbl.replace found u ()
  in
  List.iter visit (List.rev nodes);
  Tbl.mem found

(* The branches that each of [nodes] runs in without depending on them: those
   that all its readers run in, where it runs in the loops around them. What
   others are ordered after stays outside, as a store whose memory is read once
   the kernel is over, and a buffer has its place from the kernel's start. *)
let run_in nodes =
  let inside = Tbl.create 16 in
  let found u = Tbl.listed inside u in
  match List.filter Isa.is_branch nodes with
  | [] -> found
  | branches ->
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
  let lst = Array.of_list nodes and run_in = run_in nodes in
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
  let priorities = Array.map (fun u -> priority ~branches:(run_in u) u) lst in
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

(* A loop or a branch starts or ends on these, which keep their places. *)
let is_bound u =
  match op u with
  | Op.Range | Op.End | Op.Backedge | Op.If | Op.Endif | Op.Sink -> true
  | _ -> false

(* The order [linearize] gives by structure lists together the chains that do
   not wait for each other, as the two halves of wide lanes. A longer block runs
   faster so, though it holds the values of every chain at once and moves some
   to the stack. The likely cause is that a processor runs together only chains
   that it holds at once.

   Both bounds are measured, on x86-64 alone (a Core Ultra 5 235), and untimed
   on arm64 and on riscv64 with vectors. That order pays from 300 to 400
   instructions; [window] is above that. A block that holds more than [files]
   values for each register is listed by need, for one kernel that is slower
   otherwise. *)
let window = 512
let files = 8

(* [lines] with each branch that gives a value as one line, its end, and by that
   end the branch's lines, their body listed by [list], and what they read of
   others. *)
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
  (lines, branches, sources)

let rec by_need ~registers lines =
  let lines, branches, sources = folded ~list:(by_need ~registers) lines in
  let is_bound u = is_bound u && not (Tbl.mem branches u) in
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
  (* The instructions of each block, and the most values it holds in the order
     of its lines. *)
  let sizes = Array.make (!blocks + 1) 0 in
  let most_held = Array.make (!blocks + 1) 0 in
  let live = Tbl.create 256 in
  let measure u =
    let b = Tbl.find block u in
    let hold s = if is_held s && with_ u s then Tbl.replace live s () in
    Tbl.remove live u;
    List.iter hold (sources u);
    if is Op.Call u then sizes.(b) <- sizes.(b) + 1;
    most_held.(b) <- Int.max most_held.(b) (Tbl.length live)
  in
  List.iter measure (List.rev lines);
  let keeps_order u =
    let b = Tbl.find block u in
    sizes.(b) > window && most_held.(b) <= files * registers
  in
  let need = Tbl.create 256 and read = Tbl.create 256 in
  let needed u = Option.value (Tbl.find_opt need u) ~default:0 in
  let most_first a b = Int.compare (needed b) (needed a) in
  let operands u =
    if is_bound u || keeps_order u then []
    else List.stable_sort most_first (List.filter (with_ u) (sources u))
  in
  let holds u = if is_held u then 1 else 0 in
  (* An operand is computed while those before it are held. *)
  let count u =
    let add (held, most) s =
      Tbl.replace read s ();
      (held + holds s, Int.max most (held + needed s))
    in
    let _, most = List.fold_left add (0, 0) (operands u) in
    Tbl.replace need u (Int.max (holds u) most)
  in
  List.iter count lines;
  let placed = Tbl.create 256 and order = ref [] in
  let rec place u =
    if not (Tbl.mem placed u) then begin
      Tbl.replace placed u ();
      List.iter place (operands u);
      let own = Option.value (Tbl.find_opt branches u) ~default:[ u ] in
      order := List.rev_append own !order
    end
  in
  (* A register that holds a value before the list starts does from the
     start. *)
  List.iter (fun u -> if is Op.Buffer u then place u) lines;
  let is_last u = is_bound u || not (Tbl.mem read u) in
  List.iter (fun u -> if is_last u then place u) lines;
  List.rev !order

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

(* An end closes the ranges among its sources and those its other sources run
   inside. *)
let do_split_ends e =
  let closed s = if op s = Op.Range then [ s ] else Nodes.to_list (ranges s) in
  let rngs =
    Helpers.dedup (module Ops) (List.concat_map closed (List.tl (src e)))
  in
  let innermost_first =
    List.stable_sort (fun r0 r1 -> compare_range_arg r1 r0) rngs
  in
  Some (List.fold_left (fun ret r -> end_ ret [ r ]) (nth e 0) innermost_first)

let pm_split_ends =
  Pattern_matcher.(
    v (fun () ->
        [ rule (Upat.op Op.End ~name:"e") (fun m -> do_split_ends (m "e")) ]))
