open Tolk
module Tbl = Ops.Tbl
module Ints = Set.Make (Int)
module Places = Map.Make (Int)

exception Broken of string

let broken fmt = Printf.ksprintf (fun s -> raise (Broken s)) fmt

(* Lists

   Allocation keeps the lines of a list, writes fills before them and spills
   after them, and leaves a [Noop] for a copy whose registers became one. *)

type move =
  | Fill of int * Ops.t
  | Spill of int * Ops.t
  | In_slot of int * Ops.t * int

type line = {
  before : Ops.t;
  after : Ops.t;
  fills : (int * Ops.t) list;
  spills : (int * Ops.t) list;
}

type block = Line of int | Loop of Ops.t * block list

let lines_of move before after =
  let rec moved which acc = function
    | u :: rest when Option.is_some (Option.bind (move u) which) ->
        moved which (Option.get (Option.bind (move u) which) :: acc) rest
    | rest -> (List.rev acc, rest)
  in
  let fills = moved (function Fill (s, r) -> Some (s, r) | _ -> None) [] in
  let spills = moved (function Spill (s, r) -> Some (s, r) | _ -> None) [] in
  let rec go acc before after =
    match (before, fills after) with
    | [], ([], []) -> List.rev acc
    | u :: before, (fills, u' :: after) ->
        let spills, after = spills after in
        go ({ before = u; after = u'; fills; spills } :: acc) before after
    | _ -> broken "allocation added or dropped a line"
  in
  Array.of_list (go [] before after)

(* A loop is the lines after its range, to the last that reads the range, and a
   branch those after its If. Only a line in it that leaves it can skip it. *)
let is_branch = Ops.is Op.If
let opens_loop u = Ops.is Op.Range u || is_branch u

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

let is_call = Ops.is Op.Call
let operands u = if is_call u then Ops.src_without_body u else []

(* The registers a line writes, each with its choices. One that no line can read
   goes by what defines it. *)
let written (isa : Isa.t) u =
  let named k (d : Isa.defined) =
    let unread = Ops.after u [ Ops.int k ] in
    (Option.value d.name ~default:unread, d.choices)
  in
  if is_call u || Ops.is Op.Buffer u then List.mapi named (Isa.defined isa u)
  else []

let is_merged l = Isa.is_copy l.before && Ops.is Op.Noop l.after

(* The loop a line leaves: a jump's first operand is the loop, the label of its
   start, or the place of a branch, which the branch's If reads. *)
let left_by ~branch_of u =
  match operands u with
  | l :: _ when not (Isa.is_label u) ->
      if opens_loop l then Some l
      else if Isa.is_label l then Some (List.hd (operands l))
      else branch_of l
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

let slot r = (Ops.param_arg_of r).slot

(* A register's number in messages. *)
let name r =
  if Ops.is Op.Param r || Ops.is Op.Buffer r then slot r else Ops.hash r

(* Registers

   Those merged are one, named by one number. *)

let same_choices = List.equal ( == )

let registers_of written lines =
  let one_with = Tbl.create 16 and choices = Tbl.create 64 in
  let rec root r =
    match Tbl.find_opt one_with r with Some r -> root r | None -> r
  in
  let state (r, cs) =
    match Tbl.find_opt choices r with
    | Some cs' when not (same_choices cs cs') ->
        broken "r%d is given two lists of choices" (name r)
    | _ -> Tbl.replace choices r cs
  in
  Array.iter (fun l -> List.iter state (written l.before)) lines;
  let merge l =
    if is_merged l then
      let s = Option.get (Isa.vdef (List.hd (operands l.before)))
      and d, cs = List.hd (written l.before) in
      if not (same_choices cs (Tbl.find choices s)) then
        broken "r%d and r%d are one and may not take the same" (name s) (name d)
      else if root s != root d then Tbl.replace one_with (root d) (root s)
  in
  Array.iter merge lines;
  (choices, root)

(* What places hold

   A place is a physical register or a slot of the frame. It holds the values of
   a set of registers. *)

let in_register p = 2 * slot p
let in_slot s = (2 * s) + 1

let at held place =
  Option.value (Places.find_opt place held) ~default:Ints.empty

let meet =
  let both _ a b =
    match (a, b) with
    | Some a, Some b ->
        let ns = Ints.inter a b in
        if Ints.is_empty ns then None else Some ns
    | _ -> None
  in
  Places.merge both

let check (isa : Isa.t) ~move before after =
  let written = written isa in
  let lines = lines_of move before after in
  let blocks = blocks lines in
  let left_by =
    let branches = Tbl.create 8 in
    let place l =
      match Ops.src l.before with
      | [ p ] when is_branch l.before -> Tbl.replace branches p l.before
      | _ -> ()
    in
    Array.iter place lines;
    left_by ~branch_of:(Tbl.find_opt branches)
  in
  let choices, root = registers_of written lines in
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
  (* A physical register that no line writes is outside the allocation. *)
  let read u =
    let is_allocated r = Tbl.mem choices r || not (Ops.is Op.Buffer r) in
    List.filter is_allocated (List.filter_map Isa.vdef (operands u))
  in

  (* The registers that hold a value still to be read before each line and after
     it. *)
  let n = Array.length lines in
  let live_before = Array.make n Ints.empty in
  let live_after = Array.make n Ints.empty in
  let ones rs = Ints.of_list (List.map one rs) in
  let rec flow leaving block live =
    match block with
    | Line i ->
        let l = lines.(i) in
        let left = Option.bind (left_by l.before) (Tbl.find_opt leaving) in
        let live = Ints.union live (Option.value left ~default:Ints.empty) in
        live_after.(i) <- live;
        if not (is_merged l) then
          live_before.(i) <-
            Ints.diff live (ones (List.map fst (written l.before)))
            |> Ints.union (ones (read l.before))
        else live_before.(i) <- live;
        live_before.(i)
    | Loop (range, body) ->
        Tbl.replace leaving range live;
        (* after its last line the loop starts again or is over *)
        let rec settle start =
          let last = Ints.union live start in
          let start' = List.fold_right (flow leaving) body last in
          if is_branch range || Ints.equal start start' then start'
          else settle start'
        in
        settle Ints.empty
  in
  ignore (List.fold_right (flow (Tbl.create 8)) blocks Ints.empty);

  (* The physical register each register is in, and whose each slot is. A value
     still to be read is evicted only where each register that could be taken
     holds one. *)
  let homes = Hashtbl.create 64 and owners = Hashtbl.create 16 in
  let in_home p n = Hashtbl.find_opt homes n = Some p in
  let settle_in p n =
    Hashtbl.filter_map_inplace
      (fun _ p' -> if p' == p then None else Some p')
      homes;
    Hashtbl.replace homes n p
  in
  (* A loop is left with what each way out of it [held]. *)
  let leave_loop held =
    let is_left n p =
      let is_one n' = one (Hashtbl.find registers n') = n in
      Ints.exists is_one (at held (in_register p))
    in
    let keep n p = if is_left n p then Some p else None in
    Hashtbl.filter_map_inplace keep homes
  in
  let judge_eviction i what n p ~live choices =
    let holds_value p = Ints.exists (fun n' -> n' <> n && in_home p n') live in
    if holds_value p then
      List.iter
        (fun c ->
          if not (holds_value c) then
            broken "line %d: a %s evicts what register %d holds, and %d is free"
              i what (slot p) (slot c))
        choices
  in

  let exits = Tbl.create 8 in
  let without ps = List.filter (fun p -> not (List.memq p ps)) in

  (* A copy between two registers that are one writes nothing: where its source
     was, its result is. *)
  let merged u held =
    match (read u, written u) with
    | [ s ], [ (d, _) ] ->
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
    let defs = List.map fst (written l.after) in
    let given = List.rev_append (List.map snd l.fills) given in
    if is_own l.before && List.exists (fun p -> List.memq p given) defs then
      broken "register %d is written before its own line" (slot l.after);
    List.rev_append defs given
  in
  ignore (Array.fold_left check_own [] lines);

  let allocated ~judge held i ~ends_loop =
    let { before = u; after = u'; fills; spills } = lines.(i) in
    let pair s s' = Option.map (fun r -> (r, Isa.rdef s')) (Isa.vdef s) in
    let is_allocated (r, _) = List.memq r (read u) in
    (* The instruction as it reads registers, and the operand it reads from a
       slot instead. *)
    let on_registers, stored =
      match move u' with
      | Some (In_slot (s, u', k)) -> (u', Some (s, k))
      | _ -> (u', None)
    in
    let in_registers srcs =
      let is_stored k = Option.map snd stored = Some k in
      List.filteri (fun k _ -> not (is_stored k)) srcs
    in
    let reads =
      List.map2 pair
        (in_registers (operands u))
        (in_registers (operands on_registers))
      |> List.filter_map Fun.id |> List.filter is_allocated
    in
    let defs =
      List.map2 (fun (r, cs) (p, _) -> (r, cs, p)) (written u) (written u')
    in

    (* Fills. Those that end a loop restore what it started with. *)
    let fill (held, filled) (s, p) =
      (match Hashtbl.find_opt owners s with
      | Some (n, r) ->
          let reading = List.map snd reads in
          if judge && not ends_loop then
            judge_eviction i "fill" n p ~live:live_before.(i)
              (without (filled @ reading) (Tbl.find choices r));
          if judge then settle_in p n
      | None -> broken "line %d: a fill reads a slot no line spills to" i);
      (Places.add (in_register p) (at held (in_slot s)) held, p :: filled)
    in
    let held, _ = List.fold_left fill (held, []) fills in

    (* Operands *)
    let is_held (r, p) =
      if not (Ints.mem (number r) (at held (in_register p))) then
        broken "line %d reads register %d for r%d, which is not there" i
          (slot p) (name r)
    in
    List.iter is_held reads;
    let is_in_slot (s, k) =
      let r = Option.get (Isa.vdef (List.nth (operands u) k)) in
      if not (Ints.mem (number r) (at held (in_slot s))) then
        broken "line %d reads slot %d for r%d, which is not there" i s (name r)
    in
    Option.iter is_in_slot stored;
    Option.iter (fun range -> Tbl.push exits range held) (left_by u);

    (* Definitions *)
    let real = List.map (fun (_, _, p) -> p) defs in
    let avoided =
      match (isa.writes u, List.map Isa.vdef (operands u')) with
      | Over_first, first :: rest ->
          without (Option.to_list first) (List.filter_map Fun.id rest)
      | Over_first_alone, _ :: read | Apart, read -> List.filter_map Fun.id read
      | _ -> []
    in
    let define k (r, cs, p) =
      let taken = List.filteri (fun k' _ -> k' <> k) real in
      let others = if k = 0 then avoided else [] in
      if not (List.memq p cs) then
        broken "line %d gives r%d register %d, not of its choices" i (name r)
          (slot p);
      if List.memq p taken then broken "line %d writes a register twice" i;
      if List.memq p others then
        broken "line %d writes over an operand before it reads it" i;
      if judge then begin
        judge_eviction i "definition" (one r) p ~live:live_after.(i)
          (without (taken @ others) cs);
        settle_in p (one r)
      end
    in
    (* what the results' own registers held is gone *)
    if judge then List.iter (fun (r, _, _) -> Hashtbl.remove homes (one r)) defs;
    List.iteri define defs;
    let value held s = Ints.mem (number s) held in
    let name held (r, _, p) =
      let copied =
        match reads with
        | [ (s, p') ] when Isa.is_copy u && value (at held (in_register p')) s
          ->
            (* a copy's result is its source's value, wherever it is *)
            at held (in_register p')
        | _ -> Ints.empty
      in
      let held = Places.map (Ints.remove (number r)) held in
      Places.add (in_register p) (Ints.add (number r) copied) held
    in
    let held = List.fold_left name held defs in
    let spill held (s, p) =
      let is_spilled (_, _, p') = p' == p in
      (match List.find_opt is_spilled defs with
      | Some (r, _, _) -> Hashtbl.replace owners s (one r, r)
      | None -> broken "line %d spills a register it does not write" i);
      Places.add (in_slot s) (at held (in_register p)) held
    in
    List.fold_left spill held spills
  in

  let ends_in_a_jump body =
    match List.rev body with
    | Line i :: _ -> is_call lines.(i).before
    | _ -> false
  in
  let rec trip ?(in_loop = false) ~judge held = function
    | [] -> held
    | Line i :: rest ->
        let held =
          if is_merged lines.(i) then merged lines.(i).before held
          else allocated ~judge held i ~ends_loop:(in_loop && rest = [])
        in
        trip ~in_loop ~judge held rest
    | Loop (range, body) :: rest ->
        (* every trip starts with what the first does and each leaves *)
        let rec settle ~judge start =
          Tbl.remove exits range;
          let left = trip ~in_loop:true ~judge start body in
          let start' = if is_branch range then start else meet start left in
          if Places.equal Ints.equal start start' then left
          else settle ~judge:false start'
        in
        let left = settle ~judge held in
        (* a loop's last line leaves it too, unless it is a jump *)
        let held =
          match Tbl.listed exits range with
          | [] -> left
          | out :: outs ->
              let outs = if ends_in_a_jump body then outs else left :: outs in
              List.fold_left meet out outs
        in
        if judge then leave_loop held;
        trip ~in_loop ~judge held rest
  in
  ignore (trip ~judge:true Places.empty blocks);

  (* Only fills, copies and the start of a branch stand between a compare and
     its reader. *)
  let rec check_flags ~of_ = function
    | u :: _ when u == of_ -> ()
    | u :: above
      when Isa.is_copy u || Ops.is Op.Noop u || is_branch u
           || Option.is_some (move u) ->
        check_flags ~of_ above
    | _ -> broken "a line reads the flags of a compare that is not before it"
  in
  let follow above u =
    Option.iter (fun c -> check_flags ~of_:c above) (compare_of u);
    u :: above
  in
  ignore (List.fold_left follow [] after)

(* Checked instruction sets *)

(* The list a domain is allocating, as it was ready for it, reversed, and the
   fills and spills written since. *)
type current = {
  mutable ctx : Isa.linear_ctx option;
  mutable ready : Ops.t list;
  moves : move Tbl.t;
}

let current =
  Domain.DLS.new_key (fun () ->
      { ctx = None; ready = []; moves = Tbl.create 16 })

let any = Ops.Upat.v ~op:Op.Set.all ~name:"u" ()

let checked (isa : Isa.t) =
  let ready ctx m =
    let l = Domain.DLS.get current and u = m "u" in
    if not (Option.fold l.ctx ~none:false ~some:(( == ) ctx)) then begin
      l.ctx <- Some ctx;
      l.ready <- [];
      Tbl.reset l.moves
    end;
    let rewritten =
      Ops.Pattern_matcher.rewrite isa.pre_regalloc_matcher ctx u
    in
    let lines = Option.fold rewritten ~none:[ u ] ~some:snd in
    l.ready <- List.rev_append lines l.ready;
    rewritten
  in
  let note move u =
    Tbl.replace (Domain.DLS.get current).moves u move;
    u
  in
  let check_then_insert ctx lines =
    let l = Domain.DLS.get current in
    check isa ~move:(Tbl.find_opt l.moves) (List.rev l.ready) lines;
    isa.insert_linearized ctx lines
  in
  {
    isa with
    pre_regalloc_matcher =
      Ops.Pattern_matcher.(fold (fun () -> [ rule_ctx any ready ]));
    spill = (fun s r -> note (Spill (s, r)) (isa.spill s r));
    fill = (fun s r -> note (Fill (s, r)) (isa.fill s r));
    from_memory =
      (fun u k load ->
        let s =
          match Tbl.find_opt (Domain.DLS.get current).moves load with
          | Some (Fill (s, _)) -> s
          | _ -> broken "an operand is read from no fill"
        in
        let noted u' = note (In_slot (s, u, k)) u' in
        Option.map noted (isa.from_memory u k load));
    insert_linearized = check_then_insert;
  }

let allocate isa lines =
  let finished = Codegen.allocate_registers (checked isa) lines in
  (List.rev (Domain.DLS.get current).ready, finished)
