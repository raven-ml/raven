(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk

exception Broken of string

(* Reading *)

type part =
  | Scalar
  | Vector
  | Product
  | Scalar_load
  | Load
  | Store
  | Shared
  | Barrier
  | Jump
  | Wait
  | Other

(* Registers have a number each: the scalars from 0, then those with a name,
   then the vectors. *)
let vcc = 106
let ttmp = 108
let m0 = 125
let exec = 126
let vector = 256
let is_unwatched r = r < 124

type instruction = {
  text : string;
  labels : string list; (* Placed before it. *)
  mnemonic : string;
  operands : string list;
  part : part;
  reads : int list;
  factors : int list; (* Those read as the factors of a product. *)
  writes : int list;
}

let text i = i.text
let is_wait i = i.part = Wait || i.mnemonic = "v_nop"
let starts s prefix = String.starts_with ~prefix s

let contains s sub =
  let n = String.length sub in
  let rec at i =
    i + n <= String.length s && (String.sub s i n = sub || at (i + 1))
  in
  at 0

(* The parts of [s] between commas that no bracket holds. *)
let split s =
  let parts = ref [] and part = Buffer.create 16 and depth = ref 0 in
  let close () =
    parts := String.trim (Buffer.contents part) :: !parts;
    Buffer.clear part
  in
  let add c =
    if c = '[' || c = '(' then incr depth;
    if c = ']' || c = ')' then decr depth;
    if c = ',' && !depth = 0 then close () else Buffer.add_char part c
  in
  String.iter add s;
  close ();
  List.filter (( <> ) "") (List.rev !parts)

let registers operand =
  let operand = List.hd (String.split_on_char ' ' operand) in
  let kept =
    String.to_seq operand |> Seq.filter (fun c -> c <> '-' && c <> '|')
  in
  let name = String.of_seq kept in
  let run base rest =
    match Scanf.sscanf_opt rest "[%d:%d]%!" (fun a b -> (a, b)) with
    | Some (a, b) -> List.init (b - a + 1) (fun i -> base + a + i)
    | None -> (
        match Scanf.sscanf_opt rest "%u%!" Fun.id with
        | Some n -> [ base + n ]
        | None -> [])
  in
  let after n = String.sub name n (String.length name - n) in
  match name with
  | "vcc" -> [ vcc; vcc + 1 ]
  | "vcc_lo" -> [ vcc ]
  | "vcc_hi" -> [ vcc + 1 ]
  | "exec" -> [ exec; exec + 1 ]
  | "exec_lo" -> [ exec ]
  | "exec_hi" -> [ exec + 1 ]
  | "m0" -> [ m0 ]
  | _ when starts name "ttmp" -> run ttmp (after 4)
  | _ when starts name "v" -> run vector (after 1)
  | _ when starts name "s" -> run 0 (after 1)
  | _ -> []

let part_of m =
  let is prefix = starts m prefix in
  if is "s_load_" then Scalar_load
  else if is "s_branch" || is "s_cbranch_" then Jump
  else if is "s_wait_" then Wait
  else if is "s_barrier_signal" then Barrier
  else if is "s_endpgm" || is "s_barrier_wait" then Other
  else if is "s_" then Scalar
  else if is "v_wmma_" then Product
  else if is "v_" then Vector
  else if is "ds_" then Shared
  else if is "global_" || is "scratch_" then
    if contains m "_store_" then Store else Load
  else failwith (m ^ ": an instruction of no part")

(* What one instruction, or a half of a dual one, reads and writes. *)
let touched mnemonic operands =
  let has = contains mnemonic and is = starts mnemonic in
  let part = part_of mnemonic in
  let results =
    match part with
    | Scalar when is "s_cmp_" || is "s_bitcmp" -> 0
    | Scalar | Product | Scalar_load | Load -> 1
    | Vector when is "v_cmpx_" || is "v_nop" -> 0
    | Vector when has "_co_" || has "_div_scale_" -> 2
    | Vector -> 1
    | Shared when not (contains mnemonic "_store_") -> 1
    | _ -> 0
  in
  let written = List.concat_map registers (List.take results operands) in
  let read = List.concat_map registers (List.drop results operands) in
  let is_tied = List.exists has [ "fmac"; "writelane"; "addk"; "d16" ] in
  let beside =
    if has "saveexec" then [ exec ]
    else if List.exists has [ "s_cbranch_vcc"; "_div_fmas_"; "v_dual_cndmask_" ]
    then [ vcc ]
    else if is "s_cbranch_exec" then [ exec ]
    else []
  in
  let written =
    if has "saveexec" || is "v_cmpx_" then exec :: written else written
  in
  ((if is_tied then written @ read else read) @ beside, written)

let instruction labels text =
  let mnemonic, rest =
    match String.index_opt text ' ' with
    | Some i -> (String.sub text 0 i, String.sub text i (String.length text - i))
    | None -> (text, "")
  in
  let rest, other =
    match List.filter (( <> ) "") (String.split_on_char ':' rest) with
    | [ first; second ] when starts mnemonic "v_dual_" ->
        (first, [ String.trim second ])
    | _ -> (rest, [])
  in
  let operands = split rest in
  let half text =
    let i = String.index text ' ' in
    let rest = String.sub text i (String.length text - i) in
    touched (String.sub text 0 i) (split rest)
  in
  let halves = touched mnemonic operands :: List.map half other in
  let part = part_of mnemonic in
  let factors =
    if part = Product then
      List.concat_map registers (List.take 2 (List.drop 1 operands))
    else []
  in
  {
    text;
    labels;
    mnemonic;
    operands;
    part;
    factors;
    reads = List.concat_map fst halves;
    writes = List.concat_map snd halves;
  }

let target i = if i.part = Jump then Some (List.hd i.operands) else None

let read text =
  let add (labels, instructions) line =
    let line = String.trim line in
    let n = String.length line in
    if line = "" then (labels, instructions)
    else if line.[n - 1] = ':' then
      (String.sub line 0 (n - 1) :: labels, instructions)
    else ([], instruction labels line :: instructions)
  in
  let lines = String.split_on_char '\n' text in
  let labels, instructions = List.fold_left add ([], []) lines in
  if labels <> [] then failwith "a label after the last instruction";
  List.rev instructions

(* Waiting *)

(* What an instruction may leave unfinished. *)
type queue =
  | Loads
  | Stores
  | Shared_accesses
  | Scalar_loads
  | Scalar_results
  | Mask_results
  | Vcc_results

let is_ordered = function
  | Loads | Stores | Shared_accesses -> true
  | _ -> false

let number s =
  match int_of_string_opt s with
  | Some n -> n
  | None -> failwith (s ^ ": not a number")

(* What [i] leaves at most in each queue that it waits for. *)
let waits i =
  let operand = String.concat " " i.operands in
  let one queue = [ (queue, number operand) ] in
  (* Two counters in one, the first from bit 8. *)
  let two high low =
    let n = number operand in
    [ (high, n lsr 8); (low, n land 63) ]
  in
  (* LLVM names the fields that wait, and tolk writes them all. *)
  let field queue name bits =
    let is_zero =
      if starts operand "depctr_" then contains operand (name ^ "(0)")
      else number operand land bits = 0
    in
    if is_zero then [ (queue, 0) ] else []
  in
  match i.mnemonic with
  | "s_wait_loadcnt" -> one Loads
  | "s_wait_storecnt" -> one Stores
  | "s_wait_dscnt" -> one Shared_accesses
  | "s_wait_kmcnt" -> one Scalar_loads
  | "s_wait_loadcnt_dscnt" -> two Loads Shared_accesses
  | "s_wait_storecnt_dscnt" -> two Stores Shared_accesses
  | "s_wait_alu" ->
      List.concat
        [
          field Scalar_results "sa_sdst" 0x0001;
          field Vcc_results "va_vcc" 0x0002;
          field Mask_results "va_sdst" 0x0e00;
        ]
  | m -> failwith (m ^ ": an unknown wait")

module Unfinished = Map.Make (struct
  type t = queue * int

  let compare = compare
end)

module Set = Set.Make (Int)

(* As an instruction starts: what earlier ones may have left unfinished, each
   with the registers that are not safe until it is over and how many joined its
   queue after it, the fewest by any path; the even pairs of scalars that a
   vector instruction has read; and the last product of matrices, if no vector
   instruction has come since. *)
type left = { newer : int; unsafe : Set.t }

type state = {
  unfinished : left Unfinished.t;
  read : Set.t;
  product : (int * Set.t) list;
}

let nothing = { unfinished = Unfinished.empty; read = Set.empty; product = [] }

let join a b =
  let either _ a b =
    Some { newer = min a.newer b.newer; unsafe = Set.union a.unsafe b.unsafe }
  in
  {
    unfinished = Unfinished.union either a.unfinished b.unfinished;
    read = Set.union a.read b.read;
    product = List.sort_uniq compare (a.product @ b.product);
  }

let equal a b =
  let same a b = a.newer = b.newer && Set.equal a.unsafe b.unsafe in
  Unfinished.equal same a.unfinished b.unfinished
  && Set.equal a.read b.read
  && List.equal (fun (i, _) (j, _) -> i = j) a.product b.product

let wait state (queue, most) =
  let stays (queue', _) { newer; _ } =
    queue' <> queue || if is_ordered queue then newer < most else most > 0
  in
  { state with unfinished = Unfinished.filter stays state.unfinished }

(* Which accesses a barrier waits for. *)
let is_access = function Loads | Stores | Shared_accesses -> true | _ -> false

let broken (i, late) why (j, early) =
  let name i { text; _ } = Printf.sprintf "%d (%s)" i text in
  raise (Broken (Printf.sprintf "%s %s %s" (name i late) why (name j early)))

let is_vector i = i.part = Vector || i.part = Product

let require instructions state n =
  let i = instructions.(n) in
  let refuse why j = broken (n, i) why (j, instructions.(j)) in
  let touches set = List.exists (fun r -> Set.mem r set) in
  let check (queue, j) { unsafe; _ } =
    let is_early =
      match queue with
      | Loads | Shared_accesses | Scalar_loads | Stores ->
          touches unsafe (i.reads @ i.writes)
      | Scalar_results ->
          (is_vector i || i.part = Scalar || i.part = Jump)
          && touches unsafe i.reads
      | Mask_results | Vcc_results -> is_vector i && touches unsafe i.reads
    in
    if is_early then refuse "does not wait for" j;
    if i.part = Barrier && is_access queue then
      refuse "lets others pass before" j
  in
  Unfinished.iter check state.unfinished;
  List.iter
    (fun (j, sum) ->
      if touches sum i.factors then refuse "takes as a factor the sum of" j)
    state.product

let after n i state =
  let read =
    if not (is_vector i) then state.read
    else
      let pairs = List.filter is_unwatched i.reads in
      List.fold_left (fun read r -> Set.add (r / 2) read) state.read pairs
  in
  let is_unsafe r = is_unwatched r && Set.mem (r / 2) read in
  let written = Set.of_list i.writes in
  let unsafe = Set.filter is_unsafe written in
  let is_vcc r = r / 2 = vcc / 2 in
  let joined =
    match i.part with
    | Load -> [ (Loads, written) ]
    | Store -> [ (Stores, Set.empty) ]
    | Shared -> [ (Shared_accesses, written) ]
    | Scalar_load -> [ (Scalar_loads, written) ]
    | Scalar -> [ (Scalar_results, unsafe) ]
    | Vector ->
        let vcc, others = Set.partition is_vcc unsafe in
        [ (Vcc_results, vcc); (Mask_results, others) ]
    | Product | Barrier | Jump | Wait | Other -> []
  in
  (* A scalar instruction waits by itself for vector ones to write the scalars
     it names, so what it writes over is written. *)
  let overwrite (queue, _) left =
    match queue with
    | (Mask_results | Vcc_results) when i.part = Scalar ->
        let unsafe = Set.diff left.unsafe written in
        if Set.is_empty unsafe then None else Some { left with unsafe }
    | _ -> Some left
  in
  let unfinished = Unfinished.filter_map overwrite state.unfinished in
  let join unfinished (queue, unsafe) =
    let age (queue', _) left =
      if queue' = queue then { left with newer = left.newer + 1 } else left
    in
    if (not (is_access queue)) && Set.is_empty unsafe then unfinished
    else
      Unfinished.mapi age unfinished
      |> Unfinished.add (queue, n) { newer = 0; unsafe }
  in
  let product =
    match i.part with
    | Product -> [ (n, written) ]
    | Vector -> []
    | _ -> state.product
  in
  { unfinished = List.fold_left join unfinished joined; read; product }

let check instructions =
  let instructions = Array.of_list instructions in
  let places = Hashtbl.create 16 in
  let place n i = List.iter (fun l -> Hashtbl.replace places l n) i.labels in
  Array.iteri place instructions;
  let find l =
    match Hashtbl.find_opt places l with
    | Some n -> n
    | None -> failwith (l ^ ": no such label")
  in
  let next n i =
    let on = if n + 1 < Array.length instructions then [ n + 1 ] else [] in
    match i.mnemonic with
    | "s_endpgm" -> []
    | "s_branch" -> List.map find (Option.to_list (target i))
    | _ -> List.map find (Option.to_list (target i)) @ on
  in
  let before = Array.make (Array.length instructions) None in
  (* What [before] gains by [state] at [n], if it does not have it. *)
  let reach state due n =
    let known = before.(n) in
    let all = Option.fold ~none:state ~some:(join state) known in
    if Option.equal equal known (Some all) then due
    else begin
      before.(n) <- Some all;
      Set.add n due
    end
  in
  let rec follow due =
    match Set.min_elt_opt due with
    | None -> ()
    | Some n ->
        let i = instructions.(n) and state = Option.get before.(n) in
        require instructions state n;
        let state =
          if i.part = Wait then List.fold_left wait state (waits i)
          else after n i state
        in
        follow (List.fold_left (reach state) (Set.remove n due) (next n i))
  in
  if instructions <> [||] then follow (reach nothing Set.empty 0)

(* Cutting *)

(* [l] without the instruction at [n], whose labels the next one takes. *)
let without l n =
  let rec cut n labels = function
    | i :: rest when n = 0 -> cut (-1) (labels @ i.labels) rest
    | i :: rest -> { i with labels = labels @ i.labels } :: cut (n - 1) [] rest
    | [] -> []
  in
  cut n [] l

let bare l =
  let rec drop labels = function
    | i :: rest when is_wait i -> drop (labels @ i.labels) rest
    | i :: rest -> { i with labels = labels @ i.labels } :: drop [] rest
    | [] -> []
  in
  drop [] l

(* Settling again *)

(* A row of [i], with an operand for each register it names. *)
let line labels i =
  let part : Amd.time =
    match i.part with
    | Scalar -> Scalar
    | Vector -> Vector
    | Product -> Product
    | Scalar_load -> Scalar_load
    | Load -> Load
    | Store -> Store
    | Shared -> Shared
    | Barrier -> Barrier
    | Jump -> Jump
    | Wait -> Wait
    | Other -> Control
  in
  let kind is_result r : Amd.kind =
    match (is_result, r >= vector) with
    | true, true -> Vd 1
    | true, false -> Sd 1
    | false, true -> if List.mem r i.factors then Factor 1 else V 1
    | false, false -> S 1
  in
  let operand is_result r = { Word.kind = kind is_result r; places = [] } in
  let jump =
    List.map (fun l -> Amd.Label (labels l)) (Option.to_list (target i))
  in
  let row =
    Listing.row
      ~kind:(fun _ -> "")
      i.mnemonic
      (List.map (operand true) i.writes
      @ List.map (operand false) i.reads
      @ List.map (fun _ -> { Word.kind = Amd.Target; places = [] }) jump)
      { Word.bytes = 0; fixed = []; time = part }
  in
  let registers = List.map (fun r -> Amd.Register r) (i.writes @ i.reads) in
  Listing.Ins (row, registers @ jump)

let lines instructions =
  let numbers = Hashtbl.create 16 in
  let number l =
    match Hashtbl.find_opt numbers l with
    | Some n -> n
    | None ->
        let n = Hashtbl.length numbers in
        Hashtbl.add numbers l n;
        n
  in
  let lines i =
    List.map (fun l -> Listing.Mark (number l)) i.labels @ [ line number i ]
  in
  List.concat_map lines instructions

let settled instructions (Amd.Settled lines) =
  let waiting line =
    match line with
    | Listing.Ins ((row : Amd.row), _) ->
        row.code.time = Wait || (row.name = "v_nop" && row.code.bytes > 0)
    | Mark _ | Align _ | Data _ -> false
  in
  (* The waits before a label are not on the paths that jump to it. *)
  let rec merge labels instructions lines =
    match (instructions, lines) with
    | rest, line :: lines when waiting line ->
        instruction labels (String.trim (Amd.print [ line ]))
        :: merge [] rest lines
    | i :: _, Listing.Mark _ :: lines -> merge i.labels instructions lines
    | i :: rest, Ins _ :: lines -> { i with labels } :: merge [] rest lines
    | [], [] -> []
    | _ -> failwith "other lines than the listing's"
  in
  merge [] instructions lines
