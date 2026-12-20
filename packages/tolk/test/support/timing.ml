(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk

exception Broken of string

let refuse fmt = Printf.ksprintf (fun s -> raise (Broken s)) fmt

type 'use word = {
  text : string;
  touched : 'use Settle.touched;
  least : int;
  cycles : int;
  waits : int list;
  written : int option;
  read : int option;
  next : int list;
}

(* What a word did that a later one may come too early for. *)
type part = Writes | Reads

module Pending = Map.Make (struct
  type t = int * part

  let compare = compare
end)

(* How far a word is from an earlier one: the fewest cycles since that one
   started, by any path, and whether a counter says it is done, by every
   path. *)
type since = { cycles : int; is_done : bool }

let nearer a b =
  { cycles = min a.cycles b.cycles; is_done = a.is_done && b.is_done }

(* As a word starts, [Pending] holds the parts of the words that ran before it
   and may still matter to a later one. *)
let check ~raised ~need words =
  let name i = Printf.sprintf "%d (%s)" i words.(i).text in
  let broken late early why =
    refuse "%s starts %s %s" (name late) why (name early)
  in
  let start i pending =
    let w = words.(i) in
    let is_waited = function Some c -> List.mem c w.waits | None -> false in
    let wait (j, part) since =
      let { written; read; _ } = words.(j) in
      let is_waited = is_waited written || (part = Reads && is_waited read) in
      let is_up = since.cycles >= raised in
      { since with is_done = since.is_done || (is_waited && is_up) }
    in
    Pending.mapi wait pending
  in
  let require i (j, part) since =
    let late = words.(i).touched and early = words.(j).touched in
    let after n =
      if since.cycles < n then
        broken i j (Printf.sprintf "%d cycles, not %d, after" since.cycles n)
    in
    let depend dependence earlier later =
      let pair (unit, u) (unit', v) =
        if unit = unit' then
          match need dependence u (Some v) with
          | Settle.Cycles n -> after n
          | Finished n ->
              if not since.is_done then broken i j "without waiting for";
              after n
      in
      List.iter (fun u -> List.iter (pair u) later) earlier
    in
    match part with
    | Writes ->
        depend Settle.Read_after_write early.writes late.reads;
        depend Write_after_write early.writes late.writes
    | Reads -> depend Write_after_read early.reads late.writes
  in
  (* Whether no word is too early any more. *)
  let is_over (j, part) since =
    let { Settle.reads; writes; _ } = words.(j).touched in
    let over dependence (_, use) =
      match need dependence use None with
      | Settle.Cycles n -> since.cycles >= n
      | Finished n -> since.is_done && since.cycles >= n
    in
    match part with
    | Writes ->
        List.for_all (over Settle.Read_after_write) writes
        && List.for_all (over Write_after_write) writes
    | Reads -> List.for_all (over Settle.Write_after_read) reads
  in
  let after i pending =
    let now = { cycles = 0; is_done = false } in
    let go_on since = { since with cycles = since.cycles + words.(i).cycles } in
    Pending.add (i, Writes) now pending
    |> Pending.add (i, Reads) now
    |> Pending.map go_on
    |> Pending.filter (fun part since -> not (is_over part since))
  in
  let check_least i { least; cycles; _ } =
    if cycles < least then
      refuse "%s takes %d cycles, less than %d" (name i) cycles least
  in
  Array.iteri check_least words;
  let join = Pending.union (fun _ a b -> Some (nearer a b)) in
  let before = Array.make (Array.length words) None in
  let rec follow = function
    | [] -> ()
    | (i, pending) :: rest ->
        let known = before.(i) in
        let all = Option.fold ~none:pending ~some:(join pending) known in
        if Option.equal (Pending.equal ( = )) known (Some all) then follow rest
        else begin
          before.(i) <- Some all;
          let pending = start i all in
          Pending.iter (require i) pending;
          let pending = after i pending in
          let next = List.map (fun j -> (j, pending)) words.(i).next in
          follow (next @ rest)
        end
  in
  if words <> [||] then follow [ (0, Pending.empty) ]

(* NVIDIA *)

let bytes = 16

let text (w : Nvidia.word) =
  String.trim (Nvidia.print [ Word { w with control = Nvidia.delay 1 } ])

(* In a delay of these cycles or more no other thread may run. *)
let no_yield = 12

(* The slots by which an instruction of the second time takes what one of the
   first kept. *)
let taken =
  let every = [ 0; 1; 2 ] in
  [
    ((Nvidia.Alu, Nvidia.Alu), every);
    ((Alu, Fma), every);
    ((Alu, Wide), every);
    ((Fma, Alu), every);
    ((Fma, Fma), every);
    ((Fma, Wide), every);
    ((Wide, Alu), [ 0 ]);
    ((Half, Half), [ 0; 1 ]);
    ((Half_f32, Half_f32), every);
    ((Product 16, Product 16), [ 0; 1 ]);
  ]

let check_controls words =
  let time (w : Nvidia.word) = w.row.code.time in
  let check i (w, (c : Nvidia.control)) =
    let next = if i + 1 < Array.length words then fst words.(i + 1) else None in
    (* The registers that a word reads by a slot. *)
    let read slot (w : Nvidia.word) =
      let source registers { Word.kind; _ } arg =
        match (kind, arg) with
        | Nvidia.R (units, s), Nvidia.Register n when s = slot ->
            List.init units (fun i -> n + i)
        | _ -> registers
      in
      List.fold_left2 source [] w.row.operands w.args
    in
    let check_kept slot =
      let is_taken =
        match (w, next) with
        | Some w, Some next ->
            let slots = List.assoc_opt (time w, time next) taken in
            let { Settle.writes; _ } = Nvidia.touches (Ins (w.row, w.args)) in
            let registers = read slot w in
            List.mem slot (Option.value ~default:[] slots)
            && registers <> []
            && registers = read slot next
            && not (List.exists (fun n -> List.mem_assoc n writes) registers)
        | _ -> false
      in
      if not is_taken then
        refuse "%d keeps a source that the next word does not take by slot %d" i
          slot
    in
    List.iter check_kept c.kept;
    if c.yields && c.cycles >= no_yield then
      refuse "%d lets another thread run in %d cycles" i c.cycles
  in
  Array.iteri check words

let nvidia ?rows ~registers code =
  let rows = match rows with Some rows -> rows | None -> Nvidia.rows () in
  let read = Nvidia.reader rows in
  let count = String.length code / bytes in
  let word i =
    match read code (i * bytes) with
    | Some word -> word
    | None -> failwith (Printf.sprintf "word %d is of no row" i)
  in
  let read = Array.init count word in
  let timed i ({ row; args; control = c } as word : Nvidia.word) =
    let is_guarded =
      List.exists (fun o -> o.Word.kind = Nvidia.When) row.operands
    in
    let target = function
      | Nvidia.Label at -> Some (at / bytes)
      | Register _ | Immediate _ -> None
    in
    let after = if i + 1 < count then [ i + 1 ] else [] in
    let next =
      match row.mnemonic with
      | "exit" -> []
      | "bra" -> List.filter_map target args @ if is_guarded then after else []
      | _ -> after
    in
    {
      text = text word;
      touched = Nvidia.touches (Ins (row, args));
      least = Nvidia.least row.code.time;
      cycles = c.cycles;
      waits = c.waits;
      written = c.written;
      read = c.read;
      next;
    }
  in
  let words = Array.mapi timed read in
  let named = Array.to_list (Array.map (fun w -> w.touched) words) in
  let general { Settle.reads; writes; _ } =
    List.filter (fun n -> n < Nvidia.zero) (List.map fst (reads @ writes))
  in
  let highest = List.fold_left max (-1) (List.concat_map general named) in
  if highest >= registers then
    refuse "r%d is past %d registers" highest registers;
  check_controls (Array.map (fun (w : Nvidia.word) -> (Some w, w.control)) read);
  check ~raised:Nvidia.raised ~need:Nvidia.need words
