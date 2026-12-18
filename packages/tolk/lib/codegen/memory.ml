(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* Entries *)

(* A call, with its arguments, or a loop, with the flag it reads before each
   trip, if it is a back edge, and the entries a trip runs. *)
type entry =
  | Call of Ops.t list
  | Loop of { flag : Ops.t list; body : Ops.t list }

let entry e =
  let body () =
    let b = nth e 0 in
    if op b = Op.Linear then src b else [ b ]
  in
  match op e with
  | Op.End -> Loop { flag = []; body = body () }
  | Op.Backedge -> Loop { flag = [ nth e 2 ]; body = body () }
  | _ -> Call (List.tl (src e))

(* The flags an entry's loops read and the arguments of the calls it runs. *)
let rec arguments e =
  match entry e with
  | Call args -> args
  | Loop { flag; body } -> flag @ List.concat_map arguments body

let storage_ops = Op.Set.of_list Op.[ Buffer; Alloc; Extern; Param ]

let taken e =
  List.map storage_base (arguments e)
  |> List.filter (fun b -> Op.Set.mem (op b) storage_ops)
  |> Helpers.dedup (module Ops)

(* Lives *)

(* [lives first entries] is the storage that [entries] take, in the order they
   first take it, each with the first and last step it lives, and the step after
   [entries]. Their calls run at the steps from [first] on, a loop's in the
   order of one trip.

   Where step 0 takes [a], a loop of steps 1 to 3 takes [a] and [b], then [b],
   then [c], and step 4 takes [d], [a] lives from 0 to 3, [b] from 1 to 2, and
   [c] at 3. *)
let rec lives first entries =
  (* Each storage's life so far, and the first step of the first entry that
     takes it, where its life starts once another entry takes it too. *)
  let found = Tbl.create 16 and order = ref [] in
  (* An entry of steps [lo] to [hi] takes [b], which lives [life] if no other
     entry does. *)
  let take ~lo ~hi (b, life) =
    match Tbl.find_opt found b with
    | Some (_, start) -> Tbl.replace found b ((start, hi), start)
    | None ->
        Tbl.replace found b (life, lo);
        order := b :: !order
  in
  let enter lo e =
    let takes, next =
      match entry e with
      | Call _ -> (List.map (fun b -> (b, (lo, lo))) (taken e), lo + 1)
      | Loop { flag; body } ->
          let inner, next = lives lo body in
          let whole f = (storage_base f, (lo, next - 1)) in
          (List.map whole flag @ inner, next)
    in
    List.iter (take ~lo ~hi:(next - 1)) takes;
    next
  in
  let next = List.fold_left enter first entries in
  let life b = (b, fst (Tbl.find found b)) in
  (List.rev_map life !order, next)

(* Placing *)

(* Buffers lie at multiples of this many bytes of their arena. *)
let block_size = 256

(* A buffer whose first byte lies [phase] bytes past a 16-byte boundary, where
   its kernels take it to lie, lies as far past its place. *)
let phase b = (param_arg_of b).phase
let bytes b = Helpers.round_up (phase b + nbytes b) block_size

(* The device whose arena holds [b], if it is planned. Only storage the schedule
   allocates is: whoever made any other holds it outside the schedule. *)
let arena_device b =
  match (op b, device b) with
  | Op.Alloc, Some d when not (Helpers.is_disk_device d) -> Some d
  | _ -> None

type buffer = { node : Ops.t; device : string; life : int * int; bytes : int }

let planned (node, life) =
  let on device = { node; device; life; bytes = bytes node } in
  Option.map on (arena_device node)

let meet (first, last) (first', last') = first <= last' && first' <= last

(* [place placed b] adds [b] to [placed], the buffers of an arena by increasing
   place. It takes the start of the smallest gap that holds it between those
   whose lives meet its, the lowest of equal gaps, or else the first place past
   them. *)
let place placed b =
  let fit (gap, top) (at, b') =
    let room = at - top in
    let gap =
      match gap with
      | Some (_, least) when least <= room -> gap
      | _ -> if room >= b.bytes then Some (top, room) else gap
    in
    (gap, Int.max top (at + b'.bytes))
  in
  let met = List.filter (fun (_, b') -> meet b.life b'.life) placed in
  let gap, top = List.fold_left fit (None, 0) met in
  let at = match gap with Some (start, _) -> start | None -> top in
  List.merge (fun (at, _) (at', _) -> Int.compare at at') placed [ (at, b) ]

(* [buffers] with their places in one arena, and the bytes it takes. Placed
   largest first, buffers often take no more than they live at once, where
   placing each as its life starts can leave a gap too small for a later one. *)
let pack buffers =
  let larger a b = Int.compare b.bytes a.bytes in
  let placed = List.fold_left place [] (List.stable_sort larger buffers) in
  let reach top (at, b) = Int.max top (at + b.bytes) in
  (placed, List.fold_left reach 0 placed)

(* Planning *)

(* Each buffer of [buffers] on [device] with the view of a new arena that
   replaces it, and the bytes of the arena. *)
let plan_device buffers device =
  let on_device b = String.equal b.device device in
  let placed, size = pack (List.filter on_device buffers) in
  let arena = alloc ~device [ Int size ] Dtype.Int8 in
  let view (at, { node; _ }) =
    let first = at + phase node in
    let run = shrink arena [ Some (Int first, Int (first + nbytes node)) ] in
    (node, bitcast run (dtype node))
  in
  (List.map view placed, size)

let report buffers sizes =
  let before = List.fold_left (fun n b -> n + b.bytes) 0 buffers
  and after = List.fold_left ( + ) 0 sizes in
  let megabytes n = float_of_int n /. 1e6 in
  if before <> after then
    Printf.printf "memory reduced from %.2f MB -> %.2f MB, %d -> %d bufs\n%!"
      (megabytes before) (megabytes after) (List.length buffers)
      (List.length sizes)

(* A device's copies and kernels share its arena. An arena of copies would keep
   reuse from ordering a copy against a kernel, which the device's order of its
   work makes moot on one device, and would add its peak to the kernels'. Across
   devices it would avoid a wait only in part. *)
let memory_plan_rewrite linear =
  if Setting.value Setting.no_memory_planner then linear
  else
    let lives, _ = lives 0 (src linear) in
    let buffers = List.filter_map planned lives in
    let devices =
      Helpers.dedup (module String) (List.map (fun b -> b.device) buffers)
    in
    let views, sizes = List.split (List.map (plan_device buffers) devices) in
    if Setting.value Setting.debug >= 1 then report buffers sizes;
    substitute ~calls:Skip ~pass:Once linear (List.concat views)
