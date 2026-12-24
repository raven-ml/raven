(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* Splitting *)

(* Whether the store [st] writes memory, as opposed to a register or shared
   memory: a parameter of the global address space. *)
let writes_memory st =
  let at = nth st 0 in
  let at = if is Op.Cast at then nth at 0 else at in
  (is Op.Index at || is Op.Shrink at)
  && addrspace (buf_uop (nth at 0)) = Some Dtype.Global

let is_effect u = (is Op.Store u && writes_memory u) || is Op.Call u
let trips r = Dtype.Value.to_int (vmax (nth r 0))

(* The bytes of the longest cache line of the hosts tolk compiles for, Apple's
   arm64 cores': blocks this far apart share no line on the others' 64 bytes
   either. *)
let line = 128

(* The blocks that fill a host: two a core on hosts of up to 16 cores, so that
   an uneven block's tail is half a core's work. A loop's blocks past it fill
   no more cores. *)
let fill = 32

(* Leaves each load whole. *)
let pm_keep_loads =
  Pattern_matcher.v (fun () ->
      [ Pattern_matcher.rule (Upat.op Op.Load) (fun _ -> raise Bottom_up_gate) ])

(* The bytes by which the address of the store [st] moves at a trip of [r], the
   ranges [rs] other than [r] at 0: its offset at [r] = 1 less its offset at [r]
   = 0, simplified. A store of a vector writes through a shrink of the buffer
   from that offset. [None] where the difference is no constant, as an offset
   read from memory makes it.

   Loads stay whole. One may be ordered after a loop that runs no trip at [r] =
   1, as the whole vectors do where only a rest is left, and whose accesses at
   that trip would pass their buffers. An offset that still runs inside [r] then
   reads memory along it. *)
let step rs r st =
  let at = nth st 0 in
  let at = if is Op.Cast at then nth at 0 else at in
  match (op at, src at) with
  | (Op.Index | Op.Shrink), buf :: offset :: _ -> (
      let offset_at v =
        let value x = int ~dtype:(dtype x) (if x == r then v else 0) in
        substitute ~extra_pm:pm_keep_loads ~calls:Skip ~pass:Fixed_point offset
          (List.map (fun x -> (x, value x)) rs)
      in
      let next = offset_at 1 in
      if Nodes.mem r (ranges next) then None
      else
        match ssimplify (alu next Op.Sub [ offset_at 0 ]) with
        | Int d -> Some (abs d * Dtype.itemsize (dtype buf))
        | Sym _ -> None)
  | _ -> None

(* Those of [l] for which [f] is greatest. One alone is not measured. *)
let greatest f = function
  | ([] | [ _ ]) as l -> l
  | l ->
      let measured = List.map (fun x -> (f x, x)) l in
      let most = List.fold_left (fun n (m, _) -> max n m) min_int measured in
      List.filter_map (fun (m, x) -> if m = most then Some x else None) measured

(* The most groups or threads an axis of a launch's grid holds. *)
let most_iterations = (1 lsl 32) - 1

(* A weak loop's steps are independent, so a block computes what the whole loop
   would for its iterations. A loop that runs in order ({!Axis_type.Loop}),
   whose iterations may read each other's writes, never qualifies, nor does a
   loop a back edge repeats: each block would repeat it apart, around a
   condition another block writes. Nor does a loop that no grid may end with:
   one of no trip, or of more than an axis holds, which may be prime. *)
let can_split all =
  let effects = List.filter is_effect all in
  let repeated = Postrange.in_backedges all in
  fun r ->
    is Op.Range r
    && axis_type r = Axis_type.Weak
    && known_at_launch r
    && trips r >= 2
    && Dtype.Value.(of_int 1 <= vmin (nth r 0))
    && trips r <= most_iterations
    && effects <> []
    && (not (List.exists (Postrange.misses r) effects))
    && not (List.memq r repeated)

(* The loop of the kernel of nodes [all] that runs in blocks, if any.

   Of the loops that can, the one that runs in blocks fills the most of a host,
   its trips up to [fill]; of those that fill as much, the one that gives the
   most blocks whose stores share no cache line: its trips times the fraction of
   a [line] by which every store moves at a trip, a store of no constant step
   moving a whole line. Blocks that share a line contend for it, and where the
   loop runs along what they load, each block reads that fraction of each line:
   a loop of 64 trips over consecutive float32 values gives 2 such blocks, a
   loop of 56 trips over rows of them 56. Of loops that give as many, the
   longest runs. *)
let block_loop all =
  let writes u = is_effect u && is Op.Store u in
  let stores = List.filter writes all in
  let ranges = List.filter (is Op.Range) all in
  let apart r =
    let steps = List.filter_map (step ranges r) stores in
    trips r * List.fold_left min line steps
  in
  let filled r = min (trips r) fill in
  let loops = List.filter (can_split all) all in
  List.nth_opt (loops |> greatest filled |> greatest apart |> greatest trips) 0

let bounds ~names slot dt n =
  let rec fresh i base =
    let name = if i = 0 then base else Printf.sprintf "%s_%d" base i in
    if List.mem name names then fresh (i + 1) base else name
  in
  let bound slot base =
    param
      ~vmin_vmax:(`Int Bigint.zero, n)
      ~name:(fresh 0 base) ~addrspace:Dtype.Alu slot dt
  in
  (bound slot "block_lo", bound (slot + 1) "block_hi")

(* Ends of [r] end [r'] instead. *)
let pm_end r r' =
  let ended x = if x == r then r' else x in
  Pattern_matcher.v (fun () ->
      [
        Pattern_matcher.rule (Upat.op ~name:"e" Op.End) (fun m ->
            let e = m "e" in
            if List.memq r (src e) then
              Some (replace e ~src:(List.map ended (src e)))
            else None);
      ])

(* The loop runs [lo + r'] for [r'] below [hi - lo]. The passes before kept its
   own bounds, so this is done once the kernel is final. Its parameters take the
   first slots past those already taken, which the numbering of the kernel's
   other variables keeps. *)
let split sink =
  let all = Nodes.to_list (backward_slice_with_self ~calls:Skip sink) in
  match (block_loop all, arg sink) with
  | Some r, Kernel k ->
      let name u = if is Op.Param u then (param_arg_of u).name else None in
      let n = nth r 0 and slot = free_slot [ Op.Param ] all in
      let lo, hi =
        bounds ~names:(List.filter_map name all) slot (dtype r) (vmax n)
      in
      let r' = replace r ~src:[ alu hi Op.Sub [ lo ] ] in
      let sink =
        substitute ~extra_pm:(pm_end r r') ~calls:Skip ~pass:Fixed_point sink
          [ (r, alu lo Op.Add [ r' ]) ]
      in
      let split = { iterations = ssimplify n; lo = slot; hi = slot + 1 } in
      replace sink ~arg:(Kernel { k with split = Some split })
  | _ -> sink

(* Estimates *)

(* [lines] with the trips of its loops those of the whole split loop. The bounds
   go in before the count: the loop's iterations are most often a constant,
   whose products are exact, where those of [hi - lo] wrap in the index's type.
   A split over a variable's count still counts in the variable's type: a count
   that wraps costs a launch blocks and never an iteration, as a block's
   iterations come from the extent alone. *)
let whole_loop split lines =
  let at u n = Some (u, sint_to_uop ~dtype:(dtype u) n) in
  let bound u =
    match (param_arg_of u).slot with
    | slot when slot = split.lo -> at u (Int 0)
    | slot when slot = split.hi -> at u split.iterations
    | _ -> None
  in
  let bounds = List.filter_map bound (List.filter is_variable lines) in
  let trips n = substitute ~calls:Skip ~pass:Fixed_point n bounds in
  let whole u =
    if is Op.Range u && known_at_launch u then
      replace u ~src:[ trips (nth u 0) ]
    else u
  in
  List.map whole lines

let estimates (k : kernel_info) lines =
  let count = Renderer.Estimates.of_uops ~ignore_indexing:true in
  match k.split with
  | None -> count lines
  | Some split ->
      let folded = function Int _ as n -> n | Sym u -> ssimplify u in
      let e = count (whole_loop split lines) in
      { e with lds = folded e.lds; mem = folded e.mem }

(* A launch costs the start and join of its threads: on an Intel Core Ultra 5
   235, whose pool's threads spin between a program's launches, a job of one
   empty block on each of its 14 cores takes 1.3 to 1.5 us, and a job of 2 us a
   core ends 2.1 to 3.7 us past its work at loads of 5.1 to 8.5. A core of it
   does 19 operations a nanosecond, so a block of 2^16 of them takes 3.4 us,
   about twice that cost. Its bench rows split at 2^17 operations gained less
   than at 2^16; at 2^15 some gained more and one ran slower than at 2^18, so
   2^16 is the smallest at which none lost. *)
let block_work = 1 lsl 16

(* Bytes cost a core less than operations, and less surely: it moves 14 a
   nanosecond from memory and past 100 in its caches. On 10 threads of the same
   CPU, bench rows whose kernels move 1 MiB lying in the caches ran fastest in 4
   to 8 blocks, where 2^18 bytes a block give 4, and took 1.2 to 1.4 times as
   long in the 16 that 2^16 would. So 4 weigh as one operation. *)
let operation_bytes = 4
let work ~ops ~bytes = max ops (bytes / operation_bytes)
