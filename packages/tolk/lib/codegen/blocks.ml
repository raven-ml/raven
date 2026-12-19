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

(* The loop of the kernel of nodes [all] that runs in blocks, if any. A weak
   loop's steps are independent, so a block computes what the whole loop would
   for its iterations. A serial loop ({!Axis_type.Loop}), whose iterations may
   read each other's writes, never qualifies, nor does a loop a back edge
   repeats: each block would repeat it apart, around a condition another block
   writes. *)
let block_loop all =
  let effects = List.filter is_effect all in
  let repeated = Postrange.in_backedges all in
  let qualifies r =
    is Op.Range r
    && axis_type r = Axis_type.Weak
    && known_at_launch r
    && trips r >= 2
    && (not (List.exists (Postrange.misses r) effects))
    && not (List.memq r repeated)
  in
  let larger a b = if trips b > trips a then b else a in
  match List.filter qualifies all with
  | r :: rs when effects <> [] -> Some (List.fold_left larger r rs)
  | _ -> None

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

(* The counts are in the index's type, which a whole loop's count outgrows past
   2^31 operations, so a count that reads no other variable is evaluated
   exactly, a constant node past an [int]. *)
let whole_loop split lines (e : estimates) =
  let param slot =
    List.find (fun u -> is_variable u && (param_arg_of u).slot = slot) lines
  in
  let lo = param split.lo and hi = param split.hi in
  let is_bound v = v == lo || v == hi in
  let bounds_only u =
    List.for_all
      (fun v -> (not (is_variable v)) || is_bound v)
      (toposort ~calls:Skip u)
  in
  let count = function
    | Int _ as n -> n
    | Sym u as n -> (
        match split.iterations with
        | Int trips when bounds_only u ->
            let bound v () = if expr v = expr hi then trips else 0 in
            let n = sym_compile_z n bound () in
            if Bigint.fits_int n then Int (Bigint.to_int n)
            else Sym (const (`Int n))
        | trips ->
            let first = int ~dtype:(dtype lo) 0
            and past = sint_to_uop ~dtype:(dtype hi) trips in
            ssimplify
              (substitute ~calls:Skip ~pass:Fixed_point u
                 [ (lo, first); (hi, past) ]))
  in
  { ops = count e.ops; lds = count e.lds; mem = count e.mem }

let estimates (k : kernel_info) lines =
  let e = Renderer.Estimates.of_uops ~ignore_indexing:true lines in
  match k.split with None -> e | Some split -> whole_loop split lines e
