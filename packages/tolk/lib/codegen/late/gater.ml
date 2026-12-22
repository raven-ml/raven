(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* An index or a shrink whose first index is [where gate i invalid]. *)
let gated_mop =
  Upat.v
    ~op:(Op.Set.of_list [ Op.Index; Op.Shrink ])
    ~src:[ Upat.wild; Upat.(where (var "gate") wild invalid_pat) ]
    ~allow_any_len:true ~name:"mop" ()

(* [mop] with each source [where gate i invalid] replaced by [i]. *)
let ungate mop gate =
  let ungated s =
    if op s = Op.Where && nth s 0 == gate && is_invalid (nth s 2) then nth s 1
    else s
  in
  replace ~src:(List.map ungated (src mop)) mop

let move_where_load l a = replace ~src:[ nth l 0; cast a (dtype l); nth l 2 ] l

let pm_move_gates_from_index =
  Pattern_matcher.append pm_data_invalid
    (Pattern_matcher.v (fun () ->
         [
           (* A gated value ordered after effects is the value ordered after
              them, gated. *)
           rule (Upat.after invalid_gate [] ~allow_any_len:true ~name:"a")
             (fun m ->
               let deps = List.tl (src (m "a")) in
               Some (where (m "cond") (after (m "x") deps) (m "i")));
           (* A gated value selected under [a], or Invalid, is the value gated
              by both. *)
           rule
             Upat.(where (var "a") invalid_gate invalid_pat)
             (fun m -> Some (where O.(m "a" land m "cond") (m "x") (m "i")));
           (* The gate moves onto the access; a load reads 0 where it fails. *)
           rule (Upat.load gated_mop [] ~name:"l") (fun m ->
               let gate = m "gate" in
               let zero = vconst_like (m "l") (`Int Bigint.zero) in
               Some (load (ungate (m "mop") gate) [ zero; gate ]));
           rule
             (Upat.store gated_mop [ Upat.var "data" ])
             (fun m ->
               let gate = m "gate" in
               Some (store ~gate (ungate (m "mop") gate) (m "data")));
           (* A selection under a load's own gate is the load, reading the
              selection's other value, cast to the load's type, where the gate
              fails. An invalid value is none to read: the selection is then a
              gated index, whose gate its access takes. Nor is a value of other
              lanes, as an unrolled column's beside a row's element: a load has
              one alternative for each element it reads. *)
           rule
             Upat.(
               where (var "gate")
                 (load wild
                    [ wild; var "gate" ~dtype:[ Dtype.Bool ] ]
                    ~name:"l")
                 (var "a"))
             (fun m ->
               let l = m "l" and a = m "a" in
               if is_invalid a || not (equal_shape (shape a) (shape l)) then
                 None
               else Some (move_where_load l a));
         ]))
