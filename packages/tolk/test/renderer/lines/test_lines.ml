(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Tests of Tolk.Lines: what selection refuses. The hosts' suites hold the rest,
   by the kernels they run. *)

open Windtrap
open Tolk

(* A set that has nothing of its own, and is asked for nothing else. *)
let bare =
  let unasked _ = fail "selection asks for more" in
  {
    Lines.name = "Bare";
    rows = Lines.by_name [];
    pointer = unasked;
    loaded = unasked;
    stored = unasked;
    indexed = unasked;
    reinterpreted = unasked;
    computed = unasked;
    by_flags = (fun _ _ -> false);
    select_pointer = (fun _ _ -> unasked);
    jump = (fun ~holds:_ _ -> unasked);
    own = (fun _ -> None);
  }

let selected u = Ops.Pattern_matcher.rewrite (Lines.isel_matcher bare u) () u

(* The nodes of [kernel] that a set answers for itself. *)
let refused name op kernel =
  test
    ("a set without " ^ name ^ " refuses one by name")
    (fun () ->
      let u = List.find (Ops.is op) (Ops.toposort ~calls:Skip kernel) in
      let sub = "Bare has no instruction for " ^ Op.name op in
      raises_match (Exn.invalid_arg ~sub) (fun () -> selected u))

let () =
  exit
    (run "Tolk.Lines"
       [
         group "selection"
           [
             refused "tables" Op.Binary (Selection_kernels.table "table");
             refused "barriers" Op.Barrier
               (Ops.sink [ Ops.barrier [ Ops.v Op.Noop ] ]);
           ];
       ])
