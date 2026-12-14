(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module Transition = Fehu.Transition

(* The oracles are tables written from transition.mli: v's flags as a truth
   table, and a transition's arrays at their paths. *)

let f32 x = Nx.scalar Nx.float32 x
let flag b = Nx.scalar Nx.bool b

let v =
  let flags (terminated, truncated) =
    Printf.sprintf "terminated %b, truncated %b" terminated truncated
  in
  group "v"
    [
      cases
        "makes discount 0 where terminated and 1 elsewhere, and last where \
         either flag holds, so both flags record a termination"
        ~id:(fun (f, _) -> flags f)
        [
          ((false, false), (1., false));
          ((true, false), (0., true));
          ((false, true), (1., true));
          ((true, true), (0., true));
        ]
        (fun ((terminated, truncated), expected) ->
          let t =
            Transition.v ~observation:(f32 0.) ~action:(f32 0.) ~reward:(f32 0.)
              ~terminated:(flag terminated) ~truncated:(flag truncated)
              ~next_observation:(f32 0.) ~score:(f32 0.)
              ~length:(Nx.scalar Nx.int64 1L)
          in
          equal (pair float_exact bool) expected
            (Nx.item [] t.discount, Nx.item [] t.last));
    ]

let ptree =
  group "ptree"
    [
      test
        "walks each field at its own name, in declaration order, the \
         observations by o and the action by a"
        (fun () ->
          let t =
            Transition.v
              ~observation:(f32 10., f32 11.)
              ~action:(Nx.scalar Nx.int64 20L) ~reward:(f32 30.)
              ~terminated:(flag false) ~truncated:(flag true)
              ~next_observation:(f32 40., f32 41.)
              ~score:(f32 50.) ~length:(Nx.scalar Nx.int64 60L)
          in
          let f x = Witness.v Nx.float32 [||] [| x |] in
          equal Witness.arrays
            [
              ("observation.0", f 10.);
              ("observation.1", f 11.);
              ("action", Witness.v Nx.int64 [||] [| 20L |]);
              ("reward", f 30.);
              ("discount", f 1.);
              ("last", Witness.v Nx.bool [||] [| true |]);
              ("next_observation.0", f 40.);
              ("next_observation.1", f 41.);
              ("score", f 50.);
              ("length", Witness.v Nx.int64 [||] [| 60L |]);
            ]
            (Witness.flatten
               (Transition.ptree Nx.Ptree.(pair tensor tensor) Nx.Ptree.tensor)
               t));
    ]

let () = exit (run "Fehu.Transition" [ v; ptree ])
