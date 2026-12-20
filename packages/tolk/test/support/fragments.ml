(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk

let coords (tc : Tc.t) =
  (* The index along a dimension, [along] a bit's place in it, that the bits of
     a lane and of an element make. *)
  let part along (f : Tc.fragment) lane elem =
    let sum bits v =
      let bit j b =
        match along b with Some i -> ((v lsr j) land 1) lsl i | None -> 0
      in
      List.fold_left ( + ) 0 (List.mapi bit bits)
    in
    sum f.lanes lane + sum f.elements elem
  in
  let n = function Tc.N i -> Some i | _ -> None
  and m = function Tc.M i -> Some i | _ -> None
  and k = function Tc.K i -> Some i | _ -> None in
  let coords (f : Tc.fragment) row column =
    Array.init
      (1 lsl List.length f.lanes)
      (fun lane ->
        Array.init
          (1 lsl List.length f.elements)
          (fun elem -> (part row f lane elem, part column f lane elem)))
  in
  (coords tc.frag_a m k, coords tc.frag_b k n, coords tc.frag_c m n)
