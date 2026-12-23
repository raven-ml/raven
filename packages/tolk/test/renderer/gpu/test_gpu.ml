(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Tolk

(* The lanes [xs] of [w] bits, their registers as text. *)
let words w xs =
  Gpu.words
    ~pair:(fun w low high -> Printf.sprintf "(%s %d %s)" low w high)
    w xs

let () =
  exit
    (run "Tolk.Gpu"
       [
         cases "words lays lanes side by side:" ~id:fst
           [
             ("two bytes", (8, [ "a"; "b" ], [ "(a 8 b)" ]));
             ( "four bytes",
               (8, [ "a"; "b"; "c"; "d" ], [ "((a 8 b) 16 (c 8 d))" ]) );
             ( "six bytes, the last register half full",
               ( 8,
                 [ "a"; "b"; "c"; "d"; "e"; "f" ],
                 [ "((a 8 b) 16 (c 8 d))"; "(e 8 f)" ] ) );
             ("two halves", (16, [ "a"; "b" ], [ "(a 16 b)" ]));
             ("whole registers", (32, [ "a"; "b"; "c" ], [ "a"; "b"; "c" ]));
           ]
           (fun (_, (w, xs, registers)) ->
             equal (list string) registers (words w xs));
         cases "words refuses an odd number of lanes below 32 bits:"
           ~id:string_of_int [ 8; 16 ] (fun w ->
             raises_match (Exn.invalid_arg ~sub:"odd") (fun () ->
                 words w [ "a"; "b"; "c" ]));
       ])
