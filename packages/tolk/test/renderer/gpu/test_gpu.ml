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

(* Integers by what computes them, and whether their register holds each in all
   its bits. *)
let extended =
  let index space =
    let bytes = Shape.placeholder ~slot:0 ~addrspace:space [ 8 ] in
    fun dt -> Ops.index (bytes dt) [ Ops.int ~dtype:Int32 0 ]
  in
  let load dt = Ops.load (index Global dt) [] in
  let k ?(dt = Dtype.Uint8) n = Ops.int ~dtype:dt n in
  let gated dt =
    let gate = Ops.lt (load Dtype.Int32) (k ~dt:Int32 3) in
    Ops.load (index Global dt) [ k ~dt 0; gate ]
  in
  let u8 = gated Dtype.Uint8 and i8 = gated Dtype.Int8 in
  [
    ("a load", load Dtype.Uint8, true);
    ("a gated load", u8, false);
    ("a load of a register", Ops.load (index Reg Dtype.Uint8) [], false);
    ("32 bits", gated Dtype.Int32, true);
    ("a right shift", Ops.shr u8 (k 4), true);
    ("a signed right shift", Ops.shr i8 (k ~dt:Int8 4), true);
    ("a left shift of a load", Ops.shl (load Dtype.Uint8) (k 4), false);
    ("a sum of loads", Ops.add (load Dtype.Uint8) (k 1), false);
    ("a mask", Ops.bitwise_and u8 (k 15), true);
    ("a mask by a load", Ops.bitwise_and u8 (load Dtype.Uint8), true);
    ("a mask by a gated load", Ops.bitwise_and u8 (Ops.add u8 (k 1)), false);
    ("a signed mask", Ops.bitwise_and i8 (k ~dt:Int8 15), false);
  ]

let () =
  exit
    (run "Tolk.Gpu"
       [
         cases "is_extended tells what a register of 32 bits holds:"
           ~id:(fun (name, _, _) -> name)
           extended
           (fun (_, x, holds) -> equal bool holds (Gpu.is_extended x));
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
