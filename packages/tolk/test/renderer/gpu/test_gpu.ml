(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Tolk

(* The lanes [xs] of [w] bits, a pick as the text of its places and its two
   registers. *)
let words w xs =
  let pick low places high =
    let places = String.concat "" (List.map string_of_int places) in
    Printf.sprintf "(%s %s %s)" places low high
  in
  Gpu.words ~pick w xs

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

let a = "a"
and b = "b"
and c = "c"
and d = "d"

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
             ("two bytes", (8, [ (a, 0); (b, 0) ], [ "(04 a b)" ]));
             ( "four bytes",
               ( 8,
                 [ (a, 0); (b, 0); (c, 0); (d, 0) ],
                 [ "(0145 (04 a b) (04 c d))" ] ) );
             ( "six bytes, the last register half full",
               ( 8,
                 [ (a, 0); (b, 0); (c, 0); (d, 0); (a, 0); (b, 0) ],
                 [ "(0145 (04 a b) (04 c d))"; "(04 a b)" ] ) );
             ( "bytes of two registers, in any order",
               (8, [ (b, 3); (a, 1); (a, 0); (b, 2) ], [ "(3542 b a)" ]) );
             ( "a register's bytes",
               (8, [ (a, 0); (a, 1); (a, 2); (a, 3) ], [ a ]) );
             ("a byte twice", (8, [ (a, 2); (a, 2) ], [ "(22 a a)" ]));
             ("two halves", (16, [ (a, 0); (b, 0) ], [ "(0145 a b)" ]));
             ("two upper halves", (16, [ (a, 2); (b, 2) ], [ "(2367 a b)" ]));
             ("a register's halves", (16, [ (a, 0); (a, 2) ], [ a ]));
             ("its halves swapped", (16, [ (a, 2); (a, 0) ], [ "(2301 a a)" ]));
             ("whole registers", (32, [ (a, 0); (b, 0); (c, 0) ], [ a; b; c ]));
           ]
           (fun (_, (w, xs, registers)) ->
             equal (list string) registers (words w xs));
         cases "words refuses an odd number of lanes below 32 bits:"
           ~id:string_of_int [ 8; 16 ] (fun w ->
             raises_match (Exn.invalid_arg ~sub:"odd") (fun () ->
                 words w [ (a, 0); (b, 0); (c, 0) ]));
       ])
