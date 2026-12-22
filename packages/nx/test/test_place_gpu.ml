(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Placement on the first GPU keeps every byte of a host array, a split across
   two software devices or a file mapping after a save to the path. test_place
   states on held devices that a placement returns with its copies queued; a GPU
   may finish a copy before the test looks, so here only the bytes are stated.
   It skips without a GPU. *)

open Windtrap
module A = Nx_array

let first = lazy (Rig_gpus.first ())

let gpu () =
  match Lazy.force first with
  | Ok d -> Nx.devices [ d ]
  | Error why -> skip ~reason:why ()

module Mem =
  (val Nx_support.devices [ Nx_support.memory 0; Nx_support.memory 1 ])

let law_gpu (Nx_support.Bits a, from_split) =
  let module G = (val gpu ()) in
  cover "from a split of columns" from_split;
  cover "a source of 64 KiB or more"
    (A.Dtype.bytes (A.dtype a) (A.Layout.numel (A.layout a)) >= 65536);
  let x = Nx.Repr.of_array Nx.Host.v a in
  let y =
    if from_split then Nx.place G.on (Nx.place (Mem.split ~axis:1) x)
    else Nx.place G.on x
  in
  let back = Nx.place Nx.Host.on y in
  equal (array int) ~msg:"its bytes" (Nx_support.bytes a)
    (Nx_support.bytes (require_some (Nx.Repr.array ~by:"test" back)))

(* Bits, half of them 64 KiB or more. *)
let sources =
  Gen.frequency [ (1, Nx_support.bits); (1, Nx_support.large_bits) ]

(* A save replaces the file at the path. Placement still reads the original 64
   KiB, through the mapping on a shared-memory GPU or by copying them. *)
let mapped () =
  let module G = (val gpu ()) in
  let path = temp_file ~suffix:".npy" () in
  let save x = require_ok (Nx_io_unix.save path (Nx_io.Npy.encode x)) in
  let n = 1 lsl 16 in
  let bytes = Array.init n (fun i -> 1 + (i mod 255)) in
  save (Nx.create Nx.uint8 [| n |] bytes);
  let x =
    Nx.unpack Nx.uint8 (require_ok (Nx_io_unix.load path Nx_io.Npy.decode))
  in
  let a = require_some (Nx.Repr.array ~by:"test" x) in
  equal ~msg:"over the file's pages" bool true
    (Rig.Buffer.is_borrowed (A.buffer a));
  save (Nx.zeros Nx.uint8 [| n |]);
  let back = Nx.place Nx.Host.on (Nx.place G.on x) in
  equal (array int) bytes (Nx.to_array back)

let () =
  exit
    (run "nx place on a GPU"
       [
         prop ~count:50 "a value placed on a GPU and back keeps its bytes"
           (Gen.pair sources Gen.bool)
           law_gpu;
         test "a mapped value keeps its bytes on a GPU after a save to its path"
           mapped;
       ])
