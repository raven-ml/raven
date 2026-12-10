(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Cache indices compiled for the Metal device, a set nx computes only under
   [Rune.jit]. Compiled only on macOS. *)

open Windtrap
open Kaun

let int64s shape a = Nx.create Nx.int64 shape (Array.map Int64.of_int a)
let flat t = Nx.to_array (Nx.reshape [| -1 |] t)
let ints t = Array.map Int64.to_int (flat t)

(* A virtual Mac's paravirtual GPU has no residency sets, so Metal opens no
   device there: rig refuses a GPU below Apple6, or one whose set Metal does not
   make. *)
let no_residency =
  [
    "the GPU's Apple family is below Apple6, which residency sets need";
    "Metal made no residency set";
  ]

let metal =
  lazy
    (match Rig.open_ (Rig_metal.gpu 0) with
    | Ok d -> Nx.devices [ d ]
    | Error why when List.mem why no_residency -> skip ~reason:why ()
    | Error why -> fail why)

(* A toy compressed stream, as in test_attention.ml: each token stores its value
   at its position, the token that closes a block of 4 stores the sum of its
   block's values, read off the positions it has stored, and each token sums the
   blocks it sees. The state holds the tables each call returns. *)

let sources_store =
  Cache_index.Positions { reach = None; every = 1; context = 12 }

let blocks_store =
  Cache_index.Positions { reach = None; every = 4; context = 12 }

type 'd state = {
  x : 'd Nx.float32_t;
  y : 'd Nx.float32_t;
  sources : 'd Nx.float32_t;
  entries : 'd Nx.float32_t;
  table : 'd Nx.int64_t;
  blocks : 'd Nx.int64_t;
}

module State = struct
  type (_, 'd) t = 'd state

  let walk c s =
    let open Nx.Ptree.Walk in
    let x = field c "x" tensor s.x in
    let y = field c "y" tensor s.y in
    let sources = field c "sources" tensor s.sources in
    let entries = field c "entries" tensor s.entries in
    let table = field c "table" tensor s.table in
    let blocks = field c "blocks" tensor s.blocks in
    { x; y; sources; entries; table; blocks }
end

let state () = Nx.Ptree.instantiate (module State)

(* Tokens at [pos] writing their positions at [slots] and their blocks at
   [closing]. *)
let stream pos slots closing s =
  let index, tables =
    Cache_index.make ~pos
      [
        (Any sources_store, s.table, slots);
        (Any blocks_store, s.blocks, closing);
      ]
  in
  let table, blocks =
    match tables with
    | [ table; blocks ] -> (table, blocks)
    | _ -> invalid_arg "stream: Cache_index.make returns a table a store"
  in
  let batch = Nx.dim 0 pos and seq = Nx.dim 1 pos in
  let seen, _, sources =
    Cache_index.extend index
      { Cache_index.store = sources_store; entries = s.sources }
      s.x
  in
  (* The positions of each token's block, read off its lane's columns. *)
  let first = Nx.reshape [| batch; seq; 1 |] (Nx.sub pos (Nx.mod_s pos 4L)) in
  let block =
    Nx.add first
      (Nx.reshape [| 1; 1; 4 |]
         (Nx.arange_at (Nx.placement pos) Nx.int64 0 4 1))
  in
  let own =
    Nx.take_along_axis ~axis:1
      (Nx.reshape [| batch; seq * 4 |] block)
      (Nx.reshape [| batch; Nx.dim 1 seen |] seen)
  in
  let sums =
    Nx.reshape [| batch; seq; 1 |]
      (Nx.sum ~axes:[ 2 ] (Nx.reshape [| batch; seq; 4 |] own))
  in
  let closed, sees, entries =
    Cache_index.extend index
      { Cache_index.store = blocks_store; entries = s.entries }
      sums
  in
  let y =
    Nx.sum ~axes:[ 2 ]
      (Nx.where sees
         (Nx.reshape [| batch; 1; Nx.dim 1 closed |] closed)
         (Nx.scalar_like closed 0.))
  in
  {
    s with
    y;
    sources = sources.entries;
    entries = entries.entries;
    table;
    blocks;
  }

(* A prompt of 6 positions, which splits block 1, then 6 one-token steps that
   close blocks 1 and 2. Block [j] holds [16 j + 10]. Position [p] takes slot
   [order.(p)] and block [j] slot [block_order.(j)], named in tables that start
   empty. *)
let order = [| 5; 11; 0; 7; 2; 9; 4; 1; 10; 3; 8; 6 |]
let block_order = [| 1; 2; 0 |]

let test_stream_on_metal () =
  let module Metal = (val Lazy.force metal) in
  let state = state () in
  let step =
    let step =
      Rune.jit
        Nx.Ptree.(tensor @-> tensor @-> tensor @-> state @-> returns state)
        stream
    in
    fun pos slots closing s -> step pos slots closing (Nx.Ptree.donate state s)
  in
  let on x = Nx.place Metal.on x in
  let call s positions =
    let n = Array.length positions in
    let pos = int64s [| 1; n |] positions in
    let slots = int64s [| 1; n |] (Array.map (fun p -> order.(p)) positions) in
    let closing =
      int64s [| 1; n |] (Array.map (fun p -> block_order.(p / 4)) positions)
    in
    let x = Nx.add_s (Nx.cast Nx.float32 (Nx.reshape [| 1; n; 1 |] pos)) 1. in
    step (on pos) (on slots) (on closing)
      { s with x = on x; y = on (Nx.zeros Nx.float32 [| 1; n |]) }
  in
  let s =
    call
      {
        x = on (Nx.zeros Nx.float32 [| 1; 1; 1 |]);
        y = on (Nx.zeros Nx.float32 [| 1; 1 |]);
        sources = on (Nx.zeros Nx.float32 [| 12; 1 |]);
        entries = on (Nx.zeros Nx.float32 [| 3; 1 |]);
        table = on (Nx.full Nx.int64 [| 1; 12 |] (-1L));
        blocks = on (Nx.full Nx.int64 [| 1; 3 |] (-1L));
      }
      [| 0; 1; 2; 3; 4; 5 |]
  in
  let ys = ref (Array.to_list (flat s.y)) and s = ref s in
  for t = 6 to 11 do
    s := call !s [| t |];
    ys := !ys @ Array.to_list (flat !s.y)
  done;
  let expected =
    List.init 12 (fun t ->
        List.fold_left ( +. ) 0.
          (List.init 3 (fun j ->
               if (j + 1) * 4 <= t + 1 then float_of_int ((16 * j) + 10) else 0.)))
  in
  equal ~msg:"outputs" (list float_exact) expected !ys;
  equal ~msg:"entries, at their shuffled slots" (array float_exact)
    [| 42.; 10.; 26. |]
    (Array.sub (flat !s.entries) 0 3);
  equal ~msg:"the table names each position's slot" (array int) order
    (ints !s.table);
  equal ~msg:"the blocks' table names each block's slot" (array int) block_order
    (ints !s.blocks)

(* One slot, so the pool's slot axis has extent 1: a token that stores nothing
   leaves the slot as a token that stores there left it. *)
let test_one_slot_on_metal () =
  let module Metal = (val Lazy.force metal) in
  let on x = Nx.place Metal.on x in
  let store = Cache_index.Positions { reach = None; every = 1; context = 2 } in
  List.iter
    (fun (msg, pos, table, expected) ->
      let values =
        Nx.create Nx.float32 [| 1; 2; 2; 4 |]
          (Array.init 16 (fun i -> if i < 8 then 10. else 20.))
      in
      let pool = Nx.zeros Nx.float32 [| 1; 2; 4 |] in
      let slots = Array.map (fun p -> if p < 0 then -1 else table.(p)) pos in
      let f pos table slots values entries =
        let index, _ = Cache_index.make ~pos [ (Any store, table, slots) ] in
        let _, _, p =
          Cache_index.extend index { Cache_index.store; entries } values
        in
        p.entries
      in
      let step =
        Rune.jit
          Nx.Ptree.(
            tensor @-> tensor @-> tensor @-> tensor @-> tensor
            @-> returns tensor)
          f
      in
      equal ~msg (array float_exact) (Array.make 8 expected)
        (flat
           (step
              (on (int64s [| 1; 2 |] pos))
              (on (int64s [| 1; Array.length table |] table))
              (on (int64s [| 1; 2 |] slots))
              (on values) (on pool))))
    [
      ("padding after the token", [| 0; -1 |], [| 0 |], 10.);
      ("padding before the token", [| -1; 0 |], [| 0 |], 20.);
      ("an unallocated column before it", [| 0; 1 |], [| -1; 0 |], 20.);
    ]

let () =
  exit
    (run "kaun cache index metal"
       [
         group "blocks and tables"
           [
             test
               "a stream of blocks compiled for Metal stores and reads the \
                expected entries"
               test_stream_on_metal;
             test "a pool of one slot keeps what its token stored"
               test_one_slot_on_metal;
           ];
       ])
