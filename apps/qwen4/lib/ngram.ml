(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Kaun

(* [sizes] is [[| ngram - 1; ngram_heads |]], a row a length of n-gram, so that
   one remainder serves every head. *)
type t = {
  cfg : Config.t;
  multipliers : int64 array;
  sizes : Nx.host Nx.int64_t;
  offsets : Nx.host Nx.int64_t;
  table : table;
}

(* The table's shards, as given, and the row each starts at. *)
and table =
  | Table : {
      shards : (float, 'b, Nx.host) Nx.t array;
      starts : int64 array;
    }
      -> table

let heads (cfg : Config.t) = (cfg.ngram - 1) * cfg.ngram_heads

let make (cfg : Config.t) ~multipliers ~sizes ~offsets shards =
  let fail fmt = Printf.ksprintf invalid_arg ("Ngram.make: " ^^ fmt) in
  let heads = heads cfg in
  (* Every token, eos included, lies in [0, vocab), which the bound needs. *)
  if cfg.eos < 0 || cfg.eos >= cfg.vocab then
    fail "eos is %d, outside [0, %d)" cfg.eos cfg.vocab;
  if Array.length multipliers <> cfg.ngram then
    fail "%d multipliers for n-grams of %d tokens" (Array.length multipliers)
      cfg.ngram;
  (* The greatest multiplier whose product with every token fits in int64. *)
  let bound = Int64.div Int64.max_int (Int64.of_int (max 1 (cfg.vocab - 1))) in
  Array.iteri
    (fun j m ->
      if m < 0L || m > bound then
        fail "multiplier %d is %Ld, outside [0, %Ld]" j m bound)
    multipliers;
  if Array.length sizes <> heads || Array.length offsets <> heads then
    fail "%d sizes and %d offsets for %d heads" (Array.length sizes)
      (Array.length offsets) heads;
  if List.is_empty shards then fail "the table has no shard";
  let width = cfg.ple_dim / heads in
  let shard_rows i s =
    match Nx.shape s with
    | [| rows; w |] when w = width -> Int64.of_int rows
    | shape ->
        fail "shard %d has shape [%s], [rows; %d] expected" i
          (String.concat "; " (Array.to_list (Array.map string_of_int shape)))
          width
  in
  let shards = Array.of_list shards in
  let starts = Array.make (Array.length shards) 0L in
  let rows = ref 0L in
  Array.iteri
    (fun i s ->
      starts.(i) <- !rows;
      rows := Int64.add !rows (shard_rows i s))
    shards;
  let rows = !rows in
  Array.iteri
    (fun h size ->
      let offset = offsets.(h) in
      if size <= 0L then fail "head %d has size %Ld" h size;
      if offset < 0L || offset > Int64.sub rows size then
        fail "head %d's rows %Ld to %Ld are outside the table's %Ld" h offset
          (Int64.add offset size) rows)
    sizes;
  {
    cfg;
    multipliers;
    sizes = Nx.create Nx.int64 [| cfg.ngram - 1; cfg.ngram_heads |] sizes;
    offsets = Nx.create Nx.int64 [| heads |] offsets;
    table = Table { shards; starts };
  }

let state (cfg : Config.t) room =
  Cache_index.pool room Nx.int64 Cache_index.Sequence [| cfg.ngram - 1 |]

let ids g st index tokens =
  let b = Nx.dim 0 tokens and s = Nx.dim 1 tokens in
  let r = g.cfg.ngram - 1 and eos = Int64.of_int g.cfg.eos in
  (* [seen] holds each lane's last [r] tokens before the call, then the call's:
     the token [j] before token [t] is column [r - j + t]. *)
  let seen, st = Cache_index.recent index st tokens in
  let pos = Cache_index.positions index in
  let before j = Nx.less_s pos (Int64.of_int j) in
  let term j w = Nx.mul_s w g.multipliers.(j) in
  (* The mixes of the n-grams of 2 to [ngram] tokens, each the last's with the
     token [j] before, [w], which is eos where [cut] holds: where the sequence
     starts after it, or the token [j - 1] before is eos. *)
  let rec mixes j cut mix =
    if j > r then []
    else
      let w =
        Nx.where cut
          (Nx.scalar_like tokens eos)
          (Nx.slice [ A; R (r - j, r - j + s) ] seen)
      in
      let mix = Nx.bitwise_xor mix (term j w) in
      let cut = Nx.logical_or (before (j + 1)) (Nx.equal_s w eos) in
      mix :: mixes (j + 1) cut mix
  in
  let mixes = Nx.stack ~axis:2 (mixes 1 (before 1) (term 0 tokens)) in
  let rows = Nx.mod_ (Nx.unsqueeze ~axes:[ 3 ] mixes) g.sizes in
  (Nx.add (Nx.reshape [| b; s; heads g.cfg |] rows) g.offsets, st)

(* The shard that holds row [id]: the last that starts at or before it, which
   passes over empty shards. *)
let owner starts id =
  let lo = ref 0 and hi = ref (Array.length starts - 1) in
  while !lo < !hi do
    let mid = (!lo + !hi + 1) / 2 in
    if Int64.compare starts.(mid) id <= 0 then lo := mid else hi := mid - 1
  done;
  !lo

(* The rows of [shards] at the ids [flat], sorted by shard, so that each shard
   gathers its own ids in one piece, and one gather over the pieces joined puts
   each row back at its id's place. The work grows with the ids, never with the
   shards: a token's ids touch at most [heads] of them. *)
let gather (type b) (shards : (float, b, Nx.host) Nx.t array) starts flat :
    (float, b, Nx.host) Nx.t =
  let flat = Nx.to_array flat in
  let n = Array.length flat in
  let owners = Array.map (owner starts) flat in
  let order = Array.init n Fun.id in
  Array.stable_sort (fun a b -> Int.compare owners.(a) owners.(b)) order;
  (* [local.(at)] is the row in its shard of the id sorted to [at], and
     [place.(k)] where id [k] was sorted to. *)
  let local = Array.make n 0L and place = Array.make n 0L in
  Array.iteri
    (fun at k ->
      local.(at) <- Int64.sub flat.(k) starts.(owners.(k));
      place.(k) <- Int64.of_int at)
    order;
  let piece at len =
    let ids = Nx.create Nx.int64 [| len |] (Array.sub local at len) in
    Nx.take ~axis:0 ids shards.(owners.(order.(at)))
  in
  (* The runs of one shard among the sorted ids, from the last. *)
  let rec runs stop at pieces =
    if at < 0 then pieces
    else if at > 0 && owners.(order.(at - 1)) = owners.(order.(at)) then
      runs stop (at - 1) pieces
    else runs at (at - 1) (piece at (stop - at) :: pieces)
  in
  match runs n (n - 1) [] with
  | [] -> Nx.take ~axis:0 (Nx.create Nx.int64 [| 0 |] [||]) shards.(0)
  | [ one ] -> one
  | pieces ->
      Nx.take ~axis:0
        (Nx.create Nx.int64 [| n |] place)
        (Nx.concatenate ~axis:0 pieces)

let rows g dt ids =
  let shape = Nx.shape ids in
  let lead = Array.sub shape 0 (Array.length shape - 1) in
  let flat = Nx.reshape [| -1 |] ids in
  let (Table { shards; starts }) = g.table in
  let picked =
    if Array.length shards = 1 then Nx.take ~axis:0 flat shards.(0)
    else gather shards starts flat
  in
  Nx.reshape (Array.append lead [| g.cfg.ple_dim |]) (Nx.cast dt picked)
