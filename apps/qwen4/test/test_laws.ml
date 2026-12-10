(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The laws of the parts of the model that keep a state, on the small
   checkpoints: a Gated DeltaNet layer (layer 0), the first attention layer,
   whose indexer writes its group keys, and the n-gram layer over the rows of
   the n-gram ids, on the embedding's streams. Each is held against its own
   computation of a prompt in one call from an empty state, within the tolerance
   each fixture states (Fixture.tau).

   The prompt in several calls gives the same outputs and state: in the calls
   the fixture's decode splits record (a prefix then steps, one token a call,
   and calls of 63, 64 and 65 tokens, which end before, at and after a block of
   the delta rule), and in drawn calls. A lane of the fixture's batch, padded on
   the left, gives the outputs and state of the lane alone. A prompt at position
   0 after another, through the other's state, gives bit for bit the outputs and
   state of an empty state. Compiled, the part gives the eager outputs and
   state, for the prompt in one call and a step after it; the n-gram ids stay on
   the host, outside the compiled n-gram layer. *)

open Windtrap
open Fixture

type model = { cfg : Config.t; model : (Nx.host Nx.float32_t, Nx.host) Qwen4.t }

(* More positions than any prompt holds. *)
let positions = 256

(* A state's array: a pool of an entry per lane, [[| lanes; … |]], or one in
   blocks of [every] positions, [[| lanes * width; … |]]. *)
type 'a held = Per_lane of 'a | Blocks of { every : int; entries : 'a }

let per_lane (p : (_, [ `Sequence ]) Kaun.Cache_index.pool) = Per_lane p.entries

let blocks store entries =
  match (store : [ `Positions ] Kaun.Cache_index.store) with
  | Positions { every; _ } -> Blocks { every; entries }

(* Lane [b]'s part of [h], in a state of [lanes] lanes, [b] holding [len] tokens
   from position 0: in blocks, those it closed. *)
let live ~lanes ~len h b =
  match h with
  | Per_lane x -> Nx.slice [ R (b, b + 1) ] x
  | Blocks { every; entries } ->
      let width = Nx.dim 0 entries / lanes in
      Nx.slice [ R (b * width, (b * width) + (len / every)) ] entries

(* A part of the model and its state ['s]: a state of zeros made through a room,
   a call on tokens, the same call compiled, and the state's arrays by name: its
   values, and the token ids it keeps, which are compared exactly. *)
type 's part = {
  empty : 'r. ('r, Nx.host) Kaun.Cache_index.room -> 's;
  call :
    's ->
    Nx.host Kaun.Cache_index.t ->
    Nx.host Nx.int64_t ->
    Nx.host Nx.float32_t * 's;
  compiled :
    unit ->
    's ->
    Nx.host Kaun.Cache_index.t ->
    Nx.host Nx.int64_t ->
    Nx.host Nx.float32_t * 's;
  values : 's -> (string * Nx.host Nx.float32_t held) list;
  ids : 's -> (string * Nx.host Nx.int64_t held) list;
}

let streams t tokens = Qwen4.streams t.cfg t.model tokens

(* Layer [i] on the embedding's streams. An attention layer chooses in a call
   where a token sees more closed groups than its indexer keeps, and its stores
   hold [context] positions. *)
let layer ~context i t =
  let l = List.nth t.model.layers i and rope = rope t.cfg in
  let select index = Sparse_attention.selects t.cfg index in
  let compiled () =
    let program select =
      Rune.jit
        Nx.Ptree.(
          let state = instantiate (module Qwen4.State.Layer) in
          instantiate (module Qwen4.Layer)
          @-> state @-> v Kaun.Cache_index.walk @-> tensor
          @-> returns (pair tensor state))
        (Qwen4.layer t.cfg ~rope ~select)
    in
    let chooses = program true and reads = program false in
    fun st index tokens ->
      let f = if select index then chooses else reads in
      f l st index (streams t tokens)
  in
  let empty room : _ Qwen4.State.layer =
    match l.mixer with
    | Delta _ -> Delta (Delta_net.state t.cfg Nx.float32 room)
    | Sparse _ -> Sparse (Sparse_attention.state t.cfg ~context Nx.float32 room)
  in
  let values : _ Qwen4.State.layer -> _ = function
    | Delta st ->
        [ ("state", per_lane st.s); ("convolution's inputs", per_lane st.tail) ]
    | Sparse st ->
        [
          ("keys", blocks st.kv.store st.kv.keys);
          ("values", blocks st.kv.store st.kv.values);
          ("group keys", blocks st.groups.store st.groups.entries);
          ("unfinished group's keys", per_lane st.tail);
        ]
  in
  {
    empty;
    call =
      (fun st index tokens ->
        Qwen4.layer t.cfg ~rope ~select:(select index) l st index
          (streams t tokens));
    compiled;
    values;
    ids = (fun _ -> []);
  }

(* The n-gram ids on the host, then the n-gram layer over their rows. *)
let ngram t =
  let g = t.model.ngram in
  let with_rows apply (last, st) index tokens =
    let ids, last = Ngram.ids g last index tokens in
    let y, st =
      apply st index ~rows:(Ngram.rows g Nx.float32 ids) (streams t tokens)
    in
    (y, (last, st))
  in
  let compiled () =
    let pool c p =
      Nx.Ptree.Walk.under Kaun.Cache_index.walk_pool Nx.Ptree.Walk.tensor c p
    in
    let f =
      Rune.jit
        Nx.Ptree.(
          instantiate (module Ple)
          @-> v pool @-> v Kaun.Cache_index.walk @-> tensor @-> tensor
          @-> returns (pair tensor (v pool)))
        (fun p st index rows x -> Ple.apply t.cfg p st index ~rows x)
    in
    with_rows (fun st index ~rows x -> f t.model.ple st index rows x)
  in
  {
    empty =
      (fun room -> (Ngram.state t.cfg room, Ple.state t.cfg Nx.float32 room));
    call = with_rows (Ple.apply t.cfg t.model.ple);
    compiled;
    values = (fun (_, st) -> [ ("convolution's inputs", per_lane st) ]);
    ids = (fun (last, _) -> [ ("last tokens", per_lane last) ]);
  }

(* The prompt [ids] in one call from an empty state. *)
let one_call part ids =
  let n = Array.length ids in
  let room = room ~lanes:1 n in
  part.call (part.empty room) (piece room 0 n) (ids_tensor [| ids |])

(* [check name want got] over each of the states' values, and the ids compared
   exactly: [want]'s lane, of [lens.(lane)] tokens, against [got]'s lane [lane],
   [got]'s lanes holding [lens] tokens. A pool in blocks is compared over the
   blocks its lane closed: the rest is unread, and a restart leaves the earlier
   sequence's blocks there. *)
let arrays ?(lane = 0) ~lens part check want got =
  let int64s t = Nx.to_array (Nx.reshape [| -1 |] t) in
  let lanes = Array.length lens in
  let named name =
    if lanes = 1 then name else Printf.sprintf "lane %d's %s" lane name
  in
  let pair f wants gots =
    List.iter2
      (fun (name, w) (_, g) ->
        f (named name)
          (live ~lanes:1 ~len:lens.(lane) w 0)
          (live ~lanes ~len:lens.(lane) g lane))
      wants gots
  in
  pair check (part.values want) (part.values got);
  pair
    (fun name w g -> equal ~msg:name (array int64) (int64s w) (int64s g))
    (part.ids want) (part.ids got)

let agree ~tol ~lens part (y, st) (y', st') =
  within ~tol "outputs" y y';
  arrays ~lens part (within ~tol) st st'

(* The fixture's prompts in the calls of its decode splits, then in drawn calls,
   one token often. *)
let splits ~tol part fx =
  prop "a prompt in pieces is the prompt in one call"
    ~examples:(decode_calls fx) (drawn_calls fx) (fun (_, ids, calls) ->
      let after_first = Array.sub calls 1 (Array.length calls - 1) in
      cover "a call of one token" (Array.mem 1 calls);
      cover "a call of more than 64 tokens"
        (Array.exists (fun k -> k > 64) calls);
      cover "a call of several tokens after another"
        (Array.exists (fun k -> k > 1) after_first);
      let part = Lazy.force part in
      let room = room ~lanes:1 (Array.length ids) in
      agree ~tol
        ~lens:[| Array.length ids |]
        part (one_call part ids)
        (fed room part.call (part.empty room) ids calls))

let batch ~tol part fx =
  test "a padded lane is the lane alone" (fun () ->
      let part = Lazy.force part in
      let lanes =
        List.map
          (fun p -> ints fx ("prompts." ^ p ^ ".ids"))
          (String.split_on_char ',' (meta fx "batch.prompts"))
      in
      let width = List.fold_left (fun m l -> max m (Array.length l)) 0 lanes in
      let lens = Array.of_list (List.map Array.length lanes) in
      let room = room ~lanes:(Array.length lens) width in
      let y, st =
        part.call (part.empty room) (padded room ~width lens)
          (int_tensor fx "batch.ids")
      in
      List.iteri
        (fun i ids ->
          let pad = width - Array.length ids in
          let y', st' = one_call part ids in
          within ~tol
            (Printf.sprintf "lane %d's outputs" i)
            y'
            (Nx.slice [ R (i, i + 1); R (pad, width) ] y);
          arrays ~lane:i ~lens part
            (fun name want got ->
              within ~tol (Printf.sprintf "lane %d's %s" i name) want got)
            st' st)
        lanes)

let restart part fx =
  test "a restart at position 0 is an empty state" (fun () ->
      let part = Lazy.force part in
      let prompt key =
        ints fx ("prompts." ^ meta fx ("restart." ^ key) ^ ".ids")
      in
      let first = prompt "first" and second = prompt "second" in
      let n = Array.length second in
      let room = room ~lanes:1 (max n (Array.length first)) in
      let _, st =
        part.call (part.empty room)
          (piece room 0 (Array.length first))
          (ids_tensor [| first |])
      in
      let y, st = part.call st (piece room 0 n) (ids_tensor [| second |]) in
      let y', st' = one_call part second in
      same "outputs" y' y;
      arrays ~lens:[| n |] part same st' st)

let compiled ~tol part fx =
  test "compiled is eager" (fun () ->
      let part = Lazy.force part in
      let f = part.compiled () in
      let ids = ints fx "prompts.long.ids" in
      let n = Array.length ids in
      let prompt = ids_tensor [| Array.sub ids 0 (n - 1) |]
      and last = ids_tensor [| [| ids.(n - 1) |] |] in
      let room = room ~lanes:1 n in
      let index = piece room 0 (n - 1) and step = piece room (n - 1) 1 in
      let eager = part.call (part.empty room) index prompt in
      let jitted = f (part.empty room) index prompt in
      agree ~tol ~lens:[| n - 1 |] part eager jitted;
      agree ~tol ~lens:[| n |] part
        (part.call (snd eager) step last)
        (f (snd jitted) step last))

let laws ~compile name fx part =
  let tol = tau fx and has key = List.mem_assoc key fx.meta in
  group name
    (List.concat
       [
         [ splits ~tol part fx ];
         (if has "batch.prompts" then [ batch ~tol part fx ] else []);
         (if has "restart.first" then [ restart part fx ] else []);
         (if compile then [ compiled ~tol part fx ] else []);
       ])

let checkpoint name =
  let fx = load name in
  let t =
    lazy
      (let cfg, model = model Nx.float32 name in
       { cfg; model })
  in
  let part make = lazy (make (Lazy.force t)) in
  (* The first attention layer, its stores holding more groups than its indexer
     keeps and more positions than any prompt. *)
  let attention t =
    let kinds = Array.to_list t.cfg.Config.kinds in
    let rec first i = function
      | Config.Sparse :: _ -> i
      | _ :: l -> first (i + 1) l
      | [] -> invalid_arg "no attention layer"
    in
    let context = max (2 * t.cfg.budget) positions in
    layer ~context (first 0 kinds) t
  in
  group name
    [
      laws ~compile:(name = "qwen4-decay") "Gated DeltaNet layer" fx
        (part (layer ~context:positions 0));
      laws
        ~compile:(name = "qwen4-sparse" || name = "qwen4-dense")
        "attention layer" fx (part attention);
      laws ~compile:(name = "qwen4-dense") "n-gram layer" fx (part ngram);
    ]

let () =
  run "Laws of the layers that keep a state"
    (List.map checkpoint
       [
         "qwen4-dense";
         "qwen4-dense-bf16";
         "qwen4-sparse";
         "qwen4-sparse-bf16";
         "qwen4-decay";
       ])
  |> exit
