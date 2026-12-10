(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Kaun_engine's calls run through a two-layer model of kaun's layers, one
   attending over every earlier position and one within a reach of 5: sequences
   that join others' slots give what each gives decoded alone. *)

open Windtrap
open Kaun
module E = Kaun_engine

let vocab = 11
let embed = 8
let head_dim = 2
let context = 64
let width = 32
let rows = 3
let slots = 64
let reach = 5
let extra = 3 (* Tokens each sequence generates. *)
let full = Cache_index.Positions { reach = None; every = 1; context }
let sliding = Cache_index.Positions { reach = Some reach; every = 1; context }

let stores =
  [
    (E.Positions { reach = None; every = 1; context; bytes = 1 }, slots);
    (E.Positions { reach = Some reach; every = 1; context; bytes = 1 }, slots);
  ]

(* The model *)

type params = {
  emb : (Nx.host Nx.float32_t, Nx.host) Embedding.t;
  l1 : (Nx.host Nx.float32_t, Nx.host) Attention.t;
  l2 : (Nx.host Nx.float32_t, Nx.host) Attention.t;
  out : (Nx.host Nx.float32_t, Nx.host) Linear.t;
}

let params =
  lazy
    (let k = Nx.Rng.split ~n:4 (Nx.Rng.key 7) in
     {
       emb = Embedding.init ~key:k.(0) ~vocab ~dim:embed;
       l1 = Attention.init ~key:k.(1) ~embed_dim:embed;
       l2 = Attention.init ~key:k.(2) ~embed_dim:embed;
       out = Linear.init ~key:k.(3) ~inputs:embed ~outputs:vocab;
     })

let rope = lazy (Rope.make ~head_dim ~context ())

let caches () =
  let room = Cache_index.room Nx.Host.on (Counts (fun _ -> slots)) in
  let cache store =
    Attention.Cache.make ~kv_heads:(embed / head_dim) ~head_dim room Nx.float32
      store
  in
  (cache full, cache sliding)

let forward (c1, c2) index ids =
  let p = Lazy.force params and rope = Lazy.force rope in
  let x = Embedding.apply p.emb ids in
  let y, c1 = Attention.cached ~head_dim ~rope p.l1 c1 index x in
  let x = Nx.add x y in
  let y, c2 = Attention.cached ~head_dim ~rope p.l2 c2 index x in
  (Linear.apply p.out (Nx.add x y), (c1, c2))

(* A caller: the engine, the pools and the books *)

type run = {
  e : E.t;
  mutable caches :
    (Nx.host Nx.float32_t, Nx.host) Attention.Cache.t
    * (Nx.host Nx.float32_t, Nx.host) Attention.Cache.t;
  mutable books : Nx.host Nx.int64_t list * Nx.host Nx.int64_t;
  logits : (int * int, float array) Hashtbl.t;
      (* Each sequence's logits at each position its calls fed. *)
}

let start () =
  let e = E.make ~rows ~width stores in
  {
    e;
    caches = caches ();
    books = E.books e Nx.Host.on;
    logits = Hashtbl.create 64;
  }

let num n = Nx.scalar Nx.int64 (Int64.of_int n)

(* Runs [c]'s fixes and step, keeps each fed token's logits, and gives each lane
   that chooses its greedy token. *)
let step r (c : E.call) =
  let books =
    List.fold_left (fun b (n, piece) -> E.apply b (num n) piece) r.books c.fixes
  in
  let tables, last = E.apply books (num c.number) c.edits in
  let index, tables =
    Cache_index.make ~row:c.row ~pos:c.pos
      (List.map2
         (fun (s, t) w -> (Cache_index.Any s, t, w))
         [ (full, List.nth tables 0); (sliding, List.nth tables 1) ]
         c.writes)
  in
  let logits, caches = forward r.caches index c.ids in
  r.books <- (tables, last);
  r.caches <- caches;
  let a = Nx.to_array logits and seq = c.shape.seq in
  List.mapi
    (fun b (l : E.lane) ->
      let at j = Array.sub a (((b * seq) + j) * vocab) vocab in
      for p = l.first to l.first + l.count - 1 do
        let j = seq - l.count + (p - l.first) in
        Hashtbl.replace r.logits ((l.sequence :> int), p) (at j)
      done;
      let last = at (seq - 1) in
      let best = ref 0 in
      Array.iteri (fun v x -> if x > last.(!best) then best := v) last;
      (l, !best))
    c.lanes

(* Feeds [ss] in calls of [shape] until none is due, each generating [extra]
   greedy tokens. *)
let decode r shape ss =
  let goal = List.map (fun s -> (s, (E.numbers r.e s).length + extra)) ss in
  let rec loop () =
    let due =
      List.filter
        (fun s ->
          let v = E.numbers r.e s in
          v.length > v.fed)
        ss
    in
    if due <> [] then
      begin match E.call r.e shape due with
      | Error _ -> fail "a call refused"
      | Ok c ->
          List.iter
            (fun ((l : E.lane), token) ->
              let s = l.sequence in
              if l.choice && (E.numbers r.e s).length < List.assoc s goal then
                E.push r.e s [| token |])
            (step r c);
          loop ()
      end
  in
  loop ()

let admit r ids = Result.get_ok (E.admit r.e ~scope:"" ids)

(* The prompts: a shared prefix of 8 tokens, past the reach, then one token
   each. *)
let prefix = [| 3; 1; 4; 1; 5; 9; 2; 6 |]
let prompt last = Array.append prefix [| last |]
let one = { E.batch = rows; seq = 1; cells = 16 }
let chunks = { E.batch = rows; seq = 4; cells = 16 }

(* Each sequence decoded alone in one-token lanes: its tokens and logits. *)
let alone ids =
  let r = start () in
  let s = admit r ids in
  decode r one [ s ];
  let toks = E.tokens r.e s in
  ( toks,
    Array.init (Array.length toks) (fun p ->
        Hashtbl.find r.logits ((s :> int), p)) )

(* The first sequence decodes and finishes; the two others join its remembered
   slots, past the reach, and decode together in calls of [shape]. *)
let together shape =
  let r = start () in
  let s0 = admit r (prompt 0) in
  decode r shape [ s0 ];
  let t0 = E.tokens r.e s0 in
  E.finish r.e s0;
  let s1 = admit r (prompt 1) and s2 = admit r (prompt 2) in
  decode r shape [ s1; s2 ];
  (r, [ (s0, t0); (s1, E.tokens r.e s1); (s2, E.tokens r.e s2) ])

let check_against ~w shape =
  let r, seqs = together shape in
  equal int ~msg:"tokens the joins spared"
    (2 * Array.length prefix)
    (E.counts r.e).joined;
  List.iteri
    (fun i ((s : E.sequence), toks) ->
      let want, logits = alone (prompt i) in
      equal (array int) ~msg:(Printf.sprintf "sequence %d's tokens" i) want toks;
      Hashtbl.iter
        (fun (s', p) got ->
          if s' = (s :> int) then
            equal (array w)
              ~msg:(Printf.sprintf "sequence %d's logits at %d" i p)
              logits.(p) got)
        r.logits)
    seqs

(* At float32 within 1e-4 of the larger of 1 and the logit. *)
let reassociated = float_rel ~rel:1e-4 ~abs:1e-4

let () =
  exit
    (run "kaun engine through a model"
       [
         test "one-token lanes are each sequence alone, bit for bit" (fun () ->
             check_against ~w:float_exact one);
         test "chunks are each sequence alone up to reassociation" (fun () ->
             check_against ~w:reassociated chunks);
       ])
