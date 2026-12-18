(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The small checkpoint served through Kaun_engine: a sequence that joins a
   finished one past its sliding window gives what it gives decoded alone. *)

open Windtrap
open Kaun
open Fixture
module E = Kaun_engine

let rows = 2
let width = 16
let slots = 32
let shape = { E.batch = rows; seq = 1; cells = 32 }
let host _ ~axis:_ = Nx.Host.on

let model =
  lazy
    (let cfg, weights = checkpoint "gpt-oss-mxfp4" in
     (cfg, Gpt_oss.of_hf ~placement:host cfg Nx.float32 weights))

let room n = Cache_index.room ~cut:host Nx.Host.on (Counts (fun _ -> n))

(* The model's stores, each once, in block order. *)
let stores cfg =
  List.fold_left
    (fun acc (c : _ Attention.Cache.t) ->
      if List.mem c.store acc then acc else acc @ [ c.store ])
    []
    (Gpt_oss.state cfg Nx.float32 (room 0))

type run = {
  e : E.t;
  stores : [ `Positions ] Cache_index.store list;
  mutable caches : (Nx.host Nx.float32_t, Nx.host) Attention.Cache.t list;
  mutable books : Nx.host Nx.int64_t list * Nx.host Nx.int64_t;
  logits : (int * int, float array) Hashtbl.t;
}

let start () =
  let cfg, _ = Lazy.force model in
  let stores = stores cfg in
  let declared (Cache_index.Positions { reach; every; context }) =
    (E.Positions { reach; every; context; bytes = 1 }, slots)
  in
  let e = E.make ~rows ~width (List.map declared stores) in
  {
    e;
    stores;
    caches = Gpt_oss.state cfg Nx.float32 (room slots);
    books = E.books e Nx.Host.on;
    logits = Hashtbl.create 64;
  }

let num n = Nx.scalar Nx.int64 (Int64.of_int n)

(* Runs [c], keeps each fed token's logits, and gives each lane that chooses
   its greedy token. *)
let step r (c : E.call) =
  let cfg, p = Lazy.force model in
  let books =
    List.fold_left (fun b (n, piece) -> E.apply b (num n) piece) r.books c.fixes
  in
  let tables, last = E.apply books (num c.number) c.edits in
  let index, tables =
    Cache_index.make ~row:c.row ~pos:c.pos
      (List.map2
         (fun (s, t) w -> (Cache_index.Any s, t, w))
         (List.combine r.stores tables)
         c.writes)
  in
  let h, caches = Gpt_oss.cached cfg p r.caches index c.ids in
  r.books <- (tables, last);
  r.caches <- caches;
  let a = flat (Gpt_oss.logits cfg p h) in
  let vocab = Array.length a / (c.shape.batch * c.shape.seq) in
  List.mapi
    (fun b (l : E.lane) ->
      let at = Array.sub a (b * vocab) vocab in
      Hashtbl.replace r.logits ((l.sequence :> int), l.first) at;
      let best = ref 0 in
      Array.iteri (fun v x -> if x > at.(!best) then best := v) at;
      (l, !best))
    c.lanes

(* Feeds [s] one token a call until nothing is due, generating [extra]
   greedy tokens. *)
let decode r s ~extra =
  let goal = (E.numbers r.e s).length + extra in
  let rec loop () =
    let v = E.numbers r.e s in
    if v.length > v.fed then
      match E.call r.e shape [ s ] with
      | Error _ -> fail "a call refused"
      | Ok c ->
          List.iter
            (fun ((l : E.lane), token) ->
              if l.choice && (E.numbers r.e s).length < goal then
                E.push r.e s [| token |])
            (step r c);
          loop ()
  in
  loop ()

let admit r ids = Result.get_ok (E.admit r.e ~scope:"" ids)

(* A prompt three windows long, and one that shares all but its last token. *)
let first = [| 11; 7; 300; 42; 5; 99; 812; 3; 64; 17; 250; 1000 |]
let second = Array.append (Array.sub first 0 11) [| 600 |]
let extra = 2

let test_join () =
  Compiled.here ();
  let cfg, _ = Lazy.force model in
  equal (list (option int)) ~msg:"the stores' reaches"
    [ Some cfg.window; None ]
    (List.map
       (fun (Cache_index.Positions { reach; _ }) -> reach)
       (stores cfg));
  let r = start () in
  let a = admit r first in
  decode r a ~extra;
  E.finish r.e a;
  let b = admit r second in
  decode r b ~extra;
  equal int ~msg:"tokens the join spared" 11 (E.counts r.e).joined;
  let alone = start () in
  let b' = admit alone second in
  decode alone b' ~extra;
  equal (array int) ~msg:"tokens" (E.tokens alone.e b') (E.tokens r.e b);
  for p = 11 to Array.length second + extra - 1 do
    equal (array float_exact)
      ~msg:(Printf.sprintf "logits at %d" p)
      (Hashtbl.find alone.logits ((b' :> int), p))
      (Hashtbl.find r.logits ((b :> int), p))
  done

let () =
  exit
    (run "gpt-oss through Kaun_engine"
       [
         test "a sequence joining a finished one past its window is itself alone"
           test_join;
       ])
