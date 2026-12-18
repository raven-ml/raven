(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The small checkpoint served through Serving on CPU:1: jobs served together
   get what each gets served alone, a draw included, and each way a job ends
   reaches its close. *)

open Windtrap
open Fixture
module Cpu1 = (val Nx.devices [ Result.get_ok (Rig.software "CPU:1") ])

let cpu1 = Cpu1.on
let width = 32

(* Chunks of two lanes of 4 tokens and decode steps of two lanes. *)
let server =
  lazy
    (let cfg, weights = checkpoint "gpt-oss-mxfp4" in
     let place _ ~axis:_ = cpu1 in
     let p = Gpt_oss.of_hf ~placement:place cfg Nx.float32 weights in
     Serving.make ~cut:place ~at:cpu1 ~memory:(1 lsl 16) ~rows:2 ~width
       ~shapes:
         [
           { Kaun_engine.batch = 2; seq = 4; cells = 16 };
           { batch = 2; seq = 1; cells = 16 };
         ]
       (Gpt_oss.place_config cpu1 cfg)
       p Nx.float32)

(* What a job was given and how it ended. *)
type got = {
  mutable choices : Serving.choice list; (* Latest first. *)
  mutable ending : Serving.ending option;
}

(* A job that takes [n] tokens, and what it gets. *)
let job ?(cancel = false) ~scope ~seed ~temperature n =
  let got = { choices = []; ending = None } in
  let chosen c =
    got.choices <- c :: got.choices;
    List.length got.choices < n
  in
  let close why =
    if got.ending <> None then fail "a job closed twice";
    got.ending <- Some why
  in
  ( {
      Serving.scope;
      seed;
      temperature;
      cancel = Atomic.make cancel;
      chosen;
      close;
    },
    got )

(* Serves [requests], handed over at once. *)
let serve requests =
  let left = ref requests in
  Serving.serve (Lazy.force server) ~take:(fun ~block:_ ->
      let r = !left in
      left := [];
      r)

let ending =
  Testable.make ~equal:( = ) ~pp:(fun ppf (e : Serving.ending) ->
      Format.pp_print_string ppf
        (match e with
        | Ended -> "Ended"
        | Length -> "Length"
        | Busy -> "Busy"
        | Refused -> "Refused"
        | Cancelled -> "Cancelled"
        | Bad_logits -> "Bad_logits"
        | Failed -> "Failed"))

let tokens got = List.rev_map (fun (c : Serving.choice) -> c.token) got.choices
let bests got = List.rev_map (fun (c : Serving.choice) -> c.best) got.choices

(* Two prompts sharing a prefix past the window of 4, admitted together, so that
   neither joins the other: the first chooses greedily, the second draws. *)
let prefix = [| 11; 7; 300; 42; 5; 99; 812 |]

let prompts =
  [| Array.append prefix [| 3; 64 |]; Array.append prefix [| 17 |] |]

let settings = [| (0, 0.); (42, 0.8) |]
let count = 5

let test_together () =
  Compiled.here ();
  let alone =
    Array.mapi
      (fun i ids ->
        let seed, temperature = settings.(i) in
        let j, got =
          job ~scope:(Printf.sprintf "alone %d" i) ~seed ~temperature count
        in
        serve [ (ids, j) ];
        got)
      prompts
  in
  let both =
    Array.mapi
      (fun i ids ->
        let seed, temperature = settings.(i) in
        (ids, job ~scope:"together" ~seed ~temperature count))
      prompts
  in
  serve (Array.to_list (Array.map (fun (ids, (j, _)) -> (ids, j)) both));
  Array.iteri
    (fun i (_, (_, got)) ->
      let msg what = Printf.sprintf "job %d's %s" i what in
      equal (option ending) ~msg:(msg "ending") (Some Serving.Ended) got.ending;
      equal (list int) ~msg:(msg "tokens") (tokens alone.(i)) (tokens got);
      equal (list float_exact) ~msg:(msg "largest logits")
        (bests alone.(i))
        (bests got))
    both;
  equal int ~msg:"live sequences" 0 (Serving.counts (Lazy.force server)).live

(* A job whose prompt opens with the 20 tokens a finished one fed joins them,
   its 20 cells in the full store past a call's 16, and gives what it gives
   alone up to reassociation: it feeds its prompt in other chunks. *)
let test_join () =
  Compiled.here ();
  let shared = Array.init 20 (fun i -> (37 * i) + 5) in
  let greedy ~scope = job ~scope ~seed:0 ~temperature:0. count in
  let first, _ = greedy ~scope:"join" in
  serve [ (Array.append shared [| 900 |], first) ];
  let ids = Array.append shared [| 901 |] in
  let alone, alone_got = greedy ~scope:"alone join" in
  serve [ (ids, alone) ];
  let joined = (Serving.counts (Lazy.force server)).joined in
  let second, got = greedy ~scope:"join" in
  serve [ (ids, second) ];
  equal int ~msg:"tokens the join spared" 20
    ((Serving.counts (Lazy.force server)).joined - joined);
  equal (list int) ~msg:"tokens" (tokens alone_got) (tokens got);
  equal
    (list (float_rel ~rel:1e-4 ~abs:1e-4))
    ~msg:"largest logits" (bests alone_got) (bests got)

(* Two rows: the first two jobs admitted take them, and the cancelled one frees
   its own only after the third is turned away. *)
let test_endings () =
  Compiled.here ();
  let greedy ?cancel n = job ?cancel ~scope:"" ~seed:0 ~temperature:0. n in
  let too_long, too_long_got = greedy 1 in
  let refused, refused_got = job ~scope:"" ~seed:0 ~temperature:(-1.) 1 in
  let cancelled, cancelled_got = greedy ~cancel:true 3 in
  let long, long_got = greedy 100 in
  let busy, busy_got = greedy 1 in
  serve
    [
      (Array.make (width + 1) 1, too_long);
      ([| 8 |], refused);
      ([| 6 |], cancelled);
      ([| 4; 5 |], long);
      ([| 7 |], busy);
    ];
  let short, short_got = greedy 2 in
  serve [ ([| 1; 2; 3 |], short) ];
  equal (option ending) ~msg:"a negative temperature" (Some Refused)
    refused_got.ending;
  equal (option ending) ~msg:"a prompt past the context" (Some Length)
    too_long_got.ending;
  equal (option ending) ~msg:"a cancelled job" (Some Cancelled)
    cancelled_got.ending;
  equal int ~msg:"its tokens" 0 (List.length cancelled_got.choices);
  equal (option ending) ~msg:"a job reaching the context" (Some Length)
    long_got.ending;
  equal int ~msg:"its tokens, the last at the context"
    (width - 2 + 1)
    (List.length long_got.choices);
  equal (option ending) ~msg:"a job past the rows" (Some Busy) busy_got.ending;
  equal (option ending) ~msg:"a job that takes two tokens" (Some Ended)
    short_got.ending;
  equal int ~msg:"its tokens" 2 (List.length short_got.choices);
  equal int ~msg:"live sequences" 0 (Serving.counts (Lazy.force server)).live

let () =
  exit
    (run "gpt-oss through Serving"
       [
         test "jobs served together get what each gets alone" test_together;
         test "a job joining a finished one's prefix gets what it gets alone"
           test_join;
         test "each ending reaches its job's close" test_endings;
       ])
