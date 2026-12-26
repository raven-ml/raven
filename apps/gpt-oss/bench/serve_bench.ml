(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* gpt-oss-20b serving many requests at once through [Serving], raven's side of
   the serving comparison with vLLM.

   A workload is [--requests] requests arriving together, prompts of lengths
   drawn uniformly from 512 to 1,536 tokens and tokens drawn uniformly from the
   vocabulary, by [--seed], each generating [--tokens] tokens greedily, the end
   of the turn ignored. In [random] every request has a scope of its own, so
   nothing is shared; in [shared] every prompt opens with one system message of
   512 tokens and all have one scope. Each workload runs at each [--rows]: that
   many requests decode together, admitted in arrival order as rows free, in
   calls of four 512-token chunks or of decode steps of 1, 2, 4, … lanes up to
   the rows, over tables of [--width] columns. The pools take [--memory] GiB.

   Each run reports the output tokens and all tokens, prompts included, a
   second, from the requests' arrival to the last token; the median and 99th
   percentile of the time between a request's consecutive tokens; the median
   time to a request's first token, a token's time being when the loop gives it
   to its request; and the engine's counts of padded positions, positions joined
   and sequences suspended.

   [--checked] requests, drawn by the seed, are then decoded alone, each
   greedily in a scope of its own. A run fails if a request's served tokens
   differ from its alone decode before the first position where that decode's
   two largest logits lie within [tolerance] of each other: there the order of
   the sums of a batched step may choose either.

   With [--prompts DIR], each workload's prompts are written to
   [DIR/<workload>.txt], one request a line, its token ids separated by spaces,
   for the other side of the comparison to read.

   The run holds the model's 13.8 GB of weights, which no test run can, so it is
   outside the bench suite: run it by hand on a GPU, with the weights in raven's
   cache (README.md says how to fetch them):

   dune build --profile release apps/gpt-oss/bench/serve_bench.exe
   ./_build/default/apps/gpt-oss/bench/serve_bench.exe --memory 12 *)

let default_repo = "openai/gpt-oss-20b"
let default_revision = "6cee5e81ee83917806bbde320786a8fb61efebee"
let shortest = 512
let longest = 1536
let system = 512
let chunk = { Kaun_engine.batch = 4; seq = 512; cells = 256 }

(* The error of a logit computed at bfloat16 against its float32 value, relative
   to the larger of 1 and its magnitude. Each of two runs may move both of the
   two largest logits by it, the one up and the other down, so their gap may
   change by four times it between the runs. *)
let bfloat16_error = 5e-2
let tolerance best = 4. *. bfloat16_error *. Float.max 1. (Float.abs best)

type workload = Random | Shared

let workload_name = function Random -> "random" | Shared -> "shared"

(* The prompts, of equal lengths and tokens past the system message in both
   workloads, and the requests checked. *)
let prompts ~seed ~requests ~vocab workload =
  let st = Random.State.make [| seed |] in
  let draw n = Array.init n (fun _ -> Random.State.int st vocab) in
  let message = draw system in
  let prompts =
    Array.init requests (fun _ ->
        let n = shortest + Random.State.int st (longest - shortest + 1) in
        let ids = draw n in
        if workload = Shared then Array.blit message 0 ids 0 system;
        ids)
  in
  prompts

let write_prompts dir workload prompts =
  let file = Filename.concat dir (workload_name workload ^ ".txt") in
  Out_channel.with_open_text file (fun oc ->
      Array.iter
        (fun ids ->
          Out_channel.output_string oc
            (String.concat " " (Array.to_list (Array.map string_of_int ids)));
          Out_channel.output_char oc '\n')
        prompts);
  Printf.printf "%s prompts: %s\n%!" (workload_name workload) file

let checked ~seed ~requests n =
  let st = Random.State.make [| seed; 1 |] in
  let rec pick acc =
    if List.length acc = min n requests then List.sort compare acc
    else
      let i = Random.State.int st requests in
      pick (if List.mem i acc then acc else i :: acc)
  in
  pick []

let shapes rows =
  let rec decode b acc =
    let acc = { chunk with batch = b; seq = 1 } :: acc in
    if b >= rows then List.rev acc else decode (2 * b) acc
  in
  chunk :: decode 1 []

(* Statistics *)

let sorted l =
  let a = Array.of_list l in
  Array.sort Float.compare a;
  a

let median a =
  let n = Array.length a in
  if n = 0 then Float.nan
  else if n mod 2 = 1 then a.(n / 2)
  else (a.((n / 2) - 1) +. a.(n / 2)) /. 2.

let percentile p a =
  let n = Array.length a in
  if n = 0 then Float.nan
  else a.(max 0 (int_of_float (Float.ceil (p *. float_of_int n)) - 1))

(* Serving *)

(* A greedy job of [tokens] tokens: its choices and their times go to [got],
   latest first. Any end but its own fails the run. *)
let job ~scope ~tokens got =
  let n = ref 0 in
  {
    Serving.scope;
    seed = 0;
    temperature = 0.;
    cancel = Atomic.make false;
    chosen =
      (fun c ->
        got := (c, Unix.gettimeofday ()) :: !got;
        incr n;
        !n < tokens);
    close =
      (function
      | Ended -> ()
      | _ -> failwith "serve_bench: a request ended before its tokens");
  }

(* Serves [prompts] as they arrive while rows are free: each request's choices
   and their times, in order, and when they arrived. *)
let serve server ~rows ~tokens ~scope prompts =
  let n = Array.length prompts in
  let got = Array.init n (fun _ -> ref []) in
  let next = ref 0 and arrival = ref Float.nan in
  let take ~block:_ =
    if Float.is_nan !arrival then arrival := Unix.gettimeofday ();
    let k = min (rows - (Serving.counts server).live) (n - !next) in
    let first = !next in
    next := first + k;
    List.init k (fun j ->
        let i = first + j in
        (prompts.(i), job ~scope:(scope i) ~tokens got.(i)))
  in
  Serving.serve server ~take;
  (Array.map (fun g -> List.rev !g) got, !arrival)

let report ~workload ~rows ~tokens server prompts checks =
  let before = Serving.counts server in
  let scope i =
    match workload with Random -> string_of_int i | Shared -> "system"
  in
  let got, arrival = serve server ~rows ~tokens ~scope prompts in
  let after = Serving.counts server in
  let times = Array.map (List.map snd) got in
  let last = Array.fold_left (List.fold_left Float.max) arrival times in
  let elapsed = last -. arrival in
  let out = Array.fold_left (fun n l -> n + List.length l) 0 times in
  let prompt = Array.fold_left (fun n p -> n + Array.length p) 0 prompts in
  let gaps =
    sorted
      (List.concat_map
         (fun l ->
           match l with
           | [] -> []
           | t :: rest ->
               fst
                 (List.fold_left
                    (fun (acc, prev) t -> ((t -. prev) :: acc, t))
                    ([], t) rest))
         (Array.to_list times))
  in
  let first =
    sorted
      (List.filter_map
         (function [] -> None | t :: _ -> Some (t -. arrival))
         (Array.to_list times))
  in
  Printf.printf
    "%s, %d rows: %d requests, %d prompt and %d output tokens in %.2f s\n"
    (workload_name workload) rows (Array.length prompts) prompt out elapsed;
  Printf.printf "  output %.1f tokens/s, total %.1f tokens/s\n"
    (float_of_int out /. elapsed)
    (float_of_int (prompt + out) /. elapsed);
  Printf.printf
    "  between tokens: median %.2f ms, P99 %.2f ms; first token: median %.3f s\n"
    (1e3 *. median gaps)
    (1e3 *. percentile 0.99 gaps)
    (median first);
  Printf.printf "  padding %d, joined %d, suspensions %d\n%!"
    (after.padding - before.padding)
    (after.joined - before.joined)
    (after.suspensions - before.suspensions);
  (* Each checked request alone, in a scope no other request has. *)
  let failures =
    List.filter_map
      (fun i ->
        let alone, _ =
          serve server ~rows ~tokens
            ~scope:(fun _ -> Printf.sprintf "alone %d" i)
            [| prompts.(i) |]
        in
        let alone = Array.of_list (List.map fst alone.(0)) in
        let served = Array.of_list (List.map fst got.(i)) in
        let n = Array.length alone in
        let rec differs j =
          if j = n || alone.(j).token <> served.(j).token then j
          else differs (j + 1)
        in
        let rec tie j =
          if
            j = n
            || alone.(j).best -. alone.(j).second <= tolerance alone.(j).best
          then j
          else tie (j + 1)
        in
        let d = differs 0 and q = tie 0 in
        if d < q then Some (i, d, alone.(d), served.(d)) else None)
      checks
  in
  (match failures with
  | [] ->
      Printf.printf "  %d requests decoded alone agree\n%!" (List.length checks)
  | l ->
      List.iter
        (fun (i, d, (a : Serving.choice), (s : Serving.choice)) ->
          Printf.printf
            "  request %d differs from its alone decode at token %d: alone %d \
             (logits %.4g, %.4g), served %d (%.4g, %.4g)\n"
            i d a.token a.best a.second s.token s.best s.second)
        l);
  failures = []

let () =
  let repo = ref default_repo and revision = ref default_revision in
  let devices = ref "cuda" and requests = ref 512 and tokens = ref 256 in
  let seed = ref 0
  and rows = ref "64,256"
  and workloads = ref "random,shared" in
  let memory = ref 12. and width = ref 2048 and checks = ref 16 in
  let dir = ref "" in
  Arg.parse
    [
      ( "--repo",
        Arg.Set_string repo,
        "The checkpoint (default openai/gpt-oss-20b)" );
      ( "--revision",
        Arg.Set_string revision,
        "Its revision in raven's cache (default the one bench_gpt_oss reads)" );
      ( "--devices",
        Arg.Set_string devices,
        "Devices, as Rig_gpus.open_all names them (default cuda)" );
      ("--requests", Arg.Set_int requests, "Requests a run (default 512)");
      ("--tokens", Arg.Set_int tokens, "Tokens each generates (default 256)");
      ("--seed", Arg.Set_int seed, "Seed of the prompts and checks (default 0)");
      ("--rows", Arg.Set_string rows, "Rows of each run (default 64,256)");
      ( "--workloads",
        Arg.Set_string workloads,
        "random, shared or both (default random,shared)" );
      ("--memory", Arg.Set_float memory, "GiB for the pools (default 12)");
      ("--width", Arg.Set_int width, "Columns of the tables (default 2048)");
      ("--checked", Arg.Set_int checks, "Requests decoded alone (default 16)");
      ( "--prompts",
        Arg.Set_string dir,
        "A directory to write each workload's prompts to (default none)" );
    ]
    (fun a -> raise (Arg.Bad ("unexpected argument " ^ a)))
    "serve_bench.exe [OPTION]…";
  let split s = List.map String.trim (String.split_on_char ',' s) in
  let workloads =
    List.map
      (function
        | "random" -> Random
        | "shared" -> Shared
        | w -> raise (Arg.Bad ("unknown workload " ^ w)))
      (split !workloads)
  in
  let cfg =
    Gpt_oss.config_of_json
      (Kaun_hf.load_config ~offline:true ~revision:!revision !repo)
  in
  if !dir <> "" then
    List.iter
      (fun w ->
        write_prompts !dir w
          (prompts ~seed:!seed ~requests:!requests ~vocab:cfg.vocab_size w))
      workloads;
  let weights =
    Kaun_hf.load_safetensors ~offline:true ~revision:!revision !repo
  in
  let (module D) =
    Nx.devices (Result.error_to_failure (Rig_gpus.open_all !devices))
  in
  let placement = Gpt_oss.expert_parallel D.v in
  let p = Gpt_oss.of_hf ~placement cfg Nx.bfloat16 weights in
  let placed = Gpt_oss.place_config D.on cfg in
  let run ~workload ~rows prompts checks =
    let server =
      Serving.make ~cut:placement ~at:D.on
        ~memory:(int_of_float (!memory *. 1073741824.))
        ~rows ~width:!width ~shapes:(shapes rows) placed p Nx.bfloat16
    in
    report ~workload ~rows ~tokens:!tokens server prompts checks
  in
  let ok =
    List.for_all Fun.id
      (List.concat_map
         (fun workload ->
           let prompts =
             prompts ~seed:!seed ~requests:!requests ~vocab:cfg.vocab_size
               workload
           in
           let checks = checked ~seed:!seed ~requests:!requests !checks in
           List.map
             (fun rows ->
               let rows = int_of_string rows in
               let ok = run ~workload ~rows prompts checks in
               (* The pools go before the next run makes its own. *)
               Gc.full_major ();
               Gc.full_major ();
               ok)
             (split !rows))
         workloads)
  in
  if not ok then exit 1
