(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* GPT-2 124M training on a corpus streamed from disk.

   The corpus is a text file. brot tokenizes it with GPT-2's tokenizer once,
   into a token file beside it ([Corpus.write]), which later runs read. Each
   step reads the windows of [--seq-len] + 1 tokens at the run's next
   [--batch-size] positions ([Corpus.batch]), places them where the step
   computes, and runs the step. A run's data state is its position:
   [--checkpoint] saves it beside the parameters and the optimizer's state, and
   a run from that file reads the windows its predecessor would have read next.

   The loop orders its work so that the device does not wait for data. A
   compiled step returns once its work is submitted (the Compiled programs
   section of rune.mli), a place onto the device once its copy is, and the host
   waits only at a read. So the loop submits step s, and reads and places step s
   + 1's windows while the device runs it. It reads step s's loss last: that
   read waits for step s, which computes it. When that read returns, the next
   windows are ready: the device idles between steps only while step s + 1 is
   submitted, as it does on a batch that never leaves it. Reading the loss
   before the next windows would leave the device idle during every read of the
   file.

   The weights are GPT-2's from the Hugging Face Hub (cached after the first
   download), or those of [--model] in the shape of [--config] (default GPT-2
   124M's), at fp32. The loss is the mean cross-entropy over every position of
   the batch, and the optimizer plain SGD, lr 1e-4, no momentum. The LM head is
   tied to [wte], so the embedding's gradient accumulates from both of its uses.

   The whole step (forward, backward, update) compiles as one [Rune.jit]
   program. It is given the windows, the dropout key and the training state (the
   parameters, the optimizer's step counter, and under float16 the loss scale),
   donated, and returns the loss beside the updated state, so a step frees the
   previous generation's storage. The loss of step s is computed before update
   s.

   [--devices] runs the same step data-parallel, with the windows split on axis
   0 across the devices: the parameters lie whole on each device, and the
   gradients of the mean loss sum across the devices by construction, with the
   same numbers as the single-device step up to fp32 reduction order.

   [--dropout RATE] (default 0) enables the GPT-2 dropout sites in
   [Gpt2.hidden]. The per-step mask key is an argument of the compiled step
   (keys must be inputs, never captures), derived from [--seed] and the step
   number, so a run is reproducible from its seed alone. The windows' order is
   drawn from another key of the seed.

   Each step prints its loss, and the run ends with the mean time of the steps
   after the first [warmup], which compile. [--resident] runs every step on the
   first step's windows, placed once: the same steps with no reads, which a
   streamed run's step time is compared against. [--profile] also prints how
   long each device ran no work during those steps, from the times its driver
   gives its work ([Rig.Profile]). [--loss-first] reads each step's loss before
   the next step's windows, the order that leaves the device idle during the
   reads, so that a profile shows what it costs. *)

open Kaun

let gpt2_124m : Gpt2.config =
  {
    vocab_size = 50257;
    n_positions = 1024;
    n_embd = 768;
    n_layer = 12;
    n_head = 12;
    n_inner = 3072;
    layer_norm_eps = 1e-5;
  }

let lr = 1e-4

(* Steps left out of the mean step time: the first compiles. *)
let warmup = 5

(* Shortest round-trip decimal representation, as Python's repr. *)
let repr_float x =
  let rec go p =
    let s = Printf.sprintf "%.*g" p x in
    if p >= 17 || float_of_string s = x then s else go (p + 1)
  in
  go 1

(* Loss *)

(* [cross_entropy ?dropout params windows] is the mean cross-entropy of the [[|
   batch; seq + 1 |]] windows: inputs are columns 0..seq-1 and targets columns
   1..seq. [?dropout] threads the rate and the step's mask key to
   [Gpt2.hidden]. *)
let cross_entropy (cfg : Gpt2.config) ?dropout params windows =
  let b = Nx.dim 0 windows and s = Nx.dim 1 windows - 1 in
  let ids = Nx.cast Nx.int64 windows in
  let inputs = Nx.slice [ A; R (0, s) ] ids in
  let targets = Nx.reshape [| b * s |] (Nx.slice [ A; R (1, s + 1) ] ids) in
  let logits =
    Gpt2.logits cfg params (Gpt2.hidden cfg ?dropout params inputs)
  in
  let logits = Nx.reshape [| b * s; cfg.vocab_size |] logits in
  Loss.softmax_cross_entropy_sparse logits targets

let loss_fn cfg windows ?dropout params =
  cross_entropy cfg ?dropout params windows

(* Mixed-precision loss ([--compute-dtype bfloat16] or [float16]): the cast
   sandwich. [Nx.Ptree.cast (module Gpt2.Params) dt] casts the float32 master
   weights to the compute dtype at the top of the objective, and the loss
   upcasts the logits inside itself, so the objective's reductions run at full
   precision. The cast VJP returns cotangents at the pre-cast dtype, so the
   gradients, the parameters and the optimizer step stay float32 whatever the
   compute dtype. The float32 path uses the cast-free [loss_fn] above.

   The weight casts recompute every step inside the jitted graph: on CUDA they
   neither block fusion nor tensor-core matching (the bfloat16 step's matmul
   kernels lower to mma.sync bf16 instructions with float32 accumulators —
   DEBUG=4 shows them), so the bf16 weights are never materialized as a second
   tree. *)
let loss_fn_half compute cfg windows ?dropout params =
  let params = Nx.Ptree.cast (module Gpt2.Params) compute params in
  Nx.cast Nx.float32 (cross_entropy cfg ?dropout params windows)

(* Steps *)

(* [sgd gpt2_tree step ~params ~grads] is plain SGD, momentum 0, at the counter
   [step]: the update is exactly [w - lr * g], and the new parameters and
   counter. The step reads no velocity, so the state is made afresh around the
   threaded counter, which a schedule reads and which keys the rounding of
   half-precision parameters: a counter made afresh would repeat its draws.
   Threading the whole state would keep its velocity, a copy of the gradient,
   alive between steps. *)
let sgd gpt2_tree step ~params ~grads =
  let st = { (Vega.sgd_init gpt2_tree params) with step } in
  let params, st =
    Vega.sgd_step gpt2_tree ~lr:(Vega.rate lr) st ~params ~grads
  in
  (params, st.step)

(* A step returns the pre-update loss and the updated parameters and counter. *)
let train_step gpt2_tree objective (params, step) =
  let loss, grads = Rune.value_and_grad gpt2_tree objective params in
  (loss, sgd gpt2_tree step ~params ~grads)

(* The step's dropout key is an optional argument: [Some key] when [--dropout]
   is positive, [None] otherwise. [None] holds no tensor, so dropout-free runs
   trace the dropout-free graph. *)
let key () = Nx.Ptree.option Nx.Rng.ptree

(* Float16 compute needs loss scaling: float16 gradients underflow below 2^-24.
   The scale state is donated to and returned by the jitted step as tensor
   leaves, so the dynamic scale really updates across compiled calls. Overflowed
   steps keep the previous parameters and counter. *)

type 'd scaled = {
  params : 'd Gpt2.t;
  step : 'd Nx.int32_t;
  ls : 'd Vega.Loss_scale.t;
}

let scaled gpt2_tree =
  Nx.Ptree.(
    record (fun r ->
        let params = part r "params" gpt2_tree (fun t -> t.params) in
        let step = part r "step" tensor (fun t -> t.step) in
        let ls = part r "ls" (v Vega.Loss_scale.walk) (fun t -> t.ls) in
        { params; step; ls }))

let train_step_scaled gpt2_tree objective { params; step; ls } =
  (* The scale enters as the backward seed: the pullback of the scale cotangent
     is exactly [grad (fun p -> Loss_scale.scale ls (objective p))] — every
     float16 cotangent downstream carries the scale, which is the underflow
     protection — but the loss comes back unscaled for reporting. (It also
     sidesteps a tolk CUDA codegen bug, 2026-07: with the loss-multiply form,
     one backward kernel of this model renders a whole-vocab-axis vectorized
     store, [make_float50257], which NVRTC rejects.) *)
  let loss, pullback = Rune.vjp gpt2_tree Nx.Ptree.tensor objective params in
  let grads = pullback ls.Vega.Loss_scale.scale in
  let state = Nx.Ptree.(pair gpt2_tree tensor) in
  let (params, step), ls =
    Vega.Loss_scale.step gpt2_tree state ls ~grads
      (fun grads -> sgd gpt2_tree step ~params ~grads)
      (params, step)
  in
  (loss, { params; step; ls })

(* (As of 2026-07, [--dropout] with [--devices] did not compile: tolk's CPU
   renderer miscompiled one kernel of the data-parallel dropout backward,
   storing a 3-wide vector through a scalar float pointer. Not rechecked
   since.) *)

(* Options *)

let device = ref "CPU"
let devices = ref ""
let compute_dtype = ref "float32"
let steps = ref 20
let batch_size = ref 4
let seq_len = ref 64
let dropout = ref 0.0
let seed = ref 0
let corpus = ref ""
let tokens = ref ""
let tokenizer = ref ""
let model = ref ""
let config = ref ""
let checkpoint = ref ""
let resident = ref false
let profile = ref false
let loss_first = ref false

let options =
  [
    ( "--device",
      Arg.Set_string device,
      "Device to jit for (CPU, METAL or CUDA:i)" );
    ( "--devices",
      Arg.Set_string devices,
      "Data-parallel device list, comma-separated (CPU:1,CPU:2 or \
       CUDA:0,CUDA:1)" );
    ( "--compute-dtype",
      Arg.Set_string compute_dtype,
      "Forward/backward dtype: float32 (default), bfloat16 or float16. \
       Parameters, gradients and the optimizer step stay float32 (master \
       weights); float16 adds dynamic loss scaling" );
    ("--steps", Arg.Set_int steps, "Number of training steps (default 20)");
    ("--batch-size", Arg.Set_int batch_size, "Windows a step (default 4)");
    ("--seq-len", Arg.Set_int seq_len, "Positions a window (default 64)");
    ( "--dropout",
      Arg.Set_float dropout,
      "Dropout rate at the GPT-2 sites (default 0)" );
    ( "--seed",
      Arg.Set_int seed,
      "Root PRNG seed of the windows' order and the dropout keys (default 0)" );
    ("--corpus", Arg.Set_string corpus, "Text file to train on (required)");
    ( "--tokens",
      Arg.Set_string tokens,
      "Token file, written from the corpus if absent (default: the corpus path \
       with .gpt2.npy appended)" );
    ( "--tokenizer",
      Arg.Set_string tokenizer,
      "GPT-2 tokenizer.json (default: from the Hugging Face Hub)" );
    ( "--model",
      Arg.Set_string model,
      "Initial safetensors (default: from the Hugging Face Hub)" );
    ( "--config",
      Arg.Set_string config,
      "config.json of --model (default: GPT-2 124M's)" );
    ( "--checkpoint",
      Arg.Set_string checkpoint,
      "Resume from this file if it exists; save the state there at the end" );
    ( "--resident",
      Arg.Set resident,
      "Run every step on the first step's windows, placed once" );
    ( "--profile",
      Arg.Set profile,
      "Print each device's idle time during the timed steps" );
    ( "--loss-first",
      Arg.Set loss_first,
      "Read each step's loss before the next step's windows" );
  ]

let usage =
  "train --corpus F [--device DEV] [--devices TUPLE] [--steps N] [--batch-size \
   N] [--seq-len N] [--dropout R] [--seed N] [--tokens F] [--tokenizer F] \
   [--model F] [--config F] [--checkpoint F] [--resident] [--profile] \
   [--loss-first]"

(* The corpus's token file, written on the first run. *)
let token_file () =
  let path = if !tokens = "" then !corpus ^ ".gpt2.npy" else !tokens in
  if not (Sys.file_exists path) then begin
    let file =
      if !tokenizer <> "" then !tokenizer
      else Kaun_hf.download_file ~file:"tokenizer.json" "gpt2"
    in
    let tok =
      Result.fold ~ok:Fun.id ~error:failwith (Brot_unix.from_file file)
    in
    let t0 = Unix.gettimeofday () in
    Corpus.write tok !corpus path;
    Printf.printf "tokenized %s in %.2f s\n%!" !corpus
      (Unix.gettimeofday () -. t0)
  end;
  path

(* The model's shape and weights, at fp32. *)
let model_at placement =
  if !model = "" then Gpt2.from_pretrained ~placement Nx.float32
  else
    let cfg =
      if !config = "" then gpt2_124m
      else
        let json = In_channel.with_open_bin !config In_channel.input_all in
        Gpt2.config_of_json
          (Result.fold ~ok:Fun.id ~error:failwith
             (Jsont_bytesrw.decode_string Jsont.json json))
    in
    (cfg, Gpt2.from_file ~placement cfg Nx.float32 !model)

(* [idle ~from events] is, for each device that started work at or after [from]
   in [events], its name and the time in nanoseconds between the start of the
   first such work and the end of the last during which it ran none. *)
let idle ~from events =
  let work =
    List.filter_map
      (function
        | Rig.Profile.Work { device; start; stop; _ } when start >= from ->
            Some (Rig.name device, (start, stop))
        | _ -> None)
      events
  in
  let rec gaps reach sum = function
    | [] -> sum
    | (start, stop) :: rest ->
        if start > reach then gaps stop (sum + start - reach) rest
        else gaps (max reach stop) sum rest
  in
  List.sort_uniq compare (List.map fst work)
  |> List.map (fun name ->
      let own (n, span) = if n = name then Some span else None in
      match List.sort compare (List.filter_map own work) with
      | [] -> (name, 0)
      | (_, stop) :: rest -> (name, gaps stop 0 rest))

(* Training *)

let train (type d) ~(params_at : d Nx.Placement.t)
    ~(batch_at : d Nx.Placement.t) path =
  let gpt2_tree = Nx.Ptree.instantiate (module Gpt2.Params) in
  let key = key () in
  let size = !batch_size and seq = !seq_len in
  let n = Corpus.windows path ~seq in
  if n < 1 then failwith (path ^ ": fewer tokens than a window");
  let keys = Nx.Rng.split (Nx.Rng.key !seed) in
  let rate = !dropout in
  if rate < 0.0 || rate >= 1.0 then failwith "--dropout must be in [0, 1)";
  (* The per-step mask key enters the jitted step as an input leaf, never a
     capture, whole on each device. *)
  let key_at i =
    if rate = 0.0 then None
    else
      Some
        (Nx.Rng.place
           Nx.Placement.(closed (uncut params_at))
           (Nx.Rng.fold_in keys.(1) i))
  in
  let cfg, params =
    let placement _ ~axis:_ = params_at in
    model_at placement
  in
  let objective =
    match !compute_dtype with
    | "float32" -> loss_fn cfg
    | "bfloat16" -> loss_fn_half Nx.bfloat16 cfg
    | "float16" -> loss_fn_half Nx.float16 cfg
    | d ->
        failwith
          ("--compute-dtype must be float32, bfloat16 or float16, got " ^ d)
  in
  let obj key windows params =
    objective windows ?dropout:(Option.map (fun k -> (rate, k)) key) params
  in
  let every = Nx.Placement.(on (devices params_at)) in
  let count = Nx.scalar_at every Nx.int32 0l in
  (* [loop s state step] runs the steps from the checkpoint's state and
     position, or from [state] at position 0, and saves the state and the
     position it ends at to the checkpoint. *)
  let loop : type s.
      (s, d) Nx.Ptree.t ->
      s ->
      (d Nx.int32_t -> d Nx.Rng.key option -> s -> d Nx.float32_t * s) ->
      unit =
   fun s state step ->
    let ck = Nx.Ptree.(pair s tensor) in
    let like = (state, Nx.scalar_at every Nx.int64 0L) in
    let state, position =
      if !checkpoint <> "" && Sys.file_exists !checkpoint then
        Nx_io.Archive.to_value ck ~like
          (Nx_io_unix.load !checkpoint Nx_io.Safetensors.decode
          |> Result.error_to_failure)
      else like
    in
    let position = Int64.to_int (Nx.item [] position) in
    let read p =
      Nx.place batch_at (Corpus.batch keys.(0) path ~n ~seq ~size p)
    in
    let fixed = if !resident then Some (read position) else None in
    let windows p = match fixed with Some w -> w | None -> read p in
    let report i loss =
      Printf.printf "step %4d  loss %s\n%!" i (repr_float (Nx.item [] loss))
    in
    (* The steps after the first [warmup] are timed from the submit of the first
       of them to the read of the last loss. *)
    let timed = (position / size) + warmup + 1 in
    let start = ref 0.0 and stop = ref 0.0 and from = ref 0 in
    (* [go state p w k] submits step [i] on its windows [w], reads the next
       step's while the device runs it, and only then reads step [i]'s loss;
       with [--loss-first], the loss and then the next windows. *)
    let rec go state p w k =
      let i = (p / size) + 1 in
      if i = timed then begin
        start := Unix.gettimeofday ();
        from := Rig.Profile.now ()
      end;
      let loss, state = step w (key_at i) (Nx.Ptree.donate s state) in
      if !loss_first then report i loss;
      let next = if k + 1 < !steps then Some (windows (p + size)) else None in
      if not !loss_first then report i loss;
      match next with
      | Some w -> go state (p + size) w (k + 1)
      | None -> (state, p + size)
    in
    let run () =
      let r =
        if !steps < 1 then (state, position)
        else go state position (windows position) 0
      in
      stop := Unix.gettimeofday ();
      r
    in
    let (state, position), events =
      if !profile then Rig.Profile.take run else (run (), [])
    in
    let timed_steps = float (!steps - warmup) in
    if !steps > warmup then begin
      Printf.printf "mean step after the first %d: %.2f ms\n%!" warmup
        ((!stop -. !start) *. 1e3 /. timed_steps);
      List.iter
        (fun (name, ns) ->
          Printf.printf "%s idle %.3f ms a step\n%!" name
            (float ns /. 1e6 /. timed_steps))
        (idle ~from:!from events)
    end;
    if !checkpoint <> "" then begin
      let position = Nx.scalar_at every Nx.int64 (Int64.of_int position) in
      Nx_io_unix.save !checkpoint
        (Nx_io.Safetensors.encode (Nx_io.Archive.of_value ck (state, position)))
      |> Result.error_to_failure;
      Printf.printf "wrote %s\n%!" !checkpoint
    end
  in
  if !compute_dtype = "float16" then
    let s = scaled gpt2_tree in
    let ls = Vega.Loss_scale.dynamic Nx.Placement.(closed (uncut params_at)) in
    loop s
      { params; step = count; ls }
      (Rune.jit
         Nx.Ptree.(tensor @-> key @-> s @-> returns (pair tensor s))
         (fun windows key st ->
           train_step_scaled gpt2_tree (obj key windows) st))
  else
    let s = Nx.Ptree.(pair gpt2_tree tensor) in
    loop s (params, count)
      (Rune.jit
         Nx.Ptree.(tensor @-> key @-> s @-> returns (pair tensor s))
         (fun windows key st -> train_step gpt2_tree (obj key windows) st))

let () =
  Arg.parse options
    (fun a -> raise (Arg.Bad ("unexpected argument " ^ a)))
    usage;
  if !corpus = "" && !tokens = "" then begin
    Arg.usage options usage;
    exit 2
  end;
  let path = token_file () in
  let open_all names = Result.error_to_failure (Rig_gpus.open_all names) in
  if !devices = "" then
    let module D = (val Nx.devices (open_all !device)) in
    train ~params_at:D.on ~batch_at:D.on path
  else begin
    if !compute_dtype = "float16" then
      failwith "--compute-dtype float16 does not support --devices";
    (* The windows are split on axis 0; the parameters lie whole on each
       device. *)
    let module D = (val Nx.devices (open_all !devices)) in
    train ~params_at:D.on ~batch_at:(D.split ~axis:0) path
  end
