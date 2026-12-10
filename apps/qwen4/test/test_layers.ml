(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The Gated DeltaNet layers before the first attention layer, and the n-gram
   layer, against the transformers implementation, eagerly on the host, on the
   four small checkpoints of random weights gen/reference.py wrote, one prompt
   in one call from an empty state. Layer 0 reads the embedding's copies and is
   checked piece by piece; the n-gram layer adds to the stream before layer 1,
   and each later layer reads the streams the model computed before it.

   At float32 each piece is compared within the tolerance the generator states,
   four times the greatest distance of one token a call's logits from exact's
   (Fixture.tau). What the delta rule computes, Gated DeltaNet's output and
   state and the layer's stream, is compared with the exact recurrence where the
   fixture keeps its values (qwen4-decay, whose decays reach the published
   file's), the output and the stream within a quarter of transformers' own
   distance from exact, and elsewhere with transformers' values, within the
   tolerance and exact's distance from them. So is what follows the rule in the
   layers after it, the n-gram layer's output and the convolutions' inputs,
   whose exact values the fixture does not keep. The router's choice is compared
   as a set at each token whose margin between the last expert kept and the next
   exceeds the fixture's margin.

   At bfloat16 (qwen4-dense-bf16) layer 0 is compared with transformers run at
   bfloat16 within four times the greatest distance of transformers' own one
   token a call from its one call there, at the tokens whose experts bfloat16
   does not change from float32's. So are the later layers, the n-gram layer
   before layer 1, within layer 0's tolerance, at the tokens whose experts
   bfloat16 changes in no layer up to theirs: transformers' own distance there
   is 0.

   Gated DeltaNet's state is recorded in transformers' order of value heads and
   compared in the model's (Fixture.by_model_head). *)

open Windtrap
open Fixture

(* A recorded [[| p; … |]] as the one lane of a call, [[| 1; p; … |]]. *)
let lane t = Nx.unsqueeze ~axes:[ 0 ] t

(* The recorded state, [[| v_heads; k_dim; v_dim |]], in the model's layout. *)
let state (cfg : Config.t) s =
  let per = cfg.v_heads / cfg.k_heads in
  Nx.reshape
    [| 1; per; cfg.k_heads; cfg.k_dim; cfg.v_dim |]
    (by_model_head cfg ~axis:0 s)

(* The convolution's last [conv - 1] inputs, in order, [[| 1; conv - 1; channels
   |]], from transformers' last [conv] inputs [[| channels; conv |]]. *)
let tail (cfg : Config.t) conv_state =
  let keys = 2 * cfg.k_heads * cfg.k_dim in
  let channels = Nx.dim 0 conv_state in
  let qk = Nx.slice [ R (0, keys); A ] conv_state in
  let v =
    by_model_head cfg ~axis:0 (Nx.slice [ R (keys, channels); A ] conv_state)
  in
  let inputs = Nx.concatenate ~axis:0 [ qk; v ] in
  lane (Nx.transpose (Nx.slice [ A; R (1, cfg.conv) ] inputs))

(* Each token's experts as a sorted set, at the [tokens] [compared] accepts;
   [got] holds the rows of [tokens]. *)
let sets ~compared ~tokens want got =
  let k = Nx.dim (-1) got in
  let got = Array.map Int64.to_int (Nx.to_array (Nx.reshape [| -1 |] got)) in
  let set a i = List.sort compare (List.init k (fun j -> a.((i * k) + j))) in
  let checked = ref 0 in
  Array.iteri
    (fun i t ->
      if compared t then begin
        incr checked;
        equal
          ~msg:(Printf.sprintf "experts of token %d" t)
          (list int) (set want t) (set got i)
      end)
    tokens;
  greater ~msg:"tokens whose experts are compared" int ~than:0 !checked

(* Each token's weights by expert, [[| p * k |]]. *)
let by_expert ids weights =
  let k = Nx.dim (-1) ids in
  let ids = Array.map Int64.to_int (Nx.to_array (Nx.reshape [| -1 |] ids)) in
  let w = flat weights in
  let row i =
    List.sort compare
      (List.init k (fun j -> (ids.((i * k) + j), w.((i * k) + j))))
  in
  Array.concat
    (List.init
       (Array.length ids / k)
       (fun i -> Array.of_list (List.map snd (row i))))

let delta (l : _ Qwen4.layer) = match l.mixer with Qwen4.Delta d -> d

(* The layers of Gated DeltaNet before the first attention layer, as the fixture
   records the kinds of prompt [p]'s layers. *)
let deltas fx p =
  let kind i =
    List.assoc_opt (Printf.sprintf "prompts.%s.layers.%d.kind" p i) fx.meta
  in
  let rec count i =
    if kind i = Some "linear_attention" then count (i + 1) else i
  in
  count 0

(* The streams entering and leaving each layer for a prompt in one call from an
   empty state at [dt] made through [room], which [index] places: the n-gram
   layer adds to the streams before layer [ple_layer]. With them, the n-gram
   layer's output and state. *)
let forward (cfg : Config.t) dt (m : _ Qwen4.t) room index tokens =
  let ids, _ = Ngram.ids m.ngram (Ngram.state cfg room) index tokens in
  let rows = Ngram.rows m.ngram dt ids in
  let step (x, inputs, outputs, ple) l =
    let x, ple =
      if List.length inputs <> cfg.ple_layer then (x, ple)
      else
        let st = Ple.state cfg dt room in
        let y, st = Ple.apply cfg m.ple st index ~rows x in
        (Nx.add x y, Some (y, st))
    in
    let empty = Qwen4.State.Delta (Delta_net.state cfg dt room) in
    let y = fst (Qwen4.layer cfg l empty index x) in
    (y, x :: inputs, y :: outputs, ple)
  in
  let _, inputs, outputs, ple =
    List.fold_left step (Qwen4.streams cfg m tokens, [], [], None) m.layers
  in
  let order l = Array.of_list (List.rev l) in
  (order inputs, order outputs, Option.get ple)

let prompt ~tau ~margin fx loaded p =
  let at = Printf.sprintf "prompts.%s.%s" p in
  let ids = ints fx (at "ids") and positions = ints fx (at "positions") in
  let n = Array.length ids in
  let layer i key = Printf.sprintf "layers.%d.%s" i key in
  let recorded_at i key = tensor fx (at (layer i key)) in
  let recorded = recorded_at 0 in
  let against = tau +. number fx (at "exact.max_abs_diff") in
  (* What the rule computes: exact's value where the fixture keeps it, else
     transformers'. transformers computes the rule in chunks, which puts its
     outputs some way from exact, and a port that reproduced the chunks would be
     as far. Against exact an output is held within a quarter of transformers'
     distance, which such a port fails. *)
  let ruled_at i key =
    let exact = at ("exact." ^ layer i key) in
    if not (has fx exact) then (recorded_at i key, against)
    else
      let exact = tensor fx exact in
      (exact, fst (worst (flat exact) (flat (recorded_at i key))) /. 4.)
  in
  let ruled = ruled_at 0 in
  (* The state cannot be told apart so: on qwen4-decay transformers' is 6.8e-7
     from exact and the port's 4.8e-7. It is held within [tau]. *)
  let state_at i =
    let exact = at ("exact." ^ layer i "state") in
    if has fx exact then (tensor fx exact, tau)
    else (recorded_at i "state", against)
  in
  let state_of () = state_at 0 in
  let compared_at i =
    let margins = flat (recorded_at i "router_margins") in
    fun t -> margins.(t) > margin
  in
  let compared = compared_at 0 in
  let experts_at i = ints fx (at (layer i "experts")) in
  let experts = experts_at 0 in
  let setup () =
    let cfg, (m : _ Qwen4.t) = Lazy.force loaded in
    let x = Qwen4.streams cfg m (ids_tensor [| ids |]) in
    let room = room ~lanes:1 n in
    (cfg, List.hd m.layers, x, room, piece room 0 n)
  in
  let whole () =
    let cfg, (m : _ Qwen4.t) = Lazy.force loaded in
    let room = room ~lanes:1 n in
    (cfg, m, room, piece room 0 n)
  in
  [
    test "gated residuals" (fun () ->
        let cfg, l, x, _, _ = setup () in
        let input, inject = Residual.mix cfg l.mix_in x in
        within ~tol:tau "mixer input" (recorded "mixer_input")
          (rows positions input);
        within ~tol:tau "mixer injection" (recorded "mixer_inject")
          (rows positions inject);
        (* The recorded tokens alone, around the recorded blocks' outputs. *)
        let mid =
          Residual.add
            (lane (rows positions x))
            ~inject:(lane (recorded "mixer_inject"))
            (lane (recorded "mixer_output"))
        in
        let input, inject = Residual.mix cfg l.mix_ffn mid in
        within ~tol:tau "experts' input" (recorded "experts_input") input;
        within ~tol:tau "experts' injection" (recorded "experts_inject") inject;
        within ~tol:tau "stream" (recorded "stream")
          (Residual.add mid
             ~inject:(lane (recorded "experts_inject"))
             (lane (recorded "experts_output"))));
    test "Gated DeltaNet" (fun () ->
        let cfg, l, x, room, index = setup () in
        let input, _ = Residual.mix cfg l.mix_in x in
        let st = Delta_net.state cfg Nx.float32 room in
        let y, st = Delta_net.apply cfg (delta l) st index input in
        let want, tol = ruled "mixer_output" in
        within ~tol "mixer output" want (rows positions y);
        let want, tol = state_of () in
        within ~tol "state" (state cfg want) st.s.entries;
        within ~tol:tau "convolution's inputs"
          (tail cfg (recorded "conv_state"))
          st.tail.entries);
    test "experts" (fun () ->
        let cfg, l, _, _, _ = setup () in
        let input = lane (recorded "experts_input") in
        let ids, weights = Experts.route cfg l.experts input in
        sets ~compared ~tokens:positions experts ids;
        let want = recorded "expert_weights" in
        let want_ids =
          Nx.create Nx.int64 (Nx.shape want)
            (Array.concat
               (Array.to_list
                  (Array.map
                     (fun t ->
                       Array.map Int64.of_int
                         (Array.sub experts (t * cfg.routed) cfg.routed))
                     positions)))
        in
        let w = by_expert want_ids want and g = by_expert ids weights in
        within ~tol:tau "expert weights"
          (Nx.create Nx.float32 [| Array.length w |] w)
          (Nx.create Nx.float32 [| Array.length g |] g);
        within ~tol:tau "experts' output"
          (recorded "experts_output")
          (Experts.apply cfg l.experts input));
    test "layer" (fun () ->
        let cfg, l, x, room, index = setup () in
        let empty = Delta_net.state cfg Nx.float32 room in
        let y, Qwen4.State.Delta st =
          Qwen4.layer cfg l (Qwen4.State.Delta empty) index x
        in
        let want, tol = ruled "stream" in
        within ~tol "stream" want (rows positions y);
        let want, tol = state_of () in
        within ~tol "state" (state cfg want) st.s.entries;
        (* Every token's experts, through the layer's parts. *)
        let input, inject = Residual.mix cfg l.mix_in x in
        let mixed, _ = Delta_net.apply cfg (delta l) empty index input in
        let input, _ =
          Residual.mix cfg l.mix_ffn (Residual.add x ~inject mixed)
        in
        let ids, _ = Experts.route cfg l.experts input in
        sets ~compared ~tokens:(Array.init n Fun.id) experts ids);
    test "n-gram layer" (fun () ->
        let cfg, m, room, index = whole () in
        let _, _, (y, st) =
          forward cfg Nx.float32 m room index (ids_tensor [| ids |])
        in
        let recorded = recorded_at cfg.ple_layer in
        within ~tol:against "output" (recorded "ple_output") (rows positions y);
        within ~tol:against "convolution's inputs"
          (lane (Nx.transpose (recorded "ple_conv_state")))
          st.entries);
  ]
  @ List.init
      (deltas fx p - 1)
      (fun i ->
        let i = i + 1 in
        test (Printf.sprintf "layer %d" i) (fun () ->
            let cfg, m, room, index = whole () in
            let inputs, _, _ =
              forward cfg Nx.float32 m room index (ids_tensor [| ids |])
            in
            let l = List.nth m.layers i and x = inputs.(i) in
            let empty = Delta_net.state cfg Nx.float32 room in
            let y, Qwen4.State.Delta st =
              Qwen4.layer cfg l (Qwen4.State.Delta empty) index x
            in
            let want, tol = ruled_at i "stream" in
            within ~tol "stream" want (rows positions y);
            let want, tol = state_at i in
            within ~tol "state" (state cfg want) st.s.entries;
            within ~tol:against "convolution's inputs"
              (tail cfg (recorded_at i "conv_state"))
              st.tail.entries;
            (* The mixer's output and every token's experts, through the layer's
               parts. *)
            let input, inject = Residual.mix cfg l.mix_in x in
            let mixed, _ = Delta_net.apply cfg (delta l) empty index input in
            let want, tol = ruled_at i "mixer_output" in
            within ~tol "mixer output" want (rows positions mixed);
            let input, _ =
              Residual.mix cfg l.mix_ffn (Residual.add x ~inject mixed)
            in
            let chosen, _ = Experts.route cfg l.experts input in
            sets ~compared:(compared_at i) ~tokens:(Array.init n Fun.id)
              (experts_at i) chosen))
  |> group p

(* Layer 0 at bfloat16 against transformers at bfloat16. *)
let bfloat16 ~margin fx name =
  test "layer at bfloat16" (fun () ->
      let cfg, m = model Nx.bfloat16 name in
      let at = Printf.sprintf "bfloat16.long.%s" in
      let ids = ints fx "prompts.long.ids" in
      let n = Array.length ids in
      let differ = ints fx (at "layers.0.experts_differ_at") in
      let tol = 4. *. number fx (at "layers.0.all_steps_max_abs_diff") in
      let room = room ~lanes:1 n in
      let empty = Delta_net.state cfg Nx.bfloat16 room in
      let x = Qwen4.streams cfg m (ids_tensor [| ids |]) in
      let l = List.hd m.layers in
      let index = piece room 0 n in
      let y, _ = Qwen4.layer cfg l (Qwen4.State.Delta empty) index x in
      (* The recorded rows, [i], of the tokens [positions.(i)] kept. *)
      let positions = ints fx (at "positions") in
      let kept =
        List.filter
          (fun i -> not (Array.mem positions.(i) differ))
          (List.init (Array.length positions) Fun.id)
      in
      let tokens = Array.of_list (List.map (fun i -> positions.(i)) kept) in
      let want =
        rows (Array.of_list kept) (lane (tensor fx (at "layers.0.stream")))
      in
      within ~tol "stream" want (rows tokens y);
      (* Every token's experts, through the layer's parts. *)
      let input, inject = Residual.mix cfg l.mix_in x in
      let mixed, _ = Delta_net.apply cfg (delta l) empty index input in
      let input, _ =
        Residual.mix cfg l.mix_ffn (Residual.add x ~inject mixed)
      in
      let ids, _ = Experts.route cfg l.experts input in
      let margins = flat (tensor fx (at "layers.0.router_margins")) in
      sets
        ~compared:(fun t -> margins.(t) > margin && not (Array.mem t differ))
        ~tokens:(Array.init n Fun.id)
        (ints fx (at "layers.0.experts"))
        ids)

(* Layer [i] after layer 0 at bfloat16, the n-gram layer before it as the model
   places it, against transformers at bfloat16. The fixture records no gap of
   its own there, so the layer is held within layer 0's tolerance, at the tokens
   whose experts bfloat16 changes in no layer up to [i]. *)
let bfloat16_after ~margin fx loaded i =
  test (Printf.sprintf "layer %d at bfloat16" i) (fun () ->
      let cfg, (m : _ Qwen4.t) = Lazy.force loaded in
      let at = Printf.sprintf "bfloat16.long.%s" in
      let layer j key = at (Printf.sprintf "layers.%d.%s" j key) in
      let ids = ints fx "prompts.long.ids" in
      let n = Array.length ids in
      let differ =
        Array.concat
          (List.init (i + 1) (fun j -> ints fx (layer j "experts_differ_at")))
      in
      let tol = 4. *. number fx (layer 0 "all_steps_max_abs_diff") in
      let room = room ~lanes:1 n in
      let index = piece room 0 n in
      let inputs, outputs, _ =
        forward cfg Nx.bfloat16 m room index (ids_tensor [| ids |])
      in
      let positions = ints fx (at "positions") in
      let kept =
        List.filter
          (fun r -> not (Array.mem positions.(r) differ))
          (List.init (Array.length positions) Fun.id)
      in
      let tokens = Array.of_list (List.map (fun r -> positions.(r)) kept) in
      let want =
        rows (Array.of_list kept) (lane (tensor fx (layer i "stream")))
      in
      within ~tol "stream" want (rows tokens outputs.(i));
      (* Every token's experts, through the layer's parts. *)
      let l = List.nth m.layers i and x = inputs.(i) in
      let empty = Delta_net.state cfg Nx.bfloat16 room in
      let input, inject = Residual.mix cfg l.mix_in x in
      let mixed, _ = Delta_net.apply cfg (delta l) empty index input in
      let input, _ =
        Residual.mix cfg l.mix_ffn (Residual.add x ~inject mixed)
      in
      let chosen, _ = Experts.route cfg l.experts input in
      let margins = flat (tensor fx (layer i "router_margins")) in
      sets
        ~compared:(fun t -> margins.(t) > margin && not (Array.mem t differ))
        ~tokens:(Array.init n Fun.id)
        (ints fx (layer i "experts"))
        chosen)

let checkpoint name =
  let fx = load name in
  let tau = tau fx and margin = number fx "margin" in
  let loaded = lazy (model Nx.float32 name) in
  let at_bfloat16 =
    if not (has fx "bfloat16.long.positions") then []
    else
      let loaded = lazy (model Nx.bfloat16 name) in
      bfloat16 ~margin fx name
      :: List.init
           (deltas fx "long" - 1)
           (fun i -> bfloat16_after ~margin fx loaded (i + 1))
  in
  group name
    (List.map (prompt ~tau ~margin fx loaded) (prompts fx) @ at_bfloat16)

let () =
  run "Layers against transformers"
    (List.map checkpoint
       [ "qwen4-dense"; "qwen4-dense-bf16"; "qwen4-sparse"; "qwen4-decay" ])
  |> exit
