(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Layer 0, a Gated DeltaNet layer, against the transformers implementation,
   eagerly on the host, on the four small checkpoints of random weights
   gen/reference.py wrote, one prompt in one call from an empty state. Layer 0
   reads the embedding's copies: the n-gram layer adds to the stream before
   layer 1.

   At float32 each piece is compared within the tolerance the generator states,
   four times the greatest distance of one token a call's logits from exact's
   (Fixture.tau). What the delta rule computes, Gated DeltaNet's output and
   state and the layer's stream, is compared with the exact recurrence where the
   fixture keeps its values (qwen4-decay, whose decays reach the published
   file's), the output and the stream within a quarter of transformers' own
   distance from exact, and elsewhere with transformers' values, within the
   tolerance and exact's distance from them. The router's choice is compared as
   a set at each token whose margin between the last expert kept and the next
   exceeds the fixture's margin.

   At bfloat16 (qwen4-dense-bf16) the layer is compared with transformers run at
   bfloat16 within four times the greatest distance of transformers' own one
   token a call from its one call there, at the tokens whose experts bfloat16
   does not change from float32's.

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

let prompt ~tau ~margin fx loaded p =
  let at = Printf.sprintf "prompts.%s.%s" p in
  let ids = ints fx (at "ids") and positions = ints fx (at "positions") in
  let n = Array.length ids in
  let recorded key = tensor fx (at ("layers.0." ^ key)) in
  let against = tau +. number fx (at "exact.max_abs_diff") in
  (* What the rule computes: exact's value where the fixture keeps it, else
     transformers'. transformers computes the rule in chunks, which puts its
     outputs some way from exact, and a port that reproduced the chunks would be
     as far. Against exact an output is held within a quarter of transformers'
     distance, which such a port fails. *)
  let ruled key =
    let exact = at ("exact.layers.0." ^ key) in
    if not (has fx exact) then (recorded key, against)
    else
      let exact = tensor fx exact in
      (exact, fst (worst (flat exact) (flat (recorded key))) /. 4.)
  in
  (* The state cannot be told apart so: on qwen4-decay transformers' is 6.8e-7
     from exact and the port's 4.8e-7. It is held within [tau]. *)
  let state_of () =
    let exact = at "exact.layers.0.state" in
    if has fx exact then (tensor fx exact, tau) else (recorded "state", against)
  in
  let margins = flat (recorded "router_margins") in
  let compared t = margins.(t) > margin in
  let experts = ints fx (at "layers.0.experts") in
  let setup () =
    let cfg, (m : _ Qwen4.t) = Lazy.force loaded in
    let x = Qwen4.streams cfg m (ids_tensor [| ids |]) in
    let room = room ~lanes:1 n in
    (cfg, List.hd m.layers, x, room, piece room 0 n)
  in
  group p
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
          within ~tol:tau "experts' injection"
            (recorded "experts_inject")
            inject;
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
    ]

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

let checkpoint name =
  let fx = load name in
  let tau = tau fx and margin = number fx "margin" in
  let loaded = lazy (model Nx.float32 name) in
  let at_bfloat16 =
    if has fx "bfloat16.long.positions" then [ bfloat16 ~margin fx name ]
    else []
  in
  group name
    (List.map (prompt ~tau ~margin fx loaded) (prompts fx) @ at_bfloat16)

let () =
  run "Layer 0 against transformers"
    (List.map checkpoint
       [ "qwen4-dense"; "qwen4-dense-bf16"; "qwen4-sparse"; "qwen4-decay" ])
  |> exit
