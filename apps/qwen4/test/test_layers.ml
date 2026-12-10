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

let delta (l : _ Qwen4.layer) =
  match l.mixer with
  | Delta d -> d
  | Sparse _ -> invalid_arg "an attention layer"

let sparse (l : _ Qwen4.layer) =
  match l.mixer with
  | Sparse a -> a
  | Delta _ -> invalid_arg "a Gated DeltaNet layer"

let delta_state : _ Qwen4.State.layer -> _ = function
  | Delta s -> s
  | Sparse _ -> invalid_arg "an attention layer's state"

let sparse_state : _ Qwen4.State.layer -> _ = function
  | Sparse s -> s
  | Delta _ -> invalid_arg "a Gated DeltaNet layer's state"

(* The kind of each of prompt [p]'s layers, as the fixture records them. *)
let kinds fx p =
  let kind i =
    List.assoc_opt (Printf.sprintf "prompts.%s.layers.%d.kind" p i) fx.meta
  in
  let rec go i =
    match kind i with
    | Some "linear_attention" -> Config.Delta :: go (i + 1)
    | Some _ -> Sparse :: go (i + 1)
    | None -> []
  in
  go 0

(* The tokens each query reads, as [reads], [[| 1; seq; n |]], names them,
   against [want q], the recorded ones in ascending order. Compared at each
   query that keeps every group it sees closed, and at each whose own [scores],
   [[| 1; seq; columns |]], leave more than [margin] between the last group kept
   and the next. *)
let choices ~margin (cfg : Config.t) ~want scores reads =
  let n = Nx.dim 1 reads and w = Nx.dim 2 reads and c = Nx.dim 2 scores in
  let reads = Nx.to_array (Nx.reshape [| -1 |] reads)
  and scores = flat scores in
  let kept = cfg.budget / cfg.group in
  let clear q =
    let seen =
      List.init c (fun j -> scores.((q * c) + j))
      |> List.filter Float.is_finite
      |> List.sort (fun a b -> Float.compare b a)
    in
    match List.nth_opt seen kept with
    | None -> true
    | Some next -> List.nth seen (kept - 1) -. next > margin
  in
  let read q =
    List.init w (fun j -> Int64.to_int reads.((q * w) + j))
    |> List.filter (fun t -> t >= 0 && t <= q)
    |> List.sort compare
  in
  let compared = List.filter clear (List.init n Fun.id) in
  List.iter
    (fun q ->
      equal
        ~msg:(Printf.sprintf "tokens token %d reads" q)
        (list int)
        (Array.to_list (want q))
        (read q))
    compared;
  greater ~msg:"tokens whose choices are compared" int ~than:0
    (List.length compared)

(* The model over a prompt in one call from an empty state at [dt] made through
   [room], which [index] places, its attention layers' stores holding the room's
   [n] positions: the streams entering and leaving each layer, the n-gram
   layer's output and the state after them. *)
let forward (cfg : Config.t) dt (m : _ Qwen4.t) room ~n index tokens =
  cached cfg ~rope:(rope cfg) m (empty cfg dt room ~context:n) index tokens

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
  let passed =
    lazy
      (let cfg, m, room, index = whole () in
       ( cfg,
         m,
         room,
         index,
         forward cfg Nx.float32 m room ~n index (ids_tensor [| ids |]) ))
  in
  (* Every token's experts after the layer's mixer gave [mixed] for the streams
     [x]. *)
  let experts_after i (cfg, l, x) mixed =
    let _, inject = Residual.mix cfg l.Qwen4.mix_in x in
    let input, _ = Residual.mix cfg l.mix_ffn (Residual.add x ~inject mixed) in
    let chosen, _ = Experts.route cfg l.experts input in
    sets ~compared:(compared_at i) ~tokens:(Array.init n Fun.id) (experts_at i)
      chosen
  in
  let delta_layer i =
    test (Printf.sprintf "layer %d" i) (fun () ->
        let cfg, m, room, index, pass = Lazy.force passed in
        let l = List.nth m.layers i and x = pass.inputs.(i) in
        let empty = Delta_net.state cfg Nx.float32 room in
        let y, st =
          Qwen4.layer cfg ~rope:(rope cfg) ~select:false l (Delta empty) index x
        in
        let st = delta_state st in
        let want, tol = ruled_at i "stream" in
        within ~tol "stream" want (rows positions y);
        let want, tol = state_at i in
        within ~tol "state" (state cfg want) st.s.entries;
        within ~tol:against "convolution's inputs"
          (tail cfg (recorded_at i "conv_state"))
          st.tail.entries;
        (* The mixer's output and every token's experts, through the layer's
           parts. *)
        let input, _ = Residual.mix cfg l.mix_in x in
        let mixed, _ = Delta_net.apply cfg (delta l) empty index input in
        let want, tol = ruled_at i "mixer_output" in
        within ~tol "mixer output" want (rows positions mixed);
        experts_after i (cfg, l, x) mixed)
  in
  (* An attention layer over the streams the model gave it, from a state whose
     context holds more groups than the indexer keeps, so that the indexer
     writes its keys even where no token chooses. *)
  let sparse_layer i =
    test (Printf.sprintf "layer %d, attention" i) (fun () ->
        let cfg, m, room, index, pass = Lazy.force passed in
        let l = List.nth m.layers i and x = pass.inputs.(i) in
        let a = sparse l and rope = rope cfg in
        let select = Sparse_attention.selects cfg index in
        let context = max n (cfg.budget + cfg.group) in
        let empty = Sparse_attention.state cfg ~context Nx.float32 room in
        let y, st = Qwen4.layer cfg ~rope ~select l (Sparse empty) index x in
        let st = sparse_state st in
        let want, tol = ruled_at i "stream" in
        within ~tol "stream" want (rows positions y);
        let input, _ = Residual.mix cfg l.mix_in x in
        let mixed, _ =
          Sparse_attention.apply cfg ~rope ~select a empty index input
        in
        let want, tol = ruled_at i "mixer_output" in
        within ~tol "mixer output" want (rows positions mixed);
        let slots t =
          Nx.take ~axis:0
            (Nx.create Nx.int64
               [| Array.length positions |]
               (Array.map Int64.of_int positions))
            t
        in
        within ~tol:against "keys" (recorded_at i "keys") (slots st.kv.keys);
        within ~tol:against "values" (recorded_at i "values")
          (slots st.kv.values);
        let closed = n / cfg.group and unfinished = n mod cfg.group in
        within ~tol:against "group keys"
          (recorded_at i "group_keys")
          (Nx.slice [ R (0, closed) ] st.groups.entries);
        within ~tol:against "unfinished group's keys"
          (recorded_at i "tail_keys")
          (Nx.slice
             [ I 0; R (cfg.group - 1 - unfinished, cfg.group - 1) ]
             st.tail.entries);
        let scores, reads =
          Sparse_attention.chosen cfg ~rope a empty index input
        in
        Array.iteri
          (fun r q ->
            within ~tol:against
              (Printf.sprintf "scores of token %d" q)
              (recorded_at i (Printf.sprintf "scores.%d" r))
              (Nx.slice [ I 0; I q; R (0, (q + 1) / cfg.group) ] scores))
          positions;
        choices ~margin cfg
          ~want:(fun q ->
            ints fx (at (layer i (Printf.sprintf "selected.%d" q))))
          scores reads;
        experts_after i (cfg, l, x) mixed)
  in
  (* The logits of the tokens after [from] with the prompt in the calls of
     decode split [s], against transformers' in the same calls. *)
  let decode s =
    let split = at ("decode." ^ s ^ ".") in
    test ("in the calls of " ^ s) (fun () ->
        let cfg, m = Lazy.force loaded in
        let room = room ~lanes:1 n and rope = rope cfg in
        let call st index tokens =
          let pass = cached cfg ~rope m st index tokens in
          let last = pass.outputs.(Array.length pass.outputs - 1) in
          (Qwen4.logits cfg m last, pass.after)
        in
        let logits, _ =
          fed room call
            (empty cfg Nx.float32 room ~context:n)
            ids
            (ints fx (split ^ "calls"))
        in
        let from = Int64.to_int (Nx.item [] (int_tensor fx (split ^ "from"))) in
        let tol = tau +. number fx (split ^ "exact_max_abs_diff") in
        within ~tol "logits"
          (tensor fx (split ^ "logits"))
          (Nx.slice [ I 0; R (from, n) ] logits))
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
        let y, st =
          Qwen4.layer cfg ~rope:(rope cfg) ~select:false l (Delta empty) index x
        in
        let st = delta_state st in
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
        let cfg, _, _, _, pass = Lazy.force passed in
        let recorded = recorded_at cfg.ple_layer in
        within ~tol:against "output" (recorded "ple_output")
          (rows positions pass.ple);
        within ~tol:against "convolution's inputs"
          (lane (Nx.transpose (recorded "ple_conv_state")))
          pass.after.model.ple.entries);
    test "logits" (fun () ->
        let cfg, m, _, _, pass = Lazy.force passed in
        let last = pass.outputs.(Array.length pass.outputs - 1) in
        let hidden = Residual.input cfg m.mix_out last in
        let logits = Qwen4.logits cfg m last in
        let exact key =
          if has fx (at ("exact." ^ key)) then
            (tensor fx (at ("exact." ^ key)), tau)
          else
            ( tensor fx (at key),
              tau +. number fx (at ("exact." ^ key ^ "_max_abs_diff")) )
        in
        let want, tol = exact "hidden" in
        within ~tol "hidden" want (rows positions hidden);
        let want, tol =
          if has fx (at "exact.logits") then (tensor fx (at "exact.logits"), tau)
          else (tensor fx (at "logits"), against)
        in
        within ~tol "logits" want (rows positions logits);
        (* The next token at each token whose two best logits are further apart
           than twice the tolerance. *)
        let argmax =
          ints fx
            (at
               (if has fx (at "exact.logits_argmax") then "exact.logits_argmax"
                else "logits_argmax"))
        in
        let got = flat logits and vocab = cfg.vocab in
        let best t =
          let row = Array.sub got (t * vocab) vocab in
          let order = Array.init vocab Fun.id in
          Array.stable_sort (fun a b -> Float.compare row.(b) row.(a)) order;
          (order.(0), row.(order.(0)) -. row.(order.(1)))
        in
        let clear =
          List.filter (fun t -> snd (best t) > 2. *. tol) (List.init n Fun.id)
        in
        greater ~msg:"tokens whose next token is compared" int ~than:0
          (List.length clear);
        List.iter
          (fun t ->
            equal
              ~msg:(Printf.sprintf "next token after token %d" t)
              int argmax.(t)
              (fst (best t)))
          clear);
  ]
  @ List.concat
      (List.mapi
         (fun i kind ->
           match (i, kind) with
           | 0, _ -> []
           | _, Config.Delta -> [ delta_layer i ]
           | _, Sparse -> [ sparse_layer i ])
         (kinds fx p))
  @ List.filter_map
      (fun s ->
        if List.mem s [ "steps"; "two_calls" ] then Some (decode s) else None)
      (members fx (at "decode"))
  |> group p

(* Layer 0 at bfloat16 against transformers at bfloat16, on prompt [p]. *)
let bfloat16 ~margin fx name p =
  test "layer at bfloat16" (fun () ->
      let cfg, m = model Nx.bfloat16 name in
      let at s = Printf.sprintf "bfloat16.%s.%s" p s in
      let ids = ints fx (Printf.sprintf "prompts.%s.ids" p) in
      let n = Array.length ids in
      let differ = ints fx (at "layers.0.experts_differ_at") in
      let tol = 4. *. number fx (at "layers.0.all_steps_max_abs_diff") in
      let room = room ~lanes:1 n in
      let empty = Delta_net.state cfg Nx.bfloat16 room in
      let x = Qwen4.streams cfg m (ids_tensor [| ids |]) in
      let l = List.hd m.layers in
      let index = piece room 0 n in
      let y, _ =
        Qwen4.layer cfg ~rope:(rope cfg) ~select:false l (Delta empty) index x
      in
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

(* The output of [l]'s mixer for [input] from an empty state at [dt], whose
   attention stores hold [n] positions. *)
let mixer (cfg : Config.t) ~n dt room index (l : _ Qwen4.layer) input =
  match l.mixer with
  | Delta d ->
      fst (Delta_net.apply cfg d (Delta_net.state cfg dt room) index input)
  | Sparse a ->
      let select = Sparse_attention.selects cfg index in
      let st = Sparse_attention.state cfg ~context:n dt room in
      fst (Sparse_attention.apply cfg ~rope:(rope cfg) ~select a st index input)

(* One bfloat16 step at [v]: a value in [[2^(e-1), 2^e)] keeps 8 significant
   bits, so its neighbours lie [2^(e-8)] away. *)
let bfloat16_step v =
  if v = 0. then 0. else Float.ldexp 1. (snd (Float.frexp v) - 8)

(* Each element of [got] within [bound j w] of [want]'s element [j], [w]. *)
let near ~bound msg want got =
  let want = flat want and got = flat got in
  equal ~msg:(msg ^ ": values") int (Array.length want) (Array.length got);
  let past j = Float.abs (got.(j) -. want.(j)) > bound j want.(j) in
  let off = List.filter past (List.init (Array.length want) Fun.id) in
  let first =
    match off with
    | [] -> ""
    | j :: _ -> Printf.sprintf " (first %d: want %h, got %h)" j want.(j) got.(j)
  in
  equal ~msg:(msg ^ ": elements past their bound" ^ first) (list int) [] off

(* Attention layer [i] alone at bfloat16 on prompt [p], over the input
   transformers gave it, its stores holding more groups than its indexer keeps
   so that it writes them, against transformers: its output, its group keys, the
   recorded tokens' scores and the tokens each query reads ({!choices}).

   Each is held within four times the layer's own gap at bfloat16 and what
   another order of addition can move it by. The output and a group key are
   float32 sums rounded to bfloat16, which another order can move across a
   rounding: one bfloat16 step of the element for the output's rounding, two for
   a group key's, the mean's and the norm's. A score is, in float32, [sum_h relu
   (sum_j q_hj k_j) / sqrt ix_dim] over the indexer's queries [q] and the
   group's key [k], at bfloat16 values both implementations share. Summed in any
   order its rounding errors, ix_dim deep within a head, ix_heads deep across
   them and one in the division, keep it within [gamma_n * M] of the exact
   score, [n = ix_dim + ix_heads + 1], [gamma_n = n u / (1 - n u)], [u = 2^-24],
   and [M] the same sum of [|q_hj k_j|] (Sparse_attention.magnitudes), as relu
   moves no value apart (Higham 2002, 3.1). Two implementations then lie within
   [2 gamma_n M]. *)
let attention_alone ~margin fx loaded p i =
  test (Printf.sprintf "layer %d's attention alone at bfloat16" i) (fun () ->
      let cfg, (m : _ Qwen4.t) = Lazy.force loaded in
      let entry key = Printf.sprintf "bfloat16.%s.layers.%d.%s" p i key in
      let a = sparse (List.nth m.layers i) in
      let input = lane (tensor fx (entry "mixer_input")) in
      let n = Nx.dim 1 input and input = Nx.cast Nx.bfloat16 input in
      let gap = 4. *. number fx (entry "all_steps_max_abs_diff") in
      let steps k _ w = gap +. (k *. bfloat16_step (Float.abs w)) in
      let positions = ints fx (Printf.sprintf "bfloat16.%s.positions" p) in
      let room = room ~lanes:1 n in
      let index = piece room 0 n and rope = rope cfg in
      let select = Sparse_attention.selects cfg index in
      let context = max n (cfg.budget + cfg.group) in
      let st = Sparse_attention.state cfg ~context Nx.bfloat16 room in
      let y, after =
        Sparse_attention.apply cfg ~rope ~select a st index input
      in
      near ~bound:(steps 1.) "output"
        (tensor fx (entry "mixer_output"))
        (rows positions y);
      near ~bound:(steps 2.) "group keys"
        (tensor fx (entry "group_keys"))
        (Nx.slice [ R (0, n / cfg.group) ] after.groups.entries);
      let scores, reads = Sparse_attention.chosen cfg ~rope a st index input in
      let sums = Sparse_attention.magnitudes cfg ~rope a st index input in
      let nu =
        Float.ldexp (Float.of_int (cfg.ix_dim + cfg.ix_heads + 1)) (-24)
      in
      let gamma = nu /. (1. -. nu) in
      Array.iteri
        (fun r q ->
          let row t = Nx.slice [ I 0; I q; R (0, (q + 1) / cfg.group) ] t in
          let sums = flat (row sums) in
          near
            ~bound:(fun j _ -> gap +. (2. *. gamma *. sums.(j)))
            (Printf.sprintf "scores of token %d" q)
            (tensor fx (entry (Printf.sprintf "scores.%d" r)))
            (row scores))
        positions;
      choices ~margin cfg
        ~want:(fun q -> ints fx (entry (Printf.sprintf "selected.%d" q)))
        scores reads)

(* Layer [i] after layer 0 at bfloat16, the n-gram layer before it as the model
   places it, against transformers at bfloat16. The fixture records no gap of
   its own there, so the layer is held within layer 0's tolerance, at the tokens
   whose experts bfloat16 changes in no layer up to [i]. *)
let bfloat16_after ~margin fx loaded p i =
  test (Printf.sprintf "layer %d at bfloat16" i) (fun () ->
      let cfg, (m : _ Qwen4.t) = Lazy.force loaded in
      let at s = Printf.sprintf "bfloat16.%s.%s" p s in
      let layer j key = at (Printf.sprintf "layers.%d.%s" j key) in
      let ids = ints fx (Printf.sprintf "prompts.%s.ids" p) in
      let n = Array.length ids in
      let differ =
        Array.concat
          (List.init (i + 1) (fun j -> ints fx (layer j "experts_differ_at")))
      in
      let tol = 4. *. number fx (layer 0 "all_steps_max_abs_diff") in
      let room = room ~lanes:1 n in
      let index = piece room 0 n in
      let pass =
        forward cfg Nx.bfloat16 m room ~n index (ids_tensor [| ids |])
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
      within ~tol "stream" want (rows tokens pass.outputs.(i));
      (* Every token's experts, through the layer's parts. *)
      let l = List.nth m.layers i and x = pass.inputs.(i) in
      let input, inject = Residual.mix cfg l.mix_in x in
      let mixed = mixer cfg ~n Nx.bfloat16 room index l input in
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

(* Sparse_attention.apply's refusals, on the first attention layer. *)
let refusals loaded =
  let attention () =
    let cfg, (m : _ Qwen4.t) = Lazy.force loaded in
    let first (l : _ Qwen4.layer) =
      match l.mixer with Sparse a -> Some a | Delta _ -> None
    in
    (cfg, List.find_map first m.layers)
  in
  (* A call of [n] tokens from position 0, from stores of [context]
     positions. *)
  let call ~context ~select n () =
    let cfg, a = attention () in
    let room = room ~lanes:1 n in
    let st = Sparse_attention.state cfg ~context Nx.float32 room in
    let x = Nx.zeros Nx.float32 [| 1; n; cfg.dim |] in
    Sparse_attention.apply cfg ~rope:(rope cfg) ~select (Option.get a) st
      (piece room 0 n) x
    |> ignore
  in
  [
    test "select where the context holds the budget" (fun () ->
        let cfg, _ = attention () in
        raises_match
          (Exn.invalid_arg ~sub:"select where the state's context")
          (call ~context:cfg.budget ~select:true cfg.group));
    test "no select where a token sees past the budget" (fun () ->
        let cfg, _ = attention () in
        (* The last token sees one closed group more than the indexer keeps. *)
        let n = cfg.budget + cfg.group in
        raises_match
          (Exn.invalid_arg ~sub:"without select")
          (call ~context:n ~select:false n));
  ]

let checkpoint name =
  let fx = load name in
  let tau = tau fx and margin = number fx "margin" in
  let loaded = lazy (model Nx.float32 name) in
  let at_bfloat16 =
    match members fx "bfloat16" with
    | [] -> []
    | p :: _ ->
        let loaded = lazy (model Nx.bfloat16 name) in
        (* The layers in a chain are held within layer 0's gap, which bounds a
           port that sums in another order only where transformers' two paths
           differ. qwen4-dense-bf16 is the checkpoint the chain is for, and its
           gap must stay positive. qwen4-sparse-bf16's is 0, which bounds
           nothing: it has no chain, and its attention layers are held alone. *)
        let gap =
          number fx
            (Printf.sprintf "bfloat16.%s.layers.0.all_steps_max_abs_diff" p)
        in
        let chain =
          if name <> "qwen4-dense-bf16" then []
          else
            test "layer 0's gap at bfloat16" (fun () ->
                greater ~msg:"gap" float_exact ~than:0. gap)
            :: bfloat16 ~margin fx name p
            :: List.init
                 (List.length (kinds fx p) - 1)
                 (fun i -> bfloat16_after ~margin fx loaded p (i + 1))
        in
        chain
        @ List.concat
            (List.mapi
               (fun i kind ->
                 if kind = Config.Sparse then
                   [ attention_alone ~margin fx loaded p i ]
                 else [])
               (kinds fx p))
  in
  group name
    (List.map (prompt ~tau ~margin fx loaded) (prompts fx)
    @ at_bfloat16 @ refusals loaded)

let () =
  run "Layers against transformers"
    (List.map checkpoint
       [
         "qwen4-dense";
         "qwen4-dense-bf16";
         "qwen4-sparse";
         "qwen4-sparse-bf16";
         "qwen4-decay";
       ])
  |> exit
