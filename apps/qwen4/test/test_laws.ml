(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The laws of a Gated DeltaNet layer (layer 0 of the small checkpoints),
   against its own computation of a prompt in one call from an empty state,
   within the tolerance each fixture states (Fixture.tau):

   - the prompt in several calls gives the same outputs and state: in the calls
   the fixture's decode splits record (a prefix then steps, one token a call,
   and calls of 63, 64 and 65 tokens, which end before, at and after a block of
   the delta rule), and in drawn calls; - a lane of the fixture's batch, padded
   on the left, gives the outputs and state of the lane alone; - a prompt at
   position 0 after another, through the other's state, gives bit for bit the
   outputs and state of an empty state; - compiled, the layer gives the eager
   outputs and state, for the prompt in one call and a step after it. *)

open Windtrap
open Fixture

type layer = {
  cfg : Config.t;
  model : (Nx.host Nx.float32_t, Nx.host) Qwen4.t;
  l : (Nx.host Nx.float32_t, Nx.host) Qwen4.layer;
}

let layer name =
  lazy
    (let cfg, model = model Nx.float32 name in
     { cfg; model; l = List.hd model.layers })

let empty { cfg; _ } room =
  Qwen4.State.Delta (Delta_net.state cfg Nx.float32 room)

let parts (Qwen4.State.Delta st) = (st.Delta_net.s.entries, st.tail.entries)

(* The prompt [ids] in one call from an empty state. *)
let one_call t ids =
  let n = Array.length ids in
  let room = room ~lanes:1 n in
  Qwen4.layer t.cfg t.l (empty t room) (piece room 0 n)
    (Qwen4.streams t.cfg t.model (ids_tensor [| ids |]))

let agree ~tol (y, st) (y', st') =
  let s, ring = parts st and s', ring' = parts st' in
  within ~tol "outputs" y y';
  within ~tol "state" s s';
  within ~tol "convolution's inputs" ring ring'

(* The calls that feed a prompt of [n] tokens: [sizes] in order, the last cut to
   what is left, then what is left in one call. *)
let calls n sizes =
  let rec go left = function
    | _ when left = 0 -> []
    | [] -> [ left ]
    | k :: rest -> min k left :: go (left - min k left) rest
  in
  Array.of_list (go n sizes)

let pp_case ppf (prompt, _, calls) =
  Format.fprintf ppf "%s in calls of %s" prompt
    (String.concat ", " (Array.to_list (Array.map string_of_int calls)))

(* The fixture's prompts in the calls of its decode splits, then in drawn calls,
   one token often. *)
let splits ~tol t fx =
  let prompts =
    List.map (fun p -> (p, ints fx ("prompts." ^ p ^ ".ids"))) (prompts fx)
  in
  let recorded =
    List.concat_map
      (fun (p, ids) ->
        let decode = "prompts." ^ p ^ ".decode" in
        List.map
          (fun s -> (p, ids, ints fx (decode ^ "." ^ s ^ ".calls")))
          (members fx decode))
      prompts
  in
  let size = Gen.frequency [ (1, Gen.constant 1); (3, Gen.int_range 1 80) ] in
  let gen =
    Gen.with_pp pp_case
      (Gen.bind (Gen.of_list prompts) (fun (p, ids) ->
           Gen.map
             (fun sizes -> (p, ids, calls (Array.length ids) sizes))
             (Gen.list ~size:(Gen.int_range 0 12) size)))
  in
  prop "a prompt in pieces is the prompt in one call" ~examples:recorded gen
    (fun (_, ids, calls) ->
      let after_first = Array.sub calls 1 (Array.length calls - 1) in
      cover "a call of one token" (Array.mem 1 calls);
      cover "a call of more than 64 tokens"
        (Array.exists (fun k -> k > 64) calls);
      cover "a call of several tokens after another"
        (Array.exists (fun k -> k > 1) after_first);
      let t = Lazy.force t in
      let n = Array.length ids in
      let x = Qwen4.streams t.cfg t.model (ids_tensor [| ids |]) in
      let room = room ~lanes:1 n in
      let step (start, ys, st) k =
        let index = piece room start k in
        let y, st =
          Qwen4.layer t.cfg t.l st index
            (Nx.slice [ A; R (start, start + k) ] x)
        in
        (start + k, y :: ys, st)
      in
      let _, ys, st = Array.fold_left step (0, [], empty t room) calls in
      agree ~tol (one_call t ids) (Nx.concatenate ~axis:1 (List.rev ys), st))

let batch ~tol t fx =
  test "a padded lane is the lane alone" (fun () ->
      let t = Lazy.force t in
      let lanes =
        List.map
          (fun p -> ints fx ("prompts." ^ p ^ ".ids"))
          (String.split_on_char ',' (meta fx "batch.prompts"))
      in
      let width = List.fold_left (fun m l -> max m (Array.length l)) 0 lanes in
      let lens = Array.of_list (List.map Array.length lanes) in
      let x = Qwen4.streams t.cfg t.model (int_tensor fx "batch.ids") in
      let room = room ~lanes:(Array.length lens) width in
      let y, st =
        Qwen4.layer t.cfg t.l (empty t room) (padded room ~width lens) x
      in
      let s, ring = parts st in
      List.iteri
        (fun i ids ->
          let pad = width - Array.length ids in
          let y', st' = one_call t ids in
          let s', ring' = parts st' in
          let lane x = Nx.slice [ R (i, i + 1) ] x in
          within ~tol
            (Printf.sprintf "lane %d's outputs" i)
            y'
            (Nx.slice [ R (i, i + 1); R (pad, width) ] y);
          within ~tol (Printf.sprintf "lane %d's state" i) s' (lane s);
          within ~tol
            (Printf.sprintf "lane %d's convolution's inputs" i)
            ring' (lane ring))
        lanes)

let restart fx t =
  test "a restart at position 0 is an empty state" (fun () ->
      let t = Lazy.force t in
      let prompt key =
        ints fx ("prompts." ^ meta fx ("restart." ^ key) ^ ".ids")
      in
      let first = prompt "first" and second = prompt "second" in
      let n = Array.length second in
      let room = room ~lanes:1 (max n (Array.length first)) in
      let stream ids = Qwen4.streams t.cfg t.model (ids_tensor [| ids |]) in
      let _, st =
        Qwen4.layer t.cfg t.l (empty t room)
          (piece room 0 (Array.length first))
          (stream first)
      in
      let y, st = Qwen4.layer t.cfg t.l st (piece room 0 n) (stream second) in
      let y', st' = one_call t second in
      let s, ring = parts st and s', ring' = parts st' in
      same "outputs" y' y;
      same "state" s' s;
      same "convolution's inputs" ring' ring)

let compiled ~tol t fx =
  test "compiled is eager" (fun () ->
      let t = Lazy.force t in
      let ids = ints fx "prompts.long.ids" in
      let n = Array.length ids in
      let f =
        Rune.jit
          Nx.Ptree.(
            let state = instantiate (module Qwen4.State.Layer) in
            instantiate (module Qwen4.Layer)
            @-> state @-> v Kaun.Cache_index.walk @-> tensor
            @-> returns (pair tensor state))
          (Qwen4.layer t.cfg)
      in
      let x = Qwen4.streams t.cfg t.model (ids_tensor [| ids |]) in
      let prompt = Nx.slice [ A; R (0, n - 1) ] x
      and last = Nx.slice [ A; R (n - 1, n) ] x in
      let room = room ~lanes:1 n in
      let index = piece room 0 (n - 1) and step = piece room (n - 1) 1 in
      let eager = Qwen4.layer t.cfg t.l (empty t room) index prompt in
      let jitted = f t.l (empty t room) index prompt in
      agree ~tol eager jitted;
      agree ~tol
        (Qwen4.layer t.cfg t.l (snd eager) step last)
        (f t.l (snd jitted) step last))

let checkpoint name =
  let fx = load name in
  let tol = tau fx and t = layer name in
  let has key = List.mem_assoc key fx.meta in
  group name
    (List.concat
       [
         [ splits ~tol t fx ];
         (if has "batch.prompts" then [ batch ~tol t fx ] else []);
         (if has "restart.first" then [ restart fx t ] else []);
         (if name = "qwen4-decay" then [ compiled ~tol t fx ] else []);
       ])

let () =
  run "Gated DeltaNet layer laws"
    (List.map checkpoint
       [ "qwen4-dense"; "qwen4-dense-bf16"; "qwen4-sparse"; "qwen4-decay" ])
  |> exit
