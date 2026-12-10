(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* What GPT-2's walk visits: its leaf paths and reports, which name its tensors
   in a saved file. *)

open Windtrap

let cfg : Gpt2.config =
  {
    vocab_size = 11;
    n_positions = 8;
    n_embd = 4;
    n_layer = 2;
    n_head = 2;
    n_inner = 16;
    layer_norm_eps = 1e-5;
  }

let visits s x =
  List.map (Format.asprintf "%a" Nx.Ptree.pp_visit) (Nx.Ptree.visits s x)

let leaf p = p ^ ": a leaf"
let linear p = [ leaf (p ^ ".w"); p ^ ".b: Some"; leaf (p ^ ".b") ]
let norm p = [ leaf (p ^ ".gamma"); p ^ ".beta: Some"; leaf (p ^ ".beta") ]

let block i =
  let at s = Printf.sprintf "blocks.%d.%s" i s in
  List.concat
    [
      norm (at "ln1");
      linear (at "attn.q");
      linear (at "attn.k");
      linear (at "attn.v");
      linear (at "attn.out");
      norm (at "ln2");
      linear (at "fc");
      linear (at "proj");
    ]

let test_params () =
  let params = Nx.Ptree.instantiate (module Gpt2.Params) in
  let p = Gpt2.make ~key:(Nx.Rng.key 0) cfg in
  equal ~msg:"visits" (list string)
    (List.concat
       [
         [ leaf "wte.table"; leaf "wpe.table"; "blocks: length 2" ];
         block 0;
         block 1;
         norm "ln_f";
       ])
    (visits params p);
  let leaves =
    List.filter_map
      (function
        | Nx.Ptree.Leaf path -> Some (Nx.Ptree.Path.to_string path)
        | Report _ -> None)
      (Nx.Ptree.visits params p)
  in
  equal ~msg:"saved names are the leaf paths" (list string)
    (List.sort compare leaves)
    (Nx_io.Archive.names (Nx_io.Archive.of_value params p));
  let same = ref true in
  let q = Nx.Ptree.map params (fun _ x -> x) p in
  ignore
    (Nx.Ptree.map2 params
       (fun _ x y ->
         if x != y then same := false;
         x)
       p q);
  is_true ~msg:"map with the identity rebuilds the value" !same

(* Each block's cache reports its store, which holds every position below
   [n_positions], then walks its keys and values. *)
let test_state () =
  let state = Nx.Ptree.instantiate (module Gpt2.State) in
  let cache i =
    let at s = Printf.sprintf "%d%s" i s in
    [
      at ": case \"Cache_index.Positions\"";
      at ".reach: None";
      at ".every: int 1";
      at ".context: int 8";
      leaf (at ".keys");
      leaf (at ".values");
    ]
  in
  let room = Kaun.Cache_index.room Nx.Host.on (Counts (fun _ -> 3)) in
  equal ~msg:"visits" (list string)
    ("the root: length 2" :: (cache 0 @ cache 1))
    (visits state (Gpt2.state cfg Nx.float32 room))

(* The head is the final layer norm, then the linear layer whose weight is the
   model's token table, on parameters drawn at random. *)
let test_head =
  cases
    ~id:(fun (Gpt2.Dtype dt) -> Nx.Dtype.name dt)
    "the logits are the normed stream times the token table's transpose"
    Gpt2.[ Dtype Nx.float32; Dtype Nx.float16; Dtype Nx.bfloat16 ]
    (fun (Gpt2.Dtype dt) ->
      Nx.Rng.with_key (Nx.Rng.key 5) @@ fun () ->
      let draw shape = Nx.Rng.normal Nx.float32 shape in
      let p =
        Nx.Ptree.cast
          (module Gpt2.Params)
          dt
          (Nx.Ptree.map
             (Nx.Ptree.instantiate (module Gpt2.Params))
             (fun _ x -> Nx.cast (Nx.dtype x) (draw (Nx.shape x)))
             (Gpt2.make ~key:(Nx.Rng.key 0) cfg))
      in
      let h = Nx.cast dt (draw [| 2; 3; cfg.n_embd |]) in
      let normed = Kaun.Layer_norm.apply ~eps:cfg.layer_norm_eps p.ln_f h in
      let value x = (Nx.shape x, Nx.to_array (Nx.cast Nx.float64 x)) in
      equal
        (pair (array int) (array float_exact))
        (value (Nx.matmul normed (Nx.transpose p.wte.table)))
        (value (Gpt2.logits cfg p h)))

let () =
  exit
    (run "gpt2"
       [
         group "structures"
           [
             test "the parameters' walk" test_params;
             test "the decoding state's structure" test_state;
           ];
         group "forward" [ test_head ];
       ])
