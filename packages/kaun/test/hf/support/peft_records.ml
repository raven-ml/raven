(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Peft = Kaun_hf.Peft

type record = Record : 'c Peft.t -> record

let vocab, dim, wide = (11, 6, 8)

(* An array of [shape] whose elements are multiples of 1/16 in [-1/2; 1/2],
   which every float dtype of 16 bits or more holds, other for each [seed]. *)
let dyadic dt ~seed shape =
  let n = Array.fold_left ( * ) 1 shape in
  let element i = float_of_int ((((seed * 7) + (i * 5)) mod 17) - 8) /. 16. in
  Nx.cast dt (Nx.create Nx.float64 shape (Array.init n element))

let adapter dt ~seed ~rank ~outputs ~inputs =
  {
    Kaun.Lora.a = dyadic dt ~seed [| rank; inputs |];
    b = dyadic dt ~seed:(seed + 1) [| outputs; rank |];
  }

let one =
  let dt = Nx.float16 in
  Record
    {
      scale = Alpha 16.;
      dropout = 0.;
      tied = false;
      base_model = None;
      revision = None;
      linear =
        [
          ("blocks.0.up", adapter dt ~seed:9 ~rank:4 ~outputs:wide ~inputs:dim);
        ];
      embedding = [];
      base = Nx_io.Archive.of_list [];
    }

let tied =
  let dt = Nx.float32 in
  let table = adapter dt ~seed:1 ~rank:2 ~outputs:vocab ~inputs:dim in
  Record
    {
      scale = Alpha 2.5;
      dropout = 0.25;
      tied = true;
      base_model = Some "raven/tiny";
      revision = Some "main";
      linear =
        [
          ("blocks.0.down", adapter dt ~seed:3 ~rank:3 ~outputs:dim ~inputs:wide);
          ("blocks.0.up", adapter dt ~seed:5 ~rank:1 ~outputs:wide ~inputs:dim);
          ("lm_head", table);
        ];
      embedding = [ ("embed_tokens", table) ];
      base =
        Nx_io.Archive.of_list
          [ ("embed_tokens.weight", Nx.P (dyadic dt ~seed:7 [| vocab; dim |])) ];
    }

let many =
  let dt = Nx.bfloat16 in
  let table = adapter dt ~seed:2 ~rank:2 ~outputs:vocab ~inputs:dim in
  let block i =
    let name = Printf.sprintf "blocks.%d." i in
    let up = adapter dt ~seed:(10 + i) ~rank:((i mod 3) + 1) in
    let down = adapter dt ~seed:(30 + i) ~rank:(((i + 1) mod 3) + 1) in
    [
      (name ^ "up", up ~outputs:wide ~inputs:dim);
      (name ^ "down", down ~outputs:dim ~inputs:wide);
    ]
  in
  Record
    {
      scale = Rs_alpha 3.;
      dropout = 0.;
      tied = true;
      base_model = None;
      revision = None;
      linear =
        List.concat_map block (List.init 10 Fun.id) @ [ ("lm_head", table) ];
      embedding = [ ("embed_tokens", table) ];
      base = Nx_io.Archive.of_list [];
    }

let all = [ ("one", one); ("tied", tied); ("many", many) ]
