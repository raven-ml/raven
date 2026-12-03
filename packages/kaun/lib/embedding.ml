(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('a, _) t = { table : 'a }

let walk c { table } = { table = Nx.Ptree.Walk.(field c "table" leaf table) }

let make ?init ~key ~vocab ~dim dtype =
  if vocab <= 0 || dim <= 0 then
    Printf.ksprintf invalid_arg
      "Embedding.make: vocab and dim must be positive, got vocab=%d dim=%d"
      vocab dim;
  let init =
    match init with Some init -> init | None -> Init.normal ~stddev:1.0
  in
  { table = init key ~fan_in:dim ~fan_out:dim dtype [| vocab; dim |] }

let init ~key ~vocab ~dim = make ~key ~vocab ~dim Nx.float32

let rec apply p indices =
  match Adapted.find ~by:"Embedding.apply" p.table with
  | None -> Nx.take ~axis:0 indices p.table
  | Some h ->
      let indices = Adapted.input ~by:"Embedding.apply" indices in
      let rows = apply { table = Adapted.matrix h } indices in
      Nx.add rows (Adapted.rows h indices)
