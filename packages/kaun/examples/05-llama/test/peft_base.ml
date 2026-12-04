(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The PEFT directories of finetune.t:

   [peft_base SRC DST] writes SRC's adapters to DST with the revision "r1", the
   dropout 0.1 and a base entry of the token table, 0.05 everywhere, as PEFT
   writes one for a table that differs from the checkpoint's.

   [peft_base show DIR] prints DIR's revision, dropout and base entries. *)

module Peft = Kaun_hf.Peft

let table = "model.embed_tokens"

let based src dst =
  let t = Peft.load Nx.float32 src in
  let l = List.assoc table t.embedding in
  let shape = [| Nx.dim 0 l.Kaun.Lora.b; Nx.dim 1 l.a |] in
  let base =
    Nx_io.Archive.of_list
      [ (table ^ ".weight", Nx.P (Nx.full Nx.float32 shape 0.05)) ]
  in
  Peft.save dst { t with revision = Some "r1"; dropout = 0.1; base }

let show dir =
  let t = Peft.load Nx.float32 dir in
  Printf.printf "revision %s, dropout %g, base %s\n"
    (Option.value t.revision ~default:"none")
    t.dropout
    (String.concat ", " (Nx_io.Archive.names t.base))

let () =
  match Sys.argv with
  | [| _; "show"; dir |] -> show dir
  | [| _; src; dst |] -> based src dst
  | _ -> failwith "usage: peft_base SRC DST | peft_base show DIR"
