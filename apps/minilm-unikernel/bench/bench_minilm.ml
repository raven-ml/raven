(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* minilm-unikernel.thumper's row: Model.embed of one sentence of 14 tokens by
   all-MiniLM-L6-v2, eagerly on the host, as the command embeds a query. Without
   the checkpoint in the cache there is nothing to measure. *)

let sentence = "A man is riding a white horse on an enclosed ground."

let () =
  if not (Minilm_unikernel_hub.cached ()) then begin
    prerr_endline
      "minilm-unikernel: all-MiniLM-L6-v2 is not cached, nothing to measure \
       (minilm-unikernel embed fetches it)";
    exit 0
  end;
  let embed =
    Thumper.bench_with_setup "embed/sentence"
      ~setup:(fun () ->
        let m = Minilm_unikernel_hub.model ~offline:true () in
        ignore (Minilm_unikernel.Model.embed m [ sentence ]);
        m)
      (fun m -> Minilm_unikernel.Model.embed m [ sentence ])
  in
  exit
    (Thumper.run "minilm-unikernel"
       ~config:Thumper.Config.(default |> samples 5 |> deadline 120.)
       ~budgets:[ Thumper.Budget.no_slower_than 0.05 ]
       [ Thumper.group "MiniLM" [ embed ] ])
