(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** all-MiniLM-L6-v2 from the Hugging Face Hub.

    The files of [sentence-transformers/all-MiniLM-L6-v2] at commit
    [1110a243fdf4706b3f48f1d95db1a4f5529b4d41] are fetched by
    {!Kaun_hf.download_file} into its cache on first use and read from the cache
    after. *)

val model : ?offline:bool -> unit -> Nx.host Minilm_unikernel.Model.t
(** [model ()] is all-MiniLM-L6-v2 on the host, its entries read in place from
    the cached [model.safetensors]. [offline] is as for
    {!Kaun_hf.download_file}.

    Raises [Failure] as {!Kaun_hf.download_file} does, on a file that does not
    parse, and as {!Minilm_unikernel.Model.v} does. *)

val cached : unit -> bool
(** [cached ()] is [true] iff every file {!model} reads is in the cache. *)
