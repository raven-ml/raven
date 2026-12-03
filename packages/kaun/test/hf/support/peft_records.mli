(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The records whose PEFT directories are goldens.

    [gen/write.exe] writes each with {!Kaun_hf.Peft.save}, [gen/adapters.py]
    loads what it wrote in PEFT, and [test_peft.ml] holds {!Kaun_hf.Peft.save}
    to the bytes that run checked. Their modules are those of the tiny model
    [gen/adapters.py] defines: a table [embed_tokens] of 11 rows of 6 features,
    a head [lm_head], tied to it or with a weight of its own, and blocks
    [blocks.i] of two linear layers, [up] from 6 features to 8 and [down] back.
*)

(** A record at some float dtype. *)
type record = Record : 'c Kaun_hf.Peft.t -> record

val one : record
(** A float16 adapter of the model of one block with a head of its own: [up] at
    rank 4, at [Alpha 16.]. *)

val tied : record
(** A float32 adapter of the model of one block: its table and the head tied to
    it at rank 2, [up] at rank 1 and [down] at rank 3, at [Alpha 2.5], with a
    token table of its own in [base]. *)

val many : record
(** A bfloat16 adapter of the model of ten blocks: its 22 modules, the linear
    layers at ranks 1 to 3, at [Rs_alpha 3.]. *)

val all : (string * record) list
(** The records by the name of their directory, ["one"], ["tied"] and ["many"].
*)
