(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** GGUF files laid out as the GGUF specification lays them out, for tests that
    read them back through {!Nx_io.Gguf}. *)

val file :
  (string * Nx_io.Gguf.value) list ->
  (string * int * int array * string) list ->
  string
(** [file kvs arrays] is the bytes of a GGUF file of version 3 with the
    key-values [kvs] and the arrays [arrays], each in order. An array is its
    name, its type's tag in ggml's [ggml_type], its dimensions as the file lists
    them, the first varying fastest, and its bytes. Each array's bytes start at
    a multiple of 32, the alignment of a file without [general.alignment]. An
    [Array] value's elements are of its first element's type, and an empty one's
    of [uint8]. *)
