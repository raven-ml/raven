(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** GGUF files. {!Nx_io.Gguf} documents them. *)

type value =
  | Uint8 of int
  | Int8 of int
  | Uint16 of int
  | Int16 of int
  | Uint32 of int
  | Int32 of int
  | Uint64 of int64
  | Int64 of int64
  | Float32 of float
  | Float64 of float
  | Bool of bool
  | String of string
  | Array of value array

type dtype =
  | F32
  | F16
  | BF16
  | F64
  | I8
  | I16
  | I32
  | I64
  | Q4_0
  | Q4_1
  | Q5_0
  | Q5_1
  | Q8_0
  | Q8_1
  | Q2_K
  | Q3_K
  | Q4_K
  | Q5_K
  | Q6_K
  | Q8_K
  | IQ2_XXS
  | IQ2_XS
  | IQ3_XXS
  | IQ1_S
  | IQ4_NL
  | IQ3_S
  | IQ2_S
  | IQ4_XS
  | IQ1_M
  | TQ1_0
  | TQ2_0
  | MXFP4
  | NVFP4
  | Q1_0
  | Q2_0
  | F8_E4M3
  | PTQ1_0

type tensor_info = { dtype : dtype; shape : int array }
type t

val read : string -> Rig.Buffer.t -> t
(** [read name file] is the contents of the bytes [file] named [name].

    Raises {!Fail.Malformed} without the name as {!Nx_io.Gguf.decode} states. *)

val join : t list -> t
(** [join parts] is the file of the parts [parts].

    Raises {!Fail.Malformed} with a part's name as {!Nx_io.Gguf.join} states. *)

val part_names : string -> t -> string list
(** [part_names file g] is the file names of the parts of [g]'s file.

    Raises {!Fail.Malformed} with [file] as {!Nx_io.Gguf.part_names} states. *)

val version : t -> int
val metadata : t -> (string * value) list
val tensors : t -> Nx.host Archive.t
val import : ?unread:(string -> bool) -> (t -> 'a) -> t -> 'a
val info : string -> t -> tensor_info
