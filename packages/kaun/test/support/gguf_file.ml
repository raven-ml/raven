(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Gguf = Nx_io.Gguf

let alignment = 32
let align n = (n + alignment - 1) / alignment * alignment

(* The [bytes] low bytes of [n], little-endian. *)
let le n bytes =
  String.init bytes (fun i -> Char.chr ((n lsr (8 * i)) land 0xff))

let le64 n =
  String.init 8 (fun i ->
      Char.chr
        (Int64.to_int
           (Int64.logand (Int64.shift_right_logical n (8 * i)) 0xffL)))

let u32 n = le n 4
let u64 n = le n 8
let gstring s = u64 (String.length s) ^ s

(* A value's type tag and its bytes, by the specification's table of types. *)
let rec value : Gguf.value -> int * string = function
  | Uint8 n -> (0, le n 1)
  | Int8 n -> (1, le n 1)
  | Uint16 n -> (2, le n 2)
  | Int16 n -> (3, le n 2)
  | Uint32 n -> (4, le n 4)
  | Int32 n -> (5, le n 4)
  | Float32 x -> (6, le (Int32.to_int (Int32.bits_of_float x)) 4)
  | Bool b -> (7, if b then "\001" else "\000")
  | String s -> (8, gstring s)
  | Array vs ->
      let items = Array.map value vs in
      let tag = if items = [||] then 0 else fst items.(0) in
      let bytes = Array.to_list (Array.map snd items) in
      (9, u32 tag ^ u64 (Array.length vs) ^ String.concat "" bytes)
  | Uint64 n -> (10, le64 n)
  | Int64 n -> (11, le64 n)
  | Float64 x -> (12, le64 (Int64.bits_of_float x))

let kv (key, v) =
  let tag, bytes = value v in
  gstring key ^ u32 tag ^ bytes

let file kvs arrays =
  let offsets, _ =
    List.fold_left
      (fun (offsets, next) (_, _, _, data) ->
        (align next :: offsets, align next + String.length data))
      ([], 0) arrays
  in
  let offsets = List.rev offsets in
  let info (name, tag, dims, _) offset =
    gstring name
    ^ u32 (Array.length dims)
    ^ String.concat "" (Array.to_list (Array.map u64 dims))
    ^ u32 tag ^ u64 offset
  in
  let header =
    "GGUF" ^ u32 3
    ^ u64 (List.length arrays)
    ^ u64 (List.length kvs)
    ^ String.concat "" (List.map kv kvs)
    ^ String.concat "" (List.map2 info arrays offsets)
  in
  let data = Buffer.create 4096 in
  List.iter2
    (fun (_, _, _, bytes) offset ->
      Buffer.add_string data (String.make (offset - Buffer.length data) '\000');
      Buffer.add_string data bytes)
    arrays offsets;
  let start = align (String.length header) in
  header
  ^ String.make (start - String.length header) '\000'
  ^ Buffer.contents data
