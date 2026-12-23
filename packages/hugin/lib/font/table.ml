(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type range = File | Table of string | Glyph of int
type t = { s : string; range : range; off : int; len : int; steps : int ref }

exception Malformed of string
exception Unsupported of string

let malformed fmt = Printf.ksprintf (fun m -> raise (Malformed m)) fmt
let unsupported fmt = Printf.ksprintf (fun m -> raise (Unsupported m)) fmt

let name t =
  match t.range with
  | File -> "the file"
  | Table tag -> Printf.sprintf "'%s'" tag
  | Glyph g -> Printf.sprintf "glyph %d" g

let fault t fmt = Printf.ksprintf (fun m -> malformed "%s: %s" (name t) m) fmt
let allowance = 16_777_216
let steps_per_byte = 64

let file s =
  { s; range = File; off = 0; len = String.length s; steps = ref allowance }

let spend ?(bytes = 0) t n =
  t.steps := !(t.steps) - Int.max 0 (n - (steps_per_byte * bytes));
  if !(t.steps) < 0 then
    unsupported "glyphs or tables share parts that expand to more than %d steps"
      allowance

(* Messages give positions in the file. *)
let past t stop =
  match t.range with
  | File -> malformed "the file ends before byte %d" stop
  | Table tag ->
      malformed "the '%s' table ends before byte %d" tag (t.off + stop)
  | Glyph g ->
      malformed "the data of glyph %d ends before byte %d" g (t.off + stop)

let check t pos n = if pos < 0 || pos + n > t.len then past t (pos + n)

let u8 t i =
  check t i 1;
  Char.code (String.unsafe_get t.s (t.off + i))

let i8 t i =
  let v = u8 t i in
  if v >= 0x80 then v - 0x100 else v

let u16 t i =
  check t i 2;
  String.get_uint16_be t.s (t.off + i)

let i16 t i =
  check t i 2;
  String.get_int16_be t.s (t.off + i)

let i32 t i =
  check t i 4;
  Int32.to_int (String.get_int32_be t.s (t.off + i))

let u32 t i = i32 t i land 0xFFFF_FFFF
