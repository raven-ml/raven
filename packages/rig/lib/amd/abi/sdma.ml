(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Packet

(* A field's value, from its (mask, shift). *)
let field (mask, shift) v = (v land mask) lsl shift

(* The bytes one linear copy moves: its count is 30 bits wide from SDMA 4.4.2
   below 5 and from 5.2, 22 bits otherwise. *)
let max_copy (g : Gpu.t) =
  let v = g.sdma in
  if
    (compare (4, 4, 2) v <= 0 && compare v (5, 0, 0) < 0)
    || compare v (5, 2, 0) >= 0
  then 1 lsl 30
  else 1 lsl 22

let copy_header =
  Defs.sdma_op_copy
  lor field Defs.sdma_pkt_copy_linear_header_sub_op Defs.sdma_subop_copy_linear

let copy_linear ~dst ~src ~bytes =
  [
    Dword copy_header;
    W32 { (value bytes) with add = -1L };
    Dword 0;
    W64 (value src);
    W64 (value dst);
  ]

let minus_one v = { (value v) with add = -1L }

(* Sub-windows *)

type window = {
  header : int;
  element : int;
  src_x : int;
  src_pitch : int;
  dst_x : int;
  dst_pitch : int;
  width : int;
  rows : int;
  most_width : int;
  most_rows : int;
  most_pitch : int;
}

(* The layout of generation [m]: the last one whose generation is at most
   [m]. *)
let layout m =
  List.fold_left
    (fun at (from, w) -> if from <= m then w else at)
    (snd (List.hd Defs.sdma_window))
    Defs.sdma_window

let window (g : Gpu.t) =
  let major, _, _ = g.target in
  let w = layout major in
  let most (mask, _) = mask + 1 in
  {
    header =
      Defs.sdma_op_copy
      lor field Defs.sdma_pkt_copy_linear_header_sub_op
            Defs.sdma_subop_copy_linear_sub_wind;
    element = snd w.elementsize;
    src_x = snd w.src_x;
    src_pitch = snd w.src_pitch;
    dst_x = snd w.dst_x;
    dst_pitch = snd w.dst_pitch;
    width = snd w.rect_x;
    rows = snd w.rect_y;
    most_width = most w.rect_x;
    most_rows = most w.rect_y;
    most_pitch = Int.min (most w.src_pitch) (most w.dst_pitch);
  }

(* A fill's count is as wide as a linear copy's: Linux bounds both alike on
   every version (fill_max_bytes beside copy_max_bytes in sdma_v4_0.c,
   sdma_v4_4_2.c, sdma_v5_0.c, sdma_v5_2.c, sdma_v6_0.c and sdma_v7_0.c,
   torvalds/linux master, read 2026-10-20). *)
let max_fill = max_copy

(* Mesa's dword fill: [fillsize] 2 counts the fill in dwords, and its count
   is still in bytes, minus one (ac_cmdbuf_sdma.c,
   ac_emit_sdma_constant_fill). *)
let dword_fill = 2

let const_fill ~dst ~word ~bytes =
  [
    Dword
      (Defs.sdma_op_const_fill
      lor field Defs.sdma_pkt_constant_fill_header_fillsize dword_fill);
    W64 (value dst);
    W32 (value word);
    W32 (minus_one bytes);
  ]

(* The interval and retries of a poll, as the kernel driver sets them. *)
let interval = 0x04
let retries = 0xfff

(* SDMA compares as PM4's WAIT_REG_MEM does. *)
let function_of = function
  | Equal -> Defs.packet3_wait_reg_mem__function__equal_to_the_reference_value
  | Greater_equal ->
      Defs.packet3_wait_reg_mem__function__greater_than_or_equal_reference_value

let poll addr cmp v ?(mask = 0xffff_ffff) () =
  [
    Dword
      (Defs.sdma_op_poll_regmem
      lor field Defs.sdma_pkt_poll_regmem_header_func (function_of cmp)
      lor field Defs.sdma_pkt_poll_regmem_header_mem_poll 1);
    W64 (value addr);
    W32 (value v);
    Dword mask;
    Dword
      (field Defs.sdma_pkt_poll_regmem_dw5_interval interval
      lor field Defs.sdma_pkt_poll_regmem_dw5_retry_count retries);
  ]

(* The uncached memory type, MTYPE_UC. *)
let mtype_uc = 3

let fence (g : Gpu.t) addr v =
  let mtype =
    if compare g.sdma Defs.sdma_fence_mtype_from >= 0 then
      field Defs.sdma_pkt_fence_header_mtype mtype_uc
    else 0
  in
  [ Dword (Defs.sdma_op_fence lor mtype); W64 (value addr); W32 (value v) ]

let trap = Defs.sdma_trap

let timestamp addr =
  [
    Dword
      (Defs.sdma_op_timestamp
      lor field Defs.sdma_pkt_timestamp_get_global_header_sub_op
            Defs.sdma_subop_timestamp_get_global);
    W64 (value addr);
  ]
