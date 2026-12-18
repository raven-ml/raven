(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Copies: the implementation of {!Rig.Buffer.submit_copy} and
    {!Rig.Buffer.copy}, of {!Rig.Buffer.submit_fill} and {!Rig.Buffer.fill}, and
    of the blits between a buffer and the host's values, whose routes and
    staging memory {!Rig.Buffer.section-copying} states.

    A device's staging memory is its halves ([halves] in {!Def.live}), which a
    copy takes and gives back under the device's lock. Memory returns a free
    half's buffer where it returns the device's cache
    ([Memory.release_staging]), and the next take of that half makes a new
    buffer, outside every lock. *)

val row : ?src_offset:int -> ?dst_offset:int -> int -> Def.box
(** [row ~src_offset ~dst_offset n] is
    {!Rig.Buffer.row}[ ~src_offset ~dst_offset n]. *)

val submit_copy : src:Def.buffer -> dst:Def.buffer -> Def.box array -> int
(** [submit_copy ~src ~dst boxes] is
    {!Rig.Buffer.submit_copy}[ ~src ~dst boxes]. *)

val copy : src:Def.buffer -> dst:Def.buffer -> unit
(** [copy ~src ~dst] is {!Rig.Buffer.copy}[ ~src ~dst]. *)

val blit_from_string : string -> int -> Def.buffer -> int -> int -> unit
(** [blit_from_string s i b j n] is {!Rig.Buffer.blit_from_string}[ s i b j n].
*)

val blit_to_bytes : Def.buffer -> int -> bytes -> int -> int -> unit
(** [blit_to_bytes b i s j n] is {!Rig.Buffer.blit_to_bytes}[ b i s j n]. *)

val submit_fill : Def.buffer -> char -> int
(** [submit_fill b c] is {!Rig.Buffer.submit_fill}[ b c]. *)

val fill : Def.buffer -> char -> unit
(** [fill b c] is {!Rig.Buffer.fill}[ b c]. *)
