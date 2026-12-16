(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module A = Nx_array
module B = Rig.Buffer
module D = Nx_array.Dtype
module L = Nx_array.Layout

type bytes =
  (int, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t

(* Files *)

let within ~length ~pos n =
  if pos < 0 || n < 0 || pos > length - n then
    Fail.malformedf "the file ends at byte %d, before byte %d" length
      (if pos < 0 || n < 0 then 0 else pos + n)

let string b ~pos n =
  within ~length:(B.length b) ~pos n;
  let s = Bytes.create n in
  B.blit_to_bytes b pos s 0 n;
  Bytes.unsafe_to_string s

let host b =
  match B.borrow Rig.host b with
  | Some h -> h
  | None ->
      let h = B.create Rig.host (B.length b) in
      B.copy ~src:b ~dst:h;
      h

let read b f = B.read (host b) Bigarray.int8_unsigned f

(* Loading *)

let check_shape s =
  let bad why = Fail.malformedf "shape %s %s" (Fail.pp_shape s) why in
  if Array.length s > L.max_rank then bad "has more than 32 axes";
  let product n d =
    if d < 0 then bad "has a negative extent"
    else if d = 0 then n
    else if d > L.max_numel / n then bad "has more than 2^53 elements"
    else n * d
  in
  ignore (Array.fold_left product 1 s : int)

(* The alignment of [dt]'s elements in bytes: one component's width for a
   complex dtype. *)
let alignment (type v s) (dt : (v, s) D.t) =
  match D.kind dt with
  | D.Complex -> D.bits dt / 16
  | D.Float | D.Signed | D.Unsigned | D.Boolean -> Int.max 1 (D.bits dt / 8)

(* A host buffer's memory may start at any address, as a bigarray's does, so the
   offset into it and the address are checked apart. *)
let mapped b k =
  match B.borrow Rig.host b with
  | Some h when B.offset h mod k = 0 && B.aligned h ~at:0 k -> Some h
  | Some _ | None -> None

(* Each element's bytes are a last axis of [w], split into components of [k]
   bytes, whose order is reversed: a complex number keeps its real part
   first. *)
let byteswap (type v s d) (x : (v, s, d) Nx.t) : (v, s, d) Nx.t =
  let dt = Nx.dtype x in
  let k = alignment dt in
  if k = 1 then x
  else
    let s = Nx.shape x in
    let w = D.bits dt / 8 in
    let parts = Array.append s [| w / k; k |] in
    let bytes = Nx.reshape parts (Nx.bitcast Nx.uint8 x) in
    let swapped = Nx.flip ~axes:[ -1 ] bytes in
    Nx.bitcast dt (Nx.reshape (Array.append s [| w |]) swapped)

(* [packed ~big x] is [x], elements of the byte order [big] states, in the
   host's. *)
let packed ~big x = Nx.P (if big <> Sys.big_endian then byteswap x else x)

let owned ~big b (D.Any dt) layout =
  packed ~big (Nx.Repr.unsafe_of_array Nx.Host.v (A.v dt layout b))

let copied ~big b dt layout =
  let c = B.create Rig.host (B.length b) in
  B.copy ~src:b ~dst:c;
  owned ~big c dt layout

let value ~big b (D.Any dt as any) layout =
  match mapped b (alignment dt) with
  | Some h -> packed ~big (Nx.Repr.of_array Nx.Host.v (A.v dt layout h))
  | None -> copied ~big b any layout

(* Saving *)

(* [as_bytes a] is the bytes of [a], C-contiguous and of a dtype of a byte or
   more, as a uint8 vector over [a]'s buffer. *)
let as_bytes a =
  let n = D.bytes (A.dtype a) (L.numel (A.layout a)) in
  let b = Option.get (A.bitcast D.Uint8 a) in
  Option.get (A.move (A.Move.Reshape (Iarray.of_array [| n |])) b)

(* [x]'s array is read in place where it is C-contiguous and in the host's byte
   order is the file's; otherwise a copy holds what the file holds. On a
   big-endian host the swap comes first, on [x]'s set, and its result is fresh
   and C-contiguous, so it is read in place. *)
let with_bytes ~by x f =
  let x = if Sys.big_endian then byteswap x else x in
  Nx.Repr.read ~by x @@ fun a ->
  let a = if L.is_contiguous (A.layout a) then a else A.copy a in
  A.read (as_bytes a) (fun g ->
      f (Bigarray.array1_of_genarray g))
