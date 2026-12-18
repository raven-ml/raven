(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module A = Nx_array
module L = Nx_array.Layout
module M = Nx_array.Move

let invalid_argf fmt = Format.kasprintf invalid_arg fmt

let pp_shape = Prim.pp_shape

let unsafe_of_array ~by s a =
  match Devices.position s (A.device a) with
  | Some k -> Value.Array { at = Devices.one s k; a; dead = None }
  | None ->
      invalid_argf "%s: the array lies on %s, which is not a device of %a" by
        (Rig.name (A.device a))
        Devices.pp s

let of_array ~by s a =
  let x = unsafe_of_array ~by s a in
  (* Its caller keeps the array: no donation writes this memory. *)
  Rig.Buffer.share (A.buffer a);
  x

let unsafe_of_shards ~by p arrays =
  let n = Devices.size p in
  if Iarray.length arrays <> n then
    invalid_argf "%s: %d arrays for a placement of %d devices" by
      (Iarray.length arrays) n;
  Iarray.iteri
    (fun j a ->
      let d = Devices.rig p j in
      if not (Rig.equal (A.device a) d) then
        invalid_argf "%s: array %d lies on %s, where the placement puts %s" by j
          (Rig.name (A.device a))
          (Rig.name d))
    arrays;
  let shapes =
    Array.init n (fun j ->
        Iarray.to_array (L.shape (A.layout (Iarray.get arrays j))))
  in
  let rank = Array.length shapes.(0) in
  Array.iteri
    (fun j s ->
      if Array.length s <> rank then
        invalid_argf "%s: array %d's rank differs from array 0's" by j)
    shapes;
  Devices.check_rank ~by p rank;
  (* Count each tile once. Copies, terms of a sum and cuts of other axes can all
     repeat the same extent. Check every window below. *)
  let shape = Array.copy shapes.(0) in
  let closed = Devices.closed p in
  let merge (axis, _) =
    let keep a _ = if a = axis then Some a else None in
    let tiles = Devices.filter_map keep closed in
    let total = ref 0 in
    for j = 0 to n - 1 do
      if Devices.leader tiles j = j then begin
        let e = shapes.(j).(axis) in
        if e > L.max_numel - !total then
          invalid_argf "%s: axis %d exceeds %d elements" by axis L.max_numel;
        total := !total + e
      end
    done;
    shape.(axis) <- !total
  in
  List.iter merge (Devices.cuts p);
  Prim.check_shape ~by (Iarray.of_array shape);
  Array.iteri
    (fun j s ->
      let w = Devices.window p shape j in
      if Array.exists2 (fun (r : M.range) e -> r.count <> e) w s then
        invalid_argf "%s: array %d of shape %a is not its window of %a" by j
          pp_shape s pp_shape shape)
    shapes;
  Prim.of_arrays p ~shape arrays

let of_shards ~by p arrays =
  let x = unsafe_of_shards ~by p arrays in
  (* Its caller keeps the arrays: no donation writes this memory. *)
  Iarray.iter (fun a -> Rig.Buffer.share (A.buffer a)) arrays;
  x

(* [x]'s arrays, handed to a caller: their memory leaves the claims for good, so
   that no donation writes what the caller reads. A traced value has no bytes to
   read. *)
let crossing (type v s d) ~by (x : (v, s, d) Value.t) : (v, s) A.t iarray =
  Prim.alive ~by x;
  match x with
  | Value.Traced _ -> Prim.refuse ~by x Bytes
  | Value.Array _ | Value.Shards _ | Value.Handle _ ->
      let arrays = Prim.arrays x in
      (* A share refuses only memory that a donation on another domain took
         since [Prim.alive], and runs no caller's code, so its refusal is
         [x]'s death and names [by]. *)
      (try Iarray.iter (fun a -> Rig.Buffer.share (A.buffer a)) arrays
       with Invalid_argument m -> invalid_argf "%s: %s" by m);
      arrays

let array ~by x =
  let arrays = crossing ~by x in
  if Iarray.length arrays = 1 then Some (Iarray.get arrays 0) else None

let shards ~by x = crossing ~by x

(* [x]'s layouts read nothing and share no memory, so a dead value has them
   too. *)
let layouts (type v s d) (x : (v, s, d) Value.t) =
  match x with
  | Value.Traced _ -> Prim.refuse ~by:"Nx.Repr.layouts" x Bytes
  | Value.Array _ | Value.Shards _ | Value.Handle _ ->
      Iarray.map A.layout (Prim.arrays x)
