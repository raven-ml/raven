(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Def

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

let reading fn b f =
  if not (Memory.claim b) then Buffer.refuse_dead fn b;
  match f () with
  | r ->
      Memory.claim_drop b;
      r
  | exception e ->
      Memory.claim_drop b;
      Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ())

(* [reading] of two buffers with no closure, for a staged copy's sides. The
   claims are counted by the store after each, for the handler: a call of an
   OCaml function polls at its entry in bytecode. *)
let reading2 fn a b f x =
  let held = ref 0 in
  match
    if not (Memory.claim a) then Buffer.refuse_dead fn a;
    held := 1;
    if not (Memory.claim b) then Buffer.refuse_dead fn b;
    held := 2;
    f a b x
  with
  | r ->
      Memory.claim_drop a;
      Memory.claim_drop b;
      r
  | exception e ->
      if !held > 0 then Memory.claim_drop a;
      if !held > 1 then Memory.claim_drop b;
      Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ())

(* [Buffer.wait]'s checks and wait under a read claim, which it returns
   holding. A loss raises where the wait for [access] meets it, so a read
   depends on every device's last write alone. The caller's next step is the
   trap whose handler drops the claim: an OCaml function applied before it
   polls in bytecode. *)
let wait fn (access : access) b =
  if not (Memory.claim b) then Buffer.refuse_dead fn b;
  match
    Memory.check_owner b.mem;
    Buffer.wait_points b access
  with
  | () -> ()
  | exception e ->
      Memory.claim_drop b;
      Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ())

let stored fn b f x =
  wait fn Read_write b;
  match Memory.stored b.mem.alloc f x with
  | r ->
      Memory.claim_drop b;
      r
  | exception e ->
      Memory.claim_drop b;
      Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ())

(* Host access to [b]'s bytes under a read claim: [f] runs on them once the
   work [access] follows is done, and the claim ends as [f] returns or
   raises. A write of [Mapped] memory runs on its window, its stores and the
   flush after them one counted call, so a signal pending as [f] ends lands
   after the flush. *)
let scope fn access b k f =
  wait fn access b;
  match
    let window = access = Read_write && Buffer.windowed b in
    let a = Buffer.array ~window fn k b in
    if window then Memory.stored b.mem.alloc f a else f a
  with
  | r ->
      Memory.claim_drop b;
      r
  | exception e ->
      Memory.claim_drop b;
      Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ())

let read_bytes b k f =
  Dev.check_held "Buffer.read";
  scope "Buffer.read" Read b k f

let write_bytes b k f =
  let fn = "Buffer.write" in
  Dev.check_held fn;
  Buffer.check_live fn b;
  if Buffer.access b = Read then
    invalid_argf "Rig.%s: the buffer admits only reads" fn;
  scope fn Read_write b k f

let mark b =
  Buffer.check_live "Buffer.share" b;
  Memory.mark_outside b.claim;
  (* A take between the check and the mark ended [b]'s claim, which the mark
     leaves as it is. *)
  Buffer.check_live "Buffer.share" b

(* Memory a library hands out again is marked already: loads answer, the word
   marked and no step holding it, then [b] live, with no call. *)
let share b =
  let n = Memory.word_of b.claim in
  if n < 0 || n land Memory.outside = 0 || not (Buffer.is_live b) then mark b

(* Takes *)

(* {!take}'s tests of [b] alone, by loads: [b] spans its memory, its word is
   empty and [b] is live. A read claim, a keep, the bit of memory outside the
   claims and a step under way each leave the word other than empty, and memory
   that admits only reads starts outside the claims ({!Memory.first_claim}). A
   claim through a borrow counts on its memory's word too. *)
let own b = Buffer.spans b && Memory.word_of b.claim = 0 && Buffer.is_live b

let rec check_live fn = function
  | [] -> ()
  | b :: bs ->
      Buffer.check_live fn b;
      check_live fn bs

let rec spans_all = function
  | [] -> true
  | b :: bs -> Buffer.spans b && spans_all bs

let renewed b = { b with claim = { word = 0; why = "" } }

(* The result is built before the step, so that no allocation after it, where an
   asynchronous exception lands, leaves the memory taken and no buffer over it.
   The buffer the step names raises: dead, or lost, which the check finds under
   a read claim, so that no free returns the stamps it walks. A buffer that
   passes both now, as when the step met a loss the check sees otherwise, is
   tried again. *)
let rec take ~why bs =
  let fn = "Buffer.take" in
  check_live fn bs;
  if not (spans_all bs) then None
  else
    let taken = Some (List.map renewed bs) in
    match Memory.end_claims bs why true with
    | -1 -> taken
    | -2 -> None
    | i ->
        let b = List.nth bs i in
        Buffer.check_live fn b;
        reading fn b (fun () -> Memory.check b.mem);
        take ~why bs

let free ?(why = "freed") b =
  let fn = "Buffer.free" in
  Dev.check_held fn;
  Buffer.check_live fn b;
  Buffer.spans b
  &&
  match Memory.end_claims [ b ] why false with
  | -2 -> false
  | -1 ->
      Memory.release_early b.mem.alloc;
      true
  | _ -> Buffer.refuse_dead fn b

(* The lease's step: 1 if it ended [b]'s lease's claim, 0 if a claim through the
   borrow kept it, 2 if [b] is dead. *)
external lease_ended : buffer -> string -> int = "caml_rig_lease_end"

(* A borrow's end drops its hold of its mapping as its collection would
   ([Memory.section-leases]). *)
let unborrow ?(why = "unborrowed") b =
  let fn = "Buffer.unborrow" in
  Dev.check_held fn;
  Buffer.check_live fn b;
  match b.mem.lease with
  | Unleased -> invalid_arg "Rig.Buffer.unborrow: the buffer is no borrow"
  | Lease l -> (
      if b.offset <> l.lease_offset || b.length <> l.lease_length then
        invalid_arg "Rig.Buffer.unborrow: the buffer is part of its borrow";
      match lease_ended b why with
      | 0 -> false
      | 1 ->
          Memory.end_lease l.lease_token;
          true
      | _ -> Buffer.refuse_dead fn b)

(* Keeps *)

(* A keep keeps its token: collected, the token puts the record on the list of
   holds, whose next drain ends its claims. The record is made and the token
   over it before one C step takes the claims and marks the record held, so an
   asynchronous exception anywhere leaves either no claim or a token that ends
   them. The record names claims alone, which reach no memory. *)
type keep = { token : token; record : holds }

let no_record = { claims = [||]; mark = 0 }

(* Takes a claim on each claim of [h] and marks [h] held: whether it did,
   holding none where a claim ended. *)
external hold : holds -> bool = "caml_rig_claims_hold" [@@noalloc]

(* Each buffer's claim, and its lease's for a borrow. *)
let claims bs =
  let add b cs =
    match b.mem.lease with
    | Lease l -> b.claim :: l.lease_claim :: cs
    | Unleased -> b.claim :: cs
  in
  Array.of_list (Array.fold_right add bs [])

let kept fn bs =
  Array.iter (Buffer.check_live fn) bs;
  if Array.length bs = 0 then { token = Memory.no_hold; record = no_record }
  else begin
    let record = { claims = claims bs; mark = 0 } in
    let token = Memory.hold_token record in
    if not (hold record) then
      (* An ended claim stays ended: the first dead buffer is the one. *)
      Buffer.refuse_dead fn
        (List.find (fun b -> not (Buffer.is_live b)) (Array.to_list bs));
    { token; record }
  end

let keep bs = kept "Buffer.keep" (Array.of_list bs)
let release k = Memory.release_hold_now k.token k.record
