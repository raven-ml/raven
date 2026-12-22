(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

(* A process's part of a space, made by its first allocation: a vendor's space,
   which its library makes when it is linked, puts little in the heap of a
   program that drives none of its GPUs. No range the process handed out ends
   above [top]. *)
type part = { tlsf : Tlsf.t; mutable top : int }
type t = { base : int; length : int; part : part Per_process.t }

(* A range of [tlsf] and the holds on it. A hold is one holder's count of the
   range, on its holder's list. The range goes back with its last hold. *)
type range = { tlsf : Tlsf.t option; mutable start : int; mutable users : int }

type hold = {
  range : range;
  holder : holder;
  mutable live : bool;
  mutable prev : hold;
  mutable next : hold;
}

and holder = { mutable first : hold }

(* One lock for the process's ranges of every space and their holders, since a
   holder may hold ranges of several spaces. A hold's count and its link on its
   holder's list change together, with nothing between that allocates or
   polls: the hold is made first, and [Tlsf.alloc] allocates before it
   changes its blocks. So an exception, an asynchronous one too, leaves each
   range counted by exactly the live holds on it. A range whose last hold
   goes is freed after: [Tlsf.free] allocates nothing, but its search for
   the block polls, so an exception there leaks the range's addresses, and
   no hold counts them. *)
let lock = Per_process.make (fun _ -> Lock.create ())
let locked f = Lock.protect (Per_process.get lock) f

let rec nil =
  {
    range = nil_range;
    holder = nil_holder;
    live = false;
    prev = nil;
    next = nil;
  }

and nil_holder = { first = nil }
and nil_range = { tlsf = None; start = -1; users = 0 }

(* Of a parent's part, [top] alone crosses a fork. The child's memory still
   holds a copy of the system memory its parent mapped at the addresses below,
   so its own ranges begin above them, on the next huge page, which system
   memory maps whole. *)
let part ~base n parent =
  let past = base + n in
  let first (p : part) =
    if past - p.top < Sysmem.huge then past
    else (p.top + Sysmem.huge - 1) / Sysmem.huge * Sysmem.huge
  in
  let base = Option.fold ~none:base ~some:first parent in
  { tlsf = Tlsf.create ~base (past - base); top = base }

let create ~base n =
  if base < 0 || n < 0 || n > max_int - base then
    invalid_argf
      "Space.create: %d addresses at 0x%x, expected both 0 or more and an end \
       at most max_int"
      n base;
  { base; length = n; part = Per_process.make (part ~base n) }

let base s = s.base
let length s = s.length
let holder () = { first = nil }
let address h = h.range.start
let is_pow2 n = n > 0 && n land (n - 1) = 0

(* The largest power of two not above [n > 0]. *)
let top_bit n =
  let rec go b = if b > n / 2 then b else go (b * 2) in
  go 1

(* Links the hold [x] first on its holder's list. *)
let link x =
  let h = x.holder in
  x.prev <- nil;
  x.next <- h.first;
  if h.first != nil then h.first.prev <- x;
  h.first <- x

let unlink x =
  if x.prev != nil then x.prev.next <- x.next else x.holder.first <- x.next;
  if x.next != nil then x.next.prev <- x.prev

(* Ends the live hold [x], and gives its range back with the last hold. [lock]
   is held. [Tlsf.free] finds the block of a range a hold counts, or an
   exception in its search leaks the range. *)
let give_back x =
  if x.live then begin
    let r = x.range in
    x.live <- false;
    unlink x;
    r.users <- r.users - 1;
    if r.users = 0 then
      match r.tlsf with
      | Some t -> ignore (Tlsf.free t r.start : bool)
      | None -> ()
  end

(* The hold and its answer are made before the lock: from the take of the
   range to the hold's link, nothing allocates or polls. *)
let alloc ?(align = 0x1000) s h n =
  if n <= 0 then
    invalid_argf "Space.alloc: %d addresses, expected more than 0" n;
  if not (is_pow2 align) then
    invalid_argf "Space.alloc: align %d is not a positive power of two" align;
  let align = Int.max (top_bit n) align in
  let part = Per_process.get s.part in
  let range = { tlsf = Some part.tlsf; start = -1; users = 0 } in
  let x = { range; holder = h; live = false; prev = nil; next = nil } in
  let got = Some x in
  locked @@ fun () ->
  match Tlsf.alloc ~align part.tlsf n with
  | None -> None
  | Some a ->
      if a + n > part.top then part.top <- a + n;
      range.start <- a;
      range.users <- 1;
      x.live <- true;
      link x;
      got

(* The shares answered [None], for the suites. *)
let refused = Atomic.make 0
let refused_shares () = Atomic.get refused

(* The hold and its answer are made before the lock, as [alloc]'s. *)
let share h x =
  let y =
    { range = x.range; holder = h; live = false; prev = nil; next = nil }
  in
  let got = Some y in
  locked (fun () ->
      if not x.live then begin
        ignore (Atomic.fetch_and_add refused 1 : int);
        None
      end
      else begin
        x.range.users <- x.range.users + 1;
        y.live <- true;
        link y;
        got
      end)

let free x = locked (fun () -> give_back x)

(* Each hold goes as one step, so an exception between two leaves the rest
   to the next call. *)
let release h =
  locked (fun () ->
      while h.first != nil do
        give_back h.first
      done)

let taken s =
  let part = Per_process.get s.part in
  locked (fun () -> Tlsf.taken part.tlsf)
