(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* [rows] holds [capacity] slots of [lanes] rows. [head] is the slot the
   next row goes in, and [held] the number of slots written, up to
   [capacity]. Both are arrays, so that a ring goes through Rune.jit. *)
type ('r, 'd) t = {
  rows : 'r;
  head : 'd Nx.int64_t;
  held : 'd Nx.int64_t;
  capacity : int;
  lanes : int;
}

let ptree desc =
  Nx.Ptree.(
    record (fun r ->
        let rows = part r "rows" desc (fun t -> t.rows) in
        let head = part r "head" tensor (fun t -> t.head) in
        let held = part r "held" tensor (fun t -> t.held) in
        let capacity = part r "capacity" int (fun t -> t.capacity) in
        let lanes = part r "lanes" int (fun t -> t.lanes) in
        { rows; head; held; capacity; lanes }))

(* The leading extent shared by every array of [x], and their placement. *)
let leading fn what desc x =
  let first =
    Nx.Ptree.fold desc
      (fun p a acc ->
        let n = if Nx.ndim a = 0 then -1 else Nx.dim 0 a in
        match acc with
        | None -> Some (n, p)
        | Some (n0, p0) as acc ->
            if n <> n0 then
              invalid_arg
                (Format.asprintf "%s: %s: %a has %d rows, %a has %d" fn what
                   Nx.Ptree.Path.pp p n Nx.Ptree.Path.pp p0 n0);
            acc)
      x None
  in
  match first with
  | None -> invalid_arg (Printf.sprintf "%s: %s holds no array" fn what)
  | Some (n, p) ->
      if n < 0 then
        invalid_arg
          (Format.asprintf "%s: %s: %a has no axis" fn what Nx.Ptree.Path.pp p);
      n

let placement desc x =
  match
    Nx.Ptree.fold desc
      (fun _ a acc -> match acc with None -> Some (Nx.placement a) | s -> s)
      x None
  with
  | Some p -> p
  | None -> assert false (* [leading] refused a value without arrays. *)

let empty desc ~capacity ~like =
  let fn = "Fehu.Replay.empty" in
  if capacity < 1 then
    invalid_arg (Printf.sprintf "%s: capacity %d < 1" fn capacity);
  let lanes = leading fn "like" desc like in
  let p = placement desc like in
  let rows =
    Nx.Ptree.map desc
      (fun _ a ->
        Nx.zeros_at
          (Nx.Placement.with_leading_axis (Nx.placement a))
          (Nx.dtype a)
          (Array.append [| capacity |] (Nx.shape a)))
      like
  in
  let zero () = Nx.scalar_at p Nx.int64 0L in
  { rows; head = zero (); held = zero (); capacity; lanes }

let dims s =
  "[" ^ String.concat "; " (Array.to_list (Array.map string_of_int s)) ^ "]"

let add desc rows ring =
  let fn = "Fehu.Replay.add" in
  let steps = leading fn "rows" desc rows in
  let p = Nx.placement ring.head in
  let cap = Int64.of_int ring.capacity in
  (* The slots written, then the next head: one read of [ring.head], which a
     donated ring gives up to its first use. *)
  let next =
    Nx.mod_s (Nx.add ring.head (Nx.arange_at p Nx.int64 0 (steps + 1) 1)) cap
  in
  let slots = Nx.slice [ Nx.R (0, steps) ] next in
  let head = Nx.reshape [||] (Nx.slice [ Nx.R (steps, steps + 1) ] next) in
  let write path r u =
    let s = Nx.shape u and s' = Nx.shape r in
    if
      Array.length s <> Array.length s'
      || Array.sub s 1 (Array.length s - 1)
         <> Array.sub s' 1 (Array.length s' - 1)
    then
      invalid_arg
        (Format.asprintf "%s: %a: rows of %s into a ring of %s" fn
           Nx.Ptree.Path.pp path (dims s) (dims s'));
    let at =
      Nx.reshape
        (Array.init (Nx.ndim u) (fun i -> if i = 0 then steps else 1))
        slots
    in
    Nx.scatter ~axis:0 (Nx.broadcast_to (Nx.shape u) at) u r
  in
  let written = Nx.Ptree.map2 desc write ring.rows rows in
  let starts =
    Nx.reshape [| steps * ring.lanes |]
      (Nx.add
         (Nx.mul_s (Nx.reshape [| steps; 1 |] slots) (Int64.of_int ring.lanes))
         (Nx.arange_at p Nx.int64 0 ring.lanes 1))
  in
  let held = Nx.minimum_s (Nx.add_s ring.held (Int64.of_int steps)) cap in
  ({ ring with rows = written; head; held }, starts)

let check_window fn window =
  if window < 1 then invalid_arg (Printf.sprintf "%s: window %d < 1" fn window)

(* The age of each slot of [slot], 0 for the newest row. *)
let age ring slot =
  let cap = Int64.of_int ring.capacity in
  Nx.mod_s (Nx.sub (Nx.add_s ring.head (Int64.pred cap)) slot) cap

(* Whether a window of [window] rows from a slot of age [age] was written
   and does not run from the newest row into the oldest. *)
let fits ring ~window age =
  Nx.logical_and
    (Nx.greater_equal_s age (Int64.of_int (window - 1)))
    (Nx.less age ring.held)

let valid ~window ring =
  check_window "Fehu.Replay.valid" window;
  let p = Nx.placement ring.head in
  let ok =
    fits ring ~window (age ring (Nx.arange_at p Nx.int64 0 ring.capacity 1))
  in
  Nx.reshape
    [| ring.capacity * ring.lanes |]
    (Nx.broadcast_to [| ring.capacity; ring.lanes |]
       (Nx.reshape [| ring.capacity; 1 |] ok))

let uniform key ~window ~n ring =
  let fn = "Fehu.Replay.uniform" in
  check_window fn window;
  if n < 0 then invalid_arg (Printf.sprintf "%s: n %d < 0" fn n);
  let len = Int64.of_int window and lanes = Int64.of_int ring.lanes in
  let windows = Nx.sub_s ring.held (Int64.pred len) in
  Nx.check Nx.Ptree.tensor (Nx.greater_s windows 0L) ring.held (fun _ held ->
      Invalid_argument
        (Printf.sprintf "%s: the ring holds %Ld rows, fewer than window %d" fn
           (Nx.item [] held) window));
  let high = Nx.mul_s (Nx.maximum_s windows 1L) lanes in
  let r = Nx.Rng.randint ~key (Nx.broadcast_to [| n |] high) in
  let age = Nx.add_s (Nx.div_s r lanes) (Int64.pred len) in
  let cap = Int64.of_int ring.capacity in
  let slot =
    Nx.mod_s (Nx.sub (Nx.add_s ring.head (Int64.pred cap)) age) cap
  in
  Nx.add (Nx.mul_s slot lanes) (Nx.mod_s r lanes)

let take desc ~window starts ring =
  let fn = "Fehu.Replay.take" in
  check_window fn window;
  let total = Int64.of_int (ring.capacity * ring.lanes) in
  let lanes = Int64.of_int ring.lanes and cap = Int64.of_int ring.capacity in
  let slot = Nx.div_s starts lanes and lane = Nx.mod_s starts lanes in
  let ok =
    Nx.logical_and
      (Nx.logical_and (Nx.greater_equal_s starts 0L) (Nx.less_s starts total))
      (fits ring ~window (age ring slot))
  in
  Nx.check Nx.Ptree.tensor ok starts (fun _ s ->
      Invalid_argument
        (Printf.sprintf "%s: start %Ld is out of range or not valid for window %d"
           fn (Nx.item [] s) window));
  let n = Nx.dim 0 starts in
  let p = Nx.placement starts in
  let step = Nx.reshape [| window; 1 |] (Nx.arange_at p Nx.int64 0 window 1) in
  let at =
    Nx.add
      (Nx.mul_s (Nx.mod_s (Nx.add (Nx.reshape [| 1; n |] slot) step) cap) lanes)
      (Nx.reshape [| 1; n |] lane)
  in
  Nx.Ptree.map desc
    (fun _ a ->
      let s = Nx.shape a in
      let flat =
        Nx.reshape
          (Array.append [| ring.capacity * ring.lanes |] (Array.sub s 2 (Array.length s - 2)))
          a
      in
      Nx.take ~axis:0 at flat)
    ring.rows
