(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module A = Nx_array
module D = Nx_array.Dtype
module L = Nx_array.Layout

let invalid_argf fmt = Format.kasprintf invalid_arg fmt

(* What a donated value's word says: a use of it raises "was donated". *)
let donated = Some "donated"

(* Sets the word [w] of [x] from [None] to [donated], or raises naming [by]
   where [x] is dead, on any domain: a compare-and-set, so that of two
   donations of one value on two domains one raises. *)
let rec kill ~by x w =
  match Atomic.Loc.get w with
  | Some _ -> Prim.alive ~by x
  | None -> if not (Atomic.Loc.compare_and_set w None donated) then kill ~by x w

let donate (type v s d) ~by (x : (v, s, d) Value.t) : (v, s, d) Value.t =
  match x with
  | Value.Array r ->
      kill ~by x [%atomic.loc r.dead];
      Value.Handle { over = x }
  | Value.Shards r ->
      kill ~by x [%atomic.loc r.dead];
      Value.Handle { over = x }
  | Value.Traced r ->
      kill ~by x [%atomic.loc r.dead];
      Value.Traced { r with dead = None }
  | Value.Handle _ ->
      Prim.alive ~by x;
      x

(* A handle's arrays as a live value, which the operation reads: a value of
   its own, since [over] may be the donated value, whose word is dead. *)
let live (type v s d) (x : (v, s, d) Value.t) : (v, s, d) Value.t =
  match x with
  | Value.Handle { over; _ } ->
      Prim.of_arrays (Prim.placement over) ~shape:(Prim.shape over)
        (Prim.arrays over)
  | Value.Array _ | Value.Shards _ | Value.Traced _ -> x

let is_handle (type v s d) (x : (v, s, d) Value.t) =
  match x with
  | Value.Handle _ -> true
  | Value.Array _ | Value.Shards _ | Value.Traced _ -> false

(* A handle's arrays, which an interpretation or a function of several
   operations may keep: shared, so that no later donation writes where they
   read. *)
let lent (type v s d) (x : (v, s, d) Value.t) : (v, s, d) Value.t =
  match x with
  | Value.Handle _ ->
      let y = live x in
      Iarray.iter (fun a -> Rig.Buffer.share (A.buffer a)) (Prim.arrays y);
      y
  | Value.Array _ | Value.Shards _ | Value.Traced _ -> x

let read ~by x =
  Prim.alive ~by x;
  lent x

(* Claims

   A claim reads its consumer's operands. [handles] holds every handle among
   [operands], in their order, [taken] the live buffers {!taken} gave, which
   a consumer that raises leaves to no result, and [ended] guards the steps
   after {!consumed}. *)
type 'd claim = {
  by : string;
  operands : 'd Value.any array;
  handles : 'd Value.any list;
  mutable taken : Rig.Buffer.t list;
  mutable ended : bool;
}

(* Raises once [c] ended, whose handles' memory may then be freed. *)
let unended c =
  if c.ended then invalid_argf "%s: the consumer ended its handles" c.by

let operand c i =
  unended c;
  if i < 0 || i >= Array.length c.operands then
    invalid_argf "%s: no operand %d of %d" c.by i (Array.length c.operands);
  c.operands.(i)

(* Reuse *)

(* Whether no consumption killed [b]: a buffer over memory {!taken} took, or
   that the ending of a claim consumed, is dead. *)
let unconsumed b = Option.is_none (Rig.Buffer.dead b)

(* Whether [a] and [a'] are one buffer placing each index at the same bytes
   as the same dtype. *)
let identical a a' =
  A.buffer a == A.buffer a'
  && D.equal (A.dtype a) (A.dtype a')
  && L.equal (A.layout a) (A.layout a')

(* Whether [a] may hold a result of [dt] and [layout] in its memory: of that
   dtype and layout, over all of its memory. *)
let holds dt layout a =
  D.equal (A.dtype a) dt
  && L.equal (A.layout a) layout
  && Rig.Buffer.spans (A.buffer a)

let has_bytes (type v s d) (x : (v, s, d) Value.t) =
  match x with
  | Value.Array _ | Value.Shards _ | Value.Handle _ -> true
  | Value.Traced _ -> false

(* Whether array [a'] of operand [j] lies apart from [b], the live buffer of
   [a], or reads it as [a] places it, being at a position of [own]. Overlap is
   asked first: rig allocates a dead buffer's reason. *)
let apart ~own a b j a' =
  let b' = A.buffer a' in
  (b' != b && not (Rig.Buffer.overlaps b' b && unconsumed b'))
  || (List.mem j own && identical a a')

(* Whether every array of operand [j], [x], is {!apart}, walked without
   {!Prim.arrays}'s array for one. *)
let rec arrays_apart : type v s d w r.
    own:int list ->
    (w, r) A.t ->
    Rig.Buffer.t ->
    int ->
    (v, s, d) Value.t ->
    bool =
 fun ~own a b j x ->
  match x with
  | Value.Array { a = a'; _ } -> apart ~own a b j a'
  | Value.Shards { arrays; _ } -> shards_apart ~own a b j arrays 0
  | Value.Handle { over } -> arrays_apart ~own a b j over
  | Value.Traced _ -> true

and shards_apart : type v s w r.
    own:int list ->
    (w, r) A.t ->
    Rig.Buffer.t ->
    int ->
    (v, s) A.t iarray ->
    int ->
    bool =
 fun ~own a b j arrays k ->
  k = Iarray.length arrays
  || apart ~own a b j (Iarray.get arrays k)
     && shards_apart ~own a b j arrays (k + 1)

let rec alone operands ~own a b j =
  j = Array.length operands
  ||
  let (Value.Any y) = operands.(j) in
  arrays_apart ~own a b j y && alone operands ~own a b (j + 1)

(* Whether a handle's array [a] holds a result of [dt] and [layout] over memory
   no earlier take took, every operand of [operands] apart from that memory but
   those at positions of [own], which may read it as [a] places it and no other
   way: a view of the array in another layout reads other indices of it. A call
   asks this of each result it pairs, over every operand, so it allocates
   nothing. *)
let held operands ~own dt layout a =
  let b = A.buffer a in
  holds dt layout a && unconsumed b && alone operands ~own a b 0

(* Whether each of [arrays] from [k] on is {!held} for its layout of
   [layouts]. *)
let rec all_held operands ~own dt layouts arrays k =
  k = Iarray.length arrays
  || held operands ~own dt layouts.(k) (Iarray.get arrays k)
     && all_held operands ~own dt layouts arrays (k + 1)

(* The live buffers over the memory of [bs], taken for [c]'s consumer, all of it
   at once, or [None], taking nothing, where another value reads some of it or
   two of [bs] share it. *)
let taken c bs =
  let bs = Rig.Buffer.take ~why:("donated to " ^ c.by) bs in
  Option.iter (fun bs -> c.taken <- bs @ c.taken) bs;
  bs

(* The layout on each device of [p] of its window of a result laid out whole as
   [l], C-contiguous as [l] is. *)
let windows ~by p l =
  match Grid.count (Devices.grid p) with
  | 1 -> [| l |]
  | n ->
      let shape = Iarray.to_array (L.shape l) in
      Array.init n (fun j ->
          L.contiguous (Route.extents (Devices.window ~by p shape j)))

(* The buffers of the first operand at a position of [own] that is a handle
   whose every array is {!held} for a result of [dt] laid out as [layouts],
   each with the live buffer over its memory, now taken. *)
let reuse c ~own dt layouts =
  let reused i =
    match c.operands.(i) with
    | Value.Any (Value.Handle { over }) ->
        let arrays = Prim.arrays over in
        if all_held c.operands ~own dt layouts arrays 0 then
          let bs = Iarray.to_list (Iarray.map A.buffer arrays) in
          Option.map (List.combine bs) (taken c bs)
        else None
    | Value.Any (Value.Array _ | Value.Shards _ | Value.Traced _) -> None
  in
  List.find_map reused own

(* [x]'s arrays, read through the live buffer of each that [reused] pairs with
   one. *)
let reading (type v s d) reused (x : (v, s, d) Value.t) : (v, s, d) Value.t =
  let over (type v s) (a : (v, s) A.t) : (v, s) A.t =
    match List.assq_opt (A.buffer a) reused with
    | Some b -> A.v (A.dtype a) (A.layout a) b
    | None -> a
  in
  match live x with
  | Value.Array r -> Value.Array { r with a = over r.a }
  | Value.Shards r -> Value.Shards { r with arrays = Iarray.map over r.arrays }
  | (Value.Handle _ | Value.Traced _) as x -> x

(* A route that computes by partials writes its result from the closing, so it
   takes no memory. *)
let called (type r d) (c : d claim) (r : Prim.routed) (op : r Value.prim) :
    r Value.prim * d Value.any option =
  unended c;
  match (Prim.own_index op, r.route) with
  | Some (own, D.Any dt), Some { compute = Windows; result = p; _ } -> (
      let layouts = windows ~by:c.by p r.layouts.(0) in
      let at_result i =
        let (Value.Any x) = c.operands.(i) in
        Devices.equal (Prim.placement x) p
      in
      match reuse c ~own:(List.filter at_result own) dt layouts with
      | None -> (Prim.map live op, None)
      | Some reused ->
          let over j (_, b) = A.v dt layouts.(j) b in
          let arrays = Iarray.of_list (List.mapi over reused) in
          let shape = Iarray.to_array (L.shape r.layouts.(0)) in
          ( Prim.map (fun x -> reading reused x) op,
            Some (Value.Any (Prim.of_arrays p ~shape arrays)) ))
  | Some _, (Some { compute = Partials; _ } | None) | None, _ ->
      (Prim.map live op, None)

(* Ending *)

(* The buffers of a handle, one per device, that no consumption killed. *)
let buffers (Value.Any x) =
  List.filter unconsumed (Iarray.to_list (Iarray.map A.buffer (Prim.arrays x)))

(* The memory of each handle that no other value reads, every live shard of
   it or none, is taken and then freed, so that it returns to its device
   once the work on it is done. Memory a result took is dead, and so is
   memory an earlier handle's ending took, which the second of two handles
   over one memory finds: each memory is taken once. Shards that share
   memory with one another, as borrows of one allocation do, are not taken:
   each reads the other's memory, so the take refuses them. *)
let consumed c =
  c.ended <- true;
  (* A claim of no handle, which a call that donates nothing makes, ends
     allocating nothing. *)
  match c.handles with
  | [] -> ()
  | handles ->
      let why = "donated to " ^ c.by in
      let free b = ignore (Rig.Buffer.free ~why b : bool) in
      List.iter
        (fun h ->
          Option.iter (List.iter free) (Rig.Buffer.take ~why (buffers h)))
        handles

(* Consumers *)

let with_consumer ~by xs f =
  List.iter (fun (Value.Any x) -> Prim.alive ~by x) xs;
  let handles = List.filter (fun (Value.Any x) -> is_handle x) xs in
  let operands = Array.of_list xs in
  let c = { by; operands; handles; taken = []; ended = false } in
  match f c with
  | y ->
      consumed c;
      y
  | exception e ->
      (* The claim ends on a raise too, since nothing else would return its
         handles' memory. No result holds the memory taken for one,
         which is freed unless a later consumption killed it. *)
      let bt = Printexc.get_raw_backtrace () in
      consumed c;
      let why = "donated to " ^ by in
      List.iter
        (fun b -> if unconsumed b then ignore (Rig.Buffer.free ~why b : bool))
        c.taken;
      Printexc.raise_with_backtrace e bt

(* Operand [i], which must have bytes: a traced value has none. *)
let bytes_at c i =
  let (Value.Any x as y) = operand c i in
  if not (has_bytes x) then Prim.refuse ~by:c.by x (Operand i);
  y

let arrays c i =
  let (Value.Any x) = bytes_at c i in
  Prim.any (Prim.arrays x)

(* Whether buffer [b'] is one of [arrays] from [k] on, or shares memory with
   one, both live: a dead buffer's place may lie in memory made since its memory
   was freed. Overlap is asked first: rig allocates a dead buffer's reason. *)
let rec meets arrays b' k =
  k < Iarray.length arrays
  &&
  let b = A.buffer (Iarray.get arrays k) in
  b' == b
  || (Rig.Buffer.overlaps b' b && unconsumed b' && unconsumed b)
  || meets arrays b' (k + 1)

(* Whether an array of [x] {!meets} [arrays], walked without {!Prim.arrays}'s
   array for one. *)
let rec value_meets : type v s d w r.
    (w, r) A.t iarray -> (v, s, d) Value.t -> bool =
 fun arrays x ->
  match x with
  | Value.Array { a; _ } -> meets arrays (A.buffer a) 0
  | Value.Shards { arrays = xs; _ } -> shards_meet arrays xs 0
  | Value.Handle { over } -> value_meets arrays over
  | Value.Traced _ -> false

and shards_meet : type v s w r.
    (w, r) A.t iarray -> (v, s) A.t iarray -> int -> bool =
 fun arrays xs k ->
  k < Iarray.length xs
  && (meets arrays (A.buffer (Iarray.get xs k)) 0
     || shards_meet arrays xs (k + 1))

(* Whether an operand of [operands] from [j] on but [i] {!meets} [arrays]. *)
let rec shared operands i arrays j =
  j < Array.length operands
  && ((j <> i
      &&
      let (Value.Any y) = operands.(j) in
      value_meets arrays y)
     || shared operands i arrays (j + 1))

(* Operand [i] as a value over its arrays, which owns their memory where it
   is a handle and no other operand's arrays share that memory, as a handle
   and one a movement passed on do: a donation of it may then write there.
   Any other is shared, so that no donation writes what another operand
   reads. *)
let value (type v s d) (c : d claim) i (dt : (v, s) D.t) : (v, s, d) Value.t =
  let (Value.Any x) = bytes_at c i in
  let arrays = Prim.arrays x in
  let y =
    Prim.of_arrays (Prim.placement x) ~shape:(Prim.shape x) arrays
  in
  if not (is_handle x && not (shared c.operands i arrays 0)) then
    Iarray.iter (fun a -> Rig.Buffer.share (A.buffer a)) arrays;
  Prim.expect dt (Value.Any y)

(* The buffer of array [piece] of [x], a handle, if it is {!held} for a result
   of [dt] and [l], every other operand apart from it. *)
let takable (type v s d) operands i ~piece dt l (x : (v, s, d) Value.t) =
  match x with
  | Value.Handle { over } ->
      let arrays = Prim.arrays over in
      if piece < 0 || piece >= Iarray.length arrays then None
      else
        let a = Iarray.get arrays piece in
        if held operands ~own:[ i ] dt l a then Some (A.buffer a) else None
  | Value.Array _ | Value.Shards _ | Value.Traced _ -> None

(* A result written over operand [i] reads it, at any index, through the
   array [take] gives, so no other position may share its memory. *)
let take c i ~piece dt l =
  let (Value.Any x) = bytes_at c i in
  match takable c.operands i ~piece dt l x with
  | None -> None
  | Some b -> Option.map (fun bs -> A.v dt l (List.hd bs)) (taken c [ b ])

(* {!take}'s tests, as [take] decides them, for a result of the dtype and layout
   of the array at [piece], with rig's query where [take] takes the memory. *)
let takes xs i ~piece =
  let operands = Array.of_list xs in
  let n = Array.length operands in
  if i < 0 || i >= n then
    invalid_argf "Nx.Prim.Consumer.takes: no operand %d of %d" i n;
  let (Value.Any x) = operands.(i) in
  has_bytes x
  &&
  let arrays = Prim.arrays x in
  piece >= 0
  && piece < Iarray.length arrays
  &&
  let a = Iarray.get arrays piece in
  match takable operands i ~piece (A.dtype a) (A.layout a) x with
  | Some b -> Rig.Buffer.own b
  | None -> false
