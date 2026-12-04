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
   [operands], in their order, [taken] the live buffers {!reuse} gave results,
   which a consumer that raises leaves to no result, and [ended] guards the
   steps after {!consumed}. *)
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

(* What reads the operation after the claim reads its handles' arrays as
   live values. *)
let called c op =
  unended c;
  Prim.map live op

let operand c i =
  unended c;
  if i < 0 || i >= Array.length c.operands then
    invalid_argf "%s: no operand %d of %d" c.by i (Array.length c.operands);
  c.operands.(i)

(* Reuse *)

(* Whether no consumption killed [b]: a buffer over memory a {!reuse} took,
   or that the ending of a claim consumed, is dead. *)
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

(* [b]'s memory taken for [by] where no other value reads it: the live buffer
   over it, if so. *)
let take_memory ~by b =
  Option.map List.hd (Rig.Buffer.take ~why:("donated to " ^ by) [ b ])

let has_bytes (type v s d) (x : (v, s, d) Value.t) =
  match x with
  | Value.Array _ | Value.Shards _ | Value.Handle _ -> true
  | Value.Traced _ -> false

(* Which array of a handle a reuse takes: its one array on one device, or its
   array on the device at a position of its placement, its one array at [0]
   and its shard there over several. *)
type at = One | Piece of int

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

(* The buffer of a handle's array [a], if it holds the result over memory no
   earlier reuse took and every operand of [operands] lies apart from its memory
   but those at positions of [own], which may read it as [a] places it and no
   other way: a view of the array in another layout reads other indices of it. A
   call asks this of each result it pairs, over every operand, so it allocates
   nothing. *)
let held operands ~own dt layout a =
  let b = A.buffer a in
  if holds dt layout a && unconsumed b && alone operands ~own a b 0 then Some b
  else None

(* The buffer of the array of [x] that a reuse at [at] takes, [x] a handle with
   an array there that {!held} holds for a result of [dt] and [layout]. *)
let fits (type v s d) operands ~own ~at dt layout (x : (v, s, d) Value.t) =
  match (x, at) with
  | Value.Handle { over = Value.Array { a; _ }; _ }, (One | Piece 0) ->
      held operands ~own dt layout a
  | Value.Handle { over = Value.Shards { arrays; _ }; _ }, Piece j
    when j >= 0 && j < Iarray.length arrays ->
      held operands ~own dt layout (Iarray.get arrays j)
  | (Value.Handle _ | Value.Array _ | Value.Shards _ | Value.Traced _), _ ->
      None

let reuse_at (type w r d) (c : d claim) ~own ~at (dt : (w, r) D.t) layout :
    (Rig.Buffer.t * (w, r) A.t) option =
  unended c;
  (* The buffer of operand [i], a handle whose array there {!held} holds. *)
  let fits i =
    let (Value.Any x) = operand c i in
    fits c.operands ~own ~at dt layout x
  in
  List.find_map
    (fun i ->
      match fits i with
      | None -> None
      | Some b -> (
          match take_memory ~by:c.by b with
          | Some b' ->
              c.taken <- b' :: c.taken;
              Some (b, A.v dt layout b')
          | None -> None))
    own

let reuse c ~own dt layout = reuse_at c ~own ~at:One dt layout

(* Whether each of [arrays] from [k] on holds a result of [dt] laid out as
   [layouts] gives its position, over memory no earlier reuse took. *)
let rec fit dt layouts arrays k =
  k = Iarray.length arrays
  ||
  let a = Iarray.get arrays k in
  holds dt layouts.(k) a
  && unconsumed (A.buffer a)
  && fit dt layouts arrays (k + 1)

(* Whether every operand of [operands] lies apart from each of [arrays] from [k]
   on, each live, as {!held} asks of one array. *)
let rec cut_alone operands ~own arrays k =
  k = Iarray.length arrays
  || (let h = Iarray.get arrays k in
      alone operands ~own h (A.buffer h) 0)
     && cut_alone operands ~own arrays (k + 1)

(* The memory of the first handle [c] claimed at a position of [own] over
   shards on several devices, each array of [dt] laid out as [layouts]
   gives its device's window, over all of its memory, every other operand
   apart from each of them as {!reuse} asks: all of it taken at once, or
   none. Shards that share memory, as borrows of one allocation do, read
   each other's, so the take refuses them. *)
let reuse_cut (type w r d) (c : d claim) ~own (dt : (w, r) D.t) layouts :
    (Rig.Buffer.t * (w, r) A.t) array option =
  unended c;
  let fits i =
    let (Value.Any x) = operand c i in
    match x with
    | Value.Handle { over = Value.Shards { arrays; _ }; _ }
      when Iarray.length arrays = Array.length layouts ->
        if fit dt layouts arrays 0 && cut_alone c.operands ~own arrays 0 then
          Some
            (Array.init (Iarray.length arrays) (fun j ->
                 A.buffer (Iarray.get arrays j)))
        else None
    | Value.Handle _ | Value.Array _ | Value.Shards _ | Value.Traced _ -> None
  in
  List.find_map
    (fun i ->
      match fits i with
      | None -> None
      | Some bufs -> (
          let why = "donated to " ^ c.by in
          match Rig.Buffer.take ~why (Array.to_list bufs) with
          | None -> None
          | Some bs ->
              c.taken <- bs @ c.taken;
              let bs = Array.of_list bs in
              let over j b = (b, A.v dt layouts.(j) bs.(j)) in
              Some (Array.mapi over bufs)))
    own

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
         handles' memory. No result holds the memory a reuse took for one,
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

(* A result written over operand [i] reads it, at any index, through the
   array [take] gives, so no other position may share its memory. *)
let take c i ~piece dt l =
  let (Value.Any _) = bytes_at c i in
  Option.map snd (reuse_at c ~own:[ i ] ~at:(Piece piece) dt l)

(* {!take}'s tests, by {!fits} as [take] decides them, for a result of the dtype
   and layout of the array at [piece], with rig's query where [take] takes the
   memory. *)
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
  match
    fits operands ~own:[ i ] ~at:(Piece piece) (A.dtype a) (A.layout a) x
  with
  | Some b -> Rig.Buffer.own b
  | None -> false
