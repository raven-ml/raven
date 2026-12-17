(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Program
module D = Nx.Dtype
module A = Nx_array
module L = Nx_array.Layout
module Ops = Tolk.Ops
module Shape = Tolk.Shape
module Engine = Tolk_engine
module Arith = Lower_arith

exception Declined = Pieces.Declined

let decline fmt = Printf.ksprintf (fun s -> raise (Declined s)) fmt
let numel s = Array.fold_left ( * ) 1 s
let ints l = List.map (fun n -> Ops.Int n) l
let shape_of (f : _ Nx.Prim.form) = Iarray.to_array (L.shape f.layout)

(* The device a placement holds a whole value on, if it is one. *)
let device_of = Pieces.device_of

(* Storage

   A parameter binds the run of its storage that its layout reads: from its
   lowest element, or for a dtype packed below a byte the element that starts
   that element's byte, through its last. The run's start, a phase modulo an
   alignment, tells tolk which vector accesses it may make. Views at other
   offsets of one layout then differ in their start alone, and a split program's
   pieces of one argument take the start all of them hold ({!share}), so that
   pieces of one shape are one kernel wherever they lie. *)

let alignment = 16

(* The element a layout with an element starts its run at: its lowest position,
   or the first of that position's byte. *)
let run_start (type v s) (dt : (v, s) D.t) l =
  let lo, _ = L.span l in
  let per = Int.max 1 (8 / D.bits dt) in
  lo - (lo mod per)

(* The run [(start, length)], in elements, of a layout with an element. *)
let run (type v s) (dt : (v, s) D.t) l =
  let start = run_start dt l in
  (start, snd (L.span l) - start)

let within (type v s) (dt : (v, s) D.t) l =
  if L.numel l = 0 then l
  else
    let start, _ = run dt l in
    if start = 0 then l
    else L.v ~offset:(L.offset l - start) ~strides:(L.strides l) (L.shape l)

(* Whether [l] and [l'] have one shape and one stride along each axis, making
   nothing. *)
let same_axes l l' =
  let ints a a' =
    a == a'
    || Iarray.length a = Iarray.length a'
       &&
       let same = ref true in
       for i = 0 to Iarray.length a - 1 do
         if Iarray.get a i <> Iarray.get a' i then same := false
       done;
       !same
  in
  ints (L.shape l) (L.shape l') && ints (L.strides l) (L.strides l')

(* The run's bytes: its first, and their number. *)
let run_bytes (type v s) (dt : (v, s) D.t) l =
  let start, n = run dt l in
  let first = start * D.bits dt / 8 in
  (first, D.bytes dt (start + n) - first)

(* The bytes by which byte [first] of [b] lies past 16 bytes of memory:
   [first]'s own where [b] starts on 16 bytes, as memory Nx makes does, and else
   found a bit at a time from the lowest. *)
let phase b first =
  let rec find p k =
    if k >= alignment then p
    else if Rig.Buffer.aligned b ~at:(first - p) (2 * k) then find p (2 * k)
    else find (p + k) (2 * k)
  in
  if Rig.Buffer.aligned b ~at:0 alignment then first land (alignment - 1)
  else find 0 1

(* Where a run starts: [phase] bytes past a multiple of [align]
   ({!Tolk.Ops.type-param_arg}). Each is a value of [every_start], the one at
   index [align - 1 + phase], so that a call makes none. *)
type start = { align : int; phase : int }

let every_start =
  let rec align a i = if 2 * a <= i + 1 then align (2 * a) i else a in
  let at i =
    let align = align 1 i in
    { align; phase = i + 1 - align }
  in
  Array.init ((2 * alignment) - 1) at

let start ~align ~phase = every_start.(align - 1 + phase)
let aligned = start ~align:alignment ~phase:0

(* The start of a run whose first byte is byte [first] of [b]. *)
let start_at b first = start ~align:alignment ~phase:(phase b first)

(* The start of a run of [l] in memory that starts on 16 bytes. *)
let start_in (type v s) (dt : (v, s) D.t) l =
  if L.numel l = 0 then aligned
  else start ~align:alignment ~phase:(fst (run_bytes dt l) mod alignment)

let parts (type v s) (dt : (v, s) D.t) = if D.is D.Complex dt then 2 else 1
let packed (type v s) (dt : (v, s) D.t) = D.bits dt < 8
let tdtype (type v s) (dt : (v, s) D.t) = Arith.dtype (D.Any dt)

(* Packed elements

   A sub-byte dtype's elements lie [8 / bits] to a byte, the first in the lowest
   bits. A node holds one element a byte ({!Lower_arith}), so the storage's
   bytes are unpacked where a parameter reads them and a result is packed where
   it is stored. *)

let uint8 u n = Shape.const_like ~dtype:Uint8 u (`Int (Tolk.Bigint.of_int n))

(* The shifts [0; b; ...; (k - 1) b] along the last axis of [[m; k]]. *)
let shifts b k m =
  Shape.expand
    (Shape.reshape (Shape.arange ~step:b ~dtype:Uint8 (k * b)) (ints [ 1; k ]))
    (ints [ m; k ])

(* The element a node holds for the low bits [c] of a byte. *)
let of_code (type v s) (dt : (v, s) D.t) c =
  match dt with
  | D.Int4 ->
      let int n =
        Shape.const_like ~dtype:Int8 c (`Int (Tolk.Bigint.of_int n))
      in
      Ops.sub (Ops.bitwise_xor (Ops.bitcast c Int8) (int 8)) (int 8)
  | _ -> c

(* The low bits that store a node's element [u]. *)
let code (type v s) (dt : (v, s) D.t) u =
  match dt with
  | D.Int4 -> Ops.bitwise_and (Ops.bitcast u Uint8) (uint8 u 15)
  | _ -> Ops.bitwise_and u (uint8 u ((1 lsl D.bits dt) - 1))

let unpack dt bytes =
  let m = Shape.max_numel bytes and b = D.bits dt in
  let k = 8 / b in
  let wide =
    Shape.expand (Shape.reshape bytes (ints [ m; 1 ])) (ints [ m; k ])
  in
  let codes =
    Ops.bitwise_and (Ops.shr wide (shifts b k m)) (uint8 wide ((1 lsl b) - 1))
  in
  of_code dt (Shape.reshape codes (ints [ m * k ]))

let pack dt u =
  let n = Shape.max_numel u and b = D.bits dt in
  let k = 8 / b in
  let m = (n + k - 1) / k in
  let flat = Shape.reshape (code dt u) (ints [ n ]) in
  let flat =
    if m * k = n then flat
    else Shape.pad flat [ Some (Ops.Int 0, Ops.Int ((m * k) - n)) ]
  in
  Shape.rop
    (Ops.shl (Shape.reshape flat (ints [ m; k ])) (shifts b k m))
    Tolk.Op.Add [ 1 ]

(* Views

   A layout over a flat node of its storage's elements, [[m]] or [[m; 2]] for a
   complex dtype: a slice where it is contiguous, and otherwise a gather at
   [offset + Σ index·stride]. *)

(* A value of [dt] and [shape] whose every element is [n]. *)
let filled (type v s) (dt : (v, s) D.t) shape n =
  let dims = Arith.dims (D.Any dt) shape in
  Shape.expand
    (Shape.reshape
       (Ops.const ~dtype:(tdtype dt) (`Int n))
       (List.map (fun _ -> Ops.Int 1) dims))
    dims

let zeros dt shape = filled dt shape Tolk.Bigint.zero

let viewed (type v s) (dt : (v, s) D.t) flat l =
  let shape = Iarray.to_array (L.shape l) in
  let n = numel shape and off = L.offset l in
  if L.is_contiguous l then
    let keep =
      Some (Ops.Int off, Ops.Int (off + n))
      :: (if parts dt = 2 then [ None ] else [])
    in
    Shape.reshape (Shape.shrink flat keep) (Arith.dims (D.Any dt) shape)
  else
    let r = Array.length shape in
    let full = ints (Array.to_list shape) in
    let along i n =
      let v = Shape.arange ~dtype:Weak_int n in
      let step = L.stride l i in
      let v = if step = 1 then v else Ops.mul v (Ops.int step) in
      Shape.expand
        (Shape.reshape v
           (List.init r (fun j -> Ops.Int (if j = i then n else 1))))
        full
    in
    let base =
      Shape.const_like ~dtype:Weak_int
        (Shape.expand (Ops.int 0) full)
        (`Int (Tolk.Bigint.of_int off))
    in
    let at =
      List.fold_left Ops.add base (List.mapi along (Array.to_list shape))
    in
    Ops.index flat [ at ]

(* [storage ~device ~start dt l] is a buffer node for the run of a value of [dt]
   laid out by [l], an element at least, starting at [start], and the value's
   node over it. *)
let storage ~device ~start (type v s) (dt : (v, s) D.t) l =
  let _, n = run dt l in
  let phase = start.phase and align = start.align in
  if packed dt then
    let b = Ops.new_buffer ~phase ~align device (snd (run_bytes dt l)) Uint8 in
    (b, viewed dt (unpack dt b) (within dt l))
  else
    let b = Ops.new_buffer ~phase ~align device (n * parts dt) (tdtype dt) in
    let flat = if parts dt = 2 then Shape.reshape b (ints [ n; 2 ]) else b in
    (b, viewed dt flat (within dt l))

(* [store dt o u] is the buffer [o] once the node [u] of a value of [dt] is
   stored into it, packed for a sub-byte [dt]. A value not packed is stored
   through a view of [o] of its own shape, so that its kernel has a range for
   each of its axes, and the optimisations see which operand repeats along
   which: a range over all of them splits again only where an index takes a
   remainder, so [h i d, h j d -> h i j] would run [h] and [i] as one. *)
let store dt o u =
  if packed dt then Ops.after o [ Ops.store o (pack dt u) ]
  else Ops.after o [ Ops.store (Shape.reshape o (Shape.shape u)) u ]

(* [read_back dt shape s] is the node of the value of [dt] and [shape] that the
   storage [s] holds in C order, as {!store} stored it. *)
let read_back dt shape s =
  let n = numel shape in
  let l = L.contiguous (Iarray.of_array shape) in
  if packed dt then viewed dt (unpack dt s) l
  else
    let flat = if parts dt = 2 then Shape.reshape s (ints [ n; 2 ]) else s in
    viewed dt flat l

(* [stage u] is the stage [u] is, through reshapes: storage the program asks
   tolk for, to compute a value once for its readers. *)
let rec stage u =
  match (Ops.op u, Ops.src u) with
  | Tolk.Op.Reshape, s :: _ -> stage s
  | Tolk.Op.Stage, [ _ ] -> Some u
  | _ -> None

(* [staged u] is [u]'s value in storage: the stage [u] is, through reshapes, or
   else [u]'s own stage, [Ops.contiguous u], one node for every reader that asks
   for it, since nodes are hash-consed; [u] itself where it is storage. A loop
   that reads [u] in storage and a result that holds it ask for the same
   stage. *)
let staged u = match stage u with Some s -> s | None -> Ops.contiguous u

(* [stored_flat u] is [staged u] viewed flat. *)
let stored_flat u = Shape.reshape (staged u) [ Ops.Int (Shape.max_numel u) ]

(* Lowering *)

type out =
  | Stored of Ops.t  (** Stored into this buffer. *)
  | Lent of int  (** Stored into argument [k]'s storage, which it takes. *)
  | Taken of int  (** Argument [k] unchanged, its storage taken. *)
  | Copied of Rig.Buffer.t
      (** The bytes of a constant of another device, copied there into fresh
          memory on each call. *)
  | Empty  (** No element. *)

(* A check: the buffers its first failure's index and each of its data there are
   stored into, one element each, and its failure. *)
type check = {
  shape : int array;
  first : Ops.t;
  data : (D.any * Ops.t) list;
  fail : int array -> A.any list -> exn;
  rig : Rig.t option;
      (** The device of the buffers, the program's if none; [Some] in a split
          program ({!Pieces}), whose check lies on one of its devices. *)
}

type lowered = {
  sink : Ops.t option;  (** [None] where no result is stored. *)
  params : Ops.t option array;  (** Each argument's buffer, if it has one. *)
  outs : out array;
  checks : check list;  (** In the program's order. *)
  ok : Ops.t option;
      (** The buffer of one boolean that holds where no check failed, where
          the program checks. *)
  bound : (Ops.t * Rig.Buffer.t) list;  (** The captures' storage. *)
}

(* The storage a scatter combines into ({!Lower_index.scatter}): its buffer,
   the node that holds the target there, and the target's node; or a carry's
   update ({!update}): the carry's storage, the update's state of it, the
   carry's node. And the nodes of what it reads beside the target. *)
type dst = { buf : Ops.t; filled : Ops.t; into : Ops.t; reads : Ops.t list }

(* The form on whose set a call issues its checks: its first argument's, or
   else its first result's. *)
let issued (p : Program.t) (forms : form array) =
  if Array.length forms > 0 then forms.(0)
  else if Array.length p.outputs > 0 then form p.outputs.(0)
  else decline "no value"

(* A run of bytes of another device's memory, its buffer's from [first] on,
   and its copy on the device that reads it: the program's, or in a split
   program the device of the placement that reads it. *)
type upload = {
  src : Rig.Buffer.t;
  first : int;
  length : int;
  copy : Rig.Buffer.t;
}

type state = {
  name : string;
      (** The entry point compiling the program, which a refused capture
          names. *)
  rig : Rig.t;
  device : Ops.device;
  issued : form;  (** {!issued}'s form of the program. *)
  split : bool;
      (** Whether the program is a split one ({!Pieces}), each of its values
          on one device of its own, so that each operation computes on its
          values' device and a placement onto another device copies. *)
  mutable captures : (value * Rig.t * Ops.t) list;
      (** Each constant's node on a device it is read on ({!capture}). *)
  mutable bound : (Ops.t * Rig.Buffer.t) list;
  uploads : upload list ref;
      (** The runs of the constants of other devices, each with its copy on
          the device that reads it, which every lowering of the program
          shares. *)
  views : unit Ops.Tbl.t;
      (** The nodes of the arguments and captures, without their movements:
          views of storage. *)
  dsts : dst Ops.Tbl.t;
      (** The storage each scatter that combines in a kernel of its own
          combines into, by its result's node without reshapes. *)
  updates : dst Ops.Tbl.t;
      (** Each map that may update a loop's carry in place ({!update}): the
          carry's storage, the update's last state, the carry's node and the
          assembly's pieces, by the map's node without reshapes. *)
  mutable places : (Ops.t * Ops.t) list;
      (** Each piece's storage that a kernel of its own writes, with the run
          of its assembly's storage it writes instead ({!assembled}): the
          substitution that a loop's trip and the program each make once. *)
}

let view_of st u = Ops.Tbl.replace st.views (Ops.base u) ()

(* [u] without its reshapes, which keep its elements in C order: a reshape of
   a scatter reads the scatter's storage as it lies, as does a reshape of an
   argument. *)
let rec unshaped u =
  if Ops.op u = Tolk.Op.Reshape then unshaped (Ops.nth u 0) else u

(* The device of a value at [p] in the program's graph. *)
let device_at st p =
  if st.split then Rig.name (Pieces.rig_of p) else st.device

let on_rig st p what =
  if st.split then ()
  else
    match device_of p with
    | Some r when Rig.equal r st.rig -> ()
    | Some r ->
        decline "%s on %s, where the program computes on %s" what (Rig.name r)
          (Rig.name st.rig)
    | None ->
        decline "%s placed at %s, over several devices" what
          (Format.asprintf "%a" Nx.Placement.pp p)

(* [bind st a] is the node of the array [a], bound once as a capture. *)
let bind st (A.Any a) =
  let dt = A.dtype a and l = A.layout a in
  if L.numel l = 0 then zeros dt (Iarray.to_array (L.shape l))
  else
    let first, length = run_bytes dt l in
    let b = A.buffer a in
    let device = Rig.name (A.device a) in
    let buffer, u = storage ~device ~start:(start_at b first) dt l in
    st.bound <- (buffer, Rig.Buffer.view b ~first ~length) :: st.bound;
    view_of st u;
    u

(* The array [a] of another device copied to [rig], once per run of bytes in
   the program, as JAX embeds a constant where its program runs: its run, into
   memory of its own, viewed as [a] views its own. Two constants over one run,
   as a compiled function and one it inlines may keep apart, share the
   copy. *)
let uploaded st rig (A.Any a) =
  let dt = A.dtype a and l = A.layout a in
  if L.numel l = 0 then A.Any a
  else
    let first, length = run_bytes dt l and b = A.buffer a in
    let run u =
      u.src == b && u.first = first && u.length = length
      && Rig.equal (Rig.Buffer.device u.copy) rig
    in
    let copy =
      match List.find_opt run !(st.uploads) with
      | Some u -> u.copy
      | None ->
          let src = Rig.Buffer.view b ~first ~length in
          let copy = Rig.Buffer.create rig length in
          Rig.Buffer.copy ~src ~dst:copy;
          st.uploads := { src = b; first; length; copy } :: !(st.uploads);
          copy
    in
    A.Any (A.v dt (within dt l) copy)

(* The node of a constant on a device it is read on: its one array, bound once
   for each such device. That device is the program's, or in a split program
   the one the constant lies on, or [onto], where a placement puts it whole. A
   constant on another device is uploaded to it once per program, and its copy
   bound. *)
let capture (type v s d) ?onto st (x : (v, s, d) Nx.t) =
  let arrays = Nx.Repr.shards ~by:st.name x in
  match device_of (Nx.placement x) with
  | None ->
      decline "a constant placed at %s, over several devices"
        (Format.asprintf "%a" Nx.Placement.pp (Nx.placement x))
  | Some r -> (
      let at =
        match onto with Some d -> d | None -> if st.split then r else st.rig
      in
      let here (v, d, _) = same v (V x) && Rig.equal d at in
      match List.find_opt here st.captures with
      | Some (_, _, u) -> u
      | None ->
          let a = A.Any (Iarray.get arrays 0) in
          let u = bind st (if Rig.equal r at then a else uploaded st at a) in
          st.captures <- (V x, at, u) :: st.captures;
          u)

(* The bytes of [x], a constant result of another device than the program's,
   where a copy of them makes the result there with no kernel: one array,
   empty or contiguous in C order from a byte boundary. *)
let elsewhere (type v s d) st (x : (v, s, d) Nx.t) =
  let arrays = Nx.Repr.shards ~by:st.name x in
  match device_of (Nx.placement x) with
  | Some r
    when (not st.split) && (not (Rig.equal r st.rig))
         && Iarray.length arrays = 1 ->
      let a = Iarray.get arrays 0 in
      let dt = A.dtype a and l = A.layout a in
      let bit = L.offset l * D.bits dt in
      if L.numel l = 0 then
        Some (Rig.Buffer.view (A.buffer a) ~first:0 ~length:0)
      else if L.is_contiguous l && bit mod 8 = 0 then
        let length = D.bytes dt (L.numel l) in
        Some (Rig.Buffer.view (A.buffer a) ~first:(bit / 8) ~length)
      else None
  | _ -> None

(* Lending

   A result takes the storage of a donated argument it reads at its own index
   along some path: through maps that load it plainly at the map's shape,
   copies, reshapes of C order, bitcasts of one width, placements, a scatter's
   target and a contraction's [init]. Its store then reads each element it
   writes over, and tolk orders every other read of the argument
   ({!Tolk.Schedule.create_schedule}): a kernel that reads the argument as it
   was runs before the store, and a store whose value reads its destination at
   another index is computed into storage of its own first. A result takes as
   well the storage of an argument that nothing reads, whatever it reads itself:
   that store waits for no reader. *)

module Is = Set.Make (Int)

(* The arguments a value reads, those it reads at its own index along some path,
   and those it reads so along every path. Each set holds the next. *)
type reach = { reads : Is.t; own : Is.t; sole : Is.t }

let nothing = { reads = Is.empty; own = Is.empty; sole = Is.empty }

(* A value read by operands each [(r, own)]: of reach [r], at its own index
   where [own]. *)
let combine operands =
  let reads =
    List.fold_left (fun acc (r, _) -> Is.union acc r.reads) Is.empty operands
  in
  let own =
    List.fold_left
      (fun acc (r, own) -> if own then Is.union acc r.own else acc)
      Is.empty operands
  in
  let sole k =
    List.for_all
      (fun (r, own) -> (not (Is.mem k r.reads)) || (own && Is.mem k r.sole))
      operands
  in
  { reads; own; sole = Is.filter sole own }

let contiguous_at shape (f : _ Nx.Prim.form) =
  L.is_contiguous f.layout
  && Iarray.to_array (L.shape f.layout) = Iarray.to_array shape

(* Whether the axis map [p] lists its axes in increasing order. *)
let in_order p =
  let rec go i last =
    i = Iarray.length p
    ||
    let a = Iarray.get p i in
    if a < 0 then go (i + 1) last else a > last && go (i + 1) a
  in
  go 0 (-1)

type reacher = { get : 'v 's 'd. ('v, 's, 'd) Nx.t -> reach }

(* Each operand's reach and whether [op] reads it at its own index. *)
let operand_reaches (type r) rc (op : r Nx.Prim.t) =
  let at : type v s d. (v, s, d) Nx.t -> bool -> reach * bool =
   fun x own -> (rc.get x, own)
  in
  let rest l = List.map (fun (Nx.Prim.Any x) -> at x false) l in
  match op with
  | Map { layout; loads; _ } ->
      List.map
        (fun (l : _ Nx.Prim.load) ->
          match l with
          | Plain x -> at x (contiguous_at (L.shape layout) (Nx.Prim.form x))
          | Padded { x; _ } -> at x false)
        (Iarray.to_list loads)
  | Copy x -> [ at x true ]
  | Move (Reshape _, x) -> [ at x (L.is_contiguous (Nx.Prim.form x).layout) ]
  | Move (Permute p, x) when in_order p ->
      (* An axis map that keeps its axes in order adds or drops axes of one
         element: C order, as a reshape. *)
      [ at x (L.is_contiguous (Nx.Prim.form x).layout) ]
  | Bitcast (dt, x) -> [ at x (D.bits dt = D.bits (Nx.dtype x)) ]
  | Place (_, x) -> [ at x true ]
  | Scatter { idx; updates; into; _ } ->
      [ at idx false; at updates false; at into true ]
  | Contract { init = Some _; _ } ->
      (* Operands [a], [b], then [init], then scales and segments. *)
      let (Operands l) = Nx.Prim.operands op in
      List.mapi (fun i (Nx.Prim.Any x) -> at x (i = 2)) l
  | _ ->
      let (Operands l) = Nx.Prim.operands op in
      rest l

(* [lend ~kept ~reaches ~classes ~results ~arguments] is the argument each
   result takes the storage of, or [-1]. [kept.(j)] is the argument result [j]
   is, or [-1], and [reaches.(j)] its reach. A result and an argument fit where
   they are of one class of the [classes], a dtype, size and placement:
   [results.(j)] is result [j]'s, [-1] where the program computes no such
   result, and [arguments.(k)] argument [k]'s, [-1] where it lends nothing.

   A pair is a result and an argument that fit, where the result is the
   argument, reads it at its own index, or nothing reads the argument. It is
   clean where its store never stages: the result is the argument, reads it at
   its own index alone, or nothing reads the argument. An argument lends once.
   The pairs taken are as many as can be, and among such sets one with the most
   clean pairs. With [n] results, a result costs [0] in a clean pair, [1] in
   another and [n + 2] in none, and the set taken is one of least cost: one more
   pair saves at least [n + 1], more than every clean pair together.

   A result that is an argument keeps it, as some set of least cost does. The
   other results enter one by one, and the set stays of least cost over those
   entered. An entry changes it along the cheapest path from the new result:
   each result on the path takes the argument the one after it had, and the last
   takes a free argument or none, which costs [n + 2]. Results left with none
   are on no later path, since a path reaches a result through the argument it
   holds.

   The arguments nothing reads of a class are one vertex, the class's pool,
   which as many results may hold as it has arguments. Each of them fits every
   result of the class in a clean pair, so which of them a result takes changes
   no cost: a set of least cost over the pool is one over its arguments, which
   go to its holders at the end. A path reaches a full pool's holders through
   it, as it reaches an argument's owner.

   A search finds the cheapest path in order of cost (Dijkstra's), on costs that
   potentials make nonnegative: it counts an edge of cost [c] from [x] to [y] as
   [c + pot x - pot y]. A free argument or a pool with room labels the end as
   the search labels it, and the end goes first among equal distances, so an
   entry ends at the first free leaf or pool it labels at the least distance.
   Each vertex it took then moves its potential by its distance less the end's,
   which keeps every edge's cost nonnegative and touches no other vertex.

   An entry whose result reaches a free leaf or its pool at the least distance
   takes only its own vertex, so a step whose results each do costs time linear
   in their own-index reads. At worst an entry searches its class: its results,
   their own-index edges and its full pool's edges to its holders, [V] vertices
   and [E] edges in time [O ((V + E) log V)], and the class's [n] entries [n]
   times that. *)
let lend ~kept ~reaches ~classes ~results ~arguments =
  let n = Array.length reaches and m = Array.length arguments in
  let lent = Array.make n (-1) and owner = Array.make m (-1) in
  let fits k j = arguments.(k) >= 0 && arguments.(k) = results.(j) in
  let take j k =
    lent.(j) <- k;
    owner.(k) <- j
  in
  let keep j k = if k >= 0 && owner.(k) < 0 && fits k j then take j k in
  Array.iteri keep kept;
  let held = Array.map (fun j -> j >= 0) owner in
  let read = Array.make m false in
  Array.iter (fun r -> Is.iter (fun k -> read.(k) <- true) r.reads) reaches;
  let pooled k = arguments.(k) >= 0 && (not read.(k)) && not held.(k) in
  (* Each pool's room, and the results it holds: [holders.(c)] up to
     [count.(c)], result [j] at [slot.(j)], or [-1] where it holds none. *)
  let room = Array.make classes 0 in
  for k = 0 to m - 1 do
    if pooled k then room.(arguments.(k)) <- room.(arguments.(k)) + 1
  done;
  let holders = Array.map (fun r -> Array.make r 0) room in
  let count = Array.make classes 0 and slot = Array.make n (-1) in
  let hold c j =
    holders.(c).(count.(c)) <- j;
    slot.(j) <- count.(c);
    count.(c) <- count.(c) + 1
  in
  let release c j =
    let last = holders.(c).(count.(c) - 1) in
    holders.(c).(slot.(j)) <- last;
    slot.(last) <- slot.(j);
    slot.(j) <- -1;
    count.(c) <- count.(c) - 1
  in
  (* The vertices: result [j] is [j], argument [k] is [n + k], class [c]'s pool
     [n + m + c], and every path ends at [stop]. *)
  let pool c = n + m + c and stop = n + m + classes in
  let none = n + 2 in
  let cost j k = if Is.mem k reaches.(j).sole then 0 else 1 in
  let v = stop + 1 in
  let pot = Array.make v 0 and dist = Array.make v 0 in
  let before = Array.make v (-1) in
  (* A vertex is labelled in search [s] where [seen] is [s], and taken where
     [taken] is; [order] lists the vertices taken. *)
  let search = ref 0 in
  let seen = Array.make v 0 and taken = Array.make v 0 in
  let order = Array.make v 0 and ntaken = ref 0 in
  (* The queue: a binary heap, [at.(x)] vertex [x]'s place in it. The end goes
     first among equal distances. *)
  let heap = Array.make v 0 and size = ref 0 and at = Array.make v 0 in
  let first x y =
    dist.(x) < dist.(y)
    || (dist.(x) = dist.(y) && (x = stop || (y <> stop && x < y)))
  in
  let put i x =
    heap.(i) <- x;
    at.(x) <- i
  in
  let rec up i =
    let p = (i - 1) / 2 in
    if i > 0 && first heap.(i) heap.(p) then begin
      let x = heap.(i) in
      put i heap.(p);
      put p x;
      up p
    end
  in
  let rec down i =
    let l = (2 * i) + 1 in
    if l < !size then begin
      let c =
        if l + 1 < !size && first heap.(l + 1) heap.(l) then l + 1 else l
      in
      if first heap.(c) heap.(i) then begin
        let x = heap.(i) in
        put i heap.(c);
        put c x;
        down c
      end
    end
  in
  let pop () =
    let x = heap.(0) in
    decr size;
    if !size > 0 then begin
      put 0 heap.(!size);
      down 0
    end;
    x
  in
  (* [ends y] holds where [y] is a free argument or a pool with room. *)
  let ends y =
    (y >= n && y < n + m && owner.(y - n) < 0)
    || (y >= n + m && y < stop && count.(y - n - m) < room.(y - n - m))
  in
  (* [label y d x] reaches [y] at distance [d] from [x]. A vertex that ends a
     path labels the end through it at once, so the end, first among equal
     distances, is taken before the vertices that tie with it. *)
  let rec label y d x =
    if taken.(y) <> !search && (seen.(y) <> !search || d < dist.(y)) then begin
      dist.(y) <- d;
      before.(y) <- x;
      if seen.(y) <> !search then begin
        seen.(y) <- !search;
        put !size y;
        incr size
      end;
      up at.(y);
      if ends y then label stop (d + pot.(y) - pot.(stop)) y
    end
  in
  (* [edge x c y] labels [y] through an edge of cost [c] from [x], taken. *)
  let edge x c y = label y (dist.(x) + c + pot.(x) - pot.(y)) x in
  let from = ref 0 in
  let argument k =
    let r = !from in
    if fits k r && (not held.(k)) && lent.(r) <> k then edge r (cost r k) (n + k)
  in
  (* A result's edges go to the arguments it may take, to its pool and to the
     end; an argument's to its owner, or to the end where it is free; a pool's
     to its holders, or to the end where it has room. *)
  let from_result x =
    let c = results.(x) in
    from := x;
    Is.iter argument reaches.(x).own;
    if room.(c) > 0 && slot.(x) < 0 then edge x 0 (pool c);
    edge x none stop
  in
  let from_argument x =
    match owner.(x - n) with
    | -1 -> edge x 0 stop
    | o -> edge x (-cost o (x - n)) o
  in
  let from_pool x =
    let c = x - n - m in
    if count.(c) < room.(c) then edge x 0 stop
    else
      for i = 0 to count.(c) - 1 do
        edge x 0 holders.(c).(i)
      done
  in
  let visit x =
    if x < n then from_result x
    else if x < n + m then from_argument x
    else from_pool x
  in
  (* [step x y] changes the set along a path's edge from [x] to [y]: a result
     takes an argument or room in its pool, or ends with none, and a pool's
     holder leaves it. *)
  let step x y =
    if x < n && y < n + m then take x (y - n)
    else if x < n then begin
      lent.(x) <- -1;
      if y < stop then hold (y - n - m) x
    end
    else if x >= n + m && y < n then release (x - n - m) y
  in
  (* [shift y] changes the set along the path that reaches [y]. *)
  let rec shift y =
    let x = before.(y) in
    if x >= 0 then begin
      step x y;
      shift x
    end
  in
  let enter j =
    incr search;
    size := 0;
    ntaken := 0;
    label j 0 (-1);
    let rec go () =
      let x = pop () in
      taken.(x) <- !search;
      order.(!ntaken) <- x;
      incr ntaken;
      if x <> stop then begin
        visit x;
        go ()
      end
    in
    go ();
    let d = dist.(stop) in
    for i = 0 to !ntaken - 1 do
      let x = order.(i) in
      pot.(x) <- pot.(x) + dist.(x) - d
    done;
    shift stop
  in
  for j = 0 to n - 1 do
    if results.(j) >= 0 && lent.(j) < 0 then enter j
  done;
  (* Each pool's arguments go to its holders. *)
  let free = Array.make classes [] in
  for k = m - 1 downto 0 do
    if pooled k then free.(arguments.(k)) <- k :: free.(arguments.(k))
  done;
  for j = 0 to n - 1 do
    if slot.(j) >= 0 then
      match free.(results.(j)) with
      | k :: rest ->
          free.(results.(j)) <- rest;
          take j k
      | [] -> ()
  done;
  lent

(* Assignments

   A lent result is an assignment to its argument's storage, as tinygrad's
   assign is: every other value of the program that reads it, a result or a
   check, reads that storage once it is stored. A kernel that reads an argument
   as it was runs before the store over it, and one that reads a stored result
   runs after that store: tolk finds the order of the stores in which both hold.
   A momentum step has one: the velocity's store reads the parameters as they
   were, and the parameters' store reads the velocity where it was stored. Two
   results that each read the other's argument as it was have none: tolk copies
   one argument before its store. No test here looks for such a cycle, since
   only tolk knows which reads share a kernel.

   A scatter that combines in a kernel of its own combines into the storage of
   the result it is: its argument's, where it takes one, whose store is then the
   scatter's kernel, and which writes only the updates where the target is the
   argument itself; otherwise fresh storage, which the result keeps, once
   ({!Lower_index.scatter}). *)

type assigned = {
  stored : Ops.t option array;  (** Each lent result's storage, stored. *)
  read : int -> Ops.t -> Ops.t;
      (** [read j u] is the node [u] of result [j], or of a check where [j] is
          [-1], reading each lent result but [j] from its storage. *)
}

(* [assign ~nodes ~store ~view lent] is the assignments of the results [lent]
   lends to: [nodes.(j)] is result [j]'s node, [None] where no kernel computes
   it, as for an argument kept; [store j k u] stores [u], result [j]'s value,
   over argument [k]'s storage, and [view j s] reads result [j] from the storage
   once [s] stored it. *)
let assign ~nodes ~store ~view lent =
  let n = Array.length nodes in
  let assigned j = lent.(j) >= 0 && Option.is_some nodes.(j) in
  let node j = Option.get nodes.(j) in
  let stored = Array.make n None in
  (* [u] reading each lent result it reaches but [self] from its storage; of
     two lent results of one node, the later reads the earlier's. *)
  let rec read self u =
    let slice = lazy (Ops.backward_slice ~calls:Skip u) in
    let reached i =
      let w = node i in
      if w == u then i < self || not (self >= 0 && assigned self)
      else Ops.Nodes.mem w (Lazy.force slice)
    in
    let pairs =
      List.filter_map
        (fun i ->
          if i <> self && assigned i && reached i then
            Some (node i, view i (store_of i))
          else None)
        (List.init n Fun.id)
    in
    Ops.substitute ~calls:Skip ~pass:Once u pairs
  and store_of j =
    match stored.(j) with
    | Some s -> s
    | None ->
        let s = store j lent.(j) (read j (node j)) in
        stored.(j) <- Some s;
        s
  in
  for j = 0 to n - 1 do
    if assigned j then ignore (store_of j)
  done;
  { stored; read }

(* Programs

   A program lowers equation by equation into an environment of its own: each
   variable's node and its reach. A construct whose programs compute where it is
   called, a call, a remat, a custom rule's primal and a linear call's function,
   lowers its program into an environment whose parameters are its operands'
   nodes.

   A scan lowers to one loop ([repeat]) over its trips, calling its step once
   per trip. The parts of the step that read no trip's parameter are computed
   once, before the loop. A construct's totals start at its seeds, or at the
   identity where it has none ([starts]), and are carried from trip to trip.
   Their values after the last trip are its sums, among its results. A stopped
   scan's loop continues while its flag is false and no check has failed, a flag
   the engine reads before each trip. A loop still running after its trips fails
   a check of the program. Each check a trip makes, a nested loop's included, is
   carried across trips, so the loop keeps each check's first failure and its
   data, which become the program's checks. *)

type env = {
  p : Program.t;
  carried : int;
      (** The leading parameters a loop's step carries, each to the output at
          its index: none outside a step. *)
  donated : bool array;
      (** Whether each parameter is a donated argument of the program:
          none's but the program's own. *)
  nodes : Ops.t option array;
  reaches : reach array;
  readers : int array;
      (** How many operands of the program's equations read each variable
          ({!read_counts}). *)
  shared : bool array;
  live : bool array;
      (** Whether a run reads each variable ({!Program.live}). *)
  typed : bool array;
  drawn : bool array;
  windows : bool array;
      (** Whether each variable is a window that a move or a loop's
          coordinates read at a start its call passes ({!windows}). Empty in a
          program that is not split. *)
}

let slot (p : Program.t) x =
  match Nx.Prim.payload p.owner x with Some (Var n) -> n | _ -> -1

(* Each operand's variable and whether [op] may read one of its elements more
   than once: a map's load that broadcasts it, a broadcast or a window, and,
   taken as so, every operand of an operation other than a map or a movement. *)
let repeated (type r) (p : Program.t) (op : r Nx.Prim.t) =
  let at x repeats = (slot p x, repeats) in
  match op with
  | Map { layout; loads; _ } ->
      let n = Iarray.fold_left ( * ) 1 (L.shape layout) in
      List.map
        (fun (l : _ Nx.Prim.load) ->
          match l with
          | Plain x -> at x (Array.fold_left ( * ) 1 (Nx.shape x) < n)
          | Padded { x; _ } -> at x true)
        (Iarray.to_list loads)
  | Move ((Broadcast _ | Window _), x) -> [ at x true ]
  | Move (_, x) -> [ at x false ]
  | Copy x -> [ at x false ]
  | Bitcast (_, x) -> [ at x false ]
  | Place (_, x) -> [ at x false ]
  | _ ->
      let (Operands l) = Nx.Prim.operands op in
      List.map (fun (Nx.Prim.Any x) -> at x true) l

(* [each_read p f] is [f n repeats] for each operand of each of [p]'s equations,
   [n] its variable and [repeats] whether the equation may read one of its
   elements more than once ({!repeated}), as a construct may. An operand named
   twice is read twice: an assembly of a value at two regions reads it twice. *)
let each_read (p : Program.t) f =
  Array.iter
    (function
      | Program.Op { op; _ } ->
          List.iter (fun (n, repeats) -> f n repeats) (repeated p op)
      | Do { c; _ } ->
          List.iter
            (fun (Program.V x) -> f (slot p x) true)
            (Program.operands c))
    p.eqns

(* [read_counts p] is, for each variable of [p], how many operands of its
   equations read it, and whether it is read more than once: by two operands, or
   by one that reads an element more than once or a construct. *)
let read_counts (p : Program.t) =
  let readers = Array.make p.slots 0 and shared = Array.make p.slots false in
  let read n repeats =
    if n >= 0 then begin
      readers.(n) <- readers.(n) + 1;
      if repeats || readers.(n) > 1 then shared.(n) <- true
    end
  in
  each_read p read;
  (readers, shared)

(* Whether each variable of [p] is a window that a placement reads, or a
   window of a creation, a map that reads no operand, as a loop's coordinates
   over a window are ({!Pieces}). A program's own window of a creation is one
   too: its start is then a variable its call passes, the same value. *)
let windows (p : Program.t) =
  let sliced = Array.make p.slots false and read = Array.make p.slots false in
  let created = Array.make p.slots false in
  Array.iter
    (function
      | Program.Op { op = Move (Slice _, x); base; _ } ->
          let n = slot p x in
          sliced.(base) <- true;
          if n >= 0 && created.(n) then read.(base) <- true
      | Op { op = Map { loads; _ }; base; _ } when Iarray.length loads = 0 ->
          created.(base) <- true
      | Op { op = Place (_, x); _ } ->
          let n = slot p x in
          if n >= 0 then read.(n) <- true
      | Op _ | Do _ -> ())
    p.eqns;
  Array.map2 ( && ) sliced read

let env_of ~split ?(carried = 0) ?donated ?live (p : Program.t) =
  let readers, shared = read_counts p in
  let all () = Array.make (Array.length p.outputs - Array.length p.adds) true in
  {
    p;
    carried;
    donated =
      Option.value donated ~default:(Array.make (Array.length p.params) false);
    nodes = Array.make p.slots None;
    reaches = Array.make p.slots nothing;
    live =
      (match live with Some l -> l | None -> Program.live p ~outputs:(all ()));
    readers;
    shared;
    typed = Narrow.typed p;
    drawn = Array.make p.slots false;
    windows = (if split then windows p else [||]);
  }

let var env x = slot env.p x

let node st env x =
  match var env x with
  | n when n >= 0 -> Option.get env.nodes.(n)
  | _ -> capture st x

let reach env x =
  match var env x with n when n >= 0 -> env.reaches.(n) | _ -> nothing

(* The checks a program makes: the index of each one's first failure and its
   data there, and what each reads, in the program's order, newest first. *)
type made = {
  shape : int array;
  first : Ops.t;
  data : (D.any * Ops.t) list;
  fail : int array -> A.any list -> exn;
  rig : Rig.t option;  (** [first]'s and [data]'s device, else the program's. *)
}

(* The checks a program makes, in order, newest first, what they read, and
   whether one has failed so far: [1] where one has, [0] otherwise, as an
   [int64] of one element. An iterate runs on only while none has, as the
   steps written out stop at the first failure. *)
type checks = {
  mutable made : made list;
  mutable read : reach list;
  mutable failed : Ops.t;
}

let int64 n =
  let c = Ops.const ~dtype:Int64 (`Int (Tolk.Bigint.of_int n)) in
  Shape.reshape c (ints [ 1 ])

let int32 n =
  let c = Ops.const ~dtype:Int32 (`Int (Tolk.Bigint.of_int n)) in
  Shape.reshape c (ints [ 1 ])

let fresh_checks failed = { made = []; read = []; failed }

(* [u] on [d]: a copy where it lies on another device. *)
let moved u d =
  match Ops.device u with
  | Some d' when not (String.equal d' d) -> Ops.copy_to_device u d
  | Some _ | None -> u

(* [m] made, after the checks [cs] holds, its flag brought to [home]'s device
   where it lies on another, only the flag moved ({!Pieces}). *)
let note ?home cs (m : made) =
  let count = int64 (numel m.shape) in
  let failing = Ops.where (Ops.lt m.first count) (int64 1) (int64 0) in
  let failing =
    match home with None -> failing | Some d -> moved failing d
  in
  cs.failed <- Ops.maximum cs.failed failing;
  cs.made <- m :: cs.made

(* The first failure of [ok], a boolean node of [n] elements: the least index
   whose flag is false, or [n]. It is stored: the check's data, the failed flag
   and a loop's carries read it, and each would otherwise compute the reduction
   again, with all that [ok] computes, such as a log density at every
   candidate. *)
let first_failure n ok =
  let index = Shape.arange ~dtype:Int64 n in
  let count = Shape.const_like index (`Int (Tolk.Bigint.of_int n)) in
  let masked = Ops.where (Ops.ne ok (uint8 ok 0)) count index in
  Ops.contiguous
    (Shape.reshape
       (List.hd
          (Lower_reduce.reduce
             Nx_kernel.(Monoid Min)
             [ 0 ] ~src:(D.Any D.Int64) (D.Any D.Int64) masked))
       (ints [ 1 ]))

(* The check that [ok], a boolean node of one element, holds, raising
   [failure] otherwise. *)
let raises cs ok failure =
  let first = first_failure 1 (Shape.reshape ok (ints [ 1 ])) in
  note cs
    {
      shape = [| 1 |];
      first;
      data = [];
      fail = (fun _ _ -> failure ());
      rig = None;
    }

(* [f ()], a call into tolk, declining where tolk finds a kernel its device
   cannot compute ({!Tolk.Device.Uncomputable}), as on a host that rig links no
   host code for: nothing compiled runs there, so the program evaluates. *)
let tolk f =
  match f () with
  | v -> v
  | exception Tolk.Device.Uncomputable { reason; _ } -> decline "%s" reason

let check st cs env (type d e) (ok : (bool, _, d) Nx.t)
    (data : (d, e) Nx.Prim.data) (fail : int array -> e -> exn) =
  (* The call's check raises at a wait on the set it is issued on, and an
     eager check at a wait on its flags' set. *)
  let (F at) = st.issued in
  if Option.is_none (Nx.Placement.same (Nx.Prim.form ok).placement at.placement)
  then decline "a check on another set than the program's";
  let shape = Nx.shape ok in
  let n = numel shape in
  cs.read <- reach env ok :: cs.read;
  if n > 0 then begin
    let flat (type v s) (dt : (v, s) D.t) u =
      Shape.reshape u (Arith.dims (D.Any dt) [| n |])
    in
    let first = first_failure n (flat Nx.bool (node st env ok)) in
    let rec walk : type e.
        (d, e) Nx.Prim.data -> (D.any * Ops.t) list * (A.any list -> e) =
      function
      | [] -> ([], fun _ -> ())
      | x :: rest ->
          cs.read <- reach env x :: cs.read;
          let dt = Nx.dtype x in
          let at =
            Lower_index.gather (D.Any dt) ~axis:0 first (flat dt (node st env x))
          in
          let others, rest = walk rest in
          let read = function
            | a :: tl -> (A.get (A.expect dt a) (Iarray.of_list [ 0 ]), rest tl)
            | [] -> invalid_arg "Rune.jit: a check's data"
          in
          ((D.Any dt, at) :: others, read)
    in
    let data, read = walk data in
    (* A split program's check lies on one of its devices ({!Pieces}): its
       position and data stay there, read on failure, and only its flag
       reaches the program's device. *)
    let rig =
      if st.split then Some (Pieces.rig_of (Nx.placement ok)) else None
    in
    note ~home:st.device cs
      { shape; first; data; fail = (fun i a -> fail i (read a)); rig }
  end

(* Whether variable [base] is the next value of the loop's carry, variable
   [v]. *)
let is_next env base v =
  let next j =
    let (V y) = env.p.outputs.(j) in
    env.p.params.(j) = v && var env y = base
  in
  List.exists next (List.init env.carried Fun.id)

(* Whether a scatter's result, variable [base], may take its target [into]'s
   own storage, where it writes only its updates: where [into] is a loop's
   carry and the result its next value, or [into] a donated argument and the
   result one of the program's. The scatter then combines into fresh storage
   filled with [into], which the loop ({!repeat}) or lending ({!lend})
   replaces by [into]'s own where their rules let the result take it. *)
let may_take env base into =
  let v = var env into in
  let donated k = env.donated.(k) && env.p.params.(k) = v in
  let output (Program.V y) = var env y = base in
  v >= 0
  && (is_next env base v
     || List.exists donated (List.init (Array.length env.donated) Fun.id)
        && Array.exists output env.p.outputs)

(* The device [op] computes on: its result's. *)
let op_rig st (type r) (op : r Nx.Prim.t) =
  match op with
  | _ when not st.split -> st.rig
  | Place (q, _) -> Pieces.rig_of q
  | Map { at = Some q; _ } -> Pieces.rig_of q
  | Reduce { at = Some q; _ } -> Pieces.rig_of q
  | Scan { at = Some q; _ } -> Pieces.rig_of q
  | _ -> (
      match Nx.Prim.operands op with
      | Nx.Prim.Operands (Nx.Prim.Any x :: _) -> Pieces.rig_of (Nx.placement x)
      | Nx.Prim.Operands [] -> st.rig)

(* [u], of [x]'s dtype, at the window [rs] of [x] that a move or a loop's
   coordinates read ({!windows}), each start of an axis it does not keep whole
   a variable, named by its bound, bound to that start: each device's call
   passes its own start, so a device's move of a window, and a kernel that
   reads it, is the program of every device's of its shape, wherever its
   window starts. *)
let moving x (rs : A.Move.range array) u =
  let s = Nx.shape x in
  let axis i (r : A.Move.range) =
    if r.count = s.(i) then None
    else
      let last = s.(i) - r.count in
      let v =
        Ops.variable
          (Printf.sprintf "window%d" last)
          (Tolk.Dtype.Value.of_int 0)
          (Tolk.Dtype.Value.of_int last)
      in
      let start = Shape.bind v (Tolk.Dtype.Value.of_int r.start) in
      Some (Ops.Sym start, Ops.Sym Ops.O.(start + int r.count))
  in
  let bounds = Array.to_list (Array.mapi axis rs) in
  let d = D.Any (Nx.dtype x) in
  Arith.of_parts d (List.map (fun u -> Shape.shrink u bounds) (Arith.parts d u))

(* Assemblies

   An assembly whose pieces over its background, the fill or a first piece that
   covers it, share no element and are each a view of storage or a constant, is
   a selection ({!Lower_index.assemble}) in its reader's kernel: each element
   loads at most two values and computes only its background, on any device: a
   split program's assembly lies on one device, its pieces another device holds
   copied there, and a copy is no view. The selection is a value as any other,
   which tolk stores where its readers' copies of it pass the bounds it sets
   ({!Tolk.Rangeify.get_kernel_graph}), as a selection read at two positions of
   one kernel, or by two kernels, of 48 pieces is. Pieces over the fill that
   tile the value, each computed into its region of the storage ({!lands}), are
   the exception: the storage holds no more than the pieces would, and a result
   takes it as its own, where it would copy a selection beside the pieces. Every
   other assembly is storage of its own, and an assembly a loop's trip stacks is
   that storage in its row of the stacked output ({!repeat}). A selection over a
   piece that computes would compute it at every element of the fill, and over
   two pieces or more each piece at elements it does not hold, unless tolk's
   heuristic folds the masks away: a stack of 64 rows of sines computed 64 sines
   an element. Pieces that share an element would load each at it. Storage's
   cost is a write and a read of the result, and a kernel a piece; a
   selection's, a test of each piece's region at each element of each reader. On
   the host, callgrind's instructions a call of the exponential of a [[64;
   16384]] float32 argument's blocks of rows reversed: 17.5 million selected
   against 26.0 stored at 2 blocks, 42.1 against 77.8 at 16; of [[256; 64]] by
   rows, 459 million against 1,276.

   The storage holds first a piece that covers the value, where one does.
   Then the pieces: the stores of those whose regions meet no earlier one's
   are of one state, which tolk runs as one launch, and a piece whose region
   may meet an earlier one's is stored in a later state, so that the later
   piece's elements stand, as {!Lower_index.assemble} states. A state's pieces
   are its proof that its stores write disjoint elements: {!states} placed
   them apart, step for step, which the schedule cannot read off their
   regions ({!Ops.after_disjoint}). Where no piece covers the value, the fill is stores of the regions no piece holds
   ({!complement}), in the first state, so that no element is written twice:
   a fill under the pieces would be a pass of its own over the whole value.
   A piece by steps leaves elements between its steps, so where one does,
   the fill is a state of its own over the whole value, before the pieces.

   On one GPU the threads of a group write neighbouring elements of a store
   at once, which memory takes as one transaction where they lie together. A
   stack along the minor axis, each piece one element along the last axis
   longer than one, would write one element every [p] in each store: its
   storage holds that axis first ({!order}), each piece's store writes a run,
   and the value is a permuted view of the storage, which its readers read
   as any view and a result copies into its own. On an RTX 5000 Ada, the
   launch of four pieces of [[4096; 64]] stacked along their last axis took
   24.6 us written in place and 11.3 permuted, and of 16 pieces of [[65536]]
   35.8 written in place against 8.2 permuted, the result's copy 8.7 more.
   On the host a store writes its elements one by one either way, and the
   copy is a pass more.

   Each store writes exactly its piece's
   elements, a region by steps through a view of the storage that keeps
   every step-th element, a reversed one through a flip, and reads one piece,
   which its last reader frees; a piece copied from another device is copied
   into its region. A copy into a region of the buffer that is a run of its
   elements lands in place. Every other store of a region of steps of one
   starts it, along each axis it does not cover, at a multiple of the step
   at which the pieces of its shape start, a variable bound to that multiple:
   each store, or each device's call, passes its own, as a move's window's
   start ({!moving}), so pieces of one shape are one program wherever they
   lie, and their kernel knows of a start what all of theirs share, its
   alignment included. *)

open Region

let dense b = Array.for_all (fun a -> a.step = 1) b
let elements b = Array.fold_left (fun k a -> k * a.count) 1 b

(* Whether a piece's region holds an element. *)
let holds ((rs : A.Move.range iarray), _) =
  Iarray.for_all (fun (r : A.Move.range) -> r.count > 0) rs

(* Whether the region [b] holds each element of a value of shape [s]. *)
let covers s b =
  Array.for_all2 (fun a n -> a.first = 0 && a.count = n && a.step = 1) b s

(* Whether the regions [bs] share no element. *)
let rec apart = function
  | [] -> true
  | b :: rest -> List.for_all (fun c -> not (meet b c)) rest && apart rest

(* Whether the regions [bs] hold each element of a value of shape [s] once. *)
let tile s bs =
  apart bs && List.fold_left (fun k b -> k + elements b) 0 bs = numel s

(* The regions of a value of shape [s] that no region of [bs] holds, all of
   them dense: the value less each region in turn, a region [b] less a region
   [c] it meets being, along each axis in turn, the parts of [b] before and
   after [c], over [b]'s span of the axes after it and [c]'s of those before:
   at most two regions an axis. *)
let complement s bs =
  let less c b =
    if not (meet b c) then [ b ]
    else
      let rec cut i b parts =
        if i = Array.length b then parts
        else
          let x = b.(i) and y = c.(i) in
          let lo = max x.first y.first in
          let hi = min (x.first + x.count) (y.first + y.count) in
          let along first count =
            let b = Array.copy b in
            b.(i) <- { first; count; step = 1; back = false };
            b
          in
          let parts =
            if lo > x.first then along x.first (lo - x.first) :: parts
            else parts
          in
          let parts =
            if hi < x.first + x.count then
              along hi (x.first + x.count - hi) :: parts
            else parts
          in
          cut (i + 1) (along lo (hi - lo)) parts
      in
      cut 0 b []
  in
  let value =
    Array.map (fun n -> { first = 0; count = n; step = 1; back = false }) s
  in
  List.fold_left (fun rest c -> List.concat_map (less c) rest) [ value ] bs

(* The pieces [ps], each a region and its node, in states, in order: each
   piece in the state after the latest that holds a piece it may meet, so
   that no two pieces of a state meet. *)
let states ps =
  let placed =
    List.fold_left
      (fun placed ((b, _) as p) ->
        let later k (j, (c, _)) = if meet b c then max k (j + 1) else k in
        (List.fold_left later 0 placed, p) :: placed)
      [] ps
  in
  let n = List.fold_left (fun n (k, _) -> max n (k + 1)) 0 placed in
  List.init n (fun k ->
      List.rev
        (List.filter_map (fun (j, p) -> if j = k then Some p else None) placed))

(* The pieces [ps] that hold an element, from the last that covers a value of
   shape [s] on: it hides the pieces before it. *)
let visible s ps =
  let ps = List.filter holds ps in
  let rec from = function
    | [] -> None
    | p :: rest -> (
        match from rest with
        | Some _ as l -> l
        | None -> if covers s (axes (fst p)) then Some (p :: rest) else None)
  in
  Option.value (from ps) ~default:ps

(* Whether [u] is a constant: a view of one, or of its conversion, as
   [Nx.zeros_like] of a float makes. *)
let rec constant u =
  let b = Ops.base u in
  match Ops.op b with
  | Tolk.Op.Const -> true
  | Cast | Bitcast -> constant (Ops.nth b 0)
  | _ -> false

(* Whether [u] reads storage as it lies or is a constant: a view of an
   argument or a capture, of storage rune states (an assembly's, a scatter's,
   a stored value's), or of a bitcast of one. *)
let rec viewed st u =
  let b = Ops.base u in
  constant u
  || Ops.Tbl.mem st.views b
  ||
  match Ops.op b with
  | Tolk.Op.Param | Buffer | After | Stage -> true
  | Bitcast -> viewed st (Ops.nth b 0)
  | _ -> false

(* Whether the visible pieces [ps] of an assembly of shape [s] are a selection:
   those over the first where it covers [s] are views that share no element,
   unless they tile [s] and [placed] computes each into its region of the
   assembly's storage, which then holds no more than the pieces would. *)
let selects st s ps ~placed =
  let covered, over =
    match ps with
    | p :: rest when covers s (axes (fst p)) -> (true, rest)
    | ps -> (false, ps)
  in
  let regions = List.map (fun (r, _) -> axes r) over in
  List.for_all (fun (_, u) -> viewed st u) over
  && apart regions
  && (covered || over = [] || not (tile s regions && List.for_all placed over))

(* Whether the region [b] of a value of shape [s] is a run of its elements:
   one element along each axis before some axis, all of each after it. *)
let run s b =
  let n = Array.length s in
  let rec whole k = k = n || (b.(k).count = s.(k) && whole (k + 1)) in
  let rec ones k =
    k = n || if b.(k).count = 1 then ones (k + 1) else whole (k + 1)
  in
  ones 0

(* The step of the starts of the regions [bs] of [b]'s shape along each
   axis, [b]'s own among them: the greatest divisor of them all, [0] where
   all start at [0]. *)
let steps bs b =
  let shape b = Array.map (fun a -> (a.count, a.step)) b in
  let alike = List.filter (fun c -> shape c = shape b) bs in
  Array.mapi
    (fun i a -> List.fold_left (fun g c -> gcd g c.(i).first) a.first alike)
    b

(* The bounds of the region [b] of steps of one in a value of shape [s] along
   each axis: [first] to [first + count] where it covers the axis or [fixed],
   else [k step] to [k step + count] for the start's [step] ({!steps}) and a
   variable [k], named by the axis, the step and its bound, bound to
   [first / step]. *)
let region ~fixed ~step s b =
  let axis i a =
    let n = a.count in
    if fixed || n = s.(i) || step.(i) = 0 then
      Some (Ops.Int a.first, Ops.Int (a.first + n))
    else
      let last = (s.(i) - n) / step.(i) in
      let k =
        Ops.variable
          (Printf.sprintf "region%d_%d_%d" i step.(i) last)
          (Tolk.Dtype.Value.of_int 0)
          (Tolk.Dtype.Value.of_int last)
      in
      let k = Shape.bind k (Tolk.Dtype.Value.of_int (a.first / step.(i))) in
      let start = Ops.O.(k * int step.(i)) in
      Some (Ops.Sym start, Ops.Sym Ops.O.(start + int n))
  in
  List.mapi axis (Array.to_list b)

(* [stepped v s b] is the elements of the region [b] by steps of [v], a value
   of shape [s] and maybe a trailing axis of parts: along each axis of a step
   [m] past one, a window of [count m] elements that starts at the region's
   first, or ends at the axis's end where it would pass it, read as two axes
   [[count; m]] of which one index is kept. Each window fits in its axis:
   [count m <= s] ({!fitting}). *)
let stepped v s b =
  let r = Array.length b in
  let skip a n = max 0 (a.first + (a.count * a.step) - n) in
  let window i a =
    if a.step = 1 then Some (Ops.Int a.first, Ops.Int (a.first + a.count))
    else
      let start = a.first - skip a s.(i) in
      Some (Ops.Int start, Ops.Int (start + (a.count * a.step)))
  in
  let trailing = List.init (Shape.ndim v - r) (fun _ -> None) in
  let rest = List.filteri (fun j _ -> j >= r) (Shape.shape v) in
  let windowed =
    Shape.shrink v (List.mapi window (Array.to_list b) @ trailing)
  in
  let split a = if a.step = 1 then [ a.count ] else [ a.count; a.step ] in
  let split = List.concat_map split (Array.to_list b) in
  let kept i a =
    if a.step = 1 then [ None ]
    else
      let k = skip a s.(i) in
      [ None; Some (Ops.Int k, Ops.Int (k + 1)) ]
  in
  let kept = List.concat (List.mapi kept (Array.to_list b)) in
  let u = Shape.reshape windowed (ints split @ rest) in
  let u = Shape.shrink u (kept @ trailing) in
  Shape.reshape u (ints (Array.to_list (Array.map (fun a -> a.count) b)) @ rest)

(* [fitting s (b, u)] is the region [b] of a value of shape [s] and its node
   [u], ascending, as regions whose windows by steps fit in [s]: along an
   axis of a step [m] where [count m] exceeds the axis, its last element
   apart. *)
let rec fitting s (b, u) =
  let over i = b.(i).step > 1 && b.(i).count * b.(i).step > s.(i) in
  match List.find_opt over (List.init (Array.length b) Fun.id) with
  | None -> [ (b, u) ]
  | Some i ->
      let a = b.(i) and n = Shape.ndim u in
      let along lo hi =
        let at j = if j = i then Some (Ops.Int lo, Ops.Int hi) else None in
        Shape.shrink u (List.init n at)
      in
      let head = Array.copy b and last = Array.copy b in
      let k = a.count - 1 in
      head.(i) <- { a with count = k; step = (if k = 1 then 1 else a.step) };
      last.(i) <-
        { a with first = a.first + (k * a.step); count = 1; step = 1 };
      fitting s (head, along 0 k) @ fitting s (last, along k a.count)

(* The axes of the storage of an assembly of shape [s] and visible pieces
   [ps], in order: where the pieces are a stack along the minor axis, the
   last longer than one, after another (each holds one element along it and
   together they hold each element once), that axis first. *)
let order s ps =
  let all = List.init (Array.length s) Fun.id in
  let rec minor k = if k < 0 || s.(k) > 1 then k else minor (k - 1) in
  let m = minor (Array.length s - 1) in
  if
    m > 0
    && List.for_all (fun (b, _) -> b.(m).count = 1) ps
    && tile s (List.map fst ps)
  then m :: List.filter (( <> ) m) all
  else all

(* The index of the region [b]'s first element in a value of shape [s], in C
   order. *)
let first s b =
  let stride = ref 1 and at = ref 0 in
  for i = Array.length s - 1 downto 0 do
    at := !at + (b.(i).first * !stride);
    stride := !stride * s.(i)
  done;
  !at

(* Whether storage of shape [s] and dtype [dt], permuted or not, holds the
   region [b] as a run a kernel can write in place: dense, not reversed,
   starting on 16 bytes, one storage element an element. [b]'s first element is
   in the value's C order, the storage's only where it is not permuted: a
   permuted assembly's piece of one element along each axis to its minor one
   would get another run. A dtype of two parts holds twice [numel s], and its
   pieces are no runs. *)
let lands ~permuted (type v s) (dt : (v, s) D.t) s b =
  (not permuted)
  && parts dt = 1
  && dense b && run s b
  && (not (Array.exists (fun a -> a.back) b))
  && first s b * D.bytes dt 1 mod alignment = 0

(* Whether an assembly of shape [s] of the pieces [ps] is stored permuted
   ({!order}), as a program on one GPU stores a stack along the minor axis. *)
let permutes ~one_gpu s ps =
  one_gpu && order s ps <> List.init (Array.length s) Fun.id

(* [assembled ~device ~one_gpu ~fresh ~place dt fill shape pieces] is the
   node of the assembly of [dt] and [shape] of its visible [pieces]
   ({!visible}), each a region and its node, its storage on [device], that
   storage once filled, and whether the node permutes the storage ({!order}),
   as a program on one GPU does.

   A piece whose node [fresh] gives, through reshapes and shrinks that keep
   every element, as the storage [b] a kernel of its own writes whole, and that
   effect [e], is placed: [e] writes its region instead, which [place b] records
   as the run of the assembly's storage that replaces [b], and [e] is listed in
   the storage's state in place of a store. A piece is placed where its region
   lands in the storage ({!lands}); each other piece is stored. A region off 16
   bytes is so copied, as a kernel's parameter takes storage on its boundary.
   The placed effects of a state are listed in one {!Ops.after}, in an order
   where each follows those it reads, since one may read another's results; then
   the stores, disjoint. *)
let assembled ~device ~one_gpu ~fresh ~place (type v s) (dt : (v, s) D.t)
    (fill : v) shape pieces =
  let s = Iarray.to_array shape in
  let pieces = List.map (fun (rs, u) -> (axes rs, u)) pieces in
  let all = List.init (Array.length s) Fun.id in
  let order = if one_gpu then order s pieces else all in
  let permuted = order <> all in
  let dims =
    Arith.dims (D.Any dt) (Array.of_list (List.map (Array.get s) order))
  in
  let buf = Ops.new_buffer device (numel s * parts dt) (tdtype dt) in
  (* The storage's axes in the value's order, a trailing axis of parts
     where the dtype has two. *)
  let back =
    List.mapi
      (fun j _ -> Option.value (List.find_index (( = ) j) order) ~default:j)
      dims
  in
  let whole u =
    let u = Shape.reshape u dims in
    if permuted then Shape.permute u back else u
  in
  let background, over =
    match pieces with
    | p :: rest when covers s (fst p) -> (Some p, rest)
    | ps -> (None, ps)
  in
  (* The fill's regions beside the pieces, where it is no state of its own:
     each a region and the fill's node of its shape. *)
  let gaps =
    if background <> None || not (List.for_all (fun (b, _) -> dense b) over)
    then None
    else
      let gap b =
        let n = Iarray.of_array (Array.map (fun a -> a.count) b) in
        (b, Lower_index.assemble dt fill n [])
      in
      let held b = elements b > 0 in
      let regions = complement s (List.map fst over) in
      Some (List.map gap (List.filter held regions))
  in
  let over = Option.value gaps ~default:[] @ over in
  let all = List.map fst (Option.to_list background @ over) in
  (* The effect that writes the piece [(b, u)] into its run of [state]'s
     storage, where it is placed. A storage is placed once: [fresh] gives
     only a value one piece alone reads ({!read_once}). *)
  let placed state (b, u) =
    if not (lands ~permuted dt s b) then None
    else
      let first = first s b and n = elements b in
      (* [fresh] follows reshapes and shrinks that keep every element, so
         [storage] holds the region's elements. *)
      match fresh u with
      | Some (storage, e) ->
          let flat = Shape.reshape state (ints [ numel s ]) in
          place storage
            (Shape.shrink flat [ Some (Ops.Int first, Ops.Int (first + n)) ]);
          Some e
      | _ -> None
  in
  (* [effects] with each after those it reads. *)
  let in_order = function
    | ([] | [ _ ]) as effects -> effects
    | effects ->
        let rank = Ops.Tbl.create 16 in
        List.iteri
          (fun i u -> Ops.Tbl.replace rank u i)
          (Ops.toposort ~calls:Skip (Ops.sink effects));
        let at u = Ops.Tbl.find rank u in
        List.stable_sort (fun a b -> Int.compare (at a) (at b)) effects
  in
  (* A piece's stores into [state]'s storage: reversed along the axes it runs
     backwards, its region by steps through {!stepped}. *)
  let stores state (b, u) =
    let copied = Ops.op (unshaped u) = Tolk.Op.Copy in
    let backwards =
      List.filter (fun i -> b.(i).back) (List.init (Array.length b) Fun.id)
    in
    let u = if backwards = [] then u else Shape.flip u backwards in
    let b = Array.map (fun a -> { a with back = false }) b in
    let parts = if parts dt = 2 then [ None ] else [] in
    let store (b, u) =
      let target =
        if dense b then
          let fixed = copied && run s b in
          let bounds = region ~fixed ~step:(steps all b) s b in
          Shape.shrink (whole state) (bounds @ parts)
        else stepped (whole state) s b
      in
      Ops.store target u
    in
    List.map store (fitting s (b, u))
  in
  let start =
    match background with
    | Some p -> Ops.after_disjoint buf (stores buf p)
    | None when gaps <> None || tile s (List.map fst over) -> buf
    | None ->
        Ops.after buf
          [ Ops.store (whole buf) (Lower_index.assemble dt fill shape []) ]
  in
  let filled =
    List.fold_left
      (fun state ps ->
        let effects, stored =
          List.partition_map
            (fun p ->
              match placed state p with
              | Some e -> Either.Left e
              | None -> Either.Right p)
            ps
        in
        let state = Ops.after state (in_order effects) in
        Ops.after_disjoint state (List.concat_map (stores state) stored))
      start (states over)
  in
  (whole filled, buf, filled, permuted)

(* Updates of carries

   A loop's next carry that is an elementwise map of the carry and an
   assembly, as the sum [Nx.add carry g] of a gradient [g] of a stack read by
   slices, may be built in the carry's storage: each piece's region holds the
   map of the carry's region and the piece, and each region no piece holds
   the map of the carry's and the fill, so that each element is written once
   from the carry's own. A map of the whole would read the assembly from
   storage of its own, beside the carry's. It applies where the pieces are
   dense and pairwise disjoint, so that their stores are one state; where
   the map reads no position, since each region's map sees the region's
   own; and where the map's result is the next carry alone, which else would
   be computed both ways. A kernel that reads the carry's old value, a
   piece's included, runs before the stores or reads a copy, as tolk orders
   every read of a state before its overwrite. *)

(* Whether variable [n] is read by no equation and is one output alone. *)
let alone env n =
  let output (Program.V y) = var env y = n in
  env.readers.(n) = 0
  && List.length (List.filter output (Array.to_list env.p.outputs)) = 1

(* Whether variable [n] is read by one operand alone and is no output, and so is
   the variable it views where a movement, a copy or a placement makes it: a
   stack's piece is a reshape of its value, and the value's storage, not the
   reshape, is what the piece's placement takes. An assembly of [n] at two
   regions reads it twice, and its storage can take only one of them. *)
let rec read_once env n =
  let p = env.p in
  let output (Program.V y) = slot p y = n in
  let viewed =
    Array.find_map
      (function
        | Program.Op { op = Move (_, x); base; _ } when base = n ->
            Some (var env x)
        | Program.Op { op = Copy x; base; _ } when base = n -> Some (var env x)
        | Program.Op { op = Place (_, x); base; _ } when base = n ->
            Some (var env x)
        | _ -> None)
      p.eqns
  in
  n >= 0
  && env.readers.(n) = 1
  && (not (Array.exists output p.outputs))
  && Option.fold ~none:true ~some:(read_once env) viewed

(* Whether variable [a] is loaded by a map that also loads a carry of the
   map's own: a map that may build the next carry in the carry's storage
   from [a]'s pieces ({!updating}), which then read the pieces as they lie. *)
let feeds_update env a =
  Array.exists
    (function
      | Program.Op { op = Map { loads; _ }; base; _ } ->
          let var_of (l : _ Nx.Prim.load) =
            match l with Plain x -> var env x | Padded _ -> -1
          in
          let vars = Array.map var_of (Iarray.to_array loads) in
          Array.mem a vars
          && Array.exists (fun v -> v >= 0 && v <> a && is_next env base v) vars
      | _ -> false)
    env.p.eqns

let positional (prog : Nx_kernel.Prog.t) =
  Iarray.exists
    (function Nx_kernel.Prog.Coord _ -> true | _ -> false)
    prog.nodes

(* The update of carry [c] that the map [prog] over [vars], each its load's
   variable, of shape [s], is, where the other variable is an assembly that
   it may build. Each region's store reads the carry through the view it
   writes, so that its kernel updates the carry in place. *)
let updating st env s prog vars c =
  let other = List.filter (( <> ) c) (Array.to_list vars) in
  match List.sort_uniq Int.compare other with
  | [ a ] when a >= 0 -> (
      let defines = function
        | Program.Op { base; _ } -> base = a
        | Do _ -> false
      in
      match Array.find_opt defines env.p.eqns with
      | Some (Op { op = Assemble { dtype; fill; pieces; _ }; _ }) ->
          let read (r, x) = (r, node st env x) in
          let pieces = visible s (List.map read pieces) in
          let bs = List.map (fun (r, _) -> axes r) pieces in
          let plain b = Array.for_all (fun a -> a.step = 1 && not a.back) b in
          let one_state =
            List.length (states (List.map (fun b -> (b, ())) bs)) = 1
          in
          let (D.Any cd) =
            Nx_kernel.Prog.dtype prog (Iarray.get prog.outs 0)
          in
          let simple (type v w) (dt : (v, w) D.t) =
            parts dt = 1 && not (packed dt)
          in
          if
            pieces = []
            || (not (List.for_all plain bs))
            || (not one_state)
            || not (simple cd && simple dtype)
          then None
          else
            let u = Option.get env.nodes.(c) in
            let buf = unshaped u in
            let whole = Shape.reshape buf (ints (Array.to_list s)) in
            let held b = elements b > 0 in
            let gaps = List.filter held (complement s bs) in
            let all = gaps @ bs in
            let counts b = Array.map (fun a -> a.count) b in
            let store b v =
              let bounds = region ~fixed:false ~step:(steps all b) s b in
              let target = Shape.shrink whole bounds in
              let ins = Array.map (fun k -> if k = c then target else v) vars in
              Ops.store target (Arith.prog prog (counts b) ins).(0)
            in
            let gap b =
              let n = Iarray.of_array (counts b) in
              store b (Lower_index.assemble dtype fill n [])
            in
            let piece b (_, v) = store b v in
            let stores = List.map gap gaps @ List.map2 piece bs pieces in
            let filled = Ops.after_disjoint buf stores in
            Some { buf; filled; into = u; reads = List.map snd pieces }
      | _ -> None)
  | _ -> None

(* Records [y], the node of the map [op], variable [base], as an update of
   the carry it maps, where it may be one. *)
let update st env base (type r) (op : r Nx.Prim.t) y =
  match op with
  | Map { layout; prog; loads; outs = [ _ ]; at = None }
    when (not st.split) && not (positional prog) -> (
      let s = Iarray.to_array (L.shape layout) in
      let var_of (l : _ Nx.Prim.load) =
        match l with
        | Plain x when Nx.shape x = s -> var env x
        | Plain _ | Padded _ -> -1
      in
      let vars = Array.map var_of (Iarray.to_array loads) in
      let carry v = v >= 0 && is_next env base v in
      match Array.find_opt carry vars with
      | Some c when alone env base ->
          Option.iter
            (Ops.Tbl.replace st.updates (unshaped y))
            (updating st env s prog vars c)
      | _ -> ())
  | _ -> ()

(* [ys], the nodes of a value placed at [q], each a copy where it lies on
   another device. *)
let placed st env q x ys =
  let d = device_at st q and n = var env x in
  (* A window placed on the device it lies on, as a closing's own slot, is
     read from storage of its own, as a copied one is: a kernel that sums
     the slots of a piece in one order then reads each from a buffer of the
     slot's shape on every device, so every device's sum is one program
     whichever slot is its own. *)
  let own u =
    st.split && n >= 0 && env.windows.(n)
    && match Ops.device u with Some d' -> String.equal d' d | None -> false
  in
  Array.map (fun u -> if own u then Ops.contiguous u else moved u d) ys

(* Whether [rig]'s kernels compile for the host's processors. A host rig links
   no host code for would run host programs, and only declines once a kernel
   lands on it ({!tolk}). *)
let on_host rig =
  match Engine.target rig with
  | t -> String.equal t.device "CPU"
  | exception Tolk.Device.Uncomputable _ -> true
  | exception Invalid_argument _ -> false

let issue st cs env (type r) base (op : r Nx.Prim.t) =
  (match op with Place (q, _) -> on_rig st q "a placement" | _ -> ());
  let rig = op_rig st op in
  let device = Rig.name rig in
  match op with
  | Check { ok; data; fail; lanes } ->
      check st cs env ok data (Nx.Prim.failure ~lanes fail)
  | _ ->
      (* A scatter combines into fresh storage, which {!lower} replaces by a
         donated argument's where the scatter's result takes it, or into the
         storage of the carry it updates ({!may_take}). *)
      let given = ref None in
      let dst v =
        let buf = Ops.new_buffer device (Shape.max_numel v) (Ops.dtype v) in
        let filled = Ops.after buf [ Ops.store buf v ] in
        given := Some (buf, filled);
        filled
      in
      let dst : Lower_index.dst option =
        match op with
        | Scatter { into; combine; _ } when not (packed (Nx.dtype into)) ->
            let dt = Nx.dtype into in
            let narrow = combine = Add && D.is D.Float dt && D.bits dt < 32 in
            if narrow || not (may_take env base into) then Some (Filled dst)
            else
              let u = node st env into in
              let flat = Shape.reshape u (ints [ Shape.max_numel u ]) in
              Some (Holding (dst flat))
        | _ -> None
      in
      let host = on_host rig in
      let read x = node st env x in
      let step1 (r : A.Move.range) = r.step = 1 in
      let ys =
        match op with
        | Place (q, x) when st.split && var env x < 0 ->
            [| capture ~onto:(Pieces.rig_of q) st x |]
        | Move (Slice rs, x)
          when st.split && env.windows.(base) && Iarray.for_all step1 rs ->
            [| moving x (Iarray.to_array rs) (read x) |]
        | Assemble { dtype; shape; fill; pieces } ->
            let s = Iarray.to_array shape in
            (* The pieces whose value nothing else reads, another piece
               included, of an assembly that no update of a carry reads piece by
               piece. *)
            let once =
              if feeds_update env base then []
              else
                List.filter_map
                  (fun (_, x) ->
                    if read_once env (var env x) then Some (read x) else None)
                  pieces
            in
            let pieces =
              visible s (List.map (fun (r, x) -> (r, read x)) pieces)
            in
            (* A piece no other value reads, in storage the program made, that a
               kernel of its own or a loop wrote whole, the one state of that
               storage: a loop's carry, stored before the loop, has two. *)
            let states =
              lazy
                (let states = Ops.Tbl.create 8 in
                 List.iter
                   (fun n ->
                     if Ops.op n = Tolk.Op.After then
                       let b = Ops.nth n 0 in
                       Ops.Tbl.replace states b
                         (1
                         + Option.value (Ops.Tbl.find_opt states b) ~default:0))
                   (Ops.toposort ~calls:Skip (Ops.sink once));
                 states)
            in
            let rec fresh u =
              match Ops.op u with
              | Tolk.Op.Reshape -> fresh (Ops.nth u 0)
              | Tolk.Op.Shrink
                when Shape.max_numel u = Shape.max_numel (Ops.nth u 0) ->
                  fresh (Ops.nth u 0)
              | Tolk.Op.After -> (
                  match Ops.src u with
                  | [ b; e ]
                    when Ops.op b = Tolk.Op.Buffer
                         && Ops.Tbl.find_opt (Lazy.force states) b = Some 1
                         && List.mem (Ops.op e) Tolk.Op.[ Call; End; Backedge ]
                         (* [b] is replaced wherever it appears: storage an
                            argument, a capture or another view names is read
                            through every such name. *)
                         && (not (Ops.Tbl.mem st.views b))
                         && not (List.mem_assq b st.bound) ->
                      Some (b, e)
                  | _ -> None)
              | _ -> None
            in
            let fresh u = if List.memq u once then fresh u else None in
            let one_gpu = not (host || st.split) in
            let permuted =
              lazy
                (permutes ~one_gpu s
                   (List.map (fun (r, u) -> (axes r, u)) pieces))
            in
            let placed (r, u) =
              lands ~permuted:(Lazy.force permuted) dtype s (axes r)
              && Option.is_some (fresh u)
            in
            if selects st s pieces ~placed then
              [| Lower_index.assemble dtype fill shape pieces |]
            else
              let place b run = st.places <- (b, run) :: st.places in
              let y, buf, filled, permuted =
                assembled ~device ~one_gpu ~fresh ~place dtype fill shape pieces
              in
              (* A result takes the storage as its own, but for a dtype
                 narrower than a byte, whose result packs the storage's byte
                 an element, and for permuted storage, which a result copies
                 into its own. A split program's storage keeps its axes: a
                 piece copied from another device lands in place where its
                 region is a run. *)
              if not (packed dtype || permuted) then
                Ops.Tbl.replace st.dsts (unshaped y)
                  { buf; filled; into = filled; reads = List.map snd pieces };
              [| y |]
        | _ -> (
            let ys =
              let renderer = lazy (Engine.renderer rig) in
              let local = Rig.runs_on_host rig in
              match Lower.op ?dst ~renderer ~device ~host ~local read op with
              | ys -> ys
              | exception Arith.Unlowered why -> decline "%s" why
            in
            match op with
            | Place (q, x) -> placed st env q x ys
            | _ -> ys)
      in
      (* A value that computes Threefry blocks, a draw or a key split or a map
         or view of one, is stored where it is read more than once: each reader
         would compute its blocks again, twenty rounds each. A narrow read
         ({!Loop.narrow_read}) is stored narrow and widened where it is read, as
         {!Loop.cut} stores one: a Bernoulli draw cast to float32, as a dropout
         mask, is stored as its bytes, a quarter of the bytes each reader loads,
         the same values. A value that keeps its type ({!Narrow.typed}) is
         stored at it. *)
      let drawn_at x =
        match var env x with n when n >= 0 -> env.drawn.(n) | _ -> false
      in
      let drawn =
        match op with
        | Map { prog; loads; _ } ->
            Lower.draws prog
            || Iarray.exists
                 (fun (l : _ Nx.Prim.load) ->
                   match l with
                   | Plain x -> drawn_at x
                   | Padded { x; _ } -> drawn_at x)
                 loads
        | Move (_, x) -> drawn_at x
        | Copy x -> drawn_at x
        | Bitcast (_, x) -> drawn_at x
        | _ -> false
      in
      let ys =
        Array.mapi
          (fun k y ->
            let shared = env.shared.(base + k) in
            env.drawn.(base + k) <- drawn && not shared;
            if not (drawn && shared) then y
            else if env.typed.(base + k) then Ops.contiguous y
            else
              match Loop.narrow_read y with
              | Some x ->
                  Ops.substitute ~calls:Skip ~pass:Once y
                    [ (x, Ops.contiguous x) ]
              | None -> Ops.contiguous y)
          ys
      in
      (match (op, !given) with
      | Scatter { into; idx; updates; _ }, Some (buf, filled) ->
          let reads = [ read idx; read updates ] and into = read into in
          Ops.Tbl.replace st.dsts (unshaped ys.(0)) { buf; filled; into; reads }
      | Map _, _ -> update st env base op ys.(0)
      | _ -> ());
      let r = combine (operand_reaches { get = (fun x -> reach env x) } op) in
      Array.iteri
        (fun k y ->
          env.nodes.(base + k) <- Some y;
          env.reaches.(base + k) <- r)
        ys

(* The node of a value of [f]'s form filled with [-0.], the identity that keeps
   every sign: a tangent map's additions that no differentiation made. *)
let identity st form =
  let (V x) = Loops.filled ~zero:false form in
  capture st x

(* Loops

   A scan lowers as one loop of the program: a range of as many trips as it has
   rows, around one call of its step, lowered once as the call's body. Its
   parameters stand for one trip's carry and rows; its captures are the
   enclosing program's nodes, so each part of the body that reads none of the
   trip's parameters is computed once, before the loop ({!Loop.cut}). On trip
   [i] the body reads row [i] of each stacked input and writes row [i] of each
   stacked output, row [n - 1 - i] where the scan is reversed, rows lying 16 bytes of memory apart, as the body's vector
   accesses require. Each carry, and each sum of the step's additions, is one
   buffer that each trip updates in place, once every kernel that reads it
   ran, as the schedule orders them; the schedule computes a next carry that
   reads the carry elsewhere than at its own index into storage of its own
   first. So is, each trip, the latest of carries whose next values read each
   other in a cycle, such as two carries that swap, unless its next value lies
   in storage already, as a nested loop's result does, which the carry's store
   then reads alone. A switch's loops carry the results in the first branch's
   storage, each in place.

   A stopped scan lowers as a loop of at most [length] trips: its flag at the
   initial carry, computed before the scan, gives the first trip's go, and each
   trip computes the step, its flag among its carries, and stores whether the
   flag does not hold yet, which the engine reads before the next trip. Once the
   trips are done, a flag that still fails raises the iterate's failure, a check
   of the program.

   A step's checks are carried values of the loop: each trip until one fails
   gives each check's first failure and its data there, a check that holds its
   element count, and later trips leave them, so the loop's checks raise the
   first failure of the first step that fails. The lowering keeps whether a
   check of the program has failed so far, which every iterate's stop reads,
   and a loop carries it where its trip reads it or checks, so an iterate stops
   at the program's first failure. *)

(* [reads ~stored views u] is the [j] of each [views.(j) = Some v] that [u]
   reads, increasing. Where [stored] holds, a value in storage, an [After] of a
   buffer such as a nested loop's result, reads nothing: whoever reads [u]
   reads that storage, which was computed before. The partial application
   walks each node once for all the values: a loop asks it of each next value
   about each carried one, and a walk per carried value would walk the step
   once for each. *)
let reads ~stored views =
  let index = Ops.Tbl.create 16 in
  Array.iteri (fun j -> Option.iter (fun v -> Ops.Tbl.replace index v j)) views;
  let rec merge a b =
    match (a, b) with
    | [], l | l, [] -> l
    | i :: a', j :: b' ->
        if i < j then i :: merge a' b
        else if j < i then j :: merge a b'
        else i :: merge a' b'
  in
  let in_storage u =
    stored
    && Ops.op u = Tolk.Op.After
    && Ops.op (Ops.nth u 0) = Tolk.Op.Buffer
  in
  let memo = Ops.Tbl.create 64 in
  let rec go u =
    match Ops.Tbl.find_opt memo u with
    | Some r -> r
    | None ->
        let r =
          match Ops.Tbl.find_opt index u with
          | Some j -> [ j ]
          | None when in_storage u -> []
          | None ->
              List.fold_left (fun acc s -> merge acc (go s)) [] (Ops.src u)
        in
        Ops.Tbl.add memo u r;
        r
  in
  go

(* The elements of [u]'s dtype that rows of [m] of them take, apart enough that
   each starts on 16 bytes of memory. *)
let stride u m =
  let per = Int.max 1 (alignment / Ops.element_size u) in
  (m + per - 1) / per * per

let window b start m =
  Shape.shrink b [ Some (Ops.Sym start, Ops.Sym Ops.O.(start + int m)) ]

(* [a] where [c], a boolean of one element, holds, and [b] elsewhere. *)
let pick c a b =
  let rank = List.length (Shape.shape a) in
  let c = Shape.reshape c (List.init rank (fun _ -> Ops.Int 1)) in
  Ops.where (Shape.expand c (Shape.shape a)) a b

let blank u =
  Shape.expand
    (Ops.const ~dtype:(Ops.dtype u) (`Int Tolk.Bigint.zero))
    (Shape.shape u)

(* A loop's trip count, an [int32] node of one element, clamped to [0] to
   [n]. *)
let counted n t =
  let t = Shape.reshape t (ints [ 1 ]) in
  Ops.minimum
    (Ops.maximum t (Shape.const_like t (`Int Tolk.Bigint.zero)))
    (Shape.const_like t (`Int (Tolk.Bigint.of_int n)))

(* Of [u], [n] rows of a value of [d] along axis 0, the first [t] rows, [t] a
   count from [counted], then zeros. Where [reversed] holds, row [j] below [t]
   is [u]'s row [t - 1 - j], so that a loop running rows forward runs a
   reversed scan's from its last row that runs. *)
let leading d ~reversed ~n t u =
  let parts = Arith.parts d u in
  let shape = Shape.shape (List.hd parts) in
  let along v =
    let lead = Ops.Int n :: List.map (fun _ -> Ops.Int 1) (List.tl shape) in
    Shape.expand (Shape.reshape v lead) shape
  in
  let j = Shape.arange ~dtype:Int64 n in
  let t = Shape.expand (Ops.cast t Int64) (ints [ n ]) in
  if reversed then
    let last = Ops.sub t (Shape.const_like t (`Int Tolk.Bigint.one)) in
    Lower_index.gather d ~axis:0 (along (Ops.sub last j)) u
  else
    let kept = along (Ops.lt j t) in
    Arith.of_parts d (List.map (fun p -> Ops.where kept p (blank p)) parts)

(* A loop's checks, carried: for each check its trip made, in order, its first
   failure in the first trip that failed, or its element count, and its data
   there. Each trip after the first that failed leaves them, so the loop raises
   the first failure of the first trip that failed, as the steps written out
   would. Until then a trip gives each check's own values: a check that holds
   has its count as first failure, and its data, read where nothing failed, are
   never raised. Each carry so reads its own check and the flag alone, and is
   computed where its check is. A check of a loop inside the step is one of the
   step's. *)
let check_inits (made : made list) =
  List.concat_map
    (fun (m : made) ->
      int64 (numel m.shape) :: List.map (fun (_, u) -> blank u) m.data)
    made

(* The carried checks' next values, given their values [carried], whether a
   check failed before the trip ([before]), and the checks [made] of this
   trip. *)
let check_nexts ~before carried (made : made list) =
  let next at u = (at + 1, pick before carried.(at) u) in
  let nexts at (m : made) =
    let at, first = next at m.first in
    let at, data = List.fold_left_map (fun at (_, u) -> next at u) at m.data in
    (at, first :: data)
  in
  List.concat (snd (List.fold_left_map nexts 0 made))

(* The loop's checks, each a check of the step with its carried first failure
   and data, of the carried values' finals [finals]. *)
let check_finals cs (made : made list) finals =
  let check at (m : made) =
    let datum at (d, _) = (at + 1, (d, finals.(at))) in
    let at', data = List.fold_left_map datum (at + 1) m.data in
    note cs { m with first = finals.(at); data };
    at'
  in
  ignore (List.fold_left check 0 made)

let empty u = Shape.max_numel u = 0

(* Where an iterate's lanes stop apart, their flags the carry [j] of [carried]:
   the index of the first still false, an [int64] node of one element, or the
   flags' count, and the lanes it names once read back. *)
let running forms carried = function
  | None -> None
  | Some j -> (
      let (F f) = forms.(j) in
      let shape = shape_of f in
      let n = numel shape in
      match D.equal_witness f.dtype Nx.bool with
      | Some Type.Equal when n > 0 ->
          let flags = Shape.reshape carried.(j) (ints [ n ]) in
          let named = function
            | [ a ] ->
                let i = A.get (A.expect D.Int64 a) (Iarray.of_list [ 0 ]) in
                Program.lane_names shape (Int64.to_int i)
            | _ -> invalid_arg "Rune.jit: an iterate's lanes"
          in
          Some (first_failure n flags, named)
      | _ -> None)

(* Whether an equation or an output of [p] names its variable [n]. *)
let names (p : Program.t) n =
  let is (type v s d) (x : (v, s, d) Nx.t) =
    match Nx.Prim.payload p.owner x with Some (Var m) -> m = n | _ -> false
  in
  let named (V x) = is x in
  Array.exists named p.outputs
  || Array.exists
       (function
         | Op { op; _ } ->
             let (Nx.Prim.Operands xs) = Nx.Prim.operands op in
             List.exists (fun (Nx.Prim.Any x) -> is x) xs
         | Do { c; _ } -> List.exists named (operands c))
       p.eqns

(* A value's node and reach. *)
let operand st env (V x) = (node st env x, reach env x)

(* [u] on the program's device: a copy where it lies on none or another. *)
let on_device st u =
  if Option.is_none (Ops.device u) then Ops.copy_to_device u st.device
  else moved u st.device

(* [u], of a value at [q], where a loop or a store reads it from storage: a
   split program's value that lies on no device, such as a constant, on its
   own, so that each piece's storage lies with the values it is stored over. *)
let located st q u =
  if st.split && Option.is_none (Ops.device u) && not (empty u) then
    Ops.copy_to_device u (device_at st q)
  else u

(* The node of [x] where a loop reads it from storage: {!located}. *)
let node_at st env x = located st (Nx.placement x) (node st env x)

let rec program st cs env =
  Folded.memoised @@ fun () ->
  Array.iter
    (function
      | Op { op; base; _ } -> issue st cs env base op
      | Do { c; base } -> construct st cs env c base)
    env.p.eqns

and construct st cs env c base =
  let bind outs =
    Array.iteri
      (fun k (u, r) ->
        env.nodes.(base + k) <- Some u;
        env.reaches.(base + k) <- r)
      outs
  in
  match c with
  | Detach x -> bind [| operand st env (V x) |]
  | Accumulate { lanes; running; x } ->
      (* The default's rows, added one after another, unrolled: the chain fuses
         into one kernel, where a loop over the rows would run a trip per row.
         The program grows with the rows. *)
      let q, _ =
        Trace.trace Staged ~name:"Rune.Total.add"
          [| form (V running); form (V x) |]
          (fun vs ->
            [| V (added ~lanes (like running vs.(0)) (like x vs.(1))) |])
      in
      bind (inline st cs env q [| V running; V x |])
  | Remat { body; args; seeds; differentiated = true } ->
      let reach = loop_reach env c in
      bind
        (Array.map
           (fun u -> (u, reach))
           (recomputed st cs ~reach env body args seeds))
  | Call { body; args; seeds; _ } | Remat { body; args; seeds; _ } ->
      bind (threaded ~base st cs env body args seeds)
  | Linear { apply = Some a; args; captures; _ } ->
      bind (inline st cs env a (Array.append args captures))
  | Custom { primal; derivative; args; captures; seeds; _ } ->
      (* The default's results: the primal's, its residuals computed, then a
         tangent map's additions, which no differentiation made. *)
      let args = Array.append args captures in
      let out = threaded ~base st cs env primal args seeds in
      let tadds =
        match derivative with
        | Tangent t ->
            let n = Array.length t.outputs in
            Array.init (Array.length t.adds) (fun k ->
                let v = t.outputs.(n - Array.length t.adds + k) in
                (identity st (form v), nothing))
        | Pullback _ -> [||]
      in
      bind (Array.append out tadds)
  | Root { solution; _ } -> bind (Array.map (operand st env) solution)
  (* Attention's derivative: kernels of its own where {!Lower_attention}
     writes them for the target, else its default's operations
     ({!Attention}). *)
  | Attention_linear { spec; transposed; data; args } -> (
      let operand (V x) : Lower_attention.operand =
        (D.Any (Nx.dtype x), Nx.shape x, node st env x)
      in
      let lowered =
        if st.split || not transposed then None
        else
          match Engine.renderer st.rig with
          | renderer ->
              Lower_attention.linear ~device:st.device ~renderer spec ~transposed
                (Array.map operand data) (Array.map operand args)
          | exception (Invalid_argument _ | Failure _) -> None
      in
      match lowered with
      | Some ys ->
          (* Each result reads every operand, none at its own index. *)
          let r =
            combine
              (List.map
                 (fun (V x) -> (reach env x, false))
                 (Array.to_list (Array.append data args)))
          in
          bind (Array.map (fun y -> (y, r)) ys)
      | None ->
          let operands = Array.append data args in
          let nd = Array.length data in
          let q, _ =
            Trace.trace Staged ~name:"Nx.attention" (Array.map form operands)
              (fun vs ->
                Program.attention_linear spec ~transposed (Array.sub vs 0 nd)
                  (Array.sub vs nd (Array.length vs - nd)))
          in
          bind (inline st cs env q operands))
  | Solve { system; transposed; b; data; captures; _ } ->
      (* The linear solve's program, its operator applications calls of [J]
         or [Jᵀ], its additions dropped: the default's. *)
      let p = Program.solving system ~transposed in
      let out =
        threaded st cs env p (Array.concat [ b; data; captures ]) [||]
      in
      bind (Array.sub out 0 (Array.length b))
  | Scan _ -> bind (loop st cs env c base)
  | Switch s -> bind (switch st cs env c s)
  | c -> decline "%s" (construct_name c)

(* A switch: one loop per branch, of at most one trip, under a flag that holds
   where the index names the branch and no check of the program has failed.
   Each loop carries the results and sums the one before left, in that loop's
   storage, so the taken branch's reach the end. A branch reads the captures
   as its call's parameters, so an untaken one computes nothing. An index
   outside the branches is a check, made before any branch's. *)
and switch st cs env c (s : Program.switch) =
  let forms = Program.forms c in
  let nb = Array.length s.branches in
  let _, sum_forms, feeds = Program.sums (Array.to_list s.branches) in
  let ns = Array.length sum_forms in
  let nr = Array.length forms - ns in
  let (V i) = s.index in
  (* The decision lies on the program's device, where the checks do. *)
  let index = on_device st (Shape.reshape (node st env i) (ints [ 1 ])) in
  let at k = Shape.const_like index (`Int (Tolk.Bigint.of_int k)) in
  let no = Ops.ne (int64 0) (int64 0) in
  let inside = Ops.where (Ops.lt index (at 0)) no (Ops.lt index (at nb)) in
  let read a =
    Int32.to_int (A.get (A.expect D.Int32 a) (Iarray.of_list [ 0 ]))
  in
  let fail _ = function
    | [ a ] ->
        Invalid_argument
          (Printf.sprintf "%s: index %d outside 0 .. %d" s.name (read a) (nb - 1))
    | _ -> invalid_arg "Rune.jit: a switch's index"
  in
  cs.read <- reach env i :: cs.read;
  note cs
    {
      shape = [| 1 |];
      first = first_failure 1 inside;
      data = [ (D.Any D.Int32, index) ];
      fail;
      rig = None;
    };
  let reach = loop_reach env c in
  let caps = Array.map (fun (V x) -> node_at st env x) s.captures in
  let results =
    Array.init nr (fun j ->
        let (F f) = forms.(j) in
        located st f.placement (zeros f.dtype (shape_of f)))
  in
  let sums = starts st env forms ~at:nr s.seeds in
  let branch (carried, into) k =
    let b = s.branches.(k) in
    let fed = List.nth feeds k in
    let taken =
      Ops.where (Ops.ne cs.failed (int64 0)) no (Ops.eq index (at k))
    in
    (* The captures the branch reads are the call's parameters, so that its
       work on them runs only in its trip; another stands as a blank. A
       capture counts as read where any equation names it, a construct whose
       results go unread included, as its checks still run. *)
    let read = Array.mapi (fun j _ -> names b b.params.(j)) caps in
    let trip inner carried bound =
      let sums = Array.sub carried nr ns in
      let at = ref 0 in
      let caps =
        Array.mapi
          (fun j u ->
            if not read.(j) then blank u
            else begin
              incr at;
              bound.(!at - 1)
            end)
          caps
      in
      let out =
        outputs st inner ~reach (env_of ~split:st.split b)
          (Array.append caps (Array.map (fun j -> sums.(j)) fed))
      in
      let base = Array.length out - Array.length fed in
      Array.iteri (fun m j -> sums.(j) <- out.(base + m)) fed;
      (Array.concat [ Array.sub out 0 nr; sums; [| no |] ], [||])
    in
    let carried, _, storage =
      repeat ~into st cs ~n:1 ~reverse:false ~hoist:false
        ~stop:(Some (nr + ns))
        ~bound:(Loops.pick read caps)
        (Array.append carried [| taken |])
        [||] trip
    in
    (Array.sub carried 0 (nr + ns), Array.sub storage 0 (nr + ns))
  in
  let finals, _ =
    List.fold_left branch
      (Array.append results sums, [||])
      (List.init nb Fun.id)
  in
  Array.map (result env c) finals

(* A scan: a loop that carries what is read of its carries
   ({!Program.loop_live}) and stacks the outputs that are. A blank stands for an
   unread one, so that nothing the loop stores reads the work it took. *)
and loop st cs env c base =
  match c with
  | Scan { stop = Some { rows = Some Taken; _ }; _ } ->
      decline "an iterate that stacks the steps it takes"
  | Scan { step; length = n; trips; reverse; stop; init; xs; captures; seeds }
    ->
      let forms = Program.forms c in
      let nc = Array.length init and na = Array.length step.adds in
      let ny = Array.length step.outputs - nc - na in
      let nk = match stop with Some { rows = Some _; _ } -> 1 | _ -> 0 in
      let _, _, feeds = Program.feeds step in
      let inits = Array.map (fun (V x) -> node_at st env x) init in
      let starts = starts st env forms ~at:(nc + nk + ny) seeds in
      let ns = Array.length starts in
      let results = Array.sub env.live base (Array.length forms) in
      let carries, live = Program.loop_live c ~results in
      let stacked = Array.sub results (nc + nk) ny in
      (* A stopped scan carries whether it goes on, not its flag: a trip runs
         only while the flag is false, and once the loop is done it holds, or
         the loop fails. [whole held a v] is [a], the values at the indices
         [held] marks, with [v k] at each other index [k]. *)
      let held =
        let flag = Option.map (fun (s : Program.stop) -> s.flag) stop in
        Array.mapi (fun k read -> read && Some k <> flag) carries
      in
      let whole held a v =
        let at = ref (-1) in
        Array.mapi
          (fun k held ->
            if held then begin
              incr at;
              a.(!at)
            end
            else v k)
          held
      in
      let constant b f =
        let (F g) = forms.(f) in
        filled g.dtype (shape_of g) b
      in
      let unread at k = constant Tolk.Bigint.zero (at + k) in
      let firsts = Loops.pick held inits in
      let nf = Array.length firsts in
      (* Whether a stopped scan runs on from [carry]: its flag does not hold and
         no check of the program has failed by then. The flag lies on the
         program's device, where the checks do. *)
      let goes (cs : checks) carry =
        Option.map
          (fun (s : Program.stop) ->
            let flag =
              on_device st (Shape.reshape carry.(s.flag) (ints [ 1 ]))
            in
            let no = Ops.ne (int64 0) (int64 0) in
            Ops.where
              (Ops.ne cs.failed (int64 0))
              no
              (Ops.eq flag (uint8 flag 0)))
          stop
      in
      (* A stopped scan counts its trips where it stacks outputs or returns the
         count. *)
      let counts = Option.is_some stop && (nk = 1 || ny > 0) in
      let stacks = Loops.pick stacked (Array.init ny (fun j -> nc + nk + j)) in
      let carried, ys =
        if n = 0 then
          ( Array.concat
              [
                firsts;
                starts;
                (if counts then [| int32 0 |] else [||]);
                Array.of_list (Option.to_list (goes cs inits));
              ],
            Array.map
              (fun k ->
                let (F f) = forms.(k) in
                zeros f.dtype (shape_of f))
              stacks )
        else
          (* A scan that runs its first [t] rows is a loop that stops once it
             counts [t] trips, run forward over rows that a reversed scan reads
             reversed below [t]; its outputs are those rows, then zeros. A
             stopped scan's count bounds its rows so. *)
          let t =
            Option.map
              (fun (V x) -> counted n (on_device st (node st env x)))
              trips
          in
          let counts = counts || Option.is_some t in
          let xs =
            Array.map
              (fun (V x) ->
                let u = node_at st env x in
                match t with
                | Some t when reverse ->
                    leading (D.Any (Nx.dtype x)) ~reversed:true ~n t u
                | _ -> u)
              xs
          in
          let trip inner carried rows =
            let sub = env_of ~split:st.split ~carried:nc ~live step in
            let caps = Array.map (fun (V x) -> node st env x) captures in
            let sums = Array.sub carried nf ns in
            (* The step's totals run from the sums they feed, which their
               running values out then are. *)
            let out =
              outputs st inner ~reach:(loop_reach env c) sub
                (Array.concat
                   [
                     whole held (Array.sub carried 0 nf) (unread 0);
                     rows;
                     caps;
                     Array.map (fun j -> sums.(j)) feeds;
                   ])
            in
            Array.iteri (fun k j -> sums.(j) <- out.(nc + ny + k)) feeds;
            let carry = Array.sub out 0 nc in
            let count =
              if counts then [| Ops.add carried.(nf + ns) (int32 1) |] else [||]
            in
            let go =
              match t with
              | Some t -> Some (Ops.lt count.(0) t)
              | None -> goes inner carry
            in
            ( Array.concat
                [
                  Loops.pick held carry;
                  sums;
                  count;
                  Array.of_list (Option.to_list go);
                ],
              Loops.pick stacked (Array.sub out nc ny) )
          in
          let go =
            match t with
            | Some t -> Some (Ops.lt (int32 0) t)
            | None -> goes cs inits
          in
          let count = if counts then [| int32 0 |] else [||] in
          let carried, ys, _ =
            repeat st cs ~n
              ~reverse:(reverse && Option.is_none t)
              ~hoist:true
              ~stop:(Option.map (fun _ -> nf + ns + Array.length count) go)
              ~bound:[||]
              (Array.concat
                 [ firsts; starts; count; Array.of_list (Option.to_list go) ])
              xs trip
          in
          let ys =
            if not counts then ys
            else
              let t = match t with Some t -> t | None -> carried.(nf + ns) in
              Array.map2
                (fun k u ->
                  let (F f) = forms.(k) in
                  leading (D.Any f.dtype) ~reversed:reverse ~n t u)
                stacks ys
          in
          (carried, ys)
      in
      let carry =
        whole held (Array.sub carried 0 nf) (fun k ->
            if not carries.(k) then unread 0 k
            else if n = 0 then inits.(k)
            else constant Tolk.Bigint.one k)
      in
      let ys = whole stacked ys (unread (nc + nk)) in
      (* Once the trips are done, a stopped scan's flag holds or it fails,
         naming the first lane still running where the lanes stop apart. *)
      Option.iter
        (fun (s : Program.stop) ->
          let go = carried.(Array.length carried - 1) in
          let ok = Ops.where go (uint8 go 0) (uint8 go 1) in
          let fail lane =
            Invalid_argument
              (Printf.sprintf "%s: until is still false after max = %d steps%s"
                 s.name n lane)
          in
          match running forms carry s.stopped with
          | None -> raises cs ok (fun () -> fail "")
          | Some (lane, named) ->
              note cs
                {
                  shape = [| 1 |];
                  first = first_failure 1 (Shape.reshape ok (ints [ 1 ]));
                  data = [ (D.Any D.Int64, lane) ];
                  fail = (fun _ a -> fail (named a));
                  rig = None;
                })
        stop;
      let count =
        if nk = 1 then [| Shape.reshape carried.(nf + ns) [] |] else [||]
      in
      Array.map (result env c)
        (Array.concat [ carry; count; ys; Array.sub carried nf ns ])
  | c -> decline "%s" (construct_name c)

(* A loop's result reads every operand, nowhere at its own index, and so do
   its checks. *)
and loop_reach env c =
  let reads =
    List.fold_left
      (fun acc (V x) -> Is.union acc (reach env x).reads)
      Is.empty (operands c)
  in
  { reads; own = Is.empty; sole = Is.empty }

and result env c u = (u, loop_reach env c)

(* Where each sum of a loop's additions starts: its seed, or the identity. *)
and starts st env forms ~at seeds =
  let n = Array.length forms - at in
  Array.init n (fun s ->
      if seeds = [||] then identity st forms.(at + s)
      else
        let (V x) = seeds.(s) in
        node st env x)

(* The nodes of [env]'s program's outputs, its parameters bound to [args]. *)
and outputs st cs ~reach env args =
  Array.iteri
    (fun k u ->
      env.nodes.(env.p.params.(k)) <- Some u;
      env.reaches.(env.p.params.(k)) <- reach)
    args;
  program st cs env;
  Array.map (fun (V y) -> node_at st env y) env.p.outputs

(* [repeat ~into st cs ~n ~reverse ~hoist ~stop ~bound inits xs trip] is the
   values [n] trips of [trip] reach from [inits], the outputs each trip
   stacks, and the storage of each value, its buffer and the value there,
   computed on the program's device: [trip checks carried rows] maps the
   carried values and a row of each of [xs], stacked inputs of [n] rows, then
   each of [bound], to the next carried values and a trip's outputs, making its
   checks in [checks], and is applied once, to parameters of the call that a
   range of [n] trips runs. Trip [i] reads and writes row [i], or row
   [n - 1 - i] where [reverse] holds. Where [hoist] holds, the parts of the
   trip that read no parameter are computed once before the loop
   ({!Loop.cut}); otherwise they stay in the call, which a flag may skip. A
   value of [bound] is a parameter of the call, so that the trip's work on it
   stays there too. The checks are carried too, and become the loop's in
   [cs]. Where [stop] is [Some k], the carried value [k] is one boolean,
   whether to run on, which the engine reads before each trip. Where
   [into.(i)] is [Some (b, u)], [inits.(i)] is [u]'s value, held in the
   buffer [b], which the loop then updates in place: storage nothing else
   reads. *)
and repeat ?(into = [||]) st cs ~n ~reverse ~hoist ~stop ~bound inits xs trip
    =
  (* The places the trip records are its own, substituted in its sink. *)
  let outer = st.places in
  st.places <- [];
  let device = st.device in
  let count = ref 0 in
  let next () =
    let k = !count in
    incr count;
    k
  in
  let own = Ops.Tbl.create 8 and args = ref [] and stores = ref [] in
  let pass slot u = args := (slot, u) :: !args in
  (* A parameter is made under a negative number no other parameter has, so
     that it stays apart from an enclosing body's parameters, which the step
     may read, and takes its slot once the body is cut. *)
  let held = ref [] in
  let unique () = -2 - Ops.unique_num () in
  let hold slot p =
    Ops.Tbl.replace own p ();
    held := (p, slot) :: !held;
    p
  in
  let range = Ops.range ~axis_type:Loop (Ops.Int n) [ Ops.unique_num () ] in
  let last = n - 1 in
  let row_at = if reverse then Ops.O.(int last - range) else range in
  let on_device u =
    if Option.is_none (Ops.device u) then Ops.copy_to_device u device else u
  in
  (* The device of [u]'s storage: its own, or the program's for a value that
     lies on none. In a split program each piece's storage stays on its
     device. *)
  let device_of u = Option.value (Ops.device u) ~default:device in
  (* Each carried value: its buffer, holding its first value, the argument that
     stores it there, and its parameter's view. A value [into] gives storage
     for is carried in that storage, in place. *)
  let carry ?into u =
    if empty u then None
    else
      let slot = next () and k = Shape.max_numel u in
      let device = device_of u in
      let p =
        hold slot
          (Tolk.Shape.param ~shape:[ Ops.Int k ] ~device (unique ())
             (Ops.dtype u))
      in
      let b, first =
        match into with
        | Some held -> held
        | None ->
            let b = Ops.new_buffer device k (Ops.dtype u) in
            let view = Shape.reshape b (Shape.shape u) in
            (b, Ops.after b [ Ops.store view (on_device u) ])
      in
      pass slot first;
      Some (b, first, Shape.reshape p (Shape.shape u))
  in
  let view_of inits carried i =
    match carried.(i) with Some (_, _, v) -> v | None -> blank inits.(i)
  in
  let carried =
    Array.mapi
      (fun i u ->
        let into = if i < Array.length into then into.(i) else None in
        carry ?into u)
      inits
  in
  (* A view of storage is passed as that storage and the scalars it reads,
     which the body views in place ({!Loop.viewed}): parameters of the
     call. *)
  let in_place u (s, scalars) =
    let param u =
      let slot = next () in
      let p =
        if Ops.addrspace u = Some Alu then
          Tolk.Shape.param ~addrspace:Alu (unique ()) (Ops.dtype u)
        else Tolk.Shape.param_like u (unique ())
      in
      pass slot u;
      (u, hold slot p)
    in
    (* A stage, which holds its value's shape, is passed as the run of its
       elements ({!stored_flat}), as storage is: a parameter of its shape is a
       view of one, which [held]'s slots do not renumber. *)
    let storage =
      if Ops.op s <> Tolk.Op.Stage then param s
      else
        let _, p = param (stored_flat s) in
        (s, Shape.reshape p (Shape.shape s))
    in
    Ops.substitute ~calls:Skip ~pass:Once u (storage :: List.map param scalars)
  in
  (* The row at the trip's index of [v], which the call takes as a scalar; a
     loop of one trip reads the first row. *)
  let row_of v row =
    let first, stop =
      if n = 1 then (Ops.Int 0, Ops.Int 1)
      else
        let slot = next () in
        let i =
          hold slot (Tolk.Shape.param ~addrspace:Alu (unique ()) Int32)
        in
        pass slot row_at;
        let i = Ops.cast i Weak_int in
        (Ops.Sym i, Ops.Sym Ops.O.(i + int 1))
    in
    Shape.reshape
      (Shape.shrink v (Some (first, stop) :: List.map (fun _ -> None) row))
      row
  in
  (* [viewing u] is [u] over the storage the call is passed for it, the storage
     or stage it views, moved or not ({!Loop.viewed}), or else its own stage
     ({!staged}), that storage and the scalars it reads, and whether [u] is that
     storage whole. *)
  let viewing u =
    match Loop.viewed u with
    | Some ((s, _) as v) -> (unshaped u == s, u, v)
    | None ->
        let s = stored_flat u in
        (true, Shape.reshape s (Shape.shape u), (s, []))
  in
  (* Each trip reads its row of each stacked input in that storage: of storage
     whose rows lie 16 bytes apart, as the body's vector accesses require, a run
     the loop moves along, whose start the call takes; of a view of storage or
     rows not 16 bytes apart, the row of the whole storage, at the trip's
     index. *)
  let rows =
    Array.map
      (fun x ->
        let u = on_device x in
        let row = List.tl (Shape.shape u) in
        let m = Shape.max_numel u / n in
        if m = 0 then blank (Shape.reshape u row)
        else
          let whole, u, v = viewing u in
          if whole && stride u m = m then begin
            let w = window (stored_flat u) Ops.O.(row_at * int m) m in
            let slot = next () in
            let p = hold slot (Tolk.Shape.param_like w (unique ())) in
            pass slot w;
            Shape.reshape p row
          end
          else row_of (in_place u v) row)
      xs
  in
  let bound =
    Array.map
      (fun x ->
        let u = on_device x in
        if empty u then blank u
        else
          let _, u, v = viewing u in
          in_place u v)
      bound
  in
  let rows = Array.append rows bound in
  (* Whether a check of the program has failed by a trip's start: the
     enclosing one's at the loop's start, then each trip's at its end. *)
  let ncarried = Array.length inits in
  let flag_param =
    Tolk.Shape.param ~shape:[ Ops.Int 1 ] ~device (unique ()) Int64
  in
  let before = Shape.reshape flag_param (ints [ 1 ]) in
  let inner = fresh_checks before in
  let nexts, ys =
    trip inner (Array.init ncarried (view_of inits carried)) rows
  in
  let made = List.rev inner.made in
  (* The flag is carried where the trip reads it or checks. *)
  let flag =
    let read = reads ~stored:false [| Some before |] in
    let reads_it u = read u <> [] in
    let unread =
      not (Array.exists reads_it nexts || Array.exists reads_it ys)
    in
    if made = [] && unread then None
    else begin
      let slot = next () in
      ignore (hold slot flag_param);
      let b = Ops.new_buffer device 1 Int64 in
      let first = Ops.after b [ Ops.store b (on_device cs.failed) ] in
      pass slot first;
      Some (b, first, before)
    end
  in
  cs.read <- inner.read @ cs.read;
  (* The trip's checks, carried after its own values and the flag. *)
  let cinits = Array.of_list (check_inits made) in
  let ccarried = Array.map carry cinits in
  let cnexts =
    Array.of_list
      (check_nexts
         ~before:(Ops.ne before (int64 0))
         (Array.init (Array.length cinits) (view_of cinits ccarried))
         made)
  in
  let inits = Array.concat [ inits; [| cs.failed |]; cinits ] in
  let carried = Array.concat [ carried; [| flag |]; ccarried ] in
  let nexts = Array.concat [ nexts; [| inner.failed |]; cnexts ] in
  let view = view_of inits carried in
  let k = Array.length inits in
  (* A carried value whose next value reads another's in a cycle is copied,
     each trip, into storage of its own first. A next value read from storage,
     such as a nested loop's result, is that copy already: the carry's store
     reads only the storage. *)
  let views = Array.mapi (fun i c -> Option.map (fun _ -> view i) c) carried in
  let read = reads ~stored:true views in
  let edges = Array.make k [] and copied = Array.make k false in
  let seen = Array.make k false in
  let rec reaches j i =
    i = j
    || (not seen.(j))
       && begin
         seen.(j) <- true;
         List.exists (fun l -> reaches l i) edges.(j)
       end
  in
  for i = 0 to k - 1 do
    Array.fill seen 0 k false;
    let others = List.filter (( <> ) i) (read nexts.(i)) in
    if List.exists (fun j -> reaches j i) others then copied.(i) <- true
    else edges.(i) <- others
  done;
  (* A carry whose next value is a scatter into it takes the carry's storage,
     where the scatter's storage is a fill of the carry's ({!may_take}), its
     positions and updates do not read the carry, and the carry is copied for
     no cycle: the scatter then writes its updates there, and the trip stores
     nothing more. Whether its positions and updates read the carry counts
     their reads through storage too. *)
  let taken = ref [] in
  let read_all = lazy (reads ~stored:false views) in
  let takes i p v =
    match Ops.Tbl.find_opt st.dsts (unshaped v) with
    | Some d ->
        let p = unshaped p in
        let reads_it u = List.mem i (Lazy.force read_all u) in
        if
          unshaped d.into == p
          && (not copied.(i))
          && not (List.exists reads_it d.reads)
        then begin
          taken := (d.filled, p) :: !taken;
          true
        end
        else false
    | None -> false
  in
  (* A carry whose next value is an update of it ({!update}) is built in its
     storage: the trip stores the update's state. *)
  let updated p v =
    match Ops.Tbl.find_opt st.updates (unshaped v) with
    | Some d when unshaped d.into == unshaped p -> Some d.filled
    | _ -> None
  in
  let updates =
    Array.mapi
      (fun i c ->
        match c with Some (_, _, p) -> updated p nexts.(i) | None -> None)
      carried
  in
  let finals =
    Array.mapi
      (fun i c ->
        match c with
        | None -> fun _ -> inits.(i)
        | Some (b, _, p) when takes i p nexts.(i) ->
            stores := Ops.base nexts.(i) :: !stores;
            fun e -> Shape.reshape (Ops.after b [ e ]) (Shape.shape inits.(i))
        | Some (b, _, _) when Option.is_some updates.(i) ->
            stores := Option.get updates.(i) :: !stores;
            fun e -> Shape.reshape (Ops.after b [ e ]) (Shape.shape inits.(i))
        | Some (b, _, p) ->
            let u = inits.(i) and v = nexts.(i) in
            let v =
              if copied.(i) then begin
                let slot = next () and m = Shape.max_numel u in
                let device = device_of u in
                let w =
                  hold slot
                    (Tolk.Shape.param ~shape:[ Ops.Int m ] ~device (unique ())
                       (Ops.dtype u))
                in
                pass slot (Ops.new_buffer device m (Ops.dtype u));
                let w = Shape.reshape w (Shape.shape u) in
                Ops.after w [ Ops.store w v ]
              end
              else v
            in
            stores := Ops.store p v :: !stores;
            fun e -> Shape.reshape (Ops.after b [ e ]) (Shape.shape u))
      carried
  in
  (* Each trip writes its row of each stacked output. An output that is the last
     state of storage the trip made whole, an assembly's ({!dst}), is built in
     its row instead: the row's view replaces that storage in the trip's sink,
     after the pieces' placements that name it, and the trip stores nothing more
     for it. A storage takes one row. *)
  let rowed = ref [] in
  let row_storage u m =
    match Ops.Tbl.find_opt st.dsts (unshaped u) with
    | Some d
      when Ops.base u == d.filled
           && Shape.max_numel d.buf = m
           && Tolk.Dtype.equal (Ops.dtype d.buf) (Ops.dtype u)
           && not (List.exists (fun (b, _) -> b == d.buf) !rowed) ->
        Some d
    | _ -> None
  in
  let ys =
    Array.map
      (fun u ->
        let dims = Ops.Int n :: Shape.shape u in
        let m = Shape.max_numel u in
        if m = 0 then fun _ -> blank (Shape.expand u dims)
        else
          let k = stride u m in
          let b = Ops.new_buffer (device_of u) (n * k) (Ops.dtype u) in
          let w = window b Ops.O.(row_at * int k) m in
          let slot = next () in
          let p = hold slot (Tolk.Shape.param_like w (unique ())) in
          pass slot w;
          (match row_storage u m with
          | Some d ->
              rowed := (d.buf, p) :: !rowed;
              stores := Ops.base u :: !stores
          | None ->
              stores :=
                Ops.store p (Shape.reshape (on_device u) [ Ops.Int m ])
                :: !stores);
          fun e ->
            Shape.reshape
              (Shape.shrink
                 (Shape.reshape (Ops.after b [ e ]) (ints [ n; k ]))
                 [ None; Some (Ops.Int 0, Ops.Int m) ])
              dims)
      ys
  in
  let renumbered =
    List.map
      (fun (u, slot) ->
        match Ops.arg u with
        | Ops.Param a -> (u, Ops.replace u ~arg:(Ops.Param { a with slot }))
        | _ -> (u, u))
      !held
  in
  let sink = Ops.sink (List.rev !stores) in
  let sink =
    if !taken = [] then sink
    else Ops.substitute ~calls:Skip ~pass:Once sink !taken
  in
  let sink =
    match st.places with
    | [] -> sink
    | l -> Ops.substitute ~calls:Skip ~pass:Once sink l
  in
  let sink =
    match !rowed with
    | [] -> sink
    | l -> Ops.substitute ~calls:Skip ~pass:Once sink l
  in
  st.places <- outer;
  let body =
    Ops.substitute ~calls:Skip ~pass:Fixed_point
      (Loop.cut ~hoist ~own next args sink)
      renumbered
  in
  let by_slot (a, _) (b, _) = Int.compare a b in
  let call =
    Ops.call ~precompile:true body (List.map snd (List.sort by_slot !args))
  in
  (* A loop until a stop reads its flag, carried last, from the storage each
     trip updates. *)
  let e =
    match stop with
    | Some j -> (
        match carried.(j) with
        | Some (_, first, _) -> Ops.backedge call ~loop:range ~cond:first
        | None -> invalid_arg "Rune.jit: a loop's flag")
    | None -> Ops.end_ call [ range ]
  in
  let finals = Array.map (fun f -> f e) finals in
  if Option.is_some flag then
    cs.failed <- Ops.maximum cs.failed finals.(ncarried);
  check_finals cs made (Array.sub finals (ncarried + 1) (k - ncarried - 1));
  let storage i =
    Option.map (fun (b, _, _) -> (b, Ops.after b [ e ])) carried.(i)
  in
  ( Array.sub finals 0 ncarried,
    Array.map (fun f -> f e) ys,
    Array.init ncarried storage )

(* [q], a program threading its totals, over [args]: its totals run from the
   sums of [c]'s results, each from its seed or the identity, which their
   running values out then are; its results, then the sums. *)
and threaded ?base st cs env (q : Program.t) args seeds =
  let operands = Array.map (operand st env) args in
  let _, sum_forms, feeds = Program.feeds q in
  let no = Array.length q.outputs - Array.length q.adds in
  let sums = starts st env sum_forms ~at:0 seeds in
  let live =
    Option.map
      (fun base -> Program.live q ~outputs:(Array.sub env.live base no))
      base
  in
  let sub = env_of ~split:st.split ?live q in
  Array.iteri
    (fun k (u, r) ->
      let v = q.params.(k) in
      sub.nodes.(v) <- Some u;
      sub.reaches.(v) <- r)
    operands;
  let na = Array.length operands in
  Array.iteri
    (fun k j ->
      let v = q.params.(na + k) in
      sub.nodes.(v) <- Some sums.(j);
      sub.reaches.(v) <- nothing)
    feeds;
  program st cs sub;
  let out = Array.map (fun (V y) -> (node st sub y, reach sub y)) q.outputs in
  let ends = Array.map (fun u -> (u, nothing)) sums in
  Array.iteri (fun k j -> ends.(j) <- out.(no + k)) feeds;
  Array.append (Array.sub out 0 no) ends

(* A differentiated remat's body [q] over [args], a call of its own, as a
   switch's branch is: its operands, views of storage in place, and the sums
   it adds to are the call's parameters, so that none of its values is one the
   program computes elsewhere, which the compiler would merge with the forward
   pass's, and it runs once they are all computed, the cotangents among them,
   in the backward pass. The program keeps the operands alone from one pass to
   the other. *)
and recomputed st cs ~reach env (q : Program.t) args seeds =
  let _, sum_forms, feeds = Program.feeds q in
  let no = Array.length q.outputs - Array.length q.adds in
  let sums = starts st env sum_forms ~at:0 seeds in
  let operands = Array.map (fun (V x) -> node_at st env x) args in
  let trip inner _ bound =
    ([||], outputs st inner ~reach (env_of ~split:st.split q) bound)
  in
  let _, ys, _ =
    repeat st cs ~n:1 ~reverse:false ~hoist:false ~stop:None
      ~bound:(Array.append operands (Array.map (fun j -> sums.(j)) feeds))
      [||] [||] trip
  in
  let out =
    Array.map (fun y -> Shape.reshape y (List.tl (Shape.shape y))) ys
  in
  let ends = Array.copy sums in
  Array.iteri (fun k j -> ends.(j) <- out.(no + k)) feeds;
  Array.append (Array.sub out 0 no) ends

(* [q]'s outputs over the operands [args] of [env]'s program: each one's node
   and reach. *)
and inline st cs env (q : Program.t) args =
  inline_over st cs q (Array.map (operand st env) args)

and inline_over st cs (q : Program.t) operands =
  let sub = env_of ~split:st.split q in
  Array.iteri
    (fun k (u, r) ->
      let v = q.params.(k) in
      sub.nodes.(v) <- Some u;
      sub.reaches.(v) <- r)
    operands;
  program st cs sub;
  Array.map (operand st sub) q.outputs

let lowerings_made = Domain.DLS.new_key (fun () -> ref 0)
let lowerings () = !(Domain.DLS.get lowerings_made)

(* [lower ~name ~rigs p forms ~layouts ~starts ~donated] is [p] over arguments
   of [forms] on the devices [rigs], the first its own, each laid out over its
   run as [layouts] says, its run at [starts], the arguments [donated] says
   lending their storage where a result may take it, for the entry point
   [name]. *)
let lower ~name ~rigs ~split ~uploads (p : Program.t) (forms : form array)
    ~layouts ~starts ~donated =
  tolk @@ fun () ->
  let rig = List.hd rigs in
  incr (Domain.DLS.get lowerings_made);
  let st =
    {
      name;
      rig;
      device = Rig.name rig;
      issued = issued p forms;
      split;
      captures = [];
      bound = [];
      uploads;
      views = Ops.Tbl.create 8;
      dsts = Ops.Tbl.create 4;
      updates = Ops.Tbl.create 4;
      places = [];
    }
  in
  let env = env_of ~split:st.split ~donated p in
  let params =
    Array.mapi
      (fun k (F f) ->
        let var = p.params.(k) in
        let it = Is.singleton k in
        env.reaches.(var) <- { reads = it; own = it; sole = it };
        let shape = shape_of f in
        if numel shape = 0 then begin
          env.nodes.(var) <- Some (zeros f.dtype shape);
          None
        end
        else begin
          on_rig st f.placement "an argument";
          let device = device_at st f.placement in
          let b, u = storage ~device ~start:starts.(k) f.dtype layouts.(k) in
          env.nodes.(var) <- Some u;
          view_of st u;
          Some b
        end)
      forms
  in
  let cs = fresh_checks (int64 0) in
  program st cs env;
  (* Results lent their arguments' storage. *)
  let reaches = Array.map (fun (V y) -> reach env y) p.outputs in
  (* The class of a form: its dtype, size and placement, those of a size found
     by that size. *)
  let classes = Hashtbl.create 8 and count = ref 0 in
  let class_of (F f) =
    let n = numel (shape_of f) in
    let known = Option.value (Hashtbl.find_opt classes n) ~default:[] in
    let same (F g, _) =
      Nx.Dtype.equal f.dtype g.dtype
      && Nx.Placement.equal f.placement g.placement
    in
    match List.find_opt same known with
    | Some (_, c) -> c
    | None ->
        let c = !count in
        incr count;
        Hashtbl.replace classes n ((F f, c) :: known);
        c
  in
  let lends k =
    donated.(k)
    && Option.is_some params.(k)
    && (not (List.exists (fun r -> Is.mem k r.reads) cs.read))
    && L.is_contiguous layouts.(k)
    && L.offset layouts.(k) = 0
    && starts.(k) == aligned
  in
  let arguments =
    Array.mapi (fun k f -> if lends k then class_of f else -1) forms
  in
  let results =
    Array.map
      (fun (V y) -> if var env y >= 0 then class_of (form (V y)) else -1)
      p.outputs
  in
  (* The argument each result is, or [-1]. *)
  let argument = Array.make p.slots (-1) in
  Array.iteri (fun k v -> argument.(v) <- k) p.params;
  let kept =
    Array.map
      (fun (V y) ->
        match var env y with v when v >= 0 -> argument.(v) | _ -> -1)
      p.outputs
  in
  let lent = lend ~kept ~reaches ~classes:!count ~results ~arguments in
  let dtype j =
    let (F g) = form p.outputs.(j) in
    D.Any g.dtype
  in
  let buffer k = Option.get params.(k) in
  let view j s =
    let (D.Any dt) = dtype j in
    let (F g) = form p.outputs.(j) in
    read_back dt (shape_of g) s
  in
  (* The storage [u] names a state of, through reshapes. *)
  let rec storage u =
    match Ops.op u with
    | Tolk.Op.Reshape | Tolk.Op.After -> storage (Ops.nth u 0)
    | Tolk.Op.Buffer -> Some u
    | _ -> None
  in
  let given b =
    Array.exists (Option.fold ~none:false ~some:(( == ) b)) params
    || List.mem_assq b st.bound
  in
  (* Whether the storage [b] the program made holds a result of [f] as
     {!store} would. *)
  let holds (F f) b =
    (not (given b))
    && (not (packed f.dtype))
    && Tolk.Dtype.equal (Ops.dtype b) (tdtype f.dtype)
    && Shape.max_numel b = numel (shape_of f) * parts f.dtype
    && Ops.device b = Some (device_at st f.placement)
  in
  (* Each result that takes argument [k]'s storage where its kernel writes it,
     and the substitution that makes the kernel write there. A scatter's buffer
     becomes [k]'s, and where its target is the argument itself, which [k]'s
     storage holds already, so does the node that stored the target there; a
     scatter combines into one argument's storage at most. A result in storage
     the program made, as a kernel of its own or a loop's carry writes, takes
     [k]'s storage for that storage, one result per storage. Such a kernel may
     read the argument it writes, as a scatter whose updates come from its
     target does: it reads the argument as it was, as a call does
     ({!Tolk.Schedule.create_schedule}). *)
  let placing lent =
    let seen = Ops.Tbl.create 4 in
    List.filter_map
      (fun j ->
        let (V y) = p.outputs.(j) in
        let k = lent.(j) and v = var env y in
        if k < 0 || v < 0 || v = p.params.(k) then None
        else
          let u = node st env y in
          match Ops.Tbl.find_opt st.dsts (unshaped u) with
          | Some d when not (Ops.Tbl.mem seen d.buf) ->
              Ops.Tbl.replace seen d.buf ();
              let arg = Option.get env.nodes.(p.params.(k)) in
              let same = unshaped d.into == unshaped arg in
              let held = if same then d.filled else d.buf in
              Some (j, (held, buffer k))
          | Some _ -> None
          | None -> (
              match storage u with
              | Some b
                when holds (form p.outputs.(j)) b && not (Ops.Tbl.mem seen b)
                ->
                  Ops.Tbl.replace seen b ();
                  Some (j, (b, buffer k))
              | _ -> None))
      (List.init (Array.length p.outputs) Fun.id)
  in
  let placed = placing lent in
  (* The donated storage results take, and the runs of assemblies their pieces'
     kernels write, themselves in that storage. *)
  let pairs =
    let lent = List.map snd placed in
    let into u =
      if lent = [] then u else Ops.substitute ~calls:Skip ~pass:Once u lent
    in
    lent @ List.map (fun (b, run) -> (b, into run)) st.places
  in
  let sub u =
    match pairs with [] -> u | l -> Ops.substitute ~calls:Skip ~pass:Once u l
  in
  let nodes =
    Array.mapi
      (fun j (V y) ->
        match var env y with
        | v when v >= 0 && not (lent.(j) >= 0 && v = p.params.(lent.(j))) ->
            Some (sub (node st env y))
        | _ -> None)
      p.outputs
  in
  (* A stage is storage the program asks for, which tolk makes apart from every
     result's. A result's value stored into the result's storage, fresh or a
     donated argument's lent to it, computes the value's stage ({!staged}) there
     instead, where the storage holds it as {!store} would and no other result
     took it, and every other reader of the stage, as a loop that reads the
     value in storage, reads it there ([homes]). Stored apart, the result would
     be a copy of it. A stage nothing else reads is the value itself. *)
  let taken = Ops.Tbl.create 4 and homes = ref [] in
  (* [fill f o u] is the storage [o] once the result [u] of [f] is stored
     there. *)
  let fill (F f) o u =
    let s = staged u in
    if Ops.op s = Tolk.Op.Stage && holds (F f) s && not (Ops.Tbl.mem taken s)
    then begin
      Ops.Tbl.replace taken s ();
      let filled = store f.dtype o (Ops.nth s 0) in
      homes := (s, Shape.reshape filled (Shape.shape s)) :: !homes;
      filled
    end
    else store f.dtype o u
  in
  (* A kernel writing in its argument's storage has stored over it. *)
  let stored_over j k u =
    if List.mem_assoc j placed then Ops.base u
    else fill (form p.outputs.(j)) (buffer k) u
  in
  let assigned = assign ~nodes ~store:stored_over ~view lent in
  let stores = ref [] in
  let buffer ?(device = st.device) dt n =
    if packed dt then Ops.new_buffer device (D.bytes dt n) Uint8
    else Ops.new_buffer device (n * parts dt) (tdtype dt)
  in
  (* A result takes the storage its node names a state of, through reshapes,
     where the program made that storage, given it by no argument or capture, it
     holds the result as {!store} would, and no other result took it: a
     scatter's, an assembly's, the buffer a loop carries a value in, the output
     of a kernel of its own. That state is the storage's last: a lowering writes
     over a state only where it is no value, as a scatter over its fill of the
     target and a switch's branch over the carries of the one before. *)
  let own f u =
    match storage u with
    | Some b when holds f b && not (Ops.Tbl.mem taken b) -> Some b
    | _ -> None
  in
  let stored (F f) u =
    let n = numel (shape_of f) in
    if n = 0 then Empty
    else
      match own (F f) u with
      | Some b ->
          Ops.Tbl.replace taken b ();
          stores := Ops.base u :: !stores;
          Stored b
      | None ->
          let o = buffer ~device:(device_at st f.placement) f.dtype n in
          stores := fill (F f) o u :: !stores;
          Stored o
  in
  let outs =
    Array.mapi
      (fun j (V y) ->
        let f = Nx.Prim.form y in
        match var env y with
        | v when v >= 0 -> (
            on_rig st f.placement "a result";
            match lent.(j) with
            | k when k >= 0 && v = p.params.(k) -> Taken k
            | k when k >= 0 ->
                stores := Option.get assigned.stored.(j) :: !stores;
                Lent k
            | _ -> stored (F f) (assigned.read j (Option.get nodes.(j))))
        | _ -> (
            match elsewhere st y with
            | Some a -> Copied a
            | None ->
                on_rig st f.placement "a result";
                stored (F f) (capture st y)))
      p.outputs
  in
  let one ?device dt u =
    let o = buffer ?device dt 1 in
    stores := store dt o u :: !stores;
    o
  in
  let read u = assigned.read (-1) (sub u) in
  let checks =
    List.rev_map
      (fun (c : made) ->
        let device = Option.map Rig.name c.rig in
        let first = one ?device D.Int64 (read c.first) in
        let data =
          List.map
            (fun ((D.Any dt as d), u) -> (d, one ?device dt (read u)))
            c.data
        in
        ({ shape = c.shape; first; data; fail = c.fail; rig = c.rig } : check))
      cs.made
  in
  (* Whether every check holds: each one's first failure is its element
     count. *)
  let ok =
    match cs.made with
    | [] -> None
    | made ->
        let failing (c : made) =
          let count = int64 (numel c.shape) in
          moved
            (Ops.where (Ops.lt (read c.first) count) (int64 1) (int64 0))
            st.device
        in
        let failed =
          List.fold_left
            (fun acc c -> Ops.maximum acc (failing c))
            (int64 0) made
        in
        let held = Ops.eq failed (int64 0) in
        Some (one Nx.bool (Ops.where held (uint8 held 1) (uint8 held 0)))
  in
  (* Every reader of a stage a result holds reads the result's storage, the
     value of another such stage included: the substitution runs on what it
     substitutes. *)
  let sink =
    match (!stores, !homes) with
    | [], _ -> None
    | s, [] -> Some (Ops.sink (List.rev s))
    | s, homes ->
        Some
          (Ops.substitute ~calls:Skip ~pass:Fixed_point
             (Ops.sink (List.rev s))
             homes)
  in
  { sink; params; outs; checks; ok; bound = st.bound }

(* Linking *)

let debug = Tolk.Setting.bool ~reach:Process "RUNE_JIT_DEBUG" false

let report fmt =
  if Tolk.Setting.value debug then Printf.eprintf ("rune.jit: " ^^ fmt ^^ "\n%!")
  else Printf.ifprintf stderr fmt

(* The device of [rigs] that a graph names [name]. *)
let named rigs name =
  match List.find_opt (fun r -> String.equal (Rig.name r) name) rigs with
  | Some r -> r
  | None -> invalid_arg ("Rune.jit: no device named " ^ name)

(* A kernel searched at width [width] on the values [samples] a call passes,
   each candidate timed on the first device of [rigs] that its renderer's target
   is, on the slots of the first one timed, compiled on [parallel] domains, or
   as many as the [PARALLEL] setting gives. Devices of one target run one
   program alike, so any of them times it, and the search keeps what it measured
   under that device's part. *)
let search rigs ~parallel ~samples width k =
  report "searched a kernel at width %d" width;
  let target = (Tolk.Postrange.Scheduler.ren k).target in
  let compiles r =
    match Engine.target r with
    | t -> t = target
    | exception (Invalid_argument _ | Tolk.Device.Uncomputable _) -> false
  in
  let rig =
    match List.find_opt compiles rigs with
    | Some r -> r
    | None ->
        invalid_arg
          (Format.asprintf "Rune.jit: no device of target %a"
             Tolk.Helpers.Target.pp target)
  in
  let slots = ref None in
  let link call = Engine.link_call ~devices:(fun _ -> rig) call in
  (* Each sample starts from a cold cache, where a device's memory holds the
     scrub; where it cannot, the samples find what the caches hold. *)
  let scrub s =
    match Engine.scrub s with
    | scrub -> Some scrub
    | exception Rig.Out_of_memory _ ->
        report "searched warm: no memory for a scrub";
        None
  in
  let time ~vars s =
    let slots, scrub =
      match !slots with
      | Some b -> b
      | None ->
          let b = (Engine.slots s, scrub s) in
          slots := Some b;
          b
    in
    Engine.time ~vars ?scrub s slots
  in
  let search () =
    Tolk.Search.beam_search ~part:(Engine.part rig) ~link ~time ~samples width k
  in
  match parallel with
  | None -> search ()
  | Some p -> Tolk.Setting.context [ B (Tolk.Setting.parallel, p) ] search

(* The settings a caller may change around a call that change what tolk
   compiles: each setting that shapes it, and whether the engine links each
   kernel as a submission of its own, as it does for its reports. *)
type settings = (string * string) list * bool

(* [shaping beam] is tolk's settings that shape a program lowered at the width
   [beam], or at the settings' ({!Tolk.Jit.shaping}). It is made again only
   when tolk's settings change, so that reading it, as a call does to find its
   variant, allocates no list. *)
let shaping beam =
  let last = Atomic.make ([], []) in
  fun () ->
    let entries = Tolk.Setting.shaping () in
    let seen, shaped = Atomic.get last in
    if seen == entries then shaped
    else
      let shaped = Tolk.Jit.shaping ?beam () in
      Atomic.set last (entries, shaped);
      shaped

let settings shaping =
  (shaping (), Tolk.Setting.value Tolk.Setting.debug >= 2)

(* A program linked for one layout and phase of each argument and one value of
   the settings: the linked schedule, its variables, and the slot of each
   argument and output, [-1] for none. *)
type linked = {
  schedule : (Engine.t * (string * int) list) option;
  inputs : int;
  leaf_slots : int array;
  out_slots : int array;
  outs : out array;
  checks : (check * int * int list) list;
      (** Each check, the slot of its index and of each datum. *)
  ok : int option;  (** The slot of the flag that no check failed. *)
}

type variant = {
  layouts : L.t array;  (** Each argument's over its run ({!within}). *)
  starts : start array;
  donated : bool array;
  settings : settings;
  linked : (linked, string) result;
      (** [Error why] where the lowering or tolk declines the variant, which
          then evaluates. *)
}

(* The storage of a lowering's [sink] that a run binds, in slot order, their
   number, and the slot of each argument, output, check's buffers and flag,
   [-1] for none. *)
let slots l sink =
  let present = Ops.Tbl.create 16 in
  List.iter
    (fun u -> if Ops.op u = Tolk.Op.Buffer then Ops.Tbl.replace present u ())
    (Ops.toposort ~calls:Enter sink);
  let order = ref [] and next = ref 0 in
  let slot u =
    order := u :: !order;
    incr next;
    !next - 1
  in
  let leaf_slots =
    Array.map
      (function
        | Some b when Ops.Tbl.mem present b -> slot b | Some _ | None -> -1)
      l.params
  in
  let out_slots =
    Array.map
      (function
        | Stored o -> slot o | Lent _ | Taken _ | Copied _ | Empty -> -1)
      l.outs
  in
  let checks =
    List.map
      (fun (c : check) ->
        (c, slot c.first, List.map (fun (_, o) -> slot o) c.data))
      l.checks
  in
  let ok = Option.map slot l.ok in
  (List.rev !order, !next, leaf_slots, out_slots, checks, ok)

(* The schedule of a lowering's [sink] that a link takes. *)
let scheduled ~beam ~parallel rigs (l : lowered) sink inputs =
  tolk @@ fun () ->
  Engine.compile ?beam ~search:(search rigs ~parallel) ~devices:(named rigs)
    ~held_bufs:(List.map fst l.bound) ~inputs sink

let link ~beam ~parallel ~storage rigs l =
  match l.sink with
  | None ->
      {
        schedule = None;
        inputs = 0;
        leaf_slots = Array.map (fun _ -> -1) l.params;
        out_slots = Array.map (fun _ -> -1) l.outs;
        outs = l.outs;
        checks = [];
        ok = None;
      }
  | Some sink ->
      let order, inputs, leaf_slots, out_slots, checks, ok = slots l sink in
      let linear, vars = scheduled ~beam ~parallel rigs l sink order in
      let schedule =
        Engine.link ~devices:(named rigs) ~bound:l.bound ~storage linear
      in
      {
        schedule = Some (schedule, vars);
        inputs;
        leaf_slots;
        out_slots;
        outs = l.outs;
        checks;
        ok;
      }

(* Programs *)

(* Raises where [p]'s set, its first argument's or else its first result's, has
   no kernels to evaluate [p], which the compiler declines for [why]. *)
let unevaluable ~name (p : Program.t) forms why =
  let first =
    if Array.length forms > 0 then Some forms.(0)
    else if Array.length p.outputs > 0 then Some (form p.outputs.(0))
    else None
  in
  match first with
  | Some (F f)
    when not (Nx.Devices.has_kernels (Nx.Placement.devices f.placement)) ->
      invalid_arg
        (Printf.sprintf
           "%s: the compiler declines this program over %s (%s), and its set \
            has no kernels to evaluate it"
           name
           (Format.asprintf "%a" Nx.Placement.pp f.placement)
           why)
  | Some _ | None -> ()

(* An output's form, and for a placed one the layout and bytes of the memory
   its result takes and its device, the program's where it lies whole on
   none. *)
type output = { form : form; contiguous : L.t; bytes : int; rig : Rig.t }

let output_of rig (F f as form) =
  let shape = shape_of f in
  {
    form;
    contiguous = L.contiguous (Iarray.of_array shape);
    bytes = D.bytes f.dtype (numel shape);
    rig = Option.value (device_of f.placement) ~default:rig;
  }

type t = {
  name : string;
  rig : Rig.t;
  rigs : Rig.t list;  (** The devices of the program's values, [rig] first. *)
  source : Program.t;  (** The program as traced, which evaluates. *)
  source_forms : form array;  (** The forms [source] was traced at. *)
  split : Pieces.t option;
      (** Where the program is split, how its pieces make its arguments and
          results ({!Pieces}). *)
  program : Program.t;
  forms : form array;
  targets : int array;
      (** For a split program, each argument's device's compile target, as a
          number that arguments on devices of one target share ({!targets}). *)
  results : output array;  (** Each output's, read once. *)
  beam : int option;  (** The search width the caller gave. *)
  parallel : int option;
  shaping : unit -> (string * string) list;  (** {!shaping} at [beam]. *)
  lock : Mutex.t;
  variants : variant list Atomic.t;
  uploads : upload list ref;
      (** The copies of the constants of other devices, made by the first
          lowering, under [lock]. *)
  mutable first : ((L.t array * start array * bool array) * lowered) option;
      (** The lowering {!make} made, and its layouts, starts and donation, until
          the first variant takes it, under [lock]: a program's first call
          lowers it once. *)
}

(* The program's device: the one its first argument, or else its first result,
   lies whole on. *)
let device (p : Program.t) forms =
  let first = ref None in
  let consider (F f) =
    match !first with
    | None -> (
        match device_of f.placement with
        | Some r -> first := Some r
        | None ->
            decline "a value placed at %s, over several devices"
              (Format.asprintf "%a" Nx.Placement.pp f.placement))
    | Some _ -> ()
  in
  Array.iter consider forms;
  Array.iter (fun v -> consider (form v)) p.outputs;
  match !first with
  | Some r when Rig.computes r -> r
  | Some r -> decline "a value on %s, which computes nothing" (Rig.name r)
  | None -> decline "no value"

(* The device a program over several devices computes on, where its checks
   and an iterate's stop lie: that of its first argument's first piece, or else
   of the first value an equation reads or places, or else of its first
   result's. *)
let home (p : Program.t) forms =
  let first (type d) (q : d Nx.Placement.t) shape =
    Pieces.rig_of (fst (Nx.Prim.pieces q shape).(0))
  in
  let of_form (F f) = first f.placement (shape_of f) in
  let of_value (type v s d) (x : (v, s, d) Nx.t) =
    first (Nx.placement x) (Nx.shape x)
  in
  if Array.length forms > 0 then of_form forms.(0)
  else
    let read =
      Array.find_map
        (function
          | Op { op = Place (q, x); _ } -> Some (first q (Nx.shape x))
          | Op { op; _ } -> (
              match Nx.Prim.operands op with
              | Nx.Prim.Operands (Nx.Prim.Any x :: _) -> Some (of_value x)
              | Nx.Prim.Operands [] -> None)
          | Do { c; _ } -> (
              match Program.operands c with
              | V x :: _ -> Some (of_value x)
              | [] -> None))
        p.eqns
    in
    match read with
    | Some r -> r
    | None -> of_form (form p.outputs.(0))

(* The devices of a split program's values, in the order the program meets
   them, each of which computes. Each device's kernels compile for its own
   target. *)
let rigs (p : Program.t) forms =
  let seen = ref [] in
  let note placement =
    let r = Pieces.rig_of placement in
    if not (List.exists (Rig.equal r) !seen) then begin
      if not (Rig.computes r) then
        decline "a value on %s, which computes nothing" (Rig.name r);
      seen := r :: !seen
    end
  in
  let value (type v s d) (x : (v, s, d) Nx.t) = note (Nx.placement x) in
  Array.iter (fun (F f) -> note f.placement) forms;
  (* A loop's step computes on the devices of its operations. *)
  let rec eqns (p : Program.t) =
    Array.iter
      (function
        | Op { op; _ } -> (
            let (Nx.Prim.Operands xs) = Nx.Prim.operands op in
            List.iter (fun (Nx.Prim.Any x) -> value x) xs;
            match op with
            | Place (q, _) -> note q
            | Map { at = Some q; _ } -> note q
            | Reduce { at = Some q; _ } -> note q
            | Scan { at = Some q; _ } -> note q
            | _ -> ())
        | Do { c; _ } ->
            List.iter (fun (V x) -> value x) (Program.operands c);
            List.iter eqns (Program.carried c))
      p.eqns
  in
  eqns p;
  Array.iter (fun (V y) -> value y) p.outputs;
  match List.rev !seen with [] -> decline "no value" | rigs -> rigs

(* Whether two settings are equal: [Tolk.Setting.shaping] gives one list while
   no setting changes, so equal lists are mostly one. *)
let same_settings ((s, d) : settings) ((s', d') : settings) =
  Bool.equal d d' && (s == s' || s = s')

(* Whether [v] is the variant of a call over [leaves], each [offs] elements
   past its run's start, at [starts]: each leaf's layout over its run is
   [v]'s. *)
let same_variant leaves offs starts donated settings v =
  Array.for_all2 ( == ) v.starts starts
  && Array.for_all2 Bool.equal v.donated donated
  && same_settings v.settings settings
  &&
  let same = ref true in
  for k = 0 to Array.length leaves - 1 do
    if !same then begin
      let (A.Any a) = leaves.(k) in
      let w = v.layouts.(k) in
      same := offs.(k) = L.offset w && same_axes (A.layout a) w
    end
  done;
  !same

(* A split program holds no memory between calls: each call makes its
   devices' arenas before its first kernel and returns them after its last,
   so a device holds between calls only the values its caller keeps, and
   within one what its plan places at once. *)
let storage t : Engine.storage =
  if Option.is_some t.split then Per_run else Linked

(* A leaf's layout over its run ({!within}). *)
let layout_of (A.Any a) = within (A.dtype a) (A.layout a)
let variants_made = Domain.DLS.new_key (fun () -> ref 0)
let variants () = !(Domain.DLS.get variants_made)

let variant t leaves offs starts donated settings =
  let find () =
    List.find_opt
      (same_variant leaves offs starts donated settings)
      (Atomic.get t.variants)
  in
  match find () with
  | Some v -> v
  | None -> (
      Mutex.protect t.lock @@ fun () ->
      match find () with
      | Some v -> v
      | None ->
          let first = t.first in
          t.first <- None;
          let layouts = Array.map layout_of leaves in
          let lowered () =
            match first with
            | Some ((l, ph, d), lowered)
              when Array.for_all2 L.equal l layouts
                   && Array.for_all2 ( == ) ph starts
                   && Array.for_all2 Bool.equal d donated ->
                lowered
            | _ ->
                lower ~name:t.name ~rigs:t.rigs ~split:(Option.is_some t.split)
                  ~uploads:t.uploads t.program t.forms ~layouts ~starts ~donated
          in
          (* A declined variant is kept; another failure, as a compiler's or
             an interrupted search, keeps nothing and raises. *)
          let linked =
            match
              link ~beam:t.beam ~parallel:t.parallel ~storage:(storage t)
                t.rigs
                (lowered ())
            with
            | l -> Ok l
            | exception Declined why ->
                report "evaluates a variant uncompiled: %s" why;
                Error why
          in
          let v = { layouts; starts; donated; settings; linked } in
          Atomic.set t.variants (v :: Atomic.get t.variants);
          incr (Domain.DLS.get variants_made);
          v)

(* The variant that a call over [args], each on the program's one device, reads,
   as their forms tell it: each argument's layout over its run and its donation,
   its run starting where it would in memory that starts on 16 bytes. Reading
   their memory for the starts would share it, so that no result would take a
   donated argument's. Where a start differs, the call lowers its variant
   again. *)
let foreseen args =
  ( Array.map
      (fun (V x) ->
        let f = Nx.Prim.form x in
        within f.dtype f.layout)
      args,
    Array.map
      (fun (V x) ->
        let f = Nx.Prim.form x in
        start_in f.dtype f.layout)
      args,
    Array.map (fun (V x) -> Nx.Prim.donated x) args )

(* A program runs on one machine ({!Tolk_engine.link}), so devices of several
   are the caller's mistake. *)
let one_machine rigs =
  let host = Rig.host_of (List.hd rigs) in
  if List.exists (fun r -> not (Rig.equal (Rig.host_of r) host)) rigs then
    invalid_arg
      (Printf.sprintf
         "Rune.jit: the program computes on devices of several machines, \
          [%s]; a compiled program runs on one machine"
         (String.concat "; " (List.map Rig.name rigs)))

(* Each argument's device's compile target, numbered: devices of one target run
   one program alike ({!Engine.target}). An argument on no one device, or on one
   no target computes on, takes a number of its own. *)
let targets forms =
  let seen = ref [] in
  let number i (F f) =
    match Option.map Engine.target (device_of f.placement) with
    | Some t -> (
        let key = (t.device, t.renderer, t.arch) in
        match List.assoc_opt key !seen with
        | Some n -> n
        | None ->
            let n = List.length !seen in
            seen := (key, n) :: !seen;
            n)
    | None -> -1 - i
    | exception (Invalid_argument _ | Tolk.Device.Uncomputable _) -> -1 - i
  in
  Array.mapi number forms

let make ~name ?beam ?parallel ?first p forms =
  match
    let home = if Pieces.needed p forms then Some (home p forms) else None in
    let split =
      Option.map (fun home -> Pieces.split ~name ~home p forms) home
    in
    let source = p and source_forms = forms in
    let p, forms, rigs =
      match (split, home) with
      | Some s, Some home ->
          List.iter (report "%s") s.moves;
          let others = List.filter (fun r -> not (Rig.equal r home)) in
          (s.program, s.forms, home :: others (rigs s.program s.forms))
      | _ -> (p, forms, [ device p forms ])
    in
    let p = Narrow.program p in
    let rig = List.hd rigs in
    one_machine rigs;
    let uploads = ref [] in
    let lower (layouts, starts, donated) =
      lower ~name ~rigs ~split:(Option.is_some split) ~uploads p forms ~layouts
        ~starts ~donated
    in
    let contiguous =
      ( Array.map
          (fun (F f) -> within f.dtype (L.contiguous (L.shape f.layout)))
          forms,
        Array.map (fun _ -> aligned) forms,
        Array.map (fun _ -> false) forms )
    in
    (* Lowered at the first call's variant, which that call then links, or
       over C-contiguous arguments where lowering declines that variant or
       there is none, as for a split program: a decline there declines the
       program. *)
    let first, lowered =
      let at_contiguous () = (contiguous, lower contiguous) in
      let one_device args =
        Option.is_none split && Array.length args = Array.length forms
      in
      match first with
      | Some args when one_device args -> (
          let v = foreseen args in
          match lower v with
          | lowered -> (v, lowered)
          | exception Declined _ -> at_contiguous ())
      | Some _ | None -> at_contiguous ()
    in
    {
      name;
      rig;
      rigs;
      source;
      source_forms;
      split;
      program = p;
      forms;
      targets = (if Option.is_some split then targets forms else [||]);
      results = Array.map (fun v -> output_of rig (form v)) p.outputs;
      beam;
      parallel;
      shaping = shaping beam;
      lock = Mutex.create ();
      variants = Atomic.make [];
      uploads;
      first = Some (first, lowered);
    }
  with
  | t -> Ok t
  | exception Declined why -> Error why

(* Each leaf of a split program's arguments, an argument's piece: the
   argument and the piece's position in its placement. Unsplit, leaf [k] is
   argument [k], at position [0]. *)
let owners t =
  match t.split with
  | None -> None
  | Some s ->
      Some
        (Array.concat
           (Array.to_list
              (Array.mapi (fun k n -> Array.init n (fun j -> (k, j))) s.args)))

(* [share t o layouts offs starts] gives each piece of a split program's
   argument the start it holds with the pieces it can share a kernel with: the
   pieces of its argument ([o], {!owners}) on devices of its target whose
   layout over their run is its own, of the pieces' [layouts], each [offs]
   elements past its run's start. That start is the greatest
   alignment modulo which their phases agree. Pieces of one host array at [0]
   and [8] bytes past 16, as two devices of host memory read them, start on 8
   bytes, and their devices run one kernel. A start is shared in place: a piece
   given its group's start gives the group that start again. *)
let share t o layouts offs starts =
  let n = Array.length o in
  let first = ref 0 in
  for i = 0 to n - 1 do
    (* The argument's pieces lie in a row, from [!first]. *)
    if fst o.(i) <> fst o.(!first) then first := i;
    let s = starts.(i) in
    let d = ref s.align in
    let j = ref !first in
    while !j < n && fst o.(!j) = fst o.(i) do
      if
        !j <> i
        && t.targets.(i) = t.targets.(!j)
        && offs.(i) = offs.(!j)
        && same_axes layouts.(i) layouts.(!j)
      then d := !d lor starts.(!j).align lor (starts.(!j).phase - s.phase);
      incr j
    done;
    let align = !d land - !d in
    starts.(i) <- start ~align ~phase:(s.phase mod align)
  done

(* The arguments of a call as nx's consumer takes them: operands of one set, the
   first's. *)
type operands = Operands : 'd Nx.Prim.any list -> operands [@@unboxed]

(* [args], of which there is one or more, as {!operands}. *)
let operands ~by args =
  let (V x0) = args.(0) in
  let set = Nx.Placement.devices (Nx.placement x0) in
  let any (V y) =
    match Nx.Prim.coerce (Nx.dtype y) set y with
    | Some y -> Nx.Prim.Any y
    | None -> invalid_arg (by ^ ": arguments on several sets")
  in
  Operands (List.map any (Array.to_list args))

(* Footprints *)

(* The bytes each device of [t] and the host hold of a call over arguments at
   the variant that call links ({!make}'s first): what a link of its schedule
   makes there ({!Engine.footprint}), its results but those that take an
   argument's memory, the copies of the arguments whose memory a result is
   planned into and the call is not given, and the copies of constants of other
   devices its lowering made. *)
let footprint t args =
  (* The variant a call over [args] links: their arrays' layouts, a cut value's
     pieces' own, each run starting where it would in memory that starts on 16
     bytes; over stand-ins, {!make}'s first. *)
  let traced (V x) = Option.is_some (Nx.Prim.owner x) in
  let first = t.first in
  let owners = owners t in
  let wanted =
    if Array.exists traced args then Option.map fst first
    else
      let pieces (V x) = Iarray.to_array (Nx.Repr.layouts x) in
      let layouts (V x as a) = Array.map (within (Nx.dtype x)) (pieces a) in
      let starts (V x as a) = Array.map (start_in (Nx.dtype x)) (pieces a) in
      let donated (V x) = Nx.Prim.donated x in
      match owners with
      | None ->
          Some
            ( Array.map (fun a -> (layouts a).(0)) args,
              Array.map (fun a -> (starts a).(0)) args,
              Array.map donated args )
      | Some o ->
          let at f =
            let each = Array.map f args in
            Array.map (fun (k, j) -> each.(k).(j)) o
          in
          let starts = at starts and layouts = at layouts in
          share t o layouts (Array.map L.offset layouts) starts;
          Some (layouts, starts, Array.map (fun (k, _) -> donated args.(k)) o)
  in
  let lowered =
    match (first, wanted) with
    | Some ((l, ph, d), lowered), Some (l', ph', d')
      when Array.for_all2 L.equal l l'
           && Array.for_all2 ( == ) ph ph'
           && Array.for_all2 Bool.equal d d' ->
        lowered
    | _, Some (layouts, starts, donated) ->
        lower ~name:t.name ~rigs:t.rigs ~split:(Option.is_some t.split)
          ~uploads:t.uploads t.program t.forms ~layouts ~starts ~donated
    | _, None -> invalid_arg (t.name ^ ": a program already linked")
  in
  let storage = storage t in
  let linked =
    match lowered.sink with
    | None -> []
    | Some sink ->
        let inputs, _, _, _, _, _ = slots lowered sink in
        let linear, _ =
          scheduled ~beam:t.beam ~parallel:t.parallel t.rigs lowered
            sink inputs
        in
        Engine.footprint ~devices:(named t.rigs) ~bound:lowered.bound ~storage
          linear
  in
  let held = List.map (fun (r, n) -> (r, ref n)) linked in
  let held =
    List.fold_left
      (fun held r ->
        if List.exists (fun (r', _) -> Rig.equal r r') held then held
        else held @ [ (r, ref 0) ])
      held t.rigs
  in
  let add r n =
    match List.find_opt (fun (r', _) -> Rig.equal r r') held with
    | Some (_, total) -> total := !total + Rig.allocation r n
    | None -> ()
  in
  (* Whether a call copies leaf [k], whose memory a result is planned into
     ({!linked}): where nx's consumer would not give it the memory of that
     argument's array. A stand-in has no memory to refuse. *)
  let operands = lazy (operands ~by:t.name args) in
  let copied k =
    let k, piece = match owners with None -> (k, 0) | Some o -> o.(k) in
    (not (traced args.(k)))
    &&
    let (Operands xs) = Lazy.force operands in
    not (Nx.Prim.Consumer.takes xs k ~piece)
  in
  Array.iteri
    (fun j -> function
      | Stored _ | Copied _ -> add t.results.(j).rig t.results.(j).bytes
      (* The copy is of the argument's bytes on its device, which are the
         result's: an argument lends to a result of its dtype, size and
         placement. *)
      | Lent k | Taken k ->
          if copied k then add t.results.(j).rig t.results.(j).bytes
      | Empty -> ())
    lowered.outs;
  List.iter
    (fun u -> add (Rig.Buffer.device u.copy) (Rig.Buffer.length u.copy))
    !(t.uploads);
  List.map (fun (r, n) -> (r, !n)) held

(* Calls *)

let evaluations_made = Domain.DLS.new_key (fun () -> ref 0)
let evaluations () = !(Domain.DLS.get evaluations_made)
let evaluated_call () = incr (Domain.DLS.get evaluations_made)

(* A consumer of a call's arguments, read through {!arrays_of}, {!take_of} and
   {!value_of}: one block per call rather than a closure per reader.
   [Unclaimed] stands for a call without arguments, which reads none. *)
type consumer =
  | Consumer : 'd Nx.Prim.Consumer.t * value array -> consumer
  | Unclaimed of string

let unclaimed by = invalid_arg (by ^ ": no argument")

(* The arrays of argument [k]. *)
let arrays_of c k =
  match c with
  | Consumer (c, _) -> Nx.Prim.Consumer.arrays c k
  | Unclaimed by -> unclaimed by

(* The memory of argument [k]'s array [a] on the device at position [piece] of
   its placement for a result, if it may take it ({!Nx.Prim.Consumer.take}). *)
let take_of c k ~piece (A.Any a) =
  match c with
  | Consumer (c, _) ->
      Option.map A.buffer
        (Nx.Prim.Consumer.take c k ~piece (A.dtype a) (A.layout a))
  | Unclaimed by -> unclaimed by

(* Argument [k] as a value of its own, owning its memory where a donation of
   it may write there ({!Nx.Prim.Consumer.value}). *)
let value_of c k =
  match c with
  | Consumer (c, args) ->
      let (V x) = args.(k) in
      V (Nx.Prim.Consumer.value c k (Nx.dtype x))
  | Unclaimed by -> unclaimed by

(* [consumed ~by args f] is [f c] under a consumer [c] of [args]. *)
let consumed ~by args f =
  if Array.length args = 0 then f (Unclaimed by)
  else
    let (Operands xs) = operands ~by args in
    Nx.Prim.Consumer.with_ ~by xs (fun c -> f (Consumer (c, args)))

(* The array of the output [r] over [buffer], or else over fresh memory. *)
let array_of r buffer =
  let (F f) = r.form in
  let buffer =
    match buffer with Some b -> b | None -> Rig.Buffer.create r.rig r.bytes
  in
  A.Any (A.v f.dtype r.contiguous buffer)

let value r a =
  let (F f) = r.form in
  V
    (Nx.Repr.unsafe_of_array (Nx.Placement.devices f.placement)
       (A.expect f.dtype a))

(* The results of [t] from the buffers of its program's outputs ({!array_of}):
   each the output's array, or, where [t] is split, a value over several
   devices gathered from its pieces' arrays. *)
let results t buffers =
  match t.split with
  | None -> Array.mapi (fun j r -> value r (array_of r buffers.(j))) t.results
  | Some s ->
      let arrays = Array.mapi (fun j r -> array_of r buffers.(j)) t.results in
      Array.map
        (function
          | Pieces.One j -> value t.results.(j) arrays.(j)
          | Over (F f, js) ->
              let array j = A.expect f.dtype arrays.(j) in
              let arrays = Iarray.map array (Iarray.of_array js) in
              V (Nx.Repr.unsafe_of_shards f.placement arrays))
        s.outputs

(* Evaluation *)

(* [p] over [args], its arguments then its totals' running values in. *)
let eval_all ?donated (p : Program.t) args =
  let n = Array.length args - Array.length p.adds in
  let totals = Array.sub args n (Array.length p.adds) in
  eval ~totals ?donated p (Array.sub args 0 n)

(* Whether [y] lies over memory a donated argument's last reader took, the
   argument's buffer dead, and over no live memory of [arrays]: such a
   result is the call's own. Any other is copied, as one may lie over an
   argument or a constant, and no value over the arrays a consumer reads may
   outlive it. *)
let took arrays ys =
  let buffers = List.concat_map Array.to_list arrays in
  let dead (A.Any a) = Option.is_some (Rig.Buffer.dead (A.buffer a)) in
  let over keep b =
    List.exists
      (fun (A.Any a as x) -> keep x && Rig.Buffer.overlaps b (A.buffer a))
      buffers
  in
  Array.for_all
    (fun (A.Any a) ->
      let b = A.buffer a in
      over dead b && not (over (fun x -> not (dead x)) b))
    ys

(* [p] evaluated over the arrays of a consumer of [args]. Each argument is a
   value of its own over them, owning the memory of a donated one that no
   other argument shares, which goes to its last reader as a donation that
   may write over it. The first result written so over a donated argument's
   memory is the call's, and every other result is copied. A value over an
   argument's memory shares it for good, so a later donation of that
   argument computes into fresh memory: the cost of this path. *)
let evaluated ~fresh p args c =
  let donated = Array.map (fun (V x) -> Nx.Prim.donated x) args in
  let values = Array.mapi (fun k _ -> value_of c k) args in
  (* A callback may keep what it receives, so it receives copies. *)
  let values =
    if Program.holds Program.calls p then
      Array.map (fun (V x) -> V (Nx.copy x)) values
    else values
  in
  (* Without a donated argument the evaluation owns nothing. *)
  let donated = if Array.exists Fun.id donated then Some donated else None in
  let out = eval_all ?donated p values in
  if fresh then out
  else
    (* The results' arrays, read under a consumer of their own, which leaves
       their memory unshared. *)
    let arrays = List.init (Array.length args) (arrays_of c) in
    (* A donated argument's memory lends to one result at most, the first:
       a result over memory an earlier kept result holds is copied. *)
    let kept =
      consumed ~by:"Rune.jit" out (fun r ->
          let held = ref [] in
          Array.init (Array.length out) (fun i ->
              let ys = arrays_of r i in
              let bs = Array.map (fun (A.Any a) -> A.buffer a) ys in
              let shares b = List.exists (Rig.Buffer.overlaps b) !held in
              let keep = took arrays ys && not (Array.exists shares bs) in
              if keep then held := Array.to_list bs @ !held;
              keep))
    in
    Array.mapi (fun i (V y as v) -> if kept.(i) then v else V (Nx.copy y)) out

let evaluate ~fresh ~name p args =
  if Array.exists (fun (V x) -> Nx.Prim.donated x) args then
    consumed ~by:name args (fun c -> evaluated ~fresh p args c)
  else
    (* Each result is a copy. [eval] returns an argument or a constant as
       itself, and a reshape of one lies over its memory. *)
    let out = eval_all p args in
    if fresh then out else Array.map (fun (V y) -> V (Nx.copy y)) out

(* The layout of one element, made once: a call that checks reads its flag
   through it. *)
let single = L.contiguous (Iarray.of_list [ 1 ])

(* The element of the one-element array over [b], read on the host. *)
let element (type v s) (dt : (v, s) D.t) b : A.any =
  let a = A.v dt single b in
  A.Any (A.to_device Rig.host a)

(* The index of C-order position [i] of [shape]. *)
let unravel shape i =
  let r = Array.length shape in
  let index = Array.make r 0 and rest = ref i in
  for d = r - 1 downto 0 do
    index.(d) <- !rest mod shape.(d);
    rest := !rest / shape.(d)
  done;
  index

(* [c]'s failure if it failed, its index below its element count, read from
   the buffers of its index and its data. *)
let failure ((c : check), first, data) =
  let at = A.expect D.Int64 (element D.Int64 first) in
  let i = Int64.to_int (A.get at (Iarray.of_list [ 0 ])) in
  if i >= numel c.shape then None
  else
    let data = List.map2 (fun (D.Any dt, _) b -> element dt b) c.data data in
    Some (c.fail (unravel c.shape i) data)

(* Issues the call's checks as one check of nx on the program's set, over the
   flag in [slots.(s)]: its failure is the first check's that failed, in the
   program's order, raised at once on the host and at the next wait on another
   set ({!Nx.section-waiting}). The buffers it reads are the call's own, which
   no donation reaches, so the check holds none of them. *)
let issue_checks t v slots s =
  let flag = A.v Nx.bool single (Option.get slots.(s)) in
  let checks =
    List.map
      (fun (c, first, data) ->
        (c, Option.get slots.(first), List.map (fun d -> Option.get slots.(d)) data))
      v.checks
  in
  let by = t.name in
  (* The failure of the first failing check in the program's order. *)
  let fail _ () =
    match List.find_map failure checks with
    | Some e -> e
    | None -> invalid_arg (by ^ ": a failed check without a failure")
  in
  let (F f) = issued t.program t.forms in
  let ok = Nx.Repr.unsafe_of_array (Nx.Placement.devices f.placement) flag in
  Nx.Prim.eval ~by (Check { ok; data = []; fail; lanes = 0 })

(* A buffer for one element of [dt]. *)
let one rig (type v s) (dt : (v, s) D.t) = Rig.Buffer.create rig (D.bytes dt 1)

(* [c]'s memory of leaf [j]'s array [a] for a result, the piece of its
   argument [owners] names. *)
let lent c owners j a =
  match owners with
  | None -> take_of c j ~piece:0 a
  | Some o ->
      let k, piece = o.(j) in
      take_of c k ~piece a

let rec run t args =
  (* A split program reads each piece of an argument as an argument of its
     own, and a donated argument's pieces each lend their device's memory.
     An unsplit call builds no owners. *)
  let owners = owners t in
  let donated =
    match owners with
    | None -> Array.map (fun (V x) -> Nx.Prim.donated x) args
    | Some o ->
        Array.map
          (fun (k, _) ->
            let (V x) = args.(k) in
            Nx.Prim.donated x)
          o
  in
  consumed ~by:t.name args @@ fun c ->
  (* An unsplit program's leaf [k] is argument [k]'s one array. *)
  let leaves =
    match owners with
    | None -> Array.init (Array.length args) (fun k -> (arrays_of c k).(0))
    | Some _ -> Array.concat (List.init (Array.length args) (arrays_of c))
  in
  (* Each leaf's offset from its run's start and the run's start, found once a
     call. *)
  let n = Array.length leaves in
  let offs = Array.make n 0 and starts = Array.make n aligned in
  for k = 0 to n - 1 do
    let (A.Any a) = leaves.(k) in
    let l = A.layout a and dt = A.dtype a in
    if L.numel l = 0 then offs.(k) <- L.offset l
    else begin
      let first = run_start dt l in
      offs.(k) <- L.offset l - first;
      starts.(k) <- start_at (A.buffer a) (first * D.bits dt / 8)
    end
  done;
  (match owners with
  | None -> ()
  | Some o ->
      share t o (Array.map (fun (A.Any a) -> A.layout a) leaves) offs starts);
  match (variant t leaves offs starts donated (settings t.shaping)).linked with
  | Error why ->
      unevaluable ~name:t.name t.source t.source_forms why;
      evaluated_call ();
      evaluated ~fresh:false t.source args c
  | Ok v -> linked t v leaves offs c owners

(* [linked t v leaves offs c owners] runs the variant [v] of [t] on the arrays
   of its arguments under the call's consumer [c], [leaves], each [offs]
   elements past its run's start. *)
and linked t v leaves offs c owners =
  let slots = Array.make v.inputs None in
  (* The run an argument binds: its buffer itself where the run is all of
     it. *)
  let run_of k =
    let (A.Any a) = leaves.(k) in
    let l = A.layout a and dt = A.dtype a in
    let _, hi = L.span l in
    let first = (L.offset l - offs.(k)) * D.bits dt / 8 in
    let length = D.bytes dt hi - first in
    let b = A.buffer a in
    if first = 0 && length = Rig.Buffer.length b then b
    else Rig.Buffer.view b ~first ~length
  in
  (* A lending argument's memory, or a copy of it on its device where nx's
     consumer does not give its memory, as where another value reads it. *)
  let lending = Array.make (Array.length leaves) None in
  let lend k =
    match lending.(k) with
    | Some b -> b
    | None ->
        let b =
          match lent c owners k leaves.(k) with
          | Some b -> b
          | None ->
              let src = run_of k in
              let dst =
                Rig.Buffer.create (Rig.Buffer.device src)
                  (Rig.Buffer.length src)
              in
              Rig.Buffer.copy ~src ~dst;
              report
                "a donated argument copied: the call is not given its memory";
              dst
        in
        lending.(k) <- Some b;
        b
  in
  Array.iter (function Lent k | Taken k -> ignore (lend k) | _ -> ()) v.outs;
  Array.iteri
    (fun k s ->
      if s >= 0 then
        slots.(s) <-
          Some (match lending.(k) with Some b -> b | None -> run_of k))
    v.leaf_slots;
  let buffers =
    Array.mapi
      (fun j s ->
        match v.outs.(j) with
        | Lent k | Taken k -> lending.(k)
        | Stored _ ->
            let b = Rig.Buffer.create t.results.(j).rig t.results.(j).bytes in
            slots.(s) <- Some b;
            Some b
        | Copied src ->
            (* Queued: the stamps order a later access of [dst] after it. *)
            let length = Rig.Buffer.length src in
            let dst = Rig.Buffer.create (Rig.Buffer.device src) length in
            if length > 0 then
              ignore
                (Rig.Buffer.submit_copy ~src ~dst [| Rig.Buffer.row length |]);
            Some dst
        | Empty -> None)
      v.out_slots
  in
  (* A variant has a flag exactly where it checks. Matched rather than
     iterated, so that a call that checks nothing allocates no closure. *)
  (match v.ok with
  | None -> ()
  | Some s ->
      List.iter
        (fun ((c : check), first, data) ->
          let rig = Option.value c.rig ~default:t.rig in
          slots.(first) <- Some (one rig D.Int64);
          List.iter2
            (fun (D.Any dt, _) s -> slots.(s) <- Some (one rig dt))
            c.data data)
        v.checks;
      slots.(s) <- Some (one t.rig Nx.bool));
  (match v.schedule with
  | None -> ()
  | Some (l, vars) -> Engine.run ~vars l slots);
  (match v.ok with None -> () | Some s -> issue_checks t v slots s);
  results t buffers
