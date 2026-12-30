(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* Load valid simplification *)

(* A load in the index runs whatever [valid], so its own index cannot assume it:
   a gather through a pad would read its indices outside the pad. Each load is
   held while [valid] simplifies the arithmetic around it. The laws order a sum
   by the loads in it, so the index is simplified again once they are back. *)
let simplify_valid_load buf start_idx valid =
  let loads =
    List.filter
      (fun u -> op u = Op.Load)
      (Nodes.to_list (backward_slice_with_self ~calls:Skip start_idx))
  in
  let held =
    hold
      (sink [ valid; start_idx ])
      (List.map (fun l -> (l, (vmin l, vmax l))) loads)
  in
  let sub u = substitute ~calls:Skip ~pass:Fixed_point u held in
  let idx = Symbolic.uop_given_valid (sub valid) (sub start_idx) in
  let idx = release idx held in
  if idx == start_idx then None
  else
    let idx = simplify idx in
    if idx == simplify start_idx then None
    else Some (index buf [ Shape.valid idx valid ])

let indexing_simplify =
  Pattern_matcher.v (fun () ->
      [
        Pattern_matcher.rule
          (Upat.op Op.Index ~src:[ Upat.var "buf"; Shape.invalid_gate ])
          (fun m -> simplify_valid_load (m "buf") (m "x") (m "cond"));
      ])

(* Whether the index [idx] lies outside [buf] whatever its value. *)
let outside buf idx =
  let size = `Int (Bigint.of_int (List.hd (max_shape buf))) in
  Dtype.Value.(vmax idx < `Int Bigint.zero || size <= vmin idx)

let pm_drop_outside =
  Pattern_matcher.v (fun () ->
      [
        Pattern_matcher.rule
          (Upat.op Op.Index ~src:[ Upat.var "buf"; Shape.invalid_gate ])
          (fun m ->
            let buf = m "buf" and x = m "x" in
            if outside buf x then Some (index buf [ expand invalid (shape x) ])
            else None);
      ])

(* Element types *)

(* The types whose consecutive elements merge on any renderer that supports
   vectors: 32- and 16-bit floats, 32-bit integers and 8-bit floats. *)
let merged = Dtype.([ Float32; Float16; Int32; Uint32 ] @ fp8s)

(* Whether accesses of [dt] merge into vectors of 4 or 2 where [r]'s vector
   registers are not known, as a GPU's: the [merged] types, bfloat16 on a GPU,
   and bytes where the renderer holds them as words. A GPU merges bfloat16
   accesses as float16's: a tensor core's operands, loaded two bytes at a time,
   made an RTX 5000 Ada's bfloat16 products 1.5 times slower than its float16
   ones. Bytes merge where the renderer holds the merged bytes as one integer
   word, read by shifts and written as an or of shifted bytes: a tensor core's
   lane reads an MXFP4 weight's codes two bytes at a time, and one access of
   each byte costs an instruction and a request of the cache. A dropout's draw
   of boolean masks stored a byte at a time took three times as long as stored
   by words. A word leaves no vector of bytes for a compiler's load combine to
   fold at a wrong address, as LLVM folds an or of bytes in descending addresses
   from vector loads ([read_apart]). *)
let merges_four (r : Renderer.t) dt =
  r.supports_float4
  && (Dtype.mem dt merged
     || (Dtype.equal dt Dtype.Bfloat16 && r.target.device <> "CPU")
     || (Dtype.equal dt Dtype.Uint8 && r.byte_words))

let sixteen_bits dt = Dtype.mem dt Dtype.[ Float16; Bfloat16 ]

(* Groups *)

(* The accesses that may merge: of one operation, buffer, base index, gate,
   argument and depth. The base is [None] for constant indices. *)
type key = {
  op : Op.t;
  buf : t;
  base : t option;
  valid : t;
  arg : arg;
  depth : int * int;
}

let same k0 k1 =
  k0.op = k1.op && k0.buf == k1.buf
  && Option.equal ( == ) k0.base k1.base
  && k0.valid == k1.valid && equal_arg k0.arg k1.arg && k0.depth = k1.depth

(* A group's accesses at each offset from its base, the lowest offset first and
   those at one offset in the order first seen. *)
type group = { key : key; offsets : (Bigint.t * t list) list }

(* The group of [key], from each of its accesses with its offset, in the order
   first seen. *)
let group_of key accesses =
  let add (o, u) = function
    | (o', us) :: rest when Bigint.equal o o' -> (o, u :: us) :: rest
    | offsets -> (o, [ u ]) :: offsets
  in
  let by_offset (o, _) (o', _) = Bigint.compare o o' in
  let sorted = List.stable_sort by_offset accesses in
  { key; offsets = List.fold_right add sorted [] }

(* Accesses *)

(* The buffer and index of the access [u]. *)
let target u =
  let srcs = if op u = Op.Store then 2 else 1 in
  if List.length (src u) <> srcs then
    invalid_arg "memory coalescing does not support gated loads/stores";
  let t = nth u 0 in
  if op t <> Op.Index then
    invalid_arg
      (Format.asprintf "memory coalescing should be on INDEX, not %a" Op.pp
         (op t));
  match src t with
  | [ buf; idx ] -> (buf, idx)
  | _ -> invalid_arg "an index of memory needs a buffer and one index"

let volatile buf =
  let b = buf_uop buf in
  op b = Op.Param && match arg b with Param p -> p.volatile | _ -> false

let int_value u =
  match value u with
  | #Dtype.value as v -> Dtype.Value.to_z v
  | `Invalid -> invalid_arg "an invalid index"

(* An index's base and constant offset: [b + c] and [c + b] are [b] at [c], a
   constant [c] is no base at [c], and any other index is itself at [0]. *)
let split idx =
  match (op idx, src idx) with
  | Op.Add, [ b; c ] when is_literal c -> (Some b, int_value c)
  | Op.Add, [ c; b ] when is_literal c -> (Some b, int_value c)
  | _ when is_literal idx -> (None, int_value idx)
  | _ -> (Some idx, Bigint.zero)

(* An index ordered after effects, as a staged tile's read is after the next
   trip's copies, keeps its base ordered so: each element's index lifts its
   offset into the order ({!Shape.symbolic_simple}). A constant's base is [0]
   ordered so. *)
let base_and_offset idx =
  match (op idx, src idx) with
  | Op.After, x :: deps -> (
      match split x with
      | Some b, o -> (Some (after b deps), o)
      | None, o -> (Some (after (const_like x (`Int Bigint.zero)) deps), o))
  | _ -> split idx

(* Survey *)

(* How a load is read: as a lane of a vector beside others, into every lane of a
   register, or alone by an operation on scalars. *)
type reading = Lane | Every_lane | Alone

(* What [memory_coalescing] learns of a sink in one pass over its nodes: the
   groups of its accesses; in [read], the loads of 16-bit floats and of bytes
   read other than as the value a store puts in shared memory, since those
   copied there may merge further; in [apart], the loads of bytes and the
   register memory a computation reads one lane at a time; in [readings], how
   each load is read, where tolk fills vector registers; in [summed], the vector
   that each element of register memory is stored from, at its offset. The
   groups leave out the loads that fill whole registers ([only_fills]). *)
type survey = {
  groups : group list;
  read : unit Tbl.t;
  apart : unit Tbl.t;
  readings : reading list Tbl.t;
  summed : (Bigint.t * t) list Tbl.t;
}

(* Records in [read] each load of 16-bit floats or bytes that [u] reads other
   than as the value it stores in shared memory. *)
let note_reads read u =
  let copy i =
    op u = Op.Store && i = 1 && addrspace (nth u 0) = Some Dtype.Local
  in
  List.iteri
    (fun i s ->
      let dt = dtype s in
      if
        op s = Op.Load
        && (sixteen_bits dt || Dtype.equal dt Dtype.Uint8)
        && not (copy i)
      then Tbl.replace read s ())
    (src u)

(* Records in [apart] each byte load the computation [u] reads, and the register
   memory of each other load it reads there. Clang packs
   bytes that feed one lane each itself. Merged, such lanes reach LLVM's load
   combine, which folds an or of bytes in descending addresses, read from vector
   loads, into one byte-swapped load at the address of the first byte's vector:
   where that byte is not its vector's first, as in a value straddling two
   vector loads, it loads from the wrong address. Only bytes reverse so: a wider
   element keeps its own bytes ascending, and the combine folds no such
   order. Register memory read one lane at a time has its sums computed lane by
   lane, and lanes moved as a vector would be unpacked and packed again around
   each. *)
let read_apart apart u =
  if is_elementwise u then
    List.iter
      (fun s ->
        if op s = Op.Load then
          if addrspace (nth s 0) = Some Dtype.Reg then
            Tbl.replace apart (buf_uop (nth (nth s 0) 0)) ()
          else if Dtype.mem (dtype s) Dtype.[ Int8; Uint8 ] then
            Tbl.replace apart s ())
      (src u)

(* Records in [summed] the vector of 16 bytes or more that the store [u] at
   [offset] of register memory takes a lane of. *)
let note_summed summed u base offset =
  let buf = nth (nth u 0) 0 in
  if op u = Op.Store && base = None && addrspace buf = Some Dtype.Reg then
    match Lanes.lane_of (nth u 1) with
    | Some (x, _) when max_numel x * Dtype.itemsize (dtype x) >= 16 ->
        Tbl.push summed (buf_uop buf) (offset, x)
    | _ -> ()

(* Records in [readings] how [u] reads each load, where a register is of
   [bytes]. A store reads a lane, as it may merge. An operation on vectors reads
   an element for all its lanes as a scalar, and for some as a stack that
   repeats it. *)
let note_readings ~bytes readings u =
  let note reading s = if op s = Op.Load then Tbl.push readings s reading in
  let rec by_register = function
    | [] -> ()
    | s :: _ as lanes ->
        (* Numbers of no width yet are wider than any register. *)
        let n = Int.max 1 (bytes / Dtype.itemsize (dtype s)) in
        let held = List.take n lanes in
        let fills =
          List.compare_length_with held 1 > 0 && List.for_all (( == ) s) held
        in
        List.iter (note (if fills then Every_lane else Lane)) held;
        by_register (List.drop n lanes)
  in
  match op u with
  | Op.After -> ()
  | Op.Stack -> by_register (src u)
  | Op.Store -> List.iter (note Lane) (src u)
  | _ when is_elementwise u && shape u <> [] ->
      List.iter (note Every_lane) (src u)
  | _ -> List.iter (note Alone) (src u)

(* Whether [u] is a float that [readings] has read only into every lane. A
   machine loads one element into every lane as it loads a vector, where a lane
   of a loaded vector takes a shuffle for each register it fills. *)
let only_fills readings u =
  let is_read = function
    | [] -> false
    | readings -> List.for_all (( = ) Every_lane) readings
  in
  Dtype.is_float (dtype u) && is_read (Tbl.listed readings u)

(* The depth of a node is the greatest pair, in lexicographic order, of counts
   of global and of shared stores on a chain it waits on, itself included.
   Accesses merge only at one depth, a global access counting global stores
   alone, so that no merge closes a cycle: a merged store would otherwise wait
   on a store that waits on one of its parts. Most nodes wait on no store:
   [depths] holds the others. *)
let survey (r : Renderer.t) sink =
  let accesses = ref [] in
  let depths = Tbl.create 16 in
  let read = Tbl.create 16 and apart = Tbl.create 16 in
  let readings = Tbl.create 16 and summed = Tbl.create 16 in
  let depth_of u = Option.value (Tbl.find_opt depths u) ~default:(0, 0) in
  let visit u =
    if r.half8 || r.byte_words then note_reads read u;
    read_apart apart u;
    (match r.registers with
    | Some { bytes; _ } when Renderer.fills_vectors r ->
        note_readings ~bytes readings u
    | _ -> ());
    let waits =
      List.fold_left (fun d s -> max d (depth_of s)) (0, 0) (src_without_body u)
    in
    let d =
      if op u <> Op.Store then waits
      else
        let count a = if addrspace (nth u 0) = Some a then 1 else 0 in
        (fst waits + count Dtype.Global, snd waits + count Dtype.Local)
    in
    if d <> (0, 0) then Tbl.replace depths u d;
    if op u = Op.Load || op u = Op.Store then begin
      let buf, idx_u = target u in
      let idx = get_idx idx_u in
      (* Volatile accesses never merge. Register memory merges where the
         renderer computes on vectors, so that an accumulator's lanes move as
         vectors, as its sums are computed. *)
      if
        (addrspace buf <> Some Dtype.Reg || r.vector_lanes > 1)
        && (not (volatile buf))
        && not (is_invalid idx)
      then (
        let base, offset = base_and_offset idx in
        let depth =
          if addrspace buf = Some Dtype.Global then (fst waits, 0) else waits
        in
        let valid = get_valid idx_u in
        note_summed summed u base offset;
        let key = { op = op u; buf; base; valid; arg = arg u; depth } in
        accesses := (key, (offset, u)) :: !accesses)
    end
  in
  List.iter visit (toposort ~calls:Skip sink);
  let reads_lanes =
    match r.output with Instructions i -> i.reads_lanes | Source _ -> true
  in
  (* A gated load selects its address, which one access does once. *)
  let merging g =
    let merging (o, us) =
      match List.filter (Fun.negate (only_fills readings)) us with
      | [] -> None
      | us -> Some (o, us)
    in
    if is_literal g.key.valid && not reads_lanes then
      { g with offsets = List.filter_map merging g.offsets }
    else g
  in
  let groups =
    Helpers.group_by fst same (List.rev !accesses)
    |> List.map (fun (key, us) -> merging (group_of key (List.map snd us)))
  in
  { groups; read; apart; readings; summed }

(* Lengths *)

let all_accesses p g = List.for_all (fun (_, us) -> List.for_all p us) g.offsets

(* Whether [g] stores values no computation behind them would be packed for:
   constants, or lanes of vectors computed in registers, of one vector or
   several, which stored one by one are each taken out of their register. *)
let held g =
  let stored p = all_accesses (fun u -> p (nth u 1)) g in
  let is_lane x = op x = Op.Index && is_elementwise (nth x 0) in
  g.key.op = Op.Store
  && (stored is_literal || stored is_lane)

(* A load of global memory read only by a store into shared memory, and that
   store, copy an element there. *)
let copies s u =
  let copied u =
    op u = Op.Load
    && addrspace (nth u 0) = Some Dtype.Global
    && not (Tbl.mem s.read u)
  in
  if op u = Op.Load then copied u
  else addrspace (nth u 0) = Some Dtype.Local && copied (nth u 1)

(* The bytes of a vector register, where [r] knows its registers and [g]'s
   accesses may fill one. Clang packs a kernel's values into registers as wide
   as the stores it reads them from, so a store of four floats leaves half of a
   32-byte register empty, and loads as wide feed it whole. Doubles computed
   lane by lane are stored as tinygrad stores them, one by one: merged, Clang
   packs the computations behind them into vectors, and rune's float64 normal
   sampler, whose lanes hash and convert 32- and 64-bit integers, ran twice as
   slow. Bytes computed lane by lane are stored so too. A load is already a value
   in memory, and the values [held] holds of are computed already. A renderer of
   an instruction set has no compiler behind it to pack what is stored apart, so
   it stores whole registers of every type. *)
let register_bytes (r : Renderer.t) g =
  let stored_apart () =
    (not (Renderer.fills_vectors r))
    && g.key.op = Op.Store
    && Dtype.mem (dtype g.key.buf) Dtype.[ Float64; Int8; Uint8 ]
    && not (held g || all_accesses (fun u -> op (nth u 1) = Op.Load) g)
  in
  match r.registers with
  | Some { bytes; _ } when r.supports_float4 && not (stored_apart ()) ->
      Some bytes
  | _ -> None

(* The lengths [g]'s accesses may merge into, longest first, before alignment.
   Bytes loaded one at a time, as a quantised matrix's codes, are inserted into
   a register one at a time, so a register of them loads as one access. Stores
   of every type merge where their values are [held], but for booleans, which C
   computes as a mask and stores as bytes: Clang writes a run of constants one
   by one, at a third of the speed of a register at a time, and may a vector's
   lanes too. For an instruction set every type merges, but for loads that
   scalars alone read, each of which would be taken out of its register, and in
   any length where one instruction moves it. *)
let lengths (r : Renderer.t) s g register =
  let dt = dtype g.key.buf in
  let read_alone () =
    List.exists (fun (_, us) -> List.exists (Tbl.mem s.apart) us) g.offsets
  in
  let is_lone u =
    op u = Op.Load && List.for_all (( = ) Alone) (Tbl.listed s.readings u)
  in
  let fills = Renderer.fills_vectors r in
  let any_length =
    match r.output with Instructions i -> i.any_length | Source _ -> false
  in
  match register with
  | _ when fills && all_accesses is_lone g -> [ 1 ]
  | Some bytes when fills && any_length ->
      let most = bytes / Dtype.itemsize dt in
      List.init most (fun shorter -> most - shorter)
  | Some bytes
    when fills
         || Dtype.mem dt Dtype.(Float64 :: Int8 :: Uint8 :: merged)
            && not (read_alone ())
         || (held g && not (Dtype.is_bool dt)) ->
      let rec halves l = if l < 2 then [ 1 ] else l :: halves (l / 2) in
      halves (bytes / Dtype.itemsize dt)
  | _ ->
      (* 16-bit floats copied into shared memory merge to 16 bytes where the
         target writes vectors of eight: a copy of 16 bytes is one instruction,
         as a tensor core's operands staged there take. Elsewhere 16 bytes
         gained as often as they lost: an attention's product of probabilities
         by bfloat16 values ran 1.4 times slower, ptxas issuing fewer of its
         loads ahead. Bytes copied into shared memory merge to 16 where the
         renderer holds them as words: one asynchronous copy, as a decoded
         operand's codes and held tiles take. *)
      let copy () = all_accesses (copies s) g in
      let wide =
        if not (merges_four r dt) then []
        else if sixteen_bits dt && r.half8 && copy () then [ 8; 4; 2 ]
        else if Dtype.equal dt Dtype.Uint8 && r.byte_words && copy () then
          [ 16; 4; 2 ]
        else [ 4; 2 ]
      in
      wide @ [ 1 ]

(* The length of the first access of [run], a run of the register memory [g]
   accesses. It has no alignment: its lanes move as they are computed, a vector
   register's at a time and the rest as one vector. Pieces of the rest would
   each cross registers at every trip of a loop: the seventh lane of a maximum,
   alone, made it 2.5 times as long. C moves 3 lanes as 4, so they move whole
   only where they end the memory, which is declared with a fourth there:
   elsewhere it would be another's. A mask is no boolean's storage in C, so
   booleans move alone. An instruction set has no compiler to take apart the
   lanes of two vectors that move as one: each vector's move alone there. *)
let register_length (r : Renderer.t) s g run =
  let dt = dtype g.key.buf and buf = buf_uop g.key.buf in
  if Dtype.equal dt Dtype.Bool || Tbl.mem s.apart buf then 1
  else
    let bytes = match r.registers with Some r -> r.bytes | None -> 16 in
    let from (o, _) =
      let is_at (o', _) = Bigint.equal o o' in
      if not (Renderer.fills_vectors r) then None
      else Option.map snd (List.find_opt is_at (Tbl.listed s.summed buf))
    in
    let first = from (List.hd run) in
    let is_beside o = Option.equal ( == ) first (from o) in
    let lanes = List.take (bytes / Dtype.itemsize dt) run in
    let l = List.length (List.take_while is_beside lanes) in
    let n = max_numel buf in
    let ends () =
      g.key.base = None
      && n land 3 = 3
      && Bigint.equal (fst (List.hd run)) (Bigint.of_int (n - 3))
    in
    if l = 3 && not (ends ()) then 2 else l

(* The bytes from the boundary behind the buffer's first element to that
   element, and the boundary's alignment: an access of [l] elements is aligned
   where the element count from that boundary is a multiple of [l], and is no
   wider than the alignment. A vector on the CPU device is aligned to its
   element, so it loads from any element: storage there is taken to start on a
   boundary of its widest access, as storage of no known start is. *)
let alignment (r : Renderer.t) key register =
  match (arg (buf_uop key.buf), register) with
  | Param p, _ when r.target.device <> "CPU" -> (p.phase, p.align)
  | _, Some bytes when r.target.device = "CPU" -> (0, bytes)
  | _ -> (0, 16)

(* Merging *)

(* The runs of consecutive offsets of a group's [offsets]. *)
let runs offsets =
  let add ((o, _) as at) = function
    | ((o', _) :: _ as run) :: rest when Bigint.equal o' (Bigint.succ o) ->
        (at :: run) :: rest
    | runs -> [ at ] :: runs
  in
  List.fold_right add offsets []

(* The replacements of the accesses of [now], consecutive offsets of [g] with
   their accesses, by one access, which starts at the first access's index, its
   gate included. A merged load is a shrink of the buffer whose elements each
   former load reads by index; a merged store stores the stack of the former
   values. *)
let merge g now =
  let firsts = List.map (fun (_, us) -> List.hd us) now in
  let idx =
    v Op.Shrink
      ~src:[ g.key.buf; nth (nth (List.hd firsts) 0) 1; int (List.length now) ]
  in
  if g.key.op = Op.Store then
    let st = store idx (stack (List.map (fun u -> nth u 1) firsts)) in
    List.map (fun u -> (u, st)) firsts
  else
    let ld = v Op.Load ~src:[ idx ] ~arg:g.key.arg in
    let lane i (_, us) = List.map (fun u -> (u, index ld [ int i ])) us in
    List.concat (List.mapi lane now)

(* Whether the index of an element of [key]'s buffer and the next offset's may
   be the last value of the index's type and 0: elements at consecutive offsets
   are then not beside each other. A signed index wraps below 0, where the
   buffer has no element. *)
let wraps key =
  match key.base with
  | None -> false
  | Some b ->
      let dt = dtype b in
      let n = `Int (Bigint.of_int (max_numel key.buf)) in
      Dtype.is_unsigned dt && Dtype.Value.(Dtype.max dt < n)

(* The replacements merging [g]'s accesses: each run of consecutive offsets is
   taken from its start in the longest length that fits, or in register memory
   by [register_length]. But where tolk fills vector registers, the length also
   divides the start's count from its aligned boundary. An access of one is left
   as it is. *)
let merge_group r s g =
  let size = Dtype.itemsize (dtype g.key.buf) in
  let register = register_bytes r g in
  let phase, align = alignment r g.key register in
  (* An access of another width than the storage's elements, through a bitcast,
     may start between its own elements: it merges nothing. *)
  let lengths =
    if phase mod size <> 0 then [ 1 ]
    else
      List.filter (fun l -> l = 1 || l * size <= align) (lengths r s g register)
  in
  let lead = Bigint.of_int (phase / size) in
  let at first =
    match g.key.base with
    | Some b ->
        let b = if op b = Op.After then nth b 0 else b in
        O.(b + const (`Int first))
    | None -> const (`Int first)
  in
  let is_multiple first l =
    Option.is_some (divides (at first) (Bigint.of_int l))
  in
  let wraps = wraps g.key in
  (* An instruction's access starts at any element. Where the index may wrap, a
     length that is a power of two divides its values' count, so that an access
     that starts at a multiple of its own ends before the index wraps. *)
  let starts first l =
    (Renderer.fills_vectors r || is_multiple (Bigint.add first lead) l)
    && ((not wraps) || (l land (l - 1) = 0 && is_multiple first l))
  in
  let fits run l =
    List.compare_length_with run l >= 0 && starts (fst (List.hd run)) l
  in
  let several (_, us) = List.compare_length_with us 1 > 0 in
  (* [here] is bound before the recursive call so that nodes are made in the
     order of the run. *)
  let rec take = function
    | [] -> []
    | run ->
        let l =
          if addrspace g.key.buf = Some Dtype.Reg then
            if wraps then 1 else register_length r s g run
          else List.find (fits run) lengths
        in
        let now = List.take l run in
        if g.key.op = Op.Store && List.exists several now then
          invalid_arg "attempting multiple stores";
        let here = if l > 1 then merge g now else [] in
        here @ take (List.drop l run)
  in
  List.concat_map take (runs g.offsets)

let memory_coalescing sink r =
  let s = survey r sink in
  substitute ~calls:Skip ~pass:Fixed_point sink
    (List.concat_map (merge_group r s) s.groups)
