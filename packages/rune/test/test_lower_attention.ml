(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Attention lowered for each GPU target and linearized on the host, without a
   device or its toolchain (lower_attention.mli): a kernel's code is bounded
   by its tiles and by its keys, every dtype a GPU target has takes a kernel
   of a product unit, an FFMA micro-tile's products sum in K's order, and the
   forward and derivative kernels use workgroup memory soundly. *)

open Windtrap
module O = Tolk.Ops

let gpu_targets =
  List.map Lowered.target
    [
      "CUDA:CUDA:sm_89"; "METAL:METAL:Apple9"; "AMD:HIP:gfx1201";
      "AMD:HIP:gfx942"; "CUDA:CUDA:sm_75";
    ]

let target_id (t : Tolk.Helpers.Target.t) = t.device ^ ":" ^ t.arch
let cuda = List.hd gpu_targets

(* A query's dtype and its accumulator's. *)
type dtypes = D : (float, 'a) Nx.dtype * (float, 'b) Nx.dtype -> dtypes

let dtypes_id (D (dt, acc)) = Nx.Dtype.name dt ^ " in " ^ Nx.Dtype.name acc

let supported target (D (dt, acc)) =
  let ds = Tolk.Renderer.supported_dtypes (Tolk.Cstyle.without_compiler target) in
  let has dt = List.mem (Rune.Lower_arith.dtype (Nx_array.Dtype.Any dt)) ds in
  has dt && has acc

(* The sink of the kernel named [attention] of the forward of [batches] batches
   of 2 heads of 128 query rows and keys of [d] dimensions, unmasked or
   [causal]. Few batches split each row's keys, a tile a run. *)
let forward ~batches ~causal target (D (dt, acc)) d =
  let shape = [| batches; 2; 128; d |] in
  let f () =
    let z () = Nx.full dt shape 0.5 in
    let q = z () and k = z () and v = z () in
    let mask = if causal then Some Nx.causal else None in
    Nx.cast Nx.float32 (fst (Nx.attention ?mask ~acc ~kv:(Dense { k; v }) q))
  in
  match List.filter (fun (n, _) -> n = "attention") (Lowered.own_kernels ~target f) with
  | [ (_, ast) ] -> ast
  | ks -> failf "%d kernels named attention" (List.length ks)

(* Compute [f x] once per [key x]. *)
let memo key f =
  let seen = Hashtbl.create 64 in
  fun x ->
    let k = key x in
    match Hashtbl.find_opt seen k with
    | Some y -> y
    | None ->
        let y = f x in
        Hashtbl.add seen k y;
        y

(* The dtype and summation checks share forwards of two batches. *)
let shared_forward =
  let once =
    memo
      (fun (t, ds, causal, d) -> (target_id t, dtypes_id ds, causal, d))
      (fun (t, ds, causal, d) -> forward ~batches:2 ~causal t ds d)
  in
  fun ?(causal = false) t ds d -> once (t, ds, causal, d)

let linearized target ast =
  O.src
    (O.nth (Tolk.Codegen.linearize ast (Tolk.Cstyle.without_compiler target)) 1)

module Nodes = Hashtbl.Make (O)

let params ast =
  List.length
    (List.filter (fun u -> O.op u = Tolk.Op.Param) (O.toposort ~calls:Skip ast))

(* A kernel's code is bounded by its tiles, whatever [dk] and [dv]: the
   forward's kernels under a causal mask and lengths list at most as many loads,
   stores and matrix products each with keys and values of 1024 dimensions as
   with 256, on CUDA's tensor core in float16 and FFMA micro-tile in float32,
   and on gfx942's waves of 64 lanes in float16. The keys' dimensions loop
   over chunks and the values' columns over blocks, so keys and values of 1024
   dimensions together show a kernel that unrolls either loop, and another
   target's kernel runs the same loops at other steps. The instructions of
   index arithmetic are left out: how many a product of indices takes depends
   on the range of its values. *)
let f16 = D (Nx.float16, Nx.float32)
and f32 = D (Nx.float32, Nx.float32)

let on t ds =
  let target = Lowered.target t in
  List.filter_map
    (fun d -> if supported target d then Some (target, d) else None)
    ds

let bounded = on "CUDA:CUDA:sm_89" [ f16; f32 ] @ on "AMD:HIP:gfx942" [ f16 ]

let bounded_id (t, ds) = target_id t ^ " " ^ dtypes_id ds

let bounded_code (target, D (dt, acc)) =
  let counted u = List.mem (O.op u) Tolk.Op.[ Load; Store; Wmma ] in
  let at (dk, dv) =
    let f () =
      let z s = Nx.full dt s 0.5 in
      let q = z [| 2; 4; 40; dk |]
      and k = z [| 2; 2; 40; dk |]
      and v = z [| 2; 2; 40; dv |] in
      let lengths = Nx.create Nx.int64 [| 2 |] [| 40L; 25L |] in
      fst (Nx.attention ~lengths ~mask:Nx.causal ~acc ~kv:(Dense { k; v }) q)
    in
    List.sort compare
      (List.map
         (fun (n, ast) ->
           (n, List.length (List.filter counted (linearized target ast))))
         (Lowered.own_kernels ~target f))
  in
  let first = at (256, 256) and ks = at (1024, 1024) in
  at_least ~msg:"attention's kernels" Testable.int ~than:1 (List.length first);
  equal ~msg:"kernels at 1024 dimensions"
    Testable.(list string)
    (List.map fst first) (List.map fst ks);
  List.iter2
    (fun (n, bound) (_, count) ->
      at_most
        ~msg:(Printf.sprintf "%s's loads, stores and products at 1024" n)
        Testable.int ~than:bound count)
    first ks

(* A kernel's code is bounded by its keys as well as its tiles: a tile holds
   no more keys than the call has, or than the fewest a tile of a product unit
   takes. Online softmax computes an exponential for each key's weight and one
   for each tile's rescale of the row's state, every element a thread holds
   each, so that the forward's kernel over [n] keys computes at most as many
   as over [2n], and over one key fewer than over 64, for a prefill's rows and
   a decode step's one row a head, on GPU targets in float16 and float32. Keys
   of 16 dimensions let 64 keys fill a tile of each target's workgroup
   memory. *)
let by_keys =
  on "CUDA:CUDA:sm_89" [ f16; f32 ]
  @ on "AMD:HIP:gfx942" [ f16; f32 ]
  @ on "METAL:METAL:Apple9" [ f16; f32 ]

let by_keys_code (target, D (dt, acc)) =
  let at tq tk =
    let f () =
      let z s = Nx.full dt s 0.5 in
      let q = z [| 2; 4; tq; 16 |]
      and k = z [| 2; 2; tk; 16 |]
      and v = z [| 2; 2; tk; 16 |] in
      let lengths = Nx.create Nx.int64 [| 2 |] [| Int64.of_int tk; 1L |] in
      fst (Nx.attention ~lengths ~mask:Nx.causal ~acc ~kv:(Dense { k; v }) q)
    in
    let ks = Lowered.own_kernels ~target f in
    match List.filter (fun (n, _) -> n = "attention") ks with
    | [ (_, ast) ] ->
        let exp2 u = O.op u = Tolk.Op.Exp2 in
        (tk, List.length (List.filter exp2 (O.toposort ~calls:Skip ast)))
    | ks -> failf "%d kernels named attention" (List.length ks)
  in
  List.iter
    (fun tq ->
      let es = List.map (at tq) [ 1; 2; 4; 8; 16; 32; 64 ] in
      let what n =
        Printf.sprintf "%d rows' exponentials over %d key%s" tq n
          (if n = 1 then "" else "s")
      in
      let rec doubling = function
        | (n, e) :: ((_, e2) :: _ as rest) ->
            at_most ~msg:(what n) Testable.int ~than:e2 e;
            doubling rest
        | _ -> ()
      in
      doubling es;
      less ~msg:(what 1) Testable.int ~than:(List.assoc 64 es)
        (List.assoc 1 es))
    [ 40; 1 ]

(* Every pair of a query's dtype and an accumulator's that a GPU target has
   takes a kernel of a product unit, at every head dimension: its products run
   on a tensor core or as fused multiply-adds ({!Tolk.Op.Wmma},
   {!Tolk.Op.Mulacc}), which the SIMT kernel's do not, and it reads [q], [k] and
   [v] and writes its two results, with none of the SIMT kernel's scratch. Its
   linearized program keeps those products. The lowering chooses the unit by the
   target and the dtypes, and takes it where a tile of 16 keys fits workgroup
   memory: at one dimension, at 36 and 110, whose rows are padded, and at 2048,
   past a chunk of keys and a block of values in every dtype, past which a wider
   head takes no more memory. The renderer keeps or decomposes the products by
   the target and the dtypes, so each pair is linearized once: a narrow query's
   here, at one dimension, and a float32 or float64 query's by the summation law
   below, whose rows take every such pair a target has and find its chains of
   multiply-adds. *)
let totality () =
  let dims = [ 1; 36; 110; 2048 ] in
  let pairs =
    List.concat_map
      (fun target ->
        List.filter_map
          (fun ds -> if supported target ds then Some (target, ds) else None)
          [
            D (Nx.float16, Nx.float32); D (Nx.bfloat16, Nx.float32);
            D (Nx.float16, Nx.float64); D (Nx.bfloat16, Nx.float64);
            D (Nx.float32, Nx.float32); D (Nx.float32, Nx.float64);
            D (Nx.float64, Nx.float64);
          ])
      gpu_targets
  in
  let units us =
    List.length (List.filter (fun u -> List.mem (O.op u) Tolk.Op.[ Wmma; Mulacc ]) us)
  in
  let narrow (D (dt, _)) =
    match dt with Nx_array.Dtype.Float16 | Bfloat16 -> true | _ -> false
  in
  List.iter
    (fun (target, ds) ->
      List.iter
        (fun d ->
          let msg = Printf.sprintf "%s %s d%d" (target_id target) (dtypes_id ds) d in
          let ast = shared_forward target ds d in
          greater ~msg Testable.int ~than:0 (units (O.toposort ~calls:Skip ast));
          equal ~msg Testable.int 5 (params ast);
          if narrow ds && d = List.hd dims then
            greater ~msg:(msg ^ " linearized") Testable.int ~than:0
              (units (linearized target ast)))
        dims)
    pairs

(* An FFMA micro-tile's step adds its products in K's order: each chain of
   multiply-adds of the forward's linearized kernel takes its [A] operand, four
   rows' dimensions or a row's keys, from the first, innermost first, onto the
   accumulator the steps' loop carries, a step a trip ({!Tolk.Op.Mulacc}). A
   term is a lane of one vector, as float32 loads them, or one scalar at an
   offset from one address, as float64 does; its place is the lane or the offset
   from the first term's.

   The chains are the lowering's, by the pair and the head's chunks, and the
   renderer's, by its target: each GPU target takes each pair of a float32 or
   float64 query once, the pairs taking in turn heads of 36 and 160 dimensions
   and a causal one of 110, so that each pair meets every head on some target,
   and each target that has all three pairs every head. *)
let key_order_cases =
  let shapes = [| (false, 36); (true, 110); (false, 160) |] in
  List.concat
    (List.mapi
       (fun j t ->
         List.concat
           (List.mapi
              (fun p ds ->
                let causal, d = shapes.((j + p) mod Array.length shapes) in
                if supported t ds then [ (t, ds, causal, d) ] else [])
              [
                D (Nx.float32, Nx.float32);
                D (Nx.float32, Nx.float64);
                D (Nx.float64, Nx.float64);
              ]))
       gpu_targets)

let key_order (target, ds, causal, d) =
  let uops = linearized target (shared_forward ~causal target ds d) in
  let mulacc u = O.op u = Tolk.Op.Mulacc in
  let inner = List.filter_map (fun u -> if mulacc u then Some (O.nth u 2) else None) uops in
  let heads = List.filter (fun u -> mulacc u && not (List.memq u inner)) uops in
  let rec terms u acc = if mulacc u then terms (O.nth u 2) (O.nth u 0 :: acc) else (u, acc) in
  let const u =
    match (O.vmin u, O.vmax u) with
    | `Int lo, `Int hi when Tolk.Bigint.equal lo hi -> Some (Tolk.Bigint.to_int lo)
    | _ -> None
  in
  let rec place a =
    match O.op a with
    | Tolk.Op.Cast -> place (O.nth a 0)
    | Tolk.Op.Index when O.op (O.nth a 0) = Tolk.Op.Load ->
        Option.map (fun j -> ([ O.nth a 0 ], j)) (const (O.nth a 1))
    | Tolk.Op.Load when O.op (O.nth a 0) = Tolk.Op.Index ->
        let ix = O.nth a 0 in
        let i = O.nth ix 1 in
        let at, j =
          match O.op i with
          | Tolk.Op.Add -> (
              match const (O.nth i 1) with
              | Some j -> (O.nth i 0, j)
              | None -> (i, 0))
          | _ -> (i, 0)
        in
        Some ([ O.nth ix 0; at ], j)
    | _ -> None
  in
  at_least ~msg:"chains of multiply-adds" Testable.int ~than:1
    (List.length heads);
  List.iter
    (fun h ->
      let base, terms = terms h [] in
      equal ~msg:"onto a carried accumulator" Testable.string
        (Tolk.Op.name Tolk.Op.Load)
        (Tolk.Op.name (O.op base));
      match List.map place terms with
      | Some (at0, j0) :: _ as places ->
          List.iteri
            (fun i p ->
              match p with
              | Some (at, j) ->
                  equal ~msg:"place" Testable.int i (j - j0);
                  satisfies ~msg:"of one operand"
                    ~claim:"the first term's operand"
                    Testable.(list int)
                    (fun _ -> List.for_all2 ( == ) at at0)
                    (List.map O.hash at)
              | None -> failf "a term not a vector's lane or an offset's scalar")
            places;
          if List.length at0 = 1 then
            equal ~msg:"from the first lane" Testable.int 0 j0
      | _ -> failf "a term not a vector's lane or an offset's scalar")
    heads

(* The batches of an FFMA forward the workgroup-memory laws render: 128, which
   run each row's tiles of keys in one workgroup, a loop of tiles. *)
let batches = 128

(* The workgroup memory of a kernel of attention's own

   Workgroup 0's threads run its linearized program at chosen trips of its
   loops ({!trips}). *)

(* A trip of the tiles' loop, the program's first, and every other loop's first
   trip or, where [last] and its bound is constant, its last. tolk may split the
   tiles' loop into a nest, whose trips count as the loop's. A condition read
   from memory is [holds]: of the two stores that a selection by it became, each
   in its branch, one runs. *)
type trips = { tile : int; last : bool; holds : bool }

(* An access of workgroup memory: whether it is before, in or after the tiles'
   loop, the barriers before it in the program, a store or a load, its buffer
   and, at [trips] and at a thread [t], the addresses it touches: none where it
   does not run, one for an index, and a vector's for a shrink [(buffer, start,
   length)]. *)
type access = {
  place : [ `Before | `In | `After ];
  span : int;
  store : bool;
  buf : O.t;
  at : trips -> (string * int) list -> int list;
}

(* A kernel's accesses in the program's order, its tiles' nest, outermost range
   first, the barriers of one trip of the innermost, the kernel's threads'
   indices, and whether the addresses found so far assumed a condition. *)
type program = {
  accesses : access list;
  tiles : O.t list;
  barriers : int;
  specials : O.t list;
  assumed : bool ref;
}

(* [both_ways p law] is [law] with the conditions that [p] reads from memory
   holding, then failing. They hold or fail for every thread together: a race of
   one side of a condition with the other is not seen. *)
let both_ways p law =
  law ~holds:true;
  if !(p.assumed) then law ~holds:false

let value u =
  match (O.vmin u, O.vmax u) with
  | `Int lo, `Int hi when Tolk.Bigint.equal lo hi ->
      Some (Tolk.Bigint.to_int lo)
  | `Bool lo, `Bool hi when lo = hi -> Some (Bool.to_int lo)
  | _ -> None

(* [computed_from is ()] tells whether a node's value at given trips of its
   loops is computed from one of [is]. *)
let computed_from is () =
  let seen = Nodes.create 256 in
  let rec from u =
    match Nodes.find_opt seen u with
    | Some b -> b
    | None ->
        let b =
          match O.op u with
          | Tolk.Op.Range -> false
          | Tolk.Op.After -> from (O.nth u 0)
          | op -> Tolk.Op.equal op is || List.exists from (O.src u)
        in
        Nodes.add seen u b;
        b
  in
  from

(* [at_thread ~tiles ~by_lane ~by_memory ~shared ~assumed ranges specials
   (trips, t)] is the value at thread [t] of a node of the kernel, its loops at
   [trips], [tiles] the tiles' nest; [None] where it is not an integer or a
   boolean. [assumed] is set where a condition read from memory is taken as
   [trips] say. Index arithmetic runs by tolk's own ({!O.exec_alu}), each node
   once a thread, so that the accesses' indices and gates share their terms, and
   once for all threads, in [shared trips], where no thread's index reaches it:
   about half the terms, as over the loops alone. What is not index arithmetic
   substitutes and simplifies. *)
let at_thread ~tiles ~by_lane ~by_memory ~shared ~assumed ranges specials
    (trips, t) =
  let int r n = O.const ~dtype:(O.dtype r) (`Int (Tolk.Bigint.of_int n)) in
  let trip r =
    let rec inner = function
      | [] -> None
      | u :: rest when u == r -> Some rest
      | _ :: rest -> inner rest
    in
    let bound u = value (O.nth u 0) in
    match (inner tiles, trips.last, bound r) with
    | Some rest, _, n ->
        let below =
          List.fold_left (fun k u -> k * Option.get (bound u)) 1 rest
        in
        let at = trips.tile / below in
        int r (if r == List.hd tiles then at else at mod Option.get n)
    | None, true, Some n when n > 0 -> int r (n - 1)
    | None, _, _ -> int r 0
  in
  let lane s =
    match O.arg s with
    | String n -> int s (Option.value (List.assoc_opt n t) ~default:0)
    | _ -> int s 0
  in
  let own = Nodes.create 256 and shared = shared trips in
  let rec eval u =
    let seen = if by_lane u then own else shared in
    match Nodes.find_opt seen u with
    | Some v -> v
    | None ->
        let v =
          match O.op u with
          | Tolk.Op.Const -> Some (O.value u)
          | Tolk.Op.Range -> Some (O.value (trip u))
          | Tolk.Op.Special -> Some (O.value (lane u))
          | Tolk.Op.After -> eval (O.nth u 0)
          | Tolk.Op.Cast when not (Tolk.Dtype.is_float (O.dtype u)) -> (
              match eval (O.nth u 0) with
              | Some (`Bool b) ->
                  Some
                    (Tolk.Dtype.truncate (O.dtype u)
                       (`Int (Tolk.Bigint.of_int (Bool.to_int b)))
                      :> Tolk.Dtype.const)
              | Some (`Int _ as v) ->
                  Some (Tolk.Dtype.truncate (O.dtype u) v :> Tolk.Dtype.const)
              | _ -> None)
          | op when Tolk.Op.Set.mem op Tolk.Op.Set.alu ->
              let rec all acc = function
                | [] -> Some (List.rev acc)
                | x :: xs -> (
                    match eval x with
                    | Some v -> all (v :: acc) xs
                    | None -> None)
              in
              Option.map (O.exec_alu op (O.dtype u)) (all [] (O.src u))
          | _ -> None
        in
        let v =
          match v with
          | None when Tolk.Dtype.is_bool (O.dtype u) && by_memory u ->
              assumed := true;
              Some (`Bool trips.holds)
          | v -> v
        in
        Nodes.add seen u v;
        v
  in
  let subs =
    lazy
      (List.map (fun r -> (r, trip r)) ranges
      @ List.map (fun s -> (s, lane s)) specials)
  in
  let known = Nodes.create 64 in
  fun u ->
    match Nodes.find_opt known u with
    | Some v -> v
    | None ->
        let v =
          match eval u with
          | Some (`Int z) -> Some (Tolk.Bigint.to_int z)
          | Some (`Bool b) -> Some (Bool.to_int b)
          | _ ->
              value
                (Tolk.Shape.simplify
                   (O.substitute ~calls:Skip ~pass:Fixed_point u
                      (Lazy.force subs)))
        in
        Nodes.add known u v;
        v

let program uops =
  let ranges = List.filter (fun u -> O.op u = Tolk.Op.Range) uops in
  let specials = List.filter (fun u -> O.op u = Tolk.Op.Special) uops in
  let tiles =
    let is_loop r = Option.is_none (Tolk.Isa.branch_condition r) in
    let loops = List.filter is_loop ranges in
    let loop r = List.hd (O.axis_id r) in
    List.filter (fun r -> loop r = loop (List.hd loops)) loops
  in
  let outer = List.hd tiles and inner = List.hd (List.rev tiles) in
  let local u = O.addrspace u = Some Tolk.Dtype.Local in
  (* Each access's place and index, its addresses' count and what it runs under,
     in the program's order. *)
  let access (place, span) guards ~store ix =
    let n, gated =
      if O.op ix = Tolk.Op.Shrink then (Option.get (value (O.nth ix 2)), 3)
      else (1, 2)
    in
    let gates = List.filteri (fun i _ -> i >= gated) (O.src ix) in
    let gates = List.map (fun g -> Thread_runs.Holds g) gates in
    (place, span, store, ix, n, guards @ gates)
  in
  let found = ref [] and span = ref 0 and past = ref false in
  let barriers = ref 0 in
  Thread_runs.iter
    ~trips:(fun _ -> [ 0 ])
    uops
    (fun { u; trips; guards; _ } ->
      let place =
        if List.mem_assq outer trips then `In
        else if !past then `After
        else `Before
      in
      if place = `In then past := true;
      match O.op u with
      | Tolk.Op.Barrier ->
          if List.mem_assq inner trips then incr barriers;
          incr span
      | (Tolk.Op.Store | Tolk.Op.Load) as op when local (O.nth u 0) ->
          let store = op = Tolk.Op.Store in
          found := access (place, !span) guards ~store (O.nth u 0) :: !found
      | _ -> ());
  let found = Array.of_list (List.rev !found) in
  (* Every access's addresses at a thread, computed together. *)
  let assumed = ref false in
  let by_lane = computed_from Tolk.Op.Special ()
  and by_memory = computed_from Tolk.Op.Load ()
  and shared = memo Fun.id (fun _ -> Nodes.create 256) in
  let addresses =
    memo Fun.id (fun thread ->
        let at =
          at_thread ~tiles ~by_lane ~by_memory ~shared ~assumed ranges specials
            thread
        in
        Array.map
          (fun (_, _, _, ix, n, guards) ->
            match at (O.nth ix 1) with
            | Some a when Thread_runs.runs at guards <> Some false ->
                List.init n (( + ) a)
            | _ -> [])
          found)
  in
  let accesses =
    Array.to_list
      (Array.mapi
         (fun i (place, span, store, ix, _, _) ->
           {
             place;
             span;
             store;
             buf = O.buf_uop ix;
             at = (fun trips t -> (addresses (trips, t)).(i));
           })
         found)
  in
  { accesses; tiles; barriers = !barriers; specials; assumed }

exception Unsound of string
(* What a thread of a kernel does to workgroup memory that no thread may. *)

let () = Printexc.register_printer (function Unsound s -> Some s | _ -> None)
let unsound fmt = Printf.ksprintf (fun s -> raise (Unsound s)) fmt

(* The trips of [p]'s tiles' loop, where constant. *)
let trips_of p =
  List.fold_left
    (fun k r ->
      match (k, value (O.nth r 0)) with
      | Some k, Some n -> Some (k * n)
      | _ -> None)
    (Some 1) p.tiles

(* The threads of workgroup 0: each of its lanes' and warps' values. *)
let threads specials =
  let locals =
    List.filter_map
      (fun s ->
        match (O.arg s, O.vmax s) with
        | String n, `Int z when String.starts_with ~prefix:"lidx" n ->
            Some (n, Tolk.Bigint.to_int z + 1)
        | _ -> None)
      specials
  in
  List.fold_left
    (fun ts (n, k) ->
      List.concat_map (fun t -> List.init k (fun i -> (n, i) :: t)) ts)
    [ [] ] locals

(* A kernel's threads store into distinct addresses of workgroup memory between
   two barriers: a copy of a row into workgroup memory stays within its row and
   the row's padding, whatever the padding the unit takes, and no two threads
   copy one element. *)
let no_races p =
  let ss = List.filter (fun a -> a.store) p.accesses in
  at_least ~msg:"stores into workgroup memory" Testable.int ~than:1
    (List.length ss);
  let threads = threads p.specials in
  let apart ~holds =
    let seen = Hashtbl.create 4096 in
    let store s t a =
      let key = (s.span, O.hash s.buf, a) in
      match Hashtbl.find_opt seen key with
      | Some t' when t' <> t ->
          unsound
            "two threads store into address %d of a buffer between barriers %d"
            a s.span
      | _ -> Hashtbl.replace seen key t
    in
    let trips = { tile = 0; last = false; holds } in
    List.iter
      (fun t -> List.iter (fun s -> List.iter (store s t) (s.at trips t)) ss)
      threads
  in
  both_ways p apart

(* A kernel's threads load from workgroup memory only what its threads stored
   there for the tile they compute, within the buffer and a barrier before the
   load, and store over no element another thread loads before the next barrier.
   Three trips of the tiles' loop run in turn, its first ones with every other
   loop at its first trip and its last ones with the others at their last, as a
   chunk's last copy and product run. A trip's loads were stored in it or in the
   trip before, whose copies may run ahead, or, at the first trip, before the
   loop: a tile copied once, or read from the other tile's half, is stale or
   races. A product that read a staged tile past the columns its copy wrote
   would read a value no store wrote, a NaN where those bits are one, times its
   operand's zeros. *)
let reads_written p =
  at_least ~msg:"loads of workgroup memory" Testable.int ~than:1
    (List.length (List.filter (fun a -> not a.store) p.accesses));
  let size buf = Option.get (value (O.nth buf 0)) in
  let threads = threads p.specials in
  let count = trips_of p in
  let replay ~last ~holds =
    let first =
      match count with Some n when last -> Stdlib.max 0 (n - 3) | _ -> 0
    in
    let trips = Option.fold count ~none:3 ~some:(Stdlib.min 3) in
    let at_loop =
      if last then ", the other loops at their last trips" else ""
    in
    (* By element, its last store's barriers and trip, and its last load's
       barriers and thread, [None] for several threads. *)
    let stored = Hashtbl.create 4096 and loaded = Hashtbl.create 4096 in
    let run k a =
      let tile = first + k and now = a.span + (k * p.barriers) in
      let n = size a.buf in
      let visit t x =
        let key = (O.hash a.buf, x) in
        if x < 0 || x >= n then
          unsound "an access of element %d of a buffer of %d" x n;
        if a.store then begin
          (match Hashtbl.find_opt loaded key with
          | Some (s, by) when s = now && by <> Some t ->
              unsound
                "a store over element %d that another thread loads before the \
                 next barrier, at tile %d%s"
                x tile at_loop
          | _ -> ());
          let of_ = if a.place = `Before then -1 else tile in
          Hashtbl.replace stored key (now, of_)
        end
        else begin
          (match Hashtbl.find_opt stored key with
          | Some (s, of_) when s < now && (a.place = `After || of_ >= tile - 1)
            ->
              ()
          (* The trips before the first replayed are not run. *)
          | None when k = 0 && first > 0 -> ()
          | None -> unsound "a load of element %d no store wrote%s" x at_loop
          | Some (s, of_) ->
              unsound "a load at tile %d of element %d stored at tile %d%s%s"
                tile x of_
                (if s < now then "" else ", no barrier between")
                at_loop);
          let by =
            match Hashtbl.find_opt loaded key with
            | Some (s, by) when s = now && by <> Some t -> None
            | _ -> Some t
          in
          Hashtbl.replace loaded key (now, by)
        end
      in
      List.iter
        (fun t -> List.iter (visit t) (a.at { tile; last; holds } t))
        threads
    in
    let of_place place = List.filter (fun a -> a.place = place) p.accesses in
    let body = of_place `In in
    if first = 0 then List.iter (run 0) (of_place `Before);
    for k = 0 to trips - 1 do
      List.iter (run k) body
    done;
    List.iter (run (trips - 1)) (of_place `After)
  in
  both_ways p (replay ~last:false);
  both_ways p (replay ~last:true)

(* A kernel's workgroup buffer that the tiles' loop reads is written in that
   loop: every such buffer holds a tile's rows or keys, or shares the memory of
   one that does, as the FFMA forward's chunk of [Q] shares the values', which
   each tile writes, so that a copy made only before the loop would be read as
   values from the second tile on. This holds of the accesses {!reads_written}
   cannot place, at an address read from memory. *)
let in_the_tiles_loop p =
  greater ~msg:"a loop of tiles' trips" Testable.int ~than:1
    (List.fold_left
       (fun k r ->
         match O.vmax (O.nth r 0) with
         | `Int z -> k * Tolk.Bigint.to_int z
         | _ -> 0)
       1 p.tiles);
  let buffers ~store =
    List.filter_map
      (fun a ->
        if a.place = `In && a.store = store then Some (O.hash a.buf) else None)
      p.accesses
  in
  let read = buffers ~store:false and written = buffers ~store:true in
  at_least ~msg:"buffers the tiles' loop reads" Testable.int ~than:1
    (List.length read);
  equal ~msg:"buffers the tiles' loop reads and does not write"
    Testable.(list int)
    []
    (List.filter (fun b -> not (List.mem b written)) read)

(* Only the checks of one kernel share its threads' addresses. *)
let workgroup target (name, ast) =
  subtest name (fun () ->
      let p = program (linearized target ast) in
      subtest "stores to distinct addresses between barriers" (fun () ->
          no_races p);
      subtest "writes each buffer its tiles' loop reads in that loop" (fun () ->
          in_the_tiles_loop p);
      subtest "loads only what its threads stored for its tile" (fun () ->
          reads_written p))

(* The laws fail on a kernel whose barriers are left out: a thread loads what
   another stored, in a branch or not, or stores over it. *)
let unordered () =
  let uops =
    linearized cuda
      (forward ~batches ~causal:false cuda (D (Nx.float32, Nx.float32)) 1)
  in
  let is_barrier u = O.op u = Tolk.Op.Barrier in
  reads_written (program uops);
  raises_match ~msg:"no barrier"
    (function Unsound _ -> true | _ -> false)
    (fun () ->
      reads_written (program (List.filter (Fun.negate is_barrier) uops)))

(* Four threads each store into an element of one buffer in a loop of tiles:
   their own, the first, or the first in a branch that one of them takes. *)
let racing (element, in_branch, races) =
  let open Tolk.Ops.O in
  let thread = O.special (Int 4) "lidx0" and tile = O.range (Int 2) [ 0 ] in
  let shared =
    Tolk.Shape.placeholder ~slot:0 ~addrspace:Local [ 4 ] Tolk.Dtype.Float32
  in
  let at = match element with `Own -> thread | `First -> O.int 0 in
  let store =
    O.store (O.index shared [ at ]) (O.float ~dtype:Tolk.Dtype.Float32 1.)
  in
  let stored =
    if in_branch then
      let first = O.where (thread < O.int 1) (O.int 1) (O.int 0) in
      let branch = O.range (Sym first) [ 1 ] in
      [ branch; store; O.end_ store [ branch ] ]
    else [ store ]
  in
  let last = List.nth stored Stdlib.(List.length stored - 1) in
  let p = program ((thread :: tile :: stored) @ [ O.end_ last [ tile ] ]) in
  if races then
    raises_match ~msg:"a race"
      (function Unsound _ -> true | _ -> false)
      (fun () -> no_races p)
  else no_races p

(* FFMA's pairs and shapes: one chunk and several, chunks of 1, 20 and 28
   float64 columns, each pair at each, under no mask and a causal one in turn,
   so that each pair and each shape meets both. *)
let ffma_cases =
  List.concat
    (List.mapi
       (fun p ds ->
         List.mapi
           (fun i d -> (cuda, ds, (p + i) mod 2 = 1, d))
           [ 1; 36; 64; 110 ])
       [
         D (Nx.float32, Nx.float32);
         D (Nx.float64, Nx.float64);
         D (Nx.float32, Nx.float64);
         D (Nx.bfloat16, Nx.float64);
       ])

(* The derivative's kernels of attention's own, [δ]'s, [q̄]'s and [k̄]'s and
   [v̄]'s, or where not [transposed] [ȯ]'s and [l̇se]'s, of a call of the pair
   [ds] of 2 batches of 2 heads of 128 rows and keys and values of [d]
   dimensions, unmasked or [causal], lowered for [target] as a compiled
   gradient or jvp takes them ({!Lowered.derivative_kernels}); [[]] where its
   derivative takes its default. *)
let derivative_all ?transposed target (D (dt, acc)) ~causal d =
  let shape = [| 2; 2; 128; d |] in
  let f () =
    let z () = Nx.full dt shape 0.5 in
    let q = z () and k = z () and v = z () in
    let mask = if causal then Some Nx.causal else None in
    Nx.cast Nx.float32 (fst (Nx.attention ?mask ~acc ~kv:(Dense { k; v }) q))
  in
  match Lowered.derivative_kernels ?transposed ~target f with
  | [ Some ks ] ->
      List.filter
        (fun (n, _) ->
          String.starts_with ~prefix:"attention_d" n || n = "attention_jvp")
        ks
  | [ None ] -> []
  | l -> failf "%d calls of attention" (List.length l)

(* [q̄]'s and [k̄]'s and [v̄]'s alone. *)
let derivative target ds ~causal d =
  List.filter
    (fun (n, _) -> n <> "attention_delta")
    (derivative_all target ds ~causal d)

let ffma_id (t, ds, causal, d) =
  Printf.sprintf "%s %s d%d%s" (target_id t) (dtypes_id ds) d
    (if causal then " causal" else "")

(* The derivative's rows on a tensor core: bfloat16 at d36 to d256 on each GPU
   target whose core takes them, CUDA's must, plain and causal in turn, so that
   each dimension is plain on two targets and causal on the other two. On FFMA,
   which each target must take: float32, float64 and bfloat16 in float64 on CUDA
   and on HIP gfx942, whose waves have 64 lanes, each pair plain at one head
   dimension and causal at another; float32 on Metal, which has no float64;
   bfloat16 in float32 on CUDA sm_75, which has no bfloat16 core; and float64 at
   d24 on both, where a copy's thread of eight columns passes its row's padding.
   The dimensions run over d1 to d160, one chunk of a row's columns to five, so
   that the rows of each target but sm_75 hold one chunk and several, and each
   pair's a plain and a causal mask. A copy the tiles' loop leaves unpinned
   shows only in a plain row at d1, or sm_75's plain rows, so those stay.
   sm_75's causal row at d110, whose loads' addresses nest within each other's,
   did not render in 8 minutes while the emulation of bfloat16 rewrote each
   address afresh. Each row also takes the jvp's kernel, which CUDA's tensor
   core must take and FFMA takes where its four staged tiles fit workgroup
   memory. Each row linearizes three or four kernels and replays their
   threads, the cost of the suite, so each target's rows are a table of their
   own. *)
let tensor_core_targets =
  List.filter (fun (t : Tolk.Helpers.Target.t) -> t.arch <> "sm_75") gpu_targets

let ffma_derivative_cases =
  let f32 = D (Nx.float32, Nx.float32) and f64 = D (Nx.float64, Nx.float64) in
  let bf16 = D (Nx.bfloat16, Nx.float64)
  and bf16_32 = D (Nx.bfloat16, Nx.float32) in
  [
    ( "CUDA:CUDA:sm_89",
      [
        (f32, false, 1);
        (f32, true, 110);
        (f64, false, 36);
        (f64, true, 160);
        (bf16, false, 160);
        (bf16, true, 64);
        (f64, false, 24);
      ] );
    ( "AMD:HIP:gfx942",
      [
        (f32, false, 36);
        (f32, true, 160);
        (f64, false, 110);
        (f64, true, 64);
        (bf16, false, 1);
        (bf16, true, 110);
        (f64, true, 24);
      ] );
    ("METAL:METAL:Apple9", [ (f32, false, 64); (f32, true, 110) ]);
    ( "CUDA:CUDA:sm_75",
      [ (bf16_32, false, 36); (bf16_32, true, 1); (bf16_32, true, 110) ] );
  ]

let on_derivative ~must ?(ahead = must) (t, ds, causal, d) =
  (match derivative t ds ~causal d with
  | [] -> if must then failf "%s takes the derivative's default" (target_id t)
  | ks ->
      let names = List.map fst ks in
      satisfies ~claim:"q̄'s kernel among them"
        Testable.(list string)
        (List.mem "attention_dq") names;
      satisfies ~claim:"k̄'s and v̄'s kernels among them"
        Testable.(list string)
        (List.exists (String.starts_with ~prefix:"attention_dkdv"))
        names;
      List.iter (workgroup t) ks);
  match derivative_all ~transposed:false t ds ~causal d with
  | [] -> if ahead then failf "%s takes the jvp's default" (target_id t)
  | ks ->
      equal ~msg:"the jvp's kernels"
        Testable.(list string)
        [ "attention_jvp" ] (List.map fst ks);
      List.iter (workgroup t) ks

let row_id (ds, causal, d) =
  Printf.sprintf "%s d%d%s" (dtypes_id ds) d (if causal then " causal" else "")

let tensor_core j t =
  let ds = D (Nx.bfloat16, Nx.float32) in
  cases
    ("share workgroup memory on " ^ target_id t)
    ~id:row_id
    (List.mapi
       (fun i d -> (ds, (i + j) mod 2 = 1, d))
       [ 36; 64; 110; 160; 256 ])
    (fun (ds, causal, d) -> on_derivative ~must:(t == cuda) (t, ds, causal, d))

let ffma_derivative (t, rows) =
  let t = Lowered.target t in
  cases
    ("share workgroup memory on " ^ target_id t)
    ~id:row_id rows
    (fun (ds, causal, d) ->
      on_derivative ~must:true ~ahead:false (t, ds, causal, d))

(* [δ]'s kernel reads [o] and [ō], its parameters 1 and 2, 4 elements a load
   where a row of [d] holds a multiple of 4, 2 where its [d] is even, and one
   where it is odd: a row's start is known to be as aligned as that. *)
let delta_loads (t, ds, d) =
  let ast = List.assoc "attention_delta" (derivative_all t ds ~causal:false d) in
  let rec root u =
    match O.arg u with
    | Param { slot; _ } -> Some slot
    | _ -> if O.src u = [] then None else root (O.nth u 0)
  in
  let uops = linearized t ast in
  let loads slot =
    List.filter_map
      (fun u ->
        if O.op u = Tolk.Op.Load && root u = Some slot then
          Some (Tolk.Shape.max_numel u)
        else None)
      uops
  in
  let width = if d mod 4 = 0 then 4 else if d mod 2 = 0 then 2 else 1 in
  let steps = if d < 8 then 0 else 8 and rest = d mod 8 in
  List.iter
    (fun slot ->
      equal
        ~msg:(Printf.sprintf "elements a load of parameter %d" slot)
        Testable.(list int)
        (List.init ((steps + rest) / width) (fun _ -> width))
        (loads slot))
    [ 1; 2 ]

(* Each target at each [d], the pairs in turn, so that each pair meets each [d]
   and each target. *)
let delta_cases =
  let pairs =
    [|
      D (Nx.bfloat16, Nx.float32);
      D (Nx.float16, Nx.float32);
      D (Nx.float32, Nx.float32);
    |]
  in
  List.concat
    (List.mapi
       (fun j t ->
         List.concat
           (List.mapi
              (fun i d ->
                let ds = pairs.((i + j) mod Array.length pairs) in
                if supported t ds then [ (t, ds, d) ] else [])
              [ 3; 12; 64; 65; 66 ]))
       tensor_core_targets)

(* The kernels of a causal call of 128 batch rows of 3 heads of 128 rows launch
   a batch row's heads the fastest, then its tiles, a power of two, then the
   batch rows: a batch row's groups start longest first over its heads, beside
   no other batch row's. *)
let launch_order (t, D (dt, acc)) =
  let f () =
    let z () = Nx.full dt [| 128; 3; 128; 64 |] 0.5 in
    let q = z () and k = z () and v = z () in
    Nx.cast Nx.float32
      (fst (Nx.attention ~mask:Nx.causal ~acc ~kv:(Dense { k; v }) q))
  in
  let launched (name, ast) =
    let uops = linearized t ast in
    let axis n =
      List.find_map
        (fun u ->
          match (O.arg u, O.vmax u) with
          | String s, `Int z when s = n -> Some (Tolk.Bigint.to_int z + 1)
          | _ -> None)
        uops
    in
    satisfies
      ~claim:(name ^ " launches 3 heads, some tiles and 128 batch rows")
      Testable.(list int)
      (function [ 3; tiles; 128 ] -> tiles > 1 | _ -> false)
      (List.filter_map axis [ "gidx0"; "gidx1"; "gidx2" ])
  in
  let named names = List.filter (fun (n, _) -> List.mem n names) in
  let forward = named [ "attention" ] (Lowered.own_kernels ~target:t f) in
  let derivative =
    List.concat_map
      (fun ks ->
        named
          [ "attention_dq"; "attention_dkdv" ]
          (Option.value ks ~default:[]))
      (Lowered.derivative_kernels ~target:t f)
  in
  equal ~msg:"the forward's kernels" Testable.int 1 (List.length forward);
  List.iter launched (forward @ derivative)

(* Each GPU target, in bfloat16 and in float32 in turn, where it has the first:
   a tensor core's kernels on sm_89 and gfx1201, an FFMA micro-tile's on Apple9,
   gfx942 and sm_75. *)
let launch_cases =
  let bf16 = D (Nx.bfloat16, Nx.float32) and f32 = D (Nx.float32, Nx.float32) in
  List.concat
    (List.mapi
       (fun j t ->
         let pairs = if j mod 2 = 0 then [ bf16; f32 ] else [ f32; bf16 ] in
         match List.filter (supported t) pairs with
         | ds :: _ -> [ (t, ds) ]
         | [] -> [])
       gpu_targets)

(* Whether float32's derivative of a query of [q]'s shape over keys and values
   of [kv]'s takes attention's own kernels on CUDA sm_89, plain. *)
let own_kernels q kv =
  let f () =
    let z s = Nx.full Nx.float32 s 0.5 in
    let k = z kv and v = z kv in
    fst (Nx.attention ~acc:Nx.float32 ~kv:(Dense { k; v }) (z q))
  in
  match Lowered.derivative_kernels ~target:cuda f with
  | [ Some _ ] -> true
  | [ None ] -> false
  | l -> failf "%d calls of attention" (List.length l)

(* Past 64 dimensions on FFMA, calls of whole vectors of 4 dimensions of at
   least 256 keys and 256 query rows over the heads that share a key head, whose
   weights, rows by keys over every lead index and head in float32, hold at most
   2 GiB, take the default ({!Lower_attention}'s [default_keys] and
   [default_weights]); others take the kernels. Each bound is held at its two
   sides: 128 rows of two query heads a key head against one, 127 rows of two,
   and two lead indices of 4 heads of 8192 rows and keys (2 GiB) against 8193
   rows (2 GiB and 256 KiB), each lead index alone 1 GiB. *)
let long_heads () =
  let at shape =
    String.concat "; " (Array.to_list (Array.map string_of_int shape))
  in
  List.iter
    (fun (q, kv, own) ->
      equal
        ~msg:(Printf.sprintf "q %s, k and v %s" (at q) (at kv))
        Testable.bool own (own_kernels q kv))
    [
      ([| 1; 8; 2048; 160 |], [| 1; 8; 2048; 160 |], false);
      ([| 8; 4; 256; 144 |], [| 8; 4; 256; 144 |], false);
      ([| 1; 8; 2048; 110 |], [| 1; 8; 2048; 110 |], true);
      ([| 1; 8; 2048; 64 |], [| 1; 8; 2048; 64 |], true);
      ([| 64; 4; 128; 160 |], [| 64; 4; 128; 160 |], true);
      ([| 1; 8; 8192; 160 |], [| 1; 8; 8192; 160 |], false);
      ([| 1; 8; 16384; 160 |], [| 1; 8; 16384; 160 |], true);
      ([| 1; 8; 128; 160 |], [| 1; 4; 256; 160 |], false);
      ([| 1; 8; 128; 160 |], [| 1; 8; 256; 160 |], true);
      ([| 1; 8; 127; 160 |], [| 1; 4; 256; 160 |], true);
      ([| 2; 4; 8192; 160 |], [| 2; 4; 8192; 160 |], false);
      ([| 2; 4; 8193; 160 |], [| 2; 4; 8192; 160 |], true);
    ]

(* The kernels of a call whose batches see a window of their keys, from a start
   to a length, each batch's own: 128 batches, as the FFMA laws render them, of
   2 heads of 128 rows under a causal mask, keys and values of [d] dimensions,
   dense or [paged] in pages of 16 keys of a table of four rows that each
   batch's row reads, one out of range. A row's tiles start at its start's: the
   forward's kernel named [attention], then the derivative's kernels where
   dense, as {!derivative} gives them. *)
let windowed target (D (dt, acc)) ~paged d =
  let b = batches in
  let f () =
    let z s = Nx.full dt s 0.5 in
    let q = z [| b; 2; 128; d |] in
    let ints f =
      Nx.create Nx.int64 [| b |] (Array.init b (fun i -> Int64.of_int (f i)))
    in
    let lengths = ints (fun i -> 64 + (i mod 65)) in
    let starts = ints (fun i -> (i mod 50) - 3) in
    let kv : _ Nx.kv =
      if not paged then
        Dense { k = z [| b; 2; 128; d |]; v = z [| b; 2; 128; d |] }
      else
        let pool = z [| 8; 2; 16; d |] in
        let table =
          Nx.create Nx.int64 [| 4; 8 |]
            (Array.init 32 (fun i -> Int64.of_int (i mod 8)))
        in
        Paged
          {
            k = pool;
            v = pool;
            table;
            rows = Some (ints (fun i -> (i mod 5) - 1));
          }
    in
    Nx.cast Nx.float32
      (fst (Nx.attention ~lengths ~starts ~mask:Nx.causal ~acc ~kv q))
  in
  let forward =
    match
      List.filter
        (fun (n, _) -> n = "attention")
        (Lowered.own_kernels ~target f)
    with
    | [ k ] -> k
    | ks -> failf "%d kernels named attention" (List.length ks)
  in
  let derivative =
    if paged then []
    else
      match Lowered.derivative_kernels ~target f with
      | [ Some ks ] ->
          List.filter
            (fun (n, _) ->
              String.starts_with ~prefix:"attention_d" n
              && n <> "attention_delta")
            ks
      | [ None ] -> failf "%s takes the derivative's default" (target_id target)
      | l -> failf "%d calls of attention" (List.length l)
  in
  forward :: derivative

(* On CUDA, a window of dense keys and of paged ones read by rows, on the tensor
   core in bfloat16 and on the FFMA micro-tile in float32. *)
let windowed_cases =
  let bf16 = D (Nx.bfloat16, Nx.float32) and f32 = D (Nx.float32, Nx.float32) in
  [ (cuda, bf16, false, 64); (cuda, bf16, true, 64); (cuda, f32, false, 36) ]

let windowed_id (t, ds, paged, d) =
  Printf.sprintf "%s %s d%d%s" (target_id t) (dtypes_id ds) d
    (if paged then " paged by rows" else "")

(* The derivative's kernels of a call whose rows each see the keys of their own
   document, from one captured integer a row to another: on CUDA's core, whose
   tiles are staged one ahead, so that a step classes two tiles by the captures'
   least and greatest over their rows. *)
let documents () =
  let row_ints f =
    Nx.create Nx.int64 [| 128; 1 |]
      (Array.init 128 (fun i -> Int64.of_int (f i)))
  in
  let first = row_ints (fun i -> i / 32 * 32)
  and past = row_ints (fun i -> ((i / 32) + 1) * 32) in
  let f () =
    let z () = Nx.full Nx.bfloat16 [| 2; 2; 128; 64 |] 0.5 in
    let q = z () and k = z () and v = z () in
    let mask (p : Nx.host Nx.pair) =
      Nx.logical_and (Nx.less_equal first p.k) (Nx.less p.k past)
    in
    Nx.cast Nx.float32
      (fst (Nx.attention ~mask ~acc:Nx.float32 ~kv:(Dense { k; v }) q))
  in
  match Lowered.derivative_kernels ~target:cuda f with
  | [ Some ks ] -> ks
  | _ -> fail "the derivative takes its default"

(* The identities that two ranges of a kernel have. *)
let shared_ids (name, ast) =
  let ids =
    List.filter_map
      (fun u -> if O.op u = Tolk.Op.Range then Some (O.axis_id u) else None)
      (O.toposort ~calls:Skip ast)
  in
  let twice id = List.length (List.filter (( = ) id) ids) > 1 in
  List.map
    (fun id -> (name, id))
    (List.sort_uniq compare (List.filter twice ids))

let () =
  exit
    (run "Lower_attention"
       [
         group "a kernel's code"
           [
             cases "is bounded by its tiles, whatever its head" ~id:bounded_id
               bounded bounded_code;
             cases "is bounded by its keys" ~id:bounded_id by_keys by_keys_code;
           ];
         group "a GPU's dtypes"
           [ test "each take a kernel of a product unit" totality ];
         group "an FFMA micro-tile"
           [
             cases "sums its products in K's order" ~id:ffma_id key_order_cases
               key_order;
             cases "shares workgroup memory" ~id:ffma_id ffma_cases
               (fun (t, ds, causal, d) ->
                 workgroup t ("attention", forward ~batches ~causal t ds d));
             test "without its barriers does not share it soundly" unordered;
             cases "threads race where several store into"
               ~id:(fun (element, in_branch, _) ->
                 (match element with
                   | `Own -> "elements of their own"
                   | `First -> "one element")
                 ^ if in_branch then ", in one's branch" else "")
               [
                 (`Own, false, false);
                 (`First, false, true);
                 (`First, true, false);
               ]
               racing;
           ];
         group "the launch"
           [
             cases "starts a batch row's longest workgroups first"
               ~id:bounded_id launch_cases launch_order;
           ];
         group "the derivative's δ"
           [
             cases "reads as many elements a load as its rows' starts allow"
               ~id:(fun (t, ds, d) -> ffma_id (t, ds, false, d))
               delta_cases delta_loads;
           ];
         group "the derivative's kernels on a tensor core"
           (List.mapi tensor_core tensor_core_targets);
         group "the derivative's kernels on an FFMA micro-tile"
           (test
              "past 64 dimensions leave long heads whose weights fit to the \
               default"
              long_heads
           :: List.map ffma_derivative ffma_derivative_cases);
         group "a kernel's ranges"
           [
             test "have an identity each" (fun () ->
                 let ks = documents () in
                 at_least ~msg:"kernels" Testable.int ~than:2 (List.length ks);
                 equal ~msg:"identities two ranges have"
                   Testable.(list (pair string (list int)))
                   []
                   (List.concat_map shared_ids ks));
           ];
         group "a window of keys from each row's start"
           [
             cases "shares workgroup memory" ~id:windowed_id windowed_cases
               (fun (t, ds, paged, d) ->
                 List.iter (workgroup t) (windowed t ds ~paged d));
           ];
       ])
