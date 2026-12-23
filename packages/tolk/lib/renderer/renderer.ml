(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

(* Storage *)

let rec with_storage x dt =
  match op x with
  | o when Op.Set.mem o Op.Set.defines ->
      replace x ~arg:(Param { (param_arg_of x) with dtype = dt })
  | Op.Bitcast -> replace x ~arg:(Dtype dt)
  | _ ->
      let storage = with_storage (nth x 0) dt in
      with_first x storage

(* Estimates *)

module Estimates = struct
  type t = estimates

  let zero = { ops = Int 0; lds = Int 0; mem = Int 0 }
  let ssimplify_sint = function Int n -> Int n | Sym u -> ssimplify u

  (* [without_specials m] is the multiplier [m] with each hardware index at 0: a
     trip count that reads one is taken at index 0, since the multiplier already
     counts the index's size. *)
  let without_specials = function
    | Int n -> Int n
    | Sym m ->
        let zero x = (x, const_like x (`Int Bigint.zero)) in
        Sym
          (substitute ~calls:Skip ~pass:Fixed_point m
             (List.map zero
                (List.filter (is Op.Special) (toposort ~calls:Skip m))))

  (* Counts are exact: a range bounded by a value loaded from memory runs up to
     its type's greatest count, whose products outgrow an [int]. An integer
     result is an [Int] where it fits one, else a constant node. *)
  module Exact = struct
    let of_z z =
      if Bigint.fits_int z then Int (Bigint.to_int z) else Sym (const (`Int z))

    let exact fz fs (a : sint) (b : sint) =
      match (a, b) with
      | Int x, Int y -> of_z (fz (Bigint.of_int x) (Bigint.of_int y))
      | _ -> fs a b

    let ( * ) = exact Bigint.mul Sint.( * )
    let ( + ) = exact Bigint.add Sint.( + )

    let of_value = function
      | `Int z -> of_z z
      | v -> Sym (const (v :> Dtype.const))
  end

  (* The storage an access reaches through first sources: a define, or the last
     node, which has no source. *)
  let rec storage u =
    match src u with
    | s :: _ when not (Op.Set.mem (op u) Op.Set.defines) -> storage s
    | _ -> u

  (* The nodes that compute the indices of [uops]' INDEX and SHRINK nodes. An
     index computes nothing with what an AFTER orders it after, as the work that
     a branch's store waits for. The walk stops at an END or BACKEDGE, so that a
     loop whose result an index reads still counts its body. *)
  let indexing uops =
    let excluded = Tbl.create 16 in
    let rec walk u =
      if not (Tbl.mem excluded u) then begin
        Tbl.add excluded u ();
        match op u with
        | Op.End | Op.Backedge -> ()
        | Op.After -> walk (nth u 0)
        | _ -> List.iter walk (src u)
      end
    in
    let indices u =
      if is Op.Index u || is Op.Shrink u then List.tl (src u) else []
    in
    List.iter (fun u -> List.iter walk (indices u)) uops;
    excluded

  let of_uops ?(ignore_indexing = false) uops =
    let flops = ref (Int 0) and lds = ref (Int 0) in
    let mults = ref (Int 1) and mult_stack = ref [] in
    (* The ALU operations counted since [mults] last changed, which join [flops]
       as one product: under a symbolic multiplier, such as a split loop's,
       [ssimplify] then folds one term per loop body. *)
    let work = ref Bigint.zero in
    let flush () =
      if not (Bigint.equal !work Bigint.zero) then begin
        (flops := Exact.(!flops + (!mults * of_z !work)));
        work := Bigint.zero
      end
    in
    (* The operations of indices count no flops. *)
    let excluded = if ignore_indexing then indexing uops else Tbl.create 0 in
    (* nor does the number of a branch's trips, which its condition is *)
    let exclude_trips u =
      if Option.is_some (Isa.branch_condition u) then
        Tbl.replace excluded (without_after (nth u 0)) ()
    in
    List.iter exclude_trips uops;
    let counted u = not (Tbl.mem excluded u) in
    let bytes u dt = Int (max_numel u * Dtype.itemsize dt) in
    let times n = Exact.(n * !mults) in
    (* The bytes each parameter loads and stores, apart, newest first. *)
    let mem = ref [] in
    let access buf o =
      let same ((b, o'), _) = b == buf && Op.equal o o' in
      match List.find_opt same !mem with
      | Some (_, total) -> total
      | None ->
          let total = ref (Int 0) in
          mem := ((buf, o), total) :: !mem;
          total
    in
    List.iter
      (fun u ->
        let o = op u in
        (if is Op.Load u || is Op.Store u then
           let buf = storage u in
           if is Op.Param buf then
             (* capped at the buffer's size, for re-reads such as a matmul's *)
             let total = access buf o and idx = nth u 0 in
             let accessed = Exact.(!total + times (bytes idx (dtype idx))) in
             total := smin [ accessed; bytes buf (dtype buf) ]);
        match o with
        | Op.Range ->
            flush ();
            mult_stack := !mults :: !mult_stack;
            if not (Dtype.equal (dtype u) Dtype.Void) then
              let n =
                (* a branch counts as taken whatever its gate, as a gated access
                   does *)
                if Option.is_some (Isa.branch_condition u) then Int 1
                else
                  let bound = Shape.simplify (without_after (nth u 0)) in
                  (* a bound that reads other ranges or memory counts its
                     greatest value: a count reads the run's variables alone *)
                  if known_at_launch u then ssimplify bound
                  else Exact.of_value (vmax bound)
              in
              mults := without_specials Exact.(!mults * n)
        | Op.End | Op.Backedge -> (
            flush ();
            match !mult_stack with
            | m :: rest ->
                mults := m;
                mult_stack := rest
            | [] -> invalid_arg "an END or BACKEDGE closes no RANGE")
        | Op.Special ->
            flush ();
            mults := Exact.(!mults * ssimplify (nth u 0))
        | Op.Load when addrspace (nth u 0) <> Some Dtype.Reg ->
            lds := Exact.(!lds + times (bytes u (dtype u)))
        | Op.Store when addrspace (nth u 0) <> Some Dtype.Reg ->
            lds := Exact.(!lds + times (bytes u (dtype (nth u 1))))
        | Op.Wmma when counted u -> (
            match arg u with
            | Wmma { dims = n, m, k; threads; _ } ->
                let per_thread = 2 * n * m * k / threads in
                flush ();
                flops := Exact.(!flops + times (Int per_thread))
            | _ -> invalid_arg "a WMMA without its tensor core argument")
        | o when Op.Set.mem o Op.Set.alu && counted u ->
            let per = if Op.equal o Op.Mulacc then 2 else 1 in
            work := Bigint.add !work (Bigint.of_int (per * max_numel u))
        | _ -> ())
      uops;
    let mem =
      List.fold_left (fun s (_, t) -> Exact.(s + !t)) (Int 0) (List.rev !mem)
    in
    flush ();
    { ops = ssimplify_sint !flops; lds = !lds; mem }
end

(* Kernels a device cannot compute *)

exception Uncomputable of string

let () =
  Printexc.register_printer (function
    | Uncomputable reason -> Some ("Tolk.Renderer.Uncomputable: " ^ reason)
    | _ -> None)

(* Compilers *)

module Compiler = struct
  exception Compile_error of string

  type t = {
    cachekey : (unit -> string) option;
    compile : string list -> string list;
    disassemble : string -> unit;
  }

  (* [once f] is [f ()], computed at the first call that returns, by one domain
     at a time. *)
  let once f =
    let lock = Mutex.create () and value = ref None in
    fun () ->
      Mutex.protect lock @@ fun () ->
      match !value with
      | Some v -> v
      | None ->
          let v = f () in
          value := Some v;
          v

  let batch ?cachekey ?(disassemble = ignore) compile =
    { cachekey = Option.map once cachekey; compile; disassemble }

  let v ?cachekey ?disassemble compile =
    batch ?cachekey ?disassemble (List.map compile)

  let cachekey c = Option.map (fun key -> key ()) c.cachekey

  let compile c src =
    match c.compile [ src ] with
    | [ lib ] -> lib
    | _ -> invalid_arg "a compiler returns one binary per source"

  let disassemble c lib = c.disassemble lib

  (* Binaries are kept in the table the compiler's key names while the setting
     ccache holds. An entry that does not read, as a damaged one, or that cannot
     be read, is compiled anew and replaced. *)
  let table c = if Setting.value Setting.ccache then cachekey c else None

  let kept c src =
    let read table =
      try Helpers.Diskcache.get ~table src
      with Failure _ | Sys_error _ -> None
    in
    Option.bind (table c) read

  (* The sources not kept are compiled in one call, each once. When that call
     raises, each is compiled alone, in order, and kept as it is made, so that
     the first that raises is the one reported and those before it are kept, as
     [List.map] would, and a call that failed for none of them still compiles
     them. *)
  let compile_all c srcs =
    let table = table c in
    let found = List.map (fun src -> (src, kept c src)) srcs in
    let missing =
      List.sort_uniq String.compare
        (List.filter_map
           (function src, None -> Some src | _, Some _ -> None)
           found)
    in
    if missing <> [] && Setting.value Setting.assert_compile then
      invalid_arg
        ("tried to compile with ASSERT_COMPILE set\n"
        ^ fst (List.find (fun (_, lib) -> Option.is_none lib) found));
    let made = Hashtbl.create (List.length missing) in
    let keep src lib =
      Hashtbl.replace made src lib;
      Option.iter (fun table -> Helpers.Diskcache.put ~table src lib) table
    in
    let alone () =
      List.iter
        (fun (src, lib) ->
          if Option.is_none lib && not (Hashtbl.mem made src) then
            keep src (compile c src))
        found
    in
    (match missing with
    | [] -> ()
    | [ _ ] -> alone ()
    | _ -> (
        match c.compile missing with
        | libs ->
            if List.compare_lengths libs missing <> 0 then
              invalid_arg "a compiler returns one binary per source";
            List.iter2 keep missing libs
        | exception Compile_error _ -> alone ()));
    List.map
      (fun (src, lib) ->
        match lib with Some lib -> lib | None -> Hashtbl.find made src)
      found

  let compile_cached c src =
    match compile_all c [ src ] with
    | [ lib ] -> lib
    | _ -> invalid_arg "a compiler returns one binary per source"
end

(* Compiled programs' parameters *)

module Tiny_elf = struct
  type param = { addrspace : Dtype.addr_space; dtype : Dtype.t }

  let iter_sig ?(offset = 0) signature =
    let place offset p =
      (* A buffer is passed by its address. *)
      let dt = if p.addrspace = Dtype.Alu then p.dtype else Dtype.Uint64 in
      let size = Dtype.itemsize dt in
      let offset = Helpers.round_up offset size in
      (offset + size, (offset, dt))
    in
    snd (List.fold_left_map place offset signature)

  let layout params =
    let param u =
      { addrspace = (Ops.param_arg_of u).addrspace; dtype = dtype u }
    in
    iter_sig (List.map param params)
end

(* Renderer *)

type registers = { count : int; bytes : int; chains : int option }

let accumulators file = Option.value file.chains ~default:(file.count / 2)

type seeds = {
  reciprocal : Ops.t -> Ops.t;
  reciprocal_sqrt : Ops.t -> Ops.t;
  exp2 : (Ops.t -> Ops.t) option;
}

type staging = Direct | Waited | Async
type output = Source of Compiler.t | Instructions of Isa.t

type t = {
  name : string;
  target : Helpers.Target.t;
  suffix : string;
  supports_float4 : bool;
  half8 : bool;
  byte_words : bool;
  full_rate_subnormals : bool;
  registers : registers option;
  thread_registers : int option;
  private_max : int option;
  vector_lanes : int;
  has_local : bool;
  has_shared : bool;
  global_max : int list;
  local_max : int list;
  local_threads_max : int;
  simd_threads : int;
  global_prod_max : int list option;
  shared_max : int;
  staging : staging;
  tensor_cores : Tc.t list;
  per_byte_first : int;
  core_threads : int;
  stream_threads : int;
  local_workgroups : int;
  units : int;
  in_flight : int;
  l2 : int;
  seeds : seeds option;
  extra_matcher : (unit, Ops.t) Pattern_matcher.t;
  launch_members : int;
  launch_args : int;
  launch_locals : bool;
  packed_args : bool;
  operations : Op.Set.t;
  native : Dtype.t -> bool;
  fma : Dtype.t -> bool;
  render : Ops.t list -> string;
  output : output;
}

let host_stack = 128 * 1024

(* Ops.SPECIAL indexes are int32 *)
let int32_max = [ 0x8FFFFFFF; 0x8FFFFFFF; 0x8FFFFFFF ]

(* [core_threads], [stream_threads] and [local_workgroups] default to bounds
   fitted to the products timed on an RTX 5000 Ada (sm_89): on its 100 SMs a
   split that left 512 workgroups ran as fast as one that left 256, and 128 or
   144 lost up to 1.34 times. *)

let v ?(name = "Renderer") ?(suffix = "") ?(supports_float4 = true)
    ?(half8 = false) ?(byte_words = false) ?(full_rate_subnormals = false)
    ?registers ?thread_registers ?private_max ?(vector_lanes = 1)
    ?(has_local = true) ?(has_shared = true) ?(global_max = int32_max)
    ?(local_max = int32_max) ?(local_threads_max = 1024) ?(simd_threads = 32)
    ?global_prod_max ?(shared_max = 32768) ?(staging = Direct)
    ?(tensor_cores = []) ?(per_byte_first = 64) ?(core_threads = 16384)
    ?(stream_threads = 32768) ?(local_workgroups = 256) ?(units = 0)
    ?(in_flight = 0) ?(l2 = 0) ?seeds
    ?(extra_matcher = Pattern_matcher.v (fun () -> []))
    ?(launch_members = max_int) ?(launch_args = max_int) ?(launch_locals = true)
    ?(packed_args = false) ?(operations = Op.Set.of_list [])
    ?(native = fun _ -> true)
    ?(fma = fun dt -> Dtype.mem dt Dtype.[ Float32; Float64 ])
    ?(render = fun _ -> invalid_arg "needs a renderer")
    ?(output = Source (Compiler.v Fun.id)) target =
  {
    name;
    target;
    suffix;
    supports_float4;
    half8;
    byte_words;
    full_rate_subnormals;
    registers;
    thread_registers;
    private_max;
    vector_lanes;
    has_local;
    has_shared;
    global_max;
    local_max;
    local_threads_max;
    simd_threads;
    global_prod_max;
    shared_max;
    staging;
    tensor_cores;
    per_byte_first;
    core_threads;
    stream_threads;
    local_workgroups;
    units;
    in_flight;
    l2;
    seeds;
    extra_matcher;
    launch_members;
    launch_args;
    launch_locals;
    packed_args;
    operations;
    native;
    fma;
    render;
    output;
  }

let with_compiler compiler r = { r with output = Source compiler }
let selects r = match r.output with Instructions _ -> true | Source _ -> false

(* The digest of this library, which keys whatever a program's key does, names
   the encoder. *)
let cachekey r =
  match r.output with
  | Source compiler -> Compiler.cachekey compiler
  | Instructions _ -> Some "instructions"

let fills_vectors r = selects r && Option.is_some r.registers
let renamed r name = { r with name = r.name ^ " " ^ name }
let with_isa ~name isa r = { (renamed r name) with output = Instructions isa }
let with_seeds ~name s r = { (renamed r name) with seeds = Some s }

let takes_core r (tc : Tc.t) =
  let device = r.target.device in
  not
    ((device = "CUDA" || device = "NV")
    && Dtype.equal tc.dtype_in Dtype.Float32
    && not (Setting.value Setting.allow_tf32))

(* double can't be bitcast to anything without long support *)
let supported_dtypes r =
  List.filter
    (fun dt ->
      r.native dt && (r.native Dtype.Int64 || not (Dtype.equal dt Dtype.Float64)))
    Dtype.all
