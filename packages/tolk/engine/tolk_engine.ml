(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Tolk

let strf = Printf.sprintf
let fail fn fmt = Printf.ksprintf (fun m -> invalid_arg (fn ^ ": " ^ m)) fmt

(* Devices *)

(* The kind of device a vendor's driver declares, if any. *)
let vendor d =
  let declares k = Option.is_some (Rig.capability d k) in
  if declares Rig_metal_abi.key then Some "METAL"
  else if declares Rig_cuda_abi.key then Some "CUDA"
  else if declares Rig_amd_abi.key then Some "AMD"
  else if declares Rig_nv_abi.key then Some "NV"
  else None

(* A host compiles for its arch: on x86-64 its level, which Clang takes as its
   processor, and on arm64 its base architecture, Clang's [generic], with the
   features its arch names, which Clang names alike: "arm64+fp16" compiles as
   "arm64,generic,fp16", and on riscv64 rv64gc with its extensions, as
   "riscv64,rv64gc,v,zba". This machine's host tunes for its own processor,
   which allows no instruction its arch lacks. *)
let target d =
  let host_code = Rig.equal (Rig.host_of d) d || Rig.runs_on_host d in
  match vendor d with
  | Some device -> { Helpers.Target.empty with device; arch = Rig.arch d }
  | None when Rig.computes d && host_code && not (Rig.Image.links d) ->
      let isa =
        match Rig.instruction_set (Rig.host_of d) with
        | "" -> "an instruction set it does not know"
        | isa -> isa
      in
      let reason =
        strf "a kernel on %s, where rig links no host code for %s" (Rig.name d)
          isa
      in
      raise (Device.Uncomputable { device = Rig.name d; reason })
  | None when Rig.computes d && host_code ->
      let host = Rig.host_of d in
      let here = Rig.equal host Rig.host in
      let machine = Rig.instruction_set host in
      let named = String.split_on_char '+' (Rig.arch host) in
      let cpu =
        String.concat ","
          (match machine with
          | "x86_64" -> named
          | "riscv64" -> "rv64gc" :: List.tl named
          | _ -> "generic" :: List.tl named)
      in
      let in_instructions =
        match machine with
        | _ when not (Setting.value Setting.machine_code) -> None
        | "x86_64" -> Some "X86"
        | "arm64" -> Some "ARM64"
        | "riscv64" -> Some "RISCV64"
        | _ -> None
      in
      let renderer, arch =
        match in_instructions with
        | Some renderer -> (renderer, machine ^ "," ^ cpu)
        | None ->
            let tune = if here then ",tune=native" else "" in
            (* The functions of a Windows process's libraries follow a
               convention of their own, which the object is compiled for (rig's
               host code). *)
            let system = if here && Sys.win32 then "-windows" else "" in
            ("CLANG", machine ^ system ^ "," ^ cpu ^ tune)
      in
      { Helpers.Target.empty with device = "CPU"; renderer; arch }
  | None ->
      invalid_arg (strf "Tolk_engine.target: %s runs no program" (Rig.name d))

let renderer d =
  match Device.renderer (target d) with Ok r -> r | Error why -> failwith why

(* Each target's answer. A target's renderer, and so its compiler, is made once
   (Device), and Clang keeps what its runs told for the process, so an answer of
   the target holds for the process. *)
let compiled = Hashtbl.create 4
let compiled_lock = Mutex.create ()

let compiles d =
  match renderer d with
  | exception Device.Uncomputable { reason; _ } -> Error reason
  | exception Failure why -> Error why
  | { isa = Some _; _ } -> Ok ()
  | r -> (
      let kept () = Hashtbl.find_opt compiled r.target in
      match Mutex.protect compiled_lock kept with
      | Some answer -> answer
      | None ->
          let answer =
            (* A blank line, since comgr refuses a source of no bytes. *)
            match Renderer.Compiler.compile r.compiler "\n" with
            | (_ : string) -> Ok ()
            | exception (Renderer.Compiler.Compile_error why | Failure why) ->
                Error why
          in
          Mutex.protect compiled_lock (fun () ->
              Hashtbl.replace compiled r.target answer);
          answer)

let part d =
  let cache =
    match Rig.cache_bytes d with Some n -> string_of_int n | None -> "none"
  in
  (* An NVIDIA GPU's multiprocessor counts are its chip's, whichever of them
     its part enables, so they name no part. *)
  let units =
    match Rig.capability d Rig_amd_abi.key with
    | Some
        {
          Rig_amd_abi.Capability.gpu =
            { Rig_amd_abi.Gpu.xccs; compute_units; _ };
          _;
        } ->
        [ strf "cus=%d" (xccs * compute_units) ]
    | None -> []
  in
  String.concat " " (Rig.arch d :: ("cache=" ^ cache) :: units)

(* Whether [d] runs copy parts: a GPU with a copy engine, or a software
   device. *)
let copies d =
  match vendor d with
  | Some ("CUDA" | "AMD" | "NV") -> true
  | Some _ -> false
  | None -> Rig.runs_on_host d && not (Rig.equal d Rig.host)

(* Whether [c] copies between memory of [d] and of [d'] in a submission of its
   own: it copies and reaches both, and both are memory the host computes on, or
   neither is. A GPU maps host memory by pages, which a host buffer under 64 KiB
   may not start on, so a copy between the two is the host's
   ([Rig.Buffer.copy]), which stages where it must. *)
let copies_between c d d' =
  copies c && Rig.reaches c d && Rig.reaches c d'
  && Rig.runs_on_host d = Rig.runs_on_host d'

(* Views *)

(* A view's storage and byte offset; the offset of a view inside a range around
   a call reads the range. *)
let rec view_offset v =
  match Ops.op v with
  | Op.Bitcast | Op.After -> view_offset (Ops.nth v 0)
  | Op.Shrink -> (
      let base, off = view_offset (Ops.nth v 0) in
      match Shape.marg v with
      | Shrink [ (o, _) ] ->
          (base, Shape.Sint.(off + (o * Int (Dtype.itemsize (Ops.dtype v)))))
      | _ -> invalid_arg "Tolk_engine: a view of storage is one-dimensional")
  | _ -> (v, Ops.Int 0)

let name u =
  match Ops.device u with
  | Some d -> d
  | None -> invalid_arg (Format.asprintf "%a has no device" Ops.pp u)

let is_slot u = Ops.op u = Op.Param && Ops.addrspace u <> Some Dtype.Alu

let bytes u = Shape.max_numel u * Dtype.itemsize (Ops.dtype u)

(* The alignment and phase of storage ({!Ops.type-param_arg}). *)
let start u =
  match Ops.arg u with Ops.Param p -> (p.align, p.phase) | _ -> (1, 0)

(* Whether [buf] starts where storage of alignment [align] and phase [p]
   does. *)
let starts_at buf (align, p) = align = 1 || Rig.Buffer.phase buf align = p

(* [n] bytes of [d] that start where storage of alignment [align] and phase [p]
   does: a buffer of its own where [d] starts one there ([Rig.alignment]), and
   else a view into [align - 1] more bytes, with the buffer it views. *)
let made_bytes d n (align, p) =
  if p = 0 && Rig.alignment d >= align then n else n + align - 1

let made_at d n ((align, p) as start) =
  let m = made_bytes d n start in
  if m = n then
    let buf = Rig.Buffer.create d n in
    (buf, buf)
  else
    let buf = Rig.Buffer.create d m in
    let first = (p - Rig.Buffer.phase buf align + align) mod align in
    (buf, Rig.Buffer.view buf ~first ~length:n)

let create_at d n start = snd (made_at d n start)

let sint u =
  match Ops.arg u with
  | Ops.Const (`Int z) -> Ops.Int (Bigint.to_int z)
  | _ -> Sym u

let is_variable u =
  Ops.op u = Op.Param
  && (Ops.addrspace u = Some Dtype.Alu || Shape.is_variable u)

(* Variables *)

(* A run's variables, a cell each, set where the run binds them. Linking gives
   each name a cell, so that a run reads a value without looking up its name. *)
type env = { values : int array; set : bool array }

let cell cells name =
  match Hashtbl.find_opt cells name with
  | Some i -> i
  | None ->
      let i = Hashtbl.length cells in
      Hashtbl.add cells name i;
      i

(* The bound [v] as an [int]: itself, or the bound of an [int] past which it
   lies; [past] where it is no integer. *)
let clamped ~past (v : Dtype.value) =
  match v with
  | `Int z when Bigint.fits_int z -> Bigint.to_int z
  | `Int z -> if Bigint.sign z < 0 then min_int else max_int
  | `Bool _ | `Float _ -> past

(* How a run reads the variable [u]: its binding, or else the value it is bound
   to. A binding lies within [u]'s bounds, which decide whether a cast of [u]
   narrows ([narrows]): a value outside them would be cast as if they held
   it. *)
let reader cells u =
  let name = Ops.expr u in
  let i = cell cells name in
  let lo = clamped ~past:min_int (Ops.vmin u)
  and hi = clamped ~past:max_int (Ops.vmax u) in
  let unset =
    match Ops.arg u with
    | Ops.Param { bound = Some b; _ } ->
        let b = Dtype.Value.to_int b in
        fun () -> b
    | _ ->
        fun () ->
          invalid_arg (strf "Tolk_engine.run: variable %s is unbound" name)
  in
  fun env ->
    if not env.set.(i) then unset ()
    else
      let v = env.values.(i) in
      if v < lo || v > hi then
        invalid_arg
          (strf
             "Tolk_engine.run: variable %s is bound to %d, outside its bounds \
              %d to %d"
             name v lo hi);
      v

(* Values as forms of words *)

(* The value [Σ factor · word + add] of words of the run's ints: the words that
   hold the run's variables and the values computed from them, and those where
   loops store their trips. *)
type affine = { terms : (int * int) list; add : int }

let constant add = { terms = []; add }
let word w = { terms = [ (w, 1) ]; add = 0 }

let scale k a =
  { terms = List.map (fun (w, f) -> (w, k * f)) a.terms; add = k * a.add }

let plus a b =
  let add terms (w, f) =
    match List.assoc_opt w terms with
    | Some g -> (w, f + g) :: List.remove_assoc w terms
    | None -> (w, f) :: terms
  in
  { terms = List.fold_left add a.terms b.terms; add = a.add + b.add }

(* What a word of the ints holds: a value each run computes before its first
   step, or a loop's trip. *)
type word_kind = Computed of (env -> int) | Trip

(* Inputs *)

(* An input of the program, a buffer a run is given: a parameter's buffer, by
   slot, or a buffer bound at link, with its keep, which stops every take of
   what each run accesses while the schedule lives. *)
type input = Slot of int | Bound of Rig.Buffer.t * Rig.Buffer.keep

type storage = Linked | Per_run

(* Where a view lies: in memory made at link, of its bytes from its byte
   [first], or in an input, at an offset; and the alignment and phase its
   storage starts at. *)
type place =
  | Memory of { memory : int; first : int; bytes : int }
  | Input of int

type located = {
  place : place;
  offset : affine;
  device : Rig.t;
  start : int * int;
}

(* Linking *)

(* The submission being built: its device's index, its parts and slots, in
   reverse. *)
type pending = {
  on : int;
  mutable parts : Rig_program.part list;
  slots : Rig_program.slot Dynarray.t;
}

(* A kernel of the schedule, for reports and timing: the device it runs on, its
   function's name and its call. *)
type kernel = {
  device : Rig.t;
  name : string;
  call : Ops.t;
  estimates : Ops.estimates;
}

(* What linking builds: the program's devices, memory, images, inputs and words,
   each by index, and the steps of the loop being built. *)
type builder = {
  fn : string;
  named : string -> Rig.t;
  separate : bool;
  bound : Rig.Buffer.t Ops.Tbl.t;
  cells : (string, int) Hashtbl.t;
  rigs : Rig.t Dynarray.t;
  memory : Rig_program.memory Dynarray.t;
  memories : int Ops.Tbl.t;
  images : Rig_program.image Dynarray.t;
  image_of : (int * string, int) Hashtbl.t;
  labels : (string, Ops.t list) Hashtbl.t;
      (* each kernel name's programs, in the order first launched *)
  inputs : (input * Rig_program.input) Dynarray.t;
  slot_inputs : (int, int) Hashtbl.t;
  mutable bound_inputs : (Rig.Buffer.t * int) list;
  mutable params : (int * Rig.t * int) list;
  starts : (int, int * int) Hashtbl.t;
  words : word_kind Dynarray.t;
  var_words : (string, int) Hashtbl.t;
  computed : int Ops.Tbl.t;
  numbers : int Ops.Tbl.t;
  trips : int Ops.Tbl.t;
  mutable steps : Rig_program.step list;
  mutable pending : pending option;
  mutable kernels : kernel list;
}

(* Appends [x] to [a], and is its index. *)
let push a x =
  Dynarray.add_last a x;
  Dynarray.length a - 1

let device_index b d =
  match Dynarray.find_index (Rig.equal d) b.rigs with
  | Some i -> i
  | None -> push b.rigs d

let new_word b kind = push b.words kind

(* A free variable is one word per name; a bound one, a word of its own,
   since bound variables of one name may hold several values, one per call. *)
let var_word b u =
  if Shape.is_bound_var u then (
    match Ops.Tbl.find_opt b.computed u with
    | Some w -> w
    | None ->
        let w = new_word b (Computed (reader b.cells u)) in
        Ops.Tbl.replace b.computed u w;
        w)
  else
    let name = Ops.expr u in
    match Hashtbl.find_opt b.var_words name with
    | Some w -> w
    | None ->
        let w = new_word b (Computed (reader b.cells u)) in
        Hashtbl.add b.var_words name w;
        w

(* Whether [u] reads a range: a value that moves with its loop's trips. An
   after's value is its first source; the others only order it, as a loop's
   bound is ordered after a sibling loop. *)
let moves u =
  let cache = Ops.Tbl.create 16 in
  Ops.topovisit u
    (fun n ->
      match (Ops.op n, Ops.src n) with
      | Range, _ -> true
      | After, x :: _ -> Ops.Tbl.find cache x
      | _, s -> List.exists (Ops.Tbl.find cache) s)
    cache

let reads_variable u = List.exists is_variable (Ops.toposort ~calls:Skip u)

(* [v] as an integer type of [bits] bits, [signed] or not, holds it: its low
   [bits] bits in two's complement. A 64-bit type keeps every [int]: a
   uint64 past an [int] passes as the int64 of the same bits. *)
let wrap ~bits ~signed v =
  if bits >= 64 then v
  else
    let low = v land ((1 lsl bits) - 1) in
    if signed && low >= 1 lsl (bits - 1) then low - (1 lsl bits) else low

(* Whether [u] is a cast to an integer type that does not hold its operand's
   bounds. *)
let narrows u =
  Ops.op u = Op.Cast
  && Dtype.is_int (Ops.dtype u)
  && Ops.overflows (Ops.nth u 0) (Ops.dtype u)

(* The environment of a value that reads no variable. *)
let no_env = { values = [||]; set = [||] }

(* How a value's reader takes it: as the [Bits] of a scalar argument of 8
   bytes alone, or as a [Number], such as an offset of bytes into a buffer, a
   loop's trips, a grid or a split loop's count. A uint64 past an [int] is the
   int64 of the same bits, which are right as bits and wrong as a number. *)
type reading = Bits | Number

(* The name of the run, which computes a value that reads its variables. *)
let run_fn = "Tolk_engine.run"

(* How [u], an expression of the run's variables, is computed as its kernel
   computes it, for a reader of [reading], raising in the name of [fn]: the link
   for a constant, the run otherwise. Each narrowing cast in [u] keeps its
   operand's low bits ([wrap]), computed from the operand's bits, so that a
   uint64 past an [int], which [Shape.sym_compile] refuses as a value, is read
   as the bits it holds. A variable of the cast's type stands in for each cast,
   read from the cast's own computation: the cast to int32 of 0x1_0000_0004,
   halved, is 2. A cast's number is read under another operation, and at [u]'s
   root where [reading] is [Number]. *)
let rec computation b ~fn reading u =
  match List.filter narrows (Ops.toposort ~calls:Skip u) with
  | [] -> Shape.sym_compile (Sym u) (reader b.cells)
  | casts ->
      let read = Ops.Tbl.create 4 in
      let number c =
        match reading with Number -> true | Bits -> not (Ops.equal c u)
      in
      let stand_in i c =
        let dt = Ops.dtype c in
        let v =
          Ops.variable ~dtype:dt (strf "narrowing cast %d" i) (Dtype.min dt)
            (Dtype.max dt)
        in
        Ops.Tbl.replace read v (narrowing b ~fn ~number:(number c) c);
        (c, v)
      in
      let u = Ops.substitute ~calls:Skip ~pass:Once u (List.mapi stand_in casts) in
      let var v =
        match Ops.Tbl.find_opt read v with
        | Some f -> f
        | None -> reader b.cells v
      in
      Shape.sym_compile (Sym u) var

(* How a run computes the narrowing cast [c]: its operand's low bits, which
   are bits of the operand. A cast to uint64 keeps an [int]'s bits, which is
   right where its bits are read. Where its [number] is read, a negative
   operand makes it a value past an [int], refused in the name of [fn]. *)
and narrowing b ~fn ~number c =
  let dt = Ops.dtype c in
  let bits = Dtype.bitsize dt and signed = not (Dtype.is_unsigned dt) in
  let operand = computation b ~fn Bits (Ops.nth c 0) in
  if number && bits >= 64 && not signed then fun env ->
    let v = operand env in
    if v < 0 then
      fail fn
        "a cast to %s of %d, read as a number, holds %d + 2^64, past an int"
        (Dtype.name dt) v v;
    v
  else fun env -> wrap ~bits ~signed (operand env)

(* The word that holds [u], an expression of the run's variables, which each
   run computes for a reader of [reading]. *)
let computed_word b reading u =
  let table = match reading with Bits -> b.computed | Number -> b.numbers in
  match Ops.Tbl.find_opt table u with
  | Some w -> w
  | None ->
      let w = new_word b (Computed (computation b ~fn:run_fn reading u)) in
      Ops.Tbl.replace table u w;
      w

let int_of_const u =
  match Ops.arg u with
  | Ops.Const (`Int z) -> Bigint.to_int z
  | Ops.Const (`Bool x) -> Bool.to_int x
  | _ -> invalid_arg (Format.asprintf "%a is no integer" Ops.pp u)

(* [u] as a form of words, for a reader of [reading]: a range's trip moves it
   by a constant factor, and the rest of it is computed for the run. *)
let rec affine b reading u =
  match (Ops.op u, Ops.arg u) with
  | Op.Const, _ -> constant (int_of_const u)
  | Op.Range, _ -> (
      match Ops.Tbl.find_opt b.trips u with
      | Some w -> word w
      | None -> fail b.fn "a value reads a range outside its loop")
  | Op.Param, _ when is_variable u -> word (var_word b u)
  | Op.Add, _ ->
      plus (affine b reading (Ops.nth u 0)) (affine b reading (Ops.nth u 1))
  | Op.Mul, _ -> (
      let x = affine b reading (Ops.nth u 0)
      and y = affine b reading (Ops.nth u 1) in
      match (x.terms, y.terms) with
      | [], _ -> scale x.add y
      | _, [] -> scale y.add x
      | _ -> computed b reading u)
  | Op.Cast, _ when Dtype.is_int (Ops.dtype u) ->
      (* A narrowing cast keeps its operand's low bits, which no sum of words
         does: it is computed. *)
      if not (narrows u) then affine b reading (Ops.nth u 0)
      else if moves (Ops.nth u 0) then
        fail b.fn "a cast narrows a value that moves with its loop's trips"
      else computed b reading u
  | Op.After, _ -> affine b reading (Ops.nth u 0)
  | _ -> computed b reading u

and computed b reading u =
  if moves u then
    fail b.fn "a value moves with its loop's trips by no constant factor"
  else if not (reads_variable u) then
    constant (computation b ~fn:b.fn reading u no_env)
  else word (computed_word b reading u)

let affine_sint b reading : Ops.sint -> affine = function
  | Int n -> constant n
  | Sym u -> affine b reading u

(* [a] as a value of the run's ints. *)
let of_affine (a : affine) : Rig_program.value =
  { add = a.add; terms = Iarray.of_list a.terms }

let fixed n : Rig_program.value = { add = n; terms = [||] }

(* A value such as a grid's size or a loop's trips, read as a number. *)
let value b (s : Ops.sint) = of_affine (affine_sint b Number s)

(* Storage *)

(* The memory of storage [base] made at link on [d], whose first [first] bytes
   lie before the storage's. *)
let memory b base d ~first =
  match Ops.Tbl.find_opt b.memories base with
  | Some m -> m
  | None ->
      let m =
        Rig_program.Alloc
          {
            device = device_index b d;
            kind = Device;
            bytes = first + max 1 (bytes base);
            init = "";
          }
      in
      let i = push b.memory m in
      Ops.Tbl.replace b.memories base i;
      i

let add_input b input desc = push b.inputs (input, desc)

let slot_input b ~slot d n =
  match Hashtbl.find_opt b.slot_inputs slot with
  | Some i -> i
  | None ->
      let i = add_input b (Slot slot) { device = device_index b d; bytes = n } in
      Hashtbl.replace b.slot_inputs slot i;
      i

(* A keep of the bound [buf], refused in the link's name. *)
let keep b buf =
  match Rig.Buffer.keep [ buf ] with
  | k -> k
  | exception Invalid_argument why -> fail b.fn "a bound buffer: %s" why

let bound_input b buf =
  match List.assq_opt buf b.bound_inputs with
  | Some i -> i
  | None ->
      let i =
        add_input b (Bound (buf, keep b buf))
          {
            device = device_index b (Rig.Buffer.device buf);
            bytes = Rig.Buffer.length buf;
          }
      in
      b.bound_inputs <- (buf, i) :: b.bound_inputs;
      i

let note_param b slot d n =
  if not (List.exists (fun (s, _, _) -> s = slot) b.params) then
    b.params <- (slot, d, n) :: b.params

(* The bytes before storage made at link on [d] in its memory, which starts on
   [d]'s alignment ([Rig.alignment]): the storage's phase. An io device's
   storage has none. *)
let first_byte b base d =
  let align, p = start base in
  if not (Rig.computes d) then 0
  else if Rig.alignment d < align then
    fail b.fn "%s starts memory on %d bytes, not the %d of %s" (Rig.name d)
      (Rig.alignment d) align
      (Format.asprintf "%a" Ops.pp base)
  else p

(* Storage made for [base] at link. *)
let memory_place b base offset =
  let d = b.named (name base) in
  let first = first_byte b base d in
  let memory = memory b base d ~first in
  {
    place = Memory { memory; first; bytes = max 1 (bytes base) };
    offset;
    device = d;
    start = start base;
  }

(* Where the view [u] lies: in a parameter's buffer, which a run gives; in
   bound storage; or in storage made at link. *)
let locate b u =
  let base, off = view_offset u in
  let offset = affine_sint b Number off in
  match (Ops.op base, Ops.arg base) with
  | Op.Param, Ops.Param p when is_slot base ->
      let d = b.named (name base) and n = bytes base in
      note_param b p.slot d n;
      {
        place = Input (slot_input b ~slot:p.slot d n);
        offset;
        device = d;
        start = start base;
      }
  | Op.Alloc, _ -> memory_place b base offset
  | Op.Buffer, _ -> (
      match Ops.Tbl.find_opt b.bound base with
      | Some buf ->
          {
            place = Input (bound_input b buf);
            offset;
            device = Rig.Buffer.device buf;
            start = start base;
          }
      | None -> memory_place b base offset)
  | _ -> fail b.fn "%s is not storage" (Format.asprintf "%a" Ops.pp base)

(* Steps *)

let emit b step = b.steps <- step :: b.steps

let flush b =
  match b.pending with
  | None -> ()
  | Some p ->
      b.pending <- None;
      emit b
        (Submit
           {
             device = p.on;
             parts = Iarray.of_list (List.rev p.parts);
             slots = Iarray.of_list (Dynarray.to_list p.slots);
           })

(* The submission of [on] that takes the next part. *)
let pending b on =
  match b.pending with
  | Some p when p.on = on -> p
  | _ ->
      flush b;
      let p = { on; parts = []; slots = Dynarray.create () } in
      b.pending <- Some p;
      p

let add_part b p part =
  p.parts <- part :: p.parts;
  if b.separate then flush b

let slot_index p (s : Rig_program.slot) =
  match Dynarray.find_index (( = ) s) p.slots with
  | Some i -> i
  | None -> push p.slots s

(* The steps [f] emits, as the body of a loop. *)
let nested b f =
  flush b;
  let outer = b.steps in
  b.steps <- [];
  f ();
  flush b;
  let body = Iarray.of_list (List.rev b.steps) in
  b.steps <- outer;
  body

(* Launches *)

(* A launch costs the start and join of its threads: on an Intel Core Ultra 5
   235, whose pool's threads spin between a program's launches, a job of one
   empty block on each of its 14 cores takes 1.3 to 1.5 us, and a job of 2 us
   a core ends 2.1 to 3.7 us past its work at loads of 5.1 to 8.5. A core of
   it does 19 operations a nanosecond, so a block of 2^16 of them takes 3.4
   us, about twice that cost. Its bench rows split at 2^17 operations gained
   less than at 2^16; at 2^15 some gained more and one ran slower than at
   2^18, so 2^16 is the smallest at which none lost. *)
let block_work = 1 lsl 16

(* Bytes cost a core less than operations, and less surely: it moves 14 a
   nanosecond from memory and past 100 in its caches. On 10 threads of the same
   CPU, bench rows whose kernels move 1 MiB lying in the caches ran fastest with
   those in 4 to 8 blocks, where 2^18 a block gives 4, and 1.2 to 1.4 times as
   long in the 16 that 2^16 would. So 4 weigh as one operation. *)
let operation_bytes = 4

(* The work of a launch of [ops] operations and [bytes] bytes moved, in
   operations. *)
let work ~ops ~bytes = max ops (bytes / operation_bytes)

(* The blocks a split launch of [extent] iterations, [ops] operations and
   [bytes] bytes moved runs in, and the iterations of each but the last. *)
let blocks ~extent ~ops ~bytes =
  let n = max 1 (min extent (work ~ops ~bytes / block_work)) in
  (n, max 1 (((extent - 1) / n) + 1))

let le bytes at width v =
  match width with
  | 1 -> Bytes.set_int8 bytes at v
  | 2 -> Bytes.set_int16_le bytes at v
  | 4 -> Bytes.set_int32_le bytes at (Int32.of_int v)
  | _ -> Bytes.set_int64_le bytes at (Int64.of_int v)

(* Whether [width] bytes hold [v] as a signed or an unsigned integer, as rig
   checks a scalar of a value per run ({!Rig_program.type-scalar}). *)
let holds width v =
  let bits = 8 * width in
  bits >= 63 || (v >= -(1 lsl (bits - 1)) && v < 1 lsl bits)

(* Writes [a] into [width] bytes at [at]: its constant, or a scalar. *)
let place b bytes scalars at width a =
  match a.terms with
  | [] ->
      if not (holds width a.add) then
        fail b.fn "a parameter of %d bytes cannot hold %d" width a.add;
      le bytes at width a.add
  | _ ->
      let width : Rig_program.width =
        match width with
        | 4 -> W32
        | 8 -> W64
        | _ -> fail b.fn "a value of %d bytes moves with the run" width
      in
      scalars := { Rig_program.at; width; value = of_affine a } :: !scalars

let whole (l : located) : Rig_program.slot =
  match l.place with
  | Memory { memory; first; bytes } ->
      Memory { memory; offset = first; length = bytes }
  | Input i -> Input i

let program_info prg =
  match Ops.arg prg with
  | Ops.Program info -> info
  | _ -> invalid_arg "Tolk_engine: a call of no compiled program"

let kernel_of prg =
  match Ops.arg (Ops.nth prg 0) with
  | Ops.Kernel k -> k
  | _ -> invalid_arg "Tolk_engine: a program of no kernel"

(* The binary of a compiled program, its last source. *)
let binary prg =
  match Ops.src prg with
  | [ _; _; _; b ] -> (
      match Ops.arg b with
      | Ops.Bytes lib -> lib
      | _ -> invalid_arg "Tolk_engine: a program of no binary")
  | _ -> invalid_arg "Tolk_engine: a program of no binary"

let image b dev binary =
  match Hashtbl.find_opt b.image_of (dev, binary) with
  | Some i -> i
  | None ->
      let i =
        push b.images
          { Rig_program.device = dev; binary }
      in
      Hashtbl.replace b.image_of (dev, binary) i;
      i

type grid = Rig_program.value * Rig_program.value * Rig_program.value

let one : grid = (fixed 1, fixed 1, fixed 1)

let triple : Rig_program.value list -> grid = function
  | [ x; y; z ] -> (x, y, z)
  | [ x; y ] -> (x, y, fixed 1)
  | [ x ] -> (x, fixed 1, fixed 1)
  | _ -> one

(* How a run computes [s], a split loop's count, which reads no range, as a
   number: a constant once, at link. *)
let counter b (s : Ops.sint) =
  match s with
  | Int n -> fun _ -> n
  | Sym u when moves u ->
      fail b.fn "a split loop's iterations move with its loop's trips"
  | Sym u when not (reads_variable u) ->
      let n = computation b ~fn:b.fn Number u no_env in
      fun _ -> n
  | Sym u -> computation b ~fn:run_fn Number u

(* How a run computes the estimate [s], operations or bytes, saturated at an
   [int]'s bounds: a loop bounded by a loaded value counts its type's greatest
   trips, which only need to be many. *)
let magnitude b (s : Ops.sint) =
  match s with
  | Int n -> fun _ -> n
  | Sym u when moves u ->
      fail b.fn "a split loop's estimates move with its loop's trips"
  | Sym _ ->
      let z = Shape.sym_compile_z s (reader b.cells) in
      fun env ->
        let n = z env in
        if Bigint.fits_int n then Bigint.to_int n
        else if Bigint.sign n > 0 then max_int
        else min_int

(* The grid of a host program that splits its loop of [extent] iterations into
   blocks: a group of threads per block, a thread per iteration. *)
let split_grid b (extent : Ops.sint) (ops : Ops.sint) (bytes : Ops.sint) :
    grid * grid =
  match (extent, ops, bytes) with
  | Int extent, Int ops, Int bytes ->
      let n, t = blocks ~extent ~ops ~bytes in
      ((fixed n, fixed 1, fixed 1), (fixed t, fixed 1, fixed 1))
  | extent, ops, bytes ->
      let extent = counter b extent in
      let ops = magnitude b ops and bytes = magnitude b bytes in
      let split env =
        blocks ~extent:(extent env) ~ops:(ops env) ~bytes:(bytes env)
      in
      let n env = fst (split env) and t env = snd (split env) in
      let computed f = of_affine (word (new_word b (Computed f))) in
      ((computed n, fixed 1, fixed 1), (computed t, fixed 1, fixed 1))

(* A kernel's vector accesses lie on their width only where each buffer it
   accesses starts at its storage's alignment and phase ({!Tolk.Codegen}).
   Linking checks a bound buffer here, and each run the buffers of parameters. A
   copy moves bytes wherever they start. *)
let note_start b (l : located) =
  match l.place with
  | Memory _ -> ()
  | Input i -> (
      match fst (Dynarray.get b.inputs i) with
      | Slot slot -> (
          match Hashtbl.find_opt b.starts slot with
          | None -> Hashtbl.replace b.starts slot l.start
          | Some s when s = l.start -> ()
          | Some (align, p) ->
              let align', p' = l.start in
              fail b.fn
                "slot %d is accessed %d bytes past a multiple of %d and %d \
                 past %d"
                slot p align p' align')
      | Bound (buf, _) when not (starts_at buf l.start) ->
          let align, p = l.start in
          fail b.fn
            "a bound buffer of %s starts %d bytes past a multiple of %d, not %d"
            (Rig.name (Rig.Buffer.device buf))
            (Rig.Buffer.phase buf align)
            align p
      | Bound _ -> ())

(* The label of a launch of the program [prg], whose kernel is named [name]:
   the name for the schedule's first program of that name, numbered past it
   for each other ([n1], [n2], ...) in the order they are first launched, so
   that a profile's work tells apart the kernels of one name. Two programs
   that compile to one binary, as an attention's over two numbers of rows,
   are told apart too, since their calls' arguments and estimates differ.
   The numbers are the schedule's own: another schedule numbers its programs
   afresh, and compilation's output names the programs unnumbered. *)
let label b name prg =
  let seen = Option.value (Hashtbl.find_opt b.labels name) ~default:[] in
  let k =
    match List.find_index (Ops.equal prg) seen with
    | Some k -> k
    | None ->
        Hashtbl.replace b.labels name (seen @ [ prg ]);
        List.length seen
  in
  if k = 0 then name else name ^ "n" ^ string_of_int k

(* The launch of the compiled program [prg] that [call] makes on [d], as a part
   of the pending submission [p] of [d]. *)
let launch b p call prg d : Rig_program.launch =
  let info = program_info prg and k = kernel_of prg in
  let kname = label b (Ops.function_name k) prg in
  let kind = (target d).device in
  if kind <> info.target.device then
    fail b.fn "%s runs no %s program" (Rig.name d) info.target.device;
  let host = kind = "CPU" in
  let image = image b p.on (binary prg) in
  let slot_of p = match Ops.arg p with Ops.Param p -> p.slot | _ -> -1 in
  (* Its parameters, in slot order, the order the program takes them, as
     parameters or packed into its bytes: a pointer to each buffer and each
     scalar, each aligned to its size, as the program reads them
     ({!Tolk.Codegen}). A split program's bounds are those of its whole loop,
     which its entry narrows to each block's. *)
  let fields =
    List.combine (Shape.kernel_params prg) (Hcq2.get_call_kernel_args call prg)
  in
  let offsets = Renderer.Tiny_elf.layout (List.map fst fields) in
  (* A structure's size is a multiple of its widest field's. *)
  let size, align =
    List.fold_left
      (fun (m, a) (o, dt) ->
        let n = Dtype.itemsize dt in
        (max m (o + n), max a n))
      (0, 4) offsets
  in
  let params = Bytes.make (Helpers.round_up size align) '\000' in
  let scalars = ref [] in
  let refs =
    List.concat
      (List.map2
         (fun (prm, a) (at, dt) ->
           if Ops.addrspace prm = Some Dtype.Alu then begin
             (* A scalar of 8 bytes takes a value's bits, and a narrower one
                its number, which its bytes must hold. *)
             let width = Dtype.itemsize dt in
             let reading = if width = 8 then Bits else Number in
             place b params scalars at width (affine b reading a);
             []
           end
           else
             let l = locate b a in
             note_start b l;
             place b params scalars at 8 l.offset;
             let use : Rig_program.use =
               if List.mem (slot_of prm) info.outs then Write else Read
             in
             [ { Rig_program.slot = slot_index p (whole l); at; use } ])
         fields offsets)
  in
  (* A grid, as a split loop's size, reads each scalar as its call gives it
     ({!Hcq2.call_values}). *)
  let passed = Hcq2.call_values call in
  let groups, threads =
    match k.split with
    | Some s ->
        (* The bound [hi] of the whole loop is its iterations. *)
        let extent =
          List.find_map
            (fun (prm, x) -> if slot_of prm = s.hi then Some (sint x) else None)
            fields
          |> Option.value ~default:(passed s.iterations)
        in
        let ops, bytes =
          match k.estimates with
          | Some e -> (passed e.ops, passed e.mem)
          | None -> (extent, Int 0)
        in
        split_grid b extent ops bytes
    | None when host -> (one, one)
    | None ->
        let dims d = triple (List.map (fun s -> value b (passed s)) d) in
        (dims info.global_size, dims info.local_size)
  in
  let estimates = Hcq2.estimate_uop call in
  b.kernels <- { device = d; name = kname; call; estimates } :: b.kernels;
  {
    image;
    name = Codegen.symbol;
    label = kname;
    params = Bytes.to_string params;
    scalars = Iarray.of_list !scalars;
    refs = Iarray.of_list refs;
    groups;
    threads;
    shared = fixed 0;
  }

(* The members of a launch, each the call of a program, on [d]. Those whose grid
   and work are known run at once, on a thread for each block that their work
   together fills. One whose work only a run knows then runs in turn, on as many
   threads as its own blocks take. Under [b.separate] all run in turn, each
   timed alone. *)
let members b calls d =
  let on = device_index b d in
  let launch p c = launch b p c (Ops.body c) d in
  let in_turn c =
    let p = pending b on in
    add_part b p (Launch (launch p c))
  in
  if b.separate then List.iter in_turn calls
  else
    let p = pending b on in
    let member c =
      let l = launch p c in
      match (l.groups, Hcq2.estimate_uop c) with
      | ( ({ terms = [||]; add = groups }, _, _),
          { ops = Int ops; mem = Int bytes; _ } ) ->
          Either.Left (work ~ops ~bytes, groups, l)
      | _ -> Right l
    in
    let known, others = List.partition_map member calls in
    let total = List.fold_left (fun n (w, _, _) -> n + w) 0 known in
    (* A thread takes the last groups one by one, so those of most work come
       last ({!Rig.Submission.at_once}). *)
    let by_group (w, n, _) (w', n', _) = Int.compare (w / n) (w' / n') in
    let launches =
      List.map (fun (_, _, l) -> l) (List.stable_sort by_group known)
    in
    add_part b p
      (At_once
         {
           workers = max 1 (total / block_work);
           launches = Iarray.of_list launches;
         });
    List.iter (fun l -> add_part b p (Launch l)) others

(* Copies *)

(* [l] as the end of a copy part or a move: its memory or input whole, at the
   offset each step computes from the run's ints. *)
let copy_end (l : located) : Rig_program.slot * Rig_program.value =
  let slot : Rig_program.slot =
    match l.place with
    | Memory { memory; first; bytes } ->
        Memory { memory; offset = first; length = bytes }
    | Input i -> Input i
  in
  (slot, of_affine l.offset)

(* The copy [call] makes: a copy part of the source's device or the
   destination's, the source's first, where it copies between the two
   ([copies_between]), or else a move of the program. *)
let copy b call =
  match Hcq2.get_call_arg_uops call with
  | [ dst; src ] ->
      let length = bytes dst in
      let d = locate b dst and s = locate b src in
      let dst_slot, dst_offset = copy_end d
      and src_slot, src_offset = copy_end s in
      let runs c = copies_between c s.device d.device in
      begin match List.find_opt runs [ s.device; d.device ] with
      | Some c ->
          let p = pending b (device_index b c) in
          let src = slot_index p src_slot in
          let dst = slot_index p dst_slot in
          add_part b p (Copy { src; src_offset; dst; dst_offset; length })
      | None ->
          flush b;
          emit b
            (Move
               {
                 src = src_slot;
                 src_offset;
                 dst = dst_slot;
                 dst_offset;
                 length;
               })
      end
  | _ -> fail b.fn "a copy of other than two buffers"

(* Calls *)

let rec entry b e =
  match Ops.op e with
  | Op.End ->
      let rec ranges = function
        | [] -> body b (Ops.nth e 0)
        | r :: rest -> loop b r None (fun () -> ranges rest)
      in
      ranges (List.tl (Ops.src e))
  | Op.Backedge ->
      let flag = locate b (Ops.nth e 2) in
      if flag.offset.terms <> [] then
        fail b.fn "a back edge's flag moves with the run's words";
      let flag = (fst (copy_end flag), flag.offset.add) in
      loop b (Ops.nth e 1) (Some flag) (fun () -> body b (Ops.nth e 0))
  | Op.Linear -> body b e
  | _ -> call b e

and body b e =
  if Ops.op e = Op.Linear then List.iter (entry b) (Ops.src e) else entry b e

(* A loop over the range [r], or one trip where [r] is no range, around the
   steps [f] emits. *)
and loop b r flag f =
  let trips, trip =
    if Ops.op r <> Op.Range then (fixed 1, None)
    else
      let trips = value b (sint (Ops.nth r 0)) in
      let w = new_word b Trip in
      Ops.Tbl.replace b.trips r w;
      (trips, Some w)
  in
  let body = nested b f in
  Ops.Tbl.remove b.trips r;
  emit b (Loop { trips; trip; flag; body })

and call b e =
  let c = Ops.without_after e in
  let prg = Ops.body c and args = Hcq2.get_call_arg_uops c in
  (* Each parameter a call takes is a slot of the runs, whether its program
     reads it or not. *)
  List.iter
    (fun u ->
      let base, _ = view_offset u in
      match Ops.arg base with
      | Ops.Param p when is_slot base ->
          note_param b p.slot (b.named (name base)) (bytes base)
      | _ -> ())
    args;
  match (Ops.op prg, args) with
  | Op.Store, _ -> copy b c
  (* A program, or a launch of programs, that is passed no buffer writes
     nothing. *)
  | Op.Program, [] -> ()
  | Op.Sink, [] when Shape.is_launch prg -> ()
  | Op.Program, first :: _ ->
      let d = b.named (name first) in
      let p = pending b (device_index b d) in
      add_part b p (Launch (launch b p c prg d))
  | Op.Sink, first :: _ when Shape.is_launch prg ->
      members b (Shape.launch_members c) (b.named (name first))
  | o, _ -> fail b.fn "%s is no call to run" (Format.asprintf "%a" Op.pp o)

(* Linked schedules *)

(* Storage each run of a schedule linked per run makes: [bytes] of [device]
   starting at the alignment and phase [at], in the slot its parameter
   takes. *)
type made = { slot : int; device : Rig.t; bytes : int; at : int * int }

type t = {
  lock : Mutex.t; (* the frame is shared: one run at a time *)
  loaded : Rig_program.loaded;
  given : (int * Rig.t * int) list;
      (* the parameters the caller binds: slot, device and bytes *)
  given_starts : (int * (int * int)) list;
      (* the given parameters kernels read, by slot, and the alignment and
         phase their buffers start at *)
  cells : (string, int) Hashtbl.t; (* the variables' cells, by name *)
  env : env; (* the variables of the run being made *)
  words : word_kind array;
  inputs : input array;
  frame : Rig_program.frame;
  idle : Rig.Buffer.t;
      (* what the frame's inputs hold between runs, so that the schedule keeps
         none of a run's buffers *)
  width : int; (* the slots a run binds, the made storage's included *)
  made : made array;
  calls : int;
  kernels : kernel list;
  launches : (Rig.t * string list) option array;
      (* for each step of the program, a [Submit] step's device and the
         kernels it launches *)
  looped : bool; (* whether a step of the program is a [Loop] *)
}

(* The description of the program of the calls [entries] that [b] links, and
   its devices. *)
let describe b entries =
  List.iter (entry b) entries;
  flush b;
  let rigs = Dynarray.to_list b.rigs in
  let desc =
    {
      Rig_program.devices = Iarray.of_list (List.map Rig.arch rigs);
      memory = Iarray.of_list (Dynarray.to_list b.memory);
      images = Iarray.of_list (Dynarray.to_list b.images);
      inputs = Iarray.of_list (List.map snd (Dynarray.to_list b.inputs));
      ints = Dynarray.length b.words;
      steps = Iarray.of_list (List.rev b.steps);
    }
  in
  (desc, Iarray.of_list rigs)

(* The program of the calls [entries] that [b] links. *)
let assemble b entries =
  let desc, rigs = describe b entries in
  match Rig_program.load desc rigs with
  | Ok l -> l
  | Error why -> failwith (b.fn ^ ": " ^ why)

(* Ends the keeps of the buffers bound in [b], whose link raised, so that a
   take right after the raise finds their memory free. *)
let release_bound (b : builder) =
  Dynarray.iter
    (function Bound (_, k), _ -> Rig.Buffer.release k | Slot _, _ -> ())
    b.inputs

let builder ~fn ~separate ~devices bound =
  {
    fn;
    named = devices;
    separate;
    bound;
    cells = Hashtbl.create 16;
    rigs = Dynarray.create ();
    memory = Dynarray.create ();
    memories = Ops.Tbl.create 16;
    images = Dynarray.create ();
    image_of = Hashtbl.create 16;
    labels = Hashtbl.create 16;
    inputs = Dynarray.create ();
    slot_inputs = Hashtbl.create 16;
    bound_inputs = [];
    params = [];
    starts = Hashtbl.create 16;
    words = Dynarray.create ();
    var_words = Hashtbl.create 16;
    computed = Ops.Tbl.create 16;
    numbers = Ops.Tbl.create 16;
    trips = Ops.Tbl.create 16;
    steps = [];
    pending = None;
    kernels = [];
  }

(* Storage of a schedule linked per run

   Each storage node that no buffer is bound to becomes a parameter in a slot
   past the caller's, which each run binds to storage it makes before its first
   call and returns after its last. The run is one program of rig's, which
   binds its inputs once, before its first step. A schedule whose storage is
   planned into arenas makes its arenas, so a run holds what its plan places at
   once. *)

(* The storage nodes that [e] takes ({!Memory.taken}) and no buffer is bound
   to. *)
let made_storage bound e =
  List.filter
    (fun u ->
      match Ops.op u with
      | Op.Alloc -> true
      | Op.Buffer -> not (Ops.Tbl.mem bound u)
      | _ -> false)
    (Memory.taken e)

let first_free_slot linear =
  List.fold_left
    (fun n u ->
      match Ops.arg u with
      | Ops.Param p when is_slot u -> max n (p.slot + 1)
      | _ -> n)
    0
    (Ops.toposort ~calls:Skip linear)

(* [linear] linked per run: its storage as parameters, and the storage each
   run makes for them, in the order the calls first take it. *)
let per_run_storage ~named bound linear =
  let seen = Ops.Tbl.create 16 and order = ref [] in
  List.iter
    (fun e ->
      List.iter
        (fun u ->
          if not (Ops.Tbl.mem seen u) then begin
            Ops.Tbl.replace seen u ();
            order := u :: !order
          end)
        (made_storage bound e))
    (Ops.src linear);
  let next = first_free_slot linear in
  let made =
    List.mapi
      (fun k u ->
        let d = named (name u) in
        let at = if Rig.computes d then start u else (1, 0) in
        (u, { slot = next + k; device = d; bytes = max 1 (bytes u); at }))
      (List.rev !order)
  in
  let param (u, m) =
    let align, phase = start u in
    ( u,
      Shape.param
        ~shape:[ Ops.Int (Shape.max_numel u) ]
        ?device:(Ops.device u) ~phase ~align m.slot (Ops.dtype u) )
  in
  ( Ops.substitute ~calls:Skip ~pass:Once linear (List.map param made),
    Array.of_list (List.map snd made) )

let is_loop : Rig_program.step -> bool = function
  | Loop _ -> true
  | Submit _ | Move _ | Send _ -> false

(* For each step that [b] assembled, in step order, a [Submit] step's device
   and the names of the kernels it launches. *)
let launches (b : builder) =
  let labels : Rig_program.part -> string list = function
    | Launch { label; _ } -> [ label ]
    | At_once { launches; _ } ->
        List.map
          (fun (l : Rig_program.launch) -> l.label)
          (Iarray.to_list launches)
    | Words _ | Copy _ -> []
  in
  let names parts = List.concat_map labels (Iarray.to_list parts) in
  let step : Rig_program.step -> _ = function
    | Submit { device; parts; _ } ->
        Some (Dynarray.get b.rigs device, names parts)
    | Move _ | Loop _ | Send _ -> None
  in
  Array.of_list (List.rev_map step b.steps)

(* The storage nodes [bound] binds, checked against [devices], and the
   schedule a link of [linear] runs, with the storage each run makes. *)
let prepared ~fn ~devices ~bound ~storage linear =
  if Ops.op linear <> Op.Linear then fail fn "not a compiled schedule";
  let tbl = Ops.Tbl.create 16 in
  List.iter
    (fun (u, buf) ->
      if Ops.op u <> Op.Buffer then
        fail fn "%s is not storage" (Format.asprintf "%a" Ops.pp u);
      let n = name u in
      if
        (not (Rig.equal (Rig.Buffer.device buf) (devices n)))
        || Rig.Buffer.length buf < bytes u
      then fail fn "a storage node is not bound to %d bytes of %s" (bytes u) n;
      Ops.Tbl.replace tbl u buf)
    bound;
  let linear, made =
    match storage with
    | Linked -> (linear, [||])
    | Per_run -> per_run_storage ~named:devices tbl linear
  in
  (tbl, linear, made)

let link_with ~separate ~devices ?(bound = []) ?(storage = Linked) linear =
  let fn = "Tolk_engine.link" in
  let calls = List.length (Ops.src linear) in
  let tbl, linear, made = prepared ~fn ~devices ~bound ~storage linear in
  let b = builder ~fn ~separate ~devices tbl in
  match assemble b (Ops.src linear) with
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      release_bound b;
      Printexc.raise_with_backtrace e bt
  | loaded ->
      let is_made slot = Array.exists (fun m -> m.slot = slot) made in
      let given = List.filter (fun (s, _, _) -> not (is_made s)) b.params in
      let given_starts =
        Hashtbl.fold
          (fun slot s l -> if is_made slot then l else (slot, s) :: l)
          b.starts []
      in
      let width =
        List.fold_left
          (fun n (s, _, _) -> max n (s + 1))
          (Array.fold_left (fun n m -> max n (m.slot + 1)) 0 made)
          given
      in
      let inputs = Array.of_list (List.map fst (Dynarray.to_list b.inputs)) in
      let n = Hashtbl.length b.cells in
      let idle = Rig.Buffer.of_string "" in
      {
        lock = Mutex.create ();
        loaded;
        given = List.rev given;
        given_starts;
        cells = b.cells;
        env = { values = Array.make n 0; set = Array.make n false };
        words = Dynarray.to_array b.words;
        inputs;
        frame =
          {
            inputs = Array.make (Array.length inputs) idle;
            ints = Array.make (Dynarray.length b.words) 0;
          };
        idle;
        width;
        made;
        calls;
        kernels = List.rev b.kernels;
        launches = launches b;
        looped = List.exists is_loop b.steps;
      }

let link ~devices ?bound ?storage linear =
  link_with
    ~separate:(Setting.value Setting.debug >= 2)
    ~devices ?bound ?storage linear

let footprint ~devices ?(bound = []) ?(storage = Linked) linear =
  let fn = "Tolk_engine.footprint" in
  let tbl, linear, made = prepared ~fn ~devices ~bound ~storage linear in
  let b =
    builder ~fn ~separate:(Setting.value Setting.debug >= 2) ~devices tbl
  in
  let desc, rigs =
    Fun.protect
      ~finally:(fun () -> release_bound b)
      (fun () -> describe b (Ops.src linear))
  in
  let counted =
    List.map (fun (d, n) -> (d, ref n)) (Rig_program.footprint desc rigs)
  in
  Array.iter
    (fun m ->
      let n = Rig.allocation m.device (made_bytes m.device m.bytes m.at) in
      match List.find_opt (fun (d, _) -> Rig.equal d m.device) counted with
      | Some (_, total) -> total := !total + n
      | None -> ())
    made;
  List.map (fun (d, n) -> (d, !n)) counted

(* The buffer [slots] binds to [slot], which [check_slots] found. *)
let slot_buffer slots slot = Option.get slots.(slot)

(* Checks, without allocating, that each buffer a kernel accesses starts at its
   parameter's phase. *)
let rec check_starts fn slots = function
  | [] -> ()
  | (slot, start) :: rest ->
      let buf = slot_buffer slots slot in
      if not (starts_at buf start) then begin
        let align, p = start in
        fail fn
          "slot %d's buffer of %s starts %d bytes past a multiple of %d, not %d"
          slot
          (Rig.name (Rig.Buffer.device buf))
          (Rig.Buffer.phase buf align)
          align p
      end;
      check_starts fn slots rest

let check_slots t slots =
  let fn = "Tolk_engine.run" in
  List.iter
    (fun (slot, d, n) ->
      match if slot < Array.length slots then slots.(slot) else None with
      | None -> fail fn "no buffer for slot %d" slot
      | Some buf ->
          if not (Rig.equal (Rig.Buffer.device buf) d) then
            fail fn "slot %d takes a buffer of %s, not of %s" slot (Rig.name d)
              (Rig.name (Rig.Buffer.device buf));
          if Rig.Buffer.length buf < n then
            fail fn "slot %d takes %d bytes, not %d" slot n
              (Rig.Buffer.length buf))
    t.given;
  check_starts fn slots t.given_starts

(* Writes the words of [t]'s frame: the variables [vars] binds, and the values
   computed from them. *)
let words t ~vars =
  let env = t.env in
  Array.fill env.set 0 (Array.length env.set) false;
  (* The first binding of a name binds it. [Hashtbl.find] allocates no
     option, so a run allocates nothing for its variables. *)
  List.iter
    (fun (name, v) ->
      match Hashtbl.find t.cells name with
      | i when not env.set.(i) ->
          env.values.(i) <- v;
          env.set.(i) <- true
      | _ | (exception Not_found) -> ())
    vars;
  let ints = t.frame.ints in
  for w = 0 to Array.length t.words - 1 do
    match t.words.(w) with Computed f -> ints.(w) <- f env | Trip -> ()
  done

(* Writes the inputs of [t]'s frame from [slots]. *)
let inputs t slots =
  for k = 0 to Array.length t.inputs - 1 do
    t.frame.inputs.(k) <-
      (match t.inputs.(k) with
      | Bound (buf, _) -> buf
      | Slot slot -> slot_buffer slots slot)
  done

(* [call]'s answer for [t]'s program over its frame on [slots], a run or a
   time ([Rig_program.run], [Rig_program.time]), after which the frame drops
   the run's buffers. *)
let run_on call t slots =
  inputs t slots;
  Fun.protect
    ~finally:(fun () ->
      Array.fill t.frame.inputs 0 (Array.length t.frame.inputs) t.idle)
    (fun () -> call t.loaded t.frame)

(* [call]'s answer for [t] on [slots] ([run_on]). The storage of a schedule
   linked per run is made before the run, in its slots, and returned after
   it, its memory coming back once the work on it is done; on a raise, all
   that was made is returned. A schedule that makes no storage runs on the
   caller's slots. *)
let run_with t ~vars slots call =
  words t ~vars;
  if Array.length t.made = 0 then run_on call t slots
  else begin
    let all = Array.make t.width None in
    Array.blit slots 0 all 0 (Int.min (Array.length slots) t.width);
    let held = ref [] in
    let return whole =
      ignore (Rig.Buffer.free ~why:"a run's storage" whole : bool)
    in
    Fun.protect
      ~finally:(fun () -> List.iter return !held)
      (fun () ->
        Array.iter
          (fun m ->
            let whole, buf = made_at m.device m.bytes m.at in
            held := whole :: !held;
            all.(m.slot) <- Some buf)
          t.made;
        run_on call t all)
  end

(* Reports *)

let kernels_run = Atomic.make 0

(* One line per kernel, as [DEBUG=2] prints it: its device, how many kernels ran
   before it, its name, its number of arguments and, when known, its time and
   throughput. *)
let report ~device ~name ~args ~vars (e : Ops.estimates) time =
  let count = Atomic.fetch_and_add kernels_run 1 + 1 in
  let timing =
    match time with
    | None -> ""
    | Some s ->
        (* A variable the run does not bind takes its bound value. *)
        let var n vars =
          match (List.assoc_opt (Ops.expr n) vars, Ops.arg n) with
          | Some x, _ -> x
          | None, Ops.Param { bound = Some x; _ } -> Dtype.Value.to_int x
          | None, _ -> invalid_arg ("the variable " ^ Ops.expr n ^ " has no value")
        in
        let per x =
          Bigint.to_float (Shape.sym_compile_z x var vars) /. Float.max s 1e-20
        in
        Printf.sprintf " tm %s (%7.0f GFLOPS %4.0f GB/s)"
          (Helpers.time_to_str ~w:9 s)
          (per e.ops *. 1e-9)
          (per e.mem *. 1e-9)
  in
  let device = String.sub device 0 (Int.min 7 (String.length device)) in
  Printf.printf "*** %-7s %4d %s arg %2d%s\n%!" device count
    (Helpers.ansipad name 46) args timing

(* The variables the run binds, by name, for the reports. *)
let bindings t =
  Hashtbl.fold
    (fun name i vars ->
      if t.env.set.(i) then (name, t.env.values.(i)) :: vars else vars)
    t.cells []

(* A line for each kernel of each submission's work in [events], timed where the
   work is one kernel's. *)
let print_reports t events =
  let vars = bindings t in
  let line k time =
    let args = Hcq2.get_call_arg_uops k.call in
    report ~device:(Rig.name k.device) ~name:k.name ~args:(List.length args)
      ~vars k.estimates time
  in
  let kernel d name =
    List.find_opt
      (fun (k : kernel) -> Rig.equal k.device d && k.name = name)
      t.kernels
  in
  List.iter
    (function
      | Rig.Profile.Work w -> (
          match String.split_on_char ',' w.name |> List.map String.trim with
          | [ name ] ->
              Option.iter
                (fun k ->
                  line k (Some (Float.of_int (w.stop - w.start) *. 1e-9)))
                (kernel w.device name)
          | names ->
              List.iter
                (fun name ->
                  Option.iter (fun k -> line k None) (kernel w.device name))
                names)
      | _ -> ())
    events

(* Running *)

let submit t ~vars slots =
  check_slots t slots;
  Mutex.protect t.lock (fun () ->
      ignore (run_with t ~vars slots Rig_program.run))

let run ?(vars = []) t slots =
  let debug = Setting.value Setting.debug in
  if debug >= 1 && t.calls >= 10 then
    Printf.printf "jit execs %d calls\n%!" t.calls;
  if debug < 2 then ignore (submit t ~vars slots)
  else
    let _, events = Rig.Profile.take (fun () -> submit t ~vars slots) in
    print_reports t events

(* Timing *)

let link_call ~devices call =
  if Ops.op call <> Op.Call || Ops.op (Ops.body call) <> Op.Program then
    fail "Tolk_engine.link_call" "not a call of a compiled program";
  let targets n = target (devices n) in
  link_with ~separate:true ~devices
    (Compile.compile_linear ~targets (Ops.v Op.Linear ~src:[ call ]))

(* Clean, cold caches

   A sample starts from a clean, cold cache: before it, outside its time, a
   kernel reads a buffer of twice its device's last-level cache, the scrub,
   written once when it is made. A read leaves clean lines, which the timed
   kernel evicts without writing any back, and twice the cache's bytes evict
   every line wherever the timed buffers lie: a read of the cache's own bytes
   leaves some cached, by the cache's placement of addresses. *)

(* The bytes of [d]'s last-level cache, where its driver knows them: a fact of
   the part, which sizes the scrub alone and never what is compiled. *)
let cache_bytes d = Rig.cache_bytes d

(* The words of a row of the scrub, each summed down its column by a thread
   of its own: adjacent threads read adjacent words. *)
let scrub_width = 32768

(* out[i] = sum_j scrub[j * scrub_width + i] over [rows] rows of 32-bit
   words. *)
let scrub_kernel rows =
  let words slot n = Shape.placeholder ~slot [ n ] Dtype.Uint32 in
  let i = Ops.range ~axis_type:Weak (Int scrub_width) [ 0 ] in
  let j = Ops.range ~axis_type:Weak (Int rows) [ 1 ] in
  let word =
    Ops.index (words 1 (rows * scrub_width)) Ops.O.[ (j * int scrub_width) + i ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ~name:"scrub" ())
    [
      Ops.end_
        (Ops.store
           (Ops.index (words 0 scrub_width) [ i ])
           (Ops.reduce word Op.Add [ j ]))
        [ i ];
    ]

type device_scrub = {
  on : Rig.t;
  read : t; (* the scrub's read, linked *)
  buffers : Rig.Buffer.t option array; (* its sums, then the scrub *)
}

(* Reads [s]'s buffer and waits for the read. *)
let read_scrub s =
  Mutex.protect s.read.lock (fun () ->
      ignore (run_with s.read ~vars:[] s.buffers Rig_program.run));
  Rig.Buffer.wait (Option.get s.buffers.(0)) Read

let device_scrub d bytes =
  let row = 4 * scrub_width in
  let rows = max 1 (((2 * bytes) + row - 1) / row) in
  let prg = Codegen.to_program (scrub_kernel rows) (renderer d) in
  let device = (target d).device in
  let param slot n =
    Shape.param ~shape:[ Ops.Int n ] ~device slot Dtype.Uint32
  in
  let read =
    link_call ~devices:(fun _ -> d)
      (Ops.call prg [ param 0 scrub_width; param 1 (rows * scrub_width) ])
  in
  let words = Rig.Buffer.create d (rows * scrub_width * 4) in
  Rig.Buffer.fill words '\x00';
  let s =
    {
      on = d;
      read;
      buffers = [| Some (Rig.Buffer.create d (scrub_width * 4)); Some words |];
    }
  in
  (* A first read writes the fill's lines back, so the first sample starts
     from clean lines too. *)
  read_scrub s;
  s

(* The devices that run a kernel of [t], once each. *)
let timed_devices t =
  List.fold_left
    (fun ds (k : kernel) ->
      if List.exists (Rig.equal k.device) ds then ds else k.device :: ds)
    [] t.kernels
  |> List.rev

let slots t =
  let n = List.fold_left (fun n (slot, _, _) -> max n (slot + 1)) 0 t.given in
  let slots = Array.make n None in
  List.iter
    (fun (slot, d, bytes) ->
      let buf =
        match List.assoc_opt slot t.given_starts with
        | Some start -> create_at d (max 1 bytes) start
        | None -> Rig.Buffer.create d (max 1 bytes)
      in
      slots.(slot) <- Some buf)
    t.given;
  slots

type scrub = device_scrub list

let scrub t =
  List.filter_map
    (fun d -> Option.map (device_scrub d) (cache_bytes d))
    (timed_devices t)

(* Refuses a schedule with a loop, whose steps a run may submit once per trip:
   [Rig_program.time] times a program without one. *)
let check_unlooped t =
  if t.looped then
    fail "Tolk_engine.time"
      "a schedule with a loop, whose steps a run may submit once per trip"

(* Raises for the step of [device] launching [kernels], whose device did not
   time its work: a sum without it would be short. A device drops a sample
   whose times its driver finds outside the host's window, so a [Failure],
   which a search takes as the failure of that sample or that candidate,
   never of the search. *)
let untimed device kernels =
  failwith
    (Printf.sprintf "Tolk_engine.time: %s timed no work for %s"
       (Rig.name device)
       (String.concat ", " kernels))

(* The sum of the times of the run's steps that launch a kernel. The steps
   are numbered as the program's, which [t.launches] describes. *)
let time ?(vars = []) ?(scrub = []) t slots =
  check_unlooped t;
  check_slots t slots;
  List.iter
    (fun s ->
      if List.exists (fun (k : kernel) -> Rig.equal k.device s.on) t.kernels
      then read_scrub s)
    scrub;
  let times =
    Mutex.protect t.lock (fun () -> run_with t ~vars slots Rig_program.time)
  in
  let ns = ref 0 in
  Array.iteri
    (fun i step_ns ->
      match t.launches.(i) with
      | Some (device, (_ :: _ as kernels)) ->
          if step_ns < 0 then untimed device kernels;
          ns := !ns + step_ns
      | Some (_, []) | None -> ())
    times;
  Float.of_int !ns *. 1e-9

(* Compiled schedules kept whole

   A later process that compiles the same function finds what {!Jit.jit_lower}
   made and schedules nothing, compiles nothing and reads no kernel's program.
   The entry is a function of the exported function ({!Schedule.export}) up to
   its numbering ({!Schedule.numbered}), of what it takes for each extern, of
   what shapes compilation and of the targets: a search, a program made under
   debug output and one collected for {!Compile.kernels} are never kept. A
   program is reduced to what linking reads, its source, kernel body and
   instructions gone, and its binary kept apart from the graph's text, where
   quoting would grow it several times. *)

let source_digest = Engine_digest.digest

let compiled_table = "compiled"
let binary_index = function Ops.Bytes i -> int_of_string_opt i | _ -> None

(* [prg] reduced to what linking reads: its information, the kernel's arguments,
   its parameters, and as binary the index [i] among the binaries. *)
let thin i prg =
  match (Ops.arg prg, Ops.src prg) with
  | Ops.Program info, [ sink; linear; _; _ ] ->
      let params =
        List.filter
          (fun u -> Ops.op u = Op.Param && List.memq u info.params)
          (Ops.src linear)
      in
      Ops.replace prg
        ~src:
          [
            Ops.replace sink ~src:[];
            Ops.replace linear ~src:params;
            Ops.v Op.Source ~arg:(Ops.String "");
            Ops.v Op.Binary ~arg:(Ops.Bytes (string_of_int i));
          ]
  | _ -> invalid_arg "Jit: a program that is not compiled"

let binary_of prg =
  match Ops.src prg with
  | [ _; _; _; b ] -> (
      match Ops.arg b with Ops.Bytes lib -> lib | _ -> invalid_arg "Jit: no binary")
  | _ -> invalid_arg "Jit: no binary"

(* The programs [linear] reaches, each once, and [linear] with each reduced
   ([thin]). *)
let reduced linear =
  let programs =
    List.filter
      (fun u -> Ops.op u = Op.Program)
      (Ops.toposort ~calls:Enter linear)
  in
  let linear =
    Ops.substitute ~calls:Enter ~pass:Once linear
      (List.mapi (fun i p -> (p, thin i p)) programs)
  in
  (linear, List.map binary_of programs)

(* The entry: a header of the numbers of bytes of the text and of each binary,
   then the text and the binaries. *)
let encode text binaries =
  let parts = text :: binaries in
  let lengths = List.map (fun s -> string_of_int (String.length s)) parts in
  String.concat "" ((String.concat " " lengths ^ "\n") :: parts)

(* The entry's text and binaries, or [None] if it is not one. *)
let decode entry =
  (* Each length is checked against the bytes left before it is added, so that
     no sum wraps. *)
  let rec parts pos = function
    | [] -> if pos = String.length entry then Some [] else None
    | None :: _ -> None
    | Some n :: rest ->
        if n < 0 || n > String.length entry - pos then None
        else
          let part = String.sub entry pos n in
          Option.map (List.cons part) (parts (pos + n) rest)
  in
  match String.index_opt entry '\n' with
  | None -> None
  | Some eol -> (
      let header = String.split_on_char ' ' (String.sub entry 0 eol) in
      match parts (eol + 1) (List.map int_of_string_opt header) with
      | Some (text :: binaries) -> Some (text, binaries)
      | Some [] | None -> None)

(* [restored binaries linear] is [linear] with each binary's index replaced by
   its bytes, or [None] if an index is out of range or a call runs no reduced
   program. *)
let restored binaries linear =
  let by_index = Array.of_list binaries in
  let nodes = Ops.toposort ~calls:Enter linear in
  let ok =
    Ops.op linear = Op.Linear
    && List.for_all
         (fun u ->
           Ops.op u <> Op.Program || List.compare_length_with (Ops.src u) 4 = 0)
         nodes
  in
  if not ok then None
  else
    let subs =
      List.filter_map
        (fun u ->
          if Ops.op u <> Op.Binary then None
          else
            match binary_index (Ops.arg u) with
            | Some i when i >= 0 && i < Array.length by_index ->
                Some (u, Ops.v Op.Binary ~arg:(Ops.Bytes by_index.(i)))
            | _ -> raise Exit)
        nodes
    in
    match Ops.substitute ~calls:Enter ~pass:Once linear subs with
    | linear -> Some linear
    | exception Exit -> None

(* The devices of the storage and copies of the function [fn]. *)
let devices_of fn =
  List.sort_uniq String.compare
    (List.filter_map
       (fun u ->
         match Ops.op u with
         | Op.Extern | Op.Alloc | Op.Copy -> Ops.device u
         | _ -> None)
       (Ops.toposort ~calls:Enter fn))

(* What each device's renderer tells its schedule of its kernels: the tensor
   cores they take, which decide the products kept in kernels of their own,
   and whether they run their points at once, which decides the values
   computed where they are read; a device without a renderer, as a disk, is
   not listed. *)
let cores ~targets fn =
  List.filter_map
    (fun d ->
      match Device.renderer (targets d) with
      | Ok ren -> Some (d, Heuristic.cores ren)
      | Error _
      | (exception (Invalid_argument _ | Failure _ | Device.Uncomputable _)) ->
          None)
    (devices_of fn)

(* What a target-independent numbering cannot name: each device's renderer,
   target and compiler, which a kernel's program is made for, or [None] if a
   device has no renderer or its compiler keeps no binaries. *)
let device_keys ~targets fn =
  let devices = devices_of fn in
  let one d =
    let t = targets d in
    match Device.renderer t with
    | Error _ -> raise_notrace Exit
    | Ok ren -> (
        match Renderer.Compiler.cachekey ren.compiler with
        | None -> raise_notrace Exit
        | Some c ->
            String.concat " "
              [ d; ren.name; Helpers.Target.key t; c ])
  in
  match List.map one devices with
  | keys -> Some keys
  | exception (Exit | Invalid_argument _ | Failure _ | Device.Uncomputable _) ->
      None

let kept ?beam () =
  Jit.width ?beam () = 0
  && Setting.value Setting.ccache
  && Setting.value Setting.scache >= 2
  && Setting.value Setting.debug = 0
  && not (Setting.value Setting.check_oob)
  && not (Compile.collecting ())

let compile ?beam ?search ~devices ~held_bufs ~inputs sink =
  let targets name = target (devices name) in
  let fn, externs = Schedule.export sink in
  let vars = Schedule.bindings externs in
  let slots = Ops.Tbl.create 64 and held = Ops.Tbl.create 64 in
  List.iteri (fun i u -> Ops.Tbl.replace slots u i) inputs;
  List.iter (fun u -> Ops.Tbl.replace held u ()) held_bufs;
  (* What the schedule takes for the extern of [slot], [x] in [sink]: an input's
     parameter, the extern itself for a held buffer, which the result binds, and
     a variable, unbound where a run binds it. *)
  let taken slot x =
    match Ops.Tbl.find_opt slots x with
    | Some i -> Shape.param_like x i
    | None when Shape.is_variable x ->
        if List.mem_assoc (Ops.expr x) vars then Shape.unbound x else x
    | None when Ops.Tbl.mem held x -> Shape.as_extern x slot
    | None ->
        invalid_arg
          (Format.asprintf
             "%a is neither an input nor a held buffer: storage the program \
              makes is an Alloc (Shape.alloc)"
             Ops.pp x)
  in
  let table = Array.mapi taken externs in
  let make () =
    Schedule.create_linear ~plan:false ~cores:(cores ~targets fn) fn
    |> Schedule.bind_externs table
    |> Jit.jit_lower ?beam ?search ~targets
  in
  let linear =
    match if kept ?beam () then device_keys ~targets fn else None with
    | None -> make ()
    | Some devices -> (
        let n = Schedule.numbered fn in
        let key =
          String.concat "\n"
            ([ source_digest; Jit.source_digest; n.key ]
            @ devices
            @ List.map Ops.key (Array.to_list table)
            @ List.map (fun (k, v) -> k ^ "=" ^ v) (Jit.shaping ?beam ()))
        in
        let read () =
          match Helpers.Diskcache.get ~table:compiled_table key with
          | None | (exception (Failure _ | Sys_error _)) -> None
          | Some entry -> (
              match decode entry with
              | None -> None
              | Some (text, binaries) -> (
                  match restored binaries (Graph.of_string text) with
                  | linear -> Option.map n.restore linear
                  | exception (Failure _ | Invalid_argument _) -> None))
        in
        match read () with
        | Some kept -> kept
        | None ->
            let linear = make () in
            let thin, binaries = reduced linear in
            Helpers.Diskcache.put ~table:compiled_table key
              (encode (Graph.to_string (n.place thin)) binaries);
            linear)
  in
  (Schedule.bind_externs externs linear, vars)
