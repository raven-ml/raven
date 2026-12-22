(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('v, 's, 'd) t = ('v, 's, 'd) Value.t
type ('v, 's) dtype = ('v, 's) Nx_array.Dtype.t

let invalid_argf fmt = Format.kasprintf invalid_arg fmt

let shape = Prim.shape
let dtype = Prim.dtype

module Dtype = Nx_array.Dtype

type float64_elt = Dtype.float64_elt
type float32_elt = Dtype.float32_elt
type float16_elt = Dtype.float16_elt
type bfloat16_elt = Dtype.bfloat16_elt
type float8_e4m3fn_elt = Dtype.float8_e4m3fn_elt
type float8_e5m2_elt = Dtype.float8_e5m2_elt
type float4_e2m1fn_elt = Dtype.float4_e2m1fn_elt
type int64_elt = Dtype.int64_elt
type uint64_elt = Dtype.uint64_elt
type int32_elt = Dtype.int32_elt
type uint32_elt = Dtype.uint32_elt
type int16_signed_elt = Dtype.int16_signed_elt
type int16_unsigned_elt = Dtype.int16_unsigned_elt
type int8_signed_elt = Dtype.int8_signed_elt
type int8_unsigned_elt = Dtype.int8_unsigned_elt
type int4_elt = Dtype.int4_elt
type uint4_elt = Dtype.uint4_elt
type complex64_elt = Dtype.complex64_elt
type complex32_elt = Dtype.complex32_elt
type bool_elt = Dtype.bool_elt
type bit_elt = Dtype.bit_elt

let float64 = Dtype.Float64
let float32 = Dtype.Float32
let float16 = Dtype.Float16
let bfloat16 = Dtype.Bfloat16
let float8_e4m3fn = Dtype.Float8_e4m3fn
let float8_e5m2 = Dtype.Float8_e5m2
let float4_e2m1fn = Dtype.Float4_e2m1fn
let int64 = Dtype.Int64
let uint64 = Dtype.Uint64
let int32 = Dtype.Int32
let uint32 = Dtype.Uint32
let int16 = Dtype.Int16
let uint16 = Dtype.Uint16
let int8 = Dtype.Int8
let uint8 = Dtype.Uint8
let int4 = Dtype.Int4
let uint4 = Dtype.Uint4
let complex128 = Dtype.Complex128
let complex64 = Dtype.Complex64
let bool = Dtype.Bool
let bit = Dtype.Bit

type 'd float64_t = (float, Dtype.float64_elt, 'd) t
type 'd float32_t = (float, Dtype.float32_elt, 'd) t
type 'd float16_t = (float, Dtype.float16_elt, 'd) t
type 'd bfloat16_t = (float, Dtype.bfloat16_elt, 'd) t
type 'd float8_e4m3fn_t = (float, Dtype.float8_e4m3fn_elt, 'd) t
type 'd float8_e5m2_t = (float, Dtype.float8_e5m2_elt, 'd) t
type 'd float4_e2m1fn_t = (float, Dtype.float4_e2m1fn_elt, 'd) t
type 'd int64_t = (int64, Dtype.int64_elt, 'd) t
type 'd uint64_t = (int64, Dtype.uint64_elt, 'd) t
type 'd int32_t = (int32, Dtype.int32_elt, 'd) t
type 'd uint32_t = (int32, Dtype.uint32_elt, 'd) t
type 'd int16_t = (int, Dtype.int16_signed_elt, 'd) t
type 'd uint16_t = (int, Dtype.int16_unsigned_elt, 'd) t
type 'd int8_t = (int, Dtype.int8_signed_elt, 'd) t
type 'd uint8_t = (int, Dtype.int8_unsigned_elt, 'd) t
type 'd int4_t = (int, Dtype.int4_elt, 'd) t
type 'd uint4_t = (int, Dtype.uint4_elt, 'd) t
type 'd complex128_t = (Complex.t, Dtype.complex64_elt, 'd) t
type 'd complex64_t = (Complex.t, Dtype.complex32_elt, 'd) t
type 'd bool_t = (bool, Dtype.bool_elt, 'd) t
type 'd bit_t = (bool, Dtype.bit_elt, 'd) t
type host = Devices.host

(* The public [Devices] extends the private one, which the rest of this file
   keeps using by that name; nx.mli exposes its [t], [to_list] and
   [has_kernels] alone. *)
module Devices = struct
  include Devices

  let to_list s = List.init (count s) (rig (on s))
  let has_kernels s = Option.is_some (kernels s)
end

module Mesh = struct
  type 'd t = 'd Devices.mesh

  let v s axes = Devices.mesh_v ~by:"Nx.Mesh.v" s axes
end

module Placement = struct
  type 'd t = 'd Devices.placement

  let on = Devices.on

  let device s d =
    match Devices.position s d with
    | Some k -> Devices.one s k
    | None ->
        invalid_argf "Nx.Placement.device: %s is not a device of %a"
          (Rig.name d) Devices.pp s

  let split ~axis s = Devices.split ~by:"Nx.Placement.split" ~axis s
  let mesh m cuts = Devices.mesh ~by:"Nx.Placement.mesh" m cuts

  let partial m sums cuts =
    Devices.mesh ~by:"Nx.Placement.partial" ~sums m cuts

  let closed = Devices.closed
  let devices = Devices.set
  let equal = Devices.equal

  (* nx.mli keeps a placement's brand abstract, and every placement of brand
     ['d] is over the set minted at ['d]. Inside nx, ['d t] is [place] at
     every ['d] and ties nothing, so the annotations name the brands. *)
  let same (type d e) (p : d t) (q : e t) : (d, e) Type.eq option =
    Devices.same (Devices.set p : d Devices.t) (Devices.set q : e Devices.t)

  let uncut ?axis p =
    (match axis with
    | Some axis -> Devices.check_axis "Nx.Placement.uncut" axis
    | None -> ());
    Devices.uncut ?axis p

  let cut_axes p = List.map fst (Devices.cuts p)
  let pp = Devices.pp_placement

  let with_leading_axis p =
    let behind a _ =
      Devices.check_axis "Nx.Placement.with_leading_axis" (a + 1);
      Some (a + 1)
    in
    Devices.filter_map behind p

  let without_leading_axis p =
    Devices.filter_map (fun a _ -> if a = 0 then None else Some (a - 1)) p

  let leading_axis p =
    Devices.filter_map (fun a _ -> if a = 0 then Some 0 else None) p
end

module type Devices = sig
  type d

  val v : d Devices.t
  val on : d Placement.t
  val split : axis:int -> d Placement.t
end

(* [split] applies [Devices.split] to the set alone, as [devices]'s below. *)
module Host_set = struct
  type d = host

  let v = Devices.host
  let on = Devices.on v
  let split = Devices.split ~by:"Nx.Placement.split" v
end

(* [split] applies [Devices.split] to the set alone: a function written here
   would hold this module's values, and through them every set it knows, so that
   a reader of the set's module by its representation, as a notebook's runner,
   would reach them. *)
let devices ?kernels ds : (module Devices) =
  let v = Devices.mint ~by:"Nx.devices" ?kernels ds in
  (module struct
    type d

    let v = v
    let on = Devices.on v
    let split = Devices.split ~by:"Nx.Placement.split" v
  end)

let place p x = Eval.place ~by:"Nx.place" p x
let placement = Prim.placement

module Rng = Rng

(* Constants and arithmetic *)

module D = Nx_array.Dtype
module P = Nx_kernel.Prog

let pp_shape = Prim.pp_shape

(* A float in a message as Dtype prints it: printf's %g writes the C
   library's exponent, of three digits on Windows. *)
let pp_float = D.pp_value D.Float64

(* [v] as an expression of [dt], naming [by] where [dt] does not hold it. *)
let const ~by dt v =
  Prim.check_value ~by dt v;
  P.E.const dt v

(* The C-order layout of shape [s], naming [by] where no layout has [s]. *)
let contiguous ~by s =
  let s = Iarray.of_array s in
  Prim.check_shape ~by s;
  Nx_array.Layout.contiguous s

module E = P.E

(* The value of [dt] and [shape] at [p] whose element at each index is [out],
   an expression of no operand, reading the index through [Coord]: one map of
   no loads, each device of [p] computing its window. *)
let leaf (type v s) ~by p (dt : (v, s) D.t) shape (out : (v, s) E.t) =
  let layout = contiguous ~by shape in
  let prog = P.of_exprs ~ins:[||] [| E.any out |] in
  let x, () =
    Eval.eval ~by
      (Value.Map
         { layout; prog; outs = Value.[ dt ]; loads = [||]; at = Some p })
  in
  x

let fill ~by p dt shape v = leaf ~by p dt shape (const ~by dt v)

let zeros dt shape = fill ~by:"Nx.zeros" Host_set.on dt shape (D.zero dt)
let ones dt shape = fill ~by:"Nx.ones" Host_set.on dt shape (D.one dt)
let full dt shape v = fill ~by:"Nx.full" Host_set.on dt shape v
let scalar dt v = fill ~by:"Nx.scalar" Host_set.on dt [||] v
let zeros_at p dt shape = fill ~by:"Nx.zeros_at" p dt shape (D.zero dt)
let ones_at p dt shape = fill ~by:"Nx.ones_at" p dt shape (D.one dt)
let full_at p dt shape v = fill ~by:"Nx.full_at" p dt shape v

(* A 0-d value has no axis to cut: at a cut [p] it is whole on each of [p]'s
   devices. *)
let scalar_at p dt v =
  fill ~by:"Nx.scalar_at" (Devices.closed (Devices.uncut p)) dt [||] v

(* [v] in [x]'s dtype and shape, where [x] lies. *)
let like ~by x v = fill ~by (placement x) (dtype x) (shape x) v
let full_like x v = like ~by:"Nx.full_like" x v
let zeros_like x = like ~by:"Nx.zeros_like" x (D.zero (dtype x))
let ones_like x = like ~by:"Nx.ones_like" x (D.one (dtype x))

(* Where [x] lies, whole on each of its devices. *)
let beside x = Devices.closed (Devices.uncut (placement x))

(* The 0-d [v] of [dt] beside [x]. *)
let scalar_beside ~by x dt v = fill ~by (beside x) dt [||] v

let scalar_like x v = scalar_beside ~by:"Nx.scalar_like" x (dtype x) v

(* Leaves *)

let i64 n = E.const D.Int64 (Int64.of_int n)

(* The least and greatest [int] [dt] holds, for the dtypes an [int] can leave:
   the integers narrower than 64 bits, uint64 below zero, and booleans. *)
let int_bounds (type v s) (dt : (v, s) D.t) =
  match dt with
  | D.Int32 -> Some (Int32.to_int Int32.min_int, Int32.to_int Int32.max_int)
  | D.Uint32 -> Some (0, (1 lsl 32) - 1)
  | D.Uint64 -> Some (0, max_int)
  | D.Bool | D.Bit -> Some (0, 1)
  | D.Int16 -> Some (D.min_value dt, D.max_value dt)
  | D.Uint16 -> Some (D.min_value dt, D.max_value dt)
  | D.Int8 -> Some (D.min_value dt, D.max_value dt)
  | D.Uint8 -> Some (D.min_value dt, D.max_value dt)
  | D.Int4 -> Some (D.min_value dt, D.max_value dt)
  | D.Uint4 -> Some (D.min_value dt, D.max_value dt)
  | D.Int64 | D.Float64 | D.Float32 | D.Float16 | D.Bfloat16 | D.Float8_e4m3fn
  | D.Float8_e5m2 | D.Float4_e2m1fn | D.Complex128 | D.Complex64 ->
      None

let arange_by ~by p dt start stop step =
  if step = 0 then invalid_argf "%s: step 0" by;
  let n =
    if (step > 0 && stop <= start) || (step < 0 && stop >= start) then 0
    else
      (* [stop - start] exceeds [max_int] across a range wider than it, so
         the count, [⌈|stop - start| / |step|⌉], is taken at int64, where
         every difference of two ints fits. *)
      let span =
        Int64.abs (Int64.sub (Int64.of_int stop) (Int64.of_int start))
      in
      let count =
        Int64.succ
          (Int64.div (Int64.pred span) (Int64.abs (Int64.of_int step)))
      in
      if Int64.compare count (Int64.of_int max_int) > 0 then
        invalid_argf "%s: [%d, %d) holds more than %d values" by start stop
          max_int;
      Int64.to_int count
  in
  (if n > 0 then
     match int_bounds dt with
     | None -> ()
     | Some (lo, hi) ->
         let last = start + ((n - 1) * step) in
         List.iter
           (fun v ->
             if v < lo || v > hi then
               invalid_argf "%s: %d is outside %s's range [%d, %d]" by v
                 (D.name dt) lo hi)
           [ start; last ]);
  leaf ~by p dt [| n |] E.(cast dt ((coord 0 * i64 step) + i64 start))

let arange dt start stop step =
  arange_by ~by:"Nx.arange" Host_set.on dt start stop step

let arange_at p dt start stop step =
  arange_by ~by:"Nx.arange_at" p dt start stop step

(* [start + i step] for the index [i], by one fused multiply-add at float64. *)
let ramp ~start ~step =
  let f64 = E.const D.Float64 in
  E.(fma (cast D.Float64 (coord 0)) (f64 step) (f64 start))

let arange_f_by ~by p dt start stop step =
  if step = 0. then invalid_argf "%s: step 0" by;
  let length = Float.ceil ((stop -. start) /. step) in
  if (not (Float.is_finite length)) || length >= Float.of_int max_int then
    invalid_argf "%s: [%a, %a) by %a has no finite length" by pp_float start
      pp_float stop pp_float step;
  let n = if length > 0. then Float.to_int length else 0 in
  leaf ~by p dt [| n |] (E.cast dt (ramp ~start ~step))

let arange_f dt start stop step =
  arange_f_by ~by:"Nx.arange_f" Host_set.on dt start stop step

let arange_f_at p dt start stop step =
  arange_f_by ~by:"Nx.arange_f_at" p dt start stop step

(* [n] values from [start] to [stop] at float64: [start] itself first and [stop]
   itself last with [endpoint], so the ends are exact, a [-0.] start included.
   Where [stop - start] overflows between finite ends, the ramp runs at half
   scale and doubles: halving and doubling are exact there, so its bits are
   those of the ramp with an unbounded exponent. *)
let spaced ~by ~endpoint start stop n =
  if n < 0 then invalid_argf "%s: %d values" by n;
  let div = Float.of_int (if endpoint then n - 1 else n) in
  let f64 = E.const D.Float64 in
  let v =
    if div = 0. then f64 start
    else if
      Float.is_finite (stop -. start)
      || not (Float.is_finite start && Float.is_finite stop)
    then ramp ~start ~step:((stop -. start) /. div)
    else
      let half = start /. 2.
      and step = ((stop /. 2.) -. (start /. 2.)) /. div in
      E.(f64 2. * ramp ~start:half ~step)
  in
  let v = E.(where (coord 0 = i64 0) (f64 start) v) in
  if not (endpoint && n >= 2) then v
  else
    let final = i64 (n - 1) in
    E.(where (coord 0 = final) (const D.Float64 stop) v)

let linspace_by ~by p dt ~endpoint start stop n =
  let v = spaced ~by ~endpoint start stop n in
  leaf ~by p dt [| Stdlib.max n 0 |] (E.cast dt v)

let linspace dt ?(endpoint = true) start stop n =
  linspace_by ~by:"Nx.linspace" Host_set.on dt ~endpoint start stop n

let linspace_at p dt ?(endpoint = true) start stop n =
  linspace_by ~by:"Nx.linspace_at" p dt ~endpoint start stop n

let logspace_by ~by p dt ~endpoint ~base start stop n =
  let e = spaced ~by ~endpoint start stop n in
  leaf ~by p dt [| Stdlib.max n 0 |] E.(cast dt (const D.Float64 base ** e))

let logspace dt ?(endpoint = true) ?(base = 10.) start stop n =
  logspace_by ~by:"Nx.logspace" Host_set.on dt ~endpoint ~base start stop n

let logspace_at p dt ?(endpoint = true) ?(base = 10.) start stop n =
  logspace_by ~by:"Nx.logspace_at" p dt ~endpoint ~base start stop n

(* [start (stop / start)^e] for [e] spaced from [0] to [1], or, where the
   ratio leaves float64's normal range, [e^(log start + e (log stop - log
   start))]; [start] and [stop] are set at their ends, so these are exact. *)
let geomspace_by ~by p dt ~endpoint start stop n =
  let usable x = x > 0. && Float.is_finite x in
  if not (usable start && usable stop) then
    invalid_argf "%s: %a and %a are not both positive and finite" by pp_float
      start pp_float stop;
  let e = spaced ~by ~endpoint 0. 1. n in
  let f64 = E.const D.Float64 in
  let ratio = stop /. start in
  let v =
    if Float.is_finite ratio && ratio >= Float.min_float then
      E.(f64 start * (f64 ratio ** e))
    else
      (* The logarithms are nx's kinds', so the bits match on every host. *)
      let lo = E.log (f64 start) in
      E.(exp (fma e (log (f64 stop) - lo) lo))
  in
  let v = E.(where (coord 0 = i64 0) (f64 start) v) in
  let last = i64 (n - 1) in
  let v =
    if endpoint && n >= 2 then E.(where (coord 0 = last) (f64 stop) v) else v
  in
  leaf ~by p dt [| Stdlib.max n 0 |] (E.cast dt v)

let geomspace dt ?(endpoint = true) start stop n =
  geomspace_by ~by:"Nx.geomspace" Host_set.on dt ~endpoint start stop n

let geomspace_at p dt ?(endpoint = true) start stop n =
  geomspace_by ~by:"Nx.geomspace_at" p dt ~endpoint start stop n

(* Data in and out *)

type 'd packed = 'd Ptree.packed = P : ('v, 's, 'd) t -> 'd packed

let unpack (type v s d) (dt : (v, s) D.t) (P x : d packed) : (v, s, d) t =
  match D.equal_witness (dtype x) dt with
  | Some Type.Equal -> x
  | None ->
      invalid_argf "Nx.unpack: a value of %s, not %s" (D.name (dtype x))
        (D.name dt)

(* The host value over [a], an array nx made: the value's alone, so a donation
   may write into it. *)
let owned a : (_, _, host) t =
  Value.Array { at = Devices.one Host_set.v 0; a; dead = None }

(* The host value of [dt] and shape [s] holding [vs], naming [by] where
   {!create} refuses them. Only an integer narrower than 32 bits can lie outside
   its dtype: its OCaml value is an [int]. *)
let of_values (type v s) ~by (dt : (v, s) D.t) s (vs : v array) =
  let n = Nx_array.Layout.numel (contiguous ~by s) in
  if Array.length vs <> n then
    invalid_argf "%s: %d values for shape %a" by (Array.length vs) pp_shape s;
  (match D.kind dt with
  | Signed | Unsigned when D.bits dt < 32 ->
      Array.iter (fun v -> Prim.check_value ~by dt v) vs
  | _ -> ());
  owned (Nx_array.of_array dt (Iarray.of_array s) vs)

let create dt shape vs = of_values ~by:"Nx.create" dt shape vs

let init dt shape f =
  let by = "Nx.init" in
  let n = Nx_array.Layout.numel (contiguous ~by shape) in
  (* [i] moved to the next index in C order: the last axis runs fastest. *)
  let next i =
    let a = ref (Array.length shape - 1) in
    while !a >= 0 && i.(!a) = shape.(!a) - 1 do
      i.(!a) <- 0;
      decr a
    done;
    if !a >= 0 then i.(!a) <- i.(!a) + 1
  in
  let i = Array.make (Array.length shape) 0 in
  let at _ =
    let v = f (Array.copy i) in
    next i;
    v
  in
  of_values ~by dt shape (Array.init n at)

let of_bigarray (type v s) (b : (v, s, Bigarray.c_layout) Bigarray.Genarray.t)
    =
  let k : (v, s) Bigarray.kind = Bigarray.Genarray.kind b in
  match D.of_bigarray_kind k with
  | Some dt -> owned (Nx_array.copy (Nx_array.of_bigarray dt b))
  | None ->
      invalid_argf "Nx.of_bigarray: no dtype stores Bigarray's %s kind"
        (match k with
        | Bigarray.Char -> "char"
        | Bigarray.Int -> "int"
        | _ -> "nativeint")

(* [x] as a live value that holds elements, for the read [by]. A read is not an
   operation: no interpretation receives it. *)
let readable (type v s d) ~by (x : (v, s, d) t) : (v, s, d) t =
  Prim.alive ~by x;
  match Donate.live x with
  | Value.Traced _ as x -> Prim.refuse ~by x Elements
  | (Value.Array _ | Value.Shards _ | Value.Handle _) as x -> x

let sync x =
  let by = "Nx.sync" in
  Check.wait ~by (readable ~by x)

let wait_checks = Check.wait_all

(* A read in two steps: [read_copy] submits the copy, before any wait
   ({!Check.raise_oldest} says why), and [read_wait] waits for it and raises the
   oldest failed check. The array may be [x]'s own, whose work may still run. *)
let read_copy ~by x =
  let live = readable ~by x in
  (live, Exec.on_host ~by live)

let read_wait (live, a) =
  Rig.Buffer.wait (Nx_array.buffer a) Read;
  Check.raise_oldest live

let read ~by x =
  let ((_, a) as r) = read_copy ~by x in
  read_wait r;
  a

module Repr = struct
  let of_array s a = Repr.of_array ~by:"Nx.Repr.of_array" s a

  let unsafe_of_array s a =
    Repr.unsafe_of_array ~by:"Nx.Repr.unsafe_of_array" s a
  let array = Repr.array
  let of_shards p arrays = Repr.of_shards ~by:"Nx.Repr.of_shards" p arrays

  let unsafe_of_shards p arrays =
    Repr.unsafe_of_shards ~by:"Nx.Repr.unsafe_of_shards" p arrays
  let shards = Repr.shards
  let layouts = Repr.layouts

  (* A read's array: [Exec.on_host] shares no memory, so the value's next
     donation may still write into it once [f] returns. Until then the door's
     read claim holds the memory, so a donation meanwhile computes into fresh
     memory, and [x] stays reachable, so its memory is not collected under
     [f]. The claim refuses only memory a donation of [x] on another domain
     took since the read, so its refusal is [x]'s death and names [by]. *)
  let read ~by x f =
    let a = read ~by x and r = ref None in
    match
      Nx_array.door ~written:[||]
        ~read:[| Nx_array.Any a |]
        (fun a -> r := Some (f a))
        a
    with
    | Nx_array.Done ->
        ignore (Sys.opaque_identity x);
        Option.get !r
    | refusal -> Nx_array.refused by refusal [ Nx_array.Any a ]
end

let to_array x = Nx_array.to_array (read ~by:"Nx.to_array" x)

(* A fresh host copy of [x]'s elements, given up to a bigarray of [k], which
   [x]'s type fixes: the bytes stay rig's host memory, which paces the
   collector by the program's memory. *)
let to_bigarray k x =
  let by = "Nx.to_bigarray" in
  let r = Prim.rank x in
  if r > 16 then invalid_argf "%s: rank %d, above Bigarray's 16" by r;
  let a = Nx_array.copy (read ~by x) in
  let flat = Rig.Buffer.export (Nx_array.buffer a) k in
  let g = Bigarray.genarray_of_array1 flat in
  if r = 1 then g
  else
    let s = Nx_array.Layout.shape (Nx_array.layout a) in
    Bigarray.reshape g (Iarray.to_array s)

(* Fills [index] from axis [a] on with the positions [ps], each counted from
   the end of its axis of [s] where negative. Raises as {!item} states. *)
let rec item_index by s index a = function
  | [] -> ()
  | p :: ps ->
      let d = s.(a) in
      let q = if p < 0 then p + d else p in
      if q < 0 || q >= d then
        invalid_argf "%s: position %d is outside axis %d of extent %d" by p a d;
      index.(a) <- q;
      item_index by s index (a + 1) ps

(* The window of the one element at [index]. *)
let element_window index =
  Array.map (fun q -> { Nx_array.Move.start = q; count = 1; step = 1 }) index

let item i x =
  let by = "Nx.item" in
  let s = shape x in
  let r = Array.length s in
  if List.length i <> r then
    invalid_argf "%s: index %a for %d axes (%s %a)" by pp_shape
      (Array.of_list i) r (D.name (dtype x)) pp_shape s;
  let index = Array.make r 0 in
  item_index by s index 0 i;
  (* A donated value raises before its twin is read. *)
  Prim.alive ~by x;
  let x = readable ~by (Eval.read_through x) in
  (* A sum's element is its terms' sum: the sum closes where it lies, as a read
     closes it, and the element is read from the closed value. The close is part
     of the read, so no interpretation receives it. *)
  let closed =
    let p = Prim.placement x in
    if Devices.partial p then Eval.run ~by (Value.Place (Devices.closed p, x))
    else x
  in
  let e =
    match closed with
    | Value.Array { a; _ } when Rig.reaches Rig.host (Nx_array.device a) ->
        Nx_array.get a (Iarray.of_array index)
    | closed ->
        (* The element from the first device whose window holds it: a read moves
           what it reads, and a value cut over devices holds the element on some
           of them alone. *)
        let p = Prim.placement closed in
        let holds j =
          let w = Devices.window p s j in
          Array.for_all2
            (fun (r : Nx_array.Move.range) i ->
              i >= r.start && i < r.start + r.count)
            w index
        in
        let j = List.find holds (List.init (Devices.size p) Fun.id) in
        let w = element_window index in
        let v = Partition.read Exec.eager closed (Devices.nth p j) w in
        Nx_array.get (Exec.on_host ~by v) (Iarray.init r (fun _ -> 0))
  in
  (* After the copy, as [read] does. *)
  Check.raise_oldest x;
  e

let same_shape = Prim.same_shape

(* Raises if one of [xs] is dead: the operands of a function of several
   operations, checked before any runs, so that the call raises naming the
   dead one before it computes. *)
let alive_all ~by xs = List.iter (fun (Value.Any x) -> Prim.alive ~by x) xs

(* A call that broadcasts its operands, then reads the broadcasts in one
   operation whose result is of [dt], which consumes the handles the broadcasts
   passed on. Under {!Eval.numbered} a refusal states an operand's placement and
   remedy in its own axes. Operands whole at one placement, which nothing
   refuses, call [spread2] at once, so that they allocate no closure. *)
let spread2 ~by s k dt a b =
  Eval.apply2 ~by k dt (Eval.broadcast ~by s a) (Eval.broadcast ~by s b)

let whole_together a b =
  let p = Prim.placement a in
  Eval.whole_at p a && Eval.whole_at p b

let broadcast2 ~by k dt a b =
  if same_shape a b then Eval.apply2 ~by k dt a b
  else
    let s = Prim.broadcast_shape ~by (shape a) (shape b) in
    if whole_together a b then spread2 ~by s k dt a b
    else Eval.numbered ~by [ Any a; Any b ] @@ fun () -> spread2 ~by s k dt a b

let binary ~by k a b = broadcast2 ~by k (dtype a) a b

let add a b = binary ~by:"Nx.add" (Binary Add) a b
let sub a b = binary ~by:"Nx.sub" (Binary Sub) a b
let mul_by ~by a b = binary ~by (Binary Mul) a b
let mul a b = mul_by ~by:"Nx.mul" a b

(* Integers divide by [Idiv]; floats and complex numbers by [Fdiv], whose
   refusal names booleans. *)
let quotient (type v s) (dt : (v, s) D.t) : P.binary =
  match D.kind dt with D.Signed | D.Unsigned -> Idiv | _ -> Fdiv

let div a b = binary ~by:"Nx.div" (Binary (quotient (dtype a))) a b

let mod_ a b = binary ~by:"Nx.mod_" (Binary Mod) a b
let pow a b = binary ~by:"Nx.pow" (Binary Pow) a b
let atan2 a b = binary ~by:"Nx.atan2" (Binary Atan2) a b
let maximum a b = binary ~by:"Nx.maximum" (Binary Maximum) a b
let minimum a b = binary ~by:"Nx.minimum" (Binary Minimum) a b
let bitwise_and a b = binary ~by:"Nx.bitwise_and" (Binary And) a b
let bitwise_or a b = binary ~by:"Nx.bitwise_or" (Binary Or) a b
let bitwise_xor a b = binary ~by:"Nx.bitwise_xor" (Binary Xor) a b

let comparison ~by k a b = broadcast2 ~by k D.Bool a b

let equal a b = comparison ~by:"Nx.equal" (Compare Equal) a b
let not_equal a b = comparison ~by:"Nx.not_equal" (Compare Not_equal) a b
let less a b = comparison ~by:"Nx.less" (Compare Less) a b
let less_equal a b = comparison ~by:"Nx.less_equal" (Compare Less_equal) a b
(* [a > b] as [b < a]: the operation reads the operands swapped, and a refusal
   numbers them as the caller gave them. *)
let swapped ~by k a b =
  if whole_together a b then comparison ~by k b a
  else Eval.numbered ~by [ Any a; Any b ] @@ fun () -> comparison ~by k b a

let greater a b = swapped ~by:"Nx.greater" (Compare Less) a b
let greater_equal a b = swapped ~by:"Nx.greater_equal" (Compare Less_equal) a b

(* Scalar forms: the literal [c], of [x]'s dtype, written into the program of
   one map over [x], as [full] writes its value, read second or, [swapped],
   first ({!Eval.literal}). *)

let scalar_binary ~by k x c = Eval.literal ~by ~swapped:false k (dtype x) x c
let add_s x c = scalar_binary ~by:"Nx.add_s" (Binary Add) x c
let sub_s x c = scalar_binary ~by:"Nx.sub_s" (Binary Sub) x c
let mul_s x c = scalar_binary ~by:"Nx.mul_s" (Binary Mul) x c
let div_s x c = scalar_binary ~by:"Nx.div_s" (Binary (quotient (dtype x))) x c
let pow_s x c = scalar_binary ~by:"Nx.pow_s" (Binary Pow) x c
let mod_s x c = scalar_binary ~by:"Nx.mod_s" (Binary Mod) x c
let maximum_s x c = scalar_binary ~by:"Nx.maximum_s" (Binary Maximum) x c
let minimum_s x c = scalar_binary ~by:"Nx.minimum_s" (Binary Minimum) x c

let reversed ~by k c x = Eval.literal ~by ~swapped:true k (dtype x) x c
let rsub_s c x = reversed ~by:"Nx.rsub_s" (Binary Sub) c x
let rdiv_s c x = reversed ~by:"Nx.rdiv_s" (Binary (quotient (dtype x))) c x
let rpow_s c x = reversed ~by:"Nx.rpow_s" (Binary Pow) c x

let compared ~by k x c = Eval.literal ~by ~swapped:false k D.Bool x c
let compared_by ~by k c x = Eval.literal ~by ~swapped:true k D.Bool x c
let equal_s x c = compared ~by:"Nx.equal_s" (Compare Equal) x c
let not_equal_s x c = compared ~by:"Nx.not_equal_s" (Compare Not_equal) x c
let less_s x c = compared ~by:"Nx.less_s" (Compare Less) x c
let less_equal_s x c = compared ~by:"Nx.less_equal_s" (Compare Less_equal) x c
let greater_s x c = compared_by ~by:"Nx.greater_s" (Compare Less) c x

let greater_equal_s x c =
  compared_by ~by:"Nx.greater_equal_s" (Compare Less_equal) c x

let spread3 ~by s k c x y =
  Eval.apply3 ~by k (Eval.broadcast ~by s c) (Eval.broadcast ~by s x)
    (Eval.broadcast ~by s y)

let ternary ~by k c x y =
  if same_shape c x && same_shape x y then Eval.apply3 ~by k c x y
  else
    let s =
      Prim.broadcast_shape ~by
        (Prim.broadcast_shape ~by (shape c) (shape x))
        (shape y)
    in
    if whole_together c x && whole_together x y then spread3 ~by s k c x y
    else
      Eval.numbered ~by [ Any c; Any x; Any y ] @@ fun () ->
      spread3 ~by s k c x y

let where c x y = ternary ~by:"Nx.where" Where c x y
let fma a b c = ternary ~by:"Nx.fma" Fma a b c
let unary ~by k x = Eval.apply1 ~by (Unary k) (dtype x) x
let neg x = unary ~by:"Nx.neg" Neg x
let recip x = unary ~by:"Nx.recip" Recip x

(* The modulus of a complex number is [magnitude], of its real dtype. *)
let abs (type v s d) (x : (v, s, d) t) : (v, s, d) t =
  match D.kind (dtype x) with
  | D.Complex ->
      invalid_argf
        "Nx.abs: %s is not a float or integer dtype; the modulus is \
         Nx.magnitude"
        (D.name (dtype x))
  | _ -> unary ~by:"Nx.abs" Abs x

let sign x = unary ~by:"Nx.sign" Sign x
let sqrt x = unary ~by:"Nx.sqrt" Sqrt x
let exp x = unary ~by:"Nx.exp" Exp x
let exp2 x = unary ~by:"Nx.exp2" Exp2 x
let expm1 x = unary ~by:"Nx.expm1" Expm1 x
let log x = unary ~by:"Nx.log" Log x
let log2 x = unary ~by:"Nx.log2" Log2 x
let log1p x = unary ~by:"Nx.log1p" Log1p x
let sin x = unary ~by:"Nx.sin" Sin x
let cos x = unary ~by:"Nx.cos" Cos x
let tan x = unary ~by:"Nx.tan" Tan x
let asin x = unary ~by:"Nx.asin" Asin x
let acos x = unary ~by:"Nx.acos" Acos x
let atan x = unary ~by:"Nx.atan" Atan x
let sinh x = unary ~by:"Nx.sinh" Sinh x
let cosh x = unary ~by:"Nx.cosh" Cosh x
let tanh x = unary ~by:"Nx.tanh" Tanh x
let erf x = unary ~by:"Nx.erf" Erf x
let floor x = unary ~by:"Nx.floor" Floor x
let ceil x = unary ~by:"Nx.ceil" Ceil x
let round x = unary ~by:"Nx.round" Round x
let trunc x = unary ~by:"Nx.trunc" Trunc x

let cast_by (type v s w r d) ~by (dt : (w, r) D.t) (x : (v, s, d) t) :
    (w, r, d) t =
  match D.equal_witness (dtype x) dt with
  | Some Type.Equal ->
      Prim.alive ~by x;
      x
  | None -> (
      match Eval.recast ~by dt x with
      | Some y -> y
      | None -> Eval.apply1 ~by Cast dt x)

let cast dt x = cast_by ~by:"Nx.cast" dt x

let bitcast (type v s w r d) (dt : (w, r) D.t) (x : (v, s, d) t) : (w, r, d) t =
  match D.equal_witness (dtype x) dt with
  | Some Type.Equal ->
      Prim.alive ~by:"Nx.bitcast" x;
      x
  | None -> Eval.bitcast ~by:"Nx.bitcast" dt x

let copy_by ~by x = Eval.eval ~by (Value.Copy x)

(* A value of a representation that walks is its walk copying each part. *)
let copy x =
  let by = "Nx.copy" in
  match Eval.recopy ~by x with Some y -> y | None -> copy_by ~by x

let donate x = Donate.donate ~by:"Nx.donate" x

(* Shapes, broadcasting and movements *)

let ndim = Prim.rank

let extent x first last =
  let n = ref 1 in
  for a = first to last do
    n := !n * Prim.dim x a
  done;
  !n

let numel x = extent x 0 (ndim x - 1)

(* Axes of one element added or dropped at stated positions, by an axis map, so
   that each kept axis keeps its cut on the axis it becomes. A reshape that adds
   or drops one beside another cannot know which is which, and {!Eval.reshape}
   refuses it. *)
(* Marks in [added] the result's axes [l] of a rank [r], refusing a repeat. *)
let rec mark_added ~by r added = function
  | [] -> ()
  | a :: l ->
      let a' =
        if a >= 0 && a < r then a
        else
          Prim.axis ~by r a (fun ppf -> Format.fprintf ppf "a rank %d result" r)
      in
      if added.(a') then invalid_argf "%s: position %d repeats" by a;
      added.(a') <- true;
      mark_added ~by r added l

let unsqueeze_by ~by ~axes:l x =
  match l with
  | [] ->
      Prim.alive ~by x;
      x
  | l ->
      let r = ndim x + List.length l in
      let added = Array.make r false in
      mark_added ~by r added l;
      (* [x]'s axes fill the positions not added, in order. *)
      let p = Array.make r (-1) and k = ref 0 in
      for i = 0 to r - 1 do
        if not added.(i) then begin
          p.(i) <- !k;
          incr k
        end
      done;
      Eval.mapped ~by (Iarray.of_array p) x

(* [x] without its axes [l], each of one element. *)
let squeeze_by ~by ~axes:l x =
  match l with
  | [] ->
      Prim.alive ~by x;
      x
  | l ->
      let kept =
        List.filter
          (fun i -> not (List.mem i l))
          (List.init (Prim.rank x) Fun.id)
      in
      Eval.mapped ~by (Iarray.of_list kept) x

(* [x]'s elements as one axis, as {!flatten} pairs them: of one element, its
   first axis becomes the result's and the others go. *)
let flat_by ~by x =
  let r = Prim.rank x and n = numel x in
  if n = 1 && r >= 2 then squeeze_by ~by ~axes:(List.init (r - 1) succ) x
  else Eval.reshape ~by [| n |] x

(* [flat_by]'s inverse: [x], of one axis, at shape [s]. *)
let unflat_by ~by s x =
  let r = Array.length s in
  if Prim.has_shape x s then x
  else if Array.fold_left ( * ) 1 s = 1 && r >= 2 then
    unsqueeze_by ~by ~axes:(List.init (r - 1) succ) x
  else Eval.reshape ~by s x

(* {!unflat_by} of [y], a value the caller computed and reads no more: over
   [y]'s memory, unshared ({!Eval.owned}). *)
let unflat_fresh ~by s y =
  if Prim.has_shape y s then y else Eval.owned ~by (unflat_by ~by s) y

(* The value of [dt] and [shape] whose element at each index is [out], an
   expression of no operand reading [shape]'s coordinates, computed beside [x]:
   a map that loads [x] and reads none of it. It is an operation on [x],
   computed by the kernels of [x]'s set where [x] lies, which every
   interpretation receives with [x]. Where [shape] is not [x]'s, [x] is first
   reduced, by a program that reads no element, over each axis whose extent
   [shape] does not have at that index, so that a cut of one closes by partials
   and a cut of any other axis stays in the result. Each such axis that no
   device cuts is sliced to its first element first, a view, so the work grows
   with the result and with a cut reduced axis's windows alone. The map loads
   that reduction broadcast to [shape]. *)
let rec leaf_beside : type v s w r d.
    by:string ->
    (w, r, d) t ->
    (v, s) D.t ->
    int array ->
    (v, s) E.t ->
    (v, s, d) t =
 fun ~by x dt shape out ->
  let (Value.Any y) = load_beside ~by x shape in
  let prog = P.of_exprs ~ins:[| D.Any (dtype y) |] [| E.any out |] in
  let z, () =
    Eval.eval ~by
      (Value.Map
         {
           layout = contiguous ~by shape;
           prog;
           outs = Value.[ dt ];
           loads = [| Plain y |];
           at = None;
         })
  in
  z

(* [x] as a load of [shape] for a map that reads none of it: [x] itself at
   [shape], else [leaf_beside]'s reduction broadcast to [shape]. With
   [~keep] only those of [x]'s axes are kept, where their extents are
   [shape]'s, and every other is reduced, so that no cut reaches the result
   by an extent it shares with [shape] by chance. *)
and load_beside : type w r d.
    by:string -> ?keep:int list -> (w, r, d) t -> int array -> d Value.any =
 fun ~by ?keep x shape ->
  if keep = None && Prim.has_shape x shape then Value.Any x
  else
    let xs = Prim.shape x in
    let r = Array.length xs and n = Array.length shape in
    let named a = match keep with None -> true | Some l -> List.mem a l in
    let kept a = named a && a < n && xs.(a) = shape.(a) in
    let dropped = List.filter (fun a -> not (kept a)) (List.init r Fun.id) in
    let (Value.Any y) =
      if dropped = [] then Value.Any x
      else
        let first a d : Nx_array.Move.range =
          let cut = Devices.tiles (placement x) a > 1 in
          let count = if kept a || cut then d else Stdlib.min 1 d in
          { start = 0; count; step = 1 }
        in
        let ranges = Iarray.of_array (Array.mapi first xs) in
        let x = Eval.move ~by (Slice ranges) x in
        let ins = Iarray.of_list [ D.Any (dtype x) ] in
        let prog = P.of_exprs ~ins [| E.any (E.const D.Int32 0l) |] in
        let y, () =
          Eval.eval ~by
            (Value.Reduce
               {
                 layout = contiguous ~by (Prim.shape x);
                 axes = Iarray.of_list dropped;
                 prog;
                 reductions = Value.[ Monoid (Nx_kernel.Sum, 0, D.Int32) ];
                 loads = [| Plain x |];
                 at = None;
               })
        in
        Value.Any y
    in
    (* [y] holds [x]'s kept axes in order, each at its place in [shape]. *)
    let added =
      List.filter (fun a -> not (a < r && kept a)) (List.init n Fun.id)
    in
    Value.Any (Eval.broadcast ~by shape (unsqueeze_by ~by ~axes:added y))

(* [v] in [dt] and [shape], computed beside [x] ({!leaf_beside}). *)
let fill_beside ~by x dt shape v = leaf_beside ~by x dt shape (const ~by dt v)
let nbytes x = ((numel x * D.bits (dtype x)) + 7) / 8

let pp_value = Prim.pp_value

let pp_ints ppf l = pp_shape ppf (Array.of_list l)

(* An axis in range builds no printer for the message it does not raise. *)
let axis_of_rank ~by x r a =
  if a >= 0 && a < r then a
  else if a < 0 && a >= -r then a + r
  else Prim.axis ~by r a (fun ppf -> pp_value ppf x)

let axis ~by x a = axis_of_rank ~by x (ndim x) a
let dim a x = Prim.dim x (axis ~by:"Nx.dim" x a)

(* Distinct axes of [x], or raises naming the repeated one. *)
let axes ~by x l =
  let seen = Array.make (ndim x) false in
  List.map
    (fun a ->
      let a' = axis ~by x a in
      if seen.(a') then invalid_argf "%s: axis %d of %a repeats" by a pp_value x;
      seen.(a') <- true;
      a')
    l

(* [x] sliced by a caller's array, frozen into the movement. *)
let sliced ~by rs x = Eval.move ~by (Slice (Iarray.of_array rs)) x

(* What an operation along an optional axis reads, and the axis: [x] and its
   axis [a], or [x] flattened and its one axis without [a]. *)
let along ~by a x =
  match a with None -> (flat_by ~by x, 0) | Some a -> (x, axis ~by x a)

(* [a * b] for extents, or raises naming [by] past an [int]. *)
let times ~by x a b =
  if a <> 0 && b > max_int / a then
    invalid_argf "%s: %a would have more elements than an int counts" by
      pp_value x;
  a * b

(* [s] printed, for messages. *)
let pp_s s ppf () = pp_shape ppf (Iarray.to_array s)

let reshape s x =
  let by = "Nx.reshape" in
  let n = numel x and s = Iarray.of_array s in
  let unknown = ref (-1) and known = ref 1 in
  for i = 0 to Iarray.length s - 1 do
    let e = Iarray.get s i in
    if e < -1 then invalid_argf "%s: extent %d in %a" by e (pp_s s) ();
    if e = -1 then begin
      if !unknown >= 0 then
        invalid_argf "%s: %a has two unknown extents" by (pp_s s) ();
      unknown := i
    end
    else known := times ~by x !known e
  done;
  let s =
    if !unknown >= 0 then begin
      let i = !unknown and k = !known in
      if not (k > 0 && n mod k = 0) then
        invalid_argf "%s: %a has %d elements, which %a cannot hold" by pp_value
          x n (pp_s s) ();
      Iarray.mapi (fun j e -> if j = i then n / k else e) s
    end
    else begin
      if !known <> n then
        invalid_argf "%s: %a has %d elements, %a has %d" by pp_value x n
          (pp_s s) () !known;
      s
    end
  in
  Eval.move ~by (Reshape s) x

(* Host loops *)

module Host = struct
  include Host_set

  let read x f =
    let by = "Nx.Host.read" in
    if D.to_bigarray_kind (dtype x) = None then
      invalid_argf "%s: %a has no Bigarray kind" by D.pp (dtype x);
    Repr.read ~by x (fun a -> Nx_array.read (Nx_array.contiguous a) f)

  let wrap (type a e) s (b : (a, e, Bigarray.c_layout) Bigarray.Array1.t) =
    let by = "Nx.Host.wrap" in
    let n = Bigarray.Array1.dim b and s = Iarray.of_array s in
    let count = Iarray.fold_left ( * ) 1 s in
    if Option.is_some (Nx_array.Layout.refusal s) || count <> n then
      invalid_argf "%s: %a is no shape of %d elements" by (pp_s s) () n;
    let k : (a, e) Bigarray.kind = Bigarray.Array1.kind b in
    match D.of_bigarray_kind k with
    | None ->
        invalid_argf "%s: no dtype stores Bigarray's %s kind" by
          (match k with
          | Bigarray.Char -> "char"
          | Bigarray.Int -> "int"
          | _ -> "nativeint")
    | Some dt ->
        let buffer = Rig.Buffer.of_bigarray b in
        if n > 0 && not (Nx_array.aligned dt buffer) then
          invalid_argf "%s: the bigarray's data is not aligned for %a" by D.pp
            dt;
        let l = Nx_array.Layout.contiguous s in
        Repr.of_array v (Nx_array.v dt l buffer)
end

let broadcast_to s x =
  let by = "Nx.broadcast_to" in
  let fits =
    Array.for_all (fun e -> e >= 0) s
    && match Prim.merge (shape x) s with Ok s' -> s' = s | Error _ -> false
  in
  if not fits then
    invalid_argf "%s: %a does not broadcast to %a" by pp_value x pp_shape s;
  Eval.move ~by (Broadcast (Iarray.of_array s)) x

(* The shape [shapes] broadcast to, raising naming the first that does not
   broadcast with those before it, and the axis where it does not. *)
let broadcast_all ~by shapes =
  let pp_list ppf l =
    Format.pp_print_list
      ~pp_sep:(fun ppf () -> Format.pp_print_string ppf ", ")
      pp_shape ppf l
  in
  (* The shapes before [s'], last first: put in order only for a refusal. *)
  let step (s, before) s' =
    if Array.exists (fun e -> e < 0) s' then
      invalid_argf "%s: %a has a negative extent" by pp_shape s';
    match Prim.merge s s' with
    | Ok s -> (s, s' :: before)
    | Error (a, e, e') ->
        (* The axis counted from the end, where every shape aligns. *)
        let a = a - max (Array.length s) (Array.length s') in
        invalid_argf
          "%s: %a does not broadcast with %a: axis %d has %d, neither 1 nor %d"
          by pp_shape s' pp_list (List.rev before) a e' e
  in
  fst (List.fold_left step ([||], []) shapes)

let broadcast_shapes ss = broadcast_all ~by:"Nx.broadcast_shapes" ss

(* Whether the values of [xs] lie whole at one placement, where nothing refuses
   one, so that no name is made. *)
let list_whole = function
  | [] -> true
  | x :: _ as xs -> List.for_all (Eval.whole_at (Prim.placement x)) xs

(* [f ()], the body of [by] over the list [xs], whose values a refusal
   numbers. *)
let list_numbered ~by xs f =
  if list_whole xs then f ()
  else Eval.numbered ~by (List.map (fun x -> Value.Any x) xs) f

(* [f ()], the body of [by] over the list [xs], documented as [[x1; …; xn]]. *)
let list_named ~by xs f =
  if list_whole xs then f ()
  else
    let arg i x = Eval.Arg ("x" ^ string_of_int (i + 1), x) in
    Eval.composite ~by (List.mapi arg xs) f

let broadcast_arrays xs =
  let by = "Nx.broadcast_arrays" in
  let s = broadcast_all ~by (List.map shape xs) in
  list_numbered ~by xs @@ fun () -> List.map (Eval.broadcast ~by s) xs

(* Input [i] along axis [i], but for [`Xy] the first two exchanged. *)
let meshgrid ~indexing xs =
  let by = "Nx.meshgrid" in
  List.iter
    (fun x ->
      if ndim x <> 1 then invalid_argf "%s: %a is not 1-d" by pp_value x)
    xs;
  let n = List.length xs in
  let along i =
    match indexing with
    | `Xy when n >= 2 && i < 2 -> 1 - i
    | `Xy | `Ij -> i
  in
  let lens = Array.of_list (List.map numel xs) in
  let s = Array.make n 0 in
  Array.iteri (fun i d -> s.(along i) <- d) lens;
  list_numbered ~by xs @@ fun () ->
  List.mapi
    (fun i x ->
      let col = Array.init n (fun a -> if a = along i then 0 else -1) in
      Eval.broadcast ~by s (Eval.mapped ~by (Iarray.of_array col) x))
    xs

let squeeze ?axes:l x =
  let by = "Nx.squeeze" in
  let s = shape x in
  let drop =
    match l with
    | None -> Array.map (fun e -> e = 1) s
    | Some l ->
        let drop = Array.make (Array.length s) false in
        List.iter
          (fun a ->
            if s.(a) <> 1 then
              invalid_argf "%s: axis %d of %a has extent %d" by a pp_value x
                s.(a);
            drop.(a) <- true)
          (axes ~by x l);
        drop
  in
  squeeze_by ~by
    ~axes:(List.filter (fun i -> drop.(i)) (List.init (Array.length s) Fun.id))
    x

let unsqueeze ~axes x = unsqueeze_by ~by:"Nx.unsqueeze" ~axes x

(* [y] at the shape [t], each axis [keep.(j)] of [y] that is not [-1] becoming
   axis [j] of [t] and the others regrouping in order ({!Route.stated}). *)
let stated ~by keep t y =
  let moves = Route.stated (shape y) t keep in
  List.fold_left (fun y m -> Eval.move ~by m y) y moves

(* [y] at the shape [t]: its [k] axes from [axis] regrouped into [t]'s, each
   axis before and after them kept. *)
let regrouped ~by axis k t y =
  let r = Array.length t in
  let k' = r - Prim.rank y + k in
  let keep j =
    if j < axis then j else if j < axis + k' then -1 else j - k' + k
  in
  stated ~by (Array.init r keep) t y

let flatten ?(start_dim = 0) ?(end_dim = -1) x =
  let by = "Nx.flatten" in
  (* A 0-d value flattens as the [[1]] it holds, in one movement. *)
  let rank = ndim x in
  let r = Int.max 1 rank in
  let a = axis_of_rank ~by x r start_dim and b = axis_of_rank ~by x r end_dim in
  if a > b then
    invalid_argf "%s: start_dim %d comes after end_dim %d in %a" by start_dim
      end_dim pp_value x;
  let merged = if rank = 0 then 1 else extent x a b in
  let dim i =
    if i < a then Prim.dim x i
    else if i = a then merged
    else Prim.dim x (i + b - a)
  in
  (* A reshape pairs the axes after the merged ones by the product before them.
     That guesses where [x] holds no element, and where an axis of one element
     ends the merged ones and another starts the rest, as merging axes 0 and 1
     of [[2; 1; 1]] does: there the movements state each kept axis. *)
  let tail = b + 1 < rank && Prim.dim x b = 1 && Prim.dim x (b + 1) = 1 in
  (* Merged axes of one element each become the first of them, as a reshape
     pairs them, and the others go by a map. *)
  if b > a && merged = 1 then
    squeeze_by ~by ~axes:(List.init (b - a) (fun i -> a + 1 + i)) x
  else if b > a && (numel x = 0 || tail) then
    regrouped ~by a (b - a + 1) (Array.init (r - (b - a)) dim) x
  else Eval.move ~by (Reshape (Iarray.init (r - (b - a)) dim)) x

let permute ~by p x = Eval.move ~by (Permute (Iarray.of_array p)) x

let transpose ?axes:l x =
  let by = "Nx.transpose" in
  let r = ndim x in
  match l with
  | None -> permute ~by (Array.init r (fun i -> r - 1 - i)) x
  | Some l ->
      if List.length l <> r then
        invalid_argf "%s: axes %a are not a permutation of %a's" by pp_ints l
          pp_value x;
      permute ~by (Array.of_list (axes ~by x l)) x

let moveaxis_by ~by a b x =
  let a = axis ~by x a and b = axis ~by x b in
  let rest = List.filter (( <> ) a) (List.init (ndim x) Fun.id) in
  let p =
    List.filteri (fun i _ -> i < b) rest
    @ (a :: List.filteri (fun i _ -> i >= b) rest)
  in
  permute ~by (Array.of_list p) x

let moveaxis a b x = moveaxis_by ~by:"Nx.moveaxis" a b x

let swapaxes a b x =
  let by = "Nx.swapaxes" in
  let a = axis ~by x a and b = axis ~by x b in
  let p = Array.init (ndim x) Fun.id in
  p.(a) <- b;
  p.(b) <- a;
  permute ~by p x

(* The whole of an axis of extent [d]. *)
let whole d : Nx_array.Move.range = { start = 0; count = d; step = 1 }

(* The region of all of a value of shape [s]. *)
let all_of s = Iarray.init (Array.length s) (fun a -> whole s.(a))

let flip_by ~by ?axes:l x =
  let s = shape x in
  let flipped =
    match l with
    | None -> Array.make (Array.length s) true
    | Some l ->
        let f = Array.make (Array.length s) false in
        List.iter (fun a -> f.(a) <- true) (axes ~by x l);
        f
  in
  let range i d : Nx_array.Move.range =
    if flipped.(i) then { start = max 0 (d - 1); count = d; step = -1 }
    else whole d
  in
  sliced ~by (Array.mapi range s) x

let flip ?axes x = flip_by ~by:"Nx.flip" ?axes x

let sliding_window_by ~by ?axis:(a = -1) ~window ?(step = 1) x =
  let axis = axis ~by x a in
  if window < 1 || step < 1 then
    invalid_argf "%s: window %d and step %d over %a; give at least 1" by window
      step pp_value x;
  Eval.move ~by (Window [| { axis; size = window; step; dilation = 1 } |]) x

let sliding_window ?axis ~window ?step x =
  sliding_window_by ~by:"Nx.sliding_window" ?axis ~window ?step x

(* [x] cut along [a] into runs of [counts] elements, in order: views. *)
let runs ~by a counts x =
  let s = shape x in
  let start = ref 0 in
  List.map
    (fun count ->
      let rs = Array.map whole s in
      rs.(a) <- { start = !start; count; step = 1 };
      start := !start + count;
      sliced ~by rs x)
    counts

let split ~axis:a n x =
  let by = "Nx.split" in
  let x = Donate.read ~by x in
  let a = axis ~by x a in
  if n < 1 then
    invalid_argf "%s: %d runs of %a; give at least 1" by n pp_value x;
  let d = dim a x in
  runs ~by a (List.init n (fun k -> (d / n) + if k < d mod n then 1 else 0)) x

let split_at ~axis:a offsets x =
  let by = "Nx.split_at" in
  let x = Donate.read ~by x in
  let a = axis ~by x a in
  let d = dim a x in
  let place k = Stdlib.max 0 (Stdlib.min d (if k < 0 then k + d else k)) in
  (* The runs' lengths, [before] the last offset given and [at] its place. *)
  let rec counts before at = function
    | [] -> [ d - at ]
    | k :: ks ->
        let p = place k in
        if p < at then
          invalid_argf
            "%s: offset %d cuts at %d, before offset %d at %d, along axis %d \
             of %a"
            by k p before at a pp_value x;
        (p - at) :: counts k p ks
  in
  runs ~by a (counts 0 0 offsets) x

let assemble ~by dtype shape fill pieces =
  let shape = Iarray.of_array shape in
  Eval.eval ~by (Value.Assemble { dtype; shape; fill; pieces })

(* The region of a value of shape [s] that keeps [count] elements from [start]
   along [axis], and the whole of every other axis. *)
let region s axis start count =
  Iarray.init (Array.length s) (fun a ->
      if a <> axis then whole s.(a)
      else { Nx_array.Move.start; count; step = 1 })

let concatenate_by ~by ~axis:a xs =
  match xs with
  | [] -> invalid_argf "%s: no values" by
  | x0 :: _ ->
      let a = axis ~by x0 a in
      let s0 = shape x0 in
      let fits s =
        Array.length s = Array.length s0
        && Array.for_all Fun.id (Array.mapi (fun i e -> i = a || e = s0.(i)) s)
      in
      let total = ref 0 in
      let pieces =
        List.map
          (fun x ->
            let s = shape x in
            if not (fits s) then
              invalid_argf "%s: %a and %a differ off axis %d" by pp_value x0
                pp_value x a;
            let r = region s a !total s.(a) in
            total := !total + s.(a);
            (r, x))
          xs
      in
      let s' = Array.copy s0 in
      s'.(a) <- !total;
      assemble ~by (dtype x0) s' (D.zero (dtype x0)) pieces

let concatenate ~axis xs = concatenate_by ~by:"Nx.concatenate" ~axis xs

(* The argument [name] of a composite where the caller gave [v]. *)
let given name = function Some v -> [ Eval.Arg (name, v) ] | None -> []

let stack ?axis:(a = 0) xs =
  let by = "Nx.stack" in
  match xs with
  | [] -> invalid_argf "%s: no values" by
  | x0 :: _ ->
      let s0 = shape x0 in
      let r = Array.length s0 + 1 in
      let a =
        Prim.axis ~by r a (fun ppf -> Format.fprintf ppf "a rank %d result" r)
      in
      List.iter
        (fun x ->
          if not (same_shape x x0) then
            invalid_argf "%s: %a and %a differ" by pp_value x0 pp_value x)
        xs;
      let unit =
        Array.init r (fun i ->
            if i < a then s0.(i) else if i = a then 1 else s0.(i - 1))
      in
      let s' = Array.copy unit in
      s'.(a) <- List.length xs;
      (* A leading unit axis broadcast, then moved to [a], so that each
         axis keeps its cut: a reshape inserting it at [a] would give the
         cut of a one-element axis there to the unit axis. *)
      let lead = Array.append [| 1 |] s0 in
      let order =
        Array.init r (fun i -> if i < a then i + 1 else if i = a then 0 else i)
      in
      let lift x =
        let y = Eval.broadcast ~by lead x in
        if a = 0 then y else permute ~by order y
      in
      list_numbered ~by xs @@ fun () ->
      let pieces = List.mapi (fun k x -> (region unit a k 1, lift x)) xs in
      assemble ~by (dtype x0) s' (D.zero (dtype x0)) pieces

let pad widths v x =
  let by = "Nx.pad" in
  let s = shape x in
  if Array.length widths <> Array.length s then
    invalid_argf "%s: %d widths for %a" by (Array.length widths) pp_value x;
  Array.iter
    (fun (b, e) ->
      if b < 0 || e < 0 then invalid_argf "%s: a negative width (%d, %d)" by b e)
    widths;
  Array.iteri
    (fun i (b, e) ->
      if b > max_int - s.(i) - e then
        invalid_argf "%s: widths (%d, %d) of axis %d of %a count past an int"
          by b e i pp_value x)
    widths;
  let s' = Array.mapi (fun i d -> fst widths.(i) + d + snd widths.(i)) s in
  let rs =
    Iarray.init (Array.length s) (fun i : Nx_array.Move.range ->
        { start = fst widths.(i); count = s.(i); step = 1 })
  in
  assemble ~by (dtype x) s' v [ (rs, x) ]

(* Extensions *)

type extension =
  [ `Zero
  | `Replicate
  | `Symmetric_whole
  | `Symmetric_half
  | `Antisymmetric_whole
  | `Periodic ]

(* The arithmetic a rule's index fold computes in: [int64] on the host, where
   [extend] places its views, and [int64] arrays, for [extension_index].
   [rem] is truncated, of the dividend's sign. *)
type ('i, 'c) arith = {
  less : 'i -> int64 -> 'c;
  select : 'c -> 'i -> 'i -> 'i;
  rem : 'i -> int64 -> 'i;
  add : 'i -> int64 -> 'i;
  rsub : int64 -> 'i -> 'i;
  fill : 'i -> int64 -> 'i;
}

let host_ints =
  {
    less = (fun i k -> Int64.compare i k < 0);
    select = (fun c a b -> if c then a else b);
    rem = Int64.rem;
    add = Int64.add;
    rsub = Int64.sub;
    fill = (fun _ k -> k);
  }

(* How far past an edge one fold of a signal of [n] samples reaches, a
   rule reading the run beside the edge forward or back: a mirror's period
   is twice it. [`Zero] and [`Replicate] never fold. *)
let fold_length e n =
  match e with
  | `Zero | `Replicate -> max_int
  | `Symmetric_whole | `Antisymmetric_whole -> n - 1
  | `Symmetric_half | `Periodic -> n

(* The rules that read one sample. *)
type copying =
  [ `Zero | `Replicate | `Symmetric_whole | `Symmetric_half | `Periodic ]

(* The sample [e] reads at position [i] of a signal of [n] samples, or [-1]
   where it reads zero: [extension]'s equations, solved for any [i]. [`Zero]
   and [`Replicate] read alike all along each side. The others repeat every
   [t] samples, the fold length [f] for [`Periodic] and [2 f] for the
   mirrors, so [i] reads as [m = i mod t] does, and a mirror reads [m >= n]
   reflected, as [2 f - 1 - m] for [`Symmetric_half] and [2 f - m] for
   [`Symmetric_whole]. One sample reads itself. [n] is positive but under
   [`Zero], and twice any [int] fits in [int64], so no step overflows at any
   [i]. *)
let reads (type i c) (o : (i, c) arith) e n (i : i) : i =
  let f = Int64.of_int (fold_length e n) and n = Int64.of_int n in
  let edges before after =
    o.select (o.less i 0L) (o.fill i before)
      (o.select (o.less i n) i (o.fill i after))
  in
  let modulo t =
    let r = o.rem i t in
    o.select (o.less r 0L) (o.add r t) r
  in
  let mirror t last =
    let m = modulo t in
    o.select (o.less m n) m (o.rsub last m)
  in
  let twice = Int64.mul 2L f in
  match e with
  | `Zero -> edges (-1L) (-1L)
  | `Replicate -> edges 0L (Int64.pred n)
  | `Symmetric_whole when n = 1L -> edges 0L 0L
  | `Symmetric_whole -> mirror twice twice
  | `Symmetric_half -> mirror twice (Int64.pred twice)
  | `Periodic -> modulo f

(* [2 x - v] rounded once, by one fma, broadcast: a complex value's parts
   each alone, as pairs of floats. *)
let opposed (type v s d) ~by (x : (v, s, d) t) (v : (v, s, d) t) : (v, s, d) t =
  let twice_less (type w r) (x : (w, r, d) t) (v : (w, r, d) t) : (w, r, d) t =
    let two = scalar_beside ~by x (dtype x) (D.of_float (dtype x) 2.) in
    ternary ~by Fma two x (unary ~by Neg v)
  in
  match D.kind (dtype x) with
  | D.Complex ->
      let (D.Any_float p) = D.part (dtype x) in
      let pairs y = Eval.bitcast ~by p y in
      Eval.owned ~by
        (Eval.bitcast ~by (dtype x))
        (twice_less (pairs x) (pairs v))
  | _ -> twice_less x v

(* [x] with [lo] samples before it along [a] and [hi] after it, each within one
   fold of [x]: views of [x] and, for [`Antisymmetric_whole], one fma a side,
   assembled into one copy. The fmas read [x] before the copy does. *)
let fold ~by (e : extension) a (lo, hi) x =
  let x = if e = `Antisymmetric_whole then Donate.read ~by x else x in
  let s = shape x in
  let n = s.(a) in
  let part start count = Eval.move ~by (Slice (region s a start count)) x in
  let mirror start count = flip_by ~by ~axes:[ a ] (part start count) in
  let spread k count =
    let s' = Array.copy s in
    s'.(a) <- count;
    Eval.broadcast ~by s' (part k 1)
  in
  (* The [count] samples [r] reads from position [p] on, within one fold:
     one sample spread, or a run of [x] forward or back, told apart by the
     samples it reads at its ends. *)
  let run r p count =
    let at p = Int64.to_int (reads host_ints r n (Int64.of_int p)) in
    let first = at p and last = at (p + count - 1) in
    if first = last then spread first count
    else if first < last then part first count
    else mirror last count
  in
  let runs r = ((fun c -> run r (-c) c), fun c -> run r n c) in
  let sides =
    match e with
    | `Zero -> None
    | (`Replicate | `Symmetric_whole | `Symmetric_half | `Periodic) as r ->
        Some (runs r)
    | `Antisymmetric_whole ->
        let before, after = runs `Symmetric_whole in
        Some
          ( (fun c -> opposed ~by (part 0 1) (before c)),
            fun c -> opposed ~by (part (n - 1) 1) (after c) )
  in
  let s' = Array.copy s in
  s'.(a) <- lo + n + hi;
  let piece start count f =
    if count = 0 then [] else [ (region s' a start count, f count) ]
  in
  let pieces =
    match sides with
    | None -> []
    | Some (before, after) -> piece 0 lo before @ piece (lo + n) hi after
  in
  assemble ~by (dtype x) s' (D.zero (dtype x)) ((region s' a lo n, x) :: pieces)

(* A rule reads past the far end of a signal shorter than [lo] or [hi] by
   reading the extended signal. Each round extends one side by a whole fold,
   so that its end stays where the rule folds, until a last round within one
   fold: [abc] by [`Periodic (7, 0)] is [(4, 0)] of [abc|abc]. The rounds
   start at the same positions whatever the width, so a sample's bits, which
   [`Antisymmetric_whole] rounds once a round, depend on its position alone.
   Where both sides pass a fold, each takes its own rounds: a round on both
   would mirror a signal the other side's width has grown. *)
let rec extended ~by (e : extension) a (lo, hi) x =
  let n = Prim.dim x a in
  let reach = fold_length e n in
  if lo <= reach && hi <= reach then fold ~by e a (lo, hi) x
  else if lo > reach && hi > reach then (
    let x = Donate.read ~by x in
    let before = extended ~by e a (lo, 0) x in
    let after = extended ~by e a (0, hi) x in
    let part y start count =
      Eval.move ~by (Slice (region (shape y) a start count)) y
    in
    let s' = Array.copy (shape x) in
    s'.(a) <- lo + n + hi;
    assemble ~by (dtype x) s'
      (D.zero (dtype x))
      [
        (region s' a 0 lo, part before 0 lo);
        (region s' a lo n, x);
        (region s' a (lo + n) hi, part after n hi);
      ])
  else
    let whole w = if w > reach then reach else 0 in
    let lo' = whole lo and hi' = whole hi in
    extended ~by e a (lo - lo', hi - hi') (fold ~by e a (lo', hi') x)

let extend ?axis:(a = -1) (e : extension) (lo, hi) x =
  let by = "Nx.extend" in
  let a = axis ~by x a in
  let n = Prim.dim x a in
  if lo < 0 || hi < 0 then invalid_argf "%s: a negative width (%d, %d)" by lo hi;
  (* The result's shape, checked before any round allocates. *)
  if lo > max_int - n - hi then
    invalid_argf "%s: widths (%d, %d) of %a count past an int" by lo hi pp_value
      x;
  let s' = Array.copy (shape x) in
  s'.(a) <- lo + n + hi;
  Prim.check_shape ~by (Iarray.of_array s');
  if e = `Antisymmetric_whole && D.is D.Boolean (dtype x) then
    invalid_argf "%s: `Antisymmetric_whole computes on numbers, not %s" by
      (D.name (dtype x));
  (* A complex value's parts are pairs of floats along one more axis. *)
  if
    e = `Antisymmetric_whole
    && D.is D.Complex (dtype x)
    && ndim x = Nx_array.Layout.max_rank
  then
    invalid_argf
      "%s: `Antisymmetric_whole takes a complex value of at most %d axes, not \
       %a"
      by
      (Nx_array.Layout.max_rank - 1)
      pp_value x;
  if n = 0 && e <> `Zero && (lo > 0 || hi > 0) then
    invalid_argf "%s: %a has no sample along axis %d to read" by pp_value x a;
  (* With no sample there is nothing to read, and one sample reads itself. *)
  let e =
    if n = 0 then `Zero else if n = 1 && e <> `Zero then `Replicate else e
  in
  extended ~by e a (lo, hi) x

let extension_index e n p =
  let by = "Nx.extension_index" in
  let p = Donate.read ~by p in
  let e = (e : [< copying ] :> copying) in
  if n < 0 then invalid_argf "%s: a negative length %d" by n;
  if n = 0 && e <> `Zero then
    invalid_argf "%s: a signal of no sample has nothing to read but zeros" by;
  let o =
    {
      less = compared ~by (Compare Less);
      select = ternary ~by Where;
      rem = scalar_binary ~by (Binary Mod);
      add = scalar_binary ~by (Binary Add);
      rsub = reversed ~by (Binary Sub);
      fill = (fun i k -> scalar_beside ~by i D.Int64 k);
    }
  in
  reads o e n p

(* [x] with [lo.(a)] elements [v] before its axis [a] and [hi.(a)] after it, a
   negative width cutting, and [interior.(a)] elements [v] between its
   elements: [x] itself where nothing pads, cuts or spreads; [v] beside [x]
   where an axis keeps none of [x]'s elements; a view where nothing grows; a
   copy otherwise. Along each axis it keeps the elements whose padded
   positions fall in [0, lo + e + hi), [e] the axis spread by its interior,
   which [hi] keeps non-negative. *)
let padded ~by ?interior ~lo ~hi v x =
  let s = shape x in
  let interior =
    match interior with Some i -> i | None -> Array.make (Array.length s) 0
  in
  let none a = Array.for_all (( = ) 0) a in
  if none lo && none hi && none interior then x
  else
    let spread a =
      if s.(a) = 0 then 0 else s.(a) + (interior.(a) * (s.(a) - 1))
    in
    let out = Array.mapi (fun a _ -> lo.(a) + spread a + hi.(a)) s in
    (* The first element axis [a] keeps and their count. *)
    let kept a =
      let st = interior.(a) + 1 and before = -lo.(a) in
      let first = if before <= 0 then 0 else (before + st - 1) / st in
      let room = out.(a) - 1 - lo.(a) in
      let last = if room < 0 then -1 else Stdlib.min (s.(a) - 1) (room / st) in
      (first, Stdlib.max 0 (last - first + 1))
    in
    let ks = Array.mapi (fun a _ -> kept a) s in
    if Array.exists (fun (_, n) -> n = 0) ks then
      fill_beside ~by x (dtype x) out v
    else
      let part a : Nx_array.Move.range =
        { start = fst ks.(a); count = snd ks.(a); step = 1 }
      in
      let piece = sliced ~by (Array.mapi (fun a _ -> part a) s) x in
      let grows a = lo.(a) > 0 || hi.(a) > 0 || interior.(a) > 0 in
      if not (Array.exists grows (Array.mapi (fun a _ -> a) s)) then piece
      else
        let region =
          Iarray.init (Array.length s) (fun a : Nx_array.Move.range ->
              let first, count = ks.(a) and st = interior.(a) + 1 in
              { start = lo.(a) + (first * st); count; step = st })
        in
        assemble ~by (dtype x) out v [ (region, piece) ]

let roll_by ~by ?axis k x =
  let y, a = along ~by axis x in
  let s = shape y in
  let d = s.(a) in
  let k = if d = 0 then 0 else k mod d in
  let k = if k < 0 then k + d else k in
  let rolled =
    if k = 0 then copy_by ~by y
    else
      let part start count = Eval.move ~by (Slice (region s a start count)) y in
      assemble ~by (dtype y) s
        (D.zero (dtype y))
        [
          (region s a 0 k, part (d - k) k);
          (region s a k (d - k), part 0 (d - k));
        ]
  in
  unflat_fresh ~by (shape x) rolled

let roll ?axis k x = roll_by ~by:"Nx.roll" ?axis k x

(* [x] with its axis [i] repeated [n.(i)] times: whole, end to end, where
   [outer]; element by element otherwise. Each repeated axis gains a unit axis
   beside it, before it where [outer], which is broadcast to the count and
   merged into it. *)
let stretch ~by ~outer n x =
  if Array.for_all (( = ) 1) n then begin
    Prim.alive ~by x;
    x
  end
  else
    let s = shape x in
    let spread f =
      Array.of_list (List.concat (List.mapi f (Array.to_list s)))
    in
    let beside k i d =
      if n.(i) = 1 then [ d ] else if outer then [ k; d ] else [ d; k ]
    in
    let wide = spread (fun i -> beside n.(i) i) in
    let merged = Array.mapi (fun i d -> times ~by x n.(i) d) s in
    (* The positions in [wide] of each repeated axis's count, which come as new
       axes, and of the repeated axes of one element, which go: a count of [k]
       copies of one element is the merged axis itself. [keep] holds each axis
       not repeated at its position once those go. *)
    let counts = ref [] and units = ref [] and at = ref 0 and left = ref 0 in
    let keep = Array.make (Array.length s) (-1) in
    Array.iteri
      (fun i d ->
        if n.(i) <> 1 then begin
          let k, e = if outer then (!at, !at + 1) else (!at + 1, !at) in
          counts := k :: !counts;
          if d = 1 then units := e :: !units;
          at := !at + 2;
          left := !left + if d = 1 then 1 else 2
        end
        else begin
          keep.(i) <- !left;
          incr at;
          incr left
        end)
      s;
    let y = Eval.broadcast ~by wide (unsqueeze_by ~by ~axes:!counts x) in
    let y = squeeze_by ~by ~axes:!units y in
    (* With no element, a reshape pairs the axes after an extent of [0] front to
       back: the movements state each axis not repeated. *)
    if numel y = 0 then stated ~by keep merged y else Eval.reshape ~by merged y

let tile reps x =
  let by = "Nx.tile" in
  let s = shape x in
  let r = Array.length reps and k = Array.length s in
  if r < k then
    invalid_argf "%s: reps %a has fewer entries than %a has axes" by pp_shape
      reps pp_value x;
  if Array.exists (fun n -> n < 0) reps then
    invalid_argf "%s: reps %a has a negative entry" by pp_shape reps;
  Eval.composite ~by [ Arg ("x", x) ] @@ fun () ->
  let x = unsqueeze_by ~by ~axes:(List.init (r - k) Fun.id) x in
  stretch ~by ~outer:true reps x

let repeat ?axis n x =
  let by = "Nx.repeat" in
  if n < 0 then invalid_argf "%s: count %d is negative" by n;
  Eval.composite ~by [ Arg ("x", x) ] @@ fun () ->
  let x, a = along ~by axis x in
  stretch ~by ~outer:false
    (Array.init (ndim x) (fun i -> if i = a then n else 1))
    x

(* Axis patterns *)

module Pattern = struct
  include Pattern

  let v s = v ~by:"Nx.Pattern.v" s
  let inverse p = inverse ~by:"Nx.Pattern.inverse" p
end

let rearrange_by ~by ?(sizes = []) p x =
  match Pattern.moves ~by ~sizes p (D.name (dtype x), shape x) with
  | [] ->
      Prim.alive ~by x;
      x
  | moves ->
      Eval.composite ~by [ Arg ("x", x) ] @@ fun () ->
      List.fold_left (fun x mv -> Eval.move ~by mv x) x moves

let rearrange ?sizes p x = rearrange_by ~by:"Nx.rearrange" ?sizes p x

(* Indexing and slicing *)

type 'd index =
  | I of int
  | L of int list
  | T of 'd int64_t
  | R of int * int
  | Rs of int * int * int
  | A
  | N
  | D of 'd int64_t * int
  | M of 'd bool_t

(* An entry of a selection checked against its axis of extent [d]: one written
   position, a range, written positions, positions held in data, a window from a
   start held in data, or a new axis. *)
type 'd pick =
  | At of int
  | Span of Nx_array.Move.range
  | Rows of int list
  | Held of 'd int64_t
  | From of 'd int64_t * int * int
  | New

(* [start] to [stop] by [step] within an axis of extent [d], clipped as a range
   written in the program is: negative ends count from the end. *)
(* A range's count is [1 + (distance - 1) / |step|] for a positive distance
   from its start to its stop: no sum forms past the axis, and a step of
   [min_int], whose magnitude is no int, passes every axis in one. *)
let range d start stop step : Nx_array.Move.range =
  let resolve e = if e < 0 then e + d else e in
  if step > 0 then
    let start = max 0 (min d (resolve start))
    and stop = max 0 (min d (resolve stop)) in
    let count = if stop <= start then 0 else 1 + ((stop - start - 1) / step) in
    { start; count; step }
  else
    let start = max (-1) (min (d - 1) (resolve start))
    and stop = max (-1) (min (d - 1) (resolve stop)) in
    let count =
      if start <= stop then 0
      else if step = min_int then 1
      else 1 + ((start - stop - 1) / -step)
    in
    { start = (if count = 0 then 0 else start); count; step }

(* The entries of [idx] that address an axis. *)
let rec addressed : type d. d index list -> int = function
  | [] -> 0
  | N :: rest -> addressed rest
  | (I _ | L _ | T _ | R _ | Rs _ | A | D _ | M _) :: rest -> 1 + addressed rest

(* The written position [p] checked against axis [a] of [x], of shape [s]. *)
let written_at ~by s x a p =
  let p' = if p < 0 then p + s.(a) else p in
  if p' < 0 || p' >= s.(a) then
    invalid_argf "%s: position %d is outside axis %d of %a" by p a pp_value x;
  p'

(* [idx]'s picks, its first entry addressing axis [a] of [x], of shape [s],
   checked in order. *)
let rec picks_from : type v s d.
    by:string ->
    int array ->
    (v, s, d) t ->
    int ->
    d index list ->
    (d pick * int option) list =
 fun ~by s x a idx ->
  match idx with
  | [] -> []
  | N :: rest -> (New, None) :: picks_from ~by s x a rest
  | entry :: rest ->
      let pick : d pick =
        match entry with
        | I p -> At (written_at ~by s x a p)
        | L ps -> Rows (List.map (written_at ~by s x a) ps)
        | T p -> Held p
        | R (start, stop) -> Span (range s.(a) start stop 1)
        | Rs (_, _, 0) -> invalid_argf "%s: a step of 0" by
        | Rs (start, stop, step) -> Span (range s.(a) start stop step)
        | A -> Span (whole s.(a))
        | D (start, n) ->
            if ndim start <> 0 then
              invalid_argf "%s: a window's start %a is not 0-d" by pp_value
                start;
            if n < 0 || n > s.(a) then
              invalid_argf "%s: a window of %d on axis %d of %a" by n a
                pp_value x;
            From (start, n, s.(a))
        (* The public selections replace each mask by its positions
           first. *)
        | M _ | N -> assert false
      in
      let first = (pick, Some a) in
      first :: picks_from ~by s x (a + 1) rest

(* [idx] checked against [x]: each entry with the axis it selects along, [None]
   for [N]. Every refusal raises here, before anything is computed. *)
let picks ~by idx x =
  let s = shape x in
  let addressed = addressed idx in
  if addressed > Array.length s then
    invalid_argf "%s: %d entries address %d axes; the operand is %a" by
      (List.length idx) addressed pp_value x;
  picks_from ~by s x 0 idx

(* The axes a pick gives the selection. *)
let extents_of (type d) (p : d pick) =
  match p with
  | At _ -> [||]
  | Span r -> [| r.count |]
  | Rows ps -> [| List.length ps |]
  | Held p -> shape p
  | From (_, n, _) -> [| n |]
  | New -> [| 1 |]

(* The number of axes the picks select along, and of the axes they give. *)
let rec used_axes = function
  | [] -> 0
  | (_, None) :: rest -> used_axes rest
  | (_, Some _) :: rest -> 1 + used_axes rest

let rec given_axes : type d. (d pick * int option) list -> int = function
  | [] -> 0
  | (p, _) :: rest ->
      let k =
        match p with
        | At _ -> 0
        | Span _ | Rows _ | From _ | New -> 1
        | Held h -> ndim h
      in
      k + given_axes rest

(* The picks' axes into [out] from [i]. *)
let rec fill_given : type d.
    int array -> int -> (d pick * int option) list -> int =
 fun out i picks ->
  match picks with
  | [] -> i
  | (p, _) :: rest -> (
      match p with
      | At _ -> fill_given out i rest
      | Span r ->
          out.(i) <- r.count;
          fill_given out (i + 1) rest
      | Rows ps ->
          out.(i) <- List.length ps;
          fill_given out (i + 1) rest
      | From (_, n, _) ->
          out.(i) <- n;
          fill_given out (i + 1) rest
      | New ->
          out.(i) <- 1;
          fill_given out (i + 1) rest
      | Held h ->
          let k = ndim h in
          for j = 0 to k - 1 do
            out.(i + j) <- Prim.dim h j
          done;
          fill_given out (i + k) rest)

(* The selection's shape: each pick's axes, then the axes past them. *)
let selection x picks =
  let r = ndim x and used = used_axes picks in
  let out = Array.make (given_axes picks + r - used) 0 in
  let i = fill_given out 0 picks in
  for a = used to r - 1 do
    out.(i + a - used) <- Prim.dim x a
  done;
  out

(* The 1-d value of [vs] at [p]: made on the host and placed, one copy to each
   of [p]'s devices whatever the number of values. *)
let vector_at ~by p dt vs =
  Eval.place ~by p (of_values ~by dt [| Array.length vs |] vs)

(* The int64 value of written positions [ps] beside [x], whole on each of
   [x]'s devices. *)
let written ~by x ps =
  let vs = Array.of_list (List.map Int64.of_int ps) in
  vector_at ~by (beside x) D.Int64 vs

(* A window's start [st], of [n] positions along an axis of extent [d],
   clamped into [0, d - n]. *)
let clamped st n d =
  let hi = i64 (d - n) in
  E.(minimum (maximum st (i64 0)) hi)

(* The [n] positions of a window from [start], clamped into [0, d - n]. *)
let window ~by start n d =
  let first = clamped (E.input 0 D.Int64) n d in
  let prog =
    P.of_exprs ~ins:[| D.Any D.Int64 |] [| E.any E.(first + coord 0) |]
  in
  let v, () =
    Eval.eval ~by
      (Value.Map
         {
           layout = Nx_array.Layout.contiguous [| n |];
           prog;
           outs = Value.[ D.Int64 ];
           loads = [| Plain (Eval.broadcast ~by [| n |] start) |];
           at = None;
         })
  in
  v

(* The positions [p] at rank [r], [p]'s elements along [axis] and one along
   every other axis: [p] flattened as {!flatten} pairs it, then the map that
   adds those axes, so that its cut stays on [axis]. *)
let along_axis ~by r axis p =
  let p = if ndim p = 1 then p else flat_by ~by p in
  Eval.mapped ~by (Iarray.init r (fun i -> if i = axis then 0 else -1)) p

(* [y] read along [axis] at the positions [p], in C order: [y]'s axis of extent
   the number of [p]'s elements. [p] runs along the axis, broadcast across the
   others, which a kernel reads as row takes. *)
let gather_axis ~by axis p y =
  let s = shape y in
  let wide = Array.copy s in
  wide.(axis) <- numel p;
  let idx = Eval.broadcast ~by wide (along_axis ~by (Array.length s) axis p) in
  Eval.eval ~by (Value.Gather { axis; idx; x = y })

(* [y]'s axis [axis], of as many elements as [ps] holds, as the axes [ps]: those
   of more than one element by a reshape, by {!Route.stated} where [y] holds no
   element, then those of one by a map. *)
let spread_by ~by axis ps y =
  let s = shape y and k = Array.length ps in
  let before = Array.sub s 0 axis
  and after = Array.sub s (axis + 1) (Array.length s - axis - 1) in
  let wide = List.filter (fun d -> d <> 1) (Array.to_list ps) in
  let units =
    List.filter (fun i -> ps.(i) = 1) (List.init k Fun.id)
    |> List.map (fun i -> axis + i)
  in
  match wide with
  | [] when k = 0 -> squeeze_by ~by ~axes:[ axis ] y
  | [] ->
      (* One element: the axis becomes the first, as a reshape pairs it. *)
      unsqueeze_by ~by ~axes:(List.tl units) y
  | _ ->
      let t = Array.concat [ before; Array.of_list wide; after ] in
      unsqueeze_by ~by ~axes:units
        (if numel y > 0 then Eval.reshape ~by t y else regrouped ~by axis 1 t y)

(* [y] read along [axis] at the positions [p]: [y]'s axis replaced by [p]'s
   axes. Positions of more than one axis keep their shape: broadcast across
   [y]'s other axes they have the result's, and one gather reads [y] as it is
   ({!Prim.Gather}), so that every cut of [p] and of [y] stays on the axis it
   becomes. *)
let take_axis ~by axis p y =
  let s = shape y and ps = shape p in
  let r = Array.length s and k = Array.length ps in
  if k = 0 then
    Eval.owned ~by (squeeze_by ~by ~axes:[ axis ]) (gather_axis ~by axis p y)
  else if k = 1 then gather_axis ~by axis p y
  else begin
    let before = Array.sub s 0 axis
    and after = Array.sub s (axis + 1) (r - axis - 1) in
    let result = Array.concat [ before; ps; after ] in
    Prim.check_shape ~by (Iarray.of_array result);
    let outside =
      List.filter
        (fun i -> i < axis || i >= axis + k)
        (List.init (r - 1 + k) Fun.id)
    in
    let idx = Eval.broadcast ~by result (unsqueeze_by ~by ~axes:outside p) in
    Eval.eval ~by (Value.Gather { axis; idx; x = y })
  end

(* Raises if a value [idx] holds is dead: checked before the selection, whose
   operations read them one at a time, a donated one {!Donate.lent}. *)
let index_alive ~by idx =
  List.iter
    (function
      | T p | D (p, _) -> Prim.alive ~by p
      | M m -> Prim.alive ~by m
      | I _ | L _ | R _ | Rs _ | A | N -> ())
    idx

(* Whether a position [idx] holds in data is donated. *)
let held_donated idx =
  List.exists
    (function
      | T p | D (p, _) -> Donate.is_handle p
      | I _ | L _ | R _ | Rs _ | A | N | M _ -> false)
    idx

(* Picks' positions held in data as [read] gives them. *)
let read_picks read picks =
  let pick = function
    | Held p -> Held (read p)
    | From (start, n, d) -> From (read start, n, d)
    | (At _ | Span _ | Rows _ | New) as p -> p
  in
  List.map (fun (p, a) -> (pick p, a)) picks

(* [ranges] narrowed by the picks written in the program. *)
let rec narrowed : type d.
    Nx_array.Move.range array -> (d pick * int option) list -> unit =
 fun ranges picks ->
  match picks with
  | [] -> ()
  | (At i, Some a) :: rest ->
      ranges.(a) <- { start = i; count = 1; step = 1 };
      narrowed ranges rest
  | (Span r, Some a) :: rest ->
      ranges.(a) <- r;
      narrowed ranges rest
  | ((At _ | Span _ | Rows _ | Held _ | From _ | New), _) :: rest ->
      narrowed ranges rest

let rec whole_ranges (ranges : Nx_array.Move.range array) s i =
  i = Array.length s
  || ranges.(i).count = s.(i)
     && ranges.(i).step = 1
     && whole_ranges ranges s (i + 1)

(* [y] gathered at the picks held in data or listed, the last first. Where
   [expand], positions of two axes or more give their axis their shape
   ({!take_axis}); otherwise every gather keeps the rank. *)
let rec gathered : type v s d.
    by:string ->
    expand:bool ->
    (d pick * int option) list ->
    (v, s, d) t ->
    (v, s, d) t =
 fun ~by ~expand picks y ->
  match picks with
  | [] -> y
  | (p, a) :: rest -> (
      let y = gathered ~by ~expand rest y in
      match (p, a) with
      | Rows ps, Some a -> gather_axis ~by a (written ~by y ps) y
      | Held p, Some a when expand && ndim p >= 2 -> take_axis ~by a p y
      | Held p, Some a -> gather_axis ~by a p y
      | From (start, n, d), Some a -> gather_axis ~by a (window ~by start n d) y
      | (At _ | Span _ | Rows _ | Held _ | From _ | New), _ -> y)

(* Whether a pick of [picks] drops or adds an axis, or holds positions of
   another rank than one. *)
let rec moves_axes : type d. (d pick * int option) list -> bool = function
  | [] -> false
  | ((At _ | New), _) :: _ -> true
  | (Held h, _) :: _ when ndim h <> 1 -> true
  | ((Held _ | Span _ | Rows _ | From _), _) :: rest -> moves_axes rest

(* Whether a pick drops its axis: [At], and positions held 0-d. *)
let drops : type d. d pick -> bool = function
  | At _ -> true
  | Held h -> ndim h = 0
  | Span _ | Rows _ | From _ | New -> false

(* The axes a pick that keeps its axis gives the selection: a held axis takes
   its positions' shape ({!take_axis}), any other stays one axis. *)
let extent_axes : type d. expand:bool -> d pick -> int =
 fun ~expand p ->
  match p with
  | Held h when expand && ndim h >= 2 -> ndim h
  | At _ | Span _ | Rows _ | Held _ | From _ | New -> 1

(* The number of axes of the selection [picks] once each pick that drops its
   axis has, beside the [rest] axes past the picks'. *)
let rec mapped_rank : type d.
    expand:bool -> (d pick * int option) list -> int -> int =
 fun ~expand picks rest ->
  match picks with
  | [] -> rest
  | (pick, _) :: picks ->
      (if drops pick then 0 else extent_axes ~expand pick)
      + mapped_rank ~expand picks rest

(* The axis the [j]th of those comes from, [-1] for a new one: a pick's axes,
   then the axes past [used], the picks' first unpicked axis, each moved by
   [shift], the axes the held axes before it gained. *)
let rec map_entry : type d.
    expand:bool -> (d pick * int option) list -> int -> int -> int -> int =
 fun ~expand picks j used shift ->
  match picks with
  | [] -> used + shift + j
  | (New, _) :: rest ->
      if j = 0 then -1 else map_entry ~expand rest (j - 1) used shift
  | (pick, Some a) :: rest ->
      let k = extent_axes ~expand pick in
      if drops pick then map_entry ~expand rest j (a + 1) shift
      else if j < k then a + shift + j
      else map_entry ~expand rest (j - k) (a + 1) (shift + k - 1)
  | (_, None) :: rest -> map_entry ~expand rest j used shift

(* The selection [picks]'s axis map of [n] entries, each from {!map_entry}: an
   iarray literal up to four axes, which allocates no closure and no copy. *)
let axis_map ~expand picks n : int iarray =
  match n with
  | 1 -> [| map_entry ~expand picks 0 0 0 |]
  | 2 -> [| map_entry ~expand picks 0 0 0; map_entry ~expand picks 1 0 0 |]
  | 3 ->
      [|
        map_entry ~expand picks 0 0 0;
        map_entry ~expand picks 1 0 0;
        map_entry ~expand picks 2 0 0;
      |]
  | 4 ->
      [|
        map_entry ~expand picks 0 0 0;
        map_entry ~expand picks 1 0 0;
        map_entry ~expand picks 2 0 0;
        map_entry ~expand picks 3 0 0;
      |]
  | n -> Iarray.init n (fun j -> map_entry ~expand picks j 0 0)

(* The extra axes positions of two axes or more give a selection. *)
let rec extra_axes : type d. (d pick * int option) list -> int = function
  | [] -> 0
  | (Held h, _) :: rest when ndim h > 1 -> ndim h - 1 + extra_axes rest
  | _ :: rest -> extra_axes rest

(* Each held axis of positions of two axes or more as their shape, in [y], the
   selection's axis map applied where each gather kept the rank: the axes past
   [j], [y]'s axis of the pick, done first. *)
let rec spread_held : type v s d.
    by:string -> (d pick * int option) list -> int -> (v, s, d) t -> (v, s, d) t
    =
 fun ~by picks j y ->
  match picks with
  | [] -> y
  | (New, _) :: rest -> spread_held ~by rest (j + 1) y
  | (pick, Some _) :: rest when not (drops pick) -> (
      let y = spread_held ~by rest (j + 1) y in
      match pick with
      | Held h when ndim h > 1 -> spread_by ~by j (shape h) y
      | At _ | Span _ | Rows _ | Held _ | From _ | New -> y)
  | _ :: rest -> spread_held ~by rest j y

(* [y], [x] narrowed and gathered at [picks], in the selection's shape: each
   [At] axis, now of extent 1, goes and each [New] axis comes, by an axis map,
   so that each kept axis keeps its cut. *)
let placed ~by ~expand picks x y =
  let n = mapped_rank ~expand picks (ndim x - used_axes picks) in
  (* Without a pick that drops or adds an axis, or with no axis left, a reshape
     has no axis of one element to guess at. *)
  if n = 0 || not (moves_axes picks) then Eval.reshape ~by (selection x picks) y
  else
    let y = Eval.mapped ~by (axis_map ~expand picks n) y in
    if expand then y else spread_held ~by picks 0 y

(* [x] at the selection [picks]. *)
let selected ~by picks x =
  let s = shape x in
  let ranges = Array.map whole s in
  narrowed ranges picks;
  let y = if whole_ranges ranges s 0 then x else sliced ~by ranges x in
  (* A held axis of positions of two axes or more takes their shape in its
     gather where every gather stays within the rank a gather over a cut axis
     stacks to; otherwise each gather keeps the rank, and the axis is spread
     once the others are moved. *)
  let pairs = if D.bits (dtype x) = 128 then 1 else 0 in
  let expand =
    ndim x + extra_axes picks + 1 + pairs <= Nx_array.Layout.max_rank
  in
  let g = gathered ~by ~expand picks y in
  (* A gather's result is the selection's own memory; ranges alone select a view
     of [x]. *)
  if g == y then placed ~by ~expand picks x g
  else Eval.owned ~by (placed ~by ~expand picks x) g

let slice_by ~by idx x =
  let picks = picks ~by idx x in
  index_alive ~by idx;
  (* A selection of every element is [x] itself. *)
  Prim.alive ~by x;
  (* Positions held in data are read in operations of their own. *)
  if held_donated idx then selected ~by (read_picks Donate.lent picks) x
  else selected ~by picks x

let get p x = slice_by ~by:"Nx.get" (List.map (fun i -> I i) p) x

let take_by ~by ?axis p x =
  Eval.numbered ~by [ Any p; Any x ] @@ fun () ->
  let x, a = along ~by axis x in
  take_axis ~by a p x

let take ?axis p x = take_by ~by:"Nx.take" ?axis p x


(* [x] read along [a] at the positions [p] of [x]'s rank, for the function
   [by]. *)
let take_along ~by a p x =
  let a = axis ~by x a in
  if ndim p <> ndim x then
    invalid_argf "%s: positions %a for %a of another rank" by pp_value p
      pp_value x;
  let sp = shape p and sx = shape x in
  let off s = Array.mapi (fun i d -> if i = a then 1 else d) s in
  let b = Prim.broadcast_shape ~by (off sp) (off sx) in
  let at d = Array.mapi (fun i e -> if i = a then d else e) b in
  Eval.numbered ~by [ Any p; Any x ] @@ fun () ->
  Eval.eval ~by
    (Value.Gather
       {
         axis = a;
         idx = Eval.broadcast ~by (at sp.(a)) p;
         x = Eval.broadcast ~by (at sx.(a)) x;
       })

let take_along_axis ~axis p x = take_along ~by:"Nx.take_along_axis" axis p x

(* Functional updates *)

(* The flat position in [x] of each element of the selection [picks], [-1] where
   a position held in data lies outside its axis: one map over the selection's
   shape, reading each position held in data broadcast to it, in pick order,
   so the address lies at the union of their cuts. *)
let targets ~by x picks =
  let s = shape x in
  let r = Array.length s in
  let sel = selection x picks in
  let rs = Array.length sel in
  let strides = Nx_array.Layout.(strides (contiguous (Iarray.of_array s))) in
  (* The positions held in data, broadcast to the selection, in pick order:
     over selection axes [j, j + k) for [k] axes of their own. *)
  let held j p =
    let ps = shape p in
    let k = Array.length ps in
    let placed =
      Array.init rs (fun i -> if i >= j && i < j + k then i - j else -1)
    in
    Eval.broadcast ~by sel (Eval.mapped ~by (Iarray.of_array placed) p)
  in
  let inputs =
    let j = ref 0 in
    List.concat_map
      (fun (p, a) ->
        match (p, a) with
        | New, _ ->
            incr j;
            []
        | At _, Some _ -> []
        | Span _, Some _ ->
            incr j;
            []
        | Rows ps, Some _ ->
            let v = held !j (written ~by x ps) in
            incr j;
            [ v ]
        | Held p, Some _ ->
            let v = held !j p in
            j := !j + ndim p;
            [ v ]
        | From (start, _, _), Some _ ->
            let v = Eval.broadcast ~by sel start in
            incr j;
            [ v ]
        | (At _ | Span _ | Rows _ | Held _ | From _), None -> [])
      picks
  in
  (* The next position held in data: the next of [inputs], the map's operands
     in their order. *)
  let read = ref 0 in
  let next () =
    let i = E.input !read D.Int64 in
    incr read;
    i
  in
  let sum = ref (i64 0) and valid = ref None in
  let both ok =
    valid := match !valid with None -> Some ok | Some v -> Some E.(v && ok)
  in
  let add a index = sum := E.(!sum + (index * i64 (Iarray.get strides a))) in
  (* A position held in data, and whether it lies in [0, d). *)
  let checked d =
    let i = next () in
    both E.(i64 0 <= i && i < i64 d);
    i
  in
  let j = ref 0 in
  List.iter
    (fun (p, a) ->
      match (p, a) with
      | New, _ -> incr j
      | At i, Some a -> add a (i64 i)
      | Span g, Some a ->
          add a E.(i64 g.start + (coord !j * i64 g.step));
          incr j
      | Rows _, Some a ->
          add a (checked s.(a));
          incr j
      | Held p, Some a ->
          add a (checked s.(a));
          j := !j + ndim p
      | From (_, n, d), Some a ->
          add a E.(clamped (next ()) n d + coord !j);
          incr j
      | (At _ | Span _ | Rows _ | Held _ | From _), None -> ())
    picks;
  let used = List.length (List.filter (fun (_, a) -> a <> None) picks) in
  for a = used to r - 1 do
    add a (E.coord !j);
    incr j
  done;
  let out =
    match !valid with None -> !sum | Some ok -> E.(where ok !sum (i64 (-1)))
  in
  let ins = Iarray.of_list (List.map (fun _ -> D.Any D.Int64) inputs) in
  let loads = Iarray.of_list (List.map (fun v -> Value.Plain v) inputs) in
  let v, () =
    Eval.eval ~by
      (Value.Map
         {
           layout = Nx_array.Layout.contiguous (Iarray.of_array sel);
           prog = P.of_exprs ~ins [| E.any out |];
           outs = Value.[ D.Int64 ];
           loads;
           at = None;
         })
  in
  v

(* The positions a pick held in data, or written as a list, gives its axis, of
   their own shape: [None] for a pick of the program's ranges. *)
let positions ~by x = function
  | Held p -> Some p
  | Rows ps -> Some (written ~by x ps)
  | From (start, n, d) -> Some (window ~by start n d)
  | At _ | Span _ | New -> None

(* Whether the pick [(p, a)] keeps all of axis [a] of [s], or is a new
   axis. *)
let whole_axis s (p, a) =
  match (p, a) with
  | Span r, Some a -> r.count = s.(a) && r.step = 1
  | New, None -> true
  | (At _ | Span _ | Rows _ | Held _ | From _ | New), _ -> false

(* Whether a pick's positions are written in the program. *)
let in_program (p, _) =
  match p with
  | At _ | Span _ | New -> true
  | Rows _ | Held _ | From _ -> false

(* The scatter of [updates] at [idx] into [into] along [axis]. *)
let scattered ~by ?(unique = false) ?(axis = 0) combine idx updates into =
  Eval.eval ~by (Value.Scatter { combine; unique; axis; idx; updates; into })

(* The selection [picks]'s axes that [New] adds, in its shape's numbering. *)
let new_axes picks =
  let rec go j = function
    | [] -> []
    | (New, _) :: rest -> j :: go (j + 1) rest
    | (At _, _) :: rest -> go j rest
    | (Held h, _) :: rest -> go (j + ndim h) rest
    | ((Span _ | Rows _ | From _), _) :: rest -> go (j + 1) rest
  in
  go 0 picks

(* [y]'s axes [axis] … [axis + k - 1], of extents [ps], as one: those of one
   element by a map, then the others by a reshape, by {!Route.stated} where [y]
   holds no element ({!spread_by}'s inverse). *)
let merge_by ~by axis ps y =
  let k = Array.length ps in
  let units =
    List.filter (fun i -> ps.(i) = 1) (List.init k Fun.id)
    |> List.map (fun i -> axis + i)
  in
  let wide = List.filter (fun d -> d <> 1) (Array.to_list ps) in
  match wide with
  | [] when k = 0 -> unsqueeze_by ~by ~axes:[ axis ] y
  | [] ->
      (* One element: the first axis stays, as a reshape pairs it. *)
      squeeze_by ~by ~axes:(List.tl units) y
  | _ ->
      let y = squeeze_by ~by ~axes:units y in
      let s = shape y and w = List.length wide in
      let before = Array.sub s 0 axis
      and after = Array.sub s (axis + w) (Array.length s - axis - w) in
      let t =
        Array.concat [ before; [| List.fold_left ( * ) 1 wide |]; after ]
      in
      if numel y > 0 then Eval.reshape ~by t y else regrouped ~by axis w t y

(* Marks [-1] in [p] at each axis an [At] of [picks] holds. *)
let rec mark_ats : type d. int array -> (d pick * int option) list -> unit =
 fun p -> function
  | [] -> ()
  | (At _, Some a) :: rest ->
      p.(a) <- -1;
      mark_ats p rest
  | _ :: rest -> mark_ats p rest

(* [x] with the selection [picks], of shape [sel], replaced by [v]. *)
let replaced ~by sel picks v x =
  let s = shape x in
  let v = Eval.broadcast ~by sel v in
  match List.partition in_program picks with
  | ranges, [] ->
      (* Positions written in the program alone: one assembly, [x] then [v] at
         the region the ranges keep. *)
      let region = Array.map whole s in
      List.iter
        (fun (p, a) ->
          match (p, a) with
          | At i, Some a -> region.(a) <- { start = i; count = 1; step = 1 }
          | Span r, Some a -> region.(a) <- r
          | (At _ | Span _ | Rows _ | Held _ | From _ | New), _ -> ())
        ranges;
      (* [v] without the axes [New] adds, then one of one element at each [At]
         axis, by a map, so that each axis keeps its cut. *)
      let v = squeeze_by ~by ~axes:(new_axes picks) v in
      let p = Array.make (Array.length s) 0 in
      mark_ats p ranges;
      let k = ref 0 in
      for a = 0 to Array.length s - 1 do
        if p.(a) = 0 then begin
          p.(a) <- !k;
          incr k
        end
      done;
      assemble ~by (dtype x) s
        (D.zero (dtype x))
        [
          (all_of s, x);
          (Iarray.of_array region, Eval.mapped ~by (Iarray.of_array p) v);
        ]
  | ranges, [ ((data, Some a) as pick) ] when List.for_all (whole_axis s) ranges
    ->
      (* One axis selected by positions, every other whole: a scatter along it,
         the positions broadcast across the others. *)
      let p = Option.get (positions ~by x data) in
      let n = numel p in
      let wide = Array.mapi (fun i d -> if i = a then n else d) s in
      let idx = Eval.broadcast ~by wide (along_axis ~by (Array.length s) a p) in
      let unique = match fst pick with Held _ -> false | _ -> true in
      (* [v] without the axes [New] adds, the positions' axes as one. *)
      let v =
        merge_by ~by a
          (match data with Held h -> shape h | _ -> [| n |])
          (squeeze_by ~by ~axes:(new_axes picks) v)
      in
      scattered ~by ~unique ~axis:a Set idx v x
  | _ ->
      (* Any other selection: each selected element's flat position. *)
      let line u = flat_by ~by u in
      let unique =
        List.for_all
          (fun (p, _) -> match p with Held _ -> false | _ -> true)
          picks
      in
      let updated =
        scattered ~by ~unique Set
          (line (targets ~by x picks))
          (line v) (flat_by ~by x)
      in
      unflat_fresh ~by s updated

(* Whether [p] writes a position twice. Closed over nothing, so a check of picks
   allocates no closure. *)
let repeats (p, _) =
  match p with
  | Rows ps -> List.length (List.sort_uniq compare ps) <> List.length ps
  | At _ | Span _ | Held _ | From _ | New -> false

let set_by ~by idx v x =
  let picks = picks ~by idx x in
  index_alive ~by idx;
  Prim.alive ~by v;
  Prim.alive ~by x;
  if List.exists repeats picks then
    invalid_argf "%s: a list of positions repeats one" by;
  let sel = selection x picks in
  let fits =
    match Prim.broadcast_shape ~by (shape v) sel with
    | s -> s = sel
    | exception Invalid_argument _ -> false
  in
  if not fits then
    invalid_argf "%s: %a does not broadcast to the selection %a" by pp_value v
      pp_shape sel;
  (* Positions held in data may be read in operations of their own. *)
  if held_donated idx then replaced ~by sel (read_picks Donate.lent picks) v x
  else replaced ~by sel picks v x

type combine = Nx_kernel.combine = Set | Add | Max | Min

let scatter ?(combine = Set) ~axis:a p u x =
  let by = "Nx.scatter" in
  let a = axis ~by x a in
  (* {!Prim.Scatter} takes updates of more axes than [x]; this function's have
     [x]'s rank. *)
  if ndim p <> ndim x then
    invalid_argf "%s: positions %a for %a of another rank" by pp_value p
      pp_value x;
  if ndim u <> ndim x then
    invalid_argf "%s: updates %a for %a of another rank" by pp_value u pp_value
      x;
  (* [x]'s shape with [p]'s extent along [a]: one update per position, as
     {!take_along_axis} gives one element per position. *)
  let s =
    Array.mapi (fun i d -> if i = a then (shape p).(a) else d) (shape x)
  in
  let fits v =
    match Prim.merge (shape v) s with Ok s' -> s' = s | Error _ -> false
  in
  if not (fits p) then
    invalid_argf "%s: positions %a do not broadcast to %a" by pp_value p
      pp_shape s;
  if not (fits u) then
    invalid_argf "%s: updates %a do not broadcast to %a" by pp_value u pp_shape
      s;
  Eval.numbered ~by [ Any p; Any u; Any x ] @@ fun () ->
  let p = Eval.broadcast ~by s p and u = Eval.broadcast ~by s u in
  scattered ~by ~axis:a combine p u x

(* Reductions and scans *)

(* The distinct axes [l] of [x], sorted: every axis without [l]. *)
let reduced_axes ~by x l =
  match l with
  | None -> Iarray.init (ndim x) Fun.id
  | Some l -> Iarray.of_list (List.sort Int.compare (axes ~by x l))

(* The reductions [rs] along [axes] of the outputs [outs] over [xs], each of
   shape [s]: operand [k] reads [xs]' element [k], and a reduction of output
   [o] reduces [outs.(o)]. *)
let reduce_outs ~by s axes xs rs outs =
  let ins =
    Iarray.of_list (List.map (fun (Value.Any x) -> D.Any (dtype x)) xs)
  in
  let prog = P.of_exprs ~ins outs in
  let load (Value.Any x) = Value.Plain x in
  Eval.eval ~by
    (Value.Reduce
       {
         layout = Nx_array.Layout.contiguous (Iarray.of_array s);
         axes;
         prog;
         reductions = rs;
         loads = Iarray.of_list (List.map load xs);
         at = None;
       })

(* The reductions [rs] along [axes] of [out] over [xs], as [reduce_outs]. *)
let reduce_by ~by s axes xs rs out =
  reduce_outs ~by s axes xs rs [| E.any out |]

(* The one-operand reduction [r] of [x] along [axes]: of its one load, by the
   identity program, kept. *)
let reduce_by_one ~by r axes x =
  let layout = Nx_array.Layout.contiguous (Prim.layout_shape x) in
  let prog = P.identity (dtype x) in
  fst
    (Eval.eval ~by
       (Value.Reduce
          {
            layout;
            axes;
            prog;
            reductions = [ r ];
            loads = [| Plain x |];
            at = None;
          }))

(* The one-operand reduction [m] of [x] along [axes], in [x]'s dtype. *)
let reduce ~by m axes x = reduce_by_one ~by (Monoid (m, 0, dtype x)) axes x

(* The axis map from a value reduced along [axes] to the shape [s] it was
   reduced from, each reduced axis of one element: a map, so that each kept axis
   keeps its cut. *)
let kept_axes s axes =
  let p = Array.make (Array.length s) (-1) and k = ref 0 in
  Array.iteri
    (fun a _ ->
      if not (Iarray.mem a axes) then begin
        p.(a) <- !k;
        incr k
      end)
    s;
  Iarray.of_array p

(* [y], a reduction's result from a value of shape [s] along [axes], with each
   reduced axis kept of extent 1 where [keepdims]: the reduction's memory, held
   as [y] held it, so [y] is read no more. *)
let kept ~by ~keepdims s axes y =
  if (not keepdims) || Iarray.length axes = 0 then y
  else Eval.owned ~by (Eval.mapped ~by (kept_axes s axes)) y

(* [y], reduced from a value of shape [s] along [axes], broadcast back to [s]: a
   view, beside which [y] may still be read. *)
let across ~by s axes y =
  Eval.broadcast ~by s (Eval.mapped ~by (kept_axes s axes) y)

let reduction ~by m ?axes ?(keepdims = false) x =
  let axes = reduced_axes ~by x axes in
  let y = reduce ~by m axes x in
  if keepdims then kept ~by ~keepdims (shape x) axes y else y

let sum ?axes ?keepdims x = reduction ~by:"Nx.sum" Sum ?axes ?keepdims x
let prod ?axes ?keepdims x = reduction ~by:"Nx.prod" Prod ?axes ?keepdims x
let max ?axes ?keepdims x = reduction ~by:"Nx.max" Max ?axes ?keepdims x
let min ?axes ?keepdims x = reduction ~by:"Nx.min" Min ?axes ?keepdims x

(* The inclusive scan [r] along [axis] of [prog]'s output over [x], by
   default [x] itself. *)
let scan_by ~by ?prog r axis x =
  let prog = match prog with Some p -> p | None -> P.identity (dtype x) in
  Eval.eval ~by
    (Value.Scan
       {
         layout = Nx_array.Layout.contiguous (Prim.layout_shape x);
         axis;
         prog;
         reduction = r;
         loads = [| Plain x |];
         carry = None;
         at = None;
       })

(* The inclusive prefix of [m] along [axis] of [x]. *)
let scan_along ~by m axis x = scan_by ~by (Monoid (m, 0, dtype x)) axis x

(* Along [axis], or over the elements in C order, keeping [x]'s shape. *)
let scan ~by r ?axis x =
  let y, a = along ~by axis x in
  unflat_fresh ~by (shape x) (scan_by ~by r a y)

let monoid_scan ~by m ?axis x = scan ~by (Monoid (m, 0, dtype x)) ?axis x
let cumsum ?axis x = monoid_scan ~by:"Nx.cumsum" Sum ?axis x
let cumprod ?axis x = monoid_scan ~by:"Nx.cumprod" Prod ?axis x
let cummax ?axis x = monoid_scan ~by:"Nx.cummax" Max ?axis x
let cummin ?axis x = monoid_scan ~by:"Nx.cummin" Min ?axis x

let logcumsumexp ?axis x =
  scan ~by:"Nx.logcumsumexp" (Logsumexp (0, dtype x)) ?axis x

(* Contraction *)

let contract ?sizes ?init ?sum dt p a b =
  Contraction.contract ~by:"Nx.contract" ?sum ?sizes ?init dt p a b

let einsum ?sizes ?sum p xs =
  let by = "Nx.einsum" in
  list_named ~by xs @@ fun () -> Contraction.einsum ~by ?sum ?sizes p xs

let matmul ?sum a b = Contraction.matmul ~by:"Nx.matmul" ?sum a b
let matmul_by ~by a b = Contraction.matmul ~by a b

(* Compositions *)

(* Operand [k] of a map, the load of [x]. *)
let operand k x = E.input k (dtype x)

(* [x] rounded once to [dt]: itself at [dt], as {!E.cast} gives it. *)
let at dt x = E.cast dt x

(* The map [prog] over [xs], each broadcast to [s], its one result of [dt]. *)
let map_to (type v s) ~by (dt : (v, s) D.t) s xs prog =
  let layout = contiguous ~by s in
  let load (Value.Any x) = Value.Plain (Eval.broadcast ~by s x) in
  let loads = Iarray.of_list (List.map load xs) in
  let y, () =
    Eval.eval ~by
      (Value.Map { layout; prog; outs = Value.[ dt ]; loads; at = None })
  in
  y

(* Whether each of [xs] is of shape [s]. *)
let rec all_have_shape s = function
  | [] -> true
  | Value.Any x :: xs -> Prim.has_shape x s && all_have_shape s xs

(* The map [prog] over [xs] broadcast together, its one result of [dt]: its
   operand [k] reads [xs]' element [k]. One pass over the operands, which a
   refusal states as {!broadcast2}'s does. *)
let run_map ~by dt xs prog =
  let s =
    List.fold_left
      (fun s (Value.Any x) -> Prim.broadcast_shape ~by s (shape x))
      [||] xs
  in
  if Eval.all_whole xs || all_have_shape s xs then map_to ~by dt s xs prog
  else Eval.numbered ~by xs @@ fun () -> map_to ~by dt s xs prog

let operand_dtypes xs =
  Iarray.of_list (List.map (fun (Value.Any x) -> D.Any (dtype x)) xs)

(* The map [out] over [xs], as {!run_map}. *)
let elementwise (type v s) ~by (dt : (v, s) D.t) xs (out : (v, s) E.t) =
  run_map ~by dt xs (P.of_exprs ~ins:(operand_dtypes xs) [| E.any out |])

(* [x <> 0] for [x] of [dt], [0 / 1] for booleans. *)
let not_zero dt x = E.(x <> const dt (D.zero dt))

(* [one] where [t] holds, zero elsewhere, in [dt]. *)
let indicator dt t = E.(where t (const dt (D.one dt)) (const dt (D.zero dt)))

(* One where [k] of the operands' truths holds, zero elsewhere. *)
let logical (type v s d) ~by k (a : (v, s, d) t) (b' : (v, s, d) t) =
  let dt = dtype a in
  match dt with
  | D.Bool -> binary ~by (Binary k) a b'
  | _ ->
  let x = not_zero dt (operand 0 a) and y = not_zero dt (operand 1 b') in
  elementwise ~by dt [ Any a; Any b' ] (indicator dt (E.binary k x y))

let logical_and a b = logical ~by:"Nx.logical_and" And a b
let logical_or a b = logical ~by:"Nx.logical_or" Or a b
let logical_xor a b = logical ~by:"Nx.logical_xor" Xor a b

let logical_not x =
  let dt = dtype x in
  elementwise ~by:"Nx.logical_not" dt [ Any x ]
    (indicator dt E.(operand 0 x = const dt (D.zero dt)))

let integer_or_boolean (type v s) ~by (dt : (v, s) D.t) =
  match D.kind dt with
  | D.Signed | D.Unsigned | D.Boolean -> ()
  | D.Float | D.Complex ->
      invalid_argf "%s: %s is neither an integer nor a boolean dtype" by (D.name dt)

let integer (type v s) ~by (dt : (v, s) D.t) =
  match D.kind dt with
  | D.Signed | D.Unsigned -> ()
  | D.Float | D.Complex | D.Boolean ->
      invalid_argf "%s: %s is not an integer dtype" by (D.name dt)

(* The int64 [v] stored into [dt], modulo its width. *)
let wrapped dt v = E.(cast dt (const D.Int64 v))

let bitwise_not x =
  let by = "Nx.bitwise_not" in
  let dt = dtype x in
  integer_or_boolean ~by dt;
  elementwise ~by dt [ Any x ] E.(operand 0 x lxor wrapped dt (-1L))

let lshift x n =
  let by = "Nx.lshift" in
  let dt = dtype x in
  integer ~by dt;
  if n < 0 then invalid_argf "%s: shift %d" by n;
  let factor = if n < 64 then Int64.shift_left 1L n else 0L in
  elementwise ~by dt [ Any x ] E.(operand 0 x * wrapped dt factor)

(* [x / 2^n] rounded toward negative infinity, so a signed integer keeps its
   sign: the truncated quotient [q], less one where [q 2^n] passes [x], which
   then is negative and not a multiple; [|q 2^n| <= |x|] never overflows.
   Integer operations alone, at every width, so a kernel needs no float64,
   which many GPUs compute at a small fraction of their rate. The divisor is
   a constant of [x]'s dtype, which nx.cpu reads with a step of 0 and so
   shifts by; a cast of a constant would be a node computed into a row of
   its own. Past the width only the sign is left. *)
let rshift x n =
  let by = "Nx.rshift" in
  let dt = dtype x in
  integer ~by dt;
  if n < 0 then invalid_argf "%s: shift %d" by n;
  let bits = D.bits dt in
  let unsigned = D.is D.Unsigned dt in
  let int v = wrapped dt v in
  let y = operand 0 x in
  elementwise ~by dt [ Any x ]
    (if unsigned && n >= bits then int 0L
     else if (not unsigned) && n >= bits - 1 then
       E.(where (y < int 0L) (int (-1L)) (int 0L))
     else
       let d = E.const dt (D.of_float dt (Float.ldexp 1. n)) in
       let q = E.(y / d) in
       if unsigned then q
       else E.(where (y < q * d) (q - const dt (D.one dt)) q))

let clamp ?min:lo ?max:hi x =
  let by = "Nx.clamp" in
  if lo = None && hi = None then begin
    Prim.alive ~by x;
    x
  end
  else
    let dt = dtype x in
    let y = operand 0 x in
    let v = match lo with None -> y | Some lo -> E.maximum y (const ~by dt lo) in
    elementwise ~by dt [ Any x ]
      (match hi with None -> v | Some hi -> E.minimum v (const ~by dt hi))

(* A complex value's parts, as views of its bits read as pairs of its parts'
   format: [part 0] its real parts, [part 1] its imaginary parts. *)
type ('s, 'd) parts =
  | Parts : (float, 'r) D.t * (int -> (float, 'r, 'd) t) -> ('s, 'd) parts

let parts (type s d) ~by (z : (Complex.t, s, d) t) : (s, d) parts =
  let (D.Any_float f) = D.part (dtype z) in
  let pairs = Eval.bitcast ~by f z in
  let r = Prim.rank z in
  let part i =
    let one =
      Array.init (r + 1) (fun a ->
          if a = r then { Nx_array.Move.start = i; count = 1; step = 1 }
          else whole (Prim.dim z a))
    in
    squeeze_by ~by ~axes:[ ndim z ] (sliced ~by one pairs)
  in
  Parts (f, part)

(* Where a float of [dt]'s format is an infinity: [false] in a format with
   none. *)
let infinite (type s) (dt : (float, s) D.t) x =
  if not (D.float_format dt).infinities then E.const D.Bool false
  else E.(abs x = const dt Float.infinity)

(* Where a float of [dt]'s format is neither an infinity nor a NaN. *)
let finite (type s) (dt : (float, s) D.t) x =
  if not (D.float_format dt).infinities then E.(x = x)
  else E.(abs x < const dt Float.infinity)

(* [x]'s float predicate [p], each part's joined by [k] for a complex [x], and
   [other] for the other dtypes, where [x] lies. *)
let predicate (type v s d) ~by
    (p : 'r. (float, 'r) D.t -> (float, 'r) E.t -> (bool, D.bool_elt) E.t) k
    other (x : (v, s, d) t) : d bool_t =
  match D.kind (dtype x) with
  | D.Float -> elementwise ~by D.Bool [ Any x ] (p (dtype x) (operand 0 x))
  | D.Complex ->
      let (Parts (f, part)) = parts ~by x in
      let re = part 0 and im = part 1 in
      elementwise ~by D.Bool [ Any re; Any im ]
        (E.binary k (p f (operand 0 re)) (p f (operand 1 im)))
  | D.Signed | D.Unsigned | D.Boolean ->
      fill_beside ~by x D.Bool (shape x) other

(* A NaN is the one value unequal to itself. *)
let isnan_by ~by x = comparison ~by (Compare Not_equal) x x

let isnan x = isnan_by ~by:"Nx.isnan" x

let isinf x = predicate ~by:"Nx.isinf" (fun dt x -> infinite dt x) Or false x
let isfinite x = predicate ~by:"Nx.isfinite" (fun dt x -> finite dt x) And true x

(* Float functions *)

(* A float function of operands of one dtype, which their type fixes, computed
   in its compute dtype [w] ({!Nx_kernel.float_carrier}) as [f w ins] and
   rounded once to that dtype. [by] names it in messages. Its program depends on
   the dtype alone, so [programs] keeps each one lowered, by dtype code: an
   eager call that lowered it again would cost more than a small map computes,
   about 8,000 words for {!ndtr}. Each function owns its slots. A slot is read
   without a lock; two domains that find it empty both lower the program, equal
   programs, and the last store wins. *)
type float_fn = {
  by : string;
  f : 'w. (float, 'w) D.t -> (float, 'w) E.t array -> (float, 'w) E.t;
  programs : P.t option Atomic.t array;
}

(* Empty program slots, one per dtype code. *)
let slots () = Array.init (List.length D.all) (fun _ -> Atomic.make None)

let float_map (type v s d) fn (xs : (v, s, d) t list) : (v, s, d) t =
  let dt = dtype (List.hd xs) in
  match D.kind dt with
  | D.Float ->
      let anys = List.map (fun x -> Value.Any x) xs in
      let slot = fn.programs.(D.code dt) in
      let prog =
        match Atomic.get slot with
        | Some p -> p
        | None ->
            let (D.Any_float w) = Nx_kernel.float_carrier dt in
            let ins =
              Array.of_list (List.mapi (fun k x -> at w (operand k x)) xs)
            in
            let p =
              P.of_exprs ~ins:(operand_dtypes anys)
                [| E.any (at dt (fn.f w ins)) |]
            in
            Atomic.set slot (Some p);
            p
      in
      run_map ~by:fn.by dt anys prog
  | D.Complex | D.Signed | D.Unsigned | D.Boolean ->
      invalid_argf "%s: %s is not a float dtype" fn.by (D.name dt)

(* Ties to even: a tie is twice the rounding of its half. [x - trunc x] is
   exact, and a tie has [|x| >= 1/2], so its half neither rounds nor
   underflows. NaN and the infinities are no tie, and {!round} keeps them. *)
let roundeven_fn =
  {
    by = "Nx.roundeven";
    f =
      (fun w ins ->
        let lit = E.const w and x = ins.(0) in
        let tie = E.(abs (x - trunc x) = lit 0.5) in
        E.(where tie (round (x * lit 0.5) * lit 2.) (round x)));
    programs = slots ();
  }

let roundeven (type v s d) (x : (v, s, d) t) : (v, s, d) t =
  match D.kind (dtype x) with
  | D.Float -> float_map roundeven_fn [ x ]
  | D.Complex | D.Signed | D.Unsigned | D.Boolean ->
      unary ~by:"Nx.roundeven" Round x


let square x =
  let by = "Nx.square" in
  binary ~by (Binary Mul) x x

let rsqrt_fn =
  {
    by = "Nx.rsqrt";
    f = (fun _ ins -> E.(recip (sqrt ins.(0))));
    programs = slots ();
  }

let rsqrt (type v s d) (x : (v, s, d) t) : (v, s, d) t =
  let by = "Nx.rsqrt" in
  match D.kind (dtype x) with
  | D.Complex ->
      elementwise ~by (dtype x) [ Any x ] E.(recip (sqrt (operand 0 x)))
  | _ -> float_map rsqrt_fn [ x ]

(* [a + w (b - a)] by one fused multiply-add: from [a] where [w < 1/2], else
   [b + (w - 1) (b - a)], so [w = 0] gives [a] and [w = 1] gives [b]. *)
let lerp_fn =
  {
    by = "Nx.lerp";
    f =
      (fun f ins ->
        let a = ins.(0) and b = ins.(1) and w = ins.(2) in
        let half = E.const f 0.5 and one = E.const f 1. in
        let d = E.(b - a) in
        E.(where (w < half) (fma w d a) (fma (w - one) d b)));
    programs = slots ();
  }

let lerp a b w = float_map lerp_fn [ a; b; w ]

(* [sqrt (x^2 + y^2)] with nothing overflowing: at float32, the squares summed
   at float64, which holds them; at float64, [s sqrt ((x / s)^2 + (y / s)^2)]
   for the larger magnitude [s], zero for two zeros. An infinity where either
   is, even beside a NaN. Where a constant is selected, the general form reads
   [1] for each operand, so that its derivative, singular there, does not reach
   the gradient.

   The float64 form is [sqrt (x^2 + y^2)] whatever [s] is, so its derivatives
   along [s] vanish at every order and [s]'s kink where [|x| = |y|] reaches no
   derivative: the second derivative there is hypot's, [y^2 / r^3] along [x]
   twice. The larger magnitude's ratio, exactly [1], is the fma's addend, so
   the result rounds bit for bit as [s sqrt (1 + (n / s)^2)] for the smaller
   [n].

   A ratio's derivative is [1 / s], which overflows where [s] is subnormal.
   There the operands are scaled by [2^600] into the normal range and the sum
   of their squares formed, whose derivatives stay in range; [2^-600] scales the
   root back. This rounds twice, so a result there may differ from the ratio
   form's by one subnormal unit. *)
let hypotenuse (type w) (w : (float, w) D.t) x y =
  let lit = E.const w in
  let ax = E.abs x and ay = E.abs y in
  let inf v = E.(v = lit Float.infinity) in
  let infinite = E.(inf ax || inf ay) in
  let zeros = E.(ax = lit 0. && ay = lit 0.) in
  let fixed = E.(infinite || zeros) in
  let ax = E.(where fixed (lit 1.) ax) and ay = E.(where fixed (lit 1.) ay) in
  let h =
    match w with
    | D.Float32 ->
        let x = E.cast D.Float64 ax and y = E.cast D.Float64 ay in
        E.(cast w (sqrt (fma x x (y * y))))
    | _ ->
        let one = lit 1. in
        let s = E.maximum ax ay in
        let tiny = E.(s < lit 0x1p-1022) in
        let pick v = E.(where tiny one v) in
        let s = pick s and rx = pick ax and ry = pick ay in
        let u = E.(rx / s) and v = E.(ry / s) in
        let ratio =
          E.(s * sqrt (where (rx < ry) (fma u u (v * v)) (fma v v (u * u))))
        in
        let up v = E.(where tiny v one * lit 0x1p600) in
        let sx = up ax and sy = up ay in
        let scaled = E.(sqrt (fma sx sx (sy * sy)) * lit 0x1p-600) in
        E.(where tiny scaled ratio)
  in
  E.(where infinite (lit Float.infinity) (where zeros (lit 0.) h))

let hypot_fn =
  {
    by = "Nx.hypot";
    f = (fun w ins -> hypotenuse w ins.(0) ins.(1));
    programs = slots ();
  }

let hypot x y = float_map hypot_fn [ x; y ]

(* [log10 2] as a head, rounded to the compute dtype, and a tail, so that the
   product with [log2 x], one fma, adds about its own rounding to [log2]'s
   error. Where [log2 x] is an infinity or NaN the fma would be NaN, and the
   head alone scales it: the same value, and both arms' derivative is
   [log10 2] times [log2]'s, [1 / (x ln 10)], below zero too.

   nx.mli's float64 bound follows from [log2]'s 2 ulps. [log2 x] is then within
   2.5 of its ulps of the exact value, or 4.5 just below a power of two, where
   the floats above are twice as far apart. The product scales that error by
   [log10 2], and an ulp of [log2 x] is four ulps of [log10 x], or two where
   [log2 x] is past [1 / (2 log10 2) = 1.66] times the power of two below it, as
   just below the next: at most [max (2.5 × 4) (4.5 × 2) × log10 2 = 3.01] ulps
   of [log10 x]. The fma's rounding adds half of one, so the result is within 4
   floats of the exact value rounded. *)
let log10_2 = 0x1.34413509f79ffp-2
let log10_2_tail = -0x1.9dc1da994fd21p-59

let log10_fn =
  {
    by = "Nx.log10";
    f =
      (fun w ins ->
        let h = D.of_float w log10_2 in
        let lo = D.of_float w (log10_2 -. h +. log10_2_tail) in
        let hi = E.const w h and lo = E.const w lo in
        let y = E.log2 ins.(0) in
        E.(where (finite w y) (fma y hi (y * lo)) (y * hi)));
    programs = slots ();
  }

let log10 x = float_map log10_fn [ x ]

(* Taylor's coefficients of [sin (πx) / (πx)] in [x²], [(-1)ᵏ π²ᵏ / (2k + 1)!]
   for [k] from 1 to 11, each the float64 nearest the exact value. Where [|x|]
   is below ½ the first term left out is under 2⁻⁶⁸ and its derivative under
   2⁻⁶², each under a thousandth of float64's ulp of the value and of the
   derivative there. *)
let sinc_coefficients =
  [|
    -0x1.a51a6625307d3p+0;
    0x1.9f9cb402bc46cp-1;
    -0x1.86a8e4720db67p-3;
    0x1.ac6805cf350a6p-6;
    -0x1.33816aa4607abp-9;
    0x1.374719fab3915p-13;
    -0x1.d42498d1ce099p-18;
    0x1.0fc992ff39e13p-22;
    -0x1.f5f9d970ca6dfp-28;
    0x1.79788684225eap-33;
    -0x1.d7353939082fep-39;
  |]

let sinc_small = 0.5

(* Below [|x| = ½] the polynomial, whose derivatives of every order are its own.
   There the quotient's derivative, [(cos (πx) - sinc x) / x], subtracts two
   positive terms: near [0], where [sin (πx)] rounds to [πx], they cancel
   entirely, and at ¼ they are 8 times their difference, which multiplies their
   rounding errors as much. At ½ [cos (πx)] is [0] and up to 1 the terms add;
   past 1, where they cancel again, they are under [1.32 / x] together, so the
   error stays a few ulps of 1.

   Elsewhere [sin (πx)] is [±sin (πr)] for the exact [r = x - k], [k] the
   nearest integer, so the sine is [0] at every integer; the sign is [k]'s
   parity. Each arm reads [x] where it is selected and a point of its domain
   elsewhere, [0] and [1], so that the quotient's [0 / 0] at [0] does not reach
   the gradient. *)
let sinc_fn =
  {
    by = "Nx.sinc";
    f =
      (fun w ins ->
        let lit = E.const w and x = ins.(0) in
        let small = E.(abs x < lit sinc_small) in
        let xs = E.(where small x (lit 0.)) in
        let t = E.(xs * xs) in
        let n = Array.length sinc_coefficients in
        let p = ref (lit sinc_coefficients.(n - 1)) in
        for k = n - 2 downto 0 do
          p := E.fma t !p (lit sinc_coefficients.(k))
        done;
        let near = E.fma t !p (lit 1.) in
        let xq = E.(where small (lit 1.) x) in
        let k = E.round xq in
        let half = E.(k * lit 0.5) in
        let odd = E.(floor half <> half) in
        let pi = lit Float.pi in
        let q = E.(sin (pi * (xq - k)) / (pi * xq)) in
        E.(where small near (where odd (-q) q)));
    programs = slots ();
  }

let sinc x = float_map sinc_fn [ x ]

(* Past [big] a square would overflow float32: [log (2 x)] is the function to
   the format's precision there. Below [tiny], [x] is. *)
let big = 0x1p28
let tiny = 0x1p-28

let asinh_fn =
  {
    by = "Nx.asinh";
    f =
      (fun w ins ->
        let lit = E.const w and x = ins.(0) in
        let a = E.abs x in
        let large = E.(lit big <= a) in
        (* Each arm reads [a] where it is selected and a point of its domain
           elsewhere, so that the other's singularity, [log 0] or [inf / inf],
           does not reach the gradient. *)
        let a_far = E.(where large a (lit big)) in
        let a_near = E.(where large (lit 1.) a) in
        let far = E.(log a_far + lit Special.ln2) in
        let a2 = E.(a_near * a_near) in
        let root = E.(sqrt (lit 1. + a2)) in
        let near = E.(log1p (a_near + (a2 / (lit 1. + root)))) in
        let r = E.(where large far near) in
        let signed = E.(where (x < lit 0.) (-r) r) in
        E.(where (a < lit tiny) x signed));
    programs = slots ();
  }

let asinh (type v s d) (x : (v, s, d) t) : (v, s, d) t =
  match D.kind (dtype x) with
  | D.Complex -> unary ~by:"Nx.asinh" Asinh x
  | _ -> float_map asinh_fn [ x ]

let acosh_fn =
  {
    by = "Nx.acosh";
    f =
      (fun w ins ->
        let lit = E.const w and x = ins.(0) in
        (* Each arm reads [x] where it is selected and a point of its domain
           elsewhere, as asinh's do; a NaN reaches [near]. *)
        let x_far = E.(where (lit big <= x) x (lit big)) in
        let x_mid = E.(where (lit 2. <= x && x < lit big) x (lit 2.)) in
        let x_near = E.(where (x < lit 1. || lit 2. <= x) (lit 1.5) x) in
        let far = E.(log x_far + lit Special.ln2) in
        let root = E.(sqrt (fma x_mid x_mid (lit (-1.)))) in
        let mid = E.(log (x_mid + x_mid - recip (x_mid + root))) in
        let t = E.(x_near - lit 1.) in
        let near = E.(log1p (t + sqrt (fma t t (t + t)))) in
        let r = E.(where (lit 2. <= x) mid near) in
        let r = E.(where (lit big <= x) far r) in
        E.(where (x < lit 1.) (lit Float.nan) r));
    programs = slots ();
  }

let acosh (type v s d) (x : (v, s, d) t) : (v, s, d) t =
  match D.kind (dtype x) with
  | D.Complex -> unary ~by:"Nx.acosh" Acosh x
  | _ -> float_map acosh_fn [ x ]

(* [log1p (2a / (1 - a)) / 2] of [a = |x|], the sign put back: a small [a]
   splits the quotient to keep its digits. *)
let atanh_fn =
  {
    by = "Nx.atanh";
    f =
      (fun w ins ->
        let lit = E.const w and x = ins.(0) in
        let a = E.abs x in
        let below = E.(a < lit 0.5) in
        (* [small] reads [0] where [large] is selected, so that its overflow far
           past [1] does not reach the gradient. *)
        let small =
          let a = E.(where below a (lit 0.)) in
          let t = E.(a + a) in
          E.(t + (t * a / (lit 1. - a)))
        in
        let t = E.(a + a) in
        let large = E.(t / (lit 1. - a)) in
        let q = E.(where below small large) in
        let r = E.(lit 0.5 * log1p q) in
        let signed = E.(where (x < lit 0.) (-r) r) in
        E.(where (a < lit tiny) x signed));
    programs = slots ();
  }

let atanh (type v s d) (x : (v, s, d) t) : (v, s, d) t =
  match D.kind (dtype x) with
  | D.Complex -> unary ~by:"Nx.atanh" Atanh x
  | _ -> float_map atanh_fn [ x ]

let erfc_fn =
  { by = "Nx.erfc"; f = (fun _ i -> Special.erfc i.(0)); programs = slots () }

let erfc x = float_map erfc_fn [ x ]

let erfinv_fn =
  {
    by = "Nx.erfinv";
    f = (fun _ i -> Special.erfinv i.(0));
    programs = slots ();
  }

let erfinv p = float_map erfinv_fn [ p ]

let ndtr_fn =
  { by = "Nx.ndtr"; f = (fun _ i -> Special.ndtr i.(0)); programs = slots () }

let ndtr x = float_map ndtr_fn [ x ]

type float_function = { apply : 's 'd. (float, 's, 'd) t -> (float, 's, 'd) t }

let ndtr_fresh () =
  let fn = { ndtr_fn with programs = slots () } in
  { apply = (fun x -> float_map fn [ x ]) }

let log_ndtr_fn =
  {
    by = "Nx.log_ndtr";
    f = (fun _ i -> Special.log_ndtr i.(0));
    programs = slots ();
  }

let log_ndtr x = float_map log_ndtr_fn [ x ]

let ndtri_fn =
  { by = "Nx.ndtri"; f = (fun _ i -> Special.ndtri i.(0)); programs = slots () }

let ndtri p = float_map ndtri_fn [ p ]

let logit_ndtr_fn =
  {
    by = "Nx.logit_ndtr";
    f = (fun _ i -> Special.logit_ndtr i.(0));
    programs = slots ();
  }

let logit_ndtr x = float_map logit_ndtr_fn [ x ]

let logit_ndtri_fn =
  {
    by = "Nx.logit_ndtri";
    f = (fun _ i -> Special.logit_ndtri i.(0));
    programs = slots ();
  }

let logit_ndtri h = float_map logit_ndtri_fn [ h ]

let lgamma_fn =
  {
    by = "Nx.lgamma";
    f = (fun _ i -> Special.lgamma i.(0));
    programs = slots ();
  }

let lgamma x = float_map lgamma_fn [ x ]

let digamma_fn =
  {
    by = "Nx.digamma";
    f = (fun _ i -> Special.digamma i.(0));
    programs = slots ();
  }

let digamma x = float_map digamma_fn [ x ]

let lbeta_fn =
  {
    by = "Nx.lbeta";
    f = (fun _ i -> Special.lbeta i.(0) i.(1));
    programs = slots ();
  }

let lbeta a b = float_map lbeta_fn [ a; b ]

let gammainc_fn =
  {
    by = "Nx.gammainc";
    f = (fun _ i -> Special.gammainc i.(0) i.(1));
    programs = slots ();
  }

let gammainc a x = float_map gammainc_fn [ a; x ]

let gammaincc_fn =
  {
    by = "Nx.gammaincc";
    f = (fun _ i -> Special.gammaincc i.(0) i.(1));
    programs = slots ();
  }

let gammaincc a x = float_map gammaincc_fn [ a; x ]

let log_gammainc_fn =
  {
    by = "Nx.log_gammainc";
    f = (fun _ i -> Special.log_gammainc i.(0) i.(1));
    programs = slots ();
  }

let log_gammainc a x = float_map log_gammainc_fn [ a; x ]

let log_gammaincc_fn =
  {
    by = "Nx.log_gammaincc";
    f = (fun _ i -> Special.log_gammaincc i.(0) i.(1));
    programs = slots ();
  }

let log_gammaincc a x = float_map log_gammaincc_fn [ a; x ]

let logit_gammainc_fn =
  {
    by = "Nx.logit_gammainc";
    f = (fun _ i -> Special.logit_gammainc i.(0) i.(1));
    programs = slots ();
  }

let logit_gammainc a x = float_map logit_gammainc_fn [ a; x ]

let logit_gammaincinv_fn =
  {
    by = "Nx.logit_gammaincinv";
    f = (fun _ i -> Special.logit_gammaincinv i.(0) i.(1));
    programs = slots ();
  }

let logit_gammaincinv a h = float_map logit_gammaincinv_fn [ a; h ]

let gammaincinv_fn =
  {
    by = "Nx.gammaincinv";
    f = (fun _ i -> Special.gammaincinv i.(0) i.(1));
    programs = slots ();
  }

let gammaincinv a p = float_map gammaincinv_fn [ a; p ]

let gammainccinv_fn =
  {
    by = "Nx.gammainccinv";
    f = (fun _ i -> Special.gammainccinv i.(0) i.(1));
    programs = slots ();
  }

let gammainccinv a q = float_map gammainccinv_fn [ a; q ]

let betainc_fn =
  {
    by = "Nx.betainc";
    f = (fun _ i -> Special.betainc i.(0) i.(1) i.(2));
    programs = slots ();
  }

let betainc a b x = float_map betainc_fn [ a; b; x ]

let betaincc_fn =
  {
    by = "Nx.betaincc";
    f = (fun _ i -> Special.betaincc i.(0) i.(1) i.(2));
    programs = slots ();
  }

let betaincc a b x = float_map betaincc_fn [ a; b; x ]

let logit_betainc_fn =
  {
    by = "Nx.logit_betainc";
    f = (fun _ i -> Special.logit_betainc i.(0) i.(1) i.(2));
    programs = slots ();
  }

let logit_betainc a b z = float_map logit_betainc_fn [ a; b; z ]

let logit_betaincinv_fn =
  {
    by = "Nx.logit_betaincinv";
    f = (fun _ i -> Special.logit_betaincinv i.(0) i.(1) i.(2));
    programs = slots ();
  }

let logit_betaincinv a b h = float_map logit_betaincinv_fn [ a; b; h ]

let betaincinv_fn =
  {
    by = "Nx.betaincinv";
    f = (fun _ i -> Special.betaincinv i.(0) i.(1) i.(2));
    programs = slots ();
  }

let betaincinv a b p = float_map betaincinv_fn [ a; b; p ]

let betainccinv_fn =
  {
    by = "Nx.betainccinv";
    f = (fun _ i -> Special.betainccinv i.(0) i.(1) i.(2));
    programs = slots ();
  }

let betainccinv a b q = float_map betainccinv_fn [ a; b; q ]

let log_betainc_fn =
  {
    by = "Nx.log_betainc";
    f = (fun _ i -> Special.log_betainc i.(0) i.(1) i.(2));
    programs = slots ();
  }

let log_betainc a b x = float_map log_betainc_fn [ a; b; x ]

let log_betaincc_fn =
  {
    by = "Nx.log_betaincc";
    f = (fun _ i -> Special.log_betaincc i.(0) i.(1) i.(2));
    programs = slots ();
  }

let log_betaincc a b x = float_map log_betaincc_fn [ a; b; x ]

let i0e_fn =
  { by = "Nx.i0e"; f = (fun _ i -> Special.i0e i.(0)); programs = slots () }

let i0e x = float_map i0e_fn [ x ]

let i1e_fn =
  { by = "Nx.i1e"; f = (fun _ i -> Special.i1e i.(0)); programs = slots () }

let i1e x = float_map i1e_fn [ x ]

(* Statistics *)

let reduced_count s axes = Iarray.fold_left (fun n a -> n * s.(a)) 1 axes

(* [x]'s elements as booleans reduced by [m] along [axes]: booleans reduce
   as they are, a plain loop. An extreme of no term has no kernel: there,
   whether the count of [true]s is not zero, [Max]'s [false], or whether the
   count of [false]s is zero, [Min]'s [true]. *)
let truth (type v s d) ~by m ?axes ?(keepdims = false) (x : (v, s, d) t) =
  let s = shape x in
  let axes = reduced_axes ~by x axes in
  let y =
    if reduced_count s axes > 0 then
      match D.equal_witness (dtype x) D.Bool with
      | Some Type.Equal -> (reduce ~by m axes x : d bool_t)
      | None ->
          fst
            (reduce_by ~by s axes [ Any x ]
               Value.[ Monoid (m, 0, D.Bool) ]
               (E.cast D.Bool (operand 0 x)))
    else
      let n, () =
        reduce_by ~by s axes [ Any x ]
          Value.[ Monoid (Sum, 0, D.Int64) ]
          E.(cast D.Int64 (cast D.Bool (operand 0 x)))
      in
      match (m : Nx_kernel.monoid) with
      | Max -> compared ~by (Compare Not_equal) n 0L
      | _ -> compared ~by (Compare Equal) n 0L
  in
  kept ~by ~keepdims s axes y

let all ?axes ?keepdims x = truth ~by:"Nx.all" Min ?axes ?keepdims x
let any ?axes ?keepdims x = truth ~by:"Nx.any" Max ?axes ?keepdims x

let count_by ~by ?axes ?(keepdims = false) m =
  let s = shape m in
  let axes = reduced_axes ~by m axes in
  let y, () =
    reduce_by ~by s axes [ Any m ]
      Value.[ Monoid (Sum, 0, D.Int64) ]
      (E.cast D.Int64 (operand 0 m))
  in
  kept ~by ~keepdims s axes y

let count ?axes ?keepdims m = count_by ~by:"Nx.count" ?axes ?keepdims m

(* The first position of the extreme [e] along [axis], or among all the elements
   in C order. *)
let arg ~by e ?axis ?(keepdims = false) x =
  let s = shape x in
  let x, a = along ~by axis x in
  let _, i = reduce_by_one ~by (Arg (e, 0, dtype x)) [| a |] x in
  match axis with
  | None ->
      if keepdims then
        Eval.owned ~by
          (Eval.mapped ~by (Iarray.init (Array.length s) (fun _ -> -1)))
          i
      else Eval.reshape ~by [||] i
  | Some _ -> kept ~by ~keepdims s [| a |] i

let argmax ?axis ?keepdims x = arg ~by:"Nx.argmax" Max ?axis ?keepdims x
let argmin ?axis ?keepdims x = arg ~by:"Nx.argmin" Min ?axis ?keepdims x

(* The mean of [n] integers of [b] bits truncated toward zero, exact in the
   64-bit accumulator [acc] of [x]'s signedness. Below 64 bits, the sum of
   fewer than [2^(64 - b)] of them holds in [acc]. At 64 bits, with
   [x = q n + r] and [0 <= r < n], the sum is [n Q + R] for [Q] the sum of the
   quotients and [R] that of the remainders, so its floor, [down], is
   [Q + R / n]. The floor lies between the least and greatest element, so [Q]
   may wrap on the way; [R] stays below [n^2], below 2^62 for fewer than 2^31
   elements. One pass over [x] reduces both sums. *)
let int_mean (type v s r d) ~by (acc : (int64, r) D.t) s axes n
    (x : (v, s, d) t) : (v, s, d) t =
  let dt = dtype x in
  let b = D.bits dt in
  let exact = if b = 64 then 1 lsl 31 else 1 lsl (64 - b) in
  if n >= exact then
    invalid_argf "%s: %d elements of %s; an integer mean takes fewer than %d"
      by n (D.name dt) exact;
  let count = E.const acc (Int64.of_int n) and zero = E.const acc 0L in
  if b < 64 then
    let sum, () =
      reduce_by ~by s axes [ Any x ]
        Value.[ Monoid (Sum, 0, acc) ]
        (E.cast acc (operand 0 x))
    in
    elementwise ~by dt [ Any sum ] (E.cast dt E.(operand 0 sum / count))
  else
    let x' = at acc (operand 0 x) in
    let q = E.(x' / count) and r = E.(x' mod count) in
    (* [/] truncates toward zero: step a negative remainder up. Unsigned,
       none is negative. *)
    let negative = E.(r < zero) in
    let q = E.(where negative (q - const acc 1L) q)
    and r = E.(where negative (r + count) r) in
    let q, (r, ()) =
      Eval.eval ~by
        (Value.Reduce
           {
             layout = Nx_array.Layout.contiguous (Iarray.of_array s);
             axes;
             prog = P.of_exprs ~ins:[| D.Any dt |] [| E.any q; E.any r |];
             reductions = Value.[ Monoid (Sum, 0, acc); Monoid (Sum, 1, acc) ];
             loads = [| Plain x |];
             at = None;
           })
    in
    let down = E.(operand 0 q + (operand 1 r / count)) in
    let inexact = E.(down < zero && operand 1 r mod count <> zero) in
    elementwise ~by dt [ Any q; Any r ]
      (at dt E.(where inexact (down + const acc 1L) down))

(* [f] of a complex [x]'s parts, as pairs of its parts' format bitcast back to
   [x]'s dtype, so that [f]'s elementwise operation meets each part alone; [f x]
   of any other [x]. *)
let complex_parts (type v s d) ~by (f : 'w 'r. ('w, 'r, d) t -> ('w, 'r, d) t)
    (x : (v, s, d) t) : (v, s, d) t =
  match D.kind (dtype x) with
  | D.Complex ->
      let (D.Any_float p) = D.part (dtype x) in
      Eval.owned ~by (Eval.bitcast ~by (dtype x)) (f (Eval.bitcast ~by p x))
  | _ -> f x

(* A float mean: the sum in the carrier over the count [n], stored in [x]'s
   dtype, so that each element rounds once to it. A complex mean divides each
   part of the sum: a quotient by [n + 0i] would make a NaN of the part beside
   an infinite one. An integer mean: [int_mean]. *)
let mean (type v s d) ?axes ?(keepdims = false) (x : (v, s, d) t) :
    (v, s, d) t =
  let by = "Nx.mean" in
  let s = shape x and dt = dtype x in
  let axes = reduced_axes ~by x axes in
  let n = reduced_count s axes in
  let over_count y =
    let dt = dtype y in
    Eval.literal ~by ~swapped:false (Binary Fdiv) dt y
      (D.of_float dt (Float.of_int n))
  in
  (* An integer mean of no term has no value, where the result has an
     element to hold it. *)
  let integer acc =
    let filled a e = e > 0 || Iarray.mem a axes in
    if n = 0 && Array.for_all Fun.id (Array.mapi filled s) then
      invalid_argf "%s: %a has no integer mean along an empty axis" by pp_value
        x;
    int_mean ~by acc s axes n x
  in
  let y =
    match D.kind dt with
    | D.Float ->
        let (D.Any_float w) = Nx_kernel.float_carrier dt in
        let sum = reduce_by_one ~by (Monoid (Sum, 0, w)) axes x in
        cast_by ~by dt (over_count sum)
    | D.Complex -> complex_parts ~by over_count (reduce ~by Sum axes x)
    | D.Signed -> integer D.Int64
    | D.Unsigned -> integer D.Uint64
    | D.Boolean ->
        invalid_argf "%s: %s is not an integer, float or complex dtype" by
          (D.name dt)
  in
  kept ~by ~keepdims s axes y

(* [x]'s bits read as unsigned integers of its width and back: [x] itself,
   which no differentiation tracks, since integers carry no derivative. Only
   a traced [x] can be tracked; any other is returned as it is. *)
let untracked (type s d) ~by (x : (float, s, d) t) : (float, s, d) t =
  match x with
  | Value.Array _ | Value.Shards _ | Value.Handle _ -> x
  | Value.Traced _ -> (
      let through u = Eval.bitcast ~by (dtype x) (Eval.bitcast ~by u x) in
      match dtype x with
      | Float64 -> through D.Uint64
      | Float32 -> through D.Uint32
      | Float16 | Bfloat16 -> through D.Uint16
      | Float8_e4m3fn | Float8_e5m2 -> through D.Uint8
      | Float4_e2m1fn -> through D.Uint4)

(* Whether the boolean [out] over [y]'s elements holds anywhere, in one
   reduction. *)
let holds (type v s d) ~by (y : (v, s, d) t) out =
  numel y > 0
  &&
  let r, () =
    reduce_by ~by (shape y)
      (reduced_axes ~by y None)
      [ Value.Any y ]
      Value.[ Monoid (Max, 0, D.Bool) ]
      out
  in
  item [] r

(* The power of two of [m]'s exponent, by masking its significand: [0.] for a
   subnormal or a zero, [+∞] for a NaN or an infinity. *)
let exponent_power (type w) (w : (float, w) D.t) (m : (float, w) E.t) :
    (float, w) E.t =
  match w with
  | D.Float32 ->
      E.(bitcast D.Float32 (bitcast D.Int32 m land const D.Int32 0x7F800000l))
  | D.Float64 ->
      E.(
        bitcast D.Float64
          (bitcast D.Int64 m land const D.Int64 0x7FF0000000000000L))
  | _ -> assert false

(* The band of a lane's greatest magnitude where no scale is needed, the
   variance below which a square's underflow can show, and each scale's
   cap, per carrier. Below [hi] a square is below [hi²] and a sum of as many
   as can be counted stays in range; above [lo] a nonzero deviation is at
   least an ulp of [lo], so its square is at least [tiny], whose rounding is
   far below the carrier's precision. *)
let spread_band (type w) (w : (float, w) D.t) =
  match w with
  | D.Float32 -> (0x1p-28, 0x1p28, 0x1p-102, 0x1p60, 0x1p126)
  | _ -> (0x1p-432, 0x1p432, 0x1p-969, 0x1p500, 0x1p1022)

(* The variance from the kernels' moments in [x]'s compute dtype, scaled by
   [n / (n - ddof)] and rooted where [root], then rounded once.

   Squares and sums leave the carrier's range long before the result does.
   Where a lane needs it, the moments are taken of its elements scaled by a
   power of two, [down], which rounds nothing, and the result is scaled
   back: as [√(Σ (x d)² / n) / d] for a root, or [Σ (x d)² / n / d²] for a
   variance. A variance scales down alone (2^-500 at most, so that [1 / d²]
   stays finite), because a lane whose variance fits has deviations small
   enough at that scale, and a root scales at both ends, since [√v / d] never
   leaves the range the root itself is in.

   Eager, the moments run first as they are and the lanes are rescued only
   when a result, then a magnitude, says so, since a scale costs a [Max] pass
   and a second reduction. A lane inside the band keeps [down = 1], so its
   value is the unscaled one. A traced call scales every lane, since it
   cannot branch on the values; a concrete operand under a compiled caller
   has traced moments, so those are tested too. With no term there is
   nothing to scale, and [Max] refuses one. *)
let spread (type s d) ~by ~root ?axes ?(keepdims = false) ?(ddof = 0)
    (x : (float, s, d) t) : (float, s, d) t =
  let x = Donate.read ~by x in
  let s = shape x and dt = dtype x in
  let axes = reduced_axes ~by x axes in
  let n = reduced_count s axes in
  if ddof < 0 || (n > 0 && ddof >= n) then
    invalid_argf "%s: ddof %d for %d elements" by ddof n;
  let (D.Any_float w) = Nx_kernel.float_carrier dt in
  let lit = E.const w in
  let ratio = Float.of_int n /. Float.of_int (n - ddof) in
  let corrected e = if ddof = 0 then e else E.(e * lit ratio) in
  let plain v =
    if ddof = 0 && not root then cast_by ~by dt v
    else
      let e = corrected (operand 0 v) in
      let e = if root then E.sqrt e else e in
      elementwise ~by dt [ Any v ] (E.cast dt e)
  in
  let moments () = snd (reduce_by_one ~by (Moments (0, w)) axes x) in
  if n = 0 then kept ~by ~keepdims s axes (plain (moments ()))
  else
    let lo, hi, tiny, var_cap, std_cap = spread_band w in
    let max_abs () =
      let m, () =
        reduce_by ~by s axes
          [ Value.Any (untracked ~by x) ]
          Value.[ Monoid (Max, 0, w) ]
          E.(abs (at w (operand 0 x)))
      in
      m
    in
    (* Whether a lane's greatest magnitude [t] lies outside the band; for a
       variance, above it. *)
    let extreme t =
      if root then E.((lit 0. < t && t < lit lo) || lit hi < t)
      else E.(lit hi < t)
    in
    (* The scale of each lane: [2^-e] of its greatest exponent, or [1]. A
       root's stays within [std_cap] so that it and its reciprocal are
       normal, a subnormal lane taking the greatest. A variance's only scales
       down, capped so that [1 / d²] stays finite. *)
    let lane_scale m =
      let t = operand 0 m in
      let p = exponent_power w t in
      let down =
        if root then
          E.(
            let q = minimum p (lit std_cap) in
            where (extreme t)
              (where (lit 0. < q) (lit 1. / q) (lit std_cap))
              (lit 1.))
        else E.(where (extreme t) (lit 1. / minimum p (lit var_cap)) (lit 1.))
      in
      elementwise ~by w [ Any m ] down
    in
    let scaled m =
      let down = lane_scale m in
      let wide = across ~by s axes down in
      let (_, v), () =
        reduce_by ~by s axes
          [ Value.Any x; Any wide ]
          Value.[ Moments (0, w) ]
          E.(at w (operand 0 x) * operand 1 wide)
      in
      let e = corrected (operand 0 v) and d = operand 1 down in
      let e = if root then E.(sqrt e / d) else E.(e / d / d) in
      elementwise ~by dt [ Any v; Any down ] (E.cast dt e)
    in
    (* Eager: a lane's result, then its magnitude, decide whether a scale can
       change anything. *)
    let rescue v =
      let t = operand 0 v in
      let suspect =
        if root then E.(t = lit Float.infinity || t < lit tiny || t <> t)
        else E.(t = lit Float.infinity || t <> t)
      in
      if not (holds ~by v suspect) then plain v
      else
        let m = max_abs () in
        if holds ~by m (extreme (operand 0 m)) then scaled m else plain v
    in
    let y =
      match x with
      | Value.Traced _ -> scaled (max_abs ())
      | _ -> (
          let v = moments () in
          match v with
          | Value.Traced _ -> scaled (max_abs ())
          | _ -> rescue v)
    in
    kept ~by ~keepdims s axes y

let var ?axes ?keepdims ?ddof x =
  spread ~by:"Nx.var" ~root:false ?axes ?keepdims ?ddof x

let std ?axes ?keepdims ?ddof x =
  spread ~by:"Nx.std" ~root:true ?axes ?keepdims ?ddof x

let logsumexp ?axes ?(keepdims = false) x =
  let by = "Nx.logsumexp" in
  let s = shape x in
  let axes = reduced_axes ~by x axes in
  kept ~by ~keepdims s axes
    (reduce_by_one ~by (Logsumexp (0, dtype x)) axes x)

let logmeanexp (type s d) ?axes ?(keepdims = false) (x : (float, s, d) t) :
    (float, s, d) t =
  let by = "Nx.logmeanexp" in
  let s = shape x and dt = dtype x in
  let axes = reduced_axes ~by x axes in
  let n = Float.of_int (reduced_count s axes) in
  let (D.Any_float w) = Nx_kernel.float_carrier dt in
  let l = reduce_by_one ~by (Logsumexp (0, w)) axes x in
  let y =
    elementwise ~by dt [ Any l ] E.(cast dt (operand 0 l - log (const w n)))
  in
  kept ~by ~keepdims s axes y

(* The map of [prog] over [xs], of one shape, into [k] results of [w]. *)
let maps (type s d) ~by (w : (float, s) D.t) k prog (xs : (float, s, d) t array)
    : (float, s, d) t array =
  let (Prim.Outputs (outs, read)) =
    Prim.outputs (List.init k (fun _ -> D.Any w))
  in
  let loads = Iarray.of_array (Array.map (fun x -> Value.Plain x) xs) in
  let layout = contiguous ~by (shape xs.(0)) in
  let op = Value.Map { layout; prog; outs; loads; at = None } in
  Array.of_list (List.map (Prim.expect w) (read (Eval.eval ~by op)))

(* The recurrence's affine maps [y -> a y + b], composed by
   {!Pairwise.circuit}: [(a1, b1)] then [(a2, b2)] is [(a1 a2, a2 b1 + b2)],
   one fma, or [b1 + b2] where [b1] is infinite, so that an [a] that
   underflowed to [0] still carries an infinite [b] past it. Only [b] is
   held: its composition reads [a2] alone, the slope of a run of [2^d] terms
   past the first at depth [d], which is [1 - alpha] squared [d] times, each
   square rounded once, as maps of [a1 a2] would round it. The first term's
   slope, [0], only ever enters as [a1]. *)
let average (type s d) ~by ~alpha axis (x : (float, s, d) t) : (float, s, d) t =
  let go (type w) (w : (float, w) D.t) =
    let lit = E.const w and b1 = E.input 0 w and b2 = E.input 1 w in
    let infinite = E.(abs b1 = lit Float.infinity) in
    let terms =
      let first = E.(coord axis = const D.Int64 0L) in
      P.of_exprs ~ins:[| D.Any w |]
        [| E.(any (where first b1 (lit alpha * b1))) |]
    in
    let rec slope d =
      if d = 0 then D.of_float w (1. -. alpha)
      else
        let s = slope (d - 1) in
        D.of_float w (s *. s)
    in
    let combine d earlier later =
      let compose =
        P.of_exprs
          ~ins:[| D.Any w; D.Any w |]
          [| E.(any (where infinite (b1 + b2) (fma (lit (slope d)) b1 b2))) |]
      in
      let bs = Array.map (Prim.expect w) (Array.append earlier later) in
      [| Value.Any (maps ~by w 1 compose bs).(0) |]
    in
    let y =
      Pairwise.circuit ~by [| axis |] combine
        [| Value.Any (maps ~by w 1 terms [| cast_by ~by w x |]).(0) |]
    in
    cast_by ~by (dtype x) (Prim.expect w y.(0))
  in
  let (D.Any_float w) = Nx_kernel.float_carrier (dtype x) in
  go w

let ewma ?axis ~alpha x =
  let by = "Nx.ewma" in
  if not (alpha > 0. && alpha <= 1.) then
    invalid_argf "%s: alpha %a is outside (0, 1]" by pp_float alpha;
  let y, a = along ~by axis x in
  unflat_fresh ~by (shape x) (average ~by ~alpha a y)

(* Activations *)

(* [q = t / (1 + t)] below zero and [1 - q] above, [t = exp (-|x|)]: below
   zero [exp (-x)] would overflow where the result is still a subnormal, and
   above it [1 / (1 + t)] is [1.] once [1 + t] rounds to [1.], where the
   result may still round below it: at float64 [x = 37], [t] is about
   [2^-53.4], so [1 - q] is the float below [1.]. *)
let sigmoid_fn =
  {
    by = "Nx.sigmoid";
    f =
      (fun w ins ->
        let lit = E.const w and x = ins.(0) in
        let t = E.(exp (-abs x)) in
        let q = E.(t / (lit 1. + t)) in
        E.(where (x < lit 0.) q (lit 1. - q)));
    programs = slots ();
  }

let sigmoid x = float_map sigmoid_fn [ x ]

(* [softplus x] is [log1p (exp (-|x|)) + max x 0], so that [exp] never
   overflows. [-|x|] and [max x 0] are selections that take [x]'s side from
   [0.] in both, so their slopes at [0.], [-1] and [1], meet in the derivative
   [1/2]; [abs]'s slope of [1] there and [maximum]'s split tie would sum to
   [0]. *)
let softplus_fn =
  {
    by = "Nx.softplus";
    f =
      (fun w ins ->
        let x = ins.(0) and zero = E.const w 0. in
        let below = E.(x < zero) in
        E.(log1p (exp (where below x (-x))) + where below zero x));
    programs = slots ();
  }

let softplus x = float_map softplus_fn [ x ]

(* The operands [xs] and, after them, the mask [c] where there is one. *)
let masked c xs = match c with None -> xs | Some c -> xs @ [ Value.Any c ]

(* [q] of [w], or [v] where the mask [c], read as operand [k], does not
   hold. Without a mask the operations allocate nothing for it. *)
let outside c k w v q =
  match c with None -> q | Some _ -> E.(where (input k D.Bool) q (const w v))

(* [scale] as an orientation [x] takes exactly and a magnitude [k] that
   multiplies the difference from the lane's extreme: [x] and [scale] for a
   positive scale, [-x] and [-scale] for a negative one, and [scale x] and
   [1.] for a zero or a NaN, which keeps [scale x]'s NaN where [x] is
   infinite. *)
let orient w scale x =
  if scale > 0. then x
  else if scale < 0. then E.neg x
  else E.(x * const w scale)

let magnitude scale =
  if scale > 0. then scale else if scale < 0. then -.scale else 1.

(* [d = scale (x - e)] in [x]'s wide format [w], [e] the lane's element of
   greatest [scale x], for [x] read as operand 0 and [m] as operand 1, and
   [m], broadcast to [x]'s shape: the greatest oriented [x] of every element,
   or of those the mask [c] holds, read as operand 1, [-∞] in a lane that
   holds none. [d] is [k (orient x - m)]: the orientation is exact and the
   difference rounds once, so under a power of two [d] rounds once.
   [scale x - m] would round [scale x] first, an error of [u |scale x|], far
   more than [u |d|] far from [0].

   [m] is taken of [x] {!untracked}: the results do not depend on it, so the
   terms [m]'s derivative adds cancel, and its tangent, a mask of the ties
   over every element, is never computed. *)
let shift (type s d w) ~by (w : (float, w) D.t) s axes ~scale ?c
    (x : (float, s, d) t) =
  let oriented = orient w scale (at w (operand 0 x)) in
  let m, () =
    reduce_by ~by s axes
      (masked c [ Value.Any (untracked ~by x) ])
      Value.[ Monoid (Max, 0, w) ]
      (outside c 1 w Float.neg_infinity oriented)
  in
  let k = magnitude scale in
  let diff = E.(oriented - operand 1 m) in
  let d = if k = 1. then diff else E.(diff * const w k) in
  (d, across ~by s axes m)

(* [where], read by [by], broadcast to [s]. *)
let mask_of ~by s where =
  match where with
  | None -> None
  | Some c -> Some (Eval.broadcast ~by s (Donate.read ~by c))

(* [exp d / Σ exp d] for [d = scale (x - e)] as {!shift} takes it, computed
   in [x]'s wide format and rounded once. At float32 and float64, the wide
   format itself, each [exp d] is taken once and stored, the sum read from
   it, and the quotient written over it. A narrower float's result could
   not take that memory: the sum takes its exponentials in the reduction and
   the quotient takes them again, so that nothing of [x]'s size is held but
   the result.

   Under [where], at float32 and float64, the lanes are taken of oriented
   [x] where the mask holds and [-∞] elsewhere, stored over [x]'s size once
   and then written over by [exp d]: [exp -∞] is [0], with a zero tangent,
   never an infinite one. A narrower float reads the mask in each pass
   instead. The quotient is [0] outside the mask, also in a lane that holds
   a NaN or none.

   The bound nx.mli states adds up so: [d] rounds once, an error [exp]
   carries as [u |d|]; [exp] adds [5u], 2 ulps from the exact value rounded
   and that rounding; the terms' errors weigh at most [(ln n + 5) u] in the
   sum, since [Σ p |d| = H(p) - ln Σ exp d <= ln n] for the lane's
   probabilities [p], the greatest term being [exp 0 = 1]; the sum adds
   [b u] and the quotient [u]. A scale whose magnitude is not a power of
   two rounds [d] twice more, into the format and in the product, so the
   element's exponent carries [3u |d|] and the sum at most [3u ln n]. *)
let softmax (type s d) ?(axes = [ -1 ]) ?(scale = 1.) ?where
    (x : (float, s, d) t) : (float, s, d) t =
  let by = "Nx.softmax" in
  let x = Donate.read ~by x in
  let s = shape x and dt = dtype x in
  let axes = reduced_axes ~by x (Some axes) in
  Eval.composite ~by (given "where" where @ [ Arg ("x", x) ]) @@ fun () ->
  let c = mask_of ~by s where in
  if numel x = 0 then x
  else
    let (D.Any_float w) = Nx_kernel.float_carrier dt in
    let lanes y = across ~by s axes y in
    match D.equal_witness w dt with
    | Some Type.Equal ->
        (* The lanes' operand: [x], or under the mask, stored, oriented, its
           elements outside it [-∞]. *)
        let x =
          match c with
          | None -> x
          | Some c ->
              elementwise ~by w [ Any x; Any c ]
                E.(
                  where (input 1 D.Bool)
                    (orient w scale (operand 0 x))
                    (const w Float.neg_infinity))
        in
        let scale = match c with None -> scale | Some _ -> magnitude scale in
        let d, m = shift ~by w s axes ~scale x in
        let x = match c with None -> x | Some _ -> Donate.donate ~by x in
        let e = elementwise ~by w [ Any x; Any m ] (E.exp d) in
        let sum, () =
          reduce_by ~by s axes [ Any e ] Value.[ Monoid (Sum, 0, w) ]
            (operand 0 e)
        in
        let sum = lanes sum in
        elementwise ~by dt
          (masked c [ Value.Any (Donate.donate ~by e); Any sum ])
          (outside c 2 w 0. E.(operand 0 e / operand 1 sum))
    | None ->
        let d, m = shift ~by w s axes ~scale ?c x in
        (* [exp d], [0] outside the mask, read as operand 2 in the sum and 3
           in the quotient. *)
        let lowest = Float.neg_infinity in
        let sum, () =
          reduce_by ~by s axes
            (masked c [ Value.Any x; Any m ])
            Value.[ Monoid (Sum, 0, w) ]
            (E.exp (outside c 2 w lowest d))
        in
        let sum = lanes sum in
        let e = E.exp (outside c 3 w lowest d) in
        elementwise ~by dt
          (masked c [ Value.Any x; Any m; Any sum ])
          (E.cast dt (outside c 3 w 0. E.(e / operand 2 sum)))

(* [d - log Σ exp d] for [d = scale (x - e)] as {!shift} takes it, the
   sum's exponentials taken in the reduction, computed in [x]'s wide format
   and rounded once. Under [where], [m] and the sum are the held elements',
   each [d] outside the mask is [-∞] in the sum, so that its tangent is
   zero, and the result is [-∞] there, also in a lane that holds a NaN or
   none.

   The bound nx.mli states adds up as {!softmax}'s: [d] carries [u |d|], or
   [3u |d|] under a scale whose magnitude is not a power of two, and the
   sum [s] a relative [(b + ln n + 2E + 1) u], or [(b + 3 ln n + 2E + 1) u],
   [E] {!exp}'s 2 ulps, which [log s] carries as an absolute error; [log]
   adds [(2L + 1) u log s <= (2L + 1) u ln n], [L] its ulps, since
   [1 <= s <= n], and the difference [u |r|] for the result [r]. *)
let log_softmax (type s d) ?(axes = [ -1 ]) ?(scale = 1.) ?where
    (x : (float, s, d) t) : (float, s, d) t =
  let by = "Nx.log_softmax" in
  let x = Donate.read ~by x in
  let s = shape x and dt = dtype x in
  let axes = reduced_axes ~by x (Some axes) in
  Eval.composite ~by (given "where" where @ [ Arg ("x", x) ]) @@ fun () ->
  let c = mask_of ~by s where in
  if numel x = 0 then x
  else
    let (D.Any_float w) = Nx_kernel.float_carrier dt in
    let shifted, m = shift ~by w s axes ~scale ?c x in
    let lowest = Float.neg_infinity in
    let sum, () =
      reduce_by ~by s axes
        (masked c [ Value.Any x; Any m ])
        Value.[ Monoid (Sum, 0, w) ]
        (E.exp (outside c 2 w lowest shifted))
    in
    let sum = across ~by s axes sum in
    elementwise ~by dt
      (masked c [ Value.Any x; Any m; Any sum ])
      (E.cast dt (outside c 3 w lowest E.(shifted - log (operand 2 sum))))

(* [v], an affine operand of a lane normalisation, broadcast to [s]. *)
let affine_operand ~by s v =
  Option.map (fun v -> Eval.broadcast ~by s (Donate.read ~by v)) v

(* [y] in [w], times [g] where given, plus [b] where given, over the loads
   [xs], [g] and [b] read after them, rounded once to [dt]. *)
let affine (type v s) ~by (dt : (float, v) D.t) (w : (float, s) D.t) xs
    (y : (float, s) E.t) g b =
  let k = List.length xs in
  let y, xs, k =
    match g with
    | None -> (y, xs, k)
    | Some g -> (E.(y * at w (operand k g)), xs @ [ Value.Any g ], k + 1)
  in
  let y, xs =
    match b with
    | None -> (y, xs)
    | Some b -> (E.(y + at w (operand k b)), xs @ [ Value.Any b ])
  in
  elementwise ~by dt xs (at dt y)

(* A lane normalisation of [x] in [w] as [run down] computes it, [r_of]
   reading its lane scale [r]. A lane whose squares overflow, or underflow
   so that nothing is left to normalise, is taken of its elements times
   [down], a power of two near the reciprocal of its greatest magnitude,
   which rounds nothing barring underflow, with [eps] times [down²]: a
   normalisation of [x down] is that of [x]. [down] is [1] for a lane
   within [spread_band]'s [lo] and [hi], whose bits are then the unscaled
   ones, and for a lane of zeros. It rises at most to [up], which keeps
   [eps down²] at most [1].

   Eager, the unscaled run comes first, and the lanes are rescued only where
   its [r] says a square overflowed or [v + eps] is [0] ([r] is [0], NaN or
   [∞]), then a magnitude says a scale can help, since a scale costs a [Max]
   pass and the run again. A traced call scales every lane, as {!spread}
   does. *)
let normalised (type s d) ~by w axes ~eps (x : (float, s, d) t) run r_of =
  let s = shape x in
  let lo, hi, _, _, cap = spread_band w in
  let up =
    if eps = 0. then cap
    else
      let _, e = Float.frexp (1. /. Float.sqrt eps) in
      Float.min cap (Float.max 1. (Float.ldexp 1. (e - 1)))
  in
  let lit = E.const w in
  let scaled ~traced =
    let m, () =
      reduce_by ~by s axes
        [ Value.Any (untracked ~by x) ]
        Value.[ Monoid (Max, 0, w) ]
        E.(abs (at w (operand 0 x)))
    in
    let t = operand 0 m in
    let extreme = E.((lit 0. < t && t < lit lo) || lit hi < t) in
    if (not traced) && not (holds ~by m extreme) then None
    else
      let q = E.minimum (exponent_power w t) (lit cap) in
      let down =
        E.(
          where extreme
            (where (lit 0. < q) (minimum (lit 1. / q) (lit up)) (lit up))
            (lit 1.))
      in
      Some (run (Some (elementwise ~by w [ Any m ] down)))
  in
  let always () = Option.get (scaled ~traced:true) in
  match x with
  | Value.Traced _ -> always ()
  | _ -> (
      let plain = run None in
      match r_of plain with
      | Value.Traced _ -> always ()
      | r ->
          let t = operand 0 r in
          let suspect = E.(t = lit 0. || t <> t || t = lit Float.infinity) in
          if not (holds ~by r suspect) then plain
          else Option.value (scaled ~traced:false) ~default:plain)

(* The exponents that bound [w]'s normal floats: each is below [2^emax] and
   at least [2^emin]. *)
let exponent_bounds (type w) (w : (float, w) D.t) =
  match w with D.Float32 -> (128, -126) | _ -> (1024, -1022)

(* [rms_norm] of a traced [x] in [w] in one pass, for [eps] at least
   [2^(emin / 2)]: one loop of two sums of squares, one map of each lane's
   scale, one map of [x] by it and [g]. Tracing cannot branch on a lane's
   values, so where {!normalised} would pass over [x] for its greatest
   magnitude first, the loop sums the squares as they are and scaled by
   [2^-big], where [big] keeps a lane of the greatest floats' squares finite,
   and the scaled sum serves a lane whose plain sum overflowed. The lane's
   [r] is stored times [2^off], which keeps it normal whatever the lane,
   since [eps] bounds it above. The map takes [x r] as [(x (r 2^off)) 2^-off]
   where that product is normal, else as [x r]: either way, the bits of
   [x r]. *)
let rms_one_pass (type s d w) ~by (w : (float, w) D.t) axes ~eps ~n
    (x : (float, s, d) t) g =
  let s = shape x and dt = dtype x in
  let emax, emin = exponent_bounds w in
  let lit = E.const w in
  let pw e = lit (Float.ldexp 1. e) in
  let big = (emax / 2) + int_of_float (Float.ceil (Float.log2 n /. 2.)) + 1 in
  let off = emax / 2 in
  let down = pw (-big) and down2 = pw (-2 * big) in
  let scale_big = pw (off - big) and up = pw off and back = pw (-off) in
  let least = pw (off + emin) in
  let xw = at w (operand 0 x) in
  let s1, (s2, ()) =
    reduce_outs ~by s axes [ Value.Any x ]
      Value.[ Monoid (Sum, 0, w); Monoid (Sum, 1, w) ]
      [| E.any E.(xw * xw); E.any E.(let y = xw * down in y * y) |]
  in
  let v =
    elementwise ~by w [ Any s1; Any s2 ]
      E.(
        let a = operand 0 s1 in
        let big = a = lit Float.infinity in
        (* An unchosen branch reads 1, so its derivative is finite. *)
        let b = where big (operand 1 s2) (lit 1.) in
        where big
          (scale_big * recip (sqrt ((b / lit n) + (lit eps * down2))))
          (up * recip (sqrt ((a / lit n) + lit eps))))
  in
  let v = across ~by s axes v in
  let y =
    E.(
      let vv = operand 1 v in
      let p = xw * vv in
      where (abs p < least) (xw * (vv * back)) (p * back))
  in
  affine ~by dt w [ Value.Any x; Any v ] y g None

(* The arguments of a normalisation as its interface names them. *)
let norm_args ?scale ?shift x =
  given "scale" scale @ given "shift" shift @ [ Eval.Arg ("x", x) ]

(* One reduction of the squares, a map of each lane's scale, then one map
   of [x] by its lane's scale and [scale]: no array of [x]'s size but the
   result, as [normalised] runs it, or {!rms_one_pass} for a traced [x] at
   an [eps] it takes. *)
let rms_norm (type s d) ?(axes = [ -1 ]) ?(eps = 1e-6) ?scale
    (x : (float, s, d) t) : (float, s, d) t =
  let by = "Nx.rms_norm" in
  Eval.composite ~by (norm_args ?scale x) @@ fun () ->
  let x = Donate.read ~by x in
  let s = shape x and dt = dtype x in
  let axes = reduced_axes ~by x (Some axes) in
  if Float.is_nan eps || eps < 0. then
    invalid_argf "%s: eps %a is negative or NaN" by pp_float eps;
  let g = affine_operand ~by s scale in
  if numel x = 0 then x
  else
    let (D.Any_float w) = Nx_kernel.float_carrier dt in
    let n = Float.of_int (reduced_count s axes) in
    let traced = match x with Value.Traced _ -> true | _ -> false in
    let _, emin = exponent_bounds w in
    if traced && eps >= Float.ldexp 1. (emin / 2) then
      rms_one_pass ~by w axes ~eps ~n x g
    else
    let lit = E.const w in
    let lanes y = across ~by s axes y in
    (* [x] at [w], times its lane's [down] as operand 1 where given. *)
    let run down =
      let xs, loads =
        match down with
        | None -> (at w (operand 0 x), [ Value.Any x ])
        | Some dn ->
            let dl = lanes dn in
            (E.(at w (operand 0 x) * operand 1 dl), [ Value.Any x; Any dl ])
      in
      let sum, () =
        reduce_by ~by s axes loads Value.[ Monoid (Sum, 0, w) ] E.(xs * xs)
      in
      let r =
        match down with
        | None ->
            elementwise ~by w [ Any sum ]
              E.(recip (sqrt ((operand 0 sum / lit n) + lit eps)))
        | Some dn ->
            elementwise ~by w [ Any sum; Any dn ]
              E.(
                let dn = operand 1 dn in
                recip (sqrt ((operand 0 sum / lit n) + (lit eps * dn * dn))))
      in
      (xs, loads, r)
    in
    let xs, loads, r =
      normalised ~by w axes ~eps x run (fun (_, _, r) -> r)
    in
    let k = List.length loads in
    let r = lanes r in
    affine ~by dt w (loads @ [ Any r ]) E.(xs * operand k r) g None

(* Three passes over [x], each lane's statistics between them as maps of
   its sums: a sum for the mean [c]; one loop of the two sums of
   [d = x - c] and [d²], whose first corrects [c] by [c₂ = Σ d / n] and
   whose second gives the variance as the kernels' moments do; then one map
   of [((d - c₂) · r) · scale + shift], [r] the lane's [1 / sqrt (v + eps)].
   Correcting the output as well as the variance keeps the error of each
   element in proportion to the lane's spread, whatever its mean: a lane of
   equal elements has [d] equal to [c₂]. Where [d - c₂] is [±0] the result
   is [+0] before the affine, [r] taken as [0] where it is [∞], with the
   tangent of [(d - c₂) · r]. [normalised] runs the statistics. *)
let standardize (type s d) ?(axes = [ -1 ]) ?(eps = 1e-5) ?scale ?shift
    (x : (float, s, d) t) : (float, s, d) t =
  let by = "Nx.standardize" in
  Eval.composite ~by (norm_args ?scale ?shift x) @@ fun () ->
  let x = Donate.read ~by x in
  let s = shape x and dt = dtype x in
  let axes = reduced_axes ~by x (Some axes) in
  if Float.is_nan eps || eps < 0. then
    invalid_argf "%s: eps %a is negative or NaN" by pp_float eps;
  let g = affine_operand ~by s scale and b = affine_operand ~by s shift in
  if numel x = 0 then x
  else
    let (D.Any_float w) = Nx_kernel.float_carrier dt in
    let n = Float.of_int (reduced_count s axes) in
    let lit = E.const w in
    let lanes y = across ~by s axes y in
    (* [x] at [w], times its lane's [down] as operand 1 where given; the
       lane statistics' loads follow. *)
    let run down =
      let xs, loads =
        match down with
        | None -> (at w (operand 0 x), [ Value.Any x ])
        | Some dn ->
            let dl = lanes dn in
            (E.(at w (operand 0 x) * operand 1 dl), [ Value.Any x; Any dl ])
      in
      let k = List.length loads in
      let sum, () =
        reduce_by ~by s axes loads Value.[ Monoid (Sum, 0, w) ] xs
      in
      let c = lanes (elementwise ~by w [ Any sum ] E.(operand 0 sum / lit n)) in
      let d = E.(xs - operand k c) in
      let s1, (s2, ()) =
        reduce_outs ~by s axes (loads @ [ Any c ])
          Value.[ Monoid (Sum, 0, w); Monoid (Sum, 1, w) ]
          [| E.any d; E.any E.(d * d) |]
      in
      let c2 = elementwise ~by w [ Any s1 ] E.(operand 0 s1 / lit n) in
      let variance =
        E.(
          let sq = operand 1 s2 in
          let v = (sq - (operand 0 s1 * operand 2 c2)) / lit n in
          let v = where (v < lit 0.) (lit 0.) v in
          where (sq = lit Float.infinity) sq v)
      in
      let r =
        match down with
        | None ->
            elementwise ~by w [ Any s1; Any s2; Any c2 ]
              E.(recip (sqrt (variance + lit eps)))
        | Some dn ->
            elementwise ~by w [ Any s1; Any s2; Any c2; Any dn ]
              E.(
                let dn = operand 3 dn in
                recip (sqrt (variance + (lit eps * dn * dn))))
      in
      (d, loads, c, c2, r)
    in
    let d, loads, c, c2, r =
      normalised ~by w axes ~eps x run (fun (_, _, _, _, r) -> r)
    in
    let k = List.length loads in
    let c2 = lanes c2 and r = lanes r in
    let c2_at = k + 1 and r_at = k + 2 in
    let q = E.(d - operand c2_at c2) in
    let y =
      E.(
        let r = operand r_at r in
        let finite = where (r = lit Float.infinity) (lit 0.) r in
        where (q = lit 0.) ((q * finite) + lit 0.) (q * r))
    in
    affine ~by dt w (loads @ [ Any c; Any c2; Any r ]) y g b

(* Complex parts *)

let real_by ~by dt z =
  let (Parts (_, part)) = parts ~by z in
  cast_by ~by dt (part 0)

let imag_by ~by dt z =
  let (Parts (_, part)) = parts ~by z in
  cast_by ~by dt (part 1)

let real dt z = real_by ~by:"Nx.real" dt z
let imag dt z = imag_by ~by:"Nx.imag" dt z

(* [body w re im] of [z]'s parts, computed in the wider of [dt] and the
   parts' format, then stored in [dt]. *)
let of_parts (type r s d) ~by (dt : (float, r) D.t) (z : (Complex.t, s, d) t)
    (body : 'w. (float, 'w) D.t -> (float, 'w) E.t -> (float, 'w) E.t -> (float, 'w) E.t) : (float, r, d) t =
  let (Parts (f, part)) = parts ~by z in
  let (D.Any_float w) =
    if D.bits dt > D.bits f then D.Any_float dt
    else D.Any_float f
  in
  let re = part 0 and im = part 1 in
  let v = body w (at w (operand 0 re)) (at w (operand 1 im)) in
  elementwise ~by dt [ Any re; Any im ] (at dt v)

let magnitude_by ~by dt z =
  of_parts ~by dt z (fun w re im -> hypotenuse w re im)

let magnitude dt z = magnitude_by ~by:"Nx.magnitude" dt z

let angle dt z = of_parts ~by:"Nx.angle" dt z (fun _ re im -> E.atan2 im re)

(* The parts [re] and [im] cast to [dt]'s parts, broadcast to [s] and
   assembled as pairs. *)
let paired (type c a d) ~by (dt : (Complex.t, c) D.t) s
    ~(re : (float, a, d) t) ~(im : (float, a, d) t) : (Complex.t, c, d) t =
  let r = Array.length s in
  let (D.Any_float f) = D.part dt in
  let unit = Array.append s [| 1 |] and both = Array.append s [| 2 |] in
  let part x =
    unsqueeze_by ~by ~axes:[ r ] (Eval.broadcast ~by s (cast_by ~by f x))
  in
  let pieces = [ (region unit r 0 1, part re); (region unit r 1 1, part im) ] in
  Eval.owned ~by (Eval.bitcast ~by dt) (assemble ~by f both 0. pieces)

let complex_of (type c a d) ~by (dt : (Complex.t, c) D.t)
    ~(re : (float, a, d) t) ~(im : (float, a, d) t) : (Complex.t, c, d) t =
  let s = Prim.broadcast_shape ~by (shape re) (shape im) in
  Eval.numbered ~by [ Any re; Any im ] @@ fun () -> paired ~by dt s ~re ~im

let complex dt ~re ~im = complex_of ~by:"Nx.complex" dt ~re ~im

(* A complex value's imaginary parts negated: the odd elements of its pairs of
   parts, in one map. Any other value is itself. *)
let conjugate_by ~by x =
  let negated pairs =
    let last = ndim pairs - 1 and e = operand 0 pairs in
    elementwise ~by (dtype pairs) [ Any pairs ]
      E.(where (coord last = const D.Int64 1L) (-e) e)
  in
  if D.is D.Complex (dtype x) then complex_parts ~by negated x
  else begin
    Prim.alive ~by x;
    x
  end

let conjugate x = conjugate_by ~by:"Nx.conjugate" x

(* NaN, [inf] and [-inf] replaced: a float's elements selected in its own dtype,
   so that the others keep their bits, and a complex value's parts each as a
   float's, over its pairs of parts. *)
let nan_to_num (type v s d) ?(nan = 0.) ?posinf ?neginf (x : (v, s, d) t) :
    (v, s, d) t =
  let by = "Nx.nan_to_num" in
  let fill (type w r) (y : (w, r, d) t) : (w, r, d) t =
    let dt = dtype y in
    match D.kind dt with
    | D.Float ->
        let f = D.float_format dt in
        let lit v = E.const dt (D.of_float dt v) in
        let x = operand 0 y in
        let kept =
          if not f.infinities then x
          else
            let big = f.max_finite in
            let high = Option.value posinf ~default:big in
            let low = Option.value neginf ~default:(-.big) in
            E.(
              where
                (x = lit Float.infinity)
                (lit high)
                (where (x = lit Float.neg_infinity) (lit low) x))
        in
        elementwise ~by dt [ Any y ] E.(where (x = x) kept (lit nan))
    | D.Complex | D.Signed | D.Unsigned | D.Boolean ->
        Prim.alive ~by y;
        y
  in
  complex_parts ~by fill x

(* Matrices *)

let matrix ~by x =
  if ndim x < 2 then
    invalid_argf "%s: %a has fewer than two axes" by pp_value x

let matrix_transpose_by ~by x =
  let r = ndim x in
  if r < 2 then begin
    Prim.alive ~by x;
    x
  end
  else
    let p = Array.init r Fun.id in
    p.(r - 2) <- r - 1;
    p.(r - 1) <- r - 2;
    permute ~by p x

let matrix_transpose x = matrix_transpose_by ~by:"Nx.matrix_transpose" x


(* [x] where column - row holds [keep] against [k] over its last two axes, zero
   elsewhere: the last axis is the column, the one before it the row. *)
let triangle ~by keep k x =
  matrix ~by x;
  let dt = dtype x in
  let r = ndim x in
  let column = E.coord (r - 1) and row = E.coord (r - 2) in
  let d = E.(column - row) and kk = i64 k in
  let inside = match keep with `Below -> E.(d <= kk) | `Above -> E.(kk <= d) in
  elementwise ~by dt [ Any x ] E.(where inside (operand 0 x) (const dt (D.zero dt)))

let tril ?(k = 0) x = triangle ~by:"Nx.tril" `Below k x
let triu ?(k = 0) x = triangle ~by:"Nx.triu" `Above k x

(* The diagonal of [x]'s last two axes [m] and [n], [offset] above the main one,
   as a slice of every [n + 1]th element of the two axes merged: a view where
   they merge without a copy. *)
let last_diagonal ~by offset x =
  let s = shape x in
  let r = Array.length s in
  let m = s.(r - 2) and n = s.(r - 1) in
  let count =
    Stdlib.max 0
      (if offset >= 0 then Stdlib.min m (n - offset)
       else Stdlib.min (m + offset) n)
  in
  let start = if count = 0 then 0 else if offset >= 0 then offset else -offset * n in
  let lead = Array.sub s 0 (r - 2) in
  (* The two axes as one: an axis of one element goes by a map, as a reshape
     pairs it, so that a cut of the other stays on the merged axis. *)
  let flat =
    if n = 1 then squeeze_by ~by ~axes:[ r - 1 ] x
    else if m = 1 then squeeze_by ~by ~axes:[ r - 2 ] x
    else Eval.reshape ~by (Array.append lead [| m * n |]) x
  in
  let ranges = Array.append (Array.map whole lead) [| { Nx_array.Move.start; count; step = n + 1 } |] in
  sliced ~by ranges flat

let diagonal_by ~by ?(offset = 0) ?(axis1 = -2) ?(axis2 = -1) x =
  matrix ~by x;
  let a = axis ~by x axis1 and b = axis ~by x axis2 in
  if a = b then invalid_argf "%s: axis1 and axis2 are both %d" by a;
  let rest = List.filter (fun i -> i <> a && i <> b) (List.init (ndim x) Fun.id) in
  let p = Array.of_list (rest @ [ a; b ]) in
  let last_two = Array.for_all2 ( = ) p (Array.init (ndim x) Fun.id) in
  last_diagonal ~by offset (if last_two then x else permute ~by p x)

let diagonal ?offset ?axis1 ?axis2 x =
  diagonal_by ~by:"Nx.diagonal" ?offset ?axis1 ?axis2 x

let trace ?(offset = 0) x =
  let by = "Nx.trace" in
  reduction ~by Sum ~axes:[ -1 ] (diagonal_by ~by ~offset x)

(* The [n × m] value whose [k]th diagonal holds [piece]'s elements, zero
   elsewhere: one assembly into the two axes merged, the diagonal every
   [m + 1]th element of them from its first. *)
let on_diagonal ~by dt n m k piece =
  ignore (contiguous ~by [| n; m |]);
  let start = if k >= 0 then k else -k * m in
  let count = Prim.dim piece 0 in
  let along = { Nx_array.Move.start = (if count = 0 then 0 else start); count; step = m + 1 } in
  let flat = assemble ~by dt [| n * m |] (D.zero dt) [ ([| along |], piece) ] in
  Eval.owned ~by
    (fun flat ->
      if n * m = 1 then unsqueeze_by ~by ~axes:[ 1 ] flat
      else Eval.reshape ~by [| n; m |] flat)
    flat

(* One of [dt] where the column less the row is [k] and zero elsewhere, over
   matrices of shape [s], the last axis the column. *)
let ones_where_k dt ~k s =
  let row = Array.length s - 2 and col = Array.length s - 1 in
  indicator dt E.(coord col - coord row = i64 k)

(* Matrices of [dt] and shape [s] at [p], one where the column less the row
   is [k] and zero elsewhere, the last axis the column: one creation, each
   device of [p] computing its window. *)
let eyes ~by ~k p dt s = leaf ~by p dt s (ones_where_k dt ~k s)

(* One where the column less the row is [k], zero elsewhere. Where [p] cuts no
   axis, the diagonal's ones, made at [p], are written onto zeros there by one
   assembly. Where [p] cuts an axis, each device computes its window from the
   coordinates, since the ones' vector cannot lie at a cut of two axes, and
   the flat's reshape to [n; m] keeps a cut only where the tiles divide both
   extents. On a set without kernels the assembly would be a computation
   there, so the matrix is one creation, which the host makes under every
   interpretation that computes it now. *)
let eye_by ~by ?m ?(k = 0) p dt n =
  let m = Option.value m ~default:n in
  if (not (Devices.whole p)) || Devices.bare p then eyes ~by ~k p dt [| n; m |]
  else begin
    (* The shape is checked first, so that a refused one allocates nothing. *)
    ignore (contiguous ~by [| n; m |]);
    let count =
      Stdlib.max 0
        (if k >= 0 then Stdlib.min n (m - k) else Stdlib.min (n + k) m)
    in
    on_diagonal ~by dt n m k (fill ~by p dt [| count |] (D.one dt))
  end

let eye ?m ?k dt n = eye_by ~by:"Nx.eye" ?m ?k Host.on dt n
let eye_at ?m ?k p dt n = eye_by ~by:"Nx.eye_at" ?m ?k p dt n

let diag ?(k = 0) v =
  let by = "Nx.diag" in
  match ndim v with
  | 2 -> diagonal_by ~by ~offset:k v
  | 1 ->
      let n = dim 0 v + Stdlib.abs k in
      on_diagonal ~by (dtype v) n n k v
  | _ -> invalid_argf "%s: %a is neither a vector nor a matrix" by pp_value v

let dot ?sum a b = Contraction.dot ~by:"Nx.dot" ?sum a b

let vdot_by ~by ?sum a b =
  if numel a <> numel b then
    invalid_argf "%s: %a and %a differ in their number of elements" by pp_value
      a pp_value b;
  let flat x = flat_by ~by x in
  Contraction.matmul ~by ?sum (conjugate_by ~by (flat a)) (flat b)

let vdot ?sum a b =
  let by = "Nx.vdot" in
  Eval.composite ~by [ Arg ("a", a); Arg ("b", b) ] @@ fun () ->
  vdot_by ~by ?sum a b

(* [a × b] along [axis]: component [i] is [a(i+1) b(i+2) - a(i+2) b(i+1)],
   indices mod 3, one map over the six components broadcast back to three.
   Floats to 32 bits compute at float64, where both products are exact, and
   round twice, within one ulp. Float64 takes Kahan's difference of products,
   within 2 ulps (Jeannerod, Louvet and Muller 2013), and the plain difference
   where it is zero or a product is infinite, whose sign and infinity Kahan's
   form would lose. *)
let cross (type v s d) ?(axis = -1) (a : (v, s, d) t) (b : (v, s, d) t) :
    (v, s, d) t =
  let by = "Nx.cross" in
  let dt = dtype a in
  if D.is D.Boolean dt then invalid_argf "%s: %s is not a number" by (D.name dt);
  let s = Prim.broadcast_shape ~by (shape a) (shape b) in
  let r = Array.length s in
  let ax =
    Prim.axis ~by r axis (fun ppf ->
        Format.fprintf ppf "%a and %a" pp_value a pp_value b)
  in
  let own x = ax - (r - ndim x) in
  List.iter
    (fun x ->
      let k = own x in
      if k < 0 || dim k x <> 3 then
        invalid_argf "%s: %a has no 3 elements along axis %d" by pp_value x
          axis)
    [ a; b ];
  Eval.composite ~by [ Arg ("a", a); Arg ("b", b) ] @@ fun () ->
  let component x j =
    let rs = Array.map whole (shape x) in
    rs.(own x) <- { start = j; count = 1; step = 1 };
    Value.Any (Eval.broadcast ~by s (sliced ~by rs x))
  in
  let xs = List.init 3 (component a) @ List.init 3 (component b) in
  let c = E.coord ax in
  let pick k0 k1 k2 =
    E.(where (c = i64 0) (operand k0 a) (where (c = i64 1) (operand k1 a)
      (operand k2 a)))
  in
  (* a(i+1), b(i+2), a(i+2), b(i+1); b's components are operands 3 to 5. *)
  let x = pick 1 2 0 and y = pick 5 3 4 and u = pick 2 0 1 and v = pick 4 5 3 in
  let out : (v, s) E.t =
    match dt with
    | D.Float64 ->
        let w = E.(u * v) in
        let plain = E.((x * y) - w) and inf = E.const D.Float64 Float.infinity in
        let r = E.(fma x y (neg w) + fma (neg u) v w) in
        E.(where (abs w = inf) plain (where (r = const D.Float64 0.) plain r))
    | _ -> (
        match D.kind dt with
        | D.Float ->
            let f e = E.cast D.Float64 e in
            at dt E.((f x * f y) - (f u * f v))
        | _ -> E.((x * y) - (u * v)))
  in
  elementwise ~by dt xs out

(* Familiar products *)

let tensordot ?axes:(pairs = ([ -2; -1 ], [ 0; 1 ])) ?sum a b =
  let by = "Nx.tensordot" in
  let la, lb = pairs in
  if List.length la <> List.length lb then
    invalid_argf "%s: %d axes of %a against %d of %a" by (List.length la)
      pp_value a (List.length lb) pp_value b;
  let la = axes ~by a la and lb = axes ~by b lb in
  List.iter2
    (fun i j ->
      if dim i a <> dim j b then
        invalid_argf "%s: axis %d of %a and axis %d of %a differ" by i
          pp_value a j pp_value b)
    la lb;
  Contraction.along ~by ?sum ~batch:[||]
    ~contracting:(Iarray.of_list (List.combine la lb))
    a b

let inner ?sum a b =
  let by = "Nx.inner" in
  if ndim a = 0 || ndim b = 0 then mul_by ~by a b
  else begin
    if dim (-1) a <> dim (-1) b then
      invalid_argf "%s: the last axes of %a and %a differ" by pp_value a
        pp_value b;
    Contraction.along ~by ?sum ~batch:[||]
      ~contracting:[| (ndim a - 1, ndim b - 1) |]
      a b
  end

let outer a b =
  let by = "Nx.outer" in
  Eval.composite ~by [ Arg ("a", a); Arg ("b", b) ] @@ fun () ->
  mul_by ~by
    (unsqueeze_by ~by ~axes:[ 1 ] (flat_by ~by a))
    (unsqueeze_by ~by ~axes:[ 0 ] (flat_by ~by b))

(* Both operands moved to their axis last, their other axes broadcast, then
   one contraction batched over those: [conjugate a] first, after every
   refusal, since its map consumes [a]. *)
let vecdot ?axis:(along = -1) ?sum a b =
  let by = "Nx.vecdot" in
  let ia = axis ~by a along and ib = axis ~by b along in
  let k = dim ia a in
  if k <> dim ib b then
    invalid_argf "%s: axis %d of %a and of %a differ" by along pp_value a
      pp_value b;
  let others x i =
    Array.of_list (List.filteri (fun j _ -> j <> i) (Array.to_list (shape x)))
  in
  let lead = Prim.broadcast_shape ~by (others a ia) (others b ib) in
  Prim.alive ~by a;
  Prim.alive ~by b;
  let l = Array.length lead in
  let full = Array.append lead [| k |] in
  Eval.composite ~by [ Arg ("a", a); Arg ("b", b) ] @@ fun () ->
  let last x i = Eval.broadcast ~by full (moveaxis_by ~by i (-1) x) in
  Contraction.along ~by ?sum
    ~batch:(Iarray.init l (fun i -> (i, i)))
    ~contracting:[| (l, l) |]
    (last (conjugate_by ~by a) ia)
    (last b ib)

(* The product of [a] and [b] spread over interleaved axes, [a]'s before
   [b]'s in each pair, then merged pair by pair: index [i sb + j] of a pair
   is [a] at [i] times [b] at [j]. An axis of extent [1] in an operand is
   left out of the spread, whose rank is the number of axes of other
   extents in both operands. *)
let kron a b =
  let by = "Nx.kron" in
  let r = Stdlib.max (ndim a) (ndim b) in
  let padded x = Array.append (Array.make (r - ndim x) 1) (shape x) in
  let sa = padded a and sb = padded b in
  let pairs =
    List.concat
      (List.init r (fun i ->
           List.filter
             (fun (ea, eb) -> ea <> 1 || eb <> 1)
             [ (sa.(i), 1); (1, sb.(i)) ]))
  in
  let count = List.length pairs and most = Nx_array.Layout.max_rank in
  if count > most then
    invalid_argf "%s: %a and %a have %d axes of extent other than 1, over %d" by
      pp_value a pp_value b count most;
  (* Each axis of extent [1] in both stays one axis of the spread, so that a cut
     along it stays, while the spread holds no more than [most] axes. *)
  let units =
    List.filter (fun i -> sa.(i) = 1 && sb.(i) = 1) (List.init r Fun.id)
  in
  let kept = count + List.length units <= most in
  (* The spread's slots, each [`A i], [`B i] or, for both of one element, [`Both
     i]. *)
  let slots =
    List.concat
      (List.init r (fun i ->
           if sa.(i) = 1 && sb.(i) = 1 then if kept then [ `Both i ] else []
           else
             (if sa.(i) <> 1 then [ `A i ] else [])
             @ if sb.(i) <> 1 then [ `B i ] else []))
  in
  (* [x], padded to [r] axes, at the slots: its axis [i] at its own slot or at
     [`Both i], and a new axis at the other's. *)
  let at mine x =
    let x = unsqueeze_by ~by ~axes:(List.init (r - ndim x) Fun.id) x in
    let entry = function
      | `Both i -> i
      | `A i -> if mine = `A then i else -1
      | `B i -> if mine = `B then i else -1
    in
    let spread =
      Array.of_list
        (List.map
           (function `Both _ -> 1 | `A i -> sa.(i) | `B i -> sb.(i))
           slots)
    in
    Eval.broadcast ~by spread
      (Eval.mapped ~by (Iarray.of_list (List.map entry slots)) x)
  in
  Eval.composite ~by [ Arg ("a", a); Arg ("b", b) ] @@ fun () ->
  let p = mul_by ~by (at `A a) (at `B b) in
  Eval.owned ~by (Eval.reshape ~by (Array.init r (fun i -> sa.(i) * sb.(i)))) p

let multi_dot xs =
  let by = "Nx.multi_dot" in
  list_named ~by xs @@ fun () -> Contraction.chain ~by xs

(* Linear algebra *)

type triangle = Nx_kernel.triangle = Lower | Upper
type factors = Nx_kernel.factors = Reduced | Complete

let routine ~by l = Eval.eval ~by (Value.Linalg l)

let not_routine ~by x =
  invalid_argf "%s: %a is not float32, float64, complex64 or complex128" by
    pp_value x

(* Refuses a dtype the routines do not take. *)
let routine_dtype ~by x =
  if not (Nx_kernel.full_precision (dtype x)) then not_routine ~by x

(* The float of [x]'s precision, the dtype the routines give a real result
   of [x] in. *)
let real_precision (type v s d) ~by (x : (v, s, d) t) : D.any_float =
  let dt = dtype x in
  match D.kind dt with
  | D.Float when Nx_kernel.full_precision dt -> D.Any_float dt
  | D.Complex -> D.part dt
  | _ -> not_routine ~by x

(* Refuses what is not a batch of matrices of a dtype the routines take. *)
let matrices ~by x =
  matrix ~by x;
  routine_dtype ~by x

(* Refuses [x] unless its matrices are square: its last two axes of one
   extent. *)
let square_shaped ~by x =
  if dim (-1) x <> dim (-2) x then
    invalid_argf "%s: %a is not square" by pp_value x

let square_matrices ~by x =
  matrices ~by x;
  square_shaped ~by x

(* The machine epsilon of the four dtypes the routines take. *)
let epsilon (type v s) (dt : (v, s) D.t) =
  match dt with D.Float32 | D.Complex64 -> 0x1p-23 | _ -> epsilon_float

(* [x]'s batch: its axes before its last two. *)
let batch x = Array.sub (shape x) 0 (ndim x - 2)

(* The first [rows] rows and [cols] columns of [x]'s matrices. *)
let corner ~by rows cols x =
  let s = shape x in
  let r = Array.length s in
  let ranges =
    Array.mapi
      (fun i d ->
        if i = r - 2 then { (whole d) with count = rows }
        else if i = r - 1 then { (whole d) with count = cols }
        else whole d)
      s
  in
  sliced ~by ranges x

(* [x]'s strictly lower triangle, ones on its diagonal, zero above. *)
let unit_lower ~by x =
  let dt = dtype x and r = ndim x in
  let column = E.coord (r - 1) and row = E.coord (r - 2) in
  let lit v = E.const dt v in
  elementwise ~by dt [ Any x ]
    E.(
      where (column < row) (operand 0 x)
        (where (column = row) (lit (D.one dt)) (lit (D.zero dt))))

(* [f] of [x]'s magnitudes, floats of [x]'s precision. *)
let magnitudes (type v s d b) ~by (x : (v, s, d) t)
    (f : 'r. (float, 'r, d) t -> b) : b =
  let dt = dtype x in
  match D.kind dt with
  | D.Float when Nx_kernel.full_precision dt -> f (unary ~by Abs x)
  | D.Complex ->
      let (D.Any_float r) = D.part dt in
      f (magnitude_by ~by r x)
  | _ -> invalid_argf "%s: %s has no magnitudes" by (D.name dt)

(* [a] and [b] with their leading axes broadcast, [b] as columns of [rows]
   rows, and whether [b] is a vector: of one axis fewer than [a], one
   column, whose axis {!back} drops from a result over it. *)
let columns ~by ~rows a b =
  let ra = ndim a and rb = ndim b in
  let vector = rb = ra - 1 in
  if not (vector || rb = ra) then
    invalid_argf "%s: %a is neither a vector nor a matrix against %a" by
      pp_value b pp_value a;
  let b = if vector then unsqueeze_by ~by ~axes:[ ndim b ] b else b in
  if dim (-2) b <> rows then
    invalid_argf "%s: %a has %d rows, not %d" by pp_value b (dim (-2) b) rows;
  let lead = broadcast_all ~by [ batch a; batch b ] in
  let along x =
    Eval.broadcast ~by
      (Array.append lead (Array.sub (shape x) (ndim x - 2) 2))
      x
  in
  (along a, along b, vector)

(* A result over the columns {!columns} gives, in [b]'s form: [x]'s memory,
   which the routine made, held as [x] held it. *)
let back ~by vector x =
  if vector then Eval.owned ~by (squeeze_by ~by ~axes:[ ndim x - 1 ]) x else x

let adjoint ~by x = conjugate_by ~by (matrix_transpose_by ~by x)

(* The routines read the lower triangle. The Hermitian matrix an upper one
   names is the one the lower triangle of [aᴴ] names. *)
let lower_of ~by triangle a =
  match triangle with Lower -> a | Upper -> adjoint ~by a

let cholesky ?(triangle = Lower) a =
  let by = "Nx.cholesky" in
  square_matrices ~by a;
  let a = lower_of ~by triangle a in
  routine ~by (Cholesky { triangle; a })

let qr ?(factors = Reduced) a =
  let by = "Nx.qr" in
  matrices ~by a;
  routine ~by (Qr { factors; a })

let lu a =
  let by = "Nx.lu" in
  matrices ~by a;
  let f, _, perm = routine ~by (Lu a) in
  let m = dim (-2) a and n = dim (-1) a in
  let k = Stdlib.min m n in
  let l = unit_lower ~by (corner ~by m k f) in
  let u = triangle ~by `Above 0 (corner ~by k n f) in
  (perm, l, u)

(* A routine gives a real result in [real_precision], and [cast_by] stores
   it in the caller's [dt], or returns it itself where the two are one. *)

let svd_by ~by ?(factors = Reduced) dt a =
  matrices ~by a;
  let (D.Any_float r) = real_precision ~by a in
  let s, u, vh = routine ~by (Svd { factors; dtype = r; a }) in
  (u, cast_by ~by dt s, vh)

let svd ?factors dt a = svd_by ~by:"Nx.svd" ?factors dt a

let svdvals_by ~by dt a =
  matrices ~by a;
  let (D.Any_float r) = real_precision ~by a in
  cast_by ~by dt (routine ~by (Svd_values { dtype = r; a }))

let svdvals dt a = svdvals_by ~by:"Nx.svdvals" dt a

let eig (type v s c d) (dt : (Complex.t, c) D.t) (a : (v, s, d) t) :
    (Complex.t, c, d) t * (Complex.t, c, d) t =
  let by = "Nx.eig" in
  square_matrices ~by a;
  (* At the complex dtype of [a]'s precision, then stored in [dt]. *)
  let at (type c) (c : (Complex.t, c) D.t) =
    let w, v = routine ~by (Eig { dtype = c; a }) in
    (cast_by ~by dt w, cast_by ~by dt v)
  in
  match dtype a with
  | D.Float32 | D.Complex64 -> at D.Complex64
  | _ -> at D.Complex128

let eigvals (type v s c d) (dt : (Complex.t, c) D.t) (a : (v, s, d) t) :
    (Complex.t, c, d) t =
  let by = "Nx.eigvals" in
  square_matrices ~by a;
  (* As [eig]'s. *)
  let at (type c) (c : (Complex.t, c) D.t) =
    cast_by ~by dt (routine ~by (Eig_values { dtype = c; a }))
  in
  match dtype a with
  | D.Float32 | D.Complex64 -> at D.Complex64
  | _ -> at D.Complex128

let eigh_by ~by ?(triangle = Lower) dt a =
  square_matrices ~by a;
  let (D.Any_float r) = real_precision ~by a in
  let w, v = routine ~by (Eigh { dtype = r; a = lower_of ~by triangle a }) in
  (cast_by ~by dt w, v)

let eigh ?triangle dt a = eigh_by ~by:"Nx.eigh" ?triangle dt a

let eigvalsh ?(triangle = Lower) dt a =
  let by = "Nx.eigvalsh" in
  square_matrices ~by a;
  let (D.Any_float r) = real_precision ~by a in
  let a = lower_of ~by triangle a in
  cast_by ~by dt (routine ~by (Eigh_values { dtype = r; a }))

(* The diagonal of [lu]'s factors, and the function that negates [x] where
   each matrix's rows were interchanged an odd number of times and makes a
   zero [+0]. *)
let pivots ~by a =
  let f, steps, _ = routine ~by (Lu a) in
  (* Step [i] moved a row where its pivot is not [i]. *)
  let last = ndim steps - 1 in
  let moved =
    elementwise ~by D.Bool [ Any steps ] E.(operand 0 steps <> coord last)
  in
  let interchanges = count_by ~by ~axes:[ -1 ] moved in
  let signed x =
    let dt = dtype x in
    let v = operand 0 x and zero = E.const dt (D.zero dt) in
    let odd = E.(operand 1 interchanges mod i64 2 = i64 1) in
    elementwise ~by dt [ Any x; Any interchanges ]
      E.(where (v = zero) zero (where odd (neg v) v))
  in
  (diagonal_by ~by f, signed)

let det a =
  let by = "Nx.det" in
  square_matrices ~by a;
  let d, signed = pivots ~by a in
  signed (reduction ~by Prod ~axes:[ -1 ] d)

(* The logarithms of [x]'s magnitudes, floats of [x]'s precision: a complex
   number's is its logarithm's real part, which forms no [|x|] that could
   overflow. *)
let log_magnitudes (type v s d b) ~by (x : (v, s, d) t)
    (f : 'r. (float, 'r, d) t -> b) : b =
  let dt = dtype x in
  match D.kind dt with
  | D.Float when Nx_kernel.full_precision dt ->
      f (unary ~by Log (unary ~by Abs x))
  | D.Complex ->
      let (D.Any_float r) = D.part dt in
      f (real_by ~by r (unary ~by Log x))
  | _ -> invalid_argf "%s: %s has no magnitudes" by (D.name dt)

let slogdet dt a =
  let by = "Nx.slogdet" in
  square_matrices ~by a;
  let d, signed = pivots ~by a in
  let sign = signed (reduction ~by Prod ~axes:[ -1 ] (unary ~by Sign d)) in
  (* A zero pivot beside an infinite one would sum to NaN. *)
  let singular =
    let dt = dtype sign and v = operand 0 sign in
    E.(v = const dt (D.zero dt))
  in
  let logabs =
    log_magnitudes ~by d (fun l ->
        let l = reduction ~by Sum ~axes:[ -1 ] l in
        let r = dtype l in
        elementwise ~by dt [ Any sign; Any l ]
          (at dt E.(where singular (const r Float.neg_infinity) (operand 1 l))))
  in
  (sign, logabs)

type transpose = Transpose | Adjoint

let solve_triangular ?(triangle = Lower) ?transpose ?(unit_diag = false) a b =
  let by = "Nx.solve_triangular" in
  square_matrices ~by a;
  Eval.composite ~by [ Arg ("a", a); Arg ("b", b) ] @@ fun () ->
  let a, b, vector = columns ~by ~rows:(dim (-1) a) a b in
  let solved adjoint b =
    routine ~by
      (Solve_triangular { triangle; adjoint; unit_diagonal = unit_diag; a; b })
  in
  back ~by vector
    (match transpose with
    | None -> solved false b
    | Some Transpose when D.is D.Complex (dtype a) ->
        (* [aᵀ x = b] is [aᴴ x̄ = b̄], and the kernel solves with [aᴴ]. *)
        conjugate_by ~by (solved true (conjugate_by ~by b))
    | Some (Transpose | Adjoint) -> solved true b)

(* [a]'s rows interchanged by {!lu}, then [L] and [U] solved in turn: the
   factors' two triangles, read from the one matrix. *)
let solve_by ~by a b =
  square_matrices ~by a;
  let f, _, perm = routine ~by (Lu a) in
  let perm = unsqueeze_by ~by ~axes:[ ndim perm ] perm in
  let f, b, vector = columns ~by ~rows:(dim (-1) a) f b in
  let b = take_along ~by (-2) perm b in
  let solved triangle unit_diagonal b =
    routine ~by
      (Solve_triangular { triangle; adjoint = false; unit_diagonal; a = f; b })
  in
  back ~by vector (solved Upper false (solved Lower true b))

let solve a b =
  let by = "Nx.solve" in
  Eval.composite ~by [ Arg ("a", a); Arg ("b", b) ] @@ fun () ->
  solve_by ~by a b

let inv_by ~by a =
  square_matrices ~by a;
  solve_by ~by a (eyes ~by ~k:0 (placement a) (dtype a) (shape a))

let inv a = inv_by ~by:"Nx.inv" a

(* Matrix powers *)

(* [a^n] by repeated squaring: [p] runs through [a^(2^i)], and [acc] gathers
   the [p] of each set bit of [n]. [a] reaches several products only for an
   odd [n] of 3 or more, as [acc] and as [p]; for a negative [n] only the
   inverse reads it. *)
let matrix_power a n =
  let by = "Nx.matrix_power" in
  matrix ~by a;
  square_shaped ~by a;
  if D.is D.Boolean (dtype a) then
    invalid_argf "%s: %a is boolean" by pp_value a;
  if n < 0 then routine_dtype ~by a;
  Prim.alive ~by a;
  Eval.composite ~by [ Arg ("a", a) ] @@ fun () ->
  let k = Stdlib.abs n in
  if n = 0 then
    let s = shape a in
    leaf_beside ~by a (dtype a) s (ones_where_k (dtype a) ~k:0 s)
  else if n = 1 then copy_by ~by a
  else
    let base =
      if n < 0 then inv_by ~by a
      else if k land 1 = 1 then Donate.read ~by a
      else a
    in
    let rec go acc p k =
      let acc =
        if k land 1 = 0 then acc
        else match acc with None -> Some p | Some q -> Some (matmul_by ~by q p)
      in
      let k = k lsr 1 in
      match acc with
      | Some y when k = 0 -> y
      | _ -> go acc (matmul_by ~by p p) k
    in
    go None base k

(* Each magnitude's reciprocal of the singular values or eigenvalues [s]
   where it is above [tol] times its matrix's greatest, zero at or below,
   NaN where it is. *)
let reciprocals ~by ~tol s =
  let s = unary ~by Abs s in
  let top = reduction ~by Max ~axes:[ -1 ] ~keepdims:true s in
  let dt = dtype s in
  let v = operand 0 s and cut = E.(operand 1 top * const dt tol) in
  (* A dropped value's reciprocal reads [1], so that [recip 0] does not reach
     the gradient. *)
  let kept = E.(cut < v) in
  let safe = E.(where kept v (const dt 1.)) in
  elementwise ~by dt [ Any s; Any top ]
    E.(where (v <> v) v (where kept (recip safe) (const dt 0.)))

(* The cutoff of a singular value relative to its matrix's greatest: [rtol],
   by default the dtype's machine epsilon times [max m n]. *)
let cutoff ~by rtol a =
  match rtol with
  | Some rtol ->
      if not (rtol >= 0.) then
        invalid_argf "%s: rtol %a is negative or NaN" by pp_float rtol;
      rtol
  | None ->
      let k = Stdlib.max (dim (-2) a) (dim (-1) a) in
      epsilon (dtype a) *. Float.of_int k

(* [vh]ᴴ [diag d] [u]ᴴ: the matrices whose singular values are [d]. *)
let resynthesise ~by u d vh =
  let scaled = mul_by ~by (adjoint ~by vh) (unsqueeze_by ~by ~axes:[ -2 ] d) in
  matmul_by ~by scaled (adjoint ~by u)

let lstsq (type v s r d) ?rtol (dt : (float, r) D.t) (a : (v, s, d) t)
    (b : (v, s, d) t) =
  let by = "Nx.lstsq" in
  let a = Donate.read ~by a in
  let b = Donate.read ~by b in
  Eval.composite ~by [ Arg ("a", a); Arg ("b", b) ] @@ fun () ->
  matrices ~by a;
  let m = dim (-2) a and n = dim (-1) a in
  let tol = cutoff ~by rtol a in
  let a', b', vector = columns ~by ~rows:m a b in
  let (D.Any_float f) = real_precision ~by a in
  let x, s, rank =
    if Stdlib.min m n = 0 then
      let lead = batch b' in
      let zero x dt s = fill_beside ~by x dt s (D.zero dt) in
      ( zero b' (dtype b') (Array.append lead [| n; dim (-1) b' |]),
        zero a f (Array.append (batch a) [| 0 |]),
        zero a D.Int64 (batch a) )
    else
      let u, s, vh = svd_by ~by f a in
      let d = reciprocals ~by ~tol s in
      let nonzero =
        comparison ~by (Compare Not_equal) d (like ~by d (D.zero (dtype d)))
      in
      let kept = count_by ~by ~axes:[ -1 ] nonzero in
      let failed = truth ~by Max ~axes:[ -1 ] (isnan_by ~by s) in
      let rank = ternary ~by Where failed (like ~by kept (-1L)) kept in
      (* [V (Σ⁺ (Uᴴ b))] rounds less than [b] by the pseudoinverse. *)
      let ub = matmul_by ~by (adjoint ~by u) b' in
      let d = cast_by ~by (dtype a) d in
      let c = mul_by ~by (unsqueeze_by ~by ~axes:[ -1 ] d) ub in
      (matmul_by ~by (adjoint ~by vh) c, s, rank)
  in
  let r = binary ~by (Binary Sub) b' (matmul_by ~by a' x) in
  let residuals =
    magnitudes ~by r (fun r ->
        cast_by ~by dt (reduction ~by Sum ~axes:[ -2 ] (mul_by ~by r r)))
  in
  (back ~by vector x, back ~by vector residuals, rank, cast_by ~by dt s)

let pinv ?rtol ?(hermitian = false) a =
  let by = "Nx.pinv" in
  if hermitian then square_matrices ~by a else matrices ~by a;
  let m = dim (-2) a and n = dim (-1) a in
  let tol = cutoff ~by rtol a in
  if Stdlib.min m n = 0 then
    let dt = dtype a in
    fill_beside ~by a dt (Array.append (batch a) [| n; m |]) (D.zero dt)
  else if hermitian then begin
    let (D.Any_float f) = real_precision ~by a in
    let w, v = eigh_by ~by f a in
    (* An eigenvalue's reciprocal keeps its sign: its magnitude decides. *)
    let kept = reciprocals ~by ~tol w in
    let k = operand 0 kept and dt = dtype a in
    let w' =
      let dropped = E.(k = const f 0.) in
      let safe = E.(where dropped (const f 1.) (operand 1 w)) in
      elementwise ~by dt [ Any kept; Any w ]
        (at dt E.(where dropped k (recip safe)))
    in
    let scaled = mul_by ~by v (unsqueeze_by ~by ~axes:[ -2 ] w') in
    matmul_by ~by scaled (adjoint ~by v)
  end
  else
    let (D.Any_float f) = real_precision ~by a in
    let u, s, vh = svd_by ~by f a in
    resynthesise ~by u (cast_by ~by (dtype a) (reciprocals ~by ~tol s)) vh

(* Norms *)

(* [c · (Σ (m / c)^p)^(1/p)] along [axes], [c] the greatest of the magnitudes
   [m] for a positive [p] and the least for a negative one, so that nothing
   overflows or underflows on the way; [c] itself where it is zero or
   infinite. Of no term the sum is 0, and its power [1/p] is 0 for a positive
   [p] and infinity for a negative one. *)
let power_norm ~by p axes m =
  let sum x = reduction ~by Sum ~axes ~keepdims:true x in
  if List.exists (fun a -> dim a m = 0) axes then
    if p > 0. then sum m else like ~by (sum m) Float.infinity
  else
    let k : Nx_kernel.monoid = if p > 0. then Max else Min in
    let c = reduction ~by k ~axes ~keepdims:true m in
    let dt = dtype m in
    let q = E.(operand 0 m / operand 1 c) in
    let term = if p = 2. then E.(q * q) else E.(q ** const dt p) in
    let s = sum (elementwise ~by dt [ Any m; Any c ] term) in
    let e = operand 1 s and top = operand 0 c in
    let r = if p = 2. then E.sqrt e else E.(e ** const dt (1. /. p)) in
    let held = E.(top = const dt 0. || infinite dt top) in
    elementwise ~by dt [ Any c; Any s ] E.(where held top (top * r))

(* The norm [p] of the vectors of the magnitudes [m] along [axes], kept as
   axes of one. *)
let vector ~by p axes m =
  let sum x = reduction ~by Sum ~axes ~keepdims:true x in
  if p = Float.infinity then reduction ~by Max ~axes ~keepdims:true m
  else if p = Float.neg_infinity then reduction ~by Min ~axes ~keepdims:true m
  else if p = 0. then
    let dt = dtype m and v = operand 0 m in
    let nonzero = E.(cast dt (v <> const dt 0.)) in
    sum (elementwise ~by dt [ Any m ] E.(where (v <> v) v nonzero))
  else if p = 1. then sum m
  else power_norm ~by p axes m

(* Compute formats: a float format and the complex one of its precision. *)
type formats = Formats : (float, 'r) D.t * (Complex.t, 'c) D.t -> formats

(* The formats of the wider of a float [dt]'s compute dtype
   ({!Nx_kernel.float_carrier}) and a complex [c]'s precision. *)
let formats dt c =
  let (D.Any_float w) = Nx_kernel.float_carrier dt in
  if D.bits w > 32 || D.bits c > 64 then Formats (D.Float64, D.Complex128)
  else Formats (D.Float32, D.Complex64)

(* [f w x'] for [w] the wider of [x]'s precision and [dt]'s, and [x'] [x]
   cast to the dtype of its kind of precision [w]: [x] itself where it has
   that dtype. The cast consumes [x], so a caller refuses its arguments
   first. *)
let widened (type v s r d b) ~by (dt : (float, r) D.t) (x : (v, s, d) t)
    (f : 'f 'w 'q. (float, 'f) D.t -> ('w, 'q, d) t -> b) : b =
  let xt = dtype x in
  match D.kind xt with
  | D.Float ->
      let (Formats (w, _)) =
        if D.bits xt = 64 then formats dt D.Complex128
        else formats dt D.Complex64
      in
      f w (cast_by ~by w x)
  | D.Complex ->
      let (Formats (w, c)) = formats dt xt in
      f w (cast_by ~by c x)
  | D.Signed | D.Unsigned | D.Boolean ->
      invalid_argf "%s: %a is neither float nor complex" by pp_value x

let vector_norm dt ?(ord = 2.) ?axes:l ?(keepdims = false) x =
  let by = "Nx.vector_norm" in
  let along =
    match l with None -> List.init (ndim x) Fun.id | Some l -> axes ~by x l
  in
  if Float.is_nan ord then invalid_argf "%s: an order of nan" by;
  (* The greatest or least of no element is undefined: refused where the
     result has an element. *)
  let s = shape x in
  let kept a d = List.mem a along || d > 0 in
  if
    Float.abs ord = Float.infinity
    && List.exists (fun a -> s.(a) = 0) along
    && Array.for_all Fun.id (Array.mapi kept s)
  then
    invalid_argf "%s: an order of %a over %a has no element" by pp_float ord
      pp_value x;
  let y =
    widened ~by dt x (fun _ x ->
        magnitudes ~by x (fun m -> cast_by ~by dt (vector ~by ord along m)))
  in
  if keepdims then y
  else
    let others =
      List.filter (fun a -> not (List.mem a along)) (List.init (ndim x) Fun.id)
    in
    Eval.owned ~by (Eval.mapped ~by (Iarray.of_list others)) y

(* Refuses an order [ord] that takes the greatest or least singular value,
   column or row of a matrix of [x] that has none. *)
let extremes ~by ord x =
  let m = dim (-2) x and n = dim (-1) x in
  let some = Array.for_all (fun d -> d > 0) (batch x) in
  let none what count =
    if some && count = 0 then invalid_argf "%s: %a has no %s" by pp_value x what
  in
  match ord with
  | `Two | `NegTwo -> none "singular value" (Stdlib.min m n)
  | `One | `NegOne -> none "column" n
  | `Inf | `NegInf -> none "row" m
  | `Fro | `Nuc -> ()

(* [y], whose last two axes hold one element each, without them: the map
   that drops them, so that each batch axis keeps its cut. *)
let unbatched ~by y = Eval.mapped ~by (Iarray.init (ndim y - 2) Fun.id) y

(* The norm [ord] of each matrix of [x], of precision [w], its last two axes
   kept of one: computed at [w] and stored in [dt]. *)
let matrix_norms ~by w dt ord x =
  let r = ndim x - 2 and c = ndim x - 1 in
  (* The greatest or least sum of a line's magnitudes, [summed] along it. *)
  let lines k summed chosen =
    let line m = reduction ~by Sum ~axes:[ summed ] ~keepdims:true m in
    let pick m = reduction ~by k ~axes:[ chosen ] ~keepdims:true m in
    magnitudes ~by x (fun m -> cast_by ~by dt (pick (line m)))
  in
  (* [x]'s singular values, a [[…; k; 1]] column, reduced by [k] along it. *)
  let singular k =
    let s = svdvals_by ~by w x in
    let s = unsqueeze_by ~by ~axes:[ -1 ] s in
    cast_by ~by dt (reduction ~by k ~axes:[ r ] ~keepdims:true s)
  in
  match ord with
  | `Fro ->
      magnitudes ~by x (fun m -> cast_by ~by dt (power_norm ~by 2. [ r; c ] m))
  | `One -> lines Max r c
  | `NegOne -> lines Min r c
  | `Inf -> lines Max c r
  | `NegInf -> lines Min c r
  | `Nuc -> singular Sum
  | `Two -> singular Max
  | `NegTwo -> singular Min

let matrix_norm dt ?(ord = `Fro) ?(keepdims = false) x =
  let by = "Nx.matrix_norm" in
  matrix ~by x;
  extremes ~by ord x;
  let y = widened ~by dt x (fun w x -> matrix_norms ~by w dt ord x) in
  if keepdims then y else Eval.owned ~by (unbatched ~by) y

(* Rank and condition *)

(* The singular values above [cutoff rtol] times the greatest counted, or
   [-1] where the greatest is NaN; a narrower float counted at its carrier,
   whose epsilon the default [rtol] scales. [a] reaches one operation, so it is
   consumed; [rtol] is checked before the carrier's cast, which would
   consume it. *)
let matrix_rank (type v s d) ?rtol (a : (v, s, d) t) : d int64_t =
  let by = "Nx.matrix_rank" in
  matrix ~by a;
  ignore (cutoff ~by rtol a);
  let rank (type w r) (a : (w, r, d) t) : d int64_t =
    matrices ~by a;
    let bound = cutoff ~by rtol a in
    if Stdlib.min (dim (-2) a) (dim (-1) a) = 0 then
      fill_beside ~by a D.Int64 (batch a) 0L
    else
      let (D.Any_float f) = real_precision ~by a in
      let s = svdvals_by ~by f a in
      let r = ndim s - 1 in
      let top = reduction ~by Max ~axes:[ r ] ~keepdims:true s in
      let v = operand 0 s and t = operand 1 top in
      let above =
        elementwise ~by D.Int64 [ Any s; Any top ]
          E.(cast D.Int64 (v > const f bound * t))
      in
      let count = reduction ~by Sum ~axes:[ r ] above in
      let top = Eval.mapped ~by (Iarray.init (ndim top - 1) Fun.id) top in
      let c = operand 0 count and t = operand 1 top in
      elementwise ~by D.Int64 [ Any count; Any top ]
        E.(where (t <> t) (i64 (-1)) c)
  in
  match D.kind (dtype a) with
  | D.Float when not (Nx_kernel.full_precision (dtype a)) ->
      let (D.Any_float w) = Nx_kernel.float_carrier (dtype a) in
      rank (cast_by ~by w a)
  | _ -> rank a

(* One where every element of a matrix of [a] is finite, zero elsewhere:
   [x - x] is zero only for a finite [x]. *)
let finite_matrices ~by a =
  let dt = dtype a and x = operand 0 a in
  let held =
    elementwise ~by D.Int64 [ Any a ]
      E.(cast D.Int64 (x - x = const dt (D.zero dt)))
  in
  reduction ~by Min ~axes:[ ndim a - 2; ndim a - 1 ] held

(* Under [`Two] the greatest singular value over the least, infinite where
   the least is zero; under [`One] and [`Inf] the norms of [a] and [inv a]
   multiplied, NaN where [a] holds a value that is not finite, infinite
   where [inv a] is NaN. Each is computed at [widened]'s precision [w] and
   rounded once to [dt]. Only [`Two] reaches one operation, the
   factorisation, so only it consumes an [a] [widened] does not cast. *)
let cond (type v s r d) (dt : (float, r) D.t) ?(p = `Two) (a : (v, s, d) t) :
    (float, r, d) t =
  let by = "Nx.cond" in
  matrix ~by a;
  extremes ~by `Two a;
  if not (D.float_format dt).infinities then
    invalid_argf "%s: %s has no infinity" by (D.name dt);
  if p <> `Two then square_shaped ~by a;
  widened ~by dt a (fun w a ->
      let inf = E.const w Float.infinity in
      match p with
      | `Two ->
          let s = svdvals_by ~by w a in
          let r = ndim s - 1 in
          let top = reduction ~by Max ~axes:[ r ] s
          and bottom = reduction ~by Min ~axes:[ r ] s in
          let t = operand 0 top and b = operand 1 bottom in
          elementwise ~by dt [ Any top; Any bottom ]
            (at dt E.(where (b = const w 0.) inf (t / b)))
      | (`One | `Inf) as ord ->
          let a = Donate.read ~by a in
          let norm x = unbatched ~by (matrix_norms ~by w w ord x) in
          let finite = finite_matrices ~by a in
          let ni = norm (inv_by ~by a) in
          let na = norm a in
          let x = operand 0 na and y = operand 1 ni in
          let held = E.input 2 D.Int64 in
          elementwise ~by dt [ Any na; Any ni; Any finite ]
            (at dt
               E.(
                 where (held = i64 0) (const w Float.nan)
                   (where (y <> y) inf (x * y)))))

(* Order *)

(* [x] along [axis] in the sort order, reversed where [descending], its first
   [k] kept, and their positions. *)
let sorted ~by ?(descending = false) ?k a x =
  Eval.eval ~by (Value.Sort { axis = a; descending; k; x })

let sort ?descending ?axis:(a = -1) x =
  let by = "Nx.sort" in
  sorted ~by ?descending (axis ~by x a) x

let argsort ?descending ?axis:(a = -1) x =
  let by = "Nx.argsort" in
  snd (sorted ~by ?descending (axis ~by x a) x)

let top_k ~k ?axis:(a = -1) x =
  let by = "Nx.top_k" in
  let a = axis ~by x a in
  let n = Prim.dim x a in
  if k < 0 || k > n then
    invalid_argf "%s: k = %d for an axis of %d elements" by k n;
  sorted ~by ~descending:true ~k a x


(* The signed integer of a key's width, with its constants: each made in its
   own dtype, where a cast of an int64 constant would be a node of the key's
   program. *)
type signed = Signed : ('v, 'r) D.t * (int64 -> ('v, 'r) E.t) -> signed

let signed_of_width = function
  | 8 -> Signed (D.Int8, fun v -> E.const D.Int8 (Int64.to_int v))
  | 16 -> Signed (D.Int16, fun v -> E.const D.Int16 (Int64.to_int v))
  | 32 -> Signed (D.Int32, fun v -> E.const D.Int32 (Int64.to_int32 v))
  | _ -> Signed (D.Int64, fun v -> E.const D.Int64 v)

(* The float a key of [w] bits reads [dt]'s values in: [dt] itself at its own
   width, bfloat16 at 16 bits for bfloat16, then float16, float32 and float64.
   float4_e2m1fn's values read as float8_e4m3fn's at 8 bits. *)
let float_of_width (type s) (dt : (float, s) D.t) w =
  match (w, dt) with
  | 16, D.Bfloat16 -> D.Any_float D.Bfloat16
  | 8, D.Float4_e2m1fn -> D.Any_float D.Float8_e4m3fn
  | w, dt when D.bits dt = w -> D.Any_float dt
  | 16, _ -> D.Any_float D.Float16
  | 32, _ -> D.Any_float D.Float32
  | _ -> D.Any_float D.Float64

(* The node of [x]'s key in the unsigned [kd] of [w] bits: an integer's value
   with the sign bit flipped, a float's bits flipped where negative and only its
   sign bit elsewhere, every NaN all ones. *)
let key_node (type v s k r) (dt : (v, s) D.t) (kd : (k, r) D.t) w
    (x : (v, s) E.t) : (k, r) E.t =
  let (Signed (s, int)) = signed_of_width w in
  let sign_bit = Int64.shift_left (-1L) (w - 1) in
  match D.kind dt with
  | D.Unsigned | D.Boolean -> E.cast kd x
  | D.Signed -> E.bitcast kd E.(cast s x lxor int sign_bit)
  | D.Complex -> assert false
  | D.Float ->
      let (D.Any_float f) = float_of_width dt w in
      let v = at f x in
      let i = E.bitcast s v in
      let flip = E.(where (i < int 0L) (int (-1L)) (int sign_bit)) in
      E.bitcast kd E.(where (v <> v) (int (-1L)) (i lxor flip))

let no_complex ~by x =
  if D.is D.Complex (dtype x) then
    invalid_argf "%s: %a: complex numbers have no order key" by pp_value x

let order_key (type k r v s d) (kd : (k, r) D.t) (x : (v, s, d) t) : (k, r, d) t
    =
  let by = "Nx.order_key" in
  let dt = dtype x in
  let w =
    match kd with
    | D.Uint8 -> 8
    | D.Uint16 -> 16
    | D.Uint32 -> 32
    | D.Uint64 -> 64
    | _ ->
        invalid_argf "%s: %s is not uint8, uint16, uint32 or uint64" by
          (D.name kd)
  in
  no_complex ~by x;
  if D.bits dt > w then
    invalid_argf "%s: %s keys are narrower than %s" by (D.name kd) (D.name dt);
  elementwise ~by kd [ Any x ] (key_node dt kd w (operand 0 x))

(* The keys of a dtype: the unsigned integer of the least of 8, 16, 32 and 64
   bits that holds its elements, and its width. A float's key so needs no float
   wider than its own: Metal has no float64. *)
type key = Key : ('k, 'r) D.t * int -> key

let key_of dt =
  match D.bits dt with
  | b when b <= 8 -> Key (D.Uint8, 8)
  | b when b <= 16 -> Key (D.Uint16, 16)
  | b when b <= 32 -> Key (D.Uint32, 32)
  | _ -> Key (D.Uint64, 64)

(* [x]'s keys widened to uint64, which keeps their order and equalities among
   keys of one dtype. *)
let keys64 ~by x =
  let (Key (kd, w)) = key_of (dtype x) in
  elementwise ~by D.Uint64 [ Any x ]
    (E.cast D.Uint64 (key_node (dtype x) kd w (operand 0 x)))

(* Refuses what is not 1-d or 2-d keys. *)
let keyed ~by x =
  let r = ndim x in
  if r <> 1 && r <> 2 then
    invalid_argf "%s: keys %a are neither 1-d nor 2-d" by pp_value x;
  no_complex ~by x

(* Column [j] of the matrix [x], a view. *)
let column ~by j x =
  let n = Prim.dim x 0 in
  let ranges =
    [| whole n; { Nx_array.Move.start = j; count = 1; step = 1 } |]
  in
  squeeze_by ~by ~axes:[ 1 ] (sliced ~by ranges x)

let positions_of ~by x = snd (sorted ~by 0 x)

(* The stable permutation sorting the rows of [keys], one sort per column from
   the last: each keeps the order of the columns after it among its ties. *)
let rows_order ~by keys =
  if ndim keys = 1 then positions_of ~by keys
  else
    let n = Prim.dim keys 0 and w = Prim.dim keys 1 in
    let rec from j p =
      if j < 0 then p
      else
        let q = positions_of ~by (take_axis ~by 0 p (column ~by j keys)) in
        from (j - 1) (take_axis ~by 0 q p)
    in
    if w = 0 then leaf_beside ~by keys D.Int64 [| n |] (E.coord 0)
    else from (w - 2) (positions_of ~by (column ~by (w - 1) keys))

let lexsort keys =
  let by = "Nx.lexsort" in
  let keys = Donate.read ~by keys in
  keyed ~by keys;
  rows_order ~by keys

(* Whether [a] is at most [b]: numbers compare as numbers, every NaN is equal to
   the others and past every number. *)
let at_most a b =
  let number = E.(a <= b) in
  if D.is D.Float (E.dtype b) then E.(number || b <> b) else number

(* [on] where the key [k] comes before the sought key [x] ([`Left]), or before
   or equal to it ([`Right]), and [back] elsewhere. *)
let comes side k x on back =
  match side with
  | `Left -> E.where (at_most x k) back on
  | `Right -> E.where (at_most k x) on back

(* The sought keys [v] in C order, copied where they are not, since each round
   reads them all. Compiled, a copy is its operand. *)
let sought ~by v =
  let v = Donate.read ~by v in
  let l = (Prim.form v).layout in
  if Nx_array.Layout.is_contiguous l then v else copy_by ~by v

(* How many of [m] keys come before each sought key, by halving: the count is
   [p], of shape [lead], or one of the [c - 1] after it. It is past the first
   [half c] of these [c] where the last key they count, at [q = p + half c - 1],
   comes, and a round keeps the others or those. The state is [q], which is the
   count once [c] is 1, so a round is one map. As [p] only grows, by [m] in all
   at most, a compiler can tell that every [q] read is a key's. [compared q] is
   the loads, inputs from 1, and the choice over them of a value where the key
   at [q] comes or another where it doesn't. The counts lie beside [v]. *)
let halved ~by ~beside:v ~m ~lead compared =
  let half c = Int.max 1 (c / 2) in
  let rec round c q =
    if c = 1 then q
    else
      let left = c - half c in
      let plus n = E.(operand 0 q + i64 n) in
      let loads, choose = compared q in
      round left
        (elementwise ~by D.Int64 (Any q :: loads)
           (choose (plus (half left)) (plus (half left - half c))))
  in
  let first = Int64.of_int (half (m + 1) - 1) in
  round (m + 1) (fill_beside ~by v D.Int64 lead first)

(* [halved] among the keys of [s], elements of a 1-d [s] or rows of a 2-d
   one, for each key of [v]. Rows compare as their first column that differs:
   a column's code is 2 where its key comes before, 1 where it is equal and 0
   where it comes after. *)
let search ~by side s v =
  let rows = ndim s = 2 in
  let lead = if rows then [| Prim.dim v 0 |] else shape v in
  let code = E.const D.Uint8 in
  let compared q =
    let k = take_axis ~by 0 q s in
    if not rows then
      ([ Value.Any k; Any v ], comes side (operand 1 k) (operand 2 v))
    else
      let c =
        if Prim.dim s 1 = 0 then fill_beside ~by v D.Uint8 lead 1
        else
          let c =
            let comes side = comes side (operand 0 k) (operand 1 v) in
            elementwise ~by D.Uint8 [ Any k; Any v ]
              (comes `Left (code 2) (comes `Right (code 1) (code 0)))
          in
          let differs =
            elementwise ~by D.Bool [ Any c ] E.(operand 0 c <> code 1)
          in
          let j = arg ~by Max ~axis:1 ~keepdims:true differs in
          squeeze_by ~by ~axes:[ 1 ] (take_along ~by 1 j c)
      in
      let past = match side with `Left -> 1 | `Right -> 0 in
      ([ Any c ], E.where E.(operand 1 c > code past))
  in
  halved ~by ~beside:v ~m:(Prim.dim s 0) ~lead compared

let searchsorted ~side s v =
  let by = "Nx.searchsorted" in
  keyed ~by s;
  if ndim s = 2 && (ndim v <> 2 || Prim.dim v 1 <> Prim.dim s 1) then
    invalid_argf "%s: rows %a sought among rows %a" by pp_value v pp_value s;
  Eval.composite ~by [ Arg ("s", s); Arg ("v", v) ] @@ fun () ->
  search ~by side (Donate.read ~by s) (sought ~by v)

(* [halved] with each probe gathered from its own lane. *)
let searchsorted_along_axis ~axis:a ~side s v =
  let by = "Nx.searchsorted_along_axis" in
  let a = axis ~by s a in
  if ndim v <> ndim s then
    invalid_argf "%s: keys %a sought along lanes of %a of another rank" by
      pp_value v pp_value s;
  no_complex ~by s;
  let off x = Array.mapi (fun i d -> if i = a then 1 else d) (shape x) in
  let b = Prim.broadcast_shape ~by (off s) (off v) in
  let lead = Array.mapi (fun i d -> if i = a then Prim.dim v a else d) b in
  Eval.composite ~by [ Arg ("s", s); Arg ("v", v) ] @@ fun () ->
  let s = Donate.read ~by s and v = sought ~by v in
  let compared q =
    let k = take_along ~by a q s in
    ([ Value.Any k; Any v ], comes side (operand 1 k) (operand 2 v))
  in
  halved ~by ~beside:v ~m:(Prim.dim s a) ~lead compared

(* Counted lengths *)

(* The 0-d [n] read on the host, for the function [by]. *)
let length ~by n = Int64.to_int (Nx_array.get (read ~by n) [||])

let sized ~by = function
  | Some s when s < 0 -> invalid_argf "%s: size %d" by s
  | _ -> ()

type 'd groups = {
  ids : 'd int64_t;
  first : 'd int64_t;
  counts : 'd int64_t;
  count : 'd int64_t;
}

(* The numbering of the rows of the words [k], with [first] and [counts] of
   [size] entries. *)
let numbered ~by size k =
  let ids, first, counts, count =
    Eval.eval ~by (Value.Unique { size; keys = k })
  in
  { ids; first; counts; count }

(* The [size] an unsized {!unique} asks for: past the keys, [first] and
   [counts] are written, at most a byte a row from [n / 16]. *)
let guess n = Int.min n (Int.max 4096 (n / 16))

(* The words of [keys], equal iff the keys are: an [int64] or [uint64] key's
   bits, another's order key. *)
let words (type v s d) ~by (keys : (v, s, d) t) : (int64, D.int64_elt, d) t =
  let rows x = if ndim x = 1 then unsqueeze_by ~by ~axes:[ 1 ] x else x in
  match dtype keys with
  | D.Int64 -> rows keys
  | D.Uint64 -> bitcast D.Int64 (rows keys)
  | _ -> bitcast D.Int64 (rows (keys64 ~by keys))

let unique ?size keys =
  let by = "Nx.unique" in
  let keys = Donate.read ~by keys in
  keyed ~by keys;
  sized ~by size;
  let n = Prim.dim keys 0 in
  let k = words ~by keys in
  match size with
  | Some l -> numbered ~by l k
  | None ->
      let g = numbered ~by (guess n) k in
      let l = length ~by g.count in
      if l > guess n then
        (* More keys: each key's first row is the least row a scatter puts
           at its number, and its count a scatter of ones. *)
        let at = beside keys in
        let rows = arange_by ~by at D.Int64 0 n 1 in
        let none = fill ~by at D.Int64 [| l |] (Int64.of_int n) in
        let ones = Eval.broadcast ~by [| n |] (fill ~by at D.Int64 [||] 1L) in
        let zeros = fill ~by at D.Int64 [| l |] 0L in
        {
          g with
          first = scattered ~by Min g.ids rows none;
          counts = scattered ~by Add g.ids ones zeros;
        }
      else
        (* A copy, so that the [guess n] entries are not kept alive. *)
        let cut x =
          let r = { Nx_array.Move.start = 0; count = l; step = 1 } in
          copy_by ~by (sliced ~by [| r |] x)
        in
        { g with first = cut g.first; counts = cut g.counts }

(* Entry [j] is the number of indices whose run ends at or before [j]. The
   inclusive sum of the counts is each index's end, a scatter adds one at
   each end, and a sum along the result counts them. Past the total every
   run has ended, which gives [n]; an end at [l] or past adds nothing. A
   negative count counts zero.

     counts 2 0 1, size 4:  ends 2 2 3,  added 0 0 2 1,  result 0 0 2 3 *)
let positions_by ~by ?size c =
  if ndim c <> 1 then invalid_argf "%s: %a is not 1-d" by pp_value c;
  integer_or_boolean ~by (dtype c);
  sized ~by size;
  let n = Prim.dim c 0 in
  let ends =
    (* With [size], a count past it reads as [size], which keeps the first
       [size] positions. *)
    let count = E.(maximum (cast D.Int64 (operand 0 c)) (i64 0)) in
    let count =
      match size with Some l -> E.(minimum count (i64 l)) | None -> count
    in
    let ends =
      let prog = P.of_exprs ~ins:[| D.Any (dtype c) |] [| E.any count |] in
      scan_by ~by ~prog (Monoid (Sum, 0, D.Int64)) 0 c
    in
    match size with
    | Some l when l > 0 && Int64.(div max_int (of_int l)) < Int64.of_int n ->
        (* [n] counts of at most [l] can sum past int64's range and wrap
           back into the first [l]. The first end past it is below
           [2^63 + l], exact unsigned; a running unsigned maximum holds
           every later end there, which reads negative and lands nowhere.
           No input a test can hold reaches this: it takes [n * l] past
           [2^63]. *)
        let top = scan_along ~by Max 0 (Eval.bitcast ~by D.Uint64 ends) in
        Eval.bitcast ~by D.Int64 top
    | _ -> ends
  in
  let at = beside c in
  let l =
    match size with
    | Some l -> l
    | None when n = 0 -> 0
    | None ->
        (* The total is the largest end, read unsigned: the ends rise until
           one passes int64's range, and that one wraps below zero, which
           unsigned is past every int64. A total past [max_int] is no
           length. *)
        let top = reduce ~by Max [| 0 |] (Eval.bitcast ~by D.Uint64 ends) in
        let top = Nx_array.get (read ~by top) [||] in
        if Int64.unsigned_compare top (Int64.of_int max_int) > 0 then
          invalid_argf "%s: the counts' sum passes max_int" by;
        Int64.to_int top
  in
  (* The scatter adds into the zeros in place: writing them costs less than
     copying a broadcast 0. *)
  let ones = Eval.broadcast ~by [| n |] (fill ~by at D.Int64 [||] 1L)
  and zeros = Donate.donate ~by (fill ~by at D.Int64 [| l |] 0L) in
  scan_along ~by Sum 0 (scattered ~by Add ends ones zeros)

let positions ?size c = positions_by ~by:"Nx.positions" ?size c

(* The coordinates in the shape [s], of [r > 0] axes, of the position [q], an
   int64 expression, in C order: where the coordinate [axis] reads [j], axis
   [j]'s, [(q / stride) mod extent], or its extent where [q] lies outside
   [0, numel s). A layout's stride of 0, of an axis of one element or of an
   empty shape, and an extent of 0 are held at [1], so no division is by
   zero. *)
let coordinates s ~axis q =
  let r = Array.length s and n = Array.fold_left ( * ) 1 s in
  let strides = Nx_array.Layout.(strides (contiguous (Iarray.of_array s))) in
  let last = i64 (n - 1) and at_j = E.coord axis in
  let outside = E.(q < i64 0 || last < q) in
  let rec pick j =
    let st = i64 (Stdlib.max 1 (Iarray.get strides j))
    and d = i64 (Stdlib.max 1 s.(j)) in
    let at = E.(where outside (i64 s.(j)) (q / st mod d)) in
    if j = r - 1 then at
    else
      let rest = pick (j + 1) in
      E.(where (at_j = i64 j) at rest)
  in
  pick 0

(* The coordinates of [t]'s non-zero elements, a row each: the positions of
   [t] flattened, cut into coordinates by one map over [[k; r]] whose column
   [j] is axis [j]'s. A pad position, [numel t], gives [t]'s extents. [t]
   reaches one operation, so it is consumed. *)
let argwhere_by ~by ?size t =
  let s = shape t and r = ndim t in
  let held =
    elementwise ~by D.Bool [ Any t ] (not_zero (dtype t) (operand 0 t))
  in
  let p = positions_by ~by ?size (flat_by ~by held) in
  let k = Prim.dim p 0 in
  if r = 0 then fill ~by (placement p) D.Int64 [| k; 0 |] 0L
  else
    let rows = Eval.broadcast ~by [| k; r |] (unsqueeze_by ~by ~axes:[ 1 ] p) in
    elementwise ~by D.Int64 [ Any rows ]
      (coordinates s ~axis:1 (operand 0 rows))

let argwhere ?size t = argwhere_by ~by:"Nx.argwhere" ?size t

(* Each axis' coordinates, a column of {!argwhere}'s rows: views of one
   value. *)
let nonzero ?size t =
  let by = "Nx.nonzero" in
  if ndim t = 0 then
    invalid_argf "%s: %a is 0-d; it has no axis to give coordinates along" by
      pp_value t;
  let rows = argwhere_by ~by ?size t in
  List.init (ndim t) (fun j -> slice_by ~by [ A; I j ] rows)

(* [x] flattened, read at the positions where [c] flattened is not zero; a
   pad position, [n], reads zero, which [fill] replaces. *)
let extract ?size ?fill c x =
  let by = "Nx.extract" in
  let n = numel x in
  if numel c <> n then
    invalid_argf "%s: %a and %a differ in their number of elements" by
      pp_value c pp_value x;
  sized ~by size;
  let fill = Option.map (const ~by (dtype x)) fill in
  Prim.alive ~by x;
  Eval.composite ~by [ Arg ("c", c); Arg ("x", x) ] @@ fun () ->
  let held =
    elementwise ~by D.Bool [ Any c ] (not_zero (dtype c) (operand 0 c))
  in
  let p = positions_by ~by ?size (flat_by ~by held) in
  let y = take_axis ~by 0 p (flat_by ~by x) in
  match fill with
  | None -> y
  | Some v ->
      elementwise ~by (dtype x) [ Any p; Any y ]
        E.(where (operand 0 p < i64 n) (operand 1 y) v)

(* One map over [[r] @ shape i] whose row [j] is axis [j]'s coordinates:
   each result a row of it, a view. *)
let unravel_index i s =
  let by = "Nx.unravel_index" in
  Prim.check_shape ~by (Iarray.of_array s);
  let r = Array.length s in
  if r = 0 then begin
    Prim.alive ~by i;
    []
  end
  else
    let si = shape i in
    let wide = Array.append [| r |] si in
    let rows = Eval.broadcast ~by wide (unsqueeze_by ~by ~axes:[ 0 ] i) in
    let y =
      elementwise ~by D.Int64 [ Any rows ]
        (coordinates s ~axis:0 (operand 0 rows))
    in
    List.init r (fun j -> slice_by ~by [ I j ] y)

(* Masks *)

(* [idx] over [x] with each mask's axes merged into one, a mask's entry
   [None]; the merged shape; the masks in order. A mask covers as many axes
   as it has from the next one, so a 0-d mask merges none into a new axis of
   extent [1]. *)
let merged ~by idx x =
  let s = shape x in
  let r = Array.length s in
  let rec go a idx entries dims masks =
    match idx with
    | [] ->
        let rest =
          if a < r then Array.to_list (Array.sub s a (r - a)) else []
        in
        ( List.rev entries,
          Array.of_list (List.rev_append dims rest),
          List.rev masks )
    | N :: idx -> go a idx (Some N :: entries) dims masks
    | M m :: idx ->
        let k = ndim m in
        if a + k > r || Array.sub s a k <> shape m then
          invalid_argf
            "%s: mask %a does not have the shape of %a's axes from %d" by
            pp_value m pp_value x a;
        go (a + k) idx (None :: entries) (numel m :: dims) (m :: masks)
    | e :: idx ->
        let dims = if a < r then s.(a) :: dims else dims in
        go (a + 1) idx (Some e :: entries) dims masks
  in
  go 0 idx [] [] []

(* [entries] with each mask's entry the positions [ps] give it. *)
let rec filled entries ps =
  match (entries, ps) with
  | [], _ -> []
  | Some e :: entries, ps -> e :: filled entries ps
  | None :: entries, p :: ps -> T p :: filled entries ps
  (* [ps] holds one positions per mask. *)
  | None :: _, [] -> assert false

(* Refuses a traced mask, whose count a trace cannot read. *)
let countable (type d) ~by (m : (bool, D.bool_elt, d) t) =
  match m with
  | Value.Traced _ -> Prim.refuse ~by m Count
  | Value.Array _ | Value.Shards _ | Value.Handle _ -> ()

(* Each mask of [idx], last first, with its first axis among [x]'s, where
   [merged_axes], or among the merged axes', and its shape. *)
let mask_axes ~merged_axes idx =
  let rec go a b acc = function
    | [] -> acc
    | N :: idx -> go a b acc idx
    | M m :: idx ->
        go
          (a + ndim m)
          (b + 1)
          (((if merged_axes then b else a), shape m) :: acc)
          idx
    | _ :: idx -> go (a + 1) (b + 1) acc idx
  in
  go 0 0 [] idx

(* [x] at the shape [s], and the masks, after every refusal of [idx]'s:
   [idx]'s other entries are checked against [x] merged, a mask's axis
   whole. *)
let unmasked ~by idx x =
  let entries, _, masks = merged ~by idx x in
  (* Each mask's axes as one, by maps where they hold axes of one element. *)
  let x =
    List.fold_left
      (fun x (a, ms) -> merge_by ~by a ms x)
      x
      (mask_axes ~merged_axes:false idx)
  in
  ignore (picks ~by (List.map (Option.value ~default:A) entries) x);
  index_alive ~by idx;
  Prim.alive ~by x;
  List.iter (countable ~by) masks;
  (entries, x, masks)

let has_mask idx = List.exists (function M _ -> true | _ -> false) idx

(* The data [idx] holds, each entry named by its place in it. *)
let idx_args idx =
  let entry i =
    let name = Printf.sprintf "idx.(%d)" i in
    function
    | T p | D (p, _) -> [ Eval.Arg (name, p) ]
    | M m -> [ Eval.Arg (name, m) ]
    | I _ | L _ | R _ | Rs _ | A | N -> []
  in
  List.concat (List.mapi entry idx)

let slice_entries ~by idx x =
  if not (has_mask idx) then slice_by ~by idx x
  else
    let entries, x, masks = unmasked ~by idx x in
    let ps = List.map (fun m -> positions_by ~by (flat_by ~by m)) masks in
    slice_by ~by (filled entries ps) x

(* Refuses a [v] that fits the selection at no count of its masks: the
   masks' axes, their counts unknown until read, take any extent. *)
let fits_masks ~by entries v x =
  let one = fill ~by (beside x) D.Int64 [| 1 |] 0L in
  let dry = List.map (function Some e -> e | None -> T one) entries in
  let ps = picks ~by dry x in
  let sel = selection x ps in
  let masked = Array.make (Array.length sel) false in
  ignore
    (List.fold_left2
       (fun at e (p, _) ->
         (match e with Some _ -> () | None -> masked.(at) <- true);
         at + Array.length (extents_of p))
       0 entries ps);
  let sv = shape v in
  let rv = Array.length sv and rs = Array.length sel in
  let fits j =
    let d = sel.(rs - rv + j) in
    sv.(j) = 1 || sv.(j) = d || masked.(rs - rv + j)
  in
  if rv > rs || not (List.for_all fits (List.init rv Fun.id)) then
    invalid_argf "%s: %a does not broadcast to the selection of %a" by
      pp_value v pp_value x

(* Whether the data [idx] holds lies whole at [p]. It allocates nothing. *)
let rec entries_whole_at p = function
  | [] -> true
  | (T q | D (q, _)) :: idx -> Eval.whole_at p q && entries_whole_at p idx
  | M m :: idx -> Eval.whole_at p m && entries_whole_at p idx
  | (I _ | L _ | R _ | Rs _ | A | N) :: idx -> entries_whole_at p idx

let slice idx x =
  let by = "Nx.slice" in
  let p = Prim.placement x in
  (* Naming the entries would make a string for each. *)
  if Eval.whole_at p x && entries_whole_at p idx then slice_entries ~by idx x
  else
    match idx_args idx with
    | [] -> slice_entries ~by idx x
    | args ->
        Eval.composite ~by (args @ [ Arg ("x", x) ]) @@ fun () ->
        slice_entries ~by idx x

(* [v] is checked against each mask's count once its positions are read. *)
let set_entries ~by idx v x =
  if not (has_mask idx) then set_by ~by idx v x
  else begin
    Prim.alive ~by v;
    let entries, y, masks = unmasked ~by idx x in
    fits_masks ~by entries v y;
    let ps = List.map (fun m -> positions_by ~by (flat_by ~by m)) masks in
    let y = set_by ~by (filled entries ps) v y in
    Eval.owned ~by
      (fun y ->
        List.fold_left
          (fun y (b, ms) -> spread_by ~by b ms y)
          y
          (mask_axes ~merged_axes:true idx))
      y
  end

let set idx v x =
  let by = "Nx.set" in
  let p = Prim.placement x in
  if Eval.whole_at p x && Eval.whole_at p v && entries_whole_at p idx then
    set_entries ~by idx v x
  else
    Eval.composite ~by (idx_args idx @ [ Arg ("v", v); Arg ("x", x) ])
    @@ fun () -> set_entries ~by idx v x

(* Quantiles and histograms *)

(* One sort; per probability the order statistics around [h = q (n - 1)] and one
   map interpolating between them in the compute dtype. *)
let quantile (type s d) ?axis qs (x : (float, s, d) t) : (float, s, d) t =
  let by = "Nx.quantile" in
  Array.iter
    (fun q ->
      if not (q >= 0. && q <= 1.) then
        invalid_argf "%s: probability %h is outside [0, 1]" by q)
    qs;
  let x, a = along ~by axis x in
  let n = Prim.dim x a in
  if n = 0 then
    invalid_argf "%s: no element along axis %d of %a" by a pp_value x;
  let h = Array.map (fun q -> q *. Float.of_int (n - 1)) qs in
  let lo = Array.map (fun h -> Float.to_int (Float.floor h)) h in
  let hi = Array.map (fun l -> Stdlib.min (l + 1) (n - 1)) lo in
  (* The sort keeps the least elements up to the greatest index read. *)
  let k = 1 + Array.fold_left Stdlib.max 0 hi in
  let s = fst (sorted ~by ~k a x) in
  let here = beside x in
  let index l = vector_at ~by here D.Int64 (Array.map Int64.of_int l) in
  let below = take_axis ~by a (index lo) s
  and above = take_axis ~by a (index hi) s in
  let dt = dtype x in
  let (D.Any_float w) = Nx_kernel.float_carrier dt in
  let along =
    Array.mapi (fun i _ -> if i = a then Array.length qs else 1) (shape x)
  in
  let frac =
    unsqueeze_by ~by
      ~axes:
        (List.filter (fun i -> i <> a) (List.init (Array.length along) Fun.id))
      (vector_at ~by here w (Array.map (fun h -> h -. Float.floor h) h))
  in
  (* The probabilities' axis first, in the operands, so that the result is laid
     out as it is returned. *)
  let first t =
    let r = ndim t in
    permute ~by
      (Array.init r (fun i -> if i = 0 then a else if i <= a then i - 1 else i))
      t
  in
  let lo = at w (operand 0 below) and hi = at w (operand 1 above) in
  let f = operand 2 frac in
  (* [lo + f (hi - lo)]; each end weighed apart where finite ends' difference
     overflows, as between -max_float and max_float; and beside an infinity or a
     NaN [lo + hi], that infinity or NaN, where a fraction rounded to 1 would
     make [(1 - f) lo] [0 × inf]. [v - v] is zero exactly where [v] is
     finite. *)
  let finite v = E.(v - v = const w 0.) in
  let d = E.(hi - lo) in
  let r =
    E.(
      where (finite d)
        (lo + (f * d))
        (where
           (finite lo && finite hi)
           (((const w 1. - f) * lo) + (f * hi))
           (lo + hi)))
  in
  let r = E.(where (f = const w 0. || lo = hi) lo r) in
  elementwise ~by dt
    [ Any (first below); Any (first above); Any (first frac) ]
    (at dt r)

(* The coordinates [dims], checked, lent to the cells' computation, and
   their shape. [others] are the operands besides them, checked alive with
   them. *)
let binned (type s d) ~by others
    (dims : ((float, s, d) t * (float, s, d) t) list) =
  let operands =
    List.concat_map (fun (e, x) -> [ Value.Any e; Value.Any x ]) dims @ others
  in
  alive_all ~by operands;
  let dims = List.map (fun (e, x) -> (Donate.lent e, Donate.lent x)) dims in
  let points =
    match dims with
    | [] -> invalid_argf "%s: no dimension" by
    | (_, x) :: _ -> shape x
  in
  List.iter
    (fun (e, x) ->
      if ndim e <> 1 || Prim.dim e 0 < 2 then
        invalid_argf "%s: edges %a are not 1-d of two or more" by pp_value e;
      if shape x <> points then
        invalid_argf "%s: coordinates %a and %a differ in shape" by pp_value x
          pp_shape points)
    dims;
  (dims, points)

(* Each point's cell, as its flat position among the cells, [-1] for a point
   outside them, and the number of bins along each dimension. A coordinate's
   bin is found by a search among its edges, the last edge folded into the
   last bin and any other point outside sent to [-1]. *)
let cells ~by dims =
  let bin (e, x) =
    let m = Prim.dim e 0 in
    let last =
      Eval.reshape ~by [||]
        (Eval.move ~by (Slice [| { start = m - 1; count = 1; step = 1 } |]) e)
    in
    let found = search ~by `Right e x in
    let last_bin = i64 (m - 2) in
    let j =
      E.(where (operand 1 x = operand 2 last) last_bin (operand 0 found - i64 1))
    in
    elementwise ~by D.Int64 [ Any found; Any x; Any last ]
      E.(where (i64 0 <= j && j <= last_bin) j (i64 (-1)))
  in
  let cell acc (e, x) =
    let nb = Prim.dim e 0 - 1 in
    let b = bin (e, x) in
    let a = operand 0 acc and i = operand 1 b in
    let out = E.(a < i64 0 || i < i64 0) in
    elementwise ~by D.Int64 [ Any acc; Any b ]
      E.(where out (i64 (-1)) ((a * i64 nb) + i))
  in
  let flat =
    match dims with
    | d :: rest -> List.fold_left cell (bin d) rest
    | [] -> assert false
  in
  let bins = Array.of_list (List.map (fun (e, _) -> Prim.dim e 0 - 1) dims) in
  (flat_by ~by flat, bins)

(* The cells' sums of [updates], one per point, by one adding scatter. *)
let tally (type w r d) ~by flat bins (updates : (w, r, d) t) : (w, r, d) t =
  let dt = dtype updates in
  let cells = Array.fold_left ( * ) 1 bins in
  let zeros = fill ~by (beside flat) dt [| cells |] (D.zero dt) in
  let updates = flat_by ~by updates in
  unflat_fresh ~by bins (scattered ~by Add flat updates zeros)

(* The arguments [[ (e1, x1); …; (ed, xd) ]] by those names. *)
let dim_args dims =
  let named k (e, x) =
    let at name = name ^ string_of_int (k + 1) in
    [ Eval.Arg (at "e", e); Eval.Arg (at "x", x) ]
  in
  List.concat (List.mapi named dims)

let histogram dims =
  let by = "Nx.histogram" in
  Eval.composite ~by (dim_args dims) @@ fun () ->
  let dims, _ = binned ~by [] dims in
  let flat, bins = cells ~by dims in
  tally ~by flat bins (fill ~by (placement flat) D.Int64 [| numel flat |] 1L)

let weighted_histogram ~weights dims =
  let by = "Nx.weighted_histogram" in
  Eval.composite ~by (Arg ("weights", weights) :: dim_args dims) @@ fun () ->
  let dims, points = binned ~by [ Value.Any weights ] dims in
  if D.is D.Boolean (dtype weights) then
    invalid_argf "%s: boolean weights %a have no sum" by pp_value weights;
  if shape weights <> points then
    invalid_argf "%s: weights %a for coordinates %a" by pp_value weights
      pp_shape points;
  let flat, bins = cells ~by dims in
  tally ~by flat bins (Donate.lent weights)

(* Whole values and maps on the host *)

let array_equal a b =
  let by = "Nx.array_equal" in
  if not (same_shape a b) then begin
    (* No operation reads [b], so it is checked here. *)
    Prim.alive ~by b;
    fill_beside ~by a D.Bool [||] false
  end
  else truth ~by Min (comparison ~by (Compare Equal) a b)

let map_item f x =
  let by = "Nx.map_item" in
  let vs = Array.map f (Nx_array.to_array (read ~by x)) in
  of_values ~by (dtype x) (shape x) vs

(* Windows and segments *)

let one_hot ~num_classes x =
  let by = "Nx.one_hot" in
  integer ~by (dtype x);
  if num_classes < 0 then invalid_argf "%s: %d classes" by num_classes;
  let s = shape x in
  let r = Array.length s in
  let column = unsqueeze_by ~by ~axes:[ r ] x in
  let x = Eval.broadcast ~by (Array.append s [| num_classes |]) column in
  elementwise ~by D.Uint8 [ Any x ]
    (indicator D.Uint8 E.(cast D.Int64 (operand 0 x) = coord r))

let no_sum (type v s) ~by (dt : (v, s) D.t) =
  if D.is D.Boolean dt then invalid_argf "%s: %s has no sum" by (D.name dt)

(* The extent of a window of [k] taps [dilation] apart: none for no tap. *)
let dilated k dilation = if k = 0 then 0 else (dilation * (k - 1)) + 1

(* The windows along an axis of [n] elements padded by [lo] and [hi]: none
   where the dilated window is longer. *)
let windows_along n (lo, hi) k step dilation =
  let span = dilated k dilation and e = n + lo + hi in
  if e < span then 0 else ((e - span) / step) + 1

(* An optional argument [name] of one entry for each of [k] [axes], by default
   [default] along each. *)
let per_axis ~by ~axes k name default = function
  | None -> Array.make k default
  | Some a when Array.length a <> k ->
      invalid_argf "%s: %d %s for %d %s" by (Array.length a) name k axes
  | Some a -> a

(* The stride, padding and dilation of a window geometry, by default ones and no
   padding. Refuses one other than [K > 0] kernel axes, each with a positive
   size, stride and dilation and a padding of no negative width. *)
let geometry ~by ?stride ?padding ?dilation kernel_size =
  let k = Array.length kernel_size in
  if k = 0 then invalid_argf "%s: kernel_size has no axis" by;
  let entries name default = per_axis ~by ~axes:"kernel axes" k name default in
  let stride = entries "strides" 1 stride in
  let dilation = entries "dilations" 1 dilation in
  let padding = entries "paddings" (0, 0) padding in
  let positive name =
    Array.iter (fun n -> if n < 1 then invalid_argf "%s: %s %d" by name n)
  in
  positive "kernel size" kernel_size;
  positive "stride" stride;
  positive "dilation" dilation;
  Array.iter
    (fun (lo, hi) ->
      if lo < 0 || hi < 0 then invalid_argf "%s: padding (%d, %d)" by lo hi)
    padding;
  (stride, padding, dilation)

let spatial ~by k x =
  if ndim x < k then invalid_argf "%s: %d kernel axes for %a" by k pp_value x

(* The windows of [x]'s last [K] axes as a view of shape
   [[lead…; counts…; kernel_size…]], after padding [x] with zeros, a copy
   where a padding is not zero. *)
let windowed ~by ~kernel_size ~stride ~padding ~dilation x =
  let k = Array.length kernel_size and s = shape x in
  let lead = Array.length s - k in
  let width f =
    Array.mapi (fun a _ -> if a < lead then 0 else f padding.(a - lead)) s
  in
  let xp = padded ~by ~lo:(width fst) ~hi:(width snd) (D.zero (dtype x)) x in
  let ws =
    Iarray.init k (fun i : Nx_array.Move.window ->
        {
          axis = lead + i;
          size = kernel_size.(i);
          step = stride.(i);
          dilation = dilation.(i);
        })
  in
  let y = Eval.move ~by (Window ws) xp in
  (y, Array.sub (shape y) lead k)

let product = Array.fold_left ( * ) 1

let extract_patches ?stride ?padding ?dilation ~kernel_size x =
  let by = "Nx.extract_patches" in
  let stride, padding, dilation =
    geometry ~by ?stride ?padding ?dilation kernel_size
  in
  let k = Array.length kernel_size in
  spatial ~by k x;
  let y, counts = windowed ~by ~kernel_size ~stride ~padding ~dilation x in
  let lead = ndim x - k in
  let taps_first =
    Array.init (lead + (2 * k)) (fun a ->
        if a < lead then a else if a < lead + k then a + k else a - k)
  in
  (* The kernel's axes as one, then the counts', axes of one element by a
     map. *)
  merge_by ~by lead kernel_size
    (merge_by ~by (lead + k) counts (permute ~by taps_first y))

let combine_patches_by ~by ?stride ?padding ?dilation ~output_size ~kernel_size
    p =
  let stride, padding, dilation =
    geometry ~by ?stride ?padding ?dilation kernel_size
  in
  let k = Array.length kernel_size in
  if Array.length output_size <> k then
    invalid_argf "%s: %d output extents for %d kernel axes" by
      (Array.length output_size) k;
  Array.iter
    (fun n -> if n < 0 then invalid_argf "%s: output extent %d" by n)
    output_size;
  let dt = dtype p in
  no_sum ~by dt;
  let r = ndim p in
  if r < 2 then invalid_argf "%s: %a holds no patches" by pp_value p;
  let counts =
    Array.init k (fun i ->
        windows_along output_size.(i) padding.(i) kernel_size.(i) stride.(i)
          dilation.(i))
  in
  let s = shape p in
  if s.(r - 2) <> product kernel_size || s.(r - 1) <> product counts then
    invalid_argf "%s: %a, where the geometry gives patches [%d; %d]" by
      pp_value p (product kernel_size) (product counts);
  let lead = Array.sub s 0 (r - 2) in
  let nl = r - 2 in
  (* [p] as the Padded load's shape, [[lead…; counts…; kernel_size…]]. *)
  let y = spread_by ~by nl kernel_size (spread_by ~by (nl + 1) counts p) in
  let y =
    permute ~by
      (Array.init (nl + (2 * k)) (fun a ->
           if a < nl then a else if a < nl + k then a + k else a - k))
      y
  in
  let pad : Nx_kernel.pad =
    {
      lo =
        Iarray.init (nl + k) (fun a ->
            if a < nl then 0 else fst padding.(a - nl));
      hi =
        Iarray.init (nl + k) (fun a ->
            if a < nl then 0 else snd padding.(a - nl));
      interior = Iarray.init (nl + k) (fun _ -> 0);
      windows =
        Iarray.init k (fun i : Nx_array.Move.window ->
            {
              axis = nl + i;
              size = kernel_size.(i);
              step = stride.(i);
              dilation = dilation.(i);
            });
    }
  in
  let shape = Iarray.of_array (Array.append lead output_size) in
  let (D.Any w) = Nx_kernel.carrier (D.Any dt) in
  let y = cast_by ~by w y in
  let folded = Eval.eval ~by (Value.Fold { shape; pad; x = y }) in
  (* The fold keeps a lone [-0]'s sign; a sum adds from [+0]. *)
  elementwise ~by dt [ Any folded ]
    (at dt E.(operand 0 folded + const w (D.zero w)))

let combine_patches ?stride ?padding ?dilation ~output_size ~kernel_size p =
  let by = "Nx.combine_patches" in
  Eval.composite ~by [ Arg ("p", p) ] @@ fun () ->
  combine_patches_by ~by ?stride ?padding ?dilation ~output_size ~kernel_size p

(* The result of [shape] of a convolution of [x] by [w] that sums no term:
   [init]'s element, its bits kept, or [+0]. One map loads every operand,
   so that it computes where they lie together and a misplaced one raises,
   as an operation reading them would. [x] keeps its batch axis alone, the
   one it shares with the result: a cut of another axis, of an extent the
   result has there by chance, reaches the result through none. *)
let no_term ~by ?init x w shape =
  let dt = dtype x in
  let extra, out =
    match init with
    | None -> ([], const ~by dt (D.zero dt))
    | Some i -> ([ Value.Any i ], E.input 2 dt)
  in
  let loads =
    load_beside ~by ~keep:[ 0 ] x shape
    :: load_beside ~by ~keep:[] w shape
    :: extra
  in
  let ins =
    Iarray.of_list (List.map (fun (Value.Any v) -> D.Any (dtype v)) loads)
  in
  let y, () =
    Eval.eval ~by
      (Value.Map
         {
           layout = contiguous ~by shape;
           prog = P.of_exprs ~ins [| E.any out |];
           outs = Value.[ dt ];
           loads =
             Iarray.of_list (List.map (fun (Value.Any v) -> Value.Plain v) loads);
           at = None;
         })
  in
  y

(* [windows_of]'s one reduction over [loop] of [prog]'s products into
   [into], reshaped to [out]: [x'] through a padded load, [w] broadcast. *)
let depthwise ~by ~loop ~axes ~prog ~pad ~out x' w into =
  let y, () =
    Eval.eval ~by
      (Value.Reduce
         {
           layout = contiguous ~by loop;
           axes;
           prog;
           reductions = Value.[ Monoid (Sum, 0, into) ];
           loads =
             [|
               Padded { x = x'; fill = D.zero (dtype x'); pad };
               Plain (Eval.broadcast ~by loop w);
             |];
             at = None;
         })
  in
  Eval.owned ~by (squeeze_by ~by ~axes:[ Array.length out ]) y

(* The windows of each output channel over [x], [[n; s…; c]], for [w] laid out
   as [[g; oc; ic; k…]] ([g] groups of [oc] output and [ic] input channels),
   [interior] zeros going between [x]'s elements, from [init] broadcast to
   the result. A padding that cuts more than an axis holds leaves it empty,
   with no window. A kernel axis of no tap sums no term: the result is
   [init]'s elements, or [+0], from a map over every operand ([no_term]).

   Unless a group has one input and one output channel, it is one
   contraction of the windows of [x] padded, a copy, as a view
   [[n; t…; g; k…; ic]], with [w] as [[g; oc; k…; ic]], batched over the
   groups, summing the taps then the channels, as the kernel sums its pairs,
   [init] moved to the contraction's result order. With one of each, it is
   one reduction over the loop [[n; t…; g; 1; 1; k…]] that reads [x], its
   channels split into groups, through a padded load whose windows append
   the taps, and sums the taps: into [x]'s dtype without [init], else into
   the carrier, to which one map adds [init] and rounds once, as a
   contraction adds its [init]. A reduction over [oc] channels would read
   [x] broadcast along them: nx.cpu then sums a row of [oc] outputs at a
   time, and a gradient maps over the whole loop. 32 images of
   [28; 28; 1] into 8 channels took 2.9 ms that way on two fudge cores, and
   their weight gradient 3.5, where the contraction takes 0.15 and 0.3. *)
let windows_of ~by ?init ~stride ~lo ~hi ~interior ~dilation x w =
  let dt = dtype x in
  let r = ndim x and kw = shape w in
  let k = r - 2 in
  let g = kw.(0) and oc = kw.(1) and ic = kw.(2) in
  let s = shape x in
  let n = s.(0) and spatial = Array.sub s 1 k in
  let taps = Array.sub kw 3 k in
  let extent i =
    let d = spatial.(i) in
    if d = 0 then 0 else d + (interior.(i) * (d - 1))
  in
  let counts =
    Array.init k (fun i ->
        windows_along (extent i) (lo.(i), hi.(i)) taps.(i) stride.(i)
          dilation.(i))
  in
  let out = Array.concat [ [| n |]; counts; [| g * oc |] ] in
  let init =
    match init with
    | None -> None
    | Some i -> Some (Contraction.init_to ~by out i)
  in
  if Array.mem 0 taps then
    no_term ~by ?init x w out
  else
    let hi =
      Array.init k (fun i -> Stdlib.max hi.(i) (-(extent i + lo.(i))))
    in
    let windows axis =
      Iarray.init k (fun i : Nx_array.Move.window ->
          {
            axis = axis + i;
            size = taps.(i);
            step = stride.(i);
            dilation = dilation.(i);
          })
    in
    let (D.Any acc) = Nx_kernel.carrier (D.Any dt) in
    if ic <> 1 || oc <> 1 then
      (* One group, or one channel a group, comes as a new axis, so that a
         cut of the channels stays on them. *)
      let x' =
        if g = 1 then unsqueeze_by ~by ~axes:[ k + 1 ] x
        else if ic = 1 then unsqueeze_by ~by ~axes:[ k + 2 ] x
        else Eval.reshape ~by (Array.concat [ [| n |]; spatial; [| g; ic |] ]) x
      in
      let around a = Array.concat [ [| 0 |]; a; [| 0; 0 |] ] in
      let xp =
        padded ~by ~interior:(around interior) ~lo:(around lo) ~hi:(around hi)
          (D.zero dt) x'
      in
      (* [[n; t…; g; ic; k…]] to [[n; t…; g; k…; ic]]. *)
      let v = Eval.move ~by (Window (windows 1)) xp in
      let a =
        permute ~by
          (Array.concat
             [
               Array.init (k + 2) Fun.id;
               Array.init k (fun i -> k + 3 + i);
               [| k + 2 |];
             ])
          v
      in
      (* [[g; oc; ic; k…]] to [[g; oc; k…; ic]]. *)
      let b =
        permute ~by
          (Array.concat [ [| 0; 1 |]; Array.init k (fun i -> 3 + i); [| 2 |] ])
          w
      in
      let contracting =
        Iarray.init (k + 1) (fun i -> (k + 2 + i, 2 + i))
      in
      (* [[n; t…; g; oc]] to [[g; n; t…; oc]]. *)
      let init =
        match init with
        | None -> None
        | Some i ->
            let split = Array.concat [ [| n |]; counts; [| g; oc |] ] in
            (* One group comes beside the output channels as a reshape pairs
               them, where the result's channels merge them back. *)
            let i =
              if g = 1 then
                unsqueeze_by ~by ~axes:[ (if oc = 1 then k + 2 else k + 1) ] i
              else if oc = 1 then unsqueeze_by ~by ~axes:[ k + 2 ] i
              else Eval.reshape ~by split i
            in
            Some
              (permute ~by
                 (Array.concat
                    [ [| k + 1 |]; Array.init (k + 1) Fun.id; [| k + 2 |] ])
                 i)
      in
      let y =
        Eval.contract ~by ~batch:[| (k + 1, 0) |] ~contracting
          ~acc:(D.Any acc) dt a b init
      in
      (* [[g; n; t…; oc]] to [[n; t…; g; oc]], then to [out]. *)
      let to_out y =
        let y =
          permute ~by
            (Array.concat
               [ Array.init (k + 1) (fun i -> 1 + i); [| 0; k + 2 |] ])
            y
        in
        if g = 1 then
          squeeze_by ~by ~axes:[ (if oc = 1 then k + 2 else k + 1) ] y
        else if oc = 1 then squeeze_by ~by ~axes:[ k + 2 ] y
        else Eval.reshape ~by out y
      in
      Eval.owned ~by to_out y
    else
      let x' = unsqueeze_by ~by ~axes:[ k + 2; k + 3 ] x in
      (* [a.(i)] along spatial axis [i], zero along the others of [x']. *)
      let spatially a =
        Iarray.init (k + 4) (fun i -> if i >= 1 && i <= k then a.(i - 1) else 0)
      in
      let pad : Nx_kernel.pad =
        {
          lo = spatially lo;
          hi = spatially hi;
          interior = spatially interior;
          windows = windows 1;
        }
      in
      let loop = Array.concat [ [| n |]; counts; [| g; 1; 1 |]; taps ] in
      let term = E.(at acc (E.input 0 dt) * at acc (E.input 1 dt)) in
      let ins = Iarray.of_list [ D.Any dt; D.Any dt ] in
      let prog = P.of_exprs ~ins [| E.any term |] in
      let axes = Iarray.init (k + 1) (fun i -> k + 3 + i) in
      match init with
      | None -> depthwise ~by ~loop ~axes ~prog ~pad ~out x' w dt
      | Some i ->
          let y = depthwise ~by ~loop ~axes ~prog ~pad ~out x' w acc in
          elementwise ~by dt [ Any i; Any y ]
            (at dt E.(at acc (operand 0 i) + operand 1 y))

(* For each spatial axis, the run of values that [padding] keeps: its first
   value and its count, as the interface states them. *)
let run_of padding n k =
  let m = Stdlib.min n k and longest = Stdlib.max n k in
  match padding with
  | `Full -> (0, n + k - 1)
  | `Valid -> (m - 1, longest - m + 1)
  | `Same -> ((if k <= n then (m - 1) / 2 else m / 2), longest)

(* [correlate]'s windows of [x], its batch axes as one, by [kernel] conjugated,
   the result at [out]. *)
let correlated ~by ~ks ~lo ~hi ~out x kernel =
  let kr = Array.length ks in
  let lead = Array.sub out 0 (Array.length out - kr) in
  let w = unsqueeze_by ~by ~axes:[ 0; 1; 2 ] (conjugate_by ~by kernel) in
  (* The batch axes as one, then one channel, axes of one element by maps. *)
  let x = unsqueeze_by ~by ~axes:[ kr + 1 ] (merge_by ~by 0 lead x) in
  let y =
    windows_of ~by ~stride:(Array.make kr 1) ~lo ~hi ~interior:(Array.make kr 0)
      ~dilation:(Array.make kr 1) x w
  in
  Eval.owned ~by
    (fun y -> spread_by ~by 0 lead (squeeze_by ~by ~axes:[ kr + 1 ] y))
    y

(* [x]'s batch axes merged into one, with one channel, convolved by the
   kernel's conjugate as one output and one input channel: value [i] of a
   kept run from [start] reads [x] from [start + i - (k - 1)], which a
   padding of [k - 1 - start] zeros before [x] puts at window [i]. *)
let correlate ?(padding = `Valid) x kernel =
  let by = "Nx.correlate" in
  let dt = dtype x and kr = ndim kernel and r = ndim x in
  if r < kr then
    invalid_argf "%s: %a has fewer axes than the kernel %a" by pp_value x
      pp_value kernel;
  if D.is D.Boolean dt then
    invalid_argf "%s: %s has no products" by (D.name dt);
  let ks = shape kernel and s = shape x in
  if Array.exists (( = ) 0) ks then
    invalid_argf "%s: the kernel %a has an axis of no element" by pp_value
      kernel;
  let lead = Array.sub s 0 (r - kr) and spatial = Array.sub s (r - kr) kr in
  let runs = Array.init kr (fun i -> run_of padding spatial.(i) ks.(i)) in
  let lo = Array.init kr (fun i -> ks.(i) - 1 - fst runs.(i)) in
  let hi =
    Array.init kr (fun i -> snd runs.(i) + ks.(i) - 1 - spatial.(i) - lo.(i))
  in
  let out = Array.append lead (Array.map snd runs) in
  (* Its body reshapes [x] and the kernel: a refusal of an operand derived from
     them names the argument's place. *)
  Eval.composite ~by [ Arg ("x", x); Arg ("kernel", kernel) ] @@ fun () ->
  correlated ~by ~ks ~lo ~hi ~out x kernel

(* Segments and ranges *)

(* What a segment or a range of no row holds: [+0] for [Add], zero for
   [Set], and the least or greatest value in the dtype's order for [Max] and
   [Min]. *)
let identity (type v s) ~by (c : combine) (dt : (v, s) D.t) : v =
  match (c, D.kind dt) with
  | Add, D.Boolean -> invalid_argf "%s: %s has no sum" by (D.name dt)
  | (Set | Add), _ -> D.zero dt
  | Max, D.Complex -> { Complex.re = Float.neg_infinity; im = neg_infinity }
  | Min, D.Complex -> { Complex.re = Float.infinity; im = infinity }
  | Max, _ -> D.min_value dt
  | Min, _ -> D.max_value dt

let rows_of ~by x =
  if ndim x = 0 then invalid_argf "%s: %a has no rows" by pp_value x

(* Raises unless [x]'s rows lie whole on each device, naming the [place]
   that keeps its other cuts. *)
let rows_whole ~by x =
  let p = placement x in
  if Devices.tiles p 0 > 1 then
    let q = Devices.uncut ~axis:0 p in
    invalid_argf "%s: x lies at %a and is read at %a; Nx.place (%a) x" by
      Devices.pp_placement p Devices.pp_placement q Devices.pp_call q

(* A scatter of [x]'s rows, which folds the rows of each device and closes
   them by partials where [ids] and [x] are split along them. *)
let segments_of ~by c ~segments ids x =
  if segments < 0 then invalid_argf "%s: %d segments" by segments;
  rows_of ~by x;
  if ndim ids <> 1 || Prim.dim ids 0 <> Prim.dim x 0 then
    invalid_argf "%s: ids %a for the rows of %a" by pp_value ids pp_value x;
  let dt = dtype x and s = shape x in
  let start = identity ~by c dt in
  let px = placement x in
  let into = Array.mapi (fun a d -> if a = 0 then segments else d) s in
  let into = fill ~by (Devices.uncut ~axis:0 px) dt into start in
  (* With no row or no segment, nothing is scattered. *)
  if s.(0) = 0 || segments = 0 then into
  else
    let idx =
      Eval.broadcast ~by s
        (unsqueeze_by ~by ~axes:(List.init (Array.length s - 1) succ) ids)
    in
    scattered ~by c idx x into

let reduce_segments c ~segments ids x =
  let by = "Nx.reduce_segments" in
  Eval.composite ~by [ Arg ("ids", ids); Arg ("x", x) ] (fun () ->
      segments_of ~by c ~segments ids x)

(* The disjoint sparse table: level [k] holds, at each row, its chunk of [2^k]
   rows combined from that row to the chunk's end, its suffix, and from the
   chunk's start to that row, its prefix. A range from [l] to [r] inclusive,
   [l < r], is answered at the one level where [l] and [r] lie in the two
   halves of one chunk of the next level, the highest bit where they differ:
   [l]'s suffix, then [r]'s prefix. Its bits are so a function of [l], [r]
   and their rows alone. Level [k] comes from level [k - 1]: a first half's
   suffix goes on through the second half's total, the suffix of its first
   row, and a second half's prefix starts from the first half's total, the
   prefix of its last row.

   A state is the arrays [x] holds, of one dtype and shape with their rows
   along the first axis, and [f a b] combines [a]'s rows, the earlier, with
   [b]'s, of equal shapes, into a state of that dtype and shape. Rows are
   padded to whole chunks of the top level by copies of the last row, and
   each gather reads a position clamped into the rows, so that [f] meets only
   combinations of [x]'s rows; no answer reads the padding or a clamped
   position. A range that holds no row is [none]'s. *)
let ranges (type v s d) ~by f ~l ~r (x : (v, s, d) t array)
    (none : (v, s, d) t array) : (v, s, d) t array =
  let n = Prim.dim x.(0) 0 in
  let dt = dtype x.(0) in
  let rows = Array.sub (shape x.(0)) 1 (ndim x.(0) - 1) in
  let take p = Array.map (take_axis ~by 0 p) in
  let where c a b =
    let c = unsqueeze_by ~by ~axes:(List.init (Array.length rows) succ) c in
    Array.map2 (ternary ~by Where c) a b
  in
  (* [f] of [a] and [b] broadcast to one shape: a doubling's one row. *)
  let ( ++ ) a b =
    if same_shape a.(0) b.(0) then f a b
    else
      let s = Prim.broadcast_shape ~by (shape a.(0)) (shape b.(0)) in
      let wide = Array.map (Eval.broadcast ~by s) in
      f (wide a) (wide b)
  in
  let li = operand 0 l and ri = operand 1 r in
  let last = i64 (n - 1) in
  let gl = elementwise ~by D.Int64 [ Any l ] E.(minimum li last)
  and gr =
    elementwise ~by D.Int64 [ Any r ] E.(maximum (operand 0 r) (i64 0))
  in
  let single = elementwise ~by D.Bool [ Any l; Any r ] E.(li = ri) in
  let res = where single (take gr x) none in
  if n < 2 then res
  else
    (* The highest level: the top bit of [n - 1]. *)
    let rec top_bit k n = if n = 1 then k else top_bit (k + 1) (n / 2) in
    let top = top_bit 0 (n - 1) in
    let chunk = 1 lsl top in
    let padded = (n + chunk - 1) / chunk * chunk in
    let full = Array.append [| padded |] rows in
    let pad t =
      let last = Eval.move ~by (Slice (region (shape t) 0 (n - 1) 1)) t in
      let tail = Array.append [| padded - n |] rows in
      assemble ~by dt full (D.zero dt)
        [
          (all_of (shape t), t);
          (region full 0 n (padded - n), Eval.broadcast ~by tail last);
        ]
    in
    let xp = if padded = n then x else Array.map pad x in
    let whole_rows = all_of rows in
    let double k suf pre =
      let h = 1 lsl (k - 1) in
      let blocks = padded / (2 * h) in
      let halves = Array.append [| blocks; 2; h |] rows in
      let part half start count t =
        Eval.move ~by
          (Slice
             (Iarray.append
                [|
                  whole blocks;
                  { start = half; count = 1; step = 1 };
                  { start; count; step = 1 };
                |]
                whole_rows))
          (if h = 1 then
             unsqueeze_by ~by ~axes:[ 2 ]
               (Eval.reshape ~by (Array.append [| blocks; 2 |] rows) t)
           else Eval.reshape ~by halves t)
      in
      let half i =
        Iarray.append
          [| whole blocks; { start = i; count = 1; step = 1 }; whole h |]
          whole_rows
      in
      let joined =
        Array.map2 (fun first second ->
            let y =
              assemble ~by dt halves (D.zero dt)
                [ (half 0, first); (half 1, second) ]
            in
            Eval.reshape ~by full
              (if h = 1 then squeeze_by ~by ~axes:[ 2 ] y else y))
      in
      let p half start count = Array.map (part half start count) in
      ( joined (p 0 0 h suf ++ p 1 0 1 suf) (p 1 0 h suf),
        joined (p 0 0 h pre) (p 0 (h - 1) 1 pre ++ p 1 0 h pre) )
    in
    let rec go k suf pre res =
      let span = i64 (1 lsl k) in
      let here =
        elementwise ~by D.Bool [ Any l; Any r ]
          E.(
            li < ri
            && binary Xor (binary Idiv li span) (binary Idiv ri span) = i64 1)
      in
      let v = take gl suf ++ take gr pre in
      let res = where here v res in
      if k = top then res
      else
        let suf, pre = double (k + 1) suf pre in
        go (k + 1) suf pre res
    in
    go 0 xp xp res

(* [lo] and [hi] checked against [x]'s rows and clipped into [0, n], and each
   range's last row, [hi - 1]. *)
let clipped ~by ~lo ~hi x =
  rows_of ~by x;
  if ndim lo <> 1 || not (same_shape lo hi) then
    invalid_argf "%s: bounds %a and %a, not one of each per range" by pp_value
      lo pp_value hi;
  let n = Prim.dim x 0 in
  let clip b =
    elementwise ~by D.Int64 [ Any b ]
      E.(minimum (maximum (operand 0 b) (i64 0)) (i64 n))
  in
  let l = clip lo and h = clip hi in
  (l, h, elementwise ~by D.Int64 [ Any h ] E.(operand 0 h - i64 1))

(* The value [v] of [dt] at each of [m] ranges of [x]'s row shape, whole
   along the ranges beside [x]'s other cuts: a range's row is read wherever
   the bounds cut the ranges. *)
let per_range ~by x m dt v =
  let at = Devices.uncut ~axis:0 (placement x) in
  fill ~by at dt (Array.append [| m |] (Array.sub (shape x) 1 (ndim x - 1))) v

(* The table over [x] alone, combined by [k]. *)
let fold_ranges ~by k ~l ~r x none =
  let f a b = [| binary ~by (Binary k) a.(0) b.(0) |] in
  (ranges ~by f ~l ~r [| x |] [| none |]).(0)

let ranges_of ~by c ~lo ~hi x =
  let l, h, r = clipped ~by ~lo ~hi x in
  let dt = dtype x and m = Prim.dim lo 0 in
  let start = identity ~by c dt in
  (* An [Add], [Max] or [Min] range has the bits its rows give on one
     device: the sparse table's levels regroup the rows into chunks of up
     to [n], which a cut would split or close by partials. [Set] takes each
     range's last row, a gather that computes where the rows lie. The
     remedy keeps the other axes' cuts, along which each device computes
     its own columns. *)
  (match c with Set -> () | Add | Max | Min -> rows_whole ~by x);
  let empty dt v = per_range ~by x m dt v in
  match c with
  | Set ->
      let some =
        elementwise ~by D.Bool [ Any l; Any h ] E.(operand 0 l < operand 1 h)
      in
      let some = unsqueeze_by ~by ~axes:(List.init (ndim x - 1) succ) some in
      ternary ~by Where some (take_axis ~by 0 r x) (empty dt start)
  | Max -> fold_ranges ~by Maximum ~l ~r x (empty dt start)
  | Min -> fold_ranges ~by Minimum ~l ~r x (empty dt start)
  | Add ->
      (* Narrow floats sum at float32; [+0] then makes a sum of [-0.] terms
         [+0.], as {!sum}'s is. *)
      let (D.Any w) = Nx_kernel.carrier (D.Any dt) in
      let zero = D.zero w in
      let s = fold_ranges ~by Add ~l ~r (cast_by ~by w x) (empty w zero) in
      cast_by ~by dt (Eval.literal ~by ~swapped:false (Binary Add) w s zero)

(* Bounds and rows read as their own values, through a composite. *)
let over_ranges ~by f ~lo ~hi x =
  let lo = Donate.read ~by lo in
  let hi = Donate.read ~by hi in
  let x = Donate.read ~by x in
  Eval.composite ~by [ Arg ("lo", lo); Arg ("hi", hi); Arg ("x", x) ]
    (fun () -> f ~lo ~hi x)

let reduce_ranges c ~lo ~hi x =
  over_ranges ~by:"Nx.reduce_ranges" (ranges_of ~by:"Nx.reduce_ranges" c) ~lo
    ~hi x

(* Moments over ranges. A state is a count [n], its first row [c], half the
   mean [h] of its rows less [c], the sum [S] of their squared deviations,
   and [Z], that sum of the rows times [down], all in the carrier. A finite
   row [t] is [(1, t, 0, 0, 0)], so that each state's shift is a row of it
   (Chan, Golub and LeVeque, 1983, §3: shifting by a data point bounds the
   condition number), and a row that is not finite is [(1, 0, t, 0, 0)]. A
   state [a] then [b] is [n = na + nb], [c = ca], [w = nb / n], half the
   deviation of the means [e = (cb/2 - ca/2) + (hb - ha)], [h = ha + e w],
   [S = (Sa + Sb) + 4 (e w) (e na)] and [Z] as [S] of [e down]. The table
   gives every combine rows, so no count is [0]. Where [ha] or [hb] is not
   finite, [e] is [0] and [h = ha + hb]: the state is NaN or infinite in any
   case, and a zero cotangent through a run that holds such a row, or whose
   [S] overflows, meets no infinite partial. So a range of finite rows has
   its own derivative, whatever the rows outside it hold.

   Overflow. Halves keep [e] and [h] finite up to rows near the greatest
   float of both signs; where [hb - ha] alone overflows, [e] is the
   difference of half the two means, whose rounding is in units of the
   rows' spread there too. A range's [S] is at least each of its runs', so
   [S] is infinite only where the range's own is. There its variance is
   [Z / n] times [up] twice: [down] makes the rows at most [2^480] at
   float64, where the squared deviations of [2^53] rows sum below the
   greatest float, and [Z] is at least [2^-64], past what a term's underflow
   can show. Other ranges read [S] alone, so their bits do not depend on
   [Z]. At float32, [down = 2^-78] makes the rows at most [2^50], [2^24] of
   them sum below [2^126], and [Z] is at least [2^-28].

   Error, to first order in [u], for [k] rows of spread [R] and variance [V],
   counts exact and barring underflow. At a state of height [j] (its children
   at most [j - 1]), [δ = 2 e] errs by [η_j <= 2 a_(j-1) + 4] in units of
   [u R]: [1] for [cb - c], [2 + 2 a_(j-1)] for [νb - νa], [1] for their sum,
   where [ν = 2 h] errs by [a_j]. [ν = νa + δ w] is a convex combination of
   its children's errors plus at most [6 + 1], so [a_j = 7 j]. Each term
   [T = δ² na nb / n] takes [4] relative roundings and [2 δ η na nb / n], and
   the additions take [2] per height. States of one height are disjoint, so
   Cauchy-Schwarz over [Σ T <= S] and [Σ na nb / n <= k / 4] gives
   [(2 D + 4) u S + Σ_j η_j u R √(k S)], and the division [u V]: the variance
   errs by [(2 D + 5) u V + (7 D² - 3 D) u R √V] and the mean by
   [7 D u R + u|μ|]. *)

let moments_of (type s d) ~by ~lo ~hi (x : (float, s, d) t) =
  let l, _, r = clipped ~by ~lo ~hi x in
  rows_whole ~by x;
  let dt = dtype x and m = Prim.dim lo 0 in
  let (D.Any_float w) = Nx_kernel.float_carrier dt in
  let lit = E.const w and input k = E.input k w in
  let finite v = E.(abs v < lit Float.infinity) in
  let half v = E.(v * lit 0.5) in
  (* [2^-s]: [544] at float64, [78] at float32, for the bounds above. *)
  let s = if D.bits w = 64 then 544 else 78 in
  let down = lit (Float.ldexp 1. (-s)) and up = lit (Float.ldexp 1. s) in
  let program ins exprs =
    P.of_exprs
      ~ins:(Iarray.init ins (fun _ -> D.Any w))
      (Iarray.of_array (Array.map E.any exprs))
  in
  let lift =
    let t = input 0 in
    program 1
      [|
        lit 1.;
        E.where (finite t) t (lit 0.);
        E.where (finite t) (lit 0.) t;
        lit 0.;
        lit 0.;
      |]
  in
  let combine =
    let na = input 0 and ca = input 1 and ha = input 2 in
    let sa = input 3 and za = input 4 and nb = input 5 in
    let cb = input 6 and hb = input 7 and sb = input 8 and zb = input 9 in
    let n = E.(na + nb) and held = E.(finite ha && finite hb) in
    let wb = E.(nb / n) in
    let near = E.(half cb - half ca + (hb - ha)) in
    let far = E.(half cb + hb - (half ca + ha)) in
    let e = E.(where held (where (finite near) near far) (lit 0.)) in
    let dw = E.(e * wb) in
    let h = E.(where held (ha + dw) (ha + hb)) in
    (* [e] is [0] in the term that overflows, where [S] is [∞] in any case,
       so that a zero cotangent meets no infinite [e na]. *)
    let fits = finite E.(dw * (e * na)) in
    let ef = E.(where fits e (lit 0.)) in
    let term = E.(ef * wb * (ef * na)) in
    let inf = lit Float.infinity in
    let q = E.(where fits (sa + sb + (lit 4. * term)) inf) in
    let es = E.(e * down) in
    let z = E.(za + zb + (lit 4. * (es * wb * (es * na)))) in
    program 10 [| n; ca; h; q; z |]
  in
  let f a b = maps ~by w 5 combine (Array.append a b) in
  let none = Array.init 5 (fun _ -> per_range ~by x m w 0.) in
  let rows = maps ~by w 5 lift [| cast_by ~by w x |] in
  let state = ranges ~by f ~l ~r rows none in
  (* The mean [c + 2 h], or [2 (c/2 + h)] where [2 h] overflows, NaN of no
     row, and the variance, NaN where the mean is not finite, each rounded
     once to [dt]. *)
  let n = input 0 and c = input 1 and h = input 2 in
  let q = input 3 and z = input 4 in
  let nan = lit Float.nan in
  let near = E.(c + (h + h)) in
  let mean = E.(where (finite near) near (lit 2. * (half c + h))) in
  let mean = E.(where (lit 0. < n) mean nan) in
  let spread = E.(where (finite q) (q / n) (z / n * up * up)) in
  let var = E.(where (finite mean) spread nan) in
  let results =
    P.of_exprs
      ~ins:(Iarray.init 5 (fun _ -> D.Any w))
      [| E.any (E.cast dt mean); E.any (E.cast dt var) |]
  in
  let loads = Iarray.of_array (Array.map (fun v -> Value.Plain v) state) in
  let layout = contiguous ~by (shape state.(0)) in
  let outs = Value.[ dt; dt ] in
  let mean, (var, ()) =
    Eval.eval ~by (Value.Map { layout; prog = results; outs; loads; at = None })
  in
  (mean, var)

let moments_ranges ~lo ~hi x =
  over_ranges ~by:"Nx.moments_ranges" (moments_of ~by:"Nx.moments_ranges") ~lo
    ~hi x

(* Maps over segments

   [map_segments] sorts each group's positions by id, pads each id's run to
   whole blocks of [c] rows, calls [f] once on every block, and gathers each
   position's row of [f]'s result back. A block's pad rows repeat a row the
   block holds, so [f] meets only pairs the per-position map meets: a row of
   zeros is a pair that map never evaluates, where [f] may not be finite.

   The helpers below take a group's ids [[| r; j |]], [r] groups of [j]
   positions, and their rows [[| r; j; row... |]]. [call ~g ~c owners rows] is
   [f]'s result and its row shape, after checking its leading axes. *)

(* A block holds as many rows as its padding allows, up to 16: padding costs at
   most [c - 1] rows per segment, which stay below half the positions. Larger
   blocks read each segment's data fewer times, and 16 rows are the tile a GPU's
   tensor core multiplies at once. gpt-oss-20b's gate and up product of 512
   tokens took 2.9 ms in blocks of 16 on an RTX 5000 Ada, 4.1 ms in blocks of
   32 and 7.5 ms in blocks of 8. *)
let largest_block = 16

(* The rows of a block of [j] positions over [segments] segments, 1 when no
   block of 2 or more keeps the padding below half of them: then each position
   is its own block and nothing is sorted. With as many segments as positions
   no block of 2 or more qualifies, since [2 (c - 1) segments >= 2 j > j];
   deciding it first keeps the product below [30 j]. *)
let block ~segments j =
  let rec go c =
    if c < 2 || 2 * (c - 1) * segments < j then c else go (c / 2)
  in
  if segments >= j then 1 else go largest_block

(* The number of windows of devices that cut [t]'s first axis, which must be
   a position axis. *)
let device_windows ~by what ~positional t =
  List.fold_left
    (fun r (a, n) ->
      if a <> 0 || not positional then
        invalid_argf "%s: %s is split over devices along axis %d" by what a;
      r * n)
    1
    (Devices.cuts (placement t))

(* Per group of [named] along [axes], its first in-range position as a
   position of the group, and whether it has one. [named] has a group's shape,
   [[| r; ... |]] for [r] groups of [j] positions; with no in-range position
   the first is [j], which a gather reads as zero. One maximum finds it: the
   first in-range position has the most positions after it.

   Whether there is one is the maximum of [named] itself. Where every id is
   known in range, as [top_k]'s indices are, a compiler folds that maximum to
   [true], then each selection that reads it, and in blocks of one row nothing
   reads the first.
   Read from the first, it would not fold: a maximum of positions is no
   constant, and it would stay in every operand the selections reach, such as
   the rows of a product in [f], which then cannot stream its matrix. *)
let first_named ~by ~axes named =
  let s = shape named in
  let r = s.(0) in
  let j = numel named / r in
  let last = j - 1 in
  let here = beside named in
  let after =
    spread_by ~by 1
      (Array.sub s 1 (Array.length s - 1))
      (leaf ~by here D.Int64 [| r; j |] E.(i64 last - coord 1))
  in
  let remaining =
    elementwise ~by D.Int64 [ Any named; Any after ]
      E.(where (operand 0 named) (operand 1 after) (i64 (-1)))
  in
  let axes = Iarray.of_list axes in
  let most =
    kept ~by ~keepdims:true s axes (reduce ~by Max axes remaining)
  in
  ( elementwise ~by D.Int64 [ Any most ] E.(i64 last - operand 0 most),
    kept ~by ~keepdims:true s axes (reduce ~by Max axes named) )

(* [owners], in range already: the clamp writes that range into the program,
   where the gathers by them read it. *)
let in_range ~by ~segments owners =
  let last = i64 (segments - 1) in
  elementwise ~by D.Int64 [ Any owners ]
    E.(minimum (maximum (operand 0 owners) (i64 0)) last)

let units t = Array.make (Array.length t) 1

(* [t] with axes of one element appended for each of [row]'s. *)
let by_rows ~by row t =
  unsqueeze_by ~by ~axes:(List.init (Array.length row) (fun i -> ndim t + i)) t

(* Each position its own block. [gs] is a group's positions as axes, [[| r; ...
   |]], and [x] holds their rows in that shape, with an axis of length 1 where
   positions share a row. An out-of-range position keeps its row and takes the
   owner of the first in-range position that reads it. A row that no in-range
   position reads takes the group's first in-range position and its row, or
   zeros. Rows then vary only along the axes [x] varies along: at one token over
   a few experts, every block reads the token's row. *)
let direct ~by ~segments ~call ~named ~gs ids x =
  let r = Prim.dim ids 0 and j = Prim.dim ids 1 in
  let n = Array.length gs in
  let lead = Array.sub (shape x) 0 n in
  let row = Array.sub (shape x) n (ndim x - n) in
  let where c a b = ternary ~by Where c a b in
  let inner = List.init (n - 1) succ in
  let varies = List.exists (fun a -> lead.(a) > 1) inner in
  let shared = List.filter (fun a -> lead.(a) = 1 && gs.(a) > 1) inner in
  let at, any = first_named ~by ~axes:[ 1 ] named in
  let id = take_along ~by 1 at ids in
  (* [r; j] and a group's axes [gs], each other's, by {!spread_by} and
     {!merge_by}, so that the group axis keeps its cut. *)
  let rest = Array.sub gs 1 (n - 1) in
  let per_group t =
    if n = 1 then squeeze_by ~by ~axes:[ 1 ] t
    else unsqueeze_by ~by ~axes:(List.init (n - 2) (fun i -> i + 2)) t
  in
  let by_row t = by_rows ~by row t in
  let owners, read =
    if not varies then (where named ids id, per_group any)
    else if shared = [] then (where named ids id, spread_by ~by 1 rest named)
    else
      let at_row, read =
        first_named ~by ~axes:shared (spread_by ~by 1 rest named)
      in
      let flat t = merge_by ~by 1 rest (Eval.broadcast ~by gs t) in
      let owner = take_along ~by 1 (flat at_row) ids in
      (where named ids (where (flat read) owner id), read)
  in
  let fallback =
    if not varies then scalar_beside ~by x (dtype x) (D.zero (dtype x))
    else
      let rows =
        merge_by ~by 1 rest (Eval.broadcast ~by (Array.append gs row) x)
      in
      per_group
        (take_along ~by 1
           (Eval.broadcast ~by (Array.append [| r; 1 |] row) (by_row at))
           rows)
  in
  let rows = where (by_row read) x fallback in
  let y, out =
    call ~g:(r * j) ~c:1
      (merge_by ~by 0 [| r; j |] (in_range ~by ~segments owners))
      (unsqueeze_by ~by ~axes:[ 1 ]
         (merge_by ~by 0 gs (Eval.broadcast ~by (Array.append gs row) rows)))
  in
  (spread_by ~by 0 [| r; j |] (squeeze_by ~by ~axes:[ 1 ] y), out)

(* Each group's positions sorted by id into blocks of [c] rows. *)
let grouped ~by ~segments ~c ~call ~named ids x =
  let r = Prim.dim ids 0 and j = Prim.dim ids 1 in
  let row = Array.sub (shape x) 2 (ndim x - 2) in
  let where c a b = ternary ~by Where c a b in
  (* The counters lie where [ids] lies, whole on each of its devices, and
     values of [r] rows as [ids]'s rows do, so that a scatter into one reads
     [ids]'s rows where they lie. *)
  let here = beside ids in
  let by_rows = Devices.uncut ~axis:1 (placement ids) in
  let int64 v = fill ~by here D.Int64 [||] (Int64.of_int v) in
  let along t p = take_along ~by 1 p t in
  let arith2 f a b =
    elementwise ~by D.Int64 [ Any a; Any b ] (f (operand 0 a) (operand 1 b))
  in
  let iota n step = leaf ~by here D.Int64 [| n |] E.(coord 0 * i64 step) in
  let at, any = first_named ~by ~axes:[ 1 ] named in
  let id = along ids at in
  (* Out-of-range positions sort last, as segment [segments], and take no
     slot. *)
  let key = where named ids (int64 segments) in
  let order = snd (sorted ~by 1 key) in
  (* Each segment's run in sorted order, [[| r; segments |]]: its length, first
     position, and slots padded to whole blocks. *)
  let count =
    scattered ~by ~axis:1 Add key
      (fill ~by by_rows D.Int64 [| r; j |] 1L)
      (fill ~by by_rows D.Int64 [| r; segments |] 0L)
  in
  let sub = arith2 E.( - ) in
  let first = sub (scan_along ~by Sum 1 count) count in
  let padded =
    let carry = i64 (c - 1) in
    elementwise ~by D.Int64 [ Any count ]
      E.(binary Idiv (operand 0 count + carry) (i64 c) * i64 c)
  in
  let ends = scan_along ~by Sum 1 padded in
  let starts = sub ends padded in
  (* Blocks: a bound of the padded runs, whatever the ids. *)
  let blocks = (j + (Stdlib.min segments j * (c - 1)) + c - 1) / c in
  let slots = blocks * c in
  (* A block's owner is the number of runs that end at or before its first slot;
     a block past the last run takes the fallback id. *)
  let ended =
    let s3 = [| r; blocks; segments |] in
    let e = Eval.broadcast ~by s3 (unsqueeze_by ~by ~axes:[ 1 ] ends) in
    let b =
      Eval.broadcast ~by s3 (unsqueeze_by ~by ~axes:[ 0; 2 ] (iota blocks c))
    in
    fst
      (reduce_by ~by s3 [| 2 |] [ Any e; Any b ]
         Value.[ Monoid (Sum, 0, D.Int64) ]
         E.(where (operand 0 e <= operand 1 b) (i64 1) (i64 0)))
  in
  let owners =
    in_range ~by ~segments
      (where
         (elementwise ~by D.Bool [ Any ended ]
            E.(operand 0 ended < i64 segments))
         ended id)
  in
  let slot_owner =
    merge_by ~by 1 [| blocks; c |]
      (Eval.broadcast ~by [| r; blocks; c |]
         (unsqueeze_by ~by ~axes:[ 2 ] owners))
  in
  (* A slot past its run repeats the run's last row, which its block holds. *)
  let offset =
    sub
      (Eval.reshape ~by [| 1; slots |] (iota slots 1))
      (along starts slot_owner)
  in
  let held =
    arith2
      (fun o n -> E.(minimum o (n - i64 1)))
      offset (along count slot_owner)
  in
  let position = along order (arith2 E.( + ) (along first slot_owner) held) in
  let position = where any position (int64 (-1)) in
  let by_row t = Eval.reshape ~by (Array.append (shape t) (units row)) t in
  let rows =
    along x
      (Eval.broadcast ~by
         (Array.append [| r; slots |] row)
         (by_row position))
  in
  let y, out =
    call ~g:(r * blocks) ~c
      (merge_by ~by 0 [| r; blocks |] owners)
      (Eval.reshape ~by (Array.append [| r * blocks; c |] row) rows)
  in
  (* Each position's slot: its run's first slot and its rank in the run, and -1
     out of range, which a gather reads as zero. *)
  let rank =
    scattered ~by ~unique:true ~axis:1 Set order
      (Eval.broadcast ~by [| r; j |] (iota j 1))
      (fill ~by by_rows D.Int64 [| r; j |] 0L)
  in
  let slot = arith2 E.( + ) (along starts key) (sub rank (along first key)) in
  let slot = where named slot (int64 (-1)) in
  let by_out t = Eval.reshape ~by (Array.append (shape t) (units out)) t in
  ( along
      (Eval.reshape ~by (Array.append [| r; slots |] out) y)
      (Eval.broadcast ~by (Array.append [| r; j |] out) (by_out slot)),
    out )

(* [t], whose first axes are the ids' shape [s], with those as [r] groups of
   [j], [[| r; j |]], and back: axes of one element by maps, so that a cut of
   the ids' first axis stays on the groups' axis. *)
let to_groups ~by r s t =
  if Array.length s = 0 then unsqueeze_by ~by ~axes:[ 0; 1 ] t
  else
    let inner =
      Array.append [| s.(0) / r |] (Array.sub s 1 (Array.length s - 1))
    in
    merge_by ~by 1 inner (spread_by ~by 0 [| r; s.(0) / r |] t)

let of_groups ~by r s t =
  if Array.length s = 0 then squeeze_by ~by ~axes:[ 0; 1 ] t
  else
    let inner =
      Array.append [| s.(0) / r |] (Array.sub s 1 (Array.length s - 1))
    in
    merge_by ~by 0 [| r; s.(0) / r |] (spread_by ~by 1 inner t)

let map_segments_of ~by ~segments ids f x =
  if segments < 0 then invalid_argf "%s: %d segments" by segments;
  let s = shape ids and xs = shape x in
  let ns = Array.length s in
  if
    Array.length xs < ns
    || not (Array.for_all2 (fun d e -> d = e || d = 1) (Array.sub xs 0 ns) s)
  then
    invalid_argf "%s: %a does not broadcast to the ids %a" by pp_value x
      pp_value ids;
  let row = Array.sub xs ns (Array.length xs - ns) in
  let positional = ns > 0 in
  let windows =
    match
      ( device_windows ~by "ids" ~positional ids,
        device_windows ~by "x" ~positional x )
    with
    | 1, r | r, 1 -> r
    | a, b when a = b -> a
    | a, b -> invalid_argf "%s: ids are split in %d windows and x in %d" by a b
  in
  (* A group is a device's positions where the windows hold equal counts.
     Where they don't, as five rows over two devices, windows differ by one
     index, so the only equal groups that each lie on one device are the
     indices. [f]'s blocks, cut as the groups are, then lie on their
     positions' devices only where a block is an index: one position each. *)
  let r =
    if windows = 1 || s.(0) mod windows = 0 then windows
    else if numel ids = s.(0) then s.(0)
    else
      (* Whole on each device, the positions are one group. *)
      let pi = placement ids in
      let split = if Devices.cuts pi = [] then placement x else pi in
      let q = Devices.uncut ~axis:0 split in
      invalid_argf
        "%s: ids %a are split in %d windows of unequal extents, with several \
         positions at each index of their first axis, and are read whole with \
         x; Nx.place (%a) ids and Nx.place (%a) x"
        by pp_shape s windows Devices.pp_call q Devices.pp_call q
  in
  let call ~g ~c owners rows =
    let y = f owners rows in
    let ys = shape y in
    if Array.length ys < 2 || ys.(0) <> g || ys.(1) <> c then
      invalid_argf "%s: f gave %a for %d blocks of %d rows" by pp_value y g c;
    (y, Array.sub ys 2 (Array.length ys - 2))
  in
  let p = numel ids in
  if segments = 0 || p = 0 then
    let y, out =
      call ~g:0 ~c:1
        (fill_beside ~by ids D.Int64 [| 0 |] 0L)
        (fill_beside ~by x (dtype x)
           (Array.append [| 0; 1 |] row)
           (D.zero (dtype x)))
    in
    fill_beside ~by ids (dtype y) (Array.append s out) (D.zero (dtype y))
  else
    let j = p / r in
    let ids = to_groups ~by r s ids in
    let named =
      elementwise ~by D.Bool [ Any ids ]
        E.(i64 0 <= operand 0 ids && operand 0 ids < i64 segments)
    in
    let c = block ~segments j in
    let y, out =
      if c = 1 then
        (* A group's positions as axes, and [x]'s rows in that shape,
           unbroadcast. *)
        let gs, lead =
          if not positional then ([| 1; 1 |], [| 1; 1 |])
          else
            let split d = if d = 1 then [| 1; 1 |] else [| r; d / r |] in
            let rest t = Array.sub t 1 (ns - 1) in
            ( Array.append (split s.(0)) (rest s),
              Array.append (split xs.(0)) (rest xs) )
        in
        direct ~by ~segments ~call ~named ~gs ids
          (if not positional then unsqueeze_by ~by ~axes:[ 0; 1 ] x
           else spread_by ~by 0 (Array.sub lead 0 2) x)
      else
        let full = Eval.broadcast ~by (Array.append s row) x in
        grouped ~by ~segments ~c ~call ~named ids (to_groups ~by r s full)
    in
    let named = by_rows ~by out named in
    Eval.owned ~by (of_groups ~by r s)
      (ternary ~by Where named y
         (scalar_beside ~by y (dtype y) (D.zero (dtype y))))

let map_segments ~segments ids f x =
  let by = "Nx.map_segments" in
  let ids = Donate.read ~by ids in
  let x = Donate.read ~by x in
  Eval.composite ~by [ Arg ("ids", ids); Arg ("x", x) ] (fun () ->
      map_segments_of ~by ~segments ids f x)

(* Whether flattening [x]'s leading axes [xs] keeps where they lie. A
   reshape drops axes of one index and keeps a cut of the axis the others
   merge into, the first of more than one index, where its windows have one
   extent, so each holds whole rows of the merged axis: [[| 4; 3; k |]] cut
   along its first axis over two devices, not over three, nor along its
   second. *)
let flat_keeps x xs =
  let p = placement x and s = shape x in
  let windows = Array.init (Devices.size p) (fun j -> Devices.window p s j) in
  let counts i =
    Array.map (fun (w : Nx_array.Move.range array) -> w.(i).count) windows
  in
  let one_extent c = Array.for_all (Int.equal c.(0)) c in
  let axes = List.init (Array.length xs) Fun.id in
  match List.filter (fun i -> xs.(i) > 1) axes with
  | [] | [ _ ] -> true
  | first :: rest ->
      List.for_all (fun i -> Array.for_all (Int.equal xs.(i)) (counts i)) rest
      && one_extent (counts first)

(* [x]'s rows, [[| p; k |]], at the flat positions [source], [[| p |]], over its
   leading axes [xs]. Where flattening those axes keeps where they lie, one
   gather from [x] flattened. Else a gather along each leading axis of more than
   one index reads [x] where it lies, and closes by partials where it reads a
   cut axis: first along the longest, holding [p] rows times the extents of the
   others. *)
let rows_at x xs source =
  let by = "Nx.matmul_segments" in
  let l = Array.length xs in
  if flat_keeps x xs then take ~axis:0 source (merge_by ~by 0 xs x)
  else
    let at = Array.of_list (unravel_index source xs) in
    let longest = ref 0 in
    Array.iteri (fun i d -> if d > xs.(!longest) then longest := i) xs;
    let a = !longest in
    let others = List.filter (fun i -> i <> a) (List.init (l + 1) Fun.id) in
    let rows = ref (take ~axis:a at.(a) x) in
    for i = 0 to l - 1 do
      if i <> a && xs.(i) > 1 then
        rows :=
          take_along_axis ~axis:i (unsqueeze_by ~by ~axes:others at.(i)) !rows
    done;
    Eval.owned ~by (merge_by ~by 0 (Array.sub (shape !rows) 0 l)) !rows

(* Each position's row of [x], [[| p; k |]], for ids of shape [lead]: [x]'s
   leading axes broadcast to [lead] and flattened where that keeps where they
   lie, else gathered ({!rows_at}). *)
let position_rows lead x =
  let by = "Nx.matmul_segments" in
  let k = dim (-1) x in
  let wide = broadcast_to (Array.append lead [| k |]) x in
  if flat_keeps wide lead then merge_by ~by 0 lead wide
  else
    let xs = Array.sub (shape x) 0 (Array.length lead) in
    let m = Array.fold_left ( * ) 1 xs in
    let positions = spread_by ~by 0 xs (arange_at (beside x) D.Int64 0 m 1) in
    rows_at x xs (flat_by ~by (broadcast_to lead positions))

let matmul_segments_of ~by ?sum ?init ids x w =
  let s = shape ids and xs = shape x and ws = shape w in
  let ns = Array.length s in
  if Array.length ws <> 3 then
    invalid_argf "%s: the weight %a is not [e; k; n]" by pp_value w;
  if
    Array.length xs <> ns + 1
    || not (Array.for_all2 (fun d e -> d = e || d = 1) (Array.sub xs 0 ns) s)
  then
    invalid_argf "%s: %a is not a row of k for each id of %a" by pp_value x
      pp_value ids;
  let k = ws.(1) in
  if xs.(ns) <> k then
    invalid_argf "%s: x's last axis is %d, the weight's inputs are %d" by
      xs.(ns) k;
  (* Each position's row of [init], [[| p; n |]]. *)
  let init =
    match init with
    | None -> None
    | Some i ->
        let full = Array.append s [| ws.(2) |] in
        Some (merge_by ~by 0 s (Contraction.init_to ~by full i))
  in
  let y =
    Contraction.rows ~by ?sum ?init (flat_by ~by ids) (position_rows s x) w
  in
  Eval.owned ~by (spread_by ~by 0 s) y

let matmul_segments ?sum ?init ids x w =
  let by = "Nx.matmul_segments" in
  let ids = Donate.read ~by ids in
  let x = Donate.read ~by x and w = Donate.read ~by w in
  (* A call without [init] allocates nothing for it. *)
  match init with
  | None ->
      Eval.composite ~by
        [ Arg ("ids", ids); Arg ("x", x); Arg ("w", w) ]
        (fun () -> matmul_segments_of ~by ?sum ids x w)
  | Some init ->
      let init = Donate.read ~by init in
      Eval.composite ~by
        [ Arg ("ids", ids); Arg ("x", x); Arg ("w", w); Arg ("init", init) ]
        (fun () -> matmul_segments_of ~by ?sum ~init ids x w)

(* Convolution *)

(* The arguments of a convolution of [x] by [w], [[o; k…; c / groups]],
   checked: strides, paddings, dilations and groups, all but [x]'s channels. *)
let conv_arguments ~by ?stride ?padding ?dilation ?(groups = 1) x w =
  let r = ndim x in
  if r < 3 then invalid_argf "%s: %a has fewer than three axes" by pp_value x;
  if ndim w <> r then
    invalid_argf "%s: the kernel %a has not the rank of %a" by pp_value w
      pp_value x;
  if D.is D.Boolean (dtype x) then
    invalid_argf "%s: %s has no products" by (D.name (dtype x));
  let k = r - 2 in
  let entries name default = per_axis ~by ~axes:"spatial axes" k name default in
  let stride = entries "strides" 1 stride in
  let dilation = entries "dilations" 1 dilation in
  let padding = entries "paddings" (0, 0) padding in
  let at_least_one name v = if v < 1 then invalid_argf "%s: %s %d" by name v in
  Array.iter (at_least_one "stride") stride;
  Array.iter (at_least_one "dilation") dilation;
  let o = dim 0 w in
  if groups < 1 || o mod groups <> 0 then
    invalid_argf "%s: %d groups for %d output channels" by groups o;
  (stride, padding, dilation, groups)

(* [w], [[o; k…; c / groups]], as [[groups; o / groups; k…; c / groups]]. With
   one channel a group, the channels' axis is the groups' and a new one comes
   after it, where {!windows_of} finds a cut of the channels. *)
let by_groups ~by groups w =
  let s = shape w in
  let k = Array.length s - 2 in
  if s.(0) = groups then unsqueeze_by ~by ~axes:[ 1 ] w
  else
    let lead = [| groups; s.(0) / groups |] in
    Eval.reshape ~by (Array.concat [ lead; Array.sub s 1 k; [| s.(k + 1) |] ]) w

(* A convolution's arguments as its refusals name them: its body reshapes and
   permutes [w], so a refusal of an operand derived from it names the place of
   [w] itself. *)
let conv_args ?init x w = Eval.Arg ("x", x) :: Arg ("w", w) :: given "init" init

let conv ?init ?stride ?padding ?dilation ?groups x w =
  let by = "Nx.conv" in
  let stride, padding, dilation, groups =
    conv_arguments ~by ?stride ?padding ?dilation ?groups x w
  in
  let c = dim (-1) x and cg = dim (-1) w in
  if c <> groups * cg then
    invalid_argf "%s: %a has %d channels, not %d groups of %d" by pp_value x c
      groups cg;
  let k = ndim x - 2 in
  (* [[g; og; k…; cg]] to [[g; og; cg; k…]]. *)
  let p = Array.concat [ [| 0; 1; k + 2 |]; Array.init k (fun i -> 2 + i) ] in
  let lo = Array.map fst padding and hi = Array.map snd padding in
  let interior = Array.make k 0 in
  Eval.composite ~by (conv_args ?init x w) @@ fun () ->
  windows_of ~by ?init ~stride ~lo ~hi ~interior ~dilation x
    (permute ~by p (by_groups ~by groups w))

(* [conv_transpose]'s convolution of [x] by [w] permuted by [p] and reversed
   along its taps. *)
let transposed ~by ?init ~groups ~p ~lo ~hi ~stride ~dilation x w =
  let k = ndim x - 2 in
  let w = permute ~by p (by_groups ~by groups w) in
  let taps_axes = List.init k (fun i -> 3 + i) in
  let w = flip_by ~by ~axes:taps_axes w in
  windows_of ~by ?init ~stride:(Array.make k 1) ~lo ~hi
    ~interior:(Array.map (fun st -> st - 1) stride)
    ~dilation x w

(* The transpose is the convolution at stride one of [x] with [stride - 1]
   zeros between its elements, padded by [e - 1 - lo] before, [e] the dilated
   kernel's extent, by [w] reversed along its taps and with its channels
   exchanged. The padding after, [e - 1 - hi] where the least input is the
   formula's, is the one that gives the least input's extent [d]: the padded
   axis is then [d + e - 1] long, which holds [d] windows. *)
let conv_transpose ?init ?stride ?padding ?dilation ?groups x w =
  let by = "Nx.conv_transpose" in
  let stride, padding, dilation, groups =
    conv_arguments ~by ?stride ?padding ?dilation ?groups x w
  in
  let o = dim 0 w in
  if dim (-1) x <> o then
    invalid_argf "%s: %a has not the %d channels of the kernel %a" by pp_value
      x o pp_value w;
  let k = ndim x - 2 in
  let s = shape x and taps = Array.sub (shape w) 1 k in
  let span i = dilated taps.(i) dilation.(i) - 1 in
  (* [x]'s extent along spatial axis [i] once [stride - 1] zeros go between
     its elements. *)
  let spread i =
    let t = s.(1 + i) in
    if t = 0 then 0 else ((t - 1) * stride.(i)) + 1
  in
  let least i =
    let t = s.(1 + i) and lo, hi = padding.(i) in
    let d =
      if t = 0 then 0 else Stdlib.max 0 (spread i + span i - lo - hi)
    in
    if windows_along d (lo, hi) taps.(i) stride.(i) dilation.(i) <> t then
      invalid_argf "%s: no input has a convolution of %a" by pp_value x;
    d
  in
  let target = Array.init k least in
  let lo = Array.init k (fun i -> span i - fst padding.(i)) in
  let hi = Array.init k (fun i -> target.(i) + span i - spread i - lo.(i)) in
  (* [[g; og; k…; cg]] to [[g; cg; og; k…]], the taps reversed. *)
  let p = Array.concat [ [| 0; k + 2; 1 |]; Array.init k (fun i -> 2 + i) ] in
  Eval.composite ~by (conv_args ?init x w) @@ fun () ->
  transposed ~by ?init ~groups ~p ~lo ~hi ~stride ~dilation x w

let ceil_padding ?stride ?dilation ~kernel_size s =
  let by = "Nx.ceil_padding" in
  let k = Array.length kernel_size in
  let entries name = per_axis ~by ~axes:"kernel extents" k name 1 in
  let stride = entries "strides" stride in
  let dilation = entries "dilations" dilation in
  let s = entries "input extents" (Some s) in
  let below name a =
    if Array.exists (fun v -> v < 1) a then
      invalid_argf "%s: a %s below 1 in %a" by name pp_shape a
  in
  below "kernel extent" kernel_size;
  below "stride" stride;
  below "dilation" dilation;
  if Array.exists (fun n -> n < 0) s then
    invalid_argf "%s: a negative extent in %a" by pp_shape s;
  Array.init k (fun i ->
      let n = s.(i) and st = stride.(i) in
      let e = dilated kernel_size.(i) dilation.(i) in
      let windows = (n + st - 1) / st in
      let total = Stdlib.max 0 (((windows - 1) * st) + e - n) in
      (total / 2, total - (total / 2)))

(* Attention *)

type ('v, 's, 'd) kv = ('v, 's, 'd) Value.kv =
  | Dense of { k : ('v, 's, 'd) t; v : ('v, 's, 'd) t }
  | Paged of {
      k : ('v, 's, 'd) t;
      v : ('v, 's, 'd) t;
      table : 'd int64_t;
      rows : 'd int64_t option;
    }

type 'd pair = { q : 'd int64_t; k : 'd int64_t; len : 'd int64_t; tq : int }

let causal p =
  let by = "Nx.causal" in
  let last = scalar_binary ~by (Binary Sub) p.len (Int64.of_int p.tq) in
  let seen = binary ~by (Binary Add) p.q last in
  comparison ~by (Compare Less_equal) p.k seen

(* A mask, a score or a keep runs once on stand-ins for a pair's values, under
   an interpretation that records each map it receives as cells of one array, so
   that it computes at every pair as part of one program:

     stand-ins --maps--> cells --pair_program--> the map over every pair

   A cell is named by its index, and a node reads earlier cells. A recorded
   value keeps its cell and the arrays its cells capture, each with its cell, at
   the value's brand. *)

type leaf = Score | Query | Key | Length
type cell = Leaf of leaf | Capture | Node of P.node

(* An array a mask, score or keep captures, with its cell. *)
type +'d captured = Captured : int * ('v, 's, 'd) t -> 'd captured

type ('v, 's, 'd) Value.payload +=
  | Cell : int * 'd captured list -> ('v, 's, 'd) Value.payload

let push cells c =
  Dynarray.add_last cells c;
  Dynarray.length cells - 1

let cell i x =
  match Eval.payload i x with Some (Cell (n, cs)) -> Some (n, cs) | _ -> None

let refuse by =
  invalid_argf
    "Nx.attention: %s on a pair's value: a mask or score applies \
     elementwise functions and broadcasts alone"
    by

(* A map's results, each keeping its cell and the captures [cs]. *)
let rec captured : type d r.
    Value.interpretation ->
    (d, r) Value.outs ->
    d captured list ->
    r ->
    r =
 fun i outs cs r ->
  match (outs, r) with
  | Value.[], () -> ()
  | Value.(_ :: outs), (y, rest) ->
      let y =
        match cell i y with
        | Some (n, _) -> Eval.traced i (Prim.form y) (Cell (n, cs))
        | None -> y
      in
      (y, captured i outs cs rest)

let record (type r) cells i ~by (op : r Value.prim) : r =
  match op with
  | Value.Map { prog; outs; loads; _ } ->
      let cs = ref [] in
      let operand = function
        | Value.Padded _ -> refuse by
        | Value.Plain x -> (
            match cell i x with
            | Some (n, more) ->
                cs := more @ !cs;
                n
            | None ->
                let n = push cells Capture in
                cs := Captured (n, x) :: !cs;
                n)
      in
      let ins = Iarray.map operand loads in
      let node _ : P.node -> int = function
        | In o -> Iarray.get ins o
        | Coord _ -> refuse by
        | nd -> push cells (Node nd)
      in
      let at = P.fold node prog in
      let results =
        Prim.results ~by
          (fun k form ->
            Eval.traced i form (Cell (at.(Iarray.get prog.outs k), [])))
          op
      in
      captured i outs !cs results
  | Value.Move (Broadcast _, x) -> (
      match cell i x with
      | None -> refuse by
      | Some (n, cs) ->
          let y =
            Prim.results ~by
              (fun _ form -> Eval.traced i form (Cell (n, [])))
              op
          in
          Eval.traced i (Prim.form y) (Cell (n, cs)))
  | _ -> refuse by

(* [mask] and [score] applied to stand-ins at [at]: the cells recorded, and each
   one's cell, captures and shape. A result that no stand-in reaches is a
   capture. *)
let recorded (type a d) ~(at : d Devices.placement) ~(acc : (float, a) D.t) ~tq
    ?mask ?score ?keep () =
  let cells = Dynarray.create () in
  let stand_in i dt leaf =
    let layout = Nx_array.Layout.contiguous [||] in
    let form : (_, _, d) Value.form =
      { dtype = dt; layout; placement = at }
    in
    Eval.traced i form (Cell (push cells (Leaf leaf), []))
  in
  let i, m, s, kp =
    Eval.interpret ~name:"Nx.attention" Values
      (fun i ~by op -> record cells i ~by op)
      (fun i ->
        let p =
          {
            q = stand_in i D.Int64 Query;
            k = stand_in i D.Int64 Key;
            len = stand_in i D.Int64 Length;
            tq;
          }
        in
        let s = stand_in i acc Score in
        ( i,
          Option.map (fun f -> f p) mask,
          Option.map (fun f -> f p s) score,
          Option.map (fun f -> f p) keep ))
  in
  let result y =
    match cell i y with
    | Some (n, cs) -> (n, cs, shape y)
    | None ->
        let n = push cells Capture in
        (n, [ Captured (n, y) ], shape y)
  in
  (cells, Option.map result m, Option.map result s, Option.map result kp)

(* The pair program over the loop [[lead…; hq; tq; tk]] ({!Nx_kernel}'s
   attention): operand 0 the scaled score in [acc], then the captures
   [captures], each a cell and a dtype, then, at [length] where given, the rows'
   lengths; output 0 [mask]'s cell, or [true], output 1 [score]'s cell, or the
   score, output 2 [keep]'s cell, or [true]. A pair's length reads that operand,
   or the constant [tk].

   Without lengths, [causal]'s [len - tq] is a difference of constants, which
   [causal] can't see: [len] is a value there. So int64 sums and differences
   of constants, and [x + 0], are folded here, and every backend is given
   [k <= q], or [k <= q + c]. *)
let pair_program ~acc ~rank ~tk ?length cells ~mask ~score ~keep captures =
  let nodes = Dynarray.create () in
  let add n = push nodes n in
  let constant a =
    match Dynarray.get nodes a with
    | P.Const (D.Any D.Int64, b) -> Some (String.get_int64_ne b 0)
    | _ -> None
  in
  let int x = add (Const (D.Any D.Int64, P.bits D.Int64 x)) in
  let folded : P.node -> int = function
    | Op2 (Binary ((Add | Sub) as k), a, b) as n -> (
        match (k, constant a, constant b) with
        | Add, Some x, Some y -> int (Int64.add x y)
        | Sub, Some x, Some y -> int (Int64.sub x y)
        | Add, Some 0L, None -> b
        | Add, None, Some 0L -> a
        | _ -> add n)
    | n -> add n
  in
  let score_in = add (In 0) in
  let operands =
    List.mapi (fun j (c, _) -> (c, add (In (1 + j)))) captures
  in
  let len =
    match length with
    | Some j -> add (In j)
    | None -> int (Int64.of_int tk)
  in
  let query = add (Coord (rank - 2)) and key = add (Coord (rank - 1)) in
  let at = Array.make (Dynarray.length cells) (-1) in
  let rec node c =
    if at.(c) >= 0 then at.(c)
    else
      let n =
        match Dynarray.get cells c with
        | Leaf Score -> score_in
        | Leaf Query -> query
        | Leaf Key -> key
        | Leaf Length -> len
        | Capture -> List.assoc c operands
        | Node n -> folded (P.map node n)
      in
      at.(c) <- n;
      n
  in
  let truth () = add (Const (D.Any D.Bool, P.bits D.Bool true)) in
  let visible = match mask with None -> truth () | Some c -> node c in
  let out = match score with None -> score_in | Some c -> node c in
  let kept = match keep with None -> truth () | Some c -> node c in
  let ins =
    (acc :: List.map snd captures)
    @ match length with Some _ -> [ D.Any D.Int64 ] | None -> []
  in
  let nodes = Iarray.init (Dynarray.length nodes) (Dynarray.get nodes) in
  P.v ~ins:(Iarray.of_list ins) nodes ~outs:[| visible; out; kept |]

(* Whether one of the cells [roots], or a cell it reads, is a pair's length. *)
let reads_length cells roots =
  let seen = Array.make (Dynarray.length cells) false in
  let rec reads c =
    if seen.(c) then false
    else begin
      seen.(c) <- true;
      match Dynarray.get cells c with
      | Leaf Length -> true
      | Leaf _ | Capture -> false
      | Node nd -> List.exists reads (P.operands nd)
    end
  in
  List.exists reads roots

(* Dtypes as Nx_kernel's rules read them. *)
let dtype_array = { Nx_kernel.arrays = Array.length; dtype = Array.get }

let attention_op (type v s a d) ?scale ?lengths ?starts ?mask ?score ?keep
    ~(acc : (float, a) D.t) ~(kv : (v, s, d) kv) (q : (v, s, d) t) :
    (v, s, d) t * (float, a, d) t =
  let by = "Nx.attention" in
  let r = ndim q in
  if r < 3 then
    invalid_argf "%s: the query %a has fewer than three axes" by pp_value q;
  let lead = Array.sub (shape q) 0 (r - 3) in
  let hq = dim (-3) q and tq = dim (-2) q and dk = dim (-1) q in
  let with_lead tail = Array.append lead tail in
  let expect name x s =
    if shape x <> s then
      invalid_argf "%s: the %s %a are not of shape %a, as the query %a needs"
        by name pp_value x pp_shape s pp_value q
  in
  let rank name x n =
    if ndim x <> n then
      invalid_argf "%s: the %s %a do not have %d axes" by name pp_value x n
  in
  let hk, tk, kv_operands =
    match kv with
    | Dense { k; v } ->
        rank "keys" k r;
        rank "values" v r;
        let hk = dim (-3) k and tk = dim (-2) k in
        expect "keys" k (with_lead [| hk; tk; dk |]);
        expect "values" v (with_lead [| hk; tk; dim (-1) v |]);
        (hk, tk, [ Value.Any k; Value.Any v ])
    | Paged { k; v; table; rows } ->
        rank "key pool" k 4;
        rank "value pool" v 4;
        let pages = dim 0 k and hk = dim 1 k and page = dim 2 k in
        expect "key pool" k [| pages; hk; page; dk |];
        expect "value pool" v [| pages; hk; page; dim (-1) v |];
        (* A table read by rows is [[n; max_pages]], else [[lead…;
           max_pages]]. *)
        (match rows with
        | None ->
            rank "page table" table (r - 2);
            expect "page table" table (with_lead [| dim (-1) table |])
        | Some rows ->
            rank "page table read by rows" table 2;
            expect "rows" rows lead);
        let tk = times ~by table (dim (-1) table) page in
        let rows = Option.to_list (Option.map (fun x -> Value.Any x) rows) in
        (hk, tk, [ Value.Any k; Value.Any v; Value.Any table ] @ rows)
  in
  if (hk = 0 && hq <> 0) || (hk > 0 && hq mod hk <> 0) then
    invalid_argf "%s: %d key heads do not divide %d query heads" by hk hq;
  let f = with_lead [| hq; tq; tk |] in
  Option.iter (fun l -> expect "lengths" l lead) lengths;
  (match starts with Some s -> expect "starts" s lead | None -> ());
  let scale =
    match scale with
    | Some s -> s
    | None when dk = 0 ->
        invalid_argf "%s: keys of no dimension need a scale" by
    | None -> 1. /. Float.sqrt (Float.of_int dk)
  in
  let at = beside q in
  let cells, mask, score, keep = recorded ~at ~acc ~tq ?mask ?score ?keep () in
  let captures =
    List.filter_map Fun.id [ mask; score; keep ]
    |> List.concat_map (fun (_, cs, _) -> cs)
    |> List.sort_uniq (fun (Captured (a, _)) (Captured (b, _)) ->
           Int.compare a b)
  in
  let fits what s =
    match Prim.merge s f with
    | Ok s' when s' = f -> ()
    | _ ->
        invalid_argf "%s: %s %a does not broadcast to %a" by what pp_shape s
          pp_shape f
  in
  let result what (_, _, s) = fits ("a " ^ what ^ " of shape") s in
  Option.iter (result "mask") mask;
  Option.iter (result "score") score;
  Option.iter (result "keep") keep;
  List.iter
    (fun (Captured (_, x)) -> fits "a captured array of shape" (shape x))
    captures;
  let cell (n, _, _) = n in
  let roots = List.filter_map (Option.map cell) [ mask; score; keep ] in
  (* A pair's length is an operand of its program where lengths are given and
     the mask, the score or the keep reads it. *)
  let length =
    match lengths with
    | Some l when reads_length cells roots -> Some l
    | Some _ | None -> None
  in
  let prog =
    pair_program ~acc:(D.Any acc) ~rank:r ~tk
      ?length:(Option.map (fun _ -> 1 + List.length captures) length)
      cells ~mask:(Option.map cell mask) ~score:(Option.map cell score)
      ~keep:(Option.map cell keep)
      (List.map (fun (Captured (c, x)) -> (c, D.Any (dtype x))) captures)
  in
  (* The program's and the arrays' dtypes are refused before any operation
     runs on the lengths. *)
  (let loads =
     List.map (fun (Captured (_, x)) -> D.Any (dtype x)) captures
     @ Option.to_list (Option.map (fun _ -> D.Any D.Int64) length)
   in
   match
     Nx_kernel.attention_refusal prog ~q:(dtype q) ~rank:r ~o:(dtype q) ~acc
       ~loads:dtype_array (Array.of_list loads)
   with
   | Some why -> invalid_argf "%s: %s" by why
   | None -> ());
  (* Operands in the call's order: the query, the keys, the values, the page
     table and its rows, the lengths, the starts, then the arrays [mask],
     [score] and [keep] capture. *)
  let operands =
    (Value.Any q :: kv_operands)
    @ Option.to_list (Option.map (fun l -> Value.Any l) lengths)
    @ Option.to_list (Option.map (fun l -> Value.Any l) starts)
    @ List.map (fun (Captured (_, x)) -> Value.Any x) captures
  in
  alive_all ~by operands;
  Eval.numbered ~by operands @@ fun () ->
  (* A capture is lent: one returned from [mask], [score] or [keep] lives, as
     one an operation of theirs reads does. *)
  let load (Captured (_, x)) =
    Value.Any (Eval.broadcast ~by f (Donate.lent x))
  in
  (* A pair's length is its row's, within [[0, tk]], as the keys a row
     reads are; the lengths are lent, the operation reading them too. *)
  let length_load l =
    let l =
      elementwise ~by D.Int64 [ Any (Donate.lent l) ]
        E.(maximum (i64 0) (minimum (input 0 D.Int64) (i64 tk)))
    in
    Value.Any
      (Eval.broadcast ~by f
         (unsqueeze_by ~by ~axes:(List.init 3 (fun i -> ndim l + i)) l))
  in
  let loads =
    List.map load captures @ Option.to_list (Option.map length_load length)
  in
  Eval.eval ~by
    (Value.Attention
       {
         prog;
         scale;
         acc;
         out = dtype q;
         q;
         kv;
         lengths;
         starts;
         loads = Iarray.of_list loads;
       })

(* Whether a pool lies cut along its pages, and along its key heads at
   most. Its read in place takes the pages whole; a cut along another axis
   is refused as in place. *)
let cut_pages x =
  let p = placement x in
  Devices.tiles p 0 > 1 && List.for_all (fun (a, _) -> a <= 1) (Devices.cuts p)

(* A table read by [rows], as the call reads it: row [b] is [table]'s row
   [rows[b]], or [-1] throughout where [rows[b]] is outside [[0, n)]. *)
let by_rows ~by table rows =
  let n = Int64.of_int (dim 0 table) in
  let inside = logical_and (greater_equal_s rows 0L) (less_s rows n) in
  let picked = take ~axis:0 rows table in
  where
    (unsqueeze_by ~by ~axes:[ ndim rows ] inside)
    picked (full_like picked (-1L))

(* Whether [rows] fit a table read by them for a query of rank [r]: the table of
   two axes, the rows of [r - 3]. *)
let fits_rows ~r table = function
  | None -> ndim table = r - 2 && ndim table >= 1
  | Some rows -> ndim table = 2 && ndim rows = r - 3

(* Paged keys whose pool lies cut along its pages are read through the table as
   a gather, which reads a cut pool by partials, and attended dense: key [t] of
   lead index [b] is the pool's entry [table[b; t / page]] at [t mod page], and
   a key whose entry is outside [[0, pages)] is hidden, as the read in place
   hides it. A table read by rows is first gathered as the call reads it
   (by_rows). Each device then reads the keys its part of the call needs. A
   refusal names the call's arguments. *)
let attention (type v s a d) ?scale ?lengths ?starts ?mask ?score ?keep
    ~(acc : (float, a) D.t) ~(kv : (v, s, d) kv) (q : (v, s, d) t) :
    (v, s, d) t * (float, a, d) t =
  let by = "Nx.attention" in
  (match kv with
  | Paged { table; rows = Some _; _ } ->
      if Devices.tiles (placement table) 0 > 1 then
        invalid_argf "%s: the page table %a read by rows is cut along its rows"
          by pp_value table
  | Dense _ | Paged _ -> ());
  match kv with
  | Paged { k; v; table; rows }
    when ndim k = 4 && ndim v = 4
         && fits_rows ~r:(ndim q) table rows
         && dim 0 k = dim 0 v
         && dim 2 k = dim 2 v
         && (cut_pages k || cut_pages v) ->
      let args =
        [ Eval.Arg ("q", q); Arg ("k", k); Arg ("v", v); Arg ("table", table) ]
        @ given "rows" rows
      in
      Eval.composite ~by args @@ fun () ->
      let table =
        match rows with
        | None -> Donate.read ~by table
        | Some rows -> by_rows ~by table (Donate.read ~by rows)
      in
      let lead = Array.sub (shape table) 0 (ndim table - 1) in
      let l = Array.length lead in
      let pages = dim 0 k and page = dim 2 k in
      let width = dim (-1) table in
      let gathered pool =
        let rows = take ~axis:0 table pool in
        (* [[lead…; width; hk; page; d]] to [[lead…; hk; width·page; d]]. *)
        let axes = List.init l Fun.id @ [ l + 1; l; l + 2; l + 3 ] in
        let rows = transpose ~axes rows in
        merge_by ~by:"Nx.attention" (l + 1) [| width; page |] rows
      in
      let named =
        logical_and (greater_equal_s table 0L)
          (less_s table (Int64.of_int pages))
      in
      let named =
        let by = "Nx.attention" in
        unsqueeze_by ~by
          ~axes:[ l; l + 1 ]
          (merge_by ~by l [| width; page |]
             (broadcast_to
                (Array.append lead [| width; page |])
                (unsqueeze_by ~by ~axes:[ l + 1 ] named)))
      in
      let mask =
        match mask with
        | None -> fun _ -> named
        | Some m -> fun p -> logical_and (m p) named
      in
      attention_op ?scale ?lengths ?starts ~mask ?score ?keep ~acc
        ~kv:(Dense { k = gathered k; v = gathered v })
        q
  | Dense _ | Paged _ ->
      attention_op ?scale ?lengths ?starts ?mask ?score ?keep ~acc ~kv q

(* Fourier transforms *)

type fft_norm = Backward | Forward | Ortho

let transform ~by f = Eval.eval ~by (Value.Fft f)

(* The axes [l] of [x] (its last by default), distinct, and the points along
   each: [s]'s, or [points last d] of each extent [d], [last] for the last
   axis. *)
let transform_axes ~by ?(points = fun _ d -> d) x l s =
  if ndim x = 0 then invalid_argf "%s: %a has no axis" by pp_value x;
  let axes = match l with None -> [ ndim x - 1 ] | Some l -> axes ~by x l in
  if axes = [] then invalid_argf "%s: no axis to transform" by;
  let n = List.length axes in
  let s =
    match s with
    | None -> List.mapi (fun i a -> points (i = n - 1) (dim a x)) axes
    | Some s when List.length s <> n ->
        invalid_argf "%s: %d lengths for %d axes" by (List.length s) n
    | Some s ->
        List.iter (fun d -> if d < 0 then invalid_argf "%s: length %d" by d) s;
        s
  in
  (axes, s)

(* [x] cut to [d] elements along each axis [a] of [axes], or extended with
   zeros. *)
let resized ~by x axes sizes =
  let s = shape x in
  let hi = Array.make (Array.length s) 0 in
  List.iter2 (fun a d -> hi.(a) <- d - s.(a)) axes sizes;
  padded ~by ~lo:(Array.make (Array.length s) 0) ~hi (D.zero (dtype x)) x

(* The factor of a transform of [n] points in all, forward or not, under
   [norm]. *)
let factor norm ~forward n =
  if n = 0 then 1.
  else
    match (norm, forward) with
    | Backward, true | Forward, false -> 1.
    | Backward, false | Forward, true -> 1. /. Float.of_int n
    | Ortho, _ -> 1. /. Float.sqrt (Float.of_int n)

(* [x] times the real 0-d [k] cast to [x]'s format, a complex [x] part by
   part: a complex product by [k + 0i] makes a NaN part of an infinite one. *)
let times_real ~by k x =
  complex_parts ~by (fun y -> mul_by ~by y (cast_by ~by (dtype y) k)) x

(* [x] times [c], stored in [x]'s format and written into the product's
   program, a complex [x] part by part, as {!times_real} does. *)
let scaled ~by c x =
  let times y =
    Eval.literal ~by ~swapped:false (Binary Mul) (dtype y) y
      (D.of_float (dtype y) c)
  in
  if c = 1. then x else complex_parts ~by times x

(* The other axes, ascending, the real one, the last of [axes], and whether it
   is past the others: the kernels' real transforms run along the last of
   ascending axes. *)
let real_axes axes =
  match List.rev axes with
  | [] -> invalid_arg "real_axes"
  | real :: others ->
      let others = List.sort compare others in
      (Iarray.of_list others, real, List.for_all (fun a -> a < real) others)

let complex_by ~by direction ?axes ?s ?(norm = Backward) x =
  let axes, sizes = transform_axes ~by x axes s in
  let x = resized ~by x axes sizes in
  let n = List.fold_left ( * ) 1 sizes in
  let axes = Iarray.of_list (List.sort compare axes) in
  let y = transform ~by (C2c { direction; axes; x }) in
  let forward = direction = Nx_kernel.Forward in
  scaled ~by (factor norm ~forward n) y

let fft ?axes ?s ?norm x =
  complex_by ~by:"Nx.fft" Nx_kernel.Forward ?axes ?s ?norm x

let ifft ?axes ?s ?norm x =
  complex_by ~by:"Nx.ifft" Nx_kernel.Inverse ?axes ?s ?norm x

let rfft_by ~by ?(conj = false) dt ?axes ?s ?(norm = Backward) x =
  let axes, sizes = transform_axes ~by x axes s in
  let x = resized ~by x axes sizes in
  let n = List.fold_left ( * ) 1 sizes in
  let (Formats (r, c)) = formats (dtype x) dt in
  let x = cast_by ~by r x in
  let others, real, last = real_axes axes in
  let y =
    if last then
      transform ~by
        (R2c { dtype = c; axes = Iarray.append others [| real |]; x })
    else
      let y = transform ~by (R2c { dtype = c; axes = [| real |]; x }) in
      if Iarray.length others = 0 then y
      else
        transform ~by
          (C2c { direction = Nx_kernel.Forward; axes = others; x = y })
  in
  let y = if conj then conjugate_by ~by y else y in
  cast_by ~by dt (scaled ~by (factor norm ~forward:true n) y)

let rfft dt ?axes ?s ?norm x = rfft_by ~by:"Nx.rfft" dt ?axes ?s ?norm x

let irfft_by ~by ?(conj = false) dt ?axes ?s ?(norm = Backward) z =
  let default last d =
    if not last then d
    else if d = 0 then invalid_argf "%s: %a has no bin to invert" by pp_value z
    else 2 * (d - 1)
  in
  let axes, sizes = transform_axes ~by ~points:default z axes s in
  let n = List.fold_left ( * ) 1 sizes in
  let others, real, last = real_axes axes in
  let last_axis = List.length sizes - 1 in
  let points = List.nth sizes last_axis in
  let bins =
    List.mapi (fun i d -> if i = last_axis then (d / 2) + 1 else d) sizes
  in
  let z = resized ~by z axes bins in
  let (Formats (r, c)) = formats dt (dtype z) in
  let z = cast_by ~by c z in
  let z = if conj then conjugate_by ~by z else z in
  let y =
    if last then
      let axes = Iarray.append others [| real |] in
      transform ~by (C2r { dtype = r; n = points; axes; x = z })
    else
      let z =
        if Iarray.length others = 0 then z
        else
          transform ~by
            (C2c { direction = Nx_kernel.Inverse; axes = others; x = z })
      in
      transform ~by (C2r { dtype = r; n = points; axes = [| real |]; x = z })
  in
  cast_by ~by dt (scaled ~by (factor norm ~forward:false n) y)

let irfft dt ?axes ?s ?norm z = irfft_by ~by:"Nx.irfft" dt ?axes ?s ?norm z

(* The transforms of a Hermitian signal from its first half: the conjugate's
   inverse, scaled as the forward transform, and back. *)
let opposite = function Backward -> Forward | Forward -> Backward | Ortho -> Ortho

let hfft dt ?axes ?s ?(norm = Backward) z =
  irfft_by ~by:"Nx.hfft" ~conj:true dt ?axes ?s ~norm:(opposite norm) z

let ihfft dt ?axes ?s ?(norm = Backward) x =
  rfft_by ~by:"Nx.ihfft" ~conj:true dt ?axes ?s ~norm:(opposite norm) x

(* Transforms at chosen frequencies *)

(* The rounded product [hi] of float64 [a] and [b] and its error:
   [a b = hi + lo] exactly. *)
let two_product a b =
  let hi = E.(a * b) in
  [ hi; E.(fma a b (neg hi)) ]

(* The rounded sum [s] of float64 [a] and [b] and its error [e]:
   [a + b = s + e] exactly (Knuth's two-sum). *)
let two_sum a b =
  let s = E.(a + b) in
  let b' = E.(s - a) in
  (s, E.((a - (s - b')) + (b - b')))

(* A float64 [x] less its nearest integer, exactly: in [-½, ½]. *)
let centred x = E.(x - round x)

(* The sum of exact float64 [terms] modulo one, in [-½, ½). Each term is
   centred, and the running sum kept as [acc + tail]: each two-sum's
   error, at most [u |acc|], adds into [tail], so the last sum's rounding
   is the only first-order error. *)
let cycles terms =
  let lit = E.const D.Float64 in
  let acc, tail =
    List.fold_left
      (fun (acc, tail) t ->
        let s, e = two_sum acc (centred t) in
        (centred s, E.(tail + e)))
      (lit 0., lit 0.) terms
  in
  let r = centred E.(acc + tail) in
  E.(where (r = lit 0.5) (lit (-0.5)) r)

(* The [count] chirps [e^(-2πi (start j + step j² / 2))] at the int64
   indices [j] below [2{^53}] that [index] reads from coordinate 0, beside
   [p], computed at float64 and rounded once into [dt]'s parts; zero where
   [keep] is false. Since [(start + 1) j ≡ start j] and
   [(step + 2) j² / 2 ≡ step j² / 2] modulo one, [start] is reduced modulo
   one and [step] modulo two, exactly, so every product is finite. [j²] is
   the sum of two float64 values, exactly, and each halves exactly; each
   product of [start] by [j] and of [step] by a half is two exact values,
   so the phase is the sum of six exact terms, which [cycles] adds. A pair
   of parts along a last axis of two is bitcast to one complex element. *)
let chirps (type s d) ~by (p : d Placement.t) (dt : (Complex.t, s) D.t)
    ~start ~step ?keep count index : (Complex.t, s, d) t =
  let lit = E.const D.Float64 in
  let start = Float.rem start 1. and step = Float.rem step 2. in
  let j = E.cast D.Float64 index in
  let sq = two_product j j in
  let terms =
    two_product (lit start) j
    @ List.concat_map (fun h -> two_product (lit step) E.(h * lit 0.5)) sq
  in
  let theta = E.(lit (2. *. Float.pi) * cycles terms) in
  let part = E.(where (coord 1 = i64 0) (cos theta) (neg (sin theta))) in
  let part =
    match keep with None -> part | Some k -> E.(where k part (lit 0.))
  in
  let (D.Any_float f) = D.part dt in
  Eval.owned ~by (Eval.bitcast ~by dt)
    (leaf ~by p f [| count; 2 |] (E.cast f part))

let zoom_chirp dt ~start ~step ~first n =
  let by = "Nx.zoom_chirp" in
  if n < 0 || first < 0 then invalid_argf "%s: %d from %d" by n first;
  chirps ~by Host.on dt ~start ~step n E.(coord 0 + i64 first)

(* Bluestein's convolution: [y[k] = b_k Σ_j (x[j] a_j) c(k - j)] with
   [a_j = e^(-2πi (start j + step j² / 2))], [b_k = e^(-πi step k²)] and
   [c(d) = e^(πi step d²)] for [d] from [1 - n] to [m - 1], which [c]
   holds wrapped at [l] points: [d] at [d < m], [l + d] for [d < 0], zeros
   between. *)
let zoom_fft ?axis:(ax = -1) ~start ~step m x =
  let by = "Nx.zoom_fft" in
  if m < 0 then invalid_argf "%s: %d frequencies" by m;
  if not (Float.is_finite start && Float.is_finite step) then
    invalid_argf "%s: start %a, step %a" by pp_float start pp_float step;
  if ndim x = 0 then invalid_argf "%s: %a has no axis" by pp_value x;
  let a = axis ~by x ax and r = ndim x in
  let n = dim a x in
  if n = 0 || m = 0 then resized ~by x [ a ] [ m ]
  else
    let rec up l = if l >= n + m - 1 then l else up (2 * l) in
    let l = up 1 in
    let p = beside x and dt = dtype x and i = E.coord 0 in
    let along v =
      unsqueeze_by ~by
        ~axes:(List.filter (fun b -> b <> a) (List.init r Fun.id))
        v
    in
    let pre = chirps ~by p dt ~start ~step n i in
    let post = chirps ~by p dt ~start:0. ~step m i in
    let d = E.(where (i < i64 m) i (i64 l - i)) in
    let wrapped = i64 (l - n) in
    let keep = E.(i < i64 m || i > wrapped) in
    let c = chirps ~by p dt ~start:0. ~step:(-.step) ~keep l d in
    let h = complex_by ~by Nx_kernel.Forward c in
    let y =
      complex_by ~by Nx_kernel.Forward ~axes:[ a ] ~s:[ l ]
        (mul_by ~by x (along pre))
    in
    let y =
      complex_by ~by Nx_kernel.Inverse ~axes:[ a ] (mul_by ~by y (along h))
    in
    mul_by ~by (resized ~by y [ a ] [ m ]) (along post)

(* Cosine and sine transforms, each from one complex transform along the last
   axis. *)

type trig_type = Type_1 | Type_2 | Type_3 | Type_4

let along_last ~by x range =
  slice_by ~by (List.init (ndim x - 1) (fun _ -> A) @ [ range ]) x

let flipped ~by x = flip_by ~by ~axes:[ -1 ] x
let joined ~by xs = concatenate_by ~by ~axis:(-1) xs

(* [x]'s last axis extended with [n] zeros. *)
let extended_by ~by x n =
  let r = ndim x in
  let hi = Array.init r (fun a -> if a = r - 1 then n else 0) in
  padded ~by ~lo:(Array.make r 0) ~hi (D.zero (dtype x)) x

let odd_bins ~by x n =
  let at = beside x in
  take_by ~by ~axis:(-1) (arange_by ~by at D.Int64 1 (2 * n) 2) x

(* The [n] elements of [dt] along one axis beside [x], whole on each of its
   devices, [f k] at [k], computed at float64. *)
let along_axis ~by x dt n f =
  let p = beside x in
  leaf ~by p dt [| n |] (at dt (f E.(cast D.Float64 (coord 0))))

(* [x]'s last axis's first element, or its last, times [c]. *)
let scale_end ~by ~first c x =
  let n = dim (-1) x in
  let k = Float.of_int (if first then 0 else n - 1) in
  let lit = E.const D.Float64 in
  let factors i = E.(where (i = lit k) (lit c) (lit 1.)) in
  mul_by ~by x (along_axis ~by x (dtype x) n factors)

let rec cosine : type r c d.
    by:string ->
    trig_type ->
    (float, r) D.t ->
    (Complex.t, c) D.t ->
    (float, r, d) t ->
    (float, r, d) t =
 fun ~by kind f c x ->
  let n = dim (-1) x in
  let spectrum y = complex_by ~by Nx_kernel.Forward (cast_by ~by c y) in
  let last range = along_last ~by x range in
  match kind with
  | Type_1 ->
      let interior = flipped ~by (last (R (1, n - 1))) in
      let mirrored = joined ~by [ x; interior ] in
      real_by ~by f (along_last ~by (spectrum mirrored) (R (0, n)))
  | Type_2 ->
      (* [2 Re (X[k] e^(-iπk/2n))] of the even elements, then the odd ones
         reversed. *)
      let even = last (Rs (0, n, 2)) in
      let odd = flipped ~by (last (Rs (1, n, 2))) in
      let z = spectrum (joined ~by [ even; odd ]) in
      let step = Float.pi /. (2. *. Float.of_int n) in
      let theta =
        along_axis ~by x f n (fun k -> E.(k * const D.Float64 step))
      in
      let re = mul_by ~by (real_by ~by f z) (unary ~by Cos theta) in
      let im = mul_by ~by (imag_by ~by f z) (unary ~by Sin theta) in
      scalar_binary ~by (Binary Mul) (binary ~by (Binary Add) re im) 2.
  | Type_3 ->
      let tail = flipped ~by (last (R (1, n))) in
      let mirrored = joined ~by [ extended_by ~by x ((2 * n) + 1); tail ] in
      real_by ~by f (odd_bins ~by (spectrum mirrored) n)
  | Type_4 -> odd_bins ~by (cosine ~by Type_2 f c (extended_by ~by x n)) n

let sine (type r c d) ~by kind (f : (float, r) D.t) (c : (Complex.t, c) D.t)
    (x : (float, r, d) t) : (float, r, d) t =
  let n = dim (-1) x in
  let lit = E.const D.Float64 in
  let signs =
    along_axis ~by x f n (fun k ->
        E.(where (rem k (lit 2.) = lit 0.) (lit 1.) (lit (-1.))))
  in
  let neg x = unary ~by Neg x in
  match kind with
  | Type_1 ->
      let s = Array.copy (shape x) in
      s.(Array.length s - 1) <- 1;
      let zero = fill ~by (placement x) f s 0. in
      let odd = joined ~by [ zero; x; zero; neg (flipped ~by x) ] in
      let z = complex_by ~by Nx_kernel.Forward (cast_by ~by c odd) in
      neg (imag_by ~by f (along_last ~by z (R (1, n + 1))))
  | Type_2 -> flipped ~by (cosine ~by Type_2 f c (mul_by ~by x signs))
  | Type_3 -> mul_by ~by signs (cosine ~by Type_3 f c (flipped ~by x))
  | Type_4 -> flipped ~by (cosine ~by Type_4 f c (mul_by ~by x signs))

type family = Cosine | Sine

(* The orthonormal transform's end weights: [√2] on the way in and [1/√2] on
   the way out, where the plain transform weighs an end point apart. *)
let ortho_ends ~by family kind ~input x =
  let w = if input then Float.sqrt 2. else 1. /. Float.sqrt 2. in
  match (family, kind, input) with
  | Cosine, Type_1, _ ->
      scale_end ~by ~first:false w (scale_end ~by ~first:true w x)
  | Cosine, Type_3, true | Cosine, Type_2, false ->
      scale_end ~by ~first:true w x
  | Sine, Type_3, true | Sine, Type_2, false -> scale_end ~by ~first:false w x
  | _ -> x

let trigonometric (type s d) ~by family ~inverse ?(type_ = Type_2) ?axes
    ?(norm = Backward) (x : (float, s, d) t) : (float, s, d) t =
  let axes, _ = transform_axes ~by x axes None in
  if family = Cosine && type_ = Type_1 then
    List.iter
      (fun a ->
        if dim a x = 1 then
          invalid_argf "%s: type 1 along axis %d of one element" by a)
      axes;
  let kind =
    match (inverse, type_) with
    | true, Type_2 -> Type_3
    | true, Type_3 -> Type_2
    | _, k -> k
  in
  let length n =
    match (family, type_) with
    | Cosine, Type_1 -> 2 * (n - 1)
    | Sine, Type_1 -> 2 * (n + 1)
    | _ -> 2 * n
  in
  let ends ~input y =
    match norm with
    | Ortho -> ortho_ends ~by family kind ~input y
    | Backward | Forward -> y
  in
  (* The transform at [f], through complex transforms at [c]. *)
  let run : type r c.
      (float, r) D.t -> (Complex.t, c) D.t -> (float, r, d) t -> (float, r, d) t
      =
   fun f c x ->
    let along x a =
      let y = ends ~input:true (moveaxis_by ~by a (-1) x) in
      let y =
        match family with
        | Cosine -> cosine ~by kind f c y
        | Sine -> sine ~by kind f c y
      in
      let scale = factor norm ~forward:(not inverse) (length (dim a x)) in
      Eval.owned ~by (moveaxis_by ~by (-1) a)
        (scaled ~by scale (ends ~input:false y))
    in
    List.fold_left along x axes
  in
  if Array.exists (( = ) 0) (shape x) then copy_by ~by x
  else
    (* At [x]'s compute format, rounded once to its dtype. *)
    let (Formats (f, c)) = formats (dtype x) D.Complex64 in
    Eval.composite ~by [ Arg ("x", x) ] @@ fun () ->
    cast_by ~by (dtype x) (run f c (cast_by ~by f x))

let dct ?type_ ?axes ?norm x =
  let by = "Nx.dct" in
  trigonometric ~by Cosine ~inverse:false ?type_ ?axes ?norm
    (Donate.read ~by x)

let idct ?type_ ?axes ?norm x =
  let by = "Nx.idct" in
  trigonometric ~by Cosine ~inverse:true ?type_ ?axes ?norm
    (Donate.read ~by x)

let dst ?type_ ?axes ?norm x =
  let by = "Nx.dst" in
  trigonometric ~by Sine ~inverse:false ?type_ ?axes ?norm (Donate.read ~by x)

let idst ?type_ ?axes ?norm x =
  let by = "Nx.idst" in
  trigonometric ~by Sine ~inverse:true ?type_ ?axes ?norm (Donate.read ~by x)

(* Frequencies and shifts *)

(* The frequencies of [count] bins of an [n]-point transform at spacing [d]:
   [i / (d n)] for bin [i], or [i - n] from the middle on where [wrap]. *)
let frequencies ~by ~wrap p dt ~d n count =
  if n < 1 then invalid_argf "%s: %d points" by n;
  if not (Float.is_finite d && d <> 0.) then
    invalid_argf "%s: spacing %a" by pp_float d;
  let i = E.coord 0 in
  let middle = i64 ((n + 1) / 2) and n' = i64 n in
  let i = if wrap then E.(where (i < middle) i (i - n')) else i in
  let span = E.const D.Float64 (d *. Float.of_int n) in
  leaf ~by p dt [| count |] E.(cast dt (cast D.Float64 i / span))

let fftfreq dt ?(d = 1.) n =
  frequencies ~by:"Nx.fftfreq" ~wrap:true Host.on dt ~d n n

let fftfreq_at p dt ?(d = 1.) n =
  frequencies ~by:"Nx.fftfreq_at" ~wrap:true p dt ~d n n

let rfftfreq dt ?(d = 1.) n =
  frequencies ~by:"Nx.rfftfreq" ~wrap:false Host.on dt ~d n ((n / 2) + 1)

let rfftfreq_at p dt ?(d = 1.) n =
  frequencies ~by:"Nx.rfftfreq_at" ~wrap:false p dt ~d n ((n / 2) + 1)

(* [x] rolled along each of [axes] by half its extent: rounded down toward the
   end, or toward the start where [inverse], so each undoes the other. *)
let shifted ~by ~inverse ?axes x =
  let axes, extents = transform_axes ~by x axes None in
  List.fold_left2
    (fun y a d -> roll_by ~by ~axis:a (if inverse then -(d / 2) else d / 2) y)
    x axes extents

let fftshift ?axes x = shifted ~by:"Nx.fftshift" ~inverse:false ?axes x
let ifftshift ?axes x = shifted ~by:"Nx.ifftshift" ~inverse:true ?axes x

(* Short-time transforms *)

let hann_by ~by p dt n =
  if n < 0 then invalid_argf "%s: %d points" by n;
  let step = 2. *. Float.pi /. Float.of_int n in
  let lit = E.const D.Float64 in
  leaf ~by p dt [| n |]
    (at dt E.(lit 0.5 - (lit 0.5 * cos (cast D.Float64 (coord 0) * lit step))))

let hann dt n = hann_by ~by:"Nx.hann" Host.on dt n
let hann_at p dt n = hann_by ~by:"Nx.hann_at" p dt n

let frame_step ~window = function
  | Some s -> s
  | None -> Stdlib.max 1 (window / 4)

(* [win], or the Hann window, of [window] points beside [x], whole on each of
   its devices. *)
let taper ~by x dt ~window = function
  | None -> hann_by ~by (beside x) dt window
  | Some w ->
      if not (Prim.has_shape w [| window |]) then
        invalid_argf "%s: win %a is not [%d]" by pp_value w window;
      w

let stft dt ~window ?step ?win x =
  let by = "Nx.stft" in
  let step = frame_step ~window step in
  if ndim x = 0 then invalid_argf "%s: %a has no axis" by pp_value x;
  if window < 1 || step < 1 then
    invalid_argf "%s: window %d, step %d" by window step;
  if window > dim (-1) x then
    invalid_argf "%s: window %d exceeds the last axis of %a" by window pp_value
      x;
  Eval.composite ~by (given "win" win @ [ Arg ("x", x) ]) @@ fun () ->
  let w = taper ~by x (dtype x) ~window win in
  let frames = sliding_window_by ~by ~window ~step x in
  rfft_by ~by dt (mul_by ~by frames w)

let istft dt ~window ?step ?win ?length z =
  let by = "Nx.istft" in
  (* The taper is read by the signal's map and the envelope's. *)
  let win = Option.map (Donate.read ~by) win in
  let step = frame_step ~window step in
  let r = ndim z in
  if r < 2 then invalid_argf "%s: %a has fewer than two axes" by pp_value z;
  if window < 1 then invalid_argf "%s: window %d" by window;
  if step < 1 || step > window then
    invalid_argf "%s: step %d is outside [1, %d]" by step window;
  let bins = (window / 2) + 1 in
  if dim (-1) z <> bins then
    invalid_argf "%s: %a has not %d bins" by pp_value z bins;
  (match length with
  | Some l when l < 1 -> invalid_argf "%s: length %d" by l
  | _ -> ());
  let frames = dim (-2) z in
  let points = ((frames - 1) * step) + window in
  Eval.composite ~by (given "win" win @ [ Arg ("z", z) ]) @@ fun () ->
  let w = taper ~by z dt ~window win in
  (* Overlap-add is the adjoint of taking the frames. *)
  let added t =
    combine_patches_by ~by ~stride:[| step |] ~output_size:[| points |]
      ~kernel_size:[| window |]
      (matrix_transpose_by ~by t)
  in
  let signal = added (mul_by ~by (irfft_by ~by dt ~s:[ window ] z) w) in
  let envelope =
    added (Eval.broadcast ~by [| frames; window |] (mul_by ~by w w))
  in
  (* Where every frame's taper is zero both are, and the sample is [0.]. *)
  let silent =
    comparison ~by (Compare Equal) envelope (like ~by envelope 0.)
  in
  let safe = ternary ~by Where silent (like ~by envelope 1.) envelope in
  let y = binary ~by (Binary Fdiv) signal safe in
  match length with None -> y | Some l -> resized ~by y [ r - 2 ] [ l ]

(* Printing *)

let pp_dtype = D.pp

(* Past [elided] elements, an axis longer than [2 * edge] prints its first and
   last [edge] elements around [...], and a float prints to [digits]
   significant digits. *)
let elided = 1000
let edge = 3
let digits = 8

(* [a]'s elements as nested rows, a 0-d array's as its one element. The
   last axis's elements fill lines; each outer axis puts its entries one per
   line, aligned after its bracket. An empty row counts as an element, so that
   a long axis of them is cut too. *)
let pp_elements (type v s) ppf (a : (v, s) Nx_array.t) =
  let dt = Nx_array.dtype a and s = Nx_array.Layout.shape (Nx_array.layout a) in
  let r = Iarray.length s in
  (* The count stops past [elided], so that the axes of an empty value, which
     may be of any length, cannot overflow it. *)
  let count n d =
    if n > elided || d > elided then elided + 1 else n * Stdlib.max d 1
  in
  let cut = Iarray.fold_left count 1 s > elided in
  let pp_value = D.pp_value ~digits dt in
  let i = Array.make r 0 in
  let rec row axis =
    if axis = r then pp_value ppf (Nx_array.get a (Iarray.of_array i))
    else begin
      let d = Iarray.get s axis in
      let shown j = (not cut) || d <= 2 * edge || j < edge || j >= d - edge in
      let sep () =
        Format.pp_print_char ppf ',';
        if axis = r - 1 then Format.pp_print_space ppf ()
        else Format.pp_print_cut ppf ()
      in
      if axis = r - 1 then Format.pp_open_hovbox ppf 1
      else Format.pp_open_vbox ppf 1;
      Format.pp_print_char ppf '[';
      for j = 0 to d - 1 do
        if shown j then begin
          if j > 0 then sep ();
          i.(axis) <- j;
          row (axis + 1)
        end
        else if j = edge then begin
          sep ();
          Format.pp_print_string ppf "..."
        end
      done;
      Format.fprintf ppf "]@]"
    end
  in
  row 0

let pp ppf x =
  let set ppf p =
    let s = Devices.set p in
    if Devices.number s <> Devices.number Devices.host then
      Format.fprintf ppf " on %a" Devices.pp s
  in
  (* What follows the header, read before anything prints: a failed check
     raises out of the print, as out of any read, with nothing printed. *)
  let note f = `Note f in
  let rest =
    match x with
    | Value.Traced { owner; _ } ->
        note (fun ppf -> Format.fprintf ppf " traced by %s" owner.name)
    | Value.Array _ | Value.Shards _ | Value.Handle _ -> (
        match Prim.dead x with
        | Some why -> note (fun ppf -> Format.fprintf ppf ", %s" why)
        | None -> (
            let lost d why =
              note (fun ppf ->
                  Format.fprintf ppf ", lost with %s: %s" (Rig.name d) why)
            in
            let unread why =
              note (fun ppf -> Format.fprintf ppf ", unread: %s" why)
            in
            (* Only the copy may leave the value unread: a check's failure
               raises whatever it is. *)
            match read_copy ~by:"Nx.pp" x with
            | exception Rig.Lost (d, why) -> lost d why
            | exception Invalid_argument why -> unread why
            | (_, a) as r -> (
                match read_wait r with
                | () -> `Elements a
                | exception Rig.Lost (d, why) -> lost d why)))
  in
  let header () =
    Format.fprintf ppf "%s %a" (D.name (dtype x)) pp_shape (shape x);
    set ppf (placement x)
  in
  (* From two axes on, the elements start a line of their own; a vector's
     do where it does not fit beside the header; a 0-d value's never. *)
  if ndim x >= 2 then Format.pp_open_vbox ppf 0
  else if ndim x = 1 then Format.pp_open_hvbox ppf 0
  else Format.pp_open_hbox ppf ();
  header ();
  (match rest with
  | `Elements a -> Format.fprintf ppf "@ %a" pp_elements a
  | `Note f -> f ppf);
  Format.pp_close_box ppf ()

let to_string x = Format.asprintf "%a" pp x
let print x = Format.printf "%a@." pp x

(* Structures *)

type ('v, 's, 'd) tensor = ('v, 's, 'd) t

module Ptree = struct
  include Ptree

  (* One handle per value: a value at several leaves, dead from its first,
     is given the handle that leaf took, found by physical equality. A
     leaf's path is formatted only where the leaf is dead and no earlier leaf
     held it. *)
  let donate (type d) s x =
    let given = ref [] in
    let at p a =
      match Prim.dead a with
      | None ->
          let h = donate a in
          given := (Obj.repr a, Value.Any h) :: !given;
          h
      | Some _ -> (
          match List.assq_opt (Obj.repr a) !given with
          | Some h -> Prim.expect (dtype a) (h : d Value.any)
          | None ->
              let by = Format.asprintf "Nx.Ptree.donate: %a" pp_path p in
              Prim.alive ~by a;
              a)
    in
    map_by ~by:"Nx.Ptree.donate" s at x

  (* [x]'s arrays as operands, in walk order. *)
  let operands ~by s x =
    List.rev (fold_by ~by s (fun _ a acc -> Value.Any a :: acc) x [])

  (* The vector's arrays are the float and complex ones: [components dt a] is
     [a]'s real components at [dt], a complex array's real then imaginary parts,
     none for another dtype. *)
  let components (type v s c d) ~by (dt : (float, c) dtype)
      (a : (v, s, d) tensor) : (float, c, d) tensor list =
    match D.kind (dtype a) with
    | D.Float -> [ cast_by ~by dt a ]
    | D.Complex -> [ real_by ~by dt a; imag_by ~by dt a ]
    | D.Signed | D.Unsigned | D.Boolean -> []

  (* [a] scaled by the 0-d [k] in its own format, part by part for a complex
     [a], so that a part never meets the other's infinity. *)
  let scaled (type v s c d) ~by (k : (float, c, d) tensor)
      (a : (v, s, d) tensor) : (v, s, d) tensor option =
    match D.kind (dtype a) with
    | D.Float | D.Complex -> Some (times_real ~by k a)
    | D.Signed | D.Unsigned | D.Boolean -> None

  (* Refuses a factor with axes. *)
  let factor ~by k =
    if ndim k <> 0 then invalid_argf "%s: %a is not 0-d" by pp_value k

  (* [stack]'s own arrays: the one top-level [stack], which [stack] below
     hides inside this module. *)
  let stack_arrays = stack

  let stack s = function
    | [] -> invalid_argf "Nx.Ptree.stack: no value"
    | x0 :: rest as xs ->
        let by = "Nx.Ptree.stack" in
        List.iteri
          (fun i x ->
            let that = Printf.sprintf "in value %d" (i + 1) in
            same_leaves ~by s ~this:"in value 0" x0 ~that x)
          rest;
        (* The arrays at one path, one per value: the rows' transpose. *)
        let rec columns = function
          | [] :: _ | [] -> []
          | rows -> List.map List.hd rows :: columns (List.map List.tl rows)
        in
        (* A value may stand at several paths, so each stack reads it lent. *)
        let column = function
          | [] -> assert false (* every value has an array at each path *)
          | P a0 :: rest ->
              let arrays = a0 :: List.map (unpack (dtype a0)) rest in
              P (stack_arrays (List.map (Donate.read ~by) arrays))
        in
        let rows = List.map (fun x -> fst (flatten_by ~by s x)) xs in
        rebuild s ~like:x0 (List.map column (columns rows))

  (* Refuses arrays of two shapes at one path. *)
  let same_shape ~by p a b =
    if shape a <> shape b then
      invalid_argf "%s: %a: shape %a in the first value, %a in the second" by
        pp_path p pp_shape (shape a) pp_shape (shape b)

  (* Where a 0-d result over [x]'s arrays lies: at the first array's
     placement in walk order, whole on each of its devices. *)
  let first_placement (type d) ~by s x : d Devices.placement =
    match (operands ~by s x : d Value.any list) with
    | Value.Any a :: _ -> beside a
    | [] -> invalid_argf "%s: the structure holds no array to lie beside" by

  let dot (type c d) s (dt : (float, c) dtype) x y : (float, c, d) tensor =
    let by = "Nx.Ptree.dot" in
    alive_all ~by (operands ~by s x @ operands ~by s y);
    let read = Donate.lent in
    let acc = ref (fill ~by (first_placement ~by s x) dt [||] 0.) in
    let term : type v r.
        Path.t -> (v, r, d) tensor -> (v, r, d) tensor -> (v, r, d) tensor =
     fun p a b ->
      same_shape ~by p a b;
      Eval.numbered ~by [ Any a; Any b ] @@ fun () ->
      List.iter2
        (fun u w ->
          acc := binary ~by (Binary Add) !acc (vdot_by ~by u w))
        (components ~by dt (read a))
        (components ~by dt (read b));
      a
    in
    ignore (zip ~by s term x y);
    !acc

  (* The norm of [x]'s components, scaled by their largest magnitude [m] so that
     no square overflows or underflows to nothing where the result is
     representable, computed at [dt]'s carrier, float32 for a narrower float. *)
  let norm (type c d) s (dt : (float, c) dtype) x : (float, c, d) tensor =
    let by = "Nx.Ptree.norm" in
    alive_all ~by (operands ~by s x);
    let read = Donate.lent in
    let (D.Any_float w) = Nx_kernel.float_carrier dt in
    let add_components _ a acc =
      List.rev_append (components ~by w (read a)) acc
    in
    let xs =
      fold_by ~by s add_components x [] |> List.filter (fun u -> numel u > 0)
    in
    let p = first_placement ~by s x in
    let zero = fill ~by p w [||] 0. and one = fill ~by p w [||] 1. in
    let largest m u =
      binary ~by (Binary Maximum) m (reduction ~by Max (unary ~by Abs u))
    in
    let m = List.fold_left largest zero xs in
    let unbounded = predicate ~by (fun dt x -> infinite dt x) Or false m in
    let degenerate = comparison ~by (Compare Equal) m zero in
    let safe =
      ternary ~by Where (logical ~by Or degenerate unbounded) one m
    in
    let sum =
      List.fold_left
        (fun acc u ->
          let u = binary ~by (Binary Fdiv) u safe in
          binary ~by (Binary Add) acc (vdot_by ~by u u))
        zero (List.rev xs)
    in
    let root = mul_by ~by safe (unary ~by Sqrt sum) in
    cast_by ~by dt (ternary ~by Where unbounded m root)

  let scale (type d) s (k : (float, _, d) tensor) x =
    let by = "Nx.Ptree.scale" in
    factor ~by k;
    alive_all ~by (Value.Any k :: operands ~by s x);
    let read = Donate.lent in
    let k = read k in
    let f : type v r. Path.t -> (v, r, d) tensor -> (v, r, d) tensor =
     fun _ a ->
      Eval.numbered ~by [ Any k; Any a ] @@ fun () ->
      let a = read a in
      Option.value ~default:a (scaled ~by k a)
    in
    map_by ~by s f x

  let axpy (type d) s (k : (float, _, d) tensor) x y =
    let by = "Nx.Ptree.axpy" in
    factor ~by k;
    alive_all ~by ((Value.Any k :: operands ~by s x) @ operands ~by s y);
    let read = Donate.lent in
    let k = read k in
    let f : type v r.
        Path.t -> (v, r, d) tensor -> (v, r, d) tensor -> (v, r, d) tensor =
     fun p a b ->
      same_shape ~by p a b;
      Eval.numbered ~by [ Any k; Any a; Any b ] @@ fun () ->
      let b = read b in
      match scaled ~by k (read a) with
      | Some ka -> binary ~by (Binary Add) ka b
      | None -> b
    in
    zip ~by s f x y

  (* The arrays of [x], a value of [U], in walk order: at its parameter's
     positions, and its fixed ones too where [fixed]. *)
  let arrays (type v s d) ~(kept : (d, d) visitor) (module U : S) ~fixed
      (x : ((v, s, d) tensor, d) U.t) =
    let seen = ref [] in
    let note a =
      seen := Value.Any a :: !seen;
      a
    in
    let noted =
      if fixed then
        { by = kept.by; tensor = (fun _ a -> note a); report = unreported }
      else kept
    in
    ignore (walk (module U) note noted x);
    List.rev !seen

  (* [x] with each array [walk] visits at [p], as [Nx.place]. The walk's
     type keeps its arrays from being seen at their own set before they move,
     so each is checked live as it moves, its path formatted only if dead. *)
  let placed ~by (walk : 'a 'b. ('a, 'b, 'd, 'e) Walk.cursor -> 's -> 't)
      (p : 'e Placement.t) x =
    let tensor path a =
      if Option.is_some (Prim.dead a) then
        Prim.alive ~by:(Format.asprintf "%s: %a" by pp_path path) a;
      Eval.place ~by p (Donate.lent a)
    in
    walk_fixed walk { by; tensor; report = (fun _ _ -> ()) } x

  (* [U]'s positions walked as fixed arrays. [U.walk] reaches every array at its
     own set, so all are checked before any moves. *)
  let place (type v s d e) (module U : S) (p : e Placement.t)
      (x : ((v, s, d) tensor, d) U.t) : ((v, s, e) tensor, e) U.t =
    let by = "Nx.Ptree.place" in
    alive_all ~by (arrays ~kept:(kept ~by) (module U) ~fixed:true x);
    placed ~by (fun c x -> Walk.under U.walk Walk.tensor c x) p x

  let place_fixed (walk : 'a 'b. ('a, 'b, 'd, 'e) Walk.cursor -> 's -> 't) p x =
    placed ~by:"Nx.Ptree.place_fixed" walk p x

  (* [Ptree.cast]'s visitor, made once. *)
  let cast_kept = { by = "Nx.Ptree.cast"; tensor = same; report = unreported }

  let cast (type v s w r d) (module U : S) (dt : (w, r) dtype)
      (x : ((v, s, d) tensor, d) U.t) : ((w, r, d) tensor, d) U.t =
    let by = cast_kept.by in
    alive_all ~by (arrays ~kept:cast_kept (module U) ~fixed:false x);
    (* A value of a representation that walks is its walk at [dt], at its own
       dtype too, so that a walk that refuses names [Nx.Ptree.cast] and its
       path. *)
    let leaf (c : _ Value.cursor) a =
      match rewalk c.visitor c.path dt a with
      | Some y -> y
      | None -> cast_by ~by dt (Donate.lent a)
    in
    U.walk { Value.path = Path.root; leaf; visitor = cast_kept } x
end

(* Each datum of a check, and how to read its elements as 0-d values. *)
type 'd datum =
  | Datum : ('d, 'e) Value.data * ('e -> 'd packed list) -> 'd datum

(* What [Nx.check] keeps of a stand-in of its rebuild at the call: nothing. *)
type ('v, 's, 'd) Value.payload += Stand_in : ('v, 's, 'd) Value.payload

(* The stand-ins' owner. *)
let stand_ins =
  Eval.inert ~name:"Nx.check"
    "a stand-in of Nx.check holds no bytes; a walk may read its shape, dtype \
     and placement"

let check s ok data fail =
  let by = "Nx.check" in
  let target = shape ok in
  let leaves = fst (Ptree.flatten_by ~by s data) in
  List.iter
    (fun (P x) ->
      let fits =
        match Prim.merge (shape x) target with
        | Ok s -> s = target
        | Error _ -> false
      in
      if not fits then
        invalid_argf "%s: %a does not broadcast to %a" by pp_value x pp_shape
          target)
    leaves;
  (* [fail]'s structure is rebuilt from 0-d arrays when the failure raises,
     maybe at a later wait: a walk that refuses them raises now. It is tried
     over stand-ins of no bytes where the 0-d arrays would lie, so that it
     computes nothing. An inert interpretation owns them, so every operation and
     read refuses them. The structure of stand-ins it makes is the one the
     failure rebuilds from, so that a pending failure holds none of [data]. *)
  let stand_in (P x) =
    let form =
      {
        Value.dtype = dtype x;
        layout = Nx_array.Layout.contiguous [||];
        placement = beside x;
      }
    in
    P (Eval.traced stand_ins form Stand_in)
  in
  let skeleton =
    match Ptree.rebuild s ~like:data (List.map stand_in leaves) with
    | skeleton -> skeleton
    | exception Invalid_argument m ->
        invalid_argf "%s: the structure's walk refuses 0-d arrays: %s" by m
  in
  let rec datum = function
    | [] -> Datum (Value.[], fun () -> [])
    | P x :: rest ->
        let (Datum (d, read)) = datum rest in
        let at = beside x and dt = dtype x in
        let read (v, e) = P (fill ~by at dt [||] v) :: read e in
        Datum (Value.( :: ) (Eval.broadcast ~by target x, d), read)
  in
  let operands = Value.Any ok :: List.map (fun (P x) -> Value.Any x) leaves in
  Eval.numbered ~by operands @@ fun () ->
  let (Datum (d, read)) = datum leaves in
  let fail i e = fail i (Ptree.rebuild s ~like:skeleton (read e)) in
  Eval.eval ~by (Value.Check { ok; data = d; fail; lanes = 0 })

(* The interval of [p · c_{n-1}] among the running maximum [c] of the
   positive weights' prefix sums. A zero weight's prefix sum is masked to 0,
   so its interval is empty; the clamp to the last positive weight catches a
   point whose image rounds to [c_{n-1}] or past it. *)
let inverse_cdf w u =
  let by = "Nx.inverse_cdf" in
  if ndim w <> 1 then invalid_argf "%s: w %a is not 1-d" by pp_value w;
  if ndim u <> 1 then invalid_argf "%s: u %a is not 1-d" by pp_value u;
  let n = dim 0 w in
  if n = 0 then invalid_argf "%s: w is empty" by;
  Eval.composite ~by [ Arg ("w", w); Arg ("u", u) ] @@ fun () ->
  let w = Donate.read ~by w and u = Donate.read ~by u in
  check Ptree.tensor (greater_equal_s w 0.) w (fun i x ->
      Invalid_argument
        (Format.asprintf "%s: weight %a is %a, not a non-negative number" by
           pp_shape i pp_float (item [] x)));
  let positive = greater_s w 0. in
  check Ptree.unit (any positive) () (fun _ () ->
      Invalid_argument (by ^ ": no weight is positive"));
  check Ptree.tensor
    (logical_and (greater_equal_s u 0.) (less_equal_s u 1.))
    u
    (fun i x ->
      Invalid_argument
        (Format.asprintf "%s: point %a is %a, not in [0, 1]" by pp_shape i
           pp_float (item [] x)));
  let c = cummax (where positive (cumsum w) (zeros_like w)) in
  let total = get [ n - 1 ] c in
  check Ptree.unit (isfinite total) () (fun _ () ->
      Invalid_argument
        (by ^ ": a weight is infinite, or the weights' sum overflows"));
  let i = searchsorted ~side:`Right c (mul u total) in
  let last =
    add_s (neg (argmax (flip ~axes:[ 0 ] positive))) (Int64.of_int (n - 1))
  in
  minimum i last

(* The scan by [Pairwise.circuit], whose states are the structure's arrays: each
   combination rebuilds two runs as structures for [f] and flattens its
   result. *)
let associative_scan ?axis:(a = 0) s f x =
  let by = "Nx.associative_scan" in
  let flat y =
    fst (Ptree.flatten_by ~by s y)
    |> List.map (fun (P t) -> Value.Any t)
    |> Array.of_list
  in
  let structure states =
    Ptree.rebuild s ~like:x
      (Array.to_list (Array.map (fun (Value.Any t) -> P t) states))
  in
  let states = flat x in
  let axes = Array.map (fun (Value.Any t) -> axis ~by t a) states in
  Array.iteri
    (fun k (Value.Any t) ->
      let (Value.Any t0) = states.(0) in
      if Prim.dim t axes.(k) <> Prim.dim t0 axes.(0) then
        invalid_argf "%s: %a and %a differ along axis %d" by pp_value t0
          pp_value t a)
    states;
  (* [f] of two runs, checked to keep its operands' visits, dtypes and
     shapes. The runs are slices, views that share the reads' memory, so a run
     [f] keeps stays readable after the call. *)
  let combine _ earlier later =
    let operand = structure earlier in
    let y = f operand (structure later) in
    Ptree.same_leaves ~by s ~this:"in f's result" y ~that:"in its operand"
      operand;
    flat y
  in
  if Array.length states = 0 then x
  else
    structure
      (Pairwise.circuit ~by axes combine
         (Array.map
            (fun (Value.Any t) -> Value.Any (Donate.read ~by t))
            states))

(* Functions of several operations *)

type 'd arg = 'd Eval.arg =
  | Arg : string * ('v, 's, 'd) t -> 'd arg
  | Parts : string * string * 'd packed list -> 'd arg

let composite = Eval.composite

(* Operations as data *)

module Prim = struct
  type ('v, 's, 'd) form = ('v, 's, 'd) Value.form = {
    dtype : ('v, 's) dtype;
    layout : Nx_array.Layout.t;
    placement : 'd Placement.t;
  }

  type 'd any = 'd Value.any = Any : ('v, 's, 'd) t -> 'd any
  type 'd load = 'd Value.load =
    | Plain : ('v, 's, 'd) t -> 'd load
    | Padded : {
        x : ('v, 's, 'd) t;
        fill : 'v;
        pad : Nx_kernel.pad;
      }
        -> 'd load

  (* Declared before [reductions] and [outs]: an unannotated [Prim.[ ... ]] is
     the list type declared last, [outs]. *)
  type ('d, 'e) data = ('d, 'e) Value.data =
    | [] : ('d, unit) data
    | ( :: ) : ('v, 's, 'd) Value.t * ('d, 'e) data -> ('d, 'v * 'e) data

  type ('d, 'a) reduction = ('d, 'a) Value.reduction =
    | Monoid :
        Nx_kernel.monoid * int * ('v, 's) dtype
        -> ('d, ('v, 's, 'd) Value.t) reduction
    | Logsumexp : int * ('v, 's) dtype -> ('d, ('v, 's, 'd) Value.t) reduction
    | Moments :
        int * ('v, 's) dtype
        -> ('d, ('v, 's, 'd) Value.t * ('v, 's, 'd) Value.t) reduction
    | Arg :
        Nx_kernel.extreme * int * ('v, 's) dtype
        -> ( 'd,
             ('v, 's, 'd) Value.t * (int64, Dtype.int64_elt, 'd) Value.t )
           reduction

  type ('d, 'r) reductions = ('d, 'r) Value.reductions =
    | [] : ('d, unit) reductions
    | ( :: ) :
        ('d, 'a) reduction * ('d, 'r) reductions
        -> ('d, 'a * 'r) reductions

  type ('d, 'r) outs = ('d, 'r) Value.outs =
    | [] : ('d, unit) outs
    | ( :: ) : ('v, 's) dtype * ('d, 'r) outs -> ('d, ('v, 's, 'd) t * 'r) outs

  type 'd outputs = 'd Prim.outputs =
    | Outputs : ('d, 'r) outs * ('r -> 'd any list) -> 'd outputs

  let outputs = Prim.outputs

  type 'd index = (int64, Dtype.int64_elt, 'd) Value.t

  type ('d, 'r) fft = ('d, 'r) Value.fft =
    | C2c : {
        direction : Nx_kernel.direction;
        axes : int iarray;
        x : (Complex.t, 's, 'd) Value.t;
      }
        -> ('d, (Complex.t, 's, 'd) Value.t) fft
    | R2c : {
        dtype : (Complex.t, 'c) dtype;
        axes : int iarray;
        x : (float, 's, 'd) Value.t;
      }
        -> ('d, (Complex.t, 'c, 'd) Value.t) fft
    | C2r : {
        dtype : (float, 'r) dtype;
        n : int;
        axes : int iarray;
        x : (Complex.t, 's, 'd) Value.t;
      }
        -> ('d, (float, 'r, 'd) Value.t) fft

  type ('d, 'r) linalg = ('d, 'r) Value.linalg =
    | Cholesky : {
        triangle : Nx_kernel.triangle;
        a : ('v, 's, 'd) Value.t;
      }
        -> ('d, ('v, 's, 'd) Value.t) linalg
    | Lu :
        ('v, 's, 'd) Value.t
        -> ('d, ('v, 's, 'd) Value.t * 'd index * 'd index) linalg
    | Qr : {
        factors : Nx_kernel.factors;
        a : ('v, 's, 'd) Value.t;
      }
        -> ('d, ('v, 's, 'd) Value.t * ('v, 's, 'd) Value.t) linalg
    | Svd_values : {
        dtype : (float, 'r) dtype;
        a : ('v, 's, 'd) Value.t;
      }
        -> ('d, (float, 'r, 'd) Value.t) linalg
    | Svd : {
        factors : Nx_kernel.factors;
        dtype : (float, 'r) dtype;
        a : ('v, 's, 'd) Value.t;
      }
        -> ( 'd,
             (float, 'r, 'd) Value.t
             * ('v, 's, 'd) Value.t
             * ('v, 's, 'd) Value.t )
           linalg
    | Eigh_values : {
        dtype : (float, 'r) dtype;
        a : ('v, 's, 'd) Value.t;
      }
        -> ('d, (float, 'r, 'd) Value.t) linalg
    | Eigh : {
        dtype : (float, 'r) dtype;
        a : ('v, 's, 'd) Value.t;
      }
        -> ('d, (float, 'r, 'd) Value.t * ('v, 's, 'd) Value.t) linalg
    | Eig_values : {
        dtype : (Complex.t, 'c) dtype;
        a : ('v, 's, 'd) Value.t;
      }
        -> ('d, (Complex.t, 'c, 'd) Value.t) linalg
    | Eig : {
        dtype : (Complex.t, 'c) dtype;
        a : ('v, 's, 'd) Value.t;
      }
        -> ( 'd,
             (Complex.t, 'c, 'd) Value.t * (Complex.t, 'c, 'd) Value.t )
           linalg
    | Solve_triangular : {
        triangle : Nx_kernel.triangle;
        adjoint : bool;
        unit_diagonal : bool;
        a : ('v, 's, 'd) Value.t;
        b : ('v, 's, 'd) Value.t;
      }
        -> ('d, ('v, 's, 'd) Value.t) linalg

  type 'd scale = 'd Value.scale =
    | Exponent of (int, Dtype.int8_unsigned_elt, 'd) Value.t
    | Value : ('v, 's, 'd) Value.t -> 'd scale

  type 'r t = 'r Value.prim =
    | Map : {
        layout : Nx_array.Layout.t;
        prog : Nx_kernel.Prog.t;
        outs : ('d, 'r) outs;
        loads : 'd load iarray;
        at : 'd Placement.t option;
      }
        -> 'r t
    | Reduce : {
        layout : Nx_array.Layout.t;
        axes : int iarray;
        prog : Nx_kernel.Prog.t;
        reductions : ('d, 'r) reductions;
        loads : 'd load iarray;
        at : 'd Placement.t option;
      }
        -> 'r t
    | Scan : {
        layout : Nx_array.Layout.t;
        axis : int;
        prog : Nx_kernel.Prog.t;
        reduction : ('d, 'r) reduction;
        loads : 'd load iarray;
        carry : 'd any option;
        at : 'd Placement.t option;
      }
        -> 'r t
    | Gather : {
        axis : int;
        idx : (int64, Dtype.int64_elt, 'd) Value.t;
        x : ('v, 's, 'd) Value.t;
      }
        -> ('v, 's, 'd) Value.t t
    | Gather_ranges : {
        size : int;
        starts : (int64, Dtype.int64_elt, 'd) Value.t;
        ends : (int64, Dtype.int64_elt, 'd) Value.t;
        x : ('v, 's, 'd) Value.t;
      }
        -> ('v, 's, 'd) Value.t t
    | Scatter : {
        combine : Nx_kernel.combine;
        unique : bool;
        axis : int;
        idx : (int64, Dtype.int64_elt, 'd) Value.t;
        updates : ('v, 's, 'd) Value.t;
        into : ('v, 's, 'd) Value.t;
      }
        -> ('v, 's, 'd) Value.t t
    | Sort : {
        axis : int;
        descending : bool;
        k : int option;
        x : ('v, 's, 'd) Value.t;
      }
        -> (('v, 's, 'd) Value.t * (int64, Dtype.int64_elt, 'd) Value.t) t
    | Unique : {
        size : int;
        keys : (int64, Dtype.int64_elt, 'd) Value.t;
      }
        -> ((int64, Dtype.int64_elt, 'd) Value.t
           * (int64, Dtype.int64_elt, 'd) Value.t
           * (int64, Dtype.int64_elt, 'd) Value.t
           * (int64, Dtype.int64_elt, 'd) Value.t)
           t
    | Fold : {
        shape : int iarray;
        pad : Nx_kernel.pad;
        x : ('v, 's, 'd) Value.t;
      }
        -> ('v, 's, 'd) Value.t t
    | Assemble : {
        dtype : ('v, 's) dtype;
        shape : int iarray;
        fill : 'v;
        pieces : (Nx_array.Move.range iarray * ('v, 's, 'd) Value.t) list;
      }
        -> ('v, 's, 'd) Value.t t
    | Contract : {
        batch : (int * int) iarray;
        contracting : (int * int) iarray;
        acc : Nx_array.Dtype.any;
        out : ('v, 's) dtype;
        a : ('a, 'b, 'd) Value.t;
        b : ('c, 'e, 'd) Value.t;
        init : ('v, 's, 'd) Value.t option;
        a_scale : 'd scale option;
        b_scale : 'd scale option;
        segments : 'd index Nx_kernel.segments option;
        sum : bool;
      }
        -> ('v, 's, 'd) Value.t t
    | Fft : ('d, 'r) fft -> 'r t
    | Linalg : ('d, 'r) linalg -> 'r t
    | Copy : ('v, 's, 'd) Value.t -> ('v, 's, 'd) Value.t t
    | Move : Nx_array.Move.t * ('v, 's, 'd) Value.t -> ('v, 's, 'd) Value.t t
    | Bitcast : ('w, 'r) dtype * ('v, 's, 'd) Value.t -> ('w, 'r, 'd) Value.t t
    | Place : 'e Placement.t * ('v, 's, 'd) Value.t -> ('v, 's, 'e) Value.t t
    | Check : {
        ok : (bool, Dtype.bool_elt, 'd) Value.t;
        data : ('d, 'e) data;
        fail : int array -> 'e -> exn;
        lanes : int;
      }
        -> unit t
    | Attention : {
        prog : Nx_kernel.Prog.t;
        scale : float;
        acc : (float, 'a) dtype;
        out : ('w, 'r) dtype;
        q : ('v, 's, 'd) Value.t;
        kv : ('v, 's, 'd) kv;
        lengths : 'd index option;
        starts : 'd index option;
        loads : 'd any iarray;
      }
        -> (('w, 'r, 'd) Value.t * (float, 'a, 'd) Value.t) t

  type operands = Prim.operands = Operands : 'd any list -> operands

  let reduction = Prim.reduction
  let reductions = Prim.reductions
  let name = Prim.name
  let kind = Prim.kind
  let pp = Prim.pp
  let operands = Prim.operands
  let iteri = Prim.iteri
  let map = Prim.map
  let mapi = Prim.mapi
  let lanes_named = Prim.lanes_named
  let failure = Prim.failure
  let form = Prim.form
  let results = Prim.results
  let iter_results = Prim.iter_results

  type origin = Prim.origin = { start : int array; extents : int array }

  type engine = Partition.engine = {
    run :
      'r 'd.
      by:string ->
      ?into:'d any ->
      origin:origin ->
      unit Placement.t ->
      Nx_array.Layout.t array ->
      'r t ->
      'r;
    piece : 'v 's 'd. ('v, 's, 'd) Value.t -> int -> ('v, 's, 'd) Value.t;
    view :
      'v 's 'd. Nx_array.Move.t -> ('v, 's, 'd) Value.t -> ('v, 's, 'd) Value.t;
    bring :
      'v 's 'd 'e.
      'e Placement.t ->
      (('v, 's, 'd) Value.t * Nx_array.Move.range array) list ->
      ('v, 's, 'e) Value.t;
    gather :
      'v 's 'd 'e.
      'e Placement.t ->
      ('v, 's) dtype ->
      int iarray ->
      (Nx_array.Move.range array
      * ('v, 's, 'd) Value.t
      * Nx_array.Move.range array)
      list ->
      ('v, 's, 'e) Value.t;
    assemble :
      'v 's 'd 'e.
      'e Placement.t ->
      int array ->
      ('v, 's) dtype ->
      ('v, 's, 'd) Value.t option array ->
      ('v, 's, 'e) Value.t;
  }

  let partition = Eval.partition
  let offset = Prim.offset

  let pieces p shape =
    Devices.check_rank ~by:"Nx.Prim.pieces" p (Array.length shape);
    Array.init (Devices.size p) (fun j ->
        (Devices.nth p j, Devices.window p shape j))

  type interpretation = Value.interpretation
  type reach = Value.reach = Values | Extent
  type ('v, 's, +'d) payload = ('v, 's, 'd) Value.payload = ..

  let interpret = Eval.interpret

  type walker = Value.walker = {
    walk :
      'v 's 'w 'r 'a 'b 'd 'e.
      by:string ->
      ('a, 'b, 'd, 'e) Ptree.Walk.cursor ->
      ('w, 'r) dtype ->
      ('v, 's, 'd) Value.t ->
      ('w, 'r, 'e) Value.t;
  }

  type answer = Eval.answer = {
    answer : 'r. by:string -> 'r Value.prim -> 'r option;
  }

  let represent = Eval.represent
  let inert = Eval.inert
  let traced = Eval.traced
  let twinned = Eval.twinned
  let payload = Eval.payload
  let owner = Eval.owner
  let named (i : interpretation) = i.name
  let donated = Donate.is_handle
  let lent = Donate.read
  let dead = Prim.dead
  let refusal = Eval.refusal
  let eval = Eval.eval
  module Consumer = struct
    type 'd t = 'd Donate.claim

    let with_ = Donate.with_consumer
    let arrays = Donate.arrays
    let value = Donate.value
    let take = Donate.take
    let takes = Donate.takes
  end

  (* [x] at [dt] and [set]'s brand where run-time facts allow it: a dtype and
     a set are each their own witness. *)
  let coerce (type v s d w r e) (dt : (v, s) dtype) (set : d Devices.t)
      (x : (w, r, e) Value.t) : (v, s, d) Value.t option =
    (* Inside nx, ['d Placement.t] is [place] at every ['d], so the annotation
       names the brands that [same]'s cast relates. *)
    let same : e Placement.t -> d Placement.t -> (e, d) Type.eq option =
      Placement.same
    in
    match
      (D.equal_witness (dtype x) dt, same (placement x) (Placement.on set))
    with
    | Some Type.Equal, Some Type.Equal -> Some x
    | _ -> None
end

(* Operators *)

module Infix = struct
  let ( + ) a b = add a b
  let ( - ) a b = sub a b
  let ( * ) a b = mul a b
  let ( / ) a b = div a b
  let ( ** ) a b = pow a b
  let ( ~- ) x = neg x
  let ( +$ ) x c = add_s x c
  let ( -$ ) x c = sub_s x c
  let ( *$ ) x c = mul_s x c
  let ( /$ ) x c = div_s x c
  let ( **$ ) x c = pow_s x c
  let ( land ) a b = bitwise_and a b
  let ( lor ) a b = bitwise_or a b
  let ( lxor ) a b = bitwise_xor a b
  let ( *@ ) a b = matmul a b
  let ( .%{} ) x p = get p x
  let ( .${} ) x idx = slice idx x
  let ( = ) a b = equal a b
  let ( <> ) a b = not_equal a b
  let ( < ) a b = less a b
  let ( <= ) a b = less_equal a b
  let ( > ) a b = greater a b
  let ( >= ) a b = greater_equal a b
  let ( =$ ) x c = equal_s x c
  let ( <>$ ) x c = not_equal_s x c
  let ( <$ ) x c = less_s x c
  let ( <=$ ) x c = less_equal_s x c
  let ( >$ ) x c = greater_s x c
  let ( >=$ ) x c = greater_equal_s x c
  let ( && ) a b = logical_and a b
  let ( || ) a b = logical_or a b
end
