(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Scatter arithmetic and moves of complex64 arrays aligned to their parts,
   shared by the AMD and CUDA suites. *)

open Windtrap
open Elements
module Support = Nx_kernels_support

let done_ r =
  if r <> A.Done then
    failf "the kernels answered %a" Nx_array_support.pp_answer r

let complex (D.Any dt) = D.is D.Complex dt

(* Draw a signed integer times a power of two, with occasional negative zeros.
   With [specials], also draw NaNs and infinities. *)
let value ?(specials = false) dt rs =
  let r = Random.State.int rs 64 in
  if r < 4 then -0.
  else if specials && r = 4 then Float.nan
  else if specials && r = 5 then Float.infinity
  else if specials && r = 6 then Float.neg_infinity
  else
    let e = if is_narrow dt then 3 else 12 in
    let k = Float.of_int (Random.State.int rs 4095 - 2047) in
    Float.ldexp k (Random.State.int rs ((2 * e) + 1) - e - 11)

(* Arithmetic in the format a sum computes in: float64, or float32. *)
let wide (D.Any dt) = D.bits dt = if D.is D.Complex dt then 128 else 64
let add dt a b = if wide dt then a +. b else round32 (a +. b)

(* An element's parts. *)
let parts dt e =
  if is_narrow dt then [| decode dt e |]
  else if complex dt then
    let h = String.length e / 2 in
    if h = 4 then [| get32 e 0; get32 e 4 |] else [| get64 e 0; get64 e 8 |]
  else if String.length e = 4 then [| get32 e 0 |]
  else [| get64 e 0 |]

let ints (b : Support.backend) s xs =
  Support.on b
    (A.of_array D.Int64 (Iarray.of_array s) (Array.map Int64.of_int xs))

(* Complex64 aligned to 4 bytes *)

(* A complex64 array of shape [s] holding [es], on [b]'s device with its first
   element at 4 mod 8 bytes, or on the host for nx.cpu. *)
let c64 (b : Support.backend) s es =
  let h = A.expect D.Complex64 (of_elements (D.Any D.Complex64) s es) in
  if Rig.equal b.device Rig.host then h
  else
    let n = total s in
    let buf = Rig.Buffer.create b.device ((8 * n) + 8) in
    let view = Rig.Buffer.view buf ~first:4 ~length:(8 * n) in
    let a = A.v D.Complex64 (L.contiguous (Iarray.of_array s)) view in
    A.transfer ~src:h ~dst:a;
    a

let c64s rs n =
  Array.init n (fun _ ->
      let part () =
        if Random.State.int rs 8 = 0 then -0. else value (D.Any D.Float32) rs
      in
      f32 (round32 (part ())) ^ f32 (round32 (part ())))

let misaligned backend =
  test "moves complex64 aligned to 4 bytes as nx.cpu does" @@ fun () ->
  let device = backend () in
  let check name move =
    let run b = elements (A.Any (move b)) in
    let want = run Support.cpu in
    equal ~msg:name (array (same (D.Any D.Complex64))) want (run device)
  in
  let rs () = Random.State.make [| 7 |] in
  let fresh b s = c64 b s (Array.make (total s) (String.make 8 '\000')) in
  let scatter c ~unique ?(in_place = false) ids (b : Support.backend) =
    let module K = (val b.kernels) in
    let r = rs () in
    let into = c64 b [| 5; 2 |] (c64s r 10) in
    let u = c64 b [| 4; 2 |] (c64s r 8) in
    let dst = if in_place then into else fresh b [| 5; 2 |] in
    done_ (K.scatter c ~unique ~axis:0 ~dst ~into (ints b [| 4; 2 |] ids) u);
    dst
  in
  let same_ids = [| 1; 0; 1; 4; 1; 4; 3; -1 |] in
  let distinct = [| 0; 4; 2; 1; 4; 0; 1; 3 |] in
  check "gather" (fun (b : Support.backend) ->
      let module K = (val b.kernels) in
      let x = c64 b [| 6; 3 |] (c64s (rs ()) 18) and dst = fresh b [| 5; 3 |] in
      let idx =
        ints b [| 5; 3 |] (Array.init 15 (fun i -> (i * 7 mod 8) - 1))
      in
      done_ (K.gather ~axis:0 ~dst idx x);
      dst);
  check "gather_ranges" (fun (b : Support.backend) ->
      let module K = (val b.kernels) in
      let x = c64 b [| 8; 2 |] (c64s (rs ()) 16) and dst = fresh b [| 6; 2 |] in
      done_
        (K.gather_ranges ~dst
           ~starts:(ints b [| 3 |] [| 5; 0; 2 |])
           ~ends:(ints b [| 3 |] [| 2; 3; 7 |])
           x);
      dst);
  check "scatter Set" (scatter Set ~unique:false same_ids);
  check "scatter Set ~unique" (scatter Set ~unique:true distinct);
  check "scatter Max" (scatter Max ~unique:false same_ids);
  check "scatter Min, in place"
    (scatter Min ~unique:false ~in_place:true same_ids);
  check "scatter Add" (scatter Add ~unique:false same_ids);
  check "scatter Add ~unique" (scatter Add ~unique:true distinct);
  check "assemble" (fun (b : Support.backend) ->
      let module K = (val b.kernels) in
      let r = rs () in
      let p0 = c64 b [| 2; 3 |] (c64s r 6)
      and p1 = c64 b [| 3; 2 |] (c64s r 6) in
      let dst = fresh b [| 4; 4 |] in
      let g start count = { M.start; count; step = 1 } in
      done_
        (K.assemble
           ~fill:{ Complex.re = 1.5; im = -0. }
           ~dst
           [|
             (Iarray.of_array [| g 0 2; g 0 3 |], p0);
             (Iarray.of_array [| g 1 3; g 2 2 |], p1);
           |]);
      dst);
  check "fold" (fun (b : Support.backend) ->
      let module K = (val b.kernels) in
      let pad =
        {
          Nx_kernel.lo = Iarray.of_array [| 1; 0 |];
          hi = Iarray.of_array [| 0; 1 |];
          interior = Iarray.of_array [| 0; 1 |];
          windows =
            Iarray.of_array
              [| { M.axis = 1; size = 2; step = 1; dilation = 2 } |];
        }
      in
      let xs = Result.get_ok (Nx_kernel.Shape.padded pad [| 3; 3 |]) in
      let x = c64 b xs (c64s (rs ()) (total xs)) and dst = fresh b [| 3; 3 |] in
      done_ (K.fold pad ~dst x);
      dst)
