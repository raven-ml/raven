(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The window law, through Nx: each device of a set computes its window of a
   result from the windows of the operands it holds (nx.mli, Routing), so an
   operation over values cut along axes its result keeps gives the result it
   gives on one device, lying at its operands' cuts. The memory devices compute
   with nx.cpu, whose association depends on no extent but the reduced one and
   whose transforms on no batch (nx_cpu.mli, its preamble and Fourier
   transforms), so the results compare bitwise but for which NaN a NaN result
   is, which no operation on numbers specifies. Then attention over keys and
   pools cut across devices (nx.mli, Attention). *)

open Windtrap
open Nx_support
module D = Nx_array.Dtype
module L = Nx_array.Layout
module Prog = Nx_kernel.Prog

let m = Nx_support.memory
let numel s = Array.fold_left ( * ) 1 s
let axes rank = List.init rank Fun.id

module Set1 = (val Nx.devices [ m 0 ])
module Set2 = (val Nx_support.devices [ m 0; m 1 ])
module Set3 = (val Nx_support.devices [ m 0; m 1; m 2 ])
module Set4 = (val Nx_support.devices [ m 0; m 1; m 2; m 3 ])

let mesh4 = Nx.Mesh.v Set4.v [ ("a", 2); ("b", 2) ]

(* Cases *)

(* Where an operation's operands lie on a set ['d]: [place x] at the
   placement the case draws, keeping its cuts of the axes [keep] holds;
   [at] that placement. *)
type 'd placer = {
  place :
    'v 's. ?keep:(int -> bool) -> ('v, 's, Nx.host) Nx.t -> ('v, 's, 'd) Nx.t;
  at : 'd Nx.Placement.t;
}

type run = { run : 'd. 'd placer -> 'd Nx.packed list }

(* An operation of a family over host operands, and the axes of its first result
   a placement may cut: an operand that holds such an axis holds it at the same
   position, and the first result at that position less the axes before it among
   [drops], which it reduces away. *)
type case = {
  family : string;
  show : Format.formatter -> unit;
  free : int list;
  drops : int list;
  run : run;
}

(* Float32 terms whose sums depend on their association, signed zeros and
   NaNs of both signs. *)
let terms = [ 1e7; -1e7; 1.; 0.1; 3.3; -2.5e-3; 0.; -0.; nan; -.nan ]

(* [terms] but NaN: a routine's iterations converge on them. *)
let finite = List.filter (fun x -> not (Float.is_nan x)) terms

let floats pool shape =
  Gen.map (Nx.create Nx.float32 shape)
    (Gen.array ~size:(Gen.constant (numel shape)) (Gen.of_list pool))

let f32 = floats terms
let matrix = floats finite

let i32 shape =
  Gen.map (Nx.create Nx.int32 shape)
    (Gen.array
       ~size:(Gen.constant (numel shape))
       (Gen.of_list [ 0l; 1l; -1l; 7l; Int32.max_int; Int32.min_int ]))

let c64 shape =
  let complex re = { Complex.re; im = -.re } in
  Gen.map
    (fun re -> Nx.create Nx.complex64 shape (Array.map complex re))
    (Gen.array ~size:(Gen.constant (numel shape)) (Gen.of_list terms))

(* Positions from [lo] to [hi] inclusive. *)
let positions lo hi shape =
  Gen.map
    (fun p -> Nx.create Nx.int64 shape (Array.map Int64.of_int p))
    (Gen.array ~size:(Gen.constant (numel shape)) (Gen.int_range lo hi))

let shape_of rank = Gen.array ~size:(Gen.constant rank) (Gen.int_range 0 6)
let axis_of rank = Gen.int_range 0 (rank - 1)
let without a rank = List.filter (( <> ) a) (axes rank)
let pp_x = Nx.pp

(* Elementwise and creation *)

let map_case =
  let open Gen in
  let* rank = int_range 1 3 in
  let* s = shape_of rank in
  let* x = f32 s in
  let+ y = f32 s in
  {
    family = "Map";
    show = (fun ppf -> Format.fprintf ppf "add %a %a" pp_x x pp_x y);
    free = axes rank;
    drops = [];
    run = { run = (fun pl -> [ Nx.P (Nx.add (pl.place x) (pl.place y)) ]) };
  }

(* An identity offset by [k]: its elements show each window's offset. *)
let creation_case =
  let open Gen in
  let* n = int_range 0 6 in
  let* m = int_range 0 6 in
  let+ k = int_range (-3) 3 in
  {
    family = "creation";
    show = (fun ppf -> Format.fprintf ppf "eye ~m:%d ~k:%d %d" m k n);
    free = [ 0; 1 ];
    drops = [];
    run = { run = (fun pl -> [ Nx.P (Nx.eye_at ~m ~k pl.at Nx.float32 n) ]) };
  }

let copy_case =
  let open Gen in
  let* rank = int_range 1 3 in
  let* s = shape_of rank in
  let+ x = f32 s in
  {
    family = "Copy";
    show = (fun ppf -> Format.fprintf ppf "copy %a" pp_x x);
    free = axes rank;
    drops = [];
    run = { run = (fun pl -> [ Nx.P (Nx.copy (pl.place x)) ]) };
  }

(* Reductions and scans *)

(* Axes of a loop of [rank] to reduce, at least one, none of them [kept]. *)
let reduced_of kept rank =
  let open Gen in
  let+ mask = array ~size:(constant rank) bool in
  let others = without kept rank in
  match List.filter (fun a -> mask.(a)) others with
  | [] -> [ List.hd others ]
  | r -> r

(* A sum, and where every reduced axis has an element, a maximum and the
   first maximum's position along the first. *)
let reduce_case =
  let open Gen in
  let* rank = int_range 2 3 in
  let* s = shape_of rank in
  let* kept = axis_of rank in
  let* reduced = reduced_of kept rank in
  let+ x = f32 s in
  let some = List.for_all (fun a -> s.(a) > 0) reduced in
  let run pl =
    let x = pl.place x in
    let sum = Nx.P (Nx.sum ~axes:reduced x) in
    if not some then [ sum ]
    else
      [
        sum;
        Nx.P (Nx.max ~axes:reduced x);
        Nx.P (Nx.argmax ~axis:(List.hd reduced) x);
      ]
  in
  {
    family = "Reduce";
    show =
      (fun ppf ->
        Format.fprintf ppf "reduce along %a %a" pp_ints (Array.of_list reduced)
          pp_x x);
    free = List.filter (fun a -> not (List.mem a reduced)) (axes rank);
    drops = reduced;
    run = { run };
  }

let scan_case =
  let open Gen in
  let* rank = int_range 2 3 in
  let* s = shape_of rank in
  let* a = axis_of rank in
  let+ x = f32 s in
  let run pl =
    let x = pl.place x in
    [ Nx.P (Nx.cumsum ~axis:a x); Nx.P (Nx.cummax ~axis:a x) ]
  in
  {
    family = "Scan";
    show = (fun ppf -> Format.fprintf ppf "scan along %d %a" a pp_x x);
    free = without a rank;
    drops = [];
    run = { run };
  }

(* Padded loops

   No function reads one operand through a pad: a compiler fuses a pad into
   the loop that reads it. Prim builds such loops as a compiler does. *)

(* A pad of an operand of shape [s] along one axis, and that axis: crops,
   pads, an interior and possibly a window of 2, with [hi] grown where the
   padded extent would hold no window or be negative. *)
let pad_of s =
  let open Gen in
  let rank = Array.length s in
  let* a = axis_of rank in
  let* lo = int_range (-1) 2 in
  let* hi = int_range (-1) 2 in
  let* interior = int_range 0 1 in
  let+ windowed = bool in
  let d = s.(a) in
  let extent = lo + hi + d + (interior * max 0 (d - 1)) in
  let hi = hi + max 0 ((if windowed then 2 else 0) - extent) in
  let at v = Iarray.init rank (fun i -> if i = a then v else 0) in
  let windows : Nx_array.Move.window iarray =
    if windowed then [| { axis = a; size = 2; step = 1; dilation = 1 } |]
    else [||]
  in
  ({ Nx_kernel.lo = at lo; hi = at hi; interior = at interior; windows }, a)

let pp_pad ppf (p : Nx_kernel.pad) =
  let ints a = Iarray.to_array a in
  Format.fprintf ppf "pad lo %a hi %a interior %a%s" pp_ints (ints p.lo)
    pp_ints (ints p.hi) pp_ints (ints p.interior)
    (if Iarray.length p.windows > 0 then " windowed" else "")

(* An operand of rank 2 or 3, its pad along one axis, that axis, and its
   loop's shape. *)
let padded_operand =
  let open Gen in
  let* rank = int_range 2 3 in
  let* s = shape_of rank in
  let* pad, a = pad_of s in
  let+ x = f32 s in
  match Nx_kernel.Shape.padded pad s with
  | Ok loop -> (x, pad, a, loop)
  | Error e -> failwith ("pad_of drew a pad its operand refuses: " ^ e)

let one = Prog.v ~ins:[| D.Any D.Float32 |] [| In 0 |] ~outs:[| 0 |]

(* [x0 · Coord 0 + x1] and [x0 + x1]: coordinates make each window's offset
   show. *)
let coords =
  Prog.v
    ~ins:[| D.Any D.Float32; D.Any D.Float32 |]
    [|
      In 0;
      In 1;
      Coord 0;
      Op1 (Cast, D.Any D.Float32, 2);
      Op2 (Binary Mul, 0, 3);
      Op2 (Binary Add, 4, 1);
      Op2 (Binary Add, 0, 1);
    |]
    ~outs:[| 5; 6 |]

let layout loop = L.contiguous (Iarray.of_array loop)

let padded_load pl x pad : _ Nx.Prim.load =
  Nx.Prim.Padded { x = pl.place x; fill = 0.5; pad }

let padded_map_case =
  let open Gen in
  let* x, pad, a, loop = padded_operand in
  let+ y = f32 loop in
  let run pl =
    let a, (b, ()) =
      Nx.Prim.eval ~by:"t"
        (Nx.Prim.Map
           {
             layout = layout loop;
             prog = coords;
             outs = Nx.Prim.[ Nx.float32; Nx.float32 ];
             loads = [| padded_load pl x pad; Nx.Prim.Plain (pl.place y) |];
             at = None;
           })
    in
    [ Nx.P a; Nx.P b ]
  in
  {
    family = "padded Map";
    show =
      (fun ppf ->
        Format.fprintf ppf "map of %a by %a and %a" pp_x x pp_pad pad pp_x y);
    free = without a (Array.length (Nx.shape x));
    drops = [];
    run = { run };
  }

(* A sum, and where every reduced axis has an element the first maximum and
   its position, along axes of the loop beside a kept one. *)
let padded_reduce_case =
  let open Gen in
  let* x, pad, a, loop = padded_operand in
  let rank = Array.length (Nx.shape x) in
  let* kept = of_list (without a rank) in
  let+ reduced = reduced_of kept (Array.length loop) in
  let some = List.for_all (fun b -> loop.(b) > 0) reduced in
  let run pl =
    let layout = layout loop and axes = Iarray.of_list reduced in
    let loads : _ iarray = [| padded_load pl x pad |] in
    if some then
      let sum, ((max, at), ()) =
        Nx.Prim.eval ~by:"t"
          (Nx.Prim.Reduce
             {
               layout;
               axes;
               prog = one;
               reductions =
                 Nx.Prim.
                   [ Monoid (Sum, 0, Nx.float32); Arg (Max, 0, Nx.float32) ];
               loads;
               at = None;
             })
      in
      [ Nx.P sum; Nx.P max; Nx.P at ]
    else
      let sum, () =
        Nx.Prim.eval ~by:"t"
          (Nx.Prim.Reduce
             {
               layout;
               axes;
               prog = one;
               reductions = Nx.Prim.[ Monoid (Sum, 0, Nx.float32) ];
               loads;
               at = None;
             })
      in
      [ Nx.P sum ]
  in
  {
    family = "padded Reduce";
    show =
      (fun ppf ->
        Format.fprintf ppf "reduce along %a of %a by %a" pp_ints
          (Array.of_list reduced) pp_x x pp_pad pad);
    free =
      List.filter (fun b -> b <> a && not (List.mem b reduced)) (axes rank);
    drops = reduced;
    run = { run };
  }

(* A running sum, or a running first maximum and its position. *)
let padded_scan_case =
  let open Gen in
  let* x, pad, a, loop = padded_operand in
  let rank = Array.length (Nx.shape x) in
  let* kept = of_list (without a rank) in
  let* axis = of_list (without kept (Array.length loop)) in
  let+ arg = bool in
  let run pl =
    let layout = layout loop in
    let loads : _ iarray = [| padded_load pl x pad |] in
    if arg then
      let max, at =
        Nx.Prim.eval ~by:"t"
          (Nx.Prim.Scan
             {
               layout;
               axis;
               prog = one;
               reduction = Nx.Prim.Arg (Max, 0, Nx.float32);
               loads;
               carry = None;
               at = None;
             })
      in
      [ Nx.P max; Nx.P at ]
    else
      [
        Nx.P
          (Nx.Prim.eval ~by:"t"
             (Nx.Prim.Scan
                {
                  layout;
                  axis;
                  prog = one;
                  reduction = Nx.Prim.Monoid (Sum, 0, Nx.float32);
                  loads;
                  carry = None;
                  at = None;
                }));
      ]
  in
  {
    family = "padded Scan";
    show =
      (fun ppf ->
        Format.fprintf ppf "%s along %d of %a by %a"
          (if arg then "running argmax" else "running sum")
          axis pp_x x pp_pad pad);
    free = List.filter (fun b -> b <> a && b <> axis) (axes rank);
    drops = [];
    run = { run };
  }

(* Gathers, scatters and sorts *)

(* Positions from one before the axis to one past it, which read zero. *)
let gather_case =
  let open Gen in
  let* rank = int_range 2 3 in
  let* s = shape_of rank in
  let* axis = axis_of rank in
  let* d = int_range 1 6 in
  let* idx = positions (-1) d s in
  let+ x = f32 (Array.mapi (fun a e -> if a = axis then d else e) s) in
  let run pl =
    [ Nx.P (Nx.take_along_axis ~axis (pl.place idx) (pl.place x)) ]
  in
  {
    family = "Gather";
    show =
      (fun ppf ->
        Format.fprintf ppf "take_along_axis ~axis:%d %a %a" axis pp_x idx pp_x
          x);
    free = without axis rank;
    drops = [];
    run = { run };
  }

let scatter_case =
  let open Gen in
  let* rank = int_range 2 3 in
  let* s = shape_of rank in
  let* axis = axis_of rank in
  let* n = int_range 0 6 in
  let su = Array.mapi (fun a e -> if a = axis then n else e) s in
  let* idx = positions 0 (max 0 (s.(axis) - 1)) su in
  let* u = f32 su in
  let+ into = f32 s in
  let run pl =
    let idx = pl.place idx and u = pl.place u and into = pl.place into in
    [ Nx.P (Nx.scatter ~combine:Add ~axis idx u into) ]
  in
  {
    family = "Scatter";
    show =
      (fun ppf ->
        Format.fprintf ppf "scatter ~combine:Add ~axis:%d %a %a %a" axis pp_x
          idx pp_x u pp_x into);
    free = without axis rank;
    drops = [];
    run = { run };
  }

(* A sort along an axis, ascending or descending. *)
let sort_case =
  let open Gen in
  let* rank = int_range 2 3 in
  let* s = shape_of rank in
  let* axis = axis_of rank in
  let* descending = bool in
  let+ x = f32 s in
  let run pl =
    let v, i = Nx.sort ~descending ~axis (pl.place x) in
    [ Nx.P v; Nx.P i ]
  in
  {
    family = "Sort";
    show =
      (fun ppf ->
        Format.fprintf ppf "sort ~descending:%b ~axis:%d %a" descending axis
          pp_x x);
    free = without axis rank;
    drops = [];
    run = { run };
  }

(* The first [k] along an axis. *)
let top_k_case =
  let open Gen in
  let* rank = int_range 2 3 in
  let* s = shape_of rank in
  let* axis = axis_of rank in
  let* k = int_range 0 s.(axis) in
  let+ x = f32 s in
  let run pl =
    let v, i = Nx.top_k ~k ~axis (pl.place x) in
    [ Nx.P v; Nx.P i ]
  in
  {
    family = "Sort k";
    show =
      (fun ppf -> Format.fprintf ppf "top_k ~k:%d ~axis:%d %a" k axis pp_x x);
    free = without axis rank;
    drops = [];
    run = { run };
  }

(* Patches summed back over one spatial axis, of one or two lead axes. *)
let fold_case =
  let open Gen in
  let* lead = int_range 1 2 in
  let* ls = array ~size:(constant lead) (int_range 0 4) in
  let* o = int_range 0 6 in
  let* k = int_range 1 3 in
  let* stride = int_range 1 2 in
  let* dilation = int_range 1 2 in
  let* lo = int_range 0 2 in
  let* hi = int_range 0 2 in
  let span = (dilation * (k - 1)) + 1 and padded = o + lo + hi in
  let windows = if span > padded then 0 else ((padded - span) / stride) + 1 in
  let+ p = f32 (Array.append ls [| k; windows |]) in
  let run pl =
    [
      Nx.P
        (Nx.combine_patches ~output_size:[| o |] ~kernel_size:[| k |]
           ~stride:[| stride |] ~dilation:[| dilation |]
           ~padding:[| (lo, hi) |] (pl.place p));
    ]
  in
  {
    family = "Fold";
    show =
      (fun ppf ->
        Format.fprintf ppf
          "combine_patches ~output_size:%d ~kernel_size:%d ~stride:%d \
           ~dilation:%d ~padding:(%d, %d) %a"
          o k stride dilation lo hi pp_x p);
    free = axes lead;
    drops = [];
    run = { run };
  }

(* Transforms *)

let c2c_case =
  let open Gen in
  let* rank = int_range 2 3 in
  let* s = shape_of rank in
  let* axis = axis_of rank in
  let* inverse = bool in
  let+ x = c64 s in
  let run pl =
    let x = pl.place x in
    if inverse then [ Nx.P (Nx.ifft ~axes:[ axis ] x) ]
    else [ Nx.P (Nx.fft ~axes:[ axis ] x) ]
  in
  {
    family = "C2c";
    show =
      (fun ppf ->
        Format.fprintf ppf "%s ~axes:[%d] %a"
          (if inverse then "ifft" else "fft")
          axis pp_x x);
    free = without axis rank;
    drops = [];
    run = { run };
  }

let r2c_case =
  let open Gen in
  let* rank = int_range 2 3 in
  let* s = shape_of rank in
  let* axis = axis_of rank in
  let+ x = f32 s in
  let run pl = [ Nx.P (Nx.rfft Nx.complex64 ~axes:[ axis ] (pl.place x)) ] in
  {
    family = "R2c";
    show = (fun ppf -> Format.fprintf ppf "rfft ~axes:[%d] %a" axis pp_x x);
    free = without axis rank;
    drops = [];
    run = { run };
  }

(* A real inverse of [n] points from its [n/2 + 1] bins. *)
let c2r_case =
  let open Gen in
  let* rank = int_range 2 3 in
  let* s = shape_of rank in
  let* axis = axis_of rank in
  let* n = int_range 0 6 in
  let bins = Array.mapi (fun a d -> if a = axis then (n / 2) + 1 else d) s in
  let+ x = c64 bins in
  let run pl =
    [ Nx.P (Nx.irfft Nx.float32 ~axes:[ axis ] ~s:[ n ] (pl.place x)) ]
  in
  {
    family = "C2r";
    show =
      (fun ppf ->
        Format.fprintf ppf "irfft ~axes:[%d] ~s:[%d] %a" axis n pp_x x);
    free = without axis rank;
    drops = [];
    run = { run };
  }

(* Routines, over a batch of matrices *)

let routine family show run = { family; show; free = [ 0 ]; drops = []; run }

let lu_case =
  let open Gen in
  let* batch = int_range 0 4 in
  let* n = int_range 1 4 in
  let+ a = f32 [| batch; n; n |] in
  let run pl =
    let perm, l, u = Nx.lu (pl.place a) in
    [ Nx.P perm; Nx.P l; Nx.P u ]
  in
  routine "Lu" (fun ppf -> Format.fprintf ppf "lu %a" pp_x a) { run }

let solve_case =
  let open Gen in
  let* batch = int_range 0 3 in
  let* n = int_range 1 4 in
  let* r = int_range 0 3 in
  let* lower = bool in
  let* transpose = of_list [ None; Some Nx.Transpose; Some Nx.Adjoint ] in
  let* unit_diag = bool in
  let* a = matrix [| batch; n; n |] in
  let+ b = matrix [| batch; n; r |] in
  let triangle : Nx.triangle = if lower then Lower else Upper in
  let run pl =
    let a = pl.place a and b = pl.place b in
    [ Nx.P (Nx.solve_triangular ~triangle ?transpose ~unit_diag a b) ]
  in
  let show ppf =
    Format.fprintf ppf "solve_triangular lower %b%s unit_diag %b %a %a" lower
      (match transpose with
      | None -> ""
      | Some Transpose -> " transposed"
      | Some Adjoint -> " adjoint")
      unit_diag pp_x a pp_x b
  in
  routine "Solve_triangular" show { run }

let qr_case =
  let open Gen in
  let* batch = int_range 0 3 in
  let* rows = int_range 1 4 in
  let* cols = int_range 1 4 in
  let* complete = bool in
  let+ a = matrix [| batch; rows; cols |] in
  let factors : Nx.factors = if complete then Complete else Reduced in
  let run pl =
    let q, r = Nx.qr ~factors (pl.place a) in
    [ Nx.P q; Nx.P r ]
  in
  routine "Qr"
    (fun ppf -> Format.fprintf ppf "qr complete %b %a" complete pp_x a)
    { run }

let svd_case =
  let open Gen in
  let* batch = int_range 0 3 in
  let* rows = int_range 1 4 in
  let* cols = int_range 1 4 in
  let* values = bool in
  let+ a = matrix [| batch; rows; cols |] in
  let run pl =
    let a = pl.place a in
    if values then [ Nx.P (Nx.svdvals Nx.float32 a) ]
    else
      let u, s, vh = Nx.svd Nx.float32 a in
      [ Nx.P u; Nx.P s; Nx.P vh ]
  in
  routine "Svd"
    (fun ppf -> Format.fprintf ppf "svd values %b %a" values pp_x a)
    { run }

let eigh_case =
  let open Gen in
  let* batch = int_range 0 3 in
  let* n = int_range 1 4 in
  let* values = bool in
  let+ a = matrix [| batch; n; n |] in
  let run pl =
    let a = pl.place a in
    if values then [ Nx.P (Nx.eigvalsh Nx.float32 a) ]
    else
      let w, v = Nx.eigh Nx.float32 a in
      [ Nx.P w; Nx.P v ]
  in
  routine "Eigh"
    (fun ppf -> Format.fprintf ppf "eigh values %b %a" values pp_x a)
    { run }

(* Contractions *)

(* An int32 matrix product, batched or not, of rows and columns either side
   of where nx.cpu's order changes. A placement cuts [a]'s batch and rows and
   [b]'s batch and columns, which lie at their result axes' positions. *)
let contract_case =
  let open Gen in
  let* nb = int_range 0 1 in
  let extent = of_list [ 0; 1; 3; 5; 8; 9 ] in
  let* rows = extent in
  let* cols = extent in
  let* k = of_list [ 0; 1; 3; 17; 40 ] in
  let batch = if nb = 0 then [||] else [| 3 |] in
  let* a = i32 (Array.append batch [| rows; k |]) in
  let+ b = i32 (Array.append batch [| k; cols |]) in
  let run pl =
    let a = pl.place ~keep:(fun i -> i <= nb) a in
    let b = pl.place ~keep:(fun i -> i < nb || i = nb + 1) b in
    [ Nx.P (Nx.matmul a b) ]
  in
  {
    family = "Contract";
    show = (fun ppf -> Format.fprintf ppf "matmul %a %a" pp_x a pp_x b);
    free = axes (nb + 2);
    drops = [];
    run = { run };
  }

let operation_cases =
  [
    map_case;
    creation_case;
    padded_map_case;
    reduce_case;
    padded_reduce_case;
    scan_case;
    padded_scan_case;
    gather_case;
    scatter_case;
    sort_case;
    top_k_case;
    fold_case;
    c2c_case;
    r2c_case;
    c2r_case;
    lu_case;
    solve_case;
    qr_case;
    svd_case;
    eigh_case;
    copy_case;
    contract_case;
  ]

let families =
  [
    "Map"; "creation"; "padded Map"; "Reduce"; "padded Reduce"; "Scan";
    "padded Scan"; "Gather"; "Scatter"; "Sort"; "Sort k"; "Fold"; "C2c";
    "R2c"; "C2r"; "Lu"; "Solve_triangular"; "Qr"; "Svd"; "Eigh"; "Copy";
    "Contract";
  ]

(* Placements *)

(* Where operands lie: split over two to four devices; a 2 x 2 mesh cutting
   one axis over both its axes or two axes over one each; or one axis over
   its minor axis, the major holding copies. *)
type where = Split of int * int | Both of int | Two of int * int | Minor of int

let pp_where ppf = function
  | Split (n, a) -> Format.fprintf ppf "split %d over %d" a n
  | Both a -> Format.fprintf ppf "cut %d over 2x2" a
  | Two (a, b) -> Format.fprintf ppf "cuts %d/a %d/b" a b
  | Minor a -> Format.fprintf ppf "cut %d/b" a

let where_of free =
  let open Gen in
  let axis = of_list free in
  let split =
    let* n = int_range 2 4 in
    let+ a = axis in
    Split (n, a)
  in
  let two =
    let* a = axis in
    let+ b = of_list (List.filter (( <> ) a) free) in
    Two (a, b)
  in
  let one =
    [ split; map (fun a -> Both a) axis; map (fun a -> Minor a) axis ]
  in
  one_of (if List.length free < 2 then one else two :: one)

let pp_case ppf (c, w) = Format.fprintf ppf "%t at %a" c.show pp_where w

let case =
  Gen.with_pp pp_case
    (Gen.bind (Gen.one_of operation_cases) (fun c ->
         Gen.map (fun w -> (c, w)) (where_of c.free)))

let placer (type d) (cut : (int -> bool) -> d Nx.Placement.t) : d placer =
  {
    place = (fun ?(keep = fun _ -> true) x -> Nx.place (cut keep) x);
    at = cut (fun _ -> true);
  }

(* [cuts]' entries whose axis [keep] holds, over [mesh4], or whole on each
   device without one. *)
let meshed keep cuts =
  match List.filter (fun (a, _) -> keep a) cuts with
  | [] -> Set4.on
  | cuts -> Nx.Placement.mesh mesh4 cuts

(* The law *)

let windows (type v s d) (x : (v, s, d) Nx.t) =
  Array.map
    (fun a -> Iarray.to_array (L.shape (Nx_array.layout a)))
    (Iarray.to_array (Nx.Repr.shards ~by:"test" x))

let same (type d e) i (Nx.P x : d Nx.packed) (Nx.P y : e Nx.packed) =
  let msg = Printf.sprintf "result %d" i in
  equal ~msg:(msg ^ ", shape") (array int) (Nx.shape x) (Nx.shape y);
  match D.equal_witness (Nx.dtype x) (Nx.dtype y) with
  | None ->
      failf "%s: %s, not %s" msg (D.name (Nx.dtype y)) (D.name (Nx.dtype x))
  | Some Type.Equal ->
      equal ~msg
        (elements (Nx.dtype x))
        (Array.to_list (Nx.to_array x))
        (Array.to_list (Nx.to_array y))

let has_nan (type v s d) (x : (v, s, d) Nx.t) =
  match D.kind (Nx.dtype x) with
  | D.Complex ->
      Array.exists
        (fun (z : Complex.t) -> Float.is_nan z.re || Float.is_nan z.im)
        (Nx.to_array x)
  | D.Float -> Array.exists Float.is_nan (Nx.to_array x)
  | _ -> false

(* Covers the windows the first of [results] lies in. *)
let cover_windows family (Nx.P first : _ Nx.packed) =
  let whole = Nx.shape first and ws = windows first in
  let cut = Array.exists (fun s -> s <> whole) ws in
  List.iter
    (fun f -> cover ("a cut window of " ^ f) (cut && family = f))
    families;
  cover "a NaN in a cut window of C2c" (cut && family = "C2c" && has_nan first);
  cover "an empty window of a result with elements"
    (numel whole > 0 && Array.exists (fun s -> numel s = 0) ws);
  cover "windows of two extents, none empty"
    (Array.for_all (fun s -> numel s > 0) ws
    && Array.exists (fun s -> s <> ws.(0)) ws)

let law (c, w) =
  cover "a split over three devices"
    (match w with Split (3, _) -> true | _ -> false);
  cover "a cut over both mesh axes" (match w with Both _ -> true | _ -> false);
  cover "two axes cut" (match w with Two _ -> true | _ -> false);
  cover "a cut beside copies" (match w with Minor _ -> true | _ -> false);
  let expected = c.run.run (placer (fun _ -> Set1.on)) in
  (* The first result's axis of the operands' axis [a]. *)
  let r a = a - List.length (List.filter (fun d -> d < a) c.drops) in
  let check : type d. d Nx.Placement.t -> d Nx.packed list -> unit =
   fun at actual ->
    cover_windows c.family (List.hd actual);
    equal ~msg:"results" int (List.length expected) (List.length actual);
    List.iteri (fun i (e, a) -> same i e a) (List.combine expected actual);
    let (Nx.P first) = List.hd actual in
    equal ~msg:"where the first result lies" (placement ()) at
      (Nx.placement first)
  in
  let split (type d) (on : d Nx.Placement.t)
      (cut : axis:int -> d Nx.Placement.t) a =
    placer (fun keep -> if keep a then cut ~axis:a else on)
  in
  let mesh cuts = Nx.Placement.mesh mesh4 cuts in
  match w with
  | Split (2, a) ->
      check (Set2.split ~axis:(r a)) (c.run.run (split Set2.on Set2.split a))
  | Split (3, a) ->
      check (Set3.split ~axis:(r a)) (c.run.run (split Set3.on Set3.split a))
  | Split (_, a) ->
      check (Set4.split ~axis:(r a)) (c.run.run (split Set4.on Set4.split a))
  | Both a ->
      check
        (mesh [ (r a, [ "a"; "b" ]) ])
        (c.run.run (placer (fun keep -> meshed keep [ (a, [ "a"; "b" ]) ])))
  | Two (a, b) ->
      let cuts = [ (a, [ "a" ]); (b, [ "b" ]) ] in
      check
        (mesh [ (r a, [ "a" ]); (r b, [ "b" ]) ])
        (c.run.run (placer (fun keep -> meshed keep cuts)))
  | Minor a ->
      check
        (mesh [ (r a, [ "b" ]) ])
        (c.run.run (placer (fun keep -> meshed keep [ (a, [ "b" ]) ])))

(* Attention *)

type fdt = Fdt : (float, 's) Nx.dtype -> fdt

let fdts = [ Fdt Nx.float32; Fdt Nx.float64 ]
let fdt_name (Fdt dt) = D.name dt

(* [s]'s elements [sin (0.37 k + seed)] times [mag], in [dt]. *)
let draw ?(mag = 1.) dt seed s =
  Nx.create dt s
    (Array.init (numel s) (fun k ->
         mag *. Float.sin ((Float.of_int k *. 0.37) +. seed)))

(* Over query heads and rows cut across devices, each device's window offsets
   its mask's and score's row coordinates and reads the keys whole. *)
let attention_rows (Fdt dt) =
  let attend at_q at_kv =
    let slopes = Nx.place at_kv (draw dt 4. [| 4; 1; 1 |]) in
    let score p s = Nx.(Infix.(s - (cast dt (p.q - p.k) * slopes))) in
    let k = Nx.place at_kv (draw dt 2. [| 2; 90; 8 |]) in
    let v = Nx.place at_kv (draw dt 3. [| 2; 90; 4 |]) in
    Nx.attention ~mask:Nx.causal ~score ~acc:dt ~kv:(Nx.Dense { k; v })
      (Nx.place at_q (draw dt 1. [| 4; 70; 8 |]))
  in
  let o, lse = attend Set1.on Set1.on in
  let cut = Nx.Placement.mesh mesh4 [ (0, [ "b" ]); (1, [ "a" ]) ] in
  let o', lse' = attend cut (Nx.Placement.mesh mesh4 []) in
  same 0 (Nx.P o) (Nx.P o');
  same 1 (Nx.P lse) (Nx.P lse')

let table = Nx.create Nx.int64 [| 2; 4 |] [| 3L; 0L; -1L; 5L; 1L; 6L; 2L; 4L |]

(* Pools cut along their key heads, with the queries' heads: as many key heads
   as query heads over 4 devices, and half as many over 2, each serving a group
   of two. *)
let paged_heads (Fdt dt) =
  let attend ~hk at at_heads =
    let pool seed d = Nx.place at_heads (draw dt seed [| 7; hk; 3; d |]) in
    let kv =
      Nx.Paged
        { k = pool 2. 8; v = pool 3. 4; table = Nx.place at table; rows = None }
    in
    Nx.attention ~mask:Nx.causal ~acc:dt ~kv
      (Nx.place at_heads (draw dt 1. [| 2; 4; 5; 8 |]))
  in
  let o, lse = attend ~hk:4 Set1.on Set1.on in
  let o', lse' = attend ~hk:4 Set4.on (Set4.split ~axis:1) in
  same 0 (Nx.P o) (Nx.P o');
  same 1 (Nx.P lse) (Nx.P lse');
  let o, lse = attend ~hk:2 Set1.on Set1.on in
  let o', lse' = attend ~hk:2 Set2.on (Set2.split ~axis:1) in
  same 0 (Nx.P o) (Nx.P o');
  same 1 (Nx.P lse) (Nx.P lse')

(* Pools cut along their pages: each device reads the pages the table names from
   the devices that hold them, and the result is the dense call's over those
   keys on one device, which nx.cpu computes with the bits of the read in place.
   Entries of [-1] and past the pool; lead ranks 0 to 2; with and without
   lengths and a score; pools cut along their pages over 4 devices, and along
   their pages and key heads over a mesh. *)
let paged_pages (Fdt dt) =
  let slopes = draw dt 5. [| 4; 1; 1 |] in
  let case lead ~extras =
    let rows = numel lead in
    let entries = [| 3L; 0L; -1L; 5L; 1L; 9L; 2L; 7L; 6L; 4L; -1L; 0L |] in
    let table =
      Nx.create Nx.int64 (Array.append lead [| 4 |])
        (Array.init (rows * 4) (fun i -> entries.(i mod 12)))
    in
    let lengths =
      Nx.create Nx.int64 lead
        (Array.init rows (fun i -> Int64.of_int (12 - (3 * i))))
    in
    let attend ~at_q ~at_pool at =
      let pool seed d = Nx.place at_pool (draw dt seed [| 8; 2; 3; d |]) in
      let kv =
        Nx.Paged
          {
            k = pool 2. 8;
            v = pool 3. 4;
            table = Nx.place at table;
            rows = None;
          }
      in
      let slopes = Nx.place at slopes in
      let score p s = Nx.(Infix.(s - (cast dt (p.q - p.k) * slopes))) in
      let q = Nx.place at_q (draw dt 1. (Array.append lead [| 4; 5; 8 |])) in
      if extras then
        Nx.attention ~lengths:(Nx.place at lengths) ~mask:Nx.causal ~score
          ~acc:dt ~kv q
      else Nx.attention ~mask:Nx.causal ~acc:dt ~kv q
    in
    let o, lse = attend ~at_q:Set1.on ~at_pool:Set1.on Set1.on in
    let check (o', lse') =
      same 0 (Nx.P o) (Nx.P o');
      same 1 (Nx.P lse) (Nx.P lse')
    in
    let r = Array.length lead in
    check (attend ~at_q:Set4.on ~at_pool:(Set4.split ~axis:0) Set4.on);
    check
      (attend
         ~at_q:(Nx.Placement.mesh mesh4 [ (r, [ "a" ]) ])
         ~at_pool:(Nx.Placement.mesh mesh4 [ (0, [ "b" ]); (1, [ "a" ]) ])
         Set4.on)
  in
  List.iter
    (fun lead -> List.iter (fun extras -> case lead ~extras) [ false; true ])
    [ [||]; [| 2 |]; [| 2; 1 |] ]

(* Attention over keys cut across 2 and 4 devices against one device, within the
   sum of the bounds nx.mli states for each: dense keys with lengths, or paged
   ones through a table cut by its pages, with the pools' key heads cut too over
   a mesh's other axis, under a mask that hides every key of a device from some
   rows, where that part's lse is -∞, and every key from the last row. Scores
   reach about 100 in magnitude and rows read up to 600 keys, so the bounds'
   [b], [ln tk] and blocks' terms are far from negligible. [a] is the greatest
   [|scale| Σ |q k|], which bounds [b], [η = (2 dk + 4) u a], [e] nx.cpu's [ε]
   over [tk] keys and [e4] its [Logsumexp] bound of 4 terms, [u] the
   accumulator's, float32 or float64, as the operands are. The cut call's bits
   are the placement's alone: run again, and over operands moved there from
   another placement, it gives the same bits. *)
type split = {
  dt : fdt;
  seed : float;
  mag : float;
  devices : int;
  paged : bool;
  heads : bool;
  tk : int;
}

(* Paged calls cut their pools' key heads a sixth of the time. *)
let split_case =
  let open Gen in
  let* dt = of_list fdts in
  let* seed = float_range 0. 10. in
  let* mag = of_list [ 1.; 6. ] in
  let* devices, heads = of_list [ (2, false); (4, false); (4, true) ] in
  let* paged = bool in
  let+ tk = of_list [ 200; 600 ] in
  { dt; seed; mag; devices; paged; heads = heads && paged; tk }

let pp_split ppf c =
  Format.fprintf ppf "%s seed %g mag %g devices %d%s%s" (fdt_name c.dt) c.seed
    c.mag c.devices
    (if c.paged then " paged" else Printf.sprintf " dense tk %d" c.tk)
    (if c.heads then ", heads cut" else "")

let law_attention_keys c =
  let (Fdt dt) = c.dt in
  cover "float32" (D.bits dt = 32);
  cover "float64" (D.bits dt = 64);
  cover "paged" c.paged;
  cover "dense" (not c.paged);
  cover "four devices" (c.devices = 4);
  cover "large scores" (c.mag > 1.);
  cover "key heads cut beside the pages" c.heads;
  let draw seed s = draw ~mag:c.mag dt (seed +. c.seed) s in
  let u = match dt with Float64 -> 0x1p-53 | _ -> 0x1p-24 in
  let dk = 8 in
  let page = 25 in
  let tk = if c.paged then 8 * page else c.tk in
  let qx = draw 1. [| 2; 4; 6; dk |] in
  let keysx, valsx =
    if c.paged then (draw 4. [| 9; 2; page; dk |], draw 5. [| 9; 2; page; 3 |])
    else (draw 2. [| 2; 2; tk; dk |], draw 3. [| 2; 2; tk; 3 |])
  in
  let scale = 1. /. Float.sqrt (Float.of_int dk) in
  let maxabs x =
    Array.fold_left (fun m y -> Float.max m (Float.abs y)) 0. (Nx.to_array x)
  in
  let a = scale *. Float.of_int dk *. maxabs qx *. maxabs keysx in
  let vmax = maxabs valsx in
  let eta = Float.of_int ((2 * dk) + 4) *. u *. a in
  let ln = Float.log (Float.of_int tk) in
  (* nx.cpu's [ε] (Nx_kernels_support.cpu). *)
  let e = (Option.get Nx_kernels_support.cpu.attention).epsilon (D.Any dt) tk in
  let e4 lse =
    ((4. +. 5. +. (6. *. Float.log 4.)) *. u) +. (u *. Float.abs lse)
  in
  let rest = ((2. *. a) +. ln +. 5.) *. u in
  (* [w]'s terms past [2η + ε], nx.mli's [(2b + ln tk) u + 5u/(1 - u)]. *)
  let rest_w = (((2. *. a) +. ln) *. u) +. (5. *. u /. (1. -. u)) in
  let gamma n = Float.of_int n *. 2. *. u in
  let mask p = Nx.(less_equal (mul_s p.q (Int64.of_int (tk / 5))) p.k) in
  let lengths =
    Nx.create Nx.int64 [| 2 |] [| Int64.of_int (tk - 37); Int64.of_int tk |]
  in
  let table =
    Nx.create Nx.int64 [| 2; 8 |]
      [| 3L; 0L; 7L; 1L; -1L; 2L; 9L; 5L; 6L; 6L; 4L; 0L; 1L; 8L; 2L; 3L |]
  in
  (* [on] holds the queries and the pools, [keys] the dense keys or the table,
     [whole] the lengths; [via] is where the operands lie first. *)
  let attend ?via on keys whole =
    let place p x =
      match via with
      | Some v -> Nx.place p (Nx.place v x)
      | None -> Nx.place p x
    in
    let q = place on qx in
    let kv =
      if c.paged then
        Nx.Paged
          {
            k = place on keysx;
            v = place on valsx;
            table = place keys table;
            rows = None;
          }
      else Nx.Dense { k = place keys keysx; v = place keys valsx }
    in
    Nx.attention ~lengths:(place whole lengths) ~mask ~acc:dt ~kv q
  in
  let arrays (o, lse) = (Nx.to_array o, Nx.to_array lse) in
  let o, lse = arrays (attend Set1.on Set1.on Set1.on) in
  let axis = if c.paged then 1 else 2 in
  (* The cut call's arrays, once its bits are the same run again and over
     operands that lay at [via] first. *)
  let settled (type d) (call : d Nx.Placement.t option -> _ * _) via =
    let o, lse = call None in
    List.iter
      (fun (o', lse') ->
        same 0 (Nx.P o) (Nx.P o');
        same 1 (Nx.P lse) (Nx.P lse'))
      [ call None; call (Some via) ];
    arrays (o, lse)
  in
  let m = Nx.Placement.mesh mesh4 in
  let o', lse' =
    if c.heads then
      settled
        (fun via ->
          attend ?via (m [ (1, [ "a" ]) ]) (m [ (1, [ "b" ]) ]) (m []))
        (m [ (0, [ "b" ]) ])
    else if c.devices = 2 then
      settled
        (fun via -> attend ?via Set2.on (Set2.split ~axis) Set2.on)
        (Set2.split ~axis:0)
    else
      settled
        (fun via -> attend ?via Set4.on (Set4.split ~axis) Set4.on)
        (Set4.split ~axis:0)
  in
  let dv = Array.length o / Array.length lse in
  Array.iteri
    (fun i l ->
      let l' = lse'.(i) in
      if l = Float.neg_infinity || l' = Float.neg_infinity then
        equal ~msg:"an empty row's lse" float_exact l l'
      else begin
        (* A part's [|lse_j|] is at most [a + ln tk], its scores within
           [[-a, a]]. *)
        let part = e (a +. ln) in
        let one = e l and cut = (3. *. Float.max part (e l)) +. e4 l +. rest in
        at_most ~msg:"lse" float_exact
          ~than:((3. *. eta) +. one +. cut)
          (Nx_support.gap l' l);
        let w eta eps = (2. *. eta) +. eps +. rest_w in
        let tol =
          (w eta one +. gamma (tk + 1) +. w (2. *. eta) cut
          +. gamma (tk + c.devices + 1))
          *. vmax
        in
        for d = 0 to dv - 1 do
          let x = o.((i * dv) + d) and x' = o'.((i * dv) + d) in
          (* Each rounds once into [dt]: [u |o|]. *)
          let tol = tol +. (u *. (Float.abs x +. Float.abs x')) in
          at_most ~msg:"o" float_exact ~than:tol (Nx_support.gap x' x)
        done
      end)
    lse

(* Over keys cut across devices, a length is clamped to [[0, tk]] (nx.mli,
   Attention): a call has the bits of the call at the same placement with its
   lengths clamped. Each extreme and its neighbours, for one lead index beside
   one of length 50, over dense keys and over a table cut by its pages, on 2 and
   4 devices. *)
let lengths_extremes =
  [
    Int64.min_int;
    Int64.(succ min_int);
    -1L;
    0L;
    1L;
    119L;
    120L;
    121L;
    Int64.max_int;
  ]

let cut_lengths l =
  let dt = Nx.float32 and tk = 120 and page = 15 in
  let clamped = Int64.(max 0L (min l (of_int tk))) in
  let attend ~paged ~on ~keys len =
    let lengths = Nx.place on (Nx.create Nx.int64 [| 2 |] [| len; 50L |]) in
    let q = Nx.place on (draw dt 1. [| 2; 4; 5; 8 |]) in
    let kv =
      if paged then
        let table =
          Nx.create Nx.int64 [| 2; 8 |]
            (Array.init 16 (fun i -> Int64.of_int (i * 3 mod 7)))
        in
        let pool seed d = Nx.place on (draw dt seed [| 7; 2; page; d |]) in
        Nx.Paged
          {
            k = pool 2. 8;
            v = pool 3. 4;
            table = Nx.place keys table;
            rows = None;
          }
      else
        Nx.Dense
          {
            k = Nx.place keys (draw dt 2. [| 2; 2; tk; 8 |]);
            v = Nx.place keys (draw dt 3. [| 2; 2; tk; 4 |]);
          }
    in
    Nx.attention ~lengths ~acc:dt ~kv q
  in
  List.iter
    (fun paged ->
      let axis = if paged then 1 else 2 in
      let check on keys =
        let o, lse = attend ~paged ~on ~keys l in
        let o', lse' = attend ~paged ~on ~keys clamped in
        same 0 (Nx.P o) (Nx.P o');
        same 1 (Nx.P lse) (Nx.P lse')
      in
      check Set2.on (Set2.split ~axis);
      check Set4.on (Set4.split ~axis))
    [ false; true ]

(* Over keys cut across devices, starts have the bits of the mask that hides the
   keys below them at the same placement (nx.mli, Attention): each part counts
   its starts from its first key. Dense keys and a table cut by its pages, on 2
   and 4 devices, with lengths, starts at int64's ends, within a part, at a
   part's edge and past the length. *)
let starts_extremes =
  [
    [| Int64.min_int; 0L |];
    [| 1L; 59L |];
    [| 60L; 61L |];
    [| 119L; 120L |];
    [| 100L; Int64.max_int |];
  ]

let cut_starts starts =
  let dt = Nx.float32 and tk = 120 and page = 15 in
  let attend ~paged ~on ~keys ~hand =
    let lengths = Nx.place on (Nx.create Nx.int64 [| 2 |] [| 110L; 120L |]) in
    let q = Nx.place on (draw dt 1. [| 2; 4; 5; 8 |]) in
    let kv =
      if paged then
        let table =
          Nx.create Nx.int64 [| 2; 8 |]
            (Array.init 16 (fun i -> Int64.of_int (i * 3 mod 7)))
        in
        let pool seed d = Nx.place on (draw dt seed [| 7; 2; page; d |]) in
        Nx.Paged
          {
            k = pool 2. 8;
            v = pool 3. 4;
            table = Nx.place keys table;
            rows = None;
          }
      else
        Nx.Dense
          {
            k = Nx.place keys (draw dt 2. [| 2; 2; tk; 8 |]);
            v = Nx.place keys (draw dt 3. [| 2; 2; tk; 4 |]);
          }
    in
    if hand then
      let first =
        Nx.place on
          (Nx.create Nx.int64 [| 2; 1; 1; 1 |]
             (Array.map (fun s -> Int64.(max 0L (min s (of_int tk)))) starts))
      in
      Nx.attention ~lengths
        ~mask:(fun p ->
          Nx.logical_and (Nx.causal p) (Nx.greater_equal p.k first))
        ~acc:dt ~kv q
    else
      Nx.attention ~lengths
        ~starts:(Nx.place on (Nx.create Nx.int64 [| 2 |] starts))
        ~mask:Nx.causal ~acc:dt ~kv q
  in
  List.iter
    (fun paged ->
      let axis = if paged then 1 else 2 in
      let check on keys =
        let o, lse = attend ~paged ~on ~keys ~hand:false in
        let o', lse' = attend ~paged ~on ~keys ~hand:true in
        same 0 (Nx.P o') (Nx.P o);
        same 1 (Nx.P lse') (Nx.P lse)
      in
      check Set2.on (Set2.split ~axis);
      check Set4.on (Set4.split ~axis))
    [ false; true ]

(* A table read by rows, over pools cut along their pages and over a table cut
   along its pages, has the bits of the table its rows select at the same
   placement: rows repeated, outside the table and at int64's ends, a table of
   no row and a lead of no element. *)
let rows_cut_cases =
  [
    ("repeated, outside, int64's ends", 3, [| 2L; 2L; -1L; Int64.max_int |]);
    ("a table of no row", 0, [| 0L; -1L; 1L; Int64.min_int |]);
    ("a lead of no element", 3, [||]);
  ]

let cut_rows (_, n, rows) =
  let dt = Nx.float32 and page = 3 in
  let lanes = Array.length rows in
  let entries =
    Array.sub [| 3L; 0L; -1L; 5L; 1L; 9L; 2L; 7L; 6L; 4L; -1L; 0L |] 0 (n * 4)
  in
  let table = Nx.create Nx.int64 [| n; 4 |] entries in
  let gathered =
    Nx.create Nx.int64 [| lanes; 4 |]
      (Array.init (lanes * 4) (fun i ->
           let r = rows.(i / 4) in
           if r < 0L || r >= Int64.of_int n then -1L
           else entries.((Int64.to_int r * 4) + (i mod 4))))
  in
  let starts =
    Nx.create Nx.int64 [| lanes |] (Array.sub [| 2L; 0L; 0L; 5L |] 0 lanes)
  in
  let attend ~at_q ~at_pool ~at_table table rows =
    let pool seed d = Nx.place at_pool (draw dt seed [| 8; 2; page; d |]) in
    let kv =
      Nx.Paged
        {
          k = pool 2. 8;
          v = pool 3. 4;
          table = Nx.place at_table table;
          rows = Option.map (Nx.place at_q) rows;
        }
    in
    Nx.attention ~starts:(Nx.place at_q starts) ~mask:Nx.causal ~acc:dt ~kv
      (Nx.place at_q (draw dt 1. [| lanes; 4; 5; 8 |]))
  in
  let check ~at_q ~at_pool ~at_table ~at_gathered =
    let o, lse =
      attend ~at_q ~at_pool ~at_table table
        (Some (Nx.create Nx.int64 [| lanes |] rows))
    in
    let o', lse' = attend ~at_q ~at_pool ~at_table:at_gathered gathered None in
    same 0 (Nx.P o') (Nx.P o);
    same 1 (Nx.P lse') (Nx.P lse)
  in
  check ~at_q:Set4.on ~at_pool:(Set4.split ~axis:0) ~at_table:Set4.on
    ~at_gathered:Set4.on;
  check ~at_q:Set2.on ~at_pool:Set2.on ~at_table:(Set2.split ~axis:1)
    ~at_gathered:(Set2.split ~axis:1)

(* A table read by rows cut along its rows raises, in place and over pools cut
   along their pages. *)
let rows_cut pools =
  let dt = Nx.float32 in
  let pool d = Nx.place pools (draw dt 2. [| 8; 2; 3; d |]) in
  let table =
    Nx.place (Set2.split ~axis:0)
      (Nx.create Nx.int64 [| 2; 4 |] (Array.make 8 0L))
  in
  let kv =
    Nx.Paged
      {
        k = pool 8;
        v = pool 4;
        table;
        rows = Some (Nx.place Set2.on (Nx.create Nx.int64 [| 2 |] [| 0L; 1L |]));
      }
  in
  raises_match (Exn.invalid_arg ~sub:"Nx.attention") (fun () ->
      Nx.attention ~acc:dt ~kv (Nx.place Set2.on (draw dt 1. [| 2; 4; 5; 8 |])))

(* A pool cut along its slots or its key dimension, neither its pages nor its
   key heads, raises. *)
let pool_cut axis =
  let pool d =
    Nx.place (Set2.split ~axis) (draw Nx.float32 2. [| 7; 2; 4; d |])
  in
  let kv =
    Nx.Paged
      { k = pool 8; v = pool 8; table = Nx.place Set2.on table; rows = None }
  in
  raises_match (Exn.invalid_arg ~sub:"Nx.attention") (fun () ->
      Nx.attention ~acc:Nx.float32 ~kv
        (Nx.place Set2.on (draw Nx.float32 1. [| 2; 4; 5; 8 |])))

(* The operations [f] applies, by name, each computed eagerly. *)
let operations f =
  let log = ref [] in
  Nx.Prim.interpret ~name:"test.operations" Extent
    (fun _ ~by op ->
      log := Nx.Prim.name op :: !log;
      Nx.Prim.eval ~by op)
    (fun _ -> ignore (f ()));
  List.rev !log

(* An interpretation receives one Attention, and over pools cut along their
   pages a take of each pool before it. *)
let test_received () =
  let dt = Nx.float32 in
  let attend at_pool =
    let pool seed d = Nx.place at_pool (draw dt seed [| 8; 2; 3; d |]) in
    let kv =
      Nx.Paged
        {
          k = pool 2. 8;
          v = pool 3. 4;
          table = Nx.place Set4.on table;
          rows = None;
        }
    in
    let q = Nx.place Set4.on (draw dt 1. [| 2; 4; 5; 8 |]) in
    fun () -> Nx.attention ~acc:dt ~kv q
  in
  let count name l = List.length (List.filter (String.equal name) l) in
  let whole = operations (attend Set4.on) in
  equal ~msg:"whole pools" (list string) [ "Attention" ] whole;
  let cut = operations (attend (Set4.split ~axis:0)) in
  equal ~msg:"pools cut along their pages, attentions" int 1
    (count "Attention" cut);
  equal ~msg:"pools cut along their pages, gathers" int 2 (count "Gather" cut)

let () =
  exit
    (run "nx windows"
       [
         group "routing"
           [
             prop ~count:1000
               "an operation over values cut along axes its result keeps gives \
                its result on one device, at its operands' cuts"
               case law;
           ];
         group "attention"
           [
             cases "over queries cut along heads and rows, as on one device"
               ~id:fdt_name fdts attention_rows;
             cases "pools cut along their key heads, as on one device"
               ~id:fdt_name fdts paged_heads;
             cases
               "pools cut along their pages give the dense call on one device"
               ~id:fdt_name fdts paged_pages;
             prop ~count:128
               "over cut keys within its bounds, its bits the placement's alone"
               (Gen.with_pp pp_split split_case)
               law_attention_keys;
             cases "over cut keys, the bits of its lengths clamped"
               ~id:Int64.to_string lengths_extremes cut_lengths;
             cases "over cut keys, starts have the bits of a mask"
               ~id:(fun a ->
                 String.concat " " (List.map Int64.to_string (Array.to_list a)))
               starts_extremes cut_starts;
             cases
               "over cut pools and tables, rows have the bits of their table"
               ~id:(fun (n, _, _) -> n)
               rows_cut_cases cut_rows;
             cases "a table read by rows cut along its rows raises"
               ~id:(fun (n, _) -> n)
               [ ("in place", Set2.on); ("over pools cut", Set2.split ~axis:0) ]
               (fun (_, p) -> rows_cut p);
             cases "a pool cut along another axis raises" ~id:string_of_int
               [ 2; 3 ] pool_cut;
             test "an interpretation receives one Attention" test_received;
           ];
       ])
