(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A scatter's float Add as nx.cuda and nx.metal state it: at each target x + S,
   S the sum of the position tree over the updates' positions along the axis,
   bit for bit, a NaN for a NaN: for updates whose positions step 0 along the
   last axis and into its own operand, of no update, target or column, NaNs and
   infinities among the values, operands through strided, permuted and reversed
   views. *)

open Windtrap
open Elements
open Move_cases
module Support = Nx_kernels_support

(* Cases *)

(* Updates [m; cols] along axis 0, or [cols; m] along axis 1, into [d] targets
   along the axis; with [rows], idx is a column broadcast along the last axis;
   with [in_place], dst is [into]; into, idx and the updates through the views
   [vi], [vx] and [vu]; NaNs and infinities among the values where
   [specials]. *)
type case = {
  dt : D.any;
  m : int;
  d : int;
  cols : int;
  axis : int;
  rows : bool;
  in_place : bool;
  vi : view;
  vx : view;
  vu : view;
  specials : bool;
  seed : int;
}

let viewed c = List.exists (fun v -> v <> plain 2) [ c.vi; c.vx; c.vu ]

let pp_case ppf c =
  let names v =
    match view_names v with [] -> "plain" | ns -> String.concat " " ns
  in
  Format.fprintf ppf
    "%a: %d updates by %d along %d into %d%s%s%s, into %s, idx %s, updates %s \
     (seed %d)"
    pp_dtype c.dt c.m c.cols c.axis c.d
    (if c.rows then ", idx broadcast along the last axis" else "")
    (if c.in_place then ", in place" else "")
    (if c.specials then ", NaNs and infinities" else "")
    (names c.vi) (names c.vx) (names c.vu) c.seed

let gen dtypes =
  let open Gen in
  let* dt = of_list ~pp:pp_dtype dtypes in
  let* m =
    frequency [ (1, constant 0); (8, int_range 1 40); (8, int_range 1025 3000) ]
  in
  let* d =
    frequency [ (1, constant 0); (16, int_range 1 6); (8, int_range 50 2000) ]
  in
  let* cols =
    frequency [ (1, constant 0); (16, int_range 1 5); (8, int_range 30 40) ]
  in
  let* axis = int_range 0 1 in
  let* rows = bool in
  let* in_place = bool in
  let* views = bool in
  let view = if views then view_of 2 else constant (plain 2) in
  let* vi = view and+ vx = view and+ vu = view in
  let* specials = bool in
  let+ seed = int in
  {
    dt;
    m;
    d;
    cols;
    axis;
    rows = rows && axis = 0 && cols > 1;
    in_place;
    vi;
    vx;
    vu;
    specials;
    seed;
  }

let cases dtypes = Gen.with_pp pp_case (gen dtypes)

(* [m] updates by one column into 5 float32 targets, plain and finite: a case to
   vary. *)
let plain_case =
  {
    dt = D.Any D.Float32;
    m = 0;
    d = 5;
    cols = 1;
    axis = 0;
    rows = false;
    in_place = false;
    vi = plain 2;
    vx = plain 2;
    vu = plain 2;
    specials = false;
    seed = 1;
  }

(* The codes of the narrow float [dt] nearest each of [xs], by one nx.cpu cast:
   one call, where a cast an element would cost the suite seconds. *)
let encoded (D.Any dt) xs =
  let n = Array.length xs in
  let src = A.of_array D.Float32 [| n |] xs in
  let dst = A.create Rig.host dt [| n |] in
  match Support.map1 Support.cpu.kernels Cast ~dst src with
  | A.Done -> elements (A.Any dst)
  | r -> failf "a cast answered %a" Nx_array_support.pp_answer r

(* A wide element from its parts. *)
let of_parts dt ps =
  String.concat "" (Array.to_list (Array.map (if wide dt then f64 else f32) ps))

(* [n] elements drawn by [value] from [rs], in order. *)
let drawn ?specials dt rs n =
  let part () = round32 (value ?specials dt rs) in
  if is_narrow dt then encoded dt (Array.init n (fun _ -> part ()))
  else
    let k = if complex dt then 2 else 1 in
    Array.init n (fun _ -> of_parts dt (Array.init k (fun _ -> part ())))

(* The reference *)

(* The position tree's sum of [vs.(lo)] to [vs.(hi - 1)], at the increasing
   positions [js], all below [2^l] and sharing the bits above: each half of the
   block summed apart, the left one first; [None] for none. *)
let rec tree dt l js vs lo hi =
  if lo >= hi then None
  else if hi - lo = 1 then Some vs.(lo)
  else
    let mid = ref lo in
    while !mid < hi && (js.(!mid) lsr (l - 1)) land 1 = 0 do
      incr mid
    done;
    match (tree dt (l - 1) js vs lo !mid, tree dt (l - 1) js vs !mid hi) with
    | Some a, Some b -> Some (add dt a b)
    | (Some _ as a), None | None, (Some _ as a) -> a
    | None, None -> None

let rec ceil_log2 ?(b = 0) n =
  if 1 lsl b >= n then b else ceil_log2 ~b:(b + 1) n

(* The scatter's result, x + S, as elements in C order: at each target, its
   updates' positions in increasing order and each part's values, summed by the
   tree and added to the target's part. *)
let expected c into idx upd =
  let tgt = Array.map (fun _ -> []) into in
  for j = c.m - 1 downto 0 do
    for k = 0 to c.cols - 1 do
      let p = idx j k in
      if p >= 0 && p < c.d then begin
        let t = if c.axis = 0 then (p * c.cols) + k else (k * c.d) + p in
        tgt.(t) <- (j, parts c.dt (upd j k)) :: tgt.(t)
      end
    done
  done;
  let l = ceil_log2 c.m in
  let sum us x =
    let us = Array.of_list us in
    let js = Array.map fst us and n = Array.length us in
    let part i xi =
      let vs = Array.map (fun (_, u) -> u.(i)) us in
      add c.dt xi (Option.get (tree c.dt l js vs 0 n))
    in
    Array.mapi part (parts c.dt x)
  in
  let sums =
    Array.mapi
      (fun t x -> match tgt.(t) with [] -> None | us -> Some (sum us x))
      into
  in
  let codes =
    if is_narrow c.dt then
      encoded c.dt (Array.map (function Some s -> s.(0) | None -> 0.) sums)
    else [||]
  in
  Array.mapi
    (fun t x ->
      match sums.(t) with
      | None -> x
      | Some _ when is_narrow c.dt -> codes.(t)
      | Some s -> of_parts c.dt s)
    into

(* The law *)

let law ?(covers = ignore) (b : Support.backend) c =
  let module K = (val b.kernels) in
  covers c;
  cover "idx broadcast along the last axis" c.rows;
  cover "targets of several updates" (c.m > c.d);
  cover "in place" c.in_place;
  cover "a narrow float" (is_narrow c.dt);
  cover "no update, target or column" (c.m = 0 || c.d = 0 || c.cols = 0);
  cover "NaNs and infinities" c.specials;
  let rs = Random.State.make [| c.seed |] in
  let ts = if c.axis = 0 then [| c.d; c.cols |] else [| c.cols; c.d |] in
  let us = if c.axis = 0 then [| c.m; c.cols |] else [| c.cols; c.m |] in
  (* The elements of the array a view is made from, in order. *)
  let drawn s v = drawn ~specials:c.specials c.dt rs (total (made v s)) in
  let into_es = drawn ts c.vi in
  let (A.Any into_a) = operand c.dt ts c.vi (fun i -> into_es.(i)) in
  let u_es = drawn us c.vu in
  let u = operand c.dt us c.vu (fun i -> u_es.(i)) in
  let into = elements (A.Any into_a) and ups = elements u in
  let pos () = Int64.of_int (Random.State.int rs (c.d + 2) - 1) in
  let idx_a =
    if c.rows then
      Option.get
        (A.move
           (M.Broadcast (Iarray.of_array us))
           (A.of_array D.Int64 [| c.m; 1 |] (Array.init c.m (fun _ -> pos ()))))
    else
      let (A.Any p) = int64s us c.vx pos in
      A.expect D.Int64 (A.Any p)
  in
  let ids = Array.map Int64.to_int (positions (A.Any idx_a)) in
  let at j k = if c.axis = 0 then (j * c.cols) + k else (k * c.m) + j in
  let idx j k = ids.(at j k) in
  let upd j k = ups.(at j k) in
  let want = expected c into idx upd in
  let into_a = Support.on b into_a in
  let u = Support.on b (A.expect (A.dtype into_a) u) in
  let idx_a = Support.on b idx_a in
  let dst, into_a =
    if c.in_place then
      let d = Support.on b (A.copy (Support.host into_a)) in
      (d, d)
    else (A.create b.device (A.dtype into_a) (Iarray.of_array ts), into_a)
  in
  let layouts = [ A.layout into_a; A.layout u; A.layout idx_a ] in
  cover "views"
    (viewed c && List.exists (fun l -> not (L.is_contiguous l)) layouts);
  cover "a view with gaps" (List.exists Support.gapped layouts);
  match K.scatter Add ~unique:false ~axis:c.axis ~dst ~into:into_a idx_a u with
  | A.Done -> equal (array (same c.dt)) want (elements (A.Any dst))
  | r -> failf "the kernels answered %a" Nx_array_support.pp_answer r
