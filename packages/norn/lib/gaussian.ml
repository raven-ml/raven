(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The mean [m], scale [S], directions [u_j] and variances [v_j] of the
   covariance [S (I + Σ_j (v_j - 1) u_j u_jᵀ) S]. *)
type ('u, 'f, 'd) t = {
  mean : 'u;
  scale : 'u;
  directions : 'u; (* each tensor with a leading axis of [k] *)
  variances : (float, 'f, 'd) Nx.t; (* [k] *)
}

type ('u, 'f, 'd) gaussian = ('u, 'f, 'd) t

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

let shape_string s =
  String.concat "; " (Array.to_list (Array.map string_of_int s))

(* Leafwise linear algebra *)

(* [rows k x] is [x], whose leading axis has [k] rows, as a matrix of [k] rows;
   [k] may be [0]. *)
let rows k x =
  let s = Nx.shape x in
  Nx.reshape
    [| k; Array.fold_left ( * ) 1 (Array.sub s 1 (Array.length s - 1)) |]
    x

(* [coefficients u dirs z] is [U z], each direction's inner product with [z], at
   the dtype of [like], shape [[k]]. *)
let coefficients (type f) u (like : (float, f, 'd) Nx.t) dirs z : (float, f, 'd) Nx.t =
  let k = (Nx.shape like).(0) in
  let products =
    Nx.Ptree.map2 u (fun _ d x -> Nx.mul d (Nx.unsqueeze ~axes:[ 0 ] x)) dirs z
  in
  Nx.Ptree.fold u
    (fun _ p acc ->
      if not (Nx.Dtype.is Float (Nx.dtype p)) then acc
      else Nx.add acc (Nx.cast (Nx.dtype like) (Nx.sum ~axes:[ 1 ] (rows k p))))
    products (Nx.zeros_like like)

(* [combine u dirs c z] is [z + Σ_j c_j u_j]. *)
let combine u dirs c z =
  let k = (Nx.shape c).(0) in
  Nx.Ptree.map2 u
    (fun _ d x ->
      if not (Nx.Dtype.is Float (Nx.dtype x)) then x
      else
        let c = Nx.reshape [| 1; k |] (Nx.cast (Nx.dtype x) c) in
        let flat = Nx.matmul c (rows k d) in
        Nx.add x (Nx.reshape (Nx.shape x) flat))
    dirs z

(* [stretch g u e z] is [z + U ((v^e - 1) ⊙ Uᵀ z)]: [A] at [e = 1/2], its
   inverse at [-1/2]. *)
let stretch g u e z =
  let c = coefficients u g.variances g.directions z in
  let w = Nx.sub_s (Nx.pow g.variances (Nx.scalar_like g.variances e)) 1. in
  combine u g.directions (Nx.mul w c) z

(* At one position: [color u g z] is [m + S A z], standard normal coordinates
   [z] mapped to [g]; [direction] is [S A z], without the mean; [whiten] is the
   inverse of [color], and [log_det] its [log |det|]. *)

let direction u g z =
  Nx.Ptree.map2 u (fun _ s x -> Nx.mul s x) g.scale (stretch g u 0.5 z)

let color u g z =
  Nx.Ptree.map2 u (fun _ m x -> Nx.add m x) g.mean (direction u g z)

let whiten u g x =
  let d = Nx.Ptree.map2 u (fun _ x m -> Nx.sub x m) x g.mean in
  stretch g u (-0.5) (Nx.Ptree.map2 u (fun _ d s -> Nx.div d s) d g.scale)

let log_det (type f) (g : (_, f, 'd) t) u : (float, f, 'd) Nx.t =
  let dt = Nx.dtype g.variances in
  let logs =
    Nx.Ptree.fold u
      (fun _ s acc ->
        if not (Nx.Dtype.is Float (Nx.dtype s)) then acc
        else Nx.add acc (Nx.cast dt (Nx.sum (Nx.log s))))
      g.scale
      (Nx.zeros_at (Nx.beside g.variances) dt [||])
  in
  Nx.add logs (Nx.mul_s (Nx.sum (Nx.log g.variances)) 0.5)

(* Flat rows

   The samplers move in whitened coordinates held as one flat row per chain
   ([Rows.ravel]). Over such rows a Gaussian has a mean and a scale [[..; d]],
   directions [[..; k; d]] and variances [[..; k]], [..] being [[c]] for
   Gaussians stacked on the chain axis and nothing for one: a map is then a few
   operations on one matrix, where over the structure it is a few per tensor. *)

type ('f, 'd) flat = {
  m : (float, 'f, 'd) Nx.t;
  s : (float, 'f, 'd) Nx.t;
  dirs : (float, 'f, 'd) Nx.t;
  v : (float, 'f, 'd) Nx.t;
}

(* [flat u x g] is [g] over the rows of [x], a position of chains whose float
   tensors, in walk order, make the rows. A tensor of [g] has the trailing axes
   of [x]'s at its path, after the chain axis for stacked Gaussians and, for the
   directions, the axis of [k]. *)
let flat (type f) u x (g : (_, f, 'd) t) : (f, 'd) flat =
  let dt = Nx.dtype g.variances in
  let vs = Nx.shape g.variances in
  let lead = Array.sub vs 0 (Array.length vs - 1) in
  let ravel empty field =
    let shaped =
      Nx.Ptree.map2 u
        (fun _ t xl ->
          if not (Nx.Dtype.is Float (Nx.dtype t)) then t
          else
            let e = Nx.ndim xl - 1 in
            let n = Nx.numel xl / (Nx.shape xl).(0) in
            Nx.reshape
              (Array.append (Array.sub (Nx.shape t) 0 (Nx.ndim t - e)) [| n |])
              t)
        field x
    in
    let parts =
      Nx.Ptree.fold u
        (fun _ t acc ->
          if Nx.Dtype.is Float (Nx.dtype t) then Nx.cast dt t :: acc else acc)
        shaped []
    in
    match List.rev parts with
    | [] -> Nx.zeros_at (Nx.beside g.variances) dt (Array.append empty [| 0 |])
    | [ p ] -> p
    | p :: _ as ps -> Nx.concatenate ~axis:(Nx.ndim p - 1) ps
  in
  {
    m = ravel lead g.mean;
    s = ravel lead g.scale;
    dirs = ravel vs g.directions;
    v = g.variances;
  }

(* [stretch_flat f e z] is [stretch] over rows [z] of shape [[c; d]]. *)
let stretch_flat f e z =
  if (Nx.shape f.v).(Nx.ndim f.v - 1) = 0 then z
  else
    let coef =
      Nx.sum ~axes:[ 2 ] (Nx.mul (Nx.unsqueeze ~axes:[ 1 ] z) f.dirs)
    in
    let w = Nx.sub_s (Nx.pow f.v (Nx.scalar_like f.v e)) 1. in
    let shift = Nx.mul (Nx.unsqueeze ~axes:[ 2 ] (Nx.mul w coef)) f.dirs in
    Nx.add z (Nx.sum ~axes:[ 1 ] shift)

(* Over rows: [color_flat] is [m + S A z], [direction_flat] [S A z] and
   [whiten_flat] the inverse of [color_flat]. A gradient [gx] at [color_flat z]
   is [pull f gx] in whitened coordinates, [A S gx] by the symmetry of [A], and
   a whitened gradient [gz] is [push f gz], [S⁻¹ A⁻¹ gz], at [x]. *)

let direction_flat f z = Nx.mul f.s (stretch_flat f 0.5 z)
let color_flat f z = Nx.add f.m (direction_flat f z)
let whiten_flat f x = stretch_flat f (-0.5) (Nx.div (Nx.sub x f.m) f.s)
let pull f gx = stretch_flat f 0.5 (Nx.mul f.s gx)
let push f gz = Nx.div (stretch_flat f (-0.5) gz) f.s

let elements u x =
  Nx.Ptree.fold u
    (fun _ t n -> if Nx.Dtype.is Float (Nx.dtype t) then n + Nx.numel t else n)
    x 0

(* Constructors *)

let no_directions u like =
  Nx.Ptree.map u
    (fun _ x ->
      Nx.zeros_at (Nx.beside x) (Nx.dtype x) (Array.append [| 0 |] (Nx.shape x)))
    like

let diagonal_in context u dtype ~mean ~scale =
  let at = Rows.beside context ~what:"the mean" u mean in
  {
    mean;
    scale;
    directions = no_directions u mean;
    variances = Nx.zeros_at at dtype [| 0 |];
  }

let diagonal u dtype ~mean ~scale =
  diagonal_in "Norn.Gaussian.diagonal" u dtype ~mean ~scale

type ('u, 'f, 'd) fit = {
  gaussian : ('u, 'f, 'd) t;
  elbo : (float, 'f, 'd) Nx.t;
}

(* [factor dt w m] is the directions and variances of [I + W M Wᵀ], for [W]
   [[..; d; m]] and a symmetric [M] [[..; m; m]]: with [W = Q R], the
   eigenvectors [V] of [I + R M Rᵀ] give the directions [Q V], as rows
   [[..; k; d]], and its eigenvalues the variances [[..; k]],
   [k = min (d, m)]. *)
let factor dt w m =
  let mt = Nx.matrix_transpose in
  let q, r = Nx.qr w in
  let k = (Nx.shape r).(Nx.ndim r - 2) in
  let inner = Nx.matmul r (Nx.matmul m (mt r)) in
  let variances, v = Nx.eigh dt (Nx.add (Nx.eye_at (Nx.beside w) dt k) inner) in
  (mt (Nx.matmul q v), variances)

(* [of_rows u like ~mean ~scale ~directions ~variances] is the Gaussians of
   flat rows stacked on the chain axis of [like], a position of [c] chains
   whose structure they take: [mean] and [scale] [[c; d]], [directions]
   [[c; k; d]] and [variances] [[c; k]]. *)
let of_rows u like ~mean ~scale ~directions ~variances =
  let c = (Nx.shape mean).(0) and d = (Nx.shape mean).(1) in
  let k = (Nx.shape variances).(1) in
  let trailing t = Array.sub (Nx.shape t) 1 (Nx.ndim t - 1) in
  let directions =
    if k = 0 then
      Nx.Ptree.map u
        (fun _ t ->
          Nx.zeros_at (Nx.beside t) (Nx.dtype t)
            (Array.append [| c; 0 |] (trailing t)))
        like
    else
      let repeated = Nx.Ptree.map u (fun _ t -> Nx.repeat ~axis:0 k t) like in
      Nx.Ptree.map u
        (fun _ t -> Nx.reshape (Array.append [| c; k |] (trailing t)) t)
        (Rows.unravel u repeated (Nx.reshape [| c * k; d |] directions))
  in
  {
    mean = Rows.unravel u like mean;
    scale = Rows.unravel u like scale;
    directions;
    variances;
  }

(* [matrix u like dirs] is the directions [dirs] as the columns of a matrix [[d;
   k]] at [like]'s dtype, and [split] its inverse. *)
let matrix (type f) u (like : (float, f, 'd) Nx.t) dirs : (float, f, 'd) Nx.t =
  let k = (Nx.shape like).(0) in
  let columns =
    Nx.Ptree.fold u
      (fun _ d acc ->
        if not (Nx.Dtype.is Float (Nx.dtype d)) then acc
        else Nx.cast (Nx.dtype like) (rows k d) :: acc)
      dirs []
  in
  match columns with
  | [] -> Nx.zeros_at (Nx.beside like) (Nx.dtype like) [| 0; k |]
  | cs -> Nx.transpose (Nx.concatenate ~axis:1 (List.rev cs))

let split u like m =
  let k = (Nx.shape m).(1) in
  let offset = ref 0 in
  Nx.Ptree.map u
    (fun _ x ->
      if not (Nx.Dtype.is Float (Nx.dtype x)) then
        Nx.zeros_at (Nx.beside x) (Nx.dtype x) (Array.append [| k |] (Nx.shape x))
      else
        let n = Nx.numel x in
        let rows = Nx.slice [ Nx.R (!offset, !offset + n); Nx.R (0, k) ] m in
        offset := !offset + n;
        Nx.reshape
          (Array.append [| k |] (Nx.shape x))
          (Nx.cast (Nx.dtype x) (Nx.transpose rows)))
    like

let check_positive context name v =
  Nx.check Nx.Ptree.tensor
    (Nx.logical_and (Nx.greater v (Nx.zeros_like v)) (Nx.isfinite v))
    v
    (fun i x ->
      Invalid_argument
        (Printf.sprintf "%s: %s at [%s] is %s, not in (0, inf)" context name
           (shape_string i) (Rows.element x)))

let low_rank u ~mean ~scale ~directions ~variances =
  let context = "Norn.Gaussian.low_rank" in
  let k = Nx.Ptree.fold u (fun _ d k -> (Nx.shape d).(0) :: k) directions [] in
  (match (Nx.shape variances, k) with
  | [| n |], ks when List.for_all (( = ) n) ks -> ()
  | s, _ ->
      invalid_argf "%s: variances of shape [%s] do not match the directions"
        context (shape_string s));
  let k = (Nx.shape variances).(0) and d = elements u mean in
  if k > d then
    invalid_argf "%s: %d directions exceed the mean's %d float elements"
      context k d;
  check_positive context "variances" variances;
  let q, _ = Nx.qr (matrix u variances directions) in
  { mean; scale; directions = split u mean q; variances }

let of_precision (type f) u (dtype : (float, f) Nx.dtype) ?low_rank ~mean p :
    (_, f, 'd) t =
  let context = "Norn.Gaussian.of_precision" in
  Nx.Ptree.fold u
    (fun path x () ->
      if Nx.Dtype.is Float (Nx.dtype x) then
        Nx.check Nx.Ptree.tensor
          (Nx.logical_and (Nx.greater x (Nx.zeros_like x)) (Nx.isfinite x))
          x
          (fun i v ->
            Invalid_argument
              (Printf.sprintf "%s: %s at [%s] is %s, not in (0, inf)" context
                 (Rows.path ~root:"the precision" path)
                 (shape_string i) (Rows.element v))))
    p ();
  let scale = Nx.Ptree.map u (fun _ x -> Nx.rsqrt x) p in
  match low_rank with
  | None -> diagonal_in context u dtype ~mean ~scale
  | Some (w, l) ->
      Nx.check Nx.Ptree.tensor
        (Nx.logical_and (Nx.greater_equal l (Nx.zeros_like l)) (Nx.isfinite l))
        l
        (fun i v ->
          Invalid_argument
            (Printf.sprintf
               "%s: the low-rank weights at [%s] are %s, not in [0, inf)"
               context (shape_string i) (Rows.element v)));
      (* With [ŵ = S w], the precision is [S⁻¹ (I + Σ l_j ŵ_j ŵ_jᵀ) S⁻¹]: from
         [B = Ŵ diag (sqrt l) = Q R], the inner matrix is [I + Q (R Rᵀ) Qᵀ],
         whose eigenvectors [Q V] carry the covariance's variances [1 / (1 +
         μ)], [μ] the eigenvalues of [R Rᵀ]. *)
      let scaled =
        Nx.Ptree.map2 u
          (fun _ w s -> Nx.mul w (Nx.unsqueeze ~axes:[ 0 ] s))
          w scale
      in
      let b =
        Nx.mul (matrix u l scaled) (Nx.unsqueeze ~axes:[ 0 ] (Nx.sqrt l))
      in
      let q, r = Nx.qr b in
      let mu, v = Nx.eigh dtype (Nx.matmul r (Nx.transpose r)) in
      let variances = Nx.recip (Nx.add_s mu 1.) in
      { mean; scale; directions = split u mean (Nx.matmul q v); variances }

(* Eliminators *)

(* [one context g] refuses Gaussians stacked on a leading axis, whose variances
   have two axes: an eliminator of one Gaussian would read the stack's axis as
   its directions'. *)
let one context g =
  if Nx.ndim g.variances <> 1 then
    invalid_argf "%s: %d Gaussians stacked on a leading axis; it takes one"
      context
      (Nx.shape g.variances).(0)

let log_density u g x =
  one "Norn.Gaussian.log_density" g;
  let dt = Nx.dtype g.variances in
  let d = float_of_int (elements u g.mean) in
  let normaliser =
    Nx.add_s (log_det g u) (0.5 *. d *. Float.log (2. *. Float.pi))
  in
  let z = whiten u g x in
  let sq =
    Nx.Ptree.fold u
      (fun _ t acc ->
        if Nx.Dtype.is Float (Nx.dtype t) then
          Nx.add acc (Nx.cast dt (Nx.sum (Nx.square t)))
        else acc)
      z
      (Nx.zeros_at (Nx.beside g.variances) dt [||])
  in
  Nx.sub (Nx.mul_s sq (-0.5)) normaliser

let sample u k ~n g =
  let k = Nx.Rng.place (Nx.beside g.variances) k in
  one "Norn.Gaussian.sample" g;
  if n < 0 then invalid_argf "Norn.Gaussian.sample: n = %d is negative" n;
  let j = ref (-1) in
  let z =
    Nx.Ptree.map u
      (fun _ m ->
        incr j;
        Noise.normal_like m (Nx.Rng.fold_in k !j)
          (Array.append [| n |] (Nx.shape m)))
      g.mean
  in
  Rune.vmap Nx.Ptree.(u @-> returns u) (color u g) z

let mean _ g = g.mean

(* [rank g] is the number of [g]'s directions, also of Gaussians stacked on a
   chain axis. *)
let rank g = (Nx.shape g.variances).(Nx.ndim g.variances - 1)

let pad u k g =
  let extra = k - rank g in
  if extra <= 0 then g
  else
    let more t =
      let s = Nx.shape t in
      Nx.zeros_at (Nx.beside t) (Nx.dtype t)
        (Array.append [| extra |] (Array.sub s 1 (Array.length s - 1)))
    in
    let v = g.variances in
    {
      g with
      directions =
        Nx.Ptree.map u
          (fun _ d -> Nx.concatenate ~axis:0 [ d; more d ])
          g.directions;
      variances =
        Nx.concatenate ~axis:0
          [ v; Nx.ones_at (Nx.beside v) (Nx.dtype v) [| extra |] ];
    }

let geometry context u ~rank:fewest position g =
  if Nx.ndim g.variances <> 1 then
    invalid_argf
      "%s: the geometry holds %d Gaussians; pass one, and give each problem \
       its own in a map over runs"
      context
      (Nx.shape g.variances).(0);
  let shapes x = Nx.Ptree.fold u (fun p t l -> (p, Nx.shape t) :: l) x [] in
  List.iter2
    (fun (p, m) (_, x) ->
      let point = Array.sub x 1 (Array.length x - 1) in
      if m <> point then
        invalid_argf "%s: %s has shape [%s], a point's [%s]" context
          (Rows.path ~root:"the geometry's mean" p)
          (shape_string m) (shape_string point))
    (shapes g.mean) (shapes position);
  pad u (Int.max fewest (rank g)) g

let variance u g =
  one "Norn.Gaussian.variance" g;
  (* [S² (1 + Σ_j (v_j - 1) u_j²)], element by element. *)
  let w = Nx.sub_s g.variances 1. in
  let k = (Nx.shape w).(0) in
  Nx.Ptree.map2 u
    (fun _ s d ->
      if not (Nx.Dtype.is Float (Nx.dtype s)) then s
      else
        let w =
          Nx.reshape
            (Array.append [| k |] (Array.make (Nx.ndim s) 1))
            (Nx.cast (Nx.dtype s) w)
        in
        let along = Nx.sum ~axes:[ 0 ] (Nx.mul w (Nx.square d)) in
        Nx.mul (Nx.square s) (Nx.add along (Nx.ones_like along)))
    g.scale g.directions

let ptree (type u f) (u : (u, 'd) Nx.Ptree.t) : ((u, f, 'd) t, 'd) Nx.Ptree.t =
  let walk c (g : (u, f, 'd) gaussian) : (u, f, 'd) gaussian =
    let open Nx.Ptree.Walk in
    let mean = field c "mean" (structure u) g.mean in
    let scale = field c "scale" (structure u) g.scale in
    let directions = field c "directions" (structure u) g.directions in
    let variances = field c "variances" tensor g.variances in
    { mean; scale; directions; variances }
  in
  Nx.Ptree.v walk

let pp u ppf g =
  one "Norn.Gaussian.pp" g;
  Format.fprintf ppf "gaussian(dimension %d, rank %d)" (elements u g.mean)
    (Nx.shape g.variances).(0)

(* Importance *)

(* [importance u lp k ~n g] draws [n] points of [g], or of each Gaussian of [g]
   stacked on a leading axis, Gaussian [i]'s at rows [i n] to [i n + n - 1], and
   weighs each by [lp] over the density of the Gaussian that drew it. *)
let importance u lp k ~n g =
  let context = "Norn.Gaussian.importance" in
  let at = Nx.beside g.variances in
  let k = Nx.Rng.place at k in
  if n < 1 then invalid_argf "%s: n = %d is not positive" context n;
  let dt = Nx.dtype g.variances in
  let stacked = Nx.ndim g.variances = 2 in
  let c = if stacked then (Nx.shape g.variances).(0) else 1 in
  let total = c * n in
  let rows = Nx.div_s (Nx.arange_at at Nx.int64 0 total 1) (Int64.of_int n) in
  let repeat x =
    if stacked then Nx.take ~axis:0 rows x
    else
      Nx.broadcast_to
        (Array.append [| total |] (Nx.shape x))
        (Nx.unsqueeze ~axes:[ 0 ] x)
  in
  let d = elements u g.mean / c in
  let like = Nx.Ptree.map u (fun _ x -> repeat x) g.mean in
  let g =
    if stacked then Nx.Ptree.map (ptree u) (fun _ x -> repeat x) g else g
  in
  let f = flat u like g in
  let z = Noise.normal k dt [| total; d |] in
  let x = color_flat f z in
  let log_det =
    Nx.add
      (Nx.sum ~axes:[ -1 ] (Nx.log f.s))
      (Nx.mul_s (Nx.sum ~axes:[ -1 ] (Nx.log f.v)) 0.5)
  in
  let log_q =
    Nx.sub
      (Nx.mul_s (Nx.sum ~axes:[ 1 ] (Nx.square z)) (-0.5))
      (Nx.add_s log_det (0.5 *. float_of_int d *. Float.log (2. *. Float.pi)))
  in
  let values = Rows.unravel u like x in
  let l = Rows.apply context u lp values in
  Weighted.{ values; log_weights = Nx.sub l log_q }
