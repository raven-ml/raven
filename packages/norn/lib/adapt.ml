(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module P = Nx.Ptree

(* Stan's windows: an initial buffer, slow windows that double in length, the
   last stretched to the final buffer, and the final buffer; each window says
   whether the geometry is refitted at its end. Too few steps for a slow window
   adapt the step size alone. *)
let schedule n =
  if n < 20 then if n = 0 then [] else [ (n, false) ]
  else
    let first, last, base =
      if 75 + 50 + 25 > n then
        let first = int_of_float (0.15 *. float_of_int n)
        and last = int_of_float (0.1 *. float_of_int n) in
        (first, last, n - first - last)
      else (75, 50, 25)
    in
    let slow_end = n - last in
    let rec slow start size acc =
      if start >= slow_end then List.rev acc
      else
        let size =
          if start + (3 * size) > slow_end then slow_end - start else size
        in
        slow (start + size) (2 * size) ((size, true) :: acc)
    in
    List.filter
      (fun (n, _) -> n > 0)
      ([ (first, false) ] @ slow first base [] @ [ (last, false) ])

let windows on schedule =
  let n = List.length schedule in
  let lengths = List.map (fun (n, _) -> Int32.of_int n) schedule in
  let refits = List.map (fun (_, r) -> if r then 1l else 0l) schedule in
  ( Nx.place on (Nx.create Nx.int32 [| n |] (Array.of_list lengths)),
    Nx.place on (Nx.create Nx.int32 [| n |] (Array.of_list refits)) )

(* Dual averaging (Hoffman and Gelman 2014), Stan's constants. *)

let da_gamma = 0.05
let da_kappa = 0.75
let da_t0 = 10.

type ('f, 'd) averaging = {
  mu : (float, 'f, 'd) Nx.t;
  s_bar : (float, 'f, 'd) Nx.t;
  x_bar : (float, 'f, 'd) Nx.t;
  count : (float, 'f, 'd) Nx.t; (* steps since the last restart *)
}


let averaging_ptree (type f) () : ((f, 'd) averaging, 'd) P.t =
  let walk c (a : (f, 'd) averaging) : (f, 'd) averaging =
    let open P.Walk in
    let mu = field c "mu" tensor a.mu in
    let s_bar = field c "s_bar" tensor a.s_bar in
    let x_bar = field c "x_bar" tensor a.x_bar in
    let count = field c "count" tensor a.count in
    { mu; s_bar; x_bar; count }
  in
  P.v walk

let restart eps =
  {
    mu = Nx.log (Nx.mul_s eps 10.);
    s_bar = Nx.zeros_like eps;
    x_bar = Nx.zeros_like eps;
    count = Nx.scalar_like eps 0.;
  }

let average a ~target stat =
  let count = Nx.add_s a.count 1. in
  let eta = Nx.recip (Nx.add_s count da_t0) in
  let s_bar =
    Nx.add
      (Nx.mul (Nx.sub (Nx.ones_like eta) eta) a.s_bar)
      (Nx.mul eta (Nx.sub target stat))
  in
  let x =
    Nx.sub a.mu (Nx.div_s (Nx.mul s_bar (Nx.sqrt count)) da_gamma)
  in
  let x_eta = Nx.pow_s count (-.da_kappa) in
  let x_bar =
    Nx.add (Nx.mul (Nx.sub (Nx.ones_like x_eta) x_eta) a.x_bar) (Nx.mul x_eta x)
  in
  ({ a with s_bar; x_bar; count }, Nx.exp x)

let final a = Nx.exp a.x_bar

(* A window's draws and scores *)

type ('u, 'd) window = {
  n : 'd Nx.int32_t; (* the window's draws so far *)
  shift : 'u; (* the window's first position *)
  gshift : 'u; (* its score *)
  sx : 'u;
  sxx : 'u;
  sg : 'u;
  sgg : 'u;
  xs : 'u; (* the window's draws and scores, for a low-rank fit *)
  gs : 'u;
}


let window_ptree (type u) (u : (u, 'd) P.t) : ((u, 'd) window, 'd) P.t =
  let walk c (w : (u, 'd) window) : (u, 'd) window =
    let open P.Walk in
    let n = field c "n" tensor w.n in
    let shift = field c "shift" (structure u) w.shift in
    let gshift = field c "gshift" (structure u) w.gshift in
    let sx = field c "sx" (structure u) w.sx in
    let sxx = field c "sxx" (structure u) w.sxx in
    let sg = field c "sg" (structure u) w.sg in
    let sgg = field c "sgg" (structure u) w.sgg in
    let xs = field c "xs" (structure u) w.xs in
    let gs = field c "gs" (structure u) w.gs in
    { n; shift; gshift; sx; sxx; sg; sgg; xs; gs }
  in
  P.v walk

let empty u ~buffer x g =
  let buffers =
    P.map u
      (fun _ t ->
        let sh = Nx.shape t in
        Nx.zeros_at (Nx.beside t) (Nx.dtype t)
          (Array.concat
             [ [| sh.(0); buffer |]; Array.sub sh 1 (Array.length sh - 1) ]))
      x
  in
  let z = Rows.zeros u x in
  {
    n = Nx.scalar_at (Rows.beside "Norn" ~what:"the position" u x) Nx.int32 0l;
    shift = x;
    gshift = g;
    sx = z;
    sxx = z;
    sg = z;
    sgg = z;
    xs = buffers;
    gs = buffers;
  }

let reopen u w x g =
  {
    w with
    n = Nx.zeros_like w.n;
    shift = x;
    gshift = g;
    sx = Rows.zeros u w.sx;
    sxx = Rows.zeros u w.sxx;
    sg = Rows.zeros u w.sg;
    sgg = Rows.zeros u w.sgg;
  }

let sq u x = P.map u (fun _ t -> Nx.mul t t) x

(* The sums are shifted by the window's first position and score, so that an
   element that does not vary sums to exactly 0. A buffer of length 0 records
   nothing. *)
let record u w x g =
  let dx = P.map2 u (fun _ x sh -> Nx.sub x sh) x w.shift in
  let dg = P.map2 u (fun _ g sh -> Nx.sub g sh) g w.gshift in
  let at buf v =
    P.map2 u
      (fun _ b v ->
        if (Nx.shape b).(1) = 0 then b
        else
          Nx.set
            [ Nx.A; Nx.D (Nx.cast Nx.int64 w.n, 1) ]
            (Nx.unsqueeze ~axes:[ 1 ] v)
            b)
      buf v
  in
  {
    n = Nx.add_s w.n 1l;
    shift = w.shift;
    gshift = w.gshift;
    sx = Rows.add u w.sx dx;
    sxx = Rows.add u w.sxx (sq u dx);
    sg = Rows.add u w.sg dg;
    sgg = Rows.add u w.sgg (sq u dg);
    xs = at w.xs x;
    gs = at w.gs g;
  }

(* Fisher fits

   The Gaussian that minimises the Fisher divergence to draws and their scores
   (Seyboldt, Carlson and Carpenter 2026): a diagonal scale [sqrt (sd x / sd
   score)] per element, then the [rank] directions along which the draws' and
   the scores' covariances, whitened by it, disagree most. What a window cannot
   resolve is neutral: an element whose draws or scores did not vary keeps the
   chain's scale and takes no part in the directions, and a direction neither
   the draws nor the scores span has variance 1. *)

(* The variance limits of a fit. *)
let variance_low = 1e-20
let variance_high = 1e20

let clip x =
  let dt = Nx.dtype x in
  Nx.clamp
    ~min:(Nx.Dtype.of_float dt variance_low)
    ~max:(Nx.Dtype.of_float dt variance_high)
    x

(* [fitted u vx vg] is each element's scale [sqrt (sd x / sd score)], of
   variances [vx] and [vg], where its draws and scores varied by a finite
   amount, and [0] where they did not. *)
let fitted u vx vg =
  P.map2 u
    (fun _ vx vg ->
      let varied x =
        Nx.logical_and (Nx.greater x (Nx.zeros_like x)) (Nx.isfinite x)
      in
      Nx.where
        (Nx.logical_and (varied vx) (varied vg))
        (Nx.sqrt (clip (Nx.sqrt (Nx.div vx vg))))
        (Nx.zeros_like vx))
    vx vg

(* [scale u ~current f] is the fitted scales [f], [current] where an element
   did not vary. *)
let scale u ~current f =
  P.map2 u
    (fun _ f current -> Nx.where (Nx.greater f (Nx.zeros_like f)) f current)
    f current

(* [rows_matrix u dt x] is [x], each tensor with a leading axis of [L], as an
   [[L; d]] matrix of the float elements; [matrix_rows u like m] reads the [k]
   rows of an [[k; d]] matrix back into [like]'s structure. *)
let rows_matrix (type f) u (dt : (float, f) Nx.dtype) x : (float, f, 'd) Nx.t =
  let rows =
    P.fold u
      (fun _ t acc ->
        if not (Rows.float_leaf t) then acc
        else
          let s = Nx.shape t in
          let n =
            Array.fold_left ( * ) 1 (Array.sub s 1 (Array.length s - 1))
          in
          Nx.cast dt (Nx.reshape [| s.(0); n |] t) :: acc)
      x []
  in
  Nx.concatenate ~axis:1 (List.rev rows)

let matrix_rows u like m =
  let k = (Nx.shape m).(0) in
  let offset = ref 0 in
  P.map u
    (fun _ t ->
      let shape = Array.append [| k |] (Nx.shape t) in
      if not (Rows.float_leaf t) then Nx.zeros_at (Nx.beside t) (Nx.dtype t) shape
      else
        let n = Nx.numel t in
        let cols = Nx.slice [ Nx.R (0, k); Nx.R (!offset, !offset + n) ] m in
        offset := !offset + n;
        Nx.reshape shape (Nx.cast (Nx.dtype t) cols))
    like

(* The regularisation of the covariances a low-rank fit compares. *)
let low_rank_ridge = 1e-5

(* [low_rank u dt ~rank valid ~moves m mg s xs gs] is the Gaussian of mean
   [m], diagonal scale [s], and the [rank] directions where the draws [xs] and
   scores [gs] whose row is [valid], centred on their means [m] and [mg] and
   whitened by [s], disagree most, over the elements where [moves] is [1]. In
   the span [Q] of both, the covariance minimising the Fisher divergence is the
   geometric mean [Σ] of the draws' covariance [C_x] and the inverse of the
   scores' [C_g], the solution of [Σ C_g Σ = C_x]; its eigenvalues farthest
   from 1 in ratio give the directions. With [L_x] and [L_g] the Cholesky
   factors of the covariances and [U S Vᵀ] the SVD of [L_gᵀ L_x], [Σ = Kᵀ K]
   for [K = S^-½ Vᵀ L_xᵀ], so [K]'s SVD gives [Σ]'s eigenpairs and no step
   forms a matrix whose condition is a square of theirs, as [C_g^½ C_x C_g^½]
   is. A fit that is still not finite is the diagonal, as {!population}'s. *)
let low_rank (type f) u (dt : (float, f) Nx.dtype) ~rank valid ~moves m mg s
    xs gs =
  let x = rows_matrix u dt xs and g = rows_matrix u dt gs in
  let l = (Nx.shape x).(0) in
  let valid = Nx.reshape [| l; 1 |] (Nx.cast dt valid) in
  let count = Nx.sum valid in
  let row t =
    rows_matrix u dt (P.map u (fun _ t -> Nx.unsqueeze ~axes:[ 0 ] t) t)
  in
  (* A row outside the window, or an element that did not vary, is 0: by
     [where], so that a value that is not finite there leaves the others. *)
  let kept = Nx.greater (Nx.mul valid (row moves)) (Nx.zeros_like x) in
  let keep a = Nx.where kept a (Nx.zeros_like a) in
  let x = keep (Nx.div (Nx.sub x (row m)) (row s)) in
  let g = keep (Nx.mul (Nx.sub g (row mg)) (row s)) in
  let q, _ = Nx.qr (Nx.transpose (Nx.concatenate ~axis:0 [ x; g ])) in
  let r = (Nx.shape q).(1) in
  let ridge = Nx.mul_s (Nx.eye_at (Nx.beside q) dt r) low_rank_ridge in
  let cov a =
    let p = Nx.matmul a q in
    Nx.add (Nx.div (Nx.matmul (Nx.transpose p) p) count) ridge
  in
  let lx = Nx.cholesky (cov x) and lg = Nx.cholesky (cov g) in
  let _, sv, vh = Nx.svd dt (Nx.matmul (Nx.transpose lg) lx) in
  let k =
    Nx.matmul
      (Nx.div vh (Nx.unsqueeze ~axes:[ 1 ] (Nx.sqrt sv)))
      (Nx.transpose lx)
  in
  let _, sk, rt = Nx.svd dt k in
  let w = Nx.square sk and v = Nx.transpose rt in
  let order = Nx.argsort ~descending:true (Nx.abs (Nx.log w)) in
  let keep = Nx.slice [ Nx.R (0, min rank r) ] order in
  let variances = Nx.take keep w in
  let directions =
    Nx.transpose (Nx.matmul q (Nx.take ~axis:1 keep v))
  in
  let directions, variances =
    if rank <= r then (directions, variances)
    else
      (* Fewer independent draws than directions: the rest change nothing. *)
      ( Nx.concatenate ~axis:0
          [
            directions;
            Nx.zeros_at (Nx.beside q) dt [| rank - r; (Nx.shape q).(0) |];
          ],
        Nx.concatenate ~axis:0
          [ variances; Nx.ones_at (Nx.beside q) dt [| rank - r |] ] )
  in
  let ok =
    Nx.logical_and
      (Nx.all (Nx.greater variances (Nx.zeros_like variances)))
      (Nx.logical_and
         (Nx.all (Nx.isfinite variances))
         (Nx.all (Nx.isfinite directions)))
  in
  let variances = Nx.where ok (clip variances) (Nx.ones_like variances) in
  let directions = Nx.where ok directions (Nx.zeros_like directions) in
  Gaussian.low_rank u ~mean:m ~scale:s
    ~directions:(matrix_rows u m directions)
    ~variances

(* [moments u n shift s ss] is the mean and variance of [n] values whose sums,
   shifted by [shift], are [s] and whose sums of squares are [ss]. *)
let moments u n shift s ss =
  let mean =
    P.map2 u
      (fun _ s sh -> Nx.add (Nx.div s (Nx.cast (Nx.dtype s) n)) sh)
      s shift
  in
  let var =
    P.map2 u
      (fun _ s ss ->
        let n = Nx.cast (Nx.dtype s) n in
        let m = Nx.div s n in
        Nx.maximum (Nx.sub (Nx.div ss n) (Nx.mul m m)) (Nx.zeros_like m))
      s ss
  in
  (mean, var)

(* [moves u f] is [1] where the fitted scales [f] are an element's own. *)
let moves u f =
  P.map u (fun _ f -> Nx.cast (Nx.dtype f) (Nx.greater f (Nx.zeros_like f))) f

let per_chain (type u f) (u : (u, 'd) P.t) (dt : (float, f) Nx.dtype) ~rank
    ~scale:current (w : (u, 'd) window) : (u, f, 'd) Gaussian.t =
  let mean, vx = moments u w.n w.shift w.sx w.sxx in
  let mg, vg = moments u w.n w.gshift w.sg w.sgg in
  let f = fitted u vx vg in
  let s = scale u ~current f in
  let gp = Gaussian.ptree u in
  if rank = 0 then
    Rune.vmap
      P.(u @-> u @-> returns gp)
      (fun m s -> Gaussian.diagonal u dt ~mean:m ~scale:s)
      mean s
  else
    let buffer = P.fold u (fun _ t _ -> (Nx.shape t).(1)) w.xs 0 in
    let valid = Nx.less (Nx.arange_at (Nx.beside w.n) Nx.int32 0 buffer 1) w.n in
    Rune.vmap
      P.(u @-> u @-> u @-> u @-> u @-> u @-> returns gp)
      (fun moves m mg s xs gs -> low_rank u dt ~rank valid ~moves m mg s xs gs)
      (moves u f) mean mg s w.xs w.gs

(* The chains' draws pooled: the variance across them is the mean of the chains'
   variances plus the variance of their means. *)
let pooled (type u f) (u : (u, 'd) P.t) (dt : (float, f) Nx.dtype) ~rank
    ~scale:current (w : (u, 'd) window) : (u, f, 'd) Gaussian.t =
  let pool (mean, var) =
    let m = P.map u (fun _ t -> Nx.mean ~axes:[ 0 ] t) mean in
    let v =
      P.map2 u
        (fun _ v mean ->
          let d = Nx.sub mean (Nx.mean ~axes:[ 0 ] ~keepdims:true mean) in
          Nx.add (Nx.mean ~axes:[ 0 ] v) (Nx.mean ~axes:[ 0 ] (Nx.square d)))
        var mean
    in
    (m, v)
  in
  let mean, vx = pool (moments u w.n w.shift w.sx w.sxx) in
  let mg, vg = pool (moments u w.n w.gshift w.sg w.sgg) in
  let f = fitted u vx vg in
  let s = scale u ~current f in
  if rank = 0 then Gaussian.diagonal u dt ~mean ~scale:s
  else
    let c, buffer =
      P.fold u (fun _ t _ -> ((Nx.shape t).(0), (Nx.shape t).(1))) w.xs (0, 0)
    in
    let flat x =
      P.map u
        (fun _ t ->
          let sh = Nx.shape t in
          Nx.reshape
            (Array.append
               [| c * buffer |]
               (Array.sub sh 2 (Array.length sh - 2)))
            t)
        x
    in
    let draw = Nx.arange_at (Nx.beside w.n) Nx.int32 0 (c * buffer) 1 in
    let valid = Nx.less (Nx.mod_s draw (Int32.of_int buffer)) w.n in
    low_rank u dt ~rank valid ~moves:(moves u f) mean mg s (flat w.xs)
      (flat w.gs)

(* Population fits *)

(* [population u dt lw x] is the Gaussian of the draws [x], on a leading axis of
   [n], weighted by [exp lw]: their mean, the diagonal of their covariance, and
   the covariance whitened by it in all its directions, so its covariance is
   theirs. The directions come from the smaller of the [d × d] covariance and
   the [n × n] Gram matrix of the whitened draws; a direction outside their span
   keeps the diagonal's variance, and a factorisation that fails leaves the
   diagonal. *)
let population (type f) u (dt : (float, f) Nx.dtype) lw x : (_, f, 'd) Gaussian.t =
  let w = Nx.exp (Nx.sub lw (Nx.logsumexp lw)) in
  let n = (Nx.shape w).(0) in
  let mean =
    P.map u
      (fun _ t ->
        if Rows.float_leaf t then
          Nx.sum ~axes:[ 0 ] (Nx.mul (Rows.column w t) t)
        else Nx.slice [ Nx.I 0 ] t)
      x
  in
  let centred =
    P.map2 u
      (fun _ t m ->
        if Rows.float_leaf t then Nx.sub t (Nx.unsqueeze ~axes:[ 0 ] m)
        else Nx.zeros_like t)
      x mean
  in
  let scale =
    P.map u
      (fun _ t ->
        if Rows.float_leaf t then
          Nx.sqrt
            (clip (Nx.sum ~axes:[ 0 ] (Nx.mul (Rows.column w t) (Nx.square t))))
        else Nx.ones_like (Nx.slice [ Nx.I 0 ] t))
      centred
  in
  let whitened =
    P.map2 u
      (fun _ t s ->
        if Rows.float_leaf t then
          Nx.mul
            (Rows.column (Nx.sqrt w) t)
            (Nx.div t (Nx.unsqueeze ~axes:[ 0 ] s))
        else t)
      centred scale
  in
  let y = rows_matrix u dt whitened in
  let d = (Nx.shape y).(1) in
  let lambda, directions =
    if d <= n then
      let lambda, v = Nx.eigh dt (Nx.matmul (Nx.transpose y) y) in
      (lambda, Nx.transpose v)
    else
      (* [Y Yᵀ v = λ v] gives [Yᵀ Y (Yᵀ v) = λ (Yᵀ v)], of norm [sqrt λ]. *)
      let lambda, v = Nx.eigh dt (Nx.matmul y (Nx.transpose y)) in
      let norm = Nx.sqrt (Nx.maximum_s lambda (Prec.tiny dt)) in
      (lambda, Nx.transpose (Nx.div (Nx.matmul (Nx.transpose y) v) norm))
  in
  (* Largest first: the directions outside the span, zeroed below, come last, so
     orthonormalising the directions leaves the others as they are. *)
  let lambda = Nx.flip ~axes:[ 0 ] lambda in
  let directions = Nx.flip ~axes:[ 0 ] directions in
  (* An eigenvalue at rounding level is a direction outside the span. *)
  let spans =
    Nx.greater lambda
      (Nx.mul_s (Nx.max lambda) (Prec.eps dt *. float_of_int (max n d)))
  in
  let variances = Nx.where spans lambda (Nx.ones_like lambda) in
  let directions =
    Nx.mul (Nx.unsqueeze ~axes:[ 1 ] (Nx.cast dt spans)) directions
  in
  let ok =
    Nx.logical_and
      (Nx.all (Nx.isfinite variances))
      (Nx.all (Nx.isfinite directions))
  in
  let variances = Nx.where ok (clip variances) (Nx.ones_like variances) in
  let directions = Nx.where ok directions (Nx.zeros_like directions) in
  Gaussian.low_rank u ~mean ~scale
    ~directions:(matrix_rows u mean directions)
    ~variances
