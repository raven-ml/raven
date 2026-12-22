(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The spectral routines' launches: spectral.cu's steps and the
   contraction's products, one submission a call.

     operand --(copy, unless C-contiguous)--> workspace
       --> eigh: Jacobi (n <= 32), else tridiagonalisation, divide and
           conquer (or bisection for values alone), back-transformation
       --> svd: Jacobi (both extents <= 32), else bidiagonalisation, QR
           sweeps (or bisection), back-transformation
       --> eig: a group of lanes a matrix of order <= 16, else a block;
           then Z X by a product

   The steps keep each matrix's workspace as kernels.h lays it out, in the
   call's workspace, which its products share. A product's ranges of k follow
   each matrix's extents alone, so no result's bits depend on the batch.

   An iteration that does not converge within its limit makes its matrix
   NaN in every result: 60 Jacobi sweeps (sp_jacobi.cuh), 30 iterates of
   a secular equation, its first guess among them, and 40 iterations of
   a correction's equation over three poles (sp_stedc.cuh), 30 max(10, h)
   QR iterations of eig, h the order balancing leaves to iterate on
   (sp_eig.cuh), and 6 k² rotations of the bidiagonal QR sweeps
   (sp_bd.cuh). A call reads all but the 40 once, and
   each of its launches passes them as words, which tests lower. *)

module A = Nx_array
module D = Nx_array.Dtype
module L = Nx_array.Layout
module K = Kernels
module C = Contract
module B = Kernels.Nx_sp_bd

(* Limits *)

type limits = { sweeps : int; steps : int; qr : int; rotations : int }

let limits = Atomic.make { sweeps = 60; steps = 30; qr = 30; rotations = 6 }

let bound_iterations ~sweeps ~steps ~qr ~rotations =
  if sweeps < 1 then invalid_arg "Nx_cuda.bound_iterations: sweeps";
  if steps < 1 then invalid_arg "Nx_cuda.bound_iterations: steps";
  if qr < 0 then invalid_arg "Nx_cuda.bound_iterations: qr";
  if rotations < 0 then invalid_arg "Nx_cuda.bound_iterations: rotations";
  Atomic.set limits { sweeps; steps; qr; rotations }

(* kernels.h's layouts, from nx_cuda_stubs.c, [t] and [r] the bytes of an
   element and of its real part: Jacobi's matrices a group and their
   shared bytes, and a matrix's workspace. *)
external sp_eigh_per : int -> int = "nx_cuda_sp_eigh_per" [@@noalloc]

external sp_eigh_smem : int -> t:int -> r:int -> int = "nx_cuda_sp_eigh_smem"
[@@noalloc]

external sp_svd_per : int -> int -> t:int -> r:int -> int = "nx_cuda_sp_svd_per"
[@@noalloc]

external sp_svd_smem : int -> int -> t:int -> r:int -> int
  = "nx_cuda_sp_svd_smem"
[@@noalloc]

external sp_td_per : int -> t:int -> r:int -> int = "nx_cuda_sp_td_per"
[@@noalloc]

external sp_dc_per : int -> r:int -> int = "nx_cuda_sp_dc_per" [@@noalloc]

external sp_eig_per : int -> t:int -> r:int -> int = "nx_cuda_sp_eig_per"
[@@noalloc]

external sp_bd_layout : int -> int -> int -> int -> int -> Bytes.t
  = "nx_cuda_sp_bd_layout"

(* A large svd's workspace a matrix, nx_sp_bd_layout's for g of [m] x [k]:
   its field at the offset [f] of B, a size_t but [cap], an int. *)
let sp_bd ~m ~k ~gc ~t ~r =
  let l = sp_bd_layout m k gc t r in
  fun f ->
    if f = B.cap then Int32.to_int (Bytes.get_int32_le l f)
    else Int64.to_int (Bytes.get_int64_le l f)

(* Formats *)

(* A routine's arithmetic: its kernels' suffix, its NX_FMT_ code, the
   bytes of its element and of its real part, its dtype, and the call's
   limits, read once when the call is planned. *)
type fmt = {
  name : string;
  code : int;
  t : int;
  r : int;
  dt : D.any;
  lim : limits;
}

let fmt_of ~lim (D.Any dt as any) =
  match dt with
  | D.Float32 ->
      { name = "f32"; code = K.fmt_f32; t = 4; r = 4; dt = any; lim }
  | D.Float64 ->
      { name = "f64"; code = K.fmt_f64; t = 8; r = 8; dt = any; lim }
  | D.Complex64 ->
      { name = "c64"; code = K.fmt_c64; t = 8; r = 4; dt = any; lim }
  | D.Complex128 ->
      { name = "c128"; code = K.fmt_c128; t = 16; r = 8; dt = any; lim }
  | _ -> invalid_arg "Spectral: not a routine's dtype"

let real_fmt f =
  fmt_of ~lim:f.lim
    (if f.r = 4 then D.Any D.Float32 else D.Any D.Float64)

let cdiv a b = (a + b - 1) / b

(* A grid of [blocks] groups, the kernels looping over those past it. *)
let grid_of blocks = Int.max 1 (Int.min blocks (1 lsl 30))
let blocks work per = grid_of (cdiv work per)

(* A staging's groups a matrix of [rows]: sp_block.h's stage_groups. *)
let stage_groups rows = Int.min K.sp_groups (cdiv rows 32)

(* Calls *)

(* An argument of a step: an address read or written, an integer, or
   NULL. *)
type arg = Read of int * int | Write of int * int | N of int | Null

(* [n] bytes of the workspace, as a written address. *)
let take b n = Write (C.ws_slot, C.take b n)

let byte = function Read (_, at) | Write (_, at) -> at | N _ | Null -> 0

let plus a n =
  match a with
  | Read (s, at) -> Read (s, at + n)
  | Write (s, at) -> Write (s, at + n)
  | x -> x

(* The steps one kernel takes in every format, which it reads from the
   word K.sp_fmt. *)
let any_format =
  let t = Hashtbl.create 32 in
  Array.iteri
    (fun k (name, i) ->
      match (i : K.instance) with
      | Spectral_any _ | Spectral_real _ -> Hashtbl.replace t name k
      | _ -> ())
    K.kernels;
  t

let launch b f entry ?(gy = 1) ?(gz = 1) ~gx ~threads ?(shared = 0) args =
  let w = Bytes.make (8 * K.sp_args) '\000' and refs = ref [] in
  List.iteri
    (fun i a ->
      let at = 8 * i in
      match a with
      | Read (s, off) -> C.address refs w at s off ~write:false
      | Write (s, off) -> C.address refs w at s off ~write:true
      | N v -> Bytes.set_int64_le w at (Int64.of_int v)
      | Null -> ())
    args;
  let kernel =
    match Hashtbl.find_opt any_format ("sp_" ^ entry) with
    | Some k ->
        Bytes.set_int64_le w (8 * K.sp_fmt) (Int64.of_int f.code);
        k
    | None -> Launch.kernel ("sp_" ^ entry ^ "_" ^ f.name)
  in
  let set k v = Bytes.set_int64_le w (8 * k) (Int64.of_int v) in
  set K.sp_sweeps f.lim.sweeps;
  set K.sp_steps f.lim.steps;
  set K.sp_qr f.lim.qr;
  set K.sp_rotations f.lim.rotations;
  C.launch b ~kernel ~gx ~gy ~gz ~threads ~shared w refs

(* [c <- op(a) op(b)], plus [c] where [acc], negated where [neg], over [nz]
   matrices of the workspace at the bytes [cb], [ab] and [bb]: row-major, [op] 0
   as it lies, 1 transposed, 2 conjugate-transposed. Its ranges of k, at least
   [least], are each matrix's: few tiles over a long k split it. The workspace
   it takes returns once it is planned. *)
let gemm ?(least = 1) b f ~cb ~ab ~bb ~m ~n ~k ~lda ~ldb ~ldc ~opa ~opb ~sa ~sb
    ~sc ~acc ~neg ~nz =
  if m > 0 && n > 0 && nz > 0 then begin
    let view at ~sb ~rs ~cs ~rows ~cols =
      let l =
        L.v
          ~strides:(Iarray.of_array [| sb; rs; cs |])
          (Iarray.of_array [| nz; rows; cols |])
      in
      C.work ~at f.dt l
    in
    let op o at ~ld ~s ~rows ~cols =
      if o = 0 then view at ~sb:s ~rs:ld ~cs:1 ~rows ~cols
      else view at ~sb:s ~rs:1 ~cs:ld ~rows ~cols
    in
    let ranges = Int.max least (C.ranges ~rows:m ~cols:n ~k) in
    let o =
      {
        C.init_first = false;
        neg;
        conj_a = opa = 2;
        conj_b = opb = 2;
        tri = 0;
        ranges = Some ranges;
      }
    in
    let mark = C.mark b in
    C.product b o ~acc:f.dt ~init:acc
      ~y:(view cb ~sb:sc ~rs:ldc ~cs:1 ~rows:m ~cols:n)
      (op opa ab ~ld:lda ~s:sa ~rows:m ~cols:k)
      (op opb bb ~ld:ldb ~s:sb ~rows:k ~cols:n);
    C.release b mark
  end

(* The ranges of VᴴV's [k] terms, V a block of reflectors: 32 terms each, or an
   eighth of them. The block's T is built from VᴴV, and I − V T Vᴴ is only as
   unitary as T matches V. On a matrix of equal elements the terms are equal,
   and the roundings of one long chain all go one way. *)
let gram_ranges k = Int.min 8 (cdiv k 32)

(* eigh *)

let tnb = K.sp_tnb
let leaf = K.sp_leaf

let rec eigh_dev b f ~a ~w ~v ~nb ~n =
  if nb > 0 && n > 0 then
    if n <= 32 then
      let per = sp_eigh_per n in
      launch b f "eigh_jacobi"
        ~gx:(grid_of (cdiv nb per))
        ~threads:K.sp_threads
        ~shared:(sp_eigh_smem n ~t:f.t ~r:f.r)
        [ a; w; v; N nb; N n ]
    else eigh_large b f ~a ~w ~v ~nb ~n

(* Tridiagonalisation, divide and conquer or bisection, the reflectors'
   blocks applied. *)
and eigh_large b f ~a ~w ~v ~nb ~n =
  let rf = real_fmt f in
  let t = f.t and r = f.r and nn = n * n in
  let tp = sp_td_per n ~t ~r in
  let ws = take b (nb * tp) in
  let wsb = byte ws in
  for scan = 1 downto 0 do
    launch b f "td_stage"
      ~gx:(grid_of (nb * stage_groups n))
      ~threads:256
      [ a; ws; N nb; N n; N scan ]
  done;
  let st = tp / t in
  let j0 = ref 0 in
  while !j0 < n do
    let nbk = Int.min tnb (n - !j0) in
    for i = 0 to nbk do
      let col = !j0 + i in
      (* Each matrix's blocks of K.sp_threads rows from column [col]'s;
         past the last column W is read no more. *)
      if col < n then
        launch b f "td_col"
          ~gx:(grid_of (nb * (cdiv n K.sp_threads - (col / K.sp_threads))))
          ~threads:256
          [ ws; N nb; N n; N !j0; N nbk; N i ];
      if i < nbk && col < n - 1 then
        launch b f "td_hemv"
          ~gx:(blocks (nb * cdiv (n - col - 1) 8) 1)
          ~threads:256
          [ ws; N nb; N n; N !j0; N i ]
    done;
    let r0 = !j0 + nbk in
    let mt = n - r0 in
    if mt > 0 then begin
      (* A22 -= V W^H + W V^H, row-major views of the column-major
         buffers. *)
      let a22 = wsb + ((r0 + (r0 * n)) * t) in
      let wv = wsb + ((nn + r0) * t) and vv = wsb + ((r0 + (!j0 * n)) * t) in
      gemm b f ~cb:a22 ~ab:wv ~bb:vv ~m:mt ~n:mt ~k:nbk ~lda:n ~ldb:n ~ldc:n
        ~opa:2 ~opb:0 ~sa:st ~sb:st ~sc:st ~acc:true ~neg:true ~nz:nb;
      gemm b f ~cb:a22 ~ab:vv ~bb:wv ~m:mt ~n:mt ~k:nbk ~lda:n ~ldb:n ~ldc:n
        ~opa:2 ~opb:0 ~sa:st ~sb:st ~sc:st ~acc:true ~neg:true ~nz:nb
    end;
    j0 := !j0 + tnb
  done;
  launch b f "td_diag" ~gx:(blocks (nb * n) 256) ~threads:256 [ ws; N nb; N n ];
  let dstride = tp / r in
  let dsrc = plus ws ((nn + (2 * n * tnb) + (2 * tnb * tnb) + n) * t) in
  let esrc = plus dsrc (n * r) in
  match v with
  | Null ->
      let wt = take b (nb * n * r) in
      launch b rf "tri_bisect"
        ~gx:(blocks (nb * n) 128)
        ~threads:128
        [ dsrc; esrc; N dstride; wt; N nb; N n; N 0; N n ];
      launch b f "td_out"
        ~gx:(blocks (nb * nn) 256)
        ~threads:256
        [ ws; wt; N n; Null; N 0; Null; w; Null; N nb; N n ]
  | _ ->
      (* Divide and conquer on T. *)
      let dp = sp_dc_per n ~r in
      let dw = take b (nb * dp) in
      let nl = cdiv n leaf in
      let last = n - ((nl - 1) * leaf) in
      let nfull = nb * (nl - 1) in
      let lf =
        take b
          ((((nfull * leaf * leaf) + (nb * last * last)) * r * 2)
          + (((nfull * leaf) + (nb * last)) * r))
      in
      let lt = plus lf (nfull * leaf * leaf * r) in
      let vf = plus lt (nb * last * last * r) in
      let vt = plus vf (nfull * leaf * leaf * r) in
      let wf = plus vt (nb * last * last * r) in
      let wt = plus wf (nfull * leaf * r) in
      launch b rf "dc_leaves" ~gx:(grid_of nb) ~threads:256
        [ dw; dsrc; esrc; N dstride; lf; lt; N nb; N n ];
      eigh_dev b rf ~a:lf ~w:wf ~v:vf ~nb:nfull ~n:leaf;
      eigh_dev b rf ~a:lt ~w:wt ~v:vt ~nb ~n:last;
      launch b rf "dc_scatter"
        ~gx:(blocks (nb * nn) 256)
        ~threads:256
        [ dw; wf; vf; wt; vt; N nb; N n ];
      let lev = ref 1 in
      while leaf lsl (!lev - 1) < n do
        let span = leaf lsl !lev in
        let merges = nb * cdiv n span in
        let la = [ dw; N nb; N n; N !lev ] in
        launch b rf "dc_deflate" ~gx:(grid_of merges) ~threads:256 la;
        for phase = 0 to 2 do
          launch b rf "dc_secular"
            ~gx:(blocks (nb * n) 128)
            ~threads:128
            [ dw; N nb; N n; N !lev; N phase ]
        done;
        let tiles = cdiv (Int.min span n) 64 in
        launch b rf "dc_product" ~gx:tiles ~gy:tiles ~gz:(Int.min merges 65535)
          ~threads:256 la;
        launch b rf "dc_sort" ~gx:(grid_of merges) ~threads:256 la;
        incr lev
      done;
      (* v = Q Z: Z complex where a is, the panels' blocks last first. *)
      let z = take b (nb * nn * t) and w2 = take b (nb * tnb * n * t) in
      let zb = byte z and w2b = byte w2 in
      launch b f "td_zinit"
        ~gx:(blocks (nb * nn) 256)
        ~threads:256
        [ dw; N (dp / r); z; N nb; N n ];
      let vco = nn + (n * tnb) in
      let tto = vco + (n * tnb) in
      let go = tto + (tnb * tnb) in
      let j0 = ref ((n - 1) / tnb * tnb) in
      while !j0 >= 0 do
        let nbk = Int.min tnb (n - !j0) and m = n - !j0 - 1 in
        if m > 0 then begin
          launch b f "td_vcopy"
            ~gx:(blocks (nb * m * nbk) 256)
            ~threads:256
            [ ws; N nb; N n; N !j0; N nbk ];
          let vc = wsb + (vco * t)
          and tm = wsb + (tto * t)
          and g = wsb + (go * t) in
          gemm b f ~least:(gram_ranges m) ~cb:g ~ab:vc ~bb:vc ~m:nbk ~n:nbk ~k:m
            ~lda:nbk ~ldb:nbk ~ldc:nbk ~opa:2 ~opb:0 ~sa:st ~sb:st ~sc:st
            ~acc:false ~neg:false ~nz:nb;
          launch b f "larft" ~gx:(grid_of nb) ~threads:32
            [
              plus ws (tto * t); plus ws (go * t);
              plus ws ((go + (tnb * tnb) + !j0) * t); N nb; N nbk; N tp;
            ];
          let wv = wsb + (nn * t) and zs = zb + ((!j0 + 1) * t) in
          gemm b f ~cb:wv ~ab:vc ~bb:zs ~m:nbk ~n ~k:m ~lda:nbk ~ldb:n ~ldc:n
            ~opa:2 ~opb:1 ~sa:st ~sb:nn ~sc:st ~acc:false ~neg:false ~nz:nb;
          gemm b f ~cb:w2b ~ab:tm ~bb:wv ~m:nbk ~n ~k:nbk ~lda:tnb ~ldb:n ~ldc:n
            ~opa:0 ~opb:0 ~sa:st ~sb:st ~sc:(tnb * n) ~acc:false ~neg:false
            ~nz:nb;
          gemm b f ~cb:zs ~ab:w2b ~bb:vc ~m:n ~n:m ~k:nbk ~lda:n ~ldb:nbk ~ldc:n
            ~opa:1 ~opb:1 ~sa:(tnb * n) ~sb:st ~sc:nn ~acc:true ~neg:true ~nz:nb
        end;
        j0 := !j0 - tnb
      done;
      let dd = plus dw (3 * nn * r) in
      let fx = plus dw ((((3 * nn) + (10 * n)) * r) + (5 * n * 4)) in
      launch b f "td_out"
        ~gx:(blocks (nb * nn) 256)
        ~threads:256
        [ ws; dd; N (dp / r); fx; N (dp / 4); z; w; v; N nb; N n ]

(* svd *)

(* Whether an svd of [mm] x [k] matrices, mm >= k, first factors each as
   Q R (svd_large): from 4096 rows and 4 rows a column. On an RTX 5000
   Ada fewer rows lose to the QR's own launches, 20% at 2048 x 128; at
   4096 rows shapes lose at most 4% (complex64 128 columns' vectors) and
   gain up to 10%, and past both bounds every shape measured gains. *)
let qr_first ~mm ~k = mm >= 4096 && mm >= 4 * k

let rec svd_dev b f ~a ~s ~u ~vh ~nb ~m ~n ~uc ~vr =
  if nb > 0 then
    if Int.min m n = 0 then
      begin if u <> Null then begin
        launch b f "eye"
          ~gx:(blocks (nb * m * uc) 256)
          ~threads:256 [ u; N nb; N m; N uc ];
        launch b f "eye"
          ~gx:(blocks (nb * vr * n) 256)
          ~threads:256 [ vh; N nb; N vr; N n ]
      end
      end
    else if m <= 32 && n <= 32 then
      let per = sp_svd_per m n ~t:f.t ~r:f.r in
      launch b f "svd_jacobi"
        ~gx:(grid_of (cdiv nb per))
        ~threads:K.sp_threads
        ~shared:(sp_svd_smem m n ~t:f.t ~r:f.r)
        [ a; s; u; vh; N nb; N m; N n; N uc; N vr ]
    else svd_large b f ~a ~s ~u ~vh ~nb ~m ~n ~uc ~vr

(* Bidiagonalisation, then bisection on the Golub-Kahan matrix for values
   alone, or recorded QR sweeps applied in a wavefront and the reflectors'
   blocks for vectors. A matrix [qr_first] takes is factored as Q R in its
   workspace, R bidiagonalised in a K x K one, and R's vectors lifted back
   for Q's reflectors. *)
and svd_large b f ~a ~s ~u ~vh ~nb ~m ~n ~uc ~vr =
  let rf = real_fmt f in
  let mm = Int.max m n and k = Int.min m n in
  let wide = m < n and vec = u <> Null in
  let gc = if not vec then 0 else if wide then vr else uc in
  let t = f.t and r = f.r and bdnb = K.sp_bd_nb in
  (* A workspace for matrices of [rows] x k. *)
  let space rows =
    let l = sp_bd ~m:rows ~k ~gc ~t ~r in
    let ws = take b (nb * l B.per) in
    (l, ws, byte ws, [ ws; N nb; N rows; N k; N gc ], l B.per / t)
  in
  (* X <- Q X, or Q^H X under [adj], Q the block reflector of the panel's
     [nbk] reflectors from [j0], left ([side] 0) or right; X's rows from
     the reflectors' first, [cols] of them [ld] apart from [xm]. *)
  let reflect (l, ws, wsb, base, st) ~adj ~side ~j0 ~nbk ~xm ~ld ~cols =
    let r0 = if side = 1 then j0 + 1 else j0 in
    let mr = ld - r0 and wc = Int.max gc k in
    if mr > 0 && cols > 0 then begin
      let vc = wsb + l B.vc and tm = wsb + l B.tm and gg = wsb + l B.gg in
      let w1 = wsb + l B.w1 and w2 = wsb + l B.w2 in
      launch b f "bd_vcopy"
        ~gx:(blocks (nb * mr * nbk) 256)
        ~threads:256
        (base @ [ N j0; N nbk; N side ]);
      gemm b f ~least:(gram_ranges mr) ~cb:gg ~ab:vc ~bb:vc ~m:nbk ~n:nbk ~k:mr
        ~lda:nbk ~ldb:nbk ~ldc:nbk ~opa:2 ~opb:0 ~sa:st ~sb:st ~sc:st ~acc:false
        ~neg:false ~nz:nb;
      let tau = if side = 1 then l B.taup else l B.tauq in
      launch b f "larft" ~gx:(grid_of nb) ~threads:32
        [
          plus ws (l B.tm); plus ws (l B.gg); plus ws (tau + (j0 * t)); N nb;
          N nbk; N (l B.per);
        ];
      let xs = xm + (r0 * t) in
      gemm b f ~cb:w1 ~ab:vc ~bb:xs ~m:nbk ~n:cols ~k:mr ~lda:nbk ~ldb:ld
        ~ldc:wc ~opa:2 ~opb:1 ~sa:st ~sb:st ~sc:st ~acc:false ~neg:false
        ~nz:nb;
      gemm b f ~cb:w2 ~ab:tm ~bb:w1 ~m:nbk ~n:cols ~k:nbk ~lda:bdnb ~ldb:wc
        ~ldc:wc
        ~opa:(if adj then 2 else 0)
        ~opb:0 ~sa:st ~sb:st ~sc:st ~acc:false ~neg:false ~nz:nb;
      gemm b f ~cb:xs ~ab:w2 ~bb:vc ~m:cols ~n:mr ~k:nbk ~lda:wc ~ldb:nbk
        ~ldc:ld ~opa:1 ~opb:1 ~sa:st ~sb:st ~sc:st ~acc:true ~neg:true ~nz:nb
    end
  in
  (* The panels' columns, each matrix's blocks of [rb] rows from column
     [col]'s, then for the bidiagonal its blocks of 32 columns from [col +
     1]'s; past the last column X is read no more. A QR's panel is
     followed by its block reflector on the columns past it, the
     bidiagonal's by g22 -= V Y^H + X U, row-major views of the
     column-major g (K x M from r0), Y (NB x K) and X (NB x M). A QR's
     column [col] starts at the block of [col - 1], whose reflector it
     applies, the panel's last at i = nbk. *)
  let reduce ((l, _, wsb, base, st) as w) ~rows ~qr =
    (* A block's rows: bd_col's 32, bd_qr's 32 at a time, at most
       K.sp_groups blocks. *)
    let rb = if qr then 32 * cdiv (cdiv rows 32) K.sp_groups else 32 in
    let j0 = ref 0 in
    while !j0 < k do
      let nbk = Int.min bdnb (k - !j0) in
      for i = 0 to nbk do
        let col = !j0 + i in
        let k0 = (if qr && i > 0 then col - 1 else col) / rb in
        if col < k || qr then
          launch b f
            (if qr then "bd_qr" else "bd_col")
            ~gx:(grid_of (nb * (cdiv rows rb - k0)))
            ~threads:256
            (base @ [ N !j0; N nbk; N i ]);
        if (not qr) && i < nbk && col < k - 1 then
          launch b f "bd_row"
            ~gx:(grid_of (nb * (cdiv k 32 - ((col + 1) / 32))))
            ~threads:256
            (base @ [ N !j0; N i ])
      done;
      let r0 = !j0 + nbk in
      if r0 < k then begin
        let at i j = wsb + l B.g + ((i + (j * rows)) * t) in
        if qr then
          reflect w ~adj:true ~side:0 ~j0:!j0 ~nbk ~xm:(at 0 r0) ~ld:rows
            ~cols:(k - r0)
        else begin
          let y = wsb + l B.w1 + (r0 * t) and x = wsb + l B.vc + (r0 * t) in
          gemm b f ~cb:(at r0 r0) ~ab:y ~bb:(at r0 !j0) ~m:(k - r0)
            ~n:(rows - r0) ~k:nbk ~lda:k ~ldb:rows ~ldc:rows ~opa:2 ~opb:0
            ~sa:st ~sb:st ~sc:st ~acc:true ~neg:true ~nz:nb;
          gemm b f ~cb:(at r0 r0) ~ab:(at !j0 r0) ~bb:x ~m:(k - r0)
            ~n:(rows - r0) ~k:nbk ~lda:rows ~ldb:rows ~ldc:rows ~opa:0 ~opb:0
            ~sa:st ~sb:st ~sc:st ~acc:true ~neg:true ~nz:nb
        end
      end;
      j0 := !j0 + bdnb
    done
  in
  (* X <- Q X over Q's panels, last first, on u's side, or Y <- P Y on
     v's. *)
  let back ((l, _, wsb, _, _) as w) ~rows ~side =
    let refl = if side = 1 then k - 1 else k in
    let xm = wsb + if side = 1 then l B.y else l B.x in
    let ld = if side = 1 then k else rows
    and cols = if side = 1 then k else gc in
    let j0 = ref ((refl - 1) / bdnb * bdnb) in
    while !j0 >= 0 && refl > 0 do
      let nbk = Int.min bdnb (refl - !j0) in
      reflect w ~adj:false ~side ~j0:!j0 ~nbk ~xm ~ld ~cols;
      j0 := !j0 - bdnb
    done
  in
  let ((l, ws, _, base, _) as w) = space mm in
  for scan = 1 downto 0 do
    launch b f "bd_stage"
      ~gx:(grid_of (nb * stage_groups mm))
      ~threads:256
      ((a :: base) @ [ N m; N n; N scan ])
  done;
  let qr = qr_first ~mm ~k in
  let ((l2, ws2, _, base2, _) as w2) =
    if not qr then w
    else begin
      reduce w ~rows:mm ~qr:true;
      let w2 = space k in
      let _, _, _, base2, _ = w2 in
      launch b f "bd_restage"
        ~gx:(blocks (nb * k * k) 256)
        ~threads:256
        (base2 @ [ ws; N (l B.per); N (l B.g); N (l B.d); N (l B.st); N mm ]);
      w2
    end
  in
  let rows2 = if qr then k else mm in
  reduce w2 ~rows:rows2 ~qr:false;
  if not vec then begin
    let dt = take b ((nb * 2 * k * r * 2) + (nb * k * r)) in
    let et = plus dt (nb * 2 * k * r) in
    let lam = plus et (nb * 2 * k * r) in
    launch b f "bd_tgk"
      ~gx:(blocks (nb * 2 * k) 256)
      ~threads:256
      (base2 @ [ dt; et ]);
    launch b rf "tri_bisect"
      ~gx:(blocks (nb * k) 128)
      ~threads:128
      [ dt; et; N (2 * k); lam; N nb; N (2 * k); N k; N k ];
    launch b f "bd_values"
      ~gx:(blocks (nb * k) 256)
      ~threads:256
      (base2 @ [ lam; s ])
  end
  else begin
    (* Rounds: every one but a matrix's last records more than cap - K
       rotations (a sweep's at most K - 1 more would pass cap), and a
       matrix records fewer than R + 2 K before it converges or fails, R =
       max(l K², K) its limit of rotations, l 6 but in tests: its counted
       rotations, below R + K, and a rotation for each 2 x 2 block, at
       most K / 2. A matrix done earlier skips the rest. *)
    launch b f "bd_ginit" ~gx:(grid_of nb) ~threads:256 base2;
    let most = Int.max (f.lim.rotations * k * k) k in
    let rounds = cdiv (most + (2 * k)) (l2 B.cap - k) + 1 in
    let gs = if 2 * k * r <= 48 * 1024 then 2 * k * r else 0 in
    for _ = 1 to rounds do
      launch b f "bd_gen" ~gx:(grid_of nb) ~threads:32 ~shared:gs base2;
      launch b f "bd_apply" ~gx:(blocks (nb * 2 * k) 128) ~threads:128 base2
    done;
    launch b f "bd_xinit"
      ~gx:(blocks (nb * ((rows2 * gc) + (k * k))) 256)
      ~threads:256 base2;
    back w2 ~rows:rows2 ~side:0;
    back w2 ~rows:rows2 ~side:1;
    if qr then begin
      launch b f "bd_lift"
        ~gx:(blocks (nb * ((mm * gc) + (k * k) + k + K.sp_st_words)) 256)
        ~threads:256
        (base
        @ [
            ws2; N (l2 B.per); N (l2 B.x); N (l2 B.y); N (l2 B.d); N (l2 B.st);
          ]);
      back w ~rows:mm ~side:0
    end;
    launch b f "bd_rank" ~gx:(blocks (nb * k) 256) ~threads:256 base;
    let per = k + (m * uc) + (vr * n) in
    launch b f "bd_out"
      ~gx:(blocks (nb * per) 256)
      ~threads:256
      (base @ [ s; u; vh; N m; N n; N uc; N vr ])
  end

(* eig *)

(* A matrix's group: past 32, fewer threads where the reals are doubles,
   whose arithmetic is slow enough on sm_89 that the sweeps' barriers
   and serial steps cost more than the wider rows save. *)
let eig_threads f n =
  if n <= 32 then 32 else if f.r = 8 then 64 else if n <= 128 then 128 else 256

(* The shared bytes eig's Schur step adds for a matrix it holds: H, the
   reflectors' column and, for the vectors, Z, at leading dimension n | 1,
   in 16; single precision only, at most sp_eig_held_bytes
   (eig_held_bytes). *)
let eig_held f n ~vec =
  let e = ((if vec then 2 else 1) * (n lor 1) * n) + n in
  let bytes = ((e * f.t) + 15) land -16 in
  if f.r <> 4 || bytes > K.sp_eig_held_bytes then 0 else bytes

(* eig's Schur step: a matrix a group of the fewest lanes, a power of
   two, that cover a column, a warp a block. 32 lanes are a block's
   warp, which the block's kernel runs. *)
let eig_lanes n =
  let rec up w = if w >= n then w else up (2 * w) in
  up 1

let eig_schur b f ~a ~w ~wsp ~vec ~nb ~n =
  let words = [ a; w; wsp; N (Bool.to_int vec); N nb; N n ] in
  let gw = eig_lanes n in
  if gw < 32 then begin
    let per = 32 / gw in
    launch b f "eig_lanes" ~gx:(grid_of (cdiv nb per)) ~threads:32
      ~shared:(per * eig_held f n ~vec)
      (words @ [ N gw ])
  end
  else
    let th = eig_threads f n in
    launch b f "eig_schur" ~gx:(grid_of nb) ~threads:th
      ~shared:((th * (f.r + 4)) + eig_held f n ~vec)
      words

let eig_dev b f ~a ~w ~v ~nb ~n =
  if nb > 0 && n > 0 then begin
    let per = sp_eig_per n ~t:f.t ~r:f.r and th = eig_threads f n in
    let wsp = take b (nb * per) in
    let vec = v <> Null in
    eig_schur b f ~a ~w ~wsp ~vec ~nb ~n;
    if vec then begin
      let g = grid_of (cdiv (nb * n) 128) in
      launch b f "eig_norms" ~gx:g ~threads:128 [ wsp; N nb; N n ];
      launch b f "eig_vectors" ~gx:g ~threads:128 [ wsp; N nb; N n ];
      let nn = n * n and st = per / f.t in
      let zp = take b (nb * nn * f.t) in
      let wb = byte wsp in
      gemm b f ~cb:(byte zp)
        ~ab:(wb + (nn * f.t))
        ~bb:(wb + (2 * nn * f.t))
        ~m:n ~n ~k:n ~lda:n ~ldb:n ~ldc:n ~opa:1 ~opb:1 ~sa:st ~sb:st ~sc:nn
        ~acc:false ~neg:false ~nz:nb;
      launch b f "eig_finish" ~gx:(grid_of nb) ~threads:th
        [ zp; v; wsp; N nb; N n ]
    end
  end

(* Calls *)

let batch_of (A.Any x) =
  let l = A.layout x in
  let n = ref 1 in
  for i = 0 to L.rank l - 3 do
    n := !n * L.dim l i
  done;
  !n

let dims (A.Any x) =
  let l = A.layout x in
  let r = L.rank l in
  (L.dim l (r - 2), L.dim l (r - 1))

let elt_bytes (A.Any x) = D.bytes (A.dtype x) 1

(* A call's format, its limits read once. *)
let call_fmt (A.Any a) = fmt_of ~lim:(Atomic.get limits) (D.Any (A.dtype a))

(* A call on [x]: [plan] adds its launches, its operand read in place where
   C-contiguous, else from a copy in the workspace in C order. *)
let run x plan =
  let (A.Any a) = x in
  let f = call_fmt x in
  let b = C.builder () in
  let l = A.layout a in
  let src =
    if L.is_contiguous l then Read (C.slot b (A.buffer a), L.offset l * f.t)
    else begin
      let at = C.take b (L.numel l * f.t) in
      C.copy b ~src:(C.array x)
        ~dst:(C.work ~at f.dt (L.contiguous (L.shape l)));
      Read (C.ws_slot, at)
    end
  in
  plan b f src;
  Ok [ C.finish ~most:8 b ]

(* A destination's address. *)
let out b (A.Any y) =
  Write (C.slot b (A.buffer y), L.offset (A.layout y) * elt_bytes (A.Any y))

let eigh ~w ?v x =
  let nb = batch_of x and n, _ = dims x in
  if nb = 0 || n = 0 then Ok []
  else
    run x (fun b f src ->
        let v = match v with None -> Null | Some v -> out b v in
        eigh_dev b f ~a:src ~w:(out b w) ~v ~nb ~n)

let svd ~s ?vectors x =
  let nb = batch_of x and m, n = dims x in
  if nb = 0 then Ok []
  else
    let uc, vr =
      match vectors with
      | None -> (0, 0)
      | Some (u, vh) -> (snd (dims u), fst (dims vh))
    in
    run x (fun b f src ->
        let u, vh =
          match vectors with
          | None -> (Null, Null)
          | Some (u, vh) -> (out b u, out b vh)
        in
        svd_dev b f ~a:src ~s:(out b s) ~u ~vh ~nb ~m ~n ~uc ~vr)

let eig ~w ?v x =
  let nb = batch_of x and n, _ = dims x in
  if nb = 0 || n = 0 then Ok []
  else
    run x (fun b f src ->
        let v = match v with None -> Null | Some v -> out b v in
        eig_dev b f ~a:src ~w:(out b w) ~v ~nb ~n)
