(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The spectral routines' launches: spectral.metal's steps, one call a routine.

   operand (read in place where C-contiguous, else copied) --> eigh: Jacobi (n
   <= 32), else the tridiagonal reduction in panels, then bisection for w alone,
   or divide and conquer and the panels' reflectors applied for v --> svd:
   Jacobi (both extents <= 32), the identity's columns where k = 0, else a QR
   where not square (factor.ml), then Jacobi (k <= 32) or bidiagonalisation and,
   on the Golub-Kahan matrix, bisection for s alone, or eigh's divide and
   conquer, its vectors' halves made orthonormal and the reflectors applied for
   u and vh --> eig, values: load, Hessenberg in ranges of columns, QR in slices
   of sweeps, w

   This follows nx.amd's spectral.ml, its orders of operations and workspace
   layouts. A step's units, a group's or a thread's as kernels.h states, split
   into as many launches as keep each launch's estimate within the budget
   ({!Plan.allowed}), each from its first unit (its kernel's FIRST word) to
   below its last (COUNT): the kernels loop over their launch's units alone, and
   no bit follows where a launch's units start or end. A unit whose estimate
   alone passes the budget declines the call.

   An iteration that does not converge within its limit makes its matrix NaN in
   every result: 60 Jacobi sweeps (sp_jacobi.h) and 30 max(10, h) QR sweeps of
   eig in all, h the order balancing leaves to iterate on (sp_eig.h). A call
   reads the limits once, and each of its launches passes them as words, which
   tests lower. *)

module A = Nx_array
module D = Nx_array.Dtype
module L = Nx_array.Layout
module K = Kernels
module O = Operands

let cdiv a b = (a + b - 1) / b
let r16 a = (a + 15) / 16 * 16
let r256 x = (x + 255) land lnot 255

(* Limits *)

type limits = {
  sweeps : int;
  steps : int;
  qr : int;
  passes : int;
  secular : int;
  schur : schur;
}

(* eig's multishift QR: [ms_sweeps (⌈m/16⌉ + 10)] sweeps and [ms_shifts m (m +
   186)] shifts times their blocks' order, m = max(10, h); epochs of at most
   [epoch] windows, 0 for the library's choice, as its word passes it; an early
   deflation's window Schur of [j] rows, and the Schur form of the [j] rows its
   next shifts come from, stopped after [window j²] bulge positions; and a
   launch's allowance, the share [allowance] of the library's, which 1. leaves
   whole. *)
and schur = {
  ms_sweeps : int;
  ms_shifts : int;
  epoch : int;
  window : int;
  allowance : float;
}

(* Balancing's scaling stops after 256 passes: each scale stays within xGEBAL's
   guards, 2^±103, so a scale drifting an exponent a pass settles within 206
   passes. *)
let passes = 256

(* The most steps of a root of divide and conquer's secular equation (xLAED4's
   limit). *)
let secular = 30

let schur =
  { ms_sweeps = 20; ms_shifts = 11; epoch = 0; window = 2; allowance = 1. }

let limits =
  Atomic.make { sweeps = 60; steps = max_int; qr = 30; passes; secular; schur }

let bound_iterations ~sweeps ~steps ~qr ~passes ~secular =
  if sweeps < 1 then invalid_arg "Nx_metal.bound_iterations: sweeps";
  if steps < 1 then invalid_arg "Nx_metal.bound_iterations: steps";
  if qr < 0 then invalid_arg "Nx_metal.bound_iterations: qr";
  if passes < 1 then invalid_arg "Nx_metal.bound_iterations: passes";
  if secular < 1 then invalid_arg "Nx_metal.bound_iterations: secular";
  let l = Atomic.get limits in
  Atomic.set limits { l with sweeps; steps; qr; passes; secular };
  Plan.renew ()

let bound_schur ?epoch ?(allowance = 1.) ~sweeps ~shifts ~window () =
  let check name v =
    if v < 0 then invalid_arg ("Nx_metal.bound_schur: " ^ name)
  in
  check "sweeps" sweeps;
  check "shifts" shifts;
  check "window" window;
  let epoch =
    match epoch with
    | None -> 0
    | Some e when e > 0 -> e
    | Some _ -> invalid_arg "Nx_metal.bound_schur: epoch"
  in
  if not (allowance > 0. && allowance <= 1.) then
    invalid_arg "Nx_metal.bound_schur: allowance";
  let l = Atomic.get limits in
  Atomic.set limits
    {
      l with
      schur =
        { ms_sweeps = sweeps; ms_shifts = shifts; epoch; window; allowance };
    };
  Plan.renew ()

(* Formats *)

(* A routine's arithmetic: whether it is complex, its element's bytes and the
   floats of one. *)
type fmt = { cx : bool; t : int; parts : int }

let fmt_of_dtype = function
  | D.Any D.Float32 -> Some { cx = false; t = 4; parts = 1 }
  | D.Any D.Complex64 -> Some { cx = true; t = 8; parts = 2 }
  | D.Any _ -> None

let fmt_of (x : O.operand) = fmt_of_dtype x.dtype
let dtype f = if f.cx then D.Any D.Complex64 else D.Any D.Float32
let pick f (f32, c64) = if f.cx then c64 else f32

(* Calls *)

(* A call under construction: its builder, format, limits, and the GPU it is
   for. *)
type call = { b : Plan.builder; f : fmt; lim : limits; gpu : Plan.gpu }

(* Raised while planning a call one of whose units alone passes the budget, or
   one of whose kernels Metal grants fewer threads than its group: the call
   declines. *)
exception Decline = Factor.Decline

(* A place: a slot and a byte in it. *)
type place = int * int

let of_array c (x : O.operand) =
  let (D.Any dt) = x.dtype in
  (Plan.slot c.b x.buffer, L.offset x.layout * D.bytes dt 1)

let batch_of (x : O.operand) =
  let l = x.layout in
  let n = ref 1 in
  for i = 0 to L.rank l - 3 do
    n := !n * L.dim l i
  done;
  !n

let dims (x : O.operand) =
  let l = x.layout in
  let r = L.rank l in
  (L.dim l (r - 2), L.dim l (r - 1))

let ws c bytes = (Plan.workspace c.b, Plan.take c.b bytes)
let plus ((s, at) : place) n = (s, at + n)

(* A launch's words and refs. *)
type words = { w : Bytes.t; mutable refs : Plan.ref list }

let words k = { w = Plan.words k; refs = [] }
let set l i v = Plan.set l.w i v

let address l i (slot, at) ~write =
  set l i at;
  l.refs <- { Plan.word = i; slot; write } :: l.refs

let copy_words l = { w = Bytes.copy l.w; refs = l.refs }

(* Estimates *)

(* The links of a dependent division or square root, a group's meeting, a Givens
   rotation computed, and a reduction over a group by its fixed tree of eight
   levels: estimates (nx_metal.mli, Time). *)
let div_links = 16
let barrier_links = 4
let givens_links = 30
let tree_links = 8 * (barrier_links + 1)

(* The links of a loop's step over device memory whose reads are in flight
   together, a quarter of a dependent read: td_step's and larft's, measured on
   the M1 Max. *)
let overlapped_links = Plan.read_links / 4

(* The operations of a multiply-add of the format: four at complex64. *)
let mac f = if f.cx then 4 else 1
let cost ~bytes ~ops ~chain = { Plan.bytes; lone = 0; lones = 0; ops; chain }

(* The counts of [g] groups of [threads] that each touch [bytes] and run [chain]
   links a thread. *)
let busy ~threads ~bytes ~chain g =
  cost ~bytes:(g * bytes) ~ops:(g * threads * chain) ~chain

(* The groups of [k] a core holds of [shared] bytes. A kernel Metal grants fewer
   threads than its group declines the call. *)
let resident c k shared =
  if Plan.granted c.gpu k [||] < K.threads k then raise Decline;
  Plan.resident ~gpu:c.gpu k ~shared

(* The most of [n] that [fits], or the call declines. *)
let most ~fits n =
  match Plan.most ~fits n with Some m -> m | None -> raise Decline

let fits c k ~shared ~groups cost =
  Plan.seconds ~gpu:c.gpu ~threads:(K.threads k) ~groups:(groups, 1, 1)
    ~resident:(resident c k shared) cost
  <= Plan.allowed ()

(* Launches *)

(* The launches of [k] over units [0, count), [per] units a group, [l]'s words
   with each launch's units in words [first] and [last], and as many groups a
   launch as keep its estimate within the budget, [cost g] the counts of [g]
   groups. *)
let steps c k l ~first ~last ~count ~per ?(shared = 0) cost =
  if count > 0 then begin
    let resident = resident c k shared in
    let groups = cdiv count per in
    let fits g = fits c k ~shared ~groups:g (cost g) in
    let most = Int.min (most ~fits groups) Plan.most_groups in
    let refs = Array.of_list (List.rev l.refs) in
    let g0 = ref 0 in
    while !g0 < groups do
      let g = Int.min most (groups - !g0) in
      let w = copy_words l in
      set w first (!g0 * per);
      set w last (Int.min count ((!g0 + g) * per));
      Plan.launch c.b k ~groups:(g, 1, 1) ~shared ~resident ~cost:(cost g) w.w
        refs;
      g0 := !g0 + g
    done
  end

(* The links of a unit of [count] that runs [links] and [divides] divisions of
   its index by the host's divisor words (sp_common.h's [split]): device.h's
   divide below 2^32 units, within [links], and a 64-bit division of 1024 links
   past them, as loop.ml weighs it. *)
let divided ~count ~divides links =
  if count lsr 32 = 0 then links else links + (divides * 1024)

(* A step of a thread a unit over [count] units, each touching [bytes] and
   running [links] links after a dependent read. *)
let elementwise c k l ~first ~last ~count ~bytes ~links =
  let per = K.threads k in
  steps c k l ~first ~last ~count ~per (fun g ->
      cost
        ~bytes:((g * per * bytes) + (2 * Plan.line))
        ~ops:(g * per * links)
        ~chain:(Plan.read_links + links))

(* A resumed step: [total] steps of each of [count] units, [per] a group, each
   step at most [step] links, as launches of R steps, in word [q]: R the most
   that keep a wave of groups within the budget, at most the limit's steps. Word
   [start], where given, is 1 in the first round of launches alone. Every launch
   runs R steps of each unfinished unit and saves its state, so the launches
   finish every unit whatever its values. [cost g chain] counts [g] groups whose
   threads run [chain] links. *)
let resumed c k l ~first ~last ~count ~per ~shared ~q ?start ~step ~total cost =
  let wave =
    Int.min (cdiv count per) (resident c k shared * Plan.cores c.gpu)
  in
  let fits r = fits c k ~shared ~groups:wave (cost wave (r * step)) in
  let r = Int.min (most ~fits total) c.lim.steps in
  for round = 1 to cdiv total r do
    let l = copy_words l in
    set l q r;
    Option.iter (fun i -> set l i (Bool.to_int (round = 1))) start;
    steps c k l ~first ~last ~count ~per ~shared (fun g -> cost g (r * step))
  done

(* Jacobi *)

(* A Jacobi group's meeting word and its matrices' slots: 16 bytes, then 20 a
   matrix, rounded up to 16. *)
let jacobi_head per = 16 + r16 (20 * per)
let eigh_per n = Int.max 1 (K.sp_threads / (n * n))

let eigh_shared f n =
  let per = eigh_per n in
  jacobi_head per
  + (per * ((2 * n * n) + (2 * n)) * f.t)
  + (((2 * per * n) + (per * n land 1)) * 4)

let svd_span ~mm ~k = (mm * k) + (k * k) + (mm * mm) + (2 * k) + mm

let svd_shared f ~per ~mm ~k =
  jacobi_head per
  + (per * svd_span ~mm ~k * f.t)
  + (per * 2 * k * 4)
  + (per * (k + mm) * 4)

(* svd's matrices a group: as many as its threads take that a group's memory
   holds. *)
let svd_per f m n =
  let mm = Int.max m n and k = Int.min m n in
  let per = ref (Int.max 1 (K.sp_threads / (m * n))) in
  while !per > 1 && svd_shared f ~per:!per ~mm ~k > Plan.group_memory do
    decr per
  done;
  !per

(* The links of a group's Jacobi on its [per] matrices at the limit of sweeps:
   [np - 1] rounds a sweep, each a rotation computed, its updates of [elements]
   spread over a matrix's threads, and the meetings. *)
let jacobi_chain c ~per ~np ~elements ~extra =
  let gs = K.sp_threads / per in
  let round =
    givens_links + tree_links + (4 * barrier_links)
    + (cdiv elements gs * 2 * mac c.f)
  in
  (c.lim.sweeps * (np - 1) * round) + extra

let eigh_jacobi c ~a ~w ~v ~nb ~n =
  let k = pick c.f K.(Sp_eigh_jacobi_f32, Sp_eigh_jacobi_c64) in
  let l = words k in
  let per = eigh_per n in
  address l K.sp_eigh_jacobi_a a ~write:false;
  address l K.sp_eigh_jacobi_w w ~write:true;
  Option.iter (fun v -> address l K.sp_eigh_jacobi_v v ~write:true) v;
  set l K.sp_eigh_jacobi_nb nb;
  set l K.sp_eigh_jacobi_n n;
  set l K.sp_eigh_jacobi_per per;
  set l K.sp_eigh_jacobi_sweeps c.lim.sweeps;
  (* A round updates a's rows and columns and v's columns of its pairs: 3 n²
     elements; loading and storing a matrix, 3 n² more. *)
  let gs = K.sp_threads / per in
  let chain =
    jacobi_chain c ~per
      ~np:(n + (n land 1))
      ~elements:(3 * n * n)
      ~extra:((cdiv (3 * n * n) gs * 4) + (2 * Plan.read_links))
  in
  let bytes = per * ((n * n * c.f.t * 2) + (n * 4)) in
  let shared = eigh_shared c.f n in
  steps c k l ~first:K.sp_eigh_jacobi_first ~last:K.sp_eigh_jacobi_count
    ~count:(cdiv nb per) ~per:1 ~shared
    (busy ~threads:K.sp_threads ~bytes ~chain)

let svd_jacobi c ~a ~s ~vectors ~nb ~m ~n ~uc ~vr =
  let k = pick c.f K.(Sp_svd_jacobi_f32, Sp_svd_jacobi_c64) in
  let l = words k in
  let mm = Int.max m n and kk = Int.min m n in
  let per = svd_per c.f m n in
  let span = svd_span ~mm ~k:kk in
  address l K.sp_svd_jacobi_a a ~write:false;
  address l K.sp_svd_jacobi_s s ~write:true;
  Option.iter
    (fun (u, vh) ->
      address l K.sp_svd_jacobi_u u ~write:true;
      address l K.sp_svd_jacobi_vh vh ~write:true)
    vectors;
  set l K.sp_svd_jacobi_nb nb;
  set l K.sp_svd_jacobi_m m;
  set l K.sp_svd_jacobi_n n;
  set l K.sp_svd_jacobi_uc uc;
  set l K.sp_svd_jacobi_vr vr;
  set l K.sp_svd_jacobi_per per;
  set l K.sp_svd_jacobi_span span;
  set l K.sp_svd_jacobi_sweeps c.lim.sweeps;
  (* A round: each pair's three sums over M rows, its rotation of g's and v's
     columns; u formed and the factors stored, M² and K² more. *)
  let gs = K.sp_threads / per in
  let chain =
    jacobi_chain c ~per
      ~np:(kk + (kk land 1))
      ~elements:(kk * ((5 * mm) + (2 * kk)) / 2)
      ~extra:
        ((cdiv ((mm * mm * kk) + (3 * span)) gs * 2 * mac c.f)
        + (2 * Plan.read_links))
  in
  let bytes = per * ((m * n) + (m * uc) + (vr * n) + kk) * c.f.t in
  let shared = svd_shared c.f ~per ~mm ~k:kk in
  steps c k l ~first:K.sp_svd_jacobi_first ~last:K.sp_svd_jacobi_count
    ~count:(cdiv nb per) ~per:1 ~shared
    (busy ~threads:K.sp_threads ~bytes ~chain)

(* The identity's first [r] rows and [cols] columns into [nb] matrices at
   [x]. *)
let eye c x ~nb ~r ~cols =
  let k = K.Sp_eye in
  let w = words k in
  address w K.sp_eye_x x ~write:true;
  set w K.sp_eye_r r;
  set w K.sp_eye_c cols;
  set w K.sp_eye_parts c.f.parts;
  let count = nb * r * cols in
  elementwise c k w ~first:K.sp_eye_first ~last:K.sp_eye_count ~count
    ~bytes:c.f.t
    ~links:(divided ~count ~divides:2 8)

(* Bisection *)

(* The links of a step of a Sturm count: a division and the pivot's tests, each
   on the last. *)
let sturm_links = div_links + 4

(* Eigenvalues [i0, i0 + cnt) of each of [nb] tridiagonals of order [n],
   diagonal [d] and subdiagonal [e] [stride] floats a matrix, into [w], [cnt] a
   matrix: Gershgorin's bounds, a thread a matrix, then the bisection, a thread
   an eigenvalue, whose steps are each halving's test and Sturm rows,
   resumed. *)
let tri_bisect c ~d ~e ~stride ~w ~nb ~n ~i0 ~cnt =
  let bd = ws c (nb * K.sp_bounds * 4) in
  let st = ws c (nb * cnt * K.sp_bisect * 4) in
  (let k = K.Sp_tri_bounds in
   let l = words k in
   address l K.sp_tri_bounds_d d ~write:false;
   address l K.sp_tri_bounds_e e ~write:false;
   address l K.sp_tri_bounds_bd bd ~write:true;
   set l K.sp_tri_bounds_stride stride;
   set l K.sp_tri_bounds_n n;
   elementwise c k l ~first:K.sp_tri_bounds_first ~last:K.sp_tri_bounds_count
     ~count:nb
     ~bytes:((2 * n * 4) + (K.sp_bounds * 4))
     ~links:(n * 8));
  let k = K.Sp_tri_bisect in
  let l = words k in
  address l K.sp_tri_bisect_d d ~write:false;
  address l K.sp_tri_bisect_e e ~write:false;
  address l K.sp_tri_bisect_bd bd ~write:false;
  address l K.sp_tri_bisect_st st ~write:true;
  address l K.sp_tri_bisect_w w ~write:true;
  set l K.sp_tri_bisect_stride stride;
  set l K.sp_tri_bisect_n n;
  set l K.sp_tri_bisect_i0 i0;
  set l K.sp_tri_bisect_cnt cnt;
  let threads = K.threads k in
  (* A launch reads a value's bounds and state, and its threads share their
     matrix's rows. *)
  let state = K.sp_bisect * 4 in
  resumed c k l ~first:K.sp_tri_bisect_first ~last:K.sp_tri_bisect_count
    ~count:(nb * cnt) ~per:threads ~shared:0 ~q:K.sp_tri_bisect_q
    ~start:K.sp_tri_bisect_start ~step:sturm_links
    ~total:((K.sp_halvings * (n + 1)) + 1)
    (fun g chain ->
      cost
        ~bytes:((g * threads * 2 * state) + (g * 2 * 2 * n * 4))
        ~ops:(g * threads * chain)
        ~chain:(chain + (2 * Plan.read_links)))

(* eigh past Jacobi *)

(* The tridiagonal reduction's workspace a matrix (sp_tridiag.h): A, n²
   elements, W and Vc, n x NB each, T and G, NB² each, and τ, n, of the format's
   elements; d and e, n floats each; the flag and exponent and the stage's two
   scan words. *)
let td_per f n =
  let nb = K.sp_tnb in
  r256 ((((n * n) + (2 * n * nb) + (2 * nb * nb) + n) * f.t) + (2 * n * 4) + 16)

(* Divide and conquer's workspace a matrix (sp_stedc.h): Q, Qt and S, n² floats
   each, ten arrays of n floats, five of n ints, two words and each root's
   secular state. *)
let dc_per n =
  r256
    ((((3 * n * n) + (10 * n)) * 4)
    + (((5 * n) + 2) * 4)
    + (n * K.sp_secular * 4))

(* What divide and conquer leaves in the workspace of matrix 0 at [dw]
   (sp_stedc.h's dc_of): the eigenvectors, a column each, their values, and its
   failure flag, then its exponent. *)
let dc_results dw ~n =
  let nn = n * n in
  (dw, plus dw (3 * nn * 4), plus dw (((3 * nn) + (15 * n)) * 4))

(* The real format divide and conquer computes in. *)
let real = { cx = false; t = 4; parts = 1 }

(* A matrix of a product: [nb] of them, the first at element [off] of [on], each
   [s] elements apart; [on] the workspace from a byte, or a call's operand. *)
type on = Work of int | Operand of int
type operand = { on : on; off : int; s : int }

let matrix x dt l =
  match x.on with
  | Work at -> Contract.work ~at dt l
  | Operand k -> Contract.operand k dt l

(* [y <- op(a) op(m)], or [y <- y − op(a) op(m)] where [init], over the [nb]
   matrices: rows x cols outputs of [k] terms, each operand row-major of its
   leading dimension where its op is 0, transposed where 1, and conjugated too
   where 2. Under [init_first] a product of one range of terms sums into [y]
   from its elements on, in no plane of its own. *)
let gemm ?(init_first = false) c ~nb ~y ~a ~m ~rows ~cols ~k ~lda ~ldb ~ldc ~opa
    ~opb ~init =
  if rows > 0 && cols > 0 && k > 0 then begin
    let dt = dtype c.f in
    let view x ~rs ~cs ~r ~cl =
      let l =
        L.v ~offset:x.off
          ~strides:(Iarray.of_array [| x.s; rs; cs |])
          (Iarray.of_array [| nb; r; cl |])
      in
      matrix x dt l
    in
    let op o x ~ld ~r ~cl =
      if o = 0 then view x ~rs:ld ~cs:1 ~r ~cl else view x ~rs:1 ~cs:ld ~r ~cl
    in
    let k' = if c.f.cx then 2 * k else k in
    let o =
      {
        Contract.plain with
        init_first;
        neg = init;
        conj_a = opa = 2;
        conj_b = opb = 2;
        ranges = Some (Contract.ranges ~rows ~cols ~k:k');
      }
    in
    Contract.product c.b o ~acc:dt ~init
      ~y:(view y ~rs:ldc ~cs:1 ~r:rows ~cl:cols)
      (op opa a ~ld:lda ~r:rows ~cl:k)
      (op opb m ~ld:ldb ~r:k ~cl:cols)
  end

(* A step of a group a matrix of the [nb] matrices, each running [chain] links
   and touching [bytes]. *)
let each c k l ~first ~last ~nb ~shared ~chain ~bytes =
  steps c k l ~first ~last ~count:nb ~per:1 ~shared
    (busy ~threads:(K.threads k) ~bytes ~chain)

(* The tridiagonal reduction (blocked xHETRD, lower) of the [nb] n x n matrices
   at [a] into the workspace from [tw], [tp] bytes a matrix: each panel's
   columns by td_step and td_hemv, its trailing update as two products, then T's
   diagonal into d. *)
let tridiagonal c ~a ~tw ~tp ~nb ~n =
  let f = c.f and t = c.f.t and nn = n * n and tnb = K.sp_tnb in
  let threads = K.sp_threads in
  (let k = K.Sp_td_stage in
   let l = words k in
   address l K.sp_td_stage_src a ~write:false;
   address l K.sp_td_stage_ws tw ~write:true;
   set l K.sp_td_stage_n n;
   set l K.sp_td_stage_parts f.parts;
   set l K.sp_td_stage_per tp;
   set l K.sp_td_stage_dn (Plan.divisor n);
   let phase p ~units =
     let l = copy_words l in
     set l K.sp_td_stage_phase p;
     set l K.sp_td_stage_du (Plan.divisor units);
     l
   in
   let first = K.sp_td_stage_first and last = K.sp_td_stage_count in
   (* A matrix's scan words cleared; a row's scan of its elements; an element
      staged. *)
   elementwise c k (phase 0 ~units:1) ~first ~last ~count:nb ~bytes:8 ~links:2;
   elementwise c k (phase 1 ~units:n) ~first ~last ~count:(nb * n) ~bytes:(n * t)
     ~links:(divided ~count:(nb * n) ~divides:1 (n * 8));
   elementwise c k (phase 2 ~units:nn) ~first ~last ~count:(nb * nn)
     ~bytes:(2 * t)
     ~links:(divided ~count:(nb * nn) ~divides:2 8));
  let st = tp / t in
  let work = Work (snd tw) in
  let j0 = ref 0 in
  while !j0 < n do
    let nbk = Int.min tnb (n - !j0) in
    for i = 0 to nbk do
      (let k = pick f K.(Sp_td_step_f32, Sp_td_step_c64) in
       let l = words k in
       address l K.sp_td_step_ws tw ~write:true;
       set l K.sp_td_step_n n;
       set l K.sp_td_step_j0 !j0;
       set l K.sp_td_step_nbk nbk;
       set l K.sp_td_step_i i;
       set l K.sp_td_step_per tp;
       (* W's column p = i - 1 finished, then column i's update by the panel's i
          reflectors and its reflector. Each step over a reflector is two
          multiply-adds and overlapped reads. W's column takes a SIMD-group's
          sums over every 32nd row, a reflector a SIMD-group, then each thread's
          rows corrected by p reflectors; the column, each thread's rows updated
          by i. Each part passes over its rows at four dependent reads a row. *)
       let len = n - !j0 and p = Int.max 0 (i - 1) in
       let step = (2 * mac f) + overlapped_links in
       let passes = 4 * Plan.read_links in
       let rows = cdiv len threads in
       let w =
         if i = 0 then 0
         else
           (cdiv p (threads / 32) * cdiv len 32 * step)
           + (rows * ((p * step) + passes))
       in
       let column = if i = nbk then 0 else rows * ((i * step) + passes) in
       let trees = (6 * tree_links) + (3 * div_links) + (8 * barrier_links) in
       each c k l ~first:K.sp_td_step_first ~last:K.sp_td_step_count ~nb
         ~shared:K.sp_td_lds
         ~chain:(w + column + trees)
         ~bytes:(4 * len * tnb * t));
      let col = !j0 + i in
      if i < nbk && col < n - 1 then begin
        let k = K.Sp_td_hemv in
        let l = words k in
        address l K.sp_td_hemv_ws tw ~write:true;
        set l K.sp_td_hemv_n n;
        set l K.sp_td_hemv_c col;
        set l K.sp_td_hemv_i i;
        set l K.sp_td_hemv_parts f.parts;
        set l K.sp_td_hemv_per tp;
        (* A SIMD-group a row: its sum over the row's elements, a lane every
           32nd, then the lanes' tree. *)
        let rows = n - col - 1 in
        steps c k l ~first:K.sp_td_hemv_first ~last:K.sp_td_hemv_count
          ~count:(nb * cdiv rows 8)
          ~per:1 ~shared:0
          (busy ~threads
             ~bytes:(8 * rows * t)
             ~chain:((cdiv rows 32 * 2 * mac f) + 5 + Plan.read_links))
      end
    done;
    let r0 = !j0 + nbk in
    let mt = n - r0 in
    (* A22 −= V Wᴴ + W Vᴴ, through row-major views of the column-major
       matrices. *)
    let at off = { on = work; off; s = st } in
    let a22 = at (r0 + (r0 * n)) and wv = at (nn + r0) in
    let vv = at (r0 + (!j0 * n)) in
    gemm c ~nb ~y:a22 ~a:wv ~m:vv ~rows:mt ~cols:mt ~k:nbk ~lda:n ~ldb:n ~ldc:n
      ~opa:2 ~opb:0 ~init:true;
    gemm c ~nb ~y:a22 ~a:vv ~m:wv ~rows:mt ~cols:mt ~k:nbk ~lda:n ~ldb:n ~ldc:n
      ~opa:2 ~opb:0 ~init:true;
    j0 := !j0 + tnb
  done;
  let k = K.Sp_td_diag in
  let l = words k in
  address l K.sp_td_diag_ws tw ~write:true;
  set l K.sp_td_diag_n n;
  set l K.sp_td_diag_parts f.parts;
  set l K.sp_td_diag_per tp;
  elementwise c k l ~first:K.sp_td_diag_first ~last:K.sp_td_diag_count
    ~count:(nb * n) ~bytes:(2 * t) ~links:4

(* w and v from [d], [ds] floats a matrix, and Z: td_out, a thread an element of
   v. *)
let td_out c ~tw ~tp ~d ~ds ~dcx ~z ~w ~v ~nb ~n =
  let k = K.Sp_td_out in
  let l = words k in
  address l K.sp_td_out_ws tw ~write:false;
  address l K.sp_td_out_d d ~write:false;
  Option.iter
    (fun (x, es) ->
      address l K.sp_td_out_dcx x ~write:false;
      set l K.sp_td_out_es es)
    dcx;
  Option.iter (fun z -> address l K.sp_td_out_z z ~write:false) z;
  address l K.sp_td_out_w w ~write:true;
  Option.iter (fun v -> address l K.sp_td_out_v v ~write:true) v;
  set l K.sp_td_out_ds ds;
  set l K.sp_td_out_n n;
  set l K.sp_td_out_parts c.f.parts;
  set l K.sp_td_out_per tp;
  elementwise c k l ~first:K.sp_td_out_first ~last:K.sp_td_out_count
    ~count:(nb * n * n)
    ~bytes:(3 * c.f.t) ~links:8

(* Divide and conquer (xSTEDC) on the [nb] tridiagonals at [dsrc] and [esrc],
   [dstride] floats a matrix, into the workspace from [dw], [dp] bytes a matrix:
   the leaves torn and solved by Jacobi, then the merges level by level. *)
let divide c ~dw ~dp ~dsrc ~esrc ~dstride ~nb ~n =
  let leaf = K.sp_leaf and threads = K.sp_threads in
  let nn = n * n in
  let nl = cdiv n leaf in
  let last = n - ((nl - 1) * leaf) in
  let nfull = nb * (nl - 1) in
  let lf =
    ws c
      ((((nfull * leaf * leaf) + (nb * last * last)) * 4 * 2)
      + (((nfull * leaf) + (nb * last)) * 4))
  in
  let lt = plus lf (nfull * leaf * leaf * 4) in
  let vf = plus lt (nb * last * last * 4) in
  let vt = plus vf (nfull * leaf * leaf * 4) in
  let wf = plus vt (nb * last * last * 4) in
  let wt = plus wf (nfull * leaf * 4) in
  (let k = K.Sp_dc_leaves in
   let l = words k in
   address l K.sp_dc_leaves_ws dw ~write:true;
   address l K.sp_dc_leaves_d dsrc ~write:false;
   address l K.sp_dc_leaves_e esrc ~write:false;
   address l K.sp_dc_leaves_full lf ~write:true;
   address l K.sp_dc_leaves_tail lt ~write:true;
   set l K.sp_dc_leaves_stride dstride;
   set l K.sp_dc_leaves_n n;
   set l K.sp_dc_leaves_per dp;
   (* Thread 0's scan for the largest magnitude, then the leaves' n LEAF
      elements spread over the group. *)
   each c k l ~first:K.sp_dc_leaves_first ~last:K.sp_dc_leaves_count ~nb
     ~shared:K.sp_dc_lds
     ~chain:((n * 8) + (cdiv (n * leaf) threads * 8) + (3 * barrier_links))
     ~bytes:(4 * n * leaf * 4));
  let rc = { c with f = real } in
  eigh_jacobi rc ~a:lf ~w:wf ~v:(Some vf) ~nb:nfull ~n:leaf;
  eigh_jacobi rc ~a:lt ~w:wt ~v:(Some vt) ~nb ~n:last;
  (let k = K.Sp_dc_scatter in
   let l = words k in
   address l K.sp_dc_scatter_ws dw ~write:true;
   address l K.sp_dc_scatter_wf wf ~write:false;
   address l K.sp_dc_scatter_vf vf ~write:false;
   address l K.sp_dc_scatter_wt wt ~write:false;
   address l K.sp_dc_scatter_vt vt ~write:false;
   set l K.sp_dc_scatter_n n;
   set l K.sp_dc_scatter_per dp;
   elementwise c k l ~first:K.sp_dc_scatter_first ~last:K.sp_dc_scatter_count
     ~count:(nb * nn) ~bytes:12 ~links:8);
  let lev = ref 1 in
  while leaf lsl (!lev - 1) < n do
    let span = leaf lsl !lev in
    let big = Int.min span n in
    let merges = nb * cdiv n span in
    let merge ?(units = 1) ?(rows = 1) k =
      let l = words k in
      address l K.sp_merge_ws dw ~write:true;
      set l K.sp_merge_n n;
      set l K.sp_merge_lev !lev;
      set l K.sp_merge_per dp;
      set l K.sp_merge_du (Plan.divisor units);
      set l K.sp_merge_dr (Plan.divisor rows);
      l
    in
    (* The merges a matrix, and a merge's elements' units: n columns of [big]
       rows. *)
    let per_matrix = cdiv n span and elements = n * big in
    let first = K.sp_merge_first and last = K.sp_merge_count in
    (* Deflation: a merge's z, merged order and tol, passes over its N values;
       its decisions, a value a step; a row's rotations, at most N; a set-aside
       value's rank among at most N; a set-aside column's element. *)
    elementwise c K.Sp_dc_prepare
      (merge ~units:per_matrix K.Sp_dc_prepare)
      ~first ~last ~count:merges
      ~bytes:(5 * big * 4)
      ~links:(divided ~count:merges ~divides:1 (24 * big));
    (let k = K.Sp_dc_deflate in
     let l = words k in
     address l K.sp_dc_deflate_ws dw ~write:true;
     set l K.sp_dc_deflate_n n;
     set l K.sp_dc_deflate_lev !lev;
     set l K.sp_dc_deflate_per dp;
     set l K.sp_dc_deflate_du (Plan.divisor per_matrix);
     let per = K.threads k and state = K.sp_secular * 4 in
     resumed c k l ~first:K.sp_dc_deflate_first ~last:K.sp_dc_deflate_count
       ~count:merges ~per ~shared:0 ~q:K.sp_dc_deflate_q ~step:60
       ~total:(big + 1) (fun g chain ->
         cost
           ~bytes:
             ((g * per * ((chain / 60 * 24) + (2 * state))) + (2 * Plan.line))
           ~ops:(g * per * chain)
           ~chain:(chain + (2 * Plan.read_links))));
    elementwise c K.Sp_dc_rotate (merge K.Sp_dc_rotate) ~first ~last
      ~count:(nb * n)
      ~bytes:(4 * big * 4)
      ~links:(big * 8);
    elementwise c K.Sp_dc_rank (merge K.Sp_dc_rank) ~first ~last ~count:(nb * n)
      ~bytes:(big * 4) ~links:(big * 4);
    elementwise c K.Sp_dc_gather
      (merge ~units:elements ~rows:big K.Sp_dc_gather)
      ~first ~last ~count:(nb * elements) ~bytes:8
      ~links:(divided ~count:(nb * elements) ~divides:2 4);
    for phase = 0 to 2 do
      let k = K.Sp_dc_secular in
      let l = words k in
      address l K.sp_dc_secular_ws dw ~write:true;
      set l K.sp_dc_secular_n n;
      set l K.sp_dc_secular_lev !lev;
      set l K.sp_dc_secular_phase phase;
      set l K.sp_dc_secular_steps c.lim.secular;
      set l K.sp_dc_secular_per dp;
      let first = K.sp_dc_secular_first and last = K.sp_dc_secular_count in
      if phase = 0 then begin
        (* A root's start and each of its secular steps: a sum or two over the
           merge's values, and its state read and saved. *)
        let per = K.threads k and state = K.sp_secular * 4 in
        resumed c k l ~first ~last ~count:(nb * n) ~per ~shared:0
          ~q:K.sp_dc_secular_q ~start:K.sp_dc_secular_start ~step:(big * 20)
          ~total:(c.lim.secular + 1) (fun g chain ->
            cost
              ~bytes:
                ((g * per * ((chain / 20 * 8) + (2 * state))) + (2 * Plan.line))
              ~ops:(g * per * chain)
              ~chain:(chain + (2 * Plan.read_links)))
      end
      else
        (* A root's weight and vector, a pass or two over the values. *)
        elementwise c k l ~first ~last ~count:(nb * n)
          ~bytes:(2 * big * 4)
          ~links:(big * (div_links + 4))
    done;
    (* Tiles of 64 x 64 of Q's rows by the roots, along the grid's x and y, a
       merge along z: a tile's 16 x 16 threads each 16 products a term. A launch
       takes whole merges where one fits, else a merge's rows of tiles, else its
       tiles of a row. *)
    (let k = K.Sp_dc_product in
     let l = merge k in
     let tiles = cdiv big 64 in
     let refs = Array.of_list (List.rev l.refs) in
     let shared = K.sp_dc_product_lds in
     let resident = resident c k shared in
     let cost groups =
       busy ~threads
         ~bytes:(2 * 64 * big * 4)
         ~chain:((big * 16 * 2) + (cdiv big 16 * 2 * barrier_links))
         groups
     in
     let fits (x, y, z) =
       Plan.seconds ~gpu:c.gpu ~threads ~groups:(x, y, z) ~resident
         (cost (x * y * z))
       <= Plan.allowed ()
     in
     let launch ~tx ~ty ~z (x, y, g) =
       let w = copy_words l in
       set w K.sp_merge_tx tx;
       set w K.sp_merge_ty ty;
       set w K.sp_merge_first z;
       set w K.sp_merge_count (z + g);
       Plan.launch c.b k ~groups:(x, y, g) ~shared ~resident
         ~cost:(cost (x * y * g))
         w.w refs
     in
     if fits (tiles, tiles, 1) then begin
       let most = most ~fits:(fun g -> fits (tiles, tiles, g)) merges in
       let z = ref 0 in
       while !z < merges do
         let g = Int.min most (merges - !z) in
         launch ~tx:0 ~ty:0 ~z:!z (tiles, tiles, g);
         z := !z + g
       done
     end
     else begin
       let xs, ys =
         match Plan.most ~fits:(fun y -> fits (tiles, y, 1)) tiles with
         | Some ys -> (tiles, ys)
         | None -> (most ~fits:(fun x -> fits (x, 1, 1)) tiles, 1)
       in
       for z = 0 to merges - 1 do
         for by = 0 to cdiv tiles ys - 1 do
           for bx = 0 to cdiv tiles xs - 1 do
             let tx = bx * xs and ty = by * ys in
             launch ~tx ~ty ~z
               (Int.min xs (tiles - tx), Int.min ys (tiles - ty), 1)
           done
         done
       done
     end);
    (* A merge's order of its N values; an element of Q placed. *)
    elementwise c K.Sp_dc_sort
      (merge ~units:per_matrix K.Sp_dc_sort)
      ~first ~last ~count:merges
      ~bytes:(5 * big * 4)
      ~links:(divided ~count:merges ~divides:1 (big * 12));
    elementwise c K.Sp_dc_place
      (merge ~units:elements ~rows:big K.Sp_dc_place)
      ~first ~last ~count:(nb * elements) ~bytes:12
      ~links:(divided ~count:(nb * elements) ~divides:2 (4 + Plan.read_links));
    incr lev
  done

(* v = Q Z, the reduction's panels' block reflectors applied to Z, the last
   panel first (xUNMTR's xLARFB). *)
let back c ~tw ~tp ~z ~nb ~n =
  let f = c.f and t = c.f.t and nn = n * n and tnb = K.sp_tnb in
  let st = tp / t and base = snd tw and zb = snd z in
  let w2 = ws c (nb * tnb * n * t) in
  let vco = nn + (n * tnb) in
  let tto = vco + (n * tnb) in
  let go = tto + (tnb * tnb) in
  let work = Work base and zw = Work zb and w2w = Work (snd w2) in
  let at off = { on = work; off; s = st } in
  let j0 = ref ((n - 1) / tnb * tnb) in
  while !j0 >= 0 do
    let nbk = Int.min tnb (n - !j0) and m = n - !j0 - 1 in
    if m > 0 then begin
      (let k = K.Sp_td_vcopy in
       let l = words k in
       address l K.sp_td_vcopy_ws tw ~write:true;
       set l K.sp_td_vcopy_n n;
       set l K.sp_td_vcopy_j0 !j0;
       set l K.sp_td_vcopy_nbk nbk;
       set l K.sp_td_vcopy_parts f.parts;
       set l K.sp_td_vcopy_per tp;
       elementwise c k l ~first:K.sp_td_vcopy_first ~last:K.sp_td_vcopy_count
         ~count:(nb * m * nbk)
         ~bytes:(2 * t) ~links:4);
      let vc = at vco and tm = at tto and g = at go in
      gemm c ~nb ~y:g ~a:vc ~m:vc ~rows:nbk ~cols:nbk ~k:m ~lda:nbk ~ldb:nbk
        ~ldc:nbk ~opa:2 ~opb:0 ~init:false;
      (let k = K.Sp_larft in
       let l = words k in
       address l K.sp_larft_tm (plus tw (tto * t)) ~write:true;
       address l K.sp_larft_g (plus tw (go * t)) ~write:false;
       address l K.sp_larft_tau
         (plus tw ((go + (tnb * tnb) + !j0) * t))
         ~write:false;
       set l K.sp_larft_nbk nbk;
       set l K.sp_larft_parts f.parts;
       set l K.sp_larft_ldt tnb;
       set l K.sp_larft_tper tp;
       set l K.sp_larft_gper tp;
       set l K.sp_larft_tauper tp;
       (* Column i's thread 0 sums i products, each a multiply-add and
          overlapped reads, then the group meets twice. *)
       each c k l ~first:K.sp_larft_first ~last:K.sp_larft_count ~nb ~shared:0
         ~chain:
           ((nbk * (nbk - 1) / 2 * (mac f + overlapped_links))
           + (nbk * 2 * barrier_links))
         ~bytes:(3 * tnb * tnb * t));
      let wv = at nn and zs = { on = zw; off = !j0 + 1; s = nn } in
      let w2 = { on = w2w; off = 0; s = tnb * n } in
      gemm c ~nb ~y:wv ~a:vc ~m:zs ~rows:nbk ~cols:n ~k:m ~lda:nbk ~ldb:n ~ldc:n
        ~opa:2 ~opb:1 ~init:false;
      gemm c ~nb ~y:w2 ~a:tm ~m:wv ~rows:nbk ~cols:n ~k:nbk ~lda:tnb ~ldb:n
        ~ldc:n ~opa:0 ~opb:0 ~init:false;
      gemm c ~nb ~y:zs ~a:w2 ~m:vc ~rows:n ~cols:m ~k:nbk ~lda:n ~ldb:nbk ~ldc:n
        ~opa:1 ~opb:1 ~init:true
    end;
    j0 := !j0 - tnb
  done

(* w and, where given, v of the [nb] n x n Hermitian matrices at [a], past
   Jacobi's order: the tridiagonal reduction, then for w alone bisection on T,
   else divide and conquer and the back-transformation. *)
let eigh_large c ~a ~w ~v ~nb ~n =
  let tp = td_per c.f n in
  let tw = ws c (nb * tp) in
  tridiagonal c ~a ~tw ~tp ~nb ~n;
  let nn = n * n and tnb = K.sp_tnb in
  let dstride = tp / 4 in
  let dsrc = plus tw ((nn + (2 * n * tnb) + (2 * tnb * tnb) + n) * c.f.t) in
  let esrc = plus dsrc (n * 4) in
  match v with
  | None ->
      let wt = ws c (nb * n * 4) in
      tri_bisect c ~d:dsrc ~e:esrc ~stride:dstride ~w:wt ~nb ~n ~i0:0 ~cnt:n;
      td_out c ~tw ~tp ~d:wt ~ds:n ~dcx:None ~z:None ~w ~v:None ~nb ~n
  | Some v ->
      let dp = dc_per n in
      let dw = ws c (nb * dp) in
      divide c ~dw ~dp ~dsrc ~esrc ~dstride ~nb ~n;
      let q, dd, fx = dc_results dw ~n in
      let z = ws c (nb * nn * c.f.t) in
      (let k = K.Sp_td_zinit in
       let l = words k in
       address l K.sp_td_zinit_q q ~write:false;
       address l K.sp_td_zinit_z z ~write:true;
       set l K.sp_td_zinit_qs (dp / 4);
       set l K.sp_td_zinit_n n;
       set l K.sp_td_zinit_parts c.f.parts;
       elementwise c k l ~first:K.sp_td_zinit_first ~last:K.sp_td_zinit_count
         ~count:(nb * nn) ~bytes:(2 * c.f.t) ~links:4);
      back c ~tw ~tp ~z ~nb ~n;
      td_out c ~tw ~tp ~d:dd ~ds:(dp / 4)
        ~dcx:(Some (fx, dp / 4))
        ~z:(Some z) ~w ~v:(Some v) ~nb ~n

(* svd *)

(* The bidiagonal reduction's workspace a matrix, as byte offsets: its arrays of
   elements, g (k x k), the panel's X and Y (k x NB), the last right reflector,
   tauq and taup; of floats, d and e; and the panel's last products and α, and
   its blocks' sums (sp_bd.h). *)
type bd = {
  per : int;
  g : int;
  x : int;
  y : int;
  u : int;
  tauq : int;
  taup : int;
  d : int;
  e : int;
  tt : int;
  parts : int;
}

let bd_layout ~k ~t =
  let o = ref 0 in
  let field n w =
    let at = !o in
    o := !o + (n * w);
    at
  in
  let nb = K.sp_tnb in
  let g = field (k * k) t in
  let x = field (k * nb) t in
  let y = field (k * nb) t in
  let u = field k t in
  let tauq = field k t in
  let taup = field k t in
  let tt = field ((2 * nb) + 1) t in
  let parts = field (cdiv k K.sp_bd_rows * ((2 * nb) + 1)) t in
  let d = field k 4 in
  let e = field k 4 in
  { per = r256 !o; g; x; y; u; tauq; taup; d; e; tt; parts }

(* [l]'s words from word [at] on, as kernels.h's NX_SP_BDL orders them, each set
   in place: a list of the pairs would allocate 66 words a step. *)
let bd_words w ~at l =
  set w (at + K.sp_bdl_per) l.per;
  set w (at + K.sp_bdl_g) l.g;
  set w (at + K.sp_bdl_x) l.x;
  set w (at + K.sp_bdl_y) l.y;
  set w (at + K.sp_bdl_u) l.u;
  set w (at + K.sp_bdl_tauq) l.tauq;
  set w (at + K.sp_bdl_taup) l.taup;
  set w (at + K.sp_bdl_d) l.d;
  set w (at + K.sp_bdl_e) l.e;
  set w (at + K.sp_bdl_tt) l.tt;
  set w (at + K.sp_bdl_parts) l.parts

(* Where a step stores its matrices: element (i, j) of matrix b at [b sb + i rs
   + j cs] elements from [at]. *)
type strided = { at : place; sb : int; rs : int; cs : int }

let row_major at ~rows ~cols = { at; sb = rows * cols; rs = cols; cs = 1 }

(* The traffic of an element a thread of [x], which threads take along its rows:
   a line each where a row's elements lie apart. *)
let touched c x = if x.cs = 1 then c.f.t else Plan.line

(* S, the transpose of an m x n matrix where m < n, M x K, of the [nb] matrices
   at [a], scaled, into [x], and each one's flag and exponent into [st]. *)
let bd_stage c ~a ~x ~st ~nb ~m ~n =
  let k = K.Sp_bd_stage and parts = c.f.parts in
  let w = words k in
  address w K.sp_bd_stage_a a ~write:false;
  address w K.sp_bd_stage_x x.at ~write:true;
  address w K.sp_bd_stage_st st ~write:true;
  set w K.sp_bd_stage_rows m;
  set w K.sp_bd_stage_cols n;
  set w K.sp_bd_stage_sb x.sb;
  set w K.sp_bd_stage_rs x.rs;
  set w K.sp_bd_stage_cs x.cs;
  set w K.sp_bd_stage_parts parts;
  set w K.sp_bd_stage_dk (Plan.divisor (Int.min m n));
  let phase p ~units =
    let w = copy_words w in
    set w K.sp_bd_stage_phase p;
    set w K.sp_bd_stage_du (Plan.divisor units);
    w
  in
  let first = K.sp_bd_stage_first and last = K.sp_bd_stage_count in
  let run = K.sp_scan_run in
  let runs = cdiv (m * n * parts) run in
  (* A matrix's scan words cleared; a run of a's floats scanned; an element
     staged. *)
  elementwise c k (phase 0 ~units:1) ~first ~last ~count:nb ~bytes:8 ~links:2;
  elementwise c k (phase 1 ~units:runs) ~first ~last ~count:(nb * runs)
    ~bytes:(run * 4)
    ~links:(divided ~count:(nb * runs) ~divides:1 (run * 4));
  elementwise c k
    (phase 2 ~units:(m * n))
    ~first ~last
    ~count:(nb * m * n)
    ~bytes:((if m >= n then c.f.t else Plan.line) + 8 + touched c x)
    ~links:(divided ~count:(nb * m * n) ~divides:2 8)

(* The k x k upper triangle of the [nb] mm x k matrices at [f] into [x]. *)
let bd_triu c ~f ~x ~nb ~mm ~k:kk =
  let k = K.Sp_bd_triu in
  let w = words k in
  address w K.sp_bd_triu_f f ~write:false;
  address w K.sp_bd_triu_x x.at ~write:true;
  set w K.sp_bd_triu_m mm;
  set w K.sp_bd_triu_k kk;
  set w K.sp_bd_triu_sb x.sb;
  set w K.sp_bd_triu_rs x.rs;
  set w K.sp_bd_triu_cs x.cs;
  set w K.sp_bd_triu_parts c.f.parts;
  set w K.sp_bd_triu_du (Plan.divisor (kk * kk));
  set w K.sp_bd_triu_dk (Plan.divisor kk);
  let count = nb * kk * kk in
  elementwise c k w ~first:K.sp_bd_triu_first ~last:K.sp_bd_triu_count ~count
    ~bytes:(c.f.t + touched c x)
    ~links:(divided ~count ~divides:2 8)

(* The [nb] k x k matrices of [f] at [z], bordered by the identity to [rows] x
   [cols], into [x]; NaN where [s] says the matrix failed. Column j is negated
   where the real k x k matrix [signs] has a negative element (j, j). *)
let bd_lift ?signs c ~(f : fmt) ~z ~s ~x ~nb ~k:kk ~rows ~cols =
  let k = K.Sp_bd_lift in
  let w = words k in
  address w K.sp_bd_lift_z z ~write:false;
  address w K.sp_bd_lift_s s ~write:false;
  Option.iter (fun r -> address w K.sp_bd_lift_r r ~write:false) signs;
  address w K.sp_bd_lift_x x.at ~write:true;
  set w K.sp_bd_lift_k kk;
  set w K.sp_bd_lift_rows rows;
  set w K.sp_bd_lift_cols cols;
  set w K.sp_bd_lift_sb x.sb;
  set w K.sp_bd_lift_rs x.rs;
  set w K.sp_bd_lift_cs x.cs;
  set w K.sp_bd_lift_zparts f.parts;
  set w K.sp_bd_lift_parts c.f.parts;
  set w K.sp_bd_lift_du (Plan.divisor (rows * cols));
  set w K.sp_bd_lift_dc (Plan.divisor cols);
  let count = nb * rows * cols in
  elementwise c k w ~first:K.sp_bd_lift_first ~last:K.sp_bd_lift_count ~count
    ~bytes:
      (c.f.t + 4 + touched c x + if Option.is_some signs then Plan.line else 0)
    ~links:(divided ~count ~divides:2 8)

(* s from [lam], [stride] values a matrix, s_j its element [at + j step], scaled
   back by the stage's exponents in [st], and by [dcx]'s: a solver's failure
   flag and exponent, and the ints between two matrices'. *)
let bd_values ?dcx c ~lam ~stride ~st ~s ~nb ~k:kk ~at ~step =
  let k = K.Sp_bd_values in
  let w = words k in
  address w K.sp_bd_values_lam lam ~write:false;
  address w K.sp_bd_values_st st ~write:false;
  Option.iter
    (fun (at, es) ->
      address w K.sp_bd_values_dcx at ~write:false;
      set w K.sp_bd_values_es es)
    dcx;
  address w K.sp_bd_values_s s ~write:true;
  set w K.sp_bd_values_k kk;
  set w K.sp_bd_values_stride stride;
  set w K.sp_bd_values_at at;
  set w K.sp_bd_values_step step;
  elementwise c k w ~first:K.sp_bd_values_first ~last:K.sp_bd_values_count
    ~count:(nb * kk) ~bytes:24 ~links:8

(* Bidiagonalisation (blocked xGEBRD) of the [nb] k x k matrices g of the
   workspace at [wsp]: g reduced to Q B Pᴴ, B's diagonal and superdiagonal into
   d and e, the reflectors in g. [st] holds the stage's words, whose tickets are
   zero. *)
let bidiagonal c ~wsp ~st ~l ~nb ~k:kk =
  let f = c.f and t = c.f.t in
  let tnb = K.sp_tnb and block = K.sp_bd_rows in
  let threads = K.sp_threads in
  let waves = threads / 32 in
  let step = (2 * mac f) + overlapped_links in
  (* A step at [i] of the panel from [j0], a group a block of the rows, or
     columns, from [from] on: [product] links of its product with the trailing
     matrix's [len] rows by [across]; its rows brought up to date by the panel's
     reflectors, and its block's 2 i + 2 sums; then, one group a matrix, the
     sums over the blocks, the reflector and its vector's scaling. *)
  let launch k ~j0 ~nbk ~i ~from ~product ~across =
    let w = words k in
    address w K.sp_bd_col_ws wsp ~write:true;
    address w K.sp_bd_col_st st ~write:true;
    set w K.sp_bd_col_k kk;
    set w K.sp_bd_col_j0 j0;
    set w K.sp_bd_col_nbk nbk;
    set w K.sp_bd_col_i i;
    bd_words w ~at:K.sp_bd_col_layout l;
    let blocks = cdiv kk block - (from / block) in
    let sums = (2 * i) + 2 in
    let body =
      product
      + (3 * i * step)
      + (cdiv sums waves * ((2 * mac f) + overlapped_links + 5))
      + (6 * barrier_links) + (4 * Plan.read_links)
    in
    let finish =
      (blocks * step)
      + (cdiv (kk - from) threads * step)
      + (4 * div_links) + (6 * barrier_links) + (4 * Plan.read_links)
    in
    let bytes =
      (((block * across) + (4 * i * block) + (4 * block) + (2 * sums)) * t)
      + (2 * Plan.line)
    in
    steps c k w ~first:K.sp_bd_col_first ~last:K.sp_bd_col_count
      ~count:(nb * blocks) ~per:1 ~shared:K.sp_bd_lds (fun g ->
        cost ~bytes:(g * bytes)
          ~ops:(threads * ((g * body) + (cdiv g blocks * finish)))
          ~chain:(body + finish))
  in
  let j0 = ref 0 in
  while !j0 < kk do
    let j = !j0 in
    let nbk = Int.min tnb (kk - j) in
    for i = 0 to nbk do
      let col = j + i in
      let len = kk - col in
      if len > 0 then
        launch
          (pick f K.(Sp_bd_col_f32, Sp_bd_col_c64))
          ~j0:j ~nbk ~i ~from:col
          ~product:(if i = 0 then 0 else cdiv len waves * step)
          ~across:(if i = 0 then 1 else len);
      if i < nbk && len > 1 then
        launch
          (pick f K.(Sp_bd_row_f32, Sp_bd_row_c64))
          ~j0:j ~nbk ~i ~from:(col + 1)
          ~product:(cdiv block waves * cdiv len 32 * step)
          ~across:len
    done;
    (* g(r0:, r0:) −= V Yᴴ + X U, each through row-major views of the
       column-major matrices: gᵀ −= conj(Y) Vᵀ + Uᵀ Xᵀ. *)
    let r0 = j + nbk in
    let rest = kk - r0 in
    let at field off =
      { on = Work (snd wsp); off = (field / t) + off; s = l.per / t }
    in
    let trail = at l.g (r0 + (r0 * kk)) in
    let update a m ~opa =
      gemm ~init_first:true c ~nb ~y:trail ~a ~m ~rows:rest ~cols:rest ~k:nbk
        ~lda:kk ~ldb:kk ~ldc:kk ~opa ~opb:0 ~init:true
    in
    update (at l.y r0) (at l.g (r0 + (j * kk))) ~opa:2;
    update (at l.g (j + (r0 * kk))) (at l.x r0) ~opa:0;
    j0 := r0
  done

(* The Golub-Kahan matrices, whose eigenvalues are ±σ, of the bidiagonals of the
   workspace at [wsp]: their diagonals and subdiagonals, 2 k floats a matrix
   each. *)
let bd_tgk c ~wsp ~l ~nb ~k:kk =
  let dt = ws c (nb * 2 * kk * 4) in
  let et = ws c (nb * 2 * kk * 4) in
  let k = K.Sp_bd_tgk in
  let w = words k in
  address w K.sp_bd_tgk_ws wsp ~write:false;
  address w K.sp_bd_tgk_dt dt ~write:true;
  address w K.sp_bd_tgk_et et ~write:true;
  set w K.sp_bd_tgk_k kk;
  bd_words w ~at:K.sp_bd_tgk_layout l;
  elementwise c k w ~first:K.sp_bd_tgk_first ~last:K.sp_bd_tgk_count
    ~count:(nb * 2 * kk)
    ~bytes:12 ~links:4;
  (dt, et)

(* s of the bidiagonals, by bisection. *)
let bd_bisect c ~wsp ~l ~st ~s ~nb ~k:kk =
  let dt, et = bd_tgk c ~wsp ~l ~nb ~k:kk in
  let lam = ws c (nb * kk * 4) in
  tri_bisect c ~d:dt ~e:et ~stride:(2 * kk) ~w:lam ~nb ~n:(2 * kk) ~i0:kk
    ~cnt:kk;
  bd_values c ~lam ~stride:kk ~st ~s ~nb ~k:kk ~at:(kk - 1) ~step:(-1)

(* s of the bidiagonals, and their singular vectors, by divide and conquer on
   the Golub-Kahan matrices: U, bordered by the identity to [rows] x [cols],
   into [left], and V into [right]. The halves of the eigenvectors are made
   orthonormal by a QR in descending order of σ, which the residual rests on
   (sp_bd.h). *)
let bd_vectors c ~wsp ~l ~st ~s ~left:(left, rows, cols) ~right ~nb ~k:kk =
  let whole = Plan.mark c.b in
  let kk2 = kk * kk and n = 2 * kk in
  let h = ws c (2 * nb * kk2 * 4) in
  let mark = Plan.mark c.b in
  let dt, et = bd_tgk c ~wsp ~l ~nb ~k:kk in
  let dp = dc_per n in
  let dw = ws c (nb * dp) in
  divide c ~dw ~dp ~dsrc:dt ~esrc:et ~dstride:n ~nb ~n;
  let q, lam, state = dc_results dw ~n in
  bd_values c
    ~dcx:(state, dp / 4)
    ~lam ~stride:(dp / 4) ~st ~s ~nb ~k:kk ~at:(n - 1) ~step:(-1);
  (let k = K.Sp_bd_halves in
   let w = words k and count = 2 * nb * kk2 in
   address w K.sp_bd_halves_q q ~write:false;
   address w K.sp_bd_halves_h h ~write:true;
   set w K.sp_bd_halves_qs (dp / 4);
   set w K.sp_bd_halves_nb nb;
   set w K.sp_bd_halves_k kk;
   set w K.sp_bd_halves_du (Plan.divisor kk2);
   set w K.sp_bd_halves_dk (Plan.divisor kk);
   elementwise c k w ~first:K.sp_bd_halves_first ~last:K.sp_bd_halves_count
     ~count ~bytes:(4 + Plan.line)
     ~links:(divided ~count ~divides:2 8));
  Plan.release c.b mark;
  let halves (_, at) =
    { Factor.mem = Work at; off = 0; sb = kk2; rs = kk; cs = 1 }
  in
  let qr =
    Factor.factor ~gpu:c.gpu c.b (D.Any D.Float32) ~batch:(2 * nb) (halves h)
      ~m:kk ~n:kk ~keep:true
  in
  let z = ws c (2 * nb * kk2 * 4) in
  eye { c with f = real } z ~nb:(2 * nb) ~r:kk ~cols:kk;
  Factor.apply qr (halves z) ~cols:kk ~diagonal:true;
  let lift i ~x ~rows ~cols =
    let half x = plus x (i * nb * kk2 * 4) in
    bd_lift c ~signs:(half h) ~f:real ~z:(half z) ~s ~x ~nb ~k:kk ~rows ~cols
  in
  lift 0 ~x:left ~rows ~cols;
  lift 1 ~x:right ~rows:kk ~cols:kk;
  Plan.release c.b whole

(* A destination of an svd's factor, C-contiguous, the [t] of a matrix's
   elements read by rows, or by columns where S is a's transpose: S = U Σ Vᴴ
   makes a's u the transpose of Vᴴ and its vh the transpose of U. *)
let factor_view c (x : O.operand) ~rows ~cols ~wide =
  let rs, cs = if wide then (1, cols) else (cols, 1) in
  { at = of_array c x; sb = rows * cols; rs; cs }

let transposed x = { x with rs = x.cs; cs = x.rs }

(* [x], a view of the operand [o], for Factor's products. *)
let applied (o : O.operand) x =
  let off = L.offset o.layout in
  { Factor.mem = Op o.buffer; off; sb = x.sb; rs = x.rs; cs = x.cs }

(* svd past the small path: S = Q R where M > K, then R's svd, by Jacobi where K
   allows, else through its bidiagonal, and Q applied to R's U. *)
let svd_large c ~a ~s ~vectors ~nb ~m ~n =
  let mm = Int.max m n and kk = Int.min m n and wide = m < n in
  let t = c.f.t in
  let small = kk <= K.sp_jacobi in
  (* S's U, of M rows, and its Vᴴ, each with its operand; [cols] U's. *)
  let factors =
    Option.map
      (fun (u, vh) ->
        let view x =
          let rows, cols = dims x in
          (x, factor_view c x ~rows ~cols ~wide)
        in
        if wide then (view vh, view u, fst (dims vh))
        else (view u, view vh, snd (dims u)))
      vectors
  in
  let st = ws c (nb * K.sp_st_words * 4) in
  let l = bd_layout ~k:kk ~t in
  let by_bidiagonal fill =
    let wsp = ws c (nb * l.per) in
    fill { at = plus wsp l.g; sb = l.per / t; rs = 1; cs = kk };
    bidiagonal c ~wsp ~st ~l ~nb ~k:kk;
    match factors with
    | None -> bd_bisect c ~wsp ~l ~st ~s ~nb ~k:kk
    | Some ((u, uv), (vh, vhv), cols) ->
        (* S = (Qb U) Σ (Pb V)ᴴ: V real, Vᴴ's transpose is conj(Pb) V, whose
           reflectors g's rows hold as they are, right of its diagonal. *)
        let v = transposed vhv in
        bd_vectors c ~wsp ~l ~st ~s ~left:(uv, mm, cols) ~right:v ~nb ~k:kk;
        let apply ~g ~rs ~cs ~tau ~k ~conj x =
          let mark = Plan.mark c.b in
          let q =
            Factor.householder ~gpu:c.gpu c.b (dtype c.f) ~batch:nb
              { mem = Work (snd wsp + l.g); off = g; sb = l.per / t; rs; cs }
              ~tau:(snd wsp + tau)
              ~stride:l.per ~m:k ~k ~conj
          in
          Factor.apply q x ~cols:kk ~diagonal:false;
          Plan.release c.b mark
        in
        apply ~g:0 ~rs:1 ~cs:kk ~tau:l.tauq ~k:kk ~conj:false (applied u uv);
        let x = applied vh v in
        apply ~g:kk ~rs:kk ~cs:1 ~tau:l.taup ~k:(kk - 1) ~conj:true
          { x with off = x.off + x.rs }
  in
  let by_jacobi fill =
    let square () = ws c (nb * kk * kk * t) in
    let r = square () and lam = ws c (nb * kk * 4) in
    fill (row_major r ~rows:kk ~cols:kk);
    let uv = Option.map (fun _ -> (square (), square ())) vectors in
    svd_jacobi c ~a:r ~s:lam ~vectors:uv ~nb ~m:kk ~n:kk ~uc:kk ~vr:kk;
    bd_values c ~lam ~stride:kk ~st ~s ~nb ~k:kk ~at:0 ~step:1;
    match (factors, uv) with
    | Some ((_, u), (_, vh), cols), Some (zu, zvh) ->
        bd_lift c ~f:c.f ~z:zu ~s ~x:u ~nb ~k:kk ~rows:mm ~cols;
        bd_lift c ~f:c.f ~z:zvh ~s ~x:vh ~nb ~k:kk ~rows:kk ~cols:kk
    | _ -> ()
  in
  if mm = kk then by_bidiagonal (fun x -> bd_stage c ~a ~x ~st ~nb ~m ~n)
  else begin
    let f = ws c (nb * mm * kk * t) in
    bd_stage c ~a ~x:(row_major f ~rows:mm ~cols:kk) ~st ~nb ~m ~n;
    let mark = Plan.mark c.b in
    let q =
      Factor.factor ~gpu:c.gpu c.b (dtype c.f) ~batch:nb
        { mem = Work (snd f); off = 0; sb = mm * kk; rs = kk; cs = 1 }
        ~m:mm ~n:kk ~keep:(Option.is_some vectors)
    in
    (* R lies in f: without vectors the reflectors' pieces are done with. *)
    if Option.is_none vectors then Plan.release c.b mark;
    let triu x = bd_triu c ~f ~x ~nb ~mm ~k:kk in
    let mark = Plan.mark c.b in
    if small then by_jacobi triu else by_bidiagonal triu;
    Option.iter
      (fun ((u, uv), _, cols) ->
        Plan.release c.b mark;
        Factor.apply q (applied u uv) ~cols ~diagonal:false)
      factors
  end

(* eig *)

(* The multishift QR's log of its far updates past order 75 (sp_eig.h's ms_log):
   [ms_logn] entries of 8 words, then at most [ms_logn] factors of order 32, its
   [log_cap] elements within 8 n² bytes. *)
let ms_logn = 128

let log_cap f n =
  Int.min (((n * n * 8) - (ms_logn * 8 * 4)) / f.t) (ms_logn * 32 * 32)

let log_bytes f n =
  if n <= 75 then 0 else (ms_logn * 8 * 4) + (log_cap f n * f.t)

(* The back substitution's blocks of rows (sp_eig.h's EIG_VB); its blocks of
   [eig_bw n] columns from the right (sp_eig.h's eig_bw), each with the column
   before it; and the words of its exponent table, a block's column's exponent
   after each block of rows, rounded up to 4. *)
let eig_vb = K.sp_half - 1
let eig_bw n = Int.min n 512
let scale_words n = (((eig_bw n + 1) * cdiv n eig_vb) + 3) land lnot 3

(* [f c0 cw] over [w] columns in blocks of [cw <= eig_bw n] from [c0]. A product
   that subtracts from its destination takes its sums in workspace, an element
   an output (contract.mli), so H's and Z's updates run a block of columns at a
   time, their sums at most n x 512 elements. *)
let by_cols n w f =
  let c0 = ref 0 in
  while !c0 < w do
    f !c0 (Int.min (eig_bw n) (w - !c0));
    c0 := !c0 + eig_bw n
  done

(* A matrix's workspace (sp_eig.h's eig_of), in elements from its start: H of
   n²; the scratch, the most of isolation's permutation, n words, the log, and
   the exponent table and past [eig_vb] rows P, a row of K.sp_half a block's
   column, rounded up to 16 bytes; τ at [tau]; the Hessenberg panel's Y and V of
   n x 32 from [y] and its T of 32 x 32; four arrays of n reals, n counts, four
   words and the iteration's state; then at [x], 16 bytes aligned, n x 32
   elements for the Hessenberg steps' partials and the panel's Tᴴ Vᴴ H, and with
   the vectors X's block and Y's, two past one block of columns, n x (eig_bw n +
   1) each. [per] is in bytes. Z lives in v. *)
type eig_layout = { tau : int; y : int; x : int; per : int }

let eig_layout f n ~vectors =
  let nn = n * n and t = f.t and tnb = K.sp_tnb in
  let scratch =
    r16
      (List.fold_left Int.max (n * 4)
         [
           log_bytes f n;
           ((scale_words n * 4)
           + if n > eig_vb then K.sp_half * (eig_bw n + 1) * t else 0);
         ])
  in
  let tau = nn + (scratch / t) in
  let y = tau + n in
  let ends =
    ((y + (2 * n * tnb) + (tnb * tnb)) * t)
    + (5 * n * 4)
    + ((4 + K.sp_eig_state) * 4)
  in
  let x = r16 ends / t in
  let blocks = 1 + Int.min 2 (cdiv n (eig_bw n)) in
  let xs = if vectors then blocks * n * (eig_bw n + 1) else n * tnb in
  { tau; y; x; per = r256 ((x + Int.max xs (n * tnb)) * t) }

(* Z, in [v]'s memory: its matrices' first n² elements, column-major. *)
let z_of c (v : O.operand) ~n =
  {
    on = Operand v.buffer;
    off = L.offset v.layout * 8 / c.f.t;
    s = n * n * 8 / c.f.t;
  }

(* eig's words, every step's: [a], [w], [v] and [ws] where given. *)
let eig_words c k ~a ~w ~v ~wsp ~n ~per =
  let l = words k in
  Option.iter (fun a -> address l K.sp_eig_a a ~write:false) a;
  Option.iter (fun w -> address l K.sp_eig_w w ~write:true) w;
  Option.iter (fun v -> address l K.sp_eig_v v ~write:true) v;
  address l K.sp_eig_ws wsp ~write:true;
  set l K.sp_eig_n n;
  set l K.sp_eig_itq c.lim.qr;
  set l K.sp_eig_parts c.f.parts;
  set l K.sp_eig_per per;
  set l K.sp_eig_passes c.lim.passes;
  set l K.sp_eig_ms_sweeps c.lim.schur.ms_sweeps;
  set l K.sp_eig_ms_shifts c.lim.schur.ms_shifts;
  set l K.sp_eig_epoch c.lim.schur.epoch;
  set l K.sp_eig_window c.lim.schur.window;
  l

(* A step of a group a matrix of [nb] matrices, each running [chain] links and
   touching [bytes]. *)
let eig_step c k l ~nb ~shared ~chain ~bytes =
  steps c k l ~first:K.sp_eig_first ~last:K.sp_eig_count ~count:nb ~per:1
    ~shared
    (busy ~threads:K.sp_half ~bytes ~chain)

(* The links of a group's pass over [len] elements, a thread's share [ops] links
   each. *)
let pass len ~ops = cdiv len K.sp_half * ops

(* A resumed step of a group a matrix of [nb] matrices, each step at most [step]
   links and touching [bytes]. *)
let eig_resumed c k l ~nb ~shared ~bytes ~step ~total =
  resumed c k l ~first:K.sp_eig_first ~last:K.sp_eig_count ~count:nb ~per:1
    ~shared ~q:K.sp_eig_q ~step ~total (fun g chain ->
      busy ~threads:K.sp_half ~bytes ~chain g)

(* A step of a group a row or column of each of the [nb] matrices. *)
let column_step c k l ~nb ~n ~shared ~chain ~bytes =
  steps c k l ~first:K.sp_eig_first ~last:K.sp_eig_count ~count:(nb * n) ~per:1
    ~shared
    (busy ~threads:K.sp_half ~bytes ~chain)

(* xGEBAL's scaling of a row brings f into range a factor of 2 at a time, at
   most once over each of the 2 · 103 exponents its guards allow. *)
let scale_links = 2 * 4 * 206

(* An element scaled by D as it is read: its row's and column's exponents and
   the scaling's multiplies, an estimate. *)
let scaled_ops = 8

(* Load and balance: a into H, flushed; isolation, at most n + 1 steps of rows
   and n + 1 of columns, each O(n) with the counts; its permutation composed,
   one thread a matrix; at most the limit's passes of scaling, n + 1 steps each,
   each step reading a column of H and a row of a through the permutation, each
   element scaled as it is read; D applied and the scaling into the safe range;
   τ zeroed and, for the vectors, Z = I in [v]. *)
let balance c ~a ~v ~wsp ~nb ~n ~per =
  let f = c.f in
  let words k a = eig_words c k ~a ~w:None ~v:None ~wsp ~n ~per in
  let small = K.sp_half * 4 and two = 2 * K.sp_half * 4 in
  (let k = pick f K.(Sp_eig_in_f32, Sp_eig_in_c64) in
   column_step c k (words k (Some a)) ~nb ~n ~shared:small
     ~chain:(pass n ~ops:4 + tree_links)
     ~bytes:(2 * n * f.t));
  (let k = pick f K.(Sp_eig_count_f32, Sp_eig_count_c64) in
   elementwise c k (words k None) ~first:K.sp_eig_first ~last:K.sp_eig_count
     ~count:(nb * n) ~bytes:(n * f.t) ~links:(2 * n));
  let iso cols =
    let k = pick f K.(Sp_eig_iso_f32, Sp_eig_iso_c64) in
    let l = words k None in
    set l K.sp_eig_from (Bool.to_int cols);
    eig_resumed c k l ~nb ~shared:small
      ~bytes:(4 * n * f.t)
      ~step:
        (pass n ~ops:(8 + (2 * mac f)) + (2 * tree_links) + (6 * barrier_links))
      ~total:(n + 1)
  in
  iso false;
  (let k = pick f K.(Sp_eig_colcnt_f32, Sp_eig_colcnt_c64) in
   elementwise c k (words k None) ~first:K.sp_eig_first ~last:K.sp_eig_count
     ~count:(nb * n) ~bytes:(n * f.t) ~links:(2 * n));
  iso true;
  (let k = pick f K.(Sp_eig_perm_f32, Sp_eig_perm_c64) in
   eig_step c k (words k None) ~nb ~shared:0
     ~chain:(pass n ~ops:1 + (n * ((2 * Plan.read_links) + 2)))
     ~bytes:(12 * n));
  (* A row's element read through the permutation: its index, then it. *)
  (let k = pick f K.(Sp_eig_rows_f32, Sp_eig_rows_c64) in
   let reduce = pass n ~ops:((2 * mac f) + scaled_ops + 2) + tree_links in
   eig_resumed c k (words k (Some a)) ~nb ~shared:two
     ~bytes:(4 * n * (f.t + 8))
     ~step:((6 * reduce) + scale_links + (2 * barrier_links))
     ~total:(c.lim.passes * (n + 1)));
  (let k = pick f K.(Sp_eig_big_f32, Sp_eig_big_c64) in
   column_step c k (words k None) ~nb ~n ~shared:small
     ~chain:(pass n ~ops:(2 + scaled_ops) + tree_links)
     ~bytes:(n * ((2 * f.t) + 4)));
  let k = pick f K.(Sp_eig_scale_f32, Sp_eig_scale_c64) in
  column_step c k
    (eig_words c k ~a:None ~w:None ~v ~wsp ~n ~per)
    ~nb ~n ~shared:small
    ~chain:(pass n ~ops:6 + tree_links + (2 * barrier_links))
    ~bytes:((2 + Bool.to_int (Option.is_some v)) * n * f.t)

(* A QR sweep over an active block of [n] rows at most: its bulge chased down,
   each step a reflector of three and its application to H's rows and columns
   and, for the vectors, Z's rows; then the next deflation's scan. At the
   budget's 1.25·10⁶ links of a lane, the values' sweep passes near order 3,400
   at float32 and 1,700 at complex64, the frontier nx_metal.mli states. *)
let sweep_links c ~n ~vectors =
  let rows = if vectors then 3 else 2 in
  let step =
    givens_links + (2 * barrier_links) + (rows * pass n ~ops:(3 * 2 * mac c.f))
  in
  (n * step) + (n * 4)

(* Whether a matrix of a product is read as it is or as its adjoint. *)
type side = As_is | Adjoint

(* [y <- op(a) op(m)], or [y <- y − op(a) op(m)] where [init], over the [nb]
   matrices, all column-major: rows x cols outputs of [k] terms, a matrix's
   columns [ld] elements apart. *)
let product c ~nb ~y ~a ~m ~rows ~cols ~k ~init =
  if rows > 0 && cols > 0 && k > 0 then begin
    let dt = if c.f.cx then D.Any D.Complex64 else D.Any D.Float32 in
    let view (x, ld, side) ~r ~cl =
      let rs, cs = match side with As_is -> (1, ld) | Adjoint -> (ld, 1) in
      let l =
        L.v ~offset:x.off
          ~strides:(Iarray.of_array [| x.s; rs; cs |])
          (Iarray.of_array [| nb; r; cl |])
      in
      matrix x dt l
    in
    let adjoint (_, _, side) = side = Adjoint in
    let k' = if c.f.cx then 2 * k else k in
    let o =
      {
        Contract.plain with
        neg = init;
        conj_a = adjoint a;
        conj_b = adjoint m;
        ranges = Some (Contract.ranges ~rows ~cols ~k:k');
      }
    in
    Contract.product c.b o ~acc:dt ~init ~y:(view y ~r:rows ~cl:cols)
      (view a ~r:rows ~cl:k) (view m ~r:k ~cl:cols)
  end

(* A Hessenberg step's unit's columns (sp_eig.h's hd_width). *)
let hd_width len = 64 * cdiv len 1024

(* The links of a pass of an eig_hd group over [len] elements. *)
let hd_pass len ~ops = cdiv len K.sp_threads * ops

(* Hessenberg (blocked xGEHRD, sp_eig.h's eig_hd) of the [nb] n x n matrices of
   the workspace at [wsp], [per] bytes a matrix: each panel's nbk + 1 steps,
   then its products. A step's launch runs its units' share of the product, each
   a chain of a unit's columns, and the last unit of each matrix the group's
   step over the panel's columns, after the waves of units before it. *)
let hessenberg c ~wsp ~nb ~n ~lay =
  let f = c.f and t = c.f.t and tnb = K.sp_tnb and threads = K.sp_threads in
  let m = mac c.f and per = lay.per in
  let k = pick f K.(Sp_eig_hd_f32, Sp_eig_hd_c64) in
  let shared = K.sp_hd_lds in
  let resident = resident c k shared in
  let tiles = cdiv n threads in
  let st = per / t and base = snd wsp in
  let work = Work base in
  let at off = { on = work; off; s = st } in
  let yo = lay.y and xo = lay.x in
  let vo = yo + (n * tnb) and tto = yo + (2 * n * tnb) in
  let cols = n - 1 in
  let j0 = ref 0 in
  while !j0 < cols do
    let nbk = Int.min tnb (cols - !j0) in
    for i = 0 to nbk do
      let l = eig_words c k ~a:None ~w:None ~v:None ~wsp ~n ~per in
      set l K.sp_eig_from !j0;
      set l K.sp_eig_to (!j0 + nbk);
      set l K.sp_eig_step i;
      let len = n - (!j0 + i - 1) - 1 in
      let wd = if i > 0 then hd_width len else 0 in
      let units = if i > 0 then tiles * cdiv len wd else 1 in
      let tile = if i > 0 then (wd * m) + Plan.read_links else 0 in
      let step =
        (if i > 0 then
           hd_pass n ~ops:(((tnb / 2) + i) * m)
           + (cdiv i (threads / 32) * ((cdiv n 32 * m) + 10))
           + (tnb * m)
         else 0)
        + (if i < nbk then
             (2 * hd_pass n ~ops:(i * m))
             + (cdiv i (threads / 32) * ((cdiv n 32 * m) + 10))
             + (tnb * m)
             + hd_pass n ~ops:(4 * m)
             + (2 * tree_links) + (3 * div_links)
           else 0)
        + (2 * Plan.read_links) + (12 * barrier_links)
      in
      let per_group = if i > 0 then (((wd + 1) * threads) + wd) * t else 0 in
      let step_bytes = ((6 * tnb) + 24) * n * t in
      steps c k l ~first:K.sp_eig_first ~last:K.sp_eig_count ~count:(nb * units)
        ~per:1 ~shared (fun g ->
          let waves = cdiv g (resident * Plan.cores c.gpu) in
          let mats = Int.min nb (cdiv g units) in
          let tail = step * cdiv mats (resident * Plan.cores c.gpu) in
          cost
            ~bytes:((g * per_group) + (mats * step_bytes))
            ~ops:((g * threads * tile) + (mats * threads * step))
            ~chain:(tile + cdiv tail waves))
    done;
    let jn = !j0 + nbk in
    if jn < n then begin
      (* H(:, jn:n) −= Y V(jn:n, :)ᴴ; H(j0+1:n, jn:n) −= V Tᴴ Vᴴ H(j0+1:n,
         jn:n), Vᴴ H into Y's place and Tᴴ Vᴴ H into X's. *)
      let r0 = !j0 + 1 and w = n - jn in
      let rows = n - r0 in
      let h off = (at off, n, As_is) in
      by_cols n w (fun c0 cw ->
          product c ~nb
            ~y:(h ((jn + c0) * n))
            ~a:(at yo, n, As_is)
            ~m:(at (vo + jn + c0), n, Adjoint)
            ~rows:n ~cols:cw ~k:nbk ~init:true);
      product c ~nb
        ~y:(at yo, nbk, As_is)
        ~a:(at (vo + r0), n, Adjoint)
        ~m:(h (r0 + (jn * n)))
        ~rows:nbk ~cols:w ~k:rows ~init:false;
      product c ~nb
        ~y:(at xo, nbk, As_is)
        ~a:(at tto, tnb, Adjoint)
        ~m:(at yo, nbk, As_is)
        ~rows:nbk ~cols:w ~k:nbk ~init:false;
      by_cols n w (fun c0 cw ->
          product c ~nb
            ~y:(h (r0 + ((jn + c0) * n)))
            ~a:(at (vo + r0), n, As_is)
            ~m:(at (xo + (c0 * nbk)), nbk, As_is)
            ~rows ~cols:cw ~k:nbk ~init:true)
    end;
    j0 := jn
  done

(* Z = Q (xORGHR, blocked as xORGQR) from the reflectors the Hessenberg
   reduction leaves in H and τ: each panel's block reflector I − Vc T Vcᴴ
   applied to Z = I, the last panel first, on Z's rows and columns past the
   panel's first unit. sp_eig.h's eig_vcopy stages Vc in V's place, G = Vcᴴ Vc
   takes Y's, larft makes T, then W = Vcᴴ Z takes X's, W2 = T W Y's, and Z −= Vc
   W2, Z at [z]. *)
let orghr c ~z ~wsp ~nb ~n ~lay =
  let f = c.f and t = c.f.t and tnb = K.sp_tnb and per = lay.per in
  let st = per / t and base = snd wsp in
  let work = Work base in
  let at off = { on = work; off; s = st } in
  let tauo = lay.tau and yo = lay.y and xo = lay.x in
  let vo = yo + (n * tnb) and tto = yo + (2 * n * tnb) in
  let cols = n - 1 in
  let j0 = ref ((cols - 1) / tnb * tnb) in
  while !j0 >= 0 do
    let nbk = Int.min tnb (cols - !j0) and m = n - !j0 - 1 in
    if nbk > 0 then begin
      (let k = pick f K.(Sp_eig_vcopy_f32, Sp_eig_vcopy_c64) in
       let l = eig_words c k ~a:None ~w:None ~v:None ~wsp ~n ~per in
       set l K.sp_eig_from !j0;
       set l K.sp_eig_to (!j0 + nbk);
       elementwise c k l ~first:K.sp_eig_first ~last:K.sp_eig_count
         ~count:(nb * m * nbk)
         ~bytes:(2 * t) ~links:4);
      let vc = at vo and g = at yo and tm = at tto in
      gemm c ~nb ~y:g ~a:vc ~m:vc ~rows:nbk ~cols:nbk ~k:m ~lda:nbk ~ldb:nbk
        ~ldc:nbk ~opa:2 ~opb:0 ~init:false;
      (let k = K.Sp_larft in
       let l = words k in
       address l K.sp_larft_tm (plus wsp (tto * t)) ~write:true;
       address l K.sp_larft_g (plus wsp (yo * t)) ~write:false;
       address l K.sp_larft_tau (plus wsp ((tauo + !j0) * t)) ~write:false;
       set l K.sp_larft_nbk nbk;
       set l K.sp_larft_parts f.parts;
       set l K.sp_larft_ldt tnb;
       set l K.sp_larft_tper per;
       set l K.sp_larft_gper per;
       set l K.sp_larft_tauper per;
       each c k l ~first:K.sp_larft_first ~last:K.sp_larft_count ~nb ~shared:0
         ~chain:(nbk * ((nbk * mac f) + (2 * barrier_links)))
         ~bytes:(3 * tnb * tnb * t));
      let r0 = !j0 + 1 in
      let zs = { z with off = z.off + r0 + (r0 * n) } in
      let wv = at xo and w2 = at yo in
      gemm c ~nb ~y:wv ~a:vc ~m:zs ~rows:nbk ~cols:m ~k:m ~lda:nbk ~ldb:n ~ldc:m
        ~opa:2 ~opb:1 ~init:false;
      gemm c ~nb ~y:w2 ~a:tm ~m:wv ~rows:nbk ~cols:m ~k:nbk ~lda:tnb ~ldb:m
        ~ldc:m ~opa:0 ~opb:0 ~init:false;
      (* Z's columns, the rows of its row-major view, in blocks. *)
      by_cols n m (fun i0 ci ->
          gemm c ~nb
            ~y:{ zs with off = zs.off + (i0 * n) }
            ~a:{ w2 with off = w2.off + i0 }
            ~m:vc ~rows:ci ~cols:m ~k:nbk ~lda:m ~ldb:nbk ~ldc:n ~opa:1 ~opb:1
            ~init:true)
    end;
    j0 := !j0 - tnb
  done

(* v from the Schur form S and Z: the column norms of S's strict upper part;
   then for each block of [eig_bw n] columns J = [j0, j1) from the right, with
   the column before it, X(:, [j0 − 1, j1)) by blocked back substitution,
   xTREVC3's within blocks of K.sp_half − 1 rows from the bottom (sp_eig.h's
   eig_block), a group a column, each block of rows' terms on the rows above by
   the contraction's product; Y = Z(:, 0:j1) X(0:j1, [j0 − 1, j1)) by the
   product into one of two blocks in turn, Z at [z], and Y over Z's columns J
   (sp_eig.h's eig_zcopy), which no block to the left reads. Then Z X row-major
   into H's place, and a group a column normalised and the balancing undone into
   [v], over Z. *)
let eig_vectors c ~v ~z ~wsp ~nb ~n ~lay =
  let f = c.f and nn = n * n and per = lay.per in
  let words ?v k = eig_words c k ~a:None ~w:None ~v ~wsp ~n ~per in
  (let k = pick f K.(Sp_eig_norms_f32, Sp_eig_norms_c64) in
   elementwise c k (words k) ~first:K.sp_eig_first ~last:K.sp_eig_count
     ~count:(nb * n) ~bytes:(n * f.t)
     ~links:(n * mac f));
  let st = per / f.t and base = snd wsp in
  let work = Work base in
  let at off = { on = work; off; s = st } in
  let rows = eig_vb and bw = eig_bw n in
  (* P after the exponent table, in the scratch (sp_eig.h). *)
  let p_off = nn + (scale_words n * 4 / f.t) in
  (* X's block, then Y's two, n x (bw + 1) each: X(:, j) of block [j0, j1) at
     column j − j0 + 1. *)
  let blk = n * (bw + 1) in
  let col base j0 j = at (base + ((j - j0 + 1) * n)) in
  let kb = pick f K.(Sp_eig_block_f32, Sp_eig_block_c64) in
  (* A row step: a meeting and a read of the block's published rows, six
     divisions, three scalings and two multiply-adds a thread. *)
  let row =
    barrier_links + Plan.read_links + (6 * div_links) + 3 + (2 * mac f)
  in
  let q = Int.min rows c.lim.steps in
  for j = 0 to cdiv n bw - 1 do
    let j1 = n - (j * bw) in
    let j0 = Int.max 0 (j1 - bw) in
    let cb = Int.max (j0 - 1) 0 in
    let words ?v k =
      let l = words ?v k in
      set l K.sp_eig_col j;
      l
    in
    (let k = pick f K.(Sp_eig_xinit_f32, Sp_eig_xinit_c64) in
     elementwise c k (words k) ~first:K.sp_eig_first ~last:K.sp_eig_count
       ~count:(nb * n * (j1 - cb))
       ~bytes:(f.t + 8)
       ~links:(Plan.read_links + (2 * div_links)));
    for r = (j1 - 1) / rows downto 0 do
      let r0 = r * rows and r1 = Int.min n ((r + 1) * rows) in
      let s0 = Int.max (r0 - 1) 0 in
      let c0 = Int.max s0 cb in
      (* A unit: its rows loaded and stored, its steps, and in the round that
         ends the block, the rows above rescaled, P written and, at r = 0, the
         lower rows rescaled. *)
      let chain steps ~last =
        (2 * Plan.read_links) + (steps * row)
        + (if last then pass s0 ~ops:(Plan.read_links + mac f) else 0)
        + if last && r = 0 then pass n ~ops:(Plan.read_links + mac f) else 0
      in
      let bytes steps ~last =
        (K.sp_half * steps * f.t)
        + (3 * K.sp_half * f.t)
        + (if last then 2 * s0 * f.t else 0)
        + if last && r = 0 then 2 * n * f.t else 0
      in
      let len = r1 - r0 in
      for round = 0 to cdiv len q - 1 do
        let from = round * q in
        let last = from + q >= len in
        let steps = Int.min q (len - from) in
        let l = words kb in
        set l K.sp_eig_step r;
        set l K.sp_eig_from from;
        set l K.sp_eig_q q;
        column_step c kb l ~nb ~n:(j1 - c0) ~shared:(4 * 4)
          ~chain:(chain steps ~last) ~bytes:(bytes steps ~last)
      done;
      (* X[0, r0 − 1) x [c0, j1) −= S[0, r0 − 1) x [r0 − 1, r1) P *)
      if r0 > 1 then
        product c ~nb
          ~y:(col lay.x j0 c0, n, As_is)
          ~a:(at (s0 * n), n, As_is)
          ~m:(at p_off, K.sp_half, As_is)
          ~rows:(r0 - 1) ~cols:(j1 - c0) ~k:(r1 - s0) ~init:true
    done;
    (* Yᵀ = X(0:j1, [j0 − 1, j1))ᵀ Z(:, 0:j1)ᵀ through row-major views, whose
       terms and columns are contiguous, so the product reads X and Z where they
       lie: Z as the left operand would be copied, n x j1 elements. *)
    let y = lay.x + (blk * (1 + (j mod 2))) in
    gemm c ~nb ~y:(col y j0 cb) ~a:(col lay.x j0 cb) ~m:z ~rows:(j1 - cb)
      ~cols:n ~k:j1 ~lda:n ~ldb:n ~ldc:n ~opa:0 ~opb:0 ~init:false;
    let k = pick f K.(Sp_eig_zcopy_f32, Sp_eig_zcopy_c64) in
    elementwise c k (words ~v k) ~first:K.sp_eig_first ~last:K.sp_eig_count
      ~count:(nb * n * (j1 - j0))
      ~bytes:(2 * f.t) ~links:(Plan.read_links + 4)
  done;
  (let k = pick f K.(Sp_eig_zx_f32, Sp_eig_zx_c64) in
   elementwise c k (words ~v k) ~first:K.sp_eig_first ~last:K.sp_eig_count
     ~count:(nb * nn) ~bytes:(2 * f.t) ~links:Plan.read_links);
  let k = K.Sp_eig_finish in
  let l = words ~v k in
  (* Six passes over the column's rows, five of them a tree, and the swaps' one
     thread. *)
  column_step c k l ~nb ~n
    ~shared:(2 * K.sp_half * 4)
    ~chain:((6 * (pass n ~ops:8 + tree_links)) + (n * 8))
    ~bytes:(6 * n * 16)

(* The multishift QR (sp_eig.h's ms_epoch) past order 75 *)

(* The most links a launch of it plans: q and its words are 32 bits in the
   kernel. *)
let max_links = 1 lsl 30

(* The library's epoch: 16 windows, at most one a 16 rows. *)
let ms_epoch c ~n =
  if c.lim.schur.epoch > 0 then c.lim.schur.epoch
  else Int.max 1 (Int.min 16 (n / 16))

(* A term of a product (sp_eig.h's ms_dot): its multiply-add after the fetch of
   its factor's element and its operand's, each from cache. A fetch's links are
   a group's alone on a core, so they are charged [resident] times, the groups a
   core of the launch holds. *)
let term_links c ~resident = mac c.f + (2 * resident * Plan.fetch_links)

(* The links of [rows] rows a thread of an update by a factor of [terms]
   columns: a row's operands read, then [terms] outputs of [terms] terms. *)
let ms_far c ~resident ~rows ~terms =
  rows * (Plan.read_links + (terms * terms * term_links c ~resident))

(* The rows or columns of a launch's band: those its windows' worth of [epoch]
   times 16 shifts span past a window, at most n. *)
let ms_band ~n ~epoch = Int.min n (16 * epoch)

(* A bulge's step of a window (sp_eig.h's ms_window): 8 meetings; 5 dependent
   reads, of its last row's element, of the reflector's head, of the rows it
   updates on the right, of thread 0's column on the left and of the deflation
   test's elements; its reflector; and 10 multiply-adds. *)
let ms_bulge c =
  givens_links + (8 * barrier_links) + (5 * Plan.read_links) + (10 * mac c.f)

(* After a step's bulges, a meeting, then a column of the window and a row of U
   through its 8 bulges, each a dependent read and 3 multiply-adds. *)
let ms_sweeps c = barrier_links + (2 * 8 * (Plan.read_links + (3 * mac c.f)))

(* A window of a sweep of 16 shifts: 16 steps of 8 bulges and their sweeps, then
   U on the launch's band and U into the log. A thread's rows to the right and
   above the window span fewer than the band's, so it takes at most one more
   than its share of the band. *)
let ms_window c ~resident ~n ~epoch =
  (16 * ((8 * ms_bulge c) + ms_sweeps c))
  + ms_far c ~resident ~rows:(cdiv (ms_band ~n ~epoch) K.sp_half + 1) ~terms:32
  + pass (32 * 32) ~ops:1

(* An early deflation on 32 rows: the window's Schur form to its cap of [window]
   32² positions and the sweep that passes it, at most 32² / 2 swaps, the
   window's Hessenberg form again, V on the 16 rows above it and into the log;
   then the next sweep's shifts: the Schur form of the trailing 16 rows to its
   cap of [window] 16² positions and the sweep that passes it, and their
   sort. *)
let ms_aed c ~resident =
  let jw = 32 and ns = 16 in
  let position = givens_links + (3 * barrier_links) + (6 * mac c.f) in
  let schur j = ((c.lim.schur.window * j * j) + j) * position in
  schur jw
  + (jw * jw / 2 * (givens_links + (6 * barrier_links)))
  + (jw * (tree_links + (6 * barrier_links) + (2 * jw * mac c.f)))
  + ms_far c ~resident ~rows:(cdiv ns K.sp_half) ~terms:jw
  + pass (jw * jw) ~ops:1
  + schur ns
  + (ns * ns * barrier_links)

(* A position of a double-shift sweep of a block of 75 rows or less: its
   reflector, the group's meetings, its rows and columns over H and Z's rows. *)
let ms_position c ~n ~vectors =
  let rows = if vectors then 3 else 2 in
  givens_links + (2 * barrier_links) + (rows * pass n ~ops:(6 * mac c.f))

(* A row of a small block's start: its subdiagonal made real (complex64), its
   row and column over H and Z. *)
let ms_row c ~n ~vectors =
  let rows = if vectors then 3 else 2 in
  (3 * barrier_links) + (rows * pass n ~ops:(2 * mac c.f))

(* The multishift QR's launch of [nb] matrices: its kernel, a group's shared
   bytes, the epoch, the elements a launch touches, its units' charges and the
   most links a launch fits ([room]). The QR declines where [room] is at most
   its largest unit. *)
type ms_size = {
  k : K.t;
  shared : int;
  epoch : int;
  rows : int;
  bytes : int;
  window : int;
  aed : int;
  position : int;
  row : int;
  largest : int;
  room : int;
}

let ms_size c ~nb ~n ~vectors =
  let f = c.f in
  let k = pick f K.(Sp_eig_qr_f32, Sp_eig_qr_c64) in
  let shared = K.sp_half * 4 in
  let resident = resident c k shared in
  let wave = Int.min nb (resident * Plan.cores c.gpu) in
  let epoch = ms_epoch c ~n in
  let band = ms_band ~n ~epoch in
  (* A launch's elements: a small block's sweeps over 75 rows and columns of H
     and Z, or its windows' rows over their bands. *)
  let rows = if vectors then 3 else 2 in
  let bytes =
    f.t * Int.max (rows * 75 * n) (16 * epoch * 32 * (32 + (2 * band)))
  in
  let fits links =
    fits c k ~shared ~groups:wave
      (busy ~threads:K.sp_half ~bytes ~chain:links wave)
  in
  let window = ms_window c ~resident ~n ~epoch in
  let aed = ms_aed c ~resident in
  let position = ms_position c ~n ~vectors and row = ms_row c ~n ~vectors in
  let largest =
    List.fold_left Int.max window [ aed; 75 * position; 75 * row ]
  in
  let room = most ~fits max_links in
  { k; shared; epoch; rows; bytes; window; aed; position; row; largest; room }

(* The QR past order 75 (sp_eig.h's ms_epoch). A launch spends an allowance of
   links on each matrix, each unit charging its worst weight: a window of 16
   shifts [ms_window] (one of fewer its share), an early deflation [ms_aed], a
   small block's double-shift sweep [ms_position] a row of the block, a small
   block's start [ms_row] a row. S stops before a unit that would pass the
   allowance, after [epoch] windows' worth of shifts or where its log is full,
   after an early deflation, and at a sweep's end; so where a launch ends
   follows values alone. Each launch of S is followed by a drain of its log over
   the GPU (sp_eig.h's eig_drain). A launch that stops before a unit has spent
   more than the allowance less the largest charge, so a matrix that never
   converges takes at most its limits' charges over that, the launches the caps,
   the early deflations and the sweeps' ends stop, and the one that finishes. A
   full log stops a launch after at least 256 shifts, or a 64th of its room's
   elements less a window's. The limits: the sweeps' shifts, at most the shifts'
   limit over 2 or the sweeps' times n rows, with 32 more a sweep, in windows of
   at least 2; as many early deflations as sweeps and m more; at most qr max(10,
   j) double-shift sweeps of a block of order j <= 75, so qr 75 n positions in
   all; and n rows of blocks' starts. A launch of a step that resumes runs at
   most the limits' [steps] of the double-shift sweeps, and the launches it
   stops are reserved too. *)
let ms_qr c ~nb ~n ~vectors ~step_words =
  let f = c.f in
  (* H cleared below its subdiagonal, a thread an element, so that no launch of
     the QR carries a pass over n² elements. *)
  (let k = pick f K.(Sp_eig_clear_f32, Sp_eig_clear_c64) in
   elementwise c k (step_words ~z:false k) ~first:K.sp_eig_first
     ~last:K.sp_eig_count
     ~count:(nb * n * n)
     ~bytes:f.t ~links:Plan.read_links);
  let {
    k;
    shared;
    epoch;
    rows;
    bytes;
    window;
    aed;
    position;
    row;
    largest;
    room;
  } =
    ms_size c ~nb ~n ~vectors
  in
  if room <= largest then raise Decline;
  let kd = pick f K.(Sp_eig_drain_f32, Sp_eig_drain_c64) in
  let allowance =
    let share = c.lim.schur.allowance in
    if share >= 1. then room
    else
      Int.min room
        (Int.max (2 * largest) (Float.to_int (share *. Float.of_int room)))
  in
  let cap = log_cap f n in
  let per_stop = Int.min (16 * epoch) (Int.min 256 ((cap - 1024) / 64)) in
  let m = Int.max 10 n in
  let sweeps = c.lim.schur.ms_sweeps * (cdiv m 16 + 10) in
  let shifts = c.lim.schur.ms_shifts * m * (m + 186) in
  let swept = Int.min (shifts / 2) (sweeps * n) + (32 * sweeps) in
  let aeds = sweeps + m in
  let charges =
    cdiv (swept * window) 16
    + (swept / 2) + (aeds * aed)
    + (c.lim.qr * 75 * n * position)
    + (n * row)
  in
  (* A launch that stops at [q] double-shift sweeps ran [q] of the small blocks'
     at most qr max(10, j) each, qr 10 n in all. *)
  let q = Int.min c.lim.steps max_links in
  let stepped = if q < max_links then cdiv (c.lim.qr * 10 * n) q else 0 in
  let launches =
    cdiv charges (allowance - largest)
    + cdiv swept per_stop + aeds + sweeps + stepped + 1
  in
  (* A drain's thread walks the log: each entry's header fetched and tested, and
     for an entry it takes, its operands read; then the terms of at most the
     factors' 1024 elements of each of epoch + 1 windows, the windows' worth of
     [epoch] times 16 shifts and one window of fewer. Its fetches are charged at
     the drain's resident groups a core. *)
  let resident = resident c kd 0 in
  let terms = Int.min cap (1024 * (epoch + 1)) in
  let entry = 2 + (resident * Plan.fetch_links) + Plan.read_links in
  let walk = (ms_logn * entry) + (terms * term_links c ~resident) in
  let outputs = Int.min n (32 * (epoch + 1)) in
  for _ = 1 to launches do
    let l = step_words ~z:true k in
    set l K.sp_eig_q q;
    set l K.sp_eig_epoch epoch;
    set l K.sp_eig_allow allowance;
    set l K.sp_eig_win window;
    set l K.sp_eig_aed aed;
    set l K.sp_eig_pos position;
    set l K.sp_eig_row row;
    eig_step c k l ~nb ~shared ~chain:allowance ~bytes;
    elementwise c kd (step_words ~z:true kd) ~first:K.sp_eig_first
      ~last:K.sp_eig_count
      ~count:(nb * rows * n)
      ~bytes:(2 * outputs * f.t)
      ~links:walk
  done

(* w, and v where given, of the [nb] n x n matrices at [a]: one group a matrix,
   from the load to w; the QR iteration in slices of [q] sweeps, as many as the
   limit's 30 max(10, n) sweeps need, to order 75, and past it by the multishift
   QR; and where given, the counts of the stops that ended each matrix's
   multishift launches into [ends]. *)
let eig_run c ~a ~w ~v ~ends ~nb ~n =
  let f = c.f in
  let vectors = Option.is_some v in
  let lay = eig_layout f n ~vectors in
  let per = lay.per in
  let wsp = ws c (nb * per) in
  let nn = n * n in
  let vp = Option.map (of_array c) v in
  let step_words ~z k =
    eig_words c k ~a:None ~w:None ~v:(if z then vp else None) ~wsp ~n ~per
  in
  balance c ~a ~v:vp ~wsp ~nb ~n ~per;
  hessenberg c ~wsp ~nb ~n ~lay;
  Option.iter (fun v -> orghr c ~z:(z_of c v ~n) ~wsp ~nb ~n ~lay) v;
  (if n > 75 then ms_qr c ~nb ~n ~vectors ~step_words
   else
     let k = pick f K.(Sp_eig_qr_f32, Sp_eig_qr_c64) in
     let sweep = sweep_links c ~n ~vectors in
     let wave = Int.min nb (resident c k 0 * Plan.cores c.gpu) in
     let bytes = (if vectors then 5 else 4) * nn * f.t in
     (* The estimate the launch's steps make of one wave, so that a slice that
        fits here fits there. *)
     let fits q =
       fits c k ~shared:0 ~groups:wave
         (busy ~threads:K.sp_half ~bytes ~chain:(q * sweep) wave)
     in
     let limit = c.lim.qr * Int.max 10 n in
     let q = most ~fits (Int.max 1 limit) in
     let q = Int.min q c.lim.steps in
     for _ = 1 to Int.max 1 (cdiv limit q) do
       let l = step_words ~z:true k in
       set l K.sp_eig_q q;
       eig_step c k l ~nb ~shared:0 ~chain:(q * sweep) ~bytes
     done);
  (let k = pick f K.(Sp_eig_w_f32, Sp_eig_w_c64) in
   let l = eig_words c k ~a:None ~w:(Some w) ~v:None ~wsp ~n ~per in
   Option.iter (fun e -> address l K.sp_eig_ends e ~write:true) ends;
   eig_step c k l ~nb ~shared:0
     ~chain:(pass n ~ops:8 + (3 * barrier_links))
     ~bytes:(4 * n * 8));
  Option.iter
    (fun v -> eig_vectors c ~v:(of_array c v) ~z:(z_of c v ~n) ~wsp ~nb ~n ~lay)
    v

(* Calls *)

(* [x]'s [nb] matrices of [rows] x [cols] as a C-contiguous place: [x] itself
   where it is C-contiguous, else its copy in the workspace: by the
   contraction's, which flushes subnormal elements as the routines read them, or
   by a move of its bits where its batch axes merge into no one axis. *)
let source c (x : O.operand) ~nb ~rows ~cols =
  let l = x.layout in
  if L.is_contiguous l then of_array c x
  else
    match O.batch_stride l with
    | None -> (Plan.workspace c.b, Moves.pack c.b (Moves.site c.b x))
    | Some stride ->
        let r = L.rank l in
        let shape = Iarray.of_array [| nb; rows; cols |] in
        let strides =
          Iarray.of_array [| stride; L.stride l (r - 2); L.stride l (r - 1) |]
        in
        let src = L.v ~offset:(L.offset l) ~strides shape in
        let dst =
          L.v ~offset:0
            ~strides:(Iarray.of_array [| rows * cols; cols; 1 |])
            shape
        in
        let ((_, at) as place) = ws c (nb * rows * cols * c.f.t) in
        Contract.copy c.b
          ~src:(Contract.operand x.buffer x.dtype src)
          ~dst:(Contract.work ~at x.dtype dst);
        place

(* Plans [body c] of the operand [x]'s format, or declines a format the family
   has no arithmetic for, or a call one of whose units passes the budget. *)
let routine ~gpu (x : O.operand) body =
  match fmt_of x with
  | None -> Error A.Declined
  | Some f -> (
      let c = { b = Plan.make ~gpu; f; lim = Atomic.get limits; gpu } in
      match body c with
      | () -> Ok (Plan.finish_some ~most:8 c.b)
      | exception (Decline | Contract.Decline | Moves.Over_budget) ->
          Error A.Declined)

(* Each routine's operands: its destinations, then its load. *)

let eigh ~gpu (xs : O.t) =
  let x = xs.loads.(0) and w = xs.dsts.(0) in
  let v = if Array.length xs.dsts > 1 then Some xs.dsts.(1) else None in
  let nb = batch_of x and n, _ = dims x in
  if nb = 0 || n = 0 then Ok None
  else
    routine ~gpu x @@ fun c ->
    let a = source c x ~nb ~rows:n ~cols:n in
    let w = of_array c w and v = Option.map (of_array c) v in
    if n <= K.sp_jacobi then eigh_jacobi c ~a ~w ~v ~nb ~n
    else eigh_large c ~a ~w ~v ~nb ~n

let svd_of_facts ~gpu ~s ?vectors x =
  let nb = batch_of x and m, n = dims x in
  let k = Int.min m n in
  if nb = 0 then Ok None
  else
    let uc, vr =
      match vectors with
      | None -> (0, 0)
      | Some (u, vh) -> (snd (dims u), fst (dims vh))
    in
    (* Where k = 0, s holds nothing and the factors are identities: the call
       names neither a nor s, so that its submission binds only what its
       launches use. *)
    routine ~gpu x @@ fun c ->
    if k = 0 then
      (* An empty factor names no slot: a plan's slots are each some
         launch's. *)
      let identity x ~r ~cols =
        if nb * r * cols > 0 then eye c (of_array c x) ~nb ~r ~cols
      in
      Option.iter
        (fun (u, vh) ->
          identity u ~r:m ~cols:uc;
          identity vh ~r:vr ~cols:n)
        vectors
    else if m <= K.sp_jacobi && n <= K.sp_jacobi then
      svd_jacobi c
        ~a:(source c x ~nb ~rows:m ~cols:n)
        ~s:(of_array c s)
        ~vectors:
          (Option.map (fun (u, vh) -> (of_array c u, of_array c vh)) vectors)
        ~nb ~m ~n ~uc ~vr
    else
      svd_large c
        ~a:(source c x ~nb ~rows:m ~cols:n)
        ~s:(of_array c s) ~vectors ~nb ~m ~n

let svd ~gpu (xs : O.t) =
  let vectors =
    if Array.length xs.dsts > 1 then Some (xs.dsts.(1), xs.dsts.(2)) else None
  in
  svd_of_facts ~gpu ~s:xs.dsts.(0) ?vectors xs.loads.(0)

let eig_of_facts ~gpu ~w ?v ?ends x =
  let nb = batch_of x and n, _ = dims x in
  if nb = 0 || n = 0 then Ok None
  else
    routine ~gpu x @@ fun c ->
    eig_run c
      ~a:(source c x ~nb ~rows:n ~cols:n)
      ~w:(of_array c w) ~v
      ~ends:(Option.map (of_array c) ends)
      ~nb ~n

let eig ~gpu (xs : O.t) =
  let v = if Array.length xs.dsts > 1 then Some xs.dsts.(1) else None in
  let ends = if Array.length xs.dsts > 2 then Some xs.dsts.(2) else None in
  eig_of_facts ~gpu ~w:xs.dsts.(0) ?v ?ends xs.loads.(0)
