(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The factorisations' laws the suites of nx.cpu, nx.cuda and nx.amd
   share: each result against its defining relation within the bound its
   library states, by residuals computed in double-double, and the same
   bits under every layout of the same values. *)

open Windtrap
open Nx_array_gen
module A = Nx_array
module D = Nx_array.Dtype
module M = Nx_array.Move
module Support = Nx_kernels_support
open Linalg_cases

(* A library's bounds, as the counts [k] of its [γ(k)] and [ε(k)]: for
   Cholesky of order [n], for LU of [k = min m n], for a solve of order
   [n]; the absolute term of eigh's and svd's values alone for [k]
   operations, times [2^e]; and whether eig's vectors have an element of
   largest magnitude positive on real matrices too. *)
type bounds = {
  cholesky : int -> int;
  lu : int -> int;
  solve : int -> int;
  alone : e:int -> D.any -> int -> float;
  positive : bool;
}

(* The dtype's unit roundoff. *)
let unit_roundoff (D.Any dt) =
  match dt with D.Float32 | D.Complex64 -> 0x1p-24 | _ -> 0x1p-53

(* γ(k) = k u / (1 − k u), for [k] operations, twice as many on complex
   numbers, as nx_cpu.mli states the bounds. *)
let gamma dt k =
  let k = if is_complex dt then 2 * k else k in
  let ku = float_of_int k *. unit_roundoff dt in
  ku /. (1. -. ku)

(* ε(k) = k η, [k] doubled on complex numbers: what underflow adds to the
   bounds, times [2^e]. η is the dtype's least positive subnormal, or its least
   normal number where the library flushes [underflow]. *)
let epsilon ?(e = 0) ~underflow dt k =
  let k = if is_complex dt then 2 * k else k in
  let eta =
    match (dt, underflow) with
    | D.Any (D.Float32 | D.Complex64), Support.Flush -> -126
    | D.Any (D.Float32 | D.Complex64), Support.Gradual -> -149
    | _ -> -1074
  in
  float_of_int k *. Float.ldexp 1. (eta + e)

(* Whether [b] computes on [c]'s operands as a′ = 0: a [Subnormal] draw lies
   wholly below the least normal number, which a backend that flushes reads as
   zeros of their signs at float32 and complex64. *)
let zeroed (b : Support.backend) c =
  match (c.dt, b.underflow, c.scale) with
  | D.Any (D.Float32 | D.Complex64), Support.Flush, Subnormal -> true
  | _ -> false

(* Values *)

(* [x]'s values laid out another way: C-contiguous, a copy whose last two
   axes are swapped in memory viewed back through a permutation, every
   other element of a copy twice as wide, the first half of each row of a
   copy twice as wide, or a copy whose columns lie in reverse viewed back
   through a negative stride. *)
let laid_out how (A.Any x) =
  let s = L.shape (A.layout x) in
  let r = Iarray.length s in
  let into y =
    A.transfer ~src:x ~dst:y;
    A.Any y
  in
  match how with
  | Contiguous -> A.Any x
  | Transposed ->
      let swap i =
        if i = r - 2 then r - 1 else if i = r - 1 then r - 2 else i
      in
      let perm = Array.init r swap in
      let shape = Iarray.init r (fun i -> Iarray.get s perm.(i)) in
      let t = A.create Rig.host (A.dtype x) shape in
      into (Option.get (A.move (M.Permute (Iarray.of_array perm)) t))
  | Stepped ->
      let wide = Iarray.mapi (fun i d -> if i = r - 1 then 2 * d else d) s in
      let w = A.create Rig.host (A.dtype x) wide in
      let range i d =
        { M.start = 0; count = d; step = (if i = r - 1 then 2 else 1) }
      in
      let ranges = Iarray.mapi range s in
      into (Option.get (A.move (M.Slice ranges) w))
  | Padded ->
      let wide = Iarray.mapi (fun i d -> if i = r - 1 then 2 * d else d) s in
      let w = A.create Rig.host (A.dtype x) wide in
      let range _ d = { M.start = 0; count = d; step = 1 } in
      let ranges = Iarray.mapi range s in
      into (Option.get (A.move (M.Slice ranges) w))
  | Reversed ->
      let t = A.create Rig.host (A.dtype x) s in
      let range i d =
        if i = r - 1 && d > 0 then { M.start = d - 1; count = d; step = -1 }
        else { M.start = 0; count = d; step = 1 }
      in
      let ranges = Iarray.mapi range s in
      into (Option.get (A.move (M.Slice ranges) t))

(* Double-double sums *)

(* A sum held as an unevaluated pair, exact to about 2^-106 of its terms'
   magnitudes: products by TwoProd, additions by TwoSum. *)
type dd = { mutable hi : float; mutable lo : float }

let dd () = { hi = 0.; lo = 0. }

let[@inline] add s x =
  let t = s.hi +. x in
  let e =
    if Float.abs s.hi >= Float.abs x then s.hi -. t +. x else x -. t +. s.hi
  in
  s.hi <- t;
  s.lo <- s.lo +. e

let[@inline] add_prod s a b =
  let p = a *. b in
  add s p;
  s.lo <- s.lo +. Float.fma a b (-.p)

(* Σ x·y over complex pairs, y conjugated under [conj]: its real and
   imaginary parts. A pair of reals adds its one product: the other three
   are zeros, which leave a sum's value as it is. *)
type sum = { re : dd; im : dd }

let sum () = { re = dd (); im = dd () }

let[@inline] cprod s xr xi yr yi =
  if xi = 0. && yi = 0. then add_prod s.re xr yr
  else begin
    add_prod s.re xr yr;
    add_prod s.re (-.xi) yi;
    add_prod s.im xr yi;
    add_prod s.im xi yr
  end

let[@inline] add_cprod s (x : Complex.t) (y : Complex.t) =
  cprod s x.re x.im y.re y.im

let[@inline] add_cprod_conj s (x : Complex.t) (y : Complex.t) =
  cprod s x.re x.im y.re (-.y.im)

(* [s] minus [x y], [y] conjugated in [sub_cprod_conj]. *)
let[@inline] sub_cprod s (x : Complex.t) (y : Complex.t) =
  cprod s (-.x.re) (-.x.im) y.re y.im

let[@inline] sub_cprod_conj s (x : Complex.t) (y : Complex.t) =
  cprod s (-.x.re) (-.x.im) y.re (-.y.im)

let total s = { Complex.re = s.re.hi +. s.re.lo; im = s.im.hi +. s.im.lo }

(* {!total}'s modulus and its square, with no Complex.t made. *)
let[@inline] total_norm s = Float.hypot (s.re.hi +. s.re.lo) (s.im.hi +. s.im.lo)

let[@inline] total_norm2 s =
  let re = s.re.hi +. s.re.lo and im = s.im.hi +. s.im.lo in
  (re *. re) +. (im *. im)

(* Draws *)

(* Element (i, j) of matrix [b] of the [rows] × [cols] matrices [v]. *)
let at v ~rows ~cols b i j = v.((((b * rows) + i) * cols) + j)

(* Defining relations *)

(* The worst ratio, over the elements, of a residual to its bound, and where it
   is. *)
type worst = { mutable ratio : float; mutable where : string }

let[@inline] worse w ~bound ~residual where =
  let q =
    if Float.is_nan residual then infinity
    else if bound = 0. then if residual = 0. then 0. else infinity
    else residual /. bound
  in
  if q > w.ratio then begin
    w.ratio <- q;
    w.where <- where ()
  end

let check_worst w = at_most ~msg:w.where float_exact ~than:1. w.ratio

(* L Lᴴ = a + Δ with |Δ_ij| <= γ(c) (|L| |Lᴴ|)_ij + ε(c) (1 + L_jj), c the
   library's count for order n, over the lower triangle, the other triangle +0,
   the diagonal real and positive. A subnormal a is checked as 2^2e a = (2^e L)
   (2^e L)ᴴ; read as a′ = 0, it is not definite, so NaN. *)
let law_cholesky bounds (b : Support.backend) c =
  let x = cholesky_operand c in
  match run b (Cholesky Lower) [| laid_out c.how x |] with
  | None -> ()
  | Some y when zeroed b c ->
      equal ~msg:"numbers in the factor of a′ = 0" int 0
        (numbers c.dt (values y.(0)))
  | Some y ->
      let e = (down ~bits:definite_bits c + 1) / 2 in
      let a = up (2 * e) (values x) and l = up e (values y.(0)) in
      let n = c.n in
      let w = { ratio = 0.; where = "" } in
      let k = bounds.cholesky n in
      let g = gamma c.dt k
      and h = epsilon ~underflow:b.underflow ~e:(2 * e) c.dt k in
      for m = 0 to count c - 1 do
        for i = 0 to n - 1 do
          for j = 0 to n - 1 do
            let lij = at l ~rows:n ~cols:n m i j in
            if j > i then
              equal ~msg:"the upper triangle" (pair int64 int64) (0L, 0L)
                (Int64.bits_of_float lij.re, Int64.bits_of_float lij.im)
            else if i = j then begin
              equal ~msg:"the diagonal is real" int64 0L
                (Int64.bits_of_float lij.im);
              greater ~msg:"the diagonal is positive" float_exact ~than:0.
                lij.re
            end
            else ();
            if j <= i then begin
              let s = sum () and bound = dd () in
              add s.re (at a ~rows:n ~cols:n m i j).re;
              if i <> j then add s.im (at a ~rows:n ~cols:n m i j).im;
              for p = 0 to j do
                let lip = at l ~rows:n ~cols:n m i p
                and ljp = at l ~rows:n ~cols:n m j p in
                sub_cprod_conj s lip ljp;
                add_prod bound (Complex.norm lip) (Complex.norm ljp)
              done;
              let ljj = (at l ~rows:n ~cols:n m j j).re in
              let h = h *. (1. +. Float.ldexp ljj (-e)) in
              worse w
                ~bound:((g *. bound.hi) +. h)
                ~residual:(total_norm s)
                (fun () -> Printf.sprintf "matrix %d, element (%d, %d)" m i j)
            end
          done
        done
      done;
      check_worst w

(* The Upper factor is the Lower one's conjugate transpose, bit for bit: its
   diagonal the same, [+0] below it. Read as a′ = 0, it is NaN. *)
let law_upper (b : Support.backend) c =
  let x = cholesky_operand c in
  if zeroed b c then
    match run b (Cholesky Upper) [| x |] with
    | Some u ->
        equal ~msg:"numbers in the Upper factor of a′ = 0" int 0
          (numbers c.dt (values u.(0)))
    | None -> ()
  else
    match (run b (Cholesky Lower) [| x |], run b (Cholesky Upper) [| x |]) with
    | Some l, Some u ->
        let n = c.n and l = values l.(0) in
        let lh =
          Array.init (Array.length l) (fun k ->
              let m = k / (n * n) and i = k / n mod n and j = k mod n in
              if j > i then Complex.conj (at l ~rows:n ~cols:n m j i)
              else if i = j then at l ~rows:n ~cols:n m i i
              else Complex.zero)
        in
        equal same_bits (bits (of_values c.dt (square c) lh)) (bits u.(0))
    | _ -> ()

(* (op(a) + Δ) x = b + δ with |Δ| <= γ(c) |op(a)| and
   |δ_i| <= ε(c) (1 + |op(a)_ii|) per column, c the library's count, op(a) the triangle read,
   transposed and conjugated under [adjoint], ones on its diagonal under
   [unit_diagonal]. A subnormal b is checked with b and x times 2^d. *)
let law_solve bounds (b : Support.backend) c =
  let ops = solve_operands c in
  match run b (solve c) [| laid_out c.how ops.(0); ops.(1) |] with
  | None -> ()
  | Some y ->
      let d = down c in
      let a = values ops.(0) and rhs = up d (values ops.(1)) in
      let x = up d (values y.(0)) and n = c.n and r = c.r in
      let upper = c.triangle = Upper <> c.adjoint in
      let op m i p =
        if i = p && c.unit_diagonal then Complex.one
        else if c.adjoint then Complex.conj (at a ~rows:n ~cols:n m p i)
        else at a ~rows:n ~cols:n m i p
      in
      let w = { ratio = 0.; where = "" } in
      let k = bounds.solve n in
      let g = gamma c.dt k and h = epsilon ~underflow:b.underflow ~e:d c.dt k in
      for m = 0 to count c - 1 do
        for i = 0 to n - 1 do
          let h = h *. (1. +. Complex.norm (op m i i)) in
          for j = 0 to r - 1 do
            let s = sum () and bound = dd () in
            let bij = at rhs ~rows:n ~cols:r m i j in
            add s.re bij.re;
            add s.im bij.im;
            let lo, hi = if upper then (i, n - 1) else (0, i) in
            for p = lo to hi do
              let aip = op m i p and xpj = at x ~rows:n ~cols:r m p j in
              sub_cprod s aip xpj;
              add_prod bound (Complex.norm aip) (Complex.norm xpj)
            done;
            worse w
              ~bound:((g *. bound.hi) +. h)
              ~residual:(total_norm s)
              (fun () -> Printf.sprintf "matrix %d, element (%d, %d)" m i j)
          done
        done
      done;
      check_worst w

(* L U = P a + Δ with |Δ_ij| <= γ(c) (|L| |U|)_ij + ε(c) (1 + |U_pp|), c the
   library's count for k,
   p = min(i, j), L unit lower triangular and of magnitude at most 1 on
   reals, the interchanges [pivots] giving [perm], and no NaN from
   numbers. A subnormal a is checked as L (2^d U) = P (2^d a). *)
let law_lu bounds (b : Support.backend) c =
  let cols, x = lu_operand c in
  match run b Lu [| laid_out c.how x |] with
  | None -> ()
  | Some y ->
      let d = down c and m = c.n and n = cols in
      let a = up d (values x) in
      let lu =
        Array.mapi
          (fun p v -> if p / n mod m <= p mod n then ldexp d v else v)
          (values y.(0))
      in
      let piv = int64s y.(1) and perm = int64s y.(2) in
      let k = min m n in
      let w = { ratio = 0.; where = "" } in
      let g = gamma c.dt (bounds.lu k)
      and h = epsilon ~underflow:b.underflow ~e:d c.dt (bounds.lu k) in
      equal ~msg:"numbers" int (numbers c.dt a) (numbers c.dt lu);
      for t = 0 to count c - 1 do
        let p = Array.init m Fun.id in
        for j = 0 to k - 1 do
          let q = piv.((t * k) + j) in
          if q < j || q >= m then failf "pivot %d at step %d" q j;
          let s = p.(j) in
          p.(j) <- p.(q);
          p.(q) <- s
        done;
        equal ~msg:"perm follows pivots" (array int) p
          (Array.sub perm (t * m) m);
        let l i q =
          if i = q then Complex.one
          else if q < i then at lu ~rows:m ~cols:n t i q
          else Complex.zero
        in
        for i = 0 to m - 1 do
          for j = 0 to n - 1 do
            if j < i && j < k && not (is_complex c.dt) then
              at_most ~msg:"|L| <= 1" float_exact ~than:1.
                (Nx_array_support.complex_gap
                   (at lu ~rows:m ~cols:n t i j)
                   Complex.zero);
            let s = sum () and bound = dd () in
            let pa = at a ~rows:m ~cols:n t p.(i) j in
            add s.re pa.re;
            add s.im pa.im;
            for q = 0 to min (min i j) (k - 1) do
              let liq = l i q and uqj = at lu ~rows:m ~cols:n t q j in
              sub_cprod s liq uqj;
              add_prod bound (Complex.norm liq) (Complex.norm uqj)
            done;
            let p = min i j in
            let upp = Complex.norm (at lu ~rows:m ~cols:n t p p) in
            let h = h *. (1. +. Float.ldexp upp (-d)) in
            worse w
              ~bound:((g *. bound.hi) +. h)
              ~residual:(total_norm s)
              (fun () -> Printf.sprintf "matrix %d, element (%d, %d)" t i j)
          done
        done
      done;
      check_worst w

(* check_qr's sums at float32 and complex64, in doubles, for the
   [count] matrices of [m] x [n] of [a] and [r], q of [qc] columns, each
   as its real and imaginary parts: the worst of each column's residual
   ‖a_j − q r_j‖ against [bound ‖a_j‖], and of each element of qᴴq − I
   against [g], into [w].

   Every operand is a float32 value times a power of two, so a product
   of two is exact in a double, and a part of a sum of N such terms errs
   by at most γ'(N − 1) T, γ' the γ of the double's unit roundoff and T
   the sum of the magnitudes of its terms (recursive summation). T itself
   is computed from exact products and errs by at most γ'(2N) T, so
   E = γ'(3N) T computed bounds an element's error, both parts together.
   A column's residual is then at most its norm computed, times
   1 + γ'(2m + 8) for the squares, their sum and the square root, plus
   its elements' E; an element of qᴴq − I at most its magnitude, times
   1 + γ'(2) for hypot's rounding, plus E.
   Each check takes those upper bounds, about 2^-29 of the float32 bound
   they meet, as a double-double sum's would be smaller still at several
   times the cost. *)
let plain_qr ~bound ~g ~count ~m ~n ~qc ~w (ar, ai) (qr, qi) (rr, ri) =
  let gd k = gamma (D.Any D.Float64) k in
  for t = 0 to count - 1 do
    (* r is zero below its diagonal: column j of q r sums its first
       j + 1 products. *)
    for j = 0 to n - 1 do
      let ps = Int.min j (qc - 1) + 1 in
      let e = gd (3 * ((2 * ps) + 1)) in
      let res = ref 0. and norm = ref 0. and err = ref 0. in
      for i = 0 to m - 1 do
        let x = (((t * m) + i) * n) + j in
        let sr = ref ar.(x) and si = ref ai.(x) in
        let mag = ref (Float.abs ar.(x) +. Float.abs ai.(x)) in
        for p = 0 to ps - 1 do
          let y = (((t * m) + i) * qc) + p and z = (((t * qc) + p) * n) + j in
          let a = qr.(y) and b = qi.(y) and c = rr.(z) and d = ri.(z) in
          sr := !sr -. (a *. c) +. (b *. d);
          si := !si -. (a *. d) -. (b *. c);
          mag :=
            !mag +. Float.abs (a *. c) +. Float.abs (b *. d)
            +. Float.abs (a *. d) +. Float.abs (b *. c)
        done;
        res := !res +. (!sr *. !sr) +. (!si *. !si);
        norm := !norm +. (ar.(x) *. ar.(x)) +. (ai.(x) *. ai.(x));
        err := !err +. (e *. !mag)
      done;
      worse w ~bound:(bound (sqrt !norm))
        ~residual:((sqrt !res *. (1. +. gd ((2 * m) + 8))) +. !err)
        (fun () -> Printf.sprintf "matrix %d, column %d of a - q r" t j)
    done;
    (* qᴴq − I is Hermitian: its lower triangle bounds every element. *)
    let e = gd (3 * ((2 * m) + 1)) in
    for i = 0 to qc - 1 do
      for j = 0 to i do
        let sr = ref (if i = j then -1. else 0.) and si = ref 0. in
        let mag = ref (if i = j then 1. else 0.) in
        for p = 0 to m - 1 do
          let y = (((t * m) + p) * qc) + j and z = (((t * m) + p) * qc) + i in
          let a = qr.(y) and b = qi.(y) and c = qr.(z) and d = -.qi.(z) in
          sr := !sr +. (a *. c) -. (b *. d);
          si := !si +. (a *. d) +. (b *. c);
          mag :=
            !mag +. Float.abs (a *. c) +. Float.abs (b *. d)
            +. Float.abs (a *. d) +. Float.abs (b *. c)
        done;
        worse w ~bound:g
          ~residual:((Float.hypot !sr !si *. (1. +. gd 2)) +. (e *. !mag))
          (fun () ->
            Printf.sprintf "matrix %d, element (%d, %d) of qᴴq - I" t i j)
      done
    done
  done

(* check_qr's sums at float64 and complex128, in double-double: their
   rounding is about 2^-106 of their terms, far below the bounds. *)
let wide_qr ~bound ~g ~count ~m ~n ~qc ~w a q r =
  for t = 0 to count - 1 do
    (* r is zero below its diagonal: column j of q r sums its first
       j + 1 products. *)
    for j = 0 to n - 1 do
      let res = ref 0. and norm = ref 0. in
      for i = 0 to m - 1 do
        let s = sum () in
        let (aij : Complex.t) = at a ~rows:m ~cols:n t i j in
        add s.re aij.re;
        add s.im aij.im;
        for p = 0 to min j (qc - 1) do
          sub_cprod s
            (at q ~rows:m ~cols:qc t i p)
            (at r ~rows:qc ~cols:n t p j)
        done;
        res := !res +. total_norm2 s;
        norm := !norm +. Complex.norm2 aij
      done;
      worse w
        ~bound:(bound (sqrt !norm))
        ~residual:(sqrt !res)
        (fun () -> Printf.sprintf "matrix %d, column %d of a - q r" t j)
    done;
    (* qᴴq − I is Hermitian: its lower triangle bounds every element. *)
    for i = 0 to qc - 1 do
      for j = 0 to i do
        let s = sum () in
        if i = j then add s.re (-1.);
        for p = 0 to m - 1 do
          add_cprod_conj s
            (at q ~rows:m ~cols:qc t p j)
            (at q ~rows:m ~cols:qc t p i)
        done;
        worse w ~bound:g ~residual:(total_norm s) (fun () ->
            Printf.sprintf "matrix %d, element (%d, %d) of qᴴq - I" t i j)
      done
    done
  done

(* a = q r with, per column, ‖a_j − q r_j‖ <= g ‖a_j‖ + √m h; each element of
   qᴴq − I at most g, g = γ(k(2m + 10)) and h = ε(k(2m + 10)); r +0 below its
   diagonal and real on it, for the [count] matrices of [m] × [n] of [a], q of
   [qc] columns. [a] and [r] are scaled by 2^e. *)
let check_qr ~underflow dt ~e ~count ~m ~n ~qc (a : Complex.t array)
    (q : Complex.t array) (r : Complex.t array) =
  let g = gamma dt (min m n * ((2 * m) + 10)) in
  let h = epsilon ~underflow ~e dt (min m n * ((2 * m) + 10)) in
  let w = { ratio = 0.; where = "" } in
  let bound norm = (g *. norm) +. (sqrt (float_of_int m) *. h) in
  for t = 0 to count - 1 do
    for i = 0 to qc - 1 do
      for j = 0 to n - 1 do
        if j < i then
          equal ~msg:"r below its diagonal" (pair int64 int64) (0L, 0L)
            (let v = at r ~rows:qc ~cols:n t i j in
             (Int64.bits_of_float v.re, Int64.bits_of_float v.im));
        (* Real: a zero imaginary part of either sign, as an operand's
           −0 passes through a reflector that leaves it. *)
        if j = i then
          equal ~msg:"r's diagonal is real"
            (Testable.make
               ~pp:(fun ppf x -> Format.fprintf ppf "%h" x)
               ~equal:( = ))
            0. (at r ~rows:qc ~cols:n t i j).im
      done
    done
  done;
  (* A QR of no reflector has a bound of 0: q is exactly I, which plain
     sums, bounded only to within their error, cannot show. *)
  (match dt with
  | D.Any (D.Float32 | D.Complex64) when g > 0. ->
      let parts v =
        ( Array.map (fun (c : Complex.t) -> c.re) v,
          Array.map (fun (c : Complex.t) -> c.im) v )
      in
      plain_qr ~bound ~g ~count ~m ~n ~qc ~w (parts a) (parts q) (parts r)
  | _ -> wide_qr ~bound ~g ~count ~m ~n ~qc ~w a q r);
  check_worst w

(* qr's results meet check_qr's relations, reduced or complete. A subnormal
   a is checked as 2^d a = q (2^d r). *)
let law_qr (b : Support.backend) c =
  let cols, x = lu_operand c in
  let f = factors c in
  match run b (Qr f) [| laid_out c.how x |] with
  | None -> ()
  | Some y ->
      let d = down c and m = c.n and n = cols in
      let qc = if f = Complete then m else min m n in
      check_qr ~underflow:b.underflow c.dt ~e:d ~count:(count c) ~m ~n ~qc
        (up d (values x))
        (values y.(0))
        (up d (values y.(1)))

(* A pivot whose reciprocal is subnormal, past 2^1022 in float64 and
   2^126 in float32: the 2 × 1 matrix [p; x]'s L meets its bound at k = 1. *)
let test_huge_pivot bounds (b : Support.backend) () =
  let lu dt p x =
    let a = [| { Complex.re = p; im = 0. }; { Complex.re = x; im = 0. } |] in
    match run b Lu [| of_values dt [| 2; 1 |] a |] with
    | None -> ()
    | Some y ->
        let v = values y.(0) in
        let u = v.(0).re and l = v.(1).re in
        (* An infinite [l u] beside the finite [x] would make the bound it
           scales infinite: it is no part of the bound. *)
        let lu = Float.abs (l *. u) in
        let lu = if Float.is_finite lu then lu else 0. in
        at_most ~msg:"|l u - x|" float_exact
          ~than:(gamma dt (bounds.lu 1) *. lu)
          (Nx_array_support.gap (Float.fma l u (-.x)) 0.)
  in
  lu D.(Any Float64) 0x1.8p1023 (-0x1.2000ce6d1d565p+1022);
  lu D.(Any Float32) 0x1.8p127 (-0x1.2000cep+126)

(* Layouts: a matrix through another layout, or one matrix broadcast across
   the batch, gives the bits its contiguous copy gives. A case makes all its
   calls before it reads any result, so that the device runs them without a
   round trip between. *)
let law_layouts (b : Support.backend) c =
  (* The routine [r] on [ops] and on [ops'], then the check of their results
     by [f]. *)
  let pair r ops ops' f =
    match (run b r ops, run b r ops') with
    | Some y, Some z -> fun () -> f y z
    | _ -> fun () -> ()
  in
  let same msg y z = equal ~msg same_bits (bits y) (bits z) in
  let on (A.Any x) = A.Any (Support.on b x) in
  let laid x = [| on (laid_out c.how x) |] in
  let x = cholesky_operand c in
  let laid_x = laid x in
  let (A.Any l) = laid_x.(0) in
  cover "rows further apart than their elements"
    (c.how = Padded && c.n > 1 && Support.gapped (A.layout l));
  let cholesky =
    pair (Cholesky Lower) [| x |] laid_x (fun y z ->
        same "cholesky" y.(0) z.(0))
  in
  let _, x = lu_operand c in
  let lu =
    pair Lu [| x |] (laid x) (fun y z ->
        same "lu" y.(0) z.(0);
        equal ~msg:"lu's pivots" (array int) (int64s y.(1)) (int64s z.(1)))
  in
  let x = eigh_operand c in
  let eigh =
    pair (Eigh true) [| x |] (laid x) (fun y z ->
        same "eigh's w" y.(0) z.(0);
        same "eigh's v" y.(1) z.(1))
  in
  let x = eig_operand c in
  let eig =
    pair (Eig true) [| x |] (laid x) (fun y z ->
        same "eig's w" y.(0) z.(0);
        same "eig's v" y.(1) z.(1))
  in
  let _, _, x = svd_operand c in
  let svd =
    pair
      (Svd (Some (factors c)))
      [| x |] (laid x)
      (fun y z ->
        same "svd's s" y.(0) z.(0);
        same "svd's u" y.(1) z.(1);
        same "svd's vh" y.(2) z.(2))
  in
  let ops = solve_operands c in
  let solved =
    pair (solve c) ops
      [| laid_out c.how ops.(0); ops.(1) |]
      (fun y z -> same "solve" y.(0) z.(0))
  in
  let ops = solve_operands { c with batch = [| 1 |] } in
  let k = 3 in
  let (A.Any a) = ops.(0) in
  let wide = Option.get (A.move (M.Broadcast [| k; c.n; c.n |]) a) in
  let rhs =
    Array.init
      (k * c.n * c.r)
      (fun i -> { Complex.re = float_of_int (i mod 7) -. 3.; im = 0. })
  in
  let bs = of_values c.dt [| k; c.n; c.r |] rhs in
  let copy = A.Any (A.copy wide) in
  let broadcast =
    pair (solve c) [| A.Any wide; bs |] [| copy; bs |] (fun y z ->
        same "a broadcast" y.(0) z.(0))
  in
  List.iter
    (fun check -> check ())
    [ cholesky; lu; eigh; eig; svd; solved; broadcast ]

(* a v = v diag w with ‖a − v diag w vᴴ‖_F <= g ‖a‖_F + h and
   ‖vᴴv − I‖_F <= g, g = γ(16n) and h = ε(16n), for the [count] Hermitian
   matrices of order [n] of [a]; w ascending and real. [a] and [w] are
   scaled by 2^e. *)
let check_eigh ~underflow dt ~e ~count ~n (a : Complex.t array)
    (w : Complex.t array) (v : Complex.t array) =
  let g = gamma dt (16 * n) and h = epsilon ~underflow ~e dt (16 * n) in
  let worst = { ratio = 0.; where = "" } in
  for t = 0 to count - 1 do
    let wt j = w.((t * n) + j) in
    for j = 0 to n - 1 do
      equal ~msg:"w is real" int64 0L (Int64.bits_of_float (wt j).im);
      if j > 0 && not ((wt (j - 1)).re <= (wt j).re) then
        failf "matrix %d: w not ascending at %d" t j
    done;
    (* Both differences are Hermitian: their lower triangles' elements off
       the diagonal count twice. *)
    let res = ref 0. and norm = ref 0. and orth = ref 0. in
    let vw =
      Array.init (n * n) (fun q ->
          let i = q / n and p = q mod n in
          Complex.mul
            (at v ~rows:n ~cols:n t i p)
            { Complex.re = -.(wt p).re; im = 0. })
    in
    for i = 0 to n - 1 do
      for j = 0 to i do
        let aij = at a ~rows:n ~cols:n t i j in
        let s = sum () and o = sum () in
        add s.re aij.re;
        add s.im aij.im;
        if i = j then add o.re (-1.);
        for p = 0 to n - 1 do
          add_cprod_conj s vw.((i * n) + p) (at v ~rows:n ~cols:n t j p);
          add_cprod_conj o
            (at v ~rows:n ~cols:n t p i)
            (at v ~rows:n ~cols:n t p j)
        done;
        let twice = if i = j then 1. else 2. in
        res := !res +. (twice *. total_norm2 s);
        orth := !orth +. (twice *. total_norm2 o);
        norm := !norm +. (twice *. Complex.norm2 aij)
      done
    done;
    worse worst
      ~bound:((g *. sqrt !norm) +. h)
      ~residual:(sqrt !res)
      (fun () -> Printf.sprintf "matrix %d: a - v diag w vᴴ" t);
    worse worst ~bound:g ~residual:(sqrt !orth) (fun () ->
        Printf.sprintf "matrix %d: vᴴv - I" t)
  done;
  check_worst worst

(* check_eigh's relations, for one matrix too large for its n³ steps, on [k]
   elements of each difference drawn by [r], each at most the bound on its
   difference's Frobenius norm. *)
let check_eigh_sampled ~underflow dt ~n ~k r (a : Complex.t array)
    (w : Complex.t array) (v : Complex.t array) =
  let g = gamma dt (16 * n) and h = epsilon ~underflow ~e:0 dt (16 * n) in
  let norm = Array.fold_left (fun m x -> m +. Complex.norm2 x) 0. a in
  let worst = { ratio = 0.; where = "" } in
  for j = 0 to n - 1 do
    equal ~msg:"w is real" int64 0L (Int64.bits_of_float w.(j).im);
    if j > 0 && not (w.(j - 1).re <= w.(j).re) then
      failf "w not ascending at %d" j
  done;
  for _ = 1 to k do
    let i = Random.State.int r n and j = Random.State.int r n in
    let s = sum () and o = sum () in
    add s.re a.((i * n) + j).re;
    add s.im a.((i * n) + j).im;
    if i = j then add o.re (-1.);
    for p = 0 to n - 1 do
      add_cprod_conj s
        (Complex.mul v.((i * n) + p) { Complex.re = -.w.(p).re; im = 0. })
        v.((j * n) + p);
      add_cprod_conj o v.((p * n) + i) v.((p * n) + j)
    done;
    worse worst
      ~bound:((g *. sqrt norm) +. h)
      ~residual:(total_norm s)
      (fun () -> Printf.sprintf "element (%d, %d) of a - v diag w vᴴ" i j);
    worse worst ~bound:g ~residual:(total_norm o) (fun () ->
        Printf.sprintf "element (%d, %d) of vᴴv - I" i j)
  done;
  check_worst worst

(* eigh's results meet check_eigh's relations, and the values alone lie within 2
   (g ‖a‖_F + h) of the vectors' call's, each within g ‖a‖₂ + h of the exact
   ones. *)
let law_eigh bounds (b : Support.backend) c =
  let x = laid_out c.how (eigh_operand c) in
  match (run b (Eigh true) [| x |], run b (Eigh false) [| x |]) with
  | Some y, Some y' ->
      let d = down c and n = c.n in
      let a = up d (values x) and w = up d (values y.(0)) in
      check_eigh ~underflow:b.underflow c.dt ~e:d ~count:(count c) ~n a w
        (values y.(1));
      let w' = up d (values y'.(0)) and g = gamma c.dt (16 * n) in
      let h = bounds.alone ~e:d c.dt (16 * n) in
      let worst = { ratio = 0.; where = "" } in
      for t = 0 to count c - 1 do
        let norm = ref 0. in
        for k = 0 to (n * n) - 1 do
          norm := !norm +. Complex.norm2 a.((t * n * n) + k)
        done;
        for j = 0 to n - 1 do
          let k = (t * n) + j in
          worse worst
            ~bound:(2. *. ((g *. sqrt !norm) +. h))
            ~residual:(Float.abs (w.(k).re -. w'.(k).re))
            (fun () -> Printf.sprintf "matrix %d: eigenvalue %d alone" t j)
        done
      done;
      check_worst worst
  | _ -> ()

(* What check_spectrum checks of the vectors: nothing, their relations,
   or [k] elements of each relation's difference. *)
type vectors_check = Unchecked | Checked | Sampled of int

(* [n] draws of [r] for a reflector of [dt]: complex on complex dtypes. *)
let reflector_draws r dt n =
  Array.init n (fun _ ->
      let re = uniform r in
      { Complex.re; im = (if is_complex dt then uniform r else 0.) })

(* a = H diag λ H of [dt], H the product of the reflectors I − 2 u uᴴ /
   uᴴu of [u] on rows [0, k) and on rows [k, n): Hermitian, its
   eigenvalues [l]'s, its two blocks uncoupled. Element (i, j) of a block
   is λ_i δ_ij − 2 h (λ_i + λ_j) + 4 h Σ λ_p |u_p|² / uᴴu with h = u_i
   conj u_j / uᴴu. *)
let spectral dt ~k ~(u : Complex.t array) l =
  let n = Array.length l in
  let block i = if i < k then 0 else 1 in
  let uu = [| 0.; 0. |] and lu = [| 0.; 0. |] in
  Array.iteri
    (fun i x ->
      let x2 = Complex.norm2 x in
      uu.(block i) <- uu.(block i) +. x2;
      lu.(block i) <- lu.(block i) +. (l.(i) *. x2))
    u;
  let a =
    Array.init (n * n) (fun p ->
        let i = p / n and j = p mod n in
        if block i <> block j then Complex.zero
        else
          let q = block i in
          let h = Complex.mul u.(i) (Complex.conj u.(j)) in
          let s = (-2. *. (l.(i) +. l.(j))) +. (4. *. lu.(q) /. uu.(q)) in
          let d = if i = j then l.(i) else 0. in
          let f = s /. uu.(q) in
          { Complex.re = d +. (f *. h.re); im = f *. h.im })
  in
  of_values dt [| n; n |] a

(* What the large orders check of the bits: agree_bits's of one matrix,
   or of a batch of two. *)
type bits_check = One_matrix | Batch

(* [r]'s results of [x] laid out Transposed, on one thread
   ({!Nx_cpu.one_thread}), have the bits of [y], [r]'s of [x] alone on the
   call's threads. A matrix on one thread runs as a unit of a batch with
   at least the call's threads does. Under [Batch] the operand is a batch
   of two copies of [x], the second at an offset, on the arena the first
   used. *)
let agree_bits (b : Support.backend) check r x y =
  let (A.Any a) = x in
  let s = Iarray.append [| 2 |] (L.shape (A.layout a)) in
  let ops, copies =
    match check with
    | One_matrix -> (x, 1)
    | Batch -> (A.Any (A.copy (Option.get (A.move (M.Broadcast s) a))), 2)
  in
  match Nx_cpu.one_thread (fun () -> run b r [| laid_out Transposed ops |]) with
  | None -> ()
  | Some w ->
      Array.iteri
        (fun j y ->
          let want = bits y in
          let n = Array.length want in
          let got = bits w.(j) in
          for i = 0 to copies - 1 do
            equal
              ~msg:
                (Printf.sprintf "result %d, matrix %d, transposed on one thread"
                   j i)
              same_bits want
              (Array.sub got (i * n) n)
          done)
        y

(* Of spectral's a, the eigenvalues are [l]'s within γ(16n) max |λ|,
   ascending, alone unless [alone] is false and, unless [Unchecked], with
   the vectors, which meet their relations. Under [bits] the last call's
   results agree with agree_bits's. *)
let check_spectrum (b : Support.backend) ?(vectors = Checked) ?(alone = true)
    ?bits dt ~k ~u l =
  let n = Array.length l in
  let x = spectral dt ~k ~u l in
  let l = Array.copy l in
  Array.sort compare l;
  let big = Array.fold_left (fun m x -> Float.max m (Float.abs x)) 0. l in
  let g = gamma dt (16 * n) *. big in
  let spectrum ~msg w =
    let worst = { ratio = 0.; where = "" } in
    Array.iteri
      (fun j x ->
        worse worst ~bound:g
          ~residual:(Float.abs (w.(j).Complex.re -. x))
          (fun () ->
            Printf.sprintf "%s: eigenvalue %d: %h, not %h" msg j w.(j).re x))
      l;
    check_worst worst
  in
  let agree r y = Option.iter (fun c -> agree_bits b c r x y) bits in
  if alone then
    Option.iter
      (fun y ->
        spectrum ~msg:"alone" (values y.(0));
        if vectors = Unchecked then agree (Eigh false) y)
      (run b (Eigh false) [| x |]);
  let relations y =
    match vectors with
    | Unchecked -> ()
    | Checked ->
        check_eigh ~underflow:b.underflow dt ~e:0 ~count:1 ~n (values x)
          (values y.(0))
          (values y.(1))
    | Sampled k ->
        check_eigh_sampled ~underflow:b.underflow dt ~n ~k
          (Random.State.make [| n |])
          (values x)
          (values y.(0))
          (values y.(1))
  in
  if vectors <> Unchecked then
    Option.iter
      (fun y ->
        spectrum ~msg:"with vectors" (values y.(0));
        relations y;
        agree (Eigh true) y)
      (run b (Eigh true) [| x |])

(* λ draws repeats, which a merge of divide and conquer deflates. *)
let law_eigh_spectrum (b : Support.backend) c =
  let n = c.n and r = Random.State.make [| c.seed |] in
  let l = Array.init n (fun _ -> Float.round (8. *. uniform r) /. 8.) in
  let u = reflector_draws r c.dt n in
  check_spectrum b c.dt ~k:(c.seed mod (n + 1)) ~u l

(* Spectra a large order meets: values that repeat, that cluster 2^-30
   apart, which divide and conquer barely separates in float64, or that
   grade over 60 binades. *)
let repeating r _ = Float.round (8. *. uniform r) /. 8.

let clustered r j =
  if j mod 2 = 0 then 1. +. (float_of_int j *. 0x1p-30) else uniform r

let graded r j = Float.copy_sign (Float.ldexp 1. (-(j mod 61))) (uniform r)

(* Of each [(n, dt, λ, vectors, alone, bits)] of [orders], spectral's a of order
   [n] meets check_spectrum, its reflectors drawn from [r]. *)
let check_orders (b : Support.backend) r orders =
  List.iter
    (fun (n, dt, lambda, vectors, alone, bits) ->
      let l = Array.init n lambda and u = reflector_draws r dt n in
      check_spectrum b ~vectors ~alone ?bits dt ~k:(n / 3) ~u l)
    orders

(* [f ()], and where the calling thread's jobs run on several threads, its
   two-stage reductions handed a step of each of [stages] to several. *)
let split_stages ~what stages f =
  let before = List.map Nx_cpu.two_stage_splits stages in
  f ();
  if Nx_cpu.most_threads () > 1 then
    List.iter2
      (fun stage was ->
        let name =
          match stage with
          | Nx_cpu.Band -> "band"
          | Chase -> "chase"
          | Back -> "back-transform"
        in
        greater int
          ~msg:
            (Printf.sprintf "%s: a %s step handed to several threads" what name)
          ~than:was
          (Nx_cpu.two_stage_splits stage))
      stages before

(* The stages a call with or without vectors runs. *)
let stages vectors =
  if vectors = Unchecked then Nx_cpu.[ Band; Chase ]
  else Nx_cpu.[ Band; Chase; Back ]

(* Orders past x86-64's nx.cpu's crossover to the two-stage reduction, from 128
   for values alone of either kind, where the bounds hold as below it; vectors
   take the one-stage reduction, as the order 129 does on arm64. The relations
   are checked whole, and the bits agree whatever the threads and layout, in a
   batch. *)
let eigh_large r =
  D.
    [
      (129, Any Float64, graded r, Checked, true, Some Batch);
      (513, Any Complex128, repeating r, Unchecked, true, Some Batch);
    ]

let test_eigh_large (b : Support.backend) () =
  let r = Random.State.make [| 7 |] in
  check_orders b r (eigh_large r)

(* Under Nx_cpu.with_two_stage 128, the orders above, and the cases that arm64's
   crossovers reach only at larger orders: float64 values alone that repeat,
   from 512 there; and vectors, which x86-64 never takes by default: complex
   ones, from 1024, and real ones, from 2048, at an order whose n − 1 sweeps
   leave Q2's last block of sweeps short. Past 129 the relations are checked on
   sampled elements. The bits agree whatever the threads and layout: of one
   matrix of complex64, and in a batch otherwise. Each order's stages run on
   several threads, as the large orders' do. *)
let test_eigh_two_stage (b : Support.backend) () =
  let split r orders =
    List.iter
      (fun ((n, _, _, vectors, _, _) as order) ->
        split_stages ~what:(Printf.sprintf "order %d" n) (stages vectors)
          (fun () -> check_orders b r [ order ]))
      orders
  in
  Nx_cpu.with_two_stage 128 (fun () ->
      let r = Random.State.make [| 7 |] in
      split r (eigh_large r);
      let r = Random.State.make [| 8 |] in
      split r
        D.
          [
            (257, Any Float64, repeating r, Unchecked, true, Some Batch);
            ( 257,
              Any Complex64,
              clustered r,
              Sampled 256,
              false,
              Some One_matrix );
            (200, Any Float64, repeating r, Sampled 256, false, Some Batch);
          ])

(* svd's bound: γ(16 max (m, n) + 100), the 100 for the bidiagonal
   iteration's test of convergence, which drops an e below
   max(10, min(100, u^-1/8)) u times its neighbours. *)
let svd_bound dt ~m ~n = gamma dt ((16 * max m n) + 100)

(* Its absolute term ε(16 max (m, n) + 100), times 2^e. *)
let svd_term ~underflow ~e dt ~m ~n =
  epsilon ~underflow ~e dt ((16 * max m n) + 100)

(* a = u diag s vh with ‖a − u diag s vh‖_F <= g ‖a‖_F + h,
   ‖uᴴu − I‖_F <= g and ‖vh vhᴴ − I‖_F <= g, g = svd_bound and
   h = svd_term, for the [count] matrices of [m] × [n] of [a], u of [uc]
   columns and vh of [vr] rows; s real, descending and not negative, a zero
   one +0. [a] and [s] are scaled by 2^e. *)
let check_svd ~underflow dt ~e ~count ~m ~n ~uc ~vr (a : Complex.t array)
    (s : Complex.t array) (u : Complex.t array) (vh : Complex.t array) =
  let k = min m n and g = svd_bound dt ~m ~n in
  let h = svd_term ~underflow ~e dt ~m ~n in
  let worst = { ratio = 0.; where = "" } in
  for t = 0 to count - 1 do
    let st j = s.((t * k) + j) in
    for j = 0 to k - 1 do
      equal ~msg:"s is real" int64 0L (Int64.bits_of_float (st j).im);
      if not ((st j).re >= 0.) then failf "matrix %d: s %d is %h" t j (st j).re;
      if (st j).re = 0. then
        equal
          ~msg:(Printf.sprintf "matrix %d: a zero s %d is +0" t j)
          int64 0L
          (Int64.bits_of_float (st j).re);
      if j > 0 && not ((st (j - 1)).re >= (st j).re) then
        failf "matrix %d: s not descending at %d" t j
    done;
    let res = ref 0. and norm = ref 0. in
    let us =
      Array.init (m * k) (fun q ->
          let i = q / k and p = q mod k in
          Complex.mul
            (at u ~rows:m ~cols:uc t i p)
            { Complex.re = -.(st p).re; im = 0. })
    in
    for i = 0 to m - 1 do
      for j = 0 to n - 1 do
        let aij = at a ~rows:m ~cols:n t i j in
        let r = sum () in
        add r.re aij.re;
        add r.im aij.im;
        for p = 0 to k - 1 do
          add_cprod r us.((i * k) + p) (at vh ~rows:vr ~cols:n t p j)
        done;
        res := !res +. total_norm2 r;
        norm := !norm +. Complex.norm2 aij
      done
    done;
    worse worst
      ~bound:((g *. sqrt !norm) +. h)
      ~residual:(sqrt !res)
      (fun () -> Printf.sprintf "matrix %d: a - u diag s vh" t);
    (* ‖xᴴx − I‖_F for the [size] columns of [len] elements [el p i]:
       Hermitian, its lower triangle's elements off the diagonal counted
       twice. *)
    let gram ~msg size len el =
      let o = ref 0. in
      for i = 0 to size - 1 do
        for j = 0 to i do
          let x = sum () in
          if i = j then add x.re (-1.);
          for p = 0 to len - 1 do
            add_cprod_conj x (el p j) (el p i)
          done;
          let twice = if i = j then 1. else 2. in
          o := !o +. (twice *. total_norm2 x)
        done
      done;
      worse worst ~bound:g ~residual:(sqrt !o) (fun () ->
          Printf.sprintf "matrix %d: %s" t msg)
    in
    gram ~msg:"uᴴu - I" uc m (fun p i -> at u ~rows:m ~cols:uc t p i);
    gram ~msg:"vh vhᴴ - I" vr n (fun p i -> at vh ~rows:vr ~cols:n t i p)
  done;
  check_worst worst

let svd_columns f ~m ~n =
  let k = min m n in
  if f = Nx_kernel.Complete then (m, n) else (k, k)

(* The values alone [s'] lie within 2 (svd_bound ‖a‖_F + svd_term) of the
   vectors' call's [s], for the [count] matrices of [m] × [n] of [a]. [a],
   [s] and [s'] are scaled by 2^e. *)
let check_values bounds dt ~e ~count ~m ~n (a : Complex.t array)
    (s : Complex.t array) (s' : Complex.t array) =
  let k = min m n in
  let g = svd_bound dt ~m ~n
  and h = bounds.alone ~e dt ((16 * max m n) + 100) in
  let worst = { ratio = 0.; where = "" } in
  for t = 0 to count - 1 do
    let norm = ref 0. in
    for p = 0 to (m * n) - 1 do
      norm := !norm +. Complex.norm2 a.((t * m * n) + p)
    done;
    for j = 0 to k - 1 do
      let p = (t * k) + j in
      worse worst
        ~bound:(2. *. ((g *. sqrt !norm) +. h))
        ~residual:(Float.abs (s.(p).re -. s'.(p).re))
        (fun () -> Printf.sprintf "matrix %d: value %d alone" t j)
    done
  done;
  check_worst worst

(* svd's results meet check_svd's relations, reduced or complete, on
   matrices of fewer, as many and more rows than columns, and the values
   alone lie within 2 (svd_bound ‖a‖_F + svd_term) of the vectors'
   call's. *)
let law_svd bounds (b : Support.backend) c =
  let m, n, x = svd_operand c in
  let f = factors c in
  cover "wide" (m < n);
  cover "square" (m = n);
  cover "tall" (m > n);
  (* nx.cpu's paths: a QR first from 11/6 (17/9 on complex numbers) as
     many rows as columns or the other way, divide and conquer past 25
     values. *)
  let k = min m n and mm = max m n in
  let qr_first = if is_complex c.dt then k * 17 / 9 else k * 11 / 6 in
  cover "a QR first" (k > 0 && mm >= qr_first);
  cover "divide and conquer" (k > 25);
  let x' = laid_out c.how x in
  match (run b (Svd (Some f)) [| x' |], run b (Svd None) [| x' |]) with
  | Some y, Some y' ->
      let d = down c in
      let a = up d (values x) and s = up d (values y.(0)) in
      let uc, vr = svd_columns f ~m ~n in
      check_svd ~underflow:b.underflow c.dt ~e:d ~count:(count c) ~m ~n ~uc ~vr
        a s
        (values y.(1))
        (values y.(2));
      check_values bounds c.dt ~e:d ~count:(count c) ~m ~n a s
        (up d (values y'.(0)))
  | _ -> ()

(* Spread magnitudes *)

(* A matrix of [rows] × [cols] whose columns, or rows by the seed, each
   lie at one of three scales: drawn in [-1, 1]; drawn, then times
   2^-(tiny ~bits dt), [bits] in [0, 8], whose parts round to subnormals,
   the least subnormal η and 0; or ±η throughout. By the seed too, the
   lines lie in that order, the largest first: the reduction then meets
   a row whose rest is subnormal beside its first element. Its parts can
   lie further apart than the largest finite number. *)
type spread = { sdt : D.any; rows : int; cols : int; key : int }

let pp_spread ppf s =
  Format.fprintf ppf "%a %d × %d seed %d" pp_dtype s.sdt s.rows s.cols s.key

let spread =
  Gen.with_pp pp_spread
    (let open Gen in
     let size =
       of_list ~pp:Format.pp_print_int [ 0; 1; 2; 3; 4; 5; 8; 17; 30 ]
     in
     let* sdt = of_list ~pp:pp_dtype dtypes in
     let* rows = size in
     let* cols = size in
     let+ key = int_range 0 1_000_000 in
     { sdt; rows; cols; key })

(* The dtype's largest finite number. *)
let largest (D.Any dt) =
  match dt with
  | D.Float32 | D.Complex64 -> Int32.float_of_bits 0x7f7fffffl
  | _ -> Float.max_float

(* The exponent that lifts a float64 matrix's subnormal parts above the
   least normal number while its parts, at most 1, square and sum below
   the largest: double-double residuals of η's would underflow. float32's
   are normal as floats. *)
let lift (D.Any dt) = match dt with D.Float32 | D.Complex64 -> 0 | _ -> 500

let spread_operand s =
  let r = Random.State.make [| s.key |] in
  let by_rows = Random.State.bool r and sorted = Random.State.bool r in
  let eta = Float.ldexp 1. (-tiny ~bits:0 s.sdt) in
  let at_scale = function
    | 0 -> Fun.id
    | 1 ->
        let e = -tiny ~bits:(Random.State.int r 9) s.sdt in
        fun x -> Float.ldexp x e
    | _ -> fun x -> Float.copy_sign eta x
  in
  let lines = if by_rows then s.rows else s.cols in
  let scales = Array.init lines (fun _ -> Random.State.int r 3) in
  if sorted then Array.sort compare scales;
  let scales = Array.map at_scale scales in
  let v =
    Array.init (s.rows * s.cols) (fun p ->
        let f = scales.(if by_rows then p / s.cols else p mod s.cols) in
        let z = draw r s.sdt in
        { Complex.re = f z.re; im = (if is_complex s.sdt then f z.im else 0.) })
  in
  let x = of_values s.sdt [| s.rows; s.cols |] v in
  let parts =
    Array.concat
      (List.map
         (fun (z : Complex.t) -> [| Float.abs z.re; Float.abs z.im |])
         (Array.to_list (values x)))
  in
  let most = Array.fold_left Float.max 0. parts in
  let least =
    Array.fold_left
      (fun l p -> if p > 0. then Float.min l p else l)
      infinity parts
  in
  cover "a part the least subnormal" (Array.exists (fun p -> p = eta) parts);
  cover "parts further apart than the largest finite number"
    (most /. least > largest s.sdt);
  x

(* svd's results meet check_svd's relations, and the values alone lie
   near the vectors' call's, on matrices whose parts lie at the least
   subnormal, below the least normal and near 1 at once: a reflector's
   first element can then exceed the rest's largest by more than the
   largest finite number. *)
let law_svd_spread bounds (b : Support.backend) s =
  let m = s.rows and n = s.cols in
  let x = spread_operand s in
  cover "wide" (m < n);
  cover "square" (m = n);
  cover "tall" (m > n);
  let f = if s.key mod 2 = 0 then Nx_kernel.Reduced else Nx_kernel.Complete in
  match (run b (Svd (Some f)) [| x |], run b (Svd None) [| x |]) with
  | Some y, Some y' ->
      let e = lift s.sdt in
      let a = up e (values x) and sv = up e (values y.(0)) in
      let uc, vr = svd_columns f ~m ~n in
      check_svd ~underflow:b.underflow s.sdt ~e ~count:1 ~m ~n ~uc ~vr a sv
        (values y.(1))
        (values y.(2));
      check_values bounds s.sdt ~e ~count:1 ~m ~n a sv (up e (values y'.(0)))
  | _ -> ()

(* Of a = H_m Σ H_n, H_k the reflector I − 2 h hᵀ / hᵀh of order k and Σ
   of [m] × [n] with σ on its diagonal, the singular values are |σ|'s,
   descending, within svd_bound max |σ|, with the vectors and
   without, and the vectors meet their relations; σ draws repeats and
   zeros, which a merge of divide and conquer deflates. *)
let law_svd_spectrum (b : Support.backend) c =
  let rows = c.n in
  let cols = match c.seed mod 3 with 0 -> c.n | 1 -> c.r | _ -> c.n + c.r in
  let m, n = if c.seed / 3 mod 2 = 0 then (rows, cols) else (cols, rows) in
  let k = min m n and r = Random.State.make [| c.seed |] in
  let sigma = Array.init k (fun _ -> Float.round (8. *. uniform r) /. 8.) in
  let reflector size =
    let h = Array.init size (fun _ -> uniform r) in
    let hh = Array.fold_left (fun s x -> s +. (x *. x)) 0. h in
    fun i j ->
      (if i = j then 1. else 0.)
      -. if hh = 0. then 0. else 2. *. h.(i) *. h.(j) /. hh
  in
  let hm = reflector m and hn = reflector n in
  let a =
    Array.init (m * n) (fun p ->
        let i = p / n and j = p mod n in
        let s = dd () in
        for q = 0 to k - 1 do
          add_prod s (hm i q *. sigma.(q)) (hn q j)
        done;
        { Complex.re = s.hi +. s.lo; im = 0. })
  in
  let x = of_values c.dt [| m; n |] a in
  let exact = Array.map Float.abs sigma in
  Array.sort (fun x y -> Float.compare y x) exact;
  let g = svd_bound c.dt ~m ~n *. Array.fold_left Float.max 0. exact in
  let spectrum ~msg s =
    let worst = { ratio = 0.; where = "" } in
    Array.iteri
      (fun j x ->
        worse worst ~bound:g
          ~residual:(Float.abs (s.(j).Complex.re -. x))
          (fun () -> Printf.sprintf "%s: value %d: %h, not %h" msg j s.(j).re x))
      exact;
    check_worst worst
  in
  let f = factors c in
  match (run b (Svd None) [| x |], run b (Svd (Some f)) [| x |]) with
  | Some y, Some y' ->
      spectrum ~msg:"alone" (values y.(0));
      spectrum ~msg:"with vectors" (values y'.(0));
      let uc, vr = svd_columns f ~m ~n in
      check_svd ~underflow:b.underflow c.dt ~e:0 ~count:1 ~m ~n ~uc ~vr
        (values x)
        (values y'.(0))
        (values y'.(1))
        (values y'.(2))
  | _ -> ()

(* check_svd's relations, for one matrix too large for its n³ steps, on
   [k] elements of each difference drawn by [r], each at most the bound
   on its difference's Frobenius norm; u and vh reduced. *)
let check_svd_sampled ~underflow dt ~m ~n ~k r (a : Complex.t array)
    (s : Complex.t array) (u : Complex.t array) (vh : Complex.t array) =
  let p = min m n and g = svd_bound dt ~m ~n in
  let h = svd_term ~underflow ~e:0 dt ~m ~n in
  let norm = Array.fold_left (fun t x -> t +. Complex.norm2 x) 0. a in
  let worst = { ratio = 0.; where = "" } in
  for j = 0 to p - 1 do
    equal ~msg:"s is real" int64 0L (Int64.bits_of_float s.(j).im);
    if not (s.(j).re >= 0.) then failf "s %d is %h" j s.(j).re;
    if s.(j).re = 0. then
      equal
        ~msg:(Printf.sprintf "a zero s %d is +0" j)
        int64 0L
        (Int64.bits_of_float s.(j).re);
    if j > 0 && not (s.(j - 1).re >= s.(j).re) then
      failf "s not descending at %d" j
  done;
  (* Element (i, j) of xᴴx − I for the [p] columns of [len] elements
     [el q i]. *)
  let gram ~msg len el =
    let i = Random.State.int r p and j = Random.State.int r p in
    let o = sum () in
    if i = j then add o.re (-1.);
    for q = 0 to len - 1 do
      add_cprod_conj o (el q i) (el q j)
    done;
    worse worst ~bound:g ~residual:(total_norm o) (fun () ->
        Printf.sprintf "element (%d, %d) of %s" i j msg)
  in
  for _ = 1 to k do
    let i = Random.State.int r m and j = Random.State.int r n in
    let x = sum () in
    add x.re a.((i * n) + j).re;
    add x.im a.((i * n) + j).im;
    for q = 0 to p - 1 do
      add_cprod x
        (Complex.mul u.((i * p) + q) { Complex.re = -.s.(q).re; im = 0. })
        vh.((q * n) + j)
    done;
    worse worst
      ~bound:((g *. sqrt norm) +. h)
      ~residual:(total_norm x)
      (fun () -> Printf.sprintf "element (%d, %d) of a - u diag s vh" i j);
    gram ~msg:"uᴴu - I" m (fun q i -> u.((q * p) + i));
    gram ~msg:"vh vhᴴ - I" n (fun q i -> vh.((i * n) + q))
  done;
  check_worst worst

(* a = H_m Σ H_n of [dt] and [m] × [n], H_l = I − 2 h hᴴ / hᴴh for h of
   [l] reflector_draws of [r] and Σ with [sigma] on its diagonal: its
   element (i, j) is Σ_ij − 2 x_i conj x_j σ_j − 2 σ_i y_i conj y_j +
   4 x_i c conj y_j, c = Σ_q conj x_q σ_q y_q, x and y the h's of unit
   norm. *)
let singular dt ~m ~n r sigma =
  let k = min m n in
  let unit l =
    let h = reflector_draws r dt l in
    let norm = sqrt (Array.fold_left (fun s x -> s +. Complex.norm2 x) 0. h) in
    Array.map (fun x -> Complex.div x { Complex.re = norm; im = 0. }) h
  in
  let x = unit m and y = unit n in
  let real f = { Complex.re = f; im = 0. } and ( *: ) = Complex.mul in
  let zero = Complex.zero in
  let sg i = real (if i < k then sigma.(i) else 0.) in
  let c = ref Complex.zero in
  for q = 0 to k - 1 do
    c := Complex.add !c (Complex.conj x.(q) *: sg q *: y.(q))
  done;
  let a =
    Array.init (m * n) (fun p ->
        let i = p / n and j = p mod n in
        let d = if i = j then sg i else Complex.zero in
        let xx = if j < k then x.(i) *: Complex.conj x.(j) *: sg j else zero
        and yy = if i < k then sg i *: y.(i) *: Complex.conj y.(j) else zero
        and xy = x.(i) *: !c *: Complex.conj y.(j) in
        Complex.add
          (Complex.sub d (real 2. *: Complex.add xx yy))
          (real 4. *: xy))
  in
  of_values dt [| m; n |] a

(* Of singular's a, the singular values are |σ|'s within svd_bound
   max |σ|, descending, alone and, unless [Unchecked], with the reduced
   vectors, which meet their relations. Under [bits] the last call's
   results agree with agree_bits's. *)
let check_singular (b : Support.backend) ?(vectors = Checked) ?bits dt ~m ~n xa
    sigma =
  let k = min m n and a = values xa in
  let exact = Array.map Float.abs sigma in
  Array.sort (fun x y -> Float.compare y x) exact;
  let g = svd_bound dt ~m ~n *. Array.fold_left Float.max 0. exact in
  let spectrum ~msg s =
    let worst = { ratio = 0.; where = "" } in
    Array.iteri
      (fun j e ->
        worse worst ~bound:g
          ~residual:(Float.abs (s.(j).Complex.re -. e))
          (fun () -> Printf.sprintf "%s: value %d: %h, not %h" msg j s.(j).re e))
      exact;
    check_worst worst
  in
  let agree r y = Option.iter (fun c -> agree_bits b c r xa y) bits in
  Option.iter
    (fun y ->
      spectrum ~msg:"alone" (values y.(0));
      if vectors = Unchecked then agree (Svd None) y)
    (run b (Svd None) [| xa |]);
  if vectors <> Unchecked then
    Option.iter
      (fun y ->
        let s = values y.(0) and u = values y.(1) and vh = values y.(2) in
        spectrum ~msg:"with vectors" s;
        (match vectors with
        | Unchecked -> ()
        | Checked ->
            check_svd ~underflow:b.underflow dt ~e:0 ~count:1 ~m ~n ~uc:k ~vr:k
              a s u vh
        | Sampled q ->
            check_svd_sampled ~underflow:b.underflow dt ~m ~n ~k:q
              (Random.State.make [| m; n |])
              a s u vh);
        agree (Svd (Some Reduced)) y)
      (run b (Svd (Some Reduced)) [| xa |])

(* Of each [(m, n, dt, σ, vectors, bits)] of [shapes], singular's a of [m] × [n]
   meets check_singular, its factors drawn from [r]. *)
let check_shapes (b : Support.backend) r shapes =
  List.iter
    (fun (m, n, dt, sigma, vectors, bits) ->
      let sigma = Array.init (min m n) sigma in
      let x = singular dt ~m ~n r sigma in
      check_singular b ~vectors ?bits dt ~m ~n x sigma)
    shapes

(* Shapes past x86-64's nx.cpu's crossover to the two-stage reduction, by the
   lesser extent, from 128 for values alone of either kind, where the bounds
   hold as below it; vectors take the one-stage reduction there, as they do on
   arm64. The relations are checked whole at 129 and on sampled elements past
   it, and the bits agree whatever the threads and layout, in a batch. *)
let svd_large r =
  D.
    [
      (129, 140, Any Complex128, graded r, Checked, Some Batch);
      (257, 260, Any Float64, clustered r, Sampled 256, Some Batch);
    ]

let test_svd_large (b : Support.backend) () =
  let r = Random.State.make [| 11 |] in
  check_shapes b r (svd_large r)

(* Shapes nx.cuda and nx.amd factor as Q R first, from 4096 rows and 4 a
   column: tall and wide, real and complex, panels left short. The
   relations are checked on sampled elements, and the bits agree in a
   batch. *)
let svd_tall r =
  D.
    [
      (4100, 70, Any Float32, graded r, Sampled 256, Some Batch);
      (66, 4097, Any Complex64, clustered r, Sampled 256, Some Batch);
    ]

let test_svd_tall (b : Support.backend) () =
  let r = Random.State.make [| 13 |] in
  check_shapes b r (svd_tall r)

(* Under Nx_cpu.with_two_stage 128, the shapes above, and the cases that arm64's
   crossovers reach only at larger extents, and x86-64's never: complex vectors
   of values that repeat, from 512 there; and real vectors of graded values,
   from 1024, by a lesser extent whose sweeps leave Q2's and P2's last block of
   sweeps short. The relations are checked on sampled elements, and the bits
   agree whatever the threads and layout, in a batch. Each shape's stages run on
   several threads, as the large shapes' do. *)
let test_svd_two_stage (b : Support.backend) () =
  let split r shapes =
    List.iter
      (fun ((m, n, _, _, vectors, _) as shape) ->
        split_stages ~what:(Printf.sprintf "%d x %d" m n) (stages vectors)
          (fun () -> check_shapes b r [ shape ]))
      shapes
  in
  Nx_cpu.with_two_stage 128 (fun () ->
      let r = Random.State.make [| 11 |] in
      split r (svd_large r);
      let r = Random.State.make [| 12 |] in
      split r
        D.
          [
            (257, 264, Any Complex128, repeating r, Sampled 256, Some Batch);
            (200, 205, Any Float64, graded r, Sampled 256, Some Batch);
          ])

(* eigh, qr and svd of float64 matrices scaled as a whole by 1e-310, below
   the least normal number, and by 1e300, near the largest: every result a
   number, meeting its relations, and the spectra the known ones scaled
   within the bounds, whose ε terms cover the elements' rounding below the
   least normal number. Residuals are computed on the values scaled back
   by 2^e. *)
let test_scaled bounds (b : Support.backend) () =
  let dt = D.Any D.Float64 and n = 30 in
  let r = Random.State.make [| 3 |] in
  let l = Array.init n (repeating r) and u = reflector_draws r dt n in
  let sigma = Array.init n (repeating r) in
  let plain =
    lu_operand
      {
        dt;
        batch = [||];
        n;
        r = 0;
        triangle = Lower;
        adjoint = false;
        unit_diagonal = false;
        seed = 3;
        how = Contiguous;
        scale = Plain;
      }
  in
  let times s x =
    of_values dt [| n; n |]
      (Array.map (fun (z : Complex.t) -> { z with re = z.re *. s }) (values x))
  in
  (* Each value of [w] within [bound] of one of [exact]. *)
  let near ~msg ~bound exact (w : Complex.t array) =
    let worst = { ratio = 0.; where = "" } in
    Array.iteri
      (fun j (z : Complex.t) ->
        let d =
          Array.fold_left
            (fun m y -> Float.min m (Float.abs (z.re -. y)))
            infinity exact
        in
        worse worst ~bound ~residual:d (fun () ->
            Printf.sprintf "%s: value %d, %h" msg j z.re))
      w;
    check_worst worst
  in
  let numbers_in ~msg y =
    Array.iteri
      (fun k y ->
        let v = values y in
        equal
          ~msg:(Printf.sprintf "%s: numbers in result %d" msg k)
          int (Array.length v) (numbers dt v))
      y
  in
  List.iter
    (fun (scale, e) ->
      let msg = Printf.sprintf "scaled by %g" scale in
      let x = times scale (spectral dt ~k:(n / 3) ~u l) in
      (match run b (Eigh true) [| x |] with
      | None -> ()
      | Some y ->
          numbers_in ~msg:(msg ^ ", eigh") y;
          let a = up e (values x) and w = up e (values y.(0)) in
          check_eigh ~underflow:b.underflow dt ~e ~count:1 ~n a w (values y.(1));
          let big =
            Array.fold_left (fun m x -> Float.max m (Float.abs x)) 0. l
          in
          let bound =
            (gamma dt (16 * n) *. Float.ldexp (big *. scale) e)
            +. epsilon ~underflow:b.underflow ~e dt (16 * n)
          in
          near ~msg:(msg ^ ", eigh") ~bound
            (Array.map (fun v -> Float.ldexp (v *. scale) e) l)
            w);
      let x = times scale (snd plain) in
      (match run b (Qr Reduced) [| x |] with
      | None -> ()
      | Some y ->
          numbers_in ~msg:(msg ^ ", qr") y;
          check_qr ~underflow:b.underflow dt ~e ~count:1 ~m:n ~n ~qc:n
            (up e (values x))
            (values y.(0))
            (up e (values y.(1))));
      let x = times scale (singular dt ~m:n ~n r sigma) in
      match (run b (Svd (Some Reduced)) [| x |], run b (Svd None) [| x |]) with
      | Some y, Some y' ->
          numbers_in ~msg:(msg ^ ", svd") y;
          let a = up e (values x) and s = up e (values y.(0)) in
          check_svd ~underflow:b.underflow dt ~e ~count:1 ~m:n ~n ~uc:n ~vr:n a
            s
            (values y.(1))
            (values y.(2));
          let big =
            Array.fold_left (fun m x -> Float.max m (Float.abs x)) 0. sigma
          in
          let bound =
            (svd_bound dt ~m:n ~n *. Float.ldexp (big *. scale) e)
            +. svd_term ~underflow:b.underflow ~e dt ~m:n ~n
          in
          let exact =
            Array.map (fun v -> Float.ldexp (Float.abs v *. scale) e) sigma
          in
          near ~msg:(msg ^ ", svd") ~bound exact s;
          let alone =
            (svd_bound dt ~m:n ~n *. Float.ldexp (big *. scale) e)
            +. bounds.alone ~e dt ((16 * n) + 100)
          in
          near
            ~msg:(msg ^ ", svd's values alone")
            ~bound:alone exact
            (up e (values y'.(0)))
      | _ -> ())
    [ (1e-310, 1030); (1e300, -997) ]

(* eig's bound γ(16n), and its absolute term ε(16n) times 2^e. *)
let eig_bound dt n = gamma dt (16 * n)
let eig_term ~underflow ~e dt n = epsilon ~underflow ~e dt (16 * n)

(* On real a, w's values not real come in adjacent conjugate pairs, the
   one of positive imaginary part first, and its real values have +0
   imaginary parts; [v]'s columns, where given, are conjugate in a pair
   and real, with +0 imaginary parts, for a real value. *)
let check_real ~msg ~count ~n (w : Complex.t array) v =
  let b = Int64.bits_of_float in
  for t = 0 to count - 1 do
    let wt j = w.((t * n) + j) in
    let col j = Array.init n (fun i -> v.((((t * n) + i) * n) + j)) in
    let j = ref 0 in
    while !j < n do
      let x = wt !j in
      if x.im = 0. then begin
        equal ~msg:(msg ^ ": a real value's imaginary part") int64 0L (b x.im);
        if v <> [||] then
          Array.iteri
            (fun i (y : Complex.t) ->
              if b y.im <> 0L then
                failf "%s: matrix %d: v (%d, %d) of a real value is %h%+hi" msg
                  t i !j y.re y.im)
            (col !j);
        incr j
      end
      else begin
        if not (x.im > 0. && !j + 1 < n) then
          failf "%s: matrix %d: value %d, %h%+hi, starts no pair" msg t !j x.re
            x.im;
        let pair_bits (z : Complex.t) = (b z.re, b z.im) in
        equal
          ~msg:(msg ^ ": a pair is conjugate")
          (pair int64 int64)
          (pair_bits (Complex.conj x))
          (pair_bits (wt (!j + 1)));
        if v <> [||] then
          equal
            ~msg:(msg ^ ": a pair's vectors are conjugate")
            (array (pair int64 int64))
            (Array.map (fun z -> pair_bits (Complex.conj z)) (col !j))
            (Array.map pair_bits (col (!j + 1)));
        j := !j + 2
      end
    done
  done

(* a v = v diag w with each column v_j of norm within g of 1, an element
   of largest magnitude real, positive on complex [dt] or where
   [positive], and
   ‖a v_j − w_j v_j‖₂ <= g ‖a‖_F + h, g = eig_bound and h = eig_term, for
   the [count] matrices of order [n] of [a]. [a] and [w] are scaled by
   2^e. *)
let check_eig ?(positive = false) ~underflow dt ~e ~count ~n
    (a : Complex.t array) (w : Complex.t array) (v : Complex.t array) =
  let g = eig_bound dt n and h = eig_term ~underflow ~e dt n in
  let worst = { ratio = 0.; where = "" } in
  for t = 0 to count - 1 do
    let norm = ref 0. in
    for p = 0 to (n * n) - 1 do
      norm := !norm +. Complex.norm2 a.((t * n * n) + p)
    done;
    for j = 0 to n - 1 do
      let wj = w.((t * n) + j) and vij i = at v ~rows:n ~cols:n t i j in
      let len = dd () and res = ref 0. in
      for i = 0 to n - 1 do
        let x = vij i in
        add_prod len x.re x.re;
        add_prod len x.im x.im;
        let s = sum () in
        for p = 0 to n - 1 do
          add_cprod s (at a ~rows:n ~cols:n t i p) (vij p)
        done;
        sub_cprod s wj x;
        res := !res +. total_norm2 s
      done;
      worse worst ~bound:g
        ~residual:(Float.abs (sqrt (len.hi +. len.lo) -. 1.))
        (fun () -> Printf.sprintf "matrix %d: ‖v_%d‖ - 1" t j);
      (* Magnitudes within 4 u of the largest tie, as the routine rounds
         them. *)
      let big =
        List.fold_left
          (fun m i -> Float.max m (Complex.norm (vij i)))
          0. (List.init n Fun.id)
      in
      let real i =
        let x = vij i in
        Complex.norm x >= big *. (1. -. (4. *. unit_roundoff dt))
        && x.im = 0.
        && ((not (positive || is_complex dt)) || x.re > 0.)
      in
      if n > 0 && not (List.exists real (List.init n Fun.id)) then
        failf "matrix %d: no element of v_%d's largest is real%s" t j
          (if positive || is_complex dt then " and positive" else "");
      worse worst
        ~bound:((g *. sqrt !norm) +. h)
        ~residual:(sqrt !res)
        (fun () -> Printf.sprintf "matrix %d: a v_%d - w_%d v_%d" t j j j)
    done
  done;
  check_worst worst

(* eig's results meet check_eig's relations, and on real a check_real's, with
   the vectors and without, on matrices balancing leaves with D = I, so that the
   bounds read with a itself: some it permutes. *)
let law_eig bounds (b : Support.backend) c =
  cover "mirrored" (c.seed mod 3 = 0);
  cover "lower triangular" (c.seed mod 3 = 1);
  cover "permuted block triangular" (c.seed mod 3 = 2 && c.n > 2);
  let x = laid_out c.how (eig_operand c) in
  match (run b (Eig true) [| x |], run b (Eig false) [| x |]) with
  | Some y, Some y' ->
      let d = down c and n = c.n and count = count c in
      let w = values y.(0) and v = values y.(1) and w' = values y'.(0) in
      check_eig ~underflow:b.underflow ~positive:bounds.positive c.dt ~e:d
        ~count ~n
        (up d (values x))
        (up d w) v;
      let real = not (is_complex c.dt) in
      cover "a real matrix's complex pair"
        (real && Array.exists (fun (z : Complex.t) -> z.im <> 0.) w);
      if real then begin
        check_real ~msg:"with vectors" ~count ~n w v;
        check_real ~msg:"alone" ~count ~n w' [||]
      end
  | _ -> ()

(* Of the normal a = H B H, H the reflector I − 2 u uᵀ / uᵀu and B diagonal
   with values on a grid of eighths, or on reals block diagonal with 2 × 2
   blocks [α β; −β α] for the pairs α ± iβ, each eigenvalue is within
   g ‖a‖_F + h of one of B's, with the vectors and without, and the
   vectors meet check_eig's relations; the values alone unless
   [vectors]. *)
let law_eig_spectrum ?(vectors = true) (b : Support.backend) c =
  let n = c.n and r = Random.State.make [| c.seed |] in
  let grid () = Float.round (8. *. uniform r) /. 8. in
  let real = not (is_complex c.dt) in
  let l = Array.make n Complex.zero in
  let bm = Array.make (n * n) Complex.zero in
  let set i j re = bm.((i * n) + j) <- { Complex.re; im = 0. } in
  let i = ref 0 in
  while !i < n do
    if real && !i + 1 < n && Random.State.bool r then begin
      let al = grid () and be = Float.abs (grid ()) +. 0.125 in
      set !i !i al;
      set !i (!i + 1) be;
      set (!i + 1) !i (-.be);
      set (!i + 1) (!i + 1) al;
      l.(!i) <- { Complex.re = al; im = be };
      l.(!i + 1) <- { Complex.re = al; im = -.be };
      i := !i + 2
    end
    else begin
      let x = { Complex.re = grid (); im = (if real then 0. else grid ()) } in
      bm.((!i * n) + !i) <- x;
      l.(!i) <- x;
      incr i
    end
  done;
  let u = Array.init n (fun _ -> uniform r) in
  let uu = Array.fold_left (fun s x -> s +. (x *. x)) 0. u in
  let real x = { Complex.re = x; im = 0. } in
  let cu = Array.map (fun x -> real (-2. *. x /. uu)) u in
  (* H f, f of [n] × [n] elements f i j: f + (−2u / uᵀu)(uᵀf), each sum
     in double-double; f H is (H fᵀ)ᵀ. *)
  let reflect f =
    let uf =
      Array.init n (fun j ->
          let s = sum () in
          for k = 0 to n - 1 do
            add_cprod s (real u.(k)) (f k j)
          done;
          total s)
    in
    Array.init (n * n) (fun p ->
        let i = p / n and j = p mod n and s = sum () in
        add s.re (f i j).re;
        add s.im (f i j).im;
        add_cprod s cu.(i) uf.(j);
        total s)
  in
  let hb = reflect (fun i j -> bm.((i * n) + j)) in
  let hbt = reflect (fun i j -> hb.((j * n) + i)) in
  let a = Array.init (n * n) (fun p -> hbt.((p mod n * n) + (p / n))) in
  let x = of_values c.dt [| n; n |] a in
  let norm = sqrt (Array.fold_left (fun s z -> s +. Complex.norm2 z) 0. bm) in
  let bound =
    (eig_bound c.dt n *. norm) +. eig_term ~underflow:b.underflow ~e:0 c.dt n
  in
  let spectrum ~msg w =
    let worst = { ratio = 0.; where = "" } in
    Array.iteri
      (fun j (z : Complex.t) ->
        let near =
          Array.fold_left
            (fun m y -> Float.min m (Complex.norm (Complex.sub z y)))
            infinity l
        in
        worse worst ~bound ~residual:near (fun () ->
            Printf.sprintf "%s: eigenvalue %d, %h%+hi" msg j z.re z.im))
      w;
    check_worst worst
  in
  if not vectors then
    Option.iter
      (fun y -> spectrum ~msg:"alone" (values y.(0)))
      (run b (Eig false) [| x |])
  else
  match (run b (Eig false) [| x |], run b (Eig true) [| x |]) with
  | Some y, Some y' ->
      spectrum ~msg:"alone" (values y.(0));
      spectrum ~msg:"with vectors" (values y'.(0));
      check_eig ~underflow:b.underflow c.dt ~e:0 ~count:1 ~n (values x)
        (values y'.(0))
        (values y'.(1))
  | _ -> ()

(* A normal matrix whose eigenvalues ±i come twice: its QR iteration leaves two
   rotation blocks coupled by 2^-43, against diagonals of rounding errors, that
   xLAHQR's local test does not split within its iteration limit. *)
let twice_i =
  {
    dt = D.Any D.Float32;
    batch = [||];
    n = 129;
    r = 0;
    triangle = Lower;
    adjoint = false;
    unit_diagonal = false;
    seed = 36049;
    how = Contiguous;
    scale = Plain;
  }

(* A float64 normal matrix of order 65 whose QR iteration reaches its limit on
   nx.cpu on x86-64; on arm64 its rounding lets the local test split it. *)
let stalls_x86 = { twice_i with dt = D.Any D.Float64; n = 65; seed = 591249 }

(* A real matrix with a complex pair, for law_eig: few drawn cases have one, and
   some runs draw none. *)
let real_pair = { twice_i with n = 17; seed = 0 }

(* The block on which twice_i's iteration stalls, row by row: two rotation
   blocks coupled by a(2, 1) = 2^-43, which xLAHQR's local test leaves whole
   over 300 sweeps. Its eigenvalues lie within 2^-20 of ±i, each twice, so
   eig's, alone and with vectors, lie within γ(64) ‖a‖_F + ε(64) + 2^-20 of ±i,
   and its vectors meet check_eig's relations. *)
let test_eig_stalled (b : Support.backend) () =
  let n = 4 and dt = D.Any D.Float32 in
  let a =
    Array.map
      (fun re -> { Complex.re; im = 0. })
      [|
        0x1.fffffcp-24;
        -0x1.00000cp+0;
        0x1.2296fep-26;
        -0x1.c9d298p-35;
        0x1.00000ap+0;
        -0x1.7ffff4p-22;
        0x1.8077a4p-26;
        0x1.5e6b62p-23;
        0.;
        0x1p-43;
        0x1.00006p-23;
        0x1.000006p+0;
        0.;
        0.;
        -0x1.00001p+0;
        -0x1.800038p-22;
      |]
  in
  let x = of_values dt [| n; n |] a in
  let norm = sqrt (Array.fold_left (fun s z -> s +. Complex.norm2 z) 0. a) in
  let bound =
    (eig_bound dt n *. norm) +. eig_term ~underflow:b.underflow ~e:0 dt n
  in
  let spectrum ~msg w =
    let worst = { ratio = 0.; where = "" } in
    Array.iteri
      (fun j (z : Complex.t) ->
        let near =
          Float.min
            (Complex.norm (Complex.sub z Complex.i))
            (Complex.norm (Complex.add z Complex.i))
        in
        worse worst ~bound:(bound +. 0x1p-20) ~residual:near (fun () ->
            Printf.sprintf "%s: eigenvalue %d, %h%+hi" msg j z.re z.im))
      w;
    check_worst worst
  in
  match (run b (Eig false) [| x |], run b (Eig true) [| x |]) with
  | Some y, Some y' ->
      spectrum ~msg:"alone" (values y.(0));
      spectrum ~msg:"with vectors" (values y'.(0));
      check_eig ~underflow:b.underflow dt ~e:0 ~count:1 ~n (values x)
        (values y'.(0))
        (values y'.(1))
  | _ -> failf "eig declined a float32 matrix of order 4"

(* Balancing at work: a = G A G⁻¹ for A tridiagonal [1 2 1] and G =
   diag (2^30, 1, 2^-30), whose eigenvalues are A's, 2 and 2 ± √2. xGEBAL
   balances it with D = diag (2^35, 2^7, 2^-21) and no permutation (as
   LAPACK 3.12 computes it), to b = D⁻¹ a D = S⁻¹ A S, S = diag (2^5, 2^7,
   2^9). eig's results meet the bound on ‖D⁻¹ (a v_j − w_j v_j)‖₂, and its
   eigenvalues, by Bauer and Fike's theorem, are within κ(S) = 16 times
   g ‖b‖_F + h of A's. *)
let test_eig_balanced (b : Support.backend) () =
  let n = 3 and g = [| 30; 0; -30 |] and d = [| 35; 7; -21 |] in
  let am i j = if i = j then 2. else if abs (i - j) = 1 then 1. else 0. in
  let a =
    Array.init (n * n) (fun p ->
        let i = p / n and j = p mod n in
        { Complex.re = Float.ldexp (am i j) (g.(i) - g.(j)); im = 0. })
  in
  let bnorm =
    sqrt
      (Array.fold_left ( +. ) 0.
         (Array.init (n * n) (fun p ->
              let i = p / n and j = p mod n in
              Float.ldexp (am i j) (g.(i) - g.(j) - d.(i) + d.(j)) ** 2.)))
  in
  let exact = [| 2. -. sqrt 2.; 2.; 2. +. sqrt 2. |] in
  List.iter
    (fun dt ->
      let x = of_values dt [| n; n |] a in
      match run b (Eig true) [| x |] with
      | None -> ()
      | Some y ->
          let w = values y.(0) and v = values y.(1) in
          let bound =
            (eig_bound dt n *. bnorm)
            +. eig_term ~underflow:b.underflow ~e:0 dt n
          in
          let worst = { ratio = 0.; where = "" } in
          for j = 0 to n - 1 do
            let res = ref 0. and len = ref 0. in
            for i = 0 to n - 1 do
              let s = sum () in
              for p = 0 to n - 1 do
                add_cprod s a.((i * n) + p) v.((p * n) + j)
              done;
              sub_cprod s w.(j) v.((i * n) + j);
              res := !res +. Complex.norm2 (ldexp (-d.(i)) (total s));
              len := !len +. Complex.norm2 (ldexp (-d.(i)) v.((i * n) + j))
            done;
            worse worst
              ~bound:(bound *. sqrt !len)
              ~residual:(sqrt !res)
              (fun () ->
                Format.asprintf "%a: D⁻¹ (a v_%d - w_%d v_%d)" pp_dtype dt j j j);
            let near =
              Array.fold_left
                (fun m e ->
                  let e = { Complex.re = e; im = 0. } in
                  Float.min m (Complex.norm (Complex.sub w.(j) e)))
                infinity exact
            in
            worse worst ~bound:(16. *. bound) ~residual:near (fun () ->
                Format.asprintf "%a: eigenvalue %d" pp_dtype dt j)
          done;
          check_worst worst)
    dtypes

(* Matrices whose entries span the exponent range, which eig balances
   before it scales them: [0 2^100; 2^-100 0] at float32, eigenvalues ±1,
   and [1 1e300; 1e-300 1] at float64, eigenvalues 0 and 2. Each balances
   to b, 2 × 2 with entries within a factor 2 of [0 1; 1 0] or [1 1; 1 1],
   ‖b‖_F <= 4 and its eigenvectors' condition at most 3, so that the
   balanced bound puts each eigenvalue within 3 (4 g + h) of the exact
   ones. Scaled first, as xGEEV does, the small entry flushes to zero. *)
let test_eig_extremes (b : Support.backend) () =
  let case dt (a : float array) exact =
    let a = Array.map (fun re -> { Complex.re; im = 0. }) a in
    let x = of_values dt [| 2; 2 |] a in
    match run b (Eig true) [| x |] with
    | None -> ()
    | Some y ->
        let bound =
          3.
          *. ((4. *. eig_bound dt 2)
             +. eig_term ~underflow:b.underflow ~e:0 dt 2)
        in
        let worst = { ratio = 0.; where = "" } in
        Array.iteri
          (fun j (z : Complex.t) ->
            let near =
              List.fold_left
                (fun m e ->
                  let e = { Complex.re = e; im = 0. } in
                  Float.min m (Complex.norm (Complex.sub z e)))
                infinity exact
            in
            worse worst ~bound ~residual:near (fun () ->
                Format.asprintf "%a: eigenvalue %d, %h%+hi" pp_dtype dt j z.re
                  z.im))
          (values y.(0));
        check_worst worst
  in
  case (D.Any D.Float32) [| 0.; 0x1p100; 0x1p-100; 0. |] [ -1.; 1. ];
  case (D.Any D.Complex64) [| 0.; 0x1p100; 0x1p-100; 0. |] [ -1.; 1. ];
  case (D.Any D.Float64) [| 1.; 1e300; 1e-300; 1. |] [ 0.; 2. ];
  case (D.Any D.Complex128) [| 1.; 1e300; 1e-300; 1. |] [ 0.; 2. ]

(* A real matrix of subnormals whose complex pair's imaginary part lies
   below half the least subnormal η: a = η [−1 3 1; 3 1 1; 1 −1 2],
   which balancing leaves, of eigenvalues −3.22 η and (2.61 ± 0.0974 i) η.
   eig's results meet check_eig's relations and check_real's, with the
   vectors and without. *)
let test_eig_subnormal_pair (b : Support.backend) () =
  let n = 3 and m = [| -1.; 3.; 1.; 3.; 1.; 1.; 1.; -1.; 2. |] in
  List.iter
    (fun dt ->
      let e = tiny ~bits:0 dt in
      let a =
        Array.map (fun re -> { Complex.re = Float.ldexp re (-e); im = 0. }) m
      in
      let x = of_values dt [| n; n |] a in
      match (run b (Eig true) [| x |], run b (Eig false) [| x |]) with
      | Some y, Some y' ->
          let w = values y.(0) and v = values y.(1) and w' = values y'.(0) in
          let msg = Format.asprintf "%a" pp_dtype dt in
          check_eig ~underflow:b.underflow dt ~e ~count:1 ~n (up e a) (up e w) v;
          check_real ~msg:(msg ^ " with vectors") ~count:1 ~n w v;
          check_real ~msg:(msg ^ " alone") ~count:1 ~n w' [||]
      | _ -> ())
    [ D.Any D.Float32; D.Any D.Float64 ]

(* A graded cycle, which xTREVC3's normalisation of each back-transformed
   column keeps finite: a = D b D⁻¹ of order 30, b bidiagonal with
   b_ii = 1 + i 2^-20 and b_(i, i+1) = 1, closed by b_(29, 0) = 1e-8, and
   D = diag (2^(-30 i)). Every result is a number and each column of v
   has a norm within g of 1. *)
let test_eig_graded_cycle (b : Support.backend) () =
  let n = 30 in
  let bm i j =
    if i = j then 1. +. Float.ldexp (float_of_int i) (-20)
    else if j = i + 1 then 1.
    else if i = n - 1 && j = 0 then 1e-8
    else 0.
  in
  let a =
    Array.init (n * n) (fun p ->
        let i = p / n and j = p mod n in
        { Complex.re = Float.ldexp (bm i j) (30 * (j - i)); im = 0. })
  in
  List.iter
    (fun dt ->
      let x = of_values dt [| n; n |] a in
      match run b (Eig true) [| x |] with
      | None -> ()
      | Some y ->
          let w = values y.(0) and v = values y.(1) in
          let msg = Format.asprintf "%a" pp_dtype dt in
          equal ~msg:(msg ^ ": numbers in w") int (2 * n)
            (numbers (D.Any D.Complex128) w);
          equal ~msg:(msg ^ ": numbers in v") int
            (2 * n * n)
            (numbers (D.Any D.Complex128) v);
          let g = eig_bound dt n and worst = { ratio = 0.; where = "" } in
          for j = 0 to n - 1 do
            let len = dd () in
            for i = 0 to n - 1 do
              let z = v.((i * n) + j) in
              add_prod len z.re z.re;
              add_prod len z.im z.im
            done;
            worse worst ~bound:g
              ~residual:(Float.abs (sqrt (len.hi +. len.lo) -. 1.))
              (fun () -> Printf.sprintf "%s: ‖v_%d‖ - 1" msg j)
          done;
          check_worst worst)
    [ D.Any D.Float64; D.Any D.Complex128 ]

(* Wilkinson's W⁺_n, tridiagonal with m, m − 1, …, 1, 0, 1, …, m on its
   diagonal, m = (n − 1) / 2, and ones beside it: its largest eigenvalues
   come in pairs that agree to many digits. It is symmetric, so balancing
   leaves it. eig's results meet check_eig's relations, and on reals
   check_real's, with the vectors and without, and each eigenvalue is
   within eig's bound plus eigh's of one of eigh's: a normal matrix's
   eigenvalues move by at most ‖E‖_F under a perturbation E, and ‖a‖₂ is at
   most ‖a‖_F. *)
let test_wilkinson (b : Support.backend) () =
  List.iter
    (fun (n, dt) ->
      let m = (n - 1) / 2 in
      let a =
        Array.init (n * n) (fun p ->
            let i = p / n and j = p mod n in
            let v =
              if i = j then float_of_int (abs (i - m))
              else if abs (i - j) = 1 then 1.
              else 0.
            in
            { Complex.re = v; im = 0. })
      in
      let x = of_values dt [| n; n |] a in
      let msg = Format.asprintf "%a, n %d" pp_dtype dt n in
      match (run b (Eig true) [| x |], run b (Eig false) [| x |]) with
      | Some y, Some y' ->
          let w = values y.(0) and v = values y.(1) and w' = values y'.(0) in
          check_eig ~underflow:b.underflow dt ~e:0 ~count:1 ~n a w v;
          if not (is_complex dt) then begin
            check_real ~msg:(msg ^ " with vectors") ~count:1 ~n w v;
            check_real ~msg:(msg ^ " alone") ~count:1 ~n w' [||]
          end;
          Option.iter
            (fun z ->
              let norm =
                sqrt (Array.fold_left (fun s z -> s +. Complex.norm2 z) 0. a)
              in
              let bound =
                2.
                *. ((eig_bound dt n *. norm)
                   +. eig_term ~underflow:b.underflow ~e:0 dt n)
              in
              let eigh = values z.(0) in
              List.iter
                (fun (how, w) ->
                  let worst = { ratio = 0.; where = "" } in
                  Array.iteri
                    (fun j (z : Complex.t) ->
                      let d =
                        Array.fold_left
                          (fun d (y : Complex.t) ->
                            Float.min d (Complex.norm (Complex.sub z y)))
                          infinity eigh
                      in
                      worse worst ~bound ~residual:d (fun () ->
                          Printf.sprintf
                            "%s, %s: eigenvalue %d, %h%+hi, beside eigh's" msg
                            how j z.re z.im))
                    w;
                  check_worst worst)
                [ ("with vectors", w); ("alone", w') ])
            (run b (Eigh false) [| x |])
      | _ -> ())
    D.
      [
        (21, Any Float64);
        (41, Any Float64);
        (81, Any Float64);
        (21, Any Complex128);
        (41, Any Complex128);
        (81, Any Complex128);
      ]

(* The Jacobi matrix whose eigenvalues are [l] and whose eigenvectors'
   first components are [q], ‖q‖ = 1, by Lanczos on diag l from q,
   reorthogonalised twice against every earlier vector: its diagonal and
   subdiagonal. *)
let jacobi l q =
  let n = Array.length l in
  let dot x y = Array.fold_left ( +. ) 0. (Array.map2 ( *. ) x y) in
  let vs = Array.make n q in
  let alpha = Array.make n 0. and beta = Array.make (max 0 (n - 1)) 0. in
  for j = 0 to n - 1 do
    let w = Array.mapi (fun i x -> l.(i) *. x) vs.(j) in
    alpha.(j) <- dot vs.(j) w;
    for _ = 1 to 2 do
      for p = 0 to j do
        let c = dot vs.(p) w in
        Array.iteri (fun i x -> w.(i) <- w.(i) -. (c *. x)) vs.(p)
      done
    done;
    if j < n - 1 then begin
      beta.(j) <- sqrt (dot w w);
      vs.(j + 1) <- Array.map (fun x -> x /. beta.(j)) w
    end
  done;
  (alpha, beta)

(* Reference-LAPACK issue 1166's secular equation, 29 values and its 23rd
   root next to its pole, which LAPACK 3.12's laed4 does not solve in its 30
   steps, as the one merge of a tridiagonal matrix of order 30: halves of
   15, Jacobi matrices from their values and parts of z, the first's
   reversed so that its last row carries them, coupled by ρ / 2. The
   value 1.68e-5 sits in both halves, its weight split so that they weigh
   alike, and the merge deflates the two back into one. eigh's results
   meet check_eigh's relations. *)
let test_eigh_secular (b : Support.backend) () =
  let d =
    [|
      -8.9907411945275305e-17;
      3.1527281176230556e-06;
      7.8104209108493992e-06;
      1.4528378412105169e-05;
      1.6571840586254615e-05;
      1.6791959834500457e-05;
      1.6951003434697501e-05;
      1.6961635049587819e-05;
      1.6969218460422806e-05;
      1.7028037406879576e-05;
      1.9135232081591496e-05;
      2.1876238530929982e-05;
      2.1920146416725336e-05;
      3.9357203097119847e-05;
      1.0557423781645928e-04;
      1.3686127039388258e-04;
      1.3686300570614894e-04;
      1.3686313427158908e-04;
      1.3686314099616321e-04;
      1.3686314127052412e-04;
      1.3686314210337733e-04;
      1.3686314231692531e-04;
      1.3686314257213152e-04;
      5.3532577970471340e-02;
      9.9996866934433004e-01;
      1.0000000849390769e+00;
      1.0000000901678945e+00;
      1.0000000918404301e+00;
      1.0000001095998177e+00;
    |]
  and z =
    [|
      1.6700411548440888e-07;
      2.2704845744451106e-06;
      -6.8596999842130412e-06;
      -1.9813464524908256e-04;
      3.4676472662621390e-03;
      5.8131816598176476e-02;
      -2.4389840480820292e-03;
      2.2571085689296944e-03;
      -2.0150012240231657e-03;
      -9.7432047705138750e-03;
      7.3184880793391433e-04;
      -2.9319792346511997e-02;
      8.3364827297377855e-07;
      -8.9722126354645391e-09;
      7.0412738449665979e-01;
      -1.4042299148200350e-06;
      3.8731670039916887e-06;
      -5.4330381400333468e-07;
      4.4026694557354993e-07;
      2.2528424563293299e-07;
      3.6064772311683760e-06;
      2.8472995783701232e-07;
      8.3086036055888118e-07;
      2.8464273601162125e-02;
      -7.0642255076744132e-01;
      -5.2009238883566685e-08;
      8.6348330718758654e-08;
      -2.9664496252475970e-08;
      1.4932776629316714e-09;
    |]
  and rho = 6.2964808955495258e-05 in
  (* The first half: d's 9th to 22nd values and the split one, 5th; the
     second: the others. Its weights z² sum to half the whole's. *)
  let split = 5 in
  let first = Array.append (Array.init 14 (fun i -> 9 + i)) [| split |] in
  let second =
    Array.of_list (List.filter (fun i -> i < 9 || i > 22) (List.init 29 Fun.id))
  in
  let w = Array.map (fun x -> x *. x) z in
  let total = Array.fold_left ( +. ) 0. w in
  let part ix =
    Array.fold_left (fun s i -> if i = split then s else s +. w.(i)) 0. ix
  in
  let x = (total /. 2.) -. part first in
  let weights ix share =
    let v = Array.map (fun i -> if i = split then share else w.(i)) ix in
    let t = Array.fold_left ( +. ) 0. v in
    Array.map (fun x -> sqrt (x /. t)) v
  in
  let a1, b1 = jacobi (Array.map (fun i -> d.(i)) first) (weights first x) in
  let a2, b2 =
    jacobi (Array.map (fun i -> d.(i)) second) (weights second (w.(split) -. x))
  in
  let rev v =
    Array.init (Array.length v) (fun i -> v.(Array.length v - 1 - i))
  in
  let coupling = rho *. total /. 2. in
  let diag = Array.append (rev a1) a2
  and off = Array.concat [ rev b1; [| coupling |]; b2 ] in
  diag.(14) <- diag.(14) +. coupling;
  diag.(15) <- diag.(15) +. coupling;
  let n = 30 in
  let a =
    Array.init (n * n) (fun p ->
        let i = p / n and j = p mod n in
        let v =
          if i = j then diag.(i)
          else if abs (i - j) = 1 then off.(min i j)
          else 0.
        in
        { Complex.re = v; im = 0. })
  in
  let dt = D.Any D.Float64 in
  let x = of_values dt [| n; n |] a in
  match run b (Eigh true) [| x |] with
  | Some y ->
      check_eigh ~underflow:b.underflow dt ~e:0 ~count:1 ~n (values x)
        (values y.(0))
        (values y.(1))
  | None -> ()

(* Matrices whose first row past its diagonal is tiny beside the rest,
   [d r r r] over [0 M], M = s [[1 2 3] [2 -1 1] [3 1 -2]], whose
   reduction's first right reflector takes the row's rest r. In float64
   (r = 1e-300, s = 1e-138) r is below the least normal number over u,
   so the reflector scales it up before it normalises it; in float32
   (r = 1e-30, s = 1e-14, d = 1e-12) r is near the least normal number,
   and M times r is subnormal. Neither matrix is scaled as a whole: their
   largest magnitudes are above svd's threshold. svd's results meet their
   relations. *)
let test_svd_tiny_rows (b : Support.backend) () =
  List.iter
    (fun (dt, d, r, s) ->
      let m = [| 1.; 2.; 3.; 2.; -1.; 1.; 3.; 1.; -2. |] in
      let a =
        Array.init 16 (fun p ->
            let i = p / 4 and j = p mod 4 in
            let v =
              if i = 0 then if j = 0 then d else r
              else if j = 0 then 0.
              else s *. m.(((i - 1) * 3) + j - 1)
            in
            { Complex.re = v; im = 0. })
      in
      let x = of_values dt [| 4; 4 |] a in
      match run b (Svd (Some Reduced)) [| x |] with
      | Some y ->
          check_svd ~underflow:b.underflow dt ~e:0 ~count:1 ~m:4 ~n:4 ~uc:4
            ~vr:4 (values x)
            (values y.(0))
            (values y.(1))
            (values y.(2))
      | None -> ())
    [
      (D.Any D.Float64, 1e-138, 1e-300, 1e-138);
      (D.Any D.Float32, 1e-12, 1e-30, 1e-14);
    ]

(* The rank-one [1 (1 + i) η] over two rows of zeros, η the least
   subnormal: the first row's rest [η] lies beside 1 − i, the reflector's
   divisor 1 + √2 − i more than the largest finite number times η. Its
   singular values are √3, 0 and 0, √2, 0 and 0 on reals, which keep
   [1 1 η]. svd's results meet their relations, its values within
   svd_bound ‖a‖₂ + svd_term of those, on every dtype. *)
let test_svd_spread_row bounds (b : Support.backend) () =
  List.iter
    (fun dt ->
      let eta = Float.ldexp 1. (-tiny ~bits:0 dt) in
      let z re im = { Complex.re; im } in
      let a = Array.make 9 Complex.zero in
      a.(0) <- z 1. 0.;
      a.(1) <- z 1. 1.;
      a.(2) <- z eta 0.;
      let x = of_values dt [| 3; 3 |] a in
      match (run b (Svd (Some Reduced)) [| x |], run b (Svd None) [| x |]) with
      | Some y, Some y' ->
          check_svd ~underflow:b.underflow dt ~e:0 ~count:1 ~m:3 ~n:3 ~uc:3
            ~vr:3 (values x)
            (values y.(0))
            (values y.(1))
            (values y.(2));
          let g = svd_bound dt ~m:3 ~n:3 in
          let h = bounds.alone ~e:0 dt ((16 * 3) + 100) in
          let norm = sqrt (if is_complex dt then 3. else 2.) in
          let exact = [| norm; 0.; 0. |] in
          let worst = { ratio = 0.; where = "" } in
          List.iter
            (fun (msg, s) ->
              Array.iteri
                (fun j (v : Complex.t) ->
                  worse worst
                    ~bound:((g *. norm) +. h)
                    ~residual:(Float.abs (v.re -. exact.(j)))
                    (fun () ->
                      Format.asprintf "%a: %s %d is %h" pp_dtype dt msg j v.re))
                s)
            [ ("value", values y.(0)); ("value alone", values y'.(0)) ];
          check_worst worst
      | _ -> ())
    dtypes

(* Eight matrices of order 32 whose first 10 rows draw parts near 2^400
   (2^50 at single precision) and whose others are parts of ± the least
   subnormal: of rank 10 above the least normal number. Each sweep of an
   iteration shrinks the other 22 directions' rounding only by some
   orders of magnitude, so that one which carries them toward the least
   normal number does not converge. svd's results meet check_svd's
   relations, and its values alone lie near the vectors' call's. *)
let test_svd_deficient bounds (b : Support.backend) dt =
  let n = 32 and rank = 10 and count = 8 in
  let r = Random.State.make [| n |] in
  let top = match dt with D.Any (D.Float32 | D.Complex64) -> 50 | _ -> 400 in
  let eta = Float.ldexp 1. (-tiny ~bits:0 dt) in
  let part p =
    let x = uniform r in
    if p / n mod n < rank then Float.ldexp x top else Float.copy_sign eta x
  in
  let v =
    Array.init
      (count * n * n)
      (fun p ->
        let re = part p in
        { Complex.re; im = (if is_complex dt then part p else 0.) })
  in
  let x = of_values dt [| count; n; n |] v in
  match (run b (Svd (Some Reduced)) [| x |], run b (Svd None) [| x |]) with
  | Some y, Some y' ->
      let a = values x and s = values y.(0) in
      check_svd ~underflow:b.underflow dt ~e:0 ~count ~m:n ~n ~uc:n ~vr:n a s
        (values y.(1))
        (values y.(2));
      check_values bounds dt ~e:0 ~count ~m:n ~n a s (values y'.(0))
  | _ -> ()

(* svd's results on [x], [count] matrices of order [n], meet check_svd's
   relations, and its values alone lie near the vectors' call's. *)
let check_square bounds (b : Support.backend) dt ~count ~n x =
  match (run b (Svd (Some Reduced)) [| x |], run b (Svd None) [| x |]) with
  | Some y, Some y' ->
      let a = values x and s = values y.(0) in
      check_svd ~underflow:b.underflow dt ~e:0 ~count ~m:n ~n ~uc:n ~vr:n a s
        (values y.(1))
        (values y.(2));
      check_values bounds dt ~e:0 ~count ~m:n ~n a s (values y'.(0))
  | _ -> ()

(* 16384 matrices of order 2 of parts drawn in [-1, 1]. On a few, rounding
   holds the columns' computed cosine just above an iteration's tolerance,
   where a rotation of a few ulps gives the same cosine back sweep after
   sweep. svd's results meet check_svd's relations, and its values alone
   lie near the vectors' call's. *)
let test_svd_pairs bounds (b : Support.backend) dt =
  let n = 2 and count = 16384 in
  let r = Random.State.make [| n |] in
  let v =
    Array.init
      (count * n * n)
      (fun _ ->
        let re = uniform r in
        { Complex.re; im = (if is_complex dt then uniform r else 0.) })
  in
  check_square bounds b dt ~count ~n (of_values dt [| count; n; n |] v)

(* Matrices of order 2, row-major, a complex element as its two parts, on
   which a summation order held the columns' computed cosine at about 2 u,
   above Jacobi's tolerance, while each sweep's rotation of a few ulps
   traded two states of a column for each other until the sweeps ran out.
   Each failed alone, as NaN values, on some order; svd's results meet
   check_svd's relations on all of them. *)
let svd_cycles (dt : D.any) =
  match dt with
  | Any Float32 ->
      [ [| -0x1.04ded8p-2; -0x1.bac784p-3; -0x1.9e5444p-6; 0x1.50953ap-2 |] ]
  | Any Float64 ->
      [
        [|
          -0x1.4c384a0d59352p-1;
          0x1.23e6642f3eb50p-4;
          0x1.732835ab33e00p-2;
          -0x1.16b8b38709512p-1;
        |];
      ]
  | Any Complex64 ->
      [
        [|
          -0x1.225586p-2;
          0x1.847c8ep-2;
          0x1.3ac5fep-1;
          0x1.803328p-2;
          0x1.06d6c6p-1;
          -0x1.948e5ap-1;
          -0x1.316392p-3;
          -0x1.d73f28p-3;
        |];
        [|
          0x1.ef57f4p-2;
          0x1.4264a6p-2;
          -0x1.5da694p-1;
          0x1.a279b2p-1;
          -0x1.1e7284p-1;
          0x1.f38ba0p-1;
          -0x1.2c8b8ap-2;
          -0x1.235ff2p-3;
        |];
      ]
  | Any Complex128 ->
      [
        [|
          -0x1.a36037df3a874p-2;
          0x1.e5d5e55dc7720p-1;
          -0x1.194e2472a8cd0p-2;
          0x1.4dd8b4cf5f594p-1;
          0x1.c9cd65d5fdfb0p-2;
          -0x1.546f23cb2e4dap-1;
          -0x1.5a8f00571cd08p-1;
          -0x1.974928e1bb366p-1;
        |];
        [|
          0x1.a584c6137a380p-3;
          -0x1.c3b3533fc6a76p-1;
          0x1.06c8f63684200p-3;
          -0x1.18e58af641ab8p-2;
          0x1.1fd25cb6acf68p-2;
          -0x1.a8cc4584d80e4p-2;
          0x1.fe24d880f2840p-6;
          -0x1.9b81fd1b5f83ap-1;
        |];
      ]
  | _ -> []

let test_svd_cycles bounds (b : Support.backend) dt =
  let n = 2 and ms = svd_cycles dt in
  let count = List.length ms in
  let element m i =
    if is_complex dt then { Complex.re = m.(2 * i); im = m.((2 * i) + 1) }
    else { Complex.re = m.(i); im = 0. }
  in
  let v =
    Array.concat (List.map (fun m -> Array.init (n * n) (element m)) ms)
  in
  check_square bounds b dt ~count ~n (of_values dt [| count; n; n |] v)

(* Reference-LAPACK issue 255's upper bidiagonal of order 1000, its
   diagonal then its superdiagonal in golden/linalg, on which a deflation
   of the merges at 8 u lost u's and vh's orthogonality in pairs of
   vectors. svd's results meet its bound element by element: |(uᵀu − I)_ij|,
   |(vh vhᵀ − I)_ij| <= g and |(a − u diag s vh)_ij| <= g ‖a‖_F. The
   products are the kernels' own float64 contractions, which test_contract
   holds within their bound: 1000 terms rounded fewer than 100 times, far
   below g. *)
let test_svd_deflation (b : Support.backend) () =
  let n = 1000 in
  let v =
    In_channel.with_open_text "golden/linalg/bidiagonal-255.txt"
      In_channel.input_lines
    |> List.map float_of_string |> Array.of_list
  in
  let a = Array.make (n * n) 0. in
  for i = 0 to n - 1 do
    a.((i * n) + i) <- v.(i);
    if i < n - 1 then a.((i * n) + i + 1) <- v.(n + i)
  done;
  let x = A.Any (A.of_array D.Float64 [| n; n |] a) in
  match run b (Svd (Some Reduced)) [| x |] with
  | None -> ()
  | Some y ->
      let module K = (val b.kernels) in
      let f64 y = A.expect D.Float64 y in
      let s = f64 y.(0) and u = f64 y.(1) and vh = f64 y.(2) in
      (* The n × n product of [p] and [q] contracted along [contracting]. *)
      let product ~contracting p q =
        let dst = A.create Rig.host D.Float64 [| n; n |] in
        let op x : Nx_kernel.operand = { array = A.Any x; scale = None } in
        match
          K.contract ~batch:[||] ~contracting ~segments:None
            ~acc:(D.Any D.Float64) ~dst ~init:None (op p) (op q)
        with
        | A.Done -> A.to_array dst
        | r -> failf "a contraction answered %a" pp_answer r
      in
      let sv = A.to_array s in
      let us =
        A.of_array D.Float64 [| n; n |]
          (Array.mapi (fun p x -> x *. sv.(p mod n)) (A.to_array u))
      in
      let uu = product ~contracting:[| (0, 0) |] u u in
      let vv = product ~contracting:[| (1, 1) |] vh vh in
      let usv = product ~contracting:[| (1, 0) |] us vh in
      let g = svd_bound (D.Any D.Float64) ~m:n ~n in
      let norm = sqrt (Array.fold_left (fun t x -> t +. (x *. x)) 0. a) in
      let w = { ratio = 0.; where = "" } in
      let gram msg x =
        Array.iteri
          (fun p t ->
            let i = p / n and j = p mod n in
            let t = t -. if i = j then 1. else 0. in
            worse w ~bound:g ~residual:(Float.abs t) (fun () ->
                Printf.sprintf "%s, element (%d, %d)" msg i j))
          x
      in
      gram "uᵀu - I" uu;
      gram "vh vhᵀ - I" vv;
      Array.iteri
        (fun p t ->
          worse w ~bound:(g *. norm)
            ~residual:(Float.abs (a.(p) -. t))
            (fun () ->
              Printf.sprintf "a - u diag s vh, element (%d, %d)" (p / n)
                (p mod n)))
        usv;
      check_worst w

(* The GPU libraries

   What the suites of nx.cuda and nx.amd share: a case of one matrix, QR
   at the ends of the exponent range, the unblocked algorithm on the host
   and its bits, QR's bits whatever groups its rows split over, and a
   matrix's bits in a batch. *)

(* A case of [dt], order [n] and [r] columns, one matrix. *)
let fixed ?(seed = 7) ?(triangle = Nx_kernel.Lower) ?(adjoint = false) dt n r =
  {
    dt;
    batch = [||];
    n;
    r;
    triangle;
    adjoint;
    unit_diagonal = false;
    seed;
    how = Contiguous;
    scale = Plain;
  }

(* QR of the [count] matrices of [m] x [n] of [v], [batch] their axes: every
   result a number and within its bound, residuals taken on the values scaled
   by 2^e. *)
let qr_in_range (b : Support.backend) ~msg dt ~e batch m n v =
  let x = of_values dt (Array.append batch [| m; n |]) v in
  match run b (Qr Reduced) [| x |] with
  | None -> ()
  | Some y ->
      Array.iteri
        (fun i y ->
          let w = values y in
          equal
            ~msg:(Printf.sprintf "%s: numbers in result %d" msg i)
            int
            ((if is_complex dt then 2 else 1) * Array.length w)
            (numbers dt w))
        y;
      check_qr ~underflow:b.underflow dt ~e
        ~count:(Array.fold_left ( * ) 1 batch)
        ~m ~n ~qc:(min m n)
        (up e (values x))
        (values y.(0))
        (up e (values y.(1)))

(* A matrix of [m] x [n] of [dt], row [i] scaled by [scale i]. *)
let rows_scaled ?(batch = [||]) dt m n scale =
  let _, x = lu_operand { (fixed ~seed:10 dt m n) with batch } in
  Array.mapi
    (fun k z -> Complex.mul z { re = scale (k / n mod m); im = 0. })
    (values x)

(* QR of matrices scaled below the least normal number, past it, and near
   the largest, through its one launch, its blocks and its meetings. *)
let test_qr_scaled (b : Support.backend) () =
  let f32 = [ (1e20, -67); (1e-20, 66); (1e-40, 133) ]
  and f64 = [ (1e300, -997); (1e-300, 997); (1e-310, 1030) ] in
  List.iter
    (fun (dt, scales) ->
      List.iter
        (fun (batch, m, n) ->
          List.iter
            (fun (scale, e) ->
              let msg =
                Format.asprintf "%a %dx%d scaled by %g" pp_dtype dt m n scale
              in
              qr_in_range b ~msg dt ~e batch m n
                (rows_scaled ~batch dt m n (fun _ -> scale)))
            scales)
        [ ([| 4 |], 8, 8); ([||], 40, 40); ([||], 300, 20); ([||], 300, 40) ])
    D.
      [
        (Any Float32, f32);
        (Any Complex64, f32);
        (Any Float64, f64);
        (Any Complex128, f64);
      ]

(* QR of matrices of fewer rows than columns in one launch, each after a QR of
   as many columns whose results are NaN. Every core of a GPU ran that one, and
   a group starts with what the last left in its memory: a sum over the columns
   past the last reflector would read its NaN. *)
let test_qr_wide (b : Support.backend) () =
  let nans = { Complex.re = Float.nan; im = Float.nan } in
  List.iter
    (fun dt ->
      List.iter
        (fun (m, n) ->
          let shape = [| 2048; n; n |] in
          let v = Array.make (2048 * n * n) nans in
          ignore (run b (Qr Reduced) [| of_values dt shape v |]);
          let msg = Format.asprintf "%a %dx%d" pp_dtype dt m n in
          qr_in_range b ~msg dt ~e:0 [| 256 |] m n
            (rows_scaled ~batch:[| 256 |] dt m n (fun _ -> 1.)))
        [ (1, 2); (1, 3); (2, 5); (7, 8); (3, 16); (15, 16) ])
    D.[ Any Float32; Any Complex64; Any Float64; Any Complex128 ]

(* The unblocked algorithm on the host *)

(* Arithmetic of a routine's format, on doubles holding its values: a
   float32 sum, product, quotient and square root are the double's rounded
   once more, which gives the float32 result (the double holds twice its
   bits and two more); a fused multiply-add rounds its exact value once. *)
let round32 x = Int32.float_of_bits (Int32.bits_of_float x)

(* A zero of [x]'s sign where [x] is below float32's least normal number: what a
   library that flushes [underflow] reads of a subnormal operand, and gives for
   a result below it. *)
let flush32 x = if Float.abs x < 0x1p-126 then Float.copy_sign 0. x else x

(* The exact a b + c of float32s as s + e: a b is exact in a double, and TwoSum
   gives the error of its sum. *)
let[@inline] fma_exact a b c =
  let p = a *. b in
  let s = p +. c in
  let z = s -. p in
  (s, p -. (s -. z) +. (c -. z))

(* s + e rounded to float32: s's rounding unless s is the midpoint of two
   float32s, where e breaks the tie. *)
let[@inline] round_exact s e =
  let r = round32 s in
  if e = 0. || r = s then r
  else
    let step x up =
      let bits = Int32.bits_of_float x in
      let bits =
        if (x > 0. || (x = 0. && up)) = up then Int32.add bits 1l
        else Int32.sub bits 1l
      in
      Int32.float_of_bits bits
    in
    let other = step r (s > r) in
    if s -. r = other -. s then if e > 0. = (other > r) then other else r else r

let[@inline] fmaf a b c =
  let s, e = fma_exact a b c in
  round_exact s e

(* fma in float32 where results below the least normal number flush: the exact s
   + e, not its rounding, decides. The product is not flushed, as nx_kinds.h
   states of Metal: fma(2^-64, 2^-64, 2^-126) is 1.25 2^-126. *)
let[@inline] fmaf_flush a b c =
  let s, e = fma_exact a b c in
  let below =
    Float.abs s < 0x1p-126
    || Float.abs s = 0x1p-126
       && e <> 0.
       && Float.sign_bit e <> Float.sign_bit s
  in
  if below then Float.copy_sign 0. s else round_exact s e

(* A format's fused multiply-add, named, so that a loop calls it directly. *)
type fused = Fmaf | Fmaf_flush | Fma

let[@inline] fused f a b c =
  match f with
  | Fmaf -> fmaf a b c
  | Fmaf_flush -> fmaf_flush a b c
  | Fma -> Float.fma a b c

(* A format's arithmetic: its fused multiply-add, as a function and by name,
   the rounding of a double's result into it, its reads of an operand, and
   nx_kinds.h's constants for Fdiv's scaling of a tiny dividend. *)
type arith = {
  fma : float -> float -> float -> float;
  fused : fused;
  rnd : float -> float;
  read : float -> float;
  cx : bool;
  tiny : float;
  up : float;
  down : float;
}

let arith ~underflow (D.Any dt as d) =
  let cx = is_complex d in
  let f32 =
    {
      fma = fmaf;
      fused = Fmaf;
      rnd = round32;
      read = Fun.id;
      cx;
      tiny = 0x1p-102;
      up = 0x1p25;
      down = 0x1p-25;
    }
  in
  match (dt, underflow) with
  | (D.Float32 | D.Complex64), Support.Gradual -> f32
  | (D.Float32 | D.Complex64), Support.Flush ->
      let rnd x = round32 (flush32 x) in
      { f32 with fma = fmaf_flush; fused = Fmaf_flush; rnd; read = flush32 }
  | _ ->
      {
        fma = Float.fma;
        fused = Fma;
        rnd = Fun.id;
        read = Fun.id;
        cx;
        tiny = 0x1p-969;
        up = 0x1p54;
        down = 0x1p-54;
      }

(* The operands as the routine reads them. *)
let read ar =
  Array.map (fun (z : Complex.t) ->
      { Complex.re = ar.read z.re; im = ar.read z.im })

(* c + a b by the fused multiply-add [f]: one on reals, two a part on complex
   numbers ([cx]), the terms in nx_kernel.mli's order; its real part, then its
   imaginary part, of the parts given. *)
let[@inline] mac_re f ~cx cre are aim bre bim =
  if cx then fused f (-.aim) bim (fused f are bre cre) else fused f are bre cre

let[@inline] mac_im f cim are aim bre bim =
  fused f aim bre (fused f are bim cim)

(* Each x / d: by d's real part where its imaginary part is 0, else Smith's
   quotient as nx_kinds.h's Fdiv computes it, each operation in the format: p
   the divisor's larger part and q the other, r = q / p, x and y the dividend's
   parts in the same roles, scaled up first where both are below [tiny]. *)
let divd ar (xs : Complex.t array) (d : Complex.t) =
  let div x y = ar.rnd (x /. y) and mul x y = ar.rnd (x *. y) in
  if d.im = 0. then
    Array.map
      (fun (x : Complex.t) ->
        { Complex.re = div x.re d.re; im = div x.im d.re })
      xs
  else
    let big = Float.abs d.re >= Float.abs d.im in
    let p = if big then d.re else d.im and q = if big then d.im else d.re in
    let r = div q p in
    let den = ar.fma r q p in
    Array.map
      (fun (a : Complex.t) ->
        let tiny = Float.abs a.re < ar.tiny && Float.abs a.im < ar.tiny in
        let up = if tiny then ar.up else 1. in
        let down = if tiny then ar.down else 1. in
        let are = mul a.re up and aim = mul a.im up in
        let x = if big then are else aim and y = if big then aim else are in
        let im = if big then ar.fma (-.r) x y else ar.fma r x (-.y) in
        {
          Complex.re = mul (div (ar.fma r y x) den) down;
          im = mul (div im den) down;
        })
      xs

let is_zero (z : Complex.t) = z.re = 0. && z.im = 0.

(* LU's factors, as {!bits}' parts, pivots and perm of the m x n matrix
   [x], the unblocked right-looking algorithm with the contract's search.
   The update, about m n² multiply-adds, runs on the parts by the format's
   named fma: tall operands take tens of millions. *)
let lu_ref ~underflow ~m ~n x =
  let (A.Any x0) = x in
  let ar = arith ~underflow (D.Any (A.dtype x0)) in
  let w = if ar.cx then 2 else 1 in
  let a = Array.map ar.read (bits x) and k = min m n in
  let at i j = ((i * n) + j) * w in
  let im p = if w = 2 then a.(p + 1) else 0. in
  let elt p = { Complex.re = a.(p); im = im p } in
  let mag p = ar.rnd (Float.abs a.(p) +. Float.abs (im p)) in
  let piv = Array.make k 0 and perm = Array.init m Fun.id in
  let f = ar.fused in
  for j = 0 to k - 1 do
    let p = ref j and best = ref (mag (at j j)) in
    for i = j + 1 to m - 1 do
      let g = mag (at i j) in
      if g > !best then begin
        best := g;
        p := i
      end
    done;
    piv.(j) <- !p;
    if !p <> j then begin
      for c = 0 to (w * n) - 1 do
        let t = a.(at j 0 + c) in
        a.(at j 0 + c) <- a.(at !p 0 + c);
        a.(at !p 0 + c) <- t
      done;
      let t = perm.(j) in
      perm.(j) <- perm.(!p);
      perm.(!p) <- t
    end;
    let d = elt (at j j) in
    let below = Array.init (m - j - 1) (fun t -> elt (at (j + 1 + t) j)) in
    let ls = if is_zero d then below else divd ar below d in
    for i = j + 1 to m - 1 do
      let l = ls.(i - j - 1) in
      let p = at i j in
      a.(p) <- l.re;
      if w = 2 then a.(p + 1) <- l.im;
      (* c - l u, as mac_re orders the terms. *)
      if w = 1 then
        for c = j + 1 to n - 1 do
          let p = at i c in
          a.(p) <- fused f (-.l.re) a.(at j c) a.(p)
        done
      else
        for c = j + 1 to n - 1 do
          let p = at i c and q = at j c in
          let re = fused f (-.l.re) a.(q) a.(p) in
          let im = fused f (-.l.re) a.(q + 1) a.(p + 1) in
          a.(p) <- fused f l.im a.(q + 1) re;
          a.(p + 1) <- fused f (-.l.im) a.(q) im
        done
    done
  done;
  (a, piv, perm)

(* Cholesky's lower factor of the n x n [a], or None where a pivot is not
   positive. The update, about n³ / 6 multiply-adds, runs on the parts by the
   format's named fma ({!mac_re}). *)
let cholesky_ref ~underflow dt ~n (a : Complex.t array) =
  let ar = arith ~underflow dt in
  let a = read ar a in
  let re = Array.map (fun (z : Complex.t) -> z.re) a in
  let im = Array.map (fun (z : Complex.t) -> z.im) a in
  let f = ar.fused in
  let ok = ref true in
  for j = 0 to n - 1 do
    let d = re.((j * n) + j) in
    if not (d > 0.) then ok := false;
    let s = ar.rnd (Float.sqrt d) in
    let col =
      divd ar
        (Array.init (n - j - 1) (fun t ->
             let p = ((j + 1 + t) * n) + j in
             { Complex.re = re.(p); im = im.(p) }))
        { Complex.re = s; im = 0. }
    in
    Array.iteri
      (fun t (l : Complex.t) ->
        let p = ((j + 1 + t) * n) + j in
        re.(p) <- l.re;
        im.(p) <- l.im)
      col;
    re.((j * n) + j) <- s;
    im.((j * n) + j) <- 0.;
    for i = j + 1 to n - 1 do
      let bre = re.((i * n) + j) and bim = im.((i * n) + j) in
      for c = j + 1 to i do
        (* c - conj(a_cj) a_ij: c + x a_ij, x = -conj(a_cj) = (-re, im). *)
        let p = (i * n) + c and q = (c * n) + j in
        let xre = -.re.(q) and xim = im.(q) in
        let r = mac_re f ~cx:ar.cx re.(p) xre xim bre bim in
        if ar.cx then im.(p) <- mac_im f im.(p) xre xim bre bim;
        re.(p) <- r
      done
    done
  done;
  if not !ok then None
  else
    Some
      (Array.init (n * n) (fun k ->
           if k mod n > k / n then Complex.zero
           else { Complex.re = re.(k); im = im.(k) }))

(* x with op(a) x = b, n x n [a] and n x r [b], substituting from the first row
   of a lower op(a), from the last of an upper one, each row's sums on the parts
   by the format's named fma ({!mac_re}). *)
let solve_ref ~underflow dt ~n ~r ~upper ~adjoint ~unit (a : Complex.t array)
    (b : Complex.t array) =
  let ar = arith ~underflow dt in
  let a = read ar a in
  let op i q =
    if adjoint then Complex.conj a.((q * n) + i) else a.((i * n) + q)
  in
  let x = read ar b in
  let f = ar.fused in
  let zero = ref false in
  for t = 0 to n - 1 do
    let i = if upper then n - 1 - t else t in
    let row =
      Array.init r (fun j ->
          let v = x.((i * r) + j) in
          let vre = ref v.re and vim = ref v.im in
          for u = 0 to t - 1 do
            let q = if upper then n - 1 - u else u in
            let o = op i q and y = x.((q * r) + j) in
            (* v - o y: v + (-o) y. *)
            let are = -.o.re and aim = -.o.im in
            let re = mac_re f ~cx:ar.cx !vre are aim y.re y.im in
            if ar.cx then vim := mac_im f !vim are aim y.re y.im;
            vre := re
          done;
          { Complex.re = !vre; im = !vim })
    in
    let row =
      if unit then row
      else begin
        if is_zero (op i i) then zero := true;
        divd ar row (op i i)
      end
    in
    Array.blit row 0 x (i * r) r
  done;
  if !zero then
    Array.map (fun _ -> { Complex.re = Float.nan; im = Float.nan }) x
  else x

(* Bits as same_bits compares them, any NaN as one. *)
let nan_bits a =
  Array.map (fun f -> if Float.is_nan f then Float.nan else f) (bits a)

let same msg want got = equal ~msg same_bits (nan_bits want) (nan_bits got)

let lu_unblocked (b : Support.backend) c =
  let dt = c.dt in
  let cols, x = lu_operand c in
  match run b Lu [| x |] with
  | None -> ()
  | Some y ->
      let m = c.n in
      let lu, piv, perm = lu_ref ~underflow:b.underflow ~m ~n:cols x in
      same "lu" (of_parts dt [| m; cols |] lu) y.(0);
      equal ~msg:"lu's pivots" (array int) piv (int64s y.(1));
      equal ~msg:"lu's perm" (array int) perm (int64s y.(2))

let law_unblocked (b : Support.backend) c =
  let c = one c in
  let dt = c.dt in
  lu_unblocked b c;
  (let x = cholesky_operand c in
   match run b (Cholesky Lower) [| x |] with
   | None -> ()
   | Some y -> (
       match cholesky_ref ~underflow:b.underflow dt ~n:c.n (values x) with
       | Some l -> same "cholesky" (of_values dt (square c) l) y.(0)
       | None -> equal ~msg:"cholesky fails" int 0 (numbers dt (values y.(0)))));
  let ops = solve_operands c in
  match run b (solve c) ops with
  | None -> ()
  | Some y ->
      let upper = c.triangle = Upper <> c.adjoint in
      let x =
        solve_ref ~underflow:b.underflow dt ~n:c.n ~r:c.r ~upper
          ~adjoint:c.adjoint ~unit:c.unit_diagonal
          (values ops.(0))
          (values ops.(1))
      in
      same "solve" (of_values dt [| c.n; c.r |] x) y.(0)

(* Matrix [k] of a batch of one batch axis, a fresh C-contiguous array on
   the host: its bytes alone move. *)
let alone k (A.Any x) =
  let s = Nx_array.Layout.shape (A.layout x) in
  let r = Iarray.length s in
  let range i e =
    if i = 0 then { M.start = k; count = 1; step = 1 }
    else { M.start = 0; count = e; step = 1 }
  in
  let one = Iarray.init (r - 1) (fun i -> Iarray.get s (i + 1)) in
  let v = Option.get (A.move (M.Slice (Iarray.mapi range s)) x) in
  let v = Option.get (A.move (M.Reshape one) v) in
  let y = A.create Rig.host (A.dtype x) one in
  A.transfer ~src:v ~dst:y;
  A.Any y

(* The first matrix of [x], of one batch axis, as a view. *)
let first (A.Any x) =
  let s = Iarray.to_array (Nx_array.Layout.shape (A.layout x)) in
  let whole e = { Nx_array.Move.start = 0; count = e; step = 1 } in
  let one =
    Array.mapi
      (fun i e -> if i = 0 then { (whole e) with count = 1 } else whole e)
      s
  in
  A.Any (Option.get (A.move (Nx_array.Move.Slice (Iarray.of_array one)) x))

(* QR of the matrix [x] of [m] rows and [n] columns alone, its rows split over
   several blocks a step, has the bits it has in a batch of 50, whose
   matrices take a block each. The batch is the matrix broadcast. Its
   results alone. *)
let qr_alone_as_batched (b : Support.backend) ~msg (m, n) (A.Any x) =
  let x = Support.on b x in
  let batch =
    Option.get
      (A.move (Nx_array.Move.Broadcast (Iarray.of_array [| 50; m; n |])) x)
  in
  match
    (run b (Qr Reduced) [| A.Any batch |], run b (Qr Reduced) [| A.Any x |])
  with
  | Some y, Some z ->
      Array.iteri
        (fun i z -> same (Printf.sprintf "%s: result %d" msg i) (first y.(i)) z)
        z;
      Some z
  | _ -> None

(* 300 rows over 2 blocks, 4500 over 18, and 32768 over 128, the most a
   panel's rows split into. *)
let qr_blocks b dt (m, n) =
  let _, x = lu_operand { (fixed ~seed:10 dt m n) with batch = [| 1 |] } in
  ignore (qr_alone_as_batched b ~msg:(Printf.sprintf "%dx%d" m n) (m, n) x)

(* QR of columns whose runs of 256 rows lie apart in the exponent range, each
   run summed at a scale of its own: runs at both ends of the range, and a
   small and a subnormal run among zeros, within their bounds, which a small
   run lost would exceed; and one element that is
   not finite, which leaves the columns before its own their bits of [r] and
   no finite diagonal in its own. *)
let test_qr_runs (b : Support.backend) () =
  let m = 1200 and n = 20 in
  List.iter
    (fun (dt, tiny, low, small, huge, large) ->
      let named what = Format.asprintf "%a, %s" pp_dtype dt what in
      let alike msg v =
        qr_alone_as_batched b ~msg (m, n) (of_values dt [| 1; m; n |] v)
      in
      let scaled scales = rows_scaled dt m n (fun i -> scales.(i / 256)) in
      List.iter
        (fun (what, e, scales) ->
          let v = scaled scales and msg = named what in
          qr_in_range b ~msg dt ~e [||] m n v;
          ignore (alike msg v))
        [
          ("runs at both ends", large, [| tiny; huge; 1.; tiny; huge |]);
          ("small runs among zeros", small, [| 0.; low; 0.; tiny; 0. |]);
        ];
      let plain = scaled (Array.make 5 1.) in
      let finite = alike (named "runs near one") plain in
      List.iter
        (fun bad ->
          let msg = named (Printf.sprintf "%g in column 3" bad) in
          let v = Array.copy plain in
          v.((700 * n) + 3) <- { re = bad; im = 0. };
          match (finite, alike msg v) with
          | Some y, Some z ->
              let before r =
                Array.init (3 * n) (fun k -> (values r).((k mod n * n) + (k / n)))
              in
              let column r = of_values dt [| 3 * n |] (before r) in
              same (msg ^ ": r's columns before it") (column y.(1)) (column z.(1));
              is_false
                ~msg:(msg ^ ": r's diagonal there is finite")
                (Float.is_finite (values z.(1)).((3 * n) + 3).re)
          | _ -> ())
        [ Float.nan; Float.infinity; Float.neg_infinity ])
    D.
      [
        (Any Float32, 0x1p-140, 0x1p-120, 133, 0x1p120, -67);
        (Any Complex64, 0x1p-140, 0x1p-120, 133, 0x1p120, -67);
        (Any Float64, 0x1p-1060, 0x1p-1000, 1030, 0x1p1000, -997);
        (Any Complex128, 0x1p-1060, 0x1p-1000, 1030, 0x1p1000, -997);
      ]

(* A matrix in a batch of others has the bits it has alone. A case makes
   all its calls before it reads any result, so that the device runs them
   without a round trip between. *)
let law_batch (b : Support.backend) c =
  let c = { c with batch = [| 3 |] } in
  let check name r ops =
    match run b r ops with
    | None -> fun () -> ()
    | Some y ->
        let alone_runs =
          List.init 3 (fun k -> run b r (Array.map (alone k) ops))
        in
        fun () ->
          List.iteri
            (fun k z ->
              match z with
              | None -> ()
              | Some z ->
                  Array.iteri
                    (fun i z ->
                      (* LU's positions are int64s, laws of their own. *)
                      if i = 0 || name <> "lu" then
                        equal
                          ~msg:
                            (Printf.sprintf "%s, matrix %d, result %d" name k i)
                          same_bits
                          (bits (alone k y.(i)))
                          (bits z))
                    z)
            alone_runs
  in
  let _, _, x = svd_operand c in
  List.iter
    (fun check -> check ())
    [
      check "cholesky" (Cholesky Lower) [| cholesky_operand c |];
      check "lu" Lu [| snd (lu_operand c) |];
      check "qr" (Qr (factors c)) [| snd (lu_operand c) |];
      check "solve" (solve c) (solve_operands c);
      check "eigh" (Eigh true) [| eigh_operand c |];
      check "eigh's values" (Eigh false) [| eigh_operand c |];
      check "svd" (Svd (Some (factors c))) [| x |];
      check "svd's values" (Svd None) [| x |];
      check "eig" (Eig true) [| eig_operand c |];
      check "eig's values" (Eig false) [| eig_operand c |];
    ]

(* A small eig's matrix has the bits it has alone beside matrices that
   iterate longer or not at all: a batch of 8 of order [n], drawn ones
   beside diagonal and upper triangular ones, which need no QR sweep, and
   one with a NaN, which skips every step. The orders reach both sides of
   each width a GPU library may give a group of threads that shares a warp
   with other matrices' groups. *)
let eig_neighbour_orders = [ 1; 2; 3; 4; 5; 7; 8; 9; 16; 17 ]

let test_eig_neighbours (b : Support.backend) () =
  let count = 8 in
  let matrix st dt n kind =
    Array.init (n * n) (fun e ->
        let i = e / n and j = e mod n in
        match kind with
        | 0 when i <> j -> Complex.zero
        | 1 when i > j -> Complex.zero
        | 2 when e = n * n / 2 -> { Complex.re = Float.nan; im = 0. }
        | _ -> draw st dt)
  in
  let check dt n seed r =
    let st = Random.State.make [| n; seed |] in
    let ms = List.init count (fun k -> matrix st dt n ((k + seed) mod 4)) in
    match run b r [| of_values dt [| count; n; n |] (Array.concat ms) |] with
    | None -> ()
    | Some all ->
        List.iteri
          (fun k m ->
            match run b r [| of_values dt [| n; n |] m |] with
            | None -> ()
            | Some one ->
                Array.iteri
                  (fun i z ->
                    equal
                      ~msg:
                        (Format.asprintf "%a %d x %d, seed %d, matrix %d, result %d"
                           pp_dtype dt n n seed k i)
                      same_bits (bits z)
                      (bits (alone k all.(i))))
                  one)
          ms
  in
  List.iter
    (fun dt ->
      List.iter
        (fun n ->
          for seed = 0 to 3 do
            check dt n seed (Eig true);
            check dt n seed (Eig false)
          done)
        eig_neighbour_orders)
    dtypes

(* Iteration limits

   [bound] is a GPU library's bound_iterations (nx_cuda.mli, nx_amd.mli): a
   matrix past a limit is NaN in every result, and its neighbours in the
   batch are not. *)

type bound = sweeps:int -> steps:int -> qr:int -> rotations:int -> unit

(* [f ()] under the limits given, the defaults restored after it. *)
let limited (bound : bound) ?(sweeps = 60) ?(steps = 30) ?(qr = 30)
    ?(rotations = 6) f =
  bound ~sweeps ~steps ~qr ~rotations;
  Fun.protect f ~finally:(fun () ->
      bound ~sweeps:60 ~steps:30 ~qr:30 ~rotations:6)

(* The parts of [x] that are not NaN, the imaginary ones of a complex
   dtype, and the count of its parts. *)
let parts (A.Any x) =
  let dt = D.Any (A.dtype x) and v = values (A.Any x) in
  (numbers dt v, Array.length v * if is_complex dt then 2 else 1)

let fails (b : Support.backend) r dt ~rows ~cols x =
  let diagonal =
    Array.init (rows * cols) (fun k ->
        if k / cols = k mod cols then
          { Complex.re = float_of_int ((k / cols) + 1); im = 0. }
        else Complex.zero)
  in
  let pair = of_values dt [| 2; rows; cols |] (Array.append x diagonal) in
  let lone = of_values dt [| rows; cols |] diagonal in
  match (run b r [| pair |], run b r [| lone |]) with
  | Some y, Some one ->
      Array.iteri
        (fun i y ->
          let msg what =
            Format.asprintf "%a %d x %d, result %d: %s" pp_dtype dt rows cols
              i what
          in
          equal ~msg:(msg "numbers in the drawn one") int 0
            (fst (parts (alone 0 y)));
          equal ~msg:(msg "the diagonal one is alone") same_bits
            (bits one.(i)) (bits (alone 1 y));
          let numbers, all = parts one.(i) in
          equal ~msg:(msg "numbers in the diagonal one") int all numbers)
        y
  | _ -> ()

(* [each_dtype check b ()] is [check b dt drawn st] at each dtype, [st]
   a fixed seed's state and [drawn rows cols] a plain draw of it. *)
let each_dtype check (b : Support.backend) () =
  List.iter
    (fun dt ->
      let st = Random.State.make [| 5 |] in
      let drawn rows cols = Array.init (rows * cols) (fun _ -> draw st dt) in
      check b dt drawn st)
    dtypes

let test_sweeps bound =
  each_dtype (fun b dt drawn st ->
      limited bound ~sweeps:1 (fun () ->
          let x = hermitian st dt 8 in
          fails b (Eigh true) dt ~rows:8 ~cols:8 x;
          fails b (Eigh false) dt ~rows:8 ~cols:8 x;
          let x = drawn 8 6 in
          fails b (Svd (Some Reduced)) dt ~rows:8 ~cols:6 x;
          fails b (Svd None) dt ~rows:8 ~cols:6 x))

let test_leaf_sweeps bound =
  each_dtype (fun b dt _ st ->
      limited bound ~sweeps:1 (fun () ->
          fails b (Eigh true) dt ~rows:40 ~cols:40 (hermitian st dt 40)))

let test_steps bound =
  each_dtype (fun b dt _ st ->
      limited bound ~steps:1 (fun () ->
          fails b (Eigh true) dt ~rows:40 ~cols:40 (hermitian st dt 40)))

let test_qr bound =
  each_dtype (fun b dt drawn _ ->
      limited bound ~qr:0 (fun () ->
          let x = drawn 6 6 in
          fails b (Eig true) dt ~rows:6 ~cols:6 x;
          fails b (Eig false) dt ~rows:6 ~cols:6 x))

let test_rotations bound =
  each_dtype (fun b dt drawn _ ->
      limited bound ~rotations:0 (fun () ->
          fails b (Svd (Some Reduced)) dt ~rows:40 ~cols:36 (drawn 40 36)))
