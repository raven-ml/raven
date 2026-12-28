(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Elementwise

(* A solver is its method and settings; [precondition] acts on values of the
   system's structure. *)
type 'x t =
  | Dense
  | Banded of int
  | Cg of { rel : float; budget : int; precondition : 'x -> 'x }
  | Gmres of {
      restart : int;
      rel : float;
      budget : int;
      precondition : 'x -> 'x;
    }

let dense = Dense

let banded ~width =
  if width < 0 then
    invalid_arg
      (Printf.sprintf "Jera.Linear.banded: width = %d is negative" width);
  Banded width

let cg ~rel ~budget ~precondition =
  let fn = "Jera.Linear.cg" in
  if not (rel > 0. && rel < 1.) then
    invalid_arg
      (Printf.sprintf "%s: rel = %s is not in (0, 1)" fn (Num.text rel));
  if budget < 1 then
    invalid_arg (Printf.sprintf "%s: budget = %d is below 1" fn budget);
  Cg { rel; budget; precondition }

let gmres ~restart ~rel ~budget ~precondition =
  let fn = "Jera.Linear.gmres" in
  if restart < 1 then
    invalid_arg (Printf.sprintf "%s: restart = %d is below 1" fn restart);
  if budget < restart then
    invalid_arg
      (Printf.sprintf "%s: budget = %d is below restart = %d" fn budget restart);
  if not (rel > 0. && rel < 1.) then
    invalid_arg
      (Printf.sprintf "%s: rel = %s is not in (0, 1)" fn (Num.text rel));
  Gmres { restart; rel; budget; precondition }

let name = function
  | Dense -> "dense"
  | Banded w -> Printf.sprintf "banded, width %d" w
  | Cg _ -> "cg"
  | Gmres _ -> "gmres"

(* Vectors *)

(* The float tensors of values of a structure as one vector of their dtype ['q]:
   [ravel v] is [v]'s vector, and [unravel u] is [like] with its float tensors
   read from [u] in walk order. *)
type ('x, 'd) space =
  | Space : {
      dtype : (float, 'q) Nx.dtype;
      size : int;
      ravel : 'x -> (float, 'q, 'd) Nx.t;
      unravel : (float, 'q, 'd) Nx.t -> 'x;
    }
      -> ('x, 'd) space

let is_float (Nx.P t) = Nx.Dtype.is Float (Nx.dtype t)

let space fn what x like =
  let leaves, _ = Nx.Ptree.flatten x like in
  let floats = List.filter is_float leaves in
  let dtypes =
    List.sort_uniq compare
      (List.map (fun (Nx.P t) -> Nx.Dtype.name (Nx.dtype t)) floats)
  in
  if List.length dtypes > 1 then
    invalid_arg
      (Printf.sprintf "%s: the float tensors of %s have the dtypes %s, not one"
         fn what
         (String.concat ", " dtypes));
  let size = List.fold_left (fun n (Nx.P t) -> n + Nx.numel t) 0 floats in
  let make (type d) (dtype : (float, d) Nx.dtype) =
    let ravel v =
      let leaves, _ = Nx.Ptree.flatten x v in
      match
        List.filter_map
          (fun p ->
            if is_float p then Some (Nx.reshape [| -1 |] (Nx.unpack dtype p))
            else None)
          leaves
      with
      | [] -> (
          match leaves with
          | Nx.P t :: _ -> Nx.zeros_at (Nx.beside t) dtype [| 0 |]
          | [] ->
              invalid_arg
                (Printf.sprintf "%s: %s holds no tensor to solve on" fn what))
      | parts -> Nx.concatenate ~axis:0 parts
    in
    let unravel u =
      let _, parts =
        List.fold_left_map
          (fun at (Nx.P t as p) ->
            if not (is_float p) then (at, p)
            else
              let n = Nx.numel t in
              ( at + n,
                Nx.P
                  (Nx.reshape (Nx.shape t) (Nx.slice [ Nx.R (at, at + n) ] u))
              ))
          0 leaves
      in
      Nx.Ptree.rebuild x ~like parts
    in
    Space { dtype; size; ravel; unravel }
  in
  match floats with
  | [] -> make Nx.float64
  | Nx.P t :: _ -> (
      match Nx.Dtype.kind (Nx.dtype t) with
      | Float -> make (Nx.dtype t)
      | _ -> assert false)

let checked fn what x a u =
  let v = a u in
  Nx.Ptree.same_leaves ~by:fn x
    ~this:("in " ^ what ^ "'s value")
    v ~that:"in its argument" u;
  v

(* Solvers

   A solver's run on vectors: the solution, its residual [a u − r], the bound
   the residual must meet, whether it met it, the conditions that end a lane
   before that check, in order, the budget spent, the applications of [a] and
   the report's facts. *)

type ('q, 'd) run = {
  u : (float, 'q, 'd) Nx.t;
  residual : (float, 'q, 'd) Nx.t;
  bound : (float, 'q, 'd) Nx.t;
  met : 'd Nx.bool_t;
  outcomes : ('d Nx.bool_t * Solution.status) list;
  spent : 'd Solution.spent option;
  applications : 'd Nx.int32_t;
  facts : 'd Solution.fact list;
}

let finite x = Nx.all (Nx.isfinite x)
let dot x y = Nx.sum (Nx.mul x y)
let euclidean x = Nx.vector_norm (Nx.dtype x) x

(* Dense *)

(* The constant of the bounds on LU's backward error, [c n ε] of the terms that
   LU with partial pivoting multiplies. It is a practical bound: the theorem's
   grows with the pivots, by up to [2ⁿ⁻¹], and a matrix whose pivots grow that
   much fails it. *)
let backward = 16.

(* [n η], [η] the dtype's least positive subnormal. *)
let underflow dtype n = float n *. Num.tiny dtype *. Num.eps dtype

(* [‖A / n‖] of the [n × n] matrices [a], of any lanes: finite exactly where
   their entries are, as [‖A‖] is not. *)
let matrix_norm n a =
  Nx.vector_norm (Nx.dtype a) ~axes:[ -2; -1 ]
    (Nx.mul_s a (1. /. float (Int.max 1 n)))

(* The bound [c n ε (‖A‖ (‖x‖ + tiny) + ‖r‖ + tiny)], [norm_a] the matrix's
   {!matrix_norm}, and whether [x] is finite and [miss] at most that. The
   residual of a product also rounds as the product does: that of [Bᵀ (B x)] by
   [ε ‖B‖² ‖x‖], which can pass a bound on [A = BᵀB] column by column, and is at
   most [√n ‖A‖ ‖x‖]. [tiny] is the rounding of subnormals, to multiples of [ε
   tiny]. The constants are applied before the norms, and [n] twice after, as
   [n²] is past float16's largest float from 256: the bound is infinite only
   where it is past the largest float, and every finite [miss] below it. *)
let direct_check dtype n norm_a x r miss =
  let n = float (Int.max 1 n) and c = backward *. Num.eps dtype in
  let tiny = Num.tiny dtype in
  let norm v k = Nx.vector_norm dtype ~axes:[ -1 ] (Nx.mul_s v k) in
  let solution = Nx.add_s (norm x c) (c *. tiny) in
  let bound =
    Nx.add_s
      (Nx.mul_s
         (Nx.mul_s (Nx.add (Nx.mul norm_a solution) (norm r (c /. n))) n)
         n)
      (n *. c *. tiny)
  in
  ( bound,
    Nx.logical_and
      (Nx.isfinite (Nx.add miss solution))
      (Nx.less_equal miss bound) )

(* The outcomes of [a 0], [zero]: a linear [a] maps 0 to exactly 0. No bound on
   a residual finds an affine [a], whose constant a large column or row
   hides. *)
let at_zero (zero : (float, 'q, 'd) Nx.t) :
    ('d Nx.bool_t * Solution.status) list =
  let top = Nx.reshape [||] (Num.top zero) in
  [
    (Nx.logical_not (Nx.isfinite top), Not_finite);
    (Nx.not_equal_s top 0., Stalled);
  ]

(* [apply] of each row of [probes], whose last is 0: the others' products, and
   whether [apply 0] is not 0. *)
let products apply probes =
  let k = Nx.dim 0 probes - 1 in
  let y = Rune.vmap Nx.Ptree.(tensor @-> returns tensor) apply probes in
  ( Nx.slice [ Nx.R (0, k) ] y,
    Nx.any (Nx.not_equal_s (Nx.slice [ Nx.I k ] y) 0.) )

(* The run of a direct solve on a matrix read from [probes] applications,
   [norm_a] its {!matrix_norm} and [affine] whether [apply 0] is not 0: the
   solution [x] of [r]. *)
let checked_direct (type d) (dtype : (float, d) Nx.dtype) n apply ~probes
    (norm_a, affine) (r : (float, d, 'd) Nx.t) x =
  let residual = Nx.sub (apply x) r in
  let bound, met = direct_check dtype n norm_a x r (euclidean residual) in
  {
    u = x;
    residual;
    bound;
    met;
    outcomes =
      [
        ( Nx.logical_not (Nx.logical_and (Nx.isfinite norm_a) (finite r)),
          Not_finite );
        (affine, Stalled);
      ];
    spent = None;
    applications =
      Nx.scalar_at (Nx.beside r) Nx.int32 (Int32.of_int (probes + 1));
    facts = [];
  }

(* The matrix of [apply], one column per vector of the standard basis, with its
   {!matrix_norm} and whether [apply 0] is not 0. *)
let materialise at dtype n apply =
  let rows, affine = products apply (Nx.eye_at ~m:n at dtype (n + 1)) in
  (Nx.transpose rows, (matrix_norm n rows, affine))

let direct dtype n apply r =
  let m, checks = materialise (Nx.beside r) dtype n apply in
  checked_direct dtype n apply ~probes:(n + 1) checks r (Nx.solve m r)

(* The dense matrix factored once, for many right-hand sides. *)
let factored at dtype n apply =
  let m, checks = materialise at dtype n apply in
  let perm, l, u = Nx.lu m in
  fun r ->
    let z = Nx.solve_triangular ~unit_diag:true l (Nx.take perm r) in
    checked_direct dtype n apply ~probes:(n + 1) checks r
      (Nx.solve_triangular ~triangle:Upper u z)

(* Banded

   The band is stored by rows: [B.(i).(d)] is [A.(i).(i + d − w)], [d] in [0,
   2w]. A probe sums the basis vectors of one residue [c] modulo [2w + 1]; row
   [i] of its product is the one entry of row [i] whose column has that residue.

   The factorisation runs down the columns with a window of the rows not yet
   eliminated: at step [j], [W.(a).(b)] is [A.(j + a).(j + b)] for [a] in [0, w]
   and [b] in [0, 2w], all the entries the step reads or writes, since an
   interchange brings up a row whose band ends [2w] past [j]. The step moves the
   row of largest magnitude in column [j] to the top, eliminates below it, emits
   the top row as row [j] of [U] with the multipliers and the interchange, and
   slides the window down a row, taking row [j + w + 1] of the band. The solves
   slide windows of [w + 1] and [2w] values the same way. *)

(* [gather shape index mask x] is [x]'s elements at the static flat [index], or
   zero where [mask] is false, of [shape]. *)
let gather shape index mask x =
  let n = Array.length index in
  let place v = Nx.place (Nx.beside x) v in
  let at = place (Nx.create Nx.int64 [| n |] (Array.map Int64.of_int index)) in
  let inside = place (Nx.create Nx.bool [| n |] mask) in
  let v = Nx.take at (Nx.reshape [| -1 |] x) in
  Nx.reshape shape (Nx.where inside v (Nx.zeros_like v))

(* The band of [apply], [n] unknowns, half-width [w], with its {!matrix_norm},
   which an entry out of the band does not enter, and whether [apply 0] is not
   0. No column has the residue [k], whose probe is 0. *)
let probe (type d) at (dtype : (float, d) Nx.dtype) n w apply =
  let k = (2 * w) + 1 in
  let residues =
    Nx.equal
      (Nx.reshape [| k + 1; 1 |] (Nx.arange_at at Nx.int32 0 (k + 1) 1))
      (Nx.reshape [| 1; n |]
         (Nx.mod_s (Nx.arange_at at Nx.int32 0 n 1) (Int32.of_int k)))
  in
  let y, affine = products apply (Nx.cast dtype residues) in
  let cell f = Array.init (n * k) (fun e -> f (e / k) (e mod k)) in
  let column i d = i + d - w in
  let b =
    gather [| n; k |]
      (cell (fun i d -> (((column i d mod k) + k) mod k * n) + i))
      (cell (fun i d -> column i d >= 0 && column i d < n))
      y
  in
  (b, (matrix_norm n b, affine))

(* The factors of the band [b]: [U]'s rows, [n × (2w + 1)] from the diagonal,
   the multipliers, [n × w], and the interchanges, the offset of the row moved
   to the top at each step. *)
let factor (type d) (b : (float, d, 'd) Nx.t) n w =
  let k = (2 * w) + 1 and rows = w + 1 in
  let cell f = Array.init (rows * k) (fun e -> f (e / k) (e mod k)) in
  (* The first window: [W.(a).(b)] is [B.(a).(b − a + w)]. *)
  let first =
    gather [| rows; k |]
      (cell (fun a c -> (a * k) + c - a + w))
      (cell (fun a c -> a < n && c - a + w >= 0 && c - a + w < k))
      b
  in
  let incoming =
    Nx.concatenate ~axis:0
      [
        Nx.slice [ Nx.R (Int.min rows n, n) ] b;
        Nx.zeros_at (Nx.beside b) (Nx.dtype b) [| Int.min rows n; k |];
      ]
  in
  let row_index =
    Nx.reshape [| rows; 1 |] (Nx.arange_at (Nx.beside b) Nx.int32 0 rows 1)
  in
  let step win next =
    let column = Nx.slice [ Nx.A; Nx.I 0 ] win in
    let p = Nx.cast Nx.int32 (Nx.argmax (Nx.abs column)) in
    let top = Nx.take ~axis:0 (Nx.reshape [| 1 |] (Nx.cast Nx.int64 p)) win
    and first = Nx.slice [ Nx.R (0, 1) ] win in
    let win =
      Nx.where (Nx.equal_s row_index 0l)
        (Nx.broadcast_to [| rows; k |] top)
        (Nx.where (Nx.equal row_index p)
           (Nx.broadcast_to [| rows; k |] first)
           win)
    in
    let pivot = Nx.get [ 0; 0 ] win in
    let below = Nx.slice [ Nx.R (1, rows); Nx.I 0 ] win in
    let l =
      Nx.where (Nx.equal_s pivot 0.) (Nx.zeros_like below)
        (Nx.div below
           (Nx.where (Nx.equal_s pivot 0.) (Nx.ones_like pivot) pivot))
    in
    let u = Nx.get [ 0 ] win in
    let rest =
      Nx.sub
        (Nx.slice [ Nx.R (1, rows) ] win)
        (Nx.mul (Nx.reshape [| w; 1 |] l) (Nx.reshape [| 1; k |] u))
    in
    let slid =
      Nx.concatenate ~axis:0
        [
          Nx.pad [| (0, 0); (0, 1) |] 0. (Nx.slice [ Nx.A; Nx.R (1, k) ] rest);
          Nx.reshape [| 1; k |] next;
        ]
    in
    (slid, (u, (l, p)))
  in
  let _, (u, (l, p)) =
    Rune.scan Nx.Ptree.tensor Nx.Ptree.tensor
      Nx.Ptree.(pair tensor (pair tensor tensor))
      step ~init:first incoming
  in
  (u, l, p)

(* The solution of [A x = r] from the band's factors. *)
let substitute (type d) (u, l, p) n w (r : (float, d, 'd) Nx.t) =
  let rows = w + 1 in
  let index = Nx.arange_at (Nx.beside r) Nx.int32 0 rows 1 in
  let incoming =
    Nx.concatenate ~axis:0
      [
        Nx.slice [ Nx.R (Int.min rows n, n) ] r;
        Nx.zeros_at (Nx.beside r) (Nx.dtype r) [| Int.min rows n |];
      ]
  in
  let first =
    Nx.concatenate ~axis:0
      [
        Nx.slice [ Nx.R (0, Int.min rows n) ] r;
        Nx.zeros_at (Nx.beside r) (Nx.dtype r) [| rows - Int.min rows n |];
      ]
  in
  let forward win (l, (p, next)) =
    let top =
      Nx.reshape [||] (Nx.take (Nx.reshape [| 1 |] (Nx.cast Nx.int64 p)) win)
    in
    let win =
      Nx.where (Nx.equal_s index 0l)
        (Nx.broadcast_to [| rows |] top)
        (Nx.where (Nx.equal index p)
           (Nx.broadcast_to [| rows |] (Nx.get [ 0 ] win))
           win)
    in
    let z = Nx.get [ 0 ] win in
    let rest = Nx.sub (Nx.slice [ Nx.R (1, rows) ] win) (Nx.mul l z) in
    (Nx.concatenate ~axis:0 [ rest; Nx.reshape [| 1 |] next ], z)
  in
  let _, z =
    Rune.scan Nx.Ptree.tensor
      Nx.Ptree.(pair tensor (pair tensor tensor))
      Nx.Ptree.tensor forward ~init:first
      (l, (p, incoming))
  in
  let backward later (u, z) =
    let x =
      Nx.div
        (Nx.sub z
           (Nx.sum (Nx.mul (Nx.slice [ Nx.R (1, (2 * w) + 1) ] u) later)))
        (Nx.get [ 0 ] u)
    in
    let x1 = Nx.reshape [| 1 |] x in
    (Nx.slice [ Nx.R (0, 2 * w) ] (Nx.concatenate ~axis:0 [ x1; later ]), x)
  in
  let _, x =
    Rune.scan Nx.Ptree.tensor
      Nx.Ptree.(pair tensor tensor)
      Nx.Ptree.tensor backward
      ~init:(Nx.zeros_at (Nx.beside r) (Nx.dtype r) [| 2 * w |])
      (Nx.flip ~axes:[ 0 ] u, Nx.flip ~axes:[ 0 ] z)
  in
  Nx.flip ~axes:[ 0 ] x

let band (type d) at (dtype : (float, d) Nx.dtype) n w apply =
  let b, checks = probe at dtype n w apply in
  let factors = factor b n w in
  fun (r : (float, d, 'd) Nx.t) ->
    checked_direct dtype n apply
      ~probes:((2 * w) + 2)
      checks r (substitute factors n w r)

(* Krylov methods

   A solver's run on [a u = r] is its [solve] on [a v = r / m], [m] the
   {!Num.power} of [r], with [u = m v]. Conjugate gradients squares [r], which
   leaves the floats' range from 10⁻¹⁶⁰ down and 10¹⁵⁵ up.

   The residuals that decide are the returned [u]'s: [product v] is [a (m v) /
   m]. Below [tiny / ε] the subnormals round [u] and [a u] by more than a [rel]
   of [r] may allow, so that no float [u] need meet the bound. There [product v]
   is [a v], the bound judges [v], and one more application gives the residual
   of [u]. The bound's [n η] is the rounding of a residual scaled back.

   [a 0], taken once for every [r], finds an affine [a], which the bound on [v]
   would pass there. *)
let scaled at dtype n apply solve =
  let outcomes = at_zero (apply (Nx.zeros_at at dtype [| n |])) in
  fun r ->
    let m = Num.power r in
    let resolved = Nx.greater_equal_s m (Num.tiny dtype /. Num.eps dtype) in
    let k = Nx.where resolved m (Nx.ones_like m) in
    let run = solve (fun v -> Nx.div (apply (Nx.mul v k)) k) (Nx.div r m) in
    let u = Nx.mul run.u m and resolved = Nx.reshape [||] resolved in
    (* A [v] that is finite, and [u] past the largest float. *)
    let past =
      let top = Num.top run.u in
      Nx.reshape [||]
        (Nx.logical_and (Nx.isfinite top)
           (Nx.logical_not (Nx.isfinite (Nx.mul top m))))
    in
    let residual, _ =
      Rune.iterate
        Nx.Ptree.(pair tensor tensor)
        ~max:1
        ~until:(fun (_, settled) -> settled)
        (fun _ -> (Nx.sub (apply u) r, Nx.ones_like resolved))
        (Nx.mul run.residual m, resolved)
    in
    {
      run with
      u;
      residual;
      bound =
        Nx.add_s
          (Nx.mul run.bound (Nx.reshape [||] m))
          (underflow dtype (Nx.dim 0 r));
      outcomes =
        ((Nx.logical_not (finite r), Solution.Not_finite) :: outcomes)
        @ ((past, Stalled) :: run.outcomes);
      applications =
        Nx.add_s
          (Nx.add run.applications (Nx.cast Nx.int32 (Nx.logical_not resolved)))
          1l;
    }

(* Conjugate gradients

   From [u = 0], with the residual [res = r − a u] and the preconditioned one
   [z], each step moves [u] along the direction [p] to the minimum of the
   error's energy norm, then takes the next [p] conjugate to the ones before.
   The carry holds [u], [res], [p], [resᵀ z], whether a direction had
   non-positive curvature, and the count of steps. *)

let conjugate (type d) (dtype : (float, d) Nx.dtype) ~rel ~budget apply
    precondition product (r : (float, d, 'd) Nx.t) =
  let target = Nx.mul_s (euclidean r) rel in
  let step (u, (res, (p, (rz, (_, k))))) =
    let q = apply p in
    let curvature = dot p q in
    let flat = Nx.logical_not (Nx.greater_s curvature 0.) in
    let alpha = Nx.div rz (Nx.where flat (Nx.ones_like curvature) curvature) in
    let u' = Nx.add u (Nx.mul alpha p) and res' = Nx.sub res (Nx.mul alpha q) in
    let z = precondition res' in
    let rz' = dot res' z in
    let p' = Nx.add z (Nx.mul (Nx.div rz' rz) p) in
    let keep next last = Nx.where flat last next in
    ( keep u' u,
      (keep res' res, (keep p' p, (keep rz' rz, (flat, Nx.add_s k 1l)))) )
  in
  let stops (_, (res, (_, (_, (flat, k))))) =
    Nx.logical_or
      (Nx.logical_or flat (Nx.less_equal (euclidean res) target))
      (Nx.logical_or
         (Nx.greater_equal_s k (Int32.of_int budget))
         (Nx.logical_not (finite res)))
  in
  let z = precondition r in
  let u, (res, (_, (_, (flat, k)))) =
    Rune.iterate
      Nx.Ptree.(
        pair tensor
          (pair tensor (pair tensor (pair tensor (pair tensor tensor)))))
      ~max:budget ~until:stops step
      ( Nx.zeros_like r,
        ( r,
          ( z,
            ( dot r z,
              ( Nx.scalar_at (Nx.beside r) Nx.bool false,
                Nx.scalar_at (Nx.beside r) Nx.int32 0l ) ) ) ) )
  in
  let residual = Nx.sub (product u) r in
  {
    u;
    residual;
    bound = target;
    met = Nx.less_equal (euclidean residual) target;
    outcomes =
      [
        (Nx.logical_not (finite res), Not_finite);
        (flat, Stalled);
        (Nx.greater (euclidean res) target, Budget_spent);
      ];
    spent = Some { used = k; unit = "iterations"; budget };
    applications = Nx.add_s k 1l;
    facts = [ Fact ("non-positive curvature", Nx.cast dtype flat) ];
  }

(* GMRES

   A cycle builds an orthonormal basis [V] of the Krylov space of [a M] from the
   residual, [M] the preconditioner, with the Hessenberg matrix [H] of [a M] on
   it: step [j] orthogonalises [a M v_j] against the basis by Gram–Schmidt
   applied twice, which keeps [V] orthonormal to rounding. Each column of [H] is
   reduced as it arrives: [Q], the product of the earlier steps' Givens
   rotations, has row [j + 1] still [e_{j+1}], so the column's diagonal under
   [Q] is [Q]'s row [j] against it, and one more rotation, which joins [Q],
   zeroes its subdiagonal. After [restart] steps [Q H] is an upper triangle [R]
   over a zero row, and the [y] of least [‖β e₁ − H y‖] solves [R y = β Q e₁]
   above that row.

   When the space stops growing the next basis vector is zero, and so are the
   columns after it: a column with nothing to rotate keeps the identity, and a
   zero on [R]'s diagonal reads as one, so those columns' [y] is zero. The cycle
   then moves [u] by [M Vᵀ y] and applies [a] for the next residual. The loop's
   carry holds [u], the residual [r − a u] and the count of cycles. *)

let arnoldi (type d) (dtype : (float, d) Nx.dtype) ~restart apply precondition
    (res : (float, d, 'd) Nx.t) =
  let rows = restart + 1 in
  let outer x y =
    Nx.mul (Nx.reshape [| Nx.dim 0 x; 1 |] x) (Nx.reshape [| 1; Nx.dim 0 y |] y)
  in
  let normalise w norm =
    let zero = Nx.equal_s norm 0. in
    Nx.where zero (Nx.zeros_like w)
      (Nx.div w (Nx.where zero (Nx.ones_like norm) norm))
  in
  (* Step [j] reads [e_j] and [e_{j+1}] among the basis's rows and [e_j] among
     [H]'s columns. *)
  let step (v, (h, q)) (here, (next, column)) =
    let w = apply (precondition (Nx.matmul here v)) in
    let orthogonalise w =
      let c = Nx.matmul v w in
      (Nx.sub w (Nx.matmul (Nx.transpose v) c), c)
    in
    let w, c1 = orthogonalise w in
    let w, c2 = orthogonalise w in
    let c = Nx.add c1 c2 and norm = Nx.vector_norm (Nx.dtype w) w in
    let v = Nx.add v (outer next (normalise w norm)) in
    let h = Nx.add h (outer (Nx.add c (Nx.mul next norm)) column) in
    let qj = Nx.matmul here q in
    let top = dot qj c in
    let rho = Nx.hypot top norm in
    let none = Nx.equal_s rho 0. in
    let rho = Nx.where none (Nx.ones_like rho) rho in
    let cos = Nx.where none (Nx.ones_like rho) (Nx.div top rho)
    and sin = Nx.div norm rho in
    let q =
      Nx.add q
        (Nx.add
           (outer here (Nx.sub (Nx.add (Nx.mul cos qj) (Nx.mul sin next)) qj))
           (outer next (Nx.sub (Nx.sub (Nx.mul cos next) (Nx.mul sin qj)) next)))
    in
    ((v, (h, q)), ())
  in
  let beta = Nx.vector_norm (Nx.dtype res) res in
  let at = Nx.beside res in
  let basis = Nx.eye_at at dtype rows in
  let (v, (h, q)), () =
    Rune.scan
      Nx.Ptree.(pair tensor (pair tensor tensor))
      Nx.Ptree.(pair tensor (pair tensor tensor))
      Nx.Ptree.unit step
      ~init:
        ( outer (Nx.get [ 0 ] basis) (normalise res beta),
          (Nx.zeros_at at dtype [| rows; restart |], basis) )
      ( Nx.slice [ Nx.R (0, restart) ] basis,
        (Nx.slice [ Nx.R (1, rows) ] basis, Nx.eye_at at dtype restart) )
  in
  let r = Nx.slice [ Nx.R (0, restart) ] (Nx.matmul q h) in
  let unread = Nx.cast dtype (Nx.equal_s (Nx.diagonal r) 0.) in
  let g = Nx.mul (Nx.slice [ Nx.R (0, restart); Nx.I 0 ] q) beta in
  let y = Nx.solve_triangular ~triangle:Upper (Nx.add r (Nx.diag unread)) g in
  precondition (Nx.matmul y (Nx.slice [ Nx.R (0, restart) ] v))

let generalised (type d) (dtype : (float, d) Nx.dtype) ~restart ~rel ~budget
    apply precondition product (r : (float, d, 'd) Nx.t) =
  let target = Nx.mul_s (euclidean r) rel in
  let cycles = budget / restart in
  let cycle (u, (res, k)) =
    let u = Nx.add u (arnoldi dtype ~restart apply precondition res) in
    (u, (Nx.sub r (product u), Nx.add_s k 1l))
  in
  let stops (_, (res, k)) =
    Nx.logical_or
      (Nx.less_equal (euclidean res) target)
      (Nx.logical_or
         (Nx.greater_equal_s k (Int32.of_int cycles))
         (Nx.logical_not (finite res)))
  in
  (* [a 0 = 0], so the residual of [u = 0] is [r]. *)
  let u, (res, k) =
    Rune.iterate
      Nx.Ptree.(pair tensor (pair tensor tensor))
      ~max:cycles ~until:stops cycle
      (Nx.zeros_like r, (r, Nx.scalar_at (Nx.beside r) Nx.int32 0l))
  in
  let met = Nx.less_equal (euclidean res) target in
  {
    u;
    residual = Nx.neg res;
    bound = target;
    met;
    outcomes =
      [
        (Nx.logical_not (finite res), Not_finite);
        (Nx.logical_not met, Budget_spent);
      ];
    spent =
      Some
        {
          used = Nx.mul_s k (Int32.of_int restart);
          unit = "iterations";
          budget;
        };
    applications = Nx.mul_s k (Int32.of_int (restart + 1));
    facts = [];
  }

(* [s] prepared for [apply], [n] unknowns, with [precondition] on vectors: the
   matrix materialised and factored once, so each right-hand side costs the
   substitutions, and [a 0] taken once. *)
let prepare (type d) s at (dtype : (float, d) Nx.dtype) n apply precondition :
    (float, d, 'd) Nx.t -> (d, 'd) run =
  match s with
  | Dense -> factored at dtype n apply
  | Banded w -> band at dtype n w apply
  | Cg { rel; budget; _ } ->
      scaled at dtype n apply (conjugate dtype ~rel ~budget apply precondition)
  | Gmres { restart; rel; budget; _ } ->
      scaled at dtype n apply
        (generalised dtype ~restart ~rel ~budget apply precondition)

(* The run of [s] on [apply u = r], [n] unknowns, with [precondition] on
   vectors. A dense solve of one right-hand side factors with it. *)
let run s dtype n apply precondition r =
  match s with
  | Dense -> direct dtype n apply r
  | Banded _ | Cg _ | Gmres _ ->
      prepare s (Nx.beside r) dtype n apply precondition r

(* [s]'s preconditioner on the vectors of [ravel] and [unravel]. *)
let preconditioner fn x s ravel unravel =
  match s with
  | Dense | Banded _ -> Fun.id
  | Cg { precondition; _ } | Gmres { precondition; _ } ->
      fun v -> ravel (checked fn "precondition" x precondition (unravel v))

let failed run =
  List.fold_left
    (fun acc (c, _) -> Nx.logical_or acc c)
    (Nx.logical_not run.met) run.outcomes

(* Derivatives *)

(* The linear solve of a derivative: [op v = b] by [s]. A solution that misses
   the solver's check raises, as an elementwise derivative's does. *)
let derivative fn x s op b =
  let (Space { dtype; size; ravel; unravel }) = space fn "the tangent" x b in
  if size = 0 then b
  else
    let apply v = ravel (checked fn "a" x op (unravel v)) in
    let precondition = preconditioner fn x s ravel unravel in
    let r = run s dtype size apply precondition (ravel b) in
    Nx.check Nx.Ptree.unit
      (Nx.logical_not (failed r))
      ()
      (fun _ () ->
        Invalid_argument
          (Printf.sprintf
             "%s: the derivative's solve by %s misses the solver's bound, or \
              its solution is past the largest float: the solver does not suit \
              the derivative's system, or its transpose"
             fn (name s)));
    unravel r.u

(* Solve *)

let fix (st : Solution.status) facts =
  match st with
  | Stalled when List.assoc_opt "non-positive curvature" facts = Some 1. ->
      "A direction p has p^T a p <= 0: a is not positive-definite, which \
       Linear.dense solves."
  | Stalled ->
      "The residual |a u - r| exceeds the solver's bound, or the solution is \
       past the largest float: a is not linear, or it is singular or too \
       ill-conditioned for the solver."
  | Not_finite -> "r or a product of a is not finite."
  | Budget_spent ->
      "Raise the budget, loosen rel, or precondition a closer to the identity."
  | Converged | Not_bracketed -> ""

let solve x s a r =
  let fn = "Jera.Linear.solve" in
  let (Space { dtype; size; ravel; unravel }) = space fn "r" x r in
  let apply v = ravel (checked fn "a" x a (unravel v)) in
  let rv = ravel r in
  (* A system of no unknowns is solved by the empty vector, checked by one
     application. *)
  let result =
    if size = 0 then
      {
        u = rv;
        residual = Nx.sub (apply rv) rv;
        bound = Nx.zeros_at (Nx.beside rv) dtype [||];
        met = Nx.scalar_at (Nx.beside rv) Nx.bool true;
        outcomes = [];
        spent = None;
        applications = Nx.scalar_at (Nx.beside rv) Nx.int32 1l;
        facts = [];
      }
    else run s dtype size apply (preconditioner fn x s ravel unravel) rv
  in
  let u = Rune.detach result.u and residual = Rune.detach result.residual in
  let norm = euclidean residual and bound = Rune.detach result.bound in
  let st =
    List.fold_left
      (fun st (c, status) -> settle st (Rune.detach c) status)
      (Nx.scalar_at (Nx.beside rv) Nx.int32 running)
      result.outcomes
  in
  let st = settle st (Nx.logical_not (Rune.detach result.met)) Stalled in
  let st = settle st (Nx.scalar_at (Nx.beside rv) Nx.bool true) Converged in
  let ok = Nx.equal_s st (Solution.code Converged) in
  let estimate = unravel u in
  (* A lane that did not converge holds its estimate, with a zero derivative. *)
  let value =
    Rune.root x ~linear_solve:(derivative fn x s)
      ~residual:(fun v ->
        let minus = Nx.scalar_at (Nx.beside rv) dtype (-1.) in
        Nx.Ptree.map2 x
          (fun _ res off ->
            Nx.where (Nx.broadcast_to (Nx.shape res) ok) res off)
          (Nx.Ptree.axpy x minus r (a v))
          (Nx.Ptree.axpy x minus estimate v))
      (fun () -> estimate)
  in
  Solution.v ~fn
    ~settings:(Printf.sprintf "solver %s" (name s))
    ?spent:result.spent ~fix ~value
    ~error:(unravel (Nx.abs residual))
    ~status:st ~evaluations:result.applications
    ~facts:
      ([ Solution.Fact ("residual", norm); Fact ("bound", bound) ]
      @ result.facts)
    ()
