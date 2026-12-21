(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Elementwise

(* (3 − √5) / 2, the golden section's smaller part. *)
let golden = 0.3819660112501051

(* Brent's state, elementwise: the bracket [a, b]; the best three points [x],
   [w], [v] and [f] there; the last two steps [d] and [e]; the bracket's width
   two evaluations ago and one ago; the least step at [x]; then the status, the
   evaluations and the step count. *)
type 'b state = {
  a : 'b;
  b : 'b;
  x : 'b;
  w : 'b;
  v : 'b;
  fx : 'b;
  fw : 'b;
  fv : 'b;
  d : 'b;
  e : 'b;
  older : 'b;
  old : 'b;
  least : 'b;
}

let fields s =
  [
    s.a; s.b; s.x; s.w; s.v; s.fx; s.fw; s.fv; s.d; s.e; s.older; s.old; s.least;
  ]

let of_fields = function
  | [ a; b; x; w; v; fx; fw; fv; d; e; older; old; least ] ->
      { a; b; x; w; v; fx; fw; fv; d; e; older; old; least }
  | _ -> assert false

let bracket ~tol f ~lo ~hi =
  let fn = "Jera.Minimize.bracket" in
  let lo, hi = Num.broadcast_pair fn ("lo", lo) ("hi", hi) in
  let dtype = Nx.dtype lo in
  let root_eps = Float.sqrt (Num.eps dtype) in
  let search x = Rune.detach (f x) in
  let a0 = Nx.minimum (Rune.detach lo) (Rune.detach hi)
  and b0 = Nx.maximum (Rune.detach lo) (Rune.detach hi) in
  let x0 = Nx.add a0 (Nx.mul_s (Nx.sub b0 a0) golden) in
  let f0 = search x0 in
  let zero = Nx.zeros_like a0 in
  let width0 = Nx.sub b0 a0 in
  let st0 = Nx.full_at (Nx.beside a0) Nx.int32 (Nx.shape a0) running in
  let st0 = settle st0 (Nx.logical_not (Nx.isfinite f0)) Not_finite in
  (* The least distance between two evaluations, Brent's [localmin] as the
     Fortran [fmin] states it: √ε |x| plus a third of [tol]'s scale. Closer than
     √ε |x|, values of [f] differ by about its rounding near a minimum, so they
     no longer order the points; the smallest normal float keeps a step at [x =
     0]. *)
  let least x =
    Nx.add_s
      (Nx.add (Nx.mul_s (Nx.abs x) root_eps) (Nx.div_s (Tol.scale tol x) 3.))
      (Num.tiny dtype)
  in
  (* An element converges when its bracket meets [tol], and stalls short of it
     when its bracket holds no float or is as narrow as its least step allows,
     [localmin]'s stopping test. *)
  let finish s st =
    let half = Nx.div_s (Nx.sub s.b s.a) 2. in
    let m = Nx.add s.a half in
    let st = settle st (accepted tol ~e:half ~y:m) Converged in
    let floor =
      Nx.less_equal (Nx.abs (Nx.sub s.x m)) (Nx.sub (Nx.mul_s s.least 2.) half)
    in
    settle st (Nx.logical_or (Num.adjacent s.a s.b) floor) Stalled
  in
  let initial =
    {
      a = a0;
      b = b0;
      x = x0;
      w = x0;
      v = x0;
      fx = f0;
      fw = f0;
      fv = f0;
      d = zero;
      e = zero;
      older = width0;
      old = width0;
      least = least x0;
    }
  in
  let step (fs, (st, (n, k))) =
    let s = of_fields fs in
    let run = searching st in
    let m = Nx.div_s (Nx.add s.a s.b) 2. in
    let t1 = s.least in
    (* The parabola through (x, fx), (w, fw), (v, fv): its step [p / q]. *)
    let r = Nx.mul (Nx.sub s.x s.w) (Nx.sub s.fx s.fv) in
    let q = Nx.mul (Nx.sub s.x s.v) (Nx.sub s.fx s.fw) in
    let p = Nx.sub (Nx.mul (Nx.sub s.x s.v) q) (Nx.mul (Nx.sub s.x s.w) r) in
    let q = Nx.mul_s (Nx.sub q r) 2. in
    let p = Nx.where (Nx.greater q zero) (Nx.neg p) p in
    let q = Nx.abs q in
    let forced = Nx.greater (Nx.sub s.b s.a) (Nx.mul_s s.older 0.618) in
    let parabolic =
      Nx.logical_and (Nx.logical_not forced)
        (Nx.logical_and
           (Nx.greater (Nx.abs s.e) t1)
           (Nx.logical_and
              (Nx.less (Nx.abs p) (Nx.abs (Nx.mul_s (Nx.mul q s.d) 0.5)))
              (Nx.logical_and
                 (Nx.greater p (Nx.mul q (Nx.sub s.a s.x)))
                 (Nx.less p (Nx.mul q (Nx.sub s.b s.x))))))
    in
    let q' = Nx.where (Nx.equal q zero) (Nx.ones_like q) q in
    let dp = Nx.div p q' in
    let near_end =
      Nx.logical_or
        (Nx.less (Nx.sub (Nx.add s.x dp) s.a) (Nx.mul_s t1 2.))
        (Nx.less (Nx.sub s.b (Nx.add s.x dp)) (Nx.mul_s t1 2.))
    in
    let toward_m = Nx.where (Nx.greater_equal m s.x) t1 (Nx.neg t1) in
    let dp = Nx.where near_end toward_m dp in
    let eg =
      Nx.where (Nx.greater_equal s.x m) (Nx.sub s.a s.x) (Nx.sub s.b s.x)
    in
    let dg = Nx.mul_s eg golden in
    let d = Nx.where parabolic dp dg and e = Nx.where parabolic s.d eg in
    let u =
      Nx.add s.x
        (Nx.where
           (Nx.greater_equal (Nx.abs d) t1)
           d
           (Nx.where (Nx.greater_equal d zero) t1 (Nx.neg t1)))
    in
    let u = Nx.where run u s.x in
    let fu = search u in
    let n = Nx.add n (Nx.cast Nx.int32 run) in
    let st = settle st (Nx.logical_not (Nx.isfinite fu)) Not_finite in
    let run = searching st in
    let sel c y z = Nx.where (Nx.logical_and run c) y z in
    let better = Nx.less_equal fu s.fx in
    let right = Nx.greater_equal u s.x in
    (* A better point replaces x and moves the bracket's end beyond it; a worse
       one becomes an end. *)
    let a = sel better (Nx.where right s.x s.a) (Nx.where right s.a u) in
    let a = Nx.where run a s.a in
    let b =
      Nx.where run
        (Nx.where better (Nx.where right s.b s.x) (Nx.where right u s.b))
        s.b
    in
    let second = Nx.logical_or (Nx.less_equal fu s.fw) (Nx.equal s.w s.x) in
    let third =
      Nx.logical_or (Nx.less_equal fu s.fv)
        (Nx.logical_or (Nx.equal s.v s.x) (Nx.equal s.v s.w))
    in
    let v = sel better s.w (sel second s.w (sel third u s.v)) in
    let fv = sel better s.fw (sel second s.fw (sel third fu s.fv)) in
    let w = sel better s.x (sel second u s.w) in
    let fw = sel better s.fx (sel second fu s.fw) in
    let x = sel better u s.x and fx = sel better fu s.fx in
    let s' =
      {
        a;
        b;
        x;
        w;
        v;
        fx;
        fw;
        fv;
        d = sel (Nx.ones_like run) d s.d;
        e = sel (Nx.ones_like run) e s.e;
        older = sel (Nx.ones_like run) s.old s.older;
        old = sel (Nx.ones_like run) (Nx.sub s.b s.a) s.old;
        least = least x;
      }
    in
    (fields s', (finish s' st, (n, Nx.add_s k 1l)))
  in
  (* The budget: one evaluation at the start and one per step. Brent's forced
     golden steps shrink a bracket by 0.618 every two evaluations, so it reaches
     [tol] within it unless its width spans that many golden cuts. *)
  let limit = (3 * Num.bits dtype) + 8 in
  let carry =
    Nx.Ptree.(pair (list tensor) (pair tensor (pair tensor tensor)))
  in
  let fs, (st, (n, _)) =
    Rune.iterate carry ~max:limit
      ~until:(fun (_, (st, (_, k))) ->
        Nx.logical_or
          (Nx.logical_not (Nx.any (searching st)))
          (Nx.greater_equal_s k (Int32.of_int limit)))
      step
      ( fields initial,
        ( finish initial st0,
          ( Nx.ones_at (Nx.beside a0) Nx.int32 (Nx.shape a0),
            Nx.scalar_at (Nx.beside a0) Nx.int32 0l ) ) )
  in
  let s = of_fields fs in
  let st =
    settle st (Nx.ones_at (Nx.beside st) Nx.bool (Nx.shape st)) Budget_spent
  in
  let ok = Nx.equal_s st (Solution.code Converged) in
  (* A minimum whose bracket kept a given end is that end. *)
  let at_lo = Nx.logical_and ok (Nx.equal s.a a0)
  and at_hi = Nx.logical_and ok (Nx.equal s.b b0) in
  let lo_end = Nx.where (Nx.less_equal lo hi) lo hi
  and hi_end = Nx.where (Nx.less_equal lo hi) hi lo in
  let interior =
    Nx.logical_and ok (Nx.logical_not (Nx.logical_or at_lo at_hi))
  in
  let slope x = snd (Rune.jvp' f x (Nx.ones_like x)) in
  let stated = state fn ~ok:interior slope s.x in
  let value = Nx.where at_lo lo_end (Nx.where at_hi hi_end stated) in
  let fix (st : Solution.status) _ =
    match st with
    | Not_finite -> "f is not finite inside [lo, hi]: narrow it to f's domain."
    | Budget_spent ->
        "The bracket did not shrink to tol within its budget of evaluations: \
         narrow [lo, hi], or give tol an absolute term where the minimum may \
         be at 0."
    | Stalled ->
        "The bracket narrowed to the least step between evaluations, the \
         square root of the dtype's epsilon times |x|, short of tol: f's \
         values do not order closer points; loosen tol."
    | Converged | Not_bracketed -> ""
  in
  Solution.v ~fn
    ~settings:(Format.asprintf "tol %a" Tol.pp tol)
    ~fix ~value
    ~error:(Nx.div_s (Nx.sub s.b s.a) 2.)
    ~status:st ~evaluations:n
    ~facts:[ Fact ("lo", lo); Fact ("hi", hi); Fact ("estimate", s.x) ]
    ()

(* Methods *)

type gradient = Bfgs | Lbfgs of int | Newton

(* A method is a gradient method with its linear solver, Levenberg and
   Marquardt's with the structure of the residual and its linear solver, or
   Nelder and Mead's. *)
type ('x, 'f, 'd) t =
  | Gradient : gradient * 'x Linear.t -> ('x, 'x -> (float, 'b, 'd) Nx.t, 'd) t
  | Levenberg_marquardt :
      ('r, 'd) Nx.Ptree.t * 'x Linear.t
      -> ('x, 'x -> 'r, 'd) t
  | Nelder_mead : ('x, 'x -> (float, 'b, 'd) Nx.t, 'd) t

let bfgs ~linear = Gradient (Bfgs, linear)

let lbfgs ~memory ~linear =
  if memory < 1 then
    invalid_arg
      (Printf.sprintf "Jera.Minimize.lbfgs: memory = %d is below 1" memory);
  Gradient (Lbfgs memory, linear)

let newton ~linear = Gradient (Newton, linear)
let levenberg_marquardt r ~linear = Levenberg_marquardt (r, linear)
let nelder_mead = Nelder_mead

let name : type x f d. (x, f, d) t -> string = function
  | Gradient (Bfgs, _) -> "bfgs"
  | Gradient (Lbfgs m, _) -> Printf.sprintf "lbfgs, memory %d" m
  | Gradient (Newton, _) -> "newton"
  | Levenberg_marquardt _ -> "levenberg_marquardt"
  | Nelder_mead -> "nelder_mead"

(* Gradient methods

   A gradient method searches on the vector of the float tensors with detached
   values (Search, one lane). Its state's function is the gradient [g], and the
   objective's value at [x] is carried beside it with the method's memory. A
   method gives its direction at a state, [d] with whether its linear solve
   failed, its scaling restricted to the coordinates [free] marks with ones and
   [−g] on the others, which a box holds, all of them free without a box; the
   update of its memory after a move from [x] to [x + s] that changed [g] by
   [y]; and its kind, which holds its search. A quasi-Newton search along [δ]
   from the lanes [running] gives a point, its value and gradient, whether the
   search found a decrease, whether it spent its trials, its evaluations and the
   curvature of the bracket it closed; Newton's gives the point, whether it
   found a decrease and its evaluations. *)

type ('q, 'd) vector = (float, 'q, 'd) Nx.t

type ('q, 'd) point = {
  x : ('q, 'd) vector;
  value : ('q, 'd) vector;
  g : ('q, 'd) vector;
}

(* A quasi-Newton method's model of the Hessian, [B], for a box's Cauchy point
   and subspace step: [apply v] is [B v]; [segments path] the model's slope [f'
   = dᵀ g + dᵀ B z] and curvature [f'' = dᵀ B d] along each segment of the path,
   from its start [x + z] in its direction [d]; and [reduced ~free r] the [d] of
   the free coordinates' system [B d = −r], zero on the others. *)
type ('q, 'd) model = {
  apply : ('q, 'd) vector -> ('q, 'd) vector;
  segments : ('q, 'd) path -> ('q, 'd) vector * ('q, 'd) vector;
  reduced : free:('q, 'd) vector -> ('q, 'd) vector -> ('q, 'd) vector;
}

(* The projected gradient path [P (x − t g)] at [x]: coordinate [i] reaches its
   bound at [t.(i)], [d0 = −g] where [t > 0], its order sorts [t], and segment
   [j] starts at [starts.(j)], [0] then the sorted [t]. *)
and ('q, 'd) path = {
  g : ('q, 'd) vector;
  d0 : ('q, 'd) vector;
  t : ('q, 'd) vector;
  order : 'd Nx.int64_t;
  starts : ('q, 'd) vector;
}

type ('q, 'd) found =
  ('q, 'd) point
  * 'd Nx.bool_t
  * 'd Nx.bool_t
  * 'd Nx.int32_t
  * (float, 'q, 'd) Nx.t

type ('q, 'm, 'd) descent = {
  memory : ('m, 'd) Nx.Ptree.t;
  init : 'm;
  direction : ('q, 'd) Search.state -> 'm -> ('q, 'd) vector * 'd Nx.bool_t;
  update : ('q, 'd) vector -> ('q, 'd) vector -> 'm -> 'm;
  kind : ('q, 'm, 'd) kind;
}

(* A quasi-Newton method searches no farther than [longest], steps in a box by
   the generalised Cauchy point and subspace step of its [model], and its error
   also needs the gradient's bound by the least curvature its steps measured.
   Newton searches the arc [project (x + α δ)], judged near a minimum by the
   norm of [residual], where the lanes [taken] accept its first finite trial,
   and steps in a box by Bertsekas's projected step, its direction [restricted]
   to the free coordinates. *)
and ('q, 'm, 'd) kind =
  | Quasi_newton of {
      search :
        running:'d Nx.bool_t ->
        longest:('q, 'd) vector ->
        ('q, 'd) point ->
        ('q, 'd) vector ->
        ('q, 'd) found;
      model : 'm -> ('q, 'd) model;
    }
  | Newton of {
      search :
        project:(('q, 'd) vector -> ('q, 'd) vector) ->
        residual:(('q, 'd) point -> ('q, 'd) vector) ->
        running:'d Nx.bool_t ->
        taken:'d Nx.bool_t ->
        ('q, 'd) point ->
        ('q, 'd) vector ->
        ('q, 'd) point * 'd Nx.bool_t * 'd Nx.int32_t;
      restricted :
        ('q, 'd) Search.state ->
        'm ->
        free:('q, 'd) vector ->
        ('q, 'd) vector * 'd Nx.bool_t;
    }

type ('q, 'd) method_ = Method : ('q, 'm, 'd) descent -> ('q, 'd) method_

let point_ptree () = Nx.Ptree.(pair tensor (pair tensor tensor))
let pack p = (p.x, (p.value, p.g))
let unpack (x, (value, g)) = { x; value; g }

(* A power of two within a factor of 2 of each lane's largest magnitude in [v],
   clamped to the normal floats, as a column: dividing by it is exact while the
   result is normal, and leaves a largest magnitude near 1. Any power of two
   would give the same trials; [log2]'s rounding only moves which. *)
let power v = Nx.exp2 (Nx.floor (Nx.log2 (Search.largest v)))

(* The quasi-Newton methods search to the strong Wolfe conditions, from their
   full step, so that every pair they keep has positive curvature [yᵀ s]; the
   conditions' approximate form accepts a decrease below [f]'s rounding by its
   slope. The search runs along [δ / m] from [m], [m] the {!power} of [δ]: the
   same trials as along [δ] from 1, with slopes [∇fᵀ δ / m] of the gradient's
   size. At [x] of [2^-600], [∇fᵀ δ] is below the floats' range and its slope
   would read 0. The search ends once its bracket moves no component of [x] by
   more than an ulp: a trial inside it rounds to its ends' points or an ulp from
   them, and from an answer the zoom would spend its trials there. *)
let wolfe dtype ~trials evaluate ~running ~longest (p : _ point) delta =
  let m = power delta in
  let unit = Nx.div delta m in
  let m = Nx.reshape (Nx.shape p.value) m in
  let trial beta =
    let q = evaluate (Nx.add p.x (Search.along beta unit)) in
    (pack q, q.value, Search.dot q.g unit)
  in
  let shortest = Search.ulp_along p.x unit in
  let q, found, spent, tries, bend =
    Search.wolfe (point_ptree ()) dtype ~trials ~running ~first:m
      ~longest:(Nx.mul longest m)
      ~shortest:(Nx.reshape (Nx.shape p.value) shortest)
      ~phi0:p.value ~slope0:(Search.dot p.g unit) trial (pack p)
  in
  (unpack q, found, spent, tries, bend)

(* A pair [s], [y] divided by a power of two [η] within a factor of 2 of [√(|s|∞
   |y|∞)], each magnitude clamped to the normal floats: the updates of BFGS and
   L-BFGS are the same on [s / η] and [y / η], exactly while they stay normal,
   and [yᵀs] is then about the cosine of their angle. Unscaled, [yᵀs] of steps
   and changes of [2^-540] is below the floats' range, and [ρ = 1 / yᵀs] squared
   is past it from [2^-260]. *)
let balance s y =
  let half v = Nx.log2 (Search.largest v) in
  let eta = Nx.exp2 (Nx.floor (Nx.mul_s (Nx.add (half s) (half y)) 0.5)) in
  (Nx.div s eta, Nx.div y eta)

(* [inverse_curvature ~ys y v] is [(yᵀs / yᵀy) v], the initial inverse Hessian
   of Nocedal and Wright, (6.20), on [v]. It divides by [|y|] twice: a
   {!balance}d [y] is about the square root of the curvature, so [yᵀy] overflows
   at float16 from a curvature of [2^16], or less over many components, and
   would scale the direction to zero. *)
let inverse_curvature ~ys y v =
  let size = Search.norm y in
  Nx.mul (Nx.div ys size) (Nx.div v size)

let outer u v = Nx.mul (Nx.reshape [| -1; 1 |] u) (Nx.reshape [| 1; -1 |] v)

(* BFGS keeps the inverse Hessian's estimate [H], the {!inverse_curvature}
   before its first update, and updates it by [H ← (I − ρ s yᵀ) H (I − ρ y sᵀ) +
   ρ s sᵀ], [ρ = 1 / yᵀs], on a pair of positive curvature, expanded to [H − ρ
   (s (H y)ᵀ + H y sᵀ) + (ρ² yᵀ H y + ρ) s sᵀ]: one product [H y], added in
   {!Num.sum_rows}'s fixed order, so that a compiled search rounds as an eager
   one. Its pairs are {!balance}d. *)
let bfgs_method at dtype n ~trials evaluate =
  let eye = Nx.eye_at at dtype n in
  let direction (s : _ Search.state) (h, _) =
    (Nx.neg (Num.matvec h s.fx), Nx.scalar_at at Nx.bool false)
  in
  (* [B = H⁻¹], factored once per step; its segments are computed from every
     segment's direction and start as rows, [n²] numbers each, as [B]. *)
  let model (h, _) =
    let b = Nx.inv h in
    let segments p =
      let column = Nx.reshape [| n + 1; 1 |] p.starts
      and row = Nx.reshape [| 1; n |] p.t
      and d0 = Nx.reshape [| 1; n |] p.d0 in
      let live = Nx.reshape [| n + 1; 1 |] (Nx.isfinite p.starts) in
      let dirs = Nx.mul (Nx.cast dtype (Nx.greater row column)) d0 in
      let reached =
        Nx.where live
          (Nx.mul (Nx.minimum row column) d0)
          (Nx.zeros_at at dtype [| n + 1; n |])
      in
      let rowdot a c = Num.sum_rows (Nx.mul a c) in
      ( Nx.add (Num.matvec dirs p.g) (rowdot dirs (Nx.matmul reached b)),
        rowdot dirs (Nx.matmul dirs b) )
    in
    {
      apply = (fun v -> Num.matvec b v);
      segments;
      reduced =
        (fun ~free r ->
          let a =
            Nx.add (Nx.mul (outer free free) b) (Nx.diag (Nx.rsub_s 1. free))
          in
          Nx.mul free (Nx.solve a (Nx.neg r)));
    }
  in
  let update step y (h, first) =
    let step, y = balance step y in
    let ys = Search.dot y step in
    let curved = Nx.greater_s ys 0. in
    let rho = Nx.recip (Nx.where curved ys (Nx.ones_like ys)) in
    let h =
      Nx.where (Nx.logical_and first curved) (inverse_curvature ~ys y eye) h
    in
    let hy = Num.matvec h y in
    let h' =
      Nx.add
        (Nx.sub h (Nx.mul rho (Nx.add (outer step hy) (outer hy step))))
        (Nx.mul
           (Nx.add (Nx.mul (Nx.square rho) (Search.dot y hy)) rho)
           (outer step step))
    in
    (Nx.where curved h' h, Nx.logical_and first (Nx.logical_not curved))
  in
  Method
    {
      memory = Nx.Ptree.(pair tensor tensor);
      init = (eye, Nx.scalar_at at Nx.bool true);
      direction;
      update;
      kind = Quasi_newton { search = wolfe dtype ~trials evaluate; model };
    }

(* L-BFGS keeps the last [m] pairs of positive curvature, {!balance}d, newest
   first, zero in an empty slot. The direction is the two-loop recursion
   (Nocedal, 1980) over them, an empty slot entering neither loop, with the
   {!inverse_curvature} of the newest pair. In a box its model is the compact
   representation [B = θ I − W M Wᵀ] of Byrd, Nocedal and Schnabel (1994), [W =
   [Y, θ S]], [M = [[−D, Lᵀ], [L, θ SᵀS]]⁻¹], [D] the pairs' curvatures and [L]
   their [sᵢᵀ yⱼ] of [i] newer than [j], with [θ] the newest pair's [yᵀy / yᵀs];
   its reduced systems are solved by Sherman, Morrison and Woodbury's formula on
   the [2m × 2m] matrix. *)
let lbfgs_method at dtype n m ~trials evaluate =
  let direction (s : _ Search.state) (ss, (ys, rhos)) =
    let pair i = (Nx.get [ i ] ss, Nx.get [ i ] ys, Nx.get [ i ] rhos) in
    let pairs = Array.init m pair in
    let alphas = Array.make m (Nx.scalar_at at dtype 0.) in
    let q = ref s.fx in
    for i = 0 to m - 1 do
      let s, y, rho = pairs.(i) in
      alphas.(i) <- Nx.mul rho (Search.dot s !q);
      q := Nx.sub !q (Nx.mul alphas.(i) y)
    done;
    let _, y, rho = pairs.(0) in
    let scaled = inverse_curvature ~ys:(Nx.recip rho) y !q in
    let r = ref (Nx.where (Nx.greater_s rho 0.) scaled !q) in
    for i = m - 1 downto 0 do
      let s, y, rho = pairs.(i) in
      let beta = Nx.mul rho (Search.dot y !r) in
      r := Nx.add !r (Nx.mul (Nx.sub alphas.(i) beta) s)
    done;
    (Nx.neg !r, Nx.scalar_at at Nx.bool false)
  in
  let model (ss, (ys, _)) =
    let sy = Num.gram ss ys in
    let curvature = Nx.diagonal sy in
    let valid = Nx.greater_s curvature 0. in
    let c0 = Nx.get [ 0 ] curvature in
    let theta =
      Nx.where (Nx.get [ 0 ] valid)
        (Nx.div
           (Search.dot (Nx.get [ 0 ] ys) (Nx.get [ 0 ] ys))
           (Nx.where (Nx.get [ 0 ] valid) c0 (Nx.ones_like c0)))
        (Nx.ones_like c0)
    in
    let both = Nx.concatenate ~axis:0 [ valid; valid ] in
    let w =
      Nx.mul
        (Nx.reshape [| 2 * m; 1 |] (Nx.cast dtype both))
        (Nx.concatenate ~axis:0 [ ys; Nx.mul theta ss ])
    in
    let index = Nx.arange_at at Nx.int32 0 m 1 in
    let newer =
      Nx.cast dtype
        (Nx.less (Nx.reshape [| m; 1 |] index) (Nx.reshape [| 1; m |] index))
    in
    let l = Nx.mul sy newer in
    let k =
      Nx.concatenate ~axis:0
        [
          Nx.concatenate ~axis:1 [ Nx.neg (Nx.diag curvature); Nx.transpose l ];
          Nx.concatenate ~axis:1
            [ l; Nx.mul theta (Num.gram ss ss) ];
        ]
    in
    let kept =
      Nx.logical_and
        (Nx.reshape [| 2 * m; 1 |] both)
        (Nx.reshape [| 1; 2 * m |] both)
    in
    let k = Nx.where kept k (Nx.eye_at at dtype (2 * m)) in
    let mm = Nx.inv k in
    (* Along the sorted breakpoints every quantity is a prefix sum in the [2m]
       space of [W]: on segment [j], [p = Wᵀ d] and [c = Wᵀ z] with [z_i = min
       (t_i, s_j) d_i], so [c = Σ_{k<j} t_k d_k w_k + s_j p], [dᵀz = s_j dᵀd],
       and [f' = gᵀd + θ s_j dᵀd − pᵀ M c], [f'' = θ dᵀd − pᵀ M p]: [O(n m)]
       numbers for the whole path. *)
    let segments p =
      let sorted v = Nx.take p.order v in
      let d = sorted p.d0 and g = sorted p.g and t = sorted p.t in
      let rows = Nx.take ~axis:1 p.order w in
      let before v =
        Nx.concatenate ~axis:0
          [ Nx.zeros_at at dtype [| 1 |]; Nx.cumsum ~axis:0 v ]
      in
      let before_rows v =
        Nx.concatenate ~axis:1
          [ Nx.zeros_at at dtype [| 2 * m; 1 |]; Nx.cumsum ~axis:1 v ]
      in
      let finite_t = Nx.where (Nx.isfinite t) t (Nx.zeros_like t) in
      let total v = Nx.reshape [||] (Num.sum_rows (Nx.reshape [| 1; n |] v)) in
      let dd = Nx.sub (total (Nx.square d)) (before (Nx.square d)) in
      let gd = Nx.sub (total (Nx.mul g d)) (before (Nx.mul g d)) in
      let pw = Nx.mul rows (Nx.reshape [| 1; n |] d) in
      let ps =
        Nx.sub (Nx.reshape [| 2 * m; 1 |] (Num.sum_rows pw)) (before_rows pw)
      in
      let starts =
        Nx.where (Nx.isfinite p.starts) p.starts (Nx.zeros_like p.starts)
      in
      let cs =
        Nx.add
          (before_rows (Nx.mul pw (Nx.reshape [| 1; n |] finite_t)))
          (Nx.mul ps (Nx.reshape [| 1; n + 1 |] starts))
      in
      let quad a c =
        Num.sum_rows
          (Nx.transpose (Nx.mul a (Num.gram mm (Nx.transpose c))))
      in
      ( Nx.sub (Nx.add gd (Nx.mul (Nx.mul theta starts) dd)) (quad ps cs),
        Nx.sub (Nx.mul theta dd) (quad ps ps) )
    in
    {
      apply =
        (fun v ->
          Nx.sub (Nx.mul theta v)
            (Num.matvec (Nx.transpose w) (Num.matvec mm (Num.matvec w v))));
      segments;
      reduced =
        (fun ~free r ->
          let u = Nx.mul w (Nx.reshape [| 1; n |] free) in
          let inner =
            Nx.sub
              (Nx.eye_at at dtype (2 * m))
              (Nx.div (Num.gram mm (Num.gram u u)) theta)
          in
          let v = Nx.solve inner (Num.matvec mm (Num.matvec u r)) in
          Nx.neg
            (Nx.add (Nx.div r theta)
               (Nx.div (Num.matvec (Nx.transpose u) v) (Nx.square theta))));
    }
  in
  let push v memory =
    Nx.concatenate ~axis:0
      [ Nx.unsqueeze ~axes:[ 0 ] v; Nx.slice [ Nx.R (0, m - 1) ] memory ]
  in
  (* A pair of non-positive curvature is not kept. A kept pair's [ρ = 1 / yᵀs]
     is kept beside it, so that a direction does not take it again. *)
  let update step y (ss, (ys, rhos)) =
    let step, y = balance step y in
    let curvature = Search.dot y step in
    let keep = Nx.greater_s curvature 0. in
    let rho = Nx.recip (Nx.where keep curvature (Nx.ones_like curvature)) in
    ( Nx.where keep (push step ss) ss,
      (Nx.where keep (push y ys) ys, Nx.where keep (push rho rhos) rhos) )
  in
  Method
    {
      memory = Nx.Ptree.(pair tensor (pair tensor tensor));
      init =
        ( Nx.zeros_at at dtype [| m; n |],
          (Nx.zeros_at at dtype [| m; n |], Nx.zeros_at at dtype [| m |]) );
      direction;
      update;
      kind = Quasi_newton { search = wolfe dtype ~trials evaluate; model };
    }

(* Newton searches by Bertsekas's (1982) projected step: in a box, the
   coordinates within [ε] of a bound whose gradient pushes out of the box are
   active, [ε] the projected gradient's norm [|x − P (x − g)|], at most half
   the coordinate's width; its Hessian solve acts on the free ones and [−g]
   on the active ones; and the search backtracks by halving along the
   projection arc [P (x + α d)], [P] the identity without a box, to the
   sufficient decrease [f ≤ f x + c gᵀ (P (x + α d) − x)]. The undamped step
   is [P (x + d) − x].

   Near a minimum the decrease a step predicts falls below [f]'s rounding,
   and the sufficient decrease's bound rounds to [f x] itself, which [f]
   cannot show. There the step is judged as Newton's for the equation
   [r = 0], [r = x − P (x − g)] the projected gradient: a trial decreases
   where [|r|] strictly falls, as {!System.newton}'s search on its merit. A
   strict fall cannot go on, so at the floats' limit, where [g] is rounding
   and a step raises [f] as readily as it lowers it, the search finds none. *)
let projected ~trials evaluate ~project ~residual ~running ~taken (p : _ point)
    d =
  let dtype = Nx.dtype p.x in
  let r0 = Search.norm (residual p) in
  let trial alpha =
    let x = project (Nx.add p.x (Search.along alpha d)) in
    let q = evaluate x in
    let slope = Search.dot p.g (Nx.sub x p.x) in
    let bound = Nx.add p.value (Nx.mul_s slope Search.c) in
    let decrease =
      Nx.where (Nx.equal bound p.value)
        (Nx.less (Search.norm (residual q)) r0)
        (Nx.less_equal q.value bound)
    in
    ( pack q,
      q.value,
      Nx.logical_and (Nx.less_s slope 0.) decrease,
      Search.moves ~from:p.x x )
  in
  let shrink alpha _ = Nx.mul_s alpha 0.5 in
  let q, found, tries =
    Search.backtrack (point_ptree ()) dtype ~trials ~running ~taken ~shrink
      trial (pack p)
  in
  (unpack q, found, tries)

(* Newton solves [H δ = −g] with [linear] on Hessian-vector products, on the
   free coordinates: the operator is [H] there and the identity elsewhere. *)
let newton_method ~trials evaluate ~solve =
  let direction (s : _ Search.state) () = solve s.x ~free:None (Nx.neg s.fx) in
  let restricted (s : _ Search.state) () ~free =
    let u, failed = solve s.x ~free:(Some free) (Nx.neg (Nx.mul free s.fx)) in
    (Nx.sub u (Nx.mul (Nx.rsub_s 1. free) s.fx), failed)
  in
  Method
    {
      memory = Nx.Ptree.unit;
      init = ();
      direction;
      update = (fun _ _ () -> ());
      kind = Newton { search = projected ~trials evaluate; restricted };
    }

type ('q, 'd) box = { lo : ('q, 'd) vector; hi : ('q, 'd) vector }

let project box x = Nx.minimum box.hi (Nx.maximum box.lo x)

(* [P (x + d) − x], without the rounding of [x + d]: a [d] below [x]'s ulps
   would read 0, and the step or the projected gradient with it. *)
let clip box x d = Nx.minimum (Nx.sub box.hi x) (Nx.maximum (Nx.sub box.lo x) d)
let projected_gradient box x g = Nx.neg (clip box x (Nx.neg g))

(* The projection and the residual of Newton's search, in [box] or without
   one. *)
let arc = function
  | None -> (Fun.id, fun (q : _ point) -> q.g)
  | Some b -> (project b, fun (q : _ point) -> projected_gradient b q.x q.g)

(* The largest [α] at which [x + α d] is in the box, [x] in it. *)
let room box x d =
  let safe = Nx.where (Nx.equal_s d 0.) (Nx.ones_like d) d in
  Nx.min
    (Nx.where (Nx.greater_s d 0.)
       (Nx.div (Nx.sub box.hi x) safe)
       (Nx.where (Nx.less_s d 0.)
          (Nx.div (Nx.sub box.lo x) safe)
          (Nx.full_like d Float.infinity)))

(* The longest step along [d] from [x], at least the full one, which the box
   holds: a step the method's first models make too short grows up to the box's
   edge, as without a box, short of it by the rounding of [x + α d]. *)
let longest box x d =
  Nx.clamp ~min:1.
    (Nx.mul_s (room box x d) (1. -. (4. *. Num.eps (Nx.dtype x))))

(* A box holds no point where a coordinate's [lo] exceeds its [hi], or is [+∞]
   or NaN, or its [hi] is [−∞] or NaN: no float lies within, since every
   comparison with NaN is false. A lane in it stalls, whatever its start
   gave. *)
let empty box =
  Nx.any
    (Nx.logical_or
       (Nx.logical_or (Nx.greater box.lo box.hi)
          (Nx.logical_or (Nx.isnan box.lo) (Nx.isnan box.hi)))
       (Nx.logical_or
          (Nx.equal_s box.lo Float.infinity)
          (Nx.equal_s box.hi Float.neg_infinity)))

let emptied box st =
  match box with
  | None -> st
  | Some b -> Nx.where (empty b) (Nx.full_like st (Solution.code Stalled)) st

let empty_box =
  "lo exceeds hi, lo is +∞ or hi −∞, or one is NaN, in some coordinate: the \
   box holds no point."

let free box (x : _ vector) g =
  let w = Search.norm (projected_gradient box x g) in
  let w = Nx.reshape (Array.append (Nx.shape w) [| 1 |]) w in
  (* Bertsekas bounds [ε] by a constant. Half the width is the box's own: a
     coordinate is then near one bound at most. Far from a minimum the norm can
     exceed the box, and a coordinate held from the far side takes [−g] across
     the box and back, which the next iteration holds from the other bound. *)
  let w = Nx.minimum w (Nx.mul_s (Nx.sub box.hi box.lo) 0.5) in
  let active =
    Nx.logical_or
      (Nx.logical_and (Nx.less_equal x (Nx.add box.lo w)) (Nx.greater_s g 0.))
      (Nx.logical_and (Nx.greater_equal x (Nx.sub box.hi w)) (Nx.less_s g 0.))
  in
  Nx.cast (Nx.dtype x) (Nx.logical_not active)

(* The scaling of Bertsekas's projected step: the operator [a] on the
   coordinates [free] marks and the diagonal [held] on the others, so that it is
   diagonal on the held coordinates. *)
let restricted ~free ~held a v =
  Nx.add
    (Nx.mul free (a (Nx.mul free v)))
    (Nx.mul (Nx.mul (Nx.rsub_s 1. free) held) v)

(* The generalised Cauchy point and subspace step of Byrd, Lu, Nocedal and Zhu
   (1995) for the model [B] at [x] with gradient [g] in [box]. The projected
   gradient path [P (x − t g)] is piecewise linear: coordinate [i] reaches its
   bound at [t_i], and on the segment starting at [s] the free coordinates are
   those with [t_i > s], the point is [x + z] with [z_i = min (t_i, s) d_i], [d
   = −g] there. The model's slope and curvature along each segment, [f' = dᵀ g +
   dᵀ B z] and [f'' = dᵀ B d], are computed for every segment at once, and the
   Cauchy point is at the first segment whose model stops decreasing inside it.
   From there the subspace step minimises the model over the coordinates still
   free, truncated to stay in the box. *)
let cauchy model box x g =
  let dtype = Nx.dtype x in
  let inf = Nx.full_like x Float.infinity in
  let safe = Nx.where (Nx.equal_s g 0.) (Nx.ones_like g) g in
  let t =
    Nx.where (Nx.less_s g 0.)
      (Nx.div (Nx.sub x box.hi) safe)
      (Nx.where (Nx.greater_s g 0.) (Nx.div (Nx.sub x box.lo) safe) inf)
  in
  let d0 = Nx.where (Nx.greater_s t 0.) (Nx.neg g) (Nx.zeros_like g) in
  let sorted, order = Nx.sort t in
  let starts =
    Nx.concatenate ~axis:0 [ Nx.zeros_at (Nx.beside x) dtype [| 1 |]; sorted ]
  and ends =
    Nx.concatenate ~axis:0
      [ sorted; Nx.full_at (Nx.beside x) dtype [| 1 |] Float.infinity ]
  in
  let slope, curve = model.segments { g; d0; t; order; starts } in
  let positive = Nx.greater_s curve 0. in
  let inside =
    Nx.where positive
      (Nx.sub starts
         (Nx.div slope (Nx.where positive curve (Nx.ones_like curve))))
      (Nx.full_like curve Float.infinity)
  in
  let stops =
    Nx.logical_and (Nx.isfinite starts)
      (Nx.logical_or (Nx.greater_equal_s slope 0.) (Nx.less inside ends))
  in
  let j = Nx.reshape [| 1 |] (Nx.argmax (Nx.cast Nx.int32 stops)) in
  let pick v = Nx.reshape [||] (Nx.take j v) in
  let tstar =
    Nx.where (Nx.greater_equal_s (pick slope) 0.) (pick starts) (pick inside)
  in
  let z = clip box x (Nx.neg (Nx.mul tstar g)) in
  let free = Nx.cast dtype (Nx.greater t tstar) in
  let r = Nx.mul free (Nx.add g (model.apply z)) in
  let dhat = model.reduced ~free r in
  let alpha = Nx.clamp ~max:1. (room box (project box (Nx.add x z)) dhat) in
  Nx.add z (Nx.mul alpha dhat)

(* The resolution of a gradient method's answer, per component: the
   gradient's rounding is [ε] times its largest terms, about [λmax |x|∞] at
   a curvature of [λmax], and moves the zero by that over the least
   curvature [λmin], [ε κ |x|∞] in every component of a coupled problem,
   [κ] estimated by the two newest Rayleigh quotients of the accepted moves.
   A gradient that rounds to 0 within it is no proof of the answer. A
   coordinate held at a bound its gradient pushes against is fixed by the
   bound, and has none. *)
let resolution box ~kappa ~x ~g delta =
  let answer = Nx.add x delta in
  let r = Nx.broadcast_to (Nx.shape answer) (Search.resolution ~kappa answer) in
  match box with
  | None -> r
  | Some b ->
      let held =
        Nx.logical_or
          (Nx.logical_and (Nx.equal answer b.lo) (Nx.greater_s g 0.))
          (Nx.logical_and (Nx.equal answer b.hi) (Nx.less_s g 0.))
      in
      Nx.where held (Nx.zeros_like r) r

(* The search from [s]: the loop of iterations, each the method's undamped step
   tested, then its search for the running lanes. In a box the step stays in it:
   a Cauchy step searches the line through its subspace point up to the box's
   edge, a projected one its projection arc. *)
let descend ?box ~tol ~budget (Method m) (s : _ Search.state) value =
  let unbounded = Nx.full_like value Float.infinity in
  let step (s : _ Search.state) ((value, (mu, curvatures)), memory) =
    let here = { x = s.x; value; g = s.fx } in
    let delta, failed =
      match (box, m.kind) with
      | None, _ -> m.direction s memory
      | Some b, Quasi_newton { model; _ } ->
          ( cauchy (model memory) b s.x s.fx,
            Nx.scalar_at (Nx.beside s.x) Nx.bool false )
      | Some b, Newton { restricted; _ } ->
          let d, failed = restricted s memory ~free:(free b s.x s.fx) in
          (clip b s.x d, failed)
    in
    let s = { s with st = settle s.st failed Stalled } in
    let s = Search.read tol s ~map:delta in
    (* In a box the gradient is the projected one, zero on a held
       coordinate. *)
    let g =
      match box with None -> s.fx | Some b -> projected_gradient b s.x s.fx
    in
    let judge (s : _ Search.state) mu delta =
      let resolution =
        Some
          (resolution box
             ~kappa:(Search.condition curvatures)
             ~x:s.x ~g:s.fx delta)
      in
      Search.judge tol s ~map:delta ~mu ~resolution ~f:(Search.Paired g) delta
    in
    let downhill = Search.descends s.fx delta in
    (* The lanes [running] a search that [found] a decrease at [q] moved: a step
       below the floats' resolution is no decrease. *)
    let moves running q found =
      Nx.logical_and running
        (Nx.logical_and found
           (Nx.logical_not (Nx.all ~axes:[ -1 ] (Nx.equal q.x s.x))))
    in
    (* A quasi-Newton step is judged after its search, which measures the
       curvature along it: a lane converges only with that curvature in its
       bound. *)
    let s, at_limit, (q, moved, tries), mu, probing =
      match m.kind with
      | Quasi_newton { search; _ } ->
          let running = Nx.logical_and (searching s.st) downhill in
          let longest =
            match box with None -> unbounded | Some b -> longest b s.x delta
          in
          let q, found, spent, tries, bend =
            search ~running ~longest here delta
          in
          let moved = moves running q found in
          let c = Search.quotient tol ~x:s.x ~x':q.x (Nx.sub q.g s.fx) in
          let c = Nx.where moved c (Nx.full_like c Float.nan) in
          let mu = Search.least mu c in
          let unit = Nx.div delta (power delta) in
          (* A first search that moved nowhere says where the minimum is only if
             it closed a bracket: within the bracket's curvature of [x]. A lane
             whose trials all round to [x] has no bound and stalls. *)
          let mu =
            Nx.where
              (Nx.logical_or moved (Nx.logical_not (Nx.isnan mu)))
              mu
              (Search.bent tol ~x:s.x ~unit bend)
          in
          (* A search that ended without an accepted step, measured no curvature
             and moved within the gradient's rounding cannot give the reading
             the judgement waits for, and the next search would do the same
             until the budget: the lane is at the floats' limit. A step accepted
             on a stretch where [f] is linear, or a search that ran along one,
             is not. *)
          let hidden =
            Nx.logical_and (Nx.isnan c)
              (Nx.logical_and spent (Search.within_ulp s.x (Nx.sub q.x s.x)))
          in
          let moved = Nx.logical_and moved (Nx.logical_not hidden) in
          (* A lane whose search moved nowhere is judged on the Newton step of
             the bracket that search closed, [−(∇fᵀu / κ) u] along [δ]'s
             direction [u] at the bracket's curvature [κ]: [δ]'s length is the
             model's, which no reading confirmed, as BFGS's first [δ = −∇f],
             which is in [f]'s units and would end a lane at a minimum by [f]'s
             scale. The Newton step passes the bracket's end where the bracket
             closed on a value while its slope still fell, so in a box it is
             projected on it, as [δ] is. *)
          let delta =
            let closed =
              Nx.logical_and (Nx.logical_not moved) (Nx.greater_s bend 0.)
            in
            let newton =
              Search.along (Nx.div (Search.dot s.fx unit) (Nx.neg bend)) unit
            in
            let newton =
              match box with None -> newton | Some b -> clip b s.x newton
            in
            Search.hold closed newton delta
          in
          let s, at_limit =
            judge s (Some (mu, Nx.logical_not (Nx.isnan c))) delta
          in
          (s, at_limit, (q, moved, tries), mu, Nx.zeros_like downhill)
      | Newton { search; _ } ->
          let s, probing, step = Search.probe ~budget s ~map:delta in
          let s, at_limit = judge s None delta in
          let project, residual = arc box in
          let running =
            Nx.logical_and (searching s.st) (Nx.logical_or downhill probing)
          in
          let q, found, tries =
            search ~project ~residual ~running ~taken:probing here step
          in
          let moved = moves running q found in
          (s, at_limit, (q, moved, tries), mu, probing)
    in
    let st =
      settle s.st
        (Nx.logical_and (Nx.logical_not downhill) (Nx.logical_not probing))
        Stalled
    in
    let s = Search.limit { s with st } at_limit ~at:(Nx.logical_not moved) in
    let st = s.st in
    let moved = Nx.logical_and moved (searching st) in
    let d = Nx.sub q.x s.x and y = Nx.sub q.g s.fx in
    let memory' = m.update d y memory in
    let memory =
      Nx.Ptree.map2 m.memory (fun _ a b -> Search.hold moved a b) memory' memory
    in
    ( {
        s with
        x = Search.hold moved q.x s.x;
        fx = Search.hold moved q.g s.fx;
        st;
        n = Nx.add s.n tries;
      },
      ( ( Search.hold moved q.value value,
          ( mu,
            Nx.Ptree.map2
              Nx.Ptree.(pair tensor tensor)
              (fun _ a b -> Search.hold moved a b)
              (Search.curvature curvatures ~step:d y)
              curvatures ) ),
        memory ) )
  in
  let none = Nx.full_like value Float.nan in
  fst
    (Search.iterations ~budget
       Nx.Ptree.(pair (pair tensor (pair tensor (pair tensor tensor))) m.memory)
       step
       (s, ((value, (none, (none, none))), m.init)))

(* The first [steps] iterates from [p], the first [p.x]: a lane stops at a zero
   gradient or when its search finds no decrease, and repeats its estimate. *)
let path ~steps (Method m) (p : _ point) =
  let lanes = Nx.shape p.value in
  let trip (p, (memory, stopped)) () =
    let s =
      {
        (Search.start p.x p.g) with
        st = Nx.full_at (Nx.beside p.x) Nx.int32 lanes running;
      }
    in
    let delta, failed = m.direction s memory in
    let flat = Nx.all ~axes:[ -1 ] (Nx.equal_s p.g 0.) in
    let downhill = Search.descends p.g delta in
    let stopped =
      Nx.logical_or stopped
        (Nx.logical_or failed (Nx.logical_or flat (Nx.logical_not downhill)))
    in
    let running = Nx.logical_not stopped in
    let q, found =
      match m.kind with
      | Quasi_newton { search; _ } ->
          let longest = Nx.full_like p.value Float.infinity in
          let q, found, _, _, _ = search ~running ~longest p delta in
          (q, found)
      | Newton { search; _ } ->
          let project, residual = arc None in
          let taken = Nx.zeros_like running in
          let q, found, _ = search ~project ~residual ~running ~taken p delta in
          (q, found)
    in
    let moved = Nx.logical_and running found in
    let memory' = m.update (Nx.sub q.x p.x) (Nx.sub q.g p.g) memory in
    let memory =
      Nx.Ptree.map2 m.memory (fun _ a b -> Search.hold moved a b) memory' memory
    in
    let q =
      {
        x = Search.hold moved q.x p.x;
        value = Search.hold moved q.value p.value;
        g = Search.hold moved q.g p.g;
      }
    in
    ((q, (memory, Nx.logical_or stopped (Nx.logical_not found))), p.x)
  in
  let _, xs =
    Rune.scan
      Nx.Ptree.(pair (point_ptree ()) (pair m.memory tensor))
      Nx.Ptree.tensor Nx.Ptree.tensor
      (fun (p, rest) _ ->
        let (q, rest), x = trip (unpack p, rest) () in
        ((pack q, rest), x))
      ~init:(pack p, (m.init, Nx.zeros_at (Nx.beside p.x) Nx.bool lanes))
      (Nx.arange_at (Nx.beside p.x) Nx.int32 0 steps 1)
  in
  xs

(* Solve *)

let fix (st : Solution.status) _ =
  match st with
  | Budget_spent -> "Raise the budget, or start nearer the minimum."
  | Stalled ->
      "The line search found no decrease, the step was not downhill, or the \
       linear solve failed: the minimum may be below f's rounding, f may be \
       scaled too small for a step to move x, its gradient may not be smooth, \
       or linear may not suit its Hessian."
  | Not_finite -> "f or its gradient is not finite at the start."
  | Converged | Not_bracketed -> ""

(* [fix], naming an empty box from the fact [box_facts] reports. *)
let boxed_fix box (st : Solution.status) facts =
  match (st, box) with
  | Stalled, Some _ when List.assoc_opt "empty box" facts = Some 1. -> empty_box
  | _ -> fix st facts

let box_facts dtype box =
  match box with
  | None -> []
  | Some b -> [ Solution.Fact ("empty box", Nx.cast dtype (empty b)) ]

(* A minimum stated as the zero of rune's gradient of [objective] at [estimate];
   a lane that did not converge holds its estimate, with a zero derivative. *)
let minimum fn x linear ~dtype ~st objective estimate =
  let ok = Nx.equal_s st (Solution.code Converged) in
  let gradient = Rune.grad x objective in
  Rune.root x
    ~linear_solve:(Linear.derivative fn x linear)
    ~residual:(fun v ->
      let minus = Nx.scalar_at (Nx.beside st) dtype (-1.) in
      Nx.Ptree.map2 x
        (fun _ res off -> Nx.where (Nx.broadcast_to (Nx.shape res) ok) res off)
        (gradient v)
        (Nx.Ptree.axpy x minus estimate v))
    (fun () -> estimate)

(* The vector problem of a gradient method on the float tensors of [x]: the
   space, the objective checked to be a scalar, its value and rune's gradient at
   a vector, the method, and the start. *)
type ('x, 'b, 'd) problem =
  | Problem : {
      dtype : (float, 'q) Nx.dtype;
      size : int;
      ravel : 'x -> ('q, 'd) vector;
      unravel : ('q, 'd) vector -> 'x;
      objective : 'x -> (float, 'b, 'd) Nx.t;
      evaluate : ('q, 'd) vector -> ('q, 'd) point;
      meth : ('q, 'd) method_;
      start : ('q, 'd) point;
    }
      -> ('x, 'b, 'd) problem

let problem fn x kind linear f start =
  let (Linear.Space { dtype; size; ravel; unravel }) =
    Linear.space fn "the start" x start
  in
  let at = Nx.beside (ravel start) in
  let objective v =
    let y = f v in
    if Nx.ndim y <> 0 then
      invalid_arg
        (Printf.sprintf "%s: f returned a value of shape %s, not a scalar" fn
           (Num.shape (Nx.shape y)));
    y
  in
  let evaluate v =
    let value, g = Rune.value_and_grad x objective (unravel v) in
    {
      x = v;
      value = Rune.detach (Nx.cast dtype value);
      g = Rune.detach (ravel g);
    }
  in
  let trials = 3 * Num.precision dtype in
  let meth =
    match kind with
    | Bfgs -> bfgs_method at dtype size ~trials evaluate
    | Lbfgs memory -> lbfgs_method at dtype size memory ~trials evaluate
    | Newton ->
        let precondition =
          Linear.preconditioner fn x linear
            (fun v -> Rune.detach (ravel v))
            unravel
        in
        let gradient = Rune.grad x objective in
        let solve at ~free rhs =
          let hessian v =
            let hv u =
              Rune.detach
                (ravel (snd (Rune.jvp x x gradient (unravel at) (unravel u))))
            in
            match free with
            | None -> hv v
            | Some free -> restricted ~free ~held:(Nx.ones_like free) hv v
          in
          let r = Linear.run linear dtype size hessian precondition rhs in
          (Rune.detach r.u, Rune.detach (Linear.failed r))
        in
        newton_method ~trials evaluate ~solve
  in
  let start = evaluate (Rune.detach (ravel start)) in
  Problem { dtype; size; ravel; unravel; objective; evaluate; meth; start }

(* A side of the box as a vector: [ravel] of its value, or [inf] in each
   coordinate of the vector [like] where the side is absent. *)
let bound ravel like inf = function
  | Some side -> ravel side
  | None -> Nx.full_like like inf

(* The answer at [estimate]: the zero of rune's gradient of [objective], or
   under the box of [lo] and [hi] the zero of [x − P (x − ∇f x)], so a
   coordinate held at a bound follows the bound. *)
let answer fn x linear ~dtype ~st ~ravel ~unravel ?lo ?hi objective estimate =
  match (lo, hi) with
  | None, None -> minimum fn x linear ~dtype ~st objective estimate
  | _ ->
      let ok = Nx.equal_s st (Solution.code Converged) in
      let gradient = Rune.grad x objective in
      let xh = ravel estimate in
      Rune.root x
        ~linear_solve:(Linear.derivative fn x linear)
        ~residual:(fun v ->
          let rv = ravel v in
          let rlo = bound ravel rv Float.neg_infinity lo
          and rhi = bound ravel rv Float.infinity hi in
          let clipped =
            Nx.minimum rhi (Nx.maximum rlo (Nx.sub rv (ravel (gradient v))))
          in
          unravel (Nx.where ok (Nx.sub rv clipped) (Nx.sub rv xh)))
        (fun () -> estimate)

(* The box of [lo] and [hi] on the vectors of [ravel], detached, an absent side
   infinite in each coordinate of [like]; none without either side. A lane whose
   [lo] exceeds its [hi] somewhere has no point, and stalls. *)
let box_of ravel like ?lo ?hi () =
  match (lo, hi) with
  | None, None -> None
  | _ ->
      let side v inf = Rune.detach (bound ravel like inf v) in
      Some { lo = side lo Float.neg_infinity; hi = side hi Float.infinity }

let gradient_solve fn x m kind linear ?lo ?hi ~tol ~budget f start =
  let (Problem p) = problem fn x kind linear f start in
  let box = box_of p.ravel p.start.x ?lo ?hi () in
  let start =
    match box with
    | None -> p.start
    | Some b -> p.evaluate (project b p.start.x)
  in
  let s = Search.start start.x start.g in
  let s =
    {
      s with
      st = settle s.st (Nx.logical_not (Nx.isfinite start.value)) Not_finite;
    }
  in
  let s = { s with st = emptied box s.st } in
  let s =
    if p.size = 0 then
      {
        s with
        st = Nx.scalar_at (Nx.beside s.x) Nx.int32 (Solution.code Converged);
      }
    else descend ?box ~tol ~budget p.meth s start.value
  in
  let value =
    answer fn x linear ~dtype:p.dtype ~st:s.st ~ravel:p.ravel ~unravel:p.unravel
      ?lo ?hi p.objective (p.unravel s.x)
  in
  Solution.v ~fn
    ~settings:
      (Format.asprintf "method %s, solver %s, tol %a, budget %d%s" (name m)
         (Linear.name linear) Tol.pp tol budget
         (if Option.is_some box then ", in a box" else ""))
    ~spent:{ used = s.k; unit = "iterations"; budget }
    ~fix:(boxed_fix box) ~value ~error:(p.unravel s.e) ~status:s.st
    ~evaluations:s.n
    ~facts:
      ([
         Solution.Fact ("gradient", Search.norm s.fx);
         Fact ("contraction", Search.contraction s);
       ]
      @ box_facts p.dtype box)
    ()

(* [rows x like xs] is the structure [like] with each float tensor read from the
   columns of [xs] in walk order, stacked on a leading axis of [xs]'s rows, and
   each other tensor repeated along it. *)
let rows x like xs =
  let steps = Nx.dim 0 xs in
  let leaves, _ = Nx.Ptree.flatten x like in
  let _, parts =
    List.fold_left_map
      (fun at (Nx.P t as p) ->
        let shape = Array.append [| steps |] (Nx.shape t) in
        if not (Linear.is_float p) then (at, Nx.P (Nx.broadcast_to shape t))
        else
          let n = Nx.numel t in
          ( at + n,
            Nx.P
              (Nx.reshape shape
                 (Nx.cast (Nx.dtype t)
                    (Nx.slice [ Nx.A; Nx.R (at, at + n) ] xs))) ))
      0 leaves
  in
  Nx.Ptree.rebuild x ~like parts

(* Levenberg–Marquardt

   The estimate and the residual are vectors of [x]'s dtype. Each iteration
   materialises [J] with one Jacobian-vector product per unknown, then solves
   [(JᵀJ + λ D) δ = −Jᵀ r] with [linear], [D] the running maximum of [JᵀJ]'s
   diagonal. A step is accepted when it achieves more than [10⁻⁴] of the
   decrease of [|r|² / 2] the linear model predicts, [ρ > 10⁻⁴], the decrease
   measured or, when the cost changes by less than its rounding [√ε |r|² / 2],
   estimated from the gradients at the step's ends; [λ] then shrinks by [max
   (1/3, 1 − (2ρ − 1)³)], and on a rejection grows by a factor that doubles with
   each rejection in a row (Nielsen, 1999), so it falls on accepted steps and
   near a small-residual minimum the steps are Gauss–Newton's.

   In a box the step is Bertsekas's projected one, with [JᵀJ + λ D] as its
   scaling: the matrix keeps only its diagonal on the held coordinates, so a
   held coordinate's step is [−g / (JᵀJ + λ D)ᵢᵢ], which [λ] shrinks as it does
   the others. A step solved on every coordinate and then projected can rise for
   every [λ]: at [x₀ ≤ 0] with [g = (−½, 0)], the solve couples [x₁] to the [x₀]
   the projection removes, and [x₁] alone moves uphill (Bertsekas, 1982, §2, his
   Fig. 1). *)

(* [Jᵀ v] and the sums of squares of [J]'s columns, added in {!Num.sum_rows}'s
   fixed order, so that a compiled fit rounds as an eager one: a contraction
   lets its association depend on the shapes it reads. *)
let jtv j v = Num.matvec (Nx.transpose j) v
let columns j = Num.sum_rows (Nx.transpose (Nx.square j))

let accept_ratio = 1e-4
let lambda0 = 1e-3

type ('x, 'd) lm =
  | Lm : {
      dtype : (float, 'q) Nx.dtype;
      size : int;
      ravel : 'x -> ('q, 'd) vector;
      unravel : ('q, 'd) vector -> 'x;
      residual : ('q, 'd) vector -> ('q, 'd) vector;
      jacobian : ('q, 'd) vector -> ('q, 'd) vector;
      solve :
        ('q, 'd) vector ->
        free:('q, 'd) vector option ->
        ('q, 'd) vector ->
        ('q, 'd) vector ->
        ('q, 'd) vector * 'd Nx.bool_t;
      cost : 'x -> (float, 'q, 'd) Nx.t;
      start : ('q, 'd) vector;
    }
      -> ('x, 'd) lm

let lm_problem fn x r linear f start =
  let (Linear.Space { dtype; size; ravel; unravel }) =
    Linear.space fn "the start" x start
  in
  let (Linear.Space { ravel = ravel_r; _ }) =
    Linear.space fn "f's result" r (f start)
  in
  let residual v = Nx.cast dtype (ravel_r (f (unravel v))) in
  let jacobian v =
    Nx.transpose
      (Rune.vmap
         Nx.Ptree.(tensor @-> returns tensor)
         (fun dv -> snd (Rune.jvp' residual v dv))
         (Nx.eye_at (Nx.beside (ravel start)) dtype size))
  in
  let precondition =
    Linear.preconditioner fn x linear (fun v -> Rune.detach (ravel v)) unravel
  in
  (* [JᵀJ + Λ], with [Λ] the diagonal [damping]; in a box, its diagonal on the
     held coordinates. *)
  let solve j ~free damping rhs =
    let damped v =
      Nx.add (jtv j (Num.matvec j v)) (Nx.mul damping v)
    in
    let apply =
      match free with
      | None -> damped
      | Some free ->
          let held = Nx.add (columns j) damping in
          restricted ~free ~held damped
    in
    let run = Linear.run linear dtype size apply precondition rhs in
    (Rune.detach run.u, Rune.detach (Linear.failed run))
  in
  let cost v =
    let rv = residual (ravel v) in
    Nx.mul_s (Search.dot rv rv) 0.5
  in
  Lm
    {
      dtype;
      size;
      ravel;
      unravel;
      residual = (fun v -> Rune.detach (residual v));
      jacobian = (fun v -> Rune.detach (jacobian v));
      solve;
      cost;
      start = Rune.detach (ravel start);
    }

(* One trial of the damped step [delta] from [x] with residual [r]: the point,
   its residual, and whether the step is accepted, with its ratio [ρ]. A step
   projected on a box can leave the linear model no decrease to predict, and
   then [ρ] is no measure: it is rejected. *)
let lm_trial residual ~jacobian ~project ~running j x r g delta =
  let xt = project (Nx.add x delta) in
  let step = Nx.sub xt x in
  let rt = residual xt in
  let jt = jacobian xt in
  let gt = jtv jt rt in
  (* The cost and the decreases are measured on [r / m], [m] the largest [|r|]
     at the step's start: a constant factor, which [ρ] and the rounding band do
     not see, and under which the squares of residuals below 10⁻¹⁵⁴ do not
     underflow to [ρ = 0 / 0]. *)
  let m = Search.largest r in
  let over v = Nx.div v m in
  let half_square v = Nx.mul_s (Search.dot (over v) (over v)) 0.5 in
  let jd = Num.matvec j step in
  let predicted =
    Nx.sub (Nx.neg (Search.dot (over g) (over step))) (half_square jd)
  in
  let cost = half_square r and cost' = half_square rt in
  (* Within [√ε |r|² / 2] of the cost its measured decrease is rounding. There
     the decrease is the gradients' trapezoid along the step, [−(∇ + ∇') · s /
     2], exact for a quadratic, with [∇' = J'ᵀ r'] rune's gradient at the trial
     point, which holds the residual's curvature that [JᵀJ] lacks. The trial's
     Jacobian is the next iteration's when the step is taken, so a search
     materialises one Jacobian per iteration as before. *)
  let band = Nx.mul_s cost (sqrt (Num.eps (Nx.dtype cost))) in
  let blurred = Nx.less_equal (Nx.abs (Nx.sub cost' cost)) band in
  let trapezoid =
    Nx.mul_s (Search.dot (over (Nx.add g gt)) (over step)) (-0.5)
  in
  let decrease = Nx.where blurred trapezoid (Nx.sub cost cost') in
  let rho = Nx.div decrease predicted in
  let ok =
    Nx.logical_and running
      (Nx.logical_and (Search.finite rt)
         (Nx.logical_and
            (Nx.greater_s predicted 0.)
            (Nx.greater_s rho accept_ratio)))
  in
  (xt, rt, jt, gt, ok, rho)

let lm_damping ~running ~ok rho (lambda, nu) =
  let shrink =
    Nx.maximum
      (Nx.full_like rho (1. /. 3.))
      (Nx.rsub_s 1. (Nx.pow_s (Nx.sub_s (Nx.mul_s rho 2.) 1.) 3.))
  in
  let rejected = Nx.logical_and running (Nx.logical_not ok) in
  ( Nx.where ok (Nx.mul lambda shrink)
      (Nx.where rejected (Nx.mul lambda nu) lambda),
    Nx.where ok (Nx.full_like nu 2.) (Nx.where rejected (Nx.mul_s nu 2.) nu) )

let lm_solve fn x r linear ?lo ?hi ~tol ~budget f start =
  let (Lm p) = lm_problem fn x r linear f start in
  let box = box_of p.ravel p.start ?lo ?hi () in
  (* Under a box the steps are projected onto it. *)
  let project = match box with None -> Fun.id | Some b -> project b in
  let x0 = project p.start in
  let s = Search.start x0 (p.residual x0) in
  let j0 = p.jacobian x0 in
  let s = { s with st = emptied box s.st } in
  let lanes = [||] in
  let step (s : _ Search.state) ((d, (lambda, (nu, (j, g)))), curvatures) =
    let d = Nx.maximum d (columns j) in
    let toward v = Nx.sub (project (Nx.add s.x v)) s.x in
    let free = Option.map (fun b -> free b s.x g) box in
    (* The gradient, projected in a box: zero on a held coordinate. *)
    let gp =
      match box with
      | None -> g
      | Some _ -> Nx.sub s.x (project (Nx.sub s.x g))
    in
    let delta, failed = p.solve j ~free (Nx.mul lambda d) (Nx.neg g) in
    let delta = toward delta in
    let s = { s with st = settle s.st failed Stalled } in
    let s, probing, step =
      Search.probe ~budget (Search.read tol s ~map:delta) ~map:delta
    in
    let gate =
      Search.accepted tol
        ~e:(Search.error (Search.contraction s) ~x:s.x ~f:(Search.Paired gp) delta)
        ~y:(Nx.add s.x delta)
    in
    (* The Gauss–Newton step, solved only once the damped step has met the test;
       a failed solve leaves the damped step, which then decides. *)
    let gauss, _ =
      Rune.iterate
        Nx.Ptree.(pair tensor tensor)
        ~max:1
        ~until:(fun (_, settled) -> settled)
        (fun _ ->
          let gn, gn_failed = p.solve j ~free (Nx.zeros_like d) (Nx.neg g) in
          ( Nx.where gn_failed delta (toward gn),
            Nx.scalar_at (Nx.beside g) Nx.bool true ))
        (delta, Nx.logical_not gate)
    in
    (* The curvatures measured are [JᵀJ]'s, whose condition is the square of
       [J]'s, and the answer is fixed by [r]'s rounding over [J]'s least
       singular value. *)
    let resolution =
      resolution box
        ~kappa:(Nx.sqrt (Search.condition curvatures))
        ~x:s.x ~g delta
    in
    let s, _ =
      Search.judge tol s ~map:delta ~mu:None ~resolution:(Some resolution)
        ~f:(Search.Paired gp) gauss
    in
    let running = searching s.st in
    let xt, rt, jt, gt, ok, rho =
      lm_trial p.residual ~jacobian:p.jacobian ~project ~running j s.x s.fx g
        (toward step)
    in
    (* A probe is taken wherever the residual is finite there, and leaves the
       damping as it was. *)
    let measured = Nx.logical_not probing in
    let lambda, nu =
      lm_damping
        ~running:(Nx.logical_and running measured)
        ~ok:(Nx.logical_and ok measured)
        rho (lambda, nu)
    in
    let ok =
      Nx.logical_or ok
        (Nx.logical_and (Nx.logical_and running probing) (Search.finite rt))
    in
    ( {
        s with
        x = Search.hold ok xt s.x;
        fx = Search.hold ok rt s.fx;
        n = Nx.add s.n (Nx.cast Nx.int32 running);
      },
      ( (d, (lambda, (nu, (Search.hold ok jt j, Search.hold ok gt g)))),
        Nx.Ptree.map2
          Nx.Ptree.(pair tensor tensor)
          (fun _ a b -> Search.hold ok a b)
          (Search.curvature curvatures ~step:(Nx.sub xt s.x) (Nx.sub gt g))
          curvatures ) )
  in
  let s =
    if p.size = 0 then
      {
        s with
        st = Nx.scalar_at (Nx.beside s.x) Nx.int32 (Solution.code Converged);
      }
    else
      fst
        (Search.iterations ~budget
           Nx.Ptree.(
             pair
               (pair tensor (pair tensor (pair tensor (pair tensor tensor))))
               (pair tensor tensor))
           step
           ( s,
             ( ( Nx.zeros_at (Nx.beside x0) p.dtype [| p.size |],
                 ( Nx.full_at (Nx.beside x0) p.dtype lanes lambda0,
                   ( Nx.full_at (Nx.beside x0) p.dtype lanes 2.,
                     (j0, jtv j0 s.fx) ) ) ),
               let none = Nx.full_at (Nx.beside x0) p.dtype lanes Float.nan in
               (none, none) ) ))
  in
  let value =
    answer fn x linear ~dtype:p.dtype ~st:s.st ~ravel:p.ravel ~unravel:p.unravel
      ?lo ?hi p.cost (p.unravel s.x)
  in
  Solution.v ~fn
    ~settings:
      (Format.asprintf
         "method levenberg_marquardt, solver %s, tol %a, budget %d%s"
         (Linear.name linear) Tol.pp tol budget
         (if Option.is_some box then ", in a box" else ""))
    ~spent:{ used = s.k; unit = "iterations"; budget }
    ~fix:(boxed_fix box) ~value ~error:(p.unravel s.e) ~status:s.st
    ~evaluations:s.n
    ~facts:
      ([
         Solution.Fact ("residual", Search.norm s.fx);
         Fact ("contraction", Search.contraction s);
       ]
      @ box_facts p.dtype box)
    ()

(* The first [steps] estimates of Levenberg–Marquardt from [start]: a lane stops
   at a zero gradient or when its step no longer moves its estimate. *)
let lm_path fn x r linear ~steps f start =
  let (Lm p) = lm_problem fn x r linear f start in
  let trip ((x, (r, j)), (d, (lambda, (nu, stopped)))) _ =
    let g = jtv j r in
    let d = Nx.maximum d (columns j) in
    let delta, failed = p.solve j ~free:None (Nx.mul lambda d) (Nx.neg g) in
    let still =
      Nx.logical_or
        (Nx.all (Nx.equal_s g 0.))
        (Nx.all (Nx.equal (Nx.add x delta) x))
    in
    let stopped = Nx.logical_or stopped (Nx.logical_or failed still) in
    let running = Nx.logical_not stopped in
    let xt, rt, jt, _, ok, rho =
      lm_trial p.residual ~jacobian:p.jacobian ~project:Fun.id ~running j x r g
        delta
    in
    let lambda, nu = lm_damping ~running ~ok rho (lambda, nu) in
    ( ( (Search.hold ok xt x, (Search.hold ok rt r, Search.hold ok jt j)),
        (d, (lambda, (nu, stopped))) ),
      x )
  in
  let _, xs =
    Rune.scan
      Nx.Ptree.(
        pair
          (pair tensor (pair tensor tensor))
          (pair tensor (pair tensor (pair tensor tensor))))
      Nx.Ptree.tensor Nx.Ptree.tensor trip
      ~init:
        ( (p.start, (p.residual p.start, p.jacobian p.start)),
          ( Nx.zeros_at (Nx.beside p.start) p.dtype [| p.size |],
            ( Nx.scalar_at (Nx.beside p.start) p.dtype lambda0,
              ( Nx.scalar_at (Nx.beside p.start) p.dtype 2.,
                Nx.scalar_at (Nx.beside p.start) Nx.bool false ) ) ) )
      (Nx.arange_at (Nx.beside p.start) Nx.int32 0 steps 1)
  in
  rows x start xs

(* Nelder–Mead

   The simplex's [n + 1] vertices are the rows of [v], their values [fv]. A trip
   sorts them, reflects the worst through the centroid of the others, and
   expands, contracts outside or inside, or shrinks toward the best vertex, with
   Gao and Han's (2012) coefficients for [n] unknowns, 1, 1 + 2/n, 3/4 − 1/(2n)
   and 1 − 1/n: the classic 1, 2, 1/2, 1/2 collapse the simplex onto a subspace
   as [n] grows and stagnate, as on a 6-D quartic bowl. The second point and the
   shrink are evaluated only when the trip needs them. A non-finite value counts
   as [+∞]. When the simplex's diameter per component meets [tol], the points a
   step [σ] either way along each axis from the best vertex are evaluated: none
   lower by [10⁻⁴] of the decrease they predict converges, and otherwise the
   search continues from the simplex of the best vertex and the lower point of
   each pair (Kelley, 1999). *)

type ('x, 'd) simplex =
  | Simplex : {
      dtype : (float, 'q) Nx.dtype;
      size : int;
      ravel : 'x -> ('q, 'd) vector;
      unravel : ('q, 'd) vector -> 'x;
      values : ('q, 'd) vector -> ('q, 'd) vector;
      start : ('q, 'd) vector;
    }
      -> ('x, 'd) simplex

let simplex_problem (type b) fn x (f : _ -> (float, b, 'd) Nx.t) start =
  let (Linear.Space { dtype; size; ravel; unravel }) =
    Linear.space fn "the start" x start
  in
  let value v =
    let y = f (unravel v) in
    if Nx.ndim y <> 0 then
      invalid_arg
        (Printf.sprintf "%s: f returned a value of shape %s, not a scalar" fn
           (Num.shape (Nx.shape y)));
    let y = Nx.cast dtype y in
    Nx.where (Nx.isfinite y) y (Nx.full_like y Float.infinity)
  in
  let values vs =
    Rune.detach (Rune.vmap Nx.Ptree.(tensor @-> returns tensor) value vs)
  in
  Simplex
    { dtype; size; ravel; unravel; values; start = Rune.detach (ravel start) }

(* The first simplex's steps [h_i] at [x0]: a twentieth of [x0_i], or [2.5 ·
   10⁻⁴] where [x0_i] is zero. *)
let first_steps x0 =
  Nx.where (Nx.equal_s x0 0.) (Nx.full_like x0 0.00025) (Nx.mul_s x0 0.05)

(* The simplex of [x0] and [x0 + h_i e_i]. *)
let initial x0 =
  let h = first_steps x0 in
  Nx.concatenate ~axis:0
    [
      Nx.reshape [| 1; -1 |] x0; Nx.add (Nx.reshape [| 1; -1 |] x0) (Nx.diag h);
    ]

(* One trip of the simplex [(v, fv)]: the new simplex and the evaluations. *)
let reflect ?(project = Fun.id) values n (v, fv) =
  let nf = float n in
  let expansion = 1. +. (2. /. nf)
  and contraction = 0.75 -. (1. /. (2. *. nf))
  and shrinkage = 1. -. (1. /. nf) in
  let order = Nx.argsort fv in
  let v = Nx.take ~axis:0 order v and fv = Nx.take order fv in
  let best = Nx.get [ 0 ] v and worst = Nx.get [ n ] v in
  let fbest = Nx.get [ 0 ] fv
  and fsecond = Nx.get [ n - 1 ] fv
  and fworst = Nx.get [ n ] fv in
  let c =
    Nx.div_s
      (Num.sum_rows (Nx.transpose (Nx.slice [ Nx.R (0, n) ] v)))
      (Float.of_int n)
  in
  let one p = Nx.get [ 0 ] (values (Nx.reshape [| 1; -1 |] p)) in
  let xr = project (Nx.add c (Nx.sub c worst)) in
  let fr = one xr in
  let expand = Nx.less fr fbest in
  let accept = Nx.logical_and (Nx.logical_not expand) (Nx.less fr fsecond) in
  let outside =
    Nx.logical_and
      (Nx.logical_not (Nx.logical_or expand accept))
      (Nx.less fr fworst)
  in
  let second =
    project
    @@ Nx.where expand
         (Nx.add c (Nx.mul_s (Nx.sub xr c) expansion))
         (Nx.where outside
            (Nx.add c (Nx.mul_s (Nx.sub xr c) contraction))
            (Nx.add c (Nx.mul_s (Nx.sub worst c) contraction)))
  in
  let f2, _ =
    Rune.iterate
      Nx.Ptree.(pair tensor tensor)
      ~max:1
      ~until:(fun (_, settled) -> settled)
      (fun _ -> (one second, Nx.scalar_at (Nx.beside second) Nx.bool true))
      (fr, accept)
  in
  let take_second =
    Nx.logical_and (Nx.logical_not accept)
      (Nx.where expand (Nx.less f2 fr)
         (Nx.where outside (Nx.less_equal f2 fr) (Nx.less f2 fworst)))
  in
  let shrink =
    Nx.logical_and
      (Nx.logical_not (Nx.logical_or accept expand))
      (Nx.logical_not take_second)
  in
  let point = Nx.where take_second second xr
  and fpoint = Nx.where take_second f2 fr in
  let last =
    Nx.equal
      (Nx.arange_at (Nx.beside v) Nx.int32 0 (n + 1) 1)
      (Nx.scalar_at (Nx.beside v) Nx.int32 (Int32.of_int n))
  in
  let replaced =
    ( Nx.where
        (Nx.reshape [| n + 1; 1 |] last)
        (Nx.broadcast_to (Nx.shape v) point)
        v,
      Nx.where last (Nx.broadcast_to (Nx.shape fv) fpoint) fv )
  in
  let (v, fv), _ =
    Rune.iterate
      Nx.Ptree.(pair (pair tensor tensor) tensor)
      ~max:1
      ~until:(fun (_, settled) -> settled)
      (fun _ ->
        let shrunk =
          project (Nx.add best (Nx.mul_s (Nx.sub v best) shrinkage))
        in
        ((shrunk, values shrunk), Nx.scalar_at (Nx.beside shrunk) Nx.bool true))
      (replaced, Nx.logical_not shrink)
  in
  let evaluations =
    Nx.add_s
      (Nx.add
         (Nx.cast Nx.int32 (Nx.logical_not accept))
         (Nx.mul_s (Nx.cast Nx.int32 shrink) (Int32.of_int (n + 1))))
      1l
  in
  ((v, fv), evaluations)

(* The best vertex and the simplex's diameter per component around it. *)
let spread (v, fv) =
  let best = Nx.take ~axis:0 (Nx.reshape [| 1 |] (Nx.argmin fv)) v in
  (Nx.reshape [| -1 |] best, Nx.max ~axes:[ 0 ] (Nx.abs (Nx.sub v best)))

let simplex_solve fn x ?lo ?hi ~tol ~budget f start =
  let (Simplex p) = simplex_problem fn x f start in
  let n = p.size in
  (* Under a box the simplex's vertices are clipped into it. *)
  let box = box_of p.ravel p.start ?lo ?hi () in
  let project = match box with None -> Fun.id | Some b -> project b in
  let v0 = project (initial (project p.start)) in
  let fv0 = p.values v0 in
  let st0 =
    settle
      (Nx.scalar_at (Nx.beside p.start) Nx.int32 running)
      (Nx.logical_not (Nx.isfinite (Nx.get [ 0 ] fv0)))
      Not_finite
  in
  let st0 = emptied box st0 in
  let step ((v, fv), (st, ((_, evaluations), trips))) =
    let (v, fv), spent = reflect ~project p.values n (v, fv) in
    let evaluations = Nx.add evaluations spent in
    let best, diameter = spread (v, fv) in
    let met = Search.accepted tol ~e:diameter ~y:best in
    (* The restart test, evaluated only once the diameter has met [tol]: the
       probes [best ± σ eᵢ], clipped into the box. The [2n] directions [±eᵢ]
       span positively the directions a box admits at any point (Lewis and
       Torczon, 1999, §3.1 and Proposition 5.2), so where no probe descends the
       best vertex is near a minimum in the box. [+σ eᵢ] alone misses descent
       along [−eᵢ], as back into the box from a bound the simplex collapsed
       onto, where [+σ eᵢ] clips to the best vertex itself. [σ] is twice the
       larger of the diameter's components and the tolerance's scale: the scale
       keeps the probes moving off a simplex that clipping collapsed, and the
       factor keeps a restarted simplex from meeting [tol] at once, so the
       search moves from it before the next test instead of creeping by one
       test's step. Where both are 0, as a relative tolerance's scale is at 0
       under a collapsed simplex, [σ] is the first simplex's largest step
       there, since every probe at [σ = 0] is the best vertex. *)
    let restart_test (st, (v, fv)) =
      let sigma =
        Nx.mul_s (Nx.maximum (Nx.max diameter) (Nx.max (Tol.scale tol best))) 2.
      in
      let sigma =
        Nx.where (Nx.equal_s sigma 0.)
          (Nx.max (Nx.abs (first_steps best)))
          sigma
      in
      let best_row = Nx.reshape [| 1; -1 |] best in
      let steps = Nx.mul (Nx.eye_at (Nx.beside sigma) p.dtype n) sigma in
      let probes =
        project
          (Nx.concatenate ~axis:0
             [ Nx.add best_row steps; Nx.sub best_row steps ])
      in
      let fbest = Nx.min fv in
      let fprobes = p.values probes in
      (* A probe lower than the best by [10⁻⁴] of the decrease the probes
         predict over [σ], the norm of each pair's lower difference from the
         best, restarts the search from a simplex oriented along descent, as
         Kelley's (1999) restart orients it: each edge from the best vertex is
         the lower probe of its pair, the one along [−eᵢ] only when strictly
         lower, or the one that moved where the box clipped the other to the
         best vertex, so the simplex spans every coordinate the box leaves room
         in. Otherwise the lane converges. *)
      let forward x = Nx.slice [ Nx.R (0, n) ] x
      and backward x = Nx.slice [ Nx.R (n, 2 * n) ] x in
      let moved x = Nx.any ~axes:[ 1 ] (Nx.not_equal x best_row) in
      let back =
        Nx.logical_or
          (Nx.logical_not (moved (forward probes)))
          (Nx.logical_and
             (moved (backward probes))
             (Nx.less (backward fprobes) (forward fprobes)))
      in
      let edges =
        Nx.where (Nx.reshape [| n; 1 |] back) (backward probes) (forward probes)
      and fedges = Nx.where back (backward fprobes) (forward fprobes) in
      (* A probe outside f's domain, whose value counts as [+∞], differs from
         the best by 0, as a probe the box clipped onto the best vertex does: at
         [+∞] it would make the norm [+∞] and the margin unmeetable, and beside
         a probe uphill it would let that probe's rise loosen the margin along
         every other axis. The norm is taken over the largest difference, so one
         past the square root of the floats' range does not square to [+∞]
         either. *)
      let difference fx =
        Nx.where (Nx.isfinite fx) (Nx.sub fx fbest) (Nx.zeros_like fx)
      in
      let decrease =
        Nx.minimum
          (difference (backward fprobes))
          (difference (forward fprobes))
      in
      let largest = Nx.max (Nx.abs decrease) in
      let unit =
        Nx.where (Nx.equal_s largest 0.) (Nx.ones_like largest) largest
      in
      let predicted =
        Nx.mul largest
          (Nx.sqrt
             (Nx.reshape [||]
                (Num.sum_rows
                   (Nx.reshape [| 1; -1 |] (Nx.square (Nx.div decrease unit))))))
      in
      let lower = Nx.less (Nx.min decrease) (Nx.mul_s predicted (-1e-4)) in
      ( settle st (Nx.logical_not lower) Converged,
        ( Nx.where lower (Nx.concatenate ~axis:0 [ best_row; edges ]) v,
          Nx.where lower
            (Nx.concatenate ~axis:0 [ Nx.reshape [| 1 |] fbest; fedges ])
            fv ) )
    in
    (* The restart test, run only where the simplex met [tol]: elsewhere it
       changes nothing, and its [2n] values of [f] are a step's costliest
       work. *)
    let st, (v, fv) =
      Rune.cond
        Nx.Ptree.(pair tensor (pair tensor tensor))
        met
        (fun () -> restart_test (st, (v, fv)))
        (fun () -> (st, (v, fv)))
    in
    let evaluations =
      Nx.add evaluations
        (Nx.mul_s (Nx.cast Nx.int32 met) (Int32.of_int (2 * n)))
    in
    let trips = Nx.add_s trips 1l in
    (* [budget] trips, as every method counts its iterations. *)
    let st =
      settle st (Nx.greater_equal_s trips (Int32.of_int budget)) Budget_spent
    in
    ((v, fv), (st, ((diameter, evaluations), trips)))
  in
  let int32 v = Nx.scalar_at (Nx.beside p.start) Nx.int32 v in
  let (v, fv), (st, ((e, evaluations), trips)) =
    if n = 0 then
      ( (v0, fv0),
        ( int32 (Solution.code Converged),
          ((Nx.zeros_at (Nx.beside p.start) p.dtype [| 0 |], int32 1l), int32 0l)
        ) )
    else
      Rune.iterate
        Nx.Ptree.(
          pair (pair tensor tensor)
            (pair tensor (pair (pair tensor tensor) tensor)))
        ~max:budget
        ~until:(fun (_, (st, _)) -> Nx.logical_not (searching st))
        step
        ( (v0, fv0),
          ( st0,
            ( ( Nx.full_at (Nx.beside p.start) p.dtype [| n |] Float.infinity,
                int32 (Int32.of_int (n + 1)) ),
              int32 0l ) ) )
  in
  let best, _ = spread (v, fv) in
  (* A simplex of no unknowns has a diameter of 0, a maximum of no term. *)
  let diameter =
    if n = 0 then Nx.scalar_at (Nx.beside p.start) p.dtype 0. else Nx.max e
  in
  let fix (st : Solution.status) _ =
    match st with
    | Budget_spent -> "Raise the budget, or loosen tol."
    | Not_finite -> "f is not finite at the start."
    | Stalled -> empty_box
    | Converged | Not_bracketed -> ""
  in
  Solution.v ~fn
    ~settings:
      (Format.asprintf "method nelder_mead, tol %a, budget %d" Tol.pp tol budget)
    ~spent:{ used = trips; unit = "trips"; budget }
    ~fix ~value:(p.unravel best) ~error:(p.unravel e) ~status:st ~evaluations
    ~facts:[ Fact ("value", Nx.min fv); Fact ("diameter", diameter) ]
    ()

(* The best vertex after each of the first [steps] trips, the start first. *)
let simplex_path fn x ~steps f start =
  let (Simplex p) = simplex_problem fn x f start in
  let n = p.size in
  let v0 = initial p.start in
  let trip (v, fv) _ =
    let next = if n = 0 then (v, fv) else fst (reflect p.values n (v, fv)) in
    (next, fst (spread next))
  in
  let first = Nx.reshape [| 1; -1 |] p.start in
  if steps = 1 then rows x start first
  else
    let _, xs =
      Rune.scan
        Nx.Ptree.(pair tensor tensor)
        Nx.Ptree.tensor Nx.Ptree.tensor trip
        ~init:(v0, p.values v0)
        (Nx.arange_at (Nx.beside p.start) Nx.int32 0 (steps - 1) 1)
    in
    rows x start (Nx.concatenate ~axis:0 [ first; xs ])

(* A side of the box has the start's skeleton and, in each float tensor, its
   shape: the search ravels both alike, so another shape would bound other
   coordinates, or one bound would broadcast over several. *)
let check_side fn x start name side =
  let _, skeleton = Nx.Ptree.flatten x side
  and _, skeleton0 = Nx.Ptree.flatten x start in
  Option.iter
    (fun m -> invalid_arg (fn ^ ": " ^ m))
    (Nx.Ptree.Skeleton.diff ~this:("in " ^ name) skeleton ~that:"in the start"
       skeleton0);
  let shapes v =
    Nx.Ptree.fold x
      (fun path a acc -> (path, Linear.is_float (Nx.P a), Nx.shape a) :: acc)
      v []
    |> List.rev
  in
  List.iter2
    (fun (path, float, shape0) (_, _, shape) ->
      if float && shape <> shape0 then
        invalid_arg
          (Printf.sprintf "%s: %s: shape %s in %s, %s in the start" fn
             (match Nx.Ptree.Path.to_string path with
             | "" -> "the root"
             | p -> p)
             (Num.shape shape) name (Num.shape shape0)))
    (shapes start) (shapes side)

let solve (type x f d) (x : (x, d) Nx.Ptree.t) (m : (x, f, d) t) ?lo ?hi ~tol
    ~budget (f : f) (start : x) : (x, d) Solution.t =
  let fn = "Jera.Minimize.solve" in
  if budget < 1 then
    invalid_arg (Printf.sprintf "%s: budget = %d is below 1" fn budget);
  Option.iter (check_side fn x start "lo") lo;
  Option.iter (check_side fn x start "hi") hi;
  match m with
  | Gradient (kind, linear) ->
      gradient_solve fn x m kind linear ?lo ?hi ~tol ~budget f start
  | Levenberg_marquardt (r, linear) ->
      lm_solve fn x r linear ?lo ?hi ~tol ~budget f start
  | Nelder_mead -> simplex_solve fn x ?lo ?hi ~tol ~budget f start

let iterates (type x f d) (x : (x, d) Nx.Ptree.t) (m : (x, f, d) t) ~steps
    (f : f) (start : x) : x =
  let fn = "Jera.Minimize.iterates" in
  if steps < 1 then
    invalid_arg (Printf.sprintf "%s: steps = %d is below 1" fn steps);
  match m with
  | Gradient (kind, linear) ->
      let (Problem p) = problem fn x kind linear f start in
      rows x start (path ~steps p.meth p.start)
  | Levenberg_marquardt (r, linear) -> lm_path fn x r linear ~steps f start
  | Nelder_mead -> simplex_path fn x ~steps f start
