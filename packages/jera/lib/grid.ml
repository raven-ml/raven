(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Coefficients of shape [[P_1; …; P_d; D_1; …; D_d] @ value], D_k the series'
   lengths. Construction works in the interleaved layout [[P_1; D_1; …; P_d;
   D_d] @ value], one axis at a time. *)
type ('b, 'd) t = {
  breaks : (float, 'b, 'd) Nx.t list;
  coefficients : (float, 'b, 'd) Nx.t;
}

let fail fn fmt = Printf.ksprintf (fun m -> invalid_arg (fn ^ ": " ^ m)) fmt
let dims g = List.length g.breaks

(* The permutation that moves the axes [src] of a tensor of [n] axes to the
   front, in order. *)
let front src n =
  src @ List.filter (fun a -> not (List.mem a src)) (List.init n Fun.id)

let to_front src c = Nx.transpose ~axes:(front src (Nx.ndim c)) c

let of_front src c =
  let perm = front src (Nx.ndim c) in
  let inverse = Array.make (Nx.ndim c) 0 in
  List.iteri (fun i a -> inverse.(a) <- i) perm;
  Nx.transpose ~axes:(Array.to_list inverse) c

(* Each fit brings its samples to the front and returns [P; D] there. Put the
   pair back where the samples were. After the last fit the even axes are the
   piece indices, in order. *)
let build breaks fit values =
  let c = ref values in
  List.iteri
    (fun k knots ->
      let i = 2 * k in
      c := of_front [ i; i + 1 ] (fit i knots !c))
    breaks;
  let pieces = List.init (List.length breaks) (fun k -> 2 * k) in
  { breaks; coefficients = to_front pieces !c }

let check_axes fn axes values =
  if axes = [] then fail fn "no axis";
  let d = List.length axes in
  if Nx.ndim values < d then
    fail fn "values of shape %s for %d axes" (Num.shape (Nx.shape values)) d;
  List.iteri
    (fun k x ->
      if Nx.ndim x <> 1 || Nx.dim 0 x < 2 then
        fail fn "axis %d must be 1-D with at least two knots, got shape %s" k
          (Num.shape (Nx.shape x));
      if Nx.dim k values <> Nx.dim 0 x then
        fail fn "axis %d has %d knots and the values %d" k (Nx.dim 0 x)
          (Nx.dim k values);
      Num.check_increasing fn (Printf.sprintf "the knots of axis %d" k) x)
    axes

let interpolant fn spline ~axes values =
  check_axes fn axes values;
  build axes (fun i knots c -> spline knots (Nx.moveaxis i 0 c)) values

let linear ~axes values =
  interpolant "Jera.Grid.linear" Spline.linear ~axes values

let cubic ends ~axes values =
  let ends = (ends :> _ Spline.ends) in
  interpolant "Jera.Grid.cubic" (Spline.cubic ends) ~axes values

let chebyshev ~degree ~pieces f ~lo ~hi =
  let fn = "Jera.Grid.chebyshev" in
  if degree < 0 then fail fn "degree = %d is negative" degree;
  if pieces < 1 then fail fn "pieces = %d is not positive" pieces;
  if Nx.ndim lo <> 1 || Nx.shape lo <> Nx.shape hi || Nx.dim 0 lo < 1 then
    fail fn "lo and hi must have one shape [d], got %s and %s"
      (Num.shape (Nx.shape lo))
      (Num.shape (Nx.shape hi));
  let d = Nx.dim 0 lo and m = degree + 1 in
  let axis = Cheb.uniform ~degree ~pieces ~like:lo in
  let breaks, nodes =
    List.split (List.init d (fun k -> axis (Nx.get [ k ] lo) (Nx.get [ k ] hi)))
  in
  (* Axis k's coordinates, of shape [[P; m]], broadcast at axes 2k and 2k + 1 of
     the interleaved grid [[P; m; …; P; m]]. *)
  let grid = Array.concat (List.init d (fun _ -> [| pieces; m |])) in
  let coordinate k x =
    let shape =
      Array.init (2 * d) (fun a ->
          if a = 2 * k then pieces else if a = (2 * k) + 1 then m else 1)
    in
    Nx.broadcast_to grid (Nx.reshape shape x)
  in
  let points = Nx.stack ~axis:(-1) (List.mapi coordinate nodes) in
  let values = f points in
  let shape = Nx.shape values in
  let rank = Array.length shape in
  if rank < 2 * d || Array.sub shape 0 (2 * d) <> grid then
    fail fn "the function returned shape %s for points of shape %s"
      (Num.shape shape)
      (Num.shape (Nx.shape points));
  build breaks (fun i _ c -> Cheb.fit (to_front [ i; i + 1 ] c)) values

(* Evaluation *)

let eval g x =
  let fn = "Jera.Grid.eval" in
  let d = dims g in
  let shape = Nx.shape x in
  let rank = Array.length shape in
  if rank = 0 || shape.(rank - 1) <> d then
    fail fn "points of shape %s for a grid of %d axes" (Num.shape shape) d;
  let q = Array.sub shape 0 (rank - 1) in
  let flat = Nx.reshape [| -1; d |] x in
  let located =
    List.mapi
      (fun k b ->
        Cheb.locate fn Cheb.Bounded b (Nx.slice [ Nx.A; Nx.I k ] flat))
      g.breaks
  in
  (* The first axis already gives its piece index. Append each remaining index
     in C order to gather the series for a point in one read. *)
  let index =
    List.fold_left2
      (fun acc b (i, _) ->
        Nx.add (Nx.mul_s acc (Int64.of_int (Nx.dim 0 b - 1))) i)
      (fst (List.hd located))
      (List.tl g.breaks) (List.tl located)
  in
  let c = Nx.flatten ~end_dim:(d - 1) g.coefficients in
  let y =
    List.fold_left
      (fun y (_, u) -> Cheb.clenshaw u y)
      (Nx.take ~axis:0 index c) located
  in
  (* A NaN coordinate is NaN whatever the degrees. *)
  let nan = Nx.any ~axes:[ 1 ] (Nx.isnan flat) in
  let value = Array.sub (Nx.shape y) 1 (Nx.ndim y - 1) in
  let mask =
    Nx.reshape (Array.append [| -1 |] (Array.make (Array.length value) 1)) nan
  in
  let y = Nx.where mask (Nx.full_like y Float.nan) y in
  Nx.reshape (Array.append q value) y

(* Calculus *)

let along fn op ~axis g =
  let d = dims g in
  if axis < 0 || axis >= d then fail fn "axis = %d is not in [0, %d)" axis d;
  let b = List.nth g.breaks axis in
  let p = Nx.dim 0 b - 1 in
  let widths =
    Nx.sub (Nx.slice [ Nx.R (1, p + 1) ] b) (Nx.slice [ Nx.R (0, p) ] b)
  in
  let axes = [ axis; d + axis ] in
  {
    g with
    coefficients = of_front axes (op widths (to_front axes g.coefficients));
  }

let derivative ~axis g = along "Jera.Grid.derivative" Cheb.derivative ~axis g
let integral ~axis g = along "Jera.Grid.integral" Cheb.integral ~axis g

(* Access *)

let walk c g =
  let open Nx.Ptree.Walk in
  let breaks = field c "breaks" (list tensor) g.breaks in
  let coefficients = field c "coefficients" tensor g.coefficients in
  { breaks; coefficients }
