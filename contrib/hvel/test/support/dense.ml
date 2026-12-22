(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module A = Hvel.Algebra

type matrix = (float, Nx.float64_elt, Nx.host) Nx.t

let f64 = Nx.float64
let mat rows = Nx.create f64 [| 2; 2 |] (Array.of_list rows)
let one = mat [ 1.; 0.; 0.; 1. ]
let flip = mat [ 1.; 0.; 0.; -1. ]
let plus = mat [ 0.; 1.; 1.; 0. ]
let minus = mat [ 0.; 1.; -1.; 0. ]

(* [m] at site [i] of [n], after a [flip] at each site before it. Two of these
   at different sites anticommute, and each has the square of its [m]. *)
let site n i m =
  let factor j = if j < i then flip else if j = i then m else one in
  List.fold_left Nx.kron (Nx.ones f64 [| 1; 1 |]) (List.init n factor)

(* The matrix of each of [gs]. With [p² = 1] and [q² = -1], [p + q] and [(q - p)
   / 2] have square 0 and inner product -1. *)
let vector gs =
  let n = List.length gs in
  let index g = Option.get (List.find_index (( = ) g) gs) in
  let null c d =
    let p = site n (index A.Infinity) plus in
    let q = site n (index A.Origin) minus in
    Nx.add (Nx.mul_s p c) (Nx.mul_s q d)
  in
  function
  | A.E i as g -> site n (index g) (if i > 0 then plus else minus)
  | A.Infinity -> null 1. 1.
  | A.Origin -> null (-0.5) 0.5

(* [outer gs us b] is the outer product of the vectors [us] and [b], of grade
   [k]: [u ∧ b = (u b + (-1)ᵏ b u) / 2]. *)
let outer gs us (k, b) =
  let wedge u (k, b) =
    let u = vector gs u in
    let bu = Nx.matmul b u in
    let sum = (if k mod 2 = 0 then Nx.add else Nx.sub) (Nx.matmul u b) bu in
    (k + 1, Nx.mul_s sum 0.5)
  in
  snd (List.fold_right wedge us (k, b))

let blade gs b = outer gs b (0, Nx.eye f64 (1 lsl List.length gs))

(* The matrix of the element whose coefficients on [basis] are [x]'s last
   axis. *)
let of_numbers gs basis x =
  let n = 1 lsl List.length gs in
  let blades = Nx.stack (List.map (blade gs) basis) in
  let flat = Nx.reshape [| List.length basis; n * n |] blades in
  let batch = Array.sub (Nx.shape x) 0 (Nx.ndim x - 1) in
  Nx.reshape (Array.append batch [| n; n |]) (Nx.matmul x flat)

let to_numbers gs basis m =
  let n = 1 lsl List.length gs in
  let all = A.blades gs in
  let place b = Option.get (List.find_index (( = ) b) all) in
  let flat = Nx.reshape [| n; n * n |] (Nx.stack (List.map (blade gs) all)) in
  let batch = Array.sub (Nx.shape m) 0 (Nx.ndim m - 2) in
  let rows = Nx.reshape [| -1; n * n |] m in
  (* [x flat = rows], whose rows are independent. *)
  let square = Nx.matmul flat (Nx.matrix_transpose flat) in
  let right = Nx.matmul flat (Nx.matrix_transpose rows) in
  let x = Nx.matrix_transpose (Nx.solve square right) in
  let sorted b = List.filter (fun g -> List.mem g b) gs in
  let sign b =
    (* The sign of the permutation that sorts [b]. *)
    let rec swaps = function
      | [] -> 0
      | g :: rest ->
          let index g = Option.get (List.find_index (( = ) g) gs) in
          let after = List.filter (fun h -> index h < index g) rest in
          List.length after + swaps rest
    in
    if swaps b mod 2 = 0 then 1. else -1.
  in
  let column b =
    Nx.mul_s (Nx.get [ place (sorted b) ] (Nx.matrix_transpose x)) (sign b)
  in
  let y = Nx.stack ~axis:(-1) (List.map column basis) in
  Nx.reshape (Array.append batch [| List.length basis |]) y
