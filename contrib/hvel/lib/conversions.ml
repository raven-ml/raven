(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Bases *)

let vector_basis = Kind.blades Kind.vector
let line_basis = Kind.blades Kind.line
let plane_basis = Kind.blades Kind.plane
let sphere_basis = Kind.blades Kind.sphere
let circle_basis = Kind.blades Kind.circle
let motion_basis = Kind.blades Kind.motion

(* To elements *)

let of_kind f kind x = Kind.read kind (Kind.one f kind x)
let of_motion m = of_kind "Algebra.of_motion" Kind.motion m
let of_line l = of_kind "Algebra.of_line" Kind.line l
let of_plane p = of_kind "Algebra.of_plane" Kind.plane p
let of_sphere s = of_kind "Algebra.of_sphere" Kind.sphere s
let of_circle c = of_kind "Algebra.of_circle" Kind.circle c

let of_point p =
  let p = Kind.(one "Algebra.of_point" point p) in
  let half_square = Nx.mul_s (Numbers.square p) 0.5 in
  let open Algebra in
  Kind.(read point p)
  + (of_number half_square * blade [ Infinity ])
  + blade [ Origin ]

(* To tensors *)

let across n p =
  let k = Algebra.of_number (Nx.vecdot n p) in
  Algebra.(Kind.read Kind.vector n + (k * blade [ Infinity ]))

(* [infinity ⌋ (u ∧ v)] is [(infinity · u) v - (infinity · v) u], which is [u]
   for a plane [u] and a sphere [v] of weight 1. *)
let carrier c = Algebra.(grade 1 (blade [ Infinity ] * c))

(* [a] on the blades of [kind], over the length of its part [b]. [write_by]
   raises for the elements that [norm2] does not take, so it comes first. *)
let to_kind f kind b a =
  let x = Kind.write_by f kind a in
  Numbers.scale (Nx.recip (Nx.sqrt (Algebra.norm2 b))) x

let to_motion a = to_kind "Algebra.to_motion" Kind.motion a a
let to_line a = to_kind "Algebra.to_line" Kind.line a a
let to_plane a = to_kind "Algebra.to_plane" Kind.plane a a
let to_circle a = to_kind "Algebra.to_circle" Kind.circle (carrier a) a
let to_sphere a = Kind.write_by "Algebra.to_sphere" Kind.sphere a

let to_point a =
  let position = Algebra.(without [ [ Infinity ]; [ Origin ] ] a) in
  let x = Kind.write_by "Algebra.to_point" Kind.point position in
  Numbers.scale (Nx.recip (Algebra.coefficient [ Origin ] a)) x
