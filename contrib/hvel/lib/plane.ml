(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let read p = Kind.read Kind.plane p
let normal_part p = Numbers.part 0 3 p

(* Building *)

let across normal p =
  let n = Numbers.unit normal in
  let k = Algebra.of_number (Nx.vecdot n p) in
  let n = Kind.(read vector n) in
  Kind.write Kind.plane Algebra.(n + (k * blade [ Infinity ]))

let make ~point:p ~normal =
  let p, normal = Kind.(two "Plane.make" point p vector normal) in
  across normal p

let through p q r =
  let p, q, r = Kind.(three "Plane.through" point p point q point r) in
  across (Nx.cross (Nx.sub q p) (Nx.sub r p)) p

let move m p = Kind.move "Plane.move" Kind.plane m p
let normalize p = Kind.normalize "Plane.normalize" Kind.plane p

(* Reading *)

let normal p = normal_part Kind.(one "Plane.normal" plane p)

let signed_distance p x =
  let p, x = Kind.(two "Plane.signed_distance" plane p point x) in
  Nx.sub (Nx.vecdot (normal_part p) x) (Numbers.item 3 p)

(* Meetings *)

let meet p q =
  let p, q = Kind.(two "Plane.meet" plane p plane q) in
  let sine2 = Numbers.square (Nx.cross (normal_part p) (normal_part q)) in
  let parallel = Nx.less_equal_s sine2 (Numbers.least_sine sine2 ** 2.) in
  let hit = Nx.logical_not parallel in
  let line = Algebra.wedge (read p) (read q) in
  (* Where they miss, the z axis. *)
  let line = Algebra.(where hit line (blade [ E 1; E 2 ])) in
  (~line:(Conversions.to_line line), ~hit)

(* The element of [p] as a sphere is the opposite of its own. *)
let meet_sphere p s =
  let p, s = Kind.(two "Plane.meet_sphere" plane p sphere s) in
  Sphere.meet s (Sphere.of_plane p)
