(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let angular_part v = Numbers.part 0 3 v
let linear_part v = Numbers.part 3 6 v

let make ~angular ~linear =
  let angular, linear = Kind.(two "Twist.make" vector angular vector linear) in
  let turn = Kind.(read turn angular) and shift = Kind.(read shift linear) in
  Kind.write Kind.twist Algebra.(turn + shift)

let angular v = angular_part Kind.(one "Twist.angular" twist v)
let linear v = linear_part Kind.(one "Twist.linear" twist v)

let velocity v p =
  let v, p = Kind.(two "Twist.velocity" twist v point p) in
  Nx.add (linear_part v) (Nx.cross (angular_part v) p)

let rate_vector v u =
  let v, u = Kind.(two "Twist.rate_vector" twist v vector u) in
  Nx.cross (angular_part v) u

let rate_sphere v s =
  let v, s = Kind.(two "Twist.rate_sphere" twist v sphere s) in
  Kind.write Kind.sphere
    Algebra.(grade 1 (Kind.read Kind.sphere s * Kind.read Kind.twist v))

let scale_linear v factor = Kind.scale "Twist.scale_linear" Kind.twist v factor
let move m v = Kind.move "Twist.move" Kind.twist m v
