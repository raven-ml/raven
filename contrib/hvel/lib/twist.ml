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

let move m v = Kind.move "Twist.move" Kind.twist m v
