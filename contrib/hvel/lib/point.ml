(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let move m p =
  let m, p = Kind.two "Point.move" (Kind.motion, m) (Kind.point, p) in
  Kind.(carried (read motion m) (read point p))

let distance p q =
  let p, q = Kind.two "Point.distance" (Kind.point, p) (Kind.point, q) in
  Vector.norm (Nx.sub p q)
