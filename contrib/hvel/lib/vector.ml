(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let move m v =
  let m, v = Kind.(two "Vector.move" motion m vector v) in
  let rotation = Kind.(read quaternion (Numbers.part 0 4 m)) in
  Kind.(write vector (Algebra.sandwich rotation (read vector v)))

let length v = Numbers.norm Kind.(one "Vector.length" vector v)
