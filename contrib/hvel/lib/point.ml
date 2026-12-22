(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The part [|x|² / 2 Infinity] of a point is left out. A motion takes it to a
   multiple of [Infinity], and the coordinates are on other blades. *)
let moved m x =
  let open Algebra in
  let ends = [ [ Infinity ]; [ Origin ] ] in
  Kind.(write point) (without ends (sandwich m (x + blade [ Origin ])))

let move m p =
  let m, p = Kind.(two "Point.move" motion m point p) in
  moved Kind.(read motion m) Kind.(read point p)

let distance p q =
  let p, q = Kind.(two "Point.distance" point p point q) in
  Numbers.norm (Nx.sub p q)
