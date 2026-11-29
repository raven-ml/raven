(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let area = function Shape.Square -> 1. | Circle -> Float.pi /. 4.
let first = Shape.Square
let unit = { Shape.side = 1. }
let secret Hidden.Token = 0
let token = Hidden.Token

exception Bad of Shape.t

type Shape.ext += Triangle
