(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module D = Nx_array.Dtype

let strf = Printf.sprintf
let dname (D.Any d) = D.name d

let monoid_name : Nx_kernel.monoid -> string = function
  | Sum -> "sum"
  | Prod -> "prod"
  | Max -> "max"
  | Min -> "min"

let ints sep xs = String.concat sep (List.map string_of_int xs)
let dims shape = ints "x" (Array.to_list shape)
let layout_name = function `K -> "k" | `Free -> "f"

let contract dt ~acc ~out ~batch ~m ~n ~k ~la ~lb =
  strf "contract %s %s %s %d %d %d %d %s%s" (dname dt) (dname acc) (dname out)
    batch m n k (layout_name la) (layout_name lb)

let reduce dt monoid shape ~axes =
  strf "reduce %s %s %s %s" (dname dt) (monoid_name monoid) (dims shape)
    (ints "," axes)

let scan dt monoid shape ~axis =
  strf "scan %s %s %s %d" (dname dt) (monoid_name monoid) (dims shape) axis

let loop op dt shape = strf "loop %s %s %s" op (dname dt) (dims shape)

let sort dt shape ~axis ~descending ~k ~range =
  strf "sort %s %s %d %b %d %d" (dname dt) (dims shape) axis descending
    (Option.value k ~default:(-1))
    (Option.value range ~default:0)

let unique ~n ~w ~range =
  strf "unique %d %d %d" n w (Option.value range ~default:0)

let move op dt = strf "move %s %s" op (dname dt)

let fft kind dt shape ~axes =
  strf "fft %s %s %s %s" kind (dname dt) (dims shape) (ints "," axes)

let matrix routine dt shape ~mode =
  strf "matrix %s %s %s %s" routine (dname dt) (dims shape) mode

let attention dt ~b ~hq ~hk ~tq ~tk ~d ~mask =
  strf "attention %s %d %d %d %d %d %d %s" (dname dt) b hq hk tq tk d mask
