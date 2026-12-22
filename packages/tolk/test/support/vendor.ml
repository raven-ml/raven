(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Tolk

let agrees kind (k : Selection_kernels.kernel) =
  let own = if kind = "AMD" then "AMD" else "NVIDIA" in
  let programs =
    lazy
      (let d = Gpus.gpu kind in
       let target = { (Tolk_engine.target d) with renderer = own } in
       let program r = Selection_kernels.compile r k.sink in
       (d, program (Device.renderer target), program (Tolk_engine.renderer d)))
  in
  let rec all = function
    | [] -> Gen.constant []
    | (slot, dt, n) :: rest ->
        let a = Gen.array ~size:(Gen.constant n) (Dtypes.value_of dt) in
        Gen.map (fun (a, rest) -> (slot, a) :: rest) (Gen.pair a (all rest))
  in
  let contents = list (pair int (array Dtypes.value)) in
  let buffers = Gen.with_pp (Testable.pp contents) (all k.sizes) in
  prop k.name ~count:5 buffers (fun buffers ->
      let d, own, vendor = Lazy.force programs in
      equal contents (Run.on d vendor buffers) (Run.on d own buffers))
