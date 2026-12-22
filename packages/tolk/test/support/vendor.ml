(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Tolk

(* The GPU [d], what compiles its vendor's code, and the kernel driver's
   Linux. *)
let about d =
  let target = Tolk_engine.target d in
  let compiler =
    match Compiler_amd.comgr_version () with
    | Some (major, minor) when target.device = "AMD" ->
        Printf.sprintf ", comgr %d.%d" major minor
    | _ -> ""
  in
  let release = "/proc/sys/kernel/osrelease" in
  let linux =
    if Sys.file_exists release then
      ", Linux " ^ In_channel.with_open_text release In_channel.input_all
    else ""
  in
  Printf.sprintf "on %s, %s%s%s" (Rig.name d) target.arch compiler linux

(* What a test printed last is shown where it fails, and all of it is in the
   runner's logs ([-o]). *)
let on d prg buffers =
  let listing = Selection_kernels.listing prg in
  print_endline listing;
  print_endline (String.trim (about d));
  On_card.run ~listing (fun () -> Run.on d prg buffers)

(* The renderer that writes the instructions of the GPU [d] of [kind]. *)
let instructions kind d =
  let renderer = if kind = "AMD" then "AMD" else "NVIDIA" in
  Checked.renderer (Device.renderer { (Tolk_engine.target d) with renderer })

let machine kind ~widths ~threads =
  let renderer = lazy (instructions kind (Gpus.without_compiler kind)) in
  {
    Selection_suite.renderer = (fun () -> Lazy.force renderer);
    run = (fun prg buffers -> on (Gpus.without_compiler kind) prg buffers);
    widths;
    threads;
  }

let agrees kind (k : Selection_kernels.kernel) =
  let programs =
    lazy
      (let d = Gpus.gpu kind in
       let program r = Selection_kernels.compile r k.sink in
       (d, program (instructions kind d), program (Tolk_engine.renderer d)))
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
      let want = on d vendor buffers in
      equal contents want (on d own buffers))
