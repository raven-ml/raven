(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Tolk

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
  String.trim
    (Printf.sprintf "on %s, %s%s%s" (Rig.name d) target.arch compiler linux)

(* What a test printed last is shown where it fails, and all of it is in the
   runner's logs ([-o]). *)
let on d prg buffers =
  let listing = Selection_kernels.listing prg in
  print_endline listing;
  print_endline (about d);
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

(* Buffers of a seed

   A test draws a seed, and makes its buffers from it. Drawn themselves, arrays
   of thousands of elements would be made smaller for longer than a test runs
   before a wrong value was told. *)

(* Few elements are special, and the products of the others are finite in 16
   bits too, so that most sums of many hold no NaN, which would hide a wrong
   term. *)
let filled seed (slot, dt, n) =
  let st = Random.State.make [| seed; slot |] in
  let any () = Dtype.of_bits dt (Bigint.of_int64 (Random.State.bits64 st)) in
  let among values =
    List.nth values (Random.State.int st (List.length values))
  in
  let edge () =
    if Dtype.is_float dt then
      Dtype.truncate dt
        (`Float (among Float.[ 0.; -0.; infinity; neg_infinity; nan ]))
    else
      let top = Bigint.shift_left Bigint.one ((8 * Dtype.itemsize dt) - 1) in
      Dtype.of_bits dt (among Bigint.[ zero; one; minus_one; top; pred top ])
  in
  let value _ =
    match Random.State.int st 64 with
    | 0 -> edge ()
    | 1 -> any ()
    | _ when Dtype.is_float dt ->
        let bound = among [ 100.; 2.; 1e-3 ] in
        Dtype.truncate dt
          (`Float (Random.State.float st (2. *. bound) -. bound))
    | _ -> any ()
  in
  (slot, Array.init n value)

(* The most elements shown of a buffer. *)
let shown = 4

let differences ~given want got =
  let text v = Format.asprintf "%a" (Testable.pp Dtypes.value) v in
  let compared (slot, want) (_, got) =
    let unlike i = not (Testable.equal Dtypes.value want.(i) got.(i)) in
    let at = List.filter unlike (List.init (Array.length want) Fun.id) in
    let element i =
      Printf.sprintf "[%d] is %s for %s" i (text got.(i)) (text want.(i))
    in
    if at = [] then None
    else
      Some
        (Printf.sprintf "slot %d, %d of %d elements differ: %s" slot
           (List.length at) (Array.length want)
           (String.concat ", " (List.map element (List.take shown at))))
  in
  let start (slot, values) =
    let first = List.take shown (Array.to_list values) in
    Printf.sprintf "slot %d was given %d elements: %s, ..." slot
      (Array.length values)
      (String.concat ", " (List.map text first))
  in
  match List.filter_map Fun.id (List.map2 compared want got) with
  | [] -> []
  | wrong -> wrong @ List.map start given

let agrees ?(under = []) kind (k : Selection_kernels.kernel) =
  let programs =
    lazy
      (let d = Gpus.gpu kind in
       let program r =
         Setting.context under (fun () -> Selection_kernels.compile r k.sink)
       in
       (d, program (instructions kind d), program (Tolk_engine.renderer d)))
  in
  prop k.name ~count:5 (Gen.int_range 0 0xffff) (fun seed ->
      let d, own, vendor = Lazy.force programs in
      let given = List.map (filled seed) k.sizes in
      let want = on d vendor given in
      equal (list string) [] (differences ~given want (on d own given)))
