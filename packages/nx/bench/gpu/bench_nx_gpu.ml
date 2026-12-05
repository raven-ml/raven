(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Placing onto this machine's CUDA GPU, each row what a user calls. An
   executable of its own: a process that links the GPU drivers makes every
   full collection longer, and bench/nx's rows run collections. Without a
   CUDA GPU it measures nothing.

   host-to-gpu-16 places sixteen host elements: a placement that waited for
   its copy would add a round trip to the GPU, about 4 us on an RTX 5000 Ada.
   split-axis1-to-gpu-1024 gathers a 1024 x 1024 float32 value split by
   columns over four software devices: each device's window is 1024 rows of the
   destination, one copy of boxes, where a copy per row would add a round trip
   per row. *)

module A = Nx_array
module D = Nx_array.Dtype

(* The GPU and a software device are opened in the measuring worker: a device
   opened before the fork is lost in it. *)
let cuda () =
  let path =
    List.find (fun p -> p.Rig_gpus.kind = "CUDA") (Rig_gpus.paths ())
  in
  match path.gpus () with
  | Ok (g :: _) -> Result.get_ok (g.open_ ())
  | Ok [] -> failwith "no CUDA GPU"
  | Error why -> failwith why

let memory k = Result.get_ok (Rig.software (Printf.sprintf "bench-m%d" k))

let filled s =
  let n = Array.fold_left ( * ) 1 s in
  Nx.Repr.of_array Nx.Host.v
    (A.of_array D.Float32 (Iarray.of_array s) (Array.make n 1.))

(* A value and the placement a row puts it at. *)
type move =
  | Move : 'e Nx.Placement.t * (float, D.float32_elt, 'd) Nx.t -> move

let host_16 () =
  let module G = (val Nx.devices [ cuda () ]) in
  Move (G.on, filled [| 16 |])

let split_columns () =
  let module G = (val Nx.devices [ cuda () ]) in
  let module Four = (val Nx.devices (List.init 4 memory)) in
  Move (G.on, Nx.place (Four.split ~axis:1) (filled [| 1024; 1024 |]))

type value = Value : (float, D.float32_elt, 'd) Nx.t -> value

let place (Move (p, x)) = Value (Nx.place p x)

let rows =
  Thumper.group "place"
    [
      Thumper.bench_with_setup "host-to-gpu-16" ~setup:host_16 place;
      Thumper.bench_with_setup "split-axis1-to-gpu-1024" ~setup:split_columns
        place;
    ]

(* Checks: a passing [Nx.check] of a value on the GPU against its own flags,
   each call one check, of one axis and of two. The GPU's work runs after the
   call returns, so each check is pending: its flags' reduction, a map of the
   first false position's coordinates, a gather of the value along each axis
   of more than one element, and their copies into pinned memory. *)
type checked =
  | Checked :
      (bool, D.bool_elt, 'd) Nx.t * (float, D.float32_elt, 'd) Nx.t
      -> checked

let check_on s () =
  let module G = (val Nx.devices ~kernels:(module Nx_cuda) [ cuda () ]) in
  let n = Array.fold_left ( * ) 1 s in
  let flags =
    Nx.Repr.of_array Nx.Host.v
      (A.of_array D.Bool (Iarray.of_array s) (Array.make n true))
  in
  Checked (Nx.place G.on flags, Nx.place G.on (filled s))

let checked (Checked (ok, x)) =
  Nx.check Nx.Ptree.tensor ok x (fun _ _ ->
      Failure "bench_nx_gpu: a check failed")

let check_rows =
  Thumper.group "check"
    [
      Thumper.bench_with_setup "check-1K-gpu" ~setup:(check_on [| 1024 |])
        checked;
      Thumper.bench_with_setup "check-32x32-gpu" ~setup:(check_on [| 32; 32 |])
        checked;
    ]

(* Reads of a value on the GPU whose work is done: [Nx.item] of its one element,
   and [Nx.to_array] of its 4 MiB, whole and through a transposed view, whose
   rows of 4 bytes the copy gathers. *)
type on_gpu = On_gpu : (float, D.float32_elt, 'd) Nx.t -> on_gpu

let on_gpu s () =
  let module G = (val Nx.devices [ cuda () ]) in
  let x = Nx.place G.on (filled s) in
  Nx.sync x;
  On_gpu x

let read_rows =
  Thumper.group "read"
    [
      Thumper.bench_with_setup "item-1-gpu" ~setup:(on_gpu [| 1 |])
        (fun (On_gpu x) -> Nx.item [ 0 ] x);
      Thumper.bench_with_setup "to-array-4M-gpu"
        ~setup:(on_gpu [| 1 lsl 20 |])
        (fun (On_gpu x) -> Nx.to_array x);
      Thumper.bench_with_setup "to-array-4M-transposed-gpu"
        ~setup:(fun () ->
          let (On_gpu x) = on_gpu [| 1024; 1024 |] () in
          On_gpu (Nx.transpose x))
        (fun (On_gpu x) -> Nx.to_array x);
    ]

let () =
  if not (Rig_cuda_support.present ()) then exit 0;
  exit (Thumper.run "nx-gpu" [ rows; check_rows; read_rows ])
