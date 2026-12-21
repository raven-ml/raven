(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Linux's /sys/class/infiniband with two ConnectX functions, a Soft-RoCE device
   (no PCI function) and an Intel NIC. *)

open Windtrap
module M = Rig_mlx5

(* mlx5_0's verbs file under [root], its path joined as the system joins
   one. *)
let verbs_file root =
  Filename.concat (Filename.concat root "dev/infiniband") "uverbs0"

let rec mkdirs d =
  if not (Sys.file_exists d) then begin
    mkdirs (Filename.dirname d);
    Sys.mkdir d 0o755
  end

let write path s =
  mkdirs (Filename.dirname path);
  Out_channel.with_open_bin path (fun oc -> output_string oc s)

let device root name ?driver ?bus () =
  let dir = Filename.concat root ("sys/class/infiniband/" ^ name) in
  mkdirs dir;
  match driver with
  | None -> ()
  | Some d ->
      let bus = Option.value ~default:"0000:17:00.0" bus in
      write
        (Filename.concat dir "device/uevent")
        (Printf.sprintf "DRIVER=%s\nPCI_CLASS=20700\nPCI_SLOT_NAME=%s\n" d bus)

let verbs root n name =
  write
    (Filename.concat root
       (Printf.sprintf "sys/class/infiniband_verbs/uverbs%d/ibdev" n))
    (name ^ "\n")

let machine () =
  let root = temp_dir () in
  device root "mlx5_1" ~driver:"mlx5_core" ~bus:"0000:2a:00.0" ();
  device root "mlx5_0" ~driver:"mlx5_core" ();
  device root "rxe0" ();
  device root "irdma0" ~driver:"irdma" ();
  verbs root 0 "mlx5_0";
  verbs root 1 "mlx5_1";
  verbs root 2 "rxe0";
  root

let names = result (list string) string

let listing =
  group "listing"
    [
      test "the devices the mlx5 driver holds, in name order" (fun () ->
          equal names (Ok [ "mlx5_0"; "mlx5_1" ])
            (M.names_under ~root:(machine ()) ()));
      test "names sort as strings" (fun () ->
          let root = temp_dir () in
          device root "mlx5_2" ~driver:"mlx5_core" ();
          device root "mlx5_10" ~driver:"mlx5_core" ~bus:"0000:2a:00.0" ();
          equal names (Ok [ "mlx5_10"; "mlx5_2" ]) (M.names_under ~root ()));
      test "a machine with no RDMA devices lists none" (fun () ->
          equal names (Ok []) (M.names_under ~root:(temp_dir ()) ()));
      test "a list of devices that cannot be read says why" (fun () ->
          let root = temp_dir () in
          let dir = Filename.concat root "sys/class/infiniband" in
          write dir "";
          let why = require_error (M.names_under ~root ()) in
          starts_with ~prefix:(dir ^ ": ") why);
    ]

let refusal call name dev sub =
  test name (fun () ->
      contains ~sub (require_error (call ~root:(machine ()) dev)))

let opening =
  let refused = refusal M.open_under in
  group "opening"
    [
      refused "a device that does not exist" "mlx5_7" "mlx5_7: no RDMA device";
      refused "a device of another driver" "irdma0"
        "irdma0: the mlx5_core driver does not hold it";
      refused "a device of no PCI function" "rxe0"
        "the mlx5_core driver does not hold it";
      test "a verbs file that cannot be opened is named" (fun () ->
          let root = machine () in
          starts_with
            ~prefix:(verbs_file root ^ ": ")
            (require_error (M.open_under ~root "mlx5_0")));
      test "an open from inside a lock raises Invalid_argument naming it"
        (fun () ->
          raises_match (Exn.invalid_arg ~sub:"Rig_mlx5.open_: called from")
            (fun () ->
              Rig_support.inside_lock (fun () -> ignore (M.open_ "mlx5_7"))));
    ]

let paths =
  let refused = refusal (fun ~root -> M.path ~root) in
  group "paths"
    [
      refused "a device that does not exist" "mlx5_7" "mlx5_7";
      refused "a device without a verbs file" "irdma0" "irdma0";
      refused "a device whose verbs file cannot be opened" "mlx5_0"
        (verbs_file "");
    ]

let () = exit (run "rig_mlx5.uverbs" [ listing; opening; paths ])
