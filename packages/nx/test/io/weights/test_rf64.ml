(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A save whose data passes 4 GiB writes RF64, which loads back as the samples
   it was given. The samples are a mapped npy file of 2^31 + 1 rows of int16,
   sparse but for three of them; the WAV file holds them all, so it takes 4 GiB
   of disk. The dune file says how to run it. *)

open Windtrap
module Audio = Nx_io.Audio

let rows = (1 lsl 31) + 1

(* The machine's floor of free disk, past what the run writes. *)
let floor_kib = 50 * 1024 * 1024

(* A file system that fills holes stores both files in full. Allow a GiB beyond
   their sample bytes. *)
let needed_kib = (4 * rows / 1024) + (1024 * 1024)

let free_kib dir =
  let ic = Unix.open_process_args_in "df" [| "df"; "-Pk"; dir |] in
  let lines = In_channel.input_lines ic in
  ignore (Unix.close_process_in ic);
  match List.rev lines with
  | last :: _ -> (
      match List.filter (( <> ) "") (String.split_on_char ' ' last) with
      | _ :: _ :: _ :: avail :: _ -> int_of_string avail
      | _ -> failwith last)
  | [] -> failwith "df printed nothing"

let marks = [ (0, 0x0102); (rows / 2, -2); (rows - 1, 0x1234) ]
let le16 v = String.init 2 (fun i -> Char.chr ((v lsr (8 * i)) land 0xff))

(* An npy file of [rows] int16 rows of one column, zeros but for [marks],
   written at their rows; the rest is a hole. *)
let sparse path =
  let dict =
    Printf.sprintf
      "{'descr': '<i2', 'fortran_order': False, 'shape': (%d, 1), }" rows
  in
  let header_len = 10 + String.length dict + 1 in
  let pad = (64 - (header_len mod 64)) mod 64 in
  let header =
    "\147NUMPY\001\000"
    ^ le16 (String.length dict + pad + 1)
    ^ dict ^ String.make pad ' ' ^ "\n"
  in
  Out_channel.with_open_bin path @@ fun oc ->
  output_string oc header;
  List.iter
    (fun (row, v) ->
      Out_channel.seek oc (Int64.of_int (String.length header + (2 * row)));
      output_string oc (le16 v))
    marks;
  Out_channel.flush oc

let round_trip dir =
  let npy = Filename.concat dir "source.npy"
  and wav = Filename.concat dir "save.wav" in
  sparse npy;
  let x =
    Nx.unpack Nx.int16
      (Nx_io_unix.load npy Nx_io.Npy.decode |> Result.error_to_failure)
  in
  Nx_io_unix.save wav (Nx_io.Audio.encode_wav ~rate:16000 x)
  |> Result.error_to_failure;
  let head =
    In_channel.with_open_bin wav (fun ic -> really_input_string ic 12)
  in
  equal string "RF64\255\255\255\255WAVE" head;
  let a = Nx_io_unix.load wav Nx_io.Audio.decode |> Result.error_to_failure in
  equal int rows (Audio.length a);
  List.iter
    (fun (row, v) ->
      let w =
        Nx.unpack Nx.int16
          (Audio.window a ~row ~rows:1 |> Result.error_to_failure)
      in
      equal (array int) [| v |] (Nx.to_array w))
    ((1, 0) :: marks)

(* A refused rename leaves the new file beside its destination. Try every file
   in the private directory and report any that stay. *)
let teardown dir =
  let remove name =
    match Sys.remove (Filename.concat dir name) with
    | () -> None
    | exception Sys_error m -> Some m
  in
  match List.filter_map remove (Array.to_list (Sys.readdir dir)) with
  | [] -> Sys.rmdir dir
  | stayed -> failwith ("files stay: " ^ String.concat "; " stayed)

let with_directory f =
  let dir =
    match Sys.getenv_opt "NX_IO_RF64_DIR" with
    | Some dir -> Unix.realpath dir
    | None ->
        fail "NX_IO_RF64_DIR is not set: the dune file says how to run this"
  in
  let free = free_kib dir in
  if free < floor_kib + needed_kib then
    skip ~reason:(Printf.sprintf "%d KiB free in %s" free dir) ();
  let dir = Filename.temp_dir ~temp_dir:dir "rf64-" "" in
  Fun.protect ~finally:(fun () -> teardown dir) (fun () -> f dir)

let rf64 =
  scoped with_directory "a save past 4 GiB writes RF64, which loads back"
    round_trip

let () = exit (run "nx.io RF64 save" [ rf64 ])
