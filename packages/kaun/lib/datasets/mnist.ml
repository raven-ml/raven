(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Bigarray
open Dataset_utils

let src = Logs.Src.create "kaun.datasets.mnist" ~doc:"MNIST dataset loader"

module Log = (val Logs.src_log src : Logs.LOG)

(* IDX stores the element type and rank in the last two bytes of the magic
   number, then one big-endian size per axis. The bytes are in C order. *)
let unsigned_byte = 0x08

let read_idx ~rank path =
  let invalid reason = failwith (Printf.sprintf "%s: %s" path reason) in
  In_channel.with_open_bin path @@ fun ic ->
  let word () =
    try input_binary_int ic with End_of_file -> invalid "truncated IDX header"
  in
  let magic = (unsigned_byte lsl 8) lor rank in
  if word () <> magic then invalid "wrong IDX magic number";
  let shape = Array.init rank (fun _ -> word ()) in
  let size = in_channel_length ic - pos_in ic in

  (* Divide the payload size by each extent. Multiplying unchecked extents could
     wrap to the size of a much smaller file. *)
  let divide remaining extent =
    if extent <= 0 then invalid "nonpositive IDX dimension";
    if remaining mod extent <> 0 then invalid "wrong IDX payload length";
    remaining / extent
  in
  if Array.fold_left divide size shape <> 1 then
    invalid "wrong IDX payload length";
  let data = Genarray.create int8_unsigned c_layout shape in
  match In_channel.really_input_bigarray ic (reshape_1 data size) 0 size with
  | Some () -> data
  | None -> invalid "truncated IDX payload"

let load ~fashion_mnist =
  let name, subdir, base =
    if fashion_mnist then
      ( "Fashion-MNIST",
        "fashion-mnist",
        "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/" )
    else ("MNIST", "mnist", "https://ossci-datasets.s3.amazonaws.com/mnist/")
  in
  let dir = get_cache_dir subdir in
  Kaun_download.mkdir_p dir;
  let ensure file =
    let path = Filename.concat dir file in
    if not (Sys.file_exists path) then (
      let gz = path ^ ".gz" in
      ensure_file (base ^ file ^ ".gz") gz;
      gunzip ~src:gz ~dst:path);
    path
  in
  let files split =
    let images = ensure (split ^ "-images-idx3-ubyte") in
    let labels = ensure (split ^ "-labels-idx1-ubyte") in
    (images, labels)
  in
  let train = files "train" in
  let test = files "t10k" in
  let read (images, labels) =
    let x = read_idx ~rank:3 images in
    let y = array1_of_genarray (read_idx ~rank:1 labels) in
    if Genarray.nth_dim x 0 <> Array1.dim y then
      failwith
        (Printf.sprintf "%s and %s disagree on the example count" images labels);
    (x, y)
  in
  Log.info (fun m -> m "Loading %s datasets..." name);
  let train = read train in
  let test = read test in
  Log.info (fun m -> m "%s loading complete" name);
  (train, test)
