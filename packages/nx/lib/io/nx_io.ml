(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module A = Nx_array
module L = Nx_array.Layout
module Archive = Archive

(* Sinks *)

type sink = Sink.t

let to_string encode =
  let b = Buffer.create 4096 in
  encode (fun bytes ->
      for i = 0 to Bigarray.Array1.dim bytes - 1 do
        Buffer.add_char b (Char.unsafe_chr (Bigarray.Array1.unsafe_get bytes i))
      done);
  Buffer.contents b

(* Partial files *)

module Partial = Partial

(* NumPy *)

(* The npy stream's own module, which [Npy] below hides. *)
module Npy_stream = Npy

let npy_header b =
  let read pos n = Storage.string b ~pos n in
  Npy.header read ~length:(Rig.Buffer.length b)

(* The array of an npy stream: over the archive's bytes for a stored entry. The
   inflated bytes of a compressed one are the entry's alone: its value owns a
   copy, in memory rig may hand to a donation, which a bigarray's never is. *)
let npy_entry = function
  | Zip.Stored b -> Npy.value (npy_header b) b
  | Zip.Inflated b -> Npy.copied (npy_header b) b

module Npy = struct
  let decode ~name file =
    Fail.decode name @@ fun () -> Npy.value (npy_header file) file

  let decode_rows ~row ~rows ~name file =
    let by = "Nx_io.Npy.decode_rows" in
    if Array.length row <> Array.length rows then
      Fail.invalid_argf "%s: %d windows' rows and %d counts" by
        (Array.length row) (Array.length rows);
    Array.iteri
      (fun j r ->
        if r < 0 || rows.(j) < 0 then
          Fail.invalid_argf "%s: window %d, row %d, rows %d" by j r rows.(j))
      row;
    Fail.decode name @@ fun () -> Npy.rows ~by (npy_header file) file ~row ~rows

  let encode x sink =
    let by = "Nx_io.Npy.encode" in
    let dt = Nx.dtype x in
    Npy.check ~by dt;
    let header = Npy.encode dt (Nx.shape x) in
    Storage.with_bytes ~by x @@ fun data ->
    Sink.string sink header;
    sink data

  let encode_concat dt shape blocks sink =
    let by = "Nx_io.Npy.encode_concat" in
    Npy.check ~by dt;
    let rank = Array.length shape in
    if rank = 0 then Fail.invalid_argf "%s: the shape has no axis" by;
    Option.iter
      (Fail.invalid_argf "%s: %s" by)
      (L.refusal (Iarray.of_array shape));
    let cell = Array.sub shape 1 (rank - 1) in
    let fits b =
      let s = Nx.shape b in
      Array.length s = rank
      && Array.for_all2 ( = ) cell (Array.sub s 1 (rank - 1))
    in
    Sink.string sink (Npy.encode dt shape);
    let rec write k blocks =
      match blocks () with
      | Seq.Nil ->
          if k < shape.(0) then
            Fail.invalid_argf "%s: the blocks end at row %d of %d" by k
              shape.(0)
      | Seq.Cons (b, rest) ->
          if not (fits b) then
            Fail.invalid_argf "%s: a block of shape %s, not [k] then %s" by
              (Fail.pp_shape (Nx.shape b))
              (Fail.pp_shape cell);
          let k' = k + (Nx.shape b).(0) in
          if k' > shape.(0) then
            Fail.invalid_argf "%s: the blocks pass row %d, the shape's %d" by k'
              shape.(0);
          Storage.with_bytes ~by b sink;
          write k' rest
    in
    write 0 blocks
end

module Npz = struct
  (* The entries of [zip] that hold an array, each with the array's name. *)
  let arrays zip =
    let suffix = ".npy" in
    let array e =
      let entry = Zip.name e in
      if not (String.ends_with ~suffix entry) then None
      else
        let n = String.length entry - String.length suffix in
        let name = String.sub entry 0 n in
        if name = "" then
          Fail.malformed {|the entry ".npy" has no name before .npy|};
        Some (name, e)
    in
    List.filter_map array (Zip.entries zip)

  let decode ~name file =
    Fail.decode name @@ fun () ->
    let zip = Zip.open_in file in
    let read (name, e) = (name, npy_entry (Zip.read zip e)) in
    Archive.of_list (List.map read (arrays zip))

  (* The sum cannot wrap: a size is at most 1032 times its entry's bytes, and no
     two entries share a byte. *)
  let nbytes ~name file =
    Fail.decode name @@ fun () ->
    List.fold_left
      (fun n (_, e) -> n + Zip.size e)
      0
      (arrays (Zip.open_in file))

  let encode archive sink =
    let by = "Nx_io.Npz.encode" in
    let entries = Archive.bindings archive in
    List.iter
      (fun (name, Nx.P x) ->
        if not (Zip.valid_name name) then
          Fail.invalid_argf "%s: %S is no valid entry name" by name;
        Npy_stream.check ~by:(by ^ ": " ^ name) (Nx.dtype x))
      entries;
    let zip = Zip.open_out sink in
    List.iter
      (fun (name, Nx.P x) ->
        let header = Npy_stream.encode (Nx.dtype x) (Nx.shape x) in
        Storage.with_bytes ~by x (Zip.add_npy zip name header))
      entries;
    Zip.close_out zip
end

(* SafeTensors *)

module Safetensors = struct
  let decode ~name file = Fail.decode name @@ fun () -> Safetensors.load file

  let decode_metadata ~name file =
    Fail.decode name @@ fun () -> Safetensors.metadata file

  let encode ?(metadata = []) archive sink =
    let by = "Nx_io.Safetensors.encode" in
    let keys = Hashtbl.create (List.length metadata) in
    List.iter
      (fun (k, v) ->
        if Hashtbl.mem keys k then
          Fail.invalid_argf "%s: the metadata key %S is given twice" by k;
        Hashtbl.add keys k ();
        if not (String.is_valid_utf_8 k && String.is_valid_utf_8 v) then
          Fail.invalid_argf "%s: the metadata %S is not UTF-8" by k)
      metadata;
    let entry (name, (Nx.P x as p)) =
      Safetensors.check_name ~by name;
      match Safetensors.code (Nx.dtype x) with
      | Some (code, rank) -> (rank, name, code, p)
      | None ->
          Fail.invalid_argf "%s: %s: SafeTensors has no %s" by name
            (Nx.Dtype.name (Nx.dtype x))
    in
    let entries =
      List.map entry (Archive.bindings archive)
      |> List.stable_sort (fun (r, _, _, _) (r', _, _, _) -> Int.compare r' r)
    in
    let header =
      Safetensors.header ~by ~metadata
        (List.map
           (fun (_, name, code, Nx.P x) ->
             (name, code, Nx.shape x, Nx.nbytes x))
           entries)
    in
    Sink.string sink header;
    List.iter (fun (_, _, _, Nx.P x) -> Storage.with_bytes ~by x sink) entries
end

(* GGUF *)

module Gguf = struct
  include Gguf

  let decode ~name file = Fail.decode name @@ fun () -> Gguf.read name file
  let join parts = Fail.result @@ fun () -> Gguf.join parts
  let part_names file g = Fail.result @@ fun () -> Gguf.part_names file g
end

(* PyTorch *)

module Pytorch = struct
  include Pytorch

  let decode ~name file = Fail.decode name @@ fun () -> Pytorch.load file
end

(* Text *)

module Text = struct
  let decode ?(sep = " ") ?(comments = "#") ?(skiprows = 0) dt ~name file =
    Fail.decode name @@ fun () -> Txt.decode ~sep ~comments ~skiprows dt file

  let encode ?(sep = " ") x sink = Txt.encode ~sep x sink
end

(* Images *)

(* The pixels are decoded into host memory the value owns, which its donation
   may write, as an inflated npz entry's are. *)
let decode_image file =
  Storage.read file @@ fun src ->
  let h, w, c = Image.probe src in
  let write = Image.decode src in
  let pixels = Rig.Buffer.create Rig.host (h * w * c) in
  Rig.Buffer.write pixels Bigarray.int8_unsigned write;
  let layout = L.contiguous (Iarray.of_array [| h; w; c |]) in
  Nx.Repr.unsafe_of_array Nx.Host.v (A.v Nx_array.Dtype.Uint8 layout pixels)

(* The largest side of a JPEG image, whose frame header states each side in 16
   bits (T.81, B.2.2). *)
let jpeg_side = 65535

(* [with_pixels ~by ~channels ~side x f] is [f bytes ~width ~height ~channels]
   for the image [x], its pixels read on the host, after [x]'s shape is checked
   against the format's [channels] and largest [side]. *)
let with_pixels ~by ~channels ~side x f =
  let h, w, c =
    match Nx.shape x with
    | [| h; w; c |] -> (h, w, c)
    | s -> Fail.invalid_argf "%s: %d axes, an image has 3" by (Array.length s)
  in
  if not (List.mem c channels) then
    Fail.invalid_argf "%s: %d channels, the format holds %s" by c
      (String.concat ", " (List.map string_of_int channels));
  if h = 0 || w = 0 then Fail.invalid_argf "%s: the image has no pixel" by;
  if h > side || w > side then
    Fail.invalid_argf "%s: %d by %d pixels, the format holds at most %d a side"
      by h w side;
  Storage.with_bytes ~by x (fun b -> f b ~width:w ~height:h ~channels:c)

(* The pHYs chunk holds a positive PNG integer. *)
let pixels_per_metre ~by dpi =
  let ppm = Float.round (dpi /. 0.0254) in
  if not (1. <= ppm && ppm <= Float.of_int Image.png_max) then
    Fail.invalid_argf "%s: the dpi %s" by
      (Format.asprintf "%a" (Nx_array.Dtype.pp_value Float64) dpi);
  int_of_float ppm

module Image = struct
  let decode ~name file = Fail.decode name @@ fun () -> decode_image file

  let nbytes ~name file =
    Fail.decode name @@ fun () ->
    let h, w, c = Storage.read file Image.probe in
    h * w * c

  let encode_png ?dpi ?(srgb = false) x sink =
    let by = "Nx_io.Image.encode_png" in
    let ppm =
      match dpi with None -> 0 | Some dpi -> pixels_per_metre ~by dpi
    in
    with_pixels ~by ~channels:[ 1; 2; 3; 4 ] ~side:Image.png_max x
    @@ fun b ~width ~height ~channels ->
    Image.png_encode ~ppm ~srgb b ~width ~height ~channels sink

  let encode_jpeg x sink =
    let by = "Nx_io.Image.encode_jpeg" in
    sink
      (with_pixels ~by ~channels:[ 1; 3 ] ~side:jpeg_side x Image.jpeg_encode)
end

(* TIFF *)

module Tiff = struct
  include Tiff

  let decode ~name b = read (Partial.whole ~name b)
  let decode_partial p = read (Partial.part p)
end

(* HDF5 *)

module Hdf5 = struct
  include Hdf5
  include Hdf5_write

  let decode ~name b = read (Partial.whole ~name b)
  let decode_partial p = read (Partial.part p)
end

(* Audio *)

module Audio = struct
  include Audio

  let decode ~name file = Fail.decode name @@ fun () -> Audio.read name file
  let encode_wav = Wav.encode
end
