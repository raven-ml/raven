(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Aion

(* Several suites and rows read one fixture: each file is read once. *)
let loaded = Hashtbl.create 8

let load name =
  match Hashtbl.find_opt loaded name with
  | Some a -> a
  | None ->
      let a =
        Nx_io_unix.load
          ("upstream/" ^ name ^ ".safetensors")
          Nx_io.Safetensors.decode
        |> Result.error_to_failure
      in
      Hashtbl.add loaded name a;
      a

let codec (m : Modality.t) =
  let even lo hi = Nx.P (Nx.linspace Nx.float32 lo hi 1024) in
  match m with
  | Image_hsc -> load "image_codec"
  | Spectrum Desi -> load "spectrum_codec"
  | Scalar Flux_g ->
      Nx_io.Archive.of_list [ ("_quantizer._index_to_val", even (-3.) 8.) ]
  | Scalar Z -> Nx_io.Archive.of_list [ ("_quantizer.buckets", even 0. 6.) ]
  | Scalar (Xp_bp | Xp_rp) ->
      Nx_io.Archive.of_list
        (List.init 55 (fun i ->
             let o = float_of_int i /. 100. in
             ( Printf.sprintf "_quantizer.quantizers.%d._index_to_val" i,
               even (-3. +. o) (3. +. o) )))
  | _ -> invalid_arg ("Fixture.codec: " ^ Modality.key m)

let get a dt name =
  match Nx_io.Archive.find name a with
  | Some p -> Nx.unpack dt p
  | None -> failwith ("no fixture entry " ^ name)

let ensemble a = Int64.to_int (Nx.item [ 0 ] (get a Nx.int64 "n"))

let take rows x =
  let rows = Array.of_list (List.map Int64.of_int rows) in
  Nx.take ~axis:0
    (Nx.place (Nx.beside x) (Nx.create Nx.int64 [| Array.length rows |] rows))
    x

let spectra a : _ Spectrum.spectrum =
  {
    flux = get a Nx.float32 "input.flux";
    ivar = get a Nx.float32 "input.ivar";
    mask = Nx.not_equal_s (get a Nx.uint8 "input.mask") 0;
    wavelength = get a Nx.float32 "input.lambda";
  }

let model = lazy (Transformer.of_archive (load "transformer"))
let transformer () = Lazy.force model

let inputs ?(rows = [ 0; 1; 2; 3 ]) ?step ms =
  let input m tokens present : _ Tokens.t =
    { modality = m; tokens = take rows tokens; present = take rows present }
  in
  let fixture m =
    let g = load "transformer_golden" and key = "input." ^ Modality.key m in
    let absent = Nx.not_equal_s (get g Nx.uint8 (key ^ ".absent")) 0 in
    input m (get g Nx.int64 (key ^ ".tokens")) (Nx.logical_not absent)
  in
  let revealed s =
    let r = load "roar_golden" in
    let shown = Nx.not_equal_s (get r Nx.uint8 (s ^ ".revealed")) 0 in
    input (Scalar Xp_rp) (get r Nx.int64 (s ^ ".tokens")) shown
  in
  List.map fixture ms @ Option.to_list (Option.map revealed step)
