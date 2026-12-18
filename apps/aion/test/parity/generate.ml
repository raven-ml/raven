(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* main.exe's generate against Roar.sample on real Multimodal Universe rows,
   with AION-1's weights and codecs (1.27 GB).

   MAIN is main.exe. It reads AION_PARITY's mmu, the rows the mmu part reads,
   and writes main.exe's files to a temporary directory. Both read aion-base's
   weights and codecs from AION_PARITY's huggingface, as RAVEN_CACHE_ROOT.

   For each case the part runs MAIN generate --eager on DIR's files, then draws
   the same tokens from the library: Survey.read and Codecs.encode of the case's
   rows with a present token, in batches of the case's size as main.exe batches
   them, and Roar.sample with the key [fold_in (fold_in (key seed) r) j] for
   draw j of row r, at the counts written out below. The tokens must be equal,
   and each entry main.exe decoded must equal Codecs.decode of them within 1e-6
   of its largest magnitude. The cases are:

   - [z]: redshift from the tutorial file's Legacy Survey image and g, r, i, z
   fluxes (AION-1 §7.1.1), rows 0:6 in batches of 4, three draws;

   - [desi]: a DESI spectrum from Gaia's XP coefficients (§7.1.2), rows 0:2 in
   batches of 1, in 12 steps of upstream's linear counts;

   - [image]: a Legacy Survey image from a DESI spectrum, row 0, in 4 steps. *)

open Aion
open Part

type case = {
  name : string;
  survey : Survey.survey;
  source : string; (* A file under AION_PARITY's mmu. *)
  group : string option; (* The source's group, if not the file's root. *)
  inputs : Modality.t list;
  target : Modality.t;
  rows : int * int;
  batch : int;
  reveal : int list;
  draws : int;
  seed : int;
}

let phot =
  Modality.[ Image; Scalar Flux_g; Scalar Flux_r; Scalar Flux_i; Scalar Flux_z ]

let cases =
  [
    {
      name = "z";
      survey = Legacy_survey;
      source = "tutorial.h5";
      group = Some "/legacysurvey";
      inputs = phot;
      target = Scalar Z;
      rows = (0, 6);
      batch = 4;
      reveal = [ 1 ];
      draws = 3;
      seed = 11;
    };
    {
      name = "desi";
      survey = Gaia;
      source = "gaia.h5";
      group = None;
      inputs = Modality.[ Scalar Xp_bp; Scalar Xp_rp ];
      target = Spectrum Desi;
      rows = (0, 2);
      batch = 1;
      reveal = [ 23; 23; 23; 23; 23; 23; 23; 23; 23; 22; 22; 22 ];
      draws = 1;
      seed = 5;
    };
    {
      name = "image";
      survey = Desi;
      source = "desi.h5";
      group = None;
      inputs = [ Spectrum Desi ];
      target = Image;
      rows = (0, 1);
      batch = 1;
      reveal = [ 144; 144; 144; 144 ];
      draws = 1;
      seed = 3;
    };
  ]

let generate main dir c file =
  let a, b = c.rows and source = Filename.concat dir c.source in
  let source =
    match c.group with None -> source | Some g -> source ^ ":" ^ g
  in
  let flags =
    [
      (Survey.name c.survey, source);
      ("target", Modality.key c.target);
      ("inputs", String.concat "," (List.map Modality.key c.inputs));
      ("rows", Printf.sprintf "%d:%d" a b);
      ("batch", string_of_int c.batch);
      ("steps", string_of_int (List.length c.reveal));
      ("draws", string_of_int c.draws);
      ("seed", string_of_int c.seed);
      ("out", file);
    ]
  in
  let args = List.concat_map (fun (k, v) -> [ "--" ^ k; v ]) flags in
  let cmd =
    String.concat " "
      (List.map Filename.quote (main :: "generate" :: "--eager" :: args))
  in
  if Sys.command cmd <> 0 then failwith (cmd ^ ": failed")

(* The draws of [c] by the library, [[|n; draws; k|]], and each entry main.exe
   decodes, stacked likewise. *)
let replay dir t codecs c =
  let src =
    Survey.load ?group:c.group c.survey (Filename.concat dir c.source)
  in
  let a, b = c.rows in
  let encode rows =
    List.map (fun m -> Codecs.encode codecs (Survey.read src rows m)) c.inputs
  in
  (* The rows with a present token, as main.exe keeps them. *)
  let kept =
    let rows = Array.init (b - a) (fun k -> a + k) in
    let present (i : _ Tokens.t) = Nx.to_array (Nx.any ~axes:[ 1 ] i.present) in
    let any = List.map present (encode rows) in
    Array.to_list rows
    |> List.filteri (fun k _ -> List.exists (fun p -> p.(k)) any)
    |> Array.of_list
  in
  let n = Array.length kept in
  let batch first =
    let rows = Array.sub kept first (min c.batch (n - first)) in
    let ins = encode rows in
    let keys =
      Nx.Rng.fold_in_tensor (Nx.Rng.key c.seed)
        (Nx.create Nx.int64
           [| Array.length rows |]
           (Array.map Int64.of_int rows))
    in
    let draws =
      List.init c.draws (fun j ->
          Roar.sample ~keys:(Nx.Rng.fold_in keys j) ~reveal:c.reveal t ins
            c.target)
    in
    let decoded x : (string * Nx.host Nx.float32_t) list =
      match Codecs.decode codecs c.target x with
      | Scalar { values; _ } -> [ ("values", values) ]
      | Spectrum { spectrum; _ } -> [ ("flux", spectrum.flux) ]
      | Image { flux; _ } -> [ ("flux", flux) ]
    in
    ( Nx.stack ~axis:1 draws,
      List.map
        (fun (name, _) ->
          ( name,
            Nx.stack ~axis:1
              (List.map (fun d -> List.assoc name (decoded d)) draws) ))
        (decoded (List.hd draws)) )
  in
  let parts =
    List.init ((n + c.batch - 1) / c.batch) (fun k -> batch (k * c.batch))
  in
  ( Nx.concatenate ~axis:0 (List.map fst parts),
    List.map
      (fun (name, _) ->
        ( name,
          Nx.concatenate ~axis:0
            (List.map (fun (_, e) -> List.assoc name e) parts) ))
      (snd (List.hd parts)) )

let largest x = Nx.item [] (Nx.max (Nx.abs (Nx.cast Nx.float64 x)))

let run main =
  Unix.putenv "RAVEN_CACHE_ROOT" (Lazy.force dir);
  let mmu = path "mmu" and out = Filename.temp_dir "aion-generate" "" in
  let t = Transformer.of_archive (Hub.weights Base) in
  List.iter
    (fun c ->
      let file = Filename.concat out (c.name ^ ".npz") in
      generate main mmu c file;
      let a =
        Nx_io_unix.load file Nx_io.Npz.decode |> Result.error_to_failure
      in
      let got = get Nx.int64 "tokens" a in
      let codecs = Codecs.load Hub.codec (c.target :: c.inputs) in
      let want, entries = replay mmu t codecs c in
      let same =
        Nx.shape got = Nx.shape want && Nx.item [] (Nx.array_equal got want)
      in
      if not same then fail ();
      printf "%-6s tokens [%s] %s\n%!" c.name
        (String.concat "; "
           (List.map string_of_int (Array.to_list (Nx.shape got))))
        (if same then "equal" else "differ");
      List.iter
        (fun (name, w) ->
          let g = get Nx.float32 name a in
          (* NaN, redshift's class 1024, is equal to NaN here. *)
          let nan x = Nx.isnan x in
          let d =
            Nx.where
              (Nx.logical_and (nan g) (nan w))
              (Nx.zeros Nx.float64 (Nx.shape g))
              (Nx.abs (Nx.sub (Nx.cast Nx.float64 g) (Nx.cast Nx.float64 w)))
          in
          let d = largest d and m = largest w in
          let ok = d <= 1e-6 *. m in
          if not ok then fail ();
          printf "%-6s %s %s, largest difference %.3g of %.3g\n%!" c.name name
            (if ok then "equal" else "differ")
            d m)
        entries)
    cases;
  Array.iter (fun f -> Sys.remove (Filename.concat out f)) (Sys.readdir out);
  Sys.rmdir out;
  finish ()
