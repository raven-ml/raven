(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let rec mkdir_p d =
  if not (Sys.file_exists d) then begin
    mkdir_p (Filename.dirname d);
    Sys.mkdir d 0o755
  end

let plant ?(repo = Aion.Hub.repo) ?(revision = Aion.Hub.revision) dir file a =
  let path = Kaun_hf.cache_path ~cache_dir:dir ~commit:revision ~file repo in
  mkdir_p (Filename.dirname path);
  Nx_io_unix.save path (Nx_io.Safetensors.encode a) |> Result.error_to_failure

let narrow dir model =
  plant dir "model.safetensors" model;
  List.iter
    (fun m -> plant dir (Aion.Hub.file m) (Fixture.codec m))
    Aion.Modality.[ Scalar Flux_g; Scalar Z; Scalar Xp_bp; Scalar Xp_rp ]
