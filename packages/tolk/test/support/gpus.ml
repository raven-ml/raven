let opened =
  [
    ("Metal", lazy (Rig.open_ (Rig_metal.gpu 0)));
    ("CUDA", lazy (Rig.open_ (Rig_cuda.gpu 0)));
    ("NV", lazy (Rig.open_ (Rig_nv_nvidia.gpu 0)));
    ("AMD", lazy (Rig.open_ (Rig_amd_amdgpu.gpu 0)));
  ]

let kinds = List.map fst opened

let lacks_compiler why =
  String.starts_with ~prefix:"failed to load library" why
  || String.starts_with ~prefix:"comgr not available" why

let without_compiler kind =
  match Lazy.force (List.assoc kind opened) with
  | Error why -> Windtrap.skip ~reason:why ()
  | Ok d -> d

(* [f d] of the GPU [d] of [kind], or a skip without the compiler it asks
   for. *)
let compiling kind f =
  let d = without_compiler kind in
  match f d with
  | made -> made
  | exception Failure why when lacks_compiler why ->
      Windtrap.skip ~reason:why ()

let gpu kind =
  compiling kind (fun d ->
      ignore (Tolk_engine.renderer d);
      d)

let in_c kind =
  let renderer =
    match kind with "Metal" -> "METAL" | "AMD" -> "HIP" | _ -> "CUDA"
  in
  compiling kind (fun d ->
      (d, Tolk.Device.renderer { (Tolk_engine.target d) with renderer }))
