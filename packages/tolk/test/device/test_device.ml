open Windtrap
open Tolk

(* Targets *)

let target_of_string = Kernel_calls.target_of_string
let pp_target = Helpers.Target.pp

(* The target of [device], with no other field: [device] is taken as it is. *)
let on device = { Helpers.Target.empty with device }

(* Renderers *)

let every_device = [ "CPU"; "METAL"; "CUDA"; "NV"; "AMD" ]

(* The renderer of a target that names none, as device.mli lists them. *)
let own_renderer ?machine_code (t : Helpers.Target.t) =
  let machine = List.hd (String.split_on_char ',' t.arch) in
  match t.device with
  | "CPU" when Option.value machine_code ~default:(machine = "x86_64") ->
      List.assoc machine
        [ ("x86_64", "X86"); ("arm64", "ARM64"); ("riscv64", "RISCV64") ]
  | "CPU" -> "CLANG"
  | "METAL" -> "METAL"
  | "CUDA" | "NV" -> "CUDA"
  | _ -> "HIP"

let renderer_named = function
  | "CLANG" -> Cstyle.clang
  | "X86" -> X86.renderer
  | "ARM64" -> Arm64.renderer
  | "RISCV64" -> Riscv64.renderer
  | "METAL" -> Cstyle.metal
  | "CUDA" -> Cstyle.cuda
  | "NVIDIA" -> Nvidia.renderer
  | "HIP" -> Cstyle.hip
  | "AMD" -> Amd.renderer
  | name -> failf "no renderer is named %s" name

let pp_renderer ppf (r : Renderer.t) =
  Format.fprintf ppf "%s for %a" r.name pp_target r.target

let renderer_w =
  Testable.make ~pp:pp_renderer ~equal:(fun (r0 : Renderer.t) r1 ->
      r0.name = r1.name && r0.target = r1.target)

(* [Device.renderer t] under [machine_code], unset by default, or the exception
   that refuses [t]. *)
let answer ?machine_code t =
  let on = [ Setting.B (Setting.machine_code, machine_code) ] in
  match Setting.context on (fun () -> Device.renderer t) with
  | r -> Ok r
  | exception ((Invalid_argument _ | Failure _ | Renderer.Uncomputable _) as e)
    ->
      Error e

let exn =
  let pp ppf e = Format.pp_print_string ppf (Printexc.to_string e) in
  Testable.make ~pp ~equal:( = )

let renderer_or_error = result renderer_w exn

(* One renderer, made once: physical identity. *)
let same = Testable.make ~pp:pp_renderer ~equal:( == )

(* A renderer that fails to make fails with its own message, which tinygrad
   writes as Python's exception text and tolk as the renderer's
   [Invalid_argument]. *)
let message_of_renderer name target =
  match renderer_named name target with
  | exception Invalid_argument m -> m
  | _ -> failf "%s makes a renderer for %a" name pp_target target

(* tinygrad's error ends with a renderer the name may misspell, which tolk
   leaves out. *)
let without_hint error =
  let hint = ", did you mean: " in
  let n = String.length hint in
  let rec cut i =
    if i + n > String.length error then error
    else if String.sub error i n = hint then String.sub error 0 i
    else cut (i + 1)
  in
  cut 0

(* The golden's target is the one a DEV setting gives the device. tinygrad has
   Clang compile a host's kernels. *)
let selected_as_golden cell =
  let target = target_of_string (cell "target") in
  let expected =
    match cell "outcome" with
    | "ok" -> Ok (renderer_named (cell "renderer") target)
    | "no renderer" -> Error (Invalid_argument (without_hint (cell "error")))
    | "renderer fails" ->
        let message = message_of_renderer (cell "renderer") target in
        Error (Invalid_argument message)
    | outcome -> failf "no outcome %s" outcome
  in
  equal renderer_or_error expected (answer ~machine_code:false target)

(* Architectures each device's renderer takes, then one it refuses. *)
let arches = function
  | "CPU" ->
      [
        "arm64,apple-m1";
        "x86_64,x86-64";
        "x86_64,x86-64-v3";
        "riscv64,rv64gc,v";
        "sparc,v9";
      ]
  | "METAL" -> [ "Apple9"; "Apple6"; "AppleX" ]
  | "CUDA" | "NV" -> [ "sm_89"; "sm_75"; "sm_x" ]
  | _ -> [ "gfx1100"; "gfx942"; "gfx1201" ]

(* Targets that often have a renderer, and often differ by one field. *)
let gen_target =
  let open Gen in
  let* device = of_list ~pp:Format.pp_print_string every_device in
  let+ renderer =
    frequency
      [
        (3, constant "");
        (3, constant (own_renderer (on device)));
        ( 1,
          of_list ~pp:Format.pp_print_string
            [
              "CLANG";
              "X86";
              "ARM64";
              "RISCV64";
              "METAL";
              "CUDA";
              "NVIDIA";
              "HIP";
              "AMD";
            ] );
      ]
  and+ arch = of_list ~pp:Format.pp_print_string (arches device) in
  { (on device) with renderer; arch }

let gen_placed_target =
  Gen.with_pp pp_target
    (let open Gen in
     let+ t = gen_target
     and+ interface = of_list ~pp:Format.pp_print_string [ ""; "PCI"; "USB" ]
     and+ indices = of_list ~pp:Format.pp_print_string [ ""; "0"; "1,2" ] in
     { t with interface; indices })

let made_for ((t : Helpers.Target.t), machine_code) =
  match answer ?machine_code t with
  | Error _ -> ()
  | Ok r ->
      cover "a target with an interface has a renderer" (t.interface <> "");
      cover "an AMD GPU's own instructions" (r.name = "AMD");
      cover "a target that names no renderer has its machine's"
        (machine_code = Some true && t.device = "CPU" && t.renderer = "");
      cover "a target that names no renderer has its machine's default"
        (machine_code = None && t.device = "CPU" && t.renderer = "");
      cover "an NVIDIA GPU's own instructions" (r.name = "NVIDIA");
      let name =
        if t.renderer = "" then own_renderer ?machine_code t else t.renderer
      in
      equal renderer_w (renderer_named name t) r

(* The first that the setting names of a GPU's renderers. *)
let preferred =
  [
    ([ "NVIDIA" ], "CUDA::sm_89", "NVIDIA");
    ([ "NVIDIA" ], "NV::sm_89", "NVIDIA");
    ([ "NVIDIA"; "CUDA" ], "CUDA::sm_89", "NVIDIA");
    ([ "HIP"; "CUDA"; "NVIDIA" ], "CUDA::sm_89", "CUDA");
    ([ "HIP" ], "CUDA::sm_89", "CUDA");
    ([ "AMD"; "NVIDIA" ], "CUDA::sm_89", "NVIDIA");
    ([ "NVIDIA"; "AMD" ], "AMD::gfx1201", "AMD");
    ([ "NVIDIA" ], "METAL::Apple9", "METAL");
    ([ "NVIDIA" ], "CUDA:CUDA:sm_89", "CUDA");
    ([ "NVIDIA" ], "CPU::x86_64,x86-64-v3", "X86");
  ]

let prefers (names, target, name) =
  let t = target_of_string target in
  let want =
    match renderer_named name t with r -> Ok r | exception e -> Error e
  in
  Setting.context
    [ B (Setting.gpu_renderers, names) ]
    (fun () -> equal renderer_or_error want (answer t))

let refused =
  [
    "QCOM";
    "CL";
    "PYTHON";
    "NULL";
    "";
    "CPU:0";
    "CPU:1";
    "AMD:0";
    "NV:1";
    "cpu";
    "metal";
    "cuda";
    "nv";
    "amd";
    "Cuda";
    "DISK";
    "DISK:/tmp/weights";
    "CUDA:CUDA:sm_89";
    "CPU::arm64,apple-m1";
  ]

(* comgr is the library a test can hide: once COMGR_PATH names a missing file,
   LD_LIBRARY_PATH is unset and ROCM_PATH is an empty directory, only a system
   directory still holds it. No generator here draws the target's interface, so
   no other test has asked for its renderer. *)
let missing_library () =
  let target = target_of_string "MISSING:1+AMD:HIP:gfx1030" in
  setenv "COMGR_PATH" (Some (Filename.concat (temp_dir ()) "comgr"));
  setenv "LD_LIBRARY_PATH" None;
  let missing f = Setting.context [ B (Setting.rocm_path, temp_dir ()) ] f in
  match missing (fun () -> Cstyle.hip target) with
  | _ -> skip ~reason:"this host has comgr in a system directory" ()
  | exception Failure why ->
      missing (fun () ->
          raises (Failure why) (fun () -> Device.renderer target));
      setenv "COMGR_PATH" (Some (temp_file ()));
      equal renderer_w (Cstyle.hip target) (Device.renderer target)

(* Calls for a few targets, so that some ask for one target twice. *)
let gen_calls =
  Gen.with_pp
    (Format.pp_print_list ~pp_sep:Format.pp_print_space pp_target)
    (let open Gen in
     let* pool = list ~size:(int_range 1 4) gen_target in
     list ~size:(int_range 2 8) (of_list pool))

let rec pairs = function
  | [] -> []
  | x :: rest -> List.map (fun y -> (x, y)) rest @ pairs rest

let one_renderer_per_target calls =
  let made t = Option.map (fun r -> (t, r)) (Result.to_option (answer t)) in
  let pairs = pairs (List.filter_map made calls) in
  cover "two calls for one target return renderers"
    (List.exists (fun ((t0, _), (t1, _)) -> t0 = t1) pairs);
  cover "calls for two targets return renderers"
    (List.exists (fun ((t0, _), (t1, _)) -> t0 <> t1) pairs);
  List.iter
    (fun ((t0, r0), (t1, r1)) ->
      let msg = Format.asprintf "%a and %a" pp_target t0 pp_target t1 in
      if t0 = t1 then equal ~msg same r0 r1 else not_equal ~msg same r0 r1)
    pairs

(* A CPU target no call has asked for, with an interface no other test draws and
   indices of a count, and the calls asking for it. *)
type fresh = { target : Helpers.Target.t; asking : int Atomic.t }

let fresh =
  let count = Atomic.make 0 in
  fun () ->
    {
      target =
        {
          (on "CPU") with
          arch = "x86_64,x86-64-v3";
          interface = "FRESH";
          indices = string_of_int (Atomic.fetch_and_add count 1);
        };
      asking = Atomic.make 0;
    }

(* The renderer for [f], and whether another call asked for it meanwhile. A verb
   runs on the test's domain only, so the judge reads both. *)
let ask f =
  let before = Atomic.fetch_and_add f.asking 1 in
  let r = Device.renderer f.target in
  let after = Atomic.fetch_and_add f.asking (-1) - 1 in
  (r, before > 0 || after > 0)

let asked = pair renderer_w bool
let fresh_target = abstract "t"

(* Of two renderers that two domains made for one target, the table keeps one,
   and a later call returns it. *)
let kept_by_the_table () = function
  | Ok (r, concurrently) ->
      (* A label, not a cover: calls overlap only when each domain has a
         processor, which a loaded or small machine does not give. On 14 loaded
         cores they overlap in 55-70% of cases. *)
      classify "two domains ask for one target concurrently" concurrently;
      equal same (Device.renderer r.Renderer.target) r
  | Error e -> raise e

let renderer =
  group "renderer"
    [
      group "is each target's renderer or error as its golden states"
        [
          Golden.cases
            ~key:[ "dev"; "device"; "arch" ]
            "renderers.golden" selected_as_golden;
        ];
      prop "is made for the target it is given"
        ~examples:
          [
            (target_of_string "PCI:1+AMD:HIP:gfx942", None);
            (target_of_string "CPU:X86:x86_64,x86-64-v3", Some false);
            (target_of_string "CPU:CLANG:x86_64,x86-64-v3", None);
            (target_of_string "CPU::x86_64,x86-64-v3", None);
            (target_of_string "CPU::arm64,apple-m1", None);
            (target_of_string "CPU::riscv64,rv64gc,v", None);
            (target_of_string "CPU::x86_64,x86-64-v3", Some true);
            (target_of_string "CPU::arm64,apple-m1", Some true);
            (target_of_string "CPU::riscv64,rv64gc,v", Some true);
            (target_of_string "CPU::x86_64,x86-64", Some false);
            (target_of_string "CUDA::sm_89", Some true);
            (target_of_string "CUDA:NVIDIA:sm_89", None);
            (target_of_string "NV:NVIDIA:sm_89", None);
            (target_of_string "AMD:AMD:gfx1201", None);
          ]
        Gen.(pair gen_placed_target (option bool))
        made_for;
      cases "raises on a name that is no device, naming it"
        ~id:(Printf.sprintf "%S") refused (fun device ->
          raises_match
            (Exn.invalid_arg ~sub:(Printf.sprintf "'%s'" device))
            (fun () -> Device.renderer (on device)));
      cases "has the first that the setting names of a GPU's renderers"
        ~id:(fun (names, target, _) ->
          Printf.sprintf "%s for %s" (String.concat "," names) target)
        preferred prefers;
      cases "raises on a name of the setting that no GPU's renderer has"
        ~id:Fun.id [ "nvidia"; "CLANG" ] (fun name ->
          let names = [ "NVIDIA"; name ] in
          Setting.context
            [ B (Setting.gpu_renderers, names) ]
            (fun () ->
              raises_match
                (Exn.invalid_arg ~sub:(Printf.sprintf "'%s'" name))
                (fun () -> Device.renderer (target_of_string "CUDA::sm_89"))));
      test
        "raises Failure as the renderer does when its compiler's library is \
         missing, keeping no renderer for the target"
        missing_library;
      prop "is made once for each target, whatever the order of the calls"
        ~examples:
          (List.map
             (List.map target_of_string)
             [
               [ "CPU::arm64,apple-m1"; "CPU::arm64,apple-m1" ];
               [ "CPU::arm64,apple-m1"; "CPU::x86_64,x86-64-v3" ];
               [ "CPU:CLANG:arm64,apple-m1"; "CPU::arm64,apple-m1" ];
               [ "CUDA::sm_89"; "NV::sm_89" ];
             ])
        gen_calls one_renderer_per_target;
      stateful ~domains:2 ~steps:4 ~count:20
        "is made once for a target that two domains ask for concurrently"
        [
          command "fresh" (Gen.unit @-> makes fresh_target) (fun () -> ()) fresh;
          command "renderer"
            (fresh_target ^-> judges asked)
            kept_by_the_table ask;
        ];
    ]

let () = exit (run "Tolk.Device" [ renderer ])
