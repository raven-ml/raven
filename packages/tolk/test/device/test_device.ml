open Windtrap
open Tolk

(* Targets *)

let target_of_string s =
  require_ok ~pp:Format.pp_print_string (Helpers.Target.of_string s)

let pp_target = Helpers.Target.pp

(* The target of [device], with no other field: [device] is taken as it is. *)
let on device = { Helpers.Target.empty with device }

(* Renderers *)

let every_device = [ "CPU"; "METAL"; "CUDA"; "NV"; "AMD" ]

(* Each device's first renderer, as device.mli lists them. *)
let own_renderer = function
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
  | "HIP" -> Cstyle.hip
  | name -> failf "no renderer is named %s" name

let pp_renderer ppf (r : Renderer.t) =
  Format.fprintf ppf "%s for %a" r.name pp_target r.target

let renderer_w =
  Testable.make ~pp:pp_renderer ~equal:(fun (r0 : Renderer.t) r1 ->
      r0.name = r1.name && r0.target = r1.target)

let renderer_or_error = result renderer_w string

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

(* The golden's target is the one a DEV setting gives the device. *)
let selected_as_golden cell =
  let target = target_of_string (cell "target") in
  let expected =
    match cell "outcome" with
    | "ok" -> Ok (renderer_named (cell "renderer") target)
    | "no renderer" -> Error (without_hint (cell "error"))
    | "renderer fails" -> Error (message_of_renderer (cell "renderer") target)
    | outcome -> failf "no outcome %s" outcome
  in
  equal renderer_or_error expected (Device.renderer target)

(* Architectures each device's renderer takes, then one it refuses. *)
let arches = function
  | "CPU" ->
      [ "arm64,apple-m1"; "x86_64,x86-64"; "x86_64,x86-64-v3"; "sparc,v9" ]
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
        (3, constant (own_renderer device));
        ( 1,
          of_list ~pp:Format.pp_print_string
            [ "CLANG"; "X86"; "ARM64"; "RISCV64"; "METAL"; "CUDA"; "HIP" ] );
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

let made_for (t : Helpers.Target.t) =
  match Device.renderer t with
  | Error _ -> ()
  | Ok r ->
      cover "a target with an interface has a renderer" (t.interface <> "");
      let name =
        if t.renderer = "" then own_renderer t.device else t.renderer
      in
      equal renderer_w (renderer_named name t) r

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
      equal renderer_or_error (Ok (Cstyle.hip target)) (Device.renderer target)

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

let answer t = Result.map (fun r -> (t, r)) (Device.renderer t)

let one_renderer_per_target calls =
  let pairs =
    pairs (List.filter_map (fun t -> Result.to_option (answer t)) calls)
  in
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
          arch = "x86_64,x86-64";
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

let asked = pair renderer_or_error bool
let fresh_target = abstract "t"

(* Of two renderers that two domains made for one target, the table keeps one,
   and a later call returns it. *)
let kept_by_the_table () = function
  | Ok (r, concurrently) ->
      (* A label, not a cover: calls overlap only when each domain has a
         processor, which a loaded or small machine does not give. On 14 loaded
         cores they overlap in 55-70% of cases. *)
      classify "two domains ask for one target concurrently" concurrently;
      let r : Renderer.t = require_ok ~pp:Format.pp_print_string r in
      equal same
        (require_ok ~pp:Format.pp_print_string (Device.renderer r.target))
        r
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
          (List.map target_of_string
             [ "PCI:1+AMD:HIP:gfx942"; "CPU:X86:x86_64,x86-64-v3" ])
        gen_placed_target made_for;
      cases "raises on a name that is no device, naming it"
        ~id:(Printf.sprintf "%S") refused (fun device ->
          raises_match
            (Exn.invalid_arg ~sub:(Printf.sprintf "'%s'" device))
            (fun () -> Device.renderer (on device)));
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
               [ "CPU::arm64,apple-m1"; "CPU::x86_64,x86-64" ];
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
