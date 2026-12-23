open Windtrap
open Tolk

let of_string_group =
  group "of_string"
    [
      cases "reads the machine, system, processor, features and tunings:"
        ~id:fst
        [
          ("x86_64,znver2", ("x86_64", "", "znver2", [], []));
          ( "x86_64-windows,x86-64-v3,avx512f,tune=native,-avx2",
            ( "x86_64",
              "windows",
              "x86-64-v3",
              [ "avx512f"; "-avx2" ],
              [ "native" ] ) );
          ("arm64,apple-m1,-neon", ("arm64", "", "apple-m1", [ "-neon" ], []));
          ("riscv64,rv64g,v", ("riscv64", "", "rv64g", [ "v" ], []));
        ]
        (fun (arch, (machine, system, cpu, features, tune)) ->
          let a = Cpu_arch.of_string arch in
          equal string ~msg:"machine" machine a.machine;
          equal string ~msg:"system" system a.system;
          equal string ~msg:"cpu" cpu a.cpu;
          equal (list string) ~msg:"features" features a.features;
          equal (list string) ~msg:"tune" tune a.tune);
      cases "refuses an arch, named:" ~id:fst
        [
          ("x86_64", "'x86_64'");
          ("", "''");
          ("mips,native", "mips");
          ("aarch64,generic", "aarch64");
        ]
        (fun (arch, named) ->
          raises_match (Exn.invalid_arg ~sub:named) (fun () ->
              Cpu_arch.of_string arch));
    ]

let has_feature_group =
  group "has_feature"
    [
      cases "a feature is on iff its last mention enables it:"
        ~id:(fun (arch, f, _) -> arch ^ " " ^ f)
        [
          ("arm64,generic", "fp16", false);
          ("arm64,generic,fp16", "fp16", true);
          ("arm64,generic,fp16,-fp16", "fp16", false);
          ("arm64,generic,-fp16,fp16", "fp16", true);
          ("arm64,generic,fp16,tune=native", "fp16", true);
          ("arm64,apple-m1", "fp16", false);
          ("arm64,native", "fp16", false);
          ("x86_64,x86-64,avx", "avx", true);
          ("x86_64,x86-64,avx,-avx", "avx", false);
        ]
        (fun (arch, f, on) ->
          equal bool on (Cpu_arch.has_feature (Cpu_arch.of_string arch) f));
    ]

let win64_group =
  group "win64"
    [
      cases "is true iff the arch is x86_64's under Windows:" ~id:fst
        [
          ("x86_64-windows,native", true);
          ("x86_64-windows,x86-64-v3,avx", true);
          ("x86_64,native", false);
          ("x86_64-linux,x86-64", false);
          ("arm64-windows,generic", false);
        ]
        (fun (arch, windows) ->
          equal bool windows (Cpu_arch.win64 (Cpu_arch.of_string arch)));
    ]

let register_file arch =
  Option.map
    (fun (r : Renderer.registers) -> (r.count, r.bytes, r.chains))
    (Cpu_arch.registers (Cpu_arch.of_string arch))

let registers_group =
  group "registers"
    [
      cases "are the count, bytes and running values the arch names:" ~id:fst
        [
          ("x86_64,x86-64", Some (16, 16, None));
          ("x86_64,x86-64-v2", Some (16, 16, None));
          ("x86_64,x86-64-v3", Some (16, 32, Some 8));
          ("x86_64,x86-64-v3,tune=native", Some (16, 32, Some 8));
          ("x86_64-windows,x86-64-v3", Some (16, 32, Some 8));
          ("x86_64,x86-64-v4", Some (16, 32, Some 8));
          ("x86_64,znver4", Some (16, 16, None));
          ("x86_64,native", Some (16, 16, None));
          ("x86_64,x86-64,avx", Some (16, 32, None));
          ("x86_64,x86-64,avx2", Some (16, 32, None));
          ("x86_64,x86-64,avx512f", Some (16, 32, Some 8));
          ("x86_64,x86-64,avx,-avx", Some (16, 16, None));
          ("x86_64,x86-64-v4,-avx512f", Some (16, 32, Some 8));
          ("x86_64,x86-64-v4,-avx2", Some (16, 32, Some 8));
          ("x86_64,x86-64-v4,-avx", Some (16, 16, None));
          ("x86_64,x86-64,-avx,avx512f", Some (16, 32, Some 8));
          ("x86_64,znver2,avx,-avx512f", Some (16, 32, None));
          ("x86_64,x86-64,avx10.1", Some (16, 16, None));
          ("x86_64,x86-64-v4,-avx10.1-512", Some (16, 32, Some 8));
          ("x86_64,x86-64,fma", Some (16, 32, Some 8));
          ("x86_64,x86-64,fma,-fma", Some (16, 32, None));
          ("x86_64,x86-64,fma,-avx", Some (16, 16, None));
          ("x86_64,x86-64-v3,-fma", Some (16, 32, None));
          ("arm64,apple-m1", Some (32, 16, None));
          ("arm64,generic,fp16", Some (32, 16, None));
          ("arm64,native", Some (32, 16, None));
          ("riscv64,rv64gc", None);
          ("riscv64,rv64gc,zvl256b", None);
          ("riscv64,rv64gc,v", Some (32, 16, None));
          ("riscv64,rv64gc,v,zvl128b", Some (32, 16, None));
          ("riscv64,rv64gc,v,zvl128b,zvl256b", Some (32, 32, None));
          ("riscv64,rv64gc,v,zvl256b,zvl512b", Some (32, 64, None));
          ("riscv64,rv64gc,v,zvl512b,zvl1024b", Some (32, 64, None));
        ]
        (fun (arch, expected) ->
          equal
            (option (triple int int (option int)))
            expected (register_file arch));
    ]

let () =
  exit
    (run "Tolk.Cpu_arch"
       [ of_string_group; has_feature_group; win64_group; registers_group ])
