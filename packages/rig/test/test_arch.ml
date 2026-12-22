(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A host's arch: the level of the x86-64 psABI its processor has, from the
   psABI's table "Micro-Architecture Levels", with each feature's CPUID bit
   and the XCR0 state its detection reads from the Intel SDM (vol. 1,
   §5.1.16.1, §12, §14.3, §15.2; vol. 2A, CMPXCHG16B), followed by the features
   past it; arm64's is "arm64" followed by the features the system states, and
   riscv64's "riscv64" by its extensions, with their bits from Linux's
   Documentation/arch/riscv/hwprobe.rst. Each feature stands after a "+", in
   lexicographic order, as ACLE's "Function Multi Versioning" writes them. *)

open Windtrap

external runs_x86 : int -> bool -> bool -> int = "rig_test_runs_x86"
external runs_fp16 : unit -> int = "rig_test_runs_fp16"
external runs_riscv64 : int -> int = "rig_test_runs_riscv64"

let levels = [ "x86-64"; "x86-64-v2"; "x86-64-v3"; "x86-64-v4" ]

type word = Ecx1 | Ebx7 | Ecx7 | Eax7_1 | Ecx81 | Xcr0

(* Each level's features above the baseline: name, word, bit, and the flag
   Linux's /proc/cpuinfo shows for it, if any. Linux shows AVX only while the
   system enables XSAVE, and the AVX-512 features only while XCR0 holds their
   state (Documentation/arch/x86/cpuinfo.rst), so the registers' state has
   no flag of its own. *)
let features =
  [
    ( "x86-64-v2",
      [
        ("CMPXCHG16B", Ecx1, 13, Some "cx16");
        ("LAHF-SAHF", Ecx81, 0, Some "lahf_lm");
        ("POPCNT", Ecx1, 23, Some "popcnt");
        ("SSE3", Ecx1, 0, Some "pni");
        ("SSE4_1", Ecx1, 19, Some "sse4_1");
        ("SSE4_2", Ecx1, 20, Some "sse4_2");
        ("SSSE3", Ecx1, 9, Some "ssse3");
      ] );
    ( "x86-64-v3",
      [
        ("AVX", Ecx1, 28, Some "avx");
        ("AVX2", Ebx7, 5, Some "avx2");
        ("BMI1", Ebx7, 3, Some "bmi1");
        ("BMI2", Ebx7, 8, Some "bmi2");
        ("F16C", Ecx1, 29, Some "f16c");
        ("FMA", Ecx1, 12, Some "fma");
        ("LZCNT", Ecx81, 5, Some "abm");
        ("MOVBE", Ecx1, 22, Some "movbe");
        ("OSXSAVE", Ecx1, 27, None);
        ("XMM state", Xcr0, 1, None);
        ("YMM state", Xcr0, 2, None);
      ] );
    ( "x86-64-v4",
      [
        ("AVX512F", Ebx7, 16, Some "avx512f");
        ("AVX512BW", Ebx7, 30, Some "avx512bw");
        ("AVX512CD", Ebx7, 28, Some "avx512cd");
        ("AVX512DQ", Ebx7, 17, Some "avx512dq");
        ("AVX512VL", Ebx7, 31, Some "avx512vl");
        ("opmask state", Xcr0, 5, None);
        ("ZMM_Hi256 state", Xcr0, 6, None);
        ("Hi16_ZMM state", Xcr0, 7, None);
      ] );
  ]

let all = List.concat_map snd features

(* The features past the levels, by the name an arch gives each, with the level
   whose registers it takes (Intel SDM vol. 1, §14.3.2 and §15.4). *)
let extensions =
  [
    ("avx512vnni", "x86-64-v4", ("AVX512_VNNI", Ecx7, 11, Some "avx512_vnni"));
    ("avxvnni", "x86-64-v3", ("AVX-VNNI", Eax7_1, 4, Some "avx_vnni"));
  ]

(* CPUID.01H:ECX, CPUID.07H.00H:EBX and ECX, CPUID.07H.01H:EAX,
   CPUID.80000001H:ECX and XCR0. *)
type words = {
  ecx1 : int;
  ebx7 : int;
  ecx7 : int;
  eax7_1 : int;
  ecx81 : int;
  xcr0 : int;
}

(* The words of a processor of the features [fs] alone. *)
let words fs =
  List.fold_left
    (fun w (_, word, bit, _) ->
      let b = 1 lsl bit in
      match word with
      | Ecx1 -> { w with ecx1 = w.ecx1 lor b }
      | Ebx7 -> { w with ebx7 = w.ebx7 lor b }
      | Ecx7 -> { w with ecx7 = w.ecx7 lor b }
      | Eax7_1 -> { w with eax7_1 = w.eax7_1 lor b }
      | Ecx81 -> { w with ecx81 = w.ecx81 lor b }
      | Xcr0 -> { w with xcr0 = w.xcr0 lor b })
    { ecx1 = 0; ebx7 = 0; ecx7 = 0; eax7_1 = 0; ecx81 = 0; xcr0 = 0 }
    fs

let arch w =
  Rig.x86_arch ~ecx1:w.ecx1 ~ebx7:w.ebx7 ~ecx7:w.ecx7 ~eax7_1:w.eax7_1
    ~ecx81:w.ecx81 ~xcr0:w.xcr0

(* The level and the features of an arch. *)
let parts arch =
  match String.split_on_char '+' arch with
  | level :: features -> (level, features)
  | [] -> (arch, [])

(* The features of [l] and the levels below it. *)
let up_to l =
  let rec go = function
    | [] -> []
    | (name, fs) :: rest -> if name = l then fs else fs @ go rest
  in
  if l = "x86-64" then [] else go features

let below l =
  let rec go prev = function
    | x :: rest -> if x = l then prev else go x rest
    | [] -> invalid_arg l
  in
  go "x86-64" levels

let named = Testable.make ~pp:Format.pp_print_string ~equal:String.equal

(* The table *)

let exact =
  cases ~id:Fun.id "a processor of exactly a level's features states it"
    levels
  @@ fun l -> equal named l (arch (words (up_to l)))

(* With every feature but one, a processor states the level below that
   feature's: the levels are cumulative. *)
let missing =
  cases
    ~id:(fun (l, (f, _, _, _)) -> l ^ " " ^ f)
    "a processor lacking one feature states the level below it"
    (List.concat_map (fun (l, fs) -> List.map (fun f -> (l, f)) fs) features)
  @@ fun (l, f) ->
  equal named (below l) (arch (words (List.filter (( != ) f) all)))

let held w (_, word, bit, _) =
  let v =
    match word with
    | Ecx1 -> w.ecx1
    | Ebx7 -> w.ebx7
    | Ecx7 -> w.ecx7
    | Eax7_1 -> w.eax7_1
    | Ecx81 -> w.ecx81
    | Xcr0 -> w.xcr0
  in
  (v lsr bit) land 1 = 1

(* The highest level whose features, and those of the levels below it, the
   words hold. *)
let highest w =
  List.fold_left
    (fun found l -> if List.for_all (held w) (up_to l) then l else found)
    "x86-64" levels

let rank l = require_some (List.find_index (String.equal l) levels)

(* The features past [level] that [has] holds of and whose registers a processor
   of [level] has. *)
let past level has =
  List.filter_map
    (fun (name, least, feature) ->
      if rank least <= rank level && has feature then Some name else None)
    extensions

(* Each feature past the levels alone, over the processor that has every
   level's: one of the level it needs states it, and one of the level below does
   not. *)
let extension =
  cases
    ~id:(fun (name, _, _) -> name)
    "a feature past the levels is stated from the level of its registers up"
    extensions
  @@ fun (name, least, feature) ->
  let at l = arch (words (feature :: up_to l)) in
  equal named (least ^ "+" ^ name) (at least);
  equal named (below least) (at (below least))

let both () =
  let fs = List.map (fun (_, _, f) -> f) extensions in
  equal named "x86-64-v4+avx512vnni+avxvnni" (arch (words (fs @ all)));
  equal named "x86-64-v3+avxvnni" (arch (words (fs @ up_to "x86-64-v3")))

(* Processors that have each feature nineteen times in twenty, so that every
   level is drawn, and each feature past them half the time, with any bits
   besides. *)
let processors =
  Gen.(
    map
      (fun (kept, past, noise) ->
        let past = List.filteri (fun i _ -> List.nth past i) extensions in
        let kept = List.filteri (fun i _ -> List.nth kept i) all in
        let w = words (kept @ List.map (fun (_, _, f) -> f) past) in
        {
          ecx1 = w.ecx1 lor (noise land 0xffff_ffff);
          ebx7 = w.ebx7 lor ((noise lsr 8) land 0xffff_ffff);
          ecx7 = w.ecx7 lor ((noise lsr 12) land 0xffff_ffff);
          eax7_1 = w.eax7_1 lor ((noise lsr 20) land 0xffff_ffff);
          ecx81 = w.ecx81 lor ((noise lsr 16) land 0xffff_ffff);
          xcr0 = w.xcr0 lor ((noise lsr 24) land 0xff);
        })
      (triple
         (list ~size:(constant (List.length all))
            (map (fun n -> n > 0) (int_range 0 19)))
         (list ~size:(constant (List.length extensions)) bool)
         (frequency [ (3, constant 0); (1, int_range 0 max_int) ])))

let law =
  prop
    "a processor states the highest level whose features it has, and its \
     features past it"
    processors
  @@ fun w ->
  let level = highest w in
  let features = past level (held w) in
  List.iter (fun x -> cover ~share:0.05 x (level = x)) levels;
  List.iter (fun (x, _, _) -> cover x (List.mem x features)) extensions;
  equal named (String.concat "+" (level :: features)) (arch w)

(* riscv64 *)

(* The extensions rig names, in lexicographic order but for a register's
   lengths. *)
let riscv_names = [ "v"; "zba"; "zbb"; "zfh"; "zfhmin"; "zvfh"; "zvfhmin" ]

(* A host of the extensions [names], whose registers hold [vector_bytes]. *)
let riscv64 ~vector_bytes names =
  let bit = function
    | "zba" -> 3
    | "zbb" -> 4
    | "zfh" -> 27
    | "zfhmin" -> 28
    | "zvfh" -> 30
    | "zvfhmin" -> 31
    | name -> invalid_arg name
  in
  let extensions =
    List.fold_left (fun w name -> w lor (1 lsl bit name)) 0 names
  in
  Rig.riscv64_arch ~extensions ~vector_bytes

let riscv_stated =
  cases
    ~id:(fun (names, bytes, _) ->
      String.concat " " (names @ [ Printf.sprintf "%d bytes" bytes ]))
    "a processor states its extensions, those they include and the lengths its \
     registers reach"
    [
      ([], 0, "riscv64");
      ([ "zba"; "zbb" ], 0, "riscv64+zba+zbb");
      ([ "zfhmin" ], 0, "riscv64+zfhmin");
      ([ "zfh" ], 0, "riscv64+zfh+zfhmin");
      ([ "zvfh"; "zvfhmin" ], 0, "riscv64");
      ([], 16, "riscv64+v");
      ([ "zvfhmin" ], 16, "riscv64+v+zvfhmin");
      ([ "zvfh" ], 32, "riscv64+v+zfhmin+zvfh+zvfhmin+zvl256b");
      ([ "zba" ], 64, "riscv64+v+zba+zvl256b+zvl512b");
      ([], 128, "riscv64+v+zvl1024b+zvl256b+zvl512b");
    ]
  @@ fun (names, vector_bytes, expected) ->
  equal named expected (riscv64 ~vector_bytes names)

(* Code for one processor runs on another that has its extensions and registers
   at least as long, so shorter registers never bar longer ones. *)
let riscv_runs =
  let extensions =
    Gen.(
      map
        (fun kept ->
          List.filteri (fun i _ -> List.nth kept i) (List.tl riscv_names))
        (list ~size:(constant (List.length riscv_names - 1)) bool))
  in
  (* The two lengths are drawn together, so that neither has V in one case in
     five. *)
  let lengths =
    let length = Gen.of_list [ 0; 16; 32; 64; 128; 8192 ] in
    Gen.(frequency [ (1, constant (0, 0)); (4, pair length length) ])
  in
  prop "a processor runs the code of one it has the extensions and lengths of"
    (Gen.triple extensions extensions lengths)
  @@ fun (names, more, (bytes, longer)) ->
  let all = List.sort_uniq String.compare (names @ more) in
  let host = riscv64 ~vector_bytes:(max bytes longer) all in
  let code = riscv64 ~vector_bytes:bytes names in
  cover "registers longer than the code's" (longer > bytes && bytes > 0);
  cover "a processor without V" (max bytes longer = 0);
  equal ~msg:(code ^ " on " ^ host) bool true (Rig.runs_arch ~arch:host code);
  equal
    ~msg:(host ^ " on " ^ code)
    bool (host = code)
    (Rig.runs_arch ~arch:code host)

(* This machine *)

(* What [uname flag] prints, without its newline: [None] where the system has
   no uname. *)
let uname flag =
  match Unix.open_process_args_in "/usr/bin/uname" [| "uname"; flag |] with
  | exception Unix.Unix_error _ -> None
  | ic -> (
      let out = In_channel.input_all ic in
      match Unix.close_process_in ic with
      | Unix.WEXITED 0 -> Some (String.trim out)
      | _ -> None)

let x86_host () =
  if Rig.instruction_set Rig.host <> "x86_64" then
    skip ~reason:"not an x86-64 host" ()

let host_names () =
  match Rig.instruction_set Rig.host with
  | ("x86_64" | "arm64" | "riscv64") as isa ->
      let level, features = parts (Rig.arch Rig.host) in
      mem string level (if isa = "x86_64" then levels else [ isa ]);
      equal ~msg:"features in lexicographic order, once each" (list string)
        (List.sort_uniq String.compare features)
        features
  | isa -> (
      equal ~msg:"no level or features" string isa (Rig.arch Rig.host);
      (* rig.mli names the set "as Linux's uname gives it": another system's
         uname may name the machine otherwise, as FreeBSD's "riscv" for
         riscv64. *)
      match (uname "-s", uname "-m") with
      | Some "Linux", Some m when isa <> "" ->
          equal ~msg:"Linux's uname" string m isa
      | _ -> ())

let arm64_host () =
  if Rig.instruction_set Rig.host <> "arm64" then
    skip ~reason:"not an arm64 host" ()

let features () = snd (parts (Rig.arch Rig.host))

(* What [sysctl -n name] prints, without its newline: [None] where the
   system has no such parameter or no sysctl. *)
let sysctl name =
  match
    Unix.open_process_args_in "/usr/sbin/sysctl" [| "sysctl"; "-n"; name |]
  with
  | exception Unix.Unix_error _ -> None
  | ic -> (
      let out = In_channel.input_all ic in
      match Unix.close_process_in ic with
      | Unix.WEXITED 0 -> Some (String.trim out)
      | _ -> None)

(* rig reads one feature, fp16, from macOS's hw.optional.arm.FEAT_FP16
   alone, a parameter no other system has: an arm64 host elsewhere has no
   features. *)
let half_arithmetic () =
  arm64_host ();
  let stated = sysctl "hw.optional.arm.FEAT_FP16" = Some "1" in
  equal ~msg:"the features" (list string)
    (if stated then [ "fp16" ] else [])
    (features ())

let runs_features () =
  arm64_host ();
  if not (List.mem "fp16" (features ())) then
    skip ~reason:"the host states no feature this test runs" ();
  match runs_fp16 () with
  | -1 -> skip ~reason:"no child forks here" ()
  | -2 -> fail "the child could not be waited for"
  | status -> equal ~msg:"the child's status" int 0 status

(* Each extension the host's arch names runs, and its registers hold what the
   longest length it names says, or the 16 bytes of V. *)
let runs_extensions () =
  if Rig.instruction_set Rig.host <> "riscv64" then
    skip ~reason:"not a riscv64 host" ();
  let has f = List.mem f (features ()) in
  let rec bytes n =
    if has (Printf.sprintf "zvl%db" (16 * n)) then bytes (2 * n) else n
  in
  let code =
    List.mapi (fun i f -> if has f then 1 lsl i else 0) riscv_names
    |> List.fold_left ( lor ) (bytes 16 lsl 8)
  in
  match runs_riscv64 code with
  | -1 -> skip ~reason:"no child forks here" ()
  | -2 -> fail "the child could not be waited for"
  | status -> equal ~msg:"the child's status" int 0 status

let cpuinfo_flags () =
  let lines =
    try In_channel.with_open_text "/proc/cpuinfo" In_channel.input_lines
    with Sys_error _ -> skip ~reason:"no /proc/cpuinfo" ()
  in
  match List.find_opt (String.starts_with ~prefix:"flags") lines with
  | None -> skip ~reason:"/proc/cpuinfo states no flags" ()
  | Some l -> (
      match String.split_on_char ':' l with
      | [ _; flags ] -> String.split_on_char ' ' (String.trim flags)
      | _ -> fail ("a flags line of another form: " ^ l))

(* Linux states the features it has enabled and supports; a level is the
   highest whose shown features all appear, and a feature past it one that
   does. *)
let matches_linux () =
  x86_host ();
  let flags = cpuinfo_flags () in
  let shown (_, _, _, flag) =
    match flag with None -> true | Some f -> List.mem f flags
  in
  let expected =
    List.fold_left
      (fun e l -> if List.for_all shown (up_to l) then l else e)
      "x86-64" levels
  in
  equal named
    (String.concat "+" (expected :: past expected shown))
    (Rig.arch Rig.host)

(* Each instruction of the host's level, of those below it and of its features
   past it runs. *)
let runs_its_code () =
  x86_host ();
  let level, features = parts (Rig.arch Rig.host) in
  let has f = List.mem f features in
  match runs_x86 (rank level) (has "avxvnni") (has "avx512vnni") with
  | -1 -> skip ~reason:"no child forks here" ()
  | -2 -> fail "the child could not be waited for"
  | status -> equal ~msg:"the child's status" int 0 status

let software () =
  let d = require_ok ~pp:Format.pp_print_string (Rig.software "arch:software") in
  equal (pair string string)
    (Rig.arch Rig.host, Rig.instruction_set Rig.host)
    (Rig.arch d, Rig.instruction_set d)

let io () =
  let d = require_ok ~pp:Format.pp_print_string (Rig.open_io "arch:io") in
  equal string "" (Rig.arch d)

let () =
  exit
    (run "rig.arch"
       [
         group "arch"
           [
             test "the host's names its instruction set and its level"
               host_names;
             test "the host's is the level and features Linux's flags show"
               matches_linux;
             test "the host runs each instruction of its level and features"
               runs_its_code;
             test "the host's states the half arithmetic macOS lists"
               half_arithmetic;
             test "the host runs the half arithmetic its arch states"
               runs_features;
             test "the host runs each extension its riscv64 arch names"
               runs_extensions;
             test "a software device's is the host's" software;
             test "an io device's is empty" io;
           ];
         group "x86_arch"
           [
             exact;
             missing;
             extension;
             test "features are stated in lexicographic order" both;
             law;
           ];
         group "riscv64_arch" [ riscv_stated; riscv_runs ];
       ])
