(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* What a compiled call does where it cannot compile. An operation the compiler
   does not lower is evaluated, to eager's values; the compiler declines nothing
   else, so the programs of two fixed bugs, which ran evaluated, compile to
   eager's bits. A compiler that is missing or broken raises its own failure at
   the call, on the host and on a GPU: the tests tagged no-clang run where
   MACHINE_CODE is 0 and CC names no program, no-nvrtc where no NVRTC is found,
   and broken-nvrtc where NVRTC_PATH names a file that is no library. The tests
   tagged machine-code run where MACHINE_CODE is set and PATH names no
   directory, and gpu-renderers where GPU_RENDERERS names NVIDIA's instructions
   and no NVRTC is found. *)

open Windtrap
open Rune_support
open Witness

let f64 = Nx.float64

(* Evaluated *)

type unlowered =
  | Unlowered :
      string
      * (('v, 's, 'd) Nx.t -> ('w, 'r, 'd) Nx.t)
      * (unit -> ('v, 's, 'd) Nx.t)
      -> unlowered

(* Operations the compiler does not lower, each a function and its argument on
   the host. *)
let unlowered =
  let z () =
    Nx.create Nx.complex64 [| 3 |]
      Complex.[| { re = 1.; im = 2. }; { re = -0.5; im = 0. }; one |]
  in
  [
    Unlowered ("a complex Prod", (fun z -> Nx.prod z), z);
  ]

let evaluated (Unlowered (_, f, x)) =
  let x = x () in
  let eager = codes (f x) in
  let before = Rune.evaluations () in
  let got = codes (Rune.jit' f x) in
  equal ~msg:"evaluated" int 1 (Rune.evaluations () - before);
  equal codes_t eager got

(* Compiled *)

(* [compiled ()], whose calls must compile, none evaluated, has the bits of
   [eager ()]: each program computes exactly ({!Rune} Numerics). *)
let compiles ~eager compiled =
  let want = eager () in
  let before = Rune.evaluations () in
  let got = compiled () in
  Compiled.here ();
  equal ~msg:"evaluated" int 0 (Rune.evaluations () - before);
  equal (list codes_t) want got

(* A compiled call that adds to a total, under reverse mode: its known part
   threads the total's running value. *)
let total_under_grad () =
  Compiled.here ();
  let t = Rune.Total.make () in
  let x = Nx.create f64 [| 3 |] [| 1.; 2.; 3. |] in
  let g x =
    Rune.Total.add t (Nx.sum x);
    Nx.mul x x
  in
  let loss g x =
    let y, total =
      Rune.Total.collect t ~init:(Nx.zeros f64 [||]) (fun () -> g x)
    in
    Nx.add (Nx.sum y) total
  in
  compiles
    ~eager:(fun () -> [ codes (Rune.grad' (loss g) x) ])
    (fun () -> [ codes (Rune.grad' (loss (Rune.jit' g)) x) ])

(* The derivative of a scan whose step gives back its carry: the carry and its
   tangent each store a value into themselves. *)
let scan_carried_back () =
  Compiled.here ();
  let p = Nx.Ptree.(pair tensor tensor) in
  let step c _ = (Nx.neg (Nx.neg c), c) in
  let scanned (c, xs) = Rune.scan' step ~init:c xs in
  let derivative c xs tc txs = Rune.jvp p p scanned (c, xs) (tc, txs) in
  let f =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> tensor @-> tensor @-> returns (pair p p))
      derivative
  in
  let c = Nx.create Nx.float32 [| 2 |] [| 1.5; -2. |] in
  let xs = Nx.create Nx.float32 [| 1; 2 |] [| 0.25; 3. |] in
  let tc = Nx.create Nx.float32 [| 2 |] [| -0.5; 4. |] in
  let txs = Nx.create Nx.float32 [| 1; 2 |] [| 1.; -1. |] in
  let all ((c, ys), (tc, tys)) = List.map codes [ c; ys; tc; tys ] in
  compiles
    ~eager:(fun () -> all (derivative c xs tc txs))
    (fun () -> all (f c xs tc txs))

(* Programs whose kernels have an axis of [n] elements, on which each computes
   exactly: by [jit] if [compiled]. *)

let ramp n =
  Nx.init Nx.float32 [| n |] (fun i -> float_of_int ((i.(0) mod 13) - 6))

let donated ~compiled n =
  let f x = Nx.add_s (Nx.mul x x) 1. in
  if compiled then Rune.jit' f (Nx.donate (ramp n)) else f (ramp n)

let halved c = Nx.add_s (Nx.mul_s c 0.5) 1.

let scanned ~compiled n =
  let trips = Nx.zeros Nx.float32 [| 3 |] in
  let f x = fst (Rune.scan' (fun c _ -> (halved c, c)) ~init:x trips) in
  (if compiled then Rune.jit' f else f) (ramp n)

let iterated ~compiled n =
  let until c = Nx.all (Nx.greater_equal_s c 1.) in
  let f = Rune.iterate' ~max:4 ~until halved in
  (if compiled then Rune.jit' f else f) (ramp n)

let remainders ~compiled n =
  let x =
    Nx.init Nx.int64 [| n |] (fun i ->
        Int64.mul 1234567890123L (Int64.of_int (i.(0) - 7)))
  in
  let f x = Nx.mod_s x 4294967296L in
  Nx.cast Nx.float32 (Nx.div_s ((if compiled then Rune.jit' f else f) x) 256L)

(* Rows of [n], two of which land on one, combined in a donated target. *)
let rows combine ~compiled n =
  let updates = Nx.reshape [| 3; n |] (ramp (3 * n)) in
  let target () = Nx.reshape [| 4; n |] (ramp (4 * n)) in
  let f x i = Nx.scatter ~combine ~axis:0 (Nx.reshape [| 3; 1 |] i) updates x in
  let i = Nx.create Nx.int64 [| 3 |] [| 2L; 0L; 2L |] in
  if compiled then
    let g = Rune.jit Nx.Ptree.(tensor @-> tensor @-> returns tensor) f in
    g (Nx.donate (target ())) i
  else f (target ()) i

let programs =
  List.concat_map
    (fun (name, f) ->
      List.map
        (fun n -> (Printf.sprintf "%s of %d" name n, f, n))
        [ 1; 5; 16; 19; 67; 137; 1027; 2001 ])
    [
      ("a donated step", donated);
      ("a scan's carry", scanned);
      ("an iterated value", iterated);
      ("remainders by 2^32", remainders);
      ("rows set in place", rows Nx.Set);
      ("rows added in place", rows Nx.Add);
    ]

let computes_as_eager (_, f, n) =
  Compiled.here ();
  compiles
    ~eager:(fun () -> [ codes (f ~compiled:false n) ])
    (fun () -> [ codes (f ~compiled:true n) ])

(* Missing compilers *)

let double x = Nx.add x x
let host_x () = Nx.create Nx.float32 [| 4 |] [| 1.; 2.; 3.; 4. |]

(* The program CC names in the no-clang run, which the dune file sets. *)
let missing_clang = "/nonexistent/clang"

let without_clang () =
  if not (Rig.Image.links Rig.host) then
    skip ~reason:"rig links no host code here" ();
  raises_match
    (function
      | Tolk.Renderer.Compiler.Compile_error m ->
          String.includes ~affix:missing_clang m
      | _ -> false)
    (fun () -> Rune.jit' double (host_x ()))

(* An x86-64 or arm64 host writes its programs itself under MACHINE_CODE. *)
let without_a_compiler () =
  if not (List.mem (Rig.instruction_set Rig.host) [ "x86_64"; "arm64" ]) then
    skip ~reason:"no renderer writes this host's instructions" ();
  let x = host_x () in
  let f x = Nx.add x (Nx.sum (Nx.mul x x)) in
  let before = Rune.evaluations () in
  let got = codes (Rune.jit' f x) in
  equal ~msg:"evaluated" int 0 (Rune.evaluations () - before);
  equal codes_t (codes (f x)) got

(* This machine's first GPU and a set of it, where its kernels compile with
   NVRTC. *)
let nvidia =
  lazy
    (match Rig_gpus.first () with
    | Error _ -> None
    | Ok d -> (
        match (Tolk_engine.target d).Tolk.Helpers.Target.device with
        | "CUDA" | "NV" -> Some (d, Nx.devices [ d ])
        | _ -> None))

let on_nvidia () =
  match Lazy.force nvidia with
  | None -> skip ~reason:"no GPU whose kernels compile with NVRTC" ()
  | Some g -> g

let gpu_call (module S : Nx.Devices) () =
  ignore (Rune.jit' double (Nx.place S.on (host_x ())))

(* Where no NVRTC is found, making the GPU's renderer fails; a compiled call
   raises that failure, which names nvrtc. *)
let without_nvrtc () =
  let d, s = on_nvidia () in
  match Tolk_engine.renderer d with
  | _ -> skip ~reason:"NVRTC is on the machine" ()
  | exception Failure why ->
      contains ~sub:"nvrtc" why;
      raises (Failure why) (gpu_call s)

(* Where NVRTC_PATH names a file that is no library, a compile fails, naming
   nvrtc. *)
let broken_nvrtc () =
  let _, s = on_nvidia () in
  raises_match
    (function
      | Tolk.Renderer.Compiler.Compile_error m ->
          String.includes ~affix:"nvrtc" m
      | _ -> false)
    (gpu_call s)

(* tolk writes the instructions of NVIDIA's GPUs of 8.0 to 8.9 itself. *)
let without_gpu_compiler () =
  let d, (module S : Nx.Devices) = on_nvidia () in
  (match Tolk_engine.renderer d with
  | _ -> ()
  | exception Failure why when String.includes ~affix:"capability" why ->
      skip ~reason:why ());
  let x = host_x () in
  let f x = Nx.add x (Nx.sum (Nx.mul x x)) in
  let before = Rune.evaluations () in
  let got = codes (Rune.jit' f (Nx.place S.on x)) in
  equal ~msg:"evaluated" int 0 (Rune.evaluations () - before);
  equal codes_t (codes (f x)) got

let () =
  exit
    (run "Rune.jit where it cannot compile"
       [
         cases "an operation the compiler does not lower is evaluated"
           ~id:(fun (Unlowered (name, _, _)) -> name)
           unlowered evaluated;
         test "a call adding to a total under grad compiles to eager's bits"
           total_under_grad;
         test
           "a jit of jvp of a scan giving back its carry compiles to eager's \
            bits"
           scan_carried_back;
         cases "a kernel of any length compiles to eager's bits"
           ~id:(fun (name, _, _) -> name)
           programs computes_as_eager;
         tag "no-clang"
         @@ test
              "where Clang compiles for the host, a call raises Compile_error \
               naming CC's program"
              without_clang;
         tag "machine-code"
         @@ test "under MACHINE_CODE a call on the host needs no compiler"
              without_a_compiler;
         tag "machine-code"
         @@ cases
              "under MACHINE_CODE a kernel of any length compiles to eager's \
               bits"
              ~id:(fun (name, _, _) -> name)
              programs computes_as_eager;
         tag "no-nvrtc"
         @@ test "a call on a GPU raises the Failure naming nvrtc" without_nvrtc;
         tag "gpu-renderers"
         @@ test "under GPU_RENDERERS a call on a GPU needs no compiler"
              without_gpu_compiler;
         tag "broken-nvrtc"
         @@ test "a call on a GPU raises Compile_error naming nvrtc"
              broken_nvrtc;
       ])
