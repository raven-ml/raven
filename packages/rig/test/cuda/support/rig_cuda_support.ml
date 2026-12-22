(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* CUDA, as the capability finds it *)

external bind_symbols : nativeint array -> unit = "rig_cuda_test_bind"
external current : unit -> nativeint = "rig_cuda_test_current"
external locked : int -> bool = "rig_cuda_test_locked"
external attribute : int -> int = "rig_cuda_test_attribute"
external register : int -> int -> unit = "rig_cuda_test_register"
external unregister : int -> unit = "rig_cuda_test_unregister"
external free_memory : unit -> int = "rig_cuda_test_free_memory"
external loaded_c : nativeint -> int * int = "rig_cuda_test_loaded"
external context_flags : unit -> int = "rig_cuda_test_context_flags"
external limit_shared : int -> int -> unit = "rig_cuda_test_limit_shared"
external set_context_flags : int -> unit = "rig_cuda_test_set_context_flags"

let functions_loaded f = loaded_c (Nativeint.of_int f)

(* The GPU *)

let bind g =
  let symbol = (Rig_cuda.capability g).symbol in
  bind_symbols
    (Array.map
       (fun n -> Option.get (symbol n))
       [|
         "cuLaunchKernel";
         "cuCtxGetCurrent";
         "cuDevicePrimaryCtxRetain";
         "cuCtxPushCurrent_v2";
         "cuCtxPopCurrent_v2";
         "cuMemHostGetDevicePointer_v2";
         "cuDeviceGetAttribute";
         "cuMemcpyDtoH_v2";
         "cuMemcpyHtoD_v2";
         "cuMemHostRegister_v2";
         "cuMemHostUnregister";
         "cuMemGetInfo_v2";
         "cuFuncSetAttribute";
         "cuFuncIsLoaded";
         "cuFuncGetModule";
         "cuModuleGetFunctionCount";
         "cuModuleEnumerateFunctions";
         "cuCtxSynchronize";
         "cuDevicePrimaryCtxGetState";
         "cuDevicePrimaryCtxSetFlags_v2";
       |])

module D = Rig_cuda

(* Whether CUDA_VISIBLE_DEVICES leaves CUDA a GPU: unset, or a list whose first
   entry is an index or a GPU's UUID. CUDA ignores the entries from the first it
   cannot read on, so an empty list, or one of -1, hides every GPU. *)
let visible () =
  match Sys.getenv_opt "CUDA_VISIBLE_DEVICES" with
  | None -> true
  | Some list -> (
      let first = String.trim (List.hd (String.split_on_char ',' list)) in
      String.starts_with ~prefix:"GPU-" first
      || String.starts_with ~prefix:"MIG-" first
      || match int_of_string_opt first with Some i -> i >= 0 | None -> false)

include Rig_gpu_support.Make (struct
  module D = Rig_cuda

  let class_ = "CUDA"
  let present () = Rig_gpu_support.nvidia_files () && visible ()

  let open_ ~word =
    let g = (Rig_cuda.gpu 0).make ~word in
    Result.iter bind g;
    g
end)

(* Memory *)

external read_gpu : nativeint -> int -> string = "rig_cuda_test_read_gpu"
external write_gpu : nativeint -> string -> unit = "rig_cuda_test_write_gpu"
external stall_c : int -> int -> int -> unit = "rig_cuda_test_stall"

let stall spin ~flag ~ns = stall_c spin flag ns

(* C calls *)

type arg =
  (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t

external failing_arg : int -> arg = "rig_cuda_test_failing"
external failing_c_call : unit -> nativeint = "rig_cuda_test_failing_c_call"
external context_arg : unit -> arg = "rig_cuda_test_context"
external context_c_call : unit -> nativeint = "rig_cuda_test_context_c_call"
external seen_arg : arg -> nativeint = "rig_cuda_test_seen"
external spinning_arg : int -> int -> int -> arg = "rig_cuda_test_spinning"
external spinning_c_call : unit -> nativeint = "rig_cuda_test_spinning_c_call"
external data : arg -> int = "rig_cuda_test_data" [@@noalloc]

type c_call = {
  fn : nativeint;
  arg : arg;
  state : Rig.access option;
  keep : Rig_gpu_support.kept;
}

let fn f = f.fn

let parameters f =
  match f.state with
  | None -> String.init (Bigarray.Array1.dim f.arg) (fun i -> f.arg.{i})
  | Some _ ->
      let bytes = Bytes.create 8 in
      Bytes.set_int64_le bytes 0 (Int64.of_int (data f.arg));
      Bytes.to_string bytes

let part d f =
  let fixed =
    match f.state with
    | None -> []
    | Some access ->
        let arg = Rig.Buffer.of_bigarray f.arg in
        [ (Option.get (Rig.Buffer.borrow d arg), access) ]
  in
  let bytes = parameters f in
  let part = Rig.Submission.c_call f.fn ~params:(String.length bytes) in
  let init _ = Some (Rig_gpu_support.c_call_args bytes) in
  {
    Rig_gpu_support.part = (fun _ -> part);
    buffers = [||];
    fixed;
    keep = f.keep;
    init;
  }

let failing ?(bytes = 4) code =
  let short = failing_arg code in
  let arg =
    Bigarray.Array1.init Bigarray.char Bigarray.c_layout
      (Int.max bytes (Bigarray.Array1.dim short))
      (fun i -> if i < Bigarray.Array1.dim short then short.{i} else '\000')
  in
  { fn = failing_c_call (); arg; state = None; keep = Kept () }

let context () =
  {
    fn = context_c_call ();
    arg = context_arg ();
    state = Some Read_write;
    keep = Kept ();
  }

let seen f = seen_arg f.arg

let spinning spin ~flag ~ns =
  {
    fn = spinning_c_call ();
    arg = spinning_arg spin flag ns;
    state = None;
    keep = Kept ();
  }

(* The C entry *)

external submit_c :
  nativeint -> int -> (int * nativeint * string) array -> string option
  = "rig_cuda_test_submit"

let submit_edge g ~v parts =
  let part (queue, f) = (queue, f.fn, parameters f) in
  submit_c (Rig_cuda.facts g).edge v (Array.of_list (List.map part parts))

(* Kernels *)

let fixture ?(dir = "fixtures") f =
  In_channel.with_open_bin (Filename.concat dir f) In_channel.input_all

let loaded : (Rig_cuda.region, Rig_cuda.image) Rig_edge.code -> _ = function
  | Loaded m -> m
  | Place _ -> failwith "a CUDA device asked to place its code"

let kernels ?dir g =
  let m =
    loaded (Result.get_ok (Rig_cuda.image g (fixture ?dir "kernels.ptx")))
  in
  let code name =
    match Rig_cuda.entry m name with
    | Entry e -> e.code
    | Absent | Refused _ | No_memory _ -> invalid_arg ("no kernel " ^ name)
  in
  (m, code)

(* Launches *)

let binary () =
  ( fixture ~dir:"../cuda/fixtures" "kernels.ptx",
    [ "empty"; "double_index"; "spin"; "step"; "fault" ] )

let launch_binary () = Some (fixture ~dir:"../cuda/fixtures" "launch.ptx")
(* [wide] is PTX for sm_70, the first compute capability whose kernels take
   8,192 bytes of parameters. *)
let wide_binary t =
  let arch = (Rig_cuda.facts t.g).arch in
  let major = int_of_string (String.sub arch 3 (String.length arch - 4)) in
  if major < 7 then None
  else Some (fixture ~dir:"../cuda/fixtures" "wide.ptx")
let modules = Rig_gpu_support.loader (fun () -> fst (binary ()))
let launches = Rig_gpu_support.loader (fun () -> Option.get (launch_binary ()))

let launching = Rig_gpu_support.launching

let launch t kernel a b =
  launching (modules t.d) kernel ~params:16 [||] (fun p ->
      Bytes.set_int64_le p 0 (Int64.of_int a);
      Bytes.set_int64_le p 8 (Int64.of_int b))

(* Conformance *)

let second ~word =
  match Rig_cuda.count () with
  | Ok n when n >= 2 -> Some ((Rig_cuda.gpu 1).make ~word)
  | Ok _ | Error _ -> None

(* fixtures/launch.ptx's [copy dst src n] copies [n] 32-bit words, one a
   thread. *)
let copy_words t ~dst ~src =
  let n = Rig.Buffer.length src / 4 in
  let w =
    launching (launches t.d) "copy" ~params:20
      ~groups:((n + 255) / 256)
      ~threads:256
      [| (dst, Rig.Read_write, 0); (src, Rig.Read, 8) |]
      (fun p -> Bytes.set_int32_le p 16 (Int32.of_int n))
  in
  w

(* rig_cuda.mli: "within half the closest round trip of the host's clock [...],
   plus the GPU timer's rate error since the measure, plus half a float step at
   its distance from the reference, half a microsecond within 8 s". The closest
   round trip is the last measure's: over 10 us where another program's work
   holds the GPU through every try, as a reference event waits for the device's
   turn. The timer's rate error, which the interface leaves to the GPU, is taken
   within 10 ppm, twice the 5.8 ppm measured on kimchi's sm_89, over at most the
   time since open. *)
let clock_error t ~since =
  ((Rig_cuda.measure_round_trip t.g + 1) / 2) + 500 + (since / 100_000)

(* rig_cuda.mli: a timed submit that finds the device's last measure 8 s old
   measures again, and [backdate_measure] dates that measure 8 s back. *)
let age t =
  Rig_cuda.backdate_measure t.g;
  true

(* The kernel [spin] holds until its flag, a zero word here, is not 0, or for
   its nanoseconds. *)

let spin t ~ns =
  let flag = Rig_gpu_support.arguments t.d (String.make 8 '\000') in
  launching (modules t.d) "spin" ~params:16
    [| (flag, Rig.Read, 0) |]
    (fun p -> Bytes.set_int64_le p 8 (Int64.of_int ns))
