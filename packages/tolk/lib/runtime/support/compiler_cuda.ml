(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

let cuda_targets =
  let machine = List.hd (String.split_on_char '-' C.multiarch) in
  List.concat_map
    (fun pre ->
      List.map
        (fun tgt -> Printf.sprintf "/%s/cuda/targets/%s/lib" pre tgt)
        [ machine ^ "-linux"; "sbsa-linux" ])
    [ "opt"; "usr/local" ]

(* NVRTC's library. *)
let library () = C.findlib ~extra_paths:cuda_targets "nvrtc" [ "nvrtc" ]

(* NVRTC's assembler crashes on some valid sources, so compiles run in processes
   of their own: workers, a C program embedded in the library
   ([compiler_cuda_worker.c]), each serving compiles in turn. *)
let worker = Compiler_worker.v ~name:"nvrtc" Nvrtc_worker.program

(* From version 12.4, NVRTC compiles faster without textures, surfaces and the
   device runtime API, which [minimal] leaves out. *)
let minimal_from = (12, 4)
let minimal = [ "--minimal" ]

(* The worker's request: whether to make PTX, the count then the options, the
   version from which NVRTC is given [minimal], its count and itself,
   NUL-terminated, then the source. *)
let request src ~ptx options =
  let major, minor = minimal_from in
  Compiler_worker.request
    (((if ptx then "1" else "0") :: Compiler_worker.counted options)
    @ string_of_int major :: string_of_int minor
      :: Compiler_worker.counted minimal)
    src

(* The binary goes to a file of its own in the temporary directory, removed once
   [ptxas] and [nvdisasm] have read it. *)
let cuda_disassemble ~ptx arch lib =
  let failed e =
    print_endline
      ("Failed to generate SASS " ^ e
     ^ " Make sure your PATH contains ptxas/nvdisasm binary of compatible \
        version.")
  in
  match Filename.temp_file "tinycuda_" "" with
  | exception Sys_error e -> failed e
  | fn -> (
      Fun.protect ~finally:(fun () ->
          try Sys.remove fn with Sys_error _ -> ())
      @@ fun () ->
      try
        Out_channel.with_open_bin fn (fun oc ->
            output_string oc
              (if ptx then String.drop_last_while (Char.equal '\000') lib
               else lib));
        if ptx then
          ignore (Helpers.system "ptxas" [ "-arch=" ^ arch; "-o"; fn; fn ]);
        print_endline (Helpers.system "nvdisasm" [ fn ])
      with Failure e | Sys_error e -> failed e)

(* NVRTC *)

let nvrtc ?(ptx = true) ?(cache_key = "cuda") arch =
  let nvrtc =
    match library () with
    | Some nvrtc -> nvrtc
    | None -> failwith "failed to load library nvrtc: try setting NVRTC_PATH?"
  in
  let includes =
    match Setting.value Setting.cuda_path with
    | "" ->
        [ "-I/usr/local/cuda/include"; "-I/usr/include"; "-I/opt/cuda/include" ]
    | cuda_path -> [ "-I" ^ Filename.concat cuda_path "include" ]
  in
  let options = ("--gpu-architecture=" ^ arch) :: "--fmad=false" :: includes in
  let compile src =
    match Compiler_worker.call worker nvrtc (request src ~ptx options) with
    | Ok lib -> lib
    | Error e -> raise (Renderer.Compiler.Compile_error e)
  in
  (* NVRTC's library, the worker that runs it, whether it makes PTX, the
     options, and [minimal] with the version from which it is given name a
     binary with its source. *)
  let table () =
    let major, minor = minimal_from in
    let gated =
      Printf.sprintf "%d.%d %s" major minor (String.concat " " minimal)
    in
    let identity =
      String.concat "\n"
        (C.identity nvrtc
         :: Compiler_worker.digest worker
         :: string_of_bool ptx :: options
        @ [ gated ])
    in
    Printf.sprintf "compile_%s_%s_%s" cache_key arch
      (Digest.to_hex (Digest.string identity))
  in
  Renderer.Compiler.v ~cachekey:table
    ~disassemble:(cuda_disassemble ~ptx arch)
    compile
