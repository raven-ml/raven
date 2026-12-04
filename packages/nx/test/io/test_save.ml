(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Encoding. Every encoder takes a value of any set, writes its file's bytes to
   a sink and leaves the value's memory to its next donation; a value an encoder
   cannot read raises [Invalid_argument] naming the encoder. *)

open Windtrap
open Io_support

(* The encoders, each of a uint8 value of [shape]: text holds a matrix, every
   other format the image [shape] makes. *)
type save = {
  name : string;
  by : string;  (** The function, as its refusals name it. *)
  shape : int array;
  save : 'd. 'd Nx.uint8_t -> Nx_io.sink -> unit;
}

let image = [| 2; 3; 3 |]

let saves =
  let entry x = Archive.of_list [ ("x", Nx.P x) ] in
  [
    {
      name = "npy";
      by = "Nx_io.Npy.encode";
      shape = image;
      save = Nx_io.Npy.encode;
    };
    {
      name = "npz";
      by = "Nx_io.Npz.encode";
      shape = image;
      save = (fun x -> Nx_io.Npz.encode (entry x));
    };
    {
      name = "safetensors";
      by = "Nx_io.Safetensors.encode";
      shape = image;
      save = (fun x -> Nx_io.Safetensors.encode (entry x));
    };
    {
      name = "text";
      by = "Nx_io.Text.encode";
      shape = [| 2; 9 |];
      save = (fun x -> Nx_io.Text.encode x);
    };
    {
      name = "png";
      by = "Nx_io.Image.encode_png";
      shape = image;
      save = (fun x -> Nx_io.Image.encode_png x);
    };
    {
      name = "jpeg";
      by = "Nx_io.Image.encode_jpeg";
      shape = image;
      save = Nx_io.Image.encode_jpeg;
    };
    {
      name = "tiff";
      by = "Nx_io.Tiff.encode";
      shape = image;
      save = (fun x -> Nx_io.Tiff.encode x);
    };
  ]

let name s = s.name
let numel s = Array.fold_left ( * ) 1 s

(* The host value an encoder writes: its elements are their C-order
   positions. *)
let host s = Nx.create Nx.uint8 s.shape (Array.init (numel s.shape) Fun.id)

(* The bytes [s] writes for [x]. *)
let written s x = Nx_io.to_string (s.save x)

(* Saving *)

let saving =
  group "encoding"
    [
      cases "a value of another set or a host creation encodes" ~id:name saves
        (fun s ->
          let module M = (val Nx.devices [ Nx_support.memory 0 ]) in
          let expected = written s (host s) in
          equal ~msg:"another set" string expected
            (written s (Nx.place M.on (host s)));
          let made =
            Nx.reshape s.shape (Nx.arange Nx.uint8 0 (numel s.shape) 1)
          in
          equal ~msg:"a host creation" string expected (written s made));
      (let device = Nx_support.memory 3 in
       let module Mem = (val Nx.devices [ device ]) in
       (* Values in memory of their own: one made from OCaml data, and one
          computed on a software device, since a placement onto it from the host
          shares the host's memory. *)
       let n = 1 lsl 16 in
       let on_host () = Nx.create Nx.float32 [| n |] (Array.make n 1.) in
       let on_mem () =
         let x = Nx.place Mem.on (on_host ()) in
         Nx.add x (Nx.zeros_like x)
       in
       let donated d make save =
         let saved_then_donated x =
           save x;
           Nx.neg (Nx.donate x)
         in
         let y, grew = grown d make saved_then_donated in
         less ~msg:"no memory of the result's size" int ~than:(4 * n) grew;
         equal (array float_exact) [| -1. |]
           (Nx.to_array (Nx.slice [ Nx.R (0, 1) ] y))
       in
       let npy x = ignore (Nx_io.to_string (Nx_io.Npy.encode x)) in
       let entry x = Archive.of_list [ ("x", Nx.P x) ] in
       let npz x = ignore (Nx_io.to_string (Nx_io.Npz.encode (entry x))) in
       let safetensors x =
         ignore (Nx_io.to_string (Nx_io.Safetensors.encode (entry x)))
       in
       cases "an encoder leaves its value's memory to the value's next donation"
         ~id:fst
         [
           ("npy on the host", fun () -> donated Rig.host on_host npy);
           ("npz on the host", fun () -> donated Rig.host on_host npz);
           ( "safetensors on the host",
             fun () -> donated Rig.host on_host safetensors );
           ("npy on a software device", fun () -> donated device on_mem npy);
         ]
         (fun (_, check) -> check ()));
    ]

(* Sinks *)

exception Sink_raised of int

(* [raising_at k] is a sink that raises [Sink_raised k] at its call [k], from
   0. *)
let raising_at k =
  let i = ref 0 in
  fun _ ->
    if !i = k then raise (Sink_raised k);
    incr i

let calls encode =
  let n = ref 0 in
  encode (fun _ -> incr n);
  !n

let sinks =
  let x = host (List.hd saves) in
  let rows = Nx.dim 0 x in
  let halves =
    List.to_seq [ Nx.slice [ Nx.R (0, 1) ] x; Nx.slice [ Nx.R (1, rows) ] x ]
  in
  let encoders =
    List.map (fun s -> (s.name, fun () -> s.save (host s))) saves
    @ [
        ( "npy in two blocks",
          fun () -> Nx_io.Npy.encode_concat Nx.uint8 (Nx.shape x) halves );
        ( "tiff in Deflate tiles",
          fun () ->
            Nx_io.Tiff.encode ~tile:(16, 16) ~compression:Deflate
              (Nx.create Nx.uint8 [| 40; 40; 1 |]
                 (Array.init 1600 (fun i -> i mod 251))) );
      ]
  in
  group "sinks"
    [
      cases
        "what the sink raises at its first, a middle or its last call passes \
         from the encoder as raised"
        ~id:fst encoders (fun (_, encode) ->
          let n = calls (encode ()) in
          List.iter
            (fun k ->
              raises (Sink_raised k) (fun () -> encode () (raising_at k)))
            (List.sort_uniq compare [ 0; n / 2; n - 1 ]));
    ]

(* [dead s] is a value of [s]'s shape whose donation has ended it. *)
let dead s =
  let x = host s in
  ignore (Nx.neg (Nx.donate x));
  x

(* Errors *)

let errors =
  group "errors"
    [
      (let entries live dead =
         Archive.of_list [ ("a", Nx.P live); ("b", Nx.P dead) ]
       in
       let second save s () =
         Nx_io.to_string (save (entries (host s) (dead s)))
       in
       let npz = List.nth saves 1 and safetensors = List.nth saves 2 in
       cases "a dead value is refused, naming the function" ~id:fst
         (List.map
            (fun s -> (s.name, (s.by, fun () -> written s (dead s))))
            saves
         @ [
             ( "npz, its second entry dead",
               (npz.by, second Nx_io.Npz.encode npz) );
             ( "safetensors, its second entry dead",
               (safetensors.by, second Nx_io.Safetensors.encode safetensors) );
           ])
         (fun (_, (by, save)) -> invalid ~by save));
      cases
        "a traced value, which has no bytes, is refused, naming the function"
        ~id:fst
        (List.map
           (fun s -> (s.name, (s.by, s.shape, fun x -> ignore (written s x))))
           saves)
        (fun (_, (by, shape, save)) ->
          let x = Nx.zeros Nx.uint8 shape in
          traced @@ fun trace -> invalid ~by (fun () -> save (trace x)));
      (let module M = (val Nx.devices [ Nx_support.memory 0 ]) in
       cases
         "a failed check pending on the value's set raises from the encoder as \
          the check raised it"
         ~id:fst
         (List.map
            (fun s -> (s.name, (s.shape, fun x -> ignore (written s x))))
            saves)
         (fun (_, (shape, save)) ->
           let failed = Invalid_argument "test.check: a flag is false" in
           let x = Nx.place M.on (Nx.zeros Nx.uint8 shape) in
           Nx.check Nx.Ptree.unit (Nx.equal_s x 1) () (fun _ () -> failed);
           raises failed (fun () -> save x)));
    ]

let () = exit (run "nx.io encoding" [ saving; sinks; errors ])
