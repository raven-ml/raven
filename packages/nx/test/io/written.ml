(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Writes to standard output the HDF5 file of a tree that reaches each form
   Nx_io.Hdf5.encode writes: every dtype it stores, a scalar, an array of
   no element, chunks cut at the array's edges, a chunk deflate does not
   shrink, a chunk B-tree and a group B-tree of two levels, nested groups
   of UTF-8 names, and attributes of arrays and strings. gen/check_written.py
   states the same tree and checks that libhdf5 reads it so. *)

module H = Nx_io.Hdf5

let seven dt = Nx.cast dt (Nx.arange Nx.int32 0 7 1)

(* gen/generate.py's noise, the low byte of each state of Marsaglia's
   xorshift32 from 2463534242. *)
let noise n =
  let mask = 0xffff_ffff and x = ref 2463534242 in
  Nx.create Nx.uint8 [| n |]
    (Array.init n (fun _ ->
         x := !x lxor ((!x lsl 13) land mask);
         x := !x lxor (!x lsr 17);
         x := !x lxor ((!x lsl 5) land mask);
         !x land 0xff))

let types =
  let d name x = (name, H.dataset x) in
  [
    d "int8" (seven Nx.int8);
    d "uint8" (seven Nx.uint8);
    d "int16" (seven Nx.int16);
    d "uint16" (seven Nx.uint16);
    d "int32" (seven Nx.int32);
    d "uint32" (seven Nx.uint32);
    d "int64" (seven Nx.int64);
    d "uint64" (seven Nx.uint64);
    d "float16" (seven Nx.float16);
    d "bfloat16" (seven Nx.bfloat16);
    d "float32" (seven Nx.float32);
    d "float64" (seven Nx.float64);
    d "complex64"
      (Nx.create Nx.complex64 [| 2 |]
         [| { Complex.re = 1.; im = -0.5 }; { re = -2.; im = 4. } |]);
    d "complex128"
      (Nx.create Nx.complex128 [| 2 |]
         [| { Complex.re = 1.; im = -0.5 }; { re = -2.; im = 4. } |]);
    d "bool" (Nx.create Nx.bool [| 3 |] [| true; false; true |]);
  ]

let tree =
  [
    ("types", H.group types);
    ( "scalar",
      H.dataset
        ~attributes:
          [
            ("units", H.String "Jy");
            ("scale", H.Array (Nx.create Nx.float32 [| 2 |] [| 0.5; 2. |]));
          ]
        (Nx.scalar Nx.float64 3.25) );
    ("empty", H.dataset (Nx.zeros Nx.float32 [| 0; 4 |]));
    ( "cube",
      H.dataset ~chunk:[| 8; 7; 5 |]
        (Nx.reshape [| 37; 23; 5 |] (Nx.arange Nx.float32 0 (37 * 23 * 5) 1)) );
    ("noise", H.dataset ~chunk:[| 1024 |] (noise 4096));
    ("long", H.dataset ~chunk:[| 3 |] (Nx.arange Nx.int16 0 1000 1));
    ( "many",
      H.group
        (List.init 300 (fun i ->
             ( Printf.sprintf "m%03d" i,
               H.dataset (Nx.scalar Nx.int32 (Int32.of_int i)) ))) );
    ( "nested",
      H.group
        ~attributes:[ ("empty", H.String "") ]
        [
          ( "é",
            H.group
              [
                ( "日本",
                  H.dataset
                    ~attributes:[ ("ν", H.Array (Nx.scalar Nx.int32 7l)) ]
                    (Nx.create Nx.float64 [| 2 |] [| 1.; 2. |]) );
              ] );
        ] );
  ]

let () =
  Out_channel.set_binary_mode stdout true;
  H.encode
    ~attributes:
      [
        (* A string of a collection's 65536 bytes, which with its headers
           outgrows one: a collection of its own. *)
        ("long", H.String (String.make 65536 'x'));
        ("title", H.String "written by nx.io");
        ("bands", H.Strings { shape = [| 3 |]; strings = [| "g"; "r"; "é" |] });
        (* Strings past a collection's 65536 bytes, whose last ones and the
           other objects' strings go into a collection of the fewest 4096
           bytes, the rest its free space. *)
        ( "words",
          H.Strings
            {
              shape = [| 2800 |];
              strings = Array.init 2800 (Printf.sprintf "w%d");
            } );
      ]
    tree
    (fun b -> Out_channel.output_bigarray stdout b 0 (Bigarray.Array1.dim b));
  Out_channel.flush stdout
