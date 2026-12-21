(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Header fields a hostile file sets, whose refusal keeps a load from sizing the
   OCaml heap by them. Rig's budget, which the other suites load under, counts
   Rig's buffers alone: these tests run under a limit of the process's memory,
   so a regression that drops a refusal fails here by name rather than take the
   machine's memory. macOS's limits do not bound allocations, so the tests skip
   there. The files come from gen/generate.py. *)

open Windtrap
open Io_support
module H = Nx_io.Hdf5

(* Room past what the process holds at its start, as test_widths gives. *)
let room = 2_000_000_000

(* The outcome of the limit, which [run]'s workers set at their start. *)
let limit = ref 0

let limited f () =
  if !limit <> 0 then
    skip ~reason:(Printf.sprintf "no limit of the memory: error %d" !limit) ();
  f ()

let dataset file path =
  let file = fixture file in
  let ds =
    snd (Nx_io_unix.load file Nx_io.Hdf5.decode |> Result.error_to_failure)
  in
  List.find (fun d -> H.path d = path) ds

let gguf =
  group "Gguf.decode"
    [
      (* The counts of keys and of arrays, and every length the header states,
         among the bytes flipped. *)
      test "any header byte flipped loads or fails"
        (limited (fun () ->
             let path = fixture "hostile.gguf" in
             equal ~msg:"the file's keys" int 4
               (List.length
                  (Nx_io.Gguf.metadata
                     (Nx_io_unix.load path Nx_io.Gguf.decode
                     |> Result.error_to_failure)));
             flips_load_or_fail Nx_io.Gguf.decode ~upto:300 (read path)));
    ]

let npz =
  group "Npz.decode"
    [
      test
        "a deflated entry that declares more data than deflate can expand to \
         fails"
        (limited (fun () ->
             let s = read (fixture "unaligned.npz") in
             (* The uncompressed size of the local and the central header. *)
             let b = Bytes.of_string s in
             Bytes.set_int32_le b (byte_offset s "PK\003\004" + 22) 0x40000000l;
             Bytes.set_int32_le b (byte_offset s "PK\001\002" + 24) 0x40000000l;
             let path = file (Bytes.to_string b) in
             fails ~path ~naming:"declares more data" (fun () ->
                 Nx_io_unix.load path Nx_io.Npz.decode)));
    ]

let pytorch =
  group "Pytorch.decode"
    [
      cases "byte counts that pass an int's range are refused" ~id:fst
        [
          ("an offset times a dtype's width", ("pt_offset_overflow.pt", "past"));
          ( "a storage's count times its width",
            ("pt_count_overflow.pt", "more bytes") );
        ]
        (fun (_, (name, naming)) ->
          limited
            (fun () ->
              let path = fixture name in
              fails ~path ~naming (fun () ->
                  Nx_io_unix.load path Nx_io.Pytorch.decode))
            ());
    ]

(* A file whose root group's symbol table holds [entries], over [heap]. *)
let symbols heap entries =
  let table, tail = hdf5_symbols ~at:hdf5_tail heap entries in
  file (hdf5_file ~tail [ table ])

let hdf5 =
  group "Hdf5"
    [
      test "links whose names overlap in their heap are refused"
        (limited (fun () ->
             let heap = String.make 1_000_000 'a' ^ "\000" in
             let entries = Array.init 20_000 (fun i -> (i, `Hard hdf5_root)) in
             let path = symbols heap entries in
             fails ~path ~naming:"overlap" (fun () ->
                 Nx_io_unix.load path Nx_io.Hdf5.decode)));
      test "soft links that share one path in their heap load"
        (limited (fun () ->
             let links = 20_000 in
             let names =
               String.concat "" (List.init links (Printf.sprintf "%07d\000"))
             in
             let heap = names ^ String.make 1_000_000 'a' ^ "\000" in
             let entries =
               Array.init links (fun i -> (8 * i, `Soft (8 * links)))
             in
             let gs, _ =
               Nx_io_unix.load (symbols heap entries) Nx_io.Hdf5.decode
               |> Result.error_to_failure
             in
             equal (list string) [ "/" ] (List.map H.Group.path gs)));
      test "a chain of 400,000 soft links in one group loads"
        (limited (fun () ->
             (* Each link's path is the next one's name; the last leads to the
                root. A search of the links for each name passes a test's time
                limit: 150,000 took 89 s. *)
             let links = 400_000 in
             let heap =
               String.concat "" (List.init links (Printf.sprintf "%07d\000"))
             in
             let entries =
               Array.init links (fun i ->
                   let last = i = links - 1 in
                   (8 * i, if last then `Hard hdf5_root else `Soft (8 * (i + 1))))
             in
             let gs, _ =
               Nx_io_unix.load (symbols heap entries) Nx_io.Hdf5.decode
               |> Result.error_to_failure
             in
             equal (list string) [ "/" ] (List.map H.Group.path gs)));
      test "a group of a long name and many groups below it loads"
        (limited (fun () ->
             (* The groups' paths take 5 GB in all. *)
             let count = 5_000 and length = 1_000_000 in
             let table below =
               hdf5_symbols ~at:hdf5_tail
                 (String.make length 'a' ^ "\000")
                 [| (0, `Hard below) |]
             in
             let below = hdf5_tail + String.length (snd (table 0)) in
             let at = below + String.length (hdf5_header [ (0x11, "") ]) + 16 in
             let empty = hdf5_header [ link_info ] in
             let groups first =
               hdf5_symbols ~at
                 (String.concat ""
                    (List.init count (Printf.sprintf "%07d\000")))
                 (Array.init count (fun i ->
                      (8 * i, `Hard (first + (i * String.length empty)))))
             in
             let first = at + String.length (snd (groups 0)) in
             let root, table = table below in
             let group, groups = groups first in
             let tail =
               table ^ hdf5_header [ group ] ^ groups
               ^ String.concat "" (List.init count (fun _ -> empty))
             in
             let gs, _ =
               Nx_io_unix.load
                 (file (hdf5_file ~tail [ root ]))
                 Nx_io.Hdf5.decode
               |> Result.error_to_failure
             in
             equal ~msg:"groups" int (count + 2) (List.length gs);
             equal ~msg:"the last one's path" int (length + 9)
               (String.length (H.Group.path (List.nth gs (count + 1))))));
      test "values and chunk of chunks whose bytes pass any integer raise"
        (limited (fun () ->
             let d = dataset "hdf5_damaged.h5" "/h" in
             fails ~path:(fixture "hdf5_damaged.h5") ~naming:"/h: " (fun () ->
                 H.values d);
             fails ~path:(fixture "hdf5_damaged.h5") ~naming:"/h: " (fun () ->
                 H.chunk d)));
      test "rows of windows of more than 2^53 elements are refused"
        (limited (fun () ->
             let d = dataset "hdf5_huge.h5" "/huge" in
             let half = 1 lsl 27 in
             raises_match
               (Exn.invalid_arg
                  ~sub:
                    "Nx_io.Hdf5.rows: the windows hold more than 2^53 elements")
               (fun () -> H.rows d ~row:[| 0; 0 |] ~rows:[| half; half |])));
    ]

let () =
  limit := Nx_limit_support.limit_memory room;
  exit (run "nx.io hostile sizes" [ npz; gguf; pytorch; hdf5 ])
