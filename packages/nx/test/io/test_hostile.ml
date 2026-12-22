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
      (* 4096 float32 arrays over the same 1 MiB, at an alignment of 1 and a
         position no float32 is mapped at: a copy of each takes 4 GiB. *)
      test "arrays that share bytes are refused, whatever they would take"
        (limited (fun () ->
             let count = 4096 and extent = 1 lsl 18 in
             let string s = le_bytes 8 (String.length s) ^ s in
             let array i =
               string (Printf.sprintf "%04d" i)
               ^ le_bytes 4 1 ^ le_bytes 8 extent ^ le_bytes 4 0 ^ le_bytes 8 0
             in
             let header =
               "GGUF" ^ le_bytes 4 3 ^ le_bytes 8 count ^ le_bytes 8 1
               ^ string "general.alignment" ^ le_bytes 4 4 ^ le_bytes 4 1
               ^ String.concat "" (List.init count array)
             in
             equal ~msg:"the data's position" int 1 (String.length header land 3);
             let path =
               Io_support.file (header ^ String.make (4 * extent) 'x')
             in
             fails ~path ~naming:{|"0001" is at offset 0|} (fun () ->
                 Nx_io_unix.load path Nx_io.Gguf.decode)));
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

(* A file whose dataset /d has [rank] axes, of 1 element but the last, of [n],
   in chunks of one int8. One B-tree leaf (FMT3, III.A.1) lists the chunks, all
   stored in the file's first byte, 0x89. *)
let line ~rank n =
  let each w l = String.concat "" (List.map (le_bytes w) l) in
  let along last = List.init rank (fun a -> if a = rank - 1 then last else 0) in
  let ones = List.init (rank + 1) (fun _ -> 1) in
  let dataset leaf =
    hdf5_header
      [
        ( 0x01,
          "\001" ^ le_bytes 1 rank ^ String.make 6 '\000'
          ^ each 8 (List.map (Int.max 1) (along n)) );
        (0x03, "\016\008\000\000" ^ le_bytes 4 1 ^ le_bytes 2 0 ^ le_bytes 2 8);
        (0x05, "\002\002\002\000");
        ( 0x08,
          "\003\002" ^ le_bytes 1 (rank + 1) ^ le_bytes 8 leaf ^ each 4 ones );
      ]
  in
  let table at = hdf5_symbols ~at:hdf5_tail "d\000" [| (0, `Hard at) |] in
  let at = hdf5_tail + String.length (snd (table 0)) in
  let table, tail = table at in
  let key i = le_bytes 4 1 ^ le_bytes 4 0 ^ each 8 (along i) ^ le_bytes 8 0 in
  let leaf =
    "TREE\001\000" ^ le_bytes 2 n ^ hdf5_undefined ^ hdf5_undefined
    ^ String.concat "" (List.init n (fun i -> key i ^ le_bytes 8 0))
    ^ key n
  in
  let dataset = dataset (at + String.length (dataset 0)) in
  file (hdf5_file ~tail:(tail ^ dataset ^ leaf) [ table ])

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
      test "many links of two long names, alike but for their ends, load"
        (limited (fun () ->
             (* To compare the names for each entry passes a test's time
                limit. *)
             let length = 4_000_000 in
             let name last = String.make length 'a' ^ last ^ "\000" in
             let entry i = (i mod 2 * (length + 2), `Hard hdf5_root) in
             let path =
               symbols (name "x" ^ name "y") (Array.init 400_000 entry)
             in
             let gs, _ =
               Nx_io_unix.load path Nx_io.Hdf5.decode |> Result.error_to_failure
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
      test "a header of any number of continuation blocks is read"
        (limited (fun () ->
             (* Each block (FMT3, IV.A.2.q) is of no byte. *)
             let block = (0x10, le_bytes 8 hdf5_root ^ le_bytes 8 0) in
             let messages = link_info :: List.init 200_000 (fun _ -> block) in
             let gs, _ =
               Nx_io_unix.load (file (hdf5_file messages)) Nx_io.Hdf5.decode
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
      test "chunks along the last of many axes are read"
        (limited (fun () ->
             let n = 65_535 in
             let _, ds =
               Nx_io_unix.load (line ~rank:12 n) Nx_io.Hdf5.decode
               |> Result.error_to_failure
             in
             let x =
               H.values (List.hd ds)
               |> Result.error_to_failure |> Nx.unpack Nx.int8
             in
             equal (array int) (Array.make n (-0x77)) (Nx.to_array x)));
      test "values and chunk of chunks whose bytes pass any integer raise"
        (limited (fun () ->
             let d = dataset "hdf5_damaged.h5" "/h" in
             fails ~path:(fixture "hdf5_damaged.h5") ~naming:"/h: " (fun () ->
                 H.values d);
             fails ~path:(fixture "hdf5_damaged.h5") ~naming:"/h: " (fun () ->
                 H.chunk d)));
      test "values of 2^33 chunks never written find no room for the result"
        (limited (fun () ->
             let d = dataset "hdf5_huge.h5" "/huge" in
             raises_match
               (function Rig.Out_of_memory _ -> true | _ -> false)
               (fun () -> H.values d)));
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
