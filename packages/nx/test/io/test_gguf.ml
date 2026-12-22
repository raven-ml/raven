(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* GGUF. A file's metadata of every value type loads as it was written, and its
   arrays as their bytes as stored, a scalar type at its dtype and a block
   format at uint8 with a row's bytes for its last extent, at any alignment of
   the file; a malformed file is an [Error] naming it, and never anything else.
   A file split into parts joins as the whole file, from any order of its parts,
   a whole file joins to itself, and parts that are not one file's are an
   [Error] naming one. An import refuses a file with an array its function never
   read, naming it. *)

open Windtrap
open Io_support
module Gguf = Nx_io.Gguf

let le n bytes =
  String.init bytes (fun i -> Char.chr ((n lsr (8 * i)) land 0xff))

let le64 n =
  let b = Bytes.create 8 in
  Bytes.set_int64_le b 0 n;
  Bytes.to_string b

let u64 n = le64 (Int64.of_int n)
let gstring s = u64 (String.length s) ^ s

(* [cut s n] is [s] without its last [n] bytes. *)
let cut s n = String.sub s 0 (String.length s - n)

(* [encode v] is the type tag of [v] and its encoding, by the specification's
   table of value types. An empty array is written as one of [UINT8]. *)
let rec encode : Gguf.value -> int * string = function
  | Uint8 n -> (0, le n 1)
  | Int8 n -> (1, le n 1)
  | Uint16 n -> (2, le n 2)
  | Int16 n -> (3, le n 2)
  | Uint32 n -> (4, le n 4)
  | Int32 n -> (5, le n 4)
  | Float32 x -> (6, le (Int32.to_int (Int32.bits_of_float x)) 4)
  | Bool b -> (7, if b then "\001" else "\000")
  | String s -> (8, gstring s)
  | Array a ->
      let tag = if a = [||] then 0 else fst (encode a.(0)) in
      let items = Array.to_list (Array.map (fun v -> snd (encode v)) a) in
      (9, le tag 4 ^ u64 (Array.length a) ^ String.concat "" items)
  | Uint64 n -> (10, le64 n)
  | Int64 n -> (11, le64 n)
  | Float64 x -> (12, le64 (Int64.bits_of_float x))

let kv key v =
  let tag, payload = encode v in
  gstring key ^ le tag 4 ^ payload

let align a n = (n + a - 1) / a * a

(* [laid_out ?magic ?version ?alignment ?stated kvs tensors] is a GGUF file of
   the encoded key-values [kvs] and of [tensors], each a name, a type tag, a
   logical shape and its bytes, with the position in the file of each tensor's
   bytes. Each tensor's data starts on the next multiple of [alignment], and the
   file ends where the last ends. The header gives the tensors the offsets
   [stated], by default those of their data. *)
let laid_out ?(magic = "GGUF") ?(version = 3) ?(alignment = 32) ?stated kvs
    tensors =
  let offsets, _ =
    List.fold_left
      (fun (offsets, next) (_, _, _, data) ->
        let off = align alignment next in
        (off :: offsets, off + String.length data))
      ([], 0) tensors
  in
  let offsets = List.rev offsets in
  let info (name, tag, shape, _) off =
    gstring name
    ^ le (List.length shape) 4
    ^ String.concat "" (List.rev_map u64 shape)
    ^ le tag 4 ^ u64 off
  in
  let header =
    magic ^ le version 4
    ^ u64 (List.length tensors)
    ^ u64 (List.length kvs)
    ^ String.concat "" kvs
    ^ String.concat ""
        (List.map2 info tensors (Option.value stated ~default:offsets))
  in
  let data = Buffer.create 256 in
  List.iter2
    (fun (_, _, _, bytes) off ->
      Buffer.add_string data (String.make (off - Buffer.length data) '\000');
      Buffer.add_string data bytes)
    tensors offsets;
  let start = align alignment (String.length header) in
  ( header
    ^ String.make (start - String.length header) '\000'
    ^ Buffer.contents data,
    List.map (( + ) start) offsets )

let gguf ?magic ?version ?alignment ?stated kvs tensors =
  fst (laid_out ?magic ?version ?alignment ?stated kvs tensors)

(* Metadata of every value type, at the bounds of each. *)
let metadata : (string * Gguf.value) list =
  [
    ("general.architecture", String "llama");
    ("u8", Uint8 255);
    ("i8", Int8 (-128));
    ("u16", Uint16 65535);
    ("i16", Int16 (-32768));
    ("u32", Uint32 0xFFFF_FFFF);
    ("i32", Int32 (-0x8000_0000));
    ("u64", Uint64 (-1L));
    ("i64", Int64 Int64.min_int);
    ("f32", Float32 (-1.5));
    ("f64", Float64 0.1);
    ("true", Bool true);
    ("false", Bool false);
    ("text", String "é🚀\000");
    ("empty text", String "");
    ("tokens", Array [| String "a"; String ""; String "bc" |]);
    ("ids", Array [| Int32 1; Int32 (-2) |]);
    ("empty", Array [||]);
    ("nested", Array [| Array [| Uint8 1 |]; Array [| Uint8 2; Uint8 3 |] |]);
  ]

let q8_0 = 8

(* Tensors, each a name, a type tag, a logical shape and its bytes, with the
   dtype and the shape nx loads it at, and its type. A Q8_0 row of 64 elements
   is two blocks of 34 bytes. An empty tensor has the position of the one after
   it, or the end of the file. *)
let gguf_tensors =
  [
    ("f32", 0, [ 2; 3 ], pattern 24 1, "float32", [| 2; 3 |], Gguf.F32);
    ("f16", 1, [ 3 ], pattern 6 2, "float16", [| 3 |], Gguf.F16);
    ("no row", q8_0, [ 0; 64 ], "", "uint8", [| 0; 68 |], Gguf.Q8_0);
    ("q8_0", q8_0, [ 2; 64 ], pattern 136 3, "uint8", [| 2; 68 |], Gguf.Q8_0);
    ("empty", 0, [ 0; 3 ], "", "float32", [| 0; 3 |], Gguf.F32);
  ]

(* [gguf_layout ?version ?alignment ?shift ()] is the file of [metadata] and
   [gguf_tensors], and the position of each tensor's bytes. With an [alignment],
   the header is longer by [shift] bytes. *)
let gguf_layout ?version ?alignment ?(shift = 0) () =
  let kvs =
    match alignment with
    | None -> metadata
    | Some a ->
        ("general.alignment", Gguf.Uint32 a)
        :: ("shift", String (String.make shift 'x'))
        :: metadata
  in
  laid_out ?version ?alignment
    (List.map (fun (k, v) -> kv k v) kvs)
    (List.map
       (fun (n, tag, shape, data, _, _, _) -> (n, tag, shape, data))
       gguf_tensors)

let gguf_file () = fst (gguf_layout ())

let rec pp_value ppf : Gguf.value -> unit = function
  | Uint8 n -> Format.fprintf ppf "Uint8 %d" n
  | Int8 n -> Format.fprintf ppf "Int8 %d" n
  | Uint16 n -> Format.fprintf ppf "Uint16 %d" n
  | Int16 n -> Format.fprintf ppf "Int16 %d" n
  | Uint32 n -> Format.fprintf ppf "Uint32 %d" n
  | Int32 n -> Format.fprintf ppf "Int32 %d" n
  | Uint64 n -> Format.fprintf ppf "Uint64 %Lu" n
  | Int64 n -> Format.fprintf ppf "Int64 %Ld" n
  | Float32 x -> Format.fprintf ppf "Float32 %h" x
  | Float64 x -> Format.fprintf ppf "Float64 %h" x
  | Bool b -> Format.fprintf ppf "Bool %b" b
  | String s -> Format.fprintf ppf "String %S" s
  | Array a ->
      Format.fprintf ppf "@[<hv 2>Array [|%a|]@]"
        (Format.pp_print_seq
           ~pp_sep:(fun ppf () -> Format.fprintf ppf ";@ ")
           pp_value)
        (Array.to_seq a)

let gguf_value = Testable.structural ~pp:pp_value

(* The tensor types, with their names. *)
let gguf_dtypes =
  Gguf.
    [
      (F32, "F32");
      (F16, "F16");
      (BF16, "BF16");
      (F64, "F64");
      (I8, "I8");
      (I16, "I16");
      (I32, "I32");
      (I64, "I64");
      (Q4_0, "Q4_0");
      (Q4_1, "Q4_1");
      (Q5_0, "Q5_0");
      (Q5_1, "Q5_1");
      (Q8_0, "Q8_0");
      (Q8_1, "Q8_1");
      (Q2_K, "Q2_K");
      (Q3_K, "Q3_K");
      (Q4_K, "Q4_K");
      (Q5_K, "Q5_K");
      (Q6_K, "Q6_K");
      (Q8_K, "Q8_K");
      (IQ2_XXS, "IQ2_XXS");
      (IQ2_XS, "IQ2_XS");
      (IQ3_XXS, "IQ3_XXS");
      (IQ1_S, "IQ1_S");
      (IQ4_NL, "IQ4_NL");
      (IQ3_S, "IQ3_S");
      (IQ2_S, "IQ2_S");
      (IQ4_XS, "IQ4_XS");
      (IQ1_M, "IQ1_M");
      (TQ1_0, "TQ1_0");
      (TQ2_0, "TQ2_0");
      (MXFP4, "MXFP4");
      (NVFP4, "NVFP4");
      (Q1_0, "Q1_0");
      (Q2_0, "Q2_0");
      (F8_E4M3, "F8_E4M3");
      (PTQ1_0, "PTQ1_0");
    ]

let gguf_dtype =
  Testable.make ~equal:( = ) ~pp:(fun ppf d ->
      Format.pp_print_string ppf (List.assoc d gguf_dtypes))

let values =
  group "Gguf.value"
    [
      test
        "metadata of every value type, arrays of strings and of ints among \
         them, loads as it was written" (fun () ->
          let g =
            Nx_io_unix.load (file (gguf_file ())) Nx_io.Gguf.decode
            |> Result.error_to_failure
          in
          equal ~msg:"version" int 3 (Gguf.version g);
          equal (list (pair string gguf_value)) metadata (Gguf.metadata g));
      test "metadata of arrays nested a million deep loads" (fun () ->
          (* Each level is an array of one array: its element type, then its
             count. The innermost is an empty array of uint8. *)
          let n = 1_000_000 in
          let deep =
            gstring "k" ^ le 9 4
            ^ String.concat "" (List.init n (fun _ -> le 9 4 ^ u64 1))
            ^ le 0 4 ^ u64 0
          in
          let g =
            Nx_io_unix.load
              (file (gguf [ deep ] [ ("w", 0, [ 1 ], "abcd") ]))
              Nx_io.Gguf.decode
            |> Result.error_to_failure
          in
          let rec depth d : Gguf.value -> int = function
            | Array [| v |] -> depth (d + 1) v
            | Array [||] -> d + 1
            | _ -> -1
          in
          equal int (n + 1) (depth 0 (List.assoc "k" (Gguf.metadata g))));
    ]

let tensors =
  group "Gguf.tensors and info"
    [
      cases
        "a tensor loads its bytes as stored, at any position in the file, over \
         the file's pages where it is a multiple of its element's size and \
         into memory of its own elsewhere"
        ~id:(fun (v, a, s) ->
          Printf.sprintf "version %d, alignment %s, shift %d" v
            (Option.fold ~none:"default" ~some:string_of_int a)
            s)
        [
          (3, None, 0);
          (2, None, 0);
          (3, Some 64, 0);
          (3, Some 1, 0);
          (3, Some 1, 1);
          (3, Some 1, 2);
          (3, Some 1, 3);
        ]
        (fun (version, alignment, shift) ->
          let contents, positions = gguf_layout ~version ?alignment ~shift () in
          let g =
            Nx_io_unix.load (file contents) Nx_io.Gguf.decode
            |> Result.error_to_failure
          in
          equal ~msg:"version" int version (Gguf.version g);
          List.iter2
            (fun (name, _, shape, data, dtype, shape', ty) position ->
              let (Nx.P x as t) = find (Gguf.tensors g) name in
              equal ~msg:name
                (triple string (array int) string)
                (dtype, shape', data) (stored t);
              let info = Gguf.info name g in
              equal ~msg:"type" gguf_dtype ty info.dtype;
              equal ~msg:"logical shape" (array int) (Array.of_list shape)
                info.shape;
              let size = Int.max 1 (D.bits (Nx.dtype x) / 8) in
              if data <> "" then
                equal ~msg:(name ^ " lies") memory
                  (if position mod size = 0 then Over_file else Own_memory)
                  (memory_of t))
            gguf_tensors positions);
      cases "a scalar type loads at its dtype"
        ~id:(fun (_, tag, ty, _) ->
          Printf.sprintf "%s, tag %d" (List.assoc ty gguf_dtypes) tag)
        [
          ("f32", 0, Gguf.F32, D.Any D.Float32);
          ("f16", 1, Gguf.F16, D.Any D.Float16);
          ("i8", 24, Gguf.I8, D.Any D.Int8);
          ("i16", 25, Gguf.I16, D.Any D.Int16);
          ("i32", 26, Gguf.I32, D.Any D.Int32);
          ("i64", 27, Gguf.I64, D.Any D.Int64);
          ("f64", 28, Gguf.F64, D.Any D.Float64);
          ("bf16", 30, Gguf.BF16, D.Any D.Bfloat16);
          ("f8_e4m3", 43, Gguf.F8_E4M3, D.Any D.Float8_e4m3fn);
        ]
        (fun (name, tag, ty, D.Any dt) ->
          let data = pattern (D.bytes dt 6) 5 in
          let g =
            Nx_io_unix.load
              (file (gguf [] [ (name, tag, [ 2; 3 ], data) ]))
              Nx_io.Gguf.decode
            |> Result.error_to_failure
          in
          equal ~msg:"type" gguf_dtype ty (Gguf.info name g).dtype;
          equal
            (triple string (array int) string)
            (D.name dt, [| 2; 3 |], data)
            (stored (find (Gguf.tensors g) name)));
      (* Each block format's elements and bytes per block, as ggml's
         ggml-common.h lays out its block structures, under its ggml_type
         tag. *)
      cases
        "a block format loads as its rows' bytes, at uint8, and refuses a row \
         of no whole number of blocks"
        ~id:(fun (tag, ty, _, _) ->
          Printf.sprintf "%s, tag %d" (List.assoc ty gguf_dtypes) tag)
        [
          (2, Gguf.Q4_0, 32, 18);
          (3, Gguf.Q4_1, 32, 20);
          (6, Gguf.Q5_0, 32, 22);
          (7, Gguf.Q5_1, 32, 24);
          (8, Gguf.Q8_0, 32, 34);
          (9, Gguf.Q8_1, 32, 36);
          (10, Gguf.Q2_K, 256, 84);
          (11, Gguf.Q3_K, 256, 110);
          (12, Gguf.Q4_K, 256, 144);
          (13, Gguf.Q5_K, 256, 176);
          (14, Gguf.Q6_K, 256, 210);
          (15, Gguf.Q8_K, 256, 292);
          (16, Gguf.IQ2_XXS, 256, 66);
          (17, Gguf.IQ2_XS, 256, 74);
          (18, Gguf.IQ3_XXS, 256, 98);
          (19, Gguf.IQ1_S, 256, 50);
          (20, Gguf.IQ4_NL, 32, 18);
          (21, Gguf.IQ3_S, 256, 110);
          (22, Gguf.IQ2_S, 256, 82);
          (23, Gguf.IQ4_XS, 256, 136);
          (29, Gguf.IQ1_M, 256, 56);
          (34, Gguf.TQ1_0, 256, 54);
          (35, Gguf.TQ2_0, 256, 66);
          (39, Gguf.MXFP4, 32, 17);
          (40, Gguf.NVFP4, 64, 36);
          (41, Gguf.Q1_0, 128, 18);
          (42, Gguf.Q2_0, 64, 18);
          (143, Gguf.PTQ1_0, 128, 28);
        ]
        (fun (tag, ty, elements, bytes) ->
          (* Two rows of three blocks. *)
          let data = pattern (6 * bytes) tag in
          let g =
            Nx_io_unix.load
              (file (gguf [] [ ("w", tag, [ 2; 3 * elements ], data) ]))
              Nx_io.Gguf.decode
            |> Result.error_to_failure
          in
          let info = Gguf.info "w" g in
          equal ~msg:"type" gguf_dtype ty info.dtype;
          equal ~msg:"logical shape" (array int)
            [| 2; 3 * elements |]
            info.shape;
          equal
            (triple string (array int) string)
            ("uint8", [| 2; 3 * bytes |], data)
            (stored (find (Gguf.tensors g) "w"));
          (* A row one element past a whole number of blocks. *)
          rejects
            ~naming:(Printf.sprintf "not of blocks of %d" elements)
            Nx_io.Gguf.decode ~name:"partial block"
            (gguf []
               [ ("w", tag, [ 2; elements + 1 ], pattern (4 * bytes) tag) ]));
      (* 2^53 elements, the most an array has, are 2^53 / 32 blocks of 34 bytes.
         The extent 0 leaves the tensor no byte for the file to lack. *)
      test "a block format's rows of more bytes than an array has are refused"
        (fun () ->
          rejects ~naming:"tensor \"w\": " Nx_io.Gguf.decode ~name:"long rows"
            (gguf [] [ ("w", q8_0, [ 0; Nx_array.Layout.max_numel ], "") ]));
      test "an absent tensor's info fails" (fun () ->
          let g =
            Nx_io_unix.load (file (gguf_file ())) Nx_io.Gguf.decode
            |> Result.error_to_failure
          in
          raises_match (Exn.failure ~sub:"absent") (fun () ->
              Gguf.info "absent" g));
      test "import refuses an array never read, naming it" (fun () ->
          let g =
            Nx_io_unix.load
              (file
                 (gguf [] [ ("a", 0, [ 1 ], "abcd"); ("b", 0, [ 1 ], "efgh") ]))
              Nx_io.Gguf.decode
            |> Result.error_to_failure
          in
          let reads names g =
            List.iter
              (fun n -> ignore (Nx_io.Archive.find n (Gguf.tensors g)))
              names
          in
          equal ~msg:"both read" int 7
            (Gguf.import
               (fun g ->
                 reads [ "a"; "b" ] g;
                 7)
               g);
          raises
            (Failure
               "Nx_io.Archive.import: b: an entry in the archive, never read \
                (1 of 1)") (fun () -> Gguf.import (reads [ "a" ]) g);
          raises
            (Failure
               "Nx_io.Archive.import: a: an entry in the archive, never read \
                (1 of 2)") (fun () ->
              Gguf.import (fun g -> ignore (Gguf.info "a" g, Gguf.info "b" g)) g);
          Gguf.import ~unread:(String.equal "b") (reads [ "a" ]) g);
    ]

let loads =
  group "Gguf.decode"
    [
      test "every proper prefix fails, naming the file" (fun () ->
          prefixes_fail Nx_io.Gguf.decode (gguf_file ()));
      (let one = [ ("w", 0, [ 1 ], "abcd") ] in
       let count n = "GGUF" ^ le 3 4 ^ u64 n ^ u64 0 in
       cases "a malformed file fails, naming it" ~id:fst
         [
           ("an empty file", "");
           ("a bad magic", gguf ~magic:"GGUG" [] one);
           ("version 1", gguf ~version:1 [] one);
           ("version 4", gguf ~version:4 [] one);
           ("a big-endian file", gguf ~version:0x03000000 [] one);
           ("a tensor count past the end", count max_int);
           ("a tensor count's high bit", count (-1));
           ("a key twice", gguf [ kv "k" (Uint8 1); kv "k" (Uint8 2) ] one);
           ("a tensor twice", gguf [] (one @ one));
           ("a tensor with an empty name", gguf [] [ ("", 0, [ 1 ], "abcd") ]);
           ("a value type unknown", gguf [ gstring "k" ^ le 13 4 ^ "\000" ] one);
           ("a bool of 2", gguf [ gstring "k" ^ le 7 4 ^ "\002" ] one);
           ( "a string past the end",
             gguf [ gstring "k" ^ le 8 4 ^ u64 max_int ] one );
           ("a tensor type unknown", gguf [] [ ("w", 4, [ 1 ], "abcd") ]);
           ("a dimension's high bit", gguf [] [ ("w", 0, [ -1 ], "abcd") ]);
           ( "dimensions whose product overflows",
             gguf [] [ ("w", 0, [ 1 lsl 40; 1 lsl 40 ], "abcd") ] );
           ( "an alignment not a power of two",
             gguf ~alignment:24 [ kv "general.alignment" (Uint32 24) ] one );
           ( "an alignment of zero",
             gguf [ kv "general.alignment" (Uint32 0) ] one );
           ( "an alignment not a uint32",
             gguf ~alignment:64 [ kv "general.alignment" (Uint64 64L) ] one );
           ("data cut short", cut (gguf [] one) 1);
         ]
         (fun (name, bytes) -> rejects Nx_io.Gguf.decode ~name bytes));
      cases
        "a tensor anywhere but on the alignment past the one before fails, \
         naming it"
        ~id:fst
        [
          ( "the first after a gap",
            ([ 32; 64 ], {|"a" is at offset 32, not at 0|}) );
          ("the bytes of another", ([ 0; 0 ], {|"b" is at offset 0, not at 32|}));
          ("off the alignment", ([ 0; 4 ], {|"b" is at offset 4, not at 32|}));
          ("a gap", ([ 0; 64 ], {|"b" is at offset 64, not at 32|}));
          ("another order", ([ 32; 0 ], {|"a" is at offset 32, not at 0|}));
        ]
        (fun (name, (stated, naming)) ->
          let tensor n = (n, 0, [ 1 ], "abcd") in
          let whole = gguf ~stated [] [ tensor "a"; tensor "b" ] in
          rejects ~naming Nx_io.Gguf.decode ~name (whole ^ String.make 128 'x'));
    ]

(* Parts *)

let plain =
  List.map
    (fun (n, tag, shape, data, _, _, _) -> (n, tag, shape, data))
    gguf_tensors

let tensor name = List.find (fun (n, _, _, _) -> n = name) plain

(* The keys llama.cpp's gguf-split writes in part [no] of the [count] of a file
   of [tensors] arrays, at the types it writes them (gguf-split.cpp). *)
let split_keys ?(tensors = 0) no count : (string * Gguf.value) list =
  [
    ("split.no", Uint16 no);
    ("split.count", Uint16 count);
    ("split.tensors.count", Int32 tensors);
  ]

(* [part ?version name kvs tensors] is the file of [kvs] and [tensors], decoded
   under [name]. *)
let part ?version name kvs tensors =
  let kvs = List.map (fun (k, v) -> kv k v) kvs in
  Gguf.decode ~name (snd (buffer (gguf ?version kvs tensors)))
  |> Result.error_to_failure

(* The specification's name of part [no] of [count] of the file [base]. *)
let shard base no count =
  Printf.sprintf "%s-%05d-of-%05d.gguf" base (no + 1) count

(* GGUF's integer value types, each with its name. *)
let int_types : (string * (int -> Gguf.value)) array =
  [|
    ("uint8", fun n -> Uint8 n);
    ("int8", fun n -> Int8 n);
    ("uint16", fun n -> Uint16 n);
    ("int16", fun n -> Int16 n);
    ("uint32", fun n -> Uint32 n);
    ("int32", fun n -> Int32 n);
    ("uint64", fun n -> Uint64 (Int64.of_int n));
    ("int64", fun n -> Int64 (Int64.of_int n));
  |]

(* A file's arrays cut into parts: each part's arrays, the order in which the
   parts are given, and for each part the types of its split.no, split.count and
   split.tensors.count, as indices of [int_types]. *)
type cut = {
  groups : (string * int * int list * string) list list;
  order : int list;
  types : (int * int * int) list;
}

let pp_cut ppf c =
  let pp_tensor ppf (name, tag, shape, _) =
    Format.fprintf ppf "%S of type %d and shape [%s]" name tag
      (String.concat "; " (List.map string_of_int shape))
  in
  let pp_part ppf (group, (no, count, total)) =
    let ty i = fst int_types.(i) in
    Format.fprintf ppf "@[<hov 2>[%a]@ with %s, %s and %s keys@]"
      (Format.pp_print_list
         ~pp_sep:(fun ppf () -> Format.fprintf ppf ";@ ")
         pp_tensor)
      group (ty no) (ty count) (ty total)
  in
  Format.fprintf ppf "@[<v>%a@,given in the order %s@]"
    (Format.pp_print_list pp_part)
    (List.combine c.groups c.types)
    (String.concat ", " (List.map string_of_int c.order))

(* The types of drawn arrays, each a type tag with the bytes and the elements of
   a block, a scalar type's block being one element: F32, F16, I8, Q8_0 and
   IQ4_NL. *)
let drawn_types =
  [ (0, 4, 1); (1, 2, 1); (24, 1, 1); (8, 34, 32); (20, 18, 32) ]

(* Cuts of up to four arrays, of up to two rows of up to two blocks of drawn
   bytes, into one to four parts: one in five has no array. *)
let cuts =
  let open Gen in
  let rec each f = function
    | [] -> constant []
    | x :: rest ->
        let* y = f x in
        let+ ys = each f rest in
        y :: ys
  in
  let drawn name =
    let* tag, bytes, elements = of_list drawn_types in
    let* rows = int_range 0 2 in
    let* blocks = int_range 0 2 in
    let+ data = string_of ~size:(constant (rows * blocks * bytes)) char in
    (name, tag, [ rows; blocks * elements ], data)
  in
  let* arrays = frequency [ (1, constant 0); (4, int_range 1 4) ] in
  let* names = permutation entry_names in
  let* tensors = each drawn (List.filteri (fun i _ -> i < arrays) names) in
  let* count = int_range 1 4 in
  let* owners = list ~size:(constant arrays) (int_range 0 (count - 1)) in
  let* order = permutation (List.init count Fun.id) in
  let ty = int_range 0 (Array.length int_types - 1) in
  let+ types = list ~size:(constant count) (triple ty ty ty) in
  let group no = List.filteri (fun i _ -> List.nth owners i = no) tensors in
  { groups = List.init count group; order; types }

(* Every order of [l], whose elements differ. *)
let rec orders = function
  | [] -> [ [] ]
  | l ->
      List.concat_map
        (fun x -> List.map (List.cons x) (orders (List.filter (( <> ) x) l)))
        l

(* [holds kvs tensors g] asserts that [g] is of version 3, of the key-values
   [kvs], and of the arrays of the file of [tensors], unsplit: their names,
   types, logical shapes and bytes. *)
let holds kvs tensors g =
  let whole = part "whole.gguf" [] tensors in
  equal ~msg:"version" int 3 (Gguf.version g);
  equal ~msg:"metadata" (list (pair string gguf_value)) kvs (Gguf.metadata g);
  equal ~msg:"arrays" archive (Gguf.tensors whole) (Gguf.tensors g);
  List.iter
    (fun (name, _, _, _) ->
      let stated = Gguf.info name whole and joined = Gguf.info name g in
      equal ~msg:(name ^ "'s type") gguf_dtype stated.dtype joined.dtype;
      equal
        ~msg:(name ^ "'s logical shape")
        (array int) stated.shape joined.shape)
    tensors

(* [refused ~by ~naming r] asserts that [r] is [Error m], [m] starting with one
   of the names [by] and holding each of [naming]. *)
let refused ~by ~naming = function
  | Ok _ -> fail "not refused"
  | Error m ->
      let starts name = String.starts_with ~prefix:(name ^ ": ") m in
      if not (List.exists starts by) then
        failf "%S starts with none of %s" m (String.concat ", " by);
      List.iter (fun sub -> contains ~sub m) naming

let joins =
  group "Gguf.join"
    [
      prop
        "a file's arrays cut into parts in any way, the parts given in any \
         order with keys of any integer types, join as the file: part 0's \
         version and key-values, and the arrays of the file unsplit"
        (Gen.with_pp pp_cut cuts) (fun c ->
          let count = List.length c.groups in
          let tensors = List.concat c.groups in
          let wide (no, count, total) = no >= 6 || count >= 6 || total >= 6 in
          cover "a file in one part" (count = 1);
          cover "a file of no array" (tensors = []);
          cover "a part of no array among several"
            (count > 1 && List.mem [] c.groups);
          cover "parts given out of their order"
            (c.order <> List.init count Fun.id);
          cover "a key of a 64-bit type" (List.exists wide c.types);
          let keys no =
            let no_type, count_type, total_type = List.nth c.types no in
            let v ty = snd int_types.(ty) in
            [
              ("split.no", v no_type no);
              ("split.count", v count_type count);
              ("split.tensors.count", v total_type (List.length tensors));
            ]
          in
          let parts =
            List.mapi
              (fun no group ->
                let kvs = if no = 0 then metadata else [] in
                part (shard "m" no count) (kvs @ keys no) group)
              c.groups
          in
          Gguf.join (List.map (List.nth parts) c.order)
          |> Result.error_to_failure
          |> holds (metadata @ keys 0) tensors);
      (let whole : (string * (string * Gguf.value) list) list =
         [
           ("no split key", []);
           ( "a count of 0, as in a file gguf-split merged",
             split_keys ~tensors:(List.length plain) 0 0 );
           ( "a count of 1, as in a file gguf-split split into one part",
             split_keys ~tensors:(List.length plain) 0 1 );
           ( "a count of 1 beside the number and the total of no file",
             [
               ("split.no", String "x");
               ("split.count", Uint16 1);
               ("split.tensors.count", Int32 99);
             ] );
           ("a count below 0", [ ("split.count", Int8 (-1)) ]);
         ]
       in
       cases
         "a file that states no split.count, or one below 2, joins to itself, \
          whatever its other keys"
         ~id:fst whole (fun (_, keys) ->
           let kvs = metadata @ keys in
           Gguf.join [ part "w.gguf" kvs plain ]
           |> Result.error_to_failure |> holds kvs plain));
      test "part 0 need not state split.tensors.count" (fun () ->
          let keys no : (string * Gguf.value) list =
            [ ("split.no", Uint16 no); ("split.count", Uint16 2) ]
          in
          let a = part "a.gguf" (keys 0) [ tensor "f32" ] in
          let b = part "b.gguf" (split_keys ~tensors:2 1 2) [ tensor "f16" ] in
          Gguf.join [ a; b ]
          |> Result.error_to_failure
          |> holds (keys 0) [ tensor "f32"; tensor "f16" ]);
      test "a joined array lies over its own part's pages" (fun () ->
          let load keys tensors =
            let kvs = List.map (fun (k, v) -> kv k v) keys in
            Nx_io_unix.load (file (gguf kvs tensors)) Gguf.decode
            |> Result.error_to_failure
          in
          let a = load (split_keys ~tensors:2 0 2) [ tensor "f32" ] in
          let b = load (split_keys ~tensors:2 1 2) [ tensor "f16" ] in
          let g = Gguf.join [ a; b ] |> Result.error_to_failure in
          List.iter
            (fun name ->
              equal ~msg:name memory Over_file
                (memory_of (find (Gguf.tensors g) name)))
            [ "f32"; "f16" ]);
      (let a = "a.gguf" and b = "b.gguf" and c = "c.gguf" in
       let keys = split_keys in
       let no n : string * Gguf.value = ("split.no", Uint16 n) in
       let count n : string * Gguf.value = ("split.count", Uint16 n) in
       let f32 = [ tensor "f32" ] and f16 = [ tensor "f16" ] in
       cases
         "parts that are not one file's are refused, naming a part, the one at \
          fault where one is, and what is wrong"
         ~id:(fun (id, _, _, _) -> id)
         [
           ( "a whole file among parts",
             [ (a, 3, keys 0 2, []); (b, 3, [], []) ],
             [ b ],
             [ "split.count" ] );
           ( "a part without split.no",
             [ (a, 3, keys 0 2, []); (b, 3, [ count 2 ], []) ],
             [ b ],
             [ "split.no" ] );
           ( "a part alone without split.no",
             [ (a, 3, [ count 2 ], []) ],
             [ a ],
             [ "split.no" ] );
           ( "a number that is a string",
             [
               (a, 3, keys 0 2, []);
               (b, 3, [ ("split.no", String "1"); count 2 ], []);
             ],
             [ b ],
             [ "split.no" ] );
           ( "a count that is a float",
             [
               (a, 3, keys 0 2, []);
               (b, 3, [ no 1; ("split.count", Float32 2.) ], []);
             ],
             [ b ],
             [ "split.count" ] );
           ( "a count no int holds",
             [
               (a, 3, keys 0 2, []);
               (b, 3, [ no 1; ("split.count", Uint64 (-1L)) ], []);
             ],
             [ b ],
             [ "split.count" ] );
           ( "two counts",
             [ (a, 3, keys 0 2, []); (b, 3, keys 1 3, []) ],
             [ a; b ],
             [ "split.count"; "2"; "3" ] );
           ( "a number that is its count",
             [ (a, 3, keys 0 2, []); (b, 3, keys 2 2, []) ],
             [ b ],
             [ "split.no"; "2" ] );
           ( "a number below 0",
             [
               (a, 3, keys 0 2, []);
               (b, 3, [ ("split.no", Int8 (-1)); count 2 ], []);
             ],
             [ b ],
             [ "split.no"; "-1" ] );
           ( "a file gguf-split merged among parts",
             [ (a, 3, keys 0 2, []); (b, 3, keys 0 0, []) ],
             [ b ],
             [ "split.count"; "0" ] );
           ( "a file of one part among parts",
             [ (a, 3, keys 0 2, []); (b, 3, keys 1 1, []) ],
             [ b ],
             [ "split.count"; "1" ] );
           ( "a number twice",
             [
               (a, 3, keys 0 3, []); (b, 3, keys 1 3, []); (c, 3, keys 1 3, []);
             ],
             [ b; c ],
             [ "split.no"; "1" ] );
           ( "more parts than the count",
             [
               (a, 3, keys 0 2, []); (b, 3, keys 1 2, []); (c, 3, keys 0 2, []);
             ],
             [ a; c ],
             [ "split.no"; "0" ] );
           ( "a part absent",
             [ (a, 3, keys 0 3, []); (c, 3, keys 2 3, []) ],
             [ a; c ],
             [ "split.no"; "1" ] );
           ( "the last part absent",
             [ (a, 3, keys 0 3, []); (b, 3, keys 1 3, []) ],
             [ a; b ],
             [ "split.no"; "2" ] );
           ( "part 0 absent",
             [ (b, 3, keys 1 3, []); (c, 3, keys 2 3, []) ],
             [ b; c ],
             [ "split.no"; "0" ] );
           ( "one part alone of three",
             [ (c, 3, keys 2 3, []) ],
             [ c ],
             [ "split.no"; "0" ] );
           ( "an array in two parts",
             [
               (a, 3, keys ~tensors:3 0 2, f32 @ f16);
               (b, 3, keys ~tensors:3 1 2, f32);
             ],
             [ a; b ],
             [ "\"f32\"" ] );
           ( "more arrays than part 0 states",
             [
               (a, 3, keys ~tensors:1 0 2, f32); (b, 3, keys ~tensors:2 1 2, f16);
             ],
             [ a ],
             [ "split.tensors.count"; "1"; "2" ] );
           ( "fewer arrays than part 0 states",
             [ (a, 3, keys ~tensors:5 0 2, f32); (b, 3, keys 1 2, f16) ],
             [ a ],
             [ "split.tensors.count"; "5"; "2" ] );
           ( "part 0's split.tensors.count a string",
             [
               ( a,
                 3,
                 [ no 0; count 2; ("split.tensors.count", String "2") ],
                 f32 );
               (b, 3, keys 1 2, f16);
             ],
             [ a ],
             [ "split.tensors.count" ] );
           ( "two versions",
             [
               (a, 3, keys ~tensors:2 0 2, f32); (b, 2, keys ~tensors:2 1 2, f16);
             ],
             [ a; b ],
             [ "2"; "3" ] );
         ]
         (fun (_, parts, by, naming) ->
           let decoded =
             List.map
               (fun (name, version, kvs, tensors) ->
                 part ~version name kvs tensors)
               parts
           in
           List.iter
             (fun order ->
               Gguf.join (List.map (List.nth decoded) order)
               |> refused ~by ~naming)
             (orders (List.init (List.length parts) Fun.id))));
      test "no part raises" (fun () ->
          invalid ~by:"Nx_io.Gguf.join" (fun () -> Gguf.join []));
    ]

let part_names =
  group "Gguf.part_names"
    [
      (* Grok-100B-v1.0-Q4_0-00003-of-00009.gguf is the specification's example
         of a shard's name. *)
      cases
        "a part's file name and keys give every part's file name, and a whole \
         file's its own"
        ~id:(fun (file, _, _) -> file)
        [
          ("model.gguf", None, [ "model.gguf" ]);
          ("m-00001-of-00003.gguf", None, [ "m-00001-of-00003.gguf" ]);
          ( "Grok-100B-v1.0-Q4_0-00003-of-00009.gguf",
            Some (2, 9),
            List.init 9 (fun no -> shard "Grok-100B-v1.0-Q4_0" no 9) );
          ( "models/qwen/m-00001-of-00002.gguf",
            Some (0, 2),
            [
              "models/qwen/m-00001-of-00002.gguf";
              "models/qwen/m-00002-of-00002.gguf";
            ] );
          ("m-00001-of-00001.gguf", Some (0, 1), [ "m-00001-of-00001.gguf" ]);
          ("one.gguf", Some (0, 1), [ "one.gguf" ]);
          ("merged.gguf", Some (0, 0), [ "merged.gguf" ]);
          ( "m-00010-of-00012.gguf",
            Some (9, 12),
            List.init 12 (fun no -> shard "m" no 12) );
          ( "-00002-of-00002.gguf",
            Some (1, 2),
            [ "-00001-of-00002.gguf"; "-00002-of-00002.gguf" ] );
        ]
        (fun (file, split, names) ->
          let keys =
            Option.fold ~none:[] ~some:(fun (no, n) -> split_keys no n) split
          in
          equal (list string) names
            (Gguf.part_names file (part file keys []) |> Result.error_to_failure));
      cases
        "a file name that is not the shard its keys give, or keys that give \
         none, are refused, naming the file"
        ~id:(fun (id, _, _, _) -> id)
        [
          ("no shard", "model.gguf", split_keys 0 2, []);
          ("another part's shard", "m-00002-of-00003.gguf", split_keys 0 3, []);
          ("another count's shard", "m-00001-of-00003.gguf", split_keys 0 2, []);
          ("a shard of fewer digits", "m-1-of-2.gguf", split_keys 0 2, []);
          ("another extension", "m-00001-of-00002.bin", split_keys 0 2, []);
          ( "a shard inside the name",
            "m-00001-of-00002.gguf.part",
            split_keys 0 2,
            [] );
          ( "a count that is a string",
            "m-00001-of-00002.gguf",
            [ ("split.no", Gguf.Uint16 0); ("split.count", Gguf.String "2") ],
            [ "split.count" ] );
          ( "no split.no",
            "m-00001-of-00002.gguf",
            [ ("split.count", Gguf.Uint16 2) ],
            [ "split.no" ] );
          ( "a number that is its count",
            "m-00003-of-00002.gguf",
            split_keys 2 2,
            [ "split.no"; "2" ] );
          ( "more parts than five digits count",
            "m-00001-of-100000.gguf",
            [ ("split.no", Gguf.Uint32 0); ("split.count", Gguf.Uint32 100000) ],
            [ "split.count"; "100000" ] );
        ]
        (fun (_, file, keys, naming) ->
          Gguf.part_names file (part "decoded" keys [])
          |> refused ~by:[ file ] ~naming);
    ]

let () = exit (run "nx.io GGUF" [ values; tensors; loads; joins; part_names ])
