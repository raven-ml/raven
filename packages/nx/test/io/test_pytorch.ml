(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* PyTorch checkpoints. Files torch 2.15 wrote load as they mean: every dtype,
   views, shared storages and tied weights, protocols 1 to 5, the legacy format,
   a big-endian and a compressed file; so do zip entries whose sizes follow
   their data as APPNOTE lays them out; pickles written here byte by byte load
   as pickletools defines their opcodes, or are refused by the rules
   [Nx_io.Pytorch.decode] states; [Nx_io.Pytorch.tensors] names tensors by their
   paths and refuses what has none. The pt_*.pt files hold the bytes [pattern n
   seed] or small ranges, so their values are stated here. *)

open Windtrap
open Io_support
module Pt = Nx_io.Pytorch

(* Values *)

let rec equal_value (a : Pt.value) (b : Pt.value) =
  match (a, b) with
  | Float x, Float y ->
      Int64.equal (Int64.bits_of_float x) (Int64.bits_of_float y)
  | Complex x, Complex y -> x = y
  | Tensor x, Tensor y -> same_value x y
  | List xs, List ys | Set xs, Set ys -> List.equal equal_value xs ys
  | Dict xs, Dict ys ->
      List.equal
        (fun (k, v) (k', v') -> equal_value k k' && equal_value v v')
        xs ys
  | Tensor _, _ | _, Tensor _ -> false
  | _ -> a = b

let rec pp_value ppf (v : Pt.value) =
  let list ppf =
    Format.pp_print_list
      ~pp_sep:(fun ppf () -> Format.fprintf ppf "; ")
      pp_value ppf
  in
  match v with
  | Null -> Format.fprintf ppf "None"
  | Bool b -> Format.fprintf ppf "%b" b
  | Int i -> Format.fprintf ppf "%d" i
  | Long s -> Format.fprintf ppf "%SL" s
  | Float f -> Format.fprintf ppf "%h" f
  | Complex c -> Format.fprintf ppf "(%h+%hj)" c.re c.im
  | String s -> Format.fprintf ppf "%S" s
  | Bytes s -> Format.fprintf ppf "b%S" s
  | List l -> Format.fprintf ppf "[%a]" list l
  | Set l -> Format.fprintf ppf "{%a}" list l
  | Dict kv ->
      Format.fprintf ppf "{%a}"
        (Format.pp_print_list
           ~pp_sep:(fun ppf () -> Format.fprintf ppf "; ")
           (fun ppf (k, v) -> Format.fprintf ppf "%a: %a" pp_value k pp_value v))
        kv
  | Tensor x -> pp_packed ppf x
  | Global g -> Format.fprintf ppf "<global %s>" g
  | Object o -> Format.fprintf ppf "<object %s>" o

let value = Testable.make ~equal:equal_value ~pp:pp_value

let field k = function
  | Pt.Dict kv -> (
      match List.assoc_opt (Pt.String k) kv with
      | Some v -> v
      | None -> failf "no key %S" k)
  | v -> failf "%a is no dict" pp_value v

let tensor = function
  | Pt.Tensor x -> x
  | v -> failf "%a is no tensor" pp_value v

let f32 shape a = Pt.Tensor (Nx.P (Nx.create Nx.float32 shape a))
let floats n f = Array.init n (fun i -> Float.of_int (f i))

(* Pickles, byte by byte *)

let le n v = String.init n (fun i -> Char.chr ((v lsr (8 * i)) land 0xff))
let str s = "X" ^ le 4 (String.length s) ^ s
let int1 n = "K" ^ le 1 n
let global m n = "c" ^ m ^ "\n" ^ n ^ "\n"
let tuple items = "(" ^ String.concat "" items ^ "t"

let dict entries =
  "}("
  ^ String.concat "" (List.concat_map (fun (k, v) -> [ k; v ]) entries)
  ^ "u"

let odict = global "collections" "OrderedDict" ^ ")R"
let pickle ?(proto = 2) body = "\x80" ^ le 1 proto ^ body ^ "."

let pid ?(cls = "FloatStorage") key n =
  tuple [ str "storage"; global "torch" cls; str key; str "cpu"; int1 n ] ^ "Q"

(* [rebuild key n] is [_rebuild_tensor_v2] of a vector of the [n] elements of
   storage [key]. *)
let rebuild ?(cls = "FloatStorage") ?(hooks = odict) ?(meta = "") key n =
  global "torch._utils" "_rebuild_tensor_v2"
  ^ "(" ^ pid ~cls key n ^ int1 0 ^ int1 n ^ "\x85" ^ int1 1 ^ "\x85" ^ "\x89"
  ^ hooks ^ meta ^ "tR"

(* Zip archives as torch writes them *)

(* Where [zip] states an entry's CRC-32 and sizes: in its local header, or after
   its data in a descriptor, [signed] or not (APPNOTE 4.3.9.3), with sizes of
   [width] bytes each, as torch streams them. A [zip64] entry's records have a
   ZIP64 field holding the local header's offset, as torch writes them past 4
   GiB with 8-byte sizes (4.3.9.2). *)
type sizes =
  | In_header
  | In_descriptor of { zip64 : bool; width : int; signed : bool }

let zip64_field off = le 2 0x0001 ^ le 2 8 ^ le 8 off

(* [zip entries] is a zip archive of [entries], each stored, or [deflated], with
   its data at a multiple of 64 bytes, padded by an extra field as torch pads
   them. [crc] gives each entry's stated CRC-32 from its true one, and
   [declared] the size of its bytes. *)
let zip ?(crc = fun _ c -> c) ?(declared = fun _ n -> n) ?(sizes = In_header)
    ?(deflated = false) entries =
  let method_ = if deflated then 8 else 0 in
  let buf = Buffer.create 4096 in
  let central = Buffer.create 1024 in
  List.iter
    (fun (name, data) ->
      let off = Buffer.length buf in
      let c = crc name (Lz.Crc32.string data) in
      let size = declared name (String.length data) in
      let data = if deflated then Lz.Deflate.encode_string data else data in
      let n = String.length data in
      let zip64 =
        match sizes with In_descriptor d -> d.zip64 | In_header -> false
      in
      let zip64_extra = if zip64 then zip64_field off else "" in
      let used = off + 30 + String.length name + String.length zip64_extra in
      let pad = (64 - (used mod 64)) mod 64 in
      let pad = if pad > 0 && pad < 4 then pad + 64 else pad in
      let extra =
        if pad = 0 then zip64_extra
        else
          zip64_extra ^ le 2 0x4246
          ^ le 2 (pad - 4)
          ^ String.make (pad - 4) '\000'
      in
      let stated = le 4 c ^ le 4 n ^ le 4 size in
      let flags, local, descriptor =
        match sizes with
        | In_header -> (0, stated, "")
        | In_descriptor { width; signed; _ } ->
            ( 0x0808,
              String.make 12 '\000',
              (if signed then "PK\007\008" else "")
              ^ le 4 c ^ le width n ^ le width size )
      in
      let common stated =
        le 2 20 ^ le 2 flags ^ le 2 method_ ^ le 2 0 ^ le 2 0 ^ stated
        ^ le 2 (String.length name)
      in
      Buffer.add_string buf
        ("PK\003\004" ^ common local
        ^ le 2 (String.length extra)
        ^ name ^ extra ^ data ^ descriptor);
      Buffer.add_string central
        ("PK\001\002" ^ le 2 20 ^ common stated
        ^ le 2 (String.length zip64_extra)
        ^ le 2 0 ^ le 2 0 ^ le 2 0 ^ le 4 0
        ^ le 4 (if zip64 then 0xffffffff else off)
        ^ name ^ zip64_extra))
    entries;
  let cd = Buffer.length buf in
  Buffer.add_buffer buf central;
  let n = List.length entries in
  Buffer.add_string buf
    ("PK\005\006" ^ le 2 0 ^ le 2 0 ^ le 2 n ^ le 2 n
    ^ le 4 (Buffer.length central)
    ^ le 4 cd ^ le 2 0);
  Buffer.contents buf

(* [checkpoint p storages] is a torch zip of the pickle [p] and [storages], each
   a key and its bytes. *)
let checkpoint ?crc ?declared ?sizes ?deflated ?byteorder p storages =
  zip ?crc ?declared ?sizes ?deflated
    (("archive/data.pkl", p)
     ::
     (match byteorder with
     | None -> []
     | Some b -> [ ("archive/byteorder", b) ])
    @ List.map (fun (k, b) -> ("archive/data/" ^ k, b)) storages)

let floats_bytes l =
  String.concat ""
    (List.map
       (fun f -> le 4 (Int32.to_int (Int32.bits_of_float f) land 0xffffffff))
       l)

let load s =
  Nx_io_unix.load (file ~suffix:".pt" s) Nx_io.Pytorch.decode
  |> Result.error_to_failure

let load_pickle ?(storages = []) p = load (checkpoint p storages)

let refused ~naming s =
  let path = file ~suffix:".pt" s in
  fails ~path ~naming (fun () -> Nx_io_unix.load path Nx_io.Pytorch.decode)

let four = [ ("0", floats_bytes [ 1.; 2.; 3.; 4. ]) ]

(* Files torch wrote *)

let torch_dtypes =
  (* PyTorch's name, nx's dtype or [None], and the element's bytes. *)
  D.
    [
      ("float64", Some (Any Float64), 8);
      ("float32", Some (Any Float32), 4);
      ("float16", Some (Any Float16), 2);
      ("bfloat16", Some (Any Bfloat16), 2);
      ("int64", Some (Any Int64), 8);
      ("int32", Some (Any Int32), 4);
      ("int16", Some (Any Int16), 2);
      ("int8", Some (Any Int8), 1);
      ("uint8", Some (Any Uint8), 1);
      ("bool", Some (Any Bool), 1);
      ("complex128", Some (Any Complex128), 16);
      ("complex64", Some (Any Complex64), 8);
      ("uint16", Some (Any Uint16), 2);
      ("uint32", Some (Any Uint32), 4);
      ("uint64", Some (Any Uint64), 8);
      ("float8_e4m3fn", Some (Any Float8_e4m3fn), 1);
      ("float8_e5m2", Some (Any Float8_e5m2), 1);
      ("float8_e4m3fnuz", None, 1);
      ("float8_e5m2fnuz", None, 1);
      ("float8_e8m0fnu", None, 1);
      ("float4_e2m1fn_x2", None, 1);
      ("complex32", None, 4);
      ("bits8", None, 1);
      ("bits16", None, 2);
      ("bits1x8", None, 1);
      ("bits2x4", None, 1);
      ("bits4x2", None, 1);
    ]

let views_expected =
  let base = Array.init 24 Float.of_int in
  [
    ("base", f32 [| 4; 6 |] base);
    ("offset", f32 [| 6 |] (floats 6 (fun i -> i + 5)));
    ("transposed", f32 [| 6; 4 |] (floats 24 (fun k -> (k mod 4 * 6) + (k / 4))));
    ("strided", f32 [| 8 |] (floats 8 (fun i -> 1 + (3 * i))));
    ("tied", f32 [| 6; 4 |] base);
    ("expanded", f32 [| 4; 3 |] (floats 12 (fun k -> k mod 3)));
    ("empty", f32 [| 0; 3 |] [||]);
    ("scalar", f32 [||] [| 2.5 |]);
    ("param", f32 [| 2 |] [| 1.; 1. |]);
  ]

let shared_expected =
  let t = Pt.Tensor (Nx.P (Nx.create Nx.int64 [| 2 |] [| 0L; 1L |])) in
  Pt.List [ t; t ]

let meta ~proto : Pt.value =
  let s k = Pt.String k in
  Dict
    [
      (s "none", Null);
      (s "true", Bool true);
      (s "false", Bool false);
      (s "int", Int 7);
      (s "neg", Int (-(1 lsl 40)));
      (s "big", Long "\x00\x00\x00\x00\x00\x00\x00\x00\x40");
      (s "negbig", Long "\x00\x00\x00\x00\x00\x00\x00\x00\xc0");
      (s "float", Float 1.5);
      (s "inf", Float Float.infinity);
      (s "negzero", Float (-0.));
      (s "complex", Complex { re = 1.; im = -2. });
      (s "str", String "\xc3\xa9\xe6\x97\xa5");
      (s "bytes", Bytes "\x00\xff");
      (s "bytearray", Bytes "ab");
      (s "empty_bytes", Bytes "");
      (s "tuple", List [ Int 1; String "a" ]);
      (s "list", List [ Int 1; Int 2 ]);
      (s "set", Set [ Int 3; Int 4 ]);
      (s "frozenset", Set [ Int 5 ]);
      (s "odict", Dict [ (s "a", Int 1) ]);
      (s "counter", Dict [ (s "x", Int 2) ]);
      (s "size", List [ Int 2; Int 3 ]);
      (s "dtype", Global "torch.float32");
      ( s "namespace",
        if proto < 2 then Object "copyreg._reconstructor"
        else Dict [ (s "a", Int 1) ] );
      ( s "keys",
        Dict
          [
            (Int 0, s "zero");
            (Float 1.5, s "half");
            (List [ Int 1; Int 2 ], s "pair");
          ] );
    ]

(* The byte of [s] where the local record of its entry [name] starts, and the
   one where its data does. *)
let local_of s name =
  let rec find i =
    if
      String.sub s i 4 = "PK\003\004"
      && String.sub s (i + 30) (String.length name) = name
    then i
    else find (i + 1)
  in
  find 0

let data_of s name =
  let i = local_of s name in
  i + 30 + String.get_uint16_le s (i + 26) + String.get_uint16_le s (i + 28)

let torch_files =
  group "files torch wrote"
    [
      test "every dtype loads at nx's dtype, or as bytes with an axis of them"
        (fun () ->
          let ckpt =
            Nx_io_unix.load (fixture "pt_dtypes.pt") Nx_io.Pytorch.decode
            |> Result.error_to_failure
          in
          List.iteri
            (fun seed (name, dt, k) ->
              let bytes = pattern (6 * k) seed in
              let bytes =
                if name = "bool" then
                  String.map (fun c -> Char.chr (Char.code c land 1)) bytes
                else bytes
              in
              let expected =
                match dt with
                | Some (D.Any dt) -> (D.name dt, [| 2; 3 |], bytes)
                | None ->
                    ( "uint8",
                      (if k = 1 then [| 2; 3 |] else [| 2; 3; k |]),
                      bytes )
              in
              equal ~msg:name
                (triple string (array int) string)
                expected
                (stored (tensor (field name ckpt))))
            torch_dtypes);
      test "views keep their offsets and strides, over one storage mapped once"
        (fun () ->
          let ckpt =
            Nx_io_unix.load (fixture "pt_views.pt") Nx_io.Pytorch.decode
            |> Result.error_to_failure
          in
          List.iter
            (fun (name, expected) ->
              equal ~msg:name value expected (field name ckpt))
            views_expected;
          equal ~msg:"one tensor twice" value shared_expected
            (field "shared" ckpt);
          equal ~msg:"an aligned stored storage" memory Over_file
            (memory_of (tensor (field "base" ckpt))));
      test
        "views of a storage at an odd address keep their values, over one copy \
         of it" (fun () ->
          let b = placed ~address:1 ~offset:0 (read (fixture "pt_views.pt")) in
          let ckpt =
            Nx_io.Pytorch.decode ~name:"pt_views.pt" b
            |> Result.error_to_failure
          in
          List.iter
            (fun (name, expected) ->
              equal ~msg:name value expected (field name ckpt))
            views_expected;
          let buffer name =
            let (Nx.P x) = tensor (field name ckpt) in
            Nx_array.buffer (Option.get (Nx.Repr.array ~by:"test" x))
          in
          equal ~msg:"base" memory Own_memory
            (memory_of (tensor (field "base" ckpt)));
          equal ~msg:"base and offset share memory" bool true
            (Rig.Buffer.overlaps (buffer "base") (buffer "offset")));
      cases "Python's data loads at protocols 1 to 5" ~id:string_of_int
        [ 1; 2; 3; 4; 5 ] (fun proto ->
          let ckpt =
            Nx_io_unix.load
              (fixture (Printf.sprintf "pt_protocol%d.pt" proto))
              Nx_io.Pytorch.decode
            |> Result.error_to_failure
          in
          equal value (f32 [| 4 |] [| 0.; 1.; 2.; 3. |]) (field "w" ckpt);
          equal value (meta ~proto) (field "meta" ckpt));
      test "the legacy format loads" (fun () ->
          let path = fixture "pt_legacy.pt" in
          let ckpt =
            Nx_io_unix.load path Nx_io.Pytorch.decode |> Result.error_to_failure
          in
          List.iter
            (fun (name, expected) ->
              equal ~msg:name value expected (field name ckpt))
            [
              ("w", f32 [| 4; 6 |] (Array.init 24 Float.of_int));
              ( "t",
                f32 [| 6; 4 |] (floats 24 (fun k -> (k mod 4 * 6) + (k / 4))) );
              ("o", f32 [| 6 |] (floats 6 (fun i -> i + 5)));
              ( "own",
                Pt.Tensor (Nx.P (Nx.create Nx.int64 [| 3 |] [| 0L; 1L; 2L |]))
              );
            ]);
      test "a big-endian file loads swapped, into memory of its own" (fun () ->
          let ckpt =
            Nx_io_unix.load (fixture "pt_big.pt") Nx_io.Pytorch.decode
            |> Result.error_to_failure
          in
          equal value (f32 [| 2 |] [| 1.5; -2. |]) (field "f" ckpt);
          equal value
            (Pt.Tensor
               (Nx.P (Nx.create Nx.complex64 [| 1 |] [| { re = 1.; im = 2. } |])))
            (field "c" ckpt);
          equal value
            (Pt.Tensor (Nx.P (Nx.create Nx.int16 [| 2 |] [| 1; -2 |])))
            (field "i" ckpt);
          equal memory Own_memory (memory_of (tensor (field "f" ckpt))));
      test "compressed storages load into memory of their own" (fun () ->
          let ckpt =
            Nx_io_unix.load (fixture "pt_deflated.pt") Nx_io.Pytorch.decode
            |> Result.error_to_failure
          in
          List.iter
            (fun (name, expected) ->
              equal ~msg:name value expected (field name ckpt))
            views_expected;
          equal memory Own_memory (memory_of (tensor (field "base" ckpt))));
      test
        "a storage one tensor reads is its own, and one several read is shared"
        (fun () ->
          let path = fixture "pt_deflated.pt" in
          let load name () =
            Nx.unpack Nx.float32
              (tensor
                 (field name
                    (Nx_io_unix.load path Nx_io.Pytorch.decode
                    |> Result.error_to_failure)))
          in
          let donated x = Nx.neg (Nx.donate x) in
          let _, grew = grown Rig.host (load "param") donated in
          less ~msg:"param's donation writes in place" int ~than:8 grew;
          let _, grew = grown Rig.host (load "base") donated in
          less ~msg:"base's donation writes new memory" int ~than:grew 95);
      test "a file written with CRCs off loads, its CRCs 0" (fun () ->
          let path = fixture "pt_nocrc.pt" in
          let s = read path in
          let rec cd i =
            if String.sub s i 4 = "PK\001\002" then i else cd (i + 1)
          in
          equal ~msg:"the first entry's CRC" int 0
            (String.get_int32_le s (cd 0 + 16) |> Int32.to_int);
          equal value
            (f32 [| 4 |] [| 0.; 1.; 2.; 3. |])
            (field "w"
               (Nx_io_unix.load path Nx_io.Pytorch.decode
               |> Result.error_to_failure)));
      test "a whole module loads as an opaque value" (fun () ->
          equal value (Object "torch.nn.modules.linear.Linear")
            (Nx_io_unix.load (fixture "pt_module.pt") Nx_io.Pytorch.decode
            |> Result.error_to_failure));
      (let model ckpt = Pt.tensors (Option.get (Pt.find [ "model" ] ckpt)) in
       let weight = f32 [| 1; 4 |] [| 0.; 1.; 2.; 3. |] in
       let load name =
         Nx_io_unix.load (fixture name) Nx_io.Pytorch.decode
         |> Result.error_to_failure
       in
       let scalar = Pt.Object "numpy._core.multiarray.scalar" in
       let options = Pt.Dict [ (String "lr", Float 0.5) ] in
       let key k = Pt.Dict [ (k, Int 1) ] in
       cases "a state dict loads, whatever lies beside it"
         ~id:(fun (name, _) -> name)
         [
           ("numpy_scalars", Pt.List [ scalar; scalar ]);
           ("itself", Object "types.SimpleNamespace");
           ("vars", List [ options; options ]);
           ("module", Object "torch.nn.modules.linear.Linear");
           ("enum_key", key (Object "http.HTTPStatus"));
           ("numpy_key", key scalar);
           ("path_key", key (Object "pathlib._local.PurePosixPath"));
           ("nan_key", key (Float (Int64.float_of_bits 0x7ff8000000000000L)));
           ("conj", Object "torch._utils._rebuild_tensor_v2");
         ]
         (fun (name, beside) ->
           let ckpt = load ("pt_beside_" ^ name ^ ".pt") in
           equal (list string) [ "weight" ] (Archive.names (model ckpt));
           equal value weight (Tensor (find (model ckpt) "weight"));
           equal value beside (field "beside" ckpt)));
      test
        "a Parameter, a tensor and a Buffer with Python attributes load as \
         tensors" (fun () ->
          equal value
            (Dict
               [
                 (String "weight", f32 [| 1; 4 |] [| 0.; 1.; 2.; 3. |]);
                 (String "scale", f32 [| 1 |] [| 2. |]);
                 (String "mean", f32 [| 1 |] [| 3. |]);
               ])
            (Nx_io_unix.load (fixture "pt_attributes.pt") Nx_io.Pytorch.decode
            |> Result.error_to_failure));
      cases "a tensor with attributes that torch builds otherwise is an object"
        ~id:fst
        [
          ( "a tensor of a class of its own",
            ( global "torch._utils" "_rebuild_tensor",
              global "m" "Image",
              tuple [ pid "0" 4; int1 0; int1 4 ^ "\x85"; int1 1 ^ "\x85" ] ) );
          ( "a sparse tensor",
            ( global "torch._utils" "_rebuild_sparse_tensor",
              global "torch" "Tensor",
              ")" ) );
          ( "a call that makes no tensor",
            (global "builtins" "set", global "torch" "Tensor", "]\x85") );
        ]
        (fun (_, (build, class_, args)) ->
          equal value (Object "torch._tensor._rebuild_from_type_v2")
            (load_pickle ~storages:four
               (pickle
                  (global "torch._tensor" "_rebuild_from_type_v2"
                  ^ tuple [ build; class_; args; "}" ]
                  ^ "R"))));
      test "a storage whose CRC-32 does not match fails, mapped as it is"
        (fun () ->
          let s = read (fixture "pt_views.pt") in
          let path =
            file ~suffix:".pt" (flip_byte s (data_of s "pt_views/data/0" + 5))
          in
          fails ~path ~naming:"CRC-32" (fun () ->
              Nx_io_unix.load path Nx_io.Pytorch.decode));
      (* APPNOTE 4.4.7: the CRC-32 is of a stored entry's data as it is, and it
         detects every burst of 32 bits or fewer. *)
      prop "a flipped byte of a stored storage's data fails"
        (Gen.int_range 0 max_int) (fun k ->
          let s = read (fixture "pt_views.pt") in
          let name = "pt_views/data/0" in
          (* The size the entry's central record states, torch writing its local
             record's in a descriptor. *)
          let rec central i =
            if
              String.sub s i 4 = "PK\001\002"
              && String.sub s (i + 46) (String.length name) = name
            then i
            else central (i + 1)
          in
          let size = String.get_int32_le s (central 0 + 20) in
          let path =
            file ~suffix:".pt"
              (flip_byte s (data_of s name + (k mod Int32.to_int size)))
          in
          fails ~path (fun () -> Nx_io_unix.load path Nx_io.Pytorch.decode));
      test "every proper prefix fails, and any byte flipped loads or fails"
        (fun () ->
          let whole = read (fixture "pt_legacy.pt") in
          prefixes_fail Nx_io.Pytorch.decode whole;
          flips_load_or_fail Nx_io.Pytorch.decode whole;
          flips_load_or_fail Nx_io.Pytorch.decode (read (fixture "pt_views.pt")));
      test "a TorchScript archive is refused" (fun () ->
          let path = fixture "pt_script.pt" in
          fails ~path ~naming:"TorchScript" (fun () ->
              Nx_io_unix.load path Nx_io.Pytorch.decode));
      test "the tar format is refused" (fun () ->
          let header =
            String.make 257 '\000' ^ "ustar\00000" ^ String.make 245 '\000'
          in
          refused ~naming:"tar" (header ^ String.make 512 '\000'));
    ]

(* Opcodes *)

(* An [argparse.Namespace], memo 0, given the state [state]. *)
let namespace state = global "argparse" "Namespace" ^ ")\x81q\x00" ^ state ^ "b"

(* Pickles of protocols 1 to 5 and the values pickletools gives them. *)
let opcodes : (string * string * Pt.value) list =
  [
    ("BININT", "J" ^ le 4 0xfffffffb, Int (-5));
    ("BININT1", "K\xff", Int 255);
    ("BININT2", "M\x01\x02", Int 513);
    ("LONG1 of -2^62, min_int", "\x8a\x08" ^ le 7 0 ^ "\xc0", Int min_int);
    ("LONG1 of 2^62", "\x8a\x09" ^ le 7 0 ^ "\x40\x00", Long (le 7 0 ^ "\x40"));
    ("LONG1 with bytes that only extend its sign", "\x8a\x03\x05\x00\x00", Int 5);
    ("LONG4", "\x8b" ^ le 4 9 ^ le 8 0 ^ "\x01", Long (le 8 0 ^ "\x01"));
    ("LONG1 of no byte", "\x8a\x00", Int 0);
    ("INT of a bool", "I01\n", Bool true);
    ("INT", "I-7\n", Int (-7));
    ( "LONG",
      "L-12345678901234567890L\n",
      Long "\x2e\xf5\xe0\x14\x73\x56\xab\x54\xff" );
    ("BINFLOAT", "G\x3f\xf8" ^ le 6 0, Float 1.5);
    ("BINSTRING", "T" ^ le 4 3 ^ "abc", String "abc");
    ("SHORT_BINSTRING", "U\x02hi", String "hi");
    ("BINUNICODE8", "\x8d" ^ le 8 2 ^ "ok", String "ok");
    ( "SHORT_BINUNICODE of a lone surrogate",
      "\x8c\x03\xed\xa0\x80",
      String "\xed\xa0\x80" );
    ("BINBYTES", "B" ^ le 4 1 ^ "z", Bytes "z");
    ("BINBYTES8", "\x8e" ^ le 8 1 ^ "z", Bytes "z");
    ("BYTEARRAY8", "\x96" ^ le 8 2 ^ "ab", Bytes "ab");
    ("READONLY_BUFFER", "C\x01a\x98", Bytes "a");
    ( "NONE, NEWTRUE, NEWFALSE",
      "N\x88\x89\x87",
      List [ Null; Bool true; Bool false ] );
    ( "EMPTY_TUPLE, TUPLE1, TUPLE2, TUPLE3",
      ")K\x01\x85K\x02K\x03\x86\x87",
      List [ List []; List [ Int 1 ]; List [ Int 2; Int 3 ] ] );
    ("TUPLE", "(K\x01K\x02t", List [ Int 1; Int 2 ]);
    ( "EMPTY_LIST, APPEND, APPENDS",
      "]K\x01a(K\x02K\x03e",
      List [ Int 1; Int 2; Int 3 ] );
    ("LIST", "(K\x01l", List [ Int 1 ]);
    ( "EMPTY_DICT, SETITEM, SETITEMS",
      "}K\x01K\x02s(K\x03K\x04u",
      Dict [ (Int 1, Int 2); (Int 3, Int 4) ] );
    ("DICT", "(K\x01K\x02d", Dict [ (Int 1, Int 2) ]);
    ("EMPTY_SET, ADDITEMS", "\x8f(K\x01K\x02\x90", Set [ Int 1; Int 2 ]);
    ("FROZENSET", "(K\x01\x91", Set [ Int 1 ]);
    ("BINPUT, BINGET", "]q\x00h\x00\x86", List [ List []; List [] ]);
    ( "LONG_BINPUT, LONG_BINGET",
      "]r" ^ le 4 7 ^ "j" ^ le 4 7 ^ "\x86",
      List [ List []; List [] ] );
    ("MEMOIZE", "]\x94h\x00\x86", List [ List []; List [] ]);
    ("POP", "K\x01N0", Int 1);
    ("POP_MARK", "K\x01(NN1", Int 1);
    ("DUP", "K\x012\x86", List [ Int 1; Int 1 ]);
    ("GLOBAL", global "torch" "float16", Global "torch.float16");
    ("STACK_GLOBAL", "\x8c\x05torch\x8c\x04bool\x93", Global "torch.bool");
    ("REDUCE", global "m" "C" ^ ")R", Object "m.C");
    ("NEWOBJ", global "m" "C" ^ ")\x81", Object "m.C");
    ( "argparse.Namespace",
      namespace ("}" ^ str "dim" ^ "K\x04s"),
      Dict [ (String "dim", Int 4) ] );
    ( "argparse.Namespace of no option",
      global "argparse" "Namespace" ^ ")\x81",
      Dict [] );
    ("NEWOBJ_EX", global "m" "C" ^ ")}\x92", Object "m.C");
    ("BUILD", global "m" "C" ^ ")R}b", Object "m.C");
    ("two BUILDs", global "m" "C" ^ ")R}b}b", Object "m.C");
    ( "an object that holds itself",
      global "m" "C" ^ ")\x81q\x00}" ^ str "parent" ^ "h\x00sb",
      Object "m.C" );
    ( "keys Python's class compares, and NaN",
      "}(" ^ global "m" "C" ^ ")\x81NG\x7f\xf8" ^ le 6 0 ^ "Nu",
      Dict
        [
          (Object "m.C", Null);
          (Float (Int64.float_of_bits 0x7ff8000000000000L), Null);
        ] );
    ( "a key given twice",
      "}(K\x01N\x88Nu",
      Dict [ (Int 1, Null); (Bool true, Null) ] );
    ("FRAME", "\x95" ^ le 8 2 ^ "K\x01", Int 1);
    ( "OrderedDict, its attributes dropped",
      odict ^ "K\x01K\x02s}(" ^ str "_metadata" ^ "}ub",
      Dict [ (Int 1, Int 2) ] );
    ( "OrderedDict of a list of pairs, as Python 2 writes one",
      global "collections" "OrderedDict"
      ^ "](](U\x01aK\x01e](U\x01bK\x02ee\x85R}" ^ str "_metadata" ^ "}sb",
      Dict [ (String "a", Int 1); (String "b", Int 2) ] );
    ( "a call of the callable a call made",
      global "builtins" "getattr" ^ "(" ^ global "m" "C" ^ str "f" ^ "tR)R",
      Object "builtins.getattr" );
    ( "_codecs.encode",
      global "_codecs" "encode" ^ "(" ^ str "\xc3\xa9" ^ str "latin1" ^ "tR",
      Bytes "\xe9" );
    ("bytes()", global "builtins" "bytes" ^ ")R", Bytes "");
    ( "complex",
      global "builtins" "complex" ^ "(G" ^ le 8 0 ^ "K\x02tR",
      Complex { re = 0.; im = 2. } );
  ]

let refusals : (string * string * string) list =
  [
    ("protocol 0's PUT", "]p0\n", "opcode 0x70");
    ("INST", "(im\nC\n", "opcode 0x69");
    ("EXT1", "\x82\x01", "opcode 0x82");
    ("NEXT_BUFFER", "\x97", "opcode 0x97");
    ("an INT with a leading zero", "I007\n", "decimal");
    ("an INT of no digit", "I-\n", "decimal");
    ("a LONG of a letter", "L1x\n", "decimal");
    ("a line without its newline", "I1", "newline");
    ("a length past the pickle's end", "\x8c\x05a", "ends inside");
    ("a negative length", "\x8b" ^ le 4 0xffffffff, "ends inside");
    ("a length past OCaml's int", "\x8e" ^ String.make 8 '\xff', "int");
    ("PROTO 6", "\x80\x06N", "protocol 6");
    ("a string that is not UTF-8", "\x8c\x01\xff", "UTF-8");
    ("a surrogate cut short", "\x8c\x03\xed\xa0a", "UTF-8");
    ("a Python 2 string that is not UTF-8", "U\x01\xff", "UTF-8");
    ("a global's name that is not UTF-8", "c\xff\nC\n", "UTF-8");
    ("a global named by an int", "K\x01K\x02\x93", "not strings");
    ("a memo entry never put", "h\x05", "memo");
    ("a POP of nothing", "0N", "empty stack");
    ("a POP of a MARK", "K\x01(0", "empty stack");
    ("APPENDS without a MARK", "]K\x01e", "no MARK");
    ("a key without its value", "}(K\x01u", "without its value");
    ("an item of an int", "K\x01K\x02a", "items added");
    ("an item of a dict", "}K\x01a", "items added");
    ("an entry of a list", "]K\x01K\x02s", "entries added");
    ("a state of a list", "]Nb", "a state");
    ("a MARK left at STOP", "(N", "MARK");
    ("two values at STOP", "NN", "2 values");
    ("a list holding itself", "]q\x00h\x00a", "holds itself");
    ( "a set's list that grows after",
      "]q\x00" ^ global "builtins" "set" ^ "(h\x00tRq\x010h\x00Na00h\x01",
      "does not take" );
    ( "OrderedDict of an int",
      global "collections" "OrderedDict" ^ "(K\x01tR",
      "does not take" );
    ( "OrderedDict of a list of ints",
      global "collections" "OrderedDict" ^ "](K\x01e\x85R",
      "does not take" );
    ( "a long global written again and again",
      str (String.make 600 'm') ^ "q\x00h\x00\x93",
      "a global's name of more than 1024 bytes" );
    ( "a storage's long key",
      pid (String.make 1025 'k') 4,
      "a storage's key of more than 1024 bytes" );
    ( "_codecs.encode of one long string again and again",
      global "_codecs" "encode" ^ "q\x00"
      ^ str (String.make 1_000_000 'a')
      ^ str "latin1" ^ "\x86q\x0100("
      ^ String.concat "" (List.init 100 (fun _ -> "h\x00h\x01R"))
      ^ "l",
      "holds more than" );
    ( "_codecs.encode of a character latin-1 lacks",
      global "_codecs" "encode" ^ "(" ^ str "\xe6\x97\xa5" ^ str "latin1" ^ "tR",
      "does not take" );
    ("a set with a state", global "builtins" "set" ^ ")R}b", "does not take");
    ( "a set with an entry",
      global "builtins" "set" ^ ")RK\x01K\x02s",
      "does not take" );
    ("an OrderedDict with an item", odict ^ "K\x01a", "does not take");
    ( "a complex of a string",
      global "builtins" "complex" ^ "(" ^ str "1" ^ "K\x01tR",
      "does not take" );
    ("a Namespace that holds itself", namespace "}q\x01K\x01h\x00s", "itself");
    ( "a Namespace with a state that is no dict",
      namespace "N}\x86",
      "does not take" );
    ("a Namespace with two states", namespace "}" ^ "}b", "does not take");
    ( "a Namespace's options that grow after",
      namespace "}q\x01" ^ "h\x01K\x01Ns\x86",
      "does not take" );
    ("a call's arguments in a list", global "m" "C" ^ "]R", "not a tuple");
    ("a call of a value that is not callable", "K\x01)R", "callable");
    ("an object of no class", "K\x01)\x81", "no class");
  ]

(* [doubled d] is an empty tuple in a tuple that holds it twice, and so on [d]
   times: 5 bytes a level, and 2^(d + 1) - 1 values. *)
let doubled d =
  ")q\x00" ^ String.concat "" (List.init d (fun _ -> "h\x00\x86q\x00"))

let opcode_cases =
  group "opcodes"
    [
      cases "each opcode builds what pickletools defines"
        ~id:(fun (n, _, _) -> n)
        opcodes
        (fun (_, body, expected) ->
          equal value expected (load_pickle (pickle ~proto:4 body)));
      test "protocol 1 has no PROTO opcode" (fun () ->
          equal value (Int 1) (load_pickle ("K\x01" ^ ".")));
      cases "a pickle breaking the language is refused, naming the rule"
        ~id:(fun (n, _, _) -> n)
        refusals
        (fun (_, body, naming) -> refused ~naming (checkpoint (pickle body) []));
      test "a pickle without its STOP is refused" (fun () ->
          refused ~naming:"before its STOP" (checkpoint "\x80\x02N" []));
      test "bytes after STOP are refused" (fun () ->
          refused ~naming:"after its STOP" (checkpoint (pickle "N" ^ "N") []));
      test
        "a compressed pickle of 2^22 bytes loads, and one of a byte more is \
         refused" (fun () ->
          let bytes n = String.make n 'a' in
          let pickled n = pickle ("B" ^ le 4 (n - 8) ^ bytes (n - 8)) in
          let most = 1 lsl 22 in
          equal value
            (Bytes (bytes (most - 8)))
            (load (checkpoint ~deflated:true (pickled most) []));
          refused ~naming:"4194305 bytes, compressed"
            (checkpoint ~deflated:true (pickled (most + 1)) []);
          equal ~msg:"stored" value
            (Bytes (bytes (most - 7)))
            (load (checkpoint (pickled (most + 1)) [])));
      cases "a compressed entry's declared size is held to" ~id:fst
        [
          ( "a pickle past its bound, its bytes unread",
            ("data.pkl", (1 lsl 22) + 1, "4194305 bytes, compressed") );
          ( "a byte order past its bound, its bytes unread",
            ("byteorder", 7, "a byteorder of 7 bytes") );
          ("a pickle of more bytes", ("data.pkl", 3, "invalid DEFLATE data"));
        ]
        (fun (_, (entry, size, naming)) ->
          let declared name n = if name = "archive/" ^ entry then size else n in
          refused ~naming
            (checkpoint ~declared ~deflated:true ~byteorder:"little"
               (pickle "N") []));
      test "a LONG4 of 10^6 bytes loads as its bytes" (fun () ->
          let b = String.make 999_999 '\x01' ^ "\x02" in
          equal value (Long b)
            (load_pickle (pickle ("\x8b" ^ le 4 1_000_000 ^ b))));
      test "LONG text of 4300 digits loads, and of 4301 is refused" (fun () ->
          let digits n = "1" ^ String.make (n - 1) '0' in
          (match load_pickle (pickle ("L" ^ digits 4300 ^ "L\n")) with
          | Long _ -> ()
          | v -> failf "%a" pp_value v);
          refused ~naming:"4300"
            (checkpoint (pickle ("L" ^ digits 4301 ^ "L\n")) []));
      test "a value 10 000 deep loads, and 10 001 deep is refused" (fun () ->
          let nested n = pickle (")" ^ String.make (n - 1) '\x85') in
          let rec depth = function
            | Pt.List [ t ] -> 1 + depth t
            | List [] -> 1
            | v -> failf "%a" pp_value v
          in
          equal int 10_000 (depth (load_pickle (nested 10_000)));
          refused ~naming:"nested deeper" (checkpoint (nested 10_001) []);
          (* A list of a value 6 000 deep, then of one 5 999 above it. *)
          let deeper = "h\x00" ^ String.make 5_999 '\x85' ^ "q\x00" in
          refused ~naming:"nested deeper"
            (checkpoint (pickle ("()q\x00" ^ deeper ^ deeper ^ "l")) []));
      test "a value of 2^26 - 1 values loads, and one of twice that is refused"
        (fun () ->
          let rec depth = function
            | Pt.List [ a; b ] ->
                equal ~msg:"one value" bool true (a == b);
                1 + depth a
            | _ -> 0
          in
          equal int 25 (depth (load_pickle (pickle (doubled 25))));
          refused ~naming:"holds more than"
            (checkpoint (pickle (doubled 26)) []));
    ]

(* Tensors *)

let tensor_cases =
  let p ?storages body = load_pickle ?storages (pickle body) in
  (* A tensor of storage 0's 4 float32 elements. *)
  let view ~shape ~strides offset =
    let ints l = tuple (List.map int1 l) in
    global "torch._utils" "_rebuild_tensor"
    ^ tuple [ pid "0" 4; offset; ints shape; ints strides ]
    ^ "R"
  in
  group "tensors"
    [
      test "a tensor is a view of its storage" (fun () ->
          equal value
            (Dict [ (String "w", f32 [| 4 |] [| 1.; 2.; 3.; 4. |]) ])
            (p ~storages:four (dict [ (str "w", rebuild "0" 4) ])));
      cases "a tensor that is more than its storage's elements is an object"
        ~id:fst
        [
          ("a negative bit", rebuild ~meta:(dict [ (str "neg", "\x88") ]) "0" 4);
          ( "a backend's layout key",
            rebuild
              ~meta:(dict [ (str "npu_format_/FRACTAL_NZ", "\x88") ])
              "0" 4 );
          ("backward hooks", rebuild ~hooks:(dict [ (int1 0, "N") ]) "0" 4);
          ( "a Parameter of one",
            global "torch._utils" "_rebuild_parameter"
            ^ tuple
                [
                  rebuild ~meta:(dict [ (str "conj", "\x88") ]) "0" 4;
                  "\x88";
                  odict;
                ]
            ^ "R" );
        ]
        (fun (_, x) ->
          equal value
            (List
               [
                 Object "torch._utils._rebuild_tensor_v2";
                 f32 [| 4 |] [| 1.; 2.; 3.; 4. |];
               ])
            (p ~storages:four (tuple [ x; rebuild "0" 4 ])));
      cases "a tensor call that holds more than torch writes is refused" ~id:fst
        [
          ( "BUILD on a tensor (torch's loader then runs set_)",
            ( dict
                [
                  ( str "w",
                    rebuild "0" 4
                    ^ tuple
                        [ pid "1" 4; int1 0; int1 4 ^ "\x85"; int1 1 ^ "\x85" ]
                    ^ "b" );
                ],
              "does not take" ) );
          ( "a view past its storage",
            ( dict
                [
                  ( str "w",
                    global "torch._utils" "_rebuild_tensor"
                    ^ tuple
                        [ pid "0" 4; int1 1; int1 4 ^ "\x85"; int1 1 ^ "\x85" ]
                    ^ "R" );
                ],
              "past" ) );
          ( "a stride past OCaml's int",
            ( dict
                [
                  ( str "w",
                    global "torch._utils" "_rebuild_tensor"
                    ^ tuple
                        [
                          pid "0" 4;
                          int1 0;
                          int1 2 ^ "\x85";
                          "\x8a\x08" ^ le 7 0 ^ "\x20\x85";
                        ]
                    ^ "R" );
                ],
              "past" ) );
          ( "a shape and strides of two lengths",
            (view ~shape:[ 4 ] ~strides:[ 1; 1 ] (int1 0), "lengths") );
          ( "a shape of 70 axes",
            let ones = List.init 70 (fun _ -> 1) in
            (view ~shape:ones ~strides:ones (int1 0), "axes") );
          ( "a negative offset",
            (view ~shape:[ 1 ] ~strides:[ 1 ] ("J" ^ le 4 0xffffffff), "natural")
          );
          ( "a storage of a negative length",
            ( tuple
                [
                  str "storage";
                  global "torch" "FloatStorage";
                  str "0";
                  str "cpu";
                  "J" ^ le 4 0xffffffff;
                ]
              ^ "Q",
              "no storage" ) );
          ( "a storage class outside torch",
            ( tuple
                [
                  str "storage";
                  global "os" "FloatStorage";
                  str "0";
                  str "cpu";
                  int1 4;
                ]
              ^ "Q",
              "storage class" ) );
          ( "a dtype that is a string",
            ( global "torch._utils" "_rebuild_tensor_v3"
              ^ tuple
                  [
                    pid ~cls:"UntypedStorage" "0" 16;
                    int1 0;
                    int1 4 ^ "\x85";
                    int1 1 ^ "\x85";
                    "\x89";
                    odict;
                    str "torch.float32";
                  ]
              ^ "R",
              "not a torch.dtype" ) );
          ( "a Parameter of no tensor",
            ( global "torch._utils" "_rebuild_parameter"
              ^ tuple [ "N"; "\x88"; odict ]
              ^ "R",
              "does not take" ) );
          ( "a Parameter without its state",
            ( global "torch._utils" "_rebuild_parameter_with_state"
              ^ tuple [ rebuild "0" 4; "\x88"; odict ]
              ^ "R",
              "does not take" ) );
          ( "a storage class torch lacks",
            (dict [ (str "w", rebuild ~cls:"NoStorage" "0" 4) ], "storage class")
          );
          ( "a dtype torch lacks",
            ( dict
                [
                  ( str "w",
                    global "torch._utils" "_rebuild_tensor_v3"
                    ^ tuple
                        [
                          pid ~cls:"UntypedStorage" "0" 16;
                          int1 0;
                          int1 4 ^ "\x85";
                          int1 1 ^ "\x85";
                          "\x89";
                          odict;
                          global "torch" "float7";
                        ]
                    ^ "R" );
                ],
              "dtype" ) );
          ( "a key named with counts whose sum passes OCaml's int",
            ( tuple
                [
                  rebuild "0" 4;
                  tuple
                    [
                      str "storage";
                      global "torch" "CharStorage";
                      str "0";
                      str "cpu";
                      "\x8a\x08" ^ le 7 max_int ^ "\x3f";
                    ]
                  ^ "Q";
                ],
              "two dtypes or lengths" ) );
          ( "a key named with two dtypes",
            ( tuple [ rebuild "0" 4; rebuild ~cls:"IntStorage" "0" 4 ],
              "two dtypes" ) );
          (* The first tensor may own the storage's memory. *)
          ( "a storage read by more tensors than ids name it",
            let args =
              tuple [ pid "0" 4; int1 0; int1 4 ^ "\x85"; int1 1 ^ "\x85" ]
            in
            let call args = global "torch._utils" "_rebuild_tensor" ^ args in
            ( dict
                [ (str "a", call (args ^ "q\x05R")); (str "b", call "h\x05R") ],
              "more tensors than its ids" ) );
          ( "a persistent id that names no storage",
            (tuple [ str "module" ] ^ "Q", "no storage") );
        ]
        (fun (_, (body, naming)) ->
          refused ~naming (checkpoint (pickle body) four));
      cases "a storage's record must be the length its id states, and be there"
        ~id:fst
        [
          ("too long", ([ ("0", floats_bytes [ 1.; 2.; 3.; 4.; 5. ]) ], "bytes"));
          ("missing", ([], "no archive/data/0"));
        ]
        (fun (_, (storages, naming)) ->
          refused ~naming (checkpoint (pickle (rebuild "0" 4)) storages));
      test "a storage whose stated CRC-32 is 0 is read unchecked" (fun () ->
          let s =
            checkpoint
              ~crc:(fun n c -> if n = "archive/data/0" then 0 else c)
              (pickle (rebuild "0" 4))
              four
          in
          equal value (f32 [| 4 |] [| 1.; 2.; 3.; 4. |]) (load s));
      test
        "a big-endian file's untyped storage read wider than a byte is refused"
        (fun () ->
          let body =
            global "torch._utils" "_rebuild_tensor_v3"
            ^ tuple
                [
                  pid ~cls:"UntypedStorage" "0" 4;
                  int1 0;
                  int1 2 ^ "\x85";
                  int1 1 ^ "\x85";
                  "\x89";
                  odict;
                  global "torch" "uint16";
                ]
            ^ "R"
          in
          refused ~naming:"byte order"
            (checkpoint ~byteorder:"big" (pickle body) [ ("0", "abcd") ]));
    ]

(* Calls outside the vocabulary *)

let opaque_cases =
  let setitem = global "operator" "setitem" in
  group "the vocabulary and opaque calls"
    [
      cases "Python 2's names read as Python 3's below protocol 3" ~id:fst
        [
          ("__builtin__", ("__builtin__", "set", "builtins.set"));
          ("copy_reg", ("copy_reg", "_reconstructor", "copyreg._reconstructor"));
        ]
        (fun (_, (m, n, py3)) ->
          let p proto = pickle ~proto (global m n) in
          equal value (Global py3) (load_pickle (p 2));
          equal value (Global (m ^ "." ^ n)) (load_pickle (p 3)));
      test "a call loads as its name, what it is given unread" (fun () ->
          equal value
            (Dict [ (String "o", Object "m.f") ])
            (load_pickle ~storages:four
               (pickle
                  (dict
                     [
                       ( str "o",
                         global "m" "f"
                         ^ tuple [ "]" ^ rebuild "0" 4 ^ "a" ]
                         ^ "R" );
                     ]))));
      cases "a value or storage given to one, held elsewhere too, loads" ~id:fst
        [
          ( "a list it is given, also a dict's value",
            dict
              [
                (str "a", "]q\x00" ^ rebuild "0" 4 ^ "a");
                ( str "b",
                  setitem ^ tuple [ "h\x00"; int1 0; rebuild "1" 4 ] ^ "R" );
              ] );
          ( "a storage a returned tensor reads",
            dict
              [
                (str "a", rebuild "0" 4);
                (str "b", global "m" "f" ^ tuple [ pid "0" 4 ] ^ "R");
              ] );
          ( "an object a setter is given, kept as the setter's result is",
            dict
              [
                (str "o", global "m" "S" ^ ")Rq\x00");
                (str "r", global "m" "setter" ^ tuple [ "h\x00"; dict [] ] ^ "R");
              ] );
          ( "a list given to two calls",
            global "m" "f" ^ tuple [ "]q\x00" ] ^ "R" ^ global "m" "g"
            ^ tuple [ "h\x00" ] ^ "R\x86" );
          ( "an OrderedDict's state that a returned dict also holds",
            dict [ (str "d", "}q\x00"); (str "o", odict ^ "h\x00b") ] );
          ( "a state that a returned dict also holds",
            dict [ (str "d", "}q\x00"); (str "o", global "m" "C" ^ ")Rh\x00b") ]
          );
        ]
        (fun (_, body) ->
          ignore
            (load_pickle (pickle body)
               ~storages:(four @ [ ("1", floats_bytes [ 0.; 0.; 0.; 0. ]) ])));
      test "a bare global loads as its name" (fun () ->
          equal value (Global "m.C") (load_pickle (pickle (global "m" "C"))));
    ]

(* Naming *)

let naming =
  let t = f32 [| 1 |] [| 1. |] in
  let names v = Archive.names (Pt.tensors v) in
  group "Pytorch.tensors"
    [
      test "names a state dict's tensors by its keys" (fun () ->
          let ckpt =
            Nx_io_unix.load (fixture "pt_views.pt") Nx_io.Pytorch.decode
            |> Result.error_to_failure
          in
          equal (list string)
            [
              "base";
              "empty";
              "expanded";
              "offset";
              "param";
              "scalar";
              "shared.0";
              "shared.1";
              "strided";
              "tied";
              "transposed";
            ]
            (names ckpt);
          equal packed
            (tensor (field "base" ckpt))
            (find (Pt.tensors ckpt) "base"));
      test "joins keys and indices by dots" (fun () ->
          equal (list string) [ "7"; "a.0.b"; "a.1" ]
            (names
               (Dict
                  [
                    (String "a", List [ Dict [ (String "b", t) ]; t ]);
                    (Int 7, t);
                  ])));
      cases "refuses a value whose tensors have no names" ~id:fst
        [
          ("an object", Pt.Dict [ (String "m", Object "torch.nn.Linear") ]);
          ("a tensor under a global's key", Dict [ (Global "m.C", t) ]);
          ("a tensor in a set", Set [ t ]);
          ( "two tensors of one name",
            Dict [ (String "a.b", t); (String "a", Dict [ (String "b", t) ]) ]
          );
          ("a tensor at the root", t);
        ]
        (fun (_, v) ->
          raises_match (Exn.failure ~sub:"Nx_io.Pytorch.tensors") (fun () ->
              ignore (Pt.tensors v)));
      cases "refuses a tensor of the empty name" ~id:fst
        [
          ("at the root", t); ("under the empty key", Pt.Dict [ (String "", t) ]);
        ]
        (fun (_, v) ->
          raises
            (Failure
               "Nx_io.Pytorch.tensors: the value: a tensor with the empty name")
            (fun () -> ignore (Pt.tensors v)));
      test "names a tensor of a dict the file holds twice at both paths"
        (fun () ->
          let state = dict [ (str "w", rebuild "0" 4) ] in
          let v =
            load_pickle ~storages:four
              (pickle (dict [ (str "a", state ^ "q\x05"); (str "b", "h\x05") ]))
          in
          equal (list string) [ "a.w"; "b.w" ] (names v));
      test "names of 2^24 bytes in all load, and of one more are refused"
        (fun () ->
          (* "a.kkk..." and "bcd" *)
          let named n =
            Pt.Dict
              [
                (String "a", Dict [ (String (String.make (n - 5) 'k'), t) ]);
                (String "bcd", t);
              ]
          in
          let most = 1 lsl 24 in
          equal int 2 (List.length (names (named most)));
          raises_match (Exn.failure ~sub:"names of more than 16777216 bytes")
            (fun () -> ignore (Pt.tensors (named (most + 1)))));
      test "a whole module's tensors have no names" (fun () ->
          raises_match (Exn.failure ~sub:"torch.nn.modules.linear.Linear")
            (fun () ->
              ignore
                (Pt.tensors
                   (Nx_io_unix.load (fixture "pt_module.pt")
                      Nx_io.Pytorch.decode
                   |> Result.error_to_failure))));
    ]

(* Integers, keys and sharing *)

(* [decimal_of_twos b] is the decimal of the integer whose two's complement,
   little-endian, is [b]: the magnitude divided by ten until it is zero. *)
let decimal_of_twos b =
  let n = String.length b in
  let negative = n > 0 && Char.code b.[n - 1] land 0x80 <> 0 in
  let mag = Array.init n (fun i -> Char.code b.[i]) in
  if negative then begin
    let carry = ref 1 in
    for i = 0 to n - 1 do
      let v = (lnot mag.(i) land 0xff) + !carry in
      mag.(i) <- v land 0xff;
      carry := v lsr 8
    done
  end;
  let digits = Buffer.create 32 in
  while Array.exists (( <> ) 0) mag do
    let rest = ref 0 in
    for i = n - 1 downto 0 do
      let v = (!rest lsl 8) lor mag.(i) in
      mag.(i) <- v / 10;
      rest := v mod 10
    done;
    Buffer.add_char digits (Char.chr (Char.code '0' + !rest))
  done;
  let d = Buffer.contents digits in
  let d =
    String.init (String.length d) (fun i -> d.[String.length d - 1 - i])
  in
  if d = "" then "0" else if negative then "-" ^ d else d

(* Byte strings at [int]'s bounds and their neighbours, and of lengths 0, 8 and
   9, which the law runs on as examples, so every seed reaches them. *)
let bounds =
  [
    "";
    le 7 0xffffffffffffff ^ "\x3f" (* max_int *);
    le 7 0 ^ "\x40" (* max_int + 1 *);
    le 7 0 ^ "\xc0" (* min_int *);
    le 7 0xffffffffffffff ^ "\xbf" (* min_int - 1 *);
    le 8 0 ^ "\x01";
    "\xff";
  ]

let twos_bytes = Gen.string_of ~size:(Gen.int_range 0 12) Gen.char

let laws =
  group "Pytorch.value"
    [
      prop "LONG1 of any bytes and LONG of their decimal are one integer"
        ~examples:bounds twos_bytes (fun b ->
          let n = String.length b in
          cover "no byte" (n = 0);
          cover "8 bytes" (n = 8);
          cover "9 bytes" (n = 9);
          let long1 = load_pickle (pickle ~proto:4 ("\x8a" ^ le 1 n ^ b)) in
          cover "max_int" (long1 = Int max_int);
          cover "min_int" (long1 = Int min_int);
          let text =
            load_pickle (pickle ~proto:4 ("L" ^ decimal_of_twos b ^ "L\n"))
          in
          equal value long1 text);
    ]

let finding =
  let d kvs = Pt.Dict (List.map (fun (k, v) -> (Pt.String k, v)) kvs) in
  let found = option value in
  let refuses ~sub v path =
    raises_match
      (Exn.failure ~sub:("Nx_io.Pytorch.find: " ^ sub))
      (fun () -> ignore (Pt.find path v))
  in
  group "Pytorch.find"
    [
      test "reads nested dicts by their string keys" (fun () ->
          let v = d [ ("dims", d [ ("n_mels", Int 80) ]); ("epoch", Int 3) ] in
          equal found (Some (Int 80)) (Pt.find [ "dims"; "n_mels" ] v);
          equal found (Some (Int 3)) (Pt.find [ "epoch" ] v);
          equal found (Some v) (Pt.find [] v));
      test "an absent key at any depth is None" (fun () ->
          let v = d [ ("dims", d [ ("n_mels", Int 80) ]) ] in
          equal found None (Pt.find [ "args" ] v);
          equal found None (Pt.find [ "args"; "dim" ] v);
          equal found None (Pt.find [ "dims"; "n_vocab" ] v));
      test "only a str key is a step" (fun () ->
          let v = Pt.Dict [ (Int 1, Int 2); (Bytes "a", Int 3) ] in
          equal found None (Pt.find [ "1" ] v);
          equal found None (Pt.find [ "a" ] v));
      test "reads a dict the file holds twice, at both places" (fun () ->
          (* {"dims": {"n": 3}, "config": the same dict} *)
          let inner = "}q\x01(" ^ str "n" ^ int1 3 ^ "u" in
          let v =
            load_pickle
              (pickle (dict [ (str "dims", inner); (str "config", "h\x01") ]))
          in
          equal found (Some (Int 3)) (Pt.find [ "dims"; "n" ] v);
          equal found (Some (Int 3)) (Pt.find [ "config"; "n" ] v));
      test "of a key given twice, the last is read, as Python's" (fun () ->
          equal found (Some (Int 2))
            (Pt.find [ "a" ] (d [ ("a", Int 1); ("a", Int 2) ])));
      test "a key that is an object, and may equal the string, is refused"
        (fun () ->
          let v =
            Pt.Dict [ (Object "numpy.str_", Int 1); (String "b", Int 2) ]
          in
          refuses ~sub:"a: no such string, but a key that is an object" v
            [ "a" ];
          equal found (Some (Int 2)) (Pt.find [ "b" ] v));
      test "a step into a value that is not a dict raises naming the path"
        (fun () ->
          let v =
            d
              [
                ("args", Object "train.Config"); ("layers", d [ ("w", List []) ]);
              ]
          in
          refuses ~sub:"args: an object train.Config, not a dict" v
            [ "args"; "dim" ];
          refuses ~sub:"layers.w: a list, not a dict" v [ "layers"; "w"; "0" ];
          refuses ~sub:"the value: a list, not a dict" (List []) [ "a" ]);
    ]

(* The legacy format, byte by byte: its magic number, version, system
   information, value and keys, then each storage's count and elements. *)
let legacy value keys storages =
  pickle ("\x8a\x0a" ^ "\x6c\xfc\x9c\x46\xf9\x20\x6a\xa8\x50\x19")
  ^ pickle "M\xe9\x03" ^ pickle "}" ^ value
  ^ pickle ("](" ^ String.concat "" (List.map str keys) ^ "e")
  ^ String.concat ""
      (List.map (fun b -> le 8 (String.length b / 4) ^ b) storages)

let legacy_pid ?(view = "N") key n =
  tuple
    [
      str "storage";
      global "torch" "FloatStorage";
      str key;
      str "cpu";
      int1 n;
      view;
    ]
  ^ "Q"

let legacy_tensor ?view key n size =
  global "torch._utils" "_rebuild_tensor_v2"
  ^ "(" ^ legacy_pid ?view key n ^ int1 0 ^ int1 size ^ "\x85" ^ int1 1 ^ "\x85"
  ^ "\x89" ^ odict ^ "tR"

let legacy_views =
  let view k off size = tuple [ str k; int1 off; int1 size ] in
  let base = floats_bytes [ 1.; 2.; 3.; 4. ] in
  group "legacy views"
    [
      test "a view of a storage reads its elements" (fun () ->
          equal value
            (Dict
               [
                 (String "a", f32 [| 2 |] [| 1.; 2. |]);
                 (String "b", f32 [| 2 |] [| 3.; 4. |]);
               ])
            (load
               (legacy
                  (pickle
                     (dict
                        [
                          (str "a", legacy_tensor ~view:(view "v0" 0 2) "0" 4 2);
                          (str "b", legacy_tensor ~view:(view "v1" 2 2) "0" 4 2);
                        ]))
                  [ "0" ] [ base ])));
      test "a module's class loads as the class" (fun () ->
          let class_ =
            tuple
              [
                str "module"; global "m" "Net"; str "net.py"; str "class Net: 0";
              ]
            ^ "Q"
          in
          equal value
            (List [ Global "m.Net"; Object "m.Net" ])
            (load (legacy (pickle (class_ ^ class_ ^ ")\x81\x86")) [] [])));
      cases "a view past its storage is refused" ~id:fst
        [
          ("past its storage", (view "v0" 0 2, view "v1" 3 2, "does not lie"));
          ( "of a negative length",
            ( view "v0" 0 2,
              tuple [ str "v1"; int1 0; "J" ^ le 4 0xffffffff ],
              "does not lie" ) );
        ]
        (fun (_, (a, b, naming)) ->
          refused ~naming
            (legacy
               (pickle
                  (dict
                     [
                       (str "a", legacy_tensor ~view:a "0" 4 2);
                       (str "b", legacy_tensor ~view:b "0" 4 2);
                     ]))
               [ "0" ] [ base ]));
      (let value = pickle (legacy_tensor "0" 4 4) in
       let whole = legacy value [ "0" ] [ base ] in
       let edited a b =
         let n = String.length a in
         let rec find i =
           if String.sub whole i n = a then i else find (i + 1)
         in
         let i = find 0 in
         String.sub whole 0 i ^ b
         ^ String.sub whole (i + n) (String.length whole - i - n)
       in
       cases "a legacy file that is not as torch writes it is refused" ~id:fst
         [
           ("another magic number", (edited "\xfc\x9c" "\xfc\x9d", "neither"));
           ("another version", (edited "M\xe9\x03" "M\xe8\x03", "1001"));
           ( "another element count",
             (edited (le 8 4) (le 8 3), "3 elements, 4 for its persistent id")
           );
           ( "a storage listed twice",
             (legacy value [ "0"; "0" ] [ base; base ], "listed twice") );
           ( "a storage the value lacks",
             (legacy value [ "0"; "1" ] [ base; base ], "does not name") );
           ("a storage not listed", (legacy value [] [], "do not list"));
           ( "a storage cut short",
             ( String.sub whole 0 (String.length whole - 1),
               "the file ends inside it" ) );
           ("bytes after the last storage", (whole ^ "a", "after the last"));
         ]
         (fun (_, (s, naming)) -> refused ~naming s));
      test "a view at no multiple of its dtype's bytes is refused" (fun () ->
          let tensor =
            global "torch._utils" "_rebuild_tensor_v3"
            ^ tuple
                [
                  legacy_pid ~view:(view "v0" 1 2) "0" 4;
                  int1 0;
                  int1 1 ^ "\x85";
                  int1 1 ^ "\x85";
                  "\x89";
                  odict;
                  global "torch" "int64";
                ]
            ^ "R"
          in
          refused ~naming:"no multiple"
            (legacy (pickle tensor) [ "0" ] [ base ]));
    ]

(* Data descriptors *)

let descriptors =
  (* An empty storage's 8-byte descriptor, read at 4 bytes, states its sizes
     too. *)
  let ckpt sizes =
    checkpoint ~sizes
      (pickle (dict [ (str "w", rebuild "0" 4); (str "e", rebuild "1" 0) ]))
      (four @ [ ("1", "") ])
  in
  let w =
    Pt.Dict
      [
        (String "w", f32 [| 4 |] [| 1.; 2.; 3.; 4. |]);
        (String "e", f32 [| 0 |] [||]);
      ]
  in
  let layouts =
    List.concat_map
      (fun (zip64, width) ->
        List.map
          (fun signed ->
            ( Printf.sprintf "%s ZIP64 field, %d-byte sizes, %s"
                (if zip64 then "a" else "no")
                width
                (if signed then "signed" else "unsigned"),
              In_descriptor { zip64; width; signed } ))
          [ true; false ])
      [ (true, 8); (false, 4); (false, 8); (true, 4) ]
  in
  group "data descriptors"
    [
      cases
        "sizes after an entry's data load at 4 or 8 bytes each, whether or not \
         its records have a ZIP64 field, with or without the descriptor's \
         signature"
        ~id:fst layouts (fun (_, sizes) -> equal value w (load (ckpt sizes)));
      cases "a descriptor that disagrees with the central directory is refused"
        ~id:fst
        [ ("8-byte sizes", (true, 8)); ("4-byte sizes", (false, 4)) ]
        (fun (_, (zip64, width)) ->
          let b =
            Bytes.of_string
              (ckpt (In_descriptor { zip64; width; signed = true }))
          in
          (* The compressed size in the first entry's descriptor, off by one. *)
          let rec size i =
            if Bytes.sub_string b i 4 = "PK\007\008" then i + 8 else size (i + 1)
          in
          let i = size 0 in
          Bytes.set_uint8 b i (Bytes.get_uint8 b i lxor 1);
          refused ~naming:"descriptor" (Bytes.to_string b));
    ]

let () =
  exit
    (run "nx.io PyTorch"
       [
         torch_files;
         descriptors;
         legacy_views;
         opcode_cases;
         opaque_cases;
         tensor_cases;
         laws;
         naming;
         finding;
       ])
