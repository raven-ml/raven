(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Tables: every TFORM code, the unsigned offsets, TNULL, scaling, cell
   shapes, text grids, heap arrays and ASCII fields, read against astropy's
   reading of its own file (gen/fixtures.py); and writing that reads back
   as its columns. *)

open Windtrap
open Ymir_fits
module H = Fits.Header
module V = Fits.Value
module T = Fits.Table

let path = "golden/tables.fits"
let hdus = lazy (require_ok (Fits.read path))
let hdu name = require_ok (Fits.get name (Lazy.force hdus))
let cat () = hdu "CAT"
let asc () = hdu "ASC"

let golden =
  lazy
    (In_channel.with_open_text "golden/tables.values" In_channel.input_lines
    |> List.map (fun l ->
        match String.split_on_char ' ' l with
        | name :: values -> (name, Array.of_list values)
        | [] -> assert false))

let expected name = List.assoc name (Lazy.force golden)

let unhex s =
  (* "s<hex>" *)
  let h = String.sub s 1 (String.length s - 1) in
  String.init
    (String.length h / 2)
    (fun i -> Char.chr (int_of_string ("0x" ^ String.sub h (2 * i) 2)))

let texts (type a b) (t : (a, b, Nx.host) Nx.t) : string array =
  let a = Nx.to_array (Nx.reshape [| Nx.numel t |] t) in
  match Nx.dtype t with
  | Uint8 -> Array.map string_of_int a
  | Int8 -> Array.map string_of_int a
  | Int16 -> Array.map string_of_int a
  | Uint16 -> Array.map string_of_int a
  | Int32 -> Array.map Int32.to_string a
  | Uint32 -> Array.map (Printf.sprintf "%lu") a
  | Int64 -> Array.map Int64.to_string a
  | Bool -> Array.map (fun b -> if b then "T" else "F") a
  | _ -> failwith "texts"

let floats name = Array.map float_of_string (expected name)

let ints (type a b) name (dtype : (a, b) Nx.dtype) h col =
  equal (array string) (expected name) (texts (require_ok (T.raw dtype col h)))

let reals (type b) name (dtype : (float, b) Nx.dtype) h col =
  let t = require_ok (T.raw dtype col h) in
  equal (array float_exact) (floats name)
    (Nx.to_array (Nx.reshape [| Nx.numel t |] t))

let texts_col name h col =
  equal (array string)
    (Array.map unhex (expected name))
    (Nx_ragged.to_strings (require_ok (T.ragged Nx.uint8 col h)))

let columns =
  cases "columns read as astropy reads them" ~id:fst
    [
      ("source_id", fun () -> ints "CAT.source_id" Nx.int64 (cat ()) "source_id");
      ("ra", fun () -> reals "CAT.ra" Nx.float64 (cat ()) "ra");
      ("mag", fun () -> reals "CAT.mag" Nx.float32 (cat ()) "mag");
      ("qual", fun () -> ints "CAT.qual" Nx.int16 (cat ()) "qual");
      ("u16", fun () -> ints "CAT.u16" Nx.uint16 (cat ()) "u16");
      ("i8", fun () -> ints "CAT.i8" Nx.int8 (cat ()) "i8");
      ("u32", fun () -> ints "CAT.u32" Nx.uint32 (cat ()) "u32");
      ("u8", fun () -> ints "CAT.u8" Nx.uint8 (cat ()) "u8");
      ("flag", fun () -> ints "CAT.flag" Nx.bool (cat ()) "flag");
      ( "bits",
        fun () ->
          let b = require_ok (T.raw Nx.bit "bits" (cat ())) in
          equal (array int) [| 6; 11 |] (Nx.shape b);
          equal (array string) (expected "CAT.bits") (texts (Nx.cast Nx.bool b))
      );
      ("name", fun () -> texts_col "CAT.name" (cat ()) "name");
      ( "cplx",
        fun () ->
          let c = require_ok (T.raw Nx.complex64 "cplx" (cat ())) in
          equal (array float_exact)
            (Array.concat
               (Array.to_list
                  (Array.map
                     (fun s ->
                       match String.split_on_char ',' s with
                       | [ a; b ] -> [| float_of_string a; float_of_string b |]
                       | _ -> [||])
                     (expected "CAT.cplx"))))
            (Array.concat
               (Array.to_list
                  (Array.map
                     (fun (z : Complex.t) -> [| z.re; z.im |])
                     (Nx.to_array c)))) );
      ( "vec",
        fun () ->
          let t = require_ok (T.raw Nx.float32 "vec" (cat ())) in
          equal (array int) [| 6; 3 |] (Nx.shape t);
          equal (array float_exact) (floats "CAT.vec")
            (Nx.to_array (Nx.reshape [| 18 |] t)) );
      ( "mat",
        fun () ->
          let t = require_ok (T.raw Nx.int32 "mat" (cat ())) in
          equal (array int) [| 6; 2; 3 |] (Nx.shape t);
          equal (array string) (expected "CAT.mat") (texts t) );
      ("grid", fun () -> texts_col "CAT.grid" (cat ()) "grid");
      ("scaled stored", fun () -> ints "CAT.scaled" Nx.int16 (cat ()) "scaled");
      ( "vla",
        fun () ->
          let r = require_ok (T.ragged Nx.int32 "vla" (cat ())) in
          equal (array string) (expected "CAT.vla") (texts (Nx_ragged.values r));
          equal (array int64)
            [| 0L; 3L; 1L; 5L; 2L; 0L |]
            (Nx.to_array (Nx_ragged.lengths r)) );
      ( "vld",
        fun () ->
          let r = require_ok (T.ragged Nx.float64 "vld" (cat ())) in
          equal (array float_exact) (floats "CAT.vld")
            (Nx.to_array (Nx_ragged.values r)) );
      ("vlt", fun () -> texts_col "CAT.vlt" (cat ()) "vlt");
      ("ascii id", fun () -> ints "ASC.id" Nx.int32 (asc ()) "id");
      ("ascii x", fun () -> reals "ASC.x" Nx.float64 (asc ()) "x");
      ("ascii y", fun () -> reals "ASC.y" Nx.float64 (asc ()) "y");
      ("ascii z", fun () -> reals "ASC.z" Nx.float64 (asc ()) "z");
      ("ascii s", fun () -> texts_col "ASC.s" (asc ()) "s");
    ]
    (fun (_, f) -> f ())

let physical () =
  let v = require_ok (T.values Nx.float64 "scaled" (cat ())) in
  equal (array float_exact)
    [| 100.; 100.5; 99.; 0.; 116.; 101.5 |]
    (Nx.to_array v);
  let q = Nx.to_array (require_ok (T.values Nx.float32 "qual" (cat ()))) in
  equal (array bool)
    [| false; true; false; false; true; false |]
    (Array.map Float.is_nan q);
  equal
    (result (option (array bool)) string)
    (Ok (Some [| true; false; true; true; false; true |]))
    (Result.map (Option.map Nx.to_array) (T.validity "qual" (cat ())));
  equal
    (result (option (array bool)) string)
    (Ok (Some [| true; true; false; true; true; true |]))
    (Result.map (Option.map Nx.to_array) (T.validity "mag" (cat ())));
  equal
    (result (option (array bool)) string)
    (Ok None)
    (Result.map (Option.map Nx.to_array) (T.validity "ra" (cat ())))

let exactness () =
  is_error (T.raw Nx.float32 "u32" (cat ()));
  is_error (T.raw Nx.int16 "u16" (cat ()));
  is_ok (T.raw Nx.int32 "u16" (cat ()));
  is_error (T.raw Nx.float64 "flag" (cat ()));
  is_error (T.values Nx.float64 "flag" (cat ()));
  is_error (T.raw Nx.int32 "vla" (cat ()));
  is_error (T.ragged Nx.int32 "ra" (cat ()));
  (match T.raw Nx.int64 "nope" (cat ()) with
  | Ok _ -> fail "a missing column read"
  | Error e -> contains ~sub:"source_id" e);
  is_error (T.raw ~rows:(0, 7) Nx.int64 "source_id" (cat ()));
  raises_match Exn.invalid_arg (fun () ->
      T.raw ~rows:(3, 2) Nx.int64 "source_id" (cat ()))

let rows_law =
  prop "rows read as the slice of all rows"
    Gen.(
      map
        (fun (a, b) -> (Int.min a b, Int.max a b))
        (pair (int_range 0 6) (int_range 0 6)))
    (fun (a, b) ->
      cover "empty" (a = b);
      let all = require_ok (T.raw Nx.int32 "mat" (cat ())) in
      let some = require_ok (T.raw ~rows:(a, b) Nx.int32 "mat" (cat ())) in
      equal (array int32)
        (Nx.to_array (Nx.slice [ Nx.R (a, b) ] all))
        (Nx.to_array some);
      let r = require_ok (T.ragged ~rows:(a, b) Nx.int32 "vla" (cat ())) in
      equal int (b - a) (Nx_ragged.length r))

let described () =
  let t = require_ok (T.of_hdu (cat ())) in
  let ra = List.find (fun (c : T.column) -> c.name = "ra") (T.columns t) in
  equal (list string) [ "TUNIT   = 'deg     '" ]
    (List.map String.trim (H.records ra.cards));
  equal (result bool string) (Ok true)
    (Result.map
       (fun u -> u = Some Ymir_units.Unit.degree)
       (T.unit "ra" (cat ())));
  expect (Format.asprintf "%a@.%a" T.pp t T.pp (require_ok (T.of_hdu (asc ()))))
  @@ __POS_OF__
       {|
    BINTABLE 6 rows, 20 columns, heap 153 bytes
       1 source_id            int64
       2 ra                   float64      deg
       3 mag                  float32      mag
       4 qual                 int16                TNULL -999
       5 u16                  uint16
       6 i8                   int8
       7 u32                  uint32
       8 u8                   uint8
       9 flag                 bool
      10 bits                 bit [11]
      11 name                 text [16]
      12 cplx                 complex64
      13 dcplx                complex128
      14 vec                  float32 [3]
      15 mat                  int32 [2; 3]
      16 grid                 text [4] [3]
      17 scaled               int16 scaled
      18 vla                  int32 list
      19 vld                  float64 list
      20 vlt                  text
    TABLE 6 rows, 5 columns, heap 0 bytes
       1 id                   int32                TNULL "-1"
       2 x                    float64
       3 y                    float64
       4 z                    float64
       5 s                    text [10]
    |}

(* An ASCII table built by hand: §7.2.5's implied decimals, exponents
   written as a bare sign, blank fields and TNULL. *)
let ascii_fields () =
  let row a b c = Printf.sprintf "%5s %6s %-4s" a b c in
  let rows =
    [ row "12345" "1.5-3" "NULL"; row "-7" "42" ""; row "" "2.5E2" "9" ]
  in
  let w = 17 in
  let data = String.concat "" rows in
  let h =
    H.(
      empty
      |> set V.string "XTENSION" "TABLE"
      |> set V.int "BITPIX" 8 |> set V.int "NAXIS" 2 |> set V.int "NAXIS1" w
      |> set V.int "NAXIS2" 3 |> set V.int "PCOUNT" 0 |> set V.int "GCOUNT" 1
      |> set V.int "TFIELDS" 3 |> set V.string "TTYPE1" "i"
      |> set V.string "TFORM1" "I5" |> set V.int "TBCOL1" 1
      |> set V.string "TTYPE2" "f"
      |> set V.string "TFORM2" "F6.2"
      |> set V.int "TBCOL2" 7 |> set V.string "TTYPE3" "n"
      |> set V.string "TFORM3" "I4" |> set V.int "TBCOL3" 14
      |> set V.string "TNULL3" "NULL")
  in
  let hdu =
    Fits.v h
      (Nx.init Nx.uint8
         [| String.length data |]
         (fun i -> Char.code data.[i.(0)]))
  in
  equal
    (result (array int32) string)
    (Ok [| 12345l; -7l; 0l |])
    (Result.map Nx.to_array (T.raw Nx.int32 "i" hdu));
  (* "1.5-3" is 1.5e-3; "42" has two implied decimals; "2.5E2" has a point *)
  equal
    (result (array float_exact) string)
    (Ok [| 1.5e-3; 0.42; 250. |])
    (Result.map Nx.to_array (T.raw Nx.float64 "f" hdu));
  equal
    (result (option (array bool)) string)
    (Ok (Some [| false; true; true |]))
    (Result.map (Option.map Nx.to_array) (T.validity "n" hdu));
  equal
    (result (array int) string)
    (Ok [| 0; 0; 9 |])
    (Result.map Nx.to_array (T.raw Nx.int16 "n" hdu))

(* A real past float64's range in an ASCII table. *)
let ascii_past_range () =
  let h =
    H.(
      empty
      |> set V.string "XTENSION" "TABLE"
      |> set V.int "BITPIX" 8 |> set V.int "NAXIS" 2 |> set V.int "NAXIS1" 8
      |> set V.int "NAXIS2" 2 |> set V.int "PCOUNT" 0 |> set V.int "GCOUNT" 1
      |> set V.int "TFIELDS" 1 |> set V.string "TTYPE1" "e"
      |> set V.string "TFORM1" "E8.1" |> set V.int "TBCOL1" 1)
  in
  let data = " 1.5E-3  1.0E400" in
  let hdu =
    Fits.v h
      (Nx.init Nx.uint8
         [| String.length data |]
         (fun i -> Char.code data.[i.(0)]))
  in
  match T.raw Nx.float64 "e" hdu with
  | Ok _ -> fail "a field past float64's range read"
  | Error e -> contains ~sub:"1.0E400 is past float64's range" e

let descriptor_error () =
  (* The RFC's error format: places first, then what. *)
  let h =
    H.(
      empty
      |> set V.string "XTENSION" "BINTABLE"
      |> set V.int "BITPIX" 8 |> set V.int "NAXIS" 2 |> set V.int "NAXIS1" 8
      |> set V.int "NAXIS2" 2 |> set V.int "PCOUNT" 4 |> set V.int "GCOUNT" 1
      |> set V.int "TFIELDS" 1
      |> set V.string "TTYPE1" "SPECTRUM"
      |> set V.string "TFORM1" "1PI"
      |> set V.string "EXTNAME" "EVENTS")
  in
  let bytes =
    [| 0; 0; 0; 1; 0; 0; 0; 0; 0; 0; 0; 5; 0; 0; 0; 0; 1; 2; 3; 4 |]
  in
  let hdu = Fits.v h (Nx.create Nx.uint8 [| Array.length bytes |] bytes) in
  equal
    (result (array int) string)
    (Error
       "HDU 0 (EVENTS), column 1 (SPECTRUM), row 1: the descriptor's 5 int16 \
        at heap byte 0 end past the heap's 4 bytes")
    (Result.map
       (fun r -> Nx.to_array (Nx_ragged.values r))
       (T.ragged Nx.int16 "SPECTRUM" hdu));
  equal
    (result (array int) string)
    (Ok [| 258 |])
    (Result.map
       (fun r -> Nx.to_array (Nx_ragged.values r))
       (T.ragged ~rows:(0, 1) Nx.int16 "SPECTRUM" hdu))

(* Writing *)

let read_back hdus =
  let path = temp_file ~suffix:".fits" () in
  require_ok (Fits.write path hdus);
  let back = require_ok (Fits.read path) in
  List.iter
    (fun h ->
      equal (result Verified.coverage string) (Ok Fits.Hdu) (Fits.verify h))
    back;
  back

(* astropy sums the fill of an ASCII table's last block, which is blanks. *)
let verify_reference () =
  List.iter
    (fun h ->
      equal (result Verified.coverage string) (Ok Fits.Hdu) (Fits.verify h))
    (Lazy.force hdus)

let ascii_written () = ignore (read_back [ asc () ] : Fits.hdu list)

(* The last byte of a written ASCII table's file is a space of its fill. *)
let ascii_fill_changed () =
  let path = temp_file ~suffix:".fits" () in
  require_ok (Fits.write path [ asc () ]);
  let verify path = Fits.verify (List.nth (require_ok (Fits.read path)) 1) in
  equal ~msg:"as written"
    (result Verified.coverage string)
    (Ok Fits.Hdu) (verify path);
  let b =
    Bytes.of_string (In_channel.with_open_bin path In_channel.input_all)
  in
  Bytes.set b (Bytes.length b - 1) 'X';
  let changed = temp_file ~suffix:".fits" () in
  Out_channel.with_open_bin changed (fun oc -> Out_channel.output_bytes oc b);
  is_error (verify changed)

let bytes_of (Nx.P t) =
  Nx.to_array
    (Nx.bitcast Nx.uint8 (Nx.copy (Nx.reshape [| Nx.numel t |] t)))

let round_trip () =
  (* A table written reads back as its columns. *)
  (* Text grids are not written; the rest is. *)
  let cols =
    List.filter (fun (n, _, _) -> n <> "grid") (require_ok (T.read (cat ())))
  in
  let h = H.(empty |> set V.string "EXTNAME" "COPY") in
  let written = require_ok (T.hdu h cols) in
  let back = List.nth (read_back [ written ]) 1 in
  let cols' = require_ok (T.read back) in
  equal (list string)
    (List.map (fun (n, _, _) -> n) cols)
    (List.map (fun (n, _, _) -> n) cols');
  List.iter2
    (fun (n, c, d) (_, c', d') ->
      equal ~msg:n (list string) (H.records c) (H.records c');
      match (d, d') with
      | ( T.Array { values = Nx.P a; validity = va },
          T.Array { values = Nx.P b; validity = vb } ) ->
          equal ~msg:n (array int) (Nx.shape a) (Nx.shape b);
          (match (Nx.dtype a, Nx.dtype b) with
          | Bit, Bit ->
              equal ~msg:n (array bool)
                (Nx.to_array (Nx.cast Nx.bool a))
                (Nx.to_array (Nx.cast Nx.bool b))
          | Bool, Bool ->
              equal ~msg:n (array bool)
                (Nx.to_array (Nx.cast Nx.bool a))
                (Nx.to_array (Nx.cast Nx.bool b))
          | _ ->
              (* An undefined cell holds the writer's own marker. *)
              let defined x v =
                match v with
                | None -> x
                | Some v -> Nx.where (Nx.cast Nx.bool v) x (Nx.zeros_like x)
              in
              equal ~msg:n (array int)
                (bytes_of (Nx.P (defined a va)))
                (bytes_of (Nx.P (defined b vb))));
          equal ~msg:n
            (option (array bool))
            (Option.map Nx.to_array va)
            (Option.map Nx.to_array vb)
      | T.Lists { values = a; _ }, T.Lists { values = b; _ } ->
          equal ~msg:n (array int64)
            (Nx.to_array (Nx_ragged.lengths a))
            (Nx.to_array (Nx_ragged.lengths b));
          equal ~msg:n (array int)
            (bytes_of (Nx.P (Nx_ragged.values a)))
            (bytes_of (Nx.P (Nx_ragged.values b)))
      | T.Text a, T.Text b ->
          equal ~msg:n (array string) (Nx_ragged.to_strings a)
            (Nx_ragged.to_strings b)
      | _ -> fail (n ^ ": the column's kind changed"))
    cols cols';
  equal
    (result (option string) string)
    (Ok (Some "deg"))
    (H.find V.string "TUNIT2" (Fits.header back))

let streamed () =
  (* Rows of 520 bytes over 10000 rows pass one 4 MiB slab: the streamed
     write gives the in-memory encoding's bytes, and reads back. *)
  let rows = 10_000 in
  let vec =
    Nx.init Nx.float64 [| rows; 64 |] (fun i ->
        Float.of_int ((i.(0) * 64) + i.(1)))
  in
  let lengths =
    Nx.init Nx.int64 [| rows |] (fun i -> Int64.of_int (i.(0) mod 4))
  in
  let total = Int64.to_int (Nx.item [] (Nx.sum lengths)) in
  let lists =
    Nx_ragged.of_lengths lengths
      (Nx.init Nx.int16 [| total |] (fun i -> i.(0) mod 1000))
  in
  let q = Nx.init Nx.int32 [| rows |] (fun i -> Int32.of_int i.(0)) in
  let valid =
    Nx.cast Nx.bit (Nx.init Nx.bool [| rows |] (fun i -> i.(0) mod 7 <> 0))
  in
  let columns =
    [
      ("vec", H.empty, T.Array { values = Nx.P vec; validity = None });
      ("q", H.empty, T.Array { values = Nx.P q; validity = Some valid });
      ("l", H.empty, T.Lists { values = lists; validity = None });
    ]
  in
  let file hdu =
    let path = temp_file ~suffix:".fits" () in
    require_ok (Fits.write path [ hdu ]);
    In_channel.with_open_bin path In_channel.input_all
  in
  let a = file (require_ok (T.hdu H.empty columns)) in
  let x = require_ok (T.hdu H.empty columns) in
  let b = file (Fits.v (Fits.header x) (Fits.data x)) in
  equal string
    (Digest.to_hex (Digest.string a))
    (Digest.to_hex (Digest.string b));
  let back =
    List.nth
      (require_ok
         (Fits.of_bytes ~name:"s"
            (Nx.init Nx.uint8
               [| String.length a |]
               (fun i -> Char.code a.[i.(0)]))))
      1
  in
  equal (array float_exact) (Nx.to_array vec)
    (Nx.to_array (require_ok (T.raw Nx.float64 "vec" back)));
  equal (array int)
    (Nx.to_array (Nx_ragged.values lists))
    (Nx.to_array (Nx_ragged.values (require_ok (T.ragged Nx.int16 "l" back))));
  equal
    (option (array bool))
    (Some (Nx.to_array (Nx.cast Nx.bool valid)))
    (Option.map
       (fun v -> Nx.to_array (Nx.cast Nx.bool v))
       (require_ok (T.validity "q" back)))

let nulls () =
  let v = Nx.create Nx.int16 [| 4 |] [| -32768; 1; 2; 3 |] in
  let valid =
    Nx.cast Nx.bit (Nx.create Nx.bool [| 4 |] [| true; false; true; true |])
  in
  let t =
    require_ok
      (T.hdu H.empty
         [ ("q", H.empty, T.Array { values = Nx.P v; validity = Some valid }) ])
  in
  (* -32768 is held by a valid cell, so TNULL is the next free value. *)
  equal (result string string) (Ok "-32767")
    (H.get V.text "TNULL1" (Fits.header t));
  equal
    (result (option (array bool)) string)
    (Ok (Some [| true; false; true; true |]))
    (Result.map (Option.map Nx.to_array) (T.validity "q" t));
  (* A validity without a false element reads back as none. *)
  let t =
    require_ok
      (T.hdu H.empty
         [
           ( "q",
             H.empty,
             T.Array
               { values = Nx.P v; validity = Some (Nx.ones Nx.bit [| 4 |]) } );
         ])
  in
  equal
    (result (option string) string)
    (Ok None)
    (H.find V.text "TNULL1" (Fits.header t));
  equal
    (result (option (array bool)) string)
    (Ok None)
    (Result.map (Option.map Nx.to_array) (T.validity "q" t));
  (* Every uint8 value held by a valid cell leaves no TNULL. *)
  let full = Nx.init Nx.uint8 [| 257 |] (fun i -> i.(0) mod 256) in
  let valid =
    Nx.cast Nx.bit (Nx.init Nx.bool [| 257 |] (fun i -> i.(0) < 256))
  in
  (match
     T.hdu H.empty
       [ ("b", H.empty, T.Array { values = Nx.P full; validity = Some valid }) ]
   with
  | Ok _ -> fail "a full uint8 column written"
  | Error e -> contains ~sub:"int16" e);
  (* NaN in a valid float cell reads back undefined. *)
  let f = Nx.create Nx.float32 [| 2 |] [| Float.nan; 1. |] in
  let t =
    require_ok
      (T.hdu H.empty
         [ ("f", H.empty, T.Array { values = Nx.P f; validity = None }) ])
  in
  equal
    (result (option (array bool)) string)
    (Ok (Some [| false; true |]))
    (Result.map (Option.map Nx.to_array) (T.validity "f" t))

let text_errors () =
  let r s = Nx_ragged.of_strings [| s |] in
  is_error (T.hdu H.empty [ ("s", H.empty, T.Text (r "trailing ")) ]);
  is_error (T.hdu H.empty [ ("s", H.empty, T.Text (r "caf\xc3\xa9")) ]);
  is_ok (T.hdu H.empty [ ("s", H.empty, T.Text (r " lead")) ]);
  raises_match Exn.invalid_arg (fun () ->
      T.hdu H.empty
        [
          ( "a",
            H.empty,
            T.Array
              { values = Nx.P (Nx.zeros Nx.float32 [| 2 |]); validity = None }
          );
          ( "b",
            H.empty,
            T.Array
              { values = Nx.P (Nx.zeros Nx.float32 [| 3 |]); validity = None }
          );
        ]);
  raises_match Exn.invalid_arg (fun () ->
      T.hdu H.empty
        [
          ( "a",
            H.empty,
            T.Array
              { values = Nx.P (Nx.zeros Nx.float16 [| 2 |]); validity = None }
          );
        ])

let reheaded () =
  (* A table described before Fits.with_header is described anew after:
     its errors name the new EXTNAME. *)
  let h = cat () in
  let error hdu = match T.unit "nosuch" hdu with Ok _ -> "" | Error e -> e in
  let head e = List.hd (String.split_on_char ':' e |> List.tl) in
  equal string " HDU 1 (CAT)" (head (error h));
  let h' =
    Fits.with_header (H.set V.string "EXTNAME" "RENAMED" (Fits.header h)) h
  in
  equal string " HDU 1 (RENAMED)" (head (error h'))

let () =
  exit
  @@ run "Fits.Table"
       [
         columns;
         test "physical values and validity" physical;
         test "exactness and lookup" exactness;
         rows_law;
         test "descriptions" described;
         test "a new header describes anew" reheaded;
         test "ASCII fields" ascii_fields;
         test "an ASCII real past float64's range is an Error"
           ascii_past_range;
         test "descriptor errors" descriptor_error;
         test "astropy's checksums verify" verify_reference;
         group "writing"
           [
             test "round trip" round_trip;
             test "an ASCII table verifies" ascii_written;
             test "an ASCII table's changed fill byte fails" ascii_fill_changed;
             test "streamed in slabs" streamed;
             test "TNULL" nulls;
             test "text and caller errors" text_errors;
           ];
       ]
