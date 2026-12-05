(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Talon
open Windtrap
module G = Talon_gen

let show ?(limits = Talon.limits) t = Format.asprintf "%a" (pp_with limits) t
let int8s n = Column.v Type.int8 (Array.init n Fun.id)
let day ymd = Option.get (Time.Date.of_civil ymd)
let bytes xs = Array.map (Option.map Binary.of_string) xs

(* [refusal f] is the message of the [Invalid_argument] that [f] raises. *)
let refusal f =
  match f () with _ -> fail "no exception" | exception Invalid_argument m -> m

(* Types *)

let numbers =
  v
    [
      ("bool", Column.of_options Type.bool [| Some true; Some false; None |]);
      ("int8", Column.of_options Type.int8 [| Some (-128); Some 127; None |]);
      ( "int64",
        Column.of_options Type.int64 [| Some min_int; Some max_int; None |] );
      ( "wide",
        Column.of_tensor
          (Nx.create Nx.int64 [| 3 |] [| Int64.min_int; Int64.max_int; 0L |]) );
      ( "uint64",
        Column.of_tensor (Nx.create Nx.uint64 [| 3 |] [| -1L; 0L; 1L |]) );
    ]

let texts =
  v
    [
      ( "string",
        Column.of_options Type.string
          [|
            Some "naïve";
            Some "日本語";
            Some "";
            Some "a\tb\n";
            Some "\"q\" \\";
            None;
          |] );
      ( "binary",
        Column.of_options Type.binary
          (bytes
             [|
               Some "\xff\x00ab"; Some "é"; None; Some ""; Some "x"; Some "\x7f";
             |]) );
      ( "category",
        Column.of_options
          (Type.categorical [| "low"; "high" |])
          [|
            Some "low"; Some "high"; None; Some "low"; Some "low"; Some "high";
          |] );
    ]

let temporal =
  let span ns = Some (Time.Span.of_ns ns) in
  v
    [
      ( "date",
        Column.of_options Type.date
          [|
            Some (day (2024, 3, 15));
            Some (day (-44, 3, 15));
            Some (day (12345, 1, 1));
            None;
          |] );
      ( "clock",
        Column.of_options (Type.clock Ms)
          [| span 34_200_000_000_000L; span 0L; span 1_500_000_000L; None |] );
      ( "duration",
        Column.of_options (Type.duration Ns)
          [| span (-250_000L); span 5_400_000_000_000L; span 0L; None |] );
      ( "datetime",
        Column.of_options (Type.wall Ns)
          [|
            Some (Time.of_ns 1_500_000_000L);
            Some (Time.of_ns (-1L));
            Some (Time.of_ns 1_710_495_000_000_000_000L);
            None;
          |] );
      ( "zoned",
        Column.of_options (Type.instant Ms)
          [|
            Some (Time.of_ns 1_710_495_000_500_000_000L);
            Some (Time.of_ns 0L);
            None;
            Some (Time.of_ns (-86_400_000_000_000L));
          |] );
    ]

let compound =
  let record x =
    Some Record.(empty |> add Kind.int "x" x |> add Kind.string "s" (Some "a"))
  in
  let uuid = Type.ext ~name:"uuid" Type.string in
  let storage = Column.layout (Column.v Type.string [| "0f"; "1e" |]) in
  v
    [
      ( "list",
        Column.of_options (Type.list Type.string)
          [| Some [| "a"; "b" |]; Some [||] |] );
      ( "record",
        Column.of_options
          (Type.record [ ("x", Any Type.int8); ("s", Any Type.string) ])
          [| record (Some 1); record None |] );
      ("tensor", Column.of_tensor (Nx.zeros Nx.float32 [| 2; 3 |]));
      ("uuid", Result.get_ok (Column.of_layout (Any uuid) storage));
    ]

let floats =
  let f64 xs = Column.of_options Type.float64 xs in
  v
    [
      ("mean", f64 [| Some 58.; Some 53.4213567; Some 29.; None; Some 0. |]);
      ("fraction", f64 [| Some 0.125; Some 2.; Some 1e5; None; Some (-1.) |]);
      ("tiny", f64 [| Some 1e-9; Some 1.; Some 0.; None; Some 2. |]);
      ("huge", f64 [| Some 1e16; Some (-1.); Some 0.; None; Some 3. |]);
      ( "special",
        f64
          [|
            Some Float.nan;
            Some Float.infinity;
            Some Float.neg_infinity;
            None;
            Some (-0.);
          |] );
      ( "float32",
        Column.of_options Type.float32
          [| Some 0.1; Some 100.; None; None; Some 1. |] );
      ( "float16",
        Column.of_options Type.float16
          [| Some 65504.; Some 0.5; None; None; Some 1. |] );
    ]

let types =
  [
    test "aligns numbers right and writes values outside int in full" (fun () ->
        expect (show numbers)
        @@ __POS_OF__
             {|
            table 3 rows × 5 columns
             bool   int8  int64                 wide                  uint64
             bool   int8  int64                 int64                 uint64
             true   -128  -4611686018427387904  -9223372036854775808  18446744073709551615
             false   127   4611686018427387903   9223372036854775807                     0
             ∅         ∅                     ∅                     0                     1
            |});
    test "shows text as it reads, escaping controls and bytes outside UTF-8"
      (fun () ->
        expect (show texts)
        @@ __POS_OF__
             {|
          table 6 rows × 3 columns
           string      binary      category
           string      binary      categorical["low", "high"]
           naïve       \xff\x00ab  low
           日本語         é           high
                       ∅           ∅
           a\x09b\x0a              low
           "q" \       x           low
           ∅           \x7f        high
          |});
    test "shows temporal values in their text form" (fun () ->
        expect (show temporal)
        @@ __POS_OF__
             {|
            table 4 rows × 5 columns
             date          clock      duration      datetime                       zoned
             date          clock[ms]  duration[ns]  datetime[ns]                   datetime[ms, UTC]
             2024-03-15    9h30m      -250us        1970-01-01T00:00:01.5          2024-03-15T09:30:00.5Z
             -0044-03-15   0s         1h30m         1969-12-31T23:59:59.999999999  1970-01-01T00:00:00Z
             +12345-01-01  1s500ms    0s            2024-03-15T09:30:00            ∅
             ∅             ∅          ∅             ∅                              1969-12-31T00:00:00Z
            |});
    test
      "shows lists as OCaml lists, records and tensors by kind, extensions as \
       storage" (fun () ->
        expect (show compound)
        @@ __POS_OF__
             {|
            table 2 rows × 4 columns
             list          record                    tensor              uuid
             list[string]  record[x int8, s string]  tensor[float32, 3]  ext[uuid, string]
             ["a"; "b"]    <record>                  <tensor>            0f
             []            <record>                  <tensor>            1e
            |});
    test "shows a column's floats with one number of decimals" (fun () ->
        expect (show floats)
        @@ __POS_OF__
             {|
            table 5 rows × 7 columns
             mean     fraction       tiny         huge          special  float32     float16
             float64  float64        float64      float64       float64  float32     float16
             58.0000       0.125000  1.00000e-09   1.00000e+16      nan    0.100000  65504.000000
             53.4214       2.000000  1.00000e+00  -1.00000e+00      inf  100.000000      0.500000
             29.0000  100000.000000  0.00000e+00   0.00000e+00     -inf           ∅             ∅
                   ∅              ∅            ∅             ∅        ∅           ∅             ∅
              0.0000      -1.000000  2.00000e+00   3.00000e+00       -0    1.000000      1.000000
            |});
  ]

(* [float_cell x] is the cell display shows for [x] alone in a column. *)
let float_cell x =
  let t = v [ ("x", Column.v Type.float64 [| x |]) ] in
  String.trim (List.nth (String.split_on_char '\n' (show t)) 3)

(* Six significant digits of a value, in the fewest decimals up to six. *)
let float_decimals =
  cases
    "shows a lone float in the fewest decimals, up to six, that give six \
     significant digits"
    ~id:(fun (x, _) -> Printf.sprintf "%.17g" x)
    [
      (0.1, "0.100000");
      (0.09999996, "0.100000");
      (99.99996, "100.000");
      (123456., "123456");
      (1234567., "1234567");
    ]
    (fun (x, expected) -> equal string expected (float_cell x))

(* Where scientific notation starts and how it is written is not promised. *)
let scientific () =
  let cell x = Printf.sprintf "%.17g  %s" x (float_cell x) in
  let xs = [ 0.099; -0.099; 9999999999999998.; 1e16; -1e16; 1e-300 ] in
  expect (String.concat "\n" (List.map cell (xs @ [ Float.min_float /. 2. ])))
  @@ __POS_OF__
       {|
    0.099000000000000005  9.90000e-02
    -0.099000000000000005  -9.90000e-02
    9999999999999998  9999999999999998
    10000000000000000  1.00000e+16
    -10000000000000000  -1.00000e+16
    1e-300  1.00000e-300
    1.1125369292536007e-308  1.11254e-308
    |}

(* Rounding *)

(* A float shows its exact value rounded once to its last shown digit, to
   nearest, ties to even, on every system. A C runtime that keeps 17 digits and
   rounds from those rounds twice, and one that rounds ties away from zero
   writes the odd neighbour. 12345.15 is 12345.149999999999636..., whose 17
   digits are the tie 12345.150000000000. *)
let float_ties =
  cases "shows a lone float rounded once, ties to even"
    ~id:(fun (x, _) -> Printf.sprintf "%h" x)
    [
      (123456.5, "123456");
      (123457.5, "123458");
      (12345.25, "12345.2");
      (12345.75, "12345.8");
      (-12345.25, "-12345.2");
      (12345.15, "12345.1");
      (0x1p-10, "9.76562e-04");
      (1.000005e16, "1.00000e+16");
      (1.000015e16, "1.00002e+16");
      (5e-324, "4.94066e-324");
      (Float.max_float, "1.79769e+308");
    ]
    (fun (x, expected) -> equal string expected (float_cell x))

(* [grid cell] is the number of digits after the point of [cell] and the
   exponent of its last digit. *)
let grid cell =
  let e = String.index_opt cell 'e' in
  let mantissa = match e with Some i -> String.sub cell 0 i | None -> cell in
  let p =
    match String.index_opt mantissa '.' with
    | Some j -> String.length mantissa - j - 1
    | None -> 0
  in
  let exponent =
    match e with
    | Some i ->
        int_of_string (String.sub cell (i + 1) (String.length cell - i - 1))
    | None -> 0
  in
  (p, exponent - p)

(* [near_tie (d, e) k] is whether the decimal [(d, e)] is not the tie between
   two multiples of [10^k] next to it but rounds to it at 17 significant digits:
   a printer that keeps 17 digits rounds it twice. *)
let near_tie (d, e) k =
  let cut = String.length d + e - k in
  if cut < 1 || cut >= String.length d || cut > 16 then false
  else
    let tie = (String.sub d 0 cut ^ "5", k - 1) in
    (* The tie, of [cut + 1] digits, padded to 17, then half a unit of its 17th
       digit on either side. *)
    let v = int_of_string (fst tie ^ String.make (16 - cut) '0') * 10 in
    let at = snd tie - (16 - cut) - 1 in
    let lo = Talon_decimal.normalize (string_of_int (v - 5)) at in
    let hi = Talon_decimal.normalize (string_of_int (v + 5)) at in
    Talon_decimal.compare_decimal (d, e) tie <> 0
    && Talon_decimal.compare_decimal lo (d, e) < 0
    && Talon_decimal.compare_decimal (d, e) hi < 0

(* Floats: any double, subnormals, multiples of 1/8, whose digits often end in a
   tie at the sixth or seventh digit, short decimals, which carry into a new
   digit when they round up from nines, and the floats nearest 7-digit decimals
   ending in 5, often near a tie at the sixth digit, which shows where a float
   shows six significant digits. *)
let drawn_floats =
  let open Gen in
  let eighths = map (fun n -> float_of_int n /. 8.) (int_range 0 (1 lsl 24)) in
  let decimal =
    let+ d = int_range 1 9_999_999 and+ j = int_range (-320) 300 in
    float_of_string (Printf.sprintf "%de%d" d j)
  in
  let fives =
    let+ m = int_range 100_000 999_999
    and+ j = one_of [ int_range (-300) (-1); int_range 10 290 ] in
    float_of_string (Printf.sprintf "%d5e%d" m j)
  in
  let magnitude =
    frequency
      [
        (2, map Float.abs float);
        (1, map Int64.float_of_bits (int64_range 1L 0xF_FFFF_FFFF_FFFFL));
        (2, eighths);
        (1, decimal);
        (2, fives);
      ]
  in
  map (fun (x, neg) -> if neg then -.x else x) (pair magnitude bool)
  |> with_pp (fun ppf x -> Format.fprintf ppf "%h" x)

let float_rounding =
  prop "shows a lone float's exact value rounded once to its last digit"
    ~count:1000 drawn_floats (fun x ->
      if Float.is_finite x then begin
        let cell = float_cell x in
        let p, k = grid cell in
        let d, e = Talon_decimal.decimal x in
        let scientific = String.contains cell 'e' in
        cover "fixed" (not scientific);
        cover "scientific" scientific;
        cover "a tie" (d <> "" && e = k - 1 && d.[String.length d - 1] = '5');
        cover "near a tie" (near_tie (d, e) k);
        let negative = Float.sign_bit x in
        let expected =
          if scientific then Talon_decimal.format_e p negative (d, e)
          else Talon_decimal.format_f p negative (d, e)
        in
        equal string expected cell
      end)

(* Elision *)

let rows_limits = { Talon.limits with head = 2; tail = 1 }

let elision =
  [
    test "shows the first and last rows of a table past head + tail rows"
      (fun () ->
        expect (show (v [ ("i", int8s 12) ]))
        @@ __POS_OF__
             {|
            table 12 rows × 1 column
             i
             int8
                0
                1
                2
                3
                4
             ⋮
                7
                8
                9
               10
               11
             2 rows not shown
            |});
    test "shows head + tail rows in full" (fun () ->
        expect (show ~limits:rows_limits (v [ ("i", int8s 3) ]))
        @@ __POS_OF__
             {|
            table 3 rows × 1 column
             i
             int8
                0
                1
                2
            |});
    test "elides one row past head + tail" (fun () ->
        expect (show ~limits:rows_limits (v [ ("i", int8s 4) ]))
        @@ __POS_OF__
             {|
            table 4 rows × 1 column
             i
             int8
                0
                1
             ⋮
                3
             1 row not shown
            |});
    test "shows only the elision with no head and no tail" (fun () ->
        let limits = { rows_limits with head = 0; tail = 0 } in
        expect (show ~limits (v [ ("i", int8s 2) ]))
        @@ __POS_OF__
             {|
            table 2 rows × 1 column
             i
             int8
             ⋮
             2 rows not shown
            |});
    test "names the columns past columns on a last line" (fun () ->
        let name i = String.make 1 (Char.chr (Char.code 'a' + i)) in
        let t = v (List.init 14 (fun i -> (name i, int8s 1))) in
        expect (show t)
        @@ __POS_OF__
             {|
            table 1 row × 14 columns
             a     b     c     d     e     f     g     h     i     j     k     l
             int8  int8  int8  int8  int8  int8  int8  int8  int8  int8  int8  int8
                0     0     0     0     0     0     0     0     0     0     0     0
             2 columns not shown: m, n
            |});
    test "names every column on the last line when it shows none" (fun () ->
        let limits = { Talon.limits with columns = 0 } in
        expect (show ~limits (v [ ("a", int8s 2); ("b c", int8s 2) ]))
        @@ __POS_OF__
             {|
            table 2 rows × 2 columns
             2 columns not shown: a, "b c"
            |});
    test "cuts cells, names and types past width, never inside an escape"
      (fun () ->
        let limits = { Talon.limits with width = 4 } in
        let t =
          v
            [
              ( "a_long_name",
                Column.v Type.string [| "abcdefgh"; "ab\x01cd"; "abcd" |] );
              ( "n",
                Column.v (Type.list Type.int8) [| [| 1; 2 |]; [||]; [| 3 |] |]
              );
            ]
        in
        expect (show ~limits t)
        @@ __POS_OF__
             {|
            table 3 rows × 2 columns
             a_l…  n
             str…  lis…
             abc…  [1;…
             ab…   []
             abcd  [3]
            |});
    test "shows a table without columns or rows as its header alone" (fun () ->
        expect (show (v ~rows:0 []))
        @@ __POS_OF__ {| table 0 rows × 0 columns |});
    test "shows a column without rows as its name and type" (fun () ->
        expect (show (v [ ("", int8s 0) ]))
        @@ __POS_OF__
             {|
            table 0 rows × 1 column
             ""
             int8
            |});
    test "shows a table of one row and one column" (fun () ->
        expect (show (v [ ("x", int8s 1) ]))
        @@ __POS_OF__
             {|
            table 1 row × 1 column
             x
             int8
                0
            |});
  ]

(* Limits *)

let limits_test () =
  let l = Talon.limits in
  equal (list int) [ 5; 5; 12; 32 ] [ l.head; l.tail; l.columns; l.width ]

let refusals () =
  let l = Talon.limits in
  let with_limits limits () = show ~limits numbers in
  expect (refusal (with_limits { l with head = -1 }))
  @@ __POS_OF__ {| Talon.pp_with: head is -1, negative |};
  expect (refusal (with_limits { l with tail = -1 }))
  @@ __POS_OF__ {| Talon.pp_with: tail is -1, negative |};
  expect (refusal (with_limits { l with columns = -2 }))
  @@ __POS_OF__ {| Talon.pp_with: columns is -2, negative |};
  expect (refusal (with_limits { l with width = 0 }))
  @@ __POS_OF__ {| Talon.pp_with: width is 0, not positive |}

(* Laws *)

let blind_to_batching =
  let limits = { Talon.limits with head = 2; tail = 2 } in
  let gen =
    Gen.bind G.sample (fun (G.Sample (ty, vs)) ->
        let t = v [ ("a", Column.of_options ty vs) ] in
        Gen.pair
          (Gen.constant
             ~pp:(fun ppf t -> Format.pp_print_string ppf (show t))
             t)
          (G.split t))
  in
  prop "is the same whatever the table's batches" gen (fun (t, s) ->
      cover "elided" (rows t > 4);
      cover "several batches" (List.length (batches s) > 1);
      equal text (show ~limits t) (show ~limits s))

(* Types with a text form, drawn as display shows them as they read. *)
type form = Form : 'a Type.t * 'a Gen.t -> form

let readable =
  let piece =
    Gen.of_list [ ""; "a"; "é"; "日本"; "𝄞"; ","; " "; "\""; "\\"; "∅" ]
  in
  Gen.map (String.concat "") (Gen.list ~size:(Gen.int_range 0 3) piece)

let forms =
  let drawn ty = Form (ty, Option.get (G.value ty)) in
  Type.
    [
      drawn bool;
      drawn int8;
      drawn int16;
      drawn int32;
      drawn int64;
      drawn uint8;
      drawn uint16;
      drawn uint32;
      drawn uint64;
      Form (string, readable);
      Form (binary, Gen.map Binary.of_string readable);
      drawn (categorical [| "a"; "é"; ""; " x " |]);
      drawn date;
      drawn (wall Ns);
      drawn (wall Us);
      drawn (instant S);
      drawn (instant Ms);
    ]

let shown =
  Gen.with_pp G.pp_sample
    (Gen.bind (Gen.of_list forms) (fun (Form (ty, g)) ->
         Gen.map
           (fun vs -> G.Sample (ty, Array.map Option.some vs))
           (Gen.array ~size:(Gen.int_range 1 20) g)))

(* [cells ty vs] is the text of the cells that display shows for [vs]. Text
   aligns left after the line's space, other values are trimmed. *)
let cells (type a) (ty : a Type.t) vs =
  let n = Array.length vs in
  let limits = { head = n; tail = 0; columns = 1; width = max_int } in
  let lines =
    String.split_on_char '\n' (show ~limits (v [ ("a", Column.v ty vs) ]))
  in
  let cell line =
    match ty with
    | String | Binary | Categorical _ ->
        String.sub line 1 (String.length line - 1)
    | _ -> String.trim line
  in
  List.map cell (List.filteri (fun i _ -> i >= 3) lines)

let type_name ty = Format.asprintf "%a" Type.pp ty

(* Each of the 17 types is drawn in a case of 17: at 400 cases one is missed
   with probability (16/17)^400 = 3e-11. *)
let reads_back =
  prop ~count:400 "shows values in the text Column.parse reads" shown
    (fun (G.Sample (ty, vs)) ->
      List.iter
        (fun (Form (t, _)) ->
          cover (type_name t) (String.equal (type_name t) (type_name ty)))
        forms;
      let vs = Array.map Option.get vs in
      let parse texts =
        let c = Column.v Type.string (Array.of_list texts) in
        let pp ppf (row, why) = Format.fprintf ppf "row %d: %s" row why in
        Column.values (Type.kind ty) (require_ok ~pp (Column.parse (Any ty) c))
      in
      Law.round_trip (array (G.witness ty)) (list string) (cells ty) parse vs)

let () =
  exit
    (run "Display"
       [
         group "limits"
           [
             test "is five rows at each end, twelve columns, 32 values wide"
               limits_test;
           ];
         group "pp"
           [
             test "is pp_with limits" (fun () ->
                 let t = v [ ("i", int8s 40) ] in
                 equal text (show t) (Format.asprintf "%a" pp t));
           ];
         group "pp_with"
           (types
           @ [
               float_decimals;
               float_ties;
               float_rounding;
               test
                 "shows a column in scientific notation when a value needs it"
                 scientific;
             ]
           @ elision
           @ [
               test "raises on a negative limit or a width of 0" refusals;
               blind_to_batching;
               reads_back;
             ]);
       ])
