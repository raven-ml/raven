(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* TIFF. Files built here byte by byte from TIFF 6.0, BigTIFF and Adobe's notes
   load as the raster they encode, for every value of a tag nx.io reads, packed
   samples of every width among them; every other value is refused, naming its
   tag; a raster saved loads as itself, bit for bit, with its tags; files GDAL
   wrote load as the arrays it was given, and a tile of a Sentinel-2 file as
   GDAL decodes it; a file cut short or corrupted is an [Error] naming it, and
   never anything else. *)

open Windtrap
open Io_support
module T = Nx_io.Tiff

(* Byte order *)

(* A file's form: its byte order, MM (big-endian) or II, and BigTIFF's 8-byte
   offsets or classic TIFF's 4. *)
type form = { mm : bool; bigtiff : bool }

let pp_form ppf f =
  Format.fprintf ppf "%s %s"
    (if f.mm then "MM" else "II")
    (if f.bigtiff then "BigTIFF" else "classic")

(* [n] in [w] bytes, in [f]'s byte order. *)
let num f w n =
  String.init w (fun i ->
      let k = if f.mm then w - 1 - i else i in
      let b = Int64.logand (Int64.shift_right_logical n (8 * k)) 0xffL in
      Char.chr (Int64.to_int b))

let u16 f n = num f 2 (Int64.of_int n)
let u32 f n = num f 4 (Int64.of_int n)
let word f n = if f.bigtiff then num f 8 (Int64.of_int n) else u32 f n

(* Fields *)

(* A field: its tag, type, count and values as the file holds them. *)
type field = { tag : int; typ : int; count : int; data : string }

let field tag typ count data = { tag; typ; count; data }
let values put vs = String.concat "" (List.map put vs)
let short f tag vs = field tag 3 (List.length vs) (values (u16 f) vs)
let long f tag vs = field tag 4 (List.length vs) (values (u32 f) vs)

let long8 f tag vs =
  field tag 16 (List.length vs) (values (fun v -> num f 8 (Int64.of_int v)) vs)

(* Offsets and counts: LONG in classic TIFF, LONG8 in BigTIFF. *)
let offsets f tag vs = if f.bigtiff then long8 f tag vs else long f tag vs

(* [replace fd fs] is [fs] with its field of [fd]'s tag replaced by [fd], [drop
   tag fs] without it. *)
let replace fd fs = fd :: List.filter (fun x -> x.tag <> fd.tag) fs
let drop tag fs = List.filter (fun x -> x.tag <> tag) fs
let by_tag fs = List.sort (fun a b -> Int.compare a.tag b.tag) fs

(* Files *)

(* The file of [f] whose IFDs each hold [blobs], written first after the header,
   and [fields at], given each blob's offset. The IFDs follow the data they
   describe, which TIFF 6.0 allows ("an Image File Directory may follow the
   image data it describes"), each with its values after it. *)
let build f ifds =
  let b = Buffer.create 1024 in
  let wide = if f.bigtiff then 8 else 4 in
  let entry = if f.bigtiff then 20 else 12 in
  Buffer.add_string b (if f.mm then "MM" else "II");
  if f.bigtiff then Buffer.add_string b (u16 f 43 ^ u16 f 8 ^ u16 f 0)
  else Buffer.add_string b (u16 f 42);
  let link = ref (Buffer.length b) in
  Buffer.add_string b (String.make wide '\000');
  let place s =
    let at = Buffer.length b in
    Buffer.add_string b s;
    at
  in
  let ifds =
    List.map (fun (blobs, fields) -> fields (List.map place blobs)) ifds
  in
  let patch at n =
    let s = Buffer.to_bytes b in
    Bytes.blit_string (word f n) 0 s at wide;
    Buffer.clear b;
    Buffer.add_bytes b s
  in
  List.iter
    (fun fields ->
      if Buffer.length b mod 2 = 1 then Buffer.add_char b '\000';
      patch !link (Buffer.length b);
      let n = List.length fields in
      let count = if f.bigtiff then 8 else 2 in
      let after = Buffer.length b + count + (n * entry) + wide in
      let tail = Buffer.create 256 in
      Buffer.add_string b (if f.bigtiff then word f n else u16 f n);
      List.iter
        (fun fd ->
          Buffer.add_string b (u16 f fd.tag ^ u16 f fd.typ);
          Buffer.add_string b
            (if f.bigtiff then num f 8 (Int64.of_int fd.count)
             else u32 f fd.count);
          let len = String.length fd.data in
          if len <= wide then
            Buffer.add_string b (fd.data ^ String.make (wide - len) '\000')
          else begin
            Buffer.add_string b (word f (after + Buffer.length tail));
            Buffer.add_string tail fd.data;
            if Buffer.length tail mod 2 = 1 then Buffer.add_char tail '\000'
          end)
        fields;
      link := Buffer.length b;
      Buffer.add_string b (String.make wide '\000');
      Buffer.add_buffer b tail)
    ifds;
  Buffer.contents b

(* Rasters *)

(* A raster's samples as their bits, row-major: [h] rows of [w] pixels of [c]
   samples of [bits] bits each, of SampleFormat [format]. *)
type raster = {
  h : int;
  w : int;
  c : int;
  bits : int;
  format : int;
  samples : int64 array;
}

(* The samples of [x], of shape [[|h; w; c|]], as their bits. *)
let raster (Nx.P x) =
  let dt = Nx.dtype x in
  let h, w, c =
    match Nx.shape x with [| h; w; c |] -> (h, w, c) | _ -> assert false
  in
  let k = D.bytes dt 1 in
  let b = bytes x in
  let sample i =
    let v = ref 0L in
    for j = k - 1 downto 0 do
      let j = if Sys.big_endian then k - 1 - j else j in
      v := Int64.logor (Int64.shift_left !v 8) (Int64.of_int b.((i * k) + j))
    done;
    !v
  in
  let format = match D.kind dt with D.Float -> 3 | D.Signed -> 2 | _ -> 1 in
  { h; w; c; bits = 8 * k; format; samples = Array.init (h * w * c) sample }

(* How a built file cuts and stores its raster: strips of rows or tiles of rows
   by columns, Compression 1, 5 or 8, Predictor 1, 2 or 3, and whether a last
   strip holds rows past the raster's. *)
type chunks = Strips of int | Tiles of int * int

type layout = {
  form : form;
  chunks : chunks;
  codec : int;
  predictor : int;
  padded : bool;
}

(* LZW codes of single bytes (TIFF 6.0, section 13), most significant bit first:
   ClearCode, each byte, with a ClearCode every 250 codes so that the table
   never holds string 510 and every code is 9 bits wide, then
   EndOfInformation. *)
let lzw_literals s =
  let b = Buffer.create (String.length s * 2) in
  let acc = ref 0 and bits = ref 0 in
  let put c =
    acc := (!acc lsl 9) lor c;
    bits := !bits + 9;
    while !bits >= 8 do
      bits := !bits - 8;
      Buffer.add_char b (Char.chr ((!acc lsr !bits) land 0xff))
    done;
    acc := !acc land ((1 lsl !bits) - 1)
  in
  put 256;
  String.iteri
    (fun i ch ->
      if i > 0 && i mod 250 = 0 then put 256;
      put (Char.code ch))
    s;
  put 257;
  if !bits > 0 then
    Buffer.add_char b (Char.chr ((!acc lsl (8 - !bits)) land 0xff));
  Buffer.contents b

let mask bits v =
  if bits = 64 then v
  else Int64.logand v (Int64.pred (Int64.shift_left 1L bits))

let byte_of v k =
  Int64.to_int (Int64.logand (Int64.shift_right_logical v (8 * k)) 0xffL)

(* Whether samples of [bits] bits are packed, as TIFF 6.0 stores any width but
   8, 16, 32 and 64 bits: "Otherwise BYTE". *)
let is_packed bits = not (List.mem bits [ 8; 16; 32; 64 ])

(* A row of samples of [bits] bits, packed most significant bit first and padded
   to a byte (TIFF 6.0, section 8, Compression and FillOrder). *)
let pack bits row =
  let b = Bytes.make (((Array.length row * bits) + 7) / 8) '\000' in
  Array.iteri
    (fun i v ->
      for k = 0 to bits - 1 do
        let bit = Int64.shift_right_logical v (bits - 1 - k) in
        if Int64.logand bit 1L = 1L then begin
          let at = (i * bits) + k in
          let old = Char.code (Bytes.get b (at / 8)) in
          Bytes.set b (at / 8) (Char.chr (old lor (0x80 lsr (at mod 8))))
        end
      done)
    row;
  Bytes.to_string b

(* One chunk's rows of samples, [n] to a row, as [l] stores them: after its
   predictor, in its byte order, compressed. *)
let encode l r rows n =
  let bytes = r.bits / 8 in
  let rows = Array.map Array.copy rows in
  if l.predictor = 2 then
    Array.iter
      (fun row ->
        for i = n - 1 downto r.c do
          row.(i) <- mask r.bits (Int64.sub row.(i) row.(i - r.c))
        done)
      rows;
  (* Technical Note 3: byte [k] of every sample, the most significant first,
     then each byte less the byte a pixel before. *)
  let planes row =
    let p =
      Bytes.init (n * bytes) (fun i ->
          Char.chr (byte_of row.(i mod n) (bytes - 1 - (i / n))))
    in
    for i = (n * bytes) - 1 downto r.c do
      let d = Char.code (Bytes.get p i) - Char.code (Bytes.get p (i - r.c)) in
      Bytes.set p i (Char.chr (d land 0xff))
    done;
    Bytes.to_string p
  in
  let row_bytes row =
    if l.predictor = 3 then planes row
    else if is_packed r.bits then pack r.bits row
    else String.concat "" (Array.to_list (Array.map (num l.form bytes) row))
  in
  let raw = String.concat "" (Array.to_list (Array.map row_bytes rows)) in
  match l.codec with
  | 5 -> lzw_literals raw
  | 8 | 32946 -> Lz.Zlib.encode_string raw
  | _ -> raw

let sides l r =
  match l.chunks with Strips k -> (Int.min k r.h, r.w) | Tiles (a, b) -> (a, b)

(* The chunks of [r] as [l] cuts them, each its rows of samples, zero past the
   raster's edges. *)
let cut l r =
  let rows, cols = sides l r in
  let across = (r.w + cols - 1) / cols and down = (r.h + rows - 1) / rows in
  let chunk k =
    let r0 = k / across * rows and c0 = k mod across * cols in
    let n =
      match l.chunks with
      | Strips _ when not l.padded -> Int.min rows (r.h - r0)
      | _ -> rows
    in
    Array.init n (fun i ->
        Array.init (cols * r.c) (fun j ->
            let y = r0 + i and x = c0 + (j / r.c) in
            if y < r.h && x < r.w then
              r.samples.((((y * r.w) + x) * r.c) + (j mod r.c))
            else 0L))
  in
  List.init (across * down) chunk

(* The tags that state [r] cut by [l], given its chunks' offsets [at] and byte
   counts. *)
let fields l r ~at ~counts =
  let f = l.form in
  let per_sample v = List.init r.c (fun _ -> v) in
  let rows, cols = sides l r in
  let chunks =
    match l.chunks with
    | Strips k -> [ offsets f 273 at; long f 278 [ k ]; offsets f 279 counts ]
    | Tiles _ ->
        [
          long f 322 [ cols ];
          long f 323 [ rows ];
          offsets f 324 at;
          offsets f 325 counts;
        ]
  in
  [
    long f 256 [ r.w ];
    long f 257 [ r.h ];
    short f 258 (per_sample r.bits);
    short f 259 [ l.codec ];
    short f 262 [ 1 ];
    short f 277 [ r.c ];
    short f 284 [ 1 ];
    short f 317 [ l.predictor ];
    short f 339 (per_sample r.format);
  ]
  @ chunks

(* An IFD of [blobs] described by [l]'s fields of [r], with [edit]. *)
let ifd ?(edit = Fun.id) l r blobs =
  let counts = List.map String.length blobs in
  (blobs, fun at -> by_tag (edit (fields l r ~at ~counts)))

(* The file of [r] laid out by [l], with [edit] applied to its fields. *)
let blobs l r =
  List.map (fun rows -> encode l r rows (Array.length rows.(0))) (cut l r)

let tiff ?edit l r = build l.form [ ifd ?edit l r (blobs l r) ]

let read_one path =
  Result.bind (Nx_io_unix.load path Nx_io.Tiff.decode) @@ function
  | [ d ] -> T.samples d
  | ds -> failf "%d IFDs" (List.length ds)

let load_one path = Result.error_to_failure (read_one path)

let tags_of path =
  T.tags
    (List.hd
       (Nx_io_unix.load path Nx_io.Tiff.decode |> Result.error_to_failure))

(* Tag values compare structurally, and print as their type and values. *)
let value =
  let pp ppf v =
    let all f a = String.concat " " (Array.to_list (Array.map f a)) in
    let ints = all string_of_int in
    let s =
      match v with
      | T.Byte a -> "BYTE " ^ ints a
      | T.Short a -> "SHORT " ^ ints a
      | T.Long a -> "LONG " ^ ints a
      | T.Sbyte a -> "SBYTE " ^ ints a
      | T.Sshort a -> "SSHORT " ^ ints a
      | T.Slong a -> "SLONG " ^ ints a
      | T.Ascii s -> Printf.sprintf "ASCII %S" s
      | T.Undefined s -> Printf.sprintf "UNDEFINED %S" s
      | T.Rational a | T.Srational a ->
          all (fun (n, d) -> Printf.sprintf "%d/%d" n d) a
      | T.Float a | T.Double a -> all (Printf.sprintf "%h") a
      | T.Long8 a | T.Slong8 a -> all Int64.to_string a
    in
    Format.pp_print_string ppf s
  in
  Testable.make ~pp ~equal:( = )

(* Drawn files *)

let tiff_dtypes =
  D.
    [
      Any Uint8;
      Any Uint16;
      Any Int16;
      Any Uint32;
      Any Int32;
      Any Float32;
      Any Float64;
    ]

(* A raster of [h] rows and [w] columns of [c] samples of [dt], any values. *)
let drawn_raster (D.Any dt) h w c =
  let open Gen in
  let+ vs = array ~size:(constant (h * w * c)) (element dt) in
  Nx.P (Nx.create dt [| h; w; c |] vs)

let pp_dtype ppf (D.Any dt) = D.pp ppf dt

(* Rasters of a dtype TIFF stores: 1 to 40 rows and columns, one in five a
   single row or column, of 1 to 4 samples, any values. *)
let rasters =
  let open Gen in
  let* dt = of_list ~pp:pp_dtype tiff_dtypes in
  let side = frequency [ (1, constant 1); (4, int_range 1 40) ] in
  let* h = side and+ w = side and+ c = int_range 1 4 in
  drawn_raster dt h w c

let layouts (Nx.P x) =
  let open Gen in
  let float = D.is D.Float (Nx.dtype x) in
  let* form = map (fun (mm, bigtiff) -> { mm; bigtiff }) (pair bool bool) in
  let side = int_range 1 3 in
  let tile = map (fun (a, b) -> Tiles (16 * a, 16 * b)) (pair side side) in
  let* chunks = one_of [ map (fun k -> Strips k) (int_range 1 50); tile ] in
  let* codec = frequency [ (3, of_list [ 1; 5; 8 ]); (1, constant 32946) ] in
  let* predictor =
    if codec = 1 then constant 1
    else of_list (if float then [ 1; 2; 3 ] else [ 1; 2 ])
  in
  let+ padded = bool in
  { form; chunks; codec; predictor; padded }

let pp_layout ppf l =
  Format.fprintf ppf "%a %s, Compression %d, Predictor %d%s" pp_form l.form
    (match l.chunks with
    | Strips k -> Printf.sprintf "strips of %d rows" k
    | Tiles (a, b) -> Printf.sprintf "tiles of %d by %d" a b)
    l.codec l.predictor
    (if l.padded then ", last strip padded" else "")

(* A float raster of 2 rows or more in several strips, the last padded,
   compressed with the floating point predictor, cases [layouts] draws one time
   in 15, 12 and 6. *)
let float_strips =
  let open Gen in
  let* dt = of_list ~pp:pp_dtype D.[ Any Float32; Any Float64 ] in
  let* h = int_range 2 40 and+ w = int_range 1 40 and+ c = int_range 1 4 in
  let* x = drawn_raster dt h w c in
  let+ mm = bool
  and+ bigtiff = bool
  and+ k = int_range 1 (h - 1)
  and+ codec = of_list [ 5; 8; 32946 ] in
  let chunks = Strips k in
  (x, { form = { mm; bigtiff }; chunks; codec; predictor = 3; padded = true })

(* Any raster and layout, and one time in four [float_strips]. *)
let built =
  Gen.with_pp
    (fun ppf (x, l) -> Format.fprintf ppf "%a, %a" pp_packed x pp_layout l)
    Gen.(
      frequency
        [
          ( 3,
            let* x = rasters in
            let+ l = layouts x in
            (x, l) );
          (1, float_strips);
        ])

(* A float64 raster under LZW and horizontal differencing, which [built] draws
   one time in about 50. *)
let float64_differenced =
  ( Nx.P
      (Nx.init Nx.float64 [| 3; 4; 2 |] (fun i ->
           Float.of_int ((i.(0) * 7) - (i.(1) * 3) + i.(2)) /. 8.)),
    {
      form = { mm = true; bigtiff = false };
      chunks = Strips 2;
      codec = 5;
      predictor = 2;
      padded = false;
    } )

let reading =
  prop "a file built from the specifications loads as the raster it encodes"
    ~examples:[ float64_differenced ] built (fun (x, l) ->
      let r = raster x in
      let tiled, edge, strips =
        match l.chunks with
        | Tiles (a, b) -> (true, r.h mod a <> 0 || r.w mod b <> 0, false)
        | Strips k -> (false, false, k < r.h)
      in
      cover "MM" l.form.mm;
      cover "BigTIFF" l.form.bigtiff;
      cover "tiles" tiled;
      cover "a tile past the raster's edge" edge;
      cover "several strips" strips;
      cover "a last strip padded" (strips && l.padded);
      cover "LZW" (l.codec = 5);
      cover "Deflate" (l.codec = 8);
      cover "Deflate's obsolete code" (l.codec = 32946);
      cover "horizontal differencing" (l.predictor = 2);
      cover "horizontal differencing of 64-bit samples"
        (l.predictor = 2 && r.bits = 64);
      cover "the floating point predictor" (l.predictor = 3);
      cover "several samples a pixel" (r.c > 1);
      equal packed x (load_one (file (tiff l r))))

(* Packed samples *)

(* The widths every run reaches. *)
let widths = [ 1; 3; 12; 15; 17; 31 ]

(* [r]'s samples at the narrowest unsigned dtype that holds them. *)
let unsigned r =
  let s = [| r.h; r.w; r.c |] and to_int = Array.map Int64.to_int in
  if r.bits <= 8 then Nx.P (Nx.create Nx.uint8 s (to_int r.samples))
  else if r.bits <= 16 then Nx.P (Nx.create Nx.uint16 s (to_int r.samples))
  else Nx.P (Nx.create Nx.uint32 s (Array.map Int64.to_int32 r.samples))

(* Rasters of unsigned samples of 1 to 32 bits, the widths above often, any
   values, zero and the largest among them, and layouts of them: strips or
   tiles, every compression, Predictor 1, either byte order. *)
let packed_files =
  let open Gen in
  let any = List.filter (( <> ) 24) (List.init 32 succ) in
  let* bits = frequency [ (3, of_list widths); (1, of_list any) ] in
  let side = frequency [ (1, constant 1); (4, int_range 1 40) ] in
  let* h = side and+ w = side and+ c = int_range 1 4 in
  let top = Int64.pred (Int64.shift_left 1L bits) in
  let sample =
    frequency
      [ (1, constant 0L); (1, constant top); (4, map (Int64.logand top) int64) ]
  in
  let* samples = array ~size:(constant (h * w * c)) sample in
  let* mm = bool in
  let* bigtiff = bool in
  let side = int_range 1 3 in
  let tile = map (fun (a, b) -> Tiles (16 * a, 16 * b)) (pair side side) in
  let* chunks = one_of [ map (fun k -> Strips k) (int_range 1 50); tile ] in
  let* codec = of_list [ 1; 5; 8; 32946 ] in
  let+ padded = bool in
  let l = { form = { mm; bigtiff }; chunks; codec; predictor = 1; padded } in
  ({ h; w; c; bits; format = 1; samples }, l)

(* Each of [widths] is drawn with p = 1/8 a case: at 250 cases a run misses one
   with (7/8)^250 = 3.4e-15. *)
let packs =
  prop ~count:250
    "packed samples of 1 to 32 bits but 24 load as the values they pack"
    (Gen.with_pp
       (fun ppf (r, l) ->
         Format.fprintf ppf "%d by %d by %d of %d bits, %a" r.h r.w r.c r.bits
           pp_layout l)
       packed_files)
    (fun (r, l) ->
      let cols = snd (sides l r) in
      List.iter
        (fun b -> cover (Printf.sprintf "%d bits" b) (r.bits = b))
        widths;
      cover "MM" l.form.mm;
      cover "tiles" (match l.chunks with Tiles _ -> true | Strips _ -> false);
      cover "a row that ends inside a byte" (cols * r.c * r.bits mod 8 <> 0);
      cover "uncompressed" (l.codec = 1);
      cover "LZW" (l.codec = 5);
      cover "Deflate" (l.codec = 8);
      equal packed (unsigned r) (load_one (file (tiff l r))))

(* A small raster, classic little-endian strips of it, and its file with a field
   edit. *)
let small =
  Nx.P
    (Nx.init Nx.uint16 [| 4; 5; 3 |] (fun i ->
         (i.(0) * 100) + (i.(1) * 10) + i.(2)))

let f = { mm = false; bigtiff = false }

let plain =
  { form = f; chunks = Strips 2; codec = 1; predictor = 1; padded = false }

let edited ?(l = plain) ?(x = small) edit = file (tiff ~edit l (raster x))
let grey = Nx.P (Nx.init Nx.uint8 [| 3; 2; 1 |] (fun i -> i.(0) + i.(1)))

(* A raster of 1-bit samples, BitsPerSample's default. *)
let one_bit =
  {
    h = 2;
    w = 3;
    c = 1;
    bits = 1;
    format = 1;
    samples = Array.map Int64.of_int [| 1; 0; 1; 0; 0; 1 |];
  }

let tag_values =
  [
    test "a field of a type TIFF does not define is left out" (fun () ->
        let odd fs = field 330 13 1 (u32 f 8) :: field 40000 99 2 "ab" :: fs in
        let tags = tags_of (edited odd) in
        equal (list int) []
          (List.filter (fun t -> t = 330 || t = 40000) (List.map fst tags)));
    cases "an ASCII field loads without its last NUL" ~id:fst
      [
        ("ending in its NUL", ("abc\000", "abc"));
        ("ending in none", ("abc", "abc"));
        ("of several strings", ("ab\000cd\000", "ab\000cd"));
      ]
      (fun (_, (bytes, expected)) ->
        let ascii fs = field 305 2 (String.length bytes) bytes :: fs in
        equal (option value) (Some (T.Ascii expected))
          (List.assoc_opt 305 (tags_of (edited ascii))));
    test "tags are in the file's order" (fun () ->
        (* TIFF 6.0 section 2 sorts an IFD's entries by tag; this one runs
           backwards. *)
        let r = raster small in
        let blobs = List.map (fun x -> encode plain r x 15) (cut plain r) in
        let backwards at =
          List.rev
            (by_tag (fields plain r ~at ~counts:(List.map String.length blobs)))
        in
        let path = file (build f [ (blobs, backwards) ]) in
        let numbers = List.map fst (tags_of path) in
        equal (list int)
          (List.sort (fun a b -> Int.compare b a) numbers)
          numbers);
  ]

let read_values =
  [
    cases "an unsigned integer tag may be BYTE, SHORT, LONG or LONG8" ~id:Fun.id
      [ "BYTE"; "SHORT"; "LONG"; "LONG8" ] (fun ty ->
        let big = { f with bigtiff = true } in
        let l = if ty = "LONG8" then { plain with form = big } else plain in
        let width =
          match ty with
          | "BYTE" -> field 256 1 1 "\005"
          | "SHORT" -> short f 256 [ 5 ]
          | "LONG" -> long f 256 [ 5 ]
          | _ -> long8 big 256 [ 5 ]
        in
        equal packed small (load_one (edited ~l (replace width))));
    test "one BitsPerSample and SampleFormat stand for every sample" (fun () ->
        let one fs =
          replace (short f 258 [ 16 ]) (replace (short f 339 [ 1 ]) fs)
        in
        equal packed small (load_one (edited one)));
    cases "a missing tag takes TIFF 6.0's default"
      ~id:(fun (name, _, _, _) -> name)
      [
        ("BitsPerSample (258), 1", 258, one_bit, Strips 2);
        ("Compression (259), 1", 259, raster small, Strips 2);
        ("Photometric (262), none", 262, raster small, Strips 2);
        ("SamplesPerPixel (277), 1", 277, raster grey, Strips 2);
        ("RowsPerStrip (278), the whole raster", 278, raster small, Strips 4);
        ("PlanarConfiguration (284), 1", 284, raster small, Strips 2);
        ("Predictor (317), 1", 317, raster small, Strips 2);
        ("SampleFormat (339), 1", 339, raster small, Strips 2);
      ]
      (fun (_, tag, r, chunks) ->
        let l = { plain with chunks } in
        equal packed (unsigned r) (load_one (file (tiff ~edit:(drop tag) l r))));
    test "PlanarConfiguration 2 with one sample a pixel" (fun () ->
        let planar = replace (short f 284 [ 2 ]) in
        equal packed grey (load_one (edited ~x:grey planar)));
    test "Orientation is data: the first row is the file's first" (fun () ->
        equal packed small
          (load_one (edited (fun fs -> short f 274 [ 3 ] :: fs))));
  ]

(* Refusals *)

let refused ?l ?x ~naming edit =
  let path = edited ?l ?x edit in
  fails ~path ~naming (fun () -> read_one path)

(* A file of [small]'s strips laid out by [l], whose blobs are [blobs]. *)
let with_blobs l blobs = file (build f [ ifd l (raster small) blobs ])

(* The values Tiff.samples refuses, each naming its tag. *)
let refusals =
  [
    cases "refuses Compression other than 1, 5, 8 and 32946" ~id:string_of_int
      [ 2; 7; 32773; 50000 ] (fun v ->
        refused
          ~naming:(Printf.sprintf "Compression (259) %d" v)
          (replace (short f 259 [ v ])));
    cases "refuses a Predictor its samples and Compression do not take"
      ~id:(fun (name, _, _) -> name)
      [
        ("4 with Deflate", { plain with codec = 8 }, 4);
        ("2 with Compression 1", plain, 2);
        ("3 on integers with Deflate", { plain with codec = 8 }, 3);
        ("3 on integers with LZW", { plain with codec = 5 }, 3);
      ]
      (fun (_, l, v) ->
        refused ~l
          ~naming:(Printf.sprintf "Predictor (317) %d" v)
          (replace (short f 317 [ v ])));
    cases "refuses Predictor 2 on packed samples" ~id:string_of_int
      [ 1; 12; 15 ] (fun bits ->
        let l = { plain with codec = 8 } in
        refused ~l
          ~naming:
            (Printf.sprintf "Predictor (317) 2: on samples of %d bits" bits)
          (fun fs ->
            replace (short f 317 [ 2 ])
              (replace (short f 258 [ bits; bits; bits ]) fs)));
    cases "refuses 24-bit unsigned samples, in either byte order"
      ~id:(Format.asprintf "%a" pp_form)
      [ f; { f with mm = true } ]
      (fun form ->
        let l = { plain with form } in
        refused ~l ~naming:"BitsPerSample (258) 24: unsigned"
          (replace (short form 258 [ 24; 24; 24 ])));
    cases "refuses BitsPerSample and SampleFormat it does not read"
      ~id:(fun (b, s) -> Printf.sprintf "%d bits, SampleFormat %d" b s)
      [ (0, 1); (33, 1); (64, 1); (8, 2); (64, 2); (16, 3); (16, 4) ]
      (fun (bits, format) ->
        let naming =
          if format = 4 then "SampleFormat (339) 4"
          else Printf.sprintf "BitsPerSample (258) %d" bits
        in
        refused ~naming (fun fs ->
            replace (short f 258 [ bits ]) (replace (short f 339 [ format ]) fs)));
    test "refuses BitsPerSample that differs between samples" (fun () ->
        refused ~naming:"BitsPerSample (258) differs"
          (replace (short f 258 [ 16; 16; 8 ])));
    test "refuses PlanarConfiguration 2 with three samples a pixel" (fun () ->
        refused ~naming:"PlanarConfiguration (284) 2"
          (replace (short f 284 [ 2 ])));
    test "refuses FillOrder 2" (fun () ->
        refused ~naming:"FillOrder (266) 2" (fun fs -> short f 266 [ 2 ] :: fs));
    test "refuses Photometric 6 (YCbCr)" (fun () ->
        refused ~naming:"Photometric (262) 6" (replace (short f 262 [ 6 ])));
    test "refuses ImageWidth of type ASCII" (fun () ->
        refused ~naming:"ImageWidth (256) of type ASCII"
          (replace (field 256 2 2 "5\000")));
    test "refuses ImageWidth 0" (fun () ->
        refused ~naming:"ImageWidth (256) 0" (replace (long f 256 [ 0 ])));
    test "refuses a file without ImageLength, which has no default" (fun () ->
        refused ~naming:"ImageLength (257) is missing" (drop 257));
    test "refuses strips and tiles both" (fun () ->
        refused ~naming:"both StripOffsets (273) and TileOffsets (324)"
          (fun fs -> long f 324 [ 8 ] :: fs));
    test "refuses neither strips nor tiles" (fun () ->
        refused ~naming:"neither StripOffsets (273) nor TileOffsets (324)"
          (drop 273));
    test "refuses strips without StripByteCounts" (fun () ->
        refused ~naming:"StripByteCounts (279) is missing" (drop 279));
    test "refuses an offset too few for the strips" (fun () ->
        refused ~naming:"StripOffsets (273) holds 1 offsets for 2 chunks"
          (replace (long f 273 [ 8 ])));
    test "refuses a tile of no byte, as GDAL's sparse files leave it" (fun () ->
        let l = { plain with chunks = Tiles (16, 16) } in
        refused ~l ~naming:"TileByteCounts (325): tile 0 has no byte"
          (replace (long f 325 [ 0 ])));
    test "refuses a strip past the file's end" (fun () ->
        refused ~naming:"strip 1 at byte" (replace (long f 279 [ 60; 1000 ])));
    test "refuses an uncompressed strip shorter than its rows" (fun () ->
        refused ~naming:"StripByteCounts (279): strip 0 holds 59 bytes"
          (replace (long f 279 [ 59; 60 ])));
    cases "refuses strips that share bytes past the file's length" ~id:fst
      [
        (* 40 one-row strips of 500 bytes, all one row's. *)
        ("uncompressed", (1, String.make 500 'a', 500));
        (* 64 one-row strips of 1024 bytes, all one zlib stream's. *)
        ("Deflate", (8, Lz.Zlib.encode_string (String.make 1024 'a'), 1024));
      ]
      (fun (_, (codec, blob, w)) ->
        let h = if codec = 1 then 40 else 64 in
        let x = Nx.P (Nx.zeros Nx.uint8 [| h; w; 1 |]) in
        let l = { plain with chunks = Strips 1; codec } in
        let at = List.init h (fun _ -> 8) in
        let counts = List.init h (fun _ -> String.length blob) in
        let fields _ = by_tag (fields l (raster x) ~at ~counts) in
        let path = file (build f [ ([ blob ], fields) ]) in
        fails ~path ~naming:"StripByteCounts (279): the strips take more than"
          (fun () -> read_one path));
    test "refuses an LZW strip with a code past the table" (fun () ->
        let l = { plain with codec = 5 } in
        let r = raster small in
        let blobs = List.map (fun rows -> encode l r rows 15) (cut l r) in
        (* The strip's second code, its bits 9 to 17, set to 300 where the table
           holds no entry. *)
        let s = Bytes.of_string (List.hd blobs) in
        let set i v = Bytes.set s i (Char.chr v) in
        set 1 (Char.code (Bytes.get s 1) land 0x80 lor (300 lsr 2));
        set 2 (Char.code (Bytes.get s 2) land 0x3f lor ((300 land 3) lsl 6));
        let path = with_blobs l (Bytes.to_string s :: List.tl blobs) in
        fails ~path
          ~naming:
            "Compression (259) 5: strip 0 at byte 8: malformed at byte 1: \
             invalid code" (fun () -> read_one path));
    cases
      "refuses a compressed strip by its count past its codec's ratio, and \
       reaches the strip's decode at the ratio"
      ~id:(fun (codec, ratio, over) ->
        Printf.sprintf "Compression %d, %s %d times its bytes" codec
          (if over then "past" else "at")
          ratio)
      [ (5, 2560, true); (5, 2560, false); (8, 1032, true); (8, 1032, false) ]
      (fun (codec, ratio, over) ->
        (* One strip of 4 bytes, one row of [ratio * 4] samples, or one more:
           the most its stream could decode to, or a byte past. *)
        let count = 4 in
        let w = (ratio * count) + if over then 1 else 0 in
        let x = Nx.P (Nx.zeros Nx.uint8 [| 1; w; 1 |]) in
        let l = { plain with chunks = Strips 1; codec } in
        let fields at = by_tag (fields l (raster x) ~at ~counts:[ count ]) in
        let path = file (build f [ ([ String.make count '\000' ], fields) ]) in
        let naming =
          if over then "StripByteCounts (279)"
          else Printf.sprintf "Compression (259) %d" codec
        in
        fails ~path ~naming (fun () -> read_one path));
    test
      "refuses a raster of 2^40 samples from a strip of 4 bytes before it is \
       allocated" (fun () ->
        let r =
          {
            h = 1 lsl 20;
            w = 1 lsl 20;
            c = 1;
            bits = 8;
            format = 1;
            samples = [||];
          }
        in
        let l = { plain with chunks = Strips (1 lsl 20); codec = 5 } in
        let fields at = by_tag (fields l r ~at ~counts:[ 4 ]) in
        let path = file (build f [ ([ "\000\000\000\000" ], fields) ]) in
        within_budget @@ fun () ->
        fails ~path ~naming:"StripByteCounts (279)" (fun () -> read_one path));
    test "refuses a Deflate strip that decodes to fewer bytes than its rows"
      (fun () ->
        let z n = Lz.Zlib.encode_string (String.make n 'a') in
        let path = with_blobs { plain with codec = 8 } [ z 59; z 60 ] in
        fails ~path ~naming:"strip 0 decodes to 59 bytes, not 60" (fun () ->
            read_one path));
  ]

(* Headers and directories *)

(* A classic little-endian file of one IFD at byte 8 of the [entries] given as
   bytes, chained to [next]. *)
let raw_ifd entries next =
  "II*\000\008\000\000\000"
  ^ u16 f (List.length entries)
  ^ String.concat "" entries ^ u32 f next

let load_tests =
  [
    test "IFDs load in the order the file chains them" (fun () ->
        let ifd_of x =
          let r = raster x in
          ifd plain r
            (List.map
               (fun rows -> encode plain r rows (Array.length rows.(0)))
               (cut plain r))
        in
        let path = file (build f [ ifd_of small; ifd_of grey ]) in
        equal (list packed) [ small; grey ]
          (List.map
             (fun d -> Result.error_to_failure (T.samples d))
             (Nx_io_unix.load path Nx_io.Tiff.decode |> Result.error_to_failure)));
    cases "fails for a file with no TIFF header or no IFD" ~id:String.escaped
      [
        "";
        "GIF89a";
        "II\042";
        "II\044\000\008\000\000\000";
        "II+\000\004\000\000\000";
        "II*\000\000\000\000\000";
        "MM\000*\000\000\000\000";
      ] (fun s ->
        let path = file s in
        fails ~path (fun () -> Nx_io_unix.load path Nx_io.Tiff.decode));
    cases "fails for an IFD past the file's end" ~id:fst
      [
        ("its offset", "II*\000\100\000\000\000");
        ("its entries", "II*\000\008\000\000\000" ^ u16 f 50);
      ]
      (fun (_, s) ->
        let path = file s in
        fails ~path (fun () -> Nx_io_unix.load path Nx_io.Tiff.decode));
    test "a directory fails, naming it" (fun () ->
        let path = temp_dir () in
        fails ~path (fun () -> Nx_io_unix.load path Nx_io.Tiff.decode));
    test "fails for an IFD that chains back to itself" (fun () ->
        let width = u16 f 256 ^ u16 f 3 ^ u32 f 1 ^ u32 f 5 in
        let path = file (raw_ifd [ width ] 8) in
        fails ~path ~naming:"the IFDs' chain comes back to byte 8" (fun () ->
            Nx_io_unix.load path Nx_io.Tiff.decode));
    test "fails for an IFD that holds a tag twice" (fun () ->
        let path = edited (fun fs -> short f 256 [ 5 ] :: fs) in
        fails ~path ~naming:"holds tag 256 twice" (fun () ->
            Nx_io_unix.load path Nx_io.Tiff.decode));
    test "fails for a value past the file's end" (fun () ->
        let width = u16 f 256 ^ u16 f 3 ^ u32 f 4 ^ u32 f 100 in
        let path = file (raw_ifd [ width ] 0) in
        fails ~path ~naming:"the file ends at byte 26" (fun () ->
            Nx_io_unix.load path Nx_io.Tiff.decode));
    test "fails for values that share bytes past the file's length" (fun () ->
        (* 50 UNDEFINED fields of 1000 bytes, each at byte 0 of a file of 1100:
           50,000 bytes of values. *)
        let shared t = u16 f t ^ u16 f 7 ^ u32 f 1000 ^ u32 f 0 in
        let ifd = raw_ifd (List.init 50 (fun i -> shared (40000 + i))) 0 in
        let path = file (ifd ^ String.make (1100 - String.length ifd) 'x') in
        fails ~path ~naming:"the IFDs and their values take more than"
          (fun () -> Nx_io_unix.load path Nx_io.Tiff.decode));
    test "reads no sample: tags load from a file whose chunks are cut off"
      (fun () ->
        (* A save's IFD comes first: its first 300 bytes hold every tag, and its
           samples fail. *)
        let big = Nx.P (Nx.zeros Nx.uint8 [| 64; 64; 1 |]) in
        let path = saved ".tif" (fun (Nx.P x) -> Nx_io.Tiff.encode x) big in
        let path = file (String.sub (read path) 0 300) in
        let d =
          List.hd
            (Nx_io_unix.load path Nx_io.Tiff.decode |> Result.error_to_failure)
        in
        equal (option value) (Some (T.Long [| 64 |]))
          (List.assoc_opt 256 (T.tags d));
        fails ~path ~naming:"ends past the file's" (fun () -> T.samples d));
  ]

(* Every IFD's samples of a file's bytes, which corrupted bytes load or
   refuse. *)
let load_all ~name b =
  match Nx_io.Tiff.decode ~name b with
  | Error _ as e -> e
  | Ok ds ->
      List.iter (fun d -> ignore (T.samples d)) ds;
      Ok ()

(* Three files of a few hundred bytes, so that the loads of every prefix and
   every flipped byte stay few: LZW strips, Deflate tiles with the floating
   point predictor in BigTIFF, and big-endian uncompressed strips. *)
let damaged =
  let ints =
    raster
      (Nx.P (Nx.init Nx.uint16 [| 5; 7; 2 |] (fun i -> (i.(0) * i.(1)) + i.(2))))
  in
  let fls =
    raster
      (Nx.P
         (Nx.init Nx.float32 [| 5; 7; 1 |] (fun i ->
              Float.of_int (i.(0) - i.(1)) /. 3.)))
  in
  let tiles =
    {
      plain with
      form = { mm = false; bigtiff = true };
      chunks = Tiles (16, 16);
      codec = 8;
      predictor = 3;
    }
  in
  [
    ("LZW strips", tiff { plain with codec = 5; predictor = 2 } ints);
    ("Deflate tiles, BigTIFF", tiff tiles fls);
    ("big-endian strips", tiff { plain with form = { f with mm = true } } ints);
  ]

let corrupted =
  [
    cases "every proper prefix of a file fails" ~id:fst damaged
      (fun (_, whole) -> prefixes_fail load_all whole);
    cases "a file with any byte flipped loads or fails" ~id:fst damaged
      (fun (_, whole) -> flips_load_or_fail load_all whole);
  ]

(* A float32 raster of 64 rows of 64 pixels of 2 samples. *)
let wide =
  Nx.init Nx.float32 [| 64; 64; 2 |] (fun i -> Float.of_int (i.(0) - i.(1)))

let mapped =
  cases
    "samples lie over the file's pages where the raster lies in it as one \
     array in C order"
    ~id:fst
    [
      ("uncompressed strips", (None, T.Uncompressed, Over_file));
      ( "uncompressed tiles as wide as the raster",
        (Some (16, 64), T.Uncompressed, Over_file) );
      ( "uncompressed tiles narrower",
        (Some (16, 32), T.Uncompressed, Own_memory) );
      ("Deflate strips", (None, T.Deflate, Own_memory));
    ]
    (fun (_, (tile, compression, where)) ->
      let path = temp_file ~suffix:".tif" () in
      Nx_io_unix.save path (Nx_io.Tiff.encode ?tile ~compression wide)
      |> Result.error_to_failure;
      equal memory where (memory_of (load_one path)))

(* Round trips *)

let views = [ Plain; Transposed; Flipped; Broadcast ]

(* [x] laid out by [view]: transposed or flipped over its first two axes, or
   broadcast from its first row. *)
let viewed view (Nx.P x) =
  match view with
  | Plain -> Nx.P x
  | Transposed -> Nx.P (Nx.transpose ~axes:[ 1; 0; 2 ] x)
  | Flipped -> Nx.P (Nx.flip ~axes:[ 0 ] x)
  | Broadcast ->
      Nx.P (Nx.broadcast_to (Nx.shape x) (Nx.slice [ Nx.R (0, 1) ] x))

let pp_saved ppf (view, x, tile, compression) =
  Format.fprintf ppf "%a %a, %s, %s" pp_view view pp_packed x
    (match tile with
    | None -> "strips"
    | Some (a, b) -> Printf.sprintf "tiles of %d by %d" a b)
    (match compression with
    | T.Uncompressed -> "uncompressed"
    | T.Deflate -> "Deflate")

let saves =
  Gen.with_pp pp_saved
    Gen.(
      let* x = rasters in
      let* view = of_list views in
      let side = int_range 1 2 in
      let tiles = map (fun (a, b) -> Some (16 * a, 16 * b)) (pair side side) in
      let* tile = frequency [ (1, constant None); (2, tiles) ] in
      let+ compression = of_list [ T.Uncompressed; T.Deflate ] in
      (view, x, tile, compression))

let saved_tags =
  [
    (269, T.Ascii "name");
    (270, T.Ascii "two\000strings");
    (282, T.Rational [| (300, 1); (0xffff_ffff, 0xffff_ffff) |]);
    (33550, T.Double [| 10.; 10.; 0. |]);
    (33922, T.Double [| 0.; 0.; 0.; 301822.86256412434; 5798366.72759726; 0. |]);
    (34735, T.Short [| 1; 1; 0; 1; 3072; 0; 1; 32631 |]);
    (42113, T.Ascii "0");
    (50000, T.Byte [| 0; 255 |]);
    (50001, T.Sbyte [| -128; 127 |]);
    (50002, T.Undefined "\000\001");
    (50003, T.Sshort [| -32768; 32767 |]);
    (50004, T.Slong [| -0x8000_0000; 0x7fff_ffff |]);
    (50005, T.Srational [| (-1, 3) |]);
    (50006, T.Float [| 0.5; Float.infinity |]);
    (50007, T.Long [| 0; 0xffff_ffff |]);
  ]

(* An unsigned integer tag's values, whichever type holds them. *)
let ints_of = function
  | Some (T.Byte a | T.Short a | T.Long a) -> a
  | Some (T.Long8 a) -> Array.map Int64.to_int a
  | Some v -> failf "%a is no unsigned integer tag" (Testable.pp value) v
  | None -> [||]

(* [refused_save save] asserts that [save path] raises Invalid_argument naming
   Tiff.encode, [naming] among its words, and leaves [path] as it was. *)
let refused_save ?(naming = "") save =
  let path = file ~suffix:".tif" "old" in
  raises_match
    (function
      | Invalid_argument m as e ->
          String.starts_with ~prefix:"Nx_io.Tiff.encode: " m
          && Exn.invalid_arg ~sub:naming e
      | _ -> false)
    (fun () -> save path);
  equal ~msg:"the file" string "old" (read path)

let save_tests =
  let (Nx.P s) = small in
  [
    (* Each of the 7 dtypes is drawn with p = 1/7 a case: at 150 cases a run
       misses one with (6/7)^150 = 9.3e-11. *)
    prop ~count:150 "a raster saved loads as itself, bit for bit" saves
      (fun (view, x, tile, compression) ->
        let (Nx.P y) = viewed view x in
        List.iter
          (fun (D.Any dt) -> cover (D.name dt) (D.equal (Nx.dtype y) dt))
          tiff_dtypes;
        cover "Deflate" (compression = T.Deflate);
        cover "tiles" (Option.is_some tile);
        cover "a view" (view <> Plain);
        let path = temp_file ~suffix:".tif" () in
        Nx_io_unix.save path (Nx_io.Tiff.encode ?tile ~compression y)
        |> Result.error_to_failure;
        equal packed (Nx.P (Nx.copy y)) (load_one path));
    cases "the save's own tags state the raster, the IFD first" ~id:fst
      [
        ( "uint8, strips",
          (Nx.P (Nx.zeros Nx.uint8 [| 300; 40; 1 |]), None, T.Uncompressed) );
        ( "int16 of 2 samples, Deflate",
          (Nx.P (Nx.zeros Nx.int16 [| 5; 3; 2 |]), None, T.Deflate) );
        ( "uint32, a row past 8 KiB",
          (Nx.P (Nx.zeros Nx.uint32 [| 3; 2100; 1 |]), None, T.Uncompressed) );
        ( "float32 of 3 samples, Deflate tiles",
          (Nx.P (Nx.zeros Nx.float32 [| 20; 40; 3 |]), Some (16, 32), T.Deflate)
        );
        ( "float64, tiles",
          ( Nx.P (Nx.zeros Nx.float64 [| 4; 4; 1 |]),
            Some (16, 16),
            T.Uncompressed ) );
      ]
      (fun (_, (Nx.P x, tile, compression)) ->
        let path = temp_file ~suffix:".tif" () in
        Nx_io_unix.save path (Nx_io.Tiff.encode ?tile ~compression x)
        |> Result.error_to_failure;
        let tags = tags_of path in
        let get t = ints_of (List.assoc_opt t tags) in
        let h, w, c =
          match Nx.shape x with [| h; w; c |] -> (h, w, c) | _ -> (0, 0, 0)
        in
        let dt = Nx.dtype x in
        let bits = D.bits dt in
        let format =
          match D.kind dt with D.Float -> 3 | D.Signed -> 2 | _ -> 1
        in
        let deflate = compression = T.Deflate in
        equal
          (list (array int))
          [
            [| w |];
            [| h |];
            Array.make c bits;
            [| (if deflate then 8 else 1) |];
            [| c |];
            [| 1 |];
            Array.make c format;
            (if deflate then [| (if format = 3 then 3 else 2) |] else [||]);
          ]
          (List.map get [ 256; 257; 258; 259; 277; 284; 339; 317 ]);
        let offsets =
          match tile with
          | Some (rows, cols) ->
              equal (array int) [| cols; rows |]
                (Array.append (get 322) (get 323));
              get 324
          | None ->
              (* TIFF 6.0 section 8: "Choose RowsPerStrip such that each strip
                 is about 8K bytes", and at least a row. *)
              let rows = (get 278).(0) and row = w * c * D.bytes dt 1 in
              satisfies
                ~claim:"strips of 8 KiB or one row, half full or the raster" int
                (fun r ->
                  r >= 1
                  && (r * row <= 8192 || r = 1)
                  && ((r + 1) * row > 4096 || r = h))
                rows;
              get 273
        in
        let first = String.get_int32_le (read path) 4 |> Int32.to_int in
        equal int 8 first;
        satisfies ~claim:"chunks after the IFD" (array int)
          (Array.for_all (fun o -> o > first))
          offsets);
    cases "the save adds Photometric 1 and ExtraSamples of zeros unless given"
      ~id:fst
      [
        ( "three samples",
          (small, [], (Some (T.Short [| 1 |]), Some (T.Short [| 0; 0 |]))) );
        ( "Photometric given",
          (small, [ (262, T.Short [| 2 |]) ], (Some (T.Short [| 2 |]), None)) );
        ( "ExtraSamples given",
          ( small,
            [ (338, T.Short [| 2; 1 |]) ],
            (Some (T.Short [| 1 |]), Some (T.Short [| 2; 1 |])) ) );
        ( "one sample",
          ( Nx.P (Nx.zeros Nx.uint16 [| 2; 2; 1 |]),
            [],
            (Some (T.Short [| 1 |]), None) ) );
      ]
      (fun (_, (Nx.P x, tags, expected)) ->
        let path = temp_file ~suffix:".tif" () in
        Nx_io_unix.save path (Nx_io.Tiff.encode ~tags x)
        |> Result.error_to_failure;
        let read t = List.assoc_opt t (tags_of path) in
        equal (pair (option value) (option value)) expected (read 262, read 338));
    test "tags of every type round trip, GeoTIFF's among them" (fun () ->
        let path = temp_file ~suffix:".tif" () in
        Nx_io_unix.save path (Nx_io.Tiff.encode ~tags:saved_tags s)
        |> Result.error_to_failure;
        let read = tags_of path in
        equal
          (list (option value))
          (List.map (fun (_, v) -> Some v) saved_tags)
          (List.map (fun (t, _) -> List.assoc_opt t read) saved_tags);
        equal packed small (load_one path));
    cases "a LONG8 or SLONG8 tag makes the file BigTIFF" ~id:fst
      [ ("LONG8", T.Long8 [| -1L |]); ("SLONG8", T.Slong8 [| Int64.min_int |]) ]
      (fun (_, v) ->
        let path = temp_file ~suffix:".tif" () in
        Nx_io_unix.save path (Nx_io.Tiff.encode ~tags:[ (50000, v) ] s)
        |> Result.error_to_failure;
        equal string "II+\000" (String.sub (read path) 0 4);
        equal (option value) (Some v) (List.assoc_opt 50000 (tags_of path));
        equal packed small (load_one path));
    test "a value of another set saves as its host copy" (fun () ->
        let module M = (val Nx.devices [ Nx_support.memory 0 ]) in
        let host = temp_file ~suffix:".tif" () in
        let other = temp_file ~suffix:".tif" () in
        Nx_io_unix.save host (Nx_io.Tiff.encode s) |> Result.error_to_failure;
        Nx_io_unix.save other (Nx_io.Tiff.encode (Nx.place M.on s))
        |> Result.error_to_failure;
        equal string (read host) (read other));
    test "a raster of 65535 samples a pixel, the most, saves" (fun () ->
        let x = Nx.init Nx.uint8 [| 1; 1; 65535 |] (fun i -> i.(2) land 255) in
        let path = temp_file ~suffix:".tif" () in
        Nx_io_unix.save path (Nx_io.Tiff.encode x) |> Result.error_to_failure;
        equal packed (Nx.P x) (load_one path));
    cases "refuses a dtype TIFF does not store"
      ~id:(fun (D.Any dt) -> D.name dt)
      D.
        [
          Any Int8;
          Any Int64;
          Any Uint64;
          Any Float16;
          Any Bfloat16;
          Any Bool;
          Any Complex64;
        ]
      (fun (D.Any dt) ->
        refused_save (fun p ->
            Nx_io_unix.save p (Nx_io.Tiff.encode (Nx.zeros dt [| 2; 2; 1 |]))
            |> Result.error_to_failure));
    cases "refuses a shape TIFF does not store"
      ~id:(Format.asprintf "%a" pp_shape)
      [ [| 2; 2 |]; [| 0; 2; 1 |]; [| 2; 2; 0 |]; [| 1; 1; 65536 |] ]
      (fun sh ->
        refused_save (fun p ->
            Nx_io_unix.save p (Nx_io.Tiff.encode (Nx.zeros Nx.uint8 sh))
            |> Result.error_to_failure));
    test "refuses a side of 2^32 before a sample is read" (fun () ->
        (* A view of one sample: the refusal reads none of its elements. *)
        let x =
          Nx.broadcast_to [| 1 lsl 32; 1; 1 |] (Nx.zeros Nx.uint8 [| 1; 1; 1 |])
        in
        refused_save (fun p ->
            Nx_io_unix.save p (Nx_io.Tiff.encode x) |> Result.error_to_failure));
    cases "refuses a tile that is not a positive multiple of 16"
      ~id:(fun (a, b) -> Printf.sprintf "%d by %d" a b)
      [ (15, 16); (16, 0); (-16, 16); (24, 16) ]
      (fun tile ->
        refused_save (fun p ->
            Nx_io_unix.save p (Nx_io.Tiff.encode ~tile s)
            |> Result.error_to_failure));
    cases "refuses a tag it cannot write, naming it" ~id:fst
      [
        ("the save's own", [ (259, T.Short [| 8 |]) ]);
        ("twice", [ (300, T.Short [| 1 |]); (300, T.Short [| 2 |]) ]);
        ("past a SHORT's tag numbers", [ (65536, T.Short [| 1 |]) ]);
        ("no value", [ (300, T.Short [||]) ]);
        ("a SHORT of 70000", [ (300, T.Short [| 70000 |]) ]);
        ("a LONG of 2^32", [ (300, T.Long [| 1 lsl 32 |]) ]);
        ("an SBYTE of 128", [ (300, T.Sbyte [| 128 |]) ]);
        ( "a RATIONAL's denominator of 2^32",
          [ (300, T.Rational [| (1, 1 lsl 32) |]) ] );
        ("a FLOAT that is not a binary32", [ (300, T.Float [| 0.1 |]) ]);
      ]
      (fun (_, tags) ->
        let naming = string_of_int (fst (List.hd tags)) in
        refused_save ~naming (fun p ->
            Nx_io_unix.save p (Nx_io.Tiff.encode ~tags s)
            |> Result.error_to_failure));
    test "refuses a traced value, naming Tiff.encode" (fun () ->
        traced @@ fun trace ->
        refused_save (fun p ->
            Nx_io_unix.save p (Nx_io.Tiff.encode (trace s))
            |> Result.error_to_failure));
    test "refuses a dead value, naming Tiff.encode" (fun () ->
        let x = Nx.copy s in
        ignore (Nx.neg (Nx.donate x));
        refused_save (fun p ->
            Nx_io_unix.save p (Nx_io.Tiff.encode x) |> Result.error_to_failure));
  ]

(* Files GDAL wrote *)

let gdal =
  cases "files GDAL wrote load as the arrays it was given" ~id:Fun.id
    [
      "tiff_lzw_u16_tiles";
      "tiff_deflate_f32_bigtiff_mm";
      "tiff_lzw_f64_strips";
      "tiff_deflate_i16_mm_tiles";
      "tiff_none_u32";
      "tiff_lzw_i32";
      "tiff_lzw_u8_rgb";
      "tiff_none_u1";
      "tiff_none_u3_mm";
      "tiff_lzw_u12_rgb";
      "tiff_deflate_u15_tiles";
      "tiff_deflate_u17_bigtiff";
      "tiff_deflate_u31_mm_tiles";
    ] (fun name ->
      equal packed
        (Nx_io_unix.load (fixture (name ^ ".npy")) Nx_io.Npy.decode
        |> Result.error_to_failure)
        (load_one (fixture (name ^ ".tif"))))

(* Partial files *)

module P = Nx_io.Partial

(* The partial file "part" of [whole] that holds the bytes [held] marks, added
   in pieces of at most 61 bytes, so that a chunk often spans several. *)
let partial whole held =
  let n = String.length whole in
  let rec from i p =
    if i = n then p
    else if not held.(i) then from (i + 1) p
    else begin
      let j = ref i in
      while !j < n && held.(!j) && !j - i < 61 do
        incr j
      done;
      from !j (P.add p ~at:i (String.sub whole i (!j - i)))
    end
  in
  from 0 (P.v ~name:"part" ~length:n)

(* What a call did: returned, lacked ranges, or raised, its message past its
   file's name. A call on a whole file returns [Ok]. *)
type 'a outcome =
  | Done of 'a
  | Lacks of (int * int) list
  | Raised of string
  | Refused of string

let past name m =
  let prefix = name ^ ": " in
  let k = String.length prefix in
  if String.starts_with ~prefix m then String.sub m k (String.length m - k)
  else m

let outcome name f =
  match f () with
  | Ok x -> Done x
  | Error (`Missing rs) -> Lacks rs
  | Error (`Malformed m) -> Raised (past name m)
  | exception Invalid_argument m -> Refused m

let outcomes t =
  let pp ppf = function
    | Done x -> Format.fprintf ppf "Done %a" (Testable.pp t) x
    | Lacks rs ->
        Format.fprintf ppf "Lacks [%s]"
          (String.concat "; "
             (List.map (fun (a, n) -> Printf.sprintf "(%d, %d)" a n) rs))
    | Raised m -> Format.fprintf ppf "Raised %S" m
    | Refused m -> Format.fprintf ppf "Refused %S" m
  in
  let equal a b =
    match (a, b) with
    | Done x, Done y -> Testable.equal t x y
    | Done _, _ | _, Done _ -> false
    | _ -> a = b
  in
  Testable.make ~pp ~equal

let ifds = outcomes (list (list (pair int value)))
let windowed = outcomes packed
let decoded_tags ds = List.map T.tags ds

let tags = function
  | Done ds -> Done (decoded_tags ds)
  | Lacks rs -> Lacks rs
  | Raised m -> Raised m
  | Refused m -> Refused m

(* A partial file's IFDs, and a window of an IFD, as outcomes. *)
let decode_of p = outcome "part" (fun () -> Nx_io.Tiff.decode_partial p)

(* A whole file's result, its message as a partial file's. *)
let of_whole r = Result.map_error (fun m -> `Malformed m) r

let window_of name d (row, rows, col, cols) =
  outcome name (fun () -> T.window d ~row ~col ~rows ~cols)

(* The same on the whole file [whole]. *)
let whole_of whole k win =
  let path = file whole in
  let ds =
    outcome path (fun () -> of_whole (Nx_io_unix.load path Nx_io.Tiff.decode))
  in
  let w =
    match ds with
    | Done ds when k < List.length ds ->
        let row, rows, col, cols = win in
        Some
          (outcome path (fun () ->
               of_whole (T.window (List.nth ds k) ~row ~col ~rows ~cols)))
    | _ -> None
  in
  (tags ds, w)

(* The samples of IFD [k] of the whole file [whole], under the name [part]. *)
let samples_of whole k =
  match Nx_io.Tiff.decode ~name:"part" (Rig.Buffer.of_string whole) with
  | Ok ds when k < List.length ds ->
      Some (outcome "part" (fun () -> of_whole (T.samples (List.nth ds k))))
  | _ -> None

(* [rs] is a list of ranges of a file of [n] bytes in normal form: not empty,
   each of a byte or more, sorted, apart, and lacking from [held]. *)
let check_ranges ~held n rs =
  if rs = [] then failf "no range";
  ignore
    (List.fold_left
       (fun prev (at, len) ->
         if len <= 0 || at < prev || at + len > n then
           failf "range (%d, %d) after byte %d, in %d bytes" at len prev n;
         for i = at to at + len - 1 do
           if held.(i) then failf "range (%d, %d) holds byte %d" at len i
         done;
         at + len + 1)
       0 rs
      : int)

let hold held rs = List.iter (fun (at, n) -> Array.fill held at n true) rs

(* Drawn partial files: a file of one or two IFDs of a raster built from the
   specifications, packed samples among them, half with a byte flipped, anywhere
   or in the first IFD; the bytes held, none or all but a few holes, and a few
   ranges more; an IFD, and a window of its raster: whole, of no pixel or
   any. *)
type drawn = {
  whole : string;
  r : raster;
  l : layout;
  count : int;
  held : bool array;
  more : (int * int) list;
  k : int;
  win : int * int * int * int;
}

let pp_drawn ppf d =
  let holes = Array.fold_left (fun n h -> if h then n else n + 1) 0 d.held in
  let row, rows, col, cols = d.win in
  Format.fprintf ppf
    "%d by %d by %d of %d bits, %a, %d IFDs, %d of %d bytes lacking, IFD %d, \
     %d rows from %d, %d columns from %d"
    d.r.h d.r.w d.r.c d.r.bits pp_layout d.l d.count holes
    (String.length d.whole) d.k rows row cols col

let span n =
  let open Gen in
  frequency
    [
      (1, constant (0, n));
      (1, map (fun a -> (a, 0)) (int_range 0 n));
      ( 4,
        let* a = int_range 0 (n - 1) in
        let+ k = int_range 1 (n - a) in
        (a, k) );
    ]

let built_raster =
  let open Gen in
  let* x = rasters in
  let+ l = layouts x in
  (raster x, l)

let drawn =
  let open Gen in
  let* r, l = frequency [ (3, built_raster); (1, packed_files) ] in
  let* count = frequency [ (3, constant 1); (1, constant 2) ] in
  let encoded rows = encode l r rows (Array.length rows.(0)) in
  let blobs = List.map encoded (cut l r) in
  let built = build l.form (List.init count (fun _ -> ifd l r blobs)) in
  let n = String.length built in
  (* The first IFD's offset, from the header, and its first 200 bytes. *)
  let first =
    match (l.form.bigtiff, l.form.mm) with
    | false, false -> Int32.to_int (String.get_int32_le built 4)
    | false, true -> Int32.to_int (String.get_int32_be built 4)
    | true, false -> Int64.to_int (String.get_int64_le built 8)
    | true, true -> Int64.to_int (String.get_int64_be built 8)
  in
  let* flip =
    frequency
      [
        (2, constant None);
        (1, map Option.some (int_range 0 (n - 1)));
        (1, map Option.some (int_range first (Int.min (n - 1) (first + 200))));
      ]
  in
  let whole = match flip with None -> built | Some i -> flip_byte built i in
  let range =
    let* at = int_range 0 (n - 1) in
    let+ len = int_range 1 (Int.max 1 (n / 8)) in
    (at, Int.min len (n - at))
  in
  let* held =
    frequency
      [
        (1, constant (Array.make n false));
        ( 4,
          let+ holes = list ~size:(int_range 0 4) range in
          let held = Array.make n true in
          List.iter (fun (at, len) -> Array.fill held at len false) holes;
          held );
      ]
  in
  let* more = list ~size:(int_range 0 3) range in
  let* k = int_range 0 (count - 1) in
  let+ row, rows = span r.h and+ col, cols = span r.w in
  { whole; r; l; count; held; more; k; win = (row, rows, col, cols) }

let drawn = Gen.with_pp pp_drawn drawn

(* [fill whole p rs] is [p] holding [whole]'s bytes of the ranges [rs]. *)
let fill whole p rs =
  List.fold_left (fun p (at, n) -> P.add p ~at (String.sub whole at n)) p rs

let raised = function Raised _ -> true | _ -> false

let covers_layout d =
  cover "two IFDs" (d.count = 2);
  cover "packed samples" (is_packed d.r.bits);
  cover "tiles" (match d.l.chunks with Tiles _ -> true | Strips _ -> false);
  cover "LZW" (d.l.codec = 5);
  cover "Deflate" (d.l.codec = 8);
  cover "horizontal differencing" (d.l.predictor = 2);
  cover "the floating point predictor" (d.l.predictor = 3);
  cover "MM" d.l.form.mm;
  cover "BigTIFF" d.l.form.bigtiff

let agreement =
  prop ~count:400
    "a partial file decodes as its whole file, once it holds the ranges it \
     names"
    drawn (fun d ->
      let n = String.length d.whole and held = Array.copy d.held in
      let decoded, window = whole_of d.whole d.k d.win in
      (* Each call's ranges are added until it returns or raises: a round adds a
         byte or more, so a file takes at most a round a byte. *)
      let rounds = ref 0 in
      let rec loop p call =
        incr rounds;
        if !rounds > n + 2 then failf "%d rounds for %d bytes" !rounds n;
        match call p with
        | Lacks rs ->
            check_ranges ~held n rs;
            hold held rs;
            loop (fill d.whole p rs) call
        | o -> (o, p)
      in
      let o, p = loop (partial d.whole d.held) decode_of in
      covers_layout d;
      cover "nothing held at first" (Array.for_all not d.held);
      cover "raised" (raised o);
      equal ifds decoded (tags o);
      let first = !rounds in
      let window_at p =
        match decode_of p with
        | Done ds -> window_of "part" (List.nth ds d.k) d.win
        | o -> failf "decoded once, then %a" (Testable.pp ifds) (tags o)
      in
      let read_window =
        match (o, window) with
        | Done ds, Some window when d.k < List.length ds ->
            let w, _ = loop p window_at in
            equal windowed window w;
            true
        | _ -> false
      in
      let _, rows, _, cols = d.win in
      cover "a window that lacked a chunk" (read_window && !rounds > first + 1);
      cover "a window of no pixel" (read_window && (rows = 0 || cols = 0)))

let unread =
  prop ~count:400 "no result depends on a byte the partial file lacks" drawn
    (fun d ->
      let n = String.length d.whole in
      let flip i c =
        if d.held.(i) then c else Char.chr (Char.code c lxor 0xff)
      in
      let other = String.mapi flip d.whole in
      let decoded, window = whole_of d.whole d.k d.win in
      let decoded', window' = whole_of other d.k d.win in
      let lacking = Array.exists not d.held in
      let o = decode_of (partial d.whole d.held) in
      let w =
        match o with
        | Lacks rs ->
            check_ranges ~held:d.held n rs;
            None
        | o -> (
            equal ifds decoded (tags o);
            equal ifds decoded' (tags o);
            match o with
            | Done ds when d.k < List.length ds -> (
                let ifd = List.nth ds d.k in
                (match outcome "part" (fun () -> T.samples ifd) with
                | Lacks rs -> check_ranges ~held:d.held n rs
                | x -> equal (option windowed) (samples_of d.whole d.k) (Some x));
                match window_of "part" ifd d.win with
                | Lacks rs ->
                    check_ranges ~held:d.held n rs;
                    None
                | w ->
                    equal (option windowed) window (Some w);
                    equal (option windowed) window' (Some w);
                    Some w)
            | _ -> None)
      in
      cover "IFDs decoded beside a hole"
        (lacking && match o with Done _ -> true | _ -> false);
      cover "a window beside a hole" (lacking && Option.is_some w);
      cover "a raise beside a hole"
        (lacking && (raised o || Option.fold ~none:false ~some:raised w)))

let monotone =
  prop ~count:300 "adding bytes never turns a result into Error" drawn (fun d ->
      let p = partial d.whole d.held in
      let q = fill d.whole p d.more in
      let window =
        match decode_of p with
        | Done ds when d.k < List.length ds -> (
            let ds' =
              match decode_of q with
              | Done ds' -> ds'
              | o -> failf "decoded, then %a" (Testable.pp ifds) (tags o)
            in
            equal ifds (Done (decoded_tags ds)) (Done (decoded_tags ds'));
            let old = List.nth ds d.k and fresh = List.nth ds' d.k in
            match window_of "part" old d.win with
            | Done x as w ->
                equal windowed (Done x) (window_of "part" fresh d.win);
                Some w
            | Lacks rs as w ->
                (* The IFD decoded before the ranges were added never reads
                   them; one decoded after does. *)
                let q = fill d.whole q rs in
                let fresh =
                  List.nth (Result.get_ok (Nx_io.Tiff.decode_partial q)) d.k
                in
                equal windowed (Lacks rs) (window_of "part" old d.win);
                if window_of "part" fresh d.win = Lacks rs then
                  failf "the ranges added, the same ranges again";
                Some w
            | Raised _ | Refused _ -> None)
        | _ -> None
      in
      cover "a window, then more bytes"
        (d.more <> [] && match window with Some (Done _) -> true | _ -> false);
      cover "an IFD decoded before its ranges were added"
        (match window with Some (Lacks _) -> true | _ -> false))

(* [small]'s file: its two strips of 60 bytes at bytes 8 and 68, then its
   IFD. *)
let strips = tiff plain (raster small)

let strips_held lo hi =
  Array.init (String.length strips) (fun i -> i < lo || i >= hi)

let lacks rs = Lacks rs

(* Tiff.window *)

(* A file built from the specifications, and a window of its raster: whole, of
   no pixel or any. *)
let windows =
  let open Gen in
  let* r, l = frequency [ (3, built_raster); (1, packed_files) ] in
  let+ row, rows = span r.h and+ col, cols = span r.w in
  (r, l, (row, rows, col, cols))

let windows =
  Gen.with_pp
    (fun ppf (r, l, (row, rows, col, cols)) ->
      Format.fprintf ppf
        "%d by %d by %d of %d bits, %a, %d rows from %d, %d columns from %d" r.h
        r.w r.c r.bits pp_layout l rows row cols col)
    windows

let window_tests =
  [
    (* Every cover is drawn with p = 1/6 or more a case: at 150 cases a run
       misses one with (5/6)^150 = 1.3e-12. *)
    prop ~count:150 "a window is the slice of the samples it covers" windows
      (fun (r, l, (row, rows, col, cols)) ->
        cover "tiles"
          (match l.chunks with Tiles _ -> true | Strips _ -> false);
        cover "packed samples" (is_packed r.bits);
        cover "no row or no column" (rows = 0 || cols = 0);
        cover "from inside the raster"
          (row > 0 && col > 0 && rows > 0 && cols > 0);
        let b = Rig.Buffer.of_string (tiff l r) in
        let d =
          List.hd (Nx_io.Tiff.decode ~name:"t.tif" b |> Result.error_to_failure)
        in
        let (Nx.P s) = T.samples d |> Result.error_to_failure in
        let y = T.window d ~row ~col ~rows ~cols |> Result.error_to_failure in
        equal memory Own_memory (memory_of y);
        equal packed
          (Nx.P (Nx.slice [ Nx.R (row, row + rows); Nx.R (col, col + cols) ] s))
          y);
    test "returns where samples raises for a chunk it does not cover" (fun () ->
        (* [small]'s second strip is no LZW stream: its first code is not
           ClearCode. *)
        let l = { plain with codec = 5 } in
        let r = raster small in
        let blobs = List.map (fun rows -> encode l r rows 15) (cut l r) in
        let path = with_blobs l [ List.hd blobs; "\255\255\255\255" ] in
        let d =
          List.hd
            (Nx_io_unix.load path Nx_io.Tiff.decode |> Result.error_to_failure)
        in
        fails ~path ~naming:"Compression (259) 5" (fun () -> T.samples d);
        let (Nx.P s) = small in
        equal windowed
          (Done (Nx.P (Nx.slice [ Nx.R (0, 2) ] s)))
          (outcome path (fun () ->
               of_whole (T.window d ~row:0 ~rows:2 ~col:0 ~cols:5))));
    test
      "raises for every chunk's offset and count, the chunks it does not cover \
       among them" (fun () ->
        let path = edited (replace (long f 279 [ 60; 1000 ])) in
        let d =
          List.hd
            (Nx_io_unix.load path Nx_io.Tiff.decode |> Result.error_to_failure)
        in
        fails ~path ~naming:"strip 1" (fun () ->
            T.window d ~row:0 ~col:0 ~rows:2 ~cols:5));
    test
      "refuses strips whose counts sum past the largest integer, in a partial \
       file of any length" (fun () ->
        (* Two strips of 2^61 bytes in a partial file of [max_int] bytes: their
           sum wraps past [max_int]. *)
        let x = Nx.P (Nx.zeros Nx.uint8 [| 2; 1; 1 |]) in
        let l =
          { plain with form = { f with bigtiff = true }; chunks = Strips 1 }
        in
        let count = 1 lsl 61 in
        let fields _ =
          by_tag (fields l (raster x) ~at:[ 16; 16 ] ~counts:[ count; count ])
        in
        let whole = build l.form [ ([], fields) ] in
        let p =
          Nx_io.Partial.add
            (Nx_io.Partial.v ~name:"part" ~length:max_int)
            ~at:0 whole
        in
        match Nx_io.Tiff.decode_partial p with
        | Ok [ d ] ->
            fails ~path:"part" ~naming:"StripByteCounts (279)" (fun () ->
                malformed (T.window d ~row:0 ~col:0 ~rows:1 ~cols:1))
        | _ -> failf "not one IFD");
    test "a window of no row reads no chunk" (fun () ->
        let p = partial strips (strips_held 8 128) in
        let d = List.hd (Result.get_ok (Nx_io.Tiff.decode_partial p)) in
        let (Nx.P s) = small in
        let none = Nx.P (Nx.slice [ Nx.R (0, 0) ] s) in
        equal windowed (Done none) (window_of "part" d (4, 0, 0, 5)));
    cases "a window outside the raster is refused"
      ~id:(fun (row, rows, col, cols) ->
        Printf.sprintf "%d rows from %d, %d columns from %d" rows row cols col)
      [ (0, 5, 0, 5); (-1, 1, 0, 5); (0, 4, 1, 5); (0, 4, 0, -1); (4, 1, 0, 5) ]
      (fun (row, rows, col, cols) ->
        let b = Rig.Buffer.of_string strips in
        let d =
          List.hd
            (Nx_io.Tiff.decode ~name:"strips.tif" b |> Result.error_to_failure)
        in
        invalid ~by:"Nx_io.Tiff.window" (fun () ->
            T.window d ~row ~col ~rows ~cols));
  ]

(* Partial files *)

let ranges_merge =
  test "ranges merge where they touch and name a chunk's tail" (fun () ->
      let win p rows =
        match Nx_io.Tiff.decode_partial p with
        | Ok [ d ] -> window_of "part" d (0, rows, 0, 5)
        | _ -> failf "not one IFD"
      in
      let p = partial strips (strips_held 8 128) in
      equal windowed (lacks [ (8, 120) ]) (win p 4);
      equal windowed (lacks [ (8, 60) ]) (win p 2);
      let p = partial strips (strips_held 18 128) in
      equal windowed (lacks [ (18, 110) ]) (win p 4))

(* One partial file of [strips] shared between domains, against the bytes it
   holds: a call's reference is the same call on a partial file made afresh, on
   one domain, from those bytes. Every command but start takes a partial file,
   which start makes with no precondition.

   Only the prefix makes values, so add runs only in a case whose prefix calls
   start and then add. With add listed once that is 0.28 of the cases, and 20
   cases missed add in one run of 770; listed three times it is 0.41, and 50
   cases miss add with 0.59^50 = 4e-12. The other commands run more often. *)
let part = abstract "p"

let held_range =
  let n = String.length strips in
  Gen.with_pp
    (fun ppf (at, len) -> Format.fprintf ppf "(%d, %d)" at len)
    Gen.(
      let* at = int_range 0 (n - 1) in
      let+ len = int_range 1 (n - at) in
      (at, len))

(* The window of the whole raster of a partial file's first IFD. *)
let whole_window p =
  match decode_of p with
  | Done (d :: _) -> window_of "part" d (0, 4, 0, 5)
  | Done [] -> Raised "no IFD"
  | Lacks rs -> Lacks rs
  | Raised m -> Raised m
  | Refused m -> Refused m

let shared_partial =
  let add =
    command "add"
      (held_range @-> part ^-> makes part)
      (fun (at, len) held ->
        let held = Array.copy held in
        Array.fill held at len true;
        held)
      (fun (at, len) p -> P.add p ~at (String.sub strips at len))
  in
  stateful ~domains:2 ~count:50 ~steps:4
    "a partial file shared between domains reads as one made afresh"
    [
      command "start"
        (Gen.unit @-> makes part)
        (fun () -> Array.make (String.length strips) false)
        (fun () -> P.v ~name:"part" ~length:(String.length strips));
      add;
      add;
      add;
      command "decode"
        (part ^-> returns ifds)
        (fun held -> tags (decode_of (partial strips held)))
        (fun p -> tags (decode_of p));
      command "window"
        (part ^-> returns windowed)
        (fun held -> whole_window (partial strips held))
        whole_window;
    ]

let partial_v =
  [
    test "a negative length is refused" (fun () ->
        invalid ~by:"Nx_io.Partial.v" (fun () -> P.v ~name:"part" ~length:(-1)));
  ]

let partial_add =
  let p =
    lazy (P.add (P.add (P.v ~name:"part" ~length:10) ~at:0 "abcd") ~at:2 "cdef")
  in
  [
    test "leaves the partial file it was given as it was" (fun () ->
        let p = partial strips (strips_held 8 128) in
        let before = tags (decode_of p) in
        ignore (fill strips p [ (8, 120) ] : P.t);
        equal ifds before (tags (decode_of p)));
    test "a byte that differs from one held raises naming its offset" (fun () ->
        let q = P.add (Lazy.force p) ~at:6 "gh" in
        raises_match
          (function
            | Failure m ->
                String.starts_with ~prefix:"part: " m
                && Exn.failure ~sub:"byte 3" (Failure m)
            | _ -> false)
          (fun () -> P.add q ~at:3 "xy"));
    cases "bytes outside the file are refused" ~id:fst
      [ ("before it", (-1, "a")); ("past its end", (8, "abc")) ]
      (fun (_, (at, s)) ->
        invalid ~by:"Nx_io.Partial.add" (fun () -> P.add (Lazy.force p) ~at s));
  ]

let decode_tests =
  [
    test "it names a header, then an IFD's entry count, then its entries"
      (fun () ->
        let p = P.v ~name:"part" ~length:(String.length strips) in
        equal ifds (lacks [ (0, 8) ]) (tags (decode_of p));
        let p = fill strips p [ (0, 8) ] in
        equal ifds (lacks [ (128, 2) ]) (tags (decode_of p));
        let p = fill strips p [ (128, 2) ] in
        let n = String.get_uint16_le strips 128 in
        equal ifds (lacks [ (130, (12 * n) + 4) ]) (tags (decode_of p)));
    test "a BigTIFF header's offset lies after its first 8 bytes" (fun () ->
        let l = { plain with form = { f with bigtiff = true } } in
        let whole = tiff l (raster small) in
        let p = partial whole (Array.init (String.length whole) (( > ) 8)) in
        equal ifds (lacks [ (8, 8) ]) (tags (decode_of p)));
    test "one round names a value of an IFD and the entries of the next"
      (fun () ->
        let r = raster small in
        let one = ifd plain r (blobs plain r) in
        let whole = build f [ one; one ] in
        let u32 at = Int32.to_int (String.get_int32_le whole at) in
        let first = u32 4 in
        let entries = 12 * String.get_uint16_le whole first in
        let next = u32 (first + 2 + entries) in
        (* The first IFD's BitsPerSample, three shorts after its link, and what
           follows the second's count. *)
        let rs = [ (first + 2 + entries + 4, 6); (next + 2, entries + 4) ] in
        let held i = List.for_all (fun (at, n) -> i < at || i >= at + n) rs in
        equal ifds (lacks rs)
          (tags
             (decode_of
                (partial whole (Array.init (String.length whole) held)))));
    test "a file shorter than a header raises with its name" (fun () ->
        fails ~path:"part" (fun () ->
            malformed (Nx_io.Tiff.decode_partial (P.v ~name:"part" ~length:5))));
  ]

let samples_lacking =
  test "samples of a partial file's IFD are the ranges it lacks" (fun () ->
      let p = partial strips (strips_held 30 40) in
      let d = List.hd (Result.get_ok (Nx_io.Tiff.decode_partial p)) in
      equal
        (list (pair int int))
        [ (30, 10) ]
        (match T.samples d with Error (`Missing rs) -> rs | _ -> []))

let samples_shared =
  test
    "samples of a partial file lie over the bytes one add gave, which a \
     donation leaves as they were" (fun () ->
      let all = Array.make (String.length strips) true in
      let samples p =
        let ds = Result.get_ok (Nx_io.Tiff.decode_partial p) in
        Result.get_ok (T.samples (List.hd ds))
      in
      let p =
        P.add (P.v ~name:"part" ~length:(Array.length all)) ~at:0 strips
      in
      let (Nx.P x as s) = samples p in
      equal ~msg:"shares its memory" bool true (overlap s (samples p));
      ignore (Nx.neg (Nx.donate x));
      equal packed small (samples p);
      let pieces = partial strips all in
      equal ~msg:"shares its memory, from several adds" bool false
        (overlap (samples pieces) (samples pieces)))

(* A Sentinel-2 file *)

(* Bytes of a cloud-optimised GeoTIFF of the Microsoft Planetary Computer,
   Sentinel-2 L2A tile T31UCT's B04 band of 2025-07-01 (baseline N05.11),
   [s2_length] bytes: its first 6556, which hold its five IFDs and their values,
   and tile 348 of its first IFD, at [s2_at], a Deflate stream of 512 by 512
   samples of 15 bits, partly nodata. cut/NOTICE gives their source. *)
let s2_length = 246_755_406
let s2_at = 207_111_118
let s2_head = Filename.concat "cut" "s2_b04_head.bin"
let s2_tile = Filename.concat "cut" "s2_b04_tile348.bin"

(* The tile as GDAL 3.12.2 decodes it from the whole file: the MD5 of its
   samples as little-endian [uint16], in C order, and their largest value, sum
   and count of nonzero. *)
let s2_md5 = "9e8cb3052738828e8d6d1470be4772aa"
let s2_stats = [ 2478; 6_822_003; 3292 ]

let s2_digest p =
  let x = Nx.unpack Nx.uint16 p in
  let vs = Nx.to_array x in
  let le = Bytes.create (2 * Array.length vs) in
  Array.iteri (fun i v -> Bytes.set_uint16_le le (2 * i) v) vs;
  ( Nx.shape x,
    Digest.to_hex (Digest.bytes le),
    [
      Array.fold_left Int.max 0 vs;
      Array.fold_left ( + ) 0 vs;
      Array.fold_left (fun n v -> if v = 0 then n else n + 1) 0 vs;
    ] )

let s2_expected = ([| 512; 512; 1 |], s2_md5, s2_stats)
let digest = triple (array int) string (list int)

let sentinel =
  test "a tile of a Sentinel-2 file loads as GDAL decodes it" (fun () ->
      (* The tile under an IFD of the file's first IFD's sample tags, its raster
         cut to the tile. *)
      let first =
        T.tags
          (List.hd
             (Nx_io_unix.load s2_head Nx_io.Tiff.decode
             |> Result.error_to_failure))
      in
      equal
        (list (option value))
        [
          Some (T.Short [| 15 |]);
          Some (T.Short [| 8 |]);
          Some (T.Short [| 1 |]);
          Some (T.Short [| 1 |]);
          Some (T.Short [| 512 |]);
          Some (T.Short [| 512 |]);
        ]
        (List.map
           (fun t -> List.assoc_opt t first)
           [ 258; 259; 317; 339; 322; 323 ]);
      let tile = read s2_tile in
      let fields at =
        by_tag
          [
            short f 256 [ 512 ];
            short f 257 [ 512 ];
            short f 258 [ 15 ];
            short f 259 [ 8 ];
            short f 262 [ 1 ];
            short f 277 [ 1 ];
            short f 284 [ 1 ];
            short f 317 [ 1 ];
            short f 322 [ 512 ];
            short f 323 [ 512 ];
            long f 324 at;
            long f 325 [ String.length tile ];
            short f 339 [ 1 ];
          ]
      in
      let path = file (build f [ ([ tile ], fields) ]) in
      equal digest s2_expected (s2_digest (load_one path)))

let sentinel_ranges =
  test "a tile of a Sentinel-2 file read by its ranges" (fun () ->
      let p = P.add (P.v ~name:"s2" ~length:s2_length) ~at:0 (read s2_head) in
      let ds = Result.get_ok (Nx_io.Tiff.decode_partial p) in
      equal
        (list (list (pair int value)))
        (decoded_tags
           (Nx_io_unix.load s2_head Nx_io.Tiff.decode |> Result.error_to_failure))
        (decoded_tags ds);
      (* Tile 348 is row 15 and column 18 of 22 tiles a row. *)
      let tile d = window_of "s2" d (15 * 512, 512, 18 * 512, 512) in
      equal windowed (lacks [ (s2_at, 6141) ]) (tile (List.hd ds));
      let p = P.add p ~at:s2_at (read s2_tile) in
      match tile (List.hd (Result.get_ok (Nx_io.Tiff.decode_partial p))) with
      | Done x -> equal digest s2_expected (s2_digest x)
      | o -> failf "%a" (Testable.pp windowed) o)

let () =
  exit
    (run "nx.io TIFF"
       [
         group "TIFF" [ reading; packs; gdal; sentinel ];
         group "Tiff.tags" tag_values;
         group "Tiff.samples"
           (read_values @ refusals
           @ [ mapped; samples_lacking; samples_shared ]
           @ corrupted);
         group "Tiff.window" window_tests;
         group "Tiff.decode" load_tests;
         group "Tiff.encode" save_tests;
         group "Partial files"
           [ agreement; unread; monotone; ranges_merge; shared_partial ];
         group "Partial.v" partial_v;
         group "Partial.add" partial_add;
         group "Tiff.decode_partial" (decode_tests @ [ sentinel_ranges ]);
       ])
