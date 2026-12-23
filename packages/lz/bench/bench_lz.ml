(* lz's codecs on three 8 MiB corpora, built as the tests build them
   (Lz_support.corpus): the decoders on lz's own encodings, LZW's on
   Lz_support's, the encoders and checksums on the raw bytes. Each trial builds
   its own input in the worker. Whole-buffer decodes check the output against
   the corpus before measurement. *)

open Bigarray

let size = 8 lsl 20

let corpora =
  [ ("text", Lz_support.Text); ("columns", Columns); ("random", Random) ]

let create n = Array1.create int8_unsigned c_layout n

let input kind n = Lz_support.of_string (Lz_support.corpus kind n)

(* [encoded bound encode raw] is [raw] encoded by [encode], into a
   destination of [bound]'s size cut to the output. *)
let encoded bound encode raw =
  let dst = create (bound (Array1.dim raw)) in
  match encode raw dst with
  | Some n -> Array1.sub dst 0 n
  | None -> failwith "the output exceeds the bound"

let zlib6 = encoded Lz.Zlib.bound (Lz.Zlib.encode ~level:6)
let zstd3 = encoded Lz.Zstd.bound (Lz.Zstd.encode ~level:3)

(* lz has no LZW encoder: Lz_support's, written from TIFF 6.0's. *)
let lzw raw = Lz_support.of_string (Lz_support.lzw (Lz_support.to_string raw))

let check name raw dst = function
  | Ok { Lz.consumed = _; produced } when produced = Array1.dim raw ->
      if Array1.sub dst 0 produced <> raw then
        failwith (name ^ ": the output differs from the raw corpus")
  | Ok { produced; _ } ->
      failwith (Printf.sprintf "%s: %d bytes, not %d" name produced (Array1.dim raw))
  | Error { Lz.at; _ } -> failwith (Printf.sprintf "%s: an error at %d" name at)

let decode ?(room = 0) name raw encode decode =
  Thumper.bench_with_setup ("decode " ^ name)
    ~setup:(fun () ->
      let raw = raw () in
      let src = encode raw and dst = create (Array1.dim raw + room) in
      check name raw dst (decode src dst);
      (src, dst))
    (fun (src, dst) -> decode src dst)

let decoders kind =
  let row name = decode name (fun () -> input kind size) in
  [
    row "zlib6" zlib6 Lz.Zlib.decode;
    row "gz9" (encoded Lz.Gzip.bound (Lz.Gzip.encode ~level:9)) Lz.Gzip.decode;
    row "deflate6"
      (encoded Lz.Deflate.bound (Lz.Deflate.encode ~level:6))
      Lz.Deflate.decode;
    row "zst1" (encoded Lz.Zstd.bound (Lz.Zstd.encode ~level:1)) Lz.Zstd.decode;
    row "zst3" zstd3 Lz.Zstd.decode;
    row "zst12"
      (encoded Lz.Zstd.bound (Lz.Zstd.encode ~level:12))
      Lz.Zstd.decode;
    row "lz4b"
      (encoded Lz.Lz4.Block.bound Lz.Lz4.Block.encode)
      Lz.Lz4.Block.decode;
    row "lz4f"
      (encoded Lz.Lz4.Frame.bound Lz.Lz4.Frame.encode)
      Lz.Lz4.Frame.decode;
    row "snappy" (encoded Lz.Snappy.bound Lz.Snappy.encode) Lz.Snappy.decode;
    row "lzw" lzw Lz.Lzw.decode;
    (* The output's end meets the last block's literals. *)
    decode "zst3 of 64 KiB, exact destination"
      (fun () -> input kind (64 lsl 10))
      zstd3 Lz.Zstd.decode;
  ]

(* Stepped decode: a new decoder per stream, the input in slices of
   [slice] bytes, each run handed to a function that reads none of it, as a
   reader that writes its output elsewhere. *)
let stepped decoder src slice =
  let d = decoder () in
  let n = Array1.dim src in
  let rec go at =
    let len = min slice (n - at) in
    let last = at + len = n in
    match Lz.Decoder.step d ~last (Array1.sub src at len) ignore with
    | Error _ -> failwith "stepped decode failed"
    | Ok (Lz.Done _) -> ()
    | Ok (More k) -> go (at + k)
  in
  go 0

let steps kind suffix encode decoder =
  List.map
    (fun (label, slice) ->
      Thumper.bench_with_setup
        (Printf.sprintf "decode %s in %s steps" suffix label)
        ~setup:(fun () -> encode (input kind size))
        (fun src -> stepped decoder src slice))
    [ ("64 KiB", 64 lsl 10); ("1 MiB", 1 lsl 20) ]

(* A Zstandard frame of [raw] as a stream flushed every 100 bytes writes
   it: a 1 MiB window (RFC 8878, 3.1.1.1.2), then compressed blocks of 100
   raw literals (a 2-byte literals header) and no sequence. Stepped, a run
   holds hundreds of its blocks. *)
let flushed raw =
  let n = Array1.dim raw in
  let b = Buffer.create (n + (n / 25) + 16) in
  Buffer.add_string b "\x28\xb5\x2f\xfd\x00\x50";
  let rec blocks i =
    let k = min 100 (n - i) in
    let size = k + 3 and last = if i + k = n then 1 else 0 in
    let h = last lor (2 lsl 1) lor (size lsl 3) in
    Buffer.add_char b (Char.chr (h land 0xff));
    Buffer.add_char b (Char.chr ((h lsr 8) land 0xff));
    Buffer.add_char b (Char.chr (h lsr 16));
    Buffer.add_char b (Char.chr (4 lor ((k land 0xf) lsl 4)));
    Buffer.add_char b (Char.chr (k lsr 4));
    for j = i to i + k - 1 do
      Buffer.add_char b (Char.chr (Array1.unsafe_get raw j))
    done;
    Buffer.add_char b '\x00';
    if i + k < n then blocks (i + k)
  in
  blocks 0;
  Lz_support.of_string (Buffer.contents b)

let flushed_steps corpus kind =
  Thumper.bench_with_setup "decode zst of 100-byte blocks in 1 MiB steps"
    ~setup:(fun () ->
      let raw = input kind size in
      let src = flushed raw and dst = create (Array1.dim raw) in
      check (corpus ^ " in 100-byte blocks") raw dst (Lz.Zstd.decode src dst);
      src)
    (fun src -> stepped (fun () -> Lz.Zstd.decoder ()) src (1 lsl 20))

(* The deepest levels encode the first 2 MiB, so that a call of each fits the
   deadline's calibration, warmup and samples. Level 12 sizes its tables to an
   input below its 4 MiB window, 20 MiB for 2 MiB and 10 MiB for 1 MiB; at the
   level's 40 MiB, fresh on each call, 1 MiB of random takes ten times as long.
   Level 1 sizes its window to an input of 256 KiB, and its fast finder has a
   faster loop for windows below its 512 KiB. *)
let deep = 2 lsl 20

let encoders =
  [
    ("deflate 1", size, Lz.Deflate.bound, Lz.Deflate.encode ~level:1);
    ("deflate 6", size, Lz.Deflate.bound, Lz.Deflate.encode ~level:6);
    ("deflate 9 of 2 MiB", deep, Lz.Deflate.bound, Lz.Deflate.encode ~level:9);
    ("deflate 6 of 256 B", 256, Lz.Deflate.bound, Lz.Deflate.encode ~level:6);
    ("zstd 1", size, Lz.Zstd.bound, Lz.Zstd.encode ~level:1);
    ("zstd 1 of 256 KiB", 256 lsl 10, Lz.Zstd.bound, Lz.Zstd.encode ~level:1);
    ("zstd 3", size, Lz.Zstd.bound, Lz.Zstd.encode ~level:3);
    ("zstd 12 of 2 MiB", deep, Lz.Zstd.bound, Lz.Zstd.encode ~level:12);
    ("zstd 12 of 1 MiB", 1 lsl 20, Lz.Zstd.bound, Lz.Zstd.encode ~level:12);
    ("lz4", size, Lz.Lz4.Block.bound, Lz.Lz4.Block.encode);
    ("snappy", size, Lz.Snappy.bound, Lz.Snappy.encode);
  ]

(* The ratio each encoder reaches, printed once beside the rows. *)
let encode kind (label, n, bound, encode) =
  Thumper.bench_with_setup ("encode " ^ label)
    ~setup:(fun () ->
      let raw = input kind n in
      let dst = create (bound n) in
      (match encode raw dst with
      | Some n ->
          Printf.eprintf "ratio %s: %.3f\n%!" label
            (float (Array1.dim raw) /. float n)
      | None -> failwith (label ^ ": the output exceeds the bound"));
      (raw, dst))
    (fun (raw, dst) -> encode raw dst)

(* The Zstandard encoder stepped over the corpus in 1 MiB slices, as a
   writer of a stream does, each run handed to a function that reads none
   of it. *)
let encode_steps kind =
  Thumper.bench_with_setup "encode zstd 3 in 1 MiB steps"
    ~setup:(fun () -> input kind size)
    (fun raw ->
      let e = Lz.Zstd.encoder ~level:3 () in
      let n = Array1.dim raw in
      let rec go at =
        let len = min (1 lsl 20) (n - at) in
        let last = at + len = n in
        Lz.Encoder.step e ~last (Array1.sub raw at len) ignore;
        if not last then go (at + len)
      in
      go 0)

(* One deflate encoder over the corpus's first 256 bytes, a whole stream a
   call, as a writer of many short streams keeps one. *)
let encode_short kind =
  Thumper.bench_with_setup "encode deflate 6 of 256 B with one encoder"
    ~setup:(fun () -> (input kind 256, Lz.Deflate.encoder ~level:6 ()))
    (fun (src, e) -> Lz.Encoder.step e ~last:true src ignore)

let corpus (name, kind) =
  Thumper.group name
    (decoders kind
    @ steps kind "zlib6" zlib6 Lz.Zlib.decoder
    @ steps kind "zst3" zstd3 (fun () -> Lz.Zstd.decoder ())
    @ [ flushed_steps name kind ]
    @ List.map (encode kind) encoders
    @ [ encode_steps kind; encode_short kind ])

let checksums =
  let sizes = [ ("4 KiB", 4 lsl 10); ("64 KiB", 64 lsl 10); ("8 MiB", 8 lsl 20) ] in
  let row (label, size) (name, f) =
    Thumper.bench_with_setup
      (Printf.sprintf "%s of %s" name label)
      ~setup:(fun () -> input Random size)
      f
  in
  Thumper.group "checksums"
    (List.concat_map
       (fun size ->
         List.map (row size)
           [
             ("crc32", fun b -> ignore (Lz.Crc32.bigbytes b));
             ("adler32", fun b -> ignore (Lz.adler32 1l b));
             ("xxh64", fun b -> ignore (Lz.xxh64 0L b));
           ])
       sizes)

(* lz's LZ4 block of 8 MiB of zeros, one match at offset 1, decoded into
   a destination of exactly its size, where the match ends too near the
   destination's end for the fast loop and the exact loop copies it, and
   into one with room past its output, where the fast loop does. *)
let zeros =
  let raw () =
    let b = create size in
    Array1.fill b 0;
    b
  in
  let row name room =
    decode ~room name raw
      (encoded Lz.Lz4.Block.bound Lz.Lz4.Block.encode)
      Lz.Lz4.Block.decode
  in
  Thumper.group "zeros" [ row "lz4b, exact destination" 0; row "lz4b" 64 ]

(* 8 MiB of base64's digits, drawn from random bytes: nearly all literals, of 6
   bits each, whose Huffman codes a decoder must read one by one. *)
let base64 =
  let digits =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
  in
  let raw () =
    let b = input Random size in
    for i = 0 to size - 1 do
      b.{i} <- Char.code digits.[b.{i} land 63]
    done;
    b
  in
  Thumper.group "base64" [ decode "zst3" raw zstd3 Lz.Zstd.decode ]

(* A fresh Zstandard encoder for each 64 KiB stream of text, beside 128 MiB
   of live OCaml values, as a server that encodes each response with its
   own encoder holds them: the collector paces its major cycles to the
   memory an encoder says it holds, and each cycle marks the live heap. *)
let fresh_encoders =
  let row level =
    Thumper.bench_with_setup
      (Printf.sprintf "encode zstd %d of 64 KiB with a fresh encoder" level)
      ~setup:(fun () ->
        let live = Array.init (16 lsl 10) (fun i -> Array.make 1023 i) in
        (input Text (64 lsl 10), live))
      (fun (src, _) ->
        let e = Lz.Zstd.encoder ~level () in
        Lz.Encoder.step e ~last:true src ignore)
  in
  Thumper.group "fresh encoders" [ row 3; row 12 ]

let () =
  exit
    (Thumper.run "lz"
       ~budgets:[ Thumper.Budget.no_slower_than 0.10 ]
       (List.map corpus corpora @ [ zeros; base64; checksums; fresh_encoders ]))
