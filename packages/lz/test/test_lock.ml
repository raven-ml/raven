(* The domain lock, as lz.mli's "Buffers and the domain lock" and [Crc32] state
   it. A call releases the lock once its work reaches its threshold, and checks
   its work between the units it works in: blocks, members, each 32 KiB of a
   decode's output, and before an LZ4 or Snappy copy of 32 KiB or more.
   [Lz.releases] counts the calling thread's releases, so that each law is
   exact: at a threshold's neighbours, on calls that do little work whatever
   their input, and on calls that do much from a short input. [Lz.released_at]
   is the work a call had counted at its release, which a call holding the lock
   for at most its threshold and one unit keeps under their sum. *)

open Windtrap

let kib = 1024
let mib = 1024 * kib

(* Each call's threshold, in bytes of work: 8 KiB, except 4 KiB when deflate,
   zlib or gzip encodes and 16 KiB when LZ4 or Snappy decodes; a checksum
   releases on 1 MiB. *)
let deflate_decode = 8 * kib
let deflate_encode = 4 * kib
let zstd_decode = 8 * kib
let zstd_encode = 8 * kib
let lz4_decode = 16 * kib
let lz4_encode = 8 * kib
let snappy_decode = 16 * kib
let snappy_encode = 8 * kib
let checksum = mib

(* [releases f] is [f ()] and the times it released the lock. *)
let releases f =
  let before = Lz.releases () in
  let r = f () in
  (r, Lz.releases () - before)

let count f = snd (releases f)

(* [released f] is [f ()], the times it released the lock and the work it had
   counted when it did. *)
let released f =
  let r, k = releases f in
  (r, k, Lz.released_at ())

(* The most output a decode writes between two checks. *)
let span = 32 * kib

(* The most work a Zstandard decode does between two checks: under 4 KiB of
   small blocks, which it checks before only once 4 KiB has added up, then a
   block of at most 128 KiB of output from at most 128 KiB of input, its 3-byte
   header, and a frame's header and checksum, at most 18 and 4 bytes. *)
let zstd_unit = (4 * kib) + (2 * 128 * kib) + 3 + 18 + 4

(* [neighbours name t work] states that the call [work w] prepares, whose work
   is [w], holds the lock at [t - 1] and releases it once at [t]. *)
let neighbours name t work =
  cases name
    ~id:(fun (w, n) -> Printf.sprintf "%d bytes, %d releases" w n)
    [ (t - 1, 0); (t, 1) ]
    (fun (w, n) ->
      let call = work w in
      equal int ~msg:"releases" n (count call))

(* Bytes *)

let byte v = String.make 1 (Char.chr v)
let le n v = String.init n (fun i -> Char.chr ((v lsr (8 * i)) land 0xff))

let be n v =
  String.init n (fun i -> Char.chr ((v lsr (8 * (n - 1 - i))) land 0xff))

let text n = Lz_support.corpus Text n

let ok_produced n = function
  | Ok { Lz.produced; _ } -> equal int ~msg:"produced" n produced
  | Error e -> failf "%a" Lz.pp_error e

(* Deflate (RFC 1951, 3.2.4): a stored block, its header byte then LEN and NLEN,
   5 bytes before its data. *)
let stored ~final s =
  let n = String.length s in
  byte (if final then 1 else 0) ^ le 2 n ^ le 2 (n lxor 0xffff) ^ s

(* A raw deflate stream whose blocks before the last take and write [w] bytes,
   with what it decodes to: one stored block of [(w - 5) / 2] bytes when [w] is
   odd, two when it is even, then an empty final block. *)
let deflate_work w =
  let a = String.make ((w - 5) / 2) 'a' in
  let n = (w - 10) / 2 in
  let b = String.make (n / 2) 'b' and c = String.make (n - (n / 2)) 'c' in
  let data = if w mod 2 = 1 then a else b ^ c in
  let body =
    if w mod 2 = 1 then stored ~final:false a
    else stored ~final:false b ^ stored ~final:false c
  in
  (body ^ stored ~final:true "", data)

(* A zlib stream (RFC 1950) whose header, 2 bytes, and blocks before the last
   take and write [w] bytes, with its length decoded. *)
let zlib_work w =
  let body, data = deflate_work (w - 2) in
  ( "\x78\x01" ^ body
    ^ be 4
        (Int32.to_int (Lz.adler32 1l (Lz_support.of_string data))
        land 0xffff_ffff),
    String.length data )

(* A gzip member (RFC 1952) whose header, 10 bytes, and blocks before the last
   take and write [w] bytes, with its length decoded. *)
let gzip_header = "\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"

let gzip_work w =
  let body, data = deflate_work (w - 10) in
  let n = String.length data in
  (gzip_header ^ body ^ le 4 (Lz.Crc32.string data) ^ le 4 n, n)

(* Zstandard (RFC 8878, 3.1.1): a header with a 128 KiB window and no content
   size or checksum, 6 bytes, then blocks. *)
let windowed = "\x28\xB5\x2F\xFD\x00" ^ byte (7 lsl 3)
let rle ~last n = le 3 ((n lsl 3) lor (1 lsl 1) lor if last then 1 else 0) ^ "z"

(* A frame whose bytes before its last block's header, 10 of header and RLE
   block, and output, [w - 10] bytes, make [w]. *)
let zstd_work w = (windowed ^ rle ~last:false (w - 10) ^ rle ~last:true 1, w - 9)

(* LZ4 (lz4_Block_format.md): a sequence of one literal and a match of [len] (4
   to 18) at offset 1, then [n] last literals. Its input and output make [6 +
   len + 2n] and the length bytes of [n]. *)
let lz4_block ~len n =
  let ext k =
    if k < 15 then ""
    else String.make ((k - 15) / 255) '\xff' ^ byte ((k - 15) mod 255)
  in
  let token lit ml = byte ((min lit 15 lsl 4) lor ml) in
  let s =
    token 1 (len - 4) ^ "a" ^ le 2 1 ^ token n 0 ^ ext n ^ String.make n 'b'
  in
  (s, 1 + len + n)

(* A block whose input and output make [w], about half of it last literals,
   copied in one piece: under 32 KiB for the rows at the threshold, past it for
   the row of 128 KiB. *)
let lz4_work w =
  let rec find n =
    let s, out = lz4_block ~len:4 n in
    let len = w - String.length s - out + 4 in
    if len >= 4 && len <= 18 then lz4_block ~len n else find (n - 1)
  in
  find (w / 2)

(* Snappy (format_description.txt): the preamble, a literal 'a', a copy of [len]
   (4 to 11) at offset 1, then a literal of [n] bytes, above 60, with its length
   less one in the [k] bytes after its tag. *)
let snappy_block ~len n =
  let out = 1 + len + n in
  let rec varint v =
    if v < 0x80 then byte v else byte (v land 0x7f lor 0x80) ^ varint (v lsr 7)
  in
  let k = if n - 1 < 0x100 then 1 else if n - 1 < 0x10000 then 2 else 3 in
  let s =
    varint out ^ "\x00a"
    ^ byte (((len - 4) lsl 2) lor 1)
    ^ "\x01"
    ^ byte ((59 + k) lsl 2)
    ^ le k (n - 1)
    ^ String.make n 'b'
  in
  (s, out)

let snappy_work w =
  let rec find n =
    let s, out = snappy_block ~len:4 n in
    let len = w - String.length s - out + 4 in
    if len >= 4 && len <= 11 then snappy_block ~len n else find (n - 1)
  in
  find (w / 2)

(* An LZ4 frame (lz4_Frame_format.md) of independent blocks of at most 64 KiB,
   with no checksum or content size: 7 bytes of header. *)
let lz4_frame blocks =
  let desc = "\x60\x40" in
  let hc =
    Int32.to_int
      (Int32.shift_right_logical (Lz.xxh32 0l (Lz_support.of_string desc)) 8)
  in
  "\x04\x22\x4D\x18" ^ desc
  ^ byte (hc land 0xff)
  ^ String.concat "" blocks ^ le 4 0

let lz4_stored s = le 4 (String.length s lor 0x8000_0000) ^ s

(* A compressed block of five literals: 4 + 6 bytes of input, 5 of output. *)
let lz4_five = le 4 6 ^ "\x50xxxxx"

(* A frame whose blocks before its last, with the header and the last block's
   size, take and write [w] bytes: a stored block of [n] bytes counts [4 + 2n],
   the five literals 15, the header 7 and the last block's size 4. *)
let lz4_frame_work w =
  let blocks, out =
    if w mod 2 = 1 then
      let n = (w - 15) / 2 in
      ([ lz4_stored (String.make n 'a') ], n)
    else
      let n = (w - 30) / 2 in
      ([ lz4_five; lz4_stored (String.make n 'a') ], 5 + n)
  in
  (lz4_frame (blocks @ [ lz4_stored "z" ]), out + 1)

(* Thresholds *)

let decode_case name t work decode =
  neighbours name t (fun w ->
      let s, n = work w in
      let src = Lz_support.of_string s and dst = Lz_support.create n in
      fun () -> ok_produced n (decode src dst))

(* An encode counts all of its input at its start: [w] bytes of input are [w] of
   work, whatever the encode then does. *)
let encode_case name t bound encode =
  neighbours name t (fun w ->
      let src = Lz_support.of_string (text w) in
      let dst = Lz_support.create (bound w) in
      fun () -> is_some (encode src dst))

(* [decode_step d s] is one step of [d] over [s] with [~last:true], which must
   take all of it and end the stream. *)
let decode_step d s =
  let src = Lz_support.of_string s in
  fun () ->
    match Lz.Decoder.step d ~last:true src ignore with
    | Ok (Done k) -> equal int ~msg:"taken" (String.length s) k
    | Ok (More _) -> fail "the step did not end the stream"
    | Error e -> failf "%a" Lz.pp_error e

(* [take_flush e w] is a step of [e] over [w] bytes of text without [~last],
   then a step with [~last:true] on no input. Their work is the [w] bytes the
   encoder compresses, whichever step counts them (lz.mli, Buffers and the
   domain lock): under 8 KiB, a deflate encoder compresses them only in the
   flush, since it compresses a byte once 8 KiB of input follow it or the step
   has [~last:true], and a Zstandard encoder counts them only in the flush,
   since it counts held input once that passes 128 KiB or the step has
   [~last:true]. *)
let take_flush e w =
  let src = Lz_support.of_string (text w) in
  fun () ->
    Lz.Encoder.step e ~last:false src ignore;
    Lz.Encoder.step e ~last:true (Lz_support.create 0) ignore

(* The releases made since the run before, at each run of a step after its
   first. A Zstandard encoder keeps the first run's input, so that run
   compresses and releases nothing; 1 MiB is several runs of each encoder, and
   each run after it compresses more than the threshold. *)
let encoder_runs =
  cases "an encoder step releases the lock for each of its runs" ~id:fst
    [
      ("deflate", fun () -> Lz.Deflate.encoder ~level:1 ());
      ("Zstandard", fun () -> Lz.Zstd.encoder ~level:1 ());
    ]
    (fun (_, encoder) ->
      let e = encoder () and src = Lz_support.of_string (text mib) in
      let seen = ref [] in
      Lz.Encoder.step e ~last:true src (fun _ ->
          seen := Lz.releases () :: !seen);
      let runs = List.rev !seen in
      at_least int ~msg:"runs" ~than:3 (List.length runs);
      List.iteri
        (fun i n -> equal int ~msg:(Printf.sprintf "run %d" (i + 2)) 1 n)
        (List.map2 ( - ) (List.tl runs) (List.rev (List.tl (List.rev runs)))))

(* An LZW or LZF decode of [n] bytes of text, and the releases it made. *)
let lzw_text n =
  let src = Lz_support.of_string (Lz_support.lzw (text n)) in
  let dst = Lz_support.create n in
  count (fun () -> ok_produced n (Lz.Lzw.decode src dst))

let lzf_text n =
  let src = Lz_support.of_string (Lz_support.lzf (text n)) in
  let dst = Lz_support.create n in
  count (fun () -> ok_produced n (Lz.Lzf.decode src dst))

let thresholds =
  [
    decode_case "a deflate decode releases once its work reaches 8 KiB"
      deflate_decode
      (fun w ->
        let s, d = deflate_work w in
        (s, String.length d))
      Lz.Deflate.decode;
    decode_case "a zlib decode releases once its work reaches 8 KiB"
      deflate_decode zlib_work Lz.Zlib.decode;
    decode_case "a gzip decode releases once its work reaches 8 KiB"
      deflate_decode gzip_work Lz.Gzip.decode;
    decode_case "a Zstandard decode releases once its work reaches 8 KiB"
      zstd_decode zstd_work Lz.Zstd.decode;
    decode_case "an LZ4 frame decode releases once its work reaches 16 KiB"
      lz4_decode lz4_frame_work Lz.Lz4.Frame.decode;
    encode_case "a deflate encode releases once its input reaches 4 KiB"
      deflate_encode Lz.Deflate.bound
      (Lz.Deflate.encode ~level:6);
    encode_case "a zlib encode releases once its input reaches 4 KiB"
      deflate_encode Lz.Zlib.bound (Lz.Zlib.encode ~level:9);
    encode_case "a gzip encode releases once its input reaches 4 KiB"
      deflate_encode Lz.Gzip.bound (Lz.Gzip.encode ~level:1);
    encode_case "a Zstandard encode releases once its input reaches 8 KiB"
      zstd_encode Lz.Zstd.bound (Lz.Zstd.encode ~level:3);
    encode_case "an LZ4 block encode releases once its input reaches 8 KiB"
      lz4_encode Lz.Lz4.Block.bound Lz.Lz4.Block.encode;
    encode_case "an LZ4 frame encode releases once its input reaches 8 KiB"
      lz4_encode Lz.Lz4.Frame.bound Lz.Lz4.Frame.encode;
    encode_case "a Snappy encode releases once its input reaches 8 KiB"
      snappy_encode Lz.Snappy.bound Lz.Snappy.encode;
    neighbours "a deflate decoder step releases once its work reaches 8 KiB"
      deflate_decode (fun w ->
        decode_step (Lz.Deflate.decoder ()) (fst (deflate_work w)));
    neighbours "a Zstandard decoder step releases once its work reaches 8 KiB"
      zstd_decode (fun w ->
        decode_step (Lz.Zstd.decoder ()) (fst (zstd_work w)));
    neighbours
      "a deflate encoder taking input, then flushing, releases once the input \
       reaches 4 KiB"
      deflate_encode (fun w -> take_flush (Lz.Deflate.encoder ~level:6 ()) w);
    neighbours
      "a Zstandard encoder taking input, then flushing, releases once the \
       input reaches 8 KiB"
      zstd_encode (fun w -> take_flush (Lz.Zstd.encoder ~level:3 ()) w);
    encoder_runs;
    (* Text of 16 KiB compresses to less than 16 KiB: its input and output are
       under the 32 KiB a decode checks after. *)
    cases "an LZW decode releases at its first check"
      ~id:(fun (n, _) -> Printf.sprintf "decoding %d bytes" n)
      [ (16 * kib, 0); (mib, 1) ]
      (fun (n, k) -> equal int ~msg:"releases" k (lzw_text n));
    cases "an LZF decode releases at its first check"
      ~id:(fun (n, _) -> Printf.sprintf "decoding %d bytes" n)
      [ (16 * kib, 0); (mib, 1) ]
      (fun (n, k) -> equal int ~msg:"releases" k (lzf_text n));
  ]

(* Short and long calls *)

(* 512 RLE blocks of 128 KiB, 2 KiB of input, decode to 64 MiB. *)
let rle_frame () =
  let blocks = 512 and size = 128 * kib in
  let body =
    String.concat "" (List.init (blocks - 1) (fun _ -> rle ~last:false size))
  in
  (windowed ^ body ^ rle ~last:true size, blocks * size)

(* Deflate's fixed Huffman codes (RFC 1951, 3.2.6): a final block of a literal
   'a' then [matches] matches of 258 bytes at distance 1, and the bytes it
   decodes to. Bits are packed from each byte's least significant bit, a Huffman
   code from its most significant. *)
let fixed_block ~matches =
  let b = Buffer.create 16 and acc = ref 0 and used = ref 0 in
  let bits v k =
    acc := !acc lor (v lsl !used);
    used := !used + k;
    while !used >= 8 do
      Buffer.add_char b (Char.chr (!acc land 0xff));
      acc := !acc lsr 8;
      used := !used - 8
    done
  in
  let code v k =
    for i = k - 1 downto 0 do
      bits ((v lsr i) land 1) 1
    done
  in
  (* BFINAL, then BTYPE 01. *)
  bits 1 1;
  bits 1 2;
  (* Literals 0 to 143 are 8-bit codes from 0x30; length 258 is symbol 285, an
     8-bit code from 0xC0 for 280; distance 1 is the 5-bit code 0; the end of
     block is the 7-bit code 0. *)
  code (0x30 + Char.code 'a') 8;
  for _ = 1 to matches do
    code (0xC0 + 285 - 280) 8;
    code 0 5
  done;
  code 0 7;
  if !used > 0 then Buffer.add_char b (Char.chr !acc);
  (Buffer.contents b, 1 + (258 * matches))

(* [tiny_steps e s] steps [e] over [s] in steps of 100 bytes without [~last],
   and is the releases they made. *)
let tiny_steps e s =
  let src = Lz_support.of_string s in
  let n = String.length s in
  let rec go at acc =
    if at = n then acc
    else
      let len = min 100 (n - at) in
      let sub = Bigarray.Array1.sub src at len in
      let (), k =
        releases (fun () -> Lz.Encoder.step e ~last:false sub ignore)
      in
      go (at + len) (acc + k)
  in
  go 0 0

(* A step of 100 bytes compresses about as many, so it holds the lock but for
   two reasons. A step that writes a block, of 5000 bytes or more, compresses
   what earlier steps left of it. A step that moves the encoder's window moves
   at least the 32 KiB a match may reach; the window holds no more than 512 KiB,
   so 1 MiB of input moves it. *)
let tiny_deflate level =
  let e = Lz.Deflate.encoder ~level () in
  let src = Lz_support.of_string (text mib) in
  let blocks = ref 0 and moves = ref 0 in
  for i = 0 to (mib / 100) - 1 do
    let wrote = ref 0 in
    let (), k, w =
      released (fun () ->
          Lz.Encoder.step e ~last:false
            (Bigarray.Array1.sub src (i * 100) 100)
            (fun run -> wrote := !wrote + Bigarray.Array1.dim run))
    in
    if !wrote > 0 then (
      incr blocks;
      equal int ~msg:"releases of a step that writes a block" 1 k)
    else if k > 0 then (
      incr moves;
      at_least int ~msg:"work of a step that writes nothing" ~than:(32 * kib) w)
  done;
  at_least int ~msg:"steps that wrote a block" ~than:1 !blocks;
  at_least int ~msg:"steps that moved the window" ~than:1 !moves

(* A level-9 Zstandard encoder holds two 4 MiB windows and two blocks of 128 KiB
   of input, 8 MiB + 256 KiB, and moves its window when a step's input does not
   fit (measured). Its input is text with 30,000 bytes of noise 2 MiB + 50,000
   bytes in, where a block ends early, so that later blocks end off the
   multiples of 128 KiB and the move can come while it holds little input. Fed
   up to 150 bytes short of its buffer, its next step of 100 bytes writes no
   block and holds the lock, and the one after writes no block and moves the
   window, its only work. *)
let zstd_held = (8 * mib) + (256 * kib)

let zstd_window_move () =
  let noise = (2 * mib) + 50_000 and noisy = 30_000 in
  let t = text (zstd_held + 50) in
  let s =
    Lz_support.of_string
      (String.sub t 0 noise
      ^ Lz_support.corpus Random noisy
      ^ String.sub t (noise + noisy) (String.length t - noise - noisy))
  in
  let e = Lz.Zstd.encoder ~level:9 () in
  let fed = zstd_held - 150 and quota = 128 * kib in
  let rec feed at =
    if at < fed then (
      let len = min quota (fed - at) in
      Lz.Encoder.step e ~last:false (Bigarray.Array1.sub s at len) ignore;
      feed (at + len))
  in
  feed 0;
  (* A step of 100 bytes at [at]: the releases it made and the work it had
     counted at the last. It writes nothing. *)
  let hundred at =
    let run = ref (-1) in
    let (), k, w =
      released (fun () ->
          Lz.Encoder.step e ~last:false (Bigarray.Array1.sub s at 100) (fun b ->
              run := Bigarray.Array1.dim b))
    in
    equal int ~msg:"the run" 0 !run;
    (k, w)
  in
  equal int ~msg:"releases of the step before the move" 0 (fst (hundred fed));
  let k, w = hundred (fed + 100) in
  equal int ~msg:"releases of the step that moves the window" 1 k;
  at_least int ~msg:"work at the release" ~than:(4 * mib) w

(* An LZ4 block whose literal or match length runs 64 KiB of 0xff, 4 times the
   decode's threshold, into 100 bytes of room: the length passes the room at its
   first byte, and the decode refuses it there, Too_long at the sequence's token
   for literals and at the offset for a match, even when the input ends inside
   the length. A call that reads a few bytes is short, so it holds the lock
   whatever the size of its input. *)
let lz4_length =
  cases
    "an LZ4 length past the destination is refused at once, holding the lock"
    ~id:fst
    [
      ("literals, cut", (0, fun ff -> "\xf0" ^ ff));
      ("literals", (0, fun ff -> "\xf0" ^ ff ^ "\x00"));
      ("a match, cut", (2, fun ff -> "\x1fa" ^ le 2 1 ^ ff));
      ("a match", (2, fun ff -> "\x1fa" ^ le 2 1 ^ ff ^ "\x00"));
    ]
    (fun (_, (at, block)) ->
      let src = Lz_support.of_string (block (String.make (64 * kib) '\xff')) in
      let dst = Lz_support.create 100 in
      let r, k = releases (fun () -> Lz.Lz4.Block.decode src dst) in
      equal
        (result Lz_support.progress Lz_support.error)
        (Error { Lz.at; why = Too_long })
        r;
      equal int ~msg:"releases" 0 k)

(* The bytes of a length are input the decode has read: 64 KiB of them, for a
   length the destination has room for, release before they end. The input is
   cut there, so the decode never writes to its destination. *)
let lz4_long_length =
  cases "an LZ4 length of 64 KiB releases as it is read" ~id:fst
    [ ("literals", "\xf0"); ("a match", "\x1fa" ^ le 2 1) ]
    (fun (_, before) ->
      let n = 64 * kib in
      let src = Lz_support.of_string (before ^ String.make n '\xff') in
      let dst = Bigarray.(Array1.create int8_unsigned c_layout (256 * n)) in
      let r, k, at = released (fun () -> Lz.Lz4.Block.decode src dst) in
      equal
        (result Lz_support.progress Lz_support.error)
        (Error { Lz.at = String.length before + n; why = Truncated })
        r;
      equal int ~msg:"releases" 1 k;
      less int ~msg:"work at the release" ~than:(lz4_decode + span + 258) at)

let short_and_long =
  [
    test
      "a Zstandard frame of 2 KiB decoding to 64 MiB releases within a block \
       of the threshold" (fun () ->
        let s, n = rle_frame () in
        less int ~msg:"input bytes" ~than:zstd_decode (String.length s);
        let src = Lz_support.of_string s and dst = Lz_support.create n in
        let r, k, at = released (fun () -> Lz.Zstd.decode src dst) in
        ok_produced n r;
        equal int ~msg:"releases" 1 k;
        less int ~msg:"work at the release" ~than:(zstd_decode + zstd_unit) at);
    test "a deflate block decoding 1 MiB releases within a span of output"
      (fun () ->
        (* One block: only the checks inside it can release. *)
        let s, n = fixed_block ~matches:4096 in
        less int ~msg:"input bytes" ~than:deflate_decode (String.length s);
        let src = Lz_support.of_string s and dst = Lz_support.create n in
        let r, k, at = released (fun () -> Lz.Deflate.decode src dst) in
        ok_produced n r;
        equal int ~msg:"releases" 1 k;
        (* The threshold, a span of output, the match it ends in, and at most
           all of the input. *)
        less int ~msg:"work at the release"
          ~than:(deflate_decode + span + 258 + String.length s)
          at);
    test "deflate of a few KiB decoding to 4 MiB releases" (fun () ->
        let raw = String.make (4 * mib) 'a' in
        let s = Lz.Deflate.encode_string ~level:9 raw in
        less int ~msg:"input bytes" ~than:deflate_decode (String.length s);
        let src = Lz_support.of_string s in
        let dst = Lz_support.create (String.length raw) in
        let r, k = releases (fun () -> Lz.Deflate.decode src dst) in
        ok_produced (String.length raw) r;
        equal int ~msg:"releases" 1 k);
    test "an LZ4 block decoding 1 MiB of text releases" (fun () ->
        let s = text mib in
        let src = Lz_support.of_string (Lz.Lz4.Block.encode_string s) in
        let dst = Lz_support.create mib in
        equal int ~msg:"releases" 1
          (count (fun () -> ok_produced mib (Lz.Lz4.Block.decode src dst))));
    test "a Snappy block decoding 1 MiB of text releases" (fun () ->
        let s = text mib in
        let src = Lz_support.of_string (Lz.Snappy.encode_string s) in
        let dst = Lz_support.create mib in
        equal int ~msg:"releases" 1
          (count (fun () -> ok_produced mib (Lz.Snappy.decode src dst))));
    lz4_length;
    lz4_long_length;
    test "a gzip decoder in 100-byte steps holds the lock" (fun () ->
        let s = text mib in
        let z = Lz_support.of_string (Lz.Gzip.encode_string s) in
        let d = Lz.Gzip.decoder () in
        let n = Bigarray.Array1.dim z in
        (* Every step takes 100 bytes and writes a few hundred: its work stays
           far under the threshold. *)
        let most = ref 0 in
        let rec go at acc =
          let len = min 100 (n - at) in
          let last = at + len = n in
          let run = ref 0 in
          let r, k =
            releases (fun () ->
                Lz.Decoder.step d ~last (Bigarray.Array1.sub z at len) (fun b ->
                    run := Bigarray.Array1.dim b))
          in
          most := max !most (len + !run);
          match r with
          | Ok (Done _) -> acc + k
          | Ok (More t) -> go (at + t) (acc + k)
          | Error e -> failf "%a" Lz.pp_error e
        in
        let total = go 0 0 in
        less int ~msg:"the largest step's input and output"
          ~than:(deflate_decode / 2) !most;
        equal int ~msg:"releases" 0 total);
    cases
      "a deflate encoder in 100-byte steps holds the lock but to write a block \
       or move its window"
      ~id:(Printf.sprintf "level %d")
      [ 1; 6; 9 ] tiny_deflate;
    test
      "a Zstandard encoder in 100-byte steps holds the lock until a block ends"
      (fun () ->
        let e = Lz.Zstd.encoder () in
        equal int ~msg:"releases" 0 (tiny_steps e (text (128 * kib)));
        (* 128 KiB and 100 bytes kept: the step compresses a block. *)
        equal int ~msg:"the step that ends a block" 1 (tiny_steps e (text 100)));
    test "a Zstandard encoder step of 100 bytes that moves its window releases"
      zstd_window_move;
  ]

(* Units *)

(* A frame that makes no check of its own: a Zstandard frame of one block, or an
   empty or skippable frame. A call checks its work as each member after the
   first begins, so frames whose work reaches the threshold release before the
   next. *)

(* Zstandard (RFC 8878, 3.1.1): an empty frame, single segment with a one-byte
   content size of 0 and an empty last raw block, 9 bytes. Of 911 frames, the
   910 before the last make 8190 bytes, and the last one's block begins at 8196:
   the decode holds only because it checks before a block once 4 KiB has added
   up since its last check, here the member's. *)
let zstd_empty = "\x28\xB5\x2F\xFD\x20\x00" ^ le 3 1

(* A skippable frame with no data, 8 bytes, in Zstandard and LZ4. *)
let skippable = "\x50\x2A\x4D\x18" ^ le 4 0

(* A gzip member of no bytes, 20 bytes: the header, an empty final block of
   fixed codes, 2 bytes, then a CRC-32 and a length of 0. A gzip decode also
   checks before each block, 10 bytes into a member: of 410 members, the last
   one's block check counts 409 x 20 + 10 = 8190 bytes, 2 short of the
   threshold, so the row of 410 holds. *)
let gzip_empty = gzip_header ^ "\x03\x00" ^ le 8 0
let repeat n s = String.concat "" (List.init n (fun _ -> s))

(* [frames name t f decode] states that a decode of copies of [f], whose bytes
   are its work, holds the lock while the copies before the last make less than
   [t], and releases once when they make [t]. *)
let frames name t f decode =
  let z = String.length f in
  let n = (t + z - 1) / z in
  cases name
    ~id:(fun (k, _) -> string_of_int k ^ " frames")
    [ (n, 0); (n + 1, 1) ]
    (fun (k, r) ->
      let src = Lz_support.of_string (repeat k f) in
      let dst = Lz_support.create 0 in
      equal int ~msg:"releases" r
        (count (fun () -> ok_produced 0 (decode src dst))))

(* A block of LZ4 or Snappy has no block inside to check before: its decode
   checks after each 32 KiB of output and before a copy of as much. A block
   whose work passes the threshold only in its last unit holds the lock to its
   end; one longer releases once. *)
let one_block name t work decode =
  let run (s, n) =
    let src = Lz_support.of_string s and dst = Lz_support.create n in
    count (fun () -> ok_produced n (decode src dst))
  in
  cases name
    ~id:(fun (label, _, _) -> label)
    [
      ("work under the threshold", t - 1, 0);
      ("work at the threshold, in one unit", t, 0);
      ("a literal run of 64 KiB", 128 * kib, 1);
    ]
    (fun (_, w, n) -> equal int ~msg:"releases" n (run (work w)))

(* An LZ4 block whose first sequence is [n] literals and a match of 4, then 40
   last literals, with the bytes it decodes to and those of its codes before the
   literals: the fast loop copies the [n] literals, since more than 32 bytes of
   input and output follow them. *)
let lz4_literals n =
  let ext k = String.make ((k - 15) / 255) '\xff' ^ byte ((k - 15) mod 255) in
  let s =
    "\xf0" ^ ext n ^ String.make n 'a' ^ le 2 1 ^ "\xf0" ^ ext 40
    ^ String.make 40 'b'
  in
  (s, n + 4 + 40, 1 + String.length (ext n))

(* An LZ4 block of one sequence, [n] last literals, with the bytes it decodes to
   and those of its codes: the exact loop copies them, since no input follows
   them. *)
let lz4_last n =
  let ext = String.make ((n - 15) / 255) '\xff' ^ byte ((n - 15) mod 255) in
  ("\xf0" ^ ext ^ String.make n 'a', n, 1 + String.length ext)

(* lz's block of 1 MiB of zeros, whose matches past its first literal decode to
   all but its last bytes, and at most all of its input before them. Into an
   exact destination, its last match leaves fewer bytes than the fast loop's
   slack, and the exact loop copies it. *)
let lz4_zeros =
  lazy
    (let s = Lz.Lz4.Block.encode_string (String.make mib '\x00') in
     (s, mib, String.length s))

(* An LZ4 frame of one stored block of 64 KiB, and its codes: the header, 7
   bytes, and the block's size, 4. *)
let lz4_frame_stored () =
  let n = 64 * kib in
  (lz4_frame [ lz4_stored (String.make n 'a') ], n, 7 + 4)

(* A Snappy block of one literal of 64 KiB, and its codes: the preamble, 3
   bytes, then the tag and the length less one in 2 bytes. *)
let snappy_literal () =
  let n = 64 * kib in
  let s = "\x80\x80\x04" ^ byte (61 lsl 2) ^ le 2 (n - 1) ^ String.make n 'a' in
  (s, n, 3 + 1 + 2)

(* A long copy, decoded into a destination [room] bytes past its output. The
   call releases before a copy that would take its work past the threshold: the
   work it has counted then is under the threshold and the codes it read since
   its last check, at most [codes], whatever the copy's length. With room, LZ4's
   fast loop copies each sequence whole; into an exact destination, the exact
   loop copies the last ones. *)
let long_copy =
  let lz4 = (lz4_decode, Lz.Lz4.Block.decode) in
  cases "a decode releases before a long copy"
    ~id:(fun (label, _, _, _) -> label)
    [
      ("LZ4, a literal run of 64 KiB", lz4, kib, lazy (lz4_literals (64 * kib)));
      ("LZ4, a match of about 1 MiB", lz4, kib, lz4_zeros);
      ("LZ4, last literals of 64 KiB", lz4, 0, lazy (lz4_last (64 * kib)));
      ("LZ4, a match of about 1 MiB, exact", lz4, 0, lz4_zeros);
      ( "LZ4 frame, a stored block of 64 KiB",
        (lz4_decode, Lz.Lz4.Frame.decode),
        0,
        lazy (lz4_frame_stored ()) );
      ( "Snappy, a literal of 64 KiB",
        (snappy_decode, Lz.Snappy.decode),
        0,
        lazy (snappy_literal ()) );
    ]
    (fun (_, (t, decode), room, input) ->
      let s, n, codes = Lazy.force input in
      let src = Lz_support.of_string s in
      let dst = Lz_support.create (n + room) in
      let r, k, at = released (fun () -> decode src dst) in
      ok_produced n r;
      equal int ~msg:"releases" 1 k;
      less int ~msg:"work at the release" ~than:(t + codes) at)

let units =
  [
    frames "empty Zstandard frames release as their work adds up" zstd_decode
      zstd_empty Lz.Zstd.decode;
    frames "skippable Zstandard frames release as their work adds up"
      zstd_decode skippable Lz.Zstd.decode;
    frames "empty LZ4 frames release as their work adds up" lz4_decode
      (lz4_frame []) Lz.Lz4.Frame.decode;
    frames "skippable LZ4 frames release as their work adds up" lz4_decode
      skippable Lz.Lz4.Frame.decode;
    frames "empty gzip members release as their work adds up" deflate_decode
      gzip_empty Lz.Gzip.decode;
    test
      "1024 Zstandard frames of 64 KiB release once, within a block of the \
       threshold" (fun () ->
        let f = Lz.Zstd.encode_string ~level:1 (text (64 * kib)) in
        let src = Lz_support.of_string (repeat 1024 f) in
        let dst = Lz_support.create (64 * mib) in
        let r, k, at = released (fun () -> Lz.Zstd.decode src dst) in
        ok_produced (64 * mib) r;
        equal int ~msg:"releases" 1 k;
        less int ~msg:"work at the release" ~than:(zstd_decode + zstd_unit) at);
    test "a Zstandard decoder step over two frames of 64 KiB releases"
      (fun () ->
        let f = Lz.Zstd.encode_string ~level:1 (text (64 * kib)) in
        equal int ~msg:"releases" 1
          (count (decode_step (Lz.Zstd.decoder ()) (f ^ f))));
    one_block "an LZ4 block decode holds the lock to the end of its last unit"
      lz4_decode lz4_work Lz.Lz4.Block.decode;
    one_block "a Snappy decode holds the lock to the end of its last unit"
      snappy_decode snappy_work Lz.Snappy.decode;
    test "an LZW stream of ClearCodes past the threshold releases" (fun () ->
        (* 30,000 ClearCodes of 9 bits, 33,750 bytes past 32 KiB of input, write
           nothing: its input alone reaches a check. *)
        let codes = List.init 30_000 (fun _ -> (256, 9)) @ [ (257, 9) ] in
        let src = Lz_support.of_string (Lz_support.lzw_pack codes) in
        let dst = Lz_support.create 0 in
        equal int ~msg:"releases" 1
          (count (fun () -> ok_produced 0 (Lz.Lzw.decode src dst))));
    long_copy;
  ]

(* CRC-32 *)

let crc32 =
  [
    neighbours "bigbytes releases on 1 MiB or more" checksum (fun w ->
        let b = Lz_support.create w in
        fun () -> ignore (Lz.Crc32.bigbytes b));
    test "string holds the lock" (fun () ->
        let s = String.make (2 * checksum) 'x' in
        equal int ~msg:"releases" 0
          (count (fun () -> ignore (Lz.Crc32.string s))));
  ]

let () =
  exit
    (run "Lock"
       [
         group "the domain lock" (thresholds @ short_and_long @ units);
         group "Crc32" crc32;
       ])
