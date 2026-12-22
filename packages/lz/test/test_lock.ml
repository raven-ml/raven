(* The domain lock, as lz.mli's "Buffers and the domain lock" and [Crc32] state
   it: a call whose work is under [low] holds the lock, and no call does [high]
   of work before it releases it. [Lz.releases] counts the calling thread's
   releases, and [Lz.released_at] is the work a call had counted at its last.
   The long inputs are those on which each format works longest between two
   places where it can stop. *)

open Windtrap

let kib = 1024
let mib = 1024 * kib
let low = 4 * kib
let high = 288 * kib

(* [Crc32.bigbytes] releases on 1 MiB or more. *)
let checksum = mib

(* [releases f] is [f ()] and the times it released the lock. *)
let releases f =
  let before = Lz.releases () in
  let r = f () in
  (r, Lz.releases () - before)

let count f = snd (releases f)

(* Bytes *)

let byte v = String.make 1 (Char.chr v)
let le n v = String.init n (fun i -> Char.chr ((v lsr (8 * i)) land 0xff))
let text n = Lz_support.corpus Text n
let random n = Lz_support.corpus Random n
let repeat n s = String.concat "" (List.init n (fun _ -> s))

(* Copies of [s] that hold [high] bytes. *)
let copies s = repeat ((high / String.length s) + 1) s

(* Decodes *)

(* Deflate (RFC 1951, 3.2.4): a stored block, its header byte then LEN and NLEN,
   5 bytes before its data. *)
let stored ~final s =
  let n = String.length s in
  byte (if final then 1 else 0) ^ le 2 n ^ le 2 (n lxor 0xffff) ^ s

(* Zstandard (RFC 8878, 3.1.1): a header with a 128 KiB window and no content
   size or checksum, 6 bytes, then blocks. *)
let windowed = "\x28\xB5\x2F\xFD\x00" ^ byte (7 lsl 3)
let header ~last typ n = le 3 ((n lsl 3) lor (typ lsl 1) lor Bool.to_int last)
let raw ~last s = header ~last 0 (String.length s) ^ s
let rle ~last n = header ~last 1 n ^ "z"

(* 512 RLE blocks of 128 KiB, 2 KiB of input, decode to 64 MiB. *)
let rle_frame () =
  let blocks = 512 and size = 128 * kib in
  let body =
    String.concat "" (List.init (blocks - 1) (fun _ -> rle ~last:false size))
  in
  windowed ^ body ^ rle ~last:true size

(* Deflate's fixed Huffman codes (RFC 1951, 3.2.6): a final block of a literal
   'a' then [matches] matches of 258 bytes at distance 1. Bits are packed from
   each byte's least significant bit, a Huffman code from its most
   significant. *)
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
  Buffer.contents b

(* A gzip member (RFC 1952) of no bytes, whose name is [name]. *)
let gzip_named name =
  "\x1f\x8b\x08\x08\x00\x00\x00\x00\x00\xff" ^ name ^ "\x00\x03\x00" ^ le 8 0

(* Zstandard's empty frame, single segment with a one-byte content size of 0 and
   an empty last raw block, and a skippable frame with no data, in Zstandard and
   LZ4. *)
let zstd_empty = "\x28\xB5\x2F\xFD\x20\x00" ^ raw ~last:true ""
let skippable = "\x50\x2A\x4D\x18" ^ le 4 0

(* LZ4 (lz4_Block_format.md): sequences of [n] literals and a match of [n] at
   offset 1, then 40 last literals. *)
let lz4_sequences k n =
  let ext n = String.make ((n - 15) / 255) '\xff' ^ byte ((n - 15) mod 255) in
  repeat k ("\xff" ^ ext n ^ String.make n 'a' ^ le 2 1 ^ ext (n - 4))
  ^ "\xf0" ^ ext 40 ^ String.make 40 'b'

(* Snappy (format_description.txt): a literal of 1 byte, then [k] times [n]
   copies of 1 byte, whose offset takes 4 bytes, and a literal of [n] bytes, for
   [n] 32 KiB less one. *)
let snappy_small k =
  let rec varint v =
    if v < 0x80 then byte v else byte (v land 0x7f lor 0x80) ^ varint (v lsr 7)
  in
  let n = (32 * kib) - 1 in
  let copies = repeat n ("\x03" ^ le 4 1) in
  varint (1 + (k * 2 * n))
  ^ "\x00a"
  ^ repeat k (copies ^ byte (61 lsl 2) ^ le 2 (n - 1) ^ String.make n 'b')

(* [decodes decode room s] decodes [s] into [room] bytes, and is the call's work
   and its releases. *)
let decodes decode room s =
  let src = Lz_support.of_string s and dst = Lz_support.create room in
  match releases (fun () -> decode src dst) with
  | Ok { Lz.consumed; produced }, k -> (consumed + produced, k)
  | Error e, _ -> failf "%a" Lz.pp_error e

(* Each decode, with an encode for it. *)
let decoders =
  [
    ("deflate", Lz.Deflate.decode, fun s -> Lz.Deflate.encode_string s);
    ("zlib", Lz.Zlib.decode, fun s -> Lz.Zlib.encode_string s);
    ("gzip", Lz.Gzip.decode, fun s -> Lz.Gzip.encode_string s);
    ("Zstandard", Lz.Zstd.decode, fun s -> Lz.Zstd.encode_string s);
    ("an LZ4 block", Lz.Lz4.Block.decode, Lz.Lz4.Block.encode_string);
    ("an LZ4 frame", Lz.Lz4.Frame.decode, Lz.Lz4.Frame.encode_string);
    ("Snappy", Lz.Snappy.decode, Lz.Snappy.encode_string);
    ("LZW", Lz.Lzw.decode, fun s -> Lz_support.lzw s);
    ("LZF", Lz.Lzf.decode, Lz_support.lzf);
  ]

let name (n, _, _) = n

(* The longest text that [encode] makes a stream of whose decode is under [low]
   of work. *)
let short_text encode =
  let rec find n =
    let s = encode (text n) in
    if String.length s + n < low then (s, n) else find (n - 1)
  in
  find low

let long_decode label decode room input = (label, (decode, room, input))

let long_decodes =
  List.concat_map
    (fun (name, decode, encode) ->
      List.map
        (fun (kind, s) ->
          long_decode
            (name ^ ", " ^ kind)
            decode mib
            (lazy (encode (Lazy.force s))))
        [
          ("text", lazy (text mib));
          ("random bytes", lazy (random mib));
          ("zeros", lazy (String.make mib '\x00'));
        ])
    decoders
  @ [
      long_decode "deflate, stored blocks of 64 KiB" Lz.Deflate.decode mib
        (lazy
          (stored ~final:false (random 4000)
          ^ repeat 4 (stored ~final:false (random 65535))
          ^ stored ~final:true ""));
      long_decode "deflate, one block of matches" Lz.Deflate.decode (2 * mib)
        (lazy (fixed_block ~matches:4096));
      long_decode "gzip, a long name" Lz.Gzip.decode 0
        (lazy (gzip_named (String.make mib 'n')));
      long_decode "gzip, empty members" Lz.Gzip.decode 0
        (lazy (copies (gzip_named "")));
      long_decode "Zstandard, a small block then raw ones of 128 KiB"
        Lz.Zstd.decode mib
        (lazy
          (windowed
          ^ raw ~last:false (random 4080)
          ^ raw ~last:false (random (128 * kib))
          ^ raw ~last:true (random (128 * kib))));
      long_decode "Zstandard, 2 KiB for 64 MiB" Lz.Zstd.decode (64 * mib)
        (lazy (rle_frame ()));
      long_decode "Zstandard, frames of 64 KiB" Lz.Zstd.decode mib
        (lazy (repeat 16 (Lz.Zstd.encode_string (text (64 * kib)))));
      long_decode "Zstandard, empty frames" Lz.Zstd.decode 0
        (lazy (copies zstd_empty));
      long_decode "Zstandard, skippable frames" Lz.Zstd.decode 0
        (lazy (copies skippable));
      long_decode "an LZ4 block, runs just under 32 KiB" Lz.Lz4.Block.decode mib
        (lazy (lz4_sequences 8 ((32 * kib) - 1)));
      long_decode "LZ4, empty frames" Lz.Lz4.Frame.decode 0
        (lazy (copies (Lz.Lz4.Frame.encode_string "")));
      long_decode "LZ4, skippable frames" Lz.Lz4.Frame.decode 0
        (lazy (copies skippable));
      long_decode "Snappy, copies of 1 byte" Lz.Snappy.decode mib
        (lazy (snappy_small 4));
      (* ClearCodes, which write nothing, then EndOfInformation. *)
      long_decode "LZW, ClearCodes" Lz.Lzw.decode 0
        (lazy
          (Lz_support.lzw_pack
             (List.init high (fun _ -> (256, 9)) @ [ (257, 9) ])));
    ]

(* An LZ4 block whose literal or match length runs 64 KiB of 0xff into 100 bytes
   of room: the length passes the room at its first byte, and the decode refuses
   it there, Too_long at the sequence's token for literals and at the offset for
   a match, even when the input ends inside the length. A call that reads a few
   bytes is short, so it holds the lock whatever the size of its input. *)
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

(* The bytes of a length are input the decode has read, before the copy they
   state: [high] of them, for a length the destination has room for. The input
   is cut there, so the decode never writes to its destination. *)
let lz4_long_length =
  cases "an LZ4 decode releases inside a long length" ~id:fst
    [ ("literals", "\xf0"); ("a match", "\x1fa" ^ le 2 1) ]
    (fun (_, before) ->
      let src = Lz_support.of_string (before ^ String.make high '\xff') in
      let dst = Bigarray.(Array1.create int8_unsigned c_layout (256 * high)) in
      let r, k = releases (fun () -> Lz.Lz4.Block.decode src dst) in
      equal
        (result Lz_support.progress Lz_support.error)
        (Error { Lz.at = String.length before + high; why = Truncated })
        r;
      equal int ~msg:"releases" 1 k;
      less int ~msg:"work at the release" ~than:high (Lz.released_at ()))

let whole_decodes =
  [
    cases "a decode of less than 4 KiB of work holds the lock" ~id:name decoders
      (fun (_, decode, encode) ->
        let s, n = short_text encode in
        let work, k = decodes decode n s in
        less int ~msg:"work" ~than:low work;
        equal int ~msg:"releases" 0 k);
    cases "a decode releases before it has done 288 KiB of work" ~id:fst
      long_decodes (fun (_, (decode, room, input)) ->
        let work, k = decodes decode room (Lazy.force input) in
        at_least int ~msg:"work" ~than:high work;
        equal int ~msg:"releases" 1 k;
        less int ~msg:"work at the release" ~than:high (Lz.released_at ()));
    lz4_length;
    lz4_long_length;
  ]

(* Decoder steps *)

(* Steps [d] over [s] in cuts of [cut] bytes. A step's work is the bytes it
   takes and those of its run. *)
let decoder_steps =
  let zstd () = Lz.Zstd.decoder () and gzip () = Lz.Gzip.decoder () in
  let gzip_text = lazy (Lz.Gzip.encode_string (text mib)) in
  let zstd_text = lazy (Lz.Zstd.encode_string (text mib)) in
  let zstd_raw = lazy (Lz.Zstd.encode_string (random mib)) in
  cases "a decoder's step holds the lock under 4 KiB and releases by 288 KiB"
    ~id:(fun (n, _, _, cut) -> Printf.sprintf "%s, cuts of %d" n cut)
    [
      ("gzip text", gzip, gzip_text, 100);
      ("gzip text", gzip, gzip_text, mib);
      ("Zstandard text", zstd, zstd_text, 100);
      ("Zstandard text", zstd, zstd_text, mib);
      ("Zstandard random bytes", zstd, zstd_raw, 5000);
      ("Zstandard random bytes", zstd, zstd_raw, 2 * mib);
    ]
    (fun (_, decoder, s, cut) ->
      let src = Lz_support.of_string (Lazy.force s) in
      let n = Bigarray.Array1.dim src and d = decoder () in
      let rec go at =
        let len = min cut (n - at) and run = ref 0 in
        let r, k =
          releases (fun () ->
              Lz.Decoder.step d
                ~last:(at + len = n)
                (Bigarray.Array1.sub src at len)
                (fun b -> run := Bigarray.Array1.dim b))
        in
        let taken, ended =
          match r with
          | Ok (Done t) -> (t, true)
          | Ok (More t) -> (t, false)
          | Error e -> failf "%a" Lz.pp_error e
        in
        let work = taken + !run in
        if work < low then equal int ~msg:"releases of a short step" 0 k;
        if work >= high then at_least int ~msg:"of a long one" ~than:1 k;
        if not ended then go (at + taken)
      in
      go 0)

(* Encodes *)

let encodes =
  let whole name bound encode =
    ( name,
      fun s ->
        let n = Bigarray.Array1.dim s in
        let dst = Lz_support.create (bound n) in
        fun () -> is_some (encode s dst) )
  in
  (* A step that takes the input, then one that ends the stream: the input is
     compressed in one or the other. *)
  let steps name encoder =
    ( name,
      fun s ->
        let e = encoder () in
        fun () ->
          Lz.Encoder.step e ~last:false s ignore;
          Lz.Encoder.step e ~last:true (Lz_support.create 0) ignore )
  in
  let at name levels f =
    List.map (fun l -> f (Printf.sprintf "%s, level %d" name l) l) levels
  in
  List.concat
    [
      at "deflate" [ 1; 6; 9 ] (fun n level ->
          whole n Lz.Deflate.bound (Lz.Deflate.encode ~level));
      at "zlib" [ 6 ] (fun n level ->
          whole n Lz.Zlib.bound (Lz.Zlib.encode ~level));
      at "gzip" [ 6 ] (fun n level ->
          whole n Lz.Gzip.bound (Lz.Gzip.encode ~level));
      at "Zstandard" [ 1; 3; 12 ] (fun n level ->
          whole n Lz.Zstd.bound (Lz.Zstd.encode ~level));
      [
        whole "an LZ4 block" Lz.Lz4.Block.bound Lz.Lz4.Block.encode;
        whole "an LZ4 frame" Lz.Lz4.Frame.bound Lz.Lz4.Frame.encode;
        whole "Snappy" Lz.Snappy.bound Lz.Snappy.encode;
      ];
      at "a deflate encoder" [ 1; 6 ] (fun n level ->
          steps n (fun () -> Lz.Deflate.encoder ~level ()));
      at "a Zstandard encoder" [ 1; 3 ] (fun n level ->
          steps n (fun () -> Lz.Zstd.encoder ~level ()));
    ]

let encodes =
  [
    cases "an encode of less than 4 KiB holds the lock" ~id:fst encodes
      (fun (_, call) ->
        equal int ~msg:"releases" 0
          (count (call (Lz_support.of_string (text (low - 1))))));
    cases "an encode of 288 KiB releases" ~id:fst encodes (fun (_, call) ->
        at_least int ~msg:"releases" ~than:1
          (count (call (Lz_support.of_string (text high)))));
  ]

(* Encoder steps *)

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
    let (), k =
      releases (fun () ->
          Lz.Encoder.step e ~last:false
            (Bigarray.Array1.sub src (i * 100) 100)
            (fun run -> wrote := !wrote + Bigarray.Array1.dim run))
    in
    if !wrote > 0 then (
      incr blocks;
      equal int ~msg:"releases of a step that writes a block" 1 k)
    else if k > 0 then (
      incr moves;
      at_least int ~msg:"work of a step that writes nothing" ~than:(32 * kib)
        (Lz.released_at ()))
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
  (* A step of 100 bytes at [at], which writes nothing: the releases it made. *)
  let hundred at =
    let run = ref (-1) in
    let (), k =
      releases (fun () ->
          Lz.Encoder.step e ~last:false (Bigarray.Array1.sub s at 100) (fun b ->
              run := Bigarray.Array1.dim b))
    in
    equal int ~msg:"the run" 0 !run;
    k
  in
  equal int ~msg:"releases of the step before the move" 0 (hundred fed);
  let k = hundred (fed + 100) in
  equal int ~msg:"releases of the step that moves the window" 1 k;
  at_least int ~msg:"work at the release" ~than:(4 * mib) (Lz.released_at ())

let encoder_steps =
  [
    encoder_runs;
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

(* CRC-32 *)

let crc32 =
  [
    cases "bigbytes releases on 1 MiB or more"
      ~id:(fun (n, k) -> Printf.sprintf "%d bytes, %d releases" n k)
      [ (checksum - 1, 0); (checksum, 1) ]
      (fun (n, k) ->
        let b = Lz_support.create n in
        equal int ~msg:"releases" k
          (count (fun () -> ignore (Lz.Crc32.bigbytes b))));
    test "string holds the lock" (fun () ->
        let s = String.make (2 * checksum) 'x' in
        equal int ~msg:"releases" 0
          (count (fun () -> ignore (Lz.Crc32.string s))));
  ]

let () =
  exit
    (run "Lock"
       [
         group "decodes" (whole_decodes @ [ decoder_steps ]);
         group "encodes" (encodes @ encoder_steps);
         group "Crc32" crc32;
       ])
