open Bigarray
open Bytesrw

type Bytes.Stream.error += Error of Lz.error

let message = function
  | Error e -> Format.asprintf "%a" Lz.pp_error e
  | _ -> assert false (* Only [case] makes the errors of a format_error. *)

let format_error format =
  Bytes.Stream.make_format_error ~format ~case:(fun e -> Error e) ~message

(* Staging

   The codecs read bigarrays and bytesrw's slices are bytes: a slice's bytes are
   copied by memcpy into a staging bigarray, at most its length at a time, so
   that a long slice costs no more memory than a short one. *)

external stage : bytes -> int -> Lz.bigbytes -> int -> unit = "lz_bytesrw_stage"
[@@noalloc]

external unstage : Lz.bigbytes -> int -> bytes -> int -> int -> unit
  = "lz_bytesrw_unstage"
[@@noalloc]

let empty = Array1.create int8_unsigned c_layout 0

(* The input of a step: the slice's bytes from [next] to [stop] are not yet
   staged, and the staging bigarray's bytes from [pos] to [len] are staged and
   not yet taken. [taken] counts the bytes the codec took since it was made. *)
type input = {
  stage : Lz.bigbytes;
  mutable pos : int;
  mutable len : int;
  mutable bytes : bytes;
  mutable next : int;
  mutable stop : int;
  mutable taken : int;
}

let input () =
  {
    stage = Array1.create int8_unsigned c_layout Bytes.Slice.io_buffer_size;
    pos = 0;
    len = 0;
    bytes = Bytes.empty;
    next = 0;
    stop = 0;
    taken = 0;
  }

let pending i = i.pos < i.len || i.next < i.stop

(* [feed i s] makes [s] the input once the last slice is all taken. *)
let feed i s =
  i.bytes <- Bytes.Slice.bytes s;
  i.next <- Bytes.Slice.first s;
  i.stop <- i.next + Bytes.Slice.length s

(* [chunk i] is the staged bytes not yet taken, staging the next ones when all
   are taken. *)
let chunk i =
  if i.pos = i.len then begin
    let n = min (i.stop - i.next) (Array1.dim i.stage) in
    stage i.bytes i.next i.stage n;
    i.next <- i.next + n;
    i.pos <- 0;
    i.len <- n
  end;
  Array1.sub i.stage i.pos (i.len - i.pos)

let take i k =
  i.pos <- i.pos + k;
  i.taken <- i.taken + k

(* [rest i] is the slice of the input's bytes not taken. *)
let rest i =
  let first = i.next - (i.len - i.pos) in
  Bytes.Slice.make_or_eod i.bytes ~first ~length:(i.stop - first)

type step =
  last:bool ->
  Lz.bigbytes ->
  (Lz.bigbytes -> unit) ->
  (Lz.step, Lz.error) result

(* Readers

   A read returns the next slice of the last step's output, and steps when none
   is left: on the staged input, on the next slice of [r], and with [~last:true]
   once [r] has returned its end. At [Done] the bytes the codec did not take go
   back to [r]. *)

type reading = Open | Ended | Fin | Failed of exn

let reads fmt (step : step) ?(pos = 0) ?slice_length r =
  let slice_length =
    Option.value slice_length ~default:(Bytes.Reader.slice_length r)
  in
  let base = Bytes.Reader.pos r in
  let i = input () in
  let out = ref Bytes.empty and out_pos = ref 0 and out_len = ref 0 in
  let state = ref Open in
  let lend run =
    let n = Array1.dim run in
    if !out_pos = !out_len then begin
      out_pos := 0;
      out_len := 0
    end;
    if !out_len + n > Bytes.length !out then
      out := Bytes.extend !out 0 (!out_len + n - Bytes.length !out);
    unstage run 0 !out !out_len n;
    out_len := !out_len + n
  in
  let step ~last src =
    try
      match step ~last src lend with
      | Ok s -> s
      | Error e -> Bytes.Reader.error fmt r ~pos:(base + e.at) e
    with x ->
      state := Failed x;
      raise x
  in
  let rec read () =
    if !out_pos < !out_len then begin
      let length = min slice_length (!out_len - !out_pos) in
      let s = Bytes.Slice.make !out ~first:!out_pos ~length in
      out_pos := !out_pos + length;
      s
    end
    else
      match !state with
      | Fin -> Bytes.Slice.eod
      | Failed x -> raise x
      | Open when pending i -> advance (step ~last:false (chunk i))
      | Ended -> advance (step ~last:true empty)
      | Open ->
          let s = Bytes.Reader.read r in
          if Bytes.Slice.is_eod s then state := Ended else feed i s;
          read ()
  and advance = function
    | Lz.More k ->
        take i k;
        read ()
    | Done k ->
        take i k;
        Bytes.Reader.push_back r (rest i);
        state := Fin;
        read ()
  in
  Bytes.Reader.make ~pos ~slice_length read

(* Writers

   A write steps until the codec has taken all of the slice, and each run is
   written on [w] as it is lent. The end of data steps with [~last:true] until
   [Done]. *)

type writing = Taking | Finished | Broken of exn

let writes fmt (step : step) ?(pos = 0) ?slice_length ~eod w =
  let most = Bytes.Writer.slice_length w in
  let slice_length = Option.value slice_length ~default:most in
  let i = input () in
  let state = ref Taking in
  let refuse wf (e : Lz.error) =
    Bytes.Writer.error fmt wf ~pos:(pos + e.at) e
  in
  (* A writer cannot hand back the bytes after a deflate or zlib stream. *)
  let refuse_rest wf =
    refuse wf { at = i.taken; why = Malformed "bytes after the stream" }
  in
  let buf = ref Bytes.empty in
  let lend run =
    let n = Array1.dim run in
    let rec out first =
      if first < n then begin
        let length = min most (n - first) in
        if length > Bytes.length !buf then buf := Bytes.create length;
        unstage run first !buf 0 length;
        Bytes.Writer.write w (Bytes.Slice.make !buf ~first:0 ~length);
        out (first + length)
      end
    in
    out 0
  in
  let step wf ~last src =
    match step ~last src lend with Ok s -> s | Error e -> refuse wf e
  in
  let rec push wf =
    if pending i then
      match step wf ~last:false (chunk i) with
      | Lz.More k ->
          take i k;
          push wf
      | Done k ->
          take i k;
          state := Finished;
          if pending i then refuse_rest wf
  in
  let write_eod () = if eod then Bytes.Writer.write_eod w in
  let rec close wf =
    match step wf ~last:true empty with
    | Lz.More _ -> close wf
    | Done _ -> write_eod ()
  in
  let write wf s =
    let at_end = Bytes.Slice.is_eod s in
    try
      match !state with
      | Broken x -> raise x
      | Taking when not at_end ->
          feed i s;
          push wf
      | Finished when not at_end -> refuse_rest wf
      | Taking -> close wf
      | Finished -> write_eod ()
    with x ->
      state := Broken x;
      raise x
  in
  Bytes.Writer.make' ~pos ~slice_length write

(* Formats *)

let decoding d : step = Lz.Decoder.step d

(* An encoder's step as a decoder's: it takes all of [src]. *)
let encoding e : step =
 fun ~last src f ->
  Lz.Encoder.step e ~last src f;
  let n = Array1.dim src in
  Ok (if last then Done n else More n)

module Zstd = struct
  let fmt = format_error "zstd"

  let decompress_reads ?window () ?pos ?slice_length r =
    reads fmt (decoding (Lz.Zstd.decoder ?window ())) ?pos ?slice_length r

  let decompress_writes ?window () ?pos ?slice_length ~eod w =
    writes fmt (decoding (Lz.Zstd.decoder ?window ())) ?pos ?slice_length ~eod w

  let compress_reads ?level () ?pos ?slice_length r =
    reads fmt (encoding (Lz.Zstd.encoder ?level ())) ?pos ?slice_length r

  let compress_writes ?level () ?pos ?slice_length ~eod w =
    writes fmt (encoding (Lz.Zstd.encoder ?level ())) ?pos ?slice_length ~eod w
end

module Gzip = struct
  let fmt = format_error "gzip"

  let decompress_reads () ?pos ?slice_length r =
    reads fmt (decoding (Lz.Gzip.decoder ())) ?pos ?slice_length r

  let decompress_writes () ?pos ?slice_length ~eod w =
    writes fmt (decoding (Lz.Gzip.decoder ())) ?pos ?slice_length ~eod w

  let compress_reads ?level () ?pos ?slice_length r =
    reads fmt (encoding (Lz.Gzip.encoder ?level ())) ?pos ?slice_length r

  let compress_writes ?level () ?pos ?slice_length ~eod w =
    writes fmt (encoding (Lz.Gzip.encoder ?level ())) ?pos ?slice_length ~eod w
end

module Zlib = struct
  let fmt = format_error "zlib"

  let decompress_reads () ?pos ?slice_length r =
    reads fmt (decoding (Lz.Zlib.decoder ())) ?pos ?slice_length r

  let decompress_writes () ?pos ?slice_length ~eod w =
    writes fmt (decoding (Lz.Zlib.decoder ())) ?pos ?slice_length ~eod w

  let compress_reads ?level () ?pos ?slice_length r =
    reads fmt (encoding (Lz.Zlib.encoder ?level ())) ?pos ?slice_length r

  let compress_writes ?level () ?pos ?slice_length ~eod w =
    writes fmt (encoding (Lz.Zlib.encoder ?level ())) ?pos ?slice_length ~eod w
end

module Deflate = struct
  let fmt = format_error "deflate"

  let decompress_reads () ?pos ?slice_length r =
    reads fmt (decoding (Lz.Deflate.decoder ())) ?pos ?slice_length r

  let decompress_writes () ?pos ?slice_length ~eod w =
    writes fmt (decoding (Lz.Deflate.decoder ())) ?pos ?slice_length ~eod w

  let compress_reads ?level () ?pos ?slice_length r =
    reads fmt (encoding (Lz.Deflate.encoder ?level ())) ?pos ?slice_length r

  let compress_writes ?level () ?pos ?slice_length ~eod w =
    writes fmt
      (encoding (Lz.Deflate.encoder ?level ()))
      ?pos ?slice_length ~eod w
end
