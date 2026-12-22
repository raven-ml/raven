(** Lossless compression between byte bigarrays: deflate with its zlib and
    gzip wrappers, Zstandard, LZ4, Snappy, TIFF's LZW and LZF, and
    CRC-32.

    Every buffer is a {!bigbytes}, a byte bigarray, whose bytes the
    collector never moves. A {e stream} is the bytes that encode one input,
    its {e decoded bytes}, in one format. A gzip stream holds one or more
    {e members}, and a Zstandard or LZ4 stream one or more {e frames},
    which below are members too. An LZ4, Snappy or LZF {e block} is a
    stream of its own. A {e match} encodes decoded bytes as a copy of
    earlier decoded bytes of its member, at most the {e window size} back,
    and those earlier bytes are the member's {e window}. An encoder's {e level} sets
    how long it searches for matches.

    A {e whole-buffer} call is given all of its input
    ({!section-whole}). A format's [decode src dst] decodes the stream at
    the start of [src] into the {e destination} [dst], which is also the
    decode's window. It returns [Ok] of the bytes it read and wrote, or
    [Error] of where and why it refused the input ({!section-errors}). The
    program sizes [dst], usually from a header of the container that holds
    the stream. [encode src dst] writes the stream of [src] into [dst] and
    returns its length, or [None] when it does not fit, and [bound n] is a
    destination size large enough for the stream of any [n] bytes.

    A {e decoder} ({!Decoder.t}) or an {e encoder} ({!Encoder.t}) keeps one
    stream's state across calls, for input that arrives in pieces or whose
    size is not known ({!section-steps}). Each call is a {e step}. A step
    reads its input [src] from the start, {e takes} a prefix of it, and
    applies the program's [f] to its {e run}, the bytes it produced, which
    may be empty ({!Decoder.step}, {!Encoder.step}). It returns [More k]
    when it took [k] bytes and the stream goes on, and [Done k] when the
    stream ended after [k] bytes. A step with [~last:true] says that the
    input ends with [src].

    A decoder or an encoder holds one bigarray, its {e buffer}, and lends
    the run from it. The run is valid until [f] returns. A later step
    writes over it, so [f] must copy or write out the bytes the program
    keeps. A decoder's run is part of its window, which later output
    copies from, so [f] must not write it. A write there changes later
    output, and only a checksum detects it. An encoder never reads its run
    back, and [f] may write it.

    The life cycle of a decoder or an encoder:
    + make it with its format's [decoder] or [encoder];
    + step it on the input in order, each step from the first byte the last
      one did not take;
    + give [~last:true] to the step that reaches the input's end, and to
      each step after it while it returns [More], on the bytes not yet
      taken, an empty input once all are;
    + after [Done], step it on a new stream, or drop it.

    A decoder that returns [Error] is {e dead}, and so is a decoder or an
    encoder whose step raised, from [f] or with [Out_of_memory] when it
    could not allocate. A program that abandons a stream midway makes a
    new decoder or encoder for the next.

    Unless a function's doc says otherwise:
    {ul
    {- a whole-buffer decode verifies every checksum and declared size its
       format carries before it returns [Ok], and a step before it returns
       [Done];}
    {- a size the input declares bounds nothing lz allocates, except a
       Zstandard frame's window size and content size, which size a
       decoder's buffer ({!Decoder});}
    {- an argument outside a stated range raises [Invalid_argument];}
    {- calls may run in parallel from any domains and threads, but a
       program must not run two in parallel when one writes a buffer the
       other reads or writes, and must not, from another domain or thread,
       read or write a buffer a call writes, or write one a call reads.}}

    This decodes a Zstandard page whose header states its decoded size
    [n]. A stream that decodes to more than [n] bytes is an error, and a
    [produced] below [n] means the stream held less than the header said.
    {[
      let page src n =
        let dst = Bigarray.(Array1.create int8_unsigned c_layout n) in
        match Lz.Zstd.decode src dst with
        | Ok { produced; _ } when produced = n -> Ok dst
        | Ok { produced; _ } -> Error (`Short produced)
        | Error e -> Error (`Lz e)
    ]} *)

(** {1:buffers Buffers and the domain lock}

    A thread runs OCaml code while it holds its domain's lock, the
    {e domain lock}. A call that holds it keeps the domain's other threads
    waiting. Other domains run, but every minor collection stops all
    domains, so it waits for the call to end.

    Since the collector never moves a buffer's bytes, a call releases the
    domain lock once it has done a threshold of work, and takes it back when
    it returns. A decode's work is the bytes it has read and written. An
    encode's work is its input, counted before it is compressed. A
    whole-buffer encode counts all of its input at its start. A deflate, zlib
    or gzip encoder step counts the input it compresses, which includes input
    that earlier steps took ({!Encoder}), and compresses each byte once
    8 KiB of input follow it, or with [~last:true]. A Zstandard encoder
    step counts all the input it holds that no block has compressed yet, once
    that passes 128 KiB or the step has [~last:true], so input it keeps counts
    again in the step that compresses it. It also counts the bytes of its
    window it moves to make room for new input, over 4 MiB at levels 9 to 12.
    The threshold is 8 KiB, except 4 KiB when deflate, zlib or gzip encodes
    and 16 KiB when LZ4 or Snappy decodes. An LZW or LZF decode releases the
    lock at its first check. So a short call holds the lock whatever the size
    of its input and destination, and a long one releases it whatever the size
    of its input: a decode of a few KiB that writes megabytes releases it, and
    a step on a few bytes that writes a few hundred holds it, unless it moves
    a Zstandard window. While the lock is released, another thread of the
    domain may take it, and the call then waits on return until that thread
    yields it.

    A call checks its work between the units it works in: a format's blocks
    and members, each 32 KiB of a decode's output except a Zstandard decode's,
    and each 32 KiB of an LZW or LZF decode's input and output. A Zstandard
    decode checks before a block only once 4 KiB of work has added up since
    its last check, so that small blocks in a row are one unit. An LZ4 or
    Snappy decode also checks before it copies 32 KiB or more, and releases
    the lock before the copy when the copy would bring its work to the
    threshold. A call may thus go on for one unit past its threshold before it
    releases the lock, and a call whose last unit takes it past the threshold
    holds the lock to its end. *)

type bigbytes =
  (int, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
(** The type for byte buffers. *)

(** {1:errors Errors}

    A decode {e refuses} an input when it returns an {!error}. The error's
    [at] is an offset into the input, for a whole-buffer decode from the
    start of [src], and for a step from the first byte the decoder took
    after it was made or last returned [Done]. It is the first byte of what
    is wrong, such as a field that breaks the format, a checksum or
    declared size that does not match, or a {e code}, a unit of a bitstream
    such as a Huffman code, whose first byte is the one holding its first
    bit. A decode reads its input in order and returns the first error it
    meets, so an error in the bytes a checksum covers comes before the
    checksum's. *)

type why =
  | Truncated
      (** The input ends inside a stream, a cut header included, or is
          empty. It is at the input's length, and more input may complete
          the stream. *)
  | Malformed of string
      (** The bytes at the offset break the format, and no bytes appended
          to the input make it valid. A checksum or declared size that does
          not match is [Malformed]. *)
  | Too_long
      (** The output would pass the destination's end. It is at the first
          byte of the code or field that asks for the output. Only a
          whole-buffer decode returns it. A code that the decode has read
          whole and that breaks the format is [Malformed], even when it
          also asks for output past the destination's end. *)
  | Unsupported of string
      (** The stream is well formed and uses a feature that lz
          {e declines}: a dictionary, a Zstandard window size above a
          decoder's bound ({!Zstd.decoder}), an LZ4 {e legacy frame},
          which is the LZ4 frame format's older form ({!Lz4.Frame}), or
          LZW codes in the opposite bit order ({!Lzw}). It is at the field
          that names the feature. *)
(** The type for the reasons a decode refuses an input. A message comes
    from a fixed set per format: the zlib library's messages and
    ["preset dictionary"] for deflate, zlib and gzip; for Zstandard,
    phrases that name the RFC 8878 field at fault, such as
    ["Window_Size above the decoder's limit"]; and lz's own for LZ4,
    Snappy, LZW and LZF, such as ["incorrect block checksum"]. A message is a
    constant string and holds no byte of the input. Messages are for
    printing and may change in a later version, so a program must not
    parse them. *)

type error = { at : int; why : why }
(** The type for decode errors: the offset [at] and the reason [why]. *)

val pp_error : Format.formatter -> error -> unit
(** [pp_error ppf e] prints [e] on [ppf] as its kind, offset and message,
    as in [malformed at byte 1024: invalid distance too far back]. *)

(** {1:whole Whole-buffer calls} *)

(** {2:decoding Decoding}

    [decode src dst] decodes the stream at the start of [src] into [dst]
    from its start, and allocates no memory but its result. It keeps its
    state in at most 64 KiB of the calling thread's C stack, and a call
    from a thread with less C stack left overflows it, which crashes the
    program. [dst]'s contents past the bytes it wrote, and all of them
    after an error, are unspecified.

    [decode] raises [Invalid_argument] if [src] and [dst] overlap. *)

type progress = { consumed : int; produced : int }
(** The type for whole-buffer decode results. [produced] counts the bytes
    written to [dst], and [consumed] the bytes read from [src]. A raw
    deflate, zlib or LZW stream ends at an exact byte, and [consumed]
    counts up to and including the byte that holds its last bit, so
    whatever follows the stream begins at [consumed]. Every other format
    is read to the end of [src], members one after another and an LZ4,
    Snappy or LZF block, which has no end mark, whole, and [consumed] is
    [src]'s length. *)

(** {2:encoding Encoding}

    [encode src dst] writes one stream holding all of [src] to the start of
    [dst] and returns [Some] of its length, or [None] when it does not fit,
    with [dst]'s contents unspecified. A destination of
    [bound (Bigarray.Array1.dim src)] bytes always fits, at every level and
    for the empty input. [encode_string s] is the stream of [s] as a
    string, and the empty string encodes to the format's empty stream. An
    encode allocates its tables outside the OCaml heap for the call, at
    most what an encoder of the format at the same level holds there
    ({!Encoder}), and at most 16 KiB for LZ4 and 130 KiB for Snappy. It
    raises [Out_of_memory] if it cannot.

    [encode] raises [Invalid_argument] if [src] and [dst] overlap, and
    [bound] on a negative size or one whose bound would pass [max_int]. *)

(** {1:steps Decoders and encoders}

    A decoder's step takes all of [src] unless the stream ends inside it
    or its run is {e full}. A run is full once it holds the decoder's
    {e run capacity}, the most bytes one run holds ({!Decoder}). A
    Zstandard run is also full once it holds bytes and its next block
    might pass that capacity or the end of the decoder's buffer. An
    encoder's step takes all of [src] up to the encoder's {e quota}, the
    most input one step takes, and so exactly the quota of a longer [src]
    ({!Encoder}). The next step begins at the first byte not taken.

    A decoder or encoder is {e busy} while a step on it runs, [f]
    included. A step applies [f] with the domain lock held, and [f] may
    block or release the lock, as a write to a channel does. A step on a
    busy or dead decoder or encoder, from any domain or thread, raises
    [Invalid_argument] and leaves it as it was. If [f] raises, this
    exception included, the exception propagates and the decoder or
    encoder is dead. *)

type step =
  | Done of int  (** The stream ended after this many bytes of the input. *)
  | More of int  (** This many bytes were taken and the stream goes on. *)
(** The type for step results. *)

(** Decoders.

    A decoder holds its format's tables, about 12 KiB for deflate's and 24
    KiB for Zstandard's, outside the OCaml heap from when it is made, and
    its buffer, which holds its window and its run. A deflate, zlib or
    gzip decoder allocates its buffer at its first step, before it reads a
    byte, with room for a 32 KiB window and a run capacity of 256 KiB. A
    Zstandard decoder allocates its buffer when it accepts a frame's
    header, before any output, with room for the frame's window size, or
    its declared content size when smaller ({!Zstd}), and a run capacity
    of 256 KiB. At the first frame whose header it accepts, it also
    allocates outside the OCaml heap twice the frame's Block_Maximum_Size
    ({!Zstd}), at most about 256 KiB, and again at a later frame whose
    Block_Maximum_Size is larger. It replaces its buffer when a frame
    needs a larger one. A view of a run kept after [f]
    returns keeps its buffer alive, and may read bytes a later step wrote.
    Each member begins with an empty window, and a run may hold the end of
    one member and the start of the next.

    A deflate or zlib decoder returns [Done k] once its stream ends, with
    or without [~last], and has not taken the bytes of [src] from [k] on,
    whatever they hold. A gzip or Zstandard decoder returns [Done] only on
    a step with [~last:true], with [k] the length of [src], since without
    it the decoder cannot tell the last member from one that more input
    would follow. A step of any decoder that returns [More k] with [k] the
    length of [src] has taken all of it. With [~last:true] its run was
    full ({!section-steps}) before the output ended, and the program
    steps again on an empty [src].

    With [~last:true] a stream still open is [Truncated], and a step
    returns [Truncated] only then. Every error a step returns is the one
    [decode] returns, into a large enough destination, on the input taken
    since the decoder was made or last returned [Done], at the same
    offset, except a Zstandard window size above the bound that
    {!Zstd.decoder} sets, which [decode] accepts. How much output [f]
    receives before an error depends on how the input was cut
    ({!Decoder.step}). Until a step returns [Done], the bytes [f] has
    received are unverified, since a later step may find that a checksum
    or declared size covering them does not match.

    lz bounds a decoder's memory and leaves its output unbounded. A
    program that decodes a stream it does not trust must count the bytes
    [f] receives, and stop once they pass its limit. *)
module Decoder : sig
  type t
  (** The type for decoders. *)

  val step :
    t -> last:bool -> bigbytes -> (bigbytes -> unit) -> (step, error) result
  (** [step d ~last src f] decodes a prefix of [src] and returns how much
      of [src] it took. On [Ok] it has applied [f] once to its run, every
      byte the step decoded. On [Error] it has not applied [f], and the
      bytes the step decoded are lost, those of a member it verified
      before the error included. *)
end

(** Encoders.

    An encoder's buffer is 384 KiB for deflate, zlib and gzip and about
    256 KiB for Zstandard, allocated when the encoder is made. Outside the
    OCaml heap it holds a window of its input and its match finder: for
    deflate, zlib and gzip about 0.4 MiB at level 1 and 1.1 MiB at the other
    levels, allocated at its first step. A Zstandard encoder holds 256 KiB
    of input from its first step, and at its first step that writes output a
    window and match finder for its stream: for a stream of more than
    128 KiB, from level 1 to 12, about 2.3, 3.5, 6, 7.2, 7.7, 7.7, 10, 10,
    19, 29, 29 and 49 MiB; for a stream of at most 128 KiB, sized to it, at
    most about 2.5 MiB, and 1.5 MiB for 64 KiB. The collector paces itself
    to what an encoder holds. After [Done], an encoder's next step begins a
    new stream with the same window and match finder, emptied, and allocates
    only when that stream needs larger ones. A Zstandard encoder empties and
    searches its level's whole match finder for each stream of more than
    128 KiB, and [Zstd.encode] sizes its tables to an input smaller than the
    level's window size ({!Zstd}). So a program that encodes many Zstandard
    buffers gives those smaller than the level's window size to [encode],
    and steps one encoder over each of the others with [~last:true]. The
    encoder keeps its window and match finder, 49 MiB at level 12, where
    each [encode] of such a buffer allocates its tables for the call.

    An encoder's quota is 65,536 bytes for deflate, zlib and gzip, and
    131,072 for Zstandard. A step's run always has room for the output the
    step owes.

    An encoder may keep input it has taken, at most about 300 KiB for
    deflate, zlib and gzip and 128 KiB for Zstandard, until more arrives
    or a step with [~last:true] takes all of its [src]. A step with
    [~last:true] that takes only its quota keeps input as a step without
    it does. So a run may be shorter than its input's encoding, or empty,
    and a step's work grows with its input and with the kept input it
    writes out. A step with [~last:true] that takes all of [src], an empty
    [src] included, writes the kept input and the stream's end and returns
    [Done], and only such a step returns [Done]. A fresh encoder so
    stepped on no input writes the format's empty stream.

    A step that returns [More k] has taken the first [k] bytes of [src],
    and the program must pass the rest to the next step. Nothing detects
    their loss, and a stream written without them decodes without error to
    an input that lacks them. *)
module Encoder : sig
  type t
  (** The type for encoders. *)

  val step : t -> last:bool -> bigbytes -> (bigbytes -> unit) -> step
  (** [step e ~last src f] encodes a prefix of [src] into the stream,
      applies [f] once to its run, and returns how much of [src] it
      took. *)
end

(** {1:formats Formats}

    Each format's module has the whole-buffer calls ({!section-whole}),
    LZW's and LZF's [decode] alone, and for deflate, zlib, gzip and Zstandard a
    [decoder] and an [encoder] ({!section-steps}). Its [encode],
    [encode_string] and [encoder] take a [?level] where the format has
    levels. Its preamble lists what a decode refuses, each item [Malformed]
    at the first byte of the field or code it names unless it names another
    byte or reason.

    A stream's bytes depend only on its decoded bytes, its level and, for
    Zstandard, on whether [encode] or an encoder wrote it ({!Zstd}). They
    never depend on the machine or on how the input was cut into steps,
    and a later version of lz may write different bytes. A decode's output
    is the one its format's specification defines. *)

(** Raw deflate streams (RFC 1951). Levels are 1 to 9, default 6.

    A decode refuses:
    {ul
    {- a block type of 3, at BTYPE;}
    {- a stored block whose NLEN is not the complement of its LEN, at
       NLEN;}
    {- a dynamic block declaring more than 286 literal/length or 30
       distance codes, at HLIT or HDIST;}
    {- code lengths that over-subscribe the code length, literal/length or
       distance code or leave it incomplete, at the length that proves it,
       except a literal/length or distance code that holds a single code
       of length 1, and a distance or code length code whose lengths are
       all 0;}
    {- a repeat of code lengths with no length before it or past their
       count, at the repeat;}
    {- an end-of-block symbol with no code, at the length that leaves it
       none;}
    {- a code that names no symbol, a literal/length symbol 286 or 287, or
       a distance symbol 30 or 31;}
    {- a distance before the stream's first byte, at its code.}}
    A code length code whose lengths are all 0 reads every length as 0.
    Output past [dst]'s end is [Too_long] at the literal/length code that
    asks for it, or in a stored block at the first stored byte that has no
    room. *)
module Deflate : sig
  val decode : bigbytes -> bigbytes -> (progress, error) result
  (** [decode src dst] decodes the raw deflate stream at [src]'s start
      ({!section-decoding}). *)

  val bound : int -> int
  (** [bound n] is a destination size for the stream of any [n] bytes
      ({!section-encoding}). *)

  val encode : ?level:int -> bigbytes -> bigbytes -> int option
  (** [encode ~level src dst] writes the stream of [src] to [dst]. *)

  val encode_string : ?level:int -> string -> string
  (** [encode_string ~level s] is the stream of [s]. *)

  val decoder : unit -> Decoder.t
  (** [decoder ()] is a new decoder of raw deflate streams. *)

  val encoder : ?level:int -> unit -> Encoder.t
  (** [encoder ~level ()] is a new encoder of raw deflate streams at
      [level]. *)
end

(** Zlib streams (RFC 1950): a deflate stream with a header and the
    Adler-32 of its decoded bytes. Levels as {!Deflate}'s.

    A decode refuses, besides {!Deflate}'s refusals:
    {ul
    {- a header whose check bits fail, a compression method other than 8,
       or a window size above 32 KiB, at the header's first byte;}
    {- an Adler-32 that does not match.}}
    A preset dictionary is [Unsupported] at the header's second byte. *)
module Zlib : sig
  val decode : bigbytes -> bigbytes -> (progress, error) result
  (** [decode src dst] decodes the zlib stream at [src]'s start
      ({!section-decoding}). *)

  val bound : int -> int
  (** [bound n] is a destination size for the stream of any [n] bytes
      ({!section-encoding}). *)

  val encode : ?level:int -> bigbytes -> bigbytes -> int option
  (** [encode ~level src dst] writes the stream of [src] to [dst]. *)

  val encode_string : ?level:int -> string -> string
  (** [encode_string ~level s] is the stream of [s]. *)

  val decoder : unit -> Decoder.t
  (** [decoder ()] is a new decoder of zlib streams. *)

  val encoder : ?level:int -> unit -> Encoder.t
  (** [encoder ~level ()] is a new encoder of zlib streams at [level]. *)
end

(** Gzip (RFC 1952): one or more members, each a deflate stream with a
    header, the CRC-32 of its decoded bytes and their length modulo
    2{^32}. Levels as {!Deflate}'s. The encoder writes one member whose
    header has no name, comment or extra field and a modification time
    of 0.

    A decode refuses, besides {!Deflate}'s refusals:
    {ul
    {- a member whose first two bytes, ID1 and ID2, are not 1f 8b, at
       its first byte;}
    {- a compression method, the byte CM, other than 8;}
    {- a reserved bit of the flags byte, FLG;}
    {- a header CRC (FHCRC), CRC-32 or length (ISIZE) that does not
       match.}}
    It checks ID1, ID2 and CM as each arrives, so an input that ends just
    after a wrong one is [Malformed]. A member begins where the last one
    ended, so zero padding after the last member is [Malformed] at its
    first byte, and [decode] returns that error with all of [dst]
    unspecified. Given [Bigarray.Array1.sub src 0 at], with [at] the
    error's offset, [decode] decodes the members before the padding. *)
module Gzip : sig
  val decode : bigbytes -> bigbytes -> (progress, error) result
  (** [decode src dst] decodes every member of [src]
      ({!section-decoding}). *)

  val bound : int -> int
  (** [bound n] is a destination size for the member of any [n] bytes
      ({!section-encoding}). *)

  val encode : ?level:int -> bigbytes -> bigbytes -> int option
  (** [encode ~level src dst] writes one member of [src] to [dst]. *)

  val encode_string : ?level:int -> string -> string
  (** [encode_string ~level s] is the member of [s]. *)

  val decoder : unit -> Decoder.t
  (** [decoder ()] is a new decoder of gzip streams. *)

  val encoder : ?level:int -> unit -> Encoder.t
  (** [encoder ~level ()] is a new encoder of gzip members at [level]. *)
end

(** Zstandard (RFC 8878): one or more frames, among them {e skippable
    frames}, which hold data for other programs and decode to nothing.
    A frame's header declares its window size in its Window_Descriptor
    field, and may declare its content size, the length of its decoded
    bytes, in its Frame_Content_Size field. A frame without a
    Window_Descriptor has its content size as its window size.
    Levels are 1 to 12, default 3. A level's window size is 512 KiB at
    level 1, 1 MiB at level 2, 2 MiB at levels 3 to 8 and 4 MiB at levels
    9 to 12. The encoder always writes the frame's Content_Checksum, an
    XXH64. It writes Frame_Content_Size only in a frame from [encode],
    which sizes its window and match finder to an input smaller than the
    level's window size. An encoder's frame of more than 128 KiB of input
    declares its level's window size. For an input of at least the
    level's window size, [encode]'s frame differs from an encoder's only
    in its header, and for a smaller one their blocks may differ too.
    Every frame lz writes, from [encode] or an encoder, declares a window
    size of at most 4 MiB.

    A decode refuses:
    {ul
    {- a Magic_Number of neither a frame nor a skippable frame, at the
       first byte where no frame begins;}
    {- a reserved Frame_Header_Descriptor bit, Block_Type or
       Symbol_Compression_Modes bits;}
    {- a Block_Size or Regenerated_Size above Block_Maximum_Size, the
       smaller of the window size and 128 KiB;}
    {- a literals or sequences section, Huffman tree or FSE table
       description that runs past its block;}
    {- a Regenerated_Size of 1, 2 or 5 literals in four streams, a
       Compressed_Size too small for its streams, or a Jump_Table past
       Total_Streams_Size;}
    {- a Treeless_Literals_Block or Repeat_Mode with no earlier table;}
    {- a Huffman Weight above 11, or weights that complete to no prefix
       code of at most 11 bits;}
    {- an Accuracy_Log above the format's limit, probabilities past the
       alphabet, or an RLE_Mode symbol above its code's maximum;}
    {- bytes after a Number_of_Sequences of 0;}
    {- a sequence whose offset is 0, above Window_Size or before the
       frame's start, whose Literals_Length passes the literals, or whose
       output passes Block_Maximum_Size;}
    {- a Huffman-coded or sequences bitstream whose last byte is 0, at that
       byte, or that is not read exactly to its start;}
    {- an FSE-coded Huffman weights bitstream whose last byte is 0, at that
       byte, or that ends before its two states are read or yields more
       than 255 weights, at its first byte;}
    {- a Frame_Content_Size or Content_Checksum that does not match the
       frame's decoded bytes.}}
    A field that would begin past its block's end is at the block's last
    byte, or at the block header's last byte when the block is empty. A
    frame naming a dictionary is [Unsupported] at its Dictionary_ID.
    Output a Zstandard block asks for past [dst]'s end is [Too_long] at the
    block's header. *)
module Zstd : sig
  val decode : bigbytes -> bigbytes -> (progress, error) result
  (** [decode src dst] decodes every frame of [src] ({!section-decoding}),
      whatever window size it declares, since its window is [dst]. *)

  val bound : int -> int
  (** [bound n] is a destination size for the frame of any [n] bytes
      ({!section-encoding}). *)

  val encode : ?level:int -> bigbytes -> bigbytes -> int option
  (** [encode ~level src dst] writes one frame of [src] to [dst]. *)

  val encode_string : ?level:int -> string -> string
  (** [encode_string ~level s] is the frame of [s]. *)

  val decoder : ?window:int -> unit -> Decoder.t
  (** [decoder ~window ()] is a new decoder of Zstandard streams whose
      frames' window sizes are at most [window] bytes (default 128 MiB). A
      frame whose window size passes [window] is [Unsupported] at the field
      that declares it, even when its content size is smaller. A program
      that steps Zstandard streams it does not trust sets [window].

      Raises [Invalid_argument] if [window] is below 1 KiB. *)

  val encoder : ?level:int -> unit -> Encoder.t
  (** [encoder ~level ()] is a new encoder of Zstandard frames at
      [level]. *)
end

(** LZ4 blocks and frames, with whole-buffer calls only. *)
module Lz4 : sig
  (** LZ4 blocks without a size prefix, whose decoded size the program
      stores beside the block. A block is a series of sequences, each a
      one-byte {e token}, literals and a match, and its last sequence holds
      literals only.

      A decode refuses:
      {ul
      {- a match offset of 0 or before the block's start, at the offset
         field;}
      {- last literals that break the format's end-of-block rules (fewer
         than 5, or under 12 bytes from the last match's start to the
         block's end), at their token.}}
      A block whose input ends inside a sequence, or after a match, is
      [Truncated]. Output past [dst] is [Too_long] at the token of the
      sequence whose literals ask for it, or at the offset field of the
      match that does. *)
  module Block : sig
    val decode : bigbytes -> bigbytes -> (progress, error) result
    (** [decode src dst] decodes the block at [src]'s start
        ({!section-decoding}). *)

    val bound : int -> int
    (** [bound n] is a destination size for the block of any [n] bytes
        ({!section-encoding}). *)

    val encode : bigbytes -> bigbytes -> int option
    (** [encode src dst] writes the block of [src] to [dst]. *)

    val encode_string : string -> string
    (** [encode_string s] is the block of [s]. *)
  end

  (** LZ4 frames: one or more, skippable frames among them as in
      {!Zstd}, read to the input's end. A frame's blocks are independent or
      linked, and a match in a linked block may reach back into the earlier
      blocks of its frame. The encoder writes one frame of independent
      blocks without block checksums, with the content size and the content
      checksum.

      A decode refuses:
      {ul
      {- a magic number of neither a frame, a skippable frame nor a legacy
         frame, whose magic number is 0x184C2102, at the first byte where
         no frame begins;}
      {- a version other than 01, a set reserved bit, or a Block Maximum
         Size value below 4;}
      {- a header checksum that does not match;}
      {- a block size above the declared maximum;}
      {- a block checksum, content checksum or content size that does not
         match;}
      {- a block decoding past the declared maximum, at the code that
         does;}
      {- a block ending inside a sequence or after a match, at the token
         of its last sequence;}
      {- {!Block}'s refusals, where a linked block's start is its
         frame's.}}
      A stored block, whose bytes the frame holds as they are, is [Too_long] at
      its block size field when they pass [dst]'s end and not the content size
      the header states. A frame naming a dictionary is [Unsupported] at its
      Dict_ID, and a legacy frame at its magic number. *)
  module Frame : sig
    val decode : bigbytes -> bigbytes -> (progress, error) result
    (** [decode src dst] decodes every frame of [src]
        ({!section-decoding}). *)

    val bound : int -> int
    (** [bound n] is a destination size for the frame of any [n] bytes
        ({!section-encoding}). *)

    val encode : bigbytes -> bigbytes -> int option
    (** [encode src dst] writes one frame of [src] to [dst]. *)

    val encode_string : string -> string
    (** [encode_string s] is the frame of [s]. *)
  end
end

(** Snappy blocks, whose preamble states the length of their decoded
    bytes, at most 2{^32} - 1. After the preamble come {e elements}, each a
    literal or a copy, whose first byte is its {e tag}. A decode compares
    the preamble with [dst]'s size before any output, and is [Too_long] at
    the preamble's first byte when [dst] is smaller. It compares it again
    with the output.

    A decode refuses:
    {ul
    {- a preamble longer than 5 bytes or above 2{^32} - 1;}
    {- a copy offset of 0 or before the block's start, or an element whose
       output passes the preamble's length, as does any element after the
       output has reached it, at the element's tag.}}
    A block whose input ends inside an element, or before its output
    reaches the preamble's length, is [Truncated]. *)
module Snappy : sig
  val decode : bigbytes -> bigbytes -> (progress, error) result
  (** [decode src dst] decodes the block at [src]'s start
      ({!section-decoding}). *)

  val bound : int -> int
  (** [bound n] is [32 + n + n / 6], a destination size for the block of any [n]
      bytes ({!section-encoding}).

      Raises [Invalid_argument] if [n] is above 2{^32} - 1. *)

  val encode : bigbytes -> bigbytes -> int option
  (** [encode src dst] writes the block of [src] to [dst].

      Raises [Invalid_argument] if [src] holds more than 2{^32} - 1
      bytes. *)

  val encode_string : string -> string
  (** [encode_string s] is the block of [s].

      Raises [Invalid_argument] as [encode] does. *)
end

(** TIFF's LZW streams, decoded whole. TIFF 6.0
    ({{:https://www.itu.int/itudoc/itu-t/com16/tiff-fx/docs/tiff6.pdf}
     TIFF Revision 6.0}, section 13) compresses each strip or tile of an
    image into one stream of codes of 9 to 12 bits, packed most significant
    bit first. A code below 256 is that byte, 256 is ClearCode and 257
    EndOfInformation. Each code after the first since a ClearCode adds an
    entry to a table of strings, numbered from 258: the string of the code
    before it and the first byte of its own. A code is 9 bits wide until
    the table holds entry 510, 10 bits until it holds 1022, 11 until it
    holds 2046 and 12 after, one entry before the encoder widens, as the
    section states for decoders. A stream begins with ClearCode, which
    empties the table and sets the width to 9, and ends with
    EndOfInformation.

    A decode refuses:
    {ul
    {- a first code other than ClearCode;}
    {- a code above the table's next entry, or equal to it after ClearCode;}
    {- a code that would add an entry past 4095, the table's last.}}
    A stream whose first two bytes hold ClearCode least significant bit
    first is [Unsupported] at its first byte. Output past [dst]'s end is
    [Too_long] at the code that asks for it. *)
module Lzw : sig
  val decode : bigbytes -> bigbytes -> (progress, error) result
  (** [decode src dst] decodes the LZW stream at [src]'s start
      ({!section-decoding}). *)
end

(** LZF blocks, decoded whole. LZF has no written specification, and its
    format is what liblzf's decoder reads
    ({{:http://software.schmorp.de/pkg/liblzf.html}liblzf}, [lzf_d.c]). A
    block is a series of elements, each beginning with a control byte [c],
    and has no end mark. An element whose [c] is below 32 is a literal run
    of the next [c + 1] bytes. Any other is a match of [(c lsr 5) + 2]
    bytes, plus the next byte when [c lsr 5] is 7, copied from
    [((c land 31) lsl 8 lor b) + 1] bytes back, where [b] is the byte after.
    HDF5 files store chunks in LZF through h5py's filter 32000.

    A decode refuses a match that reaches before the block's start, at its
    control byte. A block whose input ends inside an element, or is empty,
    is [Truncated]. Output past [dst]'s end is [Too_long] at the control
    byte of the element that asks for it, also when the input ends inside
    that element's literal run. *)
module Lzf : sig
  val decode : bigbytes -> bigbytes -> (progress, error) result
  (** [decode src dst] decodes the LZF block at [src]'s start
      ({!section-decoding}). *)
end

(** {1:checksums Checksums} *)

(** CRC-32 as gzip, PNG and ZIP compute it (RFC 1952, section 8), as an
    integer in \[0, 2{^32}). [~crc], in the same range, continues a running
    value: [string (a ^ b)] is [string ~crc:(string a) b]. {!Crc32.bigbytes}
    releases the domain lock on 1 MiB or more, and {!Crc32.string} holds
    it. *)
module Crc32 : sig
  val bigbytes : ?crc:int -> bigbytes -> int
  (** [bigbytes ~crc b] is the CRC-32 of [b] continued from [crc]
      (default 0). *)

  val string : ?crc:int -> ?first:int -> ?length:int -> string -> int
  (** [string ~crc ~first ~length s] is the CRC-32 of the [length] bytes of
      [s] from [first], continued from [crc]. [first] defaults to 0, [crc]
      to 0, and [length] to the bytes of [s] from [first] on.

      Raises [Invalid_argument] if [first] and [length] do not name bytes of
      [s]. *)
end

(**/**)

(* For the tests: the checksums the formats carry, called as {!Crc32}'s
   functions are. [~adler] defaults to 1 and continues a running value as
   [~crc] does; [~seed] defaults to 0 and continues nothing. *)

module Adler32 : sig
  val bigbytes : ?adler:int32 -> bigbytes -> int32
  val string : ?adler:int32 -> ?first:int -> ?length:int -> string -> int32
end

module Xxh32 : sig
  val bigbytes : ?seed:int32 -> bigbytes -> int32
  val string : ?seed:int32 -> ?first:int -> ?length:int -> string -> int32
end

module Xxh64 : sig
  val bigbytes : ?seed:int64 -> bigbytes -> int64
  val string : ?seed:int64 -> ?first:int -> ?length:int -> string -> int64
end

(* For the tests, which hold every path of a kernel to the same bits: the
   paths this host can run, each by its name and run through the same
   driver as the modules above, the generic path first and the one the
   modules above take last. A checksum path takes the running value and
   checksums all of its buffer; a Zstandard path is [Zstd.decode] or
   [Zstd.encode], a deflate path [Deflate.decode] or [Deflate.encode]. *)

module Paths : sig
  val crc32 : (string * (int32 -> bigbytes -> int32)) list
  val adler32 : (string * (int32 -> bigbytes -> int32)) list

  val zstd_decode :
    (string * (bigbytes -> bigbytes -> (progress, error) result)) list

  val zstd_encode :
    (string * (level:int -> bigbytes -> bigbytes -> int option)) list

  val deflate_decode :
    (string * (bigbytes -> bigbytes -> (progress, error) result)) list

  val deflate_encode :
    (string * (level:int -> bigbytes -> bigbytes -> int option)) list
end

(* For the tests, which hold Zstandard's bytes equal wherever its match finders
   rebase their 32-bit indices: [Zstd.encode] and [Zstd.encoder] whose indices
   start at [first], in [1, 2^32), rather than 1, and are rebased once a block
   whose index is past the window would end past [limit], in [0, 2^32), rather
   than 3 GiB. With a limit of 0, every such block rebases. *)

val zstd_encode_limit :
  first:int -> limit:int -> level:int -> bigbytes -> bigbytes -> int option

val zstd_encoder_limit : first:int -> limit:int -> level:int -> Encoder.t

(* For the tests, which hold the lock rule exact: the times the calling
   thread has released the domain lock in lz's calls, and the bytes of
   work the call had counted when it last released it. *)

val releases : unit -> int
val released_at : unit -> int

(* For the tests, which walk each allocation lz makes outside the OCaml heap in
   a call: an encode's or a step's tables, and a decoder's buffer. [allocs ()]
   is the number the calling thread has attempted. [refusing n f] is [f ()] with
   the calling thread's [n]th next attempt refused, as if the system refused it,
   [n] from 1; once [f] returns or raises, none is refused. [live ()] is the
   number of blocks lz has allocated outside the heap through an encode or a
   step and not yet freed, over every thread; a state and a decoder's buffer are
   not counted. *)

val allocs : unit -> int
val refusing : int -> (unit -> 'a) -> 'a
val live : unit -> int
