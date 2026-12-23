(** Bytesrw filters that decompress and compress streams with {!Lz}.

    A {e reader filter} takes a reader [r] and returns a reader of [r]'s bytes
    transformed, and a {e writer filter} takes a writer [w] and returns a writer
    that transforms the bytes written on it and writes the result on [w]. A
    {e decompressing} filter turns a stream ({!Lz}) into its decoded bytes, and
    a {e compressing} filter turns bytes into a stream.

    A filter is made from a format's [decoder] or [encoder]
    ({!Lz.section-formats}), whose optional arguments may be left out or given:
    {[
    let gunzip = Lz_bytesrw.decompress_reads Lz.Gzip.decoder
    let zstd9 = Lz_bytesrw.compress_writes (Lz.Zstd.encoder ~level:9)
    ]}

    This reads the decoded bytes of a [.jsonl.zst] shard, as a reader that a
    JSON parser takes. The filter decodes each frame as the parser reads, so it
    holds at most a window and a run of the decoded bytes at a time.
    {[
    let lines ic =
      let r = Bytesrw.Bytes.Reader.of_in_channel ic in
      Lz_bytesrw.decompress_reads Lz.Zstd.decoder r
    ]}

    A filter steps its decoder or encoder over the slices it gets, and copies at
    most 64 KiB of a slice at a time into a bigarray, its {e staged input}, for
    the step. However long the stream and its slices, it holds the decoder or
    encoder, the staged input and a copy of one step's output. A filter bounds
    no stream's decoded bytes, so a program that reads a stream it does not
    trust must count the bytes the filter delivers, and stop once they pass its
    limit.

    A filter follows bytesrw's conventions ([Bytesrw.Bytes.Reader.filter],
    [Bytesrw.Bytes.Writer.filter]):
    - The filtering reader's or writer's position, the count of bytes read from
      or written on it ([Bytesrw.Bytes.Reader.pos]), starts at [pos] (default
      0).
    - A filtering reader returns slices of at most its [slice_length], the hint
      on its slices' length ([Bytesrw.Bytes.Reader.slice_length]), which
      defaults to [r]'s.
    - A filtering writer's [slice_length] hint defaults to [w]'s, and it writes
      slices of at most [w]'s slice length on [w]. It writes
      [Bytesrw.Bytes.Slice.eod], the slice that ends the data, on [w] after the
      stream's end if and only if [~eod:true]. *)

(** {1:errors Errors}

    A decompressing filter's read or write raises [Bytesrw.Bytes.Stream.Error]
    with [Error e] when its decoder's step returns [Error e] ({!Lz.Decoder}).
    The error's position is that of [e]'s byte in the compressed stream, counted
    in [r]'s positions for a reader and in the filtering writer's for a writer.
    The message prints [e] with {!Lz.pp_error}. The filter delivers the decoded
    bytes of every step before the failing one, and none of that step's.

    An exception raised while the filter steps its decoder or encoder, such as
    one from a write on [w] or [Out_of_memory], propagates. After it, or after
    an error, every later read of the filter raises it again, and so does every
    later write up to that of [eod]. An exception from reading [r] propagates
    too, and the filter's next read reads [r] again. Compressing filters raise
    no [Error]. *)

type Bytesrw.Bytes.Stream.error +=
  | Error of Lz.error
      (** [Error e] is the error [e] that a decompressing filter refused its
          stream with. *)

(** {1:filters Filters}

    Each application of a filter to a reader or a writer calls the function it
    is made from, which must return a new decoder or encoder at each call. It
    raises what that raises, [Invalid_argument] on a [level] or [window] outside
    its range. *)

val decompress_reads : (unit -> Lz.Decoder.t) -> Bytesrw.Bytes.Reader.filter
(** [decompress_reads decoder r] is a reader of the bytes that [decoder ()]
    decodes from [r].

    With a gzip or Zstandard decoder it decodes every member up to [r]'s end.
    With a deflate or zlib decoder it decodes one stream. It reads a slice of
    [r] only once its decoder has taken all of the last one, so before its
    [eod], [r] is at most one slice past the last byte the decoder took. Once it
    has returned [eod], [r]'s next read begins at the first byte after the
    stream, with the rest of the last slice the filter read when any is left. *)

val decompress_writes : (unit -> Lz.Decoder.t) -> Bytesrw.Bytes.Writer.filter
(** [decompress_writes decoder ~eod w] is a writer that decodes the bytes
    written on it with [decoder ()], up to [eod], and writes the decoded bytes
    on [w].

    It steps its decoder over each slice as it is written, so the write of the
    bytes in which the decoder finds an error raises, and a stream cut short
    raises [Truncated] at the write of [eod]. A writer cannot hand back bytes
    written after a deflate or zlib stream, so they raise an [Error] too: they
    are [Malformed] at their first byte, with the message
    ["bytes after the stream"], the filter's own and outside the format's set
    ({!Lz.type-why}). *)

val compress_reads : (unit -> Lz.Encoder.t) -> Bytesrw.Bytes.Reader.filter
(** [compress_reads encoder r] is a reader of one stream that holds every byte
    of [r], ended at [r]'s end. Its bytes are those that [encoder ()] writes for
    the same input, whatever the slices. *)

val compress_writes : (unit -> Lz.Encoder.t) -> Bytesrw.Bytes.Writer.filter
(** [compress_writes encoder ~eod w] is a writer that writes on [w] one stream
    that holds every byte written on it, ended at the [eod] written. Its bytes
    are those that [encoder ()] writes for the same input, whatever the slices.

    An encoder keeps input ({!Lz.Encoder}), so a write may write nothing on [w],
    and a later one many slices. *)
