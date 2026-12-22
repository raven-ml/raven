(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Arrays to and from the bytes of files.

    A file holds one array, as npy and text files do, or several arrays under
    names, as npz, SafeTensors and GGUF files do. A name and its array are an
    {e entry}. Entries are read and written as an {!Archive.t}. A PyTorch
    checkpoint holds a Python value, whose arrays {!Pytorch.tensors} names, a
    TIFF file a chain of rasters, each with its tags ({!Tiff}), an HDF5 file a
    tree of arrays named by paths ({!Hdf5}), and an audio file the samples of a
    sound ({!Audio}). Each format is a module. A table of named columns, as CSV,
    TSV, JSON, Parquet and Arrow files hold, is read and written by talon's
    libraries ([Talon_csv], [Talon_json], [Talon_parquet], [Talon_arrow]).

    An {e image} is a [uint8] array of shape [[|h; w; c|]], first row at the
    top, with [c] 1 for grey, 2 for grey and alpha, 3 for RGB and 4 for RGBA.

    A {e decoder} reads values from a file's bytes, a buffer ({!Rig.Buffer.t})
    on any device, and an {e encoder} writes a value's file to a {e sink}
    ({!type-sink}), a function given the file's bytes. Neither names a file:
    [Nx_io_unix] joins them to the files of the system's disk, and a program
    without files decodes bytes from memory or a block device with the same
    functions.

    Every decoder takes, just before the bytes, a [~name] that starts the
    messages of its errors and of the errors of the values it returns, as a path
    does. [Nx_io_unix.load] gives it the file's path.

    A decoder, and each read of a value it returned, is [Error msg] where the
    bytes break their format ({!section-errors}). A function raises
    [Invalid_argument] where it is misused, and a read of the buffer or a call
    of the sink that fails raises from it as the buffer or the sink raised.

    {b Decoding.} A decoder returns host values ({!Nx.Host}). Where the host can
    borrow the buffer's bytes ({!Rig.Buffer.borrow}), as it maps a file's pages,
    a decoder returns each array whose elements lie in the bytes in the host's
    byte order and in C order (or Fortran order, for npy, or at any strides, for
    a PyTorch checkpoint) and {e aligned} for them ({!Nx_array.aligned}), the
    offset of their first byte into the borrowed memory ({!Rig.Buffer.offset})
    and its address both multiples of their alignment, as a value over the
    borrowed bytes, a {e mapped} value. A buffer over a bigarray may start at
    any address, so whether its arrays are mapped depends on where its bytes
    lie. {!Nx.place} shares them with a device that addresses host memory and
    copies them to any other ({!Rig.reaches}). A donation of a mapped value
    writes its result to new memory ({!Nx.donate}).

    Any other array of bytes the host borrows, such as a compressed npz entry, a
    misaligned one or an image, is read when decoded into memory of its own,
    where its donation may write its result. A compressed npz entry takes twice
    its bytes while it is decoded: its inflated bytes and their copy. The arrays
    of bytes the host cannot borrow are read into memory when decoded. An entry
    of a dtype nx lacks decodes as its bytes at [uint8], where its format's
    module says so and at the shape it states, and an entry with no elements is
    an empty array of that shape.

    An npz file and a PyTorch checkpoint are zip archives. A decoder checks each
    zip entry it reads against the CRC-32 the archive states for it, as
    {{:https://pkware.cachefly.net/webdocs/casestudies/APPNOTE.TXT}APPNOTE}
    4.1.5 requires, mapped entries included, so it reads the bytes of each such
    entry once. An entry whose stated CRC-32 is 0 is read unchecked, since
    PyTorch states 0 when told to compute none.

    {b Large files.} A small file may hold large arrays: compressed, in HDF5
    never written, or in a PyTorch checkpoint of repeated elements.
    {!Npz.nbytes}, {!Image.nbytes}, {!Tiff.nbytes} and {!Hdf5.nbytes} give their
    bytes without decoding them, so that a program can refuse a file first. An
    audio file holds {!Audio.length} times {!Audio.channels} samples, of at most
    8 bytes each, and a text file at most one element a byte. The arrays of an
    npy, SafeTensors or GGUF file take no more bytes than the file. The storages
    of a PyTorch checkpoint, which its tensors share, take at most 1032 times
    the file's bytes. A tensor may repeat its storage's elements, so a copy of
    it may take far more: its {!Nx.nbytes}.

    A read of a TIFF or HDF5 file decompresses each chunk whole, so it also
    holds a chunk and up to a second copy of it. A chunk may be larger than the
    read's result, but takes at most 2560 times the file's bytes.

    A mapped value keeps the host's borrow of its bytes while it is reachable.
    {b The bytes must not change while a mapped value over them is reachable.} A
    change may show in the value's elements. [Nx_io_unix] states what this asks
    of a file.

    {b Encoding.} An encoder takes a value of any set. The npy, npz and
    SafeTensors encoders write the elements in C order and little-endian, and
    the text encoder in C order. An encoder reads the value's own memory where
    the host addresses it, and leaves that memory unshared, so a later donation
    of the value may write its result there ({!Nx.Repr.read}).

    An encoder copies onto the host a value off the host or out of C order,
    which takes up to twice its bytes. On a big-endian host, it first swaps the
    bytes of a value whose dtype is wider than a byte into new memory, on the
    value's set. The npz and SafeTensors encoders write each entry before they
    read the next. An encoder gives its sink the file's bytes in order and never
    writes over bytes it wrote, so any sink serves it, a pipe's included.

    {b Defaults.} A decoder blocks until it has read the file's header and the
    elements of each value it returns that is not mapped. {!Tiff.samples} and
    {!Tiff.window} block until they have read their IFD's chunks, from the bytes
    {!Tiff.decode} read or the partial file {!Tiff.decode_partial} read,
    {!Hdf5.values}, {!Hdf5.window} and {!Hdf5.rows} until they have read their
    dataset's B-tree nodes and chunks, and {!Hdf5.strings} and the attribute
    readers until they have read the global heap collections their strings lie
    in, from the bytes {!Hdf5.decode} read or the partial file
    {!Hdf5.decode_partial} read, and {!Audio.samples},
    {!Audio.window} and each block of {!Audio.blocks} until they have read their
    samples. An encoder blocks until the value's set has computed it and its
    sink has taken the file's bytes. Domains may decode one buffer concurrently.

    This writes a vector as an npy file's bytes and reads it back, and
    {!Nx.unpack} checks the dtype they state:
    {[
    let x = Nx.create Nx.float32 [| 3 |] [| 1.; 2.; 3. |] in
    let bytes = Nx_io.to_string (Nx_io.Npy.encode x) in
    Nx_io.Npy.decode ~name:"x.npy" (Rig.Buffer.of_string bytes)
    |> Result.error_to_failure |> Nx.unpack Nx.float32
    ]} *)

(** {1:archives Archives} *)

(** Archives of entries.

    An archive is an immutable collection of entries with distinct, non-empty
    names, whose arrays lie on one set. A structure ({!Nx.Ptree}) enters an
    archive with {!Archive.of_value}, which names each array by a prefix, a dot
    and the array's path ({!Nx.Ptree.Path.to_string}), as ["model.blocks.0.w"].
    An empty prefix, the default, is left out with its dot, and so are the dot
    and the empty path of an array at the root.

    Under a prefix [p], a value {e owns} [p], every name that starts with [p]
    and a dot, and, for an empty [p], every name. {!Archive.to_value} reads the
    entries a value owns back into the shape and the placement of one the
    program already has, and ignores the others, so one file can store several
    values under distinct prefixes:

    {[
    let checkpoint = Nx_io.Archive.union [
      Nx_io.Archive.of_value ~prefix:"model" model params;
      Nx_io.Archive.of_value ~prefix:"opt" opt state ] in
    Nx_io_unix.save path (Nx_io.Safetensors.encode checkpoint)
    |> Result.error_to_failure;
    let params =
      Nx_io_unix.load path Nx_io.Safetensors.decode
      |> Result.error_to_failure
      |> Nx_io.Archive.to_value ~prefix:"model" model ~like:params
    ]}

    Code that reads a file another program wrote, an {e importer}, asks for each
    entry by name and dtype with {!Archive.tensor} and {!Archive.float}, and by
    shape where it knows one, and rearranges it with nx:

    {[
    let linear a ~inputs ~outputs name =
      (* The file stores the weight as [outputs; inputs]. *)
      Nx.matrix_transpose
        (Nx_io.Archive.float ~shape:[| outputs; inputs |] Nx.float32 name a)
    ]}

    An importer run by {!Archive.import} refuses a file that holds an entry it
    did not read.

    Asking for an entry reads none of its bytes, except {!Archive.float} when it
    converts. Only {!Archive.float} converts an entry's dtype. A block-quantised
    or sub-byte entry is read as [uint8] with {!Archive.tensor}. An 8-bit float
    entry is read with {!Archive.tensor} too, since its scales are other
    entries.

    An archive is input data, so a mismatch between an archive and what is asked
    of it raises [Failure], naming the entry. *)
module Archive : sig
  type 'd t
  (** The type for archives of values on the set ['d]. *)

  val of_list : (string * 'd Nx.packed) list -> 'd t
  (** [of_list entries] is the archive of [entries].

      Raises [Invalid_argument] if a name is empty or given twice. *)

  val union : 'd t list -> 'd t
  (** [union ts] is the archive of the entries of all [ts].

      Raises [Invalid_argument] if a name is in two of [ts]. *)

  val names : 'd t -> string list
  (** [names a] is the names of [a]'s entries, sorted. *)

  val find : string -> 'd t -> 'd Nx.packed option
  (** [find name a] is [a]'s entry [name], if any. *)

  val to_list : 'd t -> (string * 'd Nx.packed) list
  (** [to_list a] is [a]'s entries, each with its name, sorted by name.
      [of_list (to_list a)] holds the same entries as [a]. *)

  val tensor :
    ?shape:int array -> ('v, 's) Nx.dtype -> string -> 'd t -> ('v, 's, 'd) Nx.t
  (** [tensor ~shape dt name a] is [a]'s entry [name], as stored. Without
      [shape], the entry is read at the shape [a] stores.

      Raises [Failure] naming the entry if [a] has no entry [name], if [shape]
      is given and its shape is not [shape], or if its dtype is not [dt], as in
      ["Nx_io.Archive.tensor: h.0.w: shape [3] in the archive, [2; 3] asked
       for"]. *)

  val float :
    ?shape:int array ->
    (float, 's) Nx.dtype ->
    string ->
    'd t ->
    (float, 's, 'd) Nx.t
  (** [float ~shape dt name a] is [a]'s entry [name] at [dt]. Without [shape],
      the entry is read at the shape [a] stores. It is the entry as stored when
      its dtype is [dt], and otherwise its cast ({!Nx.cast}), which allocates
      and reads every element. It converts between float16, bfloat16, float32
      and float64. Each call that casts makes a new value, so an importer calls
      [float] once for two tied weights.

      Raises [Invalid_argument] if [dt] is not one of the four. Raises [Failure]
      naming the entry if [a] has no entry [name], if [shape] is given and its
      shape is not [shape], or if its dtype is not one of the four. *)

  val import : ?unread:(string -> bool) -> ('d t -> 'a) -> 'd t -> 'a
  (** [import ~unread f a] is [f a'], where [a'] holds [a]'s entries and
      notes each name read from it by {!find}, {!tensor}, {!float}, {!to_list},
      which reads every entry, and {!to_value} for the entries it reads.
      {!names} reads none, and neither does an encoder that writes [a']. After
      [f] returns, [import] raises if an entry of [a] was not read and [unread]
      (default: none) does not accept its name. So a file with an extra or
      misnamed layer is refused. An entry left out on purpose is named by
      [unread], or read and dropped.

      This call notes no read of [a] itself, and each call notes afresh.
      Reads of [a'] made from several domains are all noted. Within [f], an
      [import] of [a'] notes its reads in both calls. An archive made from
      [a'] by {!union} is a new archive, whose reads are not noted. Reads
      after [f] returns are not checked.

      Raises [Failure] naming the first entry in name order that was neither
      read nor accepted, and how many there are, as in
      ["Nx_io.Archive.import: dec.9.fc4.w: an entry in the archive, never
       read (1 of 3)"]. What [f] raises passes on as raised, and nothing is
      checked. *)

  val of_value : ?prefix:string -> ('s, 'd) Nx.Ptree.t -> 's -> 'd t
  (** [of_value ~prefix s x] is the archive with one entry for each array [s]
      walks in [x], fixed arrays included, named under [prefix] as the module's
      preamble states. The entries are [x]'s arrays, and nothing is copied.

      Raises [Invalid_argument] if two arrays of [x] have one name, as in
      ["Nx_io.Archive.of_value: w: two arrays have this name"], or if a name is
      empty, as that of an array at the root without a prefix. *)

  val to_value : ?prefix:string -> ('s, 'd) Nx.Ptree.t -> like:'s -> 'e t -> 's
  (** [to_value ~prefix s ~like a] is [like] with each array replaced by [a]'s
      entry of its name under [prefix], placed where [like]'s array lies
      ({!Nx.place}). [like] gives the structure, with its list lengths, option
      presences and variant cases, and each array's dtype, shape and placement.
      Its arrays' elements are not read. For values [x] and [y] with equal
      {!Nx.Ptree.val-visits}, dtypes, shapes and placements,
      [to_value ~prefix s ~like:y (of_value ~prefix s x)] is [x].

      Raises [Failure], naming the entry, before any entry is placed:
      - if an entry [like] names is missing;
      - if its shape or dtype differs;
      - if an entry [like] owns is named by none of its arrays.

      Raises [Invalid_argument] as {!of_value} does for [like]'s names. *)
end

(** {1:sinks Sinks} *)

type sink = Lz.bigbytes -> unit
(** The type for where an encoder writes a file's bytes, the function an
    {!Lz.Encoder.step} gives its output to, so an encoder writes through a
    compressor with no copy. An encoder calls its sink with the file's bytes in
    order, a slice at a time, one call at a time from the domain it runs on. A
    slice is valid only until the call returns: it may be the value's own memory
    or a buffer the encoder reuses, so a sink that keeps bytes copies them. What
    a sink raises passes from the encoder as raised. An encoder never ends what
    its sink writes to: whoever made the sink does.

    This writes an array to standard output as an npy file, in binary mode so
    that no line end is translated:
    {[
    let stdout_sink b =
      Out_channel.output_bigarray stdout b 0 (Bigarray.Array1.dim b)
    in
    Out_channel.set_binary_mode stdout true;
    Nx_io.Npy.encode x stdout_sink;
    Out_channel.flush stdout
    ]} *)

val to_string : (sink -> unit) -> string
(** [to_string encode] is the bytes [encode] writes to its sink, as a string, as
    in [to_string (Nx_io.Image.encode_png img)]. It holds them twice before it
    returns, in pieces and as the string. *)

(** {1:partial Partial files}

    A {e partial file} is what a program holds of a file it reads in pieces,
    such as a remote file read by byte ranges: the file's length, and its bytes
    at some of its offsets. The {e partial readers}, {!Tiff.decode_partial} and
    {!Hdf5.decode_partial}, and {!Tiff.samples}, {!Tiff.window}, {!Hdf5.values},
    {!Hdf5.window}, {!Hdf5.rows}, {!Hdf5.strings}, {!Hdf5.attribute} and
    {!Hdf5.Group.attribute} of the IFDs, datasets and groups these return, read
    only the bytes a partial file holds, and return the bytes it lacks as
    [Error (`Missing rs)], [rs] the {e ranges}: [(offset, length)] pairs sorted
    by offset, disjoint, merged where they touch, and never empty, the same list
    for the same bytes. Bytes that break their format are
    [Error (`Malformed msg)] ({!Partial.error}). The caller fetches the ranges,
    adds them, and calls again. No byte a partial file lacks is read as any
    value. How many bytes to fetch first, whether to merge ranges across gaps,
    and how to fetch them are the caller's.

    Two laws tie a partial file to the whole file it holds part of:
    - {e Agreement.} A partial reader on a partial file returns
      [Error (`Missing rs)], or returns exactly as on the whole file. Which it
      does never depends on a byte the partial file lacks.
    - {e Monotony.} Adding bytes never turns a result into [`Missing]: once a
      partial reader returns otherwise, a partial file that holds more of the
      same file returns the same.

    An IFD or a dataset keeps the partial file it was decoded from, and
    {b never reads bytes added after it was decoded}. After adding bytes, decode
    the new partial file again, which reads only bytes already held, and take
    the IFD or dataset at the same position, which monotony keeps. A read of one
    decoded before the bytes were added returns the same [`Missing] again.

    A partial file keeps every byte added to it. A program that reads a large
    file in many windows, such as a pass over all its rows, holds each window's
    bytes until it drops the partial file. It bounds its memory by starting
    again from {!Partial.v}, adding the ranges of the structures it kept from
    the earlier decodes, whose bytes the next decode reads again, and then those
    the next window names.

    This reads a window of the first IFD of a remote TIFF file, given
    [get at n], which returns the [n] bytes of the file from byte [at]:
    {[
    let fill p rs =
      List.fold_left (fun p (at, n) -> Nx_io.Partial.add p ~at (get at n)) p rs

    let rec read p f =
      match f p with
      | Ok x -> x
      | Error (`Missing rs) -> read (fill p rs) f
      | Error (`Malformed e) -> failwith e

    let window p ~row ~col ~rows ~cols =
      read p @@ fun p ->
      Result.bind (Nx_io.Tiff.decode_partial p) @@ fun ds ->
      Nx_io.Tiff.window (List.hd ds) ~row ~col ~rows ~cols
    ]} *)

(** Partial files. *)
module Partial : sig
  type t
  (** The type for partial files. A partial file is immutable, and may be shared
      between domains. *)

  val v : name:string -> length:int -> t
  (** [v ~name ~length] is the partial file of a file of [length] bytes that
      holds none of them. [name] starts the messages of failures reading it, as
      a path does.

      Raises [Invalid_argument] if [length] is negative. *)

  val add : t -> at:int -> string -> t
  (** [add p ~at s] is [p] holding the bytes [s] at offsets [at] to
      [at + String.length s - 1] as well. [p] is unchanged. [add] copies the
      bytes of [s] that [p] lacks, once, and shares [p]'s.

      Raises [Invalid_argument] if [at] is negative or [s] ends past [p]'s
      length, and [Failure] starting with [p]'s name and naming the offset if
      [s] differs from a byte [p] holds. The bytes are then of two versions of
      the file, and no partial file that holds both is consistent: start again
      from {!v}. *)

  type error = [ `Missing of (int * int) list | `Malformed of string ]
  (** The type for the errors of the partial readers: [`Missing rs], [rs] the
      ranges the partial file lacks of the bytes the read needs next, or
      [`Malformed msg], [msg] starting with the partial file's name, for bytes
      that break their format, as {!section-errors} states. *)
end

(** {1:numpy NumPy formats}

    An npy file holds one array, and an npz file is a zip archive of npy files,
    each named by its entry's name and [.npy]. npy stores float16, float32,
    float64, the signed and unsigned integers of 8 to 64 bits, complex64,
    complex128 and bool. An encoder writes the format's version 1.0. A decoder
    reads its versions 1.0, 2.0 and 3.0, in either byte order and either axis
    order, extents written as Python 2's longs, as [3L], and an npz entry stored
    or compressed with DEFLATE. A decoder is [Error] for any other dtype, such
    as numpy's strings or structured dtypes.

    Versions 1.0 and 2.0 are NumPy's NEP 1,
    {{:https://numpy.org/neps/nep-0001-npy-format.html}A simple file format for
     NumPy arrays}, and version 3.0 is that of
    {{:https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html}
     numpy.lib.format}. The zip container is PKWARE's
    {{:https://pkware.cachefly.net/webdocs/casestudies/APPNOTE.TXT}APPNOTE}
    without encryption or several disks. *)

(** npy files. *)
module Npy : sig
  val decode : name:string -> Rig.Buffer.t -> (Nx.host Nx.packed, string) result
  (** [decode ~name b] is the array of the npy file of bytes [b]. It is packed
      because the file states its dtype, which [Nx.unpack dt] checks
      ({!Nx.unpack}). A mapped array borrows [b]'s bytes, and no donation of it,
      or of a value {!Nx.place} gives over those bytes, writes its result there.
      Such a donation computes into fresh memory until the program copies the
      array ({!Nx.copy}). *)

  val decode_rows :
    row:int array ->
    rows:int array ->
    name:string ->
    Rig.Buffer.t ->
    (Nx.host Nx.packed, string) result
  (** [decode_rows ~row ~rows ~name b] is, for each [j] in order, the rows
      [row.(j)] to [row.(j) + rows.(j) - 1] along axis 0 of the array of the npy
      file of bytes [b], its {e window} [j], joined along axis 0: of shape [k]
      followed by the array's other extents, [k] the sum of [rows]. Its elements
      are those {!decode} gives, in memory of its own, so a donation may write
      its result there. Windows may overlap and come in any order, and a window
      of no row adds none. Row [i] alone is the window [row.(j) = i],
      [rows.(j) = 1].

      It reads the file's header, then the bytes of the windows' rows and no
      others, each window a box of one copy from [b]
      ({!Rig.Buffer.submit_copy}), never through a borrow. So from a file's
      buffer it reads only the pages that hold those bytes, whether or not the
      system holds the file in memory, and a program reads all the windows it
      has in one call. {!decode} is the faster read of rows that lie together,
      and of a file the system holds in memory that the program reads again: its
      mapped pages are read with no copy. Each call reads the header again.

      Raises [Invalid_argument] if [row] and [rows] differ in length, or, naming
      [j], if [row.(j)] or [rows.(j)] is negative or window [j] ends past the
      array's first extent, and if the windows hold more than 2{^ 53} elements,
      or rows of an array whose row holds none, having read no row. It is
      [Error] as {!section-errors} states, and for an array of no axis and for
      one in Fortran order whose row holds more than one element, as such a
      row's elements lie apart in the file. *)

  val encode : ('v, 's, 'd) Nx.t -> sink -> unit
  (** [encode x s] writes [x] to [s] as an npy file.

      Raises [Invalid_argument] if npy does not store [x]'s dtype. For [bit],
      the message names [Nx.cast Nx.bool], which stores a byte per element. *)

  val encode_concat :
    ('v, 's) Nx.dtype -> int array -> ('v, 's, 'd) Nx.t Seq.t -> sink -> unit
  (** [encode_concat dt shape blocks s] writes to [s], as an npy file, the array
      of dtype [dt] and shape [shape] that is [blocks] joined along axis 0. Each
      block's shape is some [k] followed by [shape]'s other extents, and the
      blocks' [k] sum to [shape.(0)]. It forces a block and writes it before it
      forces the next, so it holds one block at a time, and an array larger than
      memory is encoded from blocks that fit. A block may be a mapped value, so
      [encode_concat dt shape (List.to_seq shards) s] joins the files of
      [shards] into one, reading each page by page.

      Raises [Invalid_argument] if npy does not store [dt], or [shape] has no
      axis or is no array's shape (more than 32 axes, a negative extent, or
      extents other than [0] multiplying past 2{^53}), before it writes; and,
      once it has written the blocks before, if a block's shape does not fit or
      the blocks' rows pass [shape.(0)] or end short of it. What forcing
      [blocks] raises passes on as raised. *)
end

(** npz files. *)
module Npz : sig
  val decode : name:string -> Rig.Buffer.t -> (Nx.host Archive.t, string) result
  (** [decode ~name b] is the entries of the npz file of bytes [b]. Each zip
      entry whose name ends in [.npy] holds one, named by the part before
      [.npy], which must not be empty. Entries of other names are not read;
      their records must still be well-formed.

      It is [Error] as {!section-errors} states, and if a checksum does not
      match its entry, if an entry's name is [.npy] alone, or if an entry whose
      name ends in [.npy] holds no npy stream, as the [__MACOSX/._w.npy] that
      macOS's Finder writes beside [w.npy] does. *)

  val nbytes : name:string -> Rig.Buffer.t -> (int, string) result
  (** [nbytes ~name b] is the bytes of the entries {!decode} reads, as the zip
      archive states them: the bytes of its arrays and of their npy headers, so
      at least {!Nx.nbytes} of the arrays together. It inflates nothing, and
      {!decode} is [Error] for an entry of another size.

      It is [Error] as {!decode} is for the zip archive's records and the
      entries' names. *)

  val encode : 'd Archive.t -> sink -> unit
  (** [encode a s] writes [a]'s entries to [s] as an npz file. Each entry is
      compressed with DEFLATE if that shrinks its first 64 KiB, and stored
      otherwise.

      Raises [Invalid_argument] naming the entry, before it writes:
      - if its name is not UTF-8, starts with [/], holds a backslash, a NUL byte
        or an empty, [.] or [..] component, names a drive, or is longer than
        65531 bytes, a zip entry's 65535 less [.npy];
      - if npy does not store its dtype. *)
end

(** {1:safetensors SafeTensors}

    A SafeTensors file is a JSON header that names each array with its dtype,
    shape and byte range, then the arrays' bytes, as
    {{:https://github.com/huggingface/safetensors}the format's README}
    specifies. It stores bool, the signed and unsigned integers of 8 to 64 bits,
    float8_e4m3fn ([F8_E4M3]), float8_e5m2, float16, bfloat16, float32, float64
    and complex64 ([C64]). The format's other dtypes load as bytes: [F8_E8M0],
    [F8_E4M3FNUZ] and [F8_E5M2FNUZ] at the entry's shape, and [F4], [F6_E2M3]
    and [F6_E3M2], whose elements are narrower than a byte, at shape [[|n|]] for
    an entry of [n] bytes; such an entry whose elements do not fill whole bytes
    is refused. The header may hold the file's {e metadata}, string key-values
    such as a model's configuration. *)

(** SafeTensors files. *)
module Safetensors : sig
  val decode : name:string -> Rig.Buffer.t -> (Nx.host Archive.t, string) result
  (** [decode ~name b] is the entries of the SafeTensors file of bytes [b]. Each
      mapped entry borrows [b]'s bytes as {!Npy.decode}'s array does, so a
      donation of it, or of a value {!Nx.place} gives over those bytes, computes
      into fresh memory until the program copies the entry ({!Nx.copy}).

      It is [Error] as {!section-errors} states, and:
      - if the header is malformed or longer than 100 MB;
      - if it is not UTF-8, names an array or a metadata key twice or gives an
        array an empty name;
      - if the file's length differs from the one its header states, as a
        partial download's does;
      - if the entries, ordered by offset, do not each start where the one
        before ends, since the format's byte buffer "needs to be entirely
        indexed, and cannot contain holes" and "addresses in the file do not
        overlap". *)

  val decode_metadata :
    name:string -> Rig.Buffer.t -> ((string * string) list, string) result
  (** [decode_metadata ~name b] is the metadata of the SafeTensors file of bytes
      [b], its header's ["__metadata__"] key-values in the header's order: [[]]
      if the header has none. It reads the header and none of the arrays' bytes.

      It is [Error] where {!decode} is. *)

  val encode : ?metadata:(string * string) list -> 'd Archive.t -> sink -> unit
  (** [encode ~metadata a s] writes [a]'s entries to [s] as a SafeTensors file
      with the metadata [metadata] (default [[]]), first, as the format's
      reference implementation writes it, sorted by key so that an encoding is
      deterministic, and left out if empty. The entries follow in the reference
      implementation's order: by dtype, in the order U64, I64, F64, C64, F32,
      U32, I32, BF16, F16, U16, I16, F8_E4M3, F8_E5M2, I8, U8, BOOL, then by
      name.

      Raises [Invalid_argument] naming the entry if SafeTensors does not store
      its dtype, or if its name is not UTF-8 or is ["__metadata__"], the key of
      the file's metadata, and naming the key if [metadata] gives it twice or a
      key or value is not UTF-8, and if the header is longer than the 100 MB
      {!decode} reads, before it writes. *)
end

(** {1:gguf GGUF} *)

(** GGUF files.

    A GGUF file holds a model's arrays and its metadata, key-values that
    describe the architecture, the tokenizer and the file itself, as
    {{:https://github.com/ggml-org/ggml/blob/master/docs/gguf.md}GGML's
     specification} defines them. Each array is stored as one GGUF type
    ({!Gguf.type-dtype}). A {e scalar type} stores each element whole, and a
    {e block format} stores the elements of a row in blocks of a fixed number of
    elements and bytes. An array's {e logical shape} is its shape in elements,
    in row-major order ({!Gguf.tensor_info}).

    An array of a scalar type decodes at its logical shape. An array of a block
    format decodes as its bytes, at [uint8], at its logical shape with the last
    extent replaced by the size of a row in bytes. A Q8_0 block is 32 elements
    in 34 bytes, so a Q8_0 array of logical shape [[|m; 64|]] decodes at shape
    [[|m; 68|]]. *)
module Gguf : sig
  (** The type for metadata values, one case per GGUF value type. An unsigned
      64-bit value is held in [int64] by its bits. An array's elements are of
      one type. *)
  type value =
    | Uint8 of int
    | Int8 of int
    | Uint16 of int
    | Int16 of int
    | Uint32 of int
    | Int32 of int
    | Uint64 of int64
    | Int64 of int64
    | Float32 of float
    | Float64 of float
    | Bool of bool
    | String of string  (** The bytes stored, UTF-8 by the specification. *)
    | Array of value array

  (** The type for GGUF storage types. [F32], [F16], [BF16], [F64], [I8], [I16],
      [I32], [I64] and [F8_E4M3] are the scalar types, which load as float32,
      float16, bfloat16, float64, int8, int16, int32, int64 and float8_e4m3fn.
      The others are block formats. *)
  type dtype =
    | F32
    | F16
    | BF16
    | F64
    | I8
    | I16
    | I32
    | I64
    | Q4_0
    | Q4_1
    | Q5_0
    | Q5_1
    | Q8_0
    | Q8_1
    | Q2_K
    | Q3_K
    | Q4_K
    | Q5_K
    | Q6_K
    | Q8_K
    | IQ2_XXS
    | IQ2_XS
    | IQ3_XXS
    | IQ1_S
    | IQ4_NL
    | IQ3_S
    | IQ2_S
    | IQ4_XS
    | IQ1_M
    | TQ1_0
    | TQ2_0
    | MXFP4
    | NVFP4
    | Q1_0
    | Q2_0
    | F8_E4M3
    | PTQ1_0

  type tensor_info = {
    dtype : dtype;  (** The type the array is stored as. *)
    shape : int array;
        (** The array's logical shape, the reverse of the dimensions the file
            lists, whose first varies fastest. *)
  }
  (** The type for an array's description in the file. *)

  type t
  (** The type for the contents of a GGUF file. *)

  val version : t -> int
  (** [version g] is [g]'s format version, [2] or [3]. *)

  val metadata : t -> (string * value) list
  (** [metadata g] is [g]'s key-values, in file order. *)

  val tensors : t -> Nx.host Archive.t
  (** [tensors g] is the archive of [g]'s arrays. *)

  val import : ?unread:(string -> bool) -> (t -> 'a) -> t -> 'a
  (** [import ~unread f g] is [f g'], where [g'] is [g] with its arrays read
      through {!Archive.import}: after [f] returns, it raises as
      {!Archive.import} does if an array of [g] was not read from [g']'s
      {!tensors} and [unread] (default: none) does not accept its name. So an
      importer that reads each array it knows refuses a file with an array it
      does not. {!info} reads no array. *)

  val info : string -> t -> tensor_info
  (** [info name g] is the description of [g]'s array [name].

      Raises [Failure] if [g] has no array [name]. *)

  val decode : name:string -> Rig.Buffer.t -> (t, string) result
  (** [decode ~name b] is the contents of the GGUF file of bytes [b]. The file's
      {e alignment} is its [general.alignment], or 32 without one. The arrays'
      data follow the header in the order it lists them, each at the first
      multiple of the alignment at or after the end of the one before, so no two
      arrays share bytes.

      It is [Error] as {!section-errors} states, and:
      - if the file does not start with the GGUF magic, its version is not 2 or
        3, or its byte order is big-endian;
      - if its header is malformed or cut short, or names a key or an array
        twice;
      - if its [general.alignment] is not a [uint32] power of two;
      - if it gives an array an empty name, a type this function does not know,
        a row that is not a whole number of blocks, or a position other than the
        one stated above;
      - if the file ends before an array's data. *)

  val join : t list -> (t, string) result
  (** [join parts] is the contents of the file stored as [parts], in any order.

      A file may be stored as several GGUF files, its {e parts}, as llama.cpp's
      gguf-split writes them. Each part states its number, [split.no], from 0,
      and the number of parts, [split.count], 2 or more, as integers of any
      type. Part 0 holds the file's key-values and may state the number of
      arrays in all the parts, [split.tensors.count]. Each array is in one part.
      The result's {!version} and {!metadata} are part 0's as stored, and its
      arrays and their {!info} every part's, each array still read from its own
      part's bytes. The key-values of the other parts are left out.

      A [g] that states no [split.count], or one below 2, is a {e whole file},
      whatever its other keys: [join [ g ]] is [Ok g]. gguf-split states 0 in a
      file it merged from parts, and 1 in a file it split into one part.

      It is [Error msg], [msg] starting with the name a file was decoded under,
      the file at fault where one is:
      - if several files are given and one is a whole file, naming
        [split.count];
      - if a part states no [split.no], or if a file states its [split.count], a
        part its [split.no] or part 0 its [split.tensors.count] as anything but
        an integer an [int] holds, naming the key;
      - if two parts state different counts, naming them;
      - if a part's number is below 0 or not below its count, if two parts state
        one number, or if no part states a number below the count, naming the
        number;
      - if two parts hold an array of one name, naming it;
      - if part 0 states a [split.tensors.count] other than the number of arrays
        in the parts, naming both;
      - if two parts differ in {!version}, naming the versions.

      A part states nothing of the file it was split from. Parts of two files
      whose numbers, count and array names fit one file's are joined as one.

      Raises [Invalid_argument] if [parts] is empty. *)

  val part_names : string -> t -> (string list, string) result
  (** [part_names file g] is the names of the files that hold the parts of the
      file of which [g], decoded from the file named [file], is a part
      ({!join}), in the parts' order: [[ file ]], whatever its name, if [g] is a
      whole file. Parts are named by the specification's shards: part [split.no]
      of [split.count] is [<base>-<n>-of-<m>.gguf], [n] being [split.no + 1] and
      [m] the count, of five digits each, as in ["m-00001-of-00003.gguf"].
      [file] may be a path, whose directories are part of [<base>]. No file is
      read.

      It is [Error msg], [msg] starting with [file]:
      - if [g] is a part and [file] does not end in the shard of its number and
        count;
      - if [g] states its [split.count] as {!join} refuses it, is a part that
        states no [split.no] or states it as {!join} refuses it, or states more
        than 99999 parts, naming the key. *)
end

(** {1:pytorch PyTorch checkpoints} *)

(** PyTorch checkpoints.

    A PyTorch checkpoint is the file [torch.save] writes. It holds one Python
    value, often a dict of arrays, PyTorch's {e tensors}, with data beside
    them such as hyperparameters. The value is a {e pickle}, a program for
    Python's unpickling machine that
    {{:https://github.com/python/cpython/blob/main/Lib/pickletools.py}
     pickletools} documents. The machine has no loops, tests or arithmetic.
    Its only code is its {e calls}: a {e global}, an object the pickle names
    by module and name, applied to arguments, after which the machine may set
    the result's state and add items and entries to it, as
    {{:https://peps.python.org/pep-0307/}PEP 307} defines. A tensor's
    elements lie in a {e storage}, a run of elements of one dtype that several
    tensors may view at their own offsets, shapes and strides.

    Since PyTorch 1.6 the file is a zip archive whose entries lie under the
    directory of the first: the pickle [data.pkl], storage [k] as [data/k],
    and [byteorder], [little] or [big], little-endian without it, as
    {{:https://docs.pytorch.org/docs/stable/notes/serialization.html}PyTorch's
     serialization notes} lay out. Before, and with
    [_use_new_zipfile_serialization=False], it is the {e legacy} format: a
    stream of pickles, then the storages in the order their keys list them. A
    load recognises either by its contents, and refuses a TorchScript archive,
    which [torch.jit.load] reads, and the tar archive of PyTorch before 0.1.10.
    PyTorch compresses no entry. An archive that was compressed later loads if
    its [data.pkl] has at most 2{^ 22} bytes, or the file's length if greater,
    and its storages may then take 1032 times the file's bytes.

    A pickle may use pickletools' opcodes of protocols 1 to 5. It may not use
    [EXT1], [EXT2] and [EXT4], which index the writer's registry, [NEXT_BUFFER],
    whose buffer lies outside the file, [INST], [OBJ], or protocol 0's text
    opcodes, which PyTorch cannot read a tensor with either. [INT] and [LONG],
    which protocol 1 writes bools and large ints with, are read, up to the 4300
    digits
    {{:https://docs.python.org/3/library/stdtypes.html#int-max-str-digits}
     Python reads}.

    A decoder runs nothing. It reads a closed set of calls, the {e vocabulary},
    as the values they build:
    - [collections.OrderedDict] and [Counter] as dicts, and
      [argparse.Namespace], as protocols 2 to 5 write one, as the dict of its
      options;
    - [torch.Size] as a list, [builtins.set] and [frozenset] as sets, and
      [complex], [bytes], [bytearray] and [_codecs.encode] as their values;
    - [torch._utils._rebuild_tensor], [_v2], [_v3], [_rebuild_parameter] and
      [_rebuild_parameter_with_state] as tensors, and so
      [torch._tensor._rebuild_from_type_v2] of one of the first three where the
      type is [torch.Tensor].

    It refuses a call of the vocabulary that is given anything else. Any other
    call, such as a numpy scalar's, a config's or a module's, is an {e opaque}
    value, {!Pytorch.Object}, which keeps its callable's name alone. What it is
    given is not read, so an object there that holds itself does not refuse the
    file. A tensor with backward hooks, which are code, or with metadata, such
    as a conjugate or negative bit, which its storage's elements lack, is opaque
    too, and the tensors beside it load. Globals read as Python 3 reads them,
    Python 2's [__builtin__] and [copy_reg] as [builtins] and [copyreg].

    Each value is what the file holds, as it was saved. Running an opaque call
    could change it: a class may write a dict, list or tensor that it is given
    and that the value also holds elsewhere, as PyTorch's optimizers add the
    options a later version gained to their parameter groups. A decoder shows it
    unchanged.

    {b Tensors.} A tensor is a view of its storage. A storage's persistent ids
    must state one dtype and its entry's length, unless it is empty. It decodes
    once, and its tensors share it: mapped when its entry is stored in the
    host's byte order and aligned for its elements, offset into the borrowed
    memory and address, as they are in a file's pages, where PyTorch has aligned
    entries since 1.6, and otherwise read into memory of its own, which a
    tensor's donation may write only if no other value reads it ({!Nx.donate}).
    Storages of float64, float32, float16, bfloat16, float8_e4m3fn, float8_e5m2,
    the integers of 8 to 64 bits, complex and bool load at that dtype, and other
    dtypes as bytes at [uint8], with a last axis of an element's bytes when
    wider than one. A tensor's [requires_grad], device and Python attributes are
    not kept, nor is a [Parameter]'s class.

    This reads a checkpoint [{"model": state_dict, "args": args}] whose [args],
    a dict or a [Namespace], holds an option [dim]:
    {[
    let ckpt =
      Nx_io_unix.load "student.pt" Nx_io.Pytorch.decode
      |> Result.error_to_failure
    in
    let dim =
      match Nx_io.Pytorch.find [ "args"; "dim" ] ckpt with
      | Some (Nx_io.Pytorch.Int d) -> d
      | _ -> failwith "student.pt: no int args.dim" in
    match Nx_io.Pytorch.find [ "model" ] ckpt with
    | Some state ->
        Nx_io.Archive.float ~shape:[| dim; dim |] Nx.float32 "layers.0.weight"
          (Nx_io.Pytorch.tensors state)
    | None -> failwith "student.pt: no model"
    ]} *)
module Pytorch : sig
  (** The type for Python values. A value that the file holds in two places is
      one value, held in both: a donation of a tensor held twice ends it in both
      ({!Nx.donate}). Counted at each place that holds it, a value has at most
      2{^ 26} values in it, or the pickle's length if greater, so a walk of one
      ends soon, and it nests at most 10 000 deep, so a walk may recurse. *)
  type value =
    | Null  (** [None]. *)
    | Bool of bool
    | Int of int  (** An [int] within OCaml's [int] range. *)
    | Long of string
        (** An [int] outside OCaml's [int] range: the fewest bytes of its
            two's complement, little-endian, as the pickle's [LONG1] holds
            it. *)
    | Float of float
    | Complex of Complex.t
    | String of string
        (** A [str], in UTF-8, which may hold the encodings of surrogate code
            points, as Python writes a lone one. *)
    | Bytes of string  (** A [bytes] or a [bytearray]. *)
    | List of value list  (** A list, a tuple or a [torch.Size]. *)
    | Set of value list
        (** A [set] or a [frozenset], in the file's order. An element given
            twice, which Python never writes, is twice. *)
    | Dict of (value * value) list
        (** A dict, an [OrderedDict], a [Counter] or the options of an
            [argparse.Namespace], in insertion order. An [OrderedDict]'s
            attributes, such as a state dict's [_metadata], are not kept. The
            keys are as the file holds them: one given twice, which Python never
            writes and whose last value it reads, is twice. *)
    | Tensor of Nx.host Nx.packed
    | Global of string
        (** A global no call applies, by its dotted name, as
            ["torch.float32"]. *)
    | Object of string
        (** An opaque value, by the dotted name of the global its call applies,
            as ["copyreg._reconstructor"], or of the call that made its
            callable. An object the pickle's [NEWOBJ] makes is named by its
            class. *)

  val tensors : value -> Nx.host Archive.t
  (** [tensors v] is the archive of [v]'s tensors, each named by its path from
      [v]: a dict's string or [Int] key, or a list's index in decimal, joined by
      dots, as ["model.layers.0.weight"]. A tensor the file holds twice is under
      both its paths. Nothing is copied. It takes time linear in [v]'s size and
      in its names' total length.

      Raises [Failure] naming the path:
      - if [v] holds an {!Object}, whether or not its call was given a tensor,
        since an [Object] keeps only its name: apply [tensors] to the value that
        holds the weights, such as a state dict;
      - if a tensor lies under a key that is not a string or an [Int], or in a
        set;
      - if two tensors have one name, as ["a.b"] for
        [{"a.b": x, "a": {"b": y}}], or a tensor has the empty name, as [v]
        itself or one under the key [""] has;
      - if the names have more than 2{^ 24} bytes in all, where the message
        names no path. *)

  val find : string list -> value -> value option
  (** [find path v] is the value at [path] from [v], each step the value of a
      dict's [String] key, as Python's [v[k1][k2]] reads it, or [None] if a dict
      on the way has no such key. [find [] v] is [Some v]. Only a [String] key
      is a step: the keys [Int 1] and [Bytes "a"] are not the steps ["1"] and
      ["a"]. It takes time linear in the dicts on the way.

      Raises [Failure] naming the path so far, as
      ["Nx_io.Pytorch.find: args: an object train.Config, not a dict"]:
      - if a step reaches a value that is not a dict;
      - if a dict has no such string but has a key that is an {!Object}, which
        Python may find equal to it, as a numpy [str_] or an enum of strings. *)

  val decode : name:string -> Rig.Buffer.t -> (value, string) result
  (** [decode ~name b] is the value of the PyTorch checkpoint of bytes [b], as
      {!Pytorch} states.

      It is [Error] as {!section-errors} states, naming the entry and the
      pickle's byte where it applies, as
      ["data.pkl: byte 1874: a view that reaches past its storage"]:
      - if the file is neither format, or is a TorchScript or tar archive;
      - if a pickle is malformed, is longer than {!Pytorch} states, uses an
        opcode it may not, or names a global or a storage in more than 1024
        bytes;
      - if the value holds itself, or is larger or deeper than
        {!Pytorch.type-value} states;
      - if a call of the vocabulary is given what it does not take;
      - if a storage's ids, entry, length, dtype or byte order are not as
        {!Pytorch} states, or a tensor's view reaches past its storage;
      - if a checksum does not match its entry. *)
end

(** {1:text Text}

    A text file holds a vector or a matrix, one row per line. A separator
    divides a row into fields. Text stores every dtype but the complex ones.

    A float field is:
    - an optional sign;
    - digits with an optional point, either side of the point possibly empty but
      not both;
    - an optional exponent, [e] or [E] followed by an optional sign and digits.

    [nan], [inf] and [infinity], in any case and after an optional sign, are
    float fields too. A decoder reads a float field as the float64 nearest its
    value, a tie as the one whose significand is even, on every system, then
    stores it as {!Nx.Dtype.of_float} says. An encoder writes a float in [%.18e]
    notation, its 19 significant digits rounded from its exact value, so it
    reads back as itself. It writes every NaN as [nan], and the infinities as
    [inf] and [-inf].

    An integer field is an optional sign and decimal digits, in its dtype's
    range, and an encoder writes an integer in decimal, an unsigned one
    unsigned. A bool or bit field is [true] or [false] in any case, or a float
    field, [true] where it is not zero, and an encoder writes [1] or [0]. Only
    these spellings are literals. *)

(** Text files. *)
module Text : sig
  val decode :
    ?sep:string ->
    ?comments:string ->
    ?skiprows:int ->
    ('v, 's) Nx.dtype ->
    name:string ->
    Rig.Buffer.t ->
    (('v, 's, Nx.host) Nx.t, string) result
  (** [decode dt ~name b] is the array of the text file of bytes [b] at [dt].

      It skips the first [skiprows] lines, blank lines, and lines starting with
      [comments] after blanks, [comments] itself trimmed of blanks. An empty or
      blank [comments] marks no line as a comment. Each other line is a row that
      [sep] divides into fields, each trimmed of blanks. A run of spaces is one
      separator for the default [sep], [" "]. With any other non-empty [sep] an
      empty field is a field, so with [sep] [","], ["1, 2"] has two fields and
      ["1,,2"] three. With [sep] [""] each line is one field. A single row or
      column decodes as a vector, and more as a matrix. [comments] defaults to
      ["#"] and [skiprows] to [0].

      Raises [Invalid_argument] if [dt] is complex or [skiprows] is negative. It
      is [Error] as {!section-errors} states if the file has no row, and, naming
      the line, if rows differ in length, or a field is not a literal of [dt] or
      is out of range. *)

  val encode : ?sep:string -> ('v, 's, 'd) Nx.t -> sink -> unit
  (** [encode x s] writes the 0-d value, vector or matrix [x] to [s] as a text
      file, with no header or comment line. A 0-d value or a vector is one row,
      and a matrix one row per line. Each row ends with ["\n"], and [sep], which
      defaults to [" "], separates its fields. The file decodes back with [sep]
      only if [sep] is not empty, holds no newline and occurs in no field. An
      encoding of a value with no element writes an empty file, which {!decode}
      rejects. It also allocates [x]'s elements as an OCaml array.

      Each row ends with ["\n"], so the encodings of values written one after
      another are the text of their rows in order, which {!decode} reads back as
      one array when every row has the same number of fields. This appends the
      rows of [x] to the file [path], creating it if needed:
      {[
      let append_txt path x =
        Out_channel.with_open_gen
          [ Open_wronly; Open_append; Open_creat; Open_binary ] 0o666 path
          (fun oc ->
            Nx_io.Text.encode x (fun b ->
                Out_channel.output_bigarray oc b 0 (Bigarray.Array1.dim b));
            Out_channel.flush oc)
      ]}
      The [flush] raises a failed write, which closing the channel would ignore.
      An append writes in place and syncs nothing, unlike [Nx_io_unix.save]: a
      failure or a crash may leave part of a row at the end of [path], and a
      crash of the system may also lose rows written since.

      Raises [Invalid_argument] if [x] is complex or has more than two axes,
      before it writes. *)
end

(** {1:images Images}

    Each encoder writes the format it is named after. The PNG encoder encodes
    and writes the file a piece at a time, and holds about 3 MiB beyond the
    image and a row of it. The JPEG encoder encodes the file whole, into a
    buffer of at most twice its length or 16 KiB, whichever is larger, before it
    writes it.

    {!Image.decode} reads the PNG files of the
    {{:https://www.w3.org/TR/png-3/}PNG Specification, Third Edition}, with
    every colour type and bit depth, palettes, transparency and interlacing.

    It reads the JPEG files of {{:https://www.itu.int/rec/T-REC-T.81}ITU-T T.81}
    with 8-bit samples and Huffman coding, baseline, extended sequential or
    progressive, in grey, YCbCr, RGB, CMYK or YCCK, with any sampling and
    restart intervals. It refuses a file whose height a DNL segment after the
    first scan defines or changes.

    A decoder refuses, before it allocates the image, a PNG file whose header
    states more bytes of scanlines than 1032 times the bytes of its image data,
    the most a zlib stream inflates to, and a JPEG file whose frame states more
    than 8 blocks of a component for each byte of the file, since a scan codes
    each block in a bit or more. So an image takes memory linear in its file's
    length.

    {!Image.encode_png} and {!Image.encode_jpeg} raise [Invalid_argument] naming
    the function for a value that does not have three axes or has no pixel, has
    a number of channels its format does not store, or has a side longer than
    the format stores, 65535 pixels for JPEG and [2{^31} - 1] for PNG, before it
    writes. *)

(** PNG and JPEG images. *)
module Image : sig
  val decode :
    name:string -> Rig.Buffer.t -> (Nx.host Nx.uint8_t, string) result
  (** [decode ~name b] is the image of the PNG or JPEG file of bytes [b],
      recognised by its contents, with the channels the file holds. A palette
      decodes as its colours, and an index past its end as opaque black (PNG-3,
      13.1). A 16-bit sample keeps its high byte, and a sample of 1, 2 or 4 bits
      is scaled to 8 bits, rounded to nearest. A transparency ([tRNS]) chunk
      adds an alpha channel (PNG-3, 11.3.1.1). In a palette image, a pixel's
      alpha is its entry's alpha in the chunk, or 255 for an entry past the
      chunk's end. In any other image, it is 0 where the pixel's samples equal
      the chunk's at the file's bit depth, and 255 elsewhere. A grey JPEG file
      decodes with one channel, and any other with three, CMYK and YCCK
      converted. Bytes after the image's end, a PNG file's [IEND] chunk or a
      JPEG file's EOI marker, are ignored, as are bytes after the zlib stream of
      a PNG file's image data, which PNG-3 tells decoders to ignore.

      It is [Error] as {!section-errors} states, and if the file is neither a
      PNG nor a JPEG stream, or if a checksum does not match. *)

  val nbytes : name:string -> Rig.Buffer.t -> (int, string) result
  (** [nbytes ~name b] is {!Nx.nbytes} of the image {!decode} returns, from a
      PNG file's chunks or a JPEG file's frame header. While it runs, {!decode}
      also holds a PNG file's inflated scanlines, or a JPEG file's coefficients
      and the samples they give.

      It is [Error] as {!decode} is for a file that is neither a PNG nor a JPEG
      stream, for a PNG file's chunks and their checksums, for a JPEG file's
      frame header, and for a file too short for the image it states. {!decode}
      may still be [Error] for a JPEG file's other headers. *)

  val encode_png : ?dpi:float -> ?srgb:bool -> 'd Nx.uint8_t -> sink -> unit
  (** [encode_png x s] writes the image [x] to [s] as a PNG file of 8 bits per
      sample. PNG stores 1 to 4 channels, so every image {!decode} reads from a
      PNG file encodes back to the same pixels.
      - [dpi] is the image's physical resolution in pixels per inch, written as
        a [pHYs] chunk of [Float.round (dpi /. 0.0254)] pixels per metre on both
        axes, so that viewers and printers show the image at its physical size.
        Without it the file states no physical size.
      - [srgb] is whether to write an [sRGB] chunk with the perceptual rendering
        intent, which states that the samples are sRGB. Defaults to [false].

      Raises [Invalid_argument] if [Float.round (dpi /. 0.0254)] is not in
      \[[1];[2{^31} - 1]\], the range of a PNG integer. *)

  val encode_jpeg : 'd Nx.uint8_t -> sink -> unit
  (** [encode_jpeg x s] writes the image [x] to [s] as a baseline JPEG file at
      quality 90, the standard tables of T.81's Annex K scaled to 20%, with a
      colour image's chroma subsampled 4:2:0. JPEG stores 1 or 3 channels. *)
end

(** {1:tiff TIFF}

    A TIFF file holds one or more {e IFDs} (image file directories), each a
    raster and the {e tags} that describe it: numbered fields of typed
    values, such as ImageWidth (256), or the GeoTIFF tags that place a
    raster on the Earth, which this module reads as any other. A raster is
    [h] rows of [w] pixels of [c] samples. A file cuts it into {e chunks}:
    strips of rows, or tiles of one size, padded past the raster's right
    and bottom edges. Each chunk is stored as it is or compressed, after a
    {e predictor} that replaces samples by their differences from the
    pixel before.

    The format is
    {{:https://www.itu.int/itudoc/itu-t/com16/tiff-fx/docs/tiff6.pdf}TIFF
     6.0}, with the 64-bit offsets of
    {{:https://libtiff.gitlab.io/libtiff/specification/bigtiff.html}
     BigTIFF}, the Deflate compression of
    {{:https://www.alternatiff.com/resources/TIFFphotoshop.pdf}Adobe's TIFF
     technical notes} and the floating point predictor of
    {{:http://chriscox.org/TIFFTN3d1.pdf}Adobe's technical note 3}.

    {!Tiff.decode} reads the tags of every IFD of a classic TIFF or BigTIFF file
    of either byte order, and {!Tiff.samples} the raster of one whose tags
    state:
    - Compression (259) 1 (none), 5 (LZW, as {!Lz.Lzw} decodes it), or 8 or its
      obsolete code 32946 (Deflate, a zlib stream a chunk);
    - Predictor (317) 1 (none), 2 (horizontal differencing) on samples of 8, 16,
      32 or 64 bits or, for float samples, 3 (floating point), and 1 with
      Compression 1;
    - BitsPerSample (258) and SampleFormat (339), the same for every sample: 1
      to 32 bits but 24 unsigned (SampleFormat 1), read as the narrowest of
      [uint8], [uint16] and [uint32] that holds them; 16 or 32 bits signed (2),
      as [int16] or [int32]; or 32 or 64 bits IEEE floating point (3), as
      [float32] or [float64];
    - PlanarConfiguration (284) 1, a pixel's samples together, or 2 with one
      sample a pixel;
    - FillOrder (266) 1, and a Photometric (262) other than 6 (YCbCr), whose
      samples may be subsampled;
    - strips, with StripOffsets (273), StripByteCounts (279) and RowsPerStrip
      (278), or tiles, with TileWidth (322), TileLength (323), TileOffsets (324)
      and TileByteCounts (325), each chunk of a byte or more.

    Each of these tags may be of BYTE, SHORT or LONG, as TIFF 6.0 tells readers
    to accept for an unsigned integer field, or LONG8, and BitsPerSample and
    SampleFormat may hold one value for every sample. A missing tag takes the
    default TIFF 6.0 states: 1 for SamplesPerPixel, BitsPerSample, SampleFormat,
    Compression, Predictor, PlanarConfiguration and FillOrder, and the whole
    raster for RowsPerStrip. ImageWidth, ImageLength, TileWidth, TileLength and
    the chunks' offsets and counts have none. Photometric may be missing, and is
    read only to refuse 6. Any other value of these tags is refused, naming the
    tag. 24-bit unsigned samples are refused because TIFF 6.0 stores them as
    bytes, most significant first, while libtiff swaps them as integers in the
    file's byte order, so writers disagree in either byte order. Samples of 8,
    16, 32 or 64 bits are in the file's byte order. Samples of any other width
    are {e packed}, as TIFF 6.0's Compression 1 states: most significant bit
    first whatever the file's byte order, with each row of a chunk padded to a
    byte, before any compression. A field of a type {!Tiff.type-value} lacks is
    skipped, as TIFF 6.0 tells readers to. Every other tag is data, Orientation
    (274) among them, so a raster's first row is its file's first.

    A file's IFDs and the values that do not fit their entries must take no more
    bytes in all than the file holds, and so must each IFD's chunks, so that a
    decoder's tags take memory linear in the file's length, and a raster at most
    2560 times its bytes, or 20480 times for packed samples.

    {!Tiff.encode} writes a raster of a sample or more, at most 65535 samples a
    pixel and sides below 2{^ 32}, with its own tags: ImageWidth, ImageLength,
    BitsPerSample, Compression, SamplesPerPixel, PlanarConfiguration 1,
    SampleFormat, Predictor with [Deflate], and the strips' or the tiles' tags.
    Unless the tags it is given hold Photometric (262), it adds Photometric 1
    (BlackIsZero) and, for more than one sample a pixel and unless they hold
    ExtraSamples (338), ExtraSamples of zeros (unspecified data). Its file is
    BigTIFF when a tag is LONG8 or SLONG8, or when the largest file it could
    write, each chunk of its bytes or their {!Lz.Zlib.bound}, passes 4 GiB, and
    classic TIFF otherwise. *)

(** TIFF IFDs and their tags. *)
module Tiff : sig
  (** The type for tag values, one case per TIFF field type, each the
      field's values in order. *)
  type value =
    | Byte of int array  (** BYTE (1): unsigned 8-bit integers. *)
    | Ascii of string
        (** ASCII (2): the field's bytes without its last NUL, or all of
            them where the field ends in none. A field of several strings
            keeps the NULs between them. *)
    | Short of int array  (** SHORT (3): unsigned 16-bit integers. *)
    | Long of int array  (** LONG (4): unsigned 32-bit integers. *)
    | Rational of (int * int) array
        (** RATIONAL (5): fractions, each a numerator and a denominator
            LONG. *)
    | Sbyte of int array  (** SBYTE (6): signed 8-bit integers. *)
    | Undefined of string  (** UNDEFINED (7): bytes. *)
    | Sshort of int array  (** SSHORT (8): signed 16-bit integers. *)
    | Slong of int array  (** SLONG (9): signed 32-bit integers. *)
    | Srational of (int * int) array
        (** SRATIONAL (10): fractions of two SLONGs. *)
    | Float of float array  (** FLOAT (11): binary32 floats. *)
    | Double of float array  (** DOUBLE (12): binary64 floats. *)
    | Long8 of int64 array
        (** LONG8 (16), BigTIFF's: unsigned 64-bit integers, held in
            [int64] by their bits. *)
    | Slong8 of int64 array
        (** SLONG8 (17), BigTIFF's: signed 64-bit integers. *)

  type 'e t
  (** The type for one IFD of a TIFF file, whose samples' reads have errors
      ['e]: a message for one {!decode} returned, a {!Partial.error} for one
      {!decode_partial} returned. It keeps the bytes it was read from: the
      buffer {!decode} read, as a mapped value does, and
      {b its bytes must not change while the IFD is reachable}; or a partial
      file ({!section-partial}), which never changes. *)

  val tags : 'e t -> (int * value) list
  (** [tags d] is [d]'s tags, each by its number, in file order. *)

  val nbytes : 'e t -> (int, string) result
  (** [nbytes d] is {!Nx.nbytes} of [d]'s {!samples}, from [d]'s tags alone.

      It is [Error] as {!samples} is for the tags. *)

  val samples : 'e t -> (Nx.host Nx.packed, 'e) result
  (** [samples d] is [d]'s raster, of shape [[|h; w; c|]] for [h] its
      ImageLength (257), [w] its ImageWidth (256) and [c] its SamplesPerPixel
      (277), at its samples' dtype.

      Where the raster lies in the file as one array in C order (uncompressed,
      in the host's byte order, in chunks as wide as the raster that follow each
      other from a byte aligned for a sample, offset into the borrowed memory
      and address) it shares the memory it was read from: it is a mapped value,
      or, for a partial file that was given the raster's bytes by one
      {!Partial.add}, a value over all the bytes that call added. It keeps that
      memory while it is reachable, and {!Nx.copy} of it keeps the samples
      alone. A donation of it computes into fresh memory, as a mapped value's
      does. Otherwise each call reads the bytes again, into memory of its own.

      It is [Error] as {!section-errors} states, naming the tag, if a tag
      without a default is missing, of another type, or of a value or count the
      section does not read, or if a chunk lies past the file's end, has too few
      bytes or does not decode to its rows, as in
      ["l.tif: Compression (259) 5: tile 3 at byte 1024: malformed at byte 7:
       invalid code"]. For a partial file these are [`Malformed], and
      [`Missing rs] gives the ranges ({!section-partial}) it lacks of the
      chunks. *)

  val window :
    'e t ->
    row:int ->
    col:int ->
    rows:int ->
    cols:int ->
    (Nx.host Nx.packed, 'e) result
  (** [window d ~row ~col ~rows ~cols] is [Ok x], [x] the samples of [d]'s rows
      [row] to [row + rows - 1] and columns [col] to [col + cols - 1], of shape
      [[|rows; cols; c|]] at {!samples}'s dtype, in memory of its own; or, for a
      partial file, [Error (`Missing rs)], [rs] the ranges ({!section-partial})
      it lacks of the chunks the window covers. It reads each chunk the window
      covers, whole, and no other: [x] is
      [Nx.slice [R (row, row + rows); R (col, col + cols)] (samples d)] where
      {!samples} returns, and [window] may return where {!samples} is [Error]
      for a chunk the window does not cover. A window of no row or no column
      reads no chunk.

      Raises [Invalid_argument] if the window does not lie in [d]'s raster. It
      is [Error] as {!samples} is, for its tags and every chunk's offset and
      count, and for each chunk the window covers that does not decode. *)

  (** The type for how {!encode} stores chunks. *)
  type compression =
    | Uncompressed
    | Deflate
        (** Each chunk is a zlib stream ({!Lz.Zlib.encode}) after horizontal
            differencing for integer samples (Predictor 2), and after the
            floating point predictor for float samples (3). *)

  val decode : name:string -> Rig.Buffer.t -> (string t list, string) result
  (** [decode ~name b] is the IFDs of the TIFF file of bytes [b], in the order
      the file chains them, with their tags. It reads no sample.

      It is [Error] as {!section-errors} states, and if the file starts with no
      TIFF or BigTIFF header or names no IFD, if an IFD or a value lies past its
      end, if an IFD holds a tag twice, or if the chain comes back to an IFD. *)

  val decode_partial : Partial.t -> (Partial.error t list, Partial.error) result
  (** [decode_partial p] is [Ok ds], [ds] the IFDs {!decode} reads from the
      whole file [p] holds part of, or [Error (`Missing rs)], [rs] the ranges
      ({!section-partial}) [p] lacks of the bytes it reads next: the header, an
      IFD's entries, and the values of every IFD it reaches, since it follows
      the IFDs' chain past an IFD whose values [p] lacks. It reads no sample.
      Each IFD keeps [p], from which {!Tiff.window} and {!Tiff.samples} read.

      It is [Error (`Malformed msg)], [msg] starting with [p]'s name, where
      {!decode} is [Error msg]. *)

  val encode :
    ?tile:int * int ->
    ?compression:compression ->
    ?tags:(int * value) list ->
    ('v, 's, 'd) Nx.t ->
    sink ->
    unit
  (** [encode x s] writes [x], of shape [[|h; w; c|]] and a dtype {!samples}
      reads, to [s] as a little-endian TIFF file of one IFD: the header, the IFD
      and its values, then the chunks. With [Deflate] it compresses every chunk
      before it writes the IFD, which states their offsets, and holds the
      compressed chunks until written: up to about the raster's bytes beside it.
      - [tile] is the rows and the columns of a tile. Without it, the raster is
        cut into strips of about 8 KiB and at least a row, as TIFF 6.0
        recommends.
      - [compression] defaults to [Uncompressed], whose strips {!samples} reads
        back as a mapped value.
      - [tags] are written beside the encoder's own ({!section-tiff}). A tag
        whose value is an offset into its file, such as SubIFDs (330), points
        nowhere in the new one.

      Raises [Invalid_argument] if TIFF does not store [x]'s dtype or shape, or
      a tile's side is not a positive multiple of 16 below 2{^ 32} or a tile
      holds more than 2{^ 53} samples, and naming the tag if a tag is not a
      SHORT, is the encoder's own or is given twice, or holds no value or one
      its type does not, such as a [Float] of 0.1, before it writes. *)
end

(** {1:hdf5 HDF5}

    An HDF5 file is a tree of {e groups} whose leaves are {e datasets}, each
    an n-d array of one {e datatype}, as the HDF Group's
    {{:https://support.hdfgroup.org/documentation/hdf5/latest/_f_m_t3.html}
     File Format Specification 3.0} defines them. A dataset is named by its
    {e path}, the names of the groups above it and its own, each after a
    [/], as ["/desi/spectrum_flux"]. Its elements lie in the file in C order
    as one block ({e contiguous}), inside its header ({e compact}), or in
    {e chunks}, boxes of one shape that tile the array, each stored alone
    and passed through the dataset's {e filters}. A group or a dataset also
    holds {e attributes}, small named arrays.

    A group holds {e links}, each a name and the object it leads to: a
    {e hard link} names the object, and a {e soft link} a path to it, from the
    root when the path starts with [/] and from the link's group otherwise. An
    object has a path for each way of reaching it from the root ([/]) along
    links. Of links of one name in a group, which libhdf5 does not write, a path
    follows the one libhdf5 opens. Paths are ordered name by name, so a path
    comes before the paths below it, and ["/a/b"] before ["/a-"].

    {!Hdf5.decode} reads files of superblock version 0 or 1 at byte 0, which is
    the format libhdf5 writes by default: object headers of version 1 or 2, the
    second's checksums checked, and groups whose links lie in a symbol table or
    in link messages in their header. It refuses, naming the structure and the
    path of the object it is in, a later superblock, a user block before the
    superblock, a group whose links lie in a fractal heap, and an external link,
    which leads to another file. An object is read once, at the least of its
    paths, also when a cycle of links reaches it again. A soft link whose path
    leads to no object, or to another soft link of a cycle, is not listed.

    {!Hdf5.values}, {!Hdf5.window} and {!Hdf5.rows} read a dataset of the
    message versions libhdf5 writes in this format (a layout of version 3,
    a fill value of version 2, a filter pipeline of version 1), contiguous,
    compact or chunked over a version-1 B-tree, whose datatype is:
    - fixed-point or a bitfield of 1, 2, 4 or 8 bytes whose bits all hold its
      value, as [int8] to [uint64], a bitfield unsigned;
    - IEEE floating point of 2, 4 or 8 bytes, or bfloat16, as [float16],
      [float32], [float64] or [bfloat16];
    - complex, of two such float32 or float64 parts, as [complex64] or
      [complex128];
    - an enumeration, as its base type, but h5py's boolean, the members
      [FALSE = 0] and [TRUE = 1] over a one-byte integer or bitfield, as [bool];
    - an array, as its base type with the array's axes after the dataset's;
    - a fixed-length string, an opaque type or a compound type, as its bytes at
      [uint8] with a last axis of its size, padding included;
    - a variable-length string, as its element's bytes at [uint8] with a last
      axis of 8 bytes more than the file's addresses take, 16 where they take
      8, libhdf5's default: the string's length in 4 bytes, then its
      {e heap ID}, the address of a {e global heap collection} (FMT3, III.E)
      elsewhere in the file and the index there of the object that holds the
      string's bytes;

    in either byte order. Its filters may be deflate (1, a zlib stream a chunk),
    shuffle (2), Fletcher-32 (3), whose checksum is checked, and LZF (32000,
    {!Lz.Lzf}), at most one of deflate and LZF. A chunk whose filter mask skips
    a filter is read without it, as libhdf5 stores a chunk an optional filter
    fails on, which LZF does on a chunk it cannot shrink. An element never
    written, in a chunk or a contiguous block never stored, reads as the
    dataset's fill value, or zero bytes without one. A dataset of any other
    datatype, such as a variable-length sequence or a reference, layout or
    filter, or of more than 32 axes with its datatype's, is [Error] when it is
    read, naming its path and the feature, and the file's other datasets still
    read.

    {b Strings.} nx has no string dtype: {!Hdf5.strings} reads the strings of
    a fixed-length or variable-length string's bytes. A fixed-length string
    is cut as its datatype states its padding: at its first NUL for
    null-terminated strings, without trailing NULs for null-padded ones, and
    without trailing spaces for space-padded ones. A variable-length string
    is the bytes its length states, from the object its heap ID names, uncut
    whatever padding its datatype states; of length 0 it is [""] and reads no
    heap; one never written reads as the dataset's fill value, [""] without
    one. Bytes are returned as stored, whether the datatype names ASCII or
    UTF-8.

    {!Hdf5.encode} writes a tree in the form libhdf5 writes by default:
    superblock 0, version-1 object headers and groups as symbol tables. A
    dataset is contiguous, or chunked, each chunk passed through shuffle, for
    elements of more than a byte, and deflate, and stored as it is, its filter
    mask skipping them, where they do not shrink it, so that a stored chunk
    never outgrows the 2{^ 32} - 1 bytes its key counts. It writes the integers
    of 8 to 64 bits, float16, float32, float64 and bool as h5py writes them,
    bool as h5py's enumeration of [FALSE] and [TRUE]; bfloat16 as the floating
    point of its layout, which h5py reads as float32; and complex as HDF5's
    complex class, which libhdf5 reads from version 2.0 and an earlier libhdf5
    refuses, where h5py writes a compound of two floats. An attribute is an
    array, or strings of UTF-8 written as variable-length strings, as h5py
    writes a [str] and reads one back, each string an object of its own in a
    global heap collection. The file holds no time, so a tree's file is the same
    bytes each time. Not written are compound, string and other datatypes as
    datasets, links other than one hard link to each object, and the dimension
    scales of netCDF-4. *)

(** HDF5 datasets. *)
module Hdf5 : sig
  type 'e t
  (** The type for one dataset of an HDF5 file, whose reads of bytes past its
      header have errors ['e]: a message for one {!decode} returned, a
      {!Partial.error} for one {!decode_partial} returned; the reads of its
      header alone, {!shape}, {!chunk}, {!nbytes} and {!attributes}, have
      messages. It keeps the bytes it was read from: the buffer {!decode} read,
      as a mapped value does, and
      {b its bytes must not change while the dataset is reachable}; or a partial
      file ({!section-partial}), which never changes. *)

  val path : 'e t -> string
  (** [path d] is the least of [d]'s paths. *)

  val shape : 'e t -> (int array, string) result
  (** [shape d] is [d]'s shape, from its dataspace. A scalar dataset's is
      [[||]].

      It is [Error] as {!values} does for a dataspace it does not read, such as
      a null one. *)

  val chunk : 'e t -> (int array option, string) result
  (** [chunk d] is the shape of [d]'s chunks, or [None] when [d] is not
      chunked. A window whose box is a union of chunks decodes no element
      it does not return.

      It is [Error] as {!values} does for a dataspace, datatype or layout it
      does not read. *)

  val nbytes : 'e t -> (int, string) result
  (** [nbytes d] is {!Nx.nbytes} of [d]'s {!values}, from its header alone,
      whether or not the file stores its elements.

      It is [Error] as {!values} is for the header. *)

  type 'd attribute =
    | Array : ('v, 's, 'd) Nx.t -> 'd attribute
        (** An array, of a dtype a dataset takes. *)
    | String : string -> 'd attribute
        (** A string. *)
    | Strings : { shape : int array; strings : string array } -> 'd attribute
        (** Strings of [shape], of rank 1 or more, in C order. *)
  (** The type for attribute values on the set ['d]: what {!encode} writes
      and, on the host, what {!attribute} reads. {!attribute} returns a
      string's bytes as stored, and {!encode} takes UTF-8 without a NUL
      byte, so it writes back a value read where its strings are such. *)

  val attributes : 'e t -> (string list, string) result
  (** [attributes d] is the names of [d]'s attributes, in the order its
      header holds them.

      It is [Error] naming [d]'s path for attributes stored outside its header,
      in a fractal heap. *)

  val attribute : 'e t -> string -> (Nx.host attribute, 'e) result
  (** [attribute d name] is the value of [d]'s attribute [name], in memory of
      its own. Of a string datatype, fixed-length or variable-length, or an
      array of one, it is a {!String} where the attribute is scalar and its
      datatype no array, and {!Strings} otherwise, of the attribute's shape
      followed by the array's axes, each string as {!strings} reads it. Of
      any other datatype it is an {!Array} at its datatype's dtype, as for
      {!values}.

      It reads [d]'s header, which holds the attribute, and the global heap
      collections its variable-length strings lie in, as {!strings} does.

      It is [Error] naming [d]'s path and [name] if [d] has no attribute [name],
      for a datatype or dataspace {!section-hdf5} does not read, and as
      {!strings} is for its strings. *)

  val values : 'e t -> (Nx.host Nx.packed, 'e) result
  (** [values d] is [d]'s array, of {!shape} followed by its datatype's axes.

      Where [d] is contiguous, in the host's byte order and aligned for its
      elements, offset into the borrowed memory and address, it shares the
      memory it was read from: it is a mapped value, or, for a partial file that
      was given [d]'s bytes by one {!Partial.add}, a value over all the bytes
      that call added. It keeps that memory while it is reachable, and
      {!Nx.copy} of it keeps the elements alone. A donation of it computes into
      fresh memory, as a mapped value's does. Otherwise each call reads the
      bytes again, into memory of its own.

      It allocates the whole array, also where the file stores none of its
      chunks, so a small file may name an array of any size up to 2{^ 53}
      elements. Read {!nbytes} first, or use {!window}.

      It is [Error] as {!section-errors} states, naming [d]'s path, for a
      datatype, layout or filter {!section-hdf5} does not read, for a chunk or
      contiguous block past the file's end, a chunk that does not decode to its
      bytes or fails its checksum, as in
      ["f.h5: /x: chunk at [8], byte 2091: filter 3 (Fletcher-32): the checksum
       does not match the data"], for a chunk B-tree that is malformed, such as
      a node not one level below its parent. For a partial file these are
      [`Malformed], and [`Missing rs] gives the ranges it lacks, as {!window}
      states. *)

  val window :
    'e t -> start:int array -> shape:int array -> (Nx.host Nx.packed, 'e) result
  (** [window d ~start ~shape] is [Ok x], [x] the elements of [d] from [start]
      along each axis for [shape] elements, followed by its datatype's axes, in
      memory of its own; or, for a partial file, [Error (`Missing rs)], [rs] the
      ranges ({!section-partial}) it lacks of the B-tree nodes that index the
      chunks the box covers, or, once it holds them, of those chunks. It reads
      each chunk the box covers, whole, and no other; of a contiguous dataset,
      the run of elements of each row of the box along its last axis. [x] is
      [Nx.slice] of {!values} over the box where {!values} returns, and [window]
      may return where {!values} is [Error] for a chunk the box does not cover.
      A box of no element reads nothing.

      Raises [Invalid_argument] if [start] or [shape] is not of [d]'s rank or
      the box does not lie in [d]. It is [Error] as {!values} is, for each chunk
      the box covers. *)

  val rows :
    'e t -> row:int array -> rows:int array -> (Nx.host Nx.packed, 'e) result
  (** [rows d ~row ~rows] is [Ok x], [x] for each [j] in order the rows
      [row.(j)] to [row.(j) + rows.(j) - 1] along axis 0 of [d], its window [j],
      joined along axis 0: of shape [k] followed by [d]'s other extents and its
      datatype's axes, [k] the sum of [rows], in memory of its own. Windows may
      overlap and come in any order, and a window of no row adds none. Or it is
      [Error (`Missing rs)], as {!window}'s, for a partial file. It decodes each
      chunk that holds a row of a window once, whole, and no other, and of a
      contiguous dataset reads each window's run of bytes. [x] is {!window}'s
      rows over each window, joined.

      Raises [Invalid_argument] if [row] and [rows] differ in length, if [d] is
      scalar, or, naming [j], if [row.(j)] or [rows.(j)] is negative or window
      [j] ends past [d]'s first extent, and if the windows hold more than
      2{^ 53} elements, having read nothing. It is [Error] as {!values} is, for
      each chunk a window covers. *)

  val strings : 'e t -> Nx.host Nx.packed -> (string array, 'e) result
  (** [strings d x] is the strings of [x], bytes read from [d] by {!values},
      {!window} or {!rows}: one string per element of [x] without its last
      axis, in C order, as {!section-hdf5} states. Elements that name one
      heap object share one string. It reads each global heap collection the
      variable-length strings of [x] name once, whole: for a partial file it
      is [Error (`Missing rs)], [rs] the ranges it lacks of the 4096 bytes
      from each collection's start that the format's smallest collection
      takes, or up to the file's end, or of the rest of a larger one.

      Raises [Invalid_argument] if [d]'s elements, or an array datatype's base,
      are not strings, or if [x] is not [uint8] with a last extent of their
      size, having read nothing. It is [Error] as {!values} does for a datatype
      it does not read, for a padding the format reserves, for global heap
      collections that break the format or take more bytes in all than the
      file holds, and, naming the string by its index, for a string of bytes
      at the null heap ID, which libhdf5 reads as a null string, or at the
      undefined address, one whose ID names no object of its collection, or
      one whose object is not of its length, as
      in ["f.h5: /names: string 3: the global heap collection at byte 4096: no
       object 7"]. *)

  (** Groups. *)
  module Group : sig
    type 'e t
    (** The type for one group of an HDF5 file, whose {!attribute} reads have
        errors ['e] as a dataset's do; {!path} and {!attributes} read its
        header alone. It keeps the bytes it was read from as a dataset does.
    *)

    val path : 'e t -> string
    (** [path g] is the least of [g]'s paths, ["/"] for the root. *)

    val attributes : 'e t -> (string list, string) result
    (** [attributes g] is the names of [g]'s attributes, as
        {!Hdf5.attributes} states for a dataset's. *)

    val attribute : 'e t -> string -> (Nx.host attribute, 'e) result
    (** [attribute g name] is the value of [g]'s attribute [name], as
        {!Hdf5.attribute} states for a dataset's. *)
  end

  val decode :
    name:string ->
    Rig.Buffer.t ->
    (string Group.t list * string t list, string) result
  (** [decode ~name b] is the groups and the datasets of the HDF5 file of bytes
      [b], each in the order of their paths, the root group first. It reads the
      superblock, the groups and each object's header, and no element.

      It is [Error] as {!section-errors} states, and naming the structure for a
      file {!section-hdf5} refuses, a structure past the file's end or the end
      of data its superblock states, a header whose checksum does not match, a
      group B-tree that is malformed or comes back to a node, link names that
      overlap in a group's heap and take more bytes than it, or structures that
      take more bytes in all than the file holds. *)

  val decode_partial :
    Partial.t ->
    ( Partial.error Group.t list * Partial.error t list,
      Partial.error )
    result
  (** [decode_partial p] is [Ok (gs, ds)], the groups and datasets {!decode}
      reads from the whole file [p] holds part of, or [Error (`Missing rs)],
      [rs] the ranges ({!section-partial}) [p] lacks of the structures it reads
      next: the superblock, the groups' B-tree nodes, symbol table nodes and
      local heaps, and the object headers. It reads no element. Each group and
      dataset keeps [p], from which {!Hdf5.window}, {!Hdf5.rows},
      {!Hdf5.values}, {!Hdf5.strings} and the attribute readers read.

      It is [Error (`Malformed msg)], [msg] starting with [p]'s name, where
      {!decode} is [Error msg]. *)

  (** {2:writing Writing} *)

  type 'd node
  (** The type for objects to write: a dataset or a group, each with its
      attributes. *)

  val dataset :
    ?chunk:int array ->
    ?attributes:(string * 'd attribute) list ->
    ('v, 's, 'd) Nx.t ->
    'd node
  (** [dataset ~chunk ~attributes x] is the dataset of [x], with
      [attributes] (default [[]]) in their order. Without [chunk] it is
      contiguous; with it, chunked in chunks of shape [chunk], each
      compressed as {!section-hdf5} states. [x] is read when the tree is
      written. *)

  val group :
    ?attributes:(string * 'd attribute) list ->
    (string * 'd node) list ->
    'd node
  (** [group ~attributes members] is the group of [members], each named, with
      [attributes] (default [[]]). *)

  val encode :
    ?attributes:(string * 'd attribute) list ->
    (string * 'd node) list ->
    sink ->
    unit
  (** [encode ~attributes members s] writes to [s] the HDF5 file whose root
      group holds [members] and [attributes] (default [[]]): a dataset or a
      group named [n] in the root lies at path ["/n"], and one named [m] in a
      group at path [p] at [p ^ "/" ^ m]. {!decode} reads it back as the
      groups and datasets of the tree, each dataset {!values} as written and
      each attribute {!attribute} as given.

      It reads a chunked dataset's value and the attributes' before it
      writes, to compress the chunks, which it holds until written, and a
      contiguous dataset's value as it writes it, on the host, as
      {!Npy.encode} reads one.

      Raises [Invalid_argument], naming the path of the group or dataset,
      before it writes:
      - if a member's name is empty, ["."], not UTF-8, or holds a [/] or a
        NUL byte, or two members of a group have one name;
      - if an attribute's name is empty, not UTF-8 or holds a NUL byte, two
        attributes of an object have one name, or a string is not UTF-8,
        holds a NUL byte or takes 2{^32} bytes or more;
      - if a {!Strings}'s shape is [[||]], has more than 32 axes, a negative
        extent or extents other than 0 that multiply past 2{^53}, or holds
        other than its strings' number of elements;
      - if HDF5 does not store a dataset's or an attribute's dtype here, as
        in ["Nx_io.Hdf5.encode: /w: HDF5 has no int4"];
      - if a group has more than 65534 attributes, a contiguous dataset more
        than 65531 or a chunked one more than 65530, the messages an object
        header holds beside its own;
      - if [chunk] is not of the dataset's rank, or an extent is not in
        [[1, n]], [n] the dataset's extent, as for a scalar dataset or an
        axis of no element, or its chunks hold [2{^32}] bytes or more;
      - if an attribute takes more than the 65528 bytes of a message in an
        object header, an array its elements' bytes and strings 16 bytes
        each, their bytes in the global heap, as in ["Nx_io.Hdf5.encode: /:
        the attribute \"table\" takes 80048 bytes, over the 65528 of a
        message; store it as a dataset"]. *)

  (**/**)

  (* For the tests: the checksum of version-2 object headers, Jenkins' lookup3
     (hashlittle) of a string from the initial value [init] (default 0). *)

  val lookup3 : ?init:int -> string -> int
end

(** {1:audio Audio}

    An {e audio file} holds [n] samples of each of [c] channels, taken at a
    {e rate} of samples a second. Its samples load as an array of shape
    [[|n; c|]], a {e row} per instant, the channels of a row in the file's
    order. {!Audio.decode} reads WAV and FLAC files, recognised by their
    contents. A decoder reads the file's header and keeps its bytes;
    {!Audio.samples}, {!Audio.window} and {!Audio.blocks} read samples from it.

    {b Samples.} A sample takes [k] bytes: a WAV file's {e container}, or a FLAC
    file's bit depth rounded up to whole bytes. An integer sample decodes at
    [int16] for [k] of 2, [int32] for 3 and 4 and [int64] for 5 to 8; at
    [k = 1], at [uint8] from a WAV file, which stores it unsigned and offset by
    128, and at [int8] from a FLAC file, which stores it signed. A sample of [b]
    significant bits ({!Audio.bits}) lies in the top [b] bits of its element,
    and the bits below are zeros: a 24-bit sample [v] decodes as the [int32]
    [256 * v]. So an element's full scale is its dtype's, whatever the file's
    depth: [x /. 32768.] for [int16], [x /. 2{^31}] for [int32] and
    [(x - 128) /. 128.] for [uint8]. A float sample decodes at [float32] or
    [float64] as stored, unclipped, of full scale 1. An A-law or μ-law sample
    decodes at [int16] as the 13- or 14-bit value
    {{:https://www.itu.int/rec/T-REC-G.711-198811-I/en}ITU-T G.711} decodes it
    to.

    {b WAV.} A WAV file is a RIFF form [WAVE] of
    {{:https://www.mmsp.ece.mcgill.ca/Documents/AudioFormats/WAVE/Docs/riffmci.pdf}
     Multimedia Programming Interface and Data Specifications 1.0}: chunks, each
    an identifier, a 32-bit size and that many bytes, with a zero byte after an
    odd size. Its [fmt ] chunk states the coding and comes before the [data]
    chunk, which holds the rows in order, little-endian. A decoder reads PCM,
    IEEE float, A-law and μ-law data, plain or as
    {{:https://learn.microsoft.com/en-us/windows/win32/api/mmreg/ns-mmreg-waveformatextensible}
     WAVEFORMATEXTENSIBLE}, and the RF64 files of
    {{:https://tech.ebu.ch/docs/tech/tech3306v1_1.pdf}EBU Tech 3306}, whose
    [ds64] chunk states sizes past 4 GiB. A container is
    [nBlockAlign / nChannels] bytes, and a plain PCM file's must be its bits
    rounded up to bytes, as the specification states. Below a sample's valid
    bits its container holds zeros, as the specification states, and a read
    checks each sample whose valid bits are fewer than its container's. A
    decoder skips other chunks and reads nothing after [data]. A [data] size of
    [0xFFFFFFFF], which no valid RIFF file states and a writer that cannot seek
    back leaves, runs to the end of the file. On a little-endian host,
    {!Audio.samples} is a mapped value for PCM and float samples whose valid
    bits fill their containers of 1, 2, 4 or 8 bytes, aligned for their size,
    offset into the borrowed memory and address.

    {b FLAC.} A FLAC file is the stream of
    {{:https://www.rfc-editor.org/rfc/rfc9639}RFC 9639} in its own container:
    the [fLaC] marker, metadata blocks, STREAMINFO first, then {e frames}, each
    a block of rows coded on its own. A decoder reads every stream the RFC
    defines, of 4 to 32 bits and 1 to 8 channels, whose rate, channels and depth
    stay those of STREAMINFO. Decoding checks each frame's CRC-8 and CRC-16, its
    rate, channels, depth, block and frame sizes and number against STREAMINFO,
    and each sample against its depth. A read that decodes every frame from the
    first checks STREAMINFO's MD5 unless it is 0. A read from row [r] decodes
    from the last seek point at or before [r] whose frame names the point's row
    and rows, or else from the first frame, so in a file without a seek table it
    decodes every frame before [r]. Bytes after the frames of STREAMINFO's
    length are ignored, and a frame that runs past the length is [Error]. A
    length whose samples would take more than 2{^ 16} times the bytes after the
    metadata, more than any frame decodes to, is refused before anything is
    allocated.

    This reads a 16 kHz mono file as [float32] amplitudes, each the exact
    quotient by 32768:
    {[
    let ( let* ) = Result.bind in
    let* a = Nx_io_unix.load "speech.flac" Nx_io.Audio.decode in
    assert (Nx_io.Audio.rate a = 16000 && Nx_io.Audio.channels a = 1);
    let* x = Nx_io.Audio.samples a in
    let x = Nx.unpack Nx.int16 x in
    Ok (Nx.div_s (Nx.cast Nx.float32 x) 32768.)
    ]} *)

(** Audio files. *)
module Audio : sig
  type t
  (** The type for audio files. A value keeps the bytes it was decoded from, as
      a mapped value does: {b they must not change while it is reachable}. A
      value is immutable and may be shared between domains. *)

  val rate : t -> int
  (** [rate a] is [a]'s samples a second of each channel, as the file
      states it. It may be 0, which RFC 9639 allows for data not sampled in
      time. *)

  val length : t -> int
  (** [length a] is [n], the rows of [a]'s samples. *)

  val channels : t -> int
  (** [channels a] is [c], the columns of [a]'s samples. *)

  val bits : t -> int
  (** [bits a] is the significant bits of each of [a]'s samples, from 1 to
      the width of {!samples}'s dtype: a WAV file's valid bits, or its PCM
      bits without them, a FLAC file's depth, 13 for A-law, 14 for μ-law,
      and the dtype's width for floats. *)

  val channel_mask : t -> int
  (** [channel_mask a] is the speakers [a]'s channels feed, as
      WAVEFORMATEXTENSIBLE's channel mask states them: bit [k] for the
      speaker of position [k], 0 front left, 1 front right, 2 front centre,
      3 low frequency, 4 back left, 5 back right, 6 front left of centre,
      7 front right of centre, 8 back centre, 9 side left, 10 side right,
      11 top centre, 12 top front left, 13 top front centre, 14 top front
      right, 15 top back left, 16 top back centre, 17 top back right.
      Channel [i] feeds the speaker of the [i]-th lowest set bit of bits 0
      to 17, and a channel past them none.

      It is the mask the file states, a WAV file's [dwChannelMask] or a
      FLAC file's [WAVEFORMATEXTENSIBLE_CHANNEL_MASK] comment. Otherwise it
      is [0x4] for one channel and [0x3] for two; for a FLAC file of three
      to eight, the order of RFC 9639's section 9.1.3 with its surround
      channels at the sides, [0x7], [0x33], [0x607], [0x60F], [0x70F] and
      [0x63F]; and 0 for a WAV file of more than two, the same value as a
      stated 0. *)

  val samples : t -> (Nx.host Nx.packed, string) result
  (** [samples a] is [a]'s samples, of shape [[|length a; channels a|]] at the
      dtype {!section-audio} states. It is a mapped value where the section says
      so; otherwise each call reads or decodes the bytes again, into memory of
      its own.

      It is [Error] as {!section-errors} states, naming the row, if a sample has
      a set bit below its valid bits, and naming the frame by its first row and
      its byte for a FLAC file that breaks RFC 9639 or a check of
      {!section-audio}, and if the MD5 differs. *)

  val blocks :
    ?row:int -> t -> rows:int -> (Nx.host Nx.packed, string) result Seq.t
  (** [blocks ~row a ~rows] is [a]'s samples from row [row], cut into blocks of
      [rows] rows, the last shorter, each in memory of its own:
      [Nx.slice [R (row, min (row + rows) n)] (samples a)] first, for [n]
      [length a], and so on to [n]. [row] defaults to [0], and [row = n] gives
      no block. Forcing a WAV block reads its rows' bytes and no others. A FLAC
      block decodes from the frame the previous one ended in, so a pass decodes
      each frame once. Blocks from row 0 check the MD5 when they give the last
      block. The sequence may be forced again, which reads again.

      Raises [Invalid_argument] if [rows < 1] or [row] is not in \[[0];[n]\]. A
      block is [Error] as {!samples} is, for the bytes it reads, and ends the
      sequence. *)

  val window : t -> row:int -> rows:int -> (Nx.host Nx.packed, string) result
  (** [window a ~row ~rows] is rows [row] to [row + rows - 1] of [a]'s samples,
      of shape [[|rows; channels a|]], in memory of its own. It is the first
      block of [blocks ~row a ~rows], and for no row an empty array that reads
      nothing. It may return where {!samples} is [Error], for bytes it does not
      read.

      Raises [Invalid_argument] if [row] or [rows] is negative or the window
      ends past [length a]. It is [Error] as a block of {!blocks} is. *)

  val decode : name:string -> Rig.Buffer.t -> (t, string) result
  (** [decode ~name b] is the WAV or FLAC file of bytes [b], recognised by its
      contents. It reads the header and no sample, except that it decodes every
      frame of a FLAC file whose STREAMINFO states no length, to count its rows;
      such a file's frames must run to its end.

      It is [Error] as {!section-errors} states, and:
      - if the file is neither a RIFF or RF64 form [WAVE] nor a FLAC stream with
        its marker, such as a RIFX, Ogg FLAC or headerless FLAC file;
      - for a WAV file, if [fmt ] is missing, malformed, given twice or after
        [data], or states a coding the section does not read, no channel, a
        container its bits do not fit or valid bits of 0; if [data] is missing,
        ends past the file or holds part of a row, such as the size [0x80000000]
        that arecord leaves in a file it writes to a pipe and the size
        [0x7ffff000] that sox once left, which state more bytes than such a file
        holds; or if an RF64 file has no [ds64] chunk first, or a chunk ends
        past the file;
      - for a FLAC file, if STREAMINFO is missing, not first, given twice or
        states sizes RFC 9639 forbids, if a block ends past the file or is of
        type 127, if a seek table or a Vorbis comment is malformed or given
        twice, if the length is refused as {!section-audio} states, or, for a
        file without a length, where {!Audio.samples} is [Error]. *)

  val encode_wav :
    ?bits:int ->
    ?channel_mask:int ->
    rate:int ->
    ('v, 's, 'd) Nx.t ->
    sink ->
    unit
  (** [encode_wav ~rate x s] writes [x], of shape [[|n; c|]], to [s] as a WAV
      file of [c] channels at [rate], which {!decode} reads back as [x], [rate],
      [bits] and [channel_mask]. [uint8], [int16], [int32] and [int64] are
      written as PCM, [float32] and [float64] as IEEE float.
      - [bits] is the significant bits of an integer sample, the top ones of its
        element, whose others must be zero. The container is the fewest bytes
        that hold [bits] and load back at [x]'s dtype, so [~bits:24] writes an
        [int32] in three bytes. Defaults to the dtype's width.
      - [channel_mask] defaults to {!Audio.channel_mask}'s for a WAV file of [c]
        channels that states none.

      The [fmt ] chunk is WAVEFORMATEXTENSIBLE for more than two channels, PCM
      of more than 16 bits, [bits] other than its container's or a mask other
      than the default, and plain otherwise, with a [fact] chunk for floats. A
      [JUNK] chunk before [data] puts containers of 4 or 8 bytes at a multiple
      of their size, so a decoder maps them. The file is RF64 when a 32-bit size
      would reach [0xFFFFFFFF], and RIFF otherwise.

      Raises [Invalid_argument] if [x] does not have two axes, has no channel or
      a row of more than 65535 bytes, if WAV does not store its dtype, [int8]
      among them, since WAV stores 8-bit samples unsigned, if [rate] is not in
      \[[1];[2{^32} - 1]\] or its bytes a second are not below [2{^32}], if
      [bits] is not in \[[1]; width\] or is given for floats, or if
      [channel_mask] is negative or not below [2{^32}], before it writes; and,
      naming the row, if a sample has a set bit below [bits], once it has
      written the rows before. *)
end

(** {1:errors Errors}

    A decoder is [Error msg], [msg] starting with its [name], when its bytes
    break their format, as in ["w.npy: the file ends inside its header"], and
    for an array of a shape no layout holds (more than 32 axes, a negative
    extent, or extents other than 0 whose product exceeds 2{^ 53},
    {!Nx_array.Layout.max_numel}). The reads of the values it returns are
    [Error] the same way, as in ["l.tif: Compression (259) 5: ..."]. A read of
    the buffer that fails raises as the buffer raised it, as {!Rig.Buffer.copy}
    raises [Sys_error] for a file.

    A function raises [Invalid_argument] naming it for a value, a name or an
    argument its format cannot store, as in
    ["Nx_io.Npy.encode: npy has no bfloat16"]. An encoder also raises it for a
    value {!Nx.Repr.read} refuses: a traced value or a dead one. On a big-endian
    host the swap of a dead value's bytes raises first, naming its nx operation.
    A failed check pending on the value raises from the encoder as the check
    raised it, and so does what the sink raises.

    A mismatch between an archive and what is asked of it raises [Failure]
    naming the entry ({!Archive}), as do {!Gguf.info}, {!Pytorch.tensors} and
    {!Pytorch.find} for what their value does not hold. *)
