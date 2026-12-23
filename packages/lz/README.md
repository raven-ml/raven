# lz

lz compresses and decompresses bytes from OCaml: deflate with its zlib and
gzip wrappers, Zstandard, LZ4 and Snappy. It also decodes TIFF's LZW and
LZF, and computes CRC-32. Its formats are written in C inside the library
and depend on nothing outside the OCaml distribution, so a program needs
no system zlib or libzstd.

Its calls work on byte bigarrays. A program decodes a whole buffer into a
destination it sizes. For deflate, zlib, gzip and Zstandard it may also
decode and encode in steps, which lend each step's output from the
decoder's or encoder's memory. A failed decode returns the reason and the
offset of the first input byte of what is wrong, or the input's length
when the input ends too soon.

## A first program

This program compresses a thousand rows with Zstandard and decompresses
them into a destination of the rows' length:

```ocaml {.run}
#require "lz"
```

```ocaml {.run}
let () =
  let text = String.concat "" (List.init 1000 (Printf.sprintf "row %d\n")) in
  let zst = Lz.Zstd.encode_string text in
  let src =
    Bigarray.Array1.init Bigarray.int8_unsigned Bigarray.c_layout
      (String.length zst) (fun i -> Char.code zst.[i])
  in
  let dst =
    Bigarray.Array1.create Bigarray.int8_unsigned Bigarray.c_layout
      (String.length text)
  in
  match Lz.Zstd.decode src dst with
  | Ok { produced; _ } ->
      Printf.printf "%d bytes, %d of zstd, %d decoded\n"
        (String.length text) (String.length zst) produced
  | Error e -> Format.printf "%a@." Lz.pp_error e
```

```output
7890 bytes, 736 of zstd, 7890 decoded
```

The destination holds exactly the decoded size, which a real program
learns from the container that holds the stream. A stream that decodes to
more is an error, `Too_long`, and the decode allocates no buffer of its own
(the Decoding section of [`lz.mli`](lib/lz.mli)).

## Formats

| Format | Module | For |
|---|---|---|
| Raw deflate | `Lz.Deflate` | ZIP entries, and containers that frame deflate themselves |
| Zlib | `Lz.Zlib` | PNG images, PDF streams |
| Gzip | `Lz.Gzip` | `.gz` files and HTTP bodies |
| Zstandard | `Lz.Zstd` | `.zst` files, Parquet pages, and data of your own |
| LZ4 frames | `Lz.Lz4.Frame` | frames whose decoded size, or a bound on it, the program knows |
| LZ4 blocks | `Lz.Lz4.Block` | blocks inside a container |
| Snappy blocks | `Lz.Snappy` | blocks inside a container, such as Parquet pages |
| TIFF's LZW, decode only | `Lz.Lzw` | the strips and tiles of TIFF images |
| LZF blocks, decode only | `Lz.Lzf` | the chunks of HDF5 files h5py compresses |
| CRC-32 | `Lz.Crc32` | the checksum of gzip, PNG and ZIP |

Deflate, zlib, gzip and Zstandard also have decoders and encoders that
take their input in steps. `lz.bytesrw`, built where bytesrw is
installed, wraps them as bytesrw filters.

lz declines dictionaries, zlib's preset ones and Zstandard's and LZ4's,
LZ4's legacy frame, and LZW codes least significant bit first. It has no
LZW or LZF encoder, Snappy framing format, xz, bzip2 or Brotli. Its
encoders have no flush: the last entries of a log or an event stream
written through one, up to about 300 KiB of them, reach the reader only
once more arrive or the stream ends.

## Where next

- [The guide](doc/index.md) installs lz and explains each call of a first
  program. Its pages work through whole buffers, decoding and encoding in
  steps, errors and untrusted input, and the choice of a format.
- The interfaces state every rule: [`lz.mli`](lib/lz.mli), then
  [`lz_bytesrw.mli`](lib/bytesrw/lz_bytesrw.mli).
- [The examples](examples/README.md) teach one idea each.
- [The benches](bench/README.md) time lz on three corpora of their own, and
  [lz against the vendors](bench/README.md#lz-against-the-vendors) compares
  each format's decode and encode with libdeflate, zstd, lz4 and snappy.

<!-- quill 26c9907eede270c864a387a74d00c3cc -->
