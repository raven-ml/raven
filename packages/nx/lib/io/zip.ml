(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC

  The zip subset npz files and PyTorch checkpoints use: stored and DEFLATE
  entries, data descriptors, UTF-8 names, and ZIP64 sizes and offsets.
  Archives over several disks are refused, and so is a read of an entry that
  is encrypted or of another method. Of the entries a caller does not read,
  only the records' bounds and agreement and the names' distinctness are
  checked, since a name is only an archive's key.
  ---------------------------------------------------------------------------*)

open Bigarray
module Crc32 = Lz.Crc32

type bytes = (int, int8_unsigned_elt, c_layout) Array1.t

(* The records' signatures and fixed lengths (APPNOTE, 4.3). *)
let local_signature = 0x04034b50
let local_length = 30
let descriptor_signature = 0x08074b50
let central_signature = 0x02014b50
let central_length = 46
let zip64_end_signature = 0x06064b50
let locator_signature = 0x07064b50
let locator_length = 20
let end_signature = 0x06054b50
let end_length = 22

(* A ZIP64 end record's size field counts its bytes past the signature and the
   field itself, 12 bytes: 44 without extensible data (4.3.14.1). *)
let zip64_end_size = 44

(* The values of a 16-bit and a 32-bit field that stand for a ZIP64 one, and the
   tag of the extra field that holds them (4.4.1.4, 4.5.3). *)
let marker16 = 0xffff
let marker32 = 0xffffffff
let zip64_tag = 0x0001

(* The flags a read accepts (4.4.4): the sizes in a descriptor after the data,
   a UTF-8 name and DEFLATE's two option bits; and encryption, which it
   refuses. *)
let descriptor_flag = 0x0008
let utf8_flag = 0x0800
let deflate_options = 0x0006
let encrypted_flag = 0x0001

(* The compression methods a read accepts (4.4.5). *)
let stored = 0
let deflated = 8

type record = {
  name : string;
  method_ : int;
  flags : int;
  crc32 : int;
  compressed_size : int;
  uncompressed_size : int;
  local_offset : int;
}

(* An entry is its central record and the offset of its data in the
   archive's bytes. *)
type entry = { record : record; data : int }

(* [file] is the archive's bytes on the host. [entries] are in the central
   directory's order, and [names] finds them by name. *)
type in_file = {
  file : Rig.Buffer.t;
  entries : entry list;
  names : (string, entry) Hashtbl.t;
}

(* One deflate encoder writes every entry's stream: after a stream ends it
   begins the next with the tables it has. *)
type out_file = {
  sink : Sink.t;
  mutable offset : int;
  mutable entries_rev : record list;
  deflate : Lz.Encoder.t Lazy.t;
}

let checked_add context a b =
  if a < 0 || b < 0 || a > max_int - b then
    Fail.malformedf "ZIP %s is too large" context;
  a + b

let byte data off =
  if off < 0 || off >= Array1.dim data then
    Fail.malformedf "truncated ZIP structure";
  Array1.unsafe_get data off

let u16 data off = byte data off lor (byte data (off + 1) lsl 8)
let u32 data off = u16 data off lor (u16 data (off + 2) lsl 16)

let u64 data off =
  let value = ref 0L in
  for i = 7 downto 0 do
    value :=
      Int64.logor
        (Int64.shift_left !value 8)
        (Int64.of_int (byte data (off + i)))
  done;
  if !value < 0L || !value > Int64.of_int max_int then
    Fail.malformedf "ZIP64 value exceeds the OCaml integer range";
  Int64.to_int !value

let signature data off expected =
  if u32 data off <> expected then
    Fail.malformedf "invalid ZIP signature at byte %d" off

let substring data off len =
  if off < 0 || len < 0 || off > Array1.dim data || len > Array1.dim data - off
  then Fail.malformedf "truncated ZIP string";
  String.init len (fun i -> Char.chr (Array1.unsafe_get data (off + i)))

let find_eocd data =
  let size = Array1.dim data in
  if size < end_length then
    Fail.malformedf "file is too short to be a ZIP archive";
  let first = max 0 (size - end_length - marker16) in
  let rec scan off =
    if off < first then
      Fail.malformedf "ZIP end-of-central-directory record not found"
    else if u32 data off = end_signature then
      let comment_len = u16 data (off + 20) in
      if off + end_length + comment_len = size then off else scan (off - 1)
    else scan (off - 1)
  in
  scan (size - end_length)

let zip64_directory data eocd =
  let locator = eocd - locator_length in
  if u32 data (locator + 4) <> 0 || u32 data (locator + 16) <> 1 then
    Fail.malformedf "multi-disk ZIP archives are unsupported";
  let record = u64 data (locator + 8) in
  signature data record zip64_end_signature;
  let record_size = u64 data (record + 4) in
  if
    record_size < zip64_end_size
    || record > Array1.dim data
    || record_size > Array1.dim data - record - 12
  then Fail.malformedf "truncated ZIP64 end record";
  if u32 data (record + 16) <> 0 || u32 data (record + 20) <> 0 then
    Fail.malformedf "multi-disk ZIP archives are unsupported";
  let entries_on_disk = u64 data (record + 24) in
  let entry_count = u64 data (record + 32) in
  if entries_on_disk <> entry_count then
    Fail.malformedf "split ZIP archives are unsupported";
  (entry_count, u64 data (record + 40), u64 data (record + 48))

let classic_directory data eocd =
  let disk = u16 data (eocd + 4) in
  let central_disk = u16 data (eocd + 6) in
  let entries_on_disk = u16 data (eocd + 8) in
  let entry_count = u16 data (eocd + 10) in
  if disk <> 0 || central_disk <> 0 || entries_on_disk <> entry_count then
    Fail.malformedf "multi-disk ZIP archives are unsupported";
  (entry_count, u32 data (eocd + 12), u32 data (eocd + 16))

let parse_zip64_extra data off len ~compressed ~uncompressed ~local_offset =
  let limit = checked_add "extra field" off len in
  if limit > Array1.dim data then Fail.malformedf "truncated ZIP extra field";
  let rec fields pos =
    if pos = limit then None
    else if pos > limit - 4 then Fail.malformedf "truncated ZIP extra field"
    else
      let tag = u16 data pos in
      let size = u16 data (pos + 2) in
      let payload = pos + 4 in
      if payload > limit || size > limit - payload then
        Fail.malformedf "truncated ZIP extra field";
      if tag = zip64_tag then Some (payload, size) else fields (payload + size)
  in
  match fields off with
  | None -> Fail.malformedf "missing ZIP64 extended information"
  | Some (pos, size) ->
      let cursor = ref pos in
      let remaining () = pos + size - !cursor in
      let take () =
        if remaining () < 8 then
          Fail.malformedf "truncated ZIP64 extended information";
        let value = u64 data !cursor in
        cursor := !cursor + 8;
        value
      in
      let field value = if value = marker32 then take () else value in
      let uncompressed = field uncompressed in
      let compressed = field compressed in
      let local_offset = field local_offset in
      (compressed, uncompressed, local_offset)

let parse_entries data ~count ~central_size ~central_offset =
  let size = Array1.dim data in
  if central_offset > size || central_size > size - central_offset then
    Fail.malformedf "ZIP central directory is out of bounds";
  if count > central_size / central_length then
    Fail.malformedf "ZIP entry count exceeds the central-directory size";
  let central_end = central_offset + central_size in
  let rec loop index off entries =
    if index = count then (
      if off <> central_end then
        Fail.malformedf "ZIP central-directory size mismatch";
      List.rev entries)
    else (
      if off > central_end - central_length then
        Fail.malformedf "truncated ZIP central directory";
      signature data off central_signature;
      let flags = u16 data (off + 8) in
      let method_ = u16 data (off + 10) in
      let crc32 = u32 data (off + 16) in
      let compressed32 = u32 data (off + 20) in
      let uncompressed32 = u32 data (off + 24) in
      let name_len = u16 data (off + 28) in
      let extra_len = u16 data (off + 30) in
      let comment_len = u16 data (off + 32) in
      if u16 data (off + 34) <> 0 then
        Fail.malformedf "multi-disk ZIP archives are unsupported";
      let local32 = u32 data (off + 42) in
      let variable =
        checked_add "central entry" name_len
          (checked_add "central entry" extra_len comment_len)
      in
      let next = checked_add "central entry" (off + central_length) variable in
      if next > central_end then Fail.malformedf "truncated ZIP central entry";
      let name = substring data (off + central_length) name_len in
      let extra_off = off + central_length + name_len in
      let compressed_size, uncompressed_size, local_offset =
        if
          compressed32 = marker32 || uncompressed32 = marker32
          || local32 = marker32
        then
          parse_zip64_extra data extra_off extra_len ~compressed:compressed32
            ~uncompressed:uncompressed32 ~local_offset:local32
        else (compressed32, uncompressed32, local32)
      in
      let entry =
        {
          name;
          method_;
          flags;
          crc32;
          compressed_size;
          uncompressed_size;
          local_offset;
        }
      in
      loop (index + 1) next (entry :: entries))
  in
  loop 0 central_offset []

(* [validate_local_entry data ~central_offset entry] is the offset of [entry]'s
   data and the end of its record, data and descriptor included, once its local
   header is checked against [entry]. *)
let validate_local_entry data ~central_offset entry =
  let off = entry.local_offset in
  if off < 0 || off > central_offset - local_length then
    Fail.malformedf "ZIP local header for %S is out of bounds" entry.name;
  signature data off local_signature;
  let flags = u16 data (off + 6) in
  let method_code = u16 data (off + 8) in
  if flags <> entry.flags || method_code <> entry.method_ then
    Fail.malformedf "ZIP local header disagrees with central entry %S"
      entry.name;
  let name_len = u16 data (off + 26) in
  let extra_len = u16 data (off + 28) in
  let payload =
    checked_add "local entry" (off + local_length) (name_len + extra_len)
  in
  if
    payload > central_offset || entry.compressed_size > central_offset - payload
  then Fail.malformedf "ZIP entry %S overlaps the central directory" entry.name;
  let local_name = substring data (off + local_length) name_len in
  if not (String.equal local_name entry.name) then
    Fail.malformedf "ZIP local filename disagrees with central entry %S"
      entry.name;
  let compressed32 = u32 data (off + 18) in
  let uncompressed32 = u32 data (off + 22) in
  let data_end = payload + entry.compressed_size in
  if flags land descriptor_flag = 0 then (
    let local_compressed, local_uncompressed, _ =
      if compressed32 = marker32 || uncompressed32 = marker32 then
        parse_zip64_extra data
          (off + local_length + name_len)
          extra_len ~compressed:compressed32 ~uncompressed:uncompressed32
          ~local_offset:0
      else (compressed32, uncompressed32, 0)
    in
    if
      u32 data (off + 14) <> entry.crc32
      || local_compressed <> entry.compressed_size
      || local_uncompressed <> entry.uncompressed_size
    then
      Fail.malformedf "ZIP local metadata disagrees with central entry %S"
        entry.name;
    (payload, data_end))
  else
    (* A descriptor's sizes take 4 or 8 bytes each (4.3.9.2), and writers differ
       on which: torch writes 8 whenever the local header has a ZIP64 field,
       Java from 0xFFFFFFFF bytes on and Go past them, with no field. So each
       width is tried, after the signature and without it (4.3.9.3), and the
       descriptor is the first reading that states the central record's
       CRC-32 and sizes. A reading at the wrong width agrees only where it
       states the same sizes, as for an empty entry: the data stays where it
       is, and only the record's end moves. *)
    let descriptor at width =
      let finish = at + 4 + (2 * width) in
      let size off v =
        if width = 4 then u32 data off = v
        else u32 data off = v land marker32 && u32 data (off + 4) = v lsr 32
      in
      if
        finish <= central_offset
        && u32 data at = entry.crc32
        && size (at + 4) entry.compressed_size
        && size (at + 4 + width) entry.uncompressed_size
      then Some finish
      else None
    in
    let signed =
      data_end <= central_offset - 4
      && u32 data data_end = descriptor_signature
    in
    let starts = if signed then [ data_end + 4; data_end ] else [ data_end ] in
    let readings = List.concat_map (fun at -> [ (at, 8); (at, 4) ]) starts in
    match List.find_map (fun (at, width) -> descriptor at width) readings with
    | Some finish -> (payload, finish)
    | None -> Fail.malformedf "invalid ZIP data descriptor for %S" entry.name

(* [locate data ~central_offset records] is the entry of each of [records], and
   each by its name, once their names are found distinct and their local records
   disjoint. *)
let locate data ~central_offset records =
  let names = Hashtbl.create ~random:true (List.length records) in
  let located =
    List.map
      (fun record ->
        if Hashtbl.mem names record.name then
          Fail.malformedf "duplicate ZIP entry %S" record.name;
        let data, finish = validate_local_entry data ~central_offset record in
        let entry = { record; data } in
        Hashtbl.add names record.name entry;
        (entry, finish))
      records
  in
  let spans =
    List.map (fun (e, finish) -> (e.record.local_offset, finish)) located
    |> List.sort (fun (left, _) (right, _) -> Int.compare left right)
  in
  let rec disjoint previous_end = function
    | [] -> ()
    | (start, finish) :: rest ->
        if start < previous_end then
          Fail.malformedf "overlapping ZIP local records";
        disjoint finish rest
  in
  disjoint 0 spans;
  (List.map fst located, names)

let open_in file =
  let file = Storage.host file in
  Storage.read file @@ fun data ->
  let eocd = find_eocd data in
  (* A ZIP64 end record's locator lies just before the end record. Without one,
     the classic fields hold their values, at their marker values too: Python's
     zipfile writes an archive of 65535 entries so. *)
  let count, central_size, central_offset =
    if
      eocd >= locator_length
      && u32 data (eocd - locator_length) = locator_signature
    then zip64_directory data eocd
    else classic_directory data eocd
  in
  if central_offset > eocd || central_size > eocd - central_offset then
    Fail.malformedf "ZIP central directory overlaps its end record";
  let records = parse_entries data ~count ~central_size ~central_offset in
  let entries, names = locate data ~central_offset records in
  { file; entries; names }

let entries archive = archive.entries
let find archive name = Hashtbl.find_opt archive.names name
let name e = e.record.name

type data = Stored of Rig.Buffer.t | Inflated of Rig.Buffer.t

(* [check r] fails unless the entry [r] is stored or deflated, with no flag but
   a data descriptor, UTF-8 and DEFLATE's options, and of a size its bytes can
   hold. *)
let check r =
  if r.flags land encrypted_flag <> 0 then
    Fail.malformedf "ZIP entry %S is encrypted" r.name;
  if r.method_ <> stored && r.method_ <> deflated then
    Fail.malformedf "ZIP entry %S: compression method %d" r.name r.method_;
  let allowed_flags = descriptor_flag lor utf8_flag lor deflate_options in
  if r.flags land lnot allowed_flags <> 0 then
    Fail.malformedf "ZIP entry %S: flags 0x%04x" r.name r.flags;
  if r.method_ = stored && r.compressed_size <> r.uncompressed_size then
    Fail.malformedf "stored ZIP entry %S has inconsistent sizes" r.name;
  (* Deflate expands at most 1032 times: 258 bytes from two bits. The product
     cannot wrap: the compressed bytes lie in the file. *)
  if r.uncompressed_size > 1032 * r.compressed_size then
    Fail.malformedf
      "ZIP entry %S declares more data than its DEFLATE data holds" r.name

let size { record = r; _ } =
  check r;
  r.uncompressed_size

(* A writer that computes no CRC-32 states 0, as PyTorch's does when told to
   compute none: such an entry is read unchecked. *)
let check_crc r (bytes : bytes) =
  if r.crc32 <> 0 && Crc32.bigbytes bytes <> r.crc32 then
    Fail.malformedf "CRC-32 mismatch in ZIP entry %S" r.name

let inflate r (src : bytes) =
  let len = r.compressed_size in
  let size = r.uncompressed_size in
  let inflated = Array1.create int8_unsigned c_layout size in
  (* The DEFLATE data decodes into the declared size and ends at the declared
     compressed size. *)
  (match Lz.Deflate.decode src inflated with
  | Ok { Lz.produced; _ } when produced <> size ->
      Fail.malformedf
        "invalid DEFLATE data in ZIP entry %S: %d bytes, %d declared" r.name
        produced size
  | Ok { Lz.consumed; _ } when consumed <> len ->
      Fail.malformedf
        "invalid DEFLATE data in ZIP entry %S: %d bytes after its end" r.name
        (len - consumed)
  | Ok _ -> ()
  | Error e ->
      Fail.malformedf "invalid DEFLATE data in ZIP entry %S: %s" r.name
        (Format.asprintf "%a" Lz.pp_error e));
  inflated

let read archive { record = r; data = off } =
  check r;
  let len = r.compressed_size in
  Storage.read archive.file @@ fun data ->
  let src = Array1.sub data off len in
  if r.method_ = stored then (
    check_crc r src;
    Stored (Rig.Buffer.view archive.file ~first:off ~length:len))
  else
    let inflated = inflate r src in
    check_crc r inflated;
    Inflated (Rig.Buffer.of_bigarray inflated)

let npy_suffix = ".npy"

(* [le n value] is the [n] bytes of [value], little-endian. *)
let le n value =
  String.init n (fun i -> Char.chr ((value lsr (8 * i)) land 0xff))

let le16 = le 2
let le32 = le 4
let le64 = le 8

let add_offset archive amount =
  archive.offset <- checked_add "output" archive.offset amount

let write_string archive s =
  Sink.string archive.sink s;
  add_offset archive (String.length s)

let open_out sink =
  { sink; offset = 0; entries_rev = []; deflate = lazy (Lz.Deflate.encoder ()) }

(* The encoder's quota: one step takes a sample whole and ends its stream. *)
let sample_size = 64 * 1024

(* Copies the first [n] bytes of [s], an npy header, to [b]. *)
let blit_header s b n =
  for i = 0 to n - 1 do
    Array1.unsafe_set b i (Char.code (String.unsafe_get s i))
  done

let bytes_of_string s =
  let b = Array1.create int8_unsigned c_layout (String.length s) in
  blit_header s b (String.length s);
  b

(* The first [n] bytes of [header] followed by [data]. *)
let prefix header (data : bytes) n =
  let from_header = Int.min n (String.length header) in
  let from_data = n - from_header in
  let b = Array1.create int8_unsigned c_layout n in
  blit_header header b from_header;
  Array1.blit
    (Array1.sub data 0 from_data)
    (Array1.sub b from_header from_data);
  b

(* How an entry's bytes are written: as they are, as the DEFLATE data already
   made of them, or deflated while they are written. *)
type writing = Stored | Deflated of bytes | Deflating

(* An entry is deflated when deflate shrinks its first 64 KiB. Where those are
   the whole entry, their stream is the entry's, which spares encoding them
   again. *)
let writing archive header (data : bytes) =
  let size = String.length header + Array1.dim data in
  let n = Int.min sample_size size in
  let w = ref Stored in
  let sample run =
    let k = Array1.dim run in
    if k >= n then ()
    else if n < size then w := Deflating
    else begin
      let b = Array1.create int8_unsigned c_layout k in
      Array1.blit run b;
      w := Deflated b
    end
  in
  let e = Lazy.force archive.deflate in
  match Lz.Encoder.step e ~last:true (prefix header data n) sample with
  | Lz.Done _ -> !w
  | Lz.More _ -> invalid_arg "Zip.writing: a sample past the encoder's quota"

(* Writes [header] and [data] to the archive as [w] says. Returns their CRC-32
   and their size as written. *)
let write_entry archive w header (data : bytes) =
  let size = Array1.dim data in
  let crc = Crc32.bigbytes ~crc:(Crc32.string header) data in
  match w with
  | Stored ->
      Sink.string archive.sink header;
      archive.sink data;
      (crc, String.length header + size)
  | Deflated deflated ->
      archive.sink deflated;
      (crc, Array1.dim deflated)
  | Deflating ->
      (* The header and the data are two steps of one stream, whose runs are
         written as they come. *)
      let e = Lazy.force archive.deflate in
      let written = ref 0 in
      let out run =
        archive.sink run;
        written := !written + Array1.dim run
      in
      let rec push ~last src pos =
        let n = Array1.dim src - pos in
        match Lz.Encoder.step e ~last (Array1.sub src pos n) out with
        | Lz.More k when k < n -> push ~last src (pos + k)
        | Lz.More _ | Lz.Done _ -> ()
      in
      push ~last:false (bytes_of_string header) 0;
      push ~last:true data 0;
      (crc, !written)

(* The longest name of an entry, whose length is a 16-bit field (4.4.10). *)
let max_name = 0xffff

let valid_name name =
  let length = String.length name in
  length > 0
  && length + String.length npy_suffix <= max_name
  && String.is_valid_utf_8 name
  && name.[0] <> '/'
  && (not (String.contains name '\\'))
  && (not (String.contains name '\x00'))
  && (not (length >= 2 && name.[1] = ':'))
  && List.for_all
       (fun component ->
         component <> "" && component <> "." && component <> "..")
       (String.split_on_char '/' name)

(* Every entry has ZIP64 sizes and offset: its local header is written before
   its sizes are known, and no reader takes a 32-bit field of its central record
   at its marker value for the value itself. ZIP64 needs version 4.5 (4.4.3),
   and the writer states itself as UNIX, version 3.0 (4.4.2). *)
let zip64_version = 45
let made_by = 0x031e

let add_npy archive name header (data : bytes) =
  let filename = name ^ npy_suffix in
  let w = writing archive header data in
  let method_ =
    match w with Stored -> stored | Deflated _ | Deflating -> deflated
  in
  let uncompressed_size =
    checked_add "NPY entry" (String.length header) (Array1.dim data)
  in
  let local_offset = archive.offset in
  let flags = descriptor_flag lor utf8_flag in
  (* The sizes follow the data, in its descriptor: the local header's ZIP64
     field holds zeros in their place. *)
  let sizes = le64 0 ^ le64 0 in
  let extra = le16 zip64_tag ^ le16 (String.length sizes) ^ sizes in
  write_string archive
    (le32 local_signature ^ le16 zip64_version ^ le16 flags ^ le16 method_
   ^ le16 0 ^ le16 0 ^ le32 0 ^ le32 marker32 ^ le32 marker32
    ^ le16 (String.length filename)
    ^ le16 (String.length extra)
    ^ filename ^ extra);
  let crc32, compressed_size = write_entry archive w header data in
  add_offset archive compressed_size;
  write_string archive
    (le32 descriptor_signature ^ le32 crc32 ^ le64 compressed_size
   ^ le64 uncompressed_size);
  let entry =
    {
      name = filename;
      method_;
      flags;
      crc32;
      compressed_size;
      uncompressed_size;
      local_offset;
    }
  in
  archive.entries_rev <- entry :: archive.entries_rev

let central_record entry =
  let extra =
    le64 entry.uncompressed_size
    ^ le64 entry.compressed_size ^ le64 entry.local_offset
  in
  le32 central_signature ^ le16 made_by ^ le16 zip64_version ^ le16 entry.flags
  ^ le16 entry.method_ ^ le16 0 ^ le16 0 ^ le32 entry.crc32 ^ le32 marker32
  ^ le32 marker32
  ^ le16 (String.length entry.name)
  ^ le16 (4 + String.length extra)
  ^ le16 0 ^ le16 0 ^ le16 0 ^ le32 0 ^ le32 marker32 ^ entry.name
  ^ le16 zip64_tag
  ^ le16 (String.length extra)
  ^ extra

let close_out archive =
  let central_offset = archive.offset in
  List.iter
    (fun entry -> write_string archive (central_record entry))
    (List.rev archive.entries_rev);
  let central_size = archive.offset - central_offset in
  let count = List.length archive.entries_rev in
  (* The end record holds each value that fits its field, and the marker
     otherwise, or where the value is the marker's: a ZIP64 end record then
     states them all. An archive of no entry is the end record alone (4.3.1). *)
  if count >= marker16 || Int.max central_size central_offset >= marker32 then begin
    let zip64_end = archive.offset in
    write_string archive
      (le32 zip64_end_signature ^ le64 zip64_end_size ^ le16 made_by
     ^ le16 zip64_version ^ le32 0 ^ le32 0 ^ le64 count ^ le64 count
     ^ le64 central_size ^ le64 central_offset);
    write_string archive
      (le32 locator_signature ^ le32 0 ^ le64 zip64_end ^ le32 1)
  end;
  let count = Int.min count marker16 in
  write_string archive
    (le32 end_signature ^ le16 0 ^ le16 0 ^ le16 count ^ le16 count
    ^ le32 (Int.min central_size marker32)
    ^ le32 (Int.min central_offset marker32)
    ^ le16 0)
