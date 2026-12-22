(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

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
  | String of string
  | Array of value array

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

type tensor_info = { dtype : dtype; shape : int array }

(* [name] is the name the file was decoded under: it starts what [join] says of
   the file. *)
type t = {
  name : string;
  version : int;
  metadata : (string * value) list;
  tensors : Nx.host Archive.t;
  infos : (string, tensor_info) Hashtbl.t;
}

module B = Rig.Buffer
module D = Nx_array.Dtype
module A = Bigarray.Array1

let magic = "GGUF"

(* A file's alignment without a [general.alignment] key. *)
let default_alignment = 32

(* The magic, the version and the two counts. *)
let min_header = 24

(* Tensor types *)

(* How a tensor type stores elements: as an nx dtype, or in blocks of [elements]
   elements and [bytes] bytes. *)
type storage = Scalar of D.any | Blocks of { elements : int; bytes : int }

(* The tags of ggml's [ggml_type]. The gaps are types since removed. *)
let dtype_of_tag = function
  | 0 -> F32
  | 1 -> F16
  | 2 -> Q4_0
  | 3 -> Q4_1
  | 6 -> Q5_0
  | 7 -> Q5_1
  | 8 -> Q8_0
  | 9 -> Q8_1
  | 10 -> Q2_K
  | 11 -> Q3_K
  | 12 -> Q4_K
  | 13 -> Q5_K
  | 14 -> Q6_K
  | 15 -> Q8_K
  | 16 -> IQ2_XXS
  | 17 -> IQ2_XS
  | 18 -> IQ3_XXS
  | 19 -> IQ1_S
  | 20 -> IQ4_NL
  | 21 -> IQ3_S
  | 22 -> IQ2_S
  | 23 -> IQ4_XS
  | 24 -> I8
  | 25 -> I16
  | 26 -> I32
  | 27 -> I64
  | 28 -> F64
  | 29 -> IQ1_M
  | 30 -> BF16
  | 34 -> TQ1_0
  | 35 -> TQ2_0
  | 39 -> MXFP4
  | 40 -> NVFP4
  | 41 -> Q1_0
  | 42 -> Q2_0
  | 43 -> F8_E4M3
  | 143 -> PTQ1_0
  | tag -> Fail.malformedf "tensor type %d is unknown" tag

(* The block sizes are those of ggml's block structures: a Q8_0 block is a
   float16 scale and 32 int8 values, 34 bytes for 32 elements. *)
let storage = function
  | F32 -> Scalar (D.Any D.Float32)
  | F16 -> Scalar (D.Any D.Float16)
  | BF16 -> Scalar (D.Any D.Bfloat16)
  | F64 -> Scalar (D.Any D.Float64)
  | I8 -> Scalar (D.Any D.Int8)
  | I16 -> Scalar (D.Any D.Int16)
  | I32 -> Scalar (D.Any D.Int32)
  | I64 -> Scalar (D.Any D.Int64)
  | F8_E4M3 -> Scalar (D.Any D.Float8_e4m3fn)
  | Q4_0 -> Blocks { elements = 32; bytes = 18 }
  | Q4_1 -> Blocks { elements = 32; bytes = 20 }
  | Q5_0 -> Blocks { elements = 32; bytes = 22 }
  | Q5_1 -> Blocks { elements = 32; bytes = 24 }
  | Q8_0 -> Blocks { elements = 32; bytes = 34 }
  | Q8_1 -> Blocks { elements = 32; bytes = 36 }
  | Q2_K -> Blocks { elements = 256; bytes = 84 }
  | Q3_K -> Blocks { elements = 256; bytes = 110 }
  | Q4_K -> Blocks { elements = 256; bytes = 144 }
  | Q5_K -> Blocks { elements = 256; bytes = 176 }
  | Q6_K -> Blocks { elements = 256; bytes = 210 }
  | Q8_K -> Blocks { elements = 256; bytes = 292 }
  | IQ2_XXS -> Blocks { elements = 256; bytes = 66 }
  | IQ2_XS -> Blocks { elements = 256; bytes = 74 }
  | IQ3_XXS -> Blocks { elements = 256; bytes = 98 }
  | IQ1_S -> Blocks { elements = 256; bytes = 50 }
  | IQ4_NL -> Blocks { elements = 32; bytes = 18 }
  | IQ3_S -> Blocks { elements = 256; bytes = 110 }
  | IQ2_S -> Blocks { elements = 256; bytes = 82 }
  | IQ4_XS -> Blocks { elements = 256; bytes = 136 }
  | IQ1_M -> Blocks { elements = 256; bytes = 56 }
  | TQ1_0 -> Blocks { elements = 256; bytes = 54 }
  | TQ2_0 -> Blocks { elements = 256; bytes = 66 }
  | MXFP4 -> Blocks { elements = 32; bytes = 17 }
  | NVFP4 -> Blocks { elements = 64; bytes = 36 }
  | Q1_0 -> Blocks { elements = 128; bytes = 18 }
  | Q2_0 -> Blocks { elements = 64; bytes = 18 }
  | PTQ1_0 -> Blocks { elements = 128; bytes = 28 }

(* Header decoding *)

(* The header's bytes and the position of the next one. *)
type cursor = {
  bytes : (int, Bigarray.int8_unsigned_elt, Bigarray.c_layout) A.t;
  mutable pos : int;
}

let remaining c = A.dim c.bytes - c.pos

(* [need c n] fails unless [n] bytes are left. Each item a count counts takes a
   byte at least, so this also bounds what a count allocates. *)
let need c n =
  if n > remaining c then
    Fail.malformedf "the file ends at byte %d, inside its header"
      (A.dim c.bytes)

(* The unsigned little-endian integer of the next [n <= 4] bytes. *)
let uint c n =
  need c n;
  let v = ref 0 in
  for i = n - 1 downto 0 do
    v := (!v lsl 8) lor A.unsafe_get c.bytes (c.pos + i)
  done;
  c.pos <- c.pos + n;
  !v

let sint c n =
  let shift = Sys.int_size - (8 * n) in
  (uint c n lsl shift) asr shift

let int64 c =
  let low = uint c 4 in
  let high = uint c 4 in
  Int64.logor (Int64.shift_left (Int64.of_int high) 32) (Int64.of_int low)

(* A uint64 length or count, of at most [remaining c] items. *)
let count c =
  let pos = c.pos in
  let n = int64 c in
  if Int64.compare n 0L < 0 || Int64.compare n (Int64.of_int (remaining c)) > 0
  then Fail.malformedf "the count %Lu at byte %d exceeds the header" n pos;
  Int64.to_int n

(* A uint64 dimension or offset. *)
let size c =
  let pos = c.pos in
  let n = int64 c in
  if Int64.compare n 0L < 0 || Int64.compare n (Int64.of_int max_int) > 0 then
    Fail.malformedf "the size %Lu at byte %d is too large" n pos;
  Int64.to_int n

(* The next [n] bytes. *)
let chars c n =
  need c n;
  let at i = Char.unsafe_chr (A.unsafe_get c.bytes (c.pos + i)) in
  let s = String.init n at in
  c.pos <- c.pos + n;
  s

let string c = chars c (count c)

(* The tags of the specification's [gguf_metadata_value_type]. *)
let array_tag = 9

let scalar c tag =
  match tag with
  | 0 -> Uint8 (uint c 1)
  | 1 -> Int8 (sint c 1)
  | 2 -> Uint16 (uint c 2)
  | 3 -> Int16 (sint c 2)
  | 4 -> Uint32 (uint c 4)
  | 5 -> Int32 (sint c 4)
  | 6 -> Float32 (Int32.float_of_bits (Int32.of_int (uint c 4)))
  | 7 -> (
      match uint c 1 with
      | 0 -> Bool false
      | 1 -> Bool true
      | b -> Fail.malformedf "the bool at byte %d is %d" (c.pos - 1) b)
  | 8 -> String (string c)
  | 10 -> Uint64 (int64 c)
  | 11 -> Int64 (int64 c)
  | 12 -> Float64 (Int64.float_of_bits (int64 c))
  | tag -> Fail.malformedf "value type %d is unknown" tag

(* An array being read: its elements' tag, how many are left, and those read,
   last first. *)
type pending = { tag : int; mutable left : int; mutable items : value list }

let start c =
  let tag = uint c 4 in
  if tag > 12 then Fail.malformedf "value type %d is unknown" tag;
  { tag; left = count c; items = [] }

(* Arrays nest to any depth the file holds, so nested arrays are read with a
   stack of their own rather than OCaml's, which a file could exhaust. *)
let value c tag =
  if tag <> array_tag then scalar c tag
  else
    let stack = Stack.create () in
    Stack.push (start c) stack;
    let rec loop () =
      let a = Stack.top stack in
      if a.left = 0 then begin
        ignore (Stack.pop stack);
        let v = Array (Array.of_list (List.rev a.items)) in
        match Stack.top_opt stack with
        | None -> v
        | Some parent ->
            parent.items <- v :: parent.items;
            parent.left <- parent.left - 1;
            loop ()
      end
      else if a.tag = array_tag then begin
        Stack.push (start c) stack;
        loop ()
      end
      else begin
        a.items <- scalar c a.tag :: a.items;
        a.left <- a.left - 1;
        loop ()
      end
    in
    loop ()

let version c =
  match uint c 4 with
  | (2 | 3) as v -> v
  | v ->
      let swapped =
        ((v land 0xff) lsl 24)
        lor ((v land 0xff00) lsl 8)
        lor ((v lsr 8) land 0xff00)
        lor (v lsr 24)
      in
      if swapped >= 1 && swapped <= 3 then
        Fail.malformed "the file is big-endian, which is not supported";
      Fail.malformedf "version %d is not supported, only 2 and 3" v

let alignment metadata =
  match List.assoc_opt "general.alignment" metadata with
  | None -> default_alignment
  | Some (Uint32 a) when a > 0 && a land (a - 1) = 0 -> a
  | Some (Uint32 a) ->
      Fail.malformedf "the alignment %d is not a power of two" a
  | Some _ -> Fail.malformed "general.alignment is not a uint32"

let metadata c n =
  let keys = Hashtbl.create n in
  let kv _ =
    let key = string c in
    if Hashtbl.mem keys key then Fail.malformedf "the key %S is given twice" key;
    Hashtbl.add keys key ();
    let tag = uint c 4 in
    (key, value c tag)
  in
  Array.to_list (Array.init n kv)

(* A tensor's name, type, dimensions in file order and offset. *)
let tensor_info c =
  let name = string c in
  let rank = uint c 4 in
  need c rank;
  let dims = Array.init rank (fun _ -> size c) in
  let dtype = dtype_of_tag (uint c 4) in
  let offset = size c in
  (name, dtype, dims, offset)

(* Tensors *)

(* The dtype, the shape and the size in bytes of tensor [name] of logical
   [shape] as nx loads it. A block format's rows, along the last axis, are their
   bytes, and a 0-d tensor's one element is a row no block holds. [shape] is a
   layout's, so no product here overflows. A block may take more bytes than it
   has elements, so a layout of those may still refuse them. *)
let layout name dtype shape =
  match storage dtype with
  | Scalar (D.Any dt) ->
      (D.Any dt, shape, Array.fold_left ( * ) (D.bits dt / 8) shape)
  | Blocks { elements; bytes } ->
      let rank = Array.length shape in
      let row = if rank = 0 then 1 else shape.(rank - 1) in
      if row mod elements <> 0 then
        Fail.malformedf "tensor %S has rows of %d elements, not of blocks of %d"
          name row elements;
      let stored = Array.copy shape in
      stored.(rank - 1) <- row / elements * bytes;
      (D.Any D.Uint8, stored, Array.fold_left ( * ) 1 stored)

(* Each tensor's data starts where the data before it ends, padded to the
   alignment, and the first's at [data_start]. ggml's reader, gguf.cpp, refuses
   any other offset. So no two tensors share bytes, and all take no more than
   the file. *)
let read_tensors file ~data_start ~alignment infos =
  let file_len = B.length file in
  let by_name = Hashtbl.create (Array.length infos) in
  let tensor next (name, dtype, dims, offset) =
    if name = "" then Fail.malformed "a tensor has an empty name";
    if Hashtbl.mem by_name name then
      Fail.malformedf "tensor %S is named twice" name;
    if offset <> next then
      Fail.malformedf
        "tensor %S is at offset %d, not at %d, the first aligned one after the \
         data before it"
        name offset next;
    let shape = Array.of_list (List.rev (Array.to_list dims)) in
    let check shape =
      Option.iter
        (Fail.malformedf "tensor %S: %s" name)
        (Nx_array.Layout.refusal (Iarray.of_array shape))
    in
    check shape;
    let dt, stored, len = layout name dtype shape in
    check stored;
    if offset > file_len - data_start || len > file_len - data_start - offset
    then Fail.malformedf "the file ends before tensor %S's data" name;
    let b = B.view file ~first:(data_start + offset) ~length:len in
    let layout = Nx_array.Layout.contiguous (Iarray.of_array stored) in
    Hashtbl.add by_name name { dtype; shape };
    let next = (offset + len + alignment - 1) / alignment * alignment in
    (next, (name, Storage.value ~big:false b dt layout))
  in
  let _, tensors = List.fold_left_map tensor 0 (Array.to_list infos) in
  (Archive.of_list tensors, by_name)

let read name file =
  let file_len = B.length file in
  if file_len < min_header then
    Fail.malformedf "%d bytes is too short for a GGUF file" file_len;
  let pages = Storage.host file in
  let header =
    Storage.read pages @@ fun bytes ->
    let c = { bytes; pos = 0 } in
    if chars c 4 <> magic then
      Fail.malformed "the file does not start with GGUF";
    let version = version c in
    let n_tensors = count c in
    let n_kv = count c in
    let metadata = metadata c n_kv in
    let alignment = alignment metadata in
    let infos = Array.init n_tensors (fun _ -> tensor_info c) in
    let data_start = (c.pos + alignment - 1) / alignment * alignment in
    (version, metadata, alignment, infos, data_start)
  in
  let version, metadata, alignment, infos, data_start = header in
  let tensors, infos = read_tensors pages ~data_start ~alignment infos in
  { name; version; metadata; tensors; infos }

(* Contents *)

let version g = g.version
let metadata g = g.metadata
let tensors g = g.tensors

let import ?unread f g =
  Archive.import ?unread (fun tensors -> f { g with tensors }) g.tensors

let info name g =
  match Hashtbl.find_opt g.infos name with
  | Some info -> info
  | None -> Fail.failf "Nx_io.Gguf.info: %s: no tensor in the file" name

(* Parts *)

(* The keys llama.cpp's gguf-split writes in each part of a file: the part's
   number, from 0, the number of parts, and the number of tensors in all of
   them. *)
let split_no = "split.no"
let split_count = "split.count"
let split_tensors_count = "split.tensors.count"

(* The specification's shard, the end of a part's file name: the part's number,
   from 1, and the number of parts, of five digits each. *)
let shard no count = Printf.sprintf "-%05d-of-%05d.gguf" (no + 1) count
let max_shards = 99999

(* [stated key g] is the integer [g] states under [key], if it has the key. *)
let stated key g =
  let wide show n =
    let fits = Int64.equal (Int64.of_int (Int64.to_int n)) n in
    if not fits then Fail.malformedf "%s is %s, which no int holds" key (show n);
    Some (Int64.to_int n)
  in
  match List.assoc_opt key g.metadata with
  | None -> None
  | Some (Uint8 n | Int8 n | Uint16 n | Int16 n | Uint32 n | Int32 n) -> Some n
  | Some (Int64 n) -> wide (Printf.sprintf "%Ld") n
  | Some (Uint64 n) when Int64.compare n 0L >= 0 ->
      wide (Printf.sprintf "%Lu") n
  | Some (Uint64 n) -> Fail.malformedf "%s is %Lu, which no int holds" key n
  | Some (Float32 _ | Float64 _ | Bool _ | String _ | Array _) ->
      Fail.malformedf "%s is not an integer" key

(* [parts g] is the number of parts [g] is one of, if it is a part: a file that
   states no count, or a count below 2, is a whole file. gguf-split's merge
   states 0 in the file it makes of parts, a split into one part states 1, and
   llama.cpp reads a file as a part only where its count is above 1. *)
let parts g =
  match stated split_count g with
  | Some count when count >= 2 -> Some count
  | Some _ | None -> None

(* [number g count] is the number of [g], a part of [count]. *)
let number g count =
  match stated split_no g with
  | None -> Fail.malformedf "%s is absent" split_no
  | Some no when no < 0 || no >= count ->
      Fail.malformedf "%s is %d, outside the %d parts %s states" split_no no
        count split_count
  | Some no -> no

let join given =
  let at g f = Fail.file g.name f in
  match given with
  | [] -> Fail.invalid_argf "Nx_io.Gguf.join: no part"
  | [ g ] when at g (fun () -> parts g) = None -> g
  | given ->
      let numbered g =
        at g @@ fun () ->
        match parts g with
        | Some count -> ((number g count, count), g)
        | None ->
            let count = stated split_count g in
            let count = Option.fold ~none:"absent" ~some:string_of_int count in
            Fail.malformedf "%s is %s, as in a whole file, among %d files"
              split_count count (List.length given)
      in
      let numbered = List.map numbered given in
      let by_no ((a, _), _) ((b, _), _) = Int.compare a b in
      let numbered = List.stable_sort by_no numbered in
      let (_, count), first = List.hd numbered in
      let absent no =
        at first @@ fun () ->
        Fail.malformedf "%s is %d, and no part states %s %d" split_count count
          split_no no
      in
      (* In the order of their numbers, the parts of one file state one count
         and each a number one past the part before it, from 0 to the count. A
         lower number is the number of the part before, and a higher one leaves
         a number to no part. *)
      let rec check next before = function
        | [] -> if next < count then absent next
        | ((no, c), g) :: rest ->
            if c <> count then
              at g (fun () ->
                  Fail.malformedf "%s is %d, and %s states %d" split_count c
                    first.name count);
            if no < next then
              at g (fun () ->
                  Fail.malformedf "%s is %d, as %s states" split_no no
                    before.name);
            if no > next then absent next;
            check (next + 1) g rest
      in
      check 0 first numbered;
      let owners = Hashtbl.create 64 in
      let infos = Hashtbl.create 64 in
      let add g =
        at g @@ fun () ->
        if g.version <> first.version then
          Fail.malformedf "the file is of version %d, and %s of %d" g.version
            first.name first.version;
        let add tensor info =
          (match Hashtbl.find_opt owners tensor with
          | Some other -> Fail.malformedf "tensor %S is in %s too" tensor other
          | None -> Hashtbl.add owners tensor g.name);
          Hashtbl.add infos tensor info
        in
        Hashtbl.iter add g.infos
      in
      let ordered = List.map snd numbered in
      List.iter add ordered;
      let check_total () =
        match stated split_tensors_count first with
        | Some n when n <> Hashtbl.length infos ->
            Fail.malformedf "%s is %d, and the parts hold %d tensors"
              split_tensors_count n (Hashtbl.length infos)
        | Some _ | None -> ()
      in
      at first check_total;
      let tensors = Archive.union (List.map (fun g -> g.tensors) ordered) in
      { first with tensors; infos }

let part_names file g =
  Fail.file file @@ fun () ->
  match parts g with
  | None -> [ file ]
  | Some count ->
      let no = number g count in
      if count > max_shards then
        Fail.malformedf "%s is %d, and a file name counts %d parts at most"
          split_count count max_shards;
      let own = shard no count in
      if not (String.ends_with ~suffix:own file) then
        Fail.malformedf
          "the name does not end in %s, as %s %d of %s %d names it" own split_no
          no split_count count;
      let base = String.sub file 0 (String.length file - String.length own) in
      List.init count (fun no -> base ^ shard no count)
