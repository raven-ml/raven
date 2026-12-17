(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Writing HDF5 files (FMT3) in the form libhdf5 writes by default:
   superblock 0, version-1 object headers, groups as symbol tables, datasets
   contiguous or chunked over a version-1 B-tree.

   The file is laid out after the superblock in post-order: the global heap
   collections that hold the attributes' strings, then for each object its
   members or data, then its structures, then its header. Every piece thus
   follows the pieces it names but a B-tree node's right sibling, whose
   address is known since a level's nodes lie side by side, and is rendered
   once, as it is laid out. The superblock, written first, names the root
   and the file's end, known last. Each piece starts at a multiple of 8
   bytes, so a contiguous dataset reads back as a mapped value. *)

module D = Nx_array.Dtype
open Bigarray

let by = "Nx_io.Hdf5.encode"

type 'd attribute = 'd Hdf5.attribute =
  | Array : ('v, 's, 'd) Nx.t -> 'd attribute
  | String : string -> 'd attribute
  | Strings : { shape : int array; strings : string array } -> 'd attribute

type 'd node =
  | Dataset of {
      value : 'd Nx.packed;
      chunk : int array option;
      attributes : (string * 'd attribute) list;
    }
  | Group of {
      members : (string * 'd node) list;
      attributes : (string * 'd attribute) list;
    }

let dataset ?chunk ?(attributes = []) x =
  Dataset { value = Nx.P x; chunk; attributes }

let group ?(attributes = []) members = Group { members; attributes }

(* Bytes *)

let u8 b v = Buffer.add_uint8 b v
let u16 b v = Buffer.add_uint16_le b v
let u32 b v = Buffer.add_int32_le b (Int32.of_int v)
let u64 b v = Buffer.add_int64_le b (Int64.of_int v)
let pad8 n = (n + 7) land lnot 7
let zeros b n = Buffer.add_string b (String.make n '\000')
let padded b = zeros b (pad8 (Buffer.length b) - Buffer.length b)

let bytes f =
  let b = Buffer.create 64 in
  f b;
  Buffer.contents b

(* The undefined address, all bits set. *)
let undefined = -1

(* The defaults libhdf5 writes into a superblock of version 0: a group's
   symbol table nodes hold up to 2 * 4 links, its B-tree nodes up to 2 * 16
   children, and a chunk B-tree's nodes up to 2 * 32. *)
let leaf_k = 4
let group_k = 16
let chunk_k = 32

(* The most bytes of a message in a version-1 object header: its size, a
   16-bit count, counts its padding to a multiple of 8. h5py cannot rewrite
   an attribute of a whole message in place, as its own form of the same
   value adds its dataspace's maximum extents. *)
let max_message = 0xfff8

(* The most messages of a version-1 object header, a 16-bit count. *)
let max_messages = 0xffff

(* The zlib level of a chunk's deflate, which its filter states. *)
let deflate_level = 6

(* Datatypes (FMT3, IV.A.2.d) *)

let fixed b ~signed n =
  u8 b 0x10;
  u8 b (if signed then 8 else 0);
  u16 b 0;
  u32 b n;
  u16 b 0;
  u16 b (8 * n)

(* An IEEE float of [n] bytes and [e] exponent bits: the sign on top, the
   exponent below it, the mantissa below that with its leading bit implied,
   and the bias 2^(e - 1) - 1. *)
let ieee b ~n ~e =
  let m = (8 * n) - 1 - e in
  u8 b 0x11;
  u8 b 0x20;
  u8 b ((8 * n) - 1);
  u8 b 0;
  u32 b n;
  u16 b 0;
  u16 b (8 * n);
  u8 b m;
  u8 b e;
  u8 b 0;
  u8 b m;
  u32 b ((1 lsl (e - 1)) - 1)

(* The complex class, of version 5: two IEEE parts, rectangular. *)
let complex b ~n ~e =
  u8 b 0x5b;
  u16 b 1;
  u8 b 0;
  u32 b (2 * n);
  ieee b ~n ~e

(* h5py's boolean: an enumeration, of version 1, of FALSE = 0 and TRUE = 1
   over a signed byte, its names NUL-terminated and padded to 8 bytes. *)
let boolean b =
  u8 b 0x18;
  u16 b 2;
  u8 b 0;
  u32 b 1;
  fixed b ~signed:true 1;
  Buffer.add_string b "FALSE\000\000\000";
  Buffer.add_string b "TRUE\000\000\000\000";
  u8 b 0;
  u8 b 1

(* The datatype message of [dt]'s elements, raising where HDF5 has none. *)
let datatype ~path (type v s) (dt : (v, s) D.t) =
  let int ~signed n = bytes (fun b -> fixed b ~signed n) in
  let float ~n ~e = bytes (fun b -> ieee b ~n ~e) in
  match dt with
  | D.Int8 -> int ~signed:true 1
  | D.Uint8 -> int ~signed:false 1
  | D.Int16 -> int ~signed:true 2
  | D.Uint16 -> int ~signed:false 2
  | D.Int32 -> int ~signed:true 4
  | D.Uint32 -> int ~signed:false 4
  | D.Int64 -> int ~signed:true 8
  | D.Uint64 -> int ~signed:false 8
  | D.Float16 -> float ~n:2 ~e:5
  | D.Bfloat16 -> float ~n:2 ~e:8
  | D.Float32 -> float ~n:4 ~e:8
  | D.Float64 -> float ~n:8 ~e:11
  | D.Complex64 -> bytes (fun b -> complex b ~n:4 ~e:8)
  | D.Complex128 -> bytes (fun b -> complex b ~n:8 ~e:11)
  | D.Bool -> bytes boolean
  | D.Float8_e4m3fn | D.Float8_e5m2 | D.Float4_e2m1fn | D.Int4 | D.Uint4
  | D.Bit ->
      Fail.invalid_argf "%s: %s: HDF5 has no %s" by path (D.name dt)

(* A variable-length string of UTF-8, null-terminated, as h5py writes a
   str: its element a length and a heap ID, 16 bytes, over unsigned bytes. *)
let string_type =
  bytes (fun b ->
      u8 b 0x19;
      u8 b 0x01;
      u8 b 0x01;
      u8 b 0;
      u32 b 16;
      fixed b ~signed:false 1)

(* A dataspace (FMT3, IV.A.2.b) of version 1, a scalar's of rank 0. *)
let dataspace shape =
  bytes (fun b ->
      u8 b 1;
      u8 b (Array.length shape);
      u16 b 0;
      u32 b 0;
      Array.iter (u64 b) shape)

(* Names *)

let child parent n = if parent = "/" then "/" ^ n else parent ^ "/" ^ n

(* Why [s] cannot be an attribute's string, if it cannot. *)
let unstorable s =
  if not (String.is_valid_utf_8 s) then Some "is not UTF-8"
  else if String.contains s '\000' then Some "holds a NUL byte"
  else None

(* Why [n] cannot name an attribute or, with [~link:true], a link, if it
   cannot. *)
let unnamable ~link n =
  if n = "" then Some "is empty"
  else
    match unstorable n with
    | Some _ as why -> why
    | None ->
        if link && n = "." then Some "is ."
        else if link && String.contains n '/' then Some "holds a /"
        else None

(* [entries] sorted by name, raising, as [what], where a name is one
   [unnamable] refuses or two are alike. *)
let named ~path ~link what entries =
  List.iter
    (fun (n, _) ->
      match unnamable ~link n with
      | Some why -> Fail.invalid_argf "%s: %s: the %s %S %s" by path what n why
      | None -> ())
    entries;
  let sorted = List.sort (fun (a, _) (b, _) -> String.compare a b) entries in
  let rec twice = function
    | (a, _) :: ((b, _) :: _ as rest) ->
        if String.equal a b then
          Fail.invalid_argf "%s: %s: two %ss are named %S" by path what a;
        twice rest
    | _ -> ()
  in
  twice sorted;
  sorted

(* Object headers (FMT3, IV.A.1.a), version 1 *)

let dataspace_kind = 0x01
let datatype_kind = 0x03
let fill_kind = 0x05
let layout_kind = 0x08
let pipeline_kind = 0x0B
let attribute_kind = 0x0C
let symbol_table_kind = 0x11

(* The object header of the object's [own] messages, then [attributes],
   each a kind and data: a prefix padded to 16 bytes, then each message's
   kind, size and flags and its data padded to 8 bytes. *)
let object_header ~path own attributes =
  let most = max_messages - List.length own and n = List.length attributes in
  if n > most then
    Fail.invalid_argf
      "%s: %s: %d attributes, over the %d an object header holds" by path n
      most;
  let messages = own @ attributes in
  bytes (fun b ->
      u8 b 1;
      u8 b 0;
      u16 b (List.length messages);
      u32 b 1;
      u32 b
        (List.fold_left
           (fun n (_, d) -> n + 8 + pad8 (String.length d))
           0 messages);
      u32 b 0;
      List.iter
        (fun (kind, d) ->
          u16 b kind;
          u16 b (pad8 (String.length d));
          u32 b 0;
          Buffer.add_string b d;
          padded b)
        messages)

(* The attribute messages (FMT3, IV.A.2.m) of version 1 of [attributes] of
   the object at [path]: a message's name, datatype and dataspace, then its
   data, read once the message's size is known to fit. [elements] gives a
   string attribute's elements, by path and name. *)
let attribute_messages ~elements ~path attributes =
  ignore (named ~path ~link:false "attribute" attributes);
  List.map
    (fun (name, a) ->
      (* [strings] of [shape], their elements those [elements] gives the
         attribute. [what i] names string [i] in an error. *)
      let text ~what shape strings =
        Array.iteri
          (fun i s ->
            let why =
              if String.length s > 0xffff_ffff then
                Some
                  (Printf.sprintf
                     "takes %d bytes, over the %d its element counts"
                     (String.length s) 0xffff_ffff)
              else unstorable s
            in
            match why with
            | Some why ->
                Fail.invalid_argf "%s: %s: the attribute %S's %s %s" by path
                  name (what i) why
            | None -> ())
          strings;
        let data = Hashtbl.find elements (path, name) in
        (string_type, shape, String.length data, fun () -> data)
      in
      let datatype, shape, n, data =
        match a with
        | String s -> text ~what:(fun _ -> "string") [||] [| s |]
        | Strings { shape; strings } ->
            if shape = [||] then
              Fail.invalid_argf
                "%s: %s: the attribute %S: strings of shape []; a scalar \
                 string is a String"
                by path name;
            Option.iter
              (Fail.invalid_argf "%s: %s: the attribute %S: %s" by path name)
              (Nx_array.Layout.refusal (Iarray.of_array shape));
            let k = Array.length strings in
            if Array.fold_left ( * ) 1 shape <> k then
              Fail.invalid_argf
                "%s: %s: the attribute %S: %d strings for shape %s" by path
                name k (Fail.pp_shape shape);
            text ~what:(Printf.sprintf "string %d") shape strings
        | Array x ->
            let data () =
              Storage.with_bytes ~by x (fun b ->
                  String.init (Array1.dim b) (fun i -> Char.unsafe_chr b.{i}))
            in
            (datatype ~path (Nx.dtype x), Nx.shape x, Nx.nbytes x, data)
      in
      let space = dataspace shape in
      let head =
        bytes (fun b ->
            u8 b 1;
            u8 b 0;
            u16 b (String.length name + 1);
            u16 b (String.length datatype);
            u16 b (String.length space);
            Buffer.add_string b name;
            u8 b 0;
            padded b;
            Buffer.add_string b datatype;
            padded b;
            Buffer.add_string b space;
            padded b)
      in
      let size = String.length head + n in
      if size > max_message then
        Fail.invalid_argf
          "%s: %s: the attribute %S takes %d bytes, over the %d of a message; \
           %s"
          by path name size max_message
          (match a with
          | Array _ -> "store it as a dataset"
          | String _ -> "shorten its name"
          | Strings _ -> "split it across attributes");
      (attribute_kind, head ^ data ()))
    attributes

(* The file *)

(* A piece of the file: metadata, a chunk's stored bytes, or a contiguous
   dataset's value, read as it is written. *)
type 'd piece = Meta of string | Held of Storage.bytes | Value of 'd Nx.packed

(* The file laid out so far: where its next piece starts, and its pieces,
   the last first. *)
type 'd file = { mutable eof : int; mutable pieces : 'd piece list }

(* [put f p n] lays out the piece [p] of [n] bytes at the end of [f] and is
   its address. *)
let put f p n =
  let at = f.eof in
  f.eof <- pad8 (at + n);
  f.pieces <- p :: f.pieces;
  at

let emit f s = put f (Meta s) (String.length s)

(* A version-1 B-tree (FMT3, III.A.1) of type [kind] over the addresses
   [children], with keys [keys]: key [i] lies between child [i - 1] and
   child [i], one more key than children. A node holds up to [2k] children
   and takes its full size, which libhdf5 reads whole, so the nodes of a
   level lie [full] bytes apart. Is the root's address. *)
let rec btree f ?(level = 0) ~kind ~k children keys =
  let n = Array.length children and per = 2 * k in
  let count = Int.max 1 ((n + per - 1) / per) in
  let full = 24 + (per * 8) + ((per + 1) * String.length keys.(0)) in
  let first = f.eof in
  let node j = if j < 0 || j >= count then undefined else first + (j * full) in
  let nodes =
    Array.init count (fun j ->
        let lo = j * per and hi = Int.min n ((j + 1) * per) in
        emit f
          (bytes (fun b ->
               Buffer.add_string b "TREE";
               u8 b kind;
               u8 b level;
               u16 b (hi - lo);
               u64 b (node (j - 1));
               u64 b (node (j + 1));
               for i = lo to hi - 1 do
                 Buffer.add_string b keys.(i);
                 u64 b children.(i)
               done;
               Buffer.add_string b keys.(hi);
               zeros b (full - Buffer.length b))))
  in
  if count = 1 then nodes.(0)
  else
    btree f ~level:(level + 1) ~kind ~k nodes
      (Array.init (count + 1) (fun j -> keys.(Int.min n (j * per))))

(* Chunks *)

(* HDF5's shuffle filter: the first byte of every element, then the
   second, and so on. *)
let shuffle ~e src dst =
  let n = Array1.dim src / e in
  for i = 0 to n - 1 do
    for j = 0 to e - 1 do
      dst.{(j * n) + i} <- src.{(i * e) + j}
    done
  done

(* The filter pipeline (FMT3, IV.A.2.l) of version 1 a chunk passes
   through: shuffle, for elements of more than a byte, then deflate, both
   optional, so that a chunk they do not shrink is stored as it is. Each
   filter is named, NUL-terminated and padded to 8 bytes, as libhdf5
   writes it: libhdf5's copy of an object (H5Ocopy) names a nameless
   filter without growing its message, and the copy does not open. *)
let pipeline ~e =
  bytes (fun b ->
      let filter id name value =
        let n = pad8 (String.length name + 1) in
        u16 b id;
        u16 b n;
        u16 b 1;
        u16 b 1;
        Buffer.add_string b name;
        zeros b (n - String.length name);
        u32 b value;
        u32 b 0
      in
      u8 b 1;
      u8 b (if e > 1 then 2 else 1);
      u16 b 0;
      u32 b 0;
      if e > 1 then filter 2 "shuffle" e;
      filter 1 "deflate" deflate_level)

(* A chunk B-tree's key: the chunk's stored bytes, its filter mask, and its
   origin, with a last coordinate of 0 for the element's bytes. *)
let chunk_key ~stored ~mask origin =
  bytes (fun b ->
      u32 b stored;
      u32 b mask;
      Array.iter (u64 b) origin;
      u64 b 0)

(* The chunks of the array of [shape] and C-order bytes [src], with
   elements of [e] bytes, in C order of their origins: each its key and its
   stored bytes, its elements past the array's end zeros. A chunk the
   filters do not shrink is stored as it is, its mask skipping them, so that
   it never takes more than the 2^32 - 1 bytes its key counts. *)
let chunks ~src ~shape ~e ~chunk =
  let rank = Array.length shape in
  let strides s =
    let t = Array.make rank e in
    for a = rank - 2 downto 0 do
      t.(a) <- t.(a + 1) * s.(a + 1)
    done;
    t
  in
  let from = strides shape and into = strides chunk in
  let across = Array.map2 (fun s c -> (s + c - 1) / c) shape chunk in
  let n = Array.fold_left ( * ) e chunk in
  let mixed = Array1.create int8_unsigned c_layout n in
  let out = Array1.create int8_unsigned c_layout (Lz.Zlib.bound n) in
  let skipped = if e > 1 then 3 else 1 in
  Array.init (Array.fold_left ( * ) 1 across) (fun k ->
      let origin = Array.make rank 0 and r = ref k in
      for a = rank - 1 downto 0 do
        origin.(a) <- !r mod across.(a) * chunk.(a);
        r := !r / across.(a)
      done;
      let within a = Int.min chunk.(a) (shape.(a) - origin.(a)) in
      let run = within (rank - 1) * e in
      let raw = Array1.create int8_unsigned c_layout n in
      Array1.fill raw 0;
      let rec gather a src_at dst_at =
        if a = rank - 1 then
          Array1.blit
            (Array1.sub src (src_at + (origin.(a) * e)) run)
            (Array1.sub raw dst_at run)
        else
          for i = 0 to within a - 1 do
            gather (a + 1)
              (src_at + ((origin.(a) + i) * from.(a)))
              (dst_at + (i * into.(a)))
          done
      in
      gather 0 0 0;
      let input =
        if e > 1 then begin
          shuffle ~e raw mixed;
          mixed
        end
        else raw
      in
      match Lz.Zlib.encode ~level:deflate_level input out with
      | Some m when m < n ->
          let stored = Array1.create int8_unsigned c_layout m in
          Array1.blit (Array1.sub out 0 m) stored;
          (chunk_key ~stored:m ~mask:0 origin, stored)
      | _ -> (chunk_key ~stored:n ~mask:skipped origin, raw))

(* Objects *)

(* A symbol table entry (FMT3, III.C) of the link name at heap offset
   [name] to the object of header [header]; a group's caches its B-tree and
   heap, as libhdf5 writes it. *)
let entry b ~name (header, cache) =
  u64 b name;
  u64 b header;
  match cache with
  | Some (tree, heap) ->
      u32 b 1;
      u32 b 0;
      u64 b tree;
      u64 b heap
  | None -> zeros b 24

(* The fill value's version 2 as libhdf5 writes its default: storage
   allocated at [allocation], a fill written if set, and the default fill,
   zeros, set by a size of 0. *)
let fill allocation =
  bytes (fun b ->
      u8 b 2;
      u8 b allocation;
      u8 b 2;
      u8 b 1;
      u32 b 0)

(* The global heap (FMT3, III.E) *)

(* The most bytes libhdf5 gives a collection it grows (H5HG_MAXSIZE), and
   the fewest (H5HG_MINSIZE), which FMT3 states. *)
let largest_collection = 65536
let smallest_collection = 4096

(* [global_heap f tree] lays out global heap collections that hold the
   strings of [tree]'s attributes, one object each, as libhdf5 does, which
   frees an attribute's objects as it deletes or rewrites it; and is each
   string attribute's elements, by its object's path and its name: a
   string's length, then its heap ID, the address of its collection and its
   object's index. Collections lie side by side, so the one a string goes
   into starts at the file's end. A collection takes objects while they fit
   in [largest_collection] bytes, which keeps an index within its 16 bits, a
   longer string one of its own, and takes at least [smallest_collection]
   bytes, its free space the object of index 0, its size counting its own
   header. *)
let global_heap f tree =
  let elements = Hashtbl.create 16 in
  let objects = ref [] and used = ref 16 and count = ref 0 in
  let close () =
    if !count > 0 then begin
      let size = Int.max smallest_collection !used in
      ignore
        (emit f
           (bytes (fun b ->
                Buffer.add_string b "GCOL";
                u8 b 1;
                zeros b 3;
                u64 b size;
                List.iteri
                  (fun i s ->
                    u16 b (i + 1);
                    u16 b 0;
                    u32 b 0;
                    u64 b (String.length s);
                    Buffer.add_string b s;
                    padded b)
                  (List.rev !objects);
                let free = size - !used in
                if free >= 16 then begin
                  zeros b 8;
                  u64 b free
                end;
                zeros b (size - Buffer.length b))));
      objects := [];
      used := 16;
      count := 0
    end
  in
  let place b s =
    let n = 16 + pad8 (String.length s) in
    if !used + n > largest_collection then close ();
    objects := s :: !objects;
    used := !used + n;
    incr count;
    u32 b (String.length s);
    u64 b f.eof;
    u32 b !count
  in
  let rec walk ~path node =
    let attributes, members =
      match node with
      | Group { members; attributes } -> (attributes, members)
      | Dataset { attributes; _ } -> (attributes, [])
    in
    List.iter
      (fun (name, a) ->
        let add strings =
          Hashtbl.replace elements (path, name)
            (bytes (fun b -> Array.iter (place b) strings))
        in
        match a with
        | String s -> add [| s |]
        | Strings { strings; _ } -> add strings
        | Array _ -> ())
      attributes;
    List.iter (fun (n, m) -> walk ~path:(child path n) m) members
  in
  walk ~path:"/" tree;
  close ();
  elements

(* [plan f ~elements ~path node] lays out [node]'s members or data, then its
   structures, then its header, and is the header's address and, for a
   group, its B-tree's and heap's. *)
let rec plan f ~elements ~path = function
  | Group { members; attributes } ->
      let members = Array.of_list (named ~path ~link:true "member" members) in
      let m = Array.length members in
      let headers =
        Array.init m (fun i ->
            let n, node = members.(i) in
            plan f ~elements ~path:(child path n) node)
      in
      (* The local heap, its data after its prefix: the empty name at 0,
         then each member's, NUL-terminated and padded to 8 bytes. *)
      let offsets = Array.make m 0 in
      let names =
        bytes (fun b ->
            u64 b 0;
            Array.iteri
              (fun i (n, _) ->
                offsets.(i) <- Buffer.length b;
                Buffer.add_string b n;
                u8 b 0;
                padded b)
              members)
      in
      let heap = f.eof in
      ignore
        (emit f
           (bytes (fun b ->
                Buffer.add_string b "HEAP";
                u32 b 0;
                u64 b (String.length names);
                (* libhdf5's mark of a heap without a free block. *)
                u64 b 1;
                u64 b (heap + 32);
                Buffer.add_string b names)));
      (* Symbol table nodes of up to 2 * leaf_k links each, and the B-tree
         over them: key 0 is the empty name, and the key after a node the
         last name it holds. *)
      let per = 2 * leaf_k in
      let count = (m + per - 1) / per in
      let snods =
        Array.init count (fun j ->
            let lo = j * per and hi = Int.min m ((j + 1) * per) in
            emit f
              (bytes (fun b ->
                   Buffer.add_string b "SNOD";
                   u8 b 1;
                   u8 b 0;
                   u16 b (hi - lo);
                   for i = lo to hi - 1 do
                     entry b ~name:offsets.(i) headers.(i)
                   done;
                   zeros b (8 + (per * 40) - Buffer.length b))))
      in
      let keys =
        Array.init (count + 1) (fun j ->
            bytes (fun b ->
                u64 b (if j = 0 then 0 else offsets.(Int.min m (j * per) - 1))))
      in
      let tree = btree f ~kind:0 ~k:group_k snods keys in
      let table =
        bytes (fun b ->
            u64 b tree;
            u64 b heap)
      in
      let header =
        object_header ~path
          [ (symbol_table_kind, table) ]
          (attribute_messages ~elements ~path attributes)
      in
      (emit f header, Some (tree, heap))
  | Dataset { value = Nx.P x as value; chunk; attributes } ->
      let shape = Nx.shape x in
      let datatype = (datatype_kind, datatype ~path (Nx.dtype x)) in
      let dataspace = (dataspace_kind, dataspace shape) in
      let e = D.bits (Nx.dtype x) / 8 and rank = Array.length shape in
      let own =
        match chunk with
        | None ->
            let n = Nx.nbytes x in
            (* Storage never allocated has the undefined address. *)
            let at = if n = 0 then undefined else put f (Value value) n in
            let layout =
              bytes (fun b ->
                  u8 b 3;
                  u8 b 1;
                  u64 b at;
                  u64 b n)
            in
            (* Storage allocated late. *)
            [ dataspace; datatype; (fill_kind, fill 2); (layout_kind, layout) ]
        | Some c ->
            let fits =
              Array.length c = rank && rank > 0
              && Array.for_all2 (fun c s -> c >= 1 && c <= s) c shape
            in
            if not fits then
              Fail.invalid_argf
                "%s: %s: chunks of shape %s for an array of shape %s" by path
                (Fail.pp_shape c) (Fail.pp_shape shape);
            let n = Array.fold_left ( * ) e c in
            if n > 0xffff_ffff then
              Fail.invalid_argf
                "%s: %s: chunks of %d bytes; HDF5 stores at most %d" by path n
                0xffff_ffff;
            let stored =
              Storage.with_bytes ~by x (fun src ->
                  chunks ~src ~shape ~e ~chunk:c)
            in
            let addresses =
              Array.init (Array.length stored) (fun i ->
                  let s = snd stored.(i) in
                  put f (Held s) (Array1.dim s))
            in
            (* The key past the last chunk: the origin past every chunk. *)
            let past = Array.map2 (fun s c -> (s + c - 1) / c * c) shape c in
            let keys =
              Array.append (Array.map fst stored)
                [| chunk_key ~stored:0 ~mask:0 past |]
            in
            let tree = btree f ~kind:1 ~k:chunk_k addresses keys in
            let layout =
              bytes (fun b ->
                  u8 b 3;
                  u8 b 2;
                  u8 b (rank + 1);
                  u64 b tree;
                  Array.iter (u32 b) c;
                  u32 b e)
            in
            (* Storage allocated as it is written. *)
            [
              dataspace;
              datatype;
              (fill_kind, fill 3);
              (pipeline_kind, pipeline ~e);
              (layout_kind, layout);
            ]
      in
      let header =
        object_header ~path own (attribute_messages ~elements ~path attributes)
      in
      (emit f header, None)

(* The superblock (FMT3, II.A) of version 0, with the root group's symbol
   table entry. *)
let superblock ~eof root =
  bytes (fun b ->
      Buffer.add_string b "\137HDF\r\n\026\n";
      u32 b 0;
      u8 b 0;
      u8 b 8;
      u8 b 8;
      u8 b 0;
      u16 b leaf_k;
      u16 b group_k;
      u32 b 0;
      u64 b 0;
      u64 b undefined;
      u64 b eof;
      u64 b undefined;
      entry b ~name:0 root)

(* The superblock's bytes: its signature, versions and sizes, its four
   addresses and the root's symbol table entry. *)
let superblock_size = 24 + (4 * 8) + 40

(* [write sink p] writes the piece [p], padded to a multiple of 8 bytes. *)
let write sink p =
  let n =
    match p with
    | Meta m ->
        Sink.string sink m;
        String.length m
    | Held b ->
        sink b;
        Array1.dim b
    | Value (Nx.P x) ->
        Storage.with_bytes ~by x (fun b ->
            sink b;
            Array1.dim b)
  in
  Sink.string sink (String.make (pad8 n - n) '\000')

let encode ?(attributes = []) members sink =
  let f = { eof = superblock_size; pieces = [] } in
  let tree = Group { members; attributes } in
  let elements = global_heap f tree in
  let root = plan f ~elements ~path:"/" tree in
  let superblock = Meta (superblock ~eof:f.eof root) in
  List.iter (write sink) (superblock :: List.rev f.pieces)
