(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Writing HDF5 files (FMT3) in the one form libhdf5 writes by default and
   every libhdf5 reads: superblock 0, version-1 object headers, groups as
   symbol tables, datasets contiguous or chunked over a version-1 B-tree.

   A file is planned, then written in order. The plan checks the tree,
   reads the values, and cuts the file into blocks: the superblock, then
   each object's header and structures in the tree's order, then the data.
   A block's size is known when it is planned, since an address always takes
   8 bytes, so every block's address is fixed before the first byte is
   written, and a block that names another reads its address as it is
   written. Each block starts at a multiple of 8 bytes, so a contiguous
   dataset reads back as a mapped value. *)

module D = Nx_array.Dtype
open Bigarray

let by = "Nx_io.Hdf5.encode"

type 'd attribute = Array of 'd Nx.packed | String of string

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
   16-bit count, counts its padding to a multiple of 8. *)
let max_message = 0xfff8

(* The most messages of a version-1 object header, a 16-bit count. *)
let max_messages = 0xffff

(* The zlib level of a chunk's deflate, which its filter states. *)
let level = 6

(* Datatypes (FMT3, IV.A.2.d) *)

let fixed b ~signed n =
  u8 b 0x10;
  u8 b (if signed then 8 else 0);
  u16 b 0;
  u32 b n;
  u16 b 0;
  u16 b (8 * n)

(* An IEEE layout: its bytes, sign bit, exponent location and size, mantissa
   location and size, and exponent bias, the mantissa's leading bit
   implied. *)
let float b (n, sign, eloc, esize, mloc, msize, bias) =
  u8 b 0x11;
  u8 b 0x20;
  u8 b sign;
  u8 b 0;
  u32 b n;
  u16 b 0;
  u16 b (8 * n);
  u8 b eloc;
  u8 b esize;
  u8 b mloc;
  u8 b msize;
  u32 b bias

let float16 = (2, 15, 10, 5, 0, 10, 15)
let bfloat16 = (2, 15, 7, 8, 0, 7, 127)
let float32 = (4, 31, 23, 8, 0, 23, 127)
let float64 = (8, 63, 52, 11, 0, 52, 1023)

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

(* The complex class, of version 5: two IEEE parts, rectangular. *)
let complex b n part =
  u8 b 0x5b;
  u16 b 1;
  u8 b 0;
  u32 b n;
  float b part

(* The datatype message of [dt]'s elements, where HDF5 stores them. *)
let datatype (type v s) (dt : (v, s) D.t) =
  let int ~signed n = Some (bytes (fun b -> fixed b ~signed n)) in
  let ieee l = Some (bytes (fun b -> float b l)) in
  match dt with
  | D.Int8 -> int ~signed:true 1
  | D.Uint8 -> int ~signed:false 1
  | D.Int16 -> int ~signed:true 2
  | D.Uint16 -> int ~signed:false 2
  | D.Int32 -> int ~signed:true 4
  | D.Uint32 -> int ~signed:false 4
  | D.Int64 -> int ~signed:true 8
  | D.Uint64 -> int ~signed:false 8
  | D.Float16 -> ieee float16
  | D.Bfloat16 -> ieee bfloat16
  | D.Float32 -> ieee float32
  | D.Float64 -> ieee float64
  | D.Complex64 -> Some (bytes (fun b -> complex b 8 float32))
  | D.Complex128 -> Some (bytes (fun b -> complex b 16 float64))
  | D.Bool -> Some (bytes boolean)
  | D.Float8_e4m3fn | D.Float8_e5m2 | D.Float4_e2m1fn | D.Int4 | D.Uint4
  | D.Bit ->
      None

(* A fixed-length string of [n] bytes of UTF-8, padded with NULs. *)
let string_type n =
  bytes (fun b ->
      u8 b 0x13;
      u8 b 0x11;
      u16 b 0;
      u32 b n)

(* A dataspace (FMT3, IV.A.2.b) of version 1, a scalar's of rank 0. *)
let dataspace shape =
  bytes (fun b ->
      u8 b 1;
      u8 b (Array.length shape);
      u16 b 0;
      u32 b 0;
      Array.iter (u64 b) shape)

(* Object headers (FMT3, IV.A.1.a), version 1 *)

let dataspace_kind = 0x01
let datatype_kind = 0x03
let fill_kind = 0x05
let layout_kind = 0x08
let pipeline_kind = 0x0B
let attribute_kind = 0x0C
let symbol_table_kind = 0x11

(* The object header of [messages], kinds and data: a prefix padded to 16
   bytes, then each message's kind, size and flags and its data padded to 8
   bytes. *)
let object_header messages =
  bytes (fun b ->
      let size d = 8 + pad8 (String.length d) in
      u8 b 1;
      u8 b 0;
      u16 b (List.length messages);
      u32 b 1;
      u32 b (List.fold_left (fun n (_, d) -> n + size d) 0 messages);
      u32 b 0;
      List.iter
        (fun (kind, d) ->
          u16 b kind;
          u16 b (pad8 (String.length d));
          u32 b 0;
          Buffer.add_string b d;
          padded b)
        messages)

(* An attribute message (FMT3, IV.A.2.m) of version 1. *)
let attribute name ~datatype ~shape data =
  let space = dataspace shape in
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
      padded b;
      Buffer.add_string b data)

(* Checks *)

let child parent n = if parent = "/" then "/" ^ n else parent ^ "/" ^ n

(* Why [n] cannot name a link, or with [~link:false] an attribute or be an
   attribute's string, if it cannot. *)
let refused ~link n =
  if n = "" then Some "is empty"
  else if not (String.is_valid_utf_8 n) then Some "is not UTF-8"
  else if String.contains n '\000' then Some "holds a NUL byte"
  else if link && n = "." then Some "is ."
  else if link && String.contains n '/' then Some "holds a /"
  else None

let distinct ~path what names =
  let rec go = function
    | a :: (b :: _ as rest) ->
        if String.equal a b then
          Fail.invalid_argf "%s: %s: two %s are named %S" by path what a;
        go rest
    | _ -> ()
  in
  go (List.sort String.compare names)

let names ~path ~link what entries =
  List.iter
    (fun (n, _) ->
      match refused ~link n with
      | Some why -> Fail.invalid_argf "%s: %s: the %s %S %s" by path what n why
      | None -> ())
    entries;
  distinct ~path (what ^ "s") (List.map fst entries)

let datatype_of ~path (type v s) (dt : (v, s) D.t) =
  match datatype dt with
  | Some t -> t
  | None -> Fail.invalid_argf "%s: %s: HDF5 has no %s" by path (D.name dt)

let check_chunk ~path ~shape ~e = function
  | None -> ()
  | Some c ->
      let fits =
        Array.length c = Array.length shape
        && Array.length c > 0
        && Array.for_all2 (fun c s -> c >= 1 && c <= s) c shape
      in
      if not fits then
        Fail.invalid_argf "%s: %s: chunks of shape %s for an array of shape %s"
          by path (Fail.pp_shape c) (Fail.pp_shape shape);
      let n = Array.fold_left ( * ) e c in
      if n > 0xffff_ffff then
        Fail.invalid_argf "%s: %s: chunks of %d bytes; HDF5 stores at most %d"
          by path n 0xffff_ffff

(* The checks of the whole tree, which read no value, so that [encode]
   refuses a tree before it reads or writes anything. *)
let rec check ~path = function
  | Group { members; attributes } ->
      names ~path ~link:true "member" members;
      (* A symbol table message beside the attributes. *)
      check_attributes ~path ~beside:1 attributes;
      List.iter (fun (n, m) -> check ~path:(child path n) m) members
  | Dataset { value = Nx.P x; chunk; attributes } ->
      ignore (datatype_of ~path (Nx.dtype x));
      check_chunk ~path ~shape:(Nx.shape x) ~e:(D.bits (Nx.dtype x) / 8) chunk;
      (* A dataspace, a datatype, a fill value and a layout message, and a
         filter pipeline's when chunked, beside the attributes. *)
      let beside = if chunk = None then 4 else 5 in
      check_attributes ~path ~beside attributes

and check_attributes ~path ~beside attributes =
  let most = max_messages - beside and n = List.length attributes in
  if n > most then
    Fail.invalid_argf
      "%s: %s: %d attributes, over the %d an object header holds" by path n
      most;
  names ~path ~link:false "attribute" attributes;
  List.iter
    (fun (name, a) ->
      match a with
      | String s -> (
          match refused ~link:false s with
          | Some why when s <> "" ->
              Fail.invalid_argf "%s: %s: the attribute %S's string %s" by path
                name why
          | _ -> ())
      | Array (Nx.P x) -> ignore (datatype_of ~path (Nx.dtype x)))
    attributes

(* The attribute messages of [attributes], their values read. *)
let attribute_messages ~path attributes =
  List.map
    (fun (name, a) ->
      let datatype, shape, data =
        match a with
        | String s ->
            let n = Int.max 1 (String.length s) in
            (string_type n, [||], s ^ String.make (n - String.length s) '\000')
        | Array (Nx.P x) ->
            let data =
              Storage.with_bytes ~by x (fun b ->
                  String.init (Array1.dim b) (fun i -> Char.unsafe_chr b.{i}))
            in
            (datatype_of ~path (Nx.dtype x), Nx.shape x, data)
      in
      let m = attribute name ~datatype ~shape data in
      if String.length m > max_message then
        Fail.invalid_argf
          "%s: %s: the attribute %S takes %d bytes, over the %d of a message; \
           store it as a dataset"
          by path name (String.length m) max_message;
      (attribute_kind, m))
    attributes

(* Blocks *)

(* A block of the file: its size, its address once laid out, and how it
   writes its bytes. *)
type block = { size : int; mutable at : int; mutable write : Sink.t -> unit }

type plan = { mutable meta : block list; mutable data : block list }

(* [block p ~data size] is a new block, laid out after [p]'s metadata or,
   with [~data:true], its data. *)
let block p ~data size =
  let k = { size; at = undefined; write = (fun _ -> ()) } in
  if data then p.data <- k :: p.data else p.meta <- k :: p.meta;
  k

(* [rendered ~size p render] is a block of metadata whose bytes [render]
   gives, of [size] bytes; without [size], of the bytes [render] gives
   before any address is known. *)
let rendered ?size p render =
  let size =
    match size with Some n -> n | None -> String.length (render ())
  in
  let k = block p ~data:false size in
  k.write <- (fun sink -> Sink.string sink (render ()));
  k

(* A version-1 B-tree (FMT3, III.A.1) of type [kind] over the addresses
   [children], with keys [keys] of [key] bytes: key [i] lies between child
   [i - 1] and child [i], one more key than children. A node holds up to
   [2k] children and takes its full size, which libhdf5 reads whole. The
   root is returned. *)
let btree p ~kind ~k ~key children keys =
  let full = 24 + (2 * k * 8) + (((2 * k) + 1) * key) in
  let rec level l children keys =
    let n = Array.length children in
    let count = Int.max 1 ((n + (2 * k) - 1) / (2 * k)) in
    let nodes = Array.make count None in
    for j = 0 to count - 1 do
      let first = j * 2 * k and last = Int.min n ((j + 1) * 2 * k) in
      let sibling j' =
        match if j' < 0 || j' >= count then None else nodes.(j') with
        | Some s -> s.at
        | None -> undefined
      in
      nodes.(j) <-
        Some
          (rendered ~size:full p (fun () ->
               bytes (fun b ->
                   Buffer.add_string b "TREE";
                   u8 b kind;
                   u8 b l;
                   u16 b (last - first);
                   u64 b (sibling (j - 1));
                   u64 b (sibling (j + 1));
                   for i = first to last - 1 do
                     Buffer.add_string b keys.(i);
                     u64 b (children.(i) ())
                   done;
                   Buffer.add_string b keys.(last);
                   zeros b (full - Buffer.length b))))
    done;
    let nodes = Array.map Option.get nodes in
    if count = 1 then nodes.(0)
    else
      level (l + 1)
        (Array.map (fun s () -> s.at) nodes)
        (Array.init (count + 1) (fun j -> keys.(Int.min n (j * 2 * k))))
  in
  level 0 children keys

(* Chunks *)

(* [gather ~src ~shape ~e ~chunk origin dst] is the chunk at [origin] in
   [dst], from the C-order bytes [src] of an array of [shape] with elements
   of [e] bytes; its elements past the array's end are zeros. *)
let gather ~src ~shape ~e ~chunk origin dst =
  let rank = Array.length shape in
  let stride s a =
    Array.fold_left ( * ) e (Array.sub s (a + 1) (rank - a - 1))
  in
  let within a = Int.min chunk.(a) (shape.(a) - origin.(a)) in
  let run = within (rank - 1) * e in
  Array1.fill dst 0;
  let rec go a from into =
    if a = rank - 1 then
      Array1.blit
        (Array1.sub src (from + (origin.(a) * e)) run)
        (Array1.sub dst into run)
    else
      for i = 0 to within a - 1 do
        go (a + 1)
          (from + ((origin.(a) + i) * stride shape a))
          (into + (i * stride chunk a))
      done
  in
  go 0 0 0

(* HDF5's shuffle filter: the first byte of every element, then the
   second, and so on. *)
let shuffle ~e src dst =
  let n = Array1.dim src / e in
  for i = 0 to n - 1 do
    for j = 0 to e - 1 do
      dst.{(j * n) + i} <- src.{(i * e) + j}
    done
  done

let held (b : Storage.bytes) =
  let c = Array1.create int8_unsigned c_layout (Array1.dim b) in
  Array1.blit b c;
  c

(* The filter pipeline (FMT3, IV.A.2.l) of version 1 a chunk passes
   through: shuffle, for elements of more than a byte, then deflate, both
   optional, so that a chunk they do not shrink is stored as it is. *)
let pipeline ~e =
  bytes (fun b ->
      let filter id value =
        u16 b id;
        u16 b 0;
        u16 b 1;
        u16 b 1;
        u32 b value;
        u32 b 0
      in
      u8 b 1;
      u8 b (if e > 1 then 2 else 1);
      u16 b 0;
      u32 b 0;
      if e > 1 then filter 2 e;
      filter 1 level)

(* The chunks of the array of [shape] and bytes [src], in C order of their
   origins: each origin, its stored bytes, and the mask of the filters it
   skips, every one for a chunk the filters do not shrink. *)
let chunks ~src ~shape ~e ~chunk =
  let rank = Array.length shape in
  let across = Array.map2 (fun s c -> (s + c - 1) / c) shape chunk in
  let bytes = Array.fold_left ( * ) e chunk in
  let raw = Array1.create int8_unsigned c_layout bytes in
  let mixed = Array1.create int8_unsigned c_layout bytes in
  let out = Array1.create int8_unsigned c_layout (Lz.Zlib.bound bytes) in
  let all = if e > 1 then 3 else 1 in
  List.init (Array.fold_left ( * ) 1 across) (fun k ->
      let origin = Array.make rank 0 in
      let r = ref k in
      for a = rank - 1 downto 0 do
        origin.(a) <- !r mod across.(a) * chunk.(a);
        r := !r / across.(a)
      done;
      gather ~src ~shape ~e ~chunk origin raw;
      let input =
        if e > 1 then begin
          shuffle ~e raw mixed;
          mixed
        end
        else raw
      in
      match Lz.Zlib.encode ~level input out with
      | Some m when m < bytes -> (origin, held (Array1.sub out 0 m), 0)
      | _ -> (origin, held raw, all))

(* A chunk B-tree's key: the chunk's stored bytes, its filter mask, and its
   origin, with a last coordinate of 0 for the element's bytes. *)
let chunk_key ~stored ~mask origin =
  bytes (fun b ->
      u32 b stored;
      u32 b mask;
      Array.iter (u64 b) origin;
      u64 b 0)

(* Objects *)

(* A symbol table entry (FMT3, III.C) of the link name at heap offset
   [name] to the header [header]; a group's caches its B-tree and heap, as
   libhdf5 writes it. *)
let entry b ~name ~header cache =
  u64 b name;
  u64 b header.at;
  match cache with
  | Some (tree, heap) ->
      u32 b 1;
      u32 b 0;
      u64 b tree.at;
      u64 b heap.at
  | None ->
      u32 b 0;
      u32 b 0;
      u64 b 0;
      u64 b 0

(* [plan_object p ~path ~readers node] lays out [node]'s header, its
   structures, then its members', and is its header and, for a group, its
   B-tree and heap. A contiguous dataset's bytes are read as the file is
   written, by a reader added to [readers]. *)
let rec plan_object p ~path ~readers node =
  match node with
  | Group { members; attributes } ->
      let attributes = attribute_messages ~path attributes in
      let members =
        Array.of_list
          (List.sort (fun (a, _) (b, _) -> String.compare a b) members)
      in
      let m = Array.length members in
      (* The local heap: the empty name at 0, then each member's,
         NUL-terminated and padded to 8 bytes. *)
      let offsets = Array.make m 0 in
      let heap_size =
        Array.fold_left
          (fun (i, at) (n, _) ->
            offsets.(i) <- at;
            (i + 1, at + pad8 (String.length n + 1)))
          (0, 8) members
        |> snd
      in
      let tree = ref None and heap = ref None in
      let header =
        rendered p (fun () ->
            let at r = match !r with Some k -> k.at | None -> undefined in
            object_header
              ((symbol_table_kind,
                bytes (fun b ->
                    u64 b (at tree);
                    u64 b (at heap)))
              :: attributes))
      in
      let data = ref None in
      let heap_block =
        rendered p (fun () ->
            bytes (fun b ->
                Buffer.add_string b "HEAP";
                u32 b 0;
                u64 b heap_size;
                (* libhdf5's mark of a heap without a free block. *)
                u64 b 1;
                u64 b (match !data with Some k -> k.at | None -> undefined)))
      in
      data :=
        Some
          (rendered p (fun () ->
               bytes (fun b ->
                   u64 b 0;
                   Array.iter
                     (fun (n, _) ->
                       Buffer.add_string b n;
                       u8 b 0;
                       padded b)
                     members)));
      heap := Some heap_block;
      (* Symbol table nodes of up to 2 * leaf_k links each, and the B-tree
         over them: key 0 is the empty name, and the key after a node the
         last name it holds. *)
      let per = 2 * leaf_k in
      let count = (m + per - 1) / per in
      let snods = Array.make count None in
      let addresses =
        Array.init count (fun j () -> (Option.get snods.(j)).at)
      in
      let keys =
        Array.init (count + 1) (fun j ->
            bytes (fun b ->
                u64 b (if j = 0 then 0 else offsets.(Int.min m (j * per) - 1))))
      in
      let root = btree p ~kind:0 ~k:group_k ~key:8 addresses keys in
      tree := Some root;
      let size = 8 + (per * 40) in
      let entries = Array.make m None in
      for j = 0 to count - 1 do
        let first = j * per and last = Int.min m ((j + 1) * per) in
        snods.(j) <-
          Some
            (rendered ~size p (fun () ->
                 bytes (fun b ->
                     Buffer.add_string b "SNOD";
                     u8 b 1;
                     u8 b 0;
                     u16 b (last - first);
                     for i = first to last - 1 do
                       let h, cache = Option.get entries.(i) in
                       entry b ~name:offsets.(i) ~header:h cache
                     done;
                     zeros b (size - Buffer.length b))))
      done;
      Array.iteri
        (fun i (n, node) ->
          entries.(i) <-
            Some (plan_object p ~path:(child path n) ~readers node))
        members;
      (header, Some (root, heap_block))
  | Dataset { value = Nx.P x; chunk; attributes } ->
      let attributes = attribute_messages ~path attributes in
      let shape = Nx.shape x and dt = Nx.dtype x in
      let e = D.bits dt / 8 in
      let datatype = datatype_of ~path dt in
      let rank = Array.length shape in
      (* The layout names the data, or the chunks' B-tree, laid out after
         the header. *)
      let data = ref None in
      let layout =
        let at () = match !data with Some k -> k.at | None -> undefined in
        match chunk with
        | None ->
            fun () ->
              bytes (fun b ->
                  u8 b 3;
                  u8 b 1;
                  u64 b (at ());
                  u64 b (Array.fold_left ( * ) e shape))
        | Some c ->
            fun () ->
              bytes (fun b ->
                  u8 b 3;
                  u8 b 2;
                  u8 b (rank + 1);
                  u64 b (at ());
                  Array.iter (u32 b) c;
                  u32 b e)
      in
      let filters =
        match chunk with
        | Some _ -> [ (pipeline_kind, pipeline ~e) ]
        | None -> []
      in
      (* The fill value's version 2: storage allocated late if contiguous
         and as written if chunked, a fill written if set, and none set. *)
      let fill =
        bytes (fun b ->
            u8 b 2;
            u8 b (if Option.is_some chunk then 3 else 2);
            u8 b 2;
            u8 b 0)
      in
      let header =
        rendered p (fun () ->
            object_header
              ([
                 (dataspace_kind, dataspace shape);
                 (datatype_kind, datatype);
                 (fill_kind, fill);
                 (layout_kind, layout ());
               ]
              @ filters @ attributes))
      in
      (match chunk with
      | None ->
          let n = Array.fold_left ( * ) e shape in
          if n > 0 then begin
            let k = block p ~data:true n in
            data := Some k;
            readers :=
              (fun f ->
                Storage.with_bytes ~by x (fun b ->
                    k.write <- (fun sink -> sink b);
                    f ()))
              :: !readers
          end
      | Some c ->
          let stored =
            Storage.with_bytes ~by x (fun src -> chunks ~src ~shape ~e ~chunk:c)
          in
          let blocks =
            List.map
              (fun (_, bytes, _) ->
                let k = block p ~data:true (Array1.dim bytes) in
                k.write <- (fun sink -> sink bytes);
                k)
              stored
          in
          let keys =
            List.map
              (fun (origin, bytes, mask) ->
                chunk_key ~stored:(Array1.dim bytes) ~mask origin)
              stored
          in
          let last, _, _ = List.nth stored (List.length stored - 1) in
          let right = chunk_key ~stored:0 ~mask:0 (Array.map2 ( + ) last c) in
          data :=
            Some
              (btree p ~kind:1 ~k:chunk_k ~key:(8 + (8 * (rank + 1)))
                 (Array.of_list (List.map (fun k () -> k.at) blocks))
                 (Array.of_list (keys @ [ right ]))));
      (header, None)

(* The superblock (FMT3, II.A) of version 0, with the root group's symbol
   table entry. *)
let superblock ~eof (root, cache) =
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
      entry b ~name:0 ~header:root cache)

let superblock_size = 96

(* [with_all readers f] is [f ()] within every reader's read of its
   value's bytes. *)
let rec with_all readers f =
  match readers with [] -> f () | r :: rest -> r (fun () -> with_all rest f)

let encode ?(attributes = []) members sink =
  let root = Group { members; attributes } in
  check ~path:"/" root;
  let p = { meta = []; data = [] } and readers = ref [] in
  let top = plan_object p ~path:"/" ~readers root in
  let blocks = List.rev p.meta @ List.rev p.data in
  let eof =
    List.fold_left
      (fun at k ->
        let at = pad8 at in
        k.at <- at;
        at + k.size)
      superblock_size blocks
  in
  with_all !readers @@ fun () ->
  Sink.string sink (superblock ~eof top);
  ignore
    (List.fold_left
       (fun at k ->
         if k.at > at then Sink.string sink (String.make (k.at - at) '\000');
         k.write sink;
         k.at + k.size)
       superblock_size blocks)
