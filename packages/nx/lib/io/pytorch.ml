(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC

  The files torch.save writes, read as PyTorch's torch/serialization.py and
  torch/_utils.py read them (a datapoint: PyTorch documents the container, not
  its pickle's vocabulary).
  ---------------------------------------------------------------------------*)

module A = Nx_array
module B = Rig.Buffer
module D = Nx_array.Dtype
module L = Nx_array.Layout
module P = Pickle

type value =
  | Null
  | Bool of bool
  | Int of int
  | Long of string
  | Float of float
  | Complex of Complex.t
  | String of string
  | Bytes of string
  | List of value list
  | Set of value list
  | Dict of (value * value) list
  | Tensor of Nx.host Nx.packed
  | Global of string
  | Object of string

(* Dtypes *)

(* How one of PyTorch's dtypes loads: at nx's dtype, or as its elements' [bytes]
   at uint8, in components of [part] bytes, which a swap of byte order
   reverses. *)
type dtype = Nx of D.any | Raw of { bytes : int; part : int }

let raw bytes part = Raw { bytes; part }

(* PyTorch's dtypes by the names [torch.dtype] pickles as, with their aliases,
   and each one's size from torch 2.15's [dtype.itemsize]. *)
let dtypes =
  D.
    [
      ("float64", Nx (Any Float64));
      ("double", Nx (Any Float64));
      ("float32", Nx (Any Float32));
      ("float", Nx (Any Float32));
      ("float16", Nx (Any Float16));
      ("half", Nx (Any Float16));
      ("bfloat16", Nx (Any Bfloat16));
      ("float8_e4m3fn", Nx (Any Float8_e4m3fn));
      ("float8_e5m2", Nx (Any Float8_e5m2));
      ("int64", Nx (Any Int64));
      ("long", Nx (Any Int64));
      ("int32", Nx (Any Int32));
      ("int", Nx (Any Int32));
      ("int16", Nx (Any Int16));
      ("short", Nx (Any Int16));
      ("int8", Nx (Any Int8));
      ("uint64", Nx (Any Uint64));
      ("uint32", Nx (Any Uint32));
      ("uint16", Nx (Any Uint16));
      ("uint8", Nx (Any Uint8));
      ("bool", Nx (Any Bool));
      ("complex128", Nx (Any Complex128));
      ("cdouble", Nx (Any Complex128));
      ("complex64", Nx (Any Complex64));
      ("cfloat", Nx (Any Complex64));
      ("complex32", raw 4 2);
      ("chalf", raw 4 2);
      ("bcomplex32", raw 4 2);
      ("float8_e4m3fnuz", raw 1 1);
      ("float8_e5m2fnuz", raw 1 1);
      ("float8_e8m0fnu", raw 1 1);
      ("float4_e2m1fn_x2", raw 1 1);
      ("bits1x8", raw 1 1);
      ("bits2x4", raw 1 1);
      ("bits4x2", raw 1 1);
      ("bits8", raw 1 1);
      ("bits16", raw 2 2);
      ("qint8", raw 1 1);
      ("quint8", raw 1 1);
      ("qint32", raw 4 4);
      ("quint4x2", raw 1 1);
      ("quint2x4", raw 1 1);
    ]
  @ List.concat_map
      (fun k ->
        [
          (Printf.sprintf "int%d" k, raw 1 1);
          (Printf.sprintf "uint%d" k, raw 1 1);
        ])
      [ 1; 2; 3; 4; 5; 6; 7 ]

(* The typed storage classes and their dtypes ([_dtype_to_storage_type_map]). *)
let storage_classes =
  [
    ("DoubleStorage", "float64");
    ("FloatStorage", "float32");
    ("HalfStorage", "float16");
    ("BFloat16Storage", "bfloat16");
    ("LongStorage", "int64");
    ("IntStorage", "int32");
    ("ShortStorage", "int16");
    ("CharStorage", "int8");
    ("ByteStorage", "uint8");
    ("BoolStorage", "bool");
    ("ComplexDoubleStorage", "complex128");
    ("ComplexFloatStorage", "complex64");
    ("QInt8Storage", "qint8");
    ("QInt32Storage", "qint32");
    ("QUInt8Storage", "quint8");
    ("QUInt4x2Storage", "quint4x2");
    ("QUInt2x4Storage", "quint2x4");
  ]

(* Untyped storages hold bytes: torch reads them at uint8. *)
let untyped = [ "torch.UntypedStorage"; "torch.storage.UntypedStorage" ]
let width = function Nx (D.Any dt) -> D.bits dt / 8 | Raw r -> r.bytes
let part = function Nx (D.Any dt) -> Storage.alignment dt | Raw r -> r.part
let alignment = function Nx (D.Any dt) -> Storage.alignment dt | Raw _ -> 1

(* Errors *)

(* [fail ctx at fmt] fails naming the pickle [ctx] and its byte [at]. *)
let fail ctx at fmt = Fail.malformedf ("%s: byte %d: " ^^ fmt) ctx at

(* Storages *)

(* A storage, by its key: the dtype and the count its first persistent id
   states, how many ids name it and how many tensors read it so far, its record
   in the file, and its elements in memory of its own, in the host's byte
   order. *)
type storage = {
  key : string;
  dtype : dtype;
  numel : int;
  mutable ids : int;
  mutable views : int;
  record : Zip.data Lazy.t;
  own : B.t Lazy.t;
}

(* A persistent id's storage: bytes [first] to [first + length] of its record,
   as a legacy id's view of it names them, of [dtype]. *)
type sref = { storage : storage; first : int; length : int; dtype : dtype }

(* What a persistent id names. The legacy format also gives a module's class
   one, which has its source beside it. *)
type id = Storage of sref | Class of P.value

type loader = {
  ctx : string;
  swap : bool;  (** Whether the storages are of the other byte order. *)
  ids : id array;
  nodes : progress array;  (** By their numbers. *)
  mutable size : int;  (** The values read, one read twice counted twice. *)
  max_size : int;
  mutable deepest : int;  (** The depth reached in the value being read. *)
}

(* A value read has [size] values in it and nests [height] deep. *)
and progress =
  | Unread
  | Reading
  | Read of { value : value; size : int; height : int }

let dtype_of ctx at name =
  match List.assoc_opt name dtypes with
  | Some d -> d
  | None -> fail ctx at "the dtype torch.%s, which is not known" name

(* [storage_class ctx at name] is the dtype of the storage class [name]. *)
let storage_class ctx at name =
  if List.mem name untyped then Nx (Any Uint8)
  else
    let class_ =
      match String.rindex_opt name '.' with
      | Some i when List.mem (String.sub name 0 i) [ "torch"; "torch.cuda" ] ->
          String.sub name (i + 1) (String.length name - i - 1)
      | _ -> fail ctx at "the storage class %s, which is not known" name
    in
    match List.assoc_opt class_ storage_classes with
    | Some d -> dtype_of ctx at d
    | None -> fail ctx at "the storage class %s, which is not known" name

let bytes_of = function Zip.Stored b | Zip.Inflated b -> b

(* [own ~part src] is a copy of [src] in new host memory, with the bytes of each
   [part]-byte component reversed when [part] exceeds one: the elements in the
   other byte order. *)
let own ~part src =
  let n = B.length src in
  let dst = B.create Rig.host n in
  if part <= 1 then B.copy ~src ~dst
  else
    Storage.read src (fun s ->
        B.write dst Bigarray.int8_unsigned (fun d ->
            for i = 0 to (n / part * part) - 1 do
              let mirror = i - (i mod part) + (part - 1 - (i mod part)) in
              Bigarray.Array1.unsafe_set d i
                (Bigarray.Array1.unsafe_get s mirror)
            done));
  dst

(* The longest key of a storage: torch's are numbers. An id may state a long one
   in a few bytes, and each is looked up. *)
let max_key = 1024

(* [storages ~ctx ~legacy ~swap record ids] is the storages by their keys and
   what each persistent id names. An id is [("storage", class, key, location,
   numel)], and in the legacy format has after it [None] or a view [(key,
   offset, size)] of the storage, in elements. The ids of a storage must all
   state one class and count unless it is empty, as torch's own save allows. *)
let storages ~ctx ~legacy ~swap record ids =
  let table = Hashtbl.create ~random:true 64 in
  let storage at key dtype numel =
    let width = width dtype in
    if String.length key > max_key then
      fail ctx at "a storage's key of more than %d bytes" max_key;
    if numel > max_int / width then
      fail ctx at "a storage of more bytes than an int counts";
    let new_storage () =
      let record =
        lazy
          (let data = record key in
           let length = B.length (bytes_of data) in
           if length <> numel * width then
             Fail.malformedf "storage %S: %d bytes, %d for its persistent id"
               key length (numel * width);
           data)
      in
      let part = if swap then part dtype else 1 in
      let own = lazy (own ~part (bytes_of (Lazy.force record))) in
      { key; dtype; numel; ids = 0; views = 0; record; own }
    in
    let s =
      match Hashtbl.find_opt table key with
      | Some s -> s
      | None ->
          let s = new_storage () in
          Hashtbl.add table key s;
          s
    in
    if s.numel <> numel || (s.dtype <> dtype && numel > 0) then
      fail ctx at "storage %S named with two dtypes or lengths" key;
    s.ids <- s.ids + 1;
    (s, width)
  in
  let storage_of at id =
    let class_, key, numel, view =
      match id with
      | P.Node { kind = Tuple a; _ } -> (
          match (a, legacy) with
          | [| String "storage"; Global c; String k; String _; Int n |], false
            when n >= 0 ->
              (c, k, n, P.Null)
          | [| String "storage"; Global c; String k; String _; Int n; v |], true
            when n >= 0 ->
              (c, k, n, v)
          | _ -> fail ctx at "a persistent id that names no storage")
      | _ -> fail ctx at "a persistent id that names no storage"
    in
    let dtype = storage_class ctx at class_ in
    let storage, width = storage at key dtype numel in
    match view with
    | Null -> { storage; first = 0; length = numel * width; dtype }
    | Node { kind = Tuple [| String _; Int offset; Int size |]; _ }
      when offset >= 0 && size >= 0 && offset <= numel && size <= numel - offset
      ->
        { storage; first = offset * width; length = size * width; dtype }
    | _ -> fail ctx at "a storage view that does not lie in its storage"
  in
  let id (at, id) =
    match id with
    | P.Node { kind = Tuple [| String "module"; class_; _; _ |]; _ } when legacy
      ->
        Class class_
    | _ -> Storage (storage_of at id)
  in
  (table, Array.map id ids)

(* Tensors *)

(* [view l at r dt ~offset ~shape ~strides] is the tensor of [dt] elements laid
   out over the storage [r], [offset] and [strides] in elements. A dtype nx
   lacks reads its elements' bytes, so positions, strides and shape gain a
   factor or an axis of its width. *)
let view l at r dt ~offset ~shape ~strides =
  let w = width dt and s = r.storage in
  let past () = fail l.ctx at "a view that reaches past its storage" in
  if r.first mod w <> 0 then
    fail l.ctx at "a view at no multiple of its elements' size";
  if List.length shape <> List.length strides then
    fail l.ctx at "a shape and strides of different lengths";
  let scale k x = if x > max_int / k then past () else x * k in
  let any, size, shape, strides, offset =
    match dt with
    | Nx any -> (any, w, shape, strides, offset)
    | Raw { bytes = 1; _ } -> (D.Any D.Uint8, 1, shape, strides, offset)
    | Raw { bytes = k; _ } ->
        ( D.Any D.Uint8,
          1,
          shape @ [ k ],
          List.map (scale k) strides @ [ 1 ],
          scale k offset )
  in
  let shape = Iarray.of_list shape in
  Option.iter (fail l.ctx at "%s") (L.refusal shape);
  let first = r.first / size in
  if offset > max_int - first then past ();
  let layout =
    try L.v ~offset:(first + offset) ~strides:(Iarray.of_list strides) shape
    with Invalid_argument _ -> past ()
  in
  if snd (L.span layout) > (r.first + r.length) / size then past ();
  (* One tensor owns the memory of its storage, which its donation may write;
     several share it, and theirs write new memory. A storage has an id a
     tensor, as torch writes them. *)
  if s.views = s.ids then
    fail l.ctx at "storage %S read by more tensors than its ids" s.key;
  s.views <- s.views + 1;
  let mapped =
    match Lazy.force s.record with
    | Zip.Stored b when not l.swap -> Storage.mapped b (alignment dt)
    | Zip.Stored _ | Zip.Inflated _ -> None
  in
  match (mapped, any) with
  | Some b, _ -> Storage.value ~big:Sys.big_endian b any layout
  | None, D.Any nx ->
      if l.swap && part dt <> part s.dtype then
        fail l.ctx at
          "storage %S of another byte order than the host's, read at a dtype \
           whose bytes the file does not order"
          s.key;
      let a = A.v nx layout (Lazy.force s.own) in
      if s.ids = 1 then Nx.P (Nx.Repr.unsafe_of_array Nx.Host.v a)
      else Nx.P (Nx.Repr.of_array Nx.Host.v a)

(* [rebuild l at g r args] is the value of [torch._utils]'s call [g] over the
   storage [r], given after it [args]: offset, size and stride; then for v2
   [requires_grad] and hooks, for v3 a dtype too, and optional metadata. A
   tensor with hooks, which are code, or with metadata, such as a conjugate bit,
   which the storage's elements lack, is an object. *)
let rebuild l at g r args =
  let named = function
    | Global g when String.starts_with ~prefix:"torch." g ->
        dtype_of l.ctx at (String.sub g 6 (String.length g - 6))
    | _ -> fail l.ctx at "a dtype that is not a torch.dtype"
  in
  let offset, shape, strides, hooks, dt, metadata =
    match (g, args) with
    | "torch._utils._rebuild_tensor", [ o; List s; List t ] ->
        (o, s, t, Null, r.dtype, Null)
    | "torch._utils._rebuild_tensor_v2", [ o; List s; List t; Bool _; h ] ->
        (o, s, t, h, r.dtype, Null)
    | "torch._utils._rebuild_tensor_v2", [ o; List s; List t; Bool _; h; m ] ->
        (o, s, t, h, r.dtype, m)
    | "torch._utils._rebuild_tensor_v3", [ o; List s; List t; Bool _; h; dt ] ->
        (o, s, t, h, named dt, Null)
    | "torch._utils._rebuild_tensor_v3", [ o; List s; List t; Bool _; h; dt; m ]
      ->
        (o, s, t, h, named dt, m)
    | _ -> fail l.ctx at "%s with arguments it does not take" g
  in
  let natural = function
    | Int i when i >= 0 -> i
    | _ -> fail l.ctx at "an offset, shape or stride that is no natural number"
  in
  let empty = function Null | Dict [] -> true | _ -> false in
  let offset = natural offset and shape = List.map natural shape in
  let strides = List.map natural strides in
  if empty hooks && empty metadata then
    Tensor (view l at r dt ~offset ~shape ~strides)
  else Object g

(* Values *)

(* [latin1 s] is the bytes whose latin-1 is the UTF-8 [s], if any. *)
let latin1 s =
  let b = Buffer.create (String.length s) in
  let rec go i =
    if i = String.length s then Some (Buffer.contents b)
    else
      let d = String.get_utf_8_uchar s i in
      let u = Uchar.to_int (Uchar.utf_decode_uchar d) in
      if u > 0xff then None
      else begin
        Buffer.add_uint8 b u;
        go (i + Uchar.utf_decode_length d)
      end
  in
  go 0

(* The deepest value a load reads, so that a walk of one may recurse. And the
   values one may hold, counted at each place that holds them, past the pickle's
   length: a value that holds another twice, which holds another twice, doubles
   with each few bytes. The second is what a walk counts in a second or two. *)
let max_depth = 10_000
let max_shared = 1 lsl 26

let grow l at n =
  l.size <- l.size + n;
  if l.size > l.max_size then
    fail l.ctx at "a value that holds more than %d values" l.max_size

let reach l at depth =
  if depth > max_depth then
    fail l.ctx at "a value nested deeper than %d values" max_depth;
  l.deepest <- Int.max l.deepest depth

(* The calls a load reads as the values they build. *)
let vocabulary =
  [
    "collections.OrderedDict";
    "collections.Counter";
    "builtins.set";
    "builtins.frozenset";
    "builtins.complex";
    "builtins.bytes";
    "builtins.bytearray";
    "_codecs.encode";
    "torch.Size";
    "torch._utils._rebuild_tensor";
    "torch._utils._rebuild_tensor_v2";
    "torch._utils._rebuild_tensor_v3";
    "torch._utils._rebuild_parameter";
    "torch._utils._rebuild_parameter_with_state";
  ]

(* [applied c] is what [c] calls and on what. PyTorch writes a Parameter or a
   plain tensor that has Python attributes as a call given them, and [applied]
   is then the call that builds it without them. A tensor of another class may
   mean something else by its elements, and is opaque. *)
let applied (c : P.call) =
  match (c.fn, c.args) with
  | ( Global "torch._utils._rebuild_parameter_with_state",
      [| data; grad; hooks; _ |] ) ->
      (P.Global "torch._utils._rebuild_parameter", [| data; grad; hooks |])
  | ( Global "torch._tensor._rebuild_from_type_v2",
      [|
        Global f as fn; Global "torch.Tensor"; Node { kind = Tuple args; _ }; _;
      |] )
    when String.starts_with ~prefix:"torch._utils._rebuild_tensor" f ->
      (fn, args)
  | fn_args -> fn_args

(* [value l ~depth ~at v] is the value of [v], which the node made at byte [at]
   holds. Each node is read once, from the pickle's value down, so a part that
   only opaque calls are given is never read. *)
let rec value l ~depth ~at (v : P.value) =
  match v with
  | Node n -> (
      match l.nodes.(n.id) with
      | Read r ->
          grow l at r.size;
          reach l at (depth + r.height);
          r.value
      | Reading -> fail l.ctx at "a value that holds itself"
      | Unread ->
          let size = l.size and deepest = l.deepest in
          l.nodes.(n.id) <- Reading;
          grow l at 1;
          l.deepest <- 0;
          reach l at depth;
          let value = node l ~depth:(depth + 1) n in
          let size = l.size - size and height = l.deepest - depth in
          l.nodes.(n.id) <- Read { value; size; height };
          l.deepest <- Int.max deepest l.deepest;
          value)
  | scalar -> (
      grow l at 1;
      match scalar with
      | Null -> Null
      | Bool b -> Bool b
      | Int i -> Int i
      | Long s -> Long s
      | Float f -> Float f
      | String s -> String s
      | Bytes s -> Bytes s
      | Global g -> Global g
      | Node _ -> assert false)

and node l ~depth (n : P.node) =
  let value = value l ~depth ~at:n.at in
  let values d = List.map value (Dynarray.to_list d) in
  let entries d =
    let entry (k, v) =
      let k = value k in
      (k, value v)
    in
    Dict (List.map entry (Dynarray.to_list d))
  in
  match n.kind with
  | Tuple a -> List (List.map value (Array.to_list a))
  | List d -> List (values d)
  | Set d -> Set (values d)
  | Dict d -> entries d
  | Bytearray s -> Bytes s
  | Persistent i -> (
      match l.ids.(i) with
      | Class class_ -> value class_
      | Storage r ->
          let shape = [ r.length / width r.dtype ] in
          Tensor (view l n.at r r.dtype ~offset:0 ~shape ~strides:[ 1 ]))
  | New { class_ = Global "argparse.Namespace"; states } -> (
      match states with
      | [] -> Dict []
      | [ (at, (Node { kind = Dict _; changed; _ } as options)) ]
        when changed < at ->
          value options
      | _ -> fail l.ctx n.at "argparse.Namespace with what it does not take")
  | New { class_; _ } -> (
      match value class_ with
      | Global g | Object g -> Object g
      | _ -> fail l.ctx n.at "an object of a value that is no class")
  | Call c -> (
      let fn, args = applied c in
      match value fn with
      | Global g when List.mem g vocabulary -> call l n c g args value entries
      | Global g | Object g -> Object g
      | _ -> fail l.ctx n.at "a call of a value that is not callable")

(* [call l n c g args value entries] is what the call [c] of the vocabulary's
   [g] to [args] builds, refused if it has an argument, a state, items or
   entries [g] does not take. Python gives a call its arguments as they are
   then, so one that gains items later is refused. *)
and call l n c g args value entries =
  let refuse () =
    fail l.ctx n.at "%s with arguments, items or a state it does not take" g
  in
  let held = Dynarray.length c.entries > 0 || c.built in
  if Dynarray.length c.items > 0 then refuse ();
  if held && g <> "collections.OrderedDict" then refuse ();
  let finished = function
    | P.Node a when a.changed > n.at -> refuse ()
    | _ -> ()
  in
  Array.iter finished args;
  match (g, Array.to_list args) with
  | ( ( "torch._utils._rebuild_tensor" | "torch._utils._rebuild_tensor_v2"
      | "torch._utils._rebuild_tensor_v3" ),
      Node { kind = Persistent i; _ } :: args ) -> (
      match l.ids.(i) with
      | Storage r -> rebuild l n.at g r (List.map value args)
      | Class _ -> refuse ())
  | _, args -> (
      match (g, List.map value args) with
      | "collections.OrderedDict", [] -> entries c.entries
      | "collections.OrderedDict", [ List pairs ]
        when Dynarray.is_empty c.entries ->
          (* As Python 2 writes one. *)
          let pair = function List [ k; v ] -> (k, v) | _ -> refuse () in
          Dict (List.map pair pairs)
      | "collections.Counter", [] -> Dict []
      | "collections.Counter", [ Dict d ] -> Dict d
      | ("builtins.set" | "builtins.frozenset"), [] -> Set []
      | ("builtins.set" | "builtins.frozenset"), [ List xs ] -> Set xs
      | "builtins.complex", [ re; im ] ->
          let part = function
            | Int i -> Float.of_int i
            | Float f -> f
            | _ -> refuse ()
          in
          Complex { re = part re; im = part im }
      | ("builtins.bytes" | "builtins.bytearray"), [] -> Bytes ""
      | ("builtins.bytes" | "builtins.bytearray"), [ Bytes b ] -> Bytes b
      | ( ("_codecs.encode" | "builtins.bytearray"),
          [ String s; String ("latin1" | "latin-1") ] ) -> (
          (* Each call copies [s], which the pickle may hold once. *)
          grow l n.at (String.length s);
          match latin1 s with Some b -> Bytes b | None -> refuse ())
      | "torch.Size", [ List shape ] -> List shape
      | ( "torch._utils._rebuild_parameter",
          [ ((Tensor _ | Object _) as x); Bool _; (Null | Dict []) ] ) ->
          x
      | _ -> refuse ())

(* [read ~ctx ~swap ids ~length d] is the value of the decoded pickle [d] of at
   most [length] bytes, whose persistent ids are [ids]. *)
let read ~ctx ~swap ids ~length (d : P.decoded) =
  let nodes = Array.make d.nodes Unread in
  let max_size = Int.max max_shared length in
  let l = { ctx; swap; ids; nodes; size = 0; max_size; deepest = 0 } in
  value l ~depth:1 ~at:0 d.value

(* Containers *)

let zip_signature = "PK\003\004"

(* The legacy format's magic number, 0x1950A86A20F9469CFC6C, as LONG1's bytes,
   and its version ([torch/serialization.py]). *)
let magic = "\x6c\xfc\x9c\x46\xf9\x20\x6a\xa8\x50\x19"
let legacy_version = 1001

(* The most bytes of a pickle that is longer than its file, so compressed in it.
   torch compresses nothing, and beside its weights a checkpoint that was
   compressed later is longer than its pickle. DEFLATE could state a pickle of a
   thousand times the file, and a byte of one, such as an empty list, can take
   two hundred in memory. *)
let max_compressed = 1 lsl 22

(* A tar archive's [ustar] mark, at byte 257 of its first header. *)
let tar_mark = "ustar"
let tar_mark_at = 257

let decode ~ctx b ~pos =
  try Storage.read b (fun data -> P.decode data ~pos)
  with Fail.Malformed m -> Fail.malformedf "%s: %s" ctx m

let load_zip file =
  let zip = Zip.open_in file in
  let prefix =
    match Zip.entries zip with
    | [] -> Fail.malformed "a zip archive with no entry"
    | e :: _ -> (
        match String.index_opt (Zip.name e) '/' with
        | Some i -> String.sub (Zip.name e) 0 (i + 1)
        | None ->
            Fail.malformed
              "a zip archive whose first entry lies in no directory")
  in
  let find name = Zip.find zip (prefix ^ name) in
  if Option.is_some (find "constants.pkl") then
    Fail.malformed "a TorchScript archive, which torch.jit.load reads";
  let entry name =
    match find name with
    | Some e -> e
    | None -> Fail.malformedf "no %s entry" (prefix ^ name)
  in
  let swap =
    match find "byteorder" with
    | None -> Sys.big_endian
    | Some e when Zip.size e > String.length "little" ->
        Fail.malformedf "a byteorder of %d bytes" (Zip.size e)
    | Some e -> (
        let b = bytes_of (Zip.read zip e) in
        match Storage.string b ~pos:0 (B.length b) with
        | "little" -> Sys.big_endian
        | "big" -> not Sys.big_endian
        | s -> Fail.malformedf "the byte order %S" s)
  in
  let ctx = "data.pkl" in
  let pickle = entry ctx in
  let length = Zip.size pickle in
  if length > Int.max max_compressed (B.length file) then
    Fail.malformedf "%s: %d bytes, compressed in a file of %d: more than %d" ctx
      length (B.length file) max_compressed;
  let d = decode ~ctx (bytes_of (Zip.read zip pickle)) ~pos:0 in
  if d.stop <> length then
    Fail.malformedf "data.pkl: byte %d: bytes after its STOP" d.stop;
  let record key = Zip.read zip (entry ("data/" ^ key)) in
  let _, ids = storages ~ctx ~legacy:false ~swap record d.ids in
  read ~ctx ~swap ids ~length d

(* A legacy file is five pickles, then the storages in the order of their keys,
   the fifth's list: each its element count as a little-endian int64, then its
   elements, little-endian. *)
let load_legacy file =
  let pages = Storage.host file in
  let next pos what =
    let d = decode ~ctx:(Printf.sprintf "the %s's pickle" what) pages ~pos in
    (d, d.stop)
  in
  let m, pos = next 0 "magic number" in
  if m.value <> Long magic then
    Fail.malformed "neither a zip archive nor PyTorch's legacy format";
  let v, pos = next pos "version" in
  if v.value <> Int legacy_version then
    Fail.malformed "a legacy format version other than 1001";
  let _, pos = next pos "system information" in
  let start = pos in
  let d, pos = next pos "value" in
  let length = pos - start in
  let keys, pos = next pos "storage keys" in
  let keys =
    match keys.value with
    | Node { kind = List keys; _ } -> Dynarray.to_list keys
    | _ -> Fail.malformed "storage keys that are no list"
  in
  let ctx = "the value's pickle" and swap = Sys.big_endian in
  let records = Hashtbl.create ~random:true 64 in
  let record key =
    match Hashtbl.find_opt records key with
    | Some b -> Zip.Stored b
    | None ->
        Fail.malformedf "storage %S, which the storage keys do not list" key
  in
  let storages, ids = storages ~ctx ~legacy:true ~swap record d.ids in
  let add pos = function
    | P.String key ->
        let s =
          match Hashtbl.find_opt storages key with
          | Some s -> s
          | None ->
              Fail.malformedf "storage %S, which the value does not name" key
        in
        if Hashtbl.mem records key then
          Fail.malformedf "storage %S listed twice" key;
        let count = String.get_int64_le (Storage.string pages ~pos 8) 0 in
        if count <> Int64.of_int s.numel then
          Fail.malformedf "storage %S: %Ld elements, %d for its persistent id"
            key count s.numel;
        let length = s.numel * width s.dtype in
        if length > B.length pages - pos - 8 then
          Fail.malformedf "storage %S: the file ends inside it" key;
        Hashtbl.add records key (B.view pages ~first:(pos + 8) ~length);
        pos + 8 + length
    | _ -> Fail.malformed "a storage key that is no string"
  in
  let stop = List.fold_left add pos keys in
  if stop <> B.length pages then
    Fail.malformedf "byte %d: bytes after the last storage" stop;
  read ~ctx ~swap ids ~length d

let load file =
  let length = B.length file in
  let head n = if length >= n then Storage.string file ~pos:0 n else "" in
  if head 4 = zip_signature then load_zip file
  else if
    length >= tar_mark_at + String.length tar_mark
    && Storage.string file ~pos:tar_mark_at (String.length tar_mark) = tar_mark
  then Fail.malformed "the tar archive of PyTorch before 0.1.10"
  else load_legacy file

(* Reading a value *)

let path_name = function
  | [] | [ "" ] -> "the value"
  | path -> String.concat "." (List.rev path)

(* The most bytes of a value's tensors' names, past any checkpoint's: a name is
   its path's keys, so a deep tensor under one long key, or one tensor in many
   places, has names far longer than the file. *)
let max_names = 1 lsl 24

(* [tensors v] walks [v] with each value's path, its components in reverse, or
   [None] under a key that names nothing or in a set. *)
let tensors v =
  let fail path fmt =
    let at = path_name (Option.value ~default:[] path) in
    Fail.failf ("Nx_io.Pytorch.tensors: %s: " ^^ fmt) at
  in
  let names = Hashtbl.create ~random:true 64 in
  let length = ref 0 in
  let rec walk path acc v =
    let under c = Option.map (List.cons c) path in
    let item (i, acc) x = (i + 1, walk (under (string_of_int i)) acc x) in
    let entry acc (k, x) =
      let path =
        match k with
        | String s -> under s
        | Int i -> under (string_of_int i)
        | _ -> None
      in
      walk path (walk None acc k) x
    in
    match v with
    | Tensor x -> (
        match path with
        | None ->
            fail path "a tensor under a key that names nothing, or in a set"
        | Some ([] | [ "" ]) -> fail path "a tensor with the empty name"
        | Some p ->
            (* A dot lies between two keys. *)
            let add n k = n + String.length k + 1 in
            length := List.fold_left add (!length - 1) p;
            if !length > max_names then
              Fail.failf
                "Nx_io.Pytorch.tensors: names of more than %d bytes in all"
                max_names;
            let name = path_name p in
            if Hashtbl.mem names name then
              fail path "two tensors have this name";
            Hashtbl.add names name ();
            (name, x) :: acc)
    | Object o ->
        fail path "%s, an object, whose call may have been given a tensor" o
    | Dict kvs -> List.fold_left entry acc kvs
    | List xs -> snd (List.fold_left item (0, acc) xs)
    | Set xs -> List.fold_left (walk None) acc xs
    | Null | Bool _ | Int _ | Long _ | Float _ | Complex _ | String _ | Bytes _
    | Global _ ->
        acc
  in
  Archive.of_list (walk (Some []) [] v)

let kind = function
  | Null -> "None"
  | Bool _ -> "a bool"
  | Int _ | Long _ -> "an int"
  | Float _ -> "a float"
  | Complex _ -> "a complex"
  | String _ -> "a str"
  | Bytes _ -> "bytes"
  | List _ -> "a list"
  | Set _ -> "a set"
  | Dict _ -> "a dict"
  | Tensor _ -> "a tensor"
  | Global g -> "the global " ^ g
  | Object o -> "an object " ^ o

(* Of a key given twice Python keeps the last value. An object may equal a
   string, as numpy's [str_] and an enum of strings do. *)
let find path v =
  let rec go seen v = function
    | [] -> Some v
    | k :: rest -> (
        match v with
        | Dict kvs -> (
            let value = function
              | String s, x when s = k -> Some x
              | _ -> None
            in
            let object_key = function Object o, _ -> Some o | _ -> None in
            match List.find_map value (List.rev kvs) with
            | Some x -> go (k :: seen) x rest
            | None -> (
                match List.find_map object_key kvs with
                | None -> None
                | Some o ->
                    Fail.failf
                      "Nx_io.Pytorch.find: %s: no such string, but a key that \
                       is an object %s, which may equal it"
                      (path_name (k :: seen))
                      o))
        | v ->
            Fail.failf "Nx_io.Pytorch.find: %s: %s, not a dict" (path_name seen)
              (kind v))
  in
  go [] v path
