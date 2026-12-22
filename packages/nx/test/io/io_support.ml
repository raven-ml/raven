(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Files, values compared bit for bit, traced values, and values drawn to break
   a format: every dtype it holds, no element or one, strided and broadcast
   views, NaN with a payload and signalling, -0., infinities and the integers'
   bounds. *)

open Windtrap
module A = Nx_array
module D = Nx_array.Dtype
module L = Nx_array.Layout

(* Files *)

let fixture name = Filename.concat "support" name
let read path = In_channel.with_open_bin path In_channel.input_all

let byte_offset ?(start = 0) s sub =
  require_some
    ~msg:(Printf.sprintf "%S from byte %d" sub start)
    (String.find_first ~sub ~start s)

(* Names in these ZIP fixtures start just after the fixed header. *)
let zip_record kind s name =
  let signature, width =
    match kind with
    | `Local -> ("PK\003\004", 30)
    | `Central -> ("PK\001\002", 46)
  in
  let rec seek start =
    let i = byte_offset ~start s signature in
    if String.sub s (i + width) (String.length name) = name then i
    else seek (i + 1)
  in
  seek 0

let write path s =
  Out_channel.with_open_bin path (fun oc -> Out_channel.output_string oc s)

let file ?(suffix = "") s =
  let path = temp_file ~suffix () in
  write path s;
  path

(* [fails ~path f] asserts that [f ()] is [Error m], [m] starting with [path]
   and holding [naming]. *)
let fails ?(naming = "") ~path f =
  match f () with
  | Ok _ -> fail "decoded"
  | Error m ->
      starts_with ~prefix:(path ^ ": ") m;
      if naming <> "" then contains ~sub:naming m

let le_bytes n v = String.init n (fun i -> Char.chr ((v lsr (8 * i)) land 0xff))
let hdf5_undefined = String.make 8 '\xff'

(* [hdf5_header messages] is an HDF5 object header of version 1 (FMT3, IV.A.1.a)
   that holds [messages], each a type and its data, which it pads to 8 bytes. *)
let hdf5_header messages =
  let message (kind, data) =
    let padding = String.make (-String.length data land 7) '\000' in
    let data = data ^ padding in
    le_bytes 2 kind ^ le_bytes 2 (String.length data) ^ le_bytes 4 0 ^ data
  in
  let body = String.concat "" (List.map message messages) in
  "\001\000"
  ^ le_bytes 2 (List.length messages)
  ^ le_bytes 4 1
  ^ le_bytes 4 (String.length body)
  ^ le_bytes 4 0 ^ body

(* The link info message (FMT3, IV.A.2.c) of a group whose links lie in its
   header: no fractal heap. *)
let link_info = (0x02, "\000\000" ^ String.make 16 '\xff')

(* [hdf5_file ?tail messages] is an HDF5 file (FMT3) of superblock version 0,
   whose root group's object header lies at byte [hdf5_root] and holds
   [messages]. [tail] follows the header. *)
let hdf5_root = 96

let hdf5_file ?(tail = "") messages =
  let header = hdf5_header messages in
  let eof = hdf5_root + String.length header + String.length tail in
  "\137HDF\r\n\026\n\000\000\000\000\000\008\008\000" ^ le_bytes 2 4
  ^ le_bytes 2 16 ^ le_bytes 4 0 ^ le_bytes 8 0 ^ hdf5_undefined
  ^ le_bytes 8 eof ^ hdf5_undefined ^ le_bytes 8 0 ^ le_bytes 8 hdf5_root
  ^ String.make 24 '\000' ^ header ^ tail

(* [hdf5_symbols ~at heap entries] is the message of a symbol table and the
   bytes from byte [at] that hold it (FMT3, III.A.1, III.B and III.D): a B-tree
   node, its symbol table nodes and the local heap [heap]. Each entry is its
   name's offset in [heap] and its target: an object header's address, or the
   offset of a soft link's path. *)
let hdf5_symbols ~at heap entries =
  let entry (name, target) =
    match target with
    | `Hard a -> le_bytes 8 name ^ le_bytes 8 a ^ String.make 24 '\000'
    | `Soft path ->
        le_bytes 8 name ^ hdf5_undefined ^ le_bytes 4 2 ^ le_bytes 4 0
        ^ le_bytes 4 path ^ String.make 12 '\000'
  in
  (* The most entries a node's 16-bit count holds. *)
  let most = 0xffff in
  let count = Array.length entries in
  let nodes = (count + most - 1) / most in
  let first = at + 32 + (16 * nodes) in
  let node k =
    let n = Int.min most (count - (k * most)) in
    "SNOD\001\000" ^ le_bytes 2 n
    ^ String.concat "" (List.init n (fun i -> entry entries.((k * most) + i)))
  in
  let child k = le_bytes 8 0 ^ le_bytes 8 (first + (k * (8 + (40 * most)))) in
  let tables = String.concat "" (List.init nodes node) in
  let heap_at = first + String.length tables in
  let bytes =
    "TREE\000\000" ^ le_bytes 2 nodes ^ hdf5_undefined ^ hdf5_undefined
    ^ String.concat "" (List.init nodes child)
    ^ le_bytes 8 0 ^ tables ^ "HEAP" ^ le_bytes 4 0
    ^ le_bytes 8 (String.length heap)
    ^ le_bytes 8 1
    ^ le_bytes 8 (heap_at + 32)
    ^ heap
  in
  ((0x11, le_bytes 8 at ^ le_bytes 8 heap_at), bytes)

(* Where the tail of a file whose root group has one symbol table starts. *)
let hdf5_tail = hdf5_root + 16 + 8 + 16

let invalid ~by f =
  raises_match (Exn.invalid_arg ~sub:(by ^ ": ")) (fun () -> ignore (f ()))

(* [buffer s] is a bigarray of the bytes of [s] and the host buffer over it,
   whose bytes a test changes in place through the bigarray. *)
let buffer s =
  let a = Bigarray.(Array1.create int8_unsigned c_layout (String.length s)) in
  String.iteri (fun i c -> a.{i} <- Char.code c) s;
  (a, Rig.Buffer.of_bigarray a)

(* [missing r] is [r] of a partial read with the ranges it lacks as its error; a
   malformed file fails the test. *)
let missing = function
  | Ok x -> Ok x
  | Error (`Missing rs) -> Error rs
  | Error (`Malformed m) -> fail m

(* [malformed r] is [r] of a partial read with the message of a malformed file
   as its error; a lacking range fails the test. *)
let malformed = function
  | Ok x -> Ok x
  | Error (`Malformed m) -> Error m
  | Error (`Missing rs) -> failf "%d ranges lacking" (List.length rs)

(* [loads_or_fails f] asserts that [f ()] is a result, never an exception:
   corrupted bytes give [Error]. *)
let loads_or_fails f =
  match f () with
  | Ok _ | Error _ -> ()
  | exception e -> failf "raised %s" (Printexc.to_string e)

let flip c = Char.chr (Char.code c lxor 0xff)
let flip_byte s i = String.mapi (fun j c -> if i = j then flip c else c) s

(* [write_at path pos s] writes [s] over the file [path] from byte [pos], and
   never truncates it: Windows refuses to truncate a file whose pages an earlier
   load mapped, until rig reclaims the load's collected buffers
   ({!Rig_disk.section-borrows}). *)
let write_at path pos s =
  Out_channel.with_open_gen [ Open_wronly; Open_binary ] 0 path (fun oc ->
      Out_channel.seek oc (Int64.of_int pos);
      Out_channel.output_string oc s)

(* [within_budget f] is [f ()] with the host's budget at the memory it holds now
   and 256 MiB more, restored after: a load that sizes a Rig buffer from a
   hostile header raises [Rig.Out_of_memory] rather than take the machine's
   memory. The budget counts Rig's buffers and mappings alone, a file a load
   maps included, so the margin is far above every fixture; what a load sizes in
   the OCaml heap is test_hostile.ml's, under a limit of its process's
   memory. *)
let within_budget f =
  let old = Rig.budget Rig.host in
  Rig.set_budget Rig.host (Rig.allocated Rig.host + (256 lsl 20));
  Fun.protect ~finally:(fun () -> Rig.set_budget Rig.host old) f

(* A decoder refuses malformed bytes within the memory budget and names the
   input in its error. *)
let rejects ?naming decode ~name bytes =
  within_budget @@ fun () ->
  fails ?naming ~path:name (fun () -> decode ~name (Rig.Buffer.of_string bytes))

(* Every proper prefix of [whole] is [Error] within the budget, its message
   starting with the decoder's name. Each prefix is a view of one buffer. *)
let prefixes_fail decode whole =
  let _, b = buffer whole in
  within_budget @@ fun () ->
  for n = 0 to String.length whole - 1 do
    match decode ~name:"prefix" (Rig.Buffer.view b ~first:0 ~length:n) with
    | Ok _ -> failf "the prefix of %d bytes decoded" n
    | Error m -> starts_with ~prefix:"prefix: " m
  done

(* Every byte of [whole] below [upto], flipped, decodes or fails within the
   budget, each flip made and undone in place in one buffer. *)
let flips_load_or_fail decode ?(upto = max_int) whole =
  let a, b = buffer whole in
  within_budget @@ fun () ->
  for i = 0 to Int.min upto (String.length whole) - 1 do
    a.{i} <- Char.code (flip whole.[i]);
    loads_or_fails (fun () -> decode ~name:"flipped" b);
    a.{i} <- Char.code whole.[i]
  done

(* [drop_pages path] writes the file [path]'s dirty pages to storage and drops
   its cached pages, so that the next read reaches storage: [0], or the errno;
   [-1] off Linux. *)
external drop_pages : string -> int = "nx_io_test_drop_pages"

(* [resident path] is, for each page of the file [path], whether the system
   holds it in memory: Linux only. *)
external resident : string -> string = "nx_io_test_resident"

(* [page_size ()] is the size of [resident]'s pages: Linux only. *)
external page_size : unit -> int = "nx_io_test_page_size"

(* [storage path] is the bytes of storage the file [path] takes, or [-1] where
   the system states none, as on Windows. *)
external storage : string -> int = "nx_io_test_storage"

(* The pages of the file [path] the system holds in memory, in order. *)
let resident_pages path =
  let r = resident path in
  List.filter (fun i -> r.[i] <> '\000') (List.init (String.length r) Fun.id)

(* [unwritten encode] is [encode] of a sink that raises [Failure]: an encoder
   refused before it writes raises its own exception. *)
let unwritten encode = encode (fun _ -> failwith "the encoder wrote")

(* [saved suffix save x] is a new file of [suffix] that [save x] wrote. *)
let saved suffix save x =
  let path = temp_file ~suffix () in
  Nx_io_unix.save path (save x) |> Result.error_to_failure;
  path

(* Memory *)

(* [settled d] is the bytes [d] holds once collected memory has returned. *)
let settled d =
  for _ = 1 to 4 do
    Gc.full_major ();
    ignore (Rig.Buffer.create d 0);
    Rig.free_cache d
  done;
  Rig.allocated d

(* [grown d make f] is [f (make ())] and the bytes [d] holds more after it, read
   once collected memory has returned. One uncounted run comes first. *)
let grown d make f =
  ignore (f (make ()));
  let x = make () in
  let before = settled d in
  let y = f x in
  (y, Rig.allocated d - before)

(* [peak f] is [f ()] and the most bytes of memory the process held while it
   ran, past what it held before; [None] where the system does not say, off
   Linux. *)
let peak f =
  (* Memory Rig keeps for reuse is held already, and would hide what [f]
     takes. *)
  ignore (settled Rig.host);
  let bytes field =
    In_channel.with_open_bin "/proc/self/status" In_channel.input_all
    |> String.split_on_char '\n'
    |> List.find_map (fun l ->
        try
          Scanf.sscanf l "%s@: %d kB" (fun f n ->
              if f = field then Some (n * 1024) else None)
        with Scanf.Scan_failure _ | End_of_file | Failure _ -> None)
    |> Option.get
  in
  (* proc(5): writing 5 resets VmHWM, the most the process held. *)
  match
    Out_channel.with_open_bin "/proc/self/clear_refs" (fun oc ->
        Out_channel.output_string oc "5")
  with
  | exception Sys_error _ -> (f (), None)
  | () ->
      let before = bytes "VmRSS" in
      let x = f () in
      (x, Some (bytes "VmHWM" - before))

(* Where a loaded value's elements lie: over the file's pages, which the host
   borrows, or in memory of its own. *)
type memory = Over_file | Own_memory

let memory_of (Nx.P x) =
  match Nx.Repr.array ~by:"test" x with
  | Some a when Rig.Buffer.is_borrowed (Nx_array.buffer a) -> Over_file
  | Some _ | None -> Own_memory

let memory =
  Testable.make ~equal:( = ) ~pp:(fun ppf m ->
      Format.pp_print_string ppf
        (match m with
        | Over_file -> "over the file's pages"
        | Own_memory -> "in memory of its own"))

(* [overlap x y] is [true] iff the elements of [x] and [y] share memory. *)
let overlap x y =
  let buffer (Nx.P x) =
    match Nx.Repr.array ~by:"test" x with
    | Some a -> Nx_array.buffer a
    | None -> failf "a value over no array"
  in
  Rig.Buffer.overlaps (buffer x) (buffer y)

(* [placed ~address ~offset s] is a host buffer of the bytes of [s] that start
   [address] bytes past a multiple of 16 and [offset] bytes into the buffer's
   memory, a bigarray's bytes. The buffer's memory starts at the byte [first] of
   a bigarray of 16 bytes more, the one [address - offset] bytes past a multiple
   of 16. *)
let placed ~address ~offset s =
  let n = String.length s and line = 16 in
  let a = Bigarray.(Array1.create int8_unsigned c_layout (offset + n + line)) in
  let whole = Rig.Buffer.of_bigarray a in
  let first =
    (address - offset - Rig.Buffer.phase whole line) land (line - 1)
  in
  let a = Bigarray.Array1.sub a first (offset + n) in
  String.iteri (fun i c -> a.{offset + i} <- Char.code c) s;
  Rig.Buffer.view (Rig.Buffer.of_bigarray a) ~first:offset ~length:n

(* Where a file's bytes lie, as [placed] puts them. *)
let placements =
  [
    ("at an aligned address", (0, 0));
    ("at an odd address", (1, 0));
    ("at an odd offset into the buffer's memory", (0, 7));
    ("at 4 bytes past 16, 4 bytes into the buffer's memory", (4, 4));
  ]

(* Whether an element of alignment [k], at most 8, at a multiple of 8 bytes into
   a file [placed ~address ~offset] starts on a multiple of [k], in the buffer's
   memory and as an address. *)
let aligned_at ~address ~offset k = address mod k = 0 && offset mod k = 0

(* Values of dtypes whose alignments are 1, 4 and 8 bytes: an element's width,
   one component's for complex64. *)
let placed_values =
  [
    (Nx.P (Nx.create Nx.uint8 [| 3 |] [| 0; 1; 255 |]), 1);
    (Nx.P (Nx.create Nx.float32 [| 3 |] [| 1.5; -0.; Float.infinity |]), 4);
    (Nx.P (Nx.create Nx.float64 [| 2 |] [| -2.25; Float.nan |]), 8);
    (Nx.P (Nx.create Nx.int64 [| 2 |] [| Int64.min_int; Int64.max_int |]), 8);
    ( Nx.P
        (Nx.create Nx.complex64 [| 2 |]
           [| { re = 1.; im = -2. }; { re = 0.5; im = 3. } |]),
      4 );
  ]

(* Values *)

let pp_shape = Nx.pp_shape

(* A byte-wide value's bytes, in C order. *)
let bytes (type v s) (x : (v, s, _) Nx.t) =
  Nx.to_array (Nx.bitcast Nx.uint8 (Nx.reshape [| Nx.numel x |] x))

let same_value (Nx.P a) (Nx.P b) =
  D.equal (Nx.dtype a) (Nx.dtype b)
  && Nx.shape a = Nx.shape b
  && bytes a = bytes b

let pp_packed ppf (Nx.P x) = Nx.pp ppf x

(* Host values compare by dtype, shape and bytes: every NaN payload counts. *)
let packed : Nx.host Nx.packed testable =
  Testable.make ~pp:pp_packed ~equal:same_value

(* Traced values *)

type ('v, 's, 'd) Nx.Prim.payload += Mark : ('v, 's, 'd) Nx.Prim.payload

(* [traced f] is [f trace] inside an interpretation, [trace x] a value of [x]'s
   form that the interpretation traces, which has no bytes. *)
let traced f =
  let mark i ~by op =
    Nx.Prim.results ~by (fun _ form -> Nx.Prim.traced i form Mark) op
  in
  Nx.Prim.interpret ~name:"test.io" Values mark (fun i ->
      f (fun x -> Nx.Prim.traced i (Nx.Prim.form x) Mark))

(* Drawn values *)

(* The values a format must keep: zeros of both signs, NaN, the infinities, the
   extremes and the least normal and subnormal magnitudes of a float format, and
   an integer format's bounds. *)
let specials (type v s) (dt : (v, s) D.t) : v list =
  match D.kind dt with
  | D.Float ->
      let f = D.float_format dt in
      [
        0.;
        -0.;
        1.;
        -1.5;
        Float.nan;
        Float.infinity;
        Float.neg_infinity;
        f.max_finite;
        -.f.max_finite;
        f.min_normal;
        f.min_normal /. 2.;
      ]
  | D.Complex ->
      [
        Complex.zero;
        { re = -0.; im = Float.nan };
        { re = Float.infinity; im = -0. };
      ]
  | D.Boolean -> [ false; true ]
  | D.Signed | D.Unsigned ->
      [ D.zero dt; D.one dt; D.min_value dt; D.max_value dt ]

(* One element of [dt] from drawn bits: any value of the format. *)
let drawn (type v s) (dt : (v, s) D.t) : v Gen.t =
  let open Gen in
  let+ data = string_of ~size:(constant (D.bytes dt 1)) char in
  let data =
    match dt with
    | D.Bool -> String.map (fun c -> Char.chr (Char.code c land 1)) data
    | _ -> data
  in
  (A.to_array (A.v dt (L.contiguous [| 1 |]) (Rig.Buffer.of_string data))).(0)

(* A special drawn by its index: [Gen.of_list] would merge [0.] and [-0.], which
   compare equal. *)
let element dt =
  let specials = Array.of_list (specials dt) in
  let special =
    Gen.map (Array.get specials) (Gen.int_range 0 (Array.length specials - 1))
  in
  Gen.frequency [ (1, special); (2, drawn dt) ]

(* How a saved value lies in memory. *)
type view = Plain | Transposed | Flipped | Broadcast

let pp_view ppf v =
  Format.pp_print_string ppf
    (match v with
    | Plain -> "plain"
    | Transposed -> "transposed"
    | Flipped -> "flipped"
    | Broadcast -> "broadcast")

type case = Case : ('v, 's) D.t * int array * 'v array * view -> case

(* What a case holds. Each draws about as often as the others, so that every
   seed reaches the cases a round trip must cover: a value of no element, a 0-d
   value, a value of one element, and values of two or more with a NaN, a [-0.]
   or both of an integer type's bounds planted among drawn elements. *)
type kind = Empty | Scalar | Single | Nan | Negative_zero | Bounds | Many

let supports kind (D.Any dt) =
  match kind with
  | Empty | Scalar | Single | Many -> true
  | Nan -> (
      match D.kind dt with
      | D.Float -> (D.float_format dt).nans
      | D.Complex -> true
      | D.Signed | D.Unsigned | D.Boolean -> false)
  | Negative_zero -> D.is D.Float dt
  | Bounds -> D.is D.Signed dt || D.is D.Unsigned dt

(* [plant kind dt vs i] puts [kind]'s special value into [vs] at [i]. *)
let plant (type v s) kind (dt : (v, s) D.t) (vs : v array) i =
  let n = Array.length vs in
  match (kind, D.kind dt) with
  | Nan, D.Float -> vs.(i) <- Float.nan
  | Nan, D.Complex -> vs.(i) <- { Complex.re = 0.; im = Float.nan }
  | Negative_zero, D.Float -> vs.(i) <- -0.
  | Bounds, (D.Signed | D.Unsigned) ->
      vs.(0) <- D.min_value dt;
      vs.(n - 1) <- D.max_value dt
  | _ -> ()

let extent = Gen.int_range 1 4

(* A shape of [kind], of at most [rank] axes. *)
let shape ~rank = function
  | Empty ->
      let open Gen in
      let* s = array ~size:(int_range 1 rank) extent in
      let+ i = int_range 0 (Array.length s - 1) in
      s.(i) <- 0;
      s
  | Scalar -> Gen.constant [||]
  | Single -> Gen.array ~size:(Gen.int_range 0 rank) (Gen.constant 1)
  | Nan | Negative_zero | Bounds | Many ->
      let open Gen in
      let+ s = array ~size:(int_range 1 rank) extent in
      if Array.fold_left ( * ) 1 s < 2 then s.(0) <- 2;
      s

let kinds = [ Empty; Scalar; Single; Nan; Negative_zero; Bounds; Many ]

(* Arrays of [dts], of at most [rank] axes, of the [kinds] drawn, laid out by
   [views]. *)
let drawn_cases ?(rank = 3) ?(kinds = kinds)
    ?(views = [ Plain; Transposed; Flipped; Broadcast ]) dts =
  let open Gen in
  let* kind = of_list kinds in
  let kind, dts =
    match List.filter (supports kind) dts with
    | [] -> (Many, dts)
    | dts -> (kind, dts)
  in
  let* (D.Any dt) = of_list ~pp:(fun ppf (D.Any dt) -> D.pp ppf dt) dts in
  let* s = shape ~rank kind in
  let n = Array.fold_left ( * ) 1 s in
  let* vs = array ~size:(constant n) (element dt) in
  let* i = int_range 0 (Int.max 0 (n - 1)) in
  let+ view = of_list views in
  plant kind dt vs i;
  Case (dt, s, vs, view)

(* Cases a law's draws reach too rarely for every run: no element, 0-d, a
   strided view holding NaN and -0., and a broadcast view holding an integer
   type's bounds. Each law gives those its generator makes as examples. *)
let empty_case = Case (D.Float32, [| 0; 3 |], [||], Plain)
let scalar_case = Case (D.Float32, [||], [| 1.5 |], Plain)

let strided_case =
  Case (D.Float32, [| 2; 2 |], [| Float.nan; -0.; 1.; 2. |], Transposed)

let broadcast_case = Case (D.Int8, [| 2 |], [| -128; 127 |], Broadcast)

let case ?rank ?kinds ?views dts =
  Gen.with_pp
    (fun ppf (Case (dt, s, _, view)) ->
      Format.fprintf ppf "%a %a %a" D.pp dt pp_shape s pp_view view)
    (drawn_cases ?rank ?kinds ?views dts)

(* The value of a case, laid out by its view. An odd number of elements holds
   its NaNs signalling, which only bits keep. *)
let value (Case (dt, s, vs, view)) =
  let x = Nx.create dt s vs in
  let x =
    if Array.length vs mod 2 = 0 then x
    else
      Nx.Repr.of_array Nx.Host.v
        (Nx_support.signalled (Option.get (Nx.Repr.array ~by:"test" x)))
  in
  match view with
  | Plain -> Nx.P x
  | Transposed -> Nx.P (Nx.transpose x)
  | Flipped -> Nx.P (Nx.flip x)
  | Broadcast -> Nx.P (Nx.broadcast_to (Array.append [| 2 |] s) x)

let has_nan (type v s) (dt : (v, s) D.t) (vs : v array) =
  match D.kind dt with
  | D.Float -> Array.exists Float.is_nan vs
  | D.Complex ->
      Array.exists
        (fun (c : Complex.t) -> Float.is_nan c.re || Float.is_nan c.im)
        vs
  | D.Signed | D.Unsigned | D.Boolean -> false

let has_negative_zero (type v s) (dt : (v, s) D.t) (vs : v array) =
  match D.kind dt with
  | D.Float -> Array.exists (fun v -> v = 0. && Float.sign_bit v) vs
  | D.Complex | D.Signed | D.Unsigned | D.Boolean -> false

let has_bounds (type v s) (dt : (v, s) D.t) (vs : v array) =
  match D.kind dt with
  | D.Signed | D.Unsigned ->
      Array.mem (D.min_value dt) vs && Array.mem (D.max_value dt) vs
  | D.Float | D.Complex | D.Boolean -> false

(* [covers c] states the cases a round trip must reach; [~empty:false] and
   [~broadcast:false] leave out the value of no element and the broadcast
   view. *)
let covers ?(empty = true) ?(broadcast = true) (Case (dt, s, vs, view)) =
  let n = Array.fold_left ( * ) 1 s in
  if empty then cover "no element" (n = 0);
  cover "0-d" (s = [||] && view <> Broadcast);
  cover "one element" (n = 1);
  cover "strided"
    ((view = Transposed && Array.length s >= 2) || (view = Flipped && n >= 2));
  if broadcast then cover "broadcast" (view = Broadcast && n >= 1);
  cover "NaN" (has_nan dt vs);
  cover "-0." (has_negative_zero dt vs);
  cover "an integer type's bounds" (has_bounds dt vs)

(* Dtypes *)

let npy_dtypes =
  D.
    [
      Any Float16;
      Any Float32;
      Any Float64;
      Any Int8;
      Any Int16;
      Any Int32;
      Any Int64;
      Any Uint8;
      Any Uint16;
      Any Uint32;
      Any Uint64;
      Any Complex64;
      Any Complex128;
      Any Bool;
    ]

let safetensors_dtypes =
  D.
    [
      Any Bool;
      Any Uint8;
      Any Int8;
      Any Float8_e5m2;
      Any Float8_e4m3fn;
      Any Int16;
      Any Uint16;
      Any Float16;
      Any Bfloat16;
      Any Int32;
      Any Uint32;
      Any Float32;
      Any Complex64;
      Any Float64;
      Any Int64;
      Any Uint64;
    ]

(* Archives *)

module Archive = Nx_io.Archive

(* An archive compares as its named values, in name order. *)
let archive = Testable.contramap Archive.to_list (list (pair string packed))
let find a name = Option.get (Archive.find name a)

let entry_names = [ "w"; "layer.0/weight"; "a b"; "é"; "日本"; "deep/er/name" ]

(* Archives of up to three values of [dts], under distinct [names], each name as
   likely as another: one in six is empty. *)
let archives ?(names = entry_names) dts =
  let open Gen in
  let* names =
    frequency
      [
        (1, constant []);
        ( 5,
          let+ names = permutation names and+ k = int_range 1 3 in
          List.filteri (fun i _ -> i < k) names );
      ]
  in
  let+ cs = list ~size:(constant (List.length names)) (case dts) in
  List.combine names cs

let archive_of entries =
  Archive.of_list (List.map (fun (n, c) -> (n, value c)) entries)

let pp_entries ppf l =
  Format.pp_print_list
    (fun ppf (n, c) ->
      Format.fprintf ppf "%s: %a" n
        (fun ppf (Case (dt, s, _, v)) ->
          Format.fprintf ppf "%a %a %a" D.pp dt pp_shape s pp_view v)
        c)
    ppf l

(* Bytes as stored *)

let pattern n seed =
  String.init n (fun i -> Char.chr (((i * 37) + seed) land 255))

(* A value's dtype, shape and bytes as stored. *)
let stored (Nx.P x) =
  let a = Option.get (Nx.Repr.array ~by:"test" (Nx.copy x)) in
  let b = Nx_array.buffer a in
  ( D.name (Nx.dtype x),
    Nx.shape x,
    String.init (Rig.Buffer.length b) (fun i ->
        let s = Bytes.create 1 in
        Rig.Buffer.blit_to_bytes b i s 0 1;
        Bytes.get s 0) )

(* Partial files *)

(* The partial file "part" of [whole] that holds the bytes [held] marks, added
   in pieces of at most 61 bytes, so that a chunk often spans several. *)
let partial whole held =
  let n = String.length whole in
  let rec from i p =
    if i = n then p
    else if not held.(i) then from (i + 1) p
    else begin
      let j = ref i in
      while !j < n && held.(!j) && !j - i < 61 do
        incr j
      done;
      from !j (Nx_io.Partial.add p ~at:i (String.sub whole i (!j - i)))
    end
  in
  from 0 (Nx_io.Partial.v ~name:"part" ~length:n)

(* [fill whole p rs] is [p] holding [whole]'s bytes of the ranges [rs]. *)
let fill whole p rs =
  List.fold_left
    (fun p (at, n) -> Nx_io.Partial.add p ~at (String.sub whole at n))
    p rs

(* What a call did: returned, lacked ranges, or raised, its message past its
   file's name. *)
type 'a outcome =
  | Done of 'a
  | Lacks of (int * int) list
  | Raised of string
  | Refused of string

let past name m =
  let prefix = name ^ ": " in
  let k = String.length prefix in
  if not (String.starts_with ~prefix m) then
    failf "%S does not start with %S" m prefix;
  String.sub m k (String.length m - k)

let outcome name f =
  match f () with
  | Ok x -> Done x
  | Error (`Missing rs) -> Lacks rs
  | Error (`Malformed m) -> Raised (past name m)
  | exception Invalid_argument m -> Refused m

let outcomes t =
  let pp ppf = function
    | Done x -> Format.fprintf ppf "Done %a" (Testable.pp t) x
    | Lacks rs ->
        Format.fprintf ppf "Lacks [%s]"
          (String.concat "; "
             (List.map (fun (a, n) -> Printf.sprintf "(%d, %d)" a n) rs))
    | Raised m -> Format.fprintf ppf "Raised %S" m
    | Refused m -> Format.fprintf ppf "Refused %S" m
  in
  let equal a b =
    match (a, b) with
    | Done x, Done y -> Testable.equal t x y
    | Done _, _ | _, Done _ -> false
    | _ -> a = b
  in
  Testable.make ~pp ~equal

let raised = function Raised _ -> true | _ -> false

(* [rs] is a list of ranges of a file of [n] bytes in normal form: not empty,
   each of a byte or more, sorted, apart, and lacking from [held]. *)
let check_ranges ~held n rs =
  if rs = [] then failf "no range";
  ignore
    (List.fold_left
       (fun prev (at, len) ->
         if len <= 0 || at < prev || at + len > n then
           failf "range (%d, %d) after byte %d, in %d bytes" at len prev n;
         for i = at to at + len - 1 do
           if held.(i) then failf "range (%d, %d) holds byte %d" at len i
         done;
         at + len + 1)
       0 rs
      : int)

let hold held rs = List.iter (fun (at, n) -> Array.fill held at n true) rs
