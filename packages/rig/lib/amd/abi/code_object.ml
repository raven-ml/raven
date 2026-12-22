(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module K = Defs.Kernel_descriptor

let strf = Printf.sprintf
let ( let* ) = Result.bind

type axis = X | Y | Z

type hidden =
  | Block_count of axis
  | Group_size of axis
  | Remainder of axis
  | Global_offset of axis
  | Grid_dims
  | Dynamic_lds_size
  | Other of string

type kernel = {
  descriptor : int;
  entry : int;
  group_segment : int;
  private_segment : int;
  kernarg_size : int;
  rsrc1 : int;
  rsrc2 : int;
  rsrc3 : int;
  wave32 : bool;
  dispatch_ptr : bool;
  private_segment_buffer : bool;
  max_threads : int;
  hidden : (hidden * int) list;
  explicit_size : int;
}

type t = {
  elf : Rig_elf.t;
  target : string;
  size : int;
  patches : (int * string) list;
  names : string array; (* every kernel's name, in increasing order *)
  records : kernel option array;
      (* each kernel's record, in the order of [names], all [Some]: [kernel]
         returns one without allocating *)
}

(* LLVM's AMDGPU relocations, ELFRelocs/AMDGPU.def. *)
let r_amdgpu_rel64 = 5

(* The bytes of an R_AMDGPU_REL64 field. *)
let rel64_bytes = 8

(* The longest image: what a GPU's 48-bit virtual addresses reach. *)
let max_size = 1 lsl 48

(* The most LDS a kernel takes: what COMPUTE_PGM_RSRC2.LDS_SIZE's 9 bits hold in
   their smallest unit, 512 bytes (AMDGPUUsage, GRANULATED_LDS_SIZE), so that a
   dispatch on any GPU sets it. *)
let max_group_segment = 511 * 512

(* The most scratch a lane takes on processor [p]: its share of a 64-lane wave's
   most, what COMPUTE_TMPRING_SIZE.WAVESIZE holds, 18 bits of 256 bytes on
   GFX12, 15 bits of 256 on GFX11 and 13 bits of 1024 before (LLVM's
   GCNSubtarget.h, getMaxWaveScratchSize). [p]'s generation is the major version
   LLVM's name starts with: "gfx1201", "gfx90a", "gfx11-generic". *)
let max_private_segment p =
  let n = String.length p in
  let digits =
    match String.index_opt p '-' with Some i -> i - 3 | None -> n - 5
  in
  let bits, unit =
    match int_of_string (String.sub p 3 digits) with
    | m when m >= 12 -> (18, 256)
    | 11 -> (15, 256)
    | _ -> (13, 1024)
  in
  ((1 lsl bits) - 1) * unit / 64

(* The processor of [o]'s flags. A generic processor's code object carries the
   version of the processor's code, which LLVM numbers from 1, in a code object
   of version 6 or later. *)
let processor (o : Rig_elf.t) =
  let mach = o.flags land Defs.ef_amdgpu_mach in
  let version =
    (o.flags land Defs.ef_amdgpu_generic_version)
    lsr Defs.ef_amdgpu_generic_version_offset
  in
  match List.assoc_opt mach Defs.processors with
  | None -> Error (strf "EF_AMDGPU_MACH 0x%x names no processor" mach)
  | Some name when not (List.mem_assoc name Defs.generic) -> Ok name
  | Some name when o.abi_version < Defs.elfabiversion_amdgpu_hsa_v6 ->
      Error
        (strf
           "%s code object has ABI version %d, expected %d (code object \
            version 6) or later"
           name o.abi_version Defs.elfabiversion_amdgpu_hsa_v6)
  | Some name when version = 0 ->
      Error
        (strf "%s code object has generic version 0, expected 1 or more" name)
  | Some name -> Ok name

(* The patch of [r]: its target's offset from the field, which REL64 writes. *)
let patch ~size i (r : Rig_elf.relocation) =
  let* () =
    if r.kind = r_amdgpu_rel64 then Ok ()
    else
      Error
        (strf "relocation %d is of kind %d, expected R_AMDGPU_REL64" i r.kind)
  in
  let* target =
    match r.symbol.place with
    | Image { offset; _ } -> Ok offset
    | Undefined | Absolute _ | Outside _ ->
        Error
          (strf "relocation %d uses %S, whose bytes the image lacks" i
             r.symbol.name)
  in
  let* addend =
    match r.addend with
    | Explicit a -> Ok a
    | Implicit _ ->
        Error (strf "relocation %d has no addend in its entry (SHT_REL)" i)
  in
  if r.offset + rel64_bytes > size then
    Error
      (strf "relocation %d patches bytes past the image's end at %d" i r.offset)
  else
    let b = Bytes.create rel64_bytes in
    (* S + A - P is a 64-bit word, which an [int] addend can take past an
       [int]'s 63 bits. S - P, both in the image, cannot. *)
    Bytes.set_int64_le b 0
      (Int64.add (Int64.of_int (target - r.offset)) (Int64.of_int addend));
    Ok (r.offset, Bytes.unsafe_to_string b)

let rec patches ~size i acc = function
  | [] -> Ok (List.rev acc)
  | r :: rs ->
      let* p = patch ~size i r in
      patches ~size (i + 1) (p :: acc) rs

(* The [n] bytes of the image at [at], which lie in it: the sections' bytes
   there, then the patches over them. *)
let read (o : Rig_elf.t) ps at n =
  let b = Bytes.make n '\000' in
  let blit src src_at dst_at len =
    let lo = Int.max at dst_at and hi = Int.min (at + n) (dst_at + len) in
    if lo < hi then
      Bytes.blit_string src (src_at + lo - dst_at) b (lo - at) (hi - lo)
  in
  let section (s : Rig_elf.section) =
    match s.offset with Some off -> blit o.file s.at off s.length | None -> ()
  in
  Iarray.iter section o.sections;
  List.iter (fun (off, p) -> blit p 0 off (String.length p)) ps;
  Bytes.unsafe_to_string b

let field s (off, width) =
  match width with
  | 2 -> String.get_uint16_le s off
  | 4 -> Int32.to_int (String.get_int32_le s off) land 0xffff_ffff
  | _ -> Int64.to_int (String.get_int64_le s off)

(* Metadata *)

(* A reader of MessagePack values (msgpack.org's spec) in the bytes of [s]
   from [pos] to [stop]. [next] reads a value's header and answers its kind;
   [n] is then an integer's value, a string's length or the elements of an
   array or a map, and [at] where a string's bytes start. [key] reads a map's
   key, whose bytes it keeps at [key_at] and [key_len]. It allocates
   nothing. *)
type reader = {
  s : string;
  mutable pos : int;
  stop : int;
  mutable n : int;
  mutable at : int;
  mutable key_at : int;
  mutable key_len : int;
}

exception Malformed

(* The kinds of value [next] answers; any other is skipped whole. *)
let k_int = 0
let k_str = 1
let k_arr = 2
let k_map = 3
let k_skipped = 4

let take r k =
  if k < 0 || r.pos + k > r.stop then raise_notrace Malformed;
  let at = r.pos in
  r.pos <- at + k;
  at

let uint r k =
  let at = take r k in
  let v = ref 0 in
  for i = 0 to k - 1 do
    v := (!v lsl 8) lor String.get_uint8 r.s (at + i)
  done;
  !v

let sint r k =
  let v = uint r k and bits = 8 * k in
  if bits < 64 && v land (1 lsl (bits - 1)) <> 0 then v - (1 lsl bits) else v

let answer r kind n =
  r.n <- n;
  kind

let str r n =
  r.at <- take r n;
  answer r k_str n

let skip r k =
  ignore (take r k);
  k_skipped

let byte r =
  let at = r.pos in
  if at >= r.stop then raise_notrace Malformed;
  r.pos <- at + 1;
  Char.code (String.unsafe_get r.s at)

(* Raises [Malformed] past [stop] or at 0xc1, which starts no value. *)
let next r =
  match byte r with
  | b when b < 0x80 -> answer r k_int b
  | b when b < 0x90 -> answer r k_map (b land 0xf)
  | b when b < 0xa0 -> answer r k_arr (b land 0xf)
  | b when b < 0xc0 -> str r (b land 0x1f)
  | b when b >= 0xe0 -> answer r k_int (b - 0x100)
  | 0xc0 | 0xc2 | 0xc3 -> k_skipped
  | 0xc4 -> skip r (uint r 1)
  | 0xc5 -> skip r (uint r 2)
  | 0xc6 -> skip r (uint r 4)
  | 0xc7 -> skip r (uint r 1 + 1)
  | 0xc8 -> skip r (uint r 2 + 1)
  | 0xc9 -> skip r (uint r 4 + 1)
  | 0xca -> skip r 4
  | 0xcb -> skip r 8
  | 0xcc -> answer r k_int (uint r 1)
  | 0xcd -> answer r k_int (uint r 2)
  | 0xce -> answer r k_int (uint r 4)
  | 0xcf -> answer r k_int (uint r 8)
  | 0xd0 -> answer r k_int (sint r 1)
  | 0xd1 -> answer r k_int (sint r 2)
  | 0xd2 -> answer r k_int (sint r 4)
  | 0xd3 -> answer r k_int (sint r 8)
  | 0xd4 -> skip r 2
  | 0xd5 -> skip r 3
  | 0xd6 -> skip r 5
  | 0xd7 -> skip r 9
  | 0xd8 -> skip r 17
  | 0xd9 -> str r (uint r 1)
  | 0xda -> str r (uint r 2)
  | 0xdb -> str r (uint r 4)
  | 0xdc -> answer r k_arr (uint r 2)
  | 0xdd -> answer r k_arr (uint r 4)
  | 0xde -> answer r k_map (uint r 2)
  | 0xdf -> answer r k_map (uint r 4)
  | _ -> raise_notrace Malformed

(* The values that follow the header [next] read as [kind]. *)
let values r kind =
  if kind = k_map then 2 * r.n else if kind = k_arr then r.n else 0

(* Skips the rest of the value whose header [next] read as [kind], by the count
   of the values still to come: a value may nest as deep as it has bytes, which
   a stack would not hold. *)
let rest r kind =
  let left = ref (values r kind) in
  while !left > 0 do
    let kind = next r in
    left := !left - 1 + values r kind
  done

(* Whether the [len] bytes at [at] of [r]'s string are [k]. *)
let is r at len k =
  len = String.length k
  &&
  let i = ref 0 in
  while !i < len && String.unsafe_get r.s (at + !i) = String.unsafe_get k !i do
    incr i
  done;
  !i = len

(* Reads the next key of a map, and answers [true] if it is a string, whose
   value is next; else skips the key and its value. *)
let key r =
  let at = r.pos in
  let b = if at < r.stop then Char.code (String.unsafe_get r.s at) else 0xc1 in
  let n = b land 0x1f in
  if b >= 0xa0 && b < 0xc0 && at + 1 + n <= r.stop then begin
    (* A fixstr, as nearly every key is: read in place. *)
    r.key_at <- at + 1;
    r.key_len <- n;
    r.pos <- at + 1 + n;
    true
  end
  else
    let k = next r in
    if k = k_str then (
      r.key_at <- r.at;
      r.key_len <- r.n;
      true)
    else (
      rest r k;
      rest r (next r);
      false)

let is_key r k = is r r.key_at r.key_len k

(* The note that holds a code object's metadata (AMDGPUUsage, "Code Object
   Metadata"): its owner, and the keys this module reads. *)
let note_owner = "AMDGPU\000"
let kernels_key = "amdhsa.kernels"
let name_key = ".name"
let max_threads_key = ".max_flat_workgroup_size"
let kernarg_size_key = ".kernarg_segment_size"
let args_key = ".args"
let offset_key = ".offset"
let size_key = ".size"
let kind_key = ".value_kind"

(* The most work-items of a workgroup on any GPU, and so of a kernel the
   metadata does not bound (AMDGPUUsage, "amdgpu-flat-work-group-size"). *)
let most_threads = 1024

(* The value kinds of implicit arguments (AMDGPUUsage, "Code Object V5
   Metadata"): each starts "hidden_"; "hidden_none" is no argument. *)
let hidden_prefix = "hidden_"
let hidden_none = "hidden_none"

let hiddens =
  [
    ("hidden_block_count_x", Block_count X);
    ("hidden_block_count_y", Block_count Y);
    ("hidden_block_count_z", Block_count Z);
    ("hidden_group_size_x", Group_size X);
    ("hidden_group_size_y", Group_size Y);
    ("hidden_group_size_z", Group_size Z);
    ("hidden_remainder_x", Remainder X);
    ("hidden_remainder_y", Remainder Y);
    ("hidden_remainder_z", Remainder Z);
    ("hidden_global_offset_x", Global_offset X);
    ("hidden_global_offset_y", Global_offset Y);
    ("hidden_global_offset_z", Global_offset Z);
    ("hidden_grid_dims", Grid_dims);
    ("hidden_dynamic_lds_size", Dynamic_lds_size);
  ]

(* Whether the value kind of the [len] bytes at [at] is an implicit
   argument's, "hidden_none" included. *)
let is_hidden r at len =
  let prefix = String.length hidden_prefix in
  len >= prefix && is r at prefix hidden_prefix

(* The implicit argument of the value kind of the [len] bytes at [at], one of
   [hs] or another. *)
let rec hidden_of r at len = function
  | [] -> Other (String.sub r.s at len)
  | (name, h) :: hs -> if is r at len name then h else hidden_of r at len hs

(* The bytes of an implicit argument; [0] for another, whose size its
   dispatcher knows. *)
let hidden_bytes = function
  | Block_count _ | Dynamic_lds_size -> 4
  | Group_size _ | Remainder _ | Grid_dims -> 2
  | Global_offset _ -> 8
  | Other _ -> 0

(* The spans of [o.file] holding the descriptions of the notes of [o]'s
   sections whose owner is [owner] and type [kind], or [None] if a note runs
   past its section: each note is its owner's and its description's lengths,
   its type, then its owner and its description, each padded to 4 bytes. *)
let notes (o : Rig_elf.t) ~owner ~kind =
  let u32 at = Int32.to_int (String.get_int32_le o.file at) land 0xffff_ffff in
  let pad n = (n + 3) / 4 * 4 in
  let owned at n =
    n = String.length owner && String.equal (String.sub o.file at n) owner
  in
  let rec walk at stop acc =
    if at = stop then Some acc
    else if at + 12 > stop then None
    else
      let namesz = u32 at and descsz = u32 (at + 4) and t = u32 (at + 8) in
      let desc = at + 12 + pad namesz in
      if desc + descsz > stop then None
      else
        let acc =
          if t = kind && owned (at + 12) namesz then (desc, descsz) :: acc
          else acc
        in
        walk (Int.min stop (desc + pad descsz)) stop acc
  in
  Iarray.fold_left
    (fun acc (s : Rig_elf.section) ->
      match acc with
      | Some acc when s.kind = Defs.sht_note -> walk s.at (s.at + s.length) acc
      | acc -> acc)
    (Some []) o.sections

(* What a kernel's metadata says of it: its most work-items, its argument
   segment's size, [0] if not given, its implicit arguments and where its
   explicit ones end. [hidden] is the last read first while the note is read, by
   increasing offset after. *)
type meta = {
  mutable threads : int;
  mutable kernarg : int;
  mutable hidden : (hidden * int) list;
  mutable explicit : int;
}

(* Reads an argument of the kernel [m] describes: an implicit one joins
   [m.hidden], and an explicit one moves [m.explicit] to where its bytes end.
   An argument the metadata does not place, or of kind "hidden_none", is no
   argument. *)
let arg r m =
  let v = next r in
  if v <> k_map then rest r v
  else begin
    let kind_at = ref 0 and kind_len = ref 0 in
    let offset = ref (-1) and size = ref 0 in
    for _ = 1 to r.n do
      if key r then
        let v = next r in
        if is_key r kind_key && v = k_str then begin
          kind_at := r.at;
          kind_len := r.n
        end
        else if is_key r offset_key && v = k_int then offset := r.n
        else if is_key r size_key && v = k_int then size := r.n
        else rest r v
    done;
    let at = !kind_at and len = !kind_len in
    if !offset < 0 || is r at len hidden_none then ()
    else if is_hidden r at len then
      m.hidden <- (hidden_of r at len hiddens, !offset) :: m.hidden
    else m.explicit <- Int.max m.explicit (!offset + !size)
  end

(* What the metadata note at [at] of [len] bytes of [file] says of each kernel
   it names, added to [kernels]. *)
let read_metadata file (at, len) kernels =
  let r =
    {
      s = file;
      pos = at;
      stop = at + len;
      n = 0;
      at = 0;
      key_at = 0;
      key_len = 0;
    }
  in
  let kernel acc =
    let v = next r in
    if v <> k_map then (
      rest r v;
      acc)
    else
      let name = ref "" in
      let m =
        { threads = most_threads; kernarg = 0; hidden = []; explicit = 0 }
      in
      for _ = 1 to r.n do
        if key r then
          let at = r.pos in
          let v = next r in
          if is_key r name_key && v = k_str then
            name := String.sub file r.at r.n
          else if is_key r max_threads_key && v = k_int then m.threads <- r.n
          else if is_key r kernarg_size_key then begin
            (* A 64-bit encoding can overflow [r.n]'s OCaml int. Its high word
               must be zero for a size representable in the descriptor. *)
            if
              v <> k_int || r.n < 0 || r.n > 0xffff_ffff
              || (r.pos - at = 9 && String.get_int32_be file (at + 1) <> 0l)
            then raise_notrace Malformed;
            m.kernarg <- r.n
          end
          else if is_key r args_key && v = k_arr then
            for _ = 1 to r.n do
              arg r m
            done
          else rest r v
      done;
      m.hidden <-
        List.stable_sort
          (fun (_, a) (_, b) -> Int.compare a b)
          (List.rev m.hidden);
      if !name = "" then acc else (!name, m) :: acc
  in
  let kernels = ref kernels in
  let v = next r in
  if v <> k_map then rest r v
  else
    for _ = 1 to r.n do
      if key r then
        let v = next r in
        if is_key r kernels_key && v = k_arr then
          for _ = 1 to r.n do
            kernels := kernel !kernels
          done
        else rest r v
    done;
  !kernels

let metadata (o : Rig_elf.t) =
  match notes o ~owner:note_owner ~kind:Defs.nt_amdgpu_metadata with
  | None -> Error "a note runs past its section"
  | Some spans -> (
      match List.fold_right (read_metadata o.file) spans [] with
      | exception Malformed -> Error "the metadata note is malformed"
      | ks ->
          let ks = Array.of_list ks in
          Array.stable_sort (fun (a, _) (b, _) -> String.compare a b) ks;
          Ok ks)

let kd_suffix = ".kd"

(* The offset of the first implicit argument of [hs] whose bytes lie outside
   [n] bytes of arguments. *)
let rec outside n = function
  | [] -> None
  | (h, at) :: hs ->
      if at < 0 || at + hidden_bytes h > n then Some at else outside n hs

(* The kernel [name] whose descriptor is at [kd], with what its metadata [meta]
   says of it, if the object's metadata lists it. *)
let kernel_of o ~target ~most ~size ~meta ps name kd =
  let threads, kernarg, hidden =
    match meta with
    | Some m -> (m.threads, m.kernarg, m.hidden)
    | None -> (most_threads, 0, [])
  in
  if kd + K.sizeof > size then
    Error
      (strf "kernel %S's descriptor at %d lies past the image's end" name kd)
  else
    let d = read o ps kd K.sizeof in
    let entry = kd + field d K.kernel_code_entry_byte_offset in
    let group_segment = field d K.group_segment_fixed_size in
    let private_segment = field d K.private_segment_fixed_size in
    let has flag = field d K.kernel_code_properties land flag <> 0 in
    if entry < 0 || entry >= size then
      Error (strf "kernel %S's code at %d lies outside the image" name entry)
    else if group_segment > max_group_segment then
      Error
        (strf "kernel %S takes %d bytes of LDS, expected at most %d" name
           group_segment max_group_segment)
    else if private_segment > most then
      Error
        (strf
           "kernel %S takes %d bytes of scratch per lane, expected at most %d \
            for %s"
           name private_segment most target)
    else if threads < 1 || threads > most_threads then
      Error
        (strf "kernel %S has workgroups of at most %d work-items, expected 1 \
               to %d"
           name threads most_threads)
    else
      let kernarg_size = field d K.kernarg_size in
      (* KERNARG_SIZE = 0 leaves the size unspecified for a nonnull argument
         pointer (AMDGPUUsage, "Code Object V3 Kernel Descriptor"). *)
      let kernarg_size = if kernarg_size = 0 then kernarg else kernarg_size in
      let explicit_size =
        match meta with Some m -> m.explicit | None -> kernarg_size
      in
      match outside kernarg_size hidden with
      | Some at ->
          Error
            (strf
               "kernel %S's implicit argument at %d lies outside its %d bytes \
                of arguments"
               name at kernarg_size)
      | None when explicit_size > kernarg_size ->
          Error
            (strf
               "kernel %S's explicit arguments end at %d, past its %d bytes of \
                arguments"
               name explicit_size kernarg_size)
      | None ->
          Ok
            {
              descriptor = kd;
              entry;
              group_segment;
              private_segment;
              kernarg_size;
              rsrc1 = field d K.compute_pgm_rsrc1;
              rsrc2 = field d K.compute_pgm_rsrc2;
              rsrc3 = field d K.compute_pgm_rsrc3;
              wave32 =
                has Defs.amd_kernel_code_properties_enable_wavefront_size32;
              dispatch_ptr =
                has Defs.amd_kernel_code_properties_enable_sgpr_dispatch_ptr;
              private_segment_buffer =
                has
                  Defs
                  .amd_kernel_code_properties_enable_sgpr_private_segment_buffer;
              max_threads = threads;
              hidden;
              explicit_size;
            }

(* The kernels of [o], by name in increasing order, each at the first symbol
   [name ^ ".kd"] in its image. *)
let descriptors (o : Rig_elf.t) =
  let descriptor (s : Rig_elf.symbol) =
    match s.place with
    | Image { offset; _ } when String.ends_with ~suffix:kd_suffix s.name ->
        let n = String.length s.name - String.length kd_suffix in
        Some (String.sub s.name 0 n, offset)
    | Image _ | Undefined | Absolute _ | Outside _ -> None
  in
  let[@tail_mod_cons] rec first = function
    | ((a, _) as k) :: (b, _) :: rest when String.equal a b -> first (k :: rest)
    | k :: rest -> k :: first rest
    | [] -> []
  in
  List.filter_map descriptor (Iarray.to_list o.symbols)
  |> List.stable_sort (fun (a, _) (b, _) -> String.compare a b)
  |> first

(* The kernels of [o] named by the descriptors [ds], with what [metas] from
   the [i]th says of them; both are sorted by name. *)
let rec kernels o ~target ~most ~size ps acc metas i ds =
  match ds with
  | [] -> Ok (List.rev acc)
  | (name, _) :: _
    when i < Array.length metas && String.compare (fst metas.(i)) name < 0 ->
      kernels o ~target ~most ~size ps acc metas (i + 1) ds
  | (name, kd) :: ds -> (
      let meta =
        if i < Array.length metas && String.equal (fst metas.(i)) name then
          Some (snd metas.(i))
        else None
      in
      match kernel_of o ~target ~most ~size ~meta ps name kd with
      | Ok k -> kernels o ~target ~most ~size ps ((name, k) :: acc) metas i ds
      | Error _ as e -> e)

let of_string obj =
  let* o = Rig_elf.of_string obj in
  let* () =
    if o.machine = Defs.em_amdgpu then Ok ()
    else
      Error
        (strf "e_machine %d, expected EM_AMDGPU (%d)" o.machine Defs.em_amdgpu)
  in
  let* target = processor o in
  let* () =
    if o.size <= max_size then Ok ()
    else Error (strf "the image is %d bytes, expected at most 2^48" o.size)
  in
  let size = (o.size + 3) / 4 * 4 in
  let* ps = patches ~size 0 [] o.relocations in
  let most = max_private_segment target in
  let* metas = metadata o in
  let* ks = kernels o ~target ~most ~size ps [] metas 0 (descriptors o) in
  let n = List.length ks in
  let names = Array.make n "" and records = Array.make n None in
  List.iteri
    (fun i (name, k) ->
      names.(i) <- name;
      records.(i) <- Some k)
    ks;
  Ok { elf = o; target; size; patches = ps; names; records }

let target co = co.target
let size co = co.size
let elf co = co.elf
let patches co = co.patches

let image co = read co.elf co.patches 0 co.size

let kernels co = Array.to_list co.names

(* The position of [name] in [names], by bisection, or [-1]. *)
let rec find names name lo hi =
  if lo >= hi then -1
  else
    let mid = (lo + hi) / 2 in
    let c = String.compare name (Array.unsafe_get names mid) in
    if c = 0 then mid
    else if c < 0 then find names name lo mid
    else find names name (mid + 1) hi

let kernel co name =
  let i = find co.names name 0 (Array.length co.names) in
  if i < 0 then None else Array.unsafe_get co.records i

let runs_on co g =
  let gpu = Gpu.processor g in
  String.equal co.target gpu
  || List.exists
       (fun (g, members) -> String.equal g co.target && List.mem gpu members)
       Defs.generic

(* Writing *)

type entry = {
  vectors : int;
  group_segment : int;
  private_segment : int;
  args : int list;
}

(* The processors whose waves start, and whose compute units hold registers, as
   [of_code] says. *)
let written = [ "gfx1200"; "gfx1201" ]

(* The note's metadata, as MessagePack values. Each is written with a 32-bit
   value or length, which the format allows a small one too. *)
type value =
  | Int of int
  | Str of string
  | Arr of value list
  | Map of (string * value) list

let rec add_value b v =
  let start tag n =
    Buffer.add_uint8 b tag;
    Buffer.add_int32_be b (Int32.of_int n)
  in
  match v with
  | Int n -> start 0xce n
  | Str s ->
      start 0xdb (String.length s);
      Buffer.add_string b s
  | Arr vs ->
      start 0xdd (List.length vs);
      List.iter (add_value b) vs
  | Map kvs ->
      start 0xdf (List.length kvs);
      let add (k, v) =
        add_value b (Str k);
        add_value b v
      in
      List.iter add kvs

let round_up n unit = (n + unit - 1) / unit * unit

(* Registers are counted in eights in a descriptor, and held by a compute unit's
   two SIMDs in 24s, of 1536 a lane, for at most 16 waves each (LLVM's
   AMDGPUBaseInfo.cpp, getVGPREncodingGranule, getVGPRAllocGranule,
   getTotalNumVGPRs and getMaxWavesPerEU, for waves of 32 lanes). *)
let vectors_granule = 8
let vectors_unit = 24
let vectors_held = 1536
let most_waves = 16
let simds = 2
let lanes = 32

(* The [unit]s that hold [vectors], of which a wave has at least one. *)
let units vectors unit = Int.max 1 (round_up vectors unit / unit)

let threads_for vectors =
  let waves = vectors_held / (units vectors vectors_unit * vectors_unit) in
  simds * lanes * Int.min most_waves waves

let max_vectors ~threads =
  let most_threads = simds * lanes * most_waves in
  if threads < 1 || threads > most_threads then
    invalid_arg
      (Printf.sprintf
         "Code_object.max_vectors: %d work-items, expected 1 to %d" threads
         most_threads);
  let waves = units threads (simds * lanes) in
  Int.min 256 (vectors_held / waves / vectors_unit * vectors_unit)

(* The scalar registers a wave addresses, all of which every wave holds (LLVM's
   AMDGPUBaseInfo.cpp, getAddressableNumSGPRs). *)
let most_scalars = 106

(* FLOAT_MODE: rounds to nearest, and reads and writes subnormals in every
   width. *)
let keeps_subnormals = 0xf0

(* The most INST_PREF_SIZE holds, the lines of code a wave fetches as it
   starts. *)
let most_prefetched = 0xff

(* The bytes of a line of the instruction cache, and the instruction past the
   end of the code that fills the lines a wave may fetch there, three of them
   (LLVM's AMDGPUTargetStreamer.cpp, EmitCodeEnd). *)
let cache_line = 128
let lines_past_end = 3
let s_code_end = 0xbf9f0000l

(* Where an entry must start, in bytes: COMPUTE_PGM_LO holds an address's bits
   from the eighth. *)
let entry_align = 256

(* Numbers of the ELF header, its sections and its symbols (AMDGPUUsage, "ELF
   Code Object"). *)
let elfosabi_amdgpu_hsa = 64
let sht_progbits = 1
let shf_alloc = 2
let shf_execinstr = 4
let global_object = 0x11
let global_func = 0x12
let protected = 3

(* The GC whose registers those of [written] are. *)
let gc = (12, 0, 0)

let descriptor e ~kernarg_size code =
  let lines = round_up (String.length code) cache_line / cache_line in
  let encode name fields =
    Register.encode (Option.get (Register.of_gc gc name)) fields
  in
  let d = Bytes.make K.sizeof '\000' in
  let set (off, width) n =
    match width with
    | 2 -> Bytes.set_uint16_le d off n
    | 4 -> Bytes.set_int32_le d off (Int32.of_int n)
    | _ -> Bytes.set_int64_le d off (Int64.of_int n)
  in
  set K.group_segment_fixed_size e.group_segment;
  set K.private_segment_fixed_size e.private_segment;
  set K.kernarg_size kernarg_size;
  set K.kernel_code_entry_byte_offset entry_align;
  (* WGP_MODE is clear: a workgroup runs on one compute unit. *)
  set K.compute_pgm_rsrc1
    (encode "regCOMPUTE_PGM_RSRC1"
       [
         ("vgprs", units e.vectors vectors_granule - 1);
         ("float_mode", keeps_subnormals);
         ("mem_ordered", 1);
         ("fwd_progress", 1);
       ]);
  (* The user SGPRs hold the arguments' address, and a TIDIG_COMP_CNT of 2 packs
     a work-item's three indices. *)
  set K.compute_pgm_rsrc2
    (encode "regCOMPUTE_PGM_RSRC2"
       [
         ("scratch_en", Bool.to_int (e.private_segment > 0));
         ("user_sgpr", 2);
         ("tgid_x_en", 1);
         ("tgid_y_en", 1);
         ("tgid_z_en", 1);
         ("tidig_comp_cnt", 2);
       ]);
  set K.compute_pgm_rsrc3
    (encode "regCOMPUTE_PGM_RSRC3"
       [ ("inst_pref_size", Int.min lines most_prefetched) ]);
  set K.kernel_code_properties
    (Defs.amd_kernel_code_properties_enable_sgpr_kernarg_segment_ptr
   lor Defs.amd_kernel_code_properties_enable_wavefront_size32);
  Bytes.unsafe_to_string d

(* [args] is each argument's offset and size. *)
let metadata ~processor ~name e ~args ~kernarg_size =
  let arg (at, size) =
    Map
      [ (offset_key, Int at); (size_key, Int size); (kind_key, Str "by_value") ]
  in
  let kernel =
    Map
      [
        (name_key, Str name);
        (".symbol", Str (name ^ kd_suffix));
        (args_key, Arr (List.map arg args));
        (kernarg_size_key, Int kernarg_size);
        (".kernarg_segment_align", Int (List.fold_left Int.max 4 e.args));
        (".group_segment_fixed_size", Int e.group_segment);
        (".private_segment_fixed_size", Int e.private_segment);
        (".wavefront_size", Int lanes);
        (".sgpr_count", Int most_scalars);
        (".vgpr_count", Int e.vectors);
        (max_threads_key, Int (threads_for e.vectors));
      ]
  in
  Map
    [
      ("amdhsa.version", Arr [ Int 1; Int 2 ]);
      ("amdhsa.target", Str ("amdgcn-amd-amdhsa--" ^ processor));
      (kernels_key, Arr [ kernel ]);
    ]

let note metadata =
  let value = Buffer.create 512 in
  add_value value metadata;
  let b = Buffer.create 512 in
  let word n = Buffer.add_int32_le b (Int32.of_int n) in
  let padded s =
    Buffer.add_string b s;
    let gap = round_up (String.length s) 4 - String.length s in
    Buffer.add_string b (String.make gap '\000')
  in
  word (String.length note_owner);
  word (Buffer.length value);
  word Defs.nt_amdgpu_metadata;
  padded note_owner;
  padded (Buffer.contents value);
  Buffer.contents b

(* [code] and what stands past its end. *)
let text code =
  let last = round_up (String.length code) cache_line in
  let stop = last + (lines_past_end * cache_line) in
  let b = Buffer.create stop in
  Buffer.add_string b code;
  while Buffer.length b < stop do
    Buffer.add_int32_le b s_code_end
  done;
  Buffer.contents b

let of_code ~processor ~name e code =
  let refuse fmt =
    Printf.ksprintf invalid_arg ("Code_object.of_code: " ^^ fmt)
  in
  if not (List.mem processor written) then
    refuse "%s is neither gfx1200 nor gfx1201" processor;
  if name = "" then refuse "the kernel has no name";
  if code = "" || String.length code mod 4 <> 0 then
    refuse "the code takes %d bytes, not whole 32-bit words"
      (String.length code);
  let within what n hi =
    if n < 0 || n > hi then refuse "%d %s, not 0 to %d" n what hi
  in
  within "vector registers" e.vectors 256;
  within "bytes of LDS" e.group_segment max_group_segment;
  within "bytes of scratch" e.private_segment (max_private_segment processor);
  let place stop size =
    if size < 1 || size land (size - 1) <> 0 then
      refuse "an argument takes %d bytes, not a power of two" size;
    let at = round_up stop size in
    (at + size, (at, size))
  in
  let stop, args = List.fold_left_map place 0 e.args in
  (* A wave loads its arguments by whole words. *)
  let kernarg_size = round_up stop 4 in

  let section ?(flags = 0) ?(kind = sht_progbits) name align bytes =
    {
      Rig_elf.Writer.name;
      flags;
      align;
      link = 0;
      info = 0;
      contents = Bytes { kind; bytes };
    }
  in
  (* The descriptor starts the image, and the code comes at the next multiple of
     its alignment. *)
  let sections =
    [
      section ".rodata" entry_align ~flags:shf_alloc
        (descriptor e ~kernarg_size code);
      section ".text" entry_align
        ~flags:(shf_alloc lor shf_execinstr)
        (text code);
      section ".note" 4 ~kind:Defs.sht_note
        (note (metadata ~processor ~name e ~args ~kernarg_size));
    ]
  in
  let symbols =
    [
      {
        Rig_elf.Writer.name = name ^ kd_suffix;
        info = global_object;
        other = protected;
        section = 1;
      };
      { name; info = global_func; other = protected; section = 2 };
    ]
  in
  let flags, _ =
    List.find (fun (_, p) -> String.equal p processor) Defs.processors
  in
  Rig_elf.to_string ~os_abi:elfosabi_amdgpu_hsa
    ~abi_version:Defs.elfabiversion_amdgpu_hsa_v6 ~flags ~machine:Defs.em_amdgpu
    sections symbols
