(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC

  Reading HDF5, after the HDF Group's File Format Specification 3.0 (FMT3):
  superblocks 0 and 1, object headers of versions 1 and 2, groups stored as
  symbol tables or link messages, and datasets of version-3 layout.

  A load walks the groups from the root in path order, reads each object header
  it reaches once, and keeps each dataset's header messages, from a file or a
  partial file; it decodes no dataset's messages. [plan] decodes them when a
  dataset is read: its dataspace, datatype, layout, filters and fill value.
  [window] reads one box and [rows] a box for each window. Both find the chunks
  the boxes cover in the dataset's version-1 B-tree in one walk, take their
  bytes from the file, then run each chunk's filters backwards once and copy its
  rows in each box into place. [values] is the window of the whole dataset, or a
  value over the file's bytes.
  ---------------------------------------------------------------------------*)

open Bigarray
module B = Rig.Buffer
module D = Nx_array.Dtype
module L = Nx_array.Layout

(* The bytes of an address and of a length, as the superblock states. *)
type form = { offsets : int; lengths : int }

(* A header message: its type, its flags and its data. *)
type message = { kind : int; flags : int; data : string }


(* Numbers (FMT3, I.A: little-endian) *)

let byte s i = Char.code s.[i]
let u16 s i = String.get_uint16_le s i
let u32 s i = Int32.to_int (String.get_int32_le s i) land 0xffff_ffff

(* The [k]-byte unsigned integer at [i], refused past [max_int]. *)
let uint what s i k =
  let v = ref 0 in
  for j = k - 1 downto 0 do
    if !v lsr 54 <> 0 then Fail.malformedf "%s past any file" what;
    v := (!v lsl 8) lor byte s (i + j)
  done;
  !v

(* An address of the form's size, or [None] for the undefined address, all
   of whose bits are set (FMT3, V). *)
let address f s i =
  let rec undefined j =
    j = f.offsets || (s.[i + j] = '\xff' && undefined (j + 1))
  in
  if undefined 0 then None else Some (uint "an address" s i f.offsets)

let defined f s i what =
  match address f s i with
  | Some a -> a
  | None -> Fail.malformedf "%s has the undefined address" what

let size f s i = uint "a length" s i f.lengths

(* [need s i n what] checks that [s] holds [n] bytes from [i]. *)
let need s i n what =
  if i < 0 || n < 0 || i > String.length s - n then
    Fail.malformedf "%s ends inside its fields" what

(* Reading *)

(* A walk's reads: from [file], with the bytes of structures read in [taken],
   which a load bounds by the file's length so that it reads linear in it. *)
type reader = { file : Partial.t; form : form; taken : int ref }

let get r ~pos n = Partial.string r.file ~pos n

let take r n =
  let length = Partial.length r.file in
  r.taken := !(r.taken) + n;
  if !(r.taken) > length then
    Fail.malformedf "the file's structures take more than its %d bytes" length

(* The superblock (FMT3, II.A) *)

let signature = "\137HDF\r\n\026\n"

(* The most bytes of a superblock of version 0 or 1: its fields, four
   addresses and the root group's symbol table entry, of addresses of 8
   bytes. *)
let superblock_bytes = 28 + (4 * 8) + 40

(* The superblock at byte 0, version 0 or 1: the sizes of addresses and
   lengths and the root group's object header. It is read in one piece, to
   save a partial file's caller a round. *)
let superblock r =
  let s = get r ~pos:0 (Int.min superblock_bytes (Partial.length r.file)) in
  let what = "the superblock" in
  need s 0 9 what;
  if String.sub s 0 8 <> signature then
    Fail.malformed
      "no HDF5 signature at byte 0, where a file without a user block has it";
  let version = byte s 8 in
  if version > 1 then
    Fail.malformedf "superblock version %d; read are 0 and 1" version;
  need s 0 16 what;
  let offsets = byte s 13 and lengths = byte s 14 in
  let valid k = k = 2 || k = 4 || k = 8 in
  if not (valid offsets && valid lengths) then
    Fail.malformedf "addresses of %d bytes and lengths of %d" offsets lengths;
  let f = { offsets; lengths } in
  (* Version 1 adds the indexed storage K and two reserved bytes. *)
  let fields = 24 + (if version = 1 then 4 else 0) in
  let entry = (2 * offsets) + 24 in
  need s 0 (fields + (4 * offsets) + entry) what;
  let at k = fields + (k * offsets) in
  (match address f s (at 0) with
  | Some 0 -> ()
  | _ -> Fail.malformed "a base address other than 0");
  (match address f s (at 3) with
  | None -> ()
  | Some _ ->
      Fail.malformed "a driver information block, as a file split in parts has");
  (match address f s (at 2) with
  | Some eof when eof > Partial.length r.file ->
      Fail.malformedf "the file ends at byte %d, before its end of data at %d"
        (Partial.length r.file) eof
  | _ -> ());
  (f, defined f s (at 4 + offsets) "the root group's object header")

(* Checksums (FMT3, I.A: Jenkins' lookup3) *)

(* libhdf5's H5_checksum_lookup3 (H5checksum.c), Jenkins' hashlittle, of
   the first [n] bytes of [s] from the initial value [init]: the bytes in
   words of 12, little endian, mixed, and the last up to 12 mixed in
   finally. H5_checksum_metadata calls it with an initial value of 0. *)
let hash ~init s n =
  let m x = x land 0xffff_ffff in
  let rot x k = m ((x lsl k) lor (x lsr (32 - k))) in
  let a = ref (m (0xdeadbeef + n + init)) in
  let b = ref !a and c = ref !a in
  let mix () =
    a := m (!a - !c) lxor rot !c 4;
    c := m (!c + !b);
    b := m (!b - !a) lxor rot !a 6;
    a := m (!a + !c);
    c := m (!c - !b) lxor rot !b 8;
    b := m (!b + !a);
    a := m (!a - !c) lxor rot !c 16;
    c := m (!c + !b);
    b := m (!b - !a) lxor rot !a 19;
    a := m (!a + !c);
    c := m (!c - !b) lxor rot !b 4;
    b := m (!b + !a)
  in
  let final () =
    c := m ((!c lxor !b) - rot !b 14);
    a := m ((!a lxor !c) - rot !c 11);
    b := m ((!b lxor !a) - rot !a 25);
    c := m ((!c lxor !b) - rot !b 16);
    a := m ((!a lxor !c) - rot !c 4);
    b := m ((!b lxor !a) - rot !a 14);
    c := m ((!c lxor !b) - rot !b 24)
  in
  (* The bytes from [i] up to [k] of them, little endian, zeros past. *)
  let word i k =
    let v = ref 0 in
    for j = Int.min k 4 - 1 downto 0 do
      v := (!v lsl 8) lor byte s (i + j)
    done;
    !v
  in
  let i = ref 0 in
  while n - !i > 12 do
    a := m (!a + word !i 4);
    b := m (!b + word (!i + 4) 4);
    c := m (!c + word (!i + 8) 4);
    mix ();
    i := !i + 12
  done;
  let k = n - !i in
  if k > 0 then begin
    a := m (!a + word !i k);
    if k > 4 then b := m (!b + word (!i + 4) (k - 4));
    if k > 8 then c := m (!c + word (!i + 8) (k - 8));
    final ()
  end;
  !c

(* [checked s what] checks the checksum in [s]'s last 4 bytes. *)
let checked s what =
  let n = String.length s - 4 in
  if n < 0 || u32 s n <> hash ~init:0 s n then
    Fail.malformedf "%s fails its checksum" what

(* Object headers (FMT3, IV.A.1 and IV.A.2.q) *)

let continuation = 0x10

(* The messages of [s] from [i] to [last]. The continuation blocks they name,
   each an address and a length, are added to [blocks]. A version-1 message's
   prefix is a type and a size of 2 bytes, flags and 3 reserved bytes; a
   version-2 one's a type of a byte, a size of 2, flags and, with [crt], a
   creation order of 2. A version-2 block ends in a gap shorter than a
   prefix. *)
let messages r blocks ~v2 ~crt s i last what =
  let prefix = if not v2 then 8 else if crt then 6 else 4 in
  let rec go i acc =
    if i + prefix > last then List.rev acc
    else begin
      let kind, len, flags =
        if v2 then (byte s i, u16 s (i + 1), byte s (i + 3))
        else (u16 s i, u16 s (i + 2), byte s (i + 4))
      in
      if i + prefix + len > last then
        Fail.malformedf "%s ends inside a message" what;
      let data = String.sub s (i + prefix) len in
      if kind = continuation then begin
        let f = r.form in
        need data 0 (f.offsets + f.lengths) "a continuation message";
        let pos = defined f data 0 "a continuation block" in
        let n = size f data f.offsets in
        take r n;
        Queue.add (pos, n) blocks
      end;
      go (i + prefix + len) ({ kind; flags; data } :: acc)
    end
  in
  go i []

(* The most bytes before a version-2 header's first message: its
   signature, version, flags, four times, two attribute counts and a size
   of 8 bytes. *)
let prefix_bytes = 4 + 2 + 16 + 4 + 8

(* The messages of the object header at [at], version 1 or 2, in order, its
   continuation blocks' included. *)
let header r at =
  let what = Printf.sprintf "the object header at byte %d" at in
  let length = Partial.length r.file in
  if at >= length then Fail.malformedf "%s lies past the file's end" what;
  let s = get r ~pos:at (Int.min prefix_bytes (length - at)) in
  need s 0 16 what;
  let v2 = String.sub s 0 4 = "OHDR" in
  (* The first block, its messages from [first] to [last], and how each
     continuation block reads. *)
  let chunk, first, last, crt =
    if not v2 then begin
      if byte s 0 <> 1 then
        Fail.malformedf "%s is of version %d" what (byte s 0);
      let n = u32 s 8 in
      take r (16 + n);
      let c = get r ~pos:(at + 16) n in
      (c, 0, n, false)
    end
    else begin
      if byte s 4 <> 2 then
        Fail.malformedf "%s is of version %d" what (byte s 4);
      let flags = byte s 5 in
      let p = 6 + (if flags land 0x20 <> 0 then 16 else 0)
              + if flags land 0x10 <> 0 then 4 else 0 in
      let w = 1 lsl (flags land 3) in
      need s p w what;
      let n = uint "an object header's size" s p w in
      let first = p + w in
      take r (first + n + 4);
      let c = get r ~pos:at (first + n + 4) in
      checked c what;
      (c, first, first + n, flags land 4 <> 0)
    end
  in
  let blocks = Queue.create () in
  let rec go acc =
    match Queue.take_opt blocks with
    | None -> List.concat (List.rev acc)
    | Some (pos, n) ->
        let what = Printf.sprintf "the continuation block at byte %d" pos in
        let c = get r ~pos n in
        let first, last =
          if not v2 then (0, n)
          else begin
            if n < 8 || String.sub c 0 4 <> "OCHK" then
              Fail.malformedf "no continuation block at byte %d" pos;
            checked c what;
            (4, n - 4)
          end
        in
        go (messages r blocks ~v2 ~crt c first last what :: acc)
  in
  go [ messages r blocks ~v2 ~crt chunk first last what ]

(* Groups (FMT3, III.A.1, III.B, III.C, III.D, IV.A.2.c, g and r) *)

let symbol_table = 0x11
let layout = 0x08
let link_info = 0x02
let link_kind = 0x06

(* Where a link leads: an object header, or a soft link's path. *)
type target = Hard of int | Soft of soft

(* A soft link's path, and the object header it leads to from the link's group,
   once a walk has followed it. *)
and soft = { value : string; mutable leads : leads }
and leads = Unread | Nowhere | To of int

(* A group's links, by name. *)
module Links = Map.Make (String)

(* [links] with the link [n], unless it holds one of that name: libhdf5 writes
   no two links of one name, and of link messages it opens the first. *)
let add_link links n target =
  if Links.mem n links then links
  else begin
    if n = "" || n = "." || String.contains n '/' then
      Fail.malformedf "a link named %S" n;
    Links.add n target links
  end

(* The local heap at [at]'s data segment. *)
let heap r at =
  let f = r.form in
  let s = get r ~pos:at (8 + (2 * f.lengths) + f.offsets) in
  if String.sub s 0 4 <> "HEAP" then
    Fail.malformedf "no local heap at byte %d" at;
  let n = size f s 8 in
  let data = defined f s (8 + (2 * f.lengths)) "a local heap's data" in
  take r n;
  get r ~pos:data n

(* The name at [off] in the heap [h]. *)
let name h off =
  let ends =
    if off < String.length h then String.index_from_opt h off '\000' else None
  in
  match ends with
  | Some e -> String.sub h off (e - off)
  | None -> Fail.malformedf "a link name at %d past its heap's end" off

(* [node r ~kind ~key at] is the version-1 B-tree node of type [kind] at
   [at], whose keys take [key] bytes: its level, its keys and its
   children. *)
let node r ~kind ~key at =
  let f = r.form in
  let head = 8 + (2 * f.offsets) in
  let s = get r ~pos:at head in
  if String.sub s 0 4 <> "TREE" then
    Fail.malformedf "no B-tree node at byte %d" at;
  if byte s 4 <> kind then
    Fail.malformedf "the B-tree node at byte %d is of type %d, not %d" at
      (byte s 4) kind;
  let level = byte s 5 and n = u16 s 6 in
  let len = ((n + 1) * key) + (n * f.offsets) in
  take r (head + len);
  let s = get r ~pos:(at + head) len in
  let entry i = i * (key + f.offsets) in
  let keys = Array.init (n + 1) (fun i -> String.sub s (entry i) key) in
  let children =
    Array.init n (fun i ->
        defined f s (entry i + key) "a B-tree node's child")
  in
  (level, keys, children)

(* The links of the group whose symbol table message is [m]. A tree that comes
   back to a node, or reaches one twice, is refused. *)
let symbols r m =
  let f = r.form in
  need m.data 0 (2 * f.offsets) "a symbol table message";
  let root = defined f m.data 0 "a group's B-tree" in
  let h = heap r (defined f m.data f.offsets "a group's local heap") in
  (* The strings the entries name, by offset, each read once: links may share
     one, as soft links to one object do, which are then followed once. Together
     they fit in the heap that holds them, unless they overlap, which could give
     far more bytes than it has. *)
  let strings = Hashtbl.create 16 and room = ref (String.length h) in
  let text off =
    match Hashtbl.find_opt strings off with
    | Some t -> t
    | None ->
        let value = name h off in
        room := !room - String.length value - 1;
        if !room < 0 then
          Fail.malformedf
            "link names and paths that overlap in a group's heap of %d bytes"
            (String.length h);
        let t = { value; leads = Unread } in
        Hashtbl.add strings off t;
        t
  in
  let seen = Hashtbl.create 8 in
  let visit at =
    if Hashtbl.mem seen at then
      Fail.malformedf
        "the B-tree node or symbol table node at byte %d is reached twice" at;
    Hashtbl.add seen at ()
  in
  let links = ref Links.empty and named = Hashtbl.create 16 in
  let entry = (2 * f.offsets) + 24 in
  let snod at =
    visit at;
    let s = get r ~pos:at 8 in
    if String.sub s 0 4 <> "SNOD" then
      Fail.malformedf "no symbol table node at byte %d" at;
    let n = u16 s 6 in
    take r (8 + (n * entry));
    let s = get r ~pos:(at + 8) (n * entry) in
    let link i =
      let e = i * entry in
      let off = uint "a name's offset" s e f.offsets in
      (* Cache type 2 is a soft link, whose path is in the heap at the offset
         the scratch pad's first 4 bytes hold. *)
      let target =
        if u32 s (e + (2 * f.offsets)) = 2 then
          Soft (text (u32 s (e + (2 * f.offsets) + 8)))
        else Hard (defined f s (e + f.offsets) "a link's object header")
      in
      (off, (text off).value, target)
    in
    let entries = Array.init n link in
    (* The entry of [name] that libhdf5 opens (H5G__node_found), which matters
       where several have it. *)
    let rec search name lo hi =
      if lo >= hi then None
      else
        let i = (lo + hi) / 2 in
        let _, n, target = entries.(i) in
        let c = String.compare name n in
        if c = 0 then Some target
        else if c < 0 then search name lo i
        else search name (i + 1) hi
    in
    (* A name is compared with others once for each of its offsets, however many
       entries share it: a long name costs as much to compare as to read. *)
    let add (off, name, target) =
      if not (Hashtbl.mem named off) then begin
        Hashtbl.add named off ();
        let target = Option.value (search name 0 n) ~default:target in
        links := add_link !links name target
      end
    in
    Array.iter add entries
  in
  let rec tree at ~level =
    visit at;
    let l, _, children = node r ~kind:0 ~key:f.lengths at in
    (match level with
    | Some v when v <> l ->
        Fail.malformedf "the B-tree node at byte %d is at level %d, not %d" at l
          v
    | _ -> ());
    let below c = if l = 0 then snod c else tree c ~level:(Some (l - 1)) in
    Partial.gather @@ fun lacks ->
    let part c =
      ignore (Partial.attempt lacks (fun () -> below c) : unit option)
    in
    Array.iter part children
  in
  tree root ~level:None;
  !links

(* The path of [names], innermost first. *)
let path_of names = "/" ^ String.concat "/" (List.rev names)

(* The link message [s] of the group of [names] (FMT3, IV.A.2.g): its name and
   target. *)
let link f names s =
  need s 0 2 "a link message";
  if byte s 0 <> 1 then Fail.malformedf "link message version %d" (byte s 0);
  let flags = byte s 1 in
  let kind, i =
    if flags land 8 = 0 then (0, 2)
    else begin
      need s 2 1 "a link message";
      (byte s 2, 3)
    end
  in
  (* A creation order of 8 bytes, then a character set of 1. *)
  let i = i + (if flags land 4 <> 0 then 8 else 0) in
  let i = i + if flags land 0x10 <> 0 then 1 else 0 in
  let w = 1 lsl (flags land 3) in
  need s i w "a link message";
  let len = uint "a link name's length" s i w in
  need s (i + w) len "a link message";
  let n = String.sub s (i + w) len in
  let i = i + w + len in
  let at () = path_of (n :: names) in
  match kind with
  | 0 ->
      need s i f.offsets "a link message";
      (n, Hard (defined f s i "a link's object header"))
  | 1 ->
      need s i 2 "a link message";
      let len = u16 s i in
      need s (i + 2) len "a link message";
      (n, Soft { value = String.sub s (i + 2) len; leads = Unread })
  | 64 ->
      Fail.malformedf "%s: an external link, to an object of another file"
        (at ())
  | k -> Fail.malformedf "%s: a link of type %d" (at ()) k

(* What an object is, from its header's messages: a group and its links, a
   dataset, or another object. *)
type kind = Group of target Links.t | Dataset | Other

let classify r names messages =
  let has k = List.exists (fun m -> m.kind = k) messages in
  let find k = List.find_opt (fun m -> m.kind = k) messages in
  match (find symbol_table, find link_info) with
  | Some _, Some _ ->
      Fail.malformed "a symbol table and a link info message at once"
  | Some m, None ->
      if has layout then Fail.malformed "a group and a dataset at once";
      Group (symbols r m)
  | None, Some m ->
      if has layout then Fail.malformed "a group and a dataset at once";
      (* The link info message (FMT3, IV.A.2.c): a version, flags, a
         maximum creation index when flag 0 is set, then the fractal heap
         that holds a group's links densely. *)
      need m.data 0 2 "a link info message";
      let at = if byte m.data 1 land 1 <> 0 then 10 else 2 in
      need m.data at r.form.offsets "a link info message";
      if address r.form m.data at <> None then
        Fail.malformed "links stored densely, in a fractal heap";
      let add links m =
        if m.kind <> link_kind then links
        else
          let n, target = link r.form names m.data in
          add_link links n target
      in
      Group (List.fold_left add Links.empty messages)
  | None, None ->
      if has link_kind then
        Fail.malformed "link messages without a link info message";
      if has layout then Dataset else Other

(* The walk *)

(* The names of a path, outermost first. *)
let split p =
  List.filter (fun n -> n <> "" && n <> ".") (String.split_on_char '/' p)

(* An object's header: the file that holds it, the names of the object's path,
   innermost first, so that objects of one group share its own, and its header's
   messages. *)
type header = {
  file : Partial.t;
  form : form;
  names : string list;
  messages : message list;
}

(* A dataset: its header, and the source its elements are read from. *)
type 'e t = { header : header; source : 'e Partial.source }

let path_to (t : header) = path_of t.names
let path t = path_to t.header

(* [objects r] is the groups and the datasets [r] reaches from the root, each in
   path order and read once, at the first of its paths pending, which is the
   least: the path of a soft link is that of its target. A soft link whose
   target is missing, or another soft link of a cycle, leads nowhere and is not
   listed. *)
let objects r =
  let form, root = superblock r in
  let r = { r with form } in
  let memo = Hashtbl.create 64 in
  let read names at =
    match Hashtbl.find_opt memo at with
    | Some o -> o
    | None ->
        let messages = header r at in
        let o = (messages, classify r names messages) in
        Hashtbl.replace memo at o;
        o
  in
  (* The object the soft link [link] of the group at [base] leads to, if any.
     Each is followed once: a path may name a link twice, whose path names
     another twice, and so on. A link still being followed leads nowhere, so a
     cycle does; so does one whose bytes a partial file lacks, which fails the
     walk. *)
  let resolve names ~base link =
    (* [down at below within] goes down [below] from the object at [at], then on
       [within], the links being followed, innermost first, each with the names
       after it. *)
    let rec down at below within =
      match (below, within) with
      | [], [] -> Some at
      | [], (link, rest) :: within ->
          link.leads <- To at;
          down at rest within
      | n :: rest, _ -> (
          match read names at with
          | _, (Dataset | Other) -> None
          | _, Group links -> (
              match Links.find_opt n links with
              | None -> None
              | Some (Hard a) -> down a rest within
              | Some (Soft link) -> enter link ~base:at rest within))
    and enter link ~base rest within =
      match link.leads with
      | Nowhere -> None
      | To at -> down at rest within
      | Unread ->
          link.leads <- Nowhere;
          let absolute = String.starts_with ~prefix:"/" link.value in
          let from = if absolute then root else base in
          down from (split link.value) ((link, rest) :: within)
    in
    enter link ~base [] []
  in
  let seen = Hashtbl.create 64 in
  (* The object header the link [target] of the group at [base] leads to, unless
     it was read already, and what it holds. *)
  let follow names target ~base =
    let at =
      match target with
      | Hard a -> Some a
      | Soft link -> resolve names ~base link
    in
    match at with
    | Some at when not (Hashtbl.mem seen at) ->
        Hashtbl.add seen at ();
        Some (at, read names at)
    | Some _ | None -> None
  in
  Partial.gather @@ fun lacks ->
  (* [pending] is the links still to follow in path order, each with the group
     its path starts from. Those of a group come next, before what follows
     it. *)
  let rec next pending groups datasets =
    match pending with
    | [] -> (List.rev groups, List.rev datasets)
    | (names, target, base) :: pending -> (
        let follow () =
          try follow names target ~base
          with Fail.Malformed m -> Fail.malformedf "%s: %s" (path_of names) m
        in
        match Option.join (Partial.attempt lacks follow) with
        | None | Some (_, (_, Other)) -> next pending groups datasets
        | Some (at, (messages, Group links)) ->
            let add n target below = (n :: names, target, at) :: below in
            let below = Links.fold add links [] in
            let g = { file = r.file; form; names; messages } in
            next (List.rev_append below pending) (g :: groups) datasets
        | Some (_, (messages, Dataset)) ->
            let d = { file = r.file; form; names; messages } in
            next pending groups (d :: datasets))
  in
  next [ ([], Hard root, root) ] [] []

let read ({ file; run } as source : _ Partial.source) =
  run @@ fun () ->
  let form = { offsets = 8; lengths = 8 } in
  let groups, datasets = objects { file; form; taken = ref 0 } in
  let of_header header = { header; source } in
  (List.map of_header groups, List.map of_header datasets)

(* Datatypes (FMT3, IV.A.2.d) *)

(* A string's datatype: fixed-length, of the padding type it states, raw,
   as {!strings} refuses a reserved one where {!values} reads its bytes; or
   variable-length, its element the string's length and heap ID. *)
type text = Fixed of int | Variable

(* How an element lies in the file: as [trailing] elements of [dt], in C order,
   big-endian when [big]. An element of a datatype nx lacks is its bytes: [dt]
   is uint8 and [trailing] its size. A string, or an array of them, has its
   datatype in [text]. *)
type element = {
  dt : D.any;
  trailing : int list;
  big : bool;
  bytes : int;
  text : text option;
}

let refuse fmt =
  Printf.ksprintf (fun m -> Fail.malformed ("datatype: " ^ m)) fmt

let as_bytes n =
  { dt = D.Any D.Uint8; trailing = [ n ]; big = false; bytes = n; text = None }

(* The integers of [n] bytes, signed or not. *)
let integer ~signed n =
  match (n, signed) with
  | 1, true -> D.Any D.Int8
  | 1, false -> D.Any D.Uint8
  | 2, true -> D.Any D.Int16
  | 2, false -> D.Any D.Uint16
  | 4, true -> D.Any D.Int32
  | 4, false -> D.Any D.Uint32
  | 8, true -> D.Any D.Int64
  | _ -> D.Any D.Uint64

(* The IEEE layouts of the floats nx has: size, sign bit, exponent location
   and size, mantissa location and size, exponent bias. *)
let floats =
  [
    ((2, 15, 10, 5, 0, 10, 15), D.Any D.Float16);
    ((2, 15, 7, 8, 0, 7, 127), D.Any D.Bfloat16);
    ((4, 31, 23, 8, 0, 23, 127), D.Any D.Float32);
    ((8, 63, 52, 11, 0, 52, 1023), D.Any D.Float64);
  ]

(* h5py's boolean (h5t.templ.pyx: [_c_bool] writes it, [TypeEnumID.py_dtype]
   reads it): an enumeration of the members FALSE = 0 and TRUE = 1 over a
   one-byte integer. Its properties from [p] are the base's datatype message, 8
   bytes and 4 of a fixed-point or bitfield's properties, then the [members]
   names, each NUL-terminated and, before version 3, padded to a multiple of 8
   bytes, then their values, one byte each. *)
let boolean s ~version ~members p (base : element) =
  let cls = byte s p land 0xf in
  members = 2
  && (cls = 0 || cls = 4)
  && base.bytes = 1
  &&
  let rec names q k acc =
    if k = 0 then (q, List.rev acc)
    else begin
      need s q 1 "an enumeration's names";
      match String.index_from_opt s q '\000' with
      | None ->
          Fail.malformedf "%s ends inside its fields" "an enumeration's names"
      | Some z ->
          let n = z - q + 1 in
          let n = if version < 3 then (n + 7) / 8 * 8 else n in
          names (q + n) (k - 1) (String.sub s q (z - q) :: acc)
    end
  in
  let q, ns = names (p + 12) members [] in
  need s q members "an enumeration's values";
  let vs = List.init members (fun k -> byte s (q + k)) in
  List.sort compare (List.combine ns vs) = [ ("FALSE", 0); ("TRUE", 1) ]

(* The element the datatype message [s] from [i] describes, in a file of form
   [f]. *)
let rec element f s i =
  need s i 8 "a datatype message";
  let cls = byte s i land 0xf and version = byte s i lsr 4 in
  let bits = byte s (i + 1) lor (byte s (i + 2) lsl 8) in
  let n = u32 s (i + 4) in
  if n = 0 then refuse "a type of no byte";
  let p = i + 8 in
  (* Bit 0 is the byte order, set for big-endian. *)
  let big = bits land 1 = 1 in
  let whole dt = { dt; trailing = []; big; bytes = n; text = None } in
  match cls with
  | 0 | 4 ->
      need s p 4 "a datatype message";
      let offset = u16 s p and precision = u16 s (p + 2) in
      if not (List.mem n [ 1; 2; 4; 8 ] && offset = 0 && precision = 8 * n)
      then
        refuse "%s of %d bits at bit %d in %d bytes"
          (if cls = 0 then "fixed-point" else "bitfield")
          precision offset n;
      let signed = cls = 0 && bits land 8 <> 0 in
      whole (integer ~signed n)
  | 1 -> (
      need s p 12 "a datatype message";
      if bits land 0x40 <> 0 then refuse "a VAX floating-point order";
      let sign = byte s (i + 2) in
      let key =
        (n, sign, byte s (p + 4), byte s (p + 5), byte s (p + 6),
         byte s (p + 7), u32 s (p + 8))
      in
      let normalised = (bits lsr 4) land 3 = 2 in
      let exact = u16 s p = 0 && u16 s (p + 2) = 8 * n in
      match List.assoc_opt key floats with
      | Some dt when normalised && exact -> whole dt
      | _ ->
          refuse "floating point of %d bytes other than IEEE binary16, \
                  bfloat16, binary32 and binary64" n)
  | 3 ->
      (* Bits 0 to 3 are the padding type, 4 to 7 the character set. *)
      { (as_bytes n) with text = Some (Fixed (bits land 0xf)) }
  | 5 | 6 -> as_bytes n
  | 8 ->
      let e = element f s p in
      if e.bytes <> n then
        refuse "an enumeration of %d bytes over %d" n e.bytes;
      if boolean s ~version ~members:bits p e then { e with dt = D.Any D.Bool }
      else { e with text = None }
  | 10 ->
      if version < 2 then refuse "an array datatype of version %d" version;
      need s p 1 "a datatype message";
      let rank = byte s p in
      let dims, base =
        if version = 2 then (p + 4, p + 4 + (8 * rank))
        else (p + 1, p + 1 + (4 * rank))
      in
      need s dims (4 * rank) "a datatype message";
      let dims = List.init rank (fun k -> u32 s (dims + (4 * k))) in
      let e = element f s base in
      (* The product of the axes and the element's size, where it fits. *)
      let fits =
        List.fold_left
          (fun m d -> if m < 0 || d = 0 || m > n / d then -1 else m * d)
          e.bytes dims
      in
      if fits <> n then
        refuse "an array of %d bytes over elements of %d" n e.bytes;
      { e with trailing = dims @ e.trailing; bytes = n }
  | 11 -> (
      let e = element f s p in
      let rectangular = bits land 7 = 1 in
      match (e.dt, e.trailing) with
      | D.Any D.Float32, [] when rectangular && n = 8 ->
          { e with dt = D.Any D.Complex64; bytes = n }
      | D.Any D.Float64, [] when rectangular && n = 16 ->
          { e with dt = D.Any D.Complex128; bytes = n }
      | _ ->
          refuse
            "a complex type of %d bytes other than rectangular float32 or \
             float64 parts"
            n)
  | 2 -> refuse "the time class"
  | 7 -> refuse "a reference"
  | 9 ->
      (* Bits 0 to 3 are the type, 1 for a string; its characters, of one
         byte each, are its properties, a base type. In the file its
         element is the string's length in 4 bytes, then its heap ID: the
         address of a global heap collection and an object's index in 4. *)
      (match bits land 0xf with
      | 0 -> refuse "variable-length, a sequence"
      | 1 -> ()
      | k -> refuse "variable-length, of type %d, which the format reserves" k);
      let base = element f s p in
      if base.bytes <> 1 then
        refuse "a variable-length string of characters of %d bytes" base.bytes;
      let id = 8 + f.offsets in
      if n <> id then
        refuse "a variable-length string of %d bytes, not the %d of its \
                length and heap ID" n id;
      { (as_bytes n) with text = Some Variable }
  | c -> refuse "class %d" c

(* Dataspaces (FMT3, IV.A.2.b) *)

let dataspace f s =
  need s 0 4 "a dataspace message";
  let version = byte s 0 and rank = byte s 1 in
  let first =
    match version with
    | 1 -> 8
    | 2 ->
        if byte s 3 = 2 then Fail.malformed "dataspace: null, of no element";
        4
    | v -> Fail.malformedf "dataspace message version %d" v
  in
  need s first (rank * f.lengths) "a dataspace message";
  let shape = Array.init rank (fun k -> size f s (first + (k * f.lengths))) in
  Storage.check_shape shape;
  shape

(* The shape of the array of elements [e] at [shape], the datatype's axes
   last. *)
let whole_shape (e : element) shape =
  Array.append shape (Array.of_list e.trailing)

(* Plans *)

type storage =
  | Compact of string
  | Contiguous of int option
  | Chunked of int option * int array

(* A shuffle states its elements' size, but libhdf5 stores none for some
   datatypes, variable-length strings among them: it cannot run it, and
   skips it in each chunk, as an optional filter. *)
type filter = Deflate | Shuffle of int option | Fletcher | Lzf

type plan = {
  shape : int array;
  e : element;
  storage : storage;
  filters : filter list;
  fill : string;
}

let dataspace_kind = 0x01
let datatype_kind = 0x03
let fill_kind = 0x05
let external_kind = 0x07
let pipeline_kind = 0x0B
let attribute_kind = 0x0C
let attribute_info = 0x15

(* The last message type FMT3 defines. *)
let known = 0x17

let message (t : header) kind =
  match List.find_opt (fun m -> m.kind = kind) t.messages with
  | None -> None
  | Some m ->
      if m.flags land 2 <> 0 then
        if kind = datatype_kind then
          Fail.malformed "a committed datatype, stored in another object"
        else
          Fail.malformedf "message %d is shared, stored in another object" kind;
      Some m.data

let required (t : header) kind what =
  match message t kind with
  | Some d -> d
  | None -> Fail.malformedf "no %s message" what

let shape (t : header) =
  Fail.file (Partial.name t.file) @@ fun () ->
  Fail.file (path_to t) @@ fun () ->
  dataspace t.form (required t dataspace_kind "dataspace")

(* The layout (FMT3, IV.A.2.i): version 3. *)
let storage (t : header) ~shape ~elt =
  let f = t.form in
  let rank = Array.length shape in
  let bytes = Array.fold_left ( * ) elt shape in
  let s = required t layout "layout" in
  need s 0 2 "a layout message";
  if byte s 0 <> 3 then
    Fail.malformedf "layout message version %d; read is 3" (byte s 0);
  match byte s 1 with
  | 0 ->
      need s 2 2 "a layout message";
      let n = u16 s 2 in
      need s 4 n "a layout message";
      if n <> bytes then
        Fail.malformedf "compact data of %d bytes for %d" n bytes;
      Compact (String.sub s 4 n)
  | 1 ->
      need s 2 (f.offsets + f.lengths) "a layout message";
      let n = size f s (2 + f.offsets) in
      let at = address f s 2 in
      if at <> None && n <> bytes then
        Fail.malformedf "contiguous data of %d bytes for %d" n bytes;
      Contiguous at
  | 2 ->
      need s 2 1 "a layout message";
      let k = byte s 2 in
      need s 3 (f.offsets + (4 * k)) "a layout message";
      if k <> rank + 1 then
        Fail.malformedf "chunks of rank %d for a dataspace of rank %d" (k - 1)
          rank;
      let dims = Array.init k (fun j -> u32 s (3 + f.offsets + (4 * j))) in
      if dims.(rank) <> elt then
        Fail.malformedf "chunks of elements of %d bytes for %d" dims.(rank) elt;
      let dims = Array.sub dims 0 rank in
      if Array.exists (( = ) 0) dims then Fail.malformed "a chunk of no element";
      Storage.check_shape dims;
      let count = Array.fold_left ( * ) 1 dims in
      if count > max_int / elt then
        Fail.malformedf "chunks of %s elements of %d bytes" (Fail.pp_shape dims)
          elt;
      Chunked (address f s 3, dims)
  | 3 -> Fail.malformed "layout class 3 (virtual)"
  | c -> Fail.malformedf "layout class %d" c

(* The filter pipeline (FMT3, IV.A.2.l), version 1, the one libhdf5 writes
   into files of superblock 0 or 1, in the order a write applies it. *)
let filters (t : header) =
  match message t pipeline_kind with
  | None -> []
  | Some s ->
      need s 0 8 "a filter pipeline message";
      if byte s 0 <> 1 then
        Fail.malformedf "filter pipeline message version %d; read is 1"
          (byte s 0);
      let n = byte s 1 in
      (* Each filter: its identifier, the length of its name, flags, the
         number of client values, the name padded to 8 bytes, the values
         of 4 bytes each, padded to 8. *)
      let rec read i k acc =
        if k = n then List.rev acc
        else begin
          need s i 8 "a filter";
          let id = u16 s i and name_n = u16 s (i + 2) in
          let values = u16 s (i + 6) in
          let i = i + 8 in
          need s i name_n "a filter";
          let name = String.sub s i name_n in
          let i = i + name_n in
          need s i (4 * values) "a filter";
          let cd = List.init values (fun j -> u32 s (i + (4 * j))) in
          let i = i + (4 * values) + if values mod 2 = 1 then 4 else 0 in
          let filter =
            match (id, cd) with
            | 1, _ -> Deflate
            | 2, [ e ] when e > 0 -> Shuffle (Some e)
            | 2, [] -> Shuffle None
            | 3, _ -> Fletcher
            | 32000, _ -> Lzf
            | 2, [ e ] ->
                Fail.malformedf "filter 2 (shuffle) of elements of %d bytes" e
            | 2, _ -> Fail.malformedf "filter 2 (shuffle) with %d values" values
            | id, _ ->
                let name =
                  match String.index_opt name '\000' with
                  | Some e -> String.sub name 0 e
                  | None -> name
                in
                Fail.malformedf
                  "filter %d%s; read are 1 (deflate), 2 (shuffle), 3 \
                   (Fletcher-32) and 32000 (LZF)"
                  id
                  (if name = "" then "" else Printf.sprintf " (%s)" name)
          in
          read i (k + 1) (filter :: acc)
        end
      in
      read 8 0 []

(* The fill value (FMT3, IV.A.2.f): one element's bytes, or one zero byte
   without one, as a datatype may state elements of 4 GiB. libhdf5 writes the
   message's version 2 into files of superblock 0 or 1, and beside it, for a
   fill value the program set, the old fill value message (IV.A.2.e), which
   holds the same value and is not read. *)
let fill (t : header) ~bytes =
  let s = required t fill_kind "fill value" in
  need s 0 1 "a fill value message";
  if byte s 0 <> 2 then
    Fail.malformedf "fill value message version %d; read is 2" (byte s 0);
  need s 0 4 "a fill value message";
  if byte s 3 <> 1 then "\000"
  else begin
    need s 4 4 "a fill value message";
    let n = u32 s 4 in
    need s 8 n "a fill value message";
    if n = 0 then "\000"
    else if n <> bytes then
      Fail.malformedf "a fill value of %d bytes for elements of %d" n bytes
    else String.sub s 8 n
  end

let plan (t : header) =
  let shape = dataspace t.form (required t dataspace_kind "dataspace") in
  let e = element t.form (required t datatype_kind "datatype") 0 in
  if List.exists (fun m -> m.kind = external_kind) t.messages then
    Fail.malformed "storage in external files";
  List.iter
    (fun m ->
      if m.kind > known && m.flags land 0x80 <> 0 then
        Fail.malformedf "message type %d, which a reader must understand" m.kind)
    t.messages;
  Storage.check_shape (whole_shape e shape);
  let storage = storage t ~shape ~elt:e.bytes in
  let filters = filters t in
  (match storage with
  | Chunked _ -> ()
  | _ ->
      if filters <> [] then Fail.malformed "filters on data that is not chunked");
  (* A compressor's output is the size its write's input had, which only a
     compressor before it leaves unknown. *)
  if List.length (List.filter (fun f -> f = Deflate || f = Lzf) filters) > 1
  then Fail.malformed "two compressing filters";
  { shape; e; storage; filters; fill = fill t ~bytes:e.bytes }

let chunk (t : header) =
  Fail.file (Partial.name t.file) @@ fun () ->
  Fail.file (path_to t) @@ fun () ->
  let shape = dataspace t.form (required t dataspace_kind "dataspace") in
  let e = element t.form (required t datatype_kind "datatype") 0 in
  match storage t ~shape ~elt:e.bytes with
  | Chunked (_, dims) -> Some dims
  | Compact _ | Contiguous _ -> None

let nbytes (t : header) =
  Fail.file (Partial.name t.file) @@ fun () ->
  let p = Fail.file (path_to t) (fun () -> plan t) in
  Array.fold_left ( * ) p.e.bytes p.shape

(* Filters, backwards *)

(* libhdf5's H5_checksum_fletcher32 (H5checksum.c): sums of the data's
   16-bit words, each its first byte high, an odd last byte as a word of
   its own, folded each 360 words. *)
let fletcher32 (b : Storage.bytes) n =
  let s1 = ref 0 and s2 = ref 0 in
  let fold () =
    s1 := (!s1 land 0xffff) + (!s1 lsr 16);
    s2 := (!s2 land 0xffff) + (!s2 lsr 16)
  in
  let words = n / 2 in
  let i = ref 0 in
  while !i < words do
    let batch = Int.min 360 (words - !i) in
    for k = !i to !i + batch - 1 do
      let w = (Array1.get b (2 * k) lsl 8) lor Array1.get b ((2 * k) + 1) in
      s1 := !s1 + w;
      s2 := !s2 + !s1
    done;
    i := !i + batch;
    fold ()
  done;
  if n mod 2 = 1 then begin
    s1 := !s1 + (Array1.get b (n - 1) lsl 8);
    s2 := !s2 + !s1;
    fold ()
  end;
  fold ();
  ((!s2 lsl 16) lor !s1) land 0xffff_ffff

(* The checksum's bytes swapped within each half, which libhdf5 before
   1.6.3 wrote on little-endian hosts and libhdf5 still accepts. *)
let reversed c =
  let swap h = ((h land 0xff) lsl 8) lor (h lsr 8) in
  (swap (c lsr 16) lsl 16) lor swap (c land 0xffff)

let create n = Array1.create int8_unsigned c_layout n

(* libhdf5's unshuffle (H5Zshuffle.c): byte [b] of element [j] is byte
   [b * m + j] of the input, of [m] elements of [e] bytes; the bytes past
   the last whole element stay in place. *)
let unshuffle e (src : Storage.bytes) n =
  let m = n / e in
  if e <= 1 || m <= 1 then src
  else begin
    let dst = create n in
    for b = 0 to e - 1 do
      for j = 0 to m - 1 do
        Array1.unsafe_set dst ((j * e) + b)
          (Array1.unsafe_get src ((b * m) + j))
      done
    done;
    let rest = n - (m * e) in
    Array1.blit (Array1.sub src (m * e) rest) (Array1.sub dst (m * e) rest);
    dst
  end

let filter_name = function
  | Deflate -> "1 (deflate)"
  | Shuffle _ -> "2 (shuffle)"
  | Fletcher -> "3 (Fletcher-32)"
  | Lzf -> "32000 (LZF)"

(* The most bytes a filter's one stored byte decodes to: deflate's 258-byte
   match from a length code and a distance code of a bit each (RFC 1951),
   and LZF's 264-byte match from 3 bytes. *)
let ratio = function Deflate -> 1032 | Lzf -> 88 | Shuffle _ | Fletcher -> 1

(* The filters a chunk's [mask] does not skip, with the size of their
   output on a write, the chunk's [bytes] grown by each checksum before
   it. *)
let applied filters ~mask ~bytes =
  let _, acc =
    List.fold_left
      (fun (k, acc) f ->
        let skipped = mask land (1 lsl k) <> 0 in
        let before = match acc with (_, n) :: _ -> n | [] -> bytes in
        if skipped then (k + 1, acc)
        else
          let after = match f with Fletcher -> before + 4 | _ -> before in
          (k + 1, (f, after) :: acc))
      (0, []) filters
  in
  acc

(* The chunk [src] of [stored] bytes through [filters] backwards, to its
   [bytes]. Each filter's output is the size the write gave its input. *)
let unfilter ~filters ~mask ~bytes src stored =
  let steps = applied filters ~mask ~bytes in
  let rec back steps src n =
    match steps with
    | [] ->
        if n <> bytes then Fail.malformedf "%d bytes for a chunk of %d" n bytes;
        src
    | (f, _) :: rest ->
        (* What this filter's write was given: the output of the one before
           it, or the chunk. *)
        let size = match rest with (_, m) :: _ -> m | [] -> bytes in
        let fail what = Fail.malformedf "filter %s: %s" (filter_name f) what in
        let src, n =
          match f with
          | Fletcher ->
              if n <= 4 then fail "no data before the checksum";
              let stored = ref 0 in
              for k = 3 downto 0 do
                stored := (!stored lsl 8) lor Array1.get src (n - 4 + k)
              done;
              let c = fletcher32 src (n - 4) in
              if !stored <> c && !stored <> reversed c then
                fail "the checksum does not match the data";
              (src, n - 4)
          | Shuffle (Some e) -> (unshuffle e src n, n)
          | Shuffle None -> fail "applied, stating no element size"
          | Deflate | Lzf -> (
              let dst = create size in
              let decode =
                if f = Lzf then Lz.Lzf.decode else Lz.Zlib.decode
              in
              match decode (Array1.sub src 0 n) dst with
              | Ok { produced; _ } when produced = size -> (dst, size)
              | Ok { produced; _ } ->
                  fail (Printf.sprintf "%d bytes, not %d" produced size)
              | Error e -> fail (Format.asprintf "%a" Lz.pp_error e))
        in
        back rest src n
  in
  back steps src stored

(* Boxes *)

(* [each lo hi f] applies [f] to every index between [lo] and [hi], the
   last axis excluded, in C order. *)
let each lo hi f =
  let r = Array.length lo in
  if Array.for_all2 ( < ) lo hi then begin
    let i = Array.copy lo in
    let rec go a =
      if a >= r - 1 then f i
      else
        for v = lo.(a) to hi.(a) - 1 do
          i.(a) <- v;
          go (a + 1)
        done
    in
    go 0
  end

(* The byte strides of an array of [dims] elements of [e] bytes. *)
let strides dims e =
  let r = Array.length dims in
  let s = Array.make r e in
  for a = r - 2 downto 0 do
    s.(a) <- s.(a + 1) * dims.(a + 1)
  done;
  s

(* [copy ~src ~origin ~dims ~e ~lo ~hi dst ~start ~shape] copies the
   elements [lo] to [hi] (exclusive) of an array of [dims] elements of [e]
   bytes, whose first is the dataset's element [origin] and whose [n] bytes
   from [at] are [src at n], into [dst], the box of [shape] elements from
   [start]. *)
let copy ~src ~origin ~dims ~e ~lo ~hi dst ~start ~shape =
  let r = Array.length lo in
  if r = 0 then Array1.blit (src 0 e) (Array1.sub dst 0 e)
  else begin
    let cs = strides dims e and os = strides shape e in
    let span = (hi.(r - 1) - lo.(r - 1)) * e in
    each lo hi (fun i ->
        let at = ref 0 and out = ref 0 in
        for a = 0 to r - 1 do
          let v = if a = r - 1 then lo.(a) else i.(a) in
          at := !at + ((v - origin.(a)) * cs.(a));
          out := !out + ((v - start.(a)) * os.(a))
        done;
        Array1.blit (src !at span) (Array1.sub dst !out span))
  end

(* A box of the dataset, [shape] elements from [start], and the byte [out] of
   the result from which its elements lie, in C order. A window is one box; rows
   are a box for each window, one after the other, which differ along axis 0
   alone. *)
type box = { start : int array; shape : int array; out : int }

let box_bytes e b = Array.fold_left ( * ) e b.shape
let box_end b = Array.map2 ( + ) b.start b.shape

(* Grids of chunks

   The chunks that boxes cover, by offset: a grid is those between two of its
   corners. Grids are disjoint and in C order, so that a B-tree's walk asks for
   the next chunk past a key, and never lists them: a small file may name far
   more chunks than it holds. *)

type grid = { first : int array; last : int array }

(* The grids of the chunks of [dims] elements the boxes cover, each box of some
   element. *)
let grids dims boxes =
  let origin i = Array.map2 (fun v d -> v / d * d) i dims in
  let grid b =
    let last = Array.map (fun h -> h - 1) (box_end b) in
    { first = origin b.start; last = origin last }
  in
  let join joined g =
    match joined with
    | p :: rest when g.first.(0) <= p.last.(0) + dims.(0) ->
        { p with last = Array.map2 Int.max p.last g.last } :: rest
    | _ -> g :: joined
  in
  List.map grid boxes |> List.sort compare |> List.fold_left join [] |> List.rev
  |> Array.of_list

(* The number of chunks of the grids. *)
let count ~dims grids =
  let along g a d = ((g.last.(a) - g.first.(a)) / d) + 1 in
  Array.fold_left
    (fun n g -> n + Array.fold_left ( * ) 1 (Array.mapi (along g) dims))
    0 grids

(* The first chunk of the grid [g] at or past the offset [at], if any. *)
let next_in ~dims g at =
  let r = Array.length dims in
  (* [at] up to axis [a], then [v], then the grid's first. *)
  let from a v =
    Array.init r (fun k ->
        if k < a then at.(k) else if k = a then v else g.first.(k))
  in
  let rec go a =
    if a = r then Some at
    else if at.(a) < g.first.(a) then Some (from a g.first.(a))
    else if at.(a) > g.last.(a) then None
    else
      let v = at.(a) / dims.(a) * dims.(a) in
      match if v = at.(a) then go (a + 1) else None with
      | Some _ as o -> o
      | None when v = g.last.(a) -> None
      | None -> Some (from a (v + dims.(a)))
  in
  go 0

(* The first chunk of the grids at or past the offset [at], if any. *)
let next_chunk ~dims grids at =
  let n = Array.length grids in
  let lo = ref 0 and hi = ref (n - 1) in
  while !lo < !hi do
    let mid = (!lo + !hi) / 2 in
    if grids.(mid).last.(0) < at.(0) then lo := mid + 1 else hi := mid
  done;
  if n = 0 then None
  else
    match next_in ~dims grids.(!lo) at with
    | Some _ as o -> o
    | None when !lo + 1 < n -> Some grids.(!lo + 1).first
    | None -> None

(* Chunk B-trees (FMT3, III.A.1, node type 1) *)

(* A chunk's record: its offset in elements, its address, its stored bytes
   and its filter mask. *)
type record = { at : int; stored : int; mask : int }

module Offsets = Map.Make (struct
  type t = int array

  let compare = compare
end)

(* The records of the chunks the B-tree at [root] lists among those of [grids],
   by offset: a chunk it lacks was never written. *)
let chunks r lacks ~dims root grids =
  let rank = Array.length dims in
  let key = 8 + (8 * (rank + 1)) in
  let offset k =
    Array.init rank (fun a -> uint "a chunk offset" k (8 + (8 * a)) 8)
  in
  let found = ref Offsets.empty in
  (* [visit at ~level ~past] reads the node at [at], whose chunks lie before the
     offset [past], if any. *)
  let rec visit at ~level ~past =
    let l, keys, children = node r ~kind:1 ~key at in
    (match level with
    | Some v when v <> l ->
        Fail.malformedf "the B-tree node at byte %d is at level %d, not %d" at l
          v
    | _ -> ());
    let lows = Array.map offset keys in
    let n = Array.length children in
    for i = 0 to n - 1 do
      (* Child [i] holds the chunks from key [i], up to key [i + 1]. *)
      let past = if i = n - 1 then past else Some lows.(i + 1) in
      let before o =
        match past with None -> true | Some p -> compare o p < 0
      in
      match next_chunk ~dims grids lows.(i) with
      | Some o when before o ->
          if l > 0 then below children.(i) ~level:(Some (l - 1)) ~past
          else if o = lows.(i) then
            let k = keys.(i) in
            let c = { at = children.(i); stored = u32 k 0; mask = u32 k 4 } in
            found := Offsets.add o c !found
      | _ -> ()
    done
  and below at ~level ~past =
    ignore
      (Partial.attempt lacks (fun () -> visit at ~level ~past) : unit option)
  in
  if grids <> [||] then below root ~level:None ~past:None;
  !found

(* Windows *)

(* The layout of an array of [shape] elements [e]. *)
let layout (e : element) shape =
  L.contiguous (Iarray.of_array (whole_shape e shape))

let output (e : element) shape buf =
  Storage.owned ~big:e.big buf e.dt (layout e shape)

(* [repeat fill dst] fills [dst] with the bytes of [fill] repeated, which divide
   it: once at its start, then what is filled onto the rest, doubling. *)
let repeat fill dst =
  String.iteri (fun i c -> Array1.set dst i (Char.code c)) fill;
  let n = Array1.dim dst and filled = ref (String.length fill) in
  while !filled < n do
    let m = Int.min !filled (n - !filled) in
    Array1.blit (Array1.sub dst 0 m) (Array1.sub dst !filled m);
    filled := !filled + m
  done

let box_error (t : header) ~start ~shape dims =
  let r = Array.length dims in
  if Array.length start <> r || Array.length shape <> r then
    Fail.invalid_argf
      "Nx_io.Hdf5.window: a box of rank %d from rank %d for %s of rank %d"
      (Array.length shape) (Array.length start) (path_to t) r;
  for a = 0 to r - 1 do
    if start.(a) < 0 || shape.(a) < 0 || start.(a) > dims.(a) - shape.(a) then
      Fail.invalid_argf
        "Nx_io.Hdf5.window: %d elements from %d lie outside axis %d of %s, \
         of %d"
        shape.(a) start.(a) a (path_to t) dims.(a)
  done

(* The bytes of a contiguous dataset at byte [at], of shape [dims] and elements
   of [e] bytes, from the first element of box [b] to its last: the offset of
   the first and their number. *)
let extent ~dims e at b =
  let cs = strides dims e in
  let offset i = Array.fold_left ( + ) 0 (Array.map2 ( * ) i cs) in
  let first = offset b.start in
  let last = offset (Array.map (fun h -> h - 1) (box_end b)) in
  (at + first, last + e - first)

(* The boxes to read of a contiguous dataset for the box [b]: [b], or, where no
   one piece of [file] holds the bytes from its first element to its last, the
   rows of [b] along its last axis, whose bytes lie together: the bytes between
   rows may be lacking, and are never copied. *)
let runs file ~dims e at b =
  let pos, n = extent ~dims e at b in
  let rank = Array.length dims in
  if rank = 0 || Partial.together file ~pos n then [ b ]
  else begin
    let shape = Array.make rank 1 in
    shape.(rank - 1) <- b.shape.(rank - 1);
    let rows = ref [] and out = ref b.out in
    each b.start (box_end b) (fun i ->
        let start = Array.copy i in
        start.(rank - 1) <- b.start.(rank - 1);
        rows := { start; shape; out = !out } :: !rows;
        out := !out + box_bytes e { b with shape });
    List.rev !rows
  end

(* The chunks the boxes cover of a dataset of plan [p], whose chunks of [dims]
   elements the B-tree at [root] lists: those written, in C order, each with its
   record, whose stored bytes the file holds; and whether they are all. *)
let stored_chunks (t : header) p ~root ~dims boxes =
  Partial.gather @@ fun lacks ->
  let grids = grids dims boxes in
  let r = { file = t.file; form = t.form; taken = ref 0 } in
  let found =
    match root with
    | None -> Offsets.empty
    | Some root -> chunks r lacks ~dims root grids
  in
  let bytes = Array.fold_left ( * ) p.e.bytes dims in
  let check (origin, c) =
    Storage.within ~length:(Partial.length t.file) ~pos:c.at c.stored;
    let bound =
      List.fold_left
        (fun n f -> if n > max_int / ratio f then max_int else n * ratio f)
        c.stored p.filters
    in
    if bound < bytes then
      Fail.malformedf "the chunk at %s holds %d bytes, too few for its %d"
        (Fail.pp_shape origin) c.stored bytes;
    let need () = Partial.need t.file ~pos:c.at c.stored in
    ignore (Partial.attempt lacks need : unit option)
  in
  let stored = Offsets.bindings found in
  List.iter check stored;
  (stored, Offsets.cardinal found = count ~dims grids)

(* The elements of the boxes, which tile an array of [dims] elements. What they
   take from the file is read before the result is allocated, so that a partial
   file names all it lacks. *)
let read_boxes (t : header) p ~dims boxes =
  Fail.file (path_to t) @@ fun () ->
  let e = p.e.bytes and r = Array.length p.shape in
  let total = Array.fold_left ( * ) e dims in
  let boxes = List.filter (fun b -> box_bytes e b > 0) boxes in
  (* [into dst b ~src ~origin ~dims ~lo ~hi] copies the elements [lo] to [hi] of
     [b], from [src] of [dims] elements from [origin]. *)
  let into dst b ~src ~origin ~dims ~lo ~hi =
    let dst = Array1.sub dst b.out (box_bytes e b) in
    copy ~src ~origin ~dims ~e ~lo ~hi dst ~start:b.start ~shape:b.shape
  in
  let zero = Array.make r 0 in
  let whole dst b ~src =
    into dst b ~src ~origin:zero ~dims:p.shape ~lo:b.start ~hi:(box_end b)
  in
  (* [write dst] writes the boxes' elements. *)
  let write =
    match p.storage with
    | Compact s ->
        fun dst ->
          let src = create (String.length s) in
          String.iteri (fun i c -> Array1.unsafe_set src i (Char.code c)) s;
          List.iter (whole dst ~src:(Array1.sub src)) boxes
    | Contiguous None -> repeat p.fill
    | Contiguous (Some at) ->
        let all = Array.fold_left ( * ) e p.shape in
        Storage.within ~length:(Partial.length t.file) ~pos:at all;
        let runs =
          Array.of_list (List.concat_map (runs t.file ~dims:p.shape e at) boxes)
        in
        let ranges = Array.map (extent ~dims:p.shape e at) runs in
        let read =
          Partial.reads t.file (Array.length ranges) (Array.get ranges)
        in
        fun dst ->
          let copy i b =
            let first = fst ranges.(i) - at in
            read i @@ fun bytes ->
            whole dst b ~src:(fun i n -> Array1.sub bytes (i - first) n)
          in
          Array.iteri copy runs
    | Chunked (root, dims) ->
        let chunks, all = stored_chunks t p ~root ~dims boxes in
        let most =
          List.fold_left (fun n (_, c) -> Int.max n c.stored) 0 chunks
        in
        let read = Partial.reader t.file ~most in
        fun dst ->
          if not all then repeat p.fill dst;
          let bytes_of = Array.fold_left ( * ) e dims in
          (* The chunks come in C order, so their first rows never
             decrease. A box opens once a chunk reaches its first row and
             closes once a chunk starts past its last, so a chunk meets
             the open boxes alone: those whose rows it shares, and those
             about to close. *)
          (* A box's or a chunk's first row, and the row past its last;
             a scalar's one element is row 0. *)
          let row a = if r = 0 then 0 else a.(0) in
          let past a = if r = 0 then 1 else a.(0) in
          let by_row a b = Int.compare (row a.start) (row b.start) in
          let sorted = Array.of_list (List.stable_sort by_row boxes) in
          let next = ref 0 and opened = ref [] in
          List.iter
            (fun (origin, c) ->
              let top = Array.map2 ( + ) origin dims in
              while
                !next < Array.length sorted
                && row sorted.(!next).start < past top
              do
                opened := sorted.(!next) :: !opened;
                incr next
              done;
              opened :=
                List.filter (fun b -> past (box_end b) > row origin) !opened;
              (* The part of each open box the chunk holds. *)
              let parts =
                List.filter_map
                  (fun b ->
                    let lo = Array.map2 Int.max origin b.start in
                    let hi = Array.map2 Int.min top (box_end b) in
                    if Array.for_all2 ( < ) lo hi then Some (b, lo, hi)
                    else None)
                  !opened
              in
              read ~pos:c.at c.stored @@ fun stored ->
              let chunk =
                try
                  unfilter ~filters:p.filters ~mask:c.mask ~bytes:bytes_of
                    stored c.stored
                with Fail.Malformed m ->
                  Fail.malformedf "chunk at %s, byte %d: %s"
                    (Fail.pp_shape origin) c.at m
              in
              List.iter
                (fun (b, lo, hi) ->
                  into dst b ~src:(Array1.sub chunk) ~origin ~dims ~lo ~hi)
                parts)
            chunks
  in
  let buf = B.create Rig.host total in
  if total > 0 then B.write buf int8_unsigned write;
  output p.e dims buf

let window { header = t; source } ~start ~shape =
  source.run @@ fun () ->
  let p = Fail.file (path_to t) (fun () -> plan t) in
  box_error t ~start ~shape p.shape;
  read_boxes t p ~dims:shape [ { start; shape; out = 0 } ]

let rows { header = t; source } ~row ~rows =
  let by = "Nx_io.Hdf5.rows" in
  if Array.length row <> Array.length rows then
    Fail.invalid_argf "%s: %d windows' rows and %d counts" by (Array.length row)
      (Array.length rows);
  source.run @@ fun () ->
  let p = Fail.file (path_to t) (fun () -> plan t) in
  let rank = Array.length p.shape in
  if rank = 0 then
    Fail.invalid_argf "%s: %s is scalar, of no row" by (path_to t);
  let n = p.shape.(0) and cell = Array.sub p.shape 1 (rank - 1) in
  let numel =
    List.fold_left ( * ) (Array.fold_left ( * ) 1 cell) p.e.trailing
  in
  let limit = L.max_numel / Int.max 1 numel in
  let row_bytes = Array.fold_left ( * ) p.e.bytes cell in
  let k = ref 0 and boxes = ref [] in
  Array.iteri
    (fun j r ->
      let m = rows.(j) in
      if r < 0 || m < 0 then
        Fail.invalid_argf "%s: window %d, row %d, rows %d" by j r m;
      if r > n - m then
        Fail.invalid_argf
          "%s: window %d, %d rows from row %d, ends past %d rows" by j m r n;
      if m > limit - !k then
        Fail.invalid_argf "%s: the windows hold more than 2^53 %s" by
          (if numel = 0 then "rows" else "elements");
      let start = Array.make rank 0 and shape = Array.copy p.shape in
      start.(0) <- r;
      shape.(0) <- m;
      boxes := { start; shape; out = !k * row_bytes } :: !boxes;
      k := !k + m)
    row;
  read_boxes t p ~dims:(Array.append [| !k |] cell) (List.rev !boxes)

let values { header = t; source } =
  source.run @@ fun () ->
  let p = Fail.file (path_to t) (fun () -> plan t) in
  match p.storage with
  | Contiguous (Some at) ->
      Fail.file (path_to t) @@ fun () ->
      let bytes = Array.fold_left ( * ) p.e.bytes p.shape in
      let bytes = Partial.view t.file ~pos:at bytes in
      Storage.value ~big:p.e.big bytes p.e.dt (layout p.e p.shape)
  | Compact _ | Contiguous None | Chunked _ ->
      let start = Array.make (Array.length p.shape) 0 in
      read_boxes t p ~dims:p.shape [ { start; shape = p.shape; out = 0 } ]

(* Strings (FMT3, IV.A.2.d, classes 3 and 9) *)

(* The padding types of a fixed-length string. *)
let null_terminated = 0
let null_padded = 1
let space_padded = 2

(* [trim c s] is [s] without the [c]s that end it. *)
let trim c s =
  let n = ref (String.length s) in
  while !n > 0 && s.[!n - 1] = c do
    decr n
  done;
  String.sub s 0 !n

let pad8 n = (n + 7) land lnot 7

(* A global heap collection's first bytes, which a reader takes first: the
   size libhdf5 gives a collection at least (H5HG_MINSIZE), FMT3's default
   and minimum (III.E). *)
let smallest_collection = 4096

(* The global heap collection (FMT3, III.E) at [at], its bytes taken in
   [r]: each object's bytes, by index. libhdf5 pads the collection's header
   and each object's to 8 bytes (H5HG_SIZEOF_HDR, H5HG_SIZEOF_OBJHDR), 16
   for lengths of 2, 4 or 8 bytes, which FMT3 does not state. *)
let collection (r : reader) at =
  Fail.file (Printf.sprintf "the global heap collection at byte %d" at)
  @@ fun () ->
  let f = r.form and length = Partial.length r.file in
  let head = pad8 (8 + f.lengths) in
  if at > length - head then Fail.malformed "past the file's end";
  Partial.need r.file ~pos:at (Int.min smallest_collection (length - at));
  let s = get r ~pos:at head in
  if String.sub s 0 4 <> "GCOL" then Fail.malformed "no signature GCOL";
  if byte s 4 <> 1 then Fail.malformedf "version %d; read is 1" (byte s 4);
  let n = size f s 8 in
  if n < head || n > length - at then
    Fail.malformedf "of %d bytes, from byte %d of a file of %d" n at length;
  take r n;
  let s = get r ~pos:at n in
  let objects = Hashtbl.create 16 in
  (* Each object: its index, its reference count, 4 bytes reserved, its size
     and its data, padded to 8 bytes. Index 0, the free space, ends them, as
     do fewer bytes than an object's header. *)
  let rec walk i =
    if i <= n - head && u16 s i <> 0 then begin
      let index = u16 s i and k = size f s (i + 8) and data = i + head in
      if k > n - data then
        Fail.malformedf "object %d of %d bytes ends past the collection's %d"
          index k n;
      if Hashtbl.mem objects index then
        Fail.malformedf "two objects of index %d" index;
      Hashtbl.add objects index (String.sub s data k);
      walk (data + pad8 k)
    end
  in
  walk head;
  objects

(* The [count] strings of datatype [text] whose elements, [width] bytes
   each, [b] holds in order, of the header [t]'s file. A fixed-length string
   is cut as its padding states. A variable-length string is the bytes its
   length states, the object its heap ID names, which the elements that name
   it share; of length 0, it is [""] and reads no heap. Each collection is
   read once, all those the strings lack in one round. *)
let strings_of (t : header) text ~width b count =
  match text with
  | Fixed pad ->
      if pad > space_padded then
        Fail.malformedf "string padding %d, which the format reserves" pad;
      let cut s =
        if pad = null_terminated then
          match String.index_opt s '\000' with
          | Some i -> String.sub s 0 i
          | None -> s
        else if pad = null_padded then trim '\000' s
        else trim ' ' s
      in
      Array.init count (fun i -> cut (String.sub b (i * width) width))
  | Variable ->
      let f = t.form in
      let id i =
        let at = i * width in
        (u32 b at, address f b (at + 4), u32 b (at + 4 + f.offsets))
      in
      let r = { file = t.file; form = f; taken = ref 0 } in
      let heaps = Hashtbl.create 8 in
      (* A collection the file lacks is kept too, so a round tries each
         once; [gather] stops where one lacks bytes. *)
      Partial.gather (fun lacks ->
          for i = 0 to count - 1 do
            match id i with
            | n, Some at, _ when n > 0 && at > 0 && not (Hashtbl.mem heaps at)
              ->
                Hashtbl.replace heaps at
                  (Partial.attempt lacks (fun () -> collection r at))
            | _ -> ()
          done);
      Array.init count (fun i ->
          Fail.file (Printf.sprintf "string %d" i) @@ fun () ->
          match id i with
          | 0, _, _ -> ""
          | n, None, _ -> Fail.malformedf "%d bytes at the undefined address" n
          | n, Some 0, _ -> Fail.malformedf "%d bytes at the null heap ID" n
          | n, Some at, k -> (
              match Hashtbl.find_opt (Option.get (Hashtbl.find heaps at)) k with
              | None ->
                  Fail.malformedf
                    "the global heap collection at byte %d: no object %d" at k
              | Some o when String.length o <> n ->
                  Fail.malformedf
                    "the global heap collection at byte %d: object %d of %d \
                     bytes for a string of %d"
                    at k (String.length o) n
              | Some o -> o))

let strings { header = t; source } (Nx.P x) =
  let by = "Nx_io.Hdf5.strings" in
  source.run @@ fun () ->
  Fail.file (path_to t) @@ fun () ->
  let e = element t.form (required t datatype_kind "datatype") 0 in
  let text, width =
    match (e.text, List.rev e.trailing) with
    | Some text, width :: _ -> (text, width)
    | _ -> Fail.invalid_argf "%s: %s holds no strings" by (path_to t)
  in
  let dims = Nx.shape x in
  let r = Array.length dims in
  (match D.equal_witness (Nx.dtype x) D.Uint8 with
  | Some Type.Equal when r > 0 && dims.(r - 1) = width -> ()
  | _ ->
      Fail.invalid_argf
        "%s: %s: %s of shape %s, uint8 with a last extent of %d expected" by
        (path_to t)
        (D.name (Nx.dtype x))
        (Fail.pp_shape dims) width);
  let b =
    Storage.with_bytes ~by x (fun b ->
        String.init (Array1.dim b) (fun i -> Char.unsafe_chr b.{i}))
  in
  let count = Array.fold_left ( * ) 1 (Array.sub dims 0 (r - 1)) in
  strings_of t text ~width b count

(* Attributes (FMT3, IV.A.2.m), versions 1 to 3. libhdf5 writes version 3
   for a name whose encoding is UTF-8, which differs from version 2 by
   that encoding's byte. *)

(* An attribute message: its name [key], whether its datatype or
   dataspace is shared, its datatype, its dataspace, and its data from
   [at]. *)
type attr = {
  key : string;
  shared : bool;
  dt : string;
  ds : string;
  at : int;
}

let attr s =
  need s 0 8 "an attribute message";
  let version = byte s 0 in
  let name_n = u16 s 2 and dt_n = u16 s 4 and ds_n = u16 s 6 in
  let first, pad =
    match version with
    | 1 -> (8, pad8)
    | 2 -> (8, Fun.id)
    | 3 -> (9, Fun.id)
    | v -> Fail.malformedf "attribute message version %d; read are 1 to 3" v
  in
  let dt_at = first + pad name_n in
  let ds_at = dt_at + pad dt_n in
  let at = ds_at + pad ds_n in
  need s first name_n "an attribute message";
  need s dt_at dt_n "an attribute message";
  need s ds_at ds_n "an attribute message";
  need s at 0 "an attribute message";
  let key = String.sub s first name_n in
  let key =
    match String.index_opt key '\000' with
    | Some e -> String.sub key 0 e
    | None -> key
  in
  let shared = version > 1 && byte s 1 land 3 <> 0 in
  let dt = String.sub s dt_at dt_n and ds = String.sub s ds_at ds_n in
  { key; shared; dt; ds; at }

(* The attributes of [t]'s header, each with its message's data. *)
let attrs (t : header) =
  (match message t attribute_info with
  | Some s ->
      (* The attribute info message (FMT3, IV.A.2.v): a version, flags,
         a maximum creation index when flag 0 is set, then the fractal
         heap's address. *)
      need s 0 2 "an attribute info message";
      let at = if byte s 1 land 1 <> 0 then 4 else 2 in
      need s at t.form.offsets "an attribute info message";
      if address t.form s at <> None then
        Fail.malformed "attributes stored in a fractal heap"
  | None -> ());
  List.filter_map
    (fun m ->
      if m.kind <> attribute_kind then None else Some (attr m.data, m.data))
    t.messages

let attributes (t : header) =
  Fail.file (Partial.name t.file) @@ fun () ->
  Fail.file (path_to t) @@ fun () -> List.map (fun (a, _) -> a.key) (attrs t)

type 'd attribute =
  | Array : ('v, 's, 'd) Nx.t -> 'd attribute
  | String : string -> 'd attribute
  | Strings : { shape : int array; strings : string array } -> 'd attribute

let attribute { header = t; source } name =
  source.run @@ fun () ->
  Fail.file (path_to t) @@ fun () ->
  match List.find_opt (fun (a, _) -> a.key = name) (attrs t) with
  | None -> Fail.malformedf "no attribute named %S" name
  | Some (a, data) -> (
      Fail.file name @@ fun () ->
      if a.shared then Fail.malformed "a shared datatype or dataspace";
      let e = element t.form a.dt 0 in
      let shape = dataspace t.form a.ds in
      (* [dataspace] bounds the elements, and the message their bytes. *)
      let k = Array.fold_left ( * ) 1 shape in
      if k > (String.length data - a.at) / e.bytes then
        Fail.malformed "an attribute's data ends inside its fields";
      let n = k * e.bytes in
      need data a.at n "an attribute's data";
      match (e.text, List.rev e.trailing) with
      | Some text, width :: axes ->
          let shape = Array.append shape (Array.of_list (List.rev axes)) in
          let count = Array.fold_left ( * ) 1 shape in
          let b = String.sub data a.at n in
          let strings = strings_of t text ~width b count in
          if shape = [||] then String strings.(0)
          else Strings { shape; strings }
      | _ ->
          Storage.check_shape (whole_shape e shape);
          let buf = B.create Rig.host n in
          if n > 0 then
            B.write buf int8_unsigned (fun dst ->
                for i = 0 to n - 1 do
                  Array1.unsafe_set dst i (Char.code data.[a.at + i])
                done);
          let (Nx.P x) = output e shape buf in
          Array x)

(* Results: the reads of a header alone raise [Fail.Malformed], which each
   returns as an error; the others run in their source. *)

let shape t = Fail.result (fun () -> shape t.header)
let chunk t = Fail.result (fun () -> chunk t.header)
let nbytes t = Fail.result (fun () -> nbytes t.header)
let attributes t = Fail.result (fun () -> attributes t.header)

module Group = struct
  type nonrec 'e t = 'e t

  let path = path
  let attributes = attributes
  let attribute = attribute
end

let lookup3 ?(init = 0) s = hash ~init s (String.length s)
