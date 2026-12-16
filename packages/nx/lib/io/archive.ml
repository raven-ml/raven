(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Names = Map.Make (String)
module Read = Set.Make (String)
module D = Nx_array.Dtype

(* An archive's entries, and what notes the read of one, for the [import]s whose
   [f] was given the archive. *)
type 'd t = { entries : 'd Nx.packed Names.t; note : string -> unit }

let untracked entries = { entries; note = ignore }

(* Formats build an archive from names they keep distinct and non-empty. *)

let empty = { entries = Names.empty; note = ignore }
let add name x t = { t with entries = Names.add name x t.entries }
let bindings t = Names.bindings t.entries

(* Constructors *)

let of_list entries =
  untracked
    (List.fold_left
       (fun t (name, x) ->
         if name = "" then invalid_arg "Nx_io.Archive.of_list: an empty name";
         if Names.mem name t then
           Fail.invalid_argf "Nx_io.Archive.of_list: %S is named twice" name;
         Names.add name x t)
       Names.empty entries)

let union ts =
  let shared name _ _ =
    Fail.invalid_argf "Nx_io.Archive.union: %S is in two archives" name
  in
  untracked
    (List.fold_left
       (fun acc t -> Names.union shared acc t.entries)
       Names.empty ts)

(* Queries *)

let names t = List.map fst (Names.bindings t.entries)

let to_list t =
  Names.iter (fun name _ -> t.note name) t.entries;
  bindings t

let find name t =
  t.note name;
  Names.find_opt name t.entries

(* Typed entries *)

let entry ~fn ?shape name t =
  match find name t with
  | None -> Fail.failf "Nx_io.Archive.%s: %s: no entry in the archive" fn name
  | Some (Nx.P x as entry) ->
      let check shape =
        if Nx.shape x <> shape then
          Fail.failf
            "Nx_io.Archive.%s: %s: shape %s in the archive, %s asked for" fn
            name
            (Fail.pp_shape (Nx.shape x))
            (Fail.pp_shape shape)
      in
      Option.iter check shape;
      entry

(* [typed ~fn ?shape dt name t] is [tensor ?shape dt name t], its messages
   naming [fn]. *)
let typed (type v s d) ~fn ?shape (dt : (v, s) D.t) name (t : d t) :
    (v, s, d) Nx.t =
  let (Nx.P x) = entry ~fn ?shape name t in
  match D.equal_witness (Nx.dtype x) dt with
  | Some Type.Equal -> x
  | None ->
      Fail.failf "Nx_io.Archive.%s: %s: %s in the archive, %s asked for" fn name
        (D.name (Nx.dtype x))
        (D.name dt)

let tensor ?shape dt name t = typed ~fn:"tensor" ?shape dt name t

(* [convertible dt] is [true] iff [float] converts to and from [dt]. *)
let convertible (type v s) (dt : (v, s) D.t) =
  match dt with
  | D.Float16 | D.Bfloat16 | D.Float32 | D.Float64 -> true
  | _ -> false

let float (type s d) ?shape (dt : (float, s) D.t) name (t : d t) :
    (float, s, d) Nx.t =
  let fn = "float" in
  if not (convertible dt) then
    Fail.invalid_argf
      "Nx_io.Archive.%s: %s is not float16, bfloat16, float32 or float64" fn
      (D.name dt);
  let (Nx.P x) = entry ~fn ?shape name t in
  match D.equal_witness (Nx.dtype x) dt with
  | Some Type.Equal -> x
  | None when convertible (Nx.dtype x) -> Nx.cast dt x
  | None ->
      Fail.failf
        "Nx_io.Archive.%s: %s: %s in the archive, not float16, bfloat16, \
         float32 or float64"
        fn name
        (D.name (Nx.dtype x))

(* Imports *)

(* Reads from several domains are all noted, without a lock. An [import] within
   [f] notes its reads here too. *)
let import ?(unread = fun _ -> false) f t =
  let tracker = Atomic.make Read.empty in
  let rec note name =
    let read = Atomic.get tracker in
    if
      not
        (Read.mem name read
        || Atomic.compare_and_set tracker read (Read.add name read))
    then note name
  in
  let both name =
    note name;
    t.note name
  in
  let x = f { t with note = both } in
  let read = Atomic.get tracker in
  let missed name _ = not (Read.mem name read || unread name) in
  let left = Names.filter missed t.entries in
  match Names.min_binding_opt left with
  | None -> x
  | Some (first, _) ->
      Fail.failf
        "Nx_io.Archive.import: %s: an entry in the archive, never read (1 of \
         %d)"
        first (Names.cardinal left)

(* Values *)

(* [full prefix path] is the name of the array at [path] under [prefix]. *)
let full prefix path =
  let p = Nx.Ptree.Path.to_string path in
  if prefix = "" then p else if p = "" then prefix else prefix ^ "." ^ p

(* [named ~fn prefix s x] is [x]'s arrays by their names under [prefix], which
   must be distinct and non-empty. *)
let named ~fn prefix s x =
  let add path a arrays =
    let name = full prefix path in
    if name = "" then
      Fail.invalid_argf
        "Nx_io.Archive.%s: an array at the root has no name; give it a ~prefix"
        fn;
    if Names.mem name arrays then
      Fail.invalid_argf "Nx_io.Archive.%s: %s: two arrays have this name" fn
        name;
    Names.add name (Nx.P a) arrays
  in
  Nx.Ptree.fold s add x Names.empty

let of_value ?(prefix = "") s x = untracked (named ~fn:"of_value" prefix s x)

(* [owns prefix name] is [true] iff [name] is [prefix] or lies below it. The
   empty prefix holds every name. *)
let owns prefix name =
  prefix = "" || name = prefix || String.starts_with ~prefix:(prefix ^ ".") name

let to_value ?(prefix = "") s ~like t =
  let fn = "to_value" in
  let arrays = named ~fn prefix s like in
  let entry name a = typed ~fn ~shape:(Nx.shape a) (Nx.dtype a) name t in
  (* Every entry is checked before any moves. *)
  Names.iter (fun name (Nx.P a) -> ignore (entry name a)) arrays;
  Names.iter
    (fun name _ ->
      if owns prefix name && not (Names.mem name arrays) then
        Fail.failf
          "Nx_io.Archive.%s: %s: an entry in the archive, no array in the value"
          fn name)
    t.entries;
  Nx.Ptree.map s
    (fun path a -> Nx.place (Nx.placement a) (entry (full prefix path) a))
    like
