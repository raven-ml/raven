(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(* Characters *)

let is_space c = (c >= '\t' && c <= '\r') || c = ' '
let is_digit c = c >= '0' && c <= '9'

(* [s] without the ASCII white space that starts and ends it. *)
let strip s =
  let i = ref 0 and j = ref (String.length s) in
  while !i < !j && is_space s.[!i] do
    incr i
  done;
  while !j > !i && is_space s.[!j - 1] do
    decr j
  done;
  String.sub s !i (!j - !i)

(* Targets *)

module Target = struct
  type t = {
    device : string;
    renderer : string;
    arch : string;
    interface : string;
    indices : string;
    props : string;
  }

  let empty =
    {
      device = "";
      renderer = "";
      arch = "";
      interface = "";
      indices = "";
      props = "";
    }

  let too_many sep s =
    Error (Printf.sprintf "too many '%c' in target string: '%s'" sep s)

  (* The interface and indices before a [+], split at the last [:], and the text
     after it. *)
  let opening s =
    match String.split_on_char '+' s with
    | [ _ ] -> Ok ("", "", s)
    | [ prefix; rest ] -> (
        match String.rindex_opt prefix ':' with
        | None -> Ok (prefix, "", rest)
        | Some i ->
            let n = String.length prefix in
            Ok
              ( String.sub prefix 0 i,
                String.sub prefix (i + 1) (n - i - 1),
                rest ))
    | _ -> too_many '+' s

  (* Missing fields are empty, as [AMD:LLVM] has no arch. *)
  let of_string s =
    Result.bind (opening s) @@ fun (interface, indices, rest) ->
    let fields = String.split_on_char ':' rest in
    if List.compare_length_with fields 4 > 0 then too_many ':' rest
    else
      let field i = Option.value (List.nth_opt fields i) ~default:"" in
      let upper i = String.uppercase_ascii (field i) in
      Ok
        {
          device = upper 0;
          renderer = upper 1;
          arch = field 2;
          interface;
          indices;
          props = field 3;
        }

  (* [fields] separated by [:], without the separators that end them. *)
  let join fields =
    let s = String.concat ":" fields in
    let n = ref (String.length s) in
    while !n > 0 && s.[!n - 1] = ':' do
      decr n
    done;
    String.sub s 0 !n

  let pp ppf t =
    let fst = join [ t.interface; t.indices ] in
    if fst <> "" then Format.fprintf ppf "%s+" fst;
    Format.pp_print_string ppf (join [ t.device; t.renderer; t.arch; t.props ])

  (* Each field after its length, so that no two targets write alike. *)
  let key { device; renderer; arch; interface; indices; props } =
    String.concat ""
      (List.map
         (fun s -> string_of_int (String.length s) ^ ":" ^ s)
         [ device; renderer; arch; interface; indices; props ])
end

(* Devices *)

let is_disk_device d =
  let kind =
    match String.index_opt d ':' with Some i -> String.sub d 0 i | None -> d
  in
  String.equal (String.uppercase_ascii kind) "DISK"

(* Integers and lists *)

let prod l = List.fold_left ( * ) 1 l

(* The length up to which [dedup] searches the elements kept in order, rather
   than making a table of them: most lists it is given are this short. *)
let dedup_scan = 8

let dedup (type a) (module H : Hashtbl.HashedType with type t = a) l =
  if List.compare_length_with l dedup_scan <= 0 then
    let rec kept acc = function
      | [] -> List.rev acc
      | x :: rest ->
          if List.exists (H.equal x) acc then kept acc rest
          else kept (x :: acc) rest
    in
    kept [] l
  else
    let module Seen = Hashtbl.Make (H) in
    let seen = Seen.create 16 in
    let first x =
      let before = Seen.mem seen x in
      Seen.replace seen x ();
      not before
    in
    List.filter first l

let group_by key equal l =
  let add groups x =
    let k = key x in
    match List.find_opt (fun (k', _) -> equal k' k) groups with
    | Some (_, xs) ->
        xs := x :: !xs;
        groups
    | None -> (k, ref [ x ]) :: groups
  in
  List.fold_left add [] l |> List.rev_map (fun (k, xs) -> (k, List.rev !xs))

let argsort l =
  List.mapi (fun i x -> (x, i)) l
  |> List.stable_sort (fun (x, _) (y, _) -> Int.compare x y)
  |> List.map snd

let all_same equal = function
  | [] -> true
  | first :: _ as l -> List.for_all (fun x -> equal x first) l

let get_single_element = function
  | [ x ] -> x
  | l ->
      invalid_arg
        (Printf.sprintf "get_single_element: %d elements, expected 1"
           (List.length l))

(* Division rounded down; OCaml's [/] rounds towards zero. *)
let fdiv x y =
  let q = x / y in
  if x mod y <> 0 && x < 0 <> (y < 0) then q - 1 else q

(* Rounded down, plus one when inexact: negating [amt], or adding [amt - 1] to
   [num], would wrap near the ends of [int] where the result fits. *)
let ceildiv num amt =
  let q = fdiv num amt in
  if num mod amt <> 0 then q + 1 else q

(* A non-positive [amt], which the contract leaves open, rounds as
   [fdiv (num + amt - 1) amt * amt] does. *)
let round_up num amt =
  if amt <= 0 then fdiv (num + amt - 1) amt * amt
  else
    match num mod amt with 0 -> num | r -> num + if r > 0 then amt - r else -r

let floordiv x y = if y = 0 then 0 else fdiv x y
let floormod x y = x - (floordiv x y * y)
let lo32 x = x land 0xFFFF_FFFF
let hi32 x = x asr 32
let data64 x = (hi32 x, lo32 x)
let data64_le x = (lo32 x, hi32 x)

(* Terminal text *)

type color =
  | Black
  | Red
  | Green
  | Yellow
  | Blue
  | Magenta
  | Cyan
  | White
  | Bright_black
  | Bright_red
  | Bright_green
  | Bright_yellow
  | Bright_blue
  | Bright_magenta
  | Bright_cyan
  | Bright_white
  | Rgb of int * int * int

(* The parameters of the escape sequence that paints in [color]. *)
let graphics ~background color =
  let named n = string_of_int (if background then n + 10 else n) in
  match color with
  | Black -> named 30
  | Red -> named 31
  | Green -> named 32
  | Yellow -> named 33
  | Blue -> named 34
  | Magenta -> named 35
  | Cyan -> named 36
  | White -> named 37
  | Bright_black -> named 90
  | Bright_red -> named 91
  | Bright_green -> named 92
  | Bright_yellow -> named 93
  | Bright_blue -> named 94
  | Bright_magenta -> named 95
  | Bright_cyan -> named 96
  | Bright_white -> named 97
  | Rgb (r, g, b) ->
      Printf.sprintf "%d;2;%d;%d;%d" (if background then 48 else 38) r g b

let colored ?(background = false) color st =
  if Setting.value Setting.no_color then st
  else Printf.sprintf "\027[%sm%s\027[0m" (graphics ~background color) st

let time_to_str ?(w = 8) t =
  if t > 10. then Printf.sprintf "%*.2fs " w t
  else if t > 10. /. 1e3 then Printf.sprintf "%*.2fms" w (t *. 1e3)
  else Printf.sprintf "%*.2fus" w (t *. 1e6)

let size_to_str s =
  let in_unit d unit = Printf.sprintf "%.2f %s" (float s /. float d) unit in
  if s >= 1 lsl 30 then in_unit (1 lsl 30) "GB"
  else if s >= 1 lsl 20 then in_unit (1 lsl 20) "MB"
  else if s >= 1 lsl 10 then in_unit (1 lsl 10) "KB"
  else Printf.sprintf "%d B" s

let ansistrip s =
  let n = String.length s in
  let b = Buffer.create n in
  (* The end of the escape sequence starting at [i], if one does. *)
  let escape_end i =
    if i + 2 >= n || s.[i] <> '\027' || s.[i + 1] <> '[' then None
    else if s.[i + 2] = 'K' then Some (i + 3)
    else
      let rec find j =
        if j >= n || s.[j] = '\n' then None
        else if s.[j] = 'm' then Some (j + 1)
        else find (j + 1)
      in
      find (i + 2)
  in
  let rec go i =
    if i < n then
      match escape_end i with
      | Some j -> go j
      | None ->
          Buffer.add_char b s.[i];
          go (i + 1)
  in
  go 0;
  Buffer.contents b

(* [f] folded over the characters of the UTF-8 text [s], each invalid sequence
   counting as one character, U+FFFD. *)
let fold_uchars f acc s =
  let rec go i acc =
    if i >= String.length s then acc
    else
      let d = String.get_utf_8_uchar s i in
      go (i + Uchar.utf_decode_length d) (f acc (Uchar.utf_decode_uchar d))
  in
  go 0 acc

let ansilen s = fold_uchars (fun n _ -> n + 1) 0 (ansistrip s)
let ansipad s w = s ^ String.make (max (w - ansilen s) 0) ' '

(* Whether each [)] of [s] closes a [(] before it, and each [(] is closed. *)
let is_balanced s =
  let depth = ref 0 in
  String.for_all
    (fun c ->
      if c = '(' then incr depth else if c = ')' then decr depth;
      !depth >= 0)
    s
  && !depth = 0

let strip_parens s =
  let n = String.length s in
  if n >= 2 && s.[0] = '(' && s.[n - 1] = ')' then
    let inner = String.sub s 1 (n - 2) in
    if is_balanced inner then inner else s
  else s

let pluralize st cnt =
  Printf.sprintf "%d %s%s" cnt st (if cnt = 1 then "" else "s")

let is_identifier_char = function
  | 'a' .. 'z' | 'A' .. 'Z' | '0' .. '9' | '_' -> true
  | _ -> false

let to_function_name s =
  let b = Buffer.create (String.length s) in
  let add () u =
    match Uchar.to_int u with
    | c when c < 128 && is_identifier_char (Char.chr c) ->
        Buffer.add_char b (Char.chr c)
    | c -> Buffer.add_string b (Printf.sprintf "%02X" c)
  in
  fold_uchars add () (ansistrip s);
  Buffer.contents b

(* Disk cache *)

(* [~/path] expanded as a shell does, and left as is without a home. *)
let expanduser path =
  let home =
    if Sys.win32 then
      match (Setting.getenv "USERPROFILE", Setting.getenv "HOMEPATH") with
      | Some home, _ -> Some home
      | None, Some p ->
          Some (Option.value (Setting.getenv "HOMEDRIVE") ~default:"" ^ p)
      | None, None -> None
    else
      match Setting.getenv "HOME" with
      | Some home -> Some home
      | None -> (
          try Some (Unix.getpwuid (Unix.getuid ())).pw_dir
          with Not_found -> None)
  in
  match home with
  | Some home -> Filename.concat home path
  | None -> Filename.concat "~" path

let cache_dir =
  let base =
    match Setting.getenv "XDG_CACHE_HOME" with
    | Some dir -> dir
    | None ->
        expanduser
          (if Host_config.system = "macosx" then "Library/Caches" else ".cache")
  in
  Filename.concat base "tolk"

(* Files no other user wrote *)

external open_nofollow : string -> Unix.file_descr = "tolk_open_nofollow"

(* Owners and modes: Windows has neither here. *)

let own (st : Unix.stats) = Sys.win32 || st.st_uid = Unix.geteuid ()

let others_write (st : Unix.stats) =
  (not Sys.win32) && st.st_perm land 0o022 <> 0

let safe_dir dir =
  match Unix.stat dir with
  | exception Unix.Unix_error _ -> false
  | st ->
      st.st_kind = S_DIR
      && (own st || st.st_uid = 0)
      && ((not (others_write st)) || st.st_perm land 0o1000 <> 0)

(* [path] is opened unless its last component is a link, and each check is of
   the file opened, by [fstat] on its descriptor, whatever another process
   renames to [path] meanwhile: a check of the name before the open would see
   one file and read another. Windows has no such open: a file that is no
   regular one is refused before it opens, and the file is opened shared for
   deletion, since renaming a file there holds it open for deletion. *)
let open_owned path =
  let opened () =
    if not Sys.win32 then open_nofollow path
    else
      match (Unix.lstat path).st_kind with
      | S_REG -> Unix.openfile path [ O_RDONLY; O_CLOEXEC; O_SHARE_DELETE ] 0
      | _ -> raise (Unix.Unix_error (ELOOP, "open", path))
  in
  match opened () with
  | exception Unix.Unix_error (ELOOP, _, _) -> None
  | fd -> (
      match Unix.fstat fd with
      | st when st.st_kind = S_REG && own st && not (others_write st) -> Some fd
      | _ ->
          Unix.close fd;
          None
      | exception e ->
          Unix.close fd;
          raise e)

let cachedb =
  match Setting.getenv "CACHEDB" with
  | Some dir -> dir
  | None ->
      let dir = Filename.concat cache_dir "cache" in
      if Filename.is_relative dir then Filename.concat (Sys.getcwd ()) dir
      else dir

module Diskcache = struct
  (* Bump whenever what an entry means changes without its key changing: the old
     entries would otherwise answer a different question. *)
  let version = 4
  let digest s = Digest.to_hex (Digest.string s)
  let is_hex c = is_digit c || (c >= 'a' && c <= 'f')

  let starts_with_digest name =
    String.length name >= 32 && String.for_all is_hex (String.sub name 0 32)

  (* A table's directory is named by the digest of its name, so that any name
     makes a valid, bounded file name on every file system, followed by the
     version. *)
  let table_name table = Printf.sprintf "%s_%d" (digest table) version

  let is_table_dir name =
    let n = String.length name in
    starts_with_digest name && n > 33
    && name.[32] = '_'
    && String.for_all is_digit (String.sub name 33 (n - 33))

  (* Generations

     A clear removes the entries one by one, so a put that renamed its entry
     into place after the clear had listed the files would outlive the clear,
     while a get after that put could still read an entry the clear removed
     later: results no order of the calls gives. So each entry belongs to a
     generation, and a get or a put works in the newest generation it finds. A
     clear lists the files, then makes a newer generation, the one step at
     which every table empties at once, then removes the files it listed:

       get, put   find the newest generation, then work in its entries
       clear      list the files, make a newer generation, remove what it listed

     A call that found the old generation counts as before the clear: its
     entry is gone, or stays where no call that finds the new one looks.

     A generation is an empty file of [generations_dir], so that it adds no
     byte to the files of the cache, named by a count and a name of its own:
     [0000000000000002.<name>]. The newest is the greatest name, the same for
     every process that reads the directory as it stands, as a local file
     system shows it. A clear counts one past the newest, and removes a name
     only once a greater one exists, so no generation comes back. Before the
     first clear there is none. *)
  let generations_dir =
    Filename.concat cachedb (digest "generations" ^ "_generations")

  let is_digest s = String.length s = 32 && String.for_all is_hex s
  let count_digits = 16

  let is_generation name =
    String.length name = count_digits + 33
    && String.for_all is_digit (String.sub name 0 count_digits)
    && name.[count_digits] = '.'
    && is_digest (String.sub name (count_digits + 1) 32)

  (* The generations, none while their directory does not exist, or [None] if
     it cannot be read. *)
  let generations () =
    match Unix.opendir generations_dir with
    | exception Unix.Unix_error (ENOENT, _, _) -> Some []
    | exception Unix.Unix_error _ -> None
    | dir ->
        let rec names acc =
          match Unix.readdir dir with
          | name -> names (if is_generation name then name :: acc else acc)
          | exception End_of_file -> Some acc
          | exception Unix.Unix_error _ -> None
        in
        Fun.protect ~finally:(fun () -> Unix.closedir dir) (fun () -> names [])

  let newest names = List.fold_left max "" names

  (* The cache's generation: [""] before the first clear, else the digest of
     the newest generation's name, or [None] if it cannot be found. *)
  let generation () =
    Option.map
      (fun names -> match newest names with "" -> "" | name -> digest name)
      (generations ())

  (* An entry's file is named by the digest of its key, followed by a dot and
     the digest of its generation's name after the first clear; a write in
     progress by the digest of its key, a dot and a suffix that ends in [.tmp].
     An entry of a generation reads, to a tolk from before generations, as a
     write in progress. The write's name is the shorter of the two, since
     Windows holds a path of at most 259 characters: beneath {!cachedb} the
     longest path is then a table's directory and an entry of a generation, of
     34 and 65. *)
  let is_entry name =
    starts_with_digest name && (String.length name = 32 || name.[32] = '.')

  let is_whole_entry name =
    let n = String.length name in
    starts_with_digest name
    && (n = 32
       || (n = 65 && name.[32] = '.' && is_digest (String.sub name 33 32)))

  let entry_path name generation key =
    let suffix = if generation = "" then "" else "." ^ generation in
    Filename.concat (Filename.concat cachedb name) (digest key ^ suffix)

  let enabled () = Setting.value Setting.cachelevel >= 1

  (* An entry is the lengths of its stored key and value, the digest of both, a
     newline, the stored key and the value. The stored key is its place, the
     name of its table's directory, which names the table and the version, a
     dot and its generation, then a newline and the key. Keeping the key tells
     a digest collision from a hit, and keeping the place an entry that a
     writer of the cache moved to another table, version or generation, as an
     entry from before a clear: either reads as no entry. The lengths tell a
     truncated entry from a whole one, and the digest a damaged one: a byte
     changed on disk would otherwise read as another value, such as a program
     with another constant or a binary with another instruction. *)
  let place name generation = name ^ "." ^ generation
  let stored place key = place ^ "\n" ^ key

  let encode key value =
    Printf.sprintf "%d %d %s\n%s%s" (String.length key) (String.length value)
      (digest (key ^ value)) key value

  (* Whether [contents] from [at] holds [stored name key], compared where it
     lies. *)
  let holds contents at name key =
    let n = String.length name in
    let rec same s from i =
      i = String.length s
      || (contents.[from + i] = s.[i] && same s from (i + 1))
    in
    same name at 0 && contents.[at + n] = '\n' && same key (at + n + 1) 0

  let decode path name key contents =
    match
      Scanf.sscanf_opt contents "%u %u %32[0-9a-f]\n%n"
        (fun klen vlen sum start -> (klen, vlen, sum, start))
    with
    | Some (klen, vlen, sum, start)
      when let rest = String.length contents - start in
           klen >= 0 && klen <= rest
           && vlen = rest - klen
           && Digest.to_hex (Digest.substring contents start rest) = sum ->
        if klen <> String.length name + 1 + String.length key
           || not (holds contents start name key)
        then None
        else Some (String.sub contents (start + klen) vlen)
    | _ -> failwith (path ^ ": malformed cache entry")

  (* An entry reads only from a file of this user's that no other can write,
     reached through no link ([open_owned]): any other file is no entry. *)
  let read path =
    Option.map
      (fun fd ->
        let ic = Unix.in_channel_of_descr fd in
        Fun.protect ~finally:(fun () -> close_in ic) (fun () ->
            In_channel.input_all ic))
      (open_owned path)

  let sys_error path e = Sys_error (path ^ ": " ^ Unix.error_message e)

  (* [touch fd] sets the times of the file [fd] is open on to now. *)
  external touch : Unix.file_descr -> unit = "tolk_touch"

  (* A read marks the entry used, for the order in which a trim removes entries.
     The mark is a hint: an entry removed meanwhile, or one the process may only
     read, keeps its time and is still a hit, and no error of the mark escapes.

     It sets the time through a descriptor shared for deletion. [Unix.utimes]
     sets it by path, and on Windows holds the file without sharing it for
     deletion meanwhile, so a put renaming a new entry over it would fail and
     keep the old one. The descriptor is opened for writing, which on Windows
     is what lets it set the file's times. *)
  let mark path =
    match Unix.openfile path [ O_WRONLY; O_CLOEXEC; O_SHARE_DELETE ] 0 with
    | exception Unix.Unix_error _ -> ()
    | fd ->
        (try touch fd with Unix.Unix_error _ -> ());
        (try Unix.close fd with Unix.Unix_error _ -> ())

  (* An entry missing when it is opened is a miss, even if a put renames one
     into place before the error is read, and so is any entry while the
     generations cannot be read. *)
  let get ~table key =
    if not (enabled ()) then None
    else
      match generation () with
      | None -> None
      | Some generation -> (
          let name = table_name table in
          let path = entry_path name generation key in
          match read path with
          | None -> None
          | Some contents ->
              let value =
                decode path (place name generation) key contents
              in
              if Option.is_some value then mark path;
              value
          | exception Unix.Unix_error (ENOENT, _, _) -> None
          | exception Unix.Unix_error (e, _, _) ->
              if Sys.file_exists path then raise (sys_error path e) else None)

  (* A file already gone is removed, even if another process makes it again
     before the error is read. *)
  let remove file =
    try Unix.unlink file with
    | Unix.Unix_error (ENOENT, _, _) -> ()
    | Unix.Unix_error (e, _, _) -> raise (sys_error file e)

  (* The cache's size is the length of one file, named like a table by the
     digest of [size], which each put grows by a byte per started KiB of its
     entry: appends from any number of processes add up without a lock, and one
     [fstat] reads their sum. A trim sets it to the size it measured. *)
  let size_file = Filename.concat cachedb (digest "size" ^ "_size")
  let kib bytes = (bytes + 1023) / 1024

  (* The bytes that entries of [bytes] hold with their count. *)
  let held bytes = bytes + kib bytes

  (* On Windows, a descriptor opened for writing as well as appending writes
     where the file ended when it was opened, so concurrent appends overwrite
     each other; one opened only to append writes at the end. *)
  let append_flags =
    let access = if Sys.win32 then [] else [ Unix.O_WRONLY ] in
    access @ [ Unix.O_APPEND; O_CREAT; O_CLOEXEC; O_SHARE_DELETE ]

  (* [count bytes] adds an entry of [bytes] to the size and is the KiB counted,
     or [None] if the size cannot be written, as on a full disk. *)
  let count bytes =
    match Unix.openfile size_file append_flags 0o644 with
    | exception Unix.Unix_error _ -> None
    | fd -> (
        Fun.protect ~finally:(fun () -> Unix.close fd) @@ fun () ->
        let n = kib bytes in
        try
          ignore (Unix.write_substring fd (String.make n '\000') 0 n);
          Some (Unix.fstat fd).st_size
        with Unix.Unix_error _ -> None)

  (* Whether a link stands at [dir]: puts and trims keep out of it, so that
     they write and remove within {!cachedb}. *)
  let linked dir =
    match Unix.lstat dir with
    | st -> st.st_kind = S_LNK
    | exception Unix.Unix_error _ -> false

  (* The files named like entries in every table and version, whole or being
     written, each with its name, path, length and the time it was last used. *)
  let files () =
    let stat dir name =
      let path = Filename.concat dir name in
      match Unix.stat path with
      | st -> Some (name, path, st.st_size, st.st_mtime)
      | exception Unix.Unix_error _ -> None
    in
    let in_table name =
      let dir = Filename.concat cachedb name in
      match if linked dir then [||] else Sys.readdir dir with
      | names ->
          Array.to_list names |> List.filter is_entry
          |> List.filter_map (stat dir)
      | exception Sys_error _ -> []
    in
    match Sys.readdir cachedb with
    | names ->
        Array.to_list names |> List.filter is_table_dir
        |> List.concat_map in_table
    | exception Sys_error _ -> []

  (* [discard path] removes [path] if it can; it is whether [path] is gone. *)
  let discard path =
    match Sys.remove path with
    | () -> true
    | exception Sys_error _ -> not (Sys.file_exists path)

  (* A count that cannot be set stays above the bound, and the next put trims
     again. *)
  let set_count kib =
    try
      let fd =
        Unix.openfile size_file
          [ O_WRONLY; O_CREAT; O_SHARE_DELETE; O_CLOEXEC ]
          0o644
      in
      Fun.protect
        ~finally:(fun () -> Unix.close fd)
        (fun () -> Unix.ftruncate fd kib)
    with Unix.Unix_error _ -> ()

  (* A put writes its entry aside and renames it within moments, so a write in
     progress last written this many seconds ago is one a process killed while
     writing left. ccache removes its temporary files at this age. *)
  let stale_write = 3600.

  (* Entries are kept from the one used most recently, while they, an entry of
     [room] bytes about to be written and their count hold four fifths of
     [limit]; the rest are removed. A trim walks every entry, so it leaves a
     fifth of the bound for the puts before the next. Stale writes are removed,
     since nothing else would. A trim never fails a put: what it cannot read or
     remove, as a table another process clears or, on Windows, a file another
     process has open, it leaves for the next trim. *)
  let trim limit room =
    let stale = Unix.gettimeofday () -. stale_write in
    let target = limit - (limit / 5) in
    let entries, writes =
      List.partition (fun (name, _, _, _) -> is_whole_entry name) (files ())
    in
    List.iter
      (fun (_, path, _, time) -> if time < stale then ignore (discard path))
      writes;
    let unless_discarded kept (_, path, size, _) =
      if discard path then kept else kept + size
    in
    let rec keep kept = function
      | (_, _, size, _) :: older when held (kept + size + room) <= target ->
          keep (kept + size) older
      | rest -> List.fold_left unless_discarded kept rest
    in
    let newest_first =
      List.sort (fun (_, _, _, a) (_, _, _, b) -> Float.compare b a) entries
    in
    set_count (kib (keep 0 newest_first + room))

  let rec mkdir_p dir =
    if not (Sys.file_exists dir) then begin
      mkdir_p (Filename.dirname dir);
      try Sys.mkdir dir 0o755 with Sys_error _ when Sys.file_exists dir -> ()
    end

  (* The entry is counted, and the cache trimmed, before it is written: a write
     that fails for want of space then finds the space freed, by its own trim or
     the next put's. A size that cannot be counted is measured, as is a cache
     without a size, new or written before the cache counted it. *)
  let make_room limit bytes =
    let measured = Sys.file_exists size_file in
    let over =
      match count bytes with
      | Some counted -> held (counted * 1024) > limit
      | None -> true
    in
    if limit > 0 && ((not measured) || over) then trim limit bytes

  (* [rename src dst] renames [src] over [dst]. On Windows [Sys.rename] fails
     while any handle has [dst] open, the cache's own reads and marks
     included; this one replaces a file open shared for deletion. *)
  external rename : string -> string -> unit = "tolk_rename"

  (* The entry is written aside and renamed into place, so readers never see it
     half written. The file aside is made with [O_CREAT | O_EXCL], which
     follows no link and makes no file where one stands, readable and
     writable by this user alone, and a rename replaces a link at [path]
     itself. On Windows the rename fails while a program that does not share
     the entry for deletion holds it open, which the cache's own reads and
     marks do not; that entry is complete, so it stays. *)
  let write path ~key entry =
    let dir = Filename.dirname path in
    mkdir_p dir;
    if linked dir then raise (Sys_error (dir ^ ": a link, not a directory"));
    let tmp, oc =
      Filename.open_temp_file ~mode:[ Open_binary ] ~perms:0o600 ~temp_dir:dir
        (digest key ^ ".")
        ".tmp"
    in
    match
      output_string oc entry;
      close_out oc
    with
    | exception e ->
        close_out_noerr oc;
        (try Sys.remove tmp with Sys_error _ -> ());
        raise e
    | () -> (
        try rename tmp path
        with Unix.Unix_error (e, _, _) ->
          if Sys.file_exists path then remove tmp else raise (sys_error path e))

  let put ~table key value =
    let limit = Setting.value Setting.cachesize in
    if limit < 0 then
      invalid_arg
        (Printf.sprintf "Diskcache.put: cachesize %d, expected 0 or more" limit);
    if enabled () then begin
      let found = generation () and name = table_name table in
      let generation = Option.value found ~default:"" in
      let entry = encode (stored (place name generation) key) value in
      let bytes = String.length entry in
      if limit = 0 || held bytes <= limit then begin
        if Option.is_none found then
          raise (Sys_error (generations_dir ^ ": unreadable"));
        make_room limit bytes;
        write (entry_path name generation key) ~key entry
      end
    end

  (* Names of new generations, unique across the processes of every machine
     sharing [cachedb]: the host, the process, a count and the time. *)
  let names = Atomic.make 0

  let fresh_name () =
    let host = try Unix.gethostname () with Unix.Unix_error _ -> "" in
    digest
      (Printf.sprintf "%s %d %d %.6f" host (Unix.getpid ())
         (Atomic.fetch_and_add names 1)
         (Unix.gettimeofday ()))

  (* [renew ()] makes a generation newer than every other, created exclusively,
     then removes the older ones, which no call finds the newest any more. A
     newer one than its own, another clear's, was made after this clear listed
     its files, so this clear counts as at that step, and its own generation
     stays, below the newest, for a later clear to remove. *)
  let renew () =
    let path name = Filename.concat generations_dir name in
    let remove name = try Sys.remove (path name) with Sys_error _ -> () in
    (try Unix.mkdir generations_dir 0o755 with Unix.Unix_error _ -> ());
    match generations () with
    | None -> ()
    | Some names -> (
        let count =
          match newest names with
          | "" -> 0
          | name -> int_of_string (String.sub name 0 count_digits)
        in
        let name = Printf.sprintf "%016d.%s" (count + 1) (fresh_name ()) in
        match
          Unix.openfile (path name) [ O_WRONLY; O_CREAT; O_EXCL; O_CLOEXEC ]
            0o644
        with
        | exception Unix.Unix_error _ -> ()
        | fd -> (
            Unix.close fd;
            match generations () with
            | Some names when newest names = name ->
                List.iter (fun old -> if old < name then remove old) names
            | _ -> ()))

  (* Only files named like entries are removed, so a [CACHEDB] pointing at a
     directory holding other files keeps them. A write in progress is kept
     unless stale: its put renames it into a generation no later call reads.
     The tables' directories are kept: a put that has made its table's then
     writes into it, and would fail if a clear removed it in between. What
     cannot be removed stays, as in a trim: a file another program has open on
     Windows. A clear that cannot make a generation removes the entries one by
     one, ordered against no call. A clear that lists no entry counts as at its
     listing, and makes no generation, so that it makes no file where there was
     none. *)
  let clear () =
    let stale = Unix.gettimeofday () -. stale_write in
    let listed = files () in
    if List.exists (fun (name, _, _, _) -> is_whole_entry name) listed then
      renew ();
    List.iter
      (fun (name, path, _, time) ->
        if is_whole_entry name || time < stale then ignore (discard path))
      listed;
    ignore (discard size_file)
end

(* Memos *)

module Memo = struct
  (* An entry's lock is held while its value is made, so that a domain that
     asks for it meanwhile waits; [value] is read without the lock by
     [try_get]. *)
  type 'a entry = { lock : Mutex.t; value : 'a option Atomic.t }
  type ('k, 'a) t = { lock : Mutex.t; entries : ('k, 'a entry) Hashtbl.t }

  let create () = { lock = Mutex.create (); entries = Hashtbl.create 64 }

  let entry (t : _ t) key =
    Mutex.protect t.lock (fun () ->
        match Hashtbl.find_opt t.entries key with
        | Some e -> e
        | None ->
            let e = { lock = Mutex.create (); value = Atomic.make None } in
            Hashtbl.replace t.entries key e;
            e)

  let made (e : 'a entry) make =
    match Atomic.get e.value with
    | Some v -> v
    | None ->
        let v = make () in
        Atomic.set e.value (Some v);
        v

  let get t key make =
    let e = entry t key in
    Mutex.protect e.lock (fun () -> made e make)

  let try_get t key make =
    let e = entry t key in
    match Atomic.get e.value with
    | Some v -> Some v
    | None ->
        if not (Mutex.try_lock e.lock) then None
        else Fun.protect ~finally:(fun () -> Mutex.unlock e.lock) (fun () ->
            Some (made e make))
end

(* Programs *)

let with_temp_file contents f =
  let path = Filename.temp_file "tolk" "" in
  Fun.protect
    ~finally:(fun () -> Sys.remove path)
    (fun () ->
      Out_channel.with_open_bin path (fun oc -> output_string oc contents);
      f path)

let read_file path = In_channel.with_open_bin path In_channel.input_all

external spawn : string -> string array -> Unix.file_descr array -> int
  = "tolk_spawn"

(* [Unix.create_process], whose child takes its thread's mask, except that
   outside Windows the child starts with no signal blocked ([tolk_spawn]): on a
   domain Worker spawns, which blocks every signal, a Clang would outlive a
   Ctrl-C. *)
let create_process prog argv input output errors =
  if Sys.win32 then Unix.create_process prog argv input output errors
  else spawn prog argv [| input; output; errors |]

(* The calling thread's signals, blocked but a fault's and restored, by the
   stubs Worker spawns its domains with. *)
external block : unit -> (int64[@unboxed])
  = "tolk_worker_block_byte" "tolk_worker_block"
[@@noalloc]

external restore : (int64[@unboxed]) -> unit
  = "tolk_worker_restore_byte" "tolk_worker_restore"

external reraise : exn -> 'a = "%reraise"

(* The program [pid] waited for. Signals stay blocked but in the wait, where
   the thread has the caller's mask [outer]: a handler then runs only while
   the program runs, and its exception abandons the program, which is killed
   and reaped, signals blocked, before the exception goes on, so that it
   writes nothing after the caller has moved on and holds none of the
   caller's descriptors. Once the wait returns, [reaped] is set and signals
   blocked before any poll point: a pid reaped is never signalled, though
   Windows, which has no masks, can still run a handler there. *)
let await outer pid =
  let reaped = ref false in
  let rec wait () =
    match Unix.waitpid [] pid with
    | _, status ->
        reaped := true;
        ignore (block ());
        Some status
    | exception Unix.Unix_error (EINTR, _, _) -> wait ()
    | exception Unix.Unix_error (ECHILD, _, _) ->
        reaped := true;
        ignore (block ());
        None
  in
  let rec reap () =
    match Unix.waitpid [] pid with
    | _ -> ()
    | exception Unix.Unix_error (EINTR, _, _) -> reap ()
    | exception Unix.Unix_error _ -> ()
  in
  match
    restore outer;
    wait ()
  with
  | status ->
      restore outer;
      status
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      ignore (block ());
      if not !reaped then begin
        (try Unix.kill pid Sys.sigkill with Unix.Unix_error _ -> ());
        reap ()
      end;
      restore outer;
      Printexc.raise_with_backtrace e bt

(* The program runs as a process of this one, with no shell between, waited for
   with the runtime released: [Sys.command] goes through the C library's
   [system], which macOS runs one at a time, so domains would wait for each
   other, and its shell reads the command its own way, as Windows' cmd.exe runs
   its built-in [echo] with the quotes around each argument.

   Windows hands a new process every inheritable handle of its parent, and
   [Unix.create_process] makes the child's three inheritable while it starts it:
   a process another domain starts meanwhile holds them until it ends. The files
   are opened shared for deletion, so that they are removed whoever holds
   them. *)
let run_program ?stdin ~stdout ~stderr prog args =
  let opened = ref [] in
  let open_file path flags =
    let fd = Unix.openfile path (O_CLOEXEC :: O_SHARE_DELETE :: flags) 0 in
    opened := fd :: !opened;
    fd
  in
  let start () =
    Fun.protect ~finally:(fun () -> List.iter Unix.close !opened) @@ fun () ->
    let input =
      match stdin with
      | Some path -> open_file path [ O_RDONLY ]
      | None -> Unix.stdin
    in
    let output = open_file stdout [ O_WRONLY; O_TRUNC ] in
    let errors =
      if String.equal stderr stdout then output
      else open_file stderr [ O_WRONLY; O_TRUNC ]
    in
    let argv = Array.of_list (prog :: args) in
    match create_process prog argv input output errors with
    | pid -> Ok pid
    | exception Unix.Unix_error (e, _, _) ->
        Error (prog ^ ": " ^ Unix.error_message e)
  in
  let outer = block () in
  match start () with
  | Ok pid -> Ok (await outer pid)
  | Error _ as e ->
      restore outer;
      e
  | exception e ->
      restore outer;
      reraise e

let system ?input prog args =
  let start = Unix.gettimeofday () in
  let status, output =
    with_temp_file "" @@ fun out ->
    let run stdin = run_program ?stdin ~stdout:out ~stderr:out prog args in
    let status =
      match input with
      | None -> run None
      | Some input -> with_temp_file input (fun path -> run (Some path))
    in
    (status, strip (read_file out))
  in
  let command () = String.concat " " (prog :: args) in
  let fail why = failwith (Printf.sprintf "system: '%s' %s" (command ()) why) in
  (match status with
  | Ok (Some (WEXITED 0)) -> ()
  | Ok (Some (WEXITED n)) ->
      fail (Printf.sprintf "failed with exit code %d\n%s" n output)
  | Ok (Some (WSIGNALED n | WSTOPPED n)) ->
      fail (Printf.sprintf "ended by signal %d\n%s" n output)
  | Ok None -> fail ("ended, its status lost\n" ^ output)
  | Error why -> fail ("did not run: " ^ why));
  if Setting.value Setting.debug >= 1 then
    Printf.printf "system: '%s' returned %d bytes in %.2f ms\n%!" (command ())
      (String.length output)
      ((Unix.gettimeofday () -. start) *. 1e3);
  output

let cpu_objdump lib =
  with_temp_file lib (fun path ->
      print_endline (system "objdump" [ "-d"; path ]))

let which program =
  let executable p =
    Sys.file_exists p
    && (not (Sys.is_directory p))
    &&
      try
        Unix.access p [ X_OK ];
        true
      with Unix.Unix_error _ -> false
  in
  if Filename.is_implicit program then
    let path = Option.value (Setting.getenv "PATH") ~default:"" in
    String.split_on_char (if Sys.win32 then ';' else ':') path
    |> List.exists (fun dir -> executable (Filename.concat dir program))
  else executable program

let find_llvm_objdump () =
  if Host_config.system = "macosx" then
    "/opt/homebrew/opt/llvm/bin/llvm-objdump"
  else
    match
      List.find_opt which
        [
          "/opt/rocm/llvm/bin/llvm-objdump";
          "llvm-objdump-21";
          "llvm-objdump-20";
          "llvm-objdump";
        ]
    with
    | Some p -> p
    | None -> failwith "llvm-objdump not found"

let amdgpu_disassemble lib =
  let contains line pad =
    let n = String.length pad in
    let rec at i =
      i + n <= String.length line && (String.sub line i n = pad || at (i + 1))
    in
    at 0
  in
  let is_padding line = contains line "s_nop 0" || contains line "s_code_end" in
  let rec drop_padding = function
    | l :: rest when is_padding l -> drop_padding rest
    | asm -> asm
  in
  String.split_on_char '\n'
    (system ~input:lib (find_llvm_objdump ()) [ "-d"; "-" ])
  |> List.rev |> drop_padding |> List.rev |> String.concat "\n" |> print_endline
