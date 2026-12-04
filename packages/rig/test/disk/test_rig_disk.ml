(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Files on the disk, written under this test's directory in _build and removed
   as the tests end. The suite runs itself as a child process where a test needs
   a process of its own: one with a low limit of open files, or one that counts
   the descriptors it inherited. *)

open Windtrap
module B = Rig.Buffer
module Sub = Rig.Submission
module Support = Rig_disk_support

let strf = Printf.sprintf
let disk = Rig_disk.device
let host = Rig.host

(* The disk keeps at most this many descriptors open while no copy uses them. *)
let max_descriptors = 64

(* The bytes of one of the segments a long read is cut into, whose edges large
   copies cross. *)
let segment = 2 lsl 20

let contains s sub =
  let n = String.length s and k = String.length sub in
  let rec from i = i + k <= n && (String.sub s i k = sub || from (i + 1)) in
  from 0

(* [once f] is a function that answers [f ()], made by its first call from any
   domain. [Lazy] would raise when two domains force it at once. *)
let once f =
  let made = ref None and lock = Mutex.create () in
  fun () ->
    Mutex.protect lock @@ fun () ->
    match !made with
    | Some v -> v
    | None ->
        let v = f () in
        made := Some v;
        v

(* Bytes *)

(* Bytes print by their length, start and digest past a line. *)
let octets =
  let pp ppf s =
    let n = String.length s in
    if n <= 48 then Format.fprintf ppf "%S" s
    else
      Format.fprintf ppf "%d bytes from %S, md5 %s" n (String.sub s 0 32)
        (Digest.to_hex (Digest.string s))
  in
  Testable.make ~pp ~equal:String.equal

(* [same expected got] fails at the first byte where [got] differs from
   [expected], showing 16 bytes of each from there. *)
let same ?msg expected got =
  let n = Int.min (String.length expected) (String.length got) in
  let rec first i =
    if i < n && expected.[i] = got.[i] then first (i + 1) else i
  in
  let i = first 0 in
  if i < n || String.length expected <> String.length got then
    let from s = String.sub s i (Int.min 16 (String.length s - i)) in
    failf "%sbyte %d of %d bytes (%d got) differs: expected %S, got %S"
      (Option.fold ~none:"" ~some:(fun m -> m ^ ": ") msg)
      i (String.length expected) (String.length got) (from expected) (from got)

(* [pattern seed n] is [n] capital letters that differ from one seed to the next
   and repeat at no power of two. Writes are lower case letters, and a file that
   replaced another holds '#'. *)
let pattern seed n =
  String.init n (fun i -> Char.chr (65 + ((i + (i / 251) + (seed * 7)) mod 26)))

let zeros n = String.make n '\000'

(* [host_of_string ~first s] is a host buffer holding [s], [first] bytes into
   its memory. *)
let host_of_string ?(first = 0) s =
  let n = String.length s in
  let b = B.view (B.create host (first + n)) ~first ~length:n in
  B.write b Bigarray.char (fun a ->
      String.iteri (fun i c -> Bigarray.Array1.unsafe_set a i c) s);
  b

let string_of_host b =
  B.read b Bigarray.char (fun a ->
      String.init (Bigarray.Array1.dim a) (Bigarray.Array1.unsafe_get a))

(* [read b] is [b]'s bytes, copied into host memory. *)
let read b =
  let h = B.create host (B.length b) in
  B.copy ~src:b ~dst:h;
  string_of_host h

let write b s = B.copy ~src:(host_of_string s) ~dst:b

(* A device whose memory is the host's, which maps any host memory. *)
let software = lazy (Result.get_ok (Rig.software "DISK-TEST"))

(* [borrowed d b] is the bytes of [d]'s borrow of [b], if [d] maps it, as the
   host reads them or [d]'s work copies them out. *)
let borrowed d b =
  let out p =
    let h = B.create host (B.length p) in
    let dst = Option.get (B.borrow d h) in
    let s = Sub.make d [| Sub.copy ~src:(Buffer p) ~dst:(Buffer dst) |] in
    Rig.Point.wait (Rig.submit s ~buffers:[||] ~args:[||]);
    string_of_host h
  in
  Option.map
    (fun p -> if Rig.equal d host then string_of_host p else out p)
    (B.borrow d b)

let poke b i c = B.write b Bigarray.char (fun a -> Bigarray.Array1.set a i c)

(* Files *)

(* This executable, and the directory it lies in, under _build: each process of
   the suite, its windtrap workers and its children, writes its files in a
   directory of its own there, whatever directory it runs from. *)
let exe =
  let e = Sys.executable_name in
  if Filename.is_relative e then Filename.concat (Sys.getcwd ()) e else e

let root = Filename.dirname exe
let dir = Filename.concat root (strf "files-%d" (Unix.getpid ()))

(* Whether the system gives the suite's files an identity, asked of a file made
   in their directory. Where it gives none, the disk keeps each file's
   descriptor until the file is collected, beyond its bound, and never reopens a
   file. *)
let identified =
  lazy
    (let path = Filename.concat dir "identity" in
     Out_channel.with_open_bin path ignore;
     Fun.protect
       ~finally:(fun () -> Sys.remove path)
       (fun () -> Support.identified path))

let names = Atomic.make 0

let clear dir =
  if Sys.file_exists dir then
    Array.iter (fun f -> Sys.remove (Filename.concat dir f)) (Sys.readdir dir)
  else Sys.mkdir dir 0o755

(* [gone n] is [true] if no process [n] runs, as signal 0 tells on POSIX
   systems; elsewhere every process runs. *)
let gone n =
  match Unix.kill n 0 with
  | () -> false
  | exception Unix.Unix_error (ESRCH, _, _) -> true
  | exception _ -> false

(* [sweep ()] removes the directory of each process of the suite that is gone,
   which a signal or windtrap's hard timeout ended before it removed it.
   Another process may sweep the same directory at once. *)
let sweep () =
  Array.iter
    (fun name ->
      match Scanf.sscanf_opt name "files-%d%!" Fun.id with
      | Some n when gone n -> (
          let d = Filename.concat root name in
          try
            Array.iter
              (fun f -> Sys.remove (Filename.concat d f))
              (Sys.readdir d);
            Sys.rmdir d
          with Sys_error _ -> ())
      | _ -> ())
    (Sys.readdir root)

(* [own_dir ()] sweeps, then makes this process's directory, which it removes
   as it ends. windtrap starts each worker by running this executable again,
   and the worker ends through the [at_exit] functions its start registered,
   never past [run]; a runner that forked its workers would share the
   directory, and these suites start none so. A fork is not the directory's
   owner, and a child that writes no file makes none, since a signal may end
   it. *)
let own_dir () =
  let owner = Unix.getpid () in
  sweep ();
  clear dir;
  at_exit (fun () ->
      if Unix.getpid () = owner then begin
        clear dir;
        Sys.rmdir dir
      end)

let new_path () =
  Filename.concat dir (strf "f%d" (Atomic.fetch_and_add names 1))

let contents path = In_channel.with_open_bin path In_channel.input_all
let remove path = try Sys.remove path with Sys_error _ -> ()
let removing paths f = Fun.protect ~finally:(fun () -> List.iter remove paths) f

(* The inodes of the files this suite made: on macOS, all /dev/fd tells of a
   descriptor's file ([open_on_made]). *)
let made = Hashtbl.create 1024
let made_lock = Mutex.create ()
let inode path = (Unix.stat path).st_ino

let register path =
  let ino = inode path in
  Mutex.protect made_lock (fun () -> Hashtbl.replace made ino ())

let make_file ?(path = new_path ()) s =
  Out_channel.with_open_bin path (fun oc -> output_string oc s);
  register path;
  path

let create_file path n =
  let f = require_ok ~pp:Format.pp_print_string (Rig_disk.create_file path n) in
  register path;
  f

let open_file path =
  require_ok ~pp:Format.pp_print_string (Rig_disk.of_file path)

let create path n = Rig_disk.buffer (create_file path n)
let of_file path = Rig_disk.buffer (open_file path)

(* [open_where ours] is the number of this process's descriptors whose /dev/fd
   entry [ours] holds. *)
let open_where ours =
  Array.fold_left
    (fun n fd -> if ours (Filename.concat "/dev/fd" fd) then n + 1 else n)
    0 (Sys.readdir "/dev/fd")

let on_inode ino entry =
  match Unix.stat entry with
  | { st_kind = S_REG; st_ino; _ } -> st_ino = ino
  | _ -> false
  | exception Unix.Unix_error _ -> false

(* [open_on_made ()] is the number of this process's descriptors open on files
   this suite made. Linux's /dev/fd entries are links to the files; macOS's
   answer only the file's inode, which APFS never gives another file, while ext4
   does at once. *)
let open_on_made () =
  let files = dir ^ Filename.dir_sep in
  open_where (fun entry ->
      match Unix.readlink entry with
      | target -> String.starts_with ~prefix:files target
      | exception Unix.Unix_error (EINVAL, _, _) -> (
          match Unix.stat entry with
          | { st_kind = S_REG; st_ino; _ } ->
              Mutex.protect made_lock (fun () -> Hashtbl.mem made st_ino)
          | _ -> false
          | exception Unix.Unix_error _ -> false)
      | exception Unix.Unix_error _ -> false)

(* [after_tick path] returns once a file written now gets a later change time
   than [path]'s: the clock of file times, coarse on Linux, has moved on. On
   Windows, [st_ctime] is the time a file was made, and its change time moves
   with its write time. *)
let after_tick path =
  let changed p =
    let st = Unix.stat p in
    if Sys.win32 then st.st_mtime else st.st_ctime
  in
  let t = changed path and probe = new_path () in
  let rec wait () =
    Out_channel.with_open_bin probe (fun oc -> output_char oc 'x');
    if changed probe <= t then begin
      Unix.sleepf 0.001;
      wait ()
    end
  in
  Fun.protect ~finally:(fun () -> remove probe) wait

let needs_dev_fd () =
  if Support.descriptors () = None then
    skip ~reason:"/dev/fd does not list this process's descriptors" ()

(* Other files, read after a file to make the disk use more descriptors than it
   keeps. They stay reachable, so none closes by collection. *)
let others_count = max_descriptors + 6

let others =
  once @@ fun () ->
  Array.init others_count (fun i ->
      let s = pattern i 1 in
      (of_file (make_file s), s))

(* [use_others k] reads the first [k] other files: the ones whose bytes
   differ. *)
let use_others k =
  let o = others () in
  List.filter
    (fun i ->
      let b, s = o.(i) in
      read b <> s)
    (List.init k Fun.id)

let use_all_others () =
  equal ~msg:"other files that read wrong" (list int) []
    (use_others others_count)

(* [replace path how] puts another file of the same size at [path], all '#':
   renamed over it, or made after its file was removed. Windows refuses to
   rename over a file a handle holds open: there the file is moved aside and
   removed first. *)
type how = Rename | Recreate

(* The ways [replace] replaces a file. *)
let hows = [ Rename; Recreate ]

let pp_how ppf h =
  Format.pp_print_string ppf
    (match h with Rename -> "rename" | Recreate -> "recreate")

let replace path how =
  let n = (Unix.stat path).st_size in
  match how with
  | Rename ->
      let next = make_file (String.make n '#') in
      if Sys.win32 then begin
        let aside = path ^ "-aside" in
        Sys.rename path aside;
        Sys.remove aside
      end;
      Sys.rename next path
  | Recreate ->
      Sys.remove path;
      ignore (make_file ~path (String.make n '#'))

let names_file = "Sys_error naming the file"

(* [naming path m] is what a [Sys_error m] from [path]'s buffer says. *)
let naming path m = if contains m path then names_file else "Sys_error: " ^ m

(* [child args] is the trimmed output of this suite run as [args]. *)
let child args =
  let ic = Unix.open_process_args_in exe (Array.of_list (exe :: args)) in
  let out = In_channel.input_all ic in
  match Unix.close_process_in ic with
  | WEXITED 0 -> String.trim out
  | _ -> failf "the child %s failed: %s" (String.concat " " args) out

(* [ended args] is the trimmed output of this suite run as [args], or the
   signal that ended it. *)
let ended args =
  let ic = Unix.open_process_args_in exe (Array.of_list (exe :: args)) in
  let out = In_channel.input_all ic in
  match Unix.close_process_in ic with
  | WEXITED 0 -> String.trim out
  | WSIGNALED n -> "killed by " ^ Sys.signal_to_string n
  | _ -> failf "the child %s failed: %s" (String.concat " " args) out

(* [os ()] is the operating system's name, as [uname -s] prints it. *)
let os () =
  let ic = Unix.open_process_args_in "uname" [| "uname"; "-s" |] in
  let name = input_line ic in
  ignore (Unix.close_process_in ic);
  name

(* Generators *)

let page_edges = [ 0; 1; 2; 4095; 4096; 4097; 16383; 16384; 16385 ]
let segment_edges = [ segment - 1; segment; segment + 1 ]
let ints = Gen.of_list ~pp:Format.pp_print_int

(* A size or an offset, at the edges of pages and of the disk's requests. *)
let extent =
  Gen.frequency
    [
      (4, ints (page_edges @ [ 65535; 65536; 65537 ]));
      (1, ints segment_edges);
      (3, Gen.int_range 0 70_000);
    ]

(* A length: no bytes, one byte, a request's bytes or more, or an extent. Each
   of the first three is drawn in about one case in five, so the 100 cases of a
   property cover each whatever its seed (a miss once in ten million seeds); an
   extent alone draws them one case in 24 or 12, which 100 cases miss about once
   in 70 seeds. *)
let lengths =
  Gen.frequency
    [
      (1, ints [ 0 ]);
      (1, ints [ 1 ]);
      (1, ints [ segment; segment + 1 ]);
      (3, extent);
    ]

(* [clamp size (a, l)] is the range of [l] bytes from byte [a] that fits a file
   of [size] bytes, [max_int] reaching its end. *)
let clamp size (a, l) =
  let at = min a size in
  (at, min l (size - at))

let small_extent =
  Gen.frequency [ (2, ints (page_edges @ [ max_int ])); (1, Gen.nat) ]

(* The disk *)

let device_facts () =
  equal
    (quad string string int (pair bool bool))
    ("DISK", "", max_int, (false, false))
    ( Rig.name disk,
      Rig.arch disk,
      Rig.budget disk,
      (Rig.computes disk, Rig.reaches disk host) )

(* A process of the suite killed while it holds files leaves its directory,
   which the next process's start removes. *)
let test_swept () =
  if Sys.win32 then skip ~reason:"no signal tells whether a process runs" ();
  let ((ic, _) as held) = Unix.open_process_args exe [| exe; "hold" |] in
  let pid = Unix.process_pid held in
  let left = Filename.concat root (strf "files-%d" pid) in
  equal text "holding" (input_line ic);
  Unix.kill pid Sys.sigkill;
  ignore (Unix.close_process held);
  equal bool ~msg:"left by the killed process" true (Sys.file_exists left);
  ignore (child [ "own-dir" ]);
  equal bool ~msg:"removed by the next start" false (Sys.file_exists left)

let the_disk =
  group "the disk"
    [
      test "a killed process's files are removed as another process starts"
        test_swept;
      test
        "DISK has no arch and a budget of max_int, and neither computes nor \
         reaches the host's memory"
        device_facts;
      test "Buffer.create on DISK is refused" (fun () ->
          raises_match (Exn.invalid_arg ~sub:"") (fun () -> B.create disk 16));
      test "a file's buffer is DISK's" (fun () ->
          let path = make_file "abc" in
          removing [ path ] @@ fun () ->
          equal bool true (Rig.equal disk (B.device (of_file path))));
    ]

(* Copies *)

type source = From_host of int | From_device | From_file

let pp_source ppf = function
  | From_host first -> Format.fprintf ppf "host+%d" first
  | From_device -> Format.pp_print_string ppf "device"
  | From_file -> Format.pp_print_string ppf "file"

let sources =
  Gen.of_list ~pp:pp_source
    [ From_host 0; From_host 1; From_host 7; From_device; From_file ]

(* A copy into the [len] bytes at [at] of a new file of [at + len + tail]. *)
let copy_in =
  Gen.(
    quad nat (pair extent lengths) (ints [ 0; 1; 3; 4096 ]) sources
    |> with_pp (fun ppf (seed, (at, len), tail, src) ->
        Format.fprintf ppf "seed %d, %d bytes at %d, %d after, from %a" seed len
          at tail pp_source src))

let test_copy_in (seed, (at, len), tail, src) =
  let bytes = pattern seed len in
  let path = new_path () and source = new_path () in
  removing [ path; source ] @@ fun () ->
  let file = create path (at + len + tail) in
  let src =
    match src with
    | From_host first -> host_of_string ~first bytes
    | From_device ->
        let d = B.create (Lazy.force software) len in
        write d bytes;
        d
    | From_file -> of_file (make_file ~path:source bytes)
  in
  let window = B.view file ~first:at ~length:len in
  B.copy ~src ~dst:window;
  cover "no bytes" (len = 0);
  cover "one byte" (len = 1);
  cover "across a page" ((at mod 4096) + len > 4096);
  cover "a request's bytes or more" (len >= segment);
  cover "to the file's end" (tail = 0 && len > 0);
  same ~msg:"the file" (zeros at ^ bytes ^ zeros tail) (contents path);
  same ~msg:"read back" bytes (read window);
  same ~msg:"opened again" bytes
    (read (B.view (of_file path) ~first:at ~length:len))

(* A file read by views of views, at any byte, from its end too. *)
let viewed_size = (2 * segment) + 16384 + 5

let viewed =
  lazy
    (let s = pattern 3 viewed_size in
     let path = make_file s in
     (path, s, of_file path))

(* [placed (from_end, (a, l))] is the range of [l] bytes from byte [a] of the
   file read by views, [a] counted from its end with [from_end]. *)
let placed (from_end, (a, l)) =
  let n = viewed_size in
  clamp n ((if from_end then n - min a n else a), l)

type into = To_host of int | To_device

let pp_into ppf = function
  | To_host first -> Format.fprintf ppf "host+%d" first
  | To_device -> Format.pp_print_string ppf "device"

(* The range copied, its first byte counted from the file's end or not, and the
   bytes before and after it in the view it is a view of. *)
let views =
  Gen.(
    quad bool (pair extent lengths)
      (pair (ints [ 0; 1; 4096 ]) (ints [ 0; 1; 4096 ]))
      (Gen.of_list ~pp:pp_into [ To_host 0; To_host 3; To_device ]))

let test_copy_out (from_end, range, (before, after), into) =
  let _, s, file = Lazy.force viewed in
  let n = viewed_size in
  let first, length = placed (from_end, range) in
  let outer = Int.max 0 (first - before) in
  let outer_end = Int.min n (first + length + after) in
  let v =
    B.view
      (B.view file ~first:outer ~length:(outer_end - outer))
      ~first:(first - outer) ~length
  in
  cover "no bytes" (length = 0);
  cover "the last byte" (first + length = n && length > 0);
  cover "across a request" (first / segment <> (first + length - 1) / segment);
  let got =
    match into with
    | To_host first ->
        let h = B.view (B.create host (first + length)) ~first ~length in
        B.copy ~src:v ~dst:h;
        string_of_host h
    | To_device ->
        let d = B.create (Lazy.force software) length in
        B.copy ~src:v ~dst:d;
        read d
  in
  same (String.sub s first length) got

let test_large_copy () =
  let n = (40 lsl 20) + 1 and at = 4097 in
  let bytes = pattern 5 n in
  let path = new_path () in
  removing [ path ] @@ fun () ->
  let file = create path (at + n + 3) in
  let window = B.view file ~first:at ~length:n in
  write window bytes;
  same ~msg:"the file" (zeros at ^ bytes ^ zeros 3) (contents path);
  same ~msg:"read back" bytes (read window)

let test_cold_read () =
  let s = pattern 6 ((3 * segment) + 5) in
  let path = make_file s in
  removing [ path ] @@ fun () ->
  match Support.drop_pages path with
  | -1 -> skip ~reason:"only Linux drops a file's pages without privileges" ()
  | 0 -> same s (read (of_file path))
  | code -> failf "drop_pages: errno %d" code

let test_copy_into_opened () =
  let path = make_file "x" and empty = make_file "" and made = new_path () in
  removing [ path; empty; made ] @@ fun () ->
  let dst = of_file path in
  equal ~msg:"opened, created" (pair bool bool) (true, false)
    (B.access dst = Rig.Read, B.access (create made 1) = Rig.Read);
  raises_match (Exn.invalid_arg ~sub:"Rig.Buffer.copy: ") (fun () ->
      B.copy ~src:(host_of_string "y") ~dst);
  raises_match ~msg:"an empty file" (Exn.invalid_arg ~sub:"Rig.Buffer.copy: ")
    (fun () -> B.copy ~src:(host_of_string "") ~dst:(of_file empty));
  equal octets ~msg:"the file" "x" (contents path)

(* A copy between a file and a borrow of its own pages is refused, both ways and
   from either borrow: a system write of a file from its own mapping can wait on
   itself in the kernel for good (macOS's APFS). *)
let test_copy_own_pages () =
  let s = pattern 3 8192 and path = new_path () in
  removing [ path ] @@ fun () ->
  let file = create path 8192 in
  write file s;
  let half b i = B.view b ~first:(i * 4096) ~length:4096 in
  List.iter
    (fun (on, d) ->
      let pages = require_some (B.borrow d file) in
      List.iter
        (fun (dir, src, dst) ->
          raises_match ~msg:(on ^ ", " ^ dir)
            (Exn.invalid_arg ~sub:"Rig.Buffer.copy: ")
            (fun () -> B.copy ~src ~dst))
        [
          ("into the file", half pages 0, half file 1);
          ("out of the file", half file 0, half pages 1);
        ])
    [ ("the host's", host); ("a device's", Lazy.force software) ];
  same ~msg:"the file" s (contents path)

(* 20,000 copies of 64 bytes into a file, each from a fresh host buffer that
   nothing else holds: a collection during a copy, such as one an allocation of
   the disk's own runs, must not free its source. *)
let test_source_held () =
  let k = 64 and count = 20_000 in
  let s = pattern 7 (k * count) in
  let path = new_path () in
  removing [ path ] @@ fun () ->
  let file = create path (k * count) in
  for i = 0 to count - 1 do
    B.copy
      ~src:(host_of_string (String.sub s (i * k) k))
      ~dst:(B.view file ~first:(i * k) ~length:k)
  done;
  same s (contents path)

(* Runs *)

(* Copies [boxes] of [src] into [dst] one after the other, as the host does. *)
let reference src dst boxes =
  let dst = Bytes.of_string dst in
  Array.iter
    (fun (x : B.box) ->
      for i = 0 to x.rows - 1 do
        Bytes.blit_string src
          (x.src_offset + (i * x.src_pitch))
          dst
          (x.dst_offset + (i * x.dst_pitch))
          x.width
      done)
    boxes;
  Bytes.to_string dst

(* [n] rows of up to [width] bytes at random places of a file of [size],
   laid out one after the other in a destination, in a shuffled order of
   the boxes, and the destination's length. *)
let scattered st ~size ~width n =
  let lens = Array.init n (fun _ -> 1 + Random.State.int st width) in
  let starts = Array.make n 0 in
  for i = 1 to n - 1 do
    starts.(i) <- starts.(i - 1) + lens.(i - 1)
  done;
  let boxes =
    Array.init n (fun i ->
        B.row
          ~src_offset:(Random.State.int st (size - lens.(i)))
          ~dst_offset:starts.(i) lens.(i))
  in
  for i = n - 1 downto 1 do
    let j = Random.State.int st (i + 1) in
    let x = boxes.(i) in
    boxes.(i) <- boxes.(j);
    boxes.(j) <- x
  done;
  (boxes, starts.(n - 1) + lens.(n - 1))

(* A copy of many runs from a file lands as one box after the other would:
   runs scattered over the file, more than the reads it keeps in flight, with
   a run longer than a segment and a box of rows among them, and runs whose
   bytes in memory overlap, where the later box's byte lands. *)
let test_runs () =
  let size = (3 * segment) + 12345 in
  let s = pattern 8 size in
  let path = make_file s in
  removing [ path ] @@ fun () ->
  let src = of_file path and st = Random.State.make [| 8 |] in
  let copied boxes n =
    let blank = String.make n '.' in
    let dst = host_of_string blank in
    ignore (B.submit_copy ~src ~dst boxes);
    same (reference s blank boxes) (string_of_host dst)
  in
  let apart, n = scattered st ~size ~width:5000 500 in
  let long = B.row ~src_offset:7 ~dst_offset:n ((2 * segment) + 3) in
  let rows =
    {
      B.src_offset = 1000;
      dst_offset = n + (2 * segment) + 3;
      width = 300;
      rows = 40;
      src_pitch = 70_001;
      dst_pitch = 300;
    }
  in
  copied (Array.append apart [| long; rows |]) (n + (2 * segment) + 12_003);
  let overlapping =
    Array.init 300 (fun i ->
        B.row ~src_offset:(i * 9973 mod (size - 600)) ~dst_offset:(i * 37) 600)
  in
  copied overlapping ((299 * 37) + 600);
  copied [||] 16;
  copied [| B.row 0; { (B.row 8) with rows = 0 } |] 16

(* A read of many runs that storage fails raises Sys_error naming the file once
   no read of the copy still writes memory, and begins none after the failure.
   The first run to begin fails, and each run begun before the failure waits for
   it, then 2 ms before it reads, so a read left running would land within the
   50 ms after the raise. The disk reads at most 128 runs at once, so at least
   400 - 128 runs are never begun. *)
let test_failed_runs () =
  if Sys.win32 then skip ~reason:"Windows reads one run after another" ();
  let n = 400 and w = 4096 and depth = 128 in
  let s = pattern 9 (n * w) in
  let path = make_file s in
  removing [ path ] @@ fun () ->
  let src = of_file path and dst = host_of_string (String.make (n * w) '.') in
  let boxes =
    Array.init n (fun i -> B.row ~src_offset:(i * w) ~dst_offset:(i * w) w)
  in
  Support.fault_reads ~wait:0.002;
  let raised =
    Fun.protect ~finally:Support.restore_reads (fun () ->
        match B.submit_copy ~src ~dst boxes with
        | _ -> None
        | exception Sys_error why -> Some why)
  in
  (match raised with
  | Some why ->
      equal ~msg:"names the file" bool true
        (String.starts_with ~prefix:path why)
  | None -> fail "the copy returned");
  let after = string_of_host dst in
  Unix.sleepf 0.05;
  same ~msg:"the destination 50 ms after the raise" after (string_of_host dst);
  let unread = String.make w '.' in
  let run i = String.sub after (i * w) w in
  at_least ~msg:"runs not begun once one failed" int ~than:(n - depth)
    (List.length (List.filter (fun i -> run i = unread) (List.init n Fun.id)))

(* The bytes this process read from storage, from Linux's /proc/self/io. *)
let storage_reads () =
  In_channel.with_open_bin "/proc/self/io" In_channel.input_all
  |> String.split_on_char '\n'
  |> List.find_map (fun l ->
      match String.split_on_char ' ' l with
      | [ "read_bytes:"; v ] -> Some (int_of_string v)
      | _ -> None)
  |> Option.get

(* A copy of scattered pages of a file that is not in memory reads from
   storage those pages and no others: 256 pages of 4 KiB, three or more
   apart, none the first. *)
let test_exact_pages () =
  if not (Sys.file_exists "/proc/self/io") then
    skip ~reason:"the system does not count a process's reads" ();
  let page = 4096 and pages = 4096 and n = 256 in
  let s = pattern 10 (page * pages) in
  let path = make_file s in
  removing [ path ] @@ fun () ->
  (match Support.drop_pages path with
  | 0 -> ()
  | -1 -> skip ~reason:"only Linux drops a file's pages without privileges" ()
  | code -> failf "drop_pages: errno %d" code);
  let st = Random.State.make [| 10 |] in
  let slots = Array.init ((pages - 1) / 3) (fun k -> 1 + (3 * k)) in
  for i = Array.length slots - 1 downto 1 do
    let j = Random.State.int st (i + 1) in
    let x = slots.(i) in
    slots.(i) <- slots.(j);
    slots.(j) <- x
  done;
  let boxes =
    Array.init n (fun j ->
        B.row ~src_offset:(slots.(j) * page) ~dst_offset:(j * page) page)
  in
  let src = of_file path and dst = B.create host (n * page) in
  let before = storage_reads () in
  ignore (B.submit_copy ~src ~dst boxes);
  let read = storage_reads () - before in
  same ~msg:"the pages" (reference s (String.make (n * page) '.') boxes)
    (string_of_host dst);
  if read = 0 then skip ~reason:"the file system reads nothing from storage" ();
  at_most ~msg:"bytes read from storage" int ~than:(n * page) read

(* The reads a copy of many runs keeps in flight, in a child of its own, as
   the host pool's blocking workers it makes: a read of 10 runs makes 9, one
   of 1,000 runs 127 in all, since the disk reads at most 128 at once with
   the calling thread among them (rig_disk.mli, "Copies"). *)
let test_depth () =
  if not (Sys.file_exists "/proc/self/status") then
    skip ~reason:"the system does not count a process's threads" ();
  let path = make_file (pattern 11 (1000 * 4096)) in
  removing [ path ] @@ fun () ->
  equal string "9 127" (child [ "depth"; path ])

let copies =
  group "copies"
    [
      prop
        "a copy into a file and back moves every byte, at any offset and \
         length, from the host, a device or another file"
        copy_in test_copy_in;
      prop
        "a copy from a view of a view of a file reads what the system's reads \
         read, into the host or a device"
        views test_copy_out;
      test "a copy of 40 MiB at an odd offset moves every byte, both ways"
        test_large_copy;
      test "a copy reads a file whose pages the system dropped" test_cold_read;
      test
        "a copy into a file writes its source's bytes, which nothing else holds"
        test_source_held;
      test
        "a file opened for reading admits only reads: a copy into it is \
         refused, empty or not"
        test_copy_into_opened;
      test "a copy between a file and a borrow of its own pages is refused"
        test_copy_own_pages;
      test
        "a copy of many runs lands as one box after the other would, with \
         long, many-row and overlapping boxes, and none"
        test_runs;
      test
        "a read of many runs that storage fails raises once none still \
         writes memory, beginning none after"
        test_failed_runs;
      test
        "a copy of scattered pages of a file not in memory reads those pages \
         from storage and no others"
        test_exact_pages;
      test
        "a copy of many runs reads up to 128 at once, making blocking workers \
         as it asks"
        test_depth;
    ]

(* Borrows *)

type kind = Opened | Created

let pp_kind ppf k =
  Format.pp_print_string ppf
    (match k with Opened -> "opened" | Created -> "created")

let kinds = Gen.of_list ~pp:pp_kind [ Opened; Created ]

(* The bytes of the file read by views, in a file [create_file] made. *)
let created_viewed =
  lazy
    (let _, s, _ = Lazy.force viewed in
     let path = new_path () in
     let b = create path viewed_size in
     write b s;
     b)

let test_borrow (kind, on_host, range) =
  let _, s, opened = Lazy.force viewed in
  let file =
    match kind with Opened -> opened | Created -> Lazy.force created_viewed
  in
  let first, length = placed range in
  let d = if on_host then host else Lazy.force software in
  cover "no bytes" (length = 0);
  cover "the last byte" (first + length = viewed_size && length > 0);
  equal (option octets)
    (Some (String.sub s first length))
    (borrowed d (B.view file ~first ~length))

let test_two_opens () =
  let s = pattern 2 100 in
  let path = make_file s in
  removing [ path ] @@ fun () ->
  let one = of_file path and two = of_file path in
  equal (pair bool bool) ~msg:"overlaps, whole and in part" (false, false)
    ( B.overlaps one two,
      B.overlaps
        (B.view one ~first:10 ~length:20)
        (B.view two ~first:0 ~length:50) )

let test_prefetch_unopened () =
  let s = pattern 5 (3 * 16384) in
  let path = make_file s in
  let file = of_file path in
  ignore (require_some (B.borrow host file));
  use_all_others ();
  Sys.remove path;
  let first = 16383 and length = 16386 in
  equal (option octets)
    (Some (String.sub s first length))
    (borrowed (Lazy.force software) (B.view file ~first ~length))

(* A borrow whose file cannot be reopened for the moment raises, and borrowing
   comes back once the path names the file again. *)
let test_borrow_retried () =
  let s = pattern 8 16384 in
  let path = make_file s in
  let aside = path ^ "-aside" in
  removing [ path; aside ] @@ fun () ->
  let file = of_file path in
  use_all_others ();
  Sys.rename path aside;
  if Lazy.force identified then
    raises_match (Exn.sys_error ~sub:path) (fun () -> B.borrow host file)
  else
    equal (option octets) ~msg:"through its descriptor" (Some s)
      (borrowed host file);
  Sys.rename aside path;
  equal (option octets) (Some s) (borrowed host file)

(* A file on a file system that maps no file, such as Linux's sysfs, borrows
   as none, and so does every later borrow of its allocation. *)
let unmapped = "/sys/devices/system/cpu/online"

let test_never_mapped () =
  if not (Sys.file_exists unmapped) then
    skip ~reason:"the machine has no sysfs" ();
  let file = of_file unmapped in
  is_none ~msg:"the first borrow" (B.borrow host file);
  is_none ~msg:"a later borrow" (B.borrow host file)

let test_empty_borrows () =
  let path = new_path () and empty = make_file "" in
  removing [ path; empty ] @@ fun () ->
  let created = create path 0 and opened = of_file empty in
  equal
    (pair (option octets) (option octets))
    (Some "", Some "")
    (borrowed host created, borrowed host opened)

let borrows =
  group "borrows"
    [
      prop
        "a borrow of a file's bytes, by the host or a device that maps host \
         memory, holds what a copy reads"
        Gen.(triple kinds bool (pair bool (pair extent lengths)))
        test_borrow;
      test "two opens of one file are two memories, which do not overlap"
        test_two_opens;
      test
        "a device borrows a file whose path names nothing any more, and its \
         bytes are the file's"
        test_prefetch_unopened;
      test
        "a borrow whose file cannot be reopened for the moment raises \
         Sys_error naming it, and a later borrow maps it"
        test_borrow_retried;
      test "a file of no bytes borrows as no bytes" test_empty_borrows;
      test "a file its file system cannot map borrows as none, for good"
        test_never_mapped;
    ]

(* Opening and creating *)

let test_length_at_open () =
  let path = make_file "0123456789" in
  removing [ path ] @@ fun () ->
  let file = of_file path in
  Out_channel.with_open_gen [ Open_append; Open_binary ] 0o644 path (fun oc ->
      output_string oc "abc");
  equal int 10 (B.length file)

(* [refused r path] checks that [r] is an error that starts with [path]. *)
let refused ?msg r path =
  let why =
    require_error ?msg
      ~pp:(fun ppf _ -> Format.pp_print_string ppf "a buffer")
      r
  in
  if not (String.starts_with ~prefix:path why) then
    failf "%S does not start with the path %S" why path

type unopenable = Missing | Directory | Fifo

let pp_unopenable ppf u =
  Format.pp_print_string ppf
    (match u with
    | Missing -> "a missing file"
    | Directory -> "a directory"
    | Fifo -> "a FIFO")

let test_of_file_refused u =
  let path =
    match u with
    | Missing -> new_path ()
    | Directory -> dir
    | Fifo ->
        if Sys.win32 then skip ~reason:"no FIFO" ();
        let p = new_path () in
        Unix.mkfifo p 0o600;
        p
  in
  removing (if u = Fifo then [ path ] else []) @@ fun () ->
  refused (Rig_disk.of_file path) path

let test_nul_path () =
  let path = Filename.concat dir "a\000b" in
  List.iter
    (fun (what, r) -> refused ~msg:what r path)
    [
      ("of_file", Rig_disk.of_file path);
      ("create_file", Rig_disk.create_file path 1);
    ]

type taken = File | Link_to_file | Dangling_link | A_directory | No_directory

let pp_taken ppf t =
  Format.pp_print_string ppf
    (match t with
    | File -> "a file"
    | Link_to_file -> "a link to a file"
    | Dangling_link -> "a link to nothing"
    | A_directory -> "a directory"
    | No_directory -> "a missing directory")

(* [test_create_refused t] makes [t] at a path, asks create_file to create
   there, and checks that nothing changed: the file's bytes, the link's target,
   the absence of a dangling link's target. *)
let test_create_refused t =
  let target = new_path () in
  let path =
    match t with
    | File -> make_file ~path:target "old"
    | Link_to_file ->
        ignore (make_file ~path:target "old");
        let p = new_path () in
        Unix.symlink (Filename.basename target) p;
        p
    | Dangling_link ->
        let p = new_path () in
        Unix.symlink (Filename.basename target) p;
        p
    | A_directory -> dir
    | No_directory -> Filename.concat (new_path ()) "f"
  in
  if Sys.win32 && (t = Link_to_file || t = Dangling_link) then
    skip ~reason:"no symbolic links" ();
  removing [ target; path ] @@ fun () ->
  refused (Rig_disk.create_file path 4) path;
  match t with
  | File | Link_to_file -> equal octets "old" (contents target)
  | Dangling_link ->
      equal bool ~msg:"the link's target exists" false (Sys.file_exists target)
  | A_directory -> equal bool ~msg:"a directory" true (Sys.is_directory path)
  | No_directory -> ()

let test_negative_size n =
  let path = new_path () in
  raises_match (Exn.invalid_arg ~sub:"Rig_disk.create_file: ") (fun () ->
      Rig_disk.create_file path n);
  equal bool ~msg:"a file at the path" false (Sys.file_exists path)

let test_umask mask =
  if Sys.win32 then skip ~reason:"no umask" ();
  let path = new_path () in
  removing [ path ] @@ fun () ->
  let old = Unix.umask mask in
  Fun.protect
    ~finally:(fun () -> ignore (Unix.umask old))
    (fun () -> ignore (create path 1));
  equal int (0o666 land lnot mask) ((Unix.stat path).st_perm land 0o777)

let test_create_empty () =
  let path = new_path () in
  removing [ path ] @@ fun () ->
  let file = create path 0 in
  equal (pair int string) (0, "") (B.length file, contents path)

(* What rig_disk.mli says each call answers under a limit of the process: the
   answer, whether the path names a file afterwards, where the mli says which,
   the descriptors the call left open, and the disk's loss. A system that
   sizes a file past the file size limit, as FreeBSD does, lets create_file
   make it ([sized]). *)
let limited =
  [
    ("create_file past the file size limit", "create-sized",
     "refused naming the path, removed, descriptors as before, not lost");
    ("a copy into a file past the file size limit", "copy-sized",
     "Sys_error naming the file, left, descriptors as before, not lost");
    ("of_file with no descriptor left", "open-no-fd",
     "refused naming the path, left, descriptors as before, not lost");
    ("create_file with no descriptor left", "create-no-fd",
     "refused naming the path, descriptors as before, not lost");
  ]

let sized = "opened, left, descriptors as before, not lost"

(* Whether the system sizes a file past the file size limit, in a child under
   the limit. *)
let sizes_past_limit = lazy (child [ "sizes-past-limit"; new_path () ] = "yes")

let test_limited (_, op, expected) =
  if Sys.win32 then skip ~reason:"no limits of a process" ();
  let expected =
    if op = "create-sized" && Lazy.force sizes_past_limit then sized
    else expected
  in
  let path = new_path () in
  removing [ path ] @@ fun () ->
  equal string expected (child [ "limited"; op; path ])

let opening =
  group "opening and creating"
    [
      test
        "an opened file's length is the file's size when opened, whatever it \
         grows to"
        test_length_at_open;
      cases
        "of_file refuses a path that names no regular file, naming it, without \
         waiting"
        ~id:(fun u -> Format.asprintf "%a" pp_unopenable u)
        [ Missing; Directory; Fifo ]
        test_of_file_refused;
      test "a path holding a NUL byte is refused, naming it" test_nul_path;
      cases
        "create_file refuses a path that names something or cannot hold a \
         file, naming it and changing nothing"
        ~id:(fun t -> Format.asprintf "%a" pp_taken t)
        [ File; Link_to_file; Dangling_link; A_directory; No_directory ]
        test_create_refused;
      cases "create_file refuses a negative size, creating nothing"
        ~id:string_of_int [ -1; min_int ] test_negative_size;
      cases "a created file's permissions are 0o666 less the umask"
        ~id:(strf "0o%03o") [ 0o022; 0o077; 0o002 ] test_umask;
      test "a created file of no bytes is an empty file at its path"
        test_create_empty;
      cases
        "a call refused under a limit of the process answers as rig_disk.mli \
         states, and closes what it opened"
        ~id:(fun (n, _, _) -> n)
        limited test_limited;
    ]

(* Descriptors *)

type op = Copy | Barrier

let pp_op ppf o =
  Format.pp_print_string ppf
    (match o with Copy -> "copy" | Barrier -> "barrier")

let replaced_case =
  Gen.(
    quad kinds
      (Gen.of_list ~pp:pp_how hows)
      (frequency
         [
           (2, ints [ 0; 1; 63; 64; 65; others_count ]);
           (1, int_range 0 others_count);
         ])
      (Gen.of_list ~pp:pp_op [ Copy; Barrier ]))

(* A file is used, then [k] other files, then something replaces its path, then
   the file is copied from or ordered. *)
let test_replaced (kind, how, k, op) =
  let s = pattern k 64 in
  let path = new_path () in
  removing [ path ] @@ fun () ->
  ignore (others ());
  let f =
    match kind with
    | Opened -> open_file (make_file ~path s)
    | Created ->
        let f = create_file path 64 in
        write (Rig_disk.buffer f) s;
        f
  in
  let file = Rig_disk.buffer f in
  equal octets ~msg:"before" s (read file);
  equal (list int) ~msg:"other files that read wrong" [] (use_others k);
  replace path how;
  cover "after more files than the disk keeps descriptors of"
    (k >= max_descriptors);
  cover "renamed over" (how = Rename);
  cover "recreated" (how = Recreate);
  match op with
  | Copy -> (
      match read file with
      | got -> equal octets ~msg:"its own bytes" s got
      | exception Sys_error m -> equal string names_file (naming path m))
  | Barrier -> (
      match Rig_disk.barrier f with
      | () -> ()
      | exception Sys_error m -> equal string names_file (naming path m))

let test_own_writes () =
  let path = new_path () in
  removing [ path ] @@ fun () ->
  let file = create path 8 in
  write file "abcdefgh";
  use_all_others ();
  write (B.view file ~first:2 ~length:3) "xyz";
  use_all_others ();
  equal octets ~msg:"read" "abxyzfgh" (read file);
  equal octets ~msg:"its path" "abxyzfgh" (contents path)

let test_borrow_writes () =
  let path = new_path () in
  removing [ path ] @@ fun () ->
  let f = create_file path 8 in
  let file = Rig_disk.buffer f in
  let pages = require_some (B.borrow host file) in
  after_tick path;
  poke pages 2 'x';
  use_all_others ();
  poke pages 3 'y';
  Rig_disk.barrier f;
  let expected = "\000\000xy\000\000\000\000" in
  equal octets ~msg:"read" expected (read file);
  equal octets ~msg:"its path" expected (contents path)

let test_mapped_barrier () =
  let path = new_path () in
  removing [ path ] @@ fun () ->
  let f = create_file path 8 in
  let file = Rig_disk.buffer f in
  write file "abcdefgh";
  ignore (require_some (B.borrow host file));
  Rig_disk.barrier f;
  use_all_others ();
  equal octets "abcdefgh" (read file)

(* 20 times: a file is read, other files close its descriptor, its file is
   removed and a file of the same size made at its path, and the file is read
   again. *)
let test_recreated () =
  let wrong =
    List.init 20 (fun i ->
        let s = pattern i 64 in
        let path = make_file s in
        removing [ path ] @@ fun () ->
        let file = of_file path in
        ignore (read file);
        use_all_others ();
        replace path Recreate;
        match read file with
        | got when got = s -> []
        | got -> [ strf "%d: %S" i got ]
        | exception Sys_error m when contains m path -> [])
  in
  equal (list string) [] (List.concat wrong)

(* Opens 150 files on the disk and prints, twice, a line of the descriptors open
   on them and the files that read wrong. A child of its own: a file system that
   gives no identity keeps all 150 open until their buffers are collected, which
   would leave the suite's later tests short of descriptors. *)
let bound_child () =
  own_dir ();
  let files =
    List.init 150 (fun i ->
        let s = pattern i (1 + i) in
        (of_file (make_file s), s))
  in
  let wrong () =
    List.concat
      (List.mapi (fun i (b, s) -> if read b = s then [] else [ i ]) files)
  in
  let line () =
    let w = wrong () in
    print_endline
      (String.concat " " (List.map string_of_int (open_on_made () :: w)))
  in
  line ();
  line ()

let test_bound () =
  needs_dev_fd ();
  let round l = List.map int_of_string (String.split_on_char ' ' l) in
  let rounds = List.map round (String.split_on_char '\n' (child [ "bound" ])) in
  equal int ~msg:"rounds" 2 (List.length rounds);
  List.iteri
    (fun i r ->
      let again = if i = 0 then "" else ", again" in
      equal (list int) ~msg:("files that read wrong" ^ again) [] (List.tl r);
      if Lazy.force identified then
        at_most int ~msg:("descriptors" ^ again) ~than:max_descriptors
          (List.hd r)
      else at_least int ~msg:("descriptors" ^ again) ~than:150 (List.hd r))
    rounds

let test_inherited () =
  needs_dev_fd ();
  let path = make_file "x" in
  removing [ path ] @@ fun () ->
  let file = of_file path in
  equal octets "x" (read file);
  let ino = inode path in
  at_least int ~msg:"descriptors here" ~than:1 (open_where (on_inode ino));
  equal string ~msg:"descriptors in a child" "0"
    (child [ "open-on"; string_of_int ino ]);
  ignore (Sys.opaque_identity file)

(* A forked child reads and writes files with the disk, its parent's opens and
   its own, with a read long enough to run on the host pool's blocking
   workers and a read of 128 runs at once, which the parent's reads of each
   made more workers than cores for before the fork. OCaml
   forks only a process that started no domain: a child process of the suite's
   own forks. *)
let test_forked () =
  if Sys.win32 then skip ~reason:"no fork" ();
  let s = pattern 4 ((2 * segment) + 7) in
  let path = make_file s and out = new_path () in
  removing [ path; out ] @@ fun () ->
  equal string "exited 0" (child [ "fork"; path; out ]);
  same ~msg:"the forked child's file" s (contents out)

(* Rounds of collection, enough for a chain of finalisers to run. *)
let rounds = 10

let test_collected () =
  needs_dev_fd ();
  let path = make_file "abc" in
  removing [ path ] @@ fun () ->
  let ino = (Unix.stat path).st_ino in
  let on_file () = open_where (on_inode ino) in
  let file = ref (Some (of_file path)) in
  equal ~msg:"its bytes" octets "abc" (read (Option.get !file));
  equal ~msg:"descriptors while it lives" int 1 (on_file ());
  file := None;
  for _ = 1 to rounds do
    Gc.full_major ()
  done;
  let other = make_file "d" in
  removing [ other ] @@ fun () ->
  equal ~msg:"another file's bytes" octets "d" (read (of_file other));
  equal ~msg:"descriptors once collected" int 0 (on_file ())

(* The minor words [f ()] allocates. *)
let minor_words f =
  let before = Gc.minor_words () in
  f ();
  int_of_float (Gc.minor_words () -. before)

(* The ways a program uses a file before it drops it. *)
let uses =
  [
    ("read", fun b -> ignore (read b));
    ("borrowed by the host", fun b -> ignore (require_some (B.borrow host b)));
  ]

(* The disk call that closes a collected file's descriptor allocates as much as
   one that closes none: a release adds no words to whatever call runs it. One
   uncounted release first grows the disk's queues. *)
let test_release_words (_, use) =
  needs_dev_fd ();
  let drain () = ignore (Sys.opaque_identity (B.create disk 0)) in
  let[@inline never] dropped path = use (of_file path) in
  let collect () =
    for _ = 1 to rounds do
      Gc.full_major ()
    done
  in
  let warm = make_file "abc" and path = make_file "abc" in
  removing [ warm; path ] @@ fun () ->
  dropped warm;
  collect ();
  drain ();
  let idle = minor_words drain in
  let ino = (Unix.stat path).st_ino in
  dropped path;
  collect ();
  equal ~msg:"descriptors before the call" int 1 (open_where (on_inode ino));
  let release = minor_words drain in
  equal ~msg:"descriptors after it" int 0 (open_where (on_inode ino));
  equal ~msg:"a release's words over an idle call's" int 0 (release - idle)

let test_too_many () =
  if Sys.win32 then skip ~reason:"no limit of open files" ();
  let ninth =
    if Lazy.force identified then "f8" else "refused for too many open files"
  in
  equal text ("ninth: " ^ ninth ^ "\nfirst: f0") (child [ "open-files" ])

let test_truncated kind =
  let s = pattern 2 10 in
  let path = new_path () in
  removing [ path ] @@ fun () ->
  let file =
    match kind with
    | Opened -> of_file (make_file ~path s)
    | Created ->
        let b = create path 10 in
        write b s;
        b
  in
  equal octets ~msg:"before" s (read file);
  (* Through a descriptor that shares the file: [Unix.truncate] opens it
     exclusively on Windows, which the disk's descriptor refuses. *)
  let fd = Unix.openfile path [ Unix.O_WRONLY ] 0 in
  Fun.protect ~finally:(fun () -> Unix.close fd) (fun () -> Unix.ftruncate fd 4);
  raises_match (Exn.sys_error ~sub:path) (fun () ->
      read (B.view file ~first:2 ~length:5));
  equal (option string) ~msg:"the disk lost" None (Rig.lost disk);
  let other = make_file "other" in
  removing [ other ] @@ fun () ->
  equal octets ~msg:"another file" "other" (read (of_file other))

(* A long read past the end of a file truncated since raises Sys_error naming
   it, wherever the cut falls among the segments that threads read at once:
   in a late one, or in the first. *)
let test_truncated_long () =
  let s = pattern 3 (16 * segment) in
  let path = make_file s in
  removing [ path ] @@ fun () ->
  let file = of_file path in
  List.iter
    (fun cut ->
      let fd = Unix.openfile path [ Unix.O_WRONLY ] 0 in
      Fun.protect
        ~finally:(fun () -> Unix.close fd)
        (fun () -> Unix.ftruncate fd cut);
      raises_match ~msg:(Printf.sprintf "cut at %d" cut)
        (Exn.sys_error ~sub:path) (fun () -> read file))
    [ (12 * segment) + 7; segment + 3 ];
  equal (option string) ~msg:"the disk lost" None (Rig.lost disk)

let kind_arg = function Opened -> "opened" | Created -> "created"

(* A copy from a host borrow of a file truncated since raises Sys_error naming
   the file: a child copies from a page that the truncation cut off. *)
let test_truncated_borrow kind =
  if Sys.win32 then skip ~reason:"no truncation of a mapped file" ();
  let path = new_path () in
  removing [ path ] @@ fun () ->
  equal string "Sys_error naming the file"
    (child [ "truncated-borrow"; "copy"; kind_arg kind; path ])

(* A read of a host borrow's page that a truncation cut off ends the process on
   Linux, and on macOS for a created file; on macOS's APFS and HFS+, an opened
   file's page keeps the bytes it held. *)
let test_truncated_pages kind =
  if Sys.win32 then skip ~reason:"no truncation of a mapped file" ();
  let expected =
    match (os (), kind) with
    | "Linux", _ | "Darwin", Created -> "killed by SIGBUS"
    | "Darwin", Opened when Lazy.force identified -> "read the bytes it held"
    | "Darwin", Opened ->
        skip
          ~reason:
            "a file system other than APFS and HFS+ leaves the read unspecified"
          ()
    | name, _ -> skip ~reason:(name ^ " leaves the read unspecified") ()
  in
  let path = new_path () in
  removing [ path ] @@ fun () ->
  equal string expected
    (ended [ "truncated-borrow"; "read"; kind_arg kind; path ])

let descriptors =
  group "descriptors"
    [
      prop
        "a file whose path names another file since reads its own bytes or \
         raises Sys_error naming it, as its barrier does"
        replaced_case test_replaced;
      test
        "a created file's own copies keep it its own, through closed \
         descriptors"
        test_own_writes;
      test
        "a created file's writes through its borrow keep it its own, through \
         closed descriptors"
        test_borrow_writes;
      test
        "a created file whose pages are borrowed keeps it its own across a \
         barrier, through closed descriptors"
        test_mapped_barrier;
      test
        "a file recreated at its path after its descriptor closed is never \
         read as the new file"
        test_recreated;
      test
        "the disk keeps at most 64 descriptors open, and each of 150 files \
         reads its own bytes"
        test_bound;
      test
        "a file's descriptor closes once its buffers are collected, by the \
         disk's next call"
        test_collected;
      cases
        "the disk call that closes a collected file's descriptor allocates no \
         more than one that closes none"
        ~id:(fun (how, _) -> how)
        uses test_release_words;
      test "a process the program starts inherits no descriptor of the disk"
        test_inherited;
      test
        "an open refused for too many files closes the disk's descriptors and \
         tries once more"
        test_too_many;
      test "a forked child reads and writes files with the disk" test_forked;
      cases
        "a copy past the end of a file truncated since raises Sys_error naming \
         it, and the disk goes on"
        ~id:(fun k -> Format.asprintf "%a" pp_kind k)
        [ Opened; Created ] test_truncated;
      test
        "a long copy past the end of a file truncated since raises Sys_error \
         naming it, the cut in any segment of the read"
        test_truncated_long;
      cases
        "a copy from a host borrow of a file truncated since raises Sys_error \
         naming it"
        ~id:(fun k -> Format.asprintf "%a" pp_kind k)
        [ Opened; Created ] test_truncated_borrow;
      cases
        "a read of a host borrow's page that a truncation cut off ends the \
         process or reads the bytes it held, as the system does"
        ~id:(fun k -> Format.asprintf "%a" pp_kind k)
        [ Opened; Created ] test_truncated_pages;
    ]

(* Barriers *)

(* A barrier first waits for the work that writes the file through a borrow:
   work of a Polled device, unrun, which the device's loss drops. The barrier
   raises that loss, and the disk is not lost. *)
let test_barrier_lost () =
  let path = new_path () in
  removing [ path ] @@ fun () ->
  let f = create_file path 64 in
  let d, p = Rig_support.Polled.open_ "DISK-TEST-LOST" in
  let on_d = require_some (B.borrow d (Rig_disk.buffer f)) in
  let s =
    Rig.Submission.make d [| Rig_support.touching [| Rig.Submission.write |] |]
  in
  let fill =
    {
      Rig.Submission.groups = (0, 0, 0);
      threads = (0, 0, 0);
      shared = 0;
      params = Bytes.empty;
    }
  in
  ignore (Rig.submit s ~buffers:[| on_d |] ~args:[| fill |]);
  Rig_support.Polled.fault p "the device fell off the bus";
  let lost = function Rig.Lost (d', _) -> Rig.equal d d' | _ -> false in
  raises_match ~msg:"an allocation" lost (fun () -> B.create d 8);
  raises_match ~msg:"the barrier" lost (fun () -> Rig_disk.barrier f);
  is_none ~msg:"the disk's loss" (Rig.lost disk)

(* A failing device

   An ext4 file system without a journal on a device-mapper device over a loop
   device, whose table can make one block fail every write: Linux's dm-error, as
   a drive that cannot write the block. Making one takes root and
   device-mapper's tools; a test skips without them. With no journal, a failed
   write of a file's bytes fails no write of the file system's own. *)

type failing = { name : string; loop : string; sectors : int; mount : string }

let failing_bytes = 64 lsl 20
let fs_block = 4096
let devices = Atomic.make 0

let sh fmt =
  Printf.ksprintf
    (fun c -> if Sys.command c <> 0 then failwith ("failed: " ^ c))
    fmt

let sh_out fmt =
  Printf.ksprintf
    (fun c ->
      let ic = Unix.open_process_in c in
      let s = In_channel.input_all ic in
      match Unix.close_process_in ic with
      | WEXITED 0 -> String.trim s
      | _ -> failwith ("failed: " ^ c))
    fmt

let tools = [ "dmsetup"; "losetup"; "mkfs.ext4"; "filefrag" ]

let can_fail () =
  Sys.file_exists "/dev/mapper/control"
  && Unix.geteuid () = 0
  && List.for_all
       (fun t -> Sys.command (strf "command -v %s > /dev/null" t) = 0)
       tools

(* [load d lines] gives [d] the table [lines], one target each, without flushing
   what the system holds in memory first. *)
let load d lines =
  let table = Filename.temp_file "rig-disk-table" "" in
  Fun.protect ~finally:(fun () -> Sys.remove table) @@ fun () ->
  Out_channel.with_open_text table (fun oc ->
      List.iter (fun l -> output_string oc (l ^ "\n")) lines);
  sh "dmsetup suspend --nolockfs --noflush %s" d.name;
  sh "dmsetup load %s %s" d.name (Filename.quote table);
  sh "dmsetup resume %s" d.name

(* [fail_block d path] makes [d] fail every write to the first block of the file
   at [path], which must have one. *)
let fail_block d path =
  let first_block =
    String.split_on_char '\n'
      (sh_out "filefrag -v -b%d %s" fs_block (Filename.quote path))
    |> List.find_map (fun line ->
        match List.filter (( <> ) "") (String.split_on_char ' ' line) with
        | "0:" :: _ :: _ :: physical :: _ ->
            int_of_string_opt (List.hd (String.split_on_char '.' physical))
        | _ -> None)
    |> Option.get
  in
  let at = first_block * (fs_block / 512) and n = fs_block / 512 in
  load d
    [
      strf "0 %d linear %s 0" at d.loop;
      strf "%d %d error" at n;
      strf "%d %d linear %s %d" (at + n) (d.sectors - at - n) d.loop (at + n);
    ]

let heal d = load d [ strf "0 %d linear %s 0" d.sectors d.loop ]

(* Unmounts [d]'s file system and mounts it again. The system writes back its
   dirty pages, then forgets its inodes, as it may forget an inode nothing holds
   when memory runs low. The unmount fails while a descriptor of one of its
   files is open. *)
let remount d =
  sh "umount %s" (Filename.quote d.mount);
  sh "mount -o errors=continue /dev/mapper/%s %s" d.name (Filename.quote d.mount)

(* [with_failing f] is [f d] for a new device [d] that fails no write yet, in a
   new directory of the system's temporary files. Every step of its teardown
   runs. An exception of [f] or of the setup raises after them; otherwise the
   first step to fail does. The teardown is lazy, since the disk may still hold
   descriptors of the device's files. *)
let with_failing f =
  if Sys.win32 || not (can_fail ()) then
    skip ~reason:"making a failing device takes root and device-mapper" ();
  let n = Atomic.fetch_and_add devices 1 in
  let name = strf "rig-disk-test-%d-%d" (Unix.getpid ()) n in
  let dir = Filename.concat (Filename.get_temp_dir_name ()) name in
  let image = Filename.concat dir "image" in
  let mount = Filename.concat dir "mount" in
  let undo = ref [] in
  let teardown () =
    let first = ref None in
    List.iter
      (fun g -> try g () with e -> if !first = None then first := Some e)
      !undo;
    Option.iter raise !first
  in
  let run () =
    Sys.mkdir dir 0o700;
    undo := (fun () -> Sys.rmdir dir) :: !undo;
    sh "truncate -s %d %s" failing_bytes (Filename.quote image);
    undo := (fun () -> Sys.remove image) :: !undo;
    let loop = sh_out "losetup -f --show %s" (Filename.quote image) in
    undo := (fun () -> sh "losetup -d %s" loop) :: !undo;
    let d = { name; loop; sectors = failing_bytes / 512; mount } in
    sh "dmsetup create %s --table '0 %d linear %s 0'" name d.sectors loop;
    undo := (fun () -> sh "dmsetup remove --deferred %s" name) :: !undo;
    sh "mkfs.ext4 -q -F -b %d -O ^has_journal /dev/mapper/%s" fs_block name;
    Sys.mkdir mount 0o755;
    undo := (fun () -> Sys.rmdir mount) :: !undo;
    sh "mount -o errors=continue /dev/mapper/%s %s" name (Filename.quote mount);
    undo := (fun () -> sh "umount -l %s" (Filename.quote mount)) :: !undo;
    f d
  in
  match run () with
  | r ->
      teardown ();
      r
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      (try teardown ()
       with t -> prerr_endline ("teardown: " ^ Printexc.to_string t));
      Printexc.raise_with_backtrace e bt

(* [failing_file d] is a file of 8 bytes on [d], written and ordered, whose
   block [d] then fails, and written again: the system holds the second write in
   memory only. *)
let failing_file d =
  let path = Filename.concat d.mount "failing" in
  let file =
    require_ok ~pp:Format.pp_print_string (Rig_disk.create_file path 8)
  in
  write (Rig_disk.buffer file) "abcdefgh";
  Rig_disk.barrier file;
  fail_block d path;
  write (Rig_disk.buffer file) "ABCDEFGH";
  (path, file)

let barrier_fails ~msg path file =
  raises_match ~msg (Exn.sys_error ~sub:path) (fun () -> Rig_disk.barrier file)

(* The device fails a barrier's write. The barriers after it raise too, once the
   device is healed and through a reopened descriptor, while another file's
   return. *)
let test_failed_barrier () =
  with_failing @@ fun d ->
  let path, file = failing_file d in
  let fine =
    require_ok ~pp:Format.pp_print_string
      (Rig_disk.create_file (Filename.concat d.mount "fine") 8)
  in
  write (Rig_disk.buffer fine) "abcdefgh";
  barrier_fails ~msg:"the failed barrier" path file;
  heal d;
  barrier_fails ~msg:"the next barrier" path file;
  use_all_others ();
  barrier_fails ~msg:"a barrier after its descriptor closed" path file;
  Rig_disk.barrier fine

(* The disk closes a written file's descriptor to open others while the device
   fails the file's block. The system then fails the write and forgets the
   failure with the file's inode at a remount, and the device is healed. The
   file's next barrier raises. *)
let test_failed_close () =
  with_failing @@ fun d ->
  let path, file = failing_file d in
  use_all_others ();
  remount d;
  heal d;
  barrier_fails ~msg:"the barrier after the close" path file

let barriers =
  group "barriers"
    [
      test "barrier returns on a file opened for reading" (fun () ->
          let path = make_file "abc" in
          removing [ path ] @@ fun () -> Rig_disk.barrier (open_file path));
      test "barrier raises the loss of a device whose work writes the file"
        test_barrier_lost;
      test "every barrier on a file raises once one failed to write its bytes"
        test_failed_barrier;
      test
        "a barrier raises a failure to write the file met as its descriptor \
         closed"
        test_failed_close;
      cases "barrier returns on a file a lost device borrowed and never wrote"
        ~id:(Printf.sprintf "%d bytes") [ 0; 64 ] (fun n ->
          let path = new_path () in
          removing [ path ] @@ fun () ->
          let f = create_file path n in
          let d = Result.get_ok (Rig.software "DISK-TEST-CLOSED") in
          ignore (require_some (B.borrow d (Rig_disk.buffer f)));
          Rig.close d;
          Rig_disk.barrier f);
      test "barrier orders a created file through a borrow of it" (fun () ->
          let path = new_path () in
          removing [ path ] @@ fun () ->
          let f = create_file path 4 in
          let on_device =
            require_some
              (B.borrow (Lazy.force software) (Rig_disk.buffer f))
          in
          write on_device "wxyz";
          Rig_disk.barrier f;
          equal octets "wxyz" (contents path));
    ]

(* Replacing a file *)

(* [put s fd] writes [s] to [fd]. *)
let put s fd = ignore (Unix.write_substring fd s 0 (String.length s))

(* The names in [path]'s directory that are [path]'s or begin with its name and
   a dot, as a replace's new file does. *)
let beside path =
  let base = Filename.basename path in
  Sys.readdir (Filename.dirname path)
  |> Array.to_list
  |> List.filter (fun n ->
      n = base || String.starts_with ~prefix:(base ^ ".") n)
  |> List.sort compare

let kept_file path =
  match List.filter (( <> ) (Filename.basename path)) (beside path) with
  | [ name ] -> Filename.concat (Filename.dirname path) name
  | names -> failf "beside the path: [%s]" (String.concat "; " names)

(* What a path names before a replace: nothing, a file, or a link to a file. *)
type target = Absent | A_file | A_link

let pp_target ppf t =
  Format.pp_print_string ppf
    (match t with
    | Absent -> "absent"
    | A_file -> "a file"
    | A_link -> "a link")

let targets =
  Gen.of_list ~pp:pp_target
    (if Sys.win32 then [ Absent; A_file ] else [ Absent; A_file; A_link ])

(* Makes [path] name [t], holding "old"; a link's target is returned. *)
let set_up path = function
  | Absent -> None
  | A_file ->
      ignore (make_file ~path "old");
      None
  | A_link ->
      let target = make_file "old" in
      Unix.symlink target path;
      Some target

(* Sizes about the old file's 3 bytes: a write into the old file would leave its
   tail past a shorter one. *)
let replace_sizes = ints [ 0; 2; 3; 4 ]

let test_replaced (t, n, seed) =
  let path = new_path () in
  let target = set_up path t in
  removing (path :: Option.to_list target) @@ fun () ->
  let s = pattern seed n in
  let got =
    Rig_disk.replace path (fun fd ->
        put s fd;
        String.length s)
  in
  equal ~msg:"f's result" int n got;
  same ~msg:"the path's bytes" s (contents path);
  equal ~msg:"beside the path" (list string)
    [ Filename.basename path ]
    (beside path);
  equal ~msg:"a regular file at the path" bool true
    ((Unix.lstat path).st_kind = S_REG);
  Option.iter
    (fun target ->
      equal ~msg:"the link's target" string "old" (contents target))
    target

exception Raised

let test_raised t =
  let path = new_path () in
  ignore (set_up path t);
  removing [ path ] @@ fun () ->
  let before = beside path in
  (match
     Rig_disk.replace path (fun fd ->
         put "new" fd;
         raise Raised)
   with
  | () -> fail "the replace returned"
  | exception e -> equal ~msg:"the exception" bool true (e == Raised));
  equal ~msg:"beside the path" (list string) before (beside path);
  if t = A_file then equal ~msg:"the path's bytes" string "old" (contents path)

(* A directory at the path, holding a file, which no rename of a file
   replaces. *)
let test_refused () =
  let path = new_path () in
  let occupant = Filename.concat path "occupant" in
  Sys.mkdir path 0o755;
  ignore (make_file ~path:occupant "");
  Fun.protect ~finally:(fun () ->
      remove occupant;
      Sys.rmdir path)
  @@ fun () ->
  let file =
    match Rig_disk.replace path (put "new") with
    | () -> fail "the rename over a directory was not refused"
    | exception Unix.Unix_error (_, "rename", file) -> file
  in
  removing [ file ] @@ fun () ->
  equal ~msg:"the file kept" string (kept_file path) file;
  equal ~msg:"its bytes" string "new" (contents file);
  equal ~msg:"the path" bool true (Sys.is_directory path)

(* A directory that cannot be opened for reading cannot be synced: the replace
   leaves its rename to the file system. *)
let test_unreadable_dir () =
  if Sys.win32 then skip ~reason:"Windows syncs no directory" ();
  if Unix.geteuid () = 0 then skip ~reason:"root opens any directory" ();
  let sub = new_path () in
  let path = Filename.concat sub "x" in
  Sys.mkdir sub 0o700;
  Fun.protect ~finally:(fun () ->
      Unix.chmod sub 0o700;
      remove path;
      Sys.rmdir sub)
  @@ fun () ->
  Unix.chmod sub 0o300;
  Rig_disk.replace path (put "new");
  Unix.chmod sub 0o700;
  equal string "new" (contents path)

let test_missing_dir () =
  let sub = new_path () in
  let path = Filename.concat sub "x" in
  raises_match
    (function Unix.Unix_error (ENOENT, "open", _) -> true | _ -> false)
    (fun () -> Rig_disk.replace path (put "new"));
  equal ~msg:"the directory" bool false (Sys.file_exists sub)

let test_perm (perm, mask) =
  if Sys.win32 then skip ~reason:"no umask" ();
  let path = make_file "old" in
  removing [ path ] @@ fun () ->
  Unix.chmod path 0o600;
  let expected = Option.value perm ~default:0o666 land lnot mask in
  let old = Unix.umask mask in
  let during =
    Fun.protect
      ~finally:(fun () -> ignore (Unix.umask old))
      (fun () ->
        Rig_disk.replace ?perm path (fun fd ->
            put "new" fd;
            (Unix.fstat fd).st_perm land 0o777))
  in
  equal ~msg:"while f writes" int expected during;
  equal ~msg:"at the path" int expected ((Unix.stat path).st_perm land 0o777)

let test_readers_keep () =
  let path = make_file "old" in
  removing [ path ] @@ fun () ->
  let before = of_file path in
  Rig_disk.replace path (put "new!");
  equal ~msg:"a buffer opened before" string "old" (read before);
  equal ~msg:"a buffer opened after" string "new!" (read (of_file path))

(* A process killed inside [f] after [k] bytes leaves the path's old file, and
   the one name beside it is the new file. *)
let test_killed k =
  if Sys.win32 then skip ~reason:"Windows has no fork" ();
  Rig_support.needs_fork ();
  let path = make_file "old" in
  removing [ path ] @@ fun () ->
  let s = pattern 3 k in
  (match Unix.fork () with
  | 0 ->
      (try
         Rig_disk.replace path (fun fd ->
             put s fd;
             Unix.kill (Unix.getpid ()) Sys.sigkill)
       with _ -> ());
      Unix._exit 3
  | pid -> (
      match snd (Unix.waitpid [] pid) with
      | WSIGNALED n when n = Sys.sigkill -> ()
      | _ -> fail "the child was not killed"));
  let file = kept_file path in
  removing [ file ] @@ fun () ->
  equal ~msg:"the path's bytes" string "old" (contents path);
  same ~msg:"the new file's bytes" s (contents file)

(* Replaces of one path from two domains: each read finds one replace's whole
   bytes. A read shares deletion: on Windows, an open that does not fails as a
   rename ends, and refuses a rename while it holds the old file. *)
type shared = { mutable bytes : string option }

let shared_contents path =
  let fd = Unix.openfile path [ O_RDONLY; O_SHARE_DELETE; O_CLOEXEC ] 0 in
  let ic = Unix.in_channel_of_descr fd in
  Fun.protect ~finally:(fun () -> close_in ic) @@ fun () ->
  In_channel.input_all ic

let shared_path = abstract "p" ~release:(fun p -> remove p)
let shared_sizes = ints [ 0; 1; 4096; 70_000 ]
let shared_letters = Gen.char_range 'a' 'z'

let replace_commands =
  [
    command "a path"
      (Gen.unit @-> makes shared_path)
      (fun () -> { bytes = None })
      (fun () -> new_path ());
    command "replace"
      (shared_path ^-> shared_sizes @-> shared_letters @-> returns unit)
      (fun m n c -> m.bytes <- Some (String.make n c))
      (fun p n c -> Rig_disk.replace p (put (String.make n c)));
    command "read"
      (shared_path ^-> returns (option octets))
      (fun m -> m.bytes)
      (fun p -> if Sys.file_exists p then Some (shared_contents p) else None);
  ]

(* Run in a child of its own, the signal's handler being the process's. *)
let replace_signal_child how path =
  let flag = Atomic.make false in
  let handler _ =
    Atomic.set flag true;
    if how = "raise" then raise Raised
  in
  ignore (Sys.signal Sys.sigusr1 (Signal_handle handler));
  let f fd =
    put "new" fd;
    Unix.kill (Unix.getpid ()) Sys.sigusr1;
    let rec poll i =
      if (not (Atomic.get flag)) && i > 0 then begin
        ignore (Sys.opaque_identity (Array.make 4 i));
        poll (i - 1)
      end
    in
    poll 100_000;
    Atomic.get flag
  in
  let answer =
    match Rig_disk.replace path f with
    | true -> "ran in f"
    | false -> "did not run in f"
    | exception Raised -> "raised"
  in
  Printf.printf "%s, %s" answer
    (String.concat " "
       (List.map
          (fun n -> if n = Filename.basename path then "path" else "other")
          (beside path)))

let test_signal (how, expected) =
  if Sys.win32 then skip ~reason:"Windows has no SIGUSR1" ();
  let path = make_file "old" in
  removing [ path ] @@ fun () ->
  equal string expected (child [ "replace-signal"; how; path ]);
  if how = "raise" then equal ~msg:"the path" string "old" (contents path)

let replacing =
  group "replacing"
    [
      prop
        "replace leaves f's bytes at the path, whatever it named, nothing \
         beside it, and returns f's result"
        Gen.(triple targets replace_sizes nat)
        test_replaced;
      cases "an exception from f passes, leaving the path and its directory"
        ~id:(Format.asprintf "%a" pp_target)
        [ Absent; A_file ] test_raised;
      cases "a signal's handler runs while f runs" ~id:fst
        [ ("set", "ran in f, path"); ("raise", "raised, path") ]
        test_signal;
      test "a refused rename keeps the new file and names it" test_refused;
      test "a directory that cannot be opened is not synced" test_unreadable_dir;
      test "a missing directory raises, creating nothing" test_missing_dir;
      cases "a new file has perm less the umask from its creation on"
        ~id:(fun (p, m) ->
          strf "%s, umask 0o%03o"
            (Option.fold ~none:"default" ~some:(strf "0o%03o") p)
            m)
        [
          (None, 0o022); (Some 0o640, 0o022); (Some 0o640, 0o077); (None, 0o002);
        ]
        test_perm;
      test "readers of the old file keep reading it" test_readers_keep;
      prop ~count:20
        "a process killed inside f leaves the old file, and its new file \
         beside it"
        (Gen.int_range 0 70_000) test_killed;
      stateful ~domains:2 ~count:10 ~steps:6
        "replaces from two domains each leave a whole file at the path"
        replace_commands;
    ]

(* A model of files *)

(* A file as the model knows it: the bytes its copies read and its pages show,
   whether another file replaced its path, and whether more other files than the
   disk keeps descriptors of were read since it was made. Only a created file is
   written. *)
type model = {
  kind : kind;
  bytes : Bytes.t;
  mutable replaced : bool;
  mutable after_others : bool;
}

type file = { path : string; disk : Rig_disk.file; buf : B.t }

let model kind bytes = { kind; bytes; replaced = false; after_others = false }
let file = abstract "f" ~release:(fun f -> remove f.path)
let sizes = Gen.frequency [ (1, ints page_edges); (1, Gen.int_range 0 5000) ]
let ranges = Gen.pair small_extent small_extent
let letters = Gen.char_range 'a' 'z'

(* [judged m outcome accept] accepts [Ok (Ok v)] as [accept v], and an error
   naming the file once [m]'s path was replaced. *)
let judged m outcome accept =
  match outcome with
  | Ok (Ok v) -> accept v
  | Ok (Error e) when m.replaced && e = names_file -> ()
  | Ok (Error e) -> fail e
  | Error e -> raise e

let sys_result f x =
  match x () with v -> Ok v | exception Sys_error m -> Error (naming f.path m)

let model_commands =
  [
    command "of_file"
      (Gen.pair Gen.nat sizes @-> makes file)
      (fun (seed, n) -> model Opened (Bytes.of_string (pattern seed n)))
      (fun (seed, n) ->
        let path = make_file (pattern seed n) in
        let disk = open_file path in
        { path; disk; buf = Rig_disk.buffer disk });
    command "create_file"
      (sizes @-> makes file)
      (fun n -> model Created (Bytes.make n '\000'))
      (fun n ->
        let path = new_path () in
        let disk = create_file path n in
        { path; disk; buf = Rig_disk.buffer disk });
    command "copy into"
      (file ^-> ranges @-> letters @-> judges (result unit string))
      (fun m r c outcome ->
        let at, len = clamp (Bytes.length m.bytes) r in
        match (m.kind, outcome) with
        | Opened, Error (Invalid_argument _) -> ()
        | Opened, _ -> fail "a copy into an opened file was not refused"
        | Created, _ -> judged m outcome (fun () -> Bytes.fill m.bytes at len c))
      (fun f r c ->
        let at, len = clamp (B.length f.buf) r in
        sys_result f (fun () ->
            write (B.view f.buf ~first:at ~length:len) (String.make len c)));
    command "copy from"
      (file ^-> ranges @-> judges (result octets string))
      (fun m r outcome ->
        let at, len = clamp (Bytes.length m.bytes) r in
        cover "a copy from a replaced file" m.replaced;
        cover "a copy after more other files than the disk keeps descriptors of"
          m.after_others;
        judged m outcome (equal octets (Bytes.sub_string m.bytes at len)))
      (fun f r ->
        let at, len = clamp (B.length f.buf) r in
        sys_result f (fun () -> read (B.view f.buf ~first:at ~length:len)));
    command "borrow"
      (file ^-> ranges @-> judges (result (option octets) string))
      (fun m r outcome ->
        let at, len = clamp (Bytes.length m.bytes) r in
        judged m outcome (function
          | Some s -> equal octets (Bytes.sub_string m.bytes at len) s
          | None -> fail "the host's borrow of a file is None"))
      (fun f r ->
        let at, len = clamp (B.length f.buf) r in
        sys_result f (fun () ->
            borrowed host (B.view f.buf ~first:at ~length:len)));
    command "write through a borrow"
      ~pre:(fun m _ _ -> m.kind = Created && Bytes.length m.bytes > 0)
      (file ^-> small_extent @-> letters
      @-> judges (result (option unit) string))
      (fun m a c outcome ->
        judged m outcome (function
          | Some () -> Bytes.set m.bytes (min a (Bytes.length m.bytes - 1)) c
          | None -> fail "the host's borrow of a file is None"))
      (fun f a c ->
        sys_result f (fun () ->
            Option.map
              (fun p -> poke p (min a (B.length f.buf - 1)) c)
              (B.borrow host f.buf)));
    command "read its path"
      ~pre:(fun m -> not m.replaced)
      (file ^-> returns octets)
      (fun m -> Bytes.to_string m.bytes)
      (fun f -> contents f.path);
    command "barrier"
      (file ^-> judges (result unit string))
      (fun m outcome -> judged m outcome Fun.id)
      (fun f -> sys_result f (fun () -> Rig_disk.barrier f.disk));
    command "replace its path"
      ~pre:(fun m _ -> not m.replaced)
      (file ^-> Gen.of_list ~pp:pp_how hows @-> returns unit)
      (fun m _ -> m.replaced <- true)
      (fun f how -> replace f.path how);
    command "read other files"
      (file
      ^-> ints [ max_descriptors - 1; others_count ]
      @-> returns (list int))
      (fun m k ->
        if k >= max_descriptors then m.after_others <- true;
        [])
      (fun _ k -> use_others k);
    (* Without an identity the disk keeps each file's descriptor until the file
       is collected, which the model does not follow. *)
    command "count descriptors"
      (Gen.unit @-> judges int)
      (fun () outcome ->
        match outcome with
        | Ok n when Lazy.force identified -> at_most int ~than:max_descriptors n
        | Ok _ -> ()
        | Error e -> raise e)
      (fun () -> if Sys.win32 then 0 else open_on_made ());
  ]

let models =
  group "a model"
    [
      stateful ~count:200
        "a file's copies, borrows and barriers follow its bytes and pages, \
         whatever replaces its path, within 64 descriptors"
        model_commands;
    ]

(* Two domains *)

(* Files whose bytes copies never change: opened ones, and created ones whose
   copies write the bytes they hold. Each is beside a host buffer of its bytes,
   which created ones' copies write from. *)
type shelf = { opened : (string * B.t) array; written : (file * B.t) array }

let shelf =
  once @@ fun () ->
  let file i n =
    let s = pattern i n in
    (make_file s, host_of_string s)
  in
  let sizes = [ 0; 1; 4096; 16385; segment + 7 ] in
  let opened = Array.of_list (List.mapi file sizes) in
  let written =
    Array.of_list
      (List.mapi
         (fun i n ->
           let held = host_of_string (pattern (i + 10) n) in
           let path = new_path () in
           let disk = create_file path n in
           let buf = Rig_disk.buffer disk in
           B.copy ~src:held ~dst:buf;
           ({ path; disk; buf }, held))
         sizes)
  in
  { opened; written }

let shelved = Gen.int_range 0 4

let big_ranges =
  let at =
    Gen.frequency
      [ (2, ints (page_edges @ segment_edges @ [ max_int ])); (1, Gen.nat) ]
  in
  Gen.pair at at

(* A copy into the host prints as its bytes. *)
let copied = Testable.contramap string_of_host octets

(* [copy b] is a host buffer that a copy of [b] filled. *)
let copy b =
  let h = B.create host (B.length b) in
  B.copy ~src:b ~dst:h;
  h

(* [holds src r h] fails unless the host buffer [h] holds the bytes of the host
   buffer [src] in the range [r]. Their bigarrays compare in C: a read reaches a
   segment and more, the judge compares it again for every order it tries, and
   bytes read one at a time in OCaml cost most of the test's time. *)
let holds src r h =
  let at, len = clamp (B.length src) r in
  let want = B.view src ~first:at ~length:len in
  let agrees =
    B.read want Bigarray.char (fun w -> B.read h Bigarray.char (fun g -> w = g))
  in
  if not agrees then same (string_of_host want) (string_of_host h)

(* [racing outcome accept] accepts [Ok (Ok v)] as [accept v] and fails on any
   error. *)
let racing outcome accept =
  match outcome with
  | Ok (Ok v) -> accept v
  | Ok (Error e) -> fail e
  | Error e -> raise e

let domain_commands =
  let identified = once (fun () -> Lazy.force identified) in
  let opened i = snd (shelf ()).opened.(i)
  and written i = (shelf ()).written.(i) in
  [
    command "copy from an opened file"
      (shelved @-> big_ranges @-> judges copied)
      (fun i r outcome ->
        match outcome with Ok h -> holds (opened i) r h | Error e -> raise e)
      (fun i r ->
        let path, _ = (shelf ()).opened.(i) in
        (* Without an identity each buffer keeps its descriptor until it is
           collected: the buffers of earlier calls, collected here, close theirs
           at this open, so the calls hold no more than the process's limit. *)
        if not (identified ()) then Gc.full_major ();
        let b = of_file path in
        let at, len = clamp (B.length b) r in
        copy (B.view b ~first:at ~length:len));
    command "copy a created file's bytes into it"
      (shelved @-> big_ranges @-> judges (result unit string))
      (fun _ _ outcome -> racing outcome Fun.id)
      (fun i r ->
        let f, held = written i in
        let at, len = clamp (B.length f.buf) r in
        sys_result f (fun () ->
            B.copy
              ~src:(B.view held ~first:at ~length:len)
              ~dst:(B.view f.buf ~first:at ~length:len)));
    command "copy from a created file"
      (shelved @-> big_ranges @-> judges (result copied string))
      (fun i r outcome -> racing outcome (holds (snd (written i)) r))
      (fun i r ->
        let f, _ = written i in
        let at, len = clamp (B.length f.buf) r in
        sys_result f (fun () -> copy (B.view f.buf ~first:at ~length:len)));
    command "read other files"
      (Gen.unit @-> returns (list int))
      (fun () -> [])
      (fun () -> use_others others_count);
  ]

(* A long read neither waits for the host pool's compute jobs nor needs their
   workers: it ends while another domain's compute job holds them until
   released. If it waited, it would end only at the release, which comes after
   it, and the test would time out. *)
let test_beside_compute () =
  if Sys.win32 then skip ~reason:"long reads run on the calling thread" ();
  let s = pattern 5 (8 * segment) in
  let path = make_file s in
  removing [ path ] @@ fun () ->
  let file = of_file path in
  let job = Domain.spawn Support.hold_pool in
  let got =
    Fun.protect
      ~finally:(fun () ->
        Support.release_pool ();
        Domain.join job)
      (fun () ->
        while not (Support.pool_held ()) do
          Unix.sleepf 0.001
        done;
        let ended = Atomic.make false in
        let reader =
          Domain.spawn (fun () ->
              Fun.protect
                ~finally:(fun () -> Atomic.set ended true)
                (fun () -> read file))
        in
        while not (Atomic.get ended) do
          Unix.sleepf 0.001
        done;
        Domain.join reader)
  in
  same ~msg:"the bytes read" s got

let domains =
  group "domains"
    [
      test
        "a long copy ends while another domain's compute job holds the host \
         pool's workers"
        test_beside_compute;
      stateful ~domains:2 ~count:10 ~steps:4
        "copies from two domains at once read and write each file's own bytes, \
         through closed and reopened descriptors"
        domain_commands;
    ]

(* Children *)

(* Prints how many of this process's descriptors are open on the file [ino]. *)
let open_on_child ino = print_int (open_where (on_inode (int_of_string ino)))

let checked = function 0 -> () | e -> failwith (strf "setrlimit: errno %d" e)

(* Lowers this process's limit of open files to 16 more than it uses. *)
let limit_open_files () =
  let highest =
    Array.fold_left
      (fun m fd -> Option.fold ~none:m ~some:(max m) (int_of_string_opt fd))
      0 (Sys.readdir "/dev/fd")
  in
  checked (Support.set_open_files (highest + 1 + 16))

(* Takes every descriptor left, for [f ()], and gives them back. *)
let without_descriptors f =
  let rec take acc =
    match Unix.openfile "/dev/null" [ O_RDONLY; O_CLOEXEC ] 0 with
    | fd -> take (fd :: acc)
    | exception Unix.Unix_error ((EMFILE | ENFILE), _, _) -> acc
  in
  let taken = take [] in
  Fun.protect ~finally:(fun () -> List.iter Unix.close taken) f

(* Lowers this process's limit of open files, opens 8 files on the disk, takes
   every descriptor left, then opens a ninth file and reads the first again. *)
let open_files_child () =
  own_dir ();
  let paths = Array.init 9 (fun i -> make_file (strf "f%d" i)) in
  limit_open_files ();
  let said i = function
    | Ok f -> read (Rig_disk.buffer f)
    | Error why when why = strf "%s: %s" paths.(i) (Unix.error_message EMFILE)
      ->
        "refused for too many open files"
    | Error why -> "Error " ^ why
  in
  let opened = Array.init 8 (fun i -> Rig_disk.of_file paths.(i)) in
  Array.iteri (fun i b -> ignore (said i b)) opened;
  without_descriptors (fun () ->
      Printf.printf "ninth: %s\n" (said 8 (Rig_disk.of_file paths.(8)));
      Printf.printf "first: %s\n" (said 0 opened.(0)))

(* The threads of this process, from Linux's /proc/self/status. *)
let threads () =
  In_channel.with_open_bin "/proc/self/status" In_channel.input_all
  |> String.split_on_char '\n'
  |> List.find_map (fun l ->
      match String.split_on_char '\t' l with
      | [ "Threads:"; v ] -> Some (int_of_string (String.trim v))
      | _ -> None)
  |> Option.get

(* Reads [path] in one run, then in 10 and in 1,000 runs of 4 KiB, and prints
   the threads each of the last two left beyond the first's. *)
let depth_child path =
  let file = of_file path in
  let runs n =
    let dst = B.create host (n * 4096) in
    ignore
      (B.submit_copy ~src:file ~dst
         (Array.init n (fun i ->
              B.row ~src_offset:(i * 4096) ~dst_offset:(i * 4096) 4096)))
  in
  runs 1;
  let before = threads () in
  runs 10;
  let ten = threads () in
  runs 1000;
  Printf.printf "%d %d" (ten - before) (threads () - before)

(* Opens [path], reads it whole and in 128 runs, then forks a child that reads
   it in 128 runs, copies it into a new file at [out] and orders it, and
   prints how the child ended. *)
let fork_child path out =
  let opened = of_file path in
  let s = read opened in
  let runs () =
    let n = String.length s / 128 in
    let dst = B.create host (128 * n) in
    ignore
      (B.submit_copy ~src:opened ~dst
         (Array.init 128 (fun i ->
              B.row ~src_offset:(i * n) ~dst_offset:(i * n) n)));
    string_of_host dst = String.sub s 0 (128 * n)
  in
  let read_runs = runs () in
  match Unix.fork () with
  | 0 ->
      let copied () =
        runs () && read_runs
        &&
        let created =
          Result.get_ok (Rig_disk.create_file out (String.length s))
        in
        B.copy ~src:opened ~dst:(Rig_disk.buffer created);
        Rig_disk.barrier created;
        read (Rig_disk.buffer (Result.get_ok (Rig_disk.of_file out))) = s
      in
      Unix._exit
        (match copied () with true -> 0 | false -> 1 | exception _ -> 2)
  | pid -> (
      match snd (Unix.waitpid [] pid) with
      | WEXITED n -> Printf.printf "exited %d" n
      | WSIGNALED n | WSTOPPED n -> Printf.printf "signal %d" n)

(* Makes a file of three pages at [path], opened or created as [kind] says,
   borrows it on the host, and truncates it to 4 bytes. Then [op] copies 5
   bytes of its third page out of the borrow, or reads them through the
   borrow's pages, and prints how it ended. *)
let truncated_borrow_child op kind path =
  let page = Rig_gpu_support.Host.page in
  let s = pattern 3 (3 * page) in
  let file =
    match kind with
    | "opened" -> of_file (make_file ~path s)
    | _ ->
        let b = create path (String.length s) in
        write b s;
        b
  in
  let borrow = require_some (B.borrow host file) in
  let fd = Unix.openfile path [ Unix.O_WRONLY ] 0 in
  Unix.ftruncate fd 4;
  Unix.close fd;
  let third = B.view borrow ~first:(2 * page) ~length:5 in
  match op with
  | "copy" ->
      print_string
        (match B.copy ~src:third ~dst:(B.create host 5) with
        | () -> "copied"
        | exception Sys_error why when String.starts_with ~prefix:path why ->
            "Sys_error naming the file"
        | exception e -> Printexc.to_string e)
  | _ ->
      let got = string_of_host third in
      if got = String.sub s (2 * page) 5 then
        print_string "read the bytes it held"
      else Printf.printf "read %S" got

(* Runs [op] at [path] under a limit of this process: a create_file of 1 MiB or
   a copy of 8 KiB into a file made before, under a limit of a file's size of
   4 KiB; or an of_file of a file made before or a create_file, with no
   descriptor left. Prints what [limited] lists. *)
let limited_child op path =
  let opened = function
    | Ok _ -> "opened"
    | Error why when String.starts_with ~prefix:path why ->
        "refused naming the path"
    | Error why -> "refused: " ^ why
  in
  let n = 8192 in
  let call =
    match op with
    | "create-sized" ->
        checked (Support.set_file_size 4096);
        fun () -> opened (Rig_disk.create_file path (1 lsl 20))
    | "copy-sized" ->
        let file = create path n in
        checked (Support.set_file_size 4096);
        fun () ->
          (match write file (pattern 1 n) with
          | () -> "copied"
          | exception Sys_error m -> naming path m)
    | "open-no-fd" ->
        ignore (make_file ~path (pattern 1 n));
        limit_open_files ();
        fun () -> without_descriptors (fun () -> opened (Rig_disk.of_file path))
    | "create-no-fd" ->
        limit_open_files ();
        fun () ->
          without_descriptors (fun () -> opened (Rig_disk.create_file path n))
    | op -> failwith ("no limited call " ^ op)
  in
  let before = Support.descriptors () in
  let answer = call () in
  let fds =
    match (before, Support.descriptors ()) with
    | Some a, Some b when a <> b -> strf "descriptors %+d" (b - a)
    | _ -> "descriptors as before"
  in
  (* Where a create lacks a descriptor, the file may stay or go. *)
  let file =
    if op = "create-no-fd" then ""
    else if Sys.file_exists path then "left, "
    else "removed, "
  in
  Printf.printf "%s, %s%s, %s" answer file fds
    (Option.value ~default:"not lost" (Rig.lost disk))

(* Prints whether a file made under a file size limit of 4096 bytes takes a size
   of 1 MiB. *)
let sizes_past_limit_child path =
  checked (Support.set_file_size 4096);
  let flags = Unix.[ O_RDWR; O_CREAT; O_EXCL; O_CLOEXEC ] in
  let fd = Unix.openfile path flags 0o600 in
  let sized =
    match Unix.ftruncate fd (1 lsl 20) with
    | () -> true
    | exception Unix.Unix_error (EFBIG, _, _) -> false
  in
  Unix.close fd;
  Sys.remove path;
  print_string (if sized then "yes" else "no")

(* Makes this process's directory and a file in it, says so, and waits to be
   killed. *)
let hold_child () =
  own_dir ();
  ignore (make_file "held");
  print_endline "holding";
  ignore (In_channel.input_line stdin)

let () =
  match Array.to_list Sys.argv with
  | [ _; "own-dir" ] -> own_dir ()
  | [ _; "hold" ] -> hold_child ()
  | [ _; "open-on"; ino ] -> open_on_child ino
  | [ _; "open-files" ] -> open_files_child ()
  | [ _; "bound" ] -> bound_child ()
  | [ _; "limited"; op; path ] -> limited_child op path
  | [ _; "sizes-past-limit"; path ] -> sizes_past_limit_child path
  | [ _; "fork"; path; out ] -> fork_child path out
  | [ _; "depth"; path ] -> depth_child path
  | [ _; "replace-signal"; how; path ] -> replace_signal_child how path
  | [ _; "truncated-borrow"; op; kind; path ] ->
      truncated_borrow_child op kind path
  | _ ->
      own_dir ();
      exit
        (run "rig_disk"
           [
             the_disk;
             copies;
             borrows;
             opening;
             descriptors;
             barriers;
             replacing;
             models;
             domains;
           ])
