(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Files. A save replaces what its path names with a new file holding the bytes
   its encoder writes; a load gives its decoder the path and the bytes of the
   file the path names, over the file's pages; a file that cannot be read or
   written is an [Error] starting with its path. *)

open Windtrap

let read path = In_channel.with_open_bin path In_channel.input_all

let write path s =
  Out_channel.with_open_bin path (fun oc -> Out_channel.output_string oc s)

let file s =
  let path = temp_file () in
  write path s;
  path

(* [fails ~path r] asserts that [r] is [Error m], [m] starting with [path]. *)
let fails ~path = function
  | Ok _ -> fail "no error"
  | Error m -> starts_with ~prefix:(path ^ ": ") m

let invalid ~by f =
  raises_match (Exn.invalid_arg ~sub:(by ^ ": ")) (fun () -> ignore (f ()))

(* [occurrences sub s] is how many times [sub] starts in [s]. *)
let occurrences sub s =
  let n = String.length sub in
  let count = ref 0 in
  for i = 0 to String.length s - n do
    if String.sub s i n = sub then incr count
  done;
  !count

(* Whether a loaded value lies over its file's pages, which the host borrows. *)
let over_file (Nx.P x) =
  match Nx.Repr.array ~by:"test" x with
  | Some a -> Rig.Buffer.is_borrowed (Nx_array.buffer a)
  | None -> false

(* Host values compare by dtype, shape and bytes. *)
let packed : Nx.host Nx.packed testable =
  let bytes (type v s) (x : (v, s, _) Nx.t) =
    Nx.to_array (Nx.bitcast Nx.uint8 (Nx.reshape [| -1 |] x))
  in
  Testable.make
    ~pp:(fun ppf (Nx.P x) -> Nx.pp ppf x)
    ~equal:(fun (Nx.P a) (Nx.P b) ->
      Nx.Dtype.equal (Nx.dtype a) (Nx.dtype b)
      && Nx.shape a = Nx.shape b
      && bytes a = bytes b)

let archive =
  Testable.contramap
    (fun a ->
      List.map
        (fun n -> (n, Option.get (Nx_io.Archive.find n a)))
        (Nx_io.Archive.names a))
    (list (pair string packed))

(* The saves, each of a uint8 value of [shape]: text holds a matrix, every other
   format the image [shape] makes. *)
type save = {
  name : string;
  shape : int array;
  save : 'd. 'd Nx.uint8_t -> Nx_io.sink -> unit;
}

let image = [| 2; 3; 3 |]

let saves =
  let entry x = Nx_io.Archive.of_list [ ("x", Nx.P x) ] in
  [
    { name = "npy"; shape = image; save = Nx_io.Npy.encode };
    {
      name = "npz";
      shape = image;
      save = (fun x -> Nx_io.Npz.encode (entry x));
    };
    {
      name = "safetensors";
      shape = image;
      save = (fun x -> Nx_io.Safetensors.encode (entry x));
    };
    { name = "text"; shape = [| 2; 9 |]; save = (fun x -> Nx_io.Text.encode x) };
    { name = "png"; shape = image; save = (fun x -> Nx_io.Image.encode_png x) };
    { name = "jpeg"; shape = image; save = Nx_io.Image.encode_jpeg };
    { name = "tiff"; shape = image; save = (fun x -> Nx_io.Tiff.encode x) };
    {
      name = "npy concatenation";
      shape = image;
      save =
        (fun x ->
          Nx_io.Npy.encode_concat Nx.uint8 [| 4; 3; 3 |] (List.to_seq [ x; x ]));
    };
  ]

let name s = s.name

(* The host value a save writes: its elements are their C-order positions. *)
let host s =
  let n = Array.fold_left ( * ) 1 s.shape in
  Nx.create Nx.uint8 s.shape (Array.init n Fun.id)

let save s path = Nx_io_unix.save path (s.save (host s))
let saved s path = Result.error_to_failure (save s path)

(* A permission's bits, printed in octal. *)
let permissions =
  Testable.make ~equal:Int.equal ~pp:(fun ppf p -> Format.fprintf ppf "0o%o" p)

(* The loads, each discarding what it decodes. *)
let loaders =
  let load p decode = Result.map ignore (Nx_io_unix.load p decode) in
  [
    ("npy", fun p -> load p Nx_io.Npy.decode);
    ("text", fun p -> load p (Nx_io.Text.decode Nx.float32));
    ("tiff", fun p -> load p Nx_io.Tiff.decode);
    ("a function", fun p -> Nx_io_unix.load p (fun ~name:_ _ -> Ok ()));
  ]

(* Saving *)

let saving =
  group "saving"
    [
      cases "a save writes the bytes its encoder writes to the sink" ~id:name
        saves (fun s ->
          let path = temp_file () in
          saved s path;
          equal string (Nx_io.to_string (s.save (host s))) (read path));
      cases "a save leaves the file alone in its directory" ~id:name saves
        (fun s ->
          let dir = temp_dir () in
          let path = Filename.concat dir "x" in
          saved s path;
          saved s path;
          equal (array string) [| "x" |] (Sys.readdir dir));
      test "a save replaces the file its path names" (fun () ->
          let path = file "old" in
          Nx_io_unix.save path (Nx_io.Npy.encode (Nx.zeros Nx.int8 [||]))
          |> Result.error_to_failure;
          equal string
            (Nx_io.to_string (Nx_io.Npy.encode (Nx.zeros Nx.int8 [||])))
            (read path));
      cases
        "what the encoder raises passes unchanged, leaving the file it was to \
         replace as it was and nothing beside it"
        ~id:fst
        [
          ("Failure", Failure "the encoder's");
          ("Sys_error", Sys_error "the encoder's");
          ("Invalid_argument", Invalid_argument "the encoder's");
          ("Unix_error", Unix.Unix_error (Unix.EIO, "write", "the encoder's"));
        ]
        (fun (_, e) ->
          let dir = temp_dir () in
          let path = Filename.concat dir "old" in
          write path "old";
          raises e (fun () ->
              Nx_io_unix.save path (fun s ->
                  Nx_io.Npy.encode (Nx.zeros Nx.int8 [| 4 |]) s;
                  raise e)
              |> Result.error_to_failure);
          equal ~msg:"the file" string "old" (read path);
          equal ~msg:"the directory" (array string) [| "old" |]
            (Sys.readdir dir));
      test "a save refused by its encoder leaves the file as it was" (fun () ->
          let dir = temp_dir () in
          let path = Filename.concat dir "old" in
          write path "old";
          invalid ~by:"Nx_io.Npy.encode" (fun () ->
              Nx_io_unix.save path
                (Nx_io.Npy.encode (Nx.zeros Nx.bfloat16 [||]))
              |> Result.error_to_failure);
          equal ~msg:"the file" string "old" (read path);
          equal ~msg:"the directory" (array string) [| "old" |]
            (Sys.readdir dir));
      cases "a refused rename keeps the new file, and the error names it"
        ~id:name saves (fun s ->
          let dir = temp_dir () in
          let path = Filename.concat dir "x" in
          (* A directory that is not empty, which no rename replaces. *)
          Sys.mkdir path 0o755;
          write (Filename.concat path "occupant") "";
          let message =
            match save s path with
            | Ok () -> fail "the rename over a directory was not refused"
            | Error m -> m
          in
          let kept =
            List.filter (( <> ) "x") (Array.to_list (Sys.readdir dir))
          in
          equal ~msg:"files beside the path" int 1 (List.length kept);
          let kept = Filename.concat dir (List.hd kept) in
          starts_with ~prefix:(path ^ ": ") message;
          contains ~sub:kept message;
          equal ~msg:"the kept file" string
            (Nx_io.to_string (s.save (host s)))
            (read kept));
      test
        "a new file has the permissions 0o666 less the umask, whatever the \
         file it replaces had" (fun () ->
          if Sys.win32 then skip ~reason:"no umask on Windows" ();
          let dir = temp_dir () in
          let fresh = Filename.concat dir "fresh"
          and old = Filename.concat dir "old" in
          write old "old";
          Unix.chmod old 0o644;
          let s = List.hd saves in
          let umask = Unix.umask 0o277 in
          Fun.protect
            ~finally:(fun () -> ignore (Unix.umask umask))
            (fun () ->
              saved s fresh;
              saved s old);
          let perm path = (Unix.stat path).st_perm in
          equal ~msg:"a new path" permissions 0o400 (perm fresh);
          equal ~msg:"a replaced file" permissions 0o400 (perm old));
    ]

(* Loaded values *)

(* A file's contents: [n] int32 elements counting up from [start]. A value of
   2^14 elements spans pages. *)
let contents =
  Gen.with_pp
    (fun ppf (n, start) -> Format.fprintf ppf "(%d, %d)" n start)
    (Gen.pair (Gen.of_list [ 1; 5; 1 lsl 14 ]) (Gen.int_range 0 9))

let value_of (n, start) =
  Nx.init Nx.int32 [| n |] (fun i -> Int32.of_int (start + i.(0)))

(* How a file ended: a save put a new file at its path, or a remove deleted
   it. *)
type ending = Saved_over | Removed

(* A directory holding one npy file, at most, modelled as the file's contents
   and number, files numbered in the order they were saved, and how each file
   that is gone ended. *)
type dir_model = {
  mutable file : ((int * int) * int) option;
  ended : (int, ending) Hashtbl.t;
  mutable last : int;
}

(* A value loaded from a file, modelled as the contents it was loaded with and
   the file it was loaded from. *)
type held_model = { loaded : int * int; dir : dir_model; file : int }

let path d = Filename.concat d "x"

(* [remove_dir d] removes [d]'s file, if any, then [d]: the runner removes a
   test's directories when the test ends, and a test runs its programs many
   times, each with directories of its own, which would otherwise fill a small
   tmpfs. A save leaves nothing else in [d], so [Sys.rmdir] raises if one did.
   On Windows a file whose pages a reachable value maps cannot be removed
   ([commands]), and the runner removes the directories. *)
let remove_dir d =
  if Sys.file_exists (path d) then Sys.remove (path d);
  Sys.rmdir d

let release = if Sys.win32 then None else Some remove_dir
let dir = abstract ?release "dir"
let held = abstract "held"
let holds (d : dir_model) = Option.is_some d.file

(* [ends d e] records that [d]'s file ended by [e]. *)
let ends (d : dir_model) e =
  Option.iter (fun (_, file) -> Hashtbl.replace d.ended file e) d.file

(* How a held value's file ended, when the value is read or saved. No file is
   removed on Windows ([commands]). *)
let fate (h : held_model) =
  let ending = Hashtbl.find_opt h.dir.ended h.file in
  cover "its file saved over" (ending = Some Saved_over);
  if not Sys.win32 then cover "its file removed" (ending = Some Removed)

(* A save syncs its file and its directory, milliseconds where every other call
   takes microseconds, so the cheap calls are drawn more often: a command of
   weight [w] is listed [w] times, which windtrap counts as one command. *)
let weighted l = List.concat_map (fun (w, c) -> List.init w (fun _ -> c)) l

let commands =
  let save d c =
    ends d Saved_over;
    d.last <- d.last + 1;
    d.file <- Some (c, d.last)
  in
  weighted
    ([
       ( 1,
         command "dir"
           (Gen.unit @-> makes dir)
           (fun () -> { file = None; ended = Hashtbl.create 8; last = 0 })
           (fun () -> temp_dir ()) );
       ( 1,
         command "save"
           (dir ^-> contents @-> returns unit)
           save
           (fun d c ->
             Nx_io_unix.save (path d) (Nx_io.Npy.encode (value_of c))
             |> Result.error_to_failure) );
       ( 3,
         command "load" ~pre:holds
           (dir ^-> makes held)
           (fun d ->
             let loaded, file = Option.get d.file in
             { loaded; dir = d; file })
           (fun d ->
             let x =
               Nx_io_unix.load (path d) Nx_io.Npy.decode
               |> Result.error_to_failure
             in
             equal ~msg:"the loaded value is over the file's pages" bool true
               (over_file x);
             Nx.unpack Nx.int32 x) );
       ( 2,
         command "save_held"
           (held ^-> dir ^-> returns unit)
           (fun h d ->
             fate h;
             cover "to its own file"
               (match d.file with
               | Some (_, file) -> h.dir == d && file = h.file
               | None -> false);
             save d h.loaded)
           (fun x d ->
             Nx_io_unix.save (path d) (Nx_io.Npy.encode x)
             |> Result.error_to_failure) );
       ( 3,
         command "read"
           (held ^-> returns packed)
           (fun h ->
             fate h;
             Nx.P (value_of h.loaded))
           (fun x -> Nx.P x) );
       ( 1,
         command "collect"
           (Gen.unit @-> returns unit)
           Gc.full_major Gc.full_major );
     ]
    @
    (* Sys.remove may delete without POSIX semantics, which rig.disk states
       Windows refuses for a file whose pages are mapped. *)
    if Sys.win32 then []
    else
      [
        ( 3,
          command "remove" ~pre:holds
            (dir ^-> returns unit)
            (fun d ->
              ends d Removed;
              d.file <- None)
            (fun d -> Sys.remove (path d)) );
      ])

let loaded =
  group "loaded values"
    [
      (* Programs of 30 calls make about 3 saves, and read or save a value whose
         file was saved over, or removed, or save one to its own file, each in
         at least one case in seven, so every run reaches each label. *)
      stateful ~steps:30
        "a value loaded over its file's pages keeps its value after a save to \
         its file's path or a delete of the file, and saves again"
        commands;
    ]

(* Concurrent loads and saves *)

(* The archive [seed] saves: one entry of one byte, [seed]. A file that is not
   whole fails to load at any size: the archive's directory ends it and states
   its entry's CRC-32. *)
let archive_of seed =
  Nx_io.Archive.of_list [ ("z", Nx.P (Nx.full Nx.uint8 [| 1 |] seed)) ]

(* The reference: the archive last saved, if any. *)
type saved = { mutable last : int option }

let shared : (saved, string) abstract = abstract ?release "dir"
let which = Gen.int_range 0 1

let concurrent_commands =
  [
    command "dir"
      (Gen.unit @-> makes shared)
      (fun () -> { last = None })
      (fun () -> temp_dir ());
    command "save"
      (shared ^-> which @-> returns unit)
      (fun m i -> m.last <- Some i)
      (fun d i ->
        Nx_io_unix.save (path d) (Nx_io.Npz.encode (archive_of (1 + i)))
        |> Result.error_to_failure);
    (* Before a save, the path names no file and both sides fail. *)
    command "load"
      (shared ^-> returns archive)
      (fun m ->
        match m.last with
        | None -> failwith "no file"
        | Some i -> archive_of (1 + i))
      (fun d ->
        Nx_io_unix.load (path d) Nx_io.Npz.decode |> Result.error_to_failure);
  ]

let concurrent =
  group "concurrent loads and saves"
    [
      stateful ~domains:2 ~count:20 ~steps:6
        "loads and saves of one path from two domains each see a whole file, \
         the last saved"
        concurrent_commands;
    ]

(* Errors *)

(* How a call in a child process ended. *)
exception Raised_in_child of string

(* [in_child f] runs [f] in a forked child, then returns its result, or raises
   what it raised as [Raised_in_child] with its text. The parent waits for the
   child to end: a load blocked inside a system call, which no timeout
   interrupts, hangs the child alone, until the test's limit ends the test and
   the child is killed. *)
let in_child f =
  let r, w = Unix.pipe ~cloexec:true () in
  match Unix.fork () with
  | 0 ->
      let outcome =
        match f () with
        | Ok () -> "O"
        | Error m -> "R" ^ m
        | exception e -> "E" ^ Printexc.to_string e
      in
      ignore (Unix.write_substring w outcome 0 (String.length outcome));
      Unix._exit 0
  | child -> (
      Unix.close w;
      let ic = Unix.in_channel_of_descr r in
      let outcome =
        Fun.protect
          ~finally:(fun () ->
            (try Unix.kill child Sys.sigkill with Unix.Unix_error _ -> ());
            ignore (Unix.waitpid [] child);
            close_in ic)
          (fun () -> In_channel.input_all ic)
      in
      let text = String.sub outcome 1 (String.length outcome - 1) in
      match outcome.[0] with
      | 'O' -> Ok ()
      | 'R' -> Error text
      | _ -> raise (Raised_in_child text))

(* [full_child args] is the error [save_full.exe args] prints, run in a child
   whose files may not grow, SIGXFSZ ignored, so that its first write fails with
   EFBIG; the error names EFBIG. *)
let full_child args =
  let script = {|trap "" XFSZ; ulimit -f 0; exec ./save_full.exe "$@"|} in
  let ic =
    Unix.open_process_args_in "/bin/sh"
      (Array.of_list ([ "sh"; "-c"; script; "sh" ] @ args))
  in
  let message = In_channel.input_all ic in
  (match Unix.close_process_in ic with
  | WEXITED 0 -> ()
  | _ -> failf "the child: %s" message);
  contains ~sub:(Unix.error_message EFBIG) message;
  message

let errors =
  group "errors"
    [
      cases "a file that cannot be opened fails, naming it" ~id:fst loaders
        (fun (_, load) ->
          let path = Filename.concat (temp_dir ()) "absent" in
          fails ~path (load path));
      cases
        "a path that names no regular file, a directory or a FIFO, fails, \
         naming it"
        ~id:fst loaders (fun (_, load) ->
          let dir = temp_dir () in
          fails ~path:dir (load dir);
          if Sys.win32 then skip ~reason:"no FIFO on Windows" ();
          (* A FIFO with no writer: a reader that opens it waits for one, so the
             load runs where the test can stop it. *)
          let fifo = Filename.concat (temp_dir ()) "fifo" in
          Unix.mkfifo fifo 0o600;
          fails ~path:fifo (in_child (fun () -> load fifo)));
      test "the decoder is given the path as its name" (fun () ->
          let path = file "" in
          equal (result string string) (Ok path)
            (Nx_io_unix.load path (fun ~name _ -> Ok name)));
      cases "what the decoder raises passes unchanged" ~id:fst
        [ ("Failure", Failure "bad"); ("Sys_error", Sys_error "bad") ]
        (fun (_, e) ->
          let path = file "" in
          raises e (fun () -> Nx_io_unix.load path (fun ~name:_ _ -> raise e)));
      test "a decoder's failure names the path once" (fun () ->
          let path = file "II*\000" in
          match Nx_io_unix.load path Nx_io.Tiff.decode with
          | Ok _ -> fail "a cut TIFF header loaded"
          | Error m ->
              starts_with ~prefix:(path ^ ": ") m;
              equal ~msg:"the path's occurrences" int 1 (occurrences path m));
      test "the sink refuses a write once the save has returned" (fun () ->
          let path = temp_file () in
          let kept = ref (fun _ -> ()) in
          Nx_io_unix.save path (fun s -> kept := s) |> Result.error_to_failure;
          let byte = Bigarray.(Array1.create int8_unsigned c_layout 1) in
          invalid ~by:"Nx_io_unix.save" (fun () -> !kept byte);
          equal ~msg:"the file" string "" (read path));
      cases "a save into a missing directory fails, naming the path" ~id:name
        saves (fun s ->
          let path = Filename.concat (temp_dir ()) "missing/x" in
          fails ~path (save s path));
      cases
        "a write that fails is an error naming the path, and the save leaves \
         no file, nested in another save's encoder or not"
        ~id:fst
        [ ("one save", false); ("its write from inside another save", true) ]
        (fun (_, nested) ->
          if Sys.win32 then skip ~reason:"sh and ulimit are POSIX's" ();
          let dir = temp_dir () in
          let path = Filename.concat dir "x" in
          let args =
            if nested then [ path; Filename.concat dir "inner" ] else [ path ]
          in
          starts_with ~prefix:(path ^ ": ") (full_child args);
          equal ~msg:"the directory" (array string) [||] (Sys.readdir dir));
    ]

(* A save syncs its file and its directory, which takes milliseconds on a drive:
   the syncs took 18 of the 22 s of 1000 cases of the loaded values' law on an
   NVMe drive, and more on a CI runner's disk. Where /dev/shm, a tmpfs, exists
   and is writable, as on Linux, the suite's directories live there and their
   syncs return at once, as on a host whose temporary directory is a tmpfs
   already: the laws are of values, names and mapped pages, not of durability.
   Elsewhere they live in the default temporary directory. *)
let shm = "/dev/shm"

let writable dir =
  match Unix.access dir [ Unix.W_OK ] with
  | () -> true
  | exception Unix.Unix_error _ -> false

let () =
  if writable shm then Filename.set_temp_dir_name shm;
  exit (run "nx.io.unix" [ saving; loaded; concurrent; errors ])
