(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Copies, borrows, opens and barriers of files on the disk. A read of more than
   2 MiB is cut into segments that several threads read at once.

   The files live under this bench's directory in _build, cleared at its start
   and removed at its end. A file is in the system's cache after a row's first
   run, so the rows time the way between the cache and memory, where the disk's
   own costs show, and reach the storage device only in a barrier. *)

module B = Rig.Buffer

external open_ : string -> bool -> int = "rig_disk_bench_open"
external sync : int -> int = "rig_disk_bench_sync"
external evict : int -> int = "rig_disk_bench_evict"
external evicts : unit -> bool = "rig_disk_bench_evicts"
external no_huge_pages : unit -> unit = "rig_bench_no_huge_pages"

(* On Linux the suite's host memory stays on base pages, 4 KiB on x86-64:
   pages sized by the host's free memory at each fault would make its rows
   measure the host's fragmentation. *)
let () = no_huge_pages ()

let strf = Printf.sprintf
let kib = 1024
let mib = 1024 * kib
let gib = 1024 * mib

(* Files *)

let dir = "files"

let clear () =
  if Sys.file_exists dir then
    Array.iter (fun f -> Sys.remove (Filename.concat dir f)) (Sys.readdir dir)

(* Thumper measures each row in a child that leaves without running [at_exit],
   so only the bench's own process removes the files. *)
let () =
  clear ();
  if not (Sys.file_exists dir) then Sys.mkdir dir 0o755;
  at_exit (fun () ->
      clear ();
      Sys.rmdir dir)

let path name = Filename.concat dir name

(* [data name n] is the path of a file of [n] bytes, none zero, written once:
   rows that follow find it written. *)
let data name n =
  let p = path name in
  if not (Sys.file_exists p) then begin
    let chunk =
      String.init (Int.min n mib) (fun i -> Char.chr (1 + (i mod 255)))
    in
    Out_channel.with_open_bin (p ^ ".part") (fun oc ->
        let left = ref n in
        while !left > 0 do
          let k = Int.min !left mib in
          Out_channel.output_substring oc chunk 0 k;
          left := !left - k
        done);
    Sys.rename (p ^ ".part") p
  end;
  p

(* [fresh name] is the path [name], naming nothing. *)
let fresh name =
  let p = path name in
  if Sys.file_exists p then Sys.remove p;
  p

let ok = function Ok v -> v | Error why -> failwith why
let host n = B.create Rig.host n

(* [n] bytes of host memory, written, as the data a program writes to a file is.
   Pages never written all map one page of zeros, and a copy from them runs at
   a speed set by the size of the host's pages: on fudge a pwrite of 64 MiB took
   9.8 ms from 2 MiB pages of zeros, 15.8 ms from 4 KiB ones, and 12.0 ms from
   written memory with either size. *)
let written n =
  let b = host n in
  B.fill b 'w';
  b

let size n =
  if n >= gib then strf "%dG" (n / gib)
  else if n >= mib then strf "%dM" (n / mib)
  else strf "%dK" (n / kib)

(* The cold rows' descriptors and results *)

let opened p ~writable =
  let h = open_ p writable in
  if h < 0 then failwith (strf "%s: open failed: %d" p (-h));
  h

let moved what n k =
  if k <> n then failwith (strf "%s: %d of %d bytes" what k n)

let row name setup f = Thumper.bench_with_setup ~setup name f

(* Copies *)

let sizes = [ 4 * kib; 64 * mib ]

let read_rows =
  let reading n () =
    let p = data (strf "read-%s" (size n)) n in
    (Rig_disk.buffer (ok (Rig_disk.of_file p)), host n)
  in
  Thumper.group "read"
    (List.map
       (fun n ->
         row (size n) (reading n) (fun (file, h) -> B.copy ~src:file ~dst:h))
       sizes)

(* More files than the disk keeps descriptors for. *)
let many = 128

(* Writes: a copy of written memory into a file at each size, and a copy of 4
   KiB into each of [many] files followed by a barrier of each. The disk syncs a
   written file before it closes the file's descriptor to open another. *)

let write_rows =
  let small = 4 * kib in
  let writings () =
    ( written small,
      Array.init many (fun i ->
          ok (Rig_disk.create_file (fresh (strf "write-many-%d" i)) small)) )
  in
  let writing n () =
    ( written n,
      Rig_disk.buffer
        (ok (Rig_disk.create_file (fresh (strf "write-%s" (size n))) n)) )
  in
  Thumper.group "write"
    (List.map
       (fun n ->
         row (size n) (writing n) (fun (h, file) -> B.copy ~src:h ~dst:file))
       sizes
    @ [
        row "many-128" writings (fun (h, files) ->
            Array.iter (fun f -> B.copy ~src:h ~dst:(Rig_disk.buffer f)) files;
            Array.iter Rig_disk.barrier files);
      ])

(* Cold reads: each run first drops the file's pages from the system's cache, so
   the read reaches the storage device. Only on Linux, where a process can drop
   one file's pages.

   [cold-rows-16K] reads 16,384 pages of 4 KiB scattered over 1 GiB, drawn once,
   in one copy, which the disk reads 128 at a time (rig_disk.mli, "Copies"). Its
   rate is the disk's depth over the storage's latency at that depth, the row
   that checks the depth on each machine. *)

let scattered = 16_384

(* [scattered] distinct pages of a file of [gib] bytes, none the first. *)
let scattered_pages () =
  let st = Random.State.make [| scattered |] and pages = gib / (4 * kib) in
  let seen = Hashtbl.create scattered in
  let rec draw () =
    let p = 1 + Random.State.int st (pages - 1) in
    if Hashtbl.mem seen p then draw ()
    else begin
      Hashtbl.replace seen p ();
      p
    end
  in
  Array.init scattered (fun _ -> draw ())

let cold_rows =
  let n = 64 * mib in
  let cold name n =
    let p = data name n in
    let h = opened p ~writable:true in
    moved "sync" 0 (sync h);
    (p, h)
  in
  let dropped h = moved "evict" 0 (evict h) in
  let page = 4 * kib in
  let rows () =
    let p, h = cold "read-1G" gib in
    let boxes =
      Array.mapi
        (fun i k -> B.row ~src_offset:(k * page) ~dst_offset:(i * page) page)
        (scattered_pages ())
    in
    let file = Rig_disk.buffer (ok (Rig_disk.of_file p)) in
    (h, file, host (scattered * page), boxes)
  in
  Thumper.group "read"
    (if not (evicts ()) then []
     else
       [
         row "cold-64M"
           (fun () ->
             let p, h = cold "cold-64M" n in
             (h, Rig_disk.buffer (ok (Rig_disk.of_file p)), host n))
           (fun (h, file, dst) ->
             dropped h;
             B.copy ~src:file ~dst);
         row "cold-rows-16K" rows (fun (h, file, dst, boxes) ->
             dropped h;
             ignore (B.submit_copy ~src:file ~dst boxes : Rig.Point.t));
       ])

(* Borrows: of_file and the first borrow on the host, which maps the file, with
   a read of every byte through the mapping, beside a copy of them ([read/64M]).
   macOS maps a file in about a microsecond while another mapping of it lives,
   and in hundreds once none does. A mapping lives until the collection after
   the next drain of the disk, so each run starts with a collection and maps the
   next of four files in turn, which no earlier run's mapping holds. *)

let borrowed = 64 * mib

type turn = { files : string array; mutable k : int }

let next t =
  Gc.full_major ();
  t.k <- (t.k + 1) land 3;
  t.files.(t.k)

let borrow_rows =
  let turn () =
    {
      files = Array.init 4 (fun i -> data (strf "borrow-%d" i) borrowed);
      k = 0;
    }
  in
  let pages t =
    let file = Rig_disk.buffer (ok (Rig_disk.of_file (next t))) in
    Option.get (B.borrow Rig.host file)
  in
  let into () = (turn (), B.export (host borrowed) Bigarray.char) in
  (* Cold, on Linux: each run drops its file's pages first, so every page the
     read touches faults in from the storage device, beside [read/cold-64M], a
     copy of the same bytes. A page another mapping holds stays cached, so each
     run maps a file no earlier run's mapping holds, as above. *)
  let cold () =
    let t = turn () in
    let drop =
      Array.map
        (fun p ->
          let h = opened p ~writable:true in
          moved "sync" 0 (sync h);
          h)
        t.files
    in
    (t, drop)
  in
  let dropped (t, drop) =
    let p = next t in
    moved "evict" 0 (evict drop.(t.k));
    p
  in
  Thumper.group "borrow"
    ([
       row "first-read-64M" into (fun (t, dst) ->
           B.read (pages t) Bigarray.char (fun a -> Bigarray.Array1.blit a dst));
     ]
    @
    if not (evicts ()) then []
    else
      [
        row "cold-read-64M"
          (fun () -> (cold (), B.export (host borrowed) Bigarray.char))
          (fun (c, dst) ->
            let file = Rig_disk.buffer (ok (Rig_disk.of_file (dropped c))) in
            let pages = Option.get (B.borrow Rig.host file) in
            B.read pages Bigarray.char (fun a -> Bigarray.Array1.blit a dst));
      ])

(* Opens: one file, and more files than the disk keeps descriptors for, each
   open evicting the least recently used.

   [file] and [many-128] keep every buffer they open until their trial ends.
   The disk frees a collected buffer at its next call, so a buffer of an
   earlier call that the collector reached during a batch would add its free to
   the batch's count, at a time the collector's pace decides: the count would
   move with [OCAMLRUNPARAM] and with the rows run before. A trial on fudge
   makes under 100,000 calls of [file] and under a thousand of [many-128],
   about 650 bytes a buffer; each row holds four times as many calls, which
   bounds the memory they hold. *)

type 'a holding = { name : string; held : 'a array; mutable n : int }

let holding name ~calls empty = { name; held = Array.make calls empty; n = 0 }

let hold t v =
  if t.n = Array.length t.held then
    failwith (strf "open/%s: more than %d calls" t.name t.n);
  t.held.(t.n) <- v;
  t.n <- t.n + 1

let open_rows =
  let small i = data (strf "small-%d" i) (4 * kib) in
  let smalls () = Array.init many small in
  let open_file p = ok (Rig_disk.of_file p) in
  (* [file]'s slots start at a buffer the setup opens, since an array needs a
     first value. *)
  let file () =
    let p = small 0 in
    (p, holding "file" ~calls:400_000 (open_file p))
  in
  let files () = (smalls (), holding "many-128" ~calls:4096 [||]) in
  Thumper.group "open"
    [
      row "file" file (fun (p, t) -> hold t (open_file p));
      row "many-128" files (fun (ps, t) -> hold t (Array.map open_file ps));
    ]

(* Barriers: a write of 1 MiB ordered before later changes. *)

let barrier_rows =
  let n = mib in
  Thumper.group "barrier"
    [
      row "1M"
        (fun () -> (written n, ok (Rig_disk.create_file (fresh "barrier") n)))
        (fun (h, file) ->
          B.copy ~src:h ~dst:(Rig_disk.buffer file);
          Rig_disk.barrier file);
    ]

(* Parallel copies: a 4 KiB read while another domain reads 1 GiB without pause.
   A lock held across transfers would show as a wait for the large read. *)

(* Another domain running [f] until the row ends. *)
let beside f =
  let stop = Atomic.make false in
  let d =
    Domain.spawn (fun () ->
        let f = f () in
        while not (Atomic.get stop) do
          f ()
        done)
  in
  (stop, d)

let stop (stop, d) =
  Atomic.set stop true;
  Domain.join d

let parallel_rows =
  let small () = data "read-4K" (4 * kib) and large () = data "read-1G" gib in
  let disk_read p n () =
    let file = Rig_disk.buffer (ok (Rig_disk.of_file p)) and h = host n in
    fun () -> B.copy ~src:file ~dst:h
  in
  let next_to name read (p, n) (p', n') =
    Thumper.bench_with_setup name
      ~setup:(fun () ->
        let rival = beside (read (p' ()) n') in
        (read (p ()) n (), rival))
      ~teardown:(fun (_, rival) -> stop rival)
      (fun (f, _) -> f ())
  in
  let small = (small, 4 * kib) and large = (large, gib) in
  Thumper.group "parallel" [ next_to "read-4K-beside-1G" disk_read small large ]

let config = Thumper.Config.(default |> deadline 60.)

let () =
  exit
  @@ Thumper.run ~config "rig_disk"
       [
         read_rows;
         cold_rows;
         write_rows;
         borrow_rows;
         open_rows;
         barrier_rows;
         parallel_rows;
       ]
