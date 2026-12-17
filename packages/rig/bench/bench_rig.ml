(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Submits on Polled, a driver over host memory whose queue runs when the bench
   runs it, so that a row times rig's share of a submit and little else.

   A row that does not wait runs the queue every [drain] submits, so the queue
   stays short. A replay row runs the queue once per run, before its submit:
   the device completes run N-1 while the host prepares run N, with each
   submit copying its parameters before the host writes them again. The
   floor rows time what the host's memory and the runtime cost alone, which
   bounds the rows of buffers, words and copies. *)

module B = Rig.Buffer
module Sub = Rig.Submission
module P = Rig_support.Polled
module Support = Rig_support

let strf = Printf.sprintf

external claim_3 : B.t -> B.t -> B.t -> unit = "rig_bench_claim_3" [@@noalloc]

let drain = 64
let slots = 24
let runs = 100

type dev = { d : Rig.t; p : P.t; mutable n : int }

let opened = ref 0

let dev ?transport () =
  incr opened;
  let d, p = P.open_ ?transport (strf "bench:%d" !opened) in
  { d; p; n = 0 }

let drained t =
  t.n <- t.n + 1;
  if t.n mod drain = 0 then ignore (P.run t.p)

let words d n = Array.init n (fun _ -> B.create d 8)

(* One queue part, with no work beyond the fill call: with [uses], a ref to each
   slot by that kind, which the fill does not read; with [fixed], that memory
   used. *)
let costing_sub ?(uses = [||]) ?fixed d =
  Sub.make ?fixed d [| Support.touching uses |]

(* A fill's values: no parameter bytes, which read 0. *)
let none =
  Sub.
    {
      groups = (0, 0, 0);
      threads = (0, 0, 0);
      shared = 0;
      params = Bytes.empty;
    }

(* A submission and the values each of its submits passes. *)
type work = { s : Sub.t; args : Sub.args array }

let empty_work s = { s; args = [||] }

let costing_work ?uses ?fixed d =
  { s = costing_sub ?uses ?fixed d; args = [| none |] }

(* A submit of [w] over no buffers. *)
let submit w = Rig.submit w.s ~buffers:[||] ~args:w.args
let submit_read w bs = ignore (Rig.submit w.s ~buffers:bs ~args:w.args)

(* Submits *)

(* A row's setup makes its submission and the values it submits with. *)

let empty () =
  let t = dev () in
  (t, empty_work (Sub.make t.d [||]))

let costing () =
  let t = dev () in
  (t, costing_work t.d)

let reading () =
  let t = dev () in
  (t, costing_work ~uses:(Array.make slots Sub.read) t.d, words t.d slots)

(* Buffers of another device, its last write reached, borrowed on [t]'s. *)
let foreign () =
  let t = dev () and o = dev () in
  let bs = words o.d slots in
  let w = costing_work ~uses:(Array.make slots Sub.write) o.d in
  let p = Rig.submit w.s ~buffers:bs ~args:w.args in
  ignore (P.run o.p);
  Rig.Point.wait p;
  let w = costing_work ~uses:(Array.make slots Sub.read) t.d in
  (t, w, Array.map (fun b -> Option.get (B.borrow t.d b)) bs)

(* A submission that reads host memory each of [waiters] other devices wrote
   last, so that its queue waits for a pending point of each: each submit finds
   every wait in the memory's stamps, checks it under the device's mutex and
   records it. With [transport], each other device has a word of its own, which
   the queue reads through a mapping, and a submit also checks that each wait's
   point is not done. Every [drain] submits the other devices and the queue run,
   and the other devices write their memory again. *)
let waiters = 8

type waiting = { t : dev; producers : (dev * work) array; work : work }

let rewritten w =
  for i = 0 to waiters - 1 do
    let _, work = w.producers.(i) in
    ignore (submit work)
  done

let waiting ~transport () =
  incr opened;
  let d, p = P.open_ ~waits_on:[ `Host ] (strf "bench:%d" !opened) in
  let hs = Array.init waiters (fun _ -> B.create Rig.host B.paged_from) in
  let producer h =
    let o = dev ~transport () in
    let fixed = [ (Option.get (B.borrow o.d h), Rig.Read_write) ] in
    (o, empty_work (Sub.make ~fixed o.d [||]))
  in
  let read h = (Option.get (B.borrow d h), Rig.Read) in
  let fixed = Array.to_list (Array.map read hs) in
  let w =
    {
      t = { d; p; n = 0 };
      producers = Array.map producer hs;
      work = costing_work ~fixed d;
    }
  in
  rewritten w;
  w

let waited w =
  w.t.n <- w.t.n + 1;
  if w.t.n mod drain = 0 then begin
    for i = 0 to waiters - 1 do
      let o, _ = w.producers.(i) in
      ignore (P.run o.p)
    done;
    ignore (P.run w.t.p);
    rewritten w
  end

(* Another domain submitting to the same device until the row ends, with its own
   submission. *)
let contended () =
  let t, work = costing () in
  let stop = Atomic.make false in
  let other = { t with n = 0 } and work' = costing_work t.d in
  let rival =
    Domain.spawn (fun () ->
        while not (Atomic.get stop) do
          ignore (submit work');
          drained other
        done)
  in
  (t, work, stop, rival)

(* A submission of no part whose 200 fixed buffers it reads: each submit stamps
   each, as a compiled step does its constants. *)
let fixed = 200

let fixing () =
  let t = dev () in
  let fixed =
    List.map (fun b -> (b, Rig.Read)) (Array.to_list (words t.d fixed))
  in
  (t, empty_work (Sub.make ~fixed t.d [||]))

(* The values of one launch of a group of one thread, with [params] parameter
   bytes. *)
let one_thread params =
  Sub.
    { groups = (1, 1, 1); threads = (1, 1, 1); shared = 0;
      params = Bytes.make params '\000' }

(* A launch whose 8 refs are 4 reads and 4 writes: each submit
   writes the refs' offsets into its values, as a caller does for each
   call. *)
let refs = 8

let launching () =
  let t = dev () in
  let image = Result.get_ok (Rig.Image.load t.d "functions") in
  let rs =
    Array.init refs (fun k ->
        if k < refs / 2 then Sub.read k ~at:(8 * k) else Sub.write k ~at:(8 * k))
  in
  let fn = Option.get (Rig.Image.resolve image "main") in
  let s = Sub.make t.d [| Sub.launch ~refs:rs fn ~params:(8 * refs) |] in
  (t, s, [| one_thread (8 * refs) |], words t.d refs)

(* A launch of 30 words of parameters that each call writes anew, as a caller
   of a compiled step does: 30 stores into its values and a submit. *)
let stores = 30

let storing () =
  let t = dev () in
  let image = Result.get_ok (Rig.Image.load t.d "functions") in
  let fn = Option.get (Rig.Image.resolve image "main") in
  let s = Sub.make t.d [| Sub.launch fn ~params:(4 * stores) |] in
  (t, s, [| one_thread (4 * stores) |])

(* One submission of a compiled decode block, each call writing its 4
   moving scalars into its values, as rig.program's run of a step does: 4
   stores and a submit. Its 31 launches have the parameter bytes of
   gpt-oss's decode block: the 30 launches tolk lowers it to on the Mac's
   Metal, 936 bytes, and one more at their mean rounded to whole words, 32
   bytes, since CUDA's block has 31. *)
let block_params =
  [|
    16; 40; 24; 40; 32; 48; 48; 16; 16; 24; 24; 32; 64; 32; 24; 24; 40; 16; 24;
    40; 32; 16; 16; 48; 16; 40; 24; 32; 40; 48; 32;
  |]

let moving = 4

let blocking () =
  let t = dev () in
  let image = Result.get_ok (Rig.Image.load t.d "functions") in
  let fn = Option.get (Rig.Image.resolve image "main") in
  let parts = Array.map (fun params -> Sub.launch fn ~params) block_params in
  (t, Sub.make t.d parts, Array.map one_thread block_params)

(* A library's call on a submission of two launches, with values of its own:
   its two launches' parameters stored, then a submit. Once warm, a call
   allocates nothing. *)
let pooled s args buffers =
  Bytes.set_int64_le (Array.unsafe_get args 0).Sub.params 0 0L;
  Bytes.set_int64_le (Array.unsafe_get args 1).Sub.params 0 0L;
  Rig.submit s ~buffers ~args

(* Another domain calling on the same submission until the row ends: the two
   domains submit it at once, each with values of its own. *)
let pool_contended () =
  let t = dev () in
  let image = Result.get_ok (Rig.Image.load t.d "functions") in
  let fn = Option.get (Rig.Image.resolve image "main") in
  let main = Sub.launch ~refs:[| Sub.write 0 ~at:0 |] fn ~params:8 in
  let s = Sub.make t.d [| main; main |] in
  let values () = [| one_thread 8; one_thread 8 |] in
  let stop = Atomic.make false and other = { t with n = 0 } in
  let rival =
    Domain.spawn (fun () ->
        let buffers = [| B.create t.d 8 |] and args = values () in
        while not (Atomic.get stop) do
          ignore (pooled s args buffers);
          drained other
        done)
  in
  (t, s, values (), [| B.create t.d 8 |], stop, rival)

(* A submission of 4096 parts on two queues: copies between views of 16
   allocations and fills that read one slot and write another, every part
   reading 4 fixed buffers. Making it places and orders each part. *)
let many = 4096

let making () =
  let t = dev () in
  let allocs = Array.init 16 (fun _ -> B.create t.d 256) in
  let view k =
    B.view allocs.(k mod 16) ~first:(64 * (k / 16 mod 4)) ~length:64
  in
  let part k =
    if k mod 2 = 0 then
      Sub.(copy ~src:(Buffer (view k)) ~dst:(Buffer (view (k + 1))))
    else
      Sub.fill
        ~refs:[| Sub.read (k mod 8) ~at:0; Sub.write ((k + 3) mod 8) ~at:8 |]
        Support.noop ~params:16
  in
  let fixed = List.map (fun b -> (b, Rig.Read)) (Array.to_list (words t.d 4)) in
  (t, Array.init many part, fixed)

(* A submission of 65,536 copies of 16 bytes, copy [k] from bytes [16 k] on of
   one buffer into the same bytes of another, as a strided copy makes: making
   it orders each part against the others on the copy engine. *)
let copies = 65536

let copying () =
  let t = dev () in
  let src = B.create t.d (16 * copies) and dst = B.create t.d (16 * copies) in
  let part k =
    let view b = B.view b ~first:(16 * k) ~length:16 in
    Sub.(copy ~src:(Buffer (view src)) ~dst:(Buffer (view dst)))
  in
  (t, Array.init copies part)

let submit_rows =
  let row name setup f = Thumper.bench_with_setup ~setup name f in
  Thumper.group "submit/polled"
    [
      row "empty" empty (fun (t, w) ->
          let p = submit w in
          ignore (P.run t.p);
          Rig.Point.wait p);
      row "cost" costing (fun (t, w) ->
          ignore (submit w);
          drained t);
      row "slots-24" reading (fun (t, w, bs) ->
          submit_read w bs;
          drained t);
      row "foreign-24" foreign (fun (t, w, bs) ->
          submit_read w bs;
          drained t);
      row "fixed-200" fixing (fun (t, w) ->
          ignore (submit w);
          drained t);
      row "waits-8" (waiting ~transport:false) (fun w ->
          ignore (submit w.work);
          waited w);
      row "waits-8-mapped" (waiting ~transport:true) (fun w ->
          ignore (submit w.work);
          waited w);
      row "make-4096" making (fun (t, parts, fixed) ->
          ignore (Sub.make ~fixed t.d parts));
      row "make-copies-64K" copying (fun (t, parts) ->
          ignore (Sub.make t.d parts));
      row "launch-refs-8" launching (fun (t, s, args, buffers) ->
          let params = (Array.unsafe_get args 0).Sub.params in
          for k = 0 to refs - 1 do
            Bytes.set_int64_le params (8 * k) 0L
          done;
          ignore (Rig.submit s ~buffers ~args);
          drained t);
      row "stores-30" storing (fun (t, s, args) ->
          let params = (Array.unsafe_get args 0).Sub.params in
          for k = 0 to stores - 1 do
            Bytes.set_int32_le params (4 * k) (Int32.of_int k)
          done;
          ignore (Rig.submit s ~buffers:[||] ~args);
          drained t);
      row "block-31" blocking (fun (t, s, args) ->
          for k = 0 to moving - 1 do
            Bytes.set_int32_le args.(k).Sub.params
              (block_params.(k) - 4)
              (Int32.of_int t.n)
          done;
          ignore (Rig.submit s ~buffers:[||] ~args);
          drained t);
      Thumper.bench_with_setup ~setup:contended
        ~teardown:(fun (_, _, stop, rival) ->
          Atomic.set stop true;
          Domain.join rival)
        "two-domains"
        (fun (t, w, _, _) ->
          ignore (submit w);
          drained t);
      Thumper.bench_with_setup ~setup:pool_contended
        ~teardown:(fun (_, _, _, _, stop, rival) ->
          Atomic.set stop true;
          Domain.join rival)
        "pool-two-domains"
        (fun (t, s, args, buffers, _, _) ->
          ignore (pooled s args buffers);
          drained t);
    ]

(* Replays *)

type copy = { work : work; buffers : B.t array }

type replay = { t : dev; copies : copy array }

(* Two copies of a step over [slots] parameters: each reads them, writes its
   output through its parameters, which the host rewrites before each
   run. *)
let replaying () =
  let t = dev () in
  let params = words t.d slots in
  let copy () =
    (* poke stores at its first ref; the others name the parameters it reads. *)
    let refs =
      Array.append
        [| Sub.write slots ~at:0 |]
        (Array.init slots (fun k -> Sub.read k ~at:(16 + (8 * k))))
    in
    let bytes = 16 + (8 * slots) in
    let part = Sub.fill ~refs Support.poke ~params:bytes in
    let s = Sub.make t.d [| part |] in
    let args = [| { none with Sub.params = Bytes.make bytes '\000' } |] in
    let buffers = Array.append params [| B.create t.d 8 |] in
    { work = { s; args }; buffers }
  in
  { t; copies = [| copy (); copy () |] }

let run r =
  let c = r.copies.(r.t.n land 1) in
  r.t.n <- r.t.n + 1;
  ignore (P.run r.t.p);
  let params = (Array.unsafe_get c.work.args 0).Sub.params in
  Bytes.set_int64_le params 0 0L;
  Bytes.set_int64_le params 8 (Int64.of_int r.t.n);
  Rig.submit c.work.s ~buffers:c.buffers ~args:c.work.args

let replay_rows =
  Thumper.group "replay/polled"
    [
      Thumper.bench_with_setup ~setup:replaying "params-24" (fun r ->
          ignore (run r));
      Thumper.bench_with_setup ~setup:replaying "pipelined-100" (fun r ->
          for _ = 1 to runs - 1 do
            ignore (run r)
          done;
          let last = run r in
          ignore (P.run r.t.p);
          Rig.Point.wait last);
    ]

(* Memory *)

let kib = 1024
let mib = 1024 * kib

(* The bytes of a large copy or blit: the host's copy releases the runtime
   from 64 KiB, as for any larger one, and its two buffers fit the
   last-level cache with room. A copy past that cache is bound by the
   memory bus every process on the host shares, and lands on levels up to
   30% apart from one run to the next. *)
let large_bytes = 4 * mib

let memory () =
  incr opened;
  Result.get_ok (Rig.software (strf "memory:%d" !opened))

let host n = B.create Rig.host n

(* [n] bytes of host memory, written. Pages never written all map one page
   of zeros, from which a copy of 64 KiB reads about ten times slower than
   from written memory on fudge, and whether an allocation gets such pages
   depends on what the heap held before. *)
let host_written n =
  let b = host n in
  B.fill b 'w';
  b

let chars n = Bigarray.Array1.create Bigarray.char Bigarray.c_layout n

(* [n] bytes of a bigarray, written, as [host_written] writes its memory. *)
let written_chars n =
  let a = chars n in
  Bigarray.Array1.fill a 'w';
  a

(* Buffers of [d] whose last write, a submission of [d], is reached. *)
let written d n =
  let bs = Array.init n (fun _ -> B.create d 8) in
  let w = costing_work ~uses:(Array.make n Sub.write) d in
  let p = Rig.submit w.s ~buffers:bs ~args:w.args in
  Rig.Point.wait p;
  bs

(* Host memory that two software devices wrote through borrows, each write
   reached. *)
let written_twice () =
  let b = host 8 in
  let write d =
    let w = costing_work ~uses:[| Sub.write |] d in
    let bd = Option.get (B.borrow d b) in
    Rig.Point.wait (Rig.submit w.s ~buffers:[| bd |] ~args:w.args)
  in
  write (memory ());
  write (memory ());
  b

let row name setup f = Thumper.bench_with_setup ~setup name f
let create d n () = ignore (B.create d n)

(* [n] other domains creating host buffers of 16 bytes until [stop_rivals], as a
   program making small results on [n + 1] domains: each buffer reserves, counts
   and returns its bytes on the host's own counters. *)
let rivals n =
  let stop = Atomic.make false in
  let rival () =
    while not (Atomic.get stop) do
      create Rig.host 16 ()
    done
  in
  (stop, List.init n (fun _ -> Domain.spawn rival))

let stop_rivals (stop, ds) =
  Atomic.set stop true;
  List.iter Domain.join ds

(* The creates of one call of the eight-domain row. A minor collection stops
   every domain and finalises each one's dead buffers, and on eight domains one
   comes about every thousand creates of each: a call of this many spans
   several, so each sample holds its share of them, where a sample of a thousand
   single creates held one or none. *)
let creates = 8192

(* A software device beside 6M words of OCaml structure live, 2M references and
   the array holding them: a step that keeps its model's structure. *)
let beside_heap () = (memory (), Array.init (2 * mib) (fun i -> ref i))

(* Drops a sample in the drop row. *)
let drops = 64

let buffer_rows =
  Thumper.group "buffer"
    [
      Thumper.bench "host-create-16" (create Rig.host 16);
      Thumper.bench_with_setup "host-create-16-x8192-8-domains"
        ~setup:(fun () -> rivals 7)
        ~teardown:stop_rivals
        (fun _ ->
          for _ = 1 to creates do
            create Rig.host 16 ()
          done);
      Thumper.bench "host-create-1M" (create Rig.host mib);
      row "memory-create-cached-4K" memory (fun d -> create d (4 * kib) ());
      (* Results of 4 MiB dropped beside that heap. Below the collector's bound,
         each starts in the minor heap and returns at a minor collection, its
         birth bringing an eighth of its share of a major cycle; from the major
         heap it would bring its whole share, part of a marking of the heap,
         every call. A sample makes [drops], so each sample holds its share of
         the cycles they bring; with one a sample, some samples hold a whole
         cycle and others none. *)
      row (strf "memory-drop-4M-x%d/heap-6M-words" drops) beside_heap
        (fun (d, _) ->
          for _ = 1 to drops do
            create d (4 * mib) ()
          done);
      (* A software device's borrow of another's memory, dropped: a borrow
         that holds no mapping, as nx's placements and a compiled run's
         copies make. *)
      row "borrow-software"
        (fun () -> (memory (), B.create (memory ()) 64))
        (fun (d, b) -> ignore (B.borrow d b));
      (* A device's borrow of its own buffer, never used: most of its cost is
         the checks that no device lost the memory. *)
      row "borrow-own"
        (fun () ->
          let d = memory () in
          (d, B.create d 64))
        (fun (d, b) -> ignore (B.borrow d b));
      row "wait-reached-24"
        (fun () -> written (memory ()) slots)
        (fun bs ->
          for i = 0 to slots - 1 do
            B.wait (Array.unsafe_get bs i) Rig.Read_write
          done);
      row "wait-written-2-devices" written_twice (fun b -> B.wait b Rig.Read);
      (* A view of 64 MiB a software device holds, read by the host directly:
         the view paces no collection. *)
      Thumper.bench_with_setup
        ~metrics:Thumper.Metric.[ wall_time; alloc_words; major_collections ]
        ~setup:(fun () -> B.create (memory ()) (64 * mib))
        "read-64M"
        (fun b -> B.read b Bigarray.char ignore);
      row "blit-from-string-4K"
        (fun () -> (String.make (4 * kib) 's', host (4 * kib)))
        (fun (s, b) -> B.blit_from_string s 0 b 0 (4 * kib));
      row "blit-to-bytes-4M"
        (fun () -> (host_written large_bytes, Bytes.create large_bytes))
        (fun (b, s) -> B.blit_to_bytes b 0 s 0 large_bytes);
    ]

let claim_rows =
  Thumper.group "claim"
    [
      (* A take of one buffer, the call an operation makes for the operand it
         writes over, each of the buffer the last take gave. *)
      row "take-1"
        (fun () -> ref (host 16))
        (fun r ->
          match B.take ~why:"taken" [ !r ] with
          | Some [ b ] -> r := b
          | _ -> invalid_arg "take-1: refused");
      (* A take of an operation's three operands, whole or not at all. *)
      row "take-3"
        (fun () -> ref [ host 16; host 16; host 16 ])
        (fun r ->
          match B.take ~why:"taken" !r with
          | Some bs -> r := bs
          | None -> invalid_arg "take-3: refused");
      (* A keep for the length of one call, as a library keeps the buffers it
         reads over a call: a token the collector finalises and a record. *)
      row "keep-release-1"
        (fun () -> host 16)
        (fun b -> B.release (B.keep [ b ]));
      (* A share of memory already shared, as a library makes on each value it
         hands out over the same memory. *)
      row "share-shared"
        (fun () ->
          let b = host 16 in
          B.share b;
          b)
        B.share;
      row "c-read-release-3"
        (fun () -> (host 16, host 16, host 16))
        (fun (a, b, c) -> claim_3 a b c);
    ]

(* A device whose memory the host does not address: a copy between it and the
   host goes through the host's staging memory. *)
let unaddressed () =
  incr opened;
  fst (P.open_ ~host_visible:false (strf "bench:%d" !opened))

(* A staged copy of [n] bytes after [closed] other devices copied through the
   host's staging memory and were closed: the staging memory's records follow
   the devices still open. *)
let staged ~closed n () =
  for _ = 1 to closed do
    let d = unaddressed () in
    B.copy ~src:(B.create Rig.host n) ~dst:(B.create d n);
    Rig.close d
  done;
  (host_written n, B.create (unaddressed ()) n)

(* [n] bytes of host memory, written, borrowed on [d]: a copy on [d]'s queue
   reads memory the host pages only through a borrow on [d]. *)
let borrowed d n = Option.get (B.borrow d (host_written n))

let copy_rows =
  (* [n] bytes of [d]'s memory written, as [host_written] writes, and [n]
     more to copy them into. *)
  let pair d n () =
    let src = B.create d n in
    B.fill src 'w';
    (src, B.create d n)
  in
  let copy (src, dst) = B.copy ~src ~dst in
  Thumper.group "copy"
    [
      row "host-4K" (pair Rig.host (4 * kib)) copy;
      row "host-4M"
        (fun () -> (host_written large_bytes, host large_bytes))
        copy;
      row "memory-4K" (fun () -> pair (memory ()) (4 * kib) ()) copy;
      row "queue-64K"
        (fun () ->
          let d = unaddressed () in
          (borrowed d (64 * kib), B.create d (64 * kib)))
        copy;
      (* Another domain copying on the same device until the row ends: both
         submit the device's one copier at once. *)
      Thumper.bench_with_setup
        ~setup:(fun () ->
          let d = unaddressed () in
          let stop = Atomic.make false in
          let rival =
            Domain.spawn (fun () ->
                let src = borrowed d (64 * kib)
                and dst = B.create d (64 * kib) in
                while not (Atomic.get stop) do
                  B.copy ~src ~dst
                done)
          in
          ((borrowed d (64 * kib), B.create d (64 * kib)), stop, rival))
        ~teardown:(fun (_, stop, rival) ->
          Atomic.set stop true;
          Domain.join rival)
        "queue-64K-two-domains"
        (fun (ends, _, _) -> copy ends);
      row "staged-4K" (staged ~closed:0 (4 * kib)) copy;
      row "staged-4K/after-1024-closed" (staged ~closed:1024 (4 * kib)) copy;
      (* Another domain copying through the host's staging memory until the row
         ends, to its own buffer on the same device: both take halves at
         once. *)
      Thumper.bench_with_setup
        ~setup:(fun () ->
          let d = unaddressed () in
          let stop = Atomic.make false in
          let rival =
            Domain.spawn (fun () ->
                let src = host_written (4 * kib)
                and dst = B.create d (4 * kib) in
                while not (Atomic.get stop) do
                  B.copy ~src ~dst
                done)
          in
          ((host_written (4 * kib), B.create d (4 * kib)), stop, rival))
        ~teardown:(fun (_, stop, rival) ->
          Atomic.set stop true;
          Domain.join rival)
        "staged-4K-two-domains"
        (fun (ends, _, _) -> copy ends);
      (* Eight small copies from the host through its staging memory to one
         device, queued one after the other and waited for once: the host
         writes each piece without waiting for the device. *)
      row "queued/host-to-device-8x4K"
        (fun () ->
          let d = unaddressed () in
          Array.init 8 (fun _ ->
              (host_written (4 * kib), B.create d (4 * kib))))
        (fun ends ->
          let last = ref None in
          Array.iter
            (fun (src, dst) ->
              last := Some (B.submit_copy ~src ~dst [| B.row (4 * kib) |]))
            ends;
          Option.iter Rig.Point.wait !last);
    ]

(* A collection hands the memory of 1,000 dropped buffers back, and the next
   create drains it into the device's cache. *)
let dropped = 1000

let collect_releases d =
  for _ = 1 to 3 do
    Gc.full_major ();
    ignore (Sys.opaque_identity (B.create d 0))
  done

let[@inline never] warm_allocations d =
  ignore (Sys.opaque_identity (Array.init 128 (fun _ -> B.create d (4 * kib))))

let[@inline never] pending_buffers d n =
  let buffers = Array.init n (fun _ -> B.create d 64) in
  let w = costing_work ~uses:[| Sub.write |] d in
  Array.iter (fun b -> submit_read w [| b |]) buffers

let[@inline never] pending_kept d n =
  for _ = 1 to n do
    ignore (submit (empty_work (Sub.make ~keep:(Bytes.create 64) d [||])))
  done

let[@inline never] pending_images d n =
  let images =
    Array.init n (fun _ -> Result.get_ok (Rig.Image.load d "functions"))
  in
  ignore (submit (empty_work (Sub.make d [||])));
  ignore (Sys.opaque_identity images)

(* Every measured create faces the same pending population. Setup warms reusable
   4 KiB memory before dropping the other objects; only teardown runs their
   work. The collector may recycle measured allocations in between. *)
let pending populate n () =
  incr opened;
  let d, p = P.open_ ~capacity:(n + drain) (strf "drain:%d" !opened) in
  warm_allocations d;
  collect_releases d;
  populate d n;
  collect_releases d;
  { d; p; n = P.queued p }

let completed populate n () =
  let t = pending populate n () in
  ignore (P.run t.p);
  collect_releases t.d;
  { t with n = 0 }

let closed_devices n () =
  for _ = 1 to n do
    let t = dev () in
    Rig.close t.d
  done;
  pending pending_buffers 0 ()

let finish_pending t =
  if P.queued t.p <> t.n then failwith "drain: the pending population changed";
  ignore (P.run t.p);
  collect_releases t.d;
  Rig.close t.d

(* The frees that one mask of a drain covers. *)
let batch = 64

(* Frees [t]'s cache of [batch] buffers while its work runs, which defers
   each free until the work is done, then runs the work: the create after
   drains the frees under one mask, and masks once more to find none
   left. *)
let deferred_frees (t, w) =
  let bs = Array.init batch (fun _ -> B.create t.d (4 * kib)) in
  ignore (submit w);
  Array.iter (fun b -> ignore (B.free b : bool)) bs;
  Rig.free_cache t.d;
  ignore (P.run t.p);
  B.create t.d (4 * kib)

let drain_rows =
  let allocation name setup =
    Thumper.bench_with_setup ~setup ~teardown:finish_pending name (fun t ->
        B.create t.d (4 * kib))
  in
  Thumper.group "drain"
    [
      row "dropped-1000" memory (fun d ->
          for _ = 1 to dropped do
            create d (4 * kib) ()
          done;
          Gc.full_major ();
          create d (4 * kib) ());
      (* The same, then [free_cache] frees the 1,000 cached buffers of one
         size, each taken from the head of its size's list. *)
      row "free-cache-1000" memory (fun d ->
          for _ = 1 to dropped do
            create d (4 * kib) ()
          done;
          Gc.full_major ();
          create d (4 * kib) ();
          Rig.free_cache d);
      row "deferred-frees-64" empty deferred_frees;
      allocation "allocate-4K/pending-0" (pending pending_buffers 0);
      allocation "allocate-4K/pending-buffers-64" (pending pending_buffers 64);
      allocation "allocate-4K/pending-buffers-1024"
        (pending pending_buffers 1024);
      allocation "allocate-4K/completed-buffers-1024"
        (completed pending_buffers 1024);
      allocation "allocate-4K/pending-kept-64" (pending pending_kept 64);
      allocation "allocate-4K/pending-kept-1024" (pending pending_kept 1024);
      allocation "allocate-4K/completed-kept-1024"
        (completed pending_kept 1024);
      allocation "allocate-4K/pending-images-64" (pending pending_images 64);
      allocation "allocate-4K/pending-images-1024" (pending pending_images 1024);
      allocation "allocate-4K/completed-images-1024"
        (completed pending_images 1024);
      allocation "allocate-4K/closed-devices-64" (closed_devices 64);
      allocation "allocate-4K/closed-devices-1024" (closed_devices 1024);
    ]

(* [among] software devices open: an open of one of their names answers its
   device, at a cost that does not grow with the others. *)
let among = 4096

let open_among () =
  List.init among (fun k ->
      Result.get_ok (Rig.software (strf "bench:among:%d" k)))

(* An open of a software device, one submit, and its close: a closed device's
   slot goes to the next open, so a run makes as many opens as it likes at
   one cost. *)
let device_rows =
  Thumper.group "device"
    [
      Thumper.bench "open-close-memory" (fun () ->
          let d = Result.get_ok (Rig.software "bench:open-close") in
          ignore (Rig.submit (Sub.make d [||]) ~buffers:[||] ~args:[||]);
          Rig.close d);
      Thumper.bench_with_setup ~setup:open_among ~teardown:(List.iter Rig.close)
        "open-again/among-4096" (fun _ ->
          ignore (Rig.software "bench:among:0"));
    ]

let wait_rows =
  Thumper.group "wait/memory"
    [
      row "reached"
        (fun () -> submit (empty_work (Sub.make (memory ()) [||])))
        Rig.Point.wait;
    ]

(* A host buffer of 64 MiB collected: the end of the cycle returns it, being
   more than the cache keeps. *)
(* A host buffer of 64 KiB taken and dropped; the minor collection hands its
   memory back to the cache, from which the next take comes. *)
let take () =
  create Rig.host (64 * kib) ();
  Gc.minor ()

(* The host cache holding [others] buffers of other sizes, 68 KiB to 464 KiB, 26
   MiB in all, under the cache's floor: a take walks only its own size's. *)
let others = 100

let caching () =
  let keep = List.init others (fun i -> host ((17 + i) * 4 * kib)) in
  ignore (Sys.opaque_identity keep);
  Gc.full_major ()

(* Eight host buffers of 8 MiB held at once, a word of each 4 KiB written, then
   dropped: 64 MiB a round, past the cache's floor. The collector frees a
   round's buffers while the next rounds run, which take them from the cache
   rather than fault fresh pages in. *)
let round () =
  let bs = Array.init 8 (fun _ -> host (8 * mib)) in
  Array.iter
    (fun b ->
      let a = Support.Reader.host b in
      for i = 0 to (8 * mib / (4 * kib)) - 1 do
        Support.store (a + (i * 4 * kib)) i
      done)
    bs

(* A 4 MiB host buffer written whole and dropped, as a result is: what the
   collector's pace decides, a major cycle per result or one per several,
   and its memory found in the caches or not. *)
let result () = B.fill (host (4 * mib)) '\001'

let heap_rows =
  Thumper.group "heap"
    [
      Thumper.bench "trim-64M" (fun () ->
          create Rig.host (64 * mib) ();
          Gc.full_major ());
      Thumper.bench "take-64K" take;
      row "take-64K-cached-100" caching take;
      Thumper.bench "reuse-8M-x8" round;
      Thumper.bench "fill-4M-dropped" result;
    ]

let memory_floor_rows =
  (* A word of host memory, beside the buffer that holds it. *)
  let word () =
    let b = host 8 in
    (b, Support.Reader.host b)
  in
  let blit (src, dst) = Bigarray.Array1.blit src dst in
  let chars2 n () = (written_chars n, chars n) in
  (* A copy of [block-31]'s values into their blocks: 1,960 bytes from one
     buffer per launch, a 32-byte header and the parameters each, at the
     offsets of rig's block layout, a header and twice the parameters
     rounded up to 16 bytes apart. *)
  let blocks () =
    let srcs = Array.map (fun p -> Bytes.make (32 + p) 'w') block_params in
    let at = Array.make (Array.length block_params) 0 in
    for k = 1 to Array.length at - 1 do
      let p = block_params.(k - 1) in
      at.(k) <- at.(k - 1) + 32 + (2 * ((p + 15) land -16))
    done;
    let last = Array.length at - 1 in
    let bytes = at.(last) + Bytes.length srcs.(last) in
    (srcs, at, Bytes.create bytes)
  in
  [
    Thumper.bench "bigarray-create-16" (fun () -> chars 16);
    Thumper.bench "bigarray-create-1M" (fun () -> chars mib);
    row "word-load" word (fun (_, a) -> Support.load a);
    row "word-load-24" word (fun (_, a) ->
        for _ = 1 to slots do
          ignore (Support.load a)
        done);
    row "atomic-cas-2"
      (fun () -> Atomic.make 0)
      (fun a ->
        ignore (Atomic.compare_and_set a 0 1);
        ignore (Atomic.compare_and_set a 1 0));
    row "memcpy-4K" (chars2 (4 * kib)) blit;
    row "memcpy-block-31" blocks (fun (srcs, at, dst) ->
        for k = 0 to Array.length srcs - 1 do
          let src = Array.unsafe_get srcs k in
          Bytes.blit src 0 dst (Array.unsafe_get at k) (Bytes.length src)
        done);
    row "memcpy-4M"
      (fun () -> (written_chars large_bytes, chars large_bytes))
      blit;
    Thumper.bench "bigarray-dropped-1000" (fun () ->
        for _ = 1 to dropped do
          ignore (chars (4 * kib))
        done;
        Gc.full_major ();
        chars (4 * kib));
    Thumper.bench "bigarray-collected-64M" (fun () ->
        ignore (chars (64 * mib));
        Gc.full_major ());
  ]

let floor_rows =
  Thumper.group "floor"
    (Thumper.bench_with_setup ~setup:Mutex.create "mutex-section" (fun m ->
         Mutex.lock m;
         Mutex.unlock m)
    :: memory_floor_rows)

let () =
  exit
  @@ Thumper.run "rig"
       [
         submit_rows;
         replay_rows;
         buffer_rows;
         claim_rows;
         copy_rows;
         drain_rows;
         device_rows;
         wait_rows;
         heap_rows;
         floor_rows;
       ]
