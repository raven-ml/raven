(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Loading and launching host code. A load of affine.c, about 100 bytes of code,
   that no image holds; a load of linked.c, which adds a lookup in the process;
   a load of many.c, 2,000 relocations; and a load of affine.c while an image
   holds it, which finds that image's link. A launch of an empty kernel, on the
   host, on a software device and over one group per worker; 64 of them in turn
   and at once; two submissions of 64 with parameters and buffers, submitted in
   turn; and a compute-bound kernel over 4 Mi floats, in 4 groups per
   worker, then over 64 Ki floats at once with 512 launches of a few. *)

module B = Rig.Buffer
module Sub = Rig.Submission
module S = Rig_host_support

(* The host suite's code; that which other suites also run lives in
   test/fixtures. *)
let obj f =
  match f with
  | "affine" -> S.fixture ~dir:"../../test/fixtures" f
  | _ -> S.fixture ~dir:"../../test/host/fixtures" f

let load o =
  match Rig.Image.load Rig.host o with Ok i -> i | Error e -> failwith e

(* A load of [o] as an object of its own at each call, so that no image's
   link serves it. Its copy of [o] adds a fraction of the load. *)
let fresh o () = load (S.fresh o)
let workers = S.workers ()

let load_rows =
  let affine = obj "affine" and linked = obj "linked" and many = obj "many" in
  Thumper.group "load"
    [
      Thumper.bench "affine" (fresh affine);
      Thumper.bench "linked" (fresh linked);
      Thumper.bench "many-relocations" (fresh many);
      Thumper.bench_with_setup "affine-held"
        ~setup:(fun () -> load affine)
        (fun _ -> load affine);
    ]

(* A launch of [image]'s [f] and its values: [groups] groups of [threads]
   threads, with [params] bytes that [set] writes. *)
let part ?(refs = [||]) ?(params = 0) ?(set = ignore) image f ~groups ~threads =
  let fn = Option.get (Rig.Image.resolve image f) in
  let b = Bytes.make params '\000' in
  set b;
  let args =
    Sub.
      {
        groups = (groups, 1, 1);
        threads = (threads, 1, 1);
        shared = 0;
        params = b;
      }
  in
  (Sub.launch ~refs fn ~params, args)

(* A submission of that launch alone on [device] (defaults to the host). *)
let launch ?(device = Rig.host) ?refs ?params ?set image f ~groups ~threads =
  let launch, args = part ?refs ?params ?set image f ~groups ~threads in
  (Sub.make device [| launch |], [| args |])

let submit (s, args) buffers () =
  ignore (Rig.submit s ~buffers ~args : Rig.Point.t)

(* A submission of one launch of empty.c on a software device, opened in the
   measuring worker: a device opened before the fork is lost in it. *)
let software_empty () =
  let d = Result.get_ok (Rig.software "bench-software") in
  match Rig.Image.load d (obj "empty") with
  | Ok image -> launch ~device:d image "empty" ~groups:1 ~threads:1
  | Error e -> failwith e

let launch_rows =
  let empty = load (obj "empty") in
  let one = launch empty "empty" ~groups:1 ~threads:1
  and all = launch empty "empty" ~groups:workers ~threads:1 in
  let launch, args = part empty "empty" ~groups:1 ~threads:1 in
  let launches = Array.make 64 launch and args = Array.make 64 args in
  let apart = (Sub.make Rig.host launches, args)
  and at_once = (Sub.make Rig.host [| Sub.at_once ~workers launches |], args) in
  (* Two submissions of 64 launches of what a compiled kernel passes, 40 bytes
     of parameters, four of them buffers, one written, each submitted in
     turn, as a compiled program's steps are. *)
  let buffers = Array.init 4 (fun _ -> B.of_bigarray (S.words 8)) in
  let refs =
    Sub.[| read 0 ~at:0; read 1 ~at:8; read 2 ~at:16; write 3 ~at:24 |]
  in
  let launch, args = part ~refs ~params:40 empty "empty" ~groups:1 ~threads:1 in
  let compiled () =
    (Sub.make Rig.host (Array.make 64 launch), Array.make 64 args)
  in
  let first = compiled () and second = compiled () in
  let in_turn () =
    submit first buffers ();
    submit second buffers ()
  in
  Thumper.group "launch"
    [
      Thumper.bench "empty" (submit one [||]);
      Thumper.bench_with_setup "software-empty" ~setup:software_empty
        (fun l -> submit l [||] ());
      Thumper.bench "workers-empty" (submit all [||]);
      Thumper.bench "apart-64" (submit apart [||]);
      Thumper.bench "in-turn-2x64" in_turn;
      Thumper.bench "at-once-64" (submit at_once [||]);
    ]

let scale_rows =
  let n = 4 * 1024 * 1024 in
  let image = load (obj "scale") in
  let x = Bigarray.(Array1.create float32 c_layout n) in
  Bigarray.Array1.fill x 1.;
  let buffers = [| B.of_bigarray x |] in
  let groups = 4 * workers in
  (* The scaling of [length] floats from the [first]. *)
  let scale ~first ~groups length =
    let set b =
      Bytes.set_int64_le b 0 (Int64.of_int (4 * first));
      Bytes.set_int64_le b 8 (Int64.of_int length)
    in
    let threads = (length + groups - 1) / groups in
    let refs = Sub.[| write 0 ~at:0 |] in
    part image "scale" ~refs ~params:16 ~set ~groups ~threads
  in
  let whole, args = scale ~first:0 ~groups n in
  let uneven =
    Array.init 513 (fun i ->
        if i < 512 then scale ~first:(i * 16) ~groups:1 16
        else scale ~first:8192 ~groups 65536)
  in
  let at_once = Sub.at_once ~workers (Array.map fst uneven) in
  Thumper.group "split"
    [
      Thumper.bench "scale-4Mi"
        (submit (Sub.make Rig.host [| whole |], [| args |]) buffers);
      Thumper.bench "one-large-among-512"
        (submit (Sub.make Rig.host [| at_once |], Array.map snd uneven) buffers);
    ]

let () =
  exit (Thumper.run "rig_host" [ load_rows; launch_rows; scale_rows ])
