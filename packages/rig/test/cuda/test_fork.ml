(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A separate process: OCaml forbids fork after a Domain has run. *)

open Windtrap
module C = Rig_cuda
module S = Rig_cuda_support

module B = Rig.Buffer
module H = Rig_gpu_support.Host
module Sub = Rig.Submission

(* A submission of [n] launches of fixtures/launch.ptx's [ids], loaded on
   [d] for it, and its values: launch [j] runs one thread, which stores
   [j + 1] into word [j] of the submit's buffer. The submission keeps the
   image. *)
let[@inline never] stored d n =
  let image = require_ok (Rig.Image.load d (S.fixture "launch.ptx")) in
  let fn = Option.get (Rig.Image.resolve image "ids") in
  let refs = [| Sub.write 0 ~at:0 |] in
  let s = Sub.make d (Array.init n (fun _ -> Sub.launch ~refs fn ~params:24)) in
  let values j =
    let params = Bytes.make 24 '\000' in
    Bytes.set_int64_le params 0 (Int64.of_int (4 * j));
    Bytes.set_int64_le params 8 (Int64.of_int (j + 1));
    Sub.{ groups = (1, 1, 1); threads = (1, 1, 1); shared = 0; params }
  in
  (s, Array.init n values)

(* The parent plays an image's 33 launches twice, the second time through the
   graph that play made, then forks. The child, whose device is lost, drops the
   image and the submission, collects them and closes the device: an unload or a
   stop there would call CUDA through the parent's driver files, which may crash
   or hang the child or break the parent's graph. The parent's graph then plays
   the launches again. *)
let inherited_graphs () =
  if Sys.win32 then skip ~reason:"Windows has no fork" ();
  S.with_ @@ fun { d; g } ->
  let n = 33 in
  let s = ref (Some (stored d n)) in
  let out = B.create ~memory:Pinned d (4 * n) in
  let play msg =
    H.write (H.at out) (String.make (4 * n) '\000');
    let played, plain = C.replays g in
    let sub, args = Option.get !s in
    Rig.Point.wait (Rig.submit sub ~buffers:[| out |] ~args);
    let played', plain' = C.replays g in
    equal (list int) ~msg:(msg ^ ", words")
      (List.init n (fun j -> j + 1))
      (List.init n (fun j -> H.get32 (H.at out + (4 * j))));
    (played' - played, plain' - plain)
  in
  let graphed msg =
    equal (pair int int)
      ~msg:(msg ^ ", runs played and plain launches")
      (1, 0) (play msg)
  in
  ignore (play "the first play" : int * int);
  graphed "before the fork";
  Rig_support.needs_fork ();
  match Unix.fork () with
  | 0 ->
      s := None;
      Gc.full_major ();
      let m = Result.get_ok (Rig.software "fork:child-collection") in
      ignore (B.create m 0);
      let why = Rig.lost d in
      Rig.close d;
      Unix._exit (match why with Some "forked" -> 0 | _ -> 1)
  | pid ->
      (match Rig_support.reaping pid (fun () -> Unix.waitpid [] pid) with
      | _, WEXITED n -> equal int ~msg:"the child's exit" 0 n
      | _, (WSIGNALED n | WSTOPPED n) ->
          failf "the child stopped on signal %d" n);
      graphed "after the child's exit"

(* rig's array of words, which an open registered with CUDA, stays the
   child's: a device the child opens takes a slot of it, and its work's
   value reaches the word. The CUDA device the child inherited is lost. *)
let words_in_child () =
  if Sys.win32 then skip ~reason:"Windows has no fork" ();
  S.with_ @@ fun { d; _ } ->
  Rig_support.needs_fork ();
  match Unix.fork () with
  | 0 ->
      let m = Result.get_ok (Rig.software "fork:child-memory") in
      let empty = Rig.Submission.make m [||] in
      let p = Rig.submit empty ~buffers:[||] ~args:[||] in
      Rig.Point.wait p;
      Unix._exit
        (match Rig.lost d with
        | Some "forked" when Rig.signaled m = Rig.Point.value p -> 0
        | _ -> 1)
  | pid -> (
      match Rig_support.reaping pid (fun () -> Unix.waitpid [] pid) with
      | _, WEXITED n -> equal int ~msg:"the child's exit" 0 n
      | _, (WSIGNALED n | WSTOPPED n) ->
          failf "the child stopped on signal %d" n)

(* A child whose parent started CUDA is refused each call that would start it,
   with the reason. *)
let refused_in_child () =
  S.with_ @@ fun _ ->
  let answer what = function Ok _ -> what ^ ": Ok" | Error why -> why in
  let refusal =
    "CUDA started before this process was forked, and a forked child cannot \
     use it; fork before the first call of CUDA"
  in
  equal (list string)
    [ refusal; refusal; refusal ]
    (Rig_support.in_child (fun () ->
         [
           answer "count" (C.count ());
           answer "buses" (C.buses ());
           answer "the open" (Rig_gpu_support.opened (C.gpu 0));
         ]))

let () =
  exit
    (run "rig_cuda.fork"
       [
         test "a child calls no CUDA for the graph it inherited"
           inherited_graphs;
         test "a child's devices use rig's array of words" words_in_child;
         test "a child is refused CUDA, which its parent started"
           refused_in_child;
       ])
