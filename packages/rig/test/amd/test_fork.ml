(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module A = Rig_amd
module S = Rig_amd_support
module E = S.Edge
module H = Rig_gpu_support.Host

let host r = Option.get (A.locate r).host
let address r = Option.get (A.locate r).address

let exits_0 pid =
  match Rig_support.reaping pid (fun () -> Unix.waitpid [] pid) with
  | _, WEXITED n -> equal int ~msg:"the child's exit" 0 n
  | _, (WSIGNALED n | WSTOPPED n) -> failf "the child stopped on signal %d" n

(* A child forked after the parent opened GPU 0 opens the GPU on its own and
   runs a copy. It exits 0 once its copy holds the bytes, 1 if the open failed,
   2 if the bytes differ. With no kernel driver one process holds a GPU: the
   child's open is refused, and it exits 0 then, 4 if the open succeeds. *)
let forked () =
  S.with_ @@ fun _ ->
  Rig_support.needs_fork ();
  match Unix.fork () with
  | 0 ->
      let code =
        match S.open_gpu ~word:(Rig_gpu_support.Host.word ()) with
        | Error _ when S.driverless () -> 0
        | Ok c when S.driverless () ->
            A.stop c ~fault:None;
            4
        | Error why ->
            prerr_endline why;
            1
        | Ok c ->
            let src = Option.get (A.alloc c Rig_edge.Pinned 64) in
            let dst = Option.get (A.alloc c Rig_edge.Pinned 64) in
            H.write (host src) (String.make 64 'f');
            H.write (host dst) (String.make 64 '\000');
            ignore
              (E.submit c ~v:1
                 [| E.copy ~dst:(address dst) ~src:(address src) 64 |]);
            while S.signaled c < 1 do
              A.sleep c ~seen:(S.signaled c) ~still_ms:500
            done;
            if H.read (host dst) 64 = String.make 64 'f' then 0 else 2
      in
      Unix._exit code
  | pid -> exits_0 pid

(* A child forked after the parent opened GPU 0 through the kernel driver has
   opened no GPU of its own. It exits 0 if it answers so, 1 if it answers with
   the parent's GPU. *)
let unopened () =
  if S.driverless () then skip ~reason:"no kernel driver holds the GPU" ();
  S.with_ @@ fun _ ->
  Rig_support.needs_fork ();
  is_ok ~msg:"the parent's answer" (Rig_amd_amdgpu.page_fault 0);
  match Unix.fork () with
  | 0 ->
      Unix._exit
        (match Rig_amd_amdgpu.page_fault 0 with Error _ -> 0 | Ok _ -> 1)
  | pid -> exits_0 pid

let () =
  exit
    (run "rig_amd fork"
       [
         group "fork"
           [
             test
               "a child forked after an open opens the GPU and runs work, \
                where the path lets two processes hold it"
               forked;
             test "a child forked after an open has opened no GPU" unopened;
           ];
       ])
