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

(* A copy through [c]: 0 once it holds the bytes, 2 if they differ. *)
let copy c =
  let src = Option.get (A.alloc c Rig_edge.Pinned 64) in
  let dst = Option.get (A.alloc c Rig_edge.Pinned 64) in
  H.write (host src) (String.make 64 'f');
  H.write (host dst) (String.make 64 '\000');
  ignore (E.submit c ~v:1 [| E.copy ~dst:(address dst) ~src:(address src) 64 |]);
  while S.signaled c < 1 do
    A.sleep c ~seen:(S.signaled c) ~still_ms:500
  done;
  if H.read (host dst) 64 = String.make 64 'f' then 0 else 2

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
        | Ok c -> copy c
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

(* Opens GPU 0, runs a copy and stops: [copy]'s answer, or 1 if a call
   failed. *)
let round_trip () =
  try
    let c =
      match S.open_gpu ~word:(H.word ()) with
      | Ok c -> c
      | Error why -> failwith why
    in
    let code = copy c in
    A.stop c ~fault:None;
    code
  with e ->
    prerr_endline (Printexc.to_string e);
    1

(* A thread makes its process's first round trip and stops at the first
   allocation under the function [inside], which holds a lock, until a child
   forked meanwhile has made its own. The process answers with the child's code,
   then its own, 4 if nothing allocated under [inside]. *)
let beside inside =
  let under (a : Gc.Memprof.allocation) =
    let is s =
      Option.fold ~none:false
        ~some:(String.ends_with ~suffix:inside)
        (Printexc.Slot.name s)
    in
    Option.fold ~none:false ~some:(Array.exists is)
      (Printexc.backtrace_slots a.callstack)
  in
  let reached, reach = Unix.pipe ~cloexec:true () in
  let answered, answer = Unix.pipe ~cloexec:true () in
  let signal fd = ignore (Unix.write_substring fd "." 0 1 : int) in
  let await fd = ignore (Unix.read fd (Bytes.create 1) 0 1 : int) in
  let stop () =
    signal reach;
    await answered
  in
  let own = ref 4 in
  let open_ () =
    let landed =
      Rig_support.interrupted ~from:under ~landing:(Call stop) 1 (fun () ->
          own := round_trip ())
    in
    if not landed then begin
      own := 4;
      signal reach
    end
  in
  let thread = Thread.create open_ () in
  await reached;
  let child =
    match Unix.fork () with
    | 0 -> Unix._exit (round_trip ())
    | pid -> snd (Unix.waitpid [] pid)
  in
  signal answer;
  Thread.join thread;
  match child with
  | WEXITED 0 -> !own
  | WEXITED code -> code
  | WSIGNALED _ | WSTOPPED _ -> 5

(* The process's state stays, so each case is a process of its own, which leads
   a group: a child of it that waits for good goes with it. *)
let forked_beside (_, inside) =
  if S.driverless () || S.gpus () = 0 then
    skip ~reason:"no AMD GPU that amdgpu holds" ();
  Rig_support.needs_fork ();
  match Unix.fork () with
  | 0 ->
      ignore (Unix.setsid () : int);
      Unix._exit (beside inside)
  | pid -> (
      try exits_0 pid
      with e ->
        (try Unix.kill (-pid) Sys.sigkill
         with Unix.Unix_error (ESRCH, _, _) -> ());
        raise e)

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
             cases
               "a child forked while a thread of its parent makes what the \
                process keeps opens the GPU and runs work"
               ~id:fst
               [
                 ("KFD's file", "Rig_amd_amdgpu.the_kfd");
                 ("the GPU's address space", "Rig_amd_amdgpu.acquire");
               ]
               forked_beside;
           ];
       ])
