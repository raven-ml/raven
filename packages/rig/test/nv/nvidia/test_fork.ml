(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A child of fork opens GPU 0 and makes a round trip through its memory,
   whatever its parent did with NVIDIA's driver before the fork: nothing, read
   the GPU's usage, which makes the process's client, opened the GPU, which
   makes its unified memory too, or holds it open with memory it filled. The
   parent then makes its own round trip again, or reads its fill back and fills
   the memory again. A child does so too when it is forked while another thread
   of its parent makes the client, the unified memory or the GPU's objects,
   inside a lock the child inherits held. The driver's state stays for the
   process, so each case runs in a fresh process, forked before the suite calls
   the driver. *)

open Windtrap
module P = Rig_nv_nvidia
module S = Rig_nv_nvidia_support

let n = 1 lsl 20

(* Whether [b]'s bytes are all [c]. *)
let holds b c =
  let s = Bytes.make n '\000' in
  Rig.Buffer.blit_to_bytes b 0 s 0 n;
  if Bytes.for_all (Char.equal c) s then Ok ()
  else Error "the bytes read back differ from the fill"

let fill b c =
  Rig.Point.wait (Rig.Buffer.submit_fill b c);
  holds b c

(* [f b] on [n] bytes [b] of GPU 0's memory, from an open of its own. *)
let with_memory f =
  match Rig.open_ (P.gpu 0) with
  | Error why -> Error ("the open: " ^ why)
  | Ok d ->
      Fun.protect ~finally:(fun () -> Rig.close d) @@ fun () ->
      let b = Rig.Buffer.create d n in
      Fun.protect ~finally:(fun () -> ignore (Rig.Buffer.free b : bool))
      @@ fun () -> f b

(* A fill of [n] bytes of GPU 0's memory, read back: [Ok ()], or why not. *)
let round_trip () = with_memory (fun b -> fill b 'x')

let guarded f () = try f () with e -> Error ("raised " ^ Printexc.to_string e)

(* [f ()] in a forked child, its result sent back through a pipe, or why the
   child sent none. With [leads] the child leads a process group, which an
   exception here, the test's timeout included, kills: a child of the child's
   that waits for good goes with it. *)
let in_child ?(leads = false) (f : unit -> ('a, string) result) :
    ('a, string) result =
  let r, w = Unix.pipe ~cloexec:true () in
  match Unix.fork () with
  | 0 ->
      Unix.close r;
      if leads then ignore (Unix.setsid () : int);
      let result = guarded f () in
      let oc = Unix.out_channel_of_descr w in
      Marshal.to_channel oc result [];
      close_out oc;
      Unix._exit 0
  | pid -> (
      Unix.close w;
      Rig_support.reaping pid @@ fun () ->
      let ic = Unix.in_channel_of_descr r in
      let result =
        try Some (Marshal.from_channel ic) with
        | End_of_file -> None
        | e ->
            if leads then Unix.kill (-pid) Sys.sigkill;
            raise e
      in
      close_in ic;
      match (Unix.waitpid [] pid, result) with
      | (_, WEXITED 0), Some result -> result
      | (_, WEXITED k), _ -> Error (Printf.sprintf "the child exited %d" k)
      | (_, (WSIGNALED k | WSTOPPED k)), _ ->
          Error (Printf.sprintf "the child stopped on signal %d" k))

(* What a case's process saw: its own call before the fork, its child's round
   trip, and its own round trip after the child; or why it could not fork. *)
type seen =
  | Seen of {
      before : (unit, string) result;
      child : (unit, string) result;
      after : (unit, string) result;
    }
  | Unforkable of string

(* [before ()], then the child's round trip, then [after ()]. *)
let around before after =
  let before = guarded before () in
  match Rig_support.needs_fork () with
  | exception e -> Ok (Unforkable (Printexc.to_string e))
  | () ->
      let child = in_child round_trip in
      let after = guarded after () in
      Ok (Seen { before; child; after })

let case before () = around before round_trip

(* The parent holds GPU 0 open across the fork, with memory it filled: after
   the child's round trip, it reads its fill back and fills the memory
   again. *)
let held () =
  with_memory @@ fun b ->
  around
    (fun () -> fill b 'y')
    (fun () -> Result.bind (holds b 'y') (fun () -> fill b 'z'))

(* A thread of the process makes its round trip, which opens GPU 0 for the first
   time, and stops at the first allocation of OCaml's under the function
   [inside] until the child, forked meanwhile, has made its own. *)
let during inside () =
  let under (a : Gc.Memprof.allocation) =
    let is s =
      Option.fold ~none:false
        ~some:(String.includes ~affix:inside)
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
  let opened = ref (Error "the round trip did not end") in
  let open_ () =
    let landed =
      Rig_support.interrupted ~from:under ~landing:(Call stop) 1 (fun () ->
          opened := guarded round_trip ())
    in
    if not landed then begin
      opened := Error ("the open made no allocation under " ^ inside);
      signal reach
    end
  in
  match Rig_support.needs_fork () with
  | exception e -> Ok (Unforkable (Printexc.to_string e))
  | () ->
      let thread = Thread.create open_ () in
      await reached;
      let child = in_child round_trip in
      signal answer;
      Thread.join thread;
      Ok (Seen { before = !opened; child; after = guarded round_trip () })

let usage () = Result.map ignore (P.usage ~window:0.1 0)

let forked_with case () =
  S.needs_gpu ();
  Rig_support.needs_fork ();
  match require_ok ~msg:"the case's process" (in_child ~leads:true case) with
  | Unforkable reason -> skip ~reason ()
  | Seen { before; child; after } ->
      let ok = result unit string in
      equal ok ~msg:"the parent's call before the fork" (Ok ()) before;
      equal ok ~msg:"the child's round trip" (Ok ()) child;
      equal ok ~msg:"the parent's round trip after the child" (Ok ()) after

let forked before = forked_with (case before)

let () =
  exit
    (run "rig_nv_nvidia fork"
       [
         group "fork"
           [
             test "a child of a parent that never called the driver opens GPU 0"
               (forked (fun () -> Ok ()));
             test
               "a child of a parent that read the GPU's usage opens GPU 0 with \
                its own client"
               (forked usage);
             test
               "a child of a parent that opened GPU 0 opens it with its own \
                client and unified memory, and the parent's stays"
               (forked round_trip);
             test
               "a child of a parent that holds GPU 0 open with memory it \
                filled opens it, and the parent's device and memory stay"
               (forked_with held);
             cases
               "a child forked while a thread of its parent makes what the \
                process keeps opens GPU 0"
               ~id:fst
               [
                 ("the client", "Rm.make_client");
                 ("unified memory", "Rm.make_unified");
                 ("the GPU's objects", "make_gpu");
               ]
               (fun (_, inside) -> forked_with (during inside) ());
           ];
       ])
