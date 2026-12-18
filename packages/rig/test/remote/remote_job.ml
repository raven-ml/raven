(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Jobs over real agent processes on the loopback: support/agent.exe serves one
   job and prints how it ended. *)

open Windtrap
module B = Rig.Buffer

(* The pipe on which a child of [in_child] notes each wait of [until] as it
   starts; [None] outside one. Its writes never block: a full pipe drops the
   note. *)
let notes = ref None

(* [waiting ~what f] is [f ()], a wait. A wait that the test's timeout ends
   prints [what]. In a child of [in_child], it notes [what] first. *)
let waiting ~what f =
  (match !notes with
  | None -> ()
  | Some fd -> (
      let line = what ^ "\n" in
      try ignore (Unix.write_substring fd line 0 (String.length line))
      with Unix.Unix_error ((Unix.EAGAIN | Unix.EWOULDBLOCK), _, _) -> ()));
  Rig_support.naming ("waiting for " ^ what) f

(* Waits until [cond ()] holds, as {!waiting} does. *)
let until ~what cond =
  waiting ~what @@ fun () ->
  while not (cond ()) do
    Thread.delay 0.01
  done

(* Keys *)

let key = String.init 32 (fun i -> Char.chr (65 + i))

(* [k] as a job's key. *)
let as_key k = Result.get_ok (Rig_remote.key k)

(* A file of this user holding [contents], with permissions [perm]. Its name is
   the system's: a process id names no process alone on Windows, where sibling
   processes share one. *)
let write_file ?(perm = 0o600) contents =
  let file = Filename.temp_file "rig-remote-" ".key" in
  let oc = open_out_gen [ Open_wronly; Open_trunc; Open_binary ] 0o600 file in
  output_string oc contents;
  close_out oc;
  Unix.chmod file perm;
  file

(* Runs [f] with a file of [key], removed after. *)
let with_key_file ?(key = key) f =
  let file = write_file key in
  Fun.protect ~finally:(fun () -> Sys.remove file) (fun () -> f file)

(* Agents *)

let agent_exe =
  Filename.concat (Filename.dirname Sys.executable_name) "support/agent.exe"

type agent = {
  pid : int;
  port : int;
  out : in_channel;
  mutable status : (int * string list) option; (* once ended *)
}

let address a = ("127.0.0.1", a.port)
let machine a = Printf.sprintf "127.0.0.1:%d" a.port

(* [split addr s] is the name of a machine at [addr], "HOST:PORT", at the start
   of [s], and the rest of [s]. The process names the machine of its first
   connection to [addr] [addr], and of its [n]th "[addr]#n". The system may
   give a fresh agent the port of an earlier agent of the process, so a fresh
   agent's machine may be "[addr]#n". *)
let split addr s =
  let n = String.length addr and len = String.length s in
  if not (String.starts_with ~prefix:addr s) then
    failf "%S does not start with a name of the machine at %s" s addr;
  let digit i = i < len && s.[i] >= '0' && s.[i] <= '9' in
  let rec past i = if digit i then past (i + 1) else i in
  let i = if n < len && s.[n] = '#' && digit (n + 1) then past (n + 1) else n in
  (String.sub s 0 i, String.sub s i (len - i))

(* [at a s] is the name of [a]'s machine after the first "@" of [s], a host's
   or a device's name. *)
let at a s =
  match String.index_opt s '@' with
  | None -> failf "%S names no machine" s
  | Some i -> (
      let after = String.sub s (i + 1) (String.length s - i - 1) in
      match split (machine a) after with
      | name, "" -> name
      | _ -> failf "%S names no machine but %s's" s (machine a))

(* As in rig run, only this launcher supplies the job's variables. *)
let environment vars =
  let inherit_var s =
    let s = if Sys.win32 then String.uppercase_ascii s else s in
    not (String.starts_with ~prefix:"RIG_REMOTE_" s)
  in
  let inherited =
    List.filter inherit_var (Array.to_list (Unix.environment ()))
  in
  let bindings = List.map (fun (k, v) -> k ^ "=" ^ v) vars in
  Array.of_list (bindings @ inherited)

(* The text a child writes to [fd], its lines ended by LF on every system:
   Windows ends a child's lines with CRLF. *)
let child_text fd =
  let ic = Unix.in_channel_of_descr fd in
  set_binary_mode_in ic false;
  ic

let on_error cleanup f =
  match f () with
  | v -> v
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      cleanup ();
      Printexc.raise_with_backtrace e bt

(* On Windows, converting a pipe handle to a channel needs a free CRT descriptor
   and can fail even after the pipe was created. *)
let pipe wrap =
  let r, w = Unix.pipe ~cloexec:true () in
  on_error
    (fun () ->
      Unix.close r;
      Unix.close w)
    (fun () -> wrap r w)

let output_pipe () = pipe (fun r w -> (child_text r, w))

(* Keep the child and its output here until setup succeeds. *)
let starting run f =
  let out, w = output_pipe () in
  on_error (fun () -> close_in_noerr out) @@ fun () ->
  let pid = on_error (fun () -> Unix.close w) (fun () -> run w) in
  Rig_support.reaping pid @@ fun () ->
  Unix.close w;
  f pid out

(* Start them all before reading any port, so their starts overlap. Keep every
   child under [starting] until the last port has arrived. *)
let start_all ?(mode = "") ?(vars = []) ?(input = Unix.stdin) file n =
  if n < 0 then invalid_arg "negative agent count";
  Rig_support.needs_loopback ();
  let args = [| agent_exe; file; mode |] and env = environment vars in
  let run w = Unix.create_process_env agent_exe args env input w Unix.stderr in
  let listening (pid, out) =
    match input_line out with
    | line -> (
        match int_of_string_opt line with
        | Some port -> { pid; port; out; status = None }
        | None -> failf "the agent did not start: %s" line)
    | exception End_of_file -> fail "the agent did not start"
  in
  let rec loop acc n =
    if n = 0 then List.map listening (List.rev acc)
    else starting run (fun pid out -> loop ((pid, out) :: acc) (n - 1))
  in
  loop [] n

let exit_code pid =
  match snd (Unix.waitpid [] pid) with
  | Unix.WEXITED n -> n
  | Unix.WSIGNALED n | Unix.WSTOPPED n -> -n

(* The agent's exit code and the lines it printed after its port, once it
   exited. *)
let finish a =
  match a.status with
  | Some s -> s
  | None ->
      let printed = In_channel.input_lines a.out in
      close_in a.out;
      let s = (exit_code a.pid, printed) in
      a.status <- Some s;
      s

let exit_w =
  Testable.structural ~pp:(fun ppf (code, lines) ->
      Format.fprintf ppf "exit %d, printed [%s]" code (String.concat "; " lines))

let kill a =
  if a.status = None then begin
    (try Unix.kill a.pid Sys.sigkill with Unix.Unix_error _ -> ());
    ignore (finish a)
  end

let controller_exe =
  Filename.concat
    (Filename.dirname Sys.executable_name)
    "support/controller.exe"

(* Starts support/controller.exe in [mode] with [agents], as an agent: its
   output read by {!finish}. *)
let with_controller file mode agents f =
  let ports = List.map (fun a -> string_of_int a.port) agents in
  let args = Array.of_list (controller_exe :: file :: mode :: ports) in
  let run w =
    Unix.create_process controller_exe args Unix.stdin w Unix.stderr
  in
  let c = starting run (fun pid out -> { pid; port = 0; out; status = None }) in
  Fun.protect ~finally:(fun () -> kill c) (fun () -> f c)

let with_servers ?(n = 1) ?mode ?input ?vars file f =
  let agents = start_all ?mode ?input ?vars file n in
  Fun.protect ~finally:(fun () -> List.iter kill agents) (fun () -> f agents)

let with_agent ?vars ?mode ?input file f =
  with_servers ?vars ?mode ?input file (fun agents -> f (List.hd agents))

(* Runs [f] with [n] agents of [key]; kills those still running after. *)
let with_agents ?n ?mode f =
  with_key_file @@ fun file -> with_servers ?n ?mode file f

(* Closing the writer releases all agents waiting for EOF on [input]. *)
let with_input f =
  let input, commands = pipe (fun r w -> (r, Unix.out_channel_of_descr w)) in
  Fun.protect ~finally:(fun () ->
      close_out_noerr commands;
      Unix.close input)
  @@ fun () -> f input commands

let connect agents =
  match Rig_remote.connect ~key:(as_key key) (List.map address agents) with
  | Ok j -> j
  | Error why -> failf "connect: %s" why

(* A suite's shared remote host. Each fixture owns its resource even if
   acquiring the next one fails. Windtrap releases them in reverse order. *)
let shared_host =
  let file = fixture ~teardown:Sys.remove (fun () -> write_file key) in
  let agents =
    fixture ~teardown:(List.iter kill) (fun () -> start_all (file ()) 1)
  in
  let job =
    fixture ~teardown:Rig_remote.close (fun () -> connect (agents ()))
  in
  fun () -> List.hd (Rig_remote.hosts (job ()))

(* Runs [f] with a job over [n] fresh agents, closed after unless it failed. *)
let with_job ?n f =
  with_agents ?n @@ fun agents ->
  let j = connect agents in
  Fun.protect ~finally:(fun () -> Rig_remote.close j) (fun () -> f j agents)

let mem h =
  match Rig_remote.devices h "MEM" with
  | Ok ds -> ds
  | Error why -> failf "devices: %s" why

(* Buffers *)

let read_host b =
  let s = Bytes.create (B.length b) in
  B.blit_to_bytes b 0 s 0 (B.length b);
  Bytes.to_string s

(* [b]'s bytes, through a copy to this process. *)
let read b =
  let h = B.create Rig.host (B.length b) in
  B.copy ~src:b ~dst:h;
  read_host h

let far_of_string d s =
  let b = B.create d (String.length s) in
  B.copy ~src:(B.of_string s) ~dst:b;
  b

let lost_why = function Rig.Lost (_, why) -> Some why | _ -> None

(* Launched programs *)

(* A key as a launcher gives it: 64 hexadecimal characters. *)
let hex_key = String.init 64 (fun i -> "0123456789abcdef".[i * 7 mod 16])

let launched_exe =
  Filename.concat (Filename.dirname Sys.executable_name) "support/launched.exe"

(* The agents and key a launcher gives a program, naming agent [i] as [mi]. *)
let launch_vars agents =
  let item i a = Printf.sprintf "m%d=127.0.0.1:%d" (i + 1) a.port in
  [
    ("RIG_REMOTE_AGENTS", String.concat "," (List.mapi item agents));
    ("RIG_REMOTE_KEY", hex_key);
  ]

(* The program reads nothing, so descriptor 0 can carry the report. Its standard
   output carries what it saw and its diagnostics go to the test's standard
   error. [observe] may consume the first lines before the program exits.
   [reader_gone] closes the report reader before the first write. *)
let launch ?(args = []) ?(report = 0) ?(reader_gone = false)
    ?(observe = fun _ -> ()) vars mode =
  let argv = Array.of_list (launched_exe :: mode :: args) in
  let env = environment (("RIG_REMOTE_REPORT", string_of_int report) :: vars) in
  let reports, rw = output_pipe () in
  Fun.protect ~finally:(fun () -> close_in_noerr reports) @@ fun () ->
  let said, sw = on_error (fun () -> Unix.close rw) output_pipe in
  Fun.protect ~finally:(fun () -> close_in_noerr said) @@ fun () ->
  let pid =
    Fun.protect ~finally:(fun () ->
        Unix.close rw;
        Unix.close sw)
    @@ fun () ->
    if reader_gone then close_in reports;
    Unix.create_process_env launched_exe argv env rw sw Unix.stderr
  in
  Rig_support.reaping pid @@ fun () ->
  observe said;
  let lines = if reader_gone then [] else In_channel.input_lines reports in
  let words = In_channel.input_lines said in
  (exit_code pid, lines, words)

(* Runs [f] with [n] agents of [hex_key]. *)
let with_hex_agents ?n ?vars f =
  with_key_file ~key:hex_key @@ fun file -> with_servers ?n ?vars file f

(* A raw controller *)

(* The frames of wire.mli, written and read byte by byte, for what a controller
   of rig.remote never sends. *)

let k_request = 1
let k_answer = 2
let k_handover = 3
let k_drop = 4
let k_beat = 8
let k_abort = 9
let k_close = 10
let u8 n = String.make 1 (Char.chr n)

let u32 n =
  let b = Bytes.create 4 in
  Bytes.set_int32_le b 0 (Int32.of_int n);
  Bytes.to_string b

let u64 n =
  let b = Bytes.create 8 in
  Bytes.set_int64_le b 0 (Int64.of_int n);
  Bytes.to_string b

let str s = u32 (String.length s) ^ s
let frame kind payload = u64 (String.length payload) ^ u8 kind ^ payload

(* A connection to agent [a] as its controller, once the handshake proved
   [key]. *)
let raw_controller a =
  let module Wire = Rig_remote_proxy.Wire in
  let fd = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
  Unix.connect fd (Unix.ADDR_INET (Unix.inet_addr_loopback, a.port));
  match Wire.dial fd ~key ~self:Wire.Controller ~peer:(Wire.Agent 1) with
  | Error why ->
      Unix.close fd;
      failf "dial: %s" why
  | Ok () -> fd

let send fd s = ignore (Unix.write_substring fd s 0 (String.length s))

(* The next [n] bytes of [fd], fewer if its stream ends first. *)
let read_n fd n =
  let b = Bytes.create n in
  let rec go off =
    if off = n then off
    else
      match Unix.read fd b off (n - off) with
      | 0 -> off
      | k -> go (off + k)
      | exception Unix.Unix_error (Unix.ECONNRESET, _, _) -> off
  in
  Bytes.sub_string b 0 (go 0)

(* The next frame of [fd] other than a beat, its kind and payload, or [None]
   once its stream ends. *)
let rec next_frame fd =
  let h = read_n fd 9 in
  if String.length h < 9 then None
  else
    let n = Int64.to_int (String.get_int64_le h 0) in
    if n < 0 || n > 1 lsl 20 then failf "a frame of %d bytes" n;
    let p = read_n fd n in
    if String.length p < n then None
    else if Char.code h.[8] = k_beat then next_frame fd
    else Some (Char.code h.[8], p)

(* The answer to the request whose payload is [r]: [Ok] its bytes, or [Error]
   the agent's refusal. *)
let ask fd r =
  send fd (frame k_request r);
  match next_frame fd with
  | Some (k, p) when k = k_answer && p.[0] = '\000' ->
      Ok (String.sub p 1 (String.length p - 1))
  | Some (k, p) when k = k_answer ->
      Error (String.sub p 5 (String.length p - 5))
  | Some (k, _) -> failf "a frame of kind %d in place of an answer" k
  | None -> fail "the agent ended the connection in place of an answer"

(* A join's silence bound: link.mli's 10 s, in nanoseconds. *)
let silence_ns = u64 10_000_000_000

(* A join of the agent [a] alone. *)
let join_alone fd a =
  ask fd
    (u8 1 ^ u32 1 ^ str (machine a) ^ str "127.0.0.1" ^ u32 a.port
   ^ silence_ns)

(* An allocation of [bytes] of the agent's host memory as [id]. *)
let alloc_host id bytes = u8 3 ^ u64 id ^ u64 0 ^ u8 0 ^ u64 bytes

(* A rail [id] with this process carrying [send] from the agent's machine, each
   a transfer's source, destination and length. *)
let rail_out id send =
  let transfer (src, dst, length) = u64 src ^ u64 dst ^ u64 length in
  u8 7 ^ u64 id ^ u32 0
  ^ u32 (List.length send)
  ^ String.concat "" (List.map transfer send)
  ^ u32 0

(* A hand-over of the host's work at [value]: one copy of [bytes] from memory
   [src] at [src_at] to memory [dst] at [dst_at]. *)
let copy_on_host ~value ~bytes (src, src_at) (dst, dst_at) =
  let region id at = u8 0 ^ u64 id ^ u64 at in
  (* One row of [bytes], at pitches of [bytes]. *)
  let run = u64 bytes ^ u64 1 ^ u64 bytes ^ u64 bytes in
  u64 0 ^ u64 value ^ u32 1 ^ u8 1 ^ run ^ region src src_at ^ region dst dst_at

(* Forked children *)

(* [in_child what f] is [f ()], run in a forked child, so that what one attempt
   leaves, a failed job of the process among it, never changes the next one. It
   fails with the child's failure. Every job reaches its agents through the
   loopback: it skips where the system refuses it, before the fork, since a skip
   in the child would be its failure. A failure adds the child's last wait in
   [until] to [what]. A wait for the answer that the test's timeout ends kills
   the child and prints [what] with that last wait. *)
let in_child what f =
  Rig_support.needs_fork ();
  Rig_support.needs_loopback ();
  let r, w = Unix.pipe ~cloexec:true () in
  let noted, noting = Unix.pipe ~cloexec:true () in
  match Unix.fork () with
  | 0 ->
      Unix.close r;
      Unix.close noted;
      Unix.set_nonblock noting;
      notes := Some noting;
      let answer =
        match f () with v -> Ok v | exception e -> Error (Printexc.to_string e)
      in
      let oc = Unix.out_channel_of_descr w in
      Marshal.to_channel oc (answer : ('a, string) result) [];
      close_out oc;
      Unix._exit 0
  | pid -> (
      Unix.close w;
      Unix.close noting;
      (* Read once the child is gone, so that its notes have ended. *)
      let last () =
        let ic = Unix.in_channel_of_descr noted in
        let lines = In_channel.input_lines ic in
        close_in ic;
        match List.rev lines with
        | last :: _ -> what ^ ", its last wait for " ^ last
        | [] -> what
      in
      let ic = Unix.in_channel_of_descr r in
      let answer, status =
        Fun.protect ~finally:(fun () -> close_in ic) @@ fun () ->
        match
          Rig_support.reaping pid @@ fun () ->
          let answer = In_channel.input_all ic in
          (answer, snd (Unix.waitpid [] pid))
        with
        | ended -> ended
        | exception e ->
            let bt = Printexc.get_raw_backtrace () in
            prerr_endline ("waiting for the child" ^ last ());
            Printexc.raise_with_backtrace e bt
      in
      let what = last () in
      match (answer, status) with
      | "", (WEXITED n | WSIGNALED n | WSTOPPED n) ->
          failf "the child ended (%d) without answering%s" n what
      | answer, _ -> (
          match (Marshal.from_string answer 0 : ('a, string) result) with
          | Ok v -> v
          | Error e -> failf "%s%s" e what))

(* The child's start: a thread's [Exit], a landing's, ends it without a word,
   and a write to a connection the agent closed raises [EPIPE]. *)
let child_start () =
  Thread.set_uncaught_exception_handler (function
    | Exit -> ()
    | e -> prerr_endline ("a thread raised " ^ Printexc.to_string e));
  Sys.set_signal Sys.sigpipe Sys.Signal_ignore

(* Agents of mode "gated" *)

(* Runs [f] with a job over an agent of mode "gated", and [tell], which sends
   the agent a command and checks its reply. The gates of its GATED device are
   opened before the job closes. *)
let with_gated f =
  with_key_file @@ fun file ->
  with_input @@ fun input commands ->
  with_agent ~mode:"gated" ~input file @@ fun a ->
  let shut = ref [] in
  let tell line reply =
    Printf.fprintf commands "%s\n%!" line;
    equal ~msg:line string reply (input_line a.out);
    match line with
    | "gate" -> shut := "open" :: !shut
    | "gate locates" -> shut := "open locates" :: !shut
    | _ -> shut := List.filter (( <> ) line) !shut
  in
  let j = connect [ a ] in
  Fun.protect ~finally:(fun () ->
      List.iter (fun line -> Printf.fprintf commands "%s\n%!" line) !shut;
      Rig_remote.close j)
  @@ fun () -> f j tell
