(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The runner moves its channel to the parent off its standard descriptors
   before anything else runs: cells and the libraries' initialization read an
   empty input, and what they write goes to standard error, or to the capture
   while a cell runs. *)

let started () =
  match Sys.argv with
  | [| _; arg; _ |] -> arg = Quill_protocol.child_argument
  | _ -> false

type session = {
  requests : in_channel;
  replies : out_channel;
  ready : (string list, string) result;
}

let session = ref None

let init ~interfaces ~libraries ~printers ~observers ~waits =
  if Option.is_some !session then invalid_arg "Quill_runner.init: called twice";
  if started () then begin
    Sys.chdir Sys.argv.(2);
    let requests =
      Unix.in_channel_of_descr (Unix.dup ~cloexec:true Unix.stdin)
    in
    let replies =
      Unix.out_channel_of_descr (Unix.dup ~cloexec:true Unix.stdout)
    in
    let null = Unix.openfile Filename.null [ O_RDONLY ] 0 in
    Unix.dup2 ~cloexec:false null Unix.stdin;
    Unix.close null;
    Unix.dup2 ~cloexec:false Unix.stderr Unix.stdout;
    Out_channel.set_buffered stdout false;
    Out_channel.set_buffered stderr false;
    let ready =
      Eval.init ~interfaces ~libraries ~printers ~observers ~waits
      |> Result.map (fun () -> libraries)
    in
    session := Some { requests; replies; ready }
  end

(* [capture ()] captures into an unlinked file, which descriptors 1 and 2 both
   point at while a cell runs, so that writes keep the order in which they
   reached the descriptors. *)
let capture () : Eval.capture =
  let path = Filename.temp_file "quill" ".out" in
  let fd = Unix.openfile path [ O_RDWR; O_TRUNC; O_CLOEXEC ] 0o600 in
  Sys.remove path;
  let saved_out = Unix.dup ~cloexec:true Unix.stdout in
  let saved_err = Unix.dup ~cloexec:true Unix.stderr in
  let start () =
    Unix.ftruncate fd 0;
    ignore (Unix.lseek fd 0 SEEK_SET);
    Unix.dup2 ~cloexec:false fd Unix.stdout;
    Unix.dup2 ~cloexec:false fd Unix.stderr
  in
  let length () = (Unix.fstat fd).st_size in
  let stop () =
    Unix.dup2 ~cloexec:false saved_out Unix.stdout;
    Unix.dup2 ~cloexec:false saved_err Unix.stderr;
    let n = length () in
    let bytes = Bytes.create n in
    ignore (Unix.lseek fd 0 SEEK_SET);
    let rec read off =
      if off < n then read (off + Unix.read fd bytes off (n - off))
    in
    read 0;
    Bytes.unsafe_to_string bytes
  in
  { start; length; stop }

let exit_usage = 2
let exit_not_ready = 1

let serve () =
  match !session with
  | None when not (started ()) ->
      Printf.eprintf
        "%s is a quill runner: quill run --runner %s FILE starts it.\n"
        Sys.argv.(0) Sys.argv.(0);
      exit exit_usage
  | None -> invalid_arg "Quill_runner.serve: init was not called"
  | Some s -> (
      (* Checkpoint 0 is taken here, once every library linked into the runner
         has initialized. *)
      let cells =
        Result.bind s.ready (fun libraries ->
            Result.map
              (fun cells -> (libraries, cells))
              (Checkpoints.create (capture ())))
      in
      Quill_protocol.write_version s.replies;
      Quill_protocol.write_reply s.replies (Ready (Result.map fst cells));
      match cells with
      | Error _ -> exit exit_not_ready
      | Ok (_, cells) ->
          let reply : Quill_protocol.request -> Quill_protocol.reply = function
            | Run cell -> Ran (Checkpoints.run cells cell)
            | Restore { cell; cells = sources } ->
                Checkpoints.restore cells ~cell ~cells:sources
            | Forget k ->
                Checkpoints.forget cells k;
                Forgot
          in
          let rec loop () =
            match Quill_protocol.read_request s.requests with
            | request ->
                Quill_protocol.write_reply s.replies (reply request);
                loop ()
            | exception End_of_file -> exit 0
          in
          loop ())

let interfaces = Interfaces.generate
