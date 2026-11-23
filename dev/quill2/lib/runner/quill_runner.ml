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
  | [| _; arg; _; _ |] -> arg = Quill_protocol.child_argument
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

(* [capture file replies] appends to the capture [file], which quill created,
   and which descriptors 1 and 2 both point at while a cell runs, so that writes
   keep the order in which they reached the descriptors. quill empties the file
   before each cell; appending writes at its end whatever it holds. *)
let capture file replies : (Eval.capture, string) result =
  match Unix.openfile file [ O_WRONLY; O_APPEND; O_CLOEXEC ] 0 with
  | exception Unix.Unix_error (e, _, _) ->
      Error
        (Printf.sprintf "cannot open the capture %s: %s" file
           (Unix.error_message e))
  | fd ->
      let saved_out = Unix.dup ~cloexec:true Unix.stdout in
      let saved_err = Unix.dup ~cloexec:true Unix.stderr in
      let start () =
        Unix.dup2 ~cloexec:false fd Unix.stdout;
        Unix.dup2 ~cloexec:false fd Unix.stderr
      in
      let length () = (Unix.fstat fd).st_size in
      let mark m = Quill_protocol.write_reply replies (Mark m) in
      let stop () =
        Unix.dup2 ~cloexec:false saved_out Unix.stdout;
        Unix.dup2 ~cloexec:false saved_err Unix.stderr
      in
      Ok { start; length; mark; stop }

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
            Result.bind
              (capture Sys.argv.(3) s.replies)
              (fun capture ->
                Result.map
                  (fun cells -> (libraries, cells))
                  (Checkpoints.create capture)))
      in
      Quill_protocol.write_version s.replies;
      Quill_protocol.write_reply s.replies (Ready (Result.map fst cells));
      match cells with
      | Error _ -> exit exit_not_ready
      | Ok (_, cells) ->
          let reply : Quill_protocol.request -> Quill_protocol.reply = function
            | Run { cell; unstop } ->
                if unstop then Eval.unstop ();
                Ran (Checkpoints.run cells cell)
            | Restore { cell; cells = sources } ->
                Checkpoints.restore cells ~cell ~cells:sources
            | Forget k ->
                Checkpoints.forget cells k;
                Forgot
          in
          let rec loop () =
            match Quill_protocol.read_request s.requests with
            | request ->
                let reply = reply request in
                Quill_protocol.write_reply s.replies reply;
                (match reply with Ran _ -> Eval.unstop () | _ -> ());
                loop ()
            | exception End_of_file -> exit 0
          in
          loop ())

let interfaces = Interfaces.generate
let before_phrase = Eval.before_phrase
