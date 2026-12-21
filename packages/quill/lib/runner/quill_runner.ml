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

(* [printers] name values, which are read once every library linked into the
   runner has initialized: [init] precedes that, as its library is linked before
   any [LIB.top]. *)
type session = {
  requests : in_channel;
  replies : out_channel;
  libraries : string list;
  printers : string list;
}

let session = ref None
let initialized = ref false

(* The [LIB.top] units that initialized before [init]: they may have called the
   runner's directives before the runner was set up. *)
let early = ref []

(* The toplevel is set up when quill started the process, and when the runner
   links a [LIB.top], so that it initializes in either case and [serve] then
   says how to use the runner. A program that is no runner, such as the quill
   command, keeps its signals and formatters. *)
let init ~interfaces ~libraries ~printers =
  if !initialized then invalid_arg "Quill_runner.init: called twice";
  initialized := true;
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
    session := Some { requests; replies; libraries; printers }
  end;
  if started () || Interfaces.tops interfaces <> [] then begin
    Eval.init ~interfaces ~libraries;
    early := Interfaces.initialized interfaces
  end

(* [capture file replies] appends to the capture [file], which quill created,
   and which descriptors 1 and 2 both point at while a cell runs, so that writes
   keep the order in which they reached the descriptors. quill empties the file
   before each cell; appending writes at its end whatever it holds. On Windows,
   [O_APPEND] moves to the end only when the file opens, and writes go to the
   descriptors' shared position, which an emptied file leaves past its end: each
   cell starts there at the end. *)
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
        ignore (Unix.lseek fd 0 SEEK_END : int);
        Unix.dup2 ~cloexec:false fd Unix.stdout;
        Unix.dup2 ~cloexec:false fd Unix.stderr
      in
      let length () = (Unix.fstat fd).st_size in
      let mark m = Quill_protocol.write_reply replies (Mark m) in
      let input i = Quill_protocol.write_reply replies (Input i) in
      let stop () =
        Unix.dup2 ~cloexec:false saved_out Unix.stdout;
        Unix.dup2 ~cloexec:false saved_err Unix.stderr
      in
      Ok { start; length; mark; input; stop }

let ( let* ) = Result.bind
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
      (* Every library linked into the runner has initialized: its values are
         read, and checkpoint 0 is taken. *)
      let order =
        match !early with
        | [] -> Ok ()
        | units ->
            Error
              (String.concat ", " units
             ^ " initialized before the runner, whose directives it may call: \
                link the runner, and the library that calls Quill_runner.init, \
                before every LIB.top")
      in
      let cells =
        let* () = order in
        let* () = Eval.install ~printers:s.printers in
        let* capture = capture Sys.argv.(3) s.replies in
        Checkpoints.create capture
      in
      Quill_protocol.write_version s.replies;
      Quill_protocol.write_reply s.replies
        (Ready (Result.map (fun _ -> s.libraries) cells));
      match cells with
      | Error _ -> exit exit_not_ready
      | Ok cells ->
          let reply : Quill_protocol.request -> Quill_protocol.reply = function
            | Run { cell; unstop; values } ->
                if unstop then Eval.unstop ();
                Ran (Checkpoints.run cells ~values cell)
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
let interfaces_c = Interfaces.generate_c
let interfaces_deps = Interfaces.generate_deps
let before_phrase = Eval.before_phrase
