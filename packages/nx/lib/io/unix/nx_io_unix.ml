(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* [named path m] is [m] starting with [path]: rig.disk's messages already
   do. *)
let named path m =
  if String.starts_with ~prefix:(path ^ ":") m then m else path ^ ": " ^ m

(* Loading *)

let load path f =
  match Rig_disk.of_file path with
  | Error why -> Error (named path why)
  | Ok file -> f ~name:path (Rig_disk.buffer file)

(* Saving *)

(* What the encoder raised, carried out of [Rig_disk.replace] past the handler
   that names [path] in the replace's own failures. *)
exception Encoder of exn * Printexc.raw_backtrace

(* A write of the sink that failed, with why, tagged with the [ended] flag of
   the save whose sink it was: that save returns it, and any other save it
   passes through, as when an encoder writes to the sinks of two nested saves,
   passes it on as its encoder's exception. *)
exception Write of bool ref * string

(* The sink of the new file's descriptor, refused once [save] has returned, when
   the descriptor is closed and its number may name another file. *)
let sink path fd ended b =
  if !ended then
    invalid_arg ("Nx_io_unix.save: " ^ path ^ ": the save has ended");
  try ignore (Unix.write_bigarray fd b 0 (Bigarray.Array1.dim b) : int)
  with Unix.Unix_error (e, _, _) ->
    raise (Write (ended, named path (Unix.error_message e)))

let save path f =
  let ended = ref false in
  let encode fd =
    Fun.protect ~finally:(fun () -> ended := true) @@ fun () ->
    try f (sink path fd ended) with
    | Write (s, _) as e when s == ended -> raise e
    | e -> raise (Encoder (e, Printexc.get_raw_backtrace ()))
  in
  match Rig_disk.replace path encode with
  | () -> Ok ()
  | exception Encoder (e, bt) -> Printexc.raise_with_backtrace e bt
  | exception Write (s, why) when s == ended -> Error why
  | exception Unix.Unix_error (e, "rename", file) ->
      Error
        (Printf.sprintf "%s: cannot be replaced (%s); the new file is %s" path
           (Unix.error_message e) file)
  | exception Unix.Unix_error (e, _, _) ->
      Error (path ^ ": " ^ Unix.error_message e)
