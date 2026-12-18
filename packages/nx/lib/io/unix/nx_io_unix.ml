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

let replace path f =
  let ended = ref false in
  let encode fd =
    Fun.protect ~finally:(fun () -> ended := true) @@ fun () ->
    f (sink path fd ended)
  in
  let message e = path ^ ": " ^ Unix.error_message e in
  match Rig_disk.try_replace path encode with
  | Ok () -> Ok ()
  | exception Write (s, why) when s == ended -> Error (`Unchanged why)
  | Error (`File (e, _, _)) -> Error (`Unchanged (message e))
  | Error (`Rename (e, file)) ->
      Error
        (`Unchanged
           (Printf.sprintf "%s: cannot be replaced (%s); the new file is %s"
              path (Unix.error_message e) file))
  | Error (`Directory (e, _)) -> Error (`Replaced (message e))

let save path f =
  match replace path f with
  | Ok () -> Ok ()
  | Error (`Unchanged msg | `Replaced msg) -> Error msg
