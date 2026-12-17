(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Two forked children each open Metal and enter a function, as a bench's worker
   does. A child cannot reach Metal's compiler service, so a fresh process runs
   [--warm] to cache the pipeline first. This suite runs alone to keep Metal
   unopened in the process that forks. *)

open Windtrap
module S = Rig_metal_support

let prepared_entry () =
  let { S.g; _ } = S.open_ () in
  match Rig_metal.image g (S.fixture ~dir:"fixtures" "threadgroup") with
  | Error why -> [ why ]
  | Ok (Rig_edge.Place _) -> [ "Metal asked to place its code" ]
  | Ok (Loaded i) -> (
      match S.entry i "small" with
      | Entry _ -> [ "entered" ]
      | Absent -> [ "absent" ]
      | Refused why -> [ why ]
      | No_memory n -> [ Printf.sprintf "no memory for %d bytes" n ])

(* [prepared_entry] in a fresh process, which reaches Metal's compiler. *)
let warm () =
  let exe = Sys.executable_name in
  let pid =
    Unix.create_process exe [| exe; "--warm" |] Unix.stdin Unix.stdout
      Unix.stderr
  in
  equal ~msg:"the warm process" Rig_support.process_status (Unix.WEXITED 0)
    (snd (Unix.waitpid [] pid))

let forked () =
  if not (S.present ()) then
    skip ~reason:"the machine has no METAL GPU rig drives" ();
  warm ();
  for k = 1 to 2 do
    let lines = Rig_support.in_child prepared_entry in
    let msg = Printf.sprintf "child %d" k in
    equal ~msg (list string) [ "entered" ] lines
  done

let () =
  (match Sys.argv with
  | [| _; "--warm" |] ->
      exit (if prepared_entry () = [ "entered" ] then 0 else 1)
  | _ -> ());
  exit
    (run "rig_metal_fork"
       [
         test
           "a child forked before Metal opened prepares and enters a function"
           forked;
       ])
