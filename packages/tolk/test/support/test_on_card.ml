(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

let listing = "s_endpgm"

(* Each part runs in a directory of its own. *)
let play = function
  | [ "is stopped"; dir ] ->
      Sys.chdir dir;
      On_card.run ~listing (fun () -> Unix._exit 0)
  | [ "runs"; dir ] ->
      Sys.chdir dir;
      let kernel () = On_card.run ~listing (fun () -> print_endline "sent") in
      exit
        (run ~argv:[| "on_card"; "-v" |] "On_card" [ test "a kernel" kernel ])
  | _ -> failwith "unknown part"

let () =
  Child.play play;
  exit
    (run "Tolk.On_card"
       [
         test "no kernel follows one that stopped the GPU, until its file goes"
           (fun () ->
             let cache = temp_dir () in
             let file =
               List.fold_left Filename.concat cache [ "tolk"; "on_card.txt" ]
             in
             let env = [ ("XDG_CACHE_HOME", Some cache) ] in
             let child part = Child.output ~env [ part; temp_dir () ] in
             let passes () =
               contains ~msg:"the test" ~sub:"1 passed" (child "runs")
             in
             passes ();
             passes ();
             ignore (child "is stopped" : string);
             equal string listing
               (In_channel.with_open_bin file In_channel.input_all);
             contains ~msg:"the reason" ~sub:file (child "runs");
             Sys.remove file;
             passes ());
       ])
