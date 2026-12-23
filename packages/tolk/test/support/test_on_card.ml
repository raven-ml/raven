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
      let property = prop "a property" Gen.int (fun _ -> kernel ()) in
      let code =
        run ~argv:[| "on_card"; "-v" |] "On_card"
          [ property; test "a kernel" kernel ]
      in
      Printf.printf "exit code %d\n" code
  | [ "loses"; dir ] ->
      Sys.chdir dir;
      let lose () = raise (Rig.Lost (Rig.host, "memory fault")) in
      let tests =
        [
          test "the loss" (fun () -> On_card.between lose);
          test "the next" (fun () -> On_card.run ~listing ignore);
        ]
      in
      Printf.printf "exit code %d\n"
        (run ~argv:[| "on_card"; "-v" |] "On_card" tests)
  | _ -> failwith "unknown part"

let () =
  Child.play play;
  exit
    (run "Tolk.On_card"
       [
         test
           "after a kernel that stopped the GPU, one test fails and no kernel \
            runs, until its file goes" (fun () ->
             let cache = temp_dir () in
             let file =
               List.fold_left Filename.concat cache [ "tolk"; "on_card.txt" ]
             in
             let env = [ ("XDG_CACHE_HOME", Some cache) ] in
             let child part = Child.output ~env [ part; temp_dir () ] in
             let passes () =
               contains ~msg:"the test" ~sub:"2 passed" (child "runs")
             in
             passes ();
             passes ();
             ignore (child "is stopped" : string);
             equal string listing
               (In_channel.with_open_bin file In_channel.input_all);
             let shown = child "runs" in
             contains ~msg:"the reason" ~sub:file shown;
             contains ~msg:"the first test" ~sub:"1 failed" shown;
             contains ~msg:"the run" ~sub:"exit code 1" shown;
             contains ~msg:"the next" ~sub:"1 skipped" shown;
             not_contains ~msg:"the kernel" ~sub:"sent" shown;
             Sys.remove file;
             passes ());
         test "a wrong value is told by its buffer, its size and its place"
           (fun () ->
             let floats f = Array.init 4096 (fun i -> `Float (f i)) in
             let given = [ (1, floats Float.of_int) ] in
             let want =
               [ (0, floats Float.of_int); (1, floats Float.of_int) ]
             in
             let off i = Float.of_int (if i < 4090 then i else i + 1) in
             let got = [ (0, floats off); (1, floats Float.of_int) ] in
             equal (list string) [] (Vendor.differences ~given want want);
             equal (list string)
               [
                 "slot 0, 6 of 4096 elements differ: [4090] is 4091. for \
                  4090., [4091] is 4092. for 4091., [4092] is 4093. for 4092., \
                  [4093] is 4094. for 4093.";
                 "slot 1 was given 4096 elements: 0., 1., 2., 3., ...";
               ]
               (Vendor.differences ~given want got));
         test "a loss between runs fails one test, and names the suspect"
           (fun () ->
             if Sys.win32 then
               skip ~reason:"Windows has no fork: a loss ends the whole run" ();
             let env = [ ("XDG_CACHE_HOME", Some (temp_dir ())) ] in
             let shown = Child.output ~env [ "loses"; temp_dir () ] in
             contains ~msg:"the reason" ~sub:"was lost: memory fault" shown;
             contains ~msg:"the suspect" ~sub:"launched before" shown;
             contains ~msg:"the first test" ~sub:"1 failed" shown;
             contains ~msg:"the next" ~sub:"1 passed" shown);
       ])
