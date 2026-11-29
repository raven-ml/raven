(* Prints what Quill_runner.interfaces returns to this program, which links the
   runner library without -linkall, with the program's path written as
   [PROGRAM]. *)
let () =
  match Sys.argv with
  | [| _; exe; object_file; root; full |] -> (
      match Quill_runner.interfaces ~tops:full ~exe ~object_file ~root () with
      | Ok _ -> print_string "Ok"
      | Error e ->
          let self = Sys.executable_name in
          let e =
            if String.starts_with ~prefix:self e then
              "PROGRAM"
              ^ String.sub e (String.length self)
                  (String.length e - String.length self)
            else e
          in
          print_string e)
  | _ ->
      prerr_endline "usage: unlinked EXE OBJECT ROOT FULL";
      exit 2
