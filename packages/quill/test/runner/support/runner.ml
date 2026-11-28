(* The observer and the boxes as its instances are installed unless
   QUILL_TEST_OBSERVERS is 0; the wait is. *)
let install directive path =
  match Toploop.get_directive directive with
  | Some (Directive_ident install) ->
      install (Option.get (Longident.unflatten (String.split_on_char '.' path)))
  | _ -> failwith ("the runner has no #" ^ directive)

let () =
  Quill_runner.before_phrase := Quill_test_box.held;
  Quill_runner.init ~interfaces:Embedded.v ~libraries:[] ~printers:[];
  if Sys.getenv_opt "QUILL_TEST_OBSERVERS" <> Some "0" then (
    install "install_observer" "Quill_test_box.observe";
    install "install_instances" "Quill_test_box.all");
  install "install_wait" "Quill_test_box.wait";
  Quill_runner.serve ()
