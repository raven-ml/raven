let observers =
  match Sys.getenv_opt "QUILL_TEST_OBSERVERS" with
  | Some "0" -> []
  | _ -> [ "Quill_test_box.observe" ]

let () =
  Quill_runner.before_phrase := Quill_test_box.held;
  Quill_runner.init ~interfaces:Embedded.v ~libraries:[] ~printers:[] ~observers
    ~waits:[ "Quill_test_box.wait" ];
  Quill_runner.serve ()
