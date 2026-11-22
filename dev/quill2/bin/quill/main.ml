let () =
  Quill_runner.init ~interfaces:Embedded.v ~libraries:[] ~printers:[];
  if Quill_runner.started () then Quill_runner.serve () else Quill_cli.main ()
