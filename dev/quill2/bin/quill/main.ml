let () =
  Quill_runner.init ~interfaces:Embedded.v ~libraries:[] ~printers:[]
    ~observers:[] ~waits:[];
  if Quill_runner.started () then Quill_runner.serve () else Quill_cli.main ()
