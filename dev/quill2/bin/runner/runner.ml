let () =
  Quill_runner.init ~interfaces:Embedded.v ~libraries:[ "nx" ]
    ~printers:[ "Nx.pp" ] ~observers:[] ~waits:[];
  Quill_runner.serve ()
