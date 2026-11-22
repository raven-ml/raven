let () =
  Quill_runner.init ~interfaces:Embedded.v ~libraries:[ "nx" ]
    ~printers:[ "Nx.pp" ];
  Quill_runner.serve ()
