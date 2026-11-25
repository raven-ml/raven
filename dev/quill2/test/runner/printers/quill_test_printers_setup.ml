let () =
  Quill_runner.init ~interfaces:Embedded.v ~libraries:[ "hugin"; "talon" ]
    ~printers:[]
