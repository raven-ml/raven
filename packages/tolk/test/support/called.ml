open Tolk

external called : unit -> int = "tolk_test_called"
external added : unit -> int = "tolk_test_added"

let entry =
  Ops.variable ~dtype:Int64 "entry" (`Int Bigint.zero)
    (`Int (Bigint.of_int max_int))

let add_one p bytes =
  Ops.call
    (Ops.native ~writes:[ 1 ] Ops.Address)
    [ entry; p; Ops.int ~dtype:Int64 bytes; Ops.const ~dtype:Bool (`Bool true) ]
