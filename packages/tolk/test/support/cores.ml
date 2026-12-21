open Tolk

let host = [ ("CPU", Heuristic.cores Kernel_calls.host) ]

(* The host's cores, on a device taken to run its kernels' points at once, as
   a GPU's threads. *)
let at_once =
  List.map
    (fun (d, (c : Heuristic.cores)) -> (d, { c with at_once = true }))
    host
