(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A copy of 64 KiB through a window over process memory that combines, 16 bytes
   at a time, as a driver writes firmware into a GPU's memory: on process memory
   it times the processor's side of a copy to write-combined memory. *)

module Window = Rig_pci.Window

external buffer : int -> int = "rig_pci_bench_memory"

let wide_span = 64 * 1024
let wide_page = String.make wide_span 'x'
let combining = Window.v ~combines:true (buffer wide_span) wide_span

let () =
  exit
    (Thumper.run "rig_pci_window"
       [
         Thumper.group "combining"
           [
             Thumper.bench "write-64KiB" (fun () ->
                 Window.write combining 0 wide_page);
           ];
       ])
