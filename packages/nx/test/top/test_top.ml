(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

(* [answer phrase] is what the toplevel prints for [phrase]. *)
let answer phrase =
  let b = Buffer.create 64 in
  let ppf = Format.formatter_of_buffer b in
  let phrase = !Toploop.parse_toplevel_phrase (Lexing.from_string phrase) in
  ignore (Toploop.execute_phrase true ppf phrase);
  Format.pp_print_flush ppf ();
  Buffer.contents b

let () =
  exit
  @@ run "nx_top"
       [
         test "installs Nx.pp in a toplevel without a notebook's directives"
           (fun () ->
             equal bool false
               (Option.is_some (Toploop.get_directive "install_observer"));
             equal bool false
               (Option.is_some (Toploop.get_directive "install_wait"));
             equal string
               "val t : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = float32 \
                [2] [1, 2]\n"
               (answer "let t = Nx.create Nx.float32 [| 2 |] [| 1.; 2. |];;"));
       ]
