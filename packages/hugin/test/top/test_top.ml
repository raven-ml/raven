(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

(* [answer phrase] is what the toplevel prints for [phrase] on a formatter that
   marks tags with Format's default functions, which print a tag as [<tag>], as
   the ocaml toplevel's formatter does. *)
let answer phrase =
  let b = Buffer.create 64 in
  let ppf = Format.formatter_of_buffer b in
  Format.pp_set_mark_tags ppf true;
  let phrase = !Toploop.parse_toplevel_phrase (Lexing.from_string phrase) in
  ignore (Toploop.execute_phrase true ppf phrase);
  Format.pp_print_flush ppf ();
  Buffer.contents b

let figure =
  "Hugin.line ~y:(Hugin.num (Nx.create Nx.float64 [| 3 |] [| 1.; 3.; 2. |])) ()"

let () =
  exit
  @@ run "hugin_top"
       [
         test "a figure answers as its summary, with no tag" (fun () ->
             equal bool false
               (Option.is_some (Toploop.get_directive "install_observer"));
             equal string "val fig : Hugin.t = Figure of line marks\n"
               (answer ("let fig = " ^ figure ^ ";;")));
       ]
