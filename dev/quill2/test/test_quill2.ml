(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Inputs outside quill, as a program that links the library reads them. *)

open Windtrap
module I = Quill2.Input

(* Outside quill, every input is its default. *)
let defaults =
  test "Outside quill, an input is its default" @@ fun () ->
  equal float_exact 0.001 (I.float ~min:0. ~max:1. ~default:0.001 "lr");
  equal float_exact 0.5 (I.float ~step:0.25 ~min:0. ~max:1. ~default:0.5 "half");
  equal int 3 (I.int ~min:1 ~max:9 ~default:3 "n");
  equal bool true (I.bool ~default:true "b");
  equal string "adam" (I.choice ~default:"adam" [ "sgd"; "adam" ] "o");
  equal string "" (I.text ~default:"" "t");
  equal ~msg:"read again" int 3 (I.int ~min:1 ~max:9 ~default:3 "n")

let refused =
  let row name f = (name, f) in
  cases "A declaration that cannot be is refused"
    ~id:(fun (name, _) -> name)
    [
      row "a float default below its range" (fun () ->
          I.float ~min:0. ~max:1. ~default:(-0.5) "f1" |> ignore);
      row "a float default above its range" (fun () ->
          I.float ~min:0. ~max:1. ~default:1.5 "f2" |> ignore);
      row "a nan default" (fun () ->
          I.float ~min:0. ~max:1. ~default:Float.nan "f3" |> ignore);
      row "an empty float range" (fun () ->
          I.float ~min:1. ~max:0. ~default:0.5 "f4" |> ignore);
      row "a zero step" (fun () ->
          I.float ~step:0. ~min:0. ~max:1. ~default:0.5 "f5" |> ignore);
      row "a negative step" (fun () ->
          I.float ~step:(-0.1) ~min:0. ~max:1. ~default:0.5 "f6" |> ignore);
      row "an infinite step" (fun () ->
          I.float ~step:Float.infinity ~min:0. ~max:1. ~default:0.5 "f7"
          |> ignore);
      row "an int default out of its range" (fun () ->
          I.int ~min:1 ~max:9 ~default:0 "i1" |> ignore);
      row "a choice default that is no choice" (fun () ->
          I.choice ~default:"lion" [ "sgd"; "adam" ] "c1" |> ignore);
      row "no choice" (fun () -> I.choice ~default:"" [] "c2" |> ignore);
      row "a choice given twice" (fun () ->
          I.choice ~default:"sgd" [ "sgd"; "adam"; "sgd" ] "c3" |> ignore);
      row "a label declared with another kind" (fun () ->
          ignore (I.int ~min:0 ~max:1 ~default:0 "k");
          I.bool ~default:false "k" |> ignore);
      row "a label declared with another range" (fun () ->
          ignore (I.int ~min:0 ~max:1 ~default:0 "r");
          I.int ~min:0 ~max:2 ~default:0 "r" |> ignore);
      row "a label declared with another default" (fun () ->
          ignore (I.text ~default:"a" "d");
          I.text ~default:"b" "d" |> ignore);
    ]
    (fun (_, f) -> raises_match (Exn.invalid_arg ~sub:"Quill2.Input") f)

(* A float reads as the shortest decimal that reads back as it: the text of
   each, as the shortest round trip of IEEE 754 doubles gives it. *)
let float_texts =
  let row x text = (text, x) in
  cases "A float's text is the shortest decimal that reads back as it"
    ~id:(fun (text, _) -> text)
    [
      row 0.1 "0.1";
      row 0.5 "0.5";
      row (1. /. 3.) "0.3333333333333333";
      row (0.1 +. 0.2) "0.30000000000000004";
      row (Float.ldexp 1. (-54)) "5.551115123125783e-17";
      row 1e-4 "0.0001";
    ]
    (fun (text, x) ->
      let reads = ref [] in
      Quill2.Session.set ~read:(fun r -> reads := r :: !reads) [];
      ignore (I.float ~min:0. ~max:1. ~default:x text);
      match !reads with
      | [ r ] -> equal string text r.default
      | rs -> failf "%d reads" (List.length rs))

let () = exit (run "quill2" [ defaults; refused; float_texts ])
