(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type 'a box = 'a

let of_int n = n
let of_int_box _ = 0
let count = 0
let first _ = 0
let second _ = 0
let until (_ : int) = ()

let install directive f =
  match Toploop.get_directive directive with
  | Some (Directive_ident install) ->
      install (Option.get (Longident.unflatten [ "Quill_test_near_top"; f ]))
  | _ -> ()

let () =
  List.iter
    (install "install_observer")
    [ "of_int"; "of_int_box"; "count"; "first"; "second" ];
  install "install_wait" "until"
