(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

exception Malformed of string

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt
let failf fmt = Printf.ksprintf failwith fmt
let malformed m = raise (Malformed m)
let malformedf fmt = Printf.ksprintf malformed fmt
let stub f = try f () with Failure m -> malformed m

let pp_shape s =
  "[" ^ String.concat "; " (Array.to_list (Array.map string_of_int s)) ^ "]"

let file name f =
  try f () with Malformed m -> raise (Malformed (name ^ ": " ^ m))

let result f = match f () with v -> Ok v | exception Malformed m -> Error m
let decode name f = result (fun () -> file name f)

let partial f =
  match f () with
  | Ok v -> Ok v
  | Error rs -> Error (`Missing rs)
  | exception Malformed m -> Error (`Malformed m)
