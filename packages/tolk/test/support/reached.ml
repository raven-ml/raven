(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk

type space = Global | Shared
type access = { space : space; writes : bool; at : int; bytes : int }

let refuse fmt = Printf.ksprintf failwith fmt
let low x = x land 0xffff_ffff
let signed x = if low x >= 0x8000_0000 then low x - 0x1_0000_0000 else low x

let binary prg =
  let binary u = match Ops.arg u with Ops.Bytes b -> Some b | _ -> None in
  match List.find_map binary (Ops.src prg) with
  | Some obj -> obj
  | None -> refuse "the program has no machine code"

let arguments ~argument ~bytes prg =
  let params = Shape.kernel_params prg in
  let places = Renderer.Tiny_elf.layout params in
  let held = Bytes.make bytes '\000' in
  let write p (at, dt) =
    let x = Int64.of_int (argument p) in
    for k = 0 to Dtype.itemsize dt - 1 do
      Bytes.set_uint8 held (at + k)
        Int64.(to_int (logand (shift_right x (8 * k)) 0xffL))
    done
  in
  List.iter2 write params places;
  fun at ->
    if at >= 0 && at + 4 <= bytes then
      Some (low (Int32.to_int (Bytes.get_int32_le held at)))
    else None

let indices prg =
  let info =
    match Ops.arg prg with Ops.Program info -> info | _ -> refuse "no program"
  in
  let every sizes =
    let size axis =
      match List.nth_opt sizes axis with
      | None -> 1
      | Some (Ops.Int n) -> n
      | Some (Sym _) -> refuse "the program's launch is symbolic"
    in
    let x = size 0 and y = size 1 in
    List.init (x * y * size 2) (fun i -> [| i mod x; i / x mod y; i / x / y |])
  in
  (every info.global_size, every info.local_size)

let most_words = 1_000_000

let follow step =
  let rec go at left =
    if left = 0 then refuse "it runs %d words" most_words;
    match step at with Some next -> go next (left - 1) | None -> ()
  in
  go 0 most_words
