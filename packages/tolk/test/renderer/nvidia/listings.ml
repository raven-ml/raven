(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Listings by hand: instructions by their rows' names. *)

open Windtrap
open Tolk
open Nvidia

let named =
  let t = Hashtbl.create 256 in
  List.iter (fun (row : row) -> Hashtbl.replace t row.name row) (rows ());
  t

let ins name args =
  match Hashtbl.find_opt named name with
  | Some row -> Listing.Ins (row, args)
  | None -> failf "no row is named %S" name

(* [line] as a word that waits for what it says: no line waits for another by
   itself. *)
let word ?(cycles = 1) ?(waits = []) ?written ?read ?(kept = []) line =
  match line with
  | Listing.Ins (row, args) ->
      let control = { (delay cycles) with waits; written; read; kept } in
      Word { row; args; control }
  | Mark l -> At l
  | Align _ | Data _ -> fail "a kernel's code holds no data"

let r n = Register n
let i n = Immediate n
let p n = Register (predicate n)
let rz = r zero

(* Where a kernel's parameters start among its constants. *)
let params_at = 0x160

(* The address, in [d], of the element [n] of [bytes] bytes of the buffer that
   the parameter [param], of 8 bytes as those before it, is the address of.
   [spare] is written. *)
let element d param ~bytes ~n ~spare =
  [
    ins "mov r, imm" [ spare; i bytes ];
    ins "imad.wide.u32 r64, r, r, c[]"
      [ d; n; spare; i (params_at + (8 * param)) ];
  ]

(* Drawn lines *)

(* The times of what computes on registers. A drawn line may run on a GPU, so
   none takes an address: a drawn register holds no address that a kernel may
   read or write, and a kernel that uses another is lost. Each row that takes
   one, of constants too, is timed [Memory] and is not among these. *)
let computing =
  [ Alu; Fma; Wide; Half; Half_alu; Half_f32; Product 8; Product 16 ]
  @ [ Double; Late ]

(* A line of a row of one of [times], each time as likely as another, with
   arguments that [arg] draws for its operands. *)
let drawn_line ~arg times =
  let open Gen in
  let line (row : row) =
    let add operand args =
      map (fun (x, args) -> x :: args) (pair (arg operand) args)
    in
    let args = List.fold_right add row.operands (constant []) in
    map (fun args -> Listing.Ins (row, args)) args
  in
  let of_time time =
    List.filter (fun (row : row) -> row.code.time = time) (rows ())
    |> List.map line |> one_of
  in
  one_of (List.map of_time times)
