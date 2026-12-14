(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type arrays = (string * Nx.host Nx.packed) list

let float_equal = Windtrap.Testable.equal Windtrap.float_exact
let pp_float = Windtrap.Testable.pp Windtrap.float_exact

let equal_elt : type v s. (v, s) Nx.dtype -> v -> v -> bool =
 fun dt ->
  match Nx.Dtype.kind dt with
  | Float -> float_equal
  | Complex ->
      fun a b -> float_equal a.Complex.re b.re && float_equal a.im b.im
  | Signed | Unsigned | Boolean -> ( = )

let pp_elt : type v s. (v, s) Nx.dtype -> Format.formatter -> v -> unit =
 fun dt ->
  match Nx.Dtype.kind dt with
  | Float -> pp_float
  | Complex ->
      fun ppf c -> Format.fprintf ppf "%a+%ai" pp_float c.re pp_float c.im
  | Signed | Unsigned | Boolean -> Nx.Dtype.pp_value dt

let equal_packed (Nx.P a) (Nx.P b) =
  match Nx.Dtype.equal_witness (Nx.dtype a) (Nx.dtype b) with
  | None -> false
  | Some Equal ->
      Nx.shape a = Nx.shape b
      && Array.for_all2 (equal_elt (Nx.dtype a)) (Nx.to_array a)
           (Nx.to_array b)

let pp_shape ppf s =
  Format.fprintf ppf "[%s]"
    (String.concat "; " (Array.to_list (Array.map string_of_int s)))

(* Elements one line per index of the leading axis, a rank-0 array on one
   line. *)
let pp_packed ppf (Nx.P a) =
  let dt = Nx.dtype a and shape = Nx.shape a in
  let elts = Nx.to_array a in
  let lines = if Array.length shape = 0 then 1 else shape.(0) in
  let row = if lines = 0 then 0 else Array.length elts / lines in
  let rows = if row = 0 then 0 else lines in
  Format.fprintf ppf "%a %a" Nx.Dtype.pp dt pp_shape shape;
  for i = 0 to rows - 1 do
    Format.fprintf ppf "@\n  ";
    if Array.length shape > 0 then Format.fprintf ppf "%d: " i;
    for j = 0 to row - 1 do
      if j > 0 then Format.pp_print_char ppf ' ';
      pp_elt dt ppf elts.((i * row) + j)
    done
  done

let pp ppf l =
  Format.pp_print_list ~pp_sep:Format.pp_force_newline
    (fun ppf (p, x) -> Format.fprintf ppf "%s %a" p pp_packed x)
    ppf l

let equal l l' =
  List.length l = List.length l'
  && List.for_all2 (fun (p, x) (p', x') -> p = p' && equal_packed x x') l l'

let arrays =
  Windtrap.Testable.make ~equal ~pp:(fun ppf l ->
      Format.fprintf ppf "@[<v>%a@]" pp l)

let flatten desc x =
  List.rev
    (Nx.Ptree.fold desc
       (fun p a acc -> (Nx.Ptree.Path.to_string p, Nx.P a) :: acc)
       x [])

let tree desc = Windtrap.Testable.contramap (flatten desc) arrays
let v dtype shape elts = Nx.P (Nx.create dtype shape elts)
