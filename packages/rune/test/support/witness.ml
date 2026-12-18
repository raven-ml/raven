(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

(* Outcomes *)

type 'a outcome = Value of 'a | Raised of string

let outcome f =
  match f () with v -> Value v | exception Invalid_argument m -> Raised m

let outcome_t t =
  Testable.make
    ~pp:(fun ppf -> function
      | Value v -> Testable.pp t ppf v
      | Raised m -> Format.fprintf ppf "raised %S" m)
    ~equal:(fun a b ->
      match (a, b) with
      | Value a, Value b -> Testable.equal t a b
      | Raised a, Raised b -> String.equal a b
      | _ -> false)

(* Raise sites *)

let raised_at e f =
  let recording = Printexc.backtrace_status () in
  Printexc.record_backtrace true;
  let bt =
    Fun.protect ~finally:(fun () -> Printexc.record_backtrace recording)
    @@ fun () ->
    match f () with
    | _ -> fail "the call returned"
    | exception x when x = e -> Printexc.get_raw_backtrace ()
  in
  match Printexc.backtrace_slots bt with
  | Some slots when Array.length slots > 0 ->
      Option.map
        (fun (l : Printexc.location) ->
          (Filename.basename l.filename, l.line_number))
        (Printexc.Slot.location slots.(0))
  | _ -> None

let site_t = option (pair string int)

(* Bits *)

let code f = if Float.is_nan f then Int64.minus_one else Int64.bits_of_float f

type bits = int array * int64 array

let bits x = (Nx.shape x, Array.map code (Nx.to_array x))

let pp_elements pp ppf xs =
  Format.pp_print_list
    ~pp_sep:(fun ppf () -> Format.pp_print_string ppf " ")
    pp ppf (Array.to_list xs)

let bits_t =
  Testable.make
    ~pp:(fun ppf (s, b) ->
      Format.fprintf ppf "%a %a" Operand.pp_shape s
        (pp_elements (fun ppf b ->
             Format.fprintf ppf "%h" (Int64.float_of_bits b)))
        b)
    ~equal:( = )

let loop_bits ~nan =
  let zero x = x = 0L || x = Int64.min_int in
  Testable.make ~pp:(Testable.pp bits_t) ~equal:(fun (s, a) (s', b) ->
      s = s'
      && Array.length a = Array.length b
      && Array.for_all2
           (fun x y ->
             x = y || (nan && y = Int64.minus_one) || (zero x && zero y))
           a b)

type codes = int array * string array

let codes (type v s d) (x : (v, s, d) Nx.t) =
  let dt = Nx.dtype x in
  let code : v -> string =
    match Nx.Dtype.kind dt with
    | Float -> fun f -> Printf.sprintf "%Lx" (code f)
    | Complex ->
        fun c -> Printf.sprintf "%Lx,%Lx" (code c.Complex.re) (code c.im)
    | _ -> Format.asprintf "%a" (Nx.Dtype.pp_value dt)
  in
  (Nx.shape x, Array.map code (Nx.to_array x))

let codes_t =
  Testable.make
    ~pp:(fun ppf (s, c) ->
      Format.fprintf ppf "%a [%a]" Operand.pp_shape s
        (pp_elements Format.pp_print_string)
        c)
    ~equal:( = )

(* Errors *)

let error =
  Testable.with_compare
    (fun a b ->
      match Bool.compare (Float.is_nan a) (Float.is_nan b) with
      | 0 -> Float.compare a b
      | c -> c)
    float_exact

let below ?__POS__ ~msg ~than e =
  if not (e < than) then less ?__POS__ ~msg:(msg ()) error ~than e
