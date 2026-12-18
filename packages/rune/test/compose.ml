(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Operands for the transformation laws, including zero-size and one-element
   shapes, views, NaN, -0 and infinities. *)

open Windtrap

let pool =
  [|
    0.;
    -0.;
    1.;
    -1.;
    0.5;
    -2.5;
    3.;
    1e-3;
    1e30;
    -1e30;
    Float.infinity;
    Float.neg_infinity;
    Float.nan;
    7.25;
    -0.125;
  |]

type view = Plain | Flipped | Strided | Broadcast

let pp_view ppf v =
  Format.pp_print_string ppf
    (match v with
    | Plain -> "plain"
    | Flipped -> "flipped"
    | Strided -> "strided"
    | Broadcast -> "broadcast")

let shape =
  let open Gen in
  let* r = int_range 0 3 in
  array ~size:(constant r)
    (frequency [ (1, constant 0); (2, constant 1); (4, int_range 2 4) ])

let numel s = Array.fold_left ( * ) 1 s

let pp_shape ppf s =
  Format.fprintf ppf "[%s]"
    (String.concat "; " (Array.to_list (Array.map string_of_int s)))

type operand = { view : view; values : float array }

let storage view s =
  match view with
  | Plain | Flipped -> numel s
  | Strided -> numel s * 2
  | Broadcast -> if Array.length s = 0 then 1 else numel s / Int.max 1 s.(0)

let operand s =
  let open Gen in
  let* view = of_list [ Plain; Flipped; Strided; Broadcast ] in
  let n = storage view s in
  let+ values =
    array ~size:(constant n)
      (frequency
         [
           (3, map (fun i -> pool.(i)) (int_range 0 (Array.length pool - 1)));
           (2, float_range (-4.) 4.);
         ])
  in
  { view; values }

(* The operand of shape [s] at [dt], as a view of the kind drawn. *)
let make (type s) (dt : (float, s) Nx.dtype) s o : (float, s, Nx.host) Nx.t =
  let r = Array.length s in
  match o.view with
  | Plain -> Nx.create dt s o.values
  | Flipped -> Nx.flip (Nx.create dt s o.values)
  | Strided when r = 0 -> Nx.create dt s (Array.sub o.values 0 1)
  | Strided ->
      let s' = Array.copy s in
      s'.(r - 1) <- 2 * s.(r - 1);
      Nx.slice
        (List.init r (fun i -> if i = r - 1 then Nx.Rs (0, s'.(i), 2) else Nx.A))
        (Nx.create dt s' o.values)
  | Broadcast when r = 0 -> Nx.create dt s o.values
  | Broadcast ->
      let s1 = Array.copy s in
      s1.(0) <- 1;
      if s.(0) = 0 then Nx.create dt s [||]
      else Nx.broadcast_to s (Nx.create dt s1 o.values)

(* Results compared bit for bit *)

type 'a outcome = Value of 'a | Raised of string

let outcome f =
  match f () with v -> Value v | exception Invalid_argument m -> Raised m

(* A float's bits, every NaN one code: nx leaves a NaN result's sign and payload
   unspecified. *)
let code f = if Float.is_nan f then Int64.minus_one else Int64.bits_of_float f

let bits (type s d) (x : (float, s, d) Nx.t) =
  (Nx.shape x, Array.map code (Nx.to_array x))

let bits_t =
  Testable.make
    ~pp:(fun ppf (s, b) ->
      Format.fprintf ppf "%a %a" pp_shape s
        (Format.pp_print_list
           ~pp_sep:(fun ppf () -> Format.pp_print_string ppf " ")
           (fun ppf b -> Format.fprintf ppf "%h" (Int64.float_of_bits b)))
        (Array.to_list b))
    ~equal:( = )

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

(* The file's base name and the line of the first slot of the backtrace that
   [e], raised by [f ()], carries, backtraces recorded while [f] runs; [None] if
   that slot has no location. Any other outcome fails. *)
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

(* Every dtype *)

(* The operand of shape [s] at [dt], its values stored from float64. *)
let make_any (type v s) (dt : (v, s) Nx.dtype) s o : (v, s, Nx.host) Nx.t =
  let r = Array.length s in
  let create s vs = Nx.cast dt (Nx.create Nx.float64 s vs) in
  match o.view with
  | Plain -> create s o.values
  | Flipped -> Nx.flip (create s o.values)
  | Strided when r = 0 -> create s (Array.sub o.values 0 1)
  | Strided ->
      let s' = Array.copy s in
      s'.(r - 1) <- 2 * s.(r - 1);
      Nx.slice
        (List.init r (fun i -> if i = r - 1 then Nx.Rs (0, s'.(i), 2) else Nx.A))
        (create s' o.values)
  | Broadcast when r = 0 -> create s o.values
  | Broadcast ->
      let s1 = Array.copy s in
      s1.(0) <- 1;
      if s.(0) = 0 then create s [||]
      else Nx.broadcast_to s (create s1 o.values)

(* Elements as text that tells every two values apart: a float's bits, a complex
   number's two parts' bits, and other values as printed. *)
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
      Format.fprintf ppf "%a [%s]" pp_shape s
        (String.concat " " (Array.to_list c)))
    ~equal:( = )

(* Bits, but for zeros' signs, and with [nan] NaNs the second value has: a
   loop's derivative holds a tangent or cotangent of a carry at every step, a
   zero where a step gives none, whose products are zeros of either sign, and
   NaNs with an infinite partial derivative, where the steps written out have no
   term; and it sums a row's contributions as stacked rows, where the steps
   written out add each row's slice padded with [+0.]. *)
let lenient ~nan =
  let zero x = x = 0L || x = Int64.min_int in
  Testable.make ~pp:(Testable.pp bits_t) ~equal:(fun (s, a) (s', b) ->
      s = s'
      && Array.length a = Array.length b
      && Array.for_all2
           (fun x y ->
             x = y || (nan && y = Int64.minus_one) || (zero x && zero y))
           a b)
