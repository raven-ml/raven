(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module D = Nx_array.Dtype

let numel s = Array.fold_left ( * ) 1 s

let position s idx =
  let k = ref 0 in
  Array.iteri (fun a i -> k := (!k * s.(a)) + i) idx;
  !k

(* How a value lies on the set: [Broadcast] holds its first row alone, read
   along the first axis by a stride of 0. *)
type layout = C_order | Reversed | Transposed | Broadcast

let layout_name = function
  | C_order -> "in C order"
  | Reversed -> "reversed"
  | Transposed -> "transposed"
  | Broadcast -> "broadcast"

type case = {
  shape : int array;
  axis : int option;
  pshape : int array;
  positions : int64 array;
  xl : layout;
  pl : layout;
}

let pp_case ppf c =
  Format.fprintf ppf "x %a %s, %s, positions %a [%a] %s" Nx_support.pp_ints
    c.shape (layout_name c.xl)
    (match c.axis with
    | Some a -> Printf.sprintf "along %d" a
    | None -> "flattened")
    Nx_support.pp_ints c.pshape
    Format.(
      pp_print_list
        ~pp_sep:(fun p () -> pp_print_string p "; ")
        (fun p v -> fprintf p "%LdL" v))
    (Array.to_list c.positions)
    (layout_name c.pl)

(* The extent of an axis along which [x] is read. *)
let read_extent c =
  match c.axis with Some a -> c.shape.(a) | None -> numel c.shape

let outside c =
  let d = Int64.of_int (read_extent c) in
  Array.exists (fun p -> p < 0L || p >= d) c.positions

(* A position of an axis of [d]: inside it mostly, else just outside it or at
   one of int64's extremes. *)
let position_in d =
  let open Gen in
  let out =
    of_list
      [
        -1L; Int64.of_int d; Int64.of_int (-d - 1); Int64.min_int; Int64.max_int;
      ]
  in
  if d = 0 then out
  else frequency [ (6, map Int64.of_int (int_range 0 (d - 1))); (1, out) ]

let extent =
  Gen.frequency
    [ (1, Gen.constant 0); (1, Gen.constant 1); (4, Gen.int_range 2 4) ]

let cases =
  let open Gen in
  let* r = int_range 1 3 in
  let* shape = array ~size:(constant r) extent in
  let* axis =
    frequency [ (1, constant None); (3, map Option.some (int_range 0 (r - 1))) ]
  in
  let* pr =
    frequency [ (2, constant 0); (2, constant 1); (4, int_range 2 3) ]
  in
  let* pshape = array ~size:(constant pr) extent in
  let* pl =
    frequency
      [
        (1, constant C_order);
        (1, constant Reversed);
        (2, constant Transposed);
        (2, constant Broadcast);
      ]
  in
  let pl =
    match pl with
    | Transposed when pr < 2 -> C_order
    | Broadcast when pr = 0 || pshape.(0) < 2 -> C_order
    | l -> l
  in
  let n = numel pshape in
  let row = if pl = Broadcast then n / pshape.(0) else n in
  let d = match axis with Some a -> shape.(a) | None -> numel shape in
  let* first = array ~size:(constant row) (position_in d) in
  let positions = Array.init n (fun k -> first.(k mod row)) in
  let+ xl = of_list [ C_order; Reversed; Transposed ] in
  let xl = if xl = Transposed && r < 2 then C_order else xl in
  { shape; axis; pshape; positions; xl; pl }

(* One element, a 0-d result, an operand of no element whose positions all lie
   outside, no position, and int64's extremes over views. *)
let examples =
  [
    {
      shape = [| 1 |];
      axis = Some 0;
      pshape = [| 1 |];
      positions = [| 0L |];
      xl = C_order;
      pl = C_order;
    };
    {
      shape = [| 1; 1 |];
      axis = None;
      pshape = [||];
      positions = [| 0L |];
      xl = Transposed;
      pl = C_order;
    };
    {
      shape = [| 0; 3 |];
      axis = Some 0;
      pshape = [| 2; 2 |];
      positions = [| 0L; -1L; 1L; Int64.max_int |];
      xl = Reversed;
      pl = Transposed;
    };
    {
      shape = [| 3; 2 |];
      axis = Some 1;
      pshape = [| 2; 0 |];
      positions = [||];
      xl = C_order;
      pl = C_order;
    };
    {
      shape = [| 4; 3 |];
      axis = Some 0;
      pshape = [| 2; 3 |];
      positions = [| Int64.min_int; 3L; 4L; -1L; Int64.max_int; 0L |];
      xl = Transposed;
      pl = Transposed;
    };
  ]

(* [v] placed by [on] and laid out as [l] there. *)
let laid on l v =
  let on v = Nx.place on v in
  match l with
  | C_order | Broadcast -> on v
  | Reversed -> Nx.flip (Nx.copy (on (Nx.flip v)))
  | Transposed -> Nx.transpose (Nx.copy (on (Nx.transpose v)))

(* The positions of [c] on [on]: under [Broadcast], their first row alone,
   broadcast along the first axis. *)
let positions_on on c =
  match c.pl with
  | Broadcast ->
      let row = Array.copy c.pshape in
      row.(0) <- 1;
      let first = Array.sub c.positions 0 (numel row) in
      Nx.broadcast_to c.pshape (Nx.place on (Nx.create D.Int64 row first))
  | l -> laid on l (Nx.create D.Int64 c.pshape c.positions)

(* nx.mli's take: the element of [x] at [j] with the position [p] holds at [j]'s
   coordinates from [axis] in place of [x]'s axis, zero outside it. *)
let law_take (type v s) set (dt : (v, s) D.t) c =
  let module G = (val set () : Nx.Devices) in
  let n = numel c.shape and pr = Array.length c.pshape in
  let s, a =
    match c.axis with Some a -> (c.shape, a) | None -> ([| n |], 0)
  in
  let r = Array.length s in
  cover "positions of several axes" (pr >= 2 && numel c.pshape > 1);
  cover "positions of no axis" (pr = 0);
  cover "the flattened operand" (c.axis = None);
  cover "a position outside the axis" (outside c);
  cover "an operand of no element" (n = 0);
  cover "axes of the operand after the positions'" (a < r - 1);
  cover "positions laid out of C order" (c.pl <> C_order);
  cover "an operand laid out of C order" (c.xl <> C_order);
  let small k = Int32.of_int ((k * 7 mod 23) - 11) in
  let x = Nx.cast dt (Nx.create D.Int32 c.shape (Array.init n small)) in
  let p = positions_on G.on c and xg = laid G.on c.xl x in
  let y =
    match c.axis with Some axis -> Nx.take ~axis p xg | None -> Nx.take p xg
  in
  let s' =
    Array.concat [ Array.sub s 0 a; c.pshape; Array.sub s (a + 1) (r - a - 1) ]
  in
  equal ~msg:"its placement" (Nx_support.placement ()) G.on (Nx.placement y);
  equal ~msg:"its shape" (array int) s' (Nx.shape y);
  let xs = Nx.to_array x and zero = (Nx.to_array (Nx.zeros dt [| 1 |])).(0) in
  let read k =
    let i = Nx_support.index s' k in
    let q = c.positions.(position c.pshape (Array.sub i a pr)) in
    if q < 0L || q >= Int64.of_int s.(a) then zero
    else
      let q = Int64.to_int q in
      xs.(position s
            (Array.init r (fun e ->
                 if e < a then i.(e) else if e = a then q else i.(e + pr - 1))))
  in
  Nx_support.equal_elements dt (Array.init (numel s') read) (Nx.to_array y)

let take set (D.Any dt) =
  prop ~examples
    (Printf.sprintf "a take of %s reads each position's element, zero outside"
       (D.name dt))
    (Gen.with_pp pp_case cases)
    (law_take set dt)

(* A take at positions of two axes and the scatter that is its transpose, by
   [Add] of small integers, exact in any order: the host's values, with
   positions and updates in C order and as transposes of arrays on the set,
   whose axes do not lie as one. *)
let test_wide set () =
  let module G = (val set () : Nx.Devices) in
  let rows = 7 and d = 5 and m = 3 and n = 4 in
  let small k seed =
    let rs = Random.State.make [| seed |] in
    Array.init k (fun _ -> Float.of_int (Random.State.int rs 9 - 4))
  in
  let x = Nx.create D.Float32 [| rows; d |] (small (rows * d) 1) in
  let at i = Int64.of_int ((i * 5 mod (rows + 2)) - 1) in
  let p = Nx.create D.Int64 [| m; n |] (Array.init (m * n) at) in
  let u = Nx.create D.Float32 [| m; n; d |] (small (m * n * d) 2) in
  let wide p = Nx.broadcast_to [| m; n; d |] (Nx.reshape [| m; n; 1 |] p) in
  let scatter idx updates into =
    Nx.Prim.eval ~by:"test"
      (Scatter { combine = Add; unique = false; axis = 0; idx; updates; into })
  in
  let taken = Nx.to_array (Nx.take ~axis:0 p x)
  and scattered = Nx.to_array (scatter (wide p) u x) in
  let swap = [ 1; 0; 2 ] in
  let on v = Nx.place G.on v in
  let pt = Nx.transpose (Nx.copy (on (Nx.transpose p)))
  and ut = Nx.transpose ~axes:swap (Nx.copy (on (Nx.transpose ~axes:swap u))) in
  List.iter
    (fun (msg, p, u) ->
      equal ~msg:(msg ^ ", a take") (array float_exact) taken
        (Nx.to_array (Nx.take ~axis:0 p (on x)));
      equal ~msg:(msg ^ ", a scatter") (array float_exact) scattered
        (Nx.to_array (scatter (wide p) u (on x))))
    [ ("in C order", on p, on u); ("as transposes", pt, ut) ]

let tests set =
  List.map (take set) D.all
  @ [
      test "a take and a scatter of several axes of positions are the host's"
        (test_wide set);
    ]
