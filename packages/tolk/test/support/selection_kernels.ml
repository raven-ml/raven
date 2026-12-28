open Tolk

(* Values *)

let of_int dt n = Dtype.truncate dt (`Int (Bigint.of_int n))
let of_float dt x = Dtype.truncate dt (`Float x)
let is_float = Dtype.is_float
let floats = Dtype.[ Float16; Bfloat16; Float32; Float64 ]
let numbers = Dtype.ints @ floats
let every = Dtype.Bool :: numbers

(* The bounds of the integers that a float converts to and from. *)
let powers = [ 0x1p31; 0x1p32; 0x1p63; 0x1p64 ]

(* A signalling NaN of [dt]: no quiet bit, and the least payload. *)
let signalling dt =
  let w = Dtype.bitsize dt in
  let uint = List.find (fun u -> Dtype.bitsize u = w) Dtype.uints in
  let infinity = Dtype.to_bits dt (of_float dt infinity) in
  Dtype.bitcast uint dt (`Int (Bigint.add infinity Bigint.one))

let least_normal dt =
  match dt with
  | Dtype.Float16 -> 0x1p-14
  | Float64 -> 0x1p-1022
  | _ -> 0x1p-126

(* One less than halfway from a bfloat16 to the next, which is where float32
   rounds it: a conversion through one rounds twice, and up. *)
let below_half = 0x40bfffff

let edges dt : Dtype.value list =
  if Dtype.is_bool dt then [ `Bool false; `Bool true ]
  else if is_float dt then
    let small = least_normal dt in
    let finite =
      [ 0.; 0.5; 1.; 1.5; 2.5; 3.1; 1e-3; small; small /. 2.; 65504.; 65520. ]
      @ powers
    in
    let positive = List.map (of_float dt) (finite @ [ infinity; nan ]) in
    let negative = List.map (fun x -> of_float dt (-.x)) finite in
    (signalling dt :: Dtype.max dt :: Dtype.min dt :: positive)
    @ (of_float dt neg_infinity :: negative)
  else
    let near v d = Dtype.truncate dt Dtype.Value.(v + of_int d) in
    List.map (of_int dt) [ 0; 1; 2; 3; 7; 100; -1; -2; -7 ]
    @ Dtype.[ min dt; near (min dt) 1; near (max dt) (-1); max dt ]
    @ if Dtype.bitsize dt < 32 then [] else [ of_int dt below_half ]

(* A float of these has bits to its last place, and is near the others. *)
let plain dt : Dtype.value list =
  if Dtype.is_bool dt then [ `Bool false; `Bool true ]
  else if is_float dt then
    List.map (of_float dt) [ 1.1; -1.3; 0.7; -2.3; 1.9; -0.6; 3.3 ]
  else List.map (of_int dt) [ 5; -11; 23; 6; -90; 77; 13 ]

let counts dt =
  let w = Dtype.bitsize dt in
  List.map (of_int dt)
    (List.sort_uniq compare [ 0; 1; 3; w - 1; w; w + 1; 100 ])

(* Computations *)

(* What a kernel computes of one element of each of its sources, which are drawn
   among [values] and beyond if [any]. *)
type source = { dt : Dtype.t; values : Dtype.value list; any : bool }

type computation = {
  name : string;
  sources : source list;
  build : Ops.t list -> Ops.t;
}

let source dt = { dt; values = edges dt; any = true }

let computation ?(named = "") op dts build =
  let types = List.map (Format.asprintf "%a" Dtype.pp) dts in
  let name = String.concat " " ((Op.name op ^ named) :: types) in
  { name; sources = List.map source dts; build }

let alu ?named op dts =
  computation ?named op dts (fun xs -> Ops.alu (List.hd xs) op (List.tl xs))

(* An operation whose second operand is a constant. *)
let by_constant op n dt =
  computation ~named:(Printf.sprintf " by %d" n) op [ dt ] (fun xs ->
      Ops.alu (List.hd xs) op
        [ Shape.const_like (List.hd xs) (of_int dt n :> Dtype.const) ])

let no_integers = [ infinity; neg_infinity; nan; 3.7 ]
let constant_of x dt = Ops.cast (Ops.float x) dt

let by_converted op dt =
  let compared x =
    let name side = Printf.sprintf " %s %h converted" side x in
    [
      computation ~named:(name "by") op [ dt ] (fun xs ->
          Ops.alu (List.hd xs) op [ constant_of x dt ]);
      computation ~named:(name "of") op [ dt ] (fun xs ->
          Ops.alu (constant_of x dt) op xs);
    ]
  in
  List.concat_map compared no_integers

(* Powers of two, their neighbours and their negatives, near the top of [dt] and
   of its half. *)
let divisors dt =
  let w = Dtype.bitsize dt in
  let power = Bigint.shift_left Bigint.one in
  let beside n =
    Bigint.[ n; sub n one; add n one ]
    @ if Dtype.is_unsigned dt then [] else [ Bigint.neg n ]
  in
  List.concat_map (fun k -> beside (power k)) [ w / 2; w - 2 ]

let by_divisor op dt n =
  computation
    ~named:(" by " ^ Bigint.to_string n)
    op [ dt ]
    (fun xs ->
      Ops.alu (List.hd xs) op [ Shape.const_like (List.hd xs) (`Int n) ])

(* Powers of two of the type: the least and the greatest whose reciprocal is
   one, their neighbours, and others between. *)
let by_power_of_two dt =
  let top = match dt with Dtype.Float16 -> 15 | Float64 -> 1023 | _ -> 127 in
  let by k =
    computation ~named:(Printf.sprintf " by 2^%d" k) Fdiv [ dt ] (fun xs ->
        Ops.alu (List.hd xs) Fdiv
          [ Shape.const_like (List.hd xs) (`Float (Float.ldexp 1. k)) ])
  in
  List.map by [ 1; -3; top; -top; -top - 1 ]

(* The low bits of a shift by [n] in 32 bits of a narrower integer. *)
let narrowed_shift op n (from_, into) =
  let named = Format.asprintf " by %d in 32 bits to %a" n Dtype.pp into in
  computation ~named op [ from_ ] (fun xs ->
      let wide = Ops.cast (List.hd xs) Uint32 in
      let count = Shape.const_like wide (of_int Uint32 n :> Dtype.const) in
      Ops.cast (Ops.alu wide op [ count ]) into)

(* The bits of an integer from the [n]th, as a narrower one, and where [again]
   beside another reader of the shift. *)
let bits_from ?(again = false) n (from_, into) =
  let named =
    Format.asprintf " by %d to %a%s" n Dtype.pp into
      (if again then ", read again" else "")
  in
  computation ~named Shr [ from_ ] (fun xs ->
      let x = List.hd xs in
      let count = Shape.const_like x (of_int from_ n :> Dtype.const) in
      let shifted = Ops.alu x Shr [ count ] in
      let narrowed = Ops.cast shifted into in
      if again then
        Ops.alu narrowed Xor [ Ops.cast (Ops.alu shifted Xor [ x ]) into ]
      else narrowed)

(* The high half of an integer, as one of half its width. *)
let high_half ?again (from_, into) =
  bits_from ?again (Dtype.bitsize into) (from_, into)

let bits_of dt =
  let w = Dtype.bitsize dt in
  List.find (fun u -> Dtype.bitsize u = w) Dtype.uints

let shift op dt =
  let c = alu op [ dt; dt ] in
  let by = { dt; values = counts dt; any = false } in
  { c with sources = [ source dt; by ] }

(* Of a float, the values the integers of [into] hold: the others' conversion is
   undefined. *)
let convertible into from_ =
  if Dtype.is_bool into || not (is_float from_ && not (is_float into)) then
    source from_
  else
    let low = Dtype.Value.to_float (Dtype.min into)
    and high = Dtype.Value.to_float (Dtype.max into) in
    let fits v =
      let x = Float.trunc (Dtype.Value.to_float v) in
      x >= low && x <= high
      && x < Float.ldexp 1. 64
      && not (Dtype.bitsize into = 64 && x >= high)
    in
    { (source from_) with values = List.filter fits (edges from_); any = false }

let cast into from_ =
  let c =
    computation ~named:(Format.asprintf " to %a of" Dtype.pp into)
      Cast [ from_ ] (fun xs -> Ops.cast (List.hd xs) into)
  in
  { c with sources = [ convertible into from_ ] }

let bitcast into from_ =
  computation ~named:(Format.asprintf " to %a of" Dtype.pp into)
    Bitcast [ from_ ] (fun xs -> Ops.bitcast (List.hd xs) into)

(* The bits of what an operation that moves values gives, a NaN's included. *)
let moved_bits c dt =
  {
    c with
    name = "the bits of " ^ c.name;
    build = (fun xs -> Ops.bitcast (c.build xs) (bits_of dt));
  }

let like x n = Shape.const_like x (of_int (Ops.dtype x) n :> Dtype.const)
let select dt = alu Where [ Dtype.Bool; dt; dt ]

(* Conversions to and from the float of 8 bits [small]. A kernel holds one as a
   byte, so its bits are read and written, and any NaN is written as ones. *)
let to_small small from =
  computation ~named:(Format.asprintf " to %a of" Dtype.pp small) Cast [ from ]
    (fun xs ->
      let x = List.hd xs in
      let bits = Ops.bitcast (Ops.cast x small) Uint8 in
      Ops.where (Ops.ne x x) (like bits 0xff) bits)

let of_small small into =
  computation
    ~named:(Format.asprintf " to %a from %a in" Dtype.pp into Dtype.pp small)
    Cast [ Uint8 ] (fun xs -> Ops.cast (Ops.bitcast (List.hd xs) small) into)

(* A selection by a comparison of other numbers. *)
let select_by op by dt =
  computation
    ~named:(Printf.sprintf " by %s of" (Op.name op))
    Where [ by; by; dt; dt ]
    (function
      | [ a; b; x; y ] -> Ops.where (Ops.alu a op [ b ]) x y | _ -> assert false)

(* A selection of two values, or of a value and a constant, where a constant is
   below a number. *)
let select_above ?value by dt =
  computation
    ~named:
      (match value with
      | None -> " where 3 is below"
      | Some n -> Printf.sprintf " or %d where 3 is below" n)
    Where [ by; dt; dt ]
    (function
      | [ a; x; y ] ->
          let y = Option.fold value ~none:y ~some:(like x) in
          Ops.where (Ops.lt (like a 3) a) x y
      | _ -> assert false)

(* An integer of [by] converted, where it is above 3, or a value. *)
let select_converted by dt =
  computation ~named:" where 3 is below, converted, or" Where [ by; dt ]
    (function
    | [ a; y ] -> Ops.where (Ops.lt (like a 3) a) (Ops.cast a dt) y
    | _ -> assert false)

(* The opposite of a comparison of two numbers. *)
let not_less dt =
  computation ~named:" not of less of" Cmpne [ dt; dt ] (function
    | [ a; b ] -> Ops.logical_not (Ops.lt a b)
    | _ -> assert false)

(* The lesser or the greater of two numbers, as a selection by [x < y]: [y] of a
   NaN and of two zeros, or [x]. *)
let least_or_most ~least dt =
  let build = function
    | [ x; y ] ->
        let below = Ops.lt x y in
        if least then Ops.where below x y else Ops.where below y x
    | _ -> assert false
  in
  computation
    ~named:(if least then " least of" else " most of")
    Where [ dt; dt ] build

(* [c] of integers that are the bits of floats. *)
let of_bits (c : computation) =
  let float_of (s : source) : Dtype.t =
    if Dtype.bitsize s.dt = 64 then Float64 else Float32
  in
  let bits x (s : source) = Ops.bitcast x s.dt in
  {
    name = c.name ^ ", the bits of floats";
    sources = List.map (fun s -> source (float_of s)) c.sources;
    build = (fun xs -> c.build (List.map2 bits xs c.sources));
  }

(* The minimum of two values, or of one and [n]. *)
let minimum dt =
  computation ~named:" minimum" Max [ dt; dt ] (function
    | [ x; y ] -> Ops.minimum x y
    | _ -> assert false)

let minimum_by n dt =
  computation ~named:(Printf.sprintf " minimum by %d" n) Max [ dt ] (fun xs ->
      Ops.minimum (List.hd xs) (like (List.hd xs) n))

(* The maximum of [y] and the maximum of [x] and [y], which is second where
   [swapped], and has [y] first where [first]. *)
let repeated_max (first, swapped) dt =
  let named = if first then "(y, x)" else "(x, y)" in
  let named = if swapped then " y, " ^ named else " " ^ named ^ ", y" in
  computation ~named Max [ dt; dt ] (function
    | [ x; y ] ->
        let m = if first then Ops.alu y Max [ x ] else Ops.alu x Max [ y ] in
        if swapped then Ops.alu y Max [ m ] else Ops.alu m Max [ y ]
    | _ -> assert false)

(* [c] of no signalling NaN, which a maximum may quiet or keep. *)
let of_quiet (c : computation) =
  let of_ (s : source) =
    let bits = Dtype.to_bits s.dt in
    let is_quiet v = not (Bigint.equal (bits v) (bits (signalling s.dt))) in
    { s with values = List.filter is_quiet s.values; any = false }
  in
  { c with sources = List.map of_ c.sources }

(* [x], and zero where it is at most [y], or where it is not if [denied]. *)
let zero_at_most ~denied dt =
  let build = function
    | [ x; y ] ->
        let at_most = Ops.bitwise_or (Ops.lt x y) (Ops.eq x y) in
        let ordered = Ops.eq x x in
        let gate =
          if denied then
            Ops.bitwise_and ordered (Ops.eq at_most (like at_most 0))
          else at_most
        in
        Ops.where gate (like x 0) x
    | _ -> assert false
  in
  computation
    ~named:(if denied then " zero unless at most" else " zero where at most")
    Where [ dt; dt ] build

(* [x], and zero where it is at most 1, or where 1 is at most it if [above]. *)
let zero_from_one ~above dt =
  computation
    ~named:(if above then " zero from one" else " zero to one")
    Where [ dt ]
    (fun xs ->
      let x = List.hd xs in
      let one = like x 1 in
      let a, b = if above then (one, x) else (x, one) in
      Ops.where (Ops.bitwise_or (Ops.lt a b) (Ops.eq a b)) (like x 0) x)

(* What an operation makes of [x], with [y], one that a thread may do over
   [x]. *)
let changes =
  [
    ("x + y", fun x y -> Ops.add x y);
    ("x + 3", fun x _ -> Ops.add x (like x 3));
    ("x - y", fun x y -> Ops.sub x y);
    ("y - x", fun x y -> Ops.sub y x);
    ("x * y", fun x y -> Ops.mul x y);
    ("x * 3", fun x _ -> Ops.mul x (like x 3));
    ("x * y + 3", fun x y -> Ops.alu x Mulacc [ y; like x 3 ]);
    ("x * 3 + y", fun x y -> Ops.alu x Mulacc [ like x 3; y ]);
    ("y * y + x", fun x y -> Ops.alu y Mulacc [ y; x ]);
    ("y * y", fun _ y -> Ops.mul y y);
  ]

(* A [change] of [x] where it is below 1, or where it is not if [otherwise], and
   [x] elsewhere. *)
let changed_below ~otherwise (name, change) dt =
  let side = if otherwise then " unless" else " where" in
  computation
    ~named:(side ^ " below 1 " ^ name)
    Where [ dt; dt ]
    (function
      | [ x; y ] ->
          let below = Ops.lt x (like x 1) in
          if otherwise then Ops.where below x (change x y)
          else Ops.where below (change x y) x
      | _ -> assert false)

(* A selection of [dt] by comparisons of the floats [by], joined and alone. *)
let select_ordered (name, holds) by dt =
  computation ~named:(" by " ^ name) Where [ by; by; dt; dt ] (function
    | [ a; b; x; y ] -> Ops.where (holds a b) x y
    | _ -> assert false)

let orders =
  let at_most a b = Ops.bitwise_or (Ops.lt a b) (Ops.eq a b) in
  let is_nan x = Ops.ne x x in
  [
    ("at most", at_most);
    ("not at most", fun a b -> Ops.logical_not (at_most a b));
    ("not less", fun a b -> Ops.logical_not (Ops.lt a b));
    ("a number", fun a _ -> Ops.eq a a);
    ("at most or a NaN", fun a b -> Ops.bitwise_or (at_most a b) (is_nan b));
    ( "less and different",
      fun a b -> Ops.bitwise_and (Ops.lt a b) (Ops.ne b (like b 1)) );
    ( "not less and different",
      fun a b ->
        Ops.bitwise_and (Ops.logical_not (Ops.lt a b)) (Ops.ne b (like b 1)) );
    ( "at most and different",
      fun a b -> Ops.bitwise_and (at_most a b) (Ops.ne b (like b 1)) );
    ( "neither less nor equal to 1",
      fun a b ->
        Ops.logical_not (Ops.bitwise_or (Ops.lt a b) (Ops.eq a (like a 1))) );
  ]

(* A selection by three comparisons, joined by an and and an or. *)
let select_joined dt =
  computation ~named:" where b is between a and c, or c below a, of" Where
    [ dt; dt; dt ] (function
    | [ a; b; c ] ->
        let between = Ops.bitwise_and (Ops.lt a b) (Ops.lt b c) in
        Ops.where (Ops.bitwise_or between (Ops.lt c a)) a b
    | _ -> assert false)

(* A selection of which one or both values are the constants [a] and [b]. *)
let select_constants (a, b) dt =
  let named =
    let pp = Option.fold ~none:"x" ~some:string_of_int in
    Printf.sprintf " %s or %s by %s of" (pp a) (pp b) (Op.name Cmplt)
  in
  let build = function
    | [ x; y; by ] ->
        let of_ x = Option.fold ~none:x ~some:(like x) in
        Ops.where (Ops.lt by (like by 1)) (of_ x a) (of_ y b)
    | _ -> assert false
  in
  computation ~named Where [ dt; dt; Dtype.Float32 ] build

(* The bits of [x] moved left by [n], those that leave coming in on the
   right. *)
let rotated op x n =
  let right = Ops.O.(like x (Dtype.bitsize (Ops.dtype x)) - n) in
  Ops.alu (Ops.alu x Shl [ n ]) op [ Ops.alu x Shr [ right ] ]

(* By none, by some and by all of the bits. *)
let rotations op dt =
  let w = Dtype.bitsize dt in
  let by n =
    computation ~named:(Printf.sprintf " rotating by %d" n) op [ dt ] (fun xs ->
        rotated op (List.hd xs) (like (List.hd xs) n))
  in
  List.map by (List.sort_uniq compare [ 0; 1; 7; w - 1; w ])

(* What reads a rotation joins it with another word by the same instructions as
   it joins any other. *)
let rotations_read op dt =
  let read named join =
    computation ~named:(" rotating by 7" ^ named) op [ dt; dt ] (function
      | [ x; y ] -> join (rotated op x (like x 7)) y
      | _ -> assert false)
  in
  Ops.O.[ read ", added" ( + ); read ", with other bits" ( lxor ) ]

let rotation_by_another op dt =
  computation ~named:" rotating by another" op [ dt; dt ] (function
    | [ x; n ] -> rotated op x n
    | _ -> assert false)

(* Bits of three values or of constants, where one is read again or not. *)
let bits_of_three dt =
  let bits named build =
    computation ~named Or [ dt; dt; dt ] (function
      | [ x; y; z ] -> build x y z
      | _ -> assert false)
  in
  Ops.O.
    [
      bits " of a mask" (fun x y _ -> x land like x 12 lor y);
      bits " to a mask" (fun x y _ -> y lor (x land like x 12));
      bits " of two masks" (fun x y _ -> x land like x 12 lor (y land like y 3));
      bits " of masks by one" (fun x y z -> x land y lor (z land y));
      bits " of three" (fun x y z -> x lor y lor z);
      bits " and bits unlike others" (fun x y z -> x lor y lxor (z lxor x));
      bits " and not of another" (fun x y z ->
          x land (y lxor like y (-1)) lor z);
      bits " read again" (fun x y z -> x lor y lxor z * (x lor y));
    ]

(* Bits moved and cleared in two steps, of an integer and of what it converts to
   in between, then tested and joined to its own. *)
let moved_twice (dt, dt') =
  let w = Dtype.bitsize dt and w' = Dtype.bitsize dt' in
  let steps w =
    [ (Op.And, 6); (And, 0xf0); (Shl, 3); (Shl, w - 1); (Shr, 1) ]
    @ [ (Shr, w - 4) ]
  in
  let by (op, n) x = Ops.alu x op [ like x n ] in
  let twice one other =
    let named =
      let pp (op, n) = Printf.sprintf "%s %d" (Op.name op) n in
      Printf.sprintf " of %s to %s, of %s," (pp one) (Dtype.name dt') (pp other)
    in
    computation ~named Where [ dt ] (function
      | [ x ] ->
          let moved = by other (Ops.cast (by one x) dt') in
          Ops.where
            (Ops.ne moved (like moved 0))
            (Ops.bitwise_or moved (like moved 1))
            (Ops.cast x dt')
      | _ -> assert false)
  in
  List.concat_map (fun one -> List.map (twice one) (steps w')) (steps w)

(* Whether bits are set, or none is, as a boolean and as a condition. *)
let bits_set dt =
  let test op named bits =
    let holds x y = Ops.alu (bits x y) op [ like x 0 ] in
    let given build = function [ x; y ] -> build x y | _ -> assert false in
    [
      computation ~named op [ dt; dt ] (given holds);
      computation
        ~named:(Printf.sprintf " by %s%s" (Op.name op) named)
        Where [ dt; dt ]
        (given (fun x y -> Ops.where (holds x y) x y));
      computation
        ~named:(Printf.sprintf " by %s%s read again" (Op.name op) named)
        Where [ dt; dt ]
        (given (fun x y -> Ops.where (holds x y) (bits x y) y));
    ]
  in
  let on op =
    let top = Int64.to_int (Int64.shift_left (-1L) (Dtype.bitsize dt - 1)) in
    test op " of a bit" (fun x _ -> Ops.O.(x land like x 1))
    @ test op " of the highest bit" (fun x _ -> Ops.O.(x land like x top))
    @ test op " of common bits" (fun x y -> Ops.O.(x land y))
    @ test op " of unlike bits" (fun x y -> Ops.O.(x lxor y))
  in
  List.concat_map on Op.[ Cmpne; Cmpeq ]

(* Functions of three booleans: each of two with each other. *)
let booleans_of_three =
  let joins = Op.[ And; Or; Xor; Cmpne; Cmpeq; Cmplt ] in
  let of_two outer inner =
    let named =
      Printf.sprintf " of %s and of a boolean, and of two" (Op.name inner)
    in
    let on op x y = Ops.alu x op [ y ] in
    computation ~named outer
      Dtype.[ Bool; Bool; Bool ]
      (function
        | [ x; y; z ] ->
            let one = on outer (on inner x y) z in
            on Cmpne one (on outer (on inner y z) (on inner x y))
        | _ -> assert false)
  in
  List.concat_map (fun outer -> List.map (of_two outer) joins) joins

(* Sums of a value moved left and another, alone and where either is read
   again. *)
let sums_of_shifts dt =
  let sum named build =
    computation ~named Add [ dt; dt ] (function
      | [ x; y ] -> build (Ops.alu x Shl [ like x 3 ]) y
      | _ -> assert false)
  in
  Ops.O.
    [
      sum " of a shift" (fun shifted y -> shifted + y);
      sum " to a shift" (fun shifted y -> y + shifted);
      sum " of a shift read again" (fun shifted y -> (shifted + y) * shifted);
      sum " read again" (fun shifted y -> (shifted + y) * (shifted + y + y));
    ]

(* A product plus a constant, of two values or of one and a constant, and a
   constant less a product. *)
let plus_constant dt =
  computation ~named:" plus 3" Mulacc [ dt; dt ] (fun xs ->
      Ops.alu (List.hd xs) Mulacc (List.tl xs @ [ like (List.hd xs) 3 ]))

let from_constant dt =
  computation ~named:" from 3" Mulacc [ dt; dt ] (fun xs ->
      let x = List.hd xs in
      Ops.alu (Ops.alu x Neg []) Mulacc (List.tl xs @ [ like x 3 ]))

let line dt =
  computation ~named:" by 5 plus 3" Mulacc [ dt ] (fun xs ->
      let x = List.hd xs in
      Ops.alu x Mulacc [ like x 5; like x 3 ])

(* Sums whose terms are sums and differences, constants among them. *)
let sums_of_three dt =
  let sum named build =
    computation ~named Add [ dt; dt; dt ] (function
      | [ x; y; z ] -> build (x, y, z, like x 3)
      | _ -> assert false)
  in
  Ops.O.
    [
      sum " of a sum" (fun (x, y, z, _) -> x + y + z);
      sum " of two sums" (fun (x, y, z, _) -> x + y + (y + z));
      sum " less two" (fun (x, y, z, _) -> x - y - z);
      sum " less a difference" (fun (x, y, z, _) -> x - (y - z));
      sum " from 3 less two" (fun (x, y, _, three) -> three - x - y);
      sum " less 3" (fun (x, y, _, three) -> x - y - three);
    ]

(* [x] without its bits from [n] on. *)
let low n x =
  let mask = `Int Bigint.(sub (shift_left one n) one) in
  Ops.alu x And [ Shape.const_like x mask ]

(* [op] of an integer of 32 bits, extended to 64, and one of 64, in both
   orders. *)
let of_extended op ~first from =
  let dt = Dtype.Uint64 in
  let named = if first then " of extended" else " by extended" in
  computation ~named op [ from; dt ] (function
    | [ x; y ] ->
        let x = Ops.cast x dt in
        if first then Ops.alu x op [ y ] else Ops.alu y op [ x ]
    | _ -> assert false)

(* An integer that has [n] bits alone, as a float. *)
let cast_of_low n into dt =
  computation ~named:(Format.asprintf " to %a of %d bits of" Dtype.pp into n)
    Cast [ dt ] (fun xs -> Ops.cast (low n (List.hd xs)) into)

(* A product of which one or both factors have 32 bits. *)
let product_of_low ~both dt =
  let named = if both then " of 32 bits of both" else " of 32 bits of" in
  computation ~named Mul [ dt; dt ] (function
    | [ x; y ] -> Ops.mul (low 32 x) (if both then low 32 y else y)
    | _ -> assert false)

(* The product, of 64 bits, of two integers of 32, or of one and a constant. *)
let long_product by dt =
  let wide = if Dtype.is_unsigned dt then Dtype.Uint64 else Int64 in
  let product x y = Ops.mul (Ops.cast x wide) y in
  match by with
  | None ->
      computation ~named:" in 64 bits" Mul [ dt; dt ] (function
        | [ x; y ] -> product x (Ops.cast y wide)
        | _ -> assert false)
  | Some n ->
      let named = Printf.sprintf " by %d in 64 bits" n in
      computation ~named Mul [ dt ] (fun xs ->
          product (List.hd xs) (Ops.int ~dtype:wide n))

(* [a * b + c] with the opposite of each operand in [signs]. *)
let negated_operands signs dt =
  let opposite negated x = if negated then Ops.alu x Neg [] else x in
  let sign negated = if negated then '-' else '+' in
  let named = String.of_seq (Seq.map sign (List.to_seq signs)) in
  computation
    ~named:(" " ^ named ^ " of")
    Mulacc [ dt; dt; dt ]
    (fun xs ->
      match List.map2 opposite signs xs with
      | [ a; b; c ] -> Ops.alu a Mulacc [ b; c ]
      | _ -> assert false)

let computations =
  let on dts f = List.map f dts in
  let binary op dts = on dts (fun dt -> alu op [ dt; dt ]) in
  let ints = Dtype.ints and fast = Dtype.[ Float32; Float64 ] in
  let whole = Dtype.Bool :: ints in
  let whole_or_fast = whole @ fast and wide = Dtype.[ Int64; Uint64 ] in
  let whole_words = Dtype.[ Int32; Uint32 ] @ wide in
  List.concat
    [
      List.concat_map (fun op -> binary op numbers) [ Add; Sub; Mul ];
      binary Fdiv floats;
      List.concat_map (fun op -> binary op ints) [ Truncdiv; Truncmod ];
      List.concat_map (fun op -> binary op whole) [ And; Or; Xor ];
      List.concat_map (fun op -> binary op every) [ Cmplt; Cmpeq; Cmpne ];
      binary Max every;
      on every (by_constant Max 3);
      on floats (by_constant Max 0);
      on every minimum;
      on every (minimum_by 3);
      on floats (minimum_by 0);
      List.concat_map
        (fun otherwise ->
          List.concat_map
            (fun change -> on fast (changed_below ~otherwise change))
            changes)
        [ false; true ];
      List.concat_map
        (fun orders ->
          on every (repeated_max orders)
          @ on fast (fun dt ->
              of_quiet (moved_bits (repeated_max orders dt) dt)))
        [ (false, false); (false, true); (true, false); (true, true) ];
      List.concat_map (fun op -> on ints (shift op)) [ Shl; Shr ];
      List.concat_map
        (fun op -> on ints (by_constant op 3))
        [
          Add;
          Sub;
          Mul;
          Truncdiv;
          Truncmod;
          And;
          Or;
          Xor;
          Shl;
          Shr;
          Cmplt;
          Cmpeq;
        ];
      List.concat_map
        (fun op -> List.concat_map (by_converted op) Dtype.[ Int8; Uint8 ])
        [ Cmplt; Cmpeq ];
      on Dtype.[ Int32; Uint32 ] (by_constant Xor 0x12345678);
      on Dtype.[ Int64; Uint64 ] (by_constant Shl 40);
      (* One half of these is ones and the other zeros. *)
      List.concat_map
        (fun op ->
          on [ 0xffff_ffff; -0x1_0000_0000 ] (fun v -> by_constant op v Int64))
        [ And; Or; Xor ];
      List.concat_map
        (fun op ->
          on Dtype.[ Uint32; Int32 ] (of_extended op ~first:true)
          @ on Dtype.[ Uint32; Int32 ] (of_extended op ~first:false))
        [ And; Or; Xor ];
      List.concat_map
        (fun op ->
          List.concat_map (fun dt -> on (divisors dt) (by_divisor op dt)) ints)
        [ Truncdiv; Truncmod ];
      List.concat_map by_power_of_two floats;
      List.concat_map
        (fun op ->
          List.concat_map
            (fun n ->
              on
                Dtype.
                  [
                    (Uint8, Uint8);
                    (Uint8, Int8);
                    (Int8, Uint8);
                    (Uint8, Uint16);
                    (Uint16, Uint8);
                    (Int16, Uint16);
                  ]
                (narrowed_shift op n))
            [ 4; 9 ])
        Op.[ Shl; Shr ];
      on
        Dtype.
          [
            (Int64, Int32);
            (Uint64, Int32);
            (Int32, Int16);
            (Uint32, Uint16);
            (Int16, Int8);
          ]
        high_half;
      on Dtype.[ (Int64, Int32); (Uint32, Uint16) ] (high_half ~again:true);
      on [ 32; 48 ] (fun n -> bits_from n Dtype.(Uint64, Uint16));
      (* From within a lane of 32 bits. *)
      [ bits_from 38 Dtype.(Uint64, Uint32) ];
      on numbers (fun dt -> alu Neg [ dt ]);
      on floats (fun dt -> alu Trunc [ dt ]);
      on floats (fun dt -> alu Sqrt [ dt ]);
      on numbers (fun dt -> alu Mulacc [ dt; dt; dt ]);
      List.concat_map
        (fun signs -> on floats (negated_operands signs))
        [
          [ true; false; false ];
          [ false; true; true ];
          [ true; true; false ];
          [ false; false; true ];
        ];
      on every select;
      on floats (fun dt -> moved_bits (select dt) dt);
      on floats (fun dt -> moved_bits (alu Neg [ dt ]) dt);
      List.concat_map
        (fun by -> on every (select_by Cmplt by))
        Dtype.[ Int8; Int32; Uint64; Float32; Float64 ];
      List.concat_map
        (fun by ->
          on ints (select_above by)
          @ on Dtype.[ Int32; Int64 ] (select_above ~value:(-3) by))
        Dtype.[ Int32; Uint64 ];
      List.concat_map
        (fun by -> on Dtype.[ Int64; Uint64; Float64 ] (select_converted by))
        Dtype.[ Int32; Uint32 ];
      on ints not_less;
      List.concat_map sums_of_three Dtype.[ Int8; Uint16; Int32; Uint32; Int64 ];
      on Dtype.[ Int32; Uint32 ] select_joined;
      on ints (by_constant Cmplt 1);
      on floats (select_by Cmpeq Int32);
      on floats (select_by Cmpne Uint16);
      List.concat_map
        (fun order ->
          on floats (fun by -> select_ordered order by Int64)
          @ on fast (fun by -> select_ordered order by Uint8)
          @ on fast (fun by -> select_ordered order by Float64))
        orders;
      List.concat_map (fun into -> on every (cast into)) every;
      List.concat_map
        (fun small -> on floats (to_small small) @ on floats (of_small small))
        Dtype.fp8_ocp;
      List.concat_map
        (fun least ->
          on ints (least_or_most ~least)
          @ on whole_words (fun dt -> of_bits (least_or_most ~least dt))
          @ on fast (fun dt -> moved_bits (least_or_most ~least dt) dt))
        [ true; false ];
      List.concat_map
        (fun denied ->
          on fast (fun dt -> moved_bits (zero_at_most ~denied dt) dt))
        [ true; false ];
      List.concat_map
        (fun above -> on floats (zero_from_one ~above))
        [ true; false ];
      List.concat_map
        (fun constants -> on whole_or_fast (select_constants constants))
        [ (Some 0, None); (None, Some 0); (Some 3, Some 5) ];
      List.concat_map
        (fun op ->
          List.concat_map (rotations op) Dtype.uints
          @ List.concat_map (rotations_read op) Dtype.uints
          @ on Dtype.uints (rotation_by_another op))
        Op.[ Add; Or; Xor ];
      List.concat_map bits_of_three Dtype.[ Uint8; Int32; Uint32; Uint64 ];
      booleans_of_three;
      List.concat_map moved_twice
        Dtype.
          [
            (Uint32, Uint32);
            (Int32, Int32);
            (Uint8, Uint8);
            (Uint8, Uint32);
            (Int8, Uint32);
            (Uint32, Uint16);
            (Uint64, Uint32);
          ];
      List.concat_map bits_set
        Dtype.[ Int8; Uint8; Uint16; Int32; Uint32; Uint64 ];
      List.concat_map sums_of_shifts
        Dtype.[ Int8; Uint16; Int32; Uint32; Int64 ];
      on fast plus_constant;
      on fast from_constant;
      on fast line;
      List.concat_map
        (fun n ->
          List.concat_map (fun into -> on wide (cast_of_low n into)) floats)
        [ 20; 31; 32; 52; 53 ];
      List.concat_map
        (fun both -> on wide (product_of_low ~both))
        [ true; false ];
      List.concat_map
        (fun by -> on Dtype.[ Int32; Uint32 ] (long_product by))
        [ None; Some 0x51eb851f ];
      on floats (fun dt -> bitcast (bits_of dt) dt);
      on floats (fun dt -> bitcast dt (bits_of dt));
    ]

(* Kernels *)

let range ?(axis = 0) n = Ops.range ~axis_type:Weak (Int n) [ axis ]
let buffer slot n dt = Shape.placeholder ~slot [ n ] dt
let at buf i = Ops.index buf [ i ]

let upcast axis amount =
  Opt.Split { axis; amount; target = Upcast; top = false }

let sink ?(opts = []) name effects =
  Ops.sink ~kernel:(Ops.kernel_info ~name ~opts_to_apply:opts ()) effects

let i32 n = Ops.int ~dtype:Int32 n
(* One operation *)

let steps = 384
let widths = [ 1; 2; 3; 4; 5; 7; 8; 16; 32 ]
let stored width = steps / width * width

let one ?(threads = 1) c width =
  let i = range (stored width) in
  let source k s = at (buffer (k + 1) steps s.dt) i in
  let x = c.build (List.mapi source c.sources) in
  let opts =
    if width = 1 then []
    else if width <= 16 then [ upcast 0 width ]
    else [ upcast 0 16; upcast 0 (width / 16) ]
  in
  let shared =
    if threads = 1 then []
    else
      [ Opt.Split { axis = 0; amount = threads; target = Local; top = false } ]
  in
  sink ~opts:(opts @ shared) "one"
    [ Ops.end_ (Ops.store (at (buffer 0 steps (Ops.dtype x)) i) x) [ i ] ]

(* Lanes *)

(* A lane of a vector to make: one of the first or the second of two vectors
   that each fill a register, or a constant. *)
type lane = First of int | Second of int | Constant of int

(* A kernel that keeps the two vectors [whole] too loads them so. *)
type arrangement = { dt : Dtype.t; lanes : lane list; whole : bool }

let held dt = 32 / Dtype.itemsize dt

(* The [n] elements of a buffer of [dt], as one address. *)
let elements slot dt n = Ops.v Shrink ~src:[ buffer slot n dt; i32 0; i32 n ]

(* The [n] elements of a buffer negated, written to another, all in one vector:
   nothing past them is either buffer's. *)
let negative_run dt n =
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let x = at (buffer 1 n dt) i in
  let store = Ops.store (at (buffer 0 n dt) i) (Ops.neg x) in
  sink ~opts:[ upcast 0 0 ] "negative_run" [ Ops.end_ store [ i ] ]

(* The ways a vector is made of others that kernels have: a run, one lane in
   each, every other one, two vectors' lanes in turn, any half of one and any of
   another, the pairs of two, lanes of two in no order, and a column of rows of
   3 or 5 lanes, alone or beside constants. *)
let patterns dt =
  let n = held dt in
  let lanes n f = { dt; lanes = List.init n f; whole = true } in
  let in_turn from i =
    let k = from + (i / 2) in
    if i mod 2 = 0 then First k else Second k
  in
  let half = n / 2 in
  let halves a b =
    lanes n (fun i ->
        if i < half then First ((a * half) + i)
        else Second ((b * half) + i - half))
  in
  (* Of two vectors, one after the other, and from the first's start again. *)
  let column row length =
    let lane i =
      let k = row * i mod (2 * n) in
      if k < n then First k else Second (k - n)
    in
    lanes length lane
  in
  (* Every other lane of one vector from its [k]th, then of the other. *)
  let every_other k =
    lanes n (fun i ->
        let place = (2 * (i mod half)) + k in
        if i < half then First place else Second place)
  in
  let within i = i / (16 / Dtype.itemsize dt) * (16 / Dtype.itemsize dt) in
  let apart from i =
    (* in each 16 bytes alike *)
    in_turn (from + within i - (within i / 2)) i
  in
  [
    lanes n (fun i -> First i);
    lanes n (fun _ -> First 0);
    lanes n (fun _ -> First (n - 1));
    lanes n (fun i -> First (n - 1 - i));
    lanes n (fun i ->
        First (within i + ((within n - 1 - i + within i) mod half)));
    lanes half (fun i -> First (half + i));
    lanes half (fun i -> First ((2 * i) + 1));
    lanes half (in_turn 0);
    lanes half (in_turn (half / 2));
    lanes half (fun i -> if 2 * i < half then First i else Second i);
    every_other 0;
    every_other 1;
    halves 0 0;
    halves 0 1;
    halves 1 0;
    halves 1 1;
    lanes n (apart 0);
    lanes n (apart (half / 2));
    lanes n (fun i ->
        let k = i - within i in
        if 2 * k < half then First (within i + ((k + 1) mod half))
        else Second (within i + k));
    lanes n (fun i ->
        if i mod 4 < 2 then First (n - 1 - i) else Second (3 * i mod n));
    column 3 n;
    column 5 n;
    column 3 half;
    column 5 half;
    lanes n (fun i -> if i = 0 then Constant 0 else First (3 * i mod n));
    lanes half (fun i -> if i mod 2 = 0 then First i else Second i);
    lanes n (fun i -> if i mod 3 = 1 then Second i else Constant 0);
    lanes n (fun i -> if i mod 2 = 0 then First i else Constant i);
    lanes n (fun i -> Constant i);
    { (lanes n (fun _ -> First 0)) with whole = false };
    { (lanes half (fun _ -> First 0)) with whole = false };
  ]

(* A half of a vector, then fewer lanes than a half, which start within one. *)
let ends_within_a_half =
  let lanes dt places =
    { dt; lanes = List.map (fun k -> First k) places; whole = true }
  in
  let beside_a_gathered =
    { dt = Uint64; lanes = [ First 2; First 3; Second 1 ]; whole = true }
  in
  [
    lanes Uint64 [ 0; 1; 3 ];
    lanes Int32 [ 0; 1; 2; 3; 5; 6 ];
    beside_a_gathered;
  ]

(* The vector is read whole by an operation: a store of it would be cut into
   registers' lengths. *)
let negated a x =
  if Dtype.is_bool a.dt then Ops.alu x Cmpne [ Shape.const_like x (`Bool true) ]
  else Ops.alu x Neg []

let gathers ?n a =
  let n = Option.value n ~default:(held a.dt) in
  let elements slot n = elements slot a.dt n in
  let first = Ops.load (elements 1 n) []
  and second = Ops.load (elements 2 n) [] in
  let lane = function
    | First k -> Ops.index first [ i32 k ]
    | Second k -> Ops.index second [ i32 k ]
    | Constant c -> Ops.const ~dtype:a.dt (of_int a.dt c :> Dtype.const)
  in
  let out = elements 0 (List.length a.lanes) in
  let copies =
    [ Ops.store (elements 3 n) first; Ops.store (elements 4 n) second ]
  in
  sink "gathers"
    (Ops.store out (negated a (Shape.stack (List.map lane a.lanes)))
    :: (if a.whole then copies else []))

(* Kernels of more *)

type kernel = {
  name : string;
  sink : Ops.t;
  sizes : (int * Dtype.t * int) list;
}

(* The product of matrices of [rows] x [inner] and [inner] x [columns], [height]
   rows and [width] columns at a time. *)
let product ~height ~width =
  let rows = 2 * height and columns = 2 * width and inner = 9 in
  let i = range rows
  and j = range ~axis:1 columns
  and k = range ~axis:2 inner in
  let a = buffer 1 (rows * inner) Float32
  and b = buffer 2 (inner * columns) Float32
  and out = buffer 0 (rows * columns) Float32 in
  let open Ops.O in
  let term = at a ((i * int inner) + k) * at b ((k * int columns) + j) in
  let sum = Ops.reduce term Op.Add [ k ] in
  {
    name = Printf.sprintf "a product by tiles of %d x %d" height width;
    sink =
      sink
        ~opts:[ upcast 1 width; upcast 0 height ]
        "product"
        [ Ops.end_ (Ops.store (at out ((i * int columns) + j)) sum) [ i; j ] ];
    sizes =
      Stdlib.[ (1, Dtype.Float32, rows * inner); (2, Float32, inner * columns) ];
  }

(* A sum of 32 bits, read as 64. *)
let widened =
  let k = range 9 in
  let sum = Ops.reduce (at (buffer 1 9 Uint32) k) Op.Add [ k ] in
  {
    name = "a sum of uint32 as a uint64";
    sink =
      sink "widened"
        [ Ops.store (at (buffer 0 1 Uint64) (Ops.int 0)) (Ops.cast sum Uint64) ];
    sizes = [ (1, Dtype.Uint32, 9) ];
  }

(* Stores of [n] values times their sum, which hold all of them at once. *)
let held_at_once dt ~lanes n =
  let i = range lanes and x = buffer 1 (n * lanes) dt in
  let out = buffer 0 (n * lanes) dt in
  let place k = Ops.add (Ops.int (k * lanes)) i in
  let xs = List.init n (fun k -> at x (place k)) in
  let sum = List.fold_left Ops.add (List.hd xs) (List.tl xs) in
  let store k x = Ops.store (at out (place k)) (Ops.mul x sum) in
  {
    name = Format.asprintf "%d values of %d %a held at once" n lanes Dtype.pp dt;
    sink =
      sink
        ~opts:(if lanes = 1 then [] else [ upcast 0 lanes ])
        "held"
        [ Ops.end_ (Ops.group (List.mapi store xs)) [ i ] ];
    sizes = [ (1, dt, n * lanes) ];
  }

(* [out = a * b + c], the product rounded apart. *)
let elementwise n =
  let i = Ops.range ~axis_type:Global (Int n) [ 0 ] in
  let of_slot k = Ops.load (at (buffer k n Float32) i) [] in
  let value = Ops.O.((of_slot 1 * of_slot 2) + of_slot 3) in
  let store = Ops.store (at (buffer 0 n Float32) i) value in
  let split amount target =
    Opt.Split { axis = 0; amount; target; top = false }
  in
  let opts = [ split 4 Opt.Upcast; split 32 Opt.Local ] in
  {
    name = "elementwise";
    sink = sink ~opts "elementwise" [ Ops.end_ store [ i ] ];
    sizes = List.init 3 (fun k -> (k + 1, Dtype.Float32, n));
  }

(* The first element, whose address is its buffer's. *)
let first dt =
  let element k = at (buffer k 1 dt) (Ops.int 0) in
  let x = Ops.load (element 1) [] in
  let one = Shape.const_like x (of_int dt 1 :> Dtype.const) in
  {
    name = Format.asprintf "the first element, of %a" Dtype.pp dt;
    sink = sink "first" [ Ops.store (element 0) (Ops.add x one) ];
    sizes = [ (1, dt, 1) ];
  }

(* An element read and written only where its index is inside. *)
let gated dt ~lanes =
  let n = 24 in
  let i = range n in
  let open Ops.O in
  let before = i < Ops.int 17 in
  let read = at (buffer 1 17 dt) (Shape.valid i before) in
  let kept = at (buffer 2 17 dt) (Shape.valid i before) in
  let one = Shape.const_like read (of_int dt 1 :> Dtype.const) in
  let opts = if lanes = 1 then [] else [ upcast 0 lanes ] in
  {
    name = Format.asprintf "accesses of %a gated, by %d" Dtype.pp dt lanes;
    sink =
      sink ~opts "gated"
        [
          Ops.end_
            (Ops.group
               [
                 Ops.store (at (buffer 0 n dt) i) (Ops.add read one);
                 Ops.store kept (Ops.add read read);
               ])
            [ i ];
        ];
    sizes = [ (1, dt, 17); (2, dt, 17) ];
  }

(* 1 where the element's place is 100 and [x] is below -1, elsewhere the element
   of [y], with the optimisations the host chooses. No place is 100, so the
   condition, the negation of [place <> 100], folds to false in lanes. *)
let decided =
  let n = 31 in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let x = at (buffer 1 n Float32) i and y = at (buffer 2 n Int16) i in
  let apart = Ops.v Cmpne ~src:[ Ops.cast i Int64; Ops.int ~dtype:Int64 100 ] in
  let at_100 = Ops.logical_not apart in
  let gate = Ops.O.(at_100 land (x < Ops.float ~dtype:Float32 (-1.))) in
  let one = Shape.const_like y (`Int Bigint.one) in
  let store = Ops.store (at (buffer 0 n Int16) i) (Ops.where gate one y) in
  {
    name = "a condition that folds";
    sink =
      Ops.sink
        ~kernel:(Ops.kernel_info ~name:"decided" ())
        [ Ops.end_ store [ i ] ];
    sizes = [ (1, Float32, n); (2, Int16, n) ];
  }

(* Each element of a column that is below 5 and not 2, and 7 for the others. *)
let between dt =
  let i = range 24 in
  let open Ops.O in
  let x = at (buffer 1 24 dt) i in
  let chosen = (x < like x 5) land Ops.ne x (like x 2) in
  {
    name = Format.asprintf "%a between bounds" Dtype.pp dt;
    sink =
      sink "between"
        [
          Ops.end_
            (Ops.store (at (buffer 0 24 dt) i) (Ops.where chosen x (like x 7)))
            [ i ];
        ];
    sizes = [ (1, dt, 24) ];
  }

(* How the numbers that open a gate compare with a constant. *)
type side = Below | Above | At_most

(* Rows added to others where a column's element is on a [side] of 3, and 1
   stored in those rows where another's element is on that side of 5 and not
   2. *)
let gated_rows side dt =
  let i = range 6 and j = range ~axis:1 7 in
  let open Ops.O in
  let x = at (buffer 1 6 dt) i in
  let below n u =
    let n = like u n in
    match side with
    | Below -> u < n
    | Above -> n < u
    | At_most -> Ops.bitwise_or (u < n) (Ops.eq u n)
  in
  let cell = (i * int 7) + j in
  let read slot = at (buffer slot 42 dt) (Shape.valid cell (below 3 x)) in
  let y = at (buffer 2 42 dt) cell in
  let gate =
    List.fold_left ( land ) (below 3 x) [ below 5 y; Ops.ne y (like y 2) ]
  in
  {
    name =
      Format.asprintf "rows of %a gated%s" Dtype.pp dt
        (match side with
        | Below -> ""
        | Above -> " above"
        | At_most -> " at most");
    sink =
      sink "gated_rows"
        [
          Ops.end_
            (Ops.group
               [
                 Ops.store (read 3) (Ops.add (read 3) (read 2));
                 Ops.store
                   (at (buffer 4 42 dt) (Shape.valid cell gate))
                   (like y 1);
               ])
            [ i; j ];
        ];
    sizes = [ (1, dt, 6); (2, dt, 42); (3, dt, 42); (4, dt, 42) ];
  }

(* Two rows of bytes, each stored where a flag of its column is below 3, one
   narrowed from words and one copied, and a third narrowed from those words.
   Each gate is a branch, whose bytes set lanes other than the words read before
   it. *)
let two_gates =
  let i = range 6 and j = range ~axis:1 32 in
  let open Ops.O in
  let cell = (i * int 32) + j in
  let flag slot = at (buffer slot 6 Int8) i in
  let row slot dt = at (buffer slot 192 dt) cell in
  let gated slot gate = at (buffer slot 192 Int8) (Shape.valid cell gate) in
  let word = row 4 Int32 in
  let byte w = Ops.cast w Int8 in
  {
    name = "rows of bytes under two gates";
    sink =
      sink
        ~opts:[ upcast 1 16 ]
        "two_gates"
        [
          Ops.end_
            (Ops.group
               [
                 Ops.store
                   (gated 0 (flag 1 < like (flag 1) 3))
                   (byte (word + word));
                 Ops.store (gated 6 (flag 2 < like (flag 2) 3)) (row 3 Int8);
                 Ops.store (row 7 Int8) (byte (word - like word 1));
               ])
            [ i; j ];
        ];
    sizes = [ (1, Int8, 6); (2, Int8, 6); (3, Int8, 192); (4, Int32, 192) ];
  }

(* Each element of a column, written over with twice its value or, if the order
   is stated, with 7 after it was read, and the value read spread over a row of
   8. *)
let spread dt ~stated =
  let n = 4 in
  let i = range n and j = range ~axis:1 8 in
  let p = buffer 1 n dt in
  let x = Ops.load (at p i) [] in
  let write =
    if stated then
      Ops.store
        (at (Ops.after p [ x ]) i)
        (Ops.const ~dtype:dt (of_int dt 7 :> Dtype.const))
    else Ops.store (at p i) (Ops.add x x)
  in
  let place = Ops.O.((i * Ops.int 8) + j) in
  let row = Ops.end_ (Ops.store (at (buffer 0 (8 * n) dt) place) x) [ j ] in
  {
    name =
      Format.asprintf "an element of %a spread and written over%s" Dtype.pp dt
        (if stated then ", in a stated order" else "");
    sink =
      sink
        ~opts:[ upcast 1 8 ]
        "spread"
        [ Ops.end_ (Ops.group [ write; row ]) [ i ] ];
    sizes = [ (1, dt, n) ];
  }

(* The sums of the columns of a matrix, every column at a time and [terms] rows
   at once, or every row if 0: vectors of no power of two lanes. *)
let column_sums dt ~rows ~columns ~terms =
  let i = range rows and j = range ~axis:1 columns in
  let x = buffer 1 (rows * columns) dt in
  let term = at x Ops.O.((i * Ops.int columns) + j) in
  let sum = Ops.reduce term Op.Add [ i ] in
  {
    name = Format.asprintf "sums of %d rows of %d %a" rows columns Dtype.pp dt;
    sink =
      sink
        ~opts:[ upcast 0 columns; upcast 1 terms ]
        "column_sums"
        [ Ops.end_ (Ops.store (at (buffer 0 columns dt) j) sum) [ j ] ];
    sizes = [ (1, dt, rows * columns) ];
  }

(* The elements of a matrix that a reduction reads, by the place of a column in
   a row: one after another, apart, all the row before the column and it, or a
   run of the row from the column. *)
type terms = Next | Apart | Before | From

(* Each column's reduction over 8 terms, all at once. *)
let columns_reduced op terms dt =
  let n = 8 and columns = 16 in
  let i = range n and j = range ~axis:1 columns in
  let row = Ops.O.((i * int columns) + j) in
  let size, place =
    match terms with
    | Next -> (n * columns, row)
    | Apart -> (n * columns * 3, Ops.O.((row * int 3) + int 1))
    | Before -> (n, Shape.valid i (Ops.lt i j))
    | From -> (n + columns, Ops.add i j)
  in
  let value = Ops.reduce (at (buffer 1 size dt) place) op [ i ] in
  let named =
    match terms with
    | Next -> "columns"
    | Apart -> "columns apart"
    | Before -> "running rows"
    | From -> "windows"
  in
  {
    name = Format.asprintf "%s of %a by %a" named Dtype.pp dt Op.pp op;
    sink =
      sink
        ~opts:[ upcast 0 columns; upcast 1 0 ]
        "columns_reduced"
        [ Ops.end_ (Ops.store (at (buffer 0 columns dt) j) value) [ j ] ];
    sizes = [ (1, dt, size) ];
  }

(* Elements by one factor, the product or what is added to it, or both, as
   opposites. *)
let scaled signs dt =
  let n = 16 in
  let i = range n in
  let opposite negated x = if negated then Ops.alu x Neg [] else x in
  let x = at (buffer 1 n dt) i and c = at (buffer 3 n dt) i in
  let by = at (buffer 2 1 dt) (Ops.int 0) in
  let product, term = signs in
  let value = Ops.alu (opposite product x) Mulacc [ by; opposite term c ] in
  {
    name =
      Format.asprintf "%a by one factor%s%s" Dtype.pp dt
        (if product then ", taken" else "")
        (if term then " from an opposite" else "");
    sink =
      sink
        ~opts:[ upcast 0 n ]
        "scaled"
        [ Ops.end_ (Ops.store (at (buffer 0 n dt) i) value) [ i ] ];
    sizes = [ (1, dt, n); (2, dt, 1); (3, dt, n) ];
  }

(* The product of two matrices of 8 rows, both stored along the sum, whose terms
   are added at once. Each vector of outputs reads columns of the rows, loaded
   at constants. *)
let product_of_rows =
  let n = 8 in
  let size = n * n in
  let i = range n and j = range ~axis:1 n and k = range ~axis:2 n in
  let a = buffer 1 size Float64 and b = buffer 2 size Float64 in
  let open Ops.O in
  let along r = (r * int n) + k in
  let sum = Ops.reduce (at a (along i) * at b (along j)) Op.Add [ k ] in
  {
    name = "a product of rows";
    sink =
      sink
        ~opts:[ upcast 1 4; upcast 0 n; upcast 3 0 ]
        "product_of_rows"
        [
          Ops.end_
            (Ops.store (at (buffer 0 size Float64) ((i * int n) + j)) sum)
            [ i; j ];
        ];
    sizes = [ (1, Dtype.Float64, size); (2, Float64, size) ];
  }

(* A selection of int32 by lanes of two vectors of comparisons, of [dt] and of
   [dt'], or of booleans if it is their type. Each vector has [of_ dt] lanes, by
   default as many as 32 bytes hold. *)
let by_comparisons ?(of_ = held) dt dt' lanes =
  let values slot dt = Ops.load (elements slot dt (of_ dt)) [] in
  let every n dt v =
    Shape.stack
      (List.init n (fun _ -> Ops.const ~dtype:dt (of_int dt v :> Dtype.const)))
  in
  let compared slot dt =
    let x = values slot dt in
    if Dtype.is_bool dt then x else Ops.lt x (every (of_ dt) dt 1)
  in
  let first = compared 1 dt and second = compared 2 dt' in
  let lane = function
    | First k -> Ops.index first [ i32 k ]
    | Second k -> Ops.index second [ i32 k ]
    | Constant n -> Ops.const (`Bool (n > 0))
  in
  let n = List.length lanes in
  let x = Ops.load (elements 3 Int32 n) [] in
  let picked =
    Ops.where (Shape.stack (List.map lane lanes)) x (every n Int32 0)
  in
  {
    name =
      Format.asprintf "a selection of %d by comparisons of %a and %a" n Dtype.pp
        dt Dtype.pp dt';
    sink = sink "by_comparisons" [ Ops.store (elements 0 Int32 n) picked ];
    sizes = [ (1, dt, of_ dt); (2, dt', of_ dt'); (3, Int32, n) ];
  }

(* The sums of the squares of 16 runs of [terms] elements, one run after
   another, all at once. *)
let runs_summed terms dt =
  let n = 16 in
  let i = range n and j = range ~axis:1 terms in
  let x = at (buffer 1 (n * terms) dt) Ops.O.((i * int terms) + j) in
  {
    name = Format.asprintf "squares of runs of %d %a summed" terms Dtype.pp dt;
    sink =
      sink
        ~opts:[ upcast 0 n; upcast 1 0 ]
        "runs_summed"
        [
          Ops.end_
            (Ops.store
               (at (buffer 0 n dt) i)
               (Ops.reduce (Ops.mul x x) Add [ j ]))
            [ i ];
        ];
    sizes = [ (1, dt, n * terms) ];
  }

(* The elements of [dt] at the columns that compare as [op] with their row,
   whose lanes compare a counter's places. *)
let where_places op dt =
  let n = 32 in
  let i = range 5 and j = range ~axis:1 n in
  let at_place slot = at (buffer slot (5 * n) dt) Ops.O.((i * int n) + j) in
  let row = Ops.O.((i * int 7) + int 1) in
  {
    name = Format.asprintf "%a where i %a j" Dtype.pp dt Op.pp op;
    sink =
      sink
        ~opts:[ upcast 1 16 ]
        "where_places"
        [
          Ops.end_
            (Ops.store (at_place 0)
               (Ops.where (Ops.alu row op [ j ]) (at_place 1)
                  (like (at_place 1) 7)))
            [ i; j ];
        ];
    sizes = [ (1, dt, 5 * n) ];
  }

(* The greatest integer of each of [n] rows, as the float64 of its bits, or 2
   where that is below 2 or a NaN: each row has a loop of its own, so that its
   comparisons are of a scalar. *)
let greatest_of_rows n =
  let width = 8 in
  let i = range n in
  let greatest row =
    let j = range ~axis:(row + 1) width in
    let x =
      at (buffer 1 (n * width) Int64) (Ops.add j (Ops.int (row * width)))
    in
    Ops.bitcast (Ops.reduce x Op.Max [ j ]) Float64
  in
  let of_row =
    List.fold_left
      (fun rest row ->
        Ops.where (Ops.lt i (Ops.int (row + 1))) (greatest row) rest)
      (greatest (n - 1))
      (List.rev (List.init (n - 1) Fun.id))
  in
  let least = like of_row 2 in
  let replaced = Ops.alu (Ops.lt of_row least) Or [ Ops.ne of_row of_row ] in
  {
    name = Printf.sprintf "the greatest of %d rows, as floats" n;
    sink =
      sink
        ~opts:[ upcast 0 n ]
        "greatest_of_rows"
        [
          Ops.end_
            (Ops.store
               (at (buffer 0 n Float64) i)
               (Ops.where replaced least of_row))
            [ i ];
        ];
    sizes = [ (1, Int64, n * width) ];
  }

(* Integers of 64 bits as [into], chosen by comparisons of them. *)
let chosen_as into =
  let n = 16 in
  let i = range n in
  let x = at (buffer 1 n Dtype.Int64) i and y = at (buffer 2 n into) i in
  let value = Ops.where (Ops.lt x (like x 3)) (Ops.cast x into) y in
  {
    name = Format.asprintf "int64 chosen as %a" Dtype.pp into;
    sink =
      sink
        ~opts:[ upcast 0 n ]
        "chosen_as"
        [ Ops.end_ (Ops.store (at (buffer 0 n into) i) value) [ i ] ];
    sizes = [ (1, Int64, n); (2, into, n) ];
  }

(* Elements of [into], where a comparison of [dt] holds in the first half of the
   lanes and one of [dt'] in the second: the masks of one selection are then of
   two widths. *)
let by_halves dt dt' into =
  let n = 32 in
  let i = range n in
  let below slot dt =
    let x = at (buffer slot n dt) i in
    Ops.lt x (like x 3)
  in
  let holds =
    Ops.where (Ops.lt i (Ops.int (n / 2))) (below 1 dt) (below 2 dt')
  in
  let x = at (buffer 3 n into) i in
  {
    name =
      Format.asprintf "%a by comparisons of %a, then of %a" Dtype.pp into
        Dtype.pp dt Dtype.pp dt';
    sink =
      sink
        ~opts:[ upcast 0 16; upcast 0 2 ]
        "by_halves"
        [
          Ops.end_
            (Ops.store (at (buffer 0 n into) i) (Ops.where holds x (like x 7)))
            [ i ];
        ];
    sizes = [ (1, dt, n); (2, dt', n); (3, into, n) ];
  }

(* The elements of [dt] below 1 where one float64 is, 0 elsewhere. *)
let by_a_lone_comparison dt =
  let n = 16 in
  let i = range n in
  let x = at (buffer 1 n dt) i and y = at (buffer 2 1 Float64) (Ops.int 0) in
  let held = Ops.alu (Ops.lt x (like x 1)) And [ Ops.lt y (like y 1) ] in
  {
    name = Format.asprintf "%a by a comparison of one float64" Dtype.pp dt;
    sink =
      sink
        ~opts:[ upcast 0 8 ]
        "by_a_lone_comparison"
        [
          Ops.end_
            (Ops.store (at (buffer 0 n dt) i) (Ops.where held x (like x 0)))
            [ i ];
        ];
    sizes = [ (1, dt, n); (2, Dtype.Float64, 1) ];
  }

(* Vectors of 8, each lane of which is an element loaded alone, [stride] apart,
   and written over with 7 once they all are if [stored]. *)
let gathered ?(stored = false) dt ~stride =
  let n = 8 in
  let i = range 3 and x = buffer 1 (3 * n * stride) dt in
  let place k =
    let first = Ops.mul i (Ops.int (n * stride)) in
    Ops.add first (Ops.int (k * stride))
  in
  let lanes = List.init n (fun k -> Ops.load (at x (place k)) []) in
  let out =
    Ops.v Shrink ~src:[ buffer 0 (3 * n) dt; Ops.mul i (Ops.int n); i32 n ]
  in
  let over k =
    let seven = Ops.const ~dtype:dt (of_int dt 7 :> Dtype.const) in
    Ops.store (at (Ops.after x lanes) (place k)) seven
  in
  let stores = if stored then List.init n over else [] in
  {
    name =
      Format.asprintf "every %d of %a gathered%s" stride Dtype.pp dt
        (if stored then ", then written over" else "");
    sink =
      sink "gathered"
        [
          Ops.end_
            (Ops.group (stores @ [ Ops.store out (Shape.stack lanes) ]))
            [ i ];
        ];
    sizes = [ (1, dt, 3 * n * stride) ];
  }

(* Each lane of a vector of 8, repeated and added to it, where the vector's
   buffer is written over in the kernel if [stored]. *)
let repeated dt ~stored =
  let n = 8 in
  let x = Ops.load (elements 1 dt n) [] in
  let row k = Shape.stack (List.init n (fun _ -> Ops.index x [ i32 k ])) in
  let sum = List.fold_left Ops.add x (List.init n row) in
  let copy = Ops.store (elements 0 dt n) sum in
  let over =
    let at =
      Ops.v Shrink ~src:[ Ops.after (buffer 1 n dt) [ copy ]; i32 0; i32 n ]
    in
    Ops.store at (Ops.add x x)
  in
  {
    name =
      Format.asprintf "lanes of %a repeated%s" Dtype.pp dt
        (if stored then ", and written over" else "");
    sink = sink "repeated" (if stored then [ over ] else [ copy ]);
    sizes = [ (1, dt, n) ];
  }

(* A kernel whose lanes {!Heuristic} chooses. *)
let unoptimized name effects =
  Ops.sink ~kernel:(Ops.kernel_info ~name ()) effects

(* All the elements of a buffer as one, or the least of them, which is the
   complement of the greatest complement: 64 are read 8 at once. *)
let total ?(least = false) ?(n = 64) op dt =
  let i = range n in
  let complement x = if least then Ops.O.(x lxor like x (-1)) else x in
  let term = complement (at (buffer 1 n dt) i) in
  let all = complement (Ops.reduce term op [ i ]) in
  {
    name =
      Format.asprintf "%d of %a by %a%s" n Dtype.pp dt Op.pp op
        (if least then " of complements" else "");
    sink =
      (if n = 64 then sink ~opts:[ upcast 0 8 ] else unoptimized)
        "total"
        [ Ops.store (at (buffer 0 1 dt) (Ops.int 0)) all ];
    sizes = [ (1, dt, n) ];
  }

(* Rows of 16 that are each a polynomial of a row where a column's element is
   below 3, and constants elsewhere. *)
let chosen_rows dt =
  let i = range 4 and j = range ~axis:1 16 in
  let place = Ops.O.((i * Ops.int 16) + j) in
  let y = at (buffer 1 4 dt) i and x = at (buffer 2 64 dt) place in
  let step v k = Ops.add (Ops.mul v x) (like x k) in
  let value = List.fold_left step x [ 1; 2; 3; 4; 5; 6; 7 ] in
  let chosen = Ops.where (Ops.lt y (like y 3)) value (like x 1) in
  {
    name = Format.asprintf "rows of %a chosen by a column" Dtype.pp dt;
    sink =
      sink
        ~opts:[ upcast 1 8 ]
        "chosen_rows"
        [ Ops.end_ (Ops.store (at (buffer 0 64 dt) place) chosen) [ i; j ] ];
    sizes = [ (1, dt, 4); (2, dt, 64) ];
  }

(* 8 elements loaded apart, and their bits as [bits]: the lanes of one vector,
   and some lanes of the other alone. *)
let beside_their_bits dt bits =
  let n = 8 in
  let x = buffer 1 (3 * n) dt in
  let load k = Ops.load (at x (Ops.int (3 * k))) [] in
  let lanes = List.init n load in
  let of_ x = Ops.bitcast x bits in
  let lane k = Ops.index (of_ (Shape.stack lanes)) [ i32 k ] in
  let store slot dt n v = Ops.store (elements slot dt n) v in
  {
    name =
      Format.asprintf "elements of %a beside their bits as %a" Dtype.pp dt
        Dtype.pp bits;
    sink =
      sink "beside_their_bits"
        [
          store 0 dt n (Shape.stack lanes);
          store 2 bits n (Shape.stack (List.map of_ lanes));
          store 3 bits 4 (Shape.stack (List.map lane [ 1; 6; 3; 1 ]));
        ];
    sizes = [ (1, dt, 3 * n) ];
  }

(* The sums of 8 integers with themselves, made as one vector, whose lanes are
   each stored apart as [bits]. *)
let lanes_as dt bits =
  let n = 8 in
  let x = Ops.load (elements 1 dt n) [] in
  let sums = Ops.add x x in
  let store k =
    let lane = Ops.bitcast (Ops.index sums [ i32 k ]) bits in
    Ops.store (at (buffer 0 (3 * n) bits) (Ops.int (3 * k))) lane
  in
  {
    name = Format.asprintf "lanes of %a as %a" Dtype.pp dt Dtype.pp bits;
    sink = sink "lanes_as" (List.init n store);
    sizes = [ (1, dt, n) ];
  }

(* A loop whose trips are 3 where a float is below 1, and 5 elsewhere, each
   adding one. *)
let trips_by_a_float =
  let x = at (buffer 1 1 Float32) (Ops.int 0) in
  let trips = Ops.where (Ops.lt x (like x 1)) (i32 3) (i32 5) in
  let i = Ops.range ~axis_type:Loop ~dtype:Int32 (Sym trips) [ 0 ] in
  {
    name = "a loop whose trips a comparison of floats gives";
    sink =
      sink "trips"
        [
          Ops.end_
            (Ops.store (at (buffer 0 5 Int32) i) (Ops.add i (i32 1)))
            [ i ];
        ];
    sizes = [ (1, Dtype.Float32, 1) ];
  }

(* A loop of 2^26 x + 3 trips, or of none where that is negative, for the least
   [x] of an element and 0. Its length is of 64 bits: 32 hold it where [x] is at
   least -32, and are 3 where [x] is -64 or -128. *)
let counts_a_long_length =
  let read = Ops.load (at (buffer 1 1 Int8) (Ops.int 0)) [] in
  let x = Ops.where (Ops.lt read (like read 0)) read (like read 0) in
  let length = Ops.O.((Ops.cast x Int64 * int 0x4000000) + int 3) in
  let i = Ops.range ~dtype:Int64 (Sym length) [ 0 ] in
  let store = Ops.store (at (buffer 0 5 Int32) i) (Ops.cast i Int32) in
  {
    name = "a loop of a length of 64 bits";
    sink = sink "length" [ Ops.end_ store [ i ] ];
    sizes = [ (1, Dtype.Int8, 1) ];
  }

(* Vectors of one shape before a loop that may run no trip, of two others in it
   and of the last of these after it: 4 float64 doubled, then 8 int8 widened on
   each trip, then 8 int32 doubled. *)
let around_a_loop =
  let x = at (buffer 1 1 Float32) (Ops.int 0) in
  let trips = Ops.where (Ops.lt x (like x 1)) (i32 0) (i32 3) in
  let i = Ops.range ~axis_type:Loop ~dtype:Int32 (Sym trips) [ 0 ] in
  let doubled slot dt n =
    let x = Ops.load (elements slot dt n) [] in
    Ops.add x x
  in
  let before = Ops.store (elements 2 Float64 4) (doubled 2 Float64 4) in
  let row slot dt deps =
    let buf = buffer slot 24 dt in
    let buf = if deps = [] then buf else Ops.after buf deps in
    Ops.v Shrink ~src:[ buf; Ops.mul i (i32 8); i32 8 ]
  in
  let widened = Ops.cast (Ops.load (row 3 Int8 []) []) Dtype.Int32 in
  let loop = Ops.end_ (Ops.store (row 4 Int32 [ before ]) widened) [ i ] in
  let out =
    Ops.v Shrink ~src:[ Ops.after (buffer 0 8 Int32) [ loop ]; i32 0; i32 8 ]
  in
  {
    name = "vectors around a loop that may run no trip";
    sink = sink "around_a_loop" [ Ops.store out (doubled 5 Int32 8) ];
    sizes =
      Dtype.
        [
          (1, Float32, 1);
          (2, Float64, 4);
          (3, Int8, 24);
          (4, Int32, 24);
          (5, Int32, 8);
        ];
  }

(* The sum over [j] of [x] at [3 - i], which no lane of [j] changes, where a
   load whose gate never holds is not 1, and elsewhere of other elements, or if
   [same] of that one again, once what selects it has folded. *)
let selects_by_no_load ~same opts =
  let i = range 4 and j = range ~axis:1 4 in
  let x = buffer 1 16 Int32 and gates = buffer 2 4 Int32 in
  let got = at gates (Shape.valid j (Ops.lt i (Ops.int 0))) in
  let here = at x (Ops.sub (Ops.int 3) i) in
  let other = at x (Ops.add (Ops.mul i (Ops.int 4)) j) in
  let sum =
    if same then
      let never = at gates (Shape.valid i (Ops.lt i (Ops.int 0))) in
      let again = Ops.where (Ops.ne never (i32 1)) here (at x i) in
      Ops.where (Ops.ne (at gates j) (i32 1)) again here
    else Ops.where (Ops.ne got (i32 1)) here other
  in
  let sum = Ops.reduce sum Op.Add [ j ] in
  {
    name =
      Printf.sprintf "a sum selected by a load of no element%s, %d axes by 2"
        (if same then ", between equals" else "")
        (List.length opts);
    sink =
      sink ~opts "selects_by_no_load"
        [ Ops.end_ (Ops.store (at (buffer 0 4 Int32) i) sum) [ i ] ];
    sizes = Dtype.[ (1, Int32, 16); (2, Int32, 4) ];
  }

(* A constant stored in every third element. *)
let constant dt =
  let i = range 5 and x = of_int dt (-3) in
  let place = Ops.O.(i * Ops.int 3) in
  let x = Ops.const ~dtype:dt (x :> Dtype.const) in
  {
    name = Format.asprintf "a constant of %a" Dtype.pp dt;
    sink =
      sink "constant"
        [ Ops.end_ (Ops.store (at (buffer 0 15 dt) place) x) [ i ] ];
    sizes = [ (0, dt, 15) ];
  }

(* Each row of a matrix with one element of a column, by each operation whose
   instruction may take one number beside a vector, on either side of it. *)
let beside_one dt =
  let rows = 3 and n = 16 in
  let i = range rows and j = range ~axis:1 n in
  let place = Ops.O.((i * Ops.int n) + j) in
  let x = at (buffer 0 (rows * n) dt) place and by = at (buffer 1 rows dt) i in
  let quotients =
    if is_float dt then [ Ops.alu x Fdiv [ by ]; Ops.alu by Fdiv [ x ] ] else []
  in
  let results =
    [
      Ops.mul x by;
      Ops.alu x Mulacc [ by; x ];
      Ops.alu x Sub [ by ];
      Ops.alu by Sub [ x ];
      Ops.where (Ops.alu x Cmpne [ by ]) by x;
      Ops.where (Ops.lt x by) x by;
      Ops.where (Ops.lt x by) by x;
    ]
    @ quotients
  in
  let store k value =
    Ops.store (at (buffer (2 + k) (rows * n) dt) place) value
  in
  {
    name = Format.asprintf "rows of %a with one number" Dtype.pp dt;
    sink =
      sink
        ~opts:[ upcast 1 8 ]
        "beside_one"
        [ Ops.end_ (Ops.group (List.mapi store results)) [ i; j ] ];
    sizes = [ (0, dt, rows * n); (1, dt, rows) ];
  }

(* Five values, each with a constant of its own in place of one below zero. A
   vector of them leaves one lane over. *)
let floored dt =
  let n = 5 in
  let i = range n in
  let x = at (buffer 1 n dt) i in
  let floor = Ops.where (Ops.lt i (Ops.int 1)) (like x 3) (like x 0) in
  let value = Ops.where (Ops.lt x (like x 0)) floor x in
  {
    name = Format.asprintf "five of %a or a constant each" Dtype.pp dt;
    sink =
      sink
        ~opts:[ upcast 0 n ]
        "floored"
        [ Ops.end_ (Ops.store (at (buffer 0 n dt) i) value) [ i ] ];
    sizes = [ (1, dt, n) ];
  }

(* The elements that a register or one upcast holds plus one, read and stored
   from the second on. *)
let from_the_second dt =
  let n = min 16 (held dt) in
  let i = range n in
  let past slot = at (buffer slot (n + 1) dt) Ops.O.(i + Ops.int 1) in
  let sum = Ops.add (past 1) (like (past 1) 1) in
  {
    name = Format.asprintf "%d %a from the second element" n Dtype.pp dt;
    sink =
      sink
        ~opts:[ upcast 0 0 ]
        "from_the_second"
        [ Ops.end_ (Ops.store (past 0) sum) [ i ] ];
    sizes = [ (1, dt, n + 1) ];
  }

(* Each integer, its bits changed by one of two constants, chosen by whether it
   and a float are both below 3. *)
let changed_by_two_files n =
  let i = range n in
  let x = at (buffer 1 n Int32) i and y = at (buffer 2 n Float32) i in
  let both = Ops.alu (Ops.lt x (like x 3)) And [ Ops.lt y (like y 3) ] in
  let chosen = Ops.where both (i32 (-1)) (i32 (-3)) in
  {
    name = Printf.sprintf "%d changed by an integer and a float below 3" n;
    sink =
      sink "changed_by_two_files"
        [
          Ops.end_
            (Ops.store (at (buffer 0 n Int32) i) (Ops.alu chosen Xor [ x ]))
            [ i ];
        ];
    sizes = [ (1, Int32, n); (2, Float32, n) ];
  }

(* The least of each element of two registers and the number of its register, as
   a kernel says it: the complement of the greatest of their complements. The
   lanes of each register have one constant. *)
let least_by_register dt =
  let n = 2 * held dt in
  let i = range n in
  let x = at (buffer 1 n dt) i in
  let complement x = Ops.alu x Xor [ like x (-1) ] in
  let number = Ops.cast (Ops.alu i Truncdiv [ Ops.int (held dt) ]) dt in
  let least = complement (Ops.alu (complement x) Max [ complement number ]) in
  {
    name = Format.asprintf "the least of %a and their register's" Dtype.pp dt;
    sink =
      sink
        ~opts:[ upcast 0 n ]
        "least_by_register"
        [ Ops.end_ (Ops.store (at (buffer 0 n dt) i) least) [ i ] ];
    sizes = [ (1, dt, n) ];
  }

(* The least of a row's element and a number that is -1 at each column, found
   once the kernel has lanes: a column is no NaN. *)
let least_of_rows dt =
  let rows = 2 and columns = held dt in
  let i = range rows and j = range ~axis:1 columns in
  let place = Ops.O.((i * Ops.int columns) + j) in
  let complement x = Ops.alu x Xor [ like x (-1) ] in
  let column = Ops.cast j Float64 in
  let int n = Ops.const ~dtype:dt (of_int dt n :> Dtype.const) in
  let zero = Ops.where (Ops.alu column Cmpne [ column ]) (int 1) (int 0) in
  let most = Ops.alu zero Max [ complement (at (buffer 1 rows dt) i) ] in
  {
    name = Format.asprintf "the least of rows of %a and -1" Dtype.pp dt;
    sink =
      sink
        ~opts:[ upcast 1 columns ]
        "least_of_rows"
        [
          Ops.end_
            (Ops.store
               (at (buffer 0 (rows * columns) dt) place)
               (complement most))
            [ i; j ];
        ];
    sizes = [ (1, dt, rows) ];
  }

(* The lane of a vector of [n], a power of two, at a place loaded as the kernel
   runs. *)
let at_a_loaded_place v n =
  let place = Ops.load (at (buffer 2 1 Int32) (Ops.int 0)) [] in
  Ops.index v [ Ops.alu place And [ like place (n - 1) ] ]

(* A lane of the bits of 8 floats, with some of them changed. *)
let changed_at_a_loaded_place =
  let n = 8 in
  let bits = Ops.bitcast (Ops.load (elements 1 Float32 n) []) Int32 in
  let lane = at_a_loaded_place bits n in
  {
    name = "the bits of a float at a loaded place, changed";
    sink =
      sink "changed_at_a_loaded_place"
        [
          Ops.store
            (at (buffer 0 1 Int32) (Ops.int 0))
            (Ops.alu lane Xor [ like lane 5 ]);
        ];
    sizes = [ (1, Float32, n); (2, Int32, 1) ];
  }

(* One of 32 comparisons, whose results fill two registers of 128 bits as
   bytes. *)
let compared_at_a_loaded_place =
  let n = 32 in
  let of_slot slot = Ops.load (elements slot Int8 n) [] in
  let lane = at_a_loaded_place (Ops.lt (of_slot 1) (of_slot 3)) n in
  {
    name = "a comparison at a loaded place";
    sink =
      sink "compared_at_a_loaded_place"
        [
          Ops.store
            (at (buffer 0 1 Int32) (Ops.int 0))
            (Ops.where lane (i32 7) (i32 5));
        ];
    sizes = [ (1, Int8, n); (2, Int32, 1); (3, Int8, n) ];
  }

let kernels =
  List.concat
    [
      [ product ~height:4 ~width:16; product ~height:6 ~width:16; widened ];
      [
        held_at_once Float32 ~lanes:1 40;
        held_at_once Int64 ~lanes:1 40;
        held_at_once Float32 ~lanes:8 40;
        held_at_once Int32 ~lanes:8 20;
      ];
      List.concat_map
        (fun dt -> [ gated dt ~lanes:1; gated dt ~lanes:8 ])
        Dtype.[ Uint8; Int32; Float16; Float32; Float64 ];
      List.concat_map
        (fun side ->
          List.map (gated_rows side) Dtype.[ Uint32; Int64; Float32; Uint8 ])
        [ Below; Above; At_most ];
      List.map between Dtype.[ Uint32; Int64; Float32; Uint8 ];
      List.map constant every;
      [ decided; two_gates ];
      List.concat_map
        (fun dt ->
          List.map (fun op -> total op dt) Op.[ Add; Mul; Max ]
          @ [ total ~least:true Max dt ]
          @ List.map (fun n -> total ~n Max dt) [ 33; 63; 201 ]
          @ [ total ~n:67 Add dt; total ~n:1000 Mul dt ])
        Dtype.ints;
      List.map chosen_rows Dtype.[ Float32; Float64; Int32; Uint8 ];
      [
        beside_their_bits Float32 Int32;
        beside_their_bits Float64 Uint64;
        beside_their_bits Int16 Float16;
        lanes_as Int16 Float16;
        lanes_as Uint16 Bfloat16;
        lanes_as Int32 Float32;
        lanes_as Uint64 Float64;
      ];
      List.concat_map
        (fun dt -> [ spread dt ~stated:false; spread dt ~stated:true ])
        Dtype.[ Float32; Float16; Float64; Int32; Uint8 ];
      [
        column_sums Float64 ~rows:5 ~columns:3 ~terms:0;
        column_sums Float64 ~rows:16 ~columns:3 ~terms:0;
        column_sums Float32 ~rows:8 ~columns:6 ~terms:4;
        product_of_rows;
      ];
      List.concat_map
        (fun terms ->
          List.concat_map
            (fun op ->
              List.map (columns_reduced op terms)
                Dtype.[ Float32; Float64; Int32; Uint8; Int64 ])
            Op.[ Add; Mul; Max ])
        [ Next; Apart; Before; From ];
      List.concat_map
        (fun signs -> List.map (scaled signs) floats)
        [ (true, false); (false, true); (true, true) ];
      List.concat_map
        (fun dt ->
          [
            gathered dt ~stride:1;
            gathered dt ~stride:3;
            gathered dt ~stride:3 ~stored:true;
          ])
        Dtype.[ Int8; Uint8; Int16; Int32; Float16; Float32 ];
      List.map by_a_lone_comparison Dtype.[ Float32; Float64; Int16; Uint8 ];
      List.concat_map
        (fun terms ->
          List.map (runs_summed terms)
            Dtype.[ Float32; Float64; Int32; Int64; Uint8 ])
        [ 2; 4 ];
      List.concat_map
        (fun op ->
          List.map (where_places op) Dtype.[ Float32; Float64; Int32; Uint8 ])
        Op.[ Cmplt; Cmpeq; Cmpne ];
      List.map chosen_as Dtype.[ Int32; Uint16; Int8; Float32; Float64 ];
      (let compared = Dtype.[ Float64; Int64; Float32; Int32; Int16; Uint8 ] in
       let pairs = List.concat_map (fun a -> List.map (by_halves a) compared) in
       List.concat_map
         (fun of_pair -> List.map of_pair Dtype.[ Uint8; Int16; Float32 ])
         (pairs compared));
      List.concat_map
        (fun dt -> [ repeated dt ~stored:false; repeated dt ~stored:true ])
        Dtype.[ Float32; Float64; Float16; Int32 ];
      [ trips_by_a_float; counts_a_long_length; around_a_loop ];
      List.map greatest_of_rows [ 2; 3; 4 ];
      List.concat_map
        (fun same ->
          List.map (selects_by_no_load ~same)
            [ []; [ upcast 1 2 ]; [ upcast 1 2; upcast 0 2 ] ])
        [ false; true ];
      List.map beside_one Dtype.[ Float16; Float32; Int32; Uint32 ];
      List.map floored Dtype.[ Float16; Float32; Float64; Int32 ];
      List.map from_the_second numbers;
      [
        by_comparisons Float64 Float32 [ First 0; First 3; Second 6; Second 7 ];
        by_comparisons Float32 Float64 [ First 6; First 7; Second 0; Second 3 ];
        by_comparisons Int64 Int16 [ First 0; First 3; Second 14; Second 15 ];
        by_comparisons Uint8 Int32 [ First 30; First 31; Second 6; Second 7 ];
        by_comparisons ~of_:(Fun.const 4) Int32 Bool
          [ First 0; First 1; Second 2; Second 3 ];
        by_comparisons ~of_:(Fun.const 4) Float32 Int8
          [ First 0; Second 1; Second 2; Second 3 ];
        by_comparisons ~of_:(Fun.const 2) Int64 Int16 [ First 1; Second 1 ];
      ];
      [
        changed_by_two_files 9;
        changed_at_a_loaded_place;
        compared_at_a_loaded_place;
      ];
      List.map least_by_register Dtype.[ Int32; Uint32; Int64; Uint64 ];
      List.map least_of_rows Dtype.[ Int32; Int64 ];
    ]

(* Kernels whose lanes {!Heuristic} chooses. *)

(* A sum of products of each element by itself and constants, which has many
   operations for each step of its longest chain. *)
let polynomials dt n =
  let i = range n in
  let x = at (buffer 1 n dt) i in
  let power k = Ops.mul (Ops.add x (like x k)) (Ops.add x (like x (k + 1))) in
  let rec sum = function
    | [ x ] -> x
    | xs ->
        let half = List.length xs / 2 in
        Ops.add (sum (List.take half xs)) (sum (List.drop half xs))
  in
  let value = sum (List.init 16 power) in
  {
    name = Format.asprintf "sums of 16 products of %d %a" n Dtype.pp dt;
    sink =
      unoptimized "polynomials"
        [ Ops.end_ (Ops.store (at (buffer 0 n dt) i) value) [ i ] ];
    sizes = [ (1, dt, n) ];
  }

(* Each place of [n], plus 7, as [dt]. *)
let places dt n =
  let i = range n in
  let place = Ops.cast (Ops.add i (Ops.int 7)) dt in
  {
    name = Format.asprintf "%d places as %a" n Dtype.pp dt;
    sink =
      unoptimized "places"
        [ Ops.end_ (Ops.store (at (buffer 0 n dt) i) place) [ i ] ];
    sizes = [];
  }

(* Each element, replaced by the sum of its square and 1. *)
let squared_in_place dt n =
  let i = range n in
  let x = buffer 0 n dt in
  let value = Ops.add (Ops.mul (at x i) (at x i)) (like (at x i) 1) in
  {
    name = Format.asprintf "%d %a squared in place" n Dtype.pp dt;
    sink = unoptimized "squared" [ Ops.end_ (Ops.store (at x i) value) [ i ] ];
    sizes = [ (0, dt, n) ];
  }

(* Two buffers that take each other's elements, plus 1, in one loop or, if
   [apart], in two of one range. *)
let swapped ~apart dt n =
  let i = range n in
  let x = buffer 0 n dt and y = buffer 1 n dt in
  let a = Ops.load (at x i) [] and b = Ops.load (at y i) [] in
  let store buf v =
    let buf = Ops.after buf [ a; b ] in
    Ops.store (at buf i) (Ops.add v (like v 1))
  in
  let stores = [ store x b; store y a ] in
  {
    name =
      Format.asprintf "%d %a swapped%s" n Dtype.pp dt
        (if apart then ", stored apart" else "");
    sink =
      unoptimized "swapped"
        (if apart then List.map (fun s -> Ops.end_ s [ i ]) stores
         else [ Ops.end_ (Ops.group stores) [ i ] ]);
    sizes = [ (0, dt, n); (1, dt, n) ];
  }

(* Each row of a matrix, plus one element of a column. *)
let rows_plus_column dt rows n =
  let i = range rows and j = range ~axis:1 n in
  let place = Ops.O.((i * Ops.int n) + j) in
  let sum =
    Ops.add (at (buffer 1 (rows * n) dt) place) (at (buffer 2 rows dt) i)
  in
  {
    name = Format.asprintf "%d rows of %d %a plus a column" rows n Dtype.pp dt;
    sink =
      unoptimized "rows_plus_column"
        [
          Ops.end_ (Ops.store (at (buffer 0 (rows * n) dt) place) sum) [ i; j ];
        ];
    sizes = [ (1, dt, rows * n); (2, dt, rows) ];
  }

(* The elements of a matrix of 2 columns where a condition holds, 0 elsewhere:
   the first column's is a comparison and the second's a boolean of memory. *)
let by_joined_conditions rows =
  let size = 2 * rows in
  let i = range rows and j = range ~axis:1 2 in
  let place = Ops.O.((i * Ops.int 2) + j) in
  let x = at (buffer 1 size Int32) place in
  let c =
    Ops.where
      (Ops.lt j (Ops.int 1))
      (Ops.lt x (like x 2))
      (at (buffer 2 size Bool) place)
  in
  let z = at (buffer 3 size Int16) place in
  let picked = Ops.where c z (like z 0) in
  {
    name = Printf.sprintf "%d rows by a condition for each column" rows;
    sink =
      unoptimized "by_joined_conditions"
        [
          Ops.end_ (Ops.store (at (buffer 0 size Int16) place) picked) [ i; j ];
        ];
    sizes = [ (1, Dtype.Int32, size); (2, Bool, size); (3, Int16, size) ];
  }

(* The elements at each place where comparisons of integers of several widths
   hold together, and at the opposite place elsewhere: an address is a scalar,
   chosen by the flags of each comparison in its turn. *)
let placed_by_comparisons n =
  let i = range n in
  let below slot dt =
    Ops.lt (at (buffer slot n dt) i) (like (at (buffer slot n dt) i) 3)
  in
  let c =
    Ops.alu (Ops.alu (below 2 Int32) And [ below 3 Int64 ]) Or [ below 4 Uint8 ]
  in
  let last = Ops.int (n - 1) in
  let place = Ops.where c i Ops.O.(last - i) in
  {
    name = Printf.sprintf "%d elements at places chosen by comparisons" n;
    sink =
      unoptimized "placed_by_comparisons"
        [
          Ops.end_
            (Ops.store (at (buffer 0 n Int32) i) (at (buffer 1 n Int32) place))
            [ i ];
        ];
    sizes = [ (1, Dtype.Int32, n); (2, Int32, n); (3, Int64, n); (4, Uint8, n) ];
  }

(* [rows] rows of 8 products, the rows of a factor and of the result apart. *)
let spaced_rows dt rows =
  let i = range rows and j = range ~axis:1 8 in
  let of_row n = Ops.O.((i * Ops.int n) + j) in
  let product =
    Ops.mul
      (at (buffer 1 (rows * 32) dt) (of_row 32))
      (at (buffer 2 (rows * 8) dt) (of_row 8))
  in
  let out = at (buffer 0 (rows * 16) dt) (of_row 16) in
  {
    name = Format.asprintf "%d spaced rows of 8 %a" rows Dtype.pp dt;
    sink =
      unoptimized "spaced_rows" [ Ops.end_ (Ops.store out product) [ i; j ] ];
    sizes = [ (1, dt, rows * 32); (2, dt, rows * 8) ];
  }

(* [n] matrices of 2 by 2, each row times 1 more than its place. The rows stand
   before the matrices in the kernel. *)
let small_matrices dt n =
  let m = range n and i = range ~axis:1 2 and j = range ~axis:2 2 in
  let place = Ops.O.((i * Ops.int 2) + j + (m * Ops.int 4)) in
  let size = 4 * n in
  let product =
    Ops.mul (at (buffer 1 size dt) place) (Ops.cast Ops.O.(i + Ops.int 1) dt)
  in
  let out = at (buffer 0 size dt) place in
  {
    name = Format.asprintf "%d matrices of 2 by 2 %a" n Dtype.pp dt;
    sink =
      unoptimized "small_matrices"
        [ Ops.end_ (Ops.store out product) [ m; i; j ] ];
    sizes = [ (1, dt, size) ];
  }

(* [rows] rows of 8 products, 16 apart, and a mark for each product: 2 apart
   down a column, and far apart along a row. *)
let marked_rows dt rows =
  let i = range rows and j = range ~axis:1 8 in
  let of_row n = Ops.O.((i * Ops.int n) + j) in
  let product =
    Ops.mul
      (at (buffer 1 (rows * 16) dt) (of_row 16))
      (at (buffer 2 (rows * 8) dt) (of_row 8))
  in
  let out = at (buffer 0 (rows * 16) dt) (of_row 16) in
  let mark =
    at
      (buffer 3 (rows * 16) dt)
      Ops.O.((j * Ops.int (Stdlib.( * ) 2 rows)) + (i * Ops.int 2))
  in
  let stores = [ Ops.store out product; Ops.store mark (like product 1) ] in
  {
    name = Format.asprintf "%d rows of 8 %a, and marks" rows Dtype.pp dt;
    sink = unoptimized "marked_rows" [ Ops.end_ (Ops.group stores) [ i; j ] ];
    sizes = [ (1, dt, rows * 16); (2, dt, rows * 8); (3, dt, rows * 16) ];
  }

(* [n] squares of [side] rows of as many elements, each stored transposed. *)
let transposed dt ~side n =
  let i = range n and j = range ~axis:1 side and k = range ~axis:2 side in
  let square = side * side in
  let of_ row column =
    Ops.O.((i * Ops.int square) + (row * Ops.int side) + column)
  in
  let count = n * square in
  let out = at (buffer 0 count dt) (of_ j k)
  and x = at (buffer 1 count dt) (of_ k j) in
  {
    name =
      Format.asprintf "%d squares of %d by %d %a transposed" n side side
        Dtype.pp dt;
    sink =
      sink
        ~opts:[ upcast 1 side; upcast 1 side ]
        "transposed"
        [ Ops.end_ (Ops.store out x) [ i; j; k ] ];
    sizes = [ (1, dt, count) ];
  }

(* The squared norms of [n] rows of [width] elements, a vector of rows at a
   time, whose columns [width] vectors hold one after the other. *)
let norms_of_rows dt ~width n =
  let i = range n and j = range ~axis:1 width in
  let x = at (buffer 1 (n * width) dt) Ops.O.((i * Ops.int width) + j) in
  let norm = Ops.reduce (Ops.mul x x) Op.Add [ j ] in
  {
    name =
      Format.asprintf "squared norms of %d rows of %d %a" n width Dtype.pp dt;
    sink =
      sink
        ~opts:[ upcast 0 (held dt); upcast 2 0 ]
        "norms_of_rows"
        [ Ops.end_ (Ops.store (at (buffer 0 n dt) i) norm) [ i ] ];
    sizes = [ (1, dt, n * width) ];
  }

(* A copy of [n] elements. *)
let copied dt n =
  let i = range n in
  let out = at (buffer 0 n dt) i and x = at (buffer 1 n dt) i in
  {
    name = Format.asprintf "a copy of %d %a" n Dtype.pp dt;
    sink = unoptimized "copied" [ Ops.end_ (Ops.store out x) [ i ] ];
    sizes = [ (1, dt, n) ];
  }

(* Each of 3 rows of [n] elements copied, plus one, by a loop of the kernel's
   own. *)
let loops_of_rows ?(ends = 2) dt n =
  let i = range 3 and j = Ops.range ~axis_type:Loop (Int n) [ 1 ] in
  let row slot = at (buffer slot (3 * n) dt) Ops.O.((i * Ops.int n) + j) in
  let copy = Ops.store (row 0) (Ops.add (row 1) (like (row 1) 1)) in
  {
    name =
      Format.asprintf "loops of rows of %d %a%s" n Dtype.pp dt
        (if ends = 1 then ", in one end" else "");
    sink =
      sink "loops"
        [
          (if ends = 1 then Ops.end_ copy [ j; i ]
           else Ops.end_ (Ops.end_ copy [ j ]) [ i ]);
        ];
    sizes = [ (1, dt, 3 * n) ];
  }

(* A loop of the kernel's own over [n] trips, of the stores [body] makes. *)
let own_loop name n body sizes =
  let j = Ops.range ~axis_type:Loop (Int n) [ 1 ] in
  { name; sink = sink "loop" [ Ops.end_ (Ops.group (body j)) [ j ] ]; sizes }

(* A trip stores an element, then the one after it, which the next stores
   over. *)
let stored_twice dt n =
  let a = at (buffer 0 (n + 1) dt) in
  let x slot j = at (buffer slot n dt) j in
  own_loop
    (Format.asprintf "%d trips that each store 2 %a of one buffer" n Dtype.pp dt)
    n
    (fun j ->
      [ Ops.store (a j) (x 1 j); Ops.store (a Ops.O.(j + int 1)) (x 2 j) ])
    [ (0, dt, n + 1); (1, dt, n); (2, dt, n) ]

(* A trip stores an element and copies the one after it, as it was. *)
let read_ahead dt n =
  let a = at (buffer 0 (n + 1) dt) in
  own_loop
    (Format.asprintf "%d trips that read ahead of a store of %a" n Dtype.pp dt)
    n
    (fun j ->
      [
        Ops.store (a j) (at (buffer 1 n dt) j);
        Ops.store (at (buffer 2 n dt) j) (a Ops.O.(j + int 1));
      ])
    [ (0, dt, n + 1); (1, dt, n) ]

(* A trip adds the first element as it was before the loop, though the first
   trip stores over it: its place names no range. *)
let adds_first dt n =
  let a = at (buffer 0 n dt) in
  own_loop
    (Format.asprintf "%d trips that add the first %a stored" n Dtype.pp dt)
    n
    (fun j ->
      [ Ops.store (a j) (Ops.add (a (Ops.int 0)) (at (buffer 1 n dt) j)) ])
    [ (0, dt, n); (1, dt, n) ]

(* Two buffers of unlike widths, stored by one loop. *)
let two_widths n =
  let more slot dt j =
    let x = at (buffer (slot + 1) n dt) j in
    Ops.store (at (buffer slot n dt) j) (Ops.add x (like x 1))
  in
  own_loop
    (Printf.sprintf "%d trips that store a byte and an int64" n)
    n
    (fun j -> [ more 0 Uint8 j; more 2 Int64 j ])
    [ (1, Uint8, n); (3, Int64, n) ]

(* The elements plus their sum, whose loop has the range of the store's. *)
let plus_their_sum dt n =
  let x j = at (buffer 1 n dt) j in
  own_loop
    (Format.asprintf "%d %a plus their sum" n Dtype.pp dt)
    n
    (fun j ->
      [
        Ops.store
          (at (buffer 0 n dt) j)
          (Ops.add (x j) (Ops.reduce (x j) Op.Add [ j ]));
      ])
    [ (1, dt, n) ]

(* Where [x] is at most [y], or is not if [denied], as booleans stored. *)
let ordered ~denied dt n =
  let i = range n in
  let x = at (buffer 1 n dt) i and y = at (buffer 2 n dt) i in
  let at_most = Ops.bitwise_or (Ops.lt x y) (Ops.eq x y) in
  let holds = if denied then Ops.logical_not at_most else at_most in
  {
    name =
      Format.asprintf "%d %a %s" n Dtype.pp dt
        (if denied then "not at most others" else "at most others");
    sink =
      unoptimized "ordered"
        [
          Ops.end_
            (Ops.store (at (buffer 0 n Uint8) i) (Ops.cast holds Uint8))
            [ i ];
        ];
    sizes = [ (0, Uint8, n); (1, dt, n); (2, dt, n) ];
  }

(* Which of [n] statuses are still -1 once one is 0 where a first flag is set
   and 4 where a second is. *)
let statuses dt n =
  let i = range n in
  let x = at (buffer 3 n dt) i in
  let is_open s = Ops.alu s Cmpeq [ like s (-1) ] in
  let settle k s slot =
    let flag = at (buffer slot n Uint8) i in
    let set = Ops.alu flag Cmpne [ like flag 0 ] in
    Ops.where (Ops.alu (is_open s) And [ set ]) (like s k) s
  in
  let left = is_open (settle 4 (settle 0 x 1) 2) in
  {
    name = Format.asprintf "%d statuses of %a" n Dtype.pp dt;
    sink =
      unoptimized "statuses"
        [
          Ops.end_
            (Ops.store (at (buffer 0 n Uint8) i) (Ops.cast left Uint8))
            [ i ];
        ];
    sizes = [ (1, Uint8, n); (2, Uint8, n); (3, dt, n) ];
  }

(* The greatest, or the least, of whether each of two columns is set, stored
   beside whether it is 0. *)
let extreme_and_test ~least n =
  let i = range n in
  let complement x = if least then Ops.O.(x lxor like x (-1)) else x in
  let is_set slot =
    let flag = at (buffer slot n Uint8) i in
    complement (Ops.cast (Ops.alu flag Cmpne [ like flag 0 ]) Uint8)
  in
  let extreme = complement (Ops.alu (is_set 2) Max [ is_set 3 ]) in
  let is_zero = Ops.cast (Ops.alu extreme Cmpeq [ like extreme 0 ]) Uint8 in
  let store slot x = Ops.store (at (buffer slot n Uint8) i) x in
  {
    name =
      Printf.sprintf "%d %s of two flags and whether it is 0" n
        (if least then "least" else "greatest");
    sink =
      unoptimized "extreme_and_test"
        [ Ops.end_ (Ops.group [ store 0 extreme; store 1 is_zero ]) [ i ] ];
    sizes = List.init 4 (fun slot -> (slot, Dtype.Uint8, n));
  }

(* Each element's code is stored, and gives the place of an element of a table
   that a row reads where its flag is set. *)
let coded_where_flagged rows =
  let i = range rows and j = range ~axis:1 32 in
  let cell = Ops.O.((i * int 32) + j) in
  let mix code k =
    if k mod 2 = 0 then Ops.add code (like code ((k * 37) + 1))
    else Ops.alu code Xor [ like code ((k * 91) + 5) ]
  in
  let x = at (buffer 1 (rows * 32) Int32) cell in
  let code = List.fold_left mix x (List.init 24 Fun.id) in
  let flag = at (buffer 2 rows Uint8) i in
  let place = Ops.cast (Ops.bitwise_and code (like code 63)) Weak_int in
  let set = Ops.ne flag (like flag 0) in
  let entry = at (buffer 3 64 Int32) (Shape.valid place set) in
  {
    name = Format.asprintf "%d rows of codes, looked up by a flag" rows;
    sink =
      unoptimized "coded_where_flagged"
        [
          Ops.end_
            (Ops.group
               [
                 Ops.store (at (buffer 0 (rows * 32) Int32) cell) code;
                 Ops.store
                   (at (buffer 4 (rows * 32) Int32) (Shape.valid cell set))
                   entry;
               ])
            [ i; j ];
        ];
    sizes =
      [
        (0, Int32, rows * 32);
        (1, Int32, rows * 32);
        (2, Uint8, rows);
        (3, Int32, 64);
        (4, Int32, rows * 32);
      ];
  }

(* One condition, of a float and a number of [dt], by which [readers] selections
   choose. *)
let selected_by_two ~readers dt =
  let i = range 24 in
  let x = at (buffer 1 24 Float64) i and y = at (buffer 2 24 dt) i in
  let holds = Ops.bitwise_and (Ops.lt x (like x 3)) (Ops.lt y (like y 5)) in
  let element slot = at (buffer slot 24 Int64) i in
  let choices =
    List.init readers (fun k -> Ops.where holds (element (4 + k)) (element 3))
  in
  let sum = List.fold_left Ops.add (element 3) choices in
  {
    name =
      Format.asprintf "%d selections by a float64 and a %a" readers Dtype.pp dt;
    sink =
      sink "selected_by_two"
        [ Ops.end_ (Ops.store (at (buffer 0 24 Int64) i) sum) [ i ] ];
    sizes =
      (1, Float64, 24) :: (2, dt, 24)
      :: List.init (readers + 1) (fun k -> (3 + k, Dtype.Int64, 24));
  }

(* Each round adds its step to a place where the last of the elements it steps
   over is below the key, so no place passes the table. *)
let searched dt n =
  let i = range n in
  let key = at (buffer 1 n dt) i in
  let round place step =
    let last = Ops.add place (like place (step - 1)) in
    let x = at (buffer 2 32 dt) (Ops.cast last Weak_int) in
    Ops.where (Ops.lt x key) (Ops.add place (like place step)) place
  in
  let place =
    List.fold_left round (Ops.int ~dtype:Int64 0) [ 16; 8; 4; 2; 1 ]
  in
  {
    name = Format.asprintf "%d places of %a" n Dtype.pp dt;
    sink =
      unoptimized "searched"
        [ Ops.end_ (Ops.store (at (buffer 0 n Int64) i) place) [ i ] ];
    sizes = [ (1, dt, n); (2, dt, 32) ];
  }

(* The high halves of 32 elements, 16 at a time. *)
let high_halves (from_, into) =
  let i = range 32 in
  let half = (high_half (from_, into)).build [ at (buffer 1 32 from_) i ] in
  let sixteen =
    Opt.Split { axis = 0; amount = 16; target = Upcast; top = false }
  in
  {
    name = Format.asprintf "%a of %a" Dtype.pp into Dtype.pp from_;
    sink =
      sink ~opts:[ sixteen ] "high_halves"
        [ Ops.end_ (Ops.store (at (buffer 0 32 into) i) half) [ i ] ];
    sizes = [ (0, into, 32); (1, from_, 32) ];
  }

(* Kernels whose stores read what they write, or of which lanes fold away. *)

let grid ?(rows = 1) width =
  let i = range rows and j = range ~axis:1 width in
  (i, j, Ops.O.((i * Ops.int width) + j))

let stored_rows name sizes out value (i, j, place) =
  let sink =
    unoptimized name [ Ops.end_ (Ops.store (at out place) value) [ i; j ] ]
  in
  { name; sink; sizes }

let nonzero x = Ops.alu x Cmpne [ like x 0 ]

(* A row keeps itself where its flag is 0, and else takes the most of another's
   elements plus a column's. *)
let masked_in_place dt width =
  let ((i, j, place) as rows) = grid width and k = range ~axis:2 64 in
  let x = buffer 0 width dt in
  let most = Ops.reduce (at (buffer 1 64 dt) k) Max [ k ] in
  let updated = Ops.add most (at (buffer 2 width dt) j) in
  let value = Ops.where (nonzero (at (buffer 3 1 dt) i)) updated (at x place) in
  stored_rows
    (Format.asprintf "%d %a masked in place" width Dtype.pp dt)
    [ (0, dt, width); (1, dt, 64); (2, dt, width); (3, dt, 1) ]
    x value rows

(* A polynomial of [v] of degree 7. *)
let polynomial v =
  let step u k = Ops.add (Ops.mul u v) (like v k) in
  List.fold_left step v [ 1; 2; 3; 4; 5; 6 ]

(* Each element, read in the loop of a sum, where its row's flag is set. *)
let summed_in_place dt width =
  let ((i, j, place) as rows) = grid width and k = range ~axis:2 40 in
  let x = buffer 0 width dt in
  let term = Ops.alu (at (buffer 1 40 dt) k) Max [ at x place ] in
  let sum = Ops.reduce term Add [ k ] in
  let value = Ops.add sum (polynomial (at (buffer 2 width dt) j)) in
  let flag = nonzero (at (buffer 3 1 dt) i) in
  stored_rows
    (Format.asprintf "%d %a summed in place" width Dtype.pp dt)
    [ (0, dt, width); (1, dt, 40); (2, dt, width); (3, dt, 1) ]
    x
    (Ops.where flag value (like value 7))
    rows

(* Elements of a buffer said to hold 2^33, whose places are therefore of 64
   bits: each is past 2^31, and as much is taken from it, so that the first 8
   elements are read. A gate makes the places a thread's own on a GPU, and
   another is the read's own where [gated]. *)
let far_places ?(gated = false) dt n =
  let ((_, _, place) as rows) = grid n in
  let far = 1 lsl 31 in
  let is_first = Ops.lt place (like place (n - 2)) in
  let k = at (buffer 1 n Dtype.Int64) (Shape.valid place is_first) in
  let k = Ops.alu (Ops.alu k And [ like k 7 ]) Xor [ like k far ] in
  let k = Ops.add k (like k (-far)) in
  stored_rows
    (Format.asprintf "%d of %a at %splaces past 32 bits" n Dtype.pp dt
       (if gated then "gated " else ""))
    [ (1, Dtype.Int64, n); (2, dt, 8) ]
    (buffer 0 n dt)
    (at (buffer 2 (1 lsl 33) dt) (if gated then Shape.valid k is_first else k))
    rows

(* The first elements, and the greatest number past them, as wider integers. *)
let or_most dt n =
  let ((_, _, place) as rows) = grid n in
  let is_first = Ops.lt place (like place (n - 2)) in
  let x = at (buffer 1 n dt) (Shape.valid place is_first) in
  let most = Shape.const_like x (Dtype.max dt :> Dtype.const) in
  stored_rows
    (Format.asprintf "%d of %a or the greatest, widened" n Dtype.pp dt)
    [ (1, dt, n) ]
    (buffer 0 n Dtype.Int32)
    (Ops.cast (Ops.where is_first x most) Int32)
    rows

(* One of three elements reads itself, and the others' lanes fold to 1. *)
let one_in_place dt =
  let ((_, j, place) as rows) = grid 3 in
  let x = buffer 0 3 dt in
  let sum = Ops.add (at (buffer 1 3 dt) place) (at x place) in
  let is_one = Ops.alu j Cmpeq [ like j 1 ] in
  stored_rows
    (Format.asprintf "one of 3 %a in place" Dtype.pp dt)
    [ (0, dt, 3); (1, dt, 3) ]
    x
    (Ops.where is_one sum (like sum 1))
    rows

(* Two buffers that take each other's rows where a row's flag is set. *)
let exchanged dt width =
  let i, j, place = grid ~rows:2 width in
  let x = buffer 0 (2 * width) dt and y = buffer 1 (2 * width) dt in
  let a = Ops.load (at x place) [] and b = Ops.load (at y place) [] in
  let flag = nonzero (at (buffer 2 2 dt) i) in
  let store buf v own =
    Ops.store (at buf place) (Ops.where flag (polynomial v) own)
  in
  {
    name = Format.asprintf "2 rows of %d %a exchanged" width Dtype.pp dt;
    sink =
      unoptimized "exchanged"
        [ Ops.end_ (Ops.group [ store x b a; store y a b ]) [ i; j ] ];
    sizes = [ (0, dt, 2 * width); (1, dt, 2 * width); (2, dt, 2) ];
  }

(* Each element at a loaded position, and 0 where that is outside. *)
let gathered_inside dt n =
  let ((_, _, place) as rows) = grid n in
  let k = at (buffer 2 n dt) place in
  let unsigned = if Dtype.equal dt Int64 then Dtype.Uint64 else Uint32 in
  let bits = Ops.bitcast k unsigned in
  let inside = Shape.valid k (Ops.lt bits (like bits 8)) in
  stored_rows
    (Format.asprintf "%d elements at %a positions" n Dtype.pp dt)
    [ (1, Float32, 8); (2, dt, n) ]
    (buffer 0 n Float32)
    (at (buffer 1 8 Float32) inside)
    rows

(* Elements stored in one loop, after which those of another buffer are each
   stored into themselves or, where [gated], a constant is stored to no place.
   Nothing is left of the second loop, which alone waits for the first. *)
let stored_before ?(gated = false) dt n =
  let i = range n and j = range ~axis:1 n in
  let x = buffer 0 n dt in
  let first = Ops.end_ (Ops.store (at x i) (at (buffer 1 n dt) i)) [ i ] in
  let y = Ops.after (buffer 2 n dt) [ first ] in
  let never = Ops.lt (Ops.cast j Dtype.Int32) (i32 0) in
  let place = if gated then Shape.valid j never else j in
  let value = if gated then like (at y j) 7 else at y j in
  let again = Ops.store (at y place) value in
  {
    name =
      Format.asprintf "%d %a before others are %s" n Dtype.pp dt
        (if gated then "stored nowhere" else "kept");
    sink = unoptimized "stored_before" [ Ops.end_ again [ j ] ];
    sizes = [ (0, dt, n); (1, dt, n); (2, dt, n) ];
  }

(* Each of [n] elements stored where its row's flag is small, which its value
   tests too, to choose a sum of [terms] where the flag is large. *)
let gated_by_its_choice ?(terms = 0) dt n =
  let i, j, place = grid n in
  let flag = at (buffer 2 1 dt) i and x = at (buffer 1 n dt) place in
  let is_small = Ops.lt flag (like flag 3) in
  let count = Ops.alu (Ops.cast place dt) And [ like x 7 ] in
  let first = Ops.where (Ops.lt flag (like flag 1)) count (like x 0) in
  let other =
    if terms = 0 then x
    else
      let k = range ~axis:2 terms in
      Ops.add (Ops.reduce (at (buffer 3 terms dt) k) Add [ k ]) x
  in
  stored_rows
    (Format.asprintf "%d %a gated by their choice of %d terms" n Dtype.pp dt
       terms)
    [ (0, dt, n); (1, dt, n); (2, dt, 1); (3, dt, Int.max 1 terms) ]
    (buffer 0 n dt)
    (Ops.where is_small (Ops.add first x) other)
    (i, j, Shape.valid place is_small)

(* A row of [n] elements, loaded whole. An integer of 64 bits says which, up to
   the row 5. *)
let row_by_a_wide_index dt n =
  let j = range n in
  let k = at (buffer 2 1 Uint64) (Ops.int 0) in
  let k = Ops.where (Ops.lt k (like k 5)) k (like k 5) in
  let place = Ops.O.((Ops.cast k Dtype.Weak_int * Ops.int n) + j) in
  let x = at (buffer 1 (6 * n) dt) place in
  let copied = Ops.end_ (Ops.store (at (buffer 0 n dt) j) x) [ j ] in
  {
    name = Format.asprintf "a row of %d %a by a wide index" n Dtype.pp dt;
    sink = sink ~opts:[ upcast 0 n ] "row_by_a_wide_index" [ copied ];
    sizes = [ (1, dt, 6 * n); (2, Uint64, 1) ];
  }

(* One element, loaded where a boolean holds that is known and read after a
   store, plus one of [n] or 3, by the same boolean. *)
let known_after_a_store held n =
  let j = range n and zero = Ops.int 0 in
  let set = Ops.store (at (buffer 3 1 Int32) zero) (i32 7) in
  let known = Ops.after (Ops.const (`Bool held)) [ set ] in
  let loaded = at (buffer 1 1 Int32) (Shape.valid zero known) in
  let chosen = Ops.where known (at (buffer 2 n Int32) j) (i32 3) in
  let stored = Ops.store (at (buffer 0 n Int32) j) (Ops.add loaded chosen) in
  {
    name = Printf.sprintf "%d loaded where %b, after a store" n held;
    sink = unoptimized "known_after_a_store" [ Ops.end_ stored [ j ] ];
    sizes = [ (1, Int32, 1); (2, Int32, n) ];
  }

(* The sum of the doubles of a loop's counts, in each of 2 elements. *)
let counts_summed dt n =
  let rows = grid 2 and k = range ~axis:2 n in
  let count = Ops.cast k dt in
  let sum = Ops.reduce (Ops.add count count) Add [ k ] in
  stored_rows
    (Format.asprintf "the sum of %d counts as %a" n Dtype.pp dt)
    [ (1, dt, 1) ]
    (buffer 0 2 dt)
    (Ops.add sum (at (buffer 1 1 dt) (Ops.int 0)))
    rows

(* Two loops of one range that copy two types. *)
let copied_apart n =
  let j = Ops.range ~axis_type:Loop (Int n) [ 0 ] in
  let copy dt out from =
    Ops.end_
      (Ops.store (at (buffer out n dt) j) (at (buffer from n dt) j))
      [ j ]
  in
  {
    name = Format.asprintf "%d elements of two types copied by one range" n;
    sink = sink "copied_apart" [ copy Float32 0 1; copy Uint64 2 3 ];
    sizes = [ (1, Float32, n); (3, Uint64, n) ];
  }

(* A kernel that writes nothing: each element is stored into itself, or past its
   buffer. *)
let kept dt rows width =
  let ((_, _, place) as grid) = grid ~rows width in
  let x = buffer 0 (rows * width) dt in
  stored_rows
    (Format.asprintf "%d rows of %d %a kept" rows width Dtype.pp dt)
    [ (0, dt, rows * width) ]
    x (at x place) grid

let outside dt rows width =
  let i, j, place = grid ~rows width in
  let n = rows * width in
  stored_rows
    (Format.asprintf "%d rows of %d %a stored outside" rows width Dtype.pp dt)
    [ (0, dt, n); (1, dt, n) ]
    (buffer 0 n dt)
    (at (buffer 1 n dt) place)
    (i, j, Shape.valid place (Ops.lt (like place n) place))

(* Rows stored where the most of their number and of a loaded value is negative,
   which is nowhere, as folds once the greatest is a selection. The value is a
   sum where [summed], whose loop must go too. *)
let stored_nowhere ~summed dt n =
  let i, j, place = grid n and k = range ~axis:2 2 in
  let x = at (buffer 2 1 dt) i in
  let sum = Ops.reduce (Ops.add (Ops.cast k dt) x) Add [ k ] in
  let most = Ops.alu (Ops.cast i Float32) Max [ at (buffer 1 1 Float32) i ] in
  stored_rows
    (Format.asprintf "%d %s of %a stored nowhere" n
       (if summed then "sums" else "constants")
       Dtype.pp dt)
    [ (0, dt, n); (1, Float32, 1); (2, dt, 1) ]
    (buffer 0 n dt)
    (if summed then sum else like x 0)
    (i, j, Shape.valid place (Ops.lt most (like most 0)))

(* A row stored by columns where no trip of a cut loop's rest selects. *)
let seldom_chosen dt n =
  let i, j, place = grid n in
  let trip = Ops.cast place Float32 in
  let half = Ops.alu trip Fdiv [ like trip 2 ] in
  let x = at (buffer 1 n dt) j in
  let always = Ops.const ~dtype:Bool (`Bool true) in
  stored_rows
    (Format.asprintf "one of %d %a chosen" n Dtype.pp dt)
    [ (1, dt, n) ]
    (buffer 0 n dt)
    (Ops.where (Ops.alu half Cmpeq [ like half 1 ]) x (like x (-1)))
    (i, j, Shape.valid Ops.O.((j * Ops.int 1) + i) always)

(* A row's elements where the low bits of another's are below a polynomial of a
   third's, which is 7 where a column's is not below 3: the comparison then
   holds in every lane at once. *)
let below_one_constant dt n =
  let ((_, j, _) as rows) = grid n in
  let row slot = at (buffer slot n dt) j in
  let low = Ops.alu (row 3) And [ like (row 3) 3 ] in
  let is_low = Ops.lt (at (buffer 4 1 dt) (Ops.int 0)) (like (row 3) 3) in
  let x = polynomial (polynomial (row 5)) in
  let bound = Ops.where is_low x (like x 7) in
  stored_rows
    (Format.asprintf "%d %a below a polynomial or a constant" n Dtype.pp dt)
    (List.map
       (fun slot -> (slot, dt, if slot = 4 then 1 else n))
       [ 1; 2; 3; 4; 5 ])
    (buffer 0 n dt)
    (Ops.where (Ops.lt low bound) (row 1) (row 2))
    rows

(* What is computed of a polynomial of a row's elements where a column's is
   below 3, and of 100 elsewhere, where only that constant is left to compute
   with. *)
let of_one_constant dt n =
  let ((_, j, _) as rows) = grid n in
  let x = at (buffer 1 n dt) j in
  let is_low = Ops.lt (at (buffer 2 1 dt) (Ops.int 0)) (like x 3) in
  let v = Ops.where is_low (polynomial (polynomial x)) (like x 100) in
  let is_wide int = Dtype.bitsize int = Dtype.bitsize dt in
  let bits = Ops.bitcast v (List.find is_wide Dtype.sints) in
  let greatest =
    Shape.const_like bits (Dtype.max (Ops.dtype bits) :> Dtype.const)
  in
  let ordered =
    Ops.where (Ops.lt bits (like bits 0)) Ops.O.(bits lxor greatest) bits
  in
  List.map
    (fun (what, value) ->
      stored_rows
        (Format.asprintf "%s %d %a or a constant" what n Dtype.pp dt)
        [ (1, dt, n); (2, dt, 1) ]
        (buffer 0 n (Ops.dtype value))
        value rows)
    [
      ("elements less", Ops.sub x v);
      ("one less", Ops.sub (like x 1) v);
      ("the order of", ordered);
    ]

(* Two stores, one where the element at a loaded place is large and the place is
   inside, the other in the first 4 trips. *)
let gated_by_a_load n =
  let i = range n in
  let k = at (buffer 2 n Int64) i in
  let bits = Ops.bitcast k Uint64 in
  let y = at (buffer 3 8 Float16) (Shape.valid k (Ops.lt bits (like bits 8))) in
  let store slot dt place from =
    Ops.store (at (buffer slot n dt) place) (at (buffer from n dt) i)
  in
  let large = Shape.valid i (Ops.lt (like y 4) y) in
  let early = Shape.valid i (Ops.lt (Ops.cast i Int32) (i32 4)) in
  {
    name = Format.asprintf "%d stores gated by a load" n;
    sink =
      unoptimized "gated_by_a_load"
        [
          Ops.end_
            (Ops.group [ store 0 Int32 large 1; store 4 Float32 early 5 ])
            [ i ];
        ];
    sizes =
      [
        (0, Int32, n);
        (1, Int32, n);
        (2, Int64, n);
        (3, Float16, 8);
        (4, Float32, n);
        (5, Float32, n);
      ];
  }

let folded =
  List.map (fun dt -> masked_in_place dt 9) Dtype.[ Int8; Float32 ]
  @ [
      masked_in_place Int32 33;
      summed_in_place Int16 9;
      summed_in_place Int32 37;
    ]
  @ List.map one_in_place Dtype.[ Int32; Float32 ]
  @ [ exchanged Int8 9; exchanged Float32 67 ]
  @ List.concat_map
      (fun dt -> List.map (gathered_inside dt) [ 11; 12; 35 ])
      Dtype.[ Int32; Int64 ]
  @ [ far_places Int32 11; far_places Uint8 11 ]
  @ [ far_places ~gated:true Int32 11; far_places ~gated:true Int64 11 ]
  @ [ or_most Uint8 11; or_most Uint16 11 ]
  @ [ copied_apart 33 ]
  @ [ kept Uint32 1 7; kept Float16 1 63; kept Float16 3 70 ]
  @ [ outside Float16 1 63; outside Float16 3 70 ]
  @ [ seldom_chosen Int64 37; gated_by_a_load 65; counts_summed Float32 40 ]
  @ [ below_one_constant Int32 35 ]
  @ [ row_by_a_wide_index Float32 4; row_by_a_wide_index Int16 2 ]
  @ [ known_after_a_store false 9; known_after_a_store true 9 ]
  @ List.concat_map
      (fun dt -> of_one_constant dt 9)
      Dtype.[ Float16; Float32; Float64 ]
  @ List.concat_map
      (fun n ->
        [
          stored_before Float32 n;
          stored_before ~gated:true Float32 n;
          gated_by_its_choice Uint8 n;
          gated_by_its_choice ~terms:40 Uint8 n;
          stored_nowhere ~summed:false Uint8 n;
          stored_nowhere ~summed:true Uint8 n;
        ])
      [ 2; 5; 9; 17; 33 ]

let ordered_floats =
  List.concat_map
    (fun dt ->
      List.concat_map
        (fun n -> [ ordered ~denied:false dt n; ordered ~denied:true dt n ])
        [ 1; 64 ])
    Dtype.[ Float32; Float64 ]

let chosen =
  coded_where_flagged 5 :: searched Int64 32 :: searched Float64 35
  :: selected_by_two ~readers:1 Int64
  :: selected_by_two ~readers:4 Float64
  :: statuses Int32 33 :: statuses Int64 33
  :: extreme_and_test ~least:false 33
  :: extreme_and_test ~least:true 33
  :: total ~n:300 Add Float32 :: total ~n:1300 Add Float64
  :: transposed Float64 ~side:4 5
  :: norms_of_rows Float32 ~width:3 32
  :: norms_of_rows Int64 ~width:3 12
  :: transposed Int32 ~side:8 3 :: spaced_rows Float32 32 :: spaced_rows Int32 6
  :: small_matrices Float32 100 :: small_matrices Int32 7
  :: marked_rows Float32 64 :: marked_rows Int32 5 :: loops_of_rows Float32 64
  :: loops_of_rows Int32 67 :: loops_of_rows Uint8 5
  :: loops_of_rows ~ends:1 Int32 67
  :: List.concat_map
       (fun n ->
         [
           polynomials Float32 n;
           polynomials Int16 n;
           places Float32 n;
           places Uint64 n;
           places Uint8 n;
           squared_in_place Float32 n;
           swapped ~apart:false Float64 n;
           swapped ~apart:true Int16 n;
         ])
       [ 1; 7; 8; 9; 35; 64; 67; 129; 137; 1027 ]
  @ [
      rows_plus_column Float32 5 67;
      rows_plus_column Uint8 3 137;
      by_joined_conditions 3;
      placed_by_comparisons 24;
    ]
  @ ordered_floats

(* Loops *)

(* Counts an element up from its value while [again] holds of it, once at
   least. *)
let counting (_, dt, again, _) =
  let count = buffer 0 1 dt and zero = Ops.int 0 in
  let loop = Ops.loop 0 in
  let before = at (Ops.after count [ loop ]) zero in
  let one = Shape.const_like before (of_int dt 1 :> Dtype.const) in
  let body = Ops.store (at count zero) (Ops.add before one) in
  let cond = again (at (Ops.after count [ body ]) zero) in
  sink "counting" [ Ops.backedge body ~loop ~cond ]

let countings =
  let than op n x =
    Ops.alu x op [ Shape.const_like x (`Int (Bigint.of_int n)) ]
  in
  let above x = Ops.lt (like x 3) x in
  let at_most n x = Ops.bitwise_or (than Cmplt n x) (than Cmpeq n x) in
  let max_i32 = 0x7fff_ffff and max_u32 = 0xffff_ffff in
  [
    ("a signed one is less", Dtype.Int32, than Cmplt 10, [ (-5, 10); (12, 13) ]);
    ("an unsigned one is less", Uint32, than Cmplt 10, [ (0, 10); (12, 13) ]);
    ("one differs", Int64, than Cmpne 10, [ (3, 10); (9, 10) ]);
    ("one is equal", Int32, than Cmpeq 4, [ (3, 5); (7, 8) ]);
    ("a float is less", Float32, than Cmplt 10, [ (2, 10); (10, 11) ]);
    ("a float is at most", Float64, at_most 10, [ (2, 11); (10, 11) ]);
    ( "3 is less than a signed one",
      Int32,
      above,
      [ (max_i32 - 2, -max_i32 - 1) ] );
    ("3 is less than an unsigned one", Uint32, above, [ (max_u32 - 2, 0) ]);
  ]

let counted_each_step ~times steps =
  let r = range steps and j = Ops.range (Int times) [ 2 ] in
  let zero = Ops.int 0 in
  let place = Shape.placeholder ~slot:2 ~addrspace:Reg [ 1 ] Int32 in
  let first = Ops.load (at (buffer 1 1 Int32) zero) [] in
  let started = Ops.store (at (Ops.after place [ r ]) zero) first in
  let cell = Ops.after place [ started ] and loop = Ops.loop 1 in
  let before = at (Ops.after cell [ j; loop ]) zero in
  let next = Ops.add before (i32 1) in
  let until = Ops.cast Ops.O.(int 5 * (j + int 1)) Int32 in
  let cond = Ops.lt next until in
  let repeated = Ops.backedge (Ops.store before next) ~loop ~cond in
  let counted = Ops.end_ repeated [ j ] in
  let x = at (Ops.after cell [ counted ]) zero in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"counted_each_step" ())
    [ Ops.end_ (Ops.store (at (buffer 0 steps Int32) r) x) [ r ] ]

let summed_in_lanes =
  let zero = Ops.int 0 and steps = 8 in
  let range id = Ops.range ~axis_type:Weak (Int steps) [ id ] in
  let r = range 0 and u = range 2 in
  let over op x = Ops.reduce x op [ r ] in
  let xs = buffer 1 steps Int32 in
  let read i = Ops.load (at xs i) [] in
  let place = Shape.placeholder ~slot:2 ~addrspace:Reg [ 1 ] Int32 in
  let holding within x = Ops.after place [ Ops.store (at within zero) x ] in
  let inside cell loop = at (Ops.after cell [ loop ]) zero in
  let one ?(before = 0) opts name x =
    let out = buffer 0 (before + 1) Int32 in
    sink ~opts name [ Ops.store (at out (Ops.int before)) x ]
  in
  (* [x], for each step of [u] in lanes. *)
  let each ?(before = 0) opts name x =
    let i = Ops.O.(u + Ops.int before) in
    let out = Ops.store (at (buffer 0 (before + steps) Int32) i) x in
    sink ~opts name [ Ops.end_ out [ u ] ]
  in
  (* 4 times the first value, computed again at each step of [r]. *)
  let again =
    let j = Ops.range (Int 2) [ 1 ] in
    let cell = holding (Ops.after place [ r ]) (read zero) in
    let before = inside cell j in
    let doubled = Ops.store before (Ops.add before before) in
    inside cell (Ops.end_ doubled [ j ])
  in
  (* The first value, after each step of [r] stores its own in [n] elements. *)
  let beside n =
    let copied = Ops.store (at (buffer 0 n Int32) r) (read r) in
    Ops.load (at (Ops.after xs [ copied ]) zero) []
  in
  let as_count =
    let j = Ops.range ~dtype:Int32 (Sym (over Add (read r))) [ 1 ] in
    let cell = holding place (i32 0) in
    let before = inside cell j in
    let ended = Ops.end_ (Ops.store before (Ops.add before (i32 1))) [ j ] in
    one [ upcast 1 4 ] "count" (inside cell ended)
  in
  let as_condition =
    let loop = Ops.loop 1 and cell = holding place (i32 0) in
    let before = inside cell loop in
    let next = Ops.add before (i32 1) in
    let cond = Ops.lt next (over Add (read r)) in
    let left = Ops.backedge (Ops.store before next) ~loop ~cond in
    one [ upcast 0 4 ] "condition" (inside cell left)
  in
  let of_rows n =
    let rows = steps / n in
    let r = Ops.range ~axis_type:Weak (Int rows) [ 0 ] in
    let row = at (Shape.placeholder ~slot:1 [ rows; n ] Int32) r in
    let x = Ops.reduce (Ops.load row []) Op.Add [ r ] in
    sink ~opts:[ upcast 0 4 ] "rows" [ Ops.store (buffer 0 n Int32) x ]
  in
  let total = List.fold_left ( + ) 0 in
  [
    ( "a value that is the same in each",
      one [ upcast 1 4 ] "value" (over Add again),
      fun xs -> [ 32 * List.hd xs ] );
    ( "the greater of it and what other lanes read",
      each
        [ upcast 2 4; upcast 0 4 ]
        "greater"
        (over Add (Ops.maximum again (read u))),
      fun xs -> List.map (fun x -> 8 * Int.max (4 * List.hd xs) x) xs );
    ( "a value loaded after each stores its own",
      one ~before:steps [ upcast 0 4 ] "beside" (over Add (beside (steps + 1))),
      fun xs -> xs @ [ 8 * List.hd xs ] );
    ( "the greatest of that and what other lanes read",
      each ~before:steps
        [ upcast 1 4; upcast 0 4 ]
        "greatest"
        (over Max (Ops.maximum (beside (2 * steps)) (read u))),
      fun xs -> xs @ List.map (Int.max (List.hd xs)) xs );
    ("the trips of a loop", as_count, fun xs -> [ total xs ]);
    ("the condition of a loop", as_condition, fun xs -> [ Int.max 1 (total xs) ]);
    ( "rows of two elements",
      of_rows 2,
      fun xs ->
        let column c = List.filteri (fun i _ -> i mod 2 = c) xs in
        [ total (column 0); total (column 1) ] );
    ("rows of one element", of_rows 1, fun xs -> [ total xs ]);
  ]

(* Each of 8 steps of [i] counts up from its element in a register, once at
   least and until 10, and sums on each trip the count times each of [held]
   elements of its own, which are all read before the loop and again after. *)
let leaving ~threads ~held =
  let steps = 8 in
  let i = range steps and zero = Ops.int 0 in
  let register slot from =
    let cell = Shape.placeholder ~slot ~addrspace:Reg [ 1 ] Int32 in
    Ops.after cell [ Ops.store (at (Ops.after cell [ i ]) zero) from ]
  in
  let own k =
    at (buffer 2 (steps * held) Int32) Ops.O.((i * int held) + int k)
  in
  let own = List.init held (fun k -> Ops.load (own k) []) in
  let first = Ops.load (at (buffer 1 steps Int32) i) [] in
  let count = register 1 first and sum = register 2 (i32 0) in
  let loop = Ops.loop 1 in
  let before cell = at (Ops.after cell [ loop ]) zero in
  let next = Ops.add (before count) (i32 1) in
  let add sum x = Ops.add sum (Ops.mul x next) in
  let body =
    Ops.group
      [
        Ops.store (at count zero) next;
        Ops.store (at sum zero) (List.fold_left add (before sum) own);
      ]
  in
  let left = Ops.backedge body ~loop ~cond:(Ops.lt next (i32 10)) in
  let after cell = at (Ops.after cell [ left ]) zero in
  let total = List.fold_left Ops.add (after sum) own in
  let opts =
    if threads = 1 then []
    else
      [ Opt.Split { axis = 0; amount = threads; target = Local; top = false } ]
  in
  sink ~opts "leaving"
    [
      Ops.end_
        (Ops.store (at (buffer 0 steps Int32) i) (Ops.add total (after count)))
        [ i ];
    ]

let overwritten ~threads ~again =
  let steps = 8 in
  let own = if threads = 1 then Ops.Axis_type.Loop else Weak in
  let i = Ops.range ~axis_type:own (Int steps) [ 0 ] and zero = Ops.int 0 in
  let shared = Shape.placeholder ~slot:3 ~addrspace:Local [ threads ] Int32 in
  let set effects slot =
    let x = Ops.load (at (buffer slot steps Int32) i) [] in
    let into = at (Ops.after shared effects) in
    Ops.barrier [ Ops.store (into (Ops.mod_ i (Ops.int threads))) x ]
  in
  let first stored = Ops.load (at (Ops.after shared [ stored ]) zero) [] in
  let x = first (set [ i ] 1) in
  let over = set [ Ops.barrier [ x ] ] 2 in
  let out = at (Ops.after (buffer 0 steps Int32) [ over ]) i in
  let out = Ops.store out (if again then Ops.sub x (first over) else x) in
  let opts =
    if threads = 1 then []
    else
      [ Opt.Split { axis = 0; amount = threads; target = Local; top = false } ]
  in
  sink ~opts "overwritten" [ Ops.end_ out [ i ] ]

(* Each of 8 steps of [i] runs 3 times a loop of as many trips as its element
   says, and sums on each trip what the counts of both loops make of each of
   [held] elements of its own, which are read before the loops and after. *)
let counting_apart ~threads ~held =
  let steps = 8 in
  let i = range steps in
  let own k =
    at (buffer 2 (steps * held) Int32) Ops.O.((i * int held) + int k)
  in
  let own = List.init held (fun k -> Ops.load (own k) []) in
  let trips = Ops.load (at (buffer 1 steps Int32) i) [] in
  let count bound axis =
    Ops.range ~axis_type:Loop ~dtype:Int32 bound [ axis ]
  in
  let r = count (Int 3) 1 and j = count (Sym trips) 2 in
  let term x = Ops.O.((x lxor j) + r) in
  let sum = List.fold_left (fun sum x -> Ops.add sum (term x)) j own in
  let inner = Ops.add (Ops.reduce sum Op.Add [ j ]) r in
  let total = Ops.reduce inner Op.Add [ r ] in
  let opts =
    if threads = 1 then []
    else
      [ Opt.Split { axis = 0; amount = threads; target = Local; top = false } ]
  in
  let out = at (buffer 0 steps Int32) i in
  let stored = List.fold_left Ops.add total own in
  sink ~opts "counting_apart" [ Ops.end_ (Ops.store out stored) [ i ] ]

let own_trips = [ 0; 1; 0; 2; 0; 1; 0; 2 ]
let no_trips = List.map (Fun.const 0) own_trips

(* Each of 8 steps of [i] starts the elements of a register at [from i], runs
   [trip i j c] for each [j] below its element of [own_trips], where [c k] is
   the element [k] of the register, and then [last i c]. *)
let looped name ~from ~trip ~last stored =
  let i = range (List.length own_trips) and k = Ops.int in
  let bound = Ops.load (at (buffer 1 (List.length own_trips) Int32) i) [] in
  let j = Ops.range ~dtype:Int32 (Sym bound) [ 1 ] in
  let cell = Shape.placeholder ~slot:1 ~addrspace:Reg [ 8 ] Int32 in
  let start n x = Ops.store (at (Ops.after cell [ i ]) (k n)) x in
  let started = Ops.after cell (List.mapi start (from i)) in
  let run = Ops.group (trip i j (at (Ops.after started [ j ]))) in
  let ended = Ops.after cell [ Ops.end_ run [ j ] ] in
  let last = Ops.group (last i (fun n -> at ended (k n))) in
  (name, sink "looped" [ Ops.end_ last [ i ] ], stored)

let loopeds =
  let first = Ops.int 0 and second = Ops.int 1 in
  let out ?(slot = 0) ?gate i x =
    let place = Option.fold gate ~none:i ~some:(Shape.valid i) in
    Ops.store (at (buffer slot (List.length own_trips) Int32) place) x
  in
  let below i = Ops.lt i (Ops.int 4) in
  let five _ = [ i32 5 ] in
  let ungated i c = [ out i (c 0) ] in
  let gated i c = [ out ~gate:(below i) i (c 0) ] in
  let sets x trips = if trips = 0 then 5 else x in
  let where_below x i trips = if i < 4 then x trips else 9 in
  let one_below i _ c =
    [ Ops.store (c first) (Ops.where (below i) (i32 1) (c first)) ]
  in
  [
    looped "stores a value that folds once sums are loops" ~from:five
      ~trip:(fun i _ c ->
        let r = Ops.range (Int 1) [ 2 ] in
        let same = Ops.reduce (Ops.cast i Int32) Mul [ r ] in
        let x = Ops.where (Ops.eq same (i32 9)) (c first) (i32 1) in
        [ Ops.store (c first) x ])
      ~last:ungated
      [ (0, fun _ -> sets 1) ];
    looped "stores where its count is small" ~from:five
      ~trip:(fun _ j c ->
        [ Ops.store (c (Shape.valid first (Ops.lt j (i32 4)))) (i32 1) ])
      ~last:ungated
      [ (0, fun _ -> sets 1) ];
    looped "stores a value that a gate around it decides" ~from:five
      ~trip:one_below ~last:gated
      [ (0, where_below (sets 1)) ];
    looped "stores a value that folds once a gate around it decides a part"
      ~from:(fun _ -> [ i32 5; i32 3 ])
      ~trip:(fun i j c ->
        let none = Ops.where (below i) (i32 (-1)) (c second) in
        [ Ops.store (c first) (Ops.where (Ops.eq j none) (c second) (i32 1)) ])
      ~last:gated
      [ (0, where_below (sets 1)) ];
    looped "stores a value that a gate shared by two stores decides" ~from:five
      ~trip:one_below
      ~last:(fun i c ->
        let own = at (buffer 1 (List.length own_trips) Int32) i in
        let gate = below i and few = Ops.lt (Ops.load own []) (i32 2) in
        [
          out ~gate i (c 0);
          out ~slot:2 ~gate:(Ops.bitwise_and gate few) i (c 0);
        ])
      [
        (0, where_below (sets 1));
        (2, where_below (fun trips -> if trips < 2 then sets 1 trips else 9));
      ];
    looped "stores at a place that a gate around it decides" ~from:five
      ~trip:(fun i j c ->
        [ Ops.store (c (Ops.where (below i) (i32 0) j)) (i32 7) ])
      ~last:gated
      [ (0, where_below (sets 7)) ];
    looped "stores back what it read, beside a count"
      ~from:(fun i -> [ Ops.cast i Int32; i32 0 ])
      ~trip:(fun _ _ c ->
        [
          Ops.store (c first) (c first);
          Ops.store (c second) (Ops.add (c second) (i32 1));
        ])
      ~last:(fun i c -> [ out i (Ops.add (c 0) (c 1)) ])
      [ (0, ( + )) ];
  ]

let tripless =
  let kernel dt (name, f, ks) =
    let name = Format.asprintf "%s of %a" name Dtype.pp dt in
    let last i c =
      let sum = List.fold_left Ops.add (c 0) [ c 1; c 2 ] in
      [ Ops.store (at (buffer 0 (List.length own_trips) Int32) i) sum ]
    in
    let trip _ j c =
      let x = Ops.load (at (buffer 1 (List.length own_trips) Int32) j) [] in
      let x = Ops.cast x dt in
      let stored n k =
        Ops.store (c (Ops.int n)) (Ops.cast (f x (like x k)) Int32)
      in
      List.mapi stored ks
    in
    looped name
      ~from:(fun _ -> [ i32 5; i32 50; i32 500 ])
      ~trip ~last
      [ (0, fun _ _ -> 555) ]
  in
  (* Its one element is [(x | -1) + 1], whatever [x] is. *)
  let placed dt =
    let into slot = buffer slot (List.length own_trips) Int32 in
    looped
      (Format.asprintf "a place that folds of %a" Dtype.pp dt)
      ~from:(fun _ -> [ i32 1 ])
      ~trip:(fun _ j c ->
        let x = Ops.cast (Ops.load (at (into 1) j) []) dt in
        let first = Ops.add (Ops.alu x Or [ like x (-1) ]) (like x 1) in
        let count = c (Ops.int 0) in
        [
          Ops.store (at (into 2) first) (i32 5);
          Ops.store count (Ops.add count (i32 1));
        ])
      ~last:(fun i c -> [ Ops.store (at (into 0) i) (c 0) ])
      [ (0, fun _ _ -> 1); (2, fun _ _ -> 9) ]
  in
  let binary ks op =
    (Format.asprintf "%a" Op.pp op, (fun x k -> Ops.alu x op [ k ]), ks)
  in
  let same_arms x k = Ops.where (Ops.lt x (like x 3)) k k in
  let each kernels = List.concat_map (fun dt -> List.map (kernel dt) kernels) in
  List.map
    (binary [ 0; 1; -1 ])
    [ Op.Add; Sub; Mul; And; Or; Xor; Max; Cmplt; Cmpeq; Cmpne ]
  @ List.map (binary [ 1; -1 ]) [ Op.Truncdiv; Truncmod ]
  @ List.map (binary [ 0; 1 ]) [ Op.Shl; Shr ]
  @ [ ("a selection of equal arms", same_arms, [ 0; 1; -1 ]) ]
  |> Fun.flip each Dtype.[ Int32; Int64 ]
  |> List.append (List.map placed Dtype.[ Int32; Int64 ])

(* Two sides *)

let folds =
  [
    ("itself", Fun.id);
    ("or -1", fun x -> Ops.alu x Or [ like x (-1) ]);
    ("and 0", fun x -> Ops.alu x And [ like x 0 ]);
    ("times 0", fun x -> Ops.mul x (like x 0));
    ( "at least the greatest",
      fun x ->
        let most =
          Shape.const_like x (Dtype.max (Ops.dtype x) :> Dtype.const)
        in
        Ops.alu x Max [ most ] );
    ( "5 either way",
      fun x -> Ops.where (Ops.lt x (like x 3)) (like x 5) (like x 5) );
  ]

let sided dt ~rows ~columns ~by ~gate ~moved first second =
  let i = Ops.range ~axis_type:by (Int rows) [ 0 ] in
  let trips = Ops.load (at (buffer 4 rows Int32) i) [] in
  let j = Ops.range ~dtype:Int32 (Sym trips) [ 1 ] in
  let column = Ops.cast j Weak_int in
  let place = Ops.O.((i * int columns) + column) in
  let held slot = Ops.load (at (buffer slot (rows * columns) dt) place) [] in
  let side slot fold =
    let x = held slot in
    let step x k =
      let x = Ops.add (Ops.mul x (like x 3)) (like x k) in
      Ops.alu x Xor [ like x (k + 8) ]
    in
    fold (List.fold_left step x [ 1; 2; 3; 4 ])
  in
  let c = Ops.load (at (buffer 3 rows Uint8) i) [] in
  let x = Ops.where (Ops.eq c (like c 3)) (side 1 first) (side 2 second) in
  let none = Ops.add (Ops.alu (held 1) Or [ like x (-1) ]) (like x 1) in
  let place = if moved then Ops.add place (Ops.cast none Weak_int) else place in
  let stored f = Shape.valid place (Ops.alu (f (held 2)) Cmpne [ like x 0 ]) in
  let place = Option.fold gate ~none:place ~some:stored in
  let out = Ops.store (at (buffer 0 (rows * columns) dt) place) x in
  sink "sided" [ Ops.end_ (Ops.end_ out [ j ]) [ i ] ]

let summed_or_none =
  let rows = 3 and columns = 34 in
  let i = range rows and j = range ~axis:1 columns in
  let place = Ops.O.((i * int columns) + j) in
  let sum = Ops.reduce (at (buffer 1 (rows * columns) Int64) place) Add [ j ] in
  let c = at (buffer 3 rows Uint8) i and x = at (buffer 2 rows Int64) i in
  let none = Ops.alu x Or [ like x (-1) ] in
  let x = Ops.where (Ops.alu c Cmpne [ like c 3 ]) sum none in
  let out = Ops.store (at (buffer 4 rows Int64) i) x in
  {
    name = "a sum, or -1 where a row has none";
    sink =
      Ops.sink
        ~kernel:(Ops.kernel_info ~name:"summed_or_none" ())
        [ Ops.end_ out [ i ] ];
    sizes = [ (1, Int64, rows * columns); (2, Int64, rows); (3, Uint8, rows) ];
  }

type renewed = {
  trips : int;
  held : bool;
  counted : bool;
  each : Ops.Axis_type.t;
  step : int;
  into : int;
  from : int;
}

let renewed ~rows ~width { trips; held; counted; each; step; into; from } =
  let i = range rows and zero = Ops.int 0 in
  let own j = Ops.O.((i * int width) + j) in
  let register slot n = Shape.placeholder ~slot ~addrspace:Reg [ n ] Int32 in
  let filling axis_type axis store =
    let j = Ops.range ~axis_type (Int width) [ axis ] in
    if axis_type = Upcast then store j else Ops.end_ (store j) [ j ]
  in
  let memory slot = buffer slot (rows * width) Int32 in
  let row, place =
    if held then
      let row = register 3 width in
      let fill j =
        Ops.store (at (Ops.after row [ i ]) j) (at (memory 1) (own j))
      in
      (Ops.after row [ filling Weak 2 fill ], Fun.id)
    else (memory 0, own)
  in
  let count = register 2 1 in
  let count =
    Ops.after count [ Ops.store (at (Ops.after count [ i ]) zero) (i32 0) ]
  in
  let loop =
    if counted then Ops.loop 1 else Ops.range ~dtype:Int32 (Int trips) [ 1 ]
  in
  let trip = if counted then at (Ops.after count [ loop ]) zero else loop in
  let row_in effects = at (Ops.after row (loop :: effects)) in
  let changed =
    filling each 3 (fun j ->
        let x = row_in [] (place j) in
        Ops.store x (Ops.add (Ops.mul x (i32 3)) (i32 1)))
  in
  let number = Ops.cast trip Weak_int in
  let element n = place Ops.O.((number * int step) + int n) in
  let moved =
    Ops.store
      (row_in [ changed ] (element into))
      (row_in [ changed ] (element from))
  in
  let ran =
    if counted then
      let next = Ops.add trip (i32 1) in
      let stepped = at (Ops.after count [ loop; moved ]) zero in
      Ops.backedge (Ops.store stepped next) ~loop
        ~cond:(Ops.lt next (i32 trips))
    else Ops.end_ moved [ loop ]
  in
  let back j =
    Ops.store (at (memory 0) (own j)) (at (Ops.after row [ ran ]) j)
  in
  let ran = if held then filling Weak 4 back else ran in
  sink "renewed" [ Ops.end_ ran [ i ] ]

let holding ~threads ~held =
  let thread = Ops.range ~axis_type:Local (Int threads) [ 0 ] in
  let own k =
    let place = Ops.O.((thread * int held) + int k) in
    Ops.load (at (buffer 1 (threads * held) Int32) place) []
  in
  let own = List.init held own in
  let sum = List.fold_left Ops.add (i32 0) own in
  let mixed x = Ops.alu x Xor [ sum ] in
  let out = List.fold_left (fun s x -> Ops.mul s (mixed x)) sum own in
  let store = Ops.store (at (buffer 0 threads Int32) thread) out in
  sink "holding" [ Ops.end_ store [ thread ] ]

let numbering ~groups ~threads ~room =
  let axes = List.map (fun n -> (Ops.Axis_type.Global, n)) groups in
  let axes = axes @ List.map (fun n -> (Ops.Axis_type.Local, n)) threads in
  let index axis (axis_type, n) = Ops.range ~axis_type (Int n) [ axis ] in
  let indices = List.mapi index axes in
  let add (_, n) i place = Ops.O.((place * int n) + i) in
  let place = List.fold_right2 add axes indices (Ops.int 0) in
  let next = Ops.cast (Ops.add place (Ops.int 1)) Int32 in
  let store = Ops.store (at (buffer 0 room Int32) place) next in
  sink "numbering" [ Ops.end_ store indices ]

(* Launches of programs *)

(* A kernel that adds each element's index, by which a workgroup that runs at
   another's shows. *)
let indexed n scale =
  let i = range n in
  let x = Ops.load (at (buffer 1 n Float32) i) [] in
  let y = Ops.O.((x * Ops.float scale) + Ops.cast i Float32) in
  sink "indexed" [ Ops.end_ (Ops.store (at (buffer 0 n Float32) i) y) [ i ] ]

(* A kernel that adds its input to its output 3 times at element 64 and past it,
   and never before: its loop has 2^26 min(i - 64, 0) + 3 trips, a length of 64
   bits. *)
let adding n =
  let i = range n and load b i = Ops.load (at b i) [] in
  let before = Ops.minimum Ops.O.(i - int 64) (Ops.int 0) in
  let length = Ops.O.((Ops.cast before Int64 * int 0x4000000) + int 3) in
  let j = Ops.range ~axis_type:Loop ~dtype:Int64 (Sym length) [ 1 ] in
  let out = Ops.after (buffer 0 n Int32) [ j ] in
  let sum = Ops.O.(load out i + load (buffer 1 n Int32) i) in
  sink "adding" [ Ops.end_ (Ops.end_ (Ops.store (at out i) sum) [ j ]) [ i ] ]

let launches =
  let held dt n = Ops.new_buffer "CPU" n dt in
  let floats = held Float32 in
  let member n scale = Ops.call (indexed n scale) [ floats n; floats n ] in
  let shared = floats 4096 in
  let large () = Ops.call (indexed 4096 2.) [ floats 4096; shared ] in
  let numbered () =
    let kernel = numbering ~groups:[ 3; 4; 2 ] ~threads:[ 2; 3; 4 ] ~room:576 in
    Ops.call kernel [ held Int32 576 ]
  in
  let adds = Ops.call (adding 66) [ held Int32 66; held Int32 66 ] in
  let launch (name, members) =
    let launch = Shape.launch members in
    let size slot b = (slot, Ops.dtype b, Shape.max_numel b) in
    let sizes = List.mapi size (Ops.src_without_body launch) in
    { name; sink = Ops.body launch; sizes }
  in
  List.map launch
    [
      ("one workgroup", [ member 5 5. ]);
      ("three axes of workgroups and of threads", [ numbered () ]);
      ("two of one program", [ large (); large () ]);
      ( "a program whose loop counts in 64 bits, before another",
        [ adds; member 5 5. ] );
      ( "programs of other counts and threads",
        [ large (); large (); member 96 3.; numbered (); member 5 5. ] );
    ]

let tensor_product ?core (rows, inner, columns) dtype_in dtype_out =
  let i = range rows
  and j = range ~axis:1 columns
  and k = range ~axis:2 inner in
  let left = rows * inner and right = inner * columns in
  let factor slot size row width column =
    at (buffer slot size dtype_in) Ops.O.((row * int width) + column)
  in
  let term = Ops.mul (factor 1 left i inner k) (factor 2 right k columns j) in
  let term =
    if Dtype.equal dtype_in dtype_out then term else Ops.cast term dtype_out
  in
  let sum = Ops.reduce term Op.Add [ k ] in
  let on_core n = Opt.Tc { axis = 0; tc_select = n; tc_opt = 2; use_tc = 1 } in
  let opts = Option.to_list (Option.map on_core core) in
  let out = buffer 0 (rows * columns) dtype_out in
  let store = Ops.store (at out Ops.O.((i * int columns) + j)) sum in
  {
    name =
      Format.asprintf "a product of %a into %a, %d x %d x %d" Dtype.pp dtype_in
        Dtype.pp dtype_out rows inner columns;
    sink = sink ~opts "product" [ Ops.end_ store [ i; j ] ];
    sizes = [ (1, dtype_in, left); (2, dtype_in, right) ];
  }

(* A selection by a compare, a division and a conversion of scalars. *)
let scalars =
  let i = range 10 in
  let a = at (buffer 1 10 Int32) i and b = at (buffer 2 10 Int32) i in
  let least = Ops.where (Ops.lt a b) a b in
  let third = Ops.alu least Truncdiv [ i32 3 ] in
  sink "scalars"
    [
      Ops.end_
        (Ops.store (at (buffer 0 10 Float64) i) (Ops.cast third Float64))
        [ i ];
    ]

(* A loop of more trips and an element farther away than 32 bits count, every
   second one so that it takes no vectors. *)
let far =
  let trips = 1 lsl 32 in
  let i = Ops.range ~axis_type:Loop ~dtype:Int64 (Int trips) [ 0 ] in
  let wide n = Ops.int ~dtype:Int64 n in
  let place = Ops.add (Ops.mul i (wide 2)) (wide (1 lsl 31)) in
  let out = buffer 0 (3 * trips) Uint8 in
  sink "far"
    [ Ops.end_ (Ops.store (at out place) (Ops.int ~dtype:Uint8 1)) [ i ] ]

let half_around =
  let i = Ops.load (at (buffer 1 1 Int64) (Ops.int 0)) [] in
  let place = Ops.add i (Ops.int ~dtype:Int64 (-(1 lsl 62))) in
  let one = Ops.int ~dtype:Int16 1 in
  sink "half_around" [ Ops.store (at (buffer 0 4 Int16) place) one ]

(* Twice the first [n] elements of a buffer in registers, written over them, and
   then their sums with the [n] after them. A loop fills the buffer, so that it
   is in the kernel's frame, where each of these is one access of [n] lanes. *)
let runs_of_frame (dt, n) =
  let run ?(from = 0) buf = Ops.v Shrink ~src:[ buf; i32 from; i32 n ] in
  let read ?from buf = Ops.load (run ?from buf) [] in
  let j = range (2 * n) in
  let cells = Shape.placeholder ~slot:7 ~addrspace:Reg [ 2 * n ] dt in
  let fill = Ops.store (at cells j) (at (buffer 1 (2 * n) dt) j) in
  let cells = Ops.after cells [ Ops.end_ fill [ j ] ] in
  let twice = Ops.store (run cells) (Ops.add (read cells) (read cells)) in
  let cells = Ops.after cells [ twice ] in
  let sums = Ops.add (read cells) (read ~from:n cells) in
  sink "runs_of_frame" [ Ops.store (elements 0 dt n) sums ]

(* The last 3 elements of 7 in the kernel's frame, over which each trip of a
   loop writes the 3 from its count on: the last trips read what they write. *)
let run_over_itself dt =
  let run from buf = Ops.v Shrink ~src:[ buf; from; i32 3 ] in
  let j = range 7 and i = range ~axis:1 4 in
  let cells = Shape.placeholder ~slot:7 ~addrspace:Reg [ 7 ] dt in
  let fill = Ops.store (at cells j) (at (buffer 1 7 dt) j) in
  let cells = Ops.after cells [ Ops.end_ fill [ j ] ] in
  let last = run (i32 4) in
  let moved = Ops.store (last cells) (Ops.load (run i cells) []) in
  let cells = Ops.after cells [ Ops.end_ moved [ i ] ] in
  sink "run_over_itself"
    [ Ops.store (elements 0 dt 3) (Ops.load (last cells) []) ]

let runs =
  let types = Dtype.[ Int8; Int16; Float16; Int32; Float32; Float64 ] in
  List.concat_map (fun dt -> List.map (fun n -> (dt, n)) [ 3; 5; 6; 7 ]) types

let overlaps = Dtype.[ Int8; Int16; Float16; Int32; Float32 ]

(* Two halves of one vector, beside each other: a cell that holds it is read
   back, so that the halves come from one register under two names. *)
let halves_of_one dt =
  let whole = Ops.load (elements 1 dt 4) [] in
  let x = Ops.add whole whole in
  let cell = Shape.placeholder ~slot:7 ~addrspace:Reg [ 4 ] dt in
  let all buf = Ops.v Shrink ~src:[ buf; i32 0; i32 4 ] in
  let cell = Ops.after cell [ Ops.store (all cell) x ] in
  let y = Ops.load (all cell) [] in
  let kept = Ops.store (elements 2 dt 4) y in
  let lane u k = Ops.index u [ i32 k ] in
  let out = Ops.after (buffer 0 4 dt) [ kept ] in
  let halves = Shape.stack [ lane x 0; lane x 1; lane y 0; lane y 1 ] in
  sink "halves_of_one" [ Ops.store (all out) halves ]

let reversed_in_frame n =
  let i = range n and j = range ~axis:1 n in
  let cells = Shape.placeholder ~slot:7 ~addrspace:Reg [ n ] Float64 in
  let fill = Ops.store (at cells i) (at (buffer 1 n Float64) i) in
  let cells = Ops.after cells [ Ops.end_ fill [ i ] ] in
  let last = Ops.load (at cells (i32 (n - 1))) [] in
  let back = Ops.load (at cells (Ops.sub (i32 (n - 1)) j)) [] in
  let store = Ops.store (at (buffer 0 n Float64) j) (Ops.sub back last) in
  sink "reversed_in_frame" [ Ops.end_ store [ j ] ]

let gated_read dt =
  let i = Ops.range (Int 6) [ 0 ] and zero = Ops.int 0 in
  let gate = Ops.ne i (Ops.int 3) in
  let cell = Shape.placeholder ~slot:1 ~addrspace:Reg [ 1 ] dt in
  let cell =
    Ops.after cell [ Ops.store (at cell zero) (Ops.cast (i32 5) dt) ]
  in
  let held = at (Ops.after cell [ i ]) (Shape.valid zero gate) in
  let held = Ops.load held [] in
  let read = Ops.store (at (buffer 0 6 dt) i) held in
  let next = Ops.cast (Ops.add i (Ops.int 1)) dt in
  let step = Ops.store (at (Ops.after cell [ held ]) zero) next in
  sink "gated_read" [ Ops.end_ (Ops.group [ read; step ]) [ i ] ]

let table ?opts bytes =
  let i = range (String.length bytes) in
  let table = Ops.v ~arg:(Bytes bytes) Op.Binary in
  let out = buffer 0 (String.length bytes) Uint8 in
  sink ?opts "table" [ Ops.end_ (Ops.store (at out i) (at table i)) [ i ] ]

(* A variable that holds a function's address. *)
let entry =
  Ops.variable ~dtype:Int64 "entry" (`Int Bigint.zero)
    (`Int (Bigint.of_int max_int))

let first_of dt = Ops.index (Shape.param ~shape:[ Int 1 ] 0 dt) [ Ops.int 0 ]
let calling f args = sink "call" [ Ops.call (Ops.native f) args ]

let calls_an_address =
  let x = Ops.load (elements 1 Dtype.Int64 4) [] in
  let twice = Ops.add x x in
  let out slot deps =
    Ops.v Shrink ~src:[ Ops.after (buffer slot 4 Int64) deps; i32 0; i32 4 ]
  in
  let first = Ops.store (elements 0 Dtype.Int64 4) twice in
  let written = Ops.index (Ops.after (buffer 0 4 Int64) [ first ]) [ i32 0 ] in
  let call = Ops.call (Ops.native Address) [ entry; written ] in
  sink "call" [ Ops.store (out 2 [ call ]) twice ]

let calls_programs =
  let twice =
    let x = Ops.load (elements 1 Dtype.Int64 4) [] in
    sink "twice" [ Ops.store (elements 0 Dtype.Int64 4) (Ops.add x x) ]
  in
  let storage () = Ops.new_buffer "CPU" 4 Int64 in
  let call () = Ops.call twice [ storage (); storage () ] in
  Ops.body (Shape.launch [ call (); call () ])

let uncallable =
  let returned =
    Ops.call (Ops.native ~returns:(Ops.Scalar Int32) Address) [ entry ]
  in
  let put = sink "put" [ Ops.store (first_of Int32) (i32 1) ] in
  let by_address = "make this call of an address" in
  [
    ( "a kernel compiled on its own",
      sink "call" [ Ops.call put [ first_of Int32 ] ],
      "call the kernel put: " );
    ("C code", calling (Format "") [], "call C code: ");
    ("a symbol", calling (Symbol "f") [ first_of Int32 ], "call the function f");
    ( "a returned value",
      sink "call" [ Ops.store (first_of Int32) returned ],
      by_address );
    ( "a float",
      calling Address [ entry; Ops.load (first_of Float32) [] ],
      by_address );
    ( "a ninth argument",
      calling Address (entry :: List.init 9 Ops.int),
      by_address );
    ("no address", calling Address [], by_address);
  ]

let filling bytes (c : computation) =
  let size (s : source) = Dtype.itemsize s.dt in
  bytes / List.fold_left (fun widest s -> max widest (size s)) 1 c.sources

let all ~bytes widths =
  List.concat
    [
      [ calls_an_address; calls_programs ];
      List.concat_map
        (fun c -> List.map (one c) (filling bytes c :: widths))
        computations;
      List.map (fun k -> k.sink) kernels;
      [ reversed_in_frame 375 ];
      List.map gated_read Dtype.[ Int32; Float32 ];
      List.map halves_of_one Dtype.[ Int32; Float32 ];
      [ table "abc" ];
      List.map runs_of_frame runs;
      List.map run_over_itself overlaps;
      List.map counting countings;
      List.concat_map (fun dt -> List.map gathers (patterns dt)) every;
    ]

(* Programs *)

let compile r k = Codegen.compile (Codegen.linearize k r) r

let listing prg =
  match Ops.arg (Ops.nth prg 2) with
  | Ops.String s -> s
  | _ -> invalid_arg "a program has no listing"

let contains sub s =
  let n = String.length sub in
  let rec from i =
    i + n <= String.length s && (String.sub s i n = sub || from (i + 1))
  in
  from 0

let lines s = List.map String.trim (String.split_on_char '\n' s)

(* The lines of the loops of the listing [s] that hold no other, each from after
   its label to its jump back. *)
let innermost ~is_jump s =
  let jumped_to l =
    match String.split_on_char ' ' l with
    | j :: rest when is_jump j ->
        Some (List.nth rest (List.length rest - 1) ^ ":")
    | _ -> None
  in
  (* [last]: the lines since the last jump back, reversed. *)
  let rec loops last = function
    | [] -> []
    | l :: rest -> (
        match jumped_to l with
        | Some label when List.mem label last ->
            List.rev (List.take_while (( <> ) label) last) :: loops [] rest
        | Some label when not (List.mem label rest) -> loops [] rest
        | _ -> loops (l :: last) rest)
  in
  loops [] (lines s)

(* Loops of which a trip may read or store over what another trip stores. *)
let in_order =
  List.concat_map
    (fun n ->
      [
        stored_twice Int32 n;
        read_ahead Float32 n;
        adds_first Int32 n;
        two_widths n;
        plus_their_sum Int32 n;
      ])
    [ 1; 2; 3; 5; 7; 67 ]
