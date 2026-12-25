(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Division and square roots made from seeds, against the host's own, and those
   of integers against [Bigint]'s. On the host the seeds are C expressions as
   wrong as [Renderer.seeds] allows; on a GPU they are the processor's, in C for
   CUDA, and in the instructions that tolk writes for NVIDIA and AMD. Powers of
   two and logarithms are not exact, but a GPU computes them at a range of
   float32s in one kernel, so NVIDIA's errors are held here. *)

open Windtrap
open Tolk

(* Seeds *)

type text = { float : string; double : string }
(** The C expression of a function of a float32 and of a float64, [{0}]. *)

type seeds = { reciprocal : text; reciprocal_sqrt : text }

let computed { float; double } x =
  let text = if Dtype.equal (Ops.dtype x) Float64 then double else float in
  let returns = Ops.Scalar (Ops.dtype x) in
  Ops.call ~inline:true (Ops.native ~returns ~writes:[] (Format text)) [ x ]

(* Named by what they compute, so that other seeds make other programs. *)
let with_seeds { reciprocal = r; reciprocal_sqrt = s } =
  Renderer.variant
    ~name:(String.concat " " [ r.float; r.double; s.float; s.double ])
    ~seeds:
      { reciprocal = computed r; reciprocal_sqrt = computed s; exp2 = None }

(* The sign of an error. *)
type error = Low | High

(* As far from right as [Renderer.seeds] allows, and NaN where it allows any
   value. The cast to a float32 adds an error of up to 2^-24, 0.07 * 2^-20. *)
let wrong error =
  let seed y ~ends =
    let text worst least past =
      let factor =
        match error with Low -> 1. -. worst | High -> 1. +. worst
      in
      Printf.sprintf
        "(__builtin_fabs({0})>=%h&&__builtin_fabs({0})<%h?%s*%h:%s)" least past
        y factor ends
    in
    {
      float = "(float)" ^ text 0x1.2ep-20 0x1p-56 0x1p56;
      double = text 0x1.3fp-20 0x1p-480 0x1p480;
    }
  in
  let nan = "__builtin_nan(\"\")" in
  {
    reciprocal =
      seed "1.0/({0})"
        ~ends:
          (Printf.sprintf
             "(!__builtin_signbit({0})&&(({0})==0||__builtin_isinf({0}))?1.0/({0}):%s)"
             nan);
    reciprocal_sqrt = seed "1.0/__builtin_sqrt({0})" ~ends:nan;
  }

(* The renderer of the GPU's C, which alone reads the seeds below. *)
let in_c () = snd (Gpus.in_c "CUDA")

let nvidia =
  let asm name ty suffix reg =
    Printf.sprintf
      "([](%s x){{%s y;asm(\"%s.approx.ftz.%s %%0, \
       %%1;\":\"=%s\"(y):\"%s\"(x));return y;}}({0}))"
      ty ty name suffix reg reg
  in
  let seed name =
    { float = asm name "float" "f32" "f"; double = asm name "double" "f64" "d" }
  in
  { reciprocal = seed "rcp"; reciprocal_sqrt = seed "rsqrt" }

(* Kernels *)

(* Elements of a batch: each kernel computes one. *)
let count = 512

type target = {
  name : string;
  vectors : bool; (* Whether unrolled lanes are vectors, as a GPU's are not. *)
  renderer : unit -> Renderer.t;
  run :
    Ops.t -> (int * Dtype.value array) list -> (int * Dtype.value array) list;
}

let on_cuda prg buffers =
  let listing = Selection_kernels.listing prg in
  On_card.run ~listing (fun () -> Run.on (Gpus.gpu "CUDA") prg buffers)

let targets =
  let host name error =
    {
      name;
      vectors = true;
      renderer = (fun () -> with_seeds (wrong error) (Run.clang ()));
      run = (fun prg buffers -> Run.on_host prg buffers);
    }
  in
  let instructions name kind =
    let machine = Vendor.machine kind ~widths:[ 1 ] ~threads:[ 1 ] in
    {
      name = name ^ "'s instructions";
      vectors = false;
      renderer = machine.renderer;
      run = machine.run;
    }
  in
  [
    host "seeds too low" Low;
    host "seeds too high" High;
    {
      name = "CUDA";
      vectors = false;
      renderer = (fun () -> with_seeds nvidia (in_c ()));
      run = on_cuda;
    };
    instructions "NVIDIA" "CUDA";
    instructions "AMD" "AMD";
  ]

(* The kernel that stores [f] of element [i] of each of its inputs. *)
let elementwise ?(opts = []) dt inputs f =
  let buffer slot = Shape.param ~shape:[ Int count ] slot dt in
  let i = Ops.range ~axis_type:Weak (Int count) [ 0 ] in
  let at slot = Ops.index (buffer slot) [ i ] in
  let x = f (List.init inputs (fun k -> Ops.load (at (k + 1)) [])) in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:opts ())
    [ Ops.end_ (Ops.store (at 0) x) [ i ] ]

(* [f] on arrays of [count] operands or fewer. *)
let computes ?opts target dt inputs f =
  let program =
    fixture (fun () ->
        Codegen.to_program (elementwise ?opts dt inputs f) (target.renderer ()))
  in
  fun operands ->
    let n = Array.length (List.hd operands) in
    let padded a =
      Array.init count (fun i -> `Float (if i < n then a.(i) else 1.))
    in
    let buffers = List.mapi (fun k a -> (k + 1, padded a)) operands in
    let out = List.assoc 0 (target.run (program ()) buffers) in
    Array.init n (fun i -> Dtype.Value.to_float out.(i))

let ( /: ) a b = Ops.alu a Op.Fdiv [ b ]

let divides target dt =
  let f = function [ a; b ] -> a /: b | _ -> assert false in
  let run = computes target dt 2 f in
  fun pairs -> run [ Array.map fst pairs; Array.map snd pairs ]

let takes_roots target dt =
  let f = function [ x ] -> Ops.alu x Op.Sqrt [] | _ -> assert false in
  let run = computes target dt 1 f in
  fun xs -> run [ xs ]

(* The floats of a type *)

type format = { dt : Dtype.t; p : int; least : int; ordinary : int }
(** The precision, the exponent of the least normal float, and the exponents
    that ordinary operands lie within. *)

let single = { dt = Float32; p = 24; least = -126; ordinary = 56 }
let double = { dt = Float64; p = 53; least = -1022; ordinary = 480 }

(* An operation of float64, rounded to [f]. A float64 has more than twice the
   bits of a float32, so for these operations rounding twice is rounding
   once. *)
let rounded f x =
  if f.p = 24 then Int32.float_of_bits (Int32.bits_of_float x) else x

let any f =
  if f.p = 24 then Gen.map Int32.float_of_bits Gen.int32
  else Gen.map Int64.float_of_bits Gen.int64

(* [s * 2^e], with [s] in units of the last of [p] bits. *)
let scaled f s e = Float.ldexp (Int64.to_float s) (e - f.p + 1)
let exponent f = Gen.int_range f.least (-f.least + 1)
let ordinary f = Gen.int_range (-f.ordinary) (f.ordinary - 1)
let power n = Int64.shift_left 1L n
let significand f = Gen.int64_range (power (f.p - 1)) (Int64.pred (power f.p))

(* Hard operands *)

(* [n / 2^k], which is an integer. *)
let exact_shift n k = Bigint.(to_int64 (shift_right n k))
let low_bits n k = Int64.logand n (Int64.pred (power k))

(* Significands [a] and [b] whose quotient is [m / 2^t + j / (b * 2^t)], for an
   odd [m] of [k + 1] bits and a small odd [j]: as near a midpoint of floats of
   [k] bits as a quotient by [b] can be, [j] times. [t] is [k] for a quotient
   above 1, and [k + 1] for one below. That [a] is an integer gives the low [t]
   bits of [m]. *)
let near_midpoint f k =
  let open Gen in
  such_that
    (fun (a, _, _) -> power (f.p - 1) <= a && a < power f.p)
    (let+ b = map (Int64.logor 1L) (significand f)
     and+ j = of_list [ -5; -3; -1; 1; 3; 5 ]
     and+ above = bool in
     let rec inverse x steps =
       if steps = 0 then x
       else inverse Int64.(mul x (sub 2L (mul b x))) (steps - 1)
     in
     let t = if above then k else k + 1 in
     let m = low_bits Int64.(mul (inverse b 6) (of_int (-j))) t in
     let m = if above then Int64.logor m (power k) else m in
     (exact_shift Bigint.((of_int64 m * of_int64 b) + of_int j) t, b, t))

(* A root near a midpoint: [x * 2^(p+2) = m^2 - c] for a small [c] and an odd
   [m] of p + 1 bits. [m] is a square root of [c] modulo 2^(p+2), found a bit at
   a time, which exists as [c] is 1 modulo 8. *)
let root_near_midpoint f t =
  let k = f.p + 2 in
  let c = Int64.of_int (1 + (8 * t)) in
  let rec bit i m =
    if i > k then m
    else
      let off = low_bits Int64.(sub (mul m m) c) i in
      bit (i + 1) (if off = 0L then m else Int64.add m (power (i - 2)))
  in
  let m = low_bits (bit 4 1L) (k - 1) in
  let m = Int64.max m (Int64.sub (power (k - 1)) m) in
  let m = Bigint.of_int64 m in
  exact_shift Bigint.((m * m) - of_int64 c) k

let midpoints f exponents =
  let open Gen in
  let+ a, b, _ = near_midpoint f f.p and+ ea = exponents and+ eb = exponents in
  (scaled f a ea, scaled f b eb)

(* Significands at either end of a binade. *)
let ends f =
  let open Gen in
  let+ d = int_range 0 4 and+ above = bool in
  if above then Int64.add (power (f.p - 1)) (Int64.of_int d)
  else Int64.sub (power f.p) (Int64.of_int (d + 1))

let end_divisors f =
  let open Gen in
  let+ a = one_of [ ends f; significand f ]
  and+ b = ends f
  and+ ea = ordinary f
  and+ eb = ordinary f in
  (scaled f a ea, scaled f b eb)

(* The floats on both sides of the bounds of the ordinary operands. *)
let at_bounds f =
  let open Gen in
  let+ s = ends f
  and+ e = of_list [ -f.ordinary - 1; -f.ordinary; f.ordinary - 1; f.ordinary ]
  and+ negative = bool in
  let x = scaled f s e in
  if negative then -.x else x

(* [a * 2^e / b], as a quotient of normal floats, for an [e] that makes it
   subnormal or nearly so. Either operand or none is ordinary. *)
let spread f a b e =
  let open Gen in
  let+ eb = int_range (f.p + 4) (-f.least - 2) in
  (scaled f a (e + eb), scaled f b eb)

(* Near the midpoints of subnormals, of [k] bits. *)
let subnormal_midpoints f =
  let open Gen in
  let* k = int_range 0 (f.p - 1) in
  let* a, b, t = near_midpoint f k in
  spread f a b (f.least - f.p + t)

(* Quotients that are exact and of few bits, so that half of those that lose
   bits as subnormals lose exactly a half of the last. *)
let short_quotients f =
  let open Gen in
  let* c = int_range 1 7 and+ bits = int_range 1 (f.p - 4) and+ t = nat in
  let* e = int_range (f.least - f.p - 1) (f.least + 1) in
  let t = Int64.logor (low_bits (Int64.of_int t) bits) 1L in
  spread f (Int64.mul (Int64.of_int c) t) (Int64.of_int c) e

(* Quotients at the midpoint of the greatest subnormal and the least normal
   float, and as little below it as can be, which rounds to it, then to the
   least normal, and is the greatest subnormal. None is between it and the least
   normal. *)
let least_normals f =
  let greatest = Int64.pred (power f.p) in
  let quotients eb =
    [
      (scaled f greatest (eb + f.least - 1), Float.ldexp 1. eb);
      (scaled f (Int64.pred greatest) (eb + f.least), scaled f greatest eb);
    ]
  in
  List.concat_map quotients [ f.p + 4; f.ordinary; -f.least - 2 ]

(* The float before the positive [x]. *)
let before f x =
  if f.p = 24 then Int32.(float_of_bits (pred (bits_of_float x)))
  else Float.pred x

let covers_bounds f xs =
  let covers (side, bound) =
    cover side (Array.exists (fun x -> Float.abs x = bound) xs)
  in
  let least = Float.ldexp 1. (-f.ordinary)
  and past = Float.ldexp 1. f.ordinary in
  List.iter covers
    [
      ("the float before the least ordinary one", before f least);
      ("the least ordinary float", least);
      ("the greatest ordinary float", before f past);
      ("the float past it", past);
    ]

(* The zeros, infinities and NaN, and the two ends of each range. *)
let extremes f =
  let next x =
    if f.p = 24 then Int32.(float_of_bits (succ (bits_of_float x)))
    else Float.succ x
  in
  let before = before f in
  let around x = [ before x; x; next x ] in
  let positive =
    [ 0.; next 0.; next (next 0.); infinity; before infinity; 3. ]
    @ List.concat_map
        (fun e -> around (Float.ldexp 1. e))
        [ f.least; -f.ordinary; 0; f.ordinary ]
  in
  nan :: List.concat_map (fun x -> [ x; -.x ]) positive

(* Laws *)

let same a b =
  (Float.is_nan a && Float.is_nan b)
  || Int64.(equal (bits_of_float a) (bits_of_float b))

let wrongs = array (list float_exact)

(* The operands, the result and the expected one, where they differ. *)
let differences operands expected results =
  let line i x =
    if same expected.(i) x then [] else [ operands i @ [ x; expected.(i) ] ]
  in
  Array.to_list results |> List.mapi line |> List.concat |> Array.of_list

let is_quotient f run pairs =
  let expected = Array.map (fun (a, b) -> rounded f (a /. b)) pairs in
  let operands i = [ fst pairs.(i); snd pairs.(i) ] in
  equal wrongs [||] (differences operands expected (run pairs));
  expected

let is_root f run xs =
  let expected = Array.map (fun x -> rounded f (Float.sqrt x)) xs in
  equal wrongs [||] (differences (fun i -> [ xs.(i) ]) expected (run xs))

let batch g = Gen.array ~size:(Gen.int_range 1 count) g

let in_batches xs =
  let xs = Array.of_list xs in
  let batches = (Array.length xs + count - 1) / count in
  List.init batches (fun k ->
      Array.sub xs (k * count) (min count (Array.length xs - (k * count))))

let divisions target f =
  let run = divides target f.dt in
  let law name ?(covers = fun _ _ -> ()) operands =
    prop name ~count:20 (batch operands) (fun pairs ->
        covers pairs (is_quotient f run pairs))
  in
  let bounds pairs _ =
    covers_bounds f (Array.map fst pairs);
    covers_bounds f (Array.map snd pairs)
  in
  let subnormal _ quotients =
    let is x = x <> 0. && Float.abs x < Float.ldexp 1. f.least in
    cover "a subnormal quotient" (Array.exists is quotients)
  in
  group (Dtype.name f.dt)
    [
      law "any operands" (Gen.pair (any f) (any f));
      law "ordinary operands, near midpoints" (midpoints f (ordinary f));
      law "normal operands, near midpoints" (midpoints f (exponent f));
      law "divisors at the ends of a binade" (end_divisors f);
      law "operands about the bounds of ordinary ones" ~covers:bounds
        (Gen.pair (at_bounds f) (at_bounds f));
      law "subnormal quotients, near midpoints" ~covers:subnormal
        (subnormal_midpoints f);
      law "subnormal quotients, at midpoints" ~covers:subnormal
        (short_quotients f);
      test "the least normal quotients" (fun () ->
          let pairs = Array.of_list (least_normals f) in
          ignore (is_quotient f run pairs : float array));
      test "extremes" (fun () ->
          let xs = extremes f in
          List.concat_map (fun a -> List.map (fun b -> (a, b)) xs) xs
          |> in_batches
          |> List.iter (fun pairs ->
              ignore (is_quotient f run pairs : float array)));
    ]

let roots target f =
  let run = takes_roots target f.dt in
  let law name operands =
    prop name ~count:20 (batch operands) (is_root f run)
  in
  let open Gen in
  let near exponents =
    let+ t = int_range (-5000) 5000 and+ e = exponents in
    scaled f (root_near_midpoint f t) ((2 * (e / 2)) + 1)
  in
  let subnormal =
    let+ s = significand f and+ k = int_range 1 (f.p - 1) in
    scaled f (Int64.shift_right s k) f.least
  in
  group (Dtype.name f.dt)
    [
      law "any operand" (any f);
      law "ordinary operands, near midpoints"
        (near (int_range (-f.ordinary) (f.ordinary - 2)));
      law "normal operands, near midpoints"
        (near (int_range f.least (-f.least - 1)));
      law "subnormal operands" subnormal;
      test "extremes" (fun () -> is_root f run (Array.of_list (extremes f)));
    ]

(* The trips of the branch that a root of each operand takes. *)
let trips target f =
  let root = function
    | [ x ] ->
        let seeds = Option.get (target.renderer ()).seeds in
        let lowered = Exact.lower seeds (Ops.sink [ Ops.alu x Op.Sqrt [] ]) in
        let is_branch u =
          Ops.is Op.Range u && not (Ops.is_literal (Ops.nth u 0))
        in
        let nodes = Ops.toposort ~calls:Skip lowered in
        Ops.cast (Ops.nth (List.find is_branch nodes) 0) f.dt
    | _ -> assert false
  in
  let run = computes target f.dt 1 root in
  fun xs -> run [ xs ]

(* A branch taken by an ordinary operand gives the right float, late. *)
let branches target f =
  let run = trips target f in
  prop
    (Dtype.name f.dt ^ " operands take the branch unless they are ordinary")
    ~count:20
    (batch (Gen.one_of [ any f; at_bounds f ]))
    (fun xs ->
      covers_bounds f xs;
      let is_ordinary x =
        let x = Float.abs x in
        x >= Float.ldexp 1. (-f.ordinary) && x < Float.ldexp 1. f.ordinary
      in
      let expected = Array.map (fun x -> if is_ordinary x then 0. else 1.) xs in
      equal wrongs [||] (differences (fun i -> [ xs.(i) ]) expected (run xs)))

(* In [dt], narrower than float32: rounding from float64 rounds once too. *)
let narrow target dt =
  let rounded x = Dtype.Value.to_float (Dtype.truncate dt (`Float x)) in
  let of_bits n =
    Dtype.Value.to_float (Dtype.of_bits dt (Bigint.of_int (n land 0xffff)))
  in
  let agrees operands run expected =
    let check xs =
      let expected = Array.map (fun x -> rounded (expected x)) xs in
      equal wrongs [||]
        (differences (fun i -> operands xs.(i)) expected (run xs))
    in
    fun xs -> List.iter check (in_batches xs)
  in
  let all = List.init 0x10000 of_bits in
  let takes_roots = takes_roots target dt and divides = divides target dt in
  group (Dtype.name dt)
    [
      test "the root of every float" (fun () ->
          agrees (fun x -> [ x ]) takes_roots Float.sqrt all);
      test "a quotient by every float" (fun () ->
          (* An odd step, so that the numerators are every float too. *)
          List.init 0x10000 (fun n -> (of_bits (n * 40503), of_bits n))
          |> agrees (fun (a, b) -> [ a; b ]) divides (fun (a, b) -> a /. b));
    ]

(* Integers *)

let quotient_and_remainder (a, b) =
  Ops.[ alu a Op.Truncdiv [ b ]; alu a Op.Truncmod [ b ] ]

(* The kernel that divides the first of [operands at] by the second, [at k] the
   element of the buffer [k], into the buffers 0 and 3. *)
let dividing dt operands =
  let i = Ops.range ~axis_type:Weak (Int count) [ 0 ] in
  let at slot = Ops.index (Shape.param ~shape:[ Int count ] slot dt) [ i ] in
  let load slot = Ops.load (at slot) [] in
  let results = quotient_and_remainder (operands load) in
  let stores =
    List.map2 (fun slot x -> Ops.store (at slot) x) [ 0; 3 ] results
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~opts_to_apply:[] ())
    [ Ops.end_ (Ops.group stores) [ i ] ]

(* [run pairs] divides as [Bigint] does, but that the least number by -1, whose
   quotient [dt] does not hold, is itself. *)
let divides_integers target dt operands =
  let program =
    fixture (fun () ->
        Codegen.to_program (dividing dt operands) (target.renderer ()))
  in
  let least = Dtype.Value.to_z (Dtype.min dt) in
  let quotient a b =
    if Bigint.equal a least && Bigint.equal b Bigint.minus_one then a
    else Bigint.div a b
  in
  fun pairs ->
    let n = Array.length pairs in
    let operand of_pair =
      Array.init count (fun i ->
          `Int (if i < n then of_pair pairs.(i) else Bigint.one))
    in
    let out = target.run (program ()) [ (1, operand fst); (2, operand snd) ] in
    let line i (a, b) =
      let expected = [ quotient a b; Bigint.rem a b ] in
      let results =
        List.map (fun k -> Dtype.Value.to_z (List.assoc k out).(i)) [ 0; 3 ]
      in
      if List.equal Bigint.equal expected results then []
      else [ (a :: b :: results) @ expected ]
    in
    equal
      (array (list Dtypes.z))
      [||]
      (Array.of_list (List.concat (List.mapi line (Array.to_list pairs))))

let integers target dt =
  let open Gen in
  let least = Dtype.Value.to_z (Dtype.min dt)
  and greatest = Dtype.Value.to_z (Dtype.max dt) in
  let signed = Bigint.sign least < 0 in
  let holds x = Bigint.leq least x && Bigint.leq x greatest in
  let any = map Dtype.Value.to_z (Dtypes.value_of dt) in
  (* An integer of any number of bits. *)
  let spread =
    let+ x = any and+ k = int_range 0 (Dtype.bitsize dt - 1) in
    Bigint.shift_right x k
  in
  let not_0 = such_that (fun b -> not (Bigint.equal b Bigint.zero)) in
  let divisor = not_0 spread in
  (* A multiple of the divisor, or a neighbour of one. *)
  let near_multiple dividend divisor =
    let+ b = divisor and+ a = dividend and+ d = int_range (-1) 1 in
    let near = Bigint.(a - rem a b + of_int d) in
    ((if holds near then near else a), b)
  in
  (* Most batches hold hundreds of pairs, so few are drawn. *)
  let law name ?(covers = fun _ -> ()) operands pairs =
    let divides = divides_integers target dt operands in
    prop name ~count:8 (batch pairs) (fun pairs ->
        divides pairs;
        covers pairs)
  in
  let around_a_multiple pairs =
    let leaves r (a, b) =
      let a = Bigint.abs a and b = Bigint.abs b in
      Bigint.(gt b (of_int 2) && geq a b && equal (rem a b) (r b))
    in
    cover "a multiple" (Array.exists (leaves (fun _ -> Bigint.zero)) pairs);
    cover "one past a multiple"
      (Array.exists (leaves (fun _ -> Bigint.one)) pairs);
    cover "one before a multiple" (Array.exists (leaves Bigint.pred) pairs)
  in
  let both load = (load 1, load 2) in
  let constants =
    Bigint.[ of_int 3; of_int (-5); greatest; succ (shift_left one 40) ]
  in
  let by_constant c =
    law
      ("by " ^ Bigint.to_string c)
      (fun load -> (load 1, Ops.cconst dt (`Int c)))
      (map (fun a -> (a, c)) (one_of [ any; spread ]))
  in
  let of_constant c =
    law
      ("of " ^ Bigint.to_string c)
      (fun load -> (Ops.cconst dt (`Int c), load 2))
      (map (fun b -> (c, b)) divisor)
  in
  let constants = List.filter holds constants in
  let least_by_minus_one =
    let run = divides_integers target dt both in
    test "the least number by -1 is itself" (fun () ->
        run [| (least, Bigint.minus_one) |])
  in
  (* Operands whose bounds the kernel states: a dividend below 2^17 and a
     divisor below 2^24 are divided as floats. *)
  let bounded =
    let dividend = Bigint.of_int 0x1ffff and divisor = Bigint.of_int 0xffffff in
    let within limit x =
      let bound n = Ops.cconst dt (`Int n) in
      if signed then
        Ops.(maximum (minimum x (bound limit)) (bound (Bigint.neg limit)))
      else Ops.O.(x land bound limit)
    in
    let operands load = (within dividend (load 1), within divisor (load 2)) in
    let below limit = map (fun x -> Bigint.rem x limit) spread in
    law "operands of known bounds" ~covers:around_a_multiple operands
      (one_of
         [
           near_multiple (below dividend) (not_0 (below divisor));
           near_multiple (below dividend) (not_0 (below dividend));
           pair (constant dividend) (not_0 (below divisor));
         ])
  in
  let wide = Dtype.bitsize dt > 16 in
  group (Dtype.name dt)
    (List.concat
       [
         [
           law "any operands" both (pair any divisor);
           law "near a multiple" ~covers:around_a_multiple both
             (near_multiple spread divisor);
         ];
         (if wide then [ bounded ] else []);
         (if signed then [ least_by_minus_one ] else []);
         List.map by_constant constants;
         List.map of_constant constants;
       ])

(* What no kernel of [Codegen.to_program] gives [Exact.lower]. *)
let alone =
  let lower =
    let named x = Ops.ins ~dtype:(Ops.dtype x) x "seed" [] in
    Exact.lower { reciprocal = named; reciprocal_sqrt = named; exp2 = None }
  in
  let by_zero dt =
    let zero = Ops.cconst dt (`Int Bigint.zero) in
    let sink = lower (dividing dt (fun load -> (load 1, zero))) in
    let divides u = Ops.(is Op.Truncdiv u || is Op.Truncmod u) in
    let left = List.filter divides (Ops.toposort ~calls:Skip sink) in
    equal (list Uops.uop) [] left
  in
  let refuses (dt, op) =
    let four slot =
      let buffer = Shape.param ~shape:[ Int 4 ] slot dt in
      Ops.load (Shape.shrink buffer [ Some (Int 0, Int 4) ]) []
    in
    let operands = if op = Op.Sqrt then [] else [ four 2 ] in
    let sink = Ops.sink [ Ops.alu (four 1) op operands ] in
    raises_match
      (Exn.invalid_arg ~sub:(Op.name op ^ " of 4 lanes"))
      (fun () -> lower sink)
  in
  group "lower"
    [
      cases "divides by the constant 0" ~id:Dtype.name Dtype.ints by_zero;
      cases "refuses vectors by name"
        ~id:(fun (dt, op) -> Op.name op ^ " " ^ Dtype.name dt)
        Dtype.
          [
            (Float32, Op.Fdiv);
            (Float64, Sqrt);
            (Int32, Truncdiv);
            (Int16, Truncmod);
          ]
        refuses;
    ]

(* Quotients of quotients, in and around a loop, in which one result is the next
   one's operand. *)
let nested ?opts target =
  let trips = 3 in
  let f = function
    | [ a; b ] ->
        let j = Ops.range ~axis_type:Weak (Int trips) [ 1 ] in
        let k = Ops.cast j Float64 in
        let term = a /: Ops.O.(b + k) /: b in
        Ops.reduce term Op.Add [ j ] /: a
    | _ -> assert false
  in
  let run = computes ?opts target Float64 2 f in
  fun pairs ->
    let expected (a, b) =
      let term k = a /. (b +. Float.of_int k) /. b in
      List.fold_left ( +. ) 0. (List.init trips term) /. a
    in
    let operands i = [ fst pairs.(i); snd pairs.(i) ] in
    let results = run [ Array.map fst pairs; Array.map snd pairs ] in
    equal wrongs [||] (differences operands (Array.map expected pairs) results)

let nests target =
  let unrolled =
    Opt.Split { axis = 0; amount = 4; target = Upcast; top = false }
  in
  let law name ?opts () =
    prop name ~count:20
      (batch (Gen.pair (any double) (any double)))
      (nested ?opts target)
  in
  law "quotients of quotients, around a loop" ()
  ::
  (if target.vectors then []
   else [ law "quotients of quotients, unrolled" ~opts:[ unrolled ] () ])

(* NVIDIA states no error for its seeds of float64. They read the high half of
   their operand alone: these are all the halves of two binades, over the least
   low half and the greatest. *)
let nvidia_double =
  let share = 0x200000 / count in
  (* Element [i] is the worst error over its share of the halves. *)
  let kernel error low =
    let range n axis = Ops.range ~axis_type:Weak (Int n) [ axis ] in
    let i = range count 0 and j = range share 1 in
    let half = Ops.O.((i * int share) + j + int 0x3ff00000) in
    let bits = Ops.O.((Ops.cast half Uint64 lsl int 32) + int low) in
    let e = error (Ops.bitcast bits Float64) in
    let worst =
      Ops.reduce (Ops.alu e Op.Max [ Ops.alu e Op.Neg [] ]) Op.Max [ j ]
    in
    let out = Ops.index (Shape.param ~shape:[ Int count ] 0 Float64) [ i ] in
    Ops.sink
      ~kernel:(Ops.kernel_info ~opts_to_apply:[] ())
      [ Ops.end_ (Ops.store out worst) [ i ] ]
  in
  let fma a b c = Ops.alu a Op.Mulacc [ b; c ] in
  let minus_one x = Shape.const_like x (`Float (-1.)) in
  let reciprocal x = fma x (computed nvidia.reciprocal x) (minus_one x) in
  (* 1 - x y^2 is twice the relative error of y. *)
  let reciprocal_sqrt x =
    let y = computed nvidia.reciprocal_sqrt x in
    Ops.O.(fma (x * y) y (minus_one x) * float 0.5)
  in
  let within name error =
    cases name ~id:(Printf.sprintf "low half %x") [ 0; 0xffffffff ] (fun low ->
        let renderer = in_c () in
        let program = Codegen.to_program (kernel error low) renderer in
        let errors = List.assoc 0 (on_cuda program []) in
        let worst = Array.fold_left Dtype.Value.max (`Float 0.) errors in
        at_most float_exact ~than:0x1.4p-20 (Dtype.Value.to_float worst))
  in
  group "NVIDIA's seeds of float64"
    [ within "1 / x" reciprocal; within "1 / sqrt x" reciprocal_sqrt ]

let nvidia = List.find (fun t -> t.name = "NVIDIA's instructions") targets

(* The greatest distance, in units, of [f] in NVIDIA's instructions from the
   float64's rounded once, at the float32s of bits [from] to below [until] and,
   where [negated], their negations. Element [i] of the kernel's output is the
   greatest over its share of them. *)
let farthest f ~from ~until ~negated =
  let share = 0x1000 in
  let count = (until - from) / share in
  let kernel =
    let range n axis = Ops.range ~axis_type:Weak (Int n) [ axis ] in
    let i = range count 0 and j = range share 1 in
    let sign = range (if negated then 2 else 1) 2 in
    let bits = Ops.O.((i * int share) + j + int from) in
    let magnitude = Ops.bitcast (Ops.cast bits Uint32) Dtype.Float32 in
    let x = Ops.where Ops.O.(sign < int 1) magnitude Ops.O.(-magnitude) in
    let right = Ops.cast (f (Ops.cast x Dtype.Float64)) Dtype.Float32 in
    let rank y = Ops.cast (Ops.bitcast y Dtype.Uint32) Dtype.Int64 in
    let apart = Ops.O.(rank (f x) - rank right) in
    let far = Ops.alu apart Op.Max [ Ops.alu apart Op.Neg [] ] in
    let worst = Ops.reduce far Op.Max [ j; sign ] in
    let out =
      Ops.index (Shape.param ~shape:[ Int count ] 0 Dtype.Int64) [ i ]
    in
    Ops.sink
      ~kernel:(Ops.kernel_info ~opts_to_apply:[] ())
      [ Ops.end_ (Ops.store out worst) [ i ] ]
  in
  let program = Codegen.to_program kernel (nvidia.renderer ()) in
  let distances = List.assoc 0 (nvidia.run program []) in
  let worst = Array.fold_left Dtype.Value.max (`Int Bigint.zero) distances in
  Bigint.to_int (Dtype.Value.to_z worst)

(* The powers are held at every magnitude from 2^-25 to below 2^8: the power of
   a lesser one is 1, and of a greater one 0 or infinite. *)
let nvidia_exp2 =
  let exact =
    let ends =
      Float.
        [
          -0.;
          0x1p-149;
          -0x1p-149;
          256.;
          -256.;
          0x1p127;
          -0x1p127;
          infinity;
          neg_infinity;
          nan;
        ]
    in
    Array.of_list (List.init 279 (fun i -> Float.of_int (i - 150)) @ ends)
  in
  let power =
    computes nvidia Float32 1 (function
      | [ x ] -> Ops.exp2 x
      | _ -> assert false)
  in
  group "NVIDIA's power of two"
    [
      test "is exact at whole numbers, tiny ones and past both ends" (fun () ->
          let expected =
            Array.map (fun x -> rounded single (Float.exp2 x)) exact
          in
          equal wrongs [||]
            (differences (fun i -> [ exact.(i) ]) expected (power [ exact ])));
      test "is within 2 units" (fun () ->
          at_most int ~than:2
            (farthest Ops.exp2 ~from:0x33000000 ~until:0x43800000 ~negated:true));
    ]

(* The logarithms are held from 2^-8 to below 2^8, around 1, where the exponent
   and the mantissa's logarithm cancel. Beyond, the exponent dwarfs the rest. *)
let nvidia_log2 =
  test "NVIDIA's logarithm is within a unit" (fun () ->
      at_most int ~than:1
        (farthest Ops.log2 ~from:0x3b800000 ~until:0x43800000 ~negated:false))

let on target =
  let each tests = List.map (tests target) [ single; double ] in
  group target.name
    [
      group "quotients" (each divisions);
      group "roots" (each roots);
      group "narrower floats"
        (List.map (narrow target) Dtype.[ Float16; Bfloat16 ]);
      group "integers" (List.map (integers target) Dtype.ints);
      group "kernels" (nests target);
    ]

let of_ordinary =
  let target = List.hd targets in
  group "the branch" [ branches target single; branches target double ]

let () =
  exit
    (run "Tolk.Exact"
       (nvidia_double :: nvidia_exp2 :: nvidia_log2 :: alone :: of_ordinary
      :: List.map on targets))
