(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module P = Nx_kernel.Prog
module E = P.E
module D = Nx_array.Dtype

let ln2 = 0.693147180559945309417
let two_over_sqrt_pi = 1.12837916709551257390

(* A node's value and its tangent, [None] for zero. *)
type dual = { v : E.any; t : E.any option }
type t = { ins : D.any iarray; outs : dual iarray; extra : E.any list }

let tangible (D.Any dt) =
  match D.kind dt with
  | Float | Complex -> true
  | Signed | Unsigned | Boolean -> false

let is_complex (D.Any dt) = D.is Complex dt
let outputs d = Iarray.length d.outs
let value d k = (Iarray.get d.outs k).v
let tangent d k = (Iarray.get d.outs k).t
let extra d = d.extra
let dtype = E.any_dtype

(* Operand [j] of a program over [ins]. *)
let read ins j =
  let (D.Any dt) = Iarray.get ins j in
  E.any (E.input j dt)

let const (D.Any dt) x = E.any (E.const dt (D.of_float dt x))

(* The imaginary unit times [x] in the complex dtype [dt]. *)
let imaginary (D.Any dt) x =
  match D.kind dt with
  | Complex -> E.any (E.const dt { Complex.re = 0.; im = x })
  | Float | Signed | Unsigned | Boolean -> invalid_arg "Scalar.imaginary"

let cast dt x = if dtype x = dt then x else E.node (Op1 (Cast, dt, x))
let unary k x = E.node (Op1 (Unary k, dtype x, x))
let binary k x y = E.node (Op2 (Binary k, x, y))
let mul x y = binary Mul x y
let sub x y = binary Sub x y
let exp x = unary Exp x
let equal x y = E.node (Op2 (Compare Equal, x, y))
let where c x y = E.node (Op3 (Where, c, x, y))

(* Tangents *)

let plus x y =
  match (x, y) with
  | Some a, Some c -> Some (binary Add a c)
  | (Some _ as s), None | None, (Some _ as s) -> s
  | None, None -> None

let minus x y =
  match (x, y) with
  | Some a, Some c -> Some (sub a c)
  | (Some _ as s), None -> s
  | None, Some c -> Some (unary Neg c)
  | None, None -> None

let scaled t c = Option.map (fun t -> mul t c) t

(* The real dtype of a complex one's parts. *)
let part (D.Any dt) =
  match D.kind dt with
  | D.Complex ->
      let (D.Any_float f) = D.part dt in
      D.Any f
  | _ -> invalid_arg "Scalar.part"

let same_coordinates a b =
  let parts a (D.Any f) =
    is_complex a
    &&
    let (D.Any p) = part a in
    D.equal p f
  in
  parts a b || parts b a

(* [1 - x²] as [(1 - x) (1 + x)], exact where [x²] rounds near [|x| = 1]. *)
let one_minus_square x =
  let one = const (dtype x) 1. in
  mul (sub one x) (binary Add one x)

(* The tangent of a complex [sign x = y], [y] turning by [Im (t / x)] radians:
   [i y Im (t / x)], zero at the origin, where [y] is. *)
let complex_sign x y t =
  let dt = dtype x in
  let q = binary Fdiv t x in
  let im = cast (part dt) (mul q (imaginary dt (-1.))) in
  let turn = mul y (mul (imaginary dt 1.) (cast dt im)) in
  let zero = const dt 0. in
  where (equal x zero) zero turn

let unary_tangent (k : P.unary) ~x ~y t =
  let lit v = const (dtype x) v in
  let div = binary Fdiv and add = binary Add and neg = unary Neg in
  let sqrt = unary Sqrt in
  match k with
  | Neg -> Some (neg t)
  | Recip -> Some (neg (mul t (mul y y)))
  | Abs ->
      (* [t] times [±1], not a selection between [t] and [-t]: transposed, a
         selection adds the unselected branch's [+0.] to the cotangent and loses
         a [-0.]. *)
      let nonnegative = E.node (Op2 (Compare Less_equal, lit 0., x)) in
      Some (mul t (where nonnegative (lit 1.) (lit (-1.))))
  | Sign -> if is_complex (dtype x) then Some (complex_sign x y t) else None
  | Sqrt -> Some (mul t (div (lit 0.5) y))
  | Exp -> Some (mul t y)
  | Exp2 -> Some (mul (lit ln2) (mul t y))
  | Log -> Some (div t x)
  | Log2 -> Some (div t (mul x (lit ln2)))
  | Log1p -> Some (div t (add x (lit 1.)))
  | Expm1 -> Some (mul t (unary Exp x))
  | Sin -> Some (mul t (unary Cos x))
  | Cos -> Some (neg (mul t (unary Sin x)))
  | Tan -> Some (mul t (add (lit 1.) (mul y y)))
  | Asin -> Some (div t (sqrt (one_minus_square x)))
  | Acos -> Some (neg (div t (sqrt (one_minus_square x))))
  | Atan -> Some (div t (add (lit 1.) (mul x x)))
  | Sinh -> Some (mul t (unary Cosh x))
  | Cosh -> Some (mul t (unary Sinh x))
  | Tanh -> Some (mul (add t (mul t y)) (sub (lit 1.) y))
  | Asinh -> Some (div t (sqrt (add (mul x x) (lit 1.))))
  | Acosh -> Some (div t (mul (sqrt (sub x (lit 1.))) (sqrt (add x (lit 1.)))))
  | Atanh -> Some (div t (one_minus_square x))
  | Erf -> Some (mul t (mul (lit two_over_sqrt_pi) (unary Exp (neg (mul x x)))))
  | Floor | Ceil | Round | Trunc -> None

(* The tangent of an extreme of [a] and [b] whose operand [first] wins where [a]
   does: where they tie each takes half of each tangent, where neither wins (a
   NaN) nothing. *)
let extreme ~first a c ta tc =
  let dt = dtype a in
  let zero = const dt 0. in
  let ta = Option.value ta ~default:zero
  and tc = Option.value tc ~default:zero in
  let half = const dt 0.5 in
  let tie = binary Add (mul half ta) (mul half tc) in
  let less x y = E.node (Op2 (Compare Less, x, y)) in
  let wins_a, wins_c =
    if first then (less c a, less a c) else (less a c, less c a)
  in
  where (equal a c) tie (where wins_a ta (where wins_c tc zero))

let binary_tangent (k : P.binary) ~x ~z ~y tx tz =
  let lit v = const (dtype x) v in
  let div = binary Fdiv in
  let zero_at v = equal v (lit 0.) in
  match k with
  | Add -> plus tx tz
  | Sub -> minus tx tz
  | Mul -> plus (scaled tx z) (Option.map (mul x) tz)
  | Fdiv -> minus (Option.map (fun t -> div t z) tx) (scaled tz (div y z))
  | Pow ->
      (* [z x^(z - 1)]; where [z] is 0, the same function as [(z / x) x^z],
         whose [z / x] is exactly 0, so that no zero meets an infinite power at
         any order, and 0 where [x] is 0 or not finite ([x - x] is not 0): the
         tangent along [x] is 0 where [z] is, and its derivatives are those of
         [z x^(z - 1)]. *)
      let quotient = mul (div z x) y in
      let at_zero =
        where (zero_at x) (lit 0.) (where (zero_at (sub x x)) quotient (lit 0.))
      in
      let base =
        where (zero_at z) at_zero (mul z (binary Pow x (sub z (lit 1.))))
      in
      let exponent = where (zero_at x) (lit 0.) (mul (unary Log x) y) in
      plus (scaled tx base) (scaled tz exponent)
  | Mod -> minus tx (scaled tz (unary Trunc (div x z)))
  | Atan2 ->
      let den = binary Add (mul x x) (mul z z) in
      minus (scaled tx (div z den)) (scaled tz (div x den))
  | Maximum -> Some (extreme ~first:true x z tx tz)
  | Minimum -> Some (extreme ~first:false x z tx tz)
  | Idiv | And | Or | Xor | Threefry -> None

(* [nd]'s tangent, its value being [y]. *)
let node_tangent y : dual P.node_over -> E.any option = function
  | In _ | Coord _ | Const _ -> None
  | Op1 (Copy, _, x) -> x.t
  | Op1 (Cast, dt, x) -> if tangible dt then Option.map (cast dt) x.t else None
  | Op1 (Bitcast, _, _) -> None
  | Op1 (Unary u, _, x) ->
      Option.bind x.t (fun t -> unary_tangent u ~x:x.v ~y t)
  | Op2 (Compare _, _, _) -> None
  | Op2 (Binary _, { t = None; _ }, { t = None; _ }) -> None
  | Op2 (Binary k, x, z) -> binary_tangent k ~x:x.v ~z:z.v ~y x.t z.t
  | Op3 (Where, _, { t = None; _ }, { t = None; _ }) -> None
  | Op3 (Where, c, x, z) ->
      let zero = const (dtype x.v) 0. in
      let t s = Option.value s ~default:zero in
      Some (where c.v (t x.t) (t z.t))
  | Op3 (Fma, x, y, z) ->
      plus (plus (scaled x.t y.v) (Option.map (mul x.v) y.t)) z.t

let derivative (p : P.t) ~tangents ~extra =
  let n = Iarray.length p.ins in
  let has j = tangents.(j) && tangible (Iarray.get p.ins j) in
  let moving = List.filter has (List.init n Fun.id) in
  let ins =
    Iarray.concat
      [
        p.ins;
        Iarray.of_list (List.map (Iarray.get p.ins) moving);
        Iarray.of_array extra;
      ]
  in
  (* Each operand's tangent, an operand itself. *)
  let tangent = Array.make n None in
  List.iteri (fun i j -> tangent.(j) <- Some (read ins (n + i))) moving;
  let dual _ = function
    | P.In j -> { v = read ins j; t = tangent.(j) }
    | nd ->
        let v = E.node (P.map (fun x -> x.v) nd) in
        { v; t = (if tangible (dtype v) then node_tangent v nd else None) }
  in
  let duals = P.fold dual p in
  let first = n + List.length moving in
  {
    ins;
    outs = Iarray.map (Array.get duals) p.outs;
    extra = List.init (Array.length extra) (fun e -> read ins (first + e));
  }

let program d ~outs = P.of_exprs ~ins:d.ins (Iarray.of_array outs)

(* The identities made so far, by dtype code. A slot two domains fill at once
   keeps either's program, which are equal. *)
let identities : P.t option array = Array.make (List.length D.all) None

let identity (D.Any dt as d) =
  let i = D.code dt in
  match identities.(i) with
  | Some p -> p
  | None ->
      let p = P.v ~ins:[| d |] [| In 0 |] ~outs:[| 0 |] in
      identities.(i) <- Some p;
      p

(* Parts of programs *)

(* These two match each node by hand, and so allocate their results and marks
   alone: vmap asks both at each operation. *)

let depends (p : P.t) reads =
  let d = Array.make (Iarray.length p.nodes) false in
  Iarray.iteri
    (fun k (n : P.node) ->
      d.(k) <-
        (match n with
        | In j -> reads.(j)
        | Coord _ | Const _ -> false
        | Op1 (_, _, i) -> d.(i)
        | Op2 (_, i, j) -> d.(i) || d.(j)
        | Op3 (_, i, j, l) -> d.(i) || d.(j) || d.(l)))
    p.nodes;
  d

let positions flags =
  let count = Array.fold_left (fun c f -> if f then c + 1 else c) 0 flags in
  let ps = Array.make count 0 and next = ref 0 in
  for j = 0 to Array.length flags - 1 do
    if flags.(j) then begin
      ps.(!next) <- j;
      incr next
    end
  done;
  ps

let reads (p : P.t) ~outs =
  let n = Iarray.length p.nodes in
  let live = Array.make n false in
  Array.iter (fun o -> live.(Iarray.get p.outs o) <- true) outs;
  let r = Array.make (Iarray.length p.ins) false in
  for k = n - 1 downto 0 do
    if live.(k) then
      match Iarray.get p.nodes k with
      | In j -> r.(j) <- true
      | Coord _ | Const _ -> ()
      | Op1 (_, _, i) -> live.(i) <- true
      | Op2 (_, i, j) ->
          live.(i) <- true;
          live.(j) <- true
      | Op3 (_, i, j, l) ->
          live.(i) <- true;
          live.(j) <- true;
          live.(l) <- true
  done;
  positions r

let prune (p : P.t) ~loads ~outs =
  let index = Array.make (Iarray.length p.ins) (-1) in
  Array.iteri (fun k j -> index.(j) <- k) loads;
  let ins = Iarray.of_array (Array.map (Iarray.get p.ins) loads) in
  P.subst ~outs:(Iarray.of_array outs) ~ins
    (function
      | In j ->
          let (D.Any dt) = Iarray.get p.ins j in
          Some (P.E.any (P.E.input index.(j) dt))
      | Coord _ | Const _ | Op1 _ | Op2 _ | Op3 _ -> None)
    p

(* Transposes *)

exception Nonlinear of string

let transpose (p : P.t) ~linear ~cts =
  let m = Iarray.length p.ins and n = Iarray.length p.nodes in
  let constants = List.filter (fun j -> not linear.(j)) (List.init m Fun.id) in
  let first = List.length constants in
  let ins =
    Iarray.append
      (Iarray.of_list (List.map (Iarray.get p.ins) constants))
      (Iarray.of_array (Array.map (fun (_, dt, _) -> dt) cts))
  in
  let lin = depends p linear and dts = P.dtypes p in
  (* The constant nodes, recomputed over the fixed operands. *)
  let index = Array.make m (-1) in
  List.iteri (fun i j -> index.(j) <- i) constants;
  let constant k = function
    | _ when lin.(k) -> None
    | P.In j -> Some (read ins index.(j))
    | nd -> Some (E.node (P.map Option.get nd))
  in
  let constant = P.fold constant p in
  let at k = Option.get constant.(k) in
  (* Each node's cotangent, its contributions added in the order they come, with
     no zero before the first. *)
  let ct = Array.make n None in
  let add k c =
    ct.(k) <- Some (match ct.(k) with None -> c | Some a -> binary Add a c)
  in
  let given = Array.mapi (fun i _ -> read ins (first + i)) cts in
  Array.iteri
    (fun i (k, _, _) ->
      let o = Iarray.get p.outs k in
      add o (cast dts.(o) given.(i)))
    cts;
  let opct = Array.make m None in
  let nonlinear k = raise (Nonlinear (Nx.Prim.kind (Iarray.get p.nodes k))) in
  for k = n - 1 downto 0 do
    match ct.(k) with
    | Some c when lin.(k) -> (
        let zero () = const (dtype c) 0. in
        match Iarray.get p.nodes k with
        | In j ->
            opct.(j) <-
              Some (match opct.(j) with None -> c | Some a -> binary Add a c)
        | Coord _ | Const _ -> ()
        | Op1 (Copy, _, i) -> add i c
        | Op1 (Cast, _, i) -> add i (cast dts.(i) c)
        | Op1 (Unary Neg, _, i) -> add i (unary Neg c)
        | Op1 ((Unary _ | Bitcast), _, _) -> nonlinear k
        | Op2 (Binary Add, i, j) ->
            if lin.(i) then add i c;
            if lin.(j) then add j c
        | Op2 (Binary Sub, i, j) ->
            if lin.(i) then add i c;
            if lin.(j) then add j (unary Neg c)
        | Op2 (Binary Mul, i, j) -> (
            match (lin.(i), lin.(j)) with
            | true, false -> add i (mul c (at j))
            | false, true -> add j (mul (at i) c)
            | _ -> nonlinear k)
        | Op2 (Binary Fdiv, i, j) ->
            if lin.(j) then nonlinear k else add i (binary Fdiv c (at j))
        | Op2 (_, _, _) -> nonlinear k
        | Op3 (Where, w, i, j) ->
            if lin.(w) then nonlinear k;
            if lin.(i) then add i (where (at w) c (zero ()));
            if lin.(j) then add j (where (at w) (zero ()) c)
        | Op3 (Fma, i, j, l) ->
            (match (lin.(i), lin.(j)) with
            | true, true -> nonlinear k
            | true, false -> add i (mul c (at j))
            | false, true -> add j (mul (at i) c)
            | false, false -> ());
            if lin.(l) then add l c)
    | Some _ | None -> ()
  done;
  (* Operand [j]'s contribution where it is a cotangent as it stands. *)
  let given j =
    Option.bind opct.(j) (fun x ->
        Option.bind
          (Array.find_index (( == ) x) given)
          (fun i ->
            let _, _, whole = cts.(i) in
            if linear.(j) && whole then Some (j, i) else None))
  in
  let given = List.filter_map given (List.init m Fun.id) in
  List.iter (fun (j, _) -> opct.(j) <- None) given;
  let received = Array.map Option.is_some opct in
  let outs =
    List.filter_map
      (fun j -> if linear.(j) then opct.(j) else None)
      (List.init m Fun.id)
  in
  let received = Array.mapi (fun j r -> linear.(j) && r) received in
  match outs with
  | [] -> (given, None, received)
  | outs -> (given, Some (P.of_exprs ~ins (Iarray.of_list outs)), received)
