(* Tests of Tolk.Decomp_op: fast_idiv divides, threefry2x32 is the
   Threefry-2x32-20 hash, and each pattern rewrites a graph as its golden states
   and keeps the value of what it rewrites. *)

open Windtrap
open Tolk
open Dtypes

let i n = `Int (Bigint.of_int n)

let var ?(dtype = Dtype.Int32) name lo hi =
  Ops.variable ~dtype name (`Int lo) (`Int hi)

let v ?dtype name lo hi = var ?dtype name (Bigint.of_int lo) (Bigint.of_int hi)
let param ?(slot = 0) dt = Shape.param slot dt
let target = Helpers.Target.empty

(* [everything] widens to any type; [nothing] has no type to widen to. *)
let everything = Renderer.v target
let nothing = Renderer.v ~native:(fun _ -> false) target

let renderer_named = function
  | "all" -> everything
  | "none" -> nothing
  | name -> invalid_arg name

let at ?params vars u = Interpreter.eval ?params ~vars u
let ops = Op.Set.of_list

(* [nodes op u] is the nodes of operation [op] under [u]. *)
let nodes op u =
  List.filter (fun n -> Ops.op n = op) (Ops.toposort ~calls:Enter u)

let has op u = nodes op u <> []

(* [keeps rewrite e] checks that [rewrite] leaves [e] as it is. *)
let keeps rewrite e = equal Uops.uop e (rewrite e)

(* [same ()] compares matchers by identity: an equal argument gives the matcher
   made for it before. *)
let same () =
  Testable.make
    ~pp:(fun ppf _ -> Format.pp_print_string ppf "<matcher>")
    ~equal:( == )

(* A golden holds the sink of its inputs and that sink rewritten. *)
let rewrites file ~rewrite inputs =
  Golden.graph (file ^ ".golden") (fun () ->
      let s = Ops.sink inputs in
      Ops.sink [ s; rewrite s ])

(* fast_idiv *)

let dtype_named name = dtype_of_cell ("dtypes." ^ name)

(* The numerators a quotient is checked at: the ends of the range, each side of
   the first multiples of [d], and points spread between. *)
let numerators vmin vmax d =
  let spread = List.init 16 (fun k -> Bigint.(vmax * of_int k / of_int 15)) in
  [
    Bigint.zero;
    Bigint.one;
    Bigint.pred d;
    d;
    Bigint.succ d;
    Bigint.(d + d);
    Bigint.pred vmax;
    vmax;
  ]
  @ spread
  |> List.concat_map (fun n -> [ n; Bigint.neg n ])
  |> List.filter (fun n -> Bigint.(geq n vmin && leq n vmax))

let divides ?(vmin = Bigint.zero) vmax d u =
  List.iter
    (fun n ->
      equal
        ~msg:(Format.asprintf "%a / %a" Bigint.pp_print n Bigint.pp_print d)
        const
        (`Int (Bigint.div n d))
        (at [ ("x", `Int n) ] u))
    (numerators vmin vmax d)

(* The golden declines each dividend that can be negative, which fast_idiv
   divides (D571): those rows hold the quotients' values, and which dividends of
   32 bits or fewer are divided where 64 are there. *)
let grid =
  Golden.cases ~key:[ "dtype"; "vmin"; "vmax"; "d"; "renderer" ]
    "fast_idiv_grid.golden" (fun cell ->
      let int name = Bigint.of_string (cell name) in
      let dt = dtype_named (cell "dtype") and d = int "d" in
      let vmin = int "vmin" and vmax = int "vmax" in
      let x = var ~dtype:dt "x" vmin vmax in
      let renderer = renderer_named (cell "renderer") in
      let r = Decomp_op.fast_idiv renderer x d in
      if Bigint.sign vmin < 0 then begin
        let reach = Bigint.max (Bigint.neg vmin) vmax in
        let is ~msg divides = equal ~msg bool divides (Option.is_some r) in
        if Bigint.sign d <= 0 then is ~msg:"by no positive divisor" false
        else if Bigint.lt reach d then is ~msg:"a dividend below it" true
        else if dt = Dtype.Weak_int || Bigint.popcount d = 1 then
          is ~msg:"a weak dividend, or a power of two" false
        else if Dtype.bitsize dt <= 32 && cell "renderer" = "all" then
          is ~msg:"an integer of 32 bits" true;
        Option.iter (divides ~vmin vmax d) r
      end
      else
        equal string (cell "result")
          (match r with
          | None -> "None"
          | Some u -> Render.render ~simplify:false u))

let grid_divides =
  let rows =
    List.filter
      (fun cell -> cell "result" <> "None" && cell "vmin" = "0")
      (Golden.rows "fast_idiv_grid.golden")
  in
  let key cell = cell "dtype" ^ " " ^ cell "renderer" in
  let keys = List.sort_uniq compare (List.map key rows) in
  cases "fast_idiv is division on the grid's dividends" ~id:Fun.id keys
    (fun k ->
      List.iter
        (fun cell ->
          if key cell = k then
            let vmax = Bigint.of_string (cell "vmax")
            and d = Bigint.of_string (cell "d") in
            let x =
              var ~dtype:(dtype_named (cell "dtype")) "x" Bigint.zero vmax
            in
            let u =
              require_some
                (Decomp_op.fast_idiv (renderer_named (cell "renderer")) x d)
            in
            divides vmax d u)
        rows)

let integers =
  Dtype.[ Int8; Uint8; Int16; Uint16; Int32; Uint32; Int64; Uint64; Weak_int ]

(* [below hi] draws an integer in [0, hi], of every magnitude alike, with the
   ends and their neighbours. *)
let below hi =
  let open Gen in
  let* bits = int_range 1 (max 1 (Bigint.numbits hi)) in
  let* edge = int_range 0 7 in
  let+ lo = int64 and+ hi_bits = int64 in
  let r =
    Bigint.(
      extract
        (logor (of_int64_unsigned lo)
           (shift_left (of_int64_unsigned hi_bits) 64))
        0 bits)
  in
  match edge with
  | 0 -> Bigint.zero
  | 1 -> hi
  | 2 -> Bigint.max Bigint.zero (Bigint.pred hi)
  | _ -> Bigint.min r hi

let top dt =
  match dt with
  | Dtype.Weak_int -> Bigint.(pred (shift_left one 64))
  | _ -> snd (int_bounds dt)

let division_case =
  let open Gen in
  let* dt = of_list ~pp:Dtype.pp integers in
  let* vmax = below (top dt) in
  let vmax = Bigint.max vmax Bigint.one in
  let* d = map Bigint.succ (below Bigint.(max vmax (of_int 1000))) in
  let+ n = below vmax and+ wide = bool in
  (dt, vmax, d, n, wide)

let pp_division_case ppf (dt, vmax, d, n, wide) =
  Format.fprintf ppf "%a x in [0, %a], %a / %a%s" Dtype.pp dt Bigint.pp_print
    vmax Bigint.pp_print n Bigint.pp_print d
    (if wide then "" else ", nothing to widen to")

let fast_idiv_divides =
  prop ~count:500 "fast_idiv x d is x / d wherever it applies"
    (Gen.with_pp pp_division_case division_case) (fun (dt, vmax, d, n, wide) ->
      let x = var ~dtype:dt "x" Bigint.zero vmax in
      let r = if wide then everything else nothing in
      match Decomp_op.fast_idiv r x d with
      | None -> cover "declines" true
      | Some u ->
          cover "divides" true;
          cover "widens" (has Cast u);
          equal const (`Int (Bigint.div n d)) (at [ ("x", `Int n) ] u))

let rounds_towards_zero =
  let case =
    let open Gen in
    let* dt = of_list ~pp:Dtype.pp Dtype.sints in
    let least, most = int_bounds dt in
    let* reach = map (Bigint.max Bigint.one) (below (Bigint.neg least)) in
    let least = Bigint.neg reach and most = Bigint.min reach most in
    let* negative = bool in
    let* magnitude = below reach in
    let n =
      if negative then Bigint.neg magnitude else Bigint.min magnitude most
    in
    let* d = map Bigint.succ (below (Bigint.pred (snd (int_bounds dt)))) in
    let+ edge = int_range 0 9 in
    let d = if edge = 0 then Bigint.of_int (-1) else d in
    (dt, least, most, n, d)
  in
  let pp ppf (dt, least, most, n, d) =
    Format.fprintf ppf "%a x in [%a, %a], %a / %a" Dtype.pp dt Bigint.pp_print
      least Bigint.pp_print most Bigint.pp_print n Bigint.pp_print d
  in
  prop ~count:1000 "fast_idiv x d rounds a dividend of any sign towards zero"
    (Gen.with_pp pp case) (fun (dt, least, most, n, d) ->
      cover "the least dividend" (Bigint.equal n (fst (int_bounds dt)));
      cover "a negative dividend" (Bigint.lt n Bigint.zero);
      match Decomp_op.fast_idiv everything (var ~dtype:dt "x" least most) d with
      | None when Bigint.sign d < 0 -> cover "a divisor of -1 declined" true
      | None when Bigint.popcount d = 1 -> cover "a power of two declined" true
      | None ->
          cover "declines" true;
          equal dtype Dtype.Int64 dt
      | Some u ->
          cover "divides" true;
          greater int ~than:0 (Bigint.sign d);
          equal const (`Int (Bigint.div n d)) (at [ ("x", `Int n) ] u))

let divides_every_int8 =
  test
    "fast_idiv divides every int8 by every positive one but the powers of two"
    (fun () ->
      let x = param Int8 in
      let divide d = Decomp_op.fast_idiv everything x (Bigint.of_int d) in
      let divides d =
        let u = require_some (divide d) in
        for n = -128 to 127 do
          equal const
            ~msg:(Printf.sprintf "%d / %d" n d)
            (i (n / d))
            (at ~params:[ (0, i n) ] [] u)
        done
      in
      for d = 1 to 127 do
        if d land (d - 1) = 0 then is_none (divide d) else divides d
      done)

(* The quotient by [d] of [dt]'s integers from [-reach] to [reach], or to [reach
   - 1] where that is its greatest, is right at the ends, about 0 and about
   multiples of [d], and shifts no signed integer of 64 bits if [dt] has 32. By
   3 the multiplier is below 2^31, by 7 above; by 200 it is shifted by more than
   32. *)
let divides_at_bounds =
  let row dt reaches = List.map (fun reach -> (dt, reach)) reaches in
  let bounded =
    row Dtype.Int32
      [ 1 lsl 31; (1 lsl 31) - 1; 1 lsl 30; 1 lsl 24; 1 lsl 20; 70000; 1000 ]
    @ row Dtype.Int64 [ 1 lsl 31; 1 lsl 20 ]
  in
  let id ((dt, reach), d) = Format.asprintf "%a to %d by %d" Dtype.pp dt reach d
  and by_each case = List.map (fun d -> (case, d)) [ 3; 7; 10; 200 ] in
  cases "fast_idiv divides at the bounds of a dividend that can be negative" ~id
    (List.concat_map by_each bounded
    @ List.map (fun d -> ((Dtype.Int64, (1 lsl 32) - 1), d)) [ 3; 10; 200 ])
    (fun ((dt, reach), d) ->
      let least = -reach
      and most = if reach = 1 lsl 31 && dt = Int32 then reach - 1 else reach in
      let x = v ~dtype:dt "x" least most in
      let u =
        require_some (Decomp_op.fast_idiv everything x (Bigint.of_int d))
      in
      if dt = Int32 then
        equal int 0
          (List.length
             (List.filter (fun s -> Ops.dtype s = Dtype.Int64) (nodes Shr u)));
      let last = most / d * d in
      let about n = [ n - 1; n; n + 1 ] in
      List.concat_map about [ least; most; 0; d; -d; last; -last; reach / 2 ]
      |> List.filter (fun n -> least <= n && n <= most)
      |> List.iter (fun n ->
          equal const ~msg:(string_of_int n) (i (n / d)) (at [ ("x", i n) ] u)))

(* By a divisor of 2^31 + 1, the product of the least int32 is the next integer
   itself: the multiplier that serves the others serves it. *)
let least_int32_by_3 =
  cases "fast_idiv adds no int32 to its product by a divisor of 2^31 + 1"
    ~id:string_of_int [ 3; 715827883 ] (fun d ->
      let x = param Int32 in
      let u =
        require_some (Decomp_op.fast_idiv everything x (Bigint.of_int d))
      in
      let adds_x n = List.memq x (Ops.src n) in
      equal ~msg:"adds the dividend" bool false
        (List.exists adds_x (nodes Add u));
      let least = -(1 lsl 31) in
      List.iter
        (fun n -> equal const (i (n / d)) (at ~params:[ (0, i n) ] [] u))
        [ least; least + 1; -d; 1 - d; d - 1; d; -least - 1 ])

(* The powers of two, and the divisors for which no product fits an int64, of
   dividends that take all of its low half. *)
let declines_int64 =
  test "the divisors to 30 that fast_idiv declines for an int64 to 2^32 - 1"
    (fun () ->
      let reach = (1 lsl 32) - 1 in
      let x = v ~dtype:Int64 "x" (-reach) reach in
      let declined d =
        Option.is_none (Decomp_op.fast_idiv everything x (Bigint.of_int d))
      in
      let ds = List.filter declined (List.init 30 succ) in
      expect (String.concat " " (List.map string_of_int ds))
      @@ __POS_OF__ {|1 2 4 7 8 14 16 27 28|})

(* A golden holds the dividend and its quotient. *)
let quotient file x d =
  Golden.graph (file ^ ".golden") (fun () ->
      Ops.sink
        [ x; require_some (Decomp_op.fast_idiv everything x (Bigint.of_int d)) ])

let fast_idiv =
  let x = v "x" 0 1000 in
  group "fast_idiv"
    [
      group "renders each quotient as its golden states" [ grid ];
      grid_divides;
      fast_idiv_divides;
      rounds_towards_zero;
      divides_every_int8;
      divides_at_bounds;
      least_int32_by_3;
      declines_int64;
      group "builds each quotient its golden states"
        [
          quotient "fast_idiv_multiplies_and_shifts" x 7;
          quotient "fast_idiv_shifts_out_powers_of_two" (v "x" 0 (1 lsl 20)) 448;
          quotient "fast_idiv_widens" (v ~dtype:Int16 "x" 0 1000) 3;
          quotient "fast_idiv_folds_a_small_dividend" (v "x" 0 6) 7;
        ];
      test "fast_idiv declines a divisor that is not positive" (fun () ->
          is_none (Decomp_op.fast_idiv everything x Bigint.zero);
          is_none (Decomp_op.fast_idiv everything x (Bigint.of_int (-3))));
      test "fast_idiv declines a weak dividend that can be negative" (fun () ->
          is_none
            (Decomp_op.fast_idiv everything
               (v ~dtype:Weak_int "x" (-1) 100)
               (Bigint.of_int 7)));
      test "fast_idiv of a dividend below the divisor is zero of its type"
        (fun () ->
          let u =
            require_some (Decomp_op.fast_idiv everything x (Bigint.of_int 1001))
          in
          equal Uops.uop (Shape.const_like x (i 0)) u);
      test "fast_idiv divides by a divisor beyond every integer type" (fun () ->
          let u =
            require_some
              (Decomp_op.fast_idiv everything (v ~dtype:Int64 "x" 0 100)
                 Bigint.(shift_left one 70))
          in
          equal const (i 0) (at [ ("x", i 100) ] u));
    ]

(* threefry2x32 *)

(* [hash ~counter ~key] is the Threefry-2x32-20 hash of the counter words [(c0,
   c1)] under the key words [(k0, k1)], as the words [(r0, r1)]; the first word
   of each pair is the low half of its Uint64. *)
let hash ~counter:(c0, c1) ~key:(k0, k1) =
  let word64 lo hi =
    `Int Bigint.(logor (of_int lo) (shift_left (of_int hi) 32))
  in
  let u = Decomp_op.threefry2x32 (param Uint64) (param ~slot:1 Uint64) in
  match Interpreter.eval ~params:[ (0, word64 c0 c1); (1, word64 k0 k1) ] u with
  | `Int r -> Bigint.(to_int (extract r 0 32), to_int (extract r 32 32))
  | c -> failf "a hash is an integer, not %a" (Testable.pp const) c

let words = pair int int

(* Random123's known-answer vectors for threefry2x32_20 (kat_vectors), as
   counter, key and result words. *)
let random123 =
  [
    ((0, 0), (0, 0), (0x6b200159, 0x99ba4efe));
    ( (0xffffffff, 0xffffffff),
      (0xffffffff, 0xffffffff),
      (0x1cb996fc, 0xbb002be7) );
    ( (0x243f6a88, 0x85a308d3),
      (0x13198a2e, 0x03707344),
      (0xc4923a9c, 0x483df7a0) );
  ]

(* JAX's threefry_2x32 with the key (0, 1337) over the counters 0 to 19, the
   reference of tinygrad's test_threefry_against_reference: the counter words
   (n, n + 10) hash to the values n and n + 10. *)
let jax =
  [
    (0, (2221762175, 3544324138));
    (1, (1752107825, 1436466838));
    (2, (653745012, 2169858556));
    (3, (1967534793, 2570072943));
    (4, (1395205442, 2387150698));
    (5, (3840423848, 3678370550));
    (6, (2159346757, 2911697663));
    (7, (603508235, 403244401));
    (8, (3319473678, 2560861638));
    (9, (3363866483, 1692360114));
  ]

let hash_of_constants =
  Decomp_op.threefry2x32 (Ops.int ~dtype:Uint64 5) (Ops.int ~dtype:Uint64 10)

let threefry =
  group "threefry2x32"
    [
      group "builds the graph its golden states"
        [
          Golden.graph "threefry.golden" (fun () ->
              Ops.sink
                [ Decomp_op.threefry2x32 (param Uint64) (param ~slot:1 Uint64) ]);
        ];
      cases "Random123's known answers"
        ~id:(fun ((c0, c1), (k0, k1), _) ->
          Printf.sprintf "counter %08x %08x key %08x %08x" c0 c1 k0 k1)
        random123
        (fun (counter, key, expected) ->
          equal words expected (hash ~counter ~key));
      cases "JAX's values under the key (0, 1337)"
        ~id:(fun (n, _) -> Printf.sprintf "counter %d %d" n (n + 10))
        jax
        (fun (n, expected) ->
          equal words expected (hash ~counter:(n, n + 10) ~key:(0, 1337)));
      test "the hash of constants is a Uint64" (fun () ->
          equal dtype Dtype.Uint64 (Ops.dtype hash_of_constants));
      test "the hash of constants simplifies to a constant" (fun () ->
          let alu u = Op.Set.mem (Ops.op u) Op.Set.alu in
          equal (list Uops.uop) []
            (List.filter alu
               (Ops.toposort ~calls:Enter (Shape.simplify hash_of_constants))));
      (* Folding reads committed constants at their width, so the fold wraps
         each 32-bit word as the hash does. *)
      test "the hash of constants folds to its value" (fun () ->
          equal const
            (`Int (Bigint.of_string "6264663365535751564"))
            (Interpreter.eval (Shape.simplify hash_of_constants)));
    ]

(* Simplifying patterns *)

let wide = var ~dtype:Uint64 "w" Bigint.zero Bigint.(pred (shift_left one 64))
let two_to_63 = Ops.const ~dtype:Uint64 (`Int Bigint.(shift_left one 63))

let floordivs () =
  let p = v "p" 0 100 and n = v "n" (-100) 0 and m = v "m" (-10) 10 in
  let d = v "d" 1 7 in
  Ops.O.
    [
      p // int 3;
      n // v "q" (-7) (-1);
      m // int 3;
      m // d;
      p // d;
      m // int 8;
      m // int 1;
      m // int (-4);
      wide // two_to_63;
      wide // Ops.const (`Int Bigint.(shift_left one 63));
      wide // Ops.const (`Int Bigint.(shift_left one 64));
      v ~dtype:Weak_int "k" (-10) 10 // int 8;
      v "a" 0 3 // v "b" 0 3;
      v "c" (-3) 0 // v "e" (-3) 0;
      (Ops.maximum (v "x" (-5) 5) (int 0) + int 1) // int 3;
    ]

let floormods () =
  let p = v "p" 0 100 and n = v "n" (-100) 0 and m = v "m" (-10) 10 in
  Ops.O.
    [
      p % int 3;
      n % v "q" (-7) (-1);
      m % int 3;
      m % v "d" 1 7;
      m % int 4;
      m % int 1;
      m % int (-4);
      wide % two_to_63;
      wide % Ops.const (`Int Bigint.(shift_left one 63));
      wide % Ops.const (`Int Bigint.(shift_left one 64));
      v ~dtype:Weak_int "k" (-10) 10 % int 8;
      v "a" 0 3 % v "b" 0 3;
      v "c" (-3) 0 % v "e" (-3) 0;
    ]

let threefries () = [ Ops.alu (param Uint64) Threefry [ param ~slot:1 Uint64 ] ]

let simplifying_sets =
  [
    ("none", ops []);
    ("shr_and", ops [ Shr; And ]);
    ("shr_and_threefry", ops [ Shr; And; Threefry ]);
  ]

let simplify_with set s =
  Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:() s
    (After_sources (Decomp_op.simplifying_patterns set))

let simplifying_graphs =
  List.concat_map
    (fun (family, inputs) ->
      List.map
        (fun (name, set) ->
          rewrites
            (Printf.sprintf "simplifying_%s_%s" family name)
            ~rewrite:(simplify_with set) (inputs ()))
        simplifying_sets)
    [
      ("floordiv", floordivs); ("floormod", floormods); ("threefry", threefries);
    ]

(* A floor division or remainder of drawn operands: the dividend's type and
   range, the divisor a constant or a variable of the same type, a power of two
   one time in two, and a point in the ranges. *)
let floor_case =
  let open Gen in
  let* dt =
    of_list ~pp:Dtype.pp
      Dtype.[ Int8; Int16; Int32; Int64; Uint8; Uint32; Uint64; Weak_int ]
  in
  let lo, hi =
    match dt with
    | Weak_int -> (Bigint.of_int (-1000), Bigint.of_int 1000)
    | _ -> int_bounds dt
  in
  let point = map (fun k -> Bigint.(lo + k)) (below Bigint.(hi - lo)) in
  let* a0 = point in
  let* a1 = point in
  let power =
    map (Bigint.shift_left Bigint.one) (int_range 0 (Bigint.numbits hi - 1))
  in
  let* b =
    frequency
      [
        (1, such_that (fun b -> not (Bigint.equal b Bigint.zero)) point);
        (1, power);
      ]
  in
  let* constant = bool in
  let* floor_mod = bool in
  let* shr_and = bool in
  let+ a =
    map (fun k -> Bigint.(min a0 a1 + k)) (below Bigint.(abs (a1 - a0)))
  in
  (dt, (Bigint.min a0 a1, Bigint.max a0 a1), a, b, constant, floor_mod, shr_and)

let pp_floor_case ppf (dt, (lo, hi), a, b, constant, floor_mod, shr_and) =
  Format.fprintf ppf "%a a=%a in [%a, %a] %s %s%a%s" Dtype.pp dt Bigint.pp_print
    a Bigint.pp_print lo Bigint.pp_print hi
    (if floor_mod then "%" else "//")
    (if constant then "" else "b=")
    Bigint.pp_print b
    (if shr_and then " with Shr and And" else "")

let floor_rewrites_keep_values =
  prop ~count:800 "floor divisions and remainders keep their values"
    (Gen.with_pp pp_floor_case floor_case)
    (fun (dt, (lo, hi), a, b, constant, floor_mod, shr_and) ->
      (* the least integer divided by -1 overflows its type *)
      assume
        (not
           (Bigint.equal b Bigint.minus_one
           && Bigint.equal a (fst (int_bounds dt))));
      let x = var ~dtype:dt "a" lo hi in
      let y, vars =
        if constant then (Ops.const (`Int b), [])
        else (var ~dtype:dt "b" b b, [ ("b", `Int b) ])
      in
      let e =
        if floor_mod then Ops.mod_ x y else Ops.div ~rounding:`Floor x y
      in
      let set = if shr_and then ops [ Shr; And ] else ops [] in
      let q = Bigint.floordiv a b in
      let expected = if floor_mod then Bigint.(a - (b * q)) else q in
      let r = simplify_with set e in
      cover "a shift" (has Shr r);
      cover "a mask" (has And r);
      cover "a truncating division or remainder"
        (has Truncdiv r || has Truncmod r);
      cover "by a variable" (not constant);
      equal const (`Int expected) (at (("a", `Int a) :: vars) r))

(* A rule that reads a constant divisor reads an integer: a boolean or a float
   there is declined. The nodes are built as given, without promotion. *)
let declines_non_integers =
  let x = v "x" 0 100 in
  let shr_and = ops [ Shr; And ] in
  [
    test "a remainder by True is no mask" (fun () ->
        equal (list Uops.uop) []
          (nodes And (simplify_with shr_and (Ops.alu x Mod [ Ops.bool true ]))));
    test "a division by 2.0 is no shift" (fun () ->
        equal (list Uops.uop) []
          (nodes Shr (simplify_with shr_and (Ops.alu x Div [ Ops.float 2. ]))));
  ]

let simplifying =
  let shifted set =
    simplify_with set (Ops.alu (v "x" (-100) 100) Div [ Ops.const (i 8) ])
  in
  group "simplifying_patterns"
    ([
       group "rewrite each graph as its golden states" simplifying_graphs;
       floor_rewrites_keep_values;
       test "a target with Threefry keeps it" (fun () ->
           let t = Ops.sink (threefries ()) in
           equal Uops.uop t (simplify_with (ops [ Threefry ]) t));
     ]
    @ declines_non_integers
    @ [
        test "an equal set gives the matcher made for it" (fun () ->
            equal (same ())
              (Decomp_op.simplifying_patterns (ops [ Shr; And ]))
              (Decomp_op.simplifying_patterns (ops [ And; Shr ])));
        (* A matcher is made once for each argument: one whose argument differs
           gets its own rules, whichever was made first. *)
        test "a set gets its own rules after another's" (fun () ->
            let with_shr = shifted (ops [ Shr ]) in
            let without = shifted (ops []) in
            equal Uops.uop with_shr (shifted (ops [ Shr ]));
            equal Uops.uop without (shifted (ops []));
            not_equal Uops.uop with_shr without);
      ])

(* Late patterns *)

let late_with ?(fast_idiv = false) ?(renderer = everything) set s =
  Ops.graph_rewrite ~calls:Skip ~pass:Fixed_point ~ctx:renderer s
    (After_sources (Decomp_op.late_patterns ~fast_idiv set))

let fparam ?slot () = param ?slot Float32

let maxes () =
  [
    Ops.maximum (v "x" (-5) 5) (v "y" (-5) 5);
    Ops.maximum (fparam ()) (fparam ~slot:1 ());
    Ops.maximum (v ~dtype:Int16 "s" (-5) 5) (v "y" (-5) 5);
  ]

let logical () =
  let a = param Bool and b = param ~slot:1 Bool in
  [ Ops.bitwise_and (Ops.logical_not a) (Ops.logical_not b) ]

let muls () =
  let x = v "x" (-100) 100 and k = v ~dtype:Weak_int "k" (-100) 100 in
  Ops.O.
    [
      x * int 8;
      x * int 1;
      x * int 3;
      x * int (-8);
      k * int 16;
      v ~dtype:Uint32 "u" 0 100 * int 4;
      fparam () * float 4.;
    ]

let cdivs () =
  let u = v ~dtype:Uint32 "u" 0 1000 and p = v "p" 0 1000 in
  let m = v "m" (-1000) 1000 in
  let cdiv x d = Ops.alu x Truncdiv [ d ]
  and cmod x d = Ops.alu x Truncmod [ d ] in
  let big =
    var ~dtype:Uint32 "x" Bigint.zero Bigint.(pred (shift_left one 32))
  in
  [
    cdiv u (Ops.int 8);
    cdiv u (Ops.int 1);
    cdiv p (Ops.int 8);
    cdiv m (Ops.int 8);
    cdiv m (Ops.int 1);
    cdiv p (Ops.int 7);
    cmod p (Ops.int 7);
    cdiv m (Ops.int 7);
    cmod m (Ops.int 7);
    cmod p (v "d" 1 9);
    cdiv p (Ops.int (-3));
    cmod p (Ops.int 0);
    cmod wide (Ops.int 3);
    cdiv big (Ops.int 7);
    cmod big (Ops.int 7);
    cdiv (v ~dtype:Weak_int "k" 0 100) (Ops.int 8);
    cmod m (Ops.int 4);
    cdiv (v ~dtype:Int64 "l" 0 100)
      (Ops.const (`Int (Bigint.of_int64 Int64.max_int)));
  ]

let negations () =
  let x = v "x" (-5) 5 and y = v "y" (-5) 5 in
  let u = v ~dtype:Uint32 "u" 0 10 in
  let f = fparam () and g = fparam ~slot:1 () in
  let neg u = Ops.alu u Neg [] in
  Ops.O.
    [
      x * int (-1);
      f * float (-1.);
      x + neg y;
      neg y + x;
      f + neg g;
      u * Ops.int ~dtype:Uint32 (-1);
      u * int (-1);
    ]

let comparisons () =
  let x = v "x" (-10) 10 and y = v "y" (-10) 10 in
  let u = v ~dtype:Uint32 "u" 0 10 in
  let c3 = Ops.int ~dtype:Int32 3 and c5 = Ops.int ~dtype:Int32 5 in
  Ops.O.
    [
      Ops.logical_not (x < int 5);
      Ops.logical_not (int 5 < x);
      Ops.logical_not (u < int 5);
      x * int (-1) < y * int 3;
      x * int (-1) < int 5;
      (int 3 < x) land (x < int 5);
      (x < int 5) land (int 3 < x);
      (int 3 < x) land (x < int 6);
      (int 3 < u) land (u < int 5);
      (c3 < x) land (x < c5);
      Ops.logical_not (x <> y);
      Ops.logical_not (fparam () <> fparam ~slot:1 ());
      x <> y;
      param Uint32 <> int 7;
    ]

let extremes () =
  let x = param Int64 and y = param ~slot:1 Int64 in
  let c n = Ops.const (`Int n) in
  let lo = Bigint.of_int64 Int64.min_int
  and hi = Bigint.of_int64 Int64.max_int in
  let two_to_80 = Bigint.(shift_left one 80) in
  Ops.O.
    [
      Ops.logical_not (x < c lo);
      Ops.logical_not (c hi < x);
      x * int (-1) < c lo;
      x * int (-1) < y * c lo;
      (c hi < x) land (x < c (Bigint.succ lo));
      (c lo < x) land (x < c Bigint.(lo + of_int 2));
      (c Bigint.(hi - of_int 2) < x) land (x < c hi);
      (c (Bigint.pred two_to_80) < x) land (x < c (Bigint.succ two_to_80));
    ]

(* A selection of a value [v] and a constant [c] by their comparison: a minimum,
   [v < c ? v : c] or [c < v ? c : v], or a maximum, [v < c ? c : v] or [c < v ?
   v : c]. At a tie or a NaN each picks its second arm, so no two forms of a
   kind agree at every [v]. *)
type form = Min_vc | Min_cv | Max_vc | Max_cv

let forms = [ Min_vc; Min_cv; Max_vc; Max_cv ]

let select form v c =
  match form with
  | Min_vc -> Ops.where Ops.O.(v < c) v c
  | Min_cv -> Ops.where Ops.O.(c < v) c v
  | Max_vc -> Ops.where Ops.O.(v < c) c v
  | Max_cv -> Ops.where Ops.O.(c < v) v c

let nest_forms =
  List.concat_map (fun i -> List.map (fun o -> (i, o)) forms) forms

(* Each nest [(i, o)] of [nest_forms], [select o (select i x c) c], of a float32
   parameter [x], at [c = 0.] and then [c = 1.]. *)
let nests () =
  let x = fparam () in
  List.concat_map
    (fun c ->
      let c = Ops.float ~dtype:Float32 c in
      List.map (fun (i, o) -> select o (select i x c) c) nest_forms)
    [ 0.; 1. ]

let divisions () =
  let a = fparam () and b = fparam ~slot:1 () in
  let one_over b = Ops.alu (Ops.float ~dtype:Float32 1.) Fdiv [ b ] in
  Ops.O.
    [ Ops.reciprocal b; a * one_over b; one_over b * a; a * Ops.reciprocal b ]

let bitcasts () =
  let x = v ~dtype:Int8 "x" (-5) 5 and u = v ~dtype:Uint8 "u" 0 5 in
  let b = param Bool in
  [
    Ops.bitcast x Bool;
    Ops.bitcast u Bool;
    Ops.bitcast b Int8;
    Ops.bitcast b Uint8;
    Ops.bitcast (Ops.bitcast u Bool) Uint8;
    Ops.bitcast (Ops.int ~dtype:Uint8 2) Bool;
    Ops.bitcast x Uint8;
    Ops.bitcast (param ~slot:1 Fp8e4m3) Bool;
    Ops.bitcast (v ~dtype:Int16 "s" (-5) 5) Float16;
  ]

let late_families =
  [
    ( "max",
      maxes,
      [ ("none", []); ("cmplt", [ Op.Cmplt ]); ("max_cmplt", [ Max; Cmplt ]) ]
    );
    ("logical", logical, [ ("none", []); ("or", [ Or ]) ]);
    ("mul", muls, [ ("none", []); ("shl", [ Shl ]) ]);
    ("cdiv", cdivs, [ ("none", []); ("shr", [ Shr ]) ]);
    ( "negation",
      negations,
      [ ("none", []); ("neg", [ Neg ]); ("neg_sub", [ Neg; Sub ]) ] );
    ( "comparison",
      comparisons,
      [ ("none", []); ("cmplt", [ Cmplt ]); ("cmpne", [ Cmpne ]) ] );
    ("extremes", extremes, [ ("cmplt", [ Cmplt ]) ]);
    ("nests", nests, [ ("cmplt", [ Cmplt ]) ]);
    ("division", divisions, [ ("none", []); ("fdiv", [ Fdiv ]) ]);
    ("bitcast", bitcasts, [ ("none", []) ]);
  ]

let late_graphs =
  List.concat_map
    (fun (family, inputs, sets) ->
      List.map
        (fun (name, set) ->
          rewrites
            (Printf.sprintf "late_%s_%s" family name)
            ~rewrite:(late_with (ops set))
            (inputs ()))
        sets)
    late_families
  @ [
      rewrites "late_cdiv_shr_fast_idiv"
        ~rewrite:(late_with ~fast_idiv:true (ops [ Shr ]))
        (cdivs ());
      rewrites "late_cdiv_shr_fast_idiv_narrow"
        ~rewrite:(late_with ~fast_idiv:true ~renderer:nothing (ops [ Shr ]))
        (cdivs ());
    ]

(* A truncating division or remainder by a positive constant, of a dividend of
   any integer type and range, lowered with Shr, And and fast_idiv. *)
let trunc_case =
  let open Gen in
  let* dt = of_list ~pp:Dtype.pp integers in
  let lo, hi =
    match dt with
    | Weak_int -> (Bigint.of_int (-100_000), Bigint.of_int 100_000)
    | _ -> int_bounds dt
  in
  let point = map (fun k -> Bigint.(lo + k)) (below Bigint.(hi - lo)) in
  let* a0 = point in
  let* a1 = point in
  let top = hi in
  let lo, hi = (Bigint.min a0 a1, Bigint.max a0 a1) in
  let* power = int_range 0 (min 12 (Bigint.numbits top - 1)) in
  let* d =
    frequency
      [
        (1, constant Bigint.(shift_left one power));
        ( 3,
          map Bigint.succ
            (below (Bigint.min (Bigint.pred top) (Bigint.of_int 100_000))) );
      ]
  in
  let* remainder = bool in
  let* narrow = bool in
  let+ a = map (fun k -> Bigint.(lo + k)) (below Bigint.(hi - lo)) in
  (dt, (lo, hi), a, d, remainder, narrow)

let pp_trunc_case ppf (dt, (lo, hi), a, d, remainder, narrow) =
  Format.fprintf ppf "%a a=%a in [%a, %a] %s %a%s" Dtype.pp dt Bigint.pp_print a
    Bigint.pp_print lo Bigint.pp_print hi
    (if remainder then "cmod" else "cdiv")
    Bigint.pp_print d
    (if narrow then ", nothing to widen to" else "")

let truncations_keep_values =
  prop ~count:500 "truncating divisions and remainders keep their values"
    (Gen.with_pp pp_trunc_case trunc_case)
    (fun (dt, (lo, hi), a, d, remainder, narrow) ->
      let x = var ~dtype:dt "a" lo hi in
      let e =
        Ops.alu x
          (if remainder then Truncmod else Truncdiv)
          [ Ops.const (`Int d) ]
      in
      let renderer = if narrow then nothing else everything in
      let r = late_with ~fast_idiv:true ~renderer (ops [ Shr; And ]) e in
      cover "a shift alone" (has Shr r && not (has Mul r));
      cover "low bits" (has And r && not (has Where r));
      cover "low bits of a dividend that can be negative"
        (has And r && has Where r);
      cover "a product and a shift" (has Shr r && has Mul r);
      cover "widened" (has Cast r);
      cover "kept" (has Truncdiv r || has Truncmod r);
      equal const
        (`Int (if remainder then Bigint.rem a d else Bigint.div a d))
        (at [ ("a", `Int a) ] r))

(* The remainder by each power of two of every int8, and of those that are not
   negative: the low bits, which no product, shift or division computes. That of
   dividends below the power is the dividend. *)
let remainders_of_every_int8 =
  test "a remainder by a power of two is low bits, at every int8" (fun () ->
      let lower = late_with ~fast_idiv:true (ops [ Shr; And; Neg; Sub ]) in
      let law least most d =
        let x = v ~dtype:Int8 "x" least most in
        let r = lower (Ops.alu x Truncmod [ Ops.int d ]) in
        if most < d then equal Uops.uop x r;
        List.iter
          (fun op -> equal ~msg:(Op.name op) bool false (has op r))
          Op.[ Mul; Shr; Truncdiv; Truncmod ];
        for n = least to most do
          equal const
            ~msg:(Printf.sprintf "%d rem %d" n d)
            (i (n mod d))
            (at [ ("x", i n) ] r)
        done
      in
      List.iter
        (fun d ->
          law (-128) 127 d;
          law 0 127 d;
          law (1 - d) (d - 1) d)
        [ 2; 4; 8; 16; 32; 64 ])

(* The sign of a divisor changes no remainder and only the sign of a quotient.
   The least int8 has no magnitude in its type, and divides as it is. *)
let divisions_by_negatives =
  test "a division by a negative int8 is by its magnitude" (fun () ->
      let lower = late_with ~fast_idiv:true (ops [ Shr; And; Neg ]) in
      let x = v ~dtype:Int8 "x" (-128) 127 in
      let by o d = Ops.alu x o [ Ops.int d ] in
      for d = 1 to 127 do
        equal Uops.uop (lower (by Truncmod d)) (lower (by Truncmod (-d)));
        equal Uops.uop
          (lower (Ops.O.( ~- ) (by Truncdiv d)))
          (lower (by Truncdiv (-d)))
      done;
      keeps lower (by Truncmod (-128));
      keeps lower (by Truncdiv (-128)))

let least_by_minus_one =
  test "the least int8 divided by -1 wraps to itself" (fun () ->
      let lower = late_with ~fast_idiv:true (ops [ Shr; And; Neg ]) in
      let x = v ~dtype:Int8 "x" (-128) 127 in
      let q = lower (Ops.alu x Truncdiv [ Ops.int (-1) ]) in
      equal Dtypes.const
        (`Int (Bigint.of_int (-128)))
        (at [ ("x", `Int (Bigint.of_int (-128))) ] q))

(* The integer expressions the other late rules rewrite, over x, y and z of [dt]
   in [lo, hi]. *)
let late_expressions dt (lo, hi) =
  let var name = var ~dtype:dt name lo hi in
  let x = var "x" and y = var "y" and z = var "z" in
  let neg u = Ops.alu u Neg [] in
  Ops.O.
    [
      ("max x y", Ops.maximum x y);
      ("not (x < 7)", Ops.logical_not (x < int 7));
      ("not (7 < x)", Ops.logical_not (int 7 < x));
      ("x * -1 < y * 3", x * int (-1) < y * int 3);
      ("x * -1 < 7", x * int (-1) < int 7);
      ("6 < x and x < 8", (int 6 < x) land (x < int 8));
      ("not (x <> y)", Ops.logical_not (x <> y));
      ("x <> y", x <> y);
      ("x * y + z", (x * y) + z);
      ("x << 3 + z", Ops.alu x Shl [ Ops.int ~dtype:dt 3 ] + z);
      ("x * 8", x * int 8);
      ("x + neg y", x + neg y);
      ("x * -1", x * int (-1));
    ]

let every_late_op = ops [ Cmplt; Or; Shl; Shr; Neg; Sub; Cmpne; Fdiv ]
let expression_names = List.map fst (late_expressions Int32 Bigint.(zero, one))

(* An expression of a committed integer type, its variables' range drawn within
   the type's, its bounds included, and their values in that range. *)
let late_case =
  let open Gen in
  let* dt =
    of_list ~pp:Dtype.pp
      Dtype.[ Int8; Int16; Int32; Int64; Uint8; Uint16; Uint32; Uint64 ]
  in
  let lo, hi = int_bounds dt in
  let point lo hi = map (fun k -> Bigint.(lo + k)) (below Bigint.(hi - lo)) in
  let* a = point lo hi in
  let* b = point lo hi in
  let lo, hi = (Bigint.min a b, Bigint.max a b) in
  let+ name = of_list ~pp:Format.pp_print_string expression_names
  and+ x = point lo hi
  and+ y = point lo hi
  and+ z = point lo hi in
  (dt, (lo, hi), name, (x, y, z))

let pp_late_case ppf (dt, (lo, hi), name, (x, y, z)) =
  Format.fprintf ppf "%s over %a in [%a, %a] at x=%a y=%a z=%a" name Dtype.pp dt
    Bigint.pp_print lo Bigint.pp_print hi Bigint.pp_print x Bigint.pp_print y
    Bigint.pp_print z

let late_rules_keep_values =
  prop ~count:300 "the late rules keep the values of integer expressions"
    (Gen.with_pp pp_late_case late_case) (fun (dt, range, name, (x, y, z)) ->
      let e = List.assoc name (late_expressions dt range) in
      let vars = [ ("x", `Int x); ("y", `Int y); ("z", `Int z) ] in
      let r = late_with every_late_op e in
      cover "rewritten" (not (Ops.equal r e));
      cover "unsigned" (Dtype.is_unsigned dt);
      cover "at a bound of the type"
        (List.exists
           (fun b ->
             Bigint.equal b (fst (int_bounds dt))
             || Bigint.equal b (snd (int_bounds dt)))
           [ x; y; z ]);
      equal const (at vars e) (at vars r))

(* A negated comparison of an unsigned integer with a constant becomes a
   comparison with the constant's neighbour, except at the type's bounds, where
   the neighbour wraps: not (u < 0) holds for every u. *)
let unsigned_negations_keep_values =
  test "a negated uint8 comparison keeps its value at every uint8" (fun () ->
      let u = v ~dtype:Uint8 "u" 0 255 in
      let c n = Ops.int ~dtype:Uint8 n in
      List.iter
        (fun e ->
          let r = late_with (ops [ Cmplt ]) e in
          List.iter
            (fun n ->
              let vars = [ ("u", i n) ] in
              equal const (at vars e) (at vars r))
            (List.init 256 Fun.id))
        Ops.O.
          [
            Ops.logical_not (u < c 0);
            Ops.logical_not (u < c 5);
            Ops.logical_not (c 255 < u);
            Ops.logical_not (c 5 < u);
          ])

(* A negated signed integer compared with a constant keeps its negation where it
   wraps: at int8, -(-128) is -128, which is less than 3. *)
let signed_negations_keep_values =
  test
    "a negated int8 comparison keeps its value at every int8, where the \
     negation wraps too" (fun () ->
      let x = v ~dtype:Int8 "x" (-128) 127 in
      let e = Ops.O.(x * int (-1) < int 3) in
      let r = late_with (ops [ Cmplt ]) e in
      List.iter
        (fun n ->
          let vars = [ ("x", i n) ] in
          equal const (at vars e) (at vars r))
        (List.init 256 (fun k -> k - 128)))

(* What a nest is against: a float32 constant, a float32 parameter, an int32
   constant or an int32 parameter. *)
type against = Float_c of float | Float_p | Int_c of int | Int_p

(* A nest of two extremes against one value computes as the nest at every pair
   of [v] and [c] drawn from the zeros of both signs, a NaN, the infinities and
   values around them, or small integers, and a nest of two minima or two maxima
   is one selection. *)
let nests_keep_values =
  let floats =
    List.map
      (fun x -> `Float x)
      [
        -0.; 0.; Float.nan; 1.; -1.; 2.; 0.5; Float.infinity; Float.neg_infinity;
      ]
  and ints = List.map i [ -2; -1; 0; 1; 2 ] in
  let kind = function Min_vc | Min_cv -> `Min | Max_vc | Max_cv -> `Max in
  let selections u =
    List.length
      (List.filter (fun n -> Ops.op n = Where) (Ops.toposort ~calls:Enter u))
  in
  let n = function
    | Min_vc -> "min v c"
    | Min_cv -> "min c v"
    | Max_vc -> "max v c"
    | Max_cv -> "max c v"
  in
  let against_name = function
    | Float_c c -> Printf.sprintf "float32 %g" c
    | Float_p -> "a float32 parameter"
    | Int_c c -> Printf.sprintf "int32 %d" c
    | Int_p -> "an int32 parameter"
  in
  let all =
    List.concat_map
      (fun a -> List.map (fun io -> (a, io)) nest_forms)
      [
        Float_c 0.;
        Float_c (-0.);
        Float_c 1.;
        Float_c Float.nan;
        Float_p;
        Int_c 0;
        Int_p;
      ]
  in
  cases "a nest of extremes against one value keeps its values"
    ~id:(fun (a, (i, o)) ->
      Printf.sprintf "%s of %s against %s" (n o) (n i) (against_name a))
    all
    (fun (a, (i, o)) ->
      let dt, values =
        match a with
        | Float_c _ | Float_p -> (Dtype.Float32, floats)
        | Int_c _ | Int_p -> (Dtype.Int32, ints)
      in
      let x = param dt in
      let c, cs =
        match a with
        | Float_c c -> (Ops.float ~dtype:Float32 c, [ None ])
        | Int_c c -> (Ops.int ~dtype:Int32 c, [ None ])
        | Float_p | Int_p -> (param ~slot:1 dt, List.map Option.some values)
      in
      let e = select o (select i x c) c in
      let r = late_with (ops [ Cmplt ]) e in
      if kind i = kind o then equal ~msg:"selections" int 1 (selections r);
      List.iter
        (fun cv ->
          List.iter
            (fun v ->
              let params =
                (0, v) :: (match cv with Some c -> [ (1, c) ] | None -> [])
              in
              let msg =
                Format.asprintf "at %a%s" Dtype.pp_const v
                  (match cv with
                  | Some c -> Format.asprintf ", c %a" Dtype.pp_const c
                  | None -> "")
              in
              equal ~msg const (at ~params [] e) (at ~params [] r))
            values)
        cs)

(* Nests of extremes of a 16-bit float computed as rune computes them, each
   widened to float32, selected there and narrowed back, against a constant: the
   outer one selects the 16-bit values by the comparison of their widenings.
   Each computes as the nest at every 16-bit [v] of zeros of both signs, a NaN,
   the infinities and values around them. Where every value the narrowing sees
   is a 16-bit value, a widening, a constant the format holds or a selection of
   such values at any depth, a nest of two minima or two maxima is one
   selection, as LLVM sees through the casts. Where the narrowing rounds, from a
   float32 sum, a constant the format does not hold or the other 16-bit format,
   the nest is kept: the rewrite would give -0. for the narrowed sum [v - 1e-10]
   at [v = 0]. *)
type narrowed = Plain | Deep | Sum | Unheld | Across

let narrow_nests_keep_values =
  let f = Dtype.Float32 in
  let wide u = Ops.cast u f in
  let outer form m c16 c32 =
    let w = wide m in
    match form with
    | Min_vc -> Ops.where Ops.O.(w < c32) m c16
    | Min_cv -> Ops.where Ops.O.(c32 < w) c16 m
    | Max_vc -> Ops.where Ops.O.(w < c32) c16 m
    | Max_cv -> Ops.where Ops.O.(c32 < w) m c16
  in
  let kind = function Min_vc | Min_cv -> `Min | Max_vc | Max_cv -> `Max in
  let name = function
    | Min_vc -> "min v c"
    | Min_cv -> "min c v"
    | Max_vc -> "max v c"
    | Max_cv -> "max c v"
  in
  let narrowed_name = function
    | Plain -> "a widening"
    | Deep -> "selections of widenings"
    | Sum -> "a float32 sum"
    | Unheld -> "a constant it does not hold"
    | Across -> "the other format"
  in
  let selections u =
    List.length
      (List.filter (fun n -> Ops.op n = Where) (Ops.toposort ~calls:Enter u))
  in
  let values =
    List.map
      (fun x -> `Float x)
      [
        -0.; 0.; Float.nan; 1.; -1.; 2.; 0.5; Float.infinity; Float.neg_infinity;
      ]
  in
  let constants = function
    | Unheld -> [ 0.1 ]
    | _ -> [ 0.; -0.; 1.; Float.nan ]
  in
  let all =
    List.concat_map
      (fun h ->
        List.concat_map
          (fun n ->
            List.concat_map
              (fun c -> List.map (fun io -> (h, n, c, io)) nest_forms)
              (constants n))
          [ Plain; Deep; Sum; Unheld; Across ])
      [ Dtype.Float16; Dtype.Bfloat16 ]
  in
  cases "a nest of 16-bit extremes through float32 keeps its values"
    ~id:(fun (h, n, c, (i, o)) ->
      Format.asprintf "%a, %s of %s of %s against %g" Dtype.pp h (name o)
        (name i) (narrowed_name n) c)
    all
    (fun (h, n, c, (i, o)) ->
      let other =
        if Dtype.equal h Dtype.Float16 then Dtype.Bfloat16 else Dtype.Float16
      in
      let x = param (match n with Across -> other | _ -> h) in
      let c16 = Ops.float ~dtype:h c and c32 = Ops.float ~dtype:f c in
      let v =
        match n with
        | Plain | Unheld | Across -> wide x
        | Deep ->
            let w = wide x in
            Ops.where
              Ops.O.(w < Ops.float ~dtype:f 1.)
              (Ops.where
                 Ops.O.(w < Ops.float ~dtype:f (-1.))
                 w
                 (wide (Ops.neg x)))
              w
        | Sum -> Ops.O.(wide x + Ops.float ~dtype:f (-1e-10))
      in
      let m = Ops.cast (select i v c32) h in
      let e = outer o m c16 c32 in
      let r = late_with (ops [ Cmplt ]) e in
      (match n with
      | Plain | Deep ->
          if kind i = kind o then
            equal ~msg:"selections" int (1 + selections v) (selections r)
      | Sum | Unheld | Across ->
          equal ~msg:"selections" int (selections e) (selections r));
      List.iter
        (fun v ->
          let msg = Format.asprintf "at %a" Dtype.pp_const v in
          equal ~msg const
            (at ~params:[ (0, v) ] [] e)
            (at ~params:[ (0, v) ] [] r))
        values)

(* The divisions of the old tolk's run of constant integer division, lowered as
   code generation lowers them: the simplifying patterns, then the late ones
   with fast_idiv, for a target with Shr and And. *)
let lowered_divisions =
  let divisors = [ 2; 3; 4; 6; 7; 8; 19; 65537; 2147483647 ] in
  let lower e =
    late_with ~fast_idiv:true
      (ops [ Shr; And ])
      (simplify_with (ops [ Shr; And ]) e)
  in
  cases
    "lowered divisions compute truncating and floor quotients and remainders"
    ~id:(fun (dt, _) -> Format.asprintf "%a" Dtype.pp dt)
    [
      ( Dtype.Uint32,
        [
          0;
          1;
          2;
          3;
          6;
          7;
          18;
          19;
          20;
          65536;
          65537;
          2147483647;
          2147483648;
          4294967294;
          4294967295;
        ] );
      ( Dtype.Int32,
        [ -2147483648; -65537; -20; -19; -7; -1; 0; 1; 7; 2147483647 ] );
    ]
    (fun (dt, values) ->
      let lo, hi = int_bounds dt in
      let x = var ~dtype:dt "x" lo hi in
      List.iter
        (fun divisor ->
          let d = Ops.int divisor in
          List.iter
            (fun n ->
              let a = Bigint.of_int n and b = Bigint.of_int divisor in
              let check name e expected =
                equal
                  ~msg:(Printf.sprintf "%d %s %d" n name divisor)
                  const (`Int expected)
                  (at [ ("x", `Int a) ] (lower e))
              in
              let q = Bigint.floordiv a b in
              check "cdiv" (Ops.alu x Truncdiv [ d ]) (Bigint.div a b);
              check "cmod" (Ops.alu x Truncmod [ d ]) (Bigint.rem a b);
              check "//" (Ops.div ~rounding:`Floor x d) q;
              check "%" (Ops.mod_ x d) Bigint.(a - (b * q)))
            values)
        divisors)

(* A weak constant on a committed integer is read at its width: [x * 2^k] shifts
   [x] by [k] only where [2^k] is that power of two at the width, which is below
   it, and keeps the value wrapping gives. *)
let powers_at_width =
  test "a product by a power of two shifts by less than its width" (fun () ->
      let shift_counts u =
        List.filter_map
          (fun n ->
            if Ops.op n <> Shl then None
            else
              match Ops.vmax (Ops.nth n 1) with
              | `Int k -> Some (Bigint.to_int k)
              | _ -> None)
          (Ops.toposort ~calls:Enter u)
      in
      List.iter
        (fun dtype ->
          let bits = Dtype.bitsize dtype in
          let x = v ~dtype "x" 0 7 in
          List.iter
            (fun k ->
              let c = Ops.const (`Int Bigint.(shift_left one k)) in
              let e = Ops.alu x Mul [ c ] in
              let r = late_with (ops [ Shl ]) e in
              let msg = Format.asprintf "%a times 2^%d" Dtype.pp dtype k in
              List.iter (fun n -> less ~msg int ~than:bits n) (shift_counts r);
              List.iter
                (fun n ->
                  let vars = [ ("x", i n) ] in
                  equal ~msg const (at vars e) (at vars r))
                [ 0; 1; 7 ])
            [ 1; bits - 1; bits; bits + 3 ])
        Dtype.[ Int8; Int16; Int32; Int64; Uint8; Uint16; Uint32; Uint64 ])

(* A quotient or remainder reads a weak divisor in its operand's type, as
   compiled code commits it: on int8, 2^7 is -128, so 1 // 128 is -1 and 1 % 128
   is -127, and no shift or mask computes them. The lowering keeps the values at
   every power. *)
let quotients_at_width =
  test "a quotient by a power of two reads it in its operand's type" (fun () ->
      let shr_and = ops [ Shr; And ] in
      List.iter
        (fun dtype ->
          let bits = Dtype.bitsize dtype in
          let lo, hi =
            match (Dtype.min dtype, Dtype.max dtype) with
            | `Int lo, `Int hi -> (lo, hi)
            | _ -> failwith "an integer type has integer bounds"
          in
          let x = var ~dtype "x" lo hi in
          List.iter
            (fun k ->
              let c = Ops.const (`Int Bigint.(shift_left one k)) in
              let msg = Format.asprintf "%a by 2^%d" Dtype.pp dtype k in
              let points =
                List.filter
                  (fun n -> Bigint.(geq n lo))
                  [ lo; Bigint.minus_one; Bigint.zero; Bigint.one; hi ]
              in
              let power = Dtype.is_unsigned dtype || k < bits - 1 in
              List.iter
                (fun e ->
                  let r = late_with shr_and (simplify_with shr_and e) in
                  if not power then equal ~msg (list Uops.uop) [] (nodes Shr r);
                  List.iter
                    (fun n ->
                      let vars = [ ("x", `Int n) ] in
                      equal ~msg const (at vars e) (at vars r))
                    points)
                [
                  Ops.alu x Div [ c ];
                  Ops.alu x Mod [ c ];
                  Ops.alu x Truncdiv [ c ];
                ])
            [ 1; bits - 2; bits - 1 ])
        Dtype.[ Int8; Int16; Int32; Int64; Uint8; Uint16; Uint32; Uint64 ])

(* A weak divisor past its operand's width is read in the operand's type, as
   compiled code commits it: on int8, 128 is -128, 200 is -56 and -129 is 127,
   and on uint8 259 is 3 and -3 is 253. Each lowering, the fast division
   included, keeps the values over the whole range and over the non-negative
   half, where the operands' signs seem to agree and the fast division
   applies. *)
let divisors_past_width =
  test "a quotient by a weak divisor past its width reads it in its type"
    (fun () ->
      let shr_and = ops [ Shr; And ] in
      let lower e =
        late_with ~fast_idiv:true shr_and (simplify_with shr_and e)
      in
      let power k = Bigint.shift_left Bigint.one k in
      List.iter
        (fun dtype ->
          let bits = Dtype.bitsize dtype in
          let lo, hi = int_bounds dtype in
          let half = power (bits - 1) and wide = power bits in
          let twice = power (bits + 1) in
          let divisors =
            if Dtype.is_unsigned dtype then
              Bigint.
                [
                  wide + of_int 3;
                  wide + of_int 7;
                  twice - of_int 5;
                  of_int (-3);
                ]
            else
              Bigint.
                [
                  half;
                  half + of_int 3;
                  wide - of_int 3;
                  wide + of_int 7;
                  pred lo;
                ]
          in
          let points x_lo =
            List.filter
              (fun n -> Bigint.(geq n x_lo && leq n hi))
              Bigint.
                [
                  lo;
                  succ lo;
                  minus_one;
                  zero;
                  one;
                  of_int 7;
                  of_int 100;
                  pred hi;
                  hi;
                ]
          in
          List.iter
            (fun (x_lo, range) ->
              let x = var ~dtype "x" x_lo hi in
              List.iter
                (fun d ->
                  let c = Ops.const (`Int d) in
                  List.iter
                    (fun (name, e) ->
                      let r = lower e in
                      List.iter
                        (fun n ->
                          let msg =
                            Format.asprintf "%a %s: %s %s %s" Dtype.pp dtype
                              range (Bigint.to_string n) name
                              (Bigint.to_string d)
                          in
                          let vars = [ ("x", `Int n) ] in
                          equal ~msg const (at vars e) (at vars r))
                        (points x_lo))
                    [
                      ("//", Ops.alu x Div [ c ]);
                      ("%", Ops.alu x Mod [ c ]);
                      ("cdiv", Ops.alu x Truncdiv [ c ]);
                      ("cmod", Ops.alu x Truncmod [ c ]);
                    ])
                divisors)
            [ (lo, "whole"); (Bigint.zero, "non-negative") ])
        Dtype.[ Int8; Int16; Int32; Int64; Uint8; Uint16; Uint32; Uint64 ])

(* Rewritten by the late patterns, a byte through a boolean and back is 1 where
   it is not zero, and its negation 0, with no bitcast left. The interpreter
   reads a bitcast the same way, so only the bitcasts' absence shows that the
   rules apply. *)
let bytes_through_booleans =
  cases "a byte through a boolean and back is whether it is not zero"
    ~id:(Format.asprintf "%a" Dtype.pp)
    Dtype.[ Int8; Uint8 ]
    (fun dt ->
      let lo = Dtype.Value.to_z (Dtype.min dt)
      and hi = Dtype.Value.to_z (Dtype.max dt) in
      let b = Ops.bitcast (var ~dtype:dt "x" lo hi) Bool in
      let back = Ops.bitcast b dt
      and negated = Ops.bitcast (Ops.logical_not b) dt in
      let r = late_with (ops []) (Ops.sink [ back; negated ]) in
      equal (list Uops.uop) [] (nodes Bitcast r);
      for n = Bigint.to_int lo to Bigint.to_int hi do
        let vars = [ ("x", i n) ] and msg = string_of_int n in
        let nonzero = if n = 0 then 0 else 1 in
        equal ~msg const (i nonzero) (at vars (Ops.nth r 0));
        equal ~msg const (i (1 - nonzero)) (at vars (Ops.nth r 1))
      done)

let late =
  let x = v "x" 0 100 in
  let divided fast_idiv =
    late_with ~fast_idiv (ops [ Shr ])
      (Ops.alu (v "x" 0 100) Truncdiv [ Ops.const (i 7) ])
  in
  group "late_patterns"
    [
      group "rewrite each graph as its golden states" late_graphs;
      truncations_keep_values;
      remainders_of_every_int8;
      divisions_by_negatives;
      least_by_minus_one;
      late_rules_keep_values;
      unsigned_negations_keep_values;
      signed_negations_keep_values;
      nests_keep_values;
      narrow_nests_keep_values;
      lowered_divisions;
      powers_at_width;
      quotients_at_width;
      divisors_past_width;
      bytes_through_booleans;
      (* The rules that read a constant factor, divisor or bound read an
         integer: a boolean, a float or [`Invalid] there is declined. *)
      test "a product by 2.0 is no shift" (fun () ->
          keeps (late_with (ops [ Shl ])) (Ops.alu x Mul [ Ops.float 2. ]));
      test "a float divided by a power of two keeps the lanes of its divisor"
        (fun () ->
          let x = Ops.cast x Float32 in
          let four n = Ops.float ~dtype:Float32 n in
          let lanes u = Shape.expand u [ Int 4 ] in
          equal Uops.uop
            (lanes (Ops.alu x Mul [ four 0.25 ]))
            (late_with ~fast_idiv:true (ops [ Fdiv ])
               (Ops.alu x Fdiv [ lanes (four 4.) ])));
      test "a truncating division by 2.0 is no shift" (fun () ->
          keeps (late_with (ops [ Shr ])) (Ops.alu x Truncdiv [ Ops.float 2. ]));
      cases "fast_idiv's rule declines a divisor that is no integer" ~id:fst
        [
          ("True", Ops.bool true);
          ("7.0", Ops.float 7.);
          ("Invalid", Ops.invalid);
        ]
        (fun (_, d) ->
          keeps
            (late_with ~fast_idiv:true (ops [ Shr ]))
            (Ops.alu x Truncdiv [ d ]));
      test "the one-integer-between rule declines Invalid" (fun () ->
          keeps
            (late_with (ops [ Cmplt ]))
            Ops.O.(Ops.alu Ops.invalid Cmplt [ x ] land (x < int 5)));
      test "equal arguments give the matcher made for them" (fun () ->
          equal (same ())
            (Decomp_op.late_patterns ~fast_idiv:true (ops [ Shr; Cmplt ]))
            (Decomp_op.late_patterns ~fast_idiv:true (ops [ Cmplt; Shr ])));
      test "the flag gets its own rules after the other's" (fun () ->
          let kept = divided false and fast = divided true in
          equal Uops.uop kept (divided false);
          equal Uops.uop fast (divided true);
          not_equal Uops.uop fast kept);
    ]

(* uncompiled_patterns *)

(* A scalar beside four lanes of one constant, which each rule reads as the
   constant: the result has the four lanes. *)
let beside_lanes =
  let lanes u = Shape.expand u [ Int 4 ] in
  let x = v "x" (-50) 50 and b = v ~dtype:Int8 "b" (-100) 100 in
  let int dtype n = Ops.int ~dtype n in
  [
    ( "the complement of a selection of constants",
      Ops.alu
        (Ops.where (Ops.lt x (int Int32 5)) (int Int32 3) (int Int32 6))
        Xor
        [ lanes (int Int32 (-1)) ] );
    ( "a narrowed shift of wider lanes",
      Ops.cast (Ops.alu (Ops.cast b Int16) Shl [ lanes (int Int16 3) ]) Int8 );
  ]

let keeps_its_lanes (_, u) =
  match Ops.Pattern_matcher.rewrite Decomp_op.uncompiled_patterns () u with
  | None -> fail "no rule rewrites it"
  | Some r -> equal int (Shape.max_numel u) (Shape.max_numel r)

let uncompiled =
  group "uncompiled_patterns"
    [
      cases "a result keeps the lanes of what it rewrites" ~id:fst beside_lanes
        keeps_its_lanes;
      test "the lane of a vector of one is the operation of the scalars"
        (fun () ->
          let x = v "x" (-50) 50 and y = v "y" (-50) 50 in
          let sum = Ops.alu (Shape.stack [ x ]) Add [ Shape.stack [ y ] ] in
          let lane = Ops.index sum [ Ops.int 0 ] in
          equal (option Uops.uop)
            (Some (Ops.alu x Add [ y ]))
            (Ops.Pattern_matcher.rewrite Decomp_op.uncompiled_patterns () lane));
    ]

let () =
  exit
    (run "Tolk.Decomp_op"
       [ fast_idiv; threefry; simplifying; late; uncompiled ])
