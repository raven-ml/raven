(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module Return = Fehu.Return

(* The oracles are return.mli's formulas, run on one lane's rows at a time
   from the last row back, in OCaml floats; like the functions, they never
   evaluate a term they weigh 0. Rows are OCaml arrays in C order, so that
   Law.ignores compares them as values. *)

(* Rows *)

type rows = {
  gamma : float;
  lambda : float;
  rho_max : float option;
  c_max : float option;
  shape : int array;  (** [T], [T; N] or [T; N1; N2]. *)
  reward : float array;
  discount : float array;
  last : bool array;
  next_value : float array;
  value : float array;
  log_ratio : float array;
}

let length r = r.shape.(0)
let lanes r = Array.length r.reward / length r

(* Lane [i]'s rows, [T]. *)
let lane r i =
  let column a = Array.init (length r) (fun t -> a.((t * lanes r) + i)) in
  {
    r with
    shape = [| length r |];
    reward = column r.reward;
    discount = column r.discount;
    last = column r.last;
    next_value = column r.next_value;
    value = column r.value;
    log_ratio = column r.log_ratio;
  }

let each_lane r = List.init (lanes r) (lane r)

(* [oracle] run on each lane alone, its results laid out as [r]'s rows. *)
let per_lane oracle r =
  let n = lanes r in
  let out = Array.make (Array.length r.reward) 0. in
  List.iteri
    (fun i l -> Array.iteri (fun t x -> out.((t * n) + i) <- x) (oracle l))
    (each_lane r);
  out

let pp_float = Testable.pp float_exact
let float_string = Testable.to_string float_exact

let pp_floats ppf a =
  Format.pp_print_list
    ~pp_sep:(fun ppf () -> Format.fprintf ppf "; ")
    pp_float ppf (Array.to_list a)

let pp_rows ppf r =
  let bound = function None -> "default" | Some b -> float_string b in
  let n = lanes r in
  Format.fprintf ppf
    "@[<v>gamma %s, lambda %s, rho_max %s, c_max %s, shape [%s]"
    (float_string r.gamma) (float_string r.lambda) (bound r.rho_max)
    (bound r.c_max)
    (String.concat "; " (Array.to_list (Array.map string_of_int r.shape)));
  Format.fprintf ppf "@,%3s %4s %21s %21s %5s %21s %21s %21s" "t" "lane"
    "reward" "discount" "last" "next_value" "value" "log_ratio";
  Array.iteri
    (fun i _ ->
      let f a = float_string a.(i) in
      Format.fprintf ppf "@,%3d %4d %21s %21s %5b %21s %21s %21s" (i / n)
        (i mod n) (f r.reward) (f r.discount) r.last.(i) (f r.next_value)
        (f r.value) (f r.log_ratio))
    r.reward;
  Format.fprintf ppf "@]"

(* Rows as values: a NaN equals itself. *)
let rows_w = Testable.make ~pp:pp_rows ~equal:(fun a b -> compare a b = 0)

(* A row ends its segment where last holds, where its discount is 0, or at
   T − 1. *)

let terminal l t = l.discount.(t) = 0.
let ends l t = l.last.(t) || terminal l t || t = length l - 1
let rec segment_end l t = if ends l t then t else segment_end l (t + 1)
let some_row l p = List.exists p (List.init (length l) Fun.id)
let some_lane r p = List.exists p (each_lane r)

(* Generators *)

let floats values = Gen.of_list ~pp:pp_float values

(* γ and λ: either end of [0, 1], or a value between. *)
let unit_interval =
  Gen.frequency [ (1, floats [ 0.; 1. ]); (2, Gen.float_range 0. 1.) ]

(* Mostly 1, often 0, otherwise any value in [0, 1] or outside it, as rows
   rebuilt from other data may hold. *)
let any_discount =
  Gen.frequency
    [
      (3, floats [ 1. ]);
      (1, floats [ 0. ]);
      (1, Gen.float_range 0. 1.);
      (1, Gen.float_range (-0.5) 1.5);
    ]

(* A discount of 0 is a kink, where a segment ends: 0, 1, or a value inside
   (0, 1) away from its ends. *)
let smooth_discount =
  Gen.frequency
    [ (1, floats [ 0. ]); (1, floats [ 1. ]); (2, Gen.float_range 0.05 0.95) ]

let one_lane t = Gen.map (fun t -> [| t |]) t

let any_layout =
  let open Gen in
  let t = int_range 1 12 in
  frequency
    [
      (2, one_lane t);
      (1, map (fun (t, n) -> [| t; n |]) (pair t (int_range 1 3)));
      ( 1,
        map
          (fun (t, (n1, n2)) -> [| t; n1; n2 |])
          (pair t (pair (int_range 1 2) (int_range 1 2))) );
    ]

let default_bounds = Gen.constant (None, None)

let rows ?(discount = any_discount) ?(log_ratio = Gen.float_range (-1.) 1.)
    ?(bounds = default_bounds) layout =
  Gen.with_pp pp_rows
  @@
  let open Gen in
  let* shape = layout in
  let size = Array.fold_left ( * ) 1 shape in
  let column g = array ~size:(int_range size size) g in
  let+ gamma = unit_interval
  and+ lambda = unit_interval
  and+ rho_max, c_max = bounds
  and+ reward = column (float_range (-2.) 2.)
  and+ discount = column discount
  and+ last = column (map (fun k -> k = 0) (int_range 0 5))
  and+ next_value = column (float_range (-2.) 2.)
  and+ value = column (float_range (-2.) 2.)
  and+ log_ratio = column log_ratio in
  {
    gamma;
    lambda;
    rho_max;
    c_max;
    shape;
    reward;
    discount;
    last;
    next_value;
    value;
    log_ratio;
  }

(* The oracles, on one lane *)

(* [w · x ()], with [x] not evaluated where [w] is 0. *)
let weigh w x = if w = 0. then 0. else w *. x ()

let gamma_t l t = l.gamma *. l.discount.(t)

(* G_t = r_t + γ_t((1 − λ_t)v'_t + λ_t G_{t+1}), with λ_t = 0 where the
   row ends its segment. *)
let naive_lambda l =
  let g = Array.make (length l) 0. in
  for t = length l - 1 downto 0 do
    let lambda_t = if ends l t then 0. else l.lambda in
    g.(t) <-
      l.reward.(t)
      +. weigh (gamma_t l t) (fun () ->
          weigh (1. -. lambda_t) (fun () -> l.next_value.(t))
          +. weigh lambda_t (fun () -> g.(t + 1)))
  done;
  g

(* δ_t = ρ_t(r_t + γ_t v'_t − v_t), A_t = δ_t + γ_t c_t A_{t+1} within the
   segment, the targets v_t + A_t, and the advantages
   ρ_t(r_t + γ_t u_t − v_t), u_t the following row's target or v'_t where
   the row ends its segment. *)
let naive_vtrace l =
  let bound = Option.value ~default:1. in
  let rho t = Float.min (bound l.rho_max) (exp l.log_ratio.(t)) in
  let c t = Float.min (bound l.c_max) (exp l.log_ratio.(t)) in
  let a = Array.make (length l) 0. in
  let targets = Array.make (length l) 0. in
  for t = length l - 1 downto 0 do
    let delta =
      rho t
      *. (l.reward.(t)
         +. weigh (gamma_t l t) (fun () -> l.next_value.(t))
         -. l.value.(t))
    in
    let carried = if ends l t then 0. else gamma_t l t *. c t in
    a.(t) <- delta +. weigh carried (fun () -> a.(t + 1));
    targets.(t) <- l.value.(t) +. a.(t)
  done;
  let advantage t =
    let u () = if ends l t then l.next_value.(t) else targets.(t + 1) in
    rho t *. (l.reward.(t) +. weigh (gamma_t l t) u -. l.value.(t))
  in
  (targets, Array.init (length l) advantage)

(* G_t − v_t in closed form, a forward sum within t's segment with
   P_{t,k} = Π_{j<k} γ_{t+j}λ: generalised advantage estimation
   Σ_k P_{t,k}δ_{t+k}, δ_t = r_t + γ_t v'_t − v_t, and the correction
   Σ_{k≥1} P_{t,k}(v_{t+k} − v'_{t+k−1}). *)
let gae_and_correction l =
  let delta t =
    l.reward.(t) +. (gamma_t l t *. l.next_value.(t)) -. l.value.(t)
  in
  let sums t =
    let gae = ref 0. and correction = ref 0. and p = ref 1. in
    for i = t to segment_end l t do
      gae := !gae +. (!p *. delta i);
      if i > t then
        correction :=
          !correction +. (!p *. (l.value.(i) -. l.next_value.(i - 1)));
      p := !p *. gamma_t l i *. l.lambda
    done;
    (!gae, !correction)
  in
  let s = Array.init (length l) sums in
  (Array.map fst s, Array.map snd s)

(* The functions, on OCaml arrays *)

let floats_of r a = Nx.create Nx.float64 r.shape a
let bools_of r a = Nx.create Nx.bool r.shape a

(* [a]'s elements, [a] being shaped as the rows. *)
let elements r a =
  equal ~msg:"shaped as the rows" (array int) r.shape (Nx.shape a);
  Nx.to_array a

let lambda_of r =
  elements r
    (Return.lambda ~gamma:r.gamma ~lambda:r.lambda
       ~reward:(floats_of r r.reward) ~discount:(floats_of r r.discount)
       ~last:(bools_of r r.last) ~next_value:(floats_of r r.next_value))

let vtrace_of r =
  let ~targets, ~advantages =
    Return.vtrace ?rho_max:r.rho_max ?c_max:r.c_max ~gamma:r.gamma
      ~reward:(floats_of r r.reward) ~discount:(floats_of r r.discount)
      ~last:(bools_of r r.last) ~value:(floats_of r r.value)
      ~next_value:(floats_of r r.next_value) (floats_of r r.log_ratio)
  in
  (elements r targets, elements r advantages)

let close = float_rel ~rel:1e-9 ~abs:1e-9

let cover_segments r =
  cover "a terminal row" (some_lane r (fun l -> some_row l (terminal l)));
  cover "a cut row inside the rows"
    (some_lane r (fun l ->
         some_row l (fun t ->
             l.last.(t) && (not (terminal l t)) && t < length l - 1)));
  cover "a segment ended only by the rows' end"
    (some_lane r (fun l ->
         let t = length l - 1 in
         (not l.last.(t)) && not (terminal l t)))

let cover_layouts r =
  cover "rank 1" (Array.length r.shape = 1);
  cover "rank 2" (Array.length r.shape = 2);
  cover "rank 3" (Array.length r.shape = 3);
  cover "T = 1" (length r = 1)

(* Reading rules: a case poisons inputs the function must not read with
   NaN, +∞ or −∞, and Law.ignores asserts that the results it names stay
   the same, bit for bit. *)

type poisoned = {
  rows : rows;
  t : int;
  poison : float array;
  flags : bool array;
}

let pp_poisoned ppf p =
  Format.fprintf ppf "@[<v>%a@,row t = %d@,poison [|%a|]@,flags [|%s|]@]"
    pp_rows p.rows p.t pp_floats p.poison
    (String.concat "; " (Array.to_list (Array.map string_of_bool p.flags)))

(* Rows [T], T in 2..12, a row t, and per row a poison and a flag. *)
let poisoned =
  Gen.with_pp pp_poisoned
  @@
  let open Gen in
  let* rows = rows (one_lane (int_range 2 12)) in
  let per_row g = array ~size:(int_range (length rows) (length rows)) g in
  let+ t = int_range 0 (length rows - 1)
  and+ poison =
    per_row (floats [ Float.nan; Float.infinity; Float.neg_infinity ])
  and+ flags = per_row bool in
  { rows; t; poison; flags }

(* [r] with its next value poisoned at the rows [at] holds. *)
let poison_next_value p ~at r =
  let next t x = if at t then p.poison.(t) else x in
  { r with next_value = Array.mapi next r.next_value }

(* [r] with every input poisoned at the rows [at] holds, last by a flag. *)
let poison_rows p ~at r =
  let float a = Array.mapi (fun t x -> if at t then p.poison.(t) else x) a in
  {
    r with
    reward = float r.reward;
    discount = float r.discount;
    last = Array.mapi (fun t b -> if at t then p.flags.(t) else b) r.last;
    next_value = float r.next_value;
    value = float r.value;
    log_ratio = float r.log_ratio;
  }

let rows_up_to e a = Array.sub a 0 (e + 1)
let results = array float_exact

(* Gradients: ⟨∇loss(x), d⟩ is the derivative of loss along d, which the
   central difference (loss(x + εd) − loss(x − εd)) / 2ε measures. *)

let gradient_is_derivative desc loss x d =
  let eps = 1e-6 in
  let along s =
    Nx.item [] (loss (Nx.Ptree.axpy desc (Nx.scalar Nx.float64 s) d x))
  in
  let central = (along eps -. along (-.eps)) /. (2. *. eps) in
  let grad = Rune.grad desc loss x in
  equal (float_rel ~rel:1e-5 ~abs:1e-7) central
    (Nx.item [] (Nx.Ptree.dot desc Nx.float64 grad d))

(* Single-lane rows, two weights per row, and a direction for each float
   input, 0 on the discount where it is 0. *)
let gradient_case ?log_ratio () =
  let pp ppf (r, (w1, w2), d) =
    Format.fprintf ppf "@[<v>%a@,weights [|%a|] and [|%a|]@,direction@,%a@]"
      pp_rows r pp_floats w1 pp_floats w2 pp_rows d
  in
  Gen.with_pp pp
  @@
  let open Gen in
  let* r =
    rows ~discount:smooth_discount ?log_ratio (one_lane (int_range 1 12))
  in
  let unused t x = if r.gamma = 0. || terminal r t then Float.nan else x in
  let r = { r with next_value = Array.mapi unused r.next_value } in
  let per_row = array ~size:(int_range (length r) (length r)) in
  let unit = per_row (float_range (-1.) 1.) in
  let+ w1 = unit
  and+ w2 = unit
  and+ reward = unit
  and+ discount = unit
  and+ next_value = unit
  and+ value = unit
  and+ log_ratio = unit in
  let discount =
    Array.mapi (fun t d -> if terminal r t then 0. else d) discount
  in
  (r, (w1, w2), { r with reward; discount; next_value; value; log_ratio })

(* Refusals, against rows of 3 *)

let rows_of_length n = Nx.zeros Nx.float64 [| n |]
let two, three, four = (rows_of_length 2, rows_of_length 3, rows_of_length 4)
let no_last = Nx.zeros Nx.bool [| 3 |]
let a_last_of_two_axes = Nx.zeros Nx.bool [| 3; 2 |]
let scalar = Nx.scalar Nx.float64 0.
let scalar_last = Nx.scalar Nx.bool false

let refuses fn rows =
  cases "refuses rows of different shapes or without a time axis" ~id:fst rows
    (fun (_, f) -> raises_match (Exn.invalid_arg ~sub:fn) f)

(* lambda *)

let is_the_lambda_return r =
  cover_segments r;
  cover_layouts r;
  cover "λ = 0" (r.lambda = 0.);
  cover "λ = 1" (r.lambda = 1.);
  cover "0 < λ < 1" (0. < r.lambda && r.lambda < 1.);
  cover "a discount outside [0, 1]"
    (Array.exists (fun d -> d < 0. || d > 1.) r.discount);
  equal (array close) (per_lane naive_lambda r) (lambda_of r)

let ignores_future up_to ({ rows = r; t; _ } as p) =
  cover "γ = 0 with a continuing row" (r.gamma = 0. && not (ends r t));
  let e = if r.gamma = 0. then t else segment_end r t in
  Law.ignores ~msg:"a next value where γ or the discount is 0" rows_w results
    (up_to (length r - 1))
    (poison_next_value p ~at:(fun i -> r.gamma = 0. || terminal r i))
    r;
  Law.ignores ~msg:"every row past the last one that contributes" rows_w results
    (up_to e)
    (poison_rows p ~at:(fun i -> i > e))
    r

let lambda_reads_nothing_it_weighs_0 ({ rows = r; t; _ } as p) =
  ignores_future (fun e r -> rows_up_to e (lambda_of r)) p;
  Law.ignores ~msg:"at λ = 0, every other row" rows_w results
    (fun r -> [| (lambda_of r).(t) |])
    (poison_rows p ~at:(fun i -> i <> t))
    { r with lambda = 0. };
  Law.ignores ~msg:"at λ = 1, a continuing row's next value" rows_w results
    lambda_of
    (poison_next_value p ~at:(fun i -> not (ends r i)))
    { r with lambda = 1. }

(* Rows [T] whose continuing rows' next values are the following rows'
   values when [chain] holds. *)
let chained =
  Gen.with_pp (fun ppf (chain, r) ->
      Format.fprintf ppf "@[<v>chain %b@,%a@]" chain pp_rows r)
  @@
  let open Gen in
  let+ r = rows (one_lane (int_range 1 12)) and+ chain = bool in
  let next t v = if chain && not (ends r t) then r.value.(t + 1) else v in
  (chain, { r with next_value = Array.mapi next r.next_value })

let is_gae_plus_correction (chain, r) =
  let gae, correction = gae_and_correction r in
  cover "next values chain" chain;
  cover "they do not, and a correction is nonzero"
    ((not chain) && Array.exists (fun c -> c <> 0.) correction);
  cover "a segment of at least 3 rows"
    (some_row r (fun t -> segment_end r t - t >= 2));
  equal (array close)
    (Array.map2 ( +. ) gae correction)
    (Array.map2 ( -. ) (lambda_of r) r.value)

let lambda_gradient (r, (w, _), d) =
  cover "γ = 0 with NaN next values" (r.gamma = 0.);
  cover "a terminal row with nonzero γ"
    (r.gamma <> 0. && some_row r (terminal r));
  cover "a cut inside the rows"
    (some_row r (fun t -> r.last.(t) && t < length r - 1));
  cover "λ strictly between 0 and 1" (0. < r.lambda && r.lambda < 1.);
  let tensor = floats_of r in
  let loss (reward, discount, next_value) =
    Nx.sum
      (Nx.mul (tensor w)
         (Return.lambda ~gamma:r.gamma ~lambda:r.lambda ~reward ~discount
            ~last:(bools_of r r.last) ~next_value))
  in
  let inputs r = (tensor r.reward, tensor r.discount, tensor r.next_value) in
  gradient_is_derivative
    Nx.Ptree.(triple tensor tensor tensor)
    loss (inputs r) (inputs d)

let lambda_with ?(reward = three) ?(discount = three) ?(last = no_last)
    ?(next_value = three) () =
  ignore
    (Return.lambda ~gamma:0.9 ~lambda:0.5 ~reward ~discount ~last ~next_value)

let compiled_lambda =
  Rune.jit
    Nx.Ptree.(tensor @-> tensor @-> tensor @-> tensor @-> returns tensor)
    (fun reward discount last next_value ->
      Return.lambda ~gamma:0.9 ~lambda:0.5 ~reward ~discount ~last ~next_value)

let lambda =
  group "lambda"
    [
      prop ~count:300 "is the λ-return of each lane's rows" (rows any_layout)
        is_the_lambda_return;
      prop ~count:300
        "reads nothing past a segment's end, and no term it weighs 0" poisoned
        lambda_reads_nothing_it_weighs_0;
      prop ~count:200
        "G − v is generalised advantage estimation, plus the correction where \
         next values do not chain"
        chained is_gae_plus_correction;
      prop ~count:150 "its gradient is the derivative of its result"
        (gradient_case ()) lambda_gradient;
      refuses "Fehu.Return.lambda"
        [
          ("a discount of 4 rows", fun () -> lambda_with ~discount:four ());
          ( "a last of two axes",
            fun () -> lambda_with ~last:a_last_of_two_axes () );
          ("a next value of 4 rows", fun () -> lambda_with ~next_value:four ());
          ( "arrays of rank 0",
            fun () ->
              lambda_with ~reward:scalar ~discount:scalar ~last:scalar_last
                ~next_value:scalar () );
          ( "under Rune.jit, a next value of 4 rows, at the trace",
            fun () -> ignore (compiled_lambda three three no_last four) );
        ];
    ]

(* vtrace *)

(* Each bound is the default one time in three, so that both are one time in
   nine. *)
let bounds =
  let bound =
    Gen.frequency
      [
        (1, Gen.constant None);
        (2, Gen.map Option.some (Gen.float_range 0.5 2.));
      ]
  in
  Gen.pair bound bound

let is_impalas_vtrace r =
  let rho_max = Option.value ~default:1. r.rho_max in
  let c_max = Option.value ~default:1. r.c_max in
  let ratios = Array.map exp r.log_ratio in
  cover_segments r;
  cover_layouts r;
  cover "ρ clipped" (Array.exists (fun x -> x > rho_max) ratios);
  cover "c clipped" (Array.exists (fun x -> x > c_max) ratios);
  cover "both bounds by default" (r.rho_max = None && r.c_max = None);
  cover "a ratio between two different bounds"
    (Array.exists
       (fun x -> Float.min rho_max c_max < x && x < Float.max rho_max c_max)
       ratios);
  let targets, advantages = vtrace_of r in
  equal ~msg:"targets" (array close)
    (per_lane (fun l -> fst (naive_vtrace l)) r)
    targets;
  equal ~msg:"advantages" (array close)
    (per_lane (fun l -> snd (naive_vtrace l)) r)
    advantages

(* The targets and advantages of rows 0 to [e]. *)
let vtrace_up_to e r =
  let targets, advantages = vtrace_of r in
  Array.append (rows_up_to e targets) (rows_up_to e advantages)

(* Away from the kinks of ρ = min(1.5, e^log_ratio) and c = min(0.75, …). *)
let unkinked_log_ratio =
  let near k x = Float.abs (x -. log k) < 1e-3 in
  Gen.such_that
    (fun x -> not (near 1.5 x || near 0.75 x))
    (Gen.float_range (-1.) 1.)

let vtrace_gradients (r, (w1, w2), d) =
  cover "γ = 0 with NaN next values" (r.gamma = 0.);
  let ratios = Array.map exp r.log_ratio in
  cover "a ratio clipped" (Array.exists (fun x -> x > 1.5) ratios);
  cover "a ratio unclipped" (Array.exists (fun x -> x < 0.75) ratios);
  cover "a terminal row with nonzero γ"
    (r.gamma <> 0. && some_row r (terminal r));
  let tensor = floats_of r in
  let loss ((reward, discount, value, next_value), log_ratio) =
    let ~targets, ~advantages =
      Return.vtrace ~rho_max:1.5 ~c_max:0.75 ~gamma:r.gamma ~reward ~discount
        ~last:(bools_of r r.last) ~value ~next_value log_ratio
    in
    Nx.add
      (Nx.sum (Nx.mul (tensor w1) targets))
      (Nx.sum (Nx.mul (tensor w2) advantages))
  in
  let inputs r =
    ( (tensor r.reward, tensor r.discount, tensor r.value, tensor r.next_value),
      tensor r.log_ratio )
  in
  gradient_is_derivative
    Nx.Ptree.(pair (quad tensor tensor tensor tensor) tensor)
    loss (inputs r) (inputs d)

let vtrace_with ?(reward = three) ?(discount = three) ?(last = no_last)
    ?(value = three) ?(next_value = three) ?(log_ratio = three) () =
  ignore
    (Return.vtrace ~gamma:0.9 ~reward ~discount ~last ~value ~next_value
       log_ratio)

let vtrace =
  group "vtrace"
    [
      prop ~count:300 "is IMPALA's targets and advantages of each lane's rows"
        (rows ~bounds any_layout) is_impalas_vtrace;
      prop ~count:300
        "ignores later segments and the future at zero discount or γ" poisoned
        (ignores_future vtrace_up_to);
      prop ~count:150 "its gradients are the derivatives of its results"
        (gradient_case ~log_ratio:unkinked_log_ratio ())
        vtrace_gradients;
      refuses "Fehu.Return.vtrace"
        [
          ("a discount of 4 rows", fun () -> vtrace_with ~discount:four ());
          ( "a last of two axes",
            fun () -> vtrace_with ~last:a_last_of_two_axes () );
          ("a value of 2 rows", fun () -> vtrace_with ~value:two ());
          ("a next value of 4 rows", fun () -> vtrace_with ~next_value:four ());
          ("a log ratio of 4 rows", fun () -> vtrace_with ~log_ratio:four ());
          ( "arrays of rank 0",
            fun () ->
              vtrace_with ~reward:scalar ~discount:scalar ~last:scalar_last
                ~value:scalar ~next_value:scalar ~log_ratio:scalar () );
        ];
    ]

let () = exit (run "Fehu.Return" [ lambda; vtrace ])
