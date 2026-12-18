(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Rune.Total: collect and add, the order additions chain in through every
   construct, and where a compiled call takes a running value. *)

open Windtrap
open Compose
open Rune_support.Witness
module Total = Rune.Total
module Batch = Rune_support.Batch

let invalid ~sub f = raises_match (Exn.invalid_arg ~sub) f
let f32 = Nx.float32
let v xs = Nx.create f32 [| Array.length xs |] xs
let zero () = Nx.scalar f32 (-0.)

let test_collect () =
  let t = Total.make () in
  let a = Nx.scalar f32 1.5 and b = Nx.scalar f32 (-0.25) in
  let r, sum =
    Total.collect t ~init:(zero ()) (fun () ->
        Total.add t a;
        Total.add t b;
        "done")
  in
  equal string "done" r;
  equal bits_t (bits Nx.(add (add (zero ()) a) b)) (bits sum);
  (* No addition keeps the zero's bits. *)
  let _, sum = Total.collect t ~init:(zero ()) (fun () -> ()) in
  equal bits_t (bits (zero ())) (bits sum);
  (* With no scope open, an addition does nothing: the next collect receives
     none. *)
  Total.add t a;
  let _, sum = Total.collect t ~init:(zero ()) (fun () -> ()) in
  equal ~msg:"no scope" bits_t (bits (zero ())) (bits sum);
  (* A scope of another total lets the additions pass. *)
  let u = Total.make () in
  let ((), inner), outer =
    Total.collect t ~init:(zero ()) (fun () ->
        Total.collect u ~init:(zero ()) (fun () ->
            Total.add t a;
            Total.add u b))
  in
  equal bits_t (bits b) (bits inner);
  equal bits_t (bits a) (bits outer)

(* Two open scopes of one total: the innermost takes the additions. *)
let test_same_total () =
  let t = Total.make () in
  let a = Nx.scalar f32 1.5 and b = Nx.scalar f32 (-0.25) in
  let ((), inner), outer =
    Total.collect t ~init:(zero ()) (fun () ->
        Total.add t a;
        Total.collect t ~init:(zero ()) (fun () -> Total.add t b))
  in
  equal bits_t (bits Nx.(add (zero ()) b)) (bits inner);
  equal bits_t (bits Nx.(add (zero ()) a)) (bits outer)

(* A scope inside a jit sums the function's additions there. *)
let test_scope_in_jit () =
  Rune_support.Compiled.here ();
  let t = Total.make () in
  let f x =
    let y, s =
      Total.collect t ~init:(zero ()) (fun () ->
          Total.add t (Nx.sum x);
          Nx.neg x)
    in
    Nx.add y s
  in
  let x = v [| 0.5; 2. |] in
  equal bits_t (bits (f x)) (bits (Rune.jit' f x))

(* An addition counts where it is made, and a traced function's as its construct
   returns: a jit whose function raises adds nothing. *)
let test_raising_jit () =
  let t = Total.make () in
  let f x =
    Total.add t x;
    raise Exit
  in
  let x = Nx.scalar f32 2. in
  let caught g = try ignore (g x) with Exit -> () in
  let (), eager = Total.collect t ~init:(zero ()) (fun () -> caught f) in
  let (), jitted =
    Total.collect t ~init:(zero ()) (fun () -> caught (Rune.jit' f))
  in
  equal bits_t (bits Nx.(add (zero ()) x)) (bits eager);
  equal bits_t (bits (zero ())) (bits jitted)

(* A compiled function's program threads its additions whether or not a collect
   is open at its trace: called first with none open, then inside one, it adds
   as eager does. *)
let test_collect_after_none () =
  Rune_support.Compiled.here ();
  let t = Total.make () in
  let f x =
    Total.add t (Nx.mul_s x 2.);
    Nx.neg x
  in
  let g = Rune.jit' f and x = Nx.scalar f32 1.5 in
  equal ~msg:"no collect" bits_t (bits (f x)) (bits (g x));
  let collected f = snd (Total.collect t ~init:(zero ()) (fun () -> f x)) in
  equal ~msg:"inside a collect" bits_t (bits (collected f)) (bits (collected g))

(* The additions a function makes, collected around it and around its jit, give
   the same total, its zero's sign kept. *)
let additions =
  let open Gen in
  let value = map (fun i -> pool.(i)) (int_range 0 (Array.length pool - 1)) in
  let zero = frequency [ (1, constant (-0.)); (1, constant 0.); (2, value) ] in
  pair zero (list ~size:(int_range 0 4) value)
  |> with_pp (fun ppf (z, cs) ->
      Format.fprintf ppf "zero %h, adds %s" z
        (String.concat " " (List.map (Printf.sprintf "%h") cs)))

(* The law's total, a function adding [x] times each of [cs]'s values to it, and
   its jit, made at the test's first case: the jit compiles once per number of
   additions. *)
let added =
  lazy
    (let t = Total.make () in
     let f (x, cs) =
       for k = 0 to (Nx.shape cs).(0) - 1 do
         Total.add t (Nx.mul x (Nx.get [ k ] cs))
       done;
       Nx.neg x
     in
     (t, f, Rune.jit Nx.Ptree.(pair tensor tensor @-> returns tensor) f))

let law_additions (z, cs) =
  Rune_support.Compiled.here ();
  cover "no addition" (cs = []);
  cover "a -0 zero" (z = 0. && 1. /. z < 0.);
  let t, f, g = Lazy.force added in
  let x = Nx.scalar f32 1. and zero () = Nx.scalar f32 z in
  let cs = Nx.create f32 [| List.length cs |] (Array.of_list cs) in
  let y, s = Total.collect t ~init:(zero ()) (fun () -> f (x, cs)) in
  let y', s' = Total.collect t ~init:(zero ()) (fun () -> g (x, cs)) in
  equal bits_t (bits y) (bits y');
  equal bits_t (bits s) (bits s')

(* Scales written into the function as constants, which the compiler may fold
   ([x * -0.], [x * 1.]): each of the drawn law's values, infinities, NaN and
   ones float32 does not represent among them, and one near float32's largest.
   Each row's function is compiled once and called at a positive and a negative
   [x], so that a fold that loses a sign shows. *)
let constant_scales =
  let one k c =
    (Printf.sprintf "a scale of %h" c, (if k mod 2 = 0 then -0. else 0.), [ c ])
  in
  List.mapi one (Array.to_list pool @ [ 3e38 ])
  @ [ ("every scale", -0., [ 0.; -0.; 1.; -1.; 3e38 ]) ]

let law_constant_scales (_, z, cs) =
  Rune_support.Compiled.here ();
  let t = Total.make () in
  let f x =
    List.iter (fun c -> Total.add t (Nx.mul x (Nx.scalar f32 c))) cs;
    Nx.neg x
  in
  let g = Rune.jit' f in
  List.iter
    (fun x ->
      let msg = Printf.sprintf "x = %g" x in
      let x = Nx.scalar f32 x and zero () = Nx.scalar f32 z in
      let y, s = Total.collect t ~init:(zero ()) (fun () -> f x) in
      let y', s' = Total.collect t ~init:(zero ()) (fun () -> g x) in
      equal ~msg bits_t (bits y) (bits y');
      equal ~msg bits_t (bits s) (bits s'))
    [ 1.; -2.5 ]

let test_shape_refused () =
  let t = Total.make () in
  invalid ~sub:"Rune.Total.add: shape [2], where the total's init has []"
    (fun () ->
      Total.collect t ~init:(zero ()) (fun () -> Total.add t (v [| 1.; 2. |])))

(* A total of any device type, as one made at a library's top level is, serves
   every set; each addition lies on its collect's [init]'s set, eagerly and
   traced. Each test makes its own. *)
module M1 = (val Nx.devices [ Nx_support.memory 1 ])
module M2 = (val Nx.devices [ Nx_support.memory 2 ])

let placed x = Format.asprintf "%a" Nx.Placement.pp (Nx.placement x)

let summed (type d) top (p : d Nx.Placement.t) ~jit =
  let at x = Nx.scalar_at p f32 x in
  let f () =
    Total.add top (at 1.5);
    Total.add top (at (-0.25))
  in
  let run () =
    if jit then
      ignore
        (Rune.jit'
           (fun x ->
             f ();
             x)
           (at 0.))
    else f ()
  in
  let (), sum = Total.collect top ~init:(at (-0.)) run in
  (bits sum, placed sum)

let test_sets () =
  Rune_support.Compiled.here ();
  let top = Total.make () in
  let want =
    bits Nx.(add (add (zero ()) (scalar f32 1.5)) (scalar f32 (-0.25)))
  in
  List.iter
    (fun jit ->
      let msg = if jit then "jit" else "eager" in
      equal ~msg (pair bits_t string) (want, "m1") (summed top M1.on ~jit);
      equal ~msg (pair bits_t string) (want, "m2") (summed top M2.on ~jit))
    [ false; true ]

(* Another mint of [M1]'s device list: another set. *)
module M1' = (val Nx.devices [ Nx_support.memory 1 ])

(* An addition on [M2] under a collect on [M1] raises, wherever it is made, and
   reaches no collect around: the one on [M2] keeps its [init]. *)
let test_set_refused () =
  Rune_support.Compiled.here ();
  let sub =
    "Rune.Total.add: a value on [m2], where the total's init lies on [m1]"
  in
  let top = Total.make () in
  let x2 () = Nx.scalar_at M2.on f32 1. in
  let add x = Total.add top x in
  let warm =
    Rune.jit' (fun x ->
        add x;
        x)
  in
  ignore
    (Total.collect top ~init:(Nx.scalar_at M2.on f32 0.) (fun () ->
         warm (x2 ())));
  let made =
    [
      ("eager", fun () -> add (x2 ()));
      ( "jit",
        fun () ->
          ignore
            (Rune.jit'
               (fun x ->
                 add x;
                 x)
               (x2 ())) );
      ("a warm jit", fun () -> ignore (warm (x2 ())));
      ( "scan",
        fun () ->
          ignore
            (Rune.scan'
               (fun c r ->
                 add r;
                 (c, r))
               ~init:(x2 ())
               (Nx.full_at M2.on f32 [| 3 |] 1.)) );
      ( "vmap",
        fun () ->
          ignore
            (Rune.vmap'
               (fun x ->
                 add x;
                 x)
               (Nx.full_at M2.on f32 [| 2 |] 1.)) );
      ( "grad",
        fun () ->
          ignore
            (Rune.grad'
               (fun x ->
                 add x;
                 x)
               (x2 ())) );
    ]
  in
  List.iter
    (fun (msg, f) ->
      let outer = Nx.scalar_at M2.on f32 (-0.) in
      let (), sum =
        Total.collect top ~init:outer (fun () ->
            raises_match ~msg (Exn.invalid_arg ~sub) (fun () ->
                Total.collect top ~init:(Nx.scalar_at M1.on f32 0.) f))
      in
      equal ~msg bits_t (bits outer) (bits sum))
    made;
  invalid
    ~sub:
      "Rune.Total.add: a value on another set of the devices [m1] than the \
       total's init's" (fun () ->
      Total.collect top ~init:(Nx.scalar_at M1'.on f32 0.) (fun () ->
          add (Nx.scalar_at M1.on f32 1.)))

(* A construct whose delivery to one total raises delivers to none: the
   additions of a construct that raises reach no total. *)
let test_delivery_raises () =
  Rune_support.Compiled.here ();
  let refused
      ?(sub = "Rune.Total.add: shape [3], where the total's init has [2]") f =
    invalid ~sub (fun () -> ignore (f ()))
  in
  let t1 = Total.make () and t2 = Total.make () in
  let z n = Nx.zeros f32 [| n |] in
  let (), s1 =
    Total.collect t1 ~init:(z 2) (fun () ->
        refused (fun () ->
            Total.collect t2 ~init:(z 2) (fun () ->
                Rune.scan' ~init:(Nx.zeros f32 [||])
                  (fun c r ->
                    Total.add t1 (Nx.add (z 2) r);
                    Total.add t2 (Nx.add (z 3) r);
                    (c, c))
                  (Nx.ones f32 [| 4 |]))))
  in
  equal bits_t (bits (z 2)) (bits s1);
  (* Under a map, and in a root's solve. *)
  let (), s1 =
    Total.collect t1 ~init:(z 2) (fun () ->
        refused (fun () ->
            Total.collect t2 ~init:(z 2) (fun () ->
                Rune.vmap'
                  (fun x ->
                    fst
                    @@ Rune.scan' ~init:(Nx.zeros f32 [||])
                         (fun c r ->
                           Total.add t1 (Nx.add (z 2) r);
                           Total.add t2 (Nx.add (z 3) r);
                           (c, c))
                         x)
                  (Nx.ones f32 [| 2; 4 |]))))
  in
  equal ~msg:"under a map" bits_t (bits (z 2)) (bits s1);
  let (), s1 =
    Total.collect t1 ~init:(z 2) (fun () ->
        refused (fun () ->
            Total.collect t2 ~init:(z 2) (fun () ->
                Rune.vmap'
                  (Rune.iterate' ~max:4
                     ~until:(fun x -> Nx.greater_equal_s x 3.)
                     (fun x ->
                       Total.add t1 (Nx.add (z 2) x);
                       Total.add t2 (Nx.add (z 3) x);
                       Nx.add_s x 1.))
                  (v [| 0.; 2. |]))))
  in
  equal ~msg:"under a map whose lanes stop apart" bits_t (bits (z 2)) (bits s1);
  let (), s1 =
    Total.collect t1 ~init:(z 2) (fun () ->
        refused (fun () ->
            Total.collect t2 ~init:(z 2) (fun () ->
                Rune.root Nx.Ptree.tensor
                  ~residual:(fun x -> Nx.sub x (v [| 1. |]))
                  (fun () ->
                    Total.add t1 (z 2);
                    Total.add t2 (z 3);
                    v [| 1. |]))))
  in
  equal ~msg:"in a root's solve" bits_t (bits (z 2)) (bits s1);
  (* A compiled call run again at its key traces nothing: its delivery checks
     each total first. *)
  let f =
    Rune.jit' (fun x ->
        Total.add t1 x;
        Total.add t2 x;
        x)
  in
  let x = Nx.ones f32 [| 2 |] in
  let call n =
    Total.collect t1 ~init:(z 2) (fun () ->
        if n = 2 then ignore (Total.collect t2 ~init:(z n) (fun () -> f x))
        else
          refused
            ~sub:"Rune.Total.add: shape [2], where the total's init has [3]"
            (fun () -> Total.collect t2 ~init:(z n) (fun () -> f x)))
  in
  equal ~msg:"a compiled call" bits_t (bits x) (bits (snd (call 2)));
  equal ~msg:"a compiled call refused" bits_t (bits (z 2)) (bits (snd (call 3)))

let test_raises () =
  let t = Total.make () in
  raises Exit (fun () ->
      Total.collect t ~init:(zero ()) (fun () ->
          Total.add t (Nx.scalar f32 1.);
          raise Exit))

(* A scope around a jit receives the function's additions once per call. *)
let test_jit_scope () =
  Rune_support.Compiled.here ();
  let t = Total.make () and traces = ref 0 in
  let f x =
    incr traces;
    Total.add t x;
    Nx.neg x
  in
  let g = Rune.jit' f in
  let x = v [| 0.5; 2. |] in
  let calls = Rune.evaluations () in
  let (y, z), sum =
    Total.collect t
      ~init:(v [| 0.; 0. |])
      (fun () ->
        let y = g x in
        (y, g x))
  in
  Rune_support.Compiled.here ();
  equal ~msg:"compiled" int 0 (Rune.evaluations () - calls);
  equal ~msg:"one trace" int 1 !traces;
  equal ~msg:"the first call" bits_t (bits (Nx.neg x)) (bits y);
  equal ~msg:"the cached call" bits_t (bits (Nx.neg x)) (bits z);
  equal ~msg:"two additions" bits_t
    (bits (Nx.add (Nx.add (v [| 0.; 0. |]) x) x))
    (bits sum)

(* Where additions chain. A scan's step adds to a total before and after a
   construct it runs, which adds too: the additions reach a collect that already
   holds a running value in the order they are made, each added to the total so
   far, as the same additions written out eagerly do, bit for bit. Values of
   every set and placed ones mix, as constants and computed values do. *)
type inner = Plain | Scan_in | Iterate_in | Remat_in | Custom_in | Jit_in

let pp_inner ppf i =
  Format.pp_print_string ppf
    (match i with
    | Plain -> "nothing"
    | Scan_in -> "a scan"
    | Iterate_in -> "an iterate"
    | Remat_in -> "a remat"
    | Custom_in -> "a custom_jvp"
    | Jit_in -> "a jit")

type chained = {
  zero : float * bool;
  pre : float * bool;
  rows : int;
  inner : inner;
  trips : int;
  adds : (float * bool) array;  (** Before, inside twice, after. *)
  mode : mode;
}

and mode =
  | Eager
  | Jitted
  | Forward
  | Reverse
  | Mapped
  | Jit_forward
  | Jit_reverse
  | Jit_mapped

let pp_mode ppf m =
  Format.pp_print_string ppf
    (match m with
    | Eager -> "eagerly"
    | Jitted -> "under jit"
    | Forward -> "under jvp"
    | Reverse -> "under grad"
    | Mapped -> "under vmap"
    | Jit_forward -> "under jit of jvp"
    | Jit_reverse -> "under jit of grad"
    | Jit_mapped -> "under jit of vmap")

let inners = [ Plain; Scan_in; Iterate_in; Remat_in; Custom_in; Jit_in ]

let modes =
  [
    Eager;
    Jitted;
    Forward;
    Reverse;
    Mapped;
    Jit_forward;
    Jit_reverse;
    Jit_mapped;
  ]

let chained =
  let open Gen in
  let value =
    pair (of_list [ 1e8; -1e8; 12.; 3.; 0.1; 1e-8; -0.; 0.; 7.25 ]) bool
  in
  (let* zero = value and+ pre = value in
   let* rows = int_range 0 3 and+ trips = int_range 0 3 in
   let* inner = of_list inners in
   let* adds = array ~size:(constant 4) value and+ mode = of_list modes in
   constant { zero; pre; rows; inner; trips; adds; mode })
  |> with_pp (fun ppf c ->
      let value ppf (x, placed) =
        Format.fprintf ppf "%g%s" x (if placed then " placed" else "")
      in
      Format.fprintf ppf
        "zero %a, %a first, %d rows, %a of %d trips, %a, adds %a" value c.zero
        value c.pre c.rows pp_inner c.inner c.trips pp_mode c.mode
        (Format.pp_print_list ~pp_sep:Format.pp_print_space value)
        (Array.to_list c.adds))

(* One case of each mode, each inner construct among them, no row, and a scan
   and an iterate of no trip, so that every run reaches each. *)
let chained_examples =
  List.mapi
    (fun k mode ->
      let inner = List.nth inners (k mod List.length inners) in
      let value = ((if k mod 2 = 0 then 0.1 else -0.), k mod 3 = 0) in
      {
        zero = value;
        pre = (12., k mod 2 = 1);
        rows = k mod 4;
        inner;
        trips = (match k with 1 | 2 -> 0 | k -> k mod 4);
        adds = [| (1e8, false); (1e-8, true); (-1e8, false); value |];
        mode;
      })
    modes

let law_chained c =
  List.iter
    (fun i -> cover (Format.asprintf "inside %a" pp_inner i) (c.inner = i))
    inners;
  List.iter
    (fun m -> cover (Format.asprintf "under %a" pp_mode m) (c.mode = m))
    modes;
  cover "no row" (c.rows = 0);
  cover "a scan of no trip" (c.inner = Scan_in && c.trips = 0);
  cover "an iterate of no trip" (c.inner = Iterate_in && c.trips = 0);
  let t = Total.make () in
  (* A placed value is computed; one of every set is a formula. An addition
     scales its value by the carry's sum, one, so that it has a tangent. *)
  let value (x, placed) =
    let s = Nx.scalar f32 x in
    if placed then Nx.place Nx.Host.on s else s
  in
  let add k x = Total.add t (Nx.mul (Nx.sum x) (value c.adds.(k))) in
  let inner_ops carry =
    match c.inner with
    | Plain -> ()
    | Scan_in ->
        ignore
          (Rune.scan' ~init:carry
             (fun x _ ->
               add 1 x;
               add 2 x;
               (x, x))
             (Nx.zeros f32 [| c.trips; 1 |]))
    | Iterate_in ->
        ignore
          (Rune.iterate
             Nx.Ptree.(pair tensor tensor)
             ~max:c.trips
             ~until:(fun (_, k) ->
               Nx.greater_equal k (Nx.scalar f32 (Float.of_int c.trips)))
             (fun (x, k) ->
               add 1 x;
               add 2 x;
               (x, Nx.add k (Nx.scalar f32 1.)))
             (carry, Nx.scalar f32 0.))
    | Remat_in ->
        ignore
          (Rune.remat
             Nx.Ptree.(tensor @-> returns tensor)
             (fun x ->
               add 1 x;
               add 2 x;
               x)
             carry)
    | Custom_in ->
        ignore
          (Rune.custom_jvp Nx.Ptree.tensor Nx.Ptree.tensor
             (fun x ->
               add 1 x;
               add 2 x;
               (x, Fun.id))
             carry)
    | Jit_in ->
        ignore
          (Rune.jit'
             (fun x ->
               add 1 x;
               add 2 x;
               x)
             carry)
  in
  let inner_trips =
    match c.inner with
    | Plain -> 0
    | Scan_in | Iterate_in -> c.trips
    | Remat_in | Custom_in | Jit_in -> 1
  in
  (* The carry and the collect's total, the collect inside the transformation:
     the additions written out, or made in constructs. *)
  let collected f x =
    let y, s =
      Total.collect t ~init:(value c.zero) (fun () ->
          Total.add t (value c.pre);
          f x)
    in
    (Nx.sum y, s)
  in
  let written =
    collected (fun x ->
        for _ = 1 to c.rows do
          add 0 x;
          for _ = 1 to inner_trips do
            add 1 x;
            add 2 x
          done;
          add 3 x
        done;
        x)
  in
  let run =
    collected (fun init ->
        fst
          (Rune.scan' ~init
             (fun x _ ->
               add 0 x;
               inner_ops x;
               add 3 x;
               (x, x))
             (Nx.zeros f32 [| c.rows; 1 |])))
  in
  let init = v [| 1. |] and p = Nx.Ptree.(pair tensor tensor) in
  let both (y, s) = (bits y, bits s) in
  let pair = Testable.pair bits_t bits_t in
  let before = Rune.evaluations () in
  (match c.mode with
  | Eager -> equal pair (both (written init)) (both (run init))
  | Jitted ->
      equal pair
        (both (written init))
        (both (Rune.jit Nx.Ptree.(tensor @-> returns p) run init))
  | Forward | Jit_forward ->
      (* The total's tangent too, a collect inside the differentiation receiving
         the additions' tangents. *)
      let jvp f = Rune.jvp Nx.Ptree.tensor p f init init in
      let jvp_run =
        if c.mode = Forward then jvp run
        else
          Rune.jit
            Nx.Ptree.(tensor @-> returns (pair p p))
            (fun x -> Rune.jvp Nx.Ptree.tensor p run x x)
            init
      in
      equal pair (both (fst (jvp written))) (both (fst jvp_run));
      (* A loop's sums hold a tangent at every step once one has, a zero of
         either sign where the additions written out give none. A custom rule's
         additions are its primal's, which forward mode runs on the primals. *)
      if c.inner <> Custom_in then
        let l = loop_bits ~nan:false in
        equal (Testable.pair l l)
          (both (snd (jvp written)))
          (both (snd jvp_run))
  | Reverse | Jit_reverse ->
      let aux f x =
        let _, g, s =
          Rune.value_and_grad_aux Nx.Ptree.tensor Nx.Ptree.tensor f x
        in
        (g, s)
      in
      let aux_run =
        if c.mode = Reverse then aux run init
        else Rune.jit Nx.Ptree.(tensor @-> returns p) (aux run) init
      in
      equal pair (both (aux written init)) (both aux_run)
  | Mapped | Jit_mapped ->
      (* A collect inside the map: each lane's total. *)
      let lanes = Nx.reshape [| 2; 1 |] (v [| 1.; 2. |]) in
      let map f = Rune.vmap Nx.Ptree.(tensor @-> returns p) f in
      let map_run =
        if c.mode = Mapped then map run lanes
        else Rune.jit Nx.Ptree.(tensor @-> returns p) (map run) lanes
      in
      equal pair (both (map written lanes)) (both map_run));
  (* A jit around a transformation compiles its derived programs. *)
  Rune_support.Compiled.here ();
  let compiled = Rune.evaluations () = before in
  List.iter
    (fun m ->
      cover (Format.asprintf "%a compiled" pp_mode m) (c.mode = m && compiled))
    [ Jitted; Jit_forward; Jit_reverse; Jit_mapped ]

(* Under a map, each addition adds its lanes in turn, lane 0 first and an outer
   map's lanes before an inner map's, one addition after another, bit for bit.
   [ordered] makes that order with a loop of scalar additions, and with one lane
   it is what the body makes run without the map. Where it runs, each body adds
   [x] then [1 - x]: once, on each of a scan's two trips (the second over [2x]),
   in a jit or a remat, on each trip of an iterate whose lanes over 2 run two
   trips and the others one, in a switch whose lanes over 2 take a branch adding
   twice, in a root's solve, whose residual's additions are dropped, or in a
   custom rule whose pullback or tangent map also adds [x] where a
   differentiation applies it. Over [1e8; 1; -1e8; 1] from 1, adding lane by
   lane, or a lane's additions from the identity, rounds otherwise. *)
type lane_body =
  | Direct
  | Scan_lane
  | Jit_lane
  | Remat_lane
  | Apart
  | Nested_apart
  | Together
  | Switch_lane
  | Switch_shared
  | Root_lane
  | Pullback
  | Tangent
  | Constant
  | Scan_jit

type lane_mode =
  | Map
  | Jit_of_map
  | Grad_of_map
  | Jvp_of_map
  | Map_of_map
  | Map_of_jit
  | Map_of_grad
  | Map_of_jvp
  | Map_grad_map
  | Grad_of_jit_of_map
  | Map_of_grad_of_jit

type in_turn = {
  start : float;
  lanes : float array;
  body : lane_body;
  lmode : lane_mode;
}

let lane_bodies =
  [
    Direct;
    Scan_lane;
    Jit_lane;
    Remat_lane;
    Apart;
    Nested_apart;
    Together;
    Switch_lane;
    Switch_shared;
    Root_lane;
    Pullback;
    Tangent;
    Constant;
    Scan_jit;
  ]

let lane_modes =
  [
    Map;
    Jit_of_map;
    Grad_of_map;
    Jvp_of_map;
    Map_of_map;
    Map_of_jit;
    Map_of_grad;
    Map_of_jvp;
    Map_grad_map;
    Grad_of_jit_of_map;
    Map_of_grad_of_jit;
  ]

let pp_body ppf b =
  Format.pp_print_string ppf
    (match b with
    | Direct -> "an addition"
    | Scan_lane -> "a scan"
    | Jit_lane -> "a jit"
    | Remat_lane -> "a remat"
    | Apart -> "an iterate stopping apart"
    | Nested_apart -> "a map inside an iterate stopping apart"
    | Together -> "an iterate stopping together"
    | Switch_lane -> "a switch taking branches apart"
    | Switch_shared -> "a switch every lane takes"
    | Root_lane -> "a root"
    | Pullback -> "a custom_vjp rule"
    | Tangent -> "a custom_jvp rule"
    | Constant -> "an addition of a constant"
    | Scan_jit -> "a jit over a constant in a scan")

let pp_lmode ppf m =
  Format.pp_print_string ppf
    (match m with
    | Map -> "vmap"
    | Jit_of_map -> "jit of vmap"
    | Grad_of_map -> "grad of vmap"
    | Jvp_of_map -> "jvp of vmap"
    | Map_of_map -> "vmap of vmap"
    | Map_of_jit -> "vmap of jit"
    | Map_of_grad -> "vmap of grad"
    | Map_of_jvp -> "vmap of jvp"
    | Map_grad_map -> "vmap of grad of vmap"
    | Grad_of_jit_of_map -> "grad of jit of vmap"
    | Map_of_grad_of_jit -> "vmap of grad of jit")

(* A custom_vjp rule has no forward derivative. *)
let valid body lmode =
  match (body, lmode) with
  | Pullback, Jvp_of_map -> Grad_of_map
  | Pullback, Map_of_jvp -> Map_of_grad
  | _ -> lmode

(* The edges of a map's lanes: none, one, and an odd number past one, which
   a map of maps takes as one outer lane. *)
let edges = [ "no lane"; "one lane"; "an odd number of lanes" ]

let edge n =
  if n = 0 then Some "no lane"
  else if n = 1 then Some "one lane"
  else if n mod 2 = 1 then Some "an odd number of lanes"
  else None

(* The examples' lanes on each edge, one of them negative. *)
let edge_lanes = [ [||]; [| 1e8 |]; [| -1e8; 3.; 1. |] ]

(* The edge's lanes of the [k]th pair of a body and a mode. *)
let edge_of k = List.nth edge_lanes (k mod List.length edge_lanes)

(* The [k]th pair's lanes of a count neither the edges nor the cancelling lanes
   take: 2, which a map of maps takes as two outer lanes of one, 5, and 6, two
   outer lanes of three. Each mode and each body meets each, under several
   others. *)
let more_lanes =
  [
    [| 1e8; -1e8 |];
    [| 1e8; 1.; -1e8; 1.; 3. |];
    [| 1e8; 1.; -1e8; 1.; 3.; -1e8 |];
  ]

let more_of k = List.nth more_lanes (k mod List.length more_lanes)

(* A pair of a body and a mode, over values of its examples' numbers of lanes,
   so that each pair compiles once per number, three at most. *)
let in_turn =
  let open Gen in
  let value = of_list [ 1e8; -1e8; 1.; 3.; 0.1; -0.; 7.25 ] in
  let bodies = List.length lane_bodies and modes = List.length lane_modes in
  (let* i = int_range 0 (bodies - 1) and+ j = int_range 0 (modes - 1) in
   let body = List.nth lane_bodies i and lmode = List.nth lane_modes j in
   let k = (i * modes) + j in
   let* n = of_list [ 4; Array.length (edge_of k); Array.length (more_of k) ] in
   let* start = value and+ lanes = array ~size:(constant n) value in
   constant { start; lanes; body; lmode = valid body lmode })
  |> with_pp (fun ppf c ->
      Format.fprintf ppf "start %g, lanes [%a], %a under %a" c.start
        (Format.pp_print_list
           ~pp_sep:(fun ppf () -> Format.pp_print_string ppf "; ")
           (fun ppf x -> Format.fprintf ppf "%g" x))
        (Array.to_list c.lanes) pp_body c.body pp_lmode c.lmode)

(* Every body under every mode, over lanes that cancel, so that every run
   reaches the cases another order would round, and over one of the edges' lanes
   and one of {!more_lanes}, the pairs taking them in turn, so that each body
   and each mode meets each edge and each other count under several others:
   every pair over every edge, 770 examples, took 11 s on a cold cache, most of
   it compiling. *)
let in_turn_examples =
  List.concat
    (List.mapi
       (fun i body ->
         List.concat
           (List.mapi
              (fun j lmode ->
                let lmode = valid body lmode in
                let k = (i * List.length lane_modes) + j in
                let edge = edge_of k in
                [
                  { start = 1.; lanes = [| 1e8; 1.; -1e8; 1. |]; body; lmode };
                  { start = 1.; lanes = [| 1e8; 3.; -1e8; 1. |]; body; lmode };
                  { start = 1.; lanes = edge; body; lmode };
                  { start = 1.; lanes = more_of k; body; lmode };
                ])
              lane_modes))
       lane_bodies)

let s = Nx.scalar f32

let differentiated c =
  match c.lmode with
  | Grad_of_map | Jvp_of_map | Map_of_grad | Map_of_jvp | Map_grad_map
  | Grad_of_jit_of_map | Map_of_grad_of_jit ->
      true
  | Map | Jit_of_map | Map_of_map | Map_of_jit -> false

let reverse c =
  differentiated c && c.lmode <> Jvp_of_map && c.lmode <> Map_of_jvp

(* Each lane's additions, by position in the order the map makes them: [[]]
   where the lane makes none there, several where an inner map's lanes add at
   that position. A switch's branches add one after another, the lowest index
   first. A tangent map's additions are summed from -0, that sum one addition.
   An iterate apart tests its stop, which adds [x / 2], at its init and after
   each trip: those over 2 run two trips, those under 0 none, the others one. *)
let lane_adds c x =
  let one y = [ s y ] and minus y = [ Nx.sub (s 1.) (s y) ] in
  let pair y = [ one y; minus y ] in
  let none = [ []; [] ] in
  let summed y = Nx.add (Nx.add (zero ()) (s y)) (Nx.sub (s 1.) (s y)) in
  let trips = if x > 2. then 2 else if x < 0. then 0 else 1 in
  let trip k ys = if trips >= k then ys else List.map (fun _ -> []) ys in
  let u = one (x /. 2.) in
  match c.body with
  | Direct | Jit_lane | Remat_lane | Root_lane -> pair x
  | Scan_lane -> pair x @ pair (2. *. x)
  | Apart -> (u :: trip 1 (pair x @ [ u ])) @ trip 2 (pair x @ [ u ])
  | Nested_apart ->
      let rows y = [ one y @ one (2. *. y); minus y @ minus (2. *. y) ] in
      trip 1 (rows x) @ trip 2 (rows x)
  | Together | Switch_shared -> pair x @ pair x
  | Switch_lane ->
      if x > 2. then none @ pair x @ pair x else pair x @ none @ none
  | Constant -> [ [ s 1e8 ]; minus x ]
  | Scan_jit -> pair 1e8 @ pair x @ pair 2e8 @ pair x
  | Pullback -> pair x @ if reverse c then pair x else []
  | Tangent -> pair x @ if differentiated c then [ [ summed x ] ] else []

let ordered t rows =
  let count = Array.fold_left (fun m r -> max m (Array.length r)) 0 rows in
  for d = 0 to count - 1 do
    Array.iter
      (fun r -> if d < Array.length r then List.iter (Total.add t) r.(d))
      rows
  done

let rows c lanes = Array.map (fun x -> Array.of_list (lane_adds c x)) lanes

(* Two orders the law tells apart: lane by lane, and each lane's additions
   summed from the identity, the lanes' sums then in turn. *)
let lane_major t c =
  Array.iter
    (fun x -> List.iter (List.iter (Total.add t)) (lane_adds c x))
    c.lanes

let from_identity t c =
  Array.iter
    (fun x ->
      let add r a = List.fold_left Nx.add r a in
      Total.add t (List.fold_left add (zero ()) (lane_adds c x)))
    c.lanes

(* A body under a mode: its total, and the code a case runs, each compiled
   function in it made once, so that it compiles once per number of lanes. *)
type program = {
  t : (float, Nx.float32_elt, Nx.host) Total.t;
  lane :
    (float, Nx.float32_elt, Nx.host) Nx.t ->
    (float, Nx.float32_elt, Nx.host) Nx.t;
  mapped : (float, Nx.float32_elt, Nx.host) Nx.t -> unit;
  alone : (float, Nx.float32_elt, Nx.host) Nx.t -> unit;
}

let make_program kind lmode =
  let t = Total.make () in
  let pair y =
    Total.add t y;
    Total.add t (Nx.sub (s 1.) y)
  in
  let jitted =
    lazy
      (Rune.jit' (fun x ->
           pair x;
           x))
  in
  let scaled =
    lazy
      (Rune.jit' (fun k ->
           pair (Nx.mul_s k 1e8);
           k))
  in
  let body x =
    match kind with
    | Direct ->
        pair x;
        x
    | Scan_lane ->
        fst
          (Rune.scan' ~init:x
             (fun y k ->
               pair (Nx.mul x k);
               (y, y))
             (v [| 1.; 2. |]))
    | Jit_lane -> Lazy.force jitted x
    | Remat_lane ->
        Rune.remat
          Nx.Ptree.(tensor @-> returns tensor)
          (fun x ->
            pair x;
            Nx.mul x x)
          x
    | Apart ->
        let trips =
          Nx.where
            (Nx.greater x (s 2.))
            (s 2.)
            (Nx.where (Nx.less x (s 0.)) (s 0.) (s 1.))
        in
        fst
          (Rune.iterate
             Nx.Ptree.(pair tensor tensor)
             ~max:2
             ~until:(fun (_, k) ->
               Total.add t (Nx.div_s x 2.);
               Nx.greater_equal k trips)
             (fun (y, k) ->
               pair x;
               (y, Nx.add k (s 1.)))
             (x, s 0.))
    | Nested_apart ->
        let trips =
          Nx.where
            (Nx.greater x (s 2.))
            (s 2.)
            (Nx.where (Nx.less x (s 0.)) (s 0.) (s 1.))
        in
        fst
          (Rune.iterate
             Nx.Ptree.(pair tensor tensor)
             ~max:2
             ~until:(fun (_, k) -> Nx.greater_equal k trips)
             (fun (y, k) ->
               ignore
                 (Rune.vmap'
                    (fun r ->
                      pair (Nx.mul x r);
                      r)
                    (v [| 1.; 2. |]));
               (y, Nx.add k (s 1.)))
             (x, s 0.))
    | Together ->
        fst
          (Rune.iterate
             Nx.Ptree.(pair tensor tensor)
             ~max:2
             ~until:(fun (_, k) -> Nx.greater_equal k (s 2.))
             (fun (y, k) ->
               pair x;
               (y, Nx.add k (s 1.)))
             (x, s 0.))
    | Switch_shared ->
        Rune.switch Nx.Ptree.tensor (Nx.scalar Nx.int32 1l)
          [
            (fun () -> x);
            (fun () ->
              pair x;
              pair x;
              Nx.neg x);
          ]
    | Constant ->
        Total.add t (s 1e8);
        Total.add t (Nx.sub (s 1.) x);
        x
    | Scan_jit ->
        fst
          (Rune.scan' ~init:x
             (fun y k ->
               ignore (Lazy.force scaled k);
               pair x;
               (y, y))
             (v [| 1.; 2. |]))
    | Switch_lane ->
        let i = Nx.cast Nx.int32 (Nx.greater x (s 2.)) in
        Rune.switch Nx.Ptree.tensor i
          [
            (fun () ->
              pair x;
              x);
            (fun () ->
              pair x;
              pair x;
              Nx.neg x);
          ]
    | Root_lane ->
        Rune.root Nx.Ptree.tensor
          ~residual:(fun y ->
            pair x;
            Nx.sub y x)
          (fun () ->
            pair x;
            Nx.add x (s 0.))
    | Pullback ->
        Rune.custom_vjp Nx.Ptree.tensor Nx.Ptree.tensor
          (fun x ->
            pair x;
            ( x,
              fun ct ->
                pair (Nx.mul ct x);
                ct ))
          x
    | Tangent ->
        Rune.custom_jvp Nx.Ptree.tensor Nx.Ptree.tensor
          (fun x ->
            pair x;
            ( Nx.mul x x,
              fun dx ->
                pair x;
                Nx.mul (Nx.mul_s x 2.) dx ))
          x
  in
  (* The transformation inside the map, and the one around it. *)
  let inside f =
    match lmode with
    | Map_of_jit -> Rune.jit' f
    | Map_of_grad | Map_grad_map ->
        fun x -> Rune.grad' (fun x -> Nx.sum (f x)) x
    | Map_of_jvp -> fun x -> snd (Rune.jvp' f x x)
    | Map_of_grad_of_jit ->
        let g = Rune.jit' f in
        fun x -> Rune.grad' (fun x -> Nx.sum (g x)) x
    | Map | Jit_of_map | Grad_of_map | Jvp_of_map | Map_of_map
    | Grad_of_jit_of_map ->
        f
  in
  let under f =
    match lmode with
    | Map | Map_of_map | Map_of_jit | Map_of_grad | Map_of_jvp | Map_grad_map
    | Map_of_grad_of_jit ->
        fun x -> ignore (f x)
    | Grad_of_jit_of_map ->
        let g = Rune.jit' f in
        fun x -> ignore (Rune.grad' (fun x -> Nx.sum (g x)) x)
    | Jit_of_map ->
        let g = Rune.jit' f in
        fun x -> ignore (g x)
    | Grad_of_map -> fun x -> ignore (Rune.grad' (fun x -> Nx.sum (f x)) x)
    | Jvp_of_map -> fun x -> ignore (Rune.jvp' f x x)
  in
  let inside_body = inside body in
  let mapped =
    match lmode with
    | Map_of_map -> under (Rune.vmap' (Rune.vmap' inside_body))
    | Map_grad_map ->
        (* The backward pass of each outer lane's inner map. *)
        under (Rune.vmap' (inside (Rune.vmap' body)))
    | _ -> under (Rune.vmap' inside_body)
  in
  { t; lane = body; mapped; alone = under inside_body }

let programs = Hashtbl.create 16

let program kind lmode =
  match Hashtbl.find_opt programs (kind, lmode) with
  | Some p -> p
  | None ->
      let p = make_program kind lmode in
      Hashtbl.add programs (kind, lmode) p;
      p

let law_in_turn c =
  List.iter
    (fun b -> cover (Format.asprintf "%a" pp_body b) (c.body = b))
    lane_bodies;
  List.iter
    (fun m -> cover (Format.asprintf "under %a" pp_lmode m) (c.lmode = m))
    lane_modes;
  let n = Array.length c.lanes in
  cover "no lane" (n = 0);
  cover "one lane" (n = 1);
  List.iter
    (fun m ->
      let msg k =
        Format.asprintf "under %a, two outer lanes of %s" pp_lmode m k
      in
      cover (msg "one") (c.lmode = m && n = 2);
      cover (msg "three") (c.lmode = m && n = 6))
    [ Map_of_map; Map_grad_map ];
  List.iter
    (fun e ->
      let on = edge n = Some e in
      List.iter
        (fun b ->
          cover (Format.asprintf "%a over %s" pp_body b e) (c.body = b && on))
        lane_bodies;
      List.iter
        (fun m ->
          cover
            (Format.asprintf "under %a over %s" pp_lmode m e)
            (c.lmode = m && on))
        lane_modes)
    edges;
  let ran k = Array.exists (fun x -> k (x > 2.)) c.lanes in
  cover "lanes held apart"
    ((c.body = Apart || c.body = Nested_apart || c.body = Switch_lane)
    && ran Fun.id && ran not);
  cover "a lane stopping at its init"
    (c.body = Apart && Array.exists (fun x -> x < 0.) c.lanes);
  let p = program c.body c.lmode in
  let t = p.t in
  let split = if n >= 2 && n mod 2 = 0 then 2 else 1 in
  let grid () = Nx.reshape [| split; n / split |] (v c.lanes) in
  let mapped () =
    match c.lmode with
    | Map_of_map | Map_grad_map -> p.mapped (grid ())
    | _ -> p.mapped (v c.lanes)
  in
  let collected f = bits (snd (Total.collect t ~init:(s c.start) f)) in
  let expected = collected (fun () -> ordered t (rows c c.lanes)) in
  cover "lane by lane rounds otherwise"
    (collected (fun () -> lane_major t c) <> expected);
  cover "a lane's sum from the identity rounds otherwise"
    (collected (fun () -> from_identity t c) <> expected);
  let before = Rune.evaluations () in
  equal bits_t expected (collected mapped);
  Rune_support.Compiled.here ();
  let compiled = Rune.evaluations () = before in
  cover "jit of vmap compiled" (c.lmode = Jit_of_map && compiled);
  if n = 1 then
    equal ~msg:"one lane, without the map" bits_t expected
      (collected (fun () -> p.alone (s c.lanes.(0))));
  (* A collect between two maps receives the inner map's lanes of its row. *)
  if c.lmode = Map_of_map then begin
    let per_row =
      Array.init split (fun r ->
          let row = Array.sub c.lanes (r * (n / split)) (n / split) in
          collected (fun () -> ordered t (rows c row)))
    in
    let between =
      Rune.vmap'
        (fun row ->
          snd
            (Total.collect t ~init:(s c.start) (fun () ->
                 ignore (Rune.vmap' p.lane row))))
        (grid ())
    in
    let each = Array.concat (Array.to_list (Array.map snd per_row)) in
    equal ~msg:"a collect between the maps" bits_t ([| split |], each)
      (bits between)
  end

(* A jit called again under a collect whose running value lies elsewhere than at
   its first call chains its additions as eagerly: the program takes the running
   value where the call finds it. *)
let test_jit_running () =
  Rune_support.Compiled.here ();
  let t = Total.make () in
  let g =
    Rune.jit' (fun x ->
        Total.add t (Nx.scalar f32 12.);
        Total.add t (Nx.place Nx.Host.on (Nx.scalar f32 12.));
        x)
  in
  let x = v [| 1. |] in
  let total f =
    snd
      (Total.collect t ~init:(Nx.scalar f32 1e8) (fun () ->
           f ();
           f ()))
  in
  let twelve () = Nx.scalar f32 12. in
  let eager () =
    Total.add t (twelve ());
    Total.add t (Nx.place Nx.Host.on (twelve ()))
  in
  equal bits_t (bits (total eager)) (bits (total (fun () -> ignore (g x))))

(* One jit called outside a map, under one, and outside again: each call adds in
   its own order, from 1 over [1e8; -1e8] at f32, which gives 0 eagerly and 1
   summed from the identity first. *)
let test_jit_mapped () =
  Rune_support.Compiled.here ();
  let t = Total.make () in
  let g =
    Rune.jit' (fun x ->
        Total.add t (Nx.mul_s x 1e8);
        Total.add t (Nx.mul_s x (-1e8));
        x)
  in
  let total f = bits (snd (Total.collect t ~init:(s 1.) f)) in
  let eager =
    total (fun () ->
        Total.add t (s 1e8);
        Total.add t (s (-1e8)))
  in
  let outside () = total (fun () -> ignore (g (s 1.))) in
  let mapped () = total (fun () -> ignore (Rune.vmap' g (v [| 1. |]))) in
  equal ~msg:"eager" bits_t (bits (s 0.)) eager;
  equal ~msg:"outside" bits_t eager (outside ());
  equal ~msg:"under a map" bits_t eager (mapped ());
  equal ~msg:"outside again" bits_t eager (outside ());
  equal ~msg:"under a map again" bits_t eager (mapped ())

(* A remat inside a map, under reverse mode: each lane adds [x] once, so over
   [1; 2] from 0 the total is 3. *)
let test_remat_mapped () =
  let t = Total.make () in
  let body x =
    Rune.grad'
      (fun x ->
        Nx.sum
          (Rune.remat
             Nx.Ptree.(tensor @-> returns tensor)
             (fun x ->
               Total.add t x;
               Nx.mul x x)
             x))
      x
  in
  let _, r =
    Total.collect t ~init:(s 0.) (fun () ->
        ignore (Rune.vmap' body (v [| 1.; 2. |])))
  in
  equal bits_t (bits (s 3.)) (bits r)

(* One jit under two maps, the collect around both and then between them: each
   lane adds [x] once, so over [[1; 2]; [3; 4]] the totals are 10, and 3 and 7
   for the outer lanes. *)
let test_jit_between_maps () =
  Rune_support.Compiled.here ();
  let t = Total.make () in
  let g =
    Rune.jit' (fun x ->
        Total.add t x;
        x)
  in
  let xs = Nx.reshape [| 2; 2 |] (v [| 1.; 2.; 3.; 4. |]) in
  let around () =
    snd
      (Total.collect t ~init:(s 0.) (fun () ->
           ignore (Rune.vmap' (Rune.vmap' g) xs)))
  in
  let between () =
    Rune.vmap'
      (fun row ->
        snd (Total.collect t ~init:(s 0.) (fun () -> ignore (Rune.vmap' g row))))
      xs
  in
  equal ~msg:"around" bits_t (bits (s 10.)) (bits (around ()));
  equal ~msg:"between" bits_t (bits (v [| 3.; 7. |])) (bits (between ()));
  equal ~msg:"around again" bits_t (bits (s 10.)) (bits (around ()))

(* A collect inside a differentiation holds its additions' tangents, as the same
   additions written out give them: from an init of no tangent, an addition's
   tangent of -0 stays -0. *)
let test_tangent_sign () =
  Rune_support.Compiled.here ();
  let t = Total.make () in
  let collected x =
    snd (Total.collect t ~init:(s 0.) (fun () -> Total.add t x))
  in
  let written x = Nx.add (s 0.) x in
  let tangent f = bits (snd (Rune.jvp' f (s 1.) (s (-0.)))) in
  equal ~msg:"eagerly" bits_t (tangent written) (tangent collected);
  equal ~msg:"under jit" bits_t (tangent written)
    (tangent (Rune.jit' collected))

(* A tangent map's additions are summed from -0 and that sum added as one
   addition, with or without a map around. From 0.1 over [7.25] the tangent
   map's [7.25] and [-6.25] added one after another round otherwise. *)
let test_tangent_summed () =
  let t = Total.make () in
  let pair x =
    Total.add t x;
    Total.add t (Nx.sub (s 1.) x)
  in
  let f =
    Rune.custom_jvp Nx.Ptree.tensor Nx.Ptree.tensor (fun x ->
        pair x;
        (Nx.mul x x, fun dx ->
           pair x;
           Nx.mul (Nx.mul_s x 2.) dx))
  in
  let x = s 7.25 in
  let expected =
    let _, sum =
      Total.collect t ~init:(s 0.1) (fun () ->
          pair x;
          Total.add t (Nx.add (Nx.add (zero ()) x) (Nx.sub (s 1.) x)))
    in
    bits sum
  in
  let collected g = bits (snd (Total.collect t ~init:(s 0.1) g)) in
  equal ~msg:"under grad" bits_t expected
    (collected (fun () -> ignore (Rune.grad' f x)));
  equal ~msg:"under jvp" bits_t expected
    (collected (fun () -> ignore (Rune.jvp' f x x)));
  equal ~msg:"under grad of a map of one lane" bits_t expected
    (collected (fun () ->
         ignore (Rune.grad' (fun x -> Nx.sum (Rune.vmap' f x)) (v [| 7.25 |]))))

(* A tangent map's additions of two shapes to one total: the one of another
   shape than the collect's [init] is refused, naming both. *)
let test_tangent_shapes () =
  let t = Total.make () in
  let f =
    Rune.custom_jvp Nx.Ptree.tensor Nx.Ptree.tensor (fun x ->
        (x, fun dx ->
           Total.add t (v [| 1.; 2.; 3. |]);
           Total.add t (s 1.);
           dx))
  in
  let refused d =
    invalid ~sub:"Rune.Total.add: shape [], where the total's init has [3]"
      (fun () -> Total.collect t ~init:(v [| 0.; 0.; 0. |]) d)
  in
  refused (fun () -> ignore (Rune.jvp' f (s 1.) (s 1.)));
  refused (fun () -> ignore (Rune.grad' f (s 1.)))

(* Totals every lane adds alike

   A collect inside a map whose additions are the same in every lane, as those
   of a block [Gᵀ G] of every lane's state [G] gathered with [Rune.lanes], holds
   one value: its running value has lanes only where its init or an addition
   depends on the lane, as a loop's carry does. Each construct adds the block
   to a private total ([Total]) or returns it to be summed as a value
   ([Value]). *)

type site = Scan | Iterate | Switch | Remat | Jit | Tangent
type kept = Total | Value

let sites = [ Scan; Iterate; Switch; Remat; Jit; Tangent ]

let site_name = function
  | Scan -> "scan"
  | Iterate -> "iterate"
  | Switch -> "switch"
  | Remat -> "remat"
  | Jit -> "jit"
  | Tangent -> "custom_jvp tangent map under jvp"

let tensor = Nx.Ptree.tensor
let pair = Nx.Ptree.(pair tensor tensor)

(* Rows [steps] of [k], for a scan or an iterate's state. *)
let rows ~steps ~k =
  Nx.reshape [| steps; k |]
    (Nx.div_s (Nx.cast f32 (Nx.arange Nx.int32 0 (steps * k) 1)) 7.)

let next w h x = Nx.tanh (Nx.add (Nx.mul h w) x)

(* Each lane's result from its direction [d] and its sum [g]. *)
let lane_result d h g =
  let d = Nx.reshape [| -1; 1 |] d in
  Nx.add (Nx.sum h) (Nx.sum (Nx.mul (Nx.matmul g d) d))

(* A map named [a], of lanes along the rows of its argument, where [site] adds
   [Gᵀ G] once per step, [steps] of them, each lane's state [G] after the step
   gathered over the lanes. *)
let alike site kept ~k ~steps =
  let a = Rune.axis () and t = Total.make () in
  let xs = rows ~steps ~k in
  let x0 = Nx.full f32 [| k |] 0.25 in
  let block h =
    let g = Rune.lanes a h in
    Nx.matmul (Nx.transpose g) g
  in
  let h0 = Nx.zeros f32 [| k |] and g0 = Nx.zeros f32 [| k; k |] in
  let collected f = Total.collect t ~init:g0 f in
  let mark =
    Rune.custom_jvp tensor Nx.Ptree.unit (fun _ ->
        ( (),
          fun dh ->
            if Option.is_some (Rune.lane_count a) then Total.add t (block dh) ))
  in
  let w = Nx.full f32 [| k |] 0.5 in
  let lane d =
    let step h = next d h x0 in
    let h, g =
      match (site, kept) with
      | Scan, Total ->
          let (h, _), g =
            collected (fun () ->
                Rune.scan'
                  (fun h x ->
                    let h = next d h x in
                    Total.add t (block h);
                    (h, h))
                  ~init:h0 xs)
          in
          (h, g)
      | Scan, Value ->
          let (h, g), _ =
            Rune.scan pair tensor tensor
              (fun (h, g) x ->
                let h = next d h x in
                ((h, Nx.add g (block h)), h))
              ~init:(h0, g0) xs
          in
          (h, g)
      | Iterate, Total ->
          let (h, _), g =
            collected (fun () ->
                Rune.iterate pair ~max:(max steps 1)
                  ~until:(fun (_, i) -> Nx.greater_equal_s i (Float.of_int steps))
                  (fun (h, i) ->
                    let h = step h in
                    Total.add t (block h);
                    (h, Nx.add_s i 1.))
                  (h0, Nx.scalar f32 0.))
          in
          (h, g)
      | Iterate, Value ->
          let (h, _), g =
            Rune.iterate
              (Nx.Ptree.pair pair tensor)
              ~max:(max steps 1)
              ~until:(fun ((_, i), _) -> Nx.greater_equal_s i (Float.of_int steps))
              (fun ((h, i), g) ->
                let h = step h in
                ((h, Nx.add_s i 1.), Nx.add g (block h)))
              ((h0, Nx.scalar f32 0.), g0)
          in
          (h, g)
      | Switch, Total ->
          collected (fun () ->
              Rune.switch tensor (Nx.scalar Nx.int32 0l)
                [
                  (fun () ->
                    let h = step h0 in
                    Total.add t (block h);
                    h);
                  (fun () -> h0);
                ])
      | Switch, Value ->
          let h, b =
            Rune.switch pair (Nx.scalar Nx.int32 0l)
              [
                (fun () ->
                  let h = step h0 in
                  (h, block h));
                (fun () -> (h0, g0));
              ]
          in
          (h, Nx.add g0 b)
      | Remat, Total ->
          collected (fun () ->
              Rune.remat
                Nx.Ptree.(tensor @-> returns tensor)
                (fun h ->
                  let h = step h in
                  Total.add t (block h);
                  h)
                h0)
      | Remat, Value ->
          let h, b =
            Rune.remat
              Nx.Ptree.(tensor @-> returns (pair tensor tensor))
              (fun h ->
                let h = step h in
                (h, block h))
              h0
          in
          (h, Nx.add g0 b)
      | Jit, Total ->
          collected (fun () ->
              Rune.jit
                Nx.Ptree.(pair tensor tensor @-> returns tensor)
                (fun (d, h) ->
                  let h = next d h x0 in
                  Total.add t (block h);
                  h)
                (d, h0))
      | Jit, Value ->
          let h, b =
            Rune.jit
              Nx.Ptree.(pair tensor tensor @-> returns (pair tensor tensor))
              (fun (d, h) ->
                let h = next d h x0 in
                (h, block h))
              (d, h0)
          in
          (h, Nx.add g0 b)
      | Tangent, Total ->
          let run w =
            fst
              (Rune.scan'
                 (fun h x ->
                   let h = next w h x in
                   mark h;
                   (h, h))
                 ~init:h0 xs)
          in
          let (_, dh), g = collected (fun () -> Rune.jvp' run w d) in
          (dh, g)
      | Tangent, Value ->
          (* [h' = tanh (h w + x)] and its tangent along [d],
             [(1 - h'²) (dh w + h d)]. *)
          let ((_, dh), g), _ =
            Rune.scan
              (Nx.Ptree.pair pair tensor)
              tensor tensor
              (fun ((h, dh), g) x ->
                let h' = next w h x in
                let dh =
                  Nx.mul
                    (Nx.sub (Nx.ones_like h') (Nx.mul h' h'))
                    (Nx.add (Nx.mul dh w) (Nx.mul h d))
                in
                (((h', dh), Nx.add g (block dh)), h'))
              ~init:((h0, h0), g0) xs
          in
          (dh, g)
    in
    lane_result d h g
  in
  Rune.vmap' ~axis:a lane

(* [n] directions of [k]. *)
let directions ~n ~k =
  Nx.div_s
    (Nx.cast f32 (Nx.reshape [| n; k |] (Nx.arange Nx.int32 0 (n * k) 1)))
    (Float.of_int (n * k))

let close ?msg tol want got =
  equal ?msg (array (float tol)) (Nx.to_array want) (Nx.to_array got)

(* Each lane's result is the summed value's: bit for bit eagerly, within float32
   rounding compiled, and under the tangent map, whose tangent is computed in
   another order, within float32 rounding. Over a scan of no row too. *)
type alike_case = { site : site; lanes : int; steps : int }

let alike_cases =
  List.concat_map
    (fun site ->
      List.concat_map
        (fun lanes ->
          List.map (fun steps -> { site; lanes; steps }) [ 0; 2 ])
        [ 0; 1; 3 ])
    sites

let alike_name c =
  Printf.sprintf "%s, %d lanes, %d steps" (site_name c.site) c.lanes c.steps

(* A custom rule's tangent map sums its additions from the identity and adds
   that sum once, so its rounding is the summed value's only within a bound. *)
let alike_call c =
  Batch.call Nx.Ptree.tensor
    (directions ~n:c.lanes ~k:3)
    Nx.Ptree.tensor
    (alike c.site Total ~k:3 ~steps:c.steps)
    Fun.id

(* The cases compiled several to a program, each compiled result its own. *)
let alike_rows = Batch.table ~per:8 alike_call alike_cases

let law_alike (c, compiled) =
  Rune_support.Compiled.here ();
  let ds = directions ~n:c.lanes ~k:3 in
  let f kept = alike c.site kept ~k:3 ~steps:c.steps in
  let want = f Value ds in
  if c.site = Tangent then close 1e-5 want (f Total ds)
  else equal ~msg:"eager" bits_t (bits want) (bits (f Total ds));
  close 1e-5 want (compiled ())

(* Under a differentiation around the map, a collect inside it receives its
   additions' tangents too: its derivative is the summed value's. *)
let test_alike_derivatives () =
  Rune_support.Compiled.here ();
  let ds = directions ~n:3 ~k:3 in
  List.iter
    (fun site ->
      let f kept s = Nx.sum (alike site kept ~k:3 ~steps:2 (Nx.mul ds s)) in
      let s = Nx.scalar f32 0.75 and ds' = Nx.scalar f32 1. in
      let msg = site_name site in
      let y, dy = Rune.jvp' (f Value) s ds' in
      let y', dy' = Rune.jvp' (f Total) s ds' in
      close ~msg 1e-5 y y';
      close ~msg:(msg ^ " jvp") 1e-5 dy dy';
      close ~msg 1e-5 (Rune.grad' (f Value) s) (Rune.grad' (f Total) s))
    [ Scan; Iterate; Switch; Remat; Jit ]

(* The bytes a compiled map plans for a [[k; k]] total every lane adds alike are
   at most one [[k; k]] value more than the summed value's, at [k = 256] lanes,
   where a total held per lane is [k] times its size. *)
let test_alike_footprint () =
  let k = 256 and steps = 2 in
  let ds = directions ~n:k ~k in
  let s = Nx.Ptree.(tensor @-> returns tensor) in
  let on_host (r, _) = Rig.equal r Rig.host in
  Rune_support.Compiled.here ();
  let bytes site kept =
    snd (List.find on_host (Rune.footprint s (alike site kept ~k ~steps) ds))
  in
  let one = 4 * k * k in
  List.iter
    (fun site ->
      let value = bytes site Value and total = bytes site Total in
      at_most
        ~msg:
          (Printf.sprintf "%s: bytes planned with a total, against %d summed"
             (site_name site) value)
        int ~than:(value + one) total)
    sites

(* Nested maps: an inner map's total of blocks gathered over the inner lanes is
   one value in each outer lane, and laned over the outer lanes alone. *)
let nested kept ~k ~inner =
  let b = Rune.axis () and t = Total.make () in
  let block h =
    let g = Rune.lanes b h in
    Nx.matmul (Nx.transpose g) g
  in
  let xs = rows ~steps:2 ~k in
  let g0 = Nx.zeros f32 [| k; k |] and h0 = Nx.zeros f32 [| k |] in
  let lane d e =
    let w = Nx.mul d e in
    let h, g =
      match kept with
      | Total ->
          let (h, _), g =
            Total.collect t ~init:g0 (fun () ->
                Rune.scan'
                  (fun h x ->
                    let h = next w h x in
                    Total.add t (block h);
                    (h, h))
                  ~init:h0 xs)
          in
          (h, g)
      | Value ->
          let (h, g), _ =
            Rune.scan pair tensor tensor
              (fun (h, g) x ->
                let h = next w h x in
                ((h, Nx.add g (block h)), h))
              ~init:(h0, g0) xs
          in
          (h, g)
    in
    lane_result w h g
  in
  let es = directions ~n:inner ~k in
  fun ds ->
    Rune.vmap' (fun d -> Rune.vmap' ~axis:b (fun e -> lane d e) es) ds

let test_alike_nested () =
  let k = 3 and outer = 2 and inner = 3 in
  let ds = Nx.add_s (directions ~n:outer ~k) 1. in
  let f kept = nested kept ~k ~inner in
  equal bits_t (bits (f Value ds)) (bits (f Total ds));
  let k = 64 and outer = 4 and inner = 32 in
  let ds = directions ~n:outer ~k in
  let s = Nx.Ptree.(tensor @-> returns tensor) in
  let on_host (r, _) = Rig.equal r Rig.host in
  Rune_support.Compiled.here ();
  let bytes kept =
    snd (List.find on_host (Rune.footprint s (nested kept ~k ~inner) ds))
  in
  let value = bytes Value in
  at_most
    ~msg:(Printf.sprintf "bytes planned with a total, against %d summed" value)
    int
    ~than:(value + (4 * outer * k * k))
    (bytes Total)

(* A total whose additions depend on the lane

   Each lane's total is what the lane's code gives run alone: the sum of the
   outer products of a carry that gains lanes only on the step after its first,
   of a value a callback computes, or both kinds added to one total beside an
   addition every lane makes alike. *)

type dependent =
  | Gained
  | Called
  | Mixed
  | Stopped
  | Branched
  | Rematted
  | Jitted
  | Tangent_mapped
  | Switched
  | Custom_primal
  | Custom_tangent

let dependents =
  [
    Gained;
    Called;
    Mixed;
    Stopped;
    Branched;
    Rematted;
    Jitted;
    Tangent_mapped;
    Switched;
    Custom_primal;
    Custom_tangent;
  ]

let dependent_name = function
  | Gained -> "a carry that gains lanes"
  | Called -> "a callback's value"
  | Mixed -> "beside an addition every lane makes alike"
  | Stopped -> "alike additions of an iterate whose lanes stop apart"
  | Branched -> "alike additions of a switch whose lanes take different branches"
  | Rematted -> "a remat's addition that gives lanes"
  | Jitted -> "a jit's addition that gives lanes"
  | Tangent_mapped -> "a custom rule's tangent map's addition that gives lanes"
  | Switched -> "one branch's addition that gives lanes, the other's alike"
  | Custom_primal -> "a custom rule's primal's addition that gives lanes"
  | Custom_tangent ->
      "a custom rule's tangent map's addition that gives lanes, under a \
       differentiation around the map"

let outer h = Nx.mul (Nx.reshape [| -1; 1 |] h) (Nx.reshape [| 1; -1 |] h)

let squared =
  Rune.callback
    Nx.Ptree.(tensor @-> returns tensor)
    ~like:(Nx.zeros f32 [| 2 |])
    (fun h -> Nx.mul h h)

(* [h] through a construct of [kind] that adds [outer h] to [t], where [kind]
   names one; [h] itself otherwise. *)
let through t kind h =
  let added h =
    Total.add t (outer h);
    Nx.mul_s h 0.5
  in
  match kind with
  | Rematted -> Rune.remat Nx.Ptree.(tensor @-> returns tensor) added h
  | Jitted -> Rune.jit Nx.Ptree.(tensor @-> returns tensor) added h
  | Tangent_mapped ->
      let f =
        Rune.custom_jvp tensor tensor (fun h ->
            (Nx.mul_s h 0.5, fun dh -> added dh))
      in
      snd (Rune.jvp' f h h)
  | Switched ->
      Rune.switch tensor (Nx.scalar Nx.int32 0l)
        [
          (fun () -> added h);
          (fun () ->
            Total.add t (Nx.ones f32 [| 2; 2 |]);
            h);
        ]
  | Custom_primal ->
      Rune.custom_jvp tensor tensor
        (fun h -> (added h, fun dh -> Nx.mul_s dh 0.5))
        h
  | Custom_tangent ->
      Rune.custom_jvp tensor tensor
        (fun h -> (Nx.mul_s h 0.5, fun dh -> added dh))
        h
  | Gained | Called | Mixed | Stopped | Branched -> h

(* Each lane's sum and carry over [steps] rows. With [d] at 0.5 above
   {!directions} of three lanes, an iterate that stops once its sum reaches 2.4
   runs 3, 2 and 1 steps, and a switch on a sum above 1.5 takes branches 0, 1
   and 1. A construct the kind names adds once before the scan, its sum one
   value, and on each step. *)
let dependent kind ~steps d =
  let t = Total.make () in
  let xs = rows ~steps ~k:2 in
  let (c, _), g =
    Total.collect t ~init:(Nx.zeros f32 [| 2; 2 |]) (fun () ->
        let d = through t kind d in
        Rune.scan'
          (fun c x ->
            let by =
              match kind with
              | Gained ->
                  Total.add t (outer c);
                  d
              | Called ->
                  Total.add t (outer (squared (Nx.mul d x)));
                  d
              | Mixed ->
                  Total.add t (outer x);
                  Total.add t (outer c);
                  d
              | Stopped ->
                  Rune.iterate' ~max:4
                    ~until:(fun u -> Nx.greater_equal_s (Nx.sum u) 2.4)
                    (fun u ->
                      Total.add t (outer x);
                      Nx.add u d)
                    (Nx.zeros f32 [| 2 |])
              | Branched ->
                  let i = Nx.cast Nx.int32 (Nx.greater_s (Nx.sum d) 1.5) in
                  Rune.switch tensor i
                    [
                      (fun () ->
                        Total.add t (outer x);
                        d);
                      (fun () ->
                        Total.add t (outer (Nx.mul_s x 2.));
                        Total.add t (outer x);
                        Nx.mul_s d 2.);
                    ]
              | Rematted | Jitted | Tangent_mapped | Switched | Custom_primal
              | Custom_tangent ->
                  through t kind (Nx.add d c)
            in
            (Nx.add c by, c))
          ~init:(Nx.zeros f32 [| 2 |]) xs)
  in
  Nx.concatenate ~axis:0 [ Nx.reshape [| -1 |] g; c ]

type dep_case = { kind : dependent; lanes : int; steps : int }

let dep_product kinds steps =
  List.concat_map
    (fun kind ->
      List.concat_map
        (fun lanes -> List.map (fun steps -> { kind; lanes; steps }) steps)
        [ 0; 1; 3 ])
    kinds

let dep_cases = dep_product dependents [ 0; 1; 3 ]

let dep_name c =
  Printf.sprintf "%s, %d lanes, %d steps" (dependent_name c.kind) c.lanes
    c.steps

(* Each lane's [f] stacked, [f]'s results being of [width] elements. *)
let stacked ~width f ds =
  let n = (Nx.shape ds).(0) in
  if n = 0 then Nx.zeros f32 (Array.append [| 0 |] width)
  else Nx.stack ~axis:0 (List.init n (fun r -> f (Nx.get [ r ] ds)))

let dep_lanes c = Nx.add_s (directions ~n:c.lanes ~k:2) 0.5

let dep_call c =
  Batch.call Nx.Ptree.tensor (dep_lanes c) Nx.Ptree.tensor
    (Rune.vmap' (dependent c.kind ~steps:c.steps))
    Fun.id

(* The cases compiled several to a program, each compiled result its own. A
   callback's cases compile alone: a program holding a callback is evaluated
   around it, which a batch refuses. *)
let dep_rows =
  let called c = c.kind = Called in
  let batched =
    Batch.table ~per:8 dep_call (List.filter (Fun.negate called) dep_cases)
  in
  List.map
    (fun c ->
      if called c then
        let f = dependent c.kind ~steps:c.steps in
        (c, fun () -> Rune.jit' (Rune.vmap' f) (dep_lanes c))
      else (c, List.assq c batched))
    dep_cases

let law_dependent (c, compiled) =
  Rune_support.Compiled.here ();
  let ds = dep_lanes c in
  let f = dependent c.kind ~steps:c.steps in
  let each = stacked ~width:[| 6 |] f ds in
  equal ~msg:"eager" bits_t (bits each) (bits (Rune.vmap' f ds));
  close 1e-5 each (compiled ())

(* Kinds whose gaining addition a differentiation around the map reaches: a
   remat's, a jit's, a switch's, a custom rule's primal and tangent map. *)
let differentiated_cases =
  dep_product [ Rematted; Jitted; Switched; Custom_primal; Custom_tangent ]
    [ 0; 2 ]

(* Under a differentiation around the map, each lane's tangents and
   gradients, a collect inside it receiving tangents too. *)
let law_dependent_derivatives c =
  Rune_support.Compiled.here ();
  let ds = Nx.add_s (directions ~n:c.lanes ~k:2) 0.5 in
  let dds = Nx.add_s (Nx.mul_s ds 0.25) 0.125 in
  let f = dependent c.kind ~steps:c.steps in
  let loss d = Nx.sum (f d) in
  let tangent d dd = snd (Rune.jvp' f d dd) in
  let n = c.lanes in
  let each_tangent =
    if n = 0 then Nx.zeros f32 [| 0; 6 |]
    else
      Nx.stack ~axis:0
        (List.init n (fun r -> tangent (Nx.get [ r ] ds) (Nx.get [ r ] dds)))
  in
  close ~msg:"jvp" 1e-5 each_tangent (snd (Rune.jvp' (Rune.vmap' f) ds dds));
  (* Reverse mode refuses a tangent map's addition to a total. *)
  if c.kind <> Custom_tangent then
    close ~msg:"grad" 1e-5
      (stacked ~width:[| 2 |] (Rune.grad' loss) ds)
      (Rune.grad' (fun ds -> Nx.sum (Rune.vmap' f ds)) ds)

(* A total added at [[2; 2]] with lanes and at [[2; 2; 2]] without, with no
   collect open, under a map of two lanes: two sums that a laned running value
   and one without lanes would hold at one shape. *)
let test_colliding_sums () =
  Rune_support.Compiled.here ();
  let t = Total.make () in
  let xs = rows ~steps:2 ~k:2 in
  let f d =
    fst
      (Rune.scan'
         (fun c x ->
           Total.add t (outer c);
           Total.add t (Nx.zeros f32 [| 2; 2; 2 |]);
           (Nx.add c (Nx.mul d x), c))
         ~init:(Nx.zeros f32 [| 2 |]) xs)
  in
  let ds = directions ~n:2 ~k:2 in
  let each = Nx.stack ~axis:0 [ f (Nx.get [ 0 ] ds); f (Nx.get [ 1 ] ds) ] in
  equal bits_t (bits each) (bits (Rune.vmap' f ds));
  close ~msg:"jit around" 1e-6 each (Rune.jit' (Rune.vmap' f) ds);
  close ~msg:"jit inside" 1e-6 each (Rune.vmap' (Rune.jit' f) ds)

(* Two sums of one total in one construct, with no collect open: one at
   [[2; 2]] that an addition gives lanes, beside one at [[2; 2; 2]] every lane
   makes alike, the shape of the first's running value with lanes. *)
let test_meeting_sums () =
  Rune_support.Compiled.here ();
  let t = Total.make () in
  let both h =
    Total.add t (outer h);
    Total.add t (Nx.zeros f32 [| 2; 2; 2 |]);
    Nx.mul_s h 0.5
  in
  let sites =
    [
      ("remat", fun d -> Rune.remat Nx.Ptree.(tensor @-> returns tensor) both d);
      ("jit", fun d -> Rune.jit Nx.Ptree.(tensor @-> returns tensor) both d);
      ( "switch",
        fun d ->
          Rune.switch tensor (Nx.scalar Nx.int32 0l)
            [ (fun () -> both d); (fun () -> d) ] );
      ( "tangent map",
        fun d ->
          let f =
            Rune.custom_jvp tensor tensor (fun h ->
                (Nx.mul_s h 0.5, fun dh -> both dh))
          in
          snd (Rune.jvp' f d d) );
    ]
  in
  let ds = directions ~n:2 ~k:2 in
  List.iter
    (fun (msg, f) ->
      let each = Nx.stack ~axis:0 [ f (Nx.get [ 0 ] ds); f (Nx.get [ 1 ] ds) ] in
      equal ~msg bits_t (bits each) (bits (Rune.vmap' f ds));
      close ~msg:(msg ^ ", jit around") 1e-6 each
        (Rune.jit' (Rune.vmap' f) ds);
      close ~msg:(msg ^ ", jit inside") 1e-6 each
        (Rune.vmap' (Rune.jit' f) ds))
    sites

let () =
  exit
    (run "rune total"
       [
         test "collect sums each addition once" test_collect;
         test "the innermost scope of a total" test_same_total;
         test "a scope inside a jit" test_scope_in_jit;
         prop "jit adds what eager adds" additions law_additions;
         cases
           ~id:(fun (name, _, _) -> name)
           "jit adds what eager adds, by constant scales" constant_scales
           law_constant_scales;
         test "a jit that raises adds nothing" test_raising_jit;
         test "a jit traced with no collect open adds inside one"
           test_collect_after_none;
         test "an addition of another shape raises" test_shape_refused;
         test "a top-level total serves every set" test_sets;
         test "an addition on another set raises" test_set_refused;
         test "an exception passes through collect" test_raises;
         test "a construct whose delivery raises delivers nothing"
           test_delivery_raises;
         test "a jit adds once per call" test_jit_scope;
         prop ~examples:chained_examples
           "additions chain wherever they are made" chained law_chained;
         test "a jit takes the running value where it lies" test_jit_running;
         test "a jit adds in the order of each call's place" test_jit_mapped;
         test "a total's tangent keeps its sign" test_tangent_sign;
         test "a tangent map's additions are one sum from -0"
           test_tangent_summed;
         test "a tangent map's addition of another shape raises"
           test_tangent_shapes;
         test "a remat under a map adds once under reverse mode"
           test_remat_mapped;
         test "a jit adds once under maps a collect lies between"
           test_jit_between_maps;
         prop ~examples:in_turn_examples "a map's lanes add in turn" in_turn
           law_in_turn;
         cases
           ~id:(fun (c, _) -> alike_name c)
           "a total every lane adds alike is the summed value" alike_rows
           law_alike;
         test "a total every lane adds alike, differentiated"
           test_alike_derivatives;
         test "a total every lane adds alike holds one value"
           test_alike_footprint;
         test "a total every inner lane adds alike, in nested maps"
           test_alike_nested;
         cases
           ~id:(fun (c, _) -> dep_name c)
           "a total that depends on the lane is each lane's" dep_rows
           law_dependent;
         cases ~id:dep_name
           "a total that depends on the lane, differentiated around the map"
           differentiated_cases law_dependent_derivatives;
         test "sums of one total that would meet at one shape"
           test_colliding_sums;
         test "a sum given lanes beside one at its laned shape"
           test_meeting_sums;
       ])
