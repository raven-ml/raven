(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Rune.Probe: what a collect receives, under every construct and
   transformation, against the emits a sequential run makes. *)

open Windtrap
open Rune_support
open Rune_support.Operand
open Compose
open Rune_support.Witness
module T = Nx.Ptree
module D = Nx.Dtype
module Probe = Rune.Probe

let f64 = Nx.float64
let vec xs = Nx.create f64 [| Array.length xs |] xs

(* Offers *)

(* A probe of a site's tag, which the tests number in the order of their emits,
   beside a value. *)
let tagged () = T.(pair tensor tensor)
let tag k = Nx.scalar Nx.int32 (Int32.of_int k)

(* An offer as its tag, the same in every row, and its value's bits. *)
let seen (type s) ((t, x) : _ * (float, s, _) Nx.t) =
  let tags = Array.map Int32.to_int (Nx.to_array t) in
  let k = if tags = [||] then -1 else tags.(0) in
  if Array.exists (( <> ) k) tags then failf "an offer of two sites: %d" k;
  (k, bits x)

let offers_t = list (pair int bits_t)

(* The offer of the site [k] whose executions gave [rows], in order. *)
let offer k rows = (k, bits (Nx.stack ~axis:0 rows))

(* The outcome of [f ()] and the offers to [p] it made. The raises the tests
   expect, an [Invalid_argument] or [Exit], are outcomes; any other passes on,
   so that a collect hides no failure, windtrap's timeout among them. *)
let collected p f =
  let r, offers = Probe.collect p f in
  let r =
    match r with
    | Ok v -> Value v
    | Error (((Invalid_argument _ | Exit) as e), _) ->
        Raised (Printexc.to_string e)
    | Error (e, bt) -> Printexc.raise_with_backtrace e bt
  in
  (r, List.map seen offers)

(* The offers to [p] of [f ()], which must return. *)
let offers p f =
  match collected p f with
  | Value _, offers -> offers
  | Raised m, _ -> failf "the call raised %s" m

let invalid ~msg ~sub f = raises_match ~msg (Exn.invalid_arg ~sub) f

(* Eager emits *)

let test_closed () =
  let p = Probe.make (tagged ()) and q = Probe.make (tagged ()) in
  let x = vec [| 1.; 2. |] in
  Probe.emit p (tag 0, x);
  equal ~msg:"another probe's collect" offers_t []
    (offers q (fun () -> Probe.emit p (tag 0, x)));
  equal ~msg:"a collect after the emit" offers_t [] (offers p ignore)

let test_eager () =
  let p = Probe.make (tagged ()) in
  let x = vec [| 1.; Float.nan |] and s = Nx.scalar f64 (-0.) in
  let e = Nx.zeros f64 [| 0; 2 |] in
  let r, got =
    collected p (fun () ->
        Probe.emit p (tag 0, x);
        Probe.emit p (tag 1, s);
        Probe.emit p (tag 2, e);
        3)
  in
  equal ~msg:"result" (outcome_t int) (Value 3) r;
  equal ~msg:"one row each" offers_t
    [ offer 0 [ x ]; offer 1 [ s ]; offer 2 [ e ] ]
    got

let test_nested () =
  let p = Probe.make (tagged ()) in
  let x = vec [| 1. |] in
  let inner = ref [] in
  let outer =
    offers p (fun () ->
        Probe.emit p (tag 0, x);
        inner := offers p (fun () -> Probe.emit p (tag 1, x));
        Probe.emit p (tag 2, x))
  in
  equal ~msg:"inner" offers_t [ offer 1 [ x ] ] !inner;
  equal ~msg:"outer" offers_t [ offer 0 [ x ]; offer 2 [ x ] ] outer

let test_raise () =
  let p = Probe.make (tagged ()) in
  let x = vec [| 1. |] in
  let r, got =
    collected p (fun () ->
        Probe.emit p (tag 0, x);
        invalid_arg "stop")
  in
  equal ~msg:"outcome" (outcome_t pass) (Raised "Invalid_argument(\"stop\")") r;
  equal ~msg:"offers" offers_t [ offer 0 [ x ] ] got

(* The runtime's asynchronous exceptions pass through a collect, raised directly
   as the runtime would, with the backtrace of their raise, whose first slot is
   the raise's line. The test catches them itself: windtrap ends its worker on
   Out_of_memory and Sys.Break. *)
let test_async () =
  let p = Probe.make (tagged ()) in
  let x = vec [| 1. |] in
  let raised = ref 0 in
  let through e =
    raised_at e (fun () ->
        Probe.collect p (fun () ->
            Probe.emit p (tag 0, x);
            raised := __LINE__ + 1;
            if Sys.opaque_identity true then raise e))
  in
  List.iter
    (fun e ->
      let at = through e in
      equal ~msg:(Printexc.to_string e) site_t
        (Some ("test_probe.ml", !raised))
        at)
    [ Out_of_memory; Stack_overflow; Sys.Break ]

(* Scans *)

(* Rows of [s] at [dt], [n] of them, a scan over them emitting at two sites each
   step. A case draws the values of one of a few forms, each a dtype, a row's
   shape, a number of rows and a view, so that the compiled modes compile each
   form once: [runs] makes their probes and compiled functions at the form's
   first case. *)
type scan =
  | Scan : {
      dt : (float, 's) Nx.dtype;
      s : int array;
      n : int;
      view : view;
      runs :
        ((float, 's, Nx.host) Nx.t -> (string * (int * offer) list) list) Lazy.t;
    }
      -> scan

and offer = int array * int64 array

(* A step emitting its carry at site 0 and its row's square at site 1. *)
let step p c r =
  Probe.emit p (tag 0, c);
  let y = Nx.mul r r in
  Probe.emit p (tag 1, y);
  (Nx.add c r, y)

let scanned p xs =
  let row = Array.sub (Nx.shape xs) 1 (Nx.ndim xs - 1) in
  let c, ys =
    Rune.scan T.tensor T.tensor T.tensor (step p)
      ~init:(Nx.zeros (Nx.dtype xs) row)
      xs
  in
  Nx.add (Nx.sum c) (Nx.sum ys)

(* The modes that compile, each over a probe and a compiled function of its own,
   made once. *)
let compiled_runs () =
  let mode name build =
    let p = Probe.make (tagged ()) in
    (name, p, build (scanned p))
  in
  let modes =
    [
      mode "jit" (fun f -> Rune.jit' f);
      mode "jit of grad" (fun f -> Rune.jit' (Rune.grad' f));
      mode "grad of jit" (fun f -> Rune.grad' (Rune.jit' f));
    ]
  in
  fun xs ->
    List.map
      (fun (name, p, g) -> (name, offers p (fun () -> ignore (g xs))))
      modes

let form dt s n view = Scan { dt; s; n; view; runs = lazy (compiled_runs ()) }

(* Rows of rank 0, 1 and 2 and zero-size ones, at both float dtypes: how many
   rows a step offers does not depend on its row's extent. *)
let scan_forms =
  [|
    form Nx.float32 [||] 0 Plain;
    form f64 [||] 3 Flipped;
    form Nx.float32 [| 0 |] 2 Strided;
    form f64 [| 0 |] 0 Broadcast;
    form Nx.float32 [| 3 |] 1 Plain;
    form f64 [| 3 |] 3 Strided;
    form Nx.float32 [| 2; 3 |] 2 Broadcast;
    form f64 [| 2; 3 |] 1 Flipped;
  |]

let shape_of (Scan c) = Array.append [| c.n |] c.s

let size_of (Scan c as f) = storage c.view (shape_of f)

let pp_form ppf (Scan c) =
  Format.fprintf ppf "%a %d rows of %a, %a" Nx.pp_dtype c.dt c.n pp_shape c.s
    pp_view c.view

let scans =
  let open Gen in
  (let* i = int_range 0 (Array.length scan_forms - 1) in
   let+ values = elements (size_of scan_forms.(i)) in
   (i, values))
  |> with_pp (fun ppf (i, _) -> pp_form ppf scan_forms.(i))

(* Each form, so that every run compiles them all. *)
let scan_examples =
  List.init (Array.length scan_forms) (fun i ->
      let m = Array.length pool in
      ( i,
        Array.init
          (size_of scan_forms.(i))
          (fun k -> pool.(((k * 3) + i) mod m)) ))

(* The emits of the scan's steps written out. *)
let scan_offers xs =
  let n = (Nx.shape xs).(0) in
  if n = 0 then []
  else
    let row = Array.sub (Nx.shape xs) 1 (Nx.ndim xs - 1) in
    let c = ref (Nx.zeros (Nx.dtype xs) row) and cs = ref [] and ys = ref [] in
    for k = 0 to n - 1 do
      let r = Nx.get [ k ] xs in
      cs := !c :: !cs;
      ys := Nx.mul r r :: !ys;
      c := Nx.add !c r
    done;
    [ offer 0 (List.rev !cs); offer 1 (List.rev !ys) ]

(* Each way of running [f] that runs its primal once, and compiles nothing. *)
type mode = {
  name : string;
  run :
    's.
    ((float, 's, Nx.host) Nx.t -> (float, 's, Nx.host) Nx.t) ->
    (float, 's, Nx.host) Nx.t ->
    unit;
}

let modes =
  [
    { name = "eager"; run = (fun f x -> ignore (f x)) };
    { name = "jvp"; run = (fun f x -> ignore (Rune.jvp' f x x)) };
    { name = "grad"; run = (fun f x -> ignore (Rune.grad' f x)) };
    {
      name = "vjp and its pullback";
      run =
        (fun f x ->
          let y, pb = Rune.vjp' f x in
          ignore (pb (Nx.ones_like y)));
    };
    {
      name = "grad of a remat";
      run =
        (fun f x ->
          ignore (Rune.grad' (Rune.remat T.(tensor @-> returns tensor) f) x));
    };
    {
      name = "a map of one lane";
      run =
        (fun f x ->
          ignore
            (Rune.vmap' f (Nx.reshape (Array.append [| 1 |] (Nx.shape x)) x)));
    };
  ]

let law_scan_form (Scan c as f) values =
  cover "no row" (c.n = 0);
  cover "several rows" (c.n > 1);
  cover "zero-size rows" (numel c.s = 0 && c.n > 0);
  let xs = make c.dt (shape_of f) ({ view = c.view; values } : operand) in
  let expected = scan_offers xs in
  List.iter
    (fun (name, got) -> equal ~msg:name offers_t expected got)
    (Lazy.force c.runs xs)

let law_scan (i, values) =
  Rune_support.Compiled.here ();
  law_scan_form scan_forms.(i) values

(* Rows of [s] at [dt], [n] of them, drawn for the modes that compile nothing: a
   row of rank 0, 1 or 2 or a zero-size one. *)
type drawn_scan =
  | Drawn_scan : {
      dt : (float, 's) Nx.dtype;
      s : int array;
      n : int;
      xs : operand;
    }
      -> drawn_scan

let drawn_scans =
  let open Gen in
  (let* s = of_list ~pp:pp_shape [ [||]; [| 0 |]; [| 3 |]; [| 2; 3 |] ] in
   let* n = int_range 0 3 in
   let* xs = operand (Array.append [| n |] s) in
   let+ (D.Any dt) = of_list [ D.Any Nx.float32; Any f64 ] in
   match D.kind dt with
   | Float -> Drawn_scan { dt; s; n; xs }
   | _ -> assert false)
  |> with_pp (fun ppf (Drawn_scan c) ->
      Format.fprintf ppf "%a %d rows of %a" Nx.pp_dtype c.dt c.n pp_shape c.s)

let law_drawn_scan (Drawn_scan c) =
  cover "no row" (c.n = 0);
  cover "several rows" (c.n > 1);
  cover "zero-size rows" (numel c.s = 0 && c.n > 0);
  let xs = make c.dt (Array.append [| c.n |] c.s) c.xs in
  let expected = scan_offers xs in
  List.iter
    (fun m ->
      let p = Probe.make (tagged ()) in
      equal ~msg:m.name offers_t expected
        (offers p (fun () -> m.run (scanned p) xs)))
    modes

(* [f] under jit, which runs evaluated: on the host, as a program that both
   emits and checks. *)
let evaluated f =
  let g = Rune.jit' f in
  fun x -> Compiled.evaluated (fun () -> g x)

let test_scan_raise () =
  let p = Probe.make (tagged ()) in
  let xs = vec [| 1.; 2.; Float.nan; 4. |] in
  let f c r =
    Probe.emit p (tag 0, r);
    Nx.check T.tensor (Nx.logical_not (Nx.isnan r)) r (fun _ _ -> Exit);
    Probe.emit p (tag 1, r);
    (Nx.add c r, r)
  in
  let scan xs =
    snd (Rune.scan T.tensor T.tensor T.tensor f ~init:(Nx.scalar f64 0.) xs)
  in
  let row k = Nx.get [ k ] xs in
  List.iter
    (fun (mode, run) ->
      let r, got = collected p (fun () -> run xs) in
      equal ~msg:mode (outcome_t pass) (Raised "Stdlib.Exit") r;
      equal ~msg:mode offers_t
        [ offer 0 [ row 0; row 1; row 2 ]; offer 1 [ row 0; row 1 ] ]
        got)
    [ ("eager", scan); ("jit", evaluated scan) ]

(* A software device's set, where a check raises at a later wait. *)
module Away = (val Nx.devices [ Nx_support.memory 1 ])

(* A failing iterate raises at the call on the host, which keeps the offers made
   before it, compiled as eagerly. Off the host the compiled call's check raises
   at a later wait, after the call offered every emission. *)
let iterate_emits p x =
  let tag k = Nx.place (Nx.placement x) (tag k) in
  Probe.emit p (tag 0, x);
  let y =
    Rune.iterate' ~max:2
      ~until:(fun y -> Nx.less (Nx.sum y) (Nx.scalar_like (Nx.sum y) 0.))
      (fun y -> Nx.add y (Nx.scalar_like y 1.))
      x
  in
  Probe.emit p (tag 1, y);
  y

let test_iterate_raise () =
  Rune_support.Compiled.here ();
  let message =
    "Invalid_argument(\"Rune.iterate': until is still false after max = 2 \
     steps\")"
  in
  let x = vec [| 1.; 2. |] in
  let p = Probe.make (tagged ()) in
  List.iter
    (fun (mode, run) ->
      let r, got = collected p (fun () -> ignore (run x)) in
      equal ~msg:mode (outcome_t pass) (Raised message) r;
      equal ~msg:mode offers_t [ offer 0 [ x ] ] got)
    [ ("eager", iterate_emits p); ("jit", evaluated (iterate_emits p)) ];
  let p = Probe.make (tagged ()) in
  let before = Rune.evaluations () in
  let r, got =
    collected p (fun () ->
        Nx.sync (Rune.jit' (iterate_emits p) (Nx.place Away.on x)))
  in
  Rune_support.Compiled.here ();
  equal ~msg:"off the host: compiled" int 0 (Rune.evaluations () - before);
  equal ~msg:"off the host" (outcome_t pass) (Raised message) r;
  equal ~msg:"off the host" offers_t
    [ offer 0 [ x ]; offer 1 [ vec [| 3.; 4. |] ] ]
    got

(* Off the host a check raises at the next wait, so every row emits before it
   raises, and a compiled scan offers them all, as eagerly. *)
let test_scan_raise_off_host () =
  Rune_support.Compiled.here ();
  let p = Probe.make (tagged ()) in
  let xs = Nx.place Away.on (vec [| 1.; 2.; Float.nan; 4. |]) in
  let f c r =
    let tag k = Nx.place (Nx.placement r) (tag k) in
    Probe.emit p (tag 0, r);
    Nx.check T.tensor (Nx.logical_not (Nx.isnan r)) r (fun _ _ -> Exit);
    Probe.emit p (tag 1, r);
    (Nx.add c r, r)
  in
  let scan xs =
    snd
      (Rune.scan T.tensor T.tensor T.tensor f
         ~init:(Nx.place Away.on (Nx.scalar f64 0.))
         xs)
  in
  let rows = List.init 4 (fun k -> Nx.get [ k ] xs) in
  let synced f xs = Nx.sync (f xs) in
  List.iter
    (fun (mode, run) ->
      let before = Rune.evaluations () in
      let r, got = collected p (fun () -> synced run xs) in
      if mode = "jit" then begin
        Rune_support.Compiled.here ();
        equal ~msg:"compiled" int 0 (Rune.evaluations () - before)
      end;
      equal ~msg:mode (outcome_t pass) (Raised "Stdlib.Exit") r;
      equal ~msg:mode offers_t [ offer 0 rows; offer 1 rows ] got)
    [ ("eager", scan); ("jit", Rune.jit' scan) ]

(* A scan in a scan's step: the inner rows of each outer row, in turn. *)
let test_nested_scan () =
  Rune_support.Compiled.here ();
  let p = Probe.make (tagged ()) in
  let xs = Nx.reshape [| 2; 3 |] (Nx.arange_f f64 0. 6. 1.) in
  let inner c r =
    Probe.emit p (tag 1, r);
    (Nx.add c r, r)
  in
  let outer c row =
    Probe.emit p (tag 0, c);
    let c', _ = Rune.scan T.tensor T.tensor T.tensor inner ~init:c row in
    (c', c')
  in
  let scan xs =
    fst (Rune.scan T.tensor T.tensor T.tensor outer ~init:(Nx.scalar f64 0.) xs)
  in
  let e k = Nx.scalar f64 k in
  let expected =
    [ offer 0 [ e 0.; e 3. ]; offer 1 [ e 0.; e 1.; e 2.; e 3.; e 4.; e 5. ] ]
  in
  equal ~msg:"eager" offers_t expected (offers p (fun () -> scan xs));
  let before = Rune.evaluations () in
  equal ~msg:"jit" offers_t expected (offers p (fun () -> Rune.jit' scan xs));
  Rune_support.Compiled.here ();
  equal ~msg:"compiled" int 0 (Rune.evaluations () - before)

(* A scan in a scan's step that reads no value of the step, only a capture:
   its emits are each outer row's, in turn, as when it reads the step's. *)
let test_invariant_scan () =
  Rune_support.Compiled.here ();
  let p = Probe.make (tagged ()) in
  let w = Nx.reshape [| 2; 3 |] (Nx.arange_f f64 1. 7. 1.) in
  let inner d r =
    Probe.emit p (tag 0, d);
    (Nx.add d r, d)
  in
  let outer c _ =
    let d, _ =
      Rune.scan T.tensor T.tensor T.tensor inner ~init:(Nx.zeros f64 [| 3 |]) w
    in
    (Nx.add c d, c)
  in
  let scan xs =
    fst
      (Rune.scan T.tensor T.tensor T.tensor outer ~init:(Nx.zeros f64 [| 3 |])
         xs)
  in
  let xs = Nx.zeros f64 [| 4; 1 |] in
  let steps = [ Nx.zeros f64 [| 3 |]; vec [| 1.; 2.; 3. |] ] in
  let expected = [ offer 0 (List.concat (List.init 4 (fun _ -> steps))) ] in
  equal ~msg:"eager" offers_t expected (offers p (fun () -> scan xs));
  let before = Rune.evaluations () in
  equal ~msg:"jit" offers_t expected (offers p (fun () -> Rune.jit' scan xs));
  Rune_support.Compiled.here ();
  equal ~msg:"compiled" int 0 (Rune.evaluations () - before)

(* Maps *)

(* Each lane's offers, run one by one, as a map offers them: a site's rows of
   every lane, lane 0's first, the sites in the order of their tags. *)
let lane_major lanes =
  let tags =
    List.sort_uniq Int.compare (List.concat_map (List.map fst) lanes)
  in
  List.map
    (fun k ->
      let rows = List.concat_map (List.filter (fun (j, _) -> j = k)) lanes in
      let shapes = List.map (fun (_, (s, _)) -> s) rows in
      let s = List.hd shapes in
      let n = List.fold_left (fun a s -> a + s.(0)) 0 shapes in
      let s = Array.append [| n |] (Array.sub s 1 (Array.length s - 1)) in
      (k, (s, Array.concat (List.map (fun (_, (_, b)) -> b) rows))))
    tags

(* Each way of running a map [f] of lanes [x] that compiles nothing. *)
let map_modes =
  [
    { name = "eager"; run = (fun f x -> ignore (Rune.vmap' f x)) };
    {
      name = "grad of the map";
      run =
        (fun f x -> ignore (Rune.grad' (fun x -> Nx.sum (Rune.vmap' f x)) x));
    };
    {
      name = "jvp of the map";
      run = (fun f x -> ignore (Rune.jvp' (Rune.vmap' f) x x));
    };
  ]

(* [f p] mapped over the lanes of [x] in every mode offers each lane's offers,
   lane-major. [compiled] runs the modes made once, as {!compiled_maps} does. *)
let mapped ?(compiled = fun _ -> []) ~modes ~f x =
  let n = (Nx.shape x).(0) in
  let lane k =
    let p = Probe.make (tagged ()) in
    offers p (fun () -> ignore (f p (Nx.get [ k ] x)))
  in
  let expected = lane_major (List.init n lane) in
  let sorted = List.stable_sort (fun (a, _) (b, _) -> Int.compare a b) in
  List.iter
    (fun m ->
      let p = Probe.make (tagged ()) in
      let got = offers p (fun () -> m.run (f p) x) in
      equal ~msg:m.name offers_t expected (sorted got))
    modes;
  List.iter
    (fun (name, got) -> equal ~msg:name offers_t expected (sorted got))
    (compiled x)

(* The modes of {!map_modes} and {!modes} that compile, over [f p], each with a
   probe and a compiled function of its own: made once, they compile once per
   form of their arguments. [call] makes each call: {!Compiled.evaluated} where
   the compiler declines the program, as one that emits in an iterate's step or
   a switch's branch. *)
let compiled_of ?(call = fun f -> f ()) modes f =
  let modes =
    List.map
      (fun (name, build) ->
        let p = Probe.make (tagged ()) in
        (name, p, build (f p)))
      modes
  in
  fun x ->
    List.map
      (fun (name, p, g) ->
        (name, offers p (fun () -> call (fun () -> ignore (g x)))))
      modes

let compiled_maps ?call f =
  compiled_of ?call
    [
      ("jit of the map", fun g -> Rune.jit' (Rune.vmap' g));
      ("the map of jit", fun g -> Rune.vmap' (Rune.jit' g));
    ]
    f

let compiled_lanes ?call f =
  compiled_of ?call
    [
      ("jit", fun g -> Rune.jit' g);
      ("jit of grad", fun g -> Rune.jit' (Rune.grad' g));
      ("grad of jit", fun g -> Rune.grad' (Rune.jit' g));
    ]
    f

(* Lanes of two rows each, and of a trip count beside an array. A case draws the
   trip counts and values of one of a few forms, each a dtype, a lane's shape, a
   number of lanes and an iterate's bound, whose compiled modes are made at the
   form's first case and trace once. *)
type lanes =
  | Lanes : {
      dt : (float, 's) Nx.dtype;
      s : int array;
      n : int;
      max : int;
      scans :
        ((float, 's, Nx.host) Nx.t -> (string * (int * offer) list) list) Lazy.t;
      iterates :
        ((float, 's, Nx.host) Nx.t -> (string * (int * offer) list) list) Lazy.t;
    }
      -> lanes

(* An iterate over a lane [z], its trip count then its array's elements, whose
   step emits the carry at site 0 and its double at site 1. *)
let iterated s ~max p z =
  let m = (Nx.shape z).(0) in
  let t = Nx.get [ 0 ] z and x = Nx.reshape s (Nx.slice [ R (1, m) ] z) in
  let x, _ =
    Rune.iterate
      T.(pair tensor tensor)
      ~max
      ~until:(fun (_, k) -> Nx.greater_equal k t)
      (fun (x, k) ->
        Probe.emit p (tag 0, x);
        let x2 = Nx.add x x in
        Probe.emit p (tag 1, x2);
        (x2, Nx.add_s k 1.))
      (x, Nx.zeros_like t)
  in
  Nx.sum x

let lane_form dt s n max =
  Lanes
    {
      dt;
      s;
      n;
      max;
      scans = lazy (compiled_maps scanned);
      iterates =
        lazy
          ((* A bound of 0 leaves no step to emit. *)
           let call = if max = 0 then None else Some Compiled.evaluated in
           compiled_maps ?call (iterated s ~max));
    }

let lane_forms =
  [|
    lane_form Nx.float32 [||] 2 3;
    lane_form f64 [| 2 |] 3 2;
    lane_form Nx.float32 [| 0 |] 0 0;
    lane_form f64 [| 2; 2 |] 1 1;
    lane_form Nx.float32 [| 3 |] 3 5;
    lane_form f64 [||] 0 2;
  |]

type lane_case = { form : int; trips : int array; rows : operand; x : operand }

let lane_count (Lanes c) = c.n
let lane_bound (Lanes c) = c.max
let lane_shape (Lanes c) = c.s

let lanes =
  let open Gen in
  (let* form = int_range 0 (Array.length lane_forms - 1) in
   let f = lane_forms.(form) in
   let n = lane_count f and s = lane_shape f in
   let* trips =
     array ~size:(constant n) (int_range 0 (Int.min 3 (lane_bound f)))
   in
   let* rows = operand (Array.concat [ [| n; 2 |]; s ]) in
   let+ x = operand [| n; numel s |] in
   { form; trips; rows; x })
  |> with_pp (fun ppf c ->
      match lane_forms.(c.form) with
      | Lanes f ->
          Format.fprintf ppf "%a %a, trips [%s], max %d" Nx.pp_dtype f.dt
            pp_shape f.s
            (String.concat "; "
               (Array.to_list (Array.map string_of_int c.trips)))
            f.max)

(* Each form, its lanes' trips apart, so that every run traces them all. *)
let lane_examples =
  List.init (Array.length lane_forms) (fun form ->
      let f = lane_forms.(form) in
      let n = lane_count f and s = lane_shape f in
      let plain s =
        {
          view = Plain;
          values =
            Array.init (numel s) (fun k -> pool.(k mod Array.length pool));
        }
      in
      {
        form;
        trips =
          Array.init n (fun k -> (k + form) mod (Int.min 3 (lane_bound f) + 1));
        rows = plain (Array.concat [ [| n; 2 |]; s ]);
        x = plain [| n; numel s |];
      })

let law_lane_form (Lanes c) trips rows x =
  let n = Array.length trips in
  cover "no lane" (n = 0);
  cover "lanes stopping apart" (n > 1 && Array.exists (( <> ) trips.(0)) trips);
  cover "a lane with no step" (Array.exists (( = ) 0) trips);
  mapped ~compiled:(Lazy.force c.scans) ~modes:[] ~f:scanned
    (make c.dt (Array.concat [ [| n; 2 |]; c.s ]) rows);
  let t = Nx.create c.dt [| n; 1 |] (Array.map float_of_int trips) in
  let z = Nx.concatenate ~axis:1 [ t; make c.dt [| n; numel c.s |] x ] in
  mapped ~compiled:(Lazy.force c.iterates) ~modes:[]
    ~f:(iterated c.s ~max:c.max) z

let law_lanes c =
  Rune_support.Compiled.here ();
  law_lane_form lane_forms.(c.form) c.trips c.rows c.x

(* Lanes drawn for the modes that compile nothing: any lane's shape, 0 to 3
   lanes of 0 to 3 trips, under a bound their most or 2 past it. *)
type drawn_lanes =
  | Drawn_lanes : {
      dt : (float, 's) Nx.dtype;
      s : int array;
      trips : int array;
      max : int;
      rows : operand;
      x : operand;
    }
      -> drawn_lanes

let drawn_lanes =
  let open Gen in
  (let* s = small in
   let* n = int_range 0 3 in
   let* trips = array ~size:(constant n) (int_range 0 3) in
   let most = Array.fold_left Int.max 0 trips in
   let* max = of_list [ most; most + 2 ] in
   let* rows = operand (Array.concat [ [| n; 2 |]; s ]) in
   let* x = operand [| n; numel s |] in
   let+ (D.Any dt) = of_list [ D.Any Nx.float32; Any f64 ] in
   match D.kind dt with
   | Float -> Drawn_lanes { dt; s; trips; max; rows; x }
   | _ -> assert false)
  |> with_pp (fun ppf (Drawn_lanes c) ->
      Format.fprintf ppf "%a %a, trips [%s], max %d" Nx.pp_dtype c.dt pp_shape
        c.s
        (String.concat "; " (Array.to_list (Array.map string_of_int c.trips)))
        c.max)

let law_drawn_lanes (Drawn_lanes c) =
  let n = Array.length c.trips in
  cover "no lane" (n = 0);
  cover "lanes stopping apart"
    (n > 1 && Array.exists (( <> ) c.trips.(0)) c.trips);
  cover "a lane with no step" (Array.exists (( = ) 0) c.trips);
  mapped ~modes:map_modes ~f:scanned
    (make c.dt (Array.concat [ [| n; 2 |]; c.s ]) c.rows);
  let t = Nx.create c.dt [| n; 1 |] (Array.map float_of_int c.trips) in
  let z = Nx.concatenate ~axis:1 [ t; make c.dt [| n; numel c.s |] c.x ] in
  mapped ~modes:map_modes ~f:(iterated c.s ~max:c.max) z

(* A switch over a lane [z], its branch index then its array's elements: branch
   0 emits at site 0, branch 1 at site 1, branch 2 nowhere. *)
let switched s p z =
  let m = (Nx.shape z).(0) in
  let i = Nx.cast Nx.int32 (Nx.get [ 0 ] z) in
  let x = Nx.reshape s (Nx.slice [ R (1, m) ] z) in
  let branch k f () =
    let y = f x in
    if k < 2 then Probe.emit p (tag k, y);
    y
  in
  Nx.sum
    (Rune.switch T.tensor i
       [
         branch 0 (fun x -> Nx.add x x);
         branch 1 (fun x -> Nx.mul x x);
         branch 2 Nx.neg;
       ])

(* A case draws the branch indices and values of one of a few forms, each a
   dtype, a lane's shape and a number of lanes, whose compiled modes are made at
   the form's first case and compile once. *)
type branches =
  | Branches : {
      dt : (float, 's) Nx.dtype;
      s : int array;
      n : int;
      maps :
        ((float, 's, Nx.host) Nx.t -> (string * (int * offer) list) list) Lazy.t;
      lanes :
        ((float, 's, Nx.host) Nx.t -> (string * (int * offer) list) list) Lazy.t;
    }
      -> branches

let branch_form dt s n =
  Branches
    {
      dt;
      s;
      n;
      maps = lazy (compiled_maps ~call:Compiled.evaluated (switched s));
      lanes = lazy (compiled_lanes ~call:Compiled.evaluated (switched s));
    }

let branch_forms =
  [|
    branch_form Nx.float32 [||] 2;
    branch_form f64 [| 2 |] 3;
    branch_form Nx.float32 [| 0 |] 0;
    branch_form f64 [| 2; 2 |] 1;
    branch_form Nx.float32 [| 3 |] 3;
    branch_form f64 [||] 0;
  |]

type branch_case = { form : int; index : int array; x : operand }

let branch_lanes (Branches c) = c.n
let branch_size (Branches c) = numel c.s

let branches =
  let open Gen in
  (let* form = int_range 0 (Array.length branch_forms - 1) in
   let f = branch_forms.(form) in
   let* index = array ~size:(constant (branch_lanes f)) (int_range 0 2) in
   let+ x = operand [| branch_lanes f; branch_size f |] in
   { form; index; x })
  |> with_pp (fun ppf c ->
      match branch_forms.(c.form) with
      | Branches f ->
          Format.fprintf ppf "%a %a, branches [%s]" Nx.pp_dtype f.dt pp_shape
            f.s
            (String.concat "; "
               (Array.to_list (Array.map string_of_int c.index))))

(* Each form, its lanes in turn in each branch, so that every run compiles them
   all. *)
let branch_examples =
  List.init (Array.length branch_forms) (fun form ->
      let f = branch_forms.(form) in
      let n = branch_lanes f
      and m = numel [| branch_lanes f; branch_size f |] in
      {
        form;
        index = Array.init n (fun k -> (k + form) mod 3);
        x =
          {
            view = Plain;
            values = Array.init m (fun k -> pool.(k mod Array.length pool));
          };
      })

let law_branch_form (Branches c) index x =
  let n = Array.length index in
  cover "lanes in different branches"
    (n > 1 && Array.exists (( <> ) index.(0)) index);
  cover "no lane" (n = 0);
  let i = Nx.create c.dt [| n; 1 |] (Array.map float_of_int index) in
  let z = Nx.concatenate ~axis:1 [ i; make c.dt [| n; numel c.s |] x ] in
  mapped ~compiled:(Lazy.force c.maps) ~modes:[] ~f:(switched c.s) z;
  for k = 0 to n - 1 do
    let zk = Nx.get [ k ] z in
    let p = Probe.make (tagged ()) in
    let expected = offers p (fun () -> ignore (switched c.s p zk)) in
    List.iter
      (fun (name, got) -> equal ~msg:name offers_t expected got)
      (Lazy.force c.lanes zk)
  done

let law_branches c =
  Rune_support.Compiled.here ();
  law_branch_form branch_forms.(c.form) c.index c.x

(* Branch indices drawn for the modes that compile nothing: any lane's shape, 0
   to 3 lanes. *)
type drawn_branches =
  | Drawn_branches : {
      dt : (float, 's) Nx.dtype;
      s : int array;
      index : int array;
      x : operand;
    }
      -> drawn_branches

let drawn_branches =
  let open Gen in
  (let* s = small in
   let* n = int_range 0 3 in
   let* index = array ~size:(constant n) (int_range 0 2) in
   let* x = operand [| n; numel s |] in
   let+ (D.Any dt) = of_list [ D.Any Nx.float32; Any f64 ] in
   match D.kind dt with
   | Float -> Drawn_branches { dt; s; index; x }
   | _ -> assert false)
  |> with_pp (fun ppf (Drawn_branches c) ->
      Format.fprintf ppf "%a %a, branches [%s]" Nx.pp_dtype c.dt pp_shape c.s
        (String.concat "; " (Array.to_list (Array.map string_of_int c.index))))

let law_drawn_branches (Drawn_branches c) =
  let n = Array.length c.index in
  cover "lanes in different branches"
    (n > 1 && Array.exists (( <> ) c.index.(0)) c.index);
  cover "no lane" (n = 0);
  let i = Nx.create c.dt [| n; 1 |] (Array.map float_of_int c.index) in
  let z = Nx.concatenate ~axis:1 [ i; make c.dt [| n; numel c.s |] c.x ] in
  mapped ~modes:map_modes ~f:(switched c.s) z;
  for k = 0 to n - 1 do
    let zk = Nx.get [ k ] z in
    let p = Probe.make (tagged ()) in
    let expected = offers p (fun () -> ignore (switched c.s p zk)) in
    List.iter
      (fun m ->
        let p = Probe.make (tagged ()) in
        equal ~msg:m.name offers_t expected
          (offers p (fun () -> m.run (switched c.s p) zk)))
      modes
  done

(* A map in a scan's step: each row's lanes, row by row. *)
let test_map_in_scan () =
  let p = Probe.make (tagged ()) in
  let xs = Nx.reshape [| 2; 3 |] (Nx.arange_f f64 0. 6. 1.) in
  let step c row =
    let y =
      Rune.vmap'
        (fun x ->
          Probe.emit p (tag 0, x);
          Nx.add x c)
        row
    in
    (Nx.add c (Nx.sum y), y)
  in
  let got =
    offers p (fun () ->
        Rune.scan T.tensor T.tensor T.tensor step ~init:(Nx.scalar f64 0.) xs)
  in
  equal offers_t
    [ offer 0 (List.init 6 (fun k -> Nx.scalar f64 (float_of_int k))) ]
    got

(* Maps in maps: the outer lane major. *)
let test_nested_maps () =
  Rune_support.Compiled.here ();
  let p = Probe.make (tagged ()) in
  let x = Nx.reshape [| 2; 3 |] (Nx.arange_f f64 0. 6. 1.) in
  let f =
    Rune.vmap'
      (Rune.vmap' (fun x ->
           Probe.emit p (tag 0, x);
           x))
  in
  let expected =
    [ offer 0 (List.init 6 (fun k -> Nx.scalar f64 (float_of_int k))) ]
  in
  equal ~msg:"eager" offers_t expected (offers p (fun () -> f x));
  equal ~msg:"jit" offers_t expected (offers p (fun () -> Rune.jit' f x))

let test_until () =
  let p = Probe.make (tagged ()) in
  let iterate () =
    Rune.iterate' ~max:3
      ~until:(fun x ->
        Probe.emit p (tag 0, x);
        Nx.greater_s x 2.)
      (fun x -> Nx.add_s x 1.)
      (Nx.scalar f64 0.)
  in
  equal ~msg:"no collect open" bits_t
    (bits (Nx.scalar f64 3.))
    (bits (iterate ()));
  (match collected p iterate with
  | Raised m, [] -> contains ~sub:"Rune.iterate': until emits to a probe" m
  | _ -> fail "an emit in until, a collect open: no raise");
  let in_scan () =
    Rune.iterate' ~max:3
      ~until:(fun x ->
        let c, _ =
          Rune.scan' ~init:x
            (fun c r ->
              Probe.emit p (tag 0, c);
              (Nx.add c r, r))
            (Nx.reshape [| 1 |] x)
        in
        Nx.greater_s c 2.)
      (fun x -> Nx.add_s x 1.)
      (Nx.scalar f64 0.)
  in
  match collected p in_scan with
  | Raised m, [] -> contains ~sub:"until emits to a probe" m
  | _ -> fail "a scan emitting in until, a collect open: no raise"

(* Derivatives *)

(* [x²] whose tangent map emits the tangent at site 1. *)
let square p =
  Rune.custom_jvp T.tensor T.tensor (fun x ->
      Probe.emit p (tag 0, x);
      ( Nx.mul x x,
        fun dx ->
          Probe.emit p (tag 1, dx);
          Nx.mul (Nx.mul_s x 2.) dx ))

let test_tangent () =
  let p = Probe.make (tagged ()) in
  let x = vec [| 3. |] and t = vec [| 1. |] in
  equal ~msg:"forward mode offers the tangent" offers_t
    [ offer 0 [ x ]; offer 1 [ t ] ]
    (offers p (fun () -> Rune.jvp' (square p) x t));
  equal ~msg:"reverse mode, no collect open" bits_t
    (bits (vec [| 6. |]))
    (bits (Rune.grad' (fun x -> Nx.sum (square p x)) x));
  let refused msg f =
    match collected p f with
    | Raised m, _ -> contains ~msg ~sub:"Rune.Probe.emit" m
    | Value _, _ -> failf "%s: no raise" msg
  in
  refused "reverse mode, a collect open" (fun () ->
      Rune.grad' (fun x -> Nx.sum (square p x)) x);
  let stepped x =
    let c, _ =
      Rune.scan' ~init:x
        (fun c r -> (Nx.add (square p c) r, r))
        (Nx.reshape [| 1; 1 |] x)
    in
    Nx.sum c
  in
  equal ~msg:"forward mode in a step" offers_t
    [ offer 0 [ x ]; offer 1 [ t ] ]
    (offers p (fun () -> Rune.jvp' stepped x t));
  refused "reverse mode in a step" (fun () -> Rune.grad' stepped x);
  refused "reverse mode in a compiled step" (fun () ->
      Rune.grad' (Rune.jit' stepped) x)

(* A custom_vjp whose pullback emits at site 1: no backward pass offers. *)
let test_backward () =
  let p = Probe.make (tagged ()) in
  let f =
    Rune.custom_vjp T.tensor T.tensor (fun x ->
        Probe.emit p (tag 0, x);
        ( Nx.mul x x,
          fun ct ->
            Probe.emit p (tag 1, ct);
            Nx.mul (Nx.mul_s x 2.) ct ))
  in
  let x = vec [| 3. |] in
  equal ~msg:"grad" offers_t
    [ offer 0 [ x ] ]
    (offers p (fun () -> Rune.grad' (fun x -> Nx.sum (f x)) x));
  let _, pb = Rune.vjp' f x in
  equal ~msg:"a pullback applied" offers_t []
    (offers p (fun () -> pb (vec [| 1. |])));
  let _, pb = Rune.vjp' (fun x -> scanned p (Nx.reshape [| 1; 1 |] x)) x in
  equal ~msg:"a scan's pullback applied" offers_t []
    (offers p (fun () -> pb (Nx.scalar f64 1.)))

(* A tangent map's emission of a residual, and a linear function's. *)
let test_rules () =
  let p = Probe.make (tagged ()) in
  let f =
    Rune.custom_jvp T.tensor T.tensor (fun x ->
        ( Nx.mul x x,
          fun dx ->
            let s = Nx.mul_s x 2. in
            Probe.emit p (tag 0, s);
            Nx.mul s dx ))
  in
  let x = vec [| 3. |] in
  equal ~msg:"a residual emitted under reverse mode" offers_t
    [ offer 0 [ vec [| 6. |] ] ]
    (offers p (fun () -> Rune.grad' (fun x -> Nx.sum (f x)) x));
  (* The tangent read before the residual is first used. *)
  let g =
    Rune.custom_jvp T.tensor T.tensor (fun x ->
        ( Nx.mul x x,
          fun dx ->
            let t = Nx.neg dx in
            let s = Nx.sin x in
            Probe.emit p (tag 0, s);
            Nx.add (Nx.mul (Nx.mul_s x 2.) dx) (Nx.mul s t) ))
  in
  equal ~msg:"a residual emitted after a tangent's use" offers_t
    [ offer 0 [ Nx.sin x ] ]
    (offers p (fun () -> Rune.grad' (fun x -> Nx.sum (g x)) x));
  let lin x =
    Probe.emit p (tag 0, x);
    Nx.mul_s x 2.
  in
  let tr = Rune.linear_transpose T.tensor T.tensor lin x in
  equal ~msg:"a linear transpose" offers_t []
    (offers p (fun () -> tr (vec [| 1. |])));
  let ct =
    Rune.custom_transpose T.tensor T.tensor
      (fun x ->
        Probe.emit p (tag 0, x);
        Nx.mul_s x 2.)
      ~transpose:(fun c -> Nx.mul_s c 2.)
  in
  equal ~msg:"a custom transpose under jvp" offers_t
    [ offer 0 [ x ] ]
    (offers p (fun () -> Rune.jvp' ct x (vec [| 1. |])))

(* A root whose solve and linear solve emit: the solve once, the derivative
   nothing. *)
let test_root () =
  let p = Probe.make (tagged ()) in
  let f a =
    Rune.root T.tensor
      ~linear_solve:(fun op b ->
        Probe.emit p (tag 2, b);
        Nx.div b (op (Nx.ones_like b)))
      ~residual:(fun x ->
        Probe.emit p (tag 1, x);
        Nx.sub (Nx.mul a x) (vec [| 6. |]))
      (fun () ->
        let x = Nx.div (vec [| 6. |]) a in
        Probe.emit p (tag 0, x);
        x)
  in
  let a = vec [| 2. |] in
  let once = [ offer 0 [ vec [| 3. |] ] ] in
  equal ~msg:"eager" offers_t once (offers p (fun () -> f a));
  equal ~msg:"jvp" offers_t once (offers p (fun () -> Rune.jvp' f a a));
  equal ~msg:"grad" offers_t once
    (offers p (fun () -> Rune.grad' (fun a -> Nx.sum (f a)) a))

(* Extents *)

let test_inside () =
  let p = Probe.make (tagged ()) in
  let x = vec [| 1. |] in
  let inner x =
    ignore (Probe.collect p (fun () -> Probe.emit p (tag 0, x)));
    x
  in
  let refused msg f =
    invalid ~msg ~sub:"Rune.Probe.collect: inside" (fun () -> ignore (f ()))
  in
  refused "jit" (fun () -> Rune.jit' inner x);
  refused "a map" (fun () -> Rune.vmap' inner (Nx.reshape [| 1; 1 |] x));
  refused "jvp" (fun () -> Rune.jvp' inner x x);
  refused "grad" (fun () -> Rune.grad' (fun x -> Nx.sum (inner x)) x);
  refused "a scan's step" (fun () ->
      Rune.scan' ~init:x (fun c r -> (inner c, r)) (Nx.reshape [| 1; 1 |] x))

let test_domain () =
  let p = Probe.make (tagged ()) in
  let x = vec [| 1. |] in
  equal offers_t []
    (offers p (fun () ->
         Domain.join (Domain.spawn (fun () -> Probe.emit p (tag 0, x)))))

(* A total and a probe in one compiled step. *)
let test_total () =
  Rune_support.Compiled.here ();
  let p = Probe.make (tagged ()) and total = Rune.Total.make () in
  let xs = Nx.reshape [| 3; 1 |] (Nx.arange_f f64 1. 4. 1.) in
  let f xs =
    let c, _ =
      Rune.scan' ~init:(Nx.zeros f64 [| 1 |])
        (fun c r ->
          Rune.Total.add total r;
          Probe.emit p (tag 0, c);
          (Nx.add c r, r))
        xs
    in
    c
  in
  let run f =
    collected p (fun () ->
        let c, t =
          Rune.Total.collect total ~init:(Nx.zeros f64 [| 1 |]) (fun () -> f xs)
        in
        (bits c, bits t))
  in
  equal ~msg:"jit"
    (pair (outcome_t (pair bits_t bits_t)) offers_t)
    (run f)
    (run (Rune.jit' f))

(* Jit *)

let test_jit_keys () =
  Rune_support.Compiled.here ();
  let p = Probe.make (tagged ()) in
  let f =
    Rune.jit' (fun x ->
        Probe.emit p (tag 0, x);
        Nx.add x x)
  in
  let x = vec [| 1.; 2. |] in
  let y = bits (Nx.add x x) in
  equal ~msg:"no collect open" bits_t y (bits (f x));
  let r, got = collected p (fun () -> bits (f x)) in
  equal ~msg:"a collect opened since" (outcome_t bits_t) (Value y) r;
  equal ~msg:"its offers" offers_t [ offer 0 [ x ] ] got;
  equal ~msg:"two calls" offers_t
    [ offer 0 [ x ]; offer 0 [ x ] ]
    (offers p (fun () ->
         ignore (f x);
         ignore (f x)));
  equal ~msg:"closed again" bits_t y (bits (f x));
  (* Under maps of several lane counts, with two probes, each call offers what
     the function does eagerly: collects open or closed, lanes repeated, met
     again or new, in turn. *)
  let a = Rune.axis () and q = Probe.make (tagged ()) in
  let g x =
    let s = Nx.sum (Rune.lanes a x) in
    Probe.emit p (tag 1, Nx.add x s);
    Probe.emit q (tag 2, s);
    Nx.mul x s
  in
  let jg = Rune.jit' g in
  let collect_if opened pr f =
    if not opened then (f (), [])
    else
      let r, o = Probe.collect pr f in
      ((match r with Ok v -> v | Error (e, _) -> raise e), List.map seen o)
  in
  let call f (on_p, on_q, n) =
    let xs = Nx.reshape [| n; 2 |] (Nx.arange_f f64 0. (Float.of_int (2 * n)) 1.) in
    let (y, at_p), at_q =
      collect_if on_q q (fun () ->
          collect_if on_p p (fun () -> bits (Rune.vmap' ~axis:a f xs)))
    in
    (y, at_p, at_q)
  in
  List.iter
    (fun ((on_p, on_q, n) as c) ->
      let msg = Printf.sprintf "%d lanes, collects %b %b" n on_p on_q in
      equal ~msg (triple bits_t offers_t offers_t) (call g c) (call jg c))
    [
      (false, false, 2); (true, false, 2); (true, false, 3); (true, false, 2);
      (true, true, 2); (true, false, 2); (true, true, 3); (false, false, 3);
      (false, true, 3); (true, true, 3); (false, false, 2);
    ]

(* A compiled program offers its scan's rows as more results: nx evaluates
   nothing. *)
let test_compiled () =
  Rune_support.Compiled.here ();
  let p = Probe.make (tagged ()) in
  let xs = Nx.reshape [| 3; 2 |] (Nx.arange_f f64 0. 6. 1.) in
  let f = Rune.jit' (fun xs -> Nx.add_s (scanned p xs) 1.) in
  let before = Rune.evaluations () in
  let got = offers p (fun () -> f xs) in
  equal ~msg:"offers" offers_t (scan_offers xs) got;
  Rune_support.Compiled.here ();
  equal ~msg:"evaluated calls" int 0 (Rune.evaluations () - before)

let () =
  exit
    (run "rune probe"
       [
         group "eager"
           [
             test "an emit with no collect open does nothing" test_closed;
             test "each emit offers one row" test_eager;
             test "the innermost collect receives" test_nested;
             test "a raise keeps the offers" test_raise;
             test "an asynchronous exception passes through with its backtrace"
               test_async;
           ];
         group "scans"
           [
             prop "a step offers a row per row, in every mode compiling nothing"
               drawn_scans law_drawn_scan;
             prop ~examples:scan_examples
               "a step offers a row per row, in every compiled mode" scans
               law_scan;
             test "a raise keeps the rows before" test_scan_raise;
             test "off the host, every row emits before the check raises"
               test_scan_raise_off_host;
             test "a failing iterate keeps the offers before it on the host"
               test_iterate_raise;
             test "a scan in a step" test_nested_scan;
             test "a scan in a step that reads only a capture"
               test_invariant_scan;
           ];
         group "maps"
           [
             prop "lanes offer lane-major, each its own steps" drawn_lanes
               law_drawn_lanes;
             prop ~examples:lane_examples
               "lanes offer lane-major, each its own steps, compiled" lanes
               law_lanes;
             test "an emit in an iterate's until" test_until;
             prop "lanes offer the branches they take" drawn_branches
               law_drawn_branches;
             prop ~examples:branch_examples
               "lanes offer the branches they take, compiled" branches
               law_branches;
             test "a map in a scan's step" test_map_in_scan;
             test "maps in maps" test_nested_maps;
           ];
         group "derivatives"
           [
             test "a tangent emitted under reverse mode" test_tangent;
             test "backward passes offer nothing" test_backward;
             test "custom rules' residuals and linear functions" test_rules;
             test "a root's derivative offers nothing" test_root;
           ];
         group "extents"
           [
             test "a collect inside a transformation raises" test_inside;
             test "an emit on another domain does nothing" test_domain;
           ];
         group "jit"
           [
             test "a total beside a probe" test_total;
             test "a collect opened or closed retraces" test_jit_keys;
             test "a compiled program offers" test_compiled;
           ];
       ])
