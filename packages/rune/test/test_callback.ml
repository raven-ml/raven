(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Rune.callback: its function runs on values once per execution, in eager
   order, at a scan's rows, an iterate's trips and tests and a switch's taken
   branch, and never at a trace. *)

open Windtrap
module Compiled = Rune_support.Compiled
module Memory = Rune_support.Memory
module T = Nx.Ptree

let f64 = Nx.float64
let vec a = Nx.create f64 [| Array.length a |] a
let scalar x = Nx.scalar f64 x
let floats x = Array.to_list (Nx.to_array (Nx.copy x))
let tt = T.(tensor @-> returns tensor)

(* A callback of [g] that logs the values of each argument it receives. *)
let logged g =
  let log = ref [] in
  let cb x =
    Rune.callback tt ~like:x
      (fun v ->
        log := floats v :: !log;
        g v)
      x
  in
  (cb, fun () -> List.rev !log)

(* Two arrays' memories share no byte. *)
let apart ~msg a b =
  let memory y = Nx_array.buffer (Option.get (Nx.Repr.array ~by:"test" y)) in
  let buffer =
    Testable.make
      ~pp:(fun ppf b -> Format.fprintf ppf "%d bytes" (Rig.Buffer.length b))
      ~equal:( == )
  in
  satisfies ~msg ~claim:"memories that share no byte"
    (Testable.pair buffer buffer)
    (fun (a, b) -> not (Rig.Buffer.overlaps a b))
    (memory a, memory b)

let values = Gen.(list ~size:(int_range 0 5) (float_range (-4.) 4.))
let fl = Testable.(list (list float_exact))

(* [f ()] and its offers to [p], whose raise passes on: a collect hides no
   failure, windtrap's timeout among them. *)
let offered p f =
  match Rune.Probe.collect p f with
  | Ok v, l -> (v, l)
  | Error (e, bt), _ -> Printexc.raise_with_backtrace e bt

(* Eager: once, at the call, its function's result. *)
let law_eager xs =
  let x = vec (Array.of_list xs) in
  cover "no element" (xs = []);
  let cb, log = logged (fun v -> Nx.mul v v) in
  let y = cb x in
  equal ~msg:"result" Testable.(list float_exact) (floats (Nx.mul x x)) (floats y);
  equal ~msg:"calls" fl [ xs ] (log ())

(* A scan's step: once per row, in order; zero rows, never. *)
let law_scan xs =
  let n = List.length xs in
  cover "no row" (n = 0);
  cover "rows" (n > 1);
  let cb, log = logged (fun v -> Nx.sin v) in
  let f c x =
    let y = cb x in
    (Nx.add c y, y)
  in
  let c, ys =
    Rune.scan T.tensor T.tensor T.tensor f ~init:(scalar 0.)
      (vec (Array.of_list xs))
  in
  let rows = List.map (fun x -> [ x ]) xs in
  equal ~msg:"calls" fl rows (log ());
  let fold = List.fold_left (fun c x -> c +. sin x) 0. xs in
  equal ~msg:"carry" (Testable.float 1e-12) fold (Nx.item [] c);
  let eager = floats (Nx.sin (vec (Array.of_list xs))) in
  equal ~msg:"outputs" Testable.(list float_exact) eager (floats ys)

(* An iterate: once per trip in the step and once per test in [until]. *)
let law_iterate k =
  let steps, slog = logged (fun v -> Nx.add_s v 1.) in
  let tests, ulog = logged Fun.id in
  let until c = Nx.greater_equal (tests c) (scalar (float_of_int k)) in
  let r = Rune.iterate T.tensor ~max:10 ~until steps (scalar 0.) in
  equal ~msg:"result" Testable.float_exact (float_of_int k) (Nx.item [] r);
  let upto n = List.init n (fun i -> [ float_of_int i ]) in
  equal ~msg:"steps" fl (upto k) (slog ());
  equal ~msg:"tests" fl (upto (k + 1)) (ulog ())

(* A switch: the taken branch only. *)
let law_switch k =
  let cbs =
    List.init 3 (fun j -> logged (fun v -> Nx.add_s v (float_of_int j)))
  in
  let x = scalar 1. in
  let y =
    Rune.switch T.tensor
      (Nx.scalar Nx.int32 (Int32.of_int k))
      (List.map (fun (cb, _) () -> cb x) cbs)
  in
  equal ~msg:"result" Testable.float_exact (1. +. float_of_int k) (Nx.item [] y);
  List.iteri
    (fun j (_, log) ->
      equal
        ~msg:(Printf.sprintf "branch %d" j)
        fl
        (if j = k then [ [ 1. ] ] else [])
        (log ()))
    cbs

(* A scan in a scan's step over a capture alone, its step calling one on its
   carry: once per inner row of each outer row, eagerly and compiled, whether or
   not a collect of a probe the step emits to is open. *)
let test_inner_scan () =
  Rune_support.Compiled.here ();
  let p = Rune.Probe.make T.tensor in
  let w = Nx.reshape [| 2; 3 |] (Nx.arange_f f64 1. 7. 1.) in
  let xs = Nx.zeros f64 [| 4; 1 |] in
  List.iter
    (fun (mode, collect) ->
      let cb, log = logged Fun.id in
      let inner d r =
        Rune.Probe.emit p d;
        let d = cb d in
        (Nx.add d r, d)
      in
      let outer c _ =
        let d, _ =
          Rune.scan T.tensor T.tensor T.tensor inner
            ~init:(Nx.zeros f64 [| 3 |]) w
        in
        (Nx.add c d, c)
      in
      let scan xs =
        fst
          (Rune.scan T.tensor T.tensor T.tensor outer
             ~init:(Nx.zeros f64 [| 3 |]) xs)
      in
      let f = if mode = "jit" then Rune.jit' scan else scan in
      if collect then ignore (offered p (fun () -> f xs))
      else ignore (f xs);
      let rows = [ [ 0.; 0.; 0. ]; [ 1.; 2.; 3. ] ] in
      let msg = mode ^ if collect then ", collected" else "" in
      equal ~msg fl (List.concat (List.init 4 (fun _ -> rows))) (log ()))
    [ ("eager", false); ("eager", true); ("jit", false); ("jit", true) ]

let test_jit () =
  Rune_support.Compiled.here ();
  let cb, log = logged (fun v -> Nx.exp v) in
  let g = Rune.jit tt (fun x -> Nx.add_s (cb (Nx.mul_s x 2.)) 1.) in
  let y1 = g (scalar 0.5) and y2 = g (scalar 1.) in
  equal ~msg:"calls" fl [ [ 1. ]; [ 2. ] ] (log ());
  equal ~msg:"first" (Testable.float 1e-12) (exp 1. +. 1.) (Nx.item [] y1);
  equal ~msg:"second" (Testable.float 1e-12) (exp 2. +. 1.) (Nx.item [] y2)

(* The evaluated calls and variants so far, and their growth since [before]. *)
let calls () = (Rune.evaluations (), Rune.variants ())

let delta (e, v) =
  let e', v' = calls () in
  (e' - e, v' - v)

(* [split f] is [f ()], whose first call of a compiled function holding a
   callback compiles a stretch of its own. *)
let split f =
  let v = Rune.variants () in
  let r = f () in
  Rune_support.Compiled.here ();
  at_least ~msg:"stretches compiled" Testable.int ~than:1 (Rune.variants () - v);
  r

(* [compiled_once first f] is [f ()], a call of a compiled function holding a
   callback: it is evaluated, split around the callback, and compiles its
   stretches at its first call alone, [!first] until then. *)
let compiled_once first f =
  let before = calls () in
  let r = f () in
  let e, v = delta before in
  equal ~msg:"evaluated once" Testable.int 1 e;
  Rune_support.Compiled.here ();
  if !first then at_least ~msg:"stretches compiled" Testable.int ~than:1 v
  else equal ~msg:"nothing compiled again" Testable.int 0 v;
  first := false;
  r

(* Compiled: a call evaluates its program around the callback, each stretch
   without one a compiled call, which compiles once. *)
let test_outlined () =
  Rune_support.Compiled.here ();
  let cb, log = logged (fun v -> Nx.exp v) in
  let g = Rune.jit tt (fun x -> Nx.add_s (cb (Nx.sin (Nx.mul_s x 2.))) 1.) in
  let pair = Testable.(pair int int) in
  let before = calls () in
  let y1 = g (scalar 0.5) in
  Rune_support.Compiled.here ();
  equal ~msg:"first: evaluated, stretches compiled" pair (1, 2) (delta before);
  let before = calls () in
  let y2 = g (scalar 1.) in
  equal ~msg:"second: evaluated, nothing compiled" pair (1, 0) (delta before);
  equal ~msg:"calls" fl [ [ sin 1. ]; [ sin 2. ] ] (log ());
  equal ~msg:"first" (Testable.float 1e-12) (exp (sin 1.) +. 1.) (Nx.item [] y1);
  equal ~msg:"second" (Testable.float 1e-12)
    (exp (sin 2.) +. 1.)
    (Nx.item [] y2);
  (* A scan whose step calls one runs row by row, its step's stretches compiled
     calls. *)
  let cb, log = logged Nx.cos in
  let step c x =
    let y = cb (Nx.mul_s x 3.) in
    (Nx.add c (Nx.sin y), y)
  in
  let s = T.(tensor @-> returns (pair tensor tensor)) in
  let g =
    Rune.jit s (fun xs ->
        Rune.scan T.tensor T.tensor T.tensor step ~init:(Nx.zeros f64 [| 2 |])
          xs)
  in
  let xs = Nx.create f64 [| 3; 2 |] [| 1.; 2.; 3.; 4.; 5.; 6. |] in
  let before = calls () in
  let c, ys = g xs in
  let e, v = delta before in
  equal ~msg:"scan: first, evaluated" Testable.int 1 e;
  (* A row whose carry lies otherwise than another's has a variant of its
     own. *)
  at_least ~msg:"scan: first, stretches compiled" Testable.int ~than:2 v;
  let before = calls () in
  ignore (g xs);
  equal ~msg:"scan: second" pair (1, 0) (delta before);
  let rows = [ [ 3.; 6. ]; [ 9.; 12. ]; [ 15.; 18. ] ] in
  equal ~msg:"scan: calls" fl (rows @ rows) (log ());
  let cy = List.map (List.map cos) rows in
  equal ~msg:"scan: outputs"
    Testable.(list (float 1e-12))
    (List.concat cy) (floats ys);
  let sum j = List.fold_left (fun a r -> a +. sin (List.nth r j)) 0. cy in
  equal ~msg:"scan: carry"
    Testable.(list (float 1e-12))
    [ sum 0; sum 1 ]
    (floats c)

exception Big of float

(* Compiled: a custom rule whose primal calls one between two stretches, its
   residual computed by the first, which the callback reads. A stretch that only
   checks still checks where nothing reads it. *)
let test_outlined_rule () =
  Rune_support.Compiled.here ();
  let cb, log = logged Nx.exp in
  let f =
    Rune.custom_jvp T.tensor T.tensor (fun x ->
        let a = Nx.mul_s x 2. in
        (Nx.sin (cb a), fun t -> Nx.mul t a))
  in
  let g = Rune.jit tt f in
  let y1 = split (fun () -> g (scalar 0.5)) and y2 = g (scalar 1.) in
  equal ~msg:"calls" fl [ [ 1. ]; [ 2. ] ] (log ());
  equal ~msg:"first" (Testable.float 1e-12) (sin (exp 1.)) (Nx.item [] y1);
  equal ~msg:"second" (Testable.float 1e-12) (sin (exp 2.)) (Nx.item [] y2);
  let cb, log = logged Fun.id in
  let f =
    Rune.custom_jvp T.tensor T.tensor (fun x ->
        Nx.check T.tensor
          (Nx.less x (Nx.scalar_like x 3.))
          x
          (fun _ d -> Big (Nx.item [] d));
        let a = Nx.exp x in
        (cb x, fun t -> Nx.mul t a))
  in
  let g = Rune.jit tt f in
  raises ~msg:"a check" (Big 4.) (fun () -> ignore (g (scalar 4.)));
  equal ~msg:"no call after the check" fl [] (log ());
  equal ~msg:"a passing check" Testable.float_exact 1.
    (Nx.item [] (g (scalar 1.)))

(* A set no kernel library computes on, as a GPU set is outside a compiler: a
   software device and a device that does not run on the host. *)
module Bare =
  (val Nx.devices [ Nx_support.memory 3; Nx_array_support.off_host () ])

(* On such a set the stretches compile, and the function receives its operands
   where they lie and places them itself. *)
let test_outlined_bare () =
  Rune_support.Compiled.here ();
  let at = Nx.Placement.device Bare.v (Nx_support.memory 3) in
  let x = Nx.place at (vec [| 0.5; 1. |]) in
  let seen = ref [] in
  let host v =
    seen := Nx.placement v :: !seen;
    Nx.place (Nx.placement v) (Nx.exp (Nx.place Nx.Host.on v))
  in
  let s = T.(tensor @-> returns tensor) in
  let g =
    Rune.jit s (fun x ->
        Nx.add_s (Rune.callback s ~like:x host (Nx.mul_s x 2.)) 1.)
  in
  let before = Rune.evaluations () in
  let y = g x in
  equal ~msg:"evaluated once" Testable.int 1 (Rune.evaluations () - before);
  let placement = Nx_support.placement () in
  equal ~msg:"operands where they lie" (Testable.list placement) [ at ] !seen;
  equal ~msg:"placement" placement at (Nx.placement y);
  equal ~msg:"values"
    Testable.(list (float 1e-12))
    [ exp 1. +. 1.; exp 2. +. 1. ]
    (floats (Nx.place Nx.Host.on y));
  (* A result the function returns unchanged is the call's own memory. *)
  let g = Rune.jit s (fun x -> Rune.callback s ~like:x Fun.id x) in
  let y = g x in
  apart ~msg:"own memory" x y;
  equal ~msg:"its values"
    Testable.(list float_exact)
    [ 0.5; 1. ]
    (floats (Nx.place Nx.Host.on y));
  (* A stretch that holds a check compiles: the call returns, and a failure
     raises at the next wait on the set. *)
  let g =
    Rune.jit s (fun x ->
        Nx.check T.tensor (Nx.less x (Nx.scalar_like x 3.)) x (fun _ _ -> Exit);
        Rune.callback s ~like:x Fun.id x)
  in
  let y = g (Nx.place at (vec [| 0.5; 4. |])) in
  raises ~msg:"a failing check, at the next wait" Exit (fun () ->
      ignore (Nx.place Nx.Host.on y));
  equal ~msg:"a passing check"
    Testable.(list float_exact)
    [ 0.5; 1. ]
    (floats (Nx.place Nx.Host.on (g x)));
  (* A call with donated arguments is evaluated by nx, which raises there. *)
  let g = Rune.jit s (fun x -> Nx.add_s (Rune.callback s ~like:x host x) 1.) in
  raises_match ~msg:"donated" (Exn.invalid_arg ~sub:"has no kernels") (fun () ->
      ignore (g (Nx.donate (Nx.place at (vec [| 0.5; 1. |])))));
  (* A loop's step runs its stretches compiled, and nx stacks the rows of its
     outputs, which raises there. *)
  let step c r =
    let y = Rune.callback s ~like:r host (Nx.mul_s r 2.) in
    (Nx.add c y, y)
  in
  let init = Nx.place at (vec [| 0.; 0. |]) in
  let carry xs =
    fst
      (Rune.scan T.tensor T.tensor T.unit
         (fun c r -> (fst (step c r), ()))
         ~init xs)
  in
  let rows xs = snd (Rune.scan T.tensor T.tensor T.tensor step ~init xs) in
  let xs = Nx.place at (Nx.create f64 [| 2; 2 |] [| 0.5; 1.; 0.; 0.25 |]) in
  equal ~msg:"a loop's carry"
    Testable.(list (float 1e-12))
    [ exp 1. +. 1.; exp 2. +. exp 0.5 ]
    (floats (Nx.place Nx.Host.on (Rune.jit s carry xs)));
  raises_match ~msg:"a loop's rows" (Exn.invalid_arg ~sub:"has no kernels")
    (fun () -> ignore (Rune.jit s rows xs))

(* Compiled, a switch's taken branch, an iterate's steps and tests and a remat's
   body call it as eager code does. Each compiled function is made once, the
   branch index or the trip count its argument, so that every row runs one
   program; each row clears the logs before its call. *)
let logs () =
  let log = ref [] in
  let cb g x =
    Rune.callback tt ~like:x
      (fun v ->
        log := floats v :: !log;
        g v)
      x
  in
  (cb, log)

let outlined_switch =
  lazy
    (let cbs =
       List.init 3 (fun j ->
           let cb, log = logs () in
           (cb (fun v -> Nx.add_s v (float_of_int j)), log))
     in
     let g =
       Rune.jit tt (fun x ->
           Rune.switch T.tensor (Nx.cast Nx.int32 x)
             (List.map (fun (cb, _) () -> Nx.mul_s (cb (Nx.mul_s x 2.)) 3.) cbs))
     in
     (g, List.map snd cbs, Array.init 3 (fun _ -> ref true)))

let law_outlined_switch k =
  Rune_support.Compiled.here ();
  let g, logs, firsts = Lazy.force outlined_switch in
  List.iter (fun log -> log := []) logs;
  let x = float_of_int k in
  (* Each branch's stretches compile when it is first taken. *)
  let y = compiled_once firsts.(k) (fun () -> g (scalar x)) in
  equal ~msg:"result" Testable.float_exact
    (3. *. ((2. *. x) +. x))
    (Nx.item [] y);
  List.iteri
    (fun j log ->
      equal
        ~msg:(Printf.sprintf "branch %d" j)
        fl
        (if j = k then [ [ 2. *. x ] ] else [])
        (List.rev !log))
    logs

let outlined_iterate =
  lazy
    (let steps, slog = logs () and tests, ulog = logs () in
     let g =
       Rune.jit tt (fun n ->
           let until c = Nx.greater_equal (tests Fun.id (Nx.mul_s c 1.)) n in
           let f c =
             Nx.sub_s (steps (fun v -> Nx.add_s v 1.) (Nx.add_s c 1.)) 1.
           in
           Nx.mul_s (Rune.iterate T.tensor ~max:10 ~until f (scalar 0.)) 2.)
     in
     (g, slog, ulog, [| ref true; ref true |]))

let law_outlined_iterate k =
  Rune_support.Compiled.here ();
  let g, slog, ulog, firsts = Lazy.force outlined_iterate in
  slog := [];
  ulog := [];
  (* The step's stretches compile when a step first runs. *)
  let r =
    compiled_once firsts.(Int.min k 1) (fun () -> g (scalar (float_of_int k)))
  in
  equal ~msg:"result" Testable.float_exact (2. *. float_of_int k) (Nx.item [] r);
  let upto a b = List.init (b - a) (fun i -> [ float_of_int (a + i) ]) in
  equal ~msg:"steps" fl (upto 1 (k + 1)) (List.rev !slog);
  equal ~msg:"tests" fl (upto 0 (k + 1)) (List.rev !ulog)

let test_outlined_remat () =
  Rune_support.Compiled.here ();
  let cb, log = logged Nx.exp in
  let g = Rune.jit tt (Rune.remat tt (fun x -> Nx.sin (cb (Nx.mul_s x 2.)))) in
  let y = split (fun () -> g (scalar 0.5)) in
  equal ~msg:"value" (Testable.float 1e-12) (sin (exp 1.)) (Nx.item [] y);
  equal ~msg:"calls" fl [ [ 1. ] ] (log ())

(* Compiled, a check that fails raises before a later callback runs; an emission
   between stretches is offered as eager code offers it; a donated argument is
   consumed. *)
let test_outlined_effects () =
  Rune_support.Compiled.here ();
  let cb, log = logged Fun.id in
  let g =
    Rune.jit tt (fun x ->
        Nx.check T.tensor
          (Nx.less x (Nx.scalar_like x 3.))
          x
          (fun _ d -> Big (Nx.item [] d));
        cb (Nx.mul_s x 2.))
  in
  raises ~msg:"a failed check" (Big 4.) (fun () -> ignore (g (scalar 4.)));
  equal ~msg:"no call after it" fl [] (log ());
  equal ~msg:"a passing check" Testable.float_exact 2.
    (Nx.item [] (g (scalar 1.)));
  equal ~msg:"calls once it passes" fl [ [ 2. ] ] (log ());
  let p = Rune.Probe.make T.tensor in
  let cb, log = logged Nx.exp in
  let f x =
    let a = Nx.mul_s x 2. in
    Rune.Probe.emit p a;
    let b = cb a in
    Rune.Probe.emit p (Nx.add_s b 1.);
    Nx.sin b
  in
  let offers g =
    let y, l = offered p (fun () -> g (vec [| 0.5; 1. |])) in
    (floats y, List.map floats l)
  in
  let ofl = Testable.(pair (list (float 1e-12)) (list (list (float 1e-12)))) in
  let eager = offers f in
  equal ~msg:"emissions" ofl eager (offers (Rune.jit tt f));
  equal ~msg:"emissions: calls" fl [ [ 1.; 2. ]; [ 1.; 2. ] ] (log ());
  let cb, log = logged Nx.exp in
  let g = Rune.jit tt (fun x -> Nx.add_s (cb (Nx.mul_s x 2.)) 1.) in
  let x = vec [| 0.5; 1. |] in
  let y = g (Nx.donate x) in
  equal ~msg:"donated: values"
    Testable.(list (float 1e-12))
    [ exp 1. +. 1.; exp 2. +. 1. ]
    (floats y);
  equal ~msg:"donated: calls" fl [ [ 1.; 2. ] ] (log ());
  raises_match ~msg:"donated: consumed" (Exn.invalid_arg ~sub:"donated")
    (fun () -> ignore (Nx.to_array x))

(* Compiled, a result that a callback also received is in memory of its own,
   which the callback may keep, and so is a result that repeats another. *)
let test_outlined_kept () =
  Rune_support.Compiled.here ();
  let kept = ref None in
  let keep v =
    kept := Some v;
    Nx.add_s v 1.
  in
  let g =
    Rune.jit
      T.(tensor @-> returns (pair tensor tensor))
      (fun x ->
        let a = Nx.mul_s x 2. in
        (a, Rune.callback tt ~like:a keep a))
  in
  let a, b = g (vec [| 1.; 2. |]) in
  apart ~msg:"own memory" a (Option.get !kept);
  equal ~msg:"values"
    Testable.(pair (list float_exact) (list float_exact))
    ([ 2.; 4. ], [ 3.; 5. ])
    (floats a, floats b);
  let g =
    Rune.jit
      T.(tensor @-> returns (pair tensor (pair tensor tensor)))
      (fun x ->
        let a = Nx.mul_s x 2. in
        (a, (Rune.callback tt ~like:a Fun.id x, a)))
  in
  let a, (_, a') = g (vec [| 1.; 2. |]) in
  apart ~msg:"a repeated result, own memory" a a';
  equal ~msg:"a repeated result's values"
    Testable.(list float_exact)
    [ 2.; 4. ] (floats a')

(* Under vmap: once per lane, in lane order, on the lane's rows; with [~lanes],
   its function once on every lane. *)
let law_vmap xs =
  let n = List.length xs in
  cover "no lane" (n = 0);
  cover "lanes" (n > 1);
  let x = vec (Array.of_list xs) in
  let cb, log = logged (fun v -> Nx.mul_s v 3.) in
  let y = Rune.vmap tt cb x in
  equal ~msg:"per lane" fl (List.map (fun x -> [ x ]) xs) (log ());
  equal ~msg:"results" Testable.(list float_exact) (floats (Nx.mul_s x 3.))
    (floats y);
  let each = ref 0 and all = ref [] in
  let g v =
    all := floats v :: !all;
    Nx.mul_s v 3.
  in
  let y =
    Rune.vmap tt
      (fun x ->
        Rune.callback ~lanes:g tt ~like:x
          (fun v ->
            incr each;
            v)
          x)
      x
  in
  equal ~msg:"lanes" fl [ xs ] (List.rev !all);
  equal ~msg:"its function" Testable.int 0 !each;
  equal ~msg:"lanes' results" Testable.(list float_exact)
    (floats (Nx.mul_s x 3.)) (floats y);
  (* An argument the map does not hold is the same at every lane. *)
  let cb, log = logged Nx.neg in
  let _ = Rune.vmap tt (fun _ -> cb (scalar 2.)) x in
  equal ~msg:"an argument the map does not hold" fl
    (List.map (fun _ -> [ 2. ]) xs)
    (log ())

(* Nested maps: outer lanes major, per lane and with [~lanes]. *)
let test_nested () =
  let x = Nx.create f64 [| 2; 3 |] [| 0.; 1.; 2.; 3.; 4.; 5. |] in
  let cb, log = logged Nx.neg in
  let y = Rune.vmap tt (Rune.vmap tt cb) x in
  equal ~msg:"per lane" fl
    (List.init 6 (fun k -> [ float_of_int k ]))
    (log ());
  equal ~msg:"results" Testable.(list float_exact) (floats (Nx.neg x))
    (floats y);
  let shapes = ref [] in
  let g v =
    shapes := (Nx.shape v, floats v) :: !shapes;
    Nx.neg v
  in
  let inner x = Rune.callback ~lanes:g tt ~like:x Fun.id x in
  let y = Rune.vmap tt (Rune.vmap tt inner) x in
  equal ~msg:"lanes"
    Testable.(list (pair (array int) (list float_exact)))
    [ ([| 6 |], floats (Nx.reshape [| 6 |] x)) ]
    (List.rev !shapes);
  equal ~msg:"lanes' results" Testable.(list float_exact) (floats (Nx.neg x))
    (floats y)

(* With [~lanes], a held lane receives its donor's rows, and an argument the
   map does not hold is broadcast; a pair of results splits. *)
let test_lanes_more () =
  let rows = ref [] in
  let g (c, b) =
    rows := (floats c, floats b) :: !rows;
    (Nx.add_s c 1., Nx.sum ~axes:[ 1 ] b)
  in
  let pp = T.(pair tensor tensor @-> returns (pair tensor tensor)) in
  let step b c =
    fst (Rune.callback ~lanes:g pp ~like:(c, scalar 0.) (fun _ -> assert false) (c, b))
  in
  let loop k =
    Rune.iterate T.tensor ~max:5
      ~until:(fun c -> Nx.greater_equal c k)
      (step (vec [| 1.; 2. |]))
      (Nx.zeros_like k)
  in
  let r = Rune.vmap tt loop (vec [| 1.; 2. |]) in
  equal ~msg:"results" Testable.(list float_exact) [ 1.; 2. ] (floats r);
  let fl2 = Testable.(list (pair (list float_exact) (list float_exact))) in
  equal ~msg:"rows" fl2
    [ ([ 0.; 0. ], [ 1.; 2.; 1.; 2. ]); ([ 1.; 1. ], [ 1.; 2.; 1.; 2. ]) ]
    (List.rev !rows)

(* A scan, and an iterate over no lane value, inside a map: each lane runs its
   own calls. *)
let test_map_loops () =
  let cb, log = logged (fun v -> Nx.add_s v 1.) in
  let xs = vec [| 1.; 2. |] in
  let _ =
    Rune.vmap tt
      (fun x ->
        fst
          (Rune.scan T.tensor T.tensor T.tensor
             (fun c r -> (cb (Nx.add c r), r))
             ~init:x
             (vec [| 10.; 20. |])))
      xs
  in
  equal ~msg:"a scan" fl [ [ 11. ]; [ 12. ]; [ 32. ]; [ 33. ] ] (log ());
  let cb, log = logged (fun v -> Nx.add_s v 1.) in
  let r =
    Rune.vmap tt
      (fun x ->
        Nx.add x
          (Rune.iterate T.tensor ~max:5
             ~until:(fun c -> Nx.greater_equal c (scalar 2.))
             cb (scalar 0.)))
      xs
  in
  equal ~msg:"an iterate" Testable.(list float_exact) [ 3.; 4. ] (floats r);
  equal ~msg:"an iterate's calls" Testable.int 4 (List.length (log ()))

(* Lanes whose iterate stops apart: a held lane's step calls nothing. *)
let law_held ks =
  cover "lanes stopping apart" (List.length (List.sort_uniq compare ks) > 1);
  let cb, log = logged (fun v -> Nx.add_s v 1.) in
  let loop k =
    Rune.iterate T.tensor ~max:5
      ~until:(fun c -> Nx.greater_equal c k)
      cb (Nx.zeros_like k)
  in
  let k = vec (Array.of_list (List.map float_of_int ks)) in
  let r = Rune.vmap tt loop k in
  equal ~msg:"results" Testable.(list float_exact) (floats k) (floats r);
  let top = List.fold_left max 0 ks in
  let expected =
    List.concat
      (List.init top (fun t ->
           List.filter_map
             (fun k -> if k > t then Some [ float_of_int t ] else None)
             ks))
  in
  equal ~msg:"calls" fl expected (log ())

(* Derivatives: a tracked argument reaching a float result raises; a custom
   rule around the call gives the derivative. *)
let test_refusals () =
  let x = scalar 2. in
  let cb x = Rune.callback tt ~like:x Nx.sin x in
  let refused name =
    Invalid_argument
      ("Rune.callback: " ^ name
     ^ " tracks an argument of a call with a float result; a custom rule \
        around the call gives its derivative")
  in
  raises ~msg:"grad" (refused "Rune.grad'") (fun () -> Rune.grad' cb x);
  raises ~msg:"jvp" (refused "Rune.jvp'") (fun () -> Rune.jvp' cb x x);
  raises ~msg:"vjp" (refused "Rune.vjp'") (fun () -> Rune.vjp' cb x);
  raises ~msg:"linearize" (refused "Rune.linearize") (fun () ->
      Rune.linearize T.tensor T.tensor cb x);
  raises ~msg:"linear_transpose" (refused "Rune.linear_transpose") (fun () ->
      Rune.linear_transpose T.tensor T.tensor cb x x);
  (* A value the differentiation tracks, captured, is no argument: the
     function runs outside the differentiation, where using it raises. *)
  let captured x =
    Rune.callback tt ~like:x (fun v -> Nx.mul v x) (scalar 1.)
  in
  raises ~msg:"a captured tracked value"
    (Invalid_argument "Nx.mul: a value of Rune.grad', used outside Rune.grad''s extent") (fun () ->
      Rune.grad' captured x);
  raises ~msg:"in a scan" (refused "Rune.grad'") (fun () ->
      Rune.grad'
        (fun x ->
          fst
            (Rune.scan T.tensor T.tensor T.tensor
               (fun c r -> (Nx.add c (cb r), r))
               ~init:x (Nx.reshape [| 1 |] x)))
        x);
  (* An untracked argument computes a constant, once. *)
  let cb, log = logged Nx.sin in
  let g = Rune.grad' (fun x -> Nx.mul x (cb (scalar 1.))) x in
  equal ~msg:"untracked" (Testable.float 1e-15) (sin 1.) (Nx.item [] g);
  equal ~msg:"untracked calls" fl [ [ 1. ] ] (log ());
  (* A result with no derivative is no refusal. *)
  let int_like = Nx.scalar Nx.int32 0l in
  let s = T.(tensor @-> returns tensor) in
  let g =
    Rune.grad'
      (fun x ->
        let k = Rune.callback s ~like:int_like (fun v -> Nx.cast Nx.int32 v) x in
        Nx.mul x (Nx.cast f64 k))
      x
  in
  equal ~msg:"an integer result" Testable.float_exact 2. (Nx.item [] g);
  (* A transpose refuses a callback of its argument whatever its result. *)
  raises ~msg:"linear_transpose, an integer result"
    (refused "Rune.linear_transpose") (fun () ->
      Rune.linear_transpose T.tensor T.tensor
        (fun x ->
          let k =
            Rune.callback s ~like:int_like (fun v -> Nx.cast Nx.int32 v) x
          in
          Nx.mul x (Nx.cast f64 k))
        x x)

(* A cube computed by a callback, whose pullback calls an adjoint through
   another: the pattern of a density whose gradient an external solver
   computes. *)
let cube () =
  let fwd, flog = logged (fun v -> Nx.mul v (Nx.mul v v)) in
  let adj = ref 0 in
  let adjoint (x, ct) =
    incr adj;
    Nx.mul ct (Nx.mul_s (Nx.mul x x) 3.)
  in
  let p = T.(pair tensor tensor @-> returns tensor) in
  let f =
    Rune.custom_vjp T.tensor T.tensor (fun x ->
        (fwd x, fun ct -> Rune.callback p ~like:x adjoint (x, ct)))
  in
  (f, flog, adj)

let test_rule () =
  Rune_support.Compiled.here ();
  let f, flog, adj = cube () in
  let x = scalar 1.5 in
  let g = Rune.grad' f x in
  equal ~msg:"gradient" (Testable.float 1e-12) (3. *. 1.5 *. 1.5) (Nx.item [] g);
  equal ~msg:"primal calls" fl [ [ 1.5 ] ] (flog ());
  equal ~msg:"adjoint calls" Testable.int 1 !adj;
  (* Compiled, the rule's primal runs once per execution, its derivative's
     included. *)
  let f, flog, adj = cube () in
  let g = Rune.grad' (Rune.jit' f) x in
  equal ~msg:"compiled gradient" (Testable.float 1e-12) 6.75 (Nx.item [] g);
  equal ~msg:"compiled primal calls" fl [ [ 1.5 ] ] (flog ());
  equal ~msg:"compiled adjoint calls" Testable.int 1 !adj;
  raises ~msg:"second order"
    (Invalid_argument
       "Rune.callback: Rune.grad' tracks an argument of a call with a float \
        result; a custom rule around the call gives its derivative")
    (fun () -> Rune.grad' (Rune.grad' f) x)

(* The rule inside a scan, under grad: once per row forward and once per row
   in the backward pass. *)
let law_rule_scan xs =
  let n = List.length xs in
  cover "no row" (n = 0);
  cover "rows" (n > 1);
  let f, flog, adj = cube () in
  let loss xs =
    fst
      (Rune.scan T.tensor T.tensor T.tensor
         (fun c r -> (Nx.add c (f r), r))
         ~init:(scalar 0.) xs)
  in
  let g = Rune.grad' loss (vec (Array.of_list xs)) in
  equal ~msg:"gradient"
    Testable.(list (float 1e-12))
    (List.map (fun x -> 3. *. x *. x) xs)
    (floats g);
  equal ~msg:"primal calls" fl (List.map (fun x -> [ x ]) xs) (flog ());
  equal ~msg:"adjoint calls" Testable.int n !adj

(* Under reverse mode a remat keeps a callback's results: nothing runs again
   in the backward pass. *)
let test_remat () =
  let x = scalar 1.5 in
  let cb, log = logged Nx.cos in
  let body x = Nx.mul (Nx.sin x) (cb (scalar 1.)) in
  let g = Rune.grad' (Rune.remat tt body) x in
  equal ~msg:"gradient" (Testable.float 1e-12) (cos 1.5 *. cos 1.) (Nx.item [] g);
  equal ~msg:"calls" fl [ [ 1. ] ] (log ());
  let f, flog, adj = cube () in
  let g = Rune.grad' (Rune.remat tt (fun x -> Nx.sin (f x))) x in
  let c = 1.5 *. 1.5 *. 1.5 in
  equal ~msg:"rule's gradient" (Testable.float 1e-12)
    (cos c *. 3. *. 1.5 *. 1.5) (Nx.item [] g);
  equal ~msg:"rule's primal calls" fl [ [ 1.5 ] ] (flog ());
  equal ~msg:"rule's adjoint calls" Testable.int 1 !adj

(* A root whose solve and linear solve call back: the solve runs once per
   execution, and the linear solve once per run a derivative makes of it, also
   inside a remat. *)
let test_root () =
  let solves = ref 0 and linear = ref 0 in
  let third v = Nx.div_s v 3. in
  let f a =
    let residual x = Nx.sub (Nx.mul_s x 3.) a in
    let linear_solve _ b =
      Rune.callback tt ~like:b
        (fun b ->
          incr linear;
          third b)
        b
    in
    Rune.root T.tensor ~linear_solve ~residual (fun () ->
        Rune.callback tt ~like:a
          (fun a ->
            incr solves;
            third a)
          a)
  in
  let counts () = (!solves, !linear) in
  let pair = Testable.(pair int int) in
  let a = scalar 1.5 in
  equal ~msg:"value" Testable.float_exact 0.5 (Nx.item [] (f a));
  equal ~msg:"eager" pair (1, 0) (counts ());
  solves := 0;
  let g = Rune.grad' f a in
  equal ~msg:"gradient" (Testable.float 1e-12) (1. /. 3.) (Nx.item [] g);
  equal ~msg:"grad" pair (1, 1) (counts ());
  solves := 0;
  linear := 0;
  let g = Rune.grad' (Rune.remat tt f) a in
  equal ~msg:"remat: gradient" (Testable.float 1e-12) (1. /. 3.) (Nx.item [] g);
  equal ~msg:"remat" pair (1, 1) (counts ())

(* The gradient under jit of a root whose linear solve calls back: the solve is
   evaluated whole, so it raises where nothing evaluates a declined program. *)
let test_root_jit () =
  let calls = ref 0 in
  let f a =
    let linear_solve _ b =
      Rune.callback tt ~like:b
        (fun b ->
          incr calls;
          Nx.div_s b 3.)
        b
    in
    Rune.root T.tensor ~linear_solve
      ~residual:(fun x -> Nx.sub (Nx.mul_s x 3.) a)
      (fun () -> Nx.div_s a 3.)
  in
  let g = Rune.jit' (Rune.grad' f) in
  raises
    (Invalid_argument
       "Rune.jit': the compiler declines this program (a root's linear solve \
        that runs a callback), and RUNE_JIT_EVALUATE=0 forbids evaluating it")
    (fun () ->
      Tolk.Setting.context
        [ B (Rune.evaluating, false) ]
        (fun () -> g (scalar 1.5)));
  equal ~msg:"refused before the callback" Testable.int 0 !calls;
  let y = Compiled.evaluated (fun () -> g (scalar 1.5)) in
  equal ~msg:"gradient" (Testable.float 1e-12) (1. /. 3.) (Nx.item [] y);
  equal ~msg:"calls" Testable.int 1 !calls

(* The gradient of a remat holding a custom rule that calls back, under jit: the
   rule's primal and its adjoint run once per execution. *)
let rgrad x = cos (x *. x *. x) *. 3. *. x *. x

let test_remat_jit () =
  Rune_support.Compiled.here ();
  let f, flog, adj = cube () in
  let g = Rune.jit' (Rune.grad' (Rune.remat tt (fun x -> Nx.sin (f x)))) in
  let g1 = g (scalar 1.5) and g2 = g (scalar 2.) in
  equal ~msg:"gradients"
    Testable.(list (float 1e-12))
    [ rgrad 1.5; rgrad 2. ]
    [ Nx.item [] g1; Nx.item [] g2 ];
  equal ~msg:"primal calls" fl [ [ 1.5 ]; [ 2. ] ] (flog ());
  equal ~msg:"adjoint calls" Testable.int 2 !adj

(* Under vmap, and compiled around it: once per lane. Each form shares one rule,
   so that the compiled function compiles once per shape. *)
let mapped =
  lazy
    (List.map
       (fun (how, wrap) ->
         let f, flog, adj = cube () in
         let g =
           wrap
             (Rune.vmap tt (Rune.grad' (Rune.remat tt (fun x -> Nx.sin (f x)))))
         in
         (how, g, flog, adj))
       [ ("vmap", Fun.id); ("jit", Rune.jit tt) ])

(* Lanes of three counts, each a shape the compiled form compiles once. *)
let lane_values =
  Gen.(
    let* n = of_list [ 0; 1; 3 ] in
    list ~size:(constant n) (float_range (-4.) 4.))

let law_remat_vmap xs =
  Rune_support.Compiled.here ();
  let n = List.length xs in
  cover "no lane" (n = 0);
  cover "lanes" (n > 1);
  List.iter
    (fun (how, g, flog, adj) ->
      let seen = List.length (flog ()) and adjoints = !adj in
      let r = g (vec (Array.of_list xs)) in
      equal ~msg:(how ^ ": gradients")
        Testable.(list (float 1e-12))
        (List.map rgrad xs) (floats r);
      equal ~msg:(how ^ ": primal calls") fl
        (List.map (fun x -> [ x ]) xs)
        (List.filteri (fun i _ -> i >= seen) (flog ()));
      equal ~msg:(how ^ ": adjoint calls") Testable.int n (!adj - adjoints))
    (Lazy.force mapped)

(* Memory *)

(* Under reverse mode a remat keeps its arguments and its callbacks' results and
   computes the rest again, so a pullback holds the result's bytes and the
   callback's. A callback inside a loop the derivative splits keeps the loop's
   values instead, and still runs once. *)
let test_remat_memory () =
  let n = 4096 and f32 = Nx.float32 in
  let tt = T.(tensor @-> returns tensor) in
  let x = Nx.place Memory.On.on (Nx.ones f32 [| n |]) in
  let calls = ref 0 in
  (* A rule whose pullback keeps no array: the remat keeps its result alone. *)
  let twice ~host x =
    if host then
      Rune.callback tt ~like:x
        (fun v ->
          incr calls;
          Nx.mul_s v 2.)
        x
    else Nx.mul_s x 2.
  in
  let double ~host x = (twice ~host x, fun ct -> twice ~host:false ct) in
  (* Its pullback a callback too, which only the backward pass runs. *)
  let both x = (twice ~host:true x, fun ct -> twice ~host:true ct) in
  let body ~host x =
    let y = Rune.custom_vjp T.tensor T.tensor (double ~host) x in
    Nx.mul (Nx.sin y) (Nx.exp y)
  in
  let held f = Memory.held (fun () -> Rune.vjp' f x) in
  let remat ~host = Rune.remat tt (body ~host) in
  equal ~msg:"no callback" Testable.int (4 * n) (held (remat ~host:false));
  equal ~msg:"a callback" Testable.int (2 * 4 * n) (held (remat ~host:true));
  equal ~msg:"calls" Testable.int 2 !calls;
  let pulled x =
    let y = Rune.custom_vjp T.tensor T.tensor both x in
    Nx.mul (Nx.sin y) (Nx.exp y)
  in
  calls := 0;
  equal ~msg:"a pullback's callback" Testable.int (2 * 4 * n)
    (held (Rune.remat tt pulled));
  equal ~msg:"a pullback's calls, forward" Testable.int 2 !calls;
  let ct = Nx.place Memory.On.on (Nx.ones f32 [| n |]) in
  calls := 0;
  let y, pb = Rune.vjp' (remat ~host:true) x in
  let g = pb ct in
  let y0, pb0 = Rune.vjp' (body ~host:false) x in
  equal ~msg:"result" Testable.(array (float_rel ~rel:1e-6 ~abs:0.))
    (Nx.to_array y0) (Nx.to_array y);
  equal ~msg:"gradient" Testable.(array (float_rel ~rel:1e-6 ~abs:0.))
    (Nx.to_array (pb0 ct)) (Nx.to_array g);
  equal ~msg:"calls with the backward pass" Testable.int 1 !calls;
  calls := 0;
  let y, pb = Rune.vjp' (Rune.remat tt pulled) x in
  equal ~msg:"a pullback's calls, before it runs" Testable.int 1 !calls;
  let g = pb ct in
  equal ~msg:"a pullback's result"
    Testable.(array (float_rel ~rel:1e-6 ~abs:0.))
    (Nx.to_array y0) (Nx.to_array y);
  equal ~msg:"a pullback's gradient"
    Testable.(array (float_rel ~rel:1e-6 ~abs:0.))
    (Nx.to_array (pb0 ct))
    (Nx.to_array g);
  equal ~msg:"a pullback's calls" Testable.int 2 !calls;
  calls := 0;
  let loop x =
    fst
      (Rune.scan T.tensor T.tensor T.tensor
         (fun c r -> (Nx.add c (body ~host:true r), r))
         ~init:(Nx.zeros_like x)
         (Nx.reshape [| 1; n |] x))
  in
  let g = Rune.grad' (fun x -> Nx.sum (Rune.remat tt loop x)) x in
  let g0 = Rune.grad' (fun x -> Nx.sum (body ~host:false x)) x in
  equal ~msg:"a loop's gradient" Testable.(array (float_rel ~rel:1e-6 ~abs:0.))
    (Nx.to_array g0) (Nx.to_array g);
  equal ~msg:"a loop's calls" Testable.int 1 !calls

(* The results' forms are [like]'s, which is never read. *)
let test_like () =
  let x = vec [| 1.; 2. |] in
  raises (Invalid_argument "Rune.callback: the root: shape [3], where like has [2]")
    (fun () -> ignore (Rune.callback tt ~like:x (fun _ -> vec [| 1.; 2.; 3. |]) x));
  let like = Rune.eval_shape T.tensor T.tensor Nx.neg x in
  let y = Rune.callback tt ~like Nx.neg x in
  equal ~msg:"a stand-in like" Testable.(list float_exact) [ -1.; -2. ]
    (floats y)

(* A call whose results nothing reads still runs: here in a residual of a
   custom rule that no derivative reads. *)
let test_unread () =
  let cb, log = logged Fun.id in
  let rule x =
    let _, r =
      Rune.scan T.tensor T.tensor T.tensor
        (fun c r -> (c, cb r))
        ~init:x (Nx.reshape [| 1 |] x)
    in
    (Nx.mul_s x 2., fun ct -> Nx.mul ct (Nx.sum r))
  in
  let step c x = (c, Rune.custom_vjp T.tensor T.tensor rule x) in
  let _ =
    Rune.scan T.tensor T.tensor T.tensor step ~init:(scalar 0.)
      (vec [| 1.; 2.; 3. |])
  in
  equal ~msg:"calls" fl [ [ 1. ]; [ 2. ]; [ 3. ] ] (log ())

(* The function runs outside every transformation: its own collects work, also
   where it runs at a trace. *)
let test_outside () =
  let p = Rune.Probe.make T.tensor in
  let count v =
    let _, l = offered p (fun () -> Rune.Probe.emit p v) in
    scalar (float_of_int (List.length l))
  in
  let x = scalar 5. in
  let _, ys =
    Rune.scan T.tensor T.tensor T.tensor
      (fun c _ -> (c, Rune.callback tt ~like:x count x))
      ~init:x
      (vec [| 1.; 2. |])
  in
  equal ~msg:"offers" Testable.(list float_exact) [ 1.; 1. ] (floats ys)

(* A call executes in neither, whose traces compute nothing. *)
let test_shapes () =
  let cb, log = logged Nx.exp in
  let f x = Nx.add_s (cb (Nx.mul_s x 2.)) 1. in
  let x = vec [| 0.5; 1. |] in
  ignore (Rune.eval_shape T.tensor T.tensor f x);
  ignore (Rune.program T.tensor T.tensor f x);
  equal fl [] (log ())

(* A signature of no argument, or of several, raises at the call. *)
let test_signatures () =
  let x = scalar 1. in
  let none = T.returns (T.v (fun _ f -> f)) in
  raises_match
    (Exn.invalid_arg ~sub:"Rune.callback: the signature has no argument")
    (fun () -> Rune.callback none ~like:() Fun.id ());
  let two = T.(tensor @-> tensor @-> returns tensor) in
  raises_match
    (Exn.invalid_arg
       ~sub:"Rune.callback: the signature has more than one argument")
    (fun () -> Rune.callback two ~like:(Nx.add x) Nx.add x)

exception Mine of int

(* An exception the function raises passes through unchanged. *)
let test_raise () =
  let x = scalar 1. in
  let boom _ = raise (Mine 3) in
  raises ~msg:"eager" (Mine 3) (fun () -> ignore (Rune.callback tt ~like:x boom x));
  raises ~msg:"in a scan" (Mine 3) (fun () ->
      ignore
        (Rune.scan T.tensor T.tensor T.tensor
           (fun c r -> (c, Rune.callback tt ~like:r boom r))
           ~init:x
           (vec [| 1.; 2. |])))

(* An addition to a total or an emission to a probe collected around the call,
   and a draw without a key, raise; a collect the function opens is its own. *)
let test_effects () =
  let x = scalar 1. in
  let t = Rune.Total.make () in
  raises
    (Invalid_argument
       "Rune.callback: the function adds to a total collected around the call")
    (fun () ->
      ignore
        (Rune.Total.collect t ~init:x (fun () ->
             Rune.callback tt ~like:x
               (fun v ->
                 Rune.Total.add t v;
                 v)
               x)));
  (* A collect inside the function is the function's own. *)
  let y =
    Rune.callback tt ~like:x
      (fun v -> snd (Rune.Total.collect t ~init:x (fun () -> Rune.Total.add t v)))
      x
  in
  equal ~msg:"an inner collect" Testable.float_exact 2. (Nx.item [] y);
  let p = Rune.Probe.make T.tensor in
  let r, _ =
    Rune.Probe.collect p (fun () ->
        Rune.callback tt ~like:x
          (fun v ->
            Rune.Probe.emit p v;
            v)
          x)
  in
  raises
    (Invalid_argument
       "Rune.callback: the function emits to a probe collected around the call")
    (fun () ->
      match r with
      | Ok _ -> ()
      | Error (e, bt) -> Printexc.raise_with_backtrace e bt);
  raises (Invalid_argument "Nx.Rng.uniform: no key inside Rune.callback, which refuses keyless draws")
    (fun () ->
      ignore (Rune.callback tt ~like:x (fun _ -> Nx.Rng.uniform f64 [||]) x))

let () =
  exit
    (run "rune callback"
       [
         group "differentiation"
           [
             test "a differentiation tracking an argument raises" test_refusals;
             test "a custom rule around the call gives the derivative" test_rule;
           ];
         group "executions"
           [
             prop "eagerly, once where it is made" values law_eager;
             prop "in a scan, once per row" values law_scan;
             cases ~id:string_of_int "in an iterate, once per step and test"
               [ 0; 1; 2; 3; 4 ] law_iterate;
             cases ~id:string_of_int "in a switch, the taken branch alone"
               [ 0; 1; 2 ] law_switch;
             test "in a scan in a step over a capture, once per inner row"
               test_inner_scan;
             prop "under vmap, once per lane, and with lanes once" values
               law_vmap;
             test "under nested maps, outer lanes major" test_nested;
             test "under a map, each lane's loops" test_map_loops;
             prop "under a map, a held lane never"
               Gen.(list ~size:(int_range 1 4) (int_range 0 3))
               law_held;
             prop "in a custom rule in a scan, once per row each way" values
               law_rule_scan;
             test "in a root's solve once, its linear solve once per run"
               test_root;
             test "in a root's linear solve under jit, evaluated whole"
               test_root_jit;
             test "in a remat, once: its results are kept" test_remat;
             test "in a remat under jit, once per call" test_remat_jit;
             prop "in a remat under a map, once per lane" lane_values
               law_remat_vmap;
             test "in a remat, its results kept alone" test_remat_memory;
             test "under jit, once per call" test_jit;
             test "under jit, around the operations it computes between"
               test_outlined;
             test "under jit, in a custom rule's primal" test_outlined_rule;
             cases ~id:string_of_int "under jit, in a switch's taken branch"
               [ 0; 1; 2 ] law_outlined_switch;
             cases ~id:string_of_int "under jit, once per step and test"
               [ 0; 1; 2; 3; 4 ] law_outlined_iterate;
             test "under jit, in a remat's body" test_outlined_remat;
             test "under jit, after the checks before it pass"
               test_outlined_effects;
             test "under jit, a result it received is the call's own"
               test_outlined_kept;
             test "under jit on a set without kernels, where its arguments lie"
               test_outlined_bare;
             test "in eval_shape and program, never" test_shapes;
           ];
         group "lanes"
           [ test "a held lane receives its donor's rows" test_lanes_more ];
         group "callback"
           [
             test "results take like's forms, like unread" test_like;
             test "a signature of no argument or several raises" test_signatures;
             test "an exception passes through unchanged" test_raise;
             test "an addition, emission or draw that reaches around raises"
               test_effects;
             test "a call whose results nothing reads runs" test_unread;
             test "a collect the function opens is its own" test_outside;
           ];
       ])
