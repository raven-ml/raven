(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Every step compiles with its state as a donated argument: the parameters and
   the optimizer state go into [Rune.jit] and come back out, and the compiled
   trajectory matches the eager one leaf for leaf, the counter included. *)

open Windtrap

let steps = 6

(* A float32 matrix and vector: Adafactor factors the one and not the other. *)
module Wb = struct
  type t = { w : Nx.host Nx.float32_t; b : Nx.host Nx.float32_t }

  let walk c { w; b } =
    let open Nx.Ptree.Walk in
    let w = field c "w" tensor w in
    let b = field c "b" tensor b in
    { w; b }

  let ptree : (t, Nx.host) Nx.Ptree.t = Nx.Ptree.v walk
end

let fill i n = Array.init n (fun j -> sin (float_of_int ((i * 7919) + j)))

let wb i =
  {
    Wb.w = Nx.create Nx.float32 [| 4; 3 |] (fill i 12);
    b = Nx.create Nx.float32 [| 3 |] (fill (i + 1) 3);
  }

let target = lazy (wb 3)

let grads (x : Wb.t) =
  let t = Lazy.force target in
  { Wb.w = Nx.mul_s (Nx.sub x.w t.w) 2.0; b = Nx.mul_s (Nx.sub x.b t.b) 2.0 }

let floats x = Nx.to_array (Nx.cast Nx.float64 x)

let compiles state ~init ~step () =
  Compiled.here ();
  let both = Nx.Ptree.pair Wb.ptree (state Wb.ptree) in
  let body (params, st) = step st ~params ~grads:(grads params) in
  let run f =
    let rec go k x = if k = 0 then x else go (k - 1) (f x) in
    let params = wb 1 in
    go steps (params, init Wb.ptree params)
  in
  let eager = run body in
  let compiled =
    let f = Rune.jit Nx.Ptree.(both @-> returns both) body in
    run (fun x -> f (Nx.Ptree.donate both x))
  in
  ignore
    (Nx.Ptree.map2 both
       (fun path x y ->
         equal
           ~msg:(Format.asprintf "%a" Nx.Ptree.Path.pp path)
           (array (float 1e-5)) (floats x) (floats y);
         x)
       eager compiled)

let lr = Vega.rate 0.01

let tests =
  [
    test "sgd"
      (compiles Vega.sgd_ptree ~init:Vega.sgd_init ~step:(fun st ->
           Vega.sgd_step Wb.ptree ~lr ~momentum:0.9 st));
    test "lars"
      (compiles Vega.sgd_ptree ~init:Vega.lars_init ~step:(fun st ->
           Vega.lars_step Wb.ptree ~lr ~nesterov:true st));
    test "adam"
      (compiles Vega.adam_ptree ~init:Vega.adam_init ~step:(fun st ->
           Vega.adam_step Wb.ptree ~lr st));
    (* [b2 = 0.99] crosses to rectified steps at the sixth. *)
    test "radam"
      (compiles Vega.adam_ptree ~init:Vega.radam_init ~step:(fun st ->
           Vega.radam_step Wb.ptree ~lr ~b2:0.99 st));
    (* The decay at the counter is computed inside the program. *)
    test "adamw under a scheduled decay"
      (compiles Vega.adam_ptree ~init:Vega.adamw_init ~step:(fun st ->
           let weight_decay =
             Vega.Schedule.cosine_decay ~init_value:0.4 ~decay_steps:4 ()
           in
           Vega.adamw_step Wb.ptree ~lr ~weight_decay st));
    (* The rule's answers are constants of the program. *)
    test "lamb under a rule that decays [w] alone"
      (compiles Vega.adam_ptree ~init:Vega.lamb_init ~step:(fun st ->
           let decays path _ = Nx.Ptree.Path.to_string path = "w" in
           let weight_decay = Vega.rate 0.1 in
           Vega.lamb_step Wb.ptree ~lr ~weight_decay ~decays st));
    test "lamb"
      (compiles Vega.adam_ptree ~init:Vega.lamb_init ~step:(fun st ->
           Vega.lamb_step Wb.ptree ~lr st));
    (* The rule's answers are constants of the program. *)
    test "lars under a rule that adapts [w] alone"
      (compiles Vega.sgd_ptree ~init:Vega.lars_init ~step:(fun st ->
           let adapts path _ = Nx.Ptree.Path.to_string path = "w" in
           Vega.lars_step Wb.ptree ~lr ~adapts st));
    test "rmsprop"
      (compiles Vega.rmsprop_ptree ~init:Vega.rmsprop_init ~step:(fun st ->
           Vega.rmsprop_step Wb.ptree ~lr ~momentum:0.9 st));
    test "adagrad"
      (compiles Vega.adagrad_ptree ~init:Vega.adagrad_init ~step:(fun st ->
           Vega.adagrad_step Wb.ptree ~lr st));
    test "adan"
      (compiles Vega.adan_ptree ~init:Vega.adan_init ~step:(fun st ->
           Vega.adan_step Wb.ptree ~lr st));
    test "lion"
      (compiles Vega.lion_ptree ~init:Vega.lion_init ~step:(fun st ->
           Vega.lion_step Wb.ptree ~lr st));
    test "adafactor"
      (compiles Vega.adafactor_ptree
         ~init:(fun p x -> Vega.adafactor_init p x)
         ~step:(fun st ->
           let lr step =
             Nx.mul_s (Nx.rsqrt (Nx.cast Nx.float32 (Nx.add_s step 1l))) 1e-2
           in
           Vega.adafactor_step Wb.ptree ~lr st));
    (* Six steps fill a history of three and evict from it. *)
    test "lbfgs"
      (compiles Vega.lbfgs_ptree
         ~init:(fun p x -> Vega.lbfgs_init p ~history:3 x)
         ~step:(fun st ~params ~grads ->
           let st = Vega.lbfgs_step Wb.ptree ~lr grads { st with params } in
           (st.params, st)));
  ]

(* Muon's leaves: a wide and a tall matrix, a square one, a kernel read as one
   matrix, a stack of matrices, a bfloat16 matrix and a complex matrix. *)
module Mats = struct
  type t = {
    wide : Nx.host Nx.float32_t;
    tall : Nx.host Nx.float32_t;
    square : Nx.host Nx.float32_t;
    kernel : Nx.host Nx.float32_t;
    stack : Nx.host Nx.float32_t;
    half : Nx.host Nx.bfloat16_t;
    z : Nx.host Nx.complex64_t;
  }

  let walk c { wide; tall; square; kernel; stack; half; z } =
    let open Nx.Ptree.Walk in
    let wide = field c "wide" tensor wide in
    let tall = field c "tall" tensor tall in
    let square = field c "square" tensor square in
    let kernel = field c "kernel" tensor kernel in
    let stack = field c "stack" tensor stack in
    let half = field c "half" tensor half in
    let z = field c "z" tensor z in
    { wide; tall; square; kernel; stack; half; z }

  let ptree : (t, Nx.host) Nx.Ptree.t = Nx.Ptree.v walk
  let names = [ "wide"; "tall"; "square"; "kernel"; "stack"; "half"; "z" ]

  (* The shapes of the real leaves, in [names]' order, and the complex
     leaf's. *)
  let shapes =
    [
      [| 3; 5 |];
      [| 5; 3 |];
      [| 4; 4 |];
      [| 2; 3; 2; 2 |];
      [| 3; 2; 4 |];
      [| 3; 4 |];
    ]

  let z_shape = [| 2; 3 |]

  (* The values of each real leaf, in C order, then the parts of [z]. *)
  type values = float array list * (float array * float array)

  let v ((reals, (re, im)) : values) =
    match List.map2 (Nx.create Nx.float32) shapes reals with
    | [ wide; tall; square; kernel; stack; half ] ->
        let half = Nx.cast Nx.bfloat16 half in
        let z = Array.map2 (fun re im -> { Complex.re; im }) re im in
        let z = Nx.create Nx.complex64 z_shape z in
        { wide; tall; square; kernel; stack; half; z }
    | _ -> invalid_arg "Mats.v: expected an array of values per real leaf"

  (* [zero mask values] is [values] with leaf [i] zero where [mask.(i)]. *)
  let zero mask ((reals, (re, im)) : values) : values =
    let wipe i a = if mask.(i) then Array.map (fun _ -> 0.0) a else a in
    let z = List.length reals in
    (List.mapi wipe reals, (wipe z re, wipe z im))

  let gen : values Gen.t =
    let open Gen in
    let leaf shape =
      array
        ~size:(constant (Array.fold_left ( * ) 1 shape))
        (float_range (-4.0) 4.0)
    in
    let reals =
      List.fold_right
        (fun shape rest ->
          let+ x = leaf shape and+ xs = rest in
          x :: xs)
        shapes (constant [])
    in
    pair reals (pair (leaf z_shape) (leaf z_shape))
end

(* A Muon step compiled once gives the eager step from any parameters,
   gradients and velocity. A third of the leaves have a zero gradient and a
   zero velocity, as a matrix under a zero-initialised projection has at its
   first step: such a leaf steps by its decay alone, compiled too, where the
   quotient it does not select is [0 / 0].

   The rate is one, so that a parameter moves by its element of the step:
   compiled sums associate apart from eager ones, and the iteration grows a
   rounding error by under [500]. The bfloat16 leaf's stores draw alike
   compiled and eager, so they are a spacing apart at most where their float32
   values differ, [2^-5] for a magnitude below [8]. *)
let muon_compiles =
  let both = Nx.Ptree.pair Mats.ptree (Vega.sgd_ptree Mats.ptree) in
  (* The kernel is one matrix, and the stack its matrices along its first
     axis. *)
  let stacks path _ =
    if Nx.Ptree.Path.to_string path = "stack" then 1 else 0
  in
  let body grads (params, st) =
    Vega.muon_step Mats.ptree ~lr:(Vega.rate 1.0) ~stacks st ~params ~grads
  in
  let compiled =
    lazy (Rune.jit Nx.Ptree.(Mats.ptree @-> both @-> returns both) body)
  in
  let gen =
    let open Gen in
    let zeroed =
      array
        ~size:(constant (List.length Mats.names))
        (frequency [ (1, constant true); (2, constant false) ])
    in
    quad Mats.gen Mats.gen Mats.gen zeroed
  in
  prop ~count:50 "muon steps as eager from any leaves" gen
    (fun (params, grads, velocity, zeroed) ->
      Compiled.here ();
      List.iteri
        (fun i name -> cover ("a zero momentum in " ^ name) zeroed.(i))
        Mats.names;
      cover "a nonzero momentum" (Array.exists not zeroed);
      let grads = Mats.v (Mats.zero zeroed grads)
      and velocity = Mats.v (Mats.zero zeroed velocity) in
      let st = { Vega.velocity; step = Nx.scalar Nx.int32 4l } in
      let x = (Mats.v params, st) in
      let eager = body grads x in
      let compiled = Lazy.force compiled grads x in
      (* A leaf's floats, a complex one's as its two parts. *)
      let parts (type v s) (x : (v, s, _) Nx.t) =
        match Nx.Dtype.kind (Nx.dtype x) with
        | Complex ->
            Nx.to_array
              (Nx.stack [ Nx.real Nx.float64 x; Nx.imag Nx.float64 x ])
        | Float | Signed | Unsigned | Boolean -> floats x
      in
      let tol (type v s) (x : (v, s, _) Nx.t) =
        match Nx.dtype x with Bfloat16 -> 0x1p-5 +. 1e-3 | _ -> 1e-3
      in
      ignore
        (Nx.Ptree.map2 both
           (fun path x y ->
             equal
               ~msg:(Format.asprintf "%a" Nx.Ptree.Path.pp path)
               (array (float (tol x)))
               (parts x) (parts y);
             x)
           eager compiled))

(* A Muon step over leaves cut across two software devices compiles, and
   steps as the eager step at the same placements: a wide matrix cut along
   its rows, the shorter axis, a tall one cut along its rows, a square one
   cut along its rows and one along its columns, and a stack cut along its
   stack axis. Each result lies where its leaf lay. The tolerance is
   [muon_compiles]'. *)
let test_muon_cut_compiles () =
  Compiled.here ();
  let device name = Result.get_ok (Rig.software name) in
  let module S = (val Nx.devices [ device "vega-jit-0"; device "vega-jit-1" ])
  in
  let leaves = Nx.Ptree.(list tensor) in
  let both = Nx.Ptree.pair leaves (Vega.sgd_ptree leaves) in
  let stacks _ shape = Array.length shape - 2 in
  let body grads (params, st) =
    Vega.muon_step leaves ~lr:(Vega.rate 1.0) ~stacks st ~params ~grads
  in
  let leaf i (shape, axis) =
    let size = Array.fold_left ( * ) 1 shape in
    Nx.place (S.split ~axis) (Nx.create Nx.float32 shape (fill i size))
  in
  let cut =
    [
      ([| 3; 6 |], 0);
      ([| 6; 3 |], 0);
      ([| 4; 4 |], 0);
      ([| 4; 4 |], 1);
      ([| 2; 3; 4 |], 0);
    ]
  in
  let made i = List.mapi (fun k leaf_at -> leaf (i + k) leaf_at) cut in
  let st = { Vega.velocity = made 9; step = Nx.scalar_at S.on Nx.int32 4l } in
  let x = (made 1, st) and grads = made 5 in
  let eager = body grads x in
  let before = Rune.evaluations () in
  let compiled =
    Rune.jit Nx.Ptree.(leaves @-> both @-> returns both) body grads x
  in
  equal ~msg:"the step compiled" int 0 (Rune.evaluations () - before);
  let where x = Format.asprintf "%a" Nx.Placement.pp (Nx.placement x) in
  ignore
    (Nx.Ptree.map2 both
       (fun path x y ->
         let msg = Format.asprintf "%a" Nx.Ptree.Path.pp path in
         equal ~msg:(msg ^ ", where it lies") string (where x) (where y);
         equal ~msg (array (float 1e-3)) (floats x) (floats y);
         x)
       eager compiled)

(* A loss-scaled Adam step compiles once and follows the eager steps, through a
   step whose gradients overflow: [poison] is added to every gradient, [0.] but
   at the third step, where it is an infinity. *)
let test_loss_scaled_compiles () =
  Compiled.here ();
  let both = Nx.Ptree.pair Wb.ptree (Vega.adam_ptree Wb.ptree) in
  let all = Nx.Ptree.pair both (Nx.Ptree.v Vega.Loss_scale.walk) in
  let body poison ((params, st), ls) =
    let g = grads params in
    let scaled x = Nx.add (Vega.Loss_scale.scale ls x) poison in
    let grads = { Wb.w = scaled g.w; b = scaled g.b } in
    Vega.Loss_scale.step ~growth_interval:2 Wb.ptree both ls ~grads
      (fun grads -> Vega.adam_step Wb.ptree ~lr st ~params ~grads)
      (params, st)
  in
  let run f =
    let rec go k x =
      if k = steps then x
      else
        let bad = if k = 2 then Float.infinity else 0.0 in
        go (k + 1) (f (Nx.scalar Nx.float32 bad) x)
    in
    let params = wb 1 in
    go 0
      ( (params, Vega.adam_init Wb.ptree params),
        Vega.Loss_scale.dynamic ~init:1024.0 Nx.Host.on )
  in
  let eager = run body in
  let compiled =
    let f = Rune.jit Nx.Ptree.(tensor @-> all @-> returns all) body in
    run (fun poison x -> f poison (Nx.Ptree.donate all x))
  in
  equal ~msg:"one backoff and two growths" float_exact 2048.0
    (Nx.item [] (snd compiled).Vega.Loss_scale.scale);
  ignore
    (Nx.Ptree.map2 all
       (fun path x y ->
         equal
           ~msg:(Format.asprintf "%a" Nx.Ptree.Path.pp path)
           (array (float 1e-5)) (floats x) (floats y);
         x)
       eager compiled)

(* RAdam at [b2 = 0.9999], compiled in float32: the rectified steps 6 to 12 move
   as far as eager float64 ones to within 1.5e-4 (2e-5 eagerly; the float32 [1 -
   pow b2 t] was off by 3.5%). The remaining error is float32's [rho = rho_inf -
   tail], a difference of two terms near 19999 whose absolute error is about
   2e-3; compiled code rounds the rest of the rectification differently ([1 -
   b^t] itself agrees with float64 to 1.5e-7 compiled). *)
let test_radam_compiled_rectification () =
  Compiled.here ();
  let target64 = Nx.create Nx.float64 [| 3 |] [| 1.0; -2.0; 0.5 |] in
  let target32 = Nx.cast Nx.float32 target64 in
  let p = Nx.Ptree.tensor in
  let step target (params, st) =
    let grads = Nx.mul_s (Nx.sub params target) 2.0 in
    Vega.radam_step p ~lr:(Vega.rate 0.1) ~b2:0.9999 st ~params ~grads
  in
  let path f params =
    let rec go k x acc =
      if k = 12 then List.rev acc
      else
        let x = f x in
        go (k + 1) x (Nx.to_array (Nx.cast Nx.float64 (fst x)) :: acc)
    in
    let path = go 0 (params, Vega.radam_init p params) [] in
    Array.map2 ( -. ) (List.nth path 11) (List.nth path 5)
  in
  let both = Nx.Ptree.pair p (Vega.adam_ptree p) in
  let compiled =
    let f = Rune.jit Nx.Ptree.(both @-> returns both) (step target32) in
    path (fun x -> f (Nx.Ptree.donate both x)) (Nx.zeros Nx.float32 [| 3 |])
  in
  let exact = path (step target64) (Nx.zeros Nx.float64 [| 3 |]) in
  equal (array (float_rel ~rel:3e-4 ~abs:0.0)) exact compiled

(* A compiled polynomial decay takes eager's values through the decay and after
   it, where it stays at [end_value]: its base is exactly zero there. *)
let test_polynomial_decay_compiles () =
  Compiled.here ();
  List.iter
    (fun power ->
      let s =
        Vega.Schedule.polynomial_decay ~init_value:1.0 ~end_value:0.1
          ~decay_steps:10 ~power ()
      in
      let g = Rune.jit' s in
      for k = 0 to 20 do
        let step = Nx.scalar Nx.int32 (Int32.of_int k) in
        equal
          ~msg:(Printf.sprintf "power %g, step %d" power k)
          (float 1e-6)
          (Nx.item [] (s step))
          (Nx.item [] (g step))
      done)
    [ 0.5; 0.7; 1.0; 2.0 ]

(* One step on bfloat16 leaves, eager and compiled from equal inputs, at a
   counter past zero. The inputs make every float32 value the step computes
   exact, whatever order the compiled program computes in: the parameters,
   gradients and averages lie on bfloat16's grid in [1, 2), the rate is a
   power of two, and the averages' weights are a half. So the stores differ
   only if the draws do, and the draws must be equal. *)
let half_n = 4096

let grid i = 1.0 +. (Float.of_int (i mod 128) /. 128.0)
let half_leaf f = Nx.create Nx.bfloat16 [| half_n |] (Array.init half_n f)

let half_agrees state ~init ~step () =
  Compiled.here ();
  let p = Nx.Ptree.tensor in
  let both = Nx.Ptree.pair p (state p) in
  let params = half_leaf grid and grads = half_leaf (fun i -> grid (i * 7)) in
  let body (params, st) = step st ~params ~grads in
  let x = (params, init p params) in
  let eager = body x in
  let compiled = Rune.jit Nx.Ptree.(both @-> returns both) body x in
  let found = ref [] in
  let compare (type v r) path (x : (v, r, _) Nx.t) y =
    let bits x = Nx.to_array (Nx.cast Nx.int64 (Nx.bitcast Nx.uint16 x)) in
    let ints x = Nx.to_array (Nx.cast Nx.int64 x) in
    let a, b =
      match Nx.dtype x with
      | Bfloat16 -> (bits x, bits y)
      | _ -> (ints x, ints y)
    in
    Array.iteri
      (fun i a ->
        if a <> b.(i) then
          found :=
            Format.asprintf "%a[%d]: %Lx and %Lx" Nx.Ptree.Path.pp path i a
              b.(i)
            :: !found)
      a;
    x
  in
  ignore (Nx.Ptree.map2 both compare eager compiled);
  equal (list string) [] (List.rev !found)

(* The states start at the counter 7. *)
let seven = Nx.scalar Nx.int32 7l
let lr2 = Vega.rate 0x1p-9

let half_tests =
  let p = Nx.Ptree.tensor in
  [
    test "sgd"
      (half_agrees Vega.sgd_ptree
         ~init:(fun p x -> { (Vega.sgd_init p x) with step = seven })
         ~step:(fun st -> Vega.sgd_step p ~lr:lr2 st));
    test "lion"
      (half_agrees Vega.lion_ptree
         ~init:(fun _ _ ->
           { Vega.mu = half_leaf (fun i -> grid (i * 3)); step = seven })
         ~step:(fun st -> Vega.lion_step p ~lr:lr2 ~b1:0.5 ~b2:0.5 st));
  ]

(* Where a step's gradients come from: an argument the caller keeps, one it
   donates, or computed in the program from the parameters. *)
type grads = Kept | Donated | Computed

(* On the host a value's memory is its array's. *)
let memory x = Nx.Repr.read ~by:"test" x Nx_array.buffer
let buffers s x = Nx.Ptree.fold s (fun _ t acc -> memory t :: acc) x []

(* The paths of [y]'s leaves under [s] whose memory no [lent] buffer held, but
   for the state's copies of the gradients, the paths [kept], where the
   gradients are not donated, and for complex leaves unless [complex]: the rule
   excepts them in every step but L-BFGS. *)
let elsewhere ?(complex = true) s ~lent ~kept grads y =
  let real (type v r) (t : (v, r, _) Nx.t) =
    match Nx.Dtype.kind (Nx.dtype t) with Complex -> false | _ -> true
  in
  let fresh path t acc =
    let path = Nx.Ptree.Path.to_string path in
    let bound = grads = Donated || not (List.mem path kept) in
    let lent = List.exists (Rig.Buffer.overlaps (memory t)) lent in
    if bound && (complex || real t) && not lent then path :: acc else acc
  in
  List.rev (Nx.Ptree.fold s fresh y [])

(* vega.mli's Memory rule: compiled over a donated structure [s] holding the
   parameters and the state, a step stores each new leaf in memory a donated
   leaf held. The state's copies of the gradients, the paths [kept], are bound
   only where the gradients are donated too. *)
let in_place (type b) (dt : (float, b) Nx.dtype) ?(rows = 1) ?(kept = []) grads
    s ~init ~(params : _ -> (float, b, Nx.host) Nx.t) ~update () =
  Compiled.here ();
  let p = Nx.Ptree.tensor in
  let leaf () = Nx.ones dt (if rows = 1 then [| 256 |] else [| rows; 16 |]) in
  let x = init (leaf ()) in
  let lent, y =
    match grads with
    | Kept ->
        let f = Rune.jit Nx.Ptree.(pair s p @-> returns s) update in
        let lent = buffers s x in
        (lent, f (Nx.Ptree.donate s x, leaf ()))
    | Donated ->
        let args = Nx.Ptree.pair s p in
        let f = Rune.jit Nx.Ptree.(args @-> returns s) update in
        let g = leaf () in
        let lent = buffers s x @ buffers p g in
        (lent, f (Nx.Ptree.donate args (x, g)))
    | Computed ->
        let loss x = Nx.div_s (Nx.sum (Nx.square (Nx.sub_s x 0.5))) 2.0 in
        let step x = update (x, Rune.grad p loss (params x)) in
        let f = Rune.jit Nx.Ptree.(s @-> returns s) step in
        let lent = buffers s x in
        (lent, f (Nx.Ptree.donate s x))
  in
  equal ~msg:"results in new memory" (list string) []
    (elsewhere s ~lent ~kept grads y)

(* The Memory rule over a leaf cut across two software devices: each device's
   window of the row statistic [adafactor_init] makes lies in memory of its own,
   which a compiled step over it, donated, takes. So no device holds memory of
   that window more after the step than before it. *)
let test_adafactor_cut_in_place () =
  Compiled.here ();
  let device name = Result.get_ok (Rig.software name) in
  let devices = [ device "vega-lend-0"; device "vega-lend-1" ] in
  let module S = (val Nx.devices devices) in
  let rows = 1 lsl 14 in
  let p = Nx.Ptree.tensor in
  let made () =
    let x = Nx.place (S.split ~axis:0) (Nx.full Nx.float32 [| rows; 4 |] 0.5) in
    (Vega.adafactor_init p (Nx.add x (Nx.zeros_like x))).nu_row
  in
  let f = Rune.jit Nx.Ptree.(p @-> returns p) (fun r -> Nx.add_s r 1.) in
  let settled d =
    for _ = 1 to 4 do
      Gc.full_major ();
      ignore (Rig.Buffer.create d 0);
      Rig.free_cache d
    done;
    Rig.allocated d
  in
  ignore (f (Nx.donate (made ())));
  let r = made () in
  let before = List.map settled devices in
  let y = f (Nx.donate r) in
  List.iter2
    (fun d before ->
      less
        ~msg:(Rig.name d ^ ": no memory of the row statistic's window")
        int
        ~than:(4 * rows / 2)
        (Rig.allocated d - before))
    devices before;
  ignore (Sys.opaque_identity y)

let in_place_tests =
  let p = Nx.Ptree.tensor in
  let label name dt grads =
    let from =
      match grads with
      | Kept -> "gradients kept"
      | Donated -> "gradients donated"
      | Computed -> "gradients computed"
    in
    Printf.sprintf "%s over a %s leaf, %s" name (Nx.Dtype.name dt) from
  in
  let row name dt ?rows ?kept grads state ~init ~step =
    let s = Nx.Ptree.pair p (state p) in
    test (label name dt grads)
      (in_place dt ?rows ?kept grads s
         ~init:(fun x -> (x, init p x))
         ~params:fst
         ~update:(fun ((params, st), grads) -> step p st ~params ~grads))
  in
  let lbfgs dt grads =
    test (label "lbfgs" dt grads)
      (in_place dt ~kept:[ "grads" ] grads (Vega.lbfgs_ptree p)
         ~init:(Vega.lbfgs_init p ~history:4)
         ~params:(fun (st : (_, _) Vega.lbfgs_state) -> st.params)
         ~update:(fun (st, grads) -> Vega.lbfgs_step p ~lr:lr2 grads st))
  in
  let any dt grads =
    [
      row "sgd" dt grads Vega.sgd_ptree ~init:Vega.sgd_init ~step:(fun p st ->
          Vega.sgd_step p ~lr:lr2 st);
      row "sgd with momentum" dt grads Vega.sgd_ptree ~init:Vega.sgd_init
        ~step:(fun p st -> Vega.sgd_step p ~lr:lr2 ~momentum:0.9 st);
      row "lars" dt grads Vega.sgd_ptree ~init:Vega.lars_init ~step:(fun p st ->
          Vega.lars_step p ~lr:lr2 st);
      row "lion" dt grads Vega.lion_ptree ~init:Vega.lion_init
        ~step:(fun p st -> Vega.lion_step p ~lr:lr2 st);
      row "muon" dt grads ~rows:16 Vega.sgd_ptree ~init:Vega.muon_init
        ~step:(fun p st -> Vega.muon_step p ~lr:lr2 st);
      lbfgs dt grads;
    ]
  in
  let squared dt grads =
    [
      row "adam" dt grads Vega.adam_ptree ~init:Vega.adam_init
        ~step:(fun p st -> Vega.adam_step p ~lr:lr2 st);
      row "adamw" dt grads Vega.adam_ptree ~init:Vega.adamw_init
        ~step:(fun p st -> Vega.adamw_step p ~lr:lr2 st);
      row "radam" dt grads Vega.adam_ptree ~init:Vega.radam_init
        ~step:(fun p st -> Vega.radam_step p ~lr:lr2 st);
      row "lamb" dt grads Vega.adam_ptree ~init:Vega.lamb_init
        ~step:(fun p st -> Vega.lamb_step p ~lr:lr2 st);
      row "rmsprop" dt grads Vega.rmsprop_ptree ~init:Vega.rmsprop_init
        ~step:(fun p st -> Vega.rmsprop_step p ~lr:lr2 st);
      row "rmsprop with momentum" dt grads Vega.rmsprop_ptree
        ~init:Vega.rmsprop_init ~step:(fun p st ->
          Vega.rmsprop_step p ~lr:lr2 ~momentum:0.9 st);
      row "adagrad" dt grads Vega.adagrad_ptree ~init:Vega.adagrad_init
        ~step:(fun p st -> Vega.adagrad_step p ~lr:lr2 st);
      row "adan" dt grads ~kept:[ "1.prev_grads" ] Vega.adan_ptree
        ~init:Vega.adan_init ~step:(fun p st -> Vega.adan_step p ~lr:lr2 st);
      row "adafactor" dt grads Vega.adafactor_ptree
        ~init:(fun p x -> Vega.adafactor_init p x)
        ~step:(fun p st -> Vega.adafactor_step p ~lr:lr2 st);
      row "adafactor, factored," dt grads ~rows:16 Vega.adafactor_ptree
        ~init:(fun p x -> Vega.adafactor_init p x)
        ~step:(fun p st -> Vega.adafactor_step p ~lr:lr2 st);
    ]
  in
  let every dt grads = any dt grads @ squared dt grads in
  let bf16 = Nx.bfloat16 and f32 = Nx.float32 in
  List.concat_map (every bf16) [ Kept; Donated; Computed ]
  @ List.concat_map (every f32) [ Kept; Computed ]
  @ any Nx.float16 Kept

(* The Memory rule beside complex leaves: a structure of a float32 and a
   complex64 leaf, [16 x 16] each, compiled over the donated parameters and
   state. The float32 leaf's results take donated memory, and so do the complex
   leaf's under L-BFGS; under the other steps they are the rule's exception. *)
let mixed_in_place ?(kept = []) ?complex grads s ~init ~update () =
  Compiled.here ();
  let p = Nx.Ptree.(pair tensor tensor) in
  let leaf () =
    let part v = Nx.full Nx.float32 [| 16; 16 |] v in
    (part 1., Nx.complex Nx.complex64 ~re:(part 1.) ~im:(part 0.5))
  in
  let x = init (leaf ()) in
  let lent, y =
    match grads with
    | Kept ->
        let f = Rune.jit Nx.Ptree.(pair s p @-> returns s) update in
        let lent = buffers s x in
        (lent, f (Nx.Ptree.donate s x, leaf ()))
    | Donated | Computed ->
        let args = Nx.Ptree.pair s p in
        let f = Rune.jit Nx.Ptree.(args @-> returns s) update in
        let g = leaf () in
        let lent = buffers s x @ buffers p g in
        (lent, f (Nx.Ptree.donate args (x, g)))
  in
  equal ~msg:"results in new memory" (list string) []
    (elsewhere ?complex s ~lent ~kept grads y)

let mixed_tests =
  let p = Nx.Ptree.(pair tensor tensor) in
  let label name grads =
    let from =
      match grads with
      | Kept -> "gradients kept"
      | Donated | Computed -> "gradients donated"
    in
    Printf.sprintf "%s beside a complex64 leaf, %s" name from
  in
  let row name ?kept grads state ~init ~step =
    let s = Nx.Ptree.pair p (state p) in
    test (label name grads)
      (mixed_in_place ?kept grads s
         ~init:(fun x -> (x, init p x))
         ~complex:false
         ~update:(fun ((params, st), grads) -> step p st ~params ~grads))
  in
  let rows grads =
    [
      row "sgd with momentum" grads Vega.sgd_ptree ~init:Vega.sgd_init
        ~step:(fun p st -> Vega.sgd_step p ~lr:lr2 ~momentum:0.9 st);
      row "lion" grads Vega.lion_ptree ~init:Vega.lion_init ~step:(fun p st ->
          Vega.lion_step p ~lr:lr2 st);
      row "muon" grads Vega.sgd_ptree ~init:Vega.muon_init ~step:(fun p st ->
          Vega.muon_step p ~lr:lr2 st);
      row "adam" grads Vega.adam_ptree ~init:Vega.adam_init ~step:(fun p st ->
          Vega.adam_step p ~lr:lr2 st);
      row "lamb" grads Vega.adam_ptree ~init:Vega.lamb_init ~step:(fun p st ->
          Vega.lamb_step p ~lr:lr2 st);
      row "adan" grads ~kept:[ "1.prev_grads.0" ] Vega.adan_ptree
        ~init:Vega.adan_init ~step:(fun p st -> Vega.adan_step p ~lr:lr2 st);
      row "adafactor, factored," grads Vega.adafactor_ptree
        ~init:(fun p x -> Vega.adafactor_init p x)
        ~step:(fun p st -> Vega.adafactor_step p ~lr:lr2 st);
      test (label "lbfgs" grads)
        (mixed_in_place ~kept:[ "grads.0"; "grads.1" ] grads
           (Vega.lbfgs_ptree p) ~init:(Vega.lbfgs_init p ~history:4)
           ~update:(fun (st, grads) -> Vega.lbfgs_step p ~lr:lr2 grads st));
    ]
  in
  rows Kept @ rows Donated

(* A baseline, not a promise: the bytes an element a compiled step holds beyond
   its donated state, as today's compiler schedules it. vega.mli promises only
   where the results lie (its Memory rule); what else a step stores is tolk's. A
   row that moves records a change there or in a step's arithmetic, to be
   explained before the table is corrected. A cell is the growth of
   [Rune.footprint] between two sizes of a leaf over the growth in elements, so
   the scalars a step holds cancel. "alone" takes the gradients as an argument
   the caller keeps; "full" computes them in the program, as the gradient of
   [sum ((x - 0.5)^2) / 2]. A step that refuses the dtype reads "refused". *)
type stage = Alone | Full

let footprint (type b) stage (dt : (float, b) Nx.dtype) shape s ~init
    ~(params : _ -> (float, b, Nx.host) Nx.t) ~update =
  let p = Nx.Ptree.tensor in
  let leaf () = Nx.ones dt shape in
  let x = init (leaf ()) in
  let bytes =
    match stage with
    | Alone ->
        let f = Nx.Ptree.(pair s p @-> returns s) in
        Rune.footprint f update (Nx.Ptree.donate s x, leaf ())
    | Full ->
        let loss x = Nx.div_s (Nx.sum (Nx.square (Nx.sub_s x 0.5))) 2.0 in
        let step x = update (x, Rune.grad p loss (params x)) in
        Rune.footprint Nx.Ptree.(s @-> returns s) step (Nx.Ptree.donate s x)
  in
  List.fold_left (fun acc (_, n) -> acc + n) 0 bytes

(* A step over [(params, state)], [s] the state's structure. *)
let paired stage dt shape s ~init ~step =
  let p = Nx.Ptree.tensor in
  footprint stage dt shape (Nx.Ptree.pair p s)
    ~init:(fun x -> (x, init p x))
    ~params:fst
    ~update:(fun ((params, st), grads) -> step p st ~params ~grads)

type optimizer =
  | Sgd
  | Sgd_momentum
  | Lars
  | Lion
  | Muon
  | Adam
  | Adamw
  | Radam
  | Lamb
  | Rmsprop
  | Rmsprop_momentum
  | Adagrad
  | Adan
  | Adafactor
  | Adafactor_factored
  | Lbfgs

(* [bytes o stage dt shape] is the footprint of [o]'s step over a leaf of [dt]
   and [shape]. *)
let bytes (type b) o stage (dt : (float, b) Nx.dtype) shape =
  let p = Nx.Ptree.tensor and lr = lr2 in
  let at state ~init ~step = paired stage dt shape (state p) ~init ~step in
  let adafactor_init p x = Vega.adafactor_init p x in
  match o with
  | Sgd ->
      at Vega.sgd_ptree ~init:Vega.sgd_init ~step:(fun p s ->
          Vega.sgd_step p ~lr s)
  | Sgd_momentum ->
      at Vega.sgd_ptree ~init:Vega.sgd_init ~step:(fun p s ->
          Vega.sgd_step p ~lr ~momentum:0.9 s)
  | Lars ->
      at Vega.sgd_ptree ~init:Vega.lars_init ~step:(fun p s ->
          Vega.lars_step p ~lr s)
  | Lion ->
      at Vega.lion_ptree ~init:Vega.lion_init ~step:(fun p s ->
          Vega.lion_step p ~lr s)
  | Muon ->
      at Vega.sgd_ptree ~init:Vega.muon_init ~step:(fun p s ->
          Vega.muon_step p ~lr s)
  | Adam ->
      at Vega.adam_ptree ~init:Vega.adam_init ~step:(fun p s ->
          Vega.adam_step p ~lr s)
  | Adamw ->
      at Vega.adam_ptree ~init:Vega.adamw_init ~step:(fun p s ->
          Vega.adamw_step p ~lr s)
  | Radam ->
      at Vega.adam_ptree ~init:Vega.radam_init ~step:(fun p s ->
          Vega.radam_step p ~lr s)
  | Lamb ->
      at Vega.adam_ptree ~init:Vega.lamb_init ~step:(fun p s ->
          Vega.lamb_step p ~lr s)
  | Rmsprop ->
      at Vega.rmsprop_ptree ~init:Vega.rmsprop_init ~step:(fun p s ->
          Vega.rmsprop_step p ~lr s)
  | Rmsprop_momentum ->
      at Vega.rmsprop_ptree ~init:Vega.rmsprop_init ~step:(fun p s ->
          Vega.rmsprop_step p ~lr ~momentum:0.9 s)
  | Adagrad ->
      at Vega.adagrad_ptree ~init:Vega.adagrad_init ~step:(fun p s ->
          Vega.adagrad_step p ~lr s)
  | Adan ->
      at Vega.adan_ptree ~init:Vega.adan_init ~step:(fun p s ->
          Vega.adan_step p ~lr s)
  | Adafactor | Adafactor_factored ->
      at Vega.adafactor_ptree ~init:adafactor_init ~step:(fun p s ->
          Vega.adafactor_step p ~lr s)
  | Lbfgs ->
      footprint stage dt shape (Vega.lbfgs_ptree p)
        ~init:(Vega.lbfgs_init p ~history:4)
        ~params:(fun (s : (_, _) Vega.lbfgs_state) -> s.params)
        ~update:(fun (s, g) -> Vega.lbfgs_step p ~lr g s)

let test_bytes_baseline () =
  Compiled.here ();
  let vector = ([| 256 |], [| 1024 |])
  and matrix = ([| 16; 16 |], [| 16; 64 |]) in
  let rows =
    [
      ("sgd", Sgd);
      ("sgd with momentum", Sgd_momentum);
      ("lars", Lars);
      ("lion", Lion);
      ("muon", Muon);
      ("adam", Adam);
      ("adamw", Adamw);
      ("radam", Radam);
      ("lamb", Lamb);
      ("rmsprop", Rmsprop);
      ("rmsprop with momentum", Rmsprop_momentum);
      ("adagrad", Adagrad);
      ("adan", Adan);
      ("adafactor", Adafactor);
      ("adafactor, factored", Adafactor_factored);
      ("lbfgs, history 4", Lbfgs);
    ]
  in
  let elements = Array.fold_left ( * ) 1 in
  let cell (type b) o stage (dt : (float, b) Nx.dtype) =
    let small, large =
      match o with Muon | Adafactor_factored -> matrix | _ -> vector
    in
    match (bytes o stage dt small, bytes o stage dt large) with
    | a, b ->
        let n = elements large - elements small in
        Printf.sprintf "%.3f" (float_of_int (b - a) /. float_of_int n)
    | exception Invalid_argument _ -> "refused"
  in
  Printf.printf "%-22s %8s %8s %8s %8s %8s %8s\n" "bytes an element" "alone" ""
    "" "full" "" "";
  Printf.printf "%-22s %8s %8s %8s %8s %8s %8s\n" "" "bf16" "f16" "f32" "bf16"
    "f16" "f32";
  List.iter
    (fun (name, o) ->
      let at stage =
        [
          cell o stage Nx.bfloat16;
          cell o stage Nx.float16;
          cell o stage Nx.float32;
        ]
      in
      Printf.printf "%-22s %s\n" name
        (String.concat " "
           (List.map (Printf.sprintf "%8s") (at Alone @ at Full))))
    rows;
  expect (output ())
  @@ __POS_OF__
       {|
    bytes an element          alone                       full
                               bf16      f16      f32     bf16      f16      f32
    sgd                       0.000    0.000    0.000    0.000    0.000    0.000
    sgd with momentum         0.000    0.000    0.000    2.000    2.000    0.000
    lars                      4.000    4.000    4.000    2.000    2.000    4.000
    lion                      0.000    0.000    0.000    2.000    2.000    4.000
    muon                      8.000    8.000    8.000    8.000    8.000    8.000
    adam                      0.000  refused    0.000    2.000  refused    0.000
    adamw                     0.000  refused    0.000    2.000  refused    0.000
    radam                     0.000  refused    0.000    2.000  refused    0.000
    lamb                      4.000  refused    4.000    4.000  refused    4.000
    rmsprop                   0.000  refused    0.000    2.000  refused    0.000
    rmsprop with momentum     0.000  refused    0.000    2.000  refused    0.000
    adagrad                   0.000  refused    0.000    2.000  refused    0.000
    adan                      2.000  refused    4.000    4.000  refused    4.000
    adafactor                 0.000  refused    0.000    2.000  refused    0.000
    adafactor, factored       4.000  refused    4.000    4.000  refused    4.000
    lbfgs, history 4         18.000   18.000   23.667   18.000   18.000   28.000
    |}

(* Schedules' numbers are data of their program. [Literal] is vega's
   schedules as they were, each number written into the program as a
   literal. The data form gives its bits at every counter, eagerly and
   compiled (compiled against eager is §numerics', not bit for bit), while
   one program serves every set of numbers of a structure. *)
type t = Nx.host Vega.Schedule.t

module type Forms = sig
  val rate : float -> t
  val linear : init_value:float -> end_value:float -> steps:int -> t

  val cosine_decay :
    init_value:float -> decay_steps:int -> ?alpha:float -> unit -> t

  val exponential_decay :
    init_value:float -> decay_rate:float -> decay_steps:int -> t

  val polynomial_decay :
    init_value:float ->
    end_value:float ->
    decay_steps:int ->
    ?power:float ->
    unit ->
    t

  val warmup_cosine :
    init_value:float -> peak_value:float -> warmup_steps:int -> t

  val warmup_cosine_decay :
    init_value:float ->
    peak_value:float ->
    warmup_steps:int ->
    decay_steps:int ->
    ?end_value:float ->
    unit ->
    t

  val cosine_decay_restarts :
    init_value:float ->
    decay_steps:int ->
    ?t_mul:float ->
    ?m_mul:float ->
    ?alpha:float ->
    unit ->
    t

  val one_cycle :
    max_value:float ->
    total_steps:int ->
    ?div_factor:float ->
    ?final_div_factor:float ->
    ?pct_start:float ->
    unit ->
    t

  val piecewise_constant : boundaries:int list -> values:float list -> t
  val join : (int * t) list -> t
end

module Data : Forms = struct
  include Vega.Schedule

  let rate = Vega.rate
end

module Literal : Forms = struct
  let f32 = Nx.float32
  let to_f32 step = Nx.cast f32 step

  (* Cosine annealing factor: 1 -> 0 as ratio goes 0 -> 1. *)
  let cosine_factor ratio =
    Nx.mul_s (Nx.add_s (Nx.cos (Nx.mul_s ratio Float.pi)) 1.0) 0.5

  (* step / steps, clamped to 1. *)
  let clamp_ratio ~steps s =
    Nx.div_s
      (Nx.minimum_s s (float_of_int steps))
      (float_of_int steps)

  let linear ~init_value ~end_value ~steps =
    if steps <= 0 then invalid_arg "Schedule.linear: steps must be positive";
    fun step ->
      let ratio = clamp_ratio ~steps (to_f32 step) in
      Nx.add_s (Nx.mul_s ratio (end_value -. init_value)) init_value

  let cosine_decay ~init_value ~decay_steps ?(alpha = 0.) () =
    if decay_steps <= 0 then
      invalid_arg "Schedule.cosine_decay: decay_steps must be positive";
    fun step ->
      let ratio = clamp_ratio ~steps:decay_steps (to_f32 step) in
      let cosine_val = cosine_factor ratio in
      Nx.mul_s (Nx.add_s (Nx.mul_s cosine_val (1.0 -. alpha)) alpha) init_value

  let exponential_decay ~init_value ~decay_rate ~decay_steps =
    if decay_steps <= 0 then
      invalid_arg "Schedule.exponential_decay: decay_steps must be positive";
    if decay_rate <= 0.0 then
      invalid_arg "Schedule.exponential_decay: decay_rate must be positive";
    fun step ->
      let ratio = Nx.div_s (to_f32 step) (float_of_int decay_steps) in
      Nx.mul_s (Nx.rpow_s decay_rate ratio) init_value

  let polynomial_decay ~init_value ~end_value ~decay_steps ?(power = 1.0) () =
    if decay_steps <= 0 then
      invalid_arg "Schedule.polynomial_decay: decay_steps must be positive";
    let steps = float_of_int decay_steps in
    fun step ->
      (* The fraction left, [(steps - s) / steps], is exactly zero from the end
         of the decay on; [1 - s / steps] can round below it. *)
      let s = Nx.minimum_s (to_f32 step) steps in
      let remaining = Nx.div_s (Nx.rsub_s steps s) steps in
      let poly = Nx.pow_s remaining power in
      Nx.add_s (Nx.mul_s poly (init_value -. end_value)) end_value

  let warmup_cosine ~init_value ~peak_value ~warmup_steps =
    if warmup_steps <= 0 then
      invalid_arg "Schedule.warmup_cosine: warmup_steps must be positive";
    fun step ->
      let ratio = clamp_ratio ~steps:warmup_steps (to_f32 step) in
      let cosine_val = Nx.rsub_s 1.0 (cosine_factor ratio) in
      Nx.add_s (Nx.mul_s cosine_val (peak_value -. init_value)) init_value

  let warmup_cosine_decay ~init_value ~peak_value ~warmup_steps ~decay_steps
      ?(end_value = 0.) () =
    if warmup_steps <= 0 then
      invalid_arg "Schedule.warmup_cosine_decay: warmup_steps must be positive";
    if decay_steps <= 0 then
      invalid_arg "Schedule.warmup_cosine_decay: decay_steps must be positive";
    fun step ->
      let s = to_f32 step in
      let warm_ratio = clamp_ratio ~steps:warmup_steps s in
      let linear_part =
        Nx.add_s (Nx.mul_s warm_ratio (peak_value -. init_value)) init_value
      in
      let decay_step =
        Nx.maximum_s (Nx.sub_s s (float_of_int warmup_steps)) 0.0
      in
      let decay_ratio = clamp_ratio ~steps:decay_steps decay_step in
      let decay_part =
        Nx.add_s
          (Nx.mul_s (cosine_factor decay_ratio) (peak_value -. end_value))
          end_value
      in
      Nx.where
        (Nx.greater_s s (float_of_int warmup_steps))
        decay_part linear_part

  let cosine_decay_restarts ~init_value ~decay_steps ?(t_mul = 1.0)
      ?(m_mul = 1.0) ?(alpha = 0.) () =
    if decay_steps <= 0 then
      invalid_arg
        "Schedule.cosine_decay_restarts: decay_steps must be positive";
    if t_mul < 1.0 then
      invalid_arg "Schedule.cosine_decay_restarts: t_mul must be at least 1";
    if m_mul <= 0.0 then
      invalid_arg "Schedule.cosine_decay_restarts: m_mul must be positive";
    let first = float_of_int decay_steps in
    let anneal cycle ratio =
      let amp = Nx.mul_s (Nx.rpow_s m_mul cycle) init_value in
      Nx.mul
        (Nx.add_s (Nx.mul_s (cosine_factor ratio) (1.0 -. alpha)) alpha)
        amp
    in
    (* Exact float comparison is intentional: 1.0 is the unmodified default. *)
    if t_mul = 1.0 then fun step ->
      let s = to_f32 step in
      let cycle = Nx.floor (Nx.div_s s first) in
      let pos = Nx.sub s (Nx.mul_s cycle first) in
      anneal cycle (Nx.div_s pos first)
    else fun step ->
      (* Geometric periods: cycle k spans [start k, start (k+1)) where
         [start k = first * (t_mul^k - 1) / (t_mul - 1)]. Inverting gives
         [k = floor (log q / log t_mul)] with [q = s*(t_mul-1)/first + 1]; the
         two [where]s absorb any float slop at the cycle boundaries. *)
      let s = to_f32 step in
      let start k =
        Nx.mul_s
          (Nx.div_s (Nx.sub_s (Nx.rpow_s t_mul k) 1.0) (t_mul -. 1.0))
          first
      in
      let q = Nx.add_s (Nx.mul_s s ((t_mul -. 1.0) /. first)) 1.0 in
      let k = Nx.floor (Nx.div_s (Nx.log q) (Stdlib.log t_mul)) in
      let k = Nx.where (Nx.less s (start k)) (Nx.sub_s k 1.0) k in
      let k =
        Nx.where
          (Nx.greater_equal s (start (Nx.add_s k 1.0)))
          (Nx.add_s k 1.0) k
      in
      let k = Nx.maximum_s k 0.0 in
      let period = Nx.mul_s (Nx.rpow_s t_mul k) first in
      let pos = Nx.sub s (start k) in
      anneal k (Nx.div pos period)

  let one_cycle ~max_value ~total_steps ?(div_factor = 25.0)
      ?(final_div_factor = 10000.0) ?(pct_start = 0.3) () =
    if total_steps <= 0 then
      invalid_arg "Schedule.one_cycle: total_steps must be positive";
    let warmup_steps = int_of_float (pct_start *. float_of_int total_steps) in
    let decay_steps = total_steps - warmup_steps in
    let init_value = max_value /. div_factor in
    let end_value = max_value /. final_div_factor in
    if warmup_steps <= 0 then fun step ->
      (* All decay: warmup is degenerate, the counter ramps straight down. *)
      let ratio = clamp_ratio ~steps:decay_steps (to_f32 step) in
      Nx.add_s
        (Nx.mul_s (cosine_factor ratio) (max_value -. end_value))
        end_value
    else if decay_steps <= 0 then fun step ->
      (* All warmup: the schedule never leaves its ramp. *)
      let ratio = clamp_ratio ~steps:warmup_steps (to_f32 step) in
      Nx.add_s (Nx.mul_s ratio (max_value -. init_value)) init_value
    else fun step ->
      let s = to_f32 step in
      let warm_ratio = clamp_ratio ~steps:warmup_steps s in
      let linear_part =
        Nx.add_s (Nx.mul_s warm_ratio (max_value -. init_value)) init_value
      in
      let decay_step =
        Nx.maximum_s (Nx.sub_s s (float_of_int warmup_steps)) 0.0
      in
      let decay_ratio = clamp_ratio ~steps:decay_steps decay_step in
      let decay_part =
        Nx.add_s
          (Nx.mul_s (cosine_factor decay_ratio) (max_value -. end_value))
          end_value
      in
      Nx.where
        (Nx.greater_s s (float_of_int warmup_steps))
        decay_part linear_part

  let piecewise_constant ~boundaries ~values =
    let n_boundaries = List.length boundaries in
    let n_values = List.length values in
    if n_values <> n_boundaries + 1 then
      invalid_arg
        (Printf.sprintf
           "Schedule.piecewise_constant: expected %d values for %d boundaries, \
            got %d"
           (n_boundaries + 1) n_boundaries n_values);
    let boundaries = Array.of_list boundaries in
    let values = Array.of_list values in
    for i = 1 to Array.length boundaries - 1 do
      if boundaries.(i) <= boundaries.(i - 1) then
        invalid_arg
          "Schedule.piecewise_constant: boundaries must be strictly increasing"
    done;
    fun step ->
      let s = to_f32 step in
      let acc = ref (Nx.scalar_like s values.(Array.length values - 1)) in
      for i = Array.length boundaries - 1 downto 0 do
        acc :=
          Nx.where
            (Nx.greater_s s (float_of_int boundaries.(i)))
            !acc
            (Nx.scalar_like s values.(i))
      done;
      !acc

  let join segments =
    if segments = [] then
      invalid_arg "Schedule.join: segments must not be empty";
    List.iter
      (fun (n, _) ->
        if n <= 0 then
          invalid_arg "Schedule.join: segment lengths must be positive")
      segments;
    let segments = Array.of_list segments in
    let n_seg = Array.length segments in
    let starts = Array.make n_seg 0 in
    for i = 1 to n_seg - 1 do
      starts.(i) <- starts.(i - 1) + fst segments.(i - 1)
    done;
    fun step ->
      (* Selected last to first: the earliest segment whose span covers the
         relative counter wins. Inactive segments are still computed (at
         out-of-range counters) and discarded by [where]. *)
      let at i = snd segments.(i) (Nx.sub_s step (Int32.of_int starts.(i))) in
      let acc = ref (at (n_seg - 1)) in
      for i = n_seg - 2 downto 0 do
        let rel = Nx.sub_s step (Int32.of_int starts.(i)) in
        acc :=
          Nx.where (Nx.less_s rel (Int32.of_int (fst segments.(i)))) (at i) !acc
      done;
      !acc

  let rate v step = Nx.scalar_at (Nx.placement step) Nx.float32 v
end

(* Each constructor at sets of numbers that share its structure, with the
   number of steps whose thrice the counters reach. *)
module Sets (F : Forms) = struct
  let wcd (init_value, peak_value, warmup_steps, decay_steps, end_value) =
    ( F.warmup_cosine_decay ~init_value ~peak_value ~warmup_steps ~decay_steps
        ~end_value (),
      warmup_steps + decay_steps )

  (* TESSERA's schedule of [--steps], [--lr] and [--warmup]
     (apps/tessera/bin/main.ml). *)
  let tessera (lr, warmup) steps =
    let warmup_steps =
      max 1 (Float.to_int (Float.round (warmup *. Float.of_int steps)))
    in
    F.warmup_cosine_decay ~init_value:0. ~peak_value:lr ~warmup_steps
      ~decay_steps:(max 1 (steps - warmup_steps))
      ()

  let all =
    [
      ("rate", [ (F.rate 0.1, 10); (F.rate 3e-4, 10); (F.rate 0., 10) ]);
      ( "linear",
        [
          (F.linear ~init_value:1e-3 ~end_value:1e-5 ~steps:100, 100);
          (F.linear ~init_value:0.2 ~end_value:0.7 ~steps:37, 37);
        ] );
      ( "cosine_decay",
        [
          (F.cosine_decay ~init_value:0.1 ~decay_steps:100 ~alpha:0.1 (), 100);
          (F.cosine_decay ~init_value:3e-4 ~decay_steps:777 (), 777);
        ] );
      ( "exponential_decay",
        List.map
          (fun (init_value, decay_rate, decay_steps) ->
            ( F.exponential_decay ~init_value ~decay_rate ~decay_steps,
              decay_steps ))
          [ (1e-3, 0.96, 1000); (0.1, 0.5, 100); (3e-4, 0.9, 777) ] );
      ( "polynomial_decay",
        List.map
          (fun (init_value, end_value, decay_steps, power) ->
            ( F.polynomial_decay ~init_value ~end_value ~decay_steps ~power (),
              decay_steps ))
          [
            (1e-3, 1e-5, 1000, 2.0);
            (1e-3, 0., 1000, 0.5);
            (1e-2, 1e-4, 300, 1.0);
          ] );
      ( "warmup_cosine",
        [
          ( F.warmup_cosine ~init_value:0. ~peak_value:1e-3 ~warmup_steps:50,
            50 );
          (F.warmup_cosine ~init_value:1e-5 ~peak_value:0.1 ~warmup_steps:7, 7);
        ] );
      ( "warmup_cosine_decay",
        List.map wcd
          [
            (1e-5, 1e-3, 10, 100, 1e-6);
            (0., 2e-3, 7, 33, 0.);
            (1e-5, 3e-4, 1, 1, 1e-6);
            (0., 1e-3, 100, 9900, 0.);
            (1e-7, 0.1, 500, 99500, 1e-5);
          ] );
      ( "warmup_cosine_decay at TESSERA's run lengths",
        [
          (tessera (8e-4, 0.05) 200, 200);
          (tessera (2e-3, 0.1) 300, 300);
          (tessera (8e-4, 0.05) 3000, 3000);
        ] );
      ( "cosine_decay_restarts",
        [
          ( F.cosine_decay_restarts ~init_value:1e-3 ~decay_steps:100 ~m_mul:0.9
              (),
            100 );
          ( F.cosine_decay_restarts ~init_value:1e-3 ~decay_steps:250 ~m_mul:0.5
              ~alpha:0.1 (),
            250 );
        ] );
      ( "cosine_decay_restarts with geometric periods",
        [
          ( F.cosine_decay_restarts ~init_value:1.0 ~decay_steps:10 ~t_mul:2.0
              ~m_mul:0.5 (),
            100 );
          ( F.cosine_decay_restarts ~init_value:3e-4 ~decay_steps:17 ~t_mul:1.5
              ~alpha:0.1 (),
            200 );
        ] );
      ( "one_cycle",
        [
          (F.one_cycle ~max_value:1.0 ~total_steps:100 (), 100);
          ( F.one_cycle ~max_value:3e-3 ~total_steps:1000 ~div_factor:10.
              ~final_div_factor:1e3 ~pct_start:0.25 (),
            1000 );
        ] );
      ( "one_cycle without warmup",
        [
          (F.one_cycle ~max_value:1.0 ~total_steps:3 ~pct_start:0.2 (), 3);
          (F.one_cycle ~max_value:0.5 ~total_steps:4 ~pct_start:0.1 (), 4);
        ] );
      ( "one_cycle without decay",
        [
          (F.one_cycle ~max_value:1.0 ~total_steps:10 ~pct_start:1.0 (), 10);
          (F.one_cycle ~max_value:2e-3 ~total_steps:7 ~pct_start:1.0 (), 7);
        ] );
      ( "piecewise_constant",
        [
          ( F.piecewise_constant ~boundaries:[ 100; 200 ]
              ~values:[ 0.1; 0.01; 0.001 ],
            200 );
          ( F.piecewise_constant ~boundaries:[ 7; 50 ]
              ~values:[ 1.0; 0.3; 2e-4 ],
            50 );
        ] );
      ( "join",
        [
          ( F.join
              [
                (10, F.rate 1.0);
                (20, F.linear ~init_value:1.0 ~end_value:0. ~steps:20);
              ],
            30 );
          ( F.join
              [
                (30, F.rate 3e-4);
                (5, F.linear ~init_value:0.5 ~end_value:2e-3 ~steps:5);
              ],
            35 );
        ] );
    ]
end

module Data_sets = Sets (Data)
module Literal_sets = Sets (Literal)

let bits y = Array.map Int32.bits_of_float (Nx.to_array y)
let counters n = Nx.init Nx.int32 [| n |] (fun i -> Int32.of_int i.(0))
let counter k = Nx.scalar Nx.int32 (Int32.of_int k)

let print f =
  Format.asprintf "%a" Rune.pp_program
    (Rune.program Nx.Ptree.tensor Nx.Ptree.tensor f (counter 5))

(* [same f data literal c] says that [f data] and [f literal] give equal bits
   at the counters [c]. *)
let same ~msg f data literal c =
  equal ~msg (array int32) (bits (f literal c)) (bits (f data c))

(* For each set of a constructor: its bits, eager and compiled, at the
   counters 0 to thrice its steps; and its program, which is the first
   set's. *)
let schedule_law (name, data) =
  let literal = List.assoc name Literal_sets.all in
  let program = print (fst (List.hd data)) in
  List.iteri
    (fun i ((d, steps), (l, _)) ->
      let msg what = Printf.sprintf "%s, set %d: %s" name i what in
      let c = counters ((3 * steps) + 1) in
      same ~msg:(msg "eager") Fun.id d l c;
      same ~msg:(msg "compiled") Rune.jit' d l c;
      equal ~msg:(msg "one program") string program (print d))
    (List.combine data literal)

let schedule_laws =
  List.map
    (fun ((name, _) as case) ->
      test name (fun () ->
          Compiled.here ();
          schedule_law case))
    Data_sets.all

(* TESSERA's two recipes, compiled on a 0-d counter at every counter of
   --steps 100, 1000 and 3000, and on a vector of every counter of --steps
   100000. *)
let test_tessera_compiled () =
  Compiled.here ();
  List.iter
    (fun recipe ->
      List.iter
        (fun steps ->
          let d = Rune.jit' (Data_sets.tessera recipe steps)
          and l = Rune.jit' (Literal_sets.tessera recipe steps) in
          for k = 0 to steps + 1 do
            let msg = Printf.sprintf "--steps %d, counter %d" steps k in
            same ~msg (fun f c -> f c) d l (counter k)
          done)
        [ 100; 1000; 3000 ];
      let steps = 100_000 in
      same ~msg:"--steps 100000" Rune.jit'
        (Data_sets.tessera recipe steps)
        (Literal_sets.tessera recipe steps)
        (counters (steps + 2)))
    [ (8e-4, 0.05); (2e-3, 0.1) ]

(* Eager, every counter of every --steps up to 1000 of both recipes. *)
let test_tessera_eager () =
  List.iter
    (fun recipe ->
      for steps = 1 to 1000 do
        same ~msg:(Printf.sprintf "--steps %d" steps) Fun.id
          (Data_sets.tessera recipe steps)
          (Literal_sets.tessera recipe steps)
          (counters (steps + 2))
      done)
    [ (8e-4, 0.05); (2e-3, 0.1) ]

(* The program of an AdamW step [step st ~params ~grads]. *)
let step_program step =
  let both = Nx.Ptree.pair Wb.ptree (Vega.adam_ptree Wb.ptree) in
  let x =
    let params = wb 1 in
    (params, Vega.adamw_init Wb.ptree params)
  in
  let f (params, st) = step st ~params ~grads:(grads params) in
  Format.asprintf "%a" Rune.pp_program (Rune.program both both f x)

(* A TESSERA training step at two runs, --steps 200 at --lr 8e-4 and --decay
   1e-4 and --steps 300 at --lr 2e-3 and --decay 0.05: one program. *)
let test_one_step_program () =
  let program (lr, warmup, decay) steps =
    let lr = Data_sets.tessera (lr, warmup) steps in
    let weight_decay = Vega.rate decay in
    step_program (fun st -> Vega.adamw_step Wb.ptree ~lr ~weight_decay st)
  in
  equal string
    (program (8e-4, 0.05, 1e-4) 200)
    (program (2e-3, 0.1, 0.05) 300)

(* Clipping compiles: the scale is tensor arithmetic selected with [Nx.where],
   so one program clips gradients above the bound and returns those within it
   unchanged, bit for bit. Above it, compiled sums associate apart from eager
   ones: each float32 sum of 15 squares is within [15 * 2^-24] of the exact one,
   relative, so the two norms, and the elements they scale, are within [2^-19]
   of each other, relative, with the square root and the quotient. *)
let test_clip_compiles () =
  Compiled.here ();
  let clip g = Vega.clip_by_global_norm Wb.ptree ~max_norm:1.0 g in
  let compiled = Rune.jit Nx.Ptree.(Wb.ptree @-> returns Wb.ptree) clip in
  let check name w (g : Wb.t) =
    let eager = clip g and compiled = compiled g in
    equal ~msg:(name ^ ": w") (array w) (floats eager.w) (floats compiled.w);
    equal ~msg:(name ^ ": b") (array w) (floats eager.b) (floats compiled.b)
  in
  let small (x : Wb.t) = { Wb.w = Nx.mul_s x.w 0.01; b = Nx.mul_s x.b 0.01 } in
  check "above the bound" (float_rel ~rel:0x1p-19 ~abs:0.0) (wb 1);
  check "within the bound" float_exact (small (wb 2))

(* A step's coefficients are constants of its program: a sweep over [b1],
   [b2] or [eps] compiles once per value. *)
let test_coefficients_are_constants () =
  let program ?(b1 = 0.9) ?(b2 = 0.95) ?(eps = 1e-8) () =
    step_program (fun st -> Vega.adamw_step Wb.ptree ~lr ~b1 ~b2 ~eps st)
  in
  let base = program () in
  equal ~msg:"one value" string base (program ());
  not_equal ~msg:"b1" string base (program ~b1:0.8 ());
  not_equal ~msg:"b2" string base (program ~b2:0.99 ());
  not_equal ~msg:"eps" string base (program ~eps:1e-6 ())

(* Groups follow the claims of vega.mli's preamble, then the sections that
   promise a compiled step. *)
let () =
  exit
    (run "vega jit"
       [
         group "a step compiles with its state donated" tests;
         group "coefficients are constants"
           [
             test "a sweep compiles once per value"
               test_coefficients_are_constants;
           ];
         group "a rate's numbers are data"
           [
             test "two runs that differ in their rates share one step program"
               test_one_step_program;
           ];
         group "a schedule's numbers are data"
           (schedule_laws
           @ [
               test
                 "warmup_cosine_decay keeps its literal's bits compiled over \
                  long runs"
                 test_tessera_compiled;
               test
                 "warmup_cosine_decay keeps its literal's bits at every run \
                  length to 1000"
                 test_tessera_eager;
               test
                 "a polynomial decay compiles to eager's values after its end"
                 test_polynomial_decay_compiles;
             ]);
         group "clip_by_global_norm"
           [
             test "clip_by_global_norm compiles to eager's values"
               test_clip_compiles;
           ];
         group "a bfloat16 step draws as eager's" half_tests;
         group "a donated step stores its results in donated memory"
           (in_place_tests @ mixed_tests
           @ [
               test "adafactor over a leaf cut across devices"
                 test_adafactor_cut_in_place;
             ]);
         group "baseline"
           [ test "bytes an element a donated step holds" test_bytes_baseline ];
         group "loss scaling"
           [
             test "a loss-scaled step compiles, overflow included"
               test_loss_scaled_compiles;
           ];
         group "muon_step"
           [
             muon_compiles;
             test "muon over leaves cut across devices steps as eager"
               test_muon_cut_compiles;
           ];
         group "radam_step"
           [
             test "compiled radam rectifies as in float64"
               test_radam_compiled_rectification;
           ];
       ])
