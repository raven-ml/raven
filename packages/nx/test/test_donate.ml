(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Donation through Nx: a donated value dies at the donation, on every
   path; a handle is for one use; handles passed on by
   movements, sharers keeping their elements, what an interpretation reads,
   and values that donation leaves alone. *)

open Windtrap
module A = Nx_array
module D = Nx_array.Dtype

let f32 = Nx.float32
let invalid ~sub f = raises_match (Exn.invalid_arg ~sub) f

type ('v, 's, 'd) Nx.Prim.payload += Tag : ('v, 's, 'd) Nx.Prim.payload

(* [x] as messages name it: [float32 [2; 3]]. *)
let text x =
  Printf.sprintf "%s [%s]"
    (D.name (Nx.dtype x))
    (String.concat "; " (List.map string_of_int (Array.to_list (Nx.shape x))))

(* What [by] raises for a donated [x]. *)
let donated_in by x = Printf.sprintf "%s: %s was donated" by (text x)

(* Whether [m] holds [sub]. *)
let contains m sub =
  let n = String.length sub and l = String.length m in
  let rec at i = i + n <= l && (String.sub m i n = sub || at (i + 1)) in
  at 0

(* [read ()], a later use of a handle: [expected], or a refusal naming one of
   [by], the calls that may have taken or freed its memory. Which of the two
   is unspecified. *)
let either ~msg t ~by expected read =
  match read () with
  | v -> equal ~msg t expected v
  | exception Invalid_argument m ->
      if not (List.exists (fun f -> contains m ("was donated to " ^ f)) by)
      then fail (msg ^ ": " ^ m)

(* What [by] raises for a handle [h] whose memory [consumer] took. *)
let dead_in by h consumer =
  Printf.sprintf "%s: %s was donated to %s" by (text h) consumer
let elements x =
  A.to_array (Option.get (Nx.Repr.array ~by:"test" (Nx.place Nx.Host.on x)))

(* A value in memory of its own: computed, so no Repr crossing shares it. *)
let fresh xs =
  let a =
    Nx.Repr.of_array Nx.Host.v (A.of_array D.Float32 [| Array.length xs |] xs)
  in
  Nx.add a (Nx.zeros_like a)

(* As [fresh], of shape [s]: a reshape would make a view, which shares. *)
let fresh_at s xs =
  let a =
    Nx.Repr.of_array Nx.Host.v (A.of_array D.Float32 (Iarray.of_array s) xs)
  in
  Nx.add a (Nx.zeros_like a)

(* Two software devices: a placement onto them borrows the host's memory. *)
module Two =
  (val Nx_support.devices [ Nx_support.memory 1; Nx_support.memory 2 ])

let test_dies_at_the_donation () =
  let x = fresh [| 1.; 2. |] in
  equal ~msg:"usable before" (array float_exact) [| 2.; 4. |]
    (elements (Nx.add x x));
  ignore (Nx.donate x);
  raises (Invalid_argument "Nx.add: float32 [2] was donated") (fun () ->
      Nx.add x x)

let test_donated_twice () =
  let x = fresh [| 1.; 2. |] in
  ignore (Nx.donate x);
  raises (Invalid_argument "Nx.donate: float32 [2] was donated") (fun () ->
      Nx.donate x)

(* A value cut across two devices, donated and its handle consumed. *)
let test_still_answers () =
  let x =
    Nx.place (Two.split ~axis:0) (fresh_at [| 2; 3 |] (Array.make 6 1.))
  in
  let x = Nx.add x (Nx.zeros_like x) in
  let p = Nx.placement x in
  ignore (Nx.neg (Nx.donate x));
  equal ~msg:"shape" (array int) [| 2; 3 |] (Nx.shape x);
  equal ~msg:"dtype" string "float32" (D.name (Nx.dtype x));
  equal ~msg:"placement" (Nx_support.placement ()) p (Nx.placement x)

(* After [donate x], every use of [x] raises, whatever its handle meets: one
   operation that writes over it, one that takes nothing in place, one refused,
   a function of several operations, an interpretation that receives the
   operation, and a traced [x]. *)
let test_dies_on_every_path () =
  let after ~msg f =
    let x = fresh_at [| 2; 2 |] [| 1.; 2.; 3.; 4. |] in
    (match f (Nx.donate x) with _ -> () | exception Invalid_argument _ -> ());
    raises ~msg (Invalid_argument "Nx.neg: float32 [2; 2] was donated")
      (fun () -> Nx.neg x)
  in
  after ~msg:"in place" Nx.exp;
  after ~msg:"in fresh memory" (fun h -> Nx.matmul h h);
  after ~msg:"refused" (fun h -> Nx.add h (fresh [| 1.; 2.; 3. |]));
  after ~msg:"several operations" (fun h -> Nx.softmax h);
  after ~msg:"received" (fun h ->
      Nx.Prim.interpret ~name:"test.observer" Extent
        (fun _ ~by op -> Nx.Prim.eval ~by op)
        (fun _ -> Nx.exp h));
  let traced () =
    Nx.Prim.interpret ~name:"test.tracer" Values
      (fun i ~by op ->
        Nx.Prim.results ~by (fun _ form -> Nx.Prim.traced i form Tag) op)
      (fun i ->
        let t = Nx.Prim.traced i (Nx.Prim.form (fresh [| 1.; 2. |])) Tag in
        let h = Nx.donate t in
        ignore (Nx.exp h);
        ignore (Nx.neg t))
  in
  raises ~msg:"traced" (Invalid_argument "Nx.neg: float32 [2] was donated")
    traced

(* Views made before the donation, whatever the handle meets: one operation that
   writes over it, one in fresh memory, one refused. *)
let test_view_lives () =
  let after ~msg f =
    let x = fresh_at [| 2; 2 |] [| 1.; 2.; 3.; 4. |] in
    let v = Nx.reshape [| 4 |] x in
    (match f (Nx.donate x) with _ -> () | exception Invalid_argument _ -> ());
    equal ~msg (array float_exact) [| 1.; 2.; 3.; 4. |] (elements v)
  in
  after ~msg:"in place" Nx.exp;
  after ~msg:"in fresh memory" (fun h -> Nx.matmul h h);
  after ~msg:"refused" (fun h -> Nx.add h (fresh [| 1.; 2.; 3. |]))

let test_passed_on () =
  let x = fresh [| 1.; 2.; 3.; 4. |] in
  let d = Nx.reshape [| 2; 2 |] (Nx.donate x) in
  let y = Nx.copy d in
  equal ~msg:"the consumer's result" (array float_exact) [| 1.; 2.; 3.; 4. |]
    (elements y);
  invalid ~sub:"Nx.copy: float32 [2; 2] was donated to Nx.copy" (fun () ->
      Nx.copy d);
  (* The handle a movement read and the one it passed on lie over one memory:
     whichever is consumed first, the other raises naming that consumer. *)
  let h = Nx.donate (fresh [| 1.; 2. |]) in
  let v = Nx.reshape [| 1; 2 |] h in
  equal ~msg:"the handle read" (array float_exact) [| 1.; 2. |]
    (elements (Nx.copy h));
  invalid ~sub:"Nx.copy: float32 [1; 2] was donated to Nx.copy" (fun () ->
      Nx.copy v);
  let h = Nx.donate (fresh [| 1.; 2. |]) in
  let v = Nx.reshape [| 1; 2 |] h in
  ignore (Nx.neg v);
  invalid ~sub:"Nx.copy: float32 [2] was donated to Nx.neg" (fun () ->
      Nx.copy h);
  (* A slice of every element is the operand itself. *)
  let x = fresh_at [| 2; 2 |] [| 1.; 2.; 3.; 4. |] in
  equal ~msg:"a slice of every element" (array float_exact)
    [| 1.; 2.; 3.; 4. |]
    (elements (Nx.reshape [| 4 |] (Nx.slice [ A; A ] (Nx.donate x))))

(* A bitcast of a handle passes a handle over the same memory on, as a movement
   does: its consumer may write there, and the donor stays dead. *)
let test_bitcast_passed_on () =
  let x = fresh [| 1.; -2. |] in
  let b = Nx.Repr.read ~by:"test" x A.buffer in
  let h = Nx.donate x in
  let y = Nx.neg (Nx.bitcast Nx.int32 h) in
  equal ~msg:"the consumer's result" (array int32)
    (Array.map (fun v -> Int32.neg (Int32.bits_of_float v)) [| 1.; -2. |])
    (Nx.to_array y);
  equal ~msg:"written over the donor's memory" bool true
    (Rig.Buffer.overlaps b (Nx.Repr.read ~by:"test" y A.buffer));
  invalid ~sub:"was donated" (fun () -> Nx.copy x)

(* A sampler reads a donated key as a value over its memory, though its draw
   reads the key in one bitcast: the donor is dead, and the handle, whose
   memory is shared from then on, draws the same again. *)
let test_key_lent () =
  let words () = Nx.cast Nx.int32 (fresh [| 1.; 2. |]) in
  let draw f t = elements (Nx.cast f32 (f (Nx.Rng.of_tensor t))) in
  let lent ~msg f =
    let expected = draw f (words ()) in
    let t = words () in
    let h = Nx.donate t in
    equal ~msg (array float_exact) expected (draw f h);
    invalid ~sub:"was donated" (fun () -> draw f t);
    either ~msg:(msg ^ ": the handle") (array float_exact) ~by:[ msg ] expected
      (fun () -> draw f h)
  in
  lent ~msg:"Nx.Rng.permutation" (fun key -> Nx.Rng.permutation ~key 5);
  lent ~msg:"Nx.Rng.uniform" (fun key -> Nx.Rng.uniform ~key f32 [| 3 |])

let test_sharer_keeps () =
  let x = fresh [| 1.; 2. |] in
  let v = Nx.reshape [| 1; 2 |] x in
  let h = Nx.donate x in
  let y = Nx.add h (fresh [| 10.; 20. |]) in
  equal ~msg:"the result" (array float_exact) [| 11.; 22. |] (elements y);
  equal ~msg:"a view made earlier keeps its elements" (array float_exact)
    [| 1.; 2. |] (elements v);
  either ~msg:"a later use of the handle" (array float_exact) ~by:[ "Nx.add" ]
    [| 1.; 2. |] (fun () -> elements h)

(* A refused call leaves its donors dead: each case makes its operands, passes
   those it donates through [d], and raises naming its function; then every
   donor [d] took raises, and its handle reads the donor's elements or raises
   naming the function that took its memory. The causes: a dead operand,
   beside a handle it would broadcast or align; an argument a function of
   several operations refuses before its first operation, a cast to its
   precision or a slice; a kind refusing a dtype; and a rule refusing its
   operands. *)
type donating = { d : 'v 's. ('v, 's, Nx.host) Nx.t -> ('v, 's, Nx.host) Nx.t }

let refusals =
  let dead s xs =
    let x = fresh_at s xs in
    ignore (Nx.copy (Nx.donate x));
    x
  in
  (* A handle whose memory [Nx.mul] took. *)
  let consumed xs =
    let h = Nx.donate (fresh xs) in
    ignore (Nx.mul h (fresh xs));
    h
  in
  let narrow s =
    Nx.cast Nx.bfloat16 (fresh_at s (Array.make (s.(0) * s.(1)) 1.))
  in
  let ints s xs =
    let a = Nx.Repr.of_array Nx.Host.v (A.of_array D.Int32 s xs) in
    Nx.add a (Nx.zeros_like a)
  in
  let truths () = Nx.less (fresh [| 0.; 2. |]) (fresh [| 1.; 1. |]) in
  let complex () =
    Nx.complex Nx.complex64 ~re:(fresh [| 1.; 2. |]) ~im:(fresh [| 3.; 4. |])
  in
  let positions () = Nx.create Nx.int64 [| 2 |] [| 1L; 0L |] in
  let case name sub call = (name, sub, call) in
  [
    case "a dead second operand" "Nx.add: float32 [2] was donated to Nx.mul"
      (fun { d } ->
        ignore (Nx.add (d (fresh [| 5.; 6. |])) (consumed [| 1.; 2. |])));
    case "a dead operand beside a handle it broadcasts"
      "Nx.add: float32 [2; 2] was donated" (fun { d } ->
        ignore
          (Nx.add
             (dead [| 2; 2 |] [| 1.; 2.; 3.; 4. |])
             (d (fresh [| 7.; 8. |]))));
    case "a dead operand beside a handle it aligns"
      "Nx.add: float32 [2] was donated to Nx.mul" (fun { d } ->
        ignore (Nx.add (d (fresh [| 5. |])) (consumed [| 1.; 2. |])));
    case "a dead operand beside a float handle a logical and broadcasts"
      "Nx.logical_and: float32 [2; 2] was donated" (fun { d } ->
        ignore
          (Nx.logical_and
             (d (fresh [| 1.; 2. |]))
             (dead [| 2; 2 |] [| 1.; 0.; 1.; 0. |])));
    case "a dead operand beside a mask" "Nx.slice: float32 [2] was donated"
      (fun { d } ->
        let m = Nx.greater_s (fresh [| 1.; 3. |]) 0. in
        ignore (Nx.slice [ Nx.M (d m) ] (dead [| 2 |] [| 1.; 3. |])));
    case "matrix_rank's negative tolerance, at a narrow float"
      "Nx.matrix_rank: rtol" (fun { d } ->
        ignore (Nx.matrix_rank ~rtol:(-1.) (d (narrow [| 2; 2 |]))));
    case "cond of a 1-norm of a matrix not square, at a narrow float"
      "Nx.cond: " (fun { d } ->
        ignore (Nx.cond f32 ~p:`One (d (narrow [| 2; 3 |]))));
    case "vector_norm's NaN order" "Nx.vector_norm: " (fun { d } ->
        ignore (Nx.vector_norm f32 ~ord:Float.nan (d (narrow [| 2; 2 |]))));
    case "vector_norm's axis past the rank" "Nx.vector_norm: " (fun { d } ->
        ignore (Nx.vector_norm f32 ~axes:[ 2 ] (d (narrow [| 2; 2 |]))));
    case "vector_norm's infinite order of no element" "Nx.vector_norm: "
      (fun { d } ->
        ignore
          (Nx.vector_norm Nx.float64 ~ord:Float.infinity
             (d (narrow [| 2; 0 |]))));
    case "matrix_norm's 2-norm of no element" "Nx.matrix_norm: " (fun { d } ->
        ignore (Nx.matrix_norm Nx.float64 ~ord:`Two (d (narrow [| 2; 0 |]))));
    case "matrix_norm's -1-norm of no element" "Nx.matrix_norm: " (fun { d } ->
        ignore (Nx.matrix_norm f32 ~ord:`NegOne (d (narrow [| 2; 0 |]))));
    case "cond at a dtype of no infinity" "Nx.cond: " (fun { d } ->
        ignore (Nx.cond Nx.float8_e4m3fn (d (narrow [| 2; 2 |]))));
    case "cond of no element" "Nx.cond: " (fun { d } ->
        ignore (Nx.cond f32 (d (narrow [| 2; 0 |]))));
    case "svd of a narrow float" "Nx.svd: " (fun { d } ->
        ignore (Nx.svd f32 (d (narrow [| 2; 2 |]))));
    case "eigh of a narrow float" "Nx.eigh: " (fun { d } ->
        ignore (Nx.eigh f32 (d (narrow [| 2; 2 |]))));
    case "eig of a narrow float" "Nx.eig: " (fun { d } ->
        ignore (Nx.eig Nx.complex64 (d (narrow [| 2; 2 |]))));
    case "slogdet of a narrow float" "Nx.slogdet: " (fun { d } ->
        ignore (Nx.slogdet f32 (d (narrow [| 2; 2 |]))));
    case "lstsq of a narrow float" "Nx.lstsq: " (fun { d } ->
        ignore (Nx.lstsq f32 (d (narrow [| 2; 2 |])) (narrow [| 2; 2 |])));
    case "cross of vectors of two extents" "Nx.cross: " (fun { d } ->
        ignore (Nx.cross (d (fresh [| 1.; 2.; 3. |])) (fresh [| 1.; 2. |])));
    case "hfft along an axis past the rank" "Nx.hfft: " (fun { d } ->
        ignore (Nx.hfft Nx.float32 ~axes:[ 1 ] (d (complex ()))));
    case "vecdot of vectors of two extents" "Nx.vecdot: " (fun { d } ->
        ignore (Nx.vecdot (d (complex ())) (Nx.zeros Nx.complex64 [| 3 |])));
    case "vecdot of matrices of two extents" "Nx.vecdot: " (fun { d } ->
        let parts () = fresh_at [| 2; 2 |] [| 1.; 2.; 3.; 4. |] in
        let z = Nx.complex Nx.complex64 ~re:(parts ()) ~im:(parts ()) in
        ignore (Nx.vecdot (d z) (Nx.zeros Nx.complex64 [| 3; 2 |])));
    case "multi_dot of operands that do not chain" "Nx.multi_dot: "
      (fun { d } ->
        let m () = fresh_at [| 2; 2 |] [| 1.; 2.; 3.; 4. |] in
        ignore (Nx.multi_dot [ d (m ()); m (); fresh [| 1.; 2.; 3. |] ]));
    case "set of a value that fits no count" "Nx.set: " (fun { d } ->
        let m = Nx.greater_s (fresh [| 1.; 3. |]) 0. in
        ignore
          (Nx.set
             [ Nx.M (d m) ]
             (Nx.zeros f32 [| 2; 2 |])
             (d (fresh [| 1.; 3. |]))));
    case "extract's fill outside the dtype" "Nx.extract: " (fun { d } ->
        let c = Nx.greater_s (fresh [| 1.; 3. |]) 0. in
        ignore (Nx.extract ~fill:300 (d c) (Nx.zeros Nx.uint8 [| 2 |])));
    case "atan2 of integers, a handle it broadcasts"
      "Nx.atan2: Atan2 does not take int32" (fun { d } ->
        ignore
          (Nx.atan2
             (d (ints [| 2 |] [| 1l; 2l |]))
             (ints [| 2; 2 |] [| 3l; 4l; 5l; 6l |])));
    case "atan2 of integers, the first donated"
      "Nx.atan2: Atan2 does not take int32" (fun { d } ->
        ignore
          (Nx.atan2 (d (ints [| 2 |] [| 1l; 2l |])) (ints [| 2 |] [| 3l; 4l |])));
    case "atan2 of integers, the second donated"
      "Nx.atan2: Atan2 does not take int32" (fun { d } ->
        ignore
          (Nx.atan2 (ints [| 2 |] [| 3l; 4l |]) (d (ints [| 2 |] [| 1l; 2l |]))));
    case "sin of integers" "Nx.sin: Sin does not take int32" (fun { d } ->
        ignore (Nx.sin (d (ints [| 2 |] [| 1l; 2l |]))));
    case "bitwise_and of floats" "Nx.bitwise_and: And does not take float32"
      (fun { d } ->
        ignore (Nx.bitwise_and (d (fresh [| 1.; 2. |])) (fresh [| 3.; 4. |])));
    case "fma of booleans, the first donated" "Nx.fma: Fma does not take bool"
      (fun { d } -> ignore (Nx.fma (d (truths ())) (truths ()) (truths ())));
    case "fma of booleans, the second donated" "Nx.fma: Fma does not take bool"
      (fun { d } -> ignore (Nx.fma (truths ()) (d (truths ())) (truths ())));
    case "fma of booleans, the third donated" "Nx.fma: Fma does not take bool"
      (fun { d } -> ignore (Nx.fma (truths ()) (truths ()) (d (truths ()))));
    case "a scatter's sum into booleans" "Nx.scatter: Add does not take bool"
      (fun { d } ->
        ignore
          (Nx.scatter ~combine:Add ~axis:0 (positions ()) (truths ())
             (d (truths ()))));
    case "a scatter's updates of another shape than its positions"
      "Nx.scatter: " (fun { d } ->
        ignore
          (Nx.scatter ~axis:0 (positions ())
             (fresh [| 1.; 2.; 3. |])
             (d (fresh [| 1.; 2. |]))));
    case "a contraction's init of another shape than its result"
      "test: init of shape" (fun { d } ->
        let a = fresh_at [| 2; 3 |] (Array.make 6 1.) in
        ignore
          (Nx.Prim.eval ~by:"test"
             (Contract
                {
                  batch = [||];
                  contracting = [| (1, 1) |];
                  acc = D.Any D.Float32;
                  out = f32;
                  a;
                  b = a;
                  init = Some (d (fresh_at [| 2; 3 |] (Array.make 6 2.)));
                  a_scale = None;
                  b_scale = None;
                  segments = None;
                  sum = false;
                })));
    case "a map's load of another shape than its loop" "test: load 1 has shape"
      (fun { d } ->
        let prog =
          Nx_kernel.Prog.v
            ~ins:[| D.Any D.Float32; D.Any D.Float32 |]
            [| Nx_kernel.Prog.In 0 |] ~outs:[| 0 |]
        in
        ignore
          (Nx.Prim.eval ~by:"test"
             (Map
                {
                  layout = Nx_array.Layout.contiguous [| 2 |];
                  prog;
                  outs = [ f32 ];
                  loads =
                    [|
                      Plain (d (fresh [| 1.; 2. |]));
                      Plain (fresh [| 1.; 2.; 3. |]);
                    |];
                  at = None;
                })));
  ]

let test_refusals =
  cases "a refused call leaves its donors dead"
    ~id:(fun (name, _, _) -> name)
    refusals
    (fun (_, sub, call) ->
      let checks = ref [] in
      let by = String.sub sub 0 (String.index sub ':') in
      let d : 'v 's. ('v, 's, Nx.host) Nx.t -> ('v, 's, Nx.host) Nx.t =
       fun x ->
        let before = Nx.to_string x in
        let dead = text x ^ ", donated" in
        let h = Nx.donate x in
        let check () =
          equal ~msg:"the donor" string dead (Nx.to_string x);
          match Nx.copy h with
          | c -> equal ~msg:"its handle" string before (Nx.to_string c)
          | exception Invalid_argument m ->
              equal ~msg:"its handle" string (dead_in "Nx.copy" h by) m
        in
        checks := check :: !checks;
        h
      in
      invalid ~sub (fun () -> call { d });
      at_least ~msg:"donors taken" int ~than:1 (List.length !checks);
      List.iter (fun check -> check ()) (List.rev !checks))

(* A set whose value fits its selection but for the mask's count reads the mask,
   which it consumes, before it refuses, and leaves the target's memory: both
   donors are dead, the mask's handle names the set, and the target's reads
   the target's elements. *)
let test_set_count_refused () =
  let m = Nx.greater_s (fresh [| 1.; 3. |]) 0. and x = fresh [| 1.; 3. |] in
  let hm = Nx.donate m and hx = Nx.donate x in
  invalid ~sub:"Nx.set: " (fun () ->
      Nx.set [ Nx.M hm ] (Nx.zeros f32 [| 3 |]) hx);
  raises (Invalid_argument (donated_in "Nx.copy" m)) (fun () -> Nx.copy m);
  raises (Invalid_argument (donated_in "Nx.copy" x)) (fun () -> Nx.copy x);
  raises (Invalid_argument (dead_in "Nx.copy" hm "Nx.set")) (fun () ->
      Nx.copy hm);
  either ~msg:"the target's handle" (array float_exact) ~by:[ "Nx.set" ]
    [| 1.; 3. |] (fun () -> elements (Nx.copy hx))

(* A function of several operations reads its handles as live values over
   their memory, shared from then on: one handle twice, an einsum of three
   operands, a slice and a set at positions held in data, a matrix power. Its
   donor is dead, and the handle reads its elements after and reaches a later
   consumer, which computes into fresh memory. *)
let test_several_reads () =
  let x = fresh [| 1.; 2. |] in
  let h = Nx.donate x in
  let column v = Nx.reshape [| 2; 1 |] v in
  let solution a b =
    let s, _, _, _ = Nx.lstsq f32 (column a) (column b) in
    elements s
  in
  let expected = solution (fresh [| 1.; 2. |]) (fresh [| 1.; 2. |]) in
  equal ~msg:"one handle twice" (array float_exact) expected (solution h h);
  raises (Invalid_argument (donated_in "Nx.copy" x)) (fun () -> Nx.copy x);
  let by = [ "Nx.lstsq"; "Nx.add" ] in
  either ~msg:"the handle" (array float_exact) ~by [| 1.; 2. |] (fun () ->
      elements h);
  either ~msg:"its handle's consumer" (array float_exact) ~by [| 2.; 4. |]
    (fun () -> elements (Nx.add h h));
  let id = fresh_at [| 2; 2 |] [| 1.; 0.; 0.; 1. |] in
  let a = fresh_at [| 2; 2 |] [| 1.; 2.; 3.; 4. |] in
  let chain = Nx.Pattern.v "i j, j k, k l -> i l | j k" in
  let ha = Nx.donate a in
  equal ~msg:"the einsum" (array float_exact) [| 7.; 10.; 15.; 22. |]
    (elements (Nx.reshape [| 4 |] (Nx.einsum chain [ ha; id; ha ])));
  either ~msg:"the einsum's handle" (array float_exact) ~by:[ "Nx.einsum" ]
    [| 1.; 2.; 3.; 4. |]
    (fun () -> elements (Nx.reshape [| 4 |] ha));
  let positions () =
    let p = Nx.create Nx.int64 [| 2 |] [| 1L; 0L |] in
    Nx.add p (Nx.zeros_like p)
  in
  let m = fresh_at [| 2; 2 |] [| 1.; 2.; 3.; 4. |] in
  let hp = Nx.donate (positions ()) in
  equal ~msg:"the slice" (array float_exact)
    (elements (Nx.slice [ T (positions ()); T (positions ()) ] m))
    (elements (Nx.slice [ T hp; T hp ] m));
  either ~msg:"the slice's handle" (array int64) ~by:[ "Nx.slice" ]
    [| 1L; 0L |] (fun () -> elements hp);
  let hp = Nx.donate (positions ()) in
  equal ~msg:"the set" (array int64) [| 0L; 1L |]
    (elements (Nx.set [ T hp ] hp (Nx.zeros Nx.int64 [| 2 |])));
  let a = fresh_at [| 2; 2 |] [| 1.; 2.; 3.; 4. |] in
  equal ~msg:"the cube" (array float_exact) [| 37.; 54.; 81.; 118. |]
    (elements (Nx.reshape [| 4 |] (Nx.matrix_power (Nx.donate a) 3)));
  raises (Invalid_argument (donated_in "Nx.copy" a)) (fun () -> Nx.copy a);
  let x = fresh_at [| 2; 3 |] [| 1.; 2.; 3.; 4.; 5.; 6. |] in
  invalid ~sub:"Nx.softmax" (fun () -> Nx.softmax ~axes:[ 5 ] (Nx.donate x));
  raises (Invalid_argument (donated_in "Nx.copy" x)) (fun () -> Nx.copy x)

(* An interpretation reads a handle as its arrays: an observer of every
   operation, which receives the broadcasts too, and a tracer beside a traced
   operand. The donor is dead, and the handle's memory is shared from then
   on, so that its next consumer computes into fresh memory, where without an
   interpretation it writes in place. *)
let test_lent () =
  let peek x = Nx.Repr.read ~by:"test" x A.to_array in
  let written h =
    let b = Nx.Repr.read ~by:"test" h A.buffer in
    let y = Nx.neg h in
    if
      Rig.Buffer.overlaps b (A.buffer (Option.get (Nx.Repr.array ~by:"test" y)))
    then "in place"
    else "fresh memory"
  in
  equal ~msg:"no interpretation" string "in place"
    (written (Nx.donate (fresh [| 1.; 2. |])));
  let observed f =
    Nx.Prim.interpret ~name:"test.observer" Extent
      (fun _ ~by op -> Nx.Prim.eval ~by op)
      (fun _ -> f ())
  in
  let x = fresh [| 1.; 2. |] in
  let h = Nx.donate x in
  equal ~msg:"the observer's result" (array float_exact) [| 3.; 8. |]
    (elements (observed (fun () -> Nx.mul h (fresh [| 3.; 4. |]))));
  raises (Invalid_argument (donated_in "test" x)) (fun () -> peek x);
  let later ~msg ~by h =
    either ~msg (array float_exact) ~by [| 1.; 2. |] (fun () -> peek h);
    either ~msg:(msg ^ ": its consumer") string ~by "fresh memory" (fun () ->
        written h)
  in
  later ~msg:"the observer's handle" ~by:[ "Nx.mul" ] h;
  let h = Nx.donate (fresh [| 1.; 2. |]) in
  let wide = fresh_at [| 2; 2 |] [| 10.; 20.; 30.; 40. |] in
  equal ~msg:"the broadcast sum" (array float_exact) [| 11.; 22.; 31.; 42. |]
    (elements (Nx.reshape [| 4 |] (observed (fun () -> Nx.add h wide))));
  either ~msg:"the broadcast handle" (array float_exact) ~by:[ "Nx.add" ]
    [| 1.; 2. |] (fun () -> peek h);
  let h = Nx.donate (fresh [| 1.; 2. |]) in
  equal ~msg:"one handle twice" (array float_exact) [| 2.; 4. |]
    (elements (observed (fun () -> Nx.add h h)));
  let h = Nx.donate (fresh [| 1.; 2. |]) and t = fresh [| 3.; 4. |] in
  Nx.Prim.interpret ~name:"test.tracer" Values
    (fun i ~by op ->
      Nx.Prim.results ~by (fun _ form -> Nx.Prim.traced i form Tag) op)
    (fun i ->
      let t = Nx.Prim.traced i (Nx.Prim.form t) Tag in
      ignore (Nx.mul h t));
  later ~msg:"the tracer's handle" ~by:[ "Nx.mul" ] h

(* A creation has bytes from the call on, so a donation of one dies as any
   value's does. *)
let test_creation_dies () =
  let c = Nx.zeros f32 [| 2 |] in
  let d = Nx.donate c in
  equal ~msg:"a creation, read twice" (array float_exact) [| 0.; 0. |]
    (elements (Nx.add d d));
  raises (Invalid_argument "Nx.add: float32 [2] was donated") (fun () ->
      Nx.add c c)

(* A placement onto software devices borrows the host's memory: the shards of a
   value placed there lie in one allocation, apart or interleaved, and a device
   whose window is empty holds none of it. *)
let test_shards_of_one_allocation () =
  let donated s axis =
    let msg = Printf.sprintf "[%d; %d] split along %d" s.(0) s.(1) axis in
    let xs = Array.init (s.(0) * s.(1)) (fun i -> i mod 3 = 0) in
    let x =
      Nx.place (Two.split ~axis)
        (Nx.Repr.of_array Nx.Host.v
           (A.of_array D.Bool (Iarray.of_array s) xs))
    in
    let y = Nx.logical_not (Nx.donate x) in
    equal ~msg (array bool) (Array.map not xs) (elements y);
    raises (Invalid_argument (donated_in "Nx.copy" x)) (fun () -> Nx.copy x)
  in
  donated [| 1; 1 |] 0;
  donated [| 1; 1 |] 1;
  donated [| 4; 2 |] 0;
  donated [| 4; 2 |] 1

(* A value of no elements donated to a place where it lies is the result's
   memory, though it has no bytes: on the host, on one device of a set, whole
   on each device and cut across them. *)
let test_empty_placed () =
  let placed (type d) ~msg (p : d Nx.Placement.t) s =
    let x = Nx.add_s (Nx.zeros_at p f32 s) 1. in
    let y = Nx.place p (Nx.donate x) in
    equal ~msg (array float_exact) [||] (Nx.to_array y);
    raises (Invalid_argument (donated_in "Nx.copy" x)) (fun () -> Nx.copy x)
  in
  placed ~msg:"on the host" Nx.Host.on [| 0 |];
  placed ~msg:"[2; 0] on the host" Nx.Host.on [| 2; 0 |];
  placed ~msg:"on one device"
    (Nx.Placement.device Two.v (Nx_support.memory 1))
    [| 0 |];
  placed ~msg:"whole on each device" (Nx.Placement.on Two.v) [| 0 |];
  placed ~msg:"cut across devices" (Two.split ~axis:0) [| 0 |]

(* A gather moves its positions where its route reads them: across the set,
   over the positions' memory where the devices address it. A donation of the
   positions afterwards writes over that memory, after the gather's reads of
   it, which keep their values. *)
let test_after_moved_positions () =
  let xs = Array.init 12 Float.of_int in
  let x = Nx.place (Two.split ~axis:0) (fresh_at [| 4; 3 |] xs) in
  let p = Nx.create Nx.int64 [| 2 |] [| 2L; 0L |] in
  let p = Nx.place (Nx.Placement.device Two.v (Nx_support.memory 1)) p in
  let p = Nx.add p (Nx.zeros_like p) in
  let y = Nx.take ~axis:1 p x in
  let q = Nx.add_s (Nx.donate p) 1L in
  equal ~msg:"the gather" (array float_exact)
    [| 2.; 0.; 5.; 3.; 8.; 6.; 11.; 9. |]
    (elements y);
  equal ~msg:"the donation" (array int64) [| 3L; 1L |] (elements q);
  let z = Nx.take ~axis:1 (Nx.sub_s q 1L) x in
  equal ~msg:"a gather by the donation's result" (array float_exact)
    (elements y) (elements z)

let test_is_handle () =
  let x = fresh [| 1.; 2. |] in
  let d = Nx.donate x in
  let live = Nx.Prim.donated d in
  let passed_on = Nx.reshape [| 1; 2 |] (Nx.donate (fresh [| 1.; 2. |])) in
  let creation = Nx.donate (Nx.zeros f32 [| 2 |]) in
  ignore (Nx.copy d);
  equal
    (list (Windtrap.pair string bool))
    [
      ("a handle", true);
      ("its donor", false);
      ("a handle passed on", true);
      ("a donated creation", true);
      ("a consumed handle", true);
    ]
    [
      ("a handle", live);
      ("its donor", Nx.Prim.donated x);
      ("a handle passed on", Nx.Prim.donated passed_on);
      ("a donated creation", Nx.Prim.donated creation);
      ("a consumed handle", Nx.Prim.donated d);
    ]

(* A value cut across devices ends as one, at its donation, and its handle once
   a consumer takes or frees its shards' memory. A traced value ends by its
   donation alone: its interpretation's return leaves it live. *)
let test_dead () =
  let dead = option string in
  let x = Nx.place (Two.split ~axis:0) (fresh [| 1.; 2.; 3.; 4. |]) in
  let x = Nx.add x (Nx.zeros_like x) in
  equal ~msg:"a cut value" dead None (Nx.Prim.dead x);
  let h = Nx.donate x in
  equal ~msg:"its donor" dead (Some "donated") (Nx.Prim.dead x);
  equal ~msg:"its handle" dead None (Nx.Prim.dead h);
  ignore (Nx.neg h);
  equal ~msg:"its handle consumed" dead (Some "donated to Nx.neg")
    (Nx.Prim.dead h);
  let kept = ref None in
  Nx.Prim.interpret ~name:"test.tracer" Values
    (fun i ~by op ->
      Nx.Prim.results ~by (fun _ form -> Nx.Prim.traced i form Tag) op)
    (fun i ->
      let form = Nx.Prim.form (fresh [| 1.; 2. |]) in
      let t = Nx.Prim.traced i form Tag in
      equal ~msg:"a traced value" dead None (Nx.Prim.dead t);
      let h = Nx.donate t in
      equal ~msg:"a donated traced value" dead (Some "donated") (Nx.Prim.dead t);
      equal ~msg:"its traced handle" dead None (Nx.Prim.dead h);
      kept := Some (Nx.Prim.traced i form Tag));
  equal ~msg:"a traced value after its interpretation returned" dead None
    (Nx.Prim.dead (Option.get !kept))

(* A lent handle is live, and several operations read its elements. Its memory
   is shared: the handle's consumer and a donation of the lent value compute
   into fresh memory. Any other live value, cut or traced, is itself. *)
let test_prim_lent () =
  let lent x = Nx.Prim.lent ~by:"test" x in
  let x = fresh [| 1.; 2. |] in
  equal ~msg:"a live value is itself" bool true (lent x == x);
  equal ~msg:"and allocates nothing" float_exact 0.
    (Nx_support.words (fun () -> lent x));
  let h = Nx.donate x in
  let l = lent h in
  equal ~msg:"a lent handle is no handle" bool false (Nx.Prim.donated l);
  equal ~msg:"nor ended" (option string) None (Nx.Prim.dead l);
  equal ~msg:"one operation" (array float_exact) [| -1.; -2. |]
    (elements (Nx.neg l));
  equal ~msg:"another" (array float_exact) [| 2.; 4. |] (elements (Nx.add l l));
  ignore (Nx.neg h);
  ignore (Nx.neg (Nx.donate l));
  equal ~msg:"after its handles' consumers" (array float_exact) [| 1.; 2. |]
    (elements (lent h));
  raises (Invalid_argument (donated_in "test" x)) (fun () -> lent x);
  let consumed = Nx.donate (fresh [| 1.; 2. |]) in
  ignore (Nx.neg consumed);
  raises
    (Invalid_argument (dead_in "test" consumed "Nx.neg"))
    (fun () -> lent consumed);
  let cut = Nx.place (Two.split ~axis:0) (fresh [| 1.; 2. |]) in
  equal ~msg:"a cut value is itself" bool true (lent cut == cut);
  let l = lent (Nx.donate (Nx.copy cut)) in
  equal ~msg:"a cut handle, twice" (array float_exact) [| 0.; 0. |]
    (elements (Nx.add l (Nx.neg l)));
  Nx.Prim.interpret ~name:"test.tracer" Values
    (fun i ~by op ->
      Nx.Prim.results ~by (fun _ form -> Nx.Prim.traced i form Tag) op)
    (fun i ->
      let form = Nx.Prim.form (fresh [| 1.; 2. |]) in
      let t = Nx.donate (Nx.Prim.traced i form Tag) in
      equal ~msg:"a traced value is itself" bool true (lent t == t))

(* A call may give back what it read of a handle: an array outside the
   vector, which Ptree.scale and axpy keep, or one Ptree.cast keeps at its
   dtype. Given one handle twice, or beside one a movement passed on, it
   gives two values over one memory, and a donation of one leaves the
   other's elements as they were. *)
module Both = struct
  type ('a, _) t = 'a * 'a

  let walk c (w, v) =
    let open Nx.Ptree.Walk in
    let w = field c "w" leaf w in
    let v = field c "v" leaf v in
    (w, v)
end

let test_given_back_twice () =
  let ints s =
    let x = Nx.create Nx.int32 s [| 1l; 2l |] in
    Nx.add x (Nx.zeros_like x)
  in
  let two = Nx.Ptree.(pair tensor tensor) and k = Nx.scalar f32 2. in
  let apart ~msg (w, v) =
    ignore (Nx.neg (Nx.donate w));
    equal ~msg (array int32) [| 1l; 2l |] (elements v)
  in
  let h = Nx.donate (ints [| 2 |]) in
  apart ~msg:"Ptree.scale" (Nx.Ptree.scale two k (h, h));
  let h = Nx.donate (ints [| 2 |]) in
  apart ~msg:"Ptree.axpy"
    (Nx.Ptree.axpy two k (ints [| 2 |], ints [| 2 |]) (h, h));
  let h = Nx.donate (ints [| 2 |]) in
  apart ~msg:"Ptree.cast" (Nx.Ptree.cast (module Both) Nx.int32 (h, h));
  let h = Nx.donate (ints [| 1; 2 |]) in
  let w, v = Nx.Ptree.scale two k (Nx.reshape [| 2 |] h, h) in
  apart ~msg:"Ptree.scale, a handle passed on" (w, Nx.reshape [| 2 |] v)

(* Reuse: a consumer that writes its result into donated memory takes no
   memory of the result's size, counted on a software device of these tests'
   own. *)
let device = Nx_support.memory 3

module Mem = (val Nx.devices [ device ])

(* [xs] of shape [s] on [device] in memory of its own: computed there, since a
   placement onto it borrows the host's memory, which shares it. *)
let on_mem s xs =
  let a =
    Nx.place Mem.on (Nx.Repr.of_array Nx.Host.v (A.of_array D.Float32 s xs))
  in
  Nx.add a (Nx.zeros_like a)

let positions s ps = Nx.place Mem.on (Nx.create Nx.int64 s ps)

(* The bytes [d] holds after four rounds of collection, each of which returns
   to the device what it collected. *)
let settled_on d =
  for _ = 1 to 4 do
    Gc.full_major ();
    ignore (Rig.Buffer.create d 0);
    Rig.free_cache d
  done;
  Rig.allocated d

let settled () = settled_on device

(* [f (make ())] and the bytes [d] holds more after it, its cache included, so
   that a donor freed after a copy still counts. One uncounted run comes
   first, and the count before is read settled, so that no memory collected
   late serves the counted run. *)
let grown_on d make f =
  ignore (f (make ()));
  let inputs = make () in
  let before = settled_on d in
  let y = f inputs in
  (y, Rig.allocated d - before)

let grown make f = grown_on device make f

(* A cache of [rows] rows of [width] float32, row [r] holding [r], and its
   bytes. *)
let width = 4096
let rows = 8
let size = 4 * rows * width
let original = Array.init (rows * width) (fun i -> Float.of_int (i / width))

(* The cache's elements with row [r] holding [v]. *)
let with_row r v =
  Array.mapi (fun i x -> if i / width = r then v else x) original

let cache () = on_mem [| rows; width |] original
let nines s = on_mem s (Array.make width 9.)

let in_place ~msg ~bytes grew =
  less ~msg:(msg ^ ": no memory of the result's size") int ~than:bytes grew

let copied ~msg ~bytes grew =
  at_least ~msg:(msg ^ ": a fresh result") int ~than:bytes grew

(* [f (Nx.donate x)], and whether it lies over [x]'s memory, whose place a dead
   buffer keeps. The host's count of bytes cannot tell: a freed donor leaves it
   as a fresh result enters it. *)
let over_donor f x =
  let own x = Nx.Repr.read ~by:"test" x A.buffer in
  let b = own x in
  let y = f (Nx.donate x) in
  (y, Rig.Buffer.overlaps b (own y))

(* A value made from OCaml data or a bigarray's copy, or over an array its
   caller gives up, owns its memory, which its donation then writes; one over
   an array its caller keeps shares it. *)
let test_made_in_place () =
  let n = 1 lsl 16 in
  let xs = Array.make n 1. in
  let negated ~msg ~in_place x =
    let y, over = over_donor Nx.neg x in
    equal ~msg (array float_exact) (Array.make n (-1.)) (elements y);
    equal ~msg:(msg ^ ": over the donor's memory") bool in_place over
  in
  negated ~msg:"Nx.create" ~in_place:true (Nx.create f32 [| n |] xs);
  negated ~msg:"Nx.init" ~in_place:true (Nx.init f32 [| n |] (fun _ -> 1.));
  negated ~msg:"Nx.of_bigarray" ~in_place:true
    (Nx.of_bigarray
       (Bigarray.genarray_of_array1
          (Bigarray.Array1.init Bigarray.float32 Bigarray.c_layout n (fun _ ->
               1.))));
  negated ~msg:"Nx.Repr.unsafe_of_array" ~in_place:true
    (Nx.Repr.unsafe_of_array Nx.Host.v (A.of_array D.Float32 [| n |] xs));
  negated ~msg:"Nx.Repr.of_array" ~in_place:false
    (Nx.Repr.of_array Nx.Host.v (A.of_array D.Float32 [| n |] xs));
  let ones () =
    Bigarray.Array1.init Bigarray.float32 Bigarray.c_layout n (fun _ -> 1.)
  in
  negated ~msg:"Nx.Host.wrap" ~in_place:false (Nx.Host.wrap [| n |] (ones ()));
  let b = ones () in
  ignore (Nx.neg (Nx.donate (Nx.Host.wrap [| n |] b)));
  equal ~msg:"Nx.Host.wrap: the bigarray" float_exact 1. b.{n - 1}

(* Whether [consume (Nx.donate r)] writes its result over [r]'s memory: [None]
   for a result of no element, which has no memory to write. *)
let written_over consume r =
  if Nx.numel r = 0 then None else Some (snd (over_donor consume r))

let numbers r = written_over Nx.neg r
let truths r = written_over Nx.logical_not r

(* Operations whose result is a movement of what they computed: a reduction's
   kept axes, a scan's, a roll's or a solve's shape, a factor's axes of one.
   Each is [None] where the operation refuses [x], an [m × n] matrix. *)
let moved_results =
  let f32 = Nx.float32 in
  let vector x = Nx.sum ~axes:[ 1 ] x in
  let square x =
    Nx.add (Nx.matmul x (Nx.transpose x)) (Nx.eye f32 (Nx.dim 0 x))
  in
  let filled x = Nx.numel x > 0 in
  let along x = Nx.dim 1 x > 0 in
  let only c f x = if c x then f x else None in
  [
    ("sum, kept", fun x -> numbers (Nx.sum ~axes:[ 1 ] ~keepdims:true x));
    ( "sum of the rows, kept",
      fun x -> numbers (Nx.sum ~axes:[ 0 ] ~keepdims:true x) );
    ("sum of all, kept", fun x -> numbers (Nx.sum ~keepdims:true x));
    ( "sum along no axis, kept",
      fun x -> numbers (Nx.sum ~axes:[] ~keepdims:true x) );
    ("prod, kept", fun x -> numbers (Nx.prod ~axes:[ 1 ] ~keepdims:true x));
    ( "max, kept",
      only along (fun x -> numbers (Nx.max ~axes:[ 1 ] ~keepdims:true x)) );
    ( "min, kept",
      only along (fun x -> numbers (Nx.min ~axes:[ 1 ] ~keepdims:true x)) );
    ("mean, kept", fun x -> numbers (Nx.mean ~axes:[ 1 ] ~keepdims:true x));
    ("var, kept", fun x -> numbers (Nx.var ~axes:[ 1 ] ~keepdims:true x));
    ("std, kept", fun x -> numbers (Nx.std ~axes:[ 1 ] ~keepdims:true x));
    ( "logsumexp, kept",
      fun x -> numbers (Nx.logsumexp ~axes:[ 1 ] ~keepdims:true x) );
    ( "logmeanexp, kept",
      fun x -> numbers (Nx.logmeanexp ~axes:[ 1 ] ~keepdims:true x) );
    ( "argmax, kept",
      only along (fun x -> numbers (Nx.argmax ~axis:1 ~keepdims:true x)) );
    ( "argmin of all, kept",
      only filled (fun x -> numbers (Nx.argmin ~keepdims:true x)) );
    ( "all, kept",
      fun x -> truths (Nx.all ~axes:[ 1 ] ~keepdims:true (Nx.greater_s x 0.)) );
    ( "any, kept",
      fun x -> truths (Nx.any ~axes:[ 1 ] ~keepdims:true (Nx.greater_s x 0.)) );
    ( "count, kept",
      fun x -> numbers (Nx.count ~axes:[ 1 ] ~keepdims:true (Nx.greater_s x 0.))
    );
    ("vector_norm", fun x -> numbers (Nx.vector_norm f32 ~axes:[ 1 ] x));
    ("vector_norm of all", fun x -> numbers (Nx.vector_norm f32 x));
    ( "vector_norm inf, kept",
      only along (fun x ->
          numbers
            (Nx.vector_norm f32 ~ord:infinity ~axes:[ 1 ] ~keepdims:true x)) );
    ("matrix_norm", fun x -> numbers (Nx.matrix_norm f32 x));
    ( "matrix_norm one",
      only along (fun x -> numbers (Nx.matrix_norm f32 ~ord:`One x)) );
    ("cumsum", fun x -> numbers (Nx.cumsum x));
    ("cumprod", fun x -> numbers (Nx.cumprod x));
    ("cummax", fun x -> numbers (Nx.cummax x));
    ("logcumsumexp", fun x -> numbers (Nx.logcumsumexp x));
    ("roll", fun x -> numbers (Nx.roll 1 x));
    ("ewma", fun x -> numbers (Nx.ewma ~alpha:0.5 x));
    ("solve", fun x -> numbers (Nx.solve (square x) (vector x)));
    ( "solve_triangular",
      fun x -> numbers (Nx.solve_triangular (Nx.tril (square x)) (vector x)) );
    ( "lstsq",
      fun x ->
        let s, _, _, _ = Nx.lstsq f32 (square x) (vector x) in
        numbers s );
    ( "lstsq's residuals",
      fun x ->
        let _, r, _, _ = Nx.lstsq f32 (square x) (vector x) in
        numbers r );
    ("eye", fun x -> numbers (Nx.eye f32 (Nx.dim 0 x)));
    ("diag", fun x -> numbers (Nx.diag (vector x)));
    ("kron", fun x -> numbers (Nx.kron x x));
    ( "correlate",
      only along (fun x -> numbers (Nx.correlate x (Nx.ones f32 [| 1 |]))) );
    ("quantile", only filled (fun x -> numbers (Nx.quantile [| 0.5 |] x)));
    ( "quantiles along the rows",
      only along (fun x -> numbers (Nx.quantile ~axis:1 [| 0.25; 0.75 |] x)) );
    ( "conv of one channel",
      fun x ->
        numbers
          (Nx.conv
             (Nx.reshape [| 1; Nx.numel x; 1 |] x)
             (Nx.ones f32 [| 1; 1; 1 |])) );
    ( "conv of the columns as channels",
      only along (fun x ->
          numbers
            (Nx.conv
               (Nx.reshape [| 1; Nx.dim 0 x; Nx.dim 1 x |] x)
               (Nx.ones f32 [| 2; 1; Nx.dim 1 x |]))) );
    ( "conv_transpose",
      only along (fun x ->
          numbers
            (Nx.conv_transpose
               (Nx.reshape [| 1; Nx.dim 0 x; Nx.dim 1 x |] x)
               (Nx.ones f32 [| Nx.dim 1 x; 2; 1 |]))) );
    ("dct", only filled (fun x -> numbers (Nx.dct ~axes:[ 1 ] x)));
    (* Magnitudes whose squares pass float32's range take the rescaling
       paths. *)
    ( "var of large values, kept",
      fun x -> numbers (Nx.var ~axes:[ 1 ] ~keepdims:true (Nx.mul_s x 1e30)) );
    ( "std of large values, kept",
      fun x -> numbers (Nx.std ~axes:[ 1 ] ~keepdims:true (Nx.mul_s x 1e30)) );
    ( "vector_norm of large values",
      fun x -> numbers (Nx.vector_norm f32 ~axes:[ 1 ] (Nx.mul_s x 1e30)) );
    ( "set at positions of two axes",
      only filled (fun x ->
          numbers (Nx.set [ Nx.L [ 0 ]; Nx.L [ 0 ] ] (Nx.zeros f32 [| 1 |]) x))
    );
    ( "set under a mask",
      fun x ->
        numbers (Nx.set [ Nx.M (Nx.greater_s x 0.) ] (Nx.scalar f32 0.) x) );
    ( "take at one position",
      only along (fun x -> numbers (Nx.take ~axis:1 (Nx.scalar Nx.int64 0L) x))
    );
    ( "slice of one row at a list of positions",
      only filled (fun x -> numbers (Nx.slice [ Nx.I 0; Nx.L [ 0 ] ] x)) );
    ( "histogram",
      fun x ->
        let edges = Nx.create f32 [| 3 |] [| -4.; 0.; 4. |] in
        numbers (Nx.histogram [ (edges, x); (edges, x) ]) );
    ( "map_segments",
      fun x ->
        numbers
          (Nx.map_segments ~segments:2
             (Nx.zeros Nx.int64 [| Nx.dim 0 x |])
             (fun _ rows -> Nx.neg rows)
             x) );
    ( "matmul_segments",
      only along (fun x ->
          let m = Nx.dim 0 x and n = Nx.dim 1 x in
          numbers
            (Nx.matmul_segments
               (Nx.zeros Nx.int64 [| m; 1 |])
               (Nx.reshape [| m; 1; n |] x)
               (Nx.ones f32 [| 1; n; 1 |]))) );
    (* A row's product with its transpose, which the plan computes in the other
       order and moves. *)
    ( "einsum into the transpose",
      fun x ->
        let r = Nx.sum ~axes:[ 0 ] ~keepdims:true x in
        numbers
          (Nx.einsum (Nx.Pattern.v "i j, j k -> k i | j") [ r; Nx.transpose r ])
    );
    ("complex", fun x -> numbers (Nx.complex Nx.complex64 ~re:x ~im:x));
    ( "conjugate",
      fun x -> numbers (Nx.conjugate (Nx.complex Nx.complex64 ~re:x ~im:x)) );
    ( "a key folded in",
      fun _ -> numbers (Nx.Rng.to_tensor (Nx.Rng.fold_in (Nx.Rng.key 0) 1)) );
  ]

let computed_case =
  let open Gen in
  let extent =
    frequency [ (1, constant 0); (2, constant 1); (3, int_range 2 3) ]
  in
  with_pp
    (fun ppf (m, n, xs) ->
      Format.fprintf ppf "%d × %d of [%s]" m n
        (String.concat "; " (Array.to_list (Array.map string_of_float xs))))
    (let* m = extent in
     let* n = extent in
     (* Quarters, which float32 holds exactly. *)
     let quarter = map (fun k -> Float.of_int k /. 4.) (int_range (-16) 16) in
     let+ xs = array ~size:(constant (m * n)) quarter in
     (m, n, xs))

(* A result an operation computes as a movement of what it computed owns its
   memory, as a fresh result does: a donation of it writes there. The operand
   keeps its elements. *)
let law_moved_in_place (m, n, xs) =
  cover "an empty matrix" (m * n = 0);
  cover "one element" (m * n = 1);
  cover "a matrix" (m >= 2 && n >= 2);
  let elsewhere =
    List.filter
      (fun (name, f) ->
        let x = fresh_at [| m; n |] xs in
        let written = f x in
        equal ~msg:(name ^ ": the operand") (array float_exact) xs
          (Nx.Repr.read ~by:"test" x A.to_array);
        written = Some false)
      moved_results
  in
  equal ~msg:"results written elsewhere" (list string) []
    (List.map fst elsewhere)

let test_set_in_place () =
  let check ~msg idx s =
    let y, grew =
      grown
        (fun () -> (cache (), nines s))
        (fun (c, v) -> Nx.set idx v (Nx.donate c))
    in
    in_place ~msg ~bytes:size grew;
    equal ~msg (array float_exact) (with_row 5 9.) (elements y)
  in
  let pos = Nx.place Mem.on (Nx.scalar Nx.int64 5L) in
  check ~msg:"a window held in data" Nx.[ D (pos, 1); A ] [| 1; width |];
  check ~msg:"a written position" Nx.[ I 5 ] [| width |];
  check ~msg:"a list of positions" Nx.[ L [ 5 ] ] [| 1; width |];
  check ~msg:"positions on two axes" Nx.[ L [ 5 ]; R (0, width) ] [| 1; width |];
  let h = Nx.donate (cache ()) in
  ignore (Nx.set Nx.[ I 5 ] (nines [| width |]) h);
  invalid ~sub:"donated to Nx.set" (fun () -> Nx.copy h)

let test_scatter_in_place () =
  let p = positions [| 1; width |] (Array.make width 5L) in
  let y, grew =
    grown
      (fun () -> (cache (), nines [| 1; width |]))
      (fun (c, u) -> Nx.scatter ~axis:0 p u (Nx.donate c))
  in
  in_place ~msg:"scatter" ~bytes:size grew;
  equal (array float_exact) (with_row 5 9.) (elements y)

(* A donated value on one device is written in place beside a value whole
   on each device of its set, which that device reads by a view of its
   window, and beside one placed on the same device by a call of its own:
   the result lies where the donor does, over its memory. *)
module Pair = (val Nx_support.devices [ device; Nx_support.memory 0 ])

let test_beside_in_place () =
  let n = 1 lsl 16 in
  let host v = Nx.Repr.of_array Nx.Host.v (A.of_array D.Float32 [| n |] v) in
  let alone () = Nx.Placement.device Pair.v device in
  let donor () =
    let a = Nx.place (alone ()) (host (Array.make n 1.)) in
    Nx.add a (Nx.zeros_like a)
  in
  let beside ~msg p =
    let y, grew =
      grown
        (fun () -> (donor (), Nx.place (p ()) (host (Array.make n 2.))))
        (fun (x, b) -> Nx.add (Nx.donate x) b)
    in
    in_place ~msg ~bytes:(4 * n) grew;
    equal ~msg (array float_exact) (Array.make n 3.) (elements y)
  in
  beside ~msg:"whole on each device" (fun () -> Pair.on);
  beside ~msg:"on its device" alone

(* A donated value cut across devices is written in place on each of them,
   each device's result over its window's memory, beside an operand cut
   alike and one whole on each device. A donor whole on each device, beside
   an operand cut across them, holds no device's window of the result alone,
   which so is fresh. *)
let test_cut_in_place () =
  let n = 1 lsl 16 in
  let host v = Nx.Repr.of_array Nx.Host.v (A.of_array D.Float32 [| n |] v) in
  let donor at () =
    let a = Nx.place at (host (Array.make n 1.)) in
    Nx.add a (Nx.zeros_like a)
  in
  let cut = Pair.split ~axis:0 in
  (* Ones over arrays of each device, given up or kept. *)
  let shards ~own () =
    let ones d =
      A.to_device d (A.of_array D.Float32 [| n / 2 |] (Array.make (n / 2) 1.))
    in
    let arrays = Iarray.of_list [ ones device; ones (Nx_support.memory 0) ] in
    if own then Nx.Repr.unsafe_of_shards cut arrays
    else Nx.Repr.of_shards cut arrays
  in
  let case ~msg ?(donor = donor cut) ~fresh b =
    List.iter
      (fun d ->
        let y, grew =
          grown_on d
            (fun () -> (donor (), b ()))
            (fun (x, b) -> Nx.add (Nx.donate x) b)
        in
        let msg = msg ^ " on " ^ Rig.name d in
        if fresh then copied ~msg ~bytes:(2 * n) grew
        else in_place ~msg ~bytes:(2 * n) grew;
        equal ~msg (array float_exact) (Array.make n 3.) (elements y))
      [ device; Nx_support.memory 0 ]
  in
  case ~msg:"cut alike" ~fresh:false (fun () ->
      Nx.place (Pair.split ~axis:0) (host (Array.make n 2.)));
  case ~msg:"whole on each device" ~fresh:false (fun () ->
      Nx.place Pair.on (host (Array.make n 2.)));
  case ~msg:"a whole donor beside a cut operand" ~donor:(donor Pair.on)
    ~fresh:true (fun () -> Nx.place cut (host (Array.make n 2.)));
  case ~msg:"shards given up" ~donor:(shards ~own:true) ~fresh:false (fun () ->
      Nx.place cut (host (Array.make n 2.)));
  case ~msg:"shards kept" ~donor:(shards ~own:false) ~fresh:true (fun () ->
      Nx.place cut (host (Array.make n 2.)));
  (* One handle at two operands: both read the memory taken. *)
  List.iter
    (fun d ->
      let y, grew =
        grown_on d (donor cut) (fun x ->
            let h = Nx.donate x in
            Nx.add h h)
      in
      let msg = "one handle twice on " ^ Rig.name d in
      in_place ~msg ~bytes:(2 * n) grew;
      equal ~msg (array float_exact) (Array.make n 2.) (elements y))
    [ device; Nx_support.memory 0 ]

(* A result an operation moves from what it computed over a value cut across
   devices holds each device's window of that memory, as on one device: a
   donation of it writes in place on each device. The movements keep the cut: a
   reduction's kept axis beside the cut one, and the bitcast that makes a
   complex value of its parts. *)
let test_cut_moved_in_place () =
  let n = 1 lsl 14 in
  let cut = Pair.split ~axis:0 in
  let donor () =
    let a =
      Nx.place cut
        (Nx.Repr.of_array Nx.Host.v
           (A.of_array D.Float32 [| n; 4 |] (Array.make (4 * n) 1.)))
    in
    Nx.add a (Nx.zeros_like a)
  in
  let case ~msg ~bytes ~expected ~read make =
    List.iter
      (fun d ->
        let y, grew =
          grown_on d (fun () -> make (donor ())) (fun r -> Nx.neg (Nx.donate r))
        in
        let msg = msg ^ " on " ^ Rig.name d in
        in_place ~msg ~bytes grew;
        equal ~msg (array float_exact) expected (read y))
      [ device; Nx_support.memory 0 ]
  in
  case ~msg:"sum along the uncut axis, kept"
    ~bytes:(4 * n / 2)
    ~expected:(Array.make n (-4.)) ~read:elements
    (fun x -> Nx.sum ~axes:[ 1 ] ~keepdims:true x);
  case ~msg:"mean along the uncut axis, kept"
    ~bytes:(4 * n / 2)
    ~expected:(Array.make n (-1.)) ~read:elements
    (fun x -> Nx.mean ~axes:[ 1 ] ~keepdims:true x);
  case ~msg:"a complex value of cut parts"
    ~bytes:(8 * 4 * n / 2)
    ~expected:(Array.make (4 * n) (-1.))
    ~read:(fun y -> elements (Nx.real Nx.float32 y))
    (fun x -> Nx.complex Nx.complex64 ~re:x ~im:x)

(* A read for the extent of a call leaves the memory to the next donation,
   where a crossing ({!Nx.Repr.array}) shares it for good. *)
let test_read_in_place () =
  let read c =
    Nx.Repr.read ~by:"test" c (fun a ->
        Nx_array.read a (fun b -> ignore b.{0}));
    c
  in
  let y, grew =
    grown
      (fun () -> (read (cache ()), nines [| width |]))
      (fun (c, u) -> Nx.set Nx.[ I 5 ] u (Nx.donate c))
  in
  in_place ~msg:"after Repr.read" ~bytes:size grew;
  equal (array float_exact) (with_row 5 9.) (elements y);
  let _, grew =
    grown
      (fun () ->
        let c = cache () in
        ignore (Nx.Repr.array ~by:"test" c);
        (c, nines [| width |]))
      (fun (c, u) -> Nx.set Nx.[ I 5 ] u (Nx.donate c))
  in
  copied ~msg:"after Repr.array" ~bytes:size grew

(* [donated_during_read donate] reads a cache with [Nx.Repr.read] and, while
   the read holds it, runs [donate c], which donates it: the donation computes
   into fresh memory and leaves the read's bytes as they were. *)
let donated_during_read donate =
  let c = cache () in
  let y =
    Nx.Repr.read ~by:"test" c (fun a ->
        let before = A.to_array a in
        let y = donate c in
        let fresh = Option.get (Nx.Repr.array ~by:"test" y) in
        satisfies ~msg:"the donation's result" ~claim:"apart from the read" pass
          (fun () -> not (Rig.Buffer.overlaps (A.buffer a) (A.buffer fresh)))
          ();
        equal ~msg:"the read's bytes" (array float_exact) before (A.to_array a);
        y)
  in
  equal (array float_exact) (with_row 5 9.) (elements y)

let set_row c = Nx.set Nx.[ I 5 ] (nines [| width |]) (Nx.donate c)

let test_read_donated_inside () = donated_during_read set_row

(* The second domain starts inside [f], after Repr.read has taken its claim,
   and [f] joins it before returning, so its donation runs while the claim is
   held on every run. *)
let test_read_donated_across () =
  donated_during_read (fun c -> Domain.join (Domain.spawn (fun () -> set_row c)))

let test_init_in_place () =
  let a = on_mem [| 2; rows |] (Array.make (2 * rows) 1.) in
  let b = on_mem [| 2; width |] (Array.make (2 * width) 1.) in
  let plus_two =
    Array.init (rows * width) (fun i -> Float.of_int (i / width) +. 2.)
  in
  let p = Nx.Pattern.v "n i, n o -> i o | n" in
  let y, grew =
    grown cache (fun g -> Nx.contract f32 ~init:(Nx.donate g) p a b)
  in
  in_place ~msg:"contract" ~bytes:size grew;
  equal (array float_exact) plus_two (elements y);
  (* [b]'s names before [a]'s: the kernel's result is the transpose. *)
  let p = Nx.Pattern.v "n o, n i -> i o | n" in
  let y, grew =
    grown cache (fun g -> Nx.contract f32 ~init:(Nx.donate g) p b a)
  in
  copied ~msg:"contract, transposed" ~bytes:size grew;
  equal (array float_exact) plus_two (elements y)

(* A handle a movement passes on as a view reads the donor's memory at the
   result's own index, C-contiguous: its consumer writes there. *)
let test_view_in_place () =
  let y, grew =
    grown cache (fun c -> Nx.neg (Nx.reshape [| rows * width |] (Nx.donate c)))
  in
  in_place ~msg:"through a reshape" ~bytes:size grew;
  equal (array float_exact) (Array.map Float.neg original) (elements y)

(* where writes into its donated second or third operand; a donated condition,
   of another dtype than the result, is freed naming it. *)
let test_where_in_place () =
  let n = rows * width in
  let even () =
    Nx.place Mem.on (Nx.init Nx.bool [| n |] (fun i -> i.(0) mod 2 = 0))
  in
  let ones () = on_mem [| n |] (Array.make n 1.) in
  let twos () = on_mem [| n |] (Array.make n 2.) in
  let chosen = Array.init n (fun i -> if i mod 2 = 0 then 1. else 2.) in
  let donated ~msg f =
    let y, grew = grown (fun () -> (even (), ones (), twos ())) f in
    in_place ~msg ~bytes:(4 * n) grew;
    equal ~msg (array float_exact) chosen (elements y)
  in
  donated ~msg:"the second" (fun (c, a, b) -> Nx.where c (Nx.donate a) b);
  donated ~msg:"the third" (fun (c, a, b) -> Nx.where c a (Nx.donate b));
  (* Computed, so the condition owns its memory. *)
  let c = Nx.donate (Nx.logical_and (even ()) (even ())) in
  equal ~msg:"a donated condition" (array float_exact) chosen
    (elements (Nx.where c (ones ()) (twos ())));
  invalid ~sub:"donated to Nx.where" (fun () -> Nx.copy c)

(* A value over every other element of an array its caller gives up owns
   that memory, which is not C-contiguous: its donation computes into fresh
   memory. *)
let test_strided_copied () =
  let n = 1 lsl 16 in
  let a =
    A.of_array D.Float32
      [| 2 * n |]
      (Array.init (2 * n) (fun i -> Float.of_int (i mod 2)))
  in
  let odd = A.move (Slice [| { start = 1; count = n; step = 2 } |]) a in
  let x = Nx.Repr.unsafe_of_array Nx.Host.v (Option.get odd) in
  let y, over = over_donor Nx.neg x in
  equal ~msg:"over the donor's memory" bool false over;
  equal (array float_exact) (Array.make n (-1.)) (elements y)

(* A value that is a broadcast of the first row of memory it owns, of as
   many elements as the value: an update of it cannot be written in place,
   which would store every row into that one row, so it computes into fresh
   memory, and every row it does not set keeps the donor's elements. *)
let test_broadcast_copied () =
  let a =
    A.of_array D.Float32 [| 12 |]
      (Array.init 12 (fun i -> Float.of_int ((i mod 4) + 1)))
  in
  let row = A.move (Slice [| { start = 0; count = 4; step = 1 } |]) a in
  let wide = A.move (Broadcast [| 3; 4 |]) (Option.get row) in
  let x = Nx.Repr.unsafe_of_array Nx.Host.v (Option.get wide) in
  let nines = Nx.create f32 [| 4 |] (Array.make 4 9.) in
  let y, over = over_donor (Nx.set Nx.[ L [ 1 ] ] nines) x in
  equal ~msg:"over the donor's memory" bool false over;
  equal ~msg:"the rows" (array float_exact)
    [| 1.; 2.; 3.; 4.; 9.; 9.; 9.; 9.; 1.; 2.; 3.; 4. |]
    (elements y)

(* A value that is not donated, or that shares the donated memory, keeps its
   elements, and the result is the same. *)
let test_kept () =
  let v = nines [| 1; width |] in
  let c = cache () in
  let y, grew = grown (fun () -> c) (fun c -> Nx.set Nx.[ L [ 5 ] ] v c) in
  copied ~msg:"not donated" ~bytes:size grew;
  equal ~msg:"the result" (array float_exact) (with_row 5 9.) (elements y);
  equal ~msg:"the operand" (array float_exact) original (elements c);
  let shared () =
    let c = cache () in
    (c, Nx.reshape [| rows * width |] c)
  in
  let (y, flat), grew =
    grown shared (fun (c, flat) ->
        (Nx.set Nx.[ L [ 5 ] ] v (Nx.donate c), flat))
  in
  copied ~msg:"shared" ~bytes:size grew;
  equal ~msg:"the result" (array float_exact) (with_row 5 9.) (elements y);
  equal ~msg:"the view" (array float_exact) original (elements flat)

(* An operation may read one handle at two operands, and a donor beside its
   handle raises. Where it reads the memory at other indices than the
   result's own, as a scatter's updates or a contraction's operand, it
   computes into fresh memory; where at the result's own index, as an
   elementwise operand, it may still write there. *)
let test_donor_beside () =
  let p =
    positions [| rows; width |]
      (Array.init (rows * width) (fun i ->
           Int64.of_int (rows - 1 - (i / width))))
  in
  let twice f h = f h h in
  let y, grew =
    grown
      (fun () -> Nx.donate (cache ()))
      (twice (fun u h -> Nx.scatter ~axis:0 p u h))
  in
  copied ~msg:"the scatter's updates" ~bytes:size grew;
  equal ~msg:"rows reversed" (array float_exact)
    (Array.init (rows * width) (fun i -> Float.of_int (rows - 1 - (i / width))))
    (elements y);
  let h = Nx.donate (cache ()) in
  ignore (Nx.scatter ~axis:0 p h h);
  invalid ~sub:"donated to Nx.scatter" (fun () -> Nx.copy h);
  let n = 128 in
  let ones = on_mem [| n; n |] (Array.make (n * n) 1.) in
  let sums i = Float.of_int ((n * n * i) + (n * (n - 1) / 2)) in
  let p = Nx.Pattern.v "i k, k j -> i j | k" in
  let y, grew =
    grown
      (fun () ->
        Nx.donate (on_mem [| n; n |] (Array.init (n * n) Float.of_int)))
      (fun g -> Nx.contract f32 ~init:g p g ones)
  in
  copied ~msg:"the contraction's operand" ~bytes:(4 * n * n) grew;
  equal ~msg:"init plus the product" (array float_exact)
    (Array.init (n * n) (fun i -> Float.of_int i +. sums (i / n)))
    (elements y);
  let y, grew =
    grown (fun () -> Nx.donate (cache ())) (twice Nx.add)
  in
  in_place ~msg:"an elementwise operand" ~bytes:size grew;
  let doubled = Array.map (fun x -> 2. *. x) original in
  equal ~msg:"doubled" (array float_exact) doubled (elements y);
  let c = cache () in
  let flat = Nx.reshape [| rows * width |] c in
  let y = twice Nx.add (Nx.donate c) in
  equal ~msg:"doubled, shared" (array float_exact) doubled (elements y);
  equal ~msg:"the view" (array float_exact) original (elements flat)

(* A function of several operations reads its handles as shared memory: a
   consumer of that handle inside it, here a rule at [softmax]'s first
   operation, computes into fresh memory and leaves the elements [softmax]
   reads as they were. *)
let test_inside_composite () =
  let expected = elements (Nx.softmax ~axes:[ 1 ] (cache ())) in
  let h = Nx.donate (cache ()) and taken = ref None in
  let rule _ ~by op =
    if Option.is_none !taken then
      taken :=
        Some
          (match Nx.add h (nines [| width |]) with
          | _ -> "consumed"
          | exception Invalid_argument m -> m);
    Nx.Prim.eval ~by op
  in
  let y =
    Nx.Prim.interpret ~name:"test.taker" Extent rule (fun _ ->
        Nx.softmax ~axes:[ 1 ] h)
  in
  (match !taken with
  | Some "consumed" -> ()
  | Some m when contains m "was donated to Nx.softmax" -> ()
  | t -> equal ~msg:"the consumer" (option string) (Some "consumed") t);
  equal ~msg:"the softmax" (array float_exact) expected (elements y)

(* An eager broadcasting call on one domain, while an [Extent] lives on
   another, frees its donor's memory at once: the extent is not around it.
   The donor stays reachable, so no collection explains the bytes. *)
let test_extent_elsewhere () =
  let n = 4096 in
  let wide = on_mem [| 2; n |] (Array.make (2 * n) 1.) in
  let run () =
    let x = on_mem [| n |] (Array.make n 2.) in
    let eager () =
      let before = settled () in
      let y = Nx.add (Nx.donate x) wide in
      Rig.free_cache device;
      (y, Rig.allocated device - before)
    in
    let y, grew =
      Nx.Prim.interpret ~name:"test.extent" Extent
        (fun _ ~by op -> Nx.Prim.eval ~by op)
        (fun _ -> Domain.join (Domain.spawn eager))
    in
    (x, y, grew)
  in
  ignore (run ());
  let x, y, grew = run () in
  less ~msg:"the donor freed" int ~than:(4 * 2 * n) grew;
  equal ~msg:"the sum" (array float_exact) (Array.make (2 * n) 3.)
    (elements (Nx.reshape [| 2 * n |] y));
  raises (Invalid_argument (donated_in "Nx.copy" x)) (fun () -> Nx.copy x)

(* An operation whose kernels decline once its checks pass raises and returns
   its handles' memory, as a consumer that raises does, the memory it took
   for its result included: on a set whose kernels decline
   [Add], a sum that may write into its handle's memory, and one beside a
   wider operand, which may not. The operands stay reachable, so no
   collection explains the bytes. *)
module Dec = (val Nx.devices ~kernels:(module Nx_support.Declining) [ device ])

(* [xs] of shape [s] on [Dec] in memory of its own: a copy, since the set's
   kernels decline the sum [on_mem] computes. *)
let on_dec s xs =
  Nx.copy
    (Nx.place Dec.on (Nx.Repr.of_array Nx.Host.v (A.of_array D.Float32 s xs)))

let test_declined_frees () =
  let n = 1 lsl 14 in
  let freed y =
    let h = Nx.donate (on_dec [| n |] (Array.make n 1.)) in
    let before = settled () in
    invalid ~sub:"does not compute Add" (fun () -> Nx.add h y);
    let freed = before - settled () in
    ignore (Sys.opaque_identity y);
    invalid ~sub:(dead_in "Nx.copy" h "Nx.add") (fun () -> Nx.copy h);
    freed
  in
  let freed ~msg y =
    ignore (freed y);
    at_least ~msg int ~than:(4 * n) (freed y)
  in
  freed ~msg:"a sum that may write in place" (on_dec [| n |] (Array.make n 2.));
  freed ~msg:"a sum beside a wider operand"
    (on_dec [| 2; n |] (Array.make (2 * n) 2.))

(* A Values rule may keep the arrays it receives, as a tape keeps a
   derivative's primals. The handle's memory is shared from then on, so its
   next consumer computes into fresh memory, leaving the kept arrays'
   elements as they were. *)
type ('v, 's, 'd) Nx.Prim.payload +=
  | Held : ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.Prim.payload

let test_kept_by_rule () =
  let kept = ref [] in
  let rule i ~by op =
    let held (type v s d) (x : (v, s, d) Nx.t) : (v, s, d) Nx.t =
      match Nx.Prim.payload i x with Some (Held y) -> y | _ -> x
    in
    let (Nx.Prim.Operands xs) = Nx.Prim.operands op in
    List.iter
      (fun (Nx.Prim.Any x) ->
        if Nx.Prim.owner x = None then
          kept := (fun () -> elements (Nx.cast f32 x)) :: !kept)
      xs;
    Nx.Prim.eval ~by (Nx.Prim.map held op)
  in
  let h = Nx.donate (cache ()) and zeros = cache () in
  let y =
    Nx.Prim.interpret ~name:"test.tape" Values rule (fun i ->
        let t = Nx.Prim.traced i (Nx.Prim.form zeros) (Held zeros) in
        Nx.sub h t)
  in
  equal ~msg:"the difference" (array float_exact) (Array.make (rows * width) 0.)
    (elements y);
  equal ~msg:"the arrays the rule received" int 1 (List.length !kept);
  either ~msg:"the handle's next use" (array float_exact) ~by:[ "Nx.sub" ]
    (Array.map Float.neg original)
    (fun () -> elements (Nx.neg h));
  List.iter
    (fun read -> equal ~msg:"a kept array" (array float_exact) original (read ()))
    !kept

(* A donated call gives the bits of the same call undonated, a NaN for a
   NaN, whose bits follow the operands' addresses: a scatter of every
   combine with repeated positions, positions outside the axis, NaN, -0. and
   infinities, and a bfloat16 init summed in float32 over a drawn number of
   terms. *)
type scatter_case = {
  combine : Nx.combine;
  target : float array;
  targets : int64 array;
  updates : float array;
}

let specials = [ 0.; -0.; 1.5; -2.; Float.nan; Float.infinity; 3e38 ]

let scatter_case =
  Gen.with_pp
    (fun ppf c ->
      let fs a =
        String.concat "; " (Array.to_list (Array.map Float.to_string a))
      in
      Format.fprintf ppf "%s target [%s] at [%s] updates [%s]"
        (match c.combine with
        | Nx.Set -> "Set"
        | Add -> "Add"
        | Max -> "Max"
        | Min -> "Min")
        (fs c.target)
        (String.concat "; "
           (Array.to_list (Array.map Int64.to_string c.targets)))
        (fs c.updates))
    (let open Gen in
     let* combine = of_list Nx.[ Set; Add; Max; Min ] in
     let* n = int_range 1 6 in
     let* m = int_range 0 12 in
     let* target = array ~size:(constant n) (of_list specials) in
     let* targets =
       array ~size:(constant m)
         (map Int64.of_int (int_range (-1) n))
     in
     let+ updates = array ~size:(constant m) (of_list specials) in
     { combine; target; targets; updates })

(* Float32 values, a NaN for a NaN, whose bits follow the operands'
   addresses. *)
let same_f32 = Nx_support.elements D.Float32
let f32s x = Array.to_list (elements x)

let law_scatter_bits =
  prop "a donated scatter gives the undonated one's values" scatter_case
    (fun c ->
      let m = Array.length c.updates and n = Array.length c.target in
      let repeated =
        Array.length (Array.of_list (List.sort_uniq compare (Array.to_list c.targets)))
        < m
      in
      cover "a repeated position" repeated;
      cover "a position outside the axis"
        (Array.exists (fun t -> t < 0L || t >= Int64.of_int n) c.targets);
      cover "a NaN target" (Array.exists Float.is_nan c.target);
      let p = Nx.create Nx.int64 [| m |] c.targets in
      let u = fresh c.updates in
      let combine = c.combine in
      let kept = Nx.scatter ~combine ~axis:0 p u (fresh c.target) in
      let given = Nx.scatter ~combine ~axis:0 p u (Nx.donate (fresh c.target)) in
      equal same_f32 (f32s kept) (f32s given))

(* One handle at two operands of one operation gives what the operation gives
   two undonated copies, and consumes the handle's memory, naming the
   operation: a product, which may write into the memory, a sum beside the
   transpose, which reads it in another layout, a matrix product, which reads
   it at other indices than the result's own, and a scatter of a matrix into
   itself. A second donation of the value raises. *)
let square =
  Gen.with_pp
    (fun ppf (n, xs) ->
      Format.fprintf ppf "%dx%d [%s]" n n
        (String.concat "; " (Array.to_list (Array.map Float.to_string xs))))
    (let open Gen in
     let* n = int_range 0 4 in
     let+ xs = array ~size:(constant (n * n)) (of_list specials) in
     (n, xs))

let law_one_donor_twice =
  prop "one handle at two operands gives the undonated result" square
    (fun (n, xs) ->
      cover "no element" (n = 0);
      cover "one element" (n = 1);
      cover "a matrix" (n >= 2);
      let s = [| n; n |] in
      let rows = Array.init (n * n) (fun i -> Int64.of_int (n - 1 - (i / n))) in
      let p = Nx.create Nx.int64 s rows in
      let ops =
        [
          ("Nx.mul", fun a b -> Nx.mul a b);
          ("Nx.add", fun a b -> Nx.add a (Nx.transpose b));
          ("Nx.matmul", fun a b -> Nx.matmul a b);
          ("Nx.scatter", fun a b -> Nx.scatter ~axis:0 p a b);
        ]
      in
      List.iter
        (fun (by, f) ->
          let kept = f (fresh_at s xs) (fresh_at s xs) in
          let x = fresh_at s xs in
          let h = Nx.donate x in
          equal
            ~msg:(by ^ ", one handle twice")
            same_f32 (f32s kept)
            (f32s (f h h));
          raises (Invalid_argument (donated_in "Nx.copy" x)) (fun () ->
              Nx.copy x);
          raises (Invalid_argument (donated_in "Nx.donate" x)) (fun () ->
              Nx.donate x);
          raises (Invalid_argument (dead_in "Nx.copy" h by)) (fun () ->
              Nx.copy h))
        ops)

(* Two handles of one donated value, each through a chain of movements, give
   in one operation what the operation gives undonated copies through the
   same movements. The operation consumes the memory of both, naming itself;
   the handle donated reads its elements or names the operation, as a chain
   that copies leaves its memory alone or not. A donor beside its handle
   raises. A recut, a reshape of a transpose, copies; the others make
   views. *)
type movement = Transpose | Flip | Flatten | Recut | Whole

let movement_name = function
  | Transpose -> "transpose"
  | Flip -> "flip"
  | Flatten -> "flatten"
  | Recut -> "recut"
  | Whole -> "whole"

let move n x = function
  | Transpose -> Nx.transpose x
  | Flip -> Nx.flip x
  | Flatten -> Nx.reshape [| n; n |] (Nx.reshape [| n * n |] x)
  | Recut -> Nx.reshape [| n; n |] (Nx.reshape [| n * n |] (Nx.transpose x))
  | Whole -> Nx.slice [ A; A ] x

let chain n x ms = List.fold_left (move n) x ms

let movements =
  Gen.list ~size:(Gen.int_range 0 3)
    (Gen.of_list
       ~pp:(fun ppf m -> Format.pp_print_string ppf (movement_name m))
       [ Transpose; Flip; Flatten; Recut; Whole ])

let moved_case =
  let names ms = String.concat "; " (List.map movement_name ms) in
  Gen.with_pp
    (fun ppf ((n, xs), m1, m2, beside) ->
      Format.fprintf ppf "%dx%d [%s] through [%s], %s" n n
        (String.concat "; " (Array.to_list (Array.map Float.to_string xs)))
        (names m1)
        (if beside then "beside the donor"
         else Printf.sprintf "beside [%s]" (names m2)))
    Gen.(quad square movements movements bool)

let law_moved_twice =
  prop
    ~examples:[ ((2, [| 0.; 1.5; -2.; 3e38 |]), [ Recut ], [], true) ]
    "two handles of one value through movements give the undonated result"
    moved_case (fun ((n, xs), m1, m2, beside) ->
      let copies m = n >= 2 && List.mem Recut m in
      cover "a copy passed on" (copies m1 || ((not beside) && copies m2));
      cover "the donor beside a moved handle" (beside && m1 <> []);
      cover "two moved handles" ((not beside) && m1 <> [] && m2 <> []);
      let s = [| n; n |] in
      List.iter
        (fun (by, f) ->
          let copy () = fresh_at s xs in
          let x = copy () in
          let h = Nx.donate x in
          let a = chain n h m1 in
          if beside then
            raises (Invalid_argument (donated_in by x)) (fun () -> f a x)
          else begin
            let kept = f (chain n (copy ()) m1) (chain n (copy ()) m2) in
            let b = chain n h m2 in
            equal ~msg:by same_f32 (f32s kept) (f32s (f a b));
            let dies y =
              raises (Invalid_argument (dead_in "Nx.copy" y by)) (fun () ->
                  Nx.copy y)
            in
            List.iter dies [ a; b ];
            match Nx.copy h with
            | c ->
                equal ~msg:(by ^ ": the handle") same_f32
                  (f32s (fresh_at s xs)) (f32s c)
            | exception Invalid_argument m ->
                equal ~msg:(by ^ ": the handle") string
                  (dead_in "Nx.copy" h by) m
          end)
        [
          ("Nx.mul", fun a b -> Nx.mul a b);
          ("Nx.add", fun a b -> Nx.add a b);
          ("Nx.matmul", fun a b -> Nx.matmul a b);
        ])

let terms = Gen.int_range 1 2100

let law_init_bits =
  prop "a donated bfloat16 init gives the undonated one's bits" terms (fun k ->
      cover "more terms than a block of 1024" (k > 1024);
      let value i = Float.of_int ((i * 37 mod 11) - 5) /. 3. in
      let a = fresh_at [| k; 3 |] (Array.init (3 * k) value) in
      let b = fresh_at [| k; 5 |] (Array.init (5 * k) (fun i -> value (i + 7))) in
      let init () =
        Nx.cast D.Bfloat16 (fresh_at [| 3; 5 |] (Array.init 15 value))
      in
      let a = Nx.cast D.Bfloat16 a and b = Nx.cast D.Bfloat16 b in
      let p = Nx.Pattern.v "k i, k o -> i o | k" in
      let bits y = elements (Nx.bitcast D.Uint16 y) in
      let kept = Nx.contract Nx.bfloat16 ~init:(init ()) p a b in
      let given = Nx.contract Nx.bfloat16 ~init:(Nx.donate (init ())) p a b in
      equal (array int) (bits kept) (bits given))

(* On two domains: reading a value and donating it to an addition or to a
   function of several operations. Each run is explained by some order: a read
   before the donation gives the elements, after it raises; one donation of a
   value wins and any other raises. *)
type model = { xs : float array; mutable dead : bool }

let value = abstract "x"
let make_ref xs = { xs; dead = false }
let make_sys xs = fresh xs

let read_ref m =
  if m.dead then Error () else Ok (Array.map (fun v -> v +. v) m.xs)

let read_sys x =
  match elements (Nx.add x x) with
  | ys -> Ok ys
  | exception Invalid_argument _ -> Error ()

let consume_ref m =
  if m.dead then Error ()
  else begin
    m.dead <- true;
    Ok (Array.map (fun v -> v +. 1.) m.xs)
  end

let consume_sys x =
  match
    elements
      (Nx.add (Nx.donate x) (Nx.add (Nx.zeros_like x) (Nx.scalar f32 1.)))
  with
  | ys -> Ok ys
  | exception Invalid_argument _ -> Error ()

(* A function of several operations reading its handle, the number of
   distinct keys. *)
let composite_ref m =
  if m.dead then Error ()
  else begin
    m.dead <- true;
    let distinct = List.sort_uniq compare (Array.to_list m.xs) in
    Ok [| Float.of_int (List.length distinct) |]
  end

let composite_sys x =
  match elements (Nx.cast f32 (Nx.unique (Nx.donate x)).count) with
  | ys -> Ok ys
  | exception Invalid_argument _ -> Error ()

let outcome = result (array float_exact) unit

let floats2 =
  Gen.with_pp
    (fun ppf a ->
      Format.fprintf ppf "[%s]"
        (String.concat "; " (Array.to_list (Array.map string_of_float a))))
    (Gen.array ~size:(Gen.int_range 1 3) (Gen.of_list [ 0.; 1.; -2.; 3.5 ]))

(* On two domains: handles given to consumers and movements. A handle's state
   is the set of what its memory may be: free, or taken by a named function.
   A consumer that meets the memory read by a call on the other domain leaves
   it to that call, so a handle a consumer read may still be free. An
   operation of two handles that loses one to another domain may have taken
   the other. Every run is explained by some order, every result is computed
   from the elements, and a refusal names a function that took one of the
   operation's handles. *)
type handle = { ys : float array; mutable states : string option list }

let handle = abstract "h"
let make_handle ys = { ys; states = [ None ] }
let make_handle_sys ys = Nx.donate (fresh ys)
let taken = result (array float_exact) string

(* What a refusal names: the function the handle went to. *)
let taker msg =
  let has s =
    let n = String.length s and m = String.length msg in
    let rec go i = i + n <= m && (String.sub msg i n = s || go (i + 1)) in
    go 0
  in
  match
    List.find_opt
      (fun f -> has ("donated to " ^ f))
      [ "Nx.add"; "Nx.mul"; "Nx.sub"; "test.call" ]
  with
  | Some f -> f
  | None -> msg

let refused f =
  match f () with ys -> Ok ys | exception Invalid_argument m -> Error (taker m)

let free h = List.mem None h.states
let union a b = List.sort_uniq compare (a @ b)

(* Whether [h] may have gone to [e]: taken by it, or free and taken by it in
   flight. A consumer of two handles may take one handle's memory and then
   meet the other's taken, so a free handle may then have gone to one in
   flight, and is dead from then on. *)
let lost_to e h =
  List.mem (Some e) h.states || ((e = "Nx.sub" || e = "test.call") && free h)

(* [h] read by the consumer [by]: its memory taken by it, or left to a call
   on the other domain. *)
let consumed by h =
  h.states <- union [ Some by ] (List.filter Option.is_none h.states)

(* A one-handle operation [by] whose result's elements are [f]'s. *)
let judge1 by f h out =
  cover "a later operation raises naming the first"
    (match out with Ok (Error _) -> true | Ok (Ok _) | Error _ -> false);
  match out with
  | Ok (Ok ys) ->
      if not (free h) then fail (by ^ " took a taken handle");
      equal (array float_exact) (f h.ys) ys;
      consumed by h
  | Ok (Error e) ->
      if not (lost_to e h) then fail (by ^ " raised naming " ^ e);
      h.states <- [ Some e ]
  | Error exn -> raise exn

(* Twos beside [h]: its shape answers whether it lives or not. *)
let twos h = fresh (Array.make (Nx.shape h).(0) 2.)
let add_ref = judge1 "Nx.add" (Array.map (fun v -> v +. 2.))
let mul_ref = judge1 "Nx.mul" (Array.map (fun v -> v *. 2.))
let add_sys h = refused (fun () -> elements (Nx.add h (twos h)))
let mul_sys h = refused (fun () -> elements (Nx.mul h (twos h)))

(* A movement reads a free handle and consumes nothing. Its result is a handle
   no command reads. *)
let reshape_ref h = function
  | Ok (Ok _) ->
      if not (free h) then fail "Nx.reshape read a taken handle"
  | Ok (Error e) ->
      if not (lost_to e h) then fail ("Nx.reshape raised naming " ^ e);
      h.states <- [ Some e ]
  | Error exn -> raise exn

let reshape_sys h =
  refused (fun () ->
      ignore (Nx.reshape [| 1; (Nx.shape h).(0) |] h);
      [||])

(* [sub h1 h2] checks both handles, then reads them: a loser lost one handle,
   and may have taken the other if it was free. [sub h h] reads one handle.
   The result's elements are [f]'s. *)
let pair_ref f by h1 h2 out =
  let two = h1 != h2 in
  (* Most such calls run in the program's prefix, on one domain: the label shows
     the law's arm of two consumed handles reached, not the race, which "two
     calls taking one pair of handles in opposite orders" holds. Its share falls
     as the machine's load rises, when fewer branch calls meet free handles. *)
  cover "a call consumes two handles"
    (two && match out with Ok (Ok _) -> true | Ok (Error _) | Error _ -> false);
  cover "one handle refused, the other free"
    (two
    &&
    match out with
    | Ok (Error e) ->
        let lost = lost_to e in
        (lost h1 && free h2) || (lost h2 && free h1)
    | Ok (Ok _) | Error _ -> false);
  if not two then judge1 by (Array.map (fun v -> f v v)) h1 out
  else
    match out with
    | Ok (Ok ys) ->
        if not (free h1 && free h2) then fail (by ^ " took a taken handle");
        equal (array float_exact) (Array.map2 f h1.ys h2.ys) ys;
        consumed by h1;
        consumed by h2
    | Ok (Error e) ->
        let lost = lost_to e in
        let taken h = if free h then union h.states [ Some by ] else h.states in
        if not (lost h1 || lost h2) then fail (by ^ " raised naming " ^ e);
        let s1 = if lost h1 then [ Some e ] else [] in
        let s1 = if lost h2 then union s1 (taken h1) else s1 in
        let s2 = if lost h2 then [ Some e ] else [] in
        let s2 = if lost h1 then union s2 (taken h2) else s2 in
        h1.states <- s1;
        h2.states <- s2
    | Error exn -> raise exn

let sub2_ref = pair_ref ( -. ) "Nx.sub"
let sub2_sys h1 h2 = refused (fun () -> elements (Nx.sub h1 h2))

let pair =
  Gen.with_pp
    (fun ppf a ->
      Format.fprintf ppf "[%s]"
        (String.concat "; " (Array.to_list (Array.map string_of_float a))))
    (Gen.array ~size:(Gen.int_range 2 2) (Gen.of_list [ 0.; 1.; -2.; 3.5 ]))

(* A consumer of several operations, [h1 - h2] read from its operands'
   arrays. *)
let host_floats a = A.to_array (A.expect D.Float32 a)

let call_ref = pair_ref ( -. ) "test.call"

(* It writes [h1 - h2] over [h1]'s memory where it may take it, reading
   each element of [h1] through the taken array before writing it. *)
let difference h1 h2 =
  Nx.Prim.Consumer.with_ ~by:"test.call" [ Any h1; Any h2 ] (fun c ->
      let read i = host_floats (Nx.Prim.Consumer.arrays c i).(0) in
      let b = read 1 in
      let n = Array.length b in
      match
        Nx.Prim.Consumer.take c 0 ~piece:0 D.Float32
          (A.Layout.contiguous [| n |])
      with
      | Some a ->
          for k = 0 to n - 1 do
            A.set a [| k |] (A.get a [| k |] -. b.(k))
          done;
          A.to_array a
      | None -> Array.map2 ( -. ) (read 0) b)

let call_sys h1 h2 = refused (fun () -> difference h1 h2)

(* The consumers of two handles, listed twice, so that two domains often take
   one pair in opposite orders. *)
let call = command "call" (handle ^-> handle ^-> judges taken) call_ref call_sys
let sub2 = command "sub2" (handle ^-> handle ^-> judges taken) sub2_ref sub2_sys

let commands =
  [
    command "make" (floats2 @-> makes value) make_ref make_sys;
    command "read" (value ^-> returns outcome) read_ref read_sys;
    command "consume" (value ^-> returns outcome) consume_ref consume_sys;
    command "composite" (value ^-> returns outcome) composite_ref composite_sys;
    (* Listed twice, so that more pair calls meet two free handles. *)
    command "make a handle" (pair @-> makes handle) make_handle make_handle_sys;
    command "make a handle" (pair @-> makes handle) make_handle make_handle_sys;
    command "add" (handle ^-> judges taken) add_ref add_sys;
    command "mul" (handle ^-> judges taken) mul_ref mul_sys;
    command "reshape" (handle ^-> judges taken) reshape_ref reshape_sys;
    call;
    sub2;
    call;
    sub2;
  ]

(* On one domain: donated values, their handles and values of their own,
   across calls. A value's word is live or donated. A handle reads memory
   that no call has read yet, or that the calls listed have read: a later
   use of it reads its elements or raises naming one of them. A movement of a
   handle is a handle over the same memory; one of a value of its own is a
   value of its own over it. Every result is computed from the elements, and
   every refusal names the donation or a call that read the handle. *)
type memory = { mutable read_by : string list }

type held = {
  mem : memory;
  word : bool ref;  (* Donated, for a value of its own. *)
  handle : bool;
  dims : int array;
  xs : float array;
}

let held =
  abstract "v" ~invariant:(fun r s ->
      equal ~msg:"donated tells a handle" bool r.handle (Nx.Prim.donated s);
      equal ~msg:"its shape answers" (array int) r.dims (Nx.shape s))

let dims_text r =
  String.concat "; " (List.map string_of_int (Array.to_list r.dims))

(* Whether [m] is [by]'s refusal of [r]: a donated value of its own, or a
   handle a call read, naming that call. *)
let refuses by r m =
  if r.handle then
    List.exists
      (fun f ->
        m
        = Printf.sprintf "%s: float32 [%s] was donated to %s" by (dims_text r)
            f)
      r.mem.read_by
  else
    !(r.word)
    && m = Printf.sprintf "%s: float32 [%s] was donated" by (dims_text r)

(* Whether a use of [r] surely reads its elements; else it may raise. *)
let sure r = if r.handle then r.mem.read_by = [] else not !(r.word)

let told f =
  match f () with ys -> Ok ys | exception Invalid_argument m -> Error m

let made xs =
  {
    mem = { read_by = [] };
    word = ref false;
    handle = false;
    dims = [| 2 |];
    xs;
  }

(* A call [by] that reads [rs]: if it computed, each was usable and the
   result is [f ()]; if it raised, its message refuses one of them. Where it
   [consumes], a handle it read is read by it from then on. *)
let reading ?(consumes = true) by rs f out =
  cover "a later use refused"
    (match out with Ok (Error _) -> true | Ok (Ok _) | Error _ -> false);
  (match out with
  | Ok (Ok ys) ->
      if List.exists (fun r -> (not r.handle) && !(r.word)) rs then
        fail (by ^ " read a donated value");
      equal (array float_exact) (f ()) ys
  | Ok (Error m) ->
      if not (List.exists (fun r -> refuses by r m) rs) then
        fail (by ^ " refused: " ^ m)
  | Error exn -> raise exn);
  if consumes then
    List.iter
      (fun r -> if r.handle then r.mem.read_by <- by :: r.mem.read_by)
      rs

(* [f ()], a value [by] makes of [r], which a precondition holds usable. *)
let making by r f = if sure r then f () else invalid_arg (by ^ ": unsure")

let donate_r r =
  making "Nx.donate" r (fun () ->
      if r.handle then r
      else begin
        r.word := true;
        { r with word = ref false; handle = true }
      end)

let reshape_r r =
  let dims = if Array.length r.dims = 1 then [| 1; 2 |] else [| 2 |] in
  making "Nx.reshape" r (fun () ->
      if r.handle then { r with dims } else { r with word = ref false; dims })

let reshape_s x =
  Nx.reshape (if Nx.ndim x = 1 then [| 1; 2 |] else [| 2 |]) x

(* A value surely usable, or a donated value of its own, whose refusal is
   sure too. *)
let known r = sure r || not r.handle

let neg_r r = reading "Nx.neg" [ r ] (fun () -> Array.map Float.neg r.xs)
let neg_s x = told (fun () -> elements (Nx.neg x))
let add_r a b =
  reading "Nx.add" [ a; b ] (fun () -> Array.map2 ( +. ) a.xs b.xs)

let call_r a b =
  reading "test.call" [ a; b ] (fun () -> Array.map2 ( -. ) a.xs b.xs)
let add_s x y = told (fun () -> elements (Nx.add x y))
let call_s x y = told (fun () -> difference x y)

(* A read and a split consume nothing. *)
let read_r r = reading ~consumes:false "Nx.to_array" [ r ] (fun () -> r.xs)
let read_s x = told (fun () -> Nx.to_array x)
let split_r r = reading ~consumes:false "Nx.split" [ r ] (fun () -> r.xs)

let split_s x =
  told (fun () ->
      Array.concat (List.map elements (Nx.split ~axis:(-1) 2 x)))

(* [Nx.Prim.dead x], then a read of [x]. A value of its own is dead once
   donated, and a handle at most once a call that read it took or freed its
   memory, naming that call. The read refuses [x], saying it was what [dead]
   says, exactly when [dead] is [Some]. *)
let ended r dead =
  match (r.handle, dead) with
  | false, _ ->
      equal ~msg:"a value of its own" (option string)
        (if !(r.word) then Some "donated" else None)
        dead
  | true, None -> ()
  | true, Some why ->
      let named f = why = "donated to " ^ f in
      if not (List.exists named r.mem.read_by) then
        fail ("a handle no call read was " ^ why)

let dead_r r = function
  | Error e -> raise e
  | Ok (dead, read) -> (
      ended r dead;
      match (dead, read) with
      | None, Ok ys ->
          equal ~msg:"a live value reads" (array float_exact) r.xs ys
      | Some why, Error m ->
          equal ~msg:"the read's refusal" string
            (Printf.sprintf "Nx.to_array: float32 [%s] was %s" (dims_text r) why)
            m
      | None, Error m -> fail ("a live value was refused: " ^ m)
      | Some why, Ok _ -> fail ("a value that was " ^ why ^ " was read"))

let dead_s x = (Nx.Prim.dead x, told (fun () -> Nx.to_array x))
let dead_read = Windtrap.pair (option string) taken

let lives =
  [
    command "make" (pair @-> makes held) made fresh;
    command "dead" (held ^-> judges dead_read) dead_r dead_s;
    command "donate" ~pre:known (held ^-> makes held) donate_r Nx.donate;
    command "reshape" ~pre:known (held ^-> makes held) reshape_r reshape_s;
    command "neg" (held ^-> judges taken) neg_r neg_s;
    command "add" (held ^-> held ^-> judges taken) add_r add_s;
    command "call" (held ^-> held ^-> judges taken) call_r call_s;
    command "read" (held ^-> judges taken) read_r read_s;
    command "split" (held ^-> judges taken) split_r split_s;
  ]

(* Naming: a function of one operation consumes a donated operand for the
   user, so the handle the user holds dies naming the function the user
   called, whatever functions that one computes through. *)
let test_dies_at_the_call () =
  let square () = fresh_at [| 2; 2 |] [| 2.; 0.; 0.; 2. |] in
  let dies name f =
    let d = Nx.donate (square ()) in
    ignore (f d);
    raises ~msg:(name ^ "'s handle")
      (Invalid_argument (dead_in "Nx.copy" d name))
      (fun () -> Nx.copy d)
  in
  dies "Nx.trace" (fun d -> Nx.trace d);
  dies "Nx.qr" (fun d -> fst (Nx.qr d));
  dies "Nx.matmul" (fun d -> Nx.matmul d (square ()))

(* A call that keeps none of its operand still raises for a dead one: an
   fft cut to no point, patches of an empty axis padded. *)
let test_none_kept () =
  let dead x =
    ignore (Nx.copy (Nx.donate x));
    x
  in
  let parts = [| 1.; 2.; 3.; 4. |] in
  let z = dead (Nx.complex Nx.complex64 ~re:(fresh parts) ~im:(fresh parts)) in
  invalid ~sub:(donated_in "Nx.fft" z) (fun () -> Nx.fft ~s:[ 0 ] z);
  let x = dead (fresh_at [| 1; 0 |] [||]) in
  invalid ~sub:(donated_in "Nx.extract_patches" x) (fun () ->
      Nx.extract_patches ~padding:[| (1, 1) |] ~kernel_size:[| 1 |] x)

(* Where a call's operands reach different operations, a donor beside its
   own handle raises naming the call. *)
let test_beside_elsewhere () =
  let c = fresh [| 1.; 2. |] in
  raises ~msg:"one operation"
    (Invalid_argument (donated_in "Nx.add" c))
    (fun () -> Nx.add (Nx.donate c) c);
  let p = Nx.cast Nx.int64 (fresh [| 0.; 1.; 2. |]) in
  let len = Nx.cast Nx.int64 (fresh [| 3.; 3.; 3. |]) in
  let h = Nx.donate p in
  let pair = { Nx.q = h; k = p; len; tq = 2 } in
  raises ~msg:"operations of one call"
    (Invalid_argument (donated_in "Nx.causal" p))
    (fun () -> Nx.causal pair)

(* Every public function that reads a value, called by one table of cases, but
   for [print], which writes [pp]'s text. A case makes fresh operands, passes
   its operand [i] as [d i x], and prints the results. Two promises run over the
   table: on a dead operand the function raises naming itself, the one the user
   called, whatever it computes through; a donated operand gives the undonated
   result, its donor is dead whatever the call does with the handle, and the
   handle reads its elements as they were or raises naming the call. Received by
   an interpretation, the same. *)

(* What a function does with a dead operand: raise naming itself, or print
   [death]. *)
type dead = Raises | Prints of string

type case = {
  fn : string;  (* The function, as the user writes it. *)
  by : string;  (* The name its refusals give. *)
  dt : string;
  operands : int;
  dead : dead;
  run :
    ('v 's. int -> ('v, 's, Nx.host) Nx.t -> ('v, 's, Nx.host) Nx.t) -> string;
}

let product s = Array.fold_left ( * ) 1 s

(* A host value of shape [s] in memory of its own, its elements spread over both
   signs. *)
let data (type v s) (dt : (v, s) Nx.dtype) s : (v, s, Nx.host) Nx.t =
  let n = product s in
  let x =
    Nx.cast dt
      (Nx.create Nx.float64 s
         (Array.init n (fun i -> Float.of_int ((i * 7 mod 11) - 4) /. 2.)))
  in
  Nx.add x (Nx.zeros_like x)

(* As [data], of [int64] positions [xs] at shape [s], [[|n|]] by default. *)
let ints ?s xs =
  let s = Option.value s ~default:[| Array.length xs |] in
  let x = Nx.create Nx.int64 s (Array.map Int64.of_int xs) in
  Nx.add x (Nx.zeros_like x)

let int32s xs =
  let x =
    Nx.create Nx.int32 [| Array.length xs |] (Array.map Int32.of_int xs)
  in
  Nx.add x (Nx.zeros_like x)

let complex_data s = Nx.complex Nx.complex64 ~re:(data f32 s) ~im:(data f32 s)
let show x = Nx.to_string x
let shows l = String.concat "; " l
let showl l = shows (List.map show l)

(* A case of [Nx.fn], whose refusals name [Nx.by], [Nx.fn] by default. *)
let c ?by ?(dead = Raises) fn operands run dt =
  let by = "Nx." ^ Option.value by ~default:fn in
  { fn = "Nx." ^ fn; by; dt; operands; dead; run }

(* The cases of a group, at the dtype named [dt]. *)
let table dt cases = List.map (fun case -> case dt) cases

(* The functions of every dtype. *)
let any_dtype (type v s) (dt : (v, s) Nx.dtype) =
  let x s = data dt s and one = D.one dt in
  let nonzero s =
    let a = x s in
    Nx.add_s (Nx.mul a a) one
  in
  let ij_jk = Nx.Pattern.v "i j, j k -> i k | j" in
  let dead = Prints (D.name dt ^ " [2; 3], donated") in
  table (D.name dt)
    [
      c "copy" 1 (fun d -> show (Nx.copy (d 0 (x [| 2; 3 |]))));
      c "map_item" 1 (fun d -> show (Nx.map_item Fun.id (d 0 (x [| 2; 3 |]))));
      c "to_array" 1 (fun d ->
          show (Nx.create dt [| 6 |] (Nx.to_array (d 0 (x [| 2; 3 |])))));
      c "item" 1 (fun d ->
          show (Nx.scalar dt (Nx.item [ 1; 2 ] (d 0 (x [| 2; 3 |])))));
      c "sync" 1 (fun d ->
          Nx.sync (d 0 (x [| 3 |]));
          "synced");
      c "to_string" ~dead 1 (fun d -> Nx.to_string (d 0 (x [| 2; 3 |])));
      c "pp" ~dead 1 (fun d -> Format.asprintf "%a" Nx.pp (d 0 (x [| 2; 3 |])));
      c "place" 1 (fun d -> show (Nx.place Nx.Host.on (d 0 (x [| 2; 3 |]))));
      c "Repr.array" 1 (fun d ->
          let a = Nx.Repr.array ~by:"Nx.Repr.array" (d 0 (x [| 2; 3 |])) in
          show (Nx.Repr.of_array Nx.Host.v (Option.get a)));
      c "Repr.shards" 1 (fun d ->
          let s = Nx.Repr.shards ~by:"Nx.Repr.shards" (d 0 (x [| 2; 3 |])) in
          string_of_int (Iarray.length s));
      c "reshape" 1 (fun d -> show (Nx.reshape [| 3; 2 |] (d 0 (x [| 2; 3 |]))));
      c "broadcast_to" 1 (fun d ->
          show (Nx.broadcast_to [| 2; 2; 3 |] (d 0 (x [| 2; 3 |]))));
      c "broadcast_arrays" 2 (fun d ->
          showl (Nx.broadcast_arrays [ d 0 (x [| 2; 1 |]); d 1 (x [| 3 |]) ]));
      c "broadcast_arrays" 2 (fun d ->
          showl (Nx.broadcast_arrays [ d 0 (x [| 2; 3 |]); d 1 (x [| 3 |]) ]));
      c "squeeze" 1 (fun d -> show (Nx.squeeze (d 0 (x [| 2; 1; 3 |]))));
      c "unsqueeze" 1 (fun d ->
          show (Nx.unsqueeze ~axes:[ 0 ] (d 0 (x [| 3 |]))));
      c "flatten" 1 (fun d -> show (Nx.flatten (d 0 (x [| 2; 3 |]))));
      c "flatten" 1 (fun d -> show (Nx.flatten (d 0 (x [||]))));
      c "transpose" 1 (fun d -> show (Nx.transpose (d 0 (x [| 2; 3 |]))));
      c "moveaxis" 1 (fun d -> show (Nx.moveaxis 0 1 (d 0 (x [| 2; 3 |]))));
      c "swapaxes" 1 (fun d -> show (Nx.swapaxes 0 1 (d 0 (x [| 2; 3 |]))));
      c "flip" 1 (fun d -> show (Nx.flip (d 0 (x [| 2; 3 |]))));
      c "sliding_window" 1 (fun d ->
          show (Nx.sliding_window ~window:2 (d 0 (x [| 5 |]))));
      c "split" 1 (fun d -> showl (Nx.split ~axis:0 2 (d 0 (x [| 4; 2 |]))));
      c "split_at" 1 (fun d ->
          showl (Nx.split_at ~axis:0 [ 1; -1 ] (d 0 (x [| 4; 2 |]))));
      c "concatenate" 2 (fun d ->
          show
            (Nx.concatenate ~axis:0 [ d 0 (x [| 2; 3 |]); d 1 (x [| 1; 3 |]) ]));
      c "stack" 2 (fun d ->
          show (Nx.stack [ d 0 (x [| 3 |]); d 1 (x [| 3 |]) ]));
      c "pad" 1 (fun d ->
          show (Nx.pad [| (1, 0); (0, 1) |] one (d 0 (x [| 2; 3 |]))));
      c "roll" 1 (fun d -> show (Nx.roll 1 (d 0 (x [| 5 |]))));
      c "roll" 1 (fun d -> show (Nx.roll ~axis:1 2 (d 0 (x [| 2; 3 |]))));
      c "fftshift" 1 (fun d ->
          show (Nx.fftshift ~axes:[ 0; 1 ] (d 0 (x [| 2; 3 |]))));
      c "ifftshift" 1 (fun d ->
          show (Nx.ifftshift ~axes:[ 0; 1 ] (d 0 (x [| 2; 3 |]))));
      c "tile" 1 (fun d -> show (Nx.tile [| 2; 1 |] (d 0 (x [| 2; 3 |]))));
      c "tile" 1 (fun d -> show (Nx.tile [| 1; 1 |] (d 0 (x [| 2; 3 |]))));
      c "repeat" 1 (fun d -> show (Nx.repeat ~axis:0 2 (d 0 (x [| 2; 3 |]))));
      c "repeat" 1 (fun d -> show (Nx.repeat ~axis:0 1 (d 0 (x [| 2; 3 |]))));
      c "rearrange" 1 (fun d ->
          show (Nx.rearrange (Nx.Pattern.v "a b -> b a") (d 0 (x [| 2; 3 |]))));
      c "rearrange" 1 (fun d ->
          show (Nx.rearrange (Nx.Pattern.v "a b -> a b") (d 0 (x [| 2; 3 |]))));
      c "rearrange" 1 (fun d ->
          show
            (Nx.rearrange ~sizes:[ ("b", 3) ]
               (Nx.Pattern.v "a (b c) -> c a b")
               (d 0 (x [| 2; 6 |]))));
      c "slice" 1 (fun d ->
          show
            (Nx.slice [ Nx.R (0, 1); Nx.Rs (2, -4, -1) ] (d 0 (x [| 2; 3 |]))));
      c "slice" 1 (fun d ->
          show (Nx.slice [ Nx.L [ 1; 0 ] ] (d 0 (x [| 2; 3 |]))));
      c "slice" 1 (fun d ->
          show (Nx.slice [ Nx.A; Nx.A ] (d 0 (x [| 2; 3 |]))));
      c "slice" 2 (fun d ->
          show
            (Nx.slice
               [ Nx.A; Nx.T (d 0 (ints [| 2; 0 |])) ]
               (d 1 (x [| 2; 3 |]))));
      c "slice" 2 (fun d ->
          let start = d 0 (ints ~s:[||] [| 1 |]) in
          show (Nx.slice [ Nx.D (start, 2) ] (d 1 (x [| 4; 2 |]))));
      c "get" 1 (fun d -> show (Nx.get [ 1 ] (d 0 (x [| 2; 3 |]))));
      c "take" 2 (fun d ->
          show (Nx.take ~axis:1 (d 0 (ints [| 2; 0; 2 |])) (d 1 (x [| 2; 3 |]))));
      c "take_along_axis" 2 (fun d ->
          let ids = d 0 (ints ~s:[| 2; 1 |] [| 1; 0 |]) in
          show (Nx.take_along_axis ~axis:1 ids (d 1 (x [| 2; 3 |]))));
      c "set" 2 (fun d ->
          show (Nx.set [ Nx.I 0 ] (d 0 (x [| 3 |])) (d 1 (x [| 2; 3 |]))));
      c "set" 3 (fun d ->
          show
            (Nx.set
               [ Nx.T (d 0 (ints [| 1 |])) ]
               (d 1 (x [| 1; 3 |]))
               (d 2 (x [| 2; 3 |]))));
      c "scatter" 3 (fun d ->
          let ids = d 0 (ints ~s:[| 2; 2 |] [| 2; 0; 1; 1 |]) in
          show
            (Nx.scatter ~axis:1 ids (d 1 (x [| 2; 2 |])) (d 2 (x [| 2; 3 |]))));
      c "scatter" 3 (fun d ->
          let ids = d 0 (ints ~s:[| 2; 3 |] [| 1; 1; 0; 1; 0; 0 |]) in
          show
            (Nx.scatter ~combine:Add ~axis:0 ids
               (d 1 (x [| 2; 3 |]))
               (d 2 (x [| 2; 3 |]))));
      c "add" 2 (fun d -> show (Nx.add (d 0 (x [| 2; 3 |])) (d 1 (x [| 3 |]))));
      c "sub" 2 (fun d ->
          show (Nx.sub (d 0 (x [| 2; 3 |])) (d 1 (x [| 2; 3 |]))));
      c "mul" 2 (fun d ->
          show (Nx.mul (d 0 (x [| 2; 3 |])) (d 1 (x [| 2; 1 |]))));
      c "div" 2 (fun d ->
          show (Nx.div (d 0 (x [| 2; 3 |])) (d 1 (nonzero [| 2; 3 |]))));
      c "neg" 1 (fun d -> show (Nx.neg (d 0 (x [| 2; 3 |]))));
      c "square" 1 (fun d -> show (Nx.square (d 0 (x [| 2; 3 |]))));
      c "add_s" 1 (fun d -> show (Nx.add_s (d 0 (x [| 3 |])) one));
      c "sub_s" 1 (fun d -> show (Nx.sub_s (d 0 (x [| 3 |])) one));
      c "mul_s" 1 (fun d -> show (Nx.mul_s (d 0 (x [| 3 |])) one));
      c "div_s" 1 (fun d -> show (Nx.div_s (d 0 (x [| 3 |])) one));
      c "rsub_s" 1 (fun d -> show (Nx.rsub_s one (d 0 (x [| 3 |]))));
      c "rdiv_s" 1 (fun d -> show (Nx.rdiv_s one (d 0 (nonzero [| 3 |]))));
      c "equal" 2 (fun d -> show (Nx.equal (d 0 (x [| 4 |])) (d 1 (x [| 4 |]))));
      c "not_equal" 2 (fun d ->
          show (Nx.not_equal (d 0 (x [| 4 |])) (d 1 (Nx.flip (x [| 4 |])))));
      c "equal_s" 1 (fun d -> show (Nx.equal_s (d 0 (x [| 4 |])) one));
      c "not_equal_s" 1 (fun d -> show (Nx.not_equal_s (d 0 (x [| 4 |])) one));
      c "array_equal" 2 (fun d ->
          show (Nx.array_equal (d 0 (x [| 3 |])) (d 1 (x [| 3 |]))));
      c "where" 3 (fun d ->
          let cond = d 0 (Nx.not_equal_s (x [| 2; 3 |]) one) in
          show
            (Nx.where cond (d 1 (x [| 2; 3 |])) (d 2 (Nx.flip (x [| 2; 3 |])))));
      c "sum" 1 (fun d -> show (Nx.sum (d 0 (x [| 2; 3 |]))));
      c "sum" 1 (fun d ->
          show (Nx.sum ~axes:[ 1 ] ~keepdims:true (d 0 (x [| 2; 3 |]))));
      c "prod" 1 (fun d -> show (Nx.prod ~axes:[ 0 ] (d 0 (x [| 2; 3 |]))));
      c "mean" 1 (fun d -> show (Nx.mean (d 0 (x [| 2; 3 |]))));
      c "mean" 1 (fun d ->
          show (Nx.mean ~axes:[ 0 ] ~keepdims:true (d 0 (x [| 2; 3 |]))));
      c "cumsum" 1 (fun d -> show (Nx.cumsum (d 0 (x [| 2; 3 |]))));
      c "cumsum" 1 (fun d -> show (Nx.cumsum ~axis:1 (d 0 (x [| 2; 3 |]))));
      c "cumprod" 1 (fun d -> show (Nx.cumprod ~axis:0 (d 0 (x [| 2; 3 |]))));
      c "cast" 1 (fun d -> show (Nx.cast Nx.complex128 (d 0 (x [| 3 |]))));
      c "cast" 1 (fun d -> show (Nx.cast dt (d 0 (x [| 3 |]))));
      c "bitcast" 1 (fun d -> show (Nx.bitcast Nx.uint8 (d 0 (x [| 2 |]))));
      c "bitcast" 1 (fun d -> show (Nx.bitcast dt (d 0 (x [| 2 |]))));
      c "contract" 2 (fun d ->
          show (Nx.contract dt ij_jk (d 0 (x [| 2; 3 |])) (d 1 (x [| 3; 2 |]))));
      c "contract" 3 (fun d ->
          show
            (Nx.contract
               ~init:(d 2 (x [| 2; 2 |]))
               dt ij_jk
               (d 0 (x [| 2; 3 |]))
               (d 1 (x [| 3; 2 |]))));
      c "einsum" 2 (fun d ->
          show (Nx.einsum ij_jk [ d 0 (x [| 2; 3 |]); d 1 (x [| 3; 2 |]) ]));
      c "einsum" 1 (fun d ->
          show (Nx.einsum (Nx.Pattern.v "i j -> j i") [ d 0 (x [| 2; 3 |]) ]));
      c "einsum" 1 (fun d ->
          show (Nx.einsum (Nx.Pattern.v "i i -> i") [ d 0 (x [| 3; 3 |]) ]));
      c "einsum" 1 (fun d ->
          show
            (Nx.einsum (Nx.Pattern.v "i j -> i | j") [ d 0 (x [| 2; 3 |]) ]));
      c "einsum" 2 (fun d ->
          show
            (Nx.einsum
               (Nx.Pattern.v "i j, k -> i k | j")
               [ d 0 (x [| 2; 3 |]); d 1 (x [| 2 |]) ]));
      c "einsum" 3 (fun d ->
          show
            (Nx.einsum
               (Nx.Pattern.v "i j, j k, k l -> l i | j k")
               [ d 0 (x [| 2; 3 |]); d 1 (x [| 3; 2 |]); d 2 (x [| 2; 2 |]) ]));
      c "matmul" 2 (fun d ->
          show (Nx.matmul (d 0 (x [| 2; 3 |])) (d 1 (x [| 3; 2 |]))));
      c "contract" 2 (fun d ->
          show
            (Nx.contract dt
               (Nx.Pattern.v "i j, j k -> k i | j")
               (d 0 (x [| 2; 3 |]))
               (d 1 (x [| 3; 2 |]))));
      c "dot" 2 (fun d -> show (Nx.dot (d 0 (x [| 3 |])) (d 1 (x [| 3 |]))));
      c "vdot" 2 (fun d -> show (Nx.vdot (d 0 (x [| 3 |])) (d 1 (x [| 3 |]))));
      c "cross" 2 (fun d ->
          show (Nx.cross (d 0 (x [| 2; 3 |])) (d 1 (x [| 3 |]))));
      c "matrix_transpose" 1 (fun d ->
          show (Nx.matrix_transpose (d 0 (x [| 2; 3 |]))));
      c "matrix_transpose" 1 (fun d ->
          show (Nx.matrix_transpose (d 0 (x [| 3 |]))));
      c "conjugate" 1 (fun d -> show (Nx.conjugate (d 0 (x [| 3 |]))));
      c "tril" 1 (fun d -> show (Nx.tril (d 0 (x [| 3; 3 |]))));
      c "triu" 1 (fun d -> show (Nx.triu ~k:1 (d 0 (x [| 3; 3 |]))));
      c "diagonal" 1 (fun d -> show (Nx.diagonal (d 0 (x [| 3; 3 |]))));
      c "trace" 1 (fun d -> show (Nx.trace (d 0 (x [| 3; 3 |]))));
      c "diag" 1 (fun d -> show (Nx.diag (d 0 (x [| 3 |]))));
      c "diag" 1 (fun d -> show (Nx.diag (d 0 (x [| 3; 3 |]))));
      c "tensordot" 2 (fun d ->
          show
            (Nx.tensordot ~axes:([ 1 ], [ 0 ])
               (d 0 (x [| 2; 3 |]))
               (d 1 (x [| 3; 2 |]))));
      c "tensordot" 2 (fun d ->
          show (Nx.tensordot (d 0 (x [| 2; 3 |])) (d 1 (x [| 2; 3 |]))));
      c "inner" 2 (fun d ->
          show (Nx.inner (d 0 (x [| 2; 3 |])) (d 1 (x [| 3 |]))));
      c "outer" 2 (fun d -> show (Nx.outer (d 0 (x [| 2 |])) (d 1 (x [| 3 |]))));
      c "vecdot" 2 (fun d ->
          show (Nx.vecdot (d 0 (x [| 2; 3 |])) (d 1 (x [| 3 |]))));
      c "kron" 2 (fun d ->
          show (Nx.kron (d 0 (x [| 2; 1 |])) (d 1 (x [| 3 |]))));
      c "multi_dot" 2 (fun d ->
          show (Nx.multi_dot [ d 0 (x [| 3 |]); d 1 (x [| 3; 2 |]) ]));
      c "multi_dot" 3 (fun d ->
          show
            (Nx.multi_dot
               [ d 0 (x [| 2; 3 |]); d 1 (x [| 3; 1 |]); d 2 (x [| 1; 2 |]) ]));
      c "matrix_power" 1 (fun d -> show (Nx.matrix_power (d 0 (x [| 2; 2 |])) 0));
      c "matrix_power" 1 (fun d ->
          show (Nx.matrix_power (d 0 (x [| 2; 2 |])) 1));
      c "matrix_power" 1 (fun d ->
          show (Nx.matrix_power (d 0 (x [| 2; 2 |])) 2));
      c "matrix_power" 1 (fun d ->
          show (Nx.matrix_power (d 0 (x [| 1; 2; 2 |])) 3));
      c "meshgrid" 2 (fun d ->
          showl (Nx.meshgrid ~indexing:`Xy [ d 0 (x [| 2 |]); d 1 (x [| 3 |]) ]));
      c "slice" 2 (fun d ->
          let mask = d 0 (Nx.not_equal_s (x [| 2; 3 |]) one) in
          show (Nx.slice [ Nx.M mask ] (d 1 (x [| 2; 3 |]))));
      c "set" 3 (fun d ->
          let mask = d 0 (Nx.not_equal_s (x [| 3 |]) one) in
          show (Nx.set [ Nx.A; Nx.M mask ] (d 1 (x [| 2; 1 |])) (d 2 (x [| 2; 3 |]))));
      c "extract" 2 (fun d ->
          show (Nx.extract (d 0 (x [| 2; 3 |])) (d 1 (x [| 6 |]))));
      c "extract" 2 (fun d ->
          show
            (Nx.extract ~size:4 ~fill:one
               (d 0 (x [| 2; 3 |]))
               (d 1 (x [| 6 |]))));
      c "nonzero" 1 (fun d -> showl (Nx.nonzero (d 0 (x [| 2; 3 |]))));
      c "argwhere" 1 (fun d -> show (Nx.argwhere (d 0 (x [| 2; 3 |]))));
      c "Infix.( *@ )" ~by:"matmul" 2 (fun d ->
          show Nx.Infix.(d 0 (x [| 2; 3 |]) *@ d 1 (x [| 3; 2 |])));
      c "Infix.( .%{} )" ~by:"get" 1 (fun d -> show Nx.Infix.((d 0 (x [| 2; 3 |])).%{[ 1 ]}));
      c "Infix.( .${} )" ~by:"slice" 1 (fun d ->
          show Nx.Infix.((d 0 (x [| 2; 3 |])).${Nx.[ A; R (0, 2) ]}));
    ]

(* The functions of floats. *)
let floats (type s) (dt : (float, s) Nx.dtype) =
  let x s = data dt s in
  let positive s = Nx.add_s (Nx.abs (x s)) 0.5 in
  (* In (0, 1). *)
  let unit s = Nx.div_s (positive s) 4. in
  let huge s = Nx.mul_s (x s) 1e200 in
  let ids () = ints [| 0; 1; 0; 1 |] in
  table (D.name dt)
    [
      c "vector_norm" 1 (fun d -> show (Nx.vector_norm dt (d 0 (x [| 4 |]))));
      c "vector_norm" 1 (fun d ->
          show (Nx.vector_norm dt ~ord:3. (d 0 (x [| 4 |]))));
      c "vector_norm" 1 (fun d ->
          show (Nx.vector_norm Nx.float64 (d 0 (x [| 4 |]))));
      c "matrix_norm" 1 (fun d -> show (Nx.matrix_norm dt (d 0 (x [| 2; 2 |]))));
      c "matrix_norm" 1 (fun d ->
          show (Nx.matrix_norm dt ~ord:`One (d 0 (x [| 2; 2 |]))));
      c "matrix_norm" 1 (fun d ->
          show (Nx.matrix_norm dt ~ord:`Two (d 0 (x [| 2; 2 |]))));
      c "matrix_norm" 1 (fun d ->
          show (Nx.matrix_norm Nx.float16 ~ord:`Nuc (d 0 (x [| 2; 2 |]))));
      c "cond" 1 (fun d -> show (Nx.cond dt (d 0 (positive [| 2; 2 |]))));
      c "cond" 1 (fun d ->
          show (Nx.cond Nx.float64 ~p:`Inf (d 0 (positive [| 2; 2 |]))));
      c "cond" 1 (fun d ->
          show (Nx.cond Nx.float64 ~p:`One (d 0 (positive [| 2; 2 |]))));
      c "mod_" 2 (fun d ->
          show (Nx.mod_ (d 0 (x [| 4 |])) (d 1 (positive [| 4 |]))));
      c "pow" 2 (fun d ->
          show (Nx.pow (d 0 (positive [| 4 |])) (d 1 (x [| 4 |]))));
      c "fma" 3 (fun d ->
          show (Nx.fma (d 0 (x [| 4 |])) (d 1 (x [| 4 |])) (d 2 (x [| 4 |]))));
      c "lerp" 3 (fun d ->
          show
            (Nx.lerp (d 0 (x [| 4 |])) (d 1 (x [| 4 |])) (d 2 (unit [| 4 |]))));
      c "maximum" 2 (fun d ->
          show (Nx.maximum (d 0 (x [| 4 |])) (d 1 (Nx.flip (x [| 4 |])))));
      c "minimum" 2 (fun d ->
          show (Nx.minimum (d 0 (x [| 4 |])) (d 1 (Nx.flip (x [| 4 |])))));
      c "recip" 1 (fun d -> show (Nx.recip (d 0 (positive [| 4 |]))));
      c "abs" 1 (fun d -> show (Nx.abs (d 0 (x [| 4 |]))));
      c "sign" 1 (fun d -> show (Nx.sign (d 0 (x [| 4 |]))));
      c "pow_s" 1 (fun d -> show (Nx.pow_s (d 0 (positive [| 4 |])) 1.5));
      c "mod_s" 1 (fun d -> show (Nx.mod_s (d 0 (x [| 4 |])) 1.5));
      c "maximum_s" 1 (fun d -> show (Nx.maximum_s (d 0 (x [| 4 |])) 0.));
      c "minimum_s" 1 (fun d -> show (Nx.minimum_s (d 0 (x [| 4 |])) 0.));
      c "rpow_s" 1 (fun d -> show (Nx.rpow_s 2. (d 0 (x [| 4 |]))));
      c "less_s" 1 (fun d -> show (Nx.less_s (d 0 (x [| 4 |])) 0.));
      c "less_equal_s" 1 (fun d -> show (Nx.less_equal_s (d 0 (x [| 4 |])) 0.));
      c "greater_s" 1 (fun d -> show (Nx.greater_s (d 0 (x [| 4 |])) 0.));
      c "greater_equal_s" 1 (fun d ->
          show (Nx.greater_equal_s (d 0 (x [| 4 |])) 0.));
      c "less" 2 (fun d ->
          show (Nx.less (d 0 (x [| 4 |])) (d 1 (Nx.flip (x [| 4 |])))));
      c "less_equal" 2 (fun d ->
          show (Nx.less_equal (d 0 (x [| 4 |])) (d 1 (Nx.flip (x [| 4 |])))));
      c "greater" 2 (fun d ->
          show (Nx.greater (d 0 (x [| 4 |])) (d 1 (Nx.flip (x [| 4 |])))));
      c "greater_equal" 2 (fun d ->
          show (Nx.greater_equal (d 0 (x [| 4 |])) (d 1 (Nx.flip (x [| 4 |])))));
      c "sqrt" 1 (fun d -> show (Nx.sqrt (d 0 (positive [| 4 |]))));
      c "rsqrt" 1 (fun d -> show (Nx.rsqrt (d 0 (positive [| 4 |]))));
      c "hypot" 2 (fun d ->
          show (Nx.hypot (d 0 (x [| 4 |])) (d 1 (positive [| 4 |]))));
      c "exp" 1 (fun d -> show (Nx.exp (d 0 (x [| 4 |]))));
      c "exp2" 1 (fun d -> show (Nx.exp2 (d 0 (x [| 4 |]))));
      c "expm1" 1 (fun d -> show (Nx.expm1 (d 0 (x [| 4 |]))));
      c "log" 1 (fun d -> show (Nx.log (d 0 (positive [| 4 |]))));
      c "log2" 1 (fun d -> show (Nx.log2 (d 0 (positive [| 4 |]))));
      c "log10" 1 (fun d -> show (Nx.log10 (d 0 (positive [| 4 |]))));
      c "log1p" 1 (fun d -> show (Nx.log1p (d 0 (positive [| 4 |]))));
      c "sin" 1 (fun d -> show (Nx.sin (d 0 (x [| 4 |]))));
      c "sinc" 1 (fun d -> show (Nx.sinc (d 0 (x [| 4 |]))));
      c "cos" 1 (fun d -> show (Nx.cos (d 0 (x [| 4 |]))));
      c "tan" 1 (fun d -> show (Nx.tan (d 0 (x [| 4 |]))));
      c "asin" 1 (fun d -> show (Nx.asin (d 0 (unit [| 4 |]))));
      c "acos" 1 (fun d -> show (Nx.acos (d 0 (unit [| 4 |]))));
      c "atan" 1 (fun d -> show (Nx.atan (d 0 (x [| 4 |]))));
      c "atan2" 2 (fun d ->
          show (Nx.atan2 (d 0 (x [| 4 |])) (d 1 (positive [| 4 |]))));
      c "sinh" 1 (fun d -> show (Nx.sinh (d 0 (x [| 4 |]))));
      c "cosh" 1 (fun d -> show (Nx.cosh (d 0 (x [| 4 |]))));
      c "tanh" 1 (fun d -> show (Nx.tanh (d 0 (x [| 4 |]))));
      c "asinh" 1 (fun d -> show (Nx.asinh (d 0 (x [| 4 |]))));
      c "acosh" 1 (fun d ->
          show (Nx.acosh (d 0 (Nx.add_s (positive [| 4 |]) 1.))));
      c "atanh" 1 (fun d -> show (Nx.atanh (d 0 (unit [| 4 |]))));
      c "erf" 1 (fun d -> show (Nx.erf (d 0 (x [| 4 |]))));
      c "erfc" 1 (fun d -> show (Nx.erfc (d 0 (x [| 4 |]))));
      c "erfinv" 1 (fun d -> show (Nx.erfinv (d 0 (unit [| 4 |]))));
      c "ndtr" 1 (fun d -> show (Nx.ndtr (d 0 (x [| 4 |]))));
      c "log_ndtr" 1 (fun d -> show (Nx.log_ndtr (d 0 (x [| 4 |]))));
      c "ndtri" 1 (fun d -> show (Nx.ndtri (d 0 (unit [| 4 |]))));
      c "logit_ndtr" 1 (fun d -> show (Nx.logit_ndtr (d 0 (x [| 4 |]))));
      c "logit_ndtri" 1 (fun d -> show (Nx.logit_ndtri (d 0 (x [| 4 |]))));
      c "lgamma" 1 (fun d -> show (Nx.lgamma (d 0 (positive [| 4 |]))));
      c "digamma" 1 (fun d -> show (Nx.digamma (d 0 (positive [| 4 |]))));
      c "lbeta" 2 (fun d ->
          show (Nx.lbeta (d 0 (positive [| 4 |])) (d 1 (positive [| 4 |]))));
      c "gammainc" 2 (fun d ->
          show (Nx.gammainc (d 0 (positive [| 4 |])) (d 1 (positive [| 4 |]))));
      c "gammaincc" 2 (fun d ->
          show (Nx.gammaincc (d 0 (positive [| 4 |])) (d 1 (positive [| 4 |]))));
      c "log_gammainc" 2 (fun d ->
          show
            (Nx.log_gammainc (d 0 (positive [| 4 |])) (d 1 (positive [| 4 |]))));
      c "log_gammaincc" 2 (fun d ->
          show
            (Nx.log_gammaincc (d 0 (positive [| 4 |])) (d 1 (positive [| 4 |]))));
      c "gammaincinv" 2 (fun d ->
          show (Nx.gammaincinv (d 0 (positive [| 4 |])) (d 1 (unit [| 4 |]))));
      c "logit_gammainc" 2 (fun d ->
          show
            (Nx.logit_gammainc
               (d 0 (positive [| 4 |]))
               (d 1 (positive [| 4 |]))));
      c "logit_gammaincinv" 2 (fun d ->
          show (Nx.logit_gammaincinv (d 0 (positive [| 4 |])) (d 1 (x [| 4 |]))));
      c "gammainccinv" 2 (fun d ->
          show (Nx.gammainccinv (d 0 (positive [| 4 |])) (d 1 (unit [| 4 |]))));
      c "betainc" 3 (fun d ->
          show
            (Nx.betainc
               (d 0 (positive [| 4 |]))
               (d 1 (positive [| 4 |]))
               (d 2 (unit [| 4 |]))));
      c "betaincc" 3 (fun d ->
          show
            (Nx.betaincc
               (d 0 (positive [| 4 |]))
               (d 1 (positive [| 4 |]))
               (d 2 (unit [| 4 |]))));
      c "log_betainc" 3 (fun d ->
          show
            (Nx.log_betainc
               (d 0 (positive [| 4 |]))
               (d 1 (positive [| 4 |]))
               (d 2 (unit [| 4 |]))));
      c "log_betaincc" 3 (fun d ->
          show
            (Nx.log_betaincc
               (d 0 (positive [| 4 |]))
               (d 1 (positive [| 4 |]))
               (d 2 (unit [| 4 |]))));
      c "betaincinv" 3 (fun d ->
          show
            (Nx.betaincinv
               (d 0 (positive [| 4 |]))
               (d 1 (positive [| 4 |]))
               (d 2 (unit [| 4 |]))));
      c "logit_betainc" 3 (fun d ->
          show
            (Nx.logit_betainc
               (d 0 (positive [| 4 |]))
               (d 1 (positive [| 4 |]))
               (d 2 (x [| 4 |]))));
      c "logit_betaincinv" 3 (fun d ->
          show
            (Nx.logit_betaincinv
               (d 0 (positive [| 4 |]))
               (d 1 (positive [| 4 |]))
               (d 2 (x [| 4 |]))));
      c "betainccinv" 3 (fun d ->
          show
            (Nx.betainccinv
               (d 0 (positive [| 4 |]))
               (d 1 (positive [| 4 |]))
               (d 2 (unit [| 4 |]))));
      c "i0e" 1 (fun d -> show (Nx.i0e (d 0 (x [| 4 |]))));
      c "i1e" 1 (fun d -> show (Nx.i1e (d 0 (x [| 4 |]))));
      c "floor" 1 (fun d -> show (Nx.floor (d 0 (x [| 4 |]))));
      c "ceil" 1 (fun d -> show (Nx.ceil (d 0 (x [| 4 |]))));
      c "round" 1 (fun d -> show (Nx.round (d 0 (x [| 4 |]))));
      c "roundeven" 1 (fun d -> show (Nx.roundeven (d 0 (x [| 4 |]))));
      c "trunc" 1 (fun d -> show (Nx.trunc (d 0 (x [| 4 |]))));
      c "logical_and" 2 (fun d ->
          show (Nx.logical_and (d 0 (x [| 4 |])) (d 1 (Nx.flip (x [| 4 |])))));
      c "logical_or" 2 (fun d ->
          show (Nx.logical_or (d 0 (x [| 4 |])) (d 1 (Nx.flip (x [| 4 |])))));
      c "logical_xor" 2 (fun d ->
          show (Nx.logical_xor (d 0 (x [| 4 |])) (d 1 (Nx.flip (x [| 4 |])))));
      c "logical_not" 1 (fun d -> show (Nx.logical_not (d 0 (x [| 4 |]))));
      c "isnan" 1 (fun d -> show (Nx.isnan (d 0 (Nx.log (x [| 4 |])))));
      c "isinf" 1 (fun d -> show (Nx.isinf (d 0 (Nx.log (x [| 4 |])))));
      c "isfinite" 1 (fun d -> show (Nx.isfinite (d 0 (Nx.log (x [| 4 |])))));
      c "nan_to_num" 1 (fun d ->
          show (Nx.nan_to_num (d 0 (Nx.log (x [| 4 |])))));
      c "clamp" 1 (fun d -> show (Nx.clamp (d 0 (x [| 4 |]))));
      c "clamp" 1 (fun d -> show (Nx.clamp ~min:0. (d 0 (x [| 4 |]))));
      c "clamp" 1 (fun d ->
          show (Nx.clamp ~min:(-1.) ~max:1. (d 0 (x [| 4 |]))));
      c "max" 1 (fun d -> show (Nx.max (d 0 (x [| 2; 3 |]))));
      c "min" 1 (fun d -> show (Nx.min ~axes:[ 1 ] (d 0 (x [| 2; 3 |]))));
      c "all" 1 (fun d -> show (Nx.all (d 0 (x [| 2; 3 |]))));
      c "any" 1 (fun d -> show (Nx.any ~axes:[ 0 ] (d 0 (x [| 2; 3 |]))));
      c "any" 1 (fun d ->
          show (Nx.any ~axes:[ 0 ] ~keepdims:true (d 0 (x [| 2; 3 |]))));
      c "argmax" 1 (fun d -> show (Nx.argmax (d 0 (x [| 2; 3 |]))));
      c "argmax" 1 (fun d -> show (Nx.argmax ~axis:0 (d 0 (x [| 2; 3 |]))));
      c "argmin" 1 (fun d -> show (Nx.argmin ~axis:1 (d 0 (x [| 2; 3 |]))));
      c "argmin" 1 (fun d ->
          show (Nx.argmin ~axis:1 ~keepdims:true (d 0 (x [| 2; 3 |]))));
      c "argmin" 1 (fun d ->
          show (Nx.argmin ~keepdims:true (d 0 (x [| 2; 3 |]))));
      c "var" 1 (fun d -> show (Nx.var (d 0 (x [| 2; 3 |]))));
      c "std" 1 (fun d -> show (Nx.std ~ddof:1 (d 0 (x [| 5 |]))));
      (* Lanes that a second pass scales: of huge elements, and of equal
         ones. *)
      c "var" 1 (fun d -> show (Nx.var (d 0 (huge [| 5 |]))));
      c "std" 1 (fun d -> show (Nx.std (d 0 (huge [| 5 |]))));
      c "std" 1 (fun d ->
          show (Nx.std (d 0 (Nx.add_s (Nx.zeros dt [| 4 |]) 1.5))));
      c "logsumexp" 1 (fun d -> show (Nx.logsumexp (d 0 (x [| 2; 3 |]))));
      c "logsumexp" 1 (fun d ->
          show (Nx.logsumexp ~axes:[ 1 ] ~keepdims:true (d 0 (x [| 2; 3 |]))));
      c "logmeanexp" 1 (fun d ->
          show (Nx.logmeanexp ~axes:[ 1 ] (d 0 (x [| 2; 3 |]))));
      c "logmeanexp" 1 (fun d ->
          show (Nx.logmeanexp ~keepdims:true (d 0 (x [| 2; 3 |]))));
      c "cummax" 1 (fun d -> show (Nx.cummax ~axis:0 (d 0 (x [| 2; 3 |]))));
      c "cummin" 1 (fun d -> show (Nx.cummin (d 0 (x [| 2; 3 |]))));
      c "logcumsumexp" 1 (fun d ->
          show (Nx.logcumsumexp ~axis:1 (d 0 (x [| 2; 3 |]))));
      c "ewma" 1 (fun d -> show (Nx.ewma ~alpha:0.5 (d 0 (x [| 2; 3 |]))));
      c "ewma" 1 (fun d ->
          show (Nx.ewma ~axis:0 ~alpha:0.5 (d 0 (x [| 2; 3 |]))));
      c "sigmoid" 1 (fun d -> show (Nx.sigmoid (d 0 (x [| 4 |]))));
      c "softplus" 1 (fun d -> show (Nx.softplus (d 0 (x [| 4 |]))));
      c "softmax" 1 (fun d -> show (Nx.softmax (d 0 (x [| 2; 3 |]))));
      c "log_softmax" 1 (fun d ->
          show (Nx.log_softmax ~axes:[ 0 ] (d 0 (x [| 2; 3 |]))));
      c "conv" 2 (fun d ->
          show (Nx.conv (d 0 (x [| 1; 4; 1 |])) (d 1 (x [| 1; 2; 1 |]))));
      c "conv" 2 (fun d ->
          show (Nx.conv (d 0 (x [| 1; 4; 1 |])) (d 1 (x [| 1; 0; 1 |]))));
      c "conv_transpose" 2 (fun d ->
          show
            (Nx.conv_transpose (d 0 (x [| 1; 4; 1 |])) (d 1 (x [| 1; 2; 1 |]))));
      c "correlate" 2 (fun d ->
          show (Nx.correlate (d 0 (x [| 4 |])) (d 1 (x [| 2 |]))));
      c "conv" 2 (fun d ->
          show
            (Nx.conv
               ~padding:[| (1, 1) |]
               (d 0 (x [| 1; 4; 2 |]))
               (d 1 (x [| 3; 2; 2 |]))));
      c "conv_transpose" 2 (fun d ->
          show
            (Nx.conv_transpose ~stride:[| 2 |]
               (d 0 (x [| 1; 3; 2 |]))
               (d 1 (x [| 2; 2; 2 |]))));
      c "rms_norm" 1 (fun d -> show (Nx.rms_norm (d 0 (x [| 2; 3 |]))));
      c "standardize" 3 (fun d ->
          show
            (Nx.standardize
               ~scale:(d 1 (x [| 3 |]))
               ~shift:(d 2 (x [| 3 |]))
               (d 0 (x [| 2; 3 |]))));
      c "extend" 1 (fun d ->
          show (Nx.extend `Replicate (1, 2) (d 0 (x [| 2; 3 |]))));
      c "extend" 1 (fun d ->
          show (Nx.extend `Symmetric_whole (4, 5) (d 0 (x [| 2; 3 |]))));
      c "extend" 1 (fun d ->
          show (Nx.extend `Periodic (4, 0) (d 0 (x [| 2; 3 |]))));
      c "extend" 1 (fun d ->
          show (Nx.extend `Antisymmetric_whole (1, 2) (d 0 (x [| 2; 3 |]))));
      c "inverse_cdf" 2 (fun d ->
          show (Nx.inverse_cdf (d 0 (positive [| 4 |])) (d 1 (unit [| 3 |]))));
      c "correlate" 2 (fun d ->
          show (Nx.correlate ~padding:`Full (d 0 (x [| 4 |])) (d 1 (x [| 2 |]))));
      c "extract_patches" 1 (fun d ->
          show (Nx.extract_patches ~kernel_size:[| 2 |] (d 0 (x [| 2; 4 |]))));
      c "combine_patches" 1 (fun d ->
          show
            (Nx.combine_patches ~output_size:[| 4 |] ~kernel_size:[| 2 |]
               (d 0 (x [| 2; 3 |]))));
      c "sort" 1 (fun d ->
          let v, i = Nx.sort (d 0 (x [| 2; 3 |])) in
          shows [ show v; show i ]);
      c "sort" 1 (fun d ->
          let v, i = Nx.sort ~descending:true ~axis:0 (d 0 (x [| 2; 3 |])) in
          shows [ show v; show i ]);
      c "argsort" 1 (fun d -> show (Nx.argsort (d 0 (x [| 5 |]))));
      c "top_k" 1 (fun d ->
          let v, i = Nx.top_k ~k:2 (d 0 (x [| 2; 3 |])) in
          shows [ show v; show i ]);
      c "order_key" 1 (fun d -> show (Nx.order_key Nx.uint64 (d 0 (x [| 4 |]))));
      c "lexsort" 1 (fun d -> show (Nx.lexsort (d 0 (x [| 5; 2 |]))));
      c "searchsorted" 2 (fun d ->
          let s = d 0 (Nx.cumsum (Nx.abs (x [| 4 |]))) in
          show (Nx.searchsorted ~side:`Left s (d 1 (x [| 3 |]))));
      c "searchsorted" 2 (fun d ->
          let s = d 0 (Nx.cumsum (Nx.abs (x [| 4 |]))) in
          show (Nx.searchsorted ~side:`Right s (d 1 (x [| 3 |]))));
      c "searchsorted_along_axis" 2 (fun d ->
          let s = d 0 (Nx.cumsum ~axis:1 (Nx.abs (x [| 2; 4 |]))) in
          show
            (Nx.searchsorted_along_axis ~axis:1 ~side:`Left s
               (d 1 (x [| 2; 3 |]))));
      c "searchsorted_along_axis" 2 (fun d ->
          let s = d 0 (Nx.cumsum ~axis:1 (Nx.abs (x [| 2; 4 |]))) in
          show
            (Nx.searchsorted_along_axis ~axis:(-1) ~side:`Right s
               (d 1 (x [| 1; 3 |]))));
      c "unique" 1 (fun d ->
          let g = Nx.unique (d 0 (x [| 6 |])) in
          showl [ g.ids; g.first; g.counts; g.count ]);
      c "unique" 1 (fun d ->
          let g = Nx.unique (d 0 (x [| 4; 2 |])) in
          showl [ g.ids; g.counts ]);
      c "quantile" 1 (fun d ->
          show (Nx.quantile [| 0.25; 0.5 |] (d 0 (x [| 5 |]))));
      c "histogram" 2 (fun d ->
          let edges = d 0 (Nx.add (x [| 3 |]) (Nx.arange_f dt 0. 3. 1.)) in
          show (Nx.histogram [ (edges, d 1 (x [| 6 |])) ]));
      c "weighted_histogram" 3 (fun d ->
          let edges = d 0 (Nx.add (x [| 3 |]) (Nx.arange_f dt 0. 3. 1.)) in
          show
            (Nx.weighted_histogram
               ~weights:(d 2 (x [| 6 |]))
               [ (edges, d 1 (x [| 6 |])) ]));
      c "rfft" 1 (fun d -> show (Nx.rfft Nx.complex64 (d 0 (x [| 2; 4 |]))));
      c "ihfft" 1 (fun d -> show (Nx.ihfft Nx.complex64 (d 0 (x [| 2; 4 |]))));
      c "rfft" 1 (fun d ->
          show (Nx.rfft Nx.complex64 ~norm:Forward (d 0 (x [| 4 |]))));
      c "dct" 1 (fun d -> show (Nx.dct (d 0 (x [| 2; 4 |]))));
      c "dct" 1 (fun d -> show (Nx.dct ~type_:Type_1 (d 0 (x [| 2; 4 |]))));
      c "idct" 1 (fun d -> show (Nx.idct ~norm:Ortho (d 0 (x [| 4 |]))));
      c "dst" 1 (fun d -> show (Nx.dst ~type_:Type_1 (d 0 (x [| 4 |]))));
      c "idst" 1 (fun d -> show (Nx.idst (d 0 (x [| 4 |]))));
      c "idst" 1 (fun d -> show (Nx.idst ~type_:Type_4 (d 0 (x [| 4 |]))));
      c "stft" 1 (fun d ->
          show (Nx.stft Nx.complex64 ~window:2 (d 0 (x [| 4 |]))));
      c "stft" 2 (fun d ->
          show
            (Nx.stft Nx.complex64 ~window:4 ~step:2
               ~win:(d 1 (x [| 4 |]))
               (d 0 (x [| 8 |]))));
      c "reduce_segments" 2 (fun d ->
          show
            (Nx.reduce_segments Add ~segments:2
               (d 0 (ids ()))
               (d 1 (x [| 4; 2 |]))));
      c "reduce_segments" 2 (fun d ->
          show
            (Nx.reduce_segments Max ~segments:2
               (d 0 (ids ()))
               (d 1 (x [| 4 |]))));
      c "reduce_ranges" 3 (fun d ->
          let lo = d 0 (ids ()) and hi = d 1 (Nx.add_s (ids ()) 2L) in
          show (Nx.reduce_ranges Add ~lo ~hi (d 2 (x [| 5; 2 |]))));
      c "reduce_ranges" 3 (fun d ->
          let lo = d 0 (ids ()) and hi = d 1 (Nx.add_s (ids ()) 3L) in
          show (Nx.reduce_ranges Max ~lo ~hi (d 2 (x [| 5 |]))));
      c "moments_ranges" 3 (fun d ->
          let lo = d 0 (ids ()) and hi = d 1 (Nx.add_s (ids ()) 2L) in
          let m, v = Nx.moments_ranges ~lo ~hi (d 2 (x [| 5; 2 |])) in
          show (Nx.concatenate ~axis:0 [ m; v ]));
      c "map_segments" 2 (fun d ->
          show
            (Nx.map_segments ~segments:2
               (d 0 (ids ()))
               (fun _ r -> Nx.mul_s r 2.)
               (d 1 (x [| 4; 2 |]))));
      c "matmul_segments" 4 (fun d ->
          show
            (Nx.matmul_segments
               ~init:(d 3 (x [| 4; 3 |]))
               (d 0 (ids ()))
               (d 1 (x [| 4; 2 |]))
               (d 2 (x [| 2; 2; 3 |]))));
    ]

(* The routines' functions, of [dt], their real results in [r] and eig's in
   [c]. *)
let routines (type v s r c) (dt : (v, s) Nx.dtype) (r : (float, r) Nx.dtype)
    (c' : (Complex.t, c) Nx.dtype) =
  let x s = data dt s in
  (* Symmetric positive definite: [1.25] on the diagonal, [0.25] off it. *)
  let spd () =
    let v i = Nx.Dtype.of_float dt (if i mod 4 = 0 then 1.25 else 0.25) in
    let a = Nx.create dt [| 3; 3 |] (Array.init 9 v) in
    Nx.add a (Nx.zeros_like a)
  in
  table (D.name dt)
    [
      c "cholesky" 1 (fun d -> show (Nx.cholesky (d 0 (spd ()))));
      c "cholesky" 1 (fun d ->
          show (Nx.cholesky ~triangle:Upper (d 0 (spd ()))));
      c "qr" 1 (fun d ->
          let q, r = Nx.qr (d 0 (spd ())) in
          showl [ q; r ]);
      c "lu" 1 (fun d ->
          let p, l, u = Nx.lu (d 0 (spd ())) in
          shows [ show p; show l; show u ]);
      c "svd" 1 (fun d ->
          let u, s, vh = Nx.svd r (d 0 (spd ())) in
          shows [ show u; show s; show vh ]);
      c "svdvals" 1 (fun d -> show (Nx.svdvals Nx.float16 (d 0 (spd ()))));
      c "eigh" 1 (fun d ->
          let w, v = Nx.eigh r (d 0 (spd ())) in
          shows [ show w; show v ]);
      c "eigh" 1 (fun d ->
          show (fst (Nx.eigh ~triangle:Upper r (d 0 (spd ())))));
      c "eigvalsh" 1 (fun d ->
          show (Nx.eigvalsh ~triangle:Upper r (d 0 (spd ()))));
      c "eig" 1 (fun d ->
          let w, v = Nx.eig c' (d 0 (spd ())) in
          showl [ w; v ]);
      c "eigvals" 1 (fun d -> show (Nx.eigvals c' (d 0 (spd ()))));
      c "det" 1 (fun d -> show (Nx.det (d 0 (spd ()))));
      c "slogdet" 1 (fun d ->
          let s, l = Nx.slogdet r (d 0 (spd ())) in
          shows [ show s; show l ]);
      c "solve" 2 (fun d -> show (Nx.solve (d 0 (spd ())) (d 1 (x [| 3 |]))));
      c "solve_triangular" 2 (fun d ->
          show
            (Nx.solve_triangular (d 0 (Nx.tril (spd ()))) (d 1 (x [| 3; 1 |]))));
      c "solve_triangular" 2 (fun d ->
          show
            (Nx.solve_triangular ~transpose:Transpose
               (d 0 (Nx.tril (spd ())))
               (d 1 (x [| 3; 1 |]))));
      c "inv" 1 (fun d -> show (Nx.inv (d 0 (spd ()))));
      c "matrix_power" 1 (fun d ->
          show (Nx.matrix_power (d 0 (x [| 2; 2 |])) (-3)));
      c "lstsq" 2 (fun d ->
          let x, res, k, s = Nx.lstsq r (d 0 (spd ())) (d 1 (x [| 3 |])) in
          shows [ show x; show res; show k; show s ]);
      c "pinv" 1 (fun d -> show (Nx.pinv (d 0 (spd ()))));
      c "pinv" 1 (fun d -> show (Nx.pinv ~hermitian:true (d 0 (spd ()))));
      c "matrix_rank" 1 (fun d -> show (Nx.matrix_rank (d 0 (spd ()))));
    ]

(* The functions of complex numbers. *)
let complexes =
  let z s = complex_data s in
  table "complex64"
    [
      c "real" 1 (fun d -> show (Nx.real f32 (d 0 (z [| 4 |]))));
      c "imag" 1 (fun d -> show (Nx.imag f32 (d 0 (z [| 4 |]))));
      c "magnitude" 1 (fun d -> show (Nx.magnitude f32 (d 0 (z [| 4 |]))));
      c "angle" 1 (fun d -> show (Nx.angle f32 (d 0 (z [| 4 |]))));
      c "conjugate" 1 (fun d -> show (Nx.conjugate (d 0 (z [| 4 |]))));
      c "complex" 2 (fun d ->
          show
            (Nx.complex Nx.complex64
               ~re:(d 0 (data f32 [| 4 |]))
               ~im:(d 1 (data f32 [| 4 |]))));
      c "isinf" 1 (fun d -> show (Nx.isinf (d 0 (z [| 4 |]))));
      c "fft" 1 (fun d -> show (Nx.fft (d 0 (z [| 2; 4 |]))));
      c "fft" 1 (fun d -> show (Nx.fft ~norm:Ortho (d 0 (z [| 4 |]))));
      c "ifft" 1 (fun d -> show (Nx.ifft ~norm:Ortho (d 0 (z [| 4 |]))));
      c "zoom_fft" 1 (fun d ->
          show (Nx.zoom_fft ~start:0.1 ~step:0.05 5 (d 0 (z [| 4 |]))));
      c "irfft" 1 (fun d -> show (Nx.irfft f32 (d 0 (z [| 3 |]))));
      c "hfft" 1 (fun d -> show (Nx.hfft f32 (d 0 (z [| 3 |]))));
      c "istft" 1 (fun d ->
          show (Nx.istft f32 ~window:2 ~step:1 (d 0 (z [| 2; 2 |]))));
      c "istft" 2 (fun d ->
          show
            (Nx.istft f32 ~window:4 ~step:2
               ~win:(d 1 (Nx.add_s (Nx.abs (data f32 [| 4 |])) 1.))
               (d 0 (z [| 3; 3 |]))));
      c "eig" 1 (fun d ->
          let w, v =
            Nx.eig Nx.complex64
              (d 0 (Nx.add (Nx.eye Nx.complex64 2) (z [| 2; 2 |])))
          in
          showl [ w; v ]);
      c "vector_norm" 1 (fun d -> show (Nx.vector_norm f32 (d 0 (z [| 4 |]))));
      c "vector_norm" 1 (fun d ->
          show (Nx.vector_norm Nx.float64 ~ord:1. (d 0 (z [| 4 |]))));
      c "matrix_norm" 1 (fun d ->
          show (Nx.matrix_norm f32 ~ord:`Inf (d 0 (z [| 2; 2 |]))));
      c "matrix_norm" 1 (fun d ->
          show (Nx.matrix_norm Nx.bfloat16 ~ord:`Two (d 0 (z [| 2; 2 |]))));
      c "cond" 1 (fun d ->
          show
            (Nx.cond f32 (d 0 (Nx.add (Nx.eye Nx.complex64 2) (z [| 2; 2 |])))));
      c "cond" 1 (fun d ->
          show
            (Nx.cond Nx.float64 ~p:`One
               (d 0 (Nx.add (Nx.eye Nx.complex64 2) (z [| 2; 2 |])))));
    ]

(* The functions of integers. *)
let integers =
  let x s = Nx.cast Nx.int32 (data f32 s) in
  let ids () = int32s [| 1; 0; 1; 1 |] in
  table "int32"
    [
      c "bitwise_and" 2 (fun d ->
          show (Nx.bitwise_and (d 0 (x [| 4 |])) (d 1 (Nx.flip (x [| 4 |])))));
      c "bitwise_or" 2 (fun d ->
          show (Nx.bitwise_or (d 0 (x [| 4 |])) (d 1 (Nx.flip (x [| 4 |])))));
      c "bitwise_xor" 2 (fun d ->
          show (Nx.bitwise_xor (d 0 (x [| 4 |])) (d 1 (Nx.flip (x [| 4 |])))));
      c "bitwise_not" 1 (fun d -> show (Nx.bitwise_not (d 0 (x [| 4 |]))));
      c "lshift" 1 (fun d -> show (Nx.lshift (d 0 (x [| 4 |])) 1));
      c "rshift" 1 (fun d -> show (Nx.rshift (d 0 (x [| 4 |])) 1));
      c "mod_" 2 (fun d -> show (Nx.mod_ (d 0 (x [| 4 |])) (d 1 (ids ()))));
      c "pow" 2 (fun d -> show (Nx.pow (d 0 (x [| 4 |])) (d 1 (ids ()))));
      c "abs" 1 (fun d -> show (Nx.abs (d 0 (x [| 4 |]))));
      c "sign" 1 (fun d -> show (Nx.sign (d 0 (x [| 4 |]))));
      c "recip" 1 (fun d -> show (Nx.recip (d 0 (x [| 4 |]))));
      c "maximum" 2 (fun d ->
          show (Nx.maximum (d 0 (x [| 4 |])) (d 1 (ids ()))));
      c "less" 2 (fun d -> show (Nx.less (d 0 (x [| 4 |])) (d 1 (ids ()))));
      c "max" 1 (fun d -> show (Nx.max (d 0 (x [| 4 |]))));
      c "positions" 1 (fun d -> show (Nx.positions (d 0 (Nx.abs (x [| 4 |])))));
      c "positions" 1 (fun d ->
          show (Nx.positions ~size:4 (d 0 (Nx.abs (x [| 4 |])))));
      c "one_hot" 1 (fun d -> show (Nx.one_hot ~num_classes:2 (d 0 (ids ()))));
      c "unique" 1 (fun d ->
          let g = Nx.unique (d 0 (x [| 6 |])) in
          showl [ g.ids; g.first; g.counts; g.count ]);
      c "sort" 1 (fun d ->
          showl
            (let v, _ = Nx.sort (d 0 (x [| 5 |])) in
             [ v ]));
      c "unravel_index" 1 (fun d ->
          showl (Nx.unravel_index (d 0 (ints [| 0; 4; 7 |])) [| 2; 3 |]));
      c "extension_index" 1 (fun d ->
          show (Nx.extension_index `Zero 3 (d 0 (ints [| -1; 1; 4 |]))));
      c "extension_index" 1 (fun d ->
          show (Nx.extension_index `Periodic 3 (d 0 (ints [| -1; 1; 4 |]))));
      c "Infix.( land )" ~by:"bitwise_and" 2 (fun d ->
          show Nx.Infix.(d 0 (x [| 4 |]) land d 1 (Nx.flip (x [| 4 |]))));
      c "Infix.( lor )" ~by:"bitwise_or" 2 (fun d ->
          show Nx.Infix.(d 0 (x [| 4 |]) lor d 1 (Nx.flip (x [| 4 |]))));
      c "Infix.( lxor )" ~by:"bitwise_xor" 2 (fun d ->
          show Nx.Infix.(d 0 (x [| 4 |]) lxor d 1 (Nx.flip (x [| 4 |]))));
    ]

(* The functions of booleans. *)
let booleans =
  let b s = Nx.greater_s (data f32 s) 0. in
  table "bool"
    [
      c "logical_and" 2 (fun d ->
          show (Nx.logical_and (d 0 (b [| 4 |])) (d 1 (Nx.flip (b [| 4 |])))));
      c "logical_not" 1 (fun d -> show (Nx.logical_not (d 0 (b [| 4 |]))));
      c "count" 1 (fun d -> show (Nx.count (d 0 (b [| 2; 3 |]))));
      c "count" 1 (fun d -> show (Nx.count ~axes:[ 1 ] (d 0 (b [| 2; 3 |]))));
      c "count" 1 (fun d ->
          show (Nx.count ~axes:[ 1 ] ~keepdims:true (d 0 (b [| 2; 3 |]))));
      c "all" 1 (fun d -> show (Nx.all (d 0 (b [| 4 |]))));
      c "Infix.( && )" ~by:"logical_and" 2 (fun d ->
          show Nx.Infix.(d 0 (b [| 4 |]) && d 1 (Nx.flip (b [| 4 |]))));
      c "Infix.( || )" ~by:"logical_or" 2 (fun d ->
          show Nx.Infix.(d 0 (b [| 4 |]) || d 1 (Nx.flip (b [| 4 |]))));
    ]

(* The operators, at one dtype: each is a function above. *)
let operators =
  let x s = data f32 s in
  let x2 fn by op =
    c fn ~by 2 (fun d ->
        show (op (d 0 (x [| 4 |])) (d 1 (Nx.flip (x [| 4 |])))))
  in
  let xs fn by op = c fn ~by 1 (fun d -> show (op (d 0 (x [| 4 |])) 1.5)) in
  table "float32"
    [
      x2 "Infix.( + )" "add" Nx.Infix.( + );
      x2 "Infix.( - )" "sub" Nx.Infix.( - );
      x2 "Infix.( * )" "mul" Nx.Infix.( * );
      x2 "Infix.( / )" "div" Nx.Infix.( / );
      x2 "Infix.( ** )" "pow" Nx.Infix.( ** );
      c "Infix.( ~- )" ~by:"neg" 1 (fun d -> show Nx.Infix.(-d 0 (x [| 4 |])));
      xs "Infix.( +$ )" "add_s" Nx.Infix.( +$ );
      xs "Infix.( -$ )" "sub_s" Nx.Infix.( -$ );
      xs "Infix.( *$ )" "mul_s" Nx.Infix.( *$ );
      xs "Infix.( /$ )" "div_s" Nx.Infix.( /$ );
      xs "Infix.( **$ )" "pow_s" Nx.Infix.( **$ );
      x2 "Infix.( = )" "equal" Nx.Infix.( = );
      x2 "Infix.( <> )" "not_equal" Nx.Infix.( <> );
      x2 "Infix.( < )" "less" Nx.Infix.( < );
      x2 "Infix.( <= )" "less_equal" Nx.Infix.( <= );
      x2 "Infix.( > )" "greater" Nx.Infix.( > );
      x2 "Infix.( >= )" "greater_equal" Nx.Infix.( >= );
      xs "Infix.( =$ )" "equal_s" Nx.Infix.( =$ );
      xs "Infix.( <>$ )" "not_equal_s" Nx.Infix.( <>$ );
      xs "Infix.( <$ )" "less_s" Nx.Infix.( <$ );
      xs "Infix.( <=$ )" "less_equal_s" Nx.Infix.( <=$ );
      xs "Infix.( >$ )" "greater_s" Nx.Infix.( >$ );
      xs "Infix.( >=$ )" "greater_equal_s" Nx.Infix.( >=$ );
    ]

(* The samplers and keys of [Nx.Rng], at one dtype. *)
let rng =
  let x s = data f32 s in
  let positive s = Nx.add_s (Nx.abs (x s)) 0.5 in
  let unit s = Nx.div_s (positive s) 4. in
  let key d i = Nx.Rng.of_tensor (d i (int32s [| 7; 11 |])) in
  let shown_key k = show (Nx.Rng.to_tensor k) in
  table "float32"
    [
      c "Rng.split" 1 (fun d ->
          shows (Array.to_list (Array.map shown_key (Nx.Rng.split (key d 0)))));
      c "Rng.split_batch" 1 (fun d ->
          shown_key (Nx.Rng.split_batch ~n:3 (key d 0)));
      c "Rng.fold_in" 1 (fun d -> shown_key (Nx.Rng.fold_in (key d 0) 5));
      c "Rng.fold_in_tensor" 2 (fun d ->
          shown_key (Nx.Rng.fold_in_tensor (key d 0) (d 1 (ints [| 1; 2 |]))));
      c "Rng.place" 1 (fun d -> shown_key (Nx.Rng.place Nx.Host.on (key d 0)));
      c "Rng.bits" 1 (fun d -> show (Nx.Rng.bits ~key:(key d 0) [| 3 |]));
      c "Rng.uniform" 1 (fun d ->
          show (Nx.Rng.uniform ~key:(key d 0) f32 [| 3 |]));
      c "Rng.normal" 1 (fun d ->
          show (Nx.Rng.normal ~key:(key d 0) f32 [| 3 |]));
      c "Rng.exponential" 1 (fun d ->
          show (Nx.Rng.exponential ~key:(key d 0) f32 [| 3 |]));
      c "Rng.gumbel" 1 (fun d ->
          show (Nx.Rng.gumbel ~key:(key d 0) f32 [| 3 |]));
      c "Rng.randint" 1 (fun d ->
          show (Nx.Rng.randint ~key:(key d 0) (Nx.full Nx.int32 [| 3 |] 5l)));
      c "Rng.permutation" 1 (fun d ->
          show (Nx.Rng.permutation ~key:(key d 0) 4));
      c "Rng.reshape" 1 (fun d -> shown_key (Nx.Rng.reshape [| 1 |] (key d 0)));
      c "Rng.bits_at" 1 (fun d ->
          show (Nx.Rng.bits_at Nx.Host.on ~key:(key d 0) [| 3 |]));
      c "Rng.uniform_at" 1 (fun d ->
          show (Nx.Rng.uniform_at Nx.Host.on ~key:(key d 0) f32 [| 3 |]));
      c "Rng.normal_at" 1 (fun d ->
          show (Nx.Rng.normal_at Nx.Host.on ~key:(key d 0) f32 [| 3 |]));
      c "Rng.exponential_at" 1 (fun d ->
          show (Nx.Rng.exponential_at Nx.Host.on ~key:(key d 0) f32 [| 3 |]));
      c "Rng.gumbel_at" 1 (fun d ->
          show (Nx.Rng.gumbel_at Nx.Host.on ~key:(key d 0) f32 [| 3 |]));
      c "Rng.permutation_at" 1 (fun d ->
          show (Nx.Rng.permutation_at Nx.Host.on ~key:(key d 0) 4));
      c "Rng.bernoulli" 2 (fun d ->
          show (Nx.Rng.bernoulli ~key:(key d 1) (d 0 (unit [| 4 |]))));
      c "Rng.gamma" 2 (fun d ->
          show (Nx.Rng.gamma ~key:(key d 1) (d 0 (positive [| 4 |]))));
      c "Rng.beta" 3 (fun d ->
          show
            (Nx.Rng.beta ~key:(key d 2)
               (d 0 (positive [| 4 |]))
               (d 1 (positive [| 4 |]))));
      c "Rng.von_mises" 2 (fun d ->
          show (Nx.Rng.von_mises ~key:(key d 1) (d 0 (positive [| 4 |]))));
      c "Rng.poisson" 2 (fun d ->
          show (Nx.Rng.poisson ~key:(key d 1) (d 0 (positive [| 4 |]))));
      c "Rng.binomial" 3 (fun d ->
          show
            (Nx.Rng.binomial ~key:(key d 2)
               (d 0 (int32s [| 1; 4; 0; 7 |]))
               (d 1 (unit [| 4 |]))));
      c "Rng.truncated_normal" 3 (fun d ->
          show
            (Nx.Rng.truncated_normal ~key:(key d 2)
               (d 0 (Nx.neg (positive [| 4 |])))
               (d 1 (positive [| 4 |]))));
      c "Rng.dirichlet" 2 (fun d ->
          show (Nx.Rng.dirichlet ~key:(key d 1) (d 0 (positive [| 2; 3 |]))));
      c "Rng.categorical" 2 (fun d ->
          show (Nx.Rng.categorical ~key:(key d 1) (d 0 (x [| 2; 3 |]))));
      c "Rng.permute" 2 (fun d ->
          show (Nx.Rng.permute ~key:(key d 1) ~n:5 (d 0 (ints [| 3; 0; 4 |]))));
    ]

(* Attention, at one dtype: the query is operand 1, then the keys, the values
   and a page table, then the lengths. *)
let attention =
  let x s = data f32 s in
  let shown (o, lse) = showl [ o; lse ] in
  let pair d =
    {
      Nx.q = d 0 (ints [| 0; 1; 2 |]);
      k = d 1 (ints [| 2; 1; 0 |]);
      len = d 2 (ints [| 3; 3; 3 |]);
      tq = 2;
    }
  in
  table "float32"
    [
      c "attention" 3 (fun d ->
          let q = d 0 (x [| 1; 2; 2 |]) in
          let kv =
            Nx.Dense { k = d 1 (x [| 1; 3; 2 |]); v = d 2 (x [| 1; 3; 2 |]) }
          in
          shown (Nx.attention ~acc:Nx.float32 ~kv q));
      c "attention" 4 (fun d ->
          let q = d 0 (x [| 1; 2; 2 |]) in
          let kv =
            Nx.Dense { k = d 1 (x [| 1; 3; 2 |]); v = d 2 (x [| 1; 3; 2 |]) }
          in
          let lengths = d 3 (ints ~s:[||] [| 2 |]) in
          shown (Nx.attention ~lengths ~mask:Nx.causal ~acc:Nx.float32 ~kv q));
      c "attention" 4 (fun d ->
          let q = d 0 (x [| 1; 2; 2 |]) in
          let kv =
            Nx.Paged
              {
                k = d 1 (x [| 2; 1; 2; 2 |]);
                v = d 2 (x [| 2; 1; 2; 2 |]);
                table = d 3 (ints [| 1; 0 |]);
                rows = None;
              }
          in
          shown (Nx.attention ~acc:Nx.float32 ~kv q));
      c "causal" 3 (fun d -> show (Nx.causal (pair d)));
    ]

(* An array a score returns or reads is an operand after the call's own, or
   reaches the interpretation that records the score: a donated one gives the
   undonated result, and its handle, read as a value over its memory since
   attention computes in several operations, reads as it was. *)
let test_captured () =
  let run score =
    let q = data f32 [| 1; 2; 2 |] in
    let kv =
      Nx.Dense { k = data f32 [| 1; 3; 2 |]; v = data f32 [| 1; 3; 2 |] }
    in
    let o, lse = Nx.attention ~score ~acc:Nx.float32 ~kv q in
    showl [ o; lse ]
  in
  let returned bias _ _ = bias and added bias _ s = Nx.add s bias in
  let plain = run (returned (data f32 [| 1; 1; 3 |])) in
  let h = Nx.donate (data f32 [| 1; 1; 3 |]) in
  equal ~msg:"returned" string plain (run (returned h));
  either ~msg:"returned: the handle" string ~by:[ "Nx.attention" ]
    (show (data f32 [| 1; 1; 3 |]))
    (fun () -> show h);
  let plain = run (added (data f32 [| 1; 1; 3 |])) in
  let h = Nx.donate (data f32 [| 1; 1; 3 |]) in
  equal ~msg:"read" string plain (run (added h));
  either ~msg:"read: the handle" string ~by:[ "Nx.attention" ]
    (show (data f32 [| 1; 1; 3 |]))
    (fun () -> show h)

(* Functions over structures, at one dtype: a structure's arrays are operands
   in walk order, after the operands before it in the call. *)
type ('a, 'd) keyed = { held : 'a; key : 'd Nx.Rng.key }

module Keyed = struct
  type ('a, 'd) t = ('a, 'd) keyed

  let walk c x =
    let open Nx.Ptree.Walk in
    let held = field c "held" leaf x.held in
    let key = field c "key" Nx.Rng.walk x.key in
    { held; key }
end

exception Failed of string

let structures =
  let module P = Nx.Ptree in
  let x s = data f32 s in
  let two () = P.pair P.tensor P.tensor in
  let shown2 (a, b) = shows [ show a; show b ] in
  let f (a, b) (a', b') = (Nx.add a a', Nx.mul b b') in
  table "float32"
    [
      c "associative_scan" 2 (fun d ->
          shown2
            (Nx.associative_scan (two ()) f
               (d 0 (x [| 4 |]), d 1 (x [| 4; 2 |]))));
      c "check" 3 (fun d ->
          let ok = d 0 (Nx.greater_s (x [| 4 |]) 0.) in
          let fail _ (a, b) = Failed (shown2 (a, b)) in
          let data = (d 1 (x [| 4 |]), d 2 (x [| 1 |])) in
          match Nx.check (two ()) ok data fail with
          | () -> "passed"
          | exception Failed s -> s);
      c "Ptree.dot" 4 (fun d ->
          show
            (P.dot (two ()) f32
               (d 0 (x [| 3 |]), d 1 (complex_data [| 2 |]))
               (d 2 (x [| 3 |]), d 3 (complex_data [| 2 |]))));
      c "Ptree.norm" 2 (fun d ->
          show
            (P.norm (two ()) f32
               (d 0 (x [| 3 |]), d 1 (complex_data [| 2 |]))));
      c "Ptree.scale" 3 (fun d ->
          shown2
            (P.scale (two ())
               (d 0 (x [||]))
               (d 1 (x [| 3 |]), d 2 (complex_data [| 2 |]))));
      c "Ptree.axpy" 5 (fun d ->
          shown2
            (P.axpy (two ())
               (d 0 (x [||]))
               (d 1 (x [| 3 |]), d 2 (complex_data [| 2 |]))
               (d 3 (x [| 3 |]), d 4 (complex_data [| 2 |]))));
      c "Ptree.stack" 4 (fun d ->
          shown2
            (P.stack (two ())
               [
                 (d 0 (x [| 3 |]), d 1 (complex_data [| 2 |]));
                 (d 2 (x [| 3 |]), d 3 (complex_data [| 2 |]));
               ]));
      (* One value at two paths, which a donation gives one handle. *)
      c "Ptree.stack" 1 (fun d ->
          let tied = d 0 (x [| 3 |]) in
          shown2 (P.stack (two ()) [ (tied, tied) ]));
      c "Ptree.place" 2 (fun d ->
          let key = Nx.Rng.of_tensor (d 1 (int32s [| 7; 11 |])) in
          let y =
            P.place (module Keyed) Nx.Host.on { held = d 0 (x [| 3 |]); key }
          in
          shows [ show y.held; show (Nx.Rng.to_tensor y.key) ]);
      c "Ptree.cast" 1 (fun d ->
          let y =
            P.cast (module Keyed) Nx.float64
              { held = d 0 (x [| 3 |]); key = Nx.Rng.key 7 }
          in
          show y.held);
    ]

(* Host crossings at one dtype. *)
let host =
  table "float64"
    [
      c "to_bigarray" 1 (fun d ->
          show
            (Nx.of_bigarray
               (Nx.to_bigarray Bigarray.float64
                  (d 0 (data Nx.float64 [| 2; 3 |])))));
      c "Host.read" 1 (fun d ->
          Nx.Host.read
            (d 0 (data Nx.float64 [| 3 |]))
            (fun b -> shows (List.init 3 (fun i -> string_of_float b.{i}))));
      c "Repr.read" 1 (fun d ->
          Nx.Repr.read ~by:"Nx.Repr.read"
            (d 0 (data Nx.float64 [| 3 |]))
            (fun a ->
              shows (List.map string_of_float (Array.to_list (A.to_array a)))));
    ]

let all_cases =
  List.concat
    [
      any_dtype Nx.float64;
      any_dtype Nx.float16;
      any_dtype Nx.complex64;
      any_dtype Nx.int32;
      floats Nx.float64;
      floats Nx.float16;
      routines Nx.float64 Nx.float64 Nx.complex128;
      routines Nx.complex64 Nx.float32 Nx.complex64;
      complexes;
      integers;
      booleans;
      operators;
      rng;
      attention;
      structures;
      host;
    ]

(* Each case with its name, its function's and dtype's, with its rank among
   their cases past the first. *)
let named_cases =
  let seen = Hashtbl.create 64 in
  List.map
    (fun c ->
      let key = (c.fn, c.dt) in
      let k = Option.value (Hashtbl.find_opt seen key) ~default:0 + 1 in
      Hashtbl.replace seen key k;
      let name =
        if k = 1 then Printf.sprintf "%s, %s" c.fn c.dt
        else Printf.sprintf "%s, %s, case %d" c.fn c.dt k
      in
      (name, c))
    all_cases

let case_count = List.length named_cases
let case_at = Array.of_list named_cases

(* [x] dead: donated. *)
let kill x =
  ignore (Nx.copy (Nx.donate x));
  x

let test_dead_names =
  let each =
    List.concat_map
      (fun (name, c) -> List.init c.operands (fun i -> (name, c, i)))
      named_cases
  in
  cases "a dead operand names the function called"
    ~id:(fun (name, _, i) -> Printf.sprintf "%s, operand %d" name (i + 1))
    each
    (fun (name, c, i) ->
      let killed = ref "" in
      let dead x =
        killed := text x;
        kill x
      in
      let run () = c.run (fun j x -> if j = i then dead x else x) in
      match c.dead with
      | Prints death -> equal ~msg:name string death (run ())
      | Raises ->
          let raised =
            match run () with
            | _ -> "no exception"
            | exception Invalid_argument m -> m
          in
          let want = c.by ^ ": " ^ !killed ^ " was donated" in
          equal ~msg:name string want raised)

(* A case: one of the table's, and the operands it donates, as a mask. *)
let donations =
  let pp ppf (k, mask) =
    Format.fprintf ppf "%s, donating mask %d" (fst case_at.(k)) mask
  in
  Gen.with_pp pp
    (let open Gen in
     let* k = int_range 0 (case_count - 1) in
     let c = snd case_at.(k) in
     let+ mask = int_range 1 ((1 lsl c.operands) - 1) in
     (k, mask))

(* Each case with every donation mask: the whole of [donations]. *)
let every_mask =
  List.concat
    (List.mapi
       (fun k (_, c) ->
         List.init ((1 lsl c.operands) - 1) (fun m -> (k, m + 1)))
       named_cases)

let law_donated (k, mask) =
  let name, c = case_at.(k) in
  let plain = c.run (fun _ x -> x) in
  let named = "donated to " ^ c.by in
  (* What a copy of a donor gives that the case does not: a value alive, or
     a refusal that says another thing. *)
  let donor x =
    match Nx.copy x with
    | _ -> [ text x ^ " lives" ]
    | exception Invalid_argument m ->
        if String.ends_with ~suffix:" was donated" m then [] else [ m ]
  in
  (* As [donor] for a handle: its elements as they were, or a refusal that
     names the call. *)
  let died = ref false in
  let handle ~received before h =
    match Nx.copy h with
    | y ->
        let now = show y in
        if now = before then [] else [ text h ^ " reads " ^ now ]
    | exception Invalid_argument m ->
        if not received then died := true;
        if String.ends_with ~suffix:named m then [] else [ m ]
  in
  let donors = ref [] in
  let donating : 'v 's. int -> ('v, 's, Nx.host) Nx.t -> ('v, 's, Nx.host) Nx.t
      =
   fun i x ->
    if mask land (1 lsl i) = 0 then x
    else begin
      let before = show x in
      let h = Nx.donate x in
      let deaths ~received () = donor x @ handle ~received before h in
      donors := deaths :: !donors;
      h
    end
  in
  equal ~msg:name string plain (c.run donating);
  equal ~msg:(name ^ ", deaths") (list string) []
    (List.concat_map (fun deaths -> deaths ~received:false ()) !donors);
  cover "a handle its call consumed raises naming the call" !died;
  donors := [];
  let received =
    Nx.Prim.interpret ~name:"test.extent" Extent
      (fun _ ~by op -> Nx.Prim.eval ~by op)
      (fun _ -> c.run donating)
  in
  equal ~msg:(name ^ ", received") string plain received;
  equal ~msg:(name ^ ", deaths received") (list string) []
    (List.concat_map (fun deaths -> deaths ~received:true ()) !donors)

let test_donated =
  prop ~count:0 ~examples:every_mask
    "a donated operand gives the undonated result, received too; its donor \
     ends, and its handle reads as it was or names the call"
    donations law_donated

(* Consumers: a function of several operations that consumes handles as one
   operation does. *)
module C = Nx.Prim.Consumer

let ended = "test.call: the consumer ended its handles"

let test_consumer_frees () =
  let x = fresh [| 1.; 2.; 3. |] and y = fresh [| 4.; 5.; 6. |] in
  let h = Nx.donate x in
  let kept =
    C.with_ ~by:"test.call" [ Any h; Any y ] (fun c ->
        equal ~msg:"the handle reads the donated elements" (array float_exact)
          [| 1.; 2.; 3. |]
          (host_floats (C.arrays c 0).(0));
        equal ~msg:"an undonated operand" (array float_exact) [| 4.; 5.; 6. |]
          (host_floats (C.arrays c 1).(0));
        c)
  in
  raises (Invalid_argument (dead_in "Nx.copy" h "test.call")) (fun () ->
      Nx.copy h);
  equal ~msg:"an undonated operand lives" (array float_exact)
    [| 4.; 5.; 6. |] (elements y);
  raises (Invalid_argument ended) (fun () -> C.arrays kept 0);
  raises (Invalid_argument ended) (fun () ->
      C.take kept 0 ~piece:0 D.Float32 (A.Layout.contiguous [| 3 |]))

let test_consumer_checks_first () =
  let h = Nx.donate (fresh [| 1. |]) and dead = fresh [| 2. |] in
  ignore (Nx.copy (Nx.donate dead));
  raises (Invalid_argument (donated_in "test.call" dead)) (fun () ->
      C.with_ ~by:"test.call" [ Any h; Any dead ] ignore);
  either ~msg:"the handle beside it" (array float_exact) ~by:[ "test.call" ]
    [| 1. |] (fun () -> elements h)

let test_consumer_refuses () =
  let x = fresh [| 1. |] in
  C.with_ ~by:"test.call" [ Any x; Any (Nx.zeros f32 [| 2 |]) ] (fun c ->
      equal ~msg:"a creation's bytes" (array float_exact) [| 0.; 0. |]
        (host_floats (C.arrays c 1).(0));
      invalid ~sub:"test.call: no operand 2" (fun () -> C.arrays c 2))

let layout_of n = A.Layout.contiguous [| n |]

(* A consumer reads operands with bytes alone: [arrays] and [take] raise
   naming it for a traced value. *)
let test_consumer_no_bytes =
  let traced k =
    Nx.Prim.interpret ~name:"test.tracer" Values
      (fun i ~by op ->
        Nx.Prim.results ~by (fun _ form -> Nx.Prim.traced i form Tag) op)
      (fun i -> k (Nx.Prim.traced i (Nx.Prim.form (fresh [| 1.; 2. |])) Tag))
  in
  let operands = [ ("a traced value", traced) ] in
  let readers =
    [
      ("arrays", fun c -> ignore (C.arrays c 0));
      ("take", fun c -> ignore (C.take c 0 ~piece:0 D.Float32 (layout_of 2)));
    ]
  in
  let each =
    List.concat_map (fun r -> List.map (fun o -> (r, o)) operands) readers
  in
  cases "a consumer refuses an operand without bytes"
    ~id:(fun ((r, _), (o, _)) -> r ^ " of " ^ o)
    each
    (fun ((_, read), (_, given)) ->
      given (fun x ->
          invalid ~sub:"test.call: operand 0" (fun () ->
              C.with_ ~by:"test.call" [ Any x ] read)))

(* A handle's memory is taken for a result only where nothing else reads it:
   the handle alone among the operands, owning its memory, of the result's
   dtype and layout. *)
let test_consumer_takes () =
  let some = function Some _ -> true | None -> false in
  let take xs i dt l =
    C.with_ ~by:"test.call" xs (fun c -> some (C.take c i ~piece:0 dt l))
  in
  let h () = Nx.donate (fresh [| 1.; 2. |]) in
  let g = h () in
  let x = fresh [| 1.; 2. |] in
  let view = Nx.flip x in
  let beside_view =
    take [ Any (Nx.donate x); Any view ] 0 D.Float32 (layout_of 2)
  in
  let crossed = fresh [| 1.; 2. |] in
  ignore (Nx.Repr.array ~by:"test" crossed);
  let twice =
    C.with_ ~by:"test.call"
      [ Any (h ()) ]
      (fun c ->
        let first = some (C.take c 0 ~piece:0 D.Float32 (layout_of 2)) in
        (first, some (C.take c 0 ~piece:0 D.Float32 (layout_of 2))))
  in
  equal
    (list (Windtrap.pair string bool))
    [
      ("a handle alone", true);
      ("another dtype", false);
      ("another layout", false);
      ("an undonated operand", false);
      ("beside one a movement passed on", false);
      ("beside a view of it", false);
      ("shared by a crossing", false);
      ("taken", true);
      ("taken again", false);
    ]
    [
      ("a handle alone", take [ Any (h ()) ] 0 D.Float32 (layout_of 2));
      ("another dtype", take [ Any (h ()) ] 0 D.Int32 (layout_of 2));
      ( "another layout",
        take [ Any (h ()) ] 0 D.Float32 (A.Layout.contiguous [| 1; 2 |]) );
      ( "an undonated operand",
        take [ Any (fresh [| 1.; 2. |]) ] 0 D.Float32 (layout_of 2) );
      ( "beside one a movement passed on",
        take [ Any g; Any (Nx.flip g) ] 0 D.Float32 (layout_of 2) );
      ("beside a view of it", beside_view);
      ( "shared by a crossing",
        take [ Any (Nx.donate crossed) ] 0 D.Float32 (layout_of 2) );
      ("taken", fst twice);
      ("taken again", snd twice);
    ];
  equal ~msg:"the view keeps its elements" (array float_exact) [| 2.; 1. |]
    (elements view)

(* A consumer of a handle cut across two devices takes its memory on each
   device apart, once, where that piece is of the result's dtype and layout,
   and reads the other piece as before: [y = x + 1] written over the piece
   on the second device. The piece it takes is dead from then on. A value
   made of arrays its caller gives up lends them so too; one made of arrays
   its caller keeps lends none. *)
let test_consumer_takes_pieces () =
  let some = Option.is_some in
  let cut () =
    Nx.add_s (Nx.place (Two.split ~axis:0) (fresh [| 1.; 2.; 3. |])) 0.
  in
  let piece xs j dt l =
    C.with_ ~by:"test.call" xs (fun c -> some (C.take c 0 ~piece:j dt l))
  in
  (* Balanced windows of three rows over two devices: two, then one. *)
  let h = Nx.donate (cut ()) in
  equal
    (list (Windtrap.pair string bool))
    [
      ("the first piece", true);
      ("the second piece", true);
      ("another piece's layout", false);
      ("no third device", false);
      ("an undonated operand", false);
      ("the same handle twice", false);
    ]
    [
      ( "the first piece",
        piece [ Any (Nx.donate (cut ())) ] 0 D.Float32 (layout_of 2) );
      ( "the second piece",
        piece [ Any (Nx.donate (cut ())) ] 1 D.Float32 (layout_of 1) );
      ( "another piece's layout",
        piece [ Any (Nx.donate (cut ())) ] 1 D.Float32 (layout_of 2) );
      ( "no third device",
        piece [ Any (Nx.donate (cut ())) ] 2 D.Float32 (layout_of 1) );
      ("an undonated operand", piece [ Any (cut ()) ] 0 D.Float32 (layout_of 2));
      ("the same handle twice", piece [ Any h; Any h ] 1 D.Float32 (layout_of 1));
    ];
  let x = cut () in
  let rest =
    C.with_ ~by:"test.call" [ Any (Nx.donate x) ] (fun c ->
        let first = some (C.take c 0 ~piece:1 D.Float32 (layout_of 1)) in
        let again = some (C.take c 0 ~piece:1 D.Float32 (layout_of 1)) in
        let other = some (C.take c 0 ~piece:0 D.Float32 (layout_of 2)) in
        (first, again, other))
  in
  equal ~msg:"each piece taken once"
    (Testable.triple bool bool bool)
    (true, false, true) rest;
  let h = Nx.donate (cut ()) in
  let y =
    C.with_ ~by:"test.call" [ Any h ] (fun c ->
        let a = Option.get (C.take c 0 ~piece:1 D.Float32 (layout_of 1)) in
        let kept = host_floats (C.arrays c 0).(0) in
        A.set a [| 0 |] (A.get a [| 0 |] +. 1.);
        (kept, A.to_array a))
  in
  equal ~msg:"the other piece read as before, the taken one written"
    (Testable.pair (array float_exact) (array float_exact))
    ([| 1.; 2. |], [| 4. |])
    y;
  invalid ~sub:(dead_in "Nx.copy" h "test.call") (fun () -> Nx.copy h);
  let arrays () =
    Iarray.of_list
      [
        A.to_device (Nx_support.memory 1)
          (A.of_array D.Float32 (Iarray.of_list [ 2 ]) [| 1.; 2. |]);
        A.to_device (Nx_support.memory 2)
          (A.of_array D.Float32 (Iarray.of_list [ 1 ]) [| 3. |]);
      ]
  in
  let made ~own =
    let p = Two.split ~axis:0 in
    if own then Nx.Repr.unsafe_of_shards p (arrays ())
    else Nx.Repr.of_shards p (arrays ())
  in
  equal
    (list (Windtrap.pair string bool))
    [ ("arrays given up", true); ("arrays kept", false) ]
    [
      ( "arrays given up",
        piece [ Any (Nx.donate (made ~own:true)) ] 1 D.Float32 (layout_of 1) );
      ( "arrays kept",
        piece [ Any (Nx.donate (made ~own:false)) ] 1 D.Float32 (layout_of 1) );
    ]

(* [takes], asked before a consumer of the same operands, answers what [take]
   then gives that consumer for the array's own dtype and layout. It changes
   nothing: asked again it answers alike, and the take follows the answer. A
   view, a borrow by a placement and a crossing share a value's memory for good;
   a read, a selection by positions and a computation share none. *)
let test_consumer_would_take () =
  (* What [takes] says of operand [i] of [xs] at [piece], and what the take of
     that array then does, where the operand has an array there. *)
  let asked (type d) (xs : d Nx.Prim.any list) i piece =
    let would = C.takes xs i ~piece in
    equal ~msg:"asked again" bool would (C.takes xs i ~piece);
    let took =
      match
        C.with_ ~by:"test.call" xs (fun c ->
            let arrays = C.arrays c i in
            if piece >= Array.length arrays then None
            else
              let (A.Any a) = arrays.(piece) in
              Some (Option.is_some (C.take c i ~piece (A.dtype a) (A.layout a))))
      with
      | took -> took
      | exception Invalid_argument _ -> None
    in
    Option.iter (equal ~msg:"the take after it" bool would) took;
    would
  in
  let x () = fresh [| 1.; 2. |] in
  let read f =
    let x = x () in
    f x;
    asked [ Any (Nx.donate x) ] 0 0
  in
  let g = Nx.donate (x ()) in
  let viewed = x () in
  let view = Nx.flip viewed in
  let consumed = Nx.donate (x ()) in
  ignore (Nx.add consumed (x ()));
  let traced k =
    Nx.Prim.interpret ~name:"test.tracer" Values
      (fun i ~by op ->
        Nx.Prim.results ~by (fun _ form -> Nx.Prim.traced i form Tag) op)
      (fun i -> k (Nx.Prim.traced i (Nx.Prim.form (x ())) Tag))
  in
  let cut () =
    Nx.add_s (Nx.place (Two.split ~axis:0) (fresh [| 1.; 2.; 3. |])) 0.
  in
  let h2 = Nx.donate (cut ()) in
  let positions = Nx.create Nx.int64 [| 1 |] [| 0L |] in
  let rows =
    [
      ("a handle alone", true, fun () -> asked [ Any (Nx.donate (x ())) ] 0 0);
      ("an undonated operand", false, fun () -> asked [ Any (x ()) ] 0 0);
      ( "a handle a movement passed on",
        true,
        fun () -> asked [ Any (Nx.reshape [| 1; 2 |] (Nx.donate (x ()))) ] 0 0
      );
      ( "beside one a movement passed on",
        false,
        fun () -> asked [ Any g; Any (Nx.flip g) ] 0 0 );
      ( "beside a view of it",
        false,
        fun () -> asked [ Any (Nx.donate viewed); Any view ] 0 0 );
      ( "a view made and dropped",
        false,
        fun () -> read (fun x -> ignore (Nx.get [ 0 ] x)) );
      ( "a slice by ranges donated",
        false,
        fun () -> asked [ Any (Nx.donate (Nx.slice [ R (0, 1) ] (x ()))) ] 0 0
      );
      ( "placed where it lies",
        false,
        fun () -> read (fun x -> ignore (Nx.place Nx.Host.on x)) );
      ( "shared by a crossing",
        false,
        fun () -> read (fun x -> ignore (Nx.Repr.array ~by:"test" x)) );
      ( "read by Repr.read",
        true,
        fun () -> read (fun x -> Nx.Repr.read ~by:"test" x ignore) );
      ( "read by item, to_array and pp",
        true,
        fun () ->
          read (fun x ->
              ignore (Nx.item [ 0 ] x);
              ignore (Nx.to_array x);
              ignore (Format.asprintf "%a" Nx.pp x)) );
      ( "selected by positions",
        true,
        fun () ->
          read (fun x ->
              ignore (Nx.take positions x);
              ignore (Nx.slice [ L [ 0 ] ] x);
              ignore (Nx.slice [ T positions ] x)) );
      ( "computed from",
        true,
        fun () -> read (fun x -> ignore (Nx.sum (Nx.mul x x))) );
      ("a handle a consumer took", false, fun () -> asked [ Any consumed ] 0 0);
      ( "a traced operand",
        false,
        fun () -> traced (fun t -> asked [ Any t ] 0 0) );
      ("the first piece", true, fun () -> asked [ Any (Nx.donate (cut ())) ] 0 0);
      ( "the second piece",
        true,
        fun () -> asked [ Any (Nx.donate (cut ())) ] 0 1 );
      ( "no third device",
        false,
        fun () -> asked [ Any (Nx.donate (cut ())) ] 0 2 );
      ("the same handle twice", false, fun () -> asked [ Any h2; Any h2 ] 1 1);
      ( "pieces a placement borrowed",
        false,
        fun () ->
          asked [ Any (Nx.donate (Nx.place (Two.split ~axis:0) (x ()))) ] 0 0 );
    ]
  in
  equal
    (list (Windtrap.pair string bool))
    (List.map (fun (name, want, _) -> (name, want)) rows)
    (List.map (fun (name, _, ask) -> (name, ask ())) rows);
  equal ~msg:"the view keeps its elements" (array float_exact) [| 2.; 1. |]
    (elements view);
  invalid ~sub:"Nx.Prim.Consumer.takes: no operand 1 of 1" (fun () ->
      C.takes [ Any (x ()) ] 1 ~piece:0)

(* An update in place, [y = x + 1] over [x]'s taken memory: the taken array
   holds [x]'s elements until it is written, and needs no memory of the
   result's size. A consumer that takes none returns the donor's memory
   when it ends, even when it raises, and one that raises returns the memory
   it took, though the taken array stays reachable. *)
let test_consumer_memory () =
  let n = 1 lsl 16 in
  let bytes = 4 * n in
  let make () = on_mem [| n |] (Array.init n Float.of_int) in
  let increment x =
    C.with_ ~by:"test.call" [ Any (Nx.donate x) ] (fun c ->
        match C.take c 0 ~piece:0 D.Float32 (layout_of n) with
        | Some a ->
            let ys = Array.map (fun v -> v +. 1.) (A.to_array a) in
            A.transfer ~src:(A.of_array D.Float32 [| n |] ys) ~dst:a;
            Some (Nx.Repr.unsafe_of_array Mem.v a)
        | None -> None)
  in
  let y, grew = grown make increment in
  in_place ~msg:"taken" ~bytes grew;
  equal ~msg:"its elements" (array float_exact)
    (Array.init n (fun k -> Float.of_int k +. 1.))
    (elements (Option.get y));
  let freed f =
    (try f (make ()) with Exit -> ());
    let x = make () in
    let before = settled () in
    (try f x with Exit -> ());
    let freed = before - settled () in
    ignore (Sys.opaque_identity x);
    freed
  in
  at_least ~msg:"a donor's memory returns at the end, its donor reachable"
    int ~than:bytes
    (freed (fun x ->
         C.with_ ~by:"test.call" [ Any (Nx.donate x) ] (fun _ -> ())));
  at_least ~msg:"and when the consumer raises" int ~than:bytes
    (freed (fun x ->
         C.with_ ~by:"test.call" [ Any (Nx.donate x) ] (fun _ -> raise Exit)));
  let kept = ref None in
  at_least ~msg:"the memory it took, when the consumer raises" int ~than:bytes
    (freed (fun x ->
         C.with_ ~by:"test.call" [ Any (Nx.donate x) ] (fun c ->
             kept := C.take c 0 ~piece:0 D.Float32 (layout_of n);
             raise Exit)));
  ignore (require_some ~msg:"it took the memory" !kept);
  ignore (Sys.opaque_identity !kept)

(* A consumer that ends returns the memory of every handle it claimed, in
   either order of its operands: the donor's, which a view passed on reads,
   and a copy's, which a movement made. Every value stays reachable across
   the count, so no collection returns either. *)
let test_consumer_frees_every_handle =
  let k = 256 in
  let bytes = 4 * k * k in
  cases "a consumer frees the memory of every handle it claimed"
    ~id:(function
      | true -> "a copy, then a view" | false -> "a view, then a copy")
    [ true; false ]
    (fun copy_first ->
      let freed () =
        let x = on_mem [| k; k |] (Array.init (k * k) Float.of_int) in
        let h = Nx.donate x in
        let view = Nx.reshape [| k * k |] h in
        (* A reshape of a transpose copies. *)
        let copy = Nx.reshape [| k * k |] (Nx.transpose h) in
        let before = settled () in
        C.with_ ~by:"test.call"
          (if copy_first then [ Any copy; Any view ] else [ Any view; Any copy ])
          ignore;
        let freed = before - settled () in
        ignore (Sys.opaque_identity (x, h, view, copy));
        freed
      in
      ignore (freed ());
      at_least ~msg:"the donor's memory and the copy's" int ~than:(2 * bytes)
        (freed ()))

(* Handles on nx.gated, whose kernels decline additions and comparisons and let
   a call of another domain run inside a kernel call ([meanwhile]): declines
   consume handles, and calls on two domains race for them. *)
module On_gate = struct
  (* Counting nx.cpu, declining every [Add] and [Less], alone or in a map. A
     call first runs what its domain left [pending], once: a call another domain
     makes after the operation checked its operands and before its kernel reads
     them or declines. *)
  module Gated = struct
    include Nx_support.Counting

    let name = "nx.gated"
    let pending = Domain.DLS.new_key (fun () -> None)

    let first () =
      match Domain.DLS.get pending with
      | None -> ()
      | Some f ->
          Domain.DLS.set pending None;
          f ()

    let declined : Nx_kernel.Prog.node -> bool = function
      | Op2 ((Binary Add | Compare Less), _, _) -> true
      | _ -> false

    let contract ~batch ~contracting ~segments ~acc ~dst ~init a b =
      first ();
      Nx_support.Counting.contract ~batch ~contracting ~segments ~acc ~dst ~init
        a b

    let map (prog : Nx_kernel.Prog.t) ~dsts loads =
      first ();
      if Iarray.exists declined prog.nodes then A.Declined
      else Nx_support.Counting.map prog ~dsts loads
  end

  module Gate = (val Nx.devices ~kernels:(module Gated) [ Nx_support.memory 1 ])

  (* [xs] of shape [s] on the host, over an array of its own. *)
  let on_host s xs =
    Nx.Repr.of_array Nx.Host.v (A.of_array D.Float32 (Iarray.of_array s) xs)

  (* [f ()] with [g] run on another domain inside its first call into nx.gated:
     after [f]'s operation checked its operands, before its kernel reads
     them. *)
  let meanwhile g f =
    let other () = Domain.join (Domain.spawn g) in
    Domain.DLS.set Gated.pending (Some other);
    Fun.protect ~finally:(fun () -> Domain.DLS.set Gated.pending None) f

  (* Donations on nx.gated: donated values, their handles, views and copies of
     handles, sums and comparisons that decline, on the fast path and off it,
     and a product and a sum that consume. A value dies at its donation. A
     handle is for one use: a view of a handle reads the same memory, a copy
     memory of its own. An operation whose checks pass consumes its handles'
     memory, taking it for its result or freeing it when it ends, whether it
     computes or declines, and a later use of a handle over that memory reads
     its elements or raises naming the operation. A refusal by the checks
     consumes nothing. A call made on another domain while a decline holds a
     handle is held there deterministically ([meanwhile]). *)

  (* Memory a handle reads: what it may be, live ([None]) or gone to a named
     operation. A handle is for one use: after an operation consumed it, a later
     use reads its elements or raises naming that operation. *)
  type memory = { mutable states : string option list }
  type donor = { xs : float array; mutable donated : bool; mem : memory }

  (* A handle reads its donor's elements in [order], over [m]. *)
  type handle = { x : donor; order : int array; m : memory }

  let donor = abstract "x"
  let handle = abstract "h"

  let fours =
    Gen.with_pp
      (fun ppf a ->
        Format.fprintf ppf "[%s]"
          (String.concat "; " (Array.to_list (Array.map string_of_float a))))
      (Gen.array ~size:(Gen.int_range 4 4) (Gen.of_list [ 0.; 1.; -2.; 3.5 ]))

  let on_gate xs = Nx.place Gate.on (on_host [| 4 |] xs)
  let twos () = on_gate (Array.make 4 2.)

  (* Twos that a handle beside them broadcasts to. *)
  let wide_twos () = Nx.place Gate.on (on_host [| 2; 4 |] (Array.make 8 2.))

  (* Computed, so a consumer may write into its memory. *)
  let make_sys xs = Nx.mul (on_gate xs) (on_gate (Array.make 4 1.))
  let live () = { states = [ None ] }
  let make_ref xs = { xs; donated = false; mem = live () }

  (* What a refusal says: a decline, a donated value, or the operation that took
     a handle's memory. *)
  let named m =
    let has s i =
      i + String.length s <= String.length m
      && String.sub m i (String.length s) = s
    in
    let rec find s i =
      if i > String.length m then None
      else if has s i then Some i
      else find s (i + 1)
    in
    (* As an operand's check says it, or a kernel's refusal of a consumed
       buffer, which lists the operands after. *)
    let mark = "donated to " in
    match find mark 0 with
    | Some i ->
        let i = i + String.length mark in
        let j = Option.value (find " (" i) ~default:(String.length m) in
        String.sub m i (j - i)
    | None ->
        if Option.is_some (find "does not compute" 0) then "declined"
        else if String.ends_with ~suffix:"was donated" m then "donated"
        else "refused: " ^ m

  let outcome f =
    match f () with
    | ys -> Ok ys
    | exception Invalid_argument m -> Error (named m)

  let outcomes = result (array float_exact) string
  let elements_of h = Array.map (fun i -> h.x.xs.(i)) h.order
  let free m = List.mem None m.states
  let union a b = List.sort_uniq compare (a @ b)

  (* [h]'s memory possibly live. *)
  let lives h = if not (free h.m) then fail "a dead handle lives"

  (* A call [by] on [h] that raised naming [e], the operation that took its
     memory. *)
  let lost by e h =
    if not (List.mem (Some e) h.m.states) then fail (by ^ " raised naming " ^ e);
    h.m.states <- [ Some e ]

  (* [h]'s memory consumed by [by], which met it live: gone to [by], or still
     there. *)
  let consumed by h = h.m.states <- union [ Some by; None ] h.m.states

  let donate_ref x =
    if x.donated then invalid_arg "donated";
    x.donated <- true;
    { x; order = [| 0; 1; 2; 3 |]; m = x.mem }

  (* A movement passes on a handle reading [order] of [h], over [m]. *)
  let moved order m h =
    if not (free h.m) then invalid_arg "dead";
    { x = h.x; order = Array.map (fun i -> h.order.(i)) order; m = m h }

  (* Whether no operation consumed [h]'s memory. *)
  let unused h = h.m.states = [ None ]
  let view_ref = moved [| 0; 1; 2; 3 |] (fun h -> h.m)
  let view_sys h = Nx.reshape [| 4 |] (Nx.reshape [| 2; 2 |] h)

  (* A reshape of a transpose copies, into memory of its own. *)
  let copy_ref = moved [| 0; 2; 1; 3 |] (fun _ -> live ())
  let copy_sys h = Nx.reshape [| 4 |] (Nx.transpose (Nx.reshape [| 2; 2 |] h))

  (* A decline by [by] of [h], then [h] seen dead or alive ([after]): the
     decline consumes [h]'s memory, naming [by]. *)
  let declined by h = function
    | Error e -> raise e
    | Ok (Ok _, _) -> fail (by ^ " computed what its kernels decline")
    | Ok (Error "declined", after) ->
        lives h;
        consumed by h;
        if not (List.mem after h.m.states) then
          fail (by ^ ": a declined handle seen otherwise after")
    | Ok (Error e, after) ->
        lost by e h;
        if after <> Some e then
          fail (by ^ ": a dead handle seen otherwise after")

  (* [f h], then [h] seen dead or alive: [Nx.donate] of a handle raises where
     its memory went. *)
  let then_seen f h =
    let out = outcome (fun () -> elements (f h)) in
    let after =
      match Nx.donate h with
      | _ -> None
      | exception Invalid_argument m -> Some (named m)
    in
    (out, after)

  let seen_outcomes = Windtrap.pair outcomes (option string)
  let add_sys = then_seen (fun h -> Nx.add h (twos ()))
  let less_sys = then_seen (fun h -> Nx.cast D.Float32 (Nx.less h (twos ())))

  (* Beside a scalar broadcast to its shape. *)
  let add_scalar_sys = then_seen (fun h -> Nx.add h (Nx.scalar_like h 2.))

  let less_scalar_sys =
    then_seen (fun h -> Nx.cast D.Float32 (Nx.less h (Nx.scalar_like h 2.)))

  (* A kind refusing [h]'s dtype, on the fast path, where its result would fit
     [h]'s memory: it consumes nothing. *)
  let and_ref h = function
    | Error e -> raise e
    | Ok (Ok _, _) -> fail "Nx.bitwise_and computed floats"
    | Ok (Error e, after) ->
        equal string
          "refused: Nx.bitwise_and: And does not take float32, float32" e;
        cover "a live handle refused by dtype" (free h.m);
        if free h.m then consumed "Nx.bitwise_and" h;
        if not (List.mem after h.m.states) then
          fail "Nx.bitwise_and: a handle seen otherwise after"

  let and_sys = then_seen (fun h -> Nx.bitwise_and h (twos ()))

  (* Broadcast beside wider twos: no result fits the handle's memory. *)
  let add_wide_sys = then_seen (fun h -> Nx.add h (wide_twos ()))

  let less_wide_sys =
    then_seen (fun h -> Nx.cast D.Float32 (Nx.less h (wide_twos ())))

  let and_wide_sys = then_seen (fun h -> Nx.bitwise_and h (wide_twos ()))

  (* Broadcast, a dead handle raises naming its consumer before the kind's
     refusal: the call checks its operands before it broadcasts them. *)
  let and_wide_ref h = function
    | Ok (Error e, _) when List.mem (Some e) h.m.states ->
        lost "Nx.bitwise_and" e h
    | out -> and_ref h out

  (* A consumer [by] of [h] whose result's elements are [f]'s, leaving its
     memory as [after] says. *)
  let consumer after by f h = function
    | Error e -> raise e
    | Ok (Ok ys) ->
        if not (free h.m) then fail (by ^ " read a dead handle");
        equal (array float_exact) (f (elements_of h)) ys;
        after by h
    | Ok (Error e) -> lost by e h

  let double = Array.map (fun v -> v *. 2.)
  let total ys = [| Array.fold_left ( +. ) 0. ys |]
  let mul_ref = consumer consumed "Nx.mul" double
  let mul_sys h = outcome (fun () -> elements (Nx.mul h (twos ())))

  let mul_wide_ref =
    consumer consumed "Nx.mul" (fun ys ->
        let doubled = double ys in
        Array.append doubled doubled)

  let mul_wide_sys h = outcome (fun () -> elements (Nx.mul h (wide_twos ())))
  let sum_ref = consumer consumed "Nx.sum" total
  let sum_sys h = outcome (fun () -> elements (Nx.sum h))

  (* A read of a donor: its elements until its donation, then a refusal; one
     that met its memory taken names the operation that took it. *)
  let read_ref x = function
    | Error e -> raise e
    | Ok (Ok ys) ->
        if x.donated then fail "a donated value read";
        equal outcomes (Ok x.xs) (Ok ys)
    | Ok (Error "donated") -> if not x.donated then fail "a live value refused"
    | Ok (Error e) ->
        if not (List.mem (Some e) x.mem.states) then
          fail ("a read raised naming " ^ e)

  let read_sys x = outcome (fun () -> elements x)

  (* A decline [by] of [h] that runs [inner] on another domain meanwhile, whose
     outcome [met] is [None] where the decline raised before its kernel. A sum
     that may write over [h] ([takes]) may take its memory before its kernel
     runs, so a call meanwhile over that memory may lose to it. *)
  let during ~takes by inner h = function
    | Error e -> raise e
    | Ok (((out, after) as seen), met) -> (
        match met with
        | Some r ->
            if not (free h.m) then
              fail (by ^ " ran a call meanwhile though refused");
            if takes then consumed by h;
            inner r;
            if out <> Error "declined" then
              fail (by ^ " computed what its kernels decline");
            consumed by h;
            if not (List.mem after h.m.states) then
              fail (by ^ ": a handle seen otherwise after")
        | None ->
            if h.m.states = [ None ] then fail (by ^ ": nothing ran meanwhile");
            declined by h (Ok seen))

  (* [f h], then [h] seen, with [g] run on another domain meanwhile. *)
  let while_sys f g h =
    let met = ref None in
    let out = meanwhile (fun () -> met := Some (g ())) (fun () -> f h) in
    (out, !met)

  let add_while_mul =
    command "add, meanwhile mul"
      (handle ^-> handle
      ^-> judges (Windtrap.pair seen_outcomes (option outcomes)))
      (fun h h' -> during ~takes:true "Nx.add" (fun r -> mul_ref h' (Ok r)) h)
      (fun h h' -> while_sys add_sys (fun () -> mul_sys h') h)

  let less_while_mul =
    command "less, meanwhile mul"
      (handle ^-> handle
      ^-> judges (Windtrap.pair seen_outcomes (option outcomes)))
      (fun h h' ->
        during ~takes:false "Nx.less"
          (fun r ->
            cover "a call takes memory a decline in flight reads"
              (h.m == h'.m && Result.is_ok r);
            mul_ref h' (Ok r))
          h)
      (fun h h' -> while_sys less_sys (fun () -> mul_sys h') h)

  let donations =
    [
      command "make" (fours @-> makes donor) make_ref make_sys;
      command "donate" (donor ^-> makes handle) donate_ref Nx.donate;
      (* A movement makes a handle of one that surely lives. *)
      command "view" ~pre:unused (handle ^-> makes handle) view_ref view_sys;
      command "copy" ~pre:unused (handle ^-> makes handle) copy_ref copy_sys;
      command "add"
        (handle ^-> judges seen_outcomes)
        (declined "Nx.add") add_sys;
      command "add beside a scalar"
        (handle ^-> judges seen_outcomes)
        (declined "Nx.add") add_scalar_sys;
      command "less"
        (handle ^-> judges seen_outcomes)
        (declined "Nx.less") less_sys;
      command "less beside a scalar"
        (handle ^-> judges seen_outcomes)
        (declined "Nx.less") less_scalar_sys;
      command "bitwise_and" (handle ^-> judges seen_outcomes) and_ref and_sys;
      command "add broadcast"
        (handle ^-> judges seen_outcomes)
        (declined "Nx.add") add_wide_sys;
      command "less broadcast"
        (handle ^-> judges seen_outcomes)
        (declined "Nx.less") less_wide_sys;
      command "bitwise_and broadcast"
        (handle ^-> judges seen_outcomes)
        and_wide_ref and_wide_sys;
      command "mul" (handle ^-> judges outcomes) mul_ref mul_sys;
      command "mul broadcast"
        (handle ^-> judges outcomes)
        mul_wide_ref mul_wide_sys;
      command "sum" (handle ^-> judges outcomes) sum_ref sum_sys;
      command "read" (donor ^-> judges outcomes) read_ref read_sys;
      add_while_mul;
      less_while_mul;
    ]

  (* On two domains a decline consumes its handle's memory, as in sequence. *)
  let raced_decline by h = function
    | Error e -> raise e
    | Ok (Ok _) -> fail (by ^ " computed what its kernels decline")
    | Ok (Error "declined") ->
        if not (free h.m) then fail (by ^ " read a dead handle");
        consumed by h
    | Ok (Error e) -> lost by e h

  let raced_sys f h = outcome (fun () -> elements (f h))

  (* A movement on two domains: it reads [h] live, consuming nothing, or raises
     naming the consumer that took its memory. *)
  let raced_moved h = function
    | Error e -> raise e
    | Ok (Ok _) -> if not (free h.m) then fail "Nx.reshape read a dead handle"
    | Ok (Error e) -> lost "Nx.reshape" e h

  (* The movement's handle, which no command reads. *)
  let moved_sys f h =
    outcome (fun () ->
        ignore (f h);
        [||])

  let raced =
    [
      command "make" (fours @-> makes donor) make_ref make_sys;
      command "donate" (donor ^-> makes handle) donate_ref Nx.donate;
      command "view racing"
        (handle ^-> judges outcomes)
        raced_moved (moved_sys view_sys);
      command "copy racing"
        (handle ^-> judges outcomes)
        raced_moved (moved_sys copy_sys);
      command "add"
        (handle ^-> judges outcomes)
        (raced_decline "Nx.add")
        (raced_sys (fun h -> Nx.add h (twos ())));
      command "add beside a scalar"
        (handle ^-> judges outcomes)
        (raced_decline "Nx.add")
        (raced_sys (fun h -> Nx.add h (Nx.scalar_like h 2.)));
      command "less"
        (handle ^-> judges outcomes)
        (raced_decline "Nx.less")
        (raced_sys (fun h -> Nx.cast D.Float32 (Nx.less h (twos ()))));
      command "less beside a scalar"
        (handle ^-> judges outcomes)
        (raced_decline "Nx.less")
        (raced_sys (fun h ->
             Nx.cast D.Float32 (Nx.less h (Nx.scalar_like h 2.))));
      command "mul"
        (handle ^-> judges outcomes)
        (consumer consumed "Nx.mul" double)
        mul_sys;
      command "sum"
        (handle ^-> judges outcomes)
        (consumer consumed "Nx.sum" total)
        sum_sys;
      command "read" (donor ^-> judges outcomes) read_ref read_sys;
    ]

  (* [f ()]: the elements [expected], or a raise naming [by] and the consumer
     [consumer] that took the memory, "donated" for a value. *)
  let read_or_named ~consumer ~by expected f =
    match f () with
    | ys -> equal ~msg:(by ^ ": the elements") (array float_exact) expected ys
    | exception Invalid_argument m ->
        let n = Stdlib.min (String.length m) (String.length by) in
        equal ~msg:m
          (Windtrap.pair string string)
          (by, consumer)
          (String.sub m 0 n, named m)

  (* A call that checked a handle live, and whose kernel then meets its memory
     consumed by an operation on another domain, reads the elements or raises
     naming that operation: one whose result cannot take the memory, through a
     movement's copy of a handle, and where the operation computed into fresh
     memory and freed the handle's. *)
  let test_raced_read_names () =
    let consume h = ignore (Nx.mul h (twos ())) in
    let raced by expected f =
      let h = Nx.donate (make_sys [| 1.; 2.; 3.; 4. |]) in
      read_or_named ~consumer:"Nx.mul" ~by expected (fun () ->
          meanwhile (fun () -> consume h) (fun () -> elements (f h)))
    in
    raced "Nx.cast" [| 1.; 2.; 3.; 4. |] (fun h -> Nx.cast D.Float64 h);
    raced "Nx.mul" [| 2.; 4.; 6.; 8.; 2.; 4.; 6.; 8. |] (fun h ->
        Nx.mul h (wide_twos ()));
    raced "Nx.reshape" [| 1.; 3.; 2.; 4. |] copy_sys;
    let h = Nx.donate (make_sys [| 1.; 2.; 3.; 4. |]) in
    read_or_named ~consumer:"Nx.sum" ~by:"Nx.cast" [| 1.; 2.; 3.; 4. |]
      (fun () ->
        meanwhile
          (fun () -> ignore (Nx.sum h))
          (fun () -> elements (Nx.cast D.Float64 h)))

  (* A call on live values, one of which an operation on another domain donates
     and consumes after the call checked it and before its kernel reads it,
     reads the elements or raises naming that operation: on each fast path,
     beside a handle, and in a contraction. A function of several operations
     whose later operation checks the value after the donation may raise saying
     it was donated. *)
  let raced_live =
    let consume x = ignore (Nx.mul (Nx.donate x) (twos ())) in
    let fresh () = make_sys [| 1.; 2.; 3.; 4. |] in
    (* [f c h t x]: a mask [c] of [true; false; true; false], a handle [h] and a
       value [x] of [1; 2; 3; 4], twos [t], made before the call; its result's
       elements are [expected], its refusal names [by], then the consumer or
       "donated". *)
    let row name by consumer expected f = (name, by, consumer, expected, f) in
    cases
      "a call whose live operand another domain donates meanwhile reads it or \
       raises"
      ~id:(fun (name, _, _, _, _) -> name)
      [
        row "a product" "Nx.mul" "Nx.mul" [| 2.; 4.; 6.; 8. |] (fun _ _ t x ->
            Nx.mul x t);
        row "a product beside a handle" "Nx.mul" "Nx.mul" [| 1.; 4.; 9.; 16. |]
          (fun _ h _ x -> Nx.mul h x);
        row "a selection" "Nx.where" "Nx.mul" [| 1.; 2.; 3.; 2. |]
          (fun c _ t x -> Nx.where c x t);
        row "a selection beside a handle" "Nx.where" "Nx.mul"
          [| 1.; 2.; 3.; 4. |] (fun c h _ x -> Nx.where c h x);
        row "a contraction" "Nx.contract" "Nx.mul" [| 20. |] (fun _ _ t x ->
            Nx.contract Nx.float32 (Nx.Pattern.v "i, i -> | i") x t);
        (* The einsum multiplies its first two operands first, and its second
           operation checks [x] after the donation. *)
        row "a later operation of an einsum" "Nx.einsum" "donated"
          [| 4.; 8.; 12.; 16. |] (fun _ _ t x ->
            Nx.einsum (Nx.Pattern.v "i, i, i -> i") [ t; t; x ]);
      ]
      (fun (_, by, consumer, expected, f) ->
        let c = Nx.equal (twos ()) (on_gate [| 2.; 0.; 2.; 0. |]) in
        let h = Nx.donate (fresh ()) and t = twos () and x = fresh () in
        read_or_named ~consumer ~by expected (fun () ->
            meanwhile (fun () -> consume x) (fun () -> elements (f c h t x))))

  (* A call that broadcasts a handle and declines consumes its memory: the
     broadcast passed on a new handle over it. One that its checks refuse for a
     handle another domain's consumer took consumes nothing: the checks come
     before the call reads any memory. *)
  let at s xs = Nx.place Gate.on (on_host s xs)
  let computed s xs = Nx.mul (at s xs) (at s (Array.make (Array.length xs) 1.))
  let ones_to_four = [| 1.; 2.; 3.; 4. |]

  let declined_broadcast =
    test
      "a handle a comparison broadcast and declined reads as it was or names it"
      (fun () ->
        let h = Nx.donate (computed [| 4 |] ones_to_four) in
        let t = at [| 2; 4 |] (Array.make 8 2.) in
        invalid ~sub:"Nx.less: " (fun () -> Nx.less h t);
        mem ~msg:"the handle" outcomes
          (outcome (fun () -> elements h))
          [ Ok ones_to_four; Error "Nx.less" ])

  (* [g ()] on another domain while [Nx.add hy t] holds [hy] inside its kernel,
     which declines: [g]'s outcome. *)
  let during_add hy g =
    let t = at (Nx.shape hy) (Array.make 4 2.) in
    let met = ref None in
    invalid ~sub:"Nx.add: " (fun () ->
        meanwhile (fun () -> met := Some (outcome g)) (fun () -> Nx.add hy t));
    Option.get !met

  let refused_second =
    test "a product whose second handle a decline in flight holds raises"
      (fun () ->
        (* The sum took [hy]'s memory before its kernel, so the product checks
           [hy'] dead before it reads [hx]. *)
        let hx = Nx.donate (computed [| 4 |] ones_to_four) in
        let hy = Nx.donate (computed [| 4 |] ones_to_four) in
        let hy' = Nx.reshape [| 4 |] (Nx.reshape [| 2; 2 |] hy) in
        equal outcomes (Error "Nx.add")
          (during_add hy (fun () -> elements (Nx.mul hx hy')));
        either ~msg:"the first handle after the refusal" (array float_exact)
          ~by:[ "Nx.mul" ] ones_to_four (fun () -> elements (Nx.copy hx)))

  (* Two calls on two domains take one pair of handles in opposite orders. Each
     reads the elements as they were or raises naming the other: a consumer that
     holds the first while an operation on another domain reads both, and an
     operation that holds the second inside its kernel while a consumer on
     another domain reads both. *)
  let opposite_orders =
    let pair () =
      ( Nx.donate (make_sys [| 1.; 2.; 3.; 4. |]),
        Nx.donate (make_sys [| 4.; 3.; 2.; 1. |]) )
    in
    let module C = Nx.Prim.Consumer in
    (* [h1 - h2] by a consumer that takes [h1]'s memory, then runs [inside]. *)
    let consumer ~inside h1 h2 =
      outcome (fun () ->
          C.with_ ~by:"test.call" [ Any h1; Any h2 ] (fun c ->
              let a =
                require_some ~msg:"the consumer took h1"
                  (C.take c 0 ~piece:0 D.Float32 (A.Layout.contiguous [| 4 |]))
              in
              inside ();
              let b = A.to_array (A.expect D.Float32 (C.arrays c 1).(0)) in
              Array.mapi (fun k v -> A.get a [| k |] -. v) b))
    in
    let first = [| -3.; -1.; 1.; 3. |] and second = [| 3.; 1.; -1.; -3. |] in
    let either_of ~msg expected other r =
      mem ~msg outcomes r [ Ok expected; Error other ]
    in
    cases
      "two calls taking one pair of handles in opposite orders read or raise"
      ~id:Fun.id
      [ "a consumer holds the first"; "an operation holds the second" ]
      (function
      | "a consumer holds the first" ->
          let h1, h2 = pair () in
          let other = ref (Ok [||]) in
          let inside () =
            other :=
              Domain.join
                (Domain.spawn (fun () ->
                     outcome (fun () -> elements (Nx.sub h2 h1))))
          in
          let mine = consumer ~inside h1 h2 in
          either_of ~msg:"the consumer" first "Nx.sub" mine;
          either_of ~msg:"the operation" second "test.call" !other
      | _ ->
          let h1, h2 = pair () in
          let mine = ref (Ok [||]) in
          let other =
            outcome (fun () ->
                meanwhile
                  (fun () -> mine := consumer ~inside:ignore h1 h2)
                  (fun () -> elements (Nx.sub h2 h1)))
          in
          either_of ~msg:"the operation" second "test.call" other;
          either_of ~msg:"the consumer" first "Nx.sub" !mine)
end

(* Copy: float32 operands drawn as their bits (a NaN's payload included), laid
   out plainly, transposed, at an offset or broadcast, of shapes with extents of
   0 to 3. *)
type layout = Plain | Transposed | Offset | Broadcast

let layout_name = function
  | Plain -> "plain"
  | Transposed -> "transposed"
  | Offset -> "offset"
  | Broadcast -> "broadcast"

let copy_case =
  let open Gen in
  with_pp
    (fun ppf (s, l, bits) ->
      Format.fprintf ppf "%s [%s] of [%s]" (layout_name l)
        (String.concat "; " (Array.to_list (Array.map string_of_int s)))
        (String.concat "; " (Array.to_list (Array.map Int32.to_string bits))))
    (let* l =
       of_list
         ~pp:(fun ppf l -> Format.pp_print_string ppf (layout_name l))
         [ Plain; Transposed; Offset; Broadcast ]
     in
     (* A transpose strides two axes or more, and a broadcast repeats one
        element: their extents are positive. *)
     let* rank =
       match l with
       | Plain | Offset -> int_range 0 3
       | Transposed -> int_range 2 3
       | Broadcast -> int_range 1 3
     in
     let extent =
       match l with
       | Plain | Offset -> frequency [ (1, constant 0); (2, int_range 1 3) ]
       | Transposed | Broadcast -> int_range 1 3
     in
     let* s = array ~size:(constant rank) extent in
     let+ bits = array ~size:(constant (Array.fold_left ( * ) 1 s)) int32 in
     (s, l, bits))

(* [bits] in C order as float32, a host value of shape [s] in memory of its
   own. *)
let of_bits s bits = Nx.bitcast f32 (Nx.create Nx.int32 s bits)

(* The value [l] lays out, and its elements' bits in C order. *)
let laid s l bits =
  let n = Array.length bits in
  match l with
  | Plain -> (of_bits s bits, bits)
  | Transposed ->
      let r = Array.length s in
      let t = Array.init r (fun a -> s.(r - 1 - a)) in
      let x = Nx.transpose (of_bits t bits) in
      (* Element [i] of [x] in C order is [t]'s at the reversed index. *)
      let at k =
        let idx = Nx_support.index s k in
        let flat = ref 0 in
        for a = r - 1 downto 0 do
          flat := (!flat * s.(a)) + idx.(a)
        done;
        bits.(!flat)
      in
      (x, Array.init n at)
  | Offset ->
      let first = if n = 0 then 0l else bits.(0) in
      let padded = of_bits [| n + 1 |] (Array.append [| first |] bits) in
      (Nx.reshape s (Nx.slice [ Nx.R (1, n + 1) ] padded), bits)
  | Broadcast ->
      if n = 0 then (of_bits s bits, bits)
      else
        (Nx.broadcast_to s (of_bits [||] [| bits.(0) |]), Array.make n bits.(0))

let law_copy (s, l, bits) =
  let x, expected = laid s l bits in
  cover "no element" (Array.length bits = 0);
  cover "a strided operand"
    (l = Transposed && Array.length s >= 2 && Array.length bits > 1);
  cover "a broadcast operand" (l = Broadcast && Array.length bits > 1);
  let y = Nx.copy x in
  equal ~msg:"the bits" (array int32) expected
    (Nx.to_array (Nx.bitcast Nx.int32 y));
  let own a = Nx.Repr.read ~by:"test" a A.buffer in
  satisfies ~msg:"the copy's memory" ~claim:"apart from the operand's" pass
    (fun () -> not (Rig.Buffer.overlaps (own x) (own y)))
    ()

let () =
  exit
    (run "nx donate"
       [
         group "donate"
           [
             test "a later use of a donated value raises saying it was donated"
               test_dies_at_the_donation;
             test "a donated value's shape, dtype and placement still answer"
               test_still_answers;
             test "a second donation raises" test_donated_twice;
             test "a donated value ends whatever its handle meets"
               test_dies_on_every_path;
             test "a view made before the donation lives on" test_view_lives;
             test "a donated creation ends" test_creation_dies;
             test "a value whose shards lie in one allocation ends"
               test_shards_of_one_allocation;
             test "a value of no elements donated to a place is its result"
               test_empty_placed;
             test_refusals;
             test_dead_names;
             test "a donor beside its own handle raises naming the call"
               test_beside_elsewhere;
             test "a call that keeps none of a dead operand raises"
               test_none_kept;
           ];
         group "handles"
           [
             law_one_donor_twice;
             law_moved_twice;
             test "a movement passes the handle on" test_passed_on;
             test "a bitcast passes the handle on" test_bitcast_passed_on;
             test "a value sharing the memory keeps its elements"
               test_sharer_keeps;
             test "a handle ends naming the function the user called"
               test_dies_at_the_call;
             test_donated;
             test "a set refused for its value's count consumes the mask alone"
               test_set_count_refused;
             test "a function of several operations reads its handles shared"
               test_several_reads;
             test "a sampler reads its key's handle shared" test_key_lent;
             test "an interpretation reads a handle shared" test_lent;
             test "the arrays a rule kept keep their elements" test_kept_by_rule;
             test "a consumer inside a composite leaves its reads alone"
               test_inside_composite;
             test "a captured handle reads as it was" test_captured;
             test "two values a call gives back over one handle stay apart"
               test_given_back_twice;
             stateful "donated values and handles across calls" lives;
           ];
         group "reuse"
           [
             test "a value that owns its memory is written in place"
               test_made_in_place;
             prop
               "a result moved from what its operation computed is written in \
                place"
               computed_case law_moved_in_place;
             test "set writes into a donated target" test_set_in_place;
             test "scatter writes into a donated target" test_scatter_in_place;
             test "contract writes into a donated init" test_init_in_place;
             test "a handle a view passes on is written in place"
               test_view_in_place;
             test "where writes into a donated value operand"
               test_where_in_place;
             test "a value on one device is written in place beside others"
               test_beside_in_place;
             test "a value cut across devices is written in place on each"
               test_cut_in_place;
             test
               "a result moved from what a cut value computed is written in \
                place on each device"
               test_cut_moved_in_place;
             test "a value read by Repr.read is still written in place"
               test_read_in_place;
             test "a donation during Repr.read computes into fresh memory"
               test_read_donated_inside;
             test "a strided operand computes into fresh memory"
               test_strided_copied;
             test "a broadcast operand computes into fresh memory"
               test_broadcast_copied;
             test "an undonated or shared operand keeps its elements" test_kept;
             test "an operation may read one handle twice" test_donor_beside;
             test "a donation after a gather moved its positions"
               test_after_moved_positions;
             test
               "an eager call beside an Extent on another domain frees its \
                donor"
               test_extent_elsewhere;
             law_scatter_bits;
             law_init_bits;
           ];
         group "declines"
           [
             test "a declining operation returns its handles' memory"
               test_declined_frees;
             On_gate.declined_broadcast;
             stateful ~count:150 "a handle lives until an operation consumes it"
               On_gate.donations;
           ];
         group "several domains"
           [
             test
               "a donation on another domain during Repr.read computes into \
                fresh memory"
               test_read_donated_across;
             test "a read racing a consumer reads the elements or names it"
               On_gate.test_raced_read_names;
             On_gate.raced_live;
             On_gate.refused_second;
             On_gate.opposite_orders;
             stateful ~domains:2 "handles declined and consumed on two domains"
               On_gate.raced;
             (* About one program in ten calls a pair consumer on two free
                handles (10.3% mean at a load of 3, 10.8% with eight copies
                running; 6.3% to 7.3% on the worst seeds): 300 programs miss it
                with probability 2e-14 at the mean. *)
             stateful ~domains:2 ~count:300 ~steps:10
               "reads, consumers and handles taken on two domains" commands;
           ];
         group "copy"
           [
             prop
               ~examples:[ ([| 2; 0 |], Plain, [||]) ]
               "a copy holds its operand's bits in memory of its own" copy_case
               law_copy;
           ];
         group "Prim.donated, Prim.dead and Prim.lent"
           [
             test "donated tells a handle, live or not" test_is_handle;
             test "dead tells a cut or traced value's end" test_dead;
             test "several operations read a lent handle" test_prim_lent;
           ];
         group "Consumer"
           [
             test "a consumer frees its handles' memory, naming itself"
               test_consumer_frees;
             test "a consumer checks every operand before it reads"
               test_consumer_checks_first;
             test "a consumer reads its operands' arrays by position"
               test_consumer_refuses;
             test_consumer_no_bytes;
             test "a consumer takes memory nothing else reads"
               test_consumer_takes;
             test "a consumer updates taken memory in place and frees the rest"
               test_consumer_memory;
             test_consumer_frees_every_handle;
             test "a consumer takes a cut handle's memory device by device"
               test_consumer_takes_pieces;
             test "takes answers before a consumer what its take then does"
               test_consumer_would_take;
           ];
       ])
