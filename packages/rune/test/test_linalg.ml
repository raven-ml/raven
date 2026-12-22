(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Matrix routines compiled for this process's host and its software devices:
   nx's own, with eager's bits at every dtype and shape, wherever a program
   holds them, and an error where memory runs out. *)

open Windtrap
module T = Nx.Ptree
module Batch = Rune_support.Batch

let f64 = Nx.float64

(* [x]'s bytes: NaNs and the signs of zeros included. *)
let bytes x =
  Nx.to_array (Nx.bitcast Nx.uint8 (Nx.place Nx.Host.on x))

let same ~msg a b =
  equal ~msg (array int) (Nx.shape a) (Nx.shape b);
  if Nx.numel a > 0 then equal ~msg (array int) (bytes a) (bytes b)

(* [f] compiled has eager's bits. *)
let agrees ~msg f x =
  same ~msg (f x) (Rune_support.Compiled.jit T.(tensor @-> returns tensor) f x)

(* A dtype the routines take, its real and complex dtypes of one precision, and
   its values drawn from a key. *)
type dtype =
  | T : {
      dt : ('v, 's) Nx.dtype;
      re : (float, 'r) Nx.dtype;
      cx : (Complex.t, 'c) Nx.dtype;
      draw : int -> int array -> ('v, 's, Nx.Host.d) Nx.t;
    }
      -> dtype

let dtypes =
  let real dt k s = Nx.Rng.normal ~key:(Nx.Rng.key k) dt s in
  let complex dt re k s =
    Nx.complex dt ~re:(real re k s) ~im:(real re (k + 1) s)
  in
  let f32 = Nx.float32 and c64 = Nx.complex64 and c128 = Nx.complex128 in
  [
    T { dt = f32; re = f32; cx = c64; draw = real f32 };
    T { dt = f64; re = f64; cx = c128; draw = real f64 };
    T { dt = c64; re = f32; cx = c64; draw = complex c64 f32 };
    T { dt = c128; re = f64; cx = c128; draw = complex c128 f64 };
  ]

(* Shapes with no element, one, odd and wide ones, a batch, and orders that
   take blocks and several threads. *)
let squares =
  [
    [| 0; 0 |]; [| 1; 1 |]; [| 5; 5 |]; [| 0; 3; 3 |]; [| 2; 3; 8; 8 |];
    [| 130; 130 |];
  ]

let oblongs = [ [| 3; 0 |]; [| 7; 4 |]; [| 2; 4; 7 |]; [| 130; 70 |] ]

(* [f x] compiled beside others, against eager's bits. *)
let routine ~msg f x =
  Batch.check (Batch.call T.tensor x T.tensor f Fun.id) (fun y ->
      same ~msg (f x) (y ()))

let first (x, _, _) = x
let second (_, x, _) = x
let third (_, _, x) = x

let on_square (T { dt; re; cx; draw }) s =
  let n = s.(Array.length s - 1) in
  let a = draw 3 s in
  let h = Nx.matmul a (Nx.conjugate (Nx.matrix_transpose a)) in
  let h = Nx.add h (Nx.eye dt n) in
  let each (triangle : Nx.triangle) =
    let solve transpose unit_diag =
      let f b = Nx.solve_triangular ~triangle ?transpose ~unit_diag h b in
      routine ~msg:"solve_triangular" f a
    in
    [
      routine ~msg:"cholesky" (Nx.cholesky ~triangle) h;
      routine ~msg:"eigvalsh" (Nx.eigvalsh ~triangle re) h;
      routine ~msg:"eigh's w" (fun x -> fst (Nx.eigh ~triangle re x)) h;
      routine ~msg:"eigh's v" (fun x -> snd (Nx.eigh ~triangle re x)) h;
      solve None false;
      solve (Some Nx.Transpose) true;
      solve (Some Nx.Adjoint) false;
    ]
  in
  List.concat_map each [ Lower; Upper ]
  @ [
      routine ~msg:"a matrix that fails" Nx.cholesky (Nx.neg h);
      routine ~msg:"eigvals" (Nx.eigvals cx) a;
      routine ~msg:"eig's w" (fun x -> fst (Nx.eig cx x)) a;
      routine ~msg:"eig's v" (fun x -> snd (Nx.eig cx x)) a;
    ]

let on_any (T { re; draw; _ }) s =
  let a = draw 5 s in
  let each (factors : Nx.factors) =
    [
      routine ~msg:"qr's q" (fun x -> fst (Nx.qr ~factors x)) a;
      routine ~msg:"qr's r" (fun x -> snd (Nx.qr ~factors x)) a;
      routine ~msg:"svd's u" (fun x -> first (Nx.svd ~factors re x)) a;
      routine ~msg:"svd's s" (fun x -> second (Nx.svd ~factors re x)) a;
      routine ~msg:"svd's vh" (fun x -> third (Nx.svd ~factors re x)) a;
    ]
  in
  [
    routine ~msg:"lu's perm" (fun x -> first (Nx.lu x)) a;
    routine ~msg:"lu's l" (fun x -> second (Nx.lu x)) a;
    routine ~msg:"lu's u" (fun x -> third (Nx.lu x)) a;
    routine ~msg:"svdvals" (Nx.svdvals re) a;
  ]
  @ List.concat_map each [ Reduced; Complete ]

(* A program a dtype and a shape, whose routines are kernels apart. *)
let eager_bits () =
  Rune_support.Compiled.here ();
  List.iter
    (fun dt ->
      List.iter (fun s -> Batch.checks (on_square dt s @ on_any dt s)) squares;
      List.iter (fun s -> Batch.checks (on_any dt s)) oblongs)
    dtypes

(* Inside programs *)

let spd n =
  let a = Nx.Rng.normal ~key:(Nx.Rng.key n) f64 [| 4; n; n |] in
  Nx.add (Nx.matmul a (Nx.matrix_transpose a)) (Nx.eye f64 n)

let in_scan () =
  Rune_support.Compiled.here ();
  let step c a =
    let l = Nx.cholesky (Nx.add a (Nx.mul_s c 0x1p-4)) in
    (Nx.solve_triangular l a, snd (Nx.eigh f64 l))
  in
  let last xs = fst (Rune.scan' step ~init:(Nx.zeros f64 [| 6; 6 |]) xs) in
  let each xs = snd (Rune.scan' step ~init:(Nx.zeros f64 [| 6; 6 |]) xs) in
  agrees ~msg:"the carry" last (spd 6);
  agrees ~msg:"each step's" each (spd 6)

(* Operands no buffer holds as the routine reads them: constants of the
   program, whole, of one element and expanded, and views that start off 16
   bytes, run backwards or across rows. *)
let operands () =
  Rune_support.Compiled.here ();
  let root n x =
    Nx.add (Nx.cholesky (Nx.mul_s (Nx.eye_at (Nx.beside x) f64 n) 4.)) x
  in
  agrees ~msg:"a constant" (root 3) (Nx.zeros f64 [| 3; 3 |]);
  agrees ~msg:"a constant of one element" (root 1) (Nx.zeros f64 [| 1; 1 |]);
  let full x = fst (Nx.eigh f64 (Nx.add_s (Nx.zeros_like x) 2.)) in
  agrees ~msg:"an expanded constant" full (spd 5);
  let a = Nx.Rng.normal ~key:(Nx.Rng.key 7) f64 [| 4; 7; 7 |] in
  let r x = snd (Nx.qr x) in
  let view ~msg f = agrees ~msg (fun a -> r (f a)) a in
  view ~msg:"one matrix" (Nx.slice [ I 1 ]);
  view ~msg:"a block" (Nx.slice [ A; R (1, 6); R (1, 4) ]);
  view ~msg:"a transpose" Nx.matrix_transpose;
  view ~msg:"reversed" Nx.flip;
  let rows xs =
    snd (Rune.scan' (fun c x -> (c, r x)) ~init:(Nx.scalar f64 0.) xs)
  in
  agrees ~msg:"each step's row" rows a;
  let each xs = Rune.vmap' (fun x -> r (Nx.slice [ R (1, 5) ] x)) xs in
  agrees ~msg:"a lane's rows" each a

(* A routine reads its operand where it lies and writes its results apart: a
   carry stays whole while its next value and another routine read it, and so
   does a donated argument, whose memory the result takes. *)
let over_operands () =
  Rune_support.Compiled.here ();
  let step c _ = (snd (Nx.qr c), fst (Nx.eigh f64 c)) in
  let loop a = Rune.scan' step ~init:a (Nx.zeros f64 [| 4 |]) in
  let a = Nx.squeeze (Nx.slice [ I 0 ] (spd 6)) in
  agrees ~msg:"the carry" (fun a -> fst (loop a)) a;
  agrees ~msg:"read beside it" (fun a -> snd (loop a)) a;
  let f = Rune.jit' Nx.cholesky in
  same ~msg:"a donated argument" (Nx.cholesky a) (f (Nx.donate (Nx.copy a)))

let in_cond () =
  Rune_support.Compiled.here ();
  let f a =
    Rune.cond'
      (Nx.greater_s (Nx.sum a) 0.)
      (fun () -> Nx.cholesky a)
      (fun () -> snd (Nx.qr a))
  in
  agrees ~msg:"taken" f (spd 5);
  agrees ~msg:"not taken" f (Nx.neg (spd 5))

let in_vmap () =
  Rune_support.Compiled.here ();
  agrees ~msg:"lanes" (Rune.vmap' (fun a -> Nx.cholesky a)) (spd 5);
  agrees ~msg:"eigh's lanes"
    (Rune.vmap' (fun a -> snd (Nx.eigh f64 a)))
    (spd 5)

(* A gradient's products round as their compiled kernels do, so it is near
   eager's, its routines' results nx's. *)
let in_grad () =
  Rune_support.Compiled.here ();
  let near ~msg f =
    let a = spd 5 in
    let g = Rune.grad' (fun a -> Nx.sum (Nx.square (f a))) in
    equal ~msg
      (array (float 1e-9))
      (Nx.to_array (g a))
      (Nx.to_array
         (Rune_support.Compiled.jit T.(tensor @-> returns tensor) g a))
  in
  near ~msg:"cholesky" Nx.cholesky;
  near ~msg:"eigvalsh" (Nx.eigvalsh f64);
  near ~msg:"qr" (fun a -> snd (Nx.qr a))

(* Devices *)

module One = (val Nx.devices [ Nx_support.memory 1 ])

module Two =
  (val Nx_support.devices [ Nx_support.memory 0; Nx_support.memory 1 ])

let on_software () =
  Rune_support.Compiled.set One.v;
  let a = spd 6 in
  let on p = Nx.place p a in
  let f a = snd (Nx.eigh f64 (Nx.cholesky a)) in
  same ~msg:"one device" (f a) (Rune.jit' f (on One.on));
  same ~msg:"a batch over two" (f a) (Rune.jit' f (on (Two.split ~axis:0)))

(* The entry *)

let failing = Rune_support.Entry.out_of_memory

let sources f =
  let (), ks = Tolk.Compile.kernels (fun () -> ignore (f ())) in
  List.map
    (fun (k : Tolk.Compile.kernel) ->
      let p = Tolk.Codegen.linearize k.ast k.renderer in
      k.renderer.render (Tolk.Ops.src (Tolk.Ops.nth p 1)))
    ks

(* A kernel kept on disk is found by its source: it holds the digest of the
   entry's header, so that a kernel made for another is compiled again, and not
   the entry's address, which each process has its own of. *)
let kept () =
  Rune_support.Compiled.here ();
  let a = spd 5 in
  let call () =
    match Rune.jit' (fun a -> Nx.cholesky a) a with
    | (_ : (float, _, _) Nx.t) -> ()
    | exception Out_of_memory -> ()
  in
  let made () = sources call in
  let address, digest = Nx_cpu.linalg_entry () in
  let under entry = Nx_cpu.with_linalg_entry entry made in
  let own = made () in
  equal (list string) own (under (address, digest));
  equal ~msg:"no address" (list string) own (under (failing (), digest));
  is_true ~msg:"another header" (own <> under (address, "another"))

(* By hand: [raises] lets the exceptions that end a process through. *)
let no_memory () =
  Rune_support.Compiled.here ();
  let _, digest = Nx_cpu.linalg_entry () in
  let a = spd 5 in
  let runs_out ~msg f =
    let call () = Nx.sync (Rune.jit' f a) in
    match Nx_cpu.with_linalg_entry (failing (), digest) call with
    | () -> failf "%s returned" msg
    | exception Out_of_memory -> ()
  in
  runs_out ~msg:"a call" Nx.cholesky;
  let step c a = (c, Nx.cholesky a) in
  runs_out ~msg:"a scan" (fun xs ->
      snd (Rune.scan' step ~init:(Nx.scalar f64 0.) xs))

let () =
  exit
    (run "Linalg"
       [
         test "a routine compiled has eager's bits" eager_bits;
         group "inside"
           [
             test "a scan's step" in_scan;
             test "operands wherever they lie" operands;
             test "a routine over its own operand" over_operands;
             test "a branch" in_cond;
             test "a map" in_vmap;
             test "a gradient" in_grad;
           ];
         test "on software devices" on_software;
         test "a kept kernel is its entry's header's, at any address" kept;
         test "memory that runs out raises" no_memory;
       ])
