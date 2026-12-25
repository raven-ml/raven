# Compilation

`jit s f` is `f` compiled through tolk, raven's compiler. A call traces `f`
over stand-ins of its arguments into a program, keyed by the arguments'
abstract value, and runs the program compiled. The Compilation section of
[`rune.mli`](../lib/rune.mli) and its subsections state the rules.

## Keys

A call retraces exactly when its key is new to the compiled function. The key
holds each array's dtype, shape and placement, so calls whose arrays differ only
in their elements share it:

```ocaml {.run}
#require "rune"
#require "nx"
```

```ocaml {.run}
let traces = ref 0

let affine =
  Rune.jit'
    (fun x ->
      incr traces;
      Nx.Infix.((x *$ 2.) +$ 1.))

let v n = Nx.full Nx.float64 [| n |] (float_of_int n)

let () =
  ignore (affine (v 3));
  ignore (affine (Nx.create Nx.float64 [| 3 |] [| 7.; 8.; 9. |]));
  ignore (affine (v 5))
```

```output
val traces : int ref = {contents = 0}
val affine : (float, '_weak1, '_weak2) Nx.t -> (float, '_weak1, '_weak2) Nx.t =
  <fun>
val v : int -> (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = <fun>
```

```ocaml {.run}
let () = Printf.printf "%d traces\n" !traces
```

```output
2 traces
```

The first two calls share the key `float64 [3]` on the host, whatever their
elements; the third has the shape `[5]`, a new key. With the environment
variable `RUNE_JIT_DEBUG` set to a nonzero integer when rune is
initialised, each retrace prints on standard error how its key differs from
the latest call's (the Keys section).

A program the compiler declines is evaluated eagerly. With
`RUNE_JIT_EVALUATE=0` set when rune is initialised, the call raises instead
and names what the compiler declines. A program that runs a callback is split
around it either way, and each part held to the same (the Evaluated programs
section of [`rune.mli`](../lib/rune.mli)).

## A training step

A compiled training step computes the loss, its gradient and the update in
one program. The parameters are a pair, and the step's signature has one
structure for them and one for its result:

```ocaml {.run}
let params = Nx.Ptree.(pair tensor tensor)

let inputs = Nx.create Nx.float64 [| 4 |] [| 0.; 1.; 2.; 3. |]
let targets = Nx.create Nx.float64 [| 4 |] [| 1.; 3.; 5.; 7. |]

let mse (w, b) =
  let err = Nx.Infix.((w * inputs) + b - targets) in
  Nx.mean Nx.Infix.(err * err)

let step =
  Rune.jit
    Nx.Ptree.(params @-> returns (pair tensor params))
    (fun ((w, b) as p) ->
      let loss, (gw, gb) = Rune.value_and_grad params mse p in
      (loss, (Nx.Infix.(w - (gw *$ 0.1)), Nx.Infix.(b - (gb *$ 0.1)))))

let rec train n p =
  let loss, p = step p in
  if n = 1 then (loss, p) else train (n - 1) p

let loss, (w, b) =
  train 200 (Nx.scalar Nx.float64 0., Nx.scalar Nx.float64 0.)
```

```output
val params :
  (('_weak3, '_weak4, '_weak5) Nx.t * ('_weak6, '_weak7, '_weak5) Nx.t,
   '_weak5)
  Nx.Ptree.t = <abstr>
val inputs : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [4] [0, 1, 2, 3]
val targets : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [4] [1, 3, 5, 7]
val mse :
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t *
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = <fun>
val step :
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t *
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t *
  ((float, Nx.Dtype.float64_elt, Nx.host) Nx.t *
   (float, Nx.Dtype.float64_elt, Nx.host) Nx.t) =
  <fun>
val train :
  int ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t *
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t *
  ((float, Nx.Dtype.float64_elt, Nx.host) Nx.t *
   (float, Nx.Dtype.float64_elt, Nx.host) Nx.t) =
  <fun>
val loss : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [] 2.4461198e-14
val w : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = float64 [] 2.0000001
val b : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = float64 [] 0.99999976
```

```ocaml {.run}
let () = Nx.print loss; Nx.print w; Nx.print b
```

```output
float64 [] 2.4461198e-14
float64 [] 2.0000001
float64 [] 0.99999976
```

The targets are `2x + 1`, so gradient descent on the mean squared error
moves `(w, b)` towards `(2, 1)` and the loss towards `0`. Every call has the
key of two float64 scalars, so `step` traces once and its later calls run
the compiled program.

## Donation

A donated argument gives up its memory to the call, which writes a result
into it where one fits. The donated value dies at the donation, and a later
use raises (the Donation section of [`nx.mli`](../../nx/lib/nx.mli)); the
handle the call consumed raises naming the entry point, here `Rune.jit'`
(the Donation section of [`rune.mli`](../lib/rune.mli)):

```ocaml {.run}
let decay = Rune.jit' (fun w -> Nx.Infix.(w *$ 0.5))

let w = Nx.create Nx.float64 [| 3 |] [| 2.; 4.; 6. |]
let kept = decay w
let h = Nx.donate w
let w' = decay h
```

```output
val decay : (float, '_weak8, '_weak9) Nx.t -> (float, '_weak8, '_weak9) Nx.t =
  <fun>
val w : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = float64 [3] [2, 4, 6]
val kept : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [3] [1, 2, 3]
val h : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = float64 [3] [2, 4, 6]
val w' : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = float64 [3] [1, 2, 3]
```

```ocaml {.run}
let () =
  Nx.print w';
  Printf.printf "equal: %b\n" (Nx.to_array kept = Nx.to_array w');
  let tell x =
    match Nx.to_array x with
    | _ -> print_endline "alive"
    | exception Invalid_argument msg -> print_endline msg
  in
  tell w;
  tell h
```

```output
float64 [3] [1, 2, 3]
equal: true
Nx.to_array: float64 [3] was donated
Nx.to_array: float64 [3] was donated to Rune.jit'
```

A donated call computes to the accuracy an undonated one does (the Numerics
section), and a multiplication is exact, so `w'` equals `kept`. `w` died at
its donation, and the second call took its memory.

## Checks

A check (`Nx.check`) inside a compiled function is computed with the
program, and the first that fails raises its exception as a check does: at
once on the host, at the next wait on another set (the Checks section):

```ocaml {.run}
let checked_log =
  Rune.jit' (fun x ->
      Nx.check Nx.Ptree.tensor (Nx.greater_s x 0.) x (fun i _ ->
          Failure (Printf.sprintf "log of a nonpositive element at %d" i.(0)));
      Nx.log x)
```

```output
val checked_log :
  (float, '_weak10, '_weak11) Nx.t -> (float, '_weak10, '_weak11) Nx.t =
  <fun>
```

```ocaml {.run}
let () =
  match checked_log (Nx.create Nx.float64 [| 3 |] [| 1.; -1.; 0. |]) with
  | _ -> print_endline "no error"
  | exception Failure msg -> print_endline msg
```

```output
log of a nonpositive element at 1
```

The first failing index in C order is `1`, and on the host the call's results
are lost.

## Accuracy

A compiled call computes each nx function to the accuracy the Numerics section
of [`rune.mli`](../lib/rune.mli) states. Addition and multiplication are exact
there, in the sense that a compiled call gives eager's bits for them, so a
function of them does too:

```ocaml {.run}
let poly x = Nx.Infix.((x * x * x) - (x *$ 3.) + x)
let probe = Nx.create Nx.float64 [| 3 |] [| 0.1; 1.7; -2.3 |]
let bits x = Array.map Int64.bits_of_float (Nx.to_array x)
let exact = bits (Rune.jit' poly probe) = bits (poly probe)
```

```output
val poly : (float, 'a, 'b) Nx.t -> (float, 'a, 'b) Nx.t = <fun>
val probe : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [3] [0.1, 1.7, -2.3]
val bits : (float, 'a, 'b) Nx.t -> int64 array = <fun>
val exact : bool = true
```

```ocaml {.run}
let () = Printf.printf "bit for bit: %b\n" exact
```

```output
bit for bit: true
```

The Numerics section names the other functions and draws that are exact, and
the devices on which they are, and states the bound each other function
holds, such as a sum, whose terms the compiler adds in an order of its own.

<!-- quill 7ace312c61310e7dc190de85ebcd5e57 -->
