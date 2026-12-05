# Loops

A loop applies a step to a carry. `scan` passes each step a row of its
input and stacks what the steps return; `iterate` runs until a test holds.
The step is traced once per trace of the loop, whatever the number of
steps, and every
transformation of a loop is a loop of its step's transformation. The Loops,
Roots and Rematerialization sections of [`rune.mli`](../lib/rune.mli)
state the rules.

## A scan and its gradient

This scan computes the running product of its rows:

```ocaml {.run}
#require "rune"
#require "nx"
```

```ocaml {.run}
let xs = Nx.create Nx.float64 [| 4 |] [| 1.; 2.; 3.; 4. |]

let running_product xs =
  Rune.scan' ~init:(Nx.scalar Nx.float64 1.)
    (fun acc row ->
      let next = Nx.Infix.(acc * row) in
      (next, next))
    xs

let total, prefixes = running_product xs
let g = Rune.grad' (fun xs -> fst (running_product xs)) xs
```

```output
val xs : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [4] [1, 2, 3, 4]
val running_product :
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t *
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = <fun>
val total : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = float64 [] 24
val prefixes : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [4] [1, 2, 6, 24]
val g : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [4] [24, 12, 8, 6]
```

```ocaml {.run}
let () = Nx.print total; Nx.print prefixes; Nx.print g
```

```output
float64 [] 24
float64 [4] [1, 2, 6, 24]
float64 [4] [24, 12, 8, 6]
```

The outputs are the prefixes' products `[1; 2; 6; 24]`. The derivative of `Π xⱼ`
along `xᵢ` is the product of the others, `24 / xᵢ`, so the gradient is `[24; 12;
8; 6]`. Reverse mode ran the loop once forward, keeping of each step the values
its tangent's operations read, here the carry, and reading each row from `xs`,
then ran the step's transpose from the last step to the first.

## Iterating to a tolerance

`iterate'` applies Newton's step for `√a` until the residual is below a
tolerance, at most `max` times:

```ocaml {.run}
let newton a =
  Rune.iterate' ~max:50
    ~until:(fun x -> Nx.all (Nx.less_s (Nx.abs Nx.Infix.((x * x) - a)) 1e-12))
    (fun x -> Nx.Infix.((x + (a / x)) /$ 2.))
    a

let roots = newton (Nx.create Nx.float64 [| 2 |] [| 4.; 9. |])
```

```output
val newton : (float, 'a, 'b) Nx.t -> (float, 'a, 'b) Nx.t = <fun>
val roots : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = float64 [2] [2, 3]
```

```ocaml {.run}
let () = Nx.print roots
```

```output
float64 [2] [2, 3]
```

Newton's method converges to `√4 = 2` and `√9 = 3`. Under a map each lane
stops on its own test, and a lane that stopped keeps its carry while the
others run:

```ocaml {.run}
let lanes_apart =
  Rune.vmap' newton (Nx.create Nx.float64 [| 3 |] [| 1.; 16.; 1e6 |])
```

```output
val lanes_apart : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [3] [1, 4, 1000]
```

```ocaml {.run}
let () = Nx.print lanes_apart
```

```output
float64 [3] [1, 4, 1000]
```

`1` satisfies the test at once and takes no step; `1e6` takes the most.
With too small a `max` the call raises, naming the first lane still
running. `1` passes at once, and `16` still fails the test after three
steps, so lane 1 is the first:

```ocaml {.run}
let too_few () =
  Rune.vmap'
    (fun a ->
      Rune.iterate' ~max:3
        ~until:(fun x ->
          Nx.all (Nx.less_s (Nx.abs Nx.Infix.((x * x) - a)) 1e-12))
        (fun x -> Nx.Infix.((x + (a / x)) /$ 2.))
        a)
    (Nx.create Nx.float64 [| 3 |] [| 1.; 16.; 1e6 |])
```

```output
val too_few : unit -> (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = <fun>
```

```ocaml {.run}
let () =
  match too_few () with
  | _ -> print_endline "no error"
  | exception Invalid_argument msg -> print_endline msg
```

```output
Rune.iterate': until is still false after max = 3 steps, in lane 1
```

## Roots

Differentiating the Newton loop would differentiate every step it took. A
`root` states instead that the value its solve returns is a zero of a
residual, and takes the derivative from the residual: here
`x² − a = 0` gives `dx/da = 1 / (2x)`. The solve is the same loop:

```ocaml {.run}
let sqrt_root a =
  let residual x = Nx.Infix.((x * x) - a) in
  Rune.root Nx.Ptree.tensor ~residual (fun () -> newton a)

let a = Nx.create Nx.float64 [| 2 |] [| 4.; 9. |]
let da = Rune.grad' (fun a -> Nx.sum (sqrt_root a)) a

let checked =
  Rune.check_grads Nx.Ptree.tensor (fun a -> Nx.sum (sqrt_root a)) a
```

```output
val sqrt_root : (float, 'a, 'b) Nx.t -> (float, 'a, 'b) Nx.t = <fun>
val a : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = float64 [2] [4, 9]
val da : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [2] [0.25, 0.16666667]
val checked : (unit, string) result = Ok ()
```

```ocaml {.run}
let () =
  Nx.print da;
  print_endline (match checked with Ok () -> "ok" | Error msg -> msg)
```

```output
float64 [2] [0.25, 0.16666667]
ok
```

`1 / (2 √4)` and `1 / (2 √9)` are `0.25` and `1/6`, and central
differences agree. The derivative is taken at the returned point; the
solve's own operations have none (the Roots section).

## Rematerialization

Reverse mode keeps the values a step's tangent operations read. `remat` keeps a
function's arguments and captures instead and computes its intermediates again
in the backward pass, so it computes more and keeps less. Every transformation
sees `remat s f` as it sees `f`, so the gradient is unchanged:

```ocaml {.run}
let layer =
  Rune.remat
    Nx.Ptree.(tensor @-> returns tensor)
    (fun x -> Nx.tanh (Nx.sin x))

let deep xs =
  fst
    (Rune.scan' ~init:(Nx.scalar Nx.float64 0.5)
       (fun acc row ->
         let next = layer Nx.Infix.(acc + row) in
         (next, next))
       xs)

let plain xs =
  fst
    (Rune.scan' ~init:(Nx.scalar Nx.float64 0.5)
       (fun acc row ->
         let next = Nx.tanh (Nx.sin Nx.Infix.(acc + row)) in
         (next, next))
       xs)

let gap =
  Nx.item [] (Nx.max (Nx.abs Nx.Infix.(Rune.grad' deep xs - Rune.grad' plain xs)))
```

```output
val layer :
  ('_weak1, '_weak2, '_weak3) Nx.t -> ('_weak1, '_weak2, '_weak3) Nx.t =
  <fun>
val deep :
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = <fun>
val plain :
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = <fun>
val gap : float = 0.
```

```ocaml {.run}
let () = Printf.printf "agree within 1e-12: %b\n" (gap < 1e-12)
```

```output
agree within 1e-12: true
```

The derivatives of `remat s f` are `f`'s, so the two gradients agree to
rounding.

Under `Rune.jit` a remat's gradient that widens a narrower value, as that
of a `float32` weight the remat casts to `bfloat16`, is stored narrow until
it is read (the Compiled programs section of
[`rune.mli`](../lib/rune.mli)), but a remat in a scan's step gains nothing,
since the step returns that gradient, which keeps its type: write such
layers as a list of remats applied in turn.

<!-- quill bbd524b6ae2dd2b07543bfe27c579af5 -->
