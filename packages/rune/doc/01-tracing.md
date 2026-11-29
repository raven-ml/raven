# Tracing

A function given to rune is ordinary OCaml code. This page shows when that
code runs under each entry point, and what it may do while it runs. The
rules are in the Tracing section of [`rune.mli`](../lib/rune.mli).

## How often the code runs

A transformation runs its function once per call, over values that carry
more than their elements. A construct traces its functions: their code runs
over stand-ins, values with a dtype, shape and placement but no elements,
and what they compute is recorded as a program. A loop's step is traced once
per trace of the loop, whatever its number of steps. A `jit` traces once per
key.

This program counts the runs of three functions with a side effect:

```ocaml {.run}
#require "rune"
#require "nx"
```

```ocaml {.run}
let x = Nx.create Nx.float64 [| 4 |] [| 1.; 2.; 3.; 4. |]

let runs = ref 0

let loss x =
  incr runs;
  Nx.sum Nx.Infix.(x * x)

let counted f =
  runs := 0;
  f ();
  !runs

let under_grad =
  counted (fun () ->
      ignore (Rune.grad' loss x);
      ignore (Rune.grad' loss x))

let under_scan =
  counted (fun () ->
      ignore
        (Rune.scan' ~init:(Nx.scalar Nx.float64 0.)
           (fun acc row ->
             incr runs;
             (Nx.Infix.(acc + row), acc))
           x))

let compiled = Rune.jit' loss

let under_jit =
  counted (fun () ->
      for _ = 1 to 3 do
        ignore (compiled x)
      done;
      ignore (compiled (Nx.ones Nx.float64 [| 2 |])))
```

```output
val x : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [4] [1, 2, 3, 4]
val runs : int ref = {contents = 0}
val loss : ('a, 'b, 'c) Nx.t -> ('a, 'b, 'c) Nx.t = <fun>
val counted : (unit -> 'a) -> int = <fun>
val under_grad : int = 2
val under_scan : int = 1
val compiled :
  ('_weak1, '_weak2, '_weak3) Nx.t -> ('_weak1, '_weak2, '_weak3) Nx.t =
  <fun>
val under_jit : int = 2
```

```ocaml {.run}
let () =
  Printf.printf "grad %d, scan %d, jit %d\n" under_grad under_scan under_jit
```

```output
grad 2, scan 1, jit 2
```

Two gradients run `loss` twice, once per call. The scan's step runs once
for four rows, because the scan traces it once. The compiled `loss` runs
once for the three calls of shape `[4]` and once more for the new shape
`[2]`, once per key (the Keys section of [`rune.mli`](../lib/rune.mli)).

## Reading elements

A stand-in has no elements, so `Nx.item` of one, or of a value computed from
one, raises, naming the construct:

```ocaml {.run}
let read_in_step () =
  Rune.scan' ~init:(Nx.scalar Nx.float64 0.)
    (fun acc row ->
      let next = if Nx.item [] row > 2. then acc else Nx.Infix.(acc + row) in
      (next, next))
    x
```

```output
val read_in_step :
  unit ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t *
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = <fun>
```

```ocaml {.run}
let () =
  match read_in_step () with
  | _ -> print_endline "no error"
  | exception Invalid_argument msg -> print_endline msg
```

```output
Nx.item: the value is traced by Rune.scan'
```

A branch on a value is written with `Nx.where`, which selects per element,
or with `switch` or `cond`, which compute one branch (the Branches section of
[`rune.mli`](../lib/rune.mli)). This step adds the rows below `2.5`:

```ocaml {.run}
let summed =
  Rune.scan' ~init:(Nx.scalar Nx.float64 0.)
    (fun acc row ->
      let kept = Nx.where (Nx.less_s row 2.5) row (Nx.zeros_like row) in
      let next = Nx.Infix.(acc + kept) in
      (next, next))
    x
```

```output
val summed :
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t *
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  (float64 [] 3, float64 [4] [1, 3, 3, 3])
```

```ocaml {.run}
let () = Nx.print (fst summed)
```

```output
float64 [] 3
```

The rows `1` and `2` are below `2.5`, so the final carry is `3`.

Under `grad`, outside every construct, `Nx.item` reads the value's primal,
its elements without the tangent, and an OCaml `if` differentiates the path
taken (Reads, in the Derivatives section of [`rune.mli`](../lib/rune.mli)).

## Captures

A traced function reads what it captures when it is traced. Under `jit` that
is the first call of each key, so a `ref` read inside the function keeps the
value it had then:

```ocaml {.run}
let scale = ref 2.

let scaled = Rune.jit' (fun x -> Nx.Infix.(x *$ !scale))

let before = scaled x

let () = scale := 10.

let after = scaled x
```

```output
val scale : float ref = {contents = 2.}
val scaled : (float, '_weak4, '_weak5) Nx.t -> (float, '_weak4, '_weak5) Nx.t =
  <fun>
val before : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [4] [2, 4, 6, 8]
val after : (float, Nx.Dtype.float64_elt, Nx.host) Nx.t =
  float64 [4] [2, 4, 6, 8]
```

```ocaml {.run}
let () = Nx.print before; Nx.print after
```

```output
float64 [4] [2, 4, 6, 8]
float64 [4] [2, 4, 6, 8]
```

Both calls have the key of `x`, so the second runs the program traced at
the first, where `!scale` was `2`. A value that changes between calls is
passed as an argument. So is any other state the function reads, a handler
of the caller's own effect or domain-local state included. Whether a map is
around is rune's: a compiled function keys its programs on what its trace
asked of the maps around it, and code that acts only inside a map asks
`Rune.lane_count`.

## Reading a program

`Rune.program` traces a function as `jit` would, without compiling or
computing it, and `pp_program` prints it (the Inspecting a trace section of
[`rune.mli`](../lib/rune.mli)). Here a function holds a scan:

```ocaml {.run}
let cumulative x =
  snd
    (Rune.scan' ~init:(Nx.scalar Nx.float64 0.)
       (fun acc row ->
         let next = Nx.Infix.(acc + (row * row)) in
         (next, next))
       x)

let traced = Rune.program Nx.Ptree.tensor Nx.Ptree.tensor cumulative x
```

```output
val cumulative :
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t ->
  (float, Nx.Dtype.float64_elt, Nx.host) Nx.t = <fun>
val traced : Rune.program = <abstr>
```

```ocaml {.run}
let () = Format.printf "%a@." Rune.pp_program traced
```

```output
program (%0)
  %1 : float64 [] at CPU = Map [float64:0x0000000000000000] at CPU
  %2 : float64 [] at CPU, %3 : float64 [4] at CPU = scan 4 rows, init (%1), xs (%0), captures ()
    step
      program (%4, %5)
        %6 : float64 [] at CPU = Map [mul(x0, x1)] (x0: float64 [] at CPU) (x1: float64 [] at CPU)
          with x0 = %5, x1 = %5
        %7 : float64 [] at CPU = Map [add(x0, x1)] (x0: float64 [] at CPU) (x1: float64 [] at CPU)
          with x0 = %4, x1 = %6
        return %7, %7
  return %3
```

The scan is one equation of the program, with its step's program indented
beneath it. The step was traced once, for all four rows.

<!-- quill c56a5a58fe1f26af9633a22faafbee4f -->
