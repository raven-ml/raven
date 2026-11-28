# Hello Quill

A sample notebook. `quill run hello.md` runs its cells and stores what each
prints under it.

```ocaml {.run}
let greeting = "Hello from Quill!"
let () = print_endline greeting
```

```output
val greeting : string = "Hello from Quill!"
Hello from Quill!
```

Some Markdown text between cells. A cell sees the definitions of the cells
above it.

```ocaml {.run}
let square x = x * x

let () =
  List.iter
    (fun n -> Printf.printf "%d^2 = %d\n" n (square n))
    [1; 2; 3; 4; 5]
```

```output
val square : int -> int = <fun>
1^2 = 1
2^2 = 4
3^2 = 9
4^2 = 16
5^2 = 25
```

```ocaml {.run}
let rec fib n =
  if n <= 1 then n
  else fib (n - 1) + fib (n - 2)

let () =
  Printf.printf "fib(10) = %d\n" (fib 10)
```

```output
val fib : int -> int = <fun>
fib(10) = 55
```

## Math Equations

Text supports TeX math. Inline math is written between `` $` `` and `` `$ ``,
as in the quadratic formula, $`x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}`$.

Displayed math is a `math` fence:

```math
\int_0^\infty e^{-x^2}\, dx = \frac{\sqrt{\pi}}{2}
```

```math
\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6}
```

```ocaml {.run}
(* The Euler identity: e^(i*pi) + 1 = 0 *)
let () =
  let open Complex in
  let e_i_pi = exp { re = 0.; im = Float.pi } in
  Printf.printf "e^(iπ) = %.4f + %.4fi\n" e_i_pi.re e_i_pi.im
```

```output
e^(iπ) = -1.0000 + 0.0000i
```

<!-- quill 0723d3813d5200dba01e4ee1b1965479 -->
