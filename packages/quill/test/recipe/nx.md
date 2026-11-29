# A page in a generated runner

```ocaml {.run}
#require "nx"
```

```ocaml {.run}
let t = Nx.create Nx.float32 [| 2 |] [| 1.; 2. |]
```

```output
val t : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = float32 [2] [1, 2]
```

<!-- quill e897c2f29404a11ca7685e47c5a9671a -->
