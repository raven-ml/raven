# Simulators in a pool

A simulator is a task with effects that cannot be traced or mapped, such as
a C library, a process or a generator with mutable state. A pool steps a
binding's simulators together as lanes, owns them, and keeps each lane's
bookkeeping and keys as a lane does ([`pool.mli`](../lib/pool.mli)). This
page binds a small simulator and runs it in a pool.

## A binding

This simulator is a walk on the integers from −3 to 3, one per lane, kept in
mutable arrays with a generator per lane. Action 1 moves right and 0 left,
and one move in four goes the other way. The walk terminates at 3, with a
reward of 1, or at −3, with −1. `reset mask seeds` restarts only the masked
lanes, each from its seed, and `step` never restarts one, as the Bindings
section of [`pool.mli`](../lib/pool.mli) requires:

```ocaml {.run}
#require "fehu"
#require "nx"
```

```ocaml {.run}
let walkers lanes :
    (Nx.host Nx.float32_t, Nx.host Nx.int64_t) Fehu.Pool.binding =
  let rng = Array.init lanes (fun _ -> Random.State.make [| 0 |]) in
  let at = Array.make lanes 0 in
  let observe () =
    Nx.create Nx.float32 [| lanes; 1 |] (Array.map Float.of_int at)
  in
  let seeded s =
    let w0 = Int64.shift_right_logical s 32 in
    let w1 = Int64.logand s 0xFFFF_FFFFL in
    Random.State.make [| Int64.to_int w0; Int64.to_int w1 |]
  in
  let reset mask seeds =
    let seeds = Nx.to_array seeds in
    Array.iteri
      (fun i m ->
        if m then begin
          rng.(i) <- seeded seeds.(i);
          at.(i) <- Random.State.int rng.(i) 3 - 1
        end)
      (Nx.to_array mask);
    observe ()
  in
  let step a =
    Array.iteri
      (fun i a ->
        let move = if a = 1L then 1 else -1 in
        let slip = Random.State.int rng.(i) 4 = 0 in
        at.(i) <- at.(i) + if slip then -move else move)
      (Nx.to_array a);
    let reward x = if x = 3 then 1. else if x = -3 then -1. else 0. in
    let each f = Array.map f at in
    ( ~observation:(observe ()),
      ~reward:(Nx.create Nx.float32 [| lanes |] (each reward)),
      ~terminated:(Nx.create Nx.bool [| lanes |] (each (fun x -> abs x = 3))),
      ~truncated:(Nx.zeros Nx.bool [| lanes |]) )
  in
  let close () = print_endline "closed" in
  let walk_observation = Nx.Ptree.Walk.tensor in
  { Fehu.Pool.lanes; walk_observation; reset; step; close }
```

```output
val walkers :
  int -> (Nx.host Nx.float32_t, Nx.host Nx.int64_t) Fehu.Pool.binding = <fun>
```

## A pool

`Fehu.Pool.start` restarts every simulator and owns the binding from then
on. Each step reads the observations and the policy keys, lets the policy
act, and steps, and `Fun.protect` closes the pool however the loop ends
([`pool.mli`](../lib/pool.mli)). This cell prints, for 6 steps of 4 lanes,
the positions the actions are taken in, the shape of the rows and their
`last`. A lane whose row is `last` has restarted by the next step:

```ocaml {.run}
let () =
  let pool = Fehu.Pool.start ~limit:5 (walkers 4) (Nx.Rng.key 0) in
  Fun.protect ~finally:(fun () -> Fehu.Pool.close pool) @@ fun () ->
  for i = 1 to 6 do
    let o = Fehu.Pool.observation pool in
    let keys = Fehu.Pool.policy_keys pool in
    let a = Nx.Rng.randint ~key:keys (Nx.scalar Nx.int64 2L) in
    let t = Fehu.Pool.step pool a in
    Format.printf "step %d: at %s, rows %a, last %s@." i
      (Nx.to_string (Nx.reshape [| 4 |] o))
      Nx.pp_shape (Nx.shape t.reward) (Nx.to_string t.last)
  done
```

```output
step 1: at float32 [4] [1, 0, -1, 0], rows [4], last bool [4] [false, false, false, false]
step 2: at float32 [4] [2, 1, -2, 1], rows [4], last bool [4] [true, false, true, false]
step 3: at float32 [4] [1, 2, 0, 0], rows [4], last bool [4] [false, true, false, false]
step 4: at float32 [4] [2, -1, -1, 1], rows [4], last bool [4] [true, false, false, false]
step 5: at float32 [4] [1, 0, -2, 2], rows [4], last bool [4] [false, false, false, true]
step 6: at float32 [4] [0, 1, -1, -1], rows [4], last bool [4] [false, false, false, false]
closed
```

The pool keeps each lane's episodes and keys as a lane does, so a row's
`discount`, `last`, `score` and `length` mean what a lane's do. When each episode is a function of its seed and
its actions, a lane's rows are a function of its key and its actions,
whatever the number of simulators and the order in which the binding steps
them ([`Fehu.Pool.step`](../lib/pool.mli)).

## Seeds

A seed is the int64 a pool passes `reset` for one lane's episode, made from
the two 32-bit words of that episode's key (the Bindings section of
[`pool.mli`](../lib/pool.mli)). The simulator above seeds its generator with
both words, `w0` and `w1`, which `seeded` splits. A simulator that takes a
32-bit seed, such as a C library's `unsigned int`, takes `w1`,
`Int64.logand seed 0xFFFF_FFFFL`.

## Failure

A step that raises leaves the pool failed. Its simulators and its
bookkeeping may then disagree, so every call but `close` raises (the
preamble and the Pools section of [`pool.mli`](../lib/pool.mli)). This
binding's `step` raises on its third call:

```ocaml {.run}
let () =
  let b = walkers 2 in
  let calls = ref 0 in
  let step a =
    incr calls;
    if !calls = 3 then failwith "the simulator crashed";
    b.step a
  in
  let pool = Fehu.Pool.start { b with step } (Nx.Rng.key 0) in
  Fun.protect ~finally:(fun () -> Fehu.Pool.close pool) @@ fun () ->
  let right = Nx.ones Nx.int64 [| 2 |] in
  (try
     for _ = 1 to 3 do
       ignore (Fehu.Pool.step pool right)
     done
   with Failure m -> print_endline m);
  try ignore (Fehu.Pool.observation pool)
  with Invalid_argument m -> print_endline m
```

```output
the simulator crashed
Fehu.Pool.observation: the pool failed in an earlier step; close it
closed
```

`close` still runs the binding's `close`. A pool changes as it steps, and
it must be used by one OCaml domain at a time (the preamble of
[`pool.mli`](../lib/pool.mli)).

## Rows on a device

A pool's arrays lie on the host. In
[`examples/07-pool`](../examples/07-pool/main.ml), `step` places the pool's
observations and policy keys on the device set with `Nx.place` and
`Nx.Rng.place`, runs the compiled policy there, and places its actions back
on the host for `Fehu.Pool.step`. `collect` stacks the rows of `n` steps
into rows `[n; lanes]` with `Nx.Ptree.stack`, and moves them to the device
set with `Nx.Ptree.place_fixed`, which walks them with
[`Fehu.Transition.walk`](../lib/transition.mli). The learner then reads them
there, compiled.

## Costs

Beyond the binding's own work, a step of 16 lanes costs 19 µs on one x86-64
desktop CPU, an Intel Core Ultra 5 235 (`pool/step-16` in
[`bench/bench_fehu.ml`](../bench/bench_fehu.ml), whose binding does
nothing and ends one lane in 16 at each step). It updates the episodes'
bookkeeping over arrays `[16]`, reads on the host whether a lane ended, and,
since one did, derives the next episodes' seeds and selects the restarted
observations ([`Fehu.Pool.step`](../lib/pool.mli)).

<!-- quill da22eff1ed8694fd0d50ba654774889b -->
