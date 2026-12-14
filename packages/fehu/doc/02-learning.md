# Learning from rows

A learner fits targets that it computes from rows, such as the returns of a
rollout for a policy gradient or a value, or the targets of windows drawn
from a ring for an off-policy method. This page computes each from rows
whose ends it knows, and shows which next value each row reads.
[`return.mli`](../lib/return.mli) and [`replay.mli`](../lib/replay.mli)
state the rules.

## How an episode ends

The step that ends an episode returns a lane that has already restarted. The
lane holds the next episode's reset, and the row keeps the observation the
step reached as its `next_observation` (the preamble of
[`lane.mli`](../lib/lane.mli)). This cell steps one CartPole lane to the end
of its first episode and prints both:

```ocaml {.run}
#require "fehu"
#require "fehu.envs"
#require "nx"
#require "rune"
```

```ocaml {.run}
let env = Fehu_envs.Cart_pole.env
let actions = Nx.scalar Nx.int64 (Int64.of_int Fehu_envs.Cart_pole.actions)

let random l =
  Fehu.Lane.step env l (Nx.Rng.randint ~key:(Fehu.Lane.policy_key l) actions)

let () =
  let rec until_last l =
    let l, t = random l in
    if Nx.item [] t.last then (l, t) else until_last l
  in
  let l, t = until_last (Fehu.Lane.start ~limit:200 env (Nx.Rng.key 0)) in
  Printf.printf "row %Ld, discount %g\n" (Nx.item [] t.length)
    (Nx.item [] t.discount);
  Printf.printf "next_observation %s\n" (Nx.to_string t.next_observation);
  Printf.printf "lane's observation %s\n"
    (Nx.to_string (Fehu.Lane.observation l))
```

```output
val env :
  ('a Fehu_envs.Cart_pole.state, 'a Nx.float32_t, 'a Nx.int64_t, 'a)
  Fehu.Env.t =
  {Fehu.Env.reset = <fun>; step = <fun>; walk_state = <fun>;
   walk_observation = <fun>}
val actions : (int64, Nx.Dtype.int64_elt, Nx.host) Nx.t = int64 [] 2
val random :
  (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
  Fehu.Lane.t ->
  (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
  Fehu.Lane.t *
  (Nx.host Nx.float32_t, Nx.host Nx.int64_t, Nx.host) Fehu.Transition.t =
  <fun>
row 12, discount 0
next_observation float32 [4] [-0.19684383, -1.2143279, 0.22100298, 2.0005968]
lane's observation float32 [4] [-0.023609776, -0.015183948, -0.04502779, -0.027646571]
```

The row's `next_observation` has the pole past 12 degrees, 0.21 radians, so
the episode terminated and its `discount` is 0. The lane's observation is a
new initial state.

Besides the rewards, a return reads each row's `discount`, which is 0
exactly where the episode terminated, its `last`, which holds where the
episode ended, terminated or cut, and its next value, the program's estimate
for its `next_observation` (the preambles of
[`transition.mli`](../lib/transition.mli) and
[`return.mli`](../lib/return.mli)). These six rows of one lane are written
by hand. Row 2 terminates, row 4 is cut, and row 5 is the last of the
rollout. Row 2's next value is a NaN, to show that no return reads it:

```ocaml {.run}
let f32 a = Nx.create Nx.float32 [| Array.length a |] a
let reward = f32 [| 1.; 1.; 1.; 1.; 1.; 1. |]
let discount = f32 [| 1.; 1.; 0.; 1.; 1.; 1. |]
let last =
  Nx.create Nx.bool [| 6 |] [| false; false; true; false; true; false |]
let next_value = f32 [| 2.; 2.; Float.nan; 2.; 4.; 6. |]

let () =
  List.iter
    (fun lambda ->
      Nx.print
        (Fehu.Return.lambda ~gamma:0.5 ~lambda ~reward ~discount ~last
           ~next_value))
    [ 0.; 1. ]
```

```output
val f32 : float array -> (float, Nx.Dtype.float32_elt, Nx.host) Nx.t = <fun>
val reward : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t =
  float32 [6] [1, 1, 1, 1, 1, 1]
val discount : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t =
  float32 [6] [1, 1, 0, 1, 1, 1]
val last : (bool, Nx.Dtype.bool_elt, Nx.host) Nx.t =
  bool [6] [false, false, true, false, true, false]
val next_value : (float, Nx.Dtype.float32_elt, Nx.host) Nx.t =
  float32 [6] [2, 2, nan, 2, 4, 6]
float32 [6] [2, 2, 1, 2, 3, 4]
float32 [6] [1.75, 1.5, 1, 2.5, 3, 4]
```

Row 2's return is its reward, 1, at both λ, and the NaN reaches no row. Row
4 bootstraps from the state it was cut in, 1 + 0.5 · 4 = 3, and row 5 from
the rollout's last state, 1 + 0.5 · 6 = 4. At λ = 0 every other row is its
one-step target, 1 + 0.5 · 2 = 2. At λ = 1 a row sums its segment's rewards
to its end, with the next value there. Rows 0 and 1 read row 2's end, 1.75
and 1.5, and row 3 reads row 4's, 1 + 0.5 · 3 = 2.5.

## λ-returns and advantages

With `value` the program's estimate for each row's observation, `G − value`
is generalised advantage estimation when next values chain, that is when
each continuing row's next value is the following row's value
([`Fehu.Return.lambda`](../lib/return.mli)). In a rollout they chain, since
a row that continues its episode has the following row's observation as its
`next_observation`. A row cut inside the rollout bootstraps from its own
state, wherever it falls. This cell rolls out 4 lanes for 64 steps with a
limit of 20, values each observation with a stand-in for a network, and
checks lane 0's advantages against the sum of TD errors computed by hand:

```ocaml {.run}
let lane = Fehu.Lane.ptree env
let rows = Fehu.Transition.ptree Nx.Ptree.tensor Nx.Ptree.tensor

let start ~limit n root =
  Rune.vmap
    Nx.Ptree.(Nx.Rng.ptree @-> returns lane)
    (Fehu.Lane.start ~limit env)
    (Nx.Rng.split_batch ~n root)

let rollout steps ls =
  Rune.scan lane Nx.Ptree.tensor rows
    (fun ls _ ->
      Rune.vmap Nx.Ptree.(lane @-> returns (pair lane rows)) random ls)
    ~init:ls
    (Nx.zeros Nx.float32 [| steps; 0 |])

(* A stand-in for a learned value: high while the pole is upright. *)
let value o = Nx.add_s (Nx.mul_s (Nx.abs (Nx.slice [ A; A; I 2 ] o)) (-50.)) 10.

let () =
  let _, t = rollout 64 (start ~limit:20 4 (Nx.Rng.key 3)) in
  let v = value t.observation and next_value = value t.next_observation in
  let g =
    Fehu.Return.lambda ~gamma:0.99 ~lambda:0.95 ~reward:t.reward
      ~discount:t.discount ~last:t.last ~next_value
  in
  let lane0 x = Nx.to_array (Nx.slice [ A; I 0 ] x) in
  let r = lane0 t.reward and d = lane0 t.discount and l = lane0 t.last in
  let v0 = lane0 v and v' = lane0 next_value and adv = lane0 (Nx.sub g v) in
  let gae = Array.make 64 0. and worst = ref 0. in
  for i = 63 downto 0 do
    let delta = r.(i) +. (0.99 *. d.(i) *. v'.(i)) -. v0.(i) in
    let after = if i = 63 || l.(i) then 0. else gae.(i + 1) in
    gae.(i) <- delta +. (0.99 *. 0.95 *. after);
    worst := Float.max !worst (Float.abs (gae.(i) -. adv.(i)))
  done;
  let cuts = ref 0 and ends = ref 0 in
  Array.iteri
    (fun i e ->
      if e then incr ends;
      if e && d.(i) = 1. then incr cuts)
    l;
  Printf.printf "lane 0: %d ends, %d cut; largest difference from GAE %.1e\n"
    !ends !cuts !worst
```

```output
val lane :
  (('_weak1 Fehu_envs.Cart_pole.state, '_weak1 Nx.float32_t, '_weak1)
   Fehu.Lane.t, '_weak1)
  Nx.Ptree.t = <abstr>
val rows :
  ((('_weak2, '_weak3, '_weak4) Nx.t, ('_weak5, '_weak6, '_weak4) Nx.t,
    '_weak4)
   Fehu.Transition.t, '_weak4)
  Nx.Ptree.t = <abstr>
val start :
  limit:int ->
  int ->
  '_weak1 Nx.Rng.key ->
  ('_weak1 Fehu_envs.Cart_pole.state, '_weak1 Nx.float32_t, '_weak1)
  Fehu.Lane.t = <fun>
val rollout :
  int ->
  (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
  Fehu.Lane.t ->
  (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
  Fehu.Lane.t *
  (Nx.host Nx.float32_t, Nx.host Nx.int64_t, Nx.host) Fehu.Transition.t =
  <fun>
val value : (float, 'a, 'b) Nx.t -> (float, 'a, 'b) Nx.t = <fun>
lane 0: 3 ends, 1 cut; largest difference from GAE 3.0e-06
```

The two agree to float32 rounding across the lane's ends. With λ = 1 and
next values 0, a row's return sums its episode's discounted rewards to the
episode's end, termination or cut, where that end lies in the rollout.
[`examples/03-reinforce`](../examples/03-reinforce/main.ml) weighs only
those rows. With a learned value and λ = 0.95, the return is
[`examples/05-ppo`](../examples/05-ppo/main.ml)'s and
[`examples/08-continuous`](../examples/08-continuous/main.ml)'s.

## What to hold fixed

Gradients flow through every input of a return into its result, so a loss
must hold the result fixed (the preamble of
[`return.mli`](../lib/return.mli)). Values computed during the rollout,
outside the loss's `Rune.grad`, are already constants, as in
[`examples/05-ppo`](../examples/05-ppo/main.ml), which computes them in its
rollout. Values computed inside the loss pass through `Rune.detach`, as in
[`examples/06-impala`](../examples/06-impala/main.ml) and
[`examples/07-pool`](../examples/07-pool/main.ml), which also detaches its
advantage `G − value` ([`Fehu.Return.lambda`](../lib/return.mli)).

## Off-policy rows

`Fehu.Return.vtrace` corrects returns for rows a behaviour policy μ chose,
when the learner's policy π has moved on. Each row's `log_ratio` is log π −
log μ of its action, and V-trace weighs each TD error by its ratio, clipped
at `rho_max`, 1 by default. With ratios of 1 and next values that chain, the
targets are the λ = 1 returns ([`Fehu.Return.vtrace`](../lib/return.mli)).
This cell gives the six rows above values whose next values chain, and
log-ratios of 0:

```ocaml {.run}
let () =
  let value = f32 [| 1.; 2.; 2.; 3.; 2.; 5. |] in
  let ~targets, ~advantages =
    Fehu.Return.vtrace ~gamma:0.5 ~reward ~discount ~last ~value ~next_value
      (Nx.zeros_like value)
  in
  Nx.print targets;
  Nx.print advantages
```

```output
float32 [6] [1.75, 1.5, 1, 2.5, 3, 4]
float32 [6] [0.75, -0.5, -1, -0.5, 1, -1]
```

The targets are the λ = 1 returns above. In
[`examples/06-impala`](../examples/06-impala/main.ml) the behaviour policy
lags the learner, the log-ratios are not 0, and the loss detaches `value`,
`next_value` and `log_ratio` before the call.

## A ring of rows

A ring holds the last `capacity` rows of each lane, and a window is `window`
consecutive rows of one lane, addressed by its start (the preamble of
[`replay.mli`](../lib/replay.mli)). A start is valid when its slot has been
written and its window ends at or before the newest row. This cell adds two
rollouts of 6 rows of 2 lanes to a ring of 8 slots, the second continuing
the lanes of the first, as [`Fehu.Replay.add`](../lib/replay.mli) requires.
It counts the valid starts of windows of 3 rows after each, then draws 4
windows and computes each one's 3-step target, row 0 of its λ = 1 return
([`Fehu.Return.lambda`](../lib/return.mli)):

```ocaml {.run}
let count m = Nx.item [] (Nx.count m)

let ring =
  let ls, t = rollout 6 (start ~limit:200 2 (Nx.Rng.key 4)) in
  let like = Nx.Ptree.map rows (fun _ x -> Nx.get [ 0 ] x) t in
  let r = Fehu.Replay.empty rows ~capacity:8 ~like in
  let r, _ = Fehu.Replay.add rows t r in
  Printf.printf "after 6 rows: %Ld valid starts\n"
    (count (Fehu.Replay.valid ~window:3 r));
  let _, t = rollout 6 ls in
  let r, _ = Fehu.Replay.add rows t r in
  Printf.printf "after 12 rows: %Ld valid starts\n"
    (count (Fehu.Replay.valid ~window:3 r));
  r

let () =
  let starts = Fehu.Replay.uniform (Nx.Rng.key 5) ~window:3 ~n:4 ring in
  let w = Fehu.Replay.take rows ~window:3 starts ring in
  let g =
    Fehu.Return.lambda ~gamma:0.99 ~lambda:1. ~reward:w.reward
      ~discount:w.discount ~last:w.last
      ~next_value:(value w.next_observation)
  in
  Format.printf "starts %s@.windows %a@.targets %s@." (Nx.to_string starts)
    Nx.pp_shape (Nx.shape w.reward)
    (Nx.to_string (Nx.get [ 0 ] g))
```

```output
val count : (bool, 'a, 'b) Nx.t -> int64 = <fun>
after 6 rows: 8 valid starts
after 12 rows: 12 valid starts
val ring :
  ((Nx.host Nx.float32_t, Nx.host Nx.int64_t, Nx.host) Fehu.Transition.t,
   Nx.host)
  Fehu.Replay.t = <abstr>
starts int64 [4] [11, 11, 13, 3]
windows [3; 4]
targets float32 [4] [10.892704, 10.892704, 10.874273, 9.614143]
```

Of the 16 starts, 8 are valid after 6 rows, those at slots 0 to 3 of each
lane. After 12 rows the ring has wrapped, and the starts at rows 10 and 11
of each lane are not valid, since their windows would run from row 11, the
newest, into row 4, the oldest. A target stops at a
termination inside its window and bootstraps at a cut or at the window's
last row.

A ring, its draws and its windows are arrays, so a compiled loop carries the
ring as part of its state, as
[`examples/04-dqn`](../examples/04-dqn/main.ml) does, and
[`Fehu.Replay.add`](../lib/replay.mli) says when it writes in place.
[`examples/09-sac`](../examples/09-sac/main.ml) draws windows of one row.

## Prioritised draws

Starts index any array of `capacity · lanes` elements, such as the one
`valid` returns or a program's priorities, and a draw by weight is
`Nx.inverse_cdf` of weights that are 0 where `valid` is false (the Starts
and windows section of [`replay.mli`](../lib/replay.mli), and
`Nx.inverse_cdf` in [`nx.mli`](../../nx/lib/nx.mli)). This cell weighs start
`i` of the ring above by `i + 1` and draws 4 starts at stratified points, one
in each quarter of [0, 1). It then computes each start's importance weight
(w_min / w_i)^β, which prioritised replay multiplies into the start's loss
to undo the bias of drawing by weight, at β = 1:

```ocaml {.run}
let () =
  let ok = Fehu.Replay.valid ~window:3 ring in
  let priority = Nx.arange_f Nx.float64 1. 17. 1. in
  let w = Nx.where ok priority (Nx.zeros_like priority) in
  let u =
    Nx.div_s
      (Nx.add (Nx.arange_f Nx.float64 0. 4. 1.)
         (Nx.Rng.uniform ~key:(Nx.Rng.key 6) Nx.float64 [| 4 |]))
      4.
  in
  let starts = Nx.inverse_cdf w u in
  let smallest = Nx.min (Nx.where ok w (Nx.full_like w Float.infinity)) in
  Printf.printf "starts %s\nvalid %s\nweights %s\n" (Nx.to_string starts)
    (Nx.to_string (Nx.take starts ok))
    (Nx.to_string (Nx.div smallest (Nx.take starts w)))
```

```output
starts int64 [4] [9, 11, 13, 15]
valid bool [4] [true, true, true, true]
weights float64 [4] [0.1, 0.083333333, 0.071428571, 0.0625]
```

Every start drawn is valid, since an invalid one has weight 0. The weights
here are float64. A float32 prefix sum over 10⁶ weights is within γ(10⁶ − 1)
Σw, about 0.06 Σw, of the exact sum, against 1.1e-10 Σw at float64
(`Nx.inverse_cdf`'s bound). Prioritised replay raises each priority to a
power α to make its weight, and anneals β toward 1. Both, and the update of
each drawn start's priority to its TD error, are `draw` and `learn` in
[`examples/04-dqn`](../examples/04-dqn/main.ml).

## Rows from a dataset

Rows of recorded steps are made by `Fehu.Transition.v` from the record's
`terminated` and `truncated` flags. The program computes their `score` and
`length`, the running sum of each episode's rewards and its count of rows
from 1, and both restart after each end
([`Fehu.Transition.v`](../lib/transition.mli)). This cell builds rows from a
log of 6 steps of one recorder, an episode that terminated at step 2 and one
the recorder truncated at step 5, and computes their λ = 1 returns with a
stand-in next value of 5:

```ocaml {.run}
let () =
  let r = [| 1.; 0.; 2.; 1.; 1.; 1. |] in
  let terminated = [| false; false; true; false; false; false |] in
  let truncated = [| false; false; false; false; false; true |] in
  let score = Array.make 6 0. and length = Array.make 6 0L in
  for i = 0 to 5 do
    let first = i = 0 || terminated.(i - 1) || truncated.(i - 1) in
    score.(i) <- (if first then 0. else score.(i - 1)) +. r.(i);
    length.(i) <- Int64.succ (if first then 0L else length.(i - 1))
  done;
  let position = Nx.arange_f Nx.float32 0. 7. 1. in
  let t =
    Fehu.Transition.v
      ~observation:(Nx.slice [ R (0, 6) ] position)
      ~action:(Nx.zeros Nx.int64 [| 6 |])
      ~reward:(f32 r)
      ~terminated:(Nx.create Nx.bool [| 6 |] terminated)
      ~truncated:(Nx.create Nx.bool [| 6 |] truncated)
      ~next_observation:(Nx.slice [ R (1, 7) ] position)
      ~score:(f32 score)
      ~length:(Nx.create Nx.int64 [| 6 |] length)
  in
  Printf.printf "discount %s\nlast %s\nscore %s\nlength %s\n"
    (Nx.to_string t.discount) (Nx.to_string t.last) (Nx.to_string t.score)
    (Nx.to_string t.length);
  Nx.print
    (Fehu.Return.lambda ~gamma:0.9 ~lambda:1. ~reward:t.reward
       ~discount:t.discount ~last:t.last
       ~next_value:(Nx.full Nx.float32 [| 6 |] 5.))
```

```output
discount float32 [6] [1, 1, 0, 1, 1, 1]
last bool [6] [false, false, true, false, false, true]
score float32 [6] [1, 1, 3, 1, 2, 3]
length int64 [6] [1, 2, 3, 1, 2, 3]
float32 [6] [2.62, 1.8, 2, 6.3549995, 5.95, 5.5]
```

Row 2 terminated, so its `discount` is 0 and its return is its reward. Row 5
was truncated. Its `discount` is 1, and its return bootstraps from the next
value, 1 + 0.9 · 5 = 5.5.

## Costs

The benchmarks in [`bench/bench_fehu.ml`](../bench/bench_fehu.ml), compiled,
on one x86-64 desktop CPU, an Intel Core Ultra 5 235:

| Row | Work | Time |
|---|---|---|
| `return/lambda-128x4096` | `Fehu.Return.lambda` over rows `[128; 4096]` | 0.81 ms |
| `replay/uniform-1K` | `Fehu.Replay.uniform` of 256 starts among 2¹⁰ | 10 µs |
| `replay/uniform-1M` | `Fehu.Replay.uniform` of 256 starts among 2²⁰ | 10 µs |
| `replay/weighted-1M` | `Nx.inverse_cdf` of 256 points among 2²⁰ float64 weights | 1.0 ms |

A uniform draw costs the same among 2¹⁰ starts and 2²⁰, since it is one
`Nx.Rng.randint` over the starts drawn
([`Fehu.Replay.uniform`](../lib/replay.mli)). A draw by weight reads every
weight.

<!-- quill 346f33d89248dd10d56f2500d88b33b5 -->
