(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A tensor-parallel decode step over four software devices of one set, which
   nx.cpu computes: a Llama-shaped decoder whose projections are split by
   columns into the heads and by rows out of them, and whose caches are split on
   their kv-heads axis. It generates the tokens one device generates, and its
   pools stay split. Each device's piece of a donated pool lends its memory to
   the step's pool there (rune.mli), so the step writes its pools in place. *)

open Windtrap
open Kaun

type ('a, 'd) block = {
  attn_norm : ('a, 'd) Rms_norm.t;
  attn : ('a, 'd) Attention.t;
  ffn_norm : ('a, 'd) Rms_norm.t;
  gate : ('a, 'd) Linear.t;
  up : ('a, 'd) Linear.t;
  down : ('a, 'd) Linear.t;
}

type ('a, 'd) model = {
  tok : ('a, 'd) Embedding.t;
  blocks : ('a, 'd) block list;
  norm : ('a, 'd) Rms_norm.t;
}

let caches () = Nx.Ptree.list (Nx.Ptree.instantiate (module Attention.Cache))

let four =
  fixture (fun () ->
      Nx.devices
        (List.init 4 (fun i ->
             Result.get_ok (Rig.software (Printf.sprintf "kaun-tp-%d" i)))))

(* Four query heads and four kv-heads of two features: one of each per
   device. *)
let vocab = 17
and dim = 8
and head_dim = 2
and kv_dim = 8
and ffn = 16
and layers = 2

let rope () = Rope.make ~head_dim ~context:64 ()

let model () =
  Nx.Rng.with_key (Nx.Rng.key 40) @@ fun () ->
  let linear ~inputs ~outputs =
    Linear.make ~key:(Nx.Rng.next_key ()) ~bias:false ~inputs ~outputs
      Nx.float32
  in
  let block () =
    {
      attn_norm = Rms_norm.init ~dim Nx.Host.on;
      attn =
        Attention.make ~key:(Nx.Rng.next_key ()) ~bias:false ~kv_dim
          ~embed_dim:dim Nx.float32;
      ffn_norm = Rms_norm.init ~dim Nx.Host.on;
      gate = linear ~inputs:dim ~outputs:ffn;
      up = linear ~inputs:dim ~outputs:ffn;
      down = linear ~inputs:ffn ~outputs:dim;
    }
  in
  {
    tok = Embedding.init ~key:(Nx.Rng.next_key ()) ~vocab ~dim;
    blocks = List.init layers (fun _ -> block ());
    norm = Rms_norm.init ~dim Nx.Host.on;
  }

(* The weights where tensor parallelism puts them: into the heads and the hidden
   features cut along their outputs, out of them along their inputs, the rest a
   copy on each device. *)
let parallel (type d) (module Four : Nx.Devices with type d = d) m =
  let at p (l : _ Linear.t) = { Linear.w = Nx.place p l.w; b = None } in
  let columns = at (Four.split ~axis:0) and rows = at (Four.split ~axis:1) in
  let norm (n : _ Rms_norm.t) = { Rms_norm.gamma = Nx.place Four.on n.gamma } in
  let block b =
    {
      attn_norm = norm b.attn_norm;
      attn =
        {
          Attention.q = columns b.attn.q;
          k = columns b.attn.k;
          v = columns b.attn.v;
          out = rows b.attn.out;
        };
      ffn_norm = norm b.ffn_norm;
      gate = columns b.gate;
      up = columns b.up;
      down = rows b.down;
    }
  in
  {
    tok = { Embedding.table = Nx.place Four.on m.tok.table };
    blocks = List.map block m.blocks;
    norm = norm m.norm;
  }

(* The pools hold positions up to the rotation's context, [slots] of them at
   [at]. *)
let store = Cache_index.Positions { reach = None; every = 1; context = 64 }
let room at ~slots = Cache_index.room at (Counts (fun _ -> slots))

let cache dtype ~slots at =
  List.init layers (fun _ ->
      Attention.Cache.make ~kv_heads:(kv_dim / head_dim) ~head_dim
        (room at ~slots) dtype store)

(* A projection cut along its inputs asks for its sum, the devices' terms
   ({!Nx.Placement.partial}): the residual add keeps it, and one [close] after
   it closes the sublayer. Where no device cuts a projection's inputs, both are
   the identity. *)
let close x = Nx.place (Nx.Placement.closed (Nx.placement x)) x

let block ~rope b cache index x =
  let a, cache =
    Attention.cached ~head_dim ~rope ~sum:true b.attn cache index
      (Rms_norm.apply b.attn_norm x)
  in
  let x = close (Nx.add x a) in
  let h = Rms_norm.apply b.ffn_norm x in
  let mlp =
    Linear.apply ~sum:true b.down
      (Nx.mul (Fn.silu (Linear.apply b.gate h)) (Linear.apply b.up h))
  in
  (close (Nx.add x mlp), cache)

let cached ~rope m caches index ids =
  let x, rev =
    List.fold_left2
      (fun (x, cs) b c ->
        let x, c = block ~rope b c index x in
        (x, c :: cs))
      (Embedding.apply m.tok ids, [])
      m.blocks caches
  in
  (x, List.rev rev)

let logits m h =
  Linear.apply
    { Linear.w = m.tok.Embedding.table; b = None }
    (Rms_norm.apply m.norm h)

let int64s at shape a =
  Nx.place at (Nx.create Nx.int64 shape (Array.map Int64.of_int a))

(* The decode step of one lane in a room of [slots] positions: the last token's
   logits and its greedy id, the caches donated and returned. *)
let step ~rope ~slots m =
  let caches = caches () in
  let lanes =
    Cache_index.room Nx.Host.on (Lanes { batch = 1; length = slots })
  in
  let step =
    Rune.jit
      Nx.Ptree.(
        tensor @-> tensor @-> caches
        @-> returns (pair (pair tensor tensor) caches))
      (fun ids pos kv ->
        let h, kv = cached ~rope m kv (Cache_index.lanes lanes pos) ids in
        let scores = logits m (Nx.slice [ A; I (Nx.dim 1 ids - 1) ] h) in
        ((Nx.reshape [| 1; 1 |] (Nx.argmax ~axis:1 scores), scores), kv))
  in
  fun ids pos kv -> step ids pos (Nx.Ptree.donate caches kv)

(* A prompt and four generated tokens at the set of [at]: the ids and the logits
   each came from. *)
let generate ~slots ~at ~kv_at m =
  let step = step ~rope:(Rope.place at (rope ())) ~slots m in
  let start = [| 3; 14; 1 |] in
  let (id, scores), kv =
    step
      (int64s at [| 1; 3 |] start)
      (int64s at [| 1; 3 |] [| 0; 1; 2 |])
      (cache Nx.float32 ~slots kv_at)
  in
  let s = ref (id, kv) and out = ref [ (id, scores) ] in
  for n = 1 to 4 do
    let pos = int64s at [| 1; 1 |] [| Array.length start + n - 1 |] in
    let (id, scores), kv = step (fst !s) pos (snd !s) in
    out := (id, scores) :: !out;
    s := (id, kv)
  done;
  (List.rev !out, snd !s)

let test_generation_over_four_devices () =
  Compiled.here ();
  let module Four = (val four ()) in
  let m = model () and kv_heads = Four.split ~axis:1 in
  let one, _ = generate ~slots:8 ~at:Nx.Host.on ~kv_at:Nx.Host.on m in
  let four, kv =
    generate ~slots:8 ~at:Four.on ~kv_at:kv_heads (parallel (module Four) m)
  in
  List.iteri
    (fun i ((id, scores), (id', scores')) ->
      let msg what = Printf.sprintf "token %d, %s" i what in
      equal ~msg:(msg "id") (array int64) (Nx.to_array id) (Nx.to_array id');
      equal ~msg:(msg "logits")
        (array (float 1e-5))
        (Nx.to_array scores) (Nx.to_array scores'))
    (List.combine one four);
  let placement =
    Testable.make ~pp:Nx.Placement.pp ~equal:(fun a b -> Nx.Placement.equal a b)
  in
  List.iter
    (fun (c : _ Attention.Cache.t) ->
      equal ~msg:"keys stay split on their kv-heads" placement kv_heads
        (Nx.placement c.keys);
      equal ~msg:"values stay split on their kv-heads" placement kv_heads
        (Nx.placement c.values))
    kv

(* The model at bfloat16: each leaf cast. *)
let bfloat16 m =
  let bf x = Nx.cast Nx.bfloat16 x in
  let linear (l : _ Linear.t) = { Linear.w = bf l.w; b = None } in
  let norm (n : _ Rms_norm.t) = { Rms_norm.gamma = bf n.gamma } in
  let block b =
    {
      attn_norm = norm b.attn_norm;
      attn =
        {
          Attention.q = linear b.attn.q;
          k = linear b.attn.k;
          v = linear b.attn.v;
          out = linear b.attn.out;
        };
      ffn_norm = norm b.ffn_norm;
      gate = linear b.gate;
      up = linear b.up;
      down = linear b.down;
    }
  in
  {
    tok = { Embedding.table = bf m.tok.Embedding.table };
    blocks = List.map block m.blocks;
    norm = norm m.norm;
  }

(* At bfloat16 the prompt's logits over four devices, against one device's: the
   largest gap, a baseline, printed with [%h] to be exact on every system. The
   gap is the row projections': each rounds every device's term into bfloat16
   and adds the four in bfloat16, which the norms, the attention and the head
   carry to the logits. Attention adds none of it where nx.cpu computes it, as
   [test_attention_over_heads] shows. *)
let test_bfloat16 () =
  Compiled.here ();
  let module Four = (val four ()) in
  let m = bfloat16 (model ()) in
  let slots = 8 in
  let first ~at ~kv_at m =
    let step = step ~rope:(Rope.place at (rope ())) ~slots m in
    let (_, scores), _ =
      step
        (int64s at [| 1; 3 |] [| 3; 14; 1 |])
        (int64s at [| 1; 3 |] [| 0; 1; 2 |])
        (cache Nx.bfloat16 ~slots kv_at)
    in
    Nx.to_array (Nx.cast Nx.float64 (Nx.place Nx.Host.on scores))
  in
  let one = first ~at:Nx.Host.on ~kv_at:Nx.Host.on m in
  let four =
    first ~at:Four.on ~kv_at:(Four.split ~axis:1) (parallel (module Four) m)
  in
  let gap = ref 0. in
  Array.iteri (fun i w -> gap := Float.max !gap (Float.abs (w -. four.(i)))) one;
  expect (Printf.sprintf "largest gap %h" !gap)
  @@ __POS_OF__ {|
    largest gap 0x1.a1p-6
  |}

(* One row projection at bfloat16: [x] of ones against a column of [1, 2^-8,
   2^-8, 2^-8], one entry on each device. Asked for its sum, each device's term
   is exact in bfloat16, and {!Nx.place} closes the terms from the first, one
   bfloat16 addition each: [1 + 2^-8] is a tie that rounds to the even [1], and
   so twice more, giving [1], within [γ(4, u) Σ|term|], [u = 2^-8], of the exact
   [1 + 3 2^-8]. Closed in float32 and rounded once, the product is the tie [1 +
   3 2^-8], which rounds to the even [1 + 2^-6]. *)
let test_row_projection () =
  let module Four = (val four ()) in
  let tiny = Float.ldexp 1. (-8) in
  let l =
    {
      Linear.w =
        Nx.place (Four.split ~axis:1)
          (Nx.create Nx.bfloat16 [| 1; 4 |] [| 1.; tiny; tiny; tiny |]);
      b = None;
    }
  in
  let x = Nx.place Four.on (Nx.ones Nx.bfloat16 [| 1; 4 |]) in
  let read y = Nx.item [ 0; 0 ] (Nx.place Nx.Host.on (close y)) in
  equal ~msg:"the sum, closed in bfloat16" float_exact 1.
    (read (Linear.apply ~sum:true l x));
  equal ~msg:"closed in float32" float_exact
    (1. +. (4. *. tiny))
    (read (Linear.apply l x))

(* Composites over a cut contracting axis *)

(* Values in [-1, 1) from [seed]. *)
let values seed shape =
  let st = Random.State.make [| seed |] in
  let n = Array.fold_left ( * ) 1 shape in
  Nx.create Nx.float32 shape
    (Array.init n (fun _ -> Random.State.float st 2. -. 1.))

let u32 = Float.ldexp 1. (-24)
let gamma n = n *. u32 /. (1. -. (n *. u32))

(* One device's result [want] against four's [got]; a NaN equals nothing. *)
let within ~msg ~tol want got =
  equal ~msg
    (array (float tol))
    (Nx.to_array want)
    (Nx.to_array (Nx.place Nx.Host.on got))

(* Attention over heads cut across four devices, at bfloat16 under a causal mask
   with grouped heads: each device computes its heads' rows as one device does
   (nx.mli's routing, nx_cpu.mli's attention), so the result is one device's,
   bit for bit. *)
let test_attention_over_heads () =
  let module Four = (val four ()) in
  let bf16 x = Nx.cast Nx.bfloat16 x in
  let q = bf16 (values 3 [| 2; 8; 3; 2 |]) in
  let k = bf16 (values 4 [| 2; 4; 5; 2 |]) in
  let v = bf16 (values 5 [| 2; 4; 5; 3 |]) in
  let bits x =
    Array.map Int64.bits_of_float
      (Nx.to_array (Nx.cast Nx.float64 (Nx.place Nx.Host.on x)))
  in
  let one = Attention.attend ~mask:Nx.causal q (Nx.Dense { k; v }) in
  let cut = Four.split ~axis:1 in
  let four =
    Attention.attend ~mask:Nx.causal (Nx.place cut q)
      (Nx.Dense { k = Nx.place cut k; v = Nx.place cut v })
  in
  equal ~msg:"one device's bits" (array int64) (bits one) (bits four)

(* Attention reads each query and key whole: with [q] and [k] cut along their
   [d] features it raises at the call. *)
let test_attention_refuses_a_cut () =
  let module Four = (val four ()) in
  let q = values 0 [| 2; 3; 8 |] and k = values 1 [| 2; 5; 8 |] in
  let v = values 2 [| 2; 5; 4 |] in
  let cut = Four.split ~axis:2 in
  raises_match (Exn.invalid_arg ~sub:"Nx.attention") (fun () ->
      Attention.scaled_dot_product_attention (Nx.place cut q) (Nx.place cut k)
        (Nx.place Four.on v))

(* An attention layer of 4 heads over 8 features with drawn biases. *)
let biased_layer seed =
  let linear i =
    {
      Linear.w = values (seed + i) [| dim; dim |];
      b = Some (values (seed + 10 + i) [| dim |]);
    }
  in
  { Attention.q = linear 0; k = linear 1; v = linear 2; out = linear 3 }

(* The layer where tensor parallelism puts it: q, k and v cut along their
   outputs, one head on each device, and the output projection along its inputs,
   its bias whole on every device. *)
let heads_cut (type d) (module Four : Nx.Devices with type d = d)
    (p : _ Attention.t) =
  let outputs (l : _ Linear.t) =
    {
      Linear.w = Nx.place (Four.split ~axis:0) l.w;
      b = Option.map (Nx.place (Four.split ~axis:0)) l.b;
    }
  in
  {
    Attention.q = outputs p.q;
    k = outputs p.k;
    v = outputs p.v;
    out =
      {
        Linear.w = Nx.place (Four.split ~axis:1) p.out.w;
        b = Option.map (Nx.place Four.on) p.out.b;
      };
  }

(* An output projection cut along its inputs and asked for its sum, then closed,
   sums the same [K + 1 = 9] terms as one device, the bias once, in another
   order, each device computing its heads as one device does. Both are within
   [γ(9, u) S] of the exact sum, [S = |b| + K max|o| max|w|] and [o] the heads,
   so they differ by at most twice that. A bias added on every device would be
   three biases off. *)
let sum_bound (p : _ Attention.t) heads =
  let largest t = Nx.item [] (Nx.max (Nx.abs t)) in
  2. *. gamma 9.
  *. (largest (Option.get p.out.b) +. (8. *. largest heads *. largest p.out.w))

let test_apply_sum () =
  let module Four = (val four ()) in
  let p = biased_layer 20 and x = values 30 [| 2; 3; dim |] in
  let one = Attention.apply ~head_dim ~mask:Nx.causal p x in
  let four =
    Attention.apply ~head_dim ~mask:Nx.causal ~sum:true
      (heads_cut (module Four) p)
      (Nx.place Four.on x)
  in
  (* Each head's output averages values, so it is below the largest value. *)
  within ~msg:"apply"
    ~tol:(sum_bound p (Attention.split ~head_dim p.v x))
    one (close four)

let test_merge_sum () =
  let module Four = (val four ()) in
  let p = biased_layer 40 and y = values 50 [| 2; 4; 3; head_dim |] in
  let one = Attention.merge p.out y in
  let four =
    Attention.merge ~sum:true (heads_cut (module Four) p).out
      (Nx.place (Four.split ~axis:1) y)
  in
  within ~msg:"merge" ~tol:(sum_bound p y) one (close four)

(* A convolution with [x] and the filters cut along their input channels,
   channels last: the product closes, so the result is one device's within twice
   the contraction's bound over its [K = c kh kw] products of entries in [-1,
   1], [γ(K + 1, 2u) K], and the bias's rounding on either side. *)
let law_conv (c, seed) =
  cover "4 channels" (c = 4);
  cover "8 channels" (c = 8);
  let module Four = (val four ()) in
  let kh = 2 and kw = 3 in
  let x = values seed [| 2; 5; 6; c |] in
  let p =
    {
      Conv.w = values (seed + 1) [| 3; kh; kw; c |];
      b = Some (values (seed + 2) [| 3 |]);
    }
  in
  let one = Conv.apply p x in
  let cut = Four.split ~axis:3 in
  let four =
    Conv.apply
      { Conv.w = Nx.place cut p.w; b = Option.map (Nx.place Four.on) p.b }
      (Nx.place cut x)
  in
  let k = Float.of_int (c * kh * kw) in
  let tol = (2. *. gamma (2. *. (k +. 1.)) *. k) +. (2. *. u32 *. (k +. 1.)) in
  within ~msg:"conv" ~tol one four

(* A cache whose pools are cut along their slots attends as on one device, eager
   and compiled: each device reads the slots the table names from the devices
   that hold them. *)
let test_pools_cut_along_slots () =
  Compiled.here ();
  let module Four = (val four ()) in
  let p =
    Attention.make ~key:(Nx.Rng.key 3) ~bias:false ~kv_dim:8 ~embed_dim:dim
      Nx.float32
  in
  let x =
    Nx.Rng.with_key (Nx.Rng.key 4) (fun () ->
        Nx.Rng.normal Nx.float32 [| 1; 3; dim |])
  in
  let run ~jit at at_pools =
    let p = Nx.Ptree.place (module Attention) at p in
    let c =
      Attention.Cache.make ~kv_heads:4 ~head_dim (room at_pools ~slots:8)
        Nx.float32 store
    in
    (* Each token writes the slot the table names at its position. *)
    let pos = int64s at [| 1; 3 |] [| 0; 1; 2 |] in
    let slots = int64s at [| 1; 3 |] [| 6; 1; 4 |] in
    let table = int64s at [| 1; 4 |] [| 6; 1; 4; -1 |] in
    let call p c pos table slots x =
      let index, _ = Cache_index.make ~pos [ (Any store, table, slots) ] in
      fst (Attention.cached ~head_dim p c index x)
    in
    let call =
      if not jit then call
      else
        Rune.jit
          Nx.Ptree.(
            instantiate (module Attention)
            @-> instantiate (module Attention.Cache)
            @-> tensor @-> tensor @-> tensor @-> tensor @-> returns tensor)
          call
    in
    Nx.to_array (call p c pos table slots (Nx.place at x))
  in
  let one = run ~jit:false Nx.Host.on Nx.Host.on in
  equal ~msg:"one device's bits" (array float_exact) one
    (run ~jit:false Four.on (Four.split ~axis:0));
  equal ~msg:"compiled"
    (array (float 1e-5))
    one
    (run ~jit:true Four.on (Four.split ~axis:0))

let () =
  exit
    (run "kaun decode over devices"
       [
         group "tensor parallelism"
           [
             test "generation over four devices"
               test_generation_over_four_devices;
             test "a bfloat16 prompt over four devices" test_bfloat16;
             test "bfloat16 attention over heads cut across four devices"
               test_attention_over_heads;
             test "a bfloat16 row projection's sum rounds each term"
               test_row_projection;
           ];
         group "a cache cut along its slots"
           [
             test "attends as on one device, eager and compiled"
               test_pools_cut_along_slots;
           ];
         group "a cut contracting axis"
           [
             test "attention reads q and k whole" test_attention_refuses_a_cut;
             test "an attention layer's sum gives one device's result"
               test_apply_sum;
             test "merge's sum gives one device's result" test_merge_sum;
             prop "a convolution gives one device's result within its roundings"
               (Gen.pair
                  (Gen.map (fun b -> if b then 4 else 8) Gen.bool)
                  (Gen.int_range 0 1_000_000))
               law_conv;
           ];
       ])
