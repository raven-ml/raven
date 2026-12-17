(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Schedule = Schedule

(* Helpers *)

(* A parameter structure may carry leaves that are not parameters: an RNG key
   threaded through a compiled step, a step counter, a batch of indices. Rune
   does not differentiate them — their slot in the gradient structure holds
   zeros — and an optimizer must not update them either. Adam's square root over
   an integer leaf is meaningless, and even plain descent would round its step
   into the value. Carry them instead. Float and complex leaves step. *)
let updates (type a b d) (p : (a, b, d) Nx.t) =
  match Nx.Dtype.kind (Nx.dtype p) with
  | Float | Complex -> true
  | Signed | Unsigned | Boolean -> false

(* Validation *)

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

(* [num x] is the shortest decimal that reads as [x], the same on every system.
   [Printf]'s [%g] is the C library's, which under mingw-w64 writes three
   exponent digits: 1e+006. *)
let num x = Format.asprintf "%a" (Nx.Dtype.pp_value Nx.float64) x

(* Each check holds for NaN by failing its comparison: NaN is in no range. *)
let validate_positive ctx name value =
  if not (value > 0.0) then
    invalid_argf "%s: expected %s > 0.0, got %s" ctx name (num value)

let validate_non_negative ctx name value =
  if not (value >= 0.0) then
    invalid_argf "%s: expected %s >= 0.0, got %s" ctx name (num value)

let validate_unit_interval ctx name value =
  if not (value >= 0.0 && value < 1.0) then
    invalid_argf "%s: expected 0.0 <= %s < 1.0, got %s" ctx name (num value)

let validate_positive_finite ctx name value =
  if not (value > 0.0 && Float.is_finite value) then
    invalid_argf "%s: expected 0.0 < %s < infinity, got %s" ctx name
      (num value)

(* Optimizers over parameter structures (Nx.Ptree.t). Optimizer state is itself
   parameter-shaped, and every scalar that changes across steps — the bias
   corrections, the step counter — is a tensor leaf, so a training step is a
   pure function of (params, state) that traces under Rune.jit. *)

(* Values that share the parameters' skeleton. A step flattens the parameters
   and every other value once, checks that each has the parameters' skeleton,
   then walks the parameters, taking one tensor of each other value per leaf, of
   the parameter's dtype. At a leaf it steps, it checks each tensor's shape too:
   the arithmetic would broadcast another. *)

let describe path =
  match Nx.Ptree.Path.segments path with
  | [] -> "the root"
  | _ -> Nx.Ptree.Path.to_string path

let aligned fn p skeleton name x =
  let leaves, k = Nx.Ptree.flatten p x in
  match
    Nx.Ptree.Skeleton.diff ~this:("in " ^ name) k ~that:"in the parameters"
      skeleton
  with
  | None -> leaves
  | Some m -> invalid_arg (fn ^ ": " ^ m)

let take (type a b d) fn name path (x : (a, b, d) Nx.t) rest : (a, b, d) Nx.t =
  match !rest with
  | [] -> invalid_arg (fn ^ ": the structure's walk visited one value two ways")
  | Nx.P y :: tail -> (
      rest := tail;
      match Nx.Dtype.equal_witness (Nx.dtype x) (Nx.dtype y) with
      | Some Equal -> y
      | None ->
          invalid_argf "%s: %s: %s in %s, %s in the parameters" fn
            (describe path)
            (Nx.Dtype.name (Nx.dtype y))
            name
            (Nx.Dtype.name (Nx.dtype x)))

let check_shape fn name path expected y =
  if Nx.shape y <> expected then
    invalid_arg
      (Format.asprintf "%s: %s: shape %a in %s, expected %a" fn (describe path)
         Nx.pp_shape (Nx.shape y) name Nx.pp_shape expected)

(* A step computes at float32, or at float64 for a float64 or complex128 leaf,
   and returns each leaf at its own dtype. Float16 and bfloat16 leaves round
   once, when the result is stored: at their dtype, Adam's [eps = 1e-8] rounds
   to zero in float16 and [b2 = 0.999] to one in bfloat16. *)
type ('w, 'd) compute = (float, 'w, 'd) Nx.t

(* Stochastic rounding *)

(* A float16 or bfloat16 store rounds the float32 value [x], between two
   neighbouring values [lo < x < hi] of the dtype, to [hi] with probability
   [(x - lo) / (hi - lo)] and to [lo] otherwise, so that it is [x] in
   expectation (Croci et al., "Stochastic rounding: implementation, error
   analysis and applications", R. Soc. Open Sci. 2022, §6.1). Rounding to
   nearest loses every update below half a spacing: a bfloat16 weight of 1
   under Adam at a rate of 1e-3 never moves, and a second moment under
   [b2 = 0.999] never decays (Zamirai et al., "Revisiting BFloat16 Training",
   2020, §3.2).

   Each store takes 16 random bits per element from {!Nx.Rng.bits}, where a
   32-bit word costs one Threefry block. A leaf's stores in one step are
   numbered, the parameter 0 and the state's part [i] then [i + 1], and store
   [k] takes the low half of a word of its own, word [k], drawn at its shape:
   the draws are elementwise, the same at every placement. One store reads each
   word, so a compiled step computes it in that store's kernel. Two stores
   halving one word would save Adam one block an element of its three, but a
   compiled step stores a word that two kernels read, four bytes an element. Two
   elements per word would halve the blocks, but splitting a draw across
   elements needs an axis no placement cuts.

   Every word's key is the step's base key, which holds the state's counter,
   folded with a 62-bit FNV-1a hash of the leaf's path and the word: a
   function of the step's inputs, so a step is deterministic and a checkpoint
   resumes bit for bit, and of the path rather than the leaf's position, so a
   leaf added to the structure leaves the others' draws alone. *)

(* FNV-1a over 64 bits (Fowler, Noll and Vo): its constants fix the hash across
   OCaml versions, which [Hashtbl.hash] does not. *)
let fnv_offset = 0xcbf29ce484222325L
let fnv_prime = 0x100000001b3L

let fnv1a h s =
  let byte h c =
    Int64.mul (Int64.logxor h (Int64.of_int (Char.code c))) fnv_prime
  in
  String.fold_left byte h s

(* The hash of word [j] of the draws at [path], in [0, 2^62). Each segment
   ends in a zero byte, so the field ["a.b"] and the fields [a] then [b] hash
   apart. *)
let path_hash path j =
  let segment h : Nx.Ptree.Path.seg -> int64 = function
    | Field s -> fnv1a h ("f" ^ s ^ "\000")
    | Index i -> fnv1a h (Printf.sprintf "i%d\000" i)
  in
  let h = List.fold_left segment fnv_offset (Nx.Ptree.Path.segments path) in
  Int64.to_int (fnv1a h (Printf.sprintf "w%d" j)) land max_int

(* The words of the base key: a constant and the counter. *)
let base_word = 0x76656761l

(* [base counter] is a step's base key, made where the counter lies, once. *)
let base counter =
  lazy
    (Nx.Rng.of_tensor (Nx.stack [ Nx.scalar_like counter base_word; counter ]))

(* [draws base path k y] is the 16 random bits per element of [y], the value
   that store [k] at [path] stores, as a uint32 below [2^16]: the low half of
   word [k], drawn where [y] lies. *)
let draws base path k (y : (float, _, _) Nx.t) =
  let key = Nx.Rng.fold_in (Lazy.force base) (path_hash path k) in
  let w = Nx.Rng.bits_at (Nx.placement y) ~key (Nx.shape y) in
  Nx.cast Nx.uint32 (Nx.cast Nx.uint16 w)

let bfloat16_largest = 0x1.fep127

(* Bfloat16 is float32's top 16 bits, sign and magnitude. Adding [u], 16
   random bits, to [x]'s bits and keeping the top 16 rounds the magnitude up
   to the next bfloat16 value where the sum carries into bit 16, with
   probability (x's low 16 bits) / 2^16, and down otherwise: that probability
   is [(|x| - lo) / (hi - lo)] in every binade, subnormals included. Up to the
   largest finite magnitude the carry stops below the sign bit; above it, and
   for NaN and the infinities, the store is the cast's. *)
let bfloat16_store x u =
  let sum = Nx.add (Nx.bitcast Nx.uint32 x) u in
  let rounded = Nx.bitcast Nx.bfloat16 (Nx.cast Nx.uint16 (Nx.rshift sum 16)) in
  Nx.where
    (Nx.less_equal_s (Nx.abs x) bfloat16_largest)
    rounded (Nx.cast Nx.bfloat16 x)

(* Float16's exponent is narrower than float32's, so its store picks between
   the nearest value [r] and its other neighbour [n]: [r]'s bits stepped one
   away from zero where [|x| >= |r|], toward it otherwise, in a format of sign
   and magnitude whose cast keeps [x]'s sign, zeros included. It takes [n]
   where [u / 2^16 < |x - r| / |n - r|], at most a half, exact at float32. The
   ratio is a multiple of [2^-13] for a normal [x], so the probability is
   exact, and within [2^-16] of it at the subnormals. NaN, the infinities and
   values the cast rounds to one make the ratio NaN or zero, keeping [r]. *)
let float16_store x u =
  let r = Nx.cast Nx.float16 x in
  let r32 = Nx.cast Nx.float32 r and b = Nx.bitcast Nx.int16 r in
  let away = Nx.greater_equal (Nx.abs x) (Nx.abs r32) in
  let n =
    Nx.bitcast Nx.float16 (Nx.where away (Nx.add_s b 1) (Nx.sub_s b 1))
  in
  let gap = Nx.abs (Nx.sub (Nx.cast Nx.float32 n) r32) in
  let ratio = Nx.div (Nx.abs (Nx.sub x r32)) gap in
  let u = Nx.mul_s (Nx.cast Nx.float32 u) 0x1p-16 in
  Nx.where (Nx.less u ratio) n r

(* [store draw k like y] is [y], at its compute dtype, stored at [like]'s
   dtype as store [k] of its leaf. *)
let store (type a b c e d)
    (draw : int -> (float, Nx.float32_elt, d) Nx.t -> d Nx.uint32_t) k
    (like : (a, b, d) Nx.t) (y : (c, e, d) Nx.t) : (a, b, d) Nx.t =
  match (Nx.dtype like, Nx.dtype y) with
  | Float16, Float32 -> float16_store y (draw k y)
  | Bfloat16, Float32 -> bfloat16_store y (draw k y)
  | dt, _ -> Nx.cast dt y

(* The compute dtypes, as a witness a step's arithmetic is written against. *)
type _ wide = F32 : Nx.float32_elt wide | F64 : Nx.float64_elt wide

let dtype : type w. w wide -> (float, w) Nx.dtype = function
  | F32 -> Nx.float32
  | F64 -> Nx.float64

(* Whether a step takes a parameter of dtype [dt]. An 8- or 4-bit store rounds
   to nearest, which loses every update below half a spacing, an eighth of a
   float8_e5m2 parameter at worst: training stops and nothing shows it.

   A float16 leaf cannot hold an average of squared gradients: about [(1 - b2)
   g^2] after Adam's first step, it is below float16's least subnormal, [2^-24],
   for [|g|] under about [8e-3], and stores zero, where the step divides by its
   root. Rounding stochastically keeps it unbiased but mostly zero, which [1 /
   sqrt] does not average away (Li et al., "Memory Efficient Optimizers with
   4-bit States", NeurIPS 2023, §4.1, the zero-point problem). Bfloat16 has
   float32's range. *)
let steps (type b) ~squared (dt : (float, b) Nx.dtype) =
  match dt with
  | Bfloat16 | Float32 | Float64 -> true
  | Float16 -> not squared
  | Float8_e5m2 | Float8_e4m3fn | Float4_e2m1fn -> false

let check_dtype (type a b d) fn ~squared path (x : (a, b, d) Nx.t) =
  let dt = Nx.dtype x in
  match Nx.Dtype.kind dt with
  | Float when not (steps ~squared dt) ->
      let name = Nx.Dtype.name dt in
      invalid_argf
        "%s: %s: cannot step a %s parameter; keep it at bfloat16 or float32 \
         and cast it to %s inside the objective"
        fn (describe path) name name
  | Float | Complex | Signed | Unsigned | Boolean -> ()

(* [leafwise fn p ~counter ~params ~grads parts ~f] steps [params] leaf by leaf.
   [parts] are the state's values of the parameters' skeleton, each with its
   name for errors. At a float leaf, [f path leaf w x g s] takes the parameter's
   path, the parameter [leaf] as it is stored, and the parameter [x], its
   gradient and its leaf of each part, in order, cast to the compute dtype [w].
   It returns the new parameter and the parts' new leaves, which are stored back
   at the leaf's dtype, a half one with draws keyed by [counter]. [leaf] is read
   for its shape and dtype alone: a step asks its rules with them ([asks]). A
   part [f] returns as it took it, or as the gradient, is the input itself, with
   nothing drawn. With [squared], the parts average squared gradients. A leaf
   whose dtype the step does not take raises ([check_dtype]). At a leaf of shape
   [shape], where the parts have the shapes [held], they must have the shapes
   [shapes shape held], by default [shape] each.

   A complex leaf steps as its real and imaginary parts, two real coordinates
   per element, stacked along a new first axis: [f] sees the leaf of real
   parameters a real optimizer would, and the complex [leaf]. Its gradient
   there is the conjugate of Rune's: the gradient of a real objective of
   [z = x + iy] is [∂f/∂x - i ∂f/∂y], whose parts' gradient is
   [(∂f/∂x, ∂f/∂y)], so the step descends along the conjugate. Other leaves
   pass through unchanged. The result is the new parameters and the new
   parts. *)
let leafwise ?(squared = false)
    ?(shapes = fun shape held -> Array.map (fun _ -> shape) held) fn p ~counter
    ~params ~grads parts
    ~(f :
       'a 'b 'w.
       Nx.Ptree.Path.t ->
       ('a, 'b, 'd) Nx.t ->
       'w wide ->
       ('w, 'd) compute ->
       ('w, 'd) compute ->
       ('w, 'd) compute array ->
       ('w, 'd) compute * ('w, 'd) compute array) =
  let skeleton = snd (Nx.Ptree.flatten p params) in
  let aligned name x = ref (aligned fn p skeleton name x) in
  let grads = aligned "the gradients" grads in
  let parts = Array.of_list parts in
  let leaves = Array.map (fun (name, x) -> (name, aligned name x)) parts in
  let parts' = Array.map (fun _ -> ref []) parts in
  let base = base counter in
  let real (type b w) path (w : w wide) (x : (float, b, _) Nx.t) g s =
    let wide = dtype w in
    let g' = Nx.cast wide g and s' = Array.map (Nx.cast wide) s in
    let x', t = f path x w (Nx.cast wide x) g' s' in
    match Nx.dtype x with
    | Float16 | Bfloat16 ->
        let draw = draws base path in
        let part i y =
          if y == s'.(i) then s.(i)
          else if y == g' then g
          else store draw (i + 1) x y
        in
        (store draw 0 x x', Array.mapi part t)
    | dt -> (Nx.cast dt x', Array.map (Nx.cast dt) t)
  in
  let complex (type b w) path (w : w wide) (x : (Complex.t, b, _) Nx.t) g s =
    let dt = Nx.dtype x and wide = dtype w in
    let parts z = Nx.stack [ Nx.real wide z; Nx.imag wide z ] in
    let join r = Nx.complex dt ~re:(Nx.get [ 0 ] r) ~im:(Nx.get [ 1 ] r) in
    let g = Nx.stack [ Nx.real wide g; Nx.neg (Nx.imag wide g) ] in
    let x, s = f path x w (parts x) g (Array.map parts s) in
    (join x, Array.map join s)
  in
  let step (type a b) path (x : (a, b, _) Nx.t) (g : (a, b, _) Nx.t)
      (s : (a, b, _) Nx.t array) :
      (a, b, _) Nx.t * (a, b, _) Nx.t array =
    let dt = Nx.dtype x in
    match (Nx.Dtype.kind dt, dt) with
    | Float, Float64 -> real path F64 x g s
    | Float, _ -> real path F32 x g s
    | Complex, Complex128 -> complex path F64 x g s
    | Complex, _ -> complex path F32 x g s
    | (Signed | Unsigned | Boolean), _ -> (x, s)
  in
  let update path x =
    check_dtype fn ~squared path x;
    let g = take fn "the gradients" path x grads in
    let s = Array.map (fun (name, rest) -> take fn name path x rest) leaves in
    if updates x then begin
      let shape = Nx.shape x in
      check_shape fn "the gradients" path shape g;
      let expected = shapes shape (Array.map Nx.shape s) in
      Array.iteri
        (fun i y -> check_shape fn (fst leaves.(i)) path expected.(i) y)
        s
    end;
    let x, s = step path x g s in
    Array.iteri (fun i y -> parts'.(i) := Nx.P y :: !(parts'.(i))) s;
    x
  in
  let params = Nx.Ptree.map p update params in
  let rebuild i (_, like) = Nx.Ptree.rebuild p ~like (List.rev !(parts'.(i))) in
  (params, Array.mapi rebuild parts)

(* [asks rule path leaf] is [rule]'s answer for the parameter [leaf] at [path],
   and [true], with nothing asked, for a step given no rule. *)
let asks rule path leaf =
  match rule with None -> true | Some rule -> rule path (Nx.shape leaf)

(* A scalar of the step counter, computed once per step at each compute dtype
   that asks for it. *)
type 'd counted = {
  f32 : 'd Nx.float32_t Lazy.t;
  f64 : 'd Nx.float64_t Lazy.t;
}

let counted (f : 'w. (float, 'w) Nx.dtype -> ('w, 'd) compute) =
  { f32 = lazy (f Nx.float32); f64 = lazy (f Nx.float64) }

let at : type w d. d counted -> w wide -> (w, d) compute =
 fun c -> function F32 -> Lazy.force c.f32 | F64 -> Lazy.force c.f64

(* [one_minus_exp x] is [1 - exp x] for [x <= 0] without the cancellation of
   subtracting from one: [-expm1 x], with [expm1] written with [exp] and [log]
   as [(u - 1) x / log u] for [u = exp x], whose rounding errors cancel. It is
   [x] where [u] rounds to one, and [u - 1] below [-1], which loses nothing and
   stays defined where [u] underflows to zero. *)
let one_minus_exp x =
  let u = Nx.exp x in
  let near = Nx.div (Nx.mul (Nx.sub_s u 1.0) x) (Nx.log u) in
  let expm1 = Nx.where (Nx.equal_s u 1.0) x near in
  Nx.neg (Nx.where (Nx.less_s x (-1.0)) (Nx.sub_s u 1.0) expm1)

(* [counter fn p params] is a step counter of zero whole on every device of the
   parameters' set, so that it, and the scalars a step makes of it, stand
   beside a leaf on any of those devices. *)
let counter fn p params =
  match fst (Nx.Ptree.flatten p params) with
  | Nx.P x :: _ ->
      let every = Nx.Placement.(on (devices (Nx.placement x))) in
      Nx.scalar_at every Nx.int32 0l
  | [] -> invalid_arg (fn ^ ": the parameters hold no array")

(* Gradient transformations *)

let clip_by_global_norm p ~max_norm grads =
  validate_positive "Vega.clip_by_global_norm" "max_norm" max_norm;
  match fst (Nx.Ptree.flatten p grads) with
  | [] -> grads
  | _ :: _ ->
      (* The norm is accumulated at float32, which every device computes. *)
      let norm = Nx.Ptree.norm p Nx.float32 grads in
      let factor =
        Nx.where
          (Nx.greater_s norm max_norm)
          (Nx.rdiv_s max_norm norm) (Nx.ones_like norm)
      in
      Nx.Ptree.scale p factor grads

(* A complex gradient is clipped part by part, as two real coordinates. A leaf
   that is neither float nor complex passes through. *)
let clip (type a b d) ~max (g : (a, b, d) Nx.t) : (a, b, d) Nx.t =
  let dt = Nx.dtype g in
  match Nx.Dtype.kind dt with
  | Complex ->
      let (Nx.Dtype.Any_float f) = Nx.Dtype.part dt in
      let part z = Nx.clamp ~min:(-.max) ~max (z f g) in
      Nx.complex dt ~re:(part Nx.real) ~im:(part Nx.imag)
  | Float ->
      let of_float = Nx.Dtype.of_float dt in
      Nx.clamp ~min:(of_float (-.max)) ~max:(of_float max) g
  | Signed | Unsigned | Boolean -> g

let clip_by_value p ~max grads =
  validate_positive "Vega.clip_by_value" "max" max;
  Nx.Ptree.map p (fun _ g -> clip ~max g) grads

(* Loss scaling *)

module Loss_scale = struct
  type 'd t = { scale : 'd Nx.float32_t; good_steps : 'd Nx.int32_t }

  (* Static scales are marked by [good_steps = -1]: the mark is itself a tensor,
     so [adjust] can pass them through with [Nx.where] arithmetic instead of
     control flow — under [jit] the state is an ordinary input, not a trace-time
     constant. *)

  let make at v good_steps =
    {
      scale = Nx.scalar_at at Nx.float32 v;
      good_steps = Nx.scalar_at at Nx.int32 good_steps;
    }

  let static at v =
    validate_positive "Vega.Loss_scale.static" "scale" v;
    make at v (-1l)

  let dynamic ?(init = 32768.0) at =
    validate_positive "Vega.Loss_scale.dynamic" "init" init;
    make at init 0l

  let walk c { scale; good_steps } =
    let open Nx.Ptree.Walk in
    let scale = field c "scale" tensor scale in
    let good_steps = field c "good_steps" tensor good_steps in
    { scale; good_steps }

  (* A scaled loss past the range of a dtype without infinities would be stored
     as the largest value it holds, and the gradients be wrong with nothing to
     see. *)
  let scale t x =
    let dt = Nx.dtype x in
    if not (Nx.Dtype.float_format dt).infinities then
      invalid_argf
        "Vega.Loss_scale.scale: expected a loss whose dtype has infinities, \
         got %s"
        (Nx.Dtype.name dt);
    Nx.mul x (Nx.cast dt t.scale)

  (* A gradient narrower than float32 divides at float32: the scale, [2^16]
     after one growth from the default, is infinite at float16 and float8_e5m2,
     which would take every gradient to zero and count the step as finite. *)
  let unscaled (type a b d) scale (g : (a, b, d) Nx.t) : (a, b, d) Nx.t =
    let dt = Nx.dtype g in
    match (Nx.Dtype.kind dt, dt) with
    | Float, (Float32 | Float64) | Complex, _ -> Nx.div g (Nx.cast dt scale)
    | Float, _ -> Nx.cast dt (Nx.div (Nx.cast Nx.float32 g) scale)
    | (Signed | Unsigned | Boolean), _ -> g

  let unscale p t grads = Nx.Ptree.map p (fun _ g -> unscaled t.scale g) grads

  let all_finite p t grads =
    Nx.Ptree.fold p
      (fun _ g acc -> Nx.logical_and acc (Nx.all (Nx.isfinite g)))
      grads
      (Nx.scalar_at (Nx.placement t.scale) Nx.bool true)

  let adjust ~growth_interval ~growth_factor ~backoff_factor t ~finite =
    let dynamic = Nx.greater_equal_s t.good_steps 0l in
    let good = Nx.add_s t.good_steps 1l in
    let grow = Nx.greater_equal_s good (Int32.of_int growth_interval) in
    let scale_fin = Nx.where grow (Nx.mul_s t.scale growth_factor) t.scale in
    let good_fin = Nx.where grow (Nx.zeros_like good) good in
    let scale' = Nx.where finite scale_fin (Nx.mul_s t.scale backoff_factor) in
    let good' = Nx.where finite good_fin (Nx.zeros_like good) in
    {
      scale = Nx.where dynamic scale' t.scale;
      good_steps = Nx.where dynamic good' t.good_steps;
    }

  (* The update is computed whatever [finite] is and selected leaf by leaf, so
     the step has no control flow and compiles once. Every tensor of [x] is
     selected, the optimizer's counters with the rest. *)
  let step ?(growth_interval = 2000) ?(growth_factor = 2.0)
      ?(backoff_factor = 0.5) p s t ~grads update x =
    if growth_interval <= 0 then
      invalid_argf "Vega.Loss_scale.step: expected growth_interval > 0, got %d"
        growth_interval;
    validate_positive "Vega.Loss_scale.step" "growth_factor" growth_factor;
    validate_positive "Vega.Loss_scale.step" "backoff_factor" backoff_factor;
    let grads = unscale p t grads in
    let finite = all_finite p t grads in
    let x =
      Nx.Ptree.map2 s (fun _ x' x -> Nx.where finite x' x) (update grads) x
    in
    (x, adjust ~growth_interval ~growth_factor ~backoff_factor t ~finite)
end

(* Rates *)

let rate v =
  validate_non_negative "Vega.rate" "v" v;
  let r = Nx.scalar Nx.float32 v in
  fun step -> Nx.place (Nx.beside step) r

(* Shared arithmetic of the steps *)

(* [scalar fn name x] is [x], and raises unless [x] is a scalar: the arithmetic
   would broadcast the parameters to another shape. *)
let scalar fn name x =
  if Nx.ndim x <> 0 then
    invalid_arg
      (Format.asprintf "%s: expected a scalar %s, got shape %a" fn name
         Nx.pp_shape (Nx.shape x));
  x

(* [rate_at fn name r step] is the rate [r], the argument [name], at the counter
   [step]. *)
let rate_at fn name r step = scalar fn name (r (scalar fn "step" step))

(* [zeros p x] is [x] with every tensor zeroed. *)
let zeros p x = Nx.Ptree.map p (fun _ t -> Nx.zeros_like t) x

(* [descend ~lr x d] is [x - lr * d], the rate cast to [x]'s dtype. *)
let descend ~lr x d = Nx.sub x (Nx.mul d (Nx.cast (Nx.dtype x) lr))

(* [decay_at fn ~default weight_decay counter] is the weight decay at the
   counter, [rate default] when the step was given none, at each compute
   dtype. *)
let decay_at fn ~default weight_decay counter =
  match weight_decay with
  | Some wd ->
      let r = rate_at fn "weight_decay" wd counter in
      counted (fun dt -> Nx.cast dt r)
  | None ->
      let r = rate default counter in
      counted (fun dt -> Nx.cast dt r)

(* [decayed wd w ~decays x u] is [u + wd * x], the decay term added to the
   direction [u] of the leaf [x] at the compute dtype [w], for a leaf that
   [decays]. Another leaf's direction is [u] itself: the term is left out,
   since [u + 0 * x] is NaN at an infinite [x]. *)
let decayed wd w ~decays x u =
  if decays then Nx.add u (Nx.mul x (at wd w)) else u

(* [ema b m x] is [b * m + (1 - b) * x]: the moving average [m] after [x]. *)
let ema b m x = Nx.add (Nx.mul_s m b) (Nx.mul_s x (1.0 -. b))

(* The layer-wise trust ratio of LARS and LAMB: [coefficient * |x| / |u|] for
   the leaf [x] and its update [u], or [1] when either norm is zero, as a scalar
   at [x]'s dtype. The guard keeps the division defined: a zero leaf takes the
   plain step, and a zero update stays zero. *)
let trust_ratio ~coefficient x u =
  let norm t = Nx.sqrt (Nx.sum (Nx.mul t t)) in
  let xn = norm x and un = norm u in
  Nx.where
    (Nx.logical_and (Nx.greater_s xn 0.0) (Nx.greater_s un 0.0))
    (Nx.div (Nx.mul_s xn coefficient) un)
    (Nx.ones_like xn)

(* SGD and LARS *)

type ('p, 'd) sgd_state = { velocity : 'p; step : 'd Nx.int32_t }

module Sgd_state = struct
  type ('p, 'd) t = ('p, 'd) sgd_state

  let walk c st =
    let open Nx.Ptree.Walk in
    let velocity = field c "velocity" leaf st.velocity in
    let step = field c "step" tensor st.step in
    { velocity; step }
end

let sgd_ptree p = Nx.Ptree.nest (module Sgd_state) p

let velocity_init fn p params =
  { velocity = zeros p params; step = counter fn p params }

let sgd_init p params = velocity_init "Vega.sgd_init" p params

let sgd_step p ~lr ?(momentum = 0.0) st ~params ~grads =
  let fn = "Vega.sgd_step" in
  let lr = rate_at fn "lr" lr st.step in
  validate_unit_interval fn "momentum" momentum;
  let step = Nx.add_s st.step 1l in
  if momentum = 0.0 then
    (* Plain gradient descent: the velocity is exactly the gradient. Skipping
       the [momentum * v + g] arithmetic avoids touching (and, under [jit],
       capturing) the velocity tensors at all. *)
    let f _ _ _ x g _ = (descend ~lr x g, [||]) in
    let params, _ = leafwise fn p ~counter:st.step ~params ~grads [] ~f in
    (* The velocity a later step with momentum reads holds what [leafwise]'s
       would: a complex leaf's descent coordinates, the conjugate gradient. *)
    let velocity = Nx.Ptree.map p (fun _ g -> Nx.conjugate g) grads in
    (params, { velocity; step })
  else
    let f _ _ _ x g s =
      let v = Nx.add (Nx.mul_s s.(0) momentum) g in
      (descend ~lr x v, [| v |])
    in
    let params, parts =
      leafwise fn p ~counter:st.step ~params ~grads
        [ ("the velocity", st.velocity) ]
        ~f
    in
    (params, { velocity = parts.(0); step })

let lars_init p params = velocity_init "Vega.lars_init" p params

let lars_step p ~lr ?(momentum = 0.9) ?(trust_coefficient = 0.001)
    ?weight_decay ?decays ?adapts ?(nesterov = false) st ~params ~grads =
  let fn = "Vega.lars_step" in
  let lr = rate_at fn "lr" lr st.step in
  let wd = decay_at fn ~default:0.01 weight_decay st.step in
  validate_unit_interval fn "momentum" momentum;
  validate_positive_finite fn "trust_coefficient" trust_coefficient;
  let f path leaf w x g s =
    let decays = asks decays path leaf in
    let u = decayed wd w ~decays x g in
    let u =
      if asks adapts path leaf then
        Nx.mul u (trust_ratio ~coefficient:trust_coefficient x u)
      else u
    in
    let v = Nx.add (Nx.mul_s s.(0) momentum) u in
    let d = if nesterov then Nx.add u (Nx.mul_s v momentum) else v in
    (descend ~lr x d, [| v |])
  in
  let params, parts =
    leafwise fn p ~counter:st.step ~params ~grads
      [ ("the velocity", st.velocity) ]
      ~f
  in
  (params, { velocity = parts.(0); step = Nx.add_s st.step 1l })

(* Muon *)

(* The odd quintic [a s + b s^3 + c s^5] that the iteration applies to each
   singular value, and the number of times it does (Jordan et al., "Muon: An
   optimizer for hidden layers in neural networks", 2024). From a value in
   [1/300; 1] it ends in [0.68; 1.21]. *)
let muon_a = 3.4445
let muon_b = -4.7750
let muon_c = 2.0315
let muon_iterations = 5

(* The root mean square of a full-rank step's elements, per unit of rate: the
   factor [u vᵀ] of a matrix of [m] rows and [n] columns has elements of root
   mean square [1 / sqrt (max m n)], and the step scales it by
   [0.2 * sqrt (max m n)] (Liu et al., "Muon is Scalable for LLM Training",
   2025, §2.2). *)
let muon_rms = 0.2

(* The axis of a matrix that a Gram product sums over. *)
type matrix_axis = Rows | Columns

(* [muon_odd gram] is [b A + c A A], the square that a step of the iteration
   multiplies the matrix by, for the Gram square [A = gram]. Local to
   [muon_direction], it would be a field of [iterate]'s closure. *)
let muon_odd gram =
  Nx.add (Nx.mul_s gram muon_b) (Nx.mul_s (Nx.matmul gram gram) muon_c)

(* [muon_direction ~summed d] is Muon's direction for each matrix of [d], of
   [m] rows and [n] columns over its last two axes: [muon_rms * sqrt (max m n)]
   times an approximation of the orthogonal factor [u vᵀ] of the matrix
   [u s vᵀ].

   The iteration starts from the matrix over its Frobenius norm, whose
   singular values lie in [0; 1]. The matrix is first divided by its greatest
   magnitude [top], so that the norm of the quotient, between [1] and
   [sqrt (m n)], neither overflows nor underflows for any finite matrix. The
   squares are summed along one axis, then the other: a sum's error bound
   grows with its number of terms ([Nx]'s reductions), so the norm's follows
   the longer axis, where a sum over both would follow the element count.
   The start is zero where [top] is below the least positive normal float of
   [d]'s dtype, the one the leaf computes at, a bound that a device which
   flushes subnormals shares with one that keeps them. A NaN [top] is not
   below it and goes on to the division, so a matrix that holds a NaN is NaN
   throughout, and so is one that holds an infinity, whose quotient by itself
   is NaN.

   Each of the five steps is three products. The first forms a Gram square
   [A] of the matrix and alone sums over the axis [summed]. [A = x xᵀ] sums
   over the columns and steps to [a x + (b A + c A A) x]. [A = xᵀ x] sums
   over the rows and steps to [a x + x (b A + c A A)]. The two steps are
   equal in exact arithmetic. Over matrices cut across devices along
   [summed], the first product sums by partials into a square whole on each
   device, and each device computes its window of the other two, so only
   the partial sums move ([Nx]'s routing). Cut along the other axis, the
   first product has no placement and raises. *)
let muon_direction ~summed d =
  let rank = Nx.ndim d in
  let m = Nx.dim (rank - 2) d and n = Nx.dim (rank - 1) d in
  (* Matrices of no element have no greatest one, and nothing to step. *)
  if Nx.numel d = 0 then d
  else
    let least = (Nx.Dtype.float_format (Nx.dtype d)).min_normal in
    let top = Nx.max ~axes:[ -2; -1 ] ~keepdims:true (Nx.abs d) in
    let q = Nx.div d top in
    let squares = Nx.sum ~axes:[ -1 ] ~keepdims:true (Nx.mul q q) in
    let norm = Nx.sqrt (Nx.sum ~axes:[ -2 ] ~keepdims:true squares) in
    let start =
      Nx.where (Nx.less_s top least) (Nx.zeros_like d) (Nx.div q norm)
    in
    let iterate x =
      let t = Nx.matrix_transpose x in
      let step =
        match summed with
        | Columns -> Nx.matmul (muon_odd (Nx.matmul x t)) x
        | Rows -> Nx.matmul x (muon_odd (Nx.matmul t x))
      in
      Nx.add (Nx.mul_s x muon_a) step
    in
    let rec times k x = if k = 0 then x else times (k - 1) (iterate x) in
    Nx.mul_s
      (times muon_iterations start)
      (muon_rms *. Float.sqrt (Float.of_int (Int.max m n)))

(* [muon_stacks fn stacks path shape] is the number of leading axes along
   which the leaf at [path], of [shape], stacks its matrices: [stacks]'
   answer, and none for a leaf of two axes where the step was given no
   rule. A leaf of two axes admits [0] alone, so a rule that answers more for
   a stack of vectors raises. *)
let muon_stacks fn stacks path shape =
  let rank = Array.length shape in
  let refuse fmt =
    Format.kasprintf invalid_arg ("%s: %s: " ^^ fmt) fn (describe path)
  in
  if rank < 2 then
    refuse
      "shape %a has fewer than two axes, so it holds no matrix; step this \
       leaf in another part"
      Nx.pp_shape shape;
  match stacks with
  | None when rank = 2 -> 0
  | None ->
      refuse
        "shape %a has more than two axes; pass ~stacks to say how it stacks \
         its matrices"
        Nx.pp_shape shape
  | Some rule ->
      let k = rule path shape in
      if rank = 2 && k <> 0 then
        refuse
          "~stacks gave %d for shape %a, expected 0: a leaf of two axes is \
           one matrix; step a stack of vectors in another part"
          k Nx.pp_shape shape;
      if k < 0 || k > rank - 2 then
        refuse "~stacks gave %d for shape %a, expected 0 to %d" k Nx.pp_shape
          shape (rank - 2);
      k

(* A complex leaf's momentum cut along [axes] of its matrices has no form
   that computes where it lies: its real form joins its parts along both. *)
let refuse_complex_cut fn path axes =
  invalid_argf
    "%s: %s: the complex leaf's momentum is cut across devices along %s of its \
     matrices; place the leaf, its gradient and its velocity with the rows \
     and the columns whole on each device"
    fn (describe path) axes

(* [muon_summed fn path ~complex ~m ~n x] is the axis that the Gram products
   of the leaf at [path] sum over, [x] its momentum as matrices of [m] rows
   and [n] columns over its last two axes. It is the axis of the matrices
   that [x]'s placement cuts across devices, so that the leaf steps where it
   lies ([muon_direction]). Where the placement cuts neither, it is the
   longer axis, the columns of square matrices, whose Gram square is the
   smaller.

   A momentum cut along both axes has no form that computes where it lies,
   nor has a complex leaf's cut along either. The momentum lies where the
   gradient and the velocity put it, so a refusal names it and the three
   values to place. *)
let muon_summed fn path ~complex ~m ~n x =
  let rows = Nx.ndim x - 2 and cut = Nx.Placement.cut_axes (Nx.placement x) in
  match (complex, List.mem rows cut, List.mem (rows + 1) cut) with
  | _, false, false -> if m <= n then Columns else Rows
  | false, true, false -> Rows
  | false, false, true -> Columns
  | false, true, true ->
      invalid_argf
        "%s: %s: the leaf's momentum is cut across devices along the rows and \
         the columns of its matrices; place the leaf, its gradient and its \
         velocity with the rows or the columns whole on each device"
        fn (describe path)
  | true, true, false -> refuse_complex_cut fn path "the rows"
  | true, false, true -> refuse_complex_cut fn path "the columns"
  | true, true, true -> refuse_complex_cut fn path "the rows and the columns"

(* [real_form z] is the real matrices [[re, -im]; [im, re]] by which the
   complex matrices [z] act on their real coordinates, [z] given as its parts
   [re] and [im] stacked along a first axis. [complex_form] is its inverse on
   such matrices of [2m] rows and [2n] columns: the first block column. *)
let real_form z =
  let re = Nx.get [ 0 ] z and im = Nx.get [ 1 ] z in
  Nx.concatenate ~axis:(-2)
    [
      Nx.concatenate ~axis:(-1) [ re; Nx.neg im ];
      Nx.concatenate ~axis:(-1) [ im; re ];
    ]

let complex_form ~m ~n x =
  let lead = List.init (Nx.ndim x - 2) (fun _ -> Nx.A) in
  let rows i = Nx.slice (lead @ [ Nx.R (i * m, (i + 1) * m); Nx.R (0, n) ]) x in
  Nx.stack [ rows 0; rows 1 ]

let is_complex (type a b d) (x : (a, b, d) Nx.t) =
  match Nx.Dtype.kind (Nx.dtype x) with
  | Complex -> true
  | Float | Signed | Unsigned | Boolean -> false

let muon_init p params = velocity_init "Vega.muon_init" p params

let muon_step p ~lr ?(momentum = 0.95) ?weight_decay ?decays ?stacks
    ?(nesterov = true) st ~params ~grads =
  let fn = "Vega.muon_step" in
  let lr = rate_at fn "lr" lr st.step in
  let wd = decay_at fn ~default:0.01 weight_decay st.step in
  validate_unit_interval fn "momentum" momentum;
  let f path leaf w x g s =
    let shape = Nx.shape leaf in
    let rank = Array.length shape in
    let k = muon_stacks fn stacks path shape in
    let v = Nx.add (Nx.mul_s s.(0) momentum) g in
    let d = if nesterov then Nx.add g (Nx.mul_s v momentum) else v in
    (* The leaf read as matrices: [k] axes of stacks, the next as rows, the
       rest merged as columns. A complex leaf's parts keep their first axis.
       [ds] is the momentum of each matrix. *)
    let m = shape.(k) in
    let n = Array.fold_left ( * ) 1 (Array.sub shape (k + 1) (rank - k - 1)) in
    let matrices = Array.append (Array.sub shape 0 k) [| m; n |] in
    let complex = is_complex leaf in
    let as_matrices =
      if complex then Array.append [| 2 |] matrices else matrices
    in
    let ds = Nx.reshape as_matrices d in
    let summed = muon_summed fn path ~complex ~m ~n ds in
    let u =
      if complex then complex_form ~m ~n (muon_direction ~summed (real_form ds))
      else muon_direction ~summed ds
    in
    let u = Nx.reshape (Nx.shape d) u in
    let decays = asks decays path leaf in
    (descend ~lr x (decayed wd w ~decays x u), [| v |])
  in
  let params, parts =
    leafwise fn p ~counter:st.step ~params ~grads
      [ ("the velocity", st.velocity) ]
      ~f
  in
  (params, { velocity = parts.(0); step = Nx.add_s st.step 1l })

(* The Adam family: Adam, AdamW, RAdam and LAMB *)

type ('p, 'd) adam_state = { mu : 'p; nu : 'p; step : 'd Nx.int32_t }

module Adam_state = struct
  type ('p, 'd) t = ('p, 'd) adam_state

  let walk c st =
    let open Nx.Ptree.Walk in
    let mu = field c "mu" leaf st.mu in
    let nu = field c "nu" leaf st.nu in
    let step = field c "step" tensor st.step in
    { mu; nu; step }
end

let adam_ptree p = Nx.Ptree.nest (module Adam_state) p

let moments_init fn p params =
  { mu = zeros p params; nu = zeros p params; step = counter fn p params }

let adam_init p params = moments_init "Vega.adam_init" p params

(* [bias_correction step b] is [1 - b^t] at the counter [t = step], as [-expm1
   (t ln b)]: [1 - pow b t] would lose the digits that matter to cancellation,
   since [b^t] is within [1e-3] of one for Adam's [b2] and small [t]. *)
let bias_correction step b =
  counted (fun dt ->
      one_minus_exp (Nx.mul_s (Nx.cast dt step) (Float.log b)))

(* One step of Adam's moments over every leaf, shared by the family: [apply
   path leaf w x mu_hat nu_hat] is the new parameter from the old one and the
   bias-corrected moments, [path] and [leaf] as [leafwise] passes them. The
   corrections derive from the state's counter inside the step, so the whole
   step traces under jit and the state carries nothing the counter does not
   already determine. *)
let adam_update fn p ~b1 ~b2
    ~(apply :
       'a 'b 'w.
       Nx.Ptree.Path.t ->
       ('a, 'b, 'd) Nx.t ->
       'w wide ->
       ('w, 'd) compute ->
       ('w, 'd) compute ->
       ('w, 'd) compute ->
       ('w, 'd) compute) st
    ~params ~grads =
  let step = Nx.add_s st.step 1l in
  let c1 = bias_correction step b1 and c2 = bias_correction step b2 in
  let f path leaf w x g s =
    let m = ema b1 s.(0) g and n = ema b2 s.(1) (Nx.mul g g) in
    ( apply path leaf w x (Nx.div m (at c1 w)) (Nx.div n (at c2 w)),
      [| m; n |] )
  in
  let params, parts =
    leafwise ~squared:true fn p ~counter:st.step ~params ~grads
      [ ("mu", st.mu); ("nu", st.nu) ]
      ~f
  in
  (params, { mu = parts.(0); nu = parts.(1); step })

let validate_adam fn ~b1 ~b2 ~eps =
  validate_unit_interval fn "b1" b1;
  validate_unit_interval fn "b2" b2;
  validate_positive fn "eps" eps

(* Adam's direction from the bias-corrected moments. *)
let adam_direction ~eps mu_hat nu_hat =
  Nx.div mu_hat (Nx.add_s (Nx.sqrt nu_hat) eps)

let adam_step p ~lr ?(b1 = 0.9) ?(b2 = 0.999) ?(eps = 1e-8) st ~params ~grads =
  let fn = "Vega.adam_step" in
  let lr = rate_at fn "lr" lr st.step in
  validate_adam fn ~b1 ~b2 ~eps;
  let apply _ _ _ x mu_hat nu_hat =
    descend ~lr x (adam_direction ~eps mu_hat nu_hat)
  in
  adam_update fn p ~b1 ~b2 ~apply st ~params ~grads

let adamw_init p params = moments_init "Vega.adamw_init" p params

let adamw_step p ~lr ?(b1 = 0.9) ?(b2 = 0.999) ?(eps = 1e-8) ?weight_decay
    ?decays st ~params ~grads =
  let fn = "Vega.adamw_step" in
  let lr = rate_at fn "lr" lr st.step in
  let wd = decay_at fn ~default:0.01 weight_decay st.step in
  validate_adam fn ~b1 ~b2 ~eps;
  let apply path leaf w x mu_hat nu_hat =
    let decays = asks decays path leaf in
    descend ~lr x (decayed wd w ~decays x (adam_direction ~eps mu_hat nu_hat))
  in
  adam_update fn p ~b1 ~b2 ~apply st ~params ~grads

let radam_init p params = moments_init "Vega.radam_init" p params

(* The first step at which [rho] reaches 5, where RAdam starts rectifying. It
   depends on [b2] alone, so it is found on the host in float64 and the step
   compares it with the integer counter, exactly whatever the leaves' dtype.
   [rho] rises with [t] towards [rho_inf], so the search ends; it never reaches
   5 when [rho_inf] does not exceed it. *)
let radam_switch b2 =
  let rho_inf = (2.0 /. (1.0 -. b2)) -. 1.0 in
  let rho t =
    let x = t *. Float.log b2 in
    rho_inf -. (2.0 *. t *. Float.exp x /. -.Float.expm1 x)
  in
  let rec first t =
    if t >= Int32.to_int Int32.max_int then Int32.max_int
    else if rho (float t) >= 5.0 then Int32.of_int t
    else first (t + 1)
  in
  if rho_inf <= 5.0 then Int32.max_int else first 1

let radam_step p ~lr ?(b1 = 0.9) ?(b2 = 0.999) ?(eps = 1e-8) st ~params ~grads =
  let fn = "Vega.radam_step" in
  let lr = rate_at fn "lr" lr st.step in
  validate_adam fn ~b1 ~b2 ~eps;
  let rho_inf = (2.0 /. (1.0 -. b2)) -. 1.0 in
  let step = Nx.add_s st.step 1l in
  let rectified = Nx.greater_equal_s step (radam_switch b2) in
  let r =
    counted (fun dt ->
        let t = Nx.cast dt step in
        let x = Nx.mul_s t (Float.log b2) in
        let tail =
          Nx.div (Nx.mul (Nx.mul_s t 2.0) (Nx.exp x)) (one_minus_exp x)
        in
        let rho = Nx.rsub_s rho_inf tail in
        let k = rho_inf /. ((rho_inf -. 4.0) *. (rho_inf -. 2.0)) in
        Nx.sqrt
          (Nx.div
             (Nx.mul_s (Nx.mul (Nx.sub_s rho 4.0) (Nx.sub_s rho 2.0)) k)
             rho))
  in
  let apply _ _ w x mu_hat nu_hat =
    let rectification = Nx.mul (at r w) (adam_direction ~eps mu_hat nu_hat) in
    descend ~lr x (Nx.where rectified rectification mu_hat)
  in
  adam_update fn p ~b1 ~b2 ~apply st ~params ~grads

let lamb_init p params = moments_init "Vega.lamb_init" p params

let lamb_step p ~lr ?(b1 = 0.9) ?(b2 = 0.999) ?(eps = 1e-8) ?weight_decay
    ?decays ?adapts st ~params ~grads =
  let fn = "Vega.lamb_step" in
  let lr = rate_at fn "lr" lr st.step in
  let wd = decay_at fn ~default:0.01 weight_decay st.step in
  validate_adam fn ~b1 ~b2 ~eps;
  let apply path leaf w x mu_hat nu_hat =
    let decays = asks decays path leaf in
    let u = decayed wd w ~decays x (adam_direction ~eps mu_hat nu_hat) in
    descend ~lr x
      (if asks adapts path leaf then
         Nx.mul u (trust_ratio ~coefficient:1.0 x u)
       else u)
  in
  adam_update fn p ~b1 ~b2 ~apply st ~params ~grads

(* RMSprop *)

type ('p, 'd) rmsprop_state = { nu : 'p; velocity : 'p; step : 'd Nx.int32_t }

module Rmsprop_state = struct
  type ('p, 'd) t = ('p, 'd) rmsprop_state

  let walk c st =
    let open Nx.Ptree.Walk in
    let nu = field c "nu" leaf st.nu in
    let velocity = field c "velocity" leaf st.velocity in
    let step = field c "step" tensor st.step in
    { nu; velocity; step }
end

let rmsprop_ptree p = Nx.Ptree.nest (module Rmsprop_state) p

let rmsprop_init p params =
  {
    nu = zeros p params;
    velocity = zeros p params;
    step = counter "Vega.rmsprop_init" p params;
  }

let rmsprop_step p ~lr ?(decay = 0.9) ?(eps = 1e-8) ?(momentum = 0.0) st ~params
    ~grads =
  let fn = "Vega.rmsprop_step" in
  let lr = rate_at fn "lr" lr st.step in
  validate_unit_interval fn "decay" decay;
  validate_positive fn "eps" eps;
  validate_unit_interval fn "momentum" momentum;
  let f _ _ _ x g s =
    let nu = ema decay s.(0) (Nx.mul g g) in
    let u = Nx.div g (Nx.add_s (Nx.sqrt nu) eps) in
    let v =
      if momentum = 0.0 then u else Nx.add (Nx.mul_s s.(1) momentum) u
    in
    (descend ~lr x v, [| nu; v |])
  in
  let parts = [ ("nu", st.nu); ("the velocity", st.velocity) ] in
  let params, parts =
    leafwise ~squared:true fn p ~counter:st.step ~params ~grads parts ~f
  in
  (params, { nu = parts.(0); velocity = parts.(1); step = Nx.add_s st.step 1l })

(* Adagrad *)

type ('p, 'd) adagrad_state = { sum_of_squares : 'p; step : 'd Nx.int32_t }

module Adagrad_state = struct
  type ('p, 'd) t = ('p, 'd) adagrad_state

  let walk c st =
    let open Nx.Ptree.Walk in
    let sum_of_squares = field c "sum_of_squares" leaf st.sum_of_squares in
    let step = field c "step" tensor st.step in
    { sum_of_squares; step }
end

let adagrad_ptree p = Nx.Ptree.nest (module Adagrad_state) p

let adagrad_init p params =
  {
    sum_of_squares = zeros p params;
    step = counter "Vega.adagrad_init" p params;
  }

let adagrad_step p ~lr ?(eps = 1e-8) st ~params ~grads =
  let fn = "Vega.adagrad_step" in
  let lr = rate_at fn "lr" lr st.step in
  validate_positive fn "eps" eps;
  let f _ _ _ x g s =
    let s = Nx.add s.(0) (Nx.mul g g) in
    let d = Nx.div g (Nx.add_s (Nx.sqrt s) eps) in
    (descend ~lr x d, [| s |])
  in
  let parts = [ ("sum_of_squares", st.sum_of_squares) ] in
  let params, parts =
    leafwise ~squared:true fn p ~counter:st.step ~params ~grads parts ~f
  in
  (params, { sum_of_squares = parts.(0); step = Nx.add_s st.step 1l })

(* Adan *)

type ('p, 'd) adan_state = {
  mu : 'p;
  delta : 'p;
  nu : 'p;
  prev_grads : 'p;
  step : 'd Nx.int32_t;
}

module Adan_state = struct
  type ('p, 'd) t = ('p, 'd) adan_state

  let walk c st =
    let open Nx.Ptree.Walk in
    let mu = field c "mu" leaf st.mu in
    let delta = field c "delta" leaf st.delta in
    let nu = field c "nu" leaf st.nu in
    let prev_grads = field c "prev_grads" leaf st.prev_grads in
    let step = field c "step" tensor st.step in
    { mu; delta; nu; prev_grads; step }
end

let adan_ptree p = Nx.Ptree.nest (module Adan_state) p

let adan_init p params =
  {
    mu = zeros p params;
    delta = zeros p params;
    nu = zeros p params;
    prev_grads = zeros p params;
    step = counter "Vega.adan_init" p params;
  }

let adan_step p ~lr ?(b1 = 0.98) ?(b2 = 0.92) ?(b3 = 0.99) ?(eps = 1e-8)
    ?weight_decay ?decays st ~params ~grads =
  let fn = "Vega.adan_step" in
  let lr = rate_at fn "lr" lr st.step in
  let wd = decay_at fn ~default:0.02 weight_decay st.step in
  validate_unit_interval fn "b1" b1;
  validate_unit_interval fn "b2" b2;
  validate_unit_interval fn "b3" b3;
  validate_positive fn "eps" eps;
  let f path leaf w x g s =
    let dg = Nx.sub g s.(3) in
    let mu = ema b1 s.(0) g and delta = ema b2 s.(1) dg in
    let ahead = Nx.add g (Nx.mul_s dg b2) in
    let nu = ema b3 s.(2) (Nx.mul ahead ahead) in
    let d =
      Nx.div
        (Nx.add mu (Nx.mul_s delta b2))
        (Nx.add_s (Nx.sqrt nu) eps)
    in
    let decays = asks decays path leaf in
    (descend ~lr x (decayed wd w ~decays x d), [| mu; delta; nu; g |])
  in
  let parts =
    [
      ("mu", st.mu);
      ("delta", st.delta);
      ("nu", st.nu);
      ("prev_grads", st.prev_grads);
    ]
  in
  let params, parts =
    leafwise ~squared:true fn p ~counter:st.step ~params ~grads parts ~f
  in
  let step = Nx.add_s st.step 1l in
  ( params,
    {
      mu = parts.(0);
      delta = parts.(1);
      nu = parts.(2);
      prev_grads = parts.(3);
      step;
    } )

(* Lion *)

type ('p, 'd) lion_state = { mu : 'p; step : 'd Nx.int32_t }

module Lion_state = struct
  type ('p, 'd) t = ('p, 'd) lion_state

  let walk c st =
    let open Nx.Ptree.Walk in
    let mu = field c "mu" leaf st.mu in
    let step = field c "step" tensor st.step in
    { mu; step }
end

let lion_ptree p = Nx.Ptree.nest (module Lion_state) p
let lion_init p params =
  { mu = zeros p params; step = counter "Vega.lion_init" p params }

let lion_step p ~lr ?(b1 = 0.9) ?(b2 = 0.99) st ~params ~grads =
  let fn = "Vega.lion_step" in
  let lr = rate_at fn "lr" lr st.step in
  validate_unit_interval fn "b1" b1;
  validate_unit_interval fn "b2" b2;
  let f _ _ _ x g s =
    (descend ~lr x (Nx.sign (ema b1 s.(0) g)), [| ema b2 s.(0) g |])
  in
  let params, parts =
    leafwise fn p ~counter:st.step ~params ~grads [ ("mu", st.mu) ] ~f
  in
  (params, { mu = parts.(0); step = Nx.add_s st.step 1l })

(* Adafactor *)

type ('p, 'd) adafactor_state = {
  nu_row : 'p;
  nu_col : 'p;
  nu : 'p;
  step : 'd Nx.int32_t;
}

module Adafactor_state = struct
  type ('p, 'd) t = ('p, 'd) adafactor_state

  let walk c st =
    let open Nx.Ptree.Walk in
    let nu_row = field c "nu_row" leaf st.nu_row in
    let nu_col = field c "nu_col" leaf st.nu_col in
    let nu = field c "nu" leaf st.nu in
    let step = field c "step" tensor st.step in
    { nu_row; nu_col; nu; step }
end

let adafactor_ptree p = Nx.Ptree.nest (module Adafactor_state) p

(* A factored leaf keeps its statistics in [nu_row] and [nu_col], any other in
   [nu], and the parts a leaf does not use hold a scalar zero. So the state
   records which leaves are factored: those of two or more axes whose [nu] is a
   scalar. A leaf the step does not update is never factored and holds zeros of
   its own shape in every part, as it does in every other state. *)
let adafactor_init p ?(factored = true) params =
  let factors x = factored && updates x && Nx.ndim x >= 2 in
  let unused x =
    if updates x then Nx.scalar_like x (Nx.Dtype.zero (Nx.dtype x))
    else Nx.zeros_like x
  in
  (* A statistic is a sum of zeros over its axis, shaped and placed where the
     step's means of squared gradients will lie. *)
  let factor axis x =
    if factors x then
      Nx.sum ~axes:[ Nx.ndim x - axis ] ~keepdims:true (Nx.zeros_like x)
    else unused x
  in
  {
    nu_row = Nx.Ptree.map p (fun _ x -> factor 1 x) params;
    nu_col = Nx.Ptree.map p (fun _ x -> factor 2 x) params;
    nu =
      Nx.Ptree.map p
        (fun _ x -> if factors x then unused x else Nx.zeros_like x)
        params;
    step = counter "Vega.adafactor_init" p params;
  }

(* [adafactor_shapes shape held] is the shapes of [nu_row], [nu_col] and [nu] at
   a leaf of [shape], factored if the shapes [held] say so. *)
let adafactor_shapes shape held =
  let n = Array.length shape in
  if n >= 2 && held.(2) = [||] then
    let mean axis = Array.mapi (fun i d -> if i = axis then 1 else d) shape in
    [| mean (n - 1); mean (n - 2); [||] |]
  else [| [||]; [||]; shape |]

(* Raises unless [eps] is a normal number of [dt], the dtype a leaf computes in.
   Below it the column factor [sqrt (mean_c nu_row') / sqrt nu_col'], bounded by
   [sqrt (max_finite / eps)], can overflow beside a zero gradient, and a
   subnormal [eps] flushes to zero where the device flushes. *)
let normal_eps fn path dt eps =
  let { Nx.Dtype.min_normal; max_finite; _ } = Nx.Dtype.float_format dt in
  if not (eps >= min_normal && eps <= max_finite) then
    invalid_argf "%s: %s: expected eps a normal %s number, in [%s, %s], got %s"
      fn (describe path) (Nx.Dtype.name dt) (num min_normal) (num max_finite)
      (num eps)

let adafactor_step p ~lr ?(decay_rate = 0.8) ?(eps = 1e-30)
    ?(clipping_threshold = 1.0) st ~params ~grads =
  let fn = "Vega.adafactor_step" in
  let lr = rate_at fn "lr" lr st.step in
  validate_positive fn "decay_rate" decay_rate;
  validate_positive fn "eps" eps;
  validate_positive fn "clipping_threshold" clipping_threshold;
  let step = Nx.add_s st.step 1l in
  (* An average keeps [1 - t^-decay_rate] of its old value and takes
     [t^-decay_rate] of the new one, [exp e] for [e = -decay_rate log t]. *)
  let exponent dt =
    Nx.mul_s (Nx.log (Nx.cast dt step)) (-.decay_rate)
  in
  let keep = counted (fun dt -> one_minus_exp (exponent dt)) in
  let fresh = counted (fun dt -> Nx.exp (exponent dt)) in
  (* A leaf of no element has nothing to average: it steps to itself and keeps
     its state, where its means would be NaN. *)
  let f path _ w x g s =
    normal_eps fn path (dtype w) eps;
    if Nx.numel x = 0 then (x, s)
    else
      (* The average of [g^2 + eps], as in Shazeer and Stern's Algorithms 4 and
         5, is [eps] plus the average of [g^2], since the weights sum to 1
         ([keep] is 0 at [t = 1]). It is computed as [eps] plus [keep (m - eps)]
         plus [fresh g^2]; past [eps] no term is negative once [m >= eps], so
         every statistic is at least [eps], however its products round or flush.
         A gradient far below [sqrt eps] then steps by about [g / sqrt eps]. *)
      let average m v =
        let kept = Nx.mul (Nx.sub_s m eps) (at keep w) in
        Nx.add_s (Nx.add kept (Nx.mul v (at fresh w))) eps
      in
      let g2 = Nx.mul g g in
      let n = Nx.ndim x in
      let u, s =
        if Nx.ndim s.(2) < n then
          let row = average s.(0) (Nx.mean ~axes:[ n - 1 ] ~keepdims:true g2) in
          let col = average s.(1) (Nx.mean ~axes:[ n - 2 ] ~keepdims:true g2) in
          let row_mean = Nx.mean ~axes:[ n - 2 ] ~keepdims:true row in
          (* [g / sqrt (row * col / row_mean)] as [g / sqrt row] times [sqrt
             row_mean / sqrt col], each in range wherever the sums of [g^2] are.
             The product [row * col], about [g^4], leaves float32's range below
             gradients of about [3e-10] and above [4e9]; the ratio [row /
             row_mean] underflows to zero for a row of zeros beside one of
             [1e15], giving [0 / 0]. *)
          let ratio = Nx.div (Nx.sqrt row_mean) (Nx.sqrt col) in
          (Nx.mul (Nx.div g (Nx.sqrt row)) ratio, [| row; col; s.(2) |])
        else
          let nu = average s.(2) g2 in
          (Nx.div g (Nx.sqrt nu), [| s.(0); s.(1); nu |])
      in
      let rms = Nx.sqrt (Nx.mean (Nx.mul u u)) in
      let clip = Nx.minimum_s (Nx.rdiv_s clipping_threshold rms) 1.0 in
      (descend ~lr x (Nx.mul u clip), s)
  in
  let parts = [ ("nu_row", st.nu_row); ("nu_col", st.nu_col); ("nu", st.nu) ] in
  let params, parts =
    leafwise ~squared:true ~shapes:adafactor_shapes fn p ~counter:st.step
      ~params ~grads parts ~f
  in
  (params, { nu_row = parts.(0); nu_col = parts.(1); nu = parts.(2); step })

(* L-BFGS *)

type ('p, 'd) lbfgs_state = {
  params : 'p;
  grads : 'p;
  s : 'p;
  y : 'p;
  newest : 'd Nx.int64_t;
  step : 'd Nx.int32_t;
}

module Lbfgs_state = struct
  type ('p, 'd) t = ('p, 'd) lbfgs_state

  let walk c st =
    let open Nx.Ptree.Walk in
    let params = field c "params" leaf st.params in
    let grads = field c "grads" leaf st.grads in
    let s = field c "s" leaf st.s in
    let y = field c "y" leaf st.y in
    let newest = field c "newest" tensor st.newest in
    let step = field c "step" tensor st.step in
    { params; grads; s; y; newest; step }
end

let lbfgs_ptree p = Nx.Ptree.nest (module Lbfgs_state) p

let lbfgs_init p ?(history = 10) params =
  if history < 1 then
    invalid_argf "Vega.lbfgs_init: expected history >= 1, got %d" history;
  (* Zeros shaped and placed as the leaf with a leading axis, over a view of
     zeros: a view of the leaf would share the parameters' memory, which a
     donated state could then not lend to the new parameters. *)
  let memory () =
    Nx.Ptree.map p
      (fun _ leaf ->
        let shape = Array.append [| history |] (Nx.shape leaf) in
        let zero = Nx.unsqueeze ~axes:[ 0 ] (Nx.zeros_like leaf) in
        Nx.zeros_like (Nx.broadcast_to shape zero))
      params
  in
  let step = counter "Vega.lbfgs_init" p params in
  {
    params;
    grads = zeros p params;
    s = memory ();
    y = memory ();
    newest = Nx.scalar_at (Nx.beside step) Nx.int64 0L;
    step;
  }

(* A leaf's memory holds its [h] pairs along axis 0 as a ring: the newest at the
   slot [newest], the [i]-th before it at [(newest - i) mod h], the [i]-th of
   the slots [newest_first newest h]. A step writes one slot of [s] and two of
   [y] and moves no pair, so each stores over the memory it replaces, where
   shifting the pairs down a slot would read each at another index. *)
let newest_first newest h =
  let i = Nx.arange_at (Nx.beside newest) Nx.int64 0 h 1 in
  Nx.mod_s (Nx.sub (Nx.add_s newest (Int64.of_int h)) i) (Int64.of_int h)

let write k x memory = Nx.set [ Nx.D (k, 1) ] x memory

let is_float64 (type a b d) (t : (a, b, d) Nx.t) =
  match Nx.dtype t with Float64 | Complex128 -> true | _ -> false

(* L-BFGS computes each float leaf at float32, or at float64 for a float64
   leaf, and rounds once, when it stores: its vectors are lists of leaves of
   several dtypes, walked by [leaves ()]. [widen] casts a leaf to the dtype it
   computes at and [stored draw k like x] stores [x] back at [like]'s, as store
   [k] of its leaf. A complex leaf computes as it is, its parts at float32 or
   float64. *)
let widen (Nx.P x) =
  match (Nx.Dtype.kind (Nx.dtype x), Nx.dtype x) with
  | Float, (Float32 | Float64) -> Nx.P x
  | Float, _ -> Nx.P (Nx.cast Nx.float32 x)
  | (Complex | Signed | Unsigned | Boolean), _ -> Nx.P x

let stored draw k (Nx.P like) (Nx.P x) = Nx.P (store draw k like x)

(* [into f (P m) (P x)] is [f x m] for [x] stored at the dtype of the memory
   [m], which it already has, and [m] for a leaf the step does not move. *)
let into
    (f : 'v 's. ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t)
    (Nx.P m : 'd Nx.packed) (Nx.P x : 'd Nx.packed) =
  match Nx.Dtype.equal_witness (Nx.dtype m) (Nx.dtype x) with
  | _ when not (updates m) -> Nx.P m
  | Some Equal -> Nx.P (f x m)
  | None -> Nx.P (f (Nx.cast (Nx.dtype m) x) m)

let leaves () =
  let walk c xs =
    let open Nx.Ptree.Walk in
    list (fun c (Nx.P x) -> Nx.P (tensor c x)) c xs
  in
  Nx.Ptree.v walk

(* The newest pair's step is the difference of the last two points as they are
   stored; this call completes its gradient difference, [grads - st.grads],
   between the same two. The move, unrounded, would not do: near a minimum it is
   below the spacing of the parameters, so the store leaves an element where it
   was, with a zero in [y], or moves it a whole spacing. [y . s] then measures
   no curvature, and where it comes out small the next step is as large as [1 /
   (y . s)]. The direction is the two-loop recursion (Nocedal, 1980) over the
   pairs with [rho = 1 / (y . s)], and the initial inverse Hessian scaled by [(s
   . y) / (y . y)] of the newest pair that enters. A pair enters neither loop
   where one of the two is not positive and finite: an empty slot, a rejected
   pair, and one so small or so large that its products underflow or overflow,
   as pairs do once a run has converged. Its scalars are at the compute dtype
   every float leaf shares, so the step traces under jit. *)
let lbfgs_step p ~lr grads st =
  let fn = "Vega.lbfgs_step" in
  let lr = rate_at fn "lr" lr st.step in
  (* Every value has the parameters' skeleton, dtypes and shapes, behind the
     history's axis in [s] and [y], checked before the leaves are widened, which
     would hide a part of another dtype. The history holds every leaf, so the
     shapes are checked at those the step does not move too. *)
  let skeleton = snd (Nx.Ptree.flatten p st.params) in
  let part (name, x) = (name, ref (aligned fn p skeleton name x)) in
  let gradients =
    List.map part [ ("the gradients", grads); ("grads", st.grads) ]
  in
  let memories = List.map part [ ("s", st.s); ("y", st.y) ] in
  let history =
    match fst (Nx.Ptree.flatten p st.s) with
    | Nx.P t :: _ -> Nx.dim 0 t
    | [] -> invalid_arg (fn ^ ": the parameters hold no array")
  in
  Nx.Ptree.fold p
    (fun path x () ->
      check_dtype fn ~squared:false path x;
      let check shape (name, rest) =
        check_shape fn name path shape (take fn name path x rest)
      in
      let shape = Nx.shape x in
      List.iter (check shape) gradients;
      List.iter (check (Array.append [| history |] shape)) memories)
    st.params ();
  let float64 =
    Nx.Ptree.fold p
      (fun _ t acc -> acc && ((not (updates t)) || is_float64 t))
      st.params true
  in
  let flat = leaves () in
  let wide x = List.map widen (fst (Nx.Ptree.flatten p x)) in
  (* The recursion runs over the real coordinates, two per complex element,
     whose gradient is the conjugate of Rune's ([leafwise]); [Nx.Ptree.dot]
     pairs complex arrays part by part. The gradient difference is of the
     coordinates' gradients: conjugating after subtracting would turn a part
     [-0 - -0 = 0] into [-0]. *)
  let conjugate x = Nx.Ptree.map flat (fun _ g -> Nx.conjugate g) (wide x) in
  let difference =
    Nx.Ptree.map2 flat (fun _ a b -> if updates a then Nx.sub a b else a)
  in
  let g = conjugate grads in
  let diff = difference g (conjugate st.grads) in
  let newest = scalar fn "newest" st.newest in
  let order = newest_first newest history in
  let pairs x =
    Nx.Ptree.map flat (fun _ m -> Nx.take ~axis:0 order m) (wide x)
  in
  let s = pairs st.s and y = pairs st.y in
  let run (type w) (w : w wide) =
    let dt = dtype w in
    let dot = Nx.Ptree.dot flat dt in
    (* The newest pair's [y] is the difference this call completes. *)
    let pair i =
      let slot m = Nx.get [ i ] m in
      let s = Nx.Ptree.map flat (fun _ m -> slot m) s
      and y = if i = 0 then diff else Nx.Ptree.map flat (fun _ m -> slot m) y in
      let rho = Nx.recip (dot y s) in
      let scale = Nx.recip (Nx.mul rho (dot y y)) in
      (* [y . y] is never negative, so a [scale] that is positive and finite has
         a [rho] that is. *)
      let enters =
        Nx.logical_and (Nx.greater_s scale 0.0) (Nx.less_s scale Float.infinity)
      in
      (s, y, Nx.where enters rho (Nx.zeros_like rho), scale)
    in
    let pairs = Array.init history pair in
    (* A pair enters a loop where its [rho] is positive and is selected out
       elsewhere, so that a rejected pair leaves no trace, not even a sign of
       zero or the NaN of [0 * infinity]. *)
    let enters rho update x =
      let c = Nx.greater_s rho 0.0 in
      Nx.Ptree.map2 flat (fun _ a b -> Nx.where c a b) (update x) x
    in
    let alphas = Array.map (fun (_, _, rho, _) -> Nx.zeros_like rho) pairs in
    let q = ref g in
    for i = 0 to history - 1 do
      let s, y, rho, _ = pairs.(i) in
      alphas.(i) <- Nx.mul rho (dot s !q);
      q := enters rho (Nx.Ptree.axpy flat (Nx.neg alphas.(i)) y) !q
    done;
    (* The initial scaling is [(s . y) / (y . y)] of the newest pair that
       enters, [1] if none does: a rejected newest pair leaves the scale of the
       curvature the older pairs measured. *)
    let gamma = ref (Nx.ones_like alphas.(0)) in
    for i = history - 1 downto 0 do
      let _, _, rho, scale = pairs.(i) in
      gamma := Nx.where (Nx.greater_s rho 0.0) scale !gamma
    done;
    let r = ref (Nx.Ptree.scale flat !gamma !q) in
    for i = history - 1 downto 0 do
      let s, y, rho, _ = pairs.(i) in
      let beta = Nx.mul rho (dot y !r) in
      r := enters rho (Nx.Ptree.axpy flat (Nx.sub alphas.(i) beta) s) !r
    done;
    let _, _, rho0, _ = pairs.(0) in
    (!r, Nx.greater_s rho0 0.0)
  in
  let r, accepted = if float64 then run F64 else run F32 in
  (* [-lr * r], a complex [r] part by part: a complex product by the rate
     would add the product of a zero part to the other part's, losing a sign
     of zero the coordinates keep. *)
  let move = Nx.Ptree.scale flat (Nx.neg lr) r in
  let before = wide st.params in
  let point =
    Nx.Ptree.map2 flat
      (fun _ x d -> if updates x then Nx.add x d else x)
      before move
  in
  (* Each leaf stores its new point, that point's difference from the last as
     the newest [s] and its gradient difference as the completed [y], its stores
     0, 1 and 2; the older pairs, already at its dtype, stay unrounded. If the
     completed pair was [accepted], its [rho > 0], a curvature positive and
     finite, the new [s] takes the next slot, over the oldest pair, and that
     slot's [y] waits at zero for the next gradient. Otherwise the new [s] and
     the waiting [y] replace the completed pair and nothing is dropped: a
     rejected pair evicts nothing, the skipped update [H_{k+1} = H_k] that
     Nocedal and Wright describe ("Numerical Optimization", §6.1). *)
  let next =
    Nx.where accepted
      (Nx.mod_s (Nx.add_s newest 1L) (Int64.of_int history))
      newest
  in
  let leaves x = Array.of_list (fst (Nx.Ptree.flatten p x)) in
  let paths = Nx.Ptree.fold p (fun path _ acc -> path :: acc) st.params [] in
  let base = base st.step in
  let draw = Array.of_list (List.rev_map (draws base) paths) in
  let like = leaves st.params and s = leaves st.s and y = leaves st.y in
  let put k xs =
    Array.mapi (fun i x -> stored draw.(i) k like.(i) x) (Array.of_list xs)
  in
  let params = put 0 point in
  let moved = difference (List.map widen (Array.to_list params)) before in
  let moved = put 1 moved and diff = put 2 diff in
  let rebuild like f =
    Nx.Ptree.rebuild p ~like (List.init (Array.length draw) f)
  in
  let waiting x m = write next (Nx.zeros_like x) (write newest x m) in
  {
    params = rebuild st.params (Array.get params);
    grads;
    s = rebuild st.s (fun i -> into (fun x m -> write next x m) s.(i) moved.(i));
    y = rebuild st.y (fun i -> into waiting y.(i) diff.(i));
    newest = next;
    step = Nx.add_s st.step 1l;
  }
