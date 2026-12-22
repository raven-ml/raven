(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* One splittable Threefry-2x32 generator. A key is an int32 array whose last
   axis holds its two words, and a batch of keys adds leading axes. A draw's
   random words come from one map: each element computes, from its position in
   the drawn shape, the Threefry blocks its words come from, so a draw computes
   where its key and its parameters lie.

   Block [i] encrypts the counter [i], a uint64, under the key: Threefry is a
   bijection of the counter under a key, so distinct counters give independent
   blocks (Salmon et al., "Parallel random numbers: as easy as 1, 2, 3", 2011).
   Word [j] of a draw is word [j mod 2] of block [j / 2]. A key's two int32
   words are one uint64 to the Threefry kind, the first word low. *)

module D = Nx_array.Dtype
module M = Nx_array.Move
module P = Nx_kernel.Prog

type 'd key = (int32, D.int32_elt, 'd) Value.t

let invalid_argf fmt = Format.kasprintf invalid_arg fmt

let pp_shape = Prim.pp_shape

(* Programs *)

module E = P.E

let u64 v = E.const D.Uint64 v
let uint i = u64 (Int64.of_int i)
let two32 = 0x1_0000_0000L
let block ~key i = E.threefry i key

(* A word is the low 32 bits of a uint64 node, whatever its high bits: a
   block's first word is the block itself, its second the block's high half. *)
let high t = E.(t / u64 two32)

(* Word [j] of a draw. *)
let word ~key j =
  let t = block ~key E.(j / u64 2L) in
  E.(where (j land u64 1L = u64 0L) t (high t))

(* The largest [p] such that every multiple of 2^-p in [0, 1) is a value of
   [dt]: the significand's width where the format reaches 2^-p, else the
   exponent of its least positive value. 53 for float64 down to 3 for
   float8_e5m2, and 1 for float4_e2m1fn, whose values below 1 are 0 and 0.5. *)
let precision (type s) (dt : (float, s) D.t) =
  let f = D.float_format dt in
  min (f.fraction_bits + 1) (1 - snd (Float.frexp (f.min_normal *. f.epsilon)))

(* [x] as a constant of the compute dtype [c], the format a sampler computes
   in ({!Nx_kernel.float_carrier}). *)
let lit c x = E.const c (D.of_float c x)

(* What a float sampler of dtype [dt] computes in: the compute dtype [c], the
   random bits [p] of its draws in [0, 1) there, and its constants [lit]. *)
type carrier =
  | Carrier : {
      c : (float, 's) D.t;
      p : int;
      lit : float -> (float, 's) E.t;
    }
      -> carrier

let carrier dt =
  let (D.Any_float c) = Nx_kernel.float_carrier dt in
  Carrier { c; p = precision c; lit = lit c }

(* [x] rounded once to [dt]. *)
let rounded (type v s w r) (dt : (v, s) D.t) (x : (w, r) E.t) : (v, s) E.t =
  match D.equal_witness (E.dtype x) dt with
  | Some Equal -> x
  | None -> E.cast dt x

(* 53 random bits of the block [t], a uint64 node below 2^53: its low word's
   low 21 bits over its high word. *)
let bits53 t = E.(((t land u64 0x1F_FFFFL) * u64 two32) + high t)

(* Uniform draws in [0, 1) of the compute dtype [c], exact, so each is a
   multiple of 2^-p below 1: at float32, from the word [w], its low [p] bits
   scaled by 2^-p, [p] being 24 or fewer; at float64, from the block [t], 53
   bits scaled by 2^-53. *)
let of_word ~p c w =
  let mask = u64 (Int64.of_int ((1 lsl p) - 1)) in
  let scale = E.const c (Float.ldexp 1. (-p)) in
  E.(cast c (w land mask) * scale)

let of_block c t =
  let scale = E.const c (Float.ldexp 1. (-53)) in
  E.(cast c (bits53 t) * scale)

(* The draw in [0, 1) at position [j], with [p] random bits: at float64 from
   block [j], else from word [j], so that two positions share a block. *)
let unit (type s) ~key ~p (c : (float, s) D.t) j : (float, s) E.t =
  match c with
  | D.Float64 -> of_block c (block ~key j)
  | _ -> of_word ~p c (word ~key j)

(* The [n] draws in [0, 1) of element [j] of a sampler that takes [n] each,
   with [p] random bits. Element [j] owns blocks [b j] to [b j + b - 1], [b]
   being [n] at float64, whose draws take a block each, else [n / 2] rounded
   up, whose draws take a word each, the low then the high. *)
let uniforms (type s) ~key ~p (c : (float, s) D.t) j n : (float, s) E.t array =
  let per = match c with D.Float64 -> 1 | _ -> 2 in
  let b = (n + per - 1) / per in
  let first = if b = 1 then j else E.(j * uint b) in
  let block m = block ~key (if m = 0 then first else E.(first + uint m)) in
  match c with
  | D.Float64 -> Array.init n (fun m -> of_block c (block m))
  | _ ->
      let blocks = Array.init b block in
      Array.init n (fun m ->
          let t = blocks.(m / 2) in
          of_word ~p c (if m mod 2 = 0 then t else high t))

(* Programs by dtype and, for a sampler, by the axes its draw's positions
   count along. A program depends on these alone, so it is lowered once for
   them and kept. Programs are immutable data: two domains that race to add
   one build equal programs, and one that is lost is lowered again. *)
let programs () = Array.init (List.length D.all) (fun _ -> Atomic.make [])

(* The program of [slot] for [axes], made by [make] the first time. *)
let kept ?(axes = []) slot make =
  match List.assoc_opt axes (Atomic.get slot) with
  | Some p -> p
  | None ->
      let p = make () in
      Atomic.set slot ((axes, p) :: Atomic.get slot);
      p

(* [table]'s program for [dt] and [axes], made by [make] the first time. *)
let cached ?axes table dt make = kept ?axes table.(D.code dt) make

(* The program of [table] for [dt], whose element at position [j] of its draw
   is [body ~key ~j]. Its operands are the sampler's parameters, of dtypes
   [ins], then the element's key, a uint64, then an int64 weight for each of
   [axes] but the first: the position is the sum of the coordinates along
   [axes] by their weights, and the first's, the innermost axis's, is 1. *)
let lowered table dt ins body axes =
  cached ~axes table dt (fun () ->
      let n = Array.length ins in
      let key = E.input n D.Uint64 in
      let term i a = E.(coord a * input Stdlib.(n + 1 + i) D.Int64) in
      let j, outer =
        match axes with
        | [] -> (u64 0L, [])
        | a :: outer ->
            let terms = List.mapi term outer in
            let flat = List.fold_left E.( + ) (E.coord a) terms in
            (E.bitcast D.Uint64 flat, outer)
      in
      let weights = Array.make (List.length outer) (D.Any D.Int64) in
      let ins = Array.concat [ ins; [| D.Any D.Uint64 |]; weights ] in
      P.of_exprs ~ins:(Iarray.of_array ins) [| E.any (body ~key ~j) |])

(* Draws *)

(* A key's batch shape: its shape without the last axis, which holds the two
   words. Every key has that axis: [of_tensor] checks it, and the other
   constructors make it. *)
let batch (k : 'd key) =
  let s = Prim.shape k in
  Array.sub s 0 (Array.length s - 1)

(* How the operations that make keys and draws are evaluated: [dispatched] by
   {!Eval.eval}, which the interpretations around the caller receive, and
   [eager] by {!Eval.run}, which computes them now and none receives, as the
   scope computes its own keys ({!subkey}). *)
type evaluator = { eval : 'r. by:string -> 'r Value.prim -> 'r }

let dispatched = { eval = Eval.eval }
let eager = { eval = Eval.run }

(* A key's words as one uint64 per key: an operation, so a dead key raises
   here. *)
let pack ev ~by (k : 'd key) : (int64, D.uint64_elt, 'd) Value.t =
  ev.eval ~by (Value.Bitcast (D.Uint64, k))

(* The map of [prog] over [loads], of [shape], into [dt]; with no loads, a
   creation at [at]. *)
let map ev ~by ?at shape prog dt loads =
  let layout = Nx_array.Layout.contiguous (Iarray.of_array shape) in
  let loads =
    Iarray.init (Array.length loads) (fun i ->
        let (Value.Any x) = loads.(i) in
        Value.Plain x)
  in
  let x, () =
    ev.eval ~by (Value.Map { layout; prog; outs = Value.[ dt ]; loads; at })
  in
  x

(* The axes along which an element's flat index in C order, among the
   elements of [shape] that share its key, counts, innermost first, each with
   its weight there, the first's 1: those longer than 1 where [keys], the
   extents of the key's batch in [shape]'s axes, is 1. *)
let counted shape keys =
  let rec from a weight =
    if a < 0 then []
    else if keys.(a) = 1 && shape.(a) > 1 then
      (a, weight) :: from (a - 1) (weight * shape.(a))
    else from (a - 1) weight
  in
  from (Array.length shape - 1) 1

(* Where a draw's key comes from: [Key k], which its program reads after the
   parameters, or [Words w], one key's two words as one uint64, the first
   low, a constant of its program, as the weights of its position are, so
   that the program reads its parameters alone. *)
type 'd source = Key of 'd key | Words of int64

let source_batch = function Key k -> batch k | Words _ -> [||]

(* Raises naming [by]: a key at [q] is read at [p], which does not hold it. *)
let misplaced ~by q p =
  invalid_argf "%s: the key lies at %a and is read at %a; Nx.Rng.place (%a) key"
    by Devices.pp_placement q Devices.pp_placement p Devices.pp_call
    (Devices.closed (Devices.uncut p))

(* The key [w], stretched to a draw's shape, read at the draw's placement
   [p]: a view of each device's window of it ({!Place}), so no bytes move.
   Raises naming [by] where a device of [p] does not hold its window, as the
   route refuses an operand. *)
let read_at ~by p w =
  let q = Prim.placement w in
  Devices.check_rank ~by p (Prim.rank w);
  if Devices.equal q p then w
  else if Route.holds q (Prim.shape w) p then Eval.place ~by p w
  else misplaced ~by q p

(* The shape of a draw from a key of batch [batch]: [batch] then [s] for a
   sampler without parameters, whose shape is [s], and their broadcast for
   one with parameters of broadcast shape [s]. *)
let drawn_shape ~by ~params batch s =
  if params then Prim.broadcast_shape ~by batch s else Array.append batch s

(* Raises naming [by] and [advice] where reading [k] would compute now on a
   set without kernels: [k] is untraced and no extent is live, when
   {!Eval.eval} runs at once. The advice names where the key can be used:
   the generic advice leads to {!Nx.place}, whose array no sampler takes. *)
let bare ~by advice (k : 'd key) =
  let p = Prim.placement k in
  if Devices.bare p && Option.is_none (Eval.owner k) && Eval.quiet () then
    invalid_argf "%s: the key lies on %a, which has no kernels; %s" by
      Devices.pp (Devices.set p) advice

(* A draw of [dt] by the sampler program [prog], of {!drawn_shape}: one map
   whose elements each read their key, their position among the elements
   that share it, and [params], each stretched to the draw's shape. A draw
   at [at] reads its key there; with no load it is a creation at [at]. *)
let drawn ~by ~params ?at source dt s prog =
  let batch = source_batch source in
  let shape = drawn_shape ~by ~params:(params <> [||]) batch s in
  Prim.check_shape ~by (Iarray.of_array shape);
  let params =
    Array.map
      (fun (Value.Any x) -> Value.Any (Eval.broadcast ~by shape x))
      params
  in
  (* The key's batch in the draw's axes: leading the shape of a sampler
     without parameters, right-aligned with the parameters otherwise. *)
  let rank = Array.length shape and b = Array.length batch in
  let first = if params = [||] then 0 else rank - b in
  let keys =
    Array.init rank (fun a ->
        if a < first || a >= first + b then 1 else batch.(a - first))
  in
  let axes, weights = List.split (counted shape keys) in
  let weight w = P.bits D.Int64 (Int64.of_int w) in
  let weights = Array.of_list (List.map weight (List.drop 1 weights)) in
  let prog = prog axes in
  match source with
  | Words w ->
      let key = P.bits D.Uint64 w in
      let prog = P.with_constants prog (Array.append [| key |] weights) in
      map dispatched ~by ?at shape prog dt params
  | Key k ->
      (* Without parameters, a draw from a host scope's words is a creation at
         any placement. *)
      if params = [||] then
        bare ~by
          "draw without ~key in Nx.Rng.with_key at a host key, which draws on \
           the host and places the draw, or draw where a compiler stages it"
          k;
      (* The batch's axes at their places, the others new, by a map, so that a
         cut of the batch stays on the draw's axes it becomes. *)
      let w =
        Eval.mapped ~by
          (Iarray.init rank (fun a ->
               if a < first || a >= first + b then -1 else a - first))
          (pack dispatched ~by k)
      in
      let w = Eval.broadcast ~by shape w in
      let w = match at with None -> w | Some p -> read_at ~by p w in
      let loads = Array.append params [| Value.Any w |] in
      map dispatched ~by shape (P.with_constants prog weights) dt loads

(* A draw made at a sum is the draw made where the sum lies closed, placed
   there: on each group's first device. *)
let draw ~by ?(params = [||]) ?at source dt s prog =
  match at with
  | Some p when Devices.partial p ->
      let at = Devices.closed p in
      Eval.place ~by p (drawn ~by ~params ~at source dt s prog)
  | Some _ | None -> drawn ~by ~params ?at source dt s prog

(* Keys *)

(* The key of the words [hi] and [lo] at [p]: a map that reads nothing, its
   words written into its program. *)
let of_words ev ~by p hi lo : 'd key =
  let hi = E.const D.Int32 hi and lo = E.const D.Int32 lo in
  let out = E.(where (coord 0 = const D.Int64 0L) hi lo) in
  map ev ~by ~at:p [| 2 |] (P.of_exprs ~ins:[||] [| E.any out |]) D.Int32 [||]

let host = Devices.on Devices.host

(* The host key of [seed], whose words are [(seed asr 32, seed)]. *)
let key_by ev ~by seed : Devices.host key =
  of_words ev ~by host (Int32.of_int (seed asr 32)) (Int32.of_int seed)

let key seed = key_by dispatched ~by:"Nx.Rng.key" seed

(* Raises naming [by] where [p] cuts the last axis of keys of rank [r], their
   words': a key's two words lie whole on one device, which reads them as one
   block. *)
let whole ~by p r =
  if Devices.tiles p (r - 1) > 1 then
    invalid_argf "%s: %a cuts a key's words, which lie whole on one device" by
      Devices.pp_placement p

let of_tensor (t : (int32, D.int32_elt, 'd) Value.t) : 'd key =
  let by = "Nx.Rng.of_tensor" in
  let s = Prim.shape t in
  let r = Array.length s in
  if r = 0 || s.(r - 1) <> 2 then
    invalid_argf "%s: a key has shape [...; 2], not %a" by pp_shape s;
  whole ~by (Prim.placement t) r;
  t

let to_tensor (k : 'd key) : (int32, D.int32_elt, 'd) Value.t = k

let reshape b (k : 'd key) : 'd key =
  let by = "Nx.Rng.reshape" in
  let s = Prim.shape k in
  let have = Array.sub s 0 (Array.length s - 1) in
  let count = Array.fold_left ( * ) 1 in
  if Array.exists (fun e -> e < 0) b || count b <> count have then
    invalid_argf "%s: a batch of shape %a holds %d keys, not %a" by pp_shape
      have (count have) pp_shape b;
  Eval.composite ~by [ Parts ("k", "Nx.Rng.place", [ Ptree.P k ]) ] @@ fun () ->
  Eval.move ~by (Reshape (Iarray.of_array (Array.append b [| 2 |]))) k

let walk c k = of_tensor (Ptree.Walk.tensor c k)

(* A function, so OCaml generalises its set: [Ptree.v walk] is an
   application, whose set the first use would fix. *)
let ptree visitor path k = Ptree.v walk visitor path k

(* Raises naming [by] where deriving from [k] would compute now on a set
   without kernels. *)
let bare_key ~by k =
  bare ~by
    "derive keys on the host, then place each where a program reads it; \
     Nx.Rng.place Nx.Host.on key brings this one to the host"
    k

(* The keys [f ~key] gives at each element of [shape], whose last axes follow
   [k]'s batch: one map over [k], where [k] lies. The broadcast is dispatched;
   where [shape] is [k]'s batch, as for {!subkey}, it moves nothing. *)
let keys ev ~by (k : 'd key) shape f : 'd key =
  bare_key ~by k;
  let ins : D.any iarray = [| D.Any D.Uint64 |] in
  let out = f ~key:(E.input 0 D.Uint64) in
  let w = Eval.broadcast ~by shape (pack ev ~by k) in
  let u : (int64, D.uint64_elt, 'd) Value.t =
    map ev ~by shape
      (P.of_exprs ~ins [| E.any out |])
      D.Uint64 [| Value.Any w |]
  in
  Eval.owned ~by (fun u -> ev.eval ~by (Value.Bitcast (D.Int32, u))) u

let one ~by k =
  if batch k <> [||] then
    invalid_argf "%s: a batch of keys of shape %a; draw from one key" by
      pp_shape (Prim.shape k)

(* Key [i] of [n] is block [i] under [k]. *)
let blocks ~by n k =
  if n < 1 then invalid_argf "%s: n is %d, not at least 1" by n;
  one ~by k;
  keys dispatched ~by k [| n |] (fun ~key ->
      block ~key (E.bitcast D.Uint64 (E.coord 0)))

let split_batch ~n k = blocks ~by:"Nx.Rng.split_batch" n k

let split ?(n = 2) k =
  let by = "Nx.Rng.split" in
  let all = blocks ~by n k in
  Array.init n (fun i ->
      let row =
        M.Slice
          [|
            { start = i; count = 1; step = 1 };
            { start = 0; count = 2; step = 1 };
          |]
      in
      Eval.reshape ~by [| 2 |] (Eval.move ~by row all))

(* The counter a uint64 [v] folds in: its words [(v lsr 32, v)], the high
   word first. *)
let counter v =
  let w32 = u64 two32 in
  E.((v / w32) + (v mod w32 * w32))

(* The counter [data] folds in: the words [(data asr 32, data)]. *)
let fold_in_by ev ~by (k : 'd key) data : 'd key =
  let v = u64 (Int64.of_int data) in
  keys ev ~by k (batch k) (fun ~key -> E.threefry (counter v) key)

let fold_in k data = fold_in_by dispatched ~by:"Nx.Rng.fold_in" k data

(* [fold_in] of an index held in data: [i]'s words [(i asr 32, i)]. A batch
   of indices gives a batch of keys. *)
let fold_in_tensor (k : 'd key) (i : (int64, D.int64_elt, 'd) Value.t) : 'd key
    =
  let by = "Nx.Rng.fold_in_tensor" in
  let shape = Prim.broadcast_shape ~by (batch k) (Prim.shape i) in
  if Option.is_none (Eval.owner i) then bare_key ~by k;
  Eval.composite ~by
    [ Parts ("k", "Nx.Rng.place", [ Ptree.P k ]); Arg ("i", i) ]
  @@ fun () ->
  let w = pack dispatched ~by k in
  let ins : D.any iarray = [| D.Any D.Uint64; D.Any D.Int64 |] in
  let v = E.(bitcast D.Uint64 (input 1 D.Int64)) in
  let out = E.threefry (counter v) (E.input 0 D.Uint64) in
  let loads =
    [|
      Value.Any (Eval.broadcast ~by shape w);
      Value.Any (Eval.broadcast ~by shape i);
    |]
  in
  let u : (int64, D.uint64_elt, 'd) Value.t =
    map dispatched ~by shape (P.of_exprs ~ins [| E.any out |]) D.Uint64 loads
  in
  Eval.owned ~by (fun u -> Eval.eval ~by (Value.Bitcast (D.Int32, u))) u

(* The scope *)

(* A scope answers [Next] with its root and the next index, or, where it
   refuses keyless draws, with the name it refuses them for. A root lies on
   any set, and may be traced. *)
type scope = Root : 'd key * int -> scope | Refused of string

type _ Effect.t += Next : scope Effect.t

(* Re-raised with the backtrace of its raise, which a plain [raise] would
   restart at the handler. *)
let reraise e = Printexc.raise_with_backtrace e (Printexc.get_raw_backtrace ())

let with_key k f =
  let by = "Nx.Rng.with_key" in
  let root = Donate.read ~by k in
  (* A traced root's keys are computed by its interpretation, which must
     still run. *)
  (match Eval.owner root with
  | Some owner when not (Eval.live owner) -> Prim.refuse ~by root Elements
  | Some _ | None -> ());
  one ~by root;
  let count = ref 0 in
  let effc (type a) (e : a Effect.t) =
    match e with
    | Next ->
        Some
          (fun (kont : (a, _) Effect.Deep.continuation) ->
            let c = !count in
            incr count;
            Effect.Deep.continue kont (Root (root, c)))
    | _ -> None
  in
  Effect.Deep.match_with f () { retc = Fun.id; exnc = reraise; effc }

let refusing name f =
  let effc (type a) (e : a Effect.t) =
    match e with
    | Next ->
        Some
          (fun (kont : (a, _) Effect.Deep.continuation) ->
            Effect.Deep.continue kont (Refused name))
    | _ -> None
  in
  Effect.Deep.match_with f () { retc = Fun.id; exnc = reraise; effc }

(* Outside every scope a domain draws from a seed of system entropy: OCaml's
   default [Random] state is seeded alike in every run. The domain keeps the
   seed and the next index, never a key, which an interpretation could have
   made. *)
let unscoped =
  Domain.DLS.new_key (fun () ->
      let seed = Random.State.bits64 (Random.State.make_self_init ()) in
      (Int64.to_int seed, ref 0))

(* The next key of a scope: its root and the key's index. *)
type next = Next_of : 'd key * int -> next

(* The scope's next key; outside every scope, the domain's. *)
let next ~by =
  match Effect.perform Next with
  | Root (root, c) -> Next_of (root, c)
  | Refused name ->
      invalid_argf "%s: no key inside %s, which refuses keyless draws" by name
  | exception Effect.Unhandled Next ->
      let seed, count = Domain.DLS.get unscoped in
      let c = !count in
      incr count;
      Next_of (key_by eager ~by seed, c)

(* Whether a scope at [root] computes its keys now on the host, by {!subkey}:
   [root] is a host key that no interpretation traces. A scope at another
   root computes [fold_in root c] where [root] lies, by the interpretations
   around the draw. *)
let on_host root =
  Option.is_none (Eval.owner root) && Devices.on_host_set (Prim.placement root)

(* The subkey [c] of [root], {!fold_in}'s, computed now: the scope's own
   bookkeeping, which no interpretation receives. *)
let subkey ~by (root : 'd key) c = fold_in_by eager ~by root c

(* [k] at the brand of [p]'s set. Raises naming [by] where [k] lies on
   another set. *)
let beside (type d e) ~by (p : d Devices.placement) (k : e key) : d key =
  let q = Prim.placement k in
  match
    Devices.same (Devices.set q : e Devices.t) (Devices.set p : d Devices.t)
  with
  | Some Equal -> k
  | None -> misplaced ~by q p

let next_key () : Devices.host key =
  let by = "Nx.Rng.next_key" in
  match next ~by with
  | Next_of (root, c) when on_host root -> beside ~by host (subkey ~by root c)
  | Next_of (root, _) -> (
      match Eval.owner root with
      | Some _ -> Prim.refuse ~by root Keys
      | None ->
          invalid_argf
            "%s: the scope's key lies at %a; its keys are not host keys" by
            Devices.pp_placement (Prim.placement root))

(* The key a sampler [by] draws at [p] from: [key], lent so that the draw
   consumes no handle of it ({!Donate.read}), or the scope's next key: its
   words, read on the host, where {!on_host} holds, and otherwise the key
   itself, which lies on [p]'s set. *)
let resolve ~by p = function
  | Some k -> Key (Donate.read ~by k)
  | None -> (
      match next ~by with
      | Next_of (root, c) when on_host root ->
          let a = Exec.on_host ~by (subkey ~by root c) in
          let half i =
            Int64.logand (Int64.of_int32 (Nx_array.get a [| i |])) 0xFFFF_FFFFL
          in
          Words (Int64.logor (half 0) (Int64.shift_left (half 1) 32))
      | Next_of (root, c) ->
          Key (fold_in_by dispatched ~by (beside ~by p root) c))

let place p k =
  let by = "Nx.Rng.place" in
  whole ~by p (Prim.rank k);
  Eval.place ~by p k

let placement (k : 'd key) = Prim.placement k

(* Samplers *)

(* [f ()], the body of the sampler [by] over its parameters [args] and its key,
   each stretched to the draw's shape: a refusal names the caller's argument, in
   its own axes. *)
let sampler ~by ?key args f =
  let key =
    match key with
    | None -> []
    | Some k -> [ Eval.Parts ("key", "Nx.Rng.place", [ Ptree.P k ]) ]
  in
  Eval.composite ~by (args @ key) f

let bits_programs = programs ()

(* Each sampler without a parameter draws at a placement [p]: its host form
   at the host's, its [_at] form at the caller's. *)

let bits_by ~by p key s =
  let prog =
    lowered bits_programs D.Int32 [||] (fun ~key ~j ->
        E.cast D.Int32 (word ~key j))
  in
  draw ~by ~at:p (resolve ~by p key) D.Int32 s prog

let bits ?key s = bits_by ~by:"Nx.Rng.bits" host key s
let bits_at p ?key s = bits_by ~by:"Nx.Rng.bits_at" p key s
let uniform_programs = programs ()

let uniform_by ~by p key dt s =
  let prog =
    lowered uniform_programs dt [||] (fun ~key ~j ->
        let (Carrier { c; _ }) = carrier dt in
        (* [dt]'s bits, at most the carrier's: every draw is a value of [dt]. *)
        rounded dt (unit ~key ~p:(precision dt) c j))
  in
  draw ~by ~at:p (resolve ~by p key) dt s prog

let uniform ?key dt s = uniform_by ~by:"Nx.Rng.uniform" host key dt s
let uniform_at p ?key dt s = uniform_by ~by:"Nx.Rng.uniform_at" p key dt s

(* The Box-Muller transform of the draws [u1] and [u2] in [0, 1) with [p] bits:
   two independent standard normal draws, the cosine's then the sine's, of the
   radius from [u1] and the angle from [u2]. [u1] is floored at 2^-p, the
   smallest draw above zero, so that the logarithm is finite and no other draw
   moves. Nodes of [c], float32 or float64. *)
let box_muller ~p c u1 u2 =
  let lit = lit c in
  let u1 = E.maximum u1 (lit (Float.ldexp 1. (-p))) in
  let r = E.(sqrt (lit (-2.) * log u1)) in
  let angle = E.(u2 * lit (2. *. Float.pi)) in
  (E.(r * cos angle), E.(r * sin angle))

(* Elements [2q] and [2q + 1] are one Box-Muller transform's pair, from the
   two draws in [0, 1) of pair [q]. *)
let normal_programs = programs ()

let normal_by ~by p key dt s =
  let prog =
    lowered normal_programs dt [||] (fun ~key ~j ->
        let (Carrier { c; p; _ }) = carrier dt in
        let u = uniforms ~key ~p c E.(j / u64 2L) 2 in
        let x, y = box_muller ~p c u.(0) u.(1) in
        rounded dt E.(where (j land u64 1L = u64 0L) x y))
  in
  draw ~by ~at:p (resolve ~by p key) dt s prog

let normal ?key dt s = normal_by ~by:"Nx.Rng.normal" host key dt s
let normal_at p ?key dt s = normal_by ~by:"Nx.Rng.normal_at" p key dt s

(* Exponential(1) by inverse CDF, from [1 - u], which is never 0. The draw is [0
   - log (1 - u)], where a negation would make -0 of u = 0. *)
let exponential_programs = programs ()

let exponential_by ~by p key dt s =
  let prog =
    lowered exponential_programs dt [||] (fun ~key ~j ->
        let (Carrier { c; p; lit }) = carrier dt in
        let u = unit ~key ~p c j in
        rounded dt E.(lit 0. - log (lit 1. - u)))
  in
  draw ~by ~at:p (resolve ~by p key) dt s prog

let exponential ?key dt s =
  exponential_by ~by:"Nx.Rng.exponential" host key dt s

let exponential_at p ?key dt s =
  exponential_by ~by:"Nx.Rng.exponential_at" p key dt s

(* Parameters *)

(* Parameter [i] of a draw, of dtype [dt], at the compute dtype [c]. *)
let param c i dt = rounded c (E.input i dt)

(* A float parameter's domain: as a refusal writes it, and the boolean node of
   whether [x], the parameter at its sampler's compute dtype [c], lies in it.
   NaN lies outside each. The compute dtype holds every bound, where a narrow
   parameter dtype would round it. *)
type domain = {
  text : string;
  inside :
    's. (float, 's) D.t -> (float, 's) E.t -> (bool, D.bool_elt) E.t;
}

(* [x] is finite where [x - x] is zero, and NaN elsewhere. *)
let finite c x = E.(x - x <= lit c 0.)

let probability =
  { text = "[0, 1]"; inside = (fun c x -> E.(lit c 0. <= x && x <= lit c 1.)) }

let positive =
  { text = "(0, inf)"; inside = (fun c x -> E.(lit c 0. < x && finite c x)) }

let non_negative =
  { text = "[0, inf)"; inside = (fun c x -> E.(lit c 0. <= x && finite c x)) }

(* Poisson rates: their counts fit int32. *)
let int32_rate =
  {
    text = "[0, 2^31)";
    inside = (fun c x -> E.(lit c 0. <= x && x < lit c 2147483648.));
  }

(* Raises, at the check, naming [name]'s first element of [p] where [inside]
   of the element is false, [p]'s value there as [show] writes it, and
   [text]. A sampler checks its parameters before it draws from them, so it
   reads them in several operations ({!Donate.read}). *)
let refuse (type v s) ~by name text ~show (p : (v, s, 'd) Value.t)
    (inside : (v, s) E.t -> (bool, D.bool_elt) E.t) =
  let dt = Prim.dtype p in
  let ins : D.any iarray = [| D.Any dt |] in
  let prog = P.of_exprs ~ins [| E.any (inside (E.input 0 dt)) |] in
  let ok = map dispatched ~by (Prim.shape p) prog D.Bool [| Value.Any p |] in
  let fail i (v, ()) =
    Invalid_argument
      (Format.asprintf "%s: %s at %a is %s, not in %s" by name pp_shape i
         (show v) text)
  in
  Eval.eval ~by (Value.Check { ok; data = [ p ]; fail; lanes = 0 })

(* Checks the float parameter [p] of a sampler computing at [c] against [d]. *)
let require ~by name d (p : (float, 's, 'd) Value.t) =
  let (Carrier { c; _ }) = carrier (Prim.dtype p) in
  let show = Format.asprintf "%a" (D.pp_value (Prim.dtype p)) in
  refuse ~by name d.text ~show p (fun x ->
      d.inside c (rounded c x))

(* Checks that the counts [n] are not negative. *)
let require_counts ~by name (n : (int32, D.int32_elt, 'd) Value.t) =
  refuse ~by name "[0, inf)" ~show:Int32.to_string n (fun x ->
      E.(const D.Int32 0l <= x))

(* [p 2^53] is exact at the compute dtype, [p] being at most 1: the draw is 53
   bits of block [j] below it, rounded up, at every dtype. *)
let bernoulli_programs = programs ()

let bernoulli ?key p =
  let by = "Nx.Rng.bernoulli" in
  sampler ~by ?key [ Arg ("p", p) ] @@ fun () ->
  let p = Donate.read ~by p in
  require ~by "p" probability p;
  let dt = Prim.dtype p in
  let prog =
    lowered bernoulli_programs dt [| D.Any dt |] (fun ~key ~j ->
        let (Carrier { c; lit; _ }) = carrier dt in
        let scaled = E.(param c 0 dt * lit (Float.ldexp 1. 53)) in
        E.(bits53 (block ~key j) < cast D.Uint64 (ceil scaled)))
  in
  let key = resolve ~by (Prim.placement p) key in
  draw ~by ~params:[| Value.Any p |] key D.Bool (Prim.shape p) prog

(* Bounded integers *)

(* The 128-bit product of the uint64 nodes [a] and [b], as its high and low
   words, from their 32-bit halves: each partial product, and [mid], the sum
   of the middle column's low halves and the low product's carry, stays
   below 2^64. *)
let wide_mul a b =
  let low32 = u64 0xFFFF_FFFFL and w32 = u64 two32 in
  let a0 = E.(a land low32) and a1 = E.(a / w32) in
  let b0 = E.(b land low32) and b1 = E.(b / w32) in
  let p01 = E.(a0 * b1) and p10 = E.(a1 * b0) in
  let mid = E.((a0 * b0 / w32) + (p01 land low32) + (p10 land low32)) in
  let hi = E.((a1 * b1) + (p01 / w32) + (p10 / w32) + (mid / w32)) in
  (hi, E.(a * b))

(* Lemire's multiply-shift over 128 bits: [⌊(w 2^64 + v) r / 2^128⌋] for the
   uint64 nodes [w], [v] and [r]. With [w r = h 2^64 + l] and [v r = h' 2^64
   + l'], it is [h] plus the carry out of [l + h']: [l'] below 2^64 cannot
   carry into bit 128. Each value below [r] has [⌊2^128 / r⌋] or one more
   [w 2^64 + v] (Lemire 2019, Lemma 4.1, without the rejection), so its
   probability is within 2^-128 of [1 / r], and exact where [r] divides
   2^128. *)
let below ~w ~v r =
  let h, l = wide_mul w r in
  let sum = E.(l + fst (wide_mul v r)) in
  E.(h + cast D.Uint64 (sum < l))

(* [below] of blocks [2j] and [2j + 1] under [key]. *)
let below_at ~key j r =
  let first = E.(j * u64 2L) in
  below ~w:(block ~key first) ~v:(block ~key E.(first + u64 1L)) r

(* Draw [j] of [\[lo, hi)]: bounds of an integer dtype [dt], read at uint64
   modulo 2^64, where [hi - lo] is the range and [lo] plus a draw below it
   stores back into [dt] exactly. [~low] is [false] for a draw from 0. *)
let randint_programs = programs ()
let randint_from_zero = programs ()

let randint_prog dt ~low =
  let table = if low then randint_programs else randint_from_zero in
  let ins = if low then [| D.Any dt; D.Any dt |] else [| D.Any dt |] in
  lowered table dt ins (fun ~key ~j ->
      let wide i = E.cast D.Uint64 (E.input i dt) in
      let lo, hi = if low then (wide 0, wide 1) else (u64 0L, wide 0) in
      E.cast dt E.(lo + below_at ~key j (hi - lo)))

(* Whether [high] is above [low], or above 0 for the bounds of a draw from
   0: a program per dtype, as a sampler's is. *)
let above_programs = programs ()
let above_zero_programs = programs ()

let above dt ~low =
  let table = if low then above_programs else above_zero_programs in
  cached table dt (fun () ->
      let ins = if low then [| D.Any dt; D.Any dt |] else [| D.Any dt |] in
      let lo = if low then E.input 0 dt else E.const dt (D.zero dt) in
      let hi = E.input (if low then 1 else 0) dt in
      P.of_exprs ~ins:(Iarray.of_array ins) [| E.any E.(lo < hi) |])

(* Raises, at the check, naming the first element of the bounds' broadcast
   shape [s] where [high] is not above [low], [0] where [low] is [None]. *)
let require_range (type v r) ~by s (low : (v, r, 'd) Value.t option)
    (high : (v, r, 'd) Value.t) =
  let dt = Prim.dtype high in
  (* Applied to its format alone, [asprintf] makes its buffer at once: the
     printer makes it only for a failure. *)
  let show v = Format.asprintf "%a" (D.pp_value dt) v in
  let high = Eval.broadcast ~by s high in
  let fail i lo hi =
    Invalid_argument
      (Format.asprintf "%s: high at %a is %s, not above low %s" by pp_shape i
         (show hi) lo)
  in
  match low with
  | None ->
      let prog = above dt ~low:false in
      let ok = map dispatched ~by s prog D.Bool [| Value.Any high |] in
      let fail i (hi, ()) = fail i (show (D.zero dt)) hi in
      Eval.eval ~by (Value.Check { ok; data = [ high ]; fail; lanes = 0 })
  | Some low ->
      let low = Eval.broadcast ~by s low in
      let prog = above dt ~low:true in
      let loads = [| Value.Any low; Value.Any high |] in
      let ok = map dispatched ~by s prog D.Bool loads in
      let fail i (lo, (hi, ())) = fail i (show lo) hi in
      Eval.eval ~by (Value.Check { ok; data = [ low; high ]; fail; lanes = 0 })

let randint ?key ?low high =
  let by = "Nx.Rng.randint" in
  let args = [ Eval.Arg ("high", high) ] in
  let args =
    match low with None -> args | Some l -> Eval.Arg ("low", l) :: args
  in
  sampler ~by ?key args @@ fun () ->
  let high = Donate.read ~by high in
  let low = Option.map (Donate.read ~by) low in
  let dt = Prim.dtype high in
  if not (D.is D.Signed dt || D.is D.Unsigned dt) then
    invalid_argf "%s: %s is not an integer dtype" by (D.name dt);
  let s =
    match low with
    | None -> Prim.shape high
    | Some l -> Prim.broadcast_shape ~by (Prim.shape l) (Prim.shape high)
  in
  require_range ~by s low high;
  let prog = randint_prog dt ~low:(Option.is_some low) in
  let params =
    match low with
    | None -> [| Value.Any high |]
    | Some l -> [| Value.Any l; Value.Any high |]
  in
  draw ~by ~params (resolve ~by (Prim.placement high) key) dt s prog

(* Permute *)

(* Swap-or-not (Hoang, Morris and Rogaway, "An Enciphering Scheme Based on a
   Card Shuffle", 2012), in the paper's [6 ⌈log2 n⌉] rounds. Round [j] pairs [x]
   with [x' = (K - x) mod n] and moves [x] to [x'] where the bit of the pair's
   larger element is 1. Both elements of a pair read that one bit, so the round
   is an involution. [K] comes from the key's first split key and the bits from
   its second, so that no bit reads a block [K] read. Past the paper's bound,
   tests of whole orderings at small [n] (position against image, adjacent
   pairs, parity) find no departure from uniform. There is a program per round
   count, which reads the key and [n] as operands. [n] is below 2^62, so [K + n]
   fits. *)
let permute_programs = Array.init 64 (fun _ -> Atomic.make [])

(* [⌈log₂ n⌉] for [n >= 1], the bit length of [n - 1]. *)
let log2_ceil n =
  let rec bits b v = if v = 0 then b else bits (b + 1) (v lsr 1) in
  bits 0 (n - 1)

let rounds n = 6 * log2_ceil n

(* The program over the key, the element and [n], all uint64 but the
   element, int64. *)
let permute_prog r =
  kept permute_programs.(r / 6) (fun () ->
      let key = E.input 0 D.Uint64 in
      let n = E.input 2 D.Uint64 in
      let offsets = block ~key (u64 0L) and choices = block ~key (u64 1L) in
      let x = ref (E.bitcast D.Uint64 (E.input 1 D.Int64)) in
      for j = 0 to r - 1 do
        let k = below_at ~key:offsets (uint j) n in
        let x0 = !x in
        let x' = E.(where (x0 <= k) (k - x0) (k + n - x0)) in
        let chooser = E.threefry (counter (uint j)) choices in
        let bit = E.(block ~key:chooser (maximum x0 x') land u64 1L) in
        x := E.(where (bit = u64 1L) x' x0)
      done;
      let ins = D.[| Any Uint64; Any Int64; Any Uint64 |] in
      P.of_exprs ~ins:(Iarray.of_array ins)
        [| E.any (E.bitcast D.Int64 !x) |])

(* The 0-d uint64 [v], whole on each device of [p]: a creation that reads
   nothing, so that a program reads [v] as an operand. A constant bound into
   [permute]'s program would copy its thousands of nodes at each call. *)
let word_at ~by p v =
  let prog = P.of_exprs ~ins:[||] [| E.any (u64 v) |] in
  map dispatched ~by
    ~at:(Devices.closed (Devices.uncut p))
    [||] prog D.Uint64 [||]

let permute ?key ~n i =
  let by = "Nx.Rng.permute" in
  if n < 1 then invalid_argf "%s: n is %d, not at least 1" by n;
  sampler ~by ?key [ Arg ("i", i) ] @@ fun () ->
  let i = Donate.read ~by i in
  refuse ~by "i"
    (Printf.sprintf "[0, %d)" n)
    ~show:Int64.to_string i
    (fun x -> E.(const D.Int64 0L <= x && x < const D.Int64 (Int64.of_int n)));
  let prog = permute_prog (rounds n) in
  let at = Prim.placement i in
  let words, batch =
    match resolve ~by at key with
    | Words w -> (word_at ~by at w, [||])
    | Key k -> (pack dispatched ~by k, batch k)
  in
  let shape = Prim.broadcast_shape ~by batch (Prim.shape i) in
  let n = word_at ~by at (Int64.of_int n) in
  let loads =
    Array.map
      (fun (Value.Any x) -> Value.Any (Eval.broadcast ~by shape x))
      [| Value.Any words; Value.Any i; Value.Any n |]
  in
  map dispatched ~by shape prog D.Int64 loads

(* Rejection *)

(* A rejection loop's draw. Acceptance reads data, so the loop has a fixed
   number of rounds: [round r] is round [r]'s proposal and whether it is
   accepted, and the draw is the first proposal accepted. An element no round
   accepts takes [otherwise], or by default the last proposal, whatever its
   test. Built from the last round back, each round is one select. *)
let first_accepted ~rounds ?otherwise round =
  let last, accepted = round (rounds - 1) in
  let acc =
    ref
      (match otherwise with
      | None -> last
      | Some v -> E.where accepted last v)
  in
  for r = rounds - 2 downto 0 do
    let x, accepted = round r in
    acc := E.where accepted x !acc
  done;
  !acc

(* Gamma *)

(* Marsaglia and Tsang (2000): at a concentration of 1 or more, a normal draw
   [x] is squeezed through [v = (1 + x / √(9d))^3], [d = a - 1/3], and accepted
   against a uniform; below 1, Gamma(a) = Gamma(a + 1) U^(1/a). The acceptance
   test reads data, so a fixed ten rounds are drawn and the first acceptance
   taken. A round accepts more than 95% of proposals, least at a concentration
   of 1, which those below 1 are lifted to; an element no round accepts, about
   one in 10^13, takes the mean of Gamma(boosted), [a + 1] times the shift
   below 1.

   The draw of Gamma(boosted) and what the shift needs: the concentration [a],
   whether it is below 1, and the shift's uniform floored at 2^-p, from the
   draws in [0, 1) [u]: rounds [r] and [r + 1], [r] even, take the normals of
   one Box-Muller transform from [u.(r)] and [u.(r + 1)], so [gamma_rounds] is
   even; round [r] takes its test from [u.(gamma_rounds + r)], and the shift
   [u.(2 gamma_rounds)]. *)
let gamma_rounds = 10
let gamma_uniforms = (2 * gamma_rounds) + 1

let marsaglia ~p c a (u : _ array) =
  let lit = lit c in
  let tiny = lit (Float.ldexp 1. (-p)) in
  let below = E.(a < lit 1.) in
  let boosted = E.(where below (a + lit 1.) a) in
  let d = E.(boosted - lit (1. /. 3.)) in
  let squeeze = E.(recip (sqrt (lit 9. * d))) in
  let normals =
    Array.init (gamma_rounds / 2) (fun i ->
        box_muller ~p c u.(2 * i) u.((2 * i) + 1))
  in
  let round r =
    let x = (if r mod 2 = 0 then fst else snd) normals.(r / 2) in
    let t = E.(lit 1. + (squeeze * x)) in
    let v = E.(t * (t * t)) in
    (* [v] can be non-positive, where the logarithm is undefined: it is floored,
       and [positive] rejects it. *)
    let positive = E.(lit 0. < v) in
    let log_v = E.(log (maximum v tiny)) in
    let bound = E.((lit 0.5 * (x * x)) + (d + (-(d * v) + (d * log_v)))) in
    let test = u.(gamma_rounds + r) in
    let log_u = E.(log (maximum test tiny)) in
    (E.(d * v), E.(positive && log_u < bound))
  in
  let draw = first_accepted ~rounds:gamma_rounds ~otherwise:boosted round in
  let boost = E.maximum u.(2 * gamma_rounds) tiny in
  (draw, below, boost)

(* The logarithm of the gamma draw [j] of concentration [a], as [la + q / a]:
   [la] the logarithm of Gamma(boosted), and [q] the logarithm of the shift's
   uniform below a concentration of 1, 0 elsewhere. Apart, [q / a] stays
   unformed where a tiny [a] would make it [-inf]. *)
let log_gamma ~key ~p c j a =
  let u = uniforms ~key ~p c j gamma_uniforms in
  let acc, below, boost = marsaglia ~p c a u in
  (E.log acc, E.(where below (log boost) (lit c 0.)))

let gamma_programs = programs ()

let gamma ?key a =
  let by = "Nx.Rng.gamma" in
  sampler ~by ?key [ Arg ("a", a) ] @@ fun () ->
  let a = Donate.read ~by a in
  require ~by "a" positive a;
  let dt = Prim.dtype a in
  let prog =
    lowered gamma_programs dt [| D.Any dt |] (fun ~key ~j ->
        let (Carrier { c; p; _ }) = carrier dt in
        let a = param c 0 dt in
        let u = uniforms ~key ~p c j gamma_uniforms in
        let acc, below, boost = marsaglia ~p c a u in
        let shift = E.(boost ** recip a) in
        rounded dt E.(where below (acc * shift) acc))
  in
  let key = resolve ~by (Prim.placement a) key in
  draw ~by ~params:[| Value.Any a |] key dt (Prim.shape a) prog

(* Beta(a, b) = G(a) / (G(a) + G(b)) for independent gammas, element [j]'s
   being the {!gamma} draws [2j] and [2j + 1] of its key, formed as [1 / (1 +
   exp d)], [d = log G(b) - log G(a)], so that two gammas that underflow keep
   their ratio. A gamma below
   a concentration of 1 is [acc U^(1/a)], so [d = log acc_b - log acc_a + q_b /
   b - q_a / a] with [q = log U] there and 0 elsewhere. Each [q / a] alone is
   [-∞] at a tiny concentration, and two of them make NaN, so the shifts are
   scaled by [s = min a b] before they meet: [(s/b) q_b - (s/a) q_a] is finite,
   and its quotient by [s] is [d]'s shift, an infinity only where the draw is 0
   or 1. The quotient is a division, where [q · (1 / s)] would make NaN of a
   zero [q]. A draw that would round to 0 or 1 is the nearest value of [dt]
   inside (0, 1), its least positive value or its predecessor of 1, both
   values of the compute dtype too, so the one rounding keeps them: a
   draw's complement [1 - x] is then never 0. *)
let beta_programs = programs ()

let beta ?key a b =
  let by = "Nx.Rng.beta" in
  sampler ~by ?key [ Arg ("a", a); Arg ("b", b) ] @@ fun () ->
  let a = Donate.read ~by a in
  let b = Donate.read ~by b in
  require ~by "a" positive a;
  require ~by "b" positive b;
  let dt = Prim.dtype a in
  let s = Prim.broadcast_shape ~by (Prim.shape a) (Prim.shape b) in
  let prog =
    lowered beta_programs dt [| D.Any dt; D.Any dt |] (fun ~key ~j ->
        let (Carrier { c; p; lit }) = carrier dt in
        let a = param c 0 dt and b = param c 1 dt in
        let even = E.(j * u64 2L) in
        let la, qa = log_gamma ~key ~p c even a in
        let lb, qb = log_gamma ~key ~p c E.(even + u64 1L) b in
        let least = E.minimum a b in
        let shift = E.(((least / b * qb) - (least / a * qa)) / least) in
        let d = E.(lb - la + shift) in
        let f = D.float_format dt in
        let least = lit (f.min_normal *. f.epsilon) in
        (* Every multiple of [2^-p] in [[0, 1)] is a value of [dt]: the
           largest below 1 is [1 - 2^-p]. *)
        let below_one = lit (1. -. Float.ldexp 1. (-precision dt)) in
        rounded dt
          E.(minimum (maximum (lit 1. / (lit 1. + exp d)) least) below_one))
  in
  let key = resolve ~by (Prim.placement a) key in
  draw ~by ~params:[| Value.Any a; Value.Any b |] key dt s prog

(* Von Mises *)

(* Best and Fisher's rejection (1979) from a wrapped Cauchy envelope of
   parameter [rho]: a proposal from one uniform, accepted against a second with
   the squeeze [y (2 - y) > v] or the bound [log (y / v) + 1 - y >= 0].
   Acceptance is lowest as the concentration grows, near 0.66, so twenty rounds
   leave 5e-10 of an element unaccepted, which takes its last proposal, a draw
   from the envelope. Round [r] reads the element's draws in [0, 1) [2r] and
   [2r + 1].

   The textbook constants cancel at both ends, so the draw is written in the
   uniform's half angle [phi = π (u - 1/2)], with [D = τ + √(2τ)], [τ = 1 + √(1
   + 4κ²)], [rho = 2κ / D], [1 - rho = (D - 2κ) / D] and [A = D (1 - rho)² / 4]:

   denom = (1 - rho)² + 4 rho cos² phi, y = A (1 + rho)² / denom,

   theta = 2 asin (|sin phi| (1 - rho) / √denom), signed as phi,

   where [D - 2κ = 1 + 1 / (√(1 + 4κ²) + 2κ) + √(2τ)] does not cancel. From κ =
   1 up the constants are formed in [e = 1 / (2κ)], which keeps them finite: [d
   = h + e + g], [h = √(1 + e²)], [g = √(2e (e + h))], [rho = 1 / d], [1 - rho =
   √e w / d], [A = w² / (4d)] and [w = e √e / (h + 1) + √e + √(2 (e + h))]. At κ
   = 0, [rho] is 0, [y] is 1, every proposal is accepted, and [theta] is [2
   phi]. *)
let von_mises_rounds = 20

let wrapped_cauchy c kappa =
  let lit = lit c in
  (* Each regime reads a concentration of its own range, so neither divides by
     zero or overflows where the other is selected. *)
  let large = E.(lit 1. <= kappa) in
  let small_kappa = E.where large (lit 0.) kappa in
  let large_kappa = E.where large kappa (lit 1.) in
  let two_kappa = E.(lit 2. * small_kappa) in
  let root = E.(sqrt (lit 1. + (two_kappa * two_kappa))) in
  let tau = E.(lit 1. + root) in
  let r = E.(sqrt (lit 2. * tau)) in
  let dd = E.(tau + r) in
  let gap = E.(lit 1. + recip (root + two_kappa) + r) in
  let e = E.(lit 0.5 / large_kappa) in
  let h = E.(sqrt (lit 1. + (e * e))) in
  let d = E.(h + e + sqrt (lit 2. * (e * (e + h)))) in
  let w = E.((e * sqrt e / (h + lit 1.)) + sqrt e + sqrt (lit 2. * (e + h))) in
  let rho = E.(where large (recip d) (two_kappa / dd)) in
  let one_minus_rho = E.(where large (sqrt e * w / d) (gap / dd)) in
  let a = E.(where large (w * w / (lit 4. * d)) (gap * gap / (lit 4. * dd))) in
  (rho, one_minus_rho, a)

let von_mises_programs = programs ()

let von_mises ?key kappa =
  let by = "Nx.Rng.von_mises" in
  sampler ~by ?key [ Arg ("k", kappa) ] @@ fun () ->
  let kappa = Donate.read ~by kappa in
  require ~by "k" non_negative kappa;
  let dt = Prim.dtype kappa in
  let prog =
    lowered von_mises_programs dt [| D.Any dt |] (fun ~key ~j ->
        let (Carrier { c; p; lit }) = carrier dt in
        let rho, one_minus_rho, a = wrapped_cauchy c (param c 0 dt) in
        let one_plus_rho = E.(lit 1. + rho) in
        let lift = E.(a * (one_plus_rho * one_plus_rho)) in
        let denom phi =
          let cs = E.cos phi in
          E.((one_minus_rho * one_minus_rho) + (lit 4. * rho * (cs * cs)))
        in
        let rounds = von_mises_rounds in
        let u = uniforms ~key ~p c j (2 * rounds) in
        let round r =
          let u, v = (u.(2 * r), u.((2 * r) + 1)) in
          let phi = E.((u - lit 0.5) * lit Float.pi) in
          let y = E.(lift / denom phi) in
          let squeeze = E.(v < y * (lit 2. - y)) in
          let bound = E.(lit (-1.) <= log (y / v) - y) in
          (phi, E.(squeeze || bound))
        in
        let phi = first_accepted ~rounds round in
        let half = E.(abs (sin phi) * one_minus_rho / sqrt (denom phi)) in
        let theta = E.(sign phi * (lit 2. * asin (minimum half (lit 1.)))) in
        rounded dt theta)
  in
  let params = [| Value.Any kappa |] in
  let key = resolve ~by (Prim.placement kappa) key in
  draw ~by ~params key dt (Prim.shape kappa) prog

(* Counts *)

let not_ x = E.(x = const D.Bool false)

(* Log pmfs at integer-valued counts, written so that no term grows with the
   counts: the direct forms cancel terms of size [m log m] to a margin of order
   one, which float32 loses above a mean of ten thousand. With Stirling's
   formula for the factorials they are sums of saddle-point deviances [bd0 (x,
   m) = x log (x/m) + m - x], remainders [stirlerr x] of Stirling's series and a
   logarithm of order one (Loader, 2000).

   Near [x = m] the deviance is itself a cancellation, so there it comes from
   Loader's series in [v = (x - m) / (x + m)], whose terms all have one sign;
   [deviance x m d] takes [d = x - m] from its caller, who forms it without
   subtracting two large numbers. The remainder's asymptotic series holds from 8
   up; below, it is read off a shift by eight. Both regimes of each [where] run
   everywhere, so the arithmetic stays finite where it is not selected. *)

let stirlerr lit y =
  let main y = E.(((y + lit 0.5) * log y) - y + lit Special.log_sqrt_2pi) in
  let tail y =
    let y2 = E.(y * y) in
    E.((lit (1.0 /. 12.0) - ((lit (1.0 /. 360.0) - (lit (1.0 /. 1260.0) / y2)) / y2)) / y)
  in
  let shifted = E.(y + lit 8.0) in
  let product = ref E.(y + lit 1.0) in
  for i = 2 to 8 do
    product := E.(!product * (y + lit (float_of_int i)))
  done;
  let small = E.(main shifted + tail shifted - log !product - main y) in
  E.(where (y < lit 8.0) small (tail y))

let deviance lit x m d =
  let s = E.(x + m) in
  let v = E.(d / s) in
  let v2 = E.(v * v) in
  let acc = ref E.(d * v) in
  let term = ref E.(lit 2.0 * x * v) in
  for j = 1 to 6 do
    term := E.(!term * v2);
    let odd = lit (float_of_int ((2 * j) + 1)) in
    acc := E.(!acc + (!term / odd))
  done;
  let direct = E.((x * log (x / m)) - x + m) in
  E.(where (abs d < lit 0.1 * s) !acc direct)

(* The Poisson log pmf: [-bd0 (k, rate) - log (2π k) / 2 - stirlerr k]. *)
let log_poisson_pmf lit k rate =
  let spread = E.(lit 0.5 * log (lit (2.0 *. Float.pi) * k)) in
  E.(where (k < lit 0.5) (-rate)
       (-deviance lit k rate (k - rate) - spread - stirlerr lit k))

(* The binomial log pmf of [n] trials of probability [p], [q = 1 - p]:

   stirlerr n - stirlerr k - stirlerr (n - k) - bd0 (k, n p) - bd0 (n - k, n q)
   - log (2π k (n - k) / n) / 2,

   both deviances taking their difference from [n p - k]. The counts [0] and [n]
   have their own branches; the rest is read at a count strictly inside them. *)
let log_binomial_pmf lit k n p q =
  let inside = E.(maximum (minimum k (n - lit 1.0)) (lit 1.0)) in
  let rest = E.(n - inside) in
  let d = E.(inside - (n * p)) in
  let saddle =
    E.(stirlerr lit n - stirlerr lit inside - stirlerr lit rest
       - deviance lit inside (n * p) d
       - deviance lit rest (n * q) (-d))
  in
  let spread = E.(log (lit (2.0 *. Float.pi) * inside) + log1p (-(inside / n))) in
  E.(where (k < lit 0.5) (n * log1p (-p))
       (where (n - lit 0.5 < k) (n * log p) (saddle - (lit 0.5 * spread))))

(* Two regimes with a fixed round count each, chosen per element, so the shape
   of the computation does not depend on the rate. Below 10, inversion: one
   uniform against the cumulative pmf over 48 terms, the mass beyond them 4e-18
   at rate 10. The pmf is [exp (-rate)] at 0, then each term the last times
   [rate / i], so a rate of 0 puts the whole mass on the count 0. From 10 up,
   Hörmann's transformed rejection with squeeze (PTRS): sixteen rounds, each
   accepting 0.75 to 0.89, leave 2e-10 of an element unaccepted, which takes
   its last proposal, a draw from the hat with mean near the rate. The elements
   the inversion owns see a rate of 1e5 there, away from the hat's poles
   below 1. Inversion reads the element's draw in [0, 1) [0], and rejection's
   round [r] its draws [1 + 2r] and [2 + 2r]. *)
let poisson_inversion_rounds = 48
let poisson_rejection_rounds = 16

let poisson_programs = programs ()

let poisson ?key rate =
  let by = "Nx.Rng.poisson" in
  sampler ~by ?key [ Arg ("rate", rate) ] @@ fun () ->
  let rate = Donate.read ~by rate in
  require ~by "rate" int32_rate rate;
  let dt = Prim.dtype rate in
  let prog =
    lowered poisson_programs dt [| D.Any dt |] (fun ~key ~j ->
        let (Carrier { c; p; lit }) = carrier dt in
        let rate = param c 0 dt in
        let draws = uniforms ~key ~p c j (1 + (2 * poisson_rejection_rounds)) in
        let small = not_ E.(lit 10.0 <= rate) in
        let inversion =
          let u = draws.(0) in
          let pmf = ref E.(exp (-rate)) in
          let cdf = ref (lit 0.0) and count = ref (lit 0.0) in
          for i = 0 to poisson_inversion_rounds - 1 do
            if i > 0 then pmf := E.(!pmf * (rate / lit (float_of_int i)));
            cdf := E.(!cdf + !pmf);
            count := E.(!count + where (!cdf < u) (lit 1.0) (lit 0.0))
          done;
          !count
        in
        let rejection =
          let rounds = poisson_rejection_rounds in
          let lam = E.where small (lit 1e5) rate in
          let b = E.(lit 0.931 + (lit 2.53 * sqrt lam)) in
          let a = E.(lit (-0.059) + (lit 0.02483 * b)) in
          let log_inv_alpha = E.(log (lit 1.1239 + (lit 1.1328 / (b - lit 3.4)))) in
          let vr = E.(lit 0.9277 - (lit 3.6224 / (b - lit 2.0))) in
          let round r =
            let u, v = (draws.(1 + (2 * r)), draws.(2 + (2 * r))) in
            let u = E.(u - lit 0.5) in
            let us = E.(lit 0.5 - abs u) in
            let proposal = E.(floor ((((lit 2.0 * a / us) + b) * u) + lam + lit 0.43)) in
            (* A [us] of zero sends the proposal to an infinity and an infinite
               rate makes it NaN: the tests reject both, and the count the cast
               reads stays finite. *)
            let count =
              E.(where (lit 0.0 <= proposal) (minimum proposal (lit 2147483647.0)) (lit 0.0))
            in
            let squeeze = E.(lit 0.07 <= us && v <= vr) in
            let reject = E.(proposal < lit 0.0 || (us < lit 0.013 && us < v)) in
            let lhs = E.(log v + log_inv_alpha - log ((a / (us * us)) + b)) in
            let accepted = E.(not_ reject && lhs <= log_poisson_pmf lit count lam) in
            (count, E.(squeeze || accepted))
          in
          first_accepted ~rounds round
        in
        E.(cast D.Int32 (where small inversion rejection)))
  in
  let params = [| Value.Any rate |] in
  let key = resolve ~by (Prim.placement rate) key in
  draw ~by ~params key D.Int32 (Prim.shape rate) prog

(* Binomial(n, p) counts the failures of [1 - p] where [p] exceeds one half, so
   the regimes see [p <= 1/2], chosen per element by the mean [n p]. Below 10,
   inversion over 48 terms: they follow from [(1 - p)^n] by the ratios [(n - j)
   p / ((j + 1) (1 - p))], summed in logarithms, and a uniform scaled by their
   sum meets their running sum, so the count never passes [n]; the mass beyond
   is below 1e-16. From 10 up, Hörmann's transformed rejection (BTRS, 1993):
   eighteen rounds, each accepting at least 0.71, leave 2e-10 of an element
   unaccepted, which takes its last proposal. The elements the inversion owns
   see [n = 1000, p = 1/2] there. Inversion reads the element's draw in [0, 1)
   [0], and rejection's round [r] its draws [1 + 2r] and [2 + 2r]. *)
let binomial_inversion_rounds = 48
let binomial_rejection_rounds = 18

let binomial_programs = programs ()

let binomial ?key (count : (int32, D.int32_elt, 'd) Value.t) prob =
  let by = "Nx.Rng.binomial" in
  sampler ~by ?key [ Arg ("n", count); Arg ("p", prob) ] @@ fun () ->
  let count = Donate.read ~by count in
  let prob = Donate.read ~by prob in
  require_counts ~by "n" count;
  require ~by "p" probability prob;
  let dt = Prim.dtype prob in
  let s = Prim.broadcast_shape ~by (Prim.shape count) (Prim.shape prob) in
  let prog =
    lowered binomial_programs dt [| D.Any D.Int32; D.Any dt |] (fun ~key ~j ->
        let (Carrier { c; p = bits; lit }) = carrier dt in
        let count = E.input 0 D.Int32 in
        let n = E.cast c count in
        let p = param c 1 dt in
        let flip = E.(lit 0.5 < p) in
        let p = E.(where flip (lit 1.0 - p) p) in
        let small = not_ E.(lit 10.0 <= n * p) in
        let n_draws = 1 + (2 * binomial_rejection_rounds) in
        let draws = uniforms ~key ~p:bits c j n_draws in
        let inversion =
          (* Term [i] holds [log (n (n - 1) … (n - i + 1) / i! (p / q)^i)]:
             the logarithms of the ratios [(n - l) p / ((l + 1) q)], summed over
             [l < i]. *)
          let odds = E.(log p - log1p (-p)) in
          let base = E.(n * log1p (-p)) in
          let ratios = ref (lit 0.0) and cdf = ref (lit 0.0) in
          let cdfs =
            Array.init binomial_inversion_rounds (fun i ->
                if i > 0 then begin
                  let l = float_of_int (i - 1) in
                  let left = E.(maximum (n - lit l) (lit 0.0)) in
                  let ratio = E.(log (left / lit (l +. 1.0))) in
                  ratios := E.(!ratios + (ratio + odds))
                end;
                cdf := E.(!cdf + exp (base + !ratios));
                !cdf)
          in
          let u = E.(draws.(0) * !cdf) in
          Array.fold_left
            (fun acc cdf -> E.(acc + where (cdf < u) (lit 1.0) (lit 0.0)))
            (lit 0.0) cdfs
        in
        let rejection =
          let rounds = binomial_rejection_rounds in
          let n = E.where small (lit 1000.0) n and p = E.where small (lit 0.5) p in
          let q = E.(lit 1.0 - p) in
          let mean = E.(n * p) in
          let spq = E.(sqrt (mean * q)) in
          let b = E.(lit 1.15 + (lit 2.53 * spq)) in
          let a = E.(lit (-0.0873) + (lit 0.0248 * b) + (lit 0.01 * p)) in
          let centre = E.(mean + lit 0.5) in
          let log_alpha = E.(log ((lit 2.83 + (lit 5.1 / b)) * spq)) in
          let vr = E.(lit 0.92 - (lit 4.2 / b)) in
          let mode = E.(floor ((n + lit 1.0) * p)) in
          let log_mode = log_binomial_pmf lit mode n p q in
          let round r =
            let u, v = (draws.(1 + (2 * r)), draws.(2 + (2 * r))) in
            let u = E.(u - lit 0.5) in
            let us = E.(lit 0.5 - abs u) in
            let proposal = E.(floor ((((lit 2.0 * a / us) + b) * u) + centre)) in
            (* A [us] of zero sends the proposal to an infinity, which the range
               test rejects; the count stays finite for the cast. *)
            let count =
              E.(where (lit 0.0 <= proposal) (minimum proposal n) (lit 0.0))
            in
            let inside = E.(lit 0.0 <= proposal && proposal <= n) in
            let squeeze = E.(lit 0.07 <= us && v <= vr) in
            let lhs = E.(log v + log_alpha - log ((a / (us * us)) + b)) in
            let pmf = E.(log_binomial_pmf lit count n p q - log_mode) in
            (count, E.(inside && (squeeze || lhs <= pmf)))
          in
          first_accepted ~rounds round
        in
        let y = E.(cast D.Int32 (where small inversion rejection)) in
        E.(where flip (count - y) y))
  in
  let params = [| Value.Any count; Value.Any prob |] in
  draw ~by ~params (resolve ~by (Prim.placement count) key) D.Int32 s prog

(* Truncated normal *)

(* Inverse-CDF truncation: one uniform [u] per draw and no acceptance test, so
   that the cost does not depend on the interval's mass. The draw [x] has [ndtr
   x = (1 - u) ndtr lower + u ndtr upper], and equally [Q x = (1 - u) Q lower +
   u Q upper] for the mass [Q x = ndtr (-x)] above it. Each is a sum of positive
   terms, which keeps the relative precision of its parts, held as masses for
   the central route and as logarithms for the tails, so that no bound is too
   far out. The smaller of the two, at most 1/2, is inverted: right of zero
   through [Q], left of it through [ndtr], so that both tails of an interval
   about zero keep their digits. This follows SciPy's [truncnorm], which
   chooses the side from the bounds where this chooses it per draw.

   [u] is floored at 2^-p, its least positive value, so that an open lower side
   gives a finite draw. A draw within its error of a bound can round past it,
   so it is clamped into the interval. *)

let not_nan = { text = "[-inf, inf]"; inside = (fun _ x -> E.(x = x)) }

(* A bound's masses below and above it, [ndtr b] and [Q b], then their
   logarithms, at the compute dtype: one map at the bound's own shape. *)
let mass_programs = programs ()

let masses ~by (b : (float, 's, 'd) Value.t) =
  let dt = Prim.dtype b in
  let (Carrier { c; lit; _ }) = carrier dt in
  let prog =
    cached mass_programs dt (fun () ->
        let x = rounded c (E.input 0 dt) in
        let positive, n, log_n, log_m = Special.ndtr_halves x in
        let m = E.(lit 1. - n) in
        let side y z = E.(any (where positive y z)) in
        P.of_exprs ~ins:[| D.Any dt |]
          [| side m n; side n m; side log_m log_n; side log_n log_m |])
  in
  let layout = Nx_array.Layout.contiguous (Iarray.of_array (Prim.shape b)) in
  let below, (above, (log_below, (log_above, ()))) =
    Eval.eval ~by
      (Value.Map
         {
           layout;
           prog;
           outs = Value.[ c; c; c; c ];
           loads = [| Value.Plain b |];
           at = None;
         })
  in
  Value.
    [| Any below; Any above; Any log_below; Any log_above |]

(* [log (exp a + exp b)], [-inf] where both are. *)
let log_sum c a b =
  let m = E.maximum a b in
  let finite = E.(where (lit c Float.neg_infinity < m) m (lit c 0.)) in
  E.(m + log1p (exp (minimum a b - finite)))

let truncated_normal_programs = programs ()

let truncated_normal ?key lower upper =
  let by = "Nx.Rng.truncated_normal" in
  sampler ~by ?key [ Arg ("lower", lower); Arg ("upper", upper) ] @@ fun () ->
  let lower = Donate.read ~by lower in
  let upper = Donate.read ~by upper in
  require ~by "lower" not_nan lower;
  require ~by "upper" not_nan upper;
  let dt = Prim.dtype lower in
  let s = Prim.broadcast_shape ~by (Prim.shape lower) (Prim.shape upper) in
  let ins =
    let (Carrier { c; _ }) = carrier dt in
    Array.append [| D.Any dt; D.Any dt |] (Array.make 8 (D.Any c))
  in
  let prog =
    lowered truncated_normal_programs dt ins (fun ~key ~j ->
        let (Carrier { c; p; lit }) = carrier dt in
        let mass i = E.input i c in
        let below_lo = mass 2 and above_lo = mass 3 in
        let log_below_lo = mass 4 and log_above_lo = mass 5 in
        let below_hi = mass 6 and above_hi = mass 7 in
        let log_below_hi = mass 8 and log_above_hi = mass 9 in
        let u = E.maximum (unit ~key ~p c j) (lit (Float.ldexp 1. (-p))) in
        let v = E.(lit 1. - u) in
        let mix lo hi = E.((v * lo) + (u * hi)) in
        let right = mix above_lo above_hi and left = mix below_lo below_hi in
        let on_right = E.(right < left) in
        let side y z = E.where on_right y z in
        let q = side right left in
        let log_q =
          log_sum c
            E.(log v + side log_above_lo log_below_lo)
            E.(log u + side log_above_hi log_below_hi)
        in
        (* [log_q] is [-inf] only where both masses on its side underflow, both
           bounds far out on it: the draw is then the nearer bound, onto which a
           draw of 0 clamps. *)
        let finite = E.(lit Float.neg_infinity < log_q) in
        let log_half = -.Special.ln2 in
        let y =
          Special.ndtri_mass
            E.(q - lit 0.5)
            (E.where finite log_q (lit log_half))
        in
        let x = E.(where finite (where on_right (-y) y) (lit 0.)) in
        let lower = param c 0 dt and upper = param c 1 dt in
        let least = E.minimum lower upper and most = E.maximum lower upper in
        rounded dt E.(minimum (maximum x least) most))
  in
  let params =
    Array.concat
      [
        [| Value.Any lower; Value.Any upper |];
        masses ~by lower;
        masses ~by upper;
      ]
  in
  draw ~by ~params (resolve ~by (Prim.placement lower) key) dt s prog

(* Reductions along a draw's last axis *)

(* The reductions [rs] of [prog]'s outputs along the last axis of [shape],
   over [loads] broadcast to it, in one loop. *)
let reduce_last ~by shape prog rs loads =
  let loads =
    Iarray.init (Array.length loads) (fun i ->
        let (Value.Any x) = loads.(i) in
        Value.Plain (Eval.broadcast ~by shape x))
  in
  Eval.eval ~by
    (Value.Reduce
       {
         layout = Nx_array.Layout.contiguous (Iarray.of_array shape);
         axes = [| Array.length shape - 1 |];
         prog;
         reductions = rs;
         loads;
         at = None;
       })

(* [x], [shape] without its last axis, with that axis back as one of [1], by a
   map. *)
let last_kept ~by shape x =
  let r = Array.length shape in
  Eval.mapped ~by (Iarray.init r (fun a -> if a = r - 1 then -1 else a)) x

(* [x] reduced along the last axis of [shape], its program's output folded by
   [monoid] in [c], kept as an axis of 1. *)
let along_last ~by shape prog monoid c loads =
  let x, () =
    reduce_last ~by shape prog Value.[ Monoid (monoid, 0, c) ] loads
  in
  last_kept ~by shape x

(* Dirichlet *)

(* A row's gamma draws normalised in logarithms. Draw [j] is [G_j = exp (la_j +
   q_j / a_j)] ({!log_gamma}), and [q_j / a_j] overflows to [-inf] at a tiny
   concentration, so the logarithms are scaled by [s], the least of 1 and the
   row's concentrations: [z_j = s la_j + (s / a_j) q_j] is finite, since [s /
   a_j <= 1], and [log G_j = z_j / s]. The draw is then [e_j / d] for [e_j =
   exp ((z_j - max z) / s)], one of them exactly 1 and each at most [1 + 4u],
   [u] the carrier's unit roundoff (Exp's two ulps), and [d] their row's sum,
   so that no row is NaN or all zero.

   [d] is added in integers, which no order of addition changes, so that it
   has one value on every kernel library, at every placement and compiled. For
   a row of [n], each [e_j] is cut into [L] limbs of [w = 62 - ⌈log₂ n⌉] bits,
   limb [k] the [k]th [w]-bit digit of [e_j] as a fixed-point number, the first
   holding its integer part too: [x = e_j 2^w], [h = floor x], then [x - h]
   scaled again, each exact in the carrier. Each limb is summed over the row as
   uint64. The first sum is below [n 2^(w + 1) <= 2^63], since [e_j < 2], and
   the others below [n 2^w <= 2^62], so none wraps, up to the most elements
   an array holds, [2^53], where [w] is 9. The sums are carried from the last,
   so that each but the first is below [2^w], each carried sum being at most
   the first's bound or [n 2^w], then cast to the carrier and added from the
   last, each scaled by [2^-w]: [d0], a function of the integer sums alone.

   [L = ⌈(p + ⌈log₂ n⌉ + 2) / w⌉], [p] the carrier's precision, so that the
   digits below the last limb weigh less than [n 2^-Lw <= u / 4] of the
   row's sum: one limb for float32 rows up to 2^18 elements and float64 ones
   up to 8, two for float32 rows up to 2^32 and float64 ones up to 2^23. The
   row's greatest [e_j] is 1, so the sum of the cut terms [R] is at least 1
   and within [u / 4] of the row's sum [E]. The carried tail below the first
   limb is below 1 in its units, so its [L - 1] casts and additions move [d0]
   by less than [((1 + u)^(L-1) - 1) 2^-w] of [R], and [d0 = R (1 + θ)] with
   [|θ| <= 2u] plus that and [u²]. Each quotient rounds once, by [u] where
   normal and half the least subnormal elsewhere, so a row's elements sum to
   1 within [(1 + u/4)(1 + u) / (1 - θ) - 1]. That is at most [3.28u] at
   every [n] up to [2^53] elements and every width from 9 to the row's own,
   a finite set of cases evaluated in exact rationals; [4u] is the bound
   stated. The greatest element, [1 / d0] rounded, is at least
   [(1 - 8u) / n], since [d0 <= E (1 + θ)] and [E <= n (1 + 4u)].

   The [e_j] are computed once, into an array the sums and the quotients
   read. Recomputed in each, eager nx.cuda took 7% to 21% longer on one row
   of 65,536 with two limbs; compiled, the two are one program, which
   computes [e_j] in each kernel. *)
let dirichlet_programs = programs ()

(* The width rows of [2^53] elements take, the most an array holds, and so
   the least any row takes. *)
let least_width = 9

type 'd u64 = (int64, D.uint64_elt, 'd) Value.t

(* Reductions of a program's outputs [k] to [l - 1] summed as uint64 and of
   output [l] summed in [c], with their results listed. *)
type ('d, 's) sums =
  | Sums :
      ('d, 'r) Value.reductions * ('r -> 'd u64 list * (float, 's, 'd) Value.t)
      -> ('d, 's) sums

let rec sums : type d s. int -> int -> (float, s) D.t -> (d, s) sums =
 fun k l c ->
  if k = l then
    Sums (Value.[ Monoid (Nx_kernel.Sum, l, c) ], fun (fs, ()) -> ([], fs))
  else
    let (Sums (rs, read)) = sums (k + 1) l c in
    let read (h, r) =
      let hs, fs = read r in
      (h :: hs, fs)
    in
    Sums (Value.(Monoid (Nx_kernel.Sum, k, D.Uint64) :: rs), read)

(* [e]'s first [l] limbs of [w] bits, as uint64. *)
let limbs ~lit w l e =
  let up = lit (Float.ldexp 1. w) in
  let rec go k x =
    if k = l then []
    else
      let h = E.floor x in
      E.cast D.Uint64 h :: go (k + 1) E.((x - h) * up)
  in
  go 0 E.(e * up)

(* [d0] in [c] from the sums of the first limb, [first], and of the others,
   [rest]: carried from the last, then added from the last. *)
let divisor ~lit c w first rest =
  let base = u64 (Int64.shift_left 1L w) in
  let low = u64 (Int64.pred (Int64.shift_left 1L w)) in
  let down = lit (Float.ldexp 1. (-w)) in
  let plus q s = match q with None -> s | Some q -> E.(s + q) in
  (* [s] a limb's sum, [q] the carry into it, [a] the limbs below it in its
     units. *)
  let step s (q, a) =
    let s = plus q s in
    let digit = E.(cast c (s land low)) in
    let a = match a with None -> digit | Some a -> E.(digit + (a * down)) in
    (Some E.(s / base), Some a)
  in
  let q, a = List.fold_right step rest (None, None) in
  let first = E.cast c (plus q first) in
  let d = match a with None -> first | Some a -> E.(first + (a * down)) in
  E.(d * down)

let dirichlet_by ~by ~width ?key a =
  sampler ~by ?key [ Arg ("a", a) ] @@ fun () ->
  let a = Donate.read ~by a in
  let s = Prim.shape a in
  let r = Array.length s in
  if r = 0 then invalid_argf "%s: concentrations of shape [] have no axis" by;
  require ~by "a" positive a;
  let key = resolve ~by (Prim.placement a) key in
  let dt = Prim.dtype a in
  let (Carrier { c; p; lit }) = carrier dt in
  let shape = drawn_shape ~by ~params:true (source_batch key) s in
  let g = log2_ceil (max 1 shape.(Array.length shape - 1)) in
  let w = Option.value width ~default:(62 - g) in
  if w < least_width || w > 62 - g then
    invalid_argf "%s: limbs of %d bits, outside [%d, %d] for rows of %d" by w
      least_width (62 - g) shape.(Array.length shape - 1);
  let l = (p + g + 2 + w - 1) / w in
  if s.(r - 1) = 0 then
    (* No element: zeros where [a] lies, whole on each of its devices. *)
    let at = Devices.closed (Devices.uncut (Prim.placement a)) in
    let prog = P.of_exprs ~ins:[||] [| E.(any (const dt 0.)) |] in
    map dispatched ~by ~at shape prog dt [||]
  else
    let least =
      let x = E.minimum (rounded c (E.input 0 dt)) (lit 1.) in
      along_last ~by s
        (P.of_exprs ~ins:[| D.Any dt |] [| E.any x |])
        Nx_kernel.Min c [| Value.Any a |]
    in
    let prog =
      lowered dirichlet_programs dt [| D.Any dt; D.Any c |] (fun ~key ~j ->
          let a = param c 0 dt and least = E.input 1 c in
          let la, q = log_gamma ~key ~p c j a in
          E.((least * la) + (least / a * q)))
    in
    let z = draw ~by ~params:[| Value.Any a; Value.Any least |] key c s prog in
    let top =
      along_last ~by shape (P.identity c) Nx_kernel.Max c [| Value.Any z |]
    in
    let terms =
      let e = E.(exp ((input 0 c - input 1 c) / input 2 c)) in
      map dispatched ~by shape
        (P.of_exprs ~ins:[| D.Any c; D.Any c; D.Any c |] [| E.any e |])
        c
        (Array.map
           (fun (Value.Any x) -> Value.Any (Eval.broadcast ~by shape x))
           [| Value.Any z; Value.Any top; Value.Any least |])
    in
    let e = E.input 0 c in
    let (Sums (rs, read)) = sums 0 l c in
    let outs = List.map E.any (limbs ~lit w l e) @ [ E.any e ] in
    let prog = P.of_exprs ~ins:[| D.Any c |] (Iarray.of_list outs) in
    let hs, fs = read (reduce_last ~by shape prog rs [| Value.Any terms |]) in
    let d0 =
      divisor ~lit c w (E.input 1 D.Uint64)
        (List.init (l - 1) (fun k -> E.input (2 + k) D.Uint64))
    in
    (* Integers carry no derivative. [zero_of fs], [fs] the row's float sum of
       the [e_j] from the same loop, is [+0], since [fs] is finite; a
       differentiation that tracks [fs] gives it the float sum's tangent, which
       so becomes the divisor's. *)
    let float_sum = 1 + l in
    let d = E.(d0 + Special.zero_of (input float_sum c)) in
    let out = rounded dt E.(e / d) in
    let row x = Value.Any (Eval.broadcast ~by shape (last_kept ~by shape x)) in
    let loads =
      Array.concat
        [ [| Value.Any terms |]; Array.of_list (List.map row hs); [| row fs |] ]
    in
    let ins =
      Array.concat
        [ [| D.Any c |]; Array.make l (D.Any D.Uint64); [| D.Any c |] ]
    in
    map dispatched ~by shape
      (P.of_exprs ~ins:(Iarray.of_array ins) [| E.any out |])
      dt loads

let dirichlet ?key a = dirichlet_by ~by:"Nx.Rng.dirichlet" ~width:None ?key a

let dirichlet_width w ?key a =
  dirichlet_by ~by:"Nx.Rng.dirichlet_width" ~width:(Some w) ?key a

(* Categorical *)

(* Gumbel-max: the argmax of the logits plus Gumbel noise [-log e], [e] an
   exponential draw, is a draw of the distribution they describe. [e] comes from
   [b] random bits [k], 53 at float64 and 32 otherwise: [-log1p (-lo)] for [lo =
   (k + 1/2) 2^-b] below 1/2, else [-log hi] for [hi = (2^b - 1 - k + 1/2)
   2^-b], so that it keeps its relative precision near 0, where the noise that
   wins lies, and is never 0 or infinite. The noise is then bounded by [(b + 1)
   ln 2] above and [-ln ((b + 1) ln 2)] below. *)
let gumbel_noise (type s) ~key (c : (float, s) D.t) j : (float, s) E.t =
  let b, k =
    match c with
    | D.Float64 -> (53, bits53 (block ~key j))
    | _ -> (32, E.(word ~key j land u64 0xFFFF_FFFFL))
  in
  let scale = lit c (Float.ldexp 1. (-b)) in
  let half = lit c 0.5 in
  let top = u64 (Int64.sub (Int64.shift_left 1L b) 1L) in
  let lo = E.((cast c k + half) * scale) in
  let hi = E.((cast c (top - k) + half) * scale) in
  let half_range = u64 (Int64.shift_left 1L (b - 1)) in
  let low = E.(k < half_range) in
  let e = E.(where low (lit c 0. - log1p (-lo)) (lit c 0. - log hi)) in
  E.(-log e)

let gumbel_programs = programs ()

let gumbel_by ~by p key dt s =
  let prog =
    lowered gumbel_programs dt [||] (fun ~key ~j ->
        let (Carrier { c; _ }) = carrier dt in
        rounded dt (gumbel_noise ~key c j))
  in
  draw ~by ~at:p (resolve ~by p key) dt s prog

let gumbel ?key dt s = gumbel_by ~by:"Nx.Rng.gumbel" host key dt s
let gumbel_at p ?key dt s = gumbel_by ~by:"Nx.Rng.gumbel_at" p key dt s

let categorical_programs = programs ()

let categorical ?key ?(axis = -1) logits =
  let by = "Nx.Rng.categorical" in
  sampler ~by ?key [ Arg ("logits", logits) ] @@ fun () ->
  let s = Prim.shape logits in
  let dt = Prim.dtype logits in
  let a =
    Prim.axis ~by (Array.length s) axis (fun ppf ->
        Format.fprintf ppf "%s %a" (D.name dt) pp_shape s)
  in
  if s.(a) = 0 then
    invalid_argf "%s: axis %d of %s %a has no category" by axis (D.name dt)
      pp_shape s;
  (* Before the key, which may be the next of the stream. *)
  Prim.alive ~by logits;
  let key = resolve ~by (Prim.placement logits) key in
  let (Carrier { c; _ }) = carrier dt in
  let prog =
    lowered categorical_programs dt [| D.Any dt |] (fun ~key ~j ->
        E.(param c 0 dt + gumbel_noise ~key c j))
  in
  let noisy = draw ~by ~params:[| Value.Any logits |] key c s prog in
  let shape = Prim.shape noisy in
  let (largest, at), () =
    Eval.eval ~by
      (Value.Reduce
         {
           layout = Nx_array.Layout.contiguous (Iarray.of_array shape);
           axes = [| Array.length shape - Array.length s + a |];
           prog = P.identity c;
           reductions = Value.[ Arg (Nx_kernel.Max, 0, c) ];
           loads = [| Value.Plain noisy |];
           at = None;
         })
  in
  (* The noise is finite, so a row's largest sum is finite exactly where its
     largest logit is, and is that logit where it is not. *)
  refuse ~by "the largest logit" "(-inf, inf)"
    ~show:(Format.asprintf "%a" (D.pp_value (Prim.dtype largest)))
    largest (finite c);
  at

(* Permutation *)

(* The positions that sort one Threefry block per element: 64-bit words, so
   that collisions, which the stable sort leaves in order, are rare. A sort
   reads its axis whole, so where [p] cuts it the words are drawn and sorted
   whole along it on each device, which then keeps its window. *)
let permutation_programs = programs ()

let permutation_made ~by p key n =
  let prog =
    lowered permutation_programs D.Uint64 [||] (fun ~key ~j -> block ~key j)
  in
  let axis = Array.length (source_batch key) in
  let sorted = Devices.uncut ~axis p in
  let words = draw ~by ~at:sorted key D.Uint64 [| n |] prog in
  let _, positions =
    Eval.eval ~by
      (Value.Sort { axis; descending = false; k = None; x = words })
  in
  if Devices.equal sorted p then positions else Eval.place ~by p positions

(* On a set without kernels the sort would compute there, so a draw from a
   scope's words, which are numbers, is made on the host and placed at [p],
   under every interpretation: its bits are the host draw's. A draw from a
   key, given or the scope's, reads it where it lies. *)
let permutation_by ~by p key n =
  if n < 0 then invalid_argf "%s: n is %d, not at least 0" by n;
  match resolve ~by p key with
  | Words w when Devices.bare p ->
      Eval.place ~by p (permutation_made ~by host (Words w) n)
  | key -> permutation_made ~by p key n

let permutation ?key n = permutation_by ~by:"Nx.Rng.permutation" host key n

let permutation_at p ?key n =
  permutation_by ~by:"Nx.Rng.permutation_at" p key n
