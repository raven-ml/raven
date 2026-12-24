(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Kaun

type dtype = Dtype : (float, 'b) Nx.dtype -> dtype

let each_dtype f =
  List.iter
    (function Dtype dt -> f (Nx.Dtype.name dt) (Dtype dt))
    [ Dtype Nx.float32; Dtype Nx.float64 ]

let values x = Nx.to_array (Nx.cast Nx.float64 x)
let roundoff dt = (Nx.Dtype.float_format dt).epsilon /. 2.

(* The bound the .mli states for an output of a call of [seq] tokens over keys
   of [dk] features, as [(share, tiny)]: [share] of its query's norm times the
   largest norm its head's state has taken, and [tiny] times [(1 + ‖q‖) (1 + m +
   ν)] of [dt]'s least normal number. One token takes [2^10 + 8 dk] roundings of
   [dt]; more take [2^13 (dk + 2^7)] for each block of 64. Each block, or the
   one token, takes [dk + 1] of the least normal numbers. *)
let bound dt ~dk seq =
  let blocks = float_of_int ((seq + 63) / 64) in
  let tiny = blocks *. float_of_int (dk + 1) in
  if seq = 1 then ((1024. +. (8. *. float_of_int dk)) *. roundoff dt, tiny)
  else (blocks *. 8192. *. float_of_int (dk + 128) *. roundoff dt, tiny)

let add_bounds (a, b) (a', b') = (a +. a', b +. b')

(* How a token's query lies: anywhere, across its key, along it, small, zero, or
   along a unit key that the token's write erases. *)
type query = Free | Across | Along | Small | Null | Erasing

(* Tokens of [lanes] sequences for [heads] heads each: [pos] is [lanes; seq],
   [g] and [beta] [lanes; heads; seq], [v] [lanes; heads; seq; dv], [s] [lanes;
   heads; dk; dv], drawn in [-scale, scale], and [q], [k] and [queries] [lanes;
   heads; seq; dk], or [lanes; 1; seq; dk] where the heads of a lane share their
   keys. *)
type case = {
  lanes : int;
  heads : int;
  shared : bool;
  seq : int;
  dk : int;
  dv : int;
  repeated : bool;
  scale : float;
  queries : query array;
  pos : int array;
  g : float array;
  beta : float array;
  q : float array;
  k : float array;
  v : float array;
  s : float array;
}

let key_heads c = if c.shared then 1 else c.heads

let pp_case ppf c =
  let list pp ppf a =
    Format.pp_print_list
      ~pp_sep:(fun ppf () -> Format.fprintf ppf ";@ ")
      pp ppf (Array.to_list a)
  in
  let floats = list (fun ppf x -> Format.fprintf ppf "%h" x) in
  Format.fprintf ppf
    "@[<v>@[%d lanes of %d heads%s,@ %d tokens,@ dk %d, dv %d@]@,\
     @[<hov 2>pos [%a]@]@,\
     @[<hov 2>g [%a]@]@,\
     @[<hov 2>beta [%a]@]@,\
     @[<hov 2>q [%a]@]@,\
     @[<hov 2>k [%a]@]@,\
     @[<hov 2>v [%a]@]@,\
     @[<hov 2>s [%a]@]@]"
    c.lanes c.heads
    (if c.shared then " sharing keys" else "")
    c.seq c.dk c.dv (list Format.pp_print_int) c.pos floats c.g floats c.beta
    floats c.q floats c.k floats c.v floats c.s

(* Generators *)

type kind = Next | Start | Pad

(* A lane's positions: its first real token at [0] or continuing a sequence,
   each later one the next position, a start, or padding, [start] and [pad]
   tokens in a hundred. [idle] lanes in [7 + idle] are padding alone. *)
let lane_positions ~start ~pad ~idle seq =
  let open Gen in
  let kind =
    frequency
      [
        (100 - start - pad, constant Next);
        (start, constant Start);
        (pad, constant Pad);
      ]
  in
  let drawn =
    let+ first = frequency [ (2, constant 0); (1, int_range 1 7) ]
    and+ kinds = array ~size:(constant seq) kind in
    let p = ref (first - 1) in
    Array.map
      (function
        | Pad -> -1
        | Start ->
            p := 0;
            0
        | Next ->
            incr p;
            !p)
      kinds
  in
  frequency [ (7, drawn); (idle, constant (Array.make seq (-1))) ]

let softplus z = Float.log1p (exp z)

(* A head's log-decays, [-a softplus (dt + sigma x)] over its tokens: none, of
   any scale, or the fastest a trained layer holds, where the tokens of a block
   sum past 1e4 while some decay by less than a rounding. *)
let log_decays seq =
  let open Gen in
  let* a, dt, sigma =
    frequency
      [
        (1, constant (0., 0., 0.));
        ( 3,
          triple
            (map exp (float_range (log 5e-3) (log 256.)))
            (float_range (-10.) 6.) (float_range 0. 6.) );
        (2, triple (float_range 100. 256.) (float_range 0. 6.) (constant 6.));
      ]
  in
  let+ x = array ~size:(constant seq) (float_range (-3.) 3.) in
  Array.map (fun x -> -.a *. softplus (dt +. (sigma *. x))) x

let rate =
  Gen.(
    frequency
      [
        (6, float_range 0. 1.);
        (1, constant 0.);
        (1, constant 1.);
        (1, float_range 0. 1e-3);
        (1, float_range 0.999 1.);
      ])

(* The Euclidean norm of the [len] elements of [x] from [from], by their share
   of the largest, whose squares neither overflow nor underflow. *)
let norm ?(from = 0) ?len x =
  let len = Option.value len ~default:(Array.length x - from) in
  let largest = ref 0. in
  for i = from to from + len - 1 do
    largest := Float.max !largest (Float.abs x.(i))
  done;
  if !largest = 0. || Float.is_nan !largest then !largest
  else begin
    let square = ref 0. in
    for i = from to from + len - 1 do
      square := !square +. ((x.(i) /. !largest) ** 2.)
    done;
    !largest *. sqrt !square
  end

let normalised x =
  let n = norm x in
  if n = 0. then x else Array.map (fun v -> v /. n) x

(* A head's keys and queries, [(repeated, tokens)], each token its query's kind,
   its key and its query. A key has norm at most 1, and is drawn afresh or from
   one or two the head repeats. *)
let keys_queries ~dk seq =
  let open Gen in
  let vector = array ~size:(constant dk) (float_range (-1.) 1.) in
  let direction = map normalised vector in
  let* repeat =
    frequency [ (3, constant [||]); (2, array ~size:(int_range 1 2) direction) ]
  in
  let token =
    let* along =
      if repeat = [||] then direction else of_list (Array.to_list repeat)
    in
    let+ kind =
      frequency
        [
          (8, constant Free);
          (4, constant Across);
          (4, constant Along);
          (2, constant Small);
          (1, constant Null);
          (1, constant Erasing);
        ]
    and+ scale =
      frequency [ (8, constant 1.); (1, float_range 0. 1.); (1, constant 0.) ]
    and+ a = float_range 0.5 1.
    and+ free = vector in
    let dot = ref 0. in
    Array.iteri (fun d x -> dot := !dot +. (x *. along.(d))) free;
    let query =
      match kind with
      | Free -> free
      | Across -> Array.mapi (fun d x -> x -. (!dot *. along.(d))) free
      | Along | Erasing -> Array.map (( *. ) a) along
      | Small -> Array.map (( *. ) 1e-3) free
      | Null -> Array.make dk 0.
    in
    let scale = if kind = Erasing then 1. else scale in
    (kind, Array.map (( *. ) scale) along, query)
  in
  let+ tokens = array ~size:(constant seq) token in
  (repeat <> [||], tokens)

let flat rows = Array.concat (Array.to_list rows)

(* The leading axes and the features: [lanes], [heads], [shared], [dk], [dv]. *)
let any_dims =
  let open Gen in
  let+ lanes = int_range 1 2
  and+ heads = int_range 1 2
  and+ shared = bool
  and+ dk = int_range 1 3
  and+ dv = int_range 1 3 in
  (lanes, heads, shared, dk, dv)

(* A state of [n] entries in [-1, 1], each drawn. *)
let drawn n = Gen.(array ~size:(constant n) (float_range (-1.) 1.))

(* The same from one drawn seed. Drawn entry by entry, the 131,072 entries of
   two heads of 256 by 256 features allocate twenty times what the rest of a
   case does. *)
let seeded n =
  Gen.map
    (fun seed ->
      let r = Random.State.make [| seed |] in
      Array.init n (fun _ -> Random.State.float r 2. -. 1.))
    Gen.int

let calls ?(start = 2) ?(pad = 10) ?(idle = 1) ?(dims = any_dims)
    ?(state = drawn) seqs =
  let open Gen in
  with_pp pp_case
  @@ let* seq = of_list seqs in
     let* lanes, heads, shared, dk, dv = dims in
     let key_heads = if shared then 1 else heads in
     let* pos =
       array ~size:(constant lanes) (lane_positions ~start ~pad ~idle seq)
     in
     let* g = array ~size:(constant (lanes * heads)) (log_decays seq) in
     let* beta = array ~size:(constant (lanes * heads * seq)) rate in
     let* keys =
       array ~size:(constant (lanes * key_heads)) (keys_queries ~dk seq)
     in
     let* v =
       array ~size:(constant (lanes * heads * seq * dv)) (float_range (-2.) 2.)
     in
     let* scale = of_list [ 0.; 1e-3; 1.; 1e3 ] in
     let+ s = state (lanes * heads * dk * dv) in
     let tokens = flat (Array.map snd keys) in
     let queries = Array.map (fun (kind, _, _) -> kind) tokens in
     (* An erasing token writes the whole of a zero value at its unit key, in
        each head its key serves. *)
     let erases i =
       let head = i / seq and t = i mod seq in
       let key = if shared then head / heads else head in
       queries.((key * seq) + t) = Erasing
     in
     {
       lanes;
       heads;
       shared;
       seq;
       dk;
       dv;
       repeated = Array.exists fst keys;
       scale;
       queries;
       pos = flat pos;
       g = flat g;
       beta = Array.mapi (fun i b -> if erases i then 1. else b) beta;
       q = flat (Array.map (fun (_, _, q) -> q) tokens);
       k = flat (Array.map (fun (_, k, _) -> k) tokens);
       v = Array.mapi (fun i v -> if erases (i / dv) then 0. else v) v;
       s = Array.map (( *. ) scale) s;
     }

let lane_pos c lane = Array.sub c.pos (lane * c.seq) c.seq
let real c lane t = c.pos.((lane * c.seq) + t) >= 0
let idle c lane = Array.for_all (fun p -> p < 0) (lane_pos c lane)
let lanes c = List.init c.lanes Fun.id

(* Whether a real token of [c] has a query of [kind] that [at] accepts by its
   position. *)
let queries ?(at = fun _ -> true) c kind =
  let kh = key_heads c in
  let found = ref false in
  Array.iteri
    (fun i k ->
      let lane = i / (kh * c.seq) and t = i mod c.seq in
      let p = c.pos.((lane * c.seq) + t) in
      if k = kind && p >= 0 && at p then found := true)
    c.queries;
  !found

(* The first token of [lane] at position [0], [seq] without one. *)
let first_start c lane =
  let rec find t =
    if t = c.seq || c.pos.((lane * c.seq) + t) = 0 then t else find (t + 1)
  in
  find 0

(* Whether [lane]'s first real token starts a sequence, so that the lane reads
   nothing of its state. *)
let fresh c lane =
  let rec find t =
    t < c.seq
    && match c.pos.((lane * c.seq) + t) with -1 -> find (t + 1) | p -> p = 0
  in
  find 0

(* [x] with NaN at the padded tokens of an array of [per] values a token and
   [heads] heads a lane. *)
let poisoned c ~heads ~per x =
  Array.mapi
    (fun i v ->
      let t = i / per mod c.seq and lane = i / (per * c.seq * heads) in
      if real c lane t then v else Float.nan)
    x

(* [s] with NaN in the lanes that read none of it. *)
let unread c s =
  let per = c.heads * c.dk * c.dv in
  Array.mapi (fun i v -> if fresh c (i / per) then Float.nan else v) s

(* A case whose padded tokens and unread states hold NaN: no result at a real
   token depends on them. *)
let poison c =
  let kh = key_heads c in
  {
    c with
    g = poisoned c ~heads:c.heads ~per:1 c.g;
    beta = poisoned c ~heads:c.heads ~per:1 c.beta;
    q = poisoned c ~heads:kh ~per:c.dk c.q;
    k = poisoned c ~heads:kh ~per:c.dk c.k;
    v = poisoned c ~heads:c.heads ~per:c.dv c.v;
    s = unread c c.s;
  }

(* The tokens [from] to [until - 1] of [a], [rows] rows of [seq] tokens of [per]
   values. *)
let cut ~seq ~rows ~per ~from ~until a =
  let row r = Array.sub a (((r * seq) + from) * per) ((until - from) * per) in
  flat (Array.init rows row)

(* The tokens [from] to [until - 1] of [c]. *)
let piece c ~from ~until =
  let cut ~rows ~per a = cut ~seq:c.seq ~rows ~per ~from ~until a in
  let keys = c.lanes * key_heads c and heads = c.lanes * c.heads in
  {
    c with
    seq = until - from;
    queries = cut ~rows:keys ~per:1 c.queries;
    pos = cut ~rows:c.lanes ~per:1 c.pos;
    g = cut ~rows:heads ~per:1 c.g;
    beta = cut ~rows:heads ~per:1 c.beta;
    q = cut ~rows:keys ~per:c.dk c.q;
    k = cut ~rows:keys ~per:c.dk c.k;
    v = cut ~rows:heads ~per:c.dv c.v;
  }

(* The arguments of [Delta_rule.apply] *)

type 'b tensors = {
  tpos : Nx.host Nx.int64_t;
  tg : (float, 'b, Nx.host) Nx.t;
  tbeta : (float, 'b, Nx.host) Nx.t;
  tq : (float, 'b, Nx.host) Nx.t;
  tk : (float, 'b, Nx.host) Nx.t;
  tv : (float, 'b, Nx.host) Nx.t;
  ts : (float, 'b, Nx.host) Nx.t;
}

(* Positions have a unit axis for the heads. *)
let tensors dt c =
  let kh = key_heads c in
  {
    tpos =
      Nx.create Nx.int64 [| c.lanes; 1; c.seq |] (Array.map Int64.of_int c.pos);
    tg = Nx.create dt [| c.lanes; c.heads; c.seq |] c.g;
    tbeta = Nx.create dt [| c.lanes; c.heads; c.seq |] c.beta;
    tq = Nx.create dt [| c.lanes; kh; c.seq; c.dk |] c.q;
    tk = Nx.create dt [| c.lanes; kh; c.seq; c.dk |] c.k;
    tv = Nx.create dt [| c.lanes; c.heads; c.seq; c.dv |] c.v;
    ts = Nx.create dt [| c.lanes; c.heads; c.dk; c.dv |] c.s;
  }

(* The case as [x] stores it: its values rounded to [x]'s dtype. *)
let stored c x =
  {
    c with
    g = values x.tg;
    beta = values x.tbeta;
    q = values x.tq;
    k = values x.tk;
    v = values x.tv;
    s = values x.ts;
  }

(* The tokens [from] to [until - 1] over the state [s]. *)
let apply ?(from = 0) ?until x s =
  let until = Option.value until ~default:(Nx.dim 2 x.tpos) in
  let cut t = Nx.slice [ A; A; R (from, until) ] t in
  Delta_rule.apply ~pos:(cut x.tpos) ~g:(cut x.tg) ~beta:(cut x.tbeta)
    (cut x.tq) (cut x.tk) (cut x.tv) s

(* The recurrence the .mli states, token by token in float64, as [(o, m)]: the
   outputs, [lanes; heads; seq; dv], zero at padding, and at each token the
   largest Frobenius norm its head's state has taken, from the state given or
   the sequence's last start through that token, [lanes; heads; seq]. *)
let recurrence c =
  let o = Array.make (c.lanes * c.heads * c.seq * c.dv) 0. in
  let m = Array.make (c.lanes * c.heads * c.seq) 0. in
  let s = Array.copy c.s and u = Array.make c.dv 0. in
  let kh = key_heads c and size = c.dk * c.dv in
  for head = 0 to (c.lanes * c.heads) - 1 do
    let lane = head / c.heads in
    let key = (lane * kh) + if c.shared then 0 else head mod c.heads in
    let s0 = head * size in
    let largest = ref (norm ~from:s0 ~len:size s) in
    for t = 0 to c.seq - 1 do
      let i = (head * c.seq) + t and p = c.pos.((lane * c.seq) + t) in
      if p = 0 then begin
        Array.fill s s0 size 0.;
        largest := 0.
      end;
      if p >= 0 then begin
        let kt = ((key * c.seq) + t) * c.dk in
        let decay = exp c.g.(i) in
        for e = 0 to c.dv - 1 do
          let read = ref 0. in
          for d = 0 to c.dk - 1 do
            read := !read +. (s.(s0 + (d * c.dv) + e) *. c.k.(kt + d))
          done;
          u.(e) <- c.beta.(i) *. (c.v.((i * c.dv) + e) -. (decay *. !read))
        done;
        for d = 0 to c.dk - 1 do
          for e = 0 to c.dv - 1 do
            let j = s0 + (d * c.dv) + e in
            s.(j) <- (decay *. s.(j)) +. (c.k.(kt + d) *. u.(e));
            o.((i * c.dv) + e) <- o.((i * c.dv) + e) +. (s.(j) *. c.q.(kt + d))
          done
        done;
        largest := Float.max !largest (norm ~from:s0 ~len:size s)
      end;
      m.(i) <- !largest
    done
  done;
  (o, m)

(* The largest magnitude of a value of [head]'s real tokens in [c]. *)
let largest_value c head =
  let lane = head / c.heads and largest = ref 0. in
  for t = 0 to c.seq - 1 do
    if real c lane t then
      for e = 0 to c.dv - 1 do
        largest :=
          Float.max !largest (Float.abs c.v.((((head * c.seq) + t) * c.dv) + e))
      done
  done;
  !largest

(* Each output [o] of a real token is within the bound [(share, tiny)] of
   [exact]: that share of its query's norm times [m], and that many times [(1 +
   ‖q‖) (1 + m + ν)] of [dt]'s least normal number, [ν] taken over [whole]'s
   tokens (default [c]'s). One assertion a head, at the row nearest its
   bound. *)
let within ?whole ~msg dt c (share, tiny) (exact, m) o =
  let least = tiny *. (Nx.Dtype.float_format dt).min_normal in
  let kh = key_heads c in
  for head = 0 to (c.lanes * c.heads) - 1 do
    let lane = head / c.heads in
    let key = (lane * kh) + if c.shared then 0 else head mod c.heads in
    let values = largest_value (Option.value whole ~default:c) head in
    let nearest = ref None in
    for t = 0 to c.seq - 1 do
      if real c lane t then begin
        let row = (head * c.seq) + t in
        let error = ref 0. in
        for e = row * c.dv to ((row + 1) * c.dv) - 1 do
          let d = Float.abs (o.(e) -. exact.(e)) in
          error := Float.max !error (if Float.is_nan d then infinity else d)
        done;
        let query = norm ~from:(((key * c.seq) + t) * c.dk) ~len:c.dk c.q in
        let underflow = (1. +. query) *. (1. +. m.(row) +. values) in
        let allowed = (share *. query *. m.(row)) +. (least *. underflow) in
        match !nearest with
        | Some (_, error', allowed')
          when error' /. allowed' >= !error /. allowed ->
            ()
        | _ -> nearest := Some (t, !error, allowed)
      end
    done;
    Option.iter
      (fun (t, error, allowed) ->
        at_most
          ~msg:
            (Printf.sprintf "%s, lane %d, head %d, token %d" msg lane
               (head mod c.heads) t)
          float_exact ~than:allowed error)
      !nearest
  done

(* [c]'s tokens applied a piece a call, each piece ending before a column of
   [cuts]: each call's outputs are within its bound of the recurrence from the
   state the call was given, and the errors of the calls add, so that they are
   within the sum of the calls' bounds of the recurrence from [c]'s state. *)
let follows ?(cuts = []) c =
  let c = poison c in
  each_dtype (fun name (Dtype dt) ->
      let x = tensors dt c in
      let c = stored c x in
      let o, m = recurrence c in
      let rows = c.lanes * c.heads in
      ignore
        (List.fold_left
           (fun (calls, from, s, sum) until ->
             let out, s' = apply ~from ~until x s in
             let out = values out in
             let part = { (piece c ~from ~until) with s = values s } in
             let own = bound dt ~dk:c.dk part.seq in
             let sum = add_bounds sum own in
             within
               ~msg:
                 (Printf.sprintf "%s, from the state call %d was given" name
                    calls)
               dt part own (recurrence part) out;
             if calls > 1 then
               within ~whole:c
                 ~msg:
                   (Printf.sprintf "%s, call %d from the first state" name calls)
                 dt part sum
                 ( cut ~seq:c.seq ~rows ~per:c.dv ~from ~until o,
                   cut ~seq:c.seq ~rows ~per:1 ~from ~until m )
                 out;
             (calls + 1, until, s', sum))
           (1, 0, x.ts, (0., 0.))
           (cuts @ [ c.seq ])))

(* The least sum of a head's log-decays over 64 consecutive tokens. *)
let block_decay c =
  let least = ref 0. in
  for head = 0 to (c.lanes * c.heads) - 1 do
    for from = 0 to Int.max 0 (c.seq - 64) do
      let sum = ref 0. in
      for t = from to Int.min c.seq (from + 64) - 1 do
        sum := !sum +. c.g.((head * c.seq) + t)
      done;
      least := Float.min !least !sum
    done
  done;
  !least

let lengths = [ 1; 2; 63; 64; 65; 150 ]

let covers c =
  cover "one key feature" (c.dk = 1);
  cover "one value feature" (c.dv = 1);
  cover "a key head serving two value heads" (c.shared && c.heads = 2);
  cover "no decay" (Array.exists (fun g -> g = 0.) c.g);
  cover "64 tokens' log-decays summing past 1e4" (block_decay c < -1e4);
  cover "repeated keys" c.repeated;
  cover "beta within 1e-3 of 0" (Array.exists (fun b -> b < 1e-3) c.beta);
  cover "beta within 1e-3 of 1" (Array.exists (fun b -> b > 0.999) c.beta);
  cover "a query across its key" (c.dk > 1 && queries c Across);
  cover "a query along its key" (queries c Along);
  cover "a query of norm near 1e-3" (queries c Small);
  cover "a zero query" (queries c Null);
  cover "an erasing write over a state" (queries ~at:(fun p -> p > 0) c Erasing);
  cover "a state of zeros" (c.scale = 0.);
  List.iter
    (fun scale ->
      cover (Printf.sprintf "a state within %g" scale) (c.scale = scale))
    [ 1e-3; 1.; 1e3 ]

let follows_recurrence =
  prop
    "each output is within the bound of its query's norm times the state's \
     largest norm of the recurrence in float64, from 1 token to 150"
    (calls lengths) (fun c ->
      covers c;
      follows c)

(* A case and the columns its calls end before: a few, or every one. *)
let split_cases =
  let open Gen in
  with_pp (fun ppf (c, cuts) ->
      Format.fprintf ppf "@[<v>cut before [%s]@,%a@]"
        (String.concat "; " (List.map string_of_int cuts))
        pp_case c)
  @@ let* c = calls lengths in
     let column = int_range 1 (Int.max 1 (c.seq - 1)) in
     let+ cuts =
       frequency
         [
           (3, list ~size:(int_range 1 4) column);
           (1, constant (List.init (c.seq - 1) (fun i -> i + 1)));
         ]
     in
     (c, List.filter (fun t -> t < c.seq) (List.sort_uniq Int.compare cuts))

let splits =
  prop
    "tokens split at any columns across calls are within the bound of the \
     recurrence from each call's state, and their errors add"
    split_cases (fun (c, cuts) ->
      cover "tokens split across calls" (cuts <> []);
      cover "one token a call" (c.seq > 2 && List.length cuts = c.seq - 1);
      cover "a split inside the last 64 tokens"
        (List.exists (fun t -> c.seq > 64 && t > c.seq - 64) cuts);
      follows ~cuts c)

(* One head of [seq] tokens that continue a sequence over the state [s], each
   token [(g, beta, q, k, v)]. *)
let one_head ~dk ~dv ~s tokens =
  let seq = Array.length tokens in
  let field f = flat (Array.map f tokens) in
  {
    lanes = 1;
    heads = 1;
    shared = false;
    seq;
    dk;
    dv;
    repeated = true;
    scale = norm s;
    queries = Array.make seq Free;
    pos = Array.init seq (fun t -> t + 1);
    g = field (fun (g, _, _, _, _) -> [| g |]);
    beta = field (fun (_, beta, _, _, _) -> [| beta |]);
    q = field (fun (_, _, q, _, _) -> q);
    k = field (fun (_, _, _, k, _) -> k);
    v = field (fun (_, _, _, _, v) -> v);
    s;
  }

(* A write of share 1 of a zero value at a unit key erases what the state held
   there. Read along that key, the output is what rounding left of it: the error
   follows the state the token read, and the outputs say nothing of it. The
   tokens before it change nothing. *)
let erasing_write =
  cases "a write that erases what the state held at its key is within the bound"
    ~id:(Printf.sprintf "the last of %d tokens") [ 1; 2; 65 ] (fun seq ->
      let zeros = Array.make 3 0. in
      let key = [| 0.707106781; 0.; 0.707106781 |] in
      let erase = (-0.693147181, 1., Array.map (( *. ) 0.5) key, key, zeros) in
      let s = Array.init 9 (fun i -> if i = 0 then 1. else 0.) in
      follows
        (one_head ~dk:3 ~dv:3 ~s
           (Array.init seq (fun t ->
                if t = seq - 1 then erase else (0., 0., zeros, zeros, zeros)))))

(* No decay, one key and a small share: nothing erases, so each token's rounding
   stays in the state and the roundings lean one way. 4,096 tokens over a state
   of [s] everywhere. *)
let aligned ~s ~beta =
  let key = [| 0.6; 0.; 0.8 |] in
  one_head ~dk:3 ~dv:2 ~s:(Array.make 6 s)
    (Array.make 4096 (0., beta, key, key, [| 2.; -2. |]))

let aligned_errors =
  let tokens = 4096 in
  let whole = List.map (fun (s, beta) -> (s, beta, tokens)) in
  cases "4,096 tokens whose errors align are within the bound"
    ~id:(fun (s, beta, call) ->
      Printf.sprintf "a state of %g, beta %g, calls of %d" s beta call)
    (whole [ (0., 1e-8); (1e-3, 1e-8); (1., 1e-8); (1e3, 1e-8); (1., 1e-3) ]
    @ List.map (fun call -> (1., 1e-8, call)) [ 512; 65; 64; 63; 1 ])
    (fun (s, beta, call) ->
      let cuts = List.init ((tokens - 1) / call) (fun i -> (i + 1) * call) in
      follows ~cuts (aligned ~s ~beta))

(* The same over a key of 256 features, in one call: the blocks' sums run over
   the features too. *)
let aligned_wide =
  lazy
    (let wide = 256 in
     let key =
       normalised
         (Array.init wide (fun d -> 1. +. sin (float_of_int ((3 * d) + 1))))
     in
     one_head ~dk:wide ~dv:2
       ~s:(Array.make (wide * 2) 1.)
       (Array.make 4096 (0., 1e-8, key, key, [| 2.; -2. |])))

(* Every token writes all of its value at one key, the values alternating in
   sign, and reads along the key's normal, so that each output is what the state
   holds across the key, which no write changes. A block's write sums 64
   corrections of twice the state's norm that cancel, and part of their rounding
   lies across the key, where later writes never erase it. Each block's values
   are chosen, among drawn ones, for the rounding that adds most to the earlier
   blocks', so that the call's error grows with its blocks. *)
let overwriting =
  lazy
    (let blocks = 64 and drawn = 50 and size = 64 and dt = Nx.float32 in
     (* A key of norm just under 1 once rounded, and its exact normal. *)
     let key = values (Nx.create dt [| 2 |] [| 0.6; 0.8 |]) in
     let key =
       values (Nx.create dt [| 2 |] (Array.map (( *. ) 0.999999) key))
     in
     let normal = [| -.key.(1); key.(0) |] in
     let tokens v = Array.map (fun v -> (0., 1., normal, key, [| v |])) v in
     let block b d =
       values
         (Nx.create dt [| size |]
            (Array.init size (fun t ->
                 let phase = float_of_int (t + (size * (d + (drawn * b)))) in
                 (if t mod 2 = 0 then 1. else -1.) *. (1. +. (0.3 *. sin phase)))))
     in
     let after v s =
       snd (apply (tensors dt (one_head ~dk:2 ~dv:1 ~s:key (tokens v))) s)
     in
     let across s =
       let s = values s in
       (normal.(0) *. s.(0)) +. (normal.(1) *. s.(1))
     in
     let rec choose b s chosen =
       if b = blocks then Array.concat (List.rev chosen)
       else
         let best =
           List.fold_left
             (fun ((most, _, _) as best) d ->
               let v = block b d in
               let s' = after v s in
               let held = across s' in
               if held > most then (held, v, s') else best)
             (neg_infinity, [||], s) (List.init drawn Fun.id)
         in
         let _, v, s' = best in
         choose (b + 1) s' (v :: chosen)
     in
     let v = choose 0 (Nx.create dt [| 1; 1; 2; 1 |] key) [] in
     one_head ~dk:2 ~dv:1 ~s:key (tokens v))

(* 64 tokens of 8 key features whose log-decays sum past 1e4, some decaying by
   less than a rounding: each pair of tokens' decay comes from its own sum. *)
let decaying =
  let dk = 8 and dv = 4 in
  let wave i = sin (1.7 *. float_of_int i) in
  let direction from =
    Array.map (( *. ) 0.999)
      (normalised (Array.init dk (fun d -> wave (from + d))))
  in
  one_head ~dk ~dv
    ~s:(Array.init (dk * dv) (fun i -> wave (i + 500)))
    (Array.init 64 (fun t ->
         ( -200. *. softplus (18. *. wave (t + 1000)),
           0.5 +. (0.4 *. wave (t + 2000)),
           direction ((t * dk) + 3000),
           direction (t * dk),
           Array.init dv (fun e -> 2. *. wave ((t * dv) + e + 4000)) )))

(* The largest error of [c]'s outputs in one float32 call that [run] makes of
   its arguments, in roundings times their query's norm and the largest norm
   their head's state has taken. *)
let roundings run c =
  let dt = Nx.float32 in
  let x = tensors dt c in
  let c = stored c x in
  let exact, m = recurrence c in
  let o = values (run x) in
  let kh = key_heads c and worst = ref 0. in
  for head = 0 to (c.lanes * c.heads) - 1 do
    let lane = head / c.heads in
    let key = (lane * kh) + if c.shared then 0 else head mod c.heads in
    for t = 0 to c.seq - 1 do
      let row = (head * c.seq) + t in
      let query = norm ~from:(((key * c.seq) + t) * c.dk) ~len:c.dk c.q in
      let unit = roundoff dt *. query *. m.(row) in
      if real c lane t && unit > 0. then
        for e = row * c.dv to ((row + 1) * c.dv) - 1 do
          worst := Float.max !worst (Float.abs (o.(e) -. exact.(e)) /. unit)
        done
    done
  done;
  !worst

let overwrites_across () = follows (Lazy.force overwriting)

(* One token over 128 and 256 key and value features, models' widths, where the
   cases above hold at most 3: an output sums products over the key features,
   and its roundings grow with their number. The token continues its sequence,
   so that it reads the state. *)
let widths = [ 128; 256 ]

let wide_token =
  let continues c =
    { c with pos = Array.map (fun p -> if p = 0 then 1 else p) c.pos }
  in
  let dims =
    let open Gen in
    let+ w = of_list widths and+ shared = bool in
    (1, 2, shared, w, w)
  in
  prop
    "a token of 128 or 256 key and value features is within the bound of the \
     recurrence"
    Gen.(with_pp pp_case (map continues (calls ~dims ~state:seeded [ 1 ])))
    (fun c ->
      List.iter
        (fun w ->
          cover (Printf.sprintf "%d features" w) (c.dk = w && real c 0 0))
        widths;
      cover "a query along its key" (queries ~at:(fun p -> p > 0) c Along);
      cover "a state within 1e3" (c.scale = 1e3 && real c 0 0);
      follows c)

(* The write cancels most of the state along a key that meets every feature, and
   the query reads along that key. *)
let wide_erasing_write =
  cases
    "a write that erases what the state held at a key of every feature is \
     within the bound" ~id:(Printf.sprintf "%d features") widths (fun wide ->
      let key = Array.make wide (1. /. sqrt (float_of_int wide)) in
      let s = Array.init (wide * wide) (fun i -> sin (float_of_int (i + 1))) in
      let erase =
        (-0.693147181, 1., Array.map (( *. ) 0.5) key, key, Array.make wide 0.)
      in
      follows (one_head ~dk:wide ~dv:wide ~s [| erase |]))

(* Positions *)

(* Half the tokens of a long call start a sequence or are padding. *)
let dense = calls ~start:25 ~pad:25 [ 1; 2; 64; 150 ]

(* Whether each run of 22 tokens, the fewest a block of a call of 150 tokens
   holds, has a token [p] accepts in every lane. *)
let in_every_block c p =
  c.seq = 150
  && List.for_all
       (fun lane ->
         let pos = lane_pos c lane in
         List.for_all
           (fun from -> Array.exists p (Array.sub pos from 22))
           (List.init (c.seq - 21) Fun.id))
       (lanes c)

(* The rows of [o], [lanes; heads; seq; dv], that [keep lane t] selects. *)
let rows c keep o =
  let o = values o and kept = ref [] in
  Array.iteri
    (fun i v ->
      let t = i / c.dv mod c.seq and lane = i / (c.dv * c.seq * c.heads) in
      if keep lane t then kept := v :: !kept)
    o;
  Array.of_list (List.rev !kept)

let lanes_of c keep s =
  let per = c.heads * c.dk * c.dv in
  let s = values s in
  flat
    (Array.init c.lanes (fun lane ->
         if keep lane then Array.sub s (lane * per) per else [||]))

let padding_holds_anything =
  prop
    "tokens at -1 holding NaN change neither s' nor the other tokens' rows, \
     bit for bit"
    dense (fun c ->
      cover "padding in every block of a long call"
        (in_every_block c (fun p -> p = -1));
      let nan = { (poison c) with s = c.s } in
      each_dtype (fun msg (Dtype dt) ->
          let x = tensors dt c in
          let o, s = apply x x.ts in
          let o', s' = apply (tensors dt nan) x.ts in
          equal ~msg (array float_exact)
            (rows c (real c) o)
            (rows c (real c) o');
          equal ~msg (array float_exact) (values s) (values s')))

(* A lane of padding alone *)

let idle_state =
  cases
    "tokens of padding alone keep a state of infinity, NaN and -0., bit for bit"
    ~id:(Printf.sprintf "%d tokens") [ 1; 2; 65 ] (fun seq ->
      let held = [| infinity; 1.; nan; -0. |] in
      each_dtype (fun msg (Dtype dt) ->
          let zeros shape = Nx.zeros dt shape in
          let _, s =
            Delta_rule.apply
              ~pos:(Nx.full Nx.int64 [| 1; seq |] (-1L))
              ~g:(zeros [| 1; seq |])
              ~beta:(zeros [| 1; seq |])
              (zeros [| 1; seq; 2 |])
              (zeros [| 1; seq; 2 |])
              (zeros [| 1; seq; 2 |])
              (Nx.create dt [| 1; 2; 2 |] held)
          in
          equal ~msg (array float_exact) held (values s)))

(* Half the lanes are padding alone, and their states hold what arithmetic would
   change. *)
let idle_cases =
  let open Gen in
  let held = of_list [ infinity; neg_infinity; nan; -0.; 0.; 1.5 ] in
  with_pp pp_case
  @@ let* c = calls ~start:25 ~pad:25 ~idle:7 [ 1; 2; 65 ] in
     let+ held = array ~size:(constant (Array.length c.s)) held in
     let per = c.heads * c.dk * c.dv in
     let s = Array.mapi (fun i v -> if idle c (i / per) then held.(i) else v) in
     { c with s = s c.s }

let idle_lanes =
  prop
    "a lane of padding holding NaN keeps a state of infinities, NaN and -0., \
     bit for bit"
    idle_cases (fun c ->
      let idle = idle c in
      cover "a lane of padding beside a lane of tokens"
        (c.lanes = 2 && idle 0 <> idle 1);
      List.iter
        (fun seq ->
          cover
            (Printf.sprintf "a lane of padding alone, of %d tokens" seq)
            (c.seq = seq && List.exists idle (lanes c)))
        [ 1; 2; 65 ];
      each_dtype (fun msg (Dtype dt) ->
          let x = tensors dt { (poison c) with s = c.s } in
          let _, s = apply x x.ts in
          equal ~msg (array float_exact) (lanes_of c idle x.ts)
            (lanes_of c idle s)))

let start_reads_nothing =
  prop
    "a token at 0 and the tokens after it give over a state of NaN what they \
     give over zeros, bit for bit"
    dense (fun c ->
      cover "a start in every block of a long call"
        (in_every_block c (fun p -> p = 0));
      cover "tokens that read the state before a start"
        (List.exists
           (fun lane -> (not (fresh c lane)) && first_start c lane < c.seq)
           (lanes c));
      let started lane = first_start c lane < c.seq in
      let after lane t = t >= first_start c lane && real c lane t in
      each_dtype (fun msg (Dtype dt) ->
          let x = tensors dt c in
          let o, s = apply x (Nx.zeros_like x.ts) in
          let o', s' = apply x (Nx.full_like x.ts Float.nan) in
          equal ~msg (array float_exact) (rows c after o) (rows c after o');
          equal ~msg (array float_exact) (lanes_of c started s)
            (lanes_of c started s')))

(* A head alone *)

(* [c]'s first head beside [d]'s other heads, whose values hold NaN, infinities
   and [-0.] at every second element. The first head reads its lane's positions,
   and its keys and queries where its lane's heads share them, so those stay
   [c]'s. *)
let beside c d =
  let spoil i x =
    match i mod 8 with
    | 0 -> Float.nan
    | 2 -> Float.infinity
    | 4 -> Float.neg_infinity
    | 6 -> -0.
    | _ -> x
  in
  (* [a] of [per] values a head: the first head's from [a], the others' from
     [b], spoiled. *)
  let mix per a b =
    Array.mapi (fun i x -> if i < per then x else spoil i b.(i)) a
  in
  {
    c with
    pos = Array.mapi (fun i p -> if i < c.seq then p else d.pos.(i)) c.pos;
    g = mix c.seq c.g d.g;
    beta = mix c.seq c.beta d.beta;
    q = mix (c.seq * c.dk) c.q d.q;
    k = mix (c.seq * c.dk) c.k d.k;
    v = mix (c.seq * c.dv) c.v d.v;
    s = mix (c.dk * c.dv) c.s d.s;
  }

(* Two calls of one shape, of two or three lanes. *)
let lane_pairs ?dims seqs =
  let open Gen in
  let any =
    let+ lanes = int_range 2 3
    and+ heads = int_range 1 2
    and+ shared = bool
    and+ dk = int_range 1 3
    and+ dv = int_range 1 3 in
    (lanes, heads, shared, dk, dv)
  in
  with_pp (fun ppf (c, _) -> pp_case ppf c)
  @@ let* dims = Option.value dims ~default:any in
     let* seq = of_list seqs in
     let calls = calls ~start:25 ~pad:25 ~dims:(constant dims) [ seq ] in
     pair calls calls

(* The first head's outputs at its tokens, and its state. *)
let first_head c (o, s) =
  let o = values o in
  let at i = i / c.dv mod c.seq in
  let kept =
    List.filter_map
      (fun i -> if real c 0 (at i) then Some o.(i) else None)
      (List.init (c.seq * c.dv) Fun.id)
  in
  (Array.of_list kept, Array.sub (values s) 0 (c.dk * c.dv))

let head_alone =
  prop
    "a head's outputs and state are the same bits whatever the other heads hold"
    (lane_pairs [ 1; 2; 65; 150 ])
    (fun (c, d) ->
      cover "a call of several blocks" (c.seq = 150);
      cover "two heads in a lane, sharing their keys" (c.heads = 2 && c.shared);
      cover "two heads in a lane, each with its keys"
        (c.heads = 2 && not c.shared);
      each_dtype (fun msg (Dtype dt) ->
          let x = tensors dt c and y = tensors dt (beside c d) in
          equal ~msg
            (pair (array float_exact) (array float_exact))
            (first_head c (apply x x.ts))
            (first_head c (apply y y.ts))))

(* Under Rune *)

(* One shape a program: a step, and a call of two blocks. Positions, padding and
   starts are data. *)
let compiled_cases seq = calls ~dims:(Gen.constant (2, 2, true, 2, 3)) [ seq ]

let compiled =
  Rune.jit
    Nx.Ptree.(
      tensor @-> tensor @-> tensor @-> tensor @-> tensor @-> tensor @-> tensor
      @-> returns (pair tensor tensor))
    (fun pos g beta q k v s -> Delta_rule.apply ~pos ~g ~beta q k v s)

let under_jit seq =
  prop
    (Printf.sprintf
       "%d tokens under Rune.jit are within the bound of the recurrence" seq)
    (compiled_cases seq) (fun c ->
      Compiled.here ();
      let c = poison c in
      let x = tensors Nx.float32 c in
      let o, _ = compiled x.tpos x.tg x.tbeta x.tq x.tk x.tv x.ts in
      within ~msg:"compiled" Nx.float32 c
        (bound Nx.float32 ~dk:c.dk c.seq)
        (recurrence (stored c x))
        (values o))

let head_alone_jit =
  prop
    "under Rune.jit, a head's outputs and state are the same bits whatever the \
     other heads hold"
    (lane_pairs ~dims:(Gen.constant (2, 2, true, 2, 3)) [ 65 ])
    (fun (c, d) ->
      Compiled.here ();
      let run c =
        let x = tensors Nx.float32 c in
        first_head c (compiled x.tpos x.tg x.tbeta x.tq x.tk x.tv x.ts)
      in
      equal
        (pair (array float_exact) (array float_exact))
        (run c)
        (run (beside c d)))

(* The bounds the .mli states are worst cases, far above what these float32
   calls make, eager and compiled. Their errors, rounded up to a power of two,
   are kept as a baseline, so that a change that makes them less accurate shows.

   The overwrites' values are chosen for the order that eager adds a block's
   corrections in, 16 lanes, each with a running sum. A compiled call adds them
   in the order its processor's registers give. On x86-64 with a multiply-add it
   is eager's, at 2^12. Elsewhere each sum of 4 neighbours, which cancel, joins
   one running sum, and the values are not chosen for that, at 2^4. So the
   compiled call has eager's power as its limit, and no line. *)
let baselines () =
  Compiled.here ();
  let fixed =
    [
      ("4,096 aligned tokens of 3 features", aligned ~s:1. ~beta:1e-8);
      ("4,096 aligned tokens of 256 features", Lazy.force aligned_wide);
      ("64 tokens decaying past 1e4", decaying);
    ]
  in
  let eager x = fst (apply x x.ts) in
  let jit x = fst (compiled x.tpos x.tg x.tbeta x.tq x.tk x.tv x.ts) in
  let line name how run c =
    let r = roundings run c in
    let at_most =
      if r = 0. then "0"
      else Printf.sprintf "2^%d" (int_of_float (Float.ceil (Float.log2 r)))
    in
    Printf.sprintf "%s, %s: at most %s" name how at_most
  in
  let overwrites = "4,096 overwrites across their key" in
  let lines =
    List.concat_map
      (fun (name, c) ->
        [ line name "eager" eager c; line name "compiled" jit c ])
      fixed
    @ [ line overwrites "eager" eager (Lazy.force overwriting) ]
  in
  at_most
    ~msg:(overwrites ^ ", compiled")
    float_exact ~than:(2. ** 13.)
    (roundings jit (Lazy.force overwriting));
  expect (String.concat "\n" lines)
  @@ __POS_OF__
       {|
    4,096 aligned tokens of 3 features, eager: at most 2^5
    4,096 aligned tokens of 3 features, compiled: at most 2^5
    4,096 aligned tokens of 256 features, eager: at most 2^1
    4,096 aligned tokens of 256 features, compiled: at most 2^3
    64 tokens decaying past 1e4, eager: at most 2^0
    64 tokens decaying past 1e4, compiled: at most 2^-1
    4,096 overwrites across their key, eager: at most 2^13
    |}

let mapped =
  Rune.vmap
    Nx.Ptree.(
      tensor @-> tensor @-> tensor @-> tensor @-> tensor @-> tensor @-> tensor
      @-> returns (pair tensor tensor))
    (fun pos g beta q k v s -> Delta_rule.apply ~pos ~g ~beta q k v s)

let under_vmap =
  prop "Rune.vmap over the lanes is within the bound of each lane's recurrence"
    (calls [ 1; 2; 65 ])
    (fun c ->
      cover "two lanes" (c.lanes = 2);
      let c = poison c in
      let x = tensors Nx.float32 c in
      let o, _ = mapped x.tpos x.tg x.tbeta x.tq x.tk x.tv x.ts in
      within ~msg:"mapped" Nx.float32 c
        (bound Nx.float32 ~dk:c.dk c.seq)
        (recurrence (stored c x))
        (values o))

(* The arguments [Rune.grad] differentiates: [(g, beta, q)] and [(k, v, s)]. *)
let arguments =
  Nx.Ptree.(pair (triple tensor tensor tensor) (triple tensor tensor tensor))

(* The step of the central difference, and how far it lies from the derivative.
   Its two losses each round within about a hundred roundings of their terms,
   1e-14 of the terms' magnitudes, and their difference is divided by twice the
   step: [noise] of those magnitudes, and of one where they are zero. Its
   truncation is a sixth of the squared step times the third derivative along
   the direction, allowed [truncation] of the derivative's terms' magnitudes. *)
let step = 1e-6
let noise = 2e-8
let truncation = 1e-6

(* A case and a direction for each element of its arguments. *)
let directed seq =
  let open Gen in
  with_pp (fun ppf (c, _) -> pp_case ppf c)
  @@ let* c = calls [ seq ] in
     let size =
       List.fold_left
         (fun n a -> n + Array.length a)
         0
         [ c.g; c.beta; c.q; c.k; c.v; c.s ]
     in
     let+ direction = array ~size:(constant size) (float_range (-1.) 1.) in
     (c, direction)

let gradient seq =
  prop
    (Printf.sprintf
       "Rune.grad of %d tokens in float64 is the central difference along a \
        direction of g, beta, q, k, v and s"
       seq) (directed seq) (fun (c, direction) ->
      cover "a token of padding" (Array.exists (fun p -> p < 0) c.pos);
      cover "a start" (Array.exists (fun p -> p = 0) c.pos);
      let x = tensors Nx.float64 c in
      let from = ref 0 in
      let along t =
        let d = Array.sub direction !from (Nx.numel t) in
        from := !from + Nx.numel t;
        Nx.create Nx.float64 (Nx.shape t) d
      in
      let dg = along x.tg in
      let dbeta = along x.tbeta in
      let dq = along x.tq in
      let dk = along x.tk in
      let dv = along x.tv in
      let ds = along x.ts in
      (* A weight for each output of a real token and each element of the state:
         a padded token's output is unspecified. *)
      let wo =
        Nx.create Nx.float64
          [| c.lanes; c.heads; c.seq; c.dv |]
          (Array.init
             (c.lanes * c.heads * c.seq * c.dv)
             (fun i ->
               let t = i / c.dv mod c.seq in
               let lane = i / (c.dv * c.seq * c.heads) in
               if real c lane t then cos (float_of_int i) else 0.))
      in
      let ws =
        Nx.create Nx.float64 (Nx.shape x.ts)
          (Array.init (Nx.numel x.ts) (fun i -> sin (float_of_int (i + 1))))
      in
      let terms f ((g, beta, q), (k, v, s)) =
        let o, s = Delta_rule.apply ~pos:x.tpos ~g ~beta q k v s in
        Nx.add (Nx.sum (f (Nx.mul wo o))) (Nx.sum (f (Nx.mul ws s)))
      in
      let loss = terms Fun.id in
      let at h =
        let move t d = Nx.add t (Nx.mul_s d h) in
        ( (move x.tg dg, move x.tbeta dbeta, move x.tq dq),
          (move x.tk dk, move x.tv dv, move x.ts ds) )
      in
      let (gg, gbeta, gq), (gk, gv, gs) = Rune.grad arguments loss (at 0.) in
      let pairs =
        [ (gg, dg); (gbeta, dbeta); (gq, dq); (gk, dk); (gv, dv); (gs, ds) ]
      in
      let total f =
        List.fold_left
          (fun n (g, d) -> n +. Nx.item [] (Nx.sum (f (Nx.mul g d))))
          0. pairs
      in
      let difference =
        (Nx.item [] (loss (at step)) -. Nx.item [] (loss (at (-.step))))
        /. (2. *. step)
      in
      let magnitude = Nx.item [] (terms Nx.abs (at 0.)) in
      equal
        (float ((noise *. (1. +. magnitude)) +. (truncation *. total Nx.abs)))
        (total Fun.id) difference)

(* Shapes *)

let no_token () =
  let s = Nx.create Nx.float32 [| 2; 3; 2 |] (Array.init 12 float_of_int) in
  let o, s' =
    Delta_rule.apply
      ~pos:(Nx.zeros Nx.int64 [| 1; 0 |])
      ~g:(Nx.zeros Nx.float32 [| 2; 0 |])
      ~beta:(Nx.zeros Nx.float32 [| 2; 0 |])
      (Nx.zeros Nx.float32 [| 2; 0; 3 |])
      (Nx.zeros Nx.float32 [| 2; 0; 3 |])
      (Nx.zeros Nx.float32 [| 2; 0; 2 |])
      s
  in
  equal ~msg:"o's shape" (array int) [| 2; 0; 2 |] (Nx.shape o);
  equal ~msg:"s'" (array float_exact) (values s) (values s');
  equal ~msg:"s''s shape" (array int) [| 2; 3; 2 |] (Nx.shape s')

(* A zero-size axis: no lane, no key feature, whose outputs are zero, or no
   value feature. *)
let empty_axes =
  let sizes =
    List.concat_map
      (fun seq ->
        List.map
          (fun (name, lanes, dk, dv) ->
            (Printf.sprintf "%s, %d tokens" name seq, (lanes, seq, dk, dv)))
          [ ("no lane", 0, 2, 3); ("dk = 0", 2, 0, 3); ("dv = 0", 2, 2, 0) ])
      [ 0; 1; 2; 65 ]
  in
  cases "an axis of no element gives o and s' of its shapes" ~id:fst sizes
    (fun (_, (lanes, seq, dk, dv)) ->
      let ones shape = Nx.ones Nx.float32 shape in
      let o, s =
        Delta_rule.apply
          ~pos:(Nx.full Nx.int64 [| lanes; seq |] 3L)
          ~g:(Nx.zeros Nx.float32 [| lanes; seq |])
          ~beta:(ones [| lanes; seq |])
          (ones [| lanes; seq; dk |])
          (ones [| lanes; seq; dk |])
          (ones [| lanes; seq; dv |])
          (ones [| lanes; dk; dv |])
      in
      equal ~msg:"o's shape" (array int) [| lanes; seq; dv |] (Nx.shape o);
      equal ~msg:"s''s shape" (array int) [| lanes; dk; dv |] (Nx.shape s);
      equal ~msg:"o" (array float_exact)
        (Array.make (lanes * seq * dv) 0.)
        (Array.map (fun o -> if dk = 0 then o else 0.) (values o)))

(* Fewer leading axes align on the right, and the results have them all. *)
let fewer_axes () =
  let seq = 3 and dk = 2 and dv = 2 in
  let ramp shape =
    let n = Array.fold_left ( * ) 1 shape in
    Nx.create Nx.float32 shape
      (Array.init n (fun i -> float_of_int ((i * 7 mod 11) - 5) /. 8.))
  in
  let pos = Nx.create Nx.int64 [| seq |] [| 4L; 5L; 6L |] in
  let g = Nx.neg (Nx.abs (ramp [| 2; seq |]))
  and beta = Nx.abs (ramp [| seq |]) in
  let q = ramp [| seq; dk |] and k = ramp [| 2; 1; seq; dk |] in
  let v = ramp [| 2; seq; dv |] and s = ramp [| dk; dv |] in
  let whole t rest = Nx.broadcast_to (Array.append [| 2; 2 |] rest) t in
  let o, s' = Delta_rule.apply ~pos ~g ~beta q k v s in
  let o', s'' =
    Delta_rule.apply ~pos:(whole pos [| seq |]) ~g:(whole g [| seq |])
      ~beta:(whole beta [| seq |])
      (whole q [| seq; dk |])
      (whole k [| seq; dk |])
      (whole v [| seq; dv |])
      (whole s [| dk; dv |])
  in
  equal ~msg:"o's shape" (array int) [| 2; 2; seq; dv |] (Nx.shape o);
  equal ~msg:"s''s shape" (array int) [| 2; 2; dk; dv |] (Nx.shape s');
  equal ~msg:"s'''s shape" (array int) [| 2; 2; dk; dv |] (Nx.shape s'');
  (* Both calls as a case of 2 lanes of 2 heads sharing their keys. *)
  let c =
    {
      lanes = 2;
      heads = 2;
      shared = true;
      seq;
      dk;
      dv;
      repeated = false;
      scale = 1.;
      queries = Array.make (2 * seq) Free;
      pos = [| 4; 5; 6; 4; 5; 6 |];
      g = values (whole g [| seq |]);
      beta = values (whole beta [| seq |]);
      q = values (Nx.broadcast_to [| 2; 1; seq; dk |] q);
      k = values (Nx.broadcast_to [| 2; 1; seq; dk |] k);
      v = values (whole v [| seq; dv |]);
      s = values (whole s [| dk; dv |]);
    }
  in
  let exact = recurrence c and own = bound Nx.float32 ~dk seq in
  within ~msg:"o" Nx.float32 c own exact (values o);
  within ~msg:"o of the whole shapes" Nx.float32 c own exact (values o')

let refuses_narrow_states =
  cases "raises for a state narrower than float32" ~id:fst
    [
      ("bfloat16", Dtype Nx.bfloat16);
      ("float16", Dtype Nx.float16);
      ("float8_e4m3fn", Dtype Nx.float8_e4m3fn);
    ]
    (fun (_, Dtype dt) ->
      let zeros shape = Nx.zeros dt shape in
      raises_match (Exn.invalid_arg ~sub:"Delta_rule.apply") (fun () ->
          Delta_rule.apply
            ~pos:(Nx.zeros Nx.int64 [| 1 |])
            ~g:(zeros [| 1 |]) ~beta:(zeros [| 1 |])
            (zeros [| 1; 2 |])
            (zeros [| 1; 2 |])
            (zeros [| 1; 3 |])
            (zeros [| 2; 3 |])))

(* The shapes of [pos], [g], [beta], [q], [k], [v] and [s]. *)
let refuses_shapes =
  let ok =
    ( [| 2; 4 |],
      [| 2; 4 |],
      [| 2; 4 |],
      [| 2; 4; 3 |],
      [| 2; 4; 3 |],
      [| 2; 4; 5 |],
      [| 2; 3; 5 |] )
  in
  let pos, g, beta, q, k, v, s = ok in
  cases "raises if the shapes do not agree" ~id:fst
    [
      ("pos of 3 tokens for 4", ([| 2; 3 |], g, beta, q, k, v, s));
      ("pos of 1 token for 4", ([| 2; 1 |], g, beta, q, k, v, s));
      ("g of 5 tokens for 4", (pos, [| 2; 5 |], beta, q, k, v, s));
      ("beta of 3 tokens for 4", (pos, g, [| 2; 3 |], q, k, v, s));
      ("q of 3 tokens for 4", (pos, g, beta, [| 2; 3; 3 |], k, v, s));
      ("v of 5 tokens for 4", (pos, g, beta, q, k, [| 2; 5; 5 |], s));
      ("q of 2 features, k of 3", (pos, g, beta, [| 2; 4; 2 |], k, v, s));
      ("k of 4 features, s of 3", (pos, g, beta, q, [| 2; 4; 4 |], v, s));
      ("v of 4 features, s of 5", (pos, g, beta, q, k, [| 2; 4; 4 |], s));
      ("s of 4 key features", (pos, g, beta, q, k, v, [| 2; 4; 5 |]));
      ("3 lanes of g for 2", (pos, [| 3; 4 |], beta, q, k, v, s));
      ("3 lanes of s for 2", (pos, g, beta, q, k, v, [| 3; 3; 5 |]));
      ("a 0-d pos", ([||], g, beta, q, k, v, s));
      ("a 0-d beta", (pos, g, [||], q, k, v, s));
      ("q of rank 1", (pos, g, beta, [| 3 |], k, v, s));
      ("v of rank 1", (pos, g, beta, q, k, [| 5 |], s));
      ("s of rank 1", (pos, g, beta, q, k, v, [| 5 |]));
    ]
    (fun (_, (pos, g, beta, q, k, v, s)) ->
      let zeros shape = Nx.zeros Nx.float32 shape in
      raises_match (Exn.invalid_arg ~sub:"Delta_rule.apply") (fun () ->
          Delta_rule.apply ~pos:(Nx.zeros Nx.int64 pos) ~g:(zeros g)
            ~beta:(zeros beta) (zeros q) (zeros k) (zeros v) (zeros s)))

let () =
  exit
    (run "kaun delta rule"
       [
         group "the recurrence"
           [
             follows_recurrence;
             splits;
             erasing_write;
             aligned_errors;
             test
               "4,096 tokens whose errors align over 256 key features are \
                within the bound" (fun () -> follows (Lazy.force aligned_wide));
             test
               "4,096 tokens whose overwrites leave their rounding across the \
                key are within the bound"
               overwrites_across;
             test "the errors of fixed calls, in roundings, as baselines"
               baselines;
             wide_token;
             wide_erasing_write;
           ];
         group "positions"
           [
             padding_holds_anything;
             idle_state;
             idle_lanes;
             start_reads_nothing;
             head_alone;
           ];
         group "under Rune"
           [
             under_jit 1;
             under_jit 65;
             head_alone_jit;
             under_vmap;
             gradient 1;
             gradient 65;
           ];
         group "shapes"
           [
             test "no token gives no output and s" no_token;
             empty_axes;
             test "arguments of fewer leading axes broadcast" fewer_axes;
             refuses_narrow_states;
             refuses_shapes;
           ];
       ])
