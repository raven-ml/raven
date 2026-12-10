(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('a, 'd) t = {
  q : ('a, 'd) Linear.t;
  k : ('a, 'd) Linear.t;
  v : ('a, 'd) Linear.t;
  out : ('a, 'd) Linear.t;
}

let walk c { q; k; v; out } =
  let open Nx.Ptree.Walk in
  let q = field c "q" Linear.walk q in
  let k = field c "k" Linear.walk k in
  let v = field c "v" Linear.walk v in
  let out = field c "out" Linear.walk out in
  { q; k; v; out }

let make ?w_init ?bias_init ?bias ?q_dim ?kv_dim ~key ~embed_dim dtype =
  let q_dim = Option.value q_dim ~default:embed_dim in
  let kv_dim = Option.value kv_dim ~default:embed_dim in
  if embed_dim <= 0 || q_dim <= 0 || kv_dim <= 0 then
    Printf.ksprintf invalid_arg
      "Attention.make: embed_dim, q_dim and kv_dim must be positive, got \
       embed_dim=%d q_dim=%d kv_dim=%d"
      embed_dim q_dim kv_dim;
  let keys = Nx.Rng.split ~n:4 key in
  let proj i ~inputs ~outputs =
    Linear.make ?w_init ?bias_init ?bias ~key:keys.(i) ~inputs ~outputs dtype
  in
  {
    q = proj 0 ~inputs:embed_dim ~outputs:q_dim;
    k = proj 1 ~inputs:embed_dim ~outputs:kv_dim;
    v = proj 2 ~inputs:embed_dim ~outputs:kv_dim;
    out = proj 3 ~inputs:q_dim ~outputs:embed_dim;
  }

let init ~key ~embed_dim = make ~key ~embed_dim Nx.float32

let shape_to_string s =
  "[" ^ String.concat "; " (Array.to_list (Array.map string_of_int s)) ^ "]"

(* Whether [shape] broadcasts to [onto], aligned on the right. *)
let broadcasts ~onto shape =
  let n = Array.length onto and r = Array.length shape in
  r <= n
  && Array.for_all Fun.id
       (Array.mapi (fun i d -> d = 1 || d = onto.(n - r + i)) shape)

(* The dtypes {!Nx.attention} takes. *)
let check_dtype : type b. fn:string -> (float, b) Nx.dtype -> unit =
 fun ~fn dt ->
  match dt with
  | Float16 | Bfloat16 | Float32 | Float64 -> ()
  | Float8_e4m3fn | Float8_e5m2 | Float4_e2m1fn ->
      Printf.ksprintf invalid_arg
        "Attention.%s: %s is not float16, bfloat16, float32 or float64" fn
        (Format.asprintf "%a" Nx.pp_dtype dt)

(* {!Nx.attention} of [q] [[lead; hq; tq; dk]] over [k] and [v] bounded by
   [lengths] [[lead]], in float64 for a float64 [q] and float32 otherwise,
   with [bias] added to the scores in that accumulator and the sinks [sinks],
   which broadcast to the rows [[lead; hq; tq]]. A sink is one more key of
   score [σ] and value zero: it scales a row's softmax over its keys by
   [Σ e^s / (Σ e^s + e^σ)], which is [sigmoid (lse - σ)], [0] for a row that
   sees no key. The product computes in the accumulator and rounds once.

   With [drop], a rate and the keep mask [z] of the weights' shape, the call
   keeps the pairs [z] holds ({!Nx.attention}'s [keep]): their weights stay
   those of the softmax over every visible key and the sink, the others' are
   [0], and the row is then scaled by [1 / (1 - rate)] (FlashAttention, Dao et
   al. 2022, Algorithm 2), in the same product as the sink's. A row that keeps
   no key gives 0. *)
let attention (type b) ?mask ?lengths ?scale ?bias ?sinks ?drop
    (q : (float, b, _) Nx.t) kv =
  let within (type a) (acc : (float, a) Nx.dtype) =
    let score =
      Option.map
        (fun b ->
          let b = Nx.cast acc b in
          fun _ s -> Nx.add s b)
        bias
    in
    let keep = Option.map (fun (_, z) _ -> z) drop in
    let o, lse = Nx.attention ?scale ?lengths ?mask ?score ?keep ~acc ~kv q in
    let sunk =
      Option.map
        (fun sinks -> Nx.sigmoid (Nx.sub lse (Nx.cast acc sinks)))
        sinks
    in
    let weigh c =
      let c = Nx.unsqueeze ~axes:[ -1 ] c in
      Nx.cast (Nx.dtype o) (Nx.mul (Nx.cast acc o) c)
    in
    match (drop, sunk) with
    | None, None -> o
    | None, Some c -> weigh c
    | Some (rate, _), None ->
        Nx.cast (Nx.dtype o) (Nx.mul_s (Nx.cast acc o) (1. /. (1. -. rate)))
    | Some (rate, _), Some c -> weigh (Nx.mul_s c (1. /. (1. -. rate)))
  in
  match Nx.dtype q with
  | Float64 -> within Nx.float64
  | _ -> within Nx.float32

let scaled_dot_product_attention ?mask ?lengths ?scale ?sinks q k v =
  let fn = "scaled_dot_product_attention" in
  check_dtype ~fn (Nx.dtype q);
  let qs = Nx.shape q and ks = Nx.shape k and vs = Nx.shape v in
  let qr = Array.length qs and kr = Array.length ks and vr = Array.length vs in
  if qr < 2 || kr < 2 || vr < 2 then
    invalid_arg
      "Attention.scaled_dot_product_attention: q, k and v must have at least 2 \
       axes";
  if ks.(kr - 1) <> qs.(qr - 1) then
    Printf.ksprintf invalid_arg
      "Attention.scaled_dot_product_attention: q has %d features but k has %d"
      qs.(qr - 1)
      ks.(kr - 1);
  if vs.(vr - 2) <> ks.(kr - 2) then
    Printf.ksprintf invalid_arg
      "Attention.scaled_dot_product_attention: k has %d positions but v has %d"
      ks.(kr - 2)
      vs.(vr - 2);
  if qs.(qr - 1) = 0 && scale = None then
    invalid_arg
      "Attention.scaled_dot_product_attention: q and k of no feature need a \
       scale";
  let batch s = Array.sub s 0 (Array.length s - 2) in
  let lead =
    try Nx.broadcast_shapes [ batch qs; batch ks; batch vs ]
    with Invalid_argument _ ->
      Printf.ksprintf invalid_arg
        "Attention.scaled_dot_product_attention: the batch axes of q %s, k %s \
         and v %s do not broadcast"
        (shape_to_string qs) (shape_to_string ks) (shape_to_string vs)
  in
  let n = qs.(qr - 2) and m = ks.(kr - 2) in
  Option.iter
    (fun sinks ->
      let rows = Array.append lead [| n |] in
      if not (broadcasts ~onto:rows (Nx.shape sinks)) then
        Printf.ksprintf invalid_arg
          "Attention.scaled_dot_product_attention: sinks of shape %s do not \
           broadcast to %s, the scores without their last axis"
          (shape_to_string (Nx.shape sinks))
          (shape_to_string rows))
    sinks;
  (* The last batch axis is the heads axis of {!Nx.attention}; without batch
     axes there is one head. [lengths] has the axes before it. *)
  let heads = if lead = [||] then [| 1 |] else lead in
  Option.iter
    (fun lengths ->
      let rows = Array.sub heads 0 (Array.length heads - 1) in
      if Nx.shape lengths <> rows then
        Printf.ksprintf invalid_arg
          "Attention.scaled_dot_product_attention: lengths must have shape \
           %s, the batch axes before the last"
          (shape_to_string rows))
    lengths;
  let stretch x rows = Nx.broadcast_to (Array.append heads rows) x in
  let o =
    attention ?mask ?lengths ?scale ?sinks
      (stretch q [| n; qs.(qr - 1) |])
      (Nx.Dense
         {
           k = stretch k [| m; ks.(kr - 1) |];
           v = stretch v [| m; vs.(vr - 1) |];
         })
  in
  Nx.reshape (Array.append lead [| n; vs.(vr - 1) |]) o

(* Head geometry, read from the projection widths. *)

let check_geometry ~fn ~head_dim p =
  if head_dim <= 0 then
    Printf.ksprintf invalid_arg
      "Attention.%s: head_dim must be positive, got %d" fn head_dim;
  let width (l : _ Linear.t) = (Nx.shape l.Linear.w).(0) in
  let qw = width p.q and kw = width p.k and vw = width p.v in
  if vw <> kw then
    Printf.ksprintf invalid_arg
      "Attention.%s: the key and value projections differ in width (k=%d v=%d)"
      fn kw vw;
  if qw mod head_dim <> 0 || kw mod head_dim <> 0 then
    Printf.ksprintf invalid_arg
      "Attention.%s: head_dim %d does not divide the projection widths (q=%d \
       k=%d)"
      fn head_dim qw kw;
  let heads = qw / head_dim and kv_heads = kw / head_dim in
  if heads mod kv_heads <> 0 then
    Printf.ksprintf invalid_arg
      "Attention.%s: %d key-value heads do not divide %d query heads" fn
      kv_heads heads

(* The pieces of a layer *)

let split ~head_dim l x =
  if head_dim <= 0 then
    Printf.ksprintf invalid_arg
      "Attention.split: head_dim must be positive, got %d" head_dim;
  let width = (Nx.shape l.Linear.w).(0) in
  if width mod head_dim <> 0 then
    Printf.ksprintf invalid_arg
      "Attention.split: head_dim %d does not divide the projection width %d"
      head_dim width;
  (match Nx.shape x with
  | [| _; _; _ |] -> ()
  | _ -> invalid_arg "Attention.split: x must have shape [batch; seq; embed]");
  let y = Linear.apply l x in
  let batch = Nx.dim 0 y and seq = Nx.dim 1 y in
  Nx.swapaxes 1 2 (Nx.reshape [| batch; seq; width / head_dim; head_dim |] y)

(* The key-value heads of [kv] for [q] of [batch] lanes of [n] queries and [d]
   features: the keys' heads, read from the pools when they are paged. Dense
   keys have [batch] rows, a divisor of it, or [batch * n], one per query. *)
let kv_heads ~batch ~n ~d (kv : _ Nx.kv) =
  match kv with
  | Dense { k; v } -> (
      match (Nx.shape k, Nx.shape v) with
      | [| b; h; m; d' |], [| b'; h'; m'; _ |]
        when b = b' && h = h' && m = m' && d' = d
             && (b = batch || b = batch * n || (b > 0 && batch mod b = 0)) ->
          h
      | _ ->
          Printf.ksprintf invalid_arg
            "Attention.attend: k must have shape [rows; kv_heads; m; %d] and \
             v [rows; kv_heads; m; dv], rows dividing %d or one per query, %d"
            d batch (batch * n))
  | Paged { k; v; table; rows } -> (
      match (Nx.shape k, Nx.shape v, Nx.shape table) with
      | [| n; h; p; d' |], [| n'; h'; p'; _ |], [| b; _ |]
        when Option.is_none rows && n = n' && h = h' && p = p' && d' = d
             && b = batch ->
          h
      | _ ->
          Printf.ksprintf invalid_arg
            "Attention.attend: paged k must have shape [pages; kv_heads; page; \
             %d], v [pages; kv_heads; page; dv] and the table [%d; max_pages]"
            d batch)

(* Dense keys of [rows] rows for the [batch] lanes of [q], each row serving
   [g = batch / rows] consecutive lanes. Without a mask or lengths nothing
   tells a query row's lane, so a row's lanes attend as one lane holding all
   their queries, and each key is read once for them. *)
let shared ?scale ?sinks q k v =
  let batch = Nx.dim 0 q and rows = Nx.dim 0 k in
  let g = batch / rows and h = Nx.dim 1 q and n = Nx.dim 2 q in
  let fold x =
    let c = Nx.dim 3 x in
    Nx.reshape [| rows; h; g * n; c |]
      (Nx.transpose ~axes:[ 0; 2; 1; 3; 4 ]
         (Nx.reshape [| rows; g; h; n; c |] x))
  in
  let unfold y =
    let c = Nx.dim 3 y in
    Nx.reshape [| batch; h; n; c |]
      (Nx.transpose ~axes:[ 0; 2; 1; 3; 4 ]
         (Nx.reshape [| rows; h; g; n; c |] y))
  in
  unfold (attention ?scale ?sinks (fold q) (Nx.Dense { k; v }))

(* Dense keys of a row per query: row [b * n + i] serves query [i] of lane [b],
   which attends as a lane of one query over it. An array over the weights
   [[batch; heads; n; m]] folds as the queries do, its heads axis as wide as
   it is. The mask is evaluated once, at every pair, before {!Nx.attention}:
   there a query's pair would be row 0 of 1, in no lane. Nx.attention lets a
   mask apply only elementwise functions and broadcasts to the pair's values,
   so at arrays of coordinates it gives each pair's value. *)
let own_rows ?mask ?lengths ?scale ?bias ?sinks ?drop q k v =
  let batch = Nx.dim 0 q and heads = Nx.dim 1 q and n = Nx.dim 2 q in
  let m = Nx.dim 2 k and at = Nx.beside q in
  let fold a =
    let s = Nx.shape a in
    let r = Array.length s in
    let h = if r >= 3 then s.(r - 3) else 1 in
    let a = Nx.broadcast_to [| batch; h; n; m |] a in
    Nx.reshape [| batch * n; h; 1; m |] (Nx.transpose ~axes:[ 0; 2; 1; 3 ] a)
  in
  let mask =
    Option.map
      (fun mask ->
        (* [len] is the lane's length within [0, m], as Nx.attention reads
           it. *)
        let len =
          match lengths with
          | None -> Nx.scalar_at at Nx.int64 (Int64.of_int m)
          | Some l ->
              Nx.reshape [| batch; 1; 1; 1 |]
                (Nx.clamp ~min:0L ~max:(Int64.of_int m) l)
        in
        let coordinate size shape =
          Nx.reshape shape (Nx.arange_at at Nx.int64 0 size 1)
        in
        let pair =
          {
            Nx.q = coordinate n [| n; 1 |];
            k = coordinate m [| 1; m |];
            len;
            tq = n;
          }
        in
        let folded = fold (mask pair) in
        fun _ -> folded)
      mask
  in
  let lengths =
    Option.map
      (fun l ->
        Nx.reshape [| batch * n |]
          (Nx.broadcast_to [| batch; n |] (Nx.reshape [| batch; 1 |] l)))
      lengths
  in
  let bias = Option.map fold bias in
  let drop = Option.map (fun (rate, z) -> (rate, fold z)) drop in
  let per_query x =
    Nx.reshape
      [| batch * n; heads; 1; Nx.dim 3 x |]
      (Nx.transpose ~axes:[ 0; 2; 1; 3 ] x)
  in
  let o =
    attention ?mask ?lengths ?scale ?bias ?sinks ?drop (per_query q)
      (Nx.Dense { k; v })
  in
  let dv = Nx.dim 3 o in
  Nx.transpose ~axes:[ 0; 2; 1; 3 ] (Nx.reshape [| batch; n; heads; dv |] o)

(* Key-value head [h] serves query heads [h * groups] to
   [h * groups + groups - 1], as {!Nx.attention} reads them: no key is
   repeated. *)
let attend ?mask ?lengths ?scale ?bias ?sinks ?dropout ?key q kv =
  check_dtype ~fn:"attend" (Nx.dtype q);
  let batch, heads, n, d =
    match Nx.shape q with
    | [| batch; heads; n; d |] -> (batch, heads, n, d)
    | _ ->
        invalid_arg "Attention.attend: q must have shape [batch; heads; n; d]"
  in
  let kv_heads = kv_heads ~batch ~n ~d kv in
  if (kv_heads = 0 && heads <> 0) || (kv_heads > 0 && heads mod kv_heads <> 0)
  then
    Printf.ksprintf invalid_arg
      "Attention.attend: %d key-value heads do not divide %d query heads"
      kv_heads heads;
  if d = 0 && scale = None then
    invalid_arg "Attention.attend: q and k of no feature need a scale";
  Option.iter
    (fun lengths ->
      if Nx.shape lengths <> [| batch |] then
        Printf.ksprintf invalid_arg
          "Attention.attend: lengths must have shape [%d]" batch)
    lengths;
  let sinks =
    Option.map
      (fun sinks ->
        if Nx.shape sinks <> [| heads |] then
          Printf.ksprintf invalid_arg
            "Attention.attend: sinks must have shape [%d]" heads;
        Nx.reshape [| heads; 1 |] sinks)
      sinks
  in
  (* The weights' shape, which [bias] and the dropout keys align with. *)
  let weights =
    let m =
      match kv with
      | Dense { k; _ } -> Nx.dim 2 k
      | Paged { k; table; _ } -> Nx.dim 1 table * Nx.dim 2 k
    in
    [| batch; heads; n; m |]
  in
  Option.iter
    (fun bias ->
      if not (broadcasts ~onto:weights (Nx.shape bias)) then
        Printf.ksprintf invalid_arg
          "Attention.attend: a bias of shape %s does not broadcast to the \
           weights' %s"
          (shape_to_string (Nx.shape bias))
          (shape_to_string weights))
    bias;
  Option.iter
    (fun key ->
      let words = Nx.shape (Nx.Rng.to_tensor key) in
      let b = Array.sub words 0 (Array.length words - 1) in
      if not (broadcasts ~onto:weights b) then
        Printf.ksprintf invalid_arg
          "Attention.attend: dropout keys of batch shape %s do not broadcast \
           to the weights' %s"
          (shape_to_string b) (shape_to_string weights))
    key;
  let dropping =
    match dropout with
    | None -> false
    | Some rate when not (rate >= 0. && rate < 1.) ->
        Printf.ksprintf invalid_arg
          "Attention.attend: dropout must be in [0, 1), got %s"
          (Format.asprintf "%a" (Nx.Dtype.pp_value Nx.float64) rate)
    | Some rate -> rate > 0.
  in
  let rows = match kv with Dense { k; _ } -> Nx.dim 0 k | Paged _ -> batch in
  let own = rows <> batch && rows = batch * n in
  let lanes_share = rows <> batch && not own in
  if
    lanes_share
    && (mask <> None || lengths <> None || bias <> None || dropping)
  then
    invalid_arg
      "Attention.attend: keys shared by several lanes take no mask, lengths, \
       bias or dropout";
  let drop =
    match dropout with
    | Some rate when dropping ->
        let w = Nx.broadcast_to weights (Nx.scalar_like q 0.) in
        Some (rate, Dropout.mask ~rate ?key w)
    | _ -> None
  in
  match kv with
  | Dense { k; v } when own ->
      own_rows ?mask ?lengths ?scale ?bias ?sinks ?drop q k v
  | Dense { k; v } when lanes_share -> shared ?scale ?sinks q k v
  | kv -> attention ?mask ?lengths ?scale ?bias ?sinks ?drop q kv

let merge ?sum l y =
  match Nx.shape y with
  | [| batch; heads; seq; d |] ->
      Linear.apply ?sum l
        (Nx.reshape [| batch; seq; heads * d |] (Nx.swapaxes 1 2 y))
  | _ -> invalid_arg "Attention.merge: y must have shape [batch; heads; seq; d]"

let apply ~head_dim ?mask ?lengths ?rope ?sum p x =
  let shape = Nx.shape x in
  let rank = Array.length shape in
  if rank < 2 then
    invalid_arg
      "Attention.apply: input must have at least sequence and feature axes";
  let embed = (Nx.shape p.q.Linear.w).(1) in
  if shape.(rank - 1) <> embed then
    Printf.ksprintf invalid_arg
      "Attention.apply: last axis has size %d but the layer attends over %d \
       features"
      shape.(rank - 1)
      embed;
  check_dtype ~fn:"apply" (Nx.dtype x);
  check_geometry ~fn:"apply" ~head_dim p;
  let seq = shape.(rank - 2) in
  let lead = Array.sub shape 0 (rank - 2) in
  let batch = Array.fold_left ( * ) 1 lead in
  let lengths =
    Option.map
      (fun lengths ->
        if Nx.shape lengths <> lead then
          Printf.ksprintf invalid_arg
            "Attention.apply: lengths must have shape %s, x's batch axes"
            (shape_to_string lead);
        Nx.reshape [| batch |] lengths)
      lengths
  in
  (* Leading axes fold into one batch axis for the pieces and unfold after. *)
  let x = Nx.reshape [| batch; seq; embed |] x in
  let q = split ~head_dim p.q x and k = split ~head_dim p.k x in
  let v = split ~head_dim p.v x in
  let q, k =
    match rope with
    | None -> (q, k)
    | Some t ->
        let at = Nx.beside x in
        let pos = Nx.reshape [| 1; seq |] (Nx.arange_at at Nx.int64 0 seq 1) in
        (Rope.apply t ~pos q, Rope.apply t ~pos k)
  in
  Nx.reshape shape
    (merge ?sum p.out (attend ?mask ?lengths q (Nx.Dense { k; v })))

(* Key-value cache *)

let attention_of = attend

module Cache = struct
  type ('a, _) t = {
    store : [ `Positions ] Cache_index.store;
    keys : 'a;
    values : 'a;
  }

  let make ?cut ~kv_heads ~head_dim room dtype store =
    if kv_heads <= 0 || head_dim <= 0 then
      Printf.ksprintf invalid_arg
        "Attention.Cache.make: kv_heads and head_dim must be positive, got \
         kv_heads=%d head_dim=%d"
        kv_heads head_dim;
    let cut = Option.map (fun role -> (role, 1)) cut in
    let pool () =
      (Cache_index.pool ?cut room dtype store [| kv_heads; head_dim |]).entries
    in
    { store; keys = pool (); values = pool () }

  let walk c { store; keys; values } =
    let open Nx.Ptree.Walk in
    let store = Cache_index.walk_store c store in
    let keys = field c "keys" leaf keys in
    let values = field c "values" leaf values in
    { store; keys; values }

  (* The cache's pools as [kv_heads] heads of [head_dim] features, or an error
     naming [fn]. *)
  let geometry ~fn cache =
    match (Nx.shape cache.keys, Nx.shape cache.values) with
    | [| n; h; d |], [| n'; h'; d' |] when n = n' && h = h' && d = d' && h > 0
      ->
        (h, d)
    | _ ->
        Printf.ksprintf invalid_arg
          "Attention.%s: the cache's keys and values must have one shape \
           [slots; kv_heads; head_dim]"
          fn

  (* Pools hold tokens first, [batch; seq; kv_heads; head_dim]; heads come first
     everywhere else. A pool is paged as pages of one slot, a view. *)
  let extend view cache k v =
    match Cache_index.pages view with
    | Some table ->
        let put pool t = Cache_index.put view (Nx.swapaxes 1 2 t) pool in
        let keys = put cache.keys k and values = put cache.values v in
        let paged pool =
          let slots = Nx.dim 0 pool and h = Nx.dim 1 pool in
          Nx.reshape [| slots; h; 1; Nx.dim 2 pool |] pool
        in
        ( Nx.Paged { k = paged keys; v = paged values; table; rows = None },
          { cache with keys; values } )
    | None ->
        (* With [only] [seen] is [batch; seq; n; ...], each token's own columns:
           the tokens become the rows, one per query. *)
        let through pool t =
          let seen, pool = Cache_index.gather view (Nx.swapaxes 1 2 t) pool in
          let seen =
            match Nx.shape seen with
            | [| b; s; k; h; d |] -> Nx.reshape [| b * s; k; h; d |] seen
            | _ -> seen
          in
          (Nx.swapaxes 1 2 seen, pool)
        in
        let k, keys = through cache.keys k in
        let v, values = through cache.values v in
        (Nx.Dense { k; v }, { cache with keys; values })

  (* {!attend} under the name [fn]: the index as the cache's store reads it, the
     call's keys written, then the attention over what each token sees, bounded
     by each lane's length. *)
  let attend_as ~fn ?scale ?sinks ?only cache index q k v =
    let kv_heads, head_dim = geometry ~fn cache in
    let view =
      Cache_index.view ~fn:("Attention." ^ fn) ?only
        ~slots:(Nx.dim 0 cache.keys) cache.store index
    in
    let pos = Cache_index.positions index in
    let batch = Nx.dim 0 pos and seq = Nx.dim 1 pos in
    let heads =
      match Nx.shape q with
      | [| b; h; s; d |] when b = batch && s = seq && d = head_dim -> h
      | _ ->
          Printf.ksprintf invalid_arg
            "Attention.%s: q must have shape [%d; heads; %d; %d]" fn batch seq
            head_dim
    in
    let kv = [| batch; kv_heads; seq; head_dim |] in
    if Nx.shape k <> kv || Nx.shape v <> kv then
      Printf.ksprintf invalid_arg
        "Attention.%s: k and v must have shape [%d; %d; %d; %d]" fn batch
        kv_heads seq head_dim;
    if heads mod kv_heads <> 0 then
      Printf.ksprintf invalid_arg
        "Attention.%s: %d key-value heads do not divide %d query heads" fn
        kv_heads heads;
    let kv, cache = extend view cache k v in
    let mask = Cache_index.visible view in
    let lengths = Cache_index.lengths view in
    (attention_of ~mask ?lengths ?scale ?sinks q kv, cache)

  let attend ?scale ?sinks ?only cache index q k v =
    attend_as ~fn:"Cache.attend" ?scale ?sinks ?only cache index q k v
end

(* Cached attention *)

let cached ~head_dim ?rope ?sum p cache index x =
  let pos = Cache_index.positions index in
  let batch = Nx.dim 0 pos and seq = Nx.dim 1 pos in
  let embed = (Nx.shape p.q.Linear.w).(1) in
  if Nx.shape x <> [| batch; seq; embed |] then
    Printf.ksprintf invalid_arg
      "Attention.cached: input must have shape [%d; %d; %d]" batch seq embed;
  check_dtype ~fn:"cached" (Nx.dtype x);
  check_geometry ~fn:"cached" ~head_dim p;
  let kv_heads = (Nx.shape p.k.Linear.w).(0) / head_dim in
  (match (Nx.shape cache.Cache.keys, Nx.shape cache.Cache.values) with
  | [| n; h; d |], [| n'; h'; d' |]
    when n = n' && h = kv_heads && h' = kv_heads && d = head_dim
         && d' = head_dim ->
      ()
  | _ ->
      Printf.ksprintf invalid_arg
        "Attention.cached: the cache must have shape [slots; %d; %d]" kv_heads
        head_dim);
  let q = split ~head_dim p.q x and k = split ~head_dim p.k x in
  let v = split ~head_dim p.v x in
  let q, k =
    match rope with
    | None -> (q, k)
    | Some t -> (Rope.apply t ~pos q, Rope.apply t ~pos k)
  in
  let y, cache = Cache.attend_as ~fn:"cached" cache index q k v in
  (merge ?sum p.out y, cache)
