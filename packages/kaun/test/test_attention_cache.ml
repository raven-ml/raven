(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Decoding with a key-value cache: the five laws of attention.mli, Cache and
   cached. *)

open Windtrap
open Kaun

(* A grouped layer over 8 features: 4 query heads and 2 key-value heads of 2
   features, biased, with rotary positions. The layers are float64, so the
   tolerance below is far from every error a wrong read makes. *)

let head_dim = 2
let embed = 8
let rope = fixture (fun () -> Rope.make ~head_dim ~context:64 ())

let make_layer key =
  Attention.make ~key:(Nx.Rng.key key) ~bias_init:(Init.uniform ~scale:1.)
    ~kv_dim:4 ~embed_dim:embed Nx.float64

let layer = fixture (fun () -> make_layer 1)
let attention = Nx.Ptree.instantiate (module Attention)
let cache_tree = Nx.Ptree.instantiate (module Attention.Cache)

(* A store of positions as wide as the rotation, and every key within [reach]
   positions of a token, all with [None]. *)
let positions ?reach () =
  Cache_index.Positions { reach; every = 1; context = 64 }

let room slots = Cache_index.room Nx.Host.on (Counts (fun _ -> slots))

(* A room of [batch] lanes of [length] positions. *)
let lanes_room ~batch ~length =
  Cache_index.room Nx.Host.on (Lanes { batch; length })

let make_cache ?reach room =
  Attention.Cache.make ~kv_heads:2 ~head_dim room Nx.float64
    (positions ?reach ())

let cache ?reach slots = make_cache ?reach (room slots)

(* A cache of the pools [keys] and [values]. *)
let pools ?reach keys values =
  { Attention.Cache.store = positions ?reach (); keys; values }

let call p c index x = Attention.cached ~head_dim ~rope:(rope ()) p c index x

(* Features in [-1, 1), the range the tolerance assumes. *)
let draw shape = Nx.sub_s (Nx.mul_s (Nx.Rng.uniform Nx.float64 shape) 2.) 1.
let flat t = Nx.to_array (Nx.reshape [| -1 |] t)
let int64s shape a = Nx.create Nx.int64 shape (Array.map Int64.of_int a)
let ints l = String.concat ";" (List.map string_of_int l)

let matrix rows =
  int64s
    [| Array.length rows; Array.length rows.(0) |]
    (Array.concat (Array.to_list rows))

(* The rows of a table, [[| rows; width |]]. *)
let entries t =
  let w = Nx.dim 1 t in
  let a = Array.map Int64.to_int (Nx.to_array t) in
  Array.init (Nx.dim 0 t) (fun r -> Array.sub a (r * w) w)

(* The index of tokens at [pos] in sequences held at the slots [table] of a
   cache of [store]: each token writes the slot its column names. *)
let index_at store ~pos ~table =
  let slots =
    Array.mapi
      (fun b ps -> Array.map (fun p -> if p < 0 then -1 else table.(b).(p)) ps)
      pos
  in
  fst
    (Cache_index.make ~pos:(matrix pos)
       [ (Any store, matrix table, matrix slots) ])

(* The tree of tokens at [pos] that see as [sees] says after the sequences of
   [table], token [i] of lane [b] writing slot [slots.(b).(i)]. *)
let tree_at store ~sees ~pos ~table ~slots =
  fst
    (Cache_index.make ~sees ~pos:(matrix pos)
       [ (Any store, matrix table, matrix slots) ])

(* The index of lanes at [pos] in a room of [length] positions a lane. *)
let lanes_at ~length pos =
  Cache_index.lanes (lanes_room ~batch:(Array.length pos) ~length) (matrix pos)

let whole_index ~batch ~seq =
  fst (Cache_index.whole (Nx.zeros Nx.float64 [| batch; seq |]))

(* The positions of lanes of [seq] tokens holding sequences of [lens] one after
   another, padded on the left. *)
let packed_pos ~seq lanes =
  Array.map
    (fun lens ->
      let pad = seq - Array.fold_left ( + ) 0 lens in
      Array.concat
        (Array.make pad (-1)
        :: Array.to_list (Array.map (fun n -> Array.init n Fun.id) lens)))
    lanes

let packed_index pos = fst (Cache_index.packed (matrix pos))

let pp_window ppf w =
  Format.pp_print_string ppf
    (Option.fold ~none:"no window" ~some:(Printf.sprintf "window %d") w)

(* Two float64 evaluations of one output that group its sums differently differ
   by at most [reassociation]. With features in [-1, 1), Glorot weights below
   0.71, biases in [0, 1) and u = 2^-53, a sum of n terms is within n u of the
   sum of their magnitudes (Higham, Accuracy and Stability of Numerical
   Algorithms, 2002, §3.1). So an evaluation is within 60 u of the exact q, k
   and v (sums of 9 terms below 6.7), within 160 u of their rotations (pairs of
   norm below 9.5), and within 5e3 u of the scores (2 products scaled by 1/√2,
   below 128). A shift d of the scores moves the softmax weights by 2 |d| in
   sum, and the weights round within 25 u each over at most 18 keys: 1e4 u. Each
   head's output, an average of values below 6.7, is then within 6.8e4 u, and
   the output projection, 8 terms through weights below 0.62, within 3.4e5 u.
   Two evaluations differ by twice that, 6.8e5 u, rounded up here. *)
let reassociation = 1e6 *. Float.epsilon /. 2.

let close ?msg expected actual =
  equal ?msg (array (float reassociation)) (flat expected) (flat actual)

(* The output projection of zero, which a padded token's output is. *)
let padded_output p =
  flat (Linear.apply p.Attention.out (Nx.zeros Nx.float64 [| 1; embed |]))

(* A whole pass of [x] within [window] positions. *)
let whole_pass ?window p x =
  let index, room = Cache_index.whole x in
  fst (call p (make_cache ?reach:window room) index x)

(* The pieces of [cached] as the .mli composes them, with sinks, a score scale
   and a selection. *)
let composed ?scale ?sinks ?only p c index x =
  let pos = Cache_index.positions index in
  let rope = rope () in
  let q = Rope.apply rope ~pos (Attention.split ~head_dim p.Attention.q x) in
  let k = Rope.apply rope ~pos (Attention.split ~head_dim p.k x) in
  let v = Attention.split ~head_dim p.v x in
  let y, c = Attention.Cache.attend ?scale ?sinks ?only c index q k v in
  (Attention.merge p.out y, c)

(* A decode step as a compiled call takes it: the tokens, the index and the
   cache. *)
type step = {
  x : Nx.host Nx.float64_t;
  index : Nx.host Cache_index.t;
  c : (Nx.host Nx.float64_t, Nx.host) Attention.Cache.t;
}

let step_tree =
  Nx.Ptree.v (fun cur (s : step) ->
      let open Nx.Ptree.Walk in
      let x = field cur "x" tensor s.x in
      let index = field cur "index" Cache_index.walk s.index in
      let c = field cur "c" (structure cache_tree) s.c in
      { x; index; c })

let step_of p { x; index; c } =
  let y, c = call p c index x in
  { x = y; index; c }

(* Law 1: chunking is invariant, against a model of each sequence's tokens and
   slots. A decoder holds three sequences of up to [context] tokens, in a room
   of three lanes (sequence [s] owns slots [s * context] on) or over a paged
   table that it keeps from each call (a position takes the next slot of a drawn
   order when first fed), under a window or none. A call feeds a chunk to each
   sequence, padded on the left; over a table it may also feed one sequence as
   one-token lanes, or let an empty sequence share another's tokens by naming
   its slots. Each output is the whole pass of its sequence so far, a padded
   token's the output projection of zero, and after every call each slot holds
   what the whole feed of its sequence stores there, a slot that holds no
   position zero, and the table kept names each position's slot. *)

let sequences = 3
and context = 6
and pool = 24
and vocab = 16

let vocabulary =
  fixture (fun () ->
      Nx.Rng.with_key (Nx.Rng.key 50) (fun () -> draw [| vocab; embed |]))

(* The features of token ids, lanes by tokens. *)
let embed_ids ids = Nx.take ~axis:0 (matrix ids) (vocabulary ())

type layout = Room | Paged of int array

(* Position [j] of sequence [s] is at slot [slot.(s).(j)], [-1] where none is; a
   paged table has handed out [taken] slots of its order. *)
type table = { layout : layout; slot : int array array; mutable taken : int }

let table layout =
  let slot s j =
    match layout with Room -> (s * context) + j | Paged _ -> -1
  in
  {
    layout;
    slot = Array.init sequences (fun s -> Array.init context (slot s));
    taken = 0;
  }

(* The next slot of a paged table's order. *)
let claim t =
  match t.layout with
  | Room -> invalid_arg "claim: a room's lanes name their own slots"
  | Paged order ->
      t.taken <- t.taken + 1;
      order.(t.taken - 1)

let allocate t s j =
  match t.layout with
  | Paged _ when t.slot.(s).(j) < 0 -> t.slot.(s).(j) <- claim t
  | Room | Paged _ -> ()

(* [dst] names the slots of [src]'s first [n] positions. *)
let share t ~src ~dst n = Array.blit t.slot.(src) 0 t.slot.(dst) 0 n

(* The tokens of [ids] that fit after [len] of them. *)
let fit len ids = List.filteri (fun i _ -> len + i < context) ids

(* What feeding [ids] whole gives: the outputs of a whole pass, and the keys and
   values that one call over a room's lane stores, position [j] at slot [j]. *)
let whole_feed window ids =
  let n = List.length ids in
  if n = 0 then ([||], [||], [||])
  else
    let p = layer () and x = embed_ids [| Array.of_list ids |] in
    let room = lanes_room ~batch:1 ~length:n in
    let index = Cache_index.lanes room (matrix [| Array.init n Fun.id |]) in
    let _, c = call p (make_cache room) index x in
    (flat (whole_pass ?window p x), flat c.keys, flat c.values)

type model = {
  window : int option;
  ids : int list array;
  slots : table;
  shared : bool array;
  whole : (float array * float array * float array) array;
}

type decoder = {
  table : table;
  lens : int array;
  room : (unit, Nx.host) Cache_index.room;
  mutable pools : (Nx.host Nx.float64_t, Nx.host) Attention.Cache.t;
}

let start_model (layout, window) : model =
  cover "a room's lanes" (layout = Room);
  cover "a paged table" (layout <> Room);
  cover "a window" (window <> None);
  cover "no window" (window = None);
  {
    window;
    ids = Array.make sequences [];
    slots = table layout;
    shared = Array.make sequences false;
    whole = Array.make sequences ([||], [||], [||]);
  }

let start_system (layout, window) : decoder =
  let room = lanes_room ~batch:sequences ~length:context in
  let pools =
    match layout with
    | Room -> make_cache ?reach:window room
    | Paged _ -> cache ?reach:window pool
  in
  { table = table layout; lens = Array.make sequences 0; room; pools }

(* Sequence [s] takes [ids] in the model: its slots, tokens and whole feed. *)
let append (m : model) s ids =
  let len = List.length m.ids.(s) in
  List.iteri (fun i _ -> allocate m.slots s (len + i)) ids;
  m.ids.(s) <- m.ids.(s) @ ids;
  m.whole.(s) <- whole_feed m.window m.ids.(s)

(* The last [n] outputs of sequence [s]'s whole pass, after [pad] padded
   ones. *)
let expected (m : model) s ~pad n =
  let outputs, _, _ = m.whole.(s) in
  let padded = padded_output (layer ()) in
  Array.append
    (Array.concat (List.init pad (fun _ -> padded)))
    (Array.sub outputs (Array.length outputs - (n * embed)) (n * embed))

let feed_model (m : model) chunks =
  let lens = Array.map List.length m.ids in
  let chunks = Array.mapi (fun s c -> fit lens.(s) c) chunks in
  let n = Array.map List.length chunks in
  let width = max 1 (Array.fold_left max 0 n) in
  let any f = Array.exists Fun.id (Array.init sequences f) in
  let fed = any (fun s -> n.(s) > 0) in
  cover "a lane of padding beside a fed lane" (fed && Array.mem 0 n);
  cover "a call of padding alone" (not fed);
  cover "a chunk after earlier tokens"
    (any (fun s -> lens.(s) > 0 && n.(s) >= 2));
  cover "a sequence fed to its context"
    (any (fun s -> n.(s) > 0 && lens.(s) + n.(s) = context));
  cover "a sequence fed past a shared prefix"
    (any (fun s -> n.(s) > 0 && m.shared.(s)));
  Array.iteri (fun s c -> if c <> [] then append m s c) chunks;
  Array.concat
    (List.init sequences (fun s -> expected m s ~pad:(width - n.(s)) n.(s)))

(* One call over [d]'s pools, whose store holds [d]'s window. *)
let decode (d : decoder) index ids =
  let y, pools = call (layer ()) d.pools index (embed_ids ids) in
  d.pools <- pools;
  flat y

(* The index of tokens at [pos] writing [slots] through [d]'s table, which then
   is the table the call returns. *)
let made ?row (d : decoder) ~pos slots =
  let index, tables =
    Cache_index.make ?row ~pos:(matrix pos)
      [ (Any d.pools.store, matrix d.table.slot, matrix slots) ]
  in
  List.iter (fun t -> Array.blit (entries t) 0 d.table.slot 0 sequences) tables;
  index

let feed_system (d : decoder) chunks =
  let chunks =
    Array.mapi (fun s c -> Array.of_list (fit d.lens.(s) c)) chunks
  in
  let n = Array.map Array.length chunks in
  let width = max 1 (Array.fold_left max 0 n) in
  let pos =
    Array.init sequences (fun s ->
        let pad = width - n.(s) in
        Array.init width (fun i -> if i < pad then -1 else d.lens.(s) + i - pad))
  in
  let ids =
    Array.init sequences (fun s ->
        Array.append (Array.make (width - n.(s)) 0) chunks.(s))
  in
  let index =
    match d.table.layout with
    | Room -> Cache_index.lanes d.room (matrix pos)
    | Paged _ ->
        let slot p = if p < 0 then -1 else claim d.table in
        made d ~pos (Array.map (Array.map slot) pos)
  in
  Array.iteri (fun s k -> d.lens.(s) <- d.lens.(s) + k) n;
  decode d index ids

let lanes_model (m : model) (s, ids) =
  let len = List.length m.ids.(s) in
  let ids = fit len ids in
  cover "lanes of a sequence that holds earlier tokens" (len > 0);
  cover "several lanes of one sequence" (List.length ids >= 2);
  append m s ids;
  expected m s ~pad:0 (List.length ids)

let lanes_system (d : decoder) (s, ids) =
  let ids = Array.of_list (fit d.lens.(s) ids) in
  let n = Array.length ids in
  let pos = Array.init n (fun i -> [| d.lens.(s) + i |]) in
  let slots = Array.map (fun _ -> [| claim d.table |]) pos in
  d.lens.(s) <- d.lens.(s) + n;
  let index = made ~row:(int64s [| n |] (Array.make n s)) d ~pos slots in
  decode d index (Array.map (fun i -> [| i |]) ids)

let share_model (m : model) (src, dst) k =
  let k = min k (List.length m.ids.(src)) in
  share m.slots ~src ~dst k;
  m.ids.(dst) <- List.filteri (fun i _ -> i < k) m.ids.(src);
  m.whole.(dst) <- whole_feed m.window m.ids.(dst);
  m.shared.(src) <- true;
  m.shared.(dst) <- true

let share_system (d : decoder) (src, dst) k =
  let k = min k d.lens.(src) in
  share d.table ~src ~dst k;
  d.lens.(dst) <- k

(* Each slot holds what the whole feed of its sequence stores at the position it
   holds, a slot that holds no position is zero, and the decoder's table names
   the model's slots. *)
let stores_whole_feeds (m : model) (d : decoder) =
  let width = 2 * head_dim in
  let slots =
    match m.slots.layout with Room -> sequences * context | Paged _ -> pool
  in
  let keys = Array.make (slots * width) 0. in
  let values = Array.copy keys in
  Array.iteri
    (fun s ids ->
      let _, k, v = m.whole.(s) in
      List.iteri
        (fun j _ ->
          let slot = m.slots.slot.(s).(j) in
          Array.blit k (j * width) keys (slot * width) width;
          Array.blit v (j * width) values (slot * width) width)
        ids)
    m.ids;
  let near = array (float reassociation) in
  equal ~msg:"keys" near keys (flat d.pools.keys);
  equal ~msg:"values" near values (flat d.pools.values);
  equal ~msg:"tables" (array (array int)) m.slots.slot d.table.slot

let decoder = abstract ~invariant:stores_whole_feeds "d"
let id = Gen.int_range 0 (vocab - 1)
let sequence = Gen.int_range 0 (sequences - 1)

let window_gen =
  Gen.(frequency [ (1, constant None); (2, map Option.some (int_range 1 4)) ])

(* The key a property draws its values from. *)
let key_gen = Gen.int_range 0 1_000_000

let config =
  let layout =
    Gen.(
      one_of
        [
          constant Room;
          map
            (fun o -> Paged (Array.of_list o))
            (permutation (List.init pool Fun.id));
        ])
  in
  Gen.with_pp
    (fun ppf (layout, window) ->
      Format.fprintf ppf "%s, %a"
        (match layout with
        | Room -> "a room's lanes"
        | Paged o -> "paged " ^ ints (Array.to_list o))
        pp_window window)
    (Gen.pair layout window_gen)

let chunks =
  let size = Gen.(frequency [ (2, constant 0); (3, int_range 1 4) ]) in
  Gen.with_pp
    (fun ppf c ->
      Format.pp_print_string ppf
        (String.concat " | " (Array.to_list (Array.map ints c))))
    Gen.(array ~size:(constant sequences) (list ~size id))

let lane_tokens =
  Gen.with_pp
    (fun ppf (s, ids) -> Format.fprintf ppf "sequence %d: %s" s (ints ids))
    Gen.(pair sequence (list ~size:(int_range 1 3) id))

(* An empty sequence and one that holds tokens, over a table. *)
let empty_and_held =
  among (pair int int) decoder (fun (m : model) ->
      let held s = m.ids.(s) <> [] in
      if m.slots.layout = Room then []
      else
        List.concat_map
          (fun dst ->
            if held dst then []
            else
              List.filter_map
                (fun src -> if held src then Some (src, dst) else None)
                (List.init sequences Fun.id))
          (List.init sequences Fun.id))

let prefix = Gen.int_range 1 (context - 1)
let outputs = array (float reassociation)

let decoding =
  [
    command "start" (config @-> makes decoder) start_model start_system;
    command "feed"
      (decoder ^-> chunks @-> returns outputs)
      feed_model feed_system;
    command "lanes"
      ~pre:(fun (m : model) (s, _) ->
        m.slots.layout <> Room && List.length m.ids.(s) < context)
      (decoder ^-> lane_tokens @-> returns outputs)
      lanes_model lanes_system;
    command "share"
      (decoder ^-> empty_and_held ^-> prefix @-> returns unit)
      share_model share_system;
  ]

(* Law 2: a tree is its paths. A tree of draft tokens is verified in one call:
   token [i] continues token [parents.(i)], token 0 the cache. *)

let ancestors parents =
  let rec path i = if i < 0 then [] else i :: path parents.(i) in
  Array.init (Array.length parents) (fun i -> List.rev (path i))

let depths parents =
  Array.map (fun path -> List.length path - 1) (ancestors parents)

(* [sees.(i).(j)]: token [j] is token [i] or one of its ancestors. *)
let tree_sees parents =
  let n = Array.length parents in
  let paths = ancestors parents in
  Nx.create Nx.bool [| 1; n; n |]
    (Array.init (n * n) (fun t -> List.mem (t mod n) paths.(t / n)))

(* One sequence over a table of 12 columns whose slots are shuffled; draft
   tokens store at slots 12 and up, which no table names. *)
let draft_table = [| 7; 2; 11; 0; 5; 9; 1; 10; 3; 6; 4; 8 |]
let draft_slot i = 19 - i

(* The cache after a prefix of [p] tokens, with NaN in the slots of the columns
   past it: a tree must not read them, and sequential decoding writes them
   before it reads them. *)
let after_prefix ~window layer x p =
  let c =
    if p = 0 then cache ?reach:window 20
    else
      let index =
        index_at
          (positions ?reach:window ())
          ~pos:[| Array.init p Fun.id |]
          ~table:[| draft_table |]
      in
      snd
        (call layer (cache ?reach:window 20) index (Nx.slice [ A; R (0, p) ] x))
  in
  let nan = Nx.full Nx.float64 [| 1; 2; head_dim |] Float.nan in
  let poison t s = Nx.set [ Nx.R (s, s + 1) ] nan t in
  let unwritten = Array.sub draft_table p (12 - p) in
  {
    c with
    keys = Array.fold_left poison c.keys unwritten;
    values = Array.fold_left poison c.values unwritten;
  }

(* The outputs of [tokens] fed one by one from position [p] through [table]. *)
let sequential layer (c : _ Attention.Cache.t) table ~p tokens =
  let ys, _ =
    List.fold_left
      (fun (ys, (c, at)) x ->
        let index =
          index_at c.Attention.Cache.store ~pos:[| [| at |] |]
            ~table:[| table |]
        in
        let y, c = call layer c index x in
        (y :: ys, (c, at + 1)))
      ([], (c, p))
      tokens
  in
  List.rev ys

(* A tree of [parents] after a prefix of [p] tokens gives each token the output
   of decoding its path alone, read off each leaf's path; keeping the path to
   token [kept], the next token's output is the one after that path. *)
let law_draft (p, (parents, kept), window, key) =
  let n = Array.length parents in
  let children i =
    Array.fold_left (fun k q -> if q = i then k + 1 else k) 0 parents
  in
  let chain = Array.for_all (fun i -> children i <= 1) (Array.init n Fun.id) in
  cover "one token" (n = 1);
  cover "a chain of several tokens" (n > 1 && chain);
  cover "a branching tree" (not chain);
  cover "keeping a token with children" (children kept > 0);
  cover "no prefix" (p = 0);
  cover "a window" (window <> None);
  cover "no window" (window = None);
  Nx.Rng.with_key (Nx.Rng.key key) @@ fun () ->
  let layer = layer () in
  let x = draw [| 1; max p 1; embed |] in
  let tokens = Array.init n (fun _ -> draw [| 1; 1; embed |]) in
  let bonus = draw [| 1; 1; embed |] in
  let c = after_prefix ~window layer x p in
  let depth = depths parents and paths = ancestors parents in
  let index =
    tree_at c.store ~sees:(tree_sees parents)
      ~pos:[| Array.map (fun d -> p + d) depth |]
      ~table:[| draft_table |]
      ~slots:[| Array.init n draft_slot |]
  in
  let y, c' =
    call layer c index (Nx.concatenate ~axis:1 (Array.to_list tokens))
  in
  let along path = List.map (fun j -> tokens.(j)) path in
  Array.iteri
    (fun leaf path ->
      if children leaf = 0 then
        List.iter2
          (fun j alone ->
            close
              ~msg:(Printf.sprintf "token %d is its path decoded alone" j)
              alone
              (Nx.slice [ A; R (j, j + 1) ] y))
          path
          (sequential layer c draft_table ~p (along path)))
    paths;
  (* Keeping a path names its slots at the columns of its positions. *)
  let table = Array.copy draft_table in
  List.iteri (fun d j -> table.(p + d) <- draft_slot j) paths.(kept);
  let next = p + depth.(kept) + 1 in
  let y_next, _ =
    call layer c'
      (index_at c'.store ~pos:[| [| next |] |] ~table:[| table |])
      bonus
  in
  let expected =
    List.nth
      (sequential layer c draft_table ~p (along paths.(kept) @ [ bonus ]))
      (depth.(kept) + 1)
  in
  close ~msg:"after keeping a path, the next token follows it" expected y_next

(* Token [i > 0] continues a token before it; one token a quarter of the
   time. *)
let tree_gen =
  Gen.(
    let* n = frequency [ (1, constant 1); (3, int_range 2 6) ] in
    let+ picks = list ~size:(constant n) (int_range 0 1000) in
    let picks = Array.of_list picks in
    ( Array.init n (fun i -> if i = 0 then -1 else picks.(i) mod i),
      picks.(0) mod n ))

let draft_gen =
  Gen.with_pp
    (fun ppf (p, (parents, kept), window, key) ->
      Format.fprintf ppf "prefix %d, parents [%s], kept %d, %a, key %d" p
        (ints (Array.to_list parents))
        kept pp_window window key)
    Gen.(quad (int_range 0 4) tree_gen window_gen key_gen)

(* Law 3: packing is invariant. Two lanes of 9 tokens, each holding up to three
   sequences of up to three tokens. *)
let law_packing (lanes, window, key) =
  let lens = Array.of_list (List.map Array.of_list lanes) in
  let sum = Array.fold_left ( + ) 0 in
  cover "several sequences in a lane"
    (Array.exists (fun l -> Array.length l > 1) lens);
  cover "an empty sequence" (Array.exists (Array.mem 0) lens);
  cover "a one-token sequence" (Array.exists (Array.mem 1) lens);
  cover "a lane of padding" (Array.exists (fun l -> sum l = 0) lens);
  cover "a window" (window <> None);
  cover "no window" (window = None);
  Nx.Rng.with_key (Nx.Rng.key key) @@ fun () ->
  let layer = layer () in
  let x = draw [| 2; 9; embed |] in
  let index, room = Cache_index.packed (matrix (packed_pos ~seq:9 lens)) in
  let y, _ = call layer (make_cache ?reach:window room) index x in
  Array.iteri
    (fun b lens ->
      let at = ref (9 - sum lens) in
      Array.iter
        (fun n ->
          if n > 0 then begin
            let part t = Nx.slice [ R (b, b + 1); R (!at, !at + n) ] t in
            close
              ~msg:(Printf.sprintf "lane %d, the sequence at %d" b !at)
              (whole_pass ?window layer (part x))
              (part y)
          end;
          at := !at + n)
        lens)
    lens

let packing_gen =
  let lens = Gen.(list ~size:(int_range 0 3) (int_range 0 3)) in
  Gen.with_pp
    (fun ppf (lanes, window, key) ->
      Format.fprintf ppf "%s, %a, key %d"
        (String.concat " | " (List.map ints lanes))
        pp_window window key)
    Gen.(triple (list ~size:(constant 2) lens) window_gen key_gen)

(* Law 4: the whole-sequence pass is the cached pass. Lanes of [seq] tokens over
   a whole index, and over a room of [seq + extra] positions a lane and a fresh
   cache. Lanes of [lens] tokens padded on the left to [seq] give over a packed
   index what they give over the room. *)
let law_whole (seq, lens, extra, key) =
  let batch = Array.length lens in
  cover "a lane of padding" (Array.mem 0 lens);
  cover "a padded lane" (Array.exists (fun n -> n > 0 && n < seq) lens);
  cover "one token" (seq = 1);
  Nx.Rng.with_key (Nx.Rng.key key) @@ fun () ->
  let p = layer () in
  let x = draw [| batch; seq; embed |] in
  let index, room = Cache_index.whole x in
  let c = make_cache room in
  let y, c' = call p c index x in
  close ~msg:"causal attention over each lane"
    (Attention.apply ~head_dim ~mask:Nx.causal ~rope:(rope ()) p x)
    y;
  satisfies ~msg:"the cache is returned as given" ~claim:"the given pools" pass
    (fun (c' : _ Attention.Cache.t) ->
      c'.keys == c.keys && c'.values == c.values)
    c';
  let room = lanes_room ~batch ~length:(seq + extra) in
  let over_room pos =
    fst (call p (make_cache room) (Cache_index.lanes room (matrix pos)) x)
  in
  close ~msg:"over a room and a fresh cache" y
    (over_room (Array.make batch (Array.init seq Fun.id)));
  let padded =
    Array.map
      (fun n ->
        Array.init seq (fun i -> if i < seq - n then -1 else i - seq + n))
      lens
  in
  let packed, room = Cache_index.packed (matrix padded) in
  close ~msg:"padded lanes, packed and over a room"
    (fst (call p (make_cache room) packed x))
    (over_room padded)

let whole_gen =
  Gen.with_pp
    (fun ppf (seq, lens, extra, key) ->
      Format.fprintf ppf "seq %d, lens [%s], length seq + %d, key %d" seq
        (ints (Array.to_list lens))
        extra key)
    Gen.(
      let* longest = int_range 0 4 in
      let* others = list ~size:(int_range 0 2) (int_range 0 longest) in
      let* extra = int_range 0 2 in
      let+ key = key_gen in
      (max 1 longest, Array.of_list (longest :: others), extra, key))

(* Law 5: one tensor per cache leaf. Two blocks' caches hold one pool of a
   two-token prefix in a room's lane, donated to one compiled step: each block
   reads the prefix as it was and writes its own token at slot 2. *)
let test_one_tensor_per_leaf () =
  Compiled.here ();
  Nx.Rng.with_key (Nx.Rng.key 44) @@ fun () ->
  let blocks = [ layer (); make_layer 2 ] in
  let x = draw [| 1; 3; embed |] in
  let room = lanes_room ~batch:1 ~length:4 in
  let _, c =
    call (layer ()) (make_cache room)
      (Cache_index.lanes room (matrix [| [| 0; 1 |] |]))
      (Nx.slice [ A; R (0, 2) ] x)
  in
  let index = Cache_index.lanes room (matrix [| [| 2 |] |]) in
  let next = Nx.slice [ A; R (2, 3) ] x in
  let eager = List.map (fun p -> call p c index next) blocks in
  let caches = Nx.Ptree.list cache_tree in
  let step =
    Rune.jit
      Nx.Ptree.(caches @-> returns (list (pair tensor cache_tree)))
      (List.map2 (fun p c -> call p c index next) blocks)
  in
  let compiled = step (Nx.Ptree.donate caches [ c; c ]) in
  List.iteri
    (fun i ((y, (c : _ Attention.Cache.t)), (y', (c' : _ Attention.Cache.t))) ->
      let msg what = Printf.sprintf "block %d, %s" i what in
      close ~msg:(msg "outputs") y y';
      close ~msg:(msg "keys") c.keys c'.keys;
      close ~msg:(msg "values") c.values c'.values)
    (List.combine eager compiled)

(* Cache.make *)

let test_make_zeros () =
  let c = cache ~reach:3 3 in
  let zeros = Array.make 12 0. in
  let pool = pair (array int) (array float_exact) in
  equal ~msg:"keys" pool ([| 3; 2; 2 |], zeros) (Nx.shape c.keys, flat c.keys);
  equal ~msg:"values" pool
    ([| 3; 2; 2 |], zeros)
    (Nx.shape c.values, flat c.values);
  satisfies ~msg:"the store" ~claim:"the store given" pass
    (fun (c : _ Attention.Cache.t) -> c.store = positions ~reach:3 ())
    c

let two_devices =
  fixture (fun () ->
      Nx.devices
        (List.init 2 (fun i ->
             Result.get_ok (Rig.software (Printf.sprintf "kaun-cache-%d" i)))))

(* The role a cache declares places it cut along its heads, axis 1; without one
   it lies where the room does. *)
let test_make_at () =
  let module Two = (val two_devices ()) in
  let room =
    Cache_index.room
      ~cut:(fun `Heads ~axis -> Two.split ~axis)
      Two.on
      (Counts (fun _ -> 4))
  in
  let make ?cut () =
    Attention.Cache.make ?cut ~kv_heads:2 ~head_dim room Nx.float64
      (positions ())
  in
  let placement =
    Testable.make ~pp:Nx.Placement.pp ~equal:(fun a b -> Nx.Placement.equal a b)
  in
  let cut = make ~cut:`Heads () and whole = make () in
  equal ~msg:"keys" placement (Two.split ~axis:1) (Nx.placement cut.keys);
  equal ~msg:"values" placement (Two.split ~axis:1) (Nx.placement cut.values);
  equal ~msg:"without a cut" placement Two.on (Nx.placement whole.keys)

let test_make_no_slot () =
  equal (array int) [| 0; 2; 2 |] (Nx.shape (cache 0).keys)

let make_refusals =
  let store ?(reach = None) ?(every = 1) ?(context = 4) () =
    Cache_index.Positions { reach; every; context }
  in
  [
    ("a count of -1", -1, 2, 2, store ());
    ("kv_heads 0", 4, 0, 2, store ());
    ("head_dim 0", 4, 2, 0, store ());
    ("a reach of 0", 4, 2, 2, store ~reach:(Some 0) ());
    ("blocks of 0 positions", 4, 2, 2, store ~every:0 ());
    ("a context of 0", 4, 2, 2, store ~context:0 ());
  ]

(* The dimensions are Cache.make's to check, the room and the store the pools'
   ({!Cache_index.pool}). *)
let test_make_raises (_, slots, kv_heads, head_dim, store) =
  let sub =
    if kv_heads <= 0 || head_dim <= 0 then "Attention.Cache.make"
    else "Cache_index.pool"
  in
  raises_match (Exn.invalid_arg ~sub) (fun () ->
      Attention.Cache.make ~kv_heads ~head_dim (room slots) Nx.float64 store)

(* Cache.walk *)

let paths s x =
  List.rev
    (Nx.Ptree.fold s
       (fun path _ acc -> Nx.Ptree.Path.to_string path :: acc)
       x [])

let test_walk_paths () =
  equal ~msg:"one cache" (list string) [ "keys"; "values" ]
    (paths cache_tree (cache 2));
  equal ~msg:"a decoder's caches" (list string)
    [ "0.keys"; "0.values"; "1.keys"; "1.values" ]
    (paths (Nx.Ptree.list cache_tree) [ cache 2; cache 2 ])

(* The walk reports the store as a pool's walk does: Cache_index.leaves gives
   each pool of a decoder's caches its cache's store, and an entry's bytes,
   [kv_heads * head_dim] float64s. *)
let test_walk_reports_store () =
  let stores = [ positions ~reach:3 (); positions () ] in
  let caches =
    List.map
      (fun store ->
        Attention.Cache.make ~kv_heads:2 ~head_dim (room 0) Nx.float64 store)
      stores
  in
  let leaf =
    Testable.make
      ~pp:(fun ppf (l : Cache_index.leaf) ->
        match l.store with
        | Cache_index.Any (Positions { reach; _ }) ->
            Format.fprintf ppf "reach %s, %d bytes"
              (Option.fold ~none:"None" ~some:string_of_int reach)
              l.bytes
        | Any Sequence -> Format.fprintf ppf "Sequence, %d bytes" l.bytes)
      ~equal:( = )
  in
  let expected =
    List.concat_map
      (fun s ->
        let l = { Cache_index.store = Any s; bytes = 2 * head_dim * 8 } in
        [ l; l ])
      stores
  in
  equal (list leaf) expected
    (Cache_index.leaves (Nx.Ptree.list cache_tree) caches)

(* Cache.attend *)

(* Queries, keys and values of two lanes of three tokens, and a cache of [slots]
   drawn slots. *)
let attend_inputs ?reach ?(slots = 8) () =
  Nx.Rng.with_key (Nx.Rng.key 45) @@ fun () ->
  let q = draw [| 2; 4; 3; head_dim |] in
  let kv () = draw [| 2; 2; 3; head_dim |] in
  let pool () = draw [| slots; 2; head_dim |] in
  let k = kv () in
  (q, k, kv (), pools ?reach (pool ()) (pool ()))

let bits t = Array.map Int64.bits_of_float (flat t)

(* Lane 0 holds three tokens, lane 1 two after one of padding, in a room of 4
   positions a lane. *)
let laned () = lanes_at ~length:4 [| [| 0; 1; 2 |]; [| -1; 0; 1 |] |]

(* Attention of [q] over what Cache_index.extend reads of [index] under its
   [sees], the keys each token sees. *)
let over_sees ?scale ?sinks index q k v (c : _ Attention.Cache.t) =
  let seen t entries =
    let seen, sees, p =
      Cache_index.extend index
        { Cache_index.store = c.store; entries }
        (Nx.swapaxes 1 2 t)
    in
    (Nx.swapaxes 1 2 seen, sees, p.entries)
  in
  let k, sees, keys = seen k c.keys in
  let v, _, values = seen v c.values in
  let m =
    Nx.reshape [| Nx.dim 0 sees; 1; Nx.dim 1 sees; Nx.dim 2 sees |] sees
  in
  ( Attention.attend ~mask:(fun _ -> m) ?scale ?sinks q (Nx.Dense { k; v }),
    keys,
    values )

let test_attend_whole () =
  let q, k, v, c = attend_inputs () in
  let y, c' = Attention.Cache.attend c (whole_index ~batch:2 ~seq:3) q k v in
  close ~msg:"causal attention over the call's tokens"
    (Attention.attend ~mask:Nx.causal q (Nx.Dense { k; v }))
    y;
  satisfies ~msg:"the cache" ~claim:"the given pools" pass
    (fun (c' : _ Attention.Cache.t) ->
      c'.keys == c.keys && c'.values == c.values)
    c'

(* Over a room's lanes, under each reach, with a scale and sinks. *)
let test_attend_room reach =
  let q, k, v, c = attend_inputs ?reach () in
  let sinks = Nx.create Nx.float64 [| 4 |] [| -1.5; 0.25; 2.0; 0.75 |] in
  let index = laned () in
  let y, c' = Attention.Cache.attend ~scale:0.9 ~sinks c index q k v in
  let expected, keys, values = over_sees ~scale:0.9 ~sinks index q k v c in
  equal ~msg:"keys written" (array int64) (bits keys) (bits c'.keys);
  equal ~msg:"values written" (array int64) (bits values) (bits c'.values);
  close ~msg:"the attention over the keys each token sees" expected y

let reach_cases = [ None; Some 1; Some 2 ]

(* Through a store in blocks of 2 positions, a call attends as Cache_index reads
   the index in blocks: a token sees a block once it closes. The table's tokens
   that close a block write slots 1 and 2; the others name slots that no write
   reaches. *)
let test_attend_blocks (name, index_of) reach =
  let q, k, v, c = attend_inputs ~slots:4 () in
  let c = { c with store = Positions { reach; every = 2; context = 64 } } in
  let index = index_of c.store in
  let y, c' = Attention.Cache.attend c index q k v in
  let expected, keys, values = over_sees index q k v c in
  equal ~msg:(name ^ ": keys written") (array int64) (bits keys) (bits c'.keys);
  equal
    ~msg:(name ^ ": values written")
    (array int64) (bits values) (bits c'.values);
  close
    ~msg:(name ^ ": the attention over the blocks each token sees")
    expected y

let block_cases =
  let table store =
    fst
      (Cache_index.make
         ~pos:(matrix [| [| 0; 1; 2 |]; [| -1; 0; 1 |] |])
         [
           ( Any store,
             matrix [| [| -1; -1 |]; [| -1; -1 |] |],
             matrix [| [| 0; 1; 3 |]; [| 3; 3; 2 |] |] );
         ])
  in
  List.concat_map
    (fun index -> List.map (fun reach -> (index, reach)) reach_cases)
    [
      ("a room's lanes", fun _ -> laned ());
      ("a table", table);
      ("a whole index", fun _ -> whole_index ~batch:2 ~seq:3);
    ]

(* With [only] a token attends over the positions it names that it sees, a
   position as often as it names it: as a lane of one query over the keys at
   those positions, those it does not see hidden. Over a table, or over a whole
   index, whose position [p] is the lane's token [p]. *)
let law_only (whole, empty, reach, only, key) =
  let n = Nx.dim 2 only in
  let named = Array.map Int64.to_int (Nx.to_array only) in
  let width = if whole then 3 else 6 in
  cover "a whole index" whole;
  cover "a lane of padding alone" empty;
  cover "a reach" (reach <> None);
  cover "a position below -1" (Array.exists (fun q -> q < -1) named);
  cover "a position past the width" (Array.exists (fun q -> q >= width) named);
  cover "a position named twice"
    (List.exists
       (fun t ->
         let token =
           List.filter
             (fun q -> q >= 0)
             (Array.to_list (Array.sub named (t * n) n))
         in
         List.length (List.sort_uniq compare token) < List.length token)
       (List.init 6 Fun.id));
  cover "a position after the token's" (Array.exists (fun q -> q >= 2) named);
  Nx.Rng.with_key (Nx.Rng.key key) @@ fun () ->
  let q = draw [| 2; 4; 3; head_dim |] in
  let k = draw [| 2; 2; 3; head_dim |] and v = draw [| 2; 2; 3; head_dim |] in
  (* Over a table lane 0 holds 2 tokens after one of padding, or padding alone;
     lane 1 three. *)
  let index, c, pos =
    if whole then
      ( whole_index ~batch:2 ~seq:3,
        cache ?reach 0,
        [| [| 0; 1; 2 |]; [| 0; 1; 2 |] |] )
    else
      let pos =
        [|
          (if empty then [| -1; -1; -1 |] else [| -1; 3; 4 |]); [| 1; 2; 3 |];
        |]
      in
      ( index_at (positions ?reach ()) ~pos
          ~table:[| [| 0; 1; 2; 3; 4; 5 |]; [| 6; 7; 8; 9; 10; 11 |] |],
        pools ?reach (draw [| 12; 2; head_dim |]) (draw [| 12; 2; head_dim |]),
        pos )
  in
  let y, c' = Attention.Cache.attend ~only c index q k v in
  (* The keys by position: the pools written, or over a whole index the call's
     own. A position the token does not see reads any key: the mask hides it. *)
  let key_at b p pool t =
    if whole then
      let token = min 2 p in
      Nx.slice [ I b; A; R (token, token + 1) ] t
    else
      let slot = (b * 6) + min p 5 in
      Nx.swapaxes 0 1 (Nx.slice [ R (slot, slot + 1) ] pool)
  in
  let token b i =
    let p = pos.(b).(i) in
    let chosen = Array.sub named (((b * 3) + i) * n) n in
    let sees qp =
      qp >= 0 && p >= 0 && qp <= p
      && match reach with Some w -> p - qp < w | None -> true
    in
    let rows pool t =
      Nx.concatenate ~axis:1
        (Array.to_list
           (Array.map (fun qp -> key_at b (max qp 0) pool t) chosen))
    in
    let ks = Nx.reshape [| 1; 2; n; head_dim |] (rows c'.keys k) in
    let vs = Nx.reshape [| 1; 2; n; head_dim |] (rows c'.values v) in
    let m = Nx.create Nx.bool [| 1; 1; 1; n |] (Array.map sees chosen) in
    Attention.attend
      ~mask:(fun _ -> m)
      (Nx.slice [ R (b, b + 1); A; R (i, i + 1) ] q)
      (Nx.Dense { k = ks; v = vs })
  in
  let expected =
    Nx.concatenate ~axis:0
      (List.init 2 (fun b -> Nx.concatenate ~axis:2 (List.init 3 (token b))))
  in
  close expected y

let only_gen =
  Gen.with_pp
    (fun ppf (whole, empty, reach, only, key) ->
      Format.fprintf ppf "%s%s, %a, only %s, key %d"
        (if whole then "whole" else "a table")
        (if empty then ", lane 0 of padding" else "")
        pp_window reach
        (ints (List.map Int64.to_int (Array.to_list (Nx.to_array only))))
        key)
    Gen.(
      let* whole = bool in
      let* empty =
        if whole then constant false
        else frequency [ (3, constant false); (1, constant true) ]
      in
      let* reach = window_gen in
      let* n = frequency [ (1, constant 1); (3, int_range 2 4) ] in
      let width = if whole then 3 else 6 in
      let* named = list ~size:(constant (6 * n)) (int_range (-2) (width + 1)) in
      let+ key = key_gen in
      (whole, empty, reach, int64s [| 2; 3; n |] (Array.of_list named), key))

let attend_refusals =
  let only shape = Nx.zeros Nx.int64 shape in
  let tree () =
    tree_at (positions ())
      ~sees:(Nx.ones Nx.bool [| 2; 3; 3 |])
      ~pos:[| [| 0; 1; 2 |]; [| 0; 1; 2 |] |]
      ~table:[| [| 0; 1; 2 |]; [| 3; 4; 5 |] |]
      ~slots:[| [| 4; 5; 6 |]; [| 7; 0; 1 |] |]
  in
  let table store =
    index_at store
      ~pos:[| [| 0; 1; 2 |]; [| -1; 0; 1 |] |]
      ~table:[| [| 0; 1; 2; 3 |]; [| 4; 5; 6; 7 |] |]
  in
  let store ?reach ?(every = 1) context =
    Cache_index.Positions { reach; every; context }
  in
  [
    ( "q of another shape",
      fun q k v c ->
        Attention.Cache.attend c (laned ()) (Nx.slice [ A; A; R (0, 2) ] q) k v
    );
    ( "k of another shape",
      fun q k v c ->
        Attention.Cache.attend c (laned ()) q (Nx.slice [ A; A; R (0, 2) ] k) v
    );
    ( "v of another shape",
      fun q k v c ->
        Attention.Cache.attend c (laned ()) q k (Nx.slice [ A; A; R (0, 2) ] v)
    );
    ( "3 query heads for 2 key-value heads",
      fun q k v c ->
        Attention.Cache.attend c (laned ()) (Nx.slice [ A; R (0, 3) ] q) k v );
    ( "pools of two axes",
      fun q k v (c : _ Attention.Cache.t) ->
        let two_axes t = Nx.reshape [| 8; 2 * head_dim |] t in
        Attention.Cache.attend
          { c with keys = two_axes c.keys; values = two_axes c.values }
          (laned ()) q k v );
    ( "pools of another room's slots",
      fun q k v c ->
        Attention.Cache.attend c
          (lanes_at ~length:3 [| [| 0; 1; 2 |]; [| -1; 0; 1 |] |])
          q k v );
    ( "a room wider than the store's context",
      fun q k v c ->
        Attention.Cache.attend { c with store = store 3 } (laned ()) q k v );
    ( "a whole index longer than the store's context",
      fun q k v c ->
        Attention.Cache.attend
          { c with store = store 2 }
          (whole_index ~batch:2 ~seq:3)
          q k v );
    ( "an index made for another store",
      fun q k v c ->
        Attention.Cache.attend c (table (positions ~reach:2 ())) q k v );
    ( "a store's reach of 0",
      fun q k v c ->
        Attention.Cache.attend
          { c with store = store ~reach:0 8 }
          (laned ()) q k v );
    ( "a store in blocks of 0 positions",
      fun q k v c ->
        Attention.Cache.attend
          { c with store = store ~every:0 8 }
          (whole_index ~batch:2 ~seq:3)
          q k v );
    ( "a store's context of 0",
      fun q k v c ->
        Attention.Cache.attend { c with store = store 0 } (laned ()) q k v );
    ( "a table that lacks the store's blocks",
      fun q k v c ->
        Attention.Cache.attend
          { c with store = store ~every:2 64 }
          (table (positions ()))
          q k v );
    ( "only of another shape",
      fun q k v c ->
        Attention.Cache.attend ~only:(only [| 2; 3 |]) c (laned ()) q k v );
    ( "only in a tree",
      fun q k v c ->
        Attention.Cache.attend ~only:(only [| 2; 3; 1 |]) c (tree ()) q k v );
    ( "only on a packed index",
      fun q k v c ->
        Attention.Cache.attend
          ~only:(only [| 2; 3; 1 |])
          c
          (packed_index [| [| 0; 0; 1 |]; [| 0; 1; 2 |] |])
          q k v );
  ]

let test_attend_raises (_, f) =
  let q, k, v, c = attend_inputs () in
  raises_match (Exn.invalid_arg ~sub:"Attention.Cache.attend") (fun () ->
      f q k v c)

(* cached *)

let test_cached_functional () =
  Nx.Rng.with_key (Nx.Rng.key 46) @@ fun () ->
  let pool () = draw [| 4; 2; head_dim |] in
  let c = pools (pool ()) (pool ()) in
  let keys = flat c.keys and values = flat c.values in
  ignore
    (call (layer ()) c
       (lanes_at ~length:4 [| [| 0; 1 |] |])
       (draw [| 1; 2; embed |]));
  equal ~msg:"keys" (array float_exact) keys (flat c.keys);
  equal ~msg:"values" (array float_exact) values (flat c.values)

(* Under a window of [w] a token of 6 sees the last [w] positions at or before
   its own: the band of a captured mask. *)
let window_cases = [ 1; 3; 6; max_int ]

let test_cached_window w =
  Nx.Rng.with_key (Nx.Rng.key 47) @@ fun () ->
  let p = layer () in
  let x = draw [| 1; 6; embed |] in
  let band =
    Nx.create Nx.bool [| 6; 6 |]
      (Array.init 36 (fun t ->
           let i = t / 6 and j = t mod 6 in
           j <= i && j > i - w))
  in
  close
    (Attention.apply ~head_dim ~mask:(fun _ -> band) ~rope:(rope ()) p x)
    (whole_pass ~window:w p x)

(* Lane 0 holds one token after two padded ones. *)
let padded_pos = [| [| -1; -1; 0 |]; [| 0; 1; 2 |] |]

let padded_cases =
  [
    ("over a packed index", fun () -> packed_index padded_pos);
    ("over a room's lanes", fun () -> lanes_at ~length:4 padded_pos);
    ( "through a table",
      fun () ->
        index_at (positions ()) ~pos:padded_pos
          ~table:[| [| 0; 1; 2; 3 |]; [| 4; 5; 6; 7 |] |] );
  ]

let test_cached_padded (_, index) =
  Nx.Rng.with_key (Nx.Rng.key 48) @@ fun () ->
  let p = layer () in
  let y, _ = call p (cache 8) (index ()) (draw [| 2; 3; embed |]) in
  let padded = padded_output p in
  equal (array float_exact)
    (Array.append padded padded)
    (flat (Nx.slice [ R (0, 1); R (0, 2) ] y))

(* A hole, an unallocated column or one naming a slot outside the pool, that a
   token may see is no key: the outputs are attention over the columns the token
   sees, without the hole, from the keys Cache_index.extend reads. *)
let test_cached_hole () =
  Compiled.here ();
  Nx.Rng.with_key (Nx.Rng.key 61) @@ fun () ->
  let p = layer () in
  let x = draw [| 1; 2; embed |] in
  let pool () = draw [| 6; 2; head_dim |] in
  let c = pools (pool ()) (pool ()) in
  let table = [| 4; -1; 99; 5; 1 |] in
  let index = index_at c.store ~pos:[| [| 0; 3 |] |] ~table:[| table |] in
  let pos = Cache_index.positions index in
  let q = Rope.apply (rope ()) ~pos (Attention.split ~head_dim p.q x) in
  let k = Rope.apply (rope ()) ~pos (Attention.split ~head_dim p.k x) in
  let v = Attention.split ~head_dim p.v x in
  let read t entries =
    let seen, sees, _ =
      Cache_index.extend index
        { Cache_index.store = c.store; entries }
        (Nx.swapaxes 1 2 t)
    in
    (Nx.swapaxes 1 2 seen, sees)
  in
  let keys, sees = read k c.keys and values, _ = read v c.values in
  let allocated =
    Nx.create Nx.bool [| 1; 1; 1; 5 |]
      (Array.map (fun t -> t >= 0 && t < 6) table)
  in
  let mask = Nx.logical_and allocated (Nx.reshape [| 1; 1; 2; 5 |] sees) in
  let expected =
    Attention.merge p.out
      (Attention.attend
         ~mask:(fun _ -> mask)
         q
         (Nx.Dense { k = keys; v = values }))
  in
  close ~msg:"eager" expected (fst (call p c index x));
  let compiled =
    Rune.jit Nx.Ptree.(step_tree @-> returns step_tree) (step_of p)
  in
  close ~msg:"compiled" expected (compiled { x; index; c }).x

(* A tree's token that stores nothing, at [-1] or outside the pool, is seen by
   no token, itself included: the outputs are those of the tree whose [sees]
   hides it from every token. *)
let test_cached_draft_storing_nothing () =
  Compiled.here ();
  Nx.Rng.with_key (Nx.Rng.key 62) @@ fun () ->
  let p = layer () in
  let c = after_prefix ~window:None p (draw [| 1; 3; embed |]) 3 in
  let x = draw [| 1; 3; embed |] in
  let chain = tree_sees [| -1; 0; 1 |] in
  let unseen =
    Nx.logical_and chain
      (Nx.create Nx.bool [| 1; 1; 3 |] [| true; false; true |])
  in
  let draft slot sees =
    tree_at c.store ~sees
      ~pos:[| [| 3; 4; 5 |] |]
      ~table:[| draft_table |]
      ~slots:[| [| 12; slot; 14 |] |]
  in
  let compiled =
    Rune.jit Nx.Ptree.(step_tree @-> returns step_tree) (step_of p)
  in
  List.iter
    (fun slot ->
      let msg what = Printf.sprintf "slot %d, %s" slot what in
      let expected, _ = call p c (draft 13 unseen) x in
      close ~msg:(msg "eager") expected (fst (call p c (draft slot chain) x));
      close ~msg:(msg "compiled") expected
        (compiled { x; index = draft slot chain; c }).x)
    [ -1; 99 ]

(* Two lanes of three tokens over tables of six columns and a pool of 24 slots.
   Lane [b]'s table names slots [8b] to [8b + 7] in some order, with holes
   ([-1]) and slots outside the pool; in a tree, token [i] of lane [b] stores at
   slot [16 + 4b + i], or at [-1] or outside the pool. *)
type paged = {
  index : Nx.host Cache_index.t;
  table : int array array;
  pos : int array array;
  window : int option;
  draft : int array array option;
  key : int;
}

(* The index of [s] for a cache within [window]. *)
let paged_index ~window ~table ~pos ~draft ~sees =
  let store = positions ?reach:window () in
  match (draft, sees) with
  | Some slots, Some sees -> tree_at store ~sees ~pos ~table ~slots
  | _ -> index_at store ~pos ~table

let paged_width = 6
and paged_slots = 24

let pp_paged ppf (s : paged) =
  let lanes a =
    String.concat " | "
      (Array.to_list (Array.map (fun a -> ints (Array.to_list a)) a))
  in
  Format.fprintf ppf "table %s pos %s %a draft %s key %d" (lanes s.table)
    (lanes s.pos) pp_window s.window
    (Option.fold ~none:"none" ~some:lanes s.draft)
    s.key

(* Sequence [b]'s table: slots [8b] to [8b + 7] in some order, with holes. *)
let lane_table b =
  let open Gen in
  let* order = permutation (List.init 8 (fun i -> (8 * b) + i)) in
  let+ entries =
    list ~size:(constant paged_width)
      (frequency [ (6, constant false); (2, constant true); (1, bool) ])
  in
  let order = Array.of_list order in
  Array.of_list
    (List.mapi
       (fun j bad ->
         if not bad then order.(j) else if j mod 2 = 0 then -1 else 99)
       entries)

let window_of has_window =
  Gen.(if has_window then map Option.some (int_range 1 4) else constant None)

let paged_of ~window ~drafted =
  let open Gen in
  let* t0 = lane_table 0 in
  let* t1 = lane_table 1 in
  let* key = key_gen in
  let+ pos, draft, sees =
    if not drafted then
      (* [n] tokens from [p0], padded on the left, within the table. *)
      let lane =
        let* n = frequency [ (1, constant 0); (6, int_range 1 3) ] in
        let+ p0 = int_range 0 (paged_width - max n 1) in
        Array.init 3 (fun i -> if i < 3 - n then -1 else p0 + i - (3 - n))
      in
      let+ l0 = lane and+ l1 = lane in
      ([| l0; l1 |], None, None)
    else
      (* A tree of three tokens from the lane's least position [p0], or of two
         after a token of padding, within the table. *)
      let lane b =
        let* p0 = int_range 0 (paged_width - 3) in
        let* p2 = int_range 0 1 in
        let* padded = frequency [ (3, constant false); (1, constant true) ] in
        let parents = if padded then [| -1; -1; 1 |] else [| -1; 0; p2 |] in
        let+ slots =
          list ~size:(constant 3)
            (frequency [ (4, constant true); (1, constant false); (1, bool) ])
        in
        let slots =
          Array.of_list
            (List.mapi
               (fun i ok ->
                 if ok then 16 + (4 * b) + i else if i = 1 then -1 else 99)
               slots)
        in
        let pos = Array.map (fun d -> p0 + d) (depths parents) in
        if padded then pos.(0) <- -1;
        (pos, slots, parents)
      in
      let+ p0, s0, a0 = lane 0 and+ p1, s1, a1 = lane 1 in
      let sees = Nx.concatenate ~axis:0 [ tree_sees a0; tree_sees a1 ] in
      ([| p0; p1 |], Some [| s0; s1 |], Some sees)
  in
  let table = [| t0; t1 |] in
  let index = paged_index ~window ~table ~pos ~draft ~sees in
  { index; table; pos; window; draft; key }

let paged_gen =
  Gen.(
    let* window = bind bool window_of in
    let* drafted = bool in
    paged_of ~window ~drafted)

(* The pages the .mli states for [s], a row per lane: the lane's table at each
   column that no rule hides, the tree's slots after it. *)
let expected_pages (s : paged) =
  Array.init 2 (fun b ->
      let real = List.filter (fun p -> p >= 0) (Array.to_list s.pos.(b)) in
      let last = List.fold_left max (-1) real in
      let least = List.fold_left min max_int real in
      let upto = if s.draft = None then last else min (least - 1) last in
      let below j =
        match s.window with Some w -> j <= least - w | None -> false
      in
      let table =
        Array.mapi
          (fun j t -> if j > upto || below j then -1 else t)
          s.table.(b)
      in
      match s.draft with
      | None -> table
      | Some slots ->
          Array.append table
            (Array.mapi
               (fun i slot -> if s.pos.(b).(i) >= 0 then slot else -1)
               slots.(b)))

(* Whether a token of [s] may see a hole: a column its lane's pages keep whose
   table entry is unallocated or outside the pool. *)
let sees_a_hole ?(hole = fun t -> t < 0 || t >= paged_slots) (s : paged) =
  let allocated = Array.map (Array.map (fun _ -> 0)) s.table in
  let live = expected_pages { s with table = allocated } in
  Array.exists Fun.id
    (Array.init (2 * paged_width) (fun c ->
         let b = c / paged_width and j = c mod paged_width in
         live.(b).(j) = 0 && hole s.table.(b).(j)))

let paged_step =
  lazy
    (let step = step_of (layer ()) in
     (step, Rune.jit Nx.Ptree.(step_tree @-> returns step_tree) step))

(* Pools of [paged_slots] drawn slots, within [s]'s window. *)
let paged_pools (s : paged) =
  let pool () = draw [| paged_slots; 2; head_dim |] in
  let keys = pool () in
  pools ?reach:s.window keys (pool ())

(* A slot that no entry of the pages names is never read: NaN there changes no
   output, eager or compiled, and the compiled step gives eager's outputs. *)
let law_paged_reads (s : paged) =
  Compiled.here ();
  let outside t = t < 0 || t >= paged_slots in
  cover "a tree" (s.draft <> None);
  cover "a window" (s.window <> None);
  cover "a hole a token may see" (sees_a_hole s);
  cover "a tree's token that stores nothing"
    (Option.fold ~none:false
       ~some:(Array.exists (Array.exists outside))
       s.draft);
  Nx.Rng.with_key (Nx.Rng.key s.key) @@ fun () ->
  let step, compiled = Lazy.force paged_step in
  let read = Array.concat (Array.to_list (expected_pages s)) in
  let c = paged_pools s in
  let unread = Nx.full Nx.float64 [| 1; 2; head_dim |] Float.nan in
  let poison t =
    List.fold_left
      (fun t slot ->
        if Array.mem slot read then t
        else Nx.set [ Nx.R (slot, slot + 1) ] unread t)
      t
      (List.init paged_slots Fun.id)
  in
  let poisoned = { c with keys = poison c.keys; values = poison c.values } in
  let x = draw [| 2; 3; embed |] in
  let run f c = (f { x; index = s.index; c }).x in
  let eager = run step c in
  equal ~msg:"eager" (array float_exact) (flat eager) (flat (run step poisoned));
  let jitted = run compiled c in
  equal ~msg:"compiled" (array float_exact) (flat jitted)
    (flat (run compiled poisoned));
  close ~msg:"compiled = eager" eager jitted

(* Cache_index.extend's reads under its [sees] give the outputs of cached's read
   through the pages, holes, cells past the pool and tree tokens that store
   nothing included. *)
let law_paths_agree (s : paged) =
  let index = s.index in
  cover "a tree" (s.draft <> None);
  cover "a hole a token may see" (sees_a_hole s);
  cover "a cell past the pool a token may see"
    (sees_a_hole ~hole:(fun t -> t >= paged_slots) s);
  Nx.Rng.with_key (Nx.Rng.key s.key) @@ fun () ->
  let p = layer () in
  let c = paged_pools s in
  let x = draw [| 2; 3; embed |] in
  let pos = Cache_index.positions index in
  let q = Rope.apply (rope ()) ~pos (Attention.split ~head_dim p.q x) in
  let k = Rope.apply (rope ()) ~pos (Attention.split ~head_dim p.k x) in
  let v = Attention.split ~head_dim p.v x in
  let y, _, _ = over_sees index q k v c in
  close (Attention.merge p.out y) (fst (call p c index x))

(* With [only] a token attends over the positions it chose that it sees, a
   position as often as it chose it: as a lane of one query over those columns
   of its lane's row of Cache_index.extend's read, under its row of [sees]. Over
   a table, or over a whole index, whose columns are the lane's three tokens. *)
let law_selected ((s : paged), whole, columns) =
  let k = Nx.dim 2 columns in
  let chosen = Array.map Int64.to_int (Nx.to_array columns) in
  let twice =
    List.exists
      (fun t ->
        let token = Array.to_list (Array.sub chosen (t * k) k) in
        List.length (List.sort_uniq compare token) < k)
      (List.init 6 Fun.id)
  in
  cover "a window" (s.window <> None);
  cover "a position chosen twice" twice;
  cover "a whole index" whole;
  cover "a hole a token may see" ((not whole) && sees_a_hole s);
  let index = if whole then whole_index ~batch:2 ~seq:3 else s.index in
  Nx.Rng.with_key (Nx.Rng.key s.key) @@ fun () ->
  let p = layer () in
  let c = paged_pools s in
  let x = draw [| 2; 3; embed |] in
  let pos = Cache_index.positions index in
  let q = Rope.apply (rope ()) ~pos (Attention.split ~head_dim p.q x) in
  let k_new = Rope.apply (rope ()) ~pos (Attention.split ~head_dim p.k x) in
  let v = Attention.split ~head_dim p.v x in
  let read t entries =
    Cache_index.extend index
      { Cache_index.store = c.store; entries }
      (Nx.swapaxes 1 2 t)
  in
  let keys, sees, _ = read k_new c.keys and values, _, _ = read v c.values in
  let token b i =
    let at = int64s [| k |] (Array.sub chosen (((b * 3) + i) * k) k) in
    let row t =
      Nx.reshape [| 1; 2; k; head_dim |]
        (Nx.swapaxes 0 1 (Nx.take ~axis:0 at (Nx.slice [ I b ] t)))
    in
    let m =
      Nx.reshape [| 1; 1; 1; k |]
        (Nx.take ~axis:0 at (Nx.slice [ I b; I i ] sees))
    in
    Attention.attend
      ~mask:(fun _ -> m)
      (Nx.slice [ R (b, b + 1); A; R (i, i + 1) ] q)
      (Nx.Dense { k = row keys; v = row values })
  in
  let heads =
    Nx.concatenate ~axis:0
      (List.init 2 (fun b -> Nx.concatenate ~axis:2 (List.init 3 (token b))))
  in
  close (Attention.merge p.out heads) (fst (composed ~only:columns p c index x))

(* Choosing every position in order is no selection, a cell past the pool
   included. *)
let law_all_columns (s : paged) =
  let index = s.index in
  cover "a window" (s.window <> None);
  cover "a hole a token may see" (sees_a_hole s);
  cover "a cell past the pool a token may see"
    (sees_a_hole ~hole:(fun t -> t >= paged_slots) s);
  let every =
    int64s [| 2; 3; paged_width |]
      (Array.init (6 * paged_width) (fun t -> t mod paged_width))
  in
  Nx.Rng.with_key (Nx.Rng.key s.key) @@ fun () ->
  let p = layer () in
  let c = paged_pools s in
  let x = draw [| 2; 3; embed |] in
  let plain, c1 = composed p c index x in
  let selected, c2 = composed ~only:every p c index x in
  close ~msg:"outputs" plain selected;
  close ~msg:"keys" c1.keys c2.keys;
  close ~msg:"values" c1.values c2.values

let selected_gen =
  Gen.(
    let* window = bind bool window_of in
    let* s = paged_of ~window ~drafted:false in
    let* whole = frequency [ (3, constant false); (1, constant true) ] in
    let* k = frequency [ (1, constant 1); (3, int_range 2 4) ] in
    let width = if whole then 3 else paged_width in
    let+ columns = list ~size:(constant (6 * k)) (int_range 0 (width - 1)) in
    (s, whole, int64s [| 2; 3; k |] (Array.of_list columns)))

let pp_selected ppf ((s : paged), whole, columns) =
  Format.fprintf ppf "%a%s only %s" pp_paged s
    (if whole then ", over a whole index" else "")
    (ints (List.map Int64.to_int (Array.to_list (Nx.to_array columns))))

(* Steps of one form under Rune.vmap. The steps agree on everything an index's
   walk and a cache's report, so that they stack, the store's reach included,
   and draw each tensor apart: tokens, pools, positions, tables, tree slots and
   selections. *)
type form = Table | Draft | Selection | Lanes | Room | Whole | Packed

let form_name = function
  | Table -> "a table"
  | Draft -> "a tree"
  | Selection -> "a selection"
  | Lanes -> "one-token lanes"
  | Room -> "the lanes of a room"
  | Whole -> "a whole index"
  | Packed -> "a packed index"

type mapped = {
  form : form;
  window : int option;
  steps :
    (string * Nx.host Cache_index.t * Nx.host Nx.int64_t option * int) list;
}

let pp_mapped ppf m =
  Format.fprintf ppf "%s, %a: %s" (form_name m.form) pp_window m.window
    (String.concat " / " (List.map (fun (d, _, _, _) -> d) m.steps))

let table_step ~window ~drafted =
  Gen.map
    (fun (s : paged) -> (Format.asprintf "%a" pp_paged s, s.index, None, s.key))
    (paged_of ~window ~drafted)

(* Two positions chosen by each token of a table. *)
let selected_step ~window =
  Gen.(
    let+ d, index, _, key = table_step ~window ~drafted:false
    and+ columns = list ~size:(constant 12) (int_range 0 (paged_width - 1)) in
    ( Printf.sprintf "%s only %s" d (ints columns),
      index,
      Some (int64s [| 2; 3; 2 |] (Array.of_list columns)),
      key ))

(* Three lanes of one token over two sequences' tables, a lane of row [-1]
   padding; lane [l] of sequence [r] is at position [p0.(r) + l]. *)
let lanes_step ~window =
  Gen.(
    let+ t0 = lane_table 0
    and+ t1 = lane_table 1
    and+ rows = list ~size:(constant 3) (int_range (-1) 1)
    and+ p0 = list ~size:(constant 2) (int_range 0 3)
    and+ key = key_gen in
    let rows = Array.of_list rows and p0 = Array.of_list p0 in
    let table = [| t0; t1 |] in
    let pos =
      Array.mapi (fun l r -> [| (if r < 0 then -1 else p0.(r) + l) |]) rows
    in
    let slots =
      Array.mapi
        (fun l r -> [| (if r < 0 then -1 else table.(r).(pos.(l).(0))) |])
        rows
    in
    let index, _ =
      Cache_index.make ~row:(int64s [| 3 |] rows) ~pos:(matrix pos)
        [ (Any (positions ?reach:window ()), matrix table, matrix slots) ]
    in
    ( Format.asprintf "rows %s pos %s key %d"
        (ints (Array.to_list rows))
        (ints (Array.to_list (Array.map (fun p -> p.(0)) pos)))
        key,
      index,
      None,
      key ))

(* The two lanes of a room of [paged_width] positions, three tokens each: lane
   [b] holds the run of [n] positions from [start] after its padding. *)
let room_length = paged_width

let room_step =
  Gen.(
    let run =
      let* n = int_range 0 3 in
      let+ start = int_range 0 (room_length - n) in
      (start, n)
    in
    let+ r0 = run and+ r1 = run and+ key = key_gen in
    let runs = [| r0; r1 |] in
    let pos b i =
      let start, n = runs.(b) in
      if i < 3 - n then -1 else start + i - (3 - n)
    in
    ( Printf.sprintf "runs %d+%d %d+%d key %d" (fst r0) (snd r0) (fst r1)
        (snd r1) key,
      lanes_at ~length:room_length
        (Array.init 2 (fun b -> Array.init 3 (pos b))),
      None,
      key ))

(* Two lanes of three tokens. *)
let whole_step =
  Gen.map
    (fun key ->
      (Printf.sprintf "key %d" key, whole_index ~batch:2 ~seq:3, None, key))
    key_gen

(* Two lanes of three tokens, each holding up to two sequences after its
   padding. *)
let packed_step =
  Gen.(
    let lane =
      let* first = int_range 0 3 in
      let+ second = int_range 0 (3 - first) in
      [| first; second |]
    in
    let+ l0 = lane and+ l1 = lane and+ key = key_gen in
    ( Printf.sprintf "lens %s | %s key %d"
        (ints (Array.to_list l0))
        (ints (Array.to_list l1))
        key,
      packed_index (packed_pos ~seq:3 [| l0; l1 |]),
      None,
      key ))

let mapped_gen =
  let open Gen in
  let* form = of_list [ Table; Draft; Selection; Lanes; Room; Whole; Packed ] in
  let* window = window_gen in
  let* n = int_range 1 3 in
  let step =
    match form with
    | Table -> table_step ~window ~drafted:false
    | Draft -> table_step ~window ~drafted:true
    | Selection -> selected_step ~window
    | Lanes -> lanes_step ~window
    | Room -> room_step
    | Whole -> whole_step
    | Packed -> packed_step
  in
  let+ steps = list ~size:(constant n) step in
  { form; window; steps }

(* A step that chooses positions: [step] attending with [only]. *)
type selected = { step : step; only : Nx.host Nx.int64_t }

let selected_tree =
  Nx.Ptree.v (fun cur (s : selected) ->
      let open Nx.Ptree.Walk in
      let step = field cur "step" (structure step_tree) s.step in
      let only = field cur "only" tensor s.only in
      { step; only })

let selected_of p { step = { x; index; c }; only } =
  let y, c = composed ~only p c index x in
  { step = { x = y; index; c }; only }

(* Each of [steps] through [f], and [steps] stacked along a new leading axis
   through [Rune.vmap f], as [step]s. *)
let mapped tree f get steps =
  let lead t = Nx.reshape (Array.append [| 1 |] (Nx.shape t)) t in
  let stacked =
    match List.map (Nx.Ptree.map tree (fun _ t -> lead t)) steps with
    | [] -> invalid_arg "mapped: no step"
    | s :: rest ->
        List.fold_left
          (Nx.Ptree.map2 tree (fun _ a b -> Nx.concatenate ~axis:0 [ a; b ]))
          s rest
  in
  let alone = List.map (fun s -> get (f s)) steps in
  (alone, get (Rune.vmap Nx.Ptree.(tree @-> returns tree) f stacked))

(* [Rune.vmap] over steps of their own tokens, caches and indices, stacked along
   a new leading axis, is each step: its outputs and written pools. *)
let law_vmap (m : mapped) =
  let n = List.length m.steps in
  List.iter
    (fun f -> cover (form_name f) (m.form = f))
    [ Table; Draft; Selection; Lanes; Room; Whole; Packed ];
  cover "a window" (m.window <> None);
  cover "one step" (n = 1);
  cover "three steps" (n = 3);
  let p = layer () in
  let slots =
    match m.form with
    | Whole | Packed -> 0
    | Room -> 2 * room_length
    | _ -> paged_slots
  in
  let tokens =
    match m.form with Lanes -> [| 3; 1; embed |] | _ -> [| 2; 3; embed |]
  in
  let steps =
    List.map
      (fun (_, index, only, key) ->
        Nx.Rng.with_key (Nx.Rng.key key) @@ fun () ->
        let pool () = draw [| slots; 2; head_dim |] in
        let keys = pool () in
        let c = pools ?reach:m.window keys (pool ()) in
        ({ x = draw tokens; index; c }, only))
      m.steps
  in
  let alone, stacked =
    match m.form with
    | Selection ->
        let with_only (step, only) =
          match only with
          | Some only -> { step; only }
          | None -> invalid_arg "law_vmap: a selection without only"
        in
        mapped selected_tree (selected_of p)
          (fun s -> s.step)
          (List.map with_only steps)
    | _ -> mapped step_tree (step_of p) Fun.id (List.map fst steps)
  in
  List.iteri
    (fun i alone ->
      let at t = Nx.slice [ I i ] t in
      let msg what = Printf.sprintf "step %d, %s" i what in
      close ~msg:(msg "outputs") alone.x (at stacked.x);
      close ~msg:(msg "keys") alone.c.keys (at stacked.c.keys);
      close ~msg:(msg "values") alone.c.values (at stacked.c.values))
    alone

let test_cached_pieces () =
  Nx.Rng.with_key (Nx.Rng.key 49) @@ fun () ->
  let p = layer () in
  let x = draw [| 2; 3; embed |] in
  let exact ~msg (y, (c : _ Attention.Cache.t)) (y', (c' : _ Attention.Cache.t))
      =
    equal ~msg (array float_exact) (flat y) (flat y');
    equal ~msg:(msg ^ ", keys") (array float_exact) (flat c.keys) (flat c'.keys);
    equal ~msg:(msg ^ ", values") (array float_exact) (flat c.values)
      (flat c'.values)
  in
  let index = laned () in
  exact ~msg:"through a cache"
    (call p (cache ~reach:2 8) index x)
    (composed p (cache ~reach:2 8) index x);
  let whole = whole_index ~batch:2 ~seq:3 in
  exact ~msg:"over a whole index"
    (call p (cache 0) whole x)
    (composed p (cache 0) whole x)

(* Law 1 holds for the pieces composed with sinks and a score scale. *)
let test_cached_sinks_chunking () =
  Nx.Rng.with_key (Nx.Rng.key 53) @@ fun () ->
  let p = layer () in
  let sinks = Nx.create Nx.float64 [| 4 |] [| -1.5; 0.25; 2.0; 0.75 |] in
  let x = draw [| 1; 7; embed |] in
  let table = [| Array.init 8 Fun.id |] in
  let feed chunks =
    let _, ys, _ =
      List.fold_left
        (fun (at, ys, c) n ->
          let index =
            index_at (positions ~reach:3 ())
              ~pos:[| Array.init n (fun i -> at + i) |]
              ~table
          in
          let y, c =
            composed ~scale:0.9 ~sinks p c index
              (Nx.slice [ A; R (at, at + n) ] x)
          in
          (at + n, y :: ys, c))
        (0, [], cache ~reach:3 8)
        chunks
    in
    Nx.concatenate ~axis:1 (List.rev ys)
  in
  let index, room = Cache_index.whole x in
  let whole =
    fst (composed ~scale:0.9 ~sinks p (make_cache ~reach:3 room) index x)
  in
  close ~msg:"token by token" whole (feed [ 1; 1; 1; 1; 1; 1; 1 ]);
  close ~msg:"uneven chunks" whole (feed [ 3; 1; 2; 1 ])

(* A decode loop through one compiled step, its cache donated: token [i] at
   position [i], its slot taken from [order] as it comes and named in the table
   kept from the last call, the cache's store within [reaches.(i)] positions.
   Each step changes the position and the table; a store is a constant of its
   program, so each reach traces once. *)
let order = [| 3; 0; 4; 2; 1 |]
and reaches = [| Some 1; Some 3; None; Some 1; Some 3 |]

let test_cached_one_program () =
  Compiled.here ();
  Nx.Rng.with_key (Nx.Rng.key 24) @@ fun () ->
  let p = layer () in
  let x = draw [| 1; 5; embed |] in
  let traces = ref 0 in
  let step =
    Rune.jit
      Nx.Ptree.(step_tree @-> returns step_tree)
      (fun s ->
        incr traces;
        step_of p s)
  in
  (* A fresh pool is one zero broadcast over its shape, and each step returns
     storage. rune.mli compiles one variant per layout of the arguments, so the
     pools are copied to storage first, and every step takes one layout. *)
  let c = ref (Nx.Ptree.map cache_tree (fun _ t -> Nx.copy t) (cache 5)) in
  let table = ref (matrix [| Array.make 5 (-1) |]) in
  Array.iteri
    (fun i reach ->
      let store = positions ?reach () in
      let index, tables =
        Cache_index.make ~pos:(matrix [| [| i |] |])
          [ (Any store, !table, matrix [| [| order.(i) |] |]) ]
      in
      List.iter (fun t -> table := t) tables;
      let token t = Nx.slice [ A; R (i, i + 1) ] t in
      let c' = { !c with store } in
      let s = step { x = token x; index; c = Nx.Ptree.donate cache_tree c' } in
      c := s.c;
      close
        ~msg:(Format.asprintf "token %d, %a" i pp_window reach)
        (token (whole_pass ?window:reach p x))
        s.x)
    reaches;
  equal ~msg:"the table kept names each slot" (array int) order
    (entries !table).(0);
  equal ~msg:"traces, one a store" int 3 !traces

(* Buffers compare as the byte of memory they start at. A call that wrote a
   value in its own storage returns it over the memory it was given. *)
let at =
  Testable.make
    ~pp:(fun ppf b ->
      Format.fprintf ppf "%s at %d"
        (Rig.name (Rig.Buffer.device b))
        (Rig.Buffer.offset b))
    ~equal:(fun b b' ->
      Rig.Buffer.overlaps b b' && Rig.Buffer.offset b = Rig.Buffer.offset b')

(* Each leaf's storage, read without sharing it: a value over its memory would
   keep the next call from taking it. *)
let storage c =
  Nx.Ptree.fold cache_tree
    (fun _ t acc -> acc @ [ Nx.Repr.read ~by:"test" t Nx_array.buffer ])
    c []

let test_cached_donated_in_place () =
  Compiled.here ();
  Nx.Rng.with_key (Nx.Rng.key 51) @@ fun () ->
  let p = layer () in
  let step =
    Rune.jit
      Nx.Ptree.(
        tensor @-> v Cache_index.walk @-> cache_tree
        @-> returns (pair tensor cache_tree))
      (fun x index c -> call p c index x)
  in
  let x = draw [| 1; 4; embed |] in
  let room = lanes_room ~batch:1 ~length:4 in
  let step i c =
    let index = Cache_index.lanes room (matrix [| [| i |] |]) in
    snd
      (step
         (Nx.slice [ A; R (i, i + 1) ] x)
         index
         (Nx.Ptree.donate cache_tree c))
  in
  let c = ref (step 0 (make_cache room)) in
  for i = 1 to 3 do
    let before = storage !c in
    c := step i !c;
    equal ~msg:(Printf.sprintf "step %d" i) (list at) before (storage !c)
  done

(* A compiled tree over two shapes replays one trace and gives eager's outputs
   and stores. *)
let test_cached_draft_compiled () =
  Compiled.here ();
  Nx.Rng.with_key (Nx.Rng.key 41) @@ fun () ->
  let p = layer () in
  let x = draw [| 1; 4; embed |] in
  let c = after_prefix ~window:None p (draw [| 1; 3; embed |]) 3 in
  let traces = ref 0 in
  let compiled =
    Rune.jit
      Nx.Ptree.(step_tree @-> returns step_tree)
      (fun s ->
        incr traces;
        step_of p s)
  in
  List.iter
    (fun parents ->
      let index =
        tree_at c.store ~sees:(tree_sees parents)
          ~pos:[| Array.map (fun d -> 3 + d) (depths parents) |]
          ~table:[| draft_table |]
          ~slots:[| [| 12; 15; 13; 14 |] |]
      in
      let eager = step_of p { x; index; c }
      and jitted = compiled { x; index; c } in
      close ~msg:"outputs" eager.x jitted.x;
      (* The other slots hold the prefix's NaN poison. *)
      let drafted s = Nx.slice [ R (12, 16) ] s.c.keys in
      close ~msg:"stored keys" (drafted eager) (drafted jitted))
    [ [| -1; 0; 0; 1 |]; [| -1; 0; 1; 1 |] ];
  equal ~msg:"traces" int 1 !traces

(* Compiled, one program serves every packing of two lanes of 6 tokens. *)
let test_cached_packed_compiled () =
  Compiled.here ();
  Nx.Rng.with_key (Nx.Rng.key 54) @@ fun () ->
  let p = layer () in
  let x = draw [| 2; 6; embed |] in
  let forward (x, index) = fst (call p (cache 0) index x) in
  let traces = ref 0 in
  let compiled =
    Rune.jit
      Nx.Ptree.(pair tensor (v Cache_index.walk) @-> returns tensor)
      (fun a ->
        incr traces;
        forward a)
  in
  List.iter
    (fun lens ->
      let index = packed_index (packed_pos ~seq:6 lens) in
      close (forward (x, index)) (compiled (x, index)))
    [ [| [| 2; 4 |]; [| 6 |] |]; [| [| 1; 1; 3 |]; [| 3; 2 |] |] ];
  equal ~msg:"traces" int 1 !traces

(* A prompt of [n - 1] tokens then one more, through [table]. *)
let gradient_cases =
  [
    ("from a prompt into a step", None, [| 2; 0; 1; -1; -1 |], 3);
    ("under a window over a hole", Some 2, [| 2; -1; 0; 3; 1 |], 4);
  ]

let test_cached_gradients (_, window, table, n) =
  Nx.Rng.with_key (Nx.Rng.key 25) @@ fun () ->
  let x = draw [| 1; n; embed |] in
  let loss p =
    let index pos =
      index_at (positions ?reach:window ()) ~pos:[| pos |] ~table:[| table |]
    in
    let y1, c =
      call p (cache ?reach:window 4)
        (index (Array.init (n - 1) Fun.id))
        (Nx.slice [ A; R (0, n - 1) ] x)
    in
    let y2, _ = call p c (index [| n - 1 |]) (Nx.slice [ A; R (n - 1, n) ] x) in
    Nx.add (Nx.sum (Nx.mul y1 y1)) (Nx.sum (Nx.mul y2 y2))
  in
  match Rune.check_grads attention loss (layer ()) with
  | Ok () -> ()
  | Error m -> fail m

(* The gradients of a loss over a real lane beside a lane of padding, packed,
   equal those of the real lane alone over a whole index: the padded queries see
   no key, so their weights and gradients are zero. Both sum the same products
   in another order. The backward pass runs the forward's stages in reverse
   through the same softmax, so each cotangent is within the forward's relative
   error at the heads, 6.8e4 u over 6.7 or 1e4 u (see [reassociation]), doubled
   for the backward pass's own sums. The cotangents are below 1 at the output
   (|y| below 34, the loss a mean of y^2 over 72 entries), 4.6 at the heads, 62
   at the weights and 124 in sum at the scores, so the largest gradient, q's
   projection's, sums 9 tokens' terms through keys below 9.5/√2 and stays below
   7.5e3. Two evaluations differ by at most 2 · 2e4 u · 7.5e3 = 3e8 u. *)
let padded_gradient_cases =
  [
    ("eager", fun loss -> Rune.grad attention loss);
    ( "compiled",
      fun loss ->
        Compiled.here ();
        Rune.jit
          Nx.Ptree.(attention @-> returns attention)
          (Rune.grad attention loss) );
  ]

let test_cached_padded_gradients (_, grad) =
  Nx.Rng.with_key (Nx.Rng.key 52) @@ fun () ->
  let n = 9 in
  let x = draw [| 2; n; embed |] in
  let loss index x p =
    let y = fst (call p (cache 0) index x) in
    let real = Nx.slice [ R (Nx.dim 0 y - 1, Nx.dim 0 y) ] y in
    Nx.mean (Nx.mul real real)
  in
  let leaves g =
    Nx.Ptree.fold attention
      (fun _ t acc -> flat (Nx.cast Nx.float64 t) :: acc)
      g []
  in
  let padded =
    grad
      (loss (packed_index (packed_pos ~seq:n [| [||]; [| n |] |])) x)
      (layer ())
  in
  let lane = Nx.slice [ R (1, 2) ] x in
  let alone =
    Rune.grad attention (loss (fst (Cache_index.whole lane)) lane) (layer ())
  in
  List.iter2
    (equal (array (float (3e8 *. Float.epsilon /. 2.))))
    (leaves alone) (leaves padded)

let cached_refusals =
  let x () = Nx.zeros Nx.float64 [| 1; 2; embed |] in
  let laned () = lanes_at ~length:4 [| [| 0; 1 |] |] in
  let attend ?(head_dim = head_dim) ?(kv_heads = 2) ?(store = positions ())
      ?(index = laned ()) p x =
    let c =
      Attention.Cache.make ~kv_heads ~head_dim:2 (room 4) Nx.float64 store
    in
    ignore (Attention.cached ~head_dim p c index x)
  in
  let float8 = Nx.float8_e4m3fn in
  [
    ( "a float8 x",
      fun () ->
        ignore
          (Attention.cached ~head_dim
             (Attention.make ~key:(Nx.Rng.key 3) ~kv_dim:4 ~embed_dim:embed
                float8)
             (Attention.Cache.make ~kv_heads:2 ~head_dim (room 4) float8
                (positions ()))
             (laned ())
             (Nx.zeros float8 [| 1; 2; embed |])) );
    ( "x of another shape",
      fun () -> attend (layer ()) (Nx.zeros Nx.float64 [| 1; 3; embed |]) );
    ("head_dim 0", fun () -> attend ~head_dim:0 (layer ()) (x ()));
    ( "head_dim 3, which does not divide 8",
      fun () -> attend ~head_dim:3 (layer ()) (x ()) );
    ( "key and value projections of widths 4 and 2",
      fun () ->
        let v =
          Linear.make ~key:(Nx.Rng.key 4) ~inputs:embed ~outputs:2 Nx.float64
        in
        attend { (layer ()) with v } (x ()) );
    ( "3 key-value heads for 4 query heads",
      fun () ->
        attend ~kv_heads:3
          (Attention.make ~key:(Nx.Rng.key 5) ~kv_dim:6 ~embed_dim:embed
             Nx.float64)
          (x ()) );
    ( "a cache of 1 key-value head for 2",
      fun () -> attend ~kv_heads:1 (layer ()) (x ()) );
    ( "a room wider than the store's context",
      fun () ->
        attend
          ~store:(Positions { reach = None; every = 1; context = 3 })
          (layer ()) (x ()) );
    ( "a whole index longer than the store's context",
      fun () ->
        attend
          ~store:(Positions { reach = None; every = 1; context = 1 })
          ~index:(whole_index ~batch:1 ~seq:2)
          (layer ()) (x ()) );
    ( "an index that lacks the store's blocks",
      fun () ->
        attend
          ~store:(Positions { reach = None; every = 2; context = 4 })
          ~index:
            (index_at (positions ())
               ~pos:[| [| 0; 1 |] |]
               ~table:[| [| 0; 1; 2; 3 |] |])
          (layer ()) (x ()) );
  ]

let test_cached_raises (_, f) =
  raises_match (Exn.invalid_arg ~sub:"Attention.cached") f

let () =
  exit
    (run "kaun attention cache"
       [
         group "laws"
           [
             stateful ~count:200 ~steps:20
               "chunking leaves the outputs and the written slots unchanged"
               decoding;
             prop ~count:100 "a tree is its paths" draft_gen law_draft;
             prop ~count:100 "packing is invariant" packing_gen law_packing;
             prop ~count:100 "the whole-sequence pass is the cached pass"
               whole_gen law_whole;
             test "each cache leaf reads and writes its own tensor"
               test_one_tensor_per_leaf;
           ];
         group "Cache.make"
           [
             test "is zeros of [slots; kv_heads; head_dim] and its store"
               test_make_zeros;
             test "is cut along its heads by its role" test_make_at;
             test "takes a room of no slot" test_make_no_slot;
             cases
               "raises on a negative count, a dimension or a store field below \
                1"
               ~id:(fun (id, _, _, _, _) -> id)
               make_refusals test_make_raises;
           ];
         group "Cache.walk"
           [
             test "walks keys then values, by index in a list" test_walk_paths;
             test "reports its store to Cache_index.leaves"
               test_walk_reports_store;
           ];
         group "Cache.attend"
           [
             test "on a whole index attends causally and keeps the cache"
               test_attend_whole;
             cases
               "over a room's lanes writes the call's keys and attends over \
                those each token sees within the store's reach"
               ~id:(fun r -> Format.asprintf "%a" pp_window r)
               reach_cases test_attend_room;
             cases
               "through a store in blocks attends over the closed blocks each \
                token sees"
               ~id:(fun ((name, _), r) ->
                 Format.asprintf "%s, %a" name pp_window r)
               block_cases
               (fun (index, reach) -> test_attend_blocks index reach);
             prop ~count:100 "with only reads the positions each token names"
               only_gen law_only;
             cases "raises" ~id:fst attend_refusals test_attend_raises;
           ];
         group "cached"
           [
             test "never mutates its argument" test_cached_functional;
             cases "under a window sees only the last positions"
               ~id:(fun w -> if w = max_int then "max_int" else string_of_int w)
               window_cases test_cached_window;
             cases "gives a padded token the output projection of zero" ~id:fst
               padded_cases test_cached_padded;
             test "gives a hole no weight, eager and compiled" test_cached_hole;
             test "gives a tree's token that stores nothing no weight"
               test_cached_draft_storing_nothing;
             prop ~count:100
               "reads no slot the pages do not name, eager and compiled"
               (Gen.with_pp pp_paged paged_gen)
               law_paged_reads;
             prop ~count:100 "is Cache_index.extend's read under its sees"
               (Gen.with_pp pp_paged paged_gen)
               law_paths_agree;
             prop ~count:100
               "with only attends over each token's chosen positions"
               (Gen.with_pp pp_selected selected_gen)
               law_selected;
             prop ~count:100 "choosing every position in order is no selection"
               (Gen.with_pp pp_paged
                  Gen.(
                    let* window = bind bool window_of in
                    paged_of ~window ~drafted:false))
               law_all_columns;
             prop ~count:100
               "under Rune.vmap over steps of their own caches and indices is \
                each step"
               (Gen.with_pp pp_mapped mapped_gen)
               law_vmap;
             test "is the composition of its pieces" test_cached_pieces;
             test "composed with sinks is invariant under chunking"
               test_cached_sinks_chunking;
             test "traces once a store for every position and table"
               test_cached_one_program;
             test "writes a donated cache in its own storage"
               test_cached_donated_in_place;
             test "traces once for every tree" test_cached_draft_compiled;
             test "traces once for every packing" test_cached_packed_compiled;
             cases "is differentiable"
               ~id:(fun (id, _, _, _) -> id)
               gradient_cases test_cached_gradients;
             cases "takes no gradient from a lane of padding" ~id:fst
               padded_gradient_cases test_cached_padded_gradients;
             cases "raises on an input or a geometry it does not take" ~id:fst
               cached_refusals test_cached_raises;
           ];
       ])
