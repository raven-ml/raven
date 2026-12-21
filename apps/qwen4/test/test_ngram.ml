(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Ngram against the n-gram ids gen/reference.py recorded from transformers on
   the small checkpoints, and its laws.

   The ids of each prompt in one call from an empty state are the recorded ones,
   exactly, and the state after it holds the prompt's last tokens. A prompt at
   position 0 after another reads nothing of its state. A prompt in pieces gives
   the ids and state of one call, and a padded lane those of the lane alone. The
   ids after an eos are those of the tokens after it fed alone.

   The ids are transformers' rule, computed here token by token with the
   unsigned remainder llama.cpp takes, over drawn n-gram lengths, heads,
   vocabularies and eos, multipliers up to the bound make allows, tokens up to
   vocab - 1, and heads that end at the table's last row. The rows of a packed
   IQ4_NL table are those of the table it decodes to, bit for bit, and so are a
   float table's, at float32 and bfloat16, from shards of the table as from the
   table joined, -0. and the rows at the shards' edges included. make refuses
   each bound it states, and accepts the bounds. *)

open Windtrap
open Fixture

let int64s t = Nx.to_array (Nx.reshape [| -1 |] t)
let same_ids msg want got = equal ~msg (array int64) (int64s want) (int64s got)

(* [ids] in one lane from position 0, from an empty state. *)
let one_call (cfg, g) ids =
  let n = Array.length ids in
  let room = room ~lanes:1 n in
  Ngram.ids g (Ngram.state cfg room) (piece room 0 n) (ids_tensor [| ids |])

(* The bound make states for a multiplier. *)
let bound vocab = Int64.div Int64.max_int (Int64.of_int (vocab - 1))

(* The fixtures *)

let recorded t fx =
  let at (cfg : Config.t) p key =
    Printf.sprintf "prompts.%s.layers.%d.%s" p cfg.ple_layer key
  in
  let prompt (p, ids) =
    test p (fun () ->
        let (cfg : Config.t), g = Lazy.force t in
        let got, st = one_call (cfg, g) ids in
        same_ids "ids" (int_tensor fx (at cfg p "ngram_ids")) got;
        same_ids "last tokens" (int_tensor fx (at cfg p "ple_ids")) st.entries)
  in
  let restart () =
    let (cfg : Config.t), g = Lazy.force t in
    let first = ints fx ("prompts." ^ meta fx "restart.first" ^ ".ids") in
    let p = meta fx "restart.second" in
    let second = ints fx ("prompts." ^ p ^ ".ids") in
    let n = Array.length first and m = Array.length second in
    let room = room ~lanes:1 (max n m) in
    let _, st =
      Ngram.ids g (Ngram.state cfg room) (piece room 0 n)
        (ids_tensor [| first |])
    in
    let got, _ = Ngram.ids g st (piece room 0 m) (ids_tensor [| second |]) in
    same_ids "ids" (int_tensor fx (at cfg p "ngram_ids")) got
  in
  List.map prompt (prompt_ids fx)
  @
  if List.mem_assoc "restart.first" fx.meta then
    [ test "a restart at position 0 reads nothing of the state" restart ]
  else []

let pieces t fx =
  prop "a prompt in pieces is the prompt in one call"
    ~examples:(decode_calls fx) (drawn_calls fx) (fun (_, ids, calls) ->
      let (cfg : Config.t), g = Lazy.force t in
      let after k =
        Array.exists (fun s -> s >= k && ids.(s - k) = cfg.eos) (starts calls)
      in
      cover "a piece of one token" (Array.mem 1 calls);
      cover "a piece that starts after an eos" (after 1);
      cover "a piece that starts two tokens after an eos" (after 2);
      let room = room ~lanes:1 (Array.length ids) in
      let want, st = one_call (cfg, g) ids in
      let got, st' = fed room (Ngram.ids g) (Ngram.state cfg room) ids calls in
      same_ids "ids" want got;
      same_ids "last tokens" st.entries st'.entries)

let padded_lanes t fx =
  test "a padded lane is the lane alone" (fun () ->
      let (cfg : Config.t), g = Lazy.force t in
      let lanes =
        List.map
          (fun p -> ints fx ("prompts." ^ p ^ ".ids"))
          (String.split_on_char ',' (meta fx "batch.prompts"))
      in
      let width = List.fold_left (fun m l -> max m (Array.length l)) 0 lanes in
      let lens = Array.of_list (List.map Array.length lanes) in
      let room = room ~lanes:(Array.length lens) width in
      let got, st =
        Ngram.ids g (Ngram.state cfg room) (padded room ~width lens)
          (int_tensor fx "batch.ids")
      in
      List.iteri
        (fun i ids ->
          let pad = width - Array.length ids in
          let want, st' = one_call (cfg, g) ids in
          same_ids
            (Printf.sprintf "lane %d's ids" i)
            want
            (Nx.slice [ R (i, i + 1); R (pad, width) ] got);
          same_ids
            (Printf.sprintf "lane %d's last tokens" i)
            st'.entries
            (Nx.slice [ R (i, i + 1) ] st.entries))
        lanes)

let restart_at_eos (cfg : Config.t) t =
  let token =
    Gen.frequency
      [ (1, Gen.constant cfg.eos); (4, Gen.int_range 0 (cfg.vocab - 1)) ]
  in
  prop "the ids after an eos are those of the tokens after it alone"
    (Gen.array ~size:(Gen.int_range 2 24) token)
    (fun ids ->
      let (cfg : Config.t), g = Lazy.force t in
      let n = Array.length ids in
      let eos =
        List.filter (fun e -> ids.(e) = cfg.eos) (List.init (n - 1) Fun.id)
      in
      cover "an eos before the last token" (eos <> []);
      cover "two eos in a row" (List.exists (fun e -> List.mem (e + 1) eos) eos);
      let all, _ = one_call (cfg, g) ids in
      List.iter
        (fun e ->
          let rest, _ = one_call (cfg, g) (Array.sub ids (e + 1) (n - e - 1)) in
          same_ids
            (Printf.sprintf "ids after the eos at %d" e)
            rest
            (Nx.slice [ A; R (e + 1, n) ] all))
        eos)

(* The rule *)

(* The rule as transformers states it, token by token: the token [j] before
   token [t] is eos unless [t - j] is at or after its segment's start, one past
   the last eos before [t]; each head takes the unsigned remainder of its
   n-gram's mix. *)
let reference (cfg : Config.t) ~multipliers ~sizes ~offsets tokens =
  let eos = Int64.of_int cfg.eos in
  let start t =
    let s = ref 0 in
    for i = 0 to t - 1 do
      if tokens.(i) = eos then s := i + 1
    done;
    !s
  in
  let before t j = if t - j >= start t then tokens.(t - j) else eos in
  let row t h =
    let k = 2 + (h / cfg.ngram_heads) in
    let mix = ref 0L in
    for j = 0 to k - 1 do
      mix := Int64.logxor !mix (Int64.mul (before t j) multipliers.(j))
    done;
    Int64.add offsets.(h) (Int64.unsigned_rem !mix sizes.(h))
  in
  let heads = (cfg.ngram - 1) * cfg.ngram_heads in
  Array.concat
    (List.init (Array.length tokens) (fun t -> Array.init heads (row t)))

type hash = {
  cfg : Config.t;
  multipliers : int64 array;
  sizes : int64 array;
  offsets : int64 array;
  rows : int;
  tokens : int64 array;
}

let pp_hash ppf h =
  let a xs = String.concat " " (Array.to_list (Array.map Int64.to_string xs)) in
  Format.fprintf ppf
    "vocab %d, eos %d, n-grams of %d tokens, %d heads each, %d rows,@ \
     multipliers %s,@ sizes %s,@ offsets %s,@ tokens %s"
    h.cfg.vocab h.cfg.eos h.cfg.ngram h.cfg.ngram_heads h.rows (a h.multipliers)
    (a h.sizes) (a h.offsets) (a h.tokens)

(* Drawn sizes, over a table whose rows end at its greatest head's last or a few
   rows after; multipliers and tokens at their bounds often. *)
let hashes (base : Config.t) =
  let open Gen in
  let* vocab =
    frequency
      [ (1, constant 2); (1, constant 248_320); (2, int_range 2 1_000_000) ]
  in
  let* eos = int_range 0 (vocab - 1) in
  let* ngram = int_range 2 4 in
  let* ngram_heads = int_range 1 3 in
  let heads = (ngram - 1) * ngram_heads and m = bound vocab in
  let multiplier =
    frequency
      [
        (2, constant m);
        (1, constant (Int64.pred m));
        (1, constant 0L);
        (2, int64_range 0L m);
      ]
  in
  let* multipliers = array ~size:(constant ngram) multiplier in
  let size = frequency [ (1, constant 1); (3, int_range 1 97) ] in
  let* sizes = array ~size:(constant heads) size in
  let* extra = frequency [ (2, constant 0); (1, int_range 1 3) ] in
  let rows = Array.fold_left max 0 sizes + extra in
  let* offsets = array ~size:(constant heads) (int_range 0 rows) in
  let token =
    frequency
      [
        (1, constant eos);
        (1, constant (vocab - 1));
        (1, constant 0);
        (2, int_range 0 (vocab - 1));
      ]
  in
  let+ tokens = array ~size:(int_range 1 12) token in
  let cfg = { base with vocab; eos; ngram; ngram_heads; ple_dim = heads } in
  let i64 = Array.map Int64.of_int in
  {
    cfg;
    multipliers;
    sizes = i64 sizes;
    offsets = i64 (Array.mapi (fun h o -> min o (rows - sizes.(h))) offsets);
    rows;
    tokens = i64 tokens;
  }

let rule base =
  prop "the ids are transformers' rule"
    (Gen.with_pp pp_hash (hashes base))
    (fun h ->
      let eos = Int64.of_int h.cfg.eos in
      let top = Int64.of_int (h.cfg.vocab - 1) and m = bound h.cfg.vocab in
      let n = Array.length h.tokens in
      cover "a token of vocab - 1 by a multiplier at the bound"
        (Array.mem top h.tokens && Array.mem m h.multipliers);
      cover "a head that ends at the table's last row"
        (Array.exists2
           (fun o s -> Int64.add o s = Int64.of_int h.rows)
           h.offsets h.sizes);
      cover "an eos before a token"
        (Array.mem eos (Array.sub h.tokens 0 (n - 1)));
      cover "n-grams of 4 tokens" (h.cfg.ngram = 4);
      let g =
        Ngram.make h.cfg ~multipliers:h.multipliers ~sizes:h.sizes
          ~offsets:h.offsets
          [ Nx.zeros Nx.float32 [| h.rows; 1 |] ]
      in
      let got, _ = one_call (h.cfg, g) (Array.map Int64.to_int h.tokens) in
      equal ~msg:"ids" (array int64)
        (reference h.cfg ~multipliers:h.multipliers ~sizes:h.sizes
           ~offsets:h.offsets h.tokens)
        (int64s got))

(* Rows *)

type precision = Float32 | Bfloat16

type table = {
  packed : bool;
  stored : precision; (* The shards' dtype. *)
  out : precision; (* The rows'. *)
  k : int; (* Values a row. *)
  heads : int;
  bytes : string; (* The IQ4_NL blocks, [rows * k / 32 * 18] bytes. *)
  cuts : int list; (* Where shards start after the first, in order. *)
  ids : int array array; (* A row of [heads] ids a token. *)
}

let precision = function Float32 -> "float32" | Bfloat16 -> "bfloat16"

let pp_table ppf t =
  let ints a = String.concat " " (List.map string_of_int a) in
  Format.fprintf ppf
    "%s table of %d rows of %d at %s, rows at %s, %d heads, shards from %s, \
     ids %s"
    (if t.packed then "a packed" else "a float")
    (String.length t.bytes / (t.k / 32 * 18))
    t.k (precision t.stored) (precision t.out) t.heads
    (ints (0 :: t.cuts))
    (String.concat " | "
       (Array.to_list (Array.map (fun r -> ints (Array.to_list r)) t.ids)))

(* Rows of zero bytes often, which decode to -0.; shards cut at the ends, so
   empty, and at drawn rows; ids at the shards' first and last rows. *)
let tables =
  let open Gen in
  let* packed = bool in
  let* stored = of_list [ Float32; Bfloat16 ] in
  let* out = of_list [ Float32; Bfloat16 ] in
  let* rows = int_range 1 40 in
  let* k = of_list [ 32; 64 ] in
  let* heads = int_range 1 3 in
  let width = k / 32 * 18 in
  let row =
    frequency
      [
        (1, constant (String.make width '\000'));
        (3, string_of ~size:(constant width) char);
      ]
  in
  let* bytes = map (String.concat "") (list ~size:(constant rows) row) in
  let cut =
    frequency [ (1, constant 0); (1, constant rows); (4, int_range 0 rows) ]
  in
  let+ cuts = list ~size:(int_range 0 3) cut
  and+ picks =
    array ~size:(int_range 1 6)
      (array ~size:(constant heads) (pair (int_range 0 4) (int_range 0 rows)))
  in
  (* A packed matrix of no rows has no blocks: its shards are not empty. *)
  let cuts =
    let cuts = List.sort compare cuts in
    if packed then
      List.sort_uniq compare (List.filter (fun c -> c > 0 && c < rows) cuts)
    else cuts
  in
  let edges = Array.of_list (List.filter (fun c -> c > 0 && c < rows) cuts) in
  let id (kind, r) =
    let r = min r (rows - 1) in
    match kind with
    | 0 -> 0
    | 1 -> rows - 1
    | (2 | 3) when Array.length edges > 0 ->
        let c = edges.(r mod Array.length edges) in
        if kind = 2 then c else c - 1
    | _ -> r
  in
  {
    packed;
    stored;
    out;
    k;
    heads;
    bytes;
    cuts;
    ids = Array.map (Array.map id) picks;
  }

let check (type b c) (stored : (float, b) Nx.dtype) (out : (float, c) Nx.dtype)
    base t =
  let width = t.k / 32 * 18 in
  let n = String.length t.bytes / width in
  (* A block's scale is a float16, its second byte the high one: clearing an
     exponent bit keeps it finite. *)
  let byte i =
    let b = Char.code t.bytes.[i] in
    if i mod 18 = 1 then b land 0xBF else b
  in
  let blocks =
    Nx.init Nx.uint8 [| n; width |] (fun i -> byte ((i.(0) * width) + i.(1)))
  in
  let decoded = Nx_quant.dequant Nx.float32 (Nx_quant.blocks Iq4_nl blocks) in
  let values = Nx.to_array decoded in
  let shard (lo, hi) : (float, b, Nx.host) Nx.t =
    if t.packed then
      Nx_quant.matrix stored
        (Nx_quant.blocks Iq4_nl (Nx.slice [ R (lo, hi) ] blocks))
    else Nx.cast stored (Nx.slice [ R (lo, hi) ] decoded)
  in
  let bounds = (0 :: t.cuts) @ [ n ] in
  let rec spans = function
    | a :: (b :: _ as rest) -> (a, b) :: spans rest
    | _ -> []
  in
  let cfg =
    {
      base with
      Config.ngram = 2;
      ngram_heads = t.heads;
      ple_dim = t.heads * t.k;
    }
  in
  let make shards =
    Ngram.make cfg ~multipliers:[| 0L; 0L |]
      ~sizes:(Array.make t.heads (Int64.of_int n))
      ~offsets:(Array.make t.heads 0L) shards
  in
  let tokens = Array.length t.ids in
  let ids =
    Nx.create Nx.int64 [| 1; tokens; t.heads |]
      (Array.map Int64.of_int (Array.concat (Array.to_list t.ids)))
  in
  let want =
    Array.concat
      (List.concat_map
         (fun r ->
           List.map
             (fun id -> Array.sub values (id * t.k) t.k)
             (Array.to_list r))
         (Array.to_list t.ids))
  in
  cover "a -0. read" (Array.exists (fun v -> 1. /. v = neg_infinity) want);
  let want =
    Nx.cast out
      (Nx.cast stored
         (Nx.create Nx.float32 [| 1; tokens; t.heads * t.k |] want))
  in
  let f32 x = Nx.cast Nx.float32 x in
  let sharded = Ngram.rows (make (List.map shard (spans bounds))) out ids in
  same "rows" (f32 want) (f32 sharded);
  same "the joined table's rows"
    (f32 (Ngram.rows (make [ shard (0, n) ]) out ids))
    (f32 sharded)

let rows base =
  prop "rows are the decoded table's, from any of its shards"
    (Gen.with_pp pp_table tables) (fun t ->
      let n = String.length t.bytes / (t.k / 32 * 18) in
      let read = List.concat_map Array.to_list (Array.to_list t.ids) in
      cover "a packed table" t.packed;
      cover "shards at bfloat16" (t.stored = Bfloat16);
      cover "rows at bfloat16" (t.out = Bfloat16);
      cover "several shards" (List.exists (fun c -> c > 0 && c < n) t.cuts);
      cover "an empty shard"
        (List.exists (fun c -> c = 0 || c = n) t.cuts
        || List.length (List.sort_uniq compare t.cuts) < List.length t.cuts);
      cover "a shard's first row read"
        (List.exists (fun c -> c > 0 && c < n && List.mem c read) t.cuts);
      cover "a shard's last row read"
        (List.exists (fun c -> c > 0 && c < n && List.mem (c - 1) read) t.cuts);
      cover "the table's last row read" (List.mem (n - 1) read);
      match (t.stored, t.out) with
      | Float32, Float32 -> check Nx.float32 Nx.float32 base t
      | Float32, Bfloat16 -> check Nx.float32 Nx.bfloat16 base t
      | Bfloat16, Float32 -> check Nx.bfloat16 Nx.float32 base t
      | Bfloat16, Bfloat16 -> check Nx.bfloat16 Nx.bfloat16 base t)

(* A table of many shards, some empty, and a few ids, as a token reads. *)
type many = { sizes : int array; ids : int array }

let pp_many ppf t =
  let ints a = String.concat " " (Array.to_list (Array.map string_of_int a)) in
  Format.fprintf ppf "shards of %s rows, ids %s" (ints t.sizes) (ints t.ids)

(* Each shard's first row. *)
let firsts sizes =
  let at = ref 0 in
  Array.map
    (fun size ->
      let start = !at in
      at := start + size;
      start)
    sizes

(* 128 shards often; ids all in one shard, or each at a shard's first or last
   row, anywhere, or again. *)
let manys =
  let open Gen in
  let* count = frequency [ (1, constant 128); (2, int_range 1 128) ] in
  let* sizes =
    array ~size:(constant count)
      (frequency [ (1, constant 0); (4, int_range 1 4) ])
  in
  let sizes = if Array.for_all (( = ) 0) sizes then [| 1 |] else sizes in
  let starts = firsts sizes and rows = Array.fold_left ( + ) 0 sizes in
  let full =
    List.filter (fun s -> sizes.(s) > 0) (List.init (Array.length sizes) Fun.id)
  in
  let* one = frequency [ (1, constant true); (3, constant false) ] in
  let* home = of_list full in
  let id =
    if one then
      map (fun r -> starts.(home) + (r mod sizes.(home))) (int_range 0 3)
    else
      let* s = of_list full in
      frequency
        [
          (2, constant starts.(s));
          (2, constant (starts.(s) + sizes.(s) - 1));
          (2, int_range 0 (rows - 1));
        ]
  in
  let+ ids = array ~size:(int_range 1 16) id and+ again = int_range 0 3 in
  (* An id drawn again: the first repeated at the end. *)
  let ids =
    if again = 0 && Array.length ids > 1 then (
      ids.(Array.length ids - 1) <- ids.(0);
      ids)
    else ids
  in
  { sizes; ids }

let many_shards base =
  prop "rows from many shards are the joined table's"
    (Gen.with_pp pp_many manys) (fun t ->
      let starts = firsts t.sizes in
      let rows = Array.fold_left ( + ) 0 t.sizes in
      let owner id =
        let s = ref 0 in
        Array.iteri
          (fun i start -> if start <= id && t.sizes.(i) > 0 then s := i)
          starts;
        !s
      in
      let owners =
        List.sort_uniq compare (Array.to_list (Array.map owner t.ids))
      in
      let ids = Array.to_list t.ids in
      cover "128 shards" (Array.length t.sizes = 128);
      cover "an empty shard" (Array.mem 0 t.sizes);
      cover "ids in one shard" (List.length owners = 1 && Array.length t.ids > 1);
      cover "ids in several shards" (List.length owners >= 4);
      cover "an id at a shard's first row"
        (List.exists (fun id -> id > 0 && Array.mem id starts) ids);
      cover "an id at a shard's last row"
        (List.exists (fun id -> id < rows - 1 && Array.mem (id + 1) starts) ids);
      cover "an id repeated"
        (List.length (List.sort_uniq compare ids) < List.length ids);
      (* Row [r] holds [r] and [-r], -0. at row 0. *)
      let width = 2 in
      let value r c = if c = 0 then Float.of_int r else -.Float.of_int r in
      let table =
        Nx.init Nx.float32 [| rows; width |] (fun i -> value i.(0) i.(1))
      in
      let shard s =
        Nx.slice [ R (starts.(s), starts.(s) + t.sizes.(s)) ] table
      in
      let cfg =
        { base with Config.ngram = 2; ngram_heads = 1; ple_dim = width }
      in
      let make shards =
        Ngram.make cfg ~multipliers:[| 0L; 0L |]
          ~sizes:[| Int64.of_int rows |]
          ~offsets:[| 0L |] shards
      in
      let n = Array.length t.ids in
      let ids =
        Nx.create Nx.int64 [| 1; n; 1 |] (Array.map Int64.of_int t.ids)
      in
      let sharded =
        Ngram.rows
          (make (List.init (Array.length t.sizes) shard))
          Nx.float32 ids
      in
      let want =
        Nx.init Nx.float32 [| 1; n; width |] (fun i ->
            value t.ids.(i.(1)) i.(2))
      in
      same "rows" want sharded;
      same "the joined table's rows"
        (Ngram.rows (make [ table ]) Nx.float32 ids)
        sharded)

(* Bounds *)

let bounds name =
  let cfg, weights = checkpoint name in
  let entry key =
    Printf.sprintf "model.language_model.layers.%d.ple.ple_embedding.%s"
      cfg.ple_layer key
  in
  let read key = int64s (Nx_io.Archive.tensor Nx.int64 (entry key) weights) in
  let multipliers = read "layer_multipliers" in
  let sizes = read "ngram_heads_vocab_sizes" in
  let offsets = read "ngram_heads_offsets" in
  let heads = Array.length sizes in
  let width = cfg.ple_dim / heads in
  (* The rows up to the last head's end. *)
  let rows =
    Int64.to_int (Array.fold_left max 0L (Array.map2 Int64.add offsets sizes))
  in
  let set a i v =
    let a = Array.copy a in
    a.(i) <- v;
    a
  in
  let zeros rows width = Nx.zeros Nx.float32 [| rows; width |] in
  let m = bound cfg.vocab in
  let make ?(cfg = cfg) ?(multipliers = multipliers) ?(sizes = sizes)
      ?(offsets = offsets) ?(shards = [ zeros rows width ]) () =
    Ngram.make cfg ~multipliers ~sizes ~offsets shards
  in
  let last = heads - 1 in
  let past = Int64.of_int (rows + 1) in
  [
    test "a multiplier at the bound, a head that ends at the last row"
      (fun () -> ignore (make ~multipliers:(set multipliers 2 m) ()));
    test "a head that ends at the last row of the last of two shards" (fun () ->
        let half = rows / 2 in
        ignore (make ~shards:[ zeros half width; zeros (rows - half) width ] ()));
    test "an eos of 0 and of vocab - 1" (fun () ->
        ignore (make ~cfg:{ cfg with eos = 0 } ());
        ignore (make ~cfg:{ cfg with eos = cfg.vocab - 1 } ()));
    cases "refusals" ~id:fst
      [
        ( "a multiplier past the bound",
          fun () -> make ~multipliers:(set multipliers 1 (Int64.succ m)) () );
        ( "a negative multiplier",
          fun () -> make ~multipliers:(set multipliers 0 (-1L)) () );
        ( "a multiplier missing",
          fun () -> make ~multipliers:(Array.sub multipliers 0 2) () );
        ("a size missing", fun () -> make ~sizes:(Array.sub sizes 0 last) ());
        ( "an offset missing",
          fun () -> make ~offsets:(Array.sub offsets 0 last) () );
        ("a size of 0", fun () -> make ~sizes:(set sizes 3 0L) ());
        ("a negative offset", fun () -> make ~offsets:(set offsets 0 (-1L)) ());
        ( "a head past the last row",
          fun () ->
            make ~offsets:(set offsets last (Int64.sub past sizes.(last))) () );
        ( "rows of another width",
          fun () -> make ~shards:[ zeros rows (width + 1) ] () );
        ( "a second shard of another width",
          fun () ->
            make ~shards:[ zeros (rows - 1) width; zeros 1 (width + 1) ] () );
        ("no shard", fun () -> make ~shards:[] ());
        ( "an eos past the vocabulary",
          fun () -> make ~cfg:{ cfg with eos = cfg.vocab } () );
        ("a negative eos", fun () -> make ~cfg:{ cfg with eos = -1 } ());
      ]
      (fun (_, f) -> raises_match (Exn.invalid_arg ~sub:"Ngram.make") f);
  ]

let suite name =
  let fx = load name in
  let cfg, _ = checkpoint name in
  let t =
    lazy
      (let cfg, m = model Nx.float32 name in
       (cfg, m.Qwen4.ngram))
  in
  group name
    (List.concat
       [
         recorded t fx;
         [ pieces t fx ];
         (if List.mem_assoc "batch.prompts" fx.meta then [ padded_lanes t fx ]
          else []);
         [ restart_at_eos cfg t ];
       ])

let () =
  let base, _ = checkpoint "qwen4-dense" in
  run "N-gram ids"
    (List.map suite
       [
         "qwen4-dense";
         "qwen4-dense-bf16";
         "qwen4-sparse";
         "qwen4-sparse-bf16";
         "qwen4-decay";
       ]
    @ [
        rule base;
        rows base;
        many_shards base;
        group "make" (bounds "qwen4-dense");
      ])
  |> exit
