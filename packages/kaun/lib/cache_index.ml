(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let invalid fmt = Printf.ksprintf invalid_arg fmt

(* Declaring *)

type _ store =
  | Positions : {
      reach : int option;
      every : int;
      context : int;
    }
      -> [ `Positions ] store
  | Sequence : [ `Sequence ] store

type any_store = Any : _ store -> any_store
type ('a, 'k) pool = { store : 'k store; entries : 'a }

(* The tags a pool's walk reports, which {!leaves} reads back. *)
let positions_tag = "Cache_index.Positions"
let sequence_tag = "Cache_index.Sequence"

let walk_store (type k) c (s : k store) : k store =
  let open Nx.Ptree.Walk in
  match s with
  | Positions { reach; every; context } ->
      case c positions_tag;
      let reach = field c "reach" (option int) reach in
      let every = field c "every" int every in
      let context = field c "context" int context in
      Positions { reach; every; context }
  | Sequence ->
      case c sequence_tag;
      Sequence

let walk_pool c p =
  let store = walk_store c p.store in
  let entries = Nx.Ptree.Walk.(field c "entries" leaf p.entries) in
  { store; entries }

type size =
  | Lanes of { batch : int; length : int }
  | Counts of (any_store -> int)

type ('r, 'd) room = {
  at : 'd Nx.Placement.t;
  cut : ('r -> axis:int -> 'd Nx.Placement.t) option;
  size : size;
}

let room ?cut at size =
  (match size with
  | Lanes { batch; length } when batch < 0 || length < 0 ->
      invalid "Cache_index.room: a size is negative, batch %d and length %d"
        batch length
  | Lanes _ | Counts _ -> ());
  { at; cut; size }

(* The columns of a store in blocks of [every] positions over [length]. *)
let columns ~every length = (length + every - 1) / every

let room_slots (type k) size (s : k store) =
  match (size, s) with
  | Lanes { batch; length }, Positions { every; _ } ->
      batch * columns ~every length
  | Lanes { batch; _ }, Sequence -> batch
  | Counts count, s -> count (Any s)

let pool (type k) ?cut room dt (store : k store) entry =
  (match store with
  | Sequence -> ()
  | Positions { reach; every; context } ->
      let reach = Option.value reach ~default:1 in
      if reach <= 0 || every <= 0 || context <= 0 then
        invalid
          "Cache_index.pool: a Positions store's fields must be positive, got \
           reach %d, every %d and context %d"
          reach every context);
  let slots = room_slots room.size store in
  if slots < 0 then
    invalid "Cache_index.pool: the room's count for the store is negative, %d"
      slots;
  let shape = Array.append [| slots |] entry in
  let at =
    match cut with
    | None -> room.at
    | Some (role, axis) -> (
        if axis <= 0 || axis >= Array.length shape then
          invalid "Cache_index.pool: the cut's axis %d is not an axis 1 to %d"
            axis
            (Array.length shape - 1);
        match room.cut with None -> room.at | Some cut -> cut role ~axis)
  in
  { store; entries = Nx.zeros_at at dt shape }

type leaf = { store : any_store; bytes : int }

(* The bytes of one entry of [x] on the device holding most of it: its window
   there, past the slot axis. *)
let entry_bytes (type v s d) (x : (v, s, d) Nx.t) =
  let bits = Nx.Dtype.bits (Nx.dtype x) in
  Iarray.fold_left
    (fun most layout ->
      let shape = Nx_array.Layout.shape layout in
      let n = ref 1 in
      for a = 1 to Iarray.length shape - 1 do
        n := !n * Iarray.get shape a
      done;
      max most (((!n * bits) + 7) / 8))
    0 (Nx.Repr.layouts x)

(* The store of each array of a walk, in walk order: a pool's walk reports its
   store's case and fields at the pool's path, then walks its arrays below that
   path, [entries] for {!pool}, [keys] and [values] for a key-value cache. An
   array takes the store of the last pool reported on its path. *)
let stores steps =
  let open Nx.Ptree in
  let rec prefix a b =
    match (a, b) with
    | [], _ -> true
    | s :: a, s' :: b -> s = s' && prefix a b
    | _ :: _, [] -> false
  in
  let under p q = prefix (Path.segments p) (Path.segments q) in
  let rec go pools acc = function
    | [] -> List.rev acc
    | Report (p, Case tag) :: rest when String.equal tag sequence_tag ->
        go ((p, Any Sequence) :: pools) acc rest
    | Report (p, Case tag) :: Report (_, Present some) :: rest
      when String.equal tag positions_tag -> (
        let reach, rest =
          match rest with
          | Report (_, Int r) :: rest when some -> (Some r, rest)
          | rest -> (None, rest)
        in
        match rest with
        | Report (_, Int every) :: Report (_, Int context) :: rest ->
            let store = Any (Positions { reach; every; context }) in
            go ((p, store) :: pools) acc rest
        | rest -> go pools acc rest)
    | Leaf q :: rest ->
        let store =
          List.find_map (fun (p, s) -> if under p q then Some s else None) pools
        in
        go pools ((q, store) :: acc) rest
    | Report _ :: rest -> go pools acc rest
  in
  go [] [] steps

let leaves s x =
  let stores =
    List.map
      (fun (path, store) ->
        match store with
        | Some store -> store
        | None ->
            invalid "Cache_index.leaves: the array at %s is in no pool"
              (if Nx.Ptree.Path.(equal path root) then "the root"
               else Nx.Ptree.Path.to_string path))
      (stores (Nx.Ptree.visits s x))
  in
  let bytes = Nx.Ptree.fold s (fun _ x acc -> entry_bytes x :: acc) x [] in
  List.map2 (fun store bytes -> { store; bytes }) stores (List.rev bytes)

(* Indices *)

type 'd tokens =
  | Whole of 'd Nx.int64_t
  | Packed of 'd Nx.int64_t
  | Tabled of {
      row : 'd Nx.int64_t option;
      pos : 'd Nx.int64_t;
      table : 'd Nx.int64_t;
      blocks : (int * 'd Nx.int64_t) list;
    }
  | Laned of { batch : int; length : int; pos : 'd Nx.int64_t }

(* A draft: the slot each of the call's tokens stores at, [batch; seq], and
   which tokens of its lane each one sees, [batch; seq; seq]. *)
type 'd draft = { slots : 'd Nx.int64_t; sees : 'd Nx.bool_t }

(* A resolved index's addressing: the slot each of the call's tokens stores at,
   [batch; seq], its pages, [batch; context], without a selection, and its
   lengths, [batch], where it has them. *)
type 'd resolved = {
  stores : 'd Nx.int64_t;
  pages : 'd Nx.int64_t option;
  lengths : 'd Nx.int64_t option;
}

(* [every] is how many positions a column holds: [1], or an [m] of the tokens'
   [blocks]. [window] is a scalar beside the positions. [columns] is the
   selection, the columns each token reads: [batch; seq; k]. [resolved] is
   what {!resolve} computed, for this index's fields alone: every function
   that makes an index from another drops it. *)
type 'd t = {
  tokens : 'd tokens;
  every : int;
  window : 'd Nx.int64_t option;
  columns : 'd Nx.int64_t option;
  draft : 'd draft option;
  resolved : 'd resolved option;
}

let of_tokens tokens =
  {
    tokens;
    every = 1;
    window = None;
    columns = None;
    draft = None;
    resolved = None;
  }

(* Lanes are padded on the left, so the last column is every lane's last
   token. *)
let left_padded ~seq lens =
  let batch = Array.length lens in
  Nx.create Nx.int64 [| batch; seq |]
    (Array.init (batch * seq) (fun t ->
         let b = t / seq and i = t mod seq in
         Int64.of_int (max (-1) (i - (seq - lens.(b))))))

let whole ?lens ~batch ~seq () =
  if batch <= 0 || seq <= 0 then
    invalid
      "Cache_index.whole: batch and seq must be positive, got batch=%d seq=%d"
      batch seq;
  let lens = Option.value lens ~default:(Array.make batch seq) in
  if Array.length lens <> batch then
    invalid "Cache_index.whole: %d lengths for %d lanes" (Array.length lens)
      batch;
  Array.iter
    (fun n ->
      if n < 0 || n > seq then
        invalid
          "Cache_index.whole: a lane of %d tokens does not fit %d positions" n
          seq)
    lens;
  of_tokens (Whole (left_padded ~seq lens))

let packed ~seq lens =
  let batch = Array.length lens in
  if batch = 0 then invalid_arg "Cache_index.packed: no lanes";
  if seq <= 0 then
    invalid "Cache_index.packed: seq must be positive, got %d" seq;
  let pos = Array.make (batch * seq) (-1L) in
  let lane b lens =
    Array.iter
      (fun n ->
        if n < 0 then
          invalid "Cache_index.packed: a sequence of %d tokens in lane %d" n b)
      lens;
    let total = Array.fold_left ( + ) 0 lens in
    if total > seq then
      invalid "Cache_index.packed: lane %d holds %d tokens, more than %d" b
        total seq;
    (* Padding on the left, then each sequence from position 0. *)
    let at = ref ((b * seq) + seq - total) in
    Array.iter
      (fun n ->
        for p = 0 to n - 1 do
          pos.(!at + p) <- Int64.of_int p
        done;
        at := !at + n)
      lens
  in
  Array.iteri lane lens;
  of_tokens (Packed (Nx.create Nx.int64 [| batch; seq |] pos))

let rec strides ~name = function
  | [] -> ()
  | m :: rest ->
      if m < 2 then
        invalid "Cache_index.%s: a block holds at least 2 positions, got %d"
          name m;
      if List.mem m rest then
        invalid "Cache_index.%s: two tables for blocks of %d positions" name m;
      strides ~name rest

let rows ?(every = []) ~context lens =
  let batch = Array.length lens in
  if batch = 0 then invalid_arg "Cache_index.rows: no lanes";
  if context <= 0 then
    invalid "Cache_index.rows: context must be positive, got %d" context;
  Array.iter
    (fun n ->
      if n < 0 || n > context then
        invalid
          "Cache_index.rows: a lane of %d tokens does not fit a context of %d" n
          context)
    lens;
  strides ~name:"rows" every;
  let seq = Array.fold_left max 1 lens in
  let runs columns =
    Nx.create Nx.int64 [| batch; columns |]
      (Array.init (batch * columns) Int64.of_int)
  in
  let blocks = List.map (fun m -> (m, runs ((context + m - 1) / m))) every in
  of_tokens
    (Tabled
       { row = None; pos = left_padded ~seq lens; table = runs context; blocks })

let make ?row ?(every = []) ~pos ~table () =
  (match (Nx.shape pos, Nx.shape table) with
  | [| b; s |], [| r; c |] when b > 0 && s > 0 && r > 0 && c > 0 -> (
      match row with
      | None when r = b -> ()
      | Some row when Nx.shape row = [| b |] -> ()
      | None ->
          invalid "Cache_index.make: a table of %d rows for %d lanes needs ~row"
            r b
      | Some _ -> invalid "Cache_index.make: row must have shape [%d]" b)
  | _ ->
      invalid_arg
        "Cache_index.make: pos must have shape [batch; seq] and table [rows; \
         context], neither of them empty");
  strides ~name:"make" (List.map fst every);
  List.iter
    (fun (m, blocks) ->
      match Nx.shape blocks with
      | [| r; c |] when r = Nx.dim 0 table && c > 0 -> ()
      | _ ->
          invalid
            "Cache_index.make: the table of blocks of %d positions must have \
             shape [%d; context], context positive"
            m (Nx.dim 0 table))
    every;
  of_tokens (Tabled { row; pos; table; blocks = every })

(* A room's lanes hold no position at or past its length. *)
let check_length ~fn ~length pos =
  let ok = Nx.less_s pos (Int64.of_int length) in
  Nx.check Nx.Ptree.tensor ok pos (fun at p ->
      Invalid_argument
        (Printf.sprintf
           "Cache_index.%s: token %d of lane %d is at position %Ld, at or past \
            the room's length %d"
           fn at.(1) at.(0) (Nx.item [] p) length))

let lanes room pos =
  match room.size with
  | Counts _ -> invalid_arg "Cache_index.lanes: the room is not of Lanes"
  | Lanes { batch; length } ->
      (match Nx.shape pos with
      | [| b; s |] when b = batch && s > 0 -> ()
      | _ ->
          invalid "Cache_index.lanes: pos must have shape [%d; seq], seq > 0"
            batch);
      check_length ~fn:"lanes" ~length pos;
      of_tokens (Laned { batch; length; pos })

let raw index =
  match index.tokens with
  | Whole pos | Packed pos | Tabled { pos; _ } | Laned { pos; _ } -> pos

let window w index =
  if w <= 0 then invalid "Cache_index.window: window must be positive, got %d" w;
  let at = Nx.beside (raw index) in
  let window = Some (Nx.scalar_at at Nx.int64 (Int64.of_int w)) in
  { index with window; resolved = None }

let batch index = Nx.dim 0 (raw index)
let seq index = Nx.dim 1 (raw index)

let select columns index =
  (match Nx.shape columns with
  | [| b; s; k |] when b = batch index && s = seq index && k > 0 -> ()
  | _ ->
      invalid "Cache_index.select: columns must have shape [%d; %d; k], k > 0"
        (batch index) (seq index));
  if Option.is_some index.draft then
    invalid_arg "Cache_index.select: the index is a draft";
  { index with columns = Some columns; resolved = None }

let draft ~slots ~sees index =
  (match index.tokens with
  | Whole _ | Packed _ ->
      invalid_arg "Cache_index.draft: a whole index keeps nothing"
  | Laned _ -> invalid_arg "Cache_index.draft: a room's lanes name every slot"
  | Tabled _ -> ());
  if index.every <> 1 then
    invalid "Cache_index.draft: the index reads blocks of %d positions"
      index.every;
  if Option.is_some index.columns then
    invalid_arg "Cache_index.draft: the index selects columns";
  let batch = batch index and seq = seq index in
  if Nx.shape slots <> [| batch; seq |] then
    invalid "Cache_index.draft: slots must have shape [%d; %d]" batch seq;
  if Nx.shape sees <> [| batch; seq; seq |] then
    invalid "Cache_index.draft: sees must have shape [%d; %d; %d]" batch seq seq;
  { index with draft = Some { slots; sees }; resolved = None }

let every m index =
  if m <= 0 then invalid "Cache_index.every: m must be positive, got %d" m;
  if m = index.every then index
  else begin
    if index.every <> 1 then
      invalid
        "Cache_index.every: the index already reads blocks of %d positions"
        index.every;
    if Option.is_some index.columns then
      invalid_arg "Cache_index.every: the index selects columns";
    if Option.is_some index.draft then
      invalid_arg "Cache_index.every: the index is a draft";
    (match index.tokens with
    | Tabled { blocks; _ } when not (List.mem_assoc m blocks) ->
        invalid
          "Cache_index.every: the index has no table for blocks of %d positions"
          m
    | Packed _ ->
        invalid_arg "Cache_index.every: a packed lane holds several sequences"
    | _ -> ());
    { index with every = m; resolved = None }
  end

(* The table the index reads: the positions', or its stride's. *)
let table_of index ~table ~blocks =
  if index.every = 1 then table else List.assoc index.every blocks

(* The width of the table the index reads, [None] without one. *)
let width index =
  match index.tokens with
  | Whole _ | Packed _ -> None
  | Tabled { table; blocks; _ } ->
      Some (Nx.dim 1 (table_of index ~table ~blocks))
  | Laned { length; _ } -> Some (columns ~every:index.every length)

(* Under a draft the call's tokens follow the table's columns. *)
let context index =
  match (index.tokens, width index) with
  | (Whole pos | Packed pos), _ -> columns ~every:index.every (Nx.dim 1 pos)
  | _, None -> 0
  | _, Some width -> (
      match index.draft with None -> width | Some _ -> width + seq index)

(* The position each column stands at, its block's last: a block is stored by
   its last token and seen from it on. At stride 1 a column is its position. *)
let stands ~every columns =
  if every = 1 then columns
  else
    Nx.add_s (Nx.mul_s columns (Int64.of_int every)) (Int64.of_int (every - 1))

let inside ~below t =
  Nx.logical_and (Nx.greater_equal_s t 0L) (Nx.less_s t (Int64.of_int below))

(* Positions, with every token of a lane whose row is outside the table as
   padding. *)
let pos index =
  match index.tokens with
  | Whole pos | Packed pos | Tabled { row = None; pos; _ } | Laned { pos; _ } ->
      pos
  | Tabled { row = Some row; pos; table; _ } ->
      let named = inside ~below:(Nx.dim 0 table) row in
      Nx.where
        (Nx.reshape [| Nx.dim 0 pos; 1 |] named)
        pos (Nx.full_like pos (-1L))

(* Padding as [-1], whatever negative number states it. *)
let positions index = Nx.maximum_s (pos index) (-1L)

let advance index =
  match index.tokens with
  | Whole _ | Packed _ ->
      invalid_arg "Cache_index.advance: a whole index keeps nothing"
  | Tabled _ | Laned _ ->
      (* Any negative position is padding: a lane of it advances to 0. *)
      let last =
        Nx.maximum_s (Nx.max ~axes:[ 1 ] ~keepdims:true (pos index)) (-1L)
      in
      let pos = Nx.add_s last 1L in
      let tokens =
        match index.tokens with
        | Tabled t -> Tabled { t with pos }
        | Laned l ->
            check_length ~fn:"advance" ~length:l.length pos;
            Laned { l with pos }
        | (Whole _ | Packed _) as t -> t
      in
      { index with tokens; columns = None; draft = None; resolved = None }

(* The table of each lane. *)
let per_lane ~row table =
  match row with None -> table | Some row -> Nx.take ~axis:0 row table

(* Masks *)

(* Whether a query at [query] sees a key at [keys]: at or before it, and under
   [window] among its last [window]. Elementwise. [query - window] wraps only
   when [query] is below every key, which the causal test hides already, so a
   window wider than every position hides nothing. *)
let within ?window ~keys query =
  let causal = Nx.less_equal keys query in
  match window with
  | None -> causal
  | Some w -> Nx.logical_and causal (Nx.greater keys (Nx.sub query w))

(* {!within} over an attention's pairs ({!visible}): the distance
   [query - keys] is one expression of the pair, so a compiled attention
   computes it per pair and stores nothing of the index beforehand, where
   [query - window] would be stored. Positions and columns are small, so the
   distance never wraps. *)
let within_pair ?window ~keys query =
  let causal = Nx.less_equal keys query in
  match window with
  | None -> causal
  | Some w -> Nx.logical_and causal (Nx.less (Nx.sub query keys) w)

(* [keys] broadcasts against [batch; seq; 1]: the position each key holds. *)
let sees ?window ~keys pos =
  within ?window ~keys (Nx.reshape [| Nx.dim 0 pos; Nx.dim 1 pos; 1 |] pos)

(* The columns [0, context) as [1; context], whole on each device of [like]'s
   placement. *)
let column ~like ~context =
  let at = Nx.beside like in
  Nx.reshape [| 1; context |] (Nx.arange_at at Nx.int64 0 context 1)

(* The least position of each lane's tokens, [batch; 1]: [Int64.max_int] for a
   lane of padding. *)
let least pos =
  Nx.min ~axes:[ 1 ] ~keepdims:true
    (Nx.where (Nx.greater_equal_s pos 0L) pos (Nx.full_like pos Int64.max_int))

(* Where each token's run of consecutive positions begins in its lane, [batch;
   seq]: token [i] at position [p] starts its run at [i - p]. Two tokens of a
   lane are of one sequence when their runs start together. *)
let start pos = Nx.sub (column ~like:pos ~context:(Nx.dim 1 pos)) pos

(* Which of the call's tokens each token sees, [batch; seq; seq]: those of its
   lane at or before its position, under the window, that [related] relates to
   it. *)
let among ?window ~related pos =
  let keys = Nx.reshape [| Nx.dim 0 pos; 1; Nx.dim 1 pos |] pos in
  Nx.logical_and related
    (Nx.logical_and (Nx.greater_equal_s keys 0L) (sees ?window ~keys pos))

(* [related] of {!among} for the tokens of one sequence. *)
let runs pos =
  let b = Nx.dim 0 pos and s = Nx.dim 1 pos in
  let start = start pos in
  Nx.equal (Nx.reshape [| b; s; 1 |] start) (Nx.reshape [| b; 1; s |] start)

(* The position each chosen column stands at, [-1] outside the context. On a
   whole index at stride 1 a column is a token of the lane, which stands at its
   token's position. *)
let chosen index columns =
  let context = context index in
  (* The clamp also materialises a broadcast [columns] before the reshape. *)
  let at = Nx.clamp ~min:0L ~max:(Int64.of_int (context - 1)) columns in
  let at =
    match index.tokens with
    | Tabled _ | Laned _ -> stands ~every:index.every at
    | Whole _ when index.every > 1 -> stands ~every:index.every at
    | Whole pos | Packed pos ->
        let b = Nx.dim 0 at and s = Nx.dim 1 at and k = Nx.dim 2 at in
        Nx.reshape [| b; s; k |]
          (Nx.take_along_axis ~axis:1 (Nx.reshape [| b; s * k |] at) pos)
  in
  Nx.where (inside ~below:context columns) at (Nx.full_like at (-1L))

(* Each lane's table at the index's stride, [batch; width], whose unallocated
   columns are holes, seen by no token. [None] without a table. Lane [b] of a
   room's lanes holds column [j] at slot [b * width + j]: a constant of the
   program, no input. *)
let lane_tables index =
  match (index.tokens, width index) with
  | Tabled { row; table; blocks; _ }, _ ->
      Some (per_lane ~row (table_of index ~table ~blocks))
  | Laned { batch; pos; _ }, Some w ->
      let slots = Nx.arange_at (Nx.beside pos) Nx.int64 0 (batch * w) 1 in
      Some (Nx.reshape [| batch; w |] slots)
  | (Whole _ | Packed _ | Laned _), _ -> None

(* Which of its chosen columns each token sees, [batch; seq; k]. *)
let sees_chosen index columns =
  let pos = pos index in
  let keys = chosen index columns in
  let seen =
    Nx.logical_and
      (Nx.greater_equal_s keys 0L)
      (sees ?window:index.window ~keys pos)
  in
  match index.tokens with
  | (Whole _ | Packed _) when index.every = 1 ->
      (* A chosen token at [p] starts its run at [column - p]. *)
      let b = Nx.dim 0 pos and s = Nx.dim 1 pos in
      let token = Nx.clamp ~min:0L ~max:(Int64.of_int (s - 1)) columns in
      Nx.logical_and seen
        (Nx.equal (Nx.sub token keys) (Nx.reshape [| b; s; 1 |] (start pos)))
  | Whole _ | Packed _ -> seen
  | Tabled _ | Laned _ ->
      (* A chosen hole is seen by no token. *)
      let table = Option.get (lane_tables index) in
      let b = Nx.dim 0 columns and s = Nx.dim 1 columns in
      let k = Nx.dim 2 columns in
      let last = Int64.of_int (Nx.dim 1 table - 1) in
      let at =
        Nx.reshape [| b; s * k |] (Nx.clamp ~min:0L ~max:last columns)
      in
      let named = Nx.greater_equal_s (Nx.take_along_axis ~axis:1 at table) 0L in
      Nx.logical_and seen (Nx.reshape [| b; s; k |] named)

(* [m], [batch; seq; width] over a lane's table columns, and the columns that
   are not holes. *)
let held index m =
  match lane_tables index with
  | None -> m
  | Some t ->
      let t = Nx.reshape [| Nx.dim 0 t; 1; Nx.dim 1 t |] t in
      Nx.logical_and m (Nx.greater_equal_s t 0L)

let mask index =
  let pos = pos index and window = index.window in
  match (index.columns, index.tokens, index.draft) with
  | Some columns, _, _ -> sees_chosen index columns
  | None, (Whole _ | Packed _), _ when index.every = 1 ->
      among ?window ~related:(runs pos) pos
  | None, _, Some { sees = related; slots } ->
      (* The table holds what came before the call's least position. A draft
         token that stores nothing is a hole. *)
      let width = context index - seq index in
      let keys =
        Nx.reshape [| 1; 1; width |] (column ~like:pos ~context:width)
      in
      let before =
        Nx.less keys (Nx.reshape [| Nx.dim 0 pos; 1; 1 |] (least pos))
      in
      let named t = Nx.reshape [| Nx.dim 0 t; 1; Nx.dim 1 t |] t in
      let stored = named (Nx.greater_equal_s slots 0L) in
      Nx.concatenate ~axis:2
        [
          Nx.logical_and before (sees ?window ~keys pos)
          |> held index;
          Nx.logical_and stored (among ?window ~related pos);
        ]
  | None, _, None ->
      let context = context index in
      let keys = stands ~every:index.every (column ~like:pos ~context) in
      held index (sees ?window ~keys:(Nx.reshape [| 1; 1; context |] keys) pos)

(* Pages *)

(* The column that stands at each token's position, or [-1]: at stride [m] only
   a block's last position has one. *)
let own ~every pos =
  if every = 1 then pos
  else
    let m = Int64.of_int every in
    let closes =
      Nx.logical_and
        (Nx.greater_equal_s pos 0L)
        (Nx.equal_s (Nx.mod_s (Nx.add_s pos 1L) m) 0L)
    in
    Nx.where closes (Nx.div_s pos m) (Nx.full_like pos (-1L))

(* The slot the table names at each token's column [at], [-1] where it has
   none. *)
let targets ~at table =
  let slot = Nx.take_along_axis ~axis:1 at table in
  Nx.where (inside ~below:(Nx.dim 1 table) at) slot (Nx.full_like slot (-1L))

(* [table], [batch; context], with [-1] at the columns no token of the lane
   sees: those standing past [upto], [batch; 1], or below the window of the
   lane's least position. *)
let live ?window ~every ~upto ~pos table =
  let context = Nx.dim 1 table in
  let column = stands ~every (column ~like:table ~context) in
  let seen =
    let upto = Nx.less_equal column upto in
    match window with
    | None -> upto
    | Some w -> Nx.logical_and upto (Nx.greater column (Nx.sub (least pos) w))
  in
  Nx.where seen table (Nx.full_like table (-1L))

(* The slot each of the call's tokens stores at, [batch; seq]: under a draft
   the draft's, else the one its table names at its own column. Padding
   stores nothing. *)
let target index ~table =
  let pos = pos index in
  match index.draft with
  | Some { slots; _ } ->
      Nx.where (Nx.greater_equal_s pos 0L) slots (Nx.full_like slots (-1L))
  | None -> targets ~at:(own ~every:index.every pos) table

(* {!pages} of an index with a table and no selection, [table] each lane's. *)
let tabled_pages index table =
  let pos = pos index and window = index.window in
  let every = index.every in
  let last = Nx.max ~axes:[ 1 ] ~keepdims:true pos in
  match index.draft with
  | None -> live ?window ~every ~upto:last ~pos table
  | Some _ ->
      (* The table is read below the lane's least position, the call's tokens
         following it at their slots. *)
      let upto = Nx.minimum (Nx.sub_s (least pos) 1L) last in
      let before = live ?window ~every ~upto ~pos table in
      Nx.concatenate ~axis:1 [ before; target index ~table ]

let pages index =
  match (index.resolved, index.tokens, index.columns) with
  | Some { pages; _ }, _, _ -> pages
  | None, (Tabled _ | Laned _), None ->
      Some (tabled_pages index (Option.get (lane_tables index)))
  | None, (Whole _ | Packed _), _ | None, (Tabled _ | Laned _), Some _ -> None

(* Each lane's count of the columns that stand at or before its greatest
   position, [batch]. Column [j] stands at [j * m + m - 1], so the count is
   [(last + 1) / m]. The clamp keeps a lane of padding at 0, a lane past the
   last column at the width, and [last + 1] from wrapping at int64's greatest
   position. *)
let tabled_lengths index width =
  let every = index.every in
  let last = Nx.max ~axes:[ 1 ] (pos index) in
  let last =
    Nx.clamp ~min:(-1L) ~max:(Int64.of_int ((width * every) - 1)) last
  in
  Nx.div_s (Nx.add_s last 1L) (Int64.of_int every)

let lengths index =
  match (index.resolved, index.tokens, index.columns, index.draft) with
  | Some { lengths; _ }, _, _, _ -> lengths
  | None, (Tabled _ | Laned _), None, None ->
      Some (tabled_lengths index (Option.get (width index)))
  | None, (Whole _ | Packed _), _, _
  | None, (Tabled _ | Laned _), Some _, _
  | None, (Tabled _ | Laned _), None, Some _ ->
      None

(* [mask] over an attention's pairs, [batch; heads; seq; context]. A program
   reads the pair's key as its column, which a compiled attention bounds over
   each tile of keys, and the tokens' positions, arrays of [batch; 1; seq; 1]
   read at its lane and token; nothing of [batch; seq; context] is stored.
   The broadcast to [context] columns checks the keys' width. *)
let visible index =
  let pos = pos index and window = index.window in
  let rows t = Nx.reshape [| Nx.dim 0 t; 1; Nx.dim 1 t; 1 |] t in
  let wide ~context m =
    Nx.broadcast_to [| Nx.dim 0 pos; 1; Nx.dim 1 pos; context |] m
  in
  match (index.columns, index.tokens, index.draft) with
  | None, (Whole _ | Packed _), _ when index.every = 1 ->
      (* A token's sequence is the run of tokens from where it starts, column
         [i - p] for token [i] at position [p], to itself: past itself for
         padding. Within a run, positions differ as columns do. *)
      let start = rows (start pos) and context = seq index in
      fun (p : _ Nx.pair) ->
        let seen = within_pair ?window ~keys:p.k p.q in
        wide ~context (Nx.logical_and (Nx.less_equal start p.k) seen)
  | None, _, None ->
      (* The table is not read: a hole, which {!mask} hides, shows here, and
         a read through {!pages} hides it by its entry. *)
      let query = rows pos and context = context index in
      let every = index.every in
      fun (p : _ Nx.pair) ->
        wide ~context (within_pair ?window ~keys:(stands ~every p.k) query)
  | _ ->
      let m = mask index in
      let m = Nx.reshape [| Nx.dim 0 m; 1; Nx.dim 1 m; Nx.dim 2 m |] m in
      fun _ -> m

(* Pools *)

let tail pool =
  let shape = Nx.shape pool in
  if Array.length shape = 0 then
    invalid_arg "Cache_index.extend: a pool has a slot axis";
  Array.sub shape 1 (Array.length shape - 1)

let ones tail = Array.map (fun _ -> 1) tail

(* [pool] with [values] at the slots [target], [batch; seq]. A store at [-1] is
   dropped. *)
let put ~target values pool =
  let tail = tail pool in
  let tokens = Nx.dim 0 target * Nx.dim 1 target in
  let indices =
    Nx.broadcast_to
      (Array.append [| tokens |] tail)
      (Nx.reshape (Array.append [| tokens |] (ones tail)) target)
  in
  let values = Nx.reshape (Array.append [| tokens |] tail) values in
  Nx.scatter ~axis:0 indices values pool

(* The rows a selection reads, [batch; seq; k] then [tail], zero where a token
   does not see its column. [fetch flat] is the rows at the columns [flat],
   [batch; seq * k] and clamped to the context, as [batch; seq * k] then
   [tail]. *)
let read_chosen index columns ~tail fetch =
  let b = Nx.dim 0 columns and s = Nx.dim 1 columns and k = Nx.dim 2 columns in
  let last = Int64.of_int (context index - 1) in
  (* The clamp also materialises a broadcast [columns] before the reshape. *)
  let flat = Nx.reshape [| b; s * k |] (Nx.clamp ~min:0L ~max:last columns) in
  let rows = fetch flat in
  let live = Nx.reshape [| b; s * k |] (sees_chosen index columns) in
  Nx.reshape
    (Array.append [| b; s; k |] tail)
    (Nx.where
       (Nx.reshape (Array.append [| b; s * k |] (ones tail)) live)
       rows (Nx.zeros_like rows))

(* The rows of [values], [batch; seq] then [tail], at the tokens [token],
   [batch; n]. *)
let rows_at ~tail values token =
  let indices =
    Nx.broadcast_to
      (Array.append (Nx.shape token) tail)
      (Nx.reshape (Array.append (Nx.shape token) (ones tail)) token)
  in
  Nx.take_along_axis ~axis:1 indices values

(* On a whole index, the token of each lane at the position the columns [flat],
   [batch; n], stand at, outside the lane when the lane does not hold it. Lanes
   are padded on the left, so position [p] is token [p + pad]. *)
let closing ~every ~pos flat =
  let seq = Nx.dim 1 pos in
  let last = Nx.slice [ A; R (seq - 1, seq) ] pos in
  Nx.add (stands ~every flat) (Nx.rsub_s (Int64.of_int (seq - 1)) last)

(* The rows of [pool] at the slots [table] names at the columns [flat], [batch;
   n], as [batch; n] then [tail]: zero at an unallocated one. *)
let from_pool table pool flat =
  Nx.take ~axis:0 (Nx.take_along_axis ~axis:1 flat table) pool

(* A room's lanes address the room's slots alone. *)
let check_slots ~fn index slots =
  match (index.tokens, width index) with
  | Laned { batch; _ }, Some w when slots <> batch * w ->
      invalid "Cache_index.%s: a pool of %d slots, the room's has %d" fn slots
        (batch * w)
  | _ -> ()

let check ~fn index values pool =
  if Nx.shape values <> Array.append [| batch index; seq index |] (tail pool)
  then
    invalid "Cache_index.%s: values must have shape [%d; %d] then the pool's" fn
      (batch index) (seq index);
  check_slots ~fn index (Nx.dim 0 pool)

(* The slot each of the call's tokens stores at, [None] on a whole or packed
   index, which stores nothing. *)
let slots index =
  match (index.resolved, index.tokens) with
  | Some { stores; _ }, _ -> Some stores
  | None, (Whole _ | Packed _) -> None
  | None, (Tabled _ | Laned _) ->
      Some (target index ~table:(Option.get (lane_tables index)))

let store index values pool =
  check ~fn:"store" index values pool;
  match slots index with
  | None -> pool
  | Some target -> put ~target values pool

let extend index values pool =
  check ~fn:"extend" index values pool;
  let tail = tail pool and every = index.every in
  match (index.tokens, index.columns) with
  | (Whole _ | Packed _), None when every = 1 -> (values, pool)
  | (Whole pos | Packed pos), None ->
      let context = context index in
      let flat =
        Nx.broadcast_to [| batch index; context |] (column ~like:pos ~context)
      in
      (rows_at ~tail values (closing ~every ~pos flat), pool)
  | (Whole pos | Packed pos), Some columns ->
      (* A column a token sees is one of its lane's tokens, or a block one of
         them closes. *)
      let fetch flat =
        let token = if every = 1 then flat else closing ~every ~pos flat in
        rows_at ~tail values token
      in
      (read_chosen index columns ~tail fetch, pool)
  | (Tabled _ | Laned _), None ->
      let pool = store index values pool in
      (Nx.take ~axis:0 (Option.get (pages index)) pool, pool)
  | (Tabled _ | Laned _), Some columns ->
      let pool = store index values pool in
      let table = Option.get (lane_tables index) in
      (read_chosen index columns ~tail (from_pool table pool), pool)

(* Rings *)

(* [m], [batch; n], against rows of [batch; n] then [tail]. *)
let across ~tail m = Nx.reshape (Array.append (Nx.shape m) (ones tail)) m

(* Every column after a token holds the next position, so a lane's tokens are
   its last columns and one run of positions. A call of one token has no such
   column. *)
let check_run pos =
  let seq = Nx.dim 1 pos in
  let before = Nx.slice [ A; R (0, seq - 1) ] pos in
  let here = Nx.slice [ A; R (1, seq) ] pos in
  let ok =
    Nx.logical_or (Nx.less_s before 0L) (Nx.equal here (Nx.add_s before 1L))
  in
  Nx.check
    Nx.Ptree.(pair tensor tensor)
    ok (before, here)
    (fun at (before, here) ->
      Invalid_argument
        (Printf.sprintf
           "Cache_index.recent: lane %d holds position %Ld after position %Ld: \
            a lane's tokens follow its padding at consecutive positions"
           at.(0) (Nx.item [] here) (Nx.item [] before)))

let recent ~reach index values ring =
  if Option.is_some index.draft then
    invalid_arg "Cache_index.recent: the index is a draft";
  let whole =
    match index.tokens with
    | Packed _ ->
        invalid_arg "Cache_index.recent: a packed lane holds several sequences"
    | Whole _ -> true
    | Tabled _ | Laned _ -> false
  in
  let batch = batch index and seq = seq index in
  let shape = Nx.shape ring in
  if Array.length shape < 2 || shape.(0) <> batch then
    invalid "Cache_index.recent: ring must have shape [%d; r] then a value's"
      batch;
  let r = shape.(1) and tail = Array.sub shape 2 (Array.length shape - 2) in
  if reach < 1 || reach > r then
    invalid
      "Cache_index.recent: reach must be in [1, %d], the ring's slots, got %d" r
      reach;
  if Nx.shape values <> Array.append [| batch; seq |] tail then
    invalid
      "Cache_index.recent: values must have shape [%d; %d] then a ring slot's"
      batch seq;
  let pos = positions index in
  if seq > 1 && not whole then check_run pos;
  let real = Nx.greater_equal_s pos 0L in
  (* Column [c] of [seen] is the lane's token [c - reach]. The call's tokens are
     read by gathers at it, which read zero and no token outside the call: a pad
     of a value the program computes is stored before it is read. *)
  let wide = [| batch; reach + seq |] in
  let c = Nx.broadcast_to wide (column ~like:pos ~context:(reach + seq)) in
  let token = Nx.sub_s c (Int64.of_int reach) in
  let fed = rows_at ~tail values token in
  let tokens = across ~tail (Nx.take_along_axis ~axis:1 token real) in
  let zeros = Nx.zeros_like fed in
  (* On a whole index every lane starts at 0, and nothing is kept. *)
  if whole then (Nx.where tokens fed zeros, ring)
  else begin
    let slots = Int64.of_int r in
    (* A lane's last token is its last column, at position [last]: [-1] for a
       lane of padding, whose columns then all stand before 0. No reduction over
       the lane's tokens finds it. *)
    let last = Nx.slice [ A; R (seq - 1, seq) ] pos in
    (* Column [c] stands at position [at]. A lane's history is the columns from
       its first token's on, where [begun] holds, that hold no token. With seq
       3, reach 2 and a lane of 2 tokens at positions 5 and 6, columns 0 to 4
       stand at positions 2 to 6, [begun] holds from column 1, and the tokens
       are columns 3 and 4: the history is columns 1 and 2. *)
    let at = Nx.add last (Nx.sub_s c (Int64.of_int (reach + seq - 1))) in
    let begun =
      Nx.logical_or
        (Nx.greater_equal_s c (Int64.of_int seq))
        (Nx.take_along_axis ~axis:1 c real)
    in
    let held = Nx.logical_and begun (Nx.greater_equal_s at 0L) in
    let kept = rows_at ~tail ring (Nx.mod_s (Nx.maximum_s at 0L) slots) in
    let seen = Nx.where tokens fed (Nx.where (across ~tail held) kept zeros) in
    (* Slot [s] holds the position [back] before the lane's last, which this
       call stores when the lane's token [seq - 1 - back] is one: a token
       outside the call reads as none. Operands stay non-negative, as [mod] has
       its dividend's sign. *)
    let back =
      Nx.mod_s
        (Nx.add_s
           (Nx.sub
              (Nx.mod_s (Nx.maximum_s last 0L) slots)
              (column ~like:pos ~context:r))
           slots)
        slots
    in
    let token = Nx.rsub_s (Int64.of_int (seq - 1)) back in
    let stored = across ~tail (Nx.take_along_axis ~axis:1 token real) in
    (seen, Nx.where stored (rows_at ~tail values token) ring)
  end

(* Sequence state *)

(* Whether [index] keeps a [Sequence] state, in a pool [p] of the room's slots,
   as a room's lanes do, or reads zero and keeps nothing, as a whole index
   does. *)
let kept ~fn index p =
  if Option.is_some index.draft then
    invalid "Cache_index.%s: the index is a draft" fn;
  if Array.length (Nx.shape p.entries) = 0 then
    invalid "Cache_index.%s: a pool has a slot axis" fn;
  match index.tokens with
  | Whole _ | Packed _ -> false
  | Tabled _ ->
      invalid "Cache_index.%s: the index has no table for the Sequence store" fn
  | Laned { batch; _ } ->
      let slots = Nx.dim 0 p.entries in
      if slots <> batch then
        invalid "Cache_index.%s: a pool of %d slots, the room's has %d" fn slots
          batch;
      true

(* [m], [batch; 1], against [x], [batch; entry...]. *)
let per_entry m x =
  let rank = Array.length (Nx.shape x) in
  Nx.reshape (Array.init rank (fun a -> if a = 0 then Nx.dim 0 m else 1)) m

let read index p =
  let x = p.entries in
  if not (kept ~fn:"read" index p) then
    let shape = Array.append [| batch index |] (tail x) in
    Nx.zeros_at (Nx.Placement.uncut ~axis:0 (Nx.placement x)) (Nx.dtype x) shape
  else
    (* A lane reads its state unless it starts its sequence, at position 0, or
       is padding, whose least position is [Int64.max_int]. *)
    let least = least (pos index) in
    let carried =
      Nx.logical_and (Nx.greater_s least 0L) (Nx.less_s least Int64.max_int)
    in
    Nx.where (per_entry carried x) x (Nx.zeros_like x)

let write index p u =
  let x = p.entries in
  let keeps = kept ~fn:"write" index p in
  if Nx.shape u <> Array.append [| batch index |] (tail x) then
    invalid "Cache_index.write: u must have shape [%d] then the pool's entry"
      (batch index);
  if not keeps then p
  else
    (* A lane with a token writes; a lane of padding keeps its slot. *)
    let fed =
      Nx.greater_equal_s (Nx.max ~axes:[ 1 ] ~keepdims:true (pos index)) 0L
    in
    { p with entries = Nx.where (per_entry fed x) u x }

(* A layer's store *)

(* [index] read in blocks of [m] positions, as a store in blocks reads it. *)
let in_blocks ~fn m index =
  if m = index.every then index
  else begin
    if index.every <> 1 then
      invalid "%s: the index reads blocks of %d positions, the store %d" fn
        index.every m;
    (match index.tokens with
    | Tabled { blocks; _ } when not (List.mem_assoc m blocks) ->
        invalid
          "%s: the index lacks the store, a table of blocks of %d positions" fn
          m
    | Packed _ -> invalid "%s: a packed index reads no blocks" fn
    | Tabled _ | Whole _ | Laned _ -> ());
    if Option.is_some index.draft then invalid "%s: a draft reads no blocks" fn;
    if Option.is_some index.columns then
      invalid "%s: an index that selects columns reads no blocks" fn;
    { index with every = m; resolved = None }
  end

(* The columns of [only], the positions each token reads, [-1] for none. On a
   whole index at stride 1 a column is a token of the lane, which is padded on
   the left: position [p] is token [p + pad]. *)
let only_columns index only =
  let none = Nx.full_like only (-1L) in
  let real = Nx.greater_equal_s only 0L in
  let every = Int64.of_int index.every in
  match index.tokens with
  | Whole pos when index.every = 1 ->
      let seq = Nx.dim 1 pos in
      let last = Nx.slice [ A; R (seq - 1, seq) ] pos in
      let pad = Nx.rsub_s (Int64.of_int (seq - 1)) last in
      let pad = Nx.reshape [| Nx.dim 0 pos; 1; 1 |] pad in
      Nx.where real (Nx.add only pad) none
  | _ when index.every = 1 -> Nx.where real only none
  | _ -> Nx.where real (Nx.div_s only every) none

let for_store ~fn ?only (Positions { reach; every; context } : _ store) index =
  (match reach with
  | Some w when w <= 0 -> invalid "%s: the store's reach must be positive" fn
  | _ -> ());
  if every <= 0 || context <= 0 then
    invalid "%s: the store's every and context must be positive, got %d and %d"
      fn every context;
  if Option.is_some index.window then
    invalid "%s: the index has a window; the cache's store gives the reach" fn;
  let index = in_blocks ~fn every index in
  let width =
    match (index.tokens, width index) with
    | (Whole pos | Packed pos), _ -> columns ~every (Nx.dim 1 pos)
    | _, w -> Option.value w ~default:0
  in
  let most = columns ~every context in
  if width > most then
    invalid "%s: the index is %d columns wide, past the store's %d" fn width
      most;
  let index = match reach with Some w -> window w index | None -> index in
  match only with
  | None -> index
  | Some only ->
      if Option.is_some index.draft then
        invalid "%s: only is given in a tree" fn;
      (match index.tokens with
      | Packed _ -> invalid "%s: only is given on a packed index" fn
      | Whole _ | Tabled _ | Laned _ -> ());
      (match Nx.shape only with
      | [| b; s; k |] when b = batch index && s = seq index && k > 0 -> ()
      | _ ->
          invalid "%s: only must have shape [%d; %d; n], n > 0" fn (batch index)
            (seq index));
      let columns = only_columns index only in
      { index with columns = Some columns; resolved = None }

(* Structure *)

let resolve index =
  match (index.resolved, slots index) with
  | Some _, _ | None, None -> index
  | None, Some stores ->
      let resolved = { stores; pages = pages index; lengths = lengths index } in
      { index with resolved = Some resolved }

module Walked = struct
  let block c (m, blocks) =
    let open Nx.Ptree.Walk in
    let m = int c m in
    (m, tensor c blocks)

  let tokens c tokens =
    let open Nx.Ptree.Walk in
    match tokens with
    | Whole pos ->
        case c "whole";
        Whole (field c "pos" tensor pos)
    | Packed pos ->
        case c "packed";
        Packed (field c "pos" tensor pos)
    | Tabled { row; pos; table; blocks } ->
        case c "tabled";
        let row = field c "row" (option tensor) row in
        let pos = field c "pos" tensor pos in
        let table = field c "table" tensor table in
        let blocks = field c "blocks" (list block) blocks in
        Tabled { row; pos; table; blocks }
    | Laned { batch; length; pos } ->
        case c "lanes";
        let batch = field c "batch" int batch in
        let length = field c "length" int length in
        let pos = field c "pos" tensor pos in
        Laned { batch; length; pos }

  let draft c { slots; sees } =
    let open Nx.Ptree.Walk in
    let slots = field c "slots" tensor slots in
    let sees = field c "sees" tensor sees in
    { slots; sees }

  let resolved c { stores; pages; lengths } =
    let open Nx.Ptree.Walk in
    let stores = field c "stores" tensor stores in
    let pages = field c "pages" (option tensor) pages in
    let lengths = field c "lengths" (option tensor) lengths in
    { stores; pages; lengths }

  let walk c x =
    let open Nx.Ptree.Walk in
    let tokens = field c "tokens" tokens x.tokens in
    let every = field c "every" int x.every in
    let window = field c "window" (option tensor) x.window in
    let columns = field c "columns" (option tensor) x.columns in
    let draft = field c "draft" (option draft) x.draft in
    let resolved = field c "resolved" (option resolved) x.resolved in
    { tokens; every; window; columns; draft; resolved }
end

let walk = Walked.walk

let place at index =
  Nx.Ptree.place_fixed walk Nx.Placement.(closed (uncut at)) index
