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

(* The tags a pool's walk reports, which {!stores} reads back. *)
let positions_tag = "Cache_index.Positions"
let sequence_tag = "Cache_index.Sequence"

(* A store's fields are reported, never changed, so the walk returns the store
   it is given: a compiled step walks its pools at every call. *)
let walk_store (type k) c (s : k store) : k store =
  let open Nx.Ptree.Walk in
  match s with
  | Positions { reach; every; context } ->
      case c positions_tag;
      ignore (field c "reach" (option int) reach);
      ignore (field c "every" int every);
      ignore (field c "context" int context);
      s
  | Sequence ->
      case c sequence_tag;
      s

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

let check_store (type k) ~fn (store : k store) =
  match store with
  | Sequence -> ()
  | Positions { reach; every; context } ->
      let reach = Option.value reach ~default:1 in
      if reach <= 0 || every <= 0 || context <= 0 then
        invalid
          "%s: a Positions store's fields must be positive, got reach %d, \
           every %d and context %d"
          fn reach every context

let pool (type k) ?cut room dt (store : k store) entry =
  check_store ~fn:"Cache_index.pool" store;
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
let reported steps =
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

let stores s x =
  let of_array =
    List.map
      (fun (path, store) ->
        match store with
        | Some store -> store
        | None ->
            invalid "Cache_index.stores: the array at %s is in no pool"
              (if Nx.Ptree.Path.(equal path root) then "the root"
               else Nx.Ptree.Path.to_string path))
      (reported (Nx.Ptree.visits s x))
  in
  let bytes =
    List.rev (Nx.Ptree.fold s (fun _ x acc -> entry_bytes x :: acc) x [])
  in
  (* Each array adds its bytes to its store's, a store first met appended. *)
  let add acc (store, n) =
    if List.mem_assoc store acc then
      List.map (fun (s, m) -> if s = store then (s, m + n) else (s, m)) acc
    else acc @ [ (store, n) ]
  in
  List.fold_left add [] (List.combine of_array bytes)

(* Indices *)

(* What {!make} computes for one store, once a call. *)
type 'd held =
  | Columns of {
      writes : 'd Nx.int64_t;
          (* [batch; seq]: the slot each token writes, [-1] for none. *)
      pages : 'd Nx.int64_t;
          (* [batch; width]: the slot each lane reads at each column, [-1] at
             one it does not read; in a tree [batch; width + seq], the call's
             tokens' slots last. *)
      lengths : 'd Nx.int64_t option;
          (* [batch]: the columns at or before each lane's last position; [None]
             in a tree. *)
    }
  | State of { read : 'd Nx.int64_t; write : 'd Nx.int64_t }
    (* [batch] each: the slot each lane's state is read at and written at, [-1]
       for none. *)
  | Refused (* A store in blocks or the [Sequence] store, in a tree. *)

type 'd t =
  | Whole of 'd Nx.int64_t
  | Packed of 'd Nx.int64_t
  | Laned of { batch : int; length : int; pos : 'd Nx.int64_t }
  | Made of {
      row : bool;
      pos : 'd Nx.int64_t;
      sees : 'd Nx.bool_t option;
      held : (any_store * 'd held) list;
    }

let positions = function
  | Whole pos | Packed pos | Laned { pos; _ } | Made { pos; _ } -> pos

let batch index = Nx.dim 0 (positions index)
let seq index = Nx.dim 1 (positions index)

(* The columns [0, n) as [1; n], whole on each device of [like]'s placement. *)
let column ~like n =
  Nx.reshape [| 1; n |] (Nx.arange_at (Nx.beside like) Nx.int64 0 n 1)

(* Padding as [-1], whatever negative number states it. *)
let padded pos = Nx.maximum_s pos (-1L)

(* The positions [0, seq) of [batch] lanes, beside [like]. *)
let counting ~like ~batch ~seq =
  Nx.broadcast_to [| batch; seq |] (column ~like seq)

let empty_room at = { at; cut = None; size = Counts (fun _ -> 0) }

let whole x =
  match Nx.shape x with
  | s when Array.length s >= 2 && s.(0) > 0 && s.(1) > 0 ->
      let pos = counting ~like:x ~batch:s.(0) ~seq:s.(1) in
      (Whole pos, empty_room (Nx.beside x))
  | _ ->
      invalid_arg
        "Cache_index.whole: x must have shape [batch; seq; ...], neither empty"

let packed pos =
  match Nx.shape pos with
  | [| b; s |] when b > 0 && s > 0 ->
      (Packed (padded pos), empty_room (Nx.beside pos))
  | _ ->
      invalid_arg
        "Cache_index.packed: pos must have shape [batch; seq], neither empty"

(* A room's lanes hold no position at or past its length. *)
let check_length ~length pos =
  let ok = Nx.less_s pos (Int64.of_int length) in
  Nx.check Nx.Ptree.tensor ok pos (fun at p ->
      Invalid_argument
        (Printf.sprintf
           "Cache_index.lanes: token %d of lane %d is at position %Ld, at or \
            past the room's length %d"
           at.(1) at.(0) (Nx.item [] p) length))

let lanes room pos =
  match room.size with
  | Counts _ -> invalid_arg "Cache_index.lanes: the room is not of Lanes"
  | Lanes { batch; length } ->
      (match Nx.shape pos with
      | [| b; s |] when b = batch && s > 0 -> ()
      | _ ->
          invalid "Cache_index.lanes: pos must have shape [%d; seq], seq > 0"
            batch);
      check_length ~length pos;
      Laned { batch; length; pos = padded pos }

(* Addressing *)

(* The position each column stands at, its block's last: a block is written by
   its last token and seen from it on. At [every = 1] a column is its
   position. *)
let stands ~every columns =
  if every = 1 then columns
  else
    Nx.add_s (Nx.mul_s columns (Int64.of_int every)) (Int64.of_int (every - 1))

(* The column of each token that writes, or [-1]: at [every] above 1 only a
   block's last position has one. *)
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

let inside ~below t =
  Nx.logical_and (Nx.greater_equal_s t 0L) (Nx.less_s t (Int64.of_int below))

(* The least position of each lane's tokens, [batch; 1]: [Int64.max_int] for a
   lane of padding. *)
let least pos =
  Nx.min ~axes:[ 1 ] ~keepdims:true
    (Nx.where (Nx.greater_equal_s pos 0L) pos (Nx.full_like pos Int64.max_int))

(* Each lane's last position, [batch; 1], [-1] for a lane of padding. *)
let last pos = Nx.max ~axes:[ 1 ] ~keepdims:true pos

(* [table], [batch; width], with [-1] at the columns no token of the lane reads:
   those standing past [upto], [batch; 1], or below [reach] of the lane's least
   position. *)
let live ?reach ~every ~upto ~pos table =
  let column = stands ~every (column ~like:table (Nx.dim 1 table)) in
  let read = Nx.less_equal column upto in
  let read =
    match reach with
    | None -> read
    | Some w ->
        Nx.logical_and read
          (Nx.greater column (Nx.sub_s (least pos) (Int64.of_int w)))
  in
  Nx.where read table (Nx.full_like table (-1L))

(* Each lane's count of the columns that stand at or before its last position,
   [batch]. Column [j] stands at [j * m + m - 1], so the count is [(last + 1) /
   m]. The clamp keeps a lane of padding at 0 and a lane past the last column at
   the width. *)
let counted ~every ~width pos =
  let last = Nx.max ~axes:[ 1 ] pos in
  let last =
    Nx.clamp ~min:(-1L) ~max:(Int64.of_int ((width * every) - 1)) last
  in
  Nx.div_s (Nx.add_s last 1L) (Int64.of_int every)

(* The slot each token writes, [batch; seq], [-1] for none: the one [lanes]
   names at its column [at], in [batch; width]. *)
let targets ~at lanes =
  let slot = Nx.take_along_axis ~axis:1 (Nx.maximum_s at 0L) lanes in
  Nx.where (inside ~below:(Nx.dim 1 lanes) at) slot (Nx.full_like slot (-1L))

(* {!make} *)

let columns_of (Any s) =
  match s with
  | Positions { every; context; _ } -> columns ~every context
  | Sequence -> 1

let pp_store ppf (Any s) =
  match s with
  | Positions { reach; every; context } ->
      Format.fprintf ppf "Positions { reach = %s; every = %d; context = %d }"
        (match reach with
        | None -> "None"
        | Some w -> Printf.sprintf "Some %d" w)
        every context
  | Sequence -> Format.pp_print_string ppf "Sequence"

let store_name s = Format.asprintf "%a" pp_store s

(* Whether a store is written by one lane a row at most: in blocks, or the
   [Sequence] store. *)
let one_lane_a_row (Any s) =
  match s with Positions { every; _ } -> every > 1 | Sequence -> true

(* [table], [rows; width], with [cells.(i)] naming [slots.(i)], [cells] and
   [slots] of one shape: a cell of [-1] names nothing. *)
let name_cells table cells slots =
  let cells =
    Nx.where (Nx.greater_equal_s slots 0L) cells (Nx.full_like cells (-1L))
  in
  let flat = Nx.reshape [| -1 |] in
  Nx.reshape (Nx.shape table)
    (Nx.scatter ~axis:0 (flat cells) (flat slots) (flat table))

let check_made ~batch ~seq ?row ?sees stores =
  let rows = ref None in
  let seen = ref [] in
  List.iter
    (fun ((Any s as store), table, slots) ->
      check_store ~fn:"Cache_index.make" s;
      if List.mem store !seen then
        invalid "Cache_index.make: the store %s appears twice"
          (store_name store);
      seen := store :: !seen;
      let r, w =
        match Nx.shape table with
        | [| r; w |] when r > 0 && w > 0 -> (r, w)
        | _ ->
            invalid
              "Cache_index.make: the table of %s must have shape [rows; \
               width], neither empty"
              (store_name store)
      in
      (match !rows with
      | Some r' when r' <> r ->
          invalid "Cache_index.make: tables of %d and %d rows" r' r
      | _ -> rows := Some r);
      if w > columns_of store then
        invalid "Cache_index.make: a table of %d columns for %s, of %d" w
          (store_name store) (columns_of store);
      let lanes =
        match store with Any Sequence -> 1 | Any (Positions _) -> seq
      in
      if Nx.shape slots <> [| batch; lanes |] then
        invalid "Cache_index.make: the slots of %s must have shape [%d; %d]"
          (store_name store) batch lanes)
    stores;
  (match (row, !rows) with
  | Some row, _ when Nx.shape row <> [| batch |] ->
      invalid "Cache_index.make: row must have shape [%d]" batch
  | _ -> ());
  (match sees with
  | Some s when Nx.shape s <> [| batch; seq; seq |] ->
      invalid "Cache_index.make: sees must have shape [%d; %d; %d]" batch seq
        seq
  | _ -> ());
  !rows

(* No token's column is at or past [width] columns of blocks of [every]. *)
let check_columns pos ~every ~width =
  let most = width * every in
  Nx.check Nx.Ptree.tensor
    (Nx.less_s pos (Int64.of_int most))
    pos
    (fun at p ->
      Invalid_argument
        (Printf.sprintf
           "Cache_index.make: token %d of lane %d is at position %Ld, past a \
            table of %d columns of %d positions"
           at.(1) at.(0) (Nx.item [] p) width every))

(* No two lanes with tokens name one row. *)
let check_rows row ~fed =
  let b = Nx.dim 0 row in
  let col t = Nx.reshape [| b; 1 |] t and line t = Nx.reshape [| 1; b |] t in
  let lanes = Nx.reshape [| b |] (column ~like:row b) in
  let other = Nx.not_equal (col lanes) (line lanes) in
  let clash =
    Nx.logical_and other
      (Nx.logical_and
         (Nx.equal (col row) (line row))
         (Nx.logical_and (col fed) (line fed)))
  in
  Nx.check Nx.Ptree.tensor (Nx.logical_not clash) (col row) (fun at r ->
      Invalid_argument
        (Printf.sprintf
           "Cache_index.make: lanes %d and %d both name row %Ld beside a store \
            in blocks or the Sequence store"
           at.(0) at.(1) (Nx.item [] r)))

(* The addresses of a [Positions] store of [every] positions a column. *)
let held_columns ~reach ~every ~tree ~lane ~valid ~pos ~table ~slots =
  let width = Nx.dim 1 table in
  let lane_table t =
    let rows = Nx.take ~axis:0 lane t in
    Nx.where
      (Nx.reshape [| Nx.dim 0 rows; 1 |] valid)
      rows (Nx.full_like rows (-1L))
  in
  match tree with
  | Some _ ->
      (* The table is read below each lane's least position; the call's tokens
         follow at their slots, written by every token with a position. *)
      let writes =
        Nx.where (Nx.greater_equal_s pos 0L) slots (Nx.full_like slots (-1L))
      in
      let upto = Nx.minimum (Nx.sub_s (least pos) 1L) (last pos) in
      let before = live ?reach ~every ~upto ~pos (lane_table table) in
      let pages = Nx.concatenate ~axis:1 [ before; writes ] in
      (Columns { writes; pages; lengths = None }, table)
  | None ->
      let at = own ~every pos in
      let writes =
        Nx.where (inside ~below:width at) slots (Nx.full_like slots (-1L))
      in
      let b = Nx.dim 0 pos in
      let cells =
        Nx.add (Nx.mul_s (Nx.reshape [| b; 1 |] lane) (Int64.of_int width)) at
      in
      let table = name_cells table cells writes in
      let pages = live ?reach ~every ~upto:(last pos) ~pos (lane_table table) in
      let lengths = Some (counted ~every ~width pos) in
      (Columns { writes; pages; lengths }, table)

(* The addresses of the [Sequence] store: a lane reads its row's cell before the
   call and writes its own slot, which the cell then names. *)
let held_state ~lane ~valid ~fed ~table ~slots =
  let rows = Nx.dim 0 table in
  let cell = Nx.reshape [| rows |] table in
  let none t = Nx.full_like t (-1L) in
  let read = Nx.take ~axis:0 lane cell in
  let read = Nx.where valid read (none read) in
  let slots = Nx.reshape [| Nx.dim 0 slots |] slots in
  let write = Nx.where fed slots (none slots) in
  let cells = Nx.where fed lane (none lane) in
  let table = name_cells table cells write in
  (State { read; write }, table)

let make ?row ?sees ~pos stores =
  let batch, seq =
    match Nx.shape pos with
    | [| b; s |] when b > 0 && s > 0 -> (b, s)
    | _ ->
        invalid_arg
          "Cache_index.make: pos must have shape [batch; seq], neither empty"
  in
  let rows = check_made ~batch ~seq ?row ?sees stores in
  (* Each lane's row, and whether it names one: a lane whose row is outside the
     tables is padding throughout. *)
  let lane =
    match row with
    | Some r -> r
    | None -> Nx.reshape [| batch |] (column ~like:pos batch)
  in
  let valid =
    match rows with
    | Some r -> inside ~below:r lane
    | None -> Nx.greater_equal_s lane 0L
  in
  let pos =
    padded
      (Nx.where (Nx.reshape [| batch; 1 |] valid) pos (Nx.full_like pos (-1L)))
  in
  let fed = Nx.greater_equal_s (Nx.max ~axes:[ 1 ] pos) 0L in
  let tree = sees in
  let positions_widths =
    List.filter_map
      (fun (Any s, table, _) ->
        match s with
        | Positions { every; _ } -> Some (every, Nx.dim 1 table)
        | Sequence -> None)
      stores
  in
  List.iter
    (fun (every, width) -> check_columns pos ~every ~width)
    positions_widths;
  if
    Option.is_some row && Option.is_none tree
    && List.exists (fun (s, _, _) -> one_lane_a_row s) stores
  then check_rows lane ~fed;
  let address (store, table, slots) =
    match (store, tree) with
    | Any (Positions { every; _ }), Some _ when every > 1 -> (Refused, table)
    | Any Sequence, Some _ -> (Refused, table)
    | Any (Positions { reach; every; _ }), _ ->
        held_columns ~reach ~every ~tree ~lane ~valid ~pos ~table ~slots
    | Any Sequence, None -> held_state ~lane ~valid ~fed ~table ~slots
  in
  let held, tables =
    List.split
      (List.map
         (fun ((store, _, _) as s) ->
           let h, table = address s in
           ((store, h), table))
         stores)
  in
  (Made { row = Option.is_some row; pos; sees; held }, tables)

(* Views *)

type 'd view = {
  fn : string; (* The function named by a refusal. *)
  index : 'd t;
  pos : 'd Nx.int64_t;
  every : int;
  reach : int option;
  width : int;
      (* The columns a lane reads, the call's tokens included in a tree. *)
  tree : 'd Nx.bool_t option;
  writes : 'd Nx.int64_t option;
  pages : 'd Nx.int64_t option;
  lengths : 'd Nx.int64_t option;
  only : 'd Nx.int64_t option;
      (* The columns each token reads, [batch; seq; n], [-1] for none. *)
  slots : int option; (* The slots of a room's pool of the store. *)
}

let view ~fn ?only ~slots (Positions { reach; every; context } as store) index =
  check_store ~fn store;
  let pos = positions index in
  let most = columns ~every context in
  let wider w =
    if w > most then
      invalid "%s: the index is %d columns wide, past the store's %d" fn w most
  in
  let plain =
    {
      fn;
      index;
      pos;
      every;
      reach;
      width = 0;
      tree = None;
      writes = None;
      pages = None;
      lengths = None;
      only = None;
      slots = None;
    }
  in
  let v =
    match index with
    | Whole _ ->
        let width = columns ~every (seq index) in
        wider width;
        { plain with width }
    | Packed _ ->
        if every > 1 then invalid "%s: a packed index reads no blocks" fn;
        wider (seq index);
        { plain with width = seq index }
    | Laned { batch; length; _ } ->
        let width = columns ~every length in
        wider width;
        (* Lane [b] holds column [j] at slot [b * width + j]: a constant of the
           program, no input. *)
        let lanes =
          Nx.reshape [| batch; width |]
            (Nx.arange_at (Nx.beside pos) Nx.int64 0 (batch * width) 1)
        in
        {
          plain with
          width;
          writes = Some (targets ~at:(own ~every pos) lanes);
          pages = Some (live ?reach ~every ~upto:(last pos) ~pos lanes);
          lengths = Some (counted ~every ~width pos);
          slots = Some (batch * width);
        }
    | Made { held; sees; _ } -> (
        match List.assoc_opt (Any store) held with
        | None ->
            invalid "%s: the index lacks the store %s" fn
              (store_name (Any store))
        | Some Refused -> invalid "%s: a tree reads no blocks" fn
        | Some (State _) ->
            invalid "%s: the index lacks the store %s" fn
              (store_name (Any store))
        | Some (Columns { writes; pages; lengths }) ->
            (* A cell past the pool names no slot, as [-1] does: every read
               through [pages], chosen or not, sees it as unallocated. *)
            let none = Nx.full_like pages (-1L) in
            let pages =
              Nx.where (Nx.less_s pages (Int64.of_int slots)) pages none
            in
            {
              plain with
              width = Nx.dim 1 pages;
              tree = sees;
              writes = Some writes;
              pages = Some pages;
              lengths;
            })
  in
  match only with
  | None -> v
  | Some only ->
      if Option.is_some v.tree then invalid "%s: only is given in a tree" fn;
      (match index with
      | Packed _ -> invalid "%s: only is given on a packed index" fn
      | Whole _ | Laned _ | Made _ -> ());
      (match Nx.shape only with
      | [| b; s; n |] when b = batch index && s = seq index && n > 0 -> ()
      | _ ->
          invalid "%s: only must have shape [%d; %d; n], n > 0" fn (batch index)
            (seq index));
      let none = Nx.full_like only (-1L) in
      let column =
        if every = 1 then only else Nx.div_s only (Int64.of_int every)
      in
      { v with only = Some (Nx.where (Nx.greater_equal_s only 0L) column none) }

let pages v = match v.only with None -> v.pages | Some _ -> None
let lengths v = match v.only with None -> v.lengths | Some _ -> None

(* Masks *)

(* Whether a query at [query] sees a key at [keys]: at or before it, and within
   [reach] positions ending at it. Elementwise. *)
let within ?reach ~keys query =
  let causal = Nx.less_equal keys query in
  match reach with
  | None -> causal
  | Some w ->
      Nx.logical_and causal (Nx.greater keys (Nx.sub_s query (Int64.of_int w)))

(* {!within} over an attention's pairs ({!visible}): the distance [query - keys]
   is one expression of the pair, so a compiled attention computes it per pair
   and stores nothing beforehand. Positions and columns are small, so the
   distance never wraps. *)
let within_pair ?reach ~keys query =
  let causal = Nx.less_equal keys query in
  match reach with
  | None -> causal
  | Some w ->
      Nx.logical_and causal (Nx.less_s (Nx.sub query keys) (Int64.of_int w))

(* [keys] broadcasts against [batch; seq; 1]: the position each key holds. *)
let sees ?reach ~keys pos =
  within ?reach ~keys (Nx.reshape [| Nx.dim 0 pos; Nx.dim 1 pos; 1 |] pos)

(* Where each token's run of consecutive positions begins in its lane, [batch;
   seq]: token [i] at position [p] starts its run at [i - p]. Two tokens of a
   lane are of one sequence when their runs start together. *)
let start pos = Nx.sub (column ~like:pos (Nx.dim 1 pos)) pos

(* Which of the call's tokens each token sees, [batch; seq; seq]: those of its
   lane at or before its position, within the reach, that [related] relates to
   it. *)
let among ?reach ~related pos =
  let keys = Nx.reshape [| Nx.dim 0 pos; 1; Nx.dim 1 pos |] pos in
  Nx.logical_and related
    (Nx.logical_and (Nx.greater_equal_s keys 0L) (sees ?reach ~keys pos))

(* [related] of {!among} for the tokens of one sequence. *)
let runs pos =
  let b = Nx.dim 0 pos and s = Nx.dim 1 pos in
  let start = start pos in
  Nx.equal (Nx.reshape [| b; s; 1 |] start) (Nx.reshape [| b; 1; s |] start)

(* [m], [batch; seq; width], where a lane's column names a slot. *)
let held v m =
  match v.pages with
  | None -> m
  | Some p ->
      let p = Nx.reshape [| Nx.dim 0 p; 1; Nx.dim 1 p |] p in
      Nx.logical_and m (Nx.greater_equal_s p 0L)

(* Which of its chosen columns each token sees, [batch; seq; n]. *)
let sees_chosen v columns =
  let at = Nx.clamp ~min:0L ~max:(Int64.of_int (v.width - 1)) columns in
  let keys =
    Nx.where
      (inside ~below:v.width columns)
      (stands ~every:v.every at) (Nx.full_like at (-1L))
  in
  let seen =
    Nx.logical_and
      (Nx.greater_equal_s keys 0L)
      (sees ?reach:v.reach ~keys v.pos)
  in
  match v.pages with
  | None -> seen
  | Some pages ->
      (* A chosen column that names no slot is seen by no token. *)
      let b = Nx.dim 0 columns and s = Nx.dim 1 columns in
      let n = Nx.dim 2 columns in
      let flat = Nx.reshape [| b; s * n |] at in
      let named =
        Nx.greater_equal_s (Nx.take_along_axis ~axis:1 flat pages) 0L
      in
      Nx.logical_and seen (Nx.reshape [| b; s; n |] named)

let mask v =
  let pos = v.pos and reach = v.reach in
  match (v.only, v.index, v.tree) with
  | Some columns, _, _ -> sees_chosen v columns
  | None, (Whole _ | Packed _), _ when v.every = 1 ->
      among ?reach ~related:(runs pos) pos
  | None, _, Some related ->
      (* The table holds what came before each lane's least position. *)
      let width = v.width - Nx.dim 1 pos in
      let keys = Nx.reshape [| 1; 1; width |] (column ~like:pos width) in
      let before =
        Nx.less keys (Nx.reshape [| Nx.dim 0 pos; 1; 1 |] (least pos))
      in
      held v
        (Nx.concatenate ~axis:2
           [
             Nx.logical_and before (sees ?reach ~keys pos);
             among ?reach ~related pos;
           ])
  | None, _, None ->
      let keys = stands ~every:v.every (column ~like:pos v.width) in
      held v (sees ?reach ~keys:(Nx.reshape [| 1; 1; v.width |] keys) pos)

(* [mask] over an attention's pairs, [batch; heads; seq; width]. A program reads
   the pair's key as its column, which a compiled attention bounds over each
   tile of keys, and the tokens' positions, arrays of [batch; 1; seq; 1] read at
   its lane and token; nothing of [batch; seq; width] is stored. The broadcast
   to [width] columns checks the keys' width. *)
let visible v =
  let pos = v.pos and reach = v.reach and width = v.width in
  let rows t = Nx.reshape [| Nx.dim 0 t; 1; Nx.dim 1 t; 1 |] t in
  let wide m = Nx.broadcast_to [| Nx.dim 0 pos; 1; Nx.dim 1 pos; width |] m in
  match (v.only, v.index, v.tree) with
  | None, (Whole _ | Packed _), _ when v.every = 1 ->
      (* A token's sequence is the run of tokens from where it starts, column
         [i - p] for token [i] at position [p], to itself: past itself for
         padding. Within a run, positions differ as columns do. *)
      let start = rows (start pos) in
      fun (p : _ Nx.pair) ->
        let seen = within_pair ?reach ~keys:p.k p.q in
        wide (Nx.logical_and (Nx.less_equal start p.k) seen)
  | None, _, None ->
      (* No cell is read: a column whose cell is [-1] shows here, and a read
         through {!pages} hides it by that entry. *)
      let query = rows pos and every = v.every in
      fun (p : _ Nx.pair) ->
        wide (within_pair ?reach ~keys:(stands ~every p.k) query)
  | _ ->
      let m = mask v in
      let m = Nx.reshape [| Nx.dim 0 m; 1; Nx.dim 1 m; Nx.dim 2 m |] m in
      fun _ -> m

(* Pools *)

let tail ~fn pool =
  let shape = Nx.shape pool in
  if Array.length shape = 0 then invalid "%s: a pool has a slot axis" fn;
  Array.sub shape 1 (Array.length shape - 1)

let ones tail = Array.map (fun _ -> 1) tail

(* [pool] with [values] at the slots [target], [batch; seq]. A write at [-1] is
   dropped. *)
let put_at ~target values pool =
  let tail = tail ~fn:"Cache_index" pool in
  let tokens = Nx.dim 0 target * Nx.dim 1 target in
  let indices =
    Nx.broadcast_to
      (Array.append [| tokens |] tail)
      (Nx.reshape (Array.append [| tokens |] (ones tail)) target)
  in
  let values = Nx.reshape (Array.append [| tokens |] tail) values in
  Nx.scatter ~axis:0 indices values pool

(* The rows of [values], [batch; seq] then [tail], at the tokens [token],
   [batch; n]. *)
let rows_at ~tail values token =
  let indices =
    Nx.broadcast_to
      (Array.append (Nx.shape token) tail)
      (Nx.reshape (Array.append (Nx.shape token) (ones tail)) token)
  in
  Nx.take_along_axis ~axis:1 indices values

let check_pool ~fn v values pool =
  let tail = tail ~fn pool in
  let b = Nx.dim 0 v.pos and s = Nx.dim 1 v.pos in
  if Nx.shape values <> Array.append [| b; s |] tail then
    invalid "%s: values must have shape [%d; %d] then the pool's entry" fn b s;
  match v.slots with
  | Some n when Nx.dim 0 pool <> n ->
      invalid "%s: a pool of %d slots, the room's has %d" fn (Nx.dim 0 pool) n
  | _ -> tail

let put v values pool =
  ignore (check_pool ~fn:v.fn v values pool);
  match v.writes with None -> pool | Some target -> put_at ~target values pool

(* The rows of a selection, [batch; seq; n] then [tail], zero where a token does
   not see its column. [fetch flat] is the rows at the columns [flat], [batch;
   seq * n] and clamped to the width, as [batch; seq * n] then [tail]. *)
let read_chosen v columns ~tail fetch =
  let b = Nx.dim 0 columns and s = Nx.dim 1 columns and n = Nx.dim 2 columns in
  let last = Int64.of_int (v.width - 1) in
  let flat = Nx.reshape [| b; s * n |] (Nx.clamp ~min:0L ~max:last columns) in
  let rows = fetch flat in
  let live = Nx.reshape [| b; s * n |] (sees_chosen v columns) in
  Nx.reshape
    (Array.append [| b; s; n |] tail)
    (Nx.where
       (Nx.reshape (Array.append [| b; s * n |] (ones tail)) live)
       rows (Nx.zeros_like rows))

let gather v values pool =
  let tail = check_pool ~fn:v.fn v values pool in
  let pool = put v values pool in
  match (v.pages, v.only) with
  | None, None when v.every = 1 -> (values, pool)
  | None, None ->
      (* On a whole index position [p] is token [p]: block [j] is read from the
         token that closes it, outside the lane when none does. *)
      let flat =
        Nx.broadcast_to
          [| batch v.index; v.width |]
          (column ~like:v.pos v.width)
      in
      (rows_at ~tail values (stands ~every:v.every flat), pool)
  | None, Some columns ->
      let fetch flat = rows_at ~tail values (stands ~every:v.every flat) in
      (read_chosen v columns ~tail fetch, pool)
  | Some pages, None -> (Nx.take ~axis:0 pages pool, pool)
  | Some pages, Some columns ->
      let fetch flat =
        Nx.take ~axis:0 (Nx.take_along_axis ~axis:1 flat pages) pool
      in
      (read_chosen v columns ~tail fetch, pool)

let extend index (p : (_, [ `Positions ]) pool) values =
  let slots = match Nx.shape p.entries with [||] -> 0 | s -> s.(0) in
  let v = view ~fn:"Cache_index.extend" ~slots p.store index in
  let seen, entries = gather v values p.entries in
  (seen, mask v, { p with entries })

(* Sequence state *)

type 'd state_at =
  | Nowhere (* A whole or packed index: zero read, nothing written. *)
  | In_place (* A room's lanes: lane [b]'s state at slot [b]. *)
  | At of { read : 'd Nx.int64_t; write : 'd Nx.int64_t }

let state_at ~fn index (p : (_, [ `Sequence ]) pool) =
  let fn = "Cache_index." ^ fn in
  if Array.length (Nx.shape p.entries) = 0 then
    invalid "%s: a pool has a slot axis" fn;
  match index with
  | Whole _ | Packed _ -> Nowhere
  | Made { sees = Some _; _ } -> invalid "%s: the index is a tree" fn
  | Laned { batch; _ } ->
      let slots = Nx.dim 0 p.entries in
      if slots <> batch then
        invalid "%s: a pool of %d slots, the room's has %d" fn slots batch;
      In_place
  | Made { held; _ } -> (
      match List.assoc_opt (Any Sequence) held with
      | Some (State { read; write }) -> At { read; write }
      | Some (Columns _ | Refused) | None ->
          invalid "%s: the index lacks the Sequence store" fn)

(* [m], [batch], against [x], [batch; entry...]. *)
let per_entry m x =
  let rank = Array.length (Nx.shape x) in
  Nx.reshape (Array.init rank (fun a -> if a = 0 then Nx.dim 0 m else 1)) m

(* A lane reads its state unless it starts its sequence, at position 0, or is
   padding, whose least position is [Int64.max_int]. *)
let carried pos =
  let least = Nx.reshape [| Nx.dim 0 pos |] (least pos) in
  Nx.logical_and (Nx.greater_s least 0L) (Nx.less_s least Int64.max_int)

let read_at at index x =
  let shape = Array.append [| batch index |] (tail ~fn:"Cache_index.read" x) in
  match at with
  | Nowhere ->
      Nx.broadcast_to shape (Nx.zeros_at (Nx.beside x) (Nx.dtype x) [||])
  | In_place ->
      let c = carried (positions index) in
      Nx.where (per_entry c x) x (Nx.zeros_like x)
  | At { read; _ } ->
      let y = Nx.take ~axis:0 read x in
      let c = carried (positions index) in
      Nx.where (per_entry c y) y (Nx.zeros_like y)

let write_at at index x u =
  match at with
  | Nowhere -> x
  | In_place ->
      (* A lane with a token writes; a lane of padding keeps its slot. *)
      let fed = Nx.greater_equal_s (Nx.max ~axes:[ 1 ] (positions index)) 0L in
      Nx.where (per_entry fed x) u x
  | At { write; _ } ->
      let indices = Nx.broadcast_to (Nx.shape u) (per_entry write u) in
      Nx.scatter ~axis:0 indices u x

let read index p = read_at (state_at ~fn:"read" index p) index p.entries

let write index p u =
  let at = state_at ~fn:"write" index p in
  let x = p.entries in
  if
    Nx.shape u
    <> Array.append [| batch index |] (tail ~fn:"Cache_index.write" x)
  then
    invalid "Cache_index.write: u must have shape [%d] then the pool's entry"
      (batch index);
  match at with
  | Nowhere -> p
  | In_place | At _ -> { p with entries = write_at at index x u }

(* Every token after another holds the next position or follows padding, so a
   lane's tokens are its last columns and one run of positions. A call of one
   token has no such pair. *)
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

let recent index tail values =
  (match index with
  | Packed _ ->
      invalid_arg "Cache_index.recent: a packed lane holds several sequences"
  | Whole _ | Laned _ | Made _ -> ());
  let at = state_at ~fn:"recent" index tail in
  let x = tail.entries in
  let shape = Nx.shape x in
  if Array.length shape < 2 then
    invalid_arg
      "Cache_index.recent: tail must have shape [slots; r] then a value's";
  let r = shape.(1) and rest = Array.sub shape 2 (Array.length shape - 2) in
  let b = batch index and s = seq index in
  if Nx.shape values <> Array.append [| b; s |] rest then
    invalid "Cache_index.recent: values must have shape [%d; %d] then a value's"
      b s;
  let pos = positions index in
  (match index with Whole _ -> () | _ -> if s > 1 then check_run pos);
  (* [held] is each lane's history then its tokens, [batch; r + seq]: column [c]
     of [seen] is column [c - pad] of it, [pad] the lane's padding, and zero
     before. *)
  let history = read_at at index x in
  let held = Nx.concatenate ~axis:1 [ history; values ] in
  let pad =
    Nx.sum ~axes:[ 1 ] ~keepdims:true (Nx.cast Nx.int64 (Nx.less_s pos 0L))
  in
  let c = Nx.broadcast_to [| b; r + s |] (column ~like:pos (r + s)) in
  let from = Nx.sub c pad in
  let from = Nx.where (Nx.less_s from (Int64.of_int r)) from c in
  let fed = rows_at ~tail:rest held from in
  let seen =
    Nx.where
      (Nx.reshape
         (Array.append [| b; r + s |] (ones rest))
         (Nx.greater_equal c pad))
      fed (Nx.zeros_like fed)
  in
  let last = Nx.slice [ A; R (s, r + s) ] seen in
  (seen, { tail with entries = write_at at index x last })

(* Structure *)

module Walked = struct
  let held c h =
    let open Nx.Ptree.Walk in
    match h with
    | Columns { writes; pages; lengths } ->
        case c "columns";
        let writes = field c "writes" tensor writes in
        let pages = field c "pages" tensor pages in
        let lengths = field c "lengths" (option tensor) lengths in
        Columns { writes; pages; lengths }
    | State { read; write } ->
        case c "state";
        let read = field c "read" tensor read in
        let write = field c "write" tensor write in
        State { read; write }
    | Refused ->
        case c "refused";
        Refused

  let entry c (Any s, h) =
    let s = Nx.Ptree.Walk.field c "store" walk_store s in
    (Any s, Nx.Ptree.Walk.field c "addresses" held h)

  let walk c x =
    let open Nx.Ptree.Walk in
    match x with
    | Whole pos ->
        case c "whole";
        Whole (field c "pos" tensor pos)
    | Packed pos ->
        case c "packed";
        Packed (field c "pos" tensor pos)
    | Laned { batch; length; pos } ->
        case c "lanes";
        let batch = field c "batch" int batch in
        let length = field c "length" int length in
        Laned { batch; length; pos = field c "pos" tensor pos }
    | Made { row; pos; sees; held } ->
        case c "made";
        let row = field c "row" int (Bool.to_int row) = 1 in
        let pos = field c "pos" tensor pos in
        let sees = field c "sees" (option tensor) sees in
        let held = field c "stores" (list entry) held in
        Made { row; pos; sees; held }
end

let walk = Walked.walk
