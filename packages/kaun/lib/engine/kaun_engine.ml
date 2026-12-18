(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

[@@@ocamlformat "wrap-comments=false"]

let invalid fmt = Printf.ksprintf invalid_arg fmt
let ceil_div x m = if x <= 0 then 0 else (x + m - 1) / m

type store =
  | Positions of { reach : int option; every : int; context : int; bytes : int }
  | Sequence of { bytes : int }

type shape = { batch : int; seq : int; cells : int }
type sequence = int
type refusal = No_row | Too_long | No_room of sequence

type numbers = {
  row : int;
  length : int;
  committed : int;
  fed : int;
  served : int;
}

type lane = { sequence : sequence; first : int; count : int; choice : bool }

type call = {
  shape : shape;
  number : int;
  fixes : (int * Nx.host Nx.int64_t list) list;
  edits : Nx.host Nx.int64_t list;
  ids : Nx.host Nx.int64_t;
  pos : Nx.host Nx.int64_t;
  row : Nx.host Nx.int64_t;
  writes : Nx.host Nx.int64_t list;
  lanes : lane list;
}

type counts = {
  live : int;
  free : int array;
  remembered : int array;
  calls : int;
  tokens : int;
  joined : int;
  refed : int;
  padding : int;
  suspensions : int;
}

(* Prefixes

   A trie per scope: a node is a prefix, the scope's tokens from the root down
   to it, its depth their count. A node lives while something refers to it: a
   slot holding its entry, a child, or a live sequence whose last fed token it
   is. A slot of a [Positions] store holds the node of the depth that closes its
   block; a [Sequence] slot the node of the tokens its state read.

   {v
     scope "a" ── 7 ── 3 ── 9     slots of store 0 hold depths 1, 2, 3
                       └─ 4       a remembered slot of store 0 holds 3·4
   v}

   A sequence holds its path of nodes, so a join reads the trie alone.

   A start refers to its node too. It needs, in a store without a reach, the
   blocks of the nodes from it up to the root, counted by [below]; in a store
   with a reach, those of the nodes its window covers, counted by [need]; in the
   [Sequence] store, its own node's. A needed entry keeps one slot, [pin],
   sharing a row's copy while one exists. Idle starts, those no live sequence
   stands at, are keyed by the tick they became idle at, so the least is the
   one unused longest. *)

type node = {
  id : int;
  parent : node; (* The root's is itself. *)
  token : int;
  depth : int;
  scope : string;
  mutable refs : int;
  holders : int list array; (* Per store, the slots holding the node. *)
  need : int array; (* Per store with a reach, the starts needing its block. *)
  pin : int array; (* Per store, the slot kept for starts, or -1. *)
  mutable kids : int;
  mutable below : int; (* 1 for its start, and 1 per child with [below > 0]. *)
  mutable start : start option;
}

and start = {
  at : node;
  mutable kept : bool; (* A parting, a mark or a spaced place, else an end. *)
  mutable standing : int; (* Live sequences standing at it. *)
  mutable since : int; (* The tick it became idle at, if idle. *)
}

let rec nil =
  {
    id = -1;
    parent = nil;
    token = 0;
    depth = -1;
    scope = "";
    refs = 0;
    holders = [||];
    need = [||];
    pin = [||];
    kids = 0;
    below = 0;
    start = None;
  }

module Idle = Map.Make (Int)

(* Stores

   A pool's free slots are those no cell and no committed slot behind a spare
   names: [refs] counts both. The free slots ever written that no start keeps
   form a queue in the order they became so, linked through [prev] and [next];
   [off] marks a slot off it, named or kept. Slots from [fresh] up were never
   written. The [cells] mirror the
   tables as the next call's edits leave them, a row's columns past its array
   holding [-1]; [pend] lists the cells changed since the last call, newest
   first. *)

type pool = {
  index : int;
  every : int;
  reach : int option;
  state : bool; (* The [Sequence] store. *)
  slots : int;
  columns : int;
  refs : int array;
  held : node array;
  prev : int array;
  next : int array;
  q : int array; (* [q_head], [q_tail], [q_fresh], [q_named], [q_remembered]. *)
  cells : int array array;
  mutable pend : int list; (* Cells as [row * columns + column]. *)
  marked : (int, unit) Hashtbl.t; (* The cells in [pend]. *)
}

let q_head = 0
let q_tail = 1
let q_fresh = 2
let q_named = 3
let q_remembered = 4
let off = -2

(* Sequences

   [path.(d - 1)] is the node of the first [d] tokens, for [d] up to [fed]; past
   it the array is scratch for joins. A sequence whose [Sequence] cell names a
   spare holds its committed slot [behind], whose state read [behind_fed]
   tokens. [marks] are the places {!keep} asked for that no lane has reached,
   in order. *)

type seq = {
  sid : int;
  srow : int;
  scope : string;
  admitted : int; (* Its length at admission. *)
  mutable toks : int array;
  mutable path : node array;
  mutable length : int;
  mutable committed : int;
  mutable live : bool;
  mutable marks : int list;
  v : int array; (* The fields below, journaled as array cells. *)
  low : int array; (* Per store with a reach, its first column not dropped. *)
}

let s_fed = 0
let s_served = 1
let s_high = 2 (* Positions below were fed once. *)
let s_own = 3 (* 1 if its [Sequence] slot is one it wrote itself. *)
let s_spare = 4
let s_behind = 5
let s_behind_fed = 6
let s_behind_own = 7
let s_on = 8 (* 1 if it stands at the start of its [fed] tokens. *)
let s_part = 9 (* Where it parts from a remembered prefix, past its join. *)
let s_fields = 10

(* The engine

   A call or a plan records how to undo each change in [journal], so that a
   refusal changes nothing and [abandon] undoes the last call. *)

type t = {
  rows : int;
  context : int;
  pools : pool array;
  state_pool : pool option;
  row_seq : int array; (* The live sequence of each row, [-1] for none. *)
  row_named : int array; (* Cells each row names, a held committed slot too. *)
  mutable seqs : seq array;
  mutable n_seqs : int;
  mutable n_live : int;
  children : (int * int, node) Hashtbl.t;
  roots : (string, node) Hashtbl.t;
  mutable ids : int;
  spacing : int; (* Positions between spaced starts, [0] for none. *)
  mutable idle : start Idle.t;
  mutable tick : int;
  n : int array; (* The next run's number, then the counts below. *)
  ok_full : bool array; (* Scratch for joins. *)
  miss : int array;
  mutable journal : (unit -> unit) list;
  mutable recording : bool;
  mutable last : (call * (unit -> unit) list) option;
}

let n_run = 0
let n_calls = 1
let n_tokens = 2
let n_joined = 3
let n_refed = 4
let n_padding = 5
let n_suspensions = 6

(* The journal *)

let note e f = if e.recording then e.journal <- f :: e.journal

let iset e (a : int array) i v =
  let old = Array.unsafe_get a i in
  if old <> v then begin
    if e.recording then
      e.journal <- (fun () -> Array.unsafe_set a i old) :: e.journal;
    Array.unsafe_set a i v
  end

let pset e a i v =
  let old = a.(i) in
  if old != v then begin
    if e.recording then e.journal <- (fun () -> a.(i) <- old) :: e.journal;
    a.(i) <- v
  end

let rec undo_to e mark =
  if e.journal != mark then
    match e.journal with
    | f :: rest ->
        e.journal <- rest;
        f ();
        undo_to e mark
    | [] -> ()

let bump e i d = iset e e.n i (e.n.(i) + d)
let fed s = s.v.(s_fed)
let flag s i = s.v.(i) = 1
let set e s i x = iset e s.v i x

(* Nodes *)

let set_refs e (n : node) x =
  let old = n.refs in
  note e (fun () -> n.refs <- old);
  n.refs <- x

let set_kids e (n : node) x =
  let old = n.kids in
  note e (fun () -> n.kids <- old);
  n.kids <- x

let ref_node e (n : node) = set_refs e n (n.refs + 1)

let rec unref_node e (n : node) =
  set_refs e n (n.refs - 1);
  if n.refs = 0 then
    if n.depth = 0 then begin
      Hashtbl.remove e.roots n.scope;
      note e (fun () -> Hashtbl.replace e.roots n.scope n)
    end
    else begin
      let key = (n.parent.id, n.token) in
      Hashtbl.remove e.children key;
      note e (fun () -> Hashtbl.replace e.children key n);
      set_kids e n.parent (n.parent.kids - 1);
      unref_node e n.parent
    end

let fresh_id e =
  let id = e.ids in
  e.ids <- id + 1;
  id

(* A scope's root, made with no reference: its first child refers to it. *)
let root e scope =
  match Hashtbl.find_opt e.roots scope with
  | Some r -> r
  | None ->
      let id = fresh_id e in
      let rec r =
        {
          id;
          parent = r;
          token = 0;
          depth = 0;
          scope;
          refs = 0;
          holders = [||];
          need = [||];
          pin = [||];
          kids = 0;
          below = 0;
          start = None;
        }
      in
      Hashtbl.replace e.roots scope r;
      note e (fun () -> Hashtbl.remove e.roots scope);
      r

(* [n]'s child by [token], made with no reference if absent. *)
let child e n token =
  let key = (n.id, token) in
  match Hashtbl.find_opt e.children key with
  | Some c -> c
  | None ->
      let c =
        {
          id = fresh_id e;
          parent = n;
          token;
          depth = n.depth + 1;
          scope = n.scope;
          refs = 0;
          holders = Array.make (Array.length e.pools) [];
          need = Array.make (Array.length e.pools) 0;
          pin = Array.make (Array.length e.pools) (-1);
          kids = 0;
          below = 0;
          start = None;
        }
      in
      Hashtbl.replace e.children key c;
      note e (fun () -> Hashtbl.remove e.children key);
      set_kids e n (n.kids + 1);
      ref_node e n;
      c

(* Slots *)

let enqueue e p s =
  let t = p.q.(q_tail) in
  iset e p.prev s t;
  iset e p.next s (-1);
  if t < 0 then iset e p.q q_head s else iset e p.next t s;
  iset e p.q q_tail s

let dequeue e p s =
  let a = p.prev.(s) and b = p.next.(s) in
  if a < 0 then iset e p.q q_head b else iset e p.next a b;
  if b < 0 then iset e p.q q_tail a else iset e p.prev b a;
  iset e p.prev s off

(* One more cell or hold names [s]. *)
let name e p s =
  let r = p.refs.(s) in
  iset e p.refs s (r + 1);
  if r = 0 then begin
    iset e p.q q_named (p.q.(q_named) + 1);
    if p.prev.(s) <> off then dequeue e p s;
    if p.held.(s) != nil then iset e p.q q_remembered (p.q.(q_remembered) - 1)
  end

(* Whether [s] is the slot of [p] kept for a start. *)
let pinned p s =
  let n = p.held.(s) in
  n != nil && n.pin.(p.index) = s

(* The least slot of [p] holding [n] that a row names, [-1] if none. *)
let least_named p n =
  let least m s = if p.refs.(s) > 0 && (m < 0 || s < m) then s else m in
  List.fold_left least (-1) n.holders.(p.index)

(* A start shares a named copy whenever there is one. Otherwise a live row
   could keep two slots busy for one entry, exceeding the floor of [sizes].
   The first copy can become named by a write, or the last name of the
   pinned copy can go while another row still holds the entry. *)
let share e p n =
  let i = p.index in
  match n.holders.(i) with
  | [] | [ _ ] -> ()
  | _ ->
      let old = n.pin.(i) in
      if old >= 0 && p.refs.(old) = 0 then begin
        let s = least_named p n in
        if s >= 0 then begin
          iset e n.pin i s;
          enqueue e p old
        end
      end

(* One cell or hold fewer names [s]; unnamed, it joins the free queue's tail
   unless it is kept for a start. *)
let unname e p s =
  let r = p.refs.(s) - 1 in
  iset e p.refs s r;
  if r = 0 then begin
    iset e p.q q_named (p.q.(q_named) - 1);
    if pinned p s then share e p p.held.(s) else enqueue e p s;
    if p.held.(s) != nil then iset e p.q q_remembered (p.q.(q_remembered) + 1)
  end

(* Starts *)

(* Of the slots of [p] holding [n], the least a row names, else the one kept
   for a start, if any: naming either leaves another copy free, and the least
   makes the choice, and so a later copy of a shared [Sequence] slot, the same
   on every run. *)
let pick p n =
  match least_named p n with
  | -1 ->
      if n.pin.(p.index) >= 0 then n.pin.(p.index)
      else List.hd n.holders.(p.index)
  | s -> s

(* [n]'s entry in [p] is needed from now on ([d = 1]) or no longer ([-1]): the
   least slot a row names is kept, or joins the queue's tail if free. *)
let turn e p n d =
  let i = p.index in
  if d < 0 then begin
    let s = n.pin.(i) in
    if s >= 0 then begin
      iset e n.pin i (-1);
      if p.refs.(s) = 0 then enqueue e p s
    end
  end
  else if n.holders.(i) <> [] then begin
    let s = least_named p n in
    (* A start is made only while its row names each entry. *)
    if s < 0 then invalid_arg "Kaun_engine: a start's entry is named by no row";
    iset e n.pin i s
  end

let set_below e (n : node) x =
  let old = n.below in
  note e (fun () -> n.below <- old);
  n.below <- x

(* Counts [d] more starts at [n] in what each store needs, its deepest entries
   first. *)
let count_start e n d =
  let rec up (n : node) =
    if n.depth > 0 then begin
      set_below e n (n.below + d);
      if n.below = max d 0 then begin
        Array.iter
          (fun p -> if (not p.state) && p.reach = None then turn e p n d)
          e.pools;
        up n.parent
      end
    end
  in
  up n;
  Array.iter
    (fun p ->
      match p.reach with
      | Some r when not p.state ->
          let m = p.every and l = n.depth in
          let lo = (max 0 (ceil_div (l - r + 2) m - 1) + 1) * m in
          let rec go (c : node) =
            if c.depth >= lo then begin
              if c.depth mod m = 0 then begin
                let i = p.index in
                iset e c.need i (c.need.(i) + d);
                if c.need.(i) = max d 0 then turn e p c d
              end;
              go c.parent
            end
          in
          go n
      | _ -> ())
    e.pools;
  match e.state_pool with Some p -> turn e p n d | None -> ()

let set_start e (n : node) x =
  let old = n.start in
  note e (fun () -> n.start <- old);
  n.start <- x

let set_field e (st : start) ~kept ~standing ~since =
  let k = st.kept and s = st.standing and t = st.since in
  note e (fun () ->
      st.kept <- k;
      st.standing <- s;
      st.since <- t);
  st.kept <- kept;
  st.standing <- standing;
  st.since <- since

let set_idle e m =
  let old = e.idle in
  note e (fun () -> e.idle <- old);
  e.idle <- m

(* [st] is idle from now on, unused the shortest. *)
let rest e st =
  e.tick <- e.tick + 1;
  set_field e st ~kept:st.kept ~standing:st.standing ~since:e.tick;
  set_idle e (Idle.add e.tick st e.idle)

let wake e st = set_idle e (Idle.remove st.since e.idle)

(* The start at [n], made idle if absent, kept from now on if [kept]. *)
let make_start e n ~kept =
  match n.start with
  | Some st ->
      if kept && not st.kept then
        set_field e st ~kept ~standing:st.standing ~since:st.since
  | None ->
      let st = { at = n; kept; standing = 0; since = 0 } in
      set_start e n (Some st);
      ref_node e n;
      count_start e n 1;
      rest e st

(* [st], in use or woken, is no longer a start: what only it needed is free. *)
let drop_start e st =
  set_start e st.at None;
  count_start e st.at (-1);
  unref_node e st.at

(* The next slot a write takes, [-1] if none is free: one never written, then
   one no start needs, then one an idle start gives up, unused longest first. *)
let rec take e p =
  let f = p.q.(q_fresh) in
  if f < p.slots then begin
    iset e p.q q_fresh (f + 1);
    f
  end
  else if p.q.(q_head) >= 0 then p.q.(q_head)
  else
    match Idle.min_binding_opt e.idle with
    | None -> -1
    | Some (_, st) ->
        wake e st;
        drop_start e st;
        take e p

(* [s] holds the prefix [n] from now on. *)
let hold e p s n =
  let old = p.held.(s) in
  if old != n then begin
    let i = p.index in
    if old != nil then begin
      pset e old.holders i (List.filter (fun x -> x <> s) old.holders.(i));
      unref_node e old
    end;
    pset e p.held s n;
    pset e n.holders i (s :: n.holders.(i));
    ref_node e n
  end;
  share e p n

(* Cells *)

let cell p row col =
  let a = p.cells.(row) in
  if col < Array.length a then Array.unsafe_get a col else -1

let set_cell e p row col v =
  let a = p.cells.(row) in
  let a =
    if col < Array.length a then a
    else begin
      let b = Array.make (max (col + 1) (2 * Array.length a)) (-1) in
      Array.blit a 0 b 0 (Array.length a);
      p.cells.(row) <- b;
      note e (fun () -> p.cells.(row) <- a);
      b
    end
  in
  iset e a col v

let mark e p key =
  if not (Hashtbl.mem p.marked key) then begin
    Hashtbl.replace p.marked key ();
    let old = p.pend in
    p.pend <- key :: old;
    note e (fun () ->
        Hashtbl.remove p.marked key;
        p.pend <- old)
  end

(* Sets the cell [(row, col)] to [v], naming [v], and is the slot it named
   before, [-1] if none or if unchanged, which the caller unnames. *)
let repoint e p row col v ~pend =
  let old = cell p row col in
  if old = v then -1
  else begin
    if v >= 0 then name e p v;
    set_cell e p row col v;
    if old < 0 then iset e e.row_named row (e.row_named.(row) + 1)
    else if v < 0 then iset e e.row_named row (e.row_named.(row) - 1);
    if pend then mark e p ((row * p.columns) + col);
    old
  end

let point e p row col v ~pend =
  let old = repoint e p row col v ~pend in
  if old >= 0 then unname e p old

(* The pending cells, oldest first; none is pending after. *)
let take_pending e p =
  match p.pend with
  | [] -> []
  | pend ->
      p.pend <- [];
      Hashtbl.clear p.marked;
      note e (fun () ->
          List.iter (fun k -> Hashtbl.replace p.marked k ()) pend;
          p.pend <- pend);
      List.rev pend

(* Sequences *)

let forget e = e.last <- None

let get e fn (s : sequence) =
  if s < 0 || s >= e.n_seqs then invalid "Kaun_engine.%s: no sequence %d" fn s;
  e.seqs.(s)

let live_seq e fn s =
  let q = get e fn s in
  if not q.live then invalid "Kaun_engine.%s: sequence %d is finished" fn s;
  q

let reserve s n =
  let cap = Array.length s.toks in
  if n > cap then begin
    let cap = max n (2 * cap) in
    let t = Array.make cap 0 in
    Array.blit s.toks 0 t 0 s.length;
    s.toks <- t;
    let p = Array.make cap nil in
    Array.blit s.path 0 p 0 (Array.length s.path);
    s.path <- p
  end

(* [s] stands at the start of its [fed] tokens, if there is one. A sequence
   with a spare stands nowhere until it commits. *)
let stand e s =
  let f = fed s in
  if f > 0 && (not (flag s s_on)) && not (flag s s_spare) then
    match s.path.(f - 1).start with
    | None -> ()
    | Some st ->
        if st.standing = 0 then wake e st;
        set_field e st ~kept:st.kept ~standing:(st.standing + 1) ~since:st.since;
        set e s s_on 1

(* [s] leaves the start it stands at, having gone on from it if [on]. An end
   one sequence alone went on from is no start; one another sequence stands at
   is a parting. *)
let leave e s ~on =
  if flag s s_on then begin
    let st = Option.get s.path.(fed s - 1).start in
    let standing = st.standing - 1 in
    set e s s_on 0;
    let kept = st.kept || (on && standing > 0) in
    set_field e st ~kept ~standing ~since:st.since;
    if on && not kept then drop_start e st else if standing = 0 then rest e st
  end

let set_marks e s l =
  let old = s.marks in
  note e (fun () -> s.marks <- old);
  s.marks <- l

(* Whether [s] keeps a start at its first [q] tokens: where it parts, where
   {!keep} asked, or a spaced place along the tokens it was admitted with. *)
let keeps e s q =
  q = s.v.(s_part)
  || List.mem q s.marks
  || (e.spacing > 0 && q mod e.spacing = 0 && q < s.admitted)

(* The first place past [f] that [s] keeps, parting at [part], or its
   length. *)
let next_place e s ~part f =
  let n = if part > f then part else s.length in
  let n =
    match List.find_opt (fun m -> m > f) s.marks with
    | Some m -> min n m
    | None -> n
  in
  if e.spacing = 0 then n
  else
    let q = ((f / e.spacing) + 1) * e.spacing in
    if q < s.admitted then min n q else n

(* The tokens a lane may feed [s] from [f], parting at [part]: with a
   [Sequence] store it ends at a place kept, so its state is written there. *)
let until e s ~part f =
  (if e.state_pool = None then s.length else next_place e s ~part f) - f

(* Drops the columns of each store with a reach that no later token of [s]
   reads, latest first, each slot unnamed at once or added to [defer]. A later
   call feeds from the least of [fed] and the committed tokens, or from what the
   committed slot holds behind a spare: a token there reads the [reach - 1]
   positions before it. *)
let drop ?defer e s =
  let f =
    if flag s s_spare then s.v.(s_behind_fed) else min (fed s) s.committed
  in
  Array.iter
    (fun p ->
      match p.reach with
      | Some r when not p.state ->
          let lim = f - r + 1 in
          let hi = (lim / p.every) - 1 and lo = s.low.(p.index) in
          if lim > 0 && hi >= lo then begin
            for j = hi downto lo do
              let old = repoint e p s.srow j (-1) ~pend:true in
              if old >= 0 then
                match defer with
                | Some d -> d := (p, old) :: !d
                | None -> unname e p old
            done;
            iset e s.low p.index (hi + 1)
          end
      | _ -> ())
    e.pools

(* Frees what [s] names, latest position first, and [s] has fed nothing. A
   start stays where it stopped: after its [fed] tokens, or behind a spare
   after those its committed slot holds. *)
let release e s =
  let row = s.srow in
  leave e s ~on:false;
  let stop =
    if not (flag s s_spare) then fed s
    else if s.v.(s_behind) >= 0 then s.v.(s_behind_fed)
    else 0
  in
  if stop > 0 then make_start e s.path.(stop - 1) ~kept:false;
  set e s s_part 0;
  Array.iter
    (fun p ->
      let a = p.cells.(row) in
      for j = Array.length a - 1 downto 0 do
        if a.(j) >= 0 then point e p row j (-1) ~pend:true
      done)
    e.pools;
  (if flag s s_spare then
     match e.state_pool with
     | Some p when s.v.(s_behind) >= 0 ->
         unname e p s.v.(s_behind);
         iset e e.row_named row (e.row_named.(row) - 1)
     | _ -> ());
  set e s s_spare 0;
  set e s s_behind (-1);
  set e s s_own 0;
  Array.iteri (fun i _ -> iset e s.low i 0) s.low;
  let f = fed s in
  if f > 0 then unref_node e s.path.(f - 1);
  set e s s_fed 0

(* Joins *)

(* The longest point [s] joins at, with [s.path] holding its nodes up to it. It
   reads the trie alone. *)
let join_point e s =
  let limit = min s.committed (s.length - 1) in
  match Hashtbl.find_opt e.roots s.scope with
  | None -> 0
  | Some _ when limit <= 0 -> 0
  | Some root ->
      Array.fill e.ok_full 0 (Array.length e.ok_full) true;
      Array.fill e.miss 0 (Array.length e.miss) 0;
      let best = ref 0 and n = ref root and d = ref 0 and go = ref true in
      while !go && !d < limit do
        match Hashtbl.find_opt e.children (!n.id, s.toks.(!d)) with
        | None -> go := false
        | Some c ->
            incr d;
            let d = !d in
            s.path.(d - 1) <- c;
            n := c;
            let valid = ref true in
            for i = 0 to Array.length e.pools - 1 do
              let p = e.pools.(i) in
              let has = c.holders.(i) <> [] in
              if p.state then (if not has then valid := false)
              else begin
                let closes = d mod p.every = 0 in
                match p.reach with
                | None ->
                    if closes && not has then e.ok_full.(i) <- false;
                    if not e.ok_full.(i) then begin
                      valid := false;
                      go := false
                    end
                | Some r ->
                    if closes && not has then e.miss.(i) <- d;
                    if e.miss.(i) > 0 && e.miss.(i) >= d - r + 2 then
                      valid := false
              end
            done;
            if !valid then best := d
      done;
      !best

(* Where [s] parts from a remembered prefix: the longest prefix of its first
   [min committed (length - 1)] tokens the trie holds, if a longer one goes on
   from it, else [0]. *)
let parting e s =
  let limit = min s.committed (s.length - 1) in
  let rec go n d =
    if d >= limit then (n, d)
    else
      match Hashtbl.find_opt e.children (n.id, s.toks.(d)) with
      | Some c -> go c (d + 1)
      | None -> (n, d)
  in
  match Hashtbl.find_opt e.roots s.scope with
  | None -> 0
  | Some r ->
      let n, d = go r 0 in
      if d > 0 && n.kids > 0 then d else 0

let join e s =
  let l = join_point e s and p = parting e s in
  if l > 0 then begin
    let row = s.srow in
    Array.iter
      (fun p ->
        if p.state then begin
          point e p row 0 (pick p s.path.(l - 1)) ~pend:true;
          set e s s_own 0
        end
        else begin
          let m = p.every in
          let lo =
            match p.reach with
            | None -> 0
            | Some r -> max 0 (ceil_div (l - r + 2) m - 1)
          in
          for j = lo to (l / m) - 1 do
            point e p row j (pick p s.path.(((j + 1) * m) - 1)) ~pend:true
          done;
          if Option.is_some p.reach then iset e s.low p.index lo
        end)
      e.pools;
    ref_node e s.path.(l - 1);
    set e s s_fed l;
    bump e n_joined l
  end;
  if p > l then set e s s_part p
  else if p > 0 then make_start e s.path.(l - 1) ~kept:true;
  (* A place the join lands on is kept; a mark below it, whose window and
     state the join did not read, is dropped. *)
  if l > 0 && keeps e s l then make_start e s.path.(l - 1) ~kept:true;
  if List.exists (fun m -> m <= l) s.marks then
    set_marks e s (List.filter (fun m -> m > l) s.marks);
  stand e s

(* Names in [s]'s row, as a join does, the slots holding blocks its next lane of
   [seq] tokens closes, so the lane writes none of them. It runs before any lane
   writes: a slot written in the call stays unnamed by other rows. *)
let reuse e ~seq s =
  let f = fed s and row = s.srow in
  let k = min seq (until e s ~part:s.v.(s_part) f) in
  let next n q = Hashtbl.find_opt e.children (n.id, s.toks.(q)) in
  let rec go n q =
    if q < f + k then
      match next n q with
      | None -> ()
      | Some c ->
          Array.iter
            (fun p ->
              if
                (not p.state)
                && (q + 1) mod p.every = 0
                && c.holders.(p.index) <> []
              then point e p row (((q + 1) / p.every) - 1) (pick p c) ~pend:true)
            e.pools;
          go c (q + 1)
  in
  if f > 0 then go s.path.(f - 1) f
  else Option.iter (fun r -> go r 0) (Hashtbl.find_opt e.roots s.scope)

(* Calls *)

type buf = (int64, Bigarray.int64_elt, Bigarray.c_layout) Bigarray.Array1.t

let buf n v : buf =
  let b = Bigarray.Array1.create Bigarray.int64 Bigarray.c_layout n in
  Bigarray.Array1.fill b v;
  b

exception Full of int

(* Feeds lane [b] of a call numbered [number] with [s]'s next due tokens. A slot
   that stops being named is unnamed after every lane, through [deferred], so no
   lane writes a slot another lane's row named before the call. Once written,
   the places it passed that [s] keeps are starts, and it stands at the one it
   ends at, if any. *)
let feed e ~number ~seq ~ids ~pos ~rows ~writes ~deferred b s =
  let f = fed s and row = s.srow in
  let k = min seq (until e s ~part:s.v.(s_part) f) in
  leave e s ~on:true;
  reserve s (f + k);
  let base = if f = 0 then root e s.scope else s.path.(f - 1) in
  let n = ref base in
  for q = f to f + k - 1 do
    let c = child e !n s.toks.(q) in
    s.path.(q) <- c;
    n := c
  done;
  ref_node e !n;
  if f > 0 then unref_node e base;
  let at = (b * seq) + seq - k in
  for j = 0 to k - 1 do
    Bigarray.Array1.unsafe_set ids (at + j) (Int64.of_int s.toks.(f + j));
    Bigarray.Array1.unsafe_set pos (at + j) (Int64.of_int (f + j))
  done;
  Bigarray.Array1.unsafe_set rows b (Int64.of_int row);
  Array.iter
    (fun p ->
      let w = writes.(p.index) in
      if p.state then begin
        let cur = cell p row 0 and guessing = f + k > s.committed in
        let slot =
          if
            cur >= 0 && flag s s_own
            && p.refs.(cur) = 1
            && (not guessing)
            && not (pinned p cur)
          then cur
          else begin
            let slot = take e p in
            if slot < 0 then raise (Full s.sid);
            let old = repoint e p row 0 slot ~pend:false in
            if guessing && not (flag s s_spare) then begin
              (* The committed slot stays named, behind the spare. *)
              set e s s_spare 1;
              set e s s_behind old;
              set e s s_behind_fed f;
              set e s s_behind_own s.v.(s_own);
              if old >= 0 then iset e e.row_named row (e.row_named.(row) + 1)
            end
            else if old >= 0 then deferred := (p, old) :: !deferred;
            set e s s_own 1;
            slot
          end
        in
        hold e p slot s.path.(f + k - 1);
        Bigarray.Array1.unsafe_set w b (Int64.of_int slot)
      end
      else
        for q = f to f + k - 1 do
          let col = ((q + 1) / p.every) - 1 and n = s.path.(q) in
          let closes = (q + 1) mod p.every = 0 in
          (* A block [reuse] named is not written. *)
          if closes && not (cell p row col >= 0 && p.held.(cell p row col) == n)
          then begin
            let slot = take e p in
            if slot < 0 then raise (Full s.sid);
            let old = repoint e p row col slot ~pend:false in
            if old >= 0 then deferred := (p, old) :: !deferred;
            hold e p slot n;
            Bigarray.Array1.unsafe_set w (at + q - f) (Int64.of_int slot)
          end
        done)
    e.pools;
  for q = f + 1 to f + k do
    if keeps e s q then make_start e s.path.(q - 1) ~kept:true
  done;
  if s.v.(s_part) <= f + k then set e s s_part 0;
  if List.exists (fun m -> m <= f + k) s.marks then
    set_marks e s (List.filter (fun m -> m > f + k) s.marks);
  let high = s.v.(s_high) in
  bump e n_refed (max 0 (min (f + k) high - f));
  set e s s_high (max high (f + k));
  set e s s_fed (f + k);
  set e s s_served number;
  bump e n_tokens k;
  stand e s;
  { sequence = s.sid; first = f; count = k; choice = f + k = s.length }

(* The pending cells of every store, in pieces of [cells]: the last piece is the
   step's, the others fixes'. *)
let pieces e cells =
  let pend = Array.map (take_pending e) e.pools in
  let count =
    Array.fold_left
      (fun m l -> max m ((List.length l + cells - 1) / cells))
      1 pend
  in
  let bufs =
    Array.init count (fun _ -> Array.map (fun _ -> buf (3 * cells) (-1L)) pend)
  in
  Array.iteri
    (fun i l ->
      let p = e.pools.(i) in
      List.iteri
        (fun q key ->
          let b = bufs.(q / cells).(i) and c = q mod cells in
          let row = key / p.columns and col = key mod p.columns in
          b.{c} <- Int64.of_int row;
          b.{cells + c} <- Int64.of_int col;
          b.{(2 * cells) + c} <- Int64.of_int (cell p row col))
        l)
    pend;
  let wrap b = Nx.Host.wrap [| 3; cells |] b in
  Array.map (fun piece -> Array.to_list (Array.map wrap piece)) bufs

let call_inner e (shape : shape) ss =
  List.iter (fun s -> if fed s = 0 then join e s) ss;
  List.iter (reuse e ~seq:shape.seq) ss;
  let pieces = pieces e shape.cells in
  let first = e.n.(n_run) in
  let number = first + Array.length pieces - 1 in
  iset e e.n n_run (number + 1);
  let batch = shape.batch and seq = shape.seq in
  let ids = buf (batch * seq) 0L and pos = buf (batch * seq) (-1L) in
  let rows = buf batch (-1L) in
  let writes =
    Array.map
      (fun p -> buf (if p.state then batch else batch * seq) (-1L))
      e.pools
  in
  let deferred = ref [] in
  let lanes = ref [] and b = ref 0 in
  List.iter
    (fun s ->
      lanes :=
        feed e ~number ~seq ~ids ~pos ~rows ~writes ~deferred !b s :: !lanes;
      incr b)
    ss;
  List.iter (drop ~defer:deferred e) ss;
  (* Every lane's frees, from the latest position down, lanes in order on a
     tie. *)
  let depth (p, slot) = p.held.(slot).depth in
  List.iter
    (fun (p, slot) -> unname e p slot)
    (List.stable_sort
       (fun a b -> compare (depth b) (depth a))
       (List.rev !deferred));
  let lanes = List.rev !lanes in
  let fedn = List.fold_left (fun n (l : lane) -> n + l.count) 0 lanes in
  bump e n_calls 1;
  bump e n_padding ((batch * seq) - fedn);
  let fixes =
    List.init (Array.length pieces - 1) (fun i -> (first + i, pieces.(i)))
  in
  let writes =
    Array.to_list
      (Array.map
         (fun p ->
           let w = writes.(p.index) in
           if p.state then Nx.Host.wrap [| batch; 1 |] w
           else Nx.Host.wrap [| batch; seq |] w)
         e.pools)
  in
  {
    shape;
    number;
    fixes;
    edits = pieces.(Array.length pieces - 1);
    ids = Nx.Host.wrap [| batch; seq |] ids;
    pos = Nx.Host.wrap [| batch; seq |] pos;
    row = Nx.Host.wrap [| batch |] rows;
    writes;
    lanes;
  }

let check_shape fn (s : shape) =
  if s.batch < 1 || s.seq < 1 || s.cells < 1 then
    invalid
      "Kaun_engine.%s: shape { batch = %d; seq = %d; cells = %d } has a field \
       below 1"
      fn s.batch s.seq s.cells

let check_distinct fn ss =
  let rec go = function
    | [] -> ()
    | s :: rest ->
        if List.memq s rest then
          invalid "Kaun_engine.%s: sequence %d is named twice" fn s.sid;
        go rest
  in
  go ss

(* Runs [f] recording its changes: kept as the last call's on [Some c], undone
   if it raises. *)
let recorded e f =
  e.recording <- true;
  e.journal <- [];
  match f () with
  | r ->
      e.recording <- false;
      let j = e.journal in
      e.journal <- [];
      (r, j)
  | exception ex ->
      undo_to e [];
      e.recording <- false;
      raise ex

let call e shape ss =
  check_shape "call" shape;
  if List.length ss > shape.batch then
    invalid "Kaun_engine.call: %d sequences for a batch of %d" (List.length ss)
      shape.batch;
  let seqs = List.map (live_seq e "call") ss in
  check_distinct "call" seqs;
  List.iter
    (fun s ->
      if s.length = fed s then
        invalid "Kaun_engine.call: sequence %d has nothing due" s.sid)
    seqs;
  match recorded e (fun () -> call_inner e shape seqs) with
  | c, j ->
      e.last <- Some (c, j);
      Ok c
  | exception Full s -> Error (No_room s)

let abandon e c =
  match e.last with
  | Some (c', j) when c' == c ->
      e.journal <- j;
      undo_to e [];
      e.last <- None
  | _ ->
      invalid_arg
        "Kaun_engine.abandon: the call is not the last one made, or the engine \
         changed since"

(* Planning *)

let names_slots e s = e.row_named.(s.srow) > 0

(* The live sequences, in order of admission. *)
let live_seqs e =
  let l = ref [] in
  Array.iter (fun id -> if id >= 0 then l := e.seqs.(id) :: !l) e.row_seq;
  List.sort (fun a b -> compare a.sid b.sid) !l

let room_for e a = Array.for_all (fun p -> p.slots - p.q.(q_named) >= a) e.pools

(* Of the shapes [fits], the one feeding the most of the due sequences [ks],
   each at most [cap] tokens, then the one of fewest [batch * seq], and its
   lanes: [ks] in order, as many as it holds. *)
let choose ~cap fits ks =
  let lanes (sh : shape) = List.filteri (fun i _ -> i < sh.batch) ks in
  let feeds (sh : shape) =
    List.fold_left (fun n (s, o) -> n + min sh.seq (cap s o)) 0 (lanes sh)
  in
  let better a b =
    let fa = feeds a and fb = feeds b in
    fa > fb || (fa = fb && a.batch * a.seq < b.batch * b.seq)
  in
  let best =
    List.fold_left
      (fun m sh -> if better sh m then sh else m)
      (List.hd fits) (List.tl fits)
  in
  (best, List.map fst (lanes best))

let plan_inner e shapes ss =
  (* What a lane may feed a sequence owing [o] tokens, past the join it would
     make. *)
  let cap s o =
    match e.state_pool with
    | None -> o
    | Some _ ->
        let f = s.length - o in
        let part =
          if fed s > 0 then s.v.(s_part)
          else
            let p = parting e s in
            if p > f then p else 0
        in
        until e s ~part f
  in
  let choose = choose ~cap in
  let excluded = ref [] in
  let rec attempt () =
    let cands = List.filter (fun s -> not (List.memq s !excluded)) ss in
    let due =
      List.filter_map
        (fun s ->
          let o = s.length - if fed s = 0 then join_point e s else fed s in
          if o > 0 then Some (s, o) else None)
        cands
    in
    match due with
    | [] -> None
    | (lead, _) :: _ ->
        let kind ks ~single =
          if ks = [] then None
          else
            let fits =
              List.filter (fun (sh : shape) -> sh.seq = 1 = single) shapes
            in
            if fits = [] then
              invalid
                "Kaun_engine.plan: no shape %s feeds sequence %d, which owes %d"
                (if single then "of seq 1" else "of seq above 1")
                (fst (List.hd ks)).sid
                (snd (List.hd ks));
            Some (fits, ks)
        in
        let one = List.filter (fun (_, o) -> o = 1) due in
        let more = List.filter (fun (_, o) -> o > 1) due in
        let kinds =
          List.filter_map Fun.id
            [ kind one ~single:true; kind more ~single:false ]
        in
        let least (fits, ks) =
          let _, lanes = choose fits ks in
          List.fold_left (fun m s -> min m s.v.(s_served)) max_int lanes
        in
        let order =
          List.stable_sort (fun a b -> compare (least a) (least b)) kinds
        in
        try_kinds ~cands ~lead order
  and try_kinds ~cands ~lead = function
    | [] -> None
    | (fits, ks) :: rest -> (
        let shape, lanes = choose fits ks in
        match go ~cands ~lead ~fits ~pool:ks shape lanes with
        | `Call c -> Some c
        | `Restart -> attempt ()
        | `Empty -> try_kinds ~cands ~lead rest)
  (* [pool] holds the kind's due sequences a lane may still come from. *)
  and go ~cands ~lead ~fits ~pool shape lanes =
    if lanes = [] then `Empty
    else
      (* Leaves out [ds] and takes the lanes again from what remains. *)
      let drop ds =
        let pool = List.filter (fun (q, _) -> not (List.memq q ds)) pool in
        if pool = [] then `Empty
        else
          let shape, lanes = choose fits pool in
          go ~cands ~lead ~fits ~pool shape lanes
      in
      (* Each sequence that has fed nothing, with the sequences of [ss] before
         it that have. *)
      let rec earlier n acc = function
        | [] -> acc
        | s :: rest ->
            let acc = if fed s = 0 then (s, n) :: acc else acc in
            earlier (if fed s > 0 then n + 1 else n) acc rest
      in
      let fresh = earlier 0 [] ss in
      let fresh = List.filter (fun (s, _) -> List.memq s lanes) fresh in
      let mark = e.journal in
      match call_inner e shape lanes with
      | c -> (
          match List.find_opt (fun (_, n) -> not (room_for e n)) fresh with
          | None -> `Call c
          | Some (s, _) ->
              (* Declined: the next due sequence of the kind takes its lane. *)
              undo_to e mark;
              drop [ s ])
      | exception Full id ->
          undo_to e mark;
          let s = e.seqs.(id) in
          let rec after = function
            | [] -> []
            | q :: rest -> if q == s then rest else after rest
          in
          let later = List.filter (names_slots e) (after cands) in
          let outside =
            List.filter
              (fun q -> (not (List.memq q ss)) && names_slots e q)
              (live_seqs e)
          in
          let victim =
            match (List.rev later, List.rev outside) with
            | v :: _, _ | [], v :: _ -> Some v
            | [], [] -> None
          in
          begin match victim with
          | Some v ->
              release e v;
              bump e n_suspensions 1;
              excluded := v :: !excluded;
              `Restart
          | None ->
              (* A later lane's join may name the slots [s] needs: try [s]
                 without the lanes after it before dropping it. *)
              if after lanes <> [] then drop (after lanes)
              else begin
                let alone =
                  List.for_all
                    (fun q -> q == s || not (names_slots e q))
                    (live_seqs e)
                in
                if s == lead && alone then
                  invalid
                    "Kaun_engine.plan: sequence %d needs more slots of a store \
                     than it has"
                    s.sid;
                drop [ s ]
              end
          end
  in
  attempt ()

let plan e shapes ss =
  List.iter (check_shape "plan") shapes;
  let seqs = List.map (live_seq e "plan") ss in
  check_distinct "plan" seqs;
  let r, j = recorded e (fun () -> plan_inner e shapes seqs) in
  match r with
  | Some c ->
      e.last <- Some (c, j);
      r
  | None ->
      (match j with [] -> () | _ -> forget e);
      r

(* Sequences' verbs *)

let admit e ~scope ids =
  let n = Array.length ids in
  if n = 0 then invalid_arg "Kaun_engine.admit: ids is empty";
  if n > e.context then Error Too_long
  else
    let rec free r =
      if r = e.rows then None
      else if e.row_seq.(r) < 0 then Some r
      else free (r + 1)
    in
    match free 0 with
    | None -> Error No_row
    | Some row ->
        forget e;
        let id = e.n_seqs in
        let cap = max 4 n in
        let toks = Array.make cap 0 in
        Array.blit ids 0 toks 0 n;
        let v = Array.make s_fields 0 in
        v.(s_served) <- e.n.(n_run) - 1;
        v.(s_behind) <- -1;
        let s =
          {
            sid = id;
            srow = row;
            scope;
            admitted = n;
            toks;
            path = Array.make cap nil;
            length = n;
            committed = n;
            live = true;
            marks = [];
            v;
            low = Array.make (Array.length e.pools) 0;
          }
        in
        if id = Array.length e.seqs then begin
          let a = Array.make (max 8 (2 * id)) s in
          Array.blit e.seqs 0 a 0 id;
          e.seqs <- a
        end;
        e.seqs.(id) <- s;
        e.n_seqs <- id + 1;
        e.n_live <- e.n_live + 1;
        e.row_seq.(row) <- id;
        Ok id

let append e fn s ids ~committed =
  let k = Array.length ids in
  if s.length + k > e.context then
    invalid "Kaun_engine.%s: sequence %d of %d tokens would pass the context %d"
      fn s.sid (s.length + k) e.context;
  forget e;
  reserve s (s.length + k);
  Array.blit ids 0 s.toks s.length k;
  s.length <- s.length + k;
  if committed then s.committed <- s.length

let push e s ids =
  let s = live_seq e "push" s in
  if s.length > s.committed then
    invalid "Kaun_engine.push: sequence %d has guesses" s.sid;
  append e "push" s ids ~committed:true

let guess e s ids =
  let s = live_seq e "guess" s in
  append e "guess" s ids ~committed:false

let commit e s n =
  let s = live_seq e "commit" s in
  if n < s.committed || n > s.length then
    invalid
      "Kaun_engine.commit: %d tokens of sequence %d, which has %d committed \
       and %d in all"
      n s.sid s.committed s.length;
  forget e;
  let f = fed s and row = s.srow in
  if n < f then leave e s ~on:false;
  let nf =
    match e.state_pool with
    | Some p when flag s s_spare ->
        let b = s.v.(s_behind) in
        set e s s_spare 0;
        set e s s_behind (-1);
        if n >= f then begin
          if b >= 0 then begin
            unname e p b;
            iset e e.row_named row (e.row_named.(row) - 1)
          end;
          f
        end
        else begin
          point e p row 0 b ~pend:true;
          if b >= 0 then begin
            unname e p b;
            iset e e.row_named row (e.row_named.(row) - 1)
          end;
          set e s s_own s.v.(s_behind_own);
          s.v.(s_behind_fed)
        end
    | _ -> min n f
  in
  s.length <- n;
  s.committed <- n;
  Array.iter
    (fun p ->
      if not p.state then begin
        let a = p.cells.(row) in
        for j = Array.length a - 1 downto nf / p.every do
          if a.(j) >= 0 then point e p row j (-1) ~pend:true
        done
      end)
    e.pools;
  if nf < f then begin
    if nf > 0 then ref_node e s.path.(nf - 1);
    unref_node e s.path.(f - 1)
  end;
  set e s s_fed nf;
  drop e s;
  stand e s

let keep e s n =
  let s = live_seq e "keep" s in
  if n < 1 || n < fed s || n > s.committed then
    invalid
      "Kaun_engine.keep: place %d of sequence %d, which has fed %d of %d \
       committed tokens"
      n s.sid (fed s) s.committed;
  forget e;
  if n = fed s then begin
    make_start e s.path.(n - 1) ~kept:true;
    stand e s
  end
  else if not (List.mem n s.marks) then
    s.marks <- List.merge compare [ n ] s.marks

let suspend e s =
  let s = live_seq e "suspend" s in
  forget e;
  release e s;
  bump e n_suspensions 1

let finish e s =
  let s = get e "finish" s in
  if s.live then begin
    forget e;
    release e s;
    s.live <- false;
    (* A finished sequence keeps its number alone. *)
    s.toks <- [||];
    s.path <- [||];
    e.row_seq.(s.srow) <- -1;
    e.n_live <- e.n_live - 1
  end

let reset e =
  forget e;
  Array.iter
    (fun p ->
      Array.fill p.refs 0 p.slots 0;
      Array.fill p.held 0 p.slots nil;
      Array.fill p.prev 0 p.slots off;
      Array.fill p.next 0 p.slots (-1);
      p.q.(q_head) <- -1;
      p.q.(q_tail) <- -1;
      p.q.(q_fresh) <- 0;
      p.q.(q_named) <- 0;
      p.q.(q_remembered) <- 0;
      Array.fill p.cells 0 e.rows [||];
      p.pend <- [];
      Hashtbl.reset p.marked)
    e.pools;
  Hashtbl.reset e.children;
  Hashtbl.reset e.roots;
  e.idle <- Idle.empty;
  Array.fill e.row_named 0 e.rows 0;
  for i = 0 to e.n_seqs - 1 do
    let s = e.seqs.(i) in
    if s.live then begin
      s.length <- s.committed;
      let high = s.v.(s_high) in
      Array.fill s.v 0 s_fields 0;
      s.v.(s_high) <- high;
      s.v.(s_behind) <- -1;
      Array.fill s.low 0 (Array.length s.low) 0
    end
  done;
  e.n.(n_run) <- 1

let tokens e s =
  let s = live_seq e "tokens" s in
  Array.sub s.toks 0 s.length

let numbers e s =
  let s = live_seq e "numbers" s in
  {
    row = s.srow;
    length = s.length;
    committed = s.committed;
    fed = fed s;
    served = s.v.(s_served);
  }

let counts e =
  {
    live = e.n_live;
    free = Array.map (fun p -> p.slots - p.q.(q_named)) e.pools;
    remembered = Array.map (fun p -> p.q.(q_remembered)) e.pools;
    calls = e.n.(n_calls);
    tokens = e.n.(n_tokens);
    joined = e.n.(n_joined);
    refed = e.n.(n_refed);
    padding = e.n.(n_padding);
    suspensions = e.n.(n_suspensions);
  }

(* Stores and memory *)

let bytes_of = function Positions { bytes; _ } | Sequence { bytes } -> bytes

let check_store fn = function
  | Positions { reach; every; context; bytes } ->
      if
        every < 1 || context < 1 || bytes < 1
        || match reach with Some r -> r < 1 | None -> false
      then invalid "Kaun_engine.%s: a field of a Positions store is below 1" fn
  | Sequence { bytes } ->
      if bytes < 1 then
        invalid "Kaun_engine.%s: the Sequence store's bytes is below 1" fn

(* A store as the model declares it: two stores of one declaration and other
   bytes are one store. *)
let same a b =
  match (a, b) with
  | Sequence _, Sequence _ -> true
  | Positions a, Positions b ->
      a.reach = b.reach && a.every = b.every && a.context = b.context
  | _ -> false

let rec gcd a b = if b = 0 then a else gcd b (a mod b)
let lcm a b = a / gcd a b * b

(* The most blocks of [m] that [k] consecutive positions touch. *)
let touched k m = if k <= 0 then 0 else ((k + m - 2) / m) + 1

(* A spaced start holds at most this part of the full entries below it. *)
let spread = 4

(* Positions between spaced starts: [spread] times what a start holds past its
   full entries, the blocks its windows touch and its state, counted in
   positions of the stores without a reach and rounded up to a block of every
   [Positions] store. [0], none, if a start holds nothing past its full entries
   or no store lacks a reach. *)
let spacing stores =
  let own =
    List.fold_left
      (fun n -> function
        | Positions { reach = Some r; every; bytes; _ } ->
            n + (touched (r - 1) every * bytes)
        | Positions { reach = None; _ } -> n
        | Sequence { bytes } -> n + bytes)
      0 stores
  in
  let full =
    List.filter_map
      (function
        | Positions { reach = None; every; bytes; _ } -> Some (every, bytes)
        | _ -> None)
      stores
  in
  if own = 0 || full = [] then 0
  else
    let l = List.fold_left (fun l (m, _) -> lcm l m) 1 full in
    let per = List.fold_left (fun n (m, b) -> n + (b * (l / m))) 0 full in
    let block =
      List.fold_left
        (fun l -> function Positions { every; _ } -> lcm l every | _ -> l)
        1 stores
    in
    ceil_div (spread * ceil_div (own * l) per) block * block

let sizes ~memory ~rows ~shapes stores =
  if shapes = [] then invalid_arg "Kaun_engine.sizes: shapes is empty";
  if rows < 1 then invalid "Kaun_engine.sizes: rows is %d, below 1" rows;
  List.iter (check_shape "sizes") shapes;
  List.iter (check_store "sizes") stores;
  let most f = List.fold_left (fun m sh -> max m (f sh)) 0 shapes in
  let batch = most (fun sh -> sh.batch) in
  (* The most blocks of [m] that a call of [shapes] closes. *)
  let closes m = most (fun sh -> sh.batch * ceil_div sh.seq m) in
  let floor = function
    | Sequence _ -> rows + batch
    | Positions { reach = None; _ } -> 0
    | Positions { reach = Some r; every; _ } ->
        (rows * touched (r - 1) every) + closes every
  in
  let need = List.fold_left (fun n s -> n + (floor s * bytes_of s)) 0 stores in
  if need > memory then
    invalid "Kaun_engine.sizes: the floors take %d bytes, past memory's %d" need
      memory;
  let rest = memory - need in
  let everys =
    List.filter_map
      (function Positions { every; _ } -> Some every | Sequence _ -> None)
      stores
  in
  let l = List.fold_left lcm 1 everys in
  let denom =
    List.fold_left
      (fun n -> function
        | Positions { every; bytes; _ } -> n + (bytes * (l / every))
        | Sequence _ -> n)
      0 stores
  in
  (* [positions] past each floor, the most with [positions * denom / l] bytes
     within [rest]. *)
  let positions =
    if denom = 0 then 0 else (rest / denom * l) + (rest mod denom * l / denom)
  in
  List.map
    (fun s ->
      match s with
      | Positions { every; _ } -> (s, floor s + (positions / every))
      | Sequence _ -> (s, floor s))
    stores

let make ~rows ~width stores =
  if rows < 1 then invalid "Kaun_engine.make: rows is %d, below 1" rows;
  if width < 1 then invalid "Kaun_engine.make: width is %d, below 1" width;
  List.iter
    (fun (s, n) ->
      check_store "make" s;
      if n < 0 then invalid "Kaun_engine.make: a count of %d slots" n)
    stores;
  let rec distinct = function
    | [] -> ()
    | (s, _) :: rest ->
        if List.exists (fun (s', _) -> same s s') rest then
          invalid_arg "Kaun_engine.make: a store appears twice";
        distinct rest
  in
  distinct stores;
  let pool index (s, slots) =
    let every, reach, state, columns =
      match s with
      | Positions { reach; every; context; _ } ->
          (every, reach, false, ceil_div (min width context) every)
      | Sequence _ ->
          if slots < rows + 1 then
            invalid
              "Kaun_engine.make: %d slots of the Sequence store, below rows + \
               1 = %d"
              slots (rows + 1);
          (1, None, true, 1)
    in
    {
      index;
      every;
      reach;
      state;
      slots;
      columns;
      refs = Array.make slots 0;
      held = Array.make slots nil;
      prev = Array.make slots off;
      next = Array.make slots (-1);
      q = [| -1; -1; 0; 0; 0 |];
      cells = Array.make rows [||];
      pend = [];
      marked = Hashtbl.create 16;
    }
  in
  let pools = Array.of_list (List.mapi pool stores) in
  let context =
    List.fold_left
      (fun c (s, slots) ->
        match s with
        | Positions { reach = None; every; context; _ } ->
            min c (min context (slots * every))
        | Positions { context; _ } -> min c context
        | Sequence _ -> c)
      width stores
  in
  let n = Array.length pools in
  {
    rows;
    context;
    pools;
    state_pool = Array.find_opt (fun p -> p.state) pools;
    row_seq = Array.make rows (-1);
    row_named = Array.make rows 0;
    seqs = [||];
    n_seqs = 0;
    n_live = 0;
    children = Hashtbl.create 1024;
    roots = Hashtbl.create 16;
    ids = 0;
    spacing = spacing (List.map fst stores);
    idle = Idle.empty;
    tick = 0;
    n = [| 1; 0; 0; 0; 0; 0; 0 |];
    ok_full = Array.make n true;
    miss = Array.make n 0;
    journal = [];
    recording = false;
    last = None;
  }

let context e = e.context

(* Books *)

let books e at =
  ( Array.to_list
      (Array.map
         (fun p -> Nx.full_at at Nx.int64 [| e.rows; p.columns |] (-1L))
         e.pools),
    Nx.scalar_at at Nx.int64 0L )

(* [table], [rows; width], with the cells of [edit], [3; k], set: a cell outside
   the table sets nothing, so a row of [-1] pads. *)
let set_cells table edit =
  let w = Nx.dim 1 table in
  let rows = Nx.get [ 0 ] edit and cols = Nx.get [ 1 ] edit in
  let inside =
    Nx.logical_and
      (Nx.greater_equal_s rows 0L)
      (Nx.logical_and
         (Nx.greater_equal_s cols 0L)
         (Nx.less_s cols (Int64.of_int w)))
  in
  let at =
    Nx.where inside
      (Nx.add (Nx.mul_s rows (Int64.of_int w)) cols)
      (Nx.full_like rows (-1L))
  in
  Nx.reshape (Nx.shape table)
    (Nx.scatter ~axis:0 at (Nx.get [ 2 ] edit) (Nx.reshape [| -1 |] table))

let apply (tables, last) number edits =
  if List.compare_lengths tables edits <> 0 then
    invalid "Kaun_engine.apply: %d edits for %d tables" (List.length edits)
      (List.length tables);
  List.iter
    (fun ed ->
      match Nx.shape ed with
      | [| 3; _ |] -> ()
      | s ->
          invalid "Kaun_engine.apply: an edit of shape [%s], not [3; k]"
            (String.concat "; " (Array.to_list (Array.map string_of_int s))))
    edits;
  let tables = List.map2 set_cells tables edits in
  Nx.check
    Nx.Ptree.(pair tensor tensor)
    (Nx.equal number (Nx.add_s last 1L))
    (number, last)
    (fun _ (n, l) ->
      Invalid_argument
        (Printf.sprintf
           "Kaun_engine.apply: run %Ld after run %Ld; each run must be applied \
            once, in order, on the state the last run returned"
           (Nx.item [] n) (Nx.item [] l)));
  (tables, number)
