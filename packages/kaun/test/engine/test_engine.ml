(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Kaun_engine against a reference that keeps each sequence's tokens, dense
   tables, each slot's prefix and the free list, through a host simulation of
   the device: its books set by Kaun_engine.apply, its slots holding the scope
   and prefix that wrote them. *)

open Windtrap
module E = Kaun_engine

let rows = 3
let context = 24

(* The tokens a simulated step chooses from: few, so a guess is often right. *)
let vocab = 3

(* The stores an engine draws from. A lane takes its slots in store order, so
   the [Sequence] store comes first for its refusals to be seen. *)
let candidates =
  [|
    E.Sequence { bytes = 1 };
    E.Positions { reach = None; every = 1; context; bytes = 1 };
    E.Positions { reach = Some 1; every = 1; context; bytes = 1 };
    E.Positions { reach = Some 5; every = 1; context; bytes = 1 };
    E.Positions { reach = None; every = 4; context; bytes = 1 };
    E.Positions { reach = Some 6; every = 4; context; bytes = 1 };
  |]

let names =
  [|
    "sequence";
    "full";
    "reach 1";
    "reach 5";
    "blocks of 4";
    "reach 6 in blocks of 4";
  |]

(* The entry of a scope's first [n] tokens. *)
let key scope toks n =
  scope ^ "/"
  ^ String.concat "," (List.init n (fun i -> string_of_int toks.(i)))

let choose k = Hashtbl.hash k mod vocab
let ceil_div x m = if x <= 0 then 0 else (x + m - 1) / m

(* The guide's chain draft: the tokens after the last earlier occurrence of the
   last two. *)
let draft_k = 3

let lookup ids =
  let n = Array.length ids in
  let rec go i =
    if i < 0 then [||]
    else if ids.(i) = ids.(n - 2) && ids.(i + 1) = ids.(n - 1) then
      Array.sub ids (i + 2) (min draft_k (n - i - 2))
    else go (i - 1)
  in
  if n < 3 then [||] else go (n - 3)

(* Configurations *)

type config = { width : int; stores : (int * int) list }

let pp_config ppf c =
  Format.fprintf ppf "{ width = %d; stores = [%s] }" c.width
    (String.concat "; "
       (List.map (fun (k, n) -> Printf.sprintf "%s %d" names.(k) n) c.stores))

let config_gen =
  Gen.with_pp pp_config
    Gen.(
      let+ mask = int_range 1 63
      and+ width = int_range 6 context
      and+ full = int_range 3 20
      and+ r1 = int_range 2 12
      and+ r5 = int_range 4 16
      and+ blocks = int_range 2 4
      and+ reach_blocks = int_range 2 4
      and+ extra = frequency [ (3, constant 0); (1, int_range 1 3) ] in
      let counts = [| rows + 1 + extra; full; r1; r5; blocks; reach_blocks |] in
      (* A store holding the entry at every position, so that a join needs slots
         holding its prefix's end. *)
      let mask = if mask land 0b01011 = 0 then mask lor 1 else mask in
      let stores =
        List.filter_map
          (fun k ->
            if mask land (1 lsl k) <> 0 then Some (k, counts.(k)) else None)
          [ 0; 1; 2; 3; 4; 5 ]
      in
      { width; stores })

type rref = No_row | Too_long | No_room of int

let pp_rref ppf = function
  | No_row -> Format.pp_print_string ppf "No_row"
  | Too_long -> Format.pp_print_string ppf "Too_long"
  | No_room s -> Format.fprintf ppf "No_room %d" s

let admitted = result int (Testable.make ~pp:pp_rref ~equal:( = ))

(* What a call returned and the device did with it. *)

type summary = {
  shape : E.shape;
  number : int;
  fixes : (int * int array list) list;
  edits : int array list;
  ids : int array;
  pos : int array;
  row : int array;
  writes : int array array;
  lanes : (int * int * int * bool) list;
  ran : bool; (* The device ran it: the fields below hold. *)
  before : int array array array; (* The tables after the edits. *)
  after : int array array array; (* After the step. *)
  pools : string array array; (* The slots' entries before the step. *)
  chosen : int array;
  reads : string list; (* Reads of a slot not holding what they need. *)
}

let pp_summary ppf s =
  Format.fprintf ppf
    "call %d of { batch = %d; seq = %d; cells = %d }, lanes [%s]" s.number
    s.shape.batch s.shape.seq s.shape.cells
    (String.concat "; "
       (List.map
          (fun (s, f, k, c) -> Printf.sprintf "(%d, %d, %d, %b)" s f k c)
          s.lanes))

let summary_w = Testable.make ~pp:pp_summary ~equal:( == )
let called = result summary_w int
let ints t = Array.map Int64.to_int (Nx.to_array t)
let lane_tuple (l : E.lane) = ((l.sequence :> int), l.first, l.count, l.choice)

(* The reference *)

module R = struct
  type kind = Pos of { reach : int option; every : int } | Seq

  type sq = {
    id : int;
    row : int;
    scope : string;
    mutable toks : int array;
    mutable committed : int;
    mutable fed : int;
    mutable served : int;
    mutable high : int;
    mutable live : bool;
    mutable own : bool;
    mutable spare : bool;
    mutable behind : int;
    mutable bfed : int;
    mutable bown : bool;
    mutable joined : int; (* Where its feeding joined, 0 for none. *)
    low : int array;
    admitted : int;
    mutable on : bool; (* It stands at the start of its [fed] tokens. *)
    mutable part : int; (* Where it parts, past its join; 0 for none. *)
    mutable marks : int list;
  }

  (* A start: its scope and tokens, and [since], the tick it became idle at. *)
  type st = {
    sscope : string;
    stoks : int array;
    kept : bool;
    standing : int;
    since : int;
  }

  type t = {
    ctx : int;
    kinds : kind array;
    slots : int array;
    cols : int array;
    store_of : int array; (* Each store's candidate. *)
    mutable pre : string array array; (* Each slot's prefix, "" for none. *)
    mutable plen : int array array; (* Its tokens. *)
    mutable owner : (string * int array) array array; (* Its scope, tokens. *)
    spacing : int;
    mutable starts : st list;
    mutable pins : ((int * string) * int) list;
        (* Per store and entry a start reads, the one slot kept for it. *)
    mutable tick : int;
    deferred : (int * int) list ref;
        (* Slots the call stops naming, named until it ends. *)
    mutable fresh : int array;
    mutable queue : int list array;
    mutable tables : int array array array;
    mutable seqs : sq array;
    mutable run : int;
    mutable n : int array;
        (* calls, tokens, joined, refed, padding, suspensions *)
    mutable dropped : (int * int * int) list;
        (* Store, slot, row the last call dropped. *)
    events : (string, unit) Hashtbl.t;
    mutable ev : bool; (* Events count: off in plan's trials. *)
  }

  let event r e = if r.ev then Hashtbl.replace r.events e ()
  let len s = Array.length s.toks
  let key_of s n = key s.scope s.toks n
  let copy_sq s = { s with toks = Array.copy s.toks; low = Array.copy s.low }

  let copy r =
    {
      r with
      pre = Array.map Array.copy r.pre;
      plen = Array.map Array.copy r.plen;
      owner = Array.map Array.copy r.owner;
      deferred = ref !(r.deferred);
      fresh = Array.copy r.fresh;
      queue = Array.copy r.queue;
      tables = Array.map (Array.map Array.copy) r.tables;
      seqs = Array.map copy_sq r.seqs;
      n = Array.copy r.n;
    }

  (* Restores [r] to the copy [c], its sequences in place. *)
  let restore r c =
    r.pre <- c.pre;
    r.plen <- c.plen;
    r.owner <- c.owner;
    r.starts <- c.starts;
    r.pins <- c.pins;
    r.tick <- c.tick;
    r.deferred := !(c.deferred);
    r.fresh <- c.fresh;
    r.queue <- c.queue;
    r.tables <- c.tables;
    Array.iteri
      (fun i (s : sq) ->
        let d = r.seqs.(i) in
        d.toks <- s.toks;
        d.committed <- s.committed;
        d.fed <- s.fed;
        d.served <- s.served;
        d.high <- s.high;
        d.live <- s.live;
        d.own <- s.own;
        d.spare <- s.spare;
        d.behind <- s.behind;
        d.bfed <- s.bfed;
        d.bown <- s.bown;
        d.joined <- s.joined;
        d.on <- s.on;
        d.part <- s.part;
        d.marks <- s.marks;
        Array.blit s.low 0 d.low 0 (Array.length s.low))
      c.seqs;
    r.run <- c.run;
    r.n <- c.n;
    r.dropped <- c.dropped

  let make (cfg : config) =
    let stores = Array.of_list cfg.stores in
    let kinds =
      Array.map
        (fun (k, _) ->
          match candidates.(k) with
          | E.Positions { reach; every; _ } -> Pos { reach; every }
          | E.Sequence _ -> Seq)
        stores
    in
    let slots = Array.map snd stores in
    let cols =
      Array.map
        (function
          | Pos { every; _ } -> ceil_div (min cfg.width context) every
          | Seq -> 1)
        kinds
    in
    (* Four times the fewest positions whose full entries take what a start
       holds past them, then the first multiple of every [Positions] store's
       block, found by search. *)
    let spacing =
      let bytes k =
        match candidates.(k) with
        | E.Positions { bytes; _ } | E.Sequence { bytes } -> bytes
      in
      let declared =
        Array.to_list (Array.map (fun (k, _) -> candidates.(k)) stores)
      in
      let own =
        List.fold_left ( + ) 0
          (Array.to_list
             (Array.map
                (fun (k, _) ->
                  match candidates.(k) with
                  | E.Positions { reach = Some rr; every; _ } ->
                      (* The most columns [rr - 1] consecutive positions touch,
                         over their offsets in a block. *)
                      let worst = ref 0 in
                      for o = 0 to every - 1 do
                        let first = o / every and last = (o + rr - 2) / every in
                        if rr > 1 then worst := max !worst (last - first + 1)
                      done;
                      !worst * bytes k
                  | E.Positions { reach = None; _ } -> 0
                  | E.Sequence _ -> bytes k)
                stores))
      in
      let full =
        List.filter_map
          (function
            | E.Positions { reach = None; every; bytes; _ } ->
                Some (every, bytes)
            | _ -> None)
          declared
      in
      let everys =
        List.filter_map
          (function E.Positions { every; _ } -> Some every | _ -> None)
          declared
      in
      if own = 0 || full = [] then 0
      else begin
        let l = List.fold_left (fun l (m, _) -> l * m) 1 full in
        let per = List.fold_left (fun n (m, b) -> n + (b * l / m)) 0 full in
        let s = ref 1 in
        while !s * per < own * l do
          incr s
        done;
        let n = ref (4 * !s) in
        while List.exists (fun m -> !n mod m <> 0) everys do
          incr n
        done;
        !n
      end
    in
    let ctx =
      Array.fold_left min cfg.width
        (Array.mapi
           (fun i k ->
             match k with
             | Pos { reach = None; every } -> min context (slots.(i) * every)
             | Pos _ -> context
             | Seq -> max_int)
           kinds)
    in
    {
      ctx;
      kinds;
      slots;
      cols;
      store_of = Array.map fst stores;
      pre = Array.map (fun n -> Array.make n "") slots;
      plen = Array.map (fun n -> Array.make n 0) slots;
      owner = Array.map (fun n -> Array.make n ("", [||])) slots;
      spacing;
      starts = [];
      pins = [];
      tick = 0;
      deferred = ref [];
      fresh = Array.map (fun _ -> 0) slots;
      queue = Array.map (fun _ -> []) slots;
      tables =
        Array.map (fun c -> Array.init rows (fun _ -> Array.make c (-1))) cols;
      seqs = [||];
      run = 1;
      n = Array.make 6 0;
      dropped = [];
      events = Hashtbl.create 16;
      ev = true;
    }

  let stores r = Array.length r.kinds
  let cell r i row col = r.tables.(i).(row).(col)

  let refs r i x =
    let n = ref 0 in
    Array.iter
      (fun row -> Array.iter (fun v -> if v = x then incr n) row)
      r.tables.(i);
    if r.kinds.(i) = Seq then
      Array.iter
        (fun s -> if s.live && s.spare && s.behind = x then incr n)
        r.seqs;
    !n

  (* [refs r i x] for every slot [x] of store [i], in one pass. *)
  let all_refs r i =
    let n = Array.make r.slots.(i) 0 in
    let add x = if x >= 0 && x < Array.length n then n.(x) <- n.(x) + 1 in
    Array.iter (Array.iter add) r.tables.(i);
    if r.kinds.(i) = Seq then
      Array.iter (fun s -> if s.live && s.spare then add s.behind) r.seqs;
    n

  let free r i =
    Array.fold_left (fun k n -> if n = 0 then k + 1 else k) 0 (all_refs r i)

  let remembered r i =
    let k = ref 0 in
    Array.iteri
      (fun x n -> if n = 0 && r.pre.(i).(x) <> "" then incr k)
      (all_refs r i);
    !k

  let dequeue r i x = r.queue.(i) <- List.filter (fun y -> y <> x) r.queue.(i)
  let enqueue r i x = r.queue.(i) <- r.queue.(i) @ [ x ]

  (* Starts *)

  let depth st = Array.length st.stoks
  let st_key st n = key st.sscope st.stoks n

  (* The entries [st] reads, as store, prefix key and length: in a store without
     a reach the blocks it closes, with a reach those its next token reads, in
     the [Sequence] store its own state. *)
  let reads r st =
    let d = depth st in
    List.concat
      (List.mapi
         (fun i k ->
           let at n = (i, st_key st n, n) in
           match k with
           | Seq -> [ at d ]
           | Pos { reach; every = m } ->
               let lo =
                 match reach with
                 | None -> m
                 | Some rr -> (max 0 (ceil_div (d - rr + 2) m - 1) + 1) * m
               in
               List.filter_map
                 (fun j ->
                   let n = lo + (j * m) in
                   if n <= d then Some (at n) else None)
                 (List.init (d / m) Fun.id))
         (Array.to_list r.kinds))

  (* Whether [x] is the slot kept for an entry of store [i]. *)
  let needed r i x = List.exists (fun ((j, _), y) -> j = i && y = x) r.pins

  let named r i x = refs r i x > 0 || List.mem (i, x) !(r.deferred)

  let holders r i k =
    List.filter (fun x -> r.pre.(i).(x) = k) (List.init r.slots.(i) Fun.id)

  (* Among copies of [k], a start only needs a free one when no row has one. *)
  let share r i k =
    match List.assoc_opt (i, k) r.pins with
    | Some x when not (named r i x) -> (
        match List.find_opt (named r i) (holders r i k) with
        | None -> ()
        | Some y ->
            r.pins <- ((i, k), y) :: List.remove_assoc (i, k) r.pins;
            enqueue r i x)
    | _ -> ()

  let unnamed r i x =
    if needed r i x then share r i r.pre.(i).(x) else enqueue r i x

  (* Sets the starts to [l]. An entry a start comes to read keeps one slot, the
     least-numbered a row names, which leaves the queue; one no start reads any
     more frees its slot, latest position first. *)
  let set_starts r l =
    let named = named r in
    r.starts <- l;
    let want = List.sort_uniq compare (List.concat_map (reads r) l) in
    let wanted (i, k) = List.exists (fun (j, k', _) -> j = i && k' = k) want in
    let kept, gone = List.partition (fun (e, _) -> wanted e) r.pins in
    let fresh =
      List.filter_map
        (fun (i, k, _) ->
          if List.mem_assoc (i, k) kept then None
          else
            let holders = holders r i k in
            match (holders, List.filter (named i) holders) with
            | [], _ -> None
            | _, [] -> failwith "a start's entry is named by no row"
            | _, x :: _ ->
                dequeue r i x;
                Some ((i, k), x))
        want
    in
    r.pins <- kept @ fresh;
    List.iter
      (fun ((i, _), x) -> if not (named i x) then enqueue r i x)
      (List.sort
         (fun ((i, _), x) ((j, _), y) ->
           compare (i, r.plen.(j).(y), x) (j, r.plen.(i).(x), y))
         gone)

  let find_start r scope toks n =
    List.find_opt
      (fun st ->
        st.sscope = scope && depth st = n && st_key st n = key scope toks n)
      r.starts

  let replace r st st' =
    r.starts <- List.map (fun x -> if x == st then st' else x) r.starts

  let rest r st =
    r.tick <- r.tick + 1;
    { st with since = r.tick }

  let make_start r scope toks n ~kept =
    match find_start r scope toks n with
    | Some st -> if kept && not st.kept then replace r st { st with kept }
    | None ->
        event r (if kept then "a kept start made" else "a stop start made");
        let st =
          rest r
            {
              sscope = scope;
              stoks = Array.sub toks 0 n;
              kept;
              standing = 0;
              since = 0;
            }
        in
        set_starts r (r.starts @ [ st ])

  let drop_start r st = set_starts r (List.filter (fun x -> x != st) r.starts)

  let take r i =
    let rec go () =
      let f = r.fresh.(i) in
      if f < r.slots.(i) then begin
        r.fresh.(i) <- f + 1;
        Some f
      end
      else
        match r.queue.(i) with
        | x :: _ -> Some x
        | [] -> (
            let idle = List.filter (fun st -> st.standing = 0) r.starts in
            match List.sort (fun a b -> compare a.since b.since) idle with
            | [] -> None
            | st :: _ ->
                event r "an idle start given up";
                drop_start r st;
                go ())
    in
    go ()

  let raw r i row col v =
    if v >= 0 then dequeue r i v;
    r.tables.(i).(row).(col) <- v

  let point r i row col v =
    let old = cell r i row col in
    if old <> v then begin
      raw r i row col v;
      if old >= 0 && refs r i old = 0 then unnamed r i old
    end

  let write r i x s n =
    r.pre.(i).(x) <- key_of s n;
    r.plen.(i).(x) <- n;
    r.owner.(i).(x) <- (s.scope, Array.sub s.toks 0 n);
    share r i r.pre.(i).(x)

  let names_slots r s =
    (s.spare && s.behind >= 0)
    || Array.exists (fun t -> Array.exists (fun v -> v >= 0) t.(s.row)) r.tables

  (* Sequences' verbs *)

  let get r id = r.seqs.(id)

  let live r id =
    let s = get r id in
    if not s.live then invalid_arg "finished";
    s

  (* [s] stands at the start of its [fed] tokens, if any. *)
  let stand r s =
    if s.fed > 0 && (not s.on) && not s.spare then
      match find_start r s.scope s.toks s.fed with
      | None -> ()
      | Some st ->
          replace r st { st with standing = st.standing + 1 };
          s.on <- true

  (* [s] leaves the start it stands at, having gone on from it if [on]. *)
  let leave r s ~on =
    if s.on then begin
      let st = Option.get (find_start r s.scope s.toks s.fed) in
      let standing = st.standing - 1 in
      s.on <- false;
      let kept = st.kept || (on && standing > 0) in
      if on && not kept then begin
        event r "an end gone on from";
        drop_start r st
      end
      else begin
        if on && not st.kept then event r "an end two sequences stood at";
        let st' = { st with kept; standing } in
        replace r st (if standing = 0 then rest r st' else st')
      end
    end

  let keeps r s q =
    q = s.part || List.mem q s.marks
    || (r.spacing > 0 && q mod r.spacing = 0 && q < s.admitted)

  (* The tokens a lane may feed [s] from [f], parting at [part]. *)
  let until r s ~part f =
    if Array.exists (( = ) Seq) r.kinds then begin
      let q = ref (f + 1) in
      while
        !q < len s
        && not
             (!q = part || List.mem !q s.marks
             || (r.spacing > 0 && !q mod r.spacing = 0 && !q < s.admitted))
      do
        incr q
      done;
      !q - f
    end
    else len s - f

  (* Each prefix the engine remembers the end of: slots', live sequences' fed
     tokens and starts', as a scope, tokens and their count. *)
  let prefixes r =
    let l = ref [] in
    Array.iteri
      (fun i a ->
        Array.iteri
          (fun x (sc, tk) ->
            if r.pre.(i).(x) <> "" then l := (sc, tk, Array.length tk) :: !l)
          a)
      r.owner;
    Array.iter
      (fun q -> if q.live && q.fed > 0 then l := (q.scope, q.toks, q.fed) :: !l)
      r.seqs;
    List.iter (fun st -> l := (st.sscope, st.stoks, depth st) :: !l) r.starts;
    !l

  (* The longest remembered prefix of [s]'s first [min committed (len - 1)]
     tokens, if a longer remembered one goes on from it, else 0. *)
  let parting r s =
    let held = prefixes r in
    (* A remembered prefix of at least [m] tokens whose first [n] are [s]'s. *)
    let has n m =
      List.exists (fun (sc, tk, l) -> l >= m && key sc tk n = key_of s n) held
    in
    let limit = min s.committed (len s - 1) in
    let d = ref 0 in
    while !d < limit && has (!d + 1) (!d + 1) do
      incr d
    done;
    if !d > 0 && has !d (!d + 1) then !d else 0

  let admit r scope ids =
    let n = Array.length ids in
    if n = 0 then invalid_arg "empty";
    if n > r.ctx then Error Too_long
    else
      let used row = Array.exists (fun s -> s.live && s.row = row) r.seqs in
      match
        List.find_opt (fun row -> not (used row)) (List.init rows Fun.id)
      with
      | None -> Error No_row
      | Some row ->
          let id = Array.length r.seqs in
          let s =
            {
              id;
              row;
              scope;
              toks = Array.copy ids;
              committed = n;
              fed = 0;
              served = r.run - 1;
              high = 0;
              live = true;
              own = false;
              spare = false;
              behind = -1;
              bfed = 0;
              bown = false;
              joined = 0;
              low = Array.make (stores r) 0;
              admitted = n;
              on = false;
              part = 0;
              marks = [];
            }
          in
          r.seqs <- Array.append r.seqs [| s |];
          Ok id

  let append r s ids ~committed =
    if len s + Array.length ids > r.ctx then invalid_arg "context";
    s.toks <- Array.append s.toks ids;
    if committed then s.committed <- len s

  let push r id ids =
    let s = live r id in
    if len s > s.committed then invalid_arg "guesses";
    append r s ids ~committed:true

  let guess r id ids = append r (live r id) ids ~committed:false

  (* Drops [s]'s columns no later token reads; [defer] takes what it unnames. *)
  let drop ?defer r s =
    let f = if s.spare then s.bfed else min s.fed s.committed in
    Array.iteri
      (fun i k ->
        match k with
        | Pos { reach = Some rr; every = m } ->
            let lim = f - rr + 1 in
            let hi = (lim / m) - 1 and lo = s.low.(i) in
            if lim > 0 && hi >= lo then begin
              for j = hi downto lo do
                let old = cell r i s.row j in
                if old >= 0 then
                  match defer with
                  | Some d ->
                      raw r i s.row j (-1);
                      d := (i, old) :: !d;
                      r.dropped <- (i, old, s.row) :: r.dropped
                  | None -> point r i s.row j (-1)
              done;
              s.low.(i) <- hi + 1
            end
        | _ -> ())
      r.kinds

  let release r s =
    leave r s ~on:false;
    let stop =
      if not s.spare then s.fed else if s.behind >= 0 then s.bfed else 0
    in
    if stop > 0 then make_start r s.scope s.toks stop ~kept:false;
    s.part <- 0;
    Array.iteri
      (fun i _ ->
        for j = r.cols.(i) - 1 downto 0 do
          if cell r i s.row j >= 0 then point r i s.row j (-1)
        done)
      r.kinds;
    if s.spare then begin
      s.spare <- false;
      let b = s.behind in
      Array.iteri
        (fun i k -> if k = Seq && b >= 0 && refs r i b = 0 then unnamed r i b)
        r.kinds
    end;
    s.behind <- -1;
    s.own <- false;
    s.joined <- 0;
    Array.fill s.low 0 (Array.length s.low) 0;
    s.fed <- 0

  let commit r id n =
    let s = live r id in
    if n < s.committed || n > len s then invalid_arg "commit";
    let f = s.fed in
    if len s > s.committed then
      event r
        (if n = len s then "a commit keeping all guesses"
         else "a commit dropping guesses");
    if n < f then leave r s ~on:false;
    let nf =
      if s.spare then begin
        let b = s.behind and i = ref 0 in
        Array.iteri (fun j k -> if k = Seq then i := j) r.kinds;
        let i = !i in
        s.spare <- false;
        s.behind <- -1;
        if n >= f then begin
          if b >= 0 && refs r i b = 0 then unnamed r i b;
          f
        end
        else begin
          event r "a short commit over a Sequence store";
          let old = cell r i s.row 0 in
          raw r i s.row 0 b;
          if old >= 0 && refs r i old = 0 then unnamed r i old;
          s.own <- s.bown;
          s.bfed
        end
      end
      else min n f
    in
    s.toks <- Array.sub s.toks 0 n;
    s.committed <- n;
    Array.iteri
      (fun i k ->
        match k with
        | Pos { every = m; _ } ->
            for j = r.cols.(i) - 1 downto nf / m do
              if cell r i s.row j >= 0 then point r i s.row j (-1)
            done
        | Seq -> ())
      r.kinds;
    s.fed <- nf;
    drop r s;
    stand r s

  let keep r id n =
    let s = live r id in
    if n < 1 || n < s.fed || n > s.committed then invalid_arg "keep";
    if n = s.fed then begin
      make_start r s.scope s.toks n ~kept:true;
      stand r s
    end
    else if not (List.mem n s.marks) then
      s.marks <- List.merge compare [ n ] s.marks

  let suspend r id =
    let s = live r id in
    release r s;
    r.n.(5) <- r.n.(5) + 1

  let finish r id =
    let s = get r id in
    if s.live then begin
      release r s;
      s.live <- false
    end

  let reset r =
    r.dropped <- [];
    Array.iteri
      (fun i n ->
        r.pre.(i) <- Array.make n "";
        r.plen.(i) <- Array.make n 0;
        r.owner.(i) <- Array.make n ("", [||]);
        r.fresh.(i) <- 0;
        r.queue.(i) <- [];
        Array.iter
          (fun row -> Array.fill row 0 (Array.length row) (-1))
          r.tables.(i))
      r.slots;
    Array.iter
      (fun s ->
        if s.live then begin
          s.toks <- Array.sub s.toks 0 s.committed;
          s.fed <- 0;
          s.served <- 0;
          s.own <- false;
          s.spare <- false;
          s.behind <- -1;
          s.joined <- 0;
          s.on <- false;
          s.part <- 0;
          Array.fill s.low 0 (Array.length s.low) 0
        end)
      r.seqs;
    r.starts <- [];
    r.pins <- [];
    r.run <- 1

  (* Joins *)

  let holds r i k =
    let found = ref false in
    Array.iter (fun p -> if p = k then found := true) r.pre.(i);
    !found

  (* The slots a join may name among [cands] holding its prefix, of which
     [named] are named. *)
  let choices r i named cands =
    match (named, List.filter (needed r i) cands) with
    | x :: _, _ | [], x :: _ -> [ x ]
    | [], [] -> cands

  let join_point r s =
    let valid l =
      let ok = ref true in
      Array.iteri
        (fun i k ->
          match k with
          | Seq -> if not (holds r i (key_of s l)) then ok := false
          | Pos { reach; every = m } ->
              let lo =
                match reach with None -> m | Some rr -> max m (l - rr + 2)
              in
              let d = ref (ceil_div lo m * m) in
              while !d <= l do
                if not (holds r i (key_of s !d)) then ok := false;
                d := !d + m
              done)
        r.kinds;
      !ok
    in
    let rec go l = if l <= 0 then 0 else if valid l then l else go (l - 1) in
    go (min s.committed (len s - 1))

  (* [adopt i row col allowed] is the slot a join names among [allowed]. *)
  let join r s ~adopt =
    let l = join_point r s and p = parting r s in
    if l > 0 then begin
      event r "a join";
      Array.iteri
        (fun i k ->
          event r ("a join in a store of " ^ names.(r.store_of.(i)));
          let name col k =
            let all = List.init r.slots.(i) Fun.id in
            let cands = List.filter (fun x -> r.pre.(i).(x) = k) all in
            let named = List.filter (fun x -> refs r i x > 0) cands in
            event r
              (if named <> [] then "a join of named slots"
               else "a join of remembered slots");
            (* The least named slot, else the one kept for a start, else any
               holding the prefix. *)
            let x = adopt i s.row col (choices r i named cands) in
            Array.iter
              (fun q ->
                if
                  q.live && q.row <> s.row && q.joined > 0
                  && cell r i q.row col = x
                then event r "a join of a join")
              r.seqs;
            raw r i s.row col x
          in
          match k with
          | Seq ->
              name 0 (key_of s l);
              s.own <- false
          | Pos { reach; every = m } ->
              let lo =
                match reach with
                | None -> 0
                | Some rr -> max 0 (ceil_div (l - rr + 2) m - 1)
              in
              for j = lo to (l / m) - 1 do
                name j (key_of s ((j + 1) * m))
              done;
              if reach <> None then s.low.(i) <- lo)
        r.kinds;
      if Hashtbl.mem r.events "a remembered slot taken" then
        event r "a remembered slot taken before a join";
      s.fed <- l;
      s.joined <- l;
      r.n.(2) <- r.n.(2) + l
    end;
    if p > l then begin
      event r "a parting past a join";
      s.part <- p
    end
    else if p > 0 then begin
      event r "a parting at a join";
      make_start r s.scope s.toks l ~kept:true
    end;
    if l > 0 && keeps r s l then begin
      event r "a join on a kept place";
      make_start r s.scope s.toks l ~kept:true
    end;
    s.marks <- List.filter (fun m -> m > l) s.marks;
    stand r s

  (* Calls *)

  exception Full of int * int

  type made = {
    m_lanes : (int * int * int * bool) list;
    m_ids : int array;
    m_pos : int array;
    m_row : int array;
    m_writes : int array array;
    m_after : int array array array;
  }

  (* Makes the call of [ss] numbered [number], or [Error (s, store)] for the
     first [s] whose writes a store cannot hold, leaving [r] changed: the caller
     restores it. [laws] checks the tables after the joins. *)
  (* Names in [s]'s row the slots holding the blocks its lane closes. *)
  let reuse r s ~seq ~adopt =
    let f = s.fed in
    Array.iteri
      (fun i kind ->
        match kind with
        | Pos { every = m; _ } ->
            for q = f to f + min seq (until r s ~part:s.part f) - 1 do
              let k = key_of s (q + 1) in
              let all = List.init r.slots.(i) Fun.id in
              let cands = List.filter (fun x -> r.pre.(i).(x) = k) all in
              if (q + 1) mod m = 0 && cands <> [] then begin
                event r "a held block named";
                let named = List.filter (fun x -> refs r i x > 0) cands in
                let col = ((q + 1) / m) - 1 in
                let x = adopt i s.row col (choices r i named cands) in
                raw r i s.row col x
              end
            done
        | Seq -> ())
      r.kinds

  let apply_call r (shape : E.shape) ss ~adopt ~number ~laws =
    List.iter (fun s -> if s.fed = 0 then join r s ~adopt) ss;
    List.iter (fun s -> reuse r s ~seq:shape.seq ~adopt) ss;
    let before = Array.map (Array.map Array.copy) r.tables in
    laws r before;
    let batch = shape.batch and seq = shape.seq in
    let ids = Array.make (batch * seq) 0
    and pos = Array.make (batch * seq) (-1) in
    let row = Array.make batch (-1) in
    let writes =
      Array.map
        (function
          | Seq -> Array.make batch (-1)
          | Pos _ -> Array.make (batch * seq) (-1))
        r.kinds
    in
    let deferred = r.deferred in
    deferred := [];
    let lanes = ref [] in
    match
      List.iteri
        (fun b s ->
          let f = s.fed in
          let k = min seq (until r s ~part:s.part f) in
          if k < min seq (len s - f) then event r "a lane cut at a kept place";
          leave r s ~on:true;
          let at = (b * seq) + seq - k in
          let slot i =
            match take r i with
            | None -> raise (Full (s.id, i))
            | Some x ->
                if r.pre.(i).(x) <> "" then event r "a remembered slot taken";
                x
          in
          Array.iteri
            (fun i kind ->
              match kind with
              | Pos { every = m; _ } ->
                  for q = f to f + k - 1 do
                    let col = ((q + 1) / m) - 1 in
                    let named () =
                      let x = cell r i s.row col in
                      x >= 0 && r.pre.(i).(x) = key_of s (q + 1)
                    in
                    if (q + 1) mod m = 0 && not (named ()) then begin
                      let x = slot i in
                      let old = cell r i s.row col in
                      if old >= 0 then deferred := (i, old) :: !deferred;
                      raw r i s.row col x;
                      write r i x s (q + 1);
                      writes.(i).(at + q - f) <- x
                    end
                  done
              | Seq ->
                  let cur = cell r i s.row 0
                  and guessing = f + k > s.committed in
                  let x =
                    (* A slot this call stops naming stays named until the call
                       ends. *)
                    let held =
                      List.length (List.filter (( = ) (i, cur)) !deferred)
                    in
                    if
                      cur >= 0 && s.own
                      && refs r i cur + held = 1
                      && (not guessing)
                      && not (needed r i cur)
                    then cur
                    else begin
                      if cur >= 0 && not guessing then
                        event r
                          (if not s.own then
                             "copy-on-write of a joined Sequence slot"
                           else if refs r i cur + held = 1 then
                             "copy-on-write of a Sequence slot a start needs"
                           else "copy-on-write of a shared Sequence slot");
                      let x = slot i in
                      if guessing && not s.spare then begin
                        s.spare <- true;
                        s.behind <- cur;
                        s.bfed <- f;
                        s.bown <- s.own
                      end
                      else if cur >= 0 then deferred := (i, cur) :: !deferred;
                      raw r i s.row 0 x;
                      s.own <- true;
                      x
                    end
                  in
                  write r i x s (f + k);
                  writes.(i).(b) <- x)
            r.kinds;
          for j = 0 to k - 1 do
            ids.(at + j) <- s.toks.(f + j);
            pos.(at + j) <- f + j
          done;
          row.(b) <- s.row;
          for q = f + 1 to f + k do
            if keeps r s q then begin
              if q < f + k then event r "a start made inside a lane";
              if r.spacing > 0 && q mod r.spacing = 0 && q < s.admitted then
                event r "a spaced start";
              if List.mem q s.marks then event r "a start kept";
              make_start r s.scope s.toks q ~kept:true
            end
          done;
          if s.part <= f + k then s.part <- 0;
          s.marks <- List.filter (fun m -> m > f + k) s.marks;
          r.n.(3) <- r.n.(3) + max 0 (min (f + k) s.high - f);
          s.high <- max s.high (f + k);
          s.fed <- f + k;
          s.served <- number;
          r.n.(1) <- r.n.(1) + k;
          stand r s;
          lanes := (s.id, f, k, f + k = len s) :: !lanes)
        ss
    with
    | exception Full (id, i) ->
        deferred := [];
        Error (id, i)
    | () ->
        let after = Array.map (Array.map Array.copy) r.tables in
        r.dropped <- [];
        List.iter (fun s -> drop ~defer:deferred r s) ss;
        (* The frees, latest position first, each where its last naming went. *)
        let order =
          List.stable_sort
            (fun (i, a) (j, b) -> compare r.plen.(j).(b) r.plen.(i).(a))
            (List.rev !deferred)
        in
        let rec go = function
          | [] -> ()
          | (i, x) :: rest ->
              deferred := rest;
              if (not (List.mem (i, x) rest)) && refs r i x = 0 then
                unnamed r i x;
              go rest
        in
        go order;
        let fedn = List.fold_left (fun n (_, _, k, _) -> n + k) 0 !lanes in
        r.n.(0) <- r.n.(0) + 1;
        r.n.(4) <- r.n.(4) + (batch * seq) - fedn;
        Ok
          {
            m_lanes = List.rev !lanes;
            m_ids = ids;
            m_pos = pos;
            m_row = row;
            m_writes = writes;
            m_after = after;
          }

  let canonical _ _ _ allowed = List.hd allowed
  let no_laws _ _ = ()

  (* Planning *)

  let room r n =
    let ok = ref true in
    Array.iteri (fun i _ -> if free r i < n then ok := false) r.kinds;
    !ok

  let plan r (shapes : E.shape list) ss =
    List.iter
      (fun (sh : E.shape) ->
        if sh.batch < 1 || sh.seq < 1 || sh.cells < 1 then invalid_arg "shape")
      shapes;
    let ss = List.map (live r) ss in
    let rec distinct = function
      | [] -> ()
      | s :: rest ->
          if List.memq s rest then invalid_arg "twice" else distinct rest
    in
    distinct ss;
    (* What a lane may feed [s], owing [o] past the join it would make. *)
    let cap s o =
      let f = len s - o in
      let part =
        if s.fed > 0 then s.part
        else
          let p = parting r s in
          if p > f then p else 0
      in
      until r s ~part f
    in
    let choose fits ks =
      let lanes (sh : E.shape) = List.filteri (fun i _ -> i < sh.batch) ks in
      let feeds (sh : E.shape) =
        List.fold_left (fun n (s, o) -> n + min sh.seq (cap s o)) 0 (lanes sh)
      in
      let better (a : E.shape) (b : E.shape) =
        feeds a > feeds b
        || (feeds a = feeds b && a.batch * a.seq < b.batch * b.seq)
      in
      let best =
        List.fold_left
          (fun m sh -> if better sh m then sh else m)
          (List.hd fits) (List.tl fits)
      in
      (best, List.map fst (lanes best))
    in
    let excluded = ref [] in
    let rec attempt () =
      let cands = List.filter (fun s -> not (List.memq s !excluded)) ss in
      let due =
        List.filter_map
          (fun s ->
            let o = len s - if s.fed = 0 then join_point r s else s.fed in
            if o > 0 then Some (s, o) else None)
          cands
      in
      match due with
      | [] -> `None
      | (lead, _) :: _ ->
          let kind ks ~single =
            if ks = [] then None
            else
              let fits =
                List.filter (fun (sh : E.shape) -> sh.seq = 1 = single) shapes
              in
              if fits = [] then invalid_arg "no shape";
              Some (fits, ks)
          in
          let kinds =
            List.filter_map Fun.id
              [
                kind (List.filter (fun (_, o) -> o = 1) due) ~single:true;
                kind (List.filter (fun (_, o) -> o > 1) due) ~single:false;
              ]
          in
          let least (fits, ks) =
            let _, lanes = choose fits ks in
            List.fold_left (fun m s -> min m s.served) max_int lanes
          in
          let order =
            List.stable_sort (fun a b -> compare (least a) (least b)) kinds
          in
          try_kinds ~cands ~lead order
    and try_kinds ~cands ~lead = function
      | [] -> `None
      | (fits, ks) :: rest -> (
          let shape, lanes = choose fits ks in
          match go ~cands ~lead ~fits ~pool:ks shape lanes with
          | `Call c -> `Call c
          | `Restart -> attempt ()
          | `Empty -> try_kinds ~cands ~lead rest)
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
        let rec earlier n acc = function
          | [] -> acc
          | s :: rest ->
              let acc = if s.fed = 0 then (s, n) :: acc else acc in
              earlier (if s.fed > 0 then n + 1 else n) acc rest
        in
        let fresh =
          List.filter (fun (s, _) -> List.memq s lanes) (earlier 0 [] ss)
        in
        let snap = copy r in
        r.ev <- false;
        let made =
          apply_call r shape lanes ~adopt:canonical ~number:0 ~laws:no_laws
        in
        let fails =
          match made with
          | Ok _ -> List.find_opt (fun (_, n) -> not (room r n)) fresh
          | Error _ -> None
        in
        restore r snap;
        r.ev <- true;
        match made with
        | Ok _ -> (
            match fails with
            | None -> `Call (shape, lanes)
            | Some (s, _) ->
                event r "plan declining a new sequence";
                drop [ s ])
        | Error (id, _) -> (
            let s = get r id in
            let rec after = function
              | [] -> []
              | q :: rest -> if q == s then rest else after rest
            in
            let later = List.filter (names_slots r) (after cands) in
            let outside =
              List.filter
                (fun q -> q.live && (not (List.memq q ss)) && names_slots r q)
                (Array.to_list r.seqs)
            in
            let victim =
              match (List.rev later, List.rev outside) with
              | v :: _, _ | [], v :: _ -> Some v
              | [], [] -> None
            in
            match victim with
            | Some v ->
                event r "plan suspending";
                release r v;
                r.n.(5) <- r.n.(5) + 1;
                excluded := v :: !excluded;
                `Restart
            | None ->
                if after lanes <> [] then drop (after lanes)
                else begin
                  let alone =
                    Array.for_all
                      (fun q -> q == s || not (q.live && names_slots r q))
                      r.seqs
                  in
                  if s == lead && alone then invalid_arg "alone";
                  drop [ s ]
                end)
    in
    attempt ()

  let numbers r id =
    let s = live r id in
    {
      E.row = s.row;
      length = len s;
      committed = s.committed;
      fed = s.fed;
      served = s.served;
    }

  let counts r =
    {
      E.live = Array.fold_left (fun n s -> if s.live then n + 1 else n) 0 r.seqs;
      free = Array.init (stores r) (free r);
      remembered = Array.init (stores r) (remembered r);
      calls = r.n.(0);
      tokens = r.n.(1);
      joined = r.n.(2);
      refed = r.n.(3);
      padding = r.n.(4);
      suspensions = r.n.(5);
    }
end

(* Judging a call against the reference *)

(* The lane a write of store [i] at index [at] belongs to. *)
let lane_of (r : R.t) sm i at =
  match r.kinds.(i) with R.Seq -> at | R.Pos _ -> at / sm.shape.seq

(* Law 2: after the edits, a live row's cell names a slot holding its prefix. *)
let law_cells (r : R.t) sm before =
  Array.iter
    (fun (s : R.sq) ->
      if s.live then
        Array.iteri
          (fun i kind ->
            Array.iteri
              (fun col x ->
                if x >= 0 then
                  let n =
                    match kind with
                    | R.Pos { every; _ } -> (col + 1) * every
                    | R.Seq -> s.fed
                  in
                  equal string
                    ~msg:
                      (Printf.sprintf "law 2: store %d, row %d, column %d" i
                         s.row col)
                    (R.key_of s n)
                    sm.pools.(i).(x))
              before.(i).(s.row))
          r.kinds)
    r.seqs

(* Law 3: no slot written twice, nor one another row's cell names. *)
let law_targets (r : R.t) sm =
  Array.iteri
    (fun i w ->
      let seen = Hashtbl.create 8 in
      Array.iteri
        (fun at x ->
          if x >= 0 then begin
            if Hashtbl.mem seen x then
              failf "law 3: store %d, slot %d written twice" i x;
            Hashtbl.replace seen x ();
            let own = sm.row.(lane_of r sm i at) in
            Array.iteri
              (fun row cells ->
                if row <> own && Array.mem x cells then
                  failf "law 3: store %d, slot %d written while row %d names it"
                    i x row)
              sm.before.(i)
          end)
        w)
    sm.writes

(* Runs numbered in order, each cell set once in a call's pieces. *)
let law_pieces (r : R.t) sm =
  equal (list int) ~msg:"fixes are numbered from the next run"
    (List.init (List.length sm.fixes) (fun i -> r.run + i))
    (List.map fst sm.fixes);
  equal int ~msg:"the step follows its fixes"
    (r.run + List.length sm.fixes)
    sm.number;
  let cells = sm.shape.cells in
  List.iteri
    (fun i _ ->
      let seen = Hashtbl.create 8 in
      List.iter
        (fun piece ->
          let p = List.nth piece i in
          equal int ~msg:"an edit is [3; cells]" (3 * cells) (Array.length p);
          for c = 0 to cells - 1 do
            if p.(c) >= 0 then begin
              let k = (p.(c), p.(cells + c)) in
              if Hashtbl.mem seen k then
                failf "store %d, cell (%d, %d) set twice in one call" i (fst k)
                  (snd k);
              Hashtbl.replace seen k ()
            end
          done)
        (sm.edits :: List.map snd sm.fixes))
    sm.edits

(* The cells a call's fixes and edits set. *)
let edited sm =
  let h = Hashtbl.create 16 in
  List.iter
    (List.iteri (fun i p ->
         let cells = Array.length p / 3 in
         for c = 0 to cells - 1 do
           if p.(c) >= 0 then
             Hashtbl.replace h (i, p.(c), p.(cells + c)) p.((2 * cells) + c)
         done))
    (List.map snd sm.fixes @ [ sm.edits ]);
  h

let mat = array (array (array int))

let judge_call (r : R.t) shape ss (o : (summary, int) result) =
  match o with
  | Error id -> (
      let snap = R.copy r in
      let made =
        R.apply_call r shape ss ~adopt:R.canonical ~number:0 ~laws:R.no_laws
      in
      R.restore r snap;
      match made with
      | Error (id', i) ->
          R.event r ("No_room from a store of " ^ names.(r.store_of.(i)));
          equal int ~msg:"No_room's sequence" id' id
      | Ok _ -> failf "No_room %d where the reference fits the call" id)
  | Ok sm -> (
      law_pieces r sm;
      let set = edited sm in
      (* A join names, of the slots it may, the one the edits set. *)
      let adopt i row col allowed =
        let x =
          match Hashtbl.find_opt set (i, row, col) with
          | Some x -> x
          | None -> r.tables.(i).(row).(col)
        in
        if not (List.mem x allowed) then
          failf "store %d, row %d, column %d joins slot %d, not one of [%s]" i
            row col x
            (String.concat "; " (List.map string_of_int allowed));
        x
      in
      let laws r before =
        if sm.ran then begin
          equal mat ~msg:"the tables after the edits" before sm.before;
          law_cells r sm before
        end
      in
      let previous = r.dropped in
      match R.apply_call r shape ss ~adopt ~number:sm.number ~laws with
      | Error (id, _) -> failf "the reference expects No_room %d" id
      | Ok m ->
          equal (list (quad int int int bool)) ~msg:"lanes" m.m_lanes sm.lanes;
          equal (array int) ~msg:"ids" m.m_ids sm.ids;
          equal (array int) ~msg:"pos" m.m_pos sm.pos;
          equal (array int) ~msg:"row" m.m_row sm.row;
          equal
            (array (array int))
            ~msg:"writes, the free list's head" m.m_writes sm.writes;
          if sm.ran then begin
            equal (list string) ~msg:"what the step read" [] sm.reads;
            equal mat ~msg:"the tables after the step" m.m_after sm.after;
            law_targets r sm
          end;
          Array.iteri
            (fun i w ->
              Array.iteri
                (fun at x ->
                  let own = sm.row.(lane_of r sm i at) in
                  if
                    x >= 0
                    && List.exists
                         (fun (i', x', row) ->
                           i = i' && x = x' && row <> own
                           && Array.mem row sm.row)
                         previous
                  then
                    R.event r
                      "a column freed by one call taken by the next beside its \
                       old row")
                w)
            sm.writes;
          r.run <- sm.number + 1)

let pp_shape ppf (s : E.shape) =
  Format.fprintf ppf "{ %d; %d; %d }" s.batch s.seq s.cells

let shape_w = Testable.make ~pp:pp_shape ~equal:( = )

let judge_plan (r : R.t) shapes ids (o : (summary option, unit) result) =
  let snap = R.copy r in
  match R.plan r shapes ids with
  | exception Invalid_argument _ -> (
      R.restore r snap;
      match o with Error () -> () | Ok _ -> fail "the reference raises")
  | `None -> (
      match o with Ok None -> () | _ -> fail "the reference plans nothing")
  | `Call (shape, (lanes : R.sq list)) -> (
      match o with
      | Ok (Some sm) ->
          equal shape_w ~msg:"plan's shape" shape sm.shape;
          judge_call r shape lanes (Ok sm)
      | _ ->
          failf "the reference plans a call of [%s]"
            (String.concat "; "
               (List.map (fun (s : R.sq) -> string_of_int s.id) lanes)))

(* The system: the engine, a device, and what a caller keeps *)

type dev = {
  mutable books : Nx.host Nx.int64_t list * Nx.host Nx.int64_t;
  pools : string array array;
}

type sys = {
  e : E.t;
  kinds : R.kind array;
  slots : int array;
  mutable seqs : E.sequence array;
  mutable scopes : string array;
  mutable known : int array array; (* Each sequence's tokens, last seen. *)
  mutable finished : bool array;
  mutable dev : dev;
}

let fresh_dev e slots =
  {
    books = E.books e Nx.Host.on;
    pools = Array.map (fun n -> Array.make n "") slots;
  }

let s_make (cfg : config) =
  let stores = List.map (fun (k, n) -> (candidates.(k), n)) cfg.stores in
  let e = E.make ~rows ~width:cfg.width stores in
  let slots = Array.of_list (List.map snd cfg.stores) in
  {
    e;
    kinds = (R.make cfg).kinds;
    slots;
    seqs = [||];
    scopes = [||];
    known = [||];
    finished = [||];
    dev = fresh_dev e slots;
  }

let refresh s =
  Array.iteri
    (fun i q -> if not s.finished.(i) then s.known.(i) <- E.tokens s.e q)
    s.seqs

let num n = Nx.scalar Nx.int64 (Int64.of_int n)

let table t =
  let c = Nx.dim 1 t and a = ints t in
  Array.init (Nx.dim 0 t) (fun i -> Array.sub a (i * c) c)

let of_table m =
  Nx.init Nx.int64
    [| Array.length m; Array.length m.(0) |]
    (fun i -> Int64.of_int m.(i.(0)).(i.(1)))

let summary ?(ran = false) ?(before = [||]) ?(after = [||]) ?(pools = [||])
    ?(chosen = [||]) ?(reads = []) (c : E.call) =
  {
    shape = c.shape;
    number = c.number;
    fixes = List.map (fun (n, p) -> (n, List.map ints p)) c.fixes;
    edits = List.map ints c.edits;
    ids = ints c.ids;
    pos = ints c.pos;
    row = ints c.row;
    writes = Array.of_list (List.map ints c.writes);
    lanes = List.map lane_tuple c.lanes;
    ran;
    before;
    after;
    pools;
    chosen;
    reads;
  }

(* Runs [c] on the device: its fixes and edits through [apply], then the step.
   Each token reads the columns its stores give it, and each lane its state; a
   token writes, where [writes] says, the entry of its lane's scope and tokens,
   and names the slot in its cell, or at [-1] writes nothing; it chooses the
   hash of its entry. A read of a slot not holding the entry it needs is
   reported. *)
let step s (c : E.call) =
  List.iter
    (fun (n, piece) -> s.dev.books <- E.apply s.dev.books (num n) piece)
    c.fixes;
  s.dev.books <- E.apply s.dev.books (num c.number) c.edits;
  let tables = Array.of_list (List.map table (fst s.dev.books)) in
  let before = Array.map (Array.map Array.copy) tables in
  let pools = Array.map Array.copy s.dev.pools in
  let seq = c.shape.seq in
  let ids = ints c.ids and pos = ints c.pos and row = ints c.row in
  let writes = Array.of_list (List.map ints c.writes) in
  let chosen = Array.make (c.shape.batch * seq) (-1) in
  let reads = ref [] in
  (* A lane reads what the slots held before the step, or what it wrote
     itself. *)
  let mine = Hashtbl.create 8 in
  let read i rw col k =
    let x = tables.(i).(rw).(col) in
    let entry () =
      match Hashtbl.find_opt mine (i, x) with
      | Some e -> e
      | None -> pools.(i).(x)
    in
    if x < 0 || entry () <> k then
      reads :=
        Printf.sprintf "store %d, row %d, column %d: slot %d for %s" i rw col x
          k
        :: !reads
  in
  List.iteri
    (fun b (l : E.lane) ->
      let id = (l.sequence :> int) in
      let toks = Array.copy (E.tokens s.e l.sequence) in
      for j = 0 to seq - 1 do
        let p = pos.((b * seq) + j) in
        if p >= 0 then toks.(p) <- ids.((b * seq) + j)
      done;
      let k n = key s.scopes.(id) toks n in
      Hashtbl.reset mine;
      let rw = row.(b) in
      Array.iteri
        (fun i kind ->
          match kind with
          | R.Seq when l.first > 0 -> read i rw 0 (k l.first)
          | _ -> ())
        s.kinds;
      for j = 0 to seq - 1 do
        let p = pos.((b * seq) + j) in
        if p >= 0 then begin
          chosen.((b * seq) + j) <- choose (k (p + 1));
          Array.iteri
            (fun i kind ->
              match kind with
              | R.Pos { reach; every } ->
                  (* The closed blocks among the earlier positions it reads,
                     counted from 1. *)
                  let lo = match reach with None -> 1 | Some r -> p + 2 - r in
                  for col = 0 to (p / every) - 1 do
                    if (col + 1) * every >= lo then
                      read i rw col (k ((col + 1) * every))
                  done;
                  let x = writes.(i).((b * seq) + j) in
                  if (p + 1) mod every = 0 && x >= 0 then begin
                    tables.(i).(rw).(((p + 1) / every) - 1) <- x;
                    Hashtbl.replace mine (i, x) (k (p + 1));
                    s.dev.pools.(i).(x) <- k (p + 1)
                  end
              | R.Seq -> ())
            s.kinds
        end
      done;
      Array.iteri
        (fun i kind ->
          match kind with
          | R.Seq ->
              let x = writes.(i).(b) in
              tables.(i).(rw).(0) <- x;
              s.dev.pools.(i).(x) <- k (l.first + l.count)
          | R.Pos _ -> ())
        s.kinds)
    c.lanes;
  s.dev.books <- (Array.to_list (Array.map of_table tables), snd s.dev.books);
  summary ~ran:true ~before ~after:tables ~pools ~chosen
    ~reads:(List.rev !reads) c

(* The sequences drawn picks name: admitted, each once, live and due. *)
let resolve ~count ~live ~due ~most picks =
  if count = 0 then []
  else
    let rec go acc = function
      | [] -> List.rev acc
      | k :: rest ->
          let id = k mod count in
          if List.mem id acc || (not (live id)) || not (due id) then go acc rest
          else go (id :: acc) rest
    in
    List.filteri (fun i _ -> i < most) (go [] picks)

let s_resolve s ?(due = true) ~most picks =
  resolve ~count:(Array.length s.seqs)
    ~live:(fun id -> not s.finished.(id))
    ~due:(fun id ->
      (not due)
      ||
      let v = E.numbers s.e s.seqs.(id) in
      v.length > v.fed)
    ~most picks

let r_resolve (r : R.t) ?(due = true) ~most picks =
  resolve ~count:(Array.length r.seqs)
    ~live:(fun id -> r.seqs.(id).live)
    ~due:(fun id ->
      (not due)
      ||
      let s = r.seqs.(id) in
      R.len s > s.fed)
    ~most picks

let of_refusal = function
  | Error E.No_row -> Error No_row
  | Error E.Too_long -> Error Too_long
  | Error (E.No_room q) -> Error (No_room (q :> int))
  | Ok (q : E.sequence) -> Ok (q :> int)

let s_admit s scope ids =
  let r = E.admit s.e ~scope ids in
  (match r with
  | Ok q ->
      s.seqs <- Array.append s.seqs [| q |];
      s.scopes <- Array.append s.scopes [| scope |];
      s.known <- Array.append s.known [| E.tokens s.e q |];
      s.finished <- Array.append s.finished [| false |]
  | Error _ -> ());
  of_refusal r

let seqs_of s ids = List.map (fun id -> s.seqs.(id)) ids

let s_call s (shape : E.shape) picks =
  match E.call s.e shape (seqs_of s (s_resolve s ~most:shape.batch picks)) with
  | Ok c -> Ok (step s c)
  | Error (E.No_room q) -> Error (q :> int)
  | Error _ -> failwith "call: a refusal other than No_room"

let s_plan s shapes picks =
  match
    E.plan s.e shapes (seqs_of s (s_resolve s ~due:false ~most:rows picks))
  with
  | Some c -> Ok (Some (step s c))
  | None -> Ok None
  | exception Invalid_argument _ -> Error ()

let r_call (r : R.t) (shape : E.shape) picks o =
  let ids = r_resolve r ~most:shape.batch picks in
  match o with
  | Error ex -> failf "call raised %s" (Printexc.to_string ex)
  | Ok o -> judge_call r shape (List.map (R.get r) ids) o

let r_plan r shapes picks o =
  let ids = r_resolve r ~due:false ~most:rows picks in
  match o with
  | Error ex -> failf "plan raised %s" (Printexc.to_string ex)
  | Ok o -> judge_plan r shapes ids o

(* A call abandoned before the device runs any of its runs. *)
let s_abandon s (shape : E.shape) picks =
  match E.call s.e shape (seqs_of s (s_resolve s ~most:shape.batch picks)) with
  | Ok c ->
      E.abandon s.e c;
      Ok (summary c)
  | Error (E.No_room q) -> Error (q :> int)
  | Error _ -> failwith "call: a refusal other than No_room"

let r_abandon r shape picks o =
  let snap = R.copy r in
  r_call r shape picks o;
  R.restore r snap

let s_abandon_plan s shapes picks =
  match
    E.plan s.e shapes (seqs_of s (s_resolve s ~due:false ~most:rows picks))
  with
  | Some c ->
      E.abandon s.e c;
      Ok (Some (summary c))
  | None -> Ok None
  | exception Invalid_argument _ -> Error ()

let r_abandon_plan r shapes picks o =
  let snap = R.copy r in
  r_plan r shapes picks o;
  match o with Ok (Ok (Some _)) -> R.restore r snap | _ -> ()

(* The guide's round: a sequence owing one token guesses the tokens after the
   last earlier occurrence of its last two; one call verifies them; the kept
   guesses are committed and the model's next token pushed. *)
let draft cells = { E.batch = 3; seq = draft_k + 1; cells }

let s_round s cells picks =
  let shape = draft cells in
  let ids =
    List.filter
      (fun id ->
        let v = E.numbers s.e s.seqs.(id) in
        v.length = v.committed)
      (s_resolve s ~most:shape.batch picks)
  in
  let qs = seqs_of s ids in
  List.iter
    (fun q ->
      let v = E.numbers s.e q in
      if v.length - v.fed = 1 then
        let g = lookup (E.tokens s.e q) in
        E.guess s.e q
          (Array.sub g 0 (min (Array.length g) (E.context s.e - v.length))))
    qs;
  let o =
    match E.call s.e shape qs with
    | Error (E.No_room q) ->
        List.iter (fun q -> E.commit s.e q (E.numbers s.e q).committed) qs;
        Error (q :> int)
    | Error _ -> failwith "round: a refusal other than No_room"
    | Ok c ->
        let sm = step s c in
        let t = shape.seq in
        List.iteri
          (fun b (l : E.lane) ->
            if l.choice then begin
              let q = l.sequence in
              let c0 = (E.numbers s.e q).committed and toks = E.tokens s.e q in
              let after p = sm.chosen.((b * t) + t - l.count + (p - l.first)) in
              let rec kept j =
                if
                  c0 + j < Array.length toks
                  && after (c0 - 1 + j) = toks.(c0 + j)
                then kept (j + 1)
                else j
              in
              let a = kept 0 in
              E.commit s.e q (c0 + a);
              if c0 + a < E.context s.e then
                E.push s.e q [| after (c0 - 1 + a) |]
            end)
          c.lanes;
        Ok sm
  in
  refresh s;
  (o, List.map (fun q -> E.tokens s.e q) qs)

let r_round (r : R.t) cells picks o =
  let shape = draft cells in
  let ids =
    List.filter
      (fun id ->
        let s = R.get r id in
        R.len s = s.committed)
      (r_resolve r ~most:shape.batch picks)
  in
  let ss = List.map (R.get r) ids in
  List.iter
    (fun (s : R.sq) ->
      if R.len s - s.fed = 1 then
        let g = lookup s.toks in
        R.guess r s.id (Array.sub g 0 (min (Array.length g) (r.ctx - R.len s))))
    ss;
  match o with
  | Error ex -> failf "round raised %s" (Printexc.to_string ex)
  | Ok (co, toks) ->
      let short = Hashtbl.mem r.events "a short commit over a Sequence store" in
      judge_call r shape ss co;
      (match co with
      | Error _ -> List.iter (fun (s : R.sq) -> R.commit r s.id s.committed) ss
      | Ok sm ->
          if short then
            R.event r "a round after a short commit over a Sequence store";
          (* The model's choice after position [p] hashes the sequence's first
             [p + 1] tokens. *)
          List.iter
            (fun (id, _, _, choice) ->
              if choice then begin
                let s = R.get r id in
                let c0 = s.committed in
                let after p = choose (R.key_of s (p + 1)) in
                let rec kept j =
                  if c0 + j < R.len s && after (c0 - 1 + j) = s.toks.(c0 + j)
                  then kept (j + 1)
                  else j
                in
                let a = kept 0 in
                R.commit r id (c0 + a);
                if c0 + a < r.ctx then R.push r id [| after (c0 - 1 + a) |]
              end)
            sm.lanes);
      equal
        (list (array int))
        ~msg:"tokens after the round"
        (List.map (fun (s : R.sq) -> s.toks) ss)
        toks

(* The guide's samples of one prompt: the first stops one token short and is fed
   until nothing is due, the others then join it, and one plan calls them
   all. *)
let samples_shapes =
  [
    { E.batch = 1; seq = 1; cells = 2 };
    { E.batch = 3; seq = 1; cells = 2 };
    { E.batch = 2; seq = 4; cells = 2 };
  ]

(* More plans than a prompt that fits the context needs. *)
let settle_most = context

let s_samples s scope prompt n =
  let plan ids =
    match E.plan s.e samples_shapes (seqs_of s ids) with
    | Some c -> Ok (Some (step s c))
    | None -> Ok None
    | exception Invalid_argument _ -> Error ()
  in
  let len = Array.length prompt in
  let first = s_admit s scope (Array.sub prompt 0 (len - 1)) in
  let result =
    match first with
    | Error _ -> ([ first ], [])
    | Ok id ->
        let rec settle k acc =
          match plan [ id ] with
          | Ok (Some _) as o when k < settle_most -> settle (k + 1) (o :: acc)
          | o -> List.rev (o :: acc)
        in
        let settled = settle 0 [] in
        E.push s.e s.seqs.(id) [| prompt.(len - 1) |];
        let others = List.init (n - 1) (fun _ -> s_admit s scope prompt) in
        let ids = id :: List.filter_map Result.to_option others in
        (first :: others, settled @ [ plan ids ])
  in
  refresh s;
  result

let r_samples (r : R.t) scope prompt n o =
  match o with
  | Error ex -> failf "samples raised %s" (Printexc.to_string ex)
  | Ok (admits, plans) -> (
      let len = Array.length prompt in
      let first = R.admit r scope (Array.sub prompt 0 (len - 1)) in
      equal (list admitted) ~msg:"the first admit" [ first ]
        (List.filteri (fun i _ -> i = 0) admits);
      match first with
      | Error _ -> equal int ~msg:"no plan" 0 (List.length plans)
      | Ok id ->
          let k = List.length plans in
          List.iteri
            (fun i o -> if i < k - 1 then judge_plan r samples_shapes [ id ] o)
            plans;
          R.push r id [| prompt.(len - 1) |];
          let mine = List.init (n - 1) (fun _ -> R.admit r scope prompt) in
          equal (list admitted) ~msg:"the others' admits" mine (List.tl admits);
          let ids = id :: List.filter_map Result.to_option mine in
          let final = List.nth plans (k - 1) in
          judge_plan r samples_shapes ids final;
          let together =
            match final with
            | Ok (Some sm) ->
                List.length
                  (List.filter
                     (fun (_, f, c, _) -> f = len - 1 && c = 1)
                     sm.lanes)
                >= 2
            | _ -> false
          in
          if together then
            R.event r "plan calling stopped-short samples together")

(* The stateful test *)

let labels =
  Array.to_list (Array.map (fun n -> "a join in a store of " ^ n) names)
  @ Array.to_list (Array.map (fun n -> "No_room from a store of " ^ n) names)
  @ [
      "a join of named slots";
      "a join of remembered slots";
      "a join of a join";
      "a held block named";
      "a remembered slot taken before a join";
      "copy-on-write of a shared Sequence slot";
      "copy-on-write of a joined Sequence slot";
      "copy-on-write of a Sequence slot a start needs";
      "a stop start made";
      "a kept start made";
      "a spaced start";
      "a start kept";
      "a join on a kept place";
      "a start made inside a lane";
      "a lane cut at a kept place";
      "a parting at a join";
      "a parting past a join";
      "an end gone on from";
      "an end two sequences stood at";
      "an idle start given up";
      "a commit keeping all guesses";
      "a commit dropping guesses";
      "a round after a short commit over a Sequence store";
      "a column freed by one call taken by the next beside its old row";
      "plan suspending";
      "plan declining a new sequence";
      "plan calling stopped-short samples together";
    ]

let pp_counts ppf (c : E.counts) =
  let a x = String.concat "," (Array.to_list (Array.map string_of_int x)) in
  Format.fprintf ppf
    "{ live %d; free [%s]; remembered [%s]; calls %d; tokens %d; joined %d; \
     refed %d; padding %d; suspensions %d }"
    c.live (a c.free) (a c.remembered) c.calls c.tokens c.joined c.refed
    c.padding c.suspensions

let counts_w = Testable.make ~pp:pp_counts ~equal:( = )

let pp_numbers ppf (n : E.numbers) =
  Format.fprintf ppf "{ row %d; length %d; committed %d; fed %d; served %d }"
    n.row n.length n.committed n.fed n.served

let numbers_w = Testable.make ~pp:pp_numbers ~equal:( = )

(* Law 13, each live sequence's numbers and tokens, and the cases seen. *)
let invariant (r : R.t) s =
  equal int ~msg:"context" r.ctx (E.context s.e);
  equal counts_w ~msg:"counts" (R.counts r) (E.counts s.e);
  Array.iteri
    (fun id (q : R.sq) ->
      if q.live then begin
        equal numbers_w ~msg:"numbers" (R.numbers r id)
          (E.numbers s.e s.seqs.(id));
        equal (array int) ~msg:"tokens" q.toks (E.tokens s.e s.seqs.(id))
      end)
    r.seqs;
  List.iter (fun l -> cover l (Hashtbl.mem r.events l)) labels

let eng = abstract "e" ~invariant

let seq_of =
  among int eng (fun (r : R.t) -> List.init (Array.length r.seqs) Fun.id)

let pp_ints ppf a =
  Format.fprintf ppf "[|%s|]"
    (String.concat ";" (Array.to_list (Array.map string_of_int a)))

let pp_list pp =
  Format.pp_print_list
    ~pp_sep:(fun ppf () -> Format.pp_print_string ppf "; ")
    pp

let scope_gen = Gen.of_list ~pp:Format.pp_print_string [ "a"; "b" ]

(* Prompts of few tokens over shared stems, so that sequences share prefixes. *)
let stems = [| [||]; [| 2; 2 |]; [| 0; 1; 2 |]; [| 0; 1; 2; 0; 1 |] |]

let toks_gen =
  Gen.with_pp pp_ints
    Gen.(
      let+ stem = int_range 0 3
      and+ tail = array ~size:(int_range 0 3) (int_range 0 2) in
      Array.append stems.(stem) tail)

let few_gen =
  Gen.with_pp pp_ints Gen.(array ~size:(int_range 1 3) (int_range 0 2))

let shape_gen =
  Gen.with_pp pp_shape
    Gen.(
      let+ batch = int_range 1 3
      and+ seq = of_list [ 1; 1; 2; 4 ]
      and+ cells = int_range 1 4 in
      { E.batch; seq; cells })

let shapes_gen =
  Gen.with_pp (pp_list pp_shape) Gen.(list ~size:(int_range 1 3) shape_gen)

let picks_gen =
  Gen.with_pp
    (pp_list Format.pp_print_int)
    Gen.(list ~size:(int_range 0 4) (int_range 0 11))

let cells_gen = Gen.with_pp Format.pp_print_int (Gen.int_range 1 4)
let offset_gen = Gen.with_pp Format.pp_print_int (Gen.int_range (-1) 4)
let samples_gen = Gen.with_pp Format.pp_print_int (Gen.int_range 2 3)

(* The caller's view of tokens follows every change. *)
let changing f s = Fun.protect ~finally:(fun () -> refresh s) (fun () -> f s)

let commands =
  let planned = result (option summary_w) unit in
  [
    command "make" (config_gen @-> makes eng) R.make s_make;
    command "admit"
      (eng ^-> scope_gen @-> toks_gen @-> returns admitted)
      R.admit s_admit;
    command "admit after"
      (eng ^-> seq_of ^-> few_gen @-> returns admitted)
      (fun r id extra ->
        let s = R.get r id in
        R.admit r s.scope (Array.append s.toks extra))
      (fun s id extra ->
        s_admit s s.scopes.(id) (Array.append s.known.(id) extra));
    command "push"
      (eng ^-> seq_of ^-> few_gen @-> returns unit)
      R.push
      (fun s id ids -> changing (fun s -> E.push s.e s.seqs.(id) ids) s);
    command "guess"
      (eng ^-> seq_of ^-> few_gen @-> returns unit)
      R.guess
      (fun s id ids -> changing (fun s -> E.guess s.e s.seqs.(id) ids) s);
    command "guess"
      (eng ^-> seq_of ^-> few_gen @-> returns unit)
      R.guess
      (fun s id ids -> changing (fun s -> E.guess s.e s.seqs.(id) ids) s);
    command "commit"
      (eng ^-> seq_of ^-> offset_gen @-> returns unit)
      (fun r id d -> R.commit r id ((R.live r id).committed + d))
      (fun s id d ->
        changing
          (fun s ->
            let q = s.seqs.(id) in
            E.commit s.e q ((E.numbers s.e q).committed + d))
          s);
    command "keep"
      (eng ^-> seq_of ^-> offset_gen @-> returns unit)
      (fun r id d -> R.keep r id ((R.live r id).fed + d))
      (fun s id d ->
        let q = s.seqs.(id) in
        E.keep s.e q ((E.numbers s.e q).fed + d));
    command "suspend"
      (eng ^-> seq_of ^-> returns unit)
      R.suspend
      (fun s id -> E.suspend s.e s.seqs.(id));
    command "finish"
      (eng ^-> seq_of ^-> returns unit)
      R.finish
      (fun s id ->
        E.finish s.e s.seqs.(id);
        s.finished.(id) <- true);
    command "reset"
      (eng ^-> returns unit)
      R.reset
      (fun s ->
        changing
          (fun s ->
            E.reset s.e;
            s.dev <- fresh_dev s.e s.slots)
          s);
    command "call"
      (eng ^-> shape_gen @-> picks_gen @-> judges called)
      r_call s_call;
    command "call of nothing"
      (eng ^-> shape_gen @-> judges called)
      (fun r shape o -> r_call r shape [] o)
      (fun s shape -> s_call s shape []);
    command "plan"
      (eng ^-> shapes_gen @-> picks_gen @-> judges planned)
      r_plan s_plan;
    command "abandon a call"
      (eng ^-> shape_gen @-> picks_gen @-> judges called)
      r_abandon s_abandon;
    command "abandon a plan"
      (eng ^-> shapes_gen @-> picks_gen @-> judges planned)
      r_abandon_plan s_abandon_plan;
    command "round"
      (eng ^-> cells_gen @-> picks_gen
      @-> judges (pair called (list (array int))))
      r_round s_round;
    command "round"
      (eng ^-> cells_gen @-> picks_gen
      @-> judges (pair called (list (array int))))
      r_round s_round;
    command "samples"
      ~pre:(fun (r : R.t) _ prompt _ ->
        Array.length prompt >= 2 && Array.length prompt <= r.ctx)
      (eng ^-> scope_gen @-> toks_gen @-> samples_gen
      @-> judges (pair (list admitted) (list planned)))
      r_samples s_samples;
    command "numbers"
      (eng ^-> seq_of ^-> returns numbers_w)
      R.numbers
      (fun s id -> E.numbers s.e s.seqs.(id));
  ]

(* Law 12 *)

let one_store n =
  E.make ~rows:2 ~width:n
    [ (E.Positions { reach = None; every = 1; context = n; bytes = 1 }, n) ]

let feed_all e q =
  let n = (E.numbers e q).length in
  match E.call e { E.batch = 1; seq = n; cells = n } [ q ] with
  | Ok c -> c
  | Error _ -> fail "a call refused"

let law12_gen =
  Gen.with_pp
    (fun ppf (toks, k) -> Format.fprintf ppf "(%a, %d)" pp_ints toks k)
    Gen.(
      let* n = int_range 1 12 in
      let+ toks = array ~size:(constant n) (int_range 0 9)
      and+ k = int_range 1 n in
      (toks, k))

(* With every slot written once, a sequence of [n] fed tokens finishes; a call
   writing [k] slots in another scope takes those of positions [n - 1] down to
   [n - k], and the first's tokens then join at [n - k]. *)
let law12 (toks, k) =
  let n = Array.length toks in
  let e = one_store n in
  let first = Result.get_ok (E.admit e ~scope:"a" toks) in
  let held = ints (List.hd (feed_all e first).writes) in
  E.finish e first;
  let other = Result.get_ok (E.admit e ~scope:"b" (Array.make k 0)) in
  let taken = ints (List.hd (feed_all e other).writes) in
  equal (array int) ~msg:"the slots taken"
    (Array.init k (fun j -> held.(n - 1 - j)))
    taken;
  E.finish e other;
  let again = Result.get_ok (E.admit e ~scope:"a" toks) in
  let c = feed_all e again in
  equal int ~msg:"the join" (n - k) (List.hd c.lanes).first

let held_gen =
  Gen.with_pp
    (fun ppf (toks, c, live) ->
      Format.fprintf ppf "(%a, %d, %b)" pp_ints toks c live)
    Gen.(
      let* n = int_range 2 12 in
      let+ toks = array ~size:(constant n) (int_range 0 9)
      and+ c = int_range 1 (n - 1)
      and+ live = bool in
      (toks, c, live))

(* A token whose block a slot holds names that slot and writes nothing. A
   sequence that parts from a fed one after [c] tokens finds no [Sequence] state
   to join at and feeds from [0]: its row names the first's slots for those [c]
   tokens, whether the first is live or finished, and it writes past them
   alone. *)
let law_held (toks, c, live) =
  let n = Array.length toks in
  let store =
    E.Positions { reach = None; every = 1; context = n + 1; bytes = 1 }
  in
  let e =
    E.make ~rows:2 ~width:(n + 1)
      [ (store, 2 * (n + 1)); (E.Sequence { bytes = 1 }, 4) ]
  in
  let books = ref (E.books e Nx.Host.on) in
  let run (c : E.call) =
    List.iter (fun (k, p) -> books := E.apply !books (num k) p) c.fixes;
    books := E.apply !books (num c.number) c.edits;
    c
  in
  (* Each position's write of the full store, over the calls that feed [q]. *)
  let feed q =
    let n = (E.numbers e q).length in
    let at = Array.make n (-1) in
    while (E.numbers e q).fed < n do
      let c = run (feed_all e q) in
      let l = List.hd c.lanes and w = ints (List.hd c.writes) in
      for j = 0 to l.count - 1 do
        at.(l.first + j) <- w.(n - l.count + j)
      done
    done;
    at
  in
  let first = Result.get_ok (E.admit e ~scope:"" toks) in
  let held = feed first in
  if not live then E.finish e first;
  let toks' = Array.append (Array.sub toks 0 c) [| 10 |] in
  let other = Result.get_ok (E.admit e ~scope:"" toks') in
  let writes = feed other in
  let row = (table (List.hd (fst !books))).((E.numbers e other).row) in
  equal (array int) ~msg:"the cells of the shared tokens" (Array.sub held 0 c)
    (Array.sub row 0 c);
  equal (array int) ~msg:"the writes of the shared tokens" (Array.make c (-1))
    (Array.sub writes 0 c);
  at_least int ~msg:"the write of the token past them" ~than:0 writes.(c)

(* Feeds [q] until nothing is due; the first lane's first position. *)
let join_of e q =
  let first = (List.hd (feed_all e q).lanes).first in
  while (E.numbers e q).fed < (E.numbers e q).length do
    ignore (feed_all e q)
  done;
  first

type kept = {
  k_toks : int array;
  full_bytes : int;
  state_bytes : int;
  window : (int * int) option; (* Its reach and bytes. *)
  mark : int option;
  k_live : bool;
  part_at : int;
}

let pp_kept ppf k =
  Format.fprintf ppf
    "%a, full %d B, state %d B, window %a, mark %a, live %b, parting at %d"
    pp_ints k.k_toks k.full_bytes k.state_bytes
    (Format.pp_print_option (fun ppf (r, b) ->
         Format.fprintf ppf "reach %d of %d B" r b))
    k.window
    (Format.pp_print_option Format.pp_print_int)
    k.mark k.k_live k.part_at

let kept_gen =
  Gen.with_pp pp_kept
    Gen.(
      let* n = int_range 1 40 in
      let+ k_toks = array ~size:(constant n) (int_range 0 9)
      and+ full_bytes = int_range 1 3
      and+ state_bytes = int_range 1 6
      and+ window = option (pair (int_range 2 4) (int_range 1 2))
      and+ mark = option (int_range 1 n)
      and+ k_live = bool
      and+ part_at = int_range 0 n in
      { k_toks; full_bytes; state_bytes; window; mark; k_live; part_at })

(* A sequence keeps starts where it stops, where {!keep} asks, and every [n]
   positions below its admitted length, [n] 4 times its state's and window's
   bytes over a position's full bytes. A later sequence parting from it joins at
   the latest of them below the parting. *)
let law_kept k =
  let n = Array.length k.k_toks and width = Array.length k.k_toks + 2 in
  let full =
    E.Positions
      { reach = None; every = 1; context = width; bytes = k.full_bytes }
  in
  let window, own =
    match k.window with
    | None -> ([], k.state_bytes)
    | Some (r, b) ->
        ( [
            ( E.Positions
                { reach = Some r; every = 1; context = width; bytes = b },
              4 * width );
          ],
          k.state_bytes + ((r - 1) * b) )
  in
  let spacing = 4 * ((own + k.full_bytes - 1) / k.full_bytes) in
  let e =
    E.make ~rows:2 ~width
      ([ (full, 4 * width); (E.Sequence { bytes = k.state_bytes }, 16) ]
      @ window)
  in
  let first = Result.get_ok (E.admit e ~scope:"" k.k_toks) in
  Option.iter (E.keep e first) k.mark;
  ignore (join_of e first);
  if not k.k_live then E.finish e first;
  let j = k.part_at in
  let kept q = (q mod spacing = 0 && q < n) || q = n || Some q = k.mark in
  let rec latest q = if q = 0 || kept q then q else latest (q - 1) in
  let other =
    Result.get_ok
      (E.admit e ~scope:"" (Array.append (Array.sub k.k_toks 0 j) [| 10 |]))
  in
  cover "a spaced start" (spacing <= j && j < n);
  cover "a marked start" (Option.is_some k.mark);
  cover "a stop" (j = n);
  equal int ~msg:"the join" (latest j) (join_of e other)

let parting_gen =
  Gen.with_pp
    (fun ppf (p, live) -> Format.fprintf ppf "(%a, %b)" pp_ints p live)
    Gen.(
      let* n = int_range 1 12 in
      let+ p = array ~size:(constant n) (int_range 0 9) and+ live = bool in
      (p, live))

(* Three sequences share a prefix [p] and part after it. The second parts from
   the first: its lane ends at [p]'s end, where it keeps a start, and the third
   joins there. *)
let law_parting (p, live) =
  let n = Array.length p and width = Array.length p + 2 in
  let full =
    E.Positions { reach = None; every = 1; context = width; bytes = 1 }
  in
  (* State past [4 * width] bytes spaces starts beyond the context. *)
  let e =
    E.make ~rows:3 ~width
      [ (full, 4 * width); (E.Sequence { bytes = 4 * width }, 16) ]
  in
  let admit last =
    Result.get_ok (E.admit e ~scope:"" (Array.append p [| last |]))
  in
  let first = admit 10 in
  ignore (join_of e first);
  if not live then E.finish e first;
  let second = admit 11 in
  let lane = List.hd (feed_all e second).lanes in
  equal (pair int int) ~msg:"the second's first lane" (0, n)
    (lane.first, lane.count);
  ignore (join_of e second);
  if not live then E.finish e second;
  equal int ~msg:"the third's join" n (join_of e (admit 12))

let took_gen =
  Gen.with_pp
    (fun ppf (a, b, f, k, touch) ->
      Format.fprintf ppf "(%d, %d, %d, %d, %b)" a b f k touch)
    Gen.(
      let* a = int_range 1 6 in
      let* b = int_range 1 6 in
      let+ f = int_range 0 4 and+ k = int_range 1 (min a b) and+ touch = bool in
      (a, b, f, k, touch))

(* Two finished sequences [a] and [b] keep starts, [a]'s idle longer unless a
   later sequence goes on from it. A call in a third scope that needs [k] slots
   past the free ones gives up the idle start unused longest: it takes the slots
   never written, then that start's from its latest position down. *)
let law_took (a, b, f, k, touch) =
  let slots = a + b + 1 + f in
  let e =
    E.make ~rows:2 ~width:slots
      [
        ( E.Positions { reach = None; every = 1; context = slots; bytes = 1 },
          slots );
      ]
  in
  let feed scope toks =
    let q = Result.get_ok (E.admit e ~scope toks) in
    let w = ints (List.hd (feed_all e q).writes) in
    E.finish e q;
    w
  in
  let wa = feed "a" (Array.make a 1) in
  let wb = feed "b" (Array.make b 2) in
  if touch then ignore (feed "a" (Array.make (a + 1) 1));
  let fresh = if touch then f else f + 1 in
  let taken = feed "c" (Array.make (fresh + k) 3) in
  let gone = if touch then wb else wa in
  let lost = Array.length gone in
  equal (array int) ~msg:"the slots taken"
    (Array.append
       (Array.init fresh (fun i -> slots - fresh + i))
       (Array.init k (fun i -> gone.(lost - 1 - i))))
    taken

let copies_gen =
  Gen.with_pp
    (fun ppf (b, p, f) -> Format.fprintf ppf "(%d, %d, %d)" b p f)
    Gen.(
      let+ b = int_range 2 4 and+ p = int_range 2 8 and+ f = int_range 0 4 in
      (b, p, f))

(* [b] sequences share a prompt of [p] tokens and differ after it; one call
   writes [b] copies of the prompt. Once they finish, a start keeps one slot per
   entry, so a call in another scope that takes the [f] slots never written and
   the [(b - 1) * p] other copies gives up no start: the [b] sequences, back,
   join where they stopped. *)
let law_copies (b, p, f) =
  let other = f + ((b - 1) * p) in
  let slots = (b * (p + 1)) + f and width = max (p + 2) other in
  let e =
    E.make ~rows:b ~width
      [
        ( E.Positions { reach = None; every = 1; context = width; bytes = 1 },
          slots );
      ]
  in
  let prompt = Array.init p (fun i -> i + 1) in
  let admit scope toks = Result.get_ok (E.admit e ~scope toks) in
  let burst rest =
    let qs = List.init b (fun i -> admit "" (Array.append prompt (rest i))) in
    let n = p + Array.length (rest 0) in
    match E.call e { E.batch = b; seq = n; cells = slots } qs with
    | Ok c -> (qs, c)
    | Error _ -> fail "a call refused"
  in
  let qs, _ = burst (fun i -> [| 100 + i |]) in
  List.iter (E.finish e) qs;
  let q = admit "other" (Array.make other 7) in
  ignore (feed_all e q);
  E.finish e q;
  let _, back = burst (fun i -> [| 100 + i; 7 |]) in
  equal (list int) ~msg:"the joins"
    (List.init b (fun _ -> p + 1))
    (List.map (fun (l : E.lane) -> l.first) back.lanes)

let kept_mark = Exn.invalid_arg ~sub:"Kaun_engine.keep"

(* [keep] at a place below 1, below the fed tokens or past the committed
   ones. *)
let keep_rows =
  let fed () =
    let e = one_store 8 in
    let q = Result.get_ok (E.admit e ~scope:"" [| 1; 2; 3 |]) in
    ignore (feed_all e q);
    (e, q)
  in
  [
    ( "keep at 0",
      fun () ->
        let e = one_store 8 in
        E.keep e (Result.get_ok (E.admit e ~scope:"" [| 1 |])) 0 );
    ( "keep below fed",
      fun () ->
        let e, q = fed () in
        E.keep e q 2 );
    ( "keep past committed",
      fun () ->
        let e, q = fed () in
        E.guess e q [| 4 |];
        E.keep e q 4 );
  ]

let applied = Exn.invalid_arg ~sub:"Kaun_engine.apply"

(* sizes' floors *)

(* A finished sequence left its state at the end of the prompt. The second
   sequence writes that state again. The third joins one token earlier and needs
   the spare slot for its own write. *)
let repeated_state () =
  let e = E.make ~rows:2 ~width:2 [ (E.Sequence { bytes = 1 }, 3) ] in
  let admit () = Result.get_ok (E.admit e ~scope:"" [| 0; 0 |]) in
  let a = admit () in
  ignore (feed_all e a);
  E.finish e a;
  ignore (join_of e (admit ()));
  equal int ~msg:"the third sequence joins after one token" 1
    (join_of e (admit ()))

(* Both lanes write the same window. Once the first row finishes, the second
   still holds it. The two other rows can advance together at the floor of three
   live positions and two writes. *)
let repeated_window () =
  let window =
    E.Positions { reach = Some 2; every = 1; context = 2; bytes = 1 }
  in
  let e = E.make ~rows:3 ~width:2 [ (window, 5) ] in
  let admit ids = Result.get_ok (E.admit e ~scope:"" ids) in
  let call qs =
    match E.call e { E.batch = 2; seq = 1; cells = 2 } qs with
    | Ok c -> List.map (fun (l : E.lane) -> l.first) c.lanes
    | Error _ -> fail "a call refused at the window's floor"
  in
  let a = admit [| 1 |] in
  let b = admit [| 1 |] in
  E.keep e a 1;
  ignore (call [ a; b ]);
  E.finish e a;
  let qs = [ admit [| 2; 4 |]; admit [| 3; 5 |] ] in
  ignore (call qs);
  equal (list int) [ 1; 1 ] (call qs)

let wide = E.Positions { reach = None; every = 1; context; bytes = 1 }

type op = Admit of int array | Push of int | Finish of int | Call of int * int

let pp_op ppf = function
  | Admit ids -> Format.fprintf ppf "admit %a" pp_ints ids
  | Push i -> Format.fprintf ppf "push %d" i
  | Finish i -> Format.fprintf ppf "finish %d" i
  | Call (k, o) -> Format.fprintf ppf "call %d from %d" k o

type floors = {
  f_rows : int;
  f_shapes : E.shape list;
  reach : int;
  every : int;
  ops : op list;
}

let pp_floors ppf f =
  Format.fprintf ppf "rows %d, shapes [%a], reach %d in blocks of %d, [%a]"
    f.f_rows (pp_list pp_shape) f.f_shapes f.reach f.every (pp_list pp_op) f.ops

let floors_gen =
  Gen.with_pp pp_floors
    Gen.(
      let op =
        frequency
          [
            ( 2,
              map
                (fun ids -> Admit ids)
                (array ~size:(int_range 1 6) (int_range 0 2)) );
            (2, map (fun i -> Push i) (int_range 0 7));
            (1, map (fun i -> Finish i) (int_range 0 7));
            ( 4,
              map
                (fun (k, o) -> Call (k, o))
                (pair (int_range 0 1) (int_range 0 7)) );
          ]
      in
      let+ f_rows = int_range 1 3
      and+ f_shapes =
        list ~size:(int_range 1 2)
          (let+ batch = int_range 1 3 and+ seq = int_range 1 5 in
           { E.batch; seq; cells = 4 })
      and+ reach = int_range 1 6
      and+ every = int_range 1 4
      and+ ops = list ~size:(int_range 10 40) op in
      { f_rows; f_shapes; reach; every; ops })

(* At their floors the [Sequence] store and a store with a reach never refuse a
   call of [shapes] whose sequences hold no guesses; a store without a reach has
   room for everything. *)
let law_floors f =
  let state = E.Sequence { bytes = 1 } in
  let window =
    E.Positions { reach = Some f.reach; every = f.every; context; bytes = 1 }
  in
  let sizes memory =
    E.sizes ~memory ~rows:f.f_rows ~shapes:f.f_shapes [ state; window ]
  in
  (* The least memory that holds the floors gives each its floor. *)
  let rec least lo hi =
    if lo >= hi then lo
    else
      let mid = (lo + hi) / 2 in
      match sizes mid with
      | _ -> least lo mid
      | exception Invalid_argument _ -> least (mid + 1) hi
  in
  let counts = sizes (least 0 100_000) in
  let e = E.make ~rows:f.f_rows ~width:context ((wide, 1000) :: counts) in
  let seqs = ref [||] and several = ref false and full_store = ref false in
  let live i = i < Array.length !seqs && (E.numbers e !seqs.(i)).row >= 0 in
  let alive i =
    match live i with b -> b | exception Invalid_argument _ -> false
  in
  let due q =
    let v = E.numbers e q in
    v.length > v.fed
  in
  List.iter
    (function
      | Admit ids -> (
          match E.admit e ~scope:"" ids with
          | Ok q -> seqs := Array.append !seqs [| q |]
          | Error _ -> ())
      | Push i ->
          if alive i then
            let q = !seqs.(i) in
            let v = E.numbers e q in
            if (not (due q)) && v.length < E.context e then
              E.push e q [| i mod 3 |]
      | Finish i -> if alive i then E.finish e !seqs.(i)
      | Call (k, o) -> (
          let shape = List.nth f.f_shapes (k mod List.length f.f_shapes) in
          let n = Array.length !seqs in
          let qs =
            List.filter_map
              (fun j ->
                let i = (o + j) mod max 1 n in
                if alive i && due !seqs.(i) then Some !seqs.(i) else None)
              (List.init n Fun.id)
          in
          let qs = List.filteri (fun j _ -> j < shape.batch) qs in
          if List.length qs > 1 then several := true;
          let before = (E.counts e).free in
          match E.call e shape qs with
          | Ok c ->
              (* Distinct slots the call writes in store [i]. *)
              let taken i =
                let w = Nx.to_array (List.nth c.writes i) in
                List.length
                  (List.sort_uniq compare
                     (List.filter (fun x -> x >= 0L) (Array.to_list w)))
              in
              if taken 1 = before.(1) || taken 2 = before.(2) then
                full_store := true
          | Error (E.No_room q) -> failf "No_room %d at the floors" (q :> int)
          | Error _ -> fail "a refusal other than No_room"))
    f.ops;
  cover "a call of several lanes" !several;
  cover "a call whose writes take every free slot of a store" !full_store

let sized = Exn.invalid_arg ~sub:"Kaun_engine.sizes"
let made = Exn.invalid_arg ~sub:"Kaun_engine.make"
let one_shape = [ { E.batch = 1; seq = 1; cells = 1 } ]
let seq_store = E.Sequence { bytes = 1 }

let refusals =
  [
    ( "sizes of no shape",
      sized,
      fun () -> E.sizes ~memory:100 ~rows:1 ~shapes:[] [ wide ] );
    ( "sizes of no row",
      sized,
      fun () -> E.sizes ~memory:100 ~rows:0 ~shapes:one_shape [ wide ] );
    ( "sizes of a shape of no lane",
      sized,
      fun () ->
        E.sizes ~memory:100 ~rows:1
          ~shapes:[ { E.batch = 0; seq = 1; cells = 1 } ]
          [ wide ] );
    ( "sizes of a store of every 0",
      sized,
      fun () ->
        E.sizes ~memory:100 ~rows:1 ~shapes:one_shape
          [ E.Positions { reach = None; every = 0; context = 8; bytes = 1 } ] );
    ( "sizes below the floors",
      sized,
      fun () -> E.sizes ~memory:2 ~rows:2 ~shapes:one_shape [ seq_store ] );
  ]

let make_refusals =
  [
    ("make of no row", made, fun () -> E.make ~rows:0 ~width:4 [ (wide, 4) ]);
    ("make of no width", made, fun () -> E.make ~rows:1 ~width:0 [ (wide, 4) ]);
    ( "make of a negative count",
      made,
      fun () -> E.make ~rows:1 ~width:4 [ (wide, -1) ] );
    ( "make of a store twice",
      made,
      fun () -> E.make ~rows:1 ~width:4 [ (wide, 4); (wide, 4) ] );
    ( "make of a Sequence store below rows + 1",
      made,
      fun () -> E.make ~rows:2 ~width:4 [ (seq_store, 2) ] );
    ( "make of a store of context 0",
      made,
      fun () ->
        E.make ~rows:1 ~width:4
          [
            (E.Positions { reach = None; every = 1; context = 0; bytes = 1 }, 4);
          ] );
  ]

(* Cases *)

let full = E.Positions { reach = None; every = 1; context = 64; bytes = 1 }
let sliding = E.Positions { reach = Some 4; every = 1; context = 64; bytes = 1 }

(* Two scopes over equal tokens never join; one scope joins below its last
   token. *)
let scopes = [ ("a", 3); ("b", 0) ]

let test_scope (scope, first) =
  let e = E.make ~rows:2 ~width:16 [ (full, 16) ] in
  let a = Result.get_ok (E.admit e ~scope:"a" [| 1; 2; 3 |]) in
  ignore (feed_all e a);
  let b = Result.get_ok (E.admit e ~scope [| 1; 2; 3; 4 |]) in
  equal int ~msg:"the first position fed" first
    (List.hd (feed_all e b).lanes).first

let gib = 1 lsl 30

(* gpt-oss-20b at 16 GiB: two stores of 24,576 B a slot, 699,050 slots. The
   sliding store's floor is 64 rows of 127 positions and the 2,048 a chunk of 4
   x 512 closes, 10,176; past it each store holds 344,437. *)
let gpt_oss_shapes =
  { E.batch = 4; seq = 512; cells = 256 }
  :: { E.batch = 8; seq = 4; cells = 256 }
  :: List.map
       (fun batch -> { E.batch; seq = 1; cells = 256 })
       [ 1; 2; 4; 8; 16; 32; 64 ]

let gpt_full =
  E.Positions { reach = None; every = 1; context = 131072; bytes = 24576 }

let gpt_sliding =
  E.Positions { reach = Some 128; every = 1; context = 131072; bytes = 24576 }

(* A model of a full store beside a recurrent state of 64.4 MB a slot, as
   Qwen4's: the state's floor is 64 rows and a batch of 64, 128 slots; the full
   store takes the rest, (16 GiB - 128 x 64,400,000) / 8,192. *)
let hybrid_shapes = [ { E.batch = 64; seq = 1; cells = 256 } ]

let hybrid_full =
  E.Positions { reach = None; every = 1; context = 262144; bytes = 8192 }

let hybrid_state = E.Sequence { bytes = 64_400_000 }

let sizes_rows =
  [
    ( "gpt-oss-20b",
      gpt_oss_shapes,
      [ gpt_full; gpt_sliding ],
      [ 344_437; 354_613 ] );
    ( "a full store beside a recurrent state",
      hybrid_shapes,
      [ hybrid_full; hybrid_state ],
      [ ((16 * gib) - (128 * 64_400_000)) / 8192; 128 ] );
  ]

let test_sizes (_, shapes, stores, expected) =
  let got = E.sizes ~memory:(16 * gib) ~rows:64 ~shapes stores in
  equal (list int) ~msg:"slots" expected (List.map snd got)

(* The least of [width], each store's context and each reach-less store's slots
   by [every]. *)
let context_rows =
  [
    ("width", 10, [ (full, 64) ], 10);
    ("a store's context", 100, [ (sliding, 4) ], 64);
    ( "slots by every",
      100,
      [ (E.Positions { reach = None; every = 4; context = 64; bytes = 1 }, 3) ],
      12 );
    ("a Sequence store", 7, [ (E.Sequence { bytes = 1 }, 3) ], 7);
  ]

let test_context (_, width, stores, expected) =
  equal int expected (E.context (E.make ~rows:2 ~width stores))

(* Each table is [rows; ceil (min width context / every)], one column for the
   [Sequence] store, and the last run is [0]. *)
let test_books () =
  let stores =
    [
      (full, 8);
      (E.Positions { reach = None; every = 4; context = 10; bytes = 1 }, 3);
      (E.Sequence { bytes = 1 }, 4);
    ]
  in
  let tables, last = E.books (E.make ~rows:3 ~width:20 stores) Nx.Host.on in
  equal
    (list (array int))
    ~msg:"shapes"
    [ [| 3; 20 |]; [| 3; 3 |]; [| 3; 1 |] ]
    (List.map Nx.shape tables);
  equal
    (list (array int))
    ~msg:"cells"
    [ Array.make 60 (-1); Array.make 9 (-1); Array.make 3 (-1) ]
    (List.map ints tables);
  equal int ~msg:"last" 0 (Nx.item [] last |> Int64.to_int)

(* apply *)

(* Tables of 3 rows of 5 columns and edits of 4 cells, so one program serves
   every case. *)
let a_rows = 3
let a_width = 5
let a_cells = 4

let pp_apply ppf (table, edit, n, last) =
  Format.fprintf ppf "%a, %a, %d after %d" pp_ints table pp_ints edit n last

(* An edit's cells: rows from [-1] to past the table, columns likewise, each
   cell once. *)
let apply_gen =
  Gen.with_pp pp_apply
    Gen.(
      let+ table = array ~size:(constant (a_rows * a_width)) (int_range (-1) 9)
      and+ cells =
        list ~size:(constant a_cells)
          (triple (int_range (-1) a_rows) (int_range (-1) a_width)
             (int_range (-1) 9))
      and+ last = int_range 0 3
      and+ off = of_list [ 1; 1; 1; 0; 2 ] in
      let seen = Hashtbl.create 4 in
      let cells =
        List.map
          (fun (r, c, v) ->
            if Hashtbl.mem seen (r, c) then (-1, c, v)
            else begin
              if r >= 0 then Hashtbl.replace seen (r, c) ();
              (r, c, v)
            end)
          cells
      in
      let col f = List.map f cells in
      let edit =
        Array.of_list
          (col (fun (r, _, _) -> r)
          @ col (fun (_, c, _) -> c)
          @ col (fun (_, _, v) -> v))
      in
      (table, edit, last + off, last))

let books_s = Nx.Ptree.(pair (list tensor) tensor)

let compiled_apply =
  lazy
    (Rune.jit
       Nx.Ptree.(books_s @-> tensor @-> list tensor @-> returns books_s)
       E.apply)

(* [apply] sets each cell of a row and column inside the table, and checks the
   number follows the last: eagerly and compiled. *)
let law_apply (table, edit, n, last) =
  let expected = Array.copy table in
  for c = 0 to a_cells - 1 do
    let r = edit.(c) and col = edit.(a_cells + c) in
    if r >= 0 && r < a_rows && col >= 0 && col < a_width then
      expected.((r * a_width) + col) <- edit.((2 * a_cells) + c)
  done;
  cover "a cell outside the table"
    (Array.exists (fun r -> r >= a_rows) (Array.sub edit 0 a_cells));
  cover "a number out of order" (n <> last + 1);
  let tensor shape a = Nx.create Nx.int64 shape (Array.map Int64.of_int a) in
  let books = ([ tensor [| a_rows; a_width |] table ], num last) in
  let edits = [ tensor [| 3; a_cells |] edit ] in
  let check how apply =
    let run () =
      let tables, number = apply books (num n) edits in
      Nx.wait_checks ();
      (ints (List.hd tables), Int64.to_int (Nx.item [] number))
    in
    if n = last + 1 then
      equal (pair (array int) int) ~msg:how (expected, n) (run ())
    else raises_match ~msg:how applied (fun () -> run ())
  in
  check "eager" E.apply;
  Compiled.here ();
  check "compiled" (Lazy.force compiled_apply)

(* Raises through the simulation *)

(* An engine whose next call carries fixes: a fed sequence finishes, so its
   cells clear, more of them than a call of one cell sets. *)
let with_fixes () =
  let e = E.make ~rows:2 ~width:8 [ (full, 8) ] in
  let books = ref (E.books e Nx.Host.on) in
  let a = Result.get_ok (E.admit e ~scope:"" [| 1; 2; 3 |]) in
  let c = feed_all e a in
  books := E.apply !books (num c.number) c.edits;
  E.finish e a;
  let b = Result.get_ok (E.admit e ~scope:"" [| 4 |]) in
  match E.call e { E.batch = 1; seq = 1; cells = 1 } [ b ] with
  | Ok c ->
      equal int ~msg:"fixes" 2 (List.length c.fixes);
      (e, books, c)
  | Error _ -> fail "a call refused"

let apply_fixes books (c : E.call) =
  List.iter (fun (n, p) -> books := E.apply !books (num n) p) c.fixes

let raises_rows =
  [
    ( "a fix skipped",
      fun () ->
        let _, books, c = with_fixes () in
        let n, p = List.hd c.fixes in
        books := E.apply !books (num n) p;
        ignore (E.apply !books (num c.number) c.edits) );
    ( "a step run twice",
      fun () ->
        let _, books, c = with_fixes () in
        apply_fixes books c;
        books := E.apply !books (num c.number) c.edits;
        ignore (E.apply !books (num c.number) c.edits) );
    ( "a fresh state without reset",
      fun () ->
        let e, _, c = with_fixes () in
        let books = ref (E.books e Nx.Host.on) in
        apply_fixes books c );
    ( "a state kept past a raise",
      fun () ->
        (* The fixes raised on the device and the caller calls again. *)
        let e, books, _ = with_fixes () in
        let b = Result.get_ok (E.admit e ~scope:"" [| 5 |]) in
        match E.call e { E.batch = 1; seq = 1; cells = 8 } [ b ] with
        | Ok c -> ignore (E.apply !books (num c.number) c.edits)
        | Error _ -> fail "a call refused" );
    ( "abandon of a call whose fix ran",
      fun () ->
        let e, books, c = with_fixes () in
        let n, p = List.hd c.fixes in
        books := E.apply !books (num n) p;
        E.abandon e c;
        let b = Result.get_ok (E.admit e ~scope:"" [| 6 |]) in
        match E.call e { E.batch = 1; seq = 1; cells = 8 } [ b ] with
        | Ok c -> ignore (E.apply !books (num c.number) c.edits)
        | Error _ -> fail "a call refused" );
  ]

(* The books a caller keeps after [abandon], unchanged, take the next call. *)
let test_abandon () =
  let e, books, c = with_fixes () in
  E.abandon e c;
  let b = Result.get_ok (E.admit e ~scope:"" [| 6 |]) in
  match E.call e { E.batch = 1; seq = 1; cells = 8 } [ b ] with
  | Ok c' ->
      equal int ~msg:"the number" (fst (List.hd c.fixes)) c'.number;
      ignore (E.apply !books (num c'.number) c'.edits)
  | Error _ -> fail "a call refused"

(* A later lane's join names remembered slots the lead needs; the lead fits an
   engine holding nothing else, so plan calls it. *)
let test_lead_fits () =
  let store = E.Positions { reach = None; every = 1; context = 5; bytes = 1 } in
  let e = E.make ~rows:2 ~width:5 [ (store, 5) ] in
  let shape = { E.batch = 2; seq = 4; cells = 8 } in
  let x = Result.get_ok (E.admit e ~scope:"" [| 1; 2; 3 |]) in
  (match E.call e shape [ x ] with
  | Ok _ -> ()
  | Error _ -> fail "the first call refused");
  E.finish e x;
  let l = Result.get_ok (E.admit e ~scope:"" [| 9; 9; 9 |]) in
  let b = Result.get_ok (E.admit e ~scope:"" [| 1; 2; 3; 5; 6 |]) in
  match E.plan e [ shape ] [ l; b ] with
  | Some c ->
      equal int ~msg:"the first lane's row" (E.numbers e l).row
        (Int64.to_int (Nx.item [ 0 ] c.row))
  | None -> fail "no call"

(* The first sequence due is new and declined, as feeding it would leave no free
   slot for [p], which has fed; [b], after it, writes no slot and takes the
   lane. *)
let test_refill () =
  let store = E.Positions { reach = None; every = 4; context = 8; bytes = 1 } in
  let e = E.make ~rows:3 ~width:8 [ (store, 3) ] in
  let shape = { E.batch = 1; seq = 4; cells = 8 } in
  let feed q =
    match E.call e shape [ q ] with
    | Ok _ -> ()
    | Error _ -> fail "a call refused"
  in
  let p = Result.get_ok (E.admit e ~scope:"" [| 1; 2; 3; 4 |]) in
  feed p;
  let b = Result.get_ok (E.admit e ~scope:"" [| 5; 6; 7; 8; 9; 10 |]) in
  feed b;
  let f = Result.get_ok (E.admit e ~scope:"" [| 11; 12; 13; 14 |]) in
  match E.plan e [ shape ] [ p; f; b ] with
  | Some c ->
      equal int ~msg:"the lane's row" (E.numbers e b).row
        (Int64.to_int (Nx.item [ 0 ] c.row))
  | None -> fail "no call"

(* As above, with [c] due after [b]: once [b] is left out, [c] takes its
   lane. *)
let test_refill_left_out () =
  let store = E.Positions { reach = None; every = 1; context = 5; bytes = 1 } in
  let e = E.make ~rows:3 ~width:5 [ (store, 5) ] in
  let shape = { E.batch = 2; seq = 4; cells = 8 } in
  let x = Result.get_ok (E.admit e ~scope:"" [| 1; 2; 3 |]) in
  (match E.call e shape [ x ] with
  | Ok _ -> ()
  | Error _ -> fail "the first call refused");
  E.finish e x;
  let l = Result.get_ok (E.admit e ~scope:"" [| 9; 9; 9 |]) in
  let b = Result.get_ok (E.admit e ~scope:"" [| 1; 2; 3; 5; 6 |]) in
  let c = Result.get_ok (E.admit e ~scope:"" [| 7; 7 |]) in
  match E.plan e [ shape ] [ l; b; c ] with
  | Some call ->
      let rows = Array.map Int64.to_int (Nx.to_array call.row) in
      equal (array int) ~msg:"the lanes' rows"
        [| (E.numbers e l).row; (E.numbers e c).row |]
        rows
  | None -> fail "no call"

let () =
  exit
    (run "kaun engine"
       [
         stateful ~steps:60 ~count:3000 "against a reference" commands;
         prop "law 12: a prefix loses its end first" law12_gen law12;
         prop "a held block is named, not written" held_gen law_held;
         prop "a later sequence joins at the latest start" kept_gen law_kept;
         prop "a parting keeps a start" parting_gen law_parting;
         prop "the idle start unused longest goes first" took_gen law_took;
         prop "a start keeps one copy of each entry" copies_gen law_copies;
         cases ~id:fst "keep raises" keep_rows (fun (_, f) ->
             raises_match kept_mark f);
         prop "apply sets cells and checks the number" apply_gen law_apply;
         test "a repeated state leaves its old slot free" repeated_state;
         test "a repeated window needs one live copy" repeated_window;
         prop "no refusal at sizes' floors" floors_gen law_floors;
         cases
           ~id:(fun (n, _, _) -> n)
           "sizes raises" refusals
           (fun (_, ex, f) -> raises_match ex (fun () -> ignore (f ())));
         cases
           ~id:(fun (n, _, _) -> n)
           "make raises" make_refusals
           (fun (_, ex, f) -> raises_match ex (fun () -> ignore (f ())));
         cases ~id:fst "two scopes over equal tokens never join" scopes
           test_scope;
         cases ~id:(fun (n, _, _, _) -> n) "sizes" sizes_rows test_sizes;
         cases ~id:(fun (n, _, _, _) -> n) "context" context_rows test_context;
         test "books' widths" test_books;
         cases ~id:fst "apply raises at" raises_rows (fun (_, f) ->
             raises_match applied f);
         test "abandon keeps the books" test_abandon;
         test "plan calls a lead a later lane's join crowds" test_lead_fits;
         test "plan gives a declined lane to a later sequence" test_refill;
         test "plan gives a left-out lane to a later sequence"
           test_refill_left_out;
       ])
