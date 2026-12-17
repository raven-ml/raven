(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module A = Nx_array
module D = Nx_array.Dtype
module L = Nx_array.Layout
module P = Nx_kernel.Prog
module K = Kernels

let bits_kernel = Launch.kernel "attention_bits"
let ceil_div a b = (a + b - 1) / b
let shape_of a = Iarray.to_array (L.shape (A.layout a))

(* The most shared memory a group takes: sm_89's 99 KiB. *)
let shared_most = 99 * 1024

(* The groups a call aims to fill before it cuts its keys into parts: about
   two per multiprocessor of the largest sm_89 parts, a constant so that a
   call's association follows its extents alone. *)
let parts_aim = 256

(* The most bytes of the workspace the words of outputs 0 and 2's bits take
   before a call goes in bands. *)
let max_bits = 64 * 1024 * 1024
let bits_most = Atomic.make max_bits
let set_bits_most n = Atomic.set bits_most (Int.max 0 (Int.min max_bits n))

(* Paths *)

(* A path: its kernel and its merge's, the most rows and the columns of [o] of a
   group, the bytes of an element of [o], and the bytes of its shared memory for
   [rows] rows, as attention.cu's [run] lays them: the weights, which the
   tapes' planes may lie under, and what it stages. *)
type path = {
  kernel : int;
  merge : int;
  rows : int;
  columns : int;
  size : int;
  weights : rows:int -> int;
  staged : rows:int -> dk:int -> int;
}

(* The shared bytes of a row of [n] elements of [size] bytes. *)
let staged_row size n = (size * n) + 16

let fused name ~merge size =
  let rows = 512 / size and dims = 128 / size in
  let columns = K.att_columns * 4 / size in
  let staged ~rows ~dk =
    let k = K.att_keys * staged_row size dims
    and v = K.att_keys * staged_row size (columns / 2)
    and q = rows * staged_row size dims in
    if dk <= dims then q + Int.max k v else Int.max (k + q) v
  in
  {
    kernel = Launch.kernel name;
    merge = Launch.kernel merge;
    rows;
    columns;
    size;
    weights = (fun ~rows -> K.att_keys * staged_row size rows);
    staged;
  }

let path_f32 = fused "attention_f32" ~merge:"attention_merge_f32" 4
let path_f64 = fused "attention_f64" ~merge:"attention_merge_f64" 8

let path_mma =
  let row = staged_row 2 K.att_mma_dk in
  {
    path_f32 with
    kernel = Launch.kernel "attention_mma";
    weights = (fun ~rows:_ -> 0);
    staged =
      (fun ~rows ~dk ->
        if dk <= K.att_mma_dk then (rows + (2 * K.att_keys)) * row
        else (rows + K.att_keys) * row);
  }

(* The threads of a warp and the rows it takes. *)
let warp_threads = 32
let warp_rows = 16

(* [path]'s byte where its own shared memory starts for queries of [dk]
   dimensions, beside [planes] bytes of a tape's planes, and its group's shared
   bytes. *)
let layout path ~warps ~dk ~planes =
  let rows = warps * warp_rows in
  let weights = path.weights ~rows in
  let start = Int.max 0 (planes - weights + 15) land lnot 15 in
  let blocks_seen = 8 * warps in
  let run = weights + path.staged ~rows ~dk + blocks_seen in
  (start, start + Int.max run (rows * (path.columns + 8) * path.size))

let is_narrow = function
  | D.Any (D.Float16 | D.Bfloat16) -> true
  | D.Any _ -> false

(* Tapes *)

let operands_of : P.node -> int list = function
  | P.In _ | Coord _ | Const _ -> []
  | Op1 (_, _, a) -> [ a ]
  | Op2 (_, a, b) -> [ a; b ]
  | Op3 (_, a, b, c) -> [ a; b; c ]

(* Whether each node of [p] is one its outputs [roots] reach. *)
let reached (p : P.t) roots =
  let n = Iarray.length p.nodes in
  let live = Array.make n false in
  List.iter (fun k -> live.(Iarray.get p.outs k) <- true) roots;
  for i = n - 1 downto 0 do
    if live.(i) then
      List.iter (fun a -> live.(a) <- true) (operands_of (Iarray.get p.nodes i))
  done;
  live

(* The leaves of [p] that the outputs [roots] reach: its [In] and [Coord]
   nodes, each once. *)
let leaves (p : P.t) roots =
  let live = reached p roots in
  let seen = Hashtbl.create 8 and acc = ref [] in
  Iarray.iteri
    (fun i x ->
      match x with
      | (P.In _ | Coord _) when live.(i) && not (Hashtbl.mem seen x) ->
          Hashtbl.add seen x ();
          acc := (x, P.dtype p i) :: !acc
      | _ -> ())
    p.nodes;
  List.rev !acc

let is_true = function
  | P.Const (D.Any D.Bool, b) -> String.length b > 0 && b.[0] <> '\000'
  | _ -> false

let is_false = function
  | P.Const (D.Any D.Bool, b) -> String.length b > 0 && b.[0] = '\000'
  | _ -> false

(* A tape: its words, its constants then its body, run as one; its given
   planes, each entry's kind, index and first plane; its outputs' first
   planes, in its roots' order; and the planes it takes. *)
type tape = {
  words : Bytes.t;
  given : (int * int * int) list;
  outs : int list;
  planes : int;
}

(* The tape of [p]'s outputs [roots], each leaf [x] of dtype [dt] given in
   planes of [entry x dt]'s dtype, as its kind and index. Raises
   [Loop.Too_wide] past the planes an instruction names. *)
let lower_tape (p : P.t) roots ~entry =
  let t = Loop.tape () in
  let planes = Hashtbl.create 8 in
  let given =
    List.map
      (fun (x, dt) ->
        let kind, i, dt = entry x dt in
        let q = Loop.given_plane t dt in
        Hashtbl.replace planes x q;
        (kind, i, q))
      (leaves p roots)
  in
  let outs = Hashtbl.create 2 in
  let first, n =
    Loop.lower_given t p ~roots ~given:(Hashtbl.find_opt planes)
      ~out:(Hashtbl.replace outs)
  in
  let words =
    Bytes.cat (Loop.prologue t) (Bytes.sub (Loop.body t) (8 * first) (8 * n))
  in
  let outs = List.map (Hashtbl.find outs) roots in
  { words; given; outs; planes = Loop.planes_taken t }

(* Whether attention.cu's tape runs each instruction of [words]: a kind
   kernels.h's NX_ATT_KINDS lists, a constant, a cast among float32,
   float64, int64 and bool, a selection of one or two words or a truth. *)
let in_line words =
  let code dt = D.code dt in
  let castable c =
    c = code D.Float32
    || c = code D.Float64
    || c = code D.Int64
    || c = code D.Bool
  in
  let field x s =
    Int64.to_int (Int64.logand (Int64.shift_right_logical x s) 0xfffL)
  in
  let rec go i =
    8 * i >= Bytes.length words
    ||
    let x = Bytes.get_int64_le words (8 * i) in
    let op = Int64.to_int (Int64.logand x 0xffffL) in
    if op = K.loop_const then go (i + 3)
    else
      (if op < K.loop_load then List.mem op K.att_kinds
       else if op = K.loop_cast then
         castable (field x 40) && castable (field x 52)
       else op = K.loop_where1 || op = K.loop_where2 || op = K.loop_truth)
      && go (i + 1)
  in
  go 0

(* The tape of [p]'s output [out] on a pair, the score in [acc]. [None] where
   it holds an instruction attention.cu does not run, or names too many
   planes. *)
let pair_tape (p : P.t) ~acc out =
  let entry x dt =
    match x with
    | P.In 0 -> (K.att_give_score, 0, acc)
    | P.In k -> (K.att_give_load, k - 1, dt)
    | P.Coord a -> (K.att_give_coord, a, dt)
    | _ -> assert false
  in
  match lower_tape p [ out ] ~entry with
  | exception Loop.Too_wide -> None
  | t -> if in_line t.words then Some t else None

(* The tape of the least and the greatest of [p]'s output [out] over a block's
   box, where they decide some block. *)
let ranges_tape (p : P.t) ~rank out =
  (* Operands 2i and 2i + 1 bound p's operand i, the score's never read; then
     each coordinate's from 2n. *)
  let n = Iarray.length p.ins in
  let entry x dt =
    match x with
    | P.In j when j < 2 * n ->
        ( (if j mod 2 = 0 then K.att_give_load_lo else K.att_give_load_hi),
          (j / 2) - 1,
          dt )
    | P.In j ->
        ( (if j mod 2 = 0 then K.att_give_coord_lo else K.att_give_coord_hi),
          (j - (2 * n)) / 2,
          dt )
    | _ -> invalid_arg "Attention: a coordinate in an output's ranges"
  in
  match P.ranges ~axes:rank (P.pick [| out |] p) with
  | exception Invalid_argument _ -> None
  | r -> (
      let at k = Iarray.get r.nodes (Iarray.get r.outs k) in
      if is_false (at 0) && is_true (at 1) then None
      else
        match lower_tape r [ 0; 1 ] ~entry with
        | exception Loop.Too_wide -> None
        | t -> if in_line t.words then Some t else None)

(* Words *)

exception Too_many

(* A launch's parameter words as they grow: [n] of [b]'s, little-endian,
   whose setters box nothing. *)
type words = { b : Bytes.t; mutable n : int }

let set ws i x = Bytes.set_int64_le ws.b (8 * i) (Int64.of_int x)

let push_int ws x =
  if ws.n >= K.att_words then raise Too_many;
  set ws ws.n x;
  ws.n <- ws.n + 1

(* An array's descriptor, of dtype [dt]: its slot and dtype's code, its first
   element and its strides. *)
let describe ws ~slot (D.Any dt) ~offset strides =
  let at = ws.n in
  push_int ws (slot lor (D.code dt lsl 16));
  push_int ws offset;
  Array.iter (push_int ws) strides;
  at

(* That of an array laid out by [l], over the strides at [axes] of its own. *)
let descriptor ws ~slot dt l axes =
  let st = L.strides l in
  describe ws ~slot dt ~offset:(L.offset l)
    (Array.map (fun a -> Iarray.get st a) axes)

let range a b = Array.init (b - a) (fun i -> a + i)

(* Calls *)

(* A load the kernel reads: its dtype, its layout over the loop's axes and
   its buffer, made once a plan is taken. *)
type load = { dt : D.any; layout : L.t; buffer : Rig.Buffer.t Lazy.t }

let load_of (A.Any x) =
  {
    dt = D.Any (A.dtype x);
    layout = A.layout x;
    buffer = Lazy.from_val (A.buffer x);
  }

(* A call's arrays and extents, its program aside. *)
type geometry = {
  rank : int;
  nl : int;
  lead : int array;
  nb : int;
  hq : int;
  hk : int;
  tq : int;
  tk : int;
  dk : int;
  dv : int;
  page : int;
  pages : int;
  n : int; (* the table's rows, where rows read it *)
  acc : D.any;
  dts : int; (* q's dtype's code, then o's << 8 *)
  scale : float;
  q : load;
  k : load;
  v : load;
  table : load option;
  lengths : load option;
  starts : load option;
  rows : load option;
  o : load;
  lse : load;
  path : path;
}

(* The loop's shape. *)
let loop_shape g = Array.concat [ g.lead; [| g.hq; g.tq; g.tk |] ]

(* The keys' blocks. *)
let blocks g = ceil_div g.tk K.att_keys

(* The contiguous strides of [shape], [0] along an axis of one element. *)
let strides shape =
  let st = Array.make (Array.length shape) 0 and m = ref 1 in
  for a = Array.length shape - 1 downto 0 do
    if shape.(a) > 1 then st.(a) <- !m;
    m := !m * shape.(a)
  done;
  st

(* Outputs

   Each output of the pair program is a program of its own to the launch that
   computes it: output 1 to the attention kernel, outputs 0 and 2 each to one
   of attention_bits. *)

(* A program of one output, over the score and [loads]. *)
type output = { p : P.t; loads : load array }

(* Output [k] of [p] over [loads], over the operands it reads. *)
let output (p : P.t) (loads : load array) k =
  let live = reached p [ k ] in
  let used = Array.make (Iarray.length p.ins) false in
  used.(0) <- true;
  Iarray.iteri
    (fun i nd ->
      match nd with P.In k when live.(i) -> used.(k) <- true | _ -> ())
    p.nodes;
  let kept =
    List.filter (fun k -> used.(k)) (List.init (Array.length used) Fun.id)
  in
  let index = Array.make (Array.length used) (-1) in
  List.iteri (fun j k -> index.(k) <- j) kept;
  let nodes =
    Iarray.map
      (function
        | P.In k when index.(k) >= 0 -> P.In index.(k)
        | P.In k ->
            let (D.Any d) = Iarray.get p.ins k in
            P.Const (D.Any d, String.make (D.bytes d 1) '\000')
        | nd -> nd)
      p.nodes
  in
  {
    p =
      P.v
        ~ins:(Iarray.of_list (List.map (Iarray.get p.ins) kept))
        nodes
        ~outs:(Iarray.of_list [ Iarray.get p.outs k ]);
    loads =
      Array.of_list (List.map (fun k -> loads.(k - 1)) (List.tl kept));
  }

(* The output that is load [x]. *)
let loaded g x =
  {
    p =
      P.v
        ~ins:(Iarray.of_list [ g.acc; x.dt ])
        (Iarray.of_list [ P.In 1 ])
        ~outs:(Iarray.of_list [ 0 ]);
    loads = [| x |];
  }

(* The axes along which each node of [p] over [loads] varies: a load's of more
   than one element and a stride, and a coordinate's. *)
let varying (p : P.t) (loads : load array) rank =
  let n = Iarray.length p.nodes in
  let along = Array.make_matrix n rank false in
  Iarray.iteri
    (fun i nd ->
      match nd with
      | P.In 0 -> Array.fill along.(i) 0 rank true
      | P.In k ->
          let l = loads.(k - 1).layout in
          for a = 0 to rank - 1 do
            along.(i).(a) <- L.dim l a > 1 && L.stride l a <> 0
          done
      | Coord a -> along.(i).(a) <- true
      | Const _ -> ()
      | Op1 _ | Op2 _ | Op3 _ ->
          List.iter
            (fun o ->
              Array.iteri
                (fun a x -> if x then along.(i).(a) <- true)
                along.(o))
            (operands_of nd))
    p.nodes;
  along

(* Launches

   A step is launches over the same slots and those slots' buffers. *)

type step = Launch.t list * Rig.Buffer.t list

(* Parameters of [slots] slots over a loop of lead extents [lead], [hq] heads,
   [tq] rows and [g]'s keys. *)
let parameters g ~slots ~lead ~hq ~tq =
  let ws = { b = Bytes.make (8 * K.att_words) '\000'; n = 0 } in
  for _ = 1 to K.att_header + slots do
    push_int ws 0
  done;
  set ws K.att_nlead g.nl;
  set ws K.att_lead ws.n;
  Array.iter (push_int ws) lead;
  set ws K.att_b (Array.fold_left ( * ) 1 lead);
  set ws K.att_hq hq;
  set ws K.att_tq tq;
  set ws K.att_tk g.tk;
  ws

(* The loads' table and their descriptors, from slot [slot]. *)
let set_loads (ws : words) g ~slot (loads : load array) =
  let at = ws.n in
  set ws K.att_loads at;
  Array.iter (fun _ -> push_int ws 0) loads;
  Array.iteri
    (fun j (x : load) ->
      set ws (at + j)
        (descriptor ws ~slot:(slot + j) x.dt x.layout (range 0 g.rank)))
    loads

(* [t]'s planes' table and words, their places in the header words [given],
   [at] and [n]. *)
let set_tape (ws : words) (t : tape) ~at ~n ~given =
  set ws given ws.n;
  push_int ws (List.length t.given);
  List.iter
    (fun (kind, i, q) -> push_int ws (kind lor (i lsl 8) lor (q lsl 32)))
    t.given;
  let n' = Bytes.length t.words / 8 in
  if ws.n + n' > K.att_words then raise Too_many;
  set ws at ws.n;
  set ws n n';
  Bytes.blit t.words 0 ws.b (8 * ws.n) (8 * n');
  ws.n <- ws.n + n'

let set_pair_tape ws (t : tape) ~v =
  set_tape ws t ~at:K.att_tape_at ~n:K.att_tape_n ~given:K.att_tape_given;
  set ws K.att_tape_out (List.hd t.outs);
  set ws K.att_v v

let launch ?(threads = K.att_threads) kernel ws ~refs ~groups ~shared =
  {
    Launch.kernel;
    size = 8 * K.att_words;
    base = 0;
    refs;
    args =
      {
        Rig.Submission.groups;
        threads = (threads, 1, 1);
        shared;
        params = ws.b;
      };
  }

(* The bytes of a tape's planes over [e] elements. *)
let plane_bytes (t : tape) e = 4 * t.planes * e

(* The most elements a thread, at most [K.att_most_v], for which [bytes] of
   a group's shared memory fit it. *)
let elements bytes =
  List.find_opt (fun v -> bytes v <= shared_most) [ K.att_most_v; 2; 1 ]

(* A band of a call: some key heads, the first counted over the lead indices,
   by some rows of each of their heads. *)
type band = { head : int; heads : int; row : int; rows : int }

(* A band's words of an output's bits: the extents of the lead axes, the heads
   and the rows that have words of their own in the call, and the band's heads
   among them, over the lead indices, and rows. *)
type span = {
  own : int array;
  over : int;
  first : int;
  row : int;
  rows : int;
}

(* The words in [band] of an output that varies along [along]. The other axes
   share them, but in a band of some of the call's heads each head has its own
   where the heads or the lead indices do not all share them. *)
let span_of g along (band : band) =
  let own =
    Array.mapi
      (fun a n -> if along.(a) then n else 1)
      (Array.sub (loop_shape g) 0 (g.nl + 2))
  in
  let over = Array.fold_left ( * ) 1 (Array.sub own 0 (g.nl + 1)) in
  let row, rows =
    if along.(g.nl + 1) then (band.row, band.rows) else (0, 1)
  in
  if over = 1 || band.heads = g.nb * g.hk then
    { own; over; first = 0; row; rows }
  else
    let gq = g.hq / g.hk in
    let own = Array.concat [ g.lead; [| g.hq; own.(g.nl + 1) |] ] in
    { own; over = band.heads * gq; first = band.head * gq; row; rows }

let span_bytes g x = 8 * x.over * x.rows * blocks g

(* The greatest of 1 to [n] that is [ok], as every lower one then is: 1 where
   none is. *)
let greatest n ok =
  let rec go lo hi =
    if hi - lo < 2 then lo
    else
      let m = lo + ((hi - lo) / 2) in
      if ok m then go m hi else go lo m
  in
  if ok n then n else go 1 n

(* [g]'s bands, in order: the whole call where the words of the outputs that
   vary along [alongs] fit [bits_most], or else as many rows of every head as
   fit, or as many key heads where not even a tile of [tr] rows of every head
   does. A tile of one key head is a band whatever its words take. *)
let bands g ~tr alongs =
  let all = g.nb * g.hk and most = Atomic.get bits_most in
  let tiles = ceil_div g.tq tr in
  let fits heads tiles =
    let band = { head = 0; heads; row = 0; rows = Int.min g.tq (tiles * tr) } in
    let add n along = n + span_bytes g (span_of g along band) in
    List.fold_left add 0 alongs <= most
  in
  let heads = greatest all (fun n -> fits n 1) in
  let rows = tr * greatest tiles (fits heads) in
  let cut n step = List.init (ceil_div n step) (fun i -> i * step) in
  List.concat_map
    (fun head ->
      List.map
        (fun row ->
          {
            head;
            heads = Int.min heads (all - head);
            row;
            rows = Int.min rows (g.tq - row);
          })
        (cut g.tq rows))
    (cut all heads)

(* An output's bits of a band in the workspace: the step that writes them, and
   the first word and the strides, over the lead axes, the heads and the rows,
   that place them by the heads and rows of the call. *)
type bits = { step : step; offset : int; strides : int array }

(* The bits of [x], which varies along [along], in [band] from byte [from] of
   the workspace. Its ranges class the blocks where they fit the launch too.
   [None] where [x]'s tape does not run in the kernel or does not fit a
   launch. *)
let bits_of g x along band ~from =
  let w = span_of g along band and n = blocks g in
  let hq = w.own.(g.nl) in
  let tiles = ceil_div w.rows K.att_bit_rows in
  let runs = ceil_div n K.att_class_run in
  let units = w.over * tiles * runs in
  let strides =
    let held = Array.copy w.own in
    held.(g.nl + 1) <- w.rows;
    Array.map (( * ) n) (strides held)
  in
  (* A band of one row still lies at its row of the call. *)
  if w.own.(g.nl + 1) > 1 then strides.(g.nl + 1) <- n;
  let offset = (from / 8) - (n * ((w.first * w.rows) + w.row)) in
  let nloads = Array.length x.loads in
  let attempt t ranges =
    let planes v =
      Int.max
        (plane_bytes t (v * K.att_threads))
        (Option.fold ~none:0
           ~some:(fun r -> plane_bytes r K.att_class_run)
           ranges)
    in
    match elements (fun v -> planes v + K.att_class_run) with
    | None -> None
    | Some v -> (
        match
          let ws =
            parameters g ~slots:(nloads + 1) ~lead:(Array.sub w.own 0 g.nl) ~hq
              ~tq:(w.row + w.rows)
          in
          set ws K.att_head w.first;
          set ws K.att_row w.row;
          set ws K.att_units units;
          set ws K.att_runs runs;
          set ws K.att_tiles tiles;
          set ws K.att_shared (planes v);
          set ws K.att_bits
            (describe ws ~slot:nloads (D.Any D.Int64) ~offset strides);
          set_loads ws g ~slot:0 x.loads;
          set_pair_tape ws t ~v;
          Option.iter
            (fun r ->
              set ws K.att_flags K.att_ranges;
              set_tape ws r ~at:K.att_ranges_at ~n:K.att_ranges_n
                ~given:K.att_ranges_given;
              set ws K.att_ranges_lo (List.nth r.outs 0);
              set ws K.att_ranges_hi (List.nth r.outs 1))
            ranges;
          ws
        with
        | exception Too_many -> None
        | ws ->
            let refs =
              Launch.slot_refs ~header:K.att_header ~reads:nloads ~writes:1
            in
            let l =
              launch bits_kernel ws ~refs
                ~groups:(Int.min units 0x7fffffff, 1, 1)
                ~shared:(planes v + K.att_class_run)
            in
            let reads =
              List.map (fun x -> Lazy.force x.buffer) (Array.to_list x.loads)
            in
            let step = ([ l ], reads @ [ Launch.workspace ]) in
            Some { step; offset; strides })
  in
  match pair_tape x.p ~acc:g.acc 0 with
  | None -> None
  | Some t -> (
      match ranges_tape x.p ~rank:g.rank 0 with
      | None -> attempt t None
      | r -> (
          match attempt t r with None -> attempt t None | b -> b))

(* [path]'s cut of a call's queries into units of [rows] rows: the heads of a
   group and rows of a head a unit, its chunks of the group's heads, its tiles
   of the rows and its chunks of o's columns. *)
let cut g rt =
  let gq = g.hq / g.hk in
  let hg = Int.min gq (Int.max 1 (rt / Int.min g.tq rt)) in
  let tr = Int.min g.tq (rt / hg) in
  let ncols = Int.max 1 (ceil_div g.dv g.path.columns) in
  (hg, tr, ceil_div gq hg, ceil_div g.tq tr, ncols)

(* The keys' parts and a part's blocks. They follow the path's largest groups,
   whatever the launch's: a tape that leaves a group fewer rows keeps the call's
   association. *)
let parts g =
  let _, _, chunks, tiles, ncols = cut g g.path.rows in
  let groups = g.nb * g.hk * chunks * tiles * ncols and n = blocks g in
  let want =
    if groups >= parts_aim || n < 8 then 1
    else Int.min (ceil_div parts_aim groups) (Int.min (n / 4) 65535)
  in
  let pb = if want < 2 then n else ceil_div n want in
  ((if want < 2 then 1 else ceil_div n pb), pb)

(* The bytes of the parts' states, a multiple of 8. *)
let state_bytes g =
  let n, _ = parts g in
  let a = if g.acc = D.Any D.Float64 then 8 else 4 in
  if n = 1 then 0
  else ((n * g.nb * g.hq * g.tq * (g.dv + 2) * a) + 7) land lnot 7

(* What a launch of the attention kernel computes: o and lse, over the pairs of
   outputs 0 and 2's bits where not every pair's, with output 1 where it is not
   the score; or the score of each pair of present keys, into a load's
   buffer. *)
type pass =
  | Results of { mask : bits option; keep : bits option; score : output option }
  | Scores of load

(* The step of [pass] over [band], in groups of the fewest warps that hold the
   call's rows, at most [g.path.rows], or of the most where its groups leave
   multiprocessors idle, so that more threads copy, and fewer where a tape's
   planes leave them no room. Every band leaves its rows' states at their places in the call, so
   the parts merge after the last one. [None] where output 1's tape does not run
   in the kernel or does not fit a launch. *)
let main g (band : band) pass =
  let mask, keep, score, scores =
    match pass with
    | Results r -> (r.mask, r.keep, r.score, None)
    | Scores x -> (None, None, None, Some x)
  in
  let g = if Option.is_some scores then { g with dv = 0 } else g in
  let nparts, pblocks =
    if Option.is_some scores then (1, blocks g) else parts g
  in
  let loads = match score with None -> [||] | Some x -> x.loads in
  let path = g.path in
  let attempt tape =
    let layout warps v =
      let planes =
        match tape with
        | None -> 0
        | Some t -> plane_bytes t (v * warps * warp_threads)
      in
      layout path ~warps ~dk:g.dk ~planes
    in
    let rec fit warps =
      match elements (fun v -> snd (layout warps v)) with
      | Some v -> Some (warps, v)
      | None -> if warps = 1 then None else fit (warps / 2)
    in
    let fewest = ceil_div (Int.min path.rows (g.hq / g.hk * g.tq)) warp_rows in
    let _, tr, chunks, _, ncols = cut g (fewest * warp_rows) in
    let groups = band.heads * chunks * ceil_div band.rows tr * ncols * nparts in
    match fit (if groups < Contract.sms then path.rows / warp_rows else fewest) with
    | None -> None
    | Some (warps, v) -> (
        let hg, tr, chunks, _, ncols = cut g (warps * warp_rows) in
        let tiles = ceil_div band.rows tr in
        let units = band.heads * chunks * tiles in
        let start, shared = layout warps v in
        (* Slots: the arrays read, then o, lse and the workspace or the
           scores. *)
        let reads =
          [ g.q; g.k; g.v ] @ Option.to_list g.table
          @ Option.to_list g.lengths @ Option.to_list g.starts
          @ Option.to_list g.rows @ Array.to_list loads
        in
        let nreads = List.length reads in
        match
          let ws =
            parameters g ~slots:(nreads + 3) ~lead:g.lead ~hq:g.hq ~tq:g.tq
          in
          let set i x = set ws i x in
          set K.att_hk g.hk;
          set K.att_dk g.dk;
          set K.att_dv g.dv;
          set K.att_dt g.dts;
          let s =
            if g.acc = D.Any D.Float64 then g.scale
            else Int32.float_of_bits (Int32.bits_of_float g.scale)
          in
          Bytes.set_int64_le ws.b (8 * K.att_scale) (Int64.bits_of_float s);
          set K.att_page g.page;
          set K.att_pages g.pages;
          set K.att_n g.n;
          let desc ~slot (x : load) axes =
            descriptor ws ~slot x.dt x.layout axes
          in
          let lead_axes = range 0 g.nl in
          set K.att_q (desc ~slot:0 g.q (range 0 g.rank));
          let kv_axes = if g.page > 0 then range 0 4 else range 0 g.rank in
          set K.att_k (desc ~slot:1 g.k kv_axes);
          set K.att_values (desc ~slot:2 g.v kv_axes);
          let next = ref 3 in
          let given word x axes =
            Option.iter
              (fun x ->
                set word (desc ~slot:!next x axes);
                incr next)
              x
          in
          (* A table read by rows is [[n; max_pages]]. *)
          let table_axes = if Option.is_some g.rows then 2 else g.nl + 1 in
          given K.att_table g.table (range 0 table_axes);
          given K.att_lengths g.lengths lead_axes;
          given K.att_starts g.starts lead_axes;
          given K.att_rows g.rows lead_axes;
          set_loads ws g ~slot:!next loads;
          set K.att_o (desc ~slot:nreads g.o (range 0 g.rank));
          set K.att_lse (desc ~slot:(nreads + 1) g.lse (range 0 (g.rank - 1)));
          set K.att_work (nreads + 2);
          let bits word b =
            Option.iter
              (fun b ->
                set word
                  (describe ws ~slot:(nreads + 2) (D.Any D.Int64)
                     ~offset:b.offset b.strides))
              b
          in
          bits K.att_bits mask;
          bits K.att_keep keep;
          set K.att_hg hg;
          set K.att_tr tr;
          set K.att_chunks chunks;
          set K.att_tiles tiles;
          set K.att_head band.head;
          set K.att_row band.row;
          set K.att_units units;
          set K.att_parts nparts;
          set K.att_pblocks pblocks;
          set K.att_shared start;
          set K.att_flags
            (if Option.is_some scores then K.att_scores
             else if Option.is_some tape then K.att_score
             else 0);
          Option.iter (set_pair_tape ws ~v) tape;
          ws
        with
        | exception Too_many -> None
        | ws ->
            let work =
              match scores with
              | Some x -> Lazy.force x.buffer
              | None -> Launch.workspace
            in
            let buffers =
              List.map (fun (x : load) -> Lazy.force x.buffer) reads
              @ [ Lazy.force g.o.buffer; Lazy.force g.lse.buffer; work ]
            in
            let refs =
              Launch.slot_refs ~header:K.att_header ~reads:nreads ~writes:3
            in
            let l =
              launch path.kernel ws ~refs ~shared
                ~threads:(warps * warp_threads)
                ~groups:(Int.min units 0x7fffffff, Int.min ncols 65535, nparts)
            in
            let last =
              band.head + band.heads = g.nb * g.hk
              && band.row + band.rows = g.tq
            in
            let elements = g.nb * g.hq * g.tq * (g.dv + 1) in
            let merge =
              launch path.merge ws ~refs ~shared:0
                ~groups:
                  (Int.min (ceil_div elements K.att_threads) 65535, 1, 1)
            in
            let launches = if nparts > 1 && last then [ l; merge ] else [ l ] in
            Some (launches, buffers))
  in
  match score with
  | None -> attempt None
  | Some x -> (
      match pair_tape x.p ~acc:g.acc 0 with
      | None -> None
      | t -> attempt t)

(* The call of [steps] in order, the device's workspace of [workspace]
   bytes. The device keeps its submission where [kept]. *)
let call_of ?(kept = true) (steps : step list) ~workspace ~frees =
  let _, launches =
    List.fold_left_map
      (fun base (ls, bs) ->
        (base + List.length bs, List.map (fun l -> { l with Launch.base }) ls))
      0 steps
  in
  {
    Launch.launches = Array.of_list (List.concat launches);
    buffers = Array.of_list (List.concat_map snd steps);
    workspace;
    tickets = 0;
    kept;
    frees;
  }

(* Programs past the kernels

   An output whose tape does not fit its launch computes in part through map,
   into temporaries the launch reads as loads. Output 0 or 2 is one temporary.
   Output 1 is each node that reads no score but that a node reading it reads,
   in temporaries, or itself from the scores a first pass stores. A temporary spans
   the axes its node varies along and is broadcast along the others. *)

(* A temporary: its node of the call's program, its load over the loop and its
   shape, one element along the axes it does not vary along. *)
type temp = { node : int; load : load; shape : int array }

(* Whether each node of [p] reads the score, through its operands. *)
let scored (p : P.t) =
  let s = Array.make (Iarray.length p.nodes) false in
  Iarray.iteri
    (fun i nd ->
      s.(i) <-
        (match nd with
        | P.In 0 -> true
        | _ -> List.exists (fun a -> s.(a)) (operands_of nd)))
    p.nodes;
  s

let computed : P.node -> bool = function
  | P.Op1 _ | Op2 _ | Op3 _ -> true
  | P.In _ | Coord _ | Const _ -> false

(* The nodes of output 1 that read no score and that a node reading it
   reads, or output 1 itself where it reads none, computed. *)
let frontier (p : P.t) =
  let s = scored p and live = reached p [ 1 ] in
  let out1 = Iarray.get p.outs 1 in
  let marked = Array.make (Iarray.length p.nodes) false in
  if (not s.(out1)) && computed (Iarray.get p.nodes out1) then
    marked.(out1) <- true;
  Iarray.iteri
    (fun i nd ->
      if live.(i) && s.(i) then
        List.iter
          (fun a ->
            if (not s.(a)) && computed (Iarray.get p.nodes a) then
              marked.(a) <- true)
          (operands_of nd))
    p.nodes;
  List.filter (fun i -> marked.(i)) (List.init (Iarray.length p.nodes) Fun.id)

(* Output 1 of [p] over [loads], read from the temporaries [ts] in place of
   their nodes, its other nodes reading the score copied past [p]'s. *)
let over_temps (p : P.t) loads ts =
  let nins = Iarray.length p.ins in
  let nodes = ref (List.rev (Iarray.to_list p.nodes)) in
  let n = ref (Iarray.length p.nodes) in
  let add x =
    nodes := x :: !nodes;
    incr n;
    !n - 1
  in
  let s = scored p and live = reached p [ 1 ] in
  let c = Array.init (Iarray.length p.nodes) Fun.id in
  Iarray.iteri
    (fun i nd ->
      if live.(i) then
        match List.find_index (fun t -> t.node = i) ts with
        | Some j -> c.(i) <- add (P.In (nins + j))
        | None when s.(i) ->
            c.(i) <-
              (match nd with
              | P.Op1 (k, dt, a) -> add (P.Op1 (k, dt, c.(a)))
              | Op2 (k, a, b) -> add (P.Op2 (k, c.(a), c.(b)))
              | Op3 (k, a, b, d) -> add (P.Op3 (k, c.(a), c.(b), c.(d)))
              | In _ | Coord _ | Const _ -> i)
        | None -> ())
    p.nodes;
  let temps = List.map (fun t -> t.load) ts in
  let ins =
    Iarray.append p.ins
      (Iarray.of_list (List.map (fun (x : load) -> x.dt) temps))
  in
  output
    (P.v ~ins
       (Iarray.of_list (List.rev !nodes))
       ~outs:(Iarray.of_list [ c.(Iarray.get p.outs 1) ]))
    (Array.append loads (Array.of_list temps))
    0

(* [x] read over [shape], its offset and strides kept: where a
   temporary's node does not vary along an axis, the index 0 there stands
   for every other. *)
let over shape (x : load) =
  let (D.Any d) = x.dt in
  A.Any
    (A.v d
       (L.v ~offset:(L.offset x.layout) ~strides:(L.strides x.layout)
          (Iarray.of_array shape))
       (Lazy.force x.buffer))

(* The temporary of node [i] of [p] over [loads]. *)
let temp g dev (p : P.t) loads i =
  let along = (varying p loads g.rank).(i) and full = loop_shape g in
  let shape = Array.mapi (fun a x -> if along.(a) then x else 1) full in
  let (D.Any d) = P.dtype p i in
  let n = Array.fold_left ( * ) 1 shape in
  let buffer = lazy (Rig.Buffer.create dev (D.bytes d n)) in
  let layout =
    L.v ~strides:(Iarray.of_array (strides shape)) (Iarray.of_array full)
  in
  { node = i; load = { dt = D.Any d; layout; buffer }; shape }

let ( let* ) = Result.bind

(* The calls of a map of [p]'s nodes into their temporaries [ts], one map for
   each shape. *)
let map_temps (p : P.t) ~user ts =
  (* p's nodes over the user's loads alone: operand 0, the score, is read
     by none of them. *)
  let ins = Iarray.sub p.ins ~pos:1 ~len:(Iarray.length p.ins - 1) in
  let nodes =
    Iarray.map
      (function
        | P.In 0 ->
            let (D.Any d) = Iarray.get p.ins 0 in
            P.Const (D.Any d, String.make (D.bytes d 1) '\000')
        | P.In k -> P.In (k - 1)
        | nd -> nd)
      p.nodes
  in
  let shapes = List.sort_uniq compare (List.map (fun t -> t.shape) ts) in
  List.fold_left
    (fun acc shape ->
      let* steps = acc in
      let ts = List.filter (fun t -> t.shape = shape) ts in
      let outs = Iarray.of_list (List.map (fun t -> t.node) ts) in
      let dsts =
        Iarray.of_list
          (List.map
             (fun { load; _ } ->
               let (D.Any d) = load.dt in
               A.Any
                 (A.v d
                    (L.contiguous (Iarray.of_array shape))
                    (Lazy.force load.buffer)))
             ts)
      in
      let loads =
        Iarray.init (Array.length user) (fun i ->
            let (A.Any y) = over shape user.(i) in
            Nx_kernel.Plain y)
      in
      let* cs = Loop.map (P.v ~ins nodes ~outs) ~dsts loads in
      Ok (steps @ cs))
    (Ok []) shapes

let attention (type v s w r c) (p : P.t) ~scale ~(o : (w, r) A.t)
    ~(lse : (float, c) A.t) ?lengths ?starts (q : (v, s) A.t) kv
    (loads : A.any iarray) =
  let qs = shape_of q in
  let rank = Array.length qs in
  let nl = rank - 3 in
  let lead = Array.sub qs 0 nl in
  let nb = Array.fold_left ( * ) 1 lead in
  let hq = qs.(nl) and tq = qs.(nl + 1) and dk = qs.(nl + 2) in
  let k, v, table, rows =
    match kv with
    | Nx_kernel.Dense { k; v } -> (k, v, None, None)
    | Paged { k; v; table; rows } -> (k, v, Some table, rows)
  in
  let ks = shape_of k and vs = shape_of v in
  let paged = Option.is_some table in
  let hk = if paged then ks.(1) else ks.(nl) in
  let dv = vs.(Array.length vs - 1) in
  (* A table's pages are its last axis, past the lead axes or its rows. *)
  let tk, page, pages, n =
    match table with
    | None -> (ks.(nl + 1), 0, 0, 0)
    | Some t ->
        let ts = shape_of t in
        let n = if Option.is_some rows then ts.(0) else 0 in
        (ts.(Array.length ts - 1) * ks.(2), ks.(2), ks.(0), n)
  in
  if nb * hq * tq = 0 then Ok []
  else
    let acc = D.Any (A.dtype lse) and dt = D.Any (A.dtype q) in
    let f64 = acc = D.Any D.Float64 in
    let path =
      if f64 then path_f64
      else if is_narrow dt then path_mma
      else path_f32
    in
    let g =
      {
        rank;
        nl;
        lead;
        nb;
        hq;
        hk;
        tq;
        tk;
        dk;
        dv;
        page;
        pages;
        n;
        acc;
        dts = D.code (A.dtype q) lor (D.code (A.dtype o) lsl 8);
        scale;
        q = load_of (A.Any q);
        k = load_of (A.Any k);
        v = load_of (A.Any v);
        table = Option.map (fun t -> load_of (A.Any t)) table;
        lengths = Option.map (fun l -> load_of (A.Any l)) lengths;
        starts = Option.map (fun s -> load_of (A.Any s)) starts;
        rows = Option.map (fun r -> load_of (A.Any r)) rows;
        o = load_of (A.Any o);
        lse = load_of (A.Any lse);
        path;
      }
    in
    let user = Array.of_list (List.map load_of (Iarray.to_list loads)) in
    let dev = A.device q in
    let node k = Iarray.get p.nodes (Iarray.get p.outs k) in
    (* Outputs 0 and 2 have bits where they are not true everywhere; without
       keys no pair runs the program. *)
    let along k =
      if tk = 0 || is_true (node k) then None
      else Some (varying p user rank).(Iarray.get p.outs k)
    in
    let shown = along 0 and kept = along 2 in
    let bands =
      let _, tr, _, _, _ = cut g path.rows in
      bands g ~tr (List.filter_map Fun.id [ shown; kept ])
    in
    (* The byte past output [k]'s bits of any band from byte [from]: the first
       band is the largest. *)
    let stop from =
      let first = List.hd bands in
      Option.fold ~none:from ~some:(fun along ->
          from + span_bytes g (span_of g along first))
    in
    (* Output [k]'s bits in each band, with its temporaries. *)
    let bits k along ~from =
      match along with
      | None -> (List.map (fun _ -> None) bands, [])
      | Some along ->
          let each x = List.map (fun b -> bits_of g x along b ~from) bands in
          let own = each (output p user k) in
          if List.for_all Option.is_some own then (own, [])
          else
            let t = temp g dev p user (Iarray.get p.outs k) in
            let bs = each (loaded g t.load) in
            (* The tape of one load has no instruction and few planes. *)
            assert (List.for_all Option.is_some bs);
            (bs, [ t ])
    in
    let states = state_bytes g in
    let masked = stop states shown in
    let workspace = stop masked kept in
    let masks, mask_temps = bits 0 shown ~from:states in
    let keeps, keep_temps = bits 2 kept ~from:masked in
    (* The steps of every band, output 1 in the kernel, or its nodes reading no
       score in temporaries, or from the scores. *)
    let results score =
      let step band (mask, keep) =
        let bits =
          List.filter_map (Option.map (fun b -> b.step)) [ mask; keep ]
        in
        Option.map
          (fun s -> bits @ [ s ])
          (main g band (Results { mask; keep; score }))
      in
      let steps = List.map2 step bands (List.combine masks keeps) in
      if List.for_all Option.is_some steps then
        Some (List.concat_map Option.get steps)
      else None
    in
    let whole () =
      if tk = 0 || node 1 = P.In 0 then results None
      else results (Some (output p user 1))
    in
    let steps, score_temps, scores =
      match whole () with
      | Some s -> (s, [], None)
      | None -> (
          let ts = List.map (temp g dev p user) (frontier p) in
          match
            if ts = [] then None else results (Some (over_temps p user ts))
          with
          | Some s -> (s, ts, None)
          | None -> (
              let n = nb * hq * tq * tk in
              let buffer =
                lazy (Rig.Buffer.create dev (D.bytes (A.dtype lse) n))
              in
              let layout = L.contiguous (Iarray.of_array (loop_shape g)) in
              let x = { dt = acc; layout; buffer } in
              match results (Some (loaded g x)) with
              | Some s -> (s, [], Some x)
              | None ->
                  (* As above. *)
                  assert false))
    in
    let temps = mask_temps @ keep_temps @ score_temps in
    let* first =
      match scores with
      | None -> Ok []
      | Some x ->
          (* The scores, then output 1 over them in their place. *)
          let whole = { head = 0; heads = nb * hk; row = 0; rows = tq } in
          let pass = Option.get (main g whole (Scores x)) in
          let sa = A.v (A.dtype lse) x.layout (Lazy.force x.buffer) in
          let ld =
            Iarray.append
              (Iarray.of_list [ Nx_kernel.Plain sa ])
              (Iarray.map (fun (A.Any y) -> Nx_kernel.Plain y) loads)
          in
          let p1 =
            P.v ~ins:p.ins p.nodes
              ~outs:(Iarray.of_list [ Iarray.get p.outs 1 ])
          in
          let* cs = Loop.map p1 ~dsts:[| A.Any sa |] ld in
          Ok (call_of [ pass ] ~workspace:0 ~frees:[] :: cs)
    in
    let* maps = map_temps p ~user temps in
    let frees =
      List.map (fun t -> Lazy.force t.load.buffer) temps
      @ Option.to_list
          (Option.map (fun (x : load) -> Lazy.force x.buffer) scores)
    in
    (* The launches grow with the bands. *)
    let kept = List.compare_length_with bands 1 = 0 in
    Ok (first @ maps @ [ call_of steps ~kept ~workspace ~frees ])
