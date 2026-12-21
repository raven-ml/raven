(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Attention's launches: a call in bands, one after another.

   A band maps outputs 0 and 2 of its program, where they are not true
   everywhere, into a byte a pair. Where output 1 is not the score,
   attention_scores stores the scores and a map rewrites them in place. Then
   attention computes o and lse.

   nx.amd's kernels keep nx.cpu's order over one span of keys, so nothing here
   chooses an association: no launch cuts a row's keys. *)

module A = Nx_array
module D = Nx_array.Dtype
module L = Nx_array.Layout
module P = Nx_kernel.Prog
module K = Kernels

let ceil_div a b = (a + b - 1) / b
let pieces_most = Atomic.make Plan.kept_workspace

let bound_pieces n =
  if n < 0 || n > Plan.kept_workspace then
    invalid_arg "Nx_amd.Attention.bound_pieces";
  Atomic.set pieces_most n

(* Calls *)

(* A band of a call: its arrays, narrowed to its lead indices, heads and rows,
   and [from], the index of its loop's first pair in the call's. *)
type call = {
  p : P.t;
  scale : float;
  o : A.any;
  lse : A.any;
  lengths : A.any option;
  starts : A.any option;
  q : A.any;
  kv : (A.any, A.any) Nx_kernel.kv;
  loads : A.any array;
  from : int array;
}

let layout (A.Any a) = A.layout a
let dim a i = L.dim (layout a) i
let dtype (A.Any a) = D.Any (A.dtype a)

(* The axis of the loop's query heads, past the lead axes. *)
let heads c = L.rank (layout c.q) - 3

(* The key heads' axis of k and v. *)
let key_heads c = match c.kv with Nx_kernel.Dense _ -> heads c | Paged _ -> 1

let keys_of c =
  match c.kv with
  | Nx_kernel.Dense { k; _ } -> dim k (heads c + 1)
  | Paged { k; table; _ } -> dim table (L.rank (layout table) - 1) * dim k 2

(* The loop's shape. *)
let shape c = Array.append (Array.init (heads c + 2) (dim c.q)) [| keys_of c |]

(* Indices [lo, lo + n) of [a] along [axis]. *)
let narrow axis lo n (A.Any a) =
  let range i d =
    if i = axis then { A.Move.start = lo; count = n; step = 1 }
    else { start = 0; count = d; step = 1 }
  in
  let s = A.Move.Slice (Iarray.mapi range (L.shape (A.layout a))) in
  A.Any (Option.get (A.move s a))

(* Indices [lo, lo + n) of [c] along the loop's [axis], but its last. Heads are
   cut by whole key heads, or, of one key head, among those that read it. *)
let band c axis lo n =
  let h = heads c in
  let cut = narrow axis lo n in
  let all =
    {
      c with
      o = cut c.o;
      lse = cut c.lse;
      q = cut c.q;
      loads = Array.map cut c.loads;
      from = Array.mapi (fun a x -> if a = axis then x + lo else x) c.from;
    }
  in
  if axis > h then all
  else if axis = h then
    let kh = key_heads c in
    let on k = dim k kh in
    let cut_keys k =
      let g = dim c.q h / on k in
      if on k = 1 then k else narrow kh (lo / g) (n / g) k
    in
    let kv =
      match c.kv with
      | Nx_kernel.Dense { k; v } ->
          Nx_kernel.Dense { k = cut_keys k; v = cut_keys v }
      | Paged x -> Paged { x with k = cut_keys x.k; v = cut_keys x.v }
    in
    { all with kv }
  else
    let kv =
      match c.kv with
      | Nx_kernel.Dense { k; v } -> Nx_kernel.Dense { k = cut k; v = cut v }
      | Paged ({ rows = Some r; _ } as x) ->
          Paged { x with rows = Some (cut r) }
      | Paged x -> Paged { x with table = cut x.table }
    in
    {
      all with
      kv;
      lengths = Option.map cut c.lengths;
      starts = Option.map cut c.starts;
    }

(* Pieces *)

(* An output of the pair program in the workspace: its dtype, its extents, 1
   along the axes but the keys' that it does not vary along, its strides there,
   0 along those, and its bytes. A row's pairs take whole blocks of keys, which
   the kernels read at once. *)
type stored = {
  out : int;
  dt : D.any;
  ext : int array;
  strides : int array;
  bytes : int;
}

let stored ~out (D.Any d as dt) ext =
  let r = Array.length ext in
  let strides = Array.make r 0 in
  strides.(r - 1) <- 1;
  let n = ref (ceil_div ext.(r - 1) K.att_keys * K.att_keys) in
  for a = r - 2 downto 0 do
    if ext.(a) > 1 then strides.(a) <- !n;
    n := !n * ext.(a)
  done;
  { out; dt; ext; strides; bytes = D.bytes d !n }

(* Operand 0 of [c]'s program, the scores, from byte [at]. *)
let scores c ~at =
  let dt = dtype c.lse in
  let s = stored ~out:1 dt (shape c) in
  Loop.piece ~at dt ~strides:s.strides

let operands c ~at =
  Array.append
    [| scores c ~at |]
    (Array.map (fun (A.Any x) -> Loop.of_load (Plain x)) c.loads)

let is_true = function
  | P.Const (_, b) -> String.exists (fun x -> x <> '\000') b
  | _ -> false

(* The outputs of [c]'s program its launch reads from the workspace: 0 and 2
   where they are not the constant true, 1 where it is not the score. *)
let pieces c =
  if keys_of c = 0 then []
  else
    let s = shape c in
    let ext = Loop.extents c.p (operands c ~at:0) s in
    let last = Array.length s - 1 in
    List.filter_map
      (fun out ->
        let i = Iarray.get c.p.outs out in
        match Iarray.get c.p.nodes i with
        | P.In 0 when out = 1 -> None
        | nd when out <> 1 && is_true nd -> None
        | _ ->
            let e =
              Array.mapi (fun a n -> if a = last then s.(a) else n) ext.(i)
            in
            Some (stored ~out (P.dtype c.p i) e))
      [ 0; 1; 2 ]

let bytes = List.fold_left (fun n s -> n + s.bytes) 0

(* [c] in bands, in order: whole where its pieces fit [pieces_most], else in
   halves along the first axis that halves some piece. One row's are taken
   whatever their bytes. *)
let rec bands c =
  let most = Atomic.get pieces_most in
  let all = pieces c in
  if bytes all <= most then [ c ]
  else
    let varies a = List.exists (fun s -> s.ext.(a) > 1) all in
    match List.find_opt varies (List.init (heads c + 2) Fun.id) with
    | None -> [ c ]
    | Some a ->
        let n = dim c.q a in
        let half =
          if a <> heads c then n / 2
          else
            let hk =
              match c.kv with
              | Dense { k; _ } | Paged { k; _ } -> dim k (key_heads c)
            in
            if hk = 1 then n / 2 else hk / 2 * (n / hk)
        in
        bands (band c a 0 half) @ bands (band c a half (n - half))

(* [p] at the pairs from [from] on: each coordinate plus its axis's. *)
let shifted (p : P.t) from =
  if Array.for_all (( = ) 0) from then p
  else
    let nodes = ref [] and n = ref 0 in
    let add x =
      nodes := x :: !nodes;
      incr n;
      !n - 1
    in
    let at = Array.make (Iarray.length p.nodes) 0 in
    Iarray.iteri
      (fun i nd ->
        at.(i) <-
          (match nd with
          | P.In _ | Const _ -> add nd
          | Coord a ->
              let c = add nd in
              let lo = P.bits D.Int64 (Int64.of_int from.(a)) in
              let lo = add (P.Const (D.Any D.Int64, lo)) in
              add (P.Op2 (Binary Add, c, lo))
          | Op1 (k, dt, a) -> add (P.Op1 (k, dt, at.(a)))
          | Op2 (k, a, b) -> add (P.Op2 (k, at.(a), at.(b)))
          | Op3 (k, a, b, d) -> add (P.Op3 (k, at.(a), at.(b), at.(d)))))
      p.nodes;
    P.v ~ins:p.ins
      (Iarray.of_list (List.rev !nodes))
      ~outs:(Iarray.map (fun o -> at.(o)) p.outs)

(* Launches *)

(* A launch of [c]'s units by [kernel], its tiles and columns of o those of
   [c]'s accumulator, over the outputs [held], each with the byte it lies at in
   the workspace. *)
let launch b kernel c held =
  let w = Plan.words kernel and refs = ref [] in
  let set = Plan.set w in
  let nl = heads c in
  let f64 = dtype c.lse = D.Any D.Float64 in
  let scores =
    match kernel with
    | K.Attention_scores_f32 | K.Attention_scores_f64 -> true
    | _ -> false
  in
  let by_axis a i = K.att_axes + (K.att_axis * a) + K.axis_strides + i in
  let stride i by x = set (K.att_strides + (K.att_by * i) + by) x in
  (* Array [i]: its slot and first byte, its strides along the lead axes, 0
     where [lead] is not set, then those [past] them, each its place and the
     axis of [strides] it is. *)
  let place ?(write = false) i ~slot ~at ~lead strides past =
    let word = i in
    set word at;
    refs := { Plan.word; slot; write } :: !refs;
    if lead then
      for a = 0 to nl - 1 do
        set (by_axis a i) strides.(a)
      done;
    List.iter (fun (by, a) -> stride i by strides.(a)) past
  in
  let array ?write i ~lead (A.Any x) past =
    let l = A.layout x in
    place ?write i
      ~slot:(Plan.slot b (A.buffer x))
      ~at:(L.offset l * D.bytes (A.dtype x) 1)
      ~lead
      (Iarray.to_array (L.strides l))
      past
  in
  let given i x = Option.iter (fun x -> array i ~lead:true x []) x in
  let by_head = K.att_by_head and by_row = K.att_by_row in
  let by_dim = K.att_by_dim and by_page = K.att_by_page in
  let row = [ (by_head, nl); (by_row, nl + 1) ] in
  let elements = (by_dim, nl + 2) :: row in
  array K.att_q ~lead:true c.q elements;
  let tk = keys_of c in
  let k, v =
    match c.kv with
    | Nx_kernel.Dense { k; v } ->
        array K.att_k ~lead:true k elements;
        array K.att_v ~lead:true v elements;
        (k, v)
    | Paged { k; v; table; rows } ->
        let paged = [ (by_page, 0); (by_head, 1); (by_row, 2); (by_dim, 3) ] in
        array K.att_k ~lead:false k paged;
        array K.att_v ~lead:false v paged;
        (match rows with
        | None -> array K.att_table ~lead:true table [ (by_row, nl) ]
        | Some _ ->
            array K.att_table ~lead:false table [ (by_page, 0); (by_row, 1) ];
            set K.att_n (dim table 0));
        given K.att_rows rows;
        set K.att_page (dim k 2);
        set K.att_pages (dim k 0);
        (k, v)
  in
  given K.att_lengths c.lengths;
  given K.att_starts c.starts;
  if not scores then begin
    array ~write:true K.att_o ~lead:true c.o row;
    array ~write:true K.att_lse ~lead:true c.lse row
  end;
  let word = function 0 -> K.att_seen | 1 -> K.att_x | _ -> K.att_kept in
  List.iter
    (fun ((s : stored), at) ->
      place (word s.out) ~write:(s.out = 1) ~slot:(Plan.workspace b) ~at
        ~lead:true s.strides row)
    held;

  (* The units (attention.hip): a tile holds as many of the heads that read a
     key head as have all their rows in it, at least one. *)
  let hq = dim c.q nl and tq = dim c.q (nl + 1) in
  let hk = dim k (key_heads c) and dv = dim v (L.rank (layout v) - 1) in
  let rows = if f64 then K.att_rows_f64 else K.att_rows_f32 in
  let cols = if f64 then K.att_cols_f64 else K.att_cols_f32 in
  let g = hq / hk in
  let hg = Int.min g (Int.max 1 (rows / Int.min tq rows)) in
  let tr = Int.min tq (rows / hg) in
  let chunks = ceil_div g hg and tiles = ceil_div tq tr in
  (* The scores have no column. *)
  let columns = if scores then 1 else Int.max 1 (ceil_div dv cols) in
  let nb = ref 1 in
  for a = 0 to nl - 1 do
    Plan.axis w (K.att_axes + (K.att_axis * a)) (dim c.q a);
    nb := !nb * dim c.q a
  done;
  let units = !nb * hk * chunks * tiles * columns in
  let groups = Plan.grid ~per:1 kernel units in
  let code (D.Any d) = D.code d in
  List.iter
    (fun (i, x) -> set i x)
    [
      (K.att_groups, groups);
      (K.att_units, units);
      (K.att_rank, nl);
      (K.att_hk, hk);
      (K.att_chunks, chunks);
      (K.att_tiles, tiles);
      (K.att_columns, columns);
      (K.att_g, g);
      (K.att_hg, hg);
      (K.att_tr, tr);
      (K.att_tq, tq);
      (K.att_tk, tk);
      (K.att_dk, dim c.q (nl + 2));
      (K.att_dv, dv);
      (K.att_in, code (dtype c.q));
      (K.att_out, code (dtype c.o));
    ];
  let scale =
    if f64 then c.scale else Int32.float_of_bits (Int32.bits_of_float c.scale)
  in
  Bytes.set_int64_le w (8 * K.att_scale) (Int64.bits_of_float scale);
  Plan.launch b kernel ~groups:(groups, 1, 1)
    ~used:(K.att_axes + (K.att_axis * nl))
    w
    (Array.of_list (List.rev !refs))

let ( let* ) = Result.bind

(* Whether output 1 of [p] reads the score. *)
let reads_score (p : P.t) =
  let n = Iarray.length p.nodes in
  let reads = Array.make n false in
  Iarray.iteri
    (fun i nd ->
      reads.(i) <-
        (match nd with
        | P.In k -> k = 0
        | Coord _ | Const _ -> false
        | Op1 (_, _, a) -> reads.(a)
        | Op2 (_, a, b) -> reads.(a) || reads.(b)
        | Op3 (_, a, b, c) -> reads.(a) || reads.(b) || reads.(c)))
    p.nodes;
  reads.(Iarray.get p.outs 1)

let plan b c =
  let f64 = dtype c.lse = D.Any D.Float64 in
  let mark = Plan.mark b in
  let held = List.map (fun s -> (s, Plan.take b s.bytes)) (pieces c) in
  let p = shifted c.p c.from in
  let is_score ((s : stored), _) = s.out = 1 in
  let xs, masks = List.partition is_score held in
  let map ((s : stored), at) =
    let p = P.v ~ins:p.ins p.nodes ~outs:[| Iarray.get p.outs s.out |] in
    Loop.map_in b p ~shape:s.ext
      ~dsts:[| Loop.piece ~at s.dt ~strides:s.strides |]
      (operands c ~at)
  in
  let rec maps = function
    | [] -> Ok ()
    | x :: rest ->
        let* () = map x in
        maps rest
  in
  let* () = maps masks in
  if xs <> [] && reads_score c.p then
    launch b
      (if f64 then K.Attention_scores_f64 else K.Attention_scores_f32)
      c
      (List.filter (fun ((s : stored), _) -> s.out < 2) held);
  let* () = maps xs in
  launch b (if f64 then K.Attention_f64 else K.Attention_f32) c held;
  Plan.release b mark;
  Ok ()

let attention p ~scale ~o ~lse ?lengths ?starts q kv loads =
  let l = L.shape (layout q) in
  let rank = Iarray.length l in
  let row = Iarray.sub l ~pos:0 ~len:(rank - 1) in
  if Iarray.exists (( = ) 0) row then Ok None
  else
    let c =
      {
        p;
        scale;
        o;
        lse;
        lengths;
        starts;
        q;
        kv;
        loads = Iarray.to_array loads;
        from = Array.make rank 0;
      }
    in
    let b = Plan.make () in
    let rec go = function
      | [] -> Ok (Plan.finish_some b)
      | c :: rest ->
          let* () = plan b c in
          go rest
    in
    go (bands c)
