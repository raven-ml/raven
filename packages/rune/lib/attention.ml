(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module D = Nx_array.Dtype
module L = Nx_array.Layout
module P = Nx_kernel.Prog
module E = Nx_kernel.Prog.E
module Prim = Nx.Prim

(* Attention's derivative

   At [(q, k, v)] with the call's [o] and [lse], a pair's weight is [p = exp (x
   - lse)], [x] its score as the pair program rewrites [s = scale · q·k], and [p
   = 0] where it is hidden; [κ] is [1] where the program's output 2 keeps a pair
   and [0] where it drops one. Along tangents, [ẋ] is the program's tangent at
   [(s, ṡ = scale (q̇·k + q·k̇))] and the loads' tangents:

     l̇se = Σ_j p ẋ                ȯ = Σ_j κ p ẋ v - l̇se o + Σ_j κ p v̇

   and its transpose, from cotangents [ō] and [l̄se]:

     δ = ō·o - l̄se                dP = κ ō·v_j
     s̄ = p (dP - δ)               the program's transpose of [s̄] gives each
                                  read's: [r̄] of [s], [c̄] of each load
     q̄ = scale Σ_j r̄ k_j          k̄_j = scale Σ_i r̄ q_i     v̄_j = Σ_i κ p ō_i

   summed over a group's heads for the keys and values, and into the pools
   through the table where paged. A row whose [lse] is [-∞] has no visible
   pair: its weights, and so its cotangents, are zeros. These defaults
   compute it as contractions and maps of the whole pair loop. *)

type spec = {
  prog : P.t;
  scale : float;
  paged : bool;
  rows : bool;
  lengths : bool;
  starts : bool;
  tracked : bool array;
  tangents : bool array;
}

type eval = { eval : 'r. 'r Prim.t -> 'r } [@@unboxed]

let ia = Iarray.of_array
let contiguous s = L.contiguous (ia s)

(* [x] moved: reshaped, broadcast or its axes permuted. *)
let reshape e s x = e.eval (Move (Reshape (ia s), x))
let broadcast e s x = e.eval (Move (Broadcast (ia s), x))
let permute e p x = e.eval (Move (Permute (ia p), x))
let plain (type d) (loads : d Prim.any list) =
  ia (Array.of_list (List.map (fun (Prim.Any x) -> Prim.Plain x) loads))

(* The program [prog]'s one output, of [dt], over [loads]. *)
let map1 (type v s d) e (dt : (v, s) D.t) shape (prog : P.t)
    (loads : d Prim.any list) : (v, s, d) Nx.t =
  fst
    (e.eval
       (Map
          {
            layout = contiguous shape;
            prog;
            outs = Prim.[ dt ];
            loads = plain loads;
            at = None;
          }))

(* Programs and patterns made once per domain, by what they depend on: a
   derivative's call otherwise builds and parses them each time. *)
let programs : (string * int * string list, P.t) Hashtbl.t Domain.DLS.key =
  Domain.DLS.new_key (fun () -> Hashtbl.create 16)

let patterns : (int * string, Nx.Pattern.t) Hashtbl.t Domain.DLS.key =
  Domain.DLS.new_key (fun () -> Hashtbl.create 16)

(* The map of the expression [out ()] over [loads], into [dt]; [name] with
   the loads' dtypes and the rank names the expression. *)
let map (type v s d) e ~name (dt : (v, s) D.t) shape (loads : d Prim.any list)
    (out : unit -> (v, s) E.t) : (v, s, d) Nx.t =
  let ins = List.map (fun (Prim.Any x) -> D.Any (Nx.dtype x)) loads in
  let key =
    (name, Array.length shape, List.map (fun (D.Any d) -> D.name d) ins)
  in
  let tbl = Domain.DLS.get programs in
  let prog =
    match Hashtbl.find_opt tbl key with
    | Some p -> p
    | None ->
        let p = P.of_exprs ~ins:(ia (Array.of_list ins)) [| E.any (out ()) |] in
        Hashtbl.add tbl key p;
        p
  in
  map1 e dt shape prog loads

(* [x] with [ones] axes of one element after its own, broadcast to [s]. *)
let spread e ~ones s x =
  broadcast e s (reshape e (Array.append (Nx.shape x) (Array.make ones 1)) x)

(* Each key's position in its pool flattened as [[hk; pages · page; d]], or
   [-1] where its table entry is outside [[0, pages)]: [[lead…; tk]]. *)
let positions e ~pages ~page (table : 'd Nx.int64_t) =
  let s = Nx.shape table in
  let r = Array.length s in
  let lead = Array.sub s 0 (r - 1) and max_pages = s.(r - 1) in
  let t = Array.append lead [| max_pages; page |] in
  let x = spread e ~ones:1 t table in
  let y =
    map e ~name:(Printf.sprintf "positions %d %d" pages page) D.Int64 t
      [ Prim.Any x ] (fun () -> E.(
        let x = input 0 D.Int64 in
        let i64 n = const D.Int64 (Int64.of_int n) in
        where
          (i64 0 <= x && x < i64 pages)
          ((x * i64 page) + coord r)
          (i64 (-1))))
  in
  reshape e (Array.append lead [| max_pages * page |]) y

(* [table] read by [rows], as the call reads it: row [b] is [table]'s row
   [rows[b]], or [-1] throughout where [rows[b]] is outside [[0, n)], so that
   its lead index sees no key. *)
let by_rows (table : 'd Nx.int64_t) (rows : 'd Nx.int64_t) =
  let n = Int64.of_int (Nx.dim 0 table) in
  let named = Nx.logical_and (Nx.greater_equal_s rows 0L) (Nx.less_s rows n) in
  let picked = Nx.take ~axis:0 rows table in
  Nx.where
    (Nx.unsqueeze ~axes:[ Nx.ndim rows ] named)
    picked
    (Nx.full_like picked (-1L))

(* The pool [[pages; hk; page; d]] read at [positions], [[lead…; tk]]:
   [[lead…; hk; tk; d]], zero at a position of [-1]. *)
let paged_read e (positions : 'd Nx.int64_t) (pool : ('v, 's, 'd) Nx.t) =
  let r = Nx.ndim positions in
  let lead = Array.sub (Nx.shape positions) 0 (r - 1) in
  let tk = Nx.dim (-1) positions in
  let pages = Nx.dim 0 pool and hk = Nx.dim 1 pool in
  let page = Nx.dim 2 pool and d = Nx.dim 3 pool in
  let flat =
    reshape e [| hk; pages * page; d |] (permute e [| 1; 0; 2; 3 |] pool)
  in
  let units = Array.map (fun _ -> 1) lead in
  let x =
    broadcast e
      (Array.append lead [| hk; pages * page; d |])
      (reshape e (Array.append units [| hk; pages * page; d |]) flat)
  in
  let idx =
    broadcast e
      (Array.append lead [| hk; tk; d |])
      (reshape e (Array.append lead [| 1; tk; 1 |]) positions)
  in
  e.eval (Gather { axis = r; idx; x })

(* The transpose of [paged_read] into [pool]'s shape: each key row's
   cotangent in [y], [[lead…; hk; tk; d]], added into the pool's row its
   position names, summed over the lead indices; a key of position [-1]
   adds nothing. *)
let paged_write e (positions : 'd Nx.int64_t) (pool : ('v, 's, 'd) Nx.t)
    (y : ('v, 's, 'd) Nx.t) =
  let r = Nx.ndim positions in
  let lead = Array.sub (Nx.shape positions) 0 (r - 1) in
  let tk = Nx.dim (-1) positions in
  let pages = Nx.dim 0 pool and hk = Nx.dim 1 pool in
  let page = Nx.dim 2 pool and d = Nx.dim 3 pool in
  let s = Array.append lead [| hk; tk; d |] in
  let p =
    broadcast e s (reshape e (Array.append lead [| 1; tk; 1 |]) positions)
  in
  let dt = Nx.dtype y in
  let idx =
    map e ~name:"clamped" D.Int64 s [ Prim.Any p ] (fun () ->
        E.(maximum (input 0 D.Int64) (const D.Int64 0L)))
  in
  let updates =
    map e ~name:"read" dt s [ Prim.Any y; Prim.Any p ] (fun () -> E.(
        where
          (input 1 D.Int64 < const D.Int64 0L)
          (const dt (D.zero dt)) (input 0 dt)))
  in
  let into =
    Nx.copy
      (Nx.broadcast_to
         (Array.append lead [| hk; pages * page; d |])
         (Nx.scalar_like y (D.zero dt)))
  in
  let summed =
    e.eval
      (Scatter
         { combine = Add; unique = false; axis = r; idx; updates; into })
  in
  let summed =
    if Array.length lead = 0 then summed
    else Nx.sum ~axes:(List.init (Array.length lead) Fun.id) summed
  in
  permute e [| 1; 0; 2; 3 |] (reshape e [| hk; pages; page; d |] summed)

(* The programs a call's derivative runs, made once per pair program and marked
   loads: its visibility, its score and its keep alone; the score's tangent,
   over the pair program's operands then the tangents of its operand 0 and of
   each marked load; and that tangent's transpose's outputs, one program per
   tangent operand that receives a cotangent, over the pair program's operands
   then the score's cotangent. *)
type plan = {
  visible : P.t;
  score : P.t;
  keep : P.t;
  tangent : P.t option;
  reads : P.t option array;  (** Operand 0's, then each marked load's. *)
}

let plans : plan Memo.t = Memo.create ()

let make_plan (prog : P.t) tangents =
  let n = Iarray.length prog.ins in
  let one k (p : P.t) = P.pick [| k |] p in
  let marked = Array.init n (fun i -> i = 0 || tangents.(i - 1)) in
  let d = Scalar.derivative prog ~tangents:marked ~extra:[||] in
  let tangent =
    match Scalar.tangent d 1 with
    | Some t -> Some (Scalar.program d ~outs:[| t |])
    | None -> None
  in
  let count = Array.fold_left (fun c t -> if t then c + 1 else c) 1 tangents in
  let reads =
    match tangent with
    | None -> Array.make count None
    | Some tp ->
        let m = Iarray.length tp.ins in
        let acc = P.dtype prog (Iarray.get prog.outs 1) in
        let linear = Array.init m (fun i -> i >= n) in
        let given, tr, got =
          Scalar.transpose tp ~linear ~cts:[| (0, acc) |]
        in
        let next = ref 0 in
        Array.init (m - n) (fun i ->
            match tr with
            | Some tr when got.(n + i) ->
                let k = !next in
                incr next;
                Some (one k tr)
            | _ when List.mem_assoc (n + i) given ->
                let ins = Iarray.append prog.ins [| acc |] in
                Some (P.v ~ins [| In n |] ~outs:[| 0 |])
            | _ -> None)
  in
  {
    visible = one 0 prog;
    score = one 1 prog;
    keep = one 2 prog;
    tangent;
    reads;
  }

let plan spec =
  let n = Iarray.length spec.prog.ins in
  if not (Memo.fits n) then make_plan spec.prog spec.tangents
  else
    let mask = ref 1 in
    Array.iteri (fun i t -> if t then mask := !mask lor (1 lsl (i + 1))) spec.tangents;
    Memo.plain plans spec.prog !mask ~make:(fun k ->
        make_plan k.prog (Array.sub (Memo.operands k) 1 (n - 1)))

let score_transpose spec = (plan spec).reads.(0)

(* The pieces both directions read *)

type ('v, 's, 'a, 'd) pieces = {
  lead : int;  (** The number of lead axes. *)
  f : int array;  (** The pair loop's shape. *)
  shape : int array -> int array;
      (** [[lead…]] followed by the given extents. *)
  k : ('v, 's, 'd) Nx.t;  (** Dense. *)
  v : ('v, 's, 'd) Nx.t;
  positions : 'd Nx.int64_t option;
  s : (float, 'a, 'd) Nx.t;  (** Scaled scores. *)
  seen : (bool, D.bool_elt, 'd) Nx.t;
  kept : (bool, D.bool_elt, 'd) Nx.t;  (** The program's output 2. *)
  lse : (float, 'a, 'd) Nx.t;
  p : (float, 'a, 'd) Nx.t;  (** Weights, [0] where hidden. *)
  pk : (float, 'a, 'd) Nx.t;  (** Weights, [0] where hidden or dropped. *)
}

(* [contract acc spec a b] in [acc], [#] in [spec] standing for the lead
   axes' names. *)
let contract (type a v s w r d) (acc : (float, a) D.t) ~lead spec
    (a : (v, s, d) Nx.t) (b : (w, r, d) Nx.t) =
  let tbl = Domain.DLS.get patterns in
  let pattern =
    match Hashtbl.find_opt tbl (lead, spec) with
    | Some p -> p
    | None ->
        let l = String.concat " " (List.init lead (Printf.sprintf "z%d")) in
        let text =
          String.concat ""
            (List.map
               (fun c -> if c = '#' then l else String.make 1 c)
               (List.of_seq (String.to_seq spec)))
        in
        let p = Nx.Pattern.v text in
        Hashtbl.add tbl (lead, spec) p;
        p
  in
  Nx.contract acc pattern a b

(* [x], [[lead…; hq; tq; d]], as [[lead…; hk; g; tq; d]]. *)
let grouped e pc ~hk x =
  let s = Nx.shape x in
  let r = Array.length s in
  let hq = s.(r - 3) in
  reshape e (pc.shape [| hk; hq / hk; s.(r - 2); s.(r - 1) |]) x

(* [x], [[lead…; hk; tk; d]], zero at each key outside its lead index's [[start,
   length)]: a value outside a row's span is never read, a NaN there
   included. *)
let within (type v s d) e ~(starts : d Nx.int64_t option)
    (lengths : d Nx.int64_t option) (x : (v, s, d) Nx.t) : (v, s, d) Nx.t =
  match (lengths, starts) with
  | None, None -> x
  | _ ->
      let sx = Nx.shape x in
      let key = Array.length sx - 2 in
      let dt = Nx.dtype x in
      let bound = function
        | Some b -> [ Prim.Any (spread e ~ones:3 sx b) ]
        | None -> []
      in
      let name =
        Printf.sprintf "within %b %b" (Option.is_some lengths)
          (Option.is_some starts)
      in
      let at = 1 + Option.fold ~none:0 ~some:(fun _ -> 1) lengths in
      map e ~name dt sx
        ((Prim.Any x :: bound lengths) @ bound starts)
        (fun () ->
          E.(
            let before () = coord key < input 1 D.Int64 in
            let after () = input at D.Int64 <= coord key in
            let ok =
              match (lengths, starts) with
              | Some _, Some _ -> before () && after ()
              | Some _, None -> before ()
              | None, _ -> after ()
            in
            where ok (input 0 dt) (const dt (D.zero dt))))

(* The pieces at the [lse] of the pairs [seen] and the program's scores
   [score]. *)
let pieces (type v s a d) e spec ~(acc : (float, a) D.t) (q : (v, s, d) Nx.t)
    (kv : (v, s, d) Nx.kv) (lengths : d Nx.int64_t option)
    (starts : d Nx.int64_t option) (loads : d Prim.any list)
    (lse :
      seen:(bool, D.bool_elt, d) Nx.t ->
      score:(float, a, d) Nx.t ->
      (float, a, d) Nx.t) : (v, s, a, d) pieces =
  let r = Nx.ndim q in
  let l = r - 3 in
  let lead = Array.sub (Nx.shape q) 0 l in
  let hq = Nx.dim (-3) q and tq = Nx.dim (-2) q in
  let shape tail = Array.append lead tail in
  let k, v, positions =
    match kv with
    | Dense { k; v } -> (k, v, None)
    | Paged { k; v; table; rows } ->
        let table =
          match rows with None -> table | Some rows -> by_rows table rows
        in
        let p = positions e ~pages:(Nx.dim 0 k) ~page:(Nx.dim 2 k) table in
        (paged_read e p k, paged_read e p v, Some p)
  in
  let hk = Nx.dim (-3) k and tk = Nx.dim (-2) k in
  let k = within e ~starts lengths k and v = within e ~starts lengths v in
  let f = shape [| hq; tq; tk |] in
  let gq = reshape e (shape [| hk; hq / hk; tq; Nx.dim (-1) q |]) q in
  let s = reshape e f (contract acc ~lead:l "# h g i d, # h j d -> # h g i j | d" gq k) in
  let s = Nx.mul s (Nx.scalar_like s spec.scale) in
  let pl = plan spec in
  let visible = map1 e D.Bool f pl.visible (Prim.Any s :: loads) in
  let score = map1 e acc f pl.score (Prim.Any s :: loads) in
  let kept = map1 e D.Bool f pl.keep (Prim.Any s :: loads) in
  (* A pair is seen where its key is in the row's [[start, length)] and its
     table entry is in range. A key before the start is zeroed ([within]), so it
     scores [0], not [-∞]: unseen, it would take weight [exp (-lse)]. *)
  let bound = function
    | Some b -> [ Prim.Any (spread e ~ones:3 f b) ]
    | None -> []
  in
  let extra =
    bound lengths @ bound starts
    @
    match positions with
    | Some p -> [ Prim.Any (broadcast e f (reshape e (shape [| 1; 1; tk |]) p)) ]
    | None -> []
  in
  let key = r - 1 in
  let present = Option.fold ~none:0 ~some:(fun _ -> 1) in
  let at_start = 1 + present lengths in
  let at = at_start + present starts in
  let seen =
    map e
      ~name:
        (Printf.sprintf "seen %b %b %b" (Option.is_some lengths)
           (Option.is_some starts) (Option.is_some positions))
      D.Bool f
      (Prim.Any visible :: extra)
      (fun () ->
        E.(
          let seen = input 0 D.Bool in
          let seen =
            match lengths with
            | Some _ -> seen && coord key < input 1 D.Int64
            | None -> seen
          in
          let seen =
            match starts with
            | Some _ -> seen && input at_start D.Int64 <= coord key
            | None -> seen
          in
          match positions with
          | Some _ -> seen && const D.Int64 0L <= input at D.Int64
          | None -> seen))
  in
  let lse = lse ~seen ~score in
  let row = spread e ~ones:1 f lse in
  let p =
    map e ~name:"weight" acc f
      [ Prim.Any seen; Prim.Any score; Prim.Any row ] (fun () -> E.(
        let row = input 2 acc in
        where (input 0 D.Bool)
          (where
             (row = const acc Float.neg_infinity)
             (const acc 0.)
             (exp (input 1 acc - row)))
          (const acc 0.)))
  in
  let pk =
    map e ~name:"kept weight" acc f [ Prim.Any kept; Prim.Any p ] (fun () ->
        E.(where (input 0 D.Bool) (input 1 acc) (const acc 0.)))
  in
  { lead = l; f; shape; k; v; positions; s; seen; kept; lse; p; pk }

(* The pieces at the call's [lse]. *)
let given e spec ~acc q kv lengths starts loads lse =
  pieces e spec ~acc q kv lengths starts loads (fun ~seen:_ ~score:_ -> lse)

(* [x] where the pair is seen, [0] elsewhere: a hidden pair's NaN never
   counts. *)
let where_seen e pc x =
  let dt = Nx.dtype x in
  map e ~name:"seen only" dt pc.f
    [ Prim.Any pc.seen; Prim.Any x ] (fun () -> E.(where (input 0 D.Bool) (input 1 dt) (const dt (D.zero dt))))

(* [x] where the pair is kept, [0] elsewhere. *)
let where_kept e pc x =
  let dt = Nx.dtype x in
  map e ~name:"kept only" dt pc.f [ Prim.Any pc.kept; Prim.Any x ] (fun () ->
      E.(where (input 0 D.Bool) (input 1 dt) (const dt (D.zero dt))))

let tangent (type v s w r a d) e spec ~(acc : (float, a) D.t)
    (q : (v, s, d) Nx.t) (kv : (v, s, d) Nx.kv) lengths starts
    (loads : d Prim.any list) (o : (w, r, d) Nx.t) (lse : (float, a, d) Nx.t)
    (dq : (v, s, d) Nx.t option) (dk : (v, s, d) Nx.t option)
    (dv : (v, s, d) Nx.t option) (dloads : d Prim.any list) :
    (w, r, d) Nx.t * (float, a, d) Nx.t =
  let pc = given e spec ~acc q kv lengths starts loads lse in
  let l = pc.lead in
  let hk = Nx.dim (-3) pc.k in
  (* A key's or value's tangent read as the keys are; one the call does not
     track is zero, and each term it would enter is dropped. *)
  let keys x =
    let x = match pc.positions with Some p -> paged_read e p x | None -> x in
    within e ~starts lengths x
  in
  let dk = Option.map keys dk and dv = Option.map keys dv in
  let raw a b =
    reshape e pc.f
      (contract acc ~lead:l "# h g i d, # h j d -> # h g i j | d" (grouped e pc ~hk a) b)
  in
  let ds =
    match (dq, dk) with
    | Some dq, Some dk -> Some (Nx.add (raw dq pc.k) (raw q dk))
    | Some dq, None -> Some (raw dq pc.k)
    | None, Some dk -> Some (raw q dk)
    | None, None -> None
  in
  let prod a b =
    let y =
      contract acc ~lead:l "# h g i j, # h j c -> # h g i c | j"
        (grouped e pc ~hk a) b
    in
    reshape e (Nx.shape o) y
  in
  (* The score's tangent, where the query, the keys or a load moves it: its
     terms of [l̇se] and [ȯ]. *)
  let scored =
    if Option.is_none ds && dloads = [] then None
    else
      let ds =
        match ds with
        | Some ds -> Nx.mul ds (Nx.scalar_like ds spec.scale)
        | None -> Nx.zeros_like pc.s
      in
      let dx =
        match (plan spec).tangent with
        | None -> Nx.zeros_like pc.s
        | Some tp ->
            map1 e acc pc.f tp
              ((Prim.Any pc.s :: loads) @ (Prim.Any ds :: dloads))
      in
      let t = where_seen e pc (Nx.mul pc.p dx) in
      let dlse = Nx.sum ~axes:[ l + 2 ] t in
      let os = Nx.shape o in
      let dlse_o = Nx.mul (spread e ~ones:1 os dlse) (Nx.cast acc o) in
      Some (Nx.sub (prod (where_kept e pc t) pc.v) dlse_o, dlse)
  in
  let dout =
    match (scored, dv) with
    | Some (d, _), Some dv -> Nx.add d (prod pc.pk dv)
    | Some (d, _), None -> d
    | None, Some dv -> prod pc.pk dv
    | None, None -> Nx.zeros_like (Nx.cast acc o)
  in
  let dlse = match scored with Some (_, d) -> d | None -> Nx.zeros_like lse in
  (Nx.cast (Nx.dtype o) dout, dlse)

let cotangent (type v s w r a d) e spec ~(acc : (float, a) D.t)
    (q : (v, s, d) Nx.t) (kv : (v, s, d) Nx.kv) lengths starts
    (loads : d Prim.any list) (o : (w, r, d) Nx.t) (lse : (float, a, d) Nx.t)
    (bo : (w, r, d) Nx.t) (blse : (float, a, d) Nx.t) =
  let pc = given e spec ~acc q kv lengths starts loads lse in
  let l = pc.lead in
  let hk = Nx.dim (-3) pc.k in
  let vt = Nx.dtype q in
  let bo = Nx.cast acc bo in
  (* The program's transpose: the score's cotangent [ds] read back to the
     operands its tangent was computed from: operand 0, then each marked load.
     Only the query's, the keys' and the loads' cotangents read it. *)
  let reads =
    lazy
      (let o = Nx.cast acc o in
       let delta = Nx.sub (Nx.sum ~axes:[ l + 2 ] (Nx.mul bo o)) blse in
       let dp =
         reshape e pc.f
           (contract acc ~lead:l "# h g i c, # h j c -> # h g i j | c"
              (grouped e pc ~hk bo) pc.v)
       in
       let ds =
         where_seen e pc
           (Nx.mul pc.p
              (Nx.sub (where_kept e pc dp) (spread e ~ones:1 pc.f delta)))
       in
       Array.map
         (Option.map (fun one ->
              where_seen e pc
                (map1 e acc pc.f one
                   ((Prim.Any pc.s :: loads) @ [ Prim.Any ds ]))))
         (plan spec).reads)
  in
  let zero () = Nx.zeros_like pc.s in
  let gr =
    lazy
      (let bs = Option.value (Lazy.force reads).(0) ~default:(zero ()) in
       let rbar = Nx.mul bs (Nx.scalar_like bs spec.scale) in
       grouped e pc ~hk rbar)
  in
  (* An operand's cotangent where it is tracked; the keys' and values' written
     back to the pools where paged. *)
  let back x b =
    match pc.positions with
    | Some p -> paged_write e p x (Nx.cast vt b)
    | None -> Nx.cast vt b
  in
  let k, v = match kv with Dense { k; v } | Paged { k; v; _ } -> (k, v) in
  let bq =
    if not spec.tracked.(0) then None
    else
      let c =
        contract acc ~lead:l "# h g i j, # h j d -> # h g i d | j"
          (Lazy.force gr) pc.k
      in
      Some (Nx.cast vt (reshape e (Nx.shape q) c))
  in
  let bk =
    if not spec.tracked.(1) then None
    else
      Some
        (back k
           (contract acc ~lead:l "# h g i j, # h g i d -> # h j d | g i"
              (Lazy.force gr) (grouped e pc ~hk q)))
  in
  let bv =
    if not spec.tracked.(2) then None
    else
      Some
        (back v
           (contract acc ~lead:l "# h g i j, # h g i c -> # h j c | g i"
              (grouped e pc ~hk pc.pk) (grouped e pc ~hk bo)))
  in
  let next = ref 1 in
  let bloads =
    List.filter_map Fun.id
      (List.mapi
         (fun i (Prim.Any x) ->
           if not spec.tangents.(i) then None
           else begin
             let c =
               Option.value (Lazy.force reads).(!next) ~default:(zero ())
             in
             incr next;
             Some (Prim.Any (Nx.cast (Nx.dtype x) c))
           end)
         loads)
  in
  (bq, bk, bv, bloads)

(* The call

   Its default, of a call of a row, a key and a key head: [lse = m + log Σ_j
   exp (x_j - m)] over the seen pairs, [m] their greatest score, [-∞] where
   none is seen, then [o = Σ_j κ p v] of the pieces at that [lse]. *)

let all_pairs (type v s w r a d) e ~prog ~scale ~(acc : (float, a) D.t)
    ~(out : (w, r) D.t) (q : (v, s, d) Nx.t) (kv : (v, s, d) Nx.kv) lengths
    starts (loads : d Prim.any list) : (w, r, d) Nx.t * (float, a, d) Nx.t =
  let rows = Array.sub (Nx.shape q) 0 (Nx.ndim q - 1) in
  let paged, by_rows, v =
    match kv with
    | Dense { v; _ } -> (false, false, v)
    | Paged { v; rows; _ } -> (true, Option.is_some rows, v)
  in
  let o_shape = Array.append rows [| Nx.dim (-1) v |] in
  let spec =
    {
      prog;
      scale;
      paged;
      rows = by_rows;
      lengths = Option.is_some lengths;
      starts = Option.is_some starts;
      tracked = [| false; false; false |];
      tangents = Array.make (List.length loads) false;
    }
  in
  let lse ~seen ~score =
    let f = Nx.shape score in
    let key = Array.length f - 1 in
    let ninf = Float.neg_infinity in
    let x =
      map e ~name:"seen score" acc f [ Prim.Any seen; Prim.Any score ]
        (fun () -> E.(where (input 0 D.Bool) (input 1 acc) (const acc ninf)))
    in
    let m = Nx.max ~axes:[ key ] x in
    let w =
      map e ~name:"shifted" acc f
        [ Prim.Any x; Prim.Any (spread e ~ones:1 f m) ]
        (fun () ->
          E.(
            let m = input 1 acc in
            where (m = const acc ninf) (const acc 0.) (exp (input 0 acc - m))))
    in
    let l = Nx.sum ~axes:[ key ] w in
    map e ~name:"lse" acc rows [ Prim.Any m; Prim.Any l ] (fun () ->
        E.(
          let m = input 0 acc in
          where (m = const acc ninf) m (m + log (input 1 acc))))
  in
  let pc = pieces e spec ~acc q kv lengths starts loads lse in
  let o =
    contract acc ~lead:pc.lead "# h g i j, # h j c -> # h g i c | j"
      (grouped e pc ~hk:(Nx.dim (-3) pc.k) pc.pk)
      pc.v
  in
  (Nx.cast out (reshape e o_shape o), pc.lse)

(* Blocks of rows

   Where the program hides pairs by their positions alone, as a causal mask or
   a window does, a dense call's query rows split into blocks of at least
   [block_rows], at most [most_blocks] of them, each computed by {!all_pairs}
   against the keys its rows may see: under a causal mask, block [t] of [n]
   reads [(t + 1) / n] of the keys. The keys split into as many blocks, and a
   block of keys is hidden from a block of rows where the program's output 0
   ranges over [false] alone on their box ({!P.ranges}), each load at its
   dtype's whole range: a mask that reads a load, as one by the lengths, hides
   no block. *)

let block_rows = 64
let most_blocks = 8

(* The keys [[lo, hi)] each of [n] blocks of rows may see of the pair loop
   [f], for [prog] over operands of dtypes [ins]; [[0, 1)] for a block that
   sees none. *)
let spans e prog ~ins f n =
  let rank = Array.length f in
  let cut len i = i * len / n in
  let boxes = n * n in
  let tq = f.(rank - 2) and tk = f.(rank - 1) in
  let bounds (D.Any dt) =
    let lo, hi =
      if D.is D.Float dt || D.is D.Complex dt then (D.zero dt, D.zero dt)
      else (D.min_value dt, D.max_value dt)
    in
    let at v = Prim.Any (Nx.full dt [| boxes |] v) in
    [ at lo; at hi ]
  in
  let box lo hi =
    let at f = Nx.init D.Int64 [| boxes |] (fun b -> Int64.of_int (f b.(0))) in
    [ Prim.Any (at lo); Prim.Any (at hi) ]
  in
  let coords =
    List.concat
      (List.init (rank - 2) (fun a -> box (fun _ -> 0) (fun _ -> f.(a) - 1)))
    @ box (fun b -> cut tq (b / n)) (fun b -> cut tq ((b / n) + 1) - 1)
    @ box (fun b -> cut tk (b mod n)) (fun b -> cut tk ((b mod n) + 1) - 1)
  in
  let greatest = P.pick [| 1 |] (P.ranges ~axes:rank ~out:0 prog) in
  let shown =
    Nx.to_array
      (map1 e D.Bool [| boxes |] greatest (List.concat_map bounds ins @ coords))
  in
  Array.init n (fun t ->
      let seen j = shown.((t * n) + j) in
      match List.filter seen (List.init n Fun.id) with
      | [] -> (0, 1)
      | j :: _ as js -> (cut tk j, cut tk (List.fold_left max j js + 1)))

type blocks = (int * int) array option

let blocks (type r) (op : r Prim.t) : blocks =
  match op with
  | Attention { prog; acc; q; kv = Dense { k; _ }; loads; _ } ->
      let r = Nx.ndim q and tq = Nx.dim (-2) q and tk = Nx.dim (-2) k in
      let n = min most_blocks (tq / block_rows) in
      if n < 2 then None
      else
        let e = { eval = (fun op -> Prim.eval ~by:"Attention.blocks" op) } in
        let f = Array.append (Array.sub (Nx.shape q) 0 (r - 1)) [| tk |] in
        let ins =
          D.Any acc
          :: List.map
               (fun (Prim.Any x) -> D.Any (Nx.dtype x))
               (Iarray.to_list loads)
        in
        let sp = spans e prog ~ins f n in
        if Array.for_all (fun (lo, hi) -> lo = 0 && hi = tk) sp then None
        else Some sp
  | Attention _ -> None
  | _ -> invalid_arg ("Attention.blocks: " ^ Prim.name op)

let forward_of (type v s w r a d) blocks ~prog ~scale ~(acc : (float, a) D.t)
    ~(out : (w, r) D.t) (q : (v, s, d) Nx.t) (kv : (v, s, d) Nx.kv) lengths
    starts (loads : d Prim.any list) : (w, r, d) Nx.t * (float, a, d) Nx.t =
  let e = { eval = (fun op -> Prim.eval ~by:"Nx.attention" op) } in
  match (kv, blocks) with
  | Dense { k; v }, Some sp ->
      let r = Nx.ndim q and tq = Nx.dim (-2) q in
      let tk = Int64.of_int (Nx.dim (-2) k) in
      let n = Array.length sp in
      let ins =
        D.Any acc :: List.map (fun (Prim.Any x) -> D.Any (Nx.dtype x)) loads
      in
      let cut ax lo hi x =
        let at a = if a = ax then Nx.R (lo, hi) else Nx.A in
        Nx.slice (List.init (ax + 1) at) x
      in
      let block t (lo, hi) =
        let r0 = t * tq / n and r1 = (t + 1) * tq / n in
        let rows x = cut (r - 2) r0 r1 x and keys x = cut (r - 2) lo hi x in
        (* A start or a length clamped into [[0, tk]], as nx reads it, then
           counted from the block's first key. *)
        let shift =
          Option.map (fun b ->
              Nx.sub_s (Nx.clamp ~min:0L ~max:tk b) (Int64.of_int lo))
        in
        let at a d = E.(any (coord a + const D.Int64 (Int64.of_int d))) in
        let prog =
          P.subst ~ins:(Iarray.of_list ins)
            (function
              | P.Coord a when a = r - 2 -> Some (at a r0)
              | P.Coord a when a = r - 1 -> Some (at a lo)
              | _ -> None)
            prog
        in
        let load (Prim.Any x) = Prim.Any (cut (r - 1) lo hi (rows x)) in
        all_pairs e ~prog ~scale ~acc ~out (rows q)
          (Dense { k = keys k; v = keys v })
          (shift lengths) (shift starts) (List.map load loads)
      in
      let os, lses = List.split (List.mapi block (Array.to_list sp)) in
      (Nx.concatenate ~axis:(r - 2) os, Nx.concatenate ~axis:(r - 2) lses)
  | _ -> all_pairs e ~prog ~scale ~acc ~out q kv lengths starts loads

let forward (type r) blocks (op : r Prim.t) : r =
  match op with
  | Attention { prog; scale; acc; out; q; kv; lengths; starts; loads } ->
      forward_of blocks ~prog ~scale ~acc ~out q kv lengths starts
        (Iarray.to_list loads)
  | _ -> invalid_arg ("Attention.forward: " ^ Prim.name op)

let like (type v s d) set (dt : (v, s) D.t) (Prim.Any x : d Prim.any) :
    (v, s, d) Nx.t =
  match Nx.Prim.coerce dt set x with
  | Some y -> y
  | None -> invalid_arg "Rune: an operand of attention's derivative"

(* The derivative over the whole pair loop of [q] and [kv]. *)
let whole (type d) e spec ~transposed q (kv : (_, _, d) Nx.kv) lengths starts
    loads (Prim.Any o : d Prim.any) (Prim.Any lse : d Prim.any)
    (args : d Prim.any array) : d Prim.any array =
  let set = Nx.Placement.devices (Nx.placement q) in
  let vt = Nx.dtype q in
  match D.kind (Nx.dtype lse) with
  | Float when not transposed ->
      let acc = Nx.dtype lse in
      (* The tangents of the tracked of the query, keys and values, in order,
         then the loads'. *)
      let at = ref 0 in
      let tangent_of i =
        if not spec.tracked.(i) then None
        else begin
          let x = like set vt args.(!at) in
          incr at;
          Some x
        end
      in
      let dq = tangent_of 0 in
      let dk = tangent_of 1 in
      let dv = tangent_of 2 in
      let dloads =
        Array.to_list (Array.sub args !at (Array.length args - !at))
      in
      let o', l' =
        tangent e spec ~acc q kv lengths starts loads o lse dq dk dv dloads
      in
      [| Prim.Any o'; Prim.Any l' |]
  | Float ->
      let acc = Nx.dtype lse in
      let bo = like set (Nx.dtype o) args.(0) and bl = like set acc args.(1) in
      let bq, bk, bv, bloads =
        cotangent e spec ~acc q kv lengths starts loads o lse bo bl
      in
      let any = Option.map (fun x -> Prim.Any x) in
      Array.of_list (List.filter_map Fun.id [ any bq; any bk; any bv ] @ bloads)
  | _ -> invalid_arg "Rune: attention's lse is not a float"

(* Lengths read on the host

   A lead index's pairs past its length are hidden, so the derivative needs
   none of them. With the lengths read, it computes over groups of lead
   indices, each over the keys before its longest length: a length rounded
   up to a power of two, then to whole pages, at most [tk]. A group's
   operands are the lead indices' rows and their first keys, its lead
   [[n; 1; …]] so that the pair loop keeps its rank, which the pair
   program's coordinates count from. One assembly per result joins the
   groups' results, writing each element once: each run of consecutive
   lead indices of one group at its place, and zeros, a hidden key's
   cotangent, past the group's keys. A pool is the sum of the groups'. So
   a row of [n] keys computes over at most [max (2n) page] of them, in at
   most [⌈log₂ tk⌉ + 2] groups. *)

(* The keys of [kv] and the keys of a page, [1] for dense keys. *)
let extent (type d) (kv : (_, _, d) Nx.kv) =
  match kv with
  | Dense { k; _ } -> (Nx.dim (-2) k, 1)
  (* The table's last axis, whether or not rows read it. *)
  | Paged { k; v = _; table; rows = _ } ->
      (Nx.dim (-1) table * Nx.dim 2 k, Nx.dim 2 k)

(* Each group's keys and its lead indices, in order, the keys ascending,
   from lengths within [[0, tk]]. *)
let groups ~tk ~page lens =
  let cut l =
    let rec up c = if c >= l then c else up (2 * c) in
    if l = 0 then 0 else min tk ((up 1 + page - 1) / page * page)
  in
  let cuts = Array.map cut lens in
  let all = List.init (Array.length lens) Fun.id in
  List.map
    (fun c -> (c, List.filter (fun b -> cuts.(b) = c) all))
    (List.sort_uniq compare (Array.to_list cuts))

(* A function of every array of brand ['d]. *)
type 'd each = { f : 'v 's. ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t }
[@@unboxed]

let any (type d) (g : d each) (Prim.Any x : d Prim.any) = Prim.Any (g.f x)

(* What a result is, for joining a group's: by lead index, by lead index
   with keys along an axis, or a pool every group adds into. *)
type part = Rows | Keys of int | Pool

let cut (type d) e spec ~transposed ~lens q (kv : (_, _, d) Nx.kv) lengths
    starts loads o lse (args : d Prim.any array) =
  let l = Nx.ndim q - 3 in
  let lead = Array.sub (Nx.shape q) 0 l in
  let b = Array.length lens in
  let tk, page = extent kv in
  let gs = groups ~tk ~page lens in
  let set = Nx.Placement.devices (Nx.placement q) in
  (* Which of the query ([0]), keys ([1]) and values ([2]) each of the first
     tangents or cotangents is: those the call tracks. *)
  let tracked =
    Array.of_list (List.filter (Array.get spec.tracked) [ 0; 1; 2 ])
  in
  let m = Array.length tracked in
  let tail x = Array.sub (Nx.shape x) l (Nx.ndim x - l) in
  let indices x = Array.fold_left ( * ) 1 (Array.sub (Nx.shape x) 0 l) in
  let one (c, idx) =
    let n = List.length idx in
    (* [x]'s rows of the group's lead indices, of lead [[n; 1; …]]. *)
    let rows x =
      if n = b then x
      else
        let rest = tail x in
        let y = Nx.slice [ L idx ] (Nx.reshape (Array.append [| b |] rest) x) in
        Nx.reshape (Array.concat [ [| n |]; Array.make (l - 1) 1; rest ]) y
    in
    (* [x]'s first [c] entries along its axis [ax]: a view. *)
    let first c ax x =
      Nx.slice (List.init ax (fun _ -> Nx.A) @ [ Nx.R (0, c) ]) x
    in
    let keys ax x = first c ax x in
    let pairs = { f = (fun x -> rows (keys (l + 2) x)) } in
    let by_rows = { f = rows } in
    let kv : _ Nx.kv =
      match kv with
      | Dense { k; v } ->
          Dense { k = rows (keys (l + 1) k); v = rows (keys (l + 1) v) }
      | Paged { k; v; table; rows = None } ->
          Paged { k; v; table = rows (first (c / page) l table); rows = None }
      | Paged { k; v; table; rows = Some r } ->
          (* A table [[n; max_pages]] read by rows keeps its rows; the rows are
             the group's lead indices'. *)
          Paged { k; v; table = first (c / page) 1 table; rows = Some (rows r) }
    in
    let kv_tangent x =
      match kv with
      | Dense _ -> any { f = (fun x -> rows (keys (l + 1) x)) } x
      | Paged _ -> x
    in
    let args =
      if transposed then Array.map (any by_rows) args
      else
        Array.mapi
          (fun j x ->
            if j >= m then any pairs x
            else if tracked.(j) = 0 then any by_rows x
            else kv_tangent x)
          args
    in
    whole e spec ~transposed (rows q) kv (Option.map rows lengths)
      (Option.map rows starts)
      (List.map (any pairs) loads)
      (any by_rows o) (any by_rows lse) args
  in
  let parts = Array.of_list (List.map (fun g -> (fst g, one g)) gs) in
  (* Each lead index's group, by its position in [parts], and its row among
     that group's. *)
  let group = Array.make b 0 and row = Array.make b 0 in
  List.iteri
    (fun j (_, idx) ->
      List.iteri
        (fun r i ->
          group.(i) <- j;
          row.(i) <- r)
        idx)
    gs;
  (* The runs of consecutive lead indices of one group, each its first
     place, count, group and first row among the group's. *)
  let runs =
    let rec go s i acc =
      let run = (s, i - s, group.(s), row.(s)) in
      if i = b then List.rev (run :: acc)
      else if group.(i) = group.(s) then go s (i + 1) acc
      else go i (i + 1) (run :: acc)
    in
    go 0 0 []
  in
  let span start count = { Nx_array.Move.start; count; step = 1 } in
  let join part i =
    let xs = Array.map (fun (c, ys) -> (c, ys.(i))) parts in
    let (Prim.Any x0) = snd xs.(0) in
    let dt = Nx.dtype x0 in
    let xs = Array.map (fun (c, x) -> (c, like set dt x)) xs in
    match part with
    | Pool ->
        let sum = Array.fold_left (fun a (_, x) -> Nx.add a x) in
        Prim.Any (sum (snd xs.(0)) (Array.sub xs 1 (Array.length xs - 1)))
    | Rows | Keys _ ->
        (* A run's piece lies at its place and, along the key axis
           [key], before its group's keys; zeros, a hidden key's cotangent,
           past them. The pieces tile the result, so the assembly fills
           nothing and writes each element once. *)
        let flat x = Nx.reshape (Array.append [| indices x |] (tail x)) x in
        let xs = Array.map (fun (c, x) -> (c, flat x)) xs in
        let key = match part with Keys ax -> Some (ax - l + 1) | _ -> None in
        let shape = Array.copy (Nx.shape (snd xs.(0))) in
        shape.(0) <- b;
        Option.iter (fun a -> shape.(a) <- tk) key;
        let zero = lazy (Nx.scalar_like (snd xs.(0)) (D.zero dt)) in
        let pieces (s, n, j, r) =
          let c, x = xs.(j) in
          let x = if n = Nx.dim 0 x then x else Nx.slice [ R (r, r + n) ] x in
          let region = Array.map (span 0) shape in
          region.(0) <- span s n;
          match key with
          | Some a when c < tk ->
              let past = Array.copy region and s' = Array.copy shape in
              region.(a) <- span 0 c;
              past.(a) <- span c (tk - c);
              s'.(0) <- n;
              s'.(a) <- tk - c;
              let zeros = Nx.broadcast_to s' (Lazy.force zero) in
              [ (ia region, x); (ia past, zeros) ]
          | _ -> [ (ia region, x) ]
        in
        let pieces = List.concat_map pieces runs in
        let y =
          match pieces with
          | [ (_, x) ] when Nx.shape x = shape -> x
          | pieces ->
              e.eval
                (Assemble
                   { dtype = dt; shape = ia shape; fill = D.zero dt; pieces })
        in
        let rest = Array.sub shape 1 (Array.length shape - 1) in
        Prim.Any (Nx.reshape (Array.append lead rest) y)
  in
  let n = Array.length (snd parts.(0)) in
  Array.init n (fun i ->
      if not transposed then join Rows i
      else if i >= m then join (Keys (l + 2)) i
      else
        match (tracked.(i), kv) with
        | 0, _ -> join Rows i
        | _, Dense _ -> join (Keys (l + 1)) i
        | _, Paged _ -> join Pool i)

let linear (type d) spec ~transposed ~read (data : d Prim.any array)
    (args : d Prim.any array) : d Prim.any array =
  let e = { eval = (fun op -> Prim.eval ~by:"Nx.attention" op) } in
  let (Prim.Any q) = data.(0) in
  let set = Nx.Placement.devices (Nx.placement q) in
  let n = Array.length data in
  let vt = Nx.dtype q in
  let k = like set vt data.(1) and v = like set vt data.(2) in
  let at = ref 3 in
  let next () =
    let x = data.(!at) in
    incr at;
    x
  in
  (* After [q], [k] and [v]: the table, its rows, the lengths and the starts
     where given, the loads, then [o] and [lse]. *)
  let index present =
    if present then Some (like set D.Int64 (next ())) else None
  in
  let table = index spec.paged in
  let rows = index spec.rows in
  let lengths = index spec.lengths in
  let starts = index spec.starts in
  let loads = Array.to_list (Array.sub data !at (n - 2 - !at)) in
  let o = data.(n - 2) and lse = data.(n - 1) in
  let kv : (_, _, d) Nx.kv =
    match table with
    | None -> Dense { k; v }
    | Some table -> Paged { k; v; table; rows }
  in
  (* The lengths within [[0, tk]], where they can be read and a group
     computes as the whole does: not traced, read where no tracer stages
     the reading, on one device, whose assemblies read the key axis
     whole, and a pair program that reads no lead coordinate,
     which a group's lead renumbers. *)
  let tk, _ = extent kv in
  let rank = Nx.ndim q in
  let leads =
    Iarray.exists
      (function P.Coord i -> i < rank - 2 | _ -> false)
      spec.prog.nodes
  in
  let one = List.length (Nx.Devices.to_list set) = 1 in
  let within x = Int64.(to_int (max 0L (min (of_int tk) x))) in
  let lens =
    match lengths with
    | Some len when read && one && (not leads) && Option.is_none (Prim.owner len)
      ->
        Some (Array.map within (Nx.to_array len))
    | _ -> None
  in
  match lens with
  | Some lens when not (Array.for_all (fun x -> x >= tk) lens) ->
      cut e spec ~transposed ~lens q kv lengths starts loads o lse args
  | _ -> whole e spec ~transposed q kv lengths starts loads o lse args
