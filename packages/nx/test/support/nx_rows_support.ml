(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module T = Nx.Ptree

type compile = {
  compile : 'a 'b 'd. ('a -> 'b, 'd) Nx.Ptree.fn -> ('a -> 'b) -> 'a -> 'b;
}

(* Draws *)

(* A batch's rows, and the elements and integers each filling holds. *)
let rows = 4
let floats = 640
let ints = 16

(* [row] and [marks] fill the first row, and the weights every row reads; [a]
   and [ia], or [b] and [ib], the other rows. *)
type draw = {
  row : float array;
  marks : int array;
  a : float array;
  ia : int array;
  b : float array;
  ib : int array;
}

let pp_draw ppf d =
  let some ppf xs =
    Array.iteri (fun i x -> if i < 8 then Format.fprintf ppf "%h " x) xs
  in
  let ints ppf xs = Array.iter (Format.fprintf ppf "%d ") xs in
  Format.fprintf ppf "@[<v>first row %a…@,marks %a@,a %a…@,b %a…@]" some d.row
    ints d.marks some d.a some d.b

let special =
  Gen.frequency
    [
      (6, Gen.float_range (-4.) 4.);
      (1, Gen.constant Float.nan);
      (1, Gen.constant Float.infinity);
      (1, Gen.constant Float.neg_infinity);
      (1, Gen.constant (-0.));
      (1, Gen.constant 3e38);
    ]

let gen =
  let open Gen in
  let fs g = array ~size:(constant floats) g in
  let is = array ~size:(constant ints) (int_range 0 1023) in
  with_pp pp_draw
    (let+ row = fs (float_range (-2.) 2.)
     and+ marks = is
     and+ a = fs special
     and+ ia = is
     and+ b = fs special
     and+ ib = is in
     { row; marks; a; ia; b; ib })

(* Batches *)

(* Elements handed out in order. *)
type source = { xs : float array; mutable next : int }

let source xs = { xs; next = 0 }

let take s n =
  let v = Array.sub s.xs s.next n in
  s.next <- s.next + n;
  v

let numel dims = Array.fold_left ( * ) 1 dims

(* A float32 batch of shape [rows; dims…], its first row from [first], the
   others from [rest]. *)
let batch first rest dims =
  let n = numel dims in
  Nx.create Nx.float32
    (Array.append [| rows |] dims)
    (Array.append (take first n) (take rest ((rows - 1) * n)))

(* Weights every row reads. *)
let shared first dims = Nx.create Nx.float32 dims (take first (numel dims))

(* An int64 value per row: [x] for the first, [f r] for row [r]. *)
let per_row x f =
  Nx.create Nx.int64 [| rows |]
    (Array.init rows (fun r -> Int64.of_int (if r = 0 then x else f r)))

(* Results *)

let code f = if Float.is_nan f then -1L else Int64.bits_of_float f

let codes_t =
  Testable.make
    ~pp:(fun ppf a ->
      Array.iter (fun c -> Format.fprintf ppf "%h " (Int64.float_of_bits c)) a)
    ~equal:( = )

(* The codes of [n] elements of [y] from [at]. *)
let part ?(at = 0) n y = Array.map code (Array.sub (Nx.to_array y) at n)

(* [alone c sign f args first] compiles [f] once by [c], then checks for a draw
   that [first] of its result has the same codes over the arguments [args]
   builds from each filling: [args first marks rest ints] places the first row
   from [first] and [marks], the other rows from [rest] and [ints]. *)
let alone c sign f args first =
  let g = c.compile sign f in
  fun d ->
    let run other ints =
      let rest = source other in
      let x = args (source d.row) d.marks rest ints in
      let read = Array.sub other 0 rest.next in
      (first (g x), read)
    in
    let ya, read = run d.a d.ia in
    cover "another row holds a NaN" (Array.exists Float.is_nan read);
    cover "another row holds an infinity"
      (Array.exists (fun x -> Float.abs x = Float.infinity) read);
    equal ~msg:"the first row" codes_t ya (fst (run d.b d.ib))

(* Operations *)

type case = {
  name : string;
  make : 'd. (module Nx.Devices with type d = 'd) -> compile -> draw -> unit;
}

(* A function of each lane of a float32 batch, at every set. *)
type lane_fn = { f : 'd. 'd Nx.float32_t -> 'd Nx.float32_t }

let lanes name { f } =
  {
    name;
    make =
      (fun (type d) (module S : Nx.Devices with type d = d) c ->
        alone c
          T.(tensor @-> returns tensor)
          f
          (fun first _ rest _ -> Nx.place S.on (batch first rest [| 32 |]))
          (fun y -> part (numel (Nx.shape y) / rows) y));
  }

let matmul =
  {
    name = "matmul";
    make =
      (fun (type d) (module S : Nx.Devices with type d = d) c ->
        let p x = Nx.place S.on x in
        alone c
          T.(pair tensor tensor @-> returns tensor)
          (fun (x, w) -> Nx.matmul x w)
          (fun first _ rest _ ->
            (p (batch first rest [| 16 |]), p (shared first [| 16; 8 |])))
          (part 8));
  }

let rms_norm =
  {
    name = "rms_norm";
    make =
      (fun (type d) (module S : Nx.Devices with type d = d) c ->
        let p x = Nx.place S.on x in
        alone c
          T.(pair tensor tensor @-> returns tensor)
          (fun (x, scale) -> Nx.rms_norm ~scale x)
          (fun first _ rest _ ->
            (p (batch first rest [| 32 |]), p (shared first [| 32 |])))
          (part 32));
  }

(* Attention over [rows] lead indices of two query heads, three query rows and
   one key head of eight keys, causal. [lengths] adds each row's length: the
   first's [marks.(0) mod 9], the others' any of [0] to [8]. *)
let attention ~lengths =
  {
    name = (if lengths then "attention with lengths" else "attention");
    make =
      (fun (type d) (module S : Nx.Devices with type d = d) c ->
        let p x = Nx.place S.on x in
        alone c
          T.(
            quad tensor tensor tensor (option tensor)
            @-> returns (pair tensor tensor))
          (fun (q, k, v, lengths) ->
            Nx.attention ?lengths ~mask:Nx.causal ~acc:Nx.float32
              ~kv:(Nx.Dense { k; v })
              q)
          (fun first marks rest ints ->
            let q = p (batch first rest [| 2; 3; 4 |]) in
            let k = p (batch first rest [| 1; 8; 4 |]) in
            let v = p (batch first rest [| 1; 8; 4 |]) in
            let l =
              if not lengths then None
              else
                Some (p (per_row (marks.(0) mod 9) (fun r -> ints.(r) mod 9)))
            in
            (q, k, v, l))
          (fun (o, lse) -> Array.append (part 24 o) (part 6 lse)));
  }

(* Attention in float16 of nine query rows for each of two query heads over one
   key head, eighteen rows a key head: where GPUs compute it on matrix units, a
   block of keys whose values hold a NaN or an infinity takes another path. *)
let half_attention =
  {
    name = "float16 attention with lengths";
    make =
      (fun (type d) (module S : Nx.Devices with type d = d) c ->
        let p x = Nx.place S.on x in
        let half x = Nx.cast Nx.float16 x in
        alone c
          T.(quad tensor tensor tensor tensor @-> returns (pair tensor tensor))
          (fun (q, k, v, lengths) ->
            Nx.attention ~lengths ~mask:Nx.causal ~acc:Nx.float32
              ~kv:(Nx.Dense { k = half k; v = half v })
              (half q))
          (fun first marks rest ints ->
            let q = p (batch first rest [| 2; 9; 4 |]) in
            let k = p (batch first rest [| 1; 8; 4 |]) in
            let v = p (batch first rest [| 1; 8; 4 |]) in
            (q, k, v, p (per_row (marks.(0) mod 9) (fun r -> ints.(r) mod 9))))
          (fun (o, lse) -> Array.append (part 72 o) (part 18 lse)));
  }

(* Paged attention over pools of eight pages of four keys: the first row reads
   pages 0 and 1, which it alone fills; the others read any page, or one outside
   the pools, through their tables. *)
let paged =
  {
    name = "paged attention";
    make =
      (fun (type d) (module S : Nx.Devices with type d = d) c ->
        let p x = Nx.place S.on x in
        let pool first rest =
          Nx.create Nx.float32 [| 8; 1; 4; 4 |]
            (Array.append (take first 32) (take rest 96))
        in
        alone c
          T.(
            quad tensor tensor tensor (pair tensor tensor)
            @-> returns (pair tensor tensor))
          (fun (q, k, v, (table, lengths)) ->
            Nx.attention ~lengths ~mask:Nx.causal ~acc:Nx.float32
              ~kv:(Nx.Paged { k; v; table; rows = None })
              q)
          (fun first marks rest ints ->
            let q = p (batch first rest [| 2; 3; 4 |]) in
            let k = p (pool first rest) and v = p (pool first rest) in
            let table =
              Nx.create Nx.int64 [| rows; 2 |]
                (Array.init (rows * 2) (fun i ->
                     if i < 2 then Int64.of_int i
                     else Int64.of_int ((ints.(i) mod 10) - 1)))
            in
            let lengths = per_row (marks.(0) mod 9) (fun r -> ints.(r) mod 9) in
            (q, k, v, (p table, p lengths)))
          (fun (o, lse) -> Array.append (part 24 o) (part 6 lse)));
  }

(* A pool of eight rows of 16, the first row's at [marks.(1) mod 8], which it
   alone fills. *)
let pool first marks rest =
  let at = marks.(1) mod 8 in
  let row r = if r = at then take first 16 else take rest 16 in
  (at, Nx.create Nx.float32 [| 8; 16 |] (Array.concat (List.init 8 row)))

let take_rows =
  {
    name = "take";
    make =
      (fun (type d) (module S : Nx.Devices with type d = d) c ->
        let p x = Nx.place S.on x in
        alone c
          T.(pair tensor tensor @-> returns tensor)
          (fun (at, pool) -> Nx.take ~axis:0 at pool)
          (fun first marks rest ints ->
            let at, pool = pool first marks rest in
            (* The second row reads the first row's position. *)
            let other r = if r = 1 then at else (ints.(r) mod 10) - 1 in
            let ats = per_row at other in
            (p ats, p pool))
          (part 16));
  }

(* The first row's update lands at its position, which no other row's update
   reaches: the pool's row there is the first row's result. *)
let scatter_rows =
  {
    name = "scatter";
    make =
      (fun (type d) (module S : Nx.Devices with type d = d) c ->
        let p x = Nx.place S.on x in
        let at = ref 0 in
        alone c
          T.(triple tensor tensor tensor @-> returns tensor)
          (fun (ats, u, pool) -> Nx.scatter ~axis:0 ats u pool)
          (fun first marks rest ints ->
            let a, pool = pool first marks rest in
            at := a;
            let other r =
              let q = (ints.(r) mod 10) - 1 in
              if q = a then -1 else q
            in
            let ats =
              Nx.create Nx.int64 [| rows; 16 |]
                (Array.init (rows * 16) (fun i ->
                     Int64.of_int (if i < 16 then a else other (i / 16))))
            in
            (p ats, p (batch first rest [| 16 |]), p pool))
          (fun y -> part ~at:(!at * 16) 16 y));
  }

let segments =
  {
    name = "matmul_segments";
    make =
      (fun (type d) (module S : Nx.Devices with type d = d) c ->
        let p x = Nx.place S.on x in
        alone c
          T.(triple tensor tensor tensor @-> returns tensor)
          (fun (ids, x, w) -> Nx.matmul_segments ids x w)
          (fun first marks rest ints ->
            let id = marks.(2) mod 3 in
            (* The second row reads the first row's matrix. *)
            let other r = if r = 1 then id else (ints.(r) mod 5) - 1 in
            let x = batch first rest [| 8 |] in
            (p (per_row id other), p x, p (shared first [| 3; 8; 6 |])))
          (part 6));
  }

let experts =
  {
    name = "Nx_quant.apply_experts";
    make =
      (fun (type d) (module S : Nx.Devices with type d = d) c ->
        let p x = Nx.place S.on x in
        let weight = T.v (fun c w -> Nx_quant.walk c w) in
        alone c
          T.(triple tensor tensor weight @-> returns tensor)
          (fun (ids, x, w) -> Nx_quant.apply_experts ~ids w x)
          (fun first marks rest ints ->
            let id = marks.(2) mod 3 in
            (* The second row reads the first row's expert. *)
            let other r = if r = 1 then id else (ints.(r) mod 5) - 1 in
            let x = batch first rest [| 32 |] in
            let w = Nx_quant.quantize_q8_0 (shared first [| 3; 6; 32 |]) in
            (p (per_row id other), p x, Nx_quant.place S.on w))
          (part 6));
  }

let solve =
  {
    name = "solve_triangular";
    make =
      (fun (type d) (module S : Nx.Devices with type d = d) c ->
        let p x = Nx.place S.on x in
        alone c
          T.(pair tensor tensor @-> returns tensor)
          (fun (a, b) -> Nx.solve_triangular ~unit_diag:true a b)
          (fun first _ rest _ ->
            (p (batch first rest [| 6; 6 |]), p (batch first rest [| 6; 2 |])))
          (part 12));
  }

let cases =
  [
    matmul;
    lanes "sum" { f = (fun x -> Nx.sum ~axes:[ 1 ] x) };
    lanes "max" { f = (fun x -> Nx.max ~axes:[ 1 ] x) };
    lanes "logsumexp" { f = (fun x -> Nx.logsumexp ~axes:[ 1 ] x) };
    lanes "softmax" { f = (fun x -> Nx.softmax x) };
    lanes "cumsum" { f = (fun x -> Nx.cumsum ~axis:1 x) };
    rms_norm;
    attention ~lengths:false;
    attention ~lengths:true;
    half_attention;
    paged;
    take_rows;
    scatter_rows;
    segments;
    experts;
    solve;
  ]

let tests ?(count = 20) c devices =
  List.map
    (fun case ->
      let check =
        lazy
          (let (module S : Nx.Devices) = devices () in
           case.make (module S) c)
      in
      prop ~count case.name gen (fun d -> Lazy.force check d))
    cases
