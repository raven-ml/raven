(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

type mask =
  | Unmasked
  | Causal
  | Window
  | Documents
  | Positions
  | Blocks
  | Opaque
  | Spans
  | Reach

type t = {
  dtype : Nx.Dtype.any;
  lead : int;
  hq : int;
  hk : int;
  tq : int;
  tk : int;
  dk : int;
  dv : int;
  page : int option;
  holes : bool;
  lengths : int array option;
  starts : int array option;
  mask : mask;
  alibi : bool;
  rising : bool;
  positive : bool;
  nans : bool;
  zeros : bool;
  faint : bool;
  keep : bool;
  seed : int;
}

let mask_name = function
  | Unmasked -> "none"
  | Causal -> "causal"
  | Window -> "window"
  | Documents -> "documents"
  | Positions -> "positions"
  | Blocks -> "blocks"
  | Opaque -> "opaque"
  | Spans -> "spans"
  | Reach -> "reach"

let ints = function
  | Some l -> String.concat "," (Array.to_list (Array.map string_of_int l))
  | None -> "none"

let pp ppf c =
  let (Nx.Dtype.Any dt) = c.dtype in
  Format.fprintf ppf
    "%s lead %d hq %d hk %d tq %d tk %d dk %d dv %d page %s holes %b lengths \
     %s starts %s mask %s alibi %b rising %b positive %b nans %b zeros %b \
     faint %b keep %b seed %d"
    (Nx.Dtype.name dt) c.lead c.hq c.hk c.tq c.tk c.dk c.dv
    (match c.page with Some p -> string_of_int p | None -> "none")
    c.holes (ints c.lengths) (ints c.starts) (mask_name c.mask) c.alibi c.rising
    c.positive c.nans c.zeros c.faint c.keep c.seed

let numel = Array.fold_left ( * ) 1
let edges = [ 0; 1; 2; 7; 8; 9; 15; 16; 17; 31; 32; 33; 63; 64; 65 ]

(* A start of [tk] keys: before the keys, at the first, beside a tile's edges,
   at the last, at [tk] and past it, and anywhere between. *)
let start_in tk =
  let open Gen in
  frequency
    [
      (1, of_list [ min_int; -1; 0; 1 ]);
      (1, of_list [ 15; 16; 17; 31; 32; 33 ]);
      (1, of_list [ tk - 1; tk; tk + 1 ]);
      (2, int_range 0 tk);
    ]

let gen dtypes =
  let open Gen in
  let* dtype = of_list dtypes in
  let* lead = int_range 1 3 in
  let* hq, hk = of_list [ (1, 1); (8, 8); (8, 2); (8, 1) ] in
  let* tq = of_list edges in
  let* page = frequency [ (2, constant None); (1, constant (Some 16)); (1, constant (Some 5)) ] in
  let* tk = of_list edges in
  let tk = match page with Some p -> max p (tk / p * p) | None -> tk in
  let* holes = bool in
  let* lengths =
    frequency
      [
        (2, constant None);
        ( 2,
          map Option.some
            (array ~size:(constant lead)
               (frequency
                  [ (1, constant 0); (1, constant 1); (2, constant tk); (2, int_range 0 tk) ])) );
      ]
  in
  let* starts =
    frequency
      [
        (3, constant None);
        (1, map Option.some (array ~size:(constant lead) (start_in tk)));
      ]
  in
  let* mask =
    of_list
      [
        Unmasked; Causal; Window; Documents; Positions; Blocks; Opaque; Spans; Reach;
      ]
  in
  let* alibi = bool in
  let* rising = frequency [ (3, constant false); (1, constant true) ] in
  let* positive = frequency [ (3, constant false); (1, constant true) ] in
  let* nans = bool in
  let* zeros = frequency [ (3, constant false); (1, constant true) ] in
  let* faint = frequency [ (5, constant false); (1, constant true) ] in
  let* keep = frequency [ (3, constant false); (1, constant true) ] in
  let* dk = of_list [ 1; 8; 16; 24; 64 ] in
  let* dv = of_list [ 1; 8; 16; 64; 72 ] in
  let+ seed = int_range 0 1000 in
  {
    dtype;
    lead;
    hq;
    hk;
    tq;
    tk;
    dk;
    dv;
    page;
    holes;
    lengths;
    starts;
    mask;
    alibi;
    rising;
    positive;
    nans = nans && page = None;
    zeros = zeros && page = None;
    faint = faint && page = None;
    keep;
    seed;
  }

let base dtype =
  {
    dtype;
    lead = 1;
    hq = 8;
    hk = 2;
    tq = 300;
    tk = 300;
    dk = 64;
    dv = 64;
    page = None;
    holes = false;
    lengths = None;
    starts = None;
    mask = Causal;
    alibi = false;
    rising = false;
    positive = false;
    nans = false;
    zeros = false;
    faint = false;
    keep = false;
    seed = 3;
  }

(* ALiBi: a score moves by its slope times the pair's distance, so at slopes
   near 1 over 300 keys some keys' weights lie below float32's least subnormal,
   [e{^-103}], at every row, and their gradients underflow to [0]. *)
let least_weights dtype = { (base dtype) with mask = Blocks; alibi = true }

(* Faint weights on positive values: the weights' mass below float16's smallest
   normal outweighs the bound but for the term of each such weight read. *)
let faint_weights dtype =
  {
    (base dtype) with
    mask = Unmasked;
    faint = true;
    positive = true;
    tq = 16;
    tk = 1000;
  }

(* Causal rows of which the first 64 see scores and values as drawn, and the
   others sums of zeros. *)
let sums_of_zeros dtype = { (base dtype) with zeros = true; tq = 128; tk = 128 }

let named dtypes s =
  List.find_opt (fun (Nx.Dtype.Any dt) -> Nx.Dtype.name dt = s) dtypes
  |> Option.value ~default:(List.hd dtypes)

let examples dtypes =
  let b = base (List.hd dtypes) in
  let cases =
    [
      { b with hq = 64; hk = 8; tq = 1; tk = 1000; lengths = Some [| 777 |] };
      { b with mask = Unmasked; rising = true };
      { b with mask = Window; positive = true };
      { b with mask = Documents };
      { b with mask = Blocks; alibi = true };
      { b with mask = Opaque; lengths = Some [| 290 |]; nans = true };
      { b with tq = 0; tk = 5 };
      { b with tq = 5; tk = 0 };
      { b with dv = 0; tq = 3; tk = 3 };
      { b with page = Some 16; holes = true; tq = 40; tk = 64 };
      { b with dk = 768; tq = 20; tk = 40 };
      { b with mask = Spans };
      { b with mask = Spans; seed = 2; lead = 2 };
      (* The decode step's window of 128 keys before its length, whose runs of
         keys the start leaves some of empty. *)
      {
        b with
        hq = 64;
        hk = 8;
        tq = 1;
        tk = 1000;
        lengths = Some [| 777 |];
        starts = Some [| 649 |];
      };
      (* NaN before each start too, which no row reads. *)
      {
        b with
        mask = Opaque;
        lead = 2;
        lengths = Some [| 290; 300 |];
        starts = Some [| 33; -5 |];
        nans = true;
      };
      (* Pages before a start and past a length, and a start at the length. *)
      {
        b with
        page = Some 16;
        holes = true;
        lead = 2;
        tq = 40;
        tk = 64;
        lengths = Some [| 50; 64 |];
        starts = Some [| 17; 64 |];
      };
    ]
  in
  let n = List.length dtypes in
  let named = named dtypes in
  List.mapi (fun i c -> { c with dtype = List.nth dtypes (i mod n) }) cases
  @ [
      least_weights (named "float32");
      (* A decode step of gpt-oss: 64 query heads over 8, the query at the
         middle of a key cache's captured positions. *)
      {
        b with
        dtype = named "bfloat16";
        hq = 64;
        hk = 8;
        tq = 1;
        tk = 200;
        mask = Positions;
      };
      faint_weights (named "float16");
      (* A causal window of 100 keys, whose tiles a tensor core's mask shows
         whole. *)
      { b with dtype = named "bfloat16"; mask = Reach };
      (* Dropout over packed documents, TESSERA's training call: a keep that
         drops weights past the softmax. *)
      { b with dtype = named "bfloat16"; mask = Documents; keep = true };
    ]
  @ List.map sums_of_zeros dtypes

(* Pairs [tq] and [tk] of [edges] reversed, so each edge is a row count and a
   key count once, and cycles every other choice of [gen] across them. The
   dtypes step once more every fourth case, so that no other choice falls on
   float64 alone, which a GPU may lack. Keys whose count a page divides are
   paged, so that each count stays an edge. Each head of 24 dimensions or more
   is taken once, by a case of other dimensions of at most 16, since a wide
   head's kernels cost most to compile. *)
let edge_examples dtypes =
  let nth l i = List.nth l (i mod List.length l) in
  let heads = [ (1, 1); (8, 8); (8, 2); (8, 1) ] in
  let masks =
    [
      Unmasked;
      Causal;
      Window;
      Documents;
      Positions;
      Blocks;
      Opaque;
      Spans;
      Reach;
    ]
  in
  List.mapi
    (fun i tq ->
      let hq, hk = nth heads i in
      let tk = List.nth edges (List.length edges - 1 - i) in
      let page =
        match tk with 16 | 32 | 64 -> Some 16 | 15 | 65 -> Some 5 | _ -> None
      in
      let lead = 1 + (i / 2 mod 3) in
      let lengths =
        match i mod 5 with
        | 0 -> None
        | 1 -> Some (Array.make lead 0)
        | 2 -> Some (Array.make lead 1)
        | 3 -> Some (Array.make lead tk)
        | _ -> Some (Array.init lead (fun b -> (b + 1) * tk / (lead + 1)))
      in
      let starts =
        match i mod 3 with
        | 2 -> Some (Array.init lead (fun b -> (b * tk / (lead + 1)) + 1))
        | 1 when i mod 2 = 0 -> Some (Array.init lead (fun b -> tk - 1 - b))
        | _ -> None
      in
      {
        dtype = nth dtypes (i + (i / 4) + 2);
        lead;
        hq;
        hk;
        tq;
        tk;
        dk = (if i < 5 then nth [ 1; 8; 16; 24; 64 ] i else nth [ 1; 8; 16 ] i);
        dv =
          (if i < 5 then nth [ 1; 8; 16; 64; 72 ] (i + 2)
           else nth [ 1; 8; 16 ] i);
        page;
        holes = i mod 2 = 1;
        lengths;
        starts;
        mask = nth masks i;
        alibi = i mod 2 = 0;
        rising = i mod 5 = 1;
        positive = i mod 5 = 2;
        nans = page = None && i mod 2 = 0;
        zeros = i = 3;
        faint = i = 9;
        keep = i mod 4 = 3;
        seed = 67 * i;
      })
    edges

(* A host computes the composition, whose programs differ by the dtype, by
   whether the rows go in blocks, over the whole of the keys or over pages, by
   the mask, by the score, and by the lengths and starts read. *)
let host_examples =
  let f16 = Nx.Dtype.Any Nx.float16 and bf16 = Nx.Dtype.Any Nx.bfloat16 in
  let f32 = Nx.Dtype.Any Nx.float32 and f64 = Nx.Dtype.Any Nx.float64 in
  let paged dtype =
    {
      (base dtype) with
      lead = 2;
      dk = 4;
      dv = 2;
      page = Some 16;
      holes = true;
      tq = 7;
      tk = 64;
    }
  in
  [
    (* A decode step over a key cache's captured positions. *)
    {
      (base bf16) with
      hq = 64;
      hk = 8;
      tq = 1;
      tk = 1000;
      mask = Positions;
      lengths = Some [| 777 |];
      starts = Some [| 300 |];
    };
    (* Two blocks of rows, the second of which sees no key of the first half:
       its lengths and starts count from its own first key. Rows past the keys'
       window see none. *)
    {
      (base f32) with
      lead = 2;
      tq = 128;
      tk = 100;
      dk = 8;
      dv = 4;
      mask = Window;
      lengths = Some [| 90; 100 |];
      starts = Some [| 70; -5 |];
      positive = true;
      nans = true;
    };
    (* Rows and keys of a count that no vector's lanes divide. *)
    {
      (base f64) with
      lead = 2;
      hq = 4;
      hk = 4;
      tq = 17;
      tk = 33;
      dk = 8;
      dv = 4;
      mask = Opaque;
      lengths = Some [| 28; 33 |];
      starts = Some [| 17; -5 |];
      rising = true;
      nans = true;
    };
    { (paged f16) with page = Some 5; tk = 65; mask = Spans; seed = 2 };
    {
      (paged bf16) with
      mask = Documents;
      lengths = Some [| 50; 64 |];
      keep = true;
    };
    {
      (paged f32) with
      page = Some 5;
      tk = 170;
      mask = Reach;
      starts = Some [| 17; 170 |];
    };
    {
      (paged f64) with
      hq = 1;
      hk = 1;
      tk = 192;
      mask = Spans;
      lengths = Some [| 150; 192 |];
      starts = Some [| 17; 64 |];
    };
    { (base f32) with tq = 0; tk = 5 };
    { (base f64) with tq = 5; tk = 0 };
    { (base f16) with dv = 0; tq = 3; tk = 3 };
    least_weights f32;
    faint_weights f16;
  ]
  @ List.map sums_of_zeros [ f16; bf16; f32; f64 ]

let kernel_examples dtypes =
  let b = base (List.hd dtypes) and named = named dtypes in
  [
    (* Keys padded to a step of a tensor core's K, values past one chunk of
       columns. *)
    { b with dtype = named "float16"; dk = 24; dv = 72; tq = 40; tk = 100 };
    (* Keys and values past 64 dimensions, one side and then both: the
       derivative's kernels of wider heads. *)
    { b with dtype = named "bfloat16"; dk = 128; dv = 128; tq = 40; tk = 64 };
    { b with dtype = named "float16"; dk = 96; dv = 64; tq = 20; tk = 33 };
    {
      b with
      dtype = named "bfloat16";
      dk = 64;
      dv = 128;
      tq = 20;
      tk = 33;
      mask = Unmasked;
    };
    (* Rows and keys either side of Metal's tiles of 8: a key head a query head,
       so a tile's rows are one head's. *)
    { b with dtype = named "float16"; hk = b.hq; tq = 7; tk = 9 };
    { b with dtype = named "float16"; hk = b.hq; tq = 9; tk = 7 };
    { b with dtype = named "bfloat16"; hk = b.hq; tq = 7; tk = 9 };
    { b with dtype = named "bfloat16"; hk = b.hq; tq = 9; tk = 7 };
    (* Tiles the mask shows whole, on a tensor core: their pairs hidden by the
       row's length alone, and by their page's entry alone. *)
    {
      b with
      dtype = named "bfloat16";
      mask = Reach;
      seed = 4;
      lengths = Some [| 290 |];
    };
    (* The same tiles from a start's: before it, hidden by the start alone. *)
    {
      b with
      dtype = named "bfloat16";
      mask = Reach;
      seed = 4;
      lengths = Some [| 290 |];
      starts = Some [| 70 |];
    };
    {
      b with
      dtype = named "float16";
      mask = Reach;
      seed = 4;
      page = Some 16;
      holes = true;
      tk = 320;
    };
  ]

let redrawn cases =
  let open Gen in
  let* c = of_list cases in
  let* half = int_range 0 500 in
  let* lengths =
    match c.lengths with
    | None -> constant None
    | Some l ->
        map Option.some
          (array
             ~size:(constant (Array.length l))
             (frequency
                [
                  (1, constant 0);
                  (1, constant 1);
                  (1, constant c.tk);
                  (2, int_range 0 c.tk);
                ]))
  in
  let+ starts =
    match c.starts with
    | None -> constant None
    | Some l ->
        map Option.some
          (array ~size:(constant (Array.length l)) (start_in c.tk))
  in
  { c with seed = (2 * half) + (c.seed land 1); lengths; starts }

(* Inputs *)

(* A sum of zeros: scores [zeros_under] lower before key [zeros_from], whose
   weights underflow to zero in float64 beside a score of the later keys, and
   values [-0] from it on. *)
let zeros_from = 64L

(* A [Spans] query's keys: [span] of them, ending past its centre. *)
let span = 160

(* A [Reach] window of keys: wider than every position at an even seed. *)
let reach seed = if seed land 1 = 0 then Int64.shift_left 1L 62 else 100L

let zeros_under = 2000.

(* Faint weights: every key's score but the first's [faint_under] below it,
   whatever the query and key, so that each of their weights is [e{^-11}],
   about [2{^-15.9}] of the first's, a float16 subnormal; the first key's
   values are [0]. [o] is then the faint weights' sum alone, and a kernel
   that drops them errs by about [o]. A run of keys split from the first
   weighs its own keys against their own maximum, so it is the run of the
   first key that holds subnormal weights. *)
let faint_under = 11.

let draw c salt shape =
  let n = numel shape in
  let st = Random.State.make [| c.seed; salt |] in
  Nx.create Nx.float32 shape
    (Array.init n (fun _ -> Random.State.float st 2. -. 1.))

(* The case's mask, score and keep programs, their captures placed beside
   [q]. *)
let programs (type a s d) (acc : (float, a) Nx.dtype) c ~docs ~positions ~spans
    ~blocks ~slopes ~kept (q : (float, s, d) Nx.t) =
  let place x = Nx.place (Nx.beside q) x in
  let mask : (d Nx.pair -> d Nx.bool_t) option =
    match c.mask with
    | Unmasked -> None
    | Causal -> Some Nx.causal
    | Window ->
        Some
          (fun p -> Nx.logical_and (Nx.causal p) (Nx.less p.q (Nx.add_s p.k 8L)))
    | Positions ->
        let pq, pk = positions in
        let pq = place pq and pk = place pk in
        Some (fun _ -> Nx.less_equal pk pq)
    | Documents ->
        let dq, dk = docs in
        let dq = place dq and dk = place dk in
        Some
          (fun _ ->
            Nx.equal (Nx.reshape [| c.tq; 1 |] dq) (Nx.reshape [| 1; c.tk |] dk))
    | Blocks ->
        let blocks = place blocks in
        Some (fun _ -> blocks)
    | Spans ->
        (* An even seed compares in int64, an odd one in uint16. *)
        let (lo, hi), (lo16, hi16) = spans in
        if c.seed land 1 = 0 then
          let lo = place lo and hi = place hi in
          Some
            (fun p ->
              Nx.logical_and (Nx.less_equal lo p.k) (Nx.less p.k hi))
        else
          let lo = place lo16 and hi = place hi16 in
          Some
            (fun p ->
              let k = Nx.cast Nx.uint16 p.k in
              Nx.logical_and (Nx.less_equal lo k) (Nx.less k hi))
    | Reach ->
        let w = place (Nx.create Nx.int64 [||] [| reach c.seed |]) in
        let near (p : d Nx.pair) = Nx.greater p.k (Nx.sub p.q w) in
        if c.seed land 1 = 0 then Some near
        else Some (fun p -> Nx.logical_and (Nx.causal p) (near p))
    | Opaque ->
        Some
          (fun p ->
            let f x = Nx.cast Nx.float32 x in
            Nx.less_equal (f p.k) (f (Nx.add p.q (Nx.sub p.len (Nx.scalar_like p.len (Int64.of_int c.tq))))))
  in
  let score =
    match (c.alibi, c.rising, c.zeros, c.faint) with
    | false, false, false, false -> None
    | _ ->
        let slopes = place (Nx.cast acc slopes) in
        Some
          (fun (p : d Nx.pair) s ->
            let s =
              if c.faint then
                let first = Nx.equal p.k (Nx.scalar_like p.k 0L) in
                Nx.where first (Nx.zeros_like s) (Nx.full_like s (-.faint_under))
              else s
            in
            let s =
              if c.alibi then Nx.(Infix.(s - (cast acc (p.q - p.k) * slopes)))
              else s
            in
            let s = if c.rising then Nx.add s (Nx.mul_s (Nx.cast acc p.k) 0.25) else s in
            if c.zeros then
              let before = Nx.less p.k (Nx.scalar_like p.k zeros_from) in
              Nx.where before (Nx.sub_s s zeros_under) s
            else s)
  in
  let keep =
    if not c.keep then None
    else
      let kept = place kept in
      Some (fun (_ : d Nx.pair) -> kept)
  in
  (mask, score, keep)

(* The case's starts, one a lead index, on the host. *)
let starts c =
  Option.map
    (fun s -> Nx.create Nx.int64 [| c.lead |] (Array.map Int64.of_int s))
    c.starts

(* The case's call over [q], [k] and [v], of any device, in [acc]. *)
let call (type a s d) (acc : (float, a) Nx.dtype) c ~table ~lengths ~docs
    ~positions ~spans ~blocks ~slopes ~kept (q : (float, s, d) Nx.t) k v =
  let place x = Nx.place (Nx.beside q) x in
  let mask, score, keep =
    programs acc c ~docs ~positions ~spans ~blocks ~slopes ~kept q
  in
  let kv : (float, s, d) Nx.kv =
    match (c.page, table) with
    | Some _, Some t -> Paged { k; v; table = place t; rows = None }
    | _ -> Dense { k; v }
  in
  Nx.attention ?lengths:(Option.map place lengths)
    ?starts:(Option.map place (starts c))
    ?mask ?score ?keep ~acc ~kv q

(* Dense keys' or values' [x] of [d] columns, [[lead; hk; tk; d]], in [acc],
   each key head's for each query head that shares it: [[lead; hq; tk; d]]. *)
let key_heads c acc x d =
  let g = c.hq / max 1 c.hk in
  Nx.reshape
    [| c.lead; c.hq; c.tk; d |]
    (Nx.broadcast_to
       [| c.lead; c.hk; g; c.tk; d |]
       (Nx.reshape [| c.lead; c.hk; 1; c.tk; d |] (Nx.cast acc x)))

(* The case's weights composed of arrays of [[lead; hq; tq; tk]], of dense keys:
   the scores [scale q kᵀ] in [acc], rewritten by the score program, [-∞] at a
   pair the mask, the row's length or its start hides, and their softmax, [0]
   at a row of no visible key; the pairs the keep keeps, where it is given;
   and the rows' [lse], [-∞] at a row of no visible key. The row's maximum
   shifts the exponentials without a derivative of its own. *)
let weights (type a s d) (acc : (float, a) Nx.dtype) c ~lengths ~docs
    ~positions ~spans ~blocks ~slopes ~kept (q : (float, s, d) Nx.t) k =
  let mask, score, keep =
    programs acc c ~docs ~positions ~spans ~blocks ~slopes ~kept q
  in
  let place x = Nx.place (Nx.beside q) x in
  let heads x d = key_heads c acc x d in
  let coords n shape = place (Nx.reshape shape (Nx.arange Nx.int64 0 n 1)) in
  let len =
    match lengths with
    | Some l ->
        let tk = Int64.of_int c.tk in
        Nx.reshape [| c.lead; 1; 1; 1 |]
          (Nx.minimum_s (Nx.maximum_s (place l) 0L) tk)
    | None -> place (Nx.full Nx.int64 [| 1; 1; 1; 1 |] (Int64.of_int c.tk))
  in
  let p : d Nx.pair =
    {
      q = coords c.tq [| 1; 1; c.tq; 1 |];
      k = coords c.tk [| 1; 1; 1; c.tk |];
      len;
      tq = c.tq;
    }
  in
  let scale = 1. /. Float.sqrt (Float.of_int c.dk) in
  let s =
    Nx.mul_s
      (Nx.matmul (Nx.cast acc q) (Nx.matrix_transpose (heads k c.dk)))
      scale
  in
  let s = match score with None -> s | Some f -> f p s in
  let seen = Nx.less p.k len in
  let seen =
    match starts c with
    | None -> seen
    | Some s ->
        let tk = Int64.of_int c.tk in
        let start =
          Nx.reshape [| c.lead; 1; 1; 1 |]
            (Nx.minimum_s (Nx.maximum_s (place s) 0L) tk)
        in
        Nx.logical_and seen (Nx.less_equal start p.k)
  in
  let seen =
    match mask with None -> seen | Some m -> Nx.logical_and seen (m p)
  in
  let seen = Nx.broadcast_to (Nx.shape s) seen in
  let s = Nx.where seen s (Nx.full_like s Float.neg_infinity) in
  let m = Rune.detach (Nx.max ~axes:[ 3 ] ~keepdims:true s) in
  let m = Nx.where (Nx.isfinite m) m (Nx.zeros_like m) in
  let l = Nx.sum ~axes:[ 3 ] ~keepdims:true (Nx.exp (Nx.sub s m)) in
  let empty = Nx.equal l (Nx.zeros_like l) in
  let lse =
    Nx.where empty
      (Nx.full_like l Float.neg_infinity)
      (Nx.add m (Nx.log (Nx.where empty (Nx.ones_like l) l)))
  in
  let w = Nx.exp (Nx.sub s (Nx.where empty (Nx.zeros_like lse) lse)) in
  ( w,
    Option.map (fun f -> Nx.broadcast_to (Nx.shape w) (f p)) keep,
    Nx.reshape [| c.lead; c.hq; c.tq |] lse )

(* The case's call composed of [weights]: [o], the weights at the pairs the
   keep keeps by [v], rounded to [q]'s dtype, [0] at a row of no visible key,
   and [lse]. *)
let dense (type a s d) (acc : (float, a) Nx.dtype) c ~lengths ~docs ~positions
    ~spans ~blocks ~slopes ~kept (q : (float, s, d) Nx.t) k v =
  let w, keep, lse =
    weights acc c ~lengths ~docs ~positions ~spans ~blocks ~slopes ~kept q k
  in
  let w =
    match keep with None -> w | Some m -> Nx.where m w (Nx.zeros_like w)
  in
  let o = Nx.matmul w (key_heads c acc v (Nx.dim 3 v)) in
  (Nx.cast (Nx.dtype q) o, lse)

let unit_roundoff (Nx.Dtype.Any dt) =
  match Nx.Dtype.name dt with
  | "float64" -> 0x1p-53
  | "float32" -> 0x1p-24
  | "float16" -> 0x1p-11
  | _ -> 0x1p-8

let gamma n u = Float.of_int n *. u /. (1. -. (Float.of_int n *. u))

type float_dtype = F : (float, 's) Nx.dtype -> float_dtype

let float_dtype (Nx.Dtype.Any dt) =
  match Nx.Dtype.name dt with
  | "float16" -> F Nx.float16
  | "bfloat16" -> F Nx.bfloat16
  | "float64" -> F Nx.float64
  | _ -> F Nx.float32

(* A case's operands, rounded to its dtype and held as float32. *)
type inputs = {
  q : Nx.host Nx.float32_t;
  k : Nx.host Nx.float32_t;
  v : Nx.host Nx.float32_t;
  table : Nx.host Nx.int64_t option;
  lengths : Nx.host Nx.int64_t option;
  docs : Nx.host Nx.int64_t * Nx.host Nx.int64_t;
  spans :
    (Nx.host Nx.int64_t * Nx.host Nx.int64_t)
    * (Nx.host Nx.uint16_t * Nx.host Nx.uint16_t);
  positions : Nx.host Nx.int64_t * Nx.host Nx.int64_t;
      (** The queries' positions, [[tq; 1]], from the keys' middle on, and
          the keys', [[1; tk]]. *)
  blocks : Nx.host Nx.bool_t;
  slopes : Nx.host Nx.float32_t;
  kept : Nx.host Nx.bool_t;
      (** The pairs a keep keeps, [[hq; tq; tk]]: no lead axis, as vmap maps it
          away. *)
  poisoned : Nx.host Nx.float32_t -> Nx.host Nx.float32_t;
      (** NaN at keys outside each row's [[start, length)], which no row
          reads. *)
}

let inputs c =
  let (F dt) = float_dtype c.dtype in
  let lead = [| c.lead |] in
  let pages = match c.page with Some p -> c.tk / p | None -> 0 in
  let kshape, vshape =
    match c.page with
    | None -> ([| c.lead; c.hk; c.tk; c.dk |], [| c.lead; c.hk; c.tk; c.dv |])
    | Some p ->
        let pool = (c.lead * pages) + 1 in
        ([| pool; c.hk; p; c.dk |], [| pool; c.hk; p; c.dv |])
  in
  (* Values rounded to the case's dtype, as float32 and float64. *)
  let rounded x = Nx.cast Nx.float32 (Nx.cast dt x) in
  let q = rounded (draw c 1 [| c.lead; c.hq; c.tq; c.dk |]) in
  let k = rounded (draw c 2 kshape) in
  let v = draw c 3 vshape in
  let v = rounded (if c.positive then Nx.add_s (Nx.abs v) 0.01 else v) in
  let v =
    if not c.zeros then v
    else
      let a = Nx.to_array v in
      let key i = i / max 1 c.dv mod c.tk in
      let late i = key i >= Int64.to_int zeros_from in
      Nx.create Nx.float32 vshape (Array.mapi (fun i x -> if late i then -0. else x) a)
  in
  let v =
    if not c.faint then v
    else
      let a = Nx.to_array v in
      let first i = i / max 1 c.dv mod c.tk = 0 in
      Nx.create Nx.float32 vshape (Array.mapi (fun i x -> if first i then 0. else x) a)
  in
  let table =
    match c.page with
    | None -> None
    | Some _ ->
        let pool = (c.lead * pages) + 1 in
        Some
          (Nx.create Nx.int64 [| c.lead; pages |]
             (Array.init (c.lead * pages) (fun i ->
                  if c.holes && i mod 3 = 1 then (if i mod 2 = 0 then -1L else Int64.of_int pool)
                  else Int64.of_int ((i * 7 + c.seed) mod pool))))
  in
  let lengths =
    Option.map
      (fun l -> Nx.create Nx.int64 lead (Array.map Int64.of_int l))
      c.lengths
  in
  let docs =
    let ids n = Nx.create Nx.int64 [| n |] (Array.init n (fun i -> Int64.of_int (i * 3 / 40))) in
    (ids c.tq, ids c.tk)
  in
  (* Each query's keys from [span] before its centre to one past it, the
     centres rising along the queries with a jitter, shifted by the lead
     index: a tile of rows sees the keys of some tiles whole, of some in
     part, and of others none. *)
  let spans =
    let st = Random.State.make [| c.seed; 11 |] in
    let shape = [| c.lead; 1; c.tq; 1 |] in
    let centre =
      Array.init (c.lead * c.tq) (fun i ->
          let b = i / max 1 c.tq and t = i mod max 1 c.tq in
          (t * c.tk / max 1 c.tq) + (5 * b) + Random.State.int st 7 - 3)
    in
    let lo = Array.map (fun x -> x - span) centre in
    let hi = Array.map (fun x -> x + 1) centre in
    let wide a = Nx.create Nx.int64 shape (Array.map Int64.of_int a) in
    let narrow a = Nx.create Nx.uint16 shape (Array.map (max 0) a) in
    ((wide lo, wide hi), (narrow lo, narrow hi))
  in
  let positions =
    ( Nx.create Nx.int64 [| c.tq; 1 |]
        (Array.init c.tq (fun i -> Int64.of_int ((c.tk / 2) + i))),
      Nx.create Nx.int64 [| 1; c.tk |] (Array.init c.tk Int64.of_int) )
  in
  let blocks =
    let st = Random.State.make [| c.seed; 9 |] in
    let b = Array.init (((c.tq / 4) + 1) * ((c.tk / 4) + 1)) (fun _ -> Random.State.bool st) in
    Nx.create Nx.bool [| c.tq; c.tk |]
      (Array.init (c.tq * c.tk) (fun i ->
           b.((i / c.tk / 4 * ((c.tk / 4) + 1)) + (i mod c.tk / 4))))
  in
  let slopes = Nx.abs (draw c 8 [| c.hq; 1; 1 |]) in
  let kept =
    let st = Random.State.make [| c.seed; 13 |] in
    let shape = [| c.hq; c.tq; c.tk |] in
    Nx.create Nx.bool shape
      (Array.init (numel shape) (fun _ -> Random.State.int st 5 > 0))
  in
  (* NaN at keys outside each row's [[start, length)], which no row reads. *)
  let poisoned x =
    if not (c.nans && (c.lengths <> None || c.starts <> None)) then x
    else
      let s = Nx.shape x in
      let a = Nx.to_array x in
      let per = numel (Array.sub s 1 (Array.length s - 1)) in
      let d = s.(Array.length s - 1) in
      let at l b = match l with Some l -> Some l.(b) | None -> None in
      Array.iteri
        (fun i _ ->
          let b = i / per and key = i mod per / d mod c.tk in
          let past =
            match at c.lengths b with Some l -> key >= l | None -> false
          in
          let before =
            match at c.starts b with Some s -> key < s | None -> false
          in
          if past || before then a.(i) <- Float.nan)
        a;
      Nx.create Nx.float32 s a
  in
  {
    q;
    k;
    v;
    table;
    lengths;
    docs;
    spans;
    positions;
    blocks;
    slopes;
    kept;
    poisoned;
  }

(* The reference's call: the case's eager call, or [dense]'s composition where
   [composed]. *)
let reference ~composed c ~table ~lengths ~docs ~positions ~spans ~blocks
    ~slopes ~kept q k v =
  if composed then
    dense Nx.float64 c ~lengths ~docs ~positions ~spans ~blocks ~slopes ~kept q
      k v
  else
    call Nx.float64 c ~table ~lengths ~docs ~positions ~spans ~blocks ~slopes
      ~kept q k v

(* A law's demands on the cases drawn, which a composed reference's fixed cases
   do not meet. *)
let demand ~composed label cond = if not composed then cover label cond

(* The forward law's constants of case [c] at unit roundoff [u]: [eta], the
   error of a score, from [a], the greatest [|scale Σ q k|], and [b], the
   greatest [|score|], which it returns, with [ln = log tk]. *)
let score_error c ~u =
  let scale = 1. /. Float.sqrt (Float.of_int c.dk) in
  let a = scale *. Float.of_int c.dk in
  let b =
    a
    +. (if c.alibi then Float.of_int (c.tq + c.tk) else 0.)
    +. (if c.rising then 0.25 *. Float.of_int c.tk else 0.)
    +. (if c.zeros then zeros_under else 0.)
    +. if c.faint then faint_under else 0.
  in
  let eta = (Float.of_int ((2 * c.dk) + 4) *. u *. a) +. (2. *. u *. b) in
  (eta, b, Float.log (Float.of_int (max 1 c.tk)))

(* The forward law's [eps], the error of a row's [lse] [l] past its scores'. *)
let lse_error c ~u l =
  let _, _, ln = score_error c ~u in
  (((1.37 *. Float.of_int (c.tk - 1)) +. 19. +. (3. *. ln)) *. u)
  +. (u *. Float.abs l)

(* The forward law's [w] at a row of [lse] [l]: a weight recomputed from [l]
   is within [e{^w} - 1] of its exact value, relatively. *)
let weight_error c ~u l =
  let eta, b, ln = score_error c ~u in
  ((1. +. u) *. ((2. *. eta) +. lse_error c ~u l))
  +. (((2. *. b) +. ln +. 19.) *. u)

let wide_of ?wide c =
  let (F dt) = float_dtype c.dtype in
  Option.value wide ~default:(Nx.Dtype.name dt = "float64")

let law_call (type d) ?wide (module S : Nx.Devices with type d = d) c =
  let (F dt) = float_dtype c.dtype in
  let {
    q;
    k;
    v;
    table;
    lengths;
    docs;
    spans;
    positions;
    blocks;
    slopes;
    kept;
    poisoned;
  } =
    inputs c
  in
  let place x = Nx.place S.on (Nx.cast dt x) in
  let host x = Nx.to_array (Nx.cast Nx.float64 (Nx.place Nx.Host.on x)) in
  let read (o, lse) = (host o, host lse) in
  let qkv = Nx.Ptree.(triple tensor tensor tensor) in
  let x = (place q, place (poisoned k), place (poisoned v)) in
  let compiled (type a) (acc : (float, a) Nx.dtype) : (_, d) Batch.call =
    let f (q, k, v) =
      call acc c ~table ~lengths ~docs ~positions ~spans ~blocks ~slopes ~kept q
        k v
    in
    Batch.call qkv x Nx.Ptree.(pair tensor tensor) f read
  in
  if wide_of ?wide c then compiled Nx.float64 else compiled Nx.float32

let law_check ?(composed = false) ?wide c compiled =
  let cover = demand ~composed in
  cover "paged" (c.page <> None);
  cover "lengths" (c.lengths <> None);
  cover (mask_name c.mask) true;
  cover "a keep" c.keep;
  let wide = wide_of ?wide c in
  let {
    q;
    k;
    v;
    table;
    lengths;
    docs;
    spans;
    positions;
    blocks;
    slopes;
    kept;
    _;
  } =
    inputs c
  in
  let f64 x = Nx.cast Nx.float64 x in
  let reference v =
    let o, lse =
      reference ~composed c ~table ~lengths ~docs ~positions ~spans ~blocks
        ~slopes ~kept (f64 q) (f64 k) (f64 v)
    in
    (Nx.to_array o, Nx.to_array lse)
  in
  let o_ref, lse_ref = reference v in
  let m, _ = reference (Nx.abs v) in
  let o, lse = compiled () in
  (* The bound, nx.mli's: u the accumulator's, u_q the dtype's, values and keys
     within [-1, 1], [a] the greatest |scale Σ q k|, [b] the greatest
     |score|. *)
  let u = if wide then 0x1p-53 else 0x1p-24 in
  let uq = unit_roundoff c.dtype in
  let narrow = uq > 0x1p-20 in
  let eta, b, ln = score_error c ~u in
  let vmax = if c.positive then 1.01 else 1. in
  Array.iteri
    (fun i l ->
      if l = Float.neg_infinity then
        equal
          ~msg:(Printf.sprintf "an empty row's lse at row %d" i)
          float_exact l lse.(i)
      else begin
        let eps = lse_error c ~u l in
        (* The float64 reference's own error, nx.cpu's [ε]
           (Nx_kernels_support.cpu), where it is as wide as the compiled
           call. *)
        let eps_ref =
          if wide then
            (Option.get Nx_kernels_support.cpu.attention).epsilon
              (Nx_array.Dtype.Any Nx_array.Dtype.Float64) (max 1 c.tk) l
          else 0.
        in
        let w = weight_error c ~u l in
        let w_ref = if wide then (2. *. eta) +. eps_ref +. (((2. *. b) +. ln +. 5.) *. u) else 0. in
        Witness.below
          ~msg:(fun () -> Printf.sprintf "lse at row %d" i)
          ~than:(eta +. eps +. (if wide then eta +. eps_ref else 0.) +. 1e-300)
          (Float.abs (l -. lse.(i)));
        for d = 0 to c.dv - 1 do
          let j = (i * c.dv) + d in
          let mj = m.(j) in
          let bound =
            (uq *. Float.abs o_ref.(j))
            +. (1. +. uq)
               *. (Float.expm1 w +. (gamma (c.tk + 1) (2. *. u) *. Float.exp w))
               *. mj
            +. (if wide then
                  (Float.expm1 w_ref +. (gamma (c.tk + 1) (2. *. u) *. Float.exp w_ref)) *. mj
                else 0.)
            +. (if narrow then uq *. mj else 0.)
            +. (if uq = 0x1p-11 then 0x1p-25 *. vmax *. Float.of_int c.tk else 0.)
          in
          Witness.below
            ~msg:(fun () -> Printf.sprintf "o at row %d column %d" i d)
            ~than:(bound +. 1e-300)
            (Float.abs (o.(j) -. o_ref.(j)))
        done
      end)
    lse_ref;
  (* An element of [o] whose every [p |v|] is zero is a sum of zeros:
     [+0] (nx.mli), at a row of no visible key too. *)
  let zero j = m.(j) = 0. in
  cover "a sum of zeros at a row that sees a key"
    (Array.exists Fun.id
       (Array.mapi (fun j _ -> zero j && Float.is_finite lse_ref.(j / c.dv)) m));
  Array.iteri
    (fun j o ->
      if zero j then
        equal
          ~msg:
            (Printf.sprintf "o's bits at row %d column %d, a sum of zeros"
               (j / c.dv) (j mod c.dv))
          Testable.int64 0L (Int64.bits_of_float o))
    o

let law ?composed (module S : Nx.Devices) c =
  law_check ?composed c (fun () ->
      List.hd (Batch.run [ law_call (module S) c ]))

let zero_sums (module S : Nx.Devices) dtype =
  let (F dt) = float_dtype dtype in
  let tq = 32768 and tk = 128 and first = 64 in
  let of_keys f =
    Nx.cast dt (Nx.create Nx.float32 [| 1; tk; 1 |] (Array.init tk f))
  in
  let q = Nx.cast dt (Nx.zeros Nx.float32 [| 1; tq; 1 |]) in
  let k = of_keys (fun _ -> 0.) in
  let v = of_keys (fun j -> if j < first then -1. else -0.) in
  let f (q, k, v) =
    let under (p : _ Nx.pair) s =
      let before = Nx.less p.k (Nx.scalar_like p.k (Int64.of_int first)) in
      Nx.where before (Nx.sub_s s 200.) s
    in
    fst (Nx.attention ~score:under ~acc:Nx.float32 ~kv:(Dense { k; v }) q)
  in
  let place x = Nx.place S.on x in
  let bits o =
    let o = Nx.to_array (Nx.cast Nx.float64 (Nx.place Nx.Host.on o)) in
    List.sort_uniq Int64.compare
      (Array.to_list (Array.map Int64.bits_of_float o))
  in
  let call =
    Batch.call
      Nx.Ptree.(triple tensor tensor tensor)
      (place q, place k, place v)
      Nx.Ptree.tensor f bits
  in
  equal ~msg:"o's bits, each row's"
    (Testable.list Testable.int64)
    [ 0L ]
    (List.hd (Batch.run [ call ]))

(* Gradients

   The gradient in [q], [k] and [v] of [Σ w∘o + Σ w₂∘lse], [lse]'s cotangent
   zero where [lse] is [-∞], against the host's eager gradient of the same
   rounded values in float64. Each pair's exact weight is [p], [Σ_j p = 1]
   at a row with a visible key, [δ = w·o - w₂] and [A = V Σ|w| + |δ|] for
   [V] the greatest [|v|], so that the score's cotangent
   [ds = p (w·v - δ)] is at most [p A]; the other operands lie within
   [[-1, 1]]. To first order, with [W = e{^w} - 1] for the
   forward law's [w] bounding each recomputed weight's relative error, [B]
   the forward law's bound on [o] at [M <= V], and [γ_n = γ(n, 2u)]:
   - [δ] is within [γ_(dv+1) (Σ|w o| + |w₂|) + Σ|w| B];
   - [ds] within [p D], [D = W A + γ_(dv+1) V Σ|w| + Δδ + u_v A], [u_v] the
     operands' unit roundoff where a narrow float's [ds] and [p] are rounded
     once for their products ({!Rune.section-numerics}), and for float16 at
     most [2{^-25}] more a pair, below its smallest normal;
   - [q̄] within [scale (D + γ_(tk+1) A + tk f) + u_q |q̄|], [f] that floor;
   - [k̄] within [scale (Σ_i p (D + γ_(n+1) A) + n f) + u_q |k̄|] and [v̄]
     within [Σ_i p (W + u_v + γ_(n+1)) |w| + n f + u_q |v̄|], over the [n]
     rows that read a key, each [Σ_i p x] the reference's [v̄] of a
     cotangent [x].
   Each result rounds once to [q]'s dtype, [u_q] of it, and for float16 at
   most [f] more below its smallest normal. A float64 case doubles each
   bound for the reference's own error. A share of cases draws [w = 0],
   where [A = |w₂|] and [lse]'s cotangent alone reaches the scores.

   The bounds exclude underflow. A value the accumulator computes below
   its least normal [λ] errs by up to [λ] where the device flushes
   subnormals, and by less where it does not. Per pair that is at most
   [g = (scale (3 dv + 3) V + 5) λ]: scaled, its weight's [λ] times
   [A <= 2 V dv + 1] and [λ] at each of its cotangent's [dv + 1] terms
   and at [ds]; unscaled, [λ] at the scaled cotangent, at [p] and [ds]
   rounded to a narrow dtype, and at the term's product and addition.
   [q̄] and [B] add [tk g], [k̄] and [v̄] [n g], and each result its dtype's
   least normal for its rounding, which under [wide] is the query's, not
   the accumulator's. *)

let lse_alone c = c.seed mod 4 = 1

(* The cotangents of [c]'s [o], zero where [lse]'s is alone, and of its
   [lse]. *)
let cotangents c =
  let (F dt) = float_dtype c.dtype in
  let rounded x = Nx.cast Nx.float32 (Nx.cast dt x) in
  let wo = rounded (draw c 4 [| c.lead; c.hq; c.tq; c.dv |]) in
  let wo = if lse_alone c then Nx.zeros_like wo else wo in
  (wo, rounded (draw c 5 [| c.lead; c.hq; c.tq |]))

(* The gradient in [q], [k] and [v] of [Σ w∘o + Σ w₂∘lse] at
   [[q; k; v; w; w₂]], accumulated in [acc]. *)
let gradient (type a s d) ?(keep = true) (acc : (float, a) Nx.dtype) ~composed c
    i (xs : (float, s, d) Nx.t list) =
  let { table; lengths; docs; spans; positions; blocks; slopes; kept; _ } = i in
  let c = { c with keep = c.keep && keep } in
  let loss wo wl q k v =
    let o, lse =
      if composed then
        dense acc c ~lengths ~docs ~positions ~spans ~blocks ~slopes ~kept q k v
      else
        call acc c ~table ~lengths ~docs ~positions ~spans ~blocks ~slopes ~kept
          q k v
    in
    let finite x = Nx.where (Nx.isfinite x) x (Nx.zeros_like x) in
    Nx.add
      (Nx.sum (Nx.mul (Nx.cast acc wo) (Nx.cast acc o)))
      (Nx.sum (Nx.mul (Nx.cast acc wl) (finite lse)))
  in
  match xs with
  | [ q; k; v; wo; wl ] ->
      Rune.grad
        Nx.Ptree.(list tensor)
        (function
          | [ q; k; v ] -> loss wo wl q k v
          | _ -> invalid_arg "Attentions.gradient")
        [ q; k; v ]
  | _ -> invalid_arg "Attentions.gradient"

(* [f] of the lists [xs] on [s]'s devices as a call whose results read as
   float64. *)
let lists_call (type s d) f (xs : (float, s, d) Nx.t list) :
    (float array list, d) Batch.call =
  let host x = Nx.to_array (Nx.cast Nx.float64 (Nx.place Nx.Host.on x)) in
  Batch.call Nx.Ptree.(list tensor) xs Nx.Ptree.(list tensor) f (List.map host)

let grad_call (type d) ?wide (module S : Nx.Devices with type d = d) ~vmap c =
  if
    vmap
    && (c.page <> None || c.lengths <> None || c.starts <> None
      || c.mask = Spans)
  then
    invalid_arg
      "Attentions.grad_call: a mapped case of pages, lengths, starts or spans";
  let (F dt) = float_dtype c.dtype in
  let i = inputs c and wo, wl = cotangents c in
  let place x = Nx.place S.on (Nx.cast dt x) in
  let compiled (type a) (acc : (float, a) Nx.dtype) =
    let f xs = gradient acc ~composed:false c i xs in
    lists_call
      (if vmap then
         Rune.vmap Nx.Ptree.(list tensor @-> returns (list tensor)) f
       else f)
      [
        place i.q;
        place (i.poisoned i.k);
        place (i.poisoned i.v);
        place wo;
        place wl;
      ]
  in
  if wide_of ?wide c then compiled Nx.float64 else compiled Nx.float32

let grad_check ?(composed = false) ?wide ~vmap c compiled =
  let cover = demand ~composed in
  let (F dt) = float_dtype c.dtype in
  let wide = wide_of ?wide c in
  let u = if wide then 0x1p-53 else 0x1p-24 in
  let uq = unit_roundoff c.dtype in
  let narrow = uq > 0x1p-20 in
  let half = uq = 0x1p-11 in
  if not vmap then begin
    cover "paged" (c.page <> None);
    cover "lengths" (c.lengths <> None);
    cover "NaN past each row's length" (c.nans && c.lengths <> None)
  end;
  cover (mask_name c.mask) true;
  cover "a keep" c.keep;
  (* The derivative's kernels take such a case on a GPU whose tensor core
     chains ({!Rune.section-numerics}); only the bench rows pin that they
     run. *)
  cover "a narrow float of the kernels' shapes"
    (narrow && c.page = None && (not c.alibi) && c.tq > 0 && c.tk > 0
     && c.dk > 0 && c.dv > 0);
  cover "heads of the kernels past 64 dimensions"
    (narrow && c.page = None && (not c.alibi) && c.tq > 0 && c.tk > 0
     && (c.dk > 64 || c.dv > 64));
  cover "lse's cotangent alone" (lse_alone c);
  let i = inputs c and wo, wl = cotangents c in
  let {
    q;
    k;
    v;
    table;
    lengths;
    docs;
    spans;
    positions;
    blocks;
    slopes;
    kept;
    _;
  } =
    i
  in
  let f64 x = Nx.cast Nx.float64 x in
  let reference_grad ?keep wo wl =
    gradient ?keep Nx.float64 ~composed c i [ f64 q; f64 k; f64 v; wo; wl ]
  in
  let refs = List.map Nx.to_array (reference_grad (f64 wo) (f64 wl)) in
  let gs = compiled () in
  let o_ref, lse_ref =
    let o, lse =
      reference ~composed c ~table ~lengths ~docs ~positions ~spans ~blocks
        ~slopes ~kept (f64 q) (f64 k) (f64 v)
    in
    (Nx.to_array o, Nx.to_array lse)
  in
  let scale = 1. /. Float.sqrt (Float.of_int c.dk) in
  let rows = c.lead * c.hq * c.tq in
  let wo_a = Nx.to_array (f64 wo) and wl_a = Nx.to_array (f64 wl) in
  let vmax = if c.positive then 1.01 else 1. in
  let least = if wide then 0x1p-1022 else 0x1p-126 in
  (* The result's rounding floor: under [wide], that of the query's dtype,
     the result's, rather than the accumulator's. *)
  let result_least =
    if not wide then least
    else
      match Nx.Dtype.name dt with
      | "float64" -> 0x1p-1022
      | "float16" -> 0x1p-14
      | _ -> 0x1p-126
  in
  let floor = if half then 0x1p-25 else 0. in
  let under = ((scale *. Float.of_int ((3 * c.dv) + 3) *. vmax) +. 5.) *. least in
  let uv = if narrow then uq else 0. in
  let n = c.lead * c.tq * (c.hq / max 1 c.hk) in
  let ga = Array.make rows 0. and gd = Array.make rows 0. and wr = Array.make rows 0. in
  (* A row of no visible key has no weight: its terms stay zero. *)
  for i = 0 to rows - 1 do
    let l = lse_ref.(i) in
    if Float.is_finite l then begin
    let w = weight_error c ~u l in
    let big_w = Float.expm1 w in
    let sw = ref 0. and swo = ref 0. and omax = ref 0. in
    for d = 0 to c.dv - 1 do
      let j = (i * c.dv) + d in
      sw := !sw +. Float.abs wo_a.(j);
      swo := !swo +. Float.abs (wo_a.(j) *. o_ref.(j));
      omax := Float.max !omax (Float.abs o_ref.(j))
    done;
    let delta =
      let s = ref 0. in
      for d = 0 to c.dv - 1 do
        s := !s +. (wo_a.((i * c.dv) + d) *. o_ref.((i * c.dv) + d))
      done;
      !s -. wl_a.(i)
    in
    let bo =
      (uq *. !omax)
      +. (vmax
          *. (((1. +. uq) *. (big_w +. (gamma (c.tk + 1) (2. *. u) *. Float.exp w)))
             +. uv +. (floor *. Float.of_int c.tk)))
      +. (under *. Float.of_int c.tk)
    in
    let aa = (vmax *. !sw) +. Float.abs delta in
    let dd =
      (gamma (c.dv + 1) (2. *. u) *. (!swo +. Float.abs wl_a.(i))) +. (!sw *. bo)
    in
    ga.(i) <- aa;
    gd.(i) <-
      (big_w *. aa) +. (gamma (c.dv + 1) (2. *. u) *. vmax *. !sw) +. dd +. (uv *. aa);
    wr.(i) <- big_w
    end
  done;
  (* [Σ_i κ p x_i] as the reference's [v̄] of the cotangent [x], of values of one
     column where [c]'s have none: the weights do not read the values.
     [~keep:false] sums over every visible pair, [κ = 1], as k̄'s terms take: a
     dropped pair's [s̄ = -p δ] reaches k̄, not v̄. *)
  let cols = max 1 c.dv in
  let summed ?keep x =
    let x = Nx.create Nx.float64 [| c.lead; c.hq; c.tq; cols |] x in
    let wl = Nx.zeros_like (f64 wl) in
    if c.dv > 0 then Nx.to_array (List.nth (reference_grad ?keep x wl) 2)
    else
      let v1 = Nx.zeros Nx.float64 [| c.lead; c.hk; c.tk; 1 |] in
      Nx.to_array
        (List.nth
           (gradient ?keep Nx.float64 ~composed c i
              [ f64 q; f64 k; v1; x; wl ])
           2)
  in
  let k_terms =
    summed ~keep:false
      (Array.init (rows * cols) (fun j ->
           let i = j / cols in
           gd.(i) +. (gamma (n + 1) (2. *. u) *. ga.(i))))
  in
  let v_terms =
    if c.dv = 0 then [||]
    else
      summed
        (Array.init (rows * c.dv) (fun j ->
             let i = j / c.dv in
             (wr.(i) +. uv +. gamma (n + 1) (2. *. u)) *. Float.abs wo_a.(j)))
  in
  let twice x = if wide then 2. *. x else x in
  let check name refs gs bound =
    equal ~msg:(name ^ "'s elements") Testable.int (Array.length refs) (Array.length gs);
    Array.iteri
      (fun j r ->
        Witness.below
          ~msg:(fun () -> Printf.sprintf "%s at %d" name j)
          ~than:(twice (bound j +. (uq *. Float.abs r) +. floor +. result_least) +. 1e-300)
          (Float.abs (gs.(j) -. r)))
      refs
  in
  match (refs, gs) with
  | [ rq; rk; rv ], [ cq; ck; cv ] ->
      check "q̄" rq cq (fun j ->
          let i = j / max 1 c.dk in
          scale *. (gd.(i) +. (gamma (c.tk + 1) (2. *. u) *. ga.(i)) +. (floor *. Float.of_int c.tk))
          +. (under *. Float.of_int c.tk));
      (* A key's row of [k̄] or [v̄] is the [j / d]th, its [Σ_i p x] the
         reference's column 0 there. *)
      let row d j = j / max 1 d * cols in
      check "k̄" rk ck (fun j ->
          (scale *. (k_terms.(row c.dk j) +. (floor *. Float.of_int n)))
          +. (under *. Float.of_int n));
      check "v̄" rv cv (fun j ->
          v_terms.(j) +. ((floor +. under) *. Float.of_int n))
  | _ -> invalid_arg "Attentions.grad_check"

let grad_law ?composed ?wide (module S : Nx.Devices) ~vmap c =
  grad_check ?composed ?wide ~vmap c (fun () ->
      List.hd (Batch.run [ grad_call ?wide (module S) ~vmap c ]))

(* Forward mode

   The tangents [ȯ] and [l̇se] of the call along tangents of the query, the keys
   and the values, or of a strict subset of them, the others constant, against
   the host's eager tangents of the same rounded values in float64. Each
   pair's exact weight is [p], [κ = 1] at a kept pair and [0] at the others,
   and its score's tangent [ṡ = J scale (q̇·k + q·k̇)] for the score program's
   derivative [|J| <= 1], so that [|ṡ| <= A = scale (|q̇|·|k| + |q|·|k̇|)].
   Then [ȯ = Σ_j κ (p v̇ + ṙ v) - l̇se o] and [l̇se = Σ_j ṙ], [ṙ = p ṡ]. To
   first order, with [W], [γ_n = γ(n, 2u)] and [u_v] the gradient law's:
   - [ṡ] is within [E = γ_(2dk+2) A], and [ṙ] within [R = p ((W + 2u) A + E)]
     and at most [R' = p (1 + W) (A + E)];
   - [ȯ]'s sums are within [Σ_j κ (p (W + u_v + γ_(tk+1)) |v̇| + (R + (u_v +
     γ_(tk+1)) R') |v|)], and [l̇se] within [L = Σ_j (R + γ_(tk+1) R')];
   - [ȯ] is within those and [L (|o| + B) + B Σ_j p A + u (|ȯ| + 2 |l̇se o|)],
     for [B] the gradient law's bound on [o].
   [ȯ] rounds once to [q]'s dtype, [u_q] of it; the floors are the gradient
   law's, [tk g] a result. A float64 case doubles each bound. The bound reads
   the weights of [dense], so a case's keys are dense. *)

(* The operands with a tangent, by [c]'s seed: all, the query, the keys and
   values, or the values. *)
let picked c =
  match c.seed mod 4 with
  | 0 -> [ 0; 1; 2 ]
  | 1 -> [ 0 ]
  | 2 -> [ 1; 2 ]
  | _ -> [ 2 ]

let picks c xs = List.filteri (fun i _ -> List.mem i (picked c)) xs

(* A tangent of each of [i]'s operands. *)
let dots c i =
  let (F dt) = float_dtype c.dtype in
  let rounded x = Nx.cast Nx.float32 (Nx.cast dt x) in
  List.mapi
    (fun j x -> rounded (draw c (14 + j) (Nx.shape x)))
    [ i.q; i.k; i.v ]

(* The tangents of [[o; lse]] in [acc] at [[q; k; v]] along [ts], the picked
   operands'. *)
let tangent (type a s d) (acc : (float, a) Nx.dtype) ~composed c i
    (xs : (float, s, d) Nx.t list) ts =
  let { table; lengths; docs; spans; positions; blocks; slopes; kept; _ } = i in
  let f ys =
    let at i x =
      match List.find_index (( = ) i) (picked c) with
      | Some j -> List.nth ys j
      | None -> x
    in
    match List.mapi at xs with
    | [ q; k; v ] ->
        let o, lse =
          if composed then
            dense acc c ~lengths ~docs ~positions ~spans ~blocks ~slopes ~kept q
              k v
          else
            call acc c ~table ~lengths ~docs ~positions ~spans ~blocks ~slopes
              ~kept q k v
        in
        [ Nx.cast acc o; lse ]
    | _ -> invalid_arg "Attentions.tangent"
  in
  snd (Rune.jvp Nx.Ptree.(list tensor) Nx.Ptree.(list tensor) f (picks c xs) ts)

let jvp_call (type d) ?wide (module S : Nx.Devices with type d = d) c =
  if c.page <> None then invalid_arg "Attentions.jvp_call: a paged case";
  let (F dt) = float_dtype c.dtype in
  let i = inputs c in
  let place x = Nx.place S.on (Nx.cast dt x) in
  let poison j x = if j = 0 then x else i.poisoned x in
  let xs = List.mapi poison [ i.q; i.k; i.v ]
  and ts = picks c (List.mapi poison (dots c i)) in
  let compiled (type a) (acc : (float, a) Nx.dtype) =
    lists_call
      (fun xs ->
        tangent acc ~composed:false c i (List.take 3 xs) (List.drop 3 xs))
      (List.map place (xs @ ts))
  in
  if wide_of ?wide c then compiled Nx.float64 else compiled Nx.float32

let jvp_check ?(composed = false) ?wide c compiled =
  let cover = demand ~composed in
  let (F dt) = float_dtype c.dtype in
  let wide = wide_of ?wide c in
  let u = if wide then 0x1p-53 else 0x1p-24 in
  let uq = unit_roundoff c.dtype in
  let narrow = uq > 0x1p-20 in
  let half = uq = 0x1p-11 in
  cover "lengths" (c.lengths <> None);
  cover "starts" (c.starts <> None);
  cover (mask_name c.mask) true;
  cover "a keep" c.keep;
  cover "a narrow float of the kernels' shapes"
    (narrow && (not c.alibi) && c.tq > 0 && c.tk > 0 && c.dk > 0 && c.dv > 0);
  let picked = picked c in
  cover "tangents of all three" (List.length picked = 3);
  cover "tangents of a strict subset" (List.length picked < 3);
  let i = inputs c in
  let {
    q;
    k;
    v;
    table;
    lengths;
    docs;
    spans;
    positions;
    blocks;
    slopes;
    kept;
    _;
  } =
    i
  in
  let dots = dots c i in
  let f64 x = Nx.cast Nx.float64 x in
  let refs =
    List.map Nx.to_array
      (tangent Nx.float64 ~composed c i
         (List.map f64 [ q; k; v ])
         (picks c (List.map f64 dots)))
  in
  let ys = compiled () in
  let o_ref =
    Nx.to_array
      (fst
         (reference ~composed c ~table ~lengths ~docs ~positions ~spans ~blocks
            ~slopes ~kept (f64 q) (f64 k) (f64 v)))
  in
  (* The bound's terms over every pair, [[lead; hq; tq; tk]]. *)
  (* No key: no weight, every row's [lse] [-∞]. *)
  let p, keep, lse =
    if c.tk = 0 then
      ( Nx.zeros Nx.float64 [| c.lead; c.hq; c.tq; 0 |],
        None,
        Nx.full Nx.float64 [| c.lead; c.hq; c.tq |] Float.neg_infinity )
    else
      weights Nx.float64 c ~lengths ~docs ~positions ~spans ~blocks ~slopes
        ~kept (f64 q) (f64 k)
  in
  let kappa =
    match keep with
    | None -> Nx.ones_like p
    | Some m -> Nx.cast Nx.float64 m
  in
  let given i =
    let x = f64 (List.nth dots i) in
    if List.mem i picked then x else Nx.zeros_like x
  in
  let abs x = Nx.abs (f64 x) in
  let scale = 1. /. Float.sqrt (Float.of_int c.dk) in
  let by_keys x y =
    Nx.matmul x (Nx.matrix_transpose (key_heads c Nx.float64 y c.dk))
  in
  let a =
    Nx.mul_s
      (Nx.add
         (by_keys (Nx.abs (given 0)) (abs k))
         (by_keys (abs q) (Nx.abs (given 1))))
      scale
  in
  let lse_a = Nx.to_array lse in
  let rows = c.lead * c.hq * c.tq in
  let big_w =
    Nx.create Nx.float64 [| c.lead; c.hq; c.tq; 1 |]
      (Array.map
         (fun l ->
           if Float.is_finite l then Float.expm1 (weight_error c ~u l) else 0.)
         lse_a)
  in
  let uv = if narrow then uq else 0. in
  let gt = gamma (c.tk + 1) (2. *. u) in
  let e = Nx.mul_s a (gamma ((2 * c.dk) + 2) (2. *. u)) in
  let r = Nx.mul p (Nx.add (Nx.mul (Nx.add_s big_w (2. *. u)) a) e) in
  let r' = Nx.mul (Nx.mul p (Nx.add_s big_w 1.)) (Nx.add a e) in
  let sums x y = Nx.matmul x (key_heads c Nx.float64 y c.dv) in
  let acc_err =
    Nx.add
      (sums
         (Nx.mul kappa (Nx.mul p (Nx.add_s big_w (uv +. gt))))
         (Nx.abs (given 2)))
      (sums (Nx.mul kappa (Nx.add r (Nx.mul_s r' (uv +. gt)))) (abs v))
  in
  let l_err = Nx.sum ~axes:[ 3 ] (Nx.add r (Nx.mul_s r' gt)) in
  let pa = Nx.sum ~axes:[ 3 ] (Nx.mul p a) in
  let acc_err = Nx.to_array acc_err and l_err = Nx.to_array l_err in
  let pa = Nx.to_array pa and big_w = Nx.to_array big_w in
  let vmax = if c.positive then 1.01 else 1. in
  let least = if wide then 0x1p-1022 else 0x1p-126 in
  let result_least =
    if not wide then least
    else
      match Nx.Dtype.name dt with
      | "float64" -> 0x1p-1022
      | "float16" -> 0x1p-14
      | _ -> 0x1p-126
  in
  let floor = if half then 0x1p-25 else 0. in
  let under = ((scale *. Float.of_int ((3 * c.dv) + 3) *. vmax) +. 5.) *. least in
  let floors = Float.of_int c.tk *. (floor +. under) in
  let twice x = if wide then 2. *. x else x in
  match (refs, ys) with
  | [ ro; rl ], [ co; cl ] ->
      equal ~msg:"ȯ's elements" Testable.int (Array.length ro) (Array.length co);
      for i = 0 to rows - 1 do
        let finite = Float.is_finite lse_a.(i) in
        let omax = ref 0. in
        for d = 0 to c.dv - 1 do
          omax := Float.max !omax (Float.abs o_ref.((i * c.dv) + d))
        done;
        let w = if finite then weight_error c ~u lse_a.(i) else 0. in
        let b =
          (uq *. !omax)
          +. (vmax
              *. (((1. +. uq) *. (big_w.(i) +. (gt *. Float.exp w)))
                 +. uv +. (floor *. Float.of_int c.tk)))
          +. (under *. Float.of_int c.tk)
        in
        for d = 0 to c.dv - 1 do
          let j = (i * c.dv) + d in
          let o = Float.abs o_ref.(j) in
          let bound =
            acc_err.(j) +. (l_err.(i) *. (o +. b)) +. (pa.(i) *. b)
            +. (u *. (Float.abs ro.(j) +. (2. *. Float.abs rl.(i) *. o)))
            +. floors
          in
          Witness.below
            ~msg:(fun () -> Printf.sprintf "ȯ at %d" j)
            ~than:
              (twice (bound +. (uq *. Float.abs ro.(j)) +. floor +. result_least)
              +. 1e-300)
            (Float.abs (co.(j) -. ro.(j)))
        done;
        if finite then
          Witness.below
            ~msg:(fun () -> Printf.sprintf "l̇se at %d" i)
            ~than:(twice (l_err.(i) +. floors +. least) +. 1e-300)
            (Float.abs (cl.(i) -. rl.(i)))
      done
  | _ -> invalid_arg "Attentions.jvp_check"

(* The compiled gradient in each strict subset of the query, keys and values,
   the others captured, against the compiled gradient in all three: each
   cotangent the subset's call returns is the full call's for that operand, bit
   for bit, as both compute it with the same kernels or operations. *)
let subsets_law (module S : Nx.Devices) c =
  let (F dt) = float_dtype c.dtype in
  let {
    q;
    k;
    v;
    table;
    lengths;
    docs;
    spans;
    positions;
    blocks;
    slopes;
    kept;
    _;
  } =
    inputs c
  in
  let place x = Nx.place S.on (Nx.cast dt x) in
  let wo = place (draw c 4 [| c.lead; c.hq; c.tq; c.dv |]) in
  let wl = place (draw c 5 [| c.lead; c.hq; c.tq |]) in
  let xs = [ place q; place k; place v ] in
  let acc = Nx.float32 in
  let loss = function
    | [ q; k; v ] ->
        let o, lse =
          call acc c ~table ~lengths ~docs ~positions ~spans ~blocks ~slopes
            ~kept q k v
        in
        let finite x = Nx.where (Nx.isfinite x) x (Nx.zeros_like x) in
        Nx.add
          (Nx.sum (Nx.mul (Nx.cast acc wo) (Nx.cast acc o)))
          (Nx.sum (Nx.mul (Nx.cast acc wl) (finite lse)))
    | _ -> invalid_arg "Attentions.subsets_law"
  in
  (* [xs] with [ys] at the positions [picked]. *)
  let whole picked ys =
    List.mapi
      (fun i x ->
        match List.find_index (Int.equal i) picked with
        | Some j -> List.nth ys j
        | None -> x)
      xs
  in
  let compiled picked =
    let f ys =
      Rune.grad Nx.Ptree.(list tensor) (fun ys -> loss (whole picked ys)) ys
    in
    let g = Rune.jit Nx.Ptree.(list tensor @-> returns (list tensor)) f in
    let gs = g (List.map (List.nth xs) picked) in
    List.map (fun x -> Nx.to_array (Nx.place Nx.Host.on x)) gs
  in
  Compiled.set S.v;
  let full = Array.of_list (compiled [ 0; 1; 2 ]) in
  let names = [| "q"; "k"; "v" |] in
  List.iter
    (fun picked ->
      let over = String.concat " " (List.map (Array.get names) picked) in
      List.iter2
        (fun i g ->
          equal
            ~msg:(Printf.sprintf "%s's over %s" names.(i) over)
            Testable.(array float_exact)
            full.(i) g)
        picked (compiled picked))
    [ [ 0 ]; [ 1 ]; [ 2 ]; [ 0; 1 ]; [ 0; 2 ]; [ 1; 2 ] ]

(* Widths of keys and values over which a kernel that computes one operand's
   cotangent alone holds other lanes than one that computes several: the order
   of a sum's terms must not follow them. *)
let subset_examples =
  let b = base (Nx.Dtype.Any Nx.float32) in
  [
    { b with mask = Unmasked };
    { b with mask = Unmasked; tq = 40; tk = 48; dk = 32; dv = 16 };
    { b with mask = Unmasked; tq = 40; tk = 48; dk = 16; dv = 64 };
    { b with mask = Unmasked; tq = 40; tk = 48; dk = 24; dv = 40 };
    { b with page = Some 16; holes = true; tq = 40; tk = 64 };
  ]

(* Heads of every size

   Each head dimension once per dtype, keys and values alike, then wide keys
   over narrow values and the reverse, each under its own mask and with lengths,
   over 70 keys and 70 rows a head: two tiles of 64 keys, and of a group's
   rows. *)

let head_dims = [ 36; 64; 110; 160; 256; 1024 ]

let heads dtypes =
  let masks = [| Causal; Window; Documents; Positions; Spans; Reach |] in
  let case dt i (dk, dv) =
    {
      (base dt) with
      lead = 2;
      hq = 4;
      hk = 2;
      tq = 70;
      tk = 70;
      dk;
      dv;
      mask = masks.(i mod Array.length masks);
      lengths = Some [| 70; 45 |];
      seed = i;
    }
  in
  let dims = List.map (fun d -> (d, d)) head_dims @ [ (256, 36); (64, 1024) ] in
  List.concat_map (fun dt -> List.mapi (case dt) dims) dtypes

(* The name, sink and renderer of each of the kernels [ks], and of each member
   of a launch in its place: tolk runs the derivative's kernels that fit one
   launch as one. *)
let members ks =
  let member r m =
    let sink = Tolk.Ops.body m in
    match Tolk.Ops.arg sink with
    | Kernel k -> (k.name, sink, r)
    | _ -> assert false
  in
  List.concat_map
    (fun (k : Tolk.Compile.kernel) ->
      if Tolk.Shape.is_launch k.ast then
        List.map (member k.renderer) (Tolk.Ops.src k.ast)
      else [ (k.name, k.ast, k.renderer) ])
    ks

let names ks = List.map (fun (n, _, _) -> n) (members ks)

(* Results as their kernels wrote them

   rune.mli: a result that a kernel of its own computes lies in the storage
   that kernel writes. A call of attention, and on a tensor core of its
   fused gradient, so compiles attention's kernels alone. *)

let uncopied ?(dims = 64) (module S : Nx.Devices) ~grad dtype =
  let (F dt) = float_dtype dtype in
  let c = base dtype in
  let shape = [| 2; 4; 64; dims |] in
  let place salt = Nx.place S.on (Nx.cast dt (draw c salt shape)) in
  let q = place 1 and k = place 2 and v = place 3 and g = place 4 in
  let qkv = Nx.Ptree.(triple tensor tensor tensor) in
  let attend (q, k, v) =
    fst (Nx.attention ~acc:Nx.float32 ~kv:(Dense { k; v }) q)
  in
  let names f = names (snd (Tolk.Compile.kernels f)) in
  let own msg ks =
    equal ~msg
      Testable.(list string)
      []
      (List.filter (fun n -> not (String.starts_with ~prefix:"attention" n)) ks)
  in
  let forward = Rune.jit Nx.Ptree.(qkv @-> returns tensor) attend in
  own "the forward's other kernels"
    (names (fun () -> Nx.sync (forward (q, k, v))));
  if grad then
    (* Cotangents of [o] and [lse] both, which the derivative's kernels
       read: one of [lse] alone would be zeros, stored by a kernel of
       their own. *)
    let l = Nx.place S.on (draw c 5 (Array.sub shape 0 3)) in
    let both (q, k, v) = Nx.attention ~acc:Nx.float32 ~kv:(Dense { k; v }) q in
    let two = Nx.Ptree.(pair tensor tensor) in
    let step x g = snd (Rune.vjp qkv two both x) g in
    let backward = Rune.jit Nx.Ptree.(qkv @-> two @-> returns qkv) step in
    own "the gradient's other kernels"
      (names (fun () ->
           let a, b, d = backward (q, k, v) (g, l) in
           Nx.sync a;
           Nx.sync b;
           Nx.sync d))

(* Whether, on [r], a call over queries and keys of [dt] shaped [q] and [k]
   takes the same tiles over values of no column and over values of as many
   columns as its keys' dimensions: as many keys a tile, in as many runs.
   Its derivative's tiles are the same, since they grow past 64 dimensions
   of keys or values. *)
let same_tiles r dt ~q ~k =
  let tiles dv = Rune.attention_tiles r dt ~q ~k ~dv in
  tiles q.(Array.length q - 1) = tiles 0

(* An lse-only call: attention over values of no column, as a call whose
   output is its [lse] alone. Where the full call takes the same tiles and
   runs, [same], its [lse] and its gradient in the query and keys from an
   [l̄se] cotangent alone are the full call's bits with [ō = 0]: the full
   call adds exact zeros for its values' columns. *)
let lse_only (module S : Nx.Devices) ~bits:same ~rows ~dims dtype =
  let (F dt) = float_dtype dtype in
  let shape = [| rows; 4; 256; dims |] in
  (* Values in [-1, 1) drawn by Nx.Rng in one call: [draw]'s OCaml draw per
     element is slow at these 28 million. *)
  let draw salt s =
    let u = Nx.Rng.uniform ~key:(Nx.Rng.key salt) Nx.float32 s in
    Nx.sub_s (Nx.mul_s u 2.) 1.
  in
  let place salt s = Nx.place S.on (Nx.cast dt (draw salt s)) in
  let q = place 1 shape and k = place 2 shape and v = place 3 shape in
  let none = Nx.place S.on (Nx.zeros dt [| rows; 4; 256; 0 |]) in
  let none0 = Nx.place S.on (Nx.zeros dt [| rows; 4; 256; 0 |]) in
  let bl = Nx.place S.on (draw 5 [| rows; 4; 256 |]) in
  let bo = Nx.place S.on (Nx.zeros dt shape) in
  let qkv = Nx.Ptree.(triple tensor tensor tensor) in
  let two = Nx.Ptree.(pair tensor tensor) in
  let both (q, k, v) = Nx.attention ~acc:Nx.float32 ~kv:(Dense { k; v }) q in
  let step x g =
    let (o, lse), back = Rune.vjp qkv two both x in
    (o, lse, back g)
  in
  let three = Nx.Ptree.(triple tensor tensor qkv) in
  let f = Rune.jit Nx.Ptree.(qkv @-> two @-> returns three) step in
  let host x = Nx.to_array (Nx.cast Nx.float64 (Nx.place Nx.Host.on x)) in
  let _, lse, (bq, bk, _) = f (q, k, v) (bo, bl) in
  let (), ks =
    Tolk.Compile.kernels (fun () ->
        let o0, lse0, (bq0, bk0, bv0) = f (q, k, none) (none0, bl) in
        let bits = Testable.(array float_exact) in
        equal ~msg:"no output columns" Testable.int 0 (Nx.numel o0);
        equal ~msg:"no value cotangent columns" Testable.int 0 (Nx.numel bv0);
        if same then begin
          equal ~msg:"lse" bits (host lse) (host lse0);
          equal ~msg:"the query's cotangent" bits (host bq) (host bq0);
          equal ~msg:"the keys' cotangent" bits (host bk) (host bk0)
        end)
  in
  names ks

(* {!lse_only}'s call of [rows] batches holds rune's bound: its [lse] and its
   gradient from an [l̄se] cotangent alone, which the gradient law takes at seed
   1. The laws run at one batch, checked first to take as many keys a tile: its
   values fit one block, so its warps do not change with its batches, and fewer
   batches move only its runs. *)
let lse_only_bound (module S : Nx.Devices) r dtype ~rows ~dims =
  let c =
    {
      (base dtype) with
      lead = 1;
      hq = 4;
      hk = 4;
      tq = 256;
      tk = 256;
      dk = dims;
      dv = 0;
      mask = Unmasked;
      seed = 1;
    }
  in
  let keys lead =
    let shape = [| lead; 4; 256; dims |] in
    Option.map fst (Rune.attention_tiles r dtype ~q:shape ~k:shape ~dv:0)
  in
  equal ~msg:"keys a tile" Testable.(option int) (keys rows) (keys c.lead);
  law ~composed:true (module S) c;
  grad_law ~composed:true (module S) ~vmap:false c

(* A call returning one attention's [o] twice, and transposed, returns
   three arrays of [o]'s elements that share no memory. *)
let apart (module S : Nx.Devices) dtype =
  let (F dt) = float_dtype dtype in
  let c = base dtype in
  let shape = [| 1; 2; 16; 32 |] in
  let place salt = Nx.place S.on (Nx.cast dt (draw c salt shape)) in
  let q = place 1 and k = place 2 and v = place 3 in
  let swap = Nx.transpose ~axes:[ 0; 1; 3; 2 ] in
  let f q k v =
    let o, _ = Nx.attention ~acc:Nx.float32 ~kv:(Dense { k; v }) q in
    (o, o, swap o)
  in
  let three = Nx.Ptree.(triple tensor tensor tensor) in
  let g =
    Rune.jit Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns three) f
  in
  let a, b, t = g q k v in
  let host x = Nx.to_array (Nx.cast Nx.float32 (Nx.place Nx.Host.on x)) in
  let o = host a in
  equal ~msg:"the second" (Testable.array Testable.float_exact) o (host b);
  equal ~msg:"the transposed"
    (Testable.array Testable.float_exact)
    o
    (host (swap t));
  let memory y = Nx_array.buffer (Option.get (Nx.Repr.array ~by:"test" y)) in
  let shared x y = Rig.Buffer.overlaps (memory x) (memory y) in
  equal ~msg:"the first and the second share memory" Testable.bool false
    (shared a b);
  equal ~msg:"the first and the transposed share memory" Testable.bool false
    (shared a t);
  equal ~msg:"the second and the transposed share memory" Testable.bool false
    (shared b t)

(* A call stacking two attentions' [o] along [axis]: along the first, each
   attention's kernel writes its row of the stack, so the call compiles
   attention's kernels alone; along any, the stack holds the bits of each
   attention compiled on its own, a stack a GPU stores permuted copied. *)
let stacked ?(axis = 0) (module S : Nx.Devices) dtype =
  let (F dt) = float_dtype dtype in
  let c = base dtype in
  let shape = [| 2; 4; 64; 64 |] in
  let place salt = Nx.place S.on (Nx.cast dt (draw c salt shape)) in
  let q = place 1 and q' = place 4 and k = place 2 and v = place 3 in
  let attend q k v =
    fst (Nx.attention ~acc:Nx.float32 ~kv:(Dense { k; v }) q)
  in
  let host x = Nx.to_array (Nx.cast Nx.float32 (Nx.place Nx.Host.on x)) in
  let one =
    Rune.jit Nx.Ptree.(tensor @-> tensor @-> tensor @-> returns tensor) attend
  in
  let pair =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns tensor)
      (fun a b -> Nx.stack ~axis [ a; b ])
  in
  let expected = host (pair (one q k v) (one q' k v)) in
  let two =
    Rune.jit
      Nx.Ptree.(triple tensor tensor tensor @-> tensor @-> returns tensor)
      (fun (q, k, v) q' -> Nx.stack ~axis [ attend q k v; attend q' k v ])
  in
  let r = ref None in
  let (), ks =
    Tolk.Compile.kernels (fun () ->
        let y = two (q, k, v) q' in
        Nx.sync y;
        r := Some y)
  in
  if axis = 0 then
    equal ~msg:"the call's other kernels"
      Testable.(list string)
      []
      (List.filter
         (fun n -> not (String.starts_with ~prefix:"attention" n))
         (names ks));
  equal ~msg:"the bits" (Testable.array Testable.float_exact) expected
    (host (Option.get !r))

(* The gradient of a call whose operands start at no multiple of 16 bytes holds
   the bits of one whose do: [δ]'s kernel reads several elements of [o] and [ō]
   at once, and a GPU faults on such a read off its alignment. [ō] is a view one
   element into a larger array; then [o] is a row of a scan's stack, rows of
   [5 × dims] elements, against the same calls apart. *)
let unaligned ~dims (module S : Nx.Devices) dtype =
  let (F dt) = float_dtype dtype in
  let c = base dtype in
  let shape = [| 1; 1; 5; dims |] in
  let n = 5 * dims in
  let place salt s = Nx.place S.on (Nx.cast dt (draw c salt s)) in
  let q = place 1 shape and k = place 2 shape and v = place 3 shape in
  let bits = Testable.(array float_exact) in
  let host x = Nx.to_array (Nx.cast Nx.float64 (Nx.place Nx.Host.on x)) in
  let qkv = Nx.Ptree.(triple tensor tensor tensor) in
  let attend (q, k, v) =
    fst (Nx.attention ~acc:Nx.float32 ~kv:(Dense { k; v }) q)
  in
  let same msg (a, b, c) (a', b', c') =
    equal ~msg:(msg ^ ", the query's") bits (host a) (host a');
    equal ~msg:(msg ^ ", the keys'") bits (host b) (host b');
    equal ~msg:(msg ^ ", the values'") bits (host c) (host c')
  in
  let backward =
    Rune.jit
      Nx.Ptree.(qkv @-> tensor @-> returns qkv)
      (fun x g -> snd (Rune.vjp qkv Nx.Ptree.tensor attend x) g)
  in
  let g = place 4 [| n + 1 |] in
  let view = Nx.reshape shape (Nx.slice [ Nx.R (1, n + 1) ] g) in
  let aligned = Nx.place S.on (Nx.copy (Nx.place Nx.Host.on view)) in
  same "a view" (backward (q, k, v) aligned) (backward (q, k, v) view);
  let layers = 3 in
  let w = Nx.place S.on (Nx.ones dt [| layers |]) in
  let grad loss =
    Rune.jit
      Nx.Ptree.(qkv @-> returns qkv)
      (fun x -> Rune.grad qkv (fun x -> Nx.sum (Nx.cast Nx.float32 (loss x))) x)
  in
  let scanned (q, k, v) =
    fst
      (Rune.scan Nx.Ptree.tensor Nx.Ptree.tensor Nx.Ptree.unit
         (fun q w -> (Nx.mul (attend (q, k, v)) w, ()))
         ~init:q w)
  in
  let apart (q, k, v) =
    let rec go i q =
      if i = layers then q
      else go (i + 1) (Nx.mul (attend (q, k, v)) (Nx.get [ i ] w))
    in
    go 0 q
  in
  same "a scan" (grad apart (q, k, v)) (grad scanned (q, k, v))

(* One attention returned twice, each result taking the memory of a donated
   argument it does not read: the kernel writes the first there, the second
   is a copy of it in the other's memory, and both give the undonated call's
   bits, apart. *)
let donated_twice (module S : Nx.Devices) dtype =
  let (F dt) = float_dtype dtype in
  let c = base dtype in
  let shape = [| 2; 4; 64; 64 |] in
  let place salt = Nx.place S.on (Nx.cast dt (draw c salt shape)) in
  let q = place 1 and k = place 2 and v = place 3 in
  let s =
    Nx.Ptree.(
      pair (triple tensor tensor tensor) (pair tensor tensor)
      @-> returns (pair tensor tensor))
  in
  let f ((q, k, v), _) =
    let o = fst (Nx.attention ~acc:Nx.float32 ~kv:(Dense { k; v }) q) in
    (o, o)
  in
  let host x = Nx.to_array (Nx.cast Nx.float32 (Nx.place Nx.Host.on x)) in
  let e, _ = Rune.jit s f ((q, k, v), (place 4, place 5)) in
  let expected = host e in
  let w0 = Donations.owned (place 4) and w1 = Donations.owned (place 5) in
  let y0, y1 = Rune.jit s f ((q, k, v), (Nx.donate w0, Nx.donate w1)) in
  let bits = Testable.array Testable.float_exact in
  equal ~msg:"the first" bits expected (host y0);
  equal ~msg:"the second" bits expected (host y1);
  let memory y = Nx_array.buffer (Option.get (Nx.Repr.array ~by:"test" y)) in
  equal ~msg:"apart" Testable.bool false
    (Rig.Buffer.overlaps (memory y0) (memory y1))

(* A call of attention whose result takes the memory of a donated argument it
   does not read, in memory of its own ({!Donations.owned}), for its footprint
   too: attention's kernel writes the result there, so the call compiles
   attention's kernels alone, holds no storage of the result's beside the
   argument's, and gives the undonated call's bits. Where the host computes on
   the device, the result is the argument's memory: a read of the argument's
   memory there, unlike a {!Nx.Repr.array} of it, leaves it unshared, so that it
   can still be donated. *)
let donated (module S : Nx.Devices) dtype =
  let (F dt) = float_dtype dtype in
  let c = base dtype in
  let shape = [| 2; 4; 64; 64 |] in
  let place salt = Nx.place S.on (Nx.cast dt (draw c salt shape)) in
  let q = place 1 and k = place 2 and v = place 3 in
  let s =
    Nx.Ptree.(pair (triple tensor tensor tensor) tensor @-> returns tensor)
  in
  let f ((q, k, v), _) =
    fst (Nx.attention ~acc:Nx.float32 ~kv:(Dense { k; v }) q)
  in
  let host x = Nx.to_array (Nx.cast Nx.float32 (Nx.place Nx.Host.on x)) in
  let rig =
    let a = Option.get (Nx.Repr.array ~by:"test" q) in
    Rig.Buffer.device (Nx_array.buffer a)
  in
  Compiled.here ~on:rig ();
  let expected = host (Rune.jit s f ((q, k, v), place 4)) in
  let w = Donations.owned (place 4) in
  let memory y = Nx.Repr.read ~by:"test" y Nx_array.buffer in
  let bytes = Nx.Dtype.bytes dt (Nx.numel w) in
  let footprint x =
    List.map (fun (r, b) -> (Rig.name r, b)) (Rune.footprint s f x)
  in
  let o = Rig.allocation rig bytes in
  equal ~msg:"the footprint"
    Testable.(list (pair string int))
    (List.map
       (fun (r, b) -> (r, if r = Rig.name rig then b - o else b))
       (footprint ((q, k, v), place 4)))
    (footprint ((q, k, v), Nx.donate (Donations.owned (place 4))));
  let before = if Rig.runs_on_host rig then Some (memory w) else None in
  let r = ref None in
  let (), ks =
    Tolk.Compile.kernels (fun () ->
        let y = Rune.jit s f ((q, k, v), Nx.donate w) in
        Nx.sync y;
        r := Some y)
  in
  equal ~msg:"the call's other kernels"
    Testable.(list string)
    []
    (List.filter
       (fun n -> not (String.starts_with ~prefix:"attention" n))
       (names ks));
  let r = Option.get !r in
  Option.iter
    (fun before ->
      equal ~msg:"in the argument's memory" Testable.bool true
        (Rig.Buffer.overlaps before (memory r)))
    before;
  equal ~msg:"the bits" (Testable.array Testable.float_exact) expected (host r)
