(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* nx.metal's gathers, assemblies, scatters and folds, beside the laws the
   shared suites hold: their bits against nx.cpu's through every unit a move
   takes and in launches cut by the budget, a scatter's position tree, the
   elements it leaves and its workspace, a fold's ranges of taps, and elements
   narrower than a byte that share a word with another array's. *)

open Windtrap
module A = Nx_array
module D = Nx_array.Dtype
module L = Nx_array.Layout
module M = Nx_array.Move
module K = Nx_metal.Kernels
module Plan = Nx_metal.Plan
module Support = Nx_kernels_support
module S = Nx_metal_support
open Elements
open Index_cases

let backend = S.backend
let some = function Some y -> [| y |] | None -> [||]

(* The unit of each move or fill launch [ls] holds, in bits. *)
let units ls =
  List.filter_map
    (fun (t : Plan.traced) ->
      if t.kernel <> K.Move && t.kernel <> K.Move_fill then None
      else
        let how = Int64.to_int (Bytes.get_int64_le t.words (8 * K.move_how)) in
        Some (1 lsl ((how lsr K.how_unit) land 31)))
    ls

let moves ls = List.length (units ls)

(* The fill launches among [ls]. *)
let fills ls =
  List.length (List.filter (fun (t : Plan.traced) -> t.kernel = K.Move_fill) ls)

(* [f ()] with each launch's time bounded by [s]. *)
let bounded s f =
  Plan.bound_budget s;
  Fun.protect ~finally:(fun () -> Plan.bound_budget Plan.budget) f

(* [f ()] with every launch its own part: each launch boundary, also one inside
   a range gather's levels or a fold's ranges, is a cut. *)
let parted f = S.parted ~launches:1 ~seconds:Plan.part_budget f
let gathers = Gen.with_pp pp_gather (gather_gen ())

(* The least budget, within 1 %, under which the gather [c] plans for the test
   device, by bisection of host plans: the planner's own boundary. *)
let least_gather c =
  let (A.Any x) = c.x in
  let idx = A.expect D.Int64 c.idx in
  let dst = A.create Rig.host (A.dtype x) (L.shape (A.layout idx)) in
  let ops = [| A.Any dst; A.Any idx; A.Any x |] in
  let gpu = Nx_metal.gpu (S.device ()) in
  let plans s =
    bounded s (fun () ->
        Result.is_ok (Nx_metal.Index.gather ~gpu ~ops ~axis:c.axis ~dst idx x))
  in
  let rec go lo hi =
    if hi /. lo < 1.01 then hi
    else
      let m = sqrt (lo *. hi) in
      if plans m then go lo m else go m hi
  in
  go Plan.dispatch Plan.budget

(* Gathers, each under a budget of 1 to 4 times its least, log-uniform. *)
let cut_gathers =
  Gen.pair gathers (Gen.map (fun e -> 2. ** e) (Gen.float_range 0. 2.))

(* At a budget near the least a gather plans at, it runs as many launches as its
   groups take, which give the bits of one. *)
let law_cut (c, m) =
  let metal = backend () in
  let call b = some (gather_on b ~axis:c.axis c.idx c.x) in
  let s = m *. least_gather c in
  let (), ls =
    Plan.traced (fun () ->
        bounded s (fun () -> agree_bits Support.cpu metal call))
  in
  cover "several launches" (moves ls > 1)

(* The widest gather the generator draws, 40 positions along the first axis of
   [3; 3000] float32 elements: 120,000 elements, at its least budget, so that
   each run reaches law_cut's cover, which a drawn gather reaches in a few cases
   of a hundred. *)
let cut_example =
  let rs = Random.State.make [| 1 |] in
  let d = D.Any D.Float32 in
  {
    axis = 0;
    idx = int64s [| 40; 3000 |] (plain 2) (fun () -> position rs 3);
    x = operand d [| 3; 3000 |] (plain 2) (fun _ -> element d rs);
    gviews = [];
  }

(* Rows: a take of [m] rows of [w] elements of [dt] from [n], the positions
   stepping 0 along each row, moves [unit] bits a thread. *)
let rows (dt, w, unit) =
  let metal = backend () in
  let n = 6 and m = 9 in
  let rs = Random.State.make [| w |] in
  let x = operand dt [| n; w |] (plain 2) (fun _ -> element dt rs) in
  let p = Array.init m (fun i -> Int64.of_int ((i * 5 mod (n + 3)) - 1)) in
  let at = ref 0 in
  let idx =
    int64s [| m; w |]
      { (plain 2) with broadcast = [ 1 ] }
      (fun () ->
        let v = p.(!at) in
        incr at;
        v)
  in
  let call b = some (gather_on b ~axis:0 idx x) in
  let (), ls = Plan.traced (fun () -> agree_bits Support.cpu metal call) in
  equal (list int) [ unit ] (units ls)

let row_cases =
  [
    (D.Any D.Float32, 64, 128);
    (D.Any D.Bfloat16, 64, 128);
    (D.Any D.Float32, 3, 32);
    (D.Any D.Float32, 2, 64);
    (D.Any D.Float64, 1, 64);
    (D.Any D.Int8, 3, 8);
    (D.Any D.Uint8, 6, 16);
    (D.Any D.Complex128, 8, 128);
    (D.Any D.Int4, 64, 4);
  ]

(* A gather of one int8 element into the first byte of a buffer of 16, aligned
   at both ends: its unit is a byte, which leaves the other 15. *)
let test_one_byte () =
  let metal = backend () in
  let init = A.of_array D.Int8 [| 16 |] (Array.init 16 (fun i -> i + 1)) in
  let whole = A.buffer (Support.on metal init) in
  let dst = A.v D.Int8 (L.contiguous [| 1 |]) whole in
  let x = Support.on metal (A.of_array D.Int8 [| 16 |] (Array.make 16 (-9))) in
  let idx = Support.on metal (A.of_array D.Int64 [| 1 |] [| 3L |]) in
  let module Kn = (val metal.kernels) in
  equal answer A.Done (Kn.gather ~axis:0 ~dst idx x);
  equal (array int)
    (Array.init 16 (fun i -> if i = 0 then -9 else i + 1))
    (A.to_array (Support.host (A.v D.Int8 (L.contiguous [| 16 |]) whole)))

(* A gather of float16 rows from a source 2 bytes into its buffer: no unit past
   2 bytes lies on both ends' addresses, so each unit is an element, which gives
   nx.cpu's bits. An element lies on a multiple of its bytes, so no unit is
   narrower than it. *)
let test_unaligned_source () =
  let metal = backend () in
  let call (b : Support.backend) =
    let rs = Random.State.make [| 3 |] in
    let bytes =
      A.of_array D.Uint8 [| 34 |]
        (Array.init 34 (fun _ -> Random.State.int rs 256))
    in
    let whole = A.buffer (Support.on b bytes) in
    let x =
      A.v D.Float16
        (L.contiguous [| 4; 4 |])
        (Rig.Buffer.view whole ~first:2 ~length:32)
    in
    let idx = Support.on b (A.of_array D.Int64 [| 3; 1 |] [| 2L; 0L; 3L |]) in
    let idx = A.v D.Int64 (L.v ~strides:[| 1; 0 |] [| 3; 4 |]) (A.buffer idx) in
    let dst = A.create b.device D.Float16 (Iarray.of_list [ 3; 4 ]) in
    let module Kn = (val b.kernels) in
    equal answer A.Done (Kn.gather ~axis:0 ~dst idx x);
    [| A.Any dst |]
  in
  let (), ls =
    Plan.traced (fun () ->
        let want = call Support.cpu in
        let got = call metal in
        equal (array string) (elements want.(0)) (elements got.(0)))
  in
  equal (list int) [ 16 ] (units ls)

(* Elements narrower than a byte *)

(* [n] int4 elements of the buffer [b] from its element [first]. *)
let int4s b ~first n = A.v D.Int4 (L.v ~offset:first ~strides:[| 1 |] [| n |]) b

(* The [n] bytes of the buffer [b]. *)
let bytes_of b n =
  A.to_array (Support.host (A.v D.Uint8 (L.contiguous [| n |]) b))

(* A gather into int4 elements 1 to 6 of a buffer of 8: the elements around
   them, in the words the destination shares, keep their bits. *)
let test_gather_shared () =
  let metal = backend () in
  let init = A.of_array D.Int4 [| 8 |] (Array.init 8 (fun i -> i - 4)) in
  let whole = A.buffer (Support.on metal init) in
  let was = bytes_of whole 4 in
  let dst = int4s whole ~first:1 6 in
  let x = Support.on metal (A.of_array D.Int4 [| 3 |] [| 5; -6; 7 |]) in
  let idx =
    Support.on metal (A.of_array D.Int64 [| 6 |] [| 2L; 0L; 3L; -1L; 1L; 2L |])
  in
  let module Kn = (val metal.kernels) in
  equal answer A.Done (Kn.gather ~axis:0 ~dst idx x);
  equal (array int) [| 7; 5; 0; 0; -6; 7 |] (A.to_array (Support.host dst));
  let now = bytes_of whole 4 in
  equal int (was.(0) land 0xF) (now.(0) land 0xF);
  equal int (was.(3) lsr 4) (now.(3) lsr 4)

(* x and an int4 destination in one buffer of 4 bytes, x its first 2 and dst its
   last 2, sharing a word but no byte: a gather's stores into dst's elements
   leave x's bytes as they were, which its threads read while others store. *)
let test_gather_beside () =
  let metal = backend () in
  let init = A.of_array D.Int4 [| 8 |] [| 1; -2; 3; -4; 5; -6; 7; -8 |] in
  let whole = A.buffer (Support.on metal init) in
  let view first = Rig.Buffer.view whole ~first ~length:2 in
  let x = A.v D.Int4 (L.contiguous [| 4 |]) (view 0) in
  let dst = A.v D.Int4 (L.contiguous [| 4 |]) (view 2) in
  let idx =
    Support.on metal (A.of_array D.Int64 [| 4 |] [| 3L; 2L; 1L; 0L |])
  in
  let module Kn = (val metal.kernels) in
  equal answer A.Done (Kn.gather ~axis:0 ~dst idx x);
  equal (array int) [| -4; 3; -2; 1 |] (A.to_array (Support.host dst));
  equal (array int) [| 1; -2; 3; -4 |] (A.to_array (Support.host x))

(* An assembly into int4 elements 1 to 6 of a buffer of 8, of a fill and a
   piece: the elements around them keep their bits. *)
let test_assemble_shared () =
  let metal = backend () in
  let init = A.of_array D.Int4 [| 8 |] (Array.init 8 (fun i -> i - 4)) in
  let whole = A.buffer (Support.on metal init) in
  let was = bytes_of whole 4 in
  let dst = int4s whole ~first:1 6 in
  let piece = Support.on metal (A.of_array D.Int4 [| 2 |] [| -7; 6 |]) in
  let region = Iarray.of_list [ { M.start = 2; count = 2; step = 1 } ] in
  let module Kn = (val metal.kernels) in
  equal answer A.Done
    (Kn.assemble ~fill:3 ~dst (Iarray.of_list [ (region, piece) ]));
  equal (array int) [| 3; 3; -7; 6; 3; 3 |] (A.to_array (Support.host dst));
  let now = bytes_of whole 4 in
  equal int (was.(0) land 0xF) (now.(0) land 0xF);
  equal int (was.(3) lsr 4) (now.(3) lsr 4)

(* Range gathers *)

type ranges = {
  lead : int;
  k : int;
  n : int;
  cells : int;
  size : int;
  rdt : D.any;
  rseed : int;
}

let pp_ranges ppf c =
  let (D.Any dt) = c.rdt in
  Format.fprintf ppf
    "%d rows of %d runs over %d of %d cells of %s, %d each (seed %d)" c.lead c.k
    c.n c.cells (D.name dt) c.size c.rseed

let ranges_gen =
  let open Gen in
  let+ lead = int_range 1 3
  and+ k =
    frequency [ (1, int_range 1 4); (2, int_range 5 16); (3, int_range 17 90) ]
  and+ n = int_range 0 12
  and+ cells = int_range 1 3
  and+ size = int_range 0 24
  and+ rdt =
    of_list ~pp:pp_dtype
      [ D.Any D.Float32; D.Any D.Int8; D.Any D.Int4; D.Any D.Complex128 ]
  and+ rseed = int in
  { lead; k; n; cells; size; rdt; rseed }

(* [c]'s starts and ends, a row of [k] each: ends mostly running sums of lengths
   0 to 3, else any, which need not ascend; starts around [0, n). *)
let ranges_data c =
  let rs = Random.State.make [| c.rseed |] in
  let sums = Random.State.bool rs in
  let ends =
    Array.init c.lead (fun _ ->
        let at = ref 0 in
        Array.init c.k (fun _ ->
            if sums then begin
              at := !at + Random.State.int rs 4;
              !at
            end
            else Random.State.int rs (c.size + 8) - 4))
  in
  let starts =
    Array.init c.lead (fun _ ->
        Array.init c.k (fun _ -> Random.State.int rs (c.n + 4) - 2))
  in
  (starts, ends, sums)

(* The source position of position [p] of a row by the contract: the start of
   its first run whose end exceeds [p], plus [p] less the end before; [None]
   past every end. *)
let source starts ends p =
  let k = Array.length ends in
  let rec find j =
    if j = k then None else if ends.(j) > p then Some j else find (j + 1)
  in
  Option.map
    (fun j -> starts.(j) + p - if j = 0 then 0 else ends.(j - 1))
    (find 0)

(* The range gather [c] on [b]: its answer and destination. *)
let ranges_call (b : Support.backend) c =
  let starts, ends, _ = ranges_data c in
  let rs = Random.State.make [| c.rseed + 1 |] in
  let s = Iarray.of_list [ c.lead; c.k ] in
  let ints a =
    Support.on b
      (A.of_array D.Int64 s
         (Array.map Int64.of_int (Array.concat (Array.to_list a))))
  in
  let (A.Any x) =
    operand c.rdt [| c.lead; c.n; c.cells |] (plain 3) (fun _ ->
        element c.rdt rs)
  in
  let x = Support.on b x in
  let dst =
    A.create b.device (A.dtype x) (Iarray.of_list [ c.lead; c.size; c.cells ])
  in
  let module Kn = (val b.kernels) in
  (Kn.gather_ranges ~dst ~starts:(ints starts) ~ends:(ints ends) x, A.Any dst)

(* [f ()]'s destination, where it answers [Done]. *)
let done_dst f =
  match f () with
  | A.Done, dst -> [| dst |]
  | r, _ -> failf "the kernels answered %a" Nx_array_support.pp_answer r

let ranges_on b c = done_dst (fun () -> ranges_call b c)

(* The launches of [k] among [ls]. *)
let count_of k (ls : Plan.traced list) =
  List.length (List.filter (fun (t : Plan.traced) -> t.kernel = k) ls)

(* Levels of 4 runs: a row of more than 4 runs takes two levels, of more than 16
   three, which give nx.cpu's bits. *)
let law_levels c =
  let metal = backend () in
  let starts, ends, sums = ranges_data c in
  let rows = List.init c.lead Fun.id in
  let positions f =
    List.exists (fun r -> List.exists (f r) (List.init c.size Fun.id)) rows
  in
  cover "one level" (c.k <= 4);
  cover "two levels" (c.k > 4 && c.k <= 16);
  cover "three levels or more" (c.k > 16);
  cover "a position past every end"
    (positions (fun r p -> source starts.(r) ends.(r) p = None));
  cover "a source position outside the axis"
    (positions (fun r p ->
         match source starts.(r) ends.(r) p with
         | Some q -> q < 0 || q >= c.n
         | None -> false));
  cover "ends that do not ascend, at two levels or more"
    ((not sums) && c.k > 4
    && Array.exists
         (fun e ->
           Array.exists Fun.id
             (Array.init (c.k - 1) (fun j -> e.(j + 1) < e.(j))))
         ends);
  Nx_metal.bound_index ~runs:4 ();
  Fun.protect
    ~finally:(fun () -> Nx_metal.bound_index ())
    (fun () -> agree_bits Support.cpu metal (fun b -> ranges_on b c))

(* Positions in chunks: a range gather whose positions take at most [region]
   bytes at a time, of 64 bits where its source axis has [2^narrow] elements or
   more, else 32. *)
type chunked = { ranges : ranges; region : int; narrow : int }

let pp_chunked ppf c =
  Format.fprintf ppf "%a, regions of %d bytes, 64 bits from 2^%d" pp_ranges
    c.ranges c.region c.narrow

let chunked_gen =
  let open Gen in
  let+ ranges = ranges_gen
  and+ region = int_range 8 96
  and+ narrow = int_range 1 5 in
  { ranges; region; narrow }

(* Chunks of positions at either width give nx.cpu's bits, the positions'
   launches of a chunk running after the gather of the one before. *)
let law_chunks c =
  let metal = backend () in
  let r = c.ranges in
  let wide = r.n >= 1 lsl c.narrow in
  let width = if wide then 8 else 4 in
  let chunk = c.region / width and count = r.lead * r.size in
  cover "64-bit positions" wide;
  cover "32-bit positions" (not wide);
  cover "several chunks, 64-bit positions" (wide && count > chunk);
  cover "several chunks, 32-bit positions" ((not wide) && count > chunk);
  cover "a chunk that ends inside a row" (count > chunk && chunk mod r.size <> 0);
  Nx_metal.bound_index ~region:c.region ~narrow:c.narrow ();
  let (), ls =
    Fun.protect
      ~finally:(fun () -> Nx_metal.bound_index ())
      (fun () ->
        Plan.traced (fun () ->
            agree_bits Support.cpu metal (fun b -> ranges_on b r)))
  in
  let (D.Any dt) = r.rdt in
  let per = match units ls with u :: _ -> r.cells * D.bits dt / u | [] -> 0 in
  cover "several chunks, cells of several units" (count > chunk && per > 1);
  if count > 0 then
    equal ~msg:"positions launches" int
      ((count + chunk - 1) / chunk)
      (count_of K.Runs_positions ls)

(* A run whose source positions start at 2^32 + 1, past a source of 4 elements,
   reads zero bits through 32-bit positions, which would read 1 to 3 if the
   position were cut to 32 bits. *)
let test_far_start () =
  let metal = backend () in
  let module Kn = (val metal.kernels) in
  let ints a = Support.on metal (A.of_array D.Int64 [| 1 |] a) in
  let x =
    Support.on metal (A.of_array D.Float32 [| 4 |] [| 1.; 2.; 3.; 4. |])
  in
  let dst = A.create metal.device D.Float32 (Iarray.of_list [ 3 ]) in
  equal answer A.Done
    (Kn.gather_ranges ~dst ~starts:(ints [| 4294967297L |])
       ~ends:(ints [| 3L |]) x);
  equal (array float_exact) [| 0.; 0.; 0. |] (A.to_array (Support.host dst))

(* Assemblies of a box *)

(* A box of a [rows] by [cols] destination of [dt] from [r0], [c0], of [h] by
   [w], the fill elsewhere: its edges along the rows cut units of 16 bytes where
   [c0] or [c0 + w] times the element's bytes is not a multiple of 16. *)
type box = {
  bdt : D.any;
  rows : int;
  cols : int;
  r0 : int;
  c0 : int;
  h : int;
  w : int;
  bseed : int;
}

let pp_box ppf b =
  let (D.Any dt) = b.bdt in
  Format.fprintf ppf "%s %dx%d, box %dx%d at (%d, %d) (seed %d)" (D.name dt)
    b.rows b.cols b.h b.w b.r0 b.c0 b.bseed

let box_gen =
  let open Gen in
  let* bdt =
    of_list ~pp:pp_dtype [ D.Any D.Int8; D.Any D.Int16; D.Any D.Float32 ]
  in
  let* rows = int_range 1 9 in
  let* cols = int_range 1 40 in
  let* r0 = int_range 0 (rows - 1) in
  let* c0 = int_range 0 (cols - 1) in
  let+ h = int_range 1 (rows - r0)
  and+ w = int_range 1 (cols - c0)
  and+ bseed = int in
  { bdt; rows; cols; r0; c0; h; w; bseed }

(* The assembly of the box [c] on [b]: its answer and destination. *)
let box_call (b : Support.backend) c =
  let rs = Random.State.make [| c.bseed |] in
  let (A.Any piece) =
    operand c.bdt [| c.h; c.w |] (plain 2) (fun _ -> element c.bdt rs)
  in
  let piece = Support.on b piece in
  let dt = A.dtype piece in
  let dst = A.create b.device dt (Iarray.of_list [ c.rows; c.cols ]) in
  let fill = A.get (Support.host piece) (Iarray.of_list [ 0; 0 ]) in
  let region =
    Iarray.of_list
      [
        { M.start = c.r0; count = c.h; step = 1 };
        { M.start = c.c0; count = c.w; step = 1 };
      ]
  in
  let module Kn = (val b.kernels) in
  (Kn.assemble ~fill ~dst (Iarray.of_list [ (region, piece) ]), A.Any dst)

let assemble_box b c = done_dst (fun () -> box_call b c)

(* A box assembled over a fill has nx.cpu's bits: the fill writes the rows above
   and below the box, and the parts of the box's rows beside it, whose ends cut
   16-byte units where the box's edges do. *)
let law_box c =
  let metal = backend () in
  let (D.Any dt) = c.bdt in
  let bytes = D.bits dt / 8 in
  let cuts at = at * bytes mod 16 <> 0 in
  let edge = c.h < c.rows || c.w < c.cols in
  List.iter
    (fun n ->
      cover
        (Printf.sprintf "a box edge inside a unit, %d-byte elements" n)
        (bytes = n && edge && (cuts c.c0 || cuts (c.c0 + c.w))))
    [ 1; 2; 4 ];
  cover "rows above and below the box, and beside it on both sides"
    (c.r0 > 0 && c.r0 + c.h < c.rows && c.c0 > 0 && c.c0 + c.w < c.cols);
  agree_bits Support.cpu metal (fun b -> assemble_box b c)

(* Complements at rank 3 *)

(* A destination of [dims] of [cdt], a box from [lo] of [len] an axis over the
   fill and, where [later] is [Some (lo', len')], a second piece inside the box:
   the fill writes the box's complement, before and after the box along each
   axis within the box's ranges on the axes before it. *)
type complement = {
  cdt : D.any;
  dims : int array;
  lo : int array;
  len : int array;
  later : (int array * int array) option;
  cseed : int;
}

let pp_complement ppf c =
  let (D.Any dt) = c.cdt in
  let ints a = String.concat "x" (Array.to_list (Array.map string_of_int a)) in
  Format.fprintf ppf "%s %s, box %s at %s%s (seed %d)" (D.name dt) (ints c.dims)
    (ints c.len) (ints c.lo)
    (match c.later with
    | Some (lo, len) -> Printf.sprintf ", then %s at %s" (ints len) (ints lo)
    | None -> "")
    c.cseed

let complement_gen =
  let open Gen in
  let range d =
    let* lo = int_range 0 (d - 1) in
    let+ len = int_range 1 (d - lo) in
    (lo, len)
  in
  let box dims =
    let+ a = range dims.(0) and+ b = range dims.(1) and+ c = range dims.(2) in
    ([| fst a; fst b; fst c |], [| snd a; snd b; snd c |])
  in
  let* cdt =
    of_list ~pp:pp_dtype
      [ D.Any D.Bit; D.Any D.Int4; D.Any D.Int8; D.Any D.Float32 ]
  in
  let* dims =
    let+ a = int_range 1 4 and+ b = int_range 1 5 and+ c = int_range 1 40 in
    [| a; b; c |]
  in
  let* lo, len = box dims in
  let+ later = option (box len) and+ cseed = int in
  let later = Option.map (fun (l, n) -> (Array.map2 ( + ) lo l, n)) later in
  { cdt; dims; lo; len; later; cseed }

let region lo len =
  Iarray.of_list
    (List.init (Array.length lo) (fun j ->
         { M.start = lo.(j); count = len.(j); step = 1 }))

let assemble_complement (b : Support.backend) c =
  let rs = Random.State.make [| c.cseed |] in
  let piece len =
    let (A.Any p) = operand c.cdt len (plain 3) (fun _ -> element c.cdt rs) in
    A.Any (Support.on b p)
  in
  let (A.Any first) = piece c.len in
  let dt = A.dtype first in
  let dst = A.create b.device dt (Iarray.of_array c.dims) in
  let fill = A.get (Support.host first) (Iarray.of_list [ 0; 0; 0 ]) in
  let later =
    match c.later with
    | None -> []
    | Some (lo, len) -> [ (region lo len, A.expect dt (piece len)) ]
  in
  let pieces = Iarray.of_list ((region c.lo c.len, first) :: later) in
  let module Kn = (val b.kernels) in
  match Kn.assemble ~fill ~dst pieces with
  | A.Done -> [| A.Any dst |]
  | r -> failf "the kernels answered %a" Nx_array_support.pp_answer r

(* A box at rank 3 over a fill, and a later piece over it, have nx.cpu's bits:
   the fill's slabs along the third axis start inside a word where elements are
   narrower than a byte, and the later piece overwrites the box the fill
   skipped. *)
let law_complement c =
  let metal = backend () in
  let (D.Any dt) = c.cdt in
  let short j = c.len.(j) < c.dims.(j) in
  let after = c.lo.(2) + c.len.(2) in
  let first_after =
    (((c.lo.(0) * c.dims.(1)) + c.lo.(1)) * c.dims.(2)) + after
  in
  cover "slabs along the third axis within the box's ranges on the others"
    (short 2 && (short 0 || short 1));
  cover "slabs along every axis" (short 0 && short 1 && short 2);
  List.iter
    (fun n ->
      cover
        (Printf.sprintf "%d-bit elements, a slab from inside a word" n)
        (D.bits dt = n && after < c.dims.(2) && first_after * n mod 32 <> 0))
    [ 1; 4 ];
  cover "a later piece inside the box" (Option.is_some c.later);
  agree_bits Support.cpu metal (fun b -> assemble_complement b c)

(* Folds in ranges of taps *)

(* A fold into [shape], two axes, each padded by [lo] and [hi] and windowed by
   [size], [step] and [dil], under a launch budget of [budget] seconds, in 64
   bits where a position, a tap number or a step reaches [2^taps], of elements
   of [fdt] from [fseed]. *)
type tapped = {
  fshape : int array;
  flo : int array;
  fhi : int array;
  size : int array;
  step : int array;
  dil : int array;
  fdt : D.any;
  budget : float;
  taps : int;
  fseed : int;
}

let pp_tapped ppf c =
  let (D.Any dt) = c.fdt in
  let ints a = String.concat "," (Array.to_list (Array.map string_of_int a)) in
  Format.fprintf ppf
    "%s into %s, lo %s hi %s, windows %s step %s dilation %s, budget %g, 64 \
     bits from 2^%d (seed %d)"
    (D.name dt) (ints c.fshape) (ints c.flo) (ints c.fhi) (ints c.size)
    (ints c.step) (ints c.dil) c.budget c.taps c.fseed

(* Each axis's padded extent reaches its window's taps and up to 12 positions
   past them, so that several windows read an element, or falls up to 2 short of
   them, so that x has no element. *)
let tapped_gen =
  let open Gen in
  let axis most =
    let* n = int_range 1 8 in
    let* size = int_range 1 most in
    let* step = int_range 1 3 in
    let* dil = int_range 1 3 in
    let* lo = int_range (-2) 3 in
    let reach = ((size - 1) * dil) + 1 in
    let+ extra = int_range (-Int.min 2 reach) 12 in
    (n, lo, reach + extra - lo - n, size, step, dil)
  in
  let* n0, lo0, hi0, s0, st0, d0 = axis 12 in
  let* n1, lo1, hi1, s1, st1, d1 = axis 40 in
  let+ fdt =
    of_list ~pp:pp_dtype [ D.Any D.Float16; D.Any D.Int32; D.Any D.Int4 ]
  and+ budget = of_list ~pp:Format.pp_print_float [ 3e-5; 6e-5; 2e-4 ]
  and+ taps = of_list ~pp:Format.pp_print_int [ 31; 4; 1 ]
  and+ fseed = int in
  (* A tap of a fold in 64 bits weighs about twice one in 32. *)
  let budget = if taps < 31 then budget *. 2. else budget in
  {
    fshape = [| n0; n1 |];
    flo = [| lo0; lo1 |];
    fhi = [| hi0; hi1 |];
    size = [| s0; s1 |];
    step = [| st0; st1 |];
    dil = [| d0; d1 |];
    fdt;
    budget;
    taps;
    fseed;
  }

let pad_of c =
  {
    Nx_kernel.lo = Iarray.of_array c.flo;
    hi = Iarray.of_array c.fhi;
    interior = Iarray.of_list [ 0; 0 ];
    windows =
      Iarray.init 2 (fun a ->
          {
            M.axis = a;
            size = c.size.(a);
            step = c.step.(a);
            dilation = c.dil.(a);
          });
  }

(* The tap numbers that read element [i] of [c]'s result, x of [xs]. *)
let taps_of c xs i =
  let along a =
    List.filter_map
      (fun j ->
        let v = c.flo.(a) + i.(a) - (j * c.dil.(a)) in
        if v >= 0 && v mod c.step.(a) = 0 && v / c.step.(a) < xs.(a) then Some j
        else None)
      (List.init c.size.(a) Fun.id)
  in
  List.concat_map
    (fun j0 -> List.map (fun j1 -> (j0 * c.size.(1)) + j1) (along 1))
    (along 0)

(* The fold by [pad] into [shape] of [x] on [b]. *)
let fold_into (b : Support.backend) pad shape x =
  let module Kn = (val b.kernels) in
  let (A.Any x) = x in
  let x = Support.on b x in
  let dst = A.create b.device (A.dtype x) (Iarray.of_array shape) in
  match Kn.fold pad ~dst x with
  | A.Done -> [| A.Any dst |]
  | r -> failf "the kernels answered %a" Nx_array_support.pp_answer r

let fold_tapped b c x = fold_into b (pad_of c) c.fshape x

let fold_kernels =
  [ K.Fold_0; K.Fold_1; K.Fold_2; K.Fold_3; K.Fold_n; K.Fold_w ]

(* Whether fold launch [t] divides in 64 bits: its how word's wide bit. *)
let divides_wide (t : Plan.traced) =
  let how = Int64.to_int (Bytes.get_int64_le t.words (8 * K.fold_how)) in
  (how lsr K.how_wide) land 1 = 1

(* The tap ranges of the fold launches among [ls]: their first tap numbers, each
   once. *)
let ranges_of ls =
  List.sort_uniq compare
    (List.filter_map
       (fun (t : Plan.traced) ->
         if List.mem t.kernel fold_kernels then
           Some (Int64.to_int (Bytes.get_int64_le t.words (8 * K.fold_t0)))
         else None)
       ls)

(* The fold [c] under its budget, checked against nx.cpu's, any NaN for a NaN:
   [x]'s shape, the launches and each element's tap numbers; [None] where [c]'s
   padded shape has no fit. *)
let run_tapped c =
  let metal = backend () in
  match Nx_kernel.Shape.padded (pad_of c) c.fshape with
  | Error _ -> None
  | Ok xs ->
      let rs = Random.State.make [| c.fseed |] in
      let x = operand c.fdt xs (plain 4) (fun _ -> element c.fdt rs) in
      Nx_metal.bound_index ~taps:c.taps ();
      let (), ls =
        Fun.protect
          ~finally:(fun () -> Nx_metal.bound_index ())
          (fun () ->
            Plan.traced (fun () ->
                bounded c.budget (fun () ->
                    agree Support.cpu metal (fun b -> fold_tapped b c x))))
      in
      let ts =
        List.init (total c.fshape) (fun k -> taps_of c xs (index_of c.fshape k))
      in
      Some (xs, ls, ts)

(* The number of the range of [starts] that tap [t] lies in, from 1. *)
let range_of starts t = List.length (List.filter (fun s -> s <= t) starts)

(* A fold cut into ranges of tap numbers by a small budget gives nx.cpu's bits,
   any NaN for a NaN, in 32 or 64 bits: an element begun in one range adds the
   next range's taps onto the sum it left, one first read in a later range
   starts there. *)
let law_tapped c =
  match run_tapped c with
  | None -> assume false
  | Some (xs, ls, ts) ->
      let starts = ranges_of ls in
      let range = range_of starts in
      cover "several ranges" (List.length starts > 1);
      cover "a window of one tap" (Array.mem 1 c.size);
      (* A window whose dilation divides its step finds an element's first tap
         at once; any other scans the taps one apart up to it. *)
      let apart a =
        let rec gcd x y = if y = 0 then x else gcd y (x mod y) in
        c.step.(a) / gcd c.step.(a) c.dil.(a)
      in
      let window f = List.exists (fun a -> c.size.(a) > 1 && f a) [ 0; 1 ] in
      cover "a window whose first tap comes at once, taps apart"
        (window (fun a -> c.step.(a) mod c.dil.(a) = 0 && apart a > 1));
      cover "a window whose first tap a scan finds, taps apart"
        (window (fun a -> c.step.(a) mod c.dil.(a) <> 0 && apart a > 1));
      cover "a window longer than its axis, x of no element" (Array.mem 0 xs);
      cover "64-bit positions and taps"
        (List.exists (fun (t : Plan.traced) -> t.kernel = K.Fold_w) ls);
      cover "64-bit positions and taps, 32-bit divisions"
        (List.exists
           (fun (t : Plan.traced) ->
             t.kernel = K.Fold_w && not (divides_wide t))
           ls);
      cover "32-bit positions and taps"
        (List.exists (fun (t : Plan.traced) -> t.kernel = K.Fold_2) ls);
      cover "an element whose taps lie in several ranges"
        (List.exists
           (fun t ->
             List.length (List.sort_uniq compare (List.map range t)) > 1)
           ts);
      cover "an element first read past the first range"
        (List.exists (function t :: _ -> range t > 1 | [] -> false) ts);
      cover "a range from inside a row of the second window's taps"
        (List.exists (fun s -> s mod c.size.(1) <> 0) starts)

(* A fold of 9 elements under taps = 4: its element indices reach 2^3, so it
   holds them in 64 bits, and no padded position or step reaches 2^4, so it
   divides in 32. *)
let narrow_divisions =
  {
    fshape = [| 3; 3 |];
    flo = [| 0; 0 |];
    fhi = [| 0; 0 |];
    size = [| 2; 2 |];
    step = [| 1; 1 |];
    dil = [| 1; 1 |];
    fdt = D.Any D.Float16;
    budget = 1e-4 *. 2.;
    taps = 4;
    fseed = 1;
  }

(* A fold whose first window has one tap: drawn, one case in nine has such a
   window. *)
let one_tap =
  {
    fshape = [| 4; 5 |];
    flo = [| 0; 0 |];
    fhi = [| 0; 0 |];
    size = [| 1; 2 |];
    step = [| 1; 1 |];
    dil = [| 1; 1 |];
    fdt = D.Any D.Int32;
    budget = 1e-4;
    taps = 31;
    fseed = 3;
  }

(* A fold of windows of 2 and 3 taps, its indices in 32 bits, so that each run
   reaches the kernel of two windowed axes. *)
let two_windows = { one_tap with size = [| 2; 3 |]; fseed = 4 }

(* A fold of 256 int32 elements, one group's, under a window of 32 taps, at a
   budget between the launches of a resumed range of 16 taps over one element
   (27.9 us) and over the group's 256 (28.5 us): the group fits ranges of 8
   (18.1 us), and a range sized by one element's launch passes the budget at the
   group's. *)
let group_range =
  {
    fshape = [| 1; 256 |];
    flo = [| 0; 0 |];
    fhi = [| 0; 0 |];
    size = [| 1; 32 |];
    step = [| 1; 1 |];
    dil = [| 1; 1 |];
    fdt = D.Any D.Int32;
    budget = 2.82e-5;
    taps = 31;
    fseed = 5;
  }

(* A fold of 2,000 elements under windows of 1,000 taps on the second axis,
   under the least budget the generator draws: the middle elements read 1,000
   taps, a chain tens of times the budget's, so the taps run in several ranges,
   and the last element is read by tap 999 alone, past the first range. *)
let late_taps = 1000

let late_first =
  {
    fshape = [| 1; 2 * late_taps |];
    flo = [| 0; 0 |];
    fhi = [| 0; 0 |];
    size = [| 1; late_taps |];
    step = [| 1; 1 |];
    dil = [| 1; 1 |];
    fdt = D.Any D.Float16;
    budget = 3e-5;
    taps = 31;
    fseed = 2;
  }

(* late_first's last element is read by its last tap alone, which lies past the
   first range: law_tapped's example reaches its cover on every seed. *)
let test_late_first () =
  match run_tapped late_first with
  | None -> fail "late_first has no padded shape"
  | Some (_, ls, ts) ->
      let last = List.nth ts (List.length ts - 1) in
      equal (list int) [ late_taps - 1 ] last;
      greater ~msg:"range" int ~than:1 (range_of (ranges_of ls) (late_taps - 1))

(* A fold of -0 elements whose last element's one tap lies in the last of
   several ranges: every element is -0, the last as its tap alone, with no +0
   before it. *)
let test_negative_zero () =
  let metal = backend () in
  let module Kn = (val metal.kernels) in
  let n = 400 and size = 300 in
  let pad =
    {
      Nx_kernel.lo = Iarray.of_list [ 0 ];
      hi = Iarray.of_list [ 0 ];
      interior = Iarray.of_list [ 0 ];
      windows = Iarray.of_list [ { M.axis = 0; size; step = 1; dilation = 1 } ];
    }
  in
  let w = n - size + 1 in
  let x =
    Support.on metal
      (A.of_array D.Float32 [| w; size |] (Array.make (w * size) (-0.)))
  in
  let dst = A.create metal.device D.Float32 (Iarray.of_list [ n ]) in
  let answer', ls =
    Plan.traced (fun () -> bounded 2e-5 (fun () -> Kn.fold pad ~dst x))
  in
  equal answer A.Done answer';
  greater ~msg:"tap ranges" int ~than:1 (List.length (ranges_of ls));
  equal (array string) (Array.make n (f32 (-0.))) (elements (A.Any dst))

(* A fold of 800 float16 elements under one window of 400 taps at step 20, whose
   dilation of 1 divides its step, so that the taps reading an element are those
   congruent to it modulo 20, at most 20 of them. At 20 us its launch of every
   tap (36.6 us) and resumed ranges of 13 (28.6 us) pass the budget, and ranges
   of 7 (19.0 us) fit. Element 20 is read by taps 0 and 20 alone, so a range
   from a tap in 21 to 39 finds none of its taps past the last: it keeps the sum
   the ranges before it left. Float16 sums in float32 hold no subnormal, which
   the GPU flushes. *)
let test_past_last () =
  let metal = backend () in
  let pad =
    {
      Nx_kernel.lo = Iarray.of_list [ 0 ];
      hi = Iarray.of_list [ 0 ];
      interior = Iarray.of_list [ 0 ];
      windows =
        Iarray.of_list [ { M.axis = 0; size = 400; step = 20; dilation = 1 } ];
    }
  in
  let shape = [| 800 |] in
  let xs = Result.get_ok (Nx_kernel.Shape.padded pad shape) in
  let rs = Random.State.make [| 3 |] in
  let x =
    operand (D.Any D.Float16) xs (plain 2) (fun _ ->
        element (D.Any D.Float16) rs)
  in
  let (), ls =
    Plan.traced (fun () ->
        bounded 2e-5 (fun () ->
            agree Support.cpu metal (fun b -> fold_into b pad shape x)))
  in
  let starts = ranges_of ls in
  let late = List.filter (fun s -> s >= 21 && s <= 39) starts in
  greater ~msg:"ranges from a tap in 21 to 39" int ~than:0 (List.length late)

(* The fold of bench row move/fold_scan_f32, planned on the host under the
   library's budget: two windows of 60001 taps at dilation 2 and step 60001 into
   180002 float32 elements. The step is no multiple of the dilation, so each
   element scans up to 60001 taps for its first, a group's launch of every tap
   taking about 32 ms of the 50. A resumed range scans three times, about 97 ms
   whatever its taps, so the call plans every tap in each launch. *)
let test_scan_whole () =
  let taps = 60001 in
  let pad =
    {
      Nx_kernel.lo = Iarray.of_list [ 0 ];
      hi = Iarray.of_list [ 0 ];
      interior = Iarray.of_list [ 0 ];
      windows =
        Iarray.of_list
          [ { M.axis = 0; size = taps; step = taps; dilation = 2 } ];
    }
  in
  let shape = [| (3 * taps) - 1 |] in
  let xs = Result.get_ok (Nx_kernel.Shape.padded pad shape) in
  let x = A.create Rig.host D.Float32 (Iarray.of_array xs) in
  let dst = A.create Rig.host D.Float32 (Iarray.of_array shape) in
  match
    Nx_metal.Index.fold ~gpu:Nx_metal_support.declared
      ~ops:[| A.Any dst; A.Any x |] pad ~dst x
  with
  | Error r -> failf "the fold answered %a" Nx_array_support.pp_answer r
  | Ok None -> fail "the fold planned nothing"
  | Ok (Some p) ->
      let word (l : Plan.launch) i =
        Int64.to_int (Bytes.get_int64_le l.words (8 * i))
      in
      let ranges =
        List.sort_uniq compare
          (List.filter_map
             (fun (l : Plan.launch) ->
               if List.mem l.kernel fold_kernels then
                 Some (word l K.fold_t0, word l K.fold_t1)
               else None)
             (Array.to_list (Plan.unroll p.runs)))
      in
      equal (list (pair int int)) [ (0, taps) ] ranges

(* Folds of 2 elements whose padded positions and steps pass 2^31 divide in 64
   bits and give nx.cpu's bits: by an interior of 2^31 under two windows of 2
   taps a step of 2^31 apart, and by a lo past 2^31 under one window of 2 taps a
   step apart, which leaves the first element no tap reads. *)
let test_wide () =
  let big = 1 lsl 31 in
  let fold ~lo ~interior (w : M.window) xs =
    let pad =
      {
        Nx_kernel.lo = Iarray.of_list [ lo ];
        hi = Iarray.of_list [ 0 ];
        interior = Iarray.of_list [ interior ];
        windows = Iarray.of_list [ w ];
      }
    in
    let x =
      A.Any
        (A.of_array D.Float32 xs
           (Array.init (Iarray.fold_left ( * ) 1 xs) (fun i ->
                Float.of_int (i + 1))))
    in
    let (), ls =
      Plan.traced (fun () ->
          agree_bits Support.cpu (backend ()) (fun b ->
              fold_into b pad [| 2 |] x))
    in
    let wide (t : Plan.traced) =
      List.mem t.kernel fold_kernels && divides_wide t
    in
    greater ~msg:"wide fold launches" int ~than:0
      (List.length (List.filter wide ls))
  in
  fold ~lo:0 ~interior:big
    { M.axis = 0; size = 2; step = big; dilation = 1 }
    [| 2; 2 |];
  fold ~lo:(big + 5) ~interior:0
    { M.axis = 0; size = 2; step = big + 6; dilation = big + 6 }
    [| 1; 2 |]

(* Folds of windows apart *)

(* A fold axis: [dst]'s extent, the padding, and a window of [size] taps [dil]
   apart at [step], or none. *)
type apart_axis = {
  n : int;
  alo : int;
  ahi : int;
  win : (int * int * int) option;
}

(* A fold whose windows do not overlap, of elements of [adt] from [aseed]
   through [aview]. *)
type apart = {
  aaxes : apart_axis array;
  adt : D.any;
  aview : view;
  aseed : int;
}

let pp_apart ppf c =
  let (D.Any dt) = c.adt in
  let axis ppf a =
    Format.fprintf ppf "%d lo %d hi %d" a.n a.alo a.ahi;
    Option.iter
      (fun (size, dil, step) ->
        Format.fprintf ppf " window %d dilation %d step %d" size dil step)
      a.win
  in
  Format.fprintf ppf "%s into [%a] %s (seed %d)" (D.name dt)
    (Format.pp_print_seq ~pp_sep:(fun ppf () -> Format.fprintf ppf "; ") axis)
    (Array.to_seq c.aaxes)
    (String.concat ", " (view_names c.aview))
    c.aseed

(* An axis whose windows tile their positions, reach within their step with or
   without gaps, or one of no window. A tiling axis's padding leaves no element
   of [dst] unread, but where its [dst] is too short for it; the others' cut
   windows at either end and leave elements no window reads, or no window at
   all. *)
let apart_axis =
  let open Gen in
  let tile =
    let* size = int_range 1 4 in
    let* nwin = int_range 1 4 in
    let* alo = int_range 0 3 in
    let+ ahi = int_range 0 3 in
    let n = Int.max 1 ((nwin * size) - alo - ahi) in
    { n; alo; ahi = (nwin * size) - alo - n; win = Some (size, 1, size) }
  in
  let spaced =
    let* size = int_range 1 4 in
    let* dil = int_range 1 3 in
    let reach = ((size - 1) * dil) + 1 in
    let* step = int_range reach (reach + 2) in
    let* nw = int_range 0 4 in
    let* extra = int_range 0 (step - 1) in
    let padded = (nw * step) + extra in
    let* alo = int_range (-2) 3 in
    let+ n = int_range 1 (padded + 3) in
    { n; alo; ahi = padded - alo - n; win = Some (size, dil, step) }
  in
  let plain =
    let* n = int_range 2 5 in
    let* alo = int_range (-1) 1 in
    let+ ahi = int_range (-1) 1 in
    { n; alo; ahi; win = None }
  in
  frequency [ (2, tile); (2, spaced); (1, plain) ]

let apart_gen =
  let open Gen in
  let* r = int_range 2 3 in
  let* aaxes = map Array.of_list (list ~size:(constant r) apart_axis) in
  let w =
    Array.fold_left
      (fun w a -> w + Option.fold ~none:0 ~some:(fun _ -> 1) a.win)
      0 aaxes
  in
  let+ adt =
    of_list ~pp:pp_dtype [ D.Any D.Float32; D.Any D.Bfloat16; D.Any D.Int4 ]
  and+ aview = view_of (r + w)
  and+ aseed = int in
  { aaxes; adt; aview; aseed }

let apart_pad c =
  let r = Array.length c.aaxes in
  let windows =
    List.filter_map
      (fun a ->
        Option.map
          (fun (size, dilation, step) -> { M.axis = a; size; step; dilation })
          c.aaxes.(a).win)
      (List.init r Fun.id)
  in
  {
    Nx_kernel.lo = Iarray.init r (fun a -> c.aaxes.(a).alo);
    hi = Iarray.init r (fun a -> c.aaxes.(a).ahi);
    interior = Iarray.init r (fun _ -> 0);
    windows = Iarray.of_list windows;
  }

(* The indices of [dst] along axis [a] that the taps of [nwin] windows read, as
   (window, tap, index), in order of window then tap. *)
let reads a nwin =
  let size, dil, step = Option.value a.win ~default:(1, 1, 1) in
  List.concat_map
    (fun q ->
      List.filter_map
        (fun j ->
          let i = (q * step) + (j * dil) - a.alo in
          if i >= 0 && i < a.n then Some (q, j, i) else None)
        (List.init size Fun.id))
    (List.init nwin Fun.id)

(* A fold of [6; 3] float32 under windows of one tap at step 2 along its first
   axis: rows 0, 2 and 4 are a tap's each, the others +0. *)
let one_tap_apart =
  {
    aaxes =
      [|
        { n = 6; alo = 0; ahi = 0; win = Some (1, 1, 2) };
        { n = 3; alo = 0; ahi = 0; win = None };
      |];
    adt = D.Any D.Float32;
    aview = plain 3;
    aseed = 1;
  }

(* A fold whose windows do not overlap has nx.cpu's bits, each element of [dst]
   one element of [x] or [+0], and runs no fold kernel. A NaN agrees with any
   NaN: a fold's element is a sum, whose NaN has an unspecified payload (Prog's
   NaN rule), and nx.cpu's quiets a signalling NaN of one term that the moves
   keep. *)
let law_apart c =
  let metal = backend () in
  let shape = Array.map (fun a -> a.n) c.aaxes in
  let pad = apart_pad c in
  match Nx_kernel.Shape.padded pad shape with
  | Error _ -> assume false
  | Ok xs ->
      let rs = Random.State.make [| c.aseed |] in
      let x = operand c.adt xs c.aview (fun _ -> element c.adt rs) in
      let (), ls =
        Plan.traced (fun () ->
            agree Support.cpu metal (fun b -> fold_into b pad shape x))
      in
      let folds =
        List.filter (fun (t : Plan.traced) -> List.mem t.kernel fold_kernels) ls
      in
      equal ~msg:"fold launches" int 0 (List.length folds);
      let r = Array.length shape in
      let axes =
        List.init r (fun a -> (c.aaxes.(a), reads c.aaxes.(a) xs.(a)))
      in
      let windowed f =
        List.exists
          (fun (a, rd) ->
            match a.win with
            | Some (size, _, _) when size > 1 -> f a size rd
            | _ -> false)
          axes
      in
      let tiles =
        List.for_all
          (fun (a, _) ->
            match a.win with
            | None -> true
            | Some (size, dil, step) -> step = size && (dil = 1 || size = 1))
          axes
      in
      let fills = fills ls in
      cover "no fill" (fills = 0);
      cover "a fill around a box" (fills > 0 && tiles);
      cover "a fill of every element" (fills > 0 && not tiles);
      cover "an element before every window"
        (List.exists (fun (a, _) -> a.alo < 0) axes);
      cover "a window cut at the first element"
        (windowed (fun _ _ rd ->
             match rd with (_, j, _) :: _ -> j > 0 | [] -> false));
      cover "a window cut at the last element"
        (windowed (fun _ size rd ->
             match List.rev rd with
             | (_, j, _) :: _ -> j < size - 1
             | [] -> false));
      cover "a window of one tap at step 2 or more"
        (List.exists
           (fun (a, _) ->
             match a.win with Some (1, _, step) -> step >= 2 | _ -> false)
           axes);
      cover "a dilated window within its step"
        (windowed (fun a _ _ ->
             match a.win with Some (_, dil, _) -> dil > 1 | None -> false));
      cover "gaps between windows"
        (List.exists
           (fun (a, _) ->
             match a.win with
             | Some (size, dil, step) -> step > ((size - 1) * dil) + 1
             | None -> false)
           axes);
      cover "a 4-bit dtype" (c.adt = D.Any D.Int4);
      cover "x of no element" (total xs = 0);
      cover "x permuted" (not (identity c.aview.perm))

(* A fold of 16x16 patches at step 16 of float32 moves 16 bytes a thread, in one
   launch, with no fill, and has nx.cpu's bits, any NaN for a NaN. *)
let test_patches () =
  let metal = backend () in
  let pad =
    {
      Nx_kernel.lo = Iarray.init 4 (fun _ -> 0);
      hi = Iarray.init 4 (fun _ -> 0);
      interior = Iarray.init 4 (fun _ -> 0);
      windows =
        Iarray.of_list
          [
            { M.axis = 2; size = 16; step = 16; dilation = 1 };
            { M.axis = 3; size = 16; step = 16; dilation = 1 };
          ];
    }
  in
  let shape = [| 2; 3; 32; 48 |] in
  let xs = Result.get_ok (Nx_kernel.Shape.padded pad shape) in
  let rs = Random.State.make [| 1 |] in
  let x =
    operand (D.Any D.Float32) xs (plain 6) (fun _ ->
        element (D.Any D.Float32) rs)
  in
  let (), ls =
    Plan.traced (fun () ->
        agree Support.cpu metal (fun b -> fold_into b pad shape x))
  in
  equal (list int) [ 128 ] (units ls)

(* A fold of 2-tap windows at step 2 along 4 axes of 4 elements, padded by one
   at each end, cuts the first and last window of each axis: 3 boxes an axis, 81
   moves. Under a launch budget their dispatches pass, the fold kernel computes
   it. Both give nx.cpu's bits, any NaN for a NaN. *)
let test_many_cuts () =
  let metal = backend () in
  let r = 4 in
  let pad =
    {
      Nx_kernel.lo = Iarray.init r (fun _ -> 1);
      hi = Iarray.init r (fun _ -> 1);
      interior = Iarray.init r (fun _ -> 0);
      windows =
        Iarray.init r (fun a ->
            { M.axis = a; size = 2; step = 2; dilation = 1 });
    }
  in
  let shape = Array.make r 4 in
  let xs = Result.get_ok (Nx_kernel.Shape.padded pad shape) in
  let rs = Random.State.make [| 1 |] in
  let x =
    operand (D.Any D.Float32) xs
      (plain (2 * r))
      (fun _ -> element (D.Any D.Float32) rs)
  in
  let run () =
    snd
      (Plan.traced (fun () ->
           agree Support.cpu metal (fun b -> fold_into b pad shape x)))
  in
  let folds ls =
    List.length
      (List.filter (fun (t : Plan.traced) -> List.mem t.kernel fold_kernels) ls)
  in
  let ls = run () in
  equal ~msg:"moves" int 81 (moves ls);
  equal ~msg:"fold launches" int 0 (folds ls);
  let ls = bounded 1e-4 run in
  equal ~msg:"moves" int 0 (moves ls);
  greater ~msg:"fold launches" int ~than:0 (folds ls)

(* Cuts *)

(* The least budget, within 1 %, under which the call [f ()] answers [Done], by
   bisection: [f] writes the same bits each time. *)
let least_done f =
  let rec go lo hi =
    if hi /. lo < 1.01 then hi
    else
      let m = sqrt (lo *. hi) in
      if bounded m (fun () -> fst (f ()) = A.Done) then go lo m else go m hi
  in
  go Plan.dispatch Plan.budget

(* At its least budget, a range gather of 4 rows of 200,000 runs at levels of 4
   cuts its runs, carries and positions, and an assembly of a box of 16 MiB its
   fill and its piece, into launches, which give nx.cpu's bits. *)
let test_cuts () =
  let metal = backend () in
  let ranges =
    {
      lead = 4;
      k = 200_000;
      n = 100;
      cells = 1;
      size = 20_000;
      rdt = D.Any D.Float32;
      rseed = 1;
    }
  and box =
    {
      bdt = D.Any D.Float32;
      rows = 1024;
      cols = 4096;
      r0 = 3;
      c0 = 5;
      h = 1000;
      w = 4000;
      bseed = 1;
    }
  in
  Nx_metal.bound_index ~runs:4 ();
  let (), ls =
    Fun.protect
      ~finally:(fun () -> Nx_metal.bound_index ())
      (fun () ->
        (* Found before the trace, so that it sees only the calls' launches. *)
        let lr = least_done (fun () -> ranges_call metal ranges)
        and lb = least_done (fun () -> box_call metal box) in
        Plan.traced (fun () ->
            bounded lr (fun () ->
                agree_bits Support.cpu metal (fun b -> ranges_on b ranges));
            bounded lb (fun () ->
                agree_bits Support.cpu metal (fun b -> assemble_box b box))))
  in
  List.iter
    (fun (what, k) -> greater ~msg:what int ~than:1 (count_of k ls))
    [
      ("runs launches", K.Runs);
      ("carry launches", K.Runs_carry);
      ("positions launches", K.Runs_positions);
      ("move launches", K.Move);
    ];
  greater ~msg:"fill launches" int ~than:1 (fills ls)

(* Scatters *)

(* The dtypes of a float Add nx.metal computes. *)
let add_dtypes =
  D.
    [
      Any Float32;
      Any Bfloat16;
      Any Float16;
      Any Float8_e4m3fn;
      Any Float8_e5m2;
      Any Float4_e2m1fn;
      Any Complex64;
    ]

(* A pass combines the updates of 256 positions. *)
let tree_covers (c : Tree_cases.case) =
  cover "one pass" (c.m > 1 && c.m <= 256);
  cover "two passes" (c.m > 256 && c.m <= 65536);
  cover "three passes" (c.m > 65536);
  cover "one target of every update" (c.m > 1 && c.d = 1)

(* Three passes, by one column over a few targets and over one, and what the
   draws reach too rarely for every run. *)
let tree_examples =
  let c = Tree_cases.plain_case in
  let past = 65536 + 700 in
  [
    { c with m = past };
    { c with m = past; d = 1; dt = D.Any D.Bfloat16 };
    { c with m = past; cols = 2; rows = true; dt = D.Any D.Complex64 };
    { c with m = 40; d = 1 };
    { c with cols = 3 };
    { c with m = 40; d = 0 };
    { c with m = 40; cols = 0 };
  ]

(* nx_metal.mli's scatter: a thread combines at most 256 values a pass whatever
   updates share a target, here every update of three passes on one of two
   targets. *)
let hot_cases =
  Nx_kernel.
    [
      (Add, D.Any D.Uint8);
      (Add, D.Any D.Int4);
      (Max, D.Any D.Bfloat16);
      (Min, D.Any D.Uint64);
      (Min, D.Any D.Complex64);
      (Set, D.Any D.Float32);
    ]

let test_hot (combine, d) =
  let c =
    scatter_example d combine ~ts:[| 2 |] ~axis:0 ~m:(65536 + 700) [| 1L |]
  in
  check_scatter c (scattered (backend ()) c)

(* Rows of two axes of updates that lie apart in memory, [lines] of [cols]
   columns, combine by a sort as nx.cpu combines them, through one pass and two:
   lines of less than a thread's columns, of several threads' and of what is
   left. The float Adds are of whole numbers, exact in any order. *)
let sorted_combines =
  Nx_kernel.
    [
      (Set, D.Any D.Uint8);
      (Add, D.Any D.Int8);
      (Add, D.Any D.Int4);
      (Add, D.Any D.Float32);
      (Max, D.Any D.Bfloat16);
      (Max, D.Any D.Int64);
      (Min, D.Any D.Complex64);
    ]

let lines =
  let open Gen in
  let pp ppf (c, D.Any dt) =
    Format.fprintf ppf "%s of %s" (combine_name c) (D.name dt)
  in
  let* m = frequency [ (1, int_range 2 40); (1, int_range 300 600) ] in
  let+ c = of_list ~pp sorted_combines
  and+ lines = int_range 1 3
  and+ cols = int_range 1 (3 * K.scatter_run) in
  (c, m, lines, cols)

let law_lines ((combine, d), m, lines, cols) =
  cover "less than a run" (cols > 1 && cols < K.scatter_run);
  cover "whole runs" (cols mod K.scatter_run = 0);
  cover "runs and a rest" (cols > K.scatter_run && cols mod K.scatter_run > 0);
  cover "several lines" (lines > 1 && cols > 1);
  cover "two passes" (m > 1 lsl K.scatter_level_bits);
  cover "a float32 Add" (combine = Nx_kernel.Add && d = D.Any D.Float32);
  let draw d r =
    if d = D.Any D.Float32 then f32 (Float.of_int (Random.State.int r 100 - 50))
    else element d r
  in
  let c =
    scatter_example d combine ~ts:[| 3; lines; cols |] ~axis:0 ~m
      ~broadcast:[ 1; 2 ]
      ~uv:{ (plain 3) with perm = [| 0; 2; 1 |] }
      ~draw [| 1L; 0L; 1L; 3L; 2L |]
  in
  check_scatter c (scattered (backend ()) c)

(* nx_metal.mli's scatters by atomics: every update of [g] groups on one of
   three targets gives nx.cpu's result, in launches cut down to a group's
   too. *)
let atomic_combines =
  Nx_kernel.
    [
      (Add, D.Any D.Int32);
      (Add, D.Any D.Uint32);
      (Add, D.Any D.Int64);
      (Add, D.Any D.Uint64);
      (Max, D.Any D.Int32);
      (Min, D.Any D.Int32);
      (Max, D.Any D.Uint32);
      (Min, D.Any D.Uint32);
      (Max, D.Any D.Float32);
      (Min, D.Any D.Float32);
    ]

let crowds =
  let pp ppf (c, D.Any dt) =
    Format.fprintf ppf "%s of %s" (combine_name c) (D.name dt)
  in
  Gen.pair (Gen.of_list ~pp atomic_combines) (Gen.int_range 1 9)

(* An element of [d] but a NaN, which would win over every other update. *)
let rec number d r =
  let e = element d r in
  if nan_of d e then number d r else e

let law_crowded ((combine, d), g) =
  let (D.Any dt) = d in
  cover "Add of 64 bits" (combine = Nx_kernel.Add && D.bits dt = 64);
  cover "Add of 32 bits" (combine = Nx_kernel.Add && D.bits dt = 32);
  cover "Max of float32" (combine = Nx_kernel.Max && d = D.Any D.Float32);
  cover "Min of float32" (combine = Nx_kernel.Min && d = D.Any D.Float32);
  cover "an extreme of int32" (combine <> Nx_kernel.Add && d = D.Any D.Int32);
  cover "an extreme of uint32" (combine <> Nx_kernel.Add && d = D.Any D.Uint32);
  let m = (g * K.threads K.Scatter_atomic) + 1 in
  let c =
    scatter_example d combine ~draw:number ~ts:[| 3 |] ~axis:0 ~m [| 1L |]
  in
  let metal = backend () in
  check_scatter c (scattered metal c);
  S.at_budgets (fun () -> [| elements (scattered metal c) |])

(* Scatters of updates of rank 5 and 6 whose axes nothing merges, past those a
   launch's words hold, give nx.cpu's result: the updates, the positions and
   [into] are read backwards from their axes' order in memory. *)
let deep_cases =
  Nx_kernel.
    [
      (Set, false, D.Any D.Int8);
      (Add, true, D.Any D.Float32);
      (Add, false, D.Any D.Int32);
      (Max, false, D.Any D.Float32);
      (Max, false, D.Any D.Int64);
    ]

let test_deep (combine, unique, d) =
  let metal = backend () in
  let rs = Random.State.make [| 5 |] in
  List.iter
    (fun (us, axis) ->
      let r = Array.length us and m = us.(axis) in
      let ts = along us axis (m + 2) in
      let v = { (plain r) with perm = Array.init r (fun a -> r - 1 - a) } in
      (* Position [j] of the axis goes to [m - j], or to one of two targets. The
         axis is the made array's [r - 1 - axis]. *)
      let k = ref (-1) in
      let below = total (Array.sub us 0 axis) in
      let place () =
        incr k;
        let j = !k / below mod m in
        Int64.of_int (if unique then m - j else j mod 2)
      in
      let c =
        {
          combine;
          saxis = axis;
          into = operand d ts v (fun _ -> element d rs);
          sidx = int64s us v place;
          updates = operand d us v (fun _ -> element d rs);
          sviews = [];
        }
      in
      let (), ls =
        Plan.traced (fun () -> check_scatter c (scattered metal ~unique c))
      in
      let ranks =
        List.filter_map
          (fun (t : Plan.traced) ->
            let at =
              match t.kernel with
              | K.Scatter_one | Scatter_atomic -> Some K.scatter_one_how
              (* The images of [into]; dst, whose images go back, is a run. *)
              | Scatter_image
                when Bytes.get_int64_le t.words (8 * K.scatter_image_back) = 0L
                ->
                  Some K.scatter_image_how
              | Scatter_keys -> Some K.scatter_keys_how
              | Scatter_last | Scatter_level_4 | Scatter_level_8 ->
                  Some K.scatter_last_how
              | _ -> None
            in
            let rank w =
              (Int64.to_int (Bytes.get_int64_le t.words (8 * w)) lsr K.how_rank)
              land 255
            in
            Option.map rank at)
          ls
      in
      greater ~msg:"scatter launches" int ~than:0 (List.length ranks);
      List.iter (greater ~msg:"axes" int ~than:K.move_holds) ranks)
    [ ([| 2; 3; 2; 3; 2 |], 1); ([| 2; 2; 3; 2; 2; 3 |], 2) ]

(* plan.mli's budget, planned on the host: a launch's traffic at the rate the
   estimate gives its GPU's cores fits {!Plan.budget}. Every update of 256 rows
   goes to one target of each of [cols] columns, so the threads of the first
   row's entries combine 256 values each and the others none, and a launch over
   the whole first row reads every value: 173 ms of them at 2^23 columns of
   adjacent float32 values, and 693 ms at 2^20 whose values lie a line apart. *)
let test_wide_rows (cols, step) =
  let m = 256 in
  let strided strides shape = L.v ~strides:(Iarray.of_list strides) shape in
  let us = Iarray.of_list [ m; cols ] in
  let one n = A.create Rig.host D.Float32 (Iarray.of_list [ 1; n ]) in
  let into = one cols and dst = one cols in
  (* The rows share their memory, which no plan reads. *)
  let u =
    A.v D.Float32 (strided [ 0; step ] us) (A.buffer (one (cols * step)))
  in
  let zero = A.create Rig.host D.Int64 (Iarray.of_list [ 1; 1 ]) in
  let idx = A.v D.Int64 (strided [ 0; 0 ] us) (A.buffer zero) in
  match
    Nx_metal.Index.scatter ~gpu:S.declared
      ~ops:[| A.Any dst; A.Any into; A.Any idx; A.Any u |]
      Add ~unique:false ~axis:0 ~dst ~into idx u
  with
  | Error r -> failf "the scatter answered %a" Nx_array_support.pp_answer r
  | Ok None -> fail "the scatter planned nothing"
  | Ok (Some p) ->
      let launches =
        List.filter
          (fun (l : Plan.launch) -> l.kernel = K.Scatter_level_4)
          (Array.to_list (Plan.unroll p.runs))
      in
      let bytes = if step = 1 then 4 else Plan.line in
      let rate = Plan.core_share *. Float.of_int Plan.fewest_cores in
      let row = ref 0 in
      List.iter
        (fun (l : Plan.launch) ->
          let word i = Int64.to_int (Bytes.get_int64_le l.words (8 * i)) in
          let first = word K.scatter_last_first in
          let threads =
            Int.min cols (word K.scatter_last_count) - Int.min cols first
          in
          row := !row + threads;
          at_most ~msg:"a launch's seconds of reads" float_exact
            ~than:Plan.budget
            (Float.of_int (threads * m * bytes) /. rate))
        launches;
      equal ~msg:"the first row's threads" int cols !row

(* The bits of a scatter's result do not depend on the widths its launches
   divide in and its keys take, which [keys] moves. *)
let law_widths (c, keys) =
  let (D.Any dt as d) = dtype_of c.into in
  let metal = backend () in
  if c.combine <> Nx_kernel.Set && not (metal.arith d) then assume false;
  let units = total (shape_of c.updates) in
  cover "an update" (units > 0);
  cover "Set" (c.combine = Nx_kernel.Set);
  cover "8-byte values" (c.combine <> Nx_kernel.Set && D.bits dt = 64);
  let want = elements (scattered metal c) in
  Nx_metal.bound_index ~keys ();
  let got =
    Fun.protect
      ~finally:(fun () -> Nx_metal.bound_index ())
      (fun () -> elements (scattered metal c))
  in
  equal (array string) want got

(* Elements of [d] whose bits arithmetic changes: NaNs, signalling ones among
   them, subnormals and zeros of both signs; every code of 8 bits or fewer. *)
let fragile (D.Any dt) =
  let bytes n v =
    String.init n (fun i -> Char.chr ((v lsr (8 * i)) land 255))
  in
  let singles =
    [
      0x7F800001;
      0xFFA00001;
      0x7FC01234;
      0xFFFFFFFF;
      1;
      0x80000001;
      0x7FFFFF;
      0x807FFFFF;
      0x80000000;
      0;
      0x7F800000;
      0xFF800000;
      0xFF800001;
      0x7FFFFFFF;
      0x7F7FFFFF;
      0xFF7FFFFF;
      0x3F800000;
    ]
  in
  match dt with
  | D.Float32 -> List.map (bytes 4) singles
  | D.Complex64 ->
      List.map2 (fun a b -> bytes 4 a ^ bytes 4 b) singles (List.rev singles)
  | D.Bfloat16 -> List.map (fun v -> bytes 2 (v lsr 16)) singles @ [ bytes 2 1 ]
  | D.Float16 ->
      List.map (bytes 2)
        [ 0x7C01; 0xFD01; 0x7E12; 0xFFFF; 1; 0x8001; 0x3FF; 0x83FF; 0x8000; 0 ]
  | _ -> List.init (1 lsl D.bits dt) (bytes 1)

(* Nx_kernel: where no update lands, the result is into's element, its bits
   unchanged, for each combine, [~unique] or not, in place or not. Each update
   but the last is dropped, and the last lands past the fragile elements. *)
let test_kept d =
  let metal = backend () in
  let es = Array.of_list (fragile d) in
  let n = Array.length es in
  let into = operand d [| n + 1 |] (plain 1) (fun i -> es.(i mod n)) in
  let updates = operand d [| 3 |] (plain 1) (fun _ -> es.(n - 1)) in
  let ps = Int64.[| -1L; of_int (n + 1); of_int n |] in
  let sidx = int64s [| 3 |] (plain 1) (positions_of ps) in
  List.iter
    (fun (combine, unique, in_place) ->
      let c = { combine; saxis = 0; into; sidx; updates; sviews = [] } in
      let got = elements (scattered metal ~unique ~in_place c) in
      equal
        ~msg:
          (Printf.sprintf "%s%s%s" (combine_name combine)
             (if unique then ", unique" else "")
             (if in_place then ", in place" else ""))
        (array string) es (Array.sub got 0 n))
    (List.concat_map
       (fun c ->
         List.concat_map
           (fun u -> [ (c, u, false); (c, u, true) ])
           [ false; true ])
       Nx_kernel.[ Set; Add; Max; Min ])

(* Scatters into int4 elements 1 to 6 of a buffer of 8, in place: the elements
   around them, in the words the destination shares, keep their bits. *)
let test_scatter_shared () =
  let metal = backend () in
  let module Kn = (val metal.kernels) in
  let ints dt xs = Support.on metal (A.of_array dt [| Array.length xs |] xs) in
  let run msg combine ~unique ps us want =
    let whole = A.buffer (ints D.Int4 (Array.init 8 (fun i -> i - 4))) in
    let was = bytes_of whole 4 in
    let dst = int4s whole ~first:1 6 in
    let idx = ints D.Int64 ps and u = ints D.Int4 us in
    equal ~msg answer A.Done
      (Kn.scatter combine ~unique ~axis:0 ~dst ~into:dst idx u);
    equal ~msg (array int) want (A.to_array (Support.host dst));
    let now = bytes_of whole 4 in
    equal ~msg int (was.(0) land 0xF) (now.(0) land 0xF);
    equal ~msg int (was.(3) lsr 4) (now.(3) lsr 4)
  in
  let twice = [| 5L; 0L; 5L |] and once = [| 5L; 0L; -1L |] in
  let us = [| 3; -2; 4 |] in
  run "Set" Set ~unique:false twice us [| -2; -2; -1; 0; 1; 4 |];
  run "Set, unique" Set ~unique:true once us [| -2; -2; -1; 0; 1; 3 |];
  run "Add" Add ~unique:false twice us [| -5; -2; -1; 0; 1; -7 |];
  run "Add, unique" Add ~unique:true once us [| -5; -2; -1; 0; 1; 5 |]

(* nx_metal.mli: a float32 Add of [n] updates on one target, all within a few
   binades of the least normal number, is within [γ(h) (|x| + Σ|ui|)] of the
   exact sum, [h = min n (⌈log2 m⌉ + 1)], and [(1 + γ(h)) (2n + 1) 2^-126] more
   for the flushes. float64 sums these values exactly. *)
let law_flushed (n, seed) =
  let rs = Random.State.make [| seed |] in
  let v () =
    round32
      (Float.ldexp
         (Random.State.float rs 2. -. 1.)
         (-128 + Random.State.int rs 5))
  in
  let x = v () and us = Array.init n (fun _ -> v ()) in
  let sum = Array.fold_left ( +. ) x us in
  cover "a subnormal update"
    (Array.exists (fun u -> u <> 0. && Float.abs u < 0x1p-126) us);
  cover "a subnormal sum" (sum <> 0. && Float.abs sum < 0x1p-126);
  let array xs = A.Any (A.of_array D.Float32 [| Array.length xs |] xs) in
  let c =
    {
      combine = Add;
      saxis = 0;
      into = array [| x |];
      sidx = int64s [| n |] (plain 1) (fun () -> 0L);
      updates = array us;
      sviews = [];
    }
  in
  let got = get32 (elements (scattered (backend ()) c)).(0) 0 in
  let rec log2 b = if 1 lsl b >= n then b else log2 (b + 1) in
  let h = Float.of_int (Int.min n (log2 0 + 1)) *. 0x1p-24 in
  let g = h /. (1. -. h) in
  let mag = Array.fold_left (fun a u -> a +. Float.abs u) (Float.abs x) us in
  at_most ~msg:"the error" float_exact
    ~than:((g *. mag) +. ((1. +. g) *. Float.of_int ((2 * n) + 1) *. 0x1p-126))
    (Float.abs (got -. sum))

(* nx_metal.mli's workspace: a scatter without [~unique] of [n] entries of
   [cols] updates, over three passes or by atomics, which take none. *)
let test_scatter_memory () =
  let metal = backend () in
  let module Kn = (val metal.kernels) in
  let make d s = A.create metal.device d (Iarray.of_array s) in
  let n = 1 lsl 20 and d = 1000 in
  let held (type a s) ?(sorts = true) (dt : (a, s) D.t) combine cols =
    let into = make dt [| d; cols |] and dst = make dt [| d; cols |] in
    let u = make dt [| n; cols |] in
    let col =
      Support.on metal
        (A.of_array D.Int64 [| n; 1 |]
           (Array.init n (fun j -> Int64.of_int (j * 7 mod d))))
    in
    let idx =
      Option.get (A.move (M.Broadcast (Iarray.of_array [| n; cols |])) col)
    in
    let value = Int.max 4 (D.bits dt / 8) in
    let entry =
      if not sorts then 0
      else if combine = Nx_kernel.Set then 28
      else 28 + (value * cols)
    in
    Kernels_cases.loop_held metal
      ~bound:(Rig.allocation metal.device ((entry * n) + 65536))
      (fun () ->
        equal answer A.Done
          (Kn.scatter combine ~unique:false ~axis:0 ~dst ~into idx u);
        Rig.Buffer.wait (A.buffer dst) Read_write)
  in
  held D.Float32 Set 1;
  held D.Float32 Add 1;
  held D.Uint8 Max 4;
  held D.Int64 Max 2;
  held ~sorts:false D.Int64 Add 2;
  held ~sorts:false D.Float32 Max 1

(* Budgets down to a group's *)

(* A call of one family's launches, over [g] groups of its units: a gather of
   [dt] elements, an assembly of int8 elements without a fill or with a fill of
   as many, a range gather's positions of [dt] or its runs, 4 a group, a scatter
   of [dt] updates, and a fold of a window of [taps] taps. *)
type family =
  | Gathered of D.any
  | Copied
  | Filled
  | Positioned of D.any
  | Ran
  | Scattered of Nx_kernel.combine * bool * D.any
  | Folded of int

type wave = { family : family; g : int; wseed : int }

let pp_wave ppf c =
  let name = function
    | Gathered (D.Any dt) -> "a gather of " ^ D.name dt
    | Copied -> "a copy"
    | Filled -> "a fill"
    | Positioned (D.Any dt) -> "positions of " ^ D.name dt
    | Ran -> "runs"
    | Scattered (combine, unique, D.Any dt) ->
        Printf.sprintf "a scatter %s of %s%s" (combine_name combine) (D.name dt)
          (if unique then ", unique" else "")
    | Folded taps -> Printf.sprintf "a fold of %d taps" taps
  in
  Format.fprintf ppf "%s over %d groups (seed %d)" (name c.family) c.g c.wseed

(* The runs a range gather's group holds under [bound_index ~runs]. *)
let group_runs = 4

let wave_gen =
  let open Gen in
  let dt =
    of_list ~pp:pp_dtype [ D.Any D.Float32; D.Any D.Int8; D.Any D.Int4 ]
  in
  let folded =
    let+ taps = int_range 1 40 in
    Folded taps
  in
  let scattered =
    let+ dt = dt
    and+ unique = bool
    and+ combine =
      of_list
        ~pp:(fun ppf c -> Format.pp_print_string ppf (combine_name c))
        Nx_kernel.[ Set; Add; Max; Min ]
    in
    Scattered (combine, unique, dt)
  in
  let+ family =
    one_of
      [
        map (fun d -> Gathered d) dt;
        constant Copied;
        constant Filled;
        map (fun d -> Positioned d) dt;
        constant Ran;
        scattered;
        folded;
      ]
  and+ g =
    of_list ~pp:Format.pp_print_int
      Plan.[ fewest_cores - 1; fewest_cores; fewest_cores + 1 ]
  and+ wseed = int in
  { family; g; wseed }

(* [c]'s call on [b]: [g] groups of units, the last of one. *)
let wave_on (b : Support.backend) c =
  let units per = (per * (c.g - 1)) + 1 in
  let rs = Random.State.make [| c.wseed |] in
  let ranges rdt ~k ~size =
    { lead = 1; k; n = 12; cells = 1; size; rdt; rseed = c.wseed }
  in
  match c.family with
  | Gathered dt ->
      let n = units (K.threads K.Move) and d = 50 in
      let x = operand dt [| d |] (plain 1) (fun _ -> element dt rs) in
      let idx =
        A.Any
          (A.of_array D.Int64 [| n |]
             (Array.init n (fun _ -> Int64.of_int (Random.State.int rs d))))
      in
      some (gather_on b ~axis:0 idx x)
  | Copied | Filled -> (
      let w = units (K.threads K.Move) in
      let piece =
        operand (D.Any D.Int8) [| 1; w |] (plain 2) (fun _ ->
            element (D.Any D.Int8) rs)
      in
      let piece = Support.on b (A.expect D.Int8 piece) in
      let cols = if c.family = Filled then 2 * w else w in
      let dst = A.create b.device D.Int8 (Iarray.of_list [ 1; cols ]) in
      let region =
        Iarray.of_list
          [
            { M.start = 0; count = 1; step = 1 };
            { M.start = 0; count = w; step = 1 };
          ]
      in
      let module Kn = (val b.kernels) in
      match Kn.assemble ~fill:0 ~dst (Iarray.of_list [ (region, piece) ]) with
      | A.Done -> [| A.Any dst |]
      | r -> failf "the kernels answered %a" Nx_array_support.pp_answer r)
  | Positioned rdt ->
      ranges_on b (ranges rdt ~k:40 ~size:(units (K.threads K.Runs_positions)))
  | Ran ->
      Nx_metal.bound_index ~runs:group_runs ();
      Fun.protect
        ~finally:(fun () -> Nx_metal.bound_index ())
        (fun () ->
          ranges_on b (ranges (D.Any D.Float32) ~k:(units group_runs) ~size:24))
  | Scattered (combine, unique, dt) ->
      let m = units K.scatter_threads in
      let d = if unique then m else 50 in
      let at j = if unique then m - 1 - j else Random.State.int rs d in
      let c =
        {
          combine;
          saxis = 0;
          into = operand dt [| d |] (plain 1) (fun _ -> element dt rs);
          sidx =
            A.Any
              (A.of_array D.Int64 [| m |]
                 (Array.init m (fun j -> Int64.of_int (at j))));
          updates = operand dt [| m |] (plain 1) (fun _ -> element dt rs);
          sviews = [];
        }
      in
      [| scattered b ~unique c |]
  | Folded taps -> (
      let n = units (K.threads K.Fold_2) in
      let f =
        {
          one_tap with
          fshape = [| 1; n |];
          size = [| 1; taps |];
          fseed = c.wseed;
        }
      in
      let xs = Result.get_ok (Nx_kernel.Shape.padded (pad_of f) f.fshape) in
      let (A.Any x) = operand f.fdt xs (plain 4) (fun _ -> element f.fdt rs) in
      let module Kn = (val b.kernels) in
      let x = Support.on b x in
      let dst = A.create b.device (A.dtype x) (Iarray.of_array f.fshape) in
      match Kn.fold (pad_of f) ~dst x with
      | A.Done -> [| A.Any dst |]
      (* No destination, which at_budgets reports with its budget. *)
      | A.Declined -> [||]
      | r -> failf "the kernels answered %a" Nx_array_support.pp_answer r)

(* plan.mli's whole groups: at each budget from one group's time of each of its
   launches up, a call of [g] groups, its last group of one unit, runs, with the
   bits of its unbounded call. *)
let law_wave c =
  let metal = backend () in
  S.at_budgets (fun () -> Array.map elements (wave_on metal c))

(* plan.mli's resident: a launch counts at most the groups a core holds at the
   threads Metal lets a group of its pipeline have, which its registers may put
   below a core's. *)
let test_resident () =
  let metal = backend () in
  let gpu = Nx_metal.gpu metal.device in
  let f32 = D.Any D.Float32 in
  List.iter
    (fun family ->
      let c = { family; g = 2; wseed = 1 } in
      let _, launches = Plan.traced (fun () -> wave_on metal c) in
      List.iter
        (fun (t : Plan.traced) ->
          let most = Plan.granted gpu t.kernel [||] / K.threads t.kernel in
          at_most ~msg:(K.name t.kernel) int ~than:most t.resident)
        launches)
    [
      Gathered f32;
      Copied;
      Filled;
      Positioned f32;
      Ran;
      Scattered (Set, true, f32);
      Scattered (Add, true, f32);
      Scattered (Set, false, f32);
      Scattered (Add, false, f32);
      Scattered (Add, false, D.Any D.Int64);
      Folded 5;
    ]

(* Declines *)

(* Under a budget no unit's launch fits, every call declines. *)
let test_declines () =
  let metal = backend () in
  let module Kn = (val metal.kernels) in
  let x =
    Support.on metal (A.of_array D.Float32 [| 4 |] [| 1.; 2.; 3.; 4. |])
  in
  let idx =
    Support.on metal (A.of_array D.Int64 [| 4 |] [| 3L; 2L; 1L; 0L |])
  in
  let ints a = Support.on metal (A.of_array D.Int64 [| 2 |] a) in
  let dst () = A.create metal.device D.Float32 (Iarray.of_list [ 4 ]) in
  let region = Iarray.of_list [ { M.start = 1; count = 2; step = 1 } ] in
  let piece = Support.on metal (A.of_array D.Float32 [| 2 |] [| 5.; 6. |]) in
  bounded 1e-15 (fun () ->
      equal answer A.Declined (Kn.gather ~axis:0 ~dst:(dst ()) idx x);
      equal answer A.Declined
        (Kn.gather_ranges ~dst:(dst ())
           ~starts:(ints [| 0L; 2L |])
           ~ends:(ints [| 2L; 4L |])
           x);
      equal answer A.Declined
        (Kn.assemble ~fill:0. ~dst:(dst ())
           (Iarray.of_list [ (region, piece) ]));
      List.iter
        (fun (combine, unique) ->
          equal answer A.Declined
            (Kn.scatter combine ~unique ~axis:0 ~dst:(dst ()) ~into:x idx x))
        Nx_kernel.[ (Set, true); (Set, false); (Add, true); (Add, false) ])

let () =
  exit
    (run "nx_metal.moves"
       [
         group "gathers"
           [
             prop
               ~examples:[ (cut_example, 1.) ]
               "a gather cut into launches has nx.cpu's bits" cut_gathers
               law_cut;
             prop
               ~examples:[ (cut_example, 1.) ]
               "a gather cut into launches, a part each, has nx.cpu's bits"
               cut_gathers
               (fun c -> parted (fun () -> law_cut c));
             cases "a take of rows moves rows in the widest unit"
               ~id:(fun (D.Any dt, w, u) ->
                 Printf.sprintf "%s rows of %d, units of %d bits" (D.name dt) w
                   u)
               row_cases rows;
             test "a gather of one byte writes one byte" test_one_byte;
             test "a gather from a source on 2 bytes moves elements"
               test_unaligned_source;
             test
               "a gather into int4 elements keeps the elements beside them in \
                their words"
               test_gather_shared;
             test
               "a gather beside its source in one word keeps the source's \
                elements"
               test_gather_beside;
           ];
         group "assemblies"
           [
             test
               "an assembly into int4 elements keeps the elements beside them \
                in their words"
               test_assemble_shared;
             prop "a box over a fill has nx.cpu's bits"
               (Gen.with_pp pp_box box_gen)
               law_box;
             prop "a box at rank 3 and a piece over it have nx.cpu's bits"
               (Gen.with_pp pp_complement complement_gen)
               law_complement;
             prop
               "a box at rank 3 and a piece over it, a part a launch, have \
                nx.cpu's bits" (Gen.with_pp pp_complement complement_gen)
               (fun c -> parted (fun () -> law_complement c));
           ];
         group "range gathers"
           [
             prop "runs in levels give nx.cpu's bits"
               (Gen.with_pp pp_ranges ranges_gen)
               law_levels;
             prop "runs in levels, a part a launch, give nx.cpu's bits"
               (Gen.with_pp pp_ranges ranges_gen) (fun c ->
                 parted (fun () -> law_levels c));
             prop "positions in chunks give nx.cpu's bits"
               (Gen.with_pp pp_chunked chunked_gen)
               law_chunks;
             prop "positions in chunks, a part a launch, give nx.cpu's bits"
               (Gen.with_pp pp_chunked chunked_gen) (fun c ->
                 parted (fun () -> law_chunks c));
             test "a source position past 2^32 reads zero bits" test_far_start;
           ];
         group "scatters"
           [
             prop ~examples:tree_examples
               "a float Add is x + S, S the position tree's sum of the updates"
               (Tree_cases.cases add_dtypes) (fun c ->
                 Tree_cases.law ~covers:tree_covers (backend ()) c);
             prop "a float32 Add that flushes is within its bound"
               (Gen.pair (Gen.int_range 1 300) Gen.int)
               law_flushed;
             cases "every update on one target combines in order"
               ~id:(fun (c, D.Any dt) -> combine_name c ^ " of " ^ D.name dt)
               hot_cases test_hot;
             prop "rows of lines apart combine as nx.cpu's" lines law_lines;
             prop "every update on one target combines by atomics" crowds
               law_crowded;
             prop "64-bit divisions and keys give the same bits"
               (Gen.pair scatters (Gen.int_range 0 6))
               law_widths;
             cases "a target of no update keeps its bits"
               ~id:(fun (D.Any dt) -> D.name dt)
               add_dtypes test_kept;
             cases "updates of rank 5 and 6 give nx.cpu's result"
               ~id:(fun (c, unique, D.Any dt) ->
                 Printf.sprintf "%s of %s%s" (combine_name c) (D.name dt)
                   (if unique then ", unique" else ""))
               deep_cases test_deep;
             cases "a launch over rows that combine at once fits the budget"
               ~id:(fun (cols, step) ->
                 Printf.sprintf "%d columns, a step of %d" cols step)
               [ (1 lsl 23, 1); (1 lsl 20, 32) ]
               test_wide_rows;
             test
               "a scatter into int4 elements keeps the elements beside them in \
                their words"
               test_scatter_shared;
             test "scatters in a loop hold one scatter's workspace"
               test_scatter_memory;
           ];
         group "folds"
           [
             prop "a fold in ranges of taps agrees with nx.cpu"
               ~examples:
                 [
                   narrow_divisions;
                   one_tap;
                   two_windows;
                   late_first;
                   group_range;
                 ]
               (Gen.with_pp pp_tapped tapped_gen)
               law_tapped;
             prop
               "a fold in ranges of taps, a part a launch, agrees with nx.cpu"
               ~examples:
                 [
                   narrow_divisions;
                   one_tap;
                   two_windows;
                   late_first;
                   group_range;
                 ] (Gen.with_pp pp_tapped tapped_gen) (fun c ->
                 parted (fun () -> law_tapped c));
             test "a fold's element first read past the first range agrees"
               test_late_first;
             test "a fold of -0 taps in ranges gives -0" test_negative_zero;
             test "a fold past 2^31 divides in 64 bits" test_wide;
             test "a fold whose scan takes a launch plans its taps whole"
               test_scan_whole;
             test
               "a fold's range from a tap past every tap reading an element \
                keeps its sum"
               test_past_last;
             prop "a fold of windows apart moves elements with nx.cpu's bits"
               ~examples:[ one_tap_apart ]
               (Gen.with_pp pp_apart apart_gen)
               law_apart;
             test "a fold of 16x16 patches moves 16 bytes a thread" test_patches;
             test
               "a fold of windows apart cut along many axes moves its boxes, \
                or runs the fold kernel past a launch's dispatches"
               test_many_cuts;
           ];
         test "launches cut by the budget give nx.cpu's bits" test_cuts;
         prop
           "a call of a wave of groups runs at each budget its groups fit, \
            with its bits"
           (Gen.with_pp pp_wave wave_gen)
           law_wave;
         test
           "a launch counts at most the groups a core holds at its pipeline's \
            threads"
           test_resident;
         test "a call no unit's launch fits declines" test_declines;
       ])
