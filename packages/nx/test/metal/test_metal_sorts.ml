(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* nx.metal's sorts on the machine's Metal GPU 0, skipping without one: each
   path nx_metal.mli names (Sorts and numbering) gives nx.cpu's bits and takes
   the launches the section states, under the hidden bounds that reach 64-bit
   positions and carries, many parts, split launches and buffers of a call's own
   with small arrays. *)

open Windtrap
module A = Nx_array
module D = Nx_array.Dtype
module L = Nx_array.Layout
module K = Nx_metal.Kernels
module Plan = Nx_metal.Plan
module S = Nx_metal_support
module Support = Nx_kernels_support

let pp_any ppf (D.Any dt) = D.pp ppf dt

let answer =
  Testable.make ~pp:Nx_array_support.pp_answer ~equal:(fun a b -> a = b)

let backend () =
  match Support.metal () with
  | Some b -> b
  | None -> skip ~reason:"no Metal GPU nx.metal computes on" ()

(* Inputs

   An operand's elements: each at random, every one the same, or each one of
   four, so that ties are common and a key byte may be shared; or at random but
   in the first half of the operand's bytes, whose elements keep only their low
   byte, so that slices there share their other key bytes and take fewer passes
   than the slices after them. A sub-byte element's byte holds equal codes. *)
type draw = Random | Equal | Few | Mixed

let pp_draw ppf d =
  Format.pp_print_string ppf
    (match d with
    | Random -> "random"
    | Equal -> "equal"
    | Few -> "four values"
    | Mixed -> "low bytes in the first half")

(* [n] bytes of elements of [eb] bytes drawn by [d]. *)
let draw_bytes st d ~eb ~sub n =
  let element () =
    if sub then String.make 1 (Char.chr (Random.State.int st 16 * 17))
    else String.init eb (fun _ -> Char.chr (Random.State.int st 256))
  in
  let b = Bytes.create n in
  (match d with
  | Random | Mixed ->
      for i = 0 to n - 1 do
        let low = d = Random || 2 * i >= n || i mod eb = 0 in
        Bytes.set b i
          (if low then Char.chr (Random.State.int st 256) else '\000')
      done
  | Equal | Few ->
      let pool =
        Array.init (if d = Equal then 1 else 4) (fun _ -> element ())
      in
      let w = String.length pool.(0) in
      let i = ref 0 in
      while !i < n do
        let e = pool.(Random.State.int st (Array.length pool)) in
        Bytes.blit_string e 0 b !i (Int.min w (n - !i));
        i := !i + w
      done);
  Bytes.unsafe_to_string b

(* A fresh array of [dt] over [layout]'s span, its bytes drawn by [d]. *)
let drawn st (type v s) (dt : (v, s) D.t) d layout =
  let _, hi = L.span layout in
  let bits = D.bits dt in
  let bytes = ((hi * bits) + 7) / 8 in
  let base = A.create (S.device ()) D.Uint8 (Iarray.of_array [| bytes |]) in
  let b = A.buffer base in
  let s = draw_bytes st d ~eb:(Int.max 1 (bits / 8)) ~sub:(bits < 8) bytes in
  Rig.Buffer.blit_from_string s 0 b 0 bytes;
  A.v dt layout b

(* Sorts *)

type path = Block | Select | Radix | Merge

let pp_path ppf p =
  Format.pp_print_string ppf
    (match p with
    | Block -> "block"
    | Select -> "select"
    | Radix -> "radix"
    | Merge -> "runs and merges")

let path_t = Testable.make ~pp:pp_path ~equal:( = )
let by_estimate : Nx_metal.Sort.path = Estimate

type case = {
  dt : D.any;
  slices : int array;  (** The other axes' extents. *)
  n : int;
  outer : bool;  (** Along the first axis, the others after it. *)
  steps : int;  (** Of the slices' axes, which no merge shortens past 1. *)
  keep : int;
  descending : bool;
  draw : draw;
  parts : int;
  wide : int;
  budget : float option;  (** A multiple of the call's least budget. *)
  fresh : bool;
  plan : Nx_metal.Sort.outer;  (** A strided slice's plan. *)
  force : Nx_metal.Sort.path;  (** The path, or the estimate's. *)
  positions : int;  (** The least bytes of a select's positions. *)
  seed : int;
}

let pp_case ppf c =
  Format.fprintf ppf
    "sort%s along %s of %a, %d slices of %d keeping %d%s, %a; parts %d, wide \
     %d, positions of %d bytes or more, %s%s%s%s"
    (if c.descending then " descending" else "")
    (if c.outer then "the first axis" else "the last axis")
    pp_any c.dt
    (Array.fold_left ( * ) 1 c.slices)
    c.n c.keep
    (if c.steps > 1 then Printf.sprintf ", slices %d apart" c.steps else "")
    pp_draw c.draw c.parts c.wide c.positions
    (match c.plan with
    | Nx_metal.Sort.Estimate -> "plan by estimate"
    | Strided -> "strided"
    | Transposed -> "transposed")
    (match c.budget with
    | None -> ""
    | Some m -> Printf.sprintf ", launches of %g its least budget" m)
    (if c.fresh then ", buffers of its own" else "")
    (match c.force with
    | Nx_metal.Sort.Estimate -> ""
    | Block -> ", forced in a block"
    | Radix -> ", forced by radix"
    | Merge -> ", forced by runs and merges")

let shape c =
  if c.outer then Array.append [| c.n |] c.slices
  else Array.append c.slices [| c.n |]

let axis c = if c.outer then 0 else Array.length c.slices

(* x's layout: C order, but each slice axis outside another axis [steps - 1]
   elements further apart, so that no two merge. *)
let x_layout c =
  let s = shape c in
  let r = Array.length s in
  let strides = Array.make r 1 in
  for j = r - 2 downto 0 do
    let gap = if j = axis c then 0 else c.steps - 1 in
    strides.(j) <- (strides.(j + 1) * s.(j + 1)) + gap
  done;
  L.v ~strides:(Iarray.of_array strides) (Iarray.of_array s)

(* nx_metal.mli's block length: 4096 elements, 2048 of 16 bytes. *)
let cap (D.Any dt) = if D.bits dt = 128 then 2048 else 4096

(* nx_metal.mli's run: 4096 elements of at most 4 bytes, 1024 of wider ones; and
   the longest slice that sorts as one run. *)
let run_length (D.Any dt) = if D.bits dt <= 32 then 4096 else 1024

let one_run_most (D.Any dt) =
  if D.bits dt <= 32 then 4096 else if D.bits dt = 64 then 2048 else 1024

let one_run c = c.n > 512 && c.n <= one_run_most c.dt

(* The paths nx_metal.mli lets [c]'s slices take. *)
let ways c =
  let cap = cap c.dt in
  if c.n <= cap then Block :: (if one_run c then [ Merge ] else [])
  else if c.keep <= cap / 4 then [ Select ]
  else Radix :: (if c.n <= 1 lsl 31 then [ Merge ] else [])

(* The path [c] takes by its bound, where it is one [c] may take. *)
let forced c =
  match c.force with
  | Nx_metal.Sort.Estimate -> None
  | Block -> Some Block
  | Radix -> Some Radix
  | Merge -> Some Merge

(* The path a sort's launches took. *)
let taken launches =
  let has prefix =
    List.exists
      (fun (l : Plan.traced) -> String.starts_with ~prefix (K.name l.kernel))
      launches
  in
  if has "sort_run" then Merge
  else if has "sort_scatter" then Radix
  else if has "sort_round" then Select
  else Block

(* The merge passes of a slice of [n] past one run. *)
let merges c =
  let runs = (c.n + run_length c.dt - 1) / run_length c.dt in
  let rec go m = if 1 lsl m >= runs then m else go (m + 1) in
  if c.n <= cap c.dt then 0 else go 0

let check_path c p =
  match forced c with
  | Some f -> equal ~msg:"the forced path" path_t f p
  | None ->
      equal ~msg:"a path nx_metal.mli allows" (list path_t) [ p ]
        (List.filter (( = ) p) (ways c))

let key_bytes (D.Any dt) = Int.max 1 (D.bits dt / 8)
let bits (D.Any dt) = D.bits dt

(* The bytes of [n - 1]. *)
let position_bytes n =
  let rec go b = if b < 8 && (n - 1) lsr (8 * b) <> 0 then go (b + 1) else b in
  go 1

(* The least budget, within 1 %, under which [c]'s sort plans for the test
   device under the other bounds in force, by bisection of host plans: the
   planner's own boundary. *)
let least_budget c =
  let operand buffer dt layout =
    {
      Nx_metal.Operands.dtype = dt;
      layout;
      buffer;
      skew = 0;
      residue = 0;
      pad = None;
    }
  in
  let y = shape c in
  y.(axis c) <- c.keep;
  let y = L.contiguous (Iarray.of_array y) in
  let gpu = Nx_metal.gpu (S.device ()) in
  let plans s =
    Plan.bound_budget s;
    Result.is_ok
      (Nx_metal.Sort.of_facts ~gpu ~axis:(axis c) ~descending:c.descending
         ~shares:false ~values:(operand 0 c.dt y)
         ~positions:(operand 1 (D.Any D.Int64) y)
         (operand 2 c.dt (x_layout c)))
  in
  let rec go lo hi =
    if hi /. lo < 1.01 then hi
    else
      let m = sqrt (lo *. hi) in
      if plans m then go lo m else go m hi
  in
  let least = go Plan.dispatch Plan.budget in
  Plan.bound_budget Plan.budget;
  least

let with_bounds c f =
  let restore () =
    Nx_metal.bound_sorts ~parts:256 ~wide:32;
    Nx_metal.Sort.bound_outer Estimate;
    Nx_metal.Sort.bound_positions 1;
    Nx_metal.Sort.bound_path Estimate;
    Plan.bound_budget Plan.budget;
    let mib = 1024 * 1024 in
    Nx_metal.bound_fresh ~workspace:(64 * mib) ~tickets:(4 * mib)
  in
  Fun.protect ~finally:restore (fun () ->
      Nx_metal.bound_sorts ~parts:c.parts ~wide:c.wide;
      Nx_metal.Sort.bound_outer c.plan;
      Nx_metal.Sort.bound_positions c.positions;
      Nx_metal.Sort.bound_path c.force;
      Option.iter
        (fun m ->
          Plan.bound_budget (Float.min Plan.budget (m *. least_budget c)))
        c.budget;
      if c.fresh then Nx_metal.bound_fresh ~workspace:0 ~tickets:0;
      f ())

let kernel_count prefix launches =
  List.length
    (List.filter
       (fun (l : Plan.traced) -> String.starts_with ~prefix (K.name l.kernel))
       launches)

(* The parts of nx.metal's plan of the sort of [x] into [values] and
   [positions], under the bounds in force: those its door submits. *)
let planned_parts c ~values ~positions x =
  Plan.unseen (fun () ->
      match
        Nx_metal.Sort.sort
          ~gpu:(Nx_metal.gpu (S.device ()))
          ~axis:(axis c) ~descending:c.descending ~values ~positions x
      with
      | Ok (Some p) -> Array.length p.parts
      | Ok None | Error _ -> 0)

(* The sort of [c] on the GPU and on nx.cpu: values and positions of each, and
   the GPU's launches; [None] where nx.metal declines and [declinable]. [parts]
   gets the parts of the GPU call's plan. *)
let sorts ?(declinable = false) ?parts c =
  let (D.Any dt) = c.dt in
  let st = Random.State.make [| c.seed |] in
  let x = drawn st dt c.draw (x_layout c) in
  let y = shape c in
  y.(axis c) <- c.keep;
  let y = Iarray.of_array y in
  let on d k =
    let values = A.create d dt y and positions = A.create d D.Int64 y in
    let r = k ~values ~positions in
    (r, A.Any values, A.Any positions)
  in
  let (got, gv, gp), launches =
    Plan.traced (fun () ->
        with_bounds c (fun () ->
            on (S.device ()) (fun ~values ~positions ->
                Option.iter
                  (fun r -> r := planned_parts c ~values ~positions x)
                  parts;
                Nx_metal.sort ~axis:(axis c) ~descending:c.descending ~values
                  ~positions x)))
  in
  let xh = Support.host x in
  let module C = (val Support.cpu.kernels) in
  let want, wv, wp =
    on Rig.host (fun ~values ~positions ->
        C.sort ~axis:(axis c) ~descending:c.descending ~values ~positions xh)
  in
  equal ~msg:"nx.cpu's answer" answer A.Done want;
  match got with
  | A.Declined when declinable -> None
  | A.Done -> Some ((gv, gp), (wv, wp), launches)
  | r -> failf "nx.metal answered %a" Nx_array_support.pp_answer r

let agree ((gv, gp), (wv, wp)) =
  equal ~msg:"positions" (array string) (Support.elements wp)
    (Support.elements gp);
  equal ~msg:"values" (array string) (Support.elements wv) (Support.elements gv)

(* Whether x's slices step by more than one element, of a byte or more, which
   nx.metal may copy contiguous before it sorts them. *)
let strided c =
  let (D.Any dt) = c.dt in
  c.n > 1 && D.bits dt >= 8 && abs (L.stride (x_layout c) (axis c)) <> 1

(* nx_metal.mli's launches of each path, unsplit, after a copy's where x is
   copied: one block; [k + p + 3] to select, [p] the positions' bytes; [2 + k]
   or [2 + 2k] by radix, the [k] counts where a slice has several parts; [1 + M]
   by runs and merges. *)
let check_launches c p launches =
  let k = key_bytes c.dt in
  let copies = kernel_count "copy" launches in
  let total = List.length launches - copies in
  cover "a strided slice copied" (copies > 0);
  cover "a strided slice read where it lies" (strided c && copies = 0);
  (match c.plan with
  | Nx_metal.Sort.Estimate -> ()
  | Strided -> equal ~msg:"copies of strided slices" int 0 copies
  | Transposed -> equal ~msg:"slices copied" bool (strided c) (copies > 0));
  let copied = List.filteri (fun i _ -> i < copies) launches in
  equal ~msg:"copies first" int copies (kernel_count "copy" copied);
  match p with
  | Block -> equal ~msg:"block launches" int 1 total
  | Merge ->
      let names =
        String.concat " "
          (List.map (fun (l : Plan.traced) -> K.name l.kernel) launches)
      in
      equal ~msg:("runs and merges launches: " ^ names) int (1 + merges c) total
  | Select ->
      let p = Int.max c.positions (position_bytes c.n) in
      equal ~msg:"select launches" int (k + p + 3) total
  | Radix ->
      let counts = kernel_count "sort_count" launches in
      cover "several parts" (counts > 0);
      cover "one part" (counts = 0);
      equal ~msg:"radix counts" bool true (counts = 0 || counts = k);
      equal ~msg:"radix launches" int (2 + k + counts) total

let law_sorts c =
  let got, want, launches =
    match sorts c with Some r -> r | None -> fail "a sort declined"
  in
  let p = taken launches in
  check_path c p;
  cover "block" (p = Block);
  cover "select" (p = Select);
  cover "radix" (p = Radix);
  cover "runs and merges" (p = Merge);
  cover "forced in a block" (c.force = Block);
  cover "forced by radix" (c.force = Radix);
  cover "forced by runs and merges" (c.force = Merge);
  cover "slices of a cap" (c.n = cap c.dt);
  cover "slices of a cap and one" (c.n = cap c.dt + 1);
  cover "several slices a block group"
    (p = Block && c.n > 1
    && 2 * c.n <= cap c.dt
    && Array.fold_left ( * ) 1 c.slices > 1);
  cover "one element a slice" (c.n = 1);
  cover "keeps a quarter of a cap" (c.keep = cap c.dt / 4);
  cover "keeps a quarter of a cap and one" (c.keep = (cap c.dt / 4) + 1);
  cover "along the first axis" c.outer;
  cover "along the first axis, copied"
    (c.outer && c.plan = Transposed && strided c);
  cover "along the first axis, where it lies" (c.outer && c.plan = Strided);
  cover "8-byte positions" (p = Select && c.positions = 8);
  cover "slices apart" (c.steps > 1);
  cover "complex128" (c.dt = D.Any D.Complex128);
  cover "64-bit keys by radix" (p = Radix && bits c.dt = 64);
  cover "sub-byte by radix" (p = Radix && bits c.dt < 8);
  cover "64-bit positions and carries"
    ((p = Select || p = Radix) && c.n >= 1 lsl c.wide);
  cover "every key equal" (c.draw = Equal && p = Radix);
  cover "four keys" (c.draw = Few && p = Radix);
  agree (got, want);
  if c.budget = None && not c.fresh then check_launches c p launches

(* Every dtype, at slice lengths about each path's edges. *)
let case_gen =
  let open Gen in
  (* Every dtype, and more often those whose covers are rarest among them:
     16-byte keys, sub-byte elements and 8-byte keys. *)
  let bits b = List.filter (fun (D.Any d) -> b (D.bits d)) D.all in
  let* dt =
    frequency
      [
        (4, of_list ~pp:pp_any D.all);
        (1, constant (D.Any D.Complex128));
        (1, of_list ~pp:pp_any (bits (fun b -> b < 8)));
        (1, of_list ~pp:pp_any (bits (fun b -> b = 64)));
      ]
  in
  let cap = cap dt in
  let* p = int_range 0 2 in
  let* n =
    match p with
    | 0 ->
        frequency
          [
            (1, constant 1);
            (3, int_range 2 64);
            (2, int_range 65 (cap - 2));
            (2, of_list ~pp:Format.pp_print_int [ cap - 1; cap ]);
          ]
    | _ ->
        frequency
          [ (1, constant (cap + 1)); (3, int_range (cap + 2) (3 * cap)) ]
  in
  let* keep =
    match p with
    | 1 -> frequency [ (2, constant (cap / 4)); (3, int_range 1 (cap / 4)) ]
    | 2 ->
        frequency
          [
            (2, constant ((cap / 4) + 1));
            (1, constant n);
            (2, int_range ((cap / 4) + 1) n);
          ]
    | _ -> frequency [ (3, constant n); (1, int_range 1 n) ]
  in
  let* slices =
    if n <= 64 then array ~size:(int_range 0 3) (int_range 1 5)
    else if n <= cap then array ~size:(int_range 0 2) (int_range 1 4)
    else
      frequency
        [ (2, constant [||]); (1, map (fun k -> [| k |]) (int_range 2 3)) ]
  in
  let* outer = frequency [ (3, constant false); (1, constant true) ] in
  let* steps = frequency [ (4, constant 1); (1, int_range 2 3) ] in
  let* descending = bool in
  let* draw =
    frequency [ (2, constant Random); (1, constant Equal); (2, constant Few) ]
  in
  let* parts = frequency [ (2, constant 256); (1, int_range 1 4) ] in
  let* wide =
    frequency
      [
        (2, constant 32); (1, int_range 10 (Int.max 10 (position_bytes n * 8)));
      ]
  in
  let* plan =
    frequency
      [
        (2, constant Nx_metal.Sort.Estimate);
        (1, constant Nx_metal.Sort.Strided);
        (2, constant Nx_metal.Sort.Transposed);
      ]
  in
  let* positions =
    frequency [ (3, constant 1); (2, constant 8); (1, int_range 2 7) ]
  in
  let* force =
    match p with
    | 0 ->
        frequency
          [ (3, constant by_estimate); (1, constant Nx_metal.Sort.Block) ]
    | 1 -> constant by_estimate
    | _ ->
        frequency
          [
            (2, constant by_estimate);
            (1, constant Nx_metal.Sort.Radix);
            (1, constant Nx_metal.Sort.Merge);
          ]
  in
  let+ seed = nat in
  {
    dt;
    slices;
    n;
    outer;
    steps;
    keep;
    descending;
    draw;
    parts;
    wide;
    budget = None;
    fresh = false;
    plan;
    force;
    positions;
    seed;
  }

let cases = Gen.with_pp pp_case case_gen

(* A case of [n] elements a slice, keeping all, ascending, of random float32
   keys unless stated. *)
let example ?(dt = D.Any D.Float32) ?(slices = [||]) ?(outer = false)
    ?(steps = 1) ?keep ?(descending = false) ?(draw = Random) ?(parts = 256)
    ?(wide = 32) ?(plan = Nx_metal.Sort.Estimate) ?(force = by_estimate)
    ?(positions = 1) n =
  let keep = Option.value keep ~default:n in
  {
    dt;
    slices;
    n;
    outer;
    steps;
    keep;
    descending;
    draw;
    parts;
    wide;
    budget = None;
    fresh = false;
    plan;
    force;
    positions;
    seed = n + Array.length slices;
  }

(* Every cover of law_sorts, so that each run reaches each of them. *)
let examples =
  let f32 = D.Any D.Float32 in
  let cap = cap f32 in
  let outer = example ~slices:[| 32 |] ~outer:true in
  [
    example ~slices:[| 3; 2 |] 1;
    example ~slices:[| 4 |] ~steps:2 100;
    example ~slices:[| 2 |] cap;
    example ~dt:(D.Any D.Complex128) ~slices:[| 2 |] ~descending:true 2048;
    outer ~plan:Transposed 300;
    outer ~plan:Transposed ~force:Radix (cap + 1);
    outer ~plan:Strided 300;
    example ~keep:(cap / 4) ~positions:8 ~draw:Equal (cap + 1);
    example ~keep:((cap / 4) + 1) ~draw:Few ~force:Radix (3 * cap);
    example ~parts:1 ~force:Radix (cap + 1);
    example ~slices:[| 2 |] ~force:Radix (3 * cap);
    example ~dt:(D.Any D.Int64) ~wide:12 ~force:Radix (cap + 1);
    example ~dt:(D.Any D.Uint4) ~slices:[| 2 |] ~force:Radix (2 * cap);
    example ~draw:Equal ~force:Radix (cap + 1);
    example ~force:Block 1000;
    example ~force:Merge ~slices:[| 2 |] (cap + 1);
  ]

(* Staged: slices along the first axis, of a byte or more and so strided, which
   the sort copies contiguous first, under 2^-7 to 4 times the call's least
   budget, log-uniform, where below it the copy or the sort has no group within
   a launch's time; and a third of the time under 2^-30 to 2^-20 times it, below
   a launch's fixed cost, where the copy has none. *)
let staged_gen =
  let open Gen in
  let* dt =
    of_list ~pp:pp_any (List.filter (fun (D.Any d) -> D.bits d >= 8) D.all)
  in
  let cap = cap dt in
  let* n =
    frequency [ (3, int_range 2 64); (1, int_range (cap + 1) (2 * cap)) ]
  in
  let* count = int_range 2 8 in
  let* budget =
    frequency
      [
        (1, map (fun e -> 2. ** e) (float_range (-30.) (-20.)));
        (2, map (fun e -> 2. ** e) (float_range (-7.) 2.));
      ]
  in
  let+ seed = nat in
  {
    (example ~dt ~slices:[| count |] ~outer:true ~plan:Transposed n) with
    budget = Some budget;
    seed;
  }

(* nx_metal.mli: a sort computes every layout of its operand, each launch, its
   copy's included, within the time a launch allows, and every launch takes at
   least a launch's fixed cost. So a sort that copies its slices first gives
   nx.cpu's answer at or past its least budget, declines under a launch's fixed
   cost, and never raises. *)
let law_staged c =
  let m = Option.value c.budget ~default:1. in
  let least = with_bounds { c with budget = None } (fun () -> least_budget c) in
  let below = m *. least < Plan.dispatch in
  cover "below a launch's fixed cost" below;
  let got = sorts ~declinable:true c in
  cover "sorted" (Option.is_some got);
  cover "declined" (Option.is_none got);
  if below then equal ~msg:"sorted" bool false (Option.is_some got);
  if m >= 1. then equal ~msg:"sorted" bool true (Option.is_some got);
  Option.iter (fun (got, want, _) -> agree (got, want)) got

let staged = Gen.with_pp pp_case staged_gen

(* Runs and merges, forced: slices past the cap at the lengths where the runs
   and passes change, by width, and slices of one run at each run's edges, which
   every other law reaches only by the estimate. *)
let merge_gen =
  let open Gen in
  let bits b = List.filter (fun (D.Any d) -> b (D.bits d)) D.all in
  let* dt =
    frequency
      [
        (3, of_list ~pp:pp_any D.all);
        (1, constant (D.Any D.Complex128));
        (1, of_list ~pp:pp_any (bits (fun b -> b < 8)));
        (1, of_list ~pp:pp_any (bits (fun b -> b = 64)));
      ]
  in
  let cap = cap dt and r = run_length dt and most = one_run_most dt in
  let* one = frequency [ (2, constant false); (1, constant true) ] in
  let* n =
    if one then
      frequency
        [
          ( 2,
            of_list ~pp:Format.pp_print_int
              (List.filter (( >= ) most) [ 513; 1024; 1025; 2048; 2049; 4096 ])
          );
          (1, int_range 513 most);
        ]
    else
      frequency
        [
          ( 2,
            of_list ~pp:Format.pp_print_int
              [ cap + 1; 2 * cap; (2 * cap) + 1; 65537 ] );
          (2, int_range (cap + 1) (9 * r));
        ]
  in
  let* keep =
    if one then
      frequency [ (1, constant 1); (1, int_range 1 n); (2, constant n) ]
    else
      frequency
        [
          (1, constant ((cap / 4) + 1));
          ( 1,
            of_list ~pp:Format.pp_print_int
              (List.filter (fun k -> k > cap / 4) [ r; r + 1 ]) );
          (2, constant n);
          (1, int_range ((cap / 4) + 1) n);
        ]
  in
  let* slices =
    if n > 20000 then constant [||]
    else
      frequency
        [ (2, constant [||]); (1, map (fun k -> [| k |]) (int_range 2 3)) ]
  in
  let* outer = frequency [ (3, constant false); (1, constant true) ] in
  let* steps = frequency [ (4, constant 1); (1, int_range 2 3) ] in
  let* descending = bool in
  let* draw =
    frequency [ (2, constant Random); (1, constant Equal); (2, constant Few) ]
  in
  let* plan = of_list Nx_metal.Sort.[ Estimate; Strided; Transposed ] in
  let* fresh = frequency [ (3, constant false); (1, constant true) ] in
  let+ seed = nat in
  {
    dt;
    slices;
    n;
    outer;
    steps;
    keep;
    descending;
    draw;
    parts = 256;
    wide = 32;
    budget = None;
    fresh;
    plan;
    force = Merge;
    positions = 1;
    seed;
  }

let merge_cases = Gen.with_pp pp_case merge_gen

(* nx_metal.mli: runs and merges give nx.cpu's bits in [1 + M] launches; the
   second pass buffer lies in the positions where the sort keeps every element
   of slices of at most 4 bytes whose positions follow one another. *)
let law_merges c =
  let r = run_length c.dt and cap = cap c.dt in
  let runs = (c.n + r - 1) / r and m = merges c in
  let narrow = bits c.dt <= 32 and quarter = cap / 4 in
  cover "one run a slice" (c.n <= cap);
  cover "one run a slice, keeping one" (c.n <= cap && c.keep = 1);
  cover "one run a slice of a run's length"
    (c.n <= cap && c.n land (c.n - 1) = 0);
  cover "one run a slice of half a run and one"
    (c.n <= cap && (c.n - 1) land (c.n - 2) = 0);
  cover "one merge" (c.n > cap && m = 1);
  cover "three merges or more" (m >= 3);
  cover "a last run of one element" (c.n > cap && c.n mod r = 1);
  cover "runs of a run's length, a power of two"
    (c.n > cap && c.n mod r = 0 && runs land (runs - 1) = 0);
  cover "an odd number of runs, the last pair without B"
    (c.n > cap && runs >= 3 && runs land 1 = 1);
  cover "positions past 16 bits" (c.n > 65536);
  cover "keeps a quarter of a cap and one" (c.n > cap && c.keep = quarter + 1);
  cover "keeps a merge's outputs a group" (c.n > cap && c.keep = r);
  cover "keeps a merge's outputs a group and one" (c.n > cap && c.keep = r + 1);
  cover "descending, with ties" (c.descending && c.draw <> Random);
  cover "every key equal" (c.draw = Equal);
  cover "1-byte elements" (bits c.dt = 8);
  cover "sub-byte elements" (bits c.dt < 8);
  cover "8-byte elements" (bits c.dt = 64);
  cover "complex128" (c.dt = D.Any D.Complex128);
  cover "along the first axis, copied"
    (c.outer && c.plan = Transposed && strided c);
  cover "along the first axis, where it lies" (c.outer && c.plan = Strided);
  cover "buffers of its own" c.fresh;
  cover "the second buffer in the positions"
    (m >= 2 && narrow && c.keep = c.n && not c.outer);
  match sorts c with
  | None -> fail "runs and merges declined"
  | Some (got, want, launches) ->
      equal ~msg:"the forced path" path_t Merge (taken launches);
      agree (got, want);
      if not c.fresh then check_launches c Merge launches

(* Splits: slices whose kernels' launches split under a lowered budget, each
   launch a range of their groups, at 1 to 4 times the call's least budget,
   log-uniform, each path forced but the select's. Block: many slices. Select:
   slices of 2 or 3 chunks. Radix: 1 to 4 slices of 8 to 25 chunks and many
   parts, or many slices of one chunk. Runs and merges: many slices of 5 to 18
   runs. Once in three, buffers of the call's own. *)
let split_gen =
  let open Gen in
  let* dt =
    of_list ~pp:pp_any [ D.Any D.Float32; D.Any D.Int16; D.Any D.Uint8 ]
  in
  let* p = int_range 0 4 in
  let* n =
    match p with
    | 0 -> int_range 1000 4096
    | 1 -> int_range 16385 40000
    | 2 -> int_range 120000 400000
    | 3 -> int_range 4097 9000
    | _ -> int_range 16385 70000
  in
  let* count =
    match p with
    | 0 -> int_range 200 400
    | 2 -> frequency [ (1, constant 1); (1, int_range 2 4) ]
    | _ -> int_range 32 64
  in
  let* keep =
    match p with
    | 0 -> frequency [ (2, constant n); (1, int_range 1 n) ]
    | 1 -> int_range 1 1024
    | _ -> frequency [ (2, constant n); (1, int_range 1025 n) ]
  in
  let force =
    match p with
    | 0 -> Nx_metal.Sort.Block
    | 1 -> Estimate
    | 2 | 3 -> Radix
    | _ -> Merge
  in
  let* budget = map (fun e -> 2. ** e) (float_range 0. 2.) in
  let* parts = frequency [ (2, constant 256); (1, int_range 1 3) ] in
  let* wide = frequency [ (3, constant 32); (1, constant 12) ] in
  let* fresh = frequency [ (2, constant false); (1, constant true) ] in
  let* draw = frequency [ (3, constant Random); (1, constant Few) ] in
  let+ seed = nat in
  {
    dt;
    slices = [| count |];
    n;
    outer = false;
    steps = 1;
    keep;
    descending = false;
    draw;
    parts;
    wide;
    budget = Some budget;
    fresh;
    plan = Nx_metal.Sort.Estimate;
    force;
    positions = 1;
    seed;
  }

let splits = Gen.with_pp pp_case split_gen
let word (l : Plan.traced) i = Int64.to_int (Bytes.get_int64_le l.words (8 * i))

(* Whether a launch of [prefix]'s kernels starts or ends within a slice's units:
   a slice's ticket then counts its units across launches. *)
let across prefix launches =
  List.exists
    (fun (l : Plan.traced) ->
      String.starts_with ~prefix (K.name l.kernel)
      &&
      let units = word l K.sort_units in
      let first = word l K.sort_first and stop = word l K.sort_end in
      units > 1 && (first mod units <> 0 || stop mod units <> 0))
    launches

(* A sort under a budget at or past its least runs with the bits of nx.cpu's.
   [parted]: under lowered part bounds, the call runs in several parts with the
   same bits (plan.mli). *)
let law_splits ?(parted = false) c =
  let parts = ref 0 in
  match sorts ~parts c with
  | None -> assume false
  | Some (got, want, launches) ->
      let p = taken launches in
      check_path c p;
      cover "block" (p = Block);
      cover "select" (p = Select);
      cover "radix" (p = Radix);
      cover "runs and merges" (p = Merge);
      cover "buffers of its own" c.fresh;
      if parted then cover "a call of several parts" (!parts > 1);
      agree (got, want);
      let k = key_bytes c.dt in
      let split =
        match p with
        | Block -> kernel_count "sort_block" launches > 1
        | Select -> kernel_count "sort_round" launches > k + position_bytes c.n
        | Radix ->
            kernel_count "sort_scatter" launches > k
            || kernel_count "sort_hist" launches > 1
        | Merge ->
            kernel_count "sort_run" launches > 1
            || kernel_count "sort_merge" launches > merges c
      in
      cover "a split block" (p = Block && split);
      cover "a split select" (p = Select && split);
      cover "a split radix" (p = Radix && split);
      cover "a split radix of one slice" (p = Radix && split && c.slices.(0) = 1);
      cover "a split merge" (p = Merge && split);
      cover "sort_run's units of a slice across launches"
        (across "sort_run" launches);
      cover "sort_merge's units of a slice across launches"
        (across "sort_merge" launches);
      cover "sort_hist's units of a slice across launches"
        (across "sort_hist" launches);
      cover "sort_count's units of a slice across launches"
        (across "sort_count" launches);
      cover "sort_round's units of a slice across launches"
        (across "sort_round" launches)

(* Radix sorts of 2 to 4 slices, the first of which shares every key byte but
   the lowest and the last of which shares none, so that their passes differ,
   keeping all; at 32-bit keys the positions destination holds a pass's
   buffer. *)
let masks_gen =
  let open Gen in
  let* dt =
    of_list ~pp:pp_any
      [
        D.Any D.Int32;
        D.Any D.Uint32;
        D.Any D.Float32;
        D.Any D.Int16;
        D.Any D.Int64;
        D.Any D.Complex64;
      ]
  in
  let* count = int_range 2 4 in
  let* n = int_range (cap dt + 1) 20000 in
  let* parts = frequency [ (2, constant 256); (1, int_range 1 3) ] in
  let* wide = frequency [ (3, constant 32); (1, constant 12) ] in
  let* descending = bool in
  let+ seed = nat in
  {
    dt;
    slices = [| count |];
    n;
    outer = false;
    steps = 1;
    keep = n;
    descending;
    draw = Mixed;
    parts;
    wide;
    budget = None;
    fresh = false;
    plan = Nx_metal.Sort.Estimate;
    force = Radix;
    positions = 1;
    seed;
  }

let masks = Gen.with_pp pp_case masks_gen

let law_masks c =
  let (D.Any dt) = c.dt in
  cover "slices of different passes, 2-byte keys" (D.bits dt = 16);
  cover "slices of different passes, 4-byte keys" (D.bits dt = 32);
  cover "slices of different passes, 8-byte keys" (D.bits dt = 64);
  cover "4-byte keys with 32-bit positions"
    (D.bits dt = 32 && c.n < 1 lsl c.wide);
  match sorts c with
  | None -> fail "a radix sort declined"
  | Some (got, want, _) -> agree (got, want)

(* nx_metal.mli: more than 8 kept axes, which a launch's words don't hold, give
   the same bits. *)
let test_deep () =
  ignore (backend ());
  List.iter
    (fun n ->
      let c =
        {
          dt = D.Any D.Int16;
          slices = Array.make 9 2;
          n;
          outer = false;
          steps = 3;
          keep = n;
          descending = true;
          draw = Few;
          parts = 256;
          wide = 32;
          budget = None;
          fresh = false;
          plan = Nx_metal.Sort.Estimate;
          force = Estimate;
          positions = 1;
          seed = n;
        }
      in
      match sorts c with
      | None -> fail "a sort of 16-bit elements declined"
      | Some (got, want, _) -> agree (got, want))
    [ 7; 300 ]

let test_bounds () =
  raises (Invalid_argument "Nx_metal.bound_sorts: parts") (fun () ->
      Nx_metal.bound_sorts ~parts:0 ~wide:32);
  raises (Invalid_argument "Nx_metal.bound_sorts: parts") (fun () ->
      Nx_metal.bound_sorts ~parts:257 ~wide:32);
  raises (Invalid_argument "Nx_metal.bound_sorts: wide") (fun () ->
      Nx_metal.bound_sorts ~parts:256 ~wide:0);
  raises (Invalid_argument "Nx_metal.bound_sorts: wide") (fun () ->
      Nx_metal.bound_sorts ~parts:256 ~wide:33);
  raises (Invalid_argument "Nx_metal.Sort.bound_positions") (fun () ->
      Nx_metal.Sort.bound_positions 0);
  raises (Invalid_argument "Nx_metal.Sort.bound_positions") (fun () ->
      Nx_metal.Sort.bound_positions 9)

(* Sub-byte values at any bit of their words *)

(* Where x lies: in a buffer of its own, or in the bytes of the values'
   allocation just before or just after the values'. *)
type beside = Apart | Before | After

type mid = {
  c : case;
  first : int;  (** The values' first byte in their word. *)
  lead : int;  (** The values' elements before their first. *)
  tail : int;  (** The values' bytes past the byte of their last. *)
  x_at : beside;
}

let pp_mid ppf m =
  Format.fprintf ppf "%a; values from byte %d, %d elements in, %d bytes over%s"
    pp_case m.c m.first m.lead m.tail
    (match m.x_at with
    | Apart -> ""
    | Before -> ", x before them"
    | After -> ", x after them")

(* Sub-byte sorts by each path into values that start and end anywhere in their
   32-bit words, with x apart or in the bytes beside the values. *)
let mid_gen =
  let open Gen in
  let* dt =
    of_list ~pp:pp_any (List.filter (fun (D.Any d) -> D.bits d < 8) D.all)
  in
  let cap = cap dt in
  let* p = int_range 0 2 in
  let* n =
    match p with
    | 0 -> frequency [ (1, constant 1); (3, int_range 2 cap) ]
    | _ -> int_range (cap + 1) (2 * cap)
  in
  let* keep =
    match p with
    | 0 -> int_range 1 n
    | 1 -> int_range 1 (cap / 4)
    | _ -> int_range ((cap / 4) + 1) n
  in
  let (D.Any d) = dt in
  let* slices = array ~size:(int_range 0 2) (int_range 1 3) in
  let* descending = bool in
  let* draw =
    frequency [ (2, constant Random); (1, constant Equal); (2, constant Few) ]
  in
  let* first = int_range 0 3 in
  let* lead = int_range 0 ((32 / D.bits d) - 1) in
  let* tail = int_range 0 3 in
  let* x_at =
    frequency [ (1, constant Apart); (1, constant Before); (1, constant After) ]
  in
  let* force =
    match p with
    | 0 when n > 512 -> of_list [ by_estimate; Nx_metal.Sort.Block; Merge ]
    | 0 | 1 -> constant by_estimate
    | _ -> of_list [ Nx_metal.Sort.Radix; Merge ]
  in
  let+ seed = nat in
  let c =
    {
      dt;
      slices;
      n;
      outer = false;
      steps = 1;
      keep;
      descending;
      draw;
      parts = 256;
      wide = 32;
      budget = None;
      fresh = false;
      plan = Nx_metal.Sort.Estimate;
      force;
      positions = 1;
      seed;
    }
  in
  { c; first; lead; tail; x_at }

let mids = Gen.with_pp pp_mid mid_gen

(* nx_metal.mli: a sort into values of any offset gives nx.cpu's values and
   positions and leaves every other bit of their allocation, x beside them in a
   word they share included: x shares no byte with them. *)
let law_mid m =
  let c = m.c in
  let (D.Any dt) = c.dt in
  let bits = D.bits dt in
  let st = Random.State.make [| c.seed |] in
  let y = shape c in
  y.(axis c) <- c.keep;
  let kept = Array.fold_left ( * ) 1 y in
  let y = Iarray.of_array y in
  let vbytes = ((((m.lead + kept) * bits) + 7) / 8) + m.tail in
  let fresh = drawn st dt c.draw (x_layout c) in
  let _, hi = L.span (x_layout c) in
  let xbytes = ((hi * bits) + 7) / 8 in
  (* The values' first byte, after x's bytes where x lies before them. *)
  let vfirst =
    match m.x_at with
    | Before -> ((xbytes + 3) / 4 * 4) + m.first
    | Apart | After -> m.first
  in
  let size = vfirst + vbytes + if m.x_at = After then xbytes else 0 in
  let all = Rig.Buffer.create (S.device ()) (size + 4) in
  Rig.Buffer.fill all '\xA5';
  let beside first =
    let b = Bytes.create xbytes in
    Rig.Buffer.blit_to_bytes (A.buffer fresh) 0 b 0 xbytes;
    let view = Rig.Buffer.view all ~first ~length:xbytes in
    Rig.Buffer.blit_from_string (Bytes.unsafe_to_string b) 0 view 0 xbytes;
    A.v dt (x_layout c) view
  in
  let x, shares =
    match m.x_at with
    | Apart -> (fresh, false)
    | Before -> (beside (vfirst - xbytes), vfirst mod 4 <> 0)
    | After -> (beside (vfirst + vbytes), (vfirst + vbytes) mod 4 <> 0)
  in
  let read () =
    let b = Bytes.create (size + 4) in
    Rig.Buffer.blit_to_bytes all 0 b 0 (size + 4);
    b
  in
  let before = read () in
  let lv = L.v ~offset:m.lead ~strides:(L.strides (L.contiguous y)) y in
  let values = A.v dt lv (Rig.Buffer.view all ~first:vfirst ~length:vbytes) in
  let positions = A.create (S.device ()) D.Int64 y in
  let got, launches =
    Plan.traced (fun () ->
        with_bounds c (fun () ->
            Nx_metal.sort ~axis:(axis c) ~descending:c.descending ~values
              ~positions x))
  in
  equal ~msg:"nx.metal's answer" answer A.Done got;
  let p = taken launches in
  check_path c p;
  cover "a block sort" (p = Block);
  cover "a select" (p = Select);
  cover "a radix sort" (p = Radix);
  cover "runs and merges" (p = Merge);
  let lo = (8 * vfirst) + (m.lead * bits) in
  let hi = lo + (kept * bits) in
  cover "values from a word's middle" (lo mod 32 <> 0);
  cover "values to a word's middle" (hi mod 32 <> 0);
  cover "values from a byte's middle" (m.lead * bits mod 8 <> 0);
  cover "x in the values' first word" (shares && m.x_at = Before);
  cover "x in the values' last word" (shares && m.x_at = After);
  cover "x beside the values, in no word of theirs"
    (m.x_at <> Apart && not shares);
  cover "x in a word of the values, a block sort" (shares && p = Block);
  cover "x in a word of the values, a select" (shares && p = Select);
  cover "x in a word of the values, a radix sort" (shares && p = Radix);
  cover "x in a word of the values, runs and merges" (shares && p = Merge);
  let xh = Support.host x in
  let module C = (val Support.cpu.kernels) in
  let wv = A.create Rig.host dt y and wp = A.create Rig.host D.Int64 y in
  equal ~msg:"nx.cpu's answer" answer A.Done
    (C.sort ~axis:(axis c) ~descending:c.descending ~values:wv ~positions:wp xh);
  agree ((A.Any values, A.Any positions), (A.Any wv, A.Any wp));
  (* Every bit of the allocation but the values' own. *)
  let others b =
    Array.init
      (8 * Bytes.length b)
      (fun i ->
        if i >= lo && i < hi then 0
        else (Char.code (Bytes.get b (i / 8)) lsr (i mod 8)) land 1)
  in
  equal ~msg:"bits outside the values" (array int) (others before)
    (others (read ()))

(* nx_metal.mli: a sort into values that are x itself is declined in a
   block, as one run and by radix, at every width; past a block's length
   it sorts by runs and merges, as nx.cpu sorts a copy of x. *)
(* Shared bytes

   Values or positions over x's buffer: the values x itself, or the
   positions where x is int64; the values apart from x after its last
   element, or over some of x's elements; or the positions over some of
   x's elements. A sort shares a byte with x where the bytes their
   elements reach do (nx_metal.mli), and then sorts a copy of x unless
   it selects or merges runs; a destination that shares a byte with x
   and is not x is refused (Nx_array.door). *)

type place =
  | Same  (** The values are x. *)
  | Positions  (** The positions are x, of int64. *)
  | Apart of int  (** The values from [g] elements after x's last. *)
  | Beside of int
      (** The values from [g] elements after x's last, unrounded: a sub-byte x's
          last byte then holds their first elements. *)
  | Shifted of int  (** The values from [d] elements past x's first. *)
  | Over of int  (** x from [s] elements past the positions' first byte. *)

type overlap = {
  o_dt : D.any;
  count : int;
  o_n : int;
  o_keep : int;
  o_descending : bool;
  o_draw : draw;
  o_force : Nx_metal.Sort.path;
  place : place;
  o_seed : int;
}

let pp_place ppf = function
  | Same -> Format.pp_print_string ppf "the values x"
  | Positions -> Format.pp_print_string ppf "the positions x"
  | Apart g -> Format.fprintf ppf "the values %d elements after x" g
  | Beside g -> Format.fprintf ppf "the values %d elements after x, unrounded" g
  | Shifted d -> Format.fprintf ppf "the values %d elements past x's first" d
  | Over s -> Format.fprintf ppf "x %d elements past the positions' first" s

let pp_overlap ppf o =
  Format.fprintf ppf "%d slices of %d %a keeping %d%s, %a, by %s, %a, seed %d"
    o.count o.o_n pp_any o.o_dt o.o_keep
    (if o.o_descending then " descending" else "")
    pp_draw o.o_draw
    (match o.o_force with
    | Estimate -> "the estimate"
    | Block -> "a block"
    | Radix -> "radix"
    | Merge -> "runs and merges")
    pp_place o.place o.o_seed

(* [o] as a sort case, for the paths' helpers. *)
let as_case o =
  example ~dt:o.o_dt
    ~slices:(if o.count = 1 then [||] else [| o.count |])
    ~keep:o.o_keep ~force:o.o_force o.o_n

let overlap_gen =
  let open Gen in
  let bits b = List.filter (fun (D.Any d) -> b (D.bits d)) D.all in
  let* o_dt =
    frequency
      [
        (3, of_list ~pp:pp_any D.all);
        (1, constant (D.Any D.Complex128));
        (1, constant (D.Any D.Int64));
        (1, of_list ~pp:pp_any (bits (fun b -> b < 8)));
      ]
  in
  let cap = cap o_dt in
  let* p = int_range 0 2 in
  let* o_n =
    match p with
    | 0 ->
        frequency
          [
            (1, int_range 1 512);
            (2, int_range 513 (one_run_most o_dt));
            (1, int_range 513 cap);
          ]
    | _ -> int_range (cap + 1) (3 * cap)
  in
  let* o_keep =
    match p with
    | 1 -> int_range 1 (cap / 4)
    | 2 -> frequency [ (3, constant o_n); (1, int_range ((cap / 4) + 1) o_n) ]
    | _ -> frequency [ (3, constant o_n); (1, int_range 1 o_n) ]
  in
  let* count = int_range 1 3 in
  let x = count * o_n and v = count * o_keep in
  let* place =
    frequency
      [
        ((if o_keep = o_n then 2 else 0), constant Same);
        ( (if o_keep = o_n && o_dt = D.Any D.Int64 then 4 else 0),
          constant Positions );
        (1, map (fun g -> Apart g) (int_range 0 3));
        ( (let (D.Any dt) = o_dt in
           if D.bits dt < 8 then 1 else 0),
          map (fun g -> Beside g) (int_range 0 3) );
        (3, map (fun d -> Shifted d) (int_range (1 - v) (x - 1)));
        ( 1,
          let (D.Any dt) = o_dt in
          map
            (fun s -> Over s)
            (int_range 0 (Int.max 0 ((64 * v / D.bits dt) - 1))) );
      ]
  in
  let* o_force =
    let c = example ~dt:o_dt ~keep:o_keep o_n in
    frequency
      ((2, constant by_estimate)
      :: List.map
           (fun w ->
             ( 1,
               constant
                 (match w with
                 | Block -> Nx_metal.Sort.Block
                 | Radix -> Radix
                 | Merge -> Merge
                 | Select -> Estimate) ))
           (ways c))
  in
  let* o_descending = bool in
  let* o_draw =
    frequency [ (2, constant Random); (1, constant Equal); (2, constant Few) ]
  in
  let+ o_seed = nat in
  { o_dt; count; o_n; o_keep; o_descending; o_draw; o_force; place; o_seed }

let overlaps = Gen.with_pp pp_overlap overlap_gen

(* The bytes [l]'s [bits]-bit elements reach. *)
let reach l bits =
  let lo, hi = L.span l in
  (lo * bits / 8, ((hi * bits) + 7) / 8)

let meet (a, b) (c, d) = a < b && c < d && a < d && c < b

let int64 (type v s) (dt : (v, s) D.t) (x : (v, s) A.t) :
    (int64, D.int64_elt) A.t option =
  match dt with D.Int64 -> Some x | _ -> None

let law_overlaps o =
  let (D.Any dt) = o.o_dt in
  let bits = D.bits dt in
  let d = S.device () in
  let st = Random.State.make [| o.o_seed |] in
  let shape k = if o.count = 1 then [| k |] else [| o.count; k |] in
  let at offset k =
    let s = Iarray.of_array (shape k) in
    L.v ~offset ~strides:(L.strides (L.contiguous s)) s
  in
  let x_n = o.count * o.o_n and v_n = o.count * o.o_keep in
  let bytes elements = ((elements * bits) + 7) / 8 in
  (* A sub-byte array's first element starts a byte. *)
  let byte = if bits < 8 then 8 / bits else 1 in
  let up e = (e + byte - 1) / byte * byte in
  let down e = if e >= 0 then e / byte * byte else -up (-e) in
  let ox, ov, op, size =
    match o.place with
    | Same | Positions -> (0, 0, 0, bytes x_n)
    | Apart g ->
        let ov = up (x_n + g) in
        (0, ov, 0, bytes (ov + v_n))
    | Beside g -> (0, x_n + g, 0, bytes (x_n + g + v_n))
    | Shifted s ->
        let s = down s in
        let ox = Int.max 0 (-s) in
        (ox, ox + s, 0, bytes (Int.max (ox + x_n) (ox + s + v_n)))
    | Over s ->
        let s = down s in
        (s, 0, 0, Int.max (8 * v_n) (bytes (s + x_n)))
  in
  let base = A.create d D.Uint8 (Iarray.of_array [| size |]) in
  let b = A.buffer base in
  Rig.Buffer.blit_from_string
    (draw_bytes st o.o_draw ~eb:(Int.max 1 (bits / 8)) ~sub:(bits < 8) size)
    0 b 0 size;
  let x = A.v dt (at ox o.o_n) b in
  let y = Iarray.of_array (shape o.o_keep) in
  let values =
    match o.place with
    | Same -> x
    | Apart _ | Beside _ | Shifted _ -> A.v dt (at ov o.o_keep) b
    | Positions | Over _ -> A.create d dt y
  in
  let positions =
    match (o.place, int64 dt x) with
    | Positions, Some x -> x
    | Over _, _ -> A.v D.Int64 (at op o.o_keep) b
    | _ -> A.create d D.Int64 y
  in
  let shared =
    match o.place with
    | Same | Positions -> true
    | Apart _ | Beside _ | Shifted _ ->
        meet (reach (A.layout x) bits) (reach (A.layout values) bits)
    | Over _ -> meet (reach (A.layout x) bits) (reach (A.layout positions) 64)
  in
  (* Over one buffer, of one width and layout, as the door sees it: x of float64
     is identical to positions at its bytes. *)
  let identical =
    match o.place with
    | Same | Positions -> true
    | Apart _ | Beside _ | Shifted _ -> L.equal (A.layout x) (A.layout values)
    | Over _ -> bits = 64 && L.equal (A.layout x) (A.layout positions)
  in
  let xh = Support.host x in
  let axis = if o.count = 1 then 0 else 1 in
  let descending = o.o_descending in
  let got, launches =
    Plan.traced (fun () ->
        Fun.protect
          ~finally:(fun () -> Nx_metal.Sort.bound_path Estimate)
          (fun () ->
            Nx_metal.Sort.bound_path o.o_force;
            Nx_metal.sort ~axis ~descending ~values ~positions x))
  in
  let want = if shared && not identical then A.Overlapping else A.Done in
  equal ~msg:"nx.metal's answer" answer want got;
  let p = taken launches in
  let ran = want = A.Done in
  if ran then begin
    let module C = (val Support.cpu.kernels) in
    let wv = A.create Rig.host dt y and wp = A.create Rig.host D.Int64 y in
    equal ~msg:"nx.cpu's answer" answer A.Done
      (C.sort ~axis ~descending ~values:wv ~positions:wp xh);
    agree ((A.Any values, A.Any positions), (A.Any wv, A.Any wp));
    check_path (as_case o) p;
    (* A path whose launches that store read x: a block, one run or the
       radix. *)
    let reads = p = Block || p = Radix || (p = Merge && o.o_n <= cap o.o_dt) in
    equal ~msg:"x copied first" bool (shared && reads)
      (kernel_count "copy" launches > 0)
  end;
  let apart = match o.place with Apart _ -> true | _ -> false in
  let shifted = match o.place with Shifted _ -> true | _ -> false in
  let beside = match o.place with Beside _ -> true | _ -> false in
  let over = match o.place with Over _ -> true | _ -> false in
  let one_run = o.o_n <= cap o.o_dt in
  let kept = ran && shared in
  cover "the values x" (o.place = Same);
  cover "the positions x" (o.place = Positions);
  cover "the values apart from x" apart;
  cover "the values over some of x, refused" (shifted && shared);
  cover "the values in x's last byte, none of its elements, refused"
    (beside && shared);
  cover "the positions over some of x, refused" (over && shared);
  cover "x shared, in a block" (kept && p = Block);
  cover "x shared, as one run" (kept && p = Merge && one_run);
  cover "x shared, by radix" (kept && p = Radix);
  cover "x shared, by merges" (kept && p = Merge && not one_run);
  cover "x shared, sub-byte" (kept && bits < 8);
  cover "x shared, complex128" (kept && o.o_dt = D.Any D.Complex128)

(* Every cover of law_overlaps, so that each run reaches each of them. *)
let overlap_examples =
  let ov ?(dt = D.Any D.Float32) ?(count = 1) ?keep ?(force = by_estimate) place
      n =
    let o_keep = Option.value keep ~default:n in
    {
      o_dt = dt;
      count;
      o_n = n;
      o_keep;
      o_descending = false;
      o_draw = Few;
      o_force = force;
      place;
      o_seed = n;
    }
  in
  [
    ov ~force:Block Same 1000;
    ov ~count:2 ~force:Merge Same 2000;
    ov ~force:Radix Same 5000;
    ov ~count:2 ~force:Merge Same 5000;
    ov ~keep:100 (Shifted 50) 5000;
    ov ~keep:5000 ~force:Radix (Shifted 50) 6000;
    ov (Apart 0) 100;
    ov ~dt:(D.Any D.Int4) (Beside 0) 101;
    ov ~count:3 (Over 10) 100;
    ov ~dt:(D.Any D.Int4) ~count:2 Same 3000;
    ov ~dt:(D.Any D.Complex128) Same 1000;
    ov ~dt:(D.Any D.Int64) ~count:2 Positions 3000;
  ]

(* Plans of any length

   nx_metal.mli's launches and workspace of each path, planned from the
   operands' facts with no buffer, at shapes up to 2^31 elements, a core holding
   one group of each kernel, the fewest. A line gives the path and its launches,
   their estimate together, the longest launch's and the workspace. The
   estimates are baselines: a change to a weight or a cost shows in their
   diff. *)

let mib = 1024 * 1024

(* nx_metal.mli's workspace bytes of a sort of [count] slices of [n] keeping
   [keep], its pieces rounded up to 256 bytes: [parts] parts a slice, and the
   copy where x is copied. *)
let stated (D.Any dt) ~n ~count ~keep ~parts ~copied ~merged =
  let e = Int.max 1 (D.bits dt / 8) and k = key_bytes (D.Any dt) in
  let big = n >= 1 lsl 32 in
  let c = cap (D.Any dt) in
  let piece b = (b + 255) / 256 * 256 in
  let copy = if copied then piece (count * n * e) else 0 in
  if merged then
    (* About [count * n * (e + 4)] a buffer: each slice's positions from a
       multiple of 4 bytes, its run from a multiple of 8. *)
    let r = if n <= c then n else run_length (D.Any dt) in
    let runs = (n + r - 1) / r in
    let buffer = piece (count * ((n * (e + 4)) + 10)) in
    copy + (if runs >= 2 then buffer else 0) + if runs >= 3 then buffer else 0
  else if n <= c then copy
  else if keep <= c / 4 then
    copy
    + piece (count * if big then 2112 else 1088)
    + piece (count * c * (e + 8))
  else
    let buffer = piece (count * n * (e + if big then 8 else 4)) in
    copy
    + piece (count * k * 256 * if big then 16 else 8)
    + piece (count * 4)
    + piece (count * parts * 256 * if big then 8 else 4)
    + (if k >= 2 then buffer else 0)
    + if k >= 3 then buffer else 0

(* The kernels of [p]'s launches after its tickets' zeroing, but a sort kernel's
   launches past the first of a split, which start past its first unit. *)
let runs (p : Plan.t) =
  Array.to_list (Plan.unroll p.runs)
  |> List.filteri (fun i _ -> i >= p.zeroing)
  |> List.filter_map (fun (l : Plan.launch) ->
      let name = K.name l.kernel in
      let past () = Bytes.get_int64_le l.words (8 * K.sort_first) > 0L in
      if String.starts_with ~prefix:"sort_" name && past () then None
      else Some name)

(* The parts a slice of [p]'s radix passes takes, as its scatters' words give
   them, 1 where it scatters none. *)
let slice_parts (p : Plan.t) =
  match
    Array.find_opt
      (fun (l : Plan.launch) ->
        String.starts_with ~prefix:"sort_scatter" (K.name l.kernel))
      (Plan.unroll p.runs)
  with
  | None -> 1
  | Some l -> Int64.to_int (Bytes.get_int64_le l.words (8 * K.sort_units))

(* The workspace bytes of [p]: the device's, or a buffer of its own. *)
let workspace (p : Plan.t) =
  let own = ref 0 in
  Array.iteri
    (fun i -> function
      | Plan.Fresh b when i <> p.tickets_slot -> own := !own + b | _ -> ())
    p.slots;
  p.workspace + !own

let launch_seconds (l : Plan.launch) =
  Plan.seconds ~gpu:S.declared ~threads:(K.threads l.kernel) ~groups:l.groups
    ~resident:l.resident l.cost

(* The plan of a sort of [shape] along [axis] keeping [keep] of each slice, of
   C-contiguous operands, by path [force]: planning touches no device, so it
   runs without one. *)
let plan_of ?(force = by_estimate) ~axis ~keep dt shape =
  let operand buffer dt shape =
    {
      Nx_metal.Operands.dtype = dt;
      layout = L.contiguous (Iarray.of_array shape);
      buffer;
      skew = 0;
      residue = 0;
      pad = None;
    }
  in
  let y = Array.copy shape in
  y.(axis) <- keep;
  Fun.protect
    ~finally:(fun () -> Nx_metal.Sort.bound_path Estimate)
    (fun () ->
      Nx_metal.Sort.bound_path force;
      Nx_metal.Sort.of_facts ~gpu:S.declared ~axis ~descending:false
        ~shares:false ~values:(operand 0 dt y)
        ~positions:(operand 1 (D.Any D.Int64) y)
        (operand 2 dt shape))

let test_long_plans () =
  let one ?(axis = -1) ?keep ?(force = by_estimate) (D.Any d as dt) shape =
    let r = Array.length shape in
    let axis = if axis < 0 then r - 1 else axis in
    let n = shape.(axis) in
    let keep = Option.value keep ~default:n in
    let count = Array.fold_left ( * ) 1 shape / n in
    let what =
      Printf.sprintf "%s %s%s%s%s" (D.name d)
        (String.concat "x" (Array.to_list (Array.map string_of_int shape)))
        (if axis <> r - 1 then Printf.sprintf " axis %d" axis else "")
        (if keep < n then Printf.sprintf " keep %d" keep else "")
        (match force with
        | Nx_metal.Sort.Estimate -> ""
        | Block -> " forced in a block"
        | Radix -> " forced by radix"
        | Merge -> " forced by merges")
    in
    match plan_of ~force ~axis ~keep dt shape with
    | exception Invalid_argument m -> what ^ ": " ^ m
    | Error A.Declined -> what ^ ": declined"
    | Ok None -> what ^ ": no plan"
    | Error a -> failf "%s: %a" what Nx_array_support.pp_answer a
    | Ok (Some p) ->
        let seconds = Array.map launch_seconds (Plan.unroll p.runs) in
        let longest = Array.fold_left Float.max 0. seconds in
        let total = Array.fold_left ( +. ) 0. seconds in
        at_most
          ~msg:(what ^ ", longest launch")
          float_exact ~than:Plan.budget longest;
        Array.iteri
          (fun i (q : Plan.part) ->
            at_most
              ~msg:(Printf.sprintf "%s, part %d" what i)
              float_exact ~than:Plan.part_budget
              (Array.fold_left
                 (fun t l -> t +. launch_seconds l)
                 0. (Plan.unroll q.runs)))
          p.parts;
        let ks = runs p in
        let copy = String.starts_with ~prefix:"copy" in
        let copied = List.exists copy ks in
        let ks = List.filter (fun k -> not (copy k)) ks in
        let k = key_bytes dt and c = cap dt in
        let merged = List.exists (String.starts_with ~prefix:"sort_run") ks in
        let path =
          if merged then
            let r = if n <= c then n else run_length dt in
            let rec m j = if 1 lsl j >= (n + r - 1) / r then j else m (j + 1) in
            List.init (1 + m 0) (fun _ -> "merge")
          else if n <= c then [ "block" ]
          else if keep <= c / 4 then
            let pb = position_bytes n in
            List.init (k + pb + 3) (fun _ -> "select")
          else
            let counts =
              List.length
                (List.filter (String.starts_with ~prefix:"sort_count") ks)
            in
            List.init (2 + k + counts) (fun _ -> "radix")
        in
        equal
          ~msg:(what ^ ", launches by nx_metal.mli")
          int (List.length path) (List.length ks);
        at_most ~msg:(what ^ ", workspace") int
          ~than:
            (stated dt ~n ~count ~keep ~parts:(slice_parts p) ~copied ~merged)
          (workspace p);
        let parts =
          match Array.length p.parts with
          | 1 -> ""
          | n -> Printf.sprintf " in %d parts" n
        in
        Printf.sprintf "%s: %s%s %d%s, %.3f s, max %.2f ms, %d MiB" what
          (if copied then "copy, " else "")
          (if merged then "merges" else List.hd path)
          (Array.length (Plan.unroll p.runs))
          parts total (1e3 *. longest)
          ((workspace p + mib - 1) / mib)
  in
  let f32 = D.Any D.Float32 in
  let lines =
    [
      one f32 [| 4096; 4096 |];
      one f32 [| 1 lsl 19; 4096 |];
      one (D.Any D.Complex128) [| 8192; 2048 |];
      one (D.Any D.Int4) [| 4096; 4096 |];
      one f32 ~keep:1024 [| 1 lsl 24 |];
      one f32 ~keep:8 [| 64; 1 lsl 18 |];
      one f32 ~keep:1024 [| 1 lsl 31 |];
      one f32 [| 1 lsl 24 |];
      one f32 ~keep:(1 lsl 23) [| 1 lsl 24 |];
      one f32 [| 1024; 16384 |];
      one f32 [| 1 lsl 15; 1 lsl 16 |];
      one f32 [| 1 lsl 28 |];
      one f32 [| 1 lsl 31 |];
      one f32 [| (1 lsl 31) + 1 |];
      one (D.Any D.Uint8) [| 1 lsl 33 |];
      one ~force:Merge f32 [| 1 lsl 31 |];
      one ~force:Merge f32 [| (1 lsl 31) + 1 |];
      one ~force:Radix f32 [| 64; 16384 |];
      one ~force:Radix f32 [| 1 lsl 20 |];
      one ~force:Block f32 [| 1024; 1024 |];
      one (D.Any D.Int64) [| 1 lsl 24 |];
      one (D.Any D.Int64) [| 64; 16384 |];
      one (D.Any D.Int64) [| 1 lsl 20 |];
      one f32 [| 64; 16384 |];
      one f32 [| 16; 65536 |];
      one f32 [| 1024; 1024 |];
      one f32 [| 1 lsl 20 |];
      one (D.Any D.Float16) [| 1 lsl 20 |];
      one (D.Any D.Uint8) [| 1 lsl 20 |];
      one (D.Any D.Complex128) [| 64; 16384 |];
      one (D.Any D.Complex128) [| 1024; 1024 |];
      one (D.Any D.Int64) [| 1024; 2048 |];
      one (D.Any D.Complex128) [| 1 lsl 23 |];
      one (D.Any D.Uint8) [| 1 lsl 24 |];
      one (D.Any D.Int4) [| 1 lsl 24 |];
      one f32 ~axis:0 [| 4096; 4096 |];
      one f32 ~axis:0 [| 16384; 1024 |];
      one ~force:Radix f32 ~axis:0 [| 16384; 1024 |];
      one f32 ~axis:0 [| 4096; 256 |];
      one f32 ~axis:0 [| 1 lsl 20; 4 |];
      one f32 ~axis:0 [| 1 lsl 16; 1 lsl 15 |];
    ]
  in
  expect (String.concat "\n" lines)
  @@ __POS_OF__
       {|
    float32 4096x4096: merges 1, 0.026 s, max 25.91 ms, 0 MiB
    float32 524288x4096: merges 67, 3.312 s, max 49.96 ms, 0 MiB
    complex128 8192x2048: block 14, 0.672 s, max 49.93 ms, 0 MiB
    int4 4096x4096: merges 1, 0.024 s, max 23.54 ms, 0 MiB
    float32 16777216 keep 1024: select 10, 0.079 s, max 9.95 ms, 1 MiB
    float32 64x262144 keep 8: select 10, 0.085 s, max 9.96 ms, 4 MiB
    float32 2147483648 keep 1024: select 233 in 2 parts, 11.234 s, max 49.99 ms, 1 MiB
    float32 16777216: merges 13, 0.255 s, max 24.54 ms, 128 MiB
    float32 16777216 keep 8388608: merges 13, 0.244 s, max 24.54 ms, 256 MiB
    float32 1024x16384: merges 3, 0.060 s, max 24.54 ms, 128 MiB
    float32 32768x65536: merges 248 in 2 parts, 12.281 s, max 49.99 ms, 16384 MiB
    float32 268435456: merges 118, 5.507 s, max 50.00 ms, 2048 MiB
    float32 2147483648: merges 1074 in 6 parts, 53.132 s, max 50.00 ms, 16384 MiB
    float32 2147483649: radix 1294 in 6 parts, 55.088 s, max 49.99 ms, 16387 MiB
    uint8 8589934592: radix 2577 in 13 parts, 71.790 s, max 49.97 ms, 33 MiB
    float32 2147483648 forced by merges: merges 1074 in 6 parts, 53.132 s, max 50.00 ms, 16384 MiB
    float32 2147483649 forced by merges: Nx_metal.Sort.bound_path
    float32 64x16384 forced by radix: radix 10, 0.028 s, max 6.08 ms, 9 MiB
    float32 1048576 forced by radix: radix 10, 0.032 s, max 6.08 ms, 9 MiB
    float32 1024x1024 forced in a block: block 1, 0.009 s, max 9.15 ms, 0 MiB
    int64 16777216: merges 29, 0.893 s, max 50.00 ms, 384 MiB
    int64 64x16384: merges 5, 0.016 s, max 3.59 ms, 24 MiB
    int64 1048576: merges 11, 0.039 s, max 4.19 ms, 24 MiB
    float32 64x16384: merges 3, 0.004 s, max 1.55 ms, 8 MiB
    float32 16x65536: merges 5, 0.006 s, max 1.55 ms, 8 MiB
    float32 1024x1024: merges 1, 0.003 s, max 2.90 ms, 0 MiB
    float32 1048576: merges 9, 0.011 s, max 1.55 ms, 8 MiB
    float16 1048576: merges 9, 0.010 s, max 1.47 ms, 6 MiB
    uint8 1048576: radix 4, 0.008 s, max 5.95 ms, 1 MiB
    complex128 64x16384: merges 5, 0.020 s, max 5.60 ms, 40 MiB
    complex128 1024x1024: merges 1, 0.006 s, max 5.69 ms, 0 MiB
    int64 1024x2048: merges 1, 0.003 s, max 2.72 ms, 0 MiB
    complex128 8388608: merges 14, 0.474 s, max 44.58 ms, 320 MiB
    uint8 16777216: radix 5, 0.107 s, max 48.72 ms, 1 MiB
    int4 16777216: radix 5, 0.107 s, max 48.63 ms, 1 MiB
    float32 4096x4096 axis 0: block 6, 0.292 s, max 49.77 ms, 0 MiB
    float32 16384x1024 axis 0: copy, merges 7, 0.277 s, max 49.76 ms, 320 MiB
    float32 16384x1024 axis 0 forced by radix: radix 26, 1.113 s, max 49.61 ms, 265 MiB
    float32 4096x256 axis 0: block 1, 0.018 s, max 18.43 ms, 0 MiB
    float32 1048576x4 axis 0: merges 9, 0.051 s, max 12.44 ms, 64 MiB
    float32 65536x32768 axis 0: copy, merges 805 in 7 parts, 40.048 s, max 50.00 ms, 40960 MiB
    |}

(* The path a sort's estimates choose where two paths' times come near each
   other, and at the sizes beside each: a change of weights that changes a
   choice shows here. *)
let test_choice_plans () =
  let path ?axis (D.Any d as dt) shape =
    let last = Array.length shape - 1 in
    let axis = Option.value axis ~default:last in
    let what =
      Printf.sprintf "%s %s%s" (D.name d)
        (String.concat "x" (Array.to_list (Array.map string_of_int shape)))
        (if axis = last then "" else Printf.sprintf " axis %d" axis)
    in
    match plan_of ~axis ~keep:shape.(axis) dt shape with
    | Ok (Some p) ->
        let ks = runs p in
        let has prefix = List.exists (String.starts_with ~prefix) ks in
        let way =
          if has "sort_run" then "merges"
          else if has "sort_scatter" then "radix"
          else if has "sort_round" then "select"
          else "block"
        in
        Printf.sprintf "%s: %s%s" what (if has "copy" then "copy, " else "") way
    | Ok None -> what ^ ": no plan"
    | Error a -> failf "%s: %a" what Nx_array_support.pp_answer a
  in
  let f32 = D.Any D.Float32 and f16 = D.Any D.Float16 in
  let u8 = D.Any D.Uint8 and i64 = D.Any D.Int64 in
  let lines =
    List.map
      (fun (dt, shape) -> path dt shape)
      [
        (f32, [| 1 lsl 19 |]);
        (f32, [| 1 lsl 20 |]);
        (f32, [| 1 lsl 21 |]);
        (f16, [| 1 lsl 19 |]);
        (f16, [| 1 lsl 20 |]);
        (f16, [| 1 lsl 21 |]);
        (u8, [| 1 lsl 19 |]);
        (u8, [| 1 lsl 20 |]);
        (u8, [| 1 lsl 21 |]);
        (i64, [| 32; 16384 |]);
        (i64, [| 64; 16384 |]);
        (i64, [| 128; 16384 |]);
        (i64, [| 64; 8192 |]);
        (i64, [| 64; 32768 |]);
        (f32, [| 512; 1024 |]);
        (f32, [| 1024; 1024 |]);
        (f32, [| 2048; 1024 |]);
        (f32, [| 1024; 512 |]);
        (f32, [| 1024; 2048 |]);
        (f32, [| 32768 |]);
        (f32, [| 65536 |]);
        (f32, [| 131072 |]);
        (f16, [| 8192 |]);
        (f16, [| 16384 |]);
        (f16, [| 32768 |]);
        (u8, [| 4096 |]);
        (u8, [| 4097 |]);
        (u8, [| 8192 |]);
        (u8, [| 131072 |]);
        (u8, [| 131073 |]);
        (u8, [| 262144 |]);
        (u8, [| 524288 |]);
        (i64, [| 32768 |]);
        (i64, [| 65536 |]);
        (i64, [| 131072 |]);
        (u8, [| 196608 |]);
        (D.Any D.Int4, [| 524288 |]);
      ]
    @ [
        path ~axis:0 u8 [| 8192; 512 |];
        path ~axis:0 u8 [| 131072; 128 |];
        path ~axis:0 u8 [| 262144; 128 |];
        path ~axis:0 u8 [| 262145; 128 |];
        path ~axis:0 u8 [| 1048576; 128 |];
        path ~axis:0 f32 [| 4096; 4096 |];
        path ~axis:0 f32 [| 4096; 256 |];
        path ~axis:0 f32 [| 4097; 4096 |];
        path ~axis:0 f32 [| 4097; 256 |];
      ]
  in
  expect (String.concat "\n" lines)
  @@ __POS_OF__
       {|
    float32 524288: merges
    float32 1048576: merges
    float32 2097152: merges
    float16 524288: merges
    float16 1048576: merges
    float16 2097152: merges
    uint8 524288: radix
    uint8 1048576: radix
    uint8 2097152: radix
    int64 32x16384: merges
    int64 64x16384: merges
    int64 128x16384: merges
    int64 64x8192: merges
    int64 64x32768: merges
    float32 512x1024: merges
    float32 1024x1024: merges
    float32 2048x1024: merges
    float32 1024x512: block
    float32 1024x2048: merges
    float32 32768: merges
    float32 65536: merges
    float32 131072: merges
    float16 8192: merges
    float16 16384: merges
    float16 32768: merges
    uint8 4096: merges
    uint8 4097: merges
    uint8 8192: merges
    uint8 131072: merges
    uint8 131073: radix
    uint8 262144: radix
    uint8 524288: radix
    int64 32768: merges
    int64 65536: merges
    int64 131072: merges
    uint8 196608: radix
    int4 524288: radix
    uint8 8192x512 axis 0: radix
    uint8 131072x128 axis 0: radix
    uint8 262144x128 axis 0: radix
    uint8 262145x128 axis 0: copy, radix
    uint8 1048576x128 axis 0: copy, radix
    float32 4096x4096 axis 0: block
    float32 4096x256 axis 0: block
    float32 4097x4096 axis 0: copy, merges
    float32 4097x256 axis 0: copy, merges
    |}

(* nx_metal.mli: no sort is declined. Under the least budget at which some path
   plans a sort, the estimate plans it, also where the way a rule prefers, radix
   for 1-byte keys or the block for strided slices that fit it, does not. *)
let test_rule_fallback () =
  let plans ~force ~axis dt shape =
    match plan_of ~force ~axis ~keep:shape.(axis) dt shape with
    | Ok (Some _) -> true
    | Ok None | Error _ | (exception Invalid_argument _) -> false
  in
  let least ~force ~axis dt shape =
    let rec go lo hi =
      if hi /. lo < 1.01 then hi
      else
        let m = sqrt (lo *. hi) in
        Plan.bound_budget m;
        if plans ~force ~axis dt shape then go lo m else go m hi
    in
    go Plan.dispatch Plan.budget
  in
  let case name dt shape ~axis ~(ruled : Nx_metal.Sort.path) ~other =
    Fun.protect ~finally:(fun () -> Plan.bound_budget Plan.budget) @@ fun () ->
    let budget = least ~force:other ~axis dt shape in
    Plan.bound_budget budget;
    equal
      ~msg:(name ^ ", the rule's way")
      bool false
      (plans ~force:ruled ~axis dt shape);
    equal ~msg:(name ^ ", the estimate") bool true
      (plans ~force:by_estimate ~axis dt shape)
  in
  case "uint8 524288" (D.Any D.Uint8)
    [| 1 lsl 19 |]
    ~axis:0 ~ruled:Radix ~other:Merge;
  case "float32 1024x16 axis 0" (D.Any D.Float32) [| 1024; 16 |] ~axis:0
    ~ruled:Block ~other:Merge

(* Orders *)

(* A stable sort of [ocount] slices of [olength] uint32 keys below [2^obits] in
   a call's workspace (Sort.order), under the hidden bounds of a pass's parts
   and of 64-bit counts. *)
type order = {
  ocount : int;
  olength : int;
  obits : int;
  odraw : draw;
  oparts : int;
  owide : int;
  ocut : bool;
  oseed : int;
}

let pp_order ppf o =
  Format.fprintf ppf "%d slices of %d keys of %d bits, %a; parts %d, wide %d%s"
    o.ocount o.olength o.obits pp_draw o.odraw o.oparts o.owide
    (if o.ocut then ", parts past the bound" else "")

(* The passes sort.mli's order takes past a block. *)
let order_passes o = Int.max 1 ((o.obits + 7) / 8)

(* [o]'s keys, slice after slice, each below [2^obits]: [Mixed] keeps the first
   half's below [2^8]. *)
let order_keys st o =
  let below bits =
    if bits = 0 then 0
    else Int64.to_int (Random.State.int64 st (Int64.shift_left 1L bits))
  in
  let total = o.ocount * o.olength in
  let pool =
    Array.init (if o.odraw = Equal then 1 else 4) (fun _ -> below o.obits)
  in
  Array.init total (fun i ->
      match o.odraw with
      | Random -> below o.obits
      | Mixed ->
          if 2 * i < total then below (Int.min 8 o.obits) else below o.obits
      | Equal | Few -> pool.(Random.State.int st (Array.length pool)))

(* Each slice's keys in increasing order, equal ones in increasing position, and
   those positions. *)
let stably_ordered o keys =
  let n = o.olength in
  let order =
    Array.concat
      (List.init o.ocount (fun z ->
           let p = Array.init n Fun.id in
           Array.stable_sort
             (fun i j -> compare keys.((z * n) + i) keys.((z * n) + j))
             p;
           p))
  in
  let values = Array.mapi (fun i p -> keys.((i / n * n) + p)) order in
  (values, order)

let u32_bytes v =
  let b = Bytes.create 4 in
  Bytes.set_int32_le b 0 (Int32.of_int v);
  Bytes.unsafe_to_string b

let i64_bytes v =
  let b = Bytes.create 8 in
  Bytes.set_int64_le b 0 (Int64.of_int v);
  Bytes.unsafe_to_string b

(* The groups of the scatter launches of [o]'s order, planned with no buffer
   under [budget], or [None] where a unit passes it. *)
let scatter_groups o budget =
  let gpu = Nx_metal.gpu (S.device ()) in
  let n = o.olength and count = o.ocount in
  let order () =
    let b = Plan.make ~gpu in
    Nx_metal.Sort.order b ~keys:0 ~bits:o.obits ~count ~n
      ~values:(4 * n * count)
      ~positions:(8 * n * count);
    Plan.finish_some b
  in
  let groups s (l : Plan.launch) =
    let g, _, _ = l.groups in
    if String.starts_with ~prefix:"sort_scatter" (K.name l.kernel) then s + g
    else s
  in
  let restore () =
    Plan.bound_budget Plan.budget;
    Nx_metal.bound_sorts ~parts:256 ~wide:32
  in
  Fun.protect ~finally:restore @@ fun () ->
  Plan.bound_budget budget;
  Nx_metal.bound_sorts ~parts:o.oparts ~wide:o.owide;
  match order () with
  | Some p -> Some (Array.fold_left groups 0 (Plan.unroll p.runs))
  | None -> Some 0
  | exception Nx_metal.Sort.Too_long -> None

(* A budget under which a pass of [o] cuts its slices into more parts than under
   {!Plan.budget}, past its bound: the greatest of the budget's halvings that
   does, short of one at which a unit passes it. *)
let cut_budget o =
  let full = scatter_groups o Plan.budget in
  let rec go b k =
    if k = 0 then None
    else
      match scatter_groups o b with
      | None -> None
      | Some g when Some g > full -> Some b
      | Some _ -> go (b /. 2.) (k - 1)
  in
  go (Plan.budget /. 2.) 40

(* [o]'s order on the GPU, planned under [budget] where given: its keys copied
   into the workspace, ordered there, the values and positions copied out. Is
   the values, the positions and the call's launches. *)
let ordered ?budget o keys =
  let d = S.device () in
  let total = o.ocount * o.olength in
  let shape = Iarray.of_array [| o.ocount; o.olength |] in
  let keys =
    Support.on (backend ())
      (A.of_array D.Uint32 shape (Array.map Int32.of_int keys))
  in
  let values = A.create d D.Uint32 shape in
  let positions = A.create d D.Int64 shape in
  let xs =
    Nx_metal.Operands.v
      ~dsts:(Iarray.of_array [| A.Any values; A.Any positions |])
      (Iarray.of_array [| Nx_kernel.Plain keys |])
  in
  let plan () =
    let b = Plan.make ~gpu:(Nx_metal.gpu d) in
    let at (op : Nx_metal.Operands.operand) =
      Nx_metal.Moves.site_at ~slot:(Plan.slot b op.buffer) ~base:0
        ~residue:op.residue op.dtype op.layout
    in
    let piece dt bytes =
      let base = Plan.take b (bytes * total) in
      ( base,
        Nx_metal.Moves.site_at ~slot:(Plan.workspace b) ~base ~residue:0 dt
          (L.contiguous shape) )
    in
    let copy ~dst src = ignore (Nx_metal.Moves.launch b ~n:total ~dst src) in
    let ka, kw = piece (D.Any D.Uint32) 4 in
    let va, vw = piece (D.Any D.Uint32) 4 in
    let pa, pw = piece (D.Any D.Int64) 8 in
    copy ~dst:kw (at xs.loads.(0));
    Nx_metal.Sort.order b ~keys:ka ~bits:o.obits ~count:o.ocount ~n:o.olength
      ~values:va ~positions:pa;
    copy ~dst:(at xs.dsts.(0)) vw;
    copy ~dst:(at xs.dsts.(1)) pw;
    Plan.finish b
  in
  let restore () =
    Plan.bound_budget Plan.budget;
    Nx_metal.bound_sorts ~parts:256 ~wide:32
  in
  let p, launches =
    Fun.protect ~finally:restore (fun () ->
        Option.iter Plan.bound_budget budget;
        Nx_metal.bound_sorts ~parts:o.oparts ~wide:o.owide;
        Plan.traced plan)
  in
  equal answer A.Done
    (Nx_metal.call d
       ~written:[| A.Any values; A.Any positions |]
       ~read:[| A.Any keys |] p);
  let elements a = Support.elements (A.Any a) in
  (elements values, elements positions, launches)

(* sort.mli's order: each slice's keys sorted stably, in a block up to its cap
   and past it in a pass a key byte below [2^obits]. *)
let law_order o =
  ignore (backend ());
  let cap = 4096 and tile = 2048 in
  let radix = o.olength > cap in
  let passes = order_passes o in
  let tiles = (o.olength + tile - 1) / tile in
  cover "a block sort" (not radix);
  cover "one key a slice" (o.olength = 1);
  cover "the block's cap" (o.olength = cap);
  cover "the cap and one" (o.olength = cap + 1);
  cover "several slices" (o.ocount > 1);
  cover "ties" (o.odraw = Equal || o.odraw = Few);
  cover "one pass" (radix && passes = 1);
  cover "two passes" (radix && passes = 2);
  cover "three passes" (radix && passes = 3);
  cover "four passes" (radix && passes = 4);
  cover "a pass cut into parts"
    (radix && Int.min tiles ((o.oparts + o.ocount - 1) / o.ocount) > 1);
  cover "64-bit counts" (radix && o.olength >= 1 lsl o.owide);
  cover "slices of different passes"
    (radix && o.ocount > 1 && o.odraw = Mixed && passes > 1);
  let budget = if o.ocut && radix then cut_budget o else None in
  cover "parts past the bound" (Option.is_some budget);
  let st = Random.State.make [| o.oseed |] in
  let keys = order_keys st o in
  let want_v, want_p = stably_ordered o keys in
  let got_v, got_p, launches = ordered ?budget o keys in
  equal ~msg:"positions" (array string) (Array.map i64_bytes want_p) got_p;
  equal ~msg:"values" (array string) (Array.map u32_bytes want_v) got_v;
  let sorts =
    List.filter
      (fun (l : Plan.traced) ->
        String.starts_with ~prefix:"sort_" (K.name l.kernel))
      launches
  in
  (* The passes the scatter launches take, which a budget cuts into more
     launches than one a pass. *)
  let scatter_passes =
    let pass (l : Plan.traced) =
      if String.starts_with ~prefix:"sort_scatter" (K.name l.kernel) then
        Some (Bytes.get_int64_le l.words (8 * K.sort_pass))
      else None
    in
    List.length (List.sort_uniq compare (List.filter_map pass sorts))
  in
  if radix then begin
    if Option.is_none budget then
      equal ~msg:"sort_hist launches" int 1 (kernel_count "sort_hist" sorts);
    equal ~msg:"radix passes" int passes scatter_passes
  end
  else
    equal ~msg:"a block sort" (list string) [ "sort_block_4" ]
      (List.map (fun (l : Plan.traced) -> K.name l.kernel) sorts)

(* Orders of 1 to 4 slices about the block's cap, of 0 to 32 bits; once in five
   planned under a budget that cuts a pass's parts past their bound. *)
let orders =
  let open Gen in
  with_pp pp_order
    (let+ olength =
       frequency
         [
           (1, constant 1);
           (2, int_range 2 4096);
           (1, constant 4096);
           (1, constant 4097);
           (3, int_range 4097 20000);
         ]
     and+ ocount = frequency [ (1, constant 1); (1, int_range 2 4) ]
     and+ obits = int_range 0 32
     and+ odraw = of_list [ Random; Equal; Few; Mixed ]
     and+ oparts = frequency [ (2, constant 256); (1, int_range 1 3) ]
     and+ owide = frequency [ (1, constant 32); (1, constant 12) ]
     and+ ocut = frequency [ (4, constant false); (1, constant true) ]
     and+ oseed = nat in
     { ocount; olength; obits; odraw; oparts; owide; ocut; oseed })

(* Every cover of law_order, so that each run reaches each of them. *)
let order_examples =
  let o ?(count = 1) ?(draw = Random) ?(parts = 256) ?(wide = 32) ?(cut = false)
      ~bits n =
    {
      ocount = count;
      olength = n;
      obits = bits;
      odraw = draw;
      oparts = parts;
      owide = wide;
      ocut = cut;
      oseed = n + bits;
    }
  in
  [
    o ~bits:20 1;
    o ~count:3 ~draw:Few ~bits:31 4096;
    o ~count:2 ~bits:9 4097;
    o ~bits:0 9000;
    o ~count:2 ~draw:Equal ~bits:8 9000;
    o ~count:3 ~draw:Mixed ~bits:16 10000;
    o ~draw:Few ~bits:17 12000;
    o ~count:2 ~parts:1 ~bits:24 9000;
    o ~wide:12 ~bits:32 6000;
    o ~count:4 ~wide:12 ~parts:3 ~draw:Mixed ~bits:25 5000;
    o ~cut:true ~parts:1 ~bits:16 20000;
  ]

(* sort.mli's order planned with no buffer, a core holding one group of each
   kernel: a line gives its launches by kernel, their estimate together, the
   longest launch's, and the workspace past the keys, values and positions.
   Baselines, as test_long_plans'. *)
let test_order_plans () =
  (* nx_metal.mli's radix workspace of 4-byte elements of [k] key bytes, its
     second buffer in the positions below 2^32 elements a slice. *)
  let stated ~bits ~count ~parts n =
    let k = Int.max 1 ((bits + 7) / 8) and big = n >= 1 lsl 32 in
    let piece b = (b + 255) / 256 * 256 in
    let buffer = piece (count * n * if big then 12 else 8) in
    if n <= 4096 then 0
    else
      piece (count * k * 256 * if big then 16 else 8)
      + piece (count * 4)
      + piece (count * parts * 256 * if big then 8 else 4)
      + (if k >= 2 then buffer else 0)
      + if k >= 3 && big then buffer else 0
  in
  let one ~bits ~count n =
    let what = Printf.sprintf "%dx%d of %d bits" count n bits in
    let b = Plan.make ~gpu:S.declared in
    let total = count * n in
    let keys = Plan.take b (4 * total) in
    let values = Plan.take b (4 * total) in
    let positions = Plan.take b (8 * total) in
    let own = Plan.mark b in
    match Nx_metal.Sort.order b ~keys ~bits ~count ~n ~values ~positions with
    | exception Nx_metal.Sort.Too_long -> what ^ ": too long"
    | () -> (
        match Plan.finish_some b with
        | None -> what ^ ": no launch"
        | Some p ->
            let seconds = Array.map launch_seconds (Plan.unroll p.runs) in
            let longest = Array.fold_left Float.max 0. seconds in
            let total = Array.fold_left ( +. ) 0. seconds in
            at_most
              ~msg:(what ^ ", longest launch")
              float_exact ~than:Plan.budget longest;
            at_most ~msg:(what ^ ", workspace") int
              ~than:(stated ~bits ~count ~parts:(slice_parts p) n)
              (workspace p - own);
            let names = List.sort_uniq compare (runs p) in
            let by =
              List.map
                (fun k ->
                  Printf.sprintf "%s %d" k
                    (List.length (List.filter (( = ) k) (runs p))))
                names
            in
            Printf.sprintf
              "%s: %s; %d parts a slice; %d launches%s, %.3f s, max %.2f ms, \
               %d MiB"
              what (String.concat ", " by) (slice_parts p)
              (Array.length (Plan.unroll p.runs))
              (match Array.length p.parts with
              | 1 -> ""
              | n -> Printf.sprintf " in %d parts" n)
              total (1e3 *. longest)
              ((workspace p - own + mib - 1) / mib))
  in
  let lines =
    [
      one ~bits:20 ~count:1 1;
      one ~bits:20 ~count:4096 4096;
      one ~bits:12 ~count:64 16384;
      one ~bits:8 ~count:1 (1 lsl 24);
      one ~bits:20 ~count:1 (1 lsl 20);
      one ~bits:20 ~count:1 (1 lsl 24);
      one ~bits:31 ~count:1 (1 lsl 24);
      one ~bits:31 ~count:1 (1 lsl 28);
      one ~bits:31 ~count:1 (1 lsl 31);
      one ~bits:31 ~count:1 (1 lsl 32);
    ]
  in
  expect (String.concat "\n" lines)
  @@ __POS_OF__
       {|
    1x1 of 20 bits: sort_block_4 1; 1 parts a slice; 1 launches, 0.000 s, max 0.22 ms, 0 MiB
    4096x4096 of 20 bits: sort_block_4 1; 1 parts a slice; 2 launches, 0.090 s, max 49.97 ms, 0 MiB
    64x16384 of 12 bits: sort_count_4 2, sort_hist_4 1, sort_scatter_4 2, zero 1; 4 parts a slice; 6 launches, 0.014 s, max 6.08 ms, 9 MiB
    1x16777216 of 8 bits: sort_count_4 1, sort_hist_4 1, sort_scatter_4 1, zero 1; 256 parts a slice; 5 launches, 0.111 s, max 49.77 ms, 1 MiB
    1x1048576 of 20 bits: sort_count_4 3, sort_hist_4 1, sort_scatter_4 3, zero 1; 256 parts a slice; 8 launches, 0.024 s, max 6.08 ms, 9 MiB
    1x16777216 of 20 bits: sort_count_4 3, sort_hist_4 1, sort_scatter_4 3, zero 1; 256 parts a slice; 11 launches, 0.328 s, max 49.77 ms, 129 MiB
    1x16777216 of 31 bits: sort_count_4 4, sort_hist_4 1, sort_scatter_4 4, zero 1; 256 parts a slice; 14 launches, 0.437 s, max 49.77 ms, 129 MiB
    1x268435456 of 31 bits: sort_count_4 4, sort_hist_4 1, sort_scatter_4 4, zero 1; 256 parts a slice; 166 launches, 6.905 s, max 49.99 ms, 2049 MiB
    1x2147483648 of 31 bits: sort_count_4 4, sort_hist_4 1, sort_scatter_4 4, zero 1; 2048 parts a slice; 1294 launches in 6 parts, 54.988 s, max 49.99 ms, 16387 MiB
    1x4294967296 of 31 bits: sort_count_4 4, sort_hist_4 1, sort_scatter_wide_4 4, zero 1; 8192 parts a slice; 5027 launches in 24 parts, 139.279 s, max 49.94 ms, 98321 MiB
    |}

(* sort.mli's order: a unit past a launch's budget raises Too_long, by a block
   and by radix passes, whose zeroing of their counts fits three dispatches;
   bits past 32 and a negative length are refused. *)
let test_order_refusals () =
  let order ~bits n () =
    Nx_metal.Sort.order
      (Plan.make ~gpu:S.declared)
      ~keys:0 ~bits ~count:1 ~n ~values:(4 * n) ~positions:(8 * n)
  in
  Fun.protect
    ~finally:(fun () -> Plan.bound_budget Plan.budget)
    (fun () ->
      Plan.bound_budget (3. *. Plan.dispatch);
      raises ~msg:"a block" Nx_metal.Sort.Too_long (order ~bits:20 100);
      let too_long = Nx_metal.Sort.Too_long in
      raises ~msg:"radix passes" too_long (order ~bits:20 100000));
  raises_match ~msg:"33 bits"
    (function Invalid_argument _ -> true | _ -> false)
    (order ~bits:33 100);
  raises_match ~msg:"negative n"
    (function Invalid_argument _ -> true | _ -> false)
    (order ~bits:8 (-1))

(* Entries *)

module So = Nx_metal.Sort

(* A sort of entries (Sort.entries): keys of [ekeys]' width below [targets],
   drawn by [kdraw]; [live] of them, the host's count or, where [bound] is
   given, a device word's under that bound; a payload of distinct words where
   [payload]; the bounds of parts, positions' carry and path. *)
type kdraw = K_random | K_equal | K_few | K_sorted | K_reversed

type entries = {
  ekeys : So.keys;
  targets : int;
  live : int;
  bound : int option;
  kdraw : kdraw;
  payload : bool;
  eparts : int;
  ewide : int;
  epath : So.path;
  eseed : int;
}

let pp_entries ppf e =
  Format.fprintf ppf
    "%d entries%s of %s keys below %d, %s%s; parts %d, wide %d%s" e.live
    (match e.bound with
    | None -> ""
    | Some b -> Printf.sprintf " counted on the device, bound %d" b)
    (match e.ekeys with So.Keys_32 -> "32-bit" | Keys_64 -> "64-bit")
    e.targets
    (match e.kdraw with
    | K_random -> "random"
    | K_equal -> "equal"
    | K_few -> "four values"
    | K_sorted -> "sorted"
    | K_reversed -> "reversed")
    (if e.payload then ", a payload" else "")
    e.eparts e.ewide
    (match e.epath with
    | So.Radix -> ", forced by radix"
    | Block -> ", forced in a block"
    | Estimate | Merge -> "")

(* The entries the plan sizes for: the bound, or the host's count. *)
let sized e = Option.value e.bound ~default:e.live

(* The entries sorted: the host's count, or the device word's within 0 and the
   bound. *)
let taken e =
  match e.bound with None -> e.live | Some b -> Int.max 0 (Int.min e.live b)

(* [e]'s keys, [sized e] of them, each below [targets], and payload words,
   distinct, among them all ones, the sign alone and a quiet NaN's bits, which
   no launch may decode. *)
let entry_inputs e =
  let st = Random.State.make [| e.eseed |] in
  let below () =
    Int64.to_int (Random.State.int64 st (Int64.of_int e.targets))
  in
  let few = Array.init 4 (fun _ -> below ()) in
  let n = sized e in
  let spread i = (e.targets - 1) / Int.max 1 (n - 1) * i in
  let keys =
    Array.init n (fun i ->
        match e.kdraw with
        | K_random -> below ()
        | K_equal -> few.(0)
        | K_few -> few.(Random.State.int st 4)
        | K_sorted -> spread i
        | K_reversed -> spread (n - 1 - i))
  in
  let special = [| 0xFFFFFFFF; 0x80000000; 0x7FC00000 |] in
  let payload =
    Array.init n (fun i ->
        if i < Array.length special then special.(i)
        else i * 0x9E3779B1 land 0xFFFFFFFF lxor 0x5A5A5A5A)
  in
  (keys, payload)

(* The first [taken e] entries stably sorted by key: each its key, index and
   payload word. *)
let entry_reference e keys payload =
  let l = List.init (taken e) Fun.id in
  List.map
    (fun i -> (keys.(i), i, payload.(i)))
    (List.stable_sort (fun a b -> compare keys.(a) keys.(b)) l)

let u8_of st ?(garbage = false) bytes =
  let d = S.device () in
  let n = Int.max 8 (Bytes.length bytes) in
  let a = A.create d D.Uint8 (Iarray.of_array [| n |]) in
  let s =
    if garbage then String.init n (fun _ -> Char.chr (Random.State.int st 256))
    else Bytes.to_string bytes ^ String.make (n - Bytes.length bytes) '\000'
  in
  Rig.Buffer.blit_from_string s 0 (A.buffer a) 0 n;
  a

let bytes_of a = String.concat "" (Array.to_list (Support.elements (A.Any a)))

(* With no entry, entries adds no launch. *)
let entry_none e =
  let d = S.device () in
  let b = Plan.make ~gpu:(Nx_metal.gpu d) in
  let r = { So.slot = Plan.workspace b; at = 0 } in
  let count =
    match e.bound with None -> So.Host 0 | Some _ -> So.Device (r, 0)
  in
  let payload = if e.payload then Some r else None in
  (match So.entries b e.ekeys ~targets:e.targets ~count ?payload ~out:r r with
  | Ok () -> ()
  | Error a -> failf "entries: %a" Nx_array_support.pp_answer a);
  let names (p : Plan.t) =
    Array.to_list
      (Array.map
         (fun (l : Plan.launch) -> K.name l.kernel)
         (Plan.unroll p.runs))
  in
  equal ~msg:"launches" (list string) []
    (Option.fold ~none:[] ~some:names (Plan.finish_some b));
  []

(* The little-endian bytes of [words], each of [width] bytes. *)
let words_of ~width words =
  let b = Bytes.create (width * Array.length words) in
  Array.iteri
    (fun i w ->
      if width = 4 then Bytes.set_int32_le b (4 * i) (Int32.of_int w)
      else Bytes.set_int64_le b (8 * i) (Int64.of_int w))
    words;
  b

(* Garbage in the workspace a builder's next pieces take: a copy of [junk]
   there, given back. *)
let fill_workspace b junk =
  let bytes = L.numel (A.layout junk) in
  let mark = Plan.mark b in
  let at = Plan.take b bytes in
  let u8 slot base =
    Nx_metal.Moves.site_at ~slot ~base ~residue:0 (D.Any D.Uint8)
      (L.contiguous (Iarray.of_array [| bytes |]))
  in
  ignore
    (Nx_metal.Moves.launch b ~n:bytes
       ~dst:(u8 (Plan.workspace b) at)
       (u8 (Plan.slot b 4) 0));
  Plan.release b mark

(* The entries the GPU writes for [e], from [out] at layout's offsets. The
   workspace entries takes, and [out], hold garbage first, so that a count, bin
   or column no launch writes fails. *)
let entry_run e keys payload =
  let d = S.device () in
  let st = Random.State.make [| e.eseed + 1 |] in
  let n = sized e in
  let kw = match e.ekeys with So.Keys_32 -> 4 | Keys_64 -> 8 in
  let restore () =
    Nx_metal.bound_sorts ~parts:256 ~wide:32;
    So.bound_path Estimate
  in
  Fun.protect ~finally:restore @@ fun () ->
  Nx_metal.bound_sorts ~parts:e.eparts ~wide:e.ewide;
  So.bound_path e.epath;
  if n = 0 then entry_none e
  else
    let lay = So.layout e.ekeys ~payload:e.payload ~count:n in
    let out = u8_of st ~garbage:true (Bytes.create lay.bytes) in
    let k = u8_of st (words_of ~width:kw keys) in
    let p = u8_of st (words_of ~width:4 payload) in
    let c = u8_of st (words_of ~width:8 [| e.live |]) in
    let junk =
      u8_of st ~garbage:true
        (Bytes.create (So.entries_bytes e.ekeys ~payload:e.payload ~count:n))
    in
    let b = Plan.make ~gpu:(Nx_metal.gpu d) in
    let region i = { So.slot = Plan.slot b i; at = 0 } in
    fill_workspace b junk;
    let count =
      match e.bound with
      | None -> So.Host e.live
      | Some bound -> So.Device (region 3, bound)
    in
    let payload_at = if e.payload then Some (region 2) else None in
    (match
       So.entries b e.ekeys ~targets:e.targets ~count ?payload:payload_at
         ~out:(region 0) (region 1)
     with
    | Ok () -> ()
    | Error a -> failf "entries: %a" Nx_array_support.pp_answer a);
    equal answer A.Done
      (Nx_metal.call d ~written:[| A.Any out |]
         ~read:[| A.Any k; A.Any p; A.Any c; A.Any junk |]
         (Plan.finish b));
    let o = bytes_of out in
    let word bytes at =
      if bytes = 4 then Int32.to_int (String.get_int32_le o at) land 0xFFFFFFFF
      else Int64.to_int (String.get_int64_le o at)
    in
    List.init (taken e) (fun i ->
        let pb = lay.position_bytes in
        let pos = word pb (lay.positions + (pb * i)) in
        let w =
          if e.payload then word 4 (lay.payload + (4 * i)) else payload.(pos)
        in
        (word kw (lay.keys + (kw * i)), pos, w))

(* sort.mli's entries: the first [taken e] entries, sorted stably by key, with
   each one's index and payload word, by the block and by radix passes, counted
   on the host or by a device word under a bound, a word past the bound or
   negative included, through each of the six entries pipelines. *)
let law_entries e =
  ignore (backend ());
  let n = sized e and cap = 4096 in
  let radix = n > cap || e.epath = So.Radix in
  let kbytes =
    let rec go b =
      if b < 8 && (e.targets - 1) lsr (8 * b) <> 0 then go (b + 1) else b
    in
    Int.max 1 (go 0)
  in
  let wide = n >= 1 lsl e.ewide in
  let pipeline ~radix:r ~wide:w k =
    n > 0 && e.payload && radix = r && (wide = w || not r) && e.ekeys = k
  in
  cover "no entry" (taken e = 0);
  cover "one entry" (taken e = 1);
  cover "a block" (not radix);
  cover "radix passes" radix;
  cover "the block's cap" (n = cap);
  cover "the cap and one" (n = cap + 1);
  cover "a pass cut into parts" (radix && n > 2 * 2048 && e.eparts > 1);
  cover "one key byte" (kbytes = 1);
  cover "three key bytes" (kbytes = 3);
  cover "past 2^32 targets" (kbytes > 4);
  cover "no payload" (not e.payload);
  cover "8-byte positions" wide;
  let device f = Option.fold ~none:false ~some:f e.bound in
  cover "a device count of none" (device (fun _ -> taken e = 0));
  cover "a device count at the bound" (device (fun b -> e.live = b));
  cover "a device count below the bound, past a block"
    (radix && device (fun b -> e.live >= 0 && e.live < b));
  cover "a device count past the bound" (device (fun b -> e.live > b));
  cover "a negative device count" (device (fun _ -> e.live < 0));
  cover "sort_block_entries_4" (pipeline ~radix:false ~wide:false Keys_32);
  cover "sort_block_entries_8" (pipeline ~radix:false ~wide:false Keys_64);
  cover "sort_scatter_entries_4" (pipeline ~radix:true ~wide:false Keys_32);
  cover "sort_scatter_entries_8" (pipeline ~radix:true ~wide:false Keys_64);
  cover "sort_scatter_entries_wide_4" (pipeline ~radix:true ~wide:true Keys_32);
  cover "sort_scatter_entries_wide_8" (pipeline ~radix:true ~wide:true Keys_64);
  cover "ties" (e.kdraw = K_equal || e.kdraw = K_few);
  let keys, payload = entry_inputs e in
  equal
    (list (triple int int int))
    (entry_reference e keys payload)
    (entry_run e keys payload)

(* Entries about the block's cap and a few parts, of 1 to 8 key bytes; once in
   three counted on the device, at 0, 1, the cap and its neighbours, the bound
   and its neighbours, 3 past it, the greatest word and -1. *)
let entry_cases =
  let open Gen in
  with_pp pp_entries
    (let* n =
       frequency
         [
           (1, int_range 0 3);
           (2, int_range 4 4095);
           (1, of_list [ 4095; 4096; 4097 ]);
           (3, int_range 4098 20000);
         ]
     in
     let* bound =
       frequency [ (2, constant None); (1, map Option.some (int_range 0 8)) ]
     in
     let* live =
       match bound with
       | None -> constant n
       | Some _ ->
           of_list
             [ 0; 1; 4095; 4096; 4097; n - 1; n; n + 1; n + 3; max_int; -1 ]
     in
     let bound = Option.map (fun _ -> n) bound in
     let* ekeys = of_list [ So.Keys_32; Keys_64 ] in
     let+ targets =
       match ekeys with
       | So.Keys_32 ->
           of_list
             [ 1; 255; 256; 257; (1 lsl 16) + 1; (1 lsl 24) + 1; 1 lsl 32 ]
       | Keys_64 -> of_list [ 2; (1 lsl 32) + 1; 1 lsl 40; max_int ]
     and+ kdraw = of_list [ K_random; K_equal; K_few; K_sorted; K_reversed ]
     and+ payload = frequency [ (3, constant true); (1, constant false) ]
     and+ eparts = frequency [ (2, constant 256); (1, int_range 1 3) ]
     and+ ewide = frequency [ (3, constant 32); (1, constant 12) ]
     and+ epath =
       frequency
         [ (3, constant (So.Estimate : So.path)); (1, constant So.Radix) ]
     and+ eseed = nat in
     {
       ekeys;
       targets;
       live;
       bound;
       kdraw;
       payload;
       eparts;
       ewide;
       epath;
       eseed;
     })

(* Every cover of law_entries, so that each run reaches each of them. *)
let entry_examples =
  let e ?(keys = So.Keys_32) ?(targets = 1 lsl 20) ?bound ?(kdraw = K_random)
      ?(payload = true) ?(parts = 256) ?(wide = 32)
      ?(path = (So.Estimate : So.path)) live =
    {
      ekeys = keys;
      targets;
      live;
      bound;
      kdraw;
      payload;
      eparts = parts;
      ewide = wide;
      epath = path;
      eseed = live;
    }
  in
  [
    e 0;
    e ~targets:1 1;
    e ~kdraw:K_few 4096;
    e ~targets:256 4097;
    e ~targets:((1 lsl 16) + 1) ~parts:2 ~kdraw:K_reversed 9000;
    e ~keys:Keys_64 ~targets:(1 lsl 40) ~payload:false 5000;
    e ~path:So.Radix ~kdraw:K_equal 100;
    e ~wide:12 ~targets:((1 lsl 24) + 1) 6000;
    e ~bound:9000 0;
    e ~bound:9000 9000;
    e ~bound:9000 4097;
    e ~bound:4096 4095;
    e ~bound:9000 9003;
    e ~bound:5000 max_int;
    e ~bound:5000 (-1);
    e ~keys:Keys_64 ~targets:(1 lsl 40) 3000;
    e ~keys:Keys_64 ~targets:((1 lsl 32) + 1) 5000;
    e ~keys:Keys_64 ~targets:(1 lsl 40) ~wide:12 6000;
  ]

(* sort.mli's entries planned with no buffer: the kernels and launches at 16M
   entries below 1M targets, at 4096 and 4097, with and without a payload, the
   layouts' offsets and entries_bytes. Baselines. *)
let test_entry_plans () =
  let one ?(payload = true) ?(keys = So.Keys_32) ~targets count =
    let what =
      Printf.sprintf "%d below %d%s" count targets
        (if payload then ", payload" else "")
    in
    let lay = So.layout keys ~payload ~count in
    let b = Plan.make ~gpu:S.declared in
    let region () =
      { So.slot = Plan.workspace b; at = Plan.take b lay.bytes }
    in
    let out = region () and k = region () in
    let p = if payload then Some (region ()) else None in
    let own = Plan.mark b in
    match
      So.entries b keys ~targets ~count:(So.Host count) ?payload:p ~out k
    with
    | Error _ -> what ^ ": declined"
    | Ok () -> (
        match Plan.finish_some b with
        | None -> what ^ ": no launch"
        | Some c ->
            at_most ~msg:(what ^ ", workspace") int
              ~than:(So.entries_bytes keys ~payload ~count)
              (workspace c - own);
            let names = List.sort_uniq compare (runs c) in
            Printf.sprintf
              "%s: %s; keys %d, positions %d of %d bytes, payload %d, %d \
               bytes; %d bytes past them"
              what
              (String.concat ", "
                 (List.map
                    (fun n ->
                      Printf.sprintf "%s %d" n
                        (List.length (List.filter (( = ) n) (runs c))))
                    names))
              lay.keys lay.positions lay.position_bytes lay.payload lay.bytes
              (So.entries_bytes keys ~payload ~count))
  in
  let lines =
    [
      one ~targets:(1 lsl 20) (1 lsl 24);
      one ~targets:(1 lsl 20) ~payload:false (1 lsl 24);
      one ~targets:(1 lsl 20) 4096;
      one ~targets:(1 lsl 20) 4097;
      one ~targets:(1 lsl 20) ~payload:false 4097;
      one ~keys:So.Keys_64 ~targets:(1 lsl 40) 4097;
    ]
  in
  expect (String.concat "\n" lines)
  @@ __POS_OF__
       {|
    16777216 below 1048576, payload: sort_count_4 3, sort_hist_4 1, sort_scatter_entries_4 3, zero 1; keys 0, positions 67108864 of 4 bytes, payload 134217728, 201326592 bytes; 209723904 bytes past them
    16777216 below 1048576: sort_count_4 3, sort_hist_4 1, sort_scatter_4 3, zero 1; keys 0, positions 67108864 of 8 bytes, payload 201326592, 201326592 bytes; 142615040 bytes past them
    4096 below 1048576, payload: sort_block_entries_4 1; keys 0, positions 16384 of 4 bytes, payload 32768, 49152 bytes; 0 bytes past them
    4097 below 1048576, payload: sort_count_4 3, sort_hist_4 1, sort_scatter_entries_4 3, zero 1; keys 0, positions 16392 of 4 bytes, payload 32784, 49176 bytes; 61184 bytes past them
    4097 below 1048576: sort_count_4 3, sort_hist_4 1, sort_scatter_4 3, zero 1; keys 0, positions 16392 of 8 bytes, payload 49168, 49168 bytes; 44800 bytes past them
    4097 below 1099511627776, payload: sort_count_8 5, sort_hist_8 1, sort_scatter_entries_8 5, zero 1; keys 0, positions 32776 of 4 bytes, payload 49168, 65560 bytes; 85760 bytes past them
    |}

(* sort.mli's entries refuses a negative count or bound, no target, and 32-bit
   keys past 2^32 targets. *)
let test_entry_refusals () =
  let refused what count ~targets keys =
    raises_match ~msg:what
      (function Invalid_argument _ -> true | _ -> false)
      (fun () ->
        let b = Plan.make ~gpu:S.declared in
        let r = { So.slot = Plan.workspace b; at = 0 } in
        So.entries b keys ~targets ~count ~out:r r)
  in
  refused "a negative count" (So.Host (-1)) ~targets:10 So.Keys_32;
  refused "a negative bound"
    (So.Device ({ So.slot = 0; at = 0 }, -1))
    ~targets:10 So.Keys_32;
  refused "no target" (So.Host 5) ~targets:0 So.Keys_32;
  refused "32-bit keys past 2^32 targets" (So.Host 5)
    ~targets:((1 lsl 32) + 1)
    So.Keys_32

(* Numbering *)

(* [rows] rows of [w] int64 words, each one of [distinct] rows. *)
let unique_on st ~rows ~w ~distinct =
  let pool =
    Array.init distinct (fun _ ->
        Array.init w (fun _ -> Random.State.int64 st 4L))
  in
  let data =
    Array.concat (List.init rows (fun _ -> pool.(Random.State.int st distinct)))
  in
  A.of_array D.Int64 (Iarray.of_array [| rows; w |]) data

(* A numbering on the GPU and on nx.cpu gives the same bits, and is the GPU's
   launches; [None] where nx.metal declines and [declinable]. *)
let numbers ?(declinable = false) ?least ~rows ~w ~distinct ~seed () =
  let st = Random.State.make [| seed |] in
  let keys = unique_on st ~rows ~w ~distinct in
  let outputs d =
    let ids = A.create d D.Int64 (Iarray.of_array [| rows |]) in
    let first = A.create d D.Int64 (Iarray.of_array [| rows |]) in
    let counts = A.create d D.Int64 (Iarray.of_array [| rows |]) in
    let count = A.create d D.Int64 (Iarray.of_array [||]) in
    (ids, first, counts, count)
  in
  let run d (module M : Nx_kernel.S) keys =
    let ids, first, counts, count = outputs d in
    let r = M.unique ~ids ~first ~counts ~count keys in
    ( r,
      List.map Support.elements
        [ A.Any ids; A.Any first; A.Any counts; A.Any count ] )
  in
  (* The least budget, within 1 %, under which the numbering plans for the test
     device, by bisection of host plans. *)
  let least_budget () =
    let ids, first, counts, count = outputs Rig.host in
    let gpu = Nx_metal.gpu (S.device ()) in
    let plans s =
      Plan.bound_budget s;
      Result.is_ok (Nx_metal.Sort.unique ~gpu ~ids ~first ~counts ~count keys)
    in
    let rec go lo hi =
      if hi /. lo < 1.01 then hi
      else
        let m = sqrt (lo *. hi) in
        if plans m then go lo m else go m hi
    in
    let least = go Plan.dispatch Plan.budget in
    Plan.bound_budget Plan.budget;
    least
  in
  Option.iter
    (fun m -> Plan.bound_budget (Float.min Plan.budget (m *. least_budget ())))
    least;
  let (r, got), launches =
    Plan.traced (fun () ->
        run (S.device ()) (module Nx_metal) (Support.on (backend ()) keys))
  in
  let module C = (val Support.cpu.kernels) in
  let w_answer, want = run Rig.host (module C) keys in
  equal ~msg:"nx.cpu's answer" answer A.Done w_answer;
  match r with
  | A.Declined when declinable -> None
  | _ ->
      equal answer A.Done r;
      equal (list (array string)) want got;
      Some launches

let numbered ~rows ~w ~distinct ~seed =
  ignore (numbers ~rows ~w ~distinct ~seed ())

(* nx_metal.mli: a numbering of more than 8 columns takes a submission of its
   own; one of 8 is kept. *)
let test_unique_columns () =
  let d = (backend ()).device in
  numbered ~rows:5000 ~w:9 ~distinct:40 ~seed:1;
  let before = Nx_metal.kept_calls d in
  numbered ~rows:5000 ~w:9 ~distinct:40 ~seed:2;
  equal ~msg:"9 columns" int before (Nx_metal.kept_calls d);
  numbered ~rows:5000 ~w:8 ~distinct:40 ~seed:3;
  let kept = Nx_metal.kept_calls d in
  numbered ~rows:5000 ~w:8 ~distinct:40 ~seed:4;
  equal ~msg:"8 columns, again" int kept (Nx_metal.kept_calls d);
  equal ~msg:"8 columns" bool true (kept > before)

type numbering = {
  rows : int;
  w : int;
  distinct : int;
  nparts : int;
  nwide : int;
  nbudget : float option;
  nseed : int;
}

(* Under a lowered budget, a numbering's launches that take a ticket of the call
   split across its parts. *)
let law_numbers c =
  ignore (backend ());
  cover "sorted by radix" (c.rows > 4096);
  cover "one column" (c.w = 1);
  cover "several columns" (c.w > 1);
  cover "64-bit positions" (c.rows >= 1 lsl c.nwide);
  let restore () =
    Nx_metal.bound_sorts ~parts:256 ~wide:32;
    Plan.bound_budget Plan.budget
  in
  Fun.protect ~finally:restore (fun () ->
      Nx_metal.bound_sorts ~parts:c.nparts ~wide:c.nwide;
      match
        numbers ?least:c.nbudget ~rows:c.rows ~w:c.w ~distinct:c.distinct
          ~seed:c.nseed ()
      with
      | None -> assume false
      | Some launches ->
          let launched k =
            List.length
              (List.filter (fun (l : Plan.traced) -> l.kernel = k) launches)
          in
          cover "unique_count's parts across launches"
            (launched K.Unique_count > 1);
          cover "unique_heads' parts across launches"
            (launched K.Unique_heads > 1))

(* Numberings of up to 12,000 rows; once in three, of 40,000 to 80,000 rows of 2
   to 4 columns, under 1 to 4 times their least budget, log-uniform. *)
let numberings =
  let open Gen in
  let pp ppf c =
    Format.fprintf ppf "%d rows of %d words, %d distinct; parts %d, wide %d%s"
      c.rows c.w c.distinct c.nparts c.nwide
      (match c.nbudget with
      | None -> ""
      | Some m -> Printf.sprintf ", launches of %g its least budget" m)
  in
  with_pp pp
    (let* split = frequency [ (2, constant false); (1, constant true) ] in
     let* rows =
       if split then int_range 40000 80000
       else frequency [ (1, int_range 1 4096); (1, int_range 4097 12000) ]
     in
     let* w =
       if split then int_range 2 4
       else frequency [ (1, constant 1); (2, int_range 2 4) ]
     in
     let* nbudget =
       if split then map (fun e -> Some (2. ** e)) (float_range 0. 2.)
       else constant None
     in
     let+ distinct = int_range 1 50
     and+ nparts = frequency [ (2, constant 256); (1, int_range 1 3) ]
     and+ nwide = frequency [ (1, constant 32); (1, constant 12) ]
     and+ nseed = nat in
     { rows; w; distinct; nparts; nwide; nbudget; nseed })

(* Budgets down to a group's *)

(* The slices of 16 elements a block sort's group holds: its 4096 elements. *)
let block_slices = 256

(* plan.mli's whole groups: at each budget from one group's time of each launch
   up, a block sort of [g] groups of 256 slices of 16 float32 elements, the last
   group of one slice, runs, with the bits of its unbounded sort. *)
let law_block_wave (g, seed) =
  let b = backend () in
  let n = 16 and rows = (block_slices * (g - 1)) + 1 in
  let st = Random.State.make [| seed |] in
  let x =
    Support.on b
      (A.of_array D.Float32 [| rows; n |]
         (Array.init (rows * n) (fun _ -> Random.State.float st 2. -. 1.)))
  in
  let shape = Iarray.of_list [ rows; n ] in
  S.at_budgets (fun () ->
      let values = A.create b.device D.Float32 shape
      and positions = A.create b.device D.Int64 shape in
      match Nx_metal.sort ~axis:1 ~descending:false ~values ~positions x with
      | A.Done ->
          [|
            Support.elements (A.Any values); Support.elements (A.Any positions);
          |]
      | r -> failf "nx.metal answered %a" Nx_array_support.pp_answer r)

let block_waves =
  Gen.pair
    (Gen.of_list ~pp:Format.pp_print_int
       Plan.[ fewest_cores - 1; fewest_cores; fewest_cores + 1 ])
    Gen.int

(* A combining kernel's group combines a slice where the slice's last unit lies
   in its launch, and any of the launch's groups may be the one, so plan.mli's
   [lones] of the launch's cost is at least the slices whose last unit it holds:
   a core may run all of their combiners. *)
let law_combiners c =
  with_bounds c @@ fun () ->
  let shape = Array.append c.slices [| c.n |] in
  let axis = Array.length c.slices in
  match plan_of ~force:c.force ~axis ~keep:c.keep c.dt shape with
  | Error A.Declined | Ok None -> assume false
  | Error a -> failf "%a" Nx_array_support.pp_answer a
  | Ok (Some p) ->
      let word (l : Plan.launch) i =
        Int64.to_int (Bytes.get_int64_le l.words (8 * i))
      in
      let combining = [ "sort_hist"; "sort_count"; "sort_round" ] in
      let combines name =
        List.exists (fun prefix -> String.starts_with ~prefix name) combining
      in
      Array.iter
        (fun (l : Plan.launch) ->
          let name = K.name l.kernel in
          if combines name then begin
            let units = word l K.sort_units in
            let first = word l K.sort_first and stop = word l K.sort_end in
            let slices = (stop / units) - (first / units) in
            let groups, _, _ = l.groups in
            List.iter
              (fun prefix -> cover prefix (String.starts_with ~prefix name))
              combining;
            cover "several combiners on a core"
              (slices > 1 && groups >= Plan.cores (Nx_metal.gpu (S.device ())));
            cover "a launch from within a slice" (first mod units <> 0);
            at_least ~msg:name int ~than:slices l.cost.lones
          end)
        (Plan.unroll p.runs)

let gpu name f =
  test name (fun () ->
      ignore (backend ());
      f ())

(* Every cover of the split, mask, sub-byte and numbering laws, so that each run
   reaches each of them. *)
let split_examples =
  let split ?(fresh = false) ?force ?keep ~count ~budget n =
    {
      (example ?force ?keep ~slices:[| count |] n) with
      budget = Some budget;
      fresh;
    }
  in
  [
    split ~force:Block ~count:400 ~budget:1. ~fresh:true 4096;
    split ~count:61 ~keep:1024 ~budget:1. 40000;
    split ~count:47 ~keep:700 ~budget:1. 35000;
    split ~count:33 ~keep:1 ~budget:1. 20000;
    split ~force:Radix ~count:1 ~budget:1. 400000;
    split ~force:Radix ~count:4 ~budget:1. 300000;
    split ~count:64 ~budget:1. 6000;
    split ~force:Merge ~count:40 ~budget:1. 30000;
    split ~force:Merge ~fresh:true ~count:33 ~keep:5000 ~budget:1. 20000;
  ]

let merge_examples =
  let m ?dt ?slices ?outer ?plan ?keep ?descending ?draw n =
    example ?dt ?slices ?outer ?plan ?keep ?descending ?draw ~force:Merge n
  in
  [
    m ~keep:1 1024;
    m ~slices:[| 2 |] 2049;
    m 4097;
    m ~slices:[| 2 |] 8192;
    m 8193;
    m 65537;
    m ~keep:1025 10000;
    m ~keep:4096 10000;
    m ~keep:4097 10000;
    m ~descending:true ~draw:Few 9000;
    m ~draw:Equal 9000;
    m ~dt:(D.Any D.Uint8) 5000;
    m ~dt:(D.Any D.Int4) 9000;
    m ~dt:(D.Any D.Int64) 5000;
    m ~dt:(D.Any D.Complex128) 3000;
    m ~slices:[| 8 |] ~outer:true ~plan:Transposed 5000;
    m ~slices:[| 8 |] ~outer:true ~plan:Strided 5000;
    { (m 6000) with fresh = true };
  ]

let mask_examples =
  List.map
    (fun (dt, wide) ->
      {
        (example ~dt ~slices:[| 3 |] ~draw:Mixed ~wide ~force:Radix 9000) with
        keep = 9000;
      })
    [ (D.Any D.Int16, 32); (D.Any D.Int32, 32); (D.Any D.Int64, 12) ]

let mid_examples =
  let mid ?keep ?force dt n ~first ~lead ~tail x_at =
    { c = example ?keep ?force ~dt ~slices:[| 3 |] n; first; lead; tail; x_at }
  in
  let fp4 = D.Any D.Float4_e2m1fn in
  [
    mid (D.Any D.Uint4) 100 ~first:1 ~lead:1 ~tail:0 After;
    mid (D.Any D.Uint4) 100 ~first:0 ~lead:0 ~tail:1 After;
    mid (D.Any D.Bit) 100 ~first:2 ~lead:3 ~tail:0 Before;
    mid (D.Any D.Bit) ~keep:100 5000 ~first:2 ~lead:3 ~tail:0 After;
    mid (D.Any D.Int4) ~keep:10 5000 ~first:1 ~lead:0 ~tail:0 Before;
    mid (D.Any D.Int4) ~force:Radix 5000 ~first:3 ~lead:0 ~tail:0 After;
    mid fp4 ~force:Radix 5000 ~first:2 ~lead:5 ~tail:2 Before;
    mid fp4 ~force:Merge 5000 ~first:1 ~lead:5 ~tail:2 Apart;
    mid (D.Any D.Uint4) ~force:Merge 5000 ~first:1 ~lead:1 ~tail:0 After;
  ]

let numbering_examples =
  [
    {
      rows = 80000;
      w = 4;
      distinct = 50;
      nparts = 256;
      nwide = 32;
      nbudget = Some 1.;
      nseed = 1;
    };
    {
      rows = 5000;
      w = 1;
      distinct = 7;
      nparts = 256;
      nwide = 12;
      nbudget = None;
      nseed = 2;
    };
  ]

let () =
  exit
    (Windtrap.run "nx.metal sorts"
       [
         group "sorts"
           [
             prop "each path gives nx.cpu's bits in the launches stated"
               ~examples cases (fun c ->
                 ignore (backend ());
                 law_sorts c);
             prop ~count:60 ~examples:merge_examples
               "runs and merges give nx.cpu's bits in the launches stated"
               merge_cases (fun c ->
                 ignore (backend ());
                 law_merges c);
             prop ~count:20 ~examples:split_examples
               "split launches give nx.cpu's bits" splits (fun c ->
                 ignore (backend ());
                 law_splits c);
             prop ~count:60
               "a sort that copies its slices first, under any budget, sorts \
                or declines, and never raises"
               staged (fun c ->
                 ignore (backend ());
                 law_staged c);
             prop ~count:15 ~examples:split_examples
               "split launches cut into parts at every launch give nx.cpu's \
                bits"
               splits (fun c ->
                 ignore (backend ());
                 S.parted ~launches:1 (fun () -> law_splits ~parted:true c));
             prop ~count:15 ~examples:split_examples
               "a sort past a part's seconds runs in parts with nx.cpu's bits"
               splits (fun c ->
                 ignore (backend ());
                 S.parted ~seconds:(2. *. Plan.dispatch) (fun () ->
                     law_splits ~parted:true c));
             prop ~count:60 ~examples:split_examples
               "a combining launch charges each slice it may combine" splits
               law_combiners;
             prop
               "a block sort of a wave of groups runs at each budget its \
                groups fit, with its bits"
               block_waves law_block_wave;
             prop ~count:40 ~examples:mask_examples
               "slices of different passes give nx.cpu's bits" masks (fun c ->
                 ignore (backend ());
                 law_masks c);
             prop ~count:100 ~examples:mid_examples
               "sub-byte values at any bit give nx.cpu's bits and keep the \
                others"
               mids (fun m ->
                 ignore (backend ());
                 law_mid m);
             prop ~count:60 ~examples:overlap_examples
               "values or positions over x's bytes give nx.cpu's bits" overlaps
               (fun o ->
                 ignore (backend ());
                 law_overlaps o);
             gpu "more than 8 kept axes give nx.cpu's bits" test_deep;
             test "the hidden bounds refuse what they don't hold" test_bounds;
             test
               "plans to 2^31 elements keep the launches and workspace stated"
               test_long_plans;
             test "sorts whose paths' times come near take the paths stated"
               test_choice_plans;
             test "a sort the rule's way does not plan takes another"
               test_rule_fallback;
           ];
         group "order"
           [
             prop ~count:60 ~examples:order_examples
               "an order sorts each slice stably in the passes its bits take"
               orders law_order;
             test "an order past a launch's budget or of bits past 32 raises"
               test_order_refusals;
             test "orders to 2^32 keys plan the launches and workspace stated"
               test_order_plans;
           ];
         group "entries"
           [
             prop ~count:80 ~examples:entry_examples
               "entries sort stably with their positions and payload, counted \
                on the host or the device"
               entry_cases law_entries;
             test "entries plan the launches stated" test_entry_plans;
             test "entries refuse a negative count, no target and narrow keys"
               test_entry_refusals;
           ];
         group "numbering"
           [
             prop ~count:60 ~examples:numbering_examples
               "rows number as nx.cpu numbers them" numberings law_numbers;
             gpu "more than 8 columns take a submission of their own"
               test_unique_columns;
           ];
       ])
