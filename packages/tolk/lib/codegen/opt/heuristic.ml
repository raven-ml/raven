(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape
open Heuristic_common
open Heuristic_host

(* The product of [k]'s sizes at [axes], its known part at most [max_int]: a
   kernel that runs loops in turn, as a loop of lanes' copies of its carries,
   holds axes whose sizes multiply past an int. A product capped so is a lower
   bound of the true one. Its callers compare it with bounds far below
   [max_int], or compute with it over Global, Local or Warp axes, whose product
   [global_max] keeps far below it. *)
let prod_at k axes =
  let known, sym =
    List.partition_map
      (function Int n -> Either.Left n | Sym u -> Either.Right u)
      (List.map (shape_at k) axes)
  in
  let z =
    List.fold_left (fun z n -> Bigint.mul z (Bigint.of_int n)) Bigint.one known
  in
  let n = if Bigint.fits_int z then Bigint.to_int z else max_int in
  List.fold_left (fun p u -> Sint.(p * Sym u)) (Int n) sym

let first_dividing r sizes =
  List.find_opt
    (fun sz -> Option.is_some (divides (nth r 0) (Bigint.of_int sz)))
    sizes

let last l = List.nth l (List.length l - 1)

let index_of x l =
  let rec go i = function
    | [] -> invalid_arg "the node is not an axis of the kernel"
    | y :: _ when y == x -> i
    | _ :: r -> go (i + 1) r
  in
  go 0 l

(* The size of the range [r], if a literal states it. *)
let known_bound r = int_literal (nth r 0)

(* The trips of the range [r], if a literal states them and they fit an
   [int]. *)
let trips r =
  match known_bound r with
  | Some n when Bigint.fits_int n -> Some (Bigint.to_int n)
  | _ -> None

(* The range of [k] that is [r], or what a split left of it. *)
let rest_of k r = List.find_opt (fun u -> axis_id u = axis_id r) (K.rngs k)

(* The axis of [r], or of what replaced it when a split made it shorter. *)
let axis_of k r =
  match rest_of k r with
  | Some u -> index_of u (K.rngs k)
  | None -> invalid_arg "the range is not an axis of the kernel"

(* The size of [k]'s axis [r], if known. *)
let known_at k r = known_size (shape_at k (axis_of k r))
let divisible_at k r n = divisible (shape_at k (axis_of k r)) n

(* The rows of the range [m] that read one value of an operand of [k]'s product:
   the gcd of the runs of the operands that read [m] only as [m / d], as a
   block's rows read their owner's matrix at [owner[r / c]], or 1 where none
   does. *)
let owner_run k m =
  match K.reduceop k with
  | None -> 1
  | Some red ->
      let strip u = if op u = Op.Cast then nth u 0 else u in
      let p = strip (nth red 0) in
      let p = if op p = Op.Where then strip (nth p 1) else p in
      let add g o =
        let d = run o m in
        if Bigint.(gt d one) then gcd g (Bigint.to_int d) else g
      in
      if op p <> Op.Mul then 1 else max 1 (List.fold_left add 0 (src p))

(* The upcasts a tensor core's rows and columns try, the first that divides its
   range taken. *)
let core_upcasts = [ 5; 4; 3; 2 ]

(* The core's M upcast [u] of [k]'s range [m], which the core split into [rest]
   and its tile: [u], or where a warp of [u] tiles would cross runs of rows
   ({!owner_run}), the first of {!core_upcasts} dividing [rest] that keeps a
   warp within one run, if one does. A warp whose rows cross runs loads a tile
   of each run's value: over blocks of 64 rows each multiplying its expert's
   matrix, an upcast of 5 makes warps of 80 rows across two blocks, and 4 warps
   of 64 within one. *)
let within_run k m rest u =
  match (known_bound m, known_bound rest) with
  (* The tile is exact where the core did not pad M. *)
  | Some a, Some b when Bigint.(gt b zero && equal (rem a b) zero) ->
      let tile = Bigint.(to_int (div a b)) and owned = owner_run k m in
      let fits v = owned mod (tile * v) = 0 in
      let divides v = Option.is_some (first_dividing rest [ v ]) in
      if fits u then u
      else
        Option.value ~default:u
          (List.find_opt (fun v -> fits v && divides v) core_upcasts)
  | _ -> u

(* The bytes of the widest load a GPU renderer merges a thread's adjacent values
   into. *)
let vector_bytes = 16

(* Each reduce axis of [k] of [n] values that an operand reads at unit stride
   and the range [own] a tensor core of [tk], [k] with the core applied, takes
   at stride [n], [n] of its values fitting one load of [vector_bytes], is
   unrolled whole in [tk]: the operand reads the two as one run, and the values
   a thread's fragment holds along the core's range become adjacent. A decoded
   4-bit operand splits the reduce into bytes and a byte's two codes, read by
   the other operand at [2 b + c]: the core takes the bytes, and the codes
   unrolled make one load where two trips read the values two apart. A refused
   split is skipped. *)
let unroll_beside k tk own =
  let beside core a r =
    match known_bound r with
    | Some n ->
        let at r = stride r (idx a) in
        let bytes = Bigint.(mul n (of_int (Dtype.itemsize (dtype a)))) in
        axis_id r <> axis_id core
        && Option.equal Bigint.equal (at r) (Some Bigint.one)
        && Option.equal Bigint.equal (at core) (Some n)
        && Bigint.(leq bytes (of_int vector_bytes))
    | None -> false
  in
  let unroll r =
    match rest_of tk r with
    | Some u ->
        let axis = index_of u (K.rngs tk) in
        if List.mem axis (K.upcastable_dims ~reduce:true tk) then
          ignore (try_split tk axis 0 Opt.Upcast)
    | None -> ()
  in
  match rest_of k own with
  | None -> ()
  | Some core ->
      let loads =
        List.filter (fun u -> op u = Op.Index) (toposort ~calls:Skip (K.ast k))
      in
      let reduces = ranges_of ~reduce:true k [ Weak ] in
      List.iter
        (fun r -> if List.exists (fun a -> beside core a r) loads then unroll r)
        reduces

(* The accesses of [k]'s contraction's product. A load after the reduce, as a
   bias, shares no element of the product. *)
let operands k =
  match contraction k with Some (m, _) -> accesses m | None -> []

(* The operands of [k]'s contraction decoded from integers
   ({!Stage.decoded}). *)
let decoded_operands k =
  match contraction k with
  | Some (m, _) -> List.filter Stage.decoded [ nth m 0; nth m 1 ]
  | None -> []

(* Padded tensor cores

   A core multiplies tiles of its [N], [M] and [K]. An extent its tile does not
   divide is padded to one it does ({!Opt.Tc} at the level [2]), each padded
   step multiplying zeros, as a packed panel is zero-padded so that one kernel
   serves every size (Van Zee and van de Geijn, "BLIS", ACM TOMS, §5.1.1). The
   padding is work the core does for no output: a core takes a product whose
   padded volume is at most [core_waste] times its own; a staged core's pad of N
   or M to its tile ({!Stage.tile}) is not counted, nor a pad of N or M past
   [upcast_max] that a decoded operand does not read: its outputs share each
   value the operand decodes, so the pad adds no decode and no byte of the
   operand, and only {!Opt.Padto}'s own bound holds it. The bound is chosen, not
   fitted. On an RTX 5000 Ada, bfloat16 products of 65536 rows by K by 512,
   whose float32 output bounds their time, took 0.97-0.98 of the unpadded
   kernel's time at K = 72 to 20, 1.11 to 1.6 times the work, and gpt-oss-20b's
   query projection at 68 and 100 tokens, its M padded 1.18 and 1.12 times, a
   fifth and a tenth. A padded core can still lose: with an exp after it, K = 72
   padded to 80 ran 1.22 to 1.28 times main's SIMT kernel, as the core unpadded
   at K = 80 runs, so the loss is the core's at five K tiles, not the padding's.
   The bound admits the padding a model's widths and token counts need, a head
   of 129 among them, and stops short of the narrow axes whose padding is most
   of the work. *)
let core_waste = (6, 5)

(* Whether [n] padded to a multiple of [m] is within [waste] of it. *)
let pads_within ~waste:(num, den) n m = (n + m - 1) / m * m * den <= n * num

(* Whether the axis [axis] of [k], which [m] does not divide, pads to a multiple
   of [m] within [waste] of its size. *)
let pads_by ~waste k axis m =
  match known_size (shape_at k axis) with
  | Some n when Bigint.fits_int n ->
      let n = Bigint.to_int n in
      n mod m <> 0 && pads_within ~waste n m
  | _ -> false

(* {!pads_by}, where Postrange takes the pad. *)
let pads_to ~waste k axis m =
  pads_by ~waste k axis m
  && Result.is_ok (K.apply_opt (K.copy k) (Opt.Padto { axis; amount = m }))

(* Whether [m] divides the axis [axis] of [k], or would once padded
   ({!pads_to}). *)
let divides_padded ?(waste = core_waste) k axis m =
  divisible (shape_at k axis) m || pads_to ~waste k axis m

(* {!divides_padded}, with [axis] padded by a masked tail where [m] does not
   divide it. *)
let pad k axis m =
  divisible (shape_at k axis) m
  || pads_by ~waste:core_waste k axis m
     && Result.is_ok (K.apply_opt k (Opt.Padto { axis; amount = m }))

(* Whether the axis [axis] of [k] split by [m], padded to a multiple of it where
   [m] does not divide it, by however much that adds. A pad whose split is
   refused would only lengthen the axis, so both are tried on a copy. *)
let split_padded k axis m target =
  let padded k =
    Result.is_ok (K.apply_opt k (Opt.Padto { axis; amount = m }))
    && try_split k axis m target
  in
  if divisible (shape_at k axis) m then try_split k axis m target
  else padded (K.copy k) && padded k

(* Whether a core of [dims] [(n, m, k)] takes extents [(a, b, c)] along them:
   padded, within [core_waste] of their volume. *)
let core_takes (n, m, k) (a, b, c) =
  let up x d = Float.of_int ((x + d - 1) / d * d) and float = Float.of_int in
  let num, den = core_waste in
  float den *. up a n *. up b m *. up c k
  <= float num *. float a *. float b *. float c

(* Whether a core's pad of an axis of [extent] is left out of its bound
   ({!core_waste}): [decoded], the operands decoded from integers, hold one at
   least, none of them reads the axis ([reads]), and [extent] is past
   [upcast_max]. *)
let pad_shared ~extent decoded ~reads =
  decoded <> [] && extent > K.upcast_max && not (List.exists reads decoded)

(* The core of [tk], [k] with a core applied. *)
let core_of tk =
  List.find_map
    (fun u -> match arg u with Wmma w -> Some w | _ -> None)
    (toposort ~calls:Skip (K.ast tk))
  |> Option.get

(* Whether the core of [tk], [k] with the core applied on the axes [rngs] (its
   N, M and K as it leaves them), takes their extents in [k] ({!core_takes}). An
   extent of N or M past [upcast_max] that [k]'s decoded operand does not read
   counts as its pad: 17 rows by an MXFP4 matrix pad to 32 on CUDA's core and
   decode each value once, where a stream of 2 passes decodes it twice. *)
let padded_within k tk rngs =
  let axis i = rest_of k rngs.(i) in
  let extent i = Option.bind (axis i) trips in
  let decoded = decoded_operands k in
  (* Each decoded operand's values are shared along the axis, which none
     reads. *)
  let shares i =
    match (axis i, extent i) with
    | Some r, Some e ->
        pad_shared ~extent:e decoded ~reads:(fun w -> Nodes.mem r (ranges w))
    | _ -> false
  in
  let up x d = (x + d - 1) / d * d in
  match (extent 0, extent 1, extent 2) with
  | Some a, Some b, Some c ->
      let w = core_of tk in
      let n, m, _ = w.dims in
      let a = if shares 0 then up a n else a in
      let b = if shares 1 then up b m else b in
      core_takes w.dims (a, b, c)
  | _ -> true

(* The staged core's splits ({!Stage.tile}), applied to [tk], [k] with the core
   applied, whose core made the axes [rngs] (N, M and K), if the core is staged:
   [split i size target] splits the axis [rngs.(i)]. Whether the core has two
   stages and a known count of workgroups, or [None] where the core is not
   staged. A warp's rows, and a workgroup's, stay within a run of rows that read
   one value of an operand ({!within_run}). *)
let staged_tile ~core_threads k tk rngs split =
  let w = core_of tk in
  let size i = Option.value ~default:0 (trips rngs.(i)) in
  let workgroups =
    match prod_at tk (K.axes_of tk [ Global ]) with
    | Int g -> Some g
    | Sym _ -> None
  in
  let rows = rest_of k rngs.(1) in
  let sm = size 1 in
  (* Whether [u] of the core's tiles of rows stay within a run of rows that read
     one value of an operand ({!owner_run}), where the core did not pad M. *)
  let in_run u =
    match rows with
    | None -> true
    | Some r -> (
        let owned = owner_run k r in
        match known_bound r with
        | _ when owned = 1 -> true
        | Some a when sm > 0 && Bigint.(equal (rem a (of_int sm)) zero) ->
            owned mod (Bigint.to_int a / sm * u) = 0
        | _ -> false)
  in
  match
    Stage.tile (K.ren tk) (K.ast tk) w ~core_threads ~workgroups
      ~sizes:(size 0, sm, size 2)
      ~axes:(rngs.(0), rngs.(1), rngs.(2))
      ~in_run
  with
  | None -> None
  | Some (opts, two_stages) ->
      let pads, splits =
        List.partition_map
          (function
            | Opt.Padto { axis; amount } -> Either.Left (axis, amount)
            | Opt.Split { axis; amount; target; _ } ->
                Either.Right (axis, amount, target)
            | _ -> invalid_arg "a staged tile is splits and pads")
          opts
      in
      (* [rngs.(i)] of [t] padded to a multiple of [amount], where [t] has it as
         an axis, a range of one trip the core left being none, and
         {!Opt.t.Padto} takes it. *)
      let pad t (i, amount) =
        match List.find_index (fun r -> r == rngs.(i)) (K.rngs t) with
        | None -> None
        | Some axis -> (
            match K.apply_opt t (Opt.Padto { axis; amount }) with
            | Ok [ r ] -> Some r
            | _ -> None)
      in
      (* The pads come before the splits, each tried on a copy before any
         applies, so that one refused, as past PADTO's 4x or on no axis, leaves
         the core unstaged and no axis padded. *)
      let trial = K.copy tk in
      if List.for_all (fun p -> Option.is_some (pad trial p)) pads then begin
        List.iter (fun ((i, _) as p) -> rngs.(i) <- Option.get (pad tk p)) pads;
        List.iter (fun (i, amount, target) -> split i amount target) splits;
        Some two_stages
      end
      else None

(* Partial forms

   A decoded operand whose values carry a scale a block, as Q8_0's blocks of 32
   int8 codes and their scale, makes its product a sum over the blocks of each
   block's scaled sum, [Σ_b d_b Σ_v x_v q_v]: a core takes a block's values, and
   the blocks are a reduce range outside the core's [K]. Each trip of the blocks
   waits on its own loads, so a trip takes its block's values whole, as a reduce
   of at most [unroll_whole] values unrolls whole where no core takes it. On an
   RTX 5000 Ada, gpt-oss-20b's query, key and value projection of 64 tokens by
   5120 over 2880 in Q8_0 took 131 us a layer at two trips a block, and 70 at
   one. *)

(* [tk], [k] with an unstaged core applied whose [K] is the range [own] of
   [steps] steps a trip, with its partial form's trip: [own]'s values whole
   where they are at most [unroll_whole]. *)
let partial_trip k tk (w : wmma) ~steps own =
  let beside () =
    List.filter
      (fun a -> axis_id (List.nth (K.rngs tk) a) <> axis_id own)
      (K.upcastable_dims ~reduce:true tk)
  in
  let _, _, kd = w.dims in
  let whole () =
    match List.find_index (fun r -> r == own) (K.rngs tk) with
    | Some a when List.mem a (K.upcastable_dims ~reduce:true tk) -> (
        match trips own with
        | Some t when t * steps * kd <= unroll_whole ->
            try_split tk a 0 Opt.Upcast
        | _ -> false)
    | _ -> false
  in
  if decoded_operands k <> [] && beside () <> [] then ignore (whole ())

(* first try the tensor cores *)
let tensor_cores ~core_threads k =
  (* The core on [axis] at [tc_opt], with the splits that follow it. *)
  let core tc_opt axis =
    let tk = K.copy k in
    match
      K.apply_opt tk (Opt.Tc { axis; tc_select = -1; tc_opt; use_tc = 1 })
    with
    | Error _ -> None
    | Ok rngs when not (padded_within k tk (Array.of_list rngs)) -> None
    | Ok rngs ->
        let rngs = Array.of_list rngs in
        let split i size target =
          let axis = index_of rngs.(i) (K.rngs tk) in
          rngs.(i) <- List.hd (split tk axis size target)
        in
        (* A split of [i] by the first of [sizes] that divides it, when [keep]
           holds of that size. *)
        let upcast ~keep i sizes target =
          match first_dividing rngs.(i) sizes with
          | Some size when keep size -> split i size target
          | _ -> ()
        in
        (* Whether [n] workgroups are left once a split by [size] divides them,
           or their count is not known. *)
        let leaves n size =
          Sint.resolve ~default:true
            Sint.(prod_at tk (K.axes_of tk [ Global ]) >= Int size * Int n)
        in
        (* M's upcast, kept within a run of rows that read one value of an
           operand. *)
        let upcast_m ~keep =
          match first_dividing rngs.(1) core_upcasts with
          | Some size when keep size ->
              let size =
                match rest_of k rngs.(1) with
                | Some m -> within_run k m rngs.(1) size
                | None -> size
              in
              split 1 size Opt.Upcast
          | _ -> ()
        in
        let unstaged () =
          (* attempt to upcast M, N, local N. Each gives a workgroup more of the
             outputs and the kernel fewer workgroups, which pays only while the
             kernel keeps [core_threads] threads: the core's warp axis is its
             threads. CUDA's core makes a product of 64 by 64 outputs over 1024
             32 workgroups of a warp, which its upcasts would leave one, three
             times slower. *)
          let threads = prod_at tk (K.axes_of tk [ Warp ]) in
          let floor =
            match threads with Int n -> core_threads / n | Sym _ -> 0
          in
          let keep = leaves floor in
          upcast_m ~keep;
          upcast ~keep 0 core_upcasts Opt.Upcast;
          (* N's local split, by the largest of 4 and 2 that divides it and
             leaves [local_workgroups]. *)
          let local size =
            Option.is_some (first_dividing rngs.(0) [ size ])
            && leaves (K.ren k).local_workgroups size
          in
          Option.iter
            (fun size -> split 0 size Opt.Local)
            (List.find_opt local [ 4; 2 ]);
          unroll_beside k tk rngs.(2);
          (* Each row staging copies a trip covers a sector ({!Stage.steps}). *)
          let steps = Stage.steps (K.ren tk) (K.ast tk) ~k:rngs.(2) in
          if steps > 1 then split 2 steps Opt.Upcast;
          partial_trip k tk (core_of tk) ~steps rngs.(2);
          false
        in
        let two_stages =
          match staged_tile ~core_threads k tk rngs split with
          | Some two_stages -> two_stages
          | None -> unstaged ()
        in
        Some (tk, two_stages)
  in
  (* Every candidate axis is tried unpadded, at level 0, before any is padded,
     at level 2: a kernel some axis's core divides pads nothing. *)
  List.find_map (fun l -> List.find_map (core l) [ 0; 1; 2 ]) [ 0; 2 ]

(*= Streamed contractions

   A contraction sums the products of two operands. Each element of an operand
   feeds as many outputs as the outputs that read it, its reuse [R]: the product
   of the sizes of the output ranges the operand does not read, times [d] for
   each it reads only as [r / d]. One token's projection reuses its matrix once,
   twelve tokens' twelve times, a matrix read through a gather by each row once,
   and a matrix that blocks of 2 rows share twice:

     row     0  1 | 2  3 | 4  5        W[owner[row / 2]]
     owner   e0   | e3   | e1          R = 2

   With little reuse a contraction runs as fast as memory feeds it its operand
   of least reuse, [W]: each element of [W] is loaded once for its [R] outputs,
   adjacent threads read adjacent elements, and each thread keeps several loads
   in flight. Its unit-stride range decides the layout:

     rows along the reduce, W[n, k]       columns along an output, W[k, n]

     lanes   k ->                         lanes   n ->
     t0 t1 .. t31 t0 t1 .. t31 ...        t0 t1 .. t31   (2 columns each)
     a row's [lanes] threads read it      the reduce splits into threads
     in turn, [rows] rows a workgroup     until [stream_threads] threads
     or a thread, unrolled by up to       run; with few outputs a workgroup
     [in_flight]                          takes as few as [sector_lanes]
                                          across

   and its reuse ranges are upcast, so that a thread holds the outputs that
   share each element it loads. *)

(* The threads of [k]'s SIMD group ({!Renderer.t.simd_threads}). *)
let lanes k = (K.ren k).simd_threads

(* The SIMD groups of a workgroup without reuse, split between its rows and a
   row's reduce ({!row_groups}), or the rows of a thread's registers with it,
   where each row reuses the other operand's loads. *)
let rows = 4

(* The outputs of a thread in the columns layout. *)
let columns = 2

(* The fewest threads across a row in the columns layout: 8 threads of 2
   bfloat16 columns read a 32-byte sector, memory's unit of transfer. *)
let sector_lanes = 8

(* The loads of its row a thread keeps in flight, at most, and with rows held,
   each of which multiplies them. More is slower: an MXFP4 matrix of 16384 by
   16384 unrolled by 16 took 364 to 376 us where 8 took 317 to 331. *)
let in_flight = 8
let in_flight_held = 4

(* The bytes of a line of a GPU's first-level cache, which serves a SIMD group's
   load a line at a time. *)
let line_bytes = 128

(* The reuse at most that streams. Within one pass over the operand a stream and
   a core each read it once, and the stream's lanes along the reduce mostly run
   faster than a core's tiles and than the general rules: a bfloat16 matrix of
   2880 by 4096 multiplies 8 rows in 50 us streamed and 59 on a core, 16 rows in
   60 and 70, though one of 16384 by 4096 multiplies 16 in 281 and 257. Past
   [upcast_max] a thread no longer holds every row, so the operand is read in
   [ceil (R / upcast_max)] passes: the time follows the passes, 519 us for 16
   rows forced to 2 passes and 540 for 32 rows in 2. More rows a thread do not
   help: 32 rows in one pass take 607 us. A core of two stages takes such a
   kernel first ([core_first]), whatever its threads: on sm_89, its plan spread
   over the units, 32 rows of a matrix of 2048 by 4096 take 36 us on it and 61
   streamed, gpt-oss's router of 512 tokens 12 and 25. Any core of a decoded
   operand comes first at any reuse past 1. Past [upcast_max] it decodes each
   value once where the stream decodes it in each pass. Up to [upcast_max] both
   decode it once, and the stream also issues each row's multiply-add of it on
   its lanes, where the core issues them in its instruction: on an RTX 5000 Ada
   an MXFP4 matrix of 16384 by 16384 multiplies 16 bfloat16 rows in 735 us
   streamed and 393 on a core, a Q8_0 one in 768 and 679. Such a core holds the
   rows within the bound on its padding ([padded_within]): 12 rows, which pad
   CUDA's 16 by 4/3, stream, and so do 7 and 8 where the core's candidates put
   them on M. A gate of [upcast_max] would give the others a slower layout:
   gpt-oss's router of 48 tokens takes 23 us streamed and 38 on a core no plan
   stages, and 28 rows of the larger matrix 526 and 1693 on the general rules.
   Past 32 a float32 operand streamed loses to the general rules' tiles, read
   once a pass where they share each load: at 64 rows 2107 to 2171 us against
   1909 to 1987, a 1024-cube product 1054 against 398 us; bfloat16's 64 rows
   take 433 us on a core. *)
let stream_first = 32

(* The reuse past which a core comes before a stream of an operand
   ([core_first]): 1 where [decoded], the operand decoded from integers,
   [upcast_max] where [staged], the core of two stages, [stream_first]
   otherwise. *)
let core_from ~decoded ~staged =
  if decoded then 1 else if staged then K.upcast_max else stream_first

(* The largest power of two at most [cap] that divides [r]'s size. *)
let rec pow2_dividing r cap =
  if cap <= 1 then 1
  else if Option.is_some (divides (nth r 0) (Bigint.of_int cap)) then cap
  else pow2_dividing r (cap / 2)

(* The largest divisor of [r]'s size that is at most [n]. *)
let rec divisor_at_most r n =
  if n <= 1 then 1
  else if Option.is_some (divides (nth r 0) (Bigint.of_int n)) then n
  else divisor_at_most r (n - 1)

(* The least power of two at least [n]. *)
let pow2_above n =
  let rec go p = if p >= n then p else go (2 * p) in
  go 1

(* The reuse of [o] along each output range of [k]: [(g, f)] for each range [g]
   that [f > 1] outputs share an element of [o] along, or [None] if the size of
   a range [o] does not read is not known. *)
let reuse_ranges k o =
  let along g =
    if Nodes.mem g (ranges o) then Some (run o g) else known_at k g
  in
  List.fold_left
    (fun acc g ->
      match (acc, along g) with
      | Some acc, Some f when Bigint.(gt f one) -> Some ((g, f) :: acc)
      | Some acc, Some _ -> Some acc
      | _ -> None)
    (Some []) (ranges_of k [ Global ])
  |> Option.map List.rev

let reuse k o =
  Option.map
    (List.fold_left (fun r (_, f) -> Bigint.mul r f) Bigint.one)
    (reuse_ranges k o)

(* The terms of [a]'s index that are ranges: those of unit stride. *)
let units a = List.filter (fun t -> op t = Op.Range) (split_uop (idx a) Op.Add)

(* The main access of [w]: the one with a range of unit stride whose terms span
   the most bytes along the contracted ranges, the matrix's codes or values
   beside the scales and tables a decoding reads, whose indices hold the
   contracted ranges divided or through a code. *)
let main_access k w =
  let red = contracted k in
  let terms a = split_uop (idx a) Op.Add in
  let bytes a =
    List.fold_left
      (fun n t ->
        match stride t (idx a) with
        | _ when not (List.memq t red) -> n
        | Some _ ->
            Bigint.mul n (Option.value ~default:Bigint.one (known_at k t))
        | None -> n)
      (Bigint.of_int (Dtype.itemsize (dtype a)))
      (List.map (fun t -> if op t = Op.Mul then nth t 0 else t) (terms a))
  in
  List.fold_left
    (fun best a ->
      match best with
      | Some b when Bigint.(geq (bytes b) (bytes a)) -> best
      | _ -> Some a)
    None
    (List.filter (fun a -> units a <> []) (accesses w))

(* What [w] is laid out along: [`Rows (u, a)] when the range of unit stride of
   its main access [a] is the contracted range [u], [`Columns g] when it is the
   output range [g]. *)
let layout k w =
  match main_access k w with
  | None -> None
  | Some a -> (
      let units = units a in
      match List.find_opt (fun r -> List.memq r units) (contracted k) with
      | Some u -> Some (`Rows (u, a))
      | None ->
          Option.map
            (fun g -> `Columns g)
            (List.find_opt
               (fun g -> List.memq g units)
               (ranges_of k [ Global ])))

(* Whether the first of a product's two operands streams, where [c] compares its
   reuse with the second's and [along] says which of them are laid out along the
   reduce: the one of least reuse, and of two of equal reuse the one laid out
   along the reduce, the first where both or neither are. *)
let first_streams c ~along:(rows_a, rows_b) =
  c < 0 || (c = 0 && (rows_a || not rows_b))

(* The streamed operand [w] of [k]'s summed product, the other operand and [w]'s
   reuse ({!first_streams}). *)
let streamed k =
  match contraction k with
  | Some (m, _) -> (
      let a = nth m 0 and b = nth m 1 in
      let rows_first o =
        match layout k o with Some (`Rows _) -> true | _ -> false
      in
      match (reuse k a, reuse k b) with
      | Some ra, Some rb ->
          if
            first_streams (Bigint.compare ra rb)
              ~along:(rows_first a, rows_first b)
          then Some (a, b, ra)
          else Some (b, a, rb)
      | Some ra, None -> Some (a, b, ra)
      | None, Some rb -> Some (b, a, rb)
      | None, None -> None)
  | None -> None

(* The reuse ranges are upcast by the largest divisor of their product at most
   [upcast_max], each by its share: a thread holds the outputs that share each
   element of [w] it loads. The rest stay global, each a pass over [w]. One
   range that [w] does not read takes the fewest passes, [ceil (f /
   upcast_max)], padded where its rows do not split evenly into them: 17 rows
   take 2 passes of 9, padded to 18, where the largest divisor would take 17
   passes of 1. *)
let upcast_reuse k w reuse =
  let shared = Option.value ~default:[] (reuse_ranges k w) in
  let axis = axis_of k in
  let rec most t =
    if Bigint.(equal (rem reuse (of_int t)) zero) then t else most (t - 1)
  in
  let divisors () =
    ignore
      (List.fold_left
         (fun left (g, f) ->
           let a =
             match known_size (shape_at k (axis g)) with
             | Some n -> gcd_with (gcd_with left f) n
             | None -> 1
           in
           if a > 1 then ignore (split k (axis g) a Opt.Upcast);
           left / a)
         (most K.upcast_max) shared)
  in
  match shared with
  | [ (g, f) ] when not (Nodes.mem g (ranges w)) ->
      let f = Bigint.to_int f in
      let passes = (f + K.upcast_max - 1) / K.upcast_max in
      let t = (f + passes - 1) / passes in
      let padded =
        f mod t = 0
        || Result.is_ok
             (K.apply_opt k (Opt.Padto { axis = axis g; amount = t }))
      in
      if padded then ignore (split k (axis g) t Opt.Upcast) else divisors ()
  | _ -> divisors ()

(* A workgroup's or a thread's rows are the matrix's own, which the other
   operand does not read, so they share that operand's loads. *)
let rows_candidates k w x =
  let shared = Option.value ~default:[] (reuse_ranges k w) in
  let own, others =
    List.partition
      (fun g -> not (Nodes.mem g (ranges x)))
      (List.filter
         (fun g -> Nodes.mem g (ranges w) && not (List.mem_assq g shared))
         (ranges_of k [ Global ]))
  in
  own @ others

(* The reduce range of the next stride of the access [a] in [k]: the lanes
   continue onto it when they take [a]'s range of unit stride whole, and the
   loads in flight come from it. *)
let next_range k a =
  let i = idx a in
  List.filter_map
    (fun r ->
      match stride r i with
      | Some s when Bigint.(gt s one) -> Some (s, r)
      | _ -> None)
    (contracted k)
  |> List.stable_sort (fun (s, _) (t, _) -> Bigint.compare s t)
  |> List.map snd
  |> function
  | n :: _ -> Some n
  | [] -> None

(* The lanes of the rows layout on [k]: [u] splits into [threads] local threads,
   and when they take it whole and are fewer than a SIMD group's, the next range
   [next] into as many more as make one. What they leave of the reduce, if
   anything, or else the next range. *)
let split_lanes k u threads next =
  let whole =
    Option.equal Bigint.equal (known_at k u) (Some (Bigint.of_int threads))
  in
  ignore (try_split k (axis_of k u) threads Opt.Local);
  (match next with
  | Some n when whole && threads < lanes k ->
      let more = pow2_dividing n (lanes k / threads) in
      if more > 1 then ignore (try_split k (axis_of k n) more Opt.Local)
  | _ -> ());
  if whole then Option.bind next (rest_of k) else rest_of k u

(* The loads that a thread of a kernel keeps in flight where it holds one
   output, as it does of the rows layout without reuse, once the threads are
   laid out. A memory serves its bandwidth when it holds its bandwidth times its
   latency in flight (Little's law), which the renderer's [stream_threads]
   threads keep with [in_flight] loads each. A kernel of [t] fewer threads keeps
   more a thread toward that sum, [ceil (in_flight * stream_threads / t)], at
   most Postrange's bound on an unroll ([unroll_max]), which binds below 8192
   threads on sm_89: a thread that keeps fewer waits on a load's latency more
   often. A size not known keeps [in_flight]. On an RTX 5000 Ada, gpt-oss-20b's
   router at a decode step, 32 rows of 2880 bfloat16 values in 1024 threads,
   took 4.9 us a layer unrolled by 6 and 3.3 by 30. *)
let loads_in_flight (ren : Renderer.t) = function
  | Some t ->
      let all = in_flight * ren.stream_threads in
      max in_flight (min K.unroll_max ((all + t - 1) / t))
  | None -> in_flight

let row_in_flight k =
  match prod_at k (K.axes_of k [ Global; Local; Warp ]) with
  | Int t -> loads_in_flight (K.ren k) (Some t)
  | Sym _ -> loads_in_flight (K.ren k) None

(* The SIMD groups of a workgroup along a row's reduce in the rows layout, its
   rows not held, once its lanes are laid out on [k] and leave [left] of the
   reduce: the most of [rows] and [rows / 2] that divide [left] and leave each
   at least [in_flight] of it, where [left] exceeds its unroll at one SIMD group
   a row, so that the lanes would loop; else 1. The other SIMD groups take rows.

   A thread's trips over its row run in turn, each waiting out a load's latency,
   which more loads in flight a thread do not hide: more threads must hold them.
   Where one unrolled trip holds the row, a split doubles the threads and halves
   each one's loads, so the loads in flight stay and the combine of the groups'
   sums is added. On an RTX 5000 Ada, one row by a Q8_0 matrix of 260 rows of
   8192, its 256 blocks a row left by the lanes, took 11.8 us at one SIMD group
   a row and takes 6.3-6.5 at 4; one of 2048 rows of 512, its 16 blocks unrolled
   by 8 at one group, 3.68 and 3.58 at 2. One of 260 rows of 512, which one trip
   of 16 holds, took 1.57 us and 1.63 split, bfloat16 1.41 and 1.60. *)
let row_groups k left =
  let most n r =
    let rec go w =
      if w <= 1 then 1
      else if
        divisible_at k r w && Bigint.(geq (div n (of_int w)) (of_int in_flight))
      then w
      else go (w / 2)
    in
    go rows
  in
  match left with
  | None -> 1
  | Some r -> (
      match known_at k r with
      | Some n when Bigint.(gt n (of_int (divisor_at_most r (row_in_flight k))))
        ->
          most n r
      | _ -> 1)

(* How the streamed layout will take [k]'s axes, its guards held: [`Rows (u, a,
   g, threads, along)], [threads] the lanes along the contracted range [u] of
   its main access [a], [along] the SIMD groups along a row's reduce and [g] the
   range of [rows / along] rows, or [`Columns (g, k', across, wanted)] on [k'],
   a copy of [k] whose reuse is already upcast, [across] the threads across [g]
   and [wanted] the threads of the kernel; [None] when no layout's guards
   hold. *)
let streamed_layout k (w, x, reuse) =
  let held = Bigint.(gt reuse one) in
  match layout k w with
  | None -> None
  | Some (`Rows (u, a)) ->
      let threads = pow2_dividing u (lanes k) in
      if threads <= 1 then None
      else
        let along =
          if held then 1
          else
            let c = K.copy k in
            row_groups c (split_lanes c u threads (next_range c a))
        in
        Option.map
          (fun g -> `Rows (u, a, g, threads, along))
          (List.find_opt
             (fun g -> divides_padded k (axis_of k g) (rows / along))
             (rows_candidates k w x))
  | Some (`Columns g) ->
      let c = K.copy k in
      if held then upcast_reuse c w reuse;
      let wanted =
        match prod_at c (K.upcastable_dims c) with
        | Int n -> pow2_above ((K.ren c).stream_threads * columns / max n 1)
        | Sym _ -> 1
      in
      let most = (K.ren c).local_threads_max in
      let across = max sector_lanes (most / max wanted (lanes c)) in
      (* The threads and lanes across the axis each read a sector: an axis they
         do not divide pads to them within [core_waste], the ratio a core's
         padded work is bounded by, its padded columns loading nothing and
         stored nowhere: they idle a lane and move no byte. On an RTX 5000 Ada,
         TESSERA's distillation step's weight gradient of its 10-band input
         layer over 23040 tokens, 440 columns that 16 threads and lanes do not
         divide, took 1.43 ms in 330 threads of the other rules and 0.14 ms
         streamed on 448. *)
      let width = across * columns in
      if wanted > 1 && pad c (axis_of c g) width then
        Some (`Columns (g, c, across, wanted))
      else None

(* Each contracted range that no split has taken, other than the lanes' [u],
   along which [x] is read at unit stride is unrolled whole where its values
   there fit one load of [vector_bytes] and the [lanes] lanes, stepping [x] by
   its stride along [u], load across more than a line: a byte's two MXFP4 values
   multiply [x] at [2 b] and [2 b + 1], so that a loop of 2 trips has 32 lanes
   load float32 values 8 bytes apart, over two lines a load, where unrolled each
   loads both at once. On an RTX 5000 Ada 64 float32 rows of a 16384-square
   MXFP4 matrix took 4.8-5.0 ms looped and 2.7 ms unrolled; bfloat16 rows, whose
   lanes load within one line, ran up to 1.2 times slower unrolled. A refused
   split is skipped. *)
let unroll_together k x u =
  let together a t =
    let bytes = Dtype.itemsize (dtype a) in
    let span = Bigint.of_int (lanes k * bytes) in
    match (rest_of k t, stride u (idx a)) with
    | Some r, Some step
      when axis_id r <> axis_id u
           && List.mem (axis_of k r) (K.upcastable_dims ~reduce:true k)
           && Bigint.(gt (mul step span) (of_int line_bytes)) -> (
        match (known_bound t, known_at k r) with
        | Some n, Some n'
          when Bigint.(
                 equal n n' && gt n one
                 && leq (mul n (of_int bytes)) (of_int vector_bytes)) ->
            Some r
        | _ -> None)
    | _ -> None
  in
  List.iter
    (fun a ->
      List.iter
        (fun t ->
          Option.iter
            (fun r -> ignore (try_split k (axis_of k r) 0 Opt.Upcast))
            (together a t))
        (units a))
    (accesses x)

(* The splits of the rows layout, on a copy of [k]. A split that Postrange
   refuses, as a local split past the shared memory, is skipped: the kernel only
   runs on the threads it has. *)
let rows_layout k (w, x, reuse) (u, a, g, threads, along) =
  let k = K.copy k in
  let held = Bigint.(gt reuse one) in
  let next = next_range k a in
  if held then upcast_reuse k w reuse;
  let left = split_lanes k u threads next in
  let rows = rows / along in
  if rows > 1 && pad k (axis_of k g) rows then
    ignore
      (try_split k (axis_of k g) rows (if held then Opt.Upcast else Opt.Local));
  (match left with
  | Some r when along > 1 -> ignore (try_split k (axis_of k r) along Opt.Local)
  | _ -> ());
  (* what the lanes and SIMD groups leave of the reduce, if anything, or the
     next range *)
  (match Option.bind left (rest_of k) with
  | Some r ->
      let n =
        divisor_at_most r (if held then in_flight_held else row_in_flight k)
      in
      if n > 1 then ignore (try_split k (axis_of k r) n Opt.Upcast)
  | None -> ());
  unroll_together k x u;
  k

let columns_layout (g, k, across, wanted) =
  let first = List.hd (contracted k) in
  (* A workgroup holds at most the renderer's [local_threads_max] threads. Few
     outputs take fewer of them across, down to [sector_lanes], and more along
     the reduce, so that more workgroups share the outputs: 512 outputs take 32
     workgroups of 8 threads across where they took 8 of 32. *)
  ignore (split k (axis_of k g) across Opt.Local);
  ignore (split k (axis_of k g) columns Opt.Upcast);
  let most = (K.ren k).local_threads_max in
  (* The threads along the reduce sum their outputs through shared memory, a
     slot for each output of each thread: where the workgroup's memory does not
     hold the threads wanted, half as many are tried. 16 rows by 64 columns over
     2880 hold 32 outputs a thread, so 8 across by 64 along would take 64 KiB of
     CUDA's 48; 8 by 32 take 32. *)
  let rec along t =
    if t > 1 && not (try_split k (axis_of k first) t Opt.Local) then
      along (t / 2)
  in
  along (pow2_dividing first (min wanted (most / across)));
  k

(* are we grouping? (requires local shape support)

   Consecutive threads of a SIMD group read consecutive addresses where a load
   allows it, which coalesces the group's load into whole lines. The group's
   threads take consecutive indices of the reduce axis they split, of the first
   three, one that a load reads at unit stride first. Where no load reads the
   axis it takes at unit stride but one reads an output axis so, 16 threads
   first take consecutive indices of that axis, padded to a multiple of 16
   within [core_waste] of its size where 16 does not divide it, the first made
   and so the fastest, and the group's threads follow them. Threads that each
   took a run of the axis read addresses a run apart: on an RTX 5000 Ada, a
   compiled sum of 2048 rows of 8192 float32 took 72 us so and 24 us coalesced,
   a sum of 2048 columns of 16384 took 872 us so and 297 us with threads across
   the columns, and of 23040 rows of 440 bfloat16 columns, a distillation's
   gradient summed over its tokens, 130 us with a column a warp, 32 rows of it,
   and 49 us across the columns padded to 448. The bound keeps a few columns,
   which 16 threads across would gather into one workgroup, a workgroup each: 6
   to 12 columns of 32000 float32 rows took 1.6 to 1.7 times as long so. *)
let group_threads = 16

(* The fewest values an output's reduce sums for a group past 2048 outputs. A
   grouped output's 16 threads each sum a 16th of its values, then the group
   combines their 16 partials, so the group pays once each thread's share is at
   least the combine's 16 steps. *)
let group_least = group_threads * group_threads

let group k =
  let loaded k =
    let stored = stored_addresses k in
    List.filter (fun b -> not (List.memq b stored)) (K.bufs k)
  in
  let unit k axis =
    let r = List.nth (K.rngs k) axis in
    List.exists (fun b -> List.memq r (units b)) (loaded k)
  in
  let reduce_axes k =
    List.filteri (fun i _ -> i < 3) (K.axes_of ~reduce:true k [ Weak ])
  in
  (* The axis the group takes, split: of the axes a load reads at unit stride,
     then of the others, the first that splits by the group's threads, else the
     longest longer than [unroll_whole] padded to a multiple of them by its
     reduction's identity. The maximum of 128 runs of 1571, a prime, took 122 us
     in one workgroup of 32 threads looping 1571 times, and 8 us padded to 1584
     in 128 workgroups of 16. Where a kernel's reduces close axes of their own,
     the longest is the one left to loop otherwise: whisper's timestamp rule, a
     sum of 1501 exponentials beside a maximum of 35 partials, took 79 us with
     the 35 grouped, each thread adding all 1501, and 9.4 us with the 1501
     grouped. Each class of axes tries [widths] in turn, widest first, so a
     narrower group of a unit-stride axis is taken before a strided axis. *)
  let grouped ?(widths = [ group_threads ]) k =
    let first, rest = List.partition (unit k) (reduce_axes k) in
    let among axes t =
      match List.find_opt (fun axis -> try_split k axis t Opt.Local) axes with
      | Some axis -> Some axis
      | None ->
          let size axis =
            Option.value ~default:Bigint.zero (known_size (shape_at k axis))
          in
          let longest a b = Bigint.compare (size b) (size a) in
          let long axis = Bigint.(gt (size axis) (of_int unroll_whole)) in
          List.filter long axes |> List.stable_sort longest
          |> List.find_opt (fun axis -> split_padded k axis t Opt.Local)
    in
    List.find_map
      (fun axes -> List.find_map (among axes) widths)
      [ first; rest ]
  in
  (* [c]'s output axis split by the group's threads. *)
  let split_across c axis =
    pad c axis group_threads && try_split c axis group_threads Opt.Local
  in
  (* An output axis whose split leaves the group one, tried on a copy. *)
  let across axis =
    unit k axis
    &&
    let t = K.copy k in
    split_across t axis && Option.is_some (grouped t)
  in
  (* A kernel of at most 2048 outputs groups. Past them, while they are fewer
     than [stream_threads], the part runs too few threads to hide a load's
     latency, and each output's thread sums its reduce as one serial chain: on
     an RTX 5000 Ada a float32 sum of 4096 rows of 1024 took 25.2 us so and 5.6
     grouped, a logsumexp of 4096 rows of 2880, whose first kernel is a row's
     maximum, 172 us and 29, and rune's election of 4096 rows 203 us and 22. A
     reduce shorter than [group_least] loses to the group's combine (8192 rows
     of 32, 1.6 us against 4.9), so each of the kernel's reduces must sum that
     many, and a contraction keeps its upcasts, whose reuse a group gives up (a
     float32 product of 128 by 4096 by 128, 0.40 ms against 0.89). *)
  let outs = prod_at k (K.upcastable_dims k) in
  let weak = K.axes_of ~reduce:true k [ Weak ] in
  (* The values a reduce sums over the axes it closes. *)
  let length r =
    let closes axis = List.memq (List.nth (K.rngs k) axis) (List.tl (src r)) in
    prod_at k (List.filter closes weak)
  in
  let long r = Sint.resolve ~default:false Sint.(length r >= Int group_least) in
  let starved () =
    Sint.resolve ~default:false Sint.(outs < Int (K.ren k).stream_threads)
    && K.reduceops k <> []
    && List.for_all long (K.reduceops k)
    && Option.is_none (contraction k)
  in
  if
    (K.ren k).has_local
    && (Sint.resolve ~default:false Sint.(outs <= Int 2048) || starved ())
  then begin
    let outputs =
      match grouped (K.copy k) with
      | Some axis when unit k axis -> []
      | _ -> K.axes_of ~reduce:false k [ Global; Weak ]
    in
    (* A thread of a group of [t] adds its [n / t] of a reduce's [n] values,
       then the group's [t] partials: [n / t + t] steps, each one instruction of
       one SIMD group while [t] is at most its threads, whatever lanes are idle.
       Doubling [t] removes [n / 2t] steps and adds [t], so it pays where [n > 2
       t^2]: 32 threads past 512 values, 64 past 2048 on a SIMD group of 64.
       Past a SIMD group each further one runs the whole combine again, and
       whether that pays depends on how many groups the part runs at once. The
       kernel's reduces share the group's threads, each with its own combine, so
       [n] is their mean length. Beside an output axis split across, the group's
       16 already fill its SIMD groups. *)
    let widths =
      match List.find_opt across outputs with
      | Some axis ->
          ignore (split_across k axis);
          [ group_threads ]
      | None ->
          let reduces = K.reduceops k in
          let total =
            List.fold_left (fun n r -> Sint.(n + length r)) (Int 0) reduces
          in
          let pays t =
            let least = 2 * t * t * List.length reduces in
            Sint.resolve ~default:false Sint.(total > Int least)
          in
          let rec widen t =
            if 2 * t <= lanes k && pays t then widen (2 * t) else t
          in
          let rec down t =
            if t <= group_threads then [ t ] else t :: down (t / 2)
          in
          down (widen group_threads)
    in
    ignore (grouped ~widths k)
  end

(* if there are small dims with lots of valid masks, upcast them (they might be
   from Tensor.stack)

   A term of a selection's condition that reads memory or a variable is no such
   mask: it folds in no lane, and each would compute both sides. A term over a
   long loop too need not fold, but counts: of the table [w^(i j)] of an FFT,
   the lane at [i = 0] is a constant. *)
let upcast_masked k =
  let gate_rngs term =
    if reaches_access term || variables term <> [] then []
    else Nodes.to_list (ranges term)
  in
  let where_gate_rngs =
    List.concat_map
      (fun u ->
        if op u = Op.Where then
          List.concat_map gate_rngs (split_uop (nth u 0) Op.And)
        else [])
      (Nodes.to_list (backward_slice ~calls:Skip (K.ast k)))
  in
  (* upcast leading axes first (hack-ish for winograd; we actually want to
     upcast masked axes with low stride first) *)
  let to_upcast =
    List.fold_left
      (fun to_upcast axis ->
        let is_masked = List.memq (List.nth (K.rngs k) axis) where_gate_rngs in
        let upcast =
          List.fold_left
            (fun p a -> Bigint.mul p (size_at k a))
            Bigint.one to_upcast
        in
        let n = size_at k axis in
        if
          Bigint.(leq n (of_int 7))
          && is_masked
          && Bigint.(leq (upcast * n) (of_int 49))
        then begin
          if debug () >= 4 then
            Format.eprintf "upcasting masked axis : %d@." axis;
          to_upcast @ [ axis ]
        end
        else to_upcast)
      [] (K.upcastable_dims k)
  in
  List.iter
    (fun axis ->
      if within_thread (thread k) [ (axis, 0) ] k then
        ignore (split k axis 0 Opt.Upcast))
    (List.rev to_upcast)

(* A GPU's outputs are its threads: a kernel that reduces upcasts while 1024 of
   them remain, and one that doesn't asks for more (has_spare_threads). On the
   host the upcasts are bounded by the budget alone. A launch runs its output
   loop in blocks on the host's cores (Codegen), and an upcast divides that
   loop, yet the lanes it takes share a load that each block would repeat: on
   all cores of fudge, 64 sums of 2^15 bfloat16 values took 0.17-0.19 ms in 2
   blocks of 32 lanes and 0.65-1.6 ms in 16 blocks of 4, the sums of 64 columns
   over 2^17 rows 2.6-3.5 ms in 4 blocks of 16 lanes and 5.4-9.1 ms in 16 of 4,
   and 8 products of 2^20 values 1.04-1.25 ms in 2 blocks of 4 lanes and
   1.18-1.32 ms in 8 blocks of none. *)
let enough_work k =
  Sint.resolve Sint.(prod_at k (K.upcastable_dims k) >= Int 1024)

(* Whether [k] has threads to spare for 4 lanes. A map on a GPU, which reduces
   nothing, computes in a thread of its own each output that a lane would, so
   lanes take its threads: they pay where the threads left still fill the
   device, which then starts fewer workgroups, and otherwise leave threads idle
   that would have run them at once. On an RTX 5000 Ada eight nested sines of
   1024 float64 values took 27 us in 256 threads and 10 in 1024. *)
let has_spare_threads k =
  let ren = K.ren k in
  let least = 4 * ren.stream_threads in
  (not (ren.has_local && K.reduceop k = None))
  || Sint.resolve Sint.(prod_at k (K.upcastable_dims k) >= Int least)

(* Whether [k]'s contraction sums in 4 bytes or fewer: 64 accumulators of 8
   bytes and their operands would pass a thread's registers. *)
let narrow k =
  match contraction k with
  | Some (m, _) -> Dtype.itemsize (dtype m) <= 4
  | None -> false

(* Whether some operand of [k]'s contraction does not read its axis [axis], so
   that the outputs along it share that operand's loads. *)
let reused k axis =
  let r = List.nth (K.rngs k) axis in
  List.exists (fun b -> not (indexes r b)) (operands k)

(* The bound on the pads the blocked layout takes ({!general}): none at first,
   then, where it does not block so, [core_waste]. Padded rows are work for
   nothing, so a layout that blocks without them keeps them out. *)
let no_waste = (1, 1)

(* The threads, a power of two at most [lanes], that [n] runs of an axis hold
   once padded to a multiple of them within [waste], as {!block} counts them and
   {!blocked_threads} pads them. *)
let run_threads ~waste ~lanes n =
  let rec pow2 cap =
    if cap <= 1 || pads_within ~waste n cap then cap else pow2 (cap / 2)
  in
  pow2 lanes

(* Whether [k] is upcast by [n] lanes at most, the upcast loop's own: {!block}'s
   premise, [n] 1 before the loop and 16 after its two upcasts by 4. The masked
   upcasts, which take a materialised mask's axes whole, break it: blocked, a
   thread of attention's scores under a mask would hold 8 by 8 outputs for each
   of its 2 batches of 2 heads, 256. *)
let upcast_by_loop k n = holds Sint.(K.upcast_size k <= Int n)

(* Whether the axis [axis] of [k], which 4 does not divide, pads to a multiple
   of 4 within [core_waste] of its size: a head of 110 dimensions pads to 112,
   which a GPU's contraction then upcasts by 4 and {!block} blocks, where
   unpadded its upcast loop stops at one axis and a thread holds 4 outputs. *)
let padded_to_four ~waste k axis = pads_to ~waste k axis 4

(* potentially do more upcasts of non reduce axes based on a heuristic; on the
   host, after the contiguous axis, while the accumulators fit. A GPU's
   contraction counts what it stores in one lane ([Serial], {!within_thread}),
   as {!block} lays out its lanes and the compiler runs a map of each output.
   The upcasts of its loop, latest first, each as the range it split, the upcast
   range it made and its amount: what a split leaves of a range keeps its axis
   id, and one that takes the whole range leaves none. *)
let upcast_more ~packed ~waste ~four_first k =
  if budgeted k then upcast_contiguous ~packed k;
  let rec loop upcasted =
    let upcasted_axis = List.map (fun (axis, _, _) -> axis) upcasted in
    if
      budgeted k
      || enough_work k && has_spare_threads k
         && holds Sint.(K.upcast_size k < Int 32)
    then begin
      let held = thread k in
      let count = if (K.ren k).has_local && narrow k then Serial else All in
      (* On a GPU, in a kernel that reduces, the loads worth sharing among an
         upcast's lanes are those a reduce repeats: a load whose index reads no
         reduce range, as a bias after a product, is read once an output and
         offers no axis it does not read. A store stays: one whose index is a
         bare range offers it, as a sum of each row's values upcasts its
         rows. *)
      let sharers =
        match ranges_of ~reduce:true k [] with
        | [] -> K.bufs k
        | _ when not (K.ren k).has_local -> K.bufs k
        | reduces ->
            let stored = stored_addresses k in
            List.filter
              (fun b ->
                List.memq b stored || List.exists (fun r -> reads r b) reduces)
              (K.bufs k)
      in
      let choice ?(pad = false) ~fill axis upcast_amount =
        (* if we haven't upcasted it, it mods, and buffer has stride 0 on axis
           while having no stride 0 in the upcasted axis already; a fill asks
           for a buffer of stride 0 on the axis that a reduce reads, a load each
           lane of the axis shares in every iteration of the reduce. Lanes pay
           where they share an address: a load's, read once for all of them, or
           a store's ([sharers]) *)
        let rng = List.nth (K.rngs k) axis in
        let upcast = ranges_of k [ Upcast ] in
        let bufs = K.bufs k in
        let reuses b =
          if fill then
            (not (reads rng b))
            && List.exists
                 (fun r -> reads r b)
                 (ranges_of ~reduce:true k [ Weak ])
          else
            (not (indexes rng b))
            && List.for_all (fun r2 -> indexes r2 b) upcast
        in
        if
          List.mem axis upcasted_axis
          || (not (pad || divisible (shape_at k axis) upcast_amount))
          || (not (List.exists reuses sharers))
          || not (fits held ~count ~upcast:(axis, upcast_amount) k)
        then None
        else
          let stride c =
            let const_val c =
              match value c with
              | #Dtype.value as v -> Dtype.Value.to_int v
              | `Invalid -> 0
            in
            if c == rng then 1
            else if op c = Op.Mul && nth c 0 == rng && is_literal (nth c 1) then
              const_val (nth c 1)
            else if op c = Op.Mul && nth c 1 == rng && is_literal (nth c 0) then
              const_val (nth c 0)
            else 0
          in
          let num_strides = List.length (List.filter (indexes rng) bufs) in
          let sum_strides =
            List.fold_left
              (fun s b ->
                List.fold_left
                  (fun s c -> s + stride c)
                  s
                  (split_uop (idx b) Op.Add))
              0 bufs
          in
          Some (num_strides, sum_strides, axis, upcast_amount)
      in
      let choices ?pad ~fill amounts axes =
        List.concat_map
          (fun axis -> List.filter_map (choice ?pad ~fill axis) amounts)
          axes
      in
      (* On a GPU, a contraction summed in 4 bytes or fewer whose loop has no
         axis left that 3 or 4 divides pads one to 4 ({!padded_to_four}). *)
      let padded ~waste =
        if (K.ren k).has_local && narrow k then
          choices ~pad:true ~fill:false [ 4 ]
            (List.filter (padded_to_four ~waste k) (K.upcastable_dims k))
        else []
      in
      (* consider all upcastable axes with 3 or 4 upcast; on the host, when none
         is left, fill its lanes with 2 *)
      let xb_choices =
        match choices ~fill:false [ 3; 4 ] (K.upcastable_dims k) with
        | [] when budgeted k -> choices ~fill:true [ 2 ] (K.upcastable_dims k)
        | [] -> padded ~waste:core_waste
        | xb_choices when List.exists four_first (K.upcastable_dims k) ->
            xb_choices @ padded ~waste
        | xb_choices -> xb_choices
      in
      let key (n, s, axis, amount) =
        (n, s, axis, if four_first axis then -amount else amount)
      in
      let by_key a b = Stdlib.compare (key a) (key b) in
      match List.sort by_key xb_choices with
      | (_, _, axis, amount) :: _ ->
          if debug () >= 4 then
            Format.eprintf "more upcast axis : %d by %d@." axis amount;
          let r = List.nth (K.rngs k) axis in
          if not (divisible (shape_at k axis) amount) then
            ignore (K.apply_opt k (Opt.Padto { axis; amount }));
          let up = List.nth (split k axis amount Opt.Upcast) 1 in
          loop ((axis, (r, up), amount) :: upcasted)
      | [] -> upcasted
    end
    else upcasted
  in
  List.map (fun (_, (r, up), amount) -> (r, up, amount)) (loop [])

(* The lanes an unroll of the long reduce axis [axis] of [k] may take, the first
   to try first. Where a GPU's thread holds no lane of an output, its unroll
   alone keeps loads in flight, as a row's does, and one count is tried: the
   most lanes up to {!row_in_flight} that divide the axis, or, where those are
   fewer than [in_flight], the fewest that make as few trips as [row_in_flight]
   lanes would, the axis padded to them ({!split_padded}): 37 terms are two
   trips of 19. Where the registers are counted not to hold it, the most lanes
   that they are took one kernel on an RTX 5000 Ada from 172 us to 140, and
   another from 2.5 ms to 5.3: it spilled 646 times where it did 233. *)
let long_lanes k axis =
  let is_alone = holds Sint.(K.upcast_size k <= Int 1) in
  let r = List.nth (K.rngs k) axis in
  if not ((K.ren k).has_local && is_alone) then
    List.filter (divisible (shape_at k axis)) (unrolled_lanes k r)
  else
    let most = row_in_flight k in
    let divisor = divisor_at_most r most in
    if divisor >= in_flight then [ divisor ]
    else
      let n = size_at k axis in
      let trips = Bigint.ceildiv n (Bigint.of_int most) in
      [ Bigint.to_int (Bigint.ceildiv n trips) ]

(* Those of [axes] of at most 3 terms that a reduce of [k] inside the loop over
   [r] closes, such as a test of a row's 3 values within a sum over the rows. *)
let small_inside k axes r =
  let runs_inside red =
    List.exists (fun u -> axis_id u = axis_id r) (Nodes.to_list (ranges red))
  in
  let inside = List.filter runs_inside (K.reduceops k) in
  let closed = List.concat_map (fun red -> List.tl (src red)) inside in
  let is_small axis =
    List.memq (List.nth (K.rngs k) axis) closed
    && Bigint.(leq (size_at k axis) (of_int 3))
  in
  List.filter is_small axes

(* if last reduce dim is small(ish), loop unroll the reduce. NOTE: this can fail
   on multireduce with mismatching dimensions, this is okay *)
let unroll k =
  let small n = holds Sint.(K.upcast_size k <= Int n) in
  (* What a group leaves: its threads' own axes are upcastable too, and one
     taken as lanes would undo the group. *)
  let unrollable () =
    let threads = K.axes_of ~reduce:true k [ Warp; Local ] in
    List.filter
      (fun axis -> not (List.mem axis threads))
      (K.upcastable_dims ~reduce:true k)
  in
  let at_most n x = Bigint.(leq x (of_int n)) in
  let fits held axis n = fits held ~unroll:(axis, n) k in
  if
    unrollable () <> []
    && (small 4 || K.axes_of ~reduce:true k [ Upcast ] = [])
    && unroll_room k
  then
    match contraction_unroll k with
    | Some axis ->
        let held = thread k in
        if at_most unroll_whole (size_at k axis) && fits held axis 0 then
          ignore (try_split k axis 0 Opt.Upcast)
        else if divisible (shape_at k axis) 4 && fits held axis 4 then
          ignore (try_split k axis 4 Opt.Upcast)
    | None -> (
        let axis = last (unrollable ()) and held = thread k in
        let s = size_at k axis in
        if at_most unroll_whole s then (
          if fits held axis 0 && try_split k axis 0 Opt.Upcast && at_most 3 s
          then
            (* if it's small, upcast a second reduce dimension too *)
            match unrollable () with
            | [] -> ()
            | dims ->
                let next = last dims and held = thread k in
                if at_most 3 (size_at k next) then (
                  if fits held next 0 then
                    ignore (try_split k next 0 Opt.Upcast))
                else if on_host k then
                  unroll_vector k ~fits:(fits held next) (Bigint.to_int s) next)
        else
          let r = List.nth (K.rngs k) axis in
          let taken n = fits held axis n && split_padded k axis n Opt.Upcast in
          if List.exists taken (long_lanes k axis) && on_host k then
            (* a reduce of a few terms inside the loop starts a running value on
               every trip *)
            match small_inside k (unrollable ()) r with
            | [] -> ()
            | dims ->
                let next = last dims and held = thread k in
                if fits held next 0 then ignore (try_split k next 0 Opt.Upcast))

(* if nothing at all is upcasted and it's easy to, do an upcast *)
let upcast_one k =
  match K.upcastable_dims k with
  | [] -> ()
  | dims ->
      let axis = last dims in
      if
        K.axes_of k [ Upcast ] = []
        && has_spare_threads k
        && divisible (shape_at k axis) 4
        && within_thread (thread k) [ (axis, 4) ] k
      then ignore (split k axis 4 Opt.Upcast)

(* The threads of a workgroup the local splits make at most. *)
let workgroup_threads = 128

(* The workgroups of [workgroup_threads] a compute unit holds at once at a
   thread's most registers: a CUDA SM has 65536 32-bit registers and a thread at
   most 255 (the CUDA guide's compute capabilities), allocated as 256. A blocked
   thread's 64 accumulators and operands take 207 to 230 of them on an RTX 5000
   Ada. *)
let unit_workgroups = 2

(* What {!block} did to a contraction: nothing, as it does not block it
   ([Free]); its unroll alone, as its threads would not fill the target's units
   ([Short]); or its unroll and the second upcasts of its two axes ([Blocked]).
   Both give the ranges of the two axes. *)
type blocking = Free | Short of Ops.t * Ops.t | Blocked of Ops.t * Ops.t

(* The bytes of a sector, the unit in which a GPU's first-level cache reads
   global memory. *)
let sector_bytes = 32

(* The bytes of the widest element of [k]'s contraction's operands. *)
let operand_bytes k =
  List.fold_left (fun n b -> max n (Dtype.itemsize (dtype b))) 1 (operands k)

(* Whether each operand of [k]'s contraction reads the range [r] at unit stride:
   both are laid out along [r]. *)
let along_reduce k r =
  List.for_all (fun b -> List.memq r (units b)) (operands k)

(* A contraction in registers ({!block}) whose operands are both laid out along
   its reduce, as [x @ matrix_transpose w] reads a matrix stored as [outputs;
   inputs], has no output axis along which adjacent lanes read adjacent
   addresses: each lane loads 16 bytes of the reduce from rows of its own, so a
   SIMD group's load of 16 lanes across 16 columns reads 16 lines, where an
   operand laid out along the columns reads 4. What its unroll [r] leaves of the
   reduce then splits into the first local threads, the fastest ({!locals}), as
   many as read in their runs a sector of the widest operand's row, 2 for
   float32, halved while they do not divide it or leave each fewer than
   [split_trips] trips; the lanes they leave a SIMD group lie evenly across the
   two output axes, 4 by 4 for float32 ({!blocked_threads}), so that a load
   reads 4 rows of each operand, a sector of each. The threads add their
   partials through shared memory, as a group's do ({!group}), a tail whose
   instructions a short reduce does not repay: on sm_89 a float32 product
   summing 64 values, 8 trips once split, runs 8.8% more warp instructions and
   168 registers against 128, one workgroup less on each unit; at 16 trips,
   4.4%. Short of the units or not, the split is the same, which keeps each
   output's order of terms. *)
let split_trips = 16

let split_reduce k r =
  let itemsize = operand_bytes k in
  let size = size_at k (axis_of k r) in
  (* The partials pass through the workgroup's shared memory, a slot for each
     output lane of each sum the split closes, for each of the
     [workgroup_threads] threads {!locals} then gives the workgroup: where they
     pass its shared memory the reduce stays whole. A sum of three products
     along their sum, blocked, takes 96 KiB, which no workgroup of sm_75 or
     gfx942 holds, and its threads' split failed the compile. *)
  let partials =
    let closes red =
      List.exists (fun u -> axis_id u = axis_id r) (List.tl (src red))
    in
    let bytes =
      List.fold_left
        (fun n red -> if closes red then n + Dtype.itemsize (dtype red) else n)
        0 (K.reduceops k)
    in
    Sint.(prod_at k (K.axes_of ~reduce:false k [ Upcast ]) * Int bytes)
  in
  let fits =
    Sint.resolve ~default:false
      Sint.(partials * Int workgroup_threads <= Int (K.ren k).shared_max)
  in
  let rec split t =
    if
      t > 1
      && not
           (divisible_at k r t
           && Bigint.geq size (Bigint.of_int (t * split_trips))
           && try_split k (axis_of k r) t Opt.Local)
    then split (t / 2)
  in
  if fits then split (sector_bytes / (4 * itemsize))

(* A contraction on a GPU, summed in 4 bytes or fewer, whose two upcast output
   axes are each reused, an operand not reading it, is blocked: each axis,
   upcast by 4, takes a second upcast by 2, so that a thread holds 8 by 8
   outputs and each element it loads feeds 8 of them, its reduce is unrolled by
   4, and its workgroup takes [workgroup_threads] threads ({!locals}). More
   outputs a thread hide the loads' latency with fewer threads in flight. On an
   RTX 5000 Ada a float32 product of 2048 cubed took 2.8 ms with 4 by 4 outputs
   a thread in workgroups of 128 threads, and takes 0.74 ms blocked. An upcast
   that took its axis whole lends its second upcast to the output axis the same
   operands read, the other part of one axis: a projection of 16384 rows into 4
   heads of 110 took 331 us so and 2549 at 4 by 4. So does an upcast that leaves
   an odd part of its axis: TESSERA's second embedding, its 440 columns split by
   its day encoding into 220 pairs, leaves 55 runs of 4 pairs and doubles the
   pairs, 2.9 ms staged against 17.1 at 4 by 4 on an RTX 5000 Ada. An odd part
   with no other part that doubles pads to even and doubles itself: whisper's
   1500 frames leave 375 runs of 4, padded to 376. Where no layout blocks
   without pads, {!general} asks again with each axis padded within [core_waste]
   ([waste]), its threads counted padded: AION-1's projections into 12 heads of
   64, a batch of 16 objects of 858 tokens, which 4 does not divide, or of 580,
   whose 145 runs of 4 the batch doubles, leaving them one thread, ran at 4 by 3
   or 4 by 4 outputs a thread, 2.5-3.0 TFLOP/s, and blocked, staged, at 27.
   Attention's scores, whose queries the operands that read the heads do not all
   read, keep 4 by 4, and so does a kernel upcast past its two axes by 4
   ({!upcast_by_loop}). Unbiased scores, 8 products of 2048 by 64 by 2048, took
   970 us blocked in workgroups of 32 threads and 654 in 128.

   It blocks only where its threads give each of the target's units
   ({!Renderer.t.units}) [unit_workgroups] workgroups; a count not known blocks.
   With fewer, units idle that the 4 by 4 outputs of the rules after it fill
   with 4 times the threads: a product of 2048 by 16 by 768, 24576 threads
   blocked on 100 units, took 11.8 us so and 8.0 at 4 by 4. Short of them its
   reduce is still unrolled by 4, whatever those rules would unroll: the units
   move the kernel's speed alone, and each output adds its terms in the order it
   takes where they are not stated.

   Its lanes are not bounded by a thread's registers ({!within_thread}), whose
   count overstates a contraction's: on sm_89 a blocked product of 8 by 8
   outputs a thread counts 341 and takes 128 registers without spilling, and a
   product by a polynomial of degree 17 of one operand, upcast by 4 by 4 and
   unrolled by 4, counts 313 and takes 80. What it stores is counted, its
   reduces' results in their doubled lanes and each value no reduce reads in one
   lane ([Stores], {!within_thread}), and where that passes a thread's registers
   it stays short: a product of 2048 by 2048 by 2048 stored as [where (j < 512)
   (wide 200 s) s], 201 values live a lane beside 64 results, spilled 1728 bytes
   blocked. *)
let block ~waste k upcasted =
  let doubles axis = divisible (shape_at k axis) 2 in
  let outputs () = List.map (List.nth (K.rngs k)) (K.upcastable_dims k) in
  (* The output axis besides [r] and [other] that the same operands read as [r]:
     the other part of an axis the kernel splits in two, as a projection's heads
     and their width. *)
  let operands = operands k in
  let partner r other =
    let same x =
      axis_id x <> axis_id other
      && axis_id x <> axis_id r
      && List.for_all (fun b -> indexes x b = indexes r b) operands
    in
    List.find_opt same (outputs ())
  in
  (* For an upcast that took its range whole, its range's {!partner}. *)
  let lent (_, up, _) other =
    Option.bind (rest_of k up) (fun up -> partner up other)
  in
  (* The range that takes [r]'s second upcast, and whether it is padded to an
     even size first: [r]; where what its upcast left is odd, its {!partner} if
     that one doubles, as the pairs of a stack of sines and cosines beside 55
     runs of 4 of their 220 angles; else [r] padded, as 375 runs of 4 of
     whisper's 1500 frames. *)
  let doubled r other =
    if doubles (axis_of k r) then Some (r, false)
    else
      match partner r other with
      | Some x when doubles (axis_of k x) -> Some (x, false)
      | _ when Option.is_some (known_at k r) -> Some (r, true)
      | _ -> None
  in
  (* The threads the axes [r] leave a workgroup once [d] is doubled, an odd part
     padded to even, each padded within [waste] ({!run_threads}). *)
  let threads pairs =
    List.fold_left
      (fun n (r, (d, _)) ->
        let halved = axis_id d = axis_id r in
        match known_at k r with
        | Some s when Bigint.fits_int s ->
            let s = Bigint.to_int s in
            let runs = if halved then (s + 1) / 2 else s in
            n * run_threads ~waste ~lanes:(lanes k) runs
        | _ when halved -> n * (pow2_dividing r (2 * lanes k) / 2)
        | _ -> n * pow2_dividing r (lanes k))
      1 pairs
  in
  let axes =
    match List.rev upcasted with
    | [ ((r0, _, 4) as e0); ((r1, _, 4) as e1) ] -> (
        match (rest_of k r0, rest_of k r1) with
        | Some a, Some b -> Some (a, b)
        | None, Some b -> Option.map (fun a -> (a, b)) (lent e0 b)
        | Some a, None -> Option.map (fun b -> (a, b)) (lent e1 a)
        | None, None -> None)
    | _ -> None
  in
  (* Its threads are a 4th of the outputs its upcasts by 4 leave. *)
  let filled () =
    let least = 4 * (K.ren k).units * unit_workgroups * workgroup_threads in
    match known_size (prod_at k (K.upcastable_dims k)) with
    | Some n -> Bigint.geq n (Bigint.of_int least)
    | None -> true
  in
  let doubling =
    match axes with
    | Some (ra, rb)
      when (K.ren k).has_local && narrow k && upcast_by_loop k 16
           && reused k (axis_of k ra)
           && reused k (axis_of k rb) -> (
        match (doubled ra rb, doubled rb ra) with
        | Some da, Some db when threads [ (ra, da); (rb, db) ] >= lanes k ->
            Some (ra, rb, da, db)
        | _ -> None)
    | _ -> None
  in
  match doubling with
  | Some (ra, rb, da, db) ->
      (* Its doubled lanes keep their results live through what it stores. *)
      let stores_fit () =
        let doubled = [ (axis_of k (fst da), 2); (axis_of k (fst db), 2) ] in
        within_thread ~count:Stores (thread k) doubled k
      in
      let blocked = filled () && stores_fit () in
      if blocked then
        List.iter
          (fun (r, padded) ->
            if padded then
              ignore
                (K.apply_opt k (Opt.Padto { axis = axis_of k r; amount = 2 }));
            ignore (split k (axis_of k r) 2 Opt.Upcast))
          [ da; db ];
      (match K.upcastable_dims ~reduce:true k with
      | [] -> ()
      | dims ->
          let axis = last dims in
          let r = List.nth (K.rngs k) axis in
          let along = along_reduce k r in
          (* An unroll that takes the reduce whole leaves nothing to split. *)
          if
            divisible (shape_at k axis) 4
            && try_split k axis 4 Opt.Upcast
            && along
          then Option.iter (split_reduce k) (rest_of k r));
      if blocked then Blocked (ra, rb) else Short (ra, rb)
  | _ -> Free

(* The threads of a blocked contraction's workgroup along the two axes [rs] that
   {!block} doubled: [greedy]'s where it lays a power of two of them, at least
   2, along the later axis and a SIMD group in all, the threads {!block}
   counted; else [across] along the later axis and the rest of
   [workgroup_threads] along the other, each axis padded to its threads, with
   [across] 16 or 8, whichever pads the later axis less. In workgroups of 32
   threads, a product of 262144 rows by 440 columns, 55 runs of 8 that no power
   of two divides, took its threads along the rows and ran at 4.6 TFLOP/s, and
   padded to 448 columns at 17.2; 144 columns, 18 runs, ran so at 13.6-14.9
   padded to 192, a third more work. An axis that takes no threads, as [ranked]
   omits it, or a pad, which refuses past four times the work, that would be
   refused leaves [greedy]'s.

   Where [held] threads already split the reduce ({!split_reduce}), the two axes
   share the workgroup's other threads, and [across] is the largest power of two
   whose square the lanes of a SIMD group beside them hold, whatever [greedy]
   lays. *)
let blocked_threads k ~held ranked greedy (ra, rb) =
  match (rest_of k ra, rest_of k rb) with
  | Some ua, Some ub ->
      let a0 = axis_of k ua and a1 = axis_of k ub in
      let later = max a0 a1 and earlier = min a0 a1 in
      let on axis = Option.value ~default:1 (List.assoc_opt axis greedy) in
      let pow2 n = n >= 2 && n land (n - 1) = 0 in
      let laid = List.fold_left (fun n (_, t) -> n * t) 1 greedy in
      if held = 1 && pow2 (on later) && laid >= lanes k then greedy
      else if not (List.mem later ranked && List.mem earlier ranked) then greedy
      else
        let waste n =
          match known_size (shape_at k later) with
          | Some s ->
              let n = Bigint.of_int n in
              Bigint.sub (Bigint.mul (Bigint.ceildiv s n) n) s
          | None -> Bigint.zero
        in
        let rec root p =
          if 4 * p * p <= lanes k / held then root (2 * p) else p
        in
        let across =
          if held > 1 then root 1
          else if Bigint.leq (waste 16) (waste 8) then 16
          else 8
        in
        let plan =
          [ (later, across); (earlier, workgroup_threads / held / across) ]
        in
        let pads k =
          List.for_all
            (fun (axis, amount) ->
              divisible (shape_at k axis) amount
              || Result.is_ok (K.apply_opt k (Opt.Padto { axis; amount })))
            plan
        in
        if pads (K.copy k) && pads k then plan else greedy
  | _ -> greedy

(* prioritize making expand axes local, of those every call and custom code
   reads; a blocked contraction's ({!block}) take its plan *)
let locals ?blocked k =
  (* The threads a split of the reduce already took ({!split_reduce}). *)
  let held =
    List.fold_left
      (fun n axis -> n * Bigint.to_int (size_at k axis))
      1 (K.axes_of k [ Local ])
  in
  let ranking =
    List.filter_map
      (fun axis ->
        let r = List.nth (K.rngs k) axis in
        if is_literal (nth r 0) && not (List.memq r (K.threadless k)) then
          Some (List.exists (fun b -> not (indexes r b)) (K.bufs k), axis)
        else None)
      (K.axes_of ~reduce:false k [ Global; Weak ])
  in
  (* A map's innermost axis takes its threads first: they are [lidx0]'s,
     consecutive in a SIMD group, whose stores then make whole lines. Last, it
     can be left none: AION's image codec scales [16; 96; 96; 128] float32 by a
     factor of each image and channel, whose spatial axes took the workgroup's
     128 threads, so that each warp stored 32 values 1.5 KiB apart, in 1.08 ms
     on an RTX 5000 Ada, and 0.40 with 4 threads along the channels. *)
  let innermost =
    if K.reduceop k <> None then -1
    else List.fold_left (fun m (_, a) -> max m a) (-1) ranking
  in
  let order (e0, a0) (e1, a1) =
    Stdlib.compare (a1 = innermost, e1, a1) (a0 = innermost, e0, a0)
  in
  (* An axis pads to its threads, whose masked tail idles a few: where they must
     divide it, 110 channels take 2, and 12625 rows none, in a launch of as many
     workgroups. A blocked contraction's plan pads its own. *)
  let waste = if Option.is_none blocked then core_waste else no_waste in
  let take to_local (_, axis) =
    let local_size = Helpers.prod (List.map snd to_local) in
    let candidates = (if axis = 0 then [ 32 ] else []) @ [ 16; 8; 4; 3; 2 ] in
    let takes x =
      local_size * x * held <= workgroup_threads
      && divides_padded ~waste k axis x
    in
    match List.find_opt takes candidates with
    | Some sz -> to_local @ [ (axis, sz) ]
    | None -> to_local
  in
  let greedy = List.fold_left take [] (List.stable_sort order ranking) in
  let to_local =
    match blocked with
    | Some rs -> blocked_threads k ~held (List.map snd ranking) greedy rs
    | None -> greedy
  in
  let first_three = List.filteri (fun i _ -> i < 3) to_local in
  (* The innermost axis's split first. A new range is numbered after every other
     and the lowest-numbered local is [lidx0], whose consecutive values make a
     SIMD group, so its lanes take consecutive elements of the output's
     unit-stride axis, as [gidx0] does. A blocked contraction's too: on an RTX
     5000 Ada its workgroups of 128 threads with the rows on [lidx0], a SIMD
     group of 8 rows by 4 threads across, ran products of 2048 cubed and of 4096
     by 512 by 4096 1.7 to 1.8 times as long. Each split finds its range by
     identity, since an earlier split may delete an axis or place a local before
     a weak one. *)
  let innermost_first (a, _) (b, _) = Int.compare b a in
  let rngs = K.rngs k in
  List.iter
    (fun (axis, local_sz) ->
      let axis = axis_of k (List.nth rngs axis) in
      ignore (pad k axis local_sz);
      ignore (split k axis local_sz Opt.Local))
    (List.sort innermost_first first_three)

(* A contraction streams before a tensor core when it sums at least [summed]
   values an output, between the sums measured: the keys of a decode step's
   attention, a sum of 64, took 8.4 us on a core and 13.9 to 14.6 us streamed,
   its 32 lanes holding 2 loads each and a sum across them that a core takes in
   one step; its values, a sum of 1024, 25.2 to 26.6 us on a core and 14.6 to
   15.3 us streamed. *)
let summed k = lanes k * in_flight

(* A contraction streams before a tensor core when it does at most the
   renderer's [per_byte_first] multiply-adds per byte of the buffers its
   streamed operand reads, the least memory it moves. Past it the streamed
   threads are bound by their arithmetic, and a core's tiles, which read their
   matrix through the cache when blocks of rows share it, run faster. On an RTX
   5000 Ada an MXFP4 matrix of 16384 by 16384 multiplying 32 rows, 60 a byte,
   streams in 1.50 to 1.52 ms and takes 1.68 ms on a core; gpt-oss-20b's routed
   blocks of a 224-token prompt, 66 a byte, take 7.0 ms a layer on the cores and
   7.9 ms streamed, of a 512-token prompt, 149 a byte, 3.7 and 17.5 ms. Every
   target takes sm_89's 64 until its own is measured: an R9700's (gfx1201) lies
   above 149, where it streams those blocks faster than its cores, and is not
   yet placed. A core of a decoded operand comes first wherever it holds the
   rows, whatever their multiply-adds a byte ([core_from]). *)

(* The multiply-adds of [k]'s contraction and the bytes of the buffers its
   operand [w] reads, when their sizes are known and each is a parameter. *)
let per_byte k w =
  let sizes = List.map (known_at k) (ranges_of k [ Global ] @ contracted k) in
  match read_bytes w with
  | Some bytes when accesses w <> [] && List.for_all Option.is_some sizes ->
      let product =
        List.fold_left (fun n s -> Bigint.mul n (Option.get s)) Bigint.one
      in
      Some (product sizes, bytes)
  | _ -> None

let early k (w, _, reuse) =
  Bigint.(leq reuse (of_int stream_first))
  && (match per_byte k w with
    | Some (n, bytes) ->
        Bigint.leq n (Bigint.of_int ((K.ren k).per_byte_first * bytes))
    | None -> true)
  &&
  let n =
    List.fold_left
      (fun n r ->
        match known_at k r with
        | Some s -> Option.map (Bigint.mul s) n
        | None -> None)
      (Some Bigint.one) (contracted k)
  in
  match n with Some n -> Bigint.(geq n (of_int (summed k))) | None -> true

(* The streamed operand of [k]'s contraction, on a renderer with local indices
   and shared memory. A kernel where a range's bound reads an axis is not
   streamed: the layouts upcast output axes by their accesses. Nor is one with a
   call or custom code, which reads the output axes the layouts upcast or runs
   once in each of the threads they make, nor one where an expression in the
   target's language reads an axis. *)
let streams k =
  let ren = K.ren k in
  if
    ren.has_local && ren.has_shared
    && List.is_empty (K.read_by_bounds k)
    && List.is_empty (K.opaque k)
  then streamed k
  else None

let stream k (s, l) =
  match l with `Rows r -> rows_layout k s r | `Columns c -> columns_layout c

(* A contraction that {!block} takes, blocked or short of the units, whose
   operands both lie along its reduce takes a staged product's tile
   ({!Stage.product_tile}) on a renderer that copies asynchronously, where
   staging then stages it ({!Stage.stages_product}). Its operands, copied into
   shared memory, are read there 16 bytes along the reduce, where from the L1 a
   SIMD group's load reads 16 lines ({!split_reduce}). The axes [block] doubles
   take the tile's N, the later, and M. [k] is the kernel as [block] found it,
   and [blocking] what [block] did to its twin. The tile optimises [k] in place:
   [Some k] where staging takes it, [None] otherwise, [k] then
   part-optimised. *)
let staged_product blocking k =
  let taken =
    match blocking with
    | Blocked (ra, rb) -> Some (false, ra, rb)
    | Short (ra, rb) -> Some (true, ra, rb)
    | Free -> None
  in
  let itemsize = operand_bytes k in
  match (taken, K.upcastable_dims ~reduce:true k) with
  | Some (short, ra, rb), (_ :: _ as dims) when K.axes_of k [ Upcast ] = [] -> (
      let r = List.nth (K.rngs k) (last dims) in
      match (rest_of k ra, rest_of k rb) with
      | Some a, Some b when along_reduce k r -> (
          let n, m = if axis_of k a > axis_of k b then (a, b) else (b, a) in
          let size x = Bigint.to_int (size_at k (axis_of k x)) in
          let sizes = (size m, size n, size r) in
          match Stage.product_tile (K.ren k) ~itemsize ~sizes ~short with
          | None -> None
          | Some { Stage.threads = tm, tn; outputs = um, un; run } ->
              (* Several products of the kernel hold their accumulators in one
                 thread's registers: N's outputs halve until a thread holds 64
                 of them in all, the blocked tile's of one product. Products
                 that read the same rows, as a SwiGLU's two projections of one
                 input, stage them once (Stage.staging), so the tile takes what
                 one product's does. *)
              let fitted =
                let p =
                  List.length (List.filter sums_product (K.reduceops k))
                in
                let rec fit un =
                  if un > 1 && um * un * p > 64 then fit (un / 2) else un
                in
                fit un
              in
              (* Staging reads the operands' tiles off the kernel the splits
                 leave, so whether it takes them is known only once they are
                 applied: [take k un check] applies them to [k], N upcast by
                 [un], and asks [check]. Each optimisation finds its axis by
                 identity, which what a split leaves of a range keeps: the axes
                 move as they split. *)
              let take k un check =
                let on x opt =
                  match
                    List.find_index (fun y -> axis_id y = axis_id x) (K.rngs k)
                  with
                  | Some axis -> Result.is_ok (K.apply_opt k (opt axis))
                  | None -> false
                in
                let pad x t =
                  size x mod t = 0
                  || on x (fun axis -> Opt.Padto { axis; amount = t })
                in
                let split x amount target =
                  on x (fun axis ->
                      Opt.Split { axis; amount; target; top = false })
                in
                pad n (tn * un)
                && pad m (tm * um)
                && split n tn Opt.Local && split m tm Opt.Local
                && split n un Opt.Upcast && split m um Opt.Upcast
                && split r run Opt.Upcast
                && check (K.ren k) (K.ast k)
              in
              (* Halved, the tile is taken only where staging stages every
                 product, its trips deepened as it stages them
                 ({!Stage.stages_every_product}): three products along the sum
                 that share nothing ran 1.44 times as long halved, one of them
                 staged. Otherwise the kernel keeps one product's tile, as
                 staging takes it. *)
              let halved = K.copy k in
              if fitted < un && take halved fitted Stage.stages_every_product
              then Some halved
              else if take k un Stage.stages_product then Some k
              else None)
      | _ -> None)
  | _ -> None

(* Whether [k]'s upcasts take an axis by 4 before 3, of a kernel that reduces: a
   narrow contraction, upcast by nothing yet, whose two output axes, each unread
   by some operand, would pass {!block}'s guard once upcast by 4, and whose
   blocked threads, a 64th of its outputs, number at least [core_threads], or
   which the staged product's tile takes ({!staged_product}, short, on a copy).
   Of an output axis split in parts, each read by the same operands, as a
   projection's heads and their width, the innermost part counts, which the
   upcast loop takes and {!block} doubles. Taken 3 first, such a product holds 4
   by 3 outputs a thread: on an RTX 5000 Ada float32 products of 163840 rows
   into 432 to 1920 columns, which 3 divides, ran at 5.3-5.6 TFLOP/s so, and at
   15-19 blocked; whisper's projections of 1500 frames into its heads and its
   feed-forward, at 4.1-4.5 so and at 21.7-27.3 staged. A product of 48 rows by
   1024 columns over 1024, blocked unstaged, kept 768 threads and took 105 us
   against 76 at 4 by 3. Staged, few threads cost less: it took 17-21 us in the
   short tile and 28 in the blocked one, and one AION-1 object's 858 rows by 768
   over 2048, 821 us at 4 by 3, 142 and 130. Unstaged, 858 rows padded to 215
   runs of 4 leave workgroups of 16 threads, 136 us at 4 by 4 against 97 at 4 by
   3 over 768, so the threads still bound a product the tile does not take.
   Short or blocked, the tile sums by the same runs ({!general}), so whether it
   takes a product follows no units. *)
let product_four_first ~waste ~core_threads k =
  narrow k && upcast_by_loop k 1
  &&
  let operands = operands k in
  let reads axis b = indexes (List.nth (K.rngs k) axis) b in
  let same a b = List.for_all (fun o -> reads a o = reads b o) operands in
  let rec axes = function
    | [] -> []
    | a :: rest ->
        let parts, others = List.partition (same a) rest in
        (a :: parts) :: axes others
  in
  match axes (List.filter (reused k) (K.upcastable_dims k)) with
  | [ a; b ] -> (
      let size parts =
        match known_size (shape_at k (last parts)) with
        | Some n when Bigint.fits_int n -> Some (Bigint.to_int n)
        | _ -> None
      in
      let threads =
        match known_size (prod_at k (K.upcastable_dims k)) with
        | Some n -> Bigint.floordiv n (Bigint.of_int 64)
        | None -> Bigint.zero
      in
      (* A part's runs of 4, padded to even, then the threads they hold. *)
      let doubled n =
        run_threads ~waste ~lanes:(lanes k) ((((n + 3) / 4) + 1) / 2)
      in
      match (size a, size b) with
      | Some x, Some y ->
          pads_within ~waste x 4 && pads_within ~waste y 4
          && doubled x * doubled y >= lanes k
          && (Bigint.geq threads (Bigint.of_int core_threads)
             ||
             let r parts = List.nth (K.rngs k) (last parts) in
             Option.is_some (staged_product (Short (r a, r b)) (K.copy k)))
      | _ -> false)
  | _ -> false

(* Whether [k]'s stores move 4 lanes along [axis] as one vector: a store reads
   the axis at unit stride, in a type whose accesses the renderer merges by 4
   ({!Coalesce.merges_four}) and has natively. A type it emulates, as bfloat16
   before sm_80, is stored as another, element by element whatever the lanes. *)
let vector_axis k axis =
  let ren = K.ren k and r = List.nth (K.rngs k) axis in
  List.exists
    (fun a ->
      List.memq r (units a)
      && Coalesce.merges_four ren (dtype a)
      && ren.native (dtype a))
    (stored_addresses k)

(* Which axes of [k] its upcasts take by 4 before 3, on a renderer with local
   indices: every axis of a contraction {!product_four_first} lets through, and
   of a map, which reduces nothing, each axis {!vector_axis} holds of. A map's
   two amounts reuse a broadcast operand alike, and 3 lanes move element by
   element where 4 move as one vector: gpt-oss-20b's norm of 512 tokens by 2880
   took 3 of its columns by 4 rows a thread, and takes 4 by 4. *)
let four_first ~waste ~core_threads k =
  if not (K.ren k).has_local then fun _ -> false
  else if K.reduceop k = None then vector_axis k
  else
    let product = product_four_first ~waste ~core_threads k in
    fun _ -> product

let taken_cores (ren : Renderer.t) =
  List.filter (Renderer.takes_core ren) ren.tensor_cores

type cores = {
  tensor : Tc.t list;
  at_once : bool;
  local_threads : int;
  simd_threads : int;
  shared_bytes : int;
  thread_registers : int option;
  private_bytes : int option;
  fill : int;
}

let cores (ren : Renderer.t) =
  {
    tensor = taken_cores ren;
    at_once = ren.has_local;
    local_threads = ren.local_threads_max;
    simd_threads = ren.simd_threads;
    shared_bytes = ren.shared_max;
    thread_registers = ren.thread_registers;
    private_bytes = ren.private_max;
    fill = (if ren.has_local then ren.stream_threads else Blocks.fill);
  }

let find_cores cores u =
  Option.bind (device u) (fun d -> List.assoc_opt d cores)

(* Rows

   A row kernel reduces a row and reads the reductions along it: a norm's sum of
   squares and its scaling of the row, a softmax's maximum, its sum and its
   division. Each reduction closes one range of the row's extent [n], and the
   kernel's output, if it runs along the row, runs on a range of its own, as a
   norm's [out[i, j] = x[i, j] * w[j] / sqrt (Σ_k x[i, k]²)] runs [k] and [j]
   along row [i], one workgroup a row whose [t] threads share both.

   Split by one workgroup's threads, each holding [n / t] of the row, the
   reductions are computed once a row. Unsplit, each output along the row would
   compute them again. *)

type row = {
  n : int;
  threads : int;
  lanes : int;
  output : Ops.t option;
  reduced : Ops.t list;
}

(* Whether the positions [at] of storage read each of [rows] in their last
   position alone, in one term [t] of it for which [term r t] holds, or
   [gathered terms t] of the position's [terms]; [reads r x] is whether [x]
   reads [r] along the row. *)
let along ?(gathered = fun _ _ -> false) ~reads ~term rows at =
  match List.rev at with
  | [] -> true
  | last :: before ->
      let terms = split_uop (get_idx last) Op.Add in
      let alone r =
        match List.filter (reads r) terms with
        | [ t ] ->
            (term r t || gathered terms t) && not (reads r (get_valid last))
        | _ -> false
      in
      List.for_all
        (fun r ->
          (not (List.exists (reads r) before))
          && ((not (reads r last)) || alone r))
        rows

(* The threads a row of [n] takes: one thread a row of at most [upcast_max],
   else the fewest multiple of a SIMD group's threads, at most a workgroup's and
   as many as a float sum adds partials ({!Chains.chain}), that holds at most
   [upcast_max] of the row a thread, in registers and shared memory. *)
let row_threads (c : cores) n reds =
  let sum f =
    List.fold_left (fun s u -> s + f (Dtype.itemsize (dtype u))) 0 reds
  in
  let bytes = sum Fun.id and words = sum (fun b -> (b + 3) / 4) in
  let fits t =
    n mod t = 0
    && n / t <= K.upcast_max
    && (t = 1 || (t <= c.local_threads && t * bytes <= c.shared_bytes))
    &&
    match c.thread_registers with
    | None -> true
    | Some b -> n / t * words <= b
  in
  let simd = max 1 c.simd_threads in
  let most = min c.local_threads Chains.chain / simd in
  List.find_opt fits (1 :: List.init most (fun i -> (i + 1) * simd))

(* Whether [u] keeps its kernel from the row layout: it fixes the kernel's
   threads, or is register storage. *)
let unrowed u =
  Postrange.fixes_threads u
  ||
  match (op u, arg u) with
  | (Op.Param | Op.Buffer | Op.Alloc), Param p -> p.addrspace = Dtype.Reg
  | _ -> false

let row (c : cores) at v =
  let inside x = x == v || not (List.mem (op x) Op.[ Stage; After ]) in
  let nodes = toposort ~calls:Skip ~gate:inside v in
  let reds = List.filter (fun x -> op x = Op.Reduce) nodes in
  let closed u = List.filter (fun x -> op x = Op.Range) (List.tl (src u)) in
  let one u = match closed u with [ r ] -> trips r | _ -> None in
  let n =
    match List.map one reds with
    | Some n :: rest when List.for_all (( = ) (Some n)) rest -> Some n
    | _ -> None
  in
  match n with
  | None -> None
  | Some _ when not c.at_once -> None
  (* Storage, a barrier or code made for the threads a builder chose would not
     hold for the row's. Registers would, but their cells and readers can keep a
     range of the row from the lanes or threads it is split into, which
     {!Postrange.Scheduler.apply_opt} checks only as the layout is laid: a
     marked row kernel has no other layout to fall back on. *)
  | Some _
    when List.exists unrowed nodes
         || List.exists
              (fun a ->
                List.exists unrowed (toposort ~calls:Skip ~gate:inside a))
              at ->
      None
  | Some n -> (
      let reduced =
        List.fold_left
          (fun acc u ->
            acc @ List.filter (fun r -> not (List.memq r acc)) (closed u))
          [] reds
      in
      let read_by_reduction r =
        List.exists (fun u -> Nodes.mem r (ranges u)) reds
      in
      let outs =
        List.fold_left
          (fun acc x ->
            Nodes.fold
              (fun r acc -> if List.memq r acc then acc else acc @ [ r ])
              (ranges x) acc)
          [] at
      in
      (* Whether each node of [x] that reads [r] takes its quotient by a
         constant [ok] accepts. *)
      let quotient ok x r =
        List.for_all
          (fun y ->
            (not (List.memq r (src y)))
            || op y = Op.Div
               && nth y 0 == r
               &&
               match int_literal (nth y 1) with
               | Some d -> Bigint.fits_int d && ok (Bigint.to_int d)
               | None -> false)
          (toposort ~calls:Skip ~gate:inside x)
      in
      (* A flat range of rows and their elements, which the reductions read only
         as its row, [r / n]: the output runs along its remainder. *)
      let flat r =
        match trips r with
        | Some e when e > n && e mod n = 0 ->
            read_by_reduction r
            && List.for_all
                 (fun u ->
                   (not (Nodes.mem r (ranges u))) || quotient (( = ) n) u r)
                 reds
        | _ -> false
      in
      let along_row r =
        (trips r = Some n && not (read_by_reduction r)) || flat r
      in
      match List.filter along_row outs with
      | _ :: _ :: _ -> None
      | outputs -> (
          let flats = List.filter flat outputs in
          let is_n u =
            Option.equal Bigint.equal (int_literal u) (Some (Bigint.of_int n))
          in
          let reads r x =
            Nodes.mem r (ranges x)
            && not (List.memq r flats && quotient (( = ) n) x r)
          in
          let term r t =
            t == r
            || List.memq r flats
               && op t = Op.Mod
               && nth t 0 == r
               && is_n (nth t 1)
          in
          let rows = outputs @ reduced in
          (* A row's range divided or taken modulo a constant, other than a flat
             range's row and element, would be split into two ranges
             ({!Simplify.pm_split_ranges}), so the kernel laid out would have no
             range of the row's extent. *)
          let divided =
            List.exists
              (fun y ->
                (op y = Op.Mod || op y = Op.Div)
                && List.memq (nth y 0) rows
                && not (List.memq (nth y 0) flats && is_n (nth y 1)))
              nodes
          in
          (* The ranges each node runs in: a reduction's own run inside each
             range around a node that reads it. A reduction is computed again at
             each point of a range around it it does not read, unless the range
             is the row's, whose threads share it. *)
          let around = Tbl.create 64 in
          let get x = Tbl.listed around x in
          let add x rs =
            let have = get x in
            Tbl.replace around x
              (have @ List.filter (fun r -> not (List.memq r have)) rs)
          in
          add v outs;
          List.iter
            (fun p ->
              match op p with
              | Op.Reduce -> add (nth p 0) (closed p @ get p)
              | _ -> List.iter (fun s -> add s (get p)) (src p))
            (List.rev nodes);
          (* A reduction reading a range only as its quotient by a constant is
             the same at each point of a quotient. *)
          let again u =
            let own = ranges u in
            List.exists
              (fun r ->
                (not (List.memq r rows))
                && ((not (Nodes.mem r own)) || quotient (fun d -> d > 1) u r))
              (get u)
          in
          let storage x =
            op x = Op.Index
            &&
            match addrspace (nth x 0) with
            | Some (Dtype.Local | Dtype.Reg) -> false
            | _ -> true
          in
          (* A read's term of the last position computed from values read from
             storage, reaching ranges only through them, as the values of a
             router's top read through the indices its sort decodes, gathers:
             the row's elements lie where the data puts them, whatever their
             stride. The row's layout loses only where another would read along
             memory, along an axis: a range other than the row's, or a flat
             range's row [r / n], that the last position of the store or of a
             read takes as a term, times [1] or [-1]. A gathered position
             holding another term that is an axis, as [x[ids[r] * 128 + c]], or
             a term whose data depends on such a range, as [x[pos[r] + j[c]]] on
             the store's [c], or a gathered term computing from a range itself,
             is refused. A flat range's row is no such dependence: the data of
             each row's gather depends on its row. *)
          let signed_one u =
            match int_literal u with
            | Some d -> Bigint.(equal (abs d) one)
            | None -> false
          in
          let rec axis_of u =
            match op u with
            | Op.Range -> Some u
            | Op.Div
              when List.memq (nth u 0) flats && quotient (( = ) n) u (nth u 0)
              ->
                Some u
            | Op.Mul when signed_one (nth u 1) -> axis_of (nth u 0)
            | Op.Mul when signed_one (nth u 0) -> axis_of (nth u 1)
            | _ -> None
          in
          let last_terms at =
            match List.rev at with
            | [] -> []
            | last :: _ -> split_uop (get_idx last) Op.Add
          in
          let axes =
            List.filter_map
              (fun u ->
                match axis_of u with
                | Some a when not (List.memq a rows) -> Some a
                | _ -> None)
              (last_terms at
              @ List.concat_map
                  (fun x ->
                    if storage x then last_terms (List.tl (src x)) else [])
                  nodes)
          in
          (* The nodes of [u] outside reads of storage, and those of the reads,
             up to a stage: what [u] computes, and what its data depends on. *)
          let computed u =
            toposort ~calls:Skip ~gate:(fun u -> not (storage u)) u
          in
          let read u =
            List.concat_map
              (fun w ->
                List.filter storage (if storage w then [ w ] else src w))
              (u :: computed u)
            |> List.concat_map (fun x -> toposort ~calls:Skip ~gate:inside x)
          in
          let gathered terms t =
            (not (List.exists (fun u -> op u = Op.Range) (computed t)))
            && List.for_all
                 (fun u ->
                   (u == t || axis_of u = None)
                   &&
                   let deps = read u in
                   not
                     (List.exists
                        (fun a -> op a = Op.Range && List.memq a deps)
                        axes))
                 terms
          in
          let laid_out =
            along ~reads ~term rows at
            && List.for_all
                 (fun x ->
                   (not (storage x))
                   || along ~gathered ~reads ~term rows (List.tl (src x)))
                 nodes
          in
          (* Whether a reduction reads another's value, as a softmax's sum reads
             its maximum. *)
          let reduces = Tbl.create 64 in
          List.iter
            (fun x ->
              if
                List.exists
                  (fun s -> op s = Op.Reduce || Tbl.mem reduces s)
                  (src x)
              then Tbl.replace reduces x ())
            nodes;
          let dependent =
            List.exists
              (fun u -> op (nth u 0) = Op.Reduce || Tbl.mem reduces (nth u 0))
              reds
          in
          (* A kernel of one reduction, or of several none of which reads
             another, stored at the rows alone, computes each row once as it is:
             it is no row kernel. *)
          if
            (outputs = [] && not dependent)
            || List.exists read_by_reduction reduced
            || List.exists again reds || divided || not laid_out
          then None
          else
            match row_threads c n reds with
            | None -> None
            | Some t ->
                let lanes = if t > 1 && n mod (4 * t) = 0 then 4 else 1 in
                Some
                  {
                    n;
                    threads = t;
                    lanes;
                    output = List.nth_opt outputs 0;
                    reduced;
                  }))

(* [k] laid out as its row [r] says: the row's ranges split by [r.lanes] into
   vectors, then by [r.threads] into one group's threads, which the output along
   the row and the other reductions' ranges join
   ({!Postrange.Scheduler.apply_opt}), then what each thread holds unrolled, the
   reductions' before the output's. *)
let lay_row k (r : row) =
  let k = K.copy k in
  let refused why =
    invalid_arg
      (Printf.sprintf "the row layout of %s is refused: %s" (K.colored_shape k)
         why)
  in
  let split x amount target =
    match
      K.apply_opt k
        (Opt.Split { axis = axis_of k x; amount; target; top = false })
    with
    | Ok _ -> ()
    | Error why -> refused (Lazy.force why)
  in
  let output = Option.to_list r.output in
  if r.lanes > 1 then
    List.iter (fun x -> split x r.lanes Upcast) (output @ r.reduced);
  let each = r.n / r.lanes / r.threads in
  if r.threads > 1 then begin
    split (List.hd r.reduced) r.threads Local;
    (* A range the threads take whole leaves no range behind. *)
    let shared x =
      match rest_of k x with Some u -> trips u = Some each | None -> each = 1
    in
    if not (List.for_all shared (output @ r.reduced)) then
      refused "a range of the row did not join the group"
  end;
  if each > 1 then List.iter (fun x -> split x 0 Upcast) (r.reduced @ output);
  (* A row of one thread leaves the workgroup's threads to the rows. *)
  if r.threads = 1 then locals k;
  k

let kernel_row c ast =
  match List.filter (fun u -> op u = Op.Store) (toposort ~calls:Skip ast) with
  | [ st ] when op (nth st 0) = Op.Index ->
      row c (List.tl (src (nth st 0))) (nth st 1)
  | _ -> None

(* The rules for a kernel that is not streamed and takes no tensor core, the
   host's tile laid out for operands read from panels if [packed]. *)
let laid_out ~packed ~core_threads k =
  (* make a copy so it does not mutate the input *)
  let k = K.copy k in
  if on_host k then
    Option.iter (fun (m, _) -> share_decodes k m) (contraction k);
  group k;
  if K.group_for_reduces k <> 0 then begin
    unroll k;
    k
  end
  else begin
    upcast_masked k;
    if host_elementwise k then begin
      upcast_vectors k;
      if (K.ren k).has_local then locals k;
      k
    end
    else
      (* The kernel before [block], for a staged product's tile. *)
      let unblocked =
        if (K.ren k).staging = Async then Some (K.copy k) else None
      in
      (* The upcasts and the blocked layout of [k], its pads within [waste]:
         none, and where that does not block a GPU's contraction, [core_waste],
         each on a copy of [k]. *)
      let layout ~waste k =
        let four_first = four_first ~waste ~core_threads k in
        (k, block ~waste k (upcast_more ~packed ~waste ~four_first k))
      in
      let k, blocking =
        if not ((K.ren k).has_local && narrow k) then layout ~waste:no_waste k
        else
          match layout ~waste:no_waste (K.copy k) with
          | (_, Free) as unpadded -> (
              match layout ~waste:core_waste (K.copy k) with
              | _, Free -> unpadded
              | padded -> padded)
          | unpadded -> unpadded
      in
      (* The blocked tile, or the short one where the blocked tile's pads are
         refused: a target that states no units blocks every product
         {!product_four_first} lets through, and the short tile then takes those
         whose rows or columns pad too far for the blocked one, so that whether
         a product stages, and the order of its sums, follows no units. *)
      let staged u =
        match staged_product blocking (K.copy u) with
        | Some s -> Some s
        | None -> (
            match blocking with
            | Blocked (ra, rb) -> staged_product (Short (ra, rb)) u
            | Short _ | Free -> None)
      in
      match Option.bind unblocked staged with
      | Some s -> s
      | None ->
          (match blocking with
          | Free ->
              cut_long_reduce k;
              unroll k
          | Short _ | Blocked _ -> ());
          upcast_one k;
          (* A reduce split into threads lays the axes' threads as a blocked
             contraction's, short of the units or not. *)
          let blocked =
            match blocking with
            | Blocked (ra, rb) -> Some (ra, rb)
            | Short (ra, rb) when K.axes_of k [ Local ] <> [] -> Some (ra, rb)
            | Free | Short _ -> None
          in
          if (K.ren k).has_local then locals ?blocked k;
          k
  end

(* On the host a contraction takes the tile of whole vectors where panels then
   serve it ({!Stage.packs}): their lanes lie together, however their operands'
   do. *)
let general ~core_threads k =
  let tile ~packed = laid_out ~packed ~core_threads k in
  if not (budgeted k && Option.is_some (contraction k)) then tile ~packed:false
  else
    let k = tile ~packed:true in
    if Stage.packs (K.ren k) (K.ast k) then k else tile ~packed:false

let hand_coded_with ~core_threads k =
  (* A range of no trip leaves no work to share among lanes or threads, and the
     rules below take each range to run: an upcast of the outputs over an empty
     reduce reads vectors of its empty operands. *)
  let no_trip u =
    op u = Op.Range && Dtype.Value.(compare (vmax u) (of_int 0)) < 0
  in
  let marked = match arg (K.ast k) with Kernel i -> i.row | _ -> false in
  if List.exists no_trip (Nodes.to_list (backward_slice ~calls:Skip (K.ast k)))
  then K.copy k
  else if marked then
    match kernel_row (cores (K.ren k)) (K.ast k) with
    | Some r -> lay_row k r
    | None ->
        invalid_arg
          (Printf.sprintf "%s is a row kernel whose layout does not fit"
             (K.colored_shape k))
  else
    let s = streams k in
    (* A layout's guards upcast a copy in the columns layout, so they run only
       for a kernel the gates send to a stream. *)
    let layout =
      lazy
        (Option.bind s (fun s ->
             Option.map (fun l -> (s, l)) (streamed_layout k s)))
    in
    let streamed_as () = Option.map (stream k) (Lazy.force layout) in
    (* {!Opt.Tc} takes the kernel's first reduce: a core applies only where that
       is the contraction the streams weigh it against. *)
    let on_contraction =
      match (contraction k, K.reduceop k) with
      | Some (m, _), Some r -> nth r 0 == m
      | _ -> true
    in
    let core =
      lazy (if on_contraction then tensor_cores ~core_threads k else None)
    in
    (* Past [upcast_max] a stream reads its operand in several passes, which a
       core of two stages beats whatever its threads. A core of a decoded
       operand comes first wherever it holds the rows ({!core_from}). *)
    let core_first (w, _, reuse) =
      let decoded = Stage.decoded w in
      let past staged =
        Bigint.(gt reuse (of_int (core_from ~decoded ~staged)))
      in
      (* The least bound, a staged core's, is checked before the cores are
         tried, which the stream would otherwise pay for and discard. *)
      past true
      &&
      match Lazy.force core with
      | Some (_, staged) -> past staged
      | None -> false
    in
    let early_stream =
      match s with
      | Some s when early k s && not (core_first s) -> streamed_as ()
      | _ -> None
    in
    (* Past [stream_first] a decoded operand that no core takes streams too: the
       other rules share only their upcast of 4 rows, and decode each value in
       every other tile, 16 times at 64 rows. *)
    let late () =
      match s with
      | Some (w, _, reuse)
        when Bigint.(leq reuse (of_int stream_first)) || Stage.decoded w ->
          streamed_as ()
      | _ -> None
    in
    (* The guards decide the streams, so only the tensor cores are a true
       attempt: whether one applies is the rewrite itself. *)
    match early_stream with
    | Some k -> k
    | None -> (
        match Lazy.force core with
        | Some (tk, _) -> tk
        | None -> (
            match late () with Some k -> k | None -> general ~core_threads k))

let hand_coded_optimizations k =
  hand_coded_with ~core_threads:(K.ren k).core_threads k

(* The cores of [ren] that {!Opt.Tc} takes for a contraction of [dtype_in]
   operands accumulated in [dtype_out], whatever its extents. *)
let cores_of ren ~dtype_in ~dtype_out =
  List.filter
    (fun (tc : Tc.t) ->
      Dtype.equal tc.dtype_in dtype_in && Dtype.equal tc.dtype_out dtype_out)
    (taken_cores ren)

(* Whether a core comes before a stream of a contraction of two factors laid out
   along the reduce, the first of [rows] and the second of [outputs] free, each
   decoded from integers as [decoded] says: the factor that streams
   ({!first_streams}) comes after a core past its reuse ({!core_from}). *)
let comes_first ~decoded:(da, db) ~rows ~outputs =
  let first = first_streams (Int.compare outputs rows) ~along:(true, true) in
  min rows outputs > core_from ~decoded:(if first then da else db) ~staged:false

(* [rows] and [outputs] as a core's bound counts them, each a function of the
   core's tile along it: a decoded factor's pad of the extent it does not read
   is left out ({!pad_shared}), as in {!padded_within}. *)
let counted ~decoded:(da, db) ~rows ~outputs =
  let decoded =
    List.filter_map
      (fun (axis, d) -> if d then Some axis else None)
      [ (`Rows, da); (`Outputs, db) ]
  in
  let pad axis e d =
    if pad_shared ~extent:e decoded ~reads:(fun f -> f = axis) then
      (e + d - 1) / d * d
    else e
  in
  (pad `Rows rows, pad `Outputs outputs)

let core_fits_shape tc ~decoded ~rows ~outputs ~block =
  let n, m, k = Tc.dims tc in
  let rows', outputs' = counted ~decoded ~rows ~outputs in
  comes_first ~decoded ~rows ~outputs
  && (core_takes (n, m, k) (outputs' n, rows' m, block)
     || core_takes (n, m, k) (rows' n, outputs' m, block))

let core_fits ren ~decoded ~dtype_in ~dtype_out ~rows ~outputs ~block =
  List.exists
    (fun tc -> core_fits_shape tc ~decoded ~rows ~outputs ~block)
    (cores_of ren ~dtype_in ~dtype_out)

let core_rows ren ~decoded ~dtype_in ~dtype_out ~outputs ~block =
  (* The least multiple of the core's M that a core takes along M. Which factor
     streams turns on whether the rows are fewer than the outputs, so the
     multiples up to past [stream_first] are tried: past [stream_first] a core
     comes first wherever it does at all. *)
  let least (tc : Tc.t) =
    let n, m, k = Tc.dims tc in
    let takes rows =
      let rows', outputs' = counted ~decoded ~rows ~outputs in
      comes_first ~decoded ~rows ~outputs
      && core_takes (n, m, k) (outputs' n, rows' m, block)
    in
    let past e = ((e / m) + 1) * m in
    List.find_opt takes
      (List.init (past stream_first / m) (fun i -> (i + 1) * m))
  in
  List.fold_left
    (fun acc r -> Some (Option.fold ~none:r ~some:(min r) acc))
    None
    (List.filter_map least (cores_of ren ~dtype_in ~dtype_out))

let tile_rows = tile_rows
let tile_outputs = tile_outputs
let copy_entries = copy_entries
let held_registers = held_registers
let live_registers = live_registers
