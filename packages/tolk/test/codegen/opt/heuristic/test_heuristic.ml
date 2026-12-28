(* Tests of Tolk.Heuristic: the hand-coded optimisations of a real kernel are
   tinygrad's on each renderer, with its tensor cores and without, they leave
   the scheduler they are given as it was, and they keep what the kernel
   writes. *)

open Windtrap
open Tolk
module K = Postrange.Scheduler

(* Goldens

   renderers.tolk keeps its own table: it adds the columns [registers],
   [per_byte_first] and [thread_registers], facts of the host's and the GPUs'
   heuristics (D89, D187, D503) that upstream's renderers do not have.

   cases.tolk adds the column [entries]: the entries of DIVERGENCES.md that a
   row whose optimisations are not tinygrad's differs by, or that its kernel
   exists by where tinygrad has no such row, else [-]. *)

let renderers =
  List.map
    (fun cell -> (cell "renderer", Kernel_opts.renderer_of_row cell))
    (Golden.rows "renderers.golden")

let renderer name = List.assoc name renderers
let kernels = Hashtbl.create 32

let kernel name =
  match Hashtbl.find_opt kernels name with
  | Some k -> k
  | None ->
      let k = Golden.sink (name ^ ".golden") in
      Hashtbl.add kernels name k;
      k

type case = {
  name : string;
  kernel : string;
  renderer : string;
  context : string;
      (** The settings tinygrad ran under, which {!Kernel_opts.settings_of_cell}
          and {!Kernel_opts.target_of_cell} read. *)
  settings : Setting.binding list;
  opts : Opt.t list;  (** The optimisations the table records for this case. *)
}

let case_of_row cell =
  {
    name = cell "case";
    kernel = cell "kernel";
    renderer = cell "renderer";
    context = cell "context";
    settings = Kernel_opts.settings_of_cell (cell "context");
    opts = Kernel_opts.opts_of_cell (cell "opts");
  }

let recorded_cases = List.map case_of_row (Golden.rows "cases.golden")

let plain c = c.context = ""
let renderer_of c = Kernel_opts.target_of_cell c.context (renderer c.renderer)

(* The table was recorded without colours. *)
let optimize c =
  Setting.context
    (Setting.B (Setting.no_color, true) :: c.settings)
    (fun () ->
      Postrange.apply_opts ~hand_coded:Heuristic.hand_coded_optimizations
        (kernel c.kernel) (renderer_of c))

let size r =
  match Ops.vmax r with
  | `Int n -> Bigint.succ n
  | v -> failf "a range has the bound %a" (Testable.pp Dtypes.value) v

(* Choosing *)

(* The optimisations [optimize] records in its kernel's information. *)
let applied c =
  match Ops.arg (optimize c) with
  | Ops.Kernel info -> info.applied_opts
  | _ -> failf "%s: the optimised sink has no kernel information" c.name

(* The graph that these optimisations make of a kernel is Postrange's to hold:
   its goldens record each kind of optimisation, and each pair of kinds that a
   row here applies one after the other. *)
let table =
  cases "the table's optimisations are the optimised kernel's"
    ~id:(fun c -> c.name)
    recorded_cases
    (fun c -> equal (list Kernel_opts.opt) c.opts (applied c))

let named =
  let upstream = Hashtbl.create 1024 in
  List.iter
    (fun cell -> Hashtbl.add upstream (cell "case") cell)
    (Golden.upstream_rows "cases.golden");
  let is_upstream cell =
    match Hashtbl.find_opt upstream (cell "case") with
    | None -> false
    | Some row ->
        List.for_all
          (fun column -> String.equal (row column) (cell column))
          [ "kernel"; "renderer"; "context"; "opts" ]
  in
  cases "the table names the entries of each row that is not tinygrad's"
    ~id:(fun cell -> cell "case")
    (Golden.rows "cases.golden")
    (fun cell -> equal bool (is_upstream cell) (cell "entries" = "-"))

let leaves_its_argument =
  let kernels =
    List.sort_uniq String.compare (List.map (fun c -> c.kernel) recorded_cases)
  in
  cases "leaves the scheduler it is given as it was" ~id:Fun.id kernels
    (fun name ->
      (* Metal's case, or the host's for a kernel only the host optimises. *)
      let on =
        List.filter (fun c -> c.kernel = name && plain c) recorded_cases
      in
      let c =
        match List.find_opt (fun c -> c.renderer = "metal") on with
        | Some c -> c
        | None -> List.hd on
      in
      let k = K.v (kernel name) (renderer_of c) in
      K.convert_weak_to_global k;
      let ast = K.ast k in
      ignore (Heuristic.hand_coded_optimizations k);
      equal Uops.uop ast (K.ast k);
      equal (list Kernel_opts.opt) [] (K.applied_opts k))

(* [out[i] = a[i] + sum over k < [depth] of x[k]] over [rows] [i]: a sum that
   runs no trip at a depth of 0, a map of no output at 0 rows. *)
let ranged rows depth =
  let param slot size =
    Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32
  in
  let out = param 0 (max rows 1)
  and a = param 1 (max rows 1)
  and x = param 2 1 in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 0 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 1 ] in
  let sum = Ops.reduce (Ops.index x [ k ]) Op.Add [ k ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [
      Ops.end_
        (Ops.store (Ops.index out [ i ]) Ops.O.(Ops.index a [ i ] + sum))
        [ i ];
    ]

let empty_range =
  cases "a kernel holding a range of size 0 takes no optimisation"
    ~id:(fun (ren, (rows, depth)) ->
      Printf.sprintf "%d rows of %d terms on %s" rows depth ren)
    (List.concat_map
       (fun ren -> [ (ren, (64, 0)); (ren, (0, 64)) ])
       [ "cpu"; "avx2"; "cuda"; "metal" ])
    (fun (ren, (rows, depth)) ->
      let k = K.v (ranged rows depth) (renderer ren) in
      K.convert_weak_to_global k;
      equal (list Kernel_opts.opt) []
        (K.applied_opts (Heuristic.hand_coded_optimizations k)))

let core = Testable.make ~pp:Tc.pp ~equal:Tc.equal

(* [cores ren]'s tensor cores: [ren]'s that {!Renderer.takes_core} takes. *)
let cores_cases =
  let taken ren =
    let r = renderer ren in
    List.filter (Renderer.takes_core r) r.Renderer.tensor_cores
  in
  group "cores"
    [
      cases "states the cores the renderer takes" ~id:Fun.id
        [ "cpu"; "cuda"; "amd"; "metal" ] (fun ren ->
          equal (list core) (taken ren) (Heuristic.cores (renderer ren)).tensor);
      cases
        "states that a device runs a kernel's points at once where it has \
         local indices"
        ~id:fst renderers (fun (_, ren) ->
          equal bool ren.Renderer.has_local (Heuristic.cores ren).at_once);
    ]

(* Laws *)

(* What [k] writes, kept by its stores, which alone decide it: a kernel's cases
   compare against one reference, and renderers that choose the same
   optimisations make the same stores. *)
let writes =
  let known = Ops.Tbl.create 64 in
  fun k ->
    let stores = Ops.sink (Ops.src k) in
    match Ops.Tbl.find_opt known stores with
    | Some w -> w
    | None ->
        let w = Kernel_opts.writes stores in
        Ops.Tbl.add known stores w;
        w

(* The interpreter cannot evaluate a matrix multiply-accumulate, which a tensor
   core used in full makes. *)
let evaluable c =
  not
    (List.exists
       (function Opt.Tc { use_tc = 1; _ } -> true | _ -> false)
       c.opts)

(* Kernels pinned by the table alone: their writes would take past 0.7 s on
   fudge (2026-11-26). The interpreter takes 200 to 1800 ns a step of a kernel's
   ranges, and the law evaluates the kernel and each distinct optimised kernel,
   two to four. The first are named with their steps and the seconds one
   evaluation took, or the law did. The rest each close one reduce inside nested
   ranges, so their steps are the product of their ranges, past 2^21: at 200 ns
   a step, two evaluations take past 0.8 s. *)
let unevaluated =
  [
    ("paired_products", "524288 steps, 0.39 s");
    ("tangent_products", "819200 steps, 0.77 s");
    ("sum_rows_240", "983040 steps, the law 0.72 s");
    ("add_large", "1048576 steps, 0.53 s");
    ("batched_matmul_half", "1048576 steps, 0.63 s");
    ("q8_0_partial", "1048576 steps, 0.48 s");
    ("routed_own", "1048576 steps, 1.00 s");
    ("routed_tiles", "1048576 steps, 1.02 s");
    ("gpt_oss_kv", "1474560 steps, 0.87 s");
    ("matmul", "2097152 steps, 0.77 s");
    ("matmul_half", "2097152 steps, 0.99 s");
    ("scores", "2097152 steps, 0.99 s");
    ("vecmat_long", "2097152 steps, 0.95 s");
    ("sum_rows_eight", "eight sums of 2^16 values, the law 24 s");
  ]
  @ List.map
      (fun name -> (name, "past 2^21 iterations"))
      [
        "routed_at_bound";
        "routed_past_bound";
        "matmul_48";
        "vecmat_1000";
        "attention_values";
        "matmul_256";
        "matmul_256_kt";
        "matmul_long";
        "matvec";
        "routed_shared";
        "scores_masked";
        "sum_rows_16384";
        "sum_rows_long";
        "vecmat";
        "vecmat_decoded";
        "vecmat_normed";
        "vecmat_of_cast";
        "vecmat_of_exp";
        "conv";
        "conv_half";
        "matmul_440";
        "column_sums";
        "matmul_256_kt_128";
        "matvec_tall";
        "gpt_oss_qkv";
        "matmul_1000";
        "matmul_half_256";
        "routed_by_argmax";
        "vecmat_wide";
        "routed_run_128";
        "routed_run_16";
        "routed_run_32";
        "routed_run_64";
        "batched_768";
        "batched_768_biased";
        "matmul_768";
        "two_batches_768";
        "two_batches_768_biased";
        "gpt_oss_down";
        "readout";
        "gpt_oss_gate_up";
        "heads_projection";
        "heads_projection_biased";
        "matmul_half_512";
        "matmul_half_variable";
        "scores_masked_1536";
        "matmul_half_1280x2560";
        "scores_biased";
        "scores_biased_first";
        "matmul_half_1024";
        "matmul_bf16_5760";
      ]

(* Each kernel's cases, a test each: the optimised kernel writes what the kernel
   writes. *)
let keeps_kernel_writes =
  let kernels =
    List.sort_uniq String.compare
      (List.filter_map
         (fun c ->
           if evaluable c && not (List.mem_assoc c.kernel unevaluated) then
             Some c.kernel
           else None)
         recorded_cases)
  in
  let keeps c =
    test c.name (fun () ->
        equal (list Kernel_opts.write)
          (writes (kernel c.kernel))
          (writes (optimize c)))
  in
  group "keeps a kernel's writes"
    (List.map
       (fun name ->
         group name
           (List.map keeps
              (List.filter
                 (fun c -> c.kernel = name && evaluable c)
                 recorded_cases)))
       kernels)

(* Streaming *)

let bigint =
  Testable.with_compare Bigint.compare
    (Testable.make ~pp:Bigint.pp_print ~equal:Bigint.equal)

(* The cases of a GPU renderer under no setting, their kernel as the heuristic
   receives it and as it leaves it. A worker makes them when a test first reads
   them; the process that runs no test does not. *)
let gpu_cases =
  lazy
    (List.filter_map
       (fun c ->
         if c.renderer = "cpu" || c.renderer = "avx2" || not (plain c) then None
         else
           let k = K.v (kernel c.kernel) (renderer_of c) in
           K.convert_weak_to_global k;
           Some (c, k, Heuristic.hand_coded_optimizations k))
       recorded_cases)

let ranges_at k ~reduce types =
  List.map (List.nth (K.rngs k)) (K.axes_of ~reduce k types)

(* The accesses [o] computes from, outside the reduces it reads. *)
let accesses o =
  List.filter
    (fun u -> Ops.op u = Op.Index)
    (Ops.toposort ~calls:Skip ~gate:(fun u -> Ops.op u <> Op.Reduce) o)

let buffers o = List.map (fun a -> Ops.nth a 0) (accesses o)

(* The bytes of the buffers that [o]'s accesses read, each once and at its
   largest size, or [None] where one is not a parameter. *)
let read_bytes o =
  let buffers =
    List.fold_left
      (fun acc b -> if List.memq b acc then acc else b :: acc)
      [] (buffers o)
  in
  List.fold_left
    (fun acc b ->
      match acc with
      | Some n when Ops.op b = Op.Param ->
          Some (n + (Dtype.itemsize (Ops.dtype b) * Shape.max_numel b))
      | _ -> None)
    (Some 0) buffers

(* [k]'s contraction: of its reduces that sum a product of two computations of
   accesses, neither reading a reduce that runs in a range the sum closes, the
   one whose operands read the most bytes of their buffers, one reading a buffer
   not a parameter first and the first of equal ones. Where [weak], a kernel
   before its optimisations, the sum runs over at least one of [k]'s weak axes;
   an optimised kernel's may have none left. *)
let contraction ?(weak = true) k =
  let reads_reduce_in r o =
    List.exists
      (fun u ->
        Ops.op u = Op.Reduce
        && List.exists
             (fun c -> Ops.Nodes.mem c (Ops.ranges u))
             (List.tl (Ops.src r)))
      (Ops.toposort ~calls:Skip o)
  in
  let weak_axes = ranges_at k ~reduce:true [ Weak ] in
  let sums r =
    (match Ops.arg r with Reduce { op = Op.Add; _ } -> true | _ -> false)
    && Ops.op (Ops.nth r 0) = Op.Mul
    && ((not weak)
       || List.exists (fun u -> List.memq u weak_axes) (List.tl (Ops.src r)))
    && List.for_all
         (fun o -> accesses o <> [] && not (reads_reduce_in r o))
         (Ops.src (Ops.nth r 0))
  in
  let before a b =
    match (a, b) with
    | None, Some _ -> true
    | Some a, Some b -> a > b
    | _, None -> false
  in
  List.fold_left
    (fun best r ->
      let bytes = read_bytes (Ops.nth r 0) in
      match best with
      | Some (_, b) when not (before bytes b) -> best
      | _ -> Some (r, bytes))
    None
    (List.filter sums (K.reduceops k))
  |> Option.map fst

(* The operands of [k]'s contraction. *)
let operands ?weak k =
  Option.map
    (fun r ->
      let m = Ops.nth r 0 in
      (Ops.nth m 0, Ops.nth m 1))
    (contraction ?weak k)

(* The outputs that share each element of [o] along the axes of [k] of a role
   in [types]: an axis [o] does not read counts its size, one it reads only
   as its quotient by [d] counts [d]. *)
let reuse k types o =
  let along r =
    if not (Ops.Nodes.mem r (Ops.ranges o)) then size r
    else
      let readers =
        List.filter
          (fun u -> List.memq r (Ops.src u))
          (Ops.Nodes.to_list (Ops.backward_slice_with_self ~calls:Skip o))
      in
      let divisor u =
        if Ops.op u = Op.Div && Ops.op (Ops.nth u 1) = Op.Const then
          match Ops.value (Ops.nth u 1) with `Int d -> Some d | _ -> None
        else None
      in
      match List.map divisor readers with
      | Some d :: rest when List.for_all (Option.equal Bigint.equal (Some d)) rest
        ->
          d
      | _ -> Bigint.one
  in
  List.fold_left
    (fun n r -> Bigint.mul n (along r))
    Bigint.one
    (ranges_at k ~reduce:false types)

(* Whether [o] streams a contraction: its threads split a contracted axis
   before any unroll of one, without grouping from the top or a tensor core.
   A contraction in registers whose operands are both laid out along its
   reduce splits into threads what its unroll leaves of it. A range a split
   makes is numbered after every other, so the first made is the least. *)
let streams o =
  let first types =
    List.sort Stdlib.compare
      (List.map Ops.axis_id (ranges_at o ~reduce:true types))
  in
  let before_unroll =
    match (first [ Local ], first [ Upcast ]) with
    | [], _ -> false
    | _ :: _, [] -> true
    | l :: _, u :: _ -> l < u
  in
  before_unroll
  && not
       (List.exists
          (function
            | Opt.Tc _ | Opt.Split { top = true; _ } -> true | _ -> false)
          (K.applied_opts o))

(* An optimised kernel, printed as the optimisations it took. *)
let optimised = Testable.contramap K.applied_opts (list Kernel_opts.opt)

(* [o] is [claim]: [p o] holds. *)
let shows ?msg claim p o = satisfies ?msg ~claim optimised p o

(* [o] is not [claim]: [p o] does not hold. *)
let lacks ?msg claim p o =
  satisfies ?msg ~claim:("not " ^ claim) optimised (fun o -> not (p o)) o

let cored o =
  List.exists (function Opt.Tc _ -> true | _ -> false) (K.applied_opts o)

(* The main access of the streamed operand [w] of [o]: the one with a range of
   unit stride whose ranges of unit or constant stride that a contraction
   closes span the most bytes. *)
let main_access o w =
  let red = ranges_at o ~reduce:true [] in
  let terms a = Ops.split_uop (Ops.get_idx (Ops.nth a 1)) Op.Add in
  let range t =
    if Ops.op t = Op.Range then Some t
    else if Ops.op t = Op.Mul && Ops.op (Ops.nth t 1) = Op.Const
            && Ops.op (Ops.nth t 0) = Op.Range
    then Some (Ops.nth t 0)
    else None
  in
  let bytes a =
    List.fold_left
      (fun n t ->
        match range t with
        | Some r when List.memq r red -> Bigint.mul n (size r)
        | _ -> n)
      (Bigint.of_int (Dtype.itemsize (Ops.dtype a)))
      (terms a)
  in
  List.fold_left
    (fun best a ->
      match best with
      | Some b when Bigint.compare (bytes b) (bytes a) >= 0 -> best
      | _ -> Some a)
    None
    (List.filter
       (fun a -> List.exists (fun t -> Ops.op t = Op.Range) (terms a))
       (accesses w))

(* Whether the main access of [o] in [k] reads a contracted range at unit
   stride: of two operands of equal reuse, that one is streamed. *)
let along_reduce k o =
  match main_access k o with
  | None -> false
  | Some a ->
      let red = ranges_at k ~reduce:true [] in
      List.exists
        (fun t -> Ops.op t = Op.Range && List.memq t red)
        (Ops.split_uop (Ops.get_idx (Ops.nth a 1)) Op.Add)

(* The streamed operand of [k] and its reuse, and the same operand in the
   kernel [o] the heuristic makes of [k]. *)
let streamed k o =
  match (operands k, operands ~weak:false o) with
  | Some (a, b), Some (a', b') ->
      let ra = reuse k [ Global ] a and rb = reuse k [ Global ] b in
      let c = Bigint.compare ra rb in
      let w, r =
        if c < 0 || (c = 0 && (along_reduce k a || not (along_reduce k b)))
        then (a, ra)
        else (b, rb)
      in
      let same x = buffers x = buffers w in
      if same a' then Some (w, r, a') else if same b' then Some (w, r, b') else None
  | _ -> None

let rec largest_divisor n at_most =
  if at_most <= 1 then 1
  else if Bigint.(equal (rem n (of_int at_most)) zero) then at_most
  else largest_divisor n (at_most - 1)

let streamed_cases_all =
  lazy
    (List.filter_map
       (fun (c, k, o) ->
         if streams o then Option.map (fun s -> (c, k, o, s)) (streamed k o)
         else None)
       (Lazy.force gpu_cases))

(* The cases streamed along the reduce, the rows layout, whose lanes and
   unroll the laws below state. *)
let streamed_cases =
  lazy
    (List.filter
       (fun (_, k, _, (w, _, _)) -> along_reduce k w)
       (Lazy.force streamed_cases_all))

let id (c, _, _, _) = c.name

(* The test [name] that [law] holds of each case of [l], the cases the optimised
   kernels pick, made when it runs: a subtest each, named by [id]. *)
let each name ~id l law =
  test name (fun () ->
      let rows = Lazy.force l in
      greater int ~msg:"rows" ~than:0 (List.length rows);
      List.iter (fun c -> subtest (id c) (fun () -> law c)) rows)

(* Each element of the streamed operand feeds [r] outputs, and a thread holds
   the largest share of them up to 16 that divides [r]: what is left of its
   reuse, outside the thread's lanes, is [r] divided by that share, each of
   them a pass over it. *)
let loads_once_a_tile =
  each
    "the streamed operand's reuse outside a thread is its reuse over its tile"
    ~id streamed_cases_all (fun (_, _, o, (_, r, w')) ->
      let tile = largest_divisor r 16 in
      equal bigint
        (Bigint.div r (Bigint.of_int tile))
        (reuse o [ Global; Local ] w'))

(* The value of the index [i] with the ranges of [at] at their values and
   every other range and value it reads, loaded or reduced, at 0. *)
let value_at i at =
  let zero = Ops.const (`Int Bigint.zero) in
  let others =
    List.filter_map
      (fun u ->
        if Ops.op u = Op.Index || Ops.op u = Op.Reduce then Some (u, zero)
        else if Ops.op u = Op.Range && not (List.mem_assq u at) then
          Some (u, zero)
        else None)
      (Ops.Nodes.to_list (Ops.backward_slice ~calls:Skip i))
  in
  let at =
    List.map (fun (r, v) -> (r, Ops.const (`Int (Bigint.of_int v)))) at
  in
  Shape.sym_infer (Sym (Ops.substitute ~calls:Skip ~pass:Fixed_point i (at @ others))) []

(* The stride of the range [r] in the index [i]: how far its address moves
   when [r] moves from 0 to 1, if it moves. *)
let stride r i =
  if not (Ops.Nodes.mem r (Ops.backward_slice ~calls:Skip i)) then None
  else
    match value_at i [ (r, 1) ] - value_at i [] with
    | 0 -> None
    | s -> Some (Bigint.of_int s)

(* The bytes one load of the main access of [w] reads across the SIMD group
   of [o]'s first [simd_lanes] threads, the first local axis the fastest,
   each thread reading the vector of the upcast ranges of the index of lesser
   stride than its local ones, its other ranges and the values it reads at
   0. *)
let simd_lanes = 32

let group_bytes o w =
  match main_access o w with
  | None -> failf "the streamed operand has no access of a unit stride"
  | Some a ->
      let i = Ops.get_idx (Ops.nth a 1) in
      let locals = List.map (List.nth (K.rngs o)) (K.axes_of o [ Local ]) in
      let strides rs = List.filter_map (fun r -> stride r i) rs in
      let least =
        List.fold_left
          (fun m s -> if Bigint.compare s m < 0 then s else m)
          (Bigint.of_int max_int) (strides locals)
      in
      let vector =
        List.filter
          (fun r ->
            match stride r i with
            | Some s -> Bigint.compare s least < 0
            | None -> false)
          (List.map (List.nth (K.rngs o)) (K.axes_of o [ Upcast ]))
      in
      (* thread [t] of the group: its index along each local axis *)
      let thread t =
        fst
          (List.fold_left
             (fun (acc, t) r ->
               let n = Bigint.to_int (size r) in
               ((r, t mod n) :: acc, t / n))
             ([], t) locals)
      in
      let threads =
        min simd_lanes
          (List.fold_left (fun n r -> n * Bigint.to_int (size r)) 1 locals)
      in
      let rec combos = function
        | [] -> [ [] ]
        | r :: rest ->
            List.concat_map
              (fun c -> List.init (Bigint.to_int (size r)) (fun v -> (r, v) :: c))
              (combos rest)
      in
      let width = Dtype.itemsize (Ops.dtype a) in
      List.concat_map
        (fun t ->
          List.concat_map
            (fun v ->
              let first = width * value_at i (thread t @ v) in
              List.init width (fun b -> first + b))
            (combos vector))
        (List.init threads Fun.id)

(* A SIMD group's load of the streamed operand touches the fewest 32-byte
   sectors, memory's unit of transfer, that hold its bytes, one more where
   they start inside a sector. *)
let sector = 32

let coalesces =
  each
    "a SIMD group's load of an operand streamed along the reduce reads whole \
     sectors"
    ~id streamed_cases (fun (_, _, o, (_, _, w')) ->
      let bytes = List.sort_uniq Int.compare (group_bytes o w') in
      let sectors =
        List.sort_uniq Int.compare (List.map (fun b -> b / sector) bytes)
      in
      less Testable.int
        ~than:(((List.length bytes + sector - 1) / sector) + 2)
        (List.length sectors))

(* A thread unrolls the loop of its streamed operand's contracted ranges of
   least stride, what the lanes leave of the reduce, by its largest divisor
   up to 8, or 4 when it holds rows that reuse each element: the unrolled
   lanes times the loop they leave, whose stride in the main access is theirs
   times their count, or the loop itself where nothing is unrolled. A kernel
   of rows not held that runs [t] threads, fewer than its renderer's
   [stream_threads] [S], takes up to [ceil (8 S / t)], at most 32. *)
let unrolls_in_flight =
  (* The cases the law weighs, each of which some row reaches. *)
  let labels =
    [
      "a kernel of fewer threads than stream_threads";
      "a contracted loop is left";
      "a loop left beside an unroll";
    ]
  in
  let law reaches =
   fun (_, k, o, (_, r, w')) ->
    let threads =
      List.fold_left
        (fun n r ->
          match (n, Shape.known_size (Ops.Sym (Ops.nth r 0))) with
          | Some n, Some s -> Some (n * Bigint.to_int s)
          | _ -> None)
        (Some 1)
        (ranges_at o ~reduce:false [ Global; Local; Warp ]
        @ ranges_at o ~reduce:true [ Global; Local; Warp ])
    in
    let most = (K.ren o).stream_threads in
    let cap =
      match threads with
      | _ when not Bigint.(equal r one) -> 4
      | Some t -> max 8 (min 32 (((8 * most) + t - 1) / t))
      | None -> 8
    in
    reaches "a kernel of fewer threads than stream_threads"
      (Bigint.(equal r one)
      && match threads with Some t -> t < most | None -> false);
    let ids = List.map Ops.axis_id (K.rngs k) in
    let a =
      match main_access o w' with
      | Some a -> a
      | None -> failf "the streamed operand has no access of a unit stride"
    in
    let i = Ops.get_idx (Ops.nth a 1) in
    let unrolled =
      List.filter
        (fun u ->
          (not (List.mem (Ops.axis_id u) ids)) && Option.is_some (stride u i))
        (ranges_at o ~reduce:true [ Upcast ])
    in
    let contracted =
      match contraction ~weak:false o with
      | Some r -> List.tl (Ops.src r)
      | None -> []
    in
    let loops =
      List.filter_map
        (fun l ->
          if List.memq l contracted then
            Option.map (fun s -> (s, l)) (stride l i)
          else None)
        (ranges_at o ~reduce:true [ Weak; Loop ])
    in
    (* Where the lanes take the reduce whole, nothing is left to unroll: a loop
       left behind the unroll is what the law weighs. *)
    reaches "a contracted loop is left" (loops <> []);
    reaches "a loop left beside an unroll" (loops <> [] && unrolled <> []);
    match unrolled with
    | [] -> (
        match List.sort (fun (s, _) (t, _) -> Bigint.compare s t) loops with
        | [] -> ()
        | (_, l) :: _ -> equal Testable.int 1 (largest_divisor (size l) cap))
    | u :: _ ->
        let n = size u in
        let s = Option.get (stride u i) in
        let left =
          List.fold_left
            (fun m (t, l) ->
              if Bigint.equal t (Bigint.mul n s) then size l else m)
            Bigint.one loops
        in
        equal Testable.int
          (largest_divisor (Bigint.mul n left) cap)
          (Bigint.to_int n)
  in
  test
    "the unroll is the largest divisor of its loop up to 8, 4 with reuse, more \
     in fewer threads" (fun () ->
      let reached = ref [] in
      let reaches label cond = if cond then reached := label :: !reached in
      List.iter
        (fun c -> subtest (id c) (fun () -> law reaches c))
        (Lazy.force streamed_cases);
      equal ~msg:"the cases reached" (list string) labels
        (List.filter (fun l -> List.mem l !reached) labels))

(* A thread loads at once the values of its other operand along a contracted
   range that the lanes leave and along which the other operand is laid out
   at unit stride, where its values there fit one load of 16 bytes and a
   SIMD group's lanes load one of them across more than a 128-byte line: a
   range of a byte's values, such as MXFP4's two, which a float32 operand
   reads as [2 byte + v], is unrolled whole, so that no loop over it is
   left. *)
let loads_together =
  (* The cases the law weighs, each of which some row reaches. *)
  let labels = [ "a byte's values unrolled" ] in
  let law reaches =
   fun (_, _, o, (_, _, w')) ->
    let x' =
      match operands ~weak:false o with
      | Some (a, b) -> if a == w' then b else a
      | None -> failf "the streamed kernel sums no product"
    in
    let locals = ranges_at o ~reduce:true [ Local ] in
    let lanes = List.map Ops.axis_id locals in
    (* the bytes a SIMD group's lanes span loading one value of [a], each lane a
       step of the fastest of them along [a] *)
    let span a =
      let i = Ops.get_idx (Ops.nth a 1) in
      let width = Bigint.of_int (simd_lanes * Dtype.itemsize (Ops.dtype a)) in
      match List.filter_map (fun l -> stride l i) locals with
      | [] -> Bigint.zero
      | s :: rest ->
          Bigint.mul width
            (List.fold_left
               (fun m s -> if Bigint.compare s m < 0 then s else m)
               s rest)
    in
    let together l a =
      let bytes =
        Bigint.(mul (size l) (of_int (Dtype.itemsize (Ops.dtype a))))
      in
      stride l (Ops.get_idx (Ops.nth a 1)) = Some Bigint.one
      && Bigint.(leq bytes (of_int 16))
      && Bigint.(gt (span a) (of_int 128))
    in
    let left =
      List.filter
        (fun l ->
          (not (List.mem (Ops.axis_id l) lanes))
          && List.exists (together l) (accesses x'))
        (ranges_at o ~reduce:true [ Weak; Loop ])
    in
    reaches "a byte's values unrolled"
      (List.exists
         (fun l ->
           (not (List.mem (Ops.axis_id l) lanes))
           && List.exists (together l) (accesses x'))
         (ranges_at o ~reduce:true [ Upcast ]));
    equal (list Testable.string) [] (List.map Ops.range_str left)
  in
  test "no loop is left over the other operand's values of one load" (fun () ->
      let reached = ref [] in
      let reaches label cond = if cond then reached := label :: !reached in
      List.iter
        (fun c -> subtest (id c) (fun () -> law reaches c))
        (Lazy.force streamed_cases);
      equal ~msg:"the cases reached" (list string) labels
        (List.filter (fun l -> List.mem l !reached) labels))

(* A contraction of little reuse streams, the quantised matrices of a block
   range of unit stride among them, before a tensor core up to a reuse of 32
   when it sums 256 values or more and does at most 64 multiply-adds per byte
   of its streamed operand's buffers; past that reuse, with a shorter sum, or
   with blocks of rows that share their matrices past 64 a byte, the core
   takes it. A core takes blocks of 16 rows of a decoded matrix whatever
   their multiply-adds a byte, as its tile holds them. *)
let applies =
  let expect = [
    ("q8_0_blocks_cuda", true); ("gguf_mxfp4_cuda", true);
    ("mxfp4_m12_cuda", true); ("vecmat_decoded_cuda", true);
    ("gpt_oss_gate_up_cuda", true); ("rows_m4_cuda", true);
    ("rows_m12_cuda", true); ("rows_m32_cuda", true);
    ("rows_m32_amd", true); ("shared_keys_cuda", true);
    ("routed_tiles_cuda", false); ("rows_short_cuda", false);
    ("routed_own_cuda", false); ("routed_shared_cuda", false);
    ("routed_at_bound_cuda", false); ("routed_past_bound_cuda", false);
  ] in
  cases "a contraction streams up to a reuse of 32, before a tensor core"
    ~id:fst expect (fun (name, streamed) ->
      let _, _, o =
        List.find (fun (c, _, _) -> c.name = name) (Lazy.force gpu_cases)
      in
      (if streamed then shows else lacks) "streamed" streams o)

(* What a product reads of [x]: its element, the element divided by one of
   [i]'s, or ReLU of the element as nx computes it on a bfloat16, its bits
   through an integer, the sign selected, and rounded to a bfloat16 again,
   as a feed-forward layer's second product reads its hidden values; or a
   norm's affine output, the bfloat16 of [x·γ + β] for float32 [x], [γ] and
   [β], with [γ] and [β] along the sum, [x[i, k] γ[k] + β[k]], as a
   projection reads a LayerNorm's output ([Affine]), or along the rows,
   [x[k, i] γ[i] + β[i]], as the projection's weight gradient reads it
   ([Affine_rows]). *)
type operand = Loaded | Divided | Relu | Affine | Affine_rows

(* [out[i, j] = sum_k x[i, k] w[j, k]] over [rows] rows of [cols] columns and
   [depth] terms, of bfloat16 operands summed in float32, as rune compiles a
   product, [x] read as [operand] says and [w] of type [matrix], laid out by
   its rows, or by its columns, [w[k, j]], where [by_columns]. *)
let dense ?(operand = Loaded) ?(matrix = Dtype.Bfloat16) ?(by_columns = false)
    ?(ids = (1, 2)) rows cols depth =
  let open Ops.O in
  let param slot size dt = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let affine = operand = Affine || operand = Affine_rows in
  let out = param 0 Stdlib.(rows * cols) Dtype.Bfloat16
  and x =
    param 1 Stdlib.(rows * depth)
      (if affine then Dtype.Float32 else Dtype.Bfloat16)
  and w = param 2 Stdlib.(cols * depth) matrix
  and norm = param 3 rows Dtype.Float32
  and gamma = param 4 (if operand = Affine then depth else rows) Dtype.Float32
  and beta = param 5 (if operand = Affine then depth else rows) Dtype.Float32 in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ fst ids ]
  and j = Ops.range ~axis_type:Weak (Ops.Int cols) [ snd ids ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 0 ] in
  let ld p at = Ops.cast (Ops.index p [ at ]) Dtype.Float32 in
  let a =
    if operand = Affine_rows then Ops.index x [ (k * int rows) + i ]
    else if affine then Ops.index x [ (i * int depth) + k ]
    else ld x ((i * int depth) + k)
  in
  let affine at =
    Ops.cast
      (Ops.cast ((a * Ops.index gamma [ at ]) + Ops.index beta [ at ]) Bfloat16)
      Float32
  in
  let a =
    match operand with
    | Loaded -> a
    | Affine -> affine k
    | Affine_rows -> affine i
    | Divided -> a / Ops.index norm [ i ]
    | Relu ->
        let u32 n = Ops.int ~dtype:Uint32 n in
        let sign = Ops.where (Ops.float 0. < a) (u32 0xffffffff) (u32 0) in
        let relu = Ops.bitwise_and (Ops.bitcast a Uint32) sign in
        Ops.cast (Ops.cast (Ops.bitcast relu Float32) Bfloat16) Float32
  in
  let at = if by_columns then (k * int cols) + j else (j * int depth) + k in
  let sum = Ops.reduce (a * ld w at) Add [ k ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [
      Ops.end_
        (Ops.store
           (Ops.index out [ (i * int cols) + j ])
           (Ops.cast sum Dtype.Bfloat16))
        [ i; j ];
    ]

(* The most threads a workgroup holds on every GPU target: a CUDA block's
   1024 (the CUDA guide's "Maximum number of threads per block"), an AMD
   workgroup's (HIP's hardware features, CDNA's waves of 64 included) and an
   Apple threadgroup's (Metal's feature set tables). *)
let block_threads = 1024

(* The GPU targets' own renderers, CDNA's gfx942 among them. *)
let block_targets =
  List.map
    (fun t -> Cstyle.without_compiler (Kernel_calls.target_of_string t))
    [
      "CUDA:CUDA:sm_89"; "METAL:METAL:Apple9"; "AMD:HIP:gfx1201";
      "AMD:HIP:gfx942";
    ]

(* A product of [rows] rows of [cols] columns over [depth] terms on [ren],
   its matrix laid out by its rows or by its columns. *)
type block_case = {
  b_ren : Renderer.t;
  b_by_columns : bool;
  b_rows : int;
  b_cols : int;
  b_depth : int;
}

let pp_block_case ppf c =
  Format.fprintf ppf "%d by %d over %d, by %s, on %s:%s" c.b_rows c.b_cols
    c.b_depth
    (if c.b_by_columns then "columns" else "rows")
    c.b_ren.target.device c.b_ren.target.arch

(* Rows of a decode step to a prefill's few dozen, and columns and terms of
   the products that the layouts of few and of many outputs take, powers of
   two and gpt-oss's 2880 among them. *)
let block_case =
  let open Gen in
  let extent =
    frequency
      [
        (2, map (fun e -> 1 lsl e) (int_range 6 12));
        (1, of_list [ 2880; 5760; 720; 1000 ]);
      ]
  in
  let* b_ren = of_list block_targets in
  let* b_by_columns = bool in
  let* b_rows = frequency [ (2, constant 1); (1, int_range 2 16) ] in
  let* b_cols = extent in
  let+ b_depth = extent in
  { b_ren; b_by_columns; b_rows; b_cols; b_depth }

(* The threads of a SIMD group: a CUDA warp's 32, an AMD wave's 64 on gfx9
   and 32 from gfx10 (HIP's [warpSize]: "AMD devices return 64 for gfx9 and
   32 for gfx10 and above"), and a Metal SIMD group's 32. *)
let simd_cases =
  [
    ("CUDA:CUDA:sm_89", 32); ("AMD:HIP:gfx942", 64); ("AMD:HIP:gfx1201", 32);
    ("METAL:METAL:Apple9", 32);
  ]

(* A decode step's product of one row by 8192 columns over 256 terms, streamed
   along its matrix's rows, splits its reduce into a SIMD group's threads, which
   loop over none of it: one SIMD group takes a row. *)
let rows_take_simd =
  cases "a product streamed by its rows reduces over a SIMD group's threads"
    ~id:fst simd_cases (fun (t, simd) ->
      let ren = Cstyle.without_compiler (Kernel_calls.target_of_string t) in
      let s = K.v (dense 1 8192 256) ren in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      shows "streamed" streams o;
      equal int simd
        (List.fold_left
           (fun n r -> n * Bigint.to_int (size r))
           1
           (ranges_at o ~reduce:true [ Local ])))

(* A decode step's product of few rows, streamed along its matrix's rows, keeps
   more loads in flight a thread where it runs fewer threads than the renderer's
   [stream_threads] [S]: [t] threads unroll what their lanes and SIMD groups
   leave of the reduce by its largest divisor up to [ceil (8 S / t)], at most
   32. gpt-oss's router, 32 rows of 2880, leaves 90 values to the lanes on CUDA,
   which 30 of 1024 threads would not hold in one trip: two SIMD groups take
   each row, 2048 threads, and each unrolls 15 of its 45 values. On gfx942,
   whose waves are 64 threads, its lanes leave 45, which no 2 divides: 2048
   threads unroll 15. 512 rows of 4096 leave 128, split over 4 SIMD groups:
   65536 threads unroll 8 of 32, on CUDA and on Apple9, whose [S] is 16384. 1000
   and 2880 rows of 2880 split their 90 over 2 and unroll 5 of 45, its largest
   divisor up to 8, as many threads do. 260 rows of 512 run 8320 threads, whose
   unroll of 32 takes the 16 values the lanes leave in one trip: one SIMD group
   takes a row and unrolls 16. *)
let rows_in_flight =
  let cases_of t = List.map (fun (shape, unroll) -> ((t, shape), unroll)) in
  cases
    "a product streamed by its rows of few threads keeps their loads in \
     flight"
    ~id:(fun ((t, (n, k)), _) -> Printf.sprintf "%s, %d rows of %d" t n k)
    (cases_of "CUDA:CUDA:sm_89"
       [
         ((32, 2880), 15);
         ((512, 4096), 8);
         ((1000, 2880), 5);
         ((2880, 2880), 5);
         ((260, 512), 16);
       ]
    @ cases_of "AMD:HIP:gfx942" [ ((32, 2880), 15) ]
    @ cases_of "METAL:METAL:Apple9" [ ((32, 2880), 15); ((512, 4096), 8) ])
    (fun ((t, (cols, depth)), unroll) ->
      let ren = Cstyle.without_compiler (Kernel_calls.target_of_string t) in
      let s = K.v (dense 1 cols depth) ren in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      shows "streamed" streams o;
      equal int unroll
        (List.fold_left
           (fun n r -> n * Bigint.to_int (size r))
           1
           (ranges_at o ~reduce:true [ Upcast ])))

(* [sum over b, j of x[32 b + j] d[i, b] q[i, b, j]] over [blocks] blocks of 32
   values, rows of [row_bytes] bytes: a row by a Q8_0 matrix, as rune compiles
   it. Each block of a row's 32 values stores its float16 scale [d], in two
   bytes, then its 32 signed bytes [q]. *)
let q8_0_sum ?x_row ~x ~q ~row_bytes i b j =
  let open Ops.O in
  let at = (b * int 32) + j in
  let at = match x_row with Some r -> r + at | None -> at in
  let block = (i * int row_bytes) + (b * int 34) in
  let byte at = Ops.cast (Ops.index q [ at ]) Dtype.Uint16 in
  let scale =
    Ops.bitcast
      (byte block + Ops.shl (byte (block + int 1)) (Ops.int ~dtype:Uint16 8))
      Float16
  in
  let code =
    Ops.bitcast
      (Ops.index q [ (b * int 34) + j + (i * int row_bytes) + int 2 ])
      Int8
  in
  let ld v = Ops.cast v Dtype.Float32 in
  Ops.reduce (ld (Ops.index x [ at ]) * (ld code * ld scale)) Add [ b; j ]

(* [out[i] = q8_0_sum] over [rows] rows of [depth] terms: one bfloat16 row by a
   Q8_0 matrix. *)
let q8_0 rows depth =
  let blocks = depth / 32 in
  let row_bytes = blocks * 34 in
  let param slot size dt = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let out = param 0 rows Dtype.Bfloat16
  and x = param 1 depth Dtype.Bfloat16
  and q = param 2 (rows * row_bytes) Dtype.Uint8 in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 2 ]
  and b = Ops.range ~axis_type:Weak (Ops.Int blocks) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int 32) [ 1 ] in
  let sum = q8_0_sum ~x ~q ~row_bytes i b j in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) (Ops.cast sum Bfloat16)) [ i ] ]

(* A matrix's format: dense values of a type, or Q8_0's blocks. *)
type format = Dense of Dtype.t | Q8_0

(* One row by a matrix of [s_rows] rows of [s_depth] values of [s_format] on
   [s_ren]. *)
type split_case = {
  s_ren : Renderer.t;
  s_format : format;
  s_rows : int;
  s_depth : int;
}

let pp_split_case ppf c =
  Format.fprintf ppf "%d by %d, %s, on %s:%s" c.s_rows c.s_depth
    (match c.s_format with
    | Dense dt -> Format.asprintf "%a" Dtype.pp dt
    | Q8_0 -> "Q8_0")
    c.s_ren.target.device c.s_ren.target.arch

let split_kernel c =
  let s =
    K.v
      (match c.s_format with
      | Dense dt -> dense ~matrix:dt 1 c.s_rows c.s_depth
      | Q8_0 -> q8_0 c.s_rows c.s_depth)
      c.s_ren
  in
  K.convert_weak_to_global s;
  Heuristic.hand_coded_optimizations s

(* The threads of [o]'s workgroup along its outputs, its rows, and along its
   reduce. *)
let workgroup_threads o =
  let threads ~reduce =
    List.fold_left
      (fun n r -> n * Bigint.to_int (size r))
      1
      (ranges_at o ~reduce [ Local ])
  in
  (threads ~reduce:false, threads ~reduce:true)

(* The rows layout's SIMD groups along a row of [c] (heuristic.mli): its lanes,
   the largest power of two up to a SIMD group's threads [L] that divides [k],
   leave [k / L] of each row, which [n L] threads at one SIMD group a row unroll
   by its largest divisor up to [ceil (8 S / (n L))], between 8 and 32. Where
   what they leave exceeds that unroll, the lanes would loop, and the SIMD
   groups along a row are the most of 4 and 2 that divide it and keep 8 of it
   each; otherwise 1. [(lanes, left, loops, along)]. *)
let split_of c =
  let rec lanes l = if c.s_depth mod l = 0 then l else lanes (l / 2) in
  let l = lanes c.s_ren.simd_threads in
  let left = c.s_depth / l and t = c.s_rows * l in
  let cap =
    max 8 (min K.unroll_max (((8 * c.s_ren.stream_threads) + t - 1) / t))
  in
  let loops = left > largest_divisor (Bigint.of_int left) cap in
  let fits w = left mod w = 0 && left / w >= 8 in
  let along =
    if not loops then 1 else if fits 4 then 4 else if fits 2 then 2 else 1
  in
  (l, left, loops, along)

(* A product of one row by a matrix streamed along its rows splits a workgroup's
   4 SIMD groups into [w] along a row's reduce and [4 / w] rows, [w] the most of
   4 and 2 that divides what the lanes leave of a row and keeps 8 of it each,
   where that exceeds its unroll at one SIMD group a row, else 1; its matrix's
   rows divide by [4 / w] or pad to it within 6/5, or the layout does not
   apply, and its workgroup is not one of [4 / w] rows of [w] SIMD groups.
   Drawn over the GPU targets, CDNA's waves of 64 threads and Apple9 among
   them, dense and Q8_0 matrices, rows that 4, 2 or nothing divides, 9 of them,
   too few to pad to 12, and reduces of one trip, of a loop and of 45
   values. *)
let rows_split =
  let gen =
    let open Gen in
    let* s_ren = of_list block_targets in
    let* s_format =
      of_list [ Dense Dtype.Float32; Dense Dtype.Bfloat16; Q8_0 ]
    in
    let* s_rows =
      frequency
        [
          (3, of_list [ 64; 260; 1024; 4096 ]);
          (1, of_list [ 2048; 16384 ]);
          (1, of_list [ 257; 259; 258; 130 ]);
          (1, constant 9);
        ]
    in
    let+ s_depth =
      frequency
        [
          (2, of_list [ 256; 512 ]);
          (2, constant 1440);
          (3, of_list [ 2048; 2880; 8192 ]);
        ]
    in
    { s_ren; s_format; s_rows; s_depth }
  in
  prop "a workgroup's SIMD groups split between rows and a row's reduce"
    ~count:400 (Gen.with_pp pp_split_case gen) (fun c ->
      let lanes, _, loops, along = split_of c in
      let o = split_kernel c in
      let w = 4 / along in
      let padded = (c.s_rows + w - 1) / w * w in
      let fits = padded * 5 <= c.s_rows * 6 in
      cover "four SIMD groups along a row" (fits && along = 4);
      cover "two along a row" (fits && along = 2);
      cover "one along a row, the lanes looping" (fits && loops && along = 1);
      cover "one along a row, one trip" (fits && not loops);
      cover "rows that 4 does not divide, split" (fits && c.s_rows mod 4 <> 0);
      cover "rows padded" (fits && padded > c.s_rows);
      cover "rows too few to pad" (not fits);
      cover "Q8_0, split" (fits && c.s_format = Q8_0 && along > 1);
      cover "64 lanes, split" (fits && lanes = 64 && along > 1);
      cover "Apple9, split" (fits && c.s_ren.target.arch = "Apple9" && along > 1);
      let layout o = workgroup_threads o = (4 / along, along * lanes) in
      if not fits then lacks "the rows layout" layout o
      else begin
        shows "streamed" streams o;
        let rows, reduce = workgroup_threads o in
        equal ~msg:"lanes and SIMD groups along a row" int (along * lanes)
          reduce;
        equal ~msg:"rows a workgroup" int (4 / along) rows
      end)

(* Rows layouts of qwen4's and gpt-oss's decode steps on CUDA: one row by Q8_0
   matrices of 260 rows of 8192, whose lanes leave 256 blocks a row and 4 SIMD
   groups take each row; of 8192 rows of 256, 8 blocks that one trip holds; of
   2048 rows of 512, 16 blocks in two trips of 8, split over 2; of 260 rows of
   512, whose 8320 threads unroll its 16 blocks in one trip. A bfloat16 matrix
   of 32 rows of 2880, gpt-oss's router, leaves 90 values, over 2. On gfx942 the
   lanes of 260 rows of 8192 leave 128 blocks, over 4, and of 32 rows of 2880,
   45 values, which no 2 divides. [(along, rows)]. *)
let rows_split_cases =
  let target t = Cstyle.without_compiler (Kernel_calls.target_of_string t) in
  let case t s_format s_rows s_depth groups =
    ({ s_ren = target t; s_format; s_rows; s_depth }, groups)
  in
  let cuda = "CUDA:CUDA:sm_89" and cdna = "AMD:HIP:gfx942" in
  cases "a product streamed by its rows splits its SIMD groups as recorded"
    ~id:(fun (c, _) -> Format.asprintf "%a" pp_split_case c)
    [
      case cuda Q8_0 260 8192 (4, 1);
      case cuda Q8_0 8192 256 (1, 4);
      case cuda Q8_0 2048 512 (2, 2);
      case cuda Q8_0 260 512 (1, 4);
      case cuda (Dense Dtype.Bfloat16) 32 2880 (2, 2);
      case cdna Q8_0 260 8192 (4, 1);
      case cdna (Dense Dtype.Bfloat16) 32 2880 (1, 4);
    ]
    (fun (c, (along, rows)) ->
      let o = split_kernel c in
      shows "streamed" streams o;
      let lanes = c.s_ren.simd_threads in
      let rows', reduce = workgroup_threads o in
      equal ~msg:"lanes and SIMD groups along a row" int (along * lanes) reduce;
      equal ~msg:"rows a workgroup" int rows rows')

(* Whether a SIMD group's lanes in [o] read an access of type [dt] at unit
   stride: they split the reduce of the matrix that access reads. *)
let lanes_read dt o =
  let locals = ranges_at o ~reduce:true [ Local ] in
  List.exists
    (fun a ->
      Ops.op a = Op.Index
      && Dtype.equal (Ops.dtype a) dt
      &&
      let i = Ops.get_idx (Ops.nth a 1) in
      List.exists (fun r -> stride r i = Some Bigint.one) locals)
    (Ops.toposort ~calls:Skip (K.ast o))

(* qwen4's shared expert's down projection fused with its routed combine:
   [out[i] = sum over e of r[e] y[e, i] + g q8_0_sum], 8 experts' float32
   outputs of 2048 rows beside a float32 row by a Q8_0 matrix of 2048 rows of
   512, the product written first where [first]. *)
let shared_down ~first =
  let rows = 2048 and depth = 512 and experts = 8 in
  let blocks = depth / 32 in
  let row_bytes = blocks * 34 in
  let param slot size dt = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let out = param 0 rows Dtype.Float32
  and r = param 1 experts Dtype.Float32
  and y = param 2 (experts * rows) Dtype.Float32
  and g = param 3 1 Dtype.Float32
  and x = param 4 depth Dtype.Float32
  and q = param 5 (rows * row_bytes) Dtype.Uint8 in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 3 ]
  and e = Ops.range ~axis_type:Weak (Ops.Int experts) [ 2 ]
  and b = Ops.range ~axis_type:Weak (Ops.Int blocks) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int 32) [ 1 ] in
  let open Ops.O in
  let combine =
    Ops.reduce
      (Ops.index r [ e ] * Ops.index y [ (e * int rows) + i ])
      Add [ e ]
  in
  let product = Ops.index g [ int 0 ] * q8_0_sum ~x ~q ~row_bytes i b j in
  let sum = if first then product + combine else combine + product in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) sum) [ i ] ]

(* [out[i] = (sum over k' of h[k']^2) (sum over k of x[k] w[i, k])]: a norm's
   sum of 2048 float32 squares beside a float32 row by a bfloat16 matrix of 2048
   rows of 512, the product written first where [first]. *)
let normed_product ~first =
  let rows = 2048 and depth = 512 and width = 2048 in
  let param slot size dt = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let out = param 0 rows Dtype.Float32
  and h = param 1 width Dtype.Float32
  and x = param 2 depth Dtype.Float32
  and w = param 3 (rows * depth) Dtype.Bfloat16 in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 2 ]
  and k' = Ops.range ~axis_type:Weak (Ops.Int width) [ 1 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 0 ] in
  let open Ops.O in
  let squares =
    Ops.reduce (Ops.index h [ k' ] * Ops.index h [ k' ]) Add [ k' ]
  in
  let product =
    Ops.reduce
      (Ops.index x [ k ]
      * Ops.cast (Ops.index w [ (i * int depth) + k ]) Float32)
      Add [ k ]
  in
  let value = if first then product * squares else squares * product in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) value) [ i ] ]

(* [out[i] = (sum over k of x[k] w[i, k]) (sum over k2 of v[k2] u[i, k2])]: a
   float32 row by a float32 matrix of 2048 rows of 512 beside a bfloat16 row by
   a bfloat16 matrix of 2048 rows of 1024, which read as many bytes, the float32
   product written first where [first]. *)
let equal_products ~first =
  let rows = 2048 and depth = 512 in
  let wide_depth = 2 * depth in
  let param slot size dt = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let out = param 0 rows Dtype.Float32
  and x = param 1 depth Dtype.Float32
  and w = param 2 (rows * depth) Dtype.Float32
  and v = param 3 wide_depth Dtype.Bfloat16
  and u = param 4 (rows * wide_depth) Dtype.Bfloat16 in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 2 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 0 ]
  and k2 = Ops.range ~axis_type:Weak (Ops.Int wide_depth) [ 1 ] in
  let open Ops.O in
  let wide =
    Ops.reduce
      (Ops.index x [ k ] * Ops.index w [ (i * int depth) + k ])
      Add [ k ]
  in
  let narrow =
    Ops.reduce
      (Ops.cast (Ops.index v [ k2 ]) Float32
      * Ops.cast (Ops.index u [ (i * int wide_depth) + k2 ]) Float32)
      Add [ k2 ]
  in
  let value = if first then wide * narrow else narrow * wide in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) value) [ i ] ]

(* The place among [k]'s sums of products of the one that reads an access of
   type [dt]. *)
let sum_place dt k =
  let sums =
    List.filter
      (fun r ->
        (match Ops.arg r with Reduce { op = Op.Add; _ } -> true | _ -> false)
        && Ops.op (Ops.nth r 0) = Op.Mul)
      (K.reduceops k)
  in
  let reads r =
    List.exists (fun a -> Dtype.equal (Ops.dtype a) dt) (accesses (Ops.nth r 0))
  in
  let rec go n = function
    | [] -> -1
    | r :: rest -> if reads r then n else go (n + 1) rest
  in
  go 0 sums

(* A kernel's contraction is the sum of a product whose operands read the most
   bytes, the memory a stream serves, wherever it comes among the sums and
   whatever the others sum: the shared expert's routed combine reads 64 KiB of 8
   experts' outputs and its Q8_0 product 1.1 MB, which streams; a norm's 2048
   squares read 8 KiB and the product of 512 terms beside them 2 MiB of its
   bfloat16 matrix, whose lanes read it. Of two products of 4 MiB, the first
   streams. Each kernel is written both ways round, and its sums come in both
   orders. *)
let contraction_by_bytes =
  let ren =
    Cstyle.without_compiler (Kernel_calls.target_of_string "CUDA:CUDA:sm_89")
  in
  (* [(name, kernel, dt, place, read)]: the sum reading [dt] comes at [place]
     and the lanes read [read]. *)
  let both name kernel dt ~later =
    [
      (name, kernel ~first:true, dt, 0, dt);
      (name, kernel ~first:false, dt, 1, later);
    ]
  in
  cases "a kernel's contraction is its sum over the most bytes"
    ~id:(fun (name, _, _, place, _) -> Printf.sprintf "%s, %d" name place)
    (both "the shared expert's combine" shared_down Dtype.Uint8
       ~later:Dtype.Uint8
    @ both "a norm's squares" normed_product Dtype.Bfloat16
        ~later:Dtype.Bfloat16
    @ both "two products of equal bytes" equal_products Dtype.Float32
        ~later:Dtype.Bfloat16)
    (fun (_, kernel, dt, place, read) ->
      let s = K.v kernel ren in
      K.convert_weak_to_global s;
      equal ~msg:"the sum's place" int place (sum_place dt s);
      let o = Heuristic.hand_coded_optimizations s in
      shows "streamed" streams o;
      shows "lanes along the matrix" (lanes_read read) o)

(* [out[t, i] = sum over e of h[t, e] v[i, e] + q8_0_sum of x[t]] over [tokens]
   tokens: a float16 product of [terms] terms, which a tensor core takes, beside
   a float32 row by a Q8_0 matrix of 2048 rows of 512, 1.1 MB, the Q8_0 product
   written first where [first]. *)
let cored_beside_q8_0 ~tokens ~terms ~first =
  let rows = 2048 and depth = 512 and small = terms in
  let blocks = depth / 32 in
  let row_bytes = blocks * 34 in
  let param slot size dt = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let out = param 0 (tokens * rows) Dtype.Float32
  and h = param 1 (tokens * small) Dtype.Float16
  and v = param 2 (rows * small) Dtype.Float16
  and x = param 3 (tokens * depth) Dtype.Float32
  and q = param 4 (rows * row_bytes) Dtype.Uint8 in
  let t = Ops.range ~axis_type:Weak (Ops.Int tokens) [ 4 ]
  and i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 3 ]
  and e = Ops.range ~axis_type:Weak (Ops.Int small) [ 2 ]
  and b = Ops.range ~axis_type:Weak (Ops.Int blocks) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int 32) [ 1 ] in
  let open Ops.O in
  let ld u = Ops.cast u Dtype.Float32 in
  let little =
    Ops.reduce
      (ld (Ops.index h [ (t * int small) + e ])
      * ld (Ops.index v [ (i * int small) + e ]))
      Add [ e ]
  in
  let product = q8_0_sum ~x_row:(t * int depth) ~x ~q ~row_bytes i b j in
  let sum = if first then product + little else little + product in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ (t * int rows) + i ]) sum) [ t; i ] ]

(* A tensor core applies to a kernel's first reduce ({!Opt.Tc}), so it is tried
   only where that reduce is the contraction. Over 16 tokens, beside a Q8_0
   product of 1.1 MB, a float16 product of 64 terms reads 256 KiB: the Q8_0
   product is the contraction and streams written either way round, where
   written second a core would take the float16 product. Over 64 tokens, of 1024
   terms the float16 product reads 4 MiB and is the contraction: written first
   it takes a core, and written second no core is tried. *)
let core_on_contraction =
  let ren =
    Cstyle.without_compiler (Kernel_calls.target_of_string "CUDA:CUDA:sm_89")
  in
  cases "a tensor core applies only to a kernel's contraction"
    ~id:(fun (tokens, terms, first, _) ->
      Printf.sprintf "%d tokens, %d terms, Q8_0 %s" tokens terms
        (if first then "first" else "second"))
    [
      (16, 64, true, `Streamed);
      (16, 64, false, `Streamed);
      (64, 1024, false, `Core);
      (64, 1024, true, `No_core);
    ]
    (fun (tokens, terms, first, expect) ->
      let s = K.v (cored_beside_q8_0 ~tokens ~terms ~first) ren in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      match expect with
      | `Core -> shows "a core" cored o
      | `No_core -> lacks "a core" cored o
      | `Streamed ->
          lacks "a core" cored o;
          shows "streamed" streams o;
          shows "lanes along the matrix" (lanes_read Dtype.Uint8) o)

(* A product streamed by its matrix's columns splits its reduce into the
   threads the columns layout wants (heuristic.mli), halved until the
   workgroup's shared memory holds a float32 slot for each output of each
   thread: CUDA's 48 KiB, gfx1201's 64 and Apple9's 32. The threads wanted,
   with [across] threads over the columns and [o] outputs a thread, its rows
   times 2 columns:
   - 16 by 64 over 2880: 64, across 8, o 32, 1 KiB a thread along the
     reduce;
   - 8 by 1024 over 4096: 64, across 16, o 16, 1 KiB;
   - 16 by 2880 over 2880: 32, across 32, o 32, 4 KiB;
   - 12 by 128 over 8192: 128, across 8, o 24, 768 bytes.
   On Apple9, whose [stream_threads] is 16384, 8 by 1024 over 4096 wants
   32 threads, across 32, 2 KiB a thread.
   16 by 64 over 2880, a dense layer of 16 tokens with its weight laid out
   [K; N], ran on 32 threads of CUDA where its reduce took none. *)
let columns_split =
  let cases_of t shares =
    List.combine
      (List.map (fun s -> (t, s))
         [ (16, 64, 2880); (8, 1024, 4096); (16, 2880, 2880); (12, 128, 8192) ])
      shares
  in
  cases "a product streamed by its columns splits its reduce into threads"
    ~id:(fun ((t, (m, n, k)), _) ->
      Printf.sprintf "%s, %d by %d over %d" t m n k)
    (cases_of "CUDA:CUDA:sm_89" [ 32; 32; 8; 64 ]
    @ cases_of "AMD:HIP:gfx1201" [ 64; 64; 16; 64 ]
    @ cases_of "METAL:METAL:Apple9" [ 32; 16; 8; 32 ])
    (fun ((t, (rows, cols, depth)), threads) ->
      let ren = Cstyle.without_compiler (Kernel_calls.target_of_string t) in
      let s = K.v (dense ~by_columns:true rows cols depth) ren in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      shows "streamed" streams o;
      equal ~msg:"threads along the reduce" int threads
        (List.fold_left
           (fun n r -> n * Bigint.to_int (size r))
           1
           (ranges_at o ~reduce:true [ Local ])))

(* A product streamed by its columns pads columns that its threads and lanes
   across them, 16 on sm_89, do not divide, within 6/5 of their count: a
   projection's weight gradient of 10 by 440 over 23040 tokens streams on
   448 columns, 1000 columns on 1008 and 67 on 80; 66 columns, which 80 holds
   1.21 times, and 8, which a pad would double, take no pad. *)
let columns_pad =
  let ren =
    Cstyle.without_compiler (Kernel_calls.target_of_string "CUDA:CUDA:sm_89")
  in
  cases "a product streamed by its columns pads what its threads do not divide"
    ~id:(fun ((m, n, k), _) -> Printf.sprintf "%d by %d over %d" m n k)
    [
      ((10, 440, 23040), true);
      ((10, 1000, 4096), true);
      ((10, 67, 23040), true);
      ((10, 66, 23040), false);
      ((10, 8, 23040), false);
    ]
    (fun ((rows, cols, depth), padded) ->
      let s = K.v (dense ~by_columns:true rows cols depth) ren in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      if padded then shows "streamed" streams o;
      (if padded then shows else lacks)
        "padded by 16"
        (fun o ->
          List.exists
            (function Opt.Padto { amount = 16; _ } -> true | _ -> false)
            (K.applied_opts o))
        o)

(* A product's workgroups hold at most a block's threads on every GPU target,
   whatever the threads of its SIMD groups. *)
let within_block =
  prop "a product's workgroups hold at most a block's threads on every GPU"
    ~count:400
    ~examples:
      [
        (* gfx942's 1024 threads, a rare draw *)
        {
          b_ren = List.nth block_targets 3;
          b_by_columns = true;
          b_rows = 1;
          b_cols = 512;
          b_depth = 4096;
        };
      ]
    (Gen.with_pp pp_block_case block_case)
    (fun c ->
      let s =
        K.v (dense ~by_columns:c.b_by_columns c.b_rows c.b_cols c.b_depth)
          c.b_ren
      in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      let threads =
        List.fold_left
          (fun n r -> n * Bigint.to_int (size r))
          1
          (List.map (List.nth (K.rngs o)) (K.axes_of o [ Warp; Local ]))
      in
      let cdna = c.b_ren.target.arch = "gfx942" in
      cover "gfx942" cdna;
      cover "gfx942, a block's threads" (cdna && threads = block_threads);
      cover "gfx942, by columns, streamed"
        (cdna && c.b_by_columns && streams o);
      cover "gfx942, by rows, streamed"
        (cdna && (not c.b_by_columns) && streams o);
      cover "another target, a block's threads"
        ((not cdna) && threads = block_threads);
      at_most int ~than:block_threads threads)

(* Past 16 outputs a load, a stream reads its operand in several passes: a
   core of two stages takes the kernel first, whatever its threads, and any
   other core does not. *)
let passes_or_core =
  (* The targets' own renderers: stages depend on asynchronous copies, which
     the renderers of the table above do not state. *)
  let gpu renderer device arch =
    Cstyle.without_compiler { Helpers.Target.empty with device; renderer; arch }
  in
  let sm_89 = gpu "CUDA" "CUDA" "sm_89"
  and sm_86 = gpu "CUDA" "CUDA" "sm_86"
  and gfx1201 = gpu "HIP" "AMD" "gfx1201" in
  let takes_core o =
    List.exists (function Opt.Tc _ -> true | _ -> false) (K.applied_opts o)
  in
  cases
    "a contraction of several passes streams unless a two-stage core takes it"
    ~id:(fun (name, _, _, _, _, _, _) -> name)
    [
      ("32 rows, a staged core that keeps its threads", sm_89, 32, 16384, 4096,
       Loaded, false);
      ("32 rows, a staged core that keeps them on a halved tile", sm_89, 32,
       12288, 4096, Loaded, false);
      ("32 rows, a staged core short of threads", sm_89, 32, 2048, 4096, Loaded,
       false);
      ("32 rows, a staged core short of threads on a part stating no units",
       sm_86, 32, 2048, 4096, Loaded, false);
      ("16 rows are one pass", sm_89, 16, 16384, 4096, Loaded, true);
      ("32 rows of an operand no core stages", sm_89, 32, 16384, 4096, Divided,
       true);
      ("32 rows, a core of one stage", gfx1201, 32, 16384, 4096, Loaded, true);
    ]
    (fun (_, ren, rows, cols, depth, operand, streamed) ->
      let s = K.v (dense ~operand rows cols depth) ren in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      (if streamed then shows else lacks) "streamed" streams o;
      (if streamed then lacks else shows) "on a tensor core" takes_core o)

(* A staged core's workgroups start in groups of up to 16 tiles along the
   slower of its two workgroup axes, the one of the lesser id ({!Stage}):
   that axis splits into the groups and the group's tiles, the latter
   launched first, by the most tiles to 16 that divide it, where the
   operand the faster axis walks is larger than the target's L2 and the
   kernel's workgroups are the core's tiles of rows and of columns alone.
   The grid lists the workgroup axes by id. *)
let grouped_tiles =
  let gpu arch =
    Cstyle.without_compiler
      { Helpers.Target.empty with device = "CUDA"; renderer = "CUDA"; arch }
  in
  cases "a staged core's workgroups start in groups along its slower axis"
    ~id:(fun (name, _, _, _, _, _) -> name)
    [
      ("160 tiles of rows by 128 of columns", gpu "sm_89", (1, 2), 20480,
       16384, Some [ 10; 128; 16 ]);
      ("the columns' tiles, slower where they take the lesser id",
       gpu "sm_89", (2, 1), 20480, 16384, Some [ 8; 160; 16 ]);
      ("40 tiles of rows in groups of 10", gpu "sm_89", (1, 2), 5120, 16384,
       Some [ 4; 128; 10 ]);
      ("16 tiles of rows in one group", gpu "sm_89", (1, 2), 2048, 16384,
       Some [ 128; 16 ]);
      ("one tile of columns", gpu "sm_89", (1, 2), 20480, 64, None);
      ("a weight the L2 holds", gpu "sm_89", (1, 2), 4096, 4096, None);
      ("a part stating no units", gpu "sm_86", (1, 2), 20480, 16384, None);
    ]
    (fun (_, ren, ids, rows, cols, grid) ->
      let s = K.v (dense ~ids rows cols 4096) ren in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      let grouped o =
        List.exists
          (function Opt.Split { target = Global; _ } -> true | _ -> false)
          (K.applied_opts o)
      in
      (if Option.is_some grid then shows else lacks) "grouped" grouped o;
      Option.iter
        (fun grid ->
          let shape = K.full_shape o in
          equal (list int) grid
            (List.map
               (fun a ->
                 match List.nth shape a with
                 | Ops.Int n -> n
                 | Ops.Sym _ -> -1)
               (K.axes_of o [ Global ])))
        grid)

let passes_unstaged =
  test "a contraction of several passes streams on a target that stages none"
    (fun () ->
      let s =
        K.v
          (dense 32 16384 4096)
          (Kernel_opts.unstaged
             (Cstyle.without_compiler
                {
                  Helpers.Target.empty with
                  device = "CUDA";
                  renderer = "CUDA";
                  arch = "sm_89";
                }))
      in
      K.convert_weak_to_global s;
      shows "streamed" streams (Heuristic.hand_coded_optimizations s))

(* ReLU of a bfloat16 is a float's bits, no integer codes: a feed-forward
   layer's second product, of [T] rows of 1792 hidden values by a matrix of
   440 columns, is not streamed as a decoded product would be. A core takes
   it where the matrix is bfloat16, and none where it is float32. *)
let relu_product =
  let sm_89 =
    {
      Helpers.Target.empty with
      device = "CUDA";
      renderer = "CUDA";
      arch = "sm_89";
    }
  in
  let core = function Opt.Tc _ -> true | _ -> false in
  cases "a product of ReLU of bfloat16 values is not streamed"
    ~id:(fun (matrix, _) -> Dtype.name matrix)
    [ (Dtype.Bfloat16, true); (Dtype.Float32, false) ]
    (fun (matrix, cored) ->
      let ren = Cstyle.without_compiler sm_89 in
      let s = K.v (dense ~operand:Relu ~matrix 68608 440 1792) ren in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      lacks "streamed" streams o;
      (if cored then shows else lacks)
        "on a tensor core"
        (fun o -> List.exists core (K.applied_opts o))
        o)

(* A norm's affine output read by a projection over 440 terms, as a
   LayerNorm hands it a model's 440 features, takes the staged core: K pads
   to 448, and [γ] and [β], whose gate over the padded sum no box of the
   threads and lanes holds, stay loads beside [x]'s copied tile, which holds
   more of the threads' and lanes' elements. So does the weight gradient's
   read of it, the sum over 68608 tokens, [γ] and [β] along its rows. Each
   takes more than a warp a workgroup, and its program copies [x]. *)
let affine_staged =
  let sm_89 =
    Renderer.with_compiler
      (Renderer.Compiler.v Fun.id)
      (Cstyle.without_compiler
         {
           Helpers.Target.empty with
           device = "CUDA";
           renderer = "CUDA";
           arch = "sm_89";
         })
  in
  (* The types of the workgroup's copies [prg] allocates. *)
  let copies prg =
    List.filter_map
      (fun u ->
        if
          (Op.equal (Ops.op u) Op.Alloc || Op.equal (Ops.op u) Op.Buffer)
          && Ops.addrspace u = Some Dtype.Local
        then Some (Dtype.name (Ops.dtype u))
        else None)
      (Ops.toposort ~calls:Skip (Ops.nth prg 1))
  in
  cases "a product of a norm's affine output takes a staged core"
    ~id:(fun (name, _, _, _, _) -> name)
    [
      ("along the sum", Affine, 68608, 440, 440);
      ("along the rows", Affine_rows, 440, 440, 68608);
    ]
    (fun (_, operand, rows, cols, depth) ->
      let s = K.v (dense ~operand rows cols depth) sm_89 in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      let threads =
        List.fold_left
          (fun n r -> n * Bigint.to_int (size r))
          1
          (List.map (List.nth (K.rngs o)) (K.axes_of o [ Warp; Local ]))
      in
      shows "on a tensor core" cored o;
      shows "staged" (fun o -> Stage.admits sm_89 (K.ast o)) o;
      greater ~msg:"threads" int ~than:32 threads;
      satisfies ~claim:"a float32 copy, x's" (list string)
        (List.mem (Dtype.name Dtype.Float32))
        (copies (Codegen.to_program (dense ~operand rows cols depth) sm_89)))

(* A core pads the extents its tile does not divide while the padding adds at
   most [Heuristic]'s bound to the work: 127 tokens' projection pads M to 128, a
   sum of 440 terms K to 448, and a sum of 20 terms, which would pad K to 32,
   1.6 times the work, takes none. *)
let padded_cores =
  let sm_89 =
    {
      Helpers.Target.empty with
      device = "CUDA";
      renderer = "CUDA";
      arch = "sm_89";
    }
  in
  let core = function Opt.Tc _ -> true | _ -> false in
  cases "a core pads what its tile does not divide, within a bound"
    ~id:(fun (name, _, _, _, _) -> name)
    [
      ("127 rows", 127, 4096, 2880, true);
      ("a sum of 440", 68608, 440, 440, true);
      ("a sum of 20", 68608, 440, 20, false);
    ]
    (fun (_, rows, cols, depth, cored) ->
      let ren = Cstyle.without_compiler sm_89 in
      let s = K.v (dense rows cols depth) ren in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      (if cored then shows else lacks)
        "on a tensor core"
        (fun o -> List.exists core (K.applied_opts o))
        o)

(* A core whose N is one of its tiles, 8 columns on CUDA's m16n8k16 and 16 on
   RDNA4's, leaves N a range of one trip, which no pad can take: the
   heuristic chooses, and a staged tile pads nothing there. *)
let one_tile_of_n =
  let gpu device renderer arch =
    Cstyle.without_compiler { Helpers.Target.empty with device; renderer; arch }
  in
  let sm_89 = gpu "CUDA" "CUDA" "sm_89"
  and gfx1201 = gpu "AMD" "HIP" "gfx1201" in
  let pads = function Opt.Padto _ -> true | _ -> false in
  cases "a core of one tile of N is optimised without a pad of N"
    ~id:(fun (name, _, _, _, _) -> name)
    [
      ("sm_89, 128 rows by 8 over 64", sm_89, 128, 8, 64);
      ("sm_89, 4096 rows by 8 over 2880", sm_89, 4096, 8, 2880);
      ("sm_89, 93 rows by 8 over 16", sm_89, 93, 8, 16);
      ("gfx1201, 128 rows by 16 over 64", gfx1201, 128, 16, 64);
      ("gfx1201, 28 rows by 16 over 248", gfx1201, 28, 16, 248);
    ]
    (fun (_, ren, rows, cols, depth) ->
      let s = K.v (dense rows cols depth) ren in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      equal (list Kernel_opts.opt) [] (List.filter pads (K.applied_opts o)))

(* [k]'s kernel with a call beside its stores, of [f(&y[r0], &y[r1], ...)]
   for its output axes [r0], [r1], ... *)
let with_call k =
  let ast = K.ast k in
  let outputs = ranges_at k ~reduce:false [] in
  let param slot = Shape.param ~shape:[ Int 1 ] slot Int32 in
  let f =
    Ops.sink
      (List.mapi
         (fun slot _ ->
           Ops.store
             (Ops.index (param slot) [ Ops.int 0 ])
             (Ops.int ~dtype:Int32 1))
         outputs)
  in
  let y = Shape.param ~shape:[ Int 65536 ] 99 Int32 in
  let args = List.map (fun r -> Ops.index y [ r ]) outputs in
  let call = Ops.end_ (Ops.call f args) outputs in
  Ops.replace ast ~src:(Ops.src ast @ [ call ])

(* [out[i] = a[i] + 1] over 64 [i], beside a call of [f(&y[0])], which reads
   no axis. *)
let rows_beside_call () =
  let out = Shape.param ~shape:[ Ops.Int 64 ] 0 Float32
  and a = Shape.param ~shape:[ Ops.Int 64 ] 1 Float32
  and y = Shape.param ~shape:[ Ops.Int 1 ] 2 Int32 in
  let p = Shape.param ~shape:[ Ops.Int 1 ] 0 Int32 in
  let f =
    Ops.sink [ Ops.store (Ops.index p [ Ops.int 0 ]) (Ops.int ~dtype:Int32 1) ]
  in
  let i = Ops.range ~axis_type:Weak (Int 64) [ 0 ] in
  let v = Ops.O.(Ops.index a [ i ] + Ops.float 1.) in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [
      Ops.end_ (Ops.store (Ops.index out [ i ]) v) [ i ];
      Ops.call f [ Ops.index y [ Ops.int 0 ] ];
    ]

(* Every thread runs a call, so the heuristic gives threads to no axis it
   does not read. *)
let no_threads_beside_call =
  test "a kernel whose call reads no axis takes no threads" (fun () ->
      let s = K.v (rows_beside_call ()) (renderer "cuda") in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      equal (list Testable.string) []
        (List.filter_map
           (fun r ->
             if List.mem (Ops.axis_type r) Ops.Axis_type.[ Global; Local; Warp ]
             then Some (Ops.range_str r)
             else None)
           (K.rngs o)))

(* A contraction the heuristic would stream, beside a call that reads its output
   axes: the kernel the heuristic makes of it. *)
let beside_call (c, k, _, _) =
  let s = K.v (with_call k) (renderer_of c) in
  K.convert_weak_to_global s;
  Heuristic.hand_coded_optimizations s

let streams_no_call =
  each "a kernel whose call reads its output axes is not streamed" ~id
    streamed_cases_all (fun c -> lacks "streamed" streams (beside_call c))

(* A call takes one value of each argument, so no lane splits an axis it reads
   ({!Postrange.Scheduler.read_by_opaque}). *)
let lanes_no_call =
  each "a kernel whose call reads its output axes splits none into lanes" ~id
    streamed_cases_all (fun c ->
      let o = beside_call c in
      equal (list Testable.string) []
        (List.filter_map
           (fun r ->
             if Ops.axis_type r = Ops.Axis_type.Upcast then
               Some (Ops.range_str r)
             else None)
           (K.read_by_opaque o)))

(* Threads that stream a contraction sum their partials through shared memory: a
   renderer of CUDA's table row without it, of no shared bytes, streams none of
   the kernels it streams with it. *)
let no_shared =
  let row =
    List.find
      (fun cell -> cell "renderer" = "cuda")
      (Golden.rows "renderers.golden")
  in
  let unshared =
    lazy
      (Kernel_opts.renderer_of_row (fun column ->
           match column with
           | "has_shared" -> "False"
           | "shared_max" -> "0"
           | _ -> row column))
  in
  each "a kernel is not streamed on a renderer without shared memory" ~id
    (lazy
      (List.filter
         (fun (c, _, _, _) -> c.renderer = "cuda")
         (Lazy.force streamed_cases_all)))
    (fun (_, k, _, _) ->
      let s = K.v (K.ast k) (Lazy.force unshared) in
      K.convert_weak_to_global s;
      lacks "streamed" streams (Heuristic.hand_coded_optimizations s))

(* [out[i] = sum over k < 1 of a[i + k] * b[k]], over 64 [i]: a sum of a
   product whose only range is of one trip, no axis of the kernel, is no
   contraction to stream, and the heuristic optimises it. *)
let one_trip_product =
  test "a sum of a product over a range of one trip is not streamed"
    (fun () ->
      let i = Ops.range ~axis_type:Weak (Int 64) [ 0 ]
      and k = Ops.range ~axis_type:Weak (Int 1) [ 1 ] in
      let out = Shape.param ~shape:[ Ops.Int 64 ] 0 Float32
      and a = Shape.param ~shape:[ Ops.Int 64 ] 1 Float32
      and b = Shape.param ~shape:[ Ops.Int 1 ] 2 Float32 in
      let at p x = Ops.index p [ x ] in
      let sum = Ops.reduce Ops.O.(at a Ops.O.(i + k) * at b k) Op.Add [ k ] in
      let ast =
        Ops.sink ~kernel:(Ops.kernel_info ())
          [ Ops.end_ (Ops.store (at out i) sum) [ i ] ]
      in
      let s = K.v ast (renderer "cuda") in
      K.convert_weak_to_global s;
      lacks "streamed" streams (Heuristic.hand_coded_optimizations s))

(* The order reads the renderer's bound: 32 bfloat16 rows by a matrix of 32
   outputs over 256 values, the rows streamed, do 16 multiply-adds a byte of
   the rows, and stream where the bound is at least that. A decoded operand
   takes a core that holds its rows whatever the bound. *)
let per_byte_order =
  let row =
    List.find
      (fun cell -> cell "renderer" = "cuda")
      (Golden.rows "renderers.golden")
  in
  let at bound =
    Kernel_opts.renderer_of_row (fun column ->
        if column = "per_byte_first" then string_of_int bound else row column)
  in
  let rows =
    List.map (fun bound -> ("rows_m32", 16., bound)) [ 15; 16 ]
    @ List.concat_map
        (fun bound ->
          [
            ("routed_at_bound", Float.infinity, bound);
            ("routed_past_bound", Float.infinity, bound);
          ])
        [ 63; 72 ]
  in
  cases "a contraction streams before a core up to the renderer's bound a byte"
    ~id:(fun (name, _, bound) -> Printf.sprintf "%s at %d" name bound)
    rows
    (fun (name, per_byte, bound) ->
      let s = K.v (kernel name) (at bound) in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      (if per_byte <= Float.of_int bound then shows else lacks)
        "streamed" streams o)

(* Runs of rows

   Rows that read an operand only through their quotient by [d], as blocks of
   [d] rows read their expert's matrix at [owner[r / d]], read one value of it
   a run. A tensor core's warp whose rows cross runs loads each run's value,
   so where an upcast of the core's rows (its M range) keeps a warp within a
   run, the rows of a warp, the core's tile times the upcast, divide [d]. *)

(* [d] if [o] reads the range [r] only as its quotient by [d], 1 otherwise. *)
let run o r =
  let readers =
    List.filter
      (fun u -> List.memq r (Ops.src u))
      (Ops.Nodes.to_list (Ops.backward_slice_with_self ~calls:Skip o))
  in
  let divisor u =
    if Ops.op u = Op.Div && Ops.op (Ops.nth u 1) = Op.Const then
      match Ops.value (Ops.nth u 1) with
      | `Int d -> Some (Bigint.to_int d)
      | _ -> None
    else None
  in
  match List.map divisor readers with
  | Some d :: rest when List.for_all (( = ) (Some d)) rest -> d
  | _ -> 1

let core_upcasts = [ 2; 3; 4; 5 ]

let warps_within_runs =
  let cored =
    lazy
      (List.filter_map
         (fun (c, k, o) ->
           List.find_map
             (function Opt.Tc _ as t -> Some (c, k, o, t) | _ -> None)
             (K.applied_opts o))
         (Lazy.force gpu_cases))
  in
  each
    "a core's warp holds rows of one run where an upcast of the core's rows \
     keeps it in one"
    ~id:(fun (c, _, _, _) -> c.name)
    cored
    (fun (_, k, o, t) ->
      (* The core alone, and its M range: what is left of [m] past the tile. *)
      let tk = K.copy k in
      let rest =
        match K.apply_opt tk t with
        | Ok (_ :: m :: _) -> m
        | Ok _ -> failf "the core has no M range"
        | Error (lazy e) -> failf "the core does not apply again: %s" e
      in
      let m =
        List.find_opt (fun r -> Ops.axis_id r = Ops.axis_id rest) (K.rngs k)
      in
      (* A core over the whole of M leaves it no range to upcast, and one that
         padded M no exact tile. *)
      match (m, List.find_index (( == ) rest) (K.rngs tk)) with
      | Some m, Some axis when Bigint.(equal (rem (size m) (size rest)) zero) ->
          let tile = Bigint.to_int (Bigint.div (size m) (size rest)) in
          (* The upcast of M the optimisations apply after the core, if any. *)
          let after = List.tl (List.drop_while (( <> ) t) (K.applied_opts o)) in
          let upcast =
            match after with
            | Opt.Split { axis = a; amount; target = Opt.Upcast; _ } :: _
              when a = axis ->
                amount
            | _ -> 1
          in
          (* The rows that read one value of every operand that reads [m]
             only as a quotient. *)
          let rec gcd a b = if b = 0 then a else gcd b (a mod b) in
          let d =
            match operands k with
            | Some (a, b) ->
                List.fold_left gcd 0
                  (List.filter (fun d -> d > 1) [ run a m; run b m ])
            | None -> 0
          in
          let divides v = Bigint.(equal (rem (size rest) (of_int v)) zero) in
          let keeps v = d mod (tile * v) = 0 && divides v in
          if d > 1 && List.exists keeps core_upcasts then
            equal int ~msg:"rows of a warp past a run" 0
              (d mod (tile * upcast))
      | _ -> ())

(* Kernels rune compiles for CUDA, recorded without optimisations: products of
   one token by a Q8_0, an MXFP4 and a bfloat16 matrix, a prompt's blocks of 16
   rows each multiplying a bfloat16 matrix of its own, 16 rows each
   multiplying the bfloat16 matrix of the expert that an argmax in the kernel
   finds, and gpt-oss-20b's gate and up and down products of a 512-token
   prompt, 158 blocks of 16 rows sharing 32 experts' MXFP4 matrices. The
   decode products, the blocks of their own and the argmax's rows do at most 8
   multiply-adds per byte of the matrix and stream; the shared experts do 149
   and take a tensor core. *)
let recorded_kernels =
  let graph path =
    let file = Filename.concat (Filename.dirname Sys.executable_name) path in
    Graph.of_string (In_channel.with_open_bin file In_channel.input_all)
  in
  let stream name = "../../../../bench/stream/" ^ name ^ ".graph" in
  [
    ("q8_0-1", stream "q8_0-1.0", true);
    ("mxfp4-1", stream "mxfp4-1.1", true);
    ("dense-bf16-1", stream "dense-bf16-1.0", true);
    ("routed-512-bf16", stream "routed-512-bf16.0", true);
    ("routed-argmax-16-bf16", stream "routed-argmax-16-bf16.0", true);
    ("prefill_gate_up", "prefill_gate_up.graph", false);
    ("prefill_down", "prefill_down.graph", false);
  ]
  |> List.map (fun (name, path, streamed) -> (name, lazy (graph path), streamed))

(* The scheduler that the optimisations of [k] start from, after the lowering
   before them, as a search is handed it. *)
let handed k ren =
  let k =
    match Ops.arg k with
    | Ops.Kernel info ->
        Ops.replace k ~arg:(Kernel { info with opts_to_apply = None; beam = 1 })
    | _ -> k
  in
  let handed = ref None in
  let search ~samples:_ _ s =
    handed := Some (K.copy s);
    s
  in
  ignore
    (Codegen.full_rewrite_to_sink ~beam:search ~samples:{ args = []; vars = [] }
       k ren);
  Option.get !handed

let recorded_order =
  cases
    "a recorded contraction streams before a tensor core up to 64 \
     multiply-adds per byte of its streamed operand"
    ~id:(fun (name, _, _) -> name)
    recorded_kernels
    (fun (_, k, streamed) ->
      let o =
        Heuristic.hand_coded_optimizations
          (handed (Lazy.force k) (renderer "cuda"))
      in
      (if streamed then shows else lacks) "streamed" streams o;
      (if streamed then lacks else shows) "on a tensor core" cored o)

(* A computed operand's loads with no tile of their own. [a] is a norm's
   affine output over [depth] terms, [bf16(x[i, k] γ[k] + β[k])], times a
   per-row [s[i]] where [scaled]; [b] reads [w[j, k]], or computes on a
   Toeplitz [t[j + k]], whose threads' and lanes' terms overlap so that it
   has no tile: times [w[j, k]] ([`Toeplitz_w]), reading as many of the
   threads' and lanes' elements as [w]'s tile, or times [2] ([`Toeplitz]),
   with no tiled load at all. Neither operand is a load, so no plain
   operand's loops hold the computed ones back. *)
let untiled_kernel ~scaled b rows cols depth =
  let open Ops.O in
  let param slot size dt = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let out = param 0 Stdlib.(rows * cols) Dtype.Bfloat16
  and x = param 1 Stdlib.(rows * depth) Dtype.Float32
  and w = param 2 Stdlib.(cols * depth) Dtype.Bfloat16
  and gamma = param 3 depth Dtype.Float32
  and beta = param 4 depth Dtype.Float32
  and scale = param 5 rows Dtype.Float32
  and t = param 6 Stdlib.(cols + depth) Dtype.Bfloat16 in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 1 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int cols) [ 2 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 0 ] in
  let ld p at = Ops.cast (Ops.index p [ at ]) Dtype.Float32 in
  let bf16 v = Ops.cast (Ops.cast v Dtype.Bfloat16) Dtype.Float32 in
  let affine =
    (Ops.index x [ (i * int depth) + k ] * Ops.index gamma [ k ])
    + Ops.index beta [ k ]
  in
  let a = bf16 (if scaled then affine * Ops.index scale [ i ] else affine) in
  let wjk = ld w ((j * int depth) + k) in
  let b =
    match b with
    | `W -> wjk
    | `Toeplitz_w -> bf16 (ld t (j + k) * wjk)
    | `Toeplitz -> bf16 (ld t (j + k) * Ops.float 2.)
  in
  let sum = Ops.reduce (a * b) Add [ k ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [
      Ops.end_
        (Ops.store
           (Ops.index out [ (i * int cols) + j ])
           (Ops.cast sum Dtype.Bfloat16))
        [ i; j ];
    ]

(* An untiled load stays a load only where it reads fewer of the threads'
   and lanes' elements than the operand's largest copied tile: a norm's
   [γ] and [β] beside [x]'s tile do, also where a per-row scale's smaller
   tile is copied with it; a Toeplitz operand as large as [w]'s tile does
   not, nor one beside no tile, and their kernels keep the unstaged
   splits. *)
let untiled_loads =
  let sm_89 =
    Cstyle.without_compiler
      {
        Helpers.Target.empty with
        device = "CUDA";
        renderer = "CUDA";
        arch = "sm_89";
      }
  in
  cases "a computed operand's untiled loads stay loads only where fewer"
    ~id:(fun (name, _, _, _, _) -> name)
    [
      ("a norm's output beside a smaller per-row tile", true, `W, 440, true);
      ("a Toeplitz operand as large as its tile", false, `Toeplitz_w, 64, false);
      ("a Toeplitz operand of no tile", false, `Toeplitz, 64, false);
    ]
    (fun (_, scaled, b, depth, staged) ->
      let s = K.v (untiled_kernel ~scaled b 4096 512 depth) sm_89 in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      shows "on a tensor core" cored o;
      (if staged then shows else lacks)
        "staged"
        (fun o -> Stage.admits sm_89 (K.ast o))
        o)

(* gpt-oss's prefill products read their rows of bfloat16 values gathered
   through a map of row indices. Under the core's splits the map's tile, 16 rows
   a workgroup, holds fewer of the threads' and lanes' elements than the rows
   the operand reads through it, which no box holds there: the operand is not
   staged on that tile, and the core keeps the splits it takes on a target that
   stages none. *)
let prefill_unstaged =
  let sm_89 =
    Cstyle.without_compiler
      {
        Helpers.Target.empty with
        device = "CUDA";
        renderer = "CUDA";
        arch = "sm_89";
      }
  in
  let opt = Testable.make ~pp:Opt.pp ~equal:Opt.equal in
  cases "a recorded prefill's gathered rows keep the unstaged splits"
    ~id:(fun (name, _, _) -> name)
    (List.filter
       (fun (name, _, _) -> String.starts_with ~prefix:"prefill" name)
       recorded_kernels)
    (fun (_, k, _) ->
      let chosen ren =
        Heuristic.hand_coded_optimizations (handed (Lazy.force k) ren)
      in
      let o = chosen sm_89 in
      lacks "staged" (fun o -> Stage.admits sm_89 (K.ast o)) o;
      equal (list opt)
        (K.applied_opts (chosen (Kernel_opts.unstaged sm_89)))
        (K.applied_opts o))

(* Partial forms *)

(* gpt-oss-20b's key projection of 64 tokens by 512 over 2880 in Q8_0, as rune
   compiles it for CUDA: 90 blocks of 32 int8 codes, each block's sum scaled
   by its float16 scale, a core taking a block's values. *)
let key_projection =
  lazy
    (let file =
       Filename.concat
         (Filename.dirname Sys.executable_name)
         "../../../../bench/stream/q8_0-core-64.0.graph"
     in
     Graph.of_string (In_channel.with_open_bin file In_channel.input_all))

(* The trips of the loops [o]'s sums still take. *)
let loop_trips o =
  List.map (fun r -> Bigint.to_int (size r)) (ranges_at o ~reduce:true [ Weak ])

(* A trip takes a block's values whole on every target, and the 90 blocks
   stay a loop. *)
let partial_trips =
  let cuda arch =
    Cstyle.without_compiler
      { Helpers.Target.empty with device = "CUDA"; renderer = "CUDA"; arch }
  in
  cases "a partial form's trip takes its block whole"
    ~id:fst
    [
      ("sm_89", (lazy (cuda "sm_89"), [ 90 ]));
      ("sm_80", (lazy (cuda "sm_80"), [ 90 ]));
      ("gfx1100", (lazy (renderer "amd"), [ 90 ]));
      ("Apple9", (lazy (renderer "metal"), [ 90 ]));
    ]
    (fun (_, (ren, trips)) ->
      let o =
        Heuristic.hand_coded_optimizations
          (handed (Lazy.force key_projection) (Lazy.force ren))
      in
      equal (list int) trips (loop_trips o))

(* The host's budget *)

(* Vector register files, as a count of registers of a number of bytes: SSE's,
   AVX2's, NEON's, and AVX-512's at its full width. *)
let files = [ (16, 16); (16, 32); (32, 16); (32, 64) ]
let file_id (count, bytes) = Printf.sprintf "%dx%d" count bytes
let registers (count, bytes) =
  { Renderer.count; bytes; chains = Some (count / 2) }

let host file =
  let row =
    List.find
      (fun cell -> cell "renderer" = "cpu")
      (Golden.rows "renderers.golden")
  in
  Kernel_opts.renderer_of_row (fun column ->
      if column = "registers" then file_id file else row column)

(* The host's renderer without its registers. *)
let unbudgeted =
  let row =
    List.find
      (fun cell -> cell "renderer" = "cpu")
      (Golden.rows "renderers.golden")
  in
  Kernel_opts.renderer_of_row (fun column ->
      if column = "registers" then "" else row column)

(* The kernels of lorenz_simple's step that the tolk bench times, without the
   optimisations a search chose for them. *)
let lorenz =
  let graph name =
    let file =
      Filename.concat
        (Filename.dirname Sys.executable_name)
        ("../../../../bench/" ^ name ^ ".graph")
    in
    let k =
      Graph.of_string (In_channel.with_open_bin file In_channel.input_all)
    in
    match Ops.arg k with
    | Ops.Kernel info ->
        Ops.replace k ~arg:(Kernel { info with opts_to_apply = None })
    | _ -> k
  in
  List.map
    (fun name -> (name, lazy (graph name)))
    [
      "r_128_16_3_4_4_3_3_400_400"; "r_32_256_50_4_4_2_4_4"; "r_32_3_2_4_3_400";
    ]

(* rune's contraction of 8 groups of 256 rows, each row read at an index read
   from memory, as rune lowers it for the host. *)
let contracting_groups =
  ( "contracting_groups",
    lazy
      (Graph.of_string
         (In_channel.with_open_bin "contracting_groups.graph"
            In_channel.input_all)) )

let host_kernels =
  List.map
    (fun name -> (name, lazy (kernel name)))
    (List.sort_uniq String.compare
       (List.map (fun c -> c.kernel) recorded_cases))
  @ lorenz @ [ contracting_groups ]

let optimized k file =
  let s = K.v k (host file) in
  K.convert_weak_to_global s;
  Heuristic.hand_coded_optimizations s

(* The ranges a reduce closes that are axes of its kernel [s]. *)
let is_upcast r = Ops.axis_type r = Ops.Axis_type.Upcast

(* The output lanes of [s]: the product of its upcast axes no reduce closes. *)
let output_lanes s =
  List.fold_left
    (fun n i ->
      match List.nth (K.full_shape s) i with Ops.Int m -> n * m | _ -> n)
    1
    (K.axes_of ~reduce:false s [ Ops.Axis_type.Upcast ])

(* The shapes of kernels the budget is checked on, once optimised for [file]. *)
let shapes k file =
  let reduces = List.length (K.reduceops (optimized k file)) in
  List.filter_map
    (fun (label, holds) -> if holds then Some label else None)
    [
      ("no reduce", reduces = 0);
      ("one reduce", reduces = 1);
      ("several reduces", reduces > 1);
    ]

(* [k] with its 32-bit floats made 64-bit ones. *)
let retyped k =
  let text = Graph.to_string k in
  let f32 = "dtypes.f32" and f64 = "dtypes.f64" in
  let n = String.length f32 and b = Buffer.create (String.length text) in
  let rec go i =
    if i >= String.length text then ()
    else if i + n <= String.length text && String.sub text i n = f32 then begin
      Buffer.add_string b f64;
      go (i + n)
    end
    else begin
      Buffer.add_char b text.[i];
      go (i + 1)
    end
  in
  go 0;
  Graph.of_string (Buffer.contents b)

(* Registers held by kernels of known optimisations on AVX2's file, 16 of 32
   bytes, from the count's statement: each reduce holds one accumulator for
   each output lane, and a register holds 8 floats or 4 doubles, no more than
   a store writes at consecutive addresses. *)
(* tangent_products keeps its own input in tangent_products.tolk: the budget
   cases here unroll the shape its reduces have with their ranges pinned
   (D280), which upstream's kernel does not have. *)
let held_cases =
  let up axis amount =
    Opt.Split { axis; amount; target = Opt.Upcast; top = false }
  in
  let avx2 = (16, 32) in
  cases "on AVX2 a kernel's accumulators hold"
    ~id:(fun (name, _, _, _) -> name)
    [
      (* 16 floats stored at consecutive addresses by 4 rows, the matmul's
         reduce unrolled by 4 and still looping: 64 lanes, 8 a register. *)
      ("8 registers for a 16 by 4 tile of floats", "matmul", false,
       ([ up 1 16; up 0 4; up 4 4 ], 8));
      (* 8 doubles by 4 rows: 32 lanes, 4 a register. *)
      ("8 registers for an 8 by 4 tile of doubles", "matmul", true,
       ([ up 1 8; up 0 4; up 4 4 ], 8));
      (* 4 rows, which the store writes 128 floats apart: one lane a
         register. *)
      ("4 registers for 4 lanes stored apart", "matmul", false, ([ up 0 4 ], 4));
      (* 2 reduces of 16 output lanes stored 4 at consecutive addresses, 4 a
         register: 4 registers each. *)
      ("8 registers for two sums of 16 lanes", "tangent_products", false,
       ([ up 2 4; up 1 4; up 5 0 ], 8));
      (* One reduce of 4 output lanes stored at consecutive addresses. *)
      ("1 register for one reduce of 4 lanes", "max_rows", false,
       ([ up 0 4; up 2 0 ], 1));
    ]
    (fun (_, name, doubles, (opts, expected)) ->
      let k = kernel name in
      let k = if doubles then retyped k else k in
      let s = K.v k (host avx2) in
      K.convert_weak_to_global s;
      List.iter
        (fun o ->
          match K.apply_opt s o with
          | Ok _ -> ()
          | Error (lazy e) -> failf "%a: %s" Opt.pp o e)
        opts;
      equal int expected (Heuristic.held_registers s (registers avx2)))

(* Where a kernel's second sum runs: in a loop of its own after the
   contraction's ([Apart]), over the contraction's own range ([Shared]), inside
   the contraction's loop ([Nested]), or before it, its value a factor of the
   contraction's product ([Fed]). *)
type second_sum = Apart | Shared | Nested | Fed

(* [out[i, j] = Σ_r a[i, r] b[r, j] + inner (Σ_q c[., q] d[q, j])] over [rows]
   [i], [cols] [j], [depth] [r] and [terms] [q], in float32 but the second sum,
   of [second_type], float64 by default. [c] reads [i] where the second sum is
   [Apart], [Shared] or [Fed], [r] where it is [Nested], inside the
   contraction's product. [Fed] multiplies the contraction's product by the
   second sum: [Σ_r a[i, r] b[r, j] inner (Σ_q c[i, q] d[q, j])]. *)
let two_sums ?(second_type = Dtype.Float64) ~rows ~cols ~depth ~terms second =
  let open Ops.O in
  let param slot size dt = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let terms = if second = Shared then depth else terms in
  let out = param 0 Stdlib.(rows * cols) Dtype.Float32
  and a = param 1 Stdlib.(rows * depth) Dtype.Float32
  and b = param 2 Stdlib.(depth * cols) Dtype.Float32
  and c = param 3 Stdlib.(max rows depth * terms) second_type
  and d = param 4 Stdlib.(terms * cols) second_type in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int cols) [ 1 ]
  and r = Ops.range ~axis_type:Weak (Ops.Int depth) [ 2 ] in
  let q =
    if second = Shared then r
    else Ops.range ~axis_type:Weak (Ops.Int terms) [ 3 ]
  in
  let inner =
    let row = if second = Nested then r else i in
    let sum =
      Ops.reduce
        (Ops.index c [ (row * int terms) + q ]
        * Ops.index d [ (q * int cols) + j ])
        Add [ q ]
    in
    if Dtype.equal second_type Dtype.Float32 then sum
    else Ops.cast sum Dtype.Float32
  in
  let row = Ops.index a [ (i * int depth) + r ]
  and column = Ops.index b [ (r * int cols) + j ] in
  let sum =
    match second with
    | Nested -> Ops.reduce (row * (column + inner)) Add [ r ]
    | Fed -> Ops.reduce (row * column * inner) Add [ r ]
    | Apart | Shared -> Ops.reduce (row * column) Add [ r ] + inner
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ (i * int cols) + j ]) sum) [ i; j ] ]

(* Registers held on AVX2's file by [two_sums]' float32 and float64 sums over 8
   columns stored at consecutive addresses by 4 rows: 32 lanes each, 4 registers
   of floats and 8 of doubles. Sums that run at once hold both, 12; sums in
   loops one after the other hold the larger, 8, but where the second, of at
   most 32 terms and the kernel's last reduce axis, the unroll takes whole: it
   then runs as straight-line code beside the first's results, 12. Where the
   contraction sums more terms, the unroll takes the contraction's and the
   second loops. A sum whose value the other's product reads holds its results
   through the other's loop, 12. *)
let held_apart =
  let up axis amount =
    Opt.Split { axis; amount; target = Opt.Upcast; top = false }
  in
  let avx2 = (16, 32) in
  cases "on AVX2 the accumulators of two sums" ~id:fst
    [
      ("in loops one after the other take the larger, 8", (Apart, 64, 64, 8));
      ("of one loop take both, 12", (Shared, 64, 64, 12));
      ("one inside the other's loop take both, 12", (Nested, 64, 64, 12));
      ( "one of 16 terms the unroll takes whole after the other's loop of 4 \
         take both, 12",
        (Apart, 4, 16, 12) );
      ( "one of 4 terms after a loop of 64 whose unroll the contraction takes \
         take the larger, 8",
        (Apart, 64, 4, 8) );
      ( "one whose value the other's product reads take both, 12",
        (Fed, 256, 64, 12) );
    ]
    (fun (_, (second, depth, terms, expected)) ->
      let k = two_sums ~rows:16 ~cols:64 ~depth ~terms second in
      let s = K.v k (host avx2) in
      K.convert_weak_to_global s;
      List.iter
        (fun o ->
          match K.apply_opt s o with
          | Ok _ -> ()
          | Error (lazy e) -> failf "%a: %s" Opt.pp o e)
        [ up 1 8; up 0 4 ];
      equal int expected (Heuristic.held_registers s (registers avx2)))

let budget_rows =
  List.concat_map
    (fun (name, k) -> List.map (fun file -> (name, k, file)) files)
    host_kernels

(* The budget judges an upcast before it splits, and [held_registers] reads
   the kernel after: where a later split nests a stored term, as
   [(a * 4 + b) * 3 + c], the term is no consecutive run. *)
let r_128 = "r_128_16_3_4_4_3_3_400_400"
let r_32_256 = "r_32_256_50_4_4_2_4_4"

let budget =
  group "the register budget"
    [
      cases "a kernel's accumulators take at most half the registers"
        ~id:(fun (name, _, file) -> name ^ " " ^ file_id file)
        budget_rows
        (fun (name, k, file) ->
          let s = optimized (Lazy.force k) file in
          at_most ~msg:name int ~than:(fst file / 2)
            (Heuristic.held_registers s (registers file)));
      (* 4 reduces of 12 output lanes, read as 3 at consecutive addresses a
         register, in two loops one after the other, 2 reduces each. *)
      test "r_128 on AVX2 reads 8 registers once its stored term is nested"
        (fun () ->
          let k = Lazy.force (List.assoc r_128 host_kernels) in
          equal int 8
            (Heuristic.held_registers (optimized k (16, 32))
               (registers (16, 32))));
      (* A sum over a loop of 4 trips, then a sum of 4 terms the unroll takes
         whole, added: 16 lanes stored at consecutive addresses by 2 rows, 32
         lanes, 4 registers a sum. The sum unrolled whole runs as straight-line
         code beside the loop's results, so both hold 8 registers at once and
         the rows take 2. *)
      test "r_32_256 on AVX2 holds its sum unrolled whole beside its loop's"
        (fun () ->
          let k = Lazy.force (List.assoc r_32_256 host_kernels) in
          let s = optimized k (16, 32) in
          equal int ~msg:"output lanes" 32 (output_lanes s);
          equal int ~msg:"registers" 8
            (Heuristic.held_registers s (registers (16, 32))));
      test "the kernels the budget is checked on have each of its shapes"
        (fun () ->
          let found =
            List.sort_uniq String.compare
              (List.concat_map
                 (fun (_, k, file) -> shapes (Lazy.force k) file)
                 budget_rows)
          in
          equal (list string)
            [ "no reduce"; "one reduce"; "several reduces" ]
            found);
    ]

(* A file of no fewer registers, each no narrower, holds no fewer lanes. *)
let more_registers =
  let wider (c0, b0) (c1, b1) = c0 <= c1 && b0 <= b1 && (c0, b0) <> (c1, b1) in
  let rows =
    List.concat_map
      (fun (name, k) ->
        List.concat_map
          (fun f ->
            List.filter_map
              (fun g -> if wider f g then Some (name, k, f, g) else None)
              files)
          files)
      host_kernels
  in
  cases "on the host a larger register file never holds fewer output lanes"
    ~id:(fun (name, _, f, g) ->
      Printf.sprintf "%s %s %s" name (file_id f) (file_id g))
    rows
    (fun (_, k, f, g) ->
      let k = Lazy.force k in
      at_most int
        ~than:(output_lanes (optimized k g))
        (output_lanes (optimized k f)))


(* The axis and amount of [s]'s first optimisation, when it is an upcast. *)
let first_upcast s =
  match K.applied_opts s with
  | Opt.Split { axis; amount; target = Opt.Upcast; _ } :: _ ->
      Some (axis, amount)
  | _ -> None

(* Whether the axis [axis] of [k] holds a multiple of 32 elements, so that an
   upcast of floats by 16 leaves an axis of doubles to fill. *)
let divisible_by_32 k axis =
  match List.nth (K.full_shape k) axis with
  | Ops.Int n -> n mod 32 = 0
  | _ -> false

(* Whether a store of [k] writes the axis [axis] at unit stride. *)
let stored_at_unit_stride k axis =
  let r = List.nth (K.rngs k) axis in
  List.exists
    (fun u ->
      Ops.op u = Op.Store
      && List.memq r
           (Ops.split_uop (Ops.get_idx (Ops.nth (Ops.nth u 0) 1)) Op.Add))
    (Ops.toposort ~calls:Skip (K.ast k))

let doubles =
  let rows =
    List.concat_map
      (fun (name, k) ->
        List.filter_map
          (fun file ->
            let k = Lazy.force k in
            let s = optimized k file in
            let floats =
              K.reduceops s <> []
              && List.for_all
                   (fun u -> Dtype.equal (Ops.dtype u) Float32)
                   (K.reduceops s)
            in
            let input = K.v k (host file) in
            K.convert_weak_to_global input;
            match first_upcast s with
            | Some (axis, 16)
              when floats && divisible_by_32 input axis
                   && stored_at_unit_stride input axis
                   && Heuristic.held_registers s (registers file)
                      = fst file / 2 ->
                Some (name, k, file, s)
            | _ -> None)
          files)
      host_kernels
  in
  cases
    "on the host a reduce of doubles over a stored axis of a multiple of 32 \
     takes half the lanes of floats, in the registers floats fill"
    ~id:(fun (name, _, file, _) -> name ^ " " ^ file_id file)
    rows
    (fun (_, k, file, s) ->
      let d = optimized (retyped k) file in
      equal
        (option (pair int int))
        (Option.map (fun (axis, n) -> (axis, n / 2)) (first_upcast s))
        (first_upcast d);
      equal int
        (Heuristic.held_registers s (registers file))
        (Heuristic.held_registers d (registers file)))

(* [out[16i + j] = a[16i + j] + 1] over 64 [i] and 16 [j] of type [dt]. *)
let incremented dt =
  let out = Shape.param ~shape:[ Ops.Int 1024 ] 0 Float32
  and a = Shape.param ~shape:[ Ops.Int 1024 ] 1 Float32 in
  let i = Ops.range ~axis_type:Weak ~dtype:dt (Int 64) [ 0 ]
  and j = Ops.range ~axis_type:Weak ~dtype:dt (Int 16) [ 1 ] in
  let at x = Ops.index x [ Ops.O.((i * Ops.int ~dtype:dt 16) + j) ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (at out) Ops.O.(at a + Ops.float 1.)) [ i; j ] ]

(* A range's integer type is how its index is computed: the heuristic splits a
   range of each type as it does one of the weak type, into lanes on the host
   and into threads and lanes on a GPU. *)
let range_types =
  cases "a range of a typed integer is split as one of the weak integer"
    ~id:(fun (ren, dt) -> Format.asprintf "%a on %s" Dtype.pp dt ren)
    (List.concat_map
       (fun ren -> List.map (fun dt -> (ren, dt)) Dtype.[ Int32; Int64; Uint32 ])
       [ "cpu"; "cuda" ])
    (fun (ren, dt) ->
      let opts dt =
        let s = K.v (incremented dt) (renderer ren) in
        K.convert_weak_to_global s;
        K.applied_opts (Heuristic.hand_coded_optimizations s)
      in
      equal (list Kernel_opts.opt) (opts Weak_int) (opts dt))

(* [k] with its index arithmetic in [dt]: each weak integer constant that a
   range or the arithmetic over ranges reads becomes one of [dt], a cast of the
   weak one, and they take its type. A buffer's size and a constant of a value
   stay. *)
let typed dt k =
  let seen = Ops.Tbl.create 256 and seen_index = Ops.Tbl.create 256 in
  let rec go ~index u =
    let tbl = if index then seen_index else seen in
    match Ops.Tbl.find_opt tbl u with
    | Some v -> v
    | None ->
        let v =
          match Ops.op u with
          | Op.Param | Op.Buffer | Op.Alloc -> u
          | Op.Const when Ops.dtype u = Dtype.Weak_int ->
              if index then Ops.const ~dtype:dt (Ops.value u) else u
          | _ ->
              let index = Ops.dtype u = Dtype.Weak_int in
              Ops.replace u ~src:(List.map (go ~index) (Ops.src u))
        in
        Ops.Tbl.replace tbl u v;
        v
  in
  go ~index:false k

(* The optimisations of a recorded case's kernel, built by [build]. *)
let optimised_opts build c =
  let info k =
    match Ops.arg k with Ops.Kernel i -> i.applied_opts | _ -> []
  in
  Setting.context
    (Setting.B (Setting.no_color, true) :: c.settings)
    (fun () ->
      info
        (Postrange.apply_opts ~hand_coded:Heuristic.hand_coded_optimizations
           (build (kernel c.kernel))
           (renderer_of c)))

(* The strides, tiles and divisors the heuristic reads of an index are
   constants of its type: a kernel whose index computes in [Int32] takes the
   optimisations of the same kernel in the weak integer. *)
let typed_kernels =
  cases "a kernel indexed in a typed integer is optimised as in the weak one"
    ~id:(fun c -> c.name)
    recorded_cases
    (fun c ->
      equal (list Kernel_opts.opt)
        (optimised_opts Fun.id c)
        (optimised_opts (typed Int32) c))

(* Tensor cores' warp tiles *)

(* The fewest workgroups a local split after a tensor core leaves. *)
let local_workgroups = 256

(* The outputs a lane of [o] holds: the product of the sizes of its upcast
   axes that a stored address reads. *)
let lane_outputs_of o =
  let stored =
    List.filter_map
      (fun u -> if Ops.op u = Op.Store then Some (Ops.nth u 0) else None)
      (Ops.toposort ~calls:Skip (K.ast o))
  in
  let read r =
    List.exists
      (fun s -> Ops.Nodes.mem r (Ops.backward_slice ~calls:Skip s))
      stored
  in
  List.fold_left
    (fun n r -> if read r then n * Bigint.to_int (size r) else n)
    1
    (List.map (List.nth (K.rngs o)) (K.axes_of o [ Upcast ]))

(* The outputs a lane of [c]'s optimised kernel holds. *)
let lane_outputs c =
  Setting.context c.settings (fun () ->
      let k = K.v (kernel c.kernel) (renderer_of c) in
      K.convert_weak_to_global k;
      lane_outputs_of (Heuristic.hand_coded_optimizations k))

let recorded name = List.find (fun c -> c.name = name) recorded_cases

(* Contractions in registers *)

(* The threads of a workgroup of [c]'s optimised kernel. *)
let workgroup c =
  Setting.context c.settings (fun () ->
      let k = K.v (kernel c.kernel) (renderer_of c) in
      K.convert_weak_to_global k;
      let o = Heuristic.hand_coded_optimizations k in
      List.fold_left
        (fun n axis -> n * Bigint.to_int (size (List.nth (K.rngs o) axis)))
        1
        (K.axes_of o [ Local ]))

(* [name]'s kernel optimised on [ren]. *)
let optimised_on ren name =
  let k = K.v (kernel name) ren in
  K.convert_weak_to_global k;
  Heuristic.hand_coded_optimizations k

(* [out[i, j] = sum_k x[i, k] w[j, k]] in float32 over [rows] rows of [cols]
   columns and [depth] terms, both operands laid out along the sum, as a
   linear layer reads its weight, optimised on [ren]. *)
let product_on ren (rows, cols, depth) =
  let open Ops.O in
  let param slot size = Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32 in
  let out = param 0 Stdlib.(rows * cols)
  and x = param 1 Stdlib.(rows * depth)
  and w = param 2 Stdlib.(cols * depth) in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 1 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int cols) [ 2 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 0 ] in
  let sum =
    Ops.reduce
      (Ops.index x [ (i * int depth) + k ] * Ops.index w [ (j * int depth) + k ])
      Add [ k ]
  in
  let sink =
    Ops.sink ~kernel:(Ops.kernel_info ())
      [ Ops.end_ (Ops.store (Ops.index out [ (i * int cols) + j ]) sum) [ i; j ] ]
  in
  let s = K.v sink ren in
  K.convert_weak_to_global s;
  Heuristic.hand_coded_optimizations s

(* [out[i, j] = a[i, j] * b[i, j]] with [a = sum_k x[i, k] w1[j, k]] and
   [b = sum_k x[i, k] w3[j, k]] in float32, two products of one [x], as a
   SwiGLU's two projections of one input, optimised on [ren]. *)
let paired_on ren (rows, cols, depth) =
  let open Ops.O in
  let param slot size = Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32 in
  let out = param 0 Stdlib.(rows * cols)
  and x = param 1 Stdlib.(rows * depth)
  and w1 = param 2 Stdlib.(cols * depth)
  and w3 = param 3 Stdlib.(cols * depth) in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 1 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int cols) [ 2 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 0 ] in
  let sum w =
    Ops.reduce
      (Ops.index x [ (i * int depth) + k ] * Ops.index w [ (j * int depth) + k ])
      Add [ k ]
  in
  let sink =
    Ops.sink ~kernel:(Ops.kernel_info ())
      [
        Ops.end_
          (Ops.store (Ops.index out [ (i * int cols) + j ]) (sum w1 * sum w3))
          [ i; j ];
      ]
  in
  let s = K.v sink ren in
  K.convert_weak_to_global s;
  Heuristic.hand_coded_optimizations s

(* [out[i, j] = sum_k x1[i, k] w1[j, k] + sum_k x2[i, k] w2[j, k] + sum_k
   x3[i, k] w3[j, k]] in float32, three products along their sum that share
   no operand, as a layer's input gradient sums its three projections',
   optimised on [ren]. *)
let three_on ren (rows, cols, depth) =
  let open Ops.O in
  let param slot size = Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32 in
  let out = param 0 Stdlib.(rows * cols) in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 1 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int cols) [ 2 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 0 ] in
  let sum n =
    let x = param Stdlib.((2 * n) + 1) Stdlib.(rows * depth)
    and w = param Stdlib.((2 * n) + 2) Stdlib.(cols * depth) in
    Ops.reduce
      (Ops.index x [ (i * int depth) + k ] * Ops.index w [ (j * int depth) + k ])
      Add [ k ]
  in
  let sink =
    Ops.sink ~kernel:(Ops.kernel_info ())
      [
        Ops.end_
          (Ops.store
             (Ops.index out [ (i * int cols) + j ])
             (sum 0 + sum 1 + sum 2))
          [ i; j ];
      ]
  in
  let s = K.v sink ren in
  K.convert_weak_to_global s;
  Heuristic.hand_coded_optimizations s

(* sm_89's renderer, which states the 100 units of an RTX 5000 Ada. *)
let sm_89 =
  lazy
    (Cstyle.without_compiler
       {
         Helpers.Target.empty with
         device = "CUDA";
         renderer = "CUDA";
         arch = "sm_89";
       })

(* sm_75's renderer, which copies nothing asynchronously. *)
let sm_75 =
  lazy
    (Cstyle.without_compiler
       {
         Helpers.Target.empty with
         device = "CUDA";
         renderer = "CUDA";
         arch = "sm_75";
       })

(* gfx942's renderer, a CDNA part whose workgroup shares 64 KiB. *)
let gfx942 =
  Cstyle.without_compiler (Kernel_calls.target_of_string "AMD:HIP:gfx942")

let blocks =
  group "a contraction in registers"
    [
      (* Blocked, a sum of three products along their sum would hold 64
         partials of each product for each of 128 threads, 96 KiB, where sm_75
         holds 48 and gfx942 64: its reduce stays whole, where its threads'
         split failed the compile. *)
      cases
        "a reduce split into threads keeps its partials within shared memory"
        ~id:fst
        [ ("sm_75", Lazy.force sm_75); ("gfx942", gfx942) ]
        (fun (_, ren) ->
          let o = three_on ren (6128, 768, 768) in
          equal ~msg:"blocked" int 64 (lane_outputs_of o));
      (* Two workgroups of 128 threads on each of 100 units are 25600
         threads: the heads' projection blocked keeps 28160, a product of
         2048 by 768 would keep 24576. *)
      cases "on sm_89 a contraction blocks where its threads give each unit \
             two workgroups"
        ~id:fst
        [
          ("heads_projection", 64);
          ("matmul_768", 16);
          ("batched_768", 16);
          ("two_batches_768", 16);
        ]
        (fun (name, outputs) ->
          equal int outputs
            (lane_outputs_of (optimised_on (Lazy.force sm_89) name)));
      (* 768 columns, which 3 divides, are upcast by 4, in batches or not,
         with or without a bias the batches do not read; 440 columns are 55
         runs of 8 outputs, which hold a SIMD group only padded; a
         projection into 4 heads of 110, its heads upcast whole, lends their
         second upcast to the width, padded, with or without a bias of each
         head, which the width does not read; attention's scores plus
         biases of each key and query, which no head reads, along the
         queries and keys; and 1000 rows by 1000 columns, 125 runs of 8 that
         no power of two divides, which hold a SIMD group padded to 128,
         within core_waste, where no layout blocks unpadded. *)
      cases "on a GPU, both upcast axes reused, a thread holds 8 by 8 outputs \
             in a workgroup of 128 threads"
        ~id:Fun.id
        [
          "matmul_cuda";
          "matmul_256_cuda";
          "matmul_256_amd";
          "scores_cuda";
          "matmul_768_cuda";
          "batched_768_cuda";
          "batched_768_amd";
          "batched_768_biased_cuda";
          "batched_768_biased_amd";
          "two_batches_768_cuda";
          "two_batches_768_amd";
          "matmul_440_cuda";
          "heads_projection_cuda";
          "heads_projection_amd";
          "heads_projection_biased_cuda";
          "heads_projection_biased_amd";
          "scores_biased_cuda";
          "scores_biased_amd";
          "scores_biased_first_cuda";
          "scores_biased_first_amd";
          "matmul_1000_cuda";
          "matmul_1000_amd";
        ]
        (fun name ->
          let c = recorded name in
          equal ~msg:"outputs" int 64 (lane_outputs c);
          equal ~msg:"threads" int 128 (workgroup c));
      (* A bias of each output, which the batches do not read, shares no
         element of the product: 2 batches, which the upcasts by 3 or 4 do
         not take, and 4, which 4 divides, are optimised as without it. *)
      cases "a bias the batches do not read leaves a batched product's \
             optimisations as without it"
        ~id:(fun (ren, kernel, _) -> ren ^ " " ^ kernel)
        (List.concat_map
           (fun kernel ->
             [
               ("cuda", kernel, lazy (renderer "cuda"));
               ("amd", kernel, lazy (renderer "amd"));
               ("sm_89", kernel, sm_89);
             ])
           [ "two_batches_768"; "batched_768" ])
        (fun (_, kernel, ren) ->
          let opts name =
            K.applied_opts (optimised_on (Lazy.force ren) name)
          in
          equal (list Kernel_opts.opt) (opts kernel) (opts (kernel ^ "_biased")));
      (* Blocked, 48 rows by 1024 columns would keep 768 threads. *)
      cases "a thread holds 4 by 3 outputs where its blocked kernel would keep \
             too few threads"
        ~id:Fun.id [ "matmul_48_cuda" ]
        (fun name -> equal int 12 (lane_outputs (recorded name)));
      (* Two products of one input, 6128 rows by 2048 over 768 (AION-1's fc1
         and fc3 at 16 objects of 383 tokens), take the staged tile with 8 by
         4 outputs of each a thread, 64 accumulators in all: their shared
         rows staged once, every product's tiles fit two stages. *)
      test
        "on sm_89 two products of one input take the staged tile, each at 8 \
         by 4 a thread"
        (fun () ->
          let o = paired_on (Lazy.force sm_89) (6128, 2048, 768) in
          equal ~msg:"outputs" int 32 (lane_outputs_of o);
          shows "staged in every product"
            (fun o -> Stage.stages_every_product (K.ren o) (K.ast o))
            o);
      (* One AION-1 object's 858 rows, 48 rows and 580 rows over 2048 fall
         short of core_threads; the staged tile takes them, 4 by 4 a thread
         in 128 threads. 8 columns pad past four times the work in the tile,
         which refuses them: their rows, padded to 860, stream. *)
      cases "on sm_89 a float32 product short of core_threads takes the \
             staged tile where the tile takes it"
        ~id:(fun ((m, n, k), _) -> Printf.sprintf "%d by %d over %d" m n k)
        [
          ((858, 768, 768), (16, 128));
          ((48, 1024, 1024), (16, 128));
          ((580, 768, 2048), (16, 128));
          ((858, 8, 768), (32, 32));
        ]
        (fun (shape, (outputs, threads)) ->
          let o = product_on (Lazy.force sm_89) shape in
          equal ~msg:"outputs" int outputs (lane_outputs_of o);
          equal ~msg:"threads" int threads
            (List.fold_left
               (fun n axis ->
                 n * Bigint.to_int (size (List.nth (K.rngs o) axis)))
               1
               (K.axes_of o [ Local ])));
      (* The mask lies in memory, so its 2 batches of 2 heads fold it in no
         lane, and stay loops. 1536 positions, which 3 divides, are taken by 8
         too. *)
      cases "a thread holds 8 by 8 outputs of one head under a mask in memory"
        ~id:Fun.id
        [
          "scores_masked_cuda";
          "scores_masked_amd";
          "scores_masked_1536_cuda";
          "scores_masked_1536_amd";
        ] (fun name -> equal int 64 (lane_outputs (recorded name)));
    ]

(* The order of each of [o]'s sums: for each reduce, the ranges it closes,
   each by its role and size. A loop adds its trips in turn and an upcast's
   lanes are added together each trip, so these fix the order in which an
   output adds its terms. *)
let sum_order o =
  let range r =
    Format.asprintf "%a %a" Ops.Axis_type.pp (Ops.axis_type r) Bigint.pp_print
      (size r)
  in
  List.map (fun red -> List.map range (List.tl (Ops.src red))) (K.reduceops o)

(* The compute units a target states move its speed alone ([Renderer.t]'s
   [units]): every GPU kernel of the suite sums in the order it takes where
   its renderer states none, from one unit to more than any part has. *)
let units_keep_order =
  let gpu = [ "metal"; "cuda"; "amd" ] in
  let rows =
    List.filter
      (fun cell -> List.mem (cell "renderer") gpu)
      (Golden.rows "renderers.golden")
  in
  let with_units row n =
    Kernel_opts.renderer_of_row (fun column ->
        if column = "units" then string_of_int n else row column)
  in
  let kernels name =
    List.sort_uniq String.compare
      (List.filter_map
         (fun c -> if c.renderer = name && plain c then Some c.kernel else None)
         recorded_cases)
  in
  let units = [ 1; 100; 1 lsl 20 ] in
  (* The order at no units, once a kernel and renderer. *)
  let unstated = Hashtbl.create 64 in
  let at_none row name =
    let key = (row "renderer", name) in
    match Hashtbl.find_opt unstated key with
    | Some order -> order
    | None ->
        let order = sum_order (optimised_on (with_units row 0) name) in
        Hashtbl.add unstated key order;
        order
  in
  let rows =
    List.concat_map
      (fun row ->
        List.concat_map
          (fun name -> List.map (fun n -> (row, name, n)) units)
          (kernels (row "renderer")))
      rows
  in
  cases "a kernel's sums keep their order whatever units its renderer states"
    ~id:(fun (row, name, n) ->
      Printf.sprintf "%s on %s at %d units" name (row "renderer") n)
    rows
    (fun (row, name, n) ->
      equal
        (list (list string))
        (at_none row name)
        (sum_order (optimised_on (with_units row n) name)))

(* The staged tile takes a product short of core_threads whatever units a
   target states: short of them its short tile, without them its blocked
   one, or the short one where the blocked one's pads are refused, each
   summing in the same runs; a product it refuses keeps 4 by 3 on both. *)
let staged_keep_order =
  let row =
    List.find
      (fun cell -> cell "renderer" = "cuda")
      (Golden.rows "renderers.golden")
  in
  let with_units n =
    Kernel_opts.renderer_of_row (fun column ->
        if column = "units" then string_of_int n else row column)
  in
  cases "a staged product's sums keep their order whatever units its \
         renderer states"
    ~id:(fun (m, n, k) -> Printf.sprintf "%d by %d over %d" m n k)
    [
      (858, 768, 768);
      (858, 768, 24);
      (858, 768, 110);
      (858, 12, 768);
      (858, 8, 768);
      (23, 768, 768);
      (48, 1024, 1024);
    ]
    (fun shape ->
      equal
        (list (list string))
        (sum_order (product_on (with_units 0) shape))
        (sum_order (product_on (with_units 100) shape)))

(* Groups past 2048 outputs *)

(* [c]'s optimised kernel. *)
let grouped c =
  Setting.context c.settings (fun () ->
      let k = K.v (kernel c.kernel) (renderer_of c) in
      K.convert_weak_to_global k;
      Heuristic.hand_coded_optimizations k)

(* Past 2048 outputs a GPU kernel groups its reduce where its outputs are
   fewer than its renderer's [stream_threads], 16384 on Metal and 32768 on
   CUDA and AMD, each of its reduces sums at least 256 values an output, and
   the kernel contracts no two operands. *)
let starved =
  let groups want name =
    (if want then shows else lacks)
      "grouped"
      (fun o -> K.group_for_reduces o > 0)
      (grouped (recorded name))
  in
  group "past 2048 outputs"
    [
      cases "a reduce of at least 256 values an output groups below \
             stream_threads outputs"
        ~id:Fun.id
        [
          "sum_rows_long_metal";
          "sum_rows_long_cuda";
          "sum_rows_long_amd";
          "sum_rows_16384_cuda";
          "sum_rows_16384_amd";
        ]
        (groups true);
      cases "eight reduces of at least 256 values an output group" ~id:Fun.id
        [ "sum_rows_eight_metal"; "sum_rows_eight_cuda"; "sum_rows_eight_amd" ]
        (groups true);
      cases "a reduce of fewer than 256 values an output does not group"
        ~id:Fun.id
        [
          "sum_rows_short_metal";
          "sum_rows_short_cuda";
          "sum_rows_short_amd";
          "sum_rows_240_metal";
          "sum_rows_240_cuda";
          "sum_rows_240_amd";
        ]
        (groups false);
      cases "two reduces of fewer than 256 values an output do not group"
        ~id:Fun.id
        [ "sum_rows_pair_metal"; "sum_rows_pair_cuda"; "sum_rows_pair_amd" ]
        (groups false);
      cases "a kernel of stream_threads outputs does not group" ~id:Fun.id
        [ "sum_rows_16384_metal" ] (groups false);
      cases "a contraction does not group" ~id:Fun.id
        [ "matmul_long_cuda"; "matmul_long_amd" ]
        (groups false);
    ]

(* The host's lanes *)

(* The kernel information of [k] lowered for the host with [file]'s
   registers. *)
let lowered k file =
  match Ops.arg (Codegen.full_rewrite_to_sink k (host file)) with
  | Ops.Kernel info -> info
  | _ -> failf "a lowered kernel has no kernel information"

(* The iterations of the loop a launch of [info]'s kernel splits into blocks: 1
   when it splits none. *)
let split_iterations (info : Ops.kernel_info) =
  match info.split with
  | None -> Some 1
  | Some { iterations = Int n; _ } -> Some n
  | Some _ -> None

(* Recorded kernels of few outputs on AVX2's file, with the iterations of the
   loop their launch splits into blocks and their output lanes, as the rules
   state them: however few outputs remain, an upcast takes what the budget
   holds. 8 products of 2^20 values take 8 lanes, a register of rows their
   matrix gathers by a transpose, and leave 1 iteration; 64 sums of 2^15 bfloat16 values
   32, 16 at unit stride and one 2 that fills them; the sums of 64 columns
   over 2^17 rows 16, a host vector of floats; 32 sums of 32, 4 lanes.
   gpt-oss's key and value projection takes 32 lanes of its 512 outputs and
   no unroll: 4 unrolled rows would take its conversion to 128 lanes, past
   64. *)
let lane_cases =
  cases "on AVX2 a recorded host kernel of few outputs takes its lanes"
    ~id:(fun (name, _, _) -> name)
    [
      ("matvec_tall", 1, 8);
      ("vecmat_long", 2, 32);
      ("column_sums", 4, 16);
      ("sum_rows", 8, 4);
      ("gpt_oss_kv", 16, 32);
      ("vecmat_1000", 125, 8);
    ]
    (fun (name, iterations, lanes) ->
      let avx2 = (16, 32) in
      equal (option int) ~msg:"iterations" (Some iterations)
        (split_iterations (lowered (kernel name) avx2));
      equal int ~msg:"lanes" lanes
        (output_lanes (optimized (kernel name) avx2)))

(* The most lanes a conversion of [s] computes at once: the product, over each
   upcast axis its value reads, of the lanes holding distinct values, [n / gcd n
   d] of [n] read as a quotient by [d], and none of a reduce's closed axes,
   whose lanes are summed before it. On a renderer that computes on vectors, a
   float sum of products computes a conversion its product reads one run of its
   widest output axis at a time, where the conversion holds every lane of each
   output axis of that width: the run's lanes. *)
let conversion_lanes s =
  let rec gcd a b = if b = 0 then a else gcd b (a mod b) in
  let upcast =
    List.filter_map
      (fun r -> if is_upcast r then Some (r, Bigint.to_int (size r)) else None)
      (K.rngs s)
  in
  let rec spread u =
    match List.assq_opt u upcast with
    | Some n -> [ (u, n) ]
    | None when Ops.op u = Op.Reduce ->
        let closed = List.tl (Ops.src u) in
        List.filter
          (fun (r, _) -> not (List.memq r closed))
          (spread (Ops.nth u 0))
    | None ->
        let lanes =
          List.fold_left
            (fun acc x ->
              List.fold_left
                (fun acc (r, n) ->
                  match List.assq_opt r acc with
                  | Some m when m >= n -> acc
                  | _ -> (r, n) :: List.remove_assq r acc)
                acc (spread x))
            [] (Ops.src u)
        in
        if Ops.op u = Op.Div && Ops.op (Ops.nth u 1) = Op.Const then
          let distinct n =
            match Ops.vmax (Ops.nth u 1) with
            | `Int d ->
                n / gcd n (Bigint.to_int Bigint.(rem (abs d) (of_int n)))
            | _ -> n
          in
          List.map (fun (r, n) -> (r, distinct n)) lanes
        else lanes
  in
  let nodes = Ops.toposort ~calls:Skip (K.ast s) in
  let reduces = List.filter (fun u -> Ops.op u = Op.Reduce) nodes in
  let reduced r =
    List.exists (fun red -> List.memq r (List.tl (Ops.src red))) reduces
  in
  let widest =
    List.fold_left (fun w (r, n) -> if reduced r then w else max w n) 1 upcast
  in
  let products =
    if (K.ren s).vector_lanes <= 1 then []
    else
      List.concat_map
        (fun red ->
          match Ops.arg red with
          | Ops.Reduce { op = Op.Add; _ }
            when Ops.op (Ops.nth red 0) = Op.Mul
                 && List.mem (Ops.dtype red) Dtype.[ Float32; Float64 ] ->
              Ops.toposort ~calls:Skip (Ops.nth red 0)
          | _ -> [])
        reduces
  in
  let lanes u =
    let s = spread u in
    let in_runs (r, n) =
      reduced r || n < widest || List.assq_opt r s = Some n
    in
    if List.memq u products && List.for_all in_runs upcast then widest
    else List.fold_left (fun n (_, l) -> n * l) 1 s
  in
  List.fold_left
    (fun most u -> if Ops.op u <> Op.Cast then most else max most (lanes u))
    1 nodes

(* Recorded kernels on AVX2's file, with their conversions' most lanes as the
   rule states them. A product of halves converts the product of 16 columns
   by 4 rows, and its sum is not unrolled, which would take 256 lanes.
   gpt-oss's key and value projection converts its 32 output lanes. A
   prompt's routed MXFP4 tiles convert 4 columns of codes by 8 bytes of 2
   codes each, and its 4 rows read their block's expert only as a quotient,
   which counts none: the sum keeps its unroll by 8. *)
let conversion_cases =
  cases "on AVX2 a recorded host kernel's conversions take their lanes"
    ~id:fst
    [ ("matmul_half", 64); ("gpt_oss_kv", 32); ("routed_tiles", 64) ]
    (fun (name, lanes) ->
      equal int lanes (conversion_lanes (optimized (kernel name) (16, 32))))

(* [k] as the hand-coded optimisations give it for a host's AVX2, which computes
   on vectors. *)
let on_avx2 k =
  let s = K.v k Kernel_calls.host in
  K.convert_weak_to_global s;
  Heuristic.hand_coded_optimizations s

(* [out[i, j] = sum_k float32 a[i, k] * float32 b[k, j]] over [rows] rows,
   [depth] terms and [cols] columns, [a] and [b] of [dt]. *)
let widened_product dt rows depth cols =
  let open Ops.O in
  let param slot size dt = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let out = param 0 Stdlib.(rows * cols) Dtype.Float32
  and a = param 1 Stdlib.(rows * depth) dt
  and b = param 2 Stdlib.(depth * cols) dt in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int cols) [ 1 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 2 ] in
  let wide p at = Ops.cast (Ops.index p [ at ]) Dtype.Float32 in
  let sum =
    Ops.reduce
      (wide a ((i * int depth) + k) * wide b ((k * int cols) + j))
      Add [ k ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ (i * int cols) + j ]) sum) [ i; j ] ]

(* The lanes [s] unrolls: the product of its upcast reduce axes. *)
let unrolled_lanes s =
  List.fold_left
    (fun n i ->
      match List.nth (K.full_shape s) i with Ops.Int m -> n * m | _ -> n)
    1
    (K.axes_of ~reduce:true s [ Ops.Axis_type.Upcast ])

(* Products of narrow operands widened to float32 on AVX2, with the lanes their
   sum unrolls and their conversions' most lanes. 4 rows by 16 columns over 16
   float16 terms upcasts 2 rows by the 16 columns: the sum runs along the
   columns, so the matrix's conversion computes a run of 16 lanes for each
   unrolled term, the rows' 2 by 16 unrolled terms 32, and the whole sum
   unrolls; counted whole, the matrix's 16 columns by 16 terms would take 256
   lanes, past 64. 2 rows by 256 columns over 3 bfloat16 terms unrolls its 3
   terms beside 32 columns by 2 rows. *)
let runs_unroll =
  cases "on AVX2 a host product whose conversion runs along its output unrolls"
    ~id:(fun (dt, rows, depth, cols, _, _) ->
      Format.asprintf "%a %dx%dx%d" Dtype.pp dt rows depth cols)
    [ (Dtype.Float16, 4, 16, 16, 16, 32); (Dtype.Bfloat16, 2, 3, 256, 3, 16) ]
    (fun (dt, rows, depth, cols, unrolled, converted) ->
      let s = on_avx2 (widened_product dt rows depth cols) in
      equal int ~msg:"unrolled lanes" unrolled (unrolled_lanes s);
      equal int ~msg:"conversion lanes" converted (conversion_lanes s))

(* One loop's sums: [o_s[i] = sum_j a[i, j] a[i, j + s]] for each [s] of [sums],
   over [outputs] rows of [terms] products of [dt]. *)
let sums_of_products dt ~sums ~outputs terms =
  let open Ops.O in
  let param slot size = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let row = Stdlib.(terms + sums) in
  let a = param sums Stdlib.(outputs * row) in
  let i = Ops.range ~axis_type:Weak (Ops.Int outputs) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int terms) [ 1 ] in
  let at s = Ops.index a [ (i * int row) + j + int s ] in
  let store s =
    let sum = Ops.reduce (at 0 * at s) Add [ j ] in
    Ops.store (Ops.index (param s outputs) [ i ]) sum
  in
  let stores = Ops.group (List.init sums store) in
  Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.end_ stores [ i ] ]

(* 8 registers of AVX2 hold a loop's running values. 8 outputs fill a register:
   floats then add 4 lanes in the trip, and integers the lanes of two
   registers. *)
let sums_unroll =
  cases "on AVX2 a loop's sums unroll by two registers whose values fit"
    ~id:(fun (dt, sums, outputs, terms, _) ->
      Format.asprintf "%d of %d %a over %d terms" sums outputs Dtype.pp dt terms)
    [
      (Dtype.Float64, 1, 1, 256, 8);
      (Float64, 1, 1, 260, 4);
      (Float32, 1, 1, 256, 16);
      (Float32, 1, 4, 256, 16);
      (Float32, 2, 4, 256, 8);
      (Float32, 4, 4, 256, 4);
      (Float32, 1, 8, 256, 4);
      (Int32, 1, 4, 256, 16);
      (Int32, 2, 4, 256, 8);
      (Int32, 1, 8, 256, 16);
    ]
    (fun (dt, sums, outputs, terms, lanes) ->
      let s = on_avx2 (sums_of_products dt ~sums ~outputs terms) in
      equal int lanes (unrolled_lanes s))

let conversions_bounded =
  cases "on the host a conversion computes at most 64 lanes"
    ~id:(fun (name, _, file) -> name ^ " " ^ file_id file)
    budget_rows
    (fun (name, k, file) ->
      at_most ~msg:name int ~than:64
        (conversion_lanes (optimized (Lazy.force k) file)))

(* The lanes an iteration of [s] computes: the product of its upcast axes,
   those its unroll takes among them. *)
let iteration_lanes s =
  match K.upcast_size s with Ops.Int n -> n | _ -> failf "unknown lanes"

let iterations_bounded =
  cases "on the host an iteration computes at most 512 lanes"
    ~id:(fun (name, _, file) -> name ^ " " ^ file_id file)
    budget_rows
    (fun (name, k, file) ->
      at_most ~msg:name int ~than:512
        (iteration_lanes (optimized (Lazy.force k) file)))

(* The lanes of each vector type a host source declares. *)
let vector_types src =
  let key = "ext_vector_type(" in
  let rec go acc i =
    match String.index_from_opt src i 'e' with
    | None -> acc
    | Some j
      when j + String.length key <= String.length src
           && String.sub src j (String.length key) = key ->
        let k = j + String.length key in
        let close = String.index_from src k ')' in
        go (int_of_string (String.sub src k (close - k)) :: acc) close
    | Some j -> go acc (j + 1)
  in
  go [] 0

(* rune's contraction of 8 groups, whose iteration the hand-coded optimisations
   give 512 lanes on AVX2, its rows gathered at an index read from memory: Clang
   computes at most 64 lanes of a vector at once ({!Renderer.t.vector_lanes}),
   and its program declares no wider vector. Codegen's suite holds the law for
   every operation; this is the recorded kernel it was found on. *)
let vectors_bounded =
  test
    "on AVX2 rune's contraction of 8 groups declares vectors of at most 64 \
     lanes" (fun () ->
      let prg =
        Codegen.to_program
          (Lazy.force (snd contracting_groups))
          (Cstyle.without_compiler
             (Kernel_calls.target_of_string "CPU:CLANG:x86_64,x86-64-v3"))
      in
      let src =
        match Ops.arg (Ops.nth prg 2) with
        | Ops.String s -> s
        | _ -> failf "a program's third source is its source"
      in
      equal (list int) [] (List.filter (fun l -> l > 64) (vector_types src)))

(* rune's contraction of 8 groups on AVX2's file: its stores' axis takes 16
   lanes, an upcast by 4 of its other output axis would leave 64 lanes for
   its 16 rows, 1024, past 512, and the fill by 2 leaves 32: its rows unroll
   whole. *)
let room_for_unroll =
  test "on AVX2 an output upcast leaves room for the whole unroll of an axis \
        of at most 32"
    (fun () ->
      let s = optimized (Lazy.force (snd contracting_groups)) (16, 32) in
      equal ~msg:"output lanes" int 32 (output_lanes s);
      equal ~msg:"iteration lanes" int 512 (iteration_lanes s))

(* [out[i, j, l] = Σ_r a[i, r] b[j, r] c[l, r]] over 64 [i], [j] and [l] and
   128 [r]: each output axis is one an operand does not read, so each takes
   an upcast. *)
let triple_products =
  let n = 64 and k = 128 in
  let out = Shape.param ~shape:[ Ops.Int (n * n * n) ] 0 Float32 in
  let operand slot = Shape.param ~shape:[ Ops.Int (n * k) ] slot Float32 in
  let a = operand 1 and b = operand 2 and c = operand 3 in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 1 ] in
  let l = Ops.range ~axis_type:Weak (Int n) [ 2 ]
  and r = Ops.range ~axis_type:Weak (Int k) [ 3 ] in
  let open Ops.O in
  let at x row = Ops.index x [ (row * int k) + r ] in
  let column = Ops.index c [ (r * int n) + l ] in
  let sum = Ops.reduce (at a i * at b j * column) Add [ r ] in
  let stored = Ops.index out [ (((i * int n) + j) * int n) + l ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store stored sum) [ i; j; l ] ]

(* On a file of 64 registers of 64 bytes, whose accumulators would hold 256
   of [triple_products]' output lanes, an output upcast leaves 4 lanes for
   the unroll of its 128 summed values: 128 output lanes, unrolled by 4. *)
let room_past_32 =
  test "an output upcast leaves 4 lanes for the unroll of an axis past 32"
    (fun () ->
      let s = optimized triple_products (64, 64) in
      equal ~msg:"output lanes" int 128 (output_lanes s);
      equal ~msg:"iteration lanes" int 512 (iteration_lanes s))

(* The lanes [s]'s float32 sum and its float64 sum each unroll: the product of
   the upcast ranges each closes. *)
let sums_unrolled s =
  let unrolled dt =
    List.fold_left
      (fun n red ->
        if not (Dtype.equal (Ops.dtype red) dt) then n
        else
          List.fold_left
            (fun n r -> if is_upcast r then n * Bigint.to_int (size r) else n)
            n
            (List.tl (Ops.src red)))
      1 (K.reduceops s)
  in
  (unrolled Dtype.Float32, unrolled Dtype.Float64)

(* On AVX2, [two_sums] of 16 rows by 64 columns. Where its second sum runs in a
   loop of its own after the contraction's and sums fewer terms, the
   contraction's last axis unrolls, whole where it fits, by 4 otherwise, and the
   second sum's terms do not: the tile leaves room for 4 of its lanes. Inside
   the contraction's loop, or summing more terms, the last reduce axis, the
   second sum's, unrolls: whole where it is at most 32, by 4 otherwise. *)
let contraction_unrolls =
  cases "on the host a contraction beside a sum" ~id:fst
    [
      ( "of 4 terms in a loop of its own unrolls its 64 terms by 4",
        (Apart, 64, 4, (4, 1)) );
      ("of 4 terms inside its loop leaves its 64 terms", (Nested, 64, 4, (1, 4)));
      ( "of 64 terms in a loop of its own leaves its 4 terms",
        (Apart, 4, 64, (1, 4)) );
    ]
    (fun (_, (second, depth, terms, expected)) ->
      let k = two_sums ~rows:16 ~cols:64 ~depth ~terms second in
      equal (pair int int) expected (sums_unrolled (optimized k (16, 32))))

(* The contraction's last axis unrolls whole where that fits: 8 columns by 4
   rows, float32 sums of 8 and 4 terms, 32 lanes unrolled by 8, hold 4 registers
   each at once. *)
let contraction_whole =
  test "on AVX2 a contraction of 8 terms beside a sum of 4 unrolls whole"
    (fun () ->
      let k =
        two_sums ~second_type:Dtype.Float32 ~rows:16 ~cols:8 ~depth:8 ~terms:4
          Apart
      in
      equal (pair int int) (8, 1) (sums_unrolled (optimized k (16, 32))))

(* A host that knows no registers takes tinygrad's unroll: the last reduce axis,
   the second sum's 4 terms, whole. *)
let unbudgeted_unroll =
  test "on a host that knows no registers a sum of 4 terms unrolls whole"
    (fun () ->
      let s =
        K.v (two_sums ~rows:16 ~cols:64 ~depth:64 ~terms:4 Apart) unbudgeted
      in
      K.convert_weak_to_global s;
      equal (pair int int) (1, 4)
        (sums_unrolled (Heuristic.hand_coded_optimizations s)))

(* On AVX2, 64 rows of a float32 product of 1024 terms by 512 columns plus a
   remainder of [terms] float32 terms in a loop of its own. The contraction's
   unroll leaves a remainder of 32 terms looping, as one of 33, so both sums'
   accumulators are held one after the other: 4 rows by 16 columns. *)
let remainder_tiles =
  cases "on AVX2 a contraction beside a remainder of" ~id:fst
    [ ("32 terms tiles 64 lanes", 32); ("33 terms tiles 64 lanes", 33) ]
    (fun (_, terms) ->
      let k =
        two_sums ~second_type:Dtype.Float32 ~rows:64 ~cols:512 ~depth:1024
          ~terms Apart
      in
      equal int 64 (output_lanes (optimized k (16, 32))))

(* [products_pair] sums [x1 W1ᵀ + x2 W2ᵀ] in one kernel of two reduces, of 64
   and 128 terms, each matrix stored [out; in]. W1's rows are read apart along
   the stored axis on every term of their own sum, and W2's 128 terms, summed in
   a loop of their own, make no block of them. The stored axis is not gathered:
   it takes the upcast by 4 of the general rules, where the gathered layout
   would take a register of lanes, 8 on AVX2 and 16 on a file of 64 bytes. *)
let sibling_sums =
  cases "on the host a matrix read on every term of its own sum is not gathered"
    ~id:file_id
    [ (16, 32); (32, 64) ]
    (fun file ->
      let o = optimized (kernel "products_pair") file in
      equal Kernel_opts.opt
        (Opt.Split { axis = 1; amount = 4; target = Opt.Upcast; top = false })
        (List.hd (K.applied_opts o)))

(* The tensor core's floor *)

(* A renderer of CDNA's cores, whose workgroup is 64 threads. *)
let cdna =
  let cell = function
    | "device" -> "AMD"
    | "arch" -> "gfx942"
    | "has_local" | "has_shared" -> "True"
    | "shared_max" -> "65536"
    | "tensor_cores" -> string_of_int (List.length (Tc.amd "gfx942"))
    | _ -> ""
  in
  lazy (Kernel_opts.renderer_of_row cell)

(* [k] on [ren] with the tensor core the heuristic takes first, if it takes
   one. *)
let received k ren =
  let s = K.v k ren in
  K.convert_weak_to_global s;
  match K.applied_opts (Heuristic.hand_coded_optimizations s) with
  | (Opt.Tc _ as tc) :: _ -> Some (s, tc)
  | _ -> None

let gpu_kernel_names =
  List.sort_uniq String.compare
    (List.filter_map
       (fun c ->
         if c.renderer = "cpu" || c.renderer = "avx2" || not (plain c) then None
         else Some c.kernel)
       recorded_cases)

(* Each GPU kernel on [ren], named with [suffix]. *)
let on_renderer suffix ren =
  List.filter_map
    (fun name ->
      Option.map (fun r -> (name ^ suffix, r)) (received (kernel name) ren))
    gpu_kernel_names

(* The kernels of the default process that take a tensor core, as the
   heuristic receives them, on their renderer and on CDNA's, with the core it
   applies. *)
let core_kernels =
  lazy
    (List.filter_map
       (fun (c, k, o) ->
         match K.applied_opts o with
         | (Opt.Tc _ as tc) :: _ -> Some (c.name, (k, tc))
         | _ -> None)
       (Lazy.force gpu_cases)
    @ on_renderer "_cdna" (Lazy.force cdna))

let product s types =
  Shape.Sint.prod (List.map (List.nth (K.full_shape s)) (K.axes_of s types))

let workgroups s = product s [ Global ]

let threads_of s =
  match product s [ Warp ] with
  | Int n -> n
  | Sym _ -> failf "a core's threads are not known"

let index_of_range r rngs =
  let rec go i = function
    | [] -> failf "the range is not an axis of the kernel"
    | x :: _ when x == r -> i
    | _ :: rest -> go (i + 1) rest
  in
  go 0 rngs

(* The threads of the core [tc] that [s] takes. *)
let core_threads_of s tc =
  let s = K.copy s in
  match K.apply_opt s tc with
  | Ok _ -> threads_of s
  | Error (lazy e) -> failf "the core does not apply: %s" e

(* The reduce axes of [k] of [n] values beside the range of id [own] a core
   takes, that an operand reads at unit stride and [own] at stride [n], [n]
   of its values within one 16-byte load: their ids. *)
let beside_core k own =
  let loads =
    List.filter
      (fun u -> Ops.op u = Op.Index)
      (Ops.toposort ~calls:Skip (K.ast k))
  in
  let rngs = K.rngs k in
  match List.find_opt (fun r -> Ops.axis_id r = own) rngs with
  | None -> []
  | Some core ->
      (* The terms of [a]'s index: [r] alone, or [r] times a constant. *)
      let stride_in a r =
        List.find_map
          (fun t ->
            if t == r then Some 1
            else if Ops.op t = Op.Mul && Ops.nth t 0 == r then
              match Ops.vmax (Ops.nth t 1) with
              | `Int c -> Some (Bigint.to_int c)
              | _ -> None
            else None)
          (Ops.split_uop (Ops.get_idx (Ops.nth a 1)) Op.Add)
      in
      let adjacent a r =
        match Shape.known_size (Ops.Sym (Ops.nth r 0)) with
        | Some n ->
            let n = Bigint.to_int n in
            stride_in a r = Some 1
            && stride_in a core = Some n
            && n * Dtype.itemsize (Ops.dtype a) <= 16
        | None -> false
      in
      List.filter_map
        (fun i ->
          let r = List.nth rngs i in
          if Ops.axis_id r <> own && List.exists (fun a -> adjacent a r) loads
          then Some (Ops.axis_id r)
          else None)
        (K.axes_of ~reduce:true k [ Weak ])

(* The splits the interface states after the core [tc] of [s]: upcasts of
   its M and N axes by the first of 5, 4, 3 and 2 that divides them, each
   applied only while it leaves at least [core_threads / t] workgroups, [t]
   the core's threads, or an unknown count; then a local split of N by the
   largest of 4 and 2 that divides it and leaves 256 workgroups, or an
   unknown count; then an unroll of each reduce axis beside the core's own K
   ({!beside_core}). M's
   upcast, where it applies, takes the amount the heuristic gives it in
   [opts], which keeps a warp within a run of rows. *)
let stated ~core_threads k tc opts =
  let s = K.copy k in
  let rngs =
    match K.apply_opt s tc with
    | Ok r -> Array.of_list r
    | Error (lazy e) -> failf "the core does not apply: %s" e
  in
  let floor = core_threads / threads_of s in
  let leaves floor n =
    Shape.Sint.resolve ~default:true
      Shape.Sint.(workgroups s >= Int n * Int floor)
  in
  let step ?(keep = fun n -> leaves floor n) ?(first = true) i sizes target =
    let divides n =
      Option.is_some (Shape.divides (Ops.nth rngs.(i) 0) (Bigint.of_int n))
    in
    let chosen =
      if first then
        Option.bind (List.find_opt divides sizes) (fun n ->
            if keep n then Some n else None)
      else List.find_opt (fun n -> divides n && keep n) sizes
    in
    match chosen with
    | Some n -> (
        let axis = index_of_range rngs.(i) (K.rngs s) in
        let amount =
          match opts with
          | _ :: Opt.Split { axis = a; amount; target = Opt.Upcast; _ } :: _
            when i = 1 && a = axis ->
              amount
          | _ -> n
        in
        let split = Opt.Split { axis; amount; target; top = false } in
        match K.apply_opt s split with
        | Ok (r :: _) -> rngs.(i) <- r
        | Ok [] | Error _ -> failf "%a does not apply" Opt.pp split)
    | None -> ()
  in
  step 1 [ 5; 4; 3; 2 ] Opt.Upcast;
  step 0 [ 5; 4; 3; 2 ] Opt.Upcast;
  step ~keep:(leaves local_workgroups) ~first:false 0 [ 4; 2 ] Opt.Local;
  List.iter
    (fun id ->
      let rngs = K.rngs s in
      match List.find_opt (fun r -> Ops.axis_id r = id) rngs with
      | Some r -> (
          let axis = index_of_range r rngs in
          let split =
            Opt.Split { axis; amount = 0; target = Opt.Upcast; top = false }
          in
          match K.apply_opt s split with
          | Ok _ -> ()
          | Error (lazy e) -> failf "%a does not apply: %s" Opt.pp split e)
      | None -> ())
    (beside_core k (Ops.axis_id rngs.(2)));
  (* A partial form, a decoded operand's sum beside another reduce axis,
     unrolls the core's K whole where it holds at most 32 values. Renderers
     that state no bytes in flight take one block a trip. *)
  let decoded =
    match operands k with
    | Some (a, b) -> Stage.decoded a || Stage.decoded b
    | None -> false
  in
  let k_values =
    List.find_map
      (fun u ->
        match Ops.arg u with
        | Ops.Wmma { dims = _, _, kd; _ } -> Some kd
        | _ -> None)
      (Ops.toposort ~calls:Skip (K.ast s))
  in
  let upcastable () = K.upcastable_dims ~reduce:true s in
  let k_axis () =
    List.find_opt
      (fun a -> Ops.axis_id (List.nth (K.rngs s) a) = Ops.axis_id rngs.(2))
      (upcastable ())
  in
  (match (k_axis (), k_values) with
  | Some axis, Some kd
    when decoded
         && List.length (upcastable ()) > 1
         && Bigint.to_int (size (List.nth (K.rngs s) axis)) * kd <= 32 -> (
      let split =
        Opt.Split { axis; amount = 0; target = Opt.Upcast; top = false }
      in
      match K.apply_opt s split with
      | Ok _ -> ()
      | Error (lazy e) -> failf "%a does not apply: %s" Opt.pp split e)
  | _ -> ());
  K.applied_opts s

(* A floor of [2^e] to [2^(e+1) - 1] threads, [e] up to 20: every power of
   two as often. *)
let core_threads =
  Gen.(
    let* e = int_range 0 20 in
    int_range (1 lsl e) ((1 lsl (e + 1)) - 1))

(* A kernel, half of the draws one whose count of workgroups is not known,
   which few kernels have. *)
let case_and_floor =
  Gen.bind (Gen.constant ()) (fun () ->
      let known, unknown =
        List.partition
          (fun (_, (s, _)) ->
            match workgroups s with Int _ -> true | Sym _ -> false)
          (Lazy.force core_kernels)
      in
      Gen.pair
        (Gen.one_of
           [
             Gen.of_list (List.map fst known);
             Gen.of_list (List.map fst unknown);
           ])
        core_threads)

(* The floor governs a core whose operands are not staged, as the recorded
   renderers stage none; a staged core takes its own tile.

   Matmul on Metal at a floor of 2^20 threads takes no split, and routed_tiles
   on CUDA unrolls a byte's two codes beside its core: rare draws, kept. *)
let floor_examples =
  [ ("matmul_metal", 1 lsl 20); ("routed_tiles_cuda", 16384) ]

let floored =
  prop
    "the splits after a tensor core are those that leave its floor of \
     workgroups, unstaged"
    ~examples:floor_examples case_and_floor (fun (name, core_threads) ->
      let s, tc = List.assoc name (Lazy.force core_kernels) in
      let o = Heuristic.hand_coded_with ~core_threads s in
      let expected = stated ~core_threads s tc (K.applied_opts o) in
      (* The unrolls beside the core split whole, the floor's splits by a
         size. *)
      let whole = function Opt.Split { amount = 0; _ } -> true | _ -> false in
      let unrolls = List.length (List.filter whole expected) in
      let floor = List.length expected - 1 - unrolls in
      cover "every split applies" (floor = 3);
      cover "no split applies" (floor = 0);
      cover "some splits apply" (floor = 1 || floor = 2);
      cover "a reduce beside the core unrolls" (unrolls > 0);
      cover "a count not known"
        (match workgroups s with Sym _ -> true | Int _ -> false);
      cover "a core of 64 threads" (core_threads_of s tc = 64);
      equal ~msg:name (list Kernel_opts.opt) expected (K.applied_opts o))

(* Metal's renderer floors its cores at 32768 threads, where the others keep
   16384: each GPU kernel of the cases, on that renderer, takes the splits
   its floor states, and one splits otherwise at 16384, so the value takes
   effect. *)
let metal_floor =
  test "Metal's renderer floors its cores at 32768 threads" (fun () ->
      let metal =
        Kernel_opts.unstaged
          (Cstyle.without_compiler
             {
               Helpers.Target.empty with
               device = "METAL";
               renderer = "METAL";
               arch = "Apple7";
             })
      in
      let differs = ref [] in
      List.iter
        (fun (name, (s, tc)) ->
          let opts = K.applied_opts (Heuristic.hand_coded_optimizations s) in
          equal ~msg:name (list Kernel_opts.opt)
            (stated ~core_threads:32768 s tc opts)
            opts;
          let at_16384 = stated ~core_threads:16384 s tc opts in
          if not (List.equal Opt.equal at_16384 opts) then
            differs := name :: !differs)
        (on_renderer "_metal" metal);
      equal (list string) ~msg:"the kernels 16384 threads would split otherwise"
        [ "matmul_1000_metal"; "scores_metal" ]
        (List.rev !differs))

(* The decode bound *)

(* Decoded products of an MXFP4 matrix of 16384 by 16384, by [rows] rows of
   bfloat16, half or float32, the operands widened to float32: the matrix's
   values are read at one index by every row. *)
let decoded_rows =
  List.concat_map
    (fun rows ->
      List.map (fun dtype -> (rows, dtype)) [ "bfloat16"; "half"; "float" ])
    [ 1; 2; 7; 8; 12; 13; 14; 16; 17; 32; 64; 128; 256; 512 ]

let amd arch =
  lazy
    (Kernel_opts.renderer_of_row (function
      | "device" -> "AMD"
      | "arch" -> arch
      | "has_local" | "has_shared" -> "True"
      | "shared_max" -> "65536"
      | "tensor_cores" -> string_of_int (List.length (Tc.amd arch))
      | _ -> ""))

let gpus =
  [
    ("cuda", lazy (renderer "cuda"));
    ("rdna3", lazy (renderer "amd"));
    ("rdna4", amd "gfx1201");
    ("cdna", cdna);
    ("metal", lazy (renderer "metal"));
  ]

let is_code a = Ops.dtype (Ops.nth a 0) = Dtype.Uint8

(* The loads of the codes of [o]'s decoded operand, its largest buffer of
   bytes. *)
let code_loads o =
  let loads =
    List.filter
      (fun u -> Ops.op u = Op.Index && is_code u)
      (Ops.toposort ~calls:Skip (K.ast o))
  in
  let bytes a = Shape.max_numel (Ops.nth a 0) in
  let most = List.fold_left (fun n a -> max n (bytes a)) 0 loads in
  List.filter (fun a -> bytes a = most) loads

(* The threads of [o] that load each code, the product of the launch and lane
   ranges absent from a load's index. *)
let loading o =
  let threads r =
    match Ops.axis_type r with Global | Local | Warp -> true | _ -> false
  in
  List.fold_left
    (fun n a ->
      max n
        (List.fold_left
           (fun t r ->
             if threads r && not (Ops.Nodes.mem r (Ops.ranges a)) then
               t * Bigint.to_int (size r)
             else t)
           1 (K.rngs o)))
    0 (code_loads o)

(* The lanes of [o]'s tensor core that hold each value of its decoded operand:
   a lane bit of the other operand's dimension broadcasts (Tc.fragment). *)
let fragment_copies o =
  let wmma =
    List.find_opt
      (fun u -> Ops.op u = Op.Wmma)
      (Ops.toposort ~calls:Skip (K.ast o))
  in
  match wmma with
  | None -> 1
  | Some u ->
      let info =
        match Ops.arg u with Ops.Wmma w -> w | _ -> failf "a core of no shape"
      in
      let tc =
        List.find
          (fun tc ->
            Tc.dims tc = info.dims && Dtype.equal tc.Tc.dtype_in info.dtype_in)
          (K.ren o).tensor_cores
      in
      let reads x =
        List.exists
          (fun a ->
            Ops.Nodes.mem a (Ops.backward_slice_with_self ~calls:Skip x))
          (code_loads o)
      in
      let broadcast (frag : Tc.fragment) other =
        List.fold_left
          (fun n b -> if other b then 2 * n else n)
          1 frag.lanes
      in
      if reads (Ops.nth u 0) then
        broadcast tc.frag_a (function Tc.N _ -> true | _ -> false)
      else broadcast tc.frag_b (function Tc.M _ -> true | _ -> false)

let decode_bound =
  let rows =
    List.concat_map (fun d -> List.map (fun g -> (d, g)) gpus) decoded_rows
  in
  prop
    "a GPU kernel decodes a value R rows read at one index at most \
     ceil(R / 16) times its core's copies"
    ~count:0 ~examples:rows (Gen.of_list rows)
    (fun ((rows, dtype), (gpu, ren)) ->
      let s =
        K.v
          (kernel (Printf.sprintf "decoded_rows_%d_%s" rows dtype))
          (Lazy.force ren)
      in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      let cored =
        List.exists (function Opt.Tc _ -> true | _ -> false) (K.applied_opts o)
      in
      let copies = fragment_copies o in
      cover "a tensor core" cored;
      cover "streamed" (streams o);
      cover "streamed past 32 rows" (streams o && rows > 32);
      cover "rows padded"
        (List.exists (function Opt.Padto _ -> true | _ -> false)
           (K.applied_opts o));
      cover "a core's fragment held twice" (copies = 2);
      cover "a core past 16 rows" (cored && rows > 16 && rows <= 32);
      at_most int
        ~msg:
          (Format.asprintf "%d %s on %s: %a" rows dtype gpu
             (Format.pp_print_list Opt.pp) (K.applied_opts o))
        ~than:((rows + 15) / 16 * copies)
        (loading o * copies))

(* On the host, the rows of a decoded product share one decode of each value:
   as many as divide [R] up to the rows of a tile (Heuristic.tile_rows), whose
   accumulators take a register a row, since the rows' stores lie apart.
   Rows the tile's upcasts leave, more than half the rows the budget holds
   there and not a multiple of them, are padded to a multiple, which decodes
   each value fewer times than that rule: 13 rows pad to 16 on AVX2. *)
let rec largest_dividing n at_most =
  if n mod at_most = 0 then at_most else largest_dividing n (at_most - 1)

let tile_rows file = Option.get (Heuristic.tile_rows (host file))

let host_decodes rows file = rows / largest_dividing rows (tile_rows file)

(* The pad of the rows, axis 0, that [o]'s optimisations took, if any. *)
let rows_pad o =
  List.find_map
    (function Opt.Padto { axis = 0; amount } -> Some amount | _ -> None)
    (K.applied_opts o)

(* A tile's rows: half the registers, at most 16; 4 on a host that knows no
   registers; none off the host. *)
let tile_rows_cases =
  cases "tile_rows names the rows of a host tile" ~id:fst
    (List.map
       (fun file ->
         ( "file of " ^ file_id file,
           (Heuristic.tile_rows (host file), Some (min 16 (fst file / 2))) ))
       files
    @ [
        ( "a host that knows no registers",
          (Heuristic.tile_rows unbudgeted, Some 4) );
        ("SSE", (Heuristic.tile_rows (renderer "cpu"), Some 8));
        ("AVX2", (Heuristic.tile_rows (renderer "avx2"), Some 8));
        ("CUDA", (Heuristic.tile_rows (renderer "cuda"), None));
        ("Metal", (Heuristic.tile_rows (renderer "metal"), None));
      ])
    (fun (_, (actual, want)) -> equal (option int) want actual)

(* A tile's outputs: the lanes of half the registers, a lane of a type
   narrower than 4 bytes taking 4; none on a host that knows no registers, or
   off the host. *)
let tile_outputs_cases =
  let lanes (count, bytes) dt =
    count / 2 * (bytes / max 4 (Dtype.itemsize dt))
  in
  let outputs ren = Heuristic.tile_outputs ren Dtype.Float32 in
  cases "tile_outputs names the outputs of a host tile" ~id:fst
    (List.concat_map
       (fun file ->
         List.map
           (fun dt ->
             ( Format.asprintf "%a on a file of %s" Dtype.pp dt (file_id file),
               (Heuristic.tile_outputs (host file) dt, Some (lanes file dt)) ))
           [ Dtype.Float32; Dtype.Float64; Dtype.Bfloat16 ])
       files
    @ [
        ("a host that knows no registers", (outputs unbudgeted, None));
        ("SSE", (outputs (renderer "cpu"), Some 32));
        ("AVX2", (outputs (renderer "avx2"), Some 64));
        ("CUDA", (outputs (renderer "cuda"), None));
        ("Metal", (outputs (renderer "metal"), None));
      ])
    (fun (_, (actual, want)) -> equal (option int) want actual)

(* A host kernel's outputs fit a tile of each of its reduces' types, since
   its accumulators take at most half the registers. *)
let tile_outputs_bound =
  cases "a host kernel's outputs fit a tile of each of its reduces"
    ~id:(fun (name, _, file) -> name ^ " " ^ file_id file)
    budget_rows
    (fun (name, k, file) ->
      let s = optimized (Lazy.force k) file in
      List.iter
        (fun r ->
          match Heuristic.tile_outputs (host file) (Ops.dtype r) with
          | Some most -> at_most ~msg:name int ~than:most (output_lanes s)
          | None -> fail "a host file bounds no tile")
        (K.reduceops s))

(* A copy stores a value at its type and its reader loads it there: an entry
   a byte of both. On AVX2 a float32 copy so pays past a reuse of 512. *)
let copy_entries_cases =
  group "copy_entries"
    [
      cases "counts an entry a byte a copy stores and loads" ~id:fst
        [
          ("float32", (Dtype.Float32, 8));
          ("float64", (Dtype.Float64, 16));
          ("bfloat16", (Dtype.Bfloat16, 4));
        ]
        (fun (_, (dt, want)) -> equal int want (Heuristic.copy_entries dt));
      test "on AVX2 a float32 copy pays past a reuse of 512" (fun () ->
          equal (option int) (Some 512)
            (Option.map
               (fun outputs -> Heuristic.copy_entries Dtype.Float32 * outputs)
               (Heuristic.tile_outputs (renderer "avx2") Dtype.Float32)));
    ]

(* The times [o] decodes each code on the host: the product of its output
   loops absent from a load's index. *)
let host_loading o =
  List.fold_left
    (fun n a ->
      max n
        (List.fold_left
           (fun t r ->
             if Ops.Nodes.mem r (Ops.ranges a) then t
             else t * Bigint.to_int (size r))
           1
           (ranges_at o ~reduce:false [ Global; Weak; Loop ])))
    0 (code_loads o)

let host_decoded file (rows, dtype) =
  optimized (kernel (Printf.sprintf "decoded_rows_%d_%s" rows dtype)) file

let host_decode_cases =
  let rows =
    List.concat_map
      (fun file -> List.map (fun r -> (r, file)) decoded_rows)
      files
  in
  cases "on the host the rows of a decoded product share its decodes"
    ~id:(fun ((rows, dtype), file) ->
      Printf.sprintf "%d %s on %s" rows dtype (file_id file))
    rows
    (fun (r, file) ->
      let o = host_decoded file r in
      let msg =
        Format.asprintf "%a" (Format.pp_print_list Opt.pp) (K.applied_opts o)
      in
      let shared = host_decodes (fst r) file in
      match rows_pad o with
      | None -> equal ~msg int shared (host_loading o)
      | Some m ->
          at_most ~msg int ~than:(tile_rows file) m;
          at_most ~msg int ~than:(shared - 1) (host_loading o))

(* On AVX2's 16 registers of 32 bytes, 13 rows of a decoded product, of no
   divisor but 1 up to a tile's 8, pad to 16 and take 2 tiles of 8, decoding
   each value twice where they decoded it 13 times; 12 rows share their
   decodes over tiles of 6, their largest divisor up to 8, before any pad. *)
let host_rows_padded =
  cases "on AVX2 decoded rows that no tile of rows divides pad to tiles of 8"
    ~id:fst
    [ ("13 rows", (13, Some 8, 2)); ("12 rows", (12, None, 2)) ]
    (fun (_, (rows, pad, decodes)) ->
      let o = host_decoded (16, 32) (rows, "float") in
      equal (option int) pad (rows_pad o);
      equal int decodes (host_loading o))

(* A host that knows no registers shares a decode over at most 4 rows. *)
let unbudgeted_decodes =
  cases "on a host that knows no registers the rows share at most 4 decodes"
    ~id:(fun (rows, dtype) -> Printf.sprintf "%d %s" rows dtype)
    decoded_rows
    (fun (rows, dtype) ->
      let s =
        K.v
          (kernel (Printf.sprintf "decoded_rows_%d_%s" rows dtype))
          unbudgeted
      in
      K.convert_weak_to_global s;
      equal int
        (rows / largest_dividing rows 4)
        (host_loading (Heuristic.hand_coded_optimizations s)))

(* Blocks of [d] rows that read their expert's matrix as [r / d]: the rows
   axis, the kernel's first, takes the largest amount up to a tile's rows that
   divides [d], so a block of at most a tile's rows takes them all. *)
let routed_rows =
  let rows =
    List.concat_map
      (fun d -> List.map (fun file -> (d, file)) files)
      [ 4; 8; 16; 32; 64; 128 ]
  in
  cases "on the host blocks of rows that read one matrix share its decodes"
    ~id:(fun (d, file) -> Printf.sprintf "blocks of %d on %s" d (file_id file))
    rows
    (fun (d, file) ->
      let o = optimized (kernel (Printf.sprintf "routed_run_%d" d)) file in
      let a = largest_dividing d (tile_rows file) in
      equal
        (option Kernel_opts.opt)
        (Some
           (Opt.Split { axis = 0; amount = a; target = Opt.Upcast; top = false }))
        (List.nth_opt (K.applied_opts o) 0))

(* A file of no fewer registers, each no narrower, decodes a value no more
   times. Except 17 rows of a narrow float on 32 registers of 64 bytes: rows
   that no tile's rows divide leave the stored axis its 64 bytes first, 16
   columns, and the budget's 64 conversions then 4 rows, 17 padded to 20 in 5
   passes, where narrower registers pad them to tiles of 8 or 16. *)
let host_decodes_monotone =
  let wider (c0, b0) (c1, b1) = c0 <= c1 && b0 <= b1 && (c0, b0) <> (c1, b1) in
  let pairs =
    List.concat_map
      (fun f ->
        List.filter_map
          (fun g -> if wider f g then Some (f, g) else None)
          files)
      files
  in
  let rows =
    List.concat_map (fun r -> List.map (fun p -> (r, p)) pairs) decoded_rows
    |> List.filter (fun ((rows, dtype), (_, large)) ->
           not (rows = 17 && dtype <> "float" && large = (32, 64)))
  in
  prop "on the host a larger register file decodes a value no more times"
    ~count:0 ~examples:rows (Gen.of_list rows)
    (fun (r, (small, large)) ->
      let fewer = host_loading (host_decoded large r)
      and more = host_loading (host_decoded small r) in
      cover "fewer decodes" (fewer < more);
      cover "as many" (fewer = more);
      at_most int ~than:more fewer)

(* Small decoded products, which the suite evaluates: past 16 rows the rows of a
   decoded operand take a tensor core of its types on each GPU renderer, padded
   to its tile, and 64 float32 rows stream where no core takes them. The
   interpreter cannot evaluate a core's instruction, so a kernel on a core is
   evaluated with the core laid out without it ([use_tc] [2]), pads and all, and
   without the splits that follow: they name the axes the instruction leaves. *)
let decoded_writes =
  let core = function Opt.Tc _ -> true | _ -> false in
  let rec shaped = function
    | [] -> []
    | Opt.Tc tc :: _ -> [ Opt.Tc { tc with use_tc = 2 } ]
    | o :: rest -> o :: shaped rest
  in
  let keeps name (_, ren) =
    let ren = Lazy.force ren in
    let k = kernel name in
    let s = K.v k ren in
    K.convert_weak_to_global s;
    let opts = K.applied_opts (Heuristic.hand_coded_optimizations s) in
    if name <> "decoded_small_64_float" then
      satisfies ~claim:"rows on a core" (list Kernel_opts.opt)
        (List.exists core) opts;
    let o =
      match Ops.arg k with
      | Kernel info ->
          let opts_to_apply = Some (shaped opts) in
          Postrange.apply_opts ~hand_coded:Heuristic.hand_coded_optimizations
            (Ops.replace k ~arg:(Kernel { info with opts_to_apply }))
            ren
      | _ -> fail "a recorded kernel holds its facts"
    in
    equal (list Kernel_opts.write) (writes (kernel name)) (writes o)
  in
  group "a decoded product's optimisations keep its writes"
    (List.map
       (fun name ->
         group name
           (List.map (fun g -> test (fst g) (fun () -> keeps name g)) gpus))
       [
         "decoded_small_17_bfloat16";
         "decoded_small_19_half";
         "decoded_small_64_float";
       ])

(* Grouping *)

(* The loads of [k]: its accesses that no store writes through. *)
let loads k =
  let stored =
    List.filter_map
      (fun u -> if Ops.op u = Op.Store then Some (Ops.nth u 0) else None)
      (Ops.toposort ~calls:Skip (K.ast k))
  in
  List.filter (fun b -> not (List.memq b stored)) (K.bufs k)

let unit_in k r =
  List.exists
    (fun b -> stride r (Ops.get_idx (Ops.nth b 1)) = Some Bigint.one)
    (loads k)

let divides_16 r = Bigint.(equal (rem (size r) (of_int 16)) zero)
let long_ r = Bigint.(gt (size r) (of_int 32))

(* The fastest thread of a workgroup: of its thread ranges, a warp's, then the
   first made. *)
let fastest o =
  let key r =
    match Ops.arg r with
    | Range { axis_type = Warp; axis_id } -> Some (0, axis_id)
    | Range { axis_type = Local; axis_id } -> Some (1, axis_id)
    | _ -> None
  in
  List.filter_map (fun r -> Option.map (fun k -> (k, r)) (key r)) (K.rngs o)
  |> List.sort (fun (a, _) (b, _) -> Stdlib.compare a b)
  |> function
  | (_, r) :: _ -> Some r
  | [] -> None

(* The GPU cases whose kernel groups a reduce and a load reads at unit stride
   one of the first three reduce axes that 16 divides or that is longer than
   32, which the group pads, or an output axis that 16 divides. None of
   the recorded cases has an output axis whose split leaves no group, where the
   group's threads read as the kernel allows. *)
let grouped_cases =
  lazy
    (List.filter
       (fun (_, k, o) ->
         let reduce =
           List.filteri (fun i _ -> i < 3) (ranges_at k ~reduce:true [ Weak ])
         in
         let outputs = ranges_at k ~reduce:false [ Global; Weak ] in
         K.group_for_reduces o > 0
         && (List.exists (fun r -> divides_16 r && unit_in k r) outputs
            || List.exists
                 (fun r -> (divides_16 r || long_ r) && unit_in k r)
                 reduce))
       (Lazy.force gpu_cases))

(* A group's width

   A group's thread adds its share of a reduce's [n] values, then the [t]
   partials of its group: [n / t + t] steps, each one instruction of one SIMD
   group while [t] is at most its threads, so doubling [t] pays where
   [n > 2 t^2]. *)

(* [out[0] = sum x_r[j]] for each length [n_r] of [lengths], over ranges of
   their own, float32. *)
let sums lengths =
  let one i n =
    let j = Ops.range ~axis_type:Weak (Int n) [ i ] in
    let x = Shape.param ~shape:[ Int n ] (List.length lengths + i) Float32
    and out = Shape.param ~shape:[ Int 1 ] i Float32 in
    Ops.store
      (Ops.index out [ Ops.int 0 ])
      (Ops.reduce (Ops.load (Ops.index x [ j ]) []) Op.Add [ j ])
  in
  Ops.sink ~kernel:(Ops.kernel_info ()) (List.mapi one lengths)

(* The threads of the group of [k]'s optimised kernel. *)
let group_threads k =
  let o = Heuristic.hand_coded_optimizations k in
  List.fold_left
    (fun n r -> n * Bigint.to_int (size r))
    1
    (ranges_at o ~reduce:true [ Local ])

(* Each case: the reduces' lengths and the group's threads on each target,
   whose SIMD group is 32 threads but on gfx942's 64. *)
let width_cases =
  let on simd32 simd64 =
    [
      ("CUDA:CUDA:sm_89", simd32); ("METAL:METAL:Apple9", simd32);
      ("AMD:HIP:gfx1201", simd32); ("AMD:HIP:gfx942", simd64);
    ]
  in
  [
    ([ 512 ], on 16 16);
    ([ 544 ], on 32 32);
    ([ 528 ], on 32 32);
    ([ 2048 ], on 32 32);
    ([ 2112 ], on 32 64);
    ([ 16384 ], on 32 64);
    ([ 128; 896 ], on 16 16);
    ([ 512; 576 ], on 32 32);
  ]

let widths =
  let pp_case ppf (lengths, t, _) =
    Format.fprintf ppf "sums of %s on %s"
      (String.concat " and " (List.map string_of_int lengths))
      t
  in
  cases
    "a lone group takes the widest power of two threads from 16 up to its SIMD \
     group whose square is less than twice its reduces' mean length"
    ~id:(Format.asprintf "%a" pp_case)
    (List.concat_map
       (fun (lengths, on) ->
         List.map (fun (t, threads) -> (lengths, t, threads)) on)
       width_cases)
    (fun (lengths, t, threads) ->
      let ren = Cstyle.without_compiler (Kernel_calls.target_of_string t) in
      let k = K.v (sums lengths) ren in
      K.convert_weak_to_global k;
      equal int threads (group_threads k))

(* The extent of the lanes along which a load reads at unit stride, the run
   each thread loads at once, or 1. *)
let run_of o b =
  let i = Ops.get_idx (Ops.nth b 1) in
  List.fold_left
    (fun n r -> if stride r i = Some Bigint.one then size r else n)
    Bigint.one
    (ranges_at o ~reduce:true [ Upcast ] @ ranges_at o ~reduce:false [ Upcast ])

let fastest_threads_coalesce =
  each
    "a group's fastest threads read consecutive runs where a load reads a \
     reduce or output axis at unit stride"
    ~id:(fun (c, _, _) -> c.name)
    grouped_cases
    (fun (_, _, o) ->
      match fastest o with
      | None -> fail "the kernel has no threads"
      | Some r ->
          let adjacent b =
            stride r (Ops.get_idx (Ops.nth b 1)) = Some (run_of o b)
          in
          satisfies
            ~claim:"a load reading runs adjacent along the fastest thread"
            optimised
            (fun o -> List.exists adjacent (loads o))
            o)

(* [out[c] = sum_r x[r, c]] over [rows] rows of [cols] columns of [dt], summed
   in float32: a gradient's sum over its tokens. *)
let column_sum dt rows cols =
  let open Ops.O in
  let out = Shape.param ~shape:[ Ops.Int cols ] 0 Dtype.Float32
  and x = Shape.param ~shape:[ Ops.Int Stdlib.(rows * cols) ] 1 dt in
  let c = Ops.range ~axis_type:Weak (Ops.Int cols) [ 1 ]
  and r = Ops.range ~axis_type:Weak (Ops.Int rows) [ 0 ] in
  let sum =
    Ops.reduce (Ops.cast (Ops.index x [ (r * int cols) + c ]) Float32) Add [ r ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ c ]) sum) [ c ] ]

(* Each case: the target, the columns' type, rows and columns, and the threads
   across the columns, the workgroup's fastest, or [None] where the fastest
   run along the rows: 440 pads to 448, 110 to 112 and 1571 to 1584; 34 and 12
   would pad past the bound. *)
let across_cases =
  [
    ("CUDA:CUDA:sm_89", Dtype.Bfloat16, 23040, 440, Some 16);
    ("AMD:HIP:gfx942", Dtype.Bfloat16, 23040, 440, Some 16);
    ("CUDA:CUDA:sm_89", Dtype.Float32, 4096, 110, Some 16);
    ("METAL:METAL:Apple9", Dtype.Float32, 4096, 110, Some 16);
    ("CUDA:CUDA:sm_89", Dtype.Float32, 4096, 1571, Some 16);
    ("CUDA:CUDA:sm_89", Dtype.Float32, 4096, 2048, Some 16);
    ("CUDA:CUDA:sm_89", Dtype.Bfloat16, 4096, 34, None);
    ("CUDA:CUDA:sm_89", Dtype.Float32, 32000, 12, None);
  ]

let across_threads =
  cases
    "a group's fastest threads take 16 across an output axis a load reads at \
     unit stride, padded within the bound on a pad where 16 does not divide it"
    ~id:(fun (t, dt, rows, cols, _) ->
      Format.asprintf "%a %d by %d on %s" Dtype.pp dt rows cols t)
    across_cases
    (fun (t, dt, rows, cols, threads) ->
      let ren = Cstyle.without_compiler (Kernel_calls.target_of_string t) in
      let k = K.v (column_sum dt rows cols) ren in
      K.convert_weak_to_global k;
      let o = Heuristic.hand_coded_optimizations k in
      shows "grouped" (fun o -> K.group_for_reduces o > 0) o;
      let r = Option.get (fastest o) in
      let along b = stride r (Ops.get_idx (Ops.nth b 1)) = Some Bigint.one in
      equal (option int) threads
        (if List.exists along (loads o) then Some (Bigint.to_int (size r))
         else None))

(* [out[b, h, w, c] = x[b, h, w, c] s[b, c] + y[b, h, w, c]] over [batch]
   images of [side] by [side] pixels of [channels] channels of [dt]: a
   codec's scale of each image's channels, whose pixel axes no access of [s]
   indexes. *)
let channel_scale dt batch side channels =
  let open Ops.O in
  let n = Stdlib.(batch * side * side * channels) in
  let param slot size = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let out = param 0 n and x = param 1 n and y = param 3 n
  and s = param 2 Stdlib.(batch * channels) in
  let b = Ops.range ~axis_type:Weak (Ops.Int batch) [ 0 ]
  and h = Ops.range ~axis_type:Weak (Ops.Int side) [ 1 ]
  and w = Ops.range ~axis_type:Weak (Ops.Int side) [ 2 ]
  and c = Ops.range ~axis_type:Weak (Ops.Int channels) [ 3 ] in
  let at = (((((b * int side) + h) * int side) + w) * int channels) + c in
  let v =
    (Ops.index x [ at ] * Ops.index s [ (b * int channels) + c ])
    + Ops.index y [ at ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ at ]) v) [ b; h; w; c ] ]

(* The stores of [k]'s optimised kernel. *)
let stores k =
  List.filter_map
    (fun u -> if Ops.op u = Op.Store then Some (Ops.nth u 0) else None)
    (Ops.toposort ~calls:Skip (K.ast k))

let innermost_first =
  cases
    "a map's innermost threads store 16 bytes together, its channels padded \
     where 16 threads do not divide them"
    ~id:(fun (t, dt, b, p, c) ->
      Format.asprintf "%a %d by %d by %d by %d on %s" Dtype.pp dt b p p c t)
    [
      ("CUDA:CUDA:sm_89", Dtype.Float32, 4, 96, 128);
      ("CUDA:CUDA:sm_89", Dtype.Float32, 4, 48, 256);
      ("AMD:HIP:gfx942", Dtype.Float32, 4, 96, 128);
      ("METAL:METAL:Apple9", Dtype.Bfloat16, 4, 48, 100);
      ("CUDA:CUDA:sm_89", Dtype.Bfloat16, 4, 48, 110);
    ]
    (fun (t, dt, b, p, c) ->
      let ren = Cstyle.without_compiler (Kernel_calls.target_of_string t) in
      let k = K.v (channel_scale dt b p c) ren in
      K.convert_weak_to_global k;
      let o = Heuristic.hand_coded_optimizations k in
      let r = Option.get (fastest o) in
      List.iter
        (fun a ->
          let run = run_of o a in
          equal ~msg:"the next thread stores the next run" (option bigint)
            (Some run) (stride r (Ops.get_idx (Ops.nth a 1)));
          at_least ~msg:"the bytes of the threads' runs" bigint
            ~than:(Bigint.of_int 16)
            Bigint.(mul (mul (size r) run) (of_int (Dtype.itemsize dt))))
        (stores o))

(* [out[r, c] = x[r, c] s[r] g[c]] over [rows] by [cols] of [dt]: a norm's
   scaled output, each row scaled by its own factor and each column by its
   weight. *)
let row_scale dt rows cols =
  let open Ops.O in
  let param slot size = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let out = param 0 Stdlib.(rows * cols) and x = param 1 Stdlib.(rows * cols)
  and s = param 2 rows and g = param 3 cols in
  let r = Ops.range ~axis_type:Weak (Ops.Int rows) [ 0 ]
  and c = Ops.range ~axis_type:Weak (Ops.Int cols) [ 1 ] in
  let at = (r * int cols) + c in
  let v = Ops.index x [ at ] * Ops.index s [ r ] * Ops.index g [ c ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ at ]) v) [ r; c ] ]

(* A map on a renderer with local indices upcasts by 4 an axis that both 3 and 4
   divide and that its store reads at unit stride, in a type the renderer has
   natively: gpt-oss-20b's norm of 512 tokens by 2880 takes 4 along each axis,
   its columns stored in place and its 512 rows, which 3 does not divide, and a
   map of 32 by 4608 4 along its columns. On sm_75, which emulates bfloat16, the
   norm's columns keep 3, and so do sm_89's in float64, whose accesses a GPU
   does not merge; 1500 frames by 1280, stored at a stride of 1280, keep 3
   beside the columns' 4. *)
let maps_four_first =
  cases "a GPU map upcasts by 4 an axis it stores as a vector"
    ~id:(fun (t, dt, rows, cols, _) ->
      Format.asprintf "%a %d by %d on %s" Dtype.pp dt rows cols t)
    [
      ("CUDA:CUDA:sm_89", Dtype.Bfloat16, 512, 2880, [ 4; 4 ]);
      ("CUDA:CUDA:sm_75", Dtype.Float32, 512, 2880, [ 4; 4 ]);
      ("AMD:HIP:gfx942", Dtype.Bfloat16, 512, 2880, [ 4; 4 ]);
      ("METAL:METAL:Apple9", Dtype.Float32, 32, 4608, [ 4 ]);
      ("CUDA:CUDA:sm_75", Dtype.Bfloat16, 512, 2880, [ 3; 4 ]);
      ("CUDA:CUDA:sm_89", Dtype.Float32, 1500, 1280, [ 4; 3 ]);
      ("CUDA:CUDA:sm_89", Dtype.Float64, 512, 2880, [ 3; 4 ]);
    ]
    (fun (t, dt, rows, cols, expected) ->
      let ren = Cstyle.without_compiler (Kernel_calls.target_of_string t) in
      let k = K.v (row_scale dt rows cols) ren in
      K.convert_weak_to_global k;
      let o = Heuristic.hand_coded_optimizations k in
      let upcasts =
        List.filter_map
          (function
            | Opt.Split { amount; target = Opt.Upcast; _ } -> Some amount
            | _ -> None)
          (K.applied_opts o)
      in
      equal (list int) expected upcasts)

(* [out[i] = f x[i]] over [size] values of [dt], [i] of role [axis]. *)
let map ?(axis = Ops.Axis_type.Weak) dt size f =
  let param slot = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let out = param 0 and xs = param 1 in
  let i = Ops.range ~axis_type:axis (Ops.Int size) [ 0 ] in
  let v = f (Ops.index xs [ i ]) in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) v) [ i ] ]

(* The sum [((t_n + t_(n-1)) + ...) + t_1] of [x], where [t_1 = x x] and each
   product [t_j] is [t_(j-1) x]: its first sum reads [t_n], the last product, so
   in any order [x] and the [n] products hold registers at once at [t_n]. *)
let wide n x =
  let open Ops.O in
  let rec products t j =
    if Stdlib.( > ) j n then [] else t :: products (t * x) (Stdlib.succ j)
  in
  match List.rev (products (x * x) 1) with
  | [] -> x
  | last :: rest -> List.fold_left ( + ) last rest

(* The registers a kernel's values hold at once, counted by hand. In the map of
   [x (x + 1)], [x], [x + 1] and their product hold them at the product; in
   [wide n], [x] and the [n] products at [t_n], two registers each in float64
   and four lanes each on an upcast of 4. In [where (x < 1) x (x x)] of float64,
   [x], the boolean, [x x] and the selection hold 2 + 1 + 2 + 2 at the
   selection. Reading [x[2 i]], the weak range [i] and [2 i] hold one each at
   the product, and the loaded value, which only the store reads, none. *)
let live_registers =
  group "live_registers"
    [
      cases "is the most registers values hold at once"
        ~id:(fun (name, _, _) -> name)
        [
          ( "x (x + 1) of float32",
            (fun () ->
              map Dtype.Float32 64 (fun x -> Ops.O.(x * (x + float 1.)))),
            3 );
          ("wide 4 of float32", (fun () -> map Dtype.Float32 64 (wide 4)), 5);
          ("wide 4 of float64", (fun () -> map Dtype.Float64 64 (wide 4)), 10);
          ( "wide 4 of float32 upcast by 4",
            (fun () -> map ~axis:Upcast Dtype.Float32 4 (wide 4)),
            20 );
          ( "a selection of float64",
            (fun () ->
              map Dtype.Float64 64 (fun x ->
                  Ops.O.(Ops.where (x < float 1.) x (x * x)))),
            7 );
          ( "a strided load",
            (fun () ->
              let param slot size =
                Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32
              in
              let out = param 0 64 and xs = param 1 128 in
              let i = Ops.range ~axis_type:Weak (Ops.Int 64) [ 0 ] in
              let v = Ops.index xs [ Ops.O.(i * int 2) ] in
              Ops.sink ~kernel:(Ops.kernel_info ())
                [ Ops.end_ (Ops.store (Ops.index out [ i ]) v) [ i ] ]),
            2 );
        ]
        (fun (_, sink, expected) ->
          equal int expected (Heuristic.live_registers (sink ())));
      test "refuses an upcast range of a variable bound" (fun () ->
          let n = Ops.variable "n" (`Int Bigint.one) (`Int (Bigint.of_int 8)) in
          let i = Ops.range ~axis_type:Upcast (Ops.Sym n) [ 0 ] in
          let param slot =
            Shape.param ~shape:[ Ops.Int 8 ] slot Dtype.Float32
          in
          let out = param 0 and xs = param 1 in
          let v = Ops.O.(Ops.index xs [ i ] * Ops.index xs [ i ]) in
          let sink =
            Ops.sink ~kernel:(Ops.kernel_info ())
              [ Ops.end_ (Ops.store (Ops.index out [ i ]) v) [ i ] ]
          in
          raises
            (Invalid_argument
               "Heuristic.live_registers: an upcast range's bound") (fun () ->
              Heuristic.live_registers sink));
    ]

let v3 = "CPU:CLANG:x86_64,x86-64-v3"
let arm64 = "CPU:CLANG:arm64,generic"

(* The upcasts of [k] once optimised on [t]: each split's axis and amount, [0]
   for an axis taken whole. *)
let upcasts_on ?(pinned = false) t k =
  let k = if pinned then Simplify.pin_effects k else k in
  let target = Kernel_calls.target_of_string t in
  let ren =
    match target.renderer with
    | "AMD" -> Amd.renderer target
    | "X86" -> X86.renderer target
    | "ARM64" -> Arm64.renderer target
    | "RISCV64" -> Riscv64.renderer target
    | _ -> Cstyle.without_compiler target
  in
  let k = K.v k ren in
  K.convert_weak_to_global k;
  List.filter_map
    (function
      | Opt.Split { axis; amount; target = Opt.Upcast; _ } -> Some (axis, amount)
      | _ -> None)
    (K.applied_opts (Heuristic.hand_coded_optimizations k))

(* [rows] sums of [terms] float32 values, each through [wide n] if [n] is not
   0. *)
let long_sums ?(n = 0) rows terms =
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int terms) [ 1 ] in
  let param slot size =
    Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32
  in
  let at = Ops.O.((i * int terms) + j) in
  let x = Ops.index (param 1 (rows * terms)) [ at ] in
  let sum = Ops.reduce (if n = 0 then x else wide n x) Op.Add [ j ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index (param 0 rows) [ i ]) sum) [ i ] ]

(* 32 threads share a sum of 16384 values: each has 512 trips. In [wide 40] a
   lane holds 41 registers, so that 32 lanes pass the 253 that a thread has on
   sm_89, which Metal does not state. *)
let shares_unrolled =
  cases
    "a group's thread unrolls a long share by 32, or not at all past its \
     registers"
    ~id:(fun (t, n, _) -> Printf.sprintf "%d products a value on %s" n t)
    [
      ("CUDA:CUDA:sm_89", 0, [ 32 ]);
      ("METAL:METAL:Apple9", 0, [ 32 ]);
      ("CUDA:CUDA:sm_89", 40, []);
      ("METAL:METAL:Apple9", 40, [ 32 ]);
    ]
    (fun (t, n, lanes) ->
      equal (list int) lanes
        (List.map snd (upcasts_on t (long_sums ~n 1 16384))))

(* The terms that each thread reduces, one of the 32 that share a sum or alone
   on one of 3001, and their lanes: 313 and 251 are primes, 94 is twice one, and
   39 has a divisor of 13. 47 terms are two trips, of 24 lanes as of 32. *)
let long_padded =
  cases
    "a thread pads a long reduce whose divisors leave under 8 lanes to the \
     fewest lanes of as few trips as 32"
    ~id:(fun (grouped, terms, _) ->
      Printf.sprintf "%d terms %s" terms
        (if grouped then "in a group" else "alone"))
    [
      (true, 313, 32);
      (true, 94, 32);
      (true, 39, 13);
      (true, 47, 24);
      (true, 37, 19);
      (false, 251, 32);
      (false, 47, 24);
    ]
    (fun (grouped, terms, lanes) ->
      let k =
        if grouped then long_sums 1 (32 * terms) else long_sums 3001 terms
      in
      equal (list int) [ lanes ] (List.map snd (upcasts_on "CUDA:CUDA:sm_89" k)))

(* [flagged ~apart small] is, of each of 1024 rows, a float32 sum of 4000 values
   of which one counts where a flag of [small] of its own is set, or, [apart],
   where a flag of [small] of its row is. The flags' range is numbered before
   the sum's, as rune numbers it, so the sum's takes its lanes first. *)
let flagged ~apart small =
  let range size axis = Ops.range ~axis_type:Weak (Ops.Int size) [ axis ] in
  let i = range 1024 0 and k = range small 1 and j = range 4000 2 in
  let param slot size dt = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let values = 1024 * 4000 in
  let row = Ops.O.((i * int 4000) + j) in
  let place = if apart then i else row in
  let flags = param 2 (values * small) Dtype.Float32 in
  let flag = Ops.index flags [ Ops.O.((place * int small) + k) ] in
  let set = Ops.ne flag (Ops.O.int 0) in
  let any = Ops.reduce set Op.Max [ k ] in
  let x = Ops.index (param 1 values Dtype.Float32) [ row ] in
  let sum = Ops.reduce (Ops.where any x (Ops.O.int 0)) Op.Add [ j ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [
      Ops.end_
        (Ops.store (Ops.index (param 0 1024 Dtype.Float32) [ i ]) sum)
        [ i ];
    ]

(* Whether the few terms are written out, beside the long sum's lanes. *)
let few_inside =
  cases "a reduce of a few terms inside a long one's loop"
    ~id:(fun (name, _, _, _) -> name)
    [
      ("of 3 is written out on a host", v3, flagged ~apart:false 3, true);
      ("of 4 stays a loop", v3, flagged ~apart:false 4, false);
      ( "of 3 stays a loop on a GPU",
        "CUDA:CUDA:sm_89",
        flagged ~apart:false 3,
        false );
      ("of 3 in a loop of its own stays one", v3, flagged ~apart:true 3, false);
    ]
    (fun (_, t, k, written) ->
      equal bool written (List.mem 0 (List.map snd (upcasts_on t k))))

(* The greatest of each of 32 rows of 16 values, which 16 threads share: each
   has one value, and the threads' own axis is no loop to unroll. *)
let whole_groups =
  cases "a group that takes a whole axis leaves none to unroll" ~id:Fun.id
    [ "CUDA:CUDA:sm_89"; "METAL:METAL:Apple9" ] (fun t ->
      let i = Ops.range ~axis_type:Weak (Ops.Int 32) [ 0 ]
      and j = Ops.range ~axis_type:Weak (Ops.Int 16) [ 1 ] in
      let param slot size =
        Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32
      in
      let x = Ops.index (param 1 512) Ops.O.[ (i * Ops.int 16) + j ] in
      let store =
        Ops.store (Ops.index (param 0 32) [ i ]) (Ops.reduce x Op.Max [ j ])
      in
      let k = Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.end_ store [ i ] ] in
      equal (list (pair int int)) [] (upcasts_on t k))

(* [out[i, j] = wide n (x[i]) y[j]] over 1024 by 1024 float32 values: [y] does
   not vary along [i], nor [wide n] along [j]. *)
let outer n =
  let open Ops.O in
  let param slot size =
    Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32
  in
  let out = param 0 1048576 and xs = param 1 1024 and ys = param 2 1024 in
  let i = Ops.range ~axis_type:Weak (Ops.Int 1024) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int 1024) [ 1 ] in
  let v = wide n (Ops.index xs [ i ]) * Ops.index ys [ j ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ (i * int 1024) + j ]) v) [ i; j ] ]

(* [out[i] = sum_k wide n (x[8 i + k])] over 65536 outputs of float32. *)
let summed n =
  let open Ops.O in
  let param slot size =
    Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32
  in
  let out = param 0 65536 and xs = param 1 524288 in
  let i = Ops.range ~axis_type:Weak (Ops.Int 65536) [ 0 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int 8) [ 1 ] in
  let s = Ops.reduce (wide n (Ops.index xs [ (i * int 8) + k ])) Op.Add [ k ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) s) [ i ] ]

(* [out[i, j] = where (j < 3) (wide n (x[4 i + j])) 0] over 16384 by 4 float32
   values: [j] is masked. *)
let masked n =
  let open Ops.O in
  let param slot = Shape.param ~shape:[ Ops.Int 65536 ] slot Dtype.Float32 in
  let out = param 0 and xs = param 1 in
  let i = Ops.range ~axis_type:Weak (Ops.Int 16384) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int 4) [ 1 ] in
  let at = (i * int 4) + j in
  let v = Ops.where (j < int 3) (wide n (Ops.index xs [ at ])) (float 0.) in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ at ]) v) [ i; j ] ]

(* [out[i, j] = store j (sum_k wide n (a[i, k]) b[k, j])] over [side] by [side]
   by [side] float32 values, [side] 1024 and [store] the identity by default: a
   contraction the upcast loop takes by 4 by 4 and the contraction rule, blocked
   or short, then unrolls by 4, its lanes not counted. *)
let product ?(side = 1024) ?(store = fun _ s -> s) n =
  let param slot =
    Shape.param ~shape:[ Ops.Int (side * side) ] slot Dtype.Float32
  in
  let out = param 0 and a = param 1 and b = param 2 in
  let i = Ops.range ~axis_type:Weak (Ops.Int side) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int side) [ 1 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int side) [ 2 ] in
  let open Ops.O in
  let term =
    wide n (Ops.index a [ (i * int side) + k ])
    * Ops.index b [ (k * int side) + j ]
  in
  let s = store j (Ops.reduce term Op.Add [ k ]) in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ (i * int side) + j ]) s) [ i; j ] ]

(* [product ?side 0] stored as [where (j < 512) (wide m y) y], [y] its sum [s],
   or [s + 1] where [biased]: a contraction stored through a map on part of its
   outputs, as a projection's parts are through silu and a sigmoid. *)
let mapped_product ?side ?(biased = false) m =
  let store j s =
    let y = if biased then Ops.O.(s + float 1.) else s in
    Ops.where Ops.O.(j < int 512) (wide m y) y
  in
  product ?side ~store 0

(* Each rule that makes lanes takes them only while the kernel's values fit the
   renderer's thread registers, about [n + 1] values of [wide n] in each lane:
   on CUDA's 255, 4 lanes of [map wide 62] weigh 252 and of [wide 63] 256. The
   upcast loop takes [outer 62]'s [j] by 4, its [y] and products in 4 lanes, and
   not its [i], which [wide 62] runs in. [summed n] weighs 5 more: its index [8
   i + k], which runs inside [i], in 4 lanes, and the reduce range [k] in one.
   [summed 61] weighs 253 and takes the upcast by 4, [summed 62] 257 and takes
   none. [summed 30] takes it, and not the unroll of its 8 terms whole, 32
   lanes, which [summed 2] takes. The masked upcast takes [masked 20]'s [j]
   whole, and nothing takes [masked 70]'s. [product 16], short of sm_89's units,
   takes the contraction rule's unroll by 4 at 313, uncounted, and [product 62],
   whose operand's 63 values run in every lane of the upcast, takes one upcast.
   A thread in tolk's instructions for AMD has 256, which [wide 63] fills at 4
   lanes. Metal and comgr's kernels state none, and take every split. *)
let lanes_within_registers =
  let cuda = "CUDA:CUDA:sm_89" and metal = "METAL:METAL:Apple9" in
  let amd = "AMD:AMD:gfx1201" and hip = "AMD:HIP:gfx1201" in
  cases "a split makes lanes only while they fit the thread registers"
    ~id:(fun (name, t, _, _) -> Printf.sprintf "%s on %s" name t)
    [
      ( "map wide 62",
        cuda,
        (fun () -> map Dtype.Float32 131072 (wide 62)),
        [ (0, 4) ] );
      ("map wide 63", cuda, (fun () -> map Dtype.Float32 131072 (wide 63)), []);
      ( "map wide 63",
        amd,
        (fun () -> map Dtype.Float32 131072 (wide 63)),
        [ (0, 4) ] );
      ("map wide 64", amd, (fun () -> map Dtype.Float32 131072 (wide 64)), []);
      ( "map wide 64",
        hip,
        (fun () -> map Dtype.Float32 131072 (wide 64)),
        [ (0, 4) ] );
      ( "map wide 63",
        metal,
        (fun () -> map Dtype.Float32 131072 (wide 63)),
        [ (0, 4) ] );
      ("outer 62", cuda, (fun () -> outer 62), [ (1, 4) ]);
      ("outer 62", metal, (fun () -> outer 62), [ (1, 4); (0, 4) ]);
      ("summed 2", cuda, (fun () -> summed 2), [ (0, 4); (2, 0) ]);
      ("summed 20", cuda, (fun () -> summed 20), [ (0, 4) ]);
      ("summed 30", cuda, (fun () -> summed 30), [ (0, 4) ]);
      ("summed 30", metal, (fun () -> summed 30), [ (0, 4); (2, 0) ]);
      ("summed 62", cuda, (fun () -> summed 62), []);
      ("summed 62", metal, (fun () -> summed 62), [ (0, 4); (2, 0) ]);
      ("summed 70", cuda, (fun () -> summed 70), []);
      ("summed 70", metal, (fun () -> summed 70), [ (0, 4); (2, 0) ]);
      ("product 16", cuda, (fun () -> product 16), [ (1, 4); (0, 4); (4, 4) ]);
      ("product 62", cuda, (fun () -> product 62), [ (1, 4) ]);
      ("masked 20", cuda, (fun () -> masked 20), [ (1, 0) ]);
      ("masked 70", cuda, (fun () -> masked 70), []);
      ("masked 70", metal, (fun () -> masked 70), [ (1, 0) ]);
    ]
    (fun (_, t, k, expected) ->
      equal (list (pair int int)) expected (upcasts_on t (k ())))

(* [out[i, j, l] = where (gate i j l (m[i, j, l])) (x[i, j, l] * x[i, j, l]) 0]
   over float32 values of shape [(a, b, c)], [m] of booleans and [i] a loop of
   type [first]. *)
let gated ?(first = Ops.Axis_type.Weak) (a, b, c) gate =
  let size = a * b * c in
  let param slot dt = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let loop axis_type n axis = Ops.range ~axis_type (Ops.Int n) [ axis ] in
  let i = loop first a 0 and j = loop Weak b 1 and l = loop Weak c 2 in
  let open Ops.O in
  let at = (((i * int b) + j) * int c) + l in
  let x = Ops.index (param 1 Dtype.Float32) [ at ]
  and m = Ops.index (param 2 Dtype.Bool) [ at ] in
  let v = Ops.where (gate i j l m) (x * x) (float 0.) in
  let store = Ops.store (Ops.index (param 0 Dtype.Float32) [ at ]) v in
  Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.end_ store [ i; j; l ] ]

(* [out[i, j] = sum_k (where (k <= i) (l[i, k] * y[k, j]) 0)] over 5 by 64
   float32 values, [k] of [terms]. *)
let triangle terms =
  let param slot size =
    Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32
  in
  let i = Ops.range ~axis_type:Weak (Ops.Int 5) [ 1 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int 64) [ 2 ]
  and k = Ops.range ~axis_type:Weak terms [ 0 ] in
  let open Ops.O in
  let l = Ops.index (param 1 40) [ (i * int 8) + k ]
  and y = Ops.index (param 2 512) [ (k * int 64) + j ] in
  let sum = Ops.reduce (Ops.where (k <= i) (l * y) (float 0.)) Op.Add [ k ] in
  let store = Ops.store (Ops.index (param 0 320) [ (i * int 64) + j ]) sum in
  Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.end_ store [ i; j ] ]

(* A selection's small axes are upcast whole for each term of its condition that
   reads no memory and no variable, whatever other loops the term runs in. A map
   of so few outputs takes no other lanes on CUDA, nor on a host one of 5 by 7,
   which no vector's lanes divide. *)
let masked_axes =
  let cuda = "CUDA:CUDA:sm_89" in
  let n = Ops.variable "n" (`Int Bigint.one) (`Int (Bigint.of_int 8)) in
  let on_cuda (name, shape, gate, expected) =
    (name, cuda, (fun () -> gated shape gate), expected)
  in
  cases "a condition's small axes are upcast whole but for memory and variables"
    ~id:(fun (name, t, _, _) -> Printf.sprintf "%s on %s" name t)
    (List.map on_cuda
       [
         ("an axis", (5, 1, 64), (fun i _ _ _ -> Ops.O.(i < int 3)), [ (0, 0) ]);
         ( "two axes",
           (5, 1, 6),
           (fun i _ l _ -> Ops.O.(i < l)),
           [ (1, 0); (0, 0) ] );
         ( "an axis and a long one",
           (5, 1, 64),
           (fun i _ l _ -> Ops.O.(i < l)),
           [ (0, 0) ] );
         ( "a term each",
           (5, 1, 64),
           (fun i _ l _ -> Ops.O.((i < int 3) land (l < int 60))),
           [ (0, 0) ] );
         ("memory", (5, 1, 64), (fun _ _ _ m -> m), []);
         ( "a term of memory",
           (5, 1, 64),
           (fun i _ _ m -> Ops.O.((i < int 3) land m)),
           [ (0, 0) ] );
         ("a variable", (5, 1, 64), (fun i _ _ _ -> Ops.O.(i < n)), []);
         ( "49 lanes",
           (7, 7, 64),
           (fun i j _ _ -> Ops.O.(i < j)),
           [ (1, 0); (0, 0) ] );
         ( "147 lanes",
           (7, 7, 3),
           (fun i j l _ -> Ops.O.(i + j < l)),
           [ (1, 0); (0, 0) ] );
       ]
    @ [
        ( "lanes already, and an axis",
          cuda,
          (fun () ->
            gated ~first:Upcast (4, 5, 64) (fun i j _ _ -> Ops.O.(i < j))),
          [ (0, 0) ] );
        ( "an axis and a reduce of 5",
          v3,
          (fun () -> triangle (Ops.Int 5)),
          [ (0, 0); (0, 8); (3, 0) ] );
        ( "an axis and a reduce of a variable",
          cuda,
          (fun () -> triangle (Ops.Sym n)),
          [ (1, 4) ] );
        ("memory", v3, (fun () -> gated (5, 1, 7) (fun _ _ _ m -> m)), []);
      ])
    (fun (_, t, k, expected) ->
      equal (list (pair int int)) expected (upcasts_on t (k ())))

(* A GPU runs a map's outputs in threads, which lanes take: 4 of them pay where
   the threads left still fill the device, 32768 on CUDA's and AMD's targets and
   16384 on Metal's, whatever the type and whether an operand is shared. *)
let lanes_filling_the_device =
  let square x = Ops.O.(x * x) in
  let map dt n () = map dt n square in
  let cuda = "CUDA:CUDA:sm_89" and metal = "METAL:METAL:Apple9" in
  let amd = "AMD:AMD:gfx1201" and hip = "AMD:HIP:gfx1201" in
  cases "a GPU map takes lanes where the threads left fill the device"
    ~id:(fun (name, t, _, _) -> Printf.sprintf "%s on %s" name t)
    [
      ("4 float32", cuda, map Dtype.Float32 4, []);
      ("1024 float32", cuda, map Dtype.Float32 1024, []);
      ("1024 float64", cuda, map Dtype.Float64 1024, []);
      ("131068 float32", cuda, map Dtype.Float32 131068, []);
      ("131072 float32", cuda, map Dtype.Float32 131072, [ (0, 4) ]);
      ("131072 int8", cuda, map Dtype.Int8 131072, [ (0, 4) ]);
      ("131072 float64", cuda, map Dtype.Float64 131072, [ (0, 4) ]);
      ("131068 float32", amd, map Dtype.Float32 131068, []);
      ("131072 float32", amd, map Dtype.Float32 131072, [ (0, 4) ]);
      ("131068 float32", hip, map Dtype.Float32 131068, []);
      ("131072 float32", hip, map Dtype.Float32 131072, [ (0, 4) ]);
      ("65532 float32", metal, map Dtype.Float32 65532, []);
      ("65536 float32", metal, map Dtype.Float32 65536, [ (0, 4) ]);
      ( "64 by 512 float32 scaled",
        cuda,
        (fun () -> row_scale Dtype.Float32 64 512),
        [] );
    ]
    (fun (_, t, k, expected) ->
      equal (list (pair int int)) expected (upcasts_on t (k ())))

(* [out[i, j] = sum_k (where (gate i j k) 0 x[n i + j + k - (n - 1)])] over 1024
   chunks of [n], as rune writes a running sum by windows: [gate] holds, by
   default, where a term lies before the chunk. [x] of [from] is converted to
   the outputs' [into], [read] maps the address it is read at, and [strided]
   stores a chunk's elements 1024 apart. [rows] sums as many such rows, each
   without its first. *)
let windows ?(gate = fun n _ j k -> Ops.O.(j + k < int (Stdlib.pred n)))
    ?(from = Dtype.Float64) ?(into = Dtype.Float64) ?(read = Fun.id)
    ?(strided = false) ?(rows = 1) n =
  let open Ops.O in
  let size = [ Ops.Int Stdlib.(1024 * n * rows) ] in
  let out = Shape.param ~shape:size 0 into
  and xs = Shape.param ~shape:size 1 from in
  let range size axis = Ops.range ~axis_type:Weak (Ops.Int size) [ axis ] in
  let i = range 1024 0 and j = range n 1 and k = range n 2 in
  let row = range rows 3 in
  let one_row = Stdlib.( = ) rows 1 in
  let wide = Stdlib.( * ) 1024 n in
  let place at = if one_row then at else (row * int wide) + at in
  let before = gate n i j k in
  let at = (i * int n) + j + k + int (Stdlib.( - ) 1 n) in
  let read = Shape.valid (place (read at)) (Ops.eq before (bool false)) in
  let x = Ops.cast (Ops.index xs [ read ]) into in
  let x = if one_row then x else Ops.where (row < int 1) (int 0) x in
  let s = Ops.reduce (Ops.where before (int 0) x) Op.Add [ k ] in
  let stored = if strided then (j * int 1024) + i else (i * int n) + j in
  let ranges = if one_row then [ i; j ] else [ row; i; j ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ place stored ]) s) ranges ]

(* The output axes left as loops, by their first id: [0] the chunks', [1] the
   elements', [3] the rows'. An upcast takes at most 16 of an axis, a conversion
   computes at most 64 lanes, and 7 rows of 16 float64 sums pass the registers
   that hold running values. *)
let chunks_whole =
  cases "on a host a running sum's chunk is taken whole where it fits"
    ~id:(fun (name, _, _, _) -> name)
    [
      ("of 16", v3, windows 16, [ 0 ]);
      ("of 11", v3, windows 11, [ 0 ]);
      ("of 20", v3, windows 20, [ 0; 1 ]);
      ( "of 16 read backwards",
        v3,
        windows ~read:(fun at -> Ops.O.(int 16383 - at)) 16,
        [ 0 ] );
      ("of 16 converted", v3, windows ~from:Dtype.Int32 16, [ 0; 1 ]);
      ("of 16 strided", v3, windows ~strided:true 16, [ 0; 1 ]);
      ( "of 16 gated by the chunk",
        v3,
        windows ~gate:(fun _ i j k -> Ops.O.(i + j + k < int 5)) 16,
        [ 0; 1 ] );
      ( "of 16 gated by the element",
        v3,
        windows ~gate:(fun _ _ j _ -> Ops.O.(j < int 5)) 16,
        [ 0; 1 ] );
      ( "of 16 gated by the data",
        v3,
        windows
          ~gate:(fun _ _ j k ->
            let flags = Shape.param ~shape:[ Ops.Int 31 ] 2 Dtype.Bool in
            Ops.index flags [ Ops.O.(j + k) ])
          16,
        [ 0; 1 ] );
      ("of 16 in 7 gated rows", v3, windows ~rows:7 16, [ 0; 1 ]);
      ("of 16 on arm64", arm64, windows 16, [ 0 ]);
      ("of 16 strided on arm64", arm64, windows ~strided:true 16, [ 0; 1 ]);
    ]
    (fun (_, target, k, loops) ->
      let target = Kernel_calls.target_of_string target in
      let s = K.v k (Cstyle.without_compiler target) in
      K.convert_weak_to_global s;
      let s = Heuristic.hand_coded_optimizations s in
      let taken = K.axes_of s [ Upcast ] @ K.axes_of ~reduce:true s [] in
      let ids = List.mapi (fun axis r -> (axis, Ops.axis_id r)) (K.rngs s) in
      equal (list int) loops
        (List.sort_uniq Int.compare
           (List.filter_map
              (fun (axis, id) ->
                if List.mem axis taken then None else Some (List.hd id))
              ids)))

(* A GPU's contraction counts what it stores in one lane, as the compiler runs a
   lane's map at a time, and its results in their lanes until the last value
   that reads them: stored through a map, it takes the upcasts it takes raw,
   short at 1024 and blocked at 2048, where counted in every lane
   [mapped_product 15] would take one upcast by 4 and [mapped_product 62] none.
   On sm_89, short, [mapped_product 15] compiles to 72 registers as the raw
   product does and [mapped_product 220], 221 values live a lane, to 255;
   blocked, [mapped_product ~side:2048 180] to 255, none spilling. *)
let mapped_within_registers =
  let cuda = "CUDA:CUDA:sm_89" and metal = "METAL:METAL:Apple9" in
  cases "a contraction stored through a map takes the upcasts it takes raw"
    ~id:(fun (name, t, _, _) -> Printf.sprintf "%s on %s" name t)
    [
      ("wide 15", cuda, mapped_product 15, product 0);
      ("wide 62", cuda, mapped_product 62, product 0);
      ("wide 220", cuda, mapped_product 220, product 0);
      ("wide 120", metal, mapped_product 120, product 0);
      ( "wide 180 of 2048",
        cuda,
        mapped_product ~side:2048 180,
        product ~side:2048 0 );
    ]
    (fun (_, t, mapped, raw) ->
      equal (list (pair int int)) (upcasts_on t raw) (upcasts_on t mapped))

(* Blocked, a contraction holds 64 results a thread through what it stores:
   [mapped_product ~side:2048 200], 201 values live a lane beside them, spilled
   1728 bytes on sm_89, and so does a sum biased before its map, whose results
   stay live through the bias. Both keep the short layout's upcasts by 4 by 4
   and unroll by 4. *)
let mapped_short =
  let cuda = "CUDA:CUDA:sm_89" in
  cases
    "a blocked contraction whose stored map passes the registers stays short"
    ~id:fst
    [
      ("wide 200 of 2048", mapped_product ~side:2048 200);
      ("biased wide 200 of 2048", mapped_product ~side:2048 ~biased:true 200);
    ]
    (fun (_, k) ->
      equal (list (pair int int)) [ (1, 4); (0, 4); (4, 4) ] (upcasts_on cuda k))

(* A contraction in registers whose operands are both laid out along its
   reduce, as [x @ matrix_transpose w] reads a matrix stored [outputs;
   inputs], splits what its unroll leaves of the reduce into its fastest
   threads, so that a SIMD group's load reads a 32-byte sector of each row,
   in consecutive runs of 16 bytes, where each thread keeps at least 16
   trips: a sum of 128 values splits, of 64 (matmul_256_kt) or 16 (scores)
   does not. Its twin whose matrix is laid out along its columns keeps its
   threads across them. Products of 256 rows by 256 are short of sm_89's
   units, blocked on the renderers that state none. *)
let along_reduce_threads =
  let golden name ren = lazy (optimised_on (renderer ren) name) in
  let sm name = lazy (optimised_on (Lazy.force sm_89) name) in
  let reduce_thread o =
    match fastest o with
    | Some r -> List.memq r (ranges_at o ~reduce:true [ Local ])
    | None -> false
  in
  group "a contraction laid out along its reduce"
    [
      cases "takes threads along it, each loading the next run, a sector a \
             row"
        ~id:fst
        [
          ("matmul_256_kt_128 on cuda", golden "matmul_256_kt_128" "cuda");
          ("matmul_256_kt_128 on amd", golden "matmul_256_kt_128" "amd");
          ("matmul_256_kt_128 on sm_75", lazy (optimised_on (Lazy.force sm_75) "matmul_256_kt_128"));
        ]
        (fun (_, o) ->
          let o = Lazy.force o in
          shows "split along the reduce by its fastest thread" reduce_thread o;
          let r = Option.get (fastest o) in
          List.iter
            (fun b ->
              let run = run_of o b in
              equal ~msg:"the stride of the next thread" (option bigint)
                (Some run) (stride r (Ops.get_idx (Ops.nth b 1)));
              equal ~msg:"the bytes a load reads of a row" int 32
                (Bigint.to_int (Bigint.mul run (size r))
                * Dtype.itemsize (Ops.dtype b)))
            (loads o));
      cases "keeps its threads across the columns where its matrix lies along \
             them, or its reduce leaves a thread fewer than 16 trips"
        ~id:fst
        [
          ("matmul_256_kt on cuda", golden "matmul_256_kt" "cuda");
          ("matmul_256_kt on sm_89", sm "matmul_256_kt");
          ("scores on cuda", golden "scores" "cuda");
          ("matmul_256 on cuda", golden "matmul_256" "cuda");
          ("matmul_256 on amd", golden "matmul_256" "amd");
          ("matmul_256 on sm_89", sm "matmul_256");
          ("matmul_440 on cuda", golden "matmul_440" "cuda");
        ]
        (fun (_, o) ->
          lacks "split along the reduce by its fastest thread" reduce_thread
            (Lazy.force o));
    ]

(* A product of [rows] by [cols] over 4 terms whose operands both lie along its
   reduce keeps its writes on every GPU target. Where the two output axes take
   upcasts by 4, the reduce's unroll by 4 takes it whole, blocked or short of
   the target's units, and leaves no part of it to split into threads. The
   shapes span the failure's: 64 rows by 64 or 256 columns, which failed on
   every GPU target, to the batches of 192 rows a GRU failed at on gfx1201. *)
let short_reduce_case =
  let open Gen in
  let* ren = of_list block_targets in
  let* rows = of_list [ 64; 128; 192 ] in
  let+ cols = of_list [ 64; 256 ] in
  (ren, rows, cols)

let pp_short_reduce ppf (ren, rows, cols) =
  pp_block_case ppf
    {
      b_ren = ren;
      b_by_columns = false;
      b_rows = rows;
      b_cols = cols;
      b_depth = 4;
    }

let short_reduce =
  prop "a product along a reduce its unroll takes whole keeps its writes"
    (Gen.with_pp pp_short_reduce short_reduce_case) (fun (ren, rows, cols) ->
      let k = dense rows cols 4 in
      let opts = ref [] in
      let hand_coded s =
        let o = Heuristic.hand_coded_optimizations s in
        opts := K.applied_opts o;
        o
      in
      let optimised = Postrange.apply_opts ~hand_coded k ren in
      let upcasts n =
        List.length
          (List.filter
             (function
               | Opt.Split { amount; target = Upcast; _ } -> amount = n
               | _ -> false)
             !opts)
      in
      cover "blocked" (upcasts 4 = 3 && upcasts 2 = 2);
      cover "short of the units" (upcasts 4 = 3 && upcasts 2 = 0);
      equal (list Kernel_opts.write) (writes k) (writes optimised))

(* A float32 product [x · wᵀ], [x] of [rows] by [depth] and [w] of [cols] by
   [depth], or [x · w] with [w] of [depth] by [cols] where [by_columns]. *)
let f32_product ?(by_columns = false) rows cols depth =
  let open Ops.O in
  let param slot size = Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32 in
  let out = param 0 Stdlib.(rows * cols)
  and x = param 1 Stdlib.(rows * depth)
  and w = param 2 Stdlib.(cols * depth) in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 1 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int cols) [ 2 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 0 ] in
  let at = if by_columns then (k * int cols) + j else (j * int depth) + k in
  let sum =
    Ops.reduce (Ops.index x [ (i * int depth) + k ] * Ops.index w [ at ]) Add [ k ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ (i * int cols) + j ]) sum) [ i; j ] ]

(* The same product [x · wᵀ] as {!f32_product}'s, its [2 cols] columns
   [2 c + s] split in [cols] pairs [(c, s)] by an addend stored pair by
   pair, [s] outermost, as TESSERA's day encoding, a stack of sines and
   cosines, is added to its second embedding. *)
let paired_product rows cols depth =
  let open Ops.O in
  let param slot size = Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32 in
  let width = Stdlib.(2 * cols) in
  let out = param 0 Stdlib.(rows * width)
  and x = param 1 Stdlib.(rows * depth)
  and w = param 2 Stdlib.(width * depth)
  and a = param 3 Stdlib.(rows * width) in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 1 ]
  and c = Ops.range ~axis_type:Weak (Ops.Int cols) [ 2 ]
  and s = Ops.range ~axis_type:Weak (Ops.Int 2) [ 3 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 0 ] in
  let col = (c * int 2) + s in
  let sum =
    Ops.reduce
      (Ops.index x [ (i * int depth) + k ] * Ops.index w [ (col * int depth) + k ])
      Add [ k ]
  in
  let added =
    Ops.index a [ (s * int Stdlib.(rows * cols)) + (i * int cols) + c ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [
      Ops.end_
        (Ops.store (Ops.index out [ (i * int width) + col ]) (sum + added))
        [ i; c; s ];
    ]

(* The same product [x · wᵀ] as {!f32_product}'s, its [heads · width]
   columns stored head by head, [[heads; rows; width]], as an attention
   layer's projection splits them. *)
let heads_product rows heads width depth =
  let open Ops.O in
  let param slot size = Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32 in
  let cols = Stdlib.(heads * width) in
  let out = param 0 Stdlib.(rows * cols)
  and x = param 1 Stdlib.(rows * depth)
  and w = param 2 Stdlib.(cols * depth) in
  let h = Ops.range ~axis_type:Weak (Ops.Int heads) [ 1 ]
  and i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 2 ]
  and c = Ops.range ~axis_type:Weak (Ops.Int width) [ 3 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 0 ] in
  let sum =
    Ops.reduce
      (Ops.index x [ (i * int depth) + k ]
      * Ops.index w [ (h * int Stdlib.(width * depth)) + (c * int depth) + k ])
      Add [ k ]
  in
  let at = (h * int Stdlib.(rows * width)) + (i * int width) + c in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ at ]) sum) [ h; i; c ] ]

(* The same projection into heads as {!heads_product}'s, of [batch] objects
   of [rows] tokens each, [x] [[batch; rows; depth]] into
   [[batch; heads; rows; width]], as kaun's [Attention.split] lays out a
   batch: the batch and the tokens are two axes, which merge in no index of
   the result. *)
let batched_heads_product batch rows heads width depth =
  let open Ops.O in
  let param slot size = Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32 in
  let cols = Stdlib.(heads * width) in
  let out = param 0 Stdlib.(batch * rows * cols)
  and x = param 1 Stdlib.(batch * rows * depth)
  and w = param 2 Stdlib.(cols * depth) in
  let b = Ops.range ~axis_type:Weak (Ops.Int batch) [ 1 ]
  and h = Ops.range ~axis_type:Weak (Ops.Int heads) [ 2 ]
  and i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 3 ]
  and c = Ops.range ~axis_type:Weak (Ops.Int width) [ 4 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 0 ] in
  let sum =
    Ops.reduce
      (Ops.index x [ (b * int Stdlib.(rows * depth)) + (i * int depth) + k ]
      * Ops.index w [ (h * int Stdlib.(width * depth)) + (c * int depth) + k ])
      Add [ k ]
  in
  let at =
    (b * int Stdlib.(rows * cols)) + (h * int Stdlib.(rows * width))
    + (i * int width) + c
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ at ]) sum) [ b; h; i; c ] ]

(* Its inverse, the out-projection of attention's result [y]
   [[batch; heads; rows; width]] into [[batch; rows; cols]], [w] stored
   [[cols; heads · width]], as kaun's [Attention.merge] reads it. *)
let batched_heads_merge batch rows heads width cols =
  let open Ops.O in
  let param slot size = Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32 in
  let depth = Stdlib.(heads * width) in
  let out = param 0 Stdlib.(batch * rows * cols)
  and y = param 1 Stdlib.(batch * rows * depth)
  and w = param 2 Stdlib.(cols * depth) in
  let b = Ops.range ~axis_type:Weak (Ops.Int batch) [ 2 ]
  and i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 3 ]
  and o = Ops.range ~axis_type:Weak (Ops.Int cols) [ 4 ]
  and h = Ops.range ~axis_type:Weak (Ops.Int heads) [ 0 ]
  and c = Ops.range ~axis_type:Weak (Ops.Int width) [ 1 ] in
  let sum =
    Ops.reduce
      (Ops.index y
         [ (b * int Stdlib.(rows * depth)) + (h * int Stdlib.(rows * width))
           + (i * int width) + c ]
      * Ops.index w [ (o * int depth) + (h * int width) + c ])
      Add [ h; c ]
  in
  let at = (b * int Stdlib.(rows * cols)) + (i * int cols) + o in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ at ]) sum) [ b; i; o ] ]

(* The products of the first [rows] of the [rows + 1] rows of each of [batch]
   matrices and the transpose of one of [cols] rows, over [depth] terms: the
   batch and the rows are two axes that no index merges. *)
let first_rows_product batch rows cols depth =
  let open Ops.O in
  let param slot size =
    Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32
  in
  let stored = Stdlib.(batch * (rows + 1)) in
  let b = Ops.range ~axis_type:Weak (Ops.Int batch) [ 1 ]
  and i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 2 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int cols) [ 3 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 0 ] in
  let at size c = (b * int Stdlib.((rows + 1) * size)) + (i * int size) + c in
  let x = Ops.index (param 1 Stdlib.(stored * depth)) [ at depth k ]
  and w = Ops.index (param 2 Stdlib.(cols * depth)) [ (j * int depth) + k ] in
  let out = Ops.index (param 0 Stdlib.(stored * cols)) [ at cols j ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store out (Ops.reduce (x * w) Add [ k ])) [ b; i; j ] ]

(* AION-1's projections into 12 heads of 64 over 768, and their merges, at a
   batch of 16 (8 at 581) objects whose tokens no padding-free layout blocks:
   4 divides neither 858 nor 581 nor 383, and 580 leaves 145 runs of 4, odd,
   whose doubling by the batch leaves one thread along them. Padded within
   [core_waste], a thread holds 8 by 8 outputs: staged on sm_89, in
   workgroups of 128 on sm_75. *)
let batched_heads =
  let optimised ren sink =
    let s = K.v sink ren in
    K.convert_weak_to_global s;
    Heuristic.hand_coded_optimizations s
  in
  let shapes =
    [
      ("16 by 858 tokens", lazy (batched_heads_product 16 858 12 64 768));
      ("16 by 580 tokens", lazy (batched_heads_product 16 580 12 64 768));
      ("8 by 581 tokens", lazy (batched_heads_product 8 581 12 64 768));
      ("16 by 383 tokens", lazy (batched_heads_product 16 383 12 64 768));
      ("16 by 858 tokens, merged", lazy (batched_heads_merge 16 858 12 64 768));
      ("16 by 383 tokens, merged", lazy (batched_heads_merge 16 383 12 64 768));
    ]
  in
  group "a batch's projection into heads"
    [
      cases "is staged on sm_89" ~id:fst shapes (fun (_, sink) ->
          let ren = Lazy.force sm_89 in
          let o = optimised ren (Lazy.force sink) in
          shows "staged" (fun o -> Stage.stages_product ren (K.ast o)) o);
      cases "holds 8 by 8 outputs a thread on sm_75" ~id:fst shapes
        (fun (_, sink) ->
          let o = optimised (Lazy.force sm_75) (Lazy.force sink) in
          equal int 64 (lane_outputs_of o));
      (* 88 rows by 88 columns leave 11 runs of 8 each, 4 threads padded
         within core_waste: 16, no SIMD group. *)
      test "a product whose halved axes hold no SIMD group, even padded, holds \
            4 by 4 outputs a thread" (fun () ->
          let o = optimised (renderer "cuda") (f32_product 88 88 64) in
          equal int 16 (lane_outputs_of o));
    ]

(* A product whose operands both lie along its reduce, on a renderer that
   copies asynchronously, takes a staged product's tile, blocked or short of
   the units: no thread splits its reduce, and its program copies both
   operands into shared memory. TESSERA's feed-forward and projection
   shapes, 16384 rows over 440 and 1792 terms, matmul_256_kt_128, short
   of sm_89's units, and a product whose columns an addend splits in 220
   pairs, as TESSERA's day encoding beside its second embedding: the 55 runs
   of 4 pairs the columns' upcast leaves do not double, and lend their
   second upcast to the pairs; and whisper's of 1500 frames, whose 375 runs
   of 4 do not double either and, with no other part, pad to 376, into 1280
   columns or into 20 heads of 64. Its twin laid out along the columns, and the
   same product on sm_75, which copies nothing asynchronously, are not
   staged. *)
let staged_products =
  let sm_89 =
    lazy
      (Renderer.with_compiler
         (Renderer.Compiler.v Fun.id)
         (Lazy.force sm_89))
  in
  let optimised ren sink =
    let s = K.v sink ren in
    K.convert_weak_to_global s;
    Heuristic.hand_coded_optimizations s
  in
  let local_f32 prg =
    List.length
      (List.filter
         (fun u ->
           (Op.equal (Ops.op u) Op.Alloc || Op.equal (Ops.op u) Op.Buffer)
           && Ops.addrspace u = Some Dtype.Local
           && Dtype.equal (Ops.dtype u) Dtype.Float32)
         (Ops.toposort ~calls:Skip (Ops.nth prg 1)))
  in
  let reduce_thread o = ranges_at o ~reduce:true [ Local ] <> [] in
  group "a product laid out along its reduce"
    [
      cases "is staged where the renderer copies asynchronously" ~id:fst
        [
          ("16384 by 1792 over 440", lazy (f32_product 16384 1792 440));
          ("16384 by 440 over 1792", lazy (f32_product 16384 440 1792));
          ("matmul_256_kt_128", lazy (kernel "matmul_256_kt_128"));
          ("16384 by 220 pairs over 440", lazy (paired_product 16384 220 440));
          ("1500 by 1280 over 1280", lazy (f32_product 1500 1280 1280));
          ( "1500 by 20 heads of 64 over 1280",
            lazy (heads_product 1500 20 64 1280) );
        ]
        (fun (_, sink) ->
          let sink = Lazy.force sink and ren = Lazy.force sm_89 in
          let o = optimised ren sink in
          lacks "split along the reduce by a thread" reduce_thread o;
          shows "staged" (fun o -> Stage.stages_product ren (K.ast o)) o;
          equal ~msg:"copies" int 2
            (local_f32 (Codegen.to_program sink ren)));
      cases "is not staged laid out along its columns, or on sm_75" ~id:fst
        [
          ("along the columns on sm_89",
            (lazy (Lazy.force sm_89), lazy (f32_product ~by_columns:true 16384 1792 440)));
          ("on sm_75", (sm_75, lazy (f32_product 16384 1792 440)));
        ]
        (fun (_, (ren, sink)) ->
          let ren = Lazy.force ren in
          let o = optimised ren (Lazy.force sink) in
          lacks "staged" (fun o -> Stage.stages_product ren (K.ast o)) o);
      (* 16 threads along the rows take the least power of two of them that
         holds every row, at most 4 in the short tile and 8 in the blocked one,
         which products of more outputs take. *)
      cases "holds no more outputs a thread than hold an axis"
        ~id:(fun (batch, rows, cols, _) ->
          Printf.sprintf "%d of %d by %d" batch rows cols)
        [
          (16, 16, 768, None);
          (16, 17, 768, Some (2 * 4));
          (16, 22, 768, Some (2 * 4));
          (16, 32, 768, Some (2 * 4));
          (16, 33, 768, Some (4 * 4));
          (16, 64, 768, Some (4 * 4));
          (64, 48, 768, Some (4 * 8));
          (64, 64, 768, Some (4 * 8));
          (128, 22, 768, Some (2 * 8));
        ]
        (fun (batch, rows, cols, outputs) ->
          let ren = Lazy.force sm_89 in
          let o = optimised ren (first_rows_product batch rows cols 768) in
          let staged o = Stage.stages_product ren (K.ast o) in
          match outputs with
          | None -> lacks "staged" staged o
          | Some n ->
              shows "staged" staged o;
              equal int n (lane_outputs_of o));
    ]

(* A contraction on a GPU whose upcast loop finds no axis that 3 or 4
   divides pads one to 4 within a core's bound on the work, so that it holds
   8 by 8 outputs a thread: the sum over the keys of attention's derivative,
   its 8 heads of 2048 rows by 110 dimensions padded to 112. *)
let padded_upcast =
  let optimised ren sink =
    let s = K.v sink ren in
    K.convert_weak_to_global s;
    Heuristic.hand_coded_optimizations s
  in
  test "a contraction pads an axis 4 does not divide to upcast it" (fun () ->
      let o =
        optimised (Lazy.force sm_89)
          (f32_product ~by_columns:true 16384 110 2048)
      in
      equal ~msg:"outputs a thread" int 64
        (List.fold_left
           (fun n r ->
             match Shape.known_size (Ops.Sym (Ops.nth r 0)) with
             | Some s -> n * Bigint.to_int s
             | None -> n)
           1 (ranges_at o ~reduce:false [ Upcast ])))

(* [core_fits]

   The form of a contraction the lowering writes depends on the core it will
   take: past the reuse at which a core comes first, 32, or 1 row of a decoded
   operand, a core of the operand's dtypes whose M, N and K pad the extents and
   the block within 6/5 of their work, a decoded operand's rows past 16
   uncounted. *)
let core_fits_cases =
  let fits ?(ren = "cuda") ?(decoded = (false, false)) ?(rows = 64)
      ?(outputs = 64) ?(block = 32) ?(dtype_in = Dtype.Bfloat16) ?(dtype_out = Dtype.Float32)
      () =
    Heuristic.core_fits (renderer ren) ~decoded ~dtype_in ~dtype_out ~rows
      ~outputs ~block
  in
  cases "names the contractions a core takes" ~id:fst
    [
      ("bfloat16 past 32 outputs", (fits (), true));
      ("rows at the reuse that streams", (fits ~rows:32 (), false));
      ("outputs at the reuse that streams", (fits ~outputs:32 (), false));
      ("a block K pads past the bound", (fits ~block:17 (), false));
      ("rows M and N pad past the bound", (fits ~rows:33 (), false));
      ("rows M pads within the bound", (fits ~rows:127 (), true));
      ("a block K pads within the bound", (fits ~block:40 (), true));
      ("float32 accumulates float16", (fits ~dtype_in:Dtype.Float16 (), true));
      ( "float32 operands without TF32 allowed",
        (fits ~dtype_in:Dtype.Float32 (), false) );
      ("no bfloat16 sum into bfloat16", (fits ~dtype_out:Dtype.Bfloat16 (), false));
      ("the host has no core", (fits ~ren:"cpu" (), false));
      ("Metal's core takes bfloat16", (fits ~ren:"metal" (), true));
      ( "decoded rows past 16",
        (fits ~decoded:(false, true) ~rows:17 ~outputs:2880 (), true) );
      ( "decoded rows at 16 on M's tile",
        (fits ~decoded:(false, true) ~rows:16 ~outputs:2880 (), true) );
      ( "decoded rows M pads within the bound",
        (fits ~decoded:(false, true) ~rows:14 ~outputs:2880 (), true) );
      ( "decoded rows M pads past the bound",
        (fits ~decoded:(false, true) ~rows:13 ~outputs:2880 (), false) );
      ( "decoded rows at 12 pad past the bound",
        (fits ~decoded:(false, true) ~rows:12 ~outputs:2880 (), false) );
      ( "decoded rows at 8 on N's tile",
        (fits ~decoded:(false, true) ~rows:8 ~outputs:2880 (), true) );
      ( "decoded rows N pads within the bound",
        (fits ~decoded:(false, true) ~rows:7 ~outputs:2880 (), true) );
      ( "decoded rows N pads past the bound",
        (fits ~decoded:(false, true) ~rows:6 ~outputs:2880 (), false) );
      ( "decoded rows at 12 on Metal's 8-row tile",
        ( fits ~ren:"metal" ~decoded:(false, true) ~rows:12 ~outputs:2880 (),
          false ) );
      ( "stored rows at 16",
        (fits ~rows:16 ~outputs:2880 (), false) );
      ( "stored rows past 16",
        (fits ~rows:17 ~outputs:2880 (), false) );
      ( "decoded rows M pads past the bound uncounted",
        (fits ~decoded:(false, true) ~rows:33 ~outputs:2880 (), true) );
      ( "decoded outputs N pad past the bound",
        (fits ~decoded:(false, true) ~rows:64 ~outputs:33 (), false) );
      ( "decoded outputs fewer than rows at the reuse that streams",
        (fits ~decoded:(false, true) ~rows:64 ~outputs:32 (), false) );
      ( "decoded rows as many as the outputs past 16",
        (fits ~decoded:(false, true) ~rows:24 ~outputs:24 (), false) );
      ( "decoded rows as many as the outputs past 32",
        (fits ~decoded:(false, true) ~rows:64 ~outputs:64 (), true) );
      ( "decoded rows past 32 over fewer outputs",
        (fits ~decoded:(false, true) ~rows:2880 ~outputs:64 (), true) );
      ( "decoded rows on Metal's 8-row tile",
        ( fits ~ren:"metal" ~decoded:(false, true) ~rows:17 ~outputs:2880 (),
          true ) );
      ( "decoded first factor past 16 over fewer outputs",
        (fits ~decoded:(true, false) ~rows:2880 ~outputs:17 (), true) );
      ( "decoded first factor at a tie past 16",
        (fits ~decoded:(true, false) ~rows:24 ~outputs:24 (), true) );
      ( "decoded first factor past 16 over more outputs",
        (fits ~decoded:(true, false) ~rows:24 ~outputs:2880 (), false) );
      ( "two decoded factors past 16",
        (fits ~decoded:(true, true) ~rows:24 ~outputs:2880 (), true) );
      ( "two decoded factors' rows pad past the bound",
        (fits ~decoded:(true, true) ~rows:17 ~outputs:2880 (), false) );
      ( "two decoded factors at a tie past 16",
        (fits ~decoded:(true, true) ~rows:32 ~outputs:32 (), true) );
    ]
    (fun (_, (actual, want)) -> equal bool want actual)

(* The heuristic takes a core of a decoded product where core_fits holds of its
   shape: [rows] rows by an MXFP4 matrix of 16384 outputs, summed over 16384
   values. The sum runs over the code bytes and each byte's 2 halves, and the
   one candidate that puts the rows on the core's N takes the halves along K,
   which no core does: 7 and 8 rows, which core_fits counts on CUDA's N tile of
   8, stream. *)
let core_fits_decoded =
  let rows =
    List.concat_map (fun d -> List.map (fun g -> (d, g)) gpus) decoded_rows
  in
  let dtype_of = function
    | "bfloat16" -> Dtype.Bfloat16
    | "half" -> Dtype.Float16
    | _ -> Dtype.Float32
  in
  let pp ppf ((rows, dtype), (gpu, _)) =
    Format.fprintf ppf "%d %s rows on %s" rows dtype gpu
  in
  prop "names the decoded products the heuristic takes a core of" ~count:0
    ~examples:rows
    (Gen.with_pp pp (Gen.of_list rows))
    (fun ((rows, dtype), (gpu, ren)) ->
      let ren = Lazy.force ren in
      let s =
        K.v (kernel (Printf.sprintf "decoded_rows_%d_%s" rows dtype)) ren
      in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      let core = cored o in
      cover "a core" core;
      cover "a core of 17 to 32 rows" (core && rows > 16 && rows <= 32);
      cover "a core of up to 16 rows" (core && rows <= 16);
      cover "no core" (not core);
      let on_n = gpu = "cuda" && dtype <> "float" && (rows = 7 || rows = 8) in
      cover "rows on N's tile alone" on_n;
      if on_n then lacks ~msg:"7 and 8 rows stream" "on a tensor core" cored o;
      equal bool
        ~msg:(Printf.sprintf "%d %s on %s" rows dtype gpu)
        (core || on_n)
        (Heuristic.core_fits ren ~decoded:(false, true)
           ~dtype_in:(dtype_of dtype) ~dtype_out:Dtype.Float32 ~rows ~outputs:16384 ~block:16384))

(* Up to 16 rows a stream and a core each decode a value of the MXFP4 matrix
   once, the stream multiplying it on its lanes: the rows take a core where
   its tile holds them within the bound on its padding, 16 rows on every
   GPU's core, and 12, which pad 16 by 4/3, stream. *)
let decoded_cores =
  let rows =
    List.concat_map
      (fun r ->
        List.concat_map
          (fun dtype -> List.map (fun g -> ((r, dtype), g)) gpus)
          [ "bfloat16"; "half" ])
      [ 12; 16 ]
  in
  cases "a decoded operand of up to 16 rows takes a core that holds them"
    ~id:(fun ((rows, dtype), (gpu, _)) ->
      Printf.sprintf "%d %s rows on %s" rows dtype gpu)
    rows
    (fun ((rows, dtype), (_, ren)) ->
      let s =
        K.v
          (kernel (Printf.sprintf "decoded_rows_%d_%s" rows dtype))
          (Lazy.force ren)
      in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      (if rows = 16 then shows else lacks) "on a tensor core" cored o)

(* [out[i, j] = sum_k a[i, k] b[j, k]] over [rows] rows, [outputs] outputs
   and [depth] terms, summed in float32: each factor [dtype] widened to
   float32, or int8 codes widened to float32 where [decoded] says so of it
   ({!Stage.decoded}), as a Q8_0 matrix's are. [b] is laid out by its
   columns, [b[k, j]], where [by_columns]. *)
let factors ~dtype ~decoded:(da, db) ~by_columns rows outputs depth =
  let open Ops.O in
  let param slot size decoded =
    Shape.param ~shape:[ Ops.Int size ] slot
      (if decoded then Dtype.Int8 else dtype)
  in
  let out =
    Shape.param ~shape:[ Ops.Int Stdlib.(rows * outputs) ] 0 Dtype.Float32
  in
  let a = param 1 Stdlib.(rows * depth) da
  and b = param 2 Stdlib.(outputs * depth) db in
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 1 ]
  and j = Ops.range ~axis_type:Weak (Ops.Int outputs) [ 2 ]
  and k = Ops.range ~axis_type:Weak (Ops.Int depth) [ 0 ] in
  let ld p at = Ops.cast (Ops.index p [ at ]) Dtype.Float32 in
  let at = if by_columns then (k * int outputs) + j else (j * int depth) + k in
  let sum = Ops.reduce (ld a ((i * int depth) + k) * ld b at) Add [ k ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [
      Ops.end_
        (Ops.store (Ops.index out [ (i * int outputs) + j ]) sum)
        [ i; j ];
    ]

type factors_case = {
  gpu : string * Renderer.t Lazy.t;
  dtype : Dtype.t;
  decoded : bool * bool;
  by_columns : bool;
  rows : int;
  outputs : int;
  depth : int;
}

let pp_factors ppf c =
  let fact d = if d then "codes" else "stored" in
  Format.fprintf ppf "%d %s rows by %d %s outputs%s over %d, %a, on %s" c.rows
    (fact (fst c.decoded)) c.outputs (fact (snd c.decoded))
    (if c.by_columns then " by columns" else "")
    c.depth Dtype.pp c.dtype (fst c.gpu)

(* The fewer of the extents about the reuses at which a core comes first, 16
   and 32, and the larger, the free extent of the factor that streams (both
   at a tie, half the time where it can be one), a multiple of 32,
   which the streams' layouts take: a kernel whose stream refuses its layout
   takes a core at any reuse, and core_fits names the products where a core
   comes before a stream. The sums are long enough that every target's
   stream would take them. *)
let factors_case =
  let open Gen in
  let taken = [ 32; 64; 2880 ] in
  let* gpu = of_list gpus in
  let* dtype = of_list [ Dtype.Bfloat16; Dtype.Float16 ] in
  let* decoded = pair bool bool in
  let* by_columns = bool in
  let* fewer =
    frequency
      [
        (1, of_list [ 17; 24; 31 ]);
        (1, constant 32);
        (1, of_list [ 8; 12; 16; 33; 40 ]);
      ]
  in
  let more = of_list (List.filter (fun e -> e > fewer) taken) in
  let* larger =
    if List.mem fewer taken then frequency [ (1, constant fewer); (1, more) ]
    else more
  in
  let* swap = bool in
  let+ depth = of_list [ 512; 1024; 2880 ] in
  let rows, outputs = if swap then (larger, fewer) else (fewer, larger) in
  { gpu; dtype; decoded; by_columns; rows; outputs; depth }




let core_fits_factors =
  prop
    "names the products of stored and decoded factors the heuristic takes a \
     core of"
    ~count:300
    ~examples:
      (* A tie of 32 rows, the codes first, on each GPU: 1 draw in 24. *)
      (List.map
         (fun gpu ->
           {
             gpu;
             dtype = Dtype.Bfloat16;
             decoded = (true, false);
             by_columns = false;
             rows = 32;
             outputs = 32;
             depth = 512;
           })
         gpus)
    (Gen.with_pp pp_factors factors_case)
    (fun c ->
      let ren = Lazy.force (snd c.gpu) in
      let s =
        K.v
          (factors ~dtype:c.dtype ~decoded:c.decoded ~by_columns:c.by_columns
             c.rows c.outputs c.depth)
          ren
      in
      K.convert_weak_to_global s;
      let o = Heuristic.hand_coded_optimizations s in
      let cored =
        List.exists (function Opt.Tc _ -> true | _ -> false) (K.applied_opts o)
      in
      let da, db = c.decoded in
      let between e = e > 16 && e <= 32 in
      cover "a core" cored;
      cover "no core" (not cored);
      cover "a tie of one decoded factor of 17 to 32"
        (c.rows = c.outputs && da <> db && between c.rows);
      cover "a tie of 17 to 32, the codes first"
        (c.rows = c.outputs && da && (not db) && between c.rows);
      cover "two decoded factors of 17 to 32"
        (da && db && between (min c.rows c.outputs));
      cover "one decoded factor, the fewer of 17 to 32"
        (da <> db && between (min c.rows c.outputs));
      equal bool cored
        (Heuristic.core_fits ren ~decoded:c.decoded ~dtype_in:c.dtype
           ~dtype_out:Dtype.Float32 ~rows:c.rows ~outputs:c.outputs
           ~block:c.depth))

(* [core_rows]

   The fewest rows a core takes along its [M]: the least multiple of [M]
   past the reuse at which a core comes first, 32, or 1 for a decoded
   operand, of a core of the operand's dtypes whose [N] and [K] pad the
   outputs and the block within the bound of core_fits. *)
let core_rows ?(ren = "cuda") ?(decoded = (false, false)) ?(outputs = 256)
    ?(block = 64) ?(dtype_in = Dtype.Bfloat16) ?(dtype_out = Dtype.Float32) ()
    =
  Heuristic.core_rows (renderer ren) ~decoded ~dtype_in ~dtype_out ~outputs
    ~block

let core_rows_cases =
  cases "names the fewest rows a core takes" ~id:fst
    [
      ("CUDA's 16-row tile", (core_rows (), Some 48));
      ("RDNA3's 16-row tile", (core_rows ~ren:"amd" (), Some 48));
      ("Metal's 8-row tile", (core_rows ~ren:"metal" (), Some 40));
      ("float16 into float32", (core_rows ~dtype_in:Dtype.Float16 (), Some 48));
      ("outputs at the reuse that streams", (core_rows ~outputs:32 (), None));
      ("outputs N pads within the bound", (core_rows ~outputs:36 (), Some 48));
      ("outputs N pads past the bound", (core_rows ~outputs:33 (), None));
      ("a block K pads past the bound", (core_rows ~block:17 (), None));
      ( "float32 operands without TF32 allowed",
        (core_rows ~dtype_in:Dtype.Float32 (), None) );
      ("the host has no core", (core_rows ~ren:"cpu" (), None));
      ( "CUDA's 16-row tile decoded",
        (core_rows ~decoded:(false, true) (), Some 16) );
      ( "Metal's 8-row tile decoded",
        (core_rows ~ren:"metal" ~decoded:(false, true) (), Some 8) );
      ( "decoded outputs of 32",
        (core_rows ~decoded:(false, true) ~outputs:32 (), Some 16) );
      ( "decoded outputs N pads past the bound",
        (core_rows ~decoded:(false, true) ~outputs:33 (), None) );
      ( "decoded outputs of 40",
        (core_rows ~decoded:(false, true) ~outputs:40 (), Some 16) );
      ( "decoded outputs of 24",
        (core_rows ~decoded:(false, true) ~outputs:24 (), Some 16) );
      ( "decoded rows over more outputs",
        (core_rows ~decoded:(true, false) (), Some 48) );
      ( "decoded rows over fewer outputs past 16",
        (core_rows ~decoded:(true, false) ~outputs:24 (), Some 32) );
      ( "decoded rows on Metal over outputs between its multiples",
        ( core_rows ~ren:"metal" ~decoded:(true, false) ~outputs:30 (),
          Some 32 ) );
      ("two decoded factors", (core_rows ~decoded:(true, true) (), Some 16));
    ]
    (fun (_, (actual, want)) -> equal (option int) want actual)

(* A core takes the rows core_rows names. *)
let core_rows_fit =
  let gen =
    let open Gen in
    let+ ren = of_list [ "cuda"; "amd"; "metal"; "cpu" ]
    and+ dtype_in = of_list [ Dtype.Bfloat16; Dtype.Float16; Dtype.Float32 ]
    and+ decoded = pair bool bool
    and+ outputs = of_list [ 8; 24; 32; 33; 40; 48; 256; 2880 ]
    and+ block = of_list [ 16; 17; 32; 2880 ] in
    (ren, dtype_in, decoded, outputs, block)
  in
  let pp ppf (ren, dt, decoded, outputs, block) =
    let fact d = if d then "decoded" else "stored" in
    Format.fprintf ppf "%s, %a, %s by %s, %d outputs, block %d" ren Dtype.pp dt
      (fact (fst decoded)) (fact (snd decoded)) outputs block
  in
  prop "names rows core_fits holds of" (Gen.with_pp pp gen)
    (fun (ren, dtype_in, decoded, outputs, block) ->
      let ren = renderer ren and dtype_out = Dtype.Float32 in
      match
        Heuristic.core_rows ren ~decoded ~dtype_in ~dtype_out ~outputs ~block
      with
      | None -> cover "no core" true
      | Some rows ->
          cover "a core" true;
          cover "a decoded operand's core" (fst decoded || snd decoded);
          satisfies ~claim:"rows core_fits takes" int
            (fun rows ->
              Heuristic.core_fits ren ~decoded ~dtype_in ~dtype_out ~rows
                ~outputs ~block)
            rows)

(* A maximum of 35 values beside a sum of 1501, each reduce closing an axis of
   its own and neither length a multiple of the group's threads, as whisper's
   timestamp rule sums 1501 exponentials beside the maximum of a split's 35
   partials: the group pads and splits the longer, which every thread would
   otherwise add whole, and leaves the shorter a loop. *)
let longest_padded =
  let kernel () =
    let open Ops.O in
    let param slot size =
      Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32
    in
    let out = param 0 1 and a = param 1 35 and b = param 2 1501 in
    let i = Ops.range ~axis_type:Weak (Ops.Int 35) [ 1 ]
    and j = Ops.range ~axis_type:Weak (Ops.Int 1501) [ 2 ] in
    let m = Ops.reduce (Ops.index a [ i ]) Max [ i ]
    and t = Ops.reduce (Ops.index b [ j ]) Add [ j ] in
    Ops.sink ~kernel:(Ops.kernel_info ())
      [ Ops.store (Ops.index out [ int 0 ]) (m + t) ]
  in
  test "a group pads the longest of the reduces' axes" (fun () ->
      let k = K.v (kernel ()) (Lazy.force sm_89) in
      K.convert_weak_to_global k;
      let o = Heuristic.hand_coded_optimizations k in
      let rest id =
        List.filter_map
          (fun r -> if Ops.axis_id r = [ id ] then Some (size r) else None)
          (K.rngs o)
      in
      equal ~msg:"the 35 stay a loop" (list bigint) [ Bigint.of_int 35 ] (rest 1);
      satisfies ~claim:"parts of the 1501, each shorter" (list bigint)
        (List.for_all (fun n -> Bigint.(lt n (of_int 1501))))
        (rest 2);
      equal ~msg:"grouped" int 1 (K.group_for_reduces o))

(* Rows *)

let sm_89 =
  Cstyle.without_compiler (Kernel_calls.target_of_string "CUDA:CUDA:sm_89")

(* [out[i, j] = x[i, j] * Σ_k x[i, k]²] over [m] rows of [n] float32, its row
   strided ([x[k, i]]) where [column], and its sink marked a row kernel where
   [marked]: a norm's sum of squares and its scaling of the row. *)
let norm ?(column = false) ?(marked = false) m n =
  let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 1 ]
  and k = Ops.range ~axis_type:Weak (Int n) [ 2 ] in
  let x = Shape.param ~shape:[ Int (m * n) ] 1 Float32
  and out = Shape.param ~shape:[ Int (m * n) ] 0 Float32 in
  let at a b = Ops.load (Ops.index x [ Ops.O.((a * Ops.int n) + b) ]) [] in
  let squares =
    let e = if column then at k i else at i k in
    Ops.reduce Ops.O.(e * e) Op.Add [ k ]
  in
  let out_at = Ops.index out [ Ops.O.((i * Ops.int n) + j) ] in
  Ops.sink
    ~kernel:(Ops.kernel_info ~row:marked ())
    [ Ops.end_ (Ops.store out_at Ops.O.(at i j * squares)) [ i; j ] ]

(* [out[i] = Σ_k x[i, k] + max_l x[i, l]]: two reductions of a row, neither
   reading the other, stored at the rows alone. *)
let sum_and_max m n =
  let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
  and k = Ops.range ~axis_type:Weak (Int n) [ 1 ]
  and l = Ops.range ~axis_type:Weak (Int n) [ 2 ] in
  let x = Shape.param ~shape:[ Int (m * n) ] 1 Float32
  and out = Shape.param ~shape:[ Int m ] 0 Float32 in
  let at r = Ops.load (Ops.index x [ Ops.O.((i * Ops.int n) + r) ]) [] in
  let v =
    Ops.O.(Ops.reduce (at k) Op.Add [ k ] + Ops.reduce (at l) Op.Max [ l ])
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) v) [ i ] ]

(* [out[i] = Σ_j key[j] * x[i, j] * Σ_k x[i, k]²], [key[j] = Σ_m y[m, j]] over
   [m] of 512: a product reading a row's norm, whose factor is a reduction of
   another extent. *)
let keyed_norm m n =
  let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 1 ]
  and k = Ops.range ~axis_type:Weak (Int n) [ 2 ]
  and l = Ops.range ~axis_type:Weak (Int 512) [ 3 ] in
  let x = Shape.param ~shape:[ Int (m * n) ] 1 Float32
  and y = Shape.param ~shape:[ Int (512 * n) ] 2 Float32
  and out = Shape.param ~shape:[ Int m ] 0 Float32 in
  let at a b = Ops.load (Ops.index x [ Ops.O.((a * Ops.int n) + b) ]) [] in
  let squares = Ops.reduce Ops.O.(at i k * at i k) Op.Add [ k ] in
  let key =
    Ops.reduce
      (Ops.load (Ops.index y [ Ops.O.((l * Ops.int n) + j) ]) [])
      Op.Add [ l ]
  in
  let v = Ops.reduce Ops.O.(key * at i j * squares) Op.Add [ j ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ i ]) v) [ i ] ]

(* The row layout {!Heuristic.row} finds for [sink]'s one store, as its threads
   and lanes. *)
let layout sink =
  let st =
    List.find (fun u -> Ops.op u = Store) (Ops.toposort ~calls:Skip sink)
  in
  let at = List.tl (Ops.src (Ops.nth st 0)) in
  Option.map
    (fun (r : Heuristic.row) -> (r.threads, r.lanes))
    (Heuristic.row (Heuristic.cores sm_89) at (Ops.nth st 1))

(* [norm] reading a stage of a value of workgroup memory: the stage's value is
   computed by another kernel, whose storage is not the row's. *)
let staged_local m n =
  let i = Ops.range ~axis_type:Weak (Int m) [ 0 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 1 ]
  and k = Ops.range ~axis_type:Weak (Int n) [ 2 ]
  and s = Ops.range ~axis_type:Weak (Int (m * n)) [ 3 ] in
  let tile = Shape.param ~addrspace:Local ~shape:[ Int (m * n) ] 1 Float32
  and out = Shape.param ~shape:[ Int (m * n) ] 0 Float32 in
  let staged =
    Ops.stage
      ~opts:{ device = None; addrspace = Global; keep = Removable }
      (Ops.load (Ops.index tile [ s ]) [])
      [ s ]
  in
  let at a b = Ops.index staged [ Ops.O.((a * Ops.int n) + b) ] in
  let squares = Ops.reduce Ops.O.(at i k * at i k) Op.Add [ k ] in
  let out_at = Ops.index out [ Ops.O.((i * Ops.int n) + j) ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store out_at Ops.O.(at i j * squares)) [ i; j ] ]

let rows =
  group "rows"
    [
      cases ~id:string_of_int
        "a row of n takes the fewest threads that hold at most 16 values each, \
         with lanes of 4 where 4 t divides n"
        [ 8; 2048; 2880; 8192 ] (fun n ->
          let want =
            match n with
            | 8 -> Some (1, 1)
            | 2048 -> Some (128, 4)
            | 2880 -> Some (192, 1)
            | _ -> None
          in
          equal (option (pair int int)) want (layout (norm 4 n)));
      test
        "a product reading a row's norm, whose factor reduces another extent, \
         is no row kernel" (fun () ->
          equal (option (pair int int)) None (layout (keyed_norm 4 2048)));
      test "a row read from a stage of workgroup memory takes the row layout"
        (fun () ->
          equal
            (option (pair int int))
            (Some (128, 4))
            (layout (staged_local 4 2048)));
      test "a row read along a column is no row kernel" (fun () ->
          equal (option (pair int int)) None (layout (norm ~column:true 4 2048)));
      test
        "reductions of a row stored at the rows alone, neither reading the \
         other, are no row kernel" (fun () ->
          equal (option (pair int int)) None (layout (sum_and_max 4 2048)));
      test "a marked row kernel takes its row layout" (fun () ->
          let k = K.v (norm ~marked:true 4 2048) sm_89 in
          K.convert_weak_to_global k;
          let k = Heuristic.hand_coded_optimizations k in
          let size a =
            match List.nth (K.full_shape k) a with Ops.Int n -> n | _ -> -1
          in
          equal (list int) [ 128 ]
            (List.map size (K.axes_of ~reduce:true k [ Local ])));
      test "apply_opts lays out a marked row kernel unsearched under a search"
        (fun () ->
          let k = K.v (norm ~marked:true 4 2048) sm_89 in
          K.convert_weak_to_global k;
          let want = K.applied_opts (Heuristic.hand_coded_optimizations k) in
          let ast =
            Postrange.apply_opts
              ~beam:(fun _ -> failwith "the kernel was searched")
              ~hand_coded:Heuristic.hand_coded_optimizations
              (norm ~marked:true 4 2048) sm_89
          in
          let got =
            match Ops.arg ast with
            | Kernel i -> i.applied_opts
            | _ -> fail "no kernel information"
          in
          equal (list (Testable.make ~pp:Opt.pp ~equal:Opt.equal)) want got);
      test
        "hand_coded_optimizations raises on a marked row kernel whose row no \
         layout fits" (fun () ->
          let k = K.v (norm ~marked:true 4 8192) sm_89 in
          K.convert_weak_to_global k;
          match Heuristic.hand_coded_optimizations k with
          | _ -> fail "the kernel was laid out"
          | exception Invalid_argument msg ->
              let why = "whose layout does not fit" in
              let n = String.length why in
              equal string why
                (String.sub msg
                   (max 0 (String.length msg - n))
                   (min n (String.length msg))));
    ]

(* A kernel over 1024 [i] with a store of each value of [values], a function of
   [a[i]]. *)
let stores values =
  let param slot = Shape.param ~shape:[ Ops.Int 1024 ] slot Dtype.Float32 in
  let i = Ops.range ~axis_type:Weak (Ops.Int 1024) [ 0 ] in
  let x = Ops.index (param 0) [ i ] in
  let store slot value =
    Ops.store (Ops.index (param (slot + 1)) [ i ]) (value x)
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.group (List.mapi store values)) [ i ] ]

(* 31 operations in 5 steps. *)
let wide c x =
  let rec total = function
    | [ t ] -> t
    | ts ->
        let half = List.length ts / 2 in
        Ops.O.(total (List.take half ts) + total (List.drop half ts))
  in
  let term k = Ops.O.(x * Ops.float ~dtype:Float32 (c +. float_of_int k)) in
  total (List.init 16 term)

(* [rows] by [columns] outputs of a row's value plus a column's, through [f].
   The columns are a loop of the kernel's own if [own]. *)
let crossed ?(f = Fun.id) ?(own = false) dt (rows, columns) =
  let i = Ops.range ~axis_type:Weak (Ops.Int rows) [ 0 ]
  and j =
    Ops.range ~axis_type:(if own then Loop else Weak) (Ops.Int columns) [ 1 ]
  in
  let param slot size = Shape.param ~shape:[ Ops.Int size ] slot dt in
  let x =
    Ops.O.(Ops.index (param 1 rows) [ i ] + Ops.index (param 2 columns) [ j ])
  in
  let out = Ops.index (param 0 (rows * columns)) in
  let at = Ops.O.((i * int columns) + j) in
  let store = Ops.store (out [ at ]) (f x) in
  let rows =
    if own then Ops.end_ (Ops.end_ store [ j ]) [ i ]
    else Ops.end_ store [ i; j ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ()) [ rows ]

(* Four registers hold 128 bytes on x86-64 and on a riscv64 of 256 bits, and 64
   on arm64: a map takes its columns whole where they hold a row, and as many
   rows as fit beside it. One of many operations a step has one register's. A
   row that they do not hold, or of 17, past a split's 16, is cut, which is no
   split. *)
let short_axes =
  let x86 = "CPU:X86:x86_64,x86-64-v3" in
  let arm64 = "CPU:ARM64:arm64,generic" in
  let riscv64 = "CPU:RISCV64:riscv64,rv64gc,v,zvl256b" in
  cases
    "a host's short output axis is upcast whole, and the next fills the lanes"
    ~id:(fun (t, f, dt, (rows, columns), _) ->
      Format.asprintf "%d by %d %a%s on %s" rows columns Dtype.pp dt
        (if Option.is_none f then "" else " of many operations")
        t)
    [
      (x86, None, Dtype.Float32, (7, 3), [ (1, 3); (0, 7) ]);
      (x86, None, Float32, (5, 5), [ (1, 5); (0, 5) ]);
      (x86, None, Float32, (7, 7), [ (1, 7) ]);
      (x86, None, Float32, (64, 7), [ (1, 7); (0, 4) ]);
      (x86, None, Float32, (64, 8), [ (1, 8); (0, 4) ]);
      (x86, None, Float32, (64, 12), [ (1, 12); (0, 2) ]);
      (x86, None, Float32, (64, 13), [ (1, 13); (0, 2) ]);
      (x86, None, Float32, (64, 17), []);
      (x86, None, Float64, (3, 3), [ (1, 3); (0, 3) ]);
      (x86, None, Float64, (64, 7), [ (1, 7); (0, 2) ]);
      (x86, Some (wide 1.), Float32, (64, 7), [ (1, 7) ]);
      (arm64, None, Float32, (64, 3), [ (1, 3); (0, 4) ]);
      (arm64, None, Float32, (64, 7), [ (1, 7); (0, 2) ]);
      (arm64, None, Float64, (64, 7), [ (1, 7) ]);
      (arm64, Some (wide 1.), Float32, (64, 7), []);
      (riscv64, None, Float32, (64, 7), [ (1, 7); (0, 4) ]);
      (riscv64, None, Float64, (64, 7), [ (1, 7); (0, 2) ]);
    ]
    (fun (t, f, dt, shape, expected) ->
      equal (list (pair int int)) expected (upcasts_on t (crossed ?f dt shape)))

(* [columns] values stored at each of 100 steps, a loop of the kernel's own,
   from those of the last. *)
let state columns =
  let j = Ops.range ~axis_type:Weak (Ops.Int columns) [ 0 ]
  and s = Ops.range ~axis_type:Loop (Ops.Int 100) [ 1 ] in
  let values = Shape.param ~shape:[ Ops.Int (101 * columns) ] 0 Dtype.Float32 in
  let at step = Ops.index values [ Ops.O.((step * int columns) + j) ] in
  let store =
    Ops.O.(Ops.store (at (s + int 1)) (at s * Ops.float ~dtype:Float32 0.5))
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.end_ store [ j ]) [ s ] ]

(* [columns] values stored, then 1027 of a loop of the kernel's own that reads
   none of them. *)
let apart columns =
  let store axis_type size id slot =
    let r = Ops.range ~axis_type (Ops.Int size) [ id ] in
    let at slot =
      Ops.index (Shape.param ~shape:[ Ops.Int size ] slot Dtype.Float32) [ r ]
    in
    let source = at (slot + 1) in
    let value = Ops.O.(source * Ops.float ~dtype:Float32 0.5) in
    Ops.end_ (Ops.store (at slot) value) [ r ]
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ store Weak columns 0 0; store Loop 1027 1 2 ]

(* A loop that only stores takes vectors itself, if it has their trips, and
   lanes around it would stop them. No vector takes the steps of a state. *)
let beside_loops =
  let own = crossed ~own:true Dtype.Float32 in
  cases "a host's short axis is upcast whole but around a loop of vectors"
    ~id:(fun (name, _, _) -> name)
    [
      ("3 rows, each a loop of 1027", own (3, 1027), []);
      ("3 rows, each a loop of 5", own (3, 5), [ (0, 3) ]);
      ("7 columns before a loop of 1027", apart 7, [ (0, 7) ]);
      ("a state of 7 in a loop", state 7, [ (0, 7) ]);
      ( "7 columns beside a masked axis",
        gated (3, 1, 7) (fun i _ _ _ -> Ops.O.(i < int 2)),
        [ (0, 0); (0, 7) ] );
    ]
    (fun (_, k, expected) ->
      equal
        (list (pair int int))
        expected
        (upcasts_on ~pinned:true "CPU:X86:x86_64,x86-64-v3" k))

(* 8 operations in 8 steps. *)
let chain x =
  List.fold_left
    (fun t k -> Ops.O.(t * Ops.float ~dtype:Float32 (1.5 +. float_of_int k)))
    x (List.init 8 Fun.id)

let lanes_of_stores =
  cases "the lanes of a kernel without a reduce whose values hold"
    ~id:(fun (name, _, _) -> name)
    [
      ("6 operations a step", [ wide 1.5 ], 1);
      ("6 and 6", [ wide 1.5; wide 2.5 ], 1);
      ("1", [ chain ], 16);
      ("6, 6 and 1", [ wide 1.5; wide 2.5; chain ], 16);
      ("6 and a copy", [ wide 1.5; Fun.id ], 1);
    ]
    (fun (_, values, lanes) ->
      equal int lanes (output_lanes (optimized (stores values) (16, 32))))

let () =
  exit
    (Windtrap.run "Tolk.Heuristic"
       [
         group "hand_coded_optimizations"
           [
             table;
             named;
             leaves_its_argument;
             keeps_kernel_writes;
             empty_range;
             range_types;
             typed_kernels;
           ];
         rows;
         group "streaming"
           [
             no_shared;
             streams_no_call;
             lanes_no_call;
             one_trip_product;
             applies;
             per_byte_order;
             recorded_order;
             passes_or_core;
             passes_unstaged;
             relu_product;
             loads_once_a_tile;
             rows_take_simd;
             coalesces;
             unrolls_in_flight;
             rows_in_flight;
             rows_split;
             rows_split_cases;
             contraction_by_bytes;
             core_on_contraction;
             loads_together;
             columns_split;
             columns_pad;
             within_block;
           ];
         group "tensor cores"
           [
             padded_cores;
             one_tile_of_n;
             group "the tensor core's floor" [ floored; metal_floor ];
             partial_trips;
             affine_staged;
             untiled_loads;
             prefill_unstaged;
             grouped_tiles;
             warps_within_runs;
             decode_bound;
             decoded_cores;
             decoded_writes;
           ];
         group "the general rules"
           [
             lanes_within_registers;
             lanes_filling_the_device;
             chunks_whole;
             shares_unrolled;
             whole_groups;
             few_inside;
             long_padded;
             masked_axes;
             short_axes;
             beside_loops;
             mapped_within_registers;
             mapped_short;
             starved;
             widths;
             fastest_threads_coalesce;
             across_threads;
             longest_padded;
             maps_four_first;
             blocks;
             units_keep_order;
             staged_keep_order;
             along_reduce_threads;
             short_reduce;
             staged_products;
             batched_heads;
             padded_upcast;
             innermost_first;
             no_threads_beside_call;
           ];
         group "the host"
           [
             group "the host's decodes"
               [
                 host_decode_cases;
                 host_rows_padded;
                 unbudgeted_decodes;
                 routed_rows;
                 host_decodes_monotone;
               ];
             group "the host's budget"
               [ budget; more_registers; doubles; tile_outputs_bound ];
             group "the host's lanes"
               [
                 lane_cases;
                 lanes_of_stores;
                 conversion_cases;
                 runs_unroll;
                 sums_unroll;
                 conversions_bounded;
                 iterations_bounded;
                 room_for_unroll;
                 room_past_32;
                 contraction_unrolls;
                 contraction_whole;
                 unbudgeted_unroll;
                 remainder_tiles;
                 vectors_bounded;
                 sibling_sums;
               ];
           ];
         cores_cases;
         group "core_fits"
           [ core_fits_cases; core_fits_decoded; core_fits_factors ];
         group "core_rows" [ core_rows_cases; core_rows_fit ];
         tile_rows_cases;
         tile_outputs_cases;
         copy_entries_cases;
         group "held_registers" [ held_cases; held_apart ];
         live_registers;
         group "row kernels after pm_load_collapse"
           [
             test
               "a row kernel with a comparison reduction cut at turns keeps \
                its row layout" (fun () ->
                 let open Ops in
                 let p0 = Shape.param ~shape:[ Int 1344 ] 0 Dtype.Float32 in
                 let p1 = Shape.param ~shape:[ Int 7 ] 1 Dtype.Int64 in
                 let p2 = Shape.param ~shape:[ Int 1344 ] 2 Dtype.Float32 in
                 let p3 = Shape.param ~shape:[ Int 448 ] 3 Dtype.Float32 in
                 let r5 = range ~axis_type:Weak (Int 64) [ 3 ] in
                 let r1 = range ~axis_type:Weak (Int 7) [ 4 ] in
                 let r3 = range ~axis_type:Weak (Int 3) [ 5 ] in
                 let idx1 = index p1 [ r1 ] in
                 let g =
                   cast
                     (alu idx1 Op.Max [ int ~dtype:Dtype.Int64 0 ])
                     Dtype.Weak_int
                 in
                 let r22 = range ~axis_type:Weak (Int 3) [ 0 ] in
                 let v22 = index p2 [ O.((g * int 3) + (r5 * int 21) + r22) ] in
                 let red1 = reduce O.(v22 * v22) Op.Add [ r22 ] in
                 let v3 = index p2 [ O.((g * int 3) + (r5 * int 21) + r3) ] in
                 let b3 = index p3 [ O.((r5 * int 7) + r1) ] in
                 let r65 = range ~axis_type:Weak (Int 3) [ 1 ] in
                 let v65 =
                   where
                     (alu r65 Op.Cmpeq [ int 0 ])
                     b3
                     (float ~dtype:Dtype.Float32 2.0)
                 in
                 let red2 = reduce O.(v65 * v65) Op.Add [ r65 ] in
                 let r168 = range ~axis_type:Weak (Int 3) [ 2 ] in
                 let v168 =
                   where
                     (alu red2 Op.Cmplt [ float ~dtype:Dtype.Float32 1.0 ])
                     (where
                        (alu r168 Op.Cmplt [ int 1 ])
                        b3
                        (float ~dtype:Dtype.Float32 0.0))
                     b3
                 in
                 let red3 = reduce O.(v168 * v168) Op.Add [ r168 ] in
                 let out =
                   where
                     (alu (float ~dtype:Dtype.Float32 0.5) Op.Cmplt [ red1 ])
                     (alu v3 Op.Fdiv [ red1 ])
                     (alu
                        (where
                           (alu r3 Op.Cmplt [ int 1 ])
                           b3
                           (float ~dtype:Dtype.Float32 0.0))
                        Op.Fdiv [ red3 ])
                 in
                 let st =
                   store (index p0 [ O.((r1 * int 3) + r3 + (r5 * int 21)) ]) out
                 in
                 let ast =
                   sink ~kernel:(kernel_info ~row:true ())
                     [ end_ st [ r5; r1; r3 ] ]
                 in
                 let ren = renderer "amd" in
                 let c = Heuristic.cores ren in
                 is_true (Option.is_some (Heuristic.kernel_row c ast));
                 let prep = Codegen.prepared ast in
                 is_true (Option.is_some (Heuristic.kernel_row c prep));
                 ignore
                   (Postrange.apply_opts
                      ~hand_coded:Heuristic.hand_coded_optimizations prep ren));
             test
               "a row kernel whose dependent reduction collapses clears its \
                row mark" (fun () ->
                 let open Ops in
                 let p0 = Shape.param ~shape:[ Int 448 ] 0 Dtype.Float32 in
                 let p1 = Shape.param ~shape:[ Int 1344 ] 1 Dtype.Float32 in
                 let p2 = Shape.param ~shape:[ Int 448 ] 2 Dtype.Float32 in
                 let r5 = range ~axis_type:Weak (Int 64) [ 2 ] in
                 let r1 = range ~axis_type:Weak (Int 7) [ 3 ] in
                 let r0 = range ~axis_type:Weak (Int 3) [ 0 ] in
                 let v0 = index p1 [ O.((r5 * int 21) + (r1 * int 3) + r0) ] in
                 let red1 = reduce O.(v0 * v0) Op.Add [ r0 ] in
                 let b = index p2 [ O.((r5 * int 7) + r1) ] in
                 let r2 = range ~axis_type:Weak (Int 3) [ 1 ] in
                 let v2 = where (alu r2 Op.Cmpeq [ int 0 ]) red1 b in
                 let red2 = reduce v2 Op.Add [ r2 ] in
                 let st = store (index p0 [ O.((r5 * int 7) + r1) ]) red2 in
                 let ast =
                   sink ~kernel:(kernel_info ~row:true ()) [ end_ st [ r5; r1 ] ]
                 in
                 let ren = renderer "amd" in
                 let c = Heuristic.cores ren in
                 is_true (Option.is_some (Heuristic.kernel_row c ast));
                 let prep = Codegen.prepared ast in
                 let row_after =
                   match arg prep with Kernel k -> k.row | _ -> true
                 in
                 is_false row_after;
                 ignore
                   (Postrange.apply_opts
                      ~hand_coded:Heuristic.hand_coded_optimizations prep ren));
           ];
       ])
