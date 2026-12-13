(* Stage benchmarks of tolk's compiler. Each program, a graph recorded from
   tinygrad as prepare_rangeify receives it, is timed one stage at a time: a
   case's setup runs the stages before it, and the case runs its stage alone, so
   a regression shows in the stage that has it. The stages, in order: [prepare]
   makes the tensor graph a prepared graph, [kernel_graph] a kernel graph,
   [schedule] a linear of calls, [codegen] each kernel a lowered sink,
   [linearize] each lowered sink instructions, and [render] each kernel's
   program C source. [warm] is what a later process runs instead of them all: it
   reads the schedule and each kernel's program back from the disk cache.

   Kernels are lowered and rendered for the CPU's C renderer, on a fixed
   architecture, so every machine times the same work. Nothing is compiled.

   [search/linearize] times a beam search's lowering of a candidate up to its
   instructions, which every candidate pays, for the kernels of [lorenz] on a
   CUDA renderer, and [search/actions] its making of the candidates one action
   makes of a kernel, which a round pays for each kernel of its beam; without
   NVRTC, which the renderer's compiler needs, they are left out.
   [search/beam] times a whole search on the host, its candidates compiled,
   over rounds a timing of their optimisations alone fixes.

   [lorenz] runs the kernels of lorenz_simple's step (sofo-raven's tangent step)
   on the host where the hand-coded optimisations lost most to a beam search,
   each compiled with the optimisations the search chose for it ([searched]) and
   with the hand-coded ones ([heuristic]). No public call applies chosen
   optimisations to a kernel, so these run through tolk's engine.

   [outputs] builds and schedules a program of 2000 outputs of one element,
   each reading an earlier one: its cost is linear in the outputs.

   [writes] schedules a program of assignments into runs of storage and of
   its states, as the launch law draws them.

   [walks] times a walk of a small graph that exists already: the cost of a
   walk's setup, which every pass over a graph pays.

   [chains] orders a kernel of one chain of 10,000 operations, whose steps tie
   in the linear order all down the chain, and renders a flat sum of 8,000
   loads, written as several functions: their costs grow with the chain, not
   its square.

   [host] runs, on the host, kernels whose lanes the host's register budget and
   vector width decide, each with the hand-coded optimisations.

   [gpt_oss] runs, on the first CUDA GPU, kernels of gpt-oss-20b's step at
   bfloat16 as rune compiles them, with the hand-coded optimisations: a decode
   step's attention values, 64 by 64 outputs summed over 1024 cache slots, and
   a prefill's router, 512 tokens by 32 experts summed over 2880. Each takes a
   tensor core that leaves few workgroups. Without a CUDA GPU the group is
   empty.

   [contract] runs, on the first CUDA GPU, dense contractions as rune compiles
   them, with the hand-coded optimisations, each summed in float32: products
   of bfloat16 on tensor cores, of float32 in registers, alone or plus a bias
   that their batches or heads do not read, and of 16 bfloat16 rows by a
   matrix of 2880 rows of 64 columns, streamed along its columns.
   Without a CUDA GPU the group is empty.

   [stream-nv] runs two stream rows on the first GPU NVIDIA's kernel driver
   holds, through rig's own driver, NV, which sets for its kernels what CUDA
   sets: [dense-bf16-32] reads a few bytes of each of many rows a trip, and
   takes 0.62 times its time when a miss in the L2 fetches 128 bytes from
   memory rather than 32; [mxfp4-512] stages its tensor cores' operands in
   shared memory, and takes 0.92 times its time when the multiprocessors run
   it in their largest shared memory configuration rather than in one that
   holds one of its blocks. Without such a GPU the group is empty.

   [gated] runs, on the first CUDA GPU, a 2048-cubed bfloat16 product stored
   only where its block of 128 rows is flagged, with 5 of its 16 blocks off and
   with every block on: a block flagged off skips its loop. Without a CUDA GPU
   the group is empty.

   [launch] runs assemblies whose pieces' stores, of one state, run as one
   launch, on the host and on the first CUDA GPU: 64 alike pieces of 64 rows
   of [2^x], and 16 products of a [64; 1024] matrix and a vector, each piece
   a reduce. [launch/cuda/compile-256] runs NVRTC, past its cache, on the
   source of the program that 256 alike such pieces run as, alike launches
   of CUDA's most members. [launch/lower-256] lowers, for the host, the launch of 256
   alike pieces up to its instructions, the compile work that grows with the
   pieces. *)

open Tolk

let target =
  {
    Helpers.Target.device = "CPU";
    renderer = "CLANG";
    arch = "x86_64,x86-64";
    interface = "";
    indices = "";
  }

let renderer =
  Renderer.with_compiler (Renderer.Compiler.v Fun.id) (Cstyle.clang target)

let graph name = Graph.of_string (List.assoc name Programs.all)
let prepared name = Prepare.prepare_rangeify (graph name)
let kernel_graph name =
  Rangeify.get_kernel_graph ~cores:Cores.host (prepared name)

let schedule name = Schedule.create_schedule (Own []) (kernel_graph name)

(* The kernels of a schedule: the bodies of its calls, in loops or not, that are
   kernels rather than copies. *)
let kernels name =
  List.filter_map
    (fun entry ->
      let call = if Ops.op entry = End then Ops.nth entry 0 else entry in
      let body = Ops.body call in
      match Ops.arg body with Kernel _ -> Some body | _ -> None)
    (Ops.src (schedule name))

let lower k =
  let optimize =
    match Ops.arg k with Kernel { optimized; _ } -> not optimized | _ -> true
  in
  Codegen.full_rewrite_to_sink ~optimize k renderer

let linearize sink =
  Codegen.line_rewrite
    (Linearizer.linearize sink)
    Codegen.pm_linearize_cleanups ()

(* The instructions each kernel's program renders. *)
let instructions name =
  List.map
    (fun k -> Ops.src (Ops.nth (Codegen.linearize k renderer) 1))
    (kernels name)

(* The keys under which [name]'s schedule and programs are put in the disk
   cache's table "bench", for [warm] to read back. *)
let kept name =
  let linear = schedule name in
  let graphs =
    linear :: List.map (fun k -> Codegen.to_program k renderer) (kernels name)
  in
  List.mapi
    (fun i g ->
      let key = Printf.sprintf "%s %d" name i in
      Helpers.Diskcache.put ~table:"bench" key (Graph.to_string g);
      key)
    graphs

let warm keys =
  List.map
    (fun key ->
      Graph.cached ~table:"bench" ~key
        ~valid:(fun _ -> true)
        (fun () -> failwith ("bench: no entry " ^ key)))
    keys

(* A stage whose allocation the collector decides is two cases: its time, and
   [<stage>-fresh], its words with a full collection before each call, apart
   so that the time does not count the collection. Finding a node that still
   exists allocates little and building one much, so a stage that builds nodes
   allocates according to which nodes of earlier calls the collector has not
   yet reclaimed; the arrays a walk over a graph takes are held weakly too, and
   made anew once collected. After a full collection every call builds its
   nodes and arrays anew, but a shard of the table of nodes is still rebuilt
   as it fills, at a point that the nodes' ids, through their hashes, and the
   slots of earlier calls' collected nodes decide. Calls of one trial differ by
   up to 4.4% (cumsum/prepare) and calls of one process by up to 5.0%
   (attention/codegen), which [fresh_spread] holds, and thumper may record a
   count as exact in one run and sampled in the next. A table whose rebuilds depend on neither would cost
   the compiler more than the exact count is worth. *)
let timed = [ Thumper.Metric.wall_time ]
let fresh_spread = 0.05

let staged ~setup name f =
  [
    Thumper.bench_with_setup ~metrics:timed ~setup name f;
    Thumper.bench_with_setup
      ~metrics:[ Thumper.Metric.alloc_words ]
      ~budgets:[ Thumper.Budget.no_more_alloc_than fresh_spread ]
      ~setup (name ^ "-fresh")
      (fun x ->
        Gc.full_major ();
        f x);
  ]

let program name =
  let bench = Thumper.bench_with_setup in
  Thumper.group name
    (List.concat
       [
         staged
           ~setup:(fun () -> graph name)
           "prepare" Prepare.prepare_rangeify;
         staged
           ~setup:(fun () -> prepared name)
           "kernel_graph"
           (Rangeify.get_kernel_graph ~cores:Cores.host);
         [
           bench
             ~setup:(fun () -> kernel_graph name)
             "schedule"
             (Schedule.create_schedule (Own []));
         ];
         staged ~setup:(fun () -> kernels name) "codegen" (List.map lower);
         [
           bench
             ~setup:(fun () -> List.map lower (kernels name))
             "linearize" (List.map linearize);
           bench
             ~setup:(fun () -> instructions name)
             "render" (List.map renderer.render);
           bench ~setup:(fun () -> kept name) "warm" warm;
         ];
       ])

(* Lorenz kernels *)

(* An element of a buffer a timed kernel reads, at an index of a buffer of a
   length: a small float, a small integer. Uninitialised memory would time NaN
   and subnormal arithmetic. *)
let element dt (_ : int) i : Dtype.value =
  if Dtype.is_float dt then `Float (Float.of_int ((i mod 7) - 3) *. 0.25)
  else if Dtype.is_bool dt then `Bool (i mod 2 = 0)
  else `Int (Bigint.of_int (i mod 7))

(* The buffer of [d] of [n] values of [dt] that [element] gives, from the
   type, the length and the index. *)
let values element d dt n = Run.buffer d dt (Array.init n (element dt n))

(* [sink] compiled for [d], and a run of it on buffers [scratch d dt n] makes
   for each parameter of [n] values of [dt], which returns once the run's
   writes are done. *)
let compiled ~scratch d sink =
  let device = (Tolk_engine.target d).device in
  let prg = Codegen.to_program sink (Tolk_engine.renderer d) in
  let params =
    List.filter
      (fun u -> Ops.addrspace u <> Some Dtype.Alu)
      (Shape.kernel_params prg)
  in
  let scratch u = Some (scratch d (Ops.dtype u) (Shape.max_numel u)) in
  let arg u =
    let slot = match Ops.arg u with Param p -> p.slot | _ -> assert false in
    Shape.param
      ~shape:[ Int (Shape.max_numel u) ]
      ~device slot (Ops.dtype u)
  in
  let s =
    Tolk_engine.link_call
      ~devices:(fun _ -> d)
      (Ops.call prg (List.map arg params))
  and buffers = Array.of_list (List.map scratch params) in
  fun () ->
    Tolk_engine.run s buffers;
    for i = 0 to Array.length buffers - 1 do
      match buffers.(i) with Some b -> Rig.Buffer.wait b Read | None -> ()
    done

(* The kernel graph [text] with the optimisations it asks for, or with the
   hand-coded ones when [heuristic]. *)
let lorenz_kernel ~heuristic text =
  let k = Graph.of_string text in
  match Ops.arg k with
  | Ops.Kernel info when heuristic ->
      Ops.replace k ~arg:(Kernel { info with opts_to_apply = None })
  | _ -> k

let lorenz =
  let case text heuristic name =
    Thumper.bench_with_setup
      ~setup:(fun () ->
        compiled ~scratch:(values element) Rig.host (lorenz_kernel ~heuristic text))
      name
      (fun run -> run ())
  in
  Thumper.group "lorenz"
    (List.map
       (fun (kernel, text) ->
         Thumper.group kernel
           [ case text false "searched"; case text true "heuristic" ])
       Lorenz.all)

(* Host kernels *)

let host =
  Thumper.group "host"
    (List.map
       (fun (kernel, text) ->
         Thumper.group kernel
           [
             Thumper.bench_with_setup
               ~setup:(fun () ->
                 compiled ~scratch:(values element) Rig.host
                   (lorenz_kernel ~heuristic:true text))
               "heuristic"
               (fun run -> run ());
           ])
       Host_kernels.all)

(* gpt-oss kernels *)

(* An element of a buffer a gpt-oss kernel reads: a small float, the position
   of a decode step in the middle of a cache of 1024 slots for a one-element
   integer buffer, and the slot itself for the table of a cache's slots, whose
   reads the position masks past it. *)
let position = 512

let cache_element dt n i : Dtype.value =
  if Dtype.is_int dt then `Int (Bigint.of_int (if n = 1 then position else i))
  else element dt n i

(* Whether CUDA's first GPU opens, asked of a forked child: the workers forked
   to isolate the cases open it as that child did. *)
let cuda_opens () = Result.is_ok (Rig_gpus.opens "CUDA")

let cuda () = Result.error_to_failure (Rig_gpus.open_ "CUDA")

(* Only the time is measured: a GPU buffer's release allocates when the
   collector finalises it, so a call's count depends on the collection's
   phase. *)
let gpt_oss () =
  let case (kernel, text) =
    Thumper.bench_with_setup
      ~setup:(fun () ->
        compiled ~scratch:(values cache_element) (cuda ()) (Graph.of_string text))
      kernel
      (fun run -> run ())
  in
  Thumper.group "gpt_oss"
    ~metrics:[ Thumper.Metric.wall_time ]
    (if cuda_opens () then List.map case Gpt_oss_kernels.all else [])

(* Streamed contractions *)

(* A large buffer is filled with one byte, a small normal number in every
   float type and a code of every quantised format: filling hundreds of
   megabytes element by element would take longer than the run. So is a
   buffer of bytes, a quantised format's codes or scales. An integer
   buffer, an index or a position, is small and takes [cache_element]'s
   values. *)
let large = 1 lsl 20

let filled d dt n =
  if n < large && Dtype.itemsize dt > 1 then
    Run.buffer d dt (Array.init n (cache_element dt n))
  else
    let b = Rig.Buffer.create d (n * Dtype.itemsize dt) in
    Rig.Buffer.fill b '\x3e';
    b

(* The rows of a group of recorded kernels: each a call's kernels, recorded as
   [row.i], run in the order of [i]. *)
let rows_of all =
  let row (name, _) = String.sub name 0 (String.index name '.') in
  let kernels = List.sort compare all in
  List.map
    (fun r -> (r, List.map snd (List.filter (fun k -> row k = r) kernels)))
    (List.sort_uniq String.compare (List.map row kernels))

(* The rows whose calls read their operands from memory, as a model's weights
   come, read once a step: each call runs the next of several copies of the
   row's buffers, which together hold at least twice the device's last-level
   cache, so that a copy's last call has left the cache by its next. *)
let cold =
  [ "key-projection-64"; "mxfp4-64"; "mxfp4-512"; "q8_0-core-64"; "q8_0-512" ]

let gpu_rows ?(gpu = "CUDA") name all =
  let case (row, kernels) =
    Thumper.bench_with_setup
      ~setup:(fun () ->
        let d = Result.error_to_failure (Rig_gpus.open_ gpu) in
        let bytes = ref 0 in
        let scratch d dt n =
          bytes := !bytes + (n * Dtype.itemsize dt);
          filled d dt n
        in
        let copy () =
          List.map
            (fun text -> compiled ~scratch d (Graph.of_string text))
            kernels
        in
        let first = copy () in
        let copies =
          match Rig.cache_bytes d with
          | Some cache when List.mem row cold -> 1 + (2 * cache / !bytes)
          | _ -> 1
        in
        let runs =
          Array.init copies (fun i -> if i = 0 then first else copy ())
        in
        let next = ref 0 in
        fun () ->
          List.iter (fun run -> run ()) runs.(!next);
          next := (!next + 1) mod copies)
      row
      (fun call -> call ())
  in
  Thumper.group name
    ~metrics:[ Thumper.Metric.wall_time ]
    (if Result.is_ok (Rig_gpus.opens gpu) then List.map case (rows_of all)
     else [])

let stream () = gpu_rows "stream" Stream_kernels.all

let stream_nv () =
  let rows = [ "dense-bf16-32."; "mxfp4-512." ] in
  let kept (name, _) =
    List.exists (fun prefix -> String.starts_with ~prefix name) rows
  in
  gpu_rows ~gpu:"NV" "stream-nv" (List.filter kept Stream_kernels.all)

(* Contractions on tensor cores and in registers *)

let contract () = gpu_rows "contract" Contract_kernels.all

(* Gated contractions *)

(* [out[i, j] = Σ_k a[i, k] b[k, j]] of [n]-square bfloat16 operands summed in
   float32, stored only where [i]'s block of 128 rows is flagged, as a routed
   product's blocks of padding hold no value: a block a staged core's workgroup
   takes whole. *)
let gated_product n =
  let open Ops.O in
  let param slot size dt = Shape.param ~shape:[ Int size ] slot dt in
  let out = param 0 Stdlib.(n * n) Float32
  and a = param 1 Stdlib.(n * n) Bfloat16
  and b = param 2 Stdlib.(n * n) Bfloat16
  and fl = param 3 Stdlib.(n / 128) Int32 in
  let i = Ops.range ~axis_type:Weak (Int n) [ 1 ]
  and j = Ops.range ~axis_type:Weak (Int n) [ 2 ] in
  let k = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let ld x at = Ops.cast (Ops.index x [ at ]) Float32 in
  let sum =
    Ops.reduce (ld a ((i * int n) + k) * ld b ((k * int n) + j)) Add [ k ]
  in
  let flag = Ops.index fl [ i // int 128 ] in
  let v =
    Ops.where
      (flag <> Ops.int ~dtype:Int32 0)
      sum
      (Shape.const_like sum `Invalid)
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index out [ (i * int n) + j ]) v) [ i; j ] ]

(* The gated product of 2048 with [off] of its 16 blocks flagged off, spread
   over the rows, with the hand-coded optimisations. *)
let gated () =
  let n = 2048 in
  let blocks = n / 128 in
  let flags off =
    Array.init blocks (fun b ->
        `Int (Bigint.of_int (if b * off mod blocks < off then 0 else 1)))
  in
  let case (row, off) =
    Thumper.bench_with_setup
      ~setup:(fun () ->
        let scratch d dt size =
          if Dtype.equal dt Int32 then Run.buffer d dt (flags off)
          else filled d dt size
        in
        compiled ~scratch (cuda ()) (gated_product n))
      row
      (fun run -> run ())
  in
  Thumper.group "gated"
    ~metrics:[ Thumper.Metric.wall_time ]
    (if cuda_opens () then
       List.map case
         [ ("bf16-2048-5-of-16-blocks-off", 5); ("bf16-2048-all-on", 0) ]
     else [])

(* Searches *)

(* A search's candidates of a lorenz kernel, lowered for a CUDA renderer that
   compiles nothing: the kernel as the search is handed it, with the
   optimisations the search chose dropped, and the first [linearized] of the
   kernels one action makes of it, each optimised as a candidate is. *)
let linearized = 8

let cuda_renderer =
  Cstyle.without_compiler
    { target with device = "CUDA"; renderer = "CUDA"; arch = "sm_89" }

(* The scheduler of a lorenz kernel that a search is handed. A kernel that
   reaches no search never calls the hook, and fails here by name. *)
let handed cuda_renderer kernel text =
  let k = Graph.of_string text in
  let k =
    match Ops.arg k with
    | Ops.Kernel info ->
        Ops.replace k ~arg:(Kernel { info with opts_to_apply = None; beam = 1 })
    | _ -> k
  in
  let handed = ref None in
  let search ~samples:_ _ s =
    handed := Some (Postrange.Scheduler.copy s);
    s
  in
  ignore
    (Codegen.full_rewrite_to_sink ~beam:search ~samples:{ args = []; vars = [] }
       k cuda_renderer);
  match !handed with
  | Some s -> s
  | None -> failwith ("bench: no search is handed " ^ kernel)

let candidates cuda_renderer kernel text =
  Search.get_kernel_actions (handed cuda_renderer kernel text)
  |> List.filteri (fun i _ -> i < linearized)
  |> List.map (fun (_, c) ->
      Postrange.Scheduler.get_optimized_ast ~name_override:"test" c)

(* Only the time is measured: what a lowering allocates depends on the
   collector, as [staged] says, and [<program>/codegen-fresh] counts the words
   of lowerings. *)
let linearize_candidates cuda_renderer =
  Thumper.group "linearize" ~metrics:timed
    (List.map
       (fun (kernel, text) ->
         Thumper.bench_with_setup
           ~setup:(fun () -> candidates cuda_renderer kernel text)
           kernel
           (List.map (fun ast -> Codegen.linearize ast cuda_renderer)))
       Lorenz.all)

let kernel_actions cuda_renderer =
  Thumper.group "actions"
    ~metrics:[ Thumper.Metric.wall_time ]
    (List.map
       (fun (kernel, text) ->
         Thumper.bench_with_setup
           ~setup:(fun () -> handed cuda_renderer kernel text)
           kernel
           (fun s -> Search.get_kernel_actions s))
       Lorenz.all)

(* A whole search of width 1 of lorenz's r_32_3_2_4_3_400 on the host, its
   candidates compiled by Clang with no compile cache, and timed by a function
   of their optimisations alone, so that every run compiles the same
   candidates over the same rounds. BEAM_UOPS_MAX at [searched_cap] drops its
   two largest candidates, of 954 and 1,048 instructions, before they compile:
   at the default 3000, no lorenz kernel's search drops one. *)
let host_renderer = Cstyle.clang target

let applied prg =
  match Ops.arg (Ops.nth prg 0) with
  | Ops.Kernel info -> info.applied_opts
  | _ -> []

(* A program of more optimisations is faster, ties broken by a hash of them:
   each round goes on to a kernel of one more, until a round's candidates are
   all dropped. *)
let opts_time ~vars:_ prg =
  let opts = applied prg in
  let tie = Float.of_int (Hashtbl.hash opts mod 1000) /. 1e4 in
  1e-3 /. (Float.of_int (1 + List.length opts) +. tie)

let searched = "r_32_3_2_4_3_400"
let searched_cap = 800

let searches =
  Thumper.group "beam"
    ~metrics:[ Thumper.Metric.wall_time ]
    [
      Thumper.bench_with_setup
        ~setup:(fun () ->
          handed host_renderer searched (List.assoc searched Lorenz.all))
        searched
        (fun s ->
          Setting.context
            [
              B (Setting.ccache, false);
              B (Setting.ignore_beam_cache, true);
              B (Setting.beam_uops_max, searched_cap);
            ]
            (fun () ->
              Search.beam_search ~part:"made-up" ~link:Ops.body
                ~time:opts_time 1
                (Postrange.Scheduler.copy s)));
    ]

(* Launches *)

(* [n] pieces assembled into the rows of one float32 buffer of [d]: each
   piece's rows of [width] are [2^x] of a buffer of its own, or, when [k] is
   above [1], a product of a [width; k] matrix of its own and a vector of
   [k], one row a piece. The stores of one state, they run as one launch. *)
let assembly d ~n ~width ~k =
  let slot = ref 0 in
  let buf size =
    incr slot;
    Ops.new_buffer ~slot:!slot d size Float32
  in
  let rows = if k > 1 then 1 else width in
  let wide = if k > 1 then width else 64 in
  let out = Ops.new_buffer ~slot:0 d (n * rows * wide) Float32 in
  let piece () =
    if k = 1 then
      Shape.reshape (Ops.exp2 (buf (rows * wide))) [ Int rows; Int wide ]
    else
      let a = Shape.reshape (buf (wide * k)) [ Int 1; Int wide; Int k ] in
      let v =
        Shape.expand (Shape.reshape (buf k) [ Int 1; Int 1; Int k ])
          [ Int 1; Int wide; Int k ]
      in
      Shape.reshape (Shape.rop Ops.O.(a * v) Add [ 2 ]) [ Int rows; Int wide ]
  in
  let region i =
    Shape.shrink
      (Shape.reshape out [ Int (n * rows); Int wide ])
      [ Some (Int (i * rows), Int ((i + 1) * rows)); None ]
  in
  Ops.sink
    [ Ops.after out (List.init n (fun i -> Ops.store (region i) (piece ()))) ]

(* A run of [big]'s schedule on [d], linked, which returns once its writes are
   done. *)
let scheduled d big =
  let devices _ = d in
  let linear, vars = Schedule.create_linear_with_vars ~cores:Cores.host big in
  let compiled =
    Realize.compile_linear ~targets:(fun _ -> Tolk_engine.target d) linear
  in
  let storage =
    List.filter_map
      (fun u ->
        match (Ops.op u, Ops.arg u) with
        | Buffer, Param p ->
            Some (u, values element d p.dtype (Shape.max_numel u))
        | _ -> None)
      (Ops.toposort ~calls:Skip big)
  in
  let s = Tolk_engine.link ~devices ~bound:storage compiled in
  fun () ->
    Tolk_engine.run ~vars s [||];
    List.iter (fun (_, b) -> Rig.Buffer.wait b Read) storage

(* The launches timed: 64 pieces of 64 rows of 64 elements, alike, and 16
   products of a [64; 1024] matrix and a vector, each a reduce. *)
let launch_cases =
  [ ("alike-64", (64, 64, 1)); ("products-16", (16, 64, 1024)) ]

let launch_rows d =
  List.map
    (fun (row, (n, width, k)) ->
      Thumper.bench_with_setup
        ~setup:(fun () -> scheduled (d ()) (assembly "LAUNCH" ~n ~width ~k))
        row
        (fun run -> run ()))
    launch_cases

(* The launch of 256 alike pieces lowered for the host: its members' work
   and the launch's own grow with the pieces, the cost of a first compile
   before the C compiler. *)
let launch_kernel n =
  let linear, _ =
    Schedule.create_linear_with_vars ~cores:Cores.host ~capturing:true
      (assembly "CPU" ~n ~width:64 ~k:1)
  in
  match
    List.find_opt
      (fun e -> Ops.op e = Call && Shape.is_launch (Ops.body e))
      (Ops.src linear)
  with
  | Some e -> Ops.body e
  | None -> failwith "bench: no launch"

(* The source text of [prg], a program. *)
let source prg =
  List.find_map
    (fun u ->
      match (Ops.op u, Ops.arg u) with
      | Source, String t -> Some t
      | _ -> None)
    (Ops.src prg)

(* The longest program of the schedule of 256 alike pieces compiled for [d],
   compiled again by [d]'s compiler past its cache: NVRTC's time grows with
   the call sites of a launch, which [Renderer.t.launch_members] bounds, and
   the pieces run as alike launches, one program. A process makes a program
   once, so each call compiles the source text alone. *)
let cold_launches d =
  Thumper.bench_with_setup
    ~setup:(fun () ->
      let d = d () in
      let linear, _ =
        Schedule.create_linear_with_vars ~cores:Cores.host
          (assembly "LAUNCH" ~n:256 ~width:64 ~k:1)
      in
      let compiled =
        Realize.compile_linear
          ~targets:(fun _ -> Tolk_engine.target d)
          linear
      in
      let texts =
        List.filter_map
          (fun c -> if Ops.op c = Call then source (Ops.nth c 0) else None)
          (Ops.src compiled)
      in
      let longest a b = if String.length b > String.length a then b else a in
      ((Tolk_engine.renderer d).compiler, List.fold_left longest "" texts))
    "compile-256"
    (fun (compiler, text) -> Renderer.Compiler.compile compiler text)

let launch () =
  Thumper.group "launch"
    [
      Thumper.group "host" (launch_rows (fun () -> Rig.host));
      Thumper.group "cuda" ~metrics:[ Thumper.Metric.wall_time ]
        (if cuda_opens () then launch_rows cuda @ [ cold_launches cuda ]
         else []);
      Thumper.bench_with_setup
        ~setup:(fun () -> launch_kernel 256)
        "lower-256"
        (fun k -> Codegen.linearize k renderer);
    ]

(* [outputs] builds and schedules a program of many outputs of one element in
   two chains, each output one more than the output two before it, as a chain
   of scalars makes: the whole of [Schedule.create_linear_with_vars], over
   storage and nodes no earlier call made. *)
let chained n =
  let element () = Shape.reshape (Ops.new_buffer "CPU" 1 Float32) [] in
  let rec go j prev prev' acc =
    if j = n then Ops.sink (List.rev acc)
    else
      let o = element () in
      let o = Ops.after o [ Ops.store o Ops.O.(prev + float 1.) ] in
      go (j + 1) prev' o (o :: acc)
  in
  let x = element () in
  go 0 x x []

let outputs =
  Thumper.group "outputs"
    [
      Thumper.bench "chain-2000" (fun () ->
          Schedule.create_linear_with_vars
            ~cores:Cores.host ~capturing:true (chained 2000));
    ]

(* [writes] schedules a program of the kind the launch law draws: five
   buffers of [n] or [4 n] floats, [out]'s four columns stored, marked
   disjoint, each from a buffer times 2 plus 1; buffer 0 assigned a run of
   [out]'s new state plus buffer 1, then its tail buffer 1's; buffer 2's
   tail assigned that of buffer 3 reversed times a strided column of [out].
   Its stores land in views of runs of storage and of a state. The schedule
   cache is off, so every call schedules. *)
let law_program n =
  let dt = Dtype.Float32 in
  let out = Ops.new_buffer ~slot:0 "CPU" (4 * n) dt in
  let bufs = Array.init 4 (fun k -> Ops.new_buffer ~slot:(k + 1) "CPU" n dt) in
  let cols = Shape.reshape out [ Int n; Int 4 ] in
  let full x =
    Shape.expand (Shape.reshape (Ops.cast x dt) [ Int 1 ]) [ Int n ]
  in
  let piece c =
    let v = Ops.O.((bufs.(c) * full (Ops.float 2.)) + full (Ops.float 1.)) in
    Ops.store
      (Shape.shrink cols [ None; Some (Int c, Int (c + 1)) ])
      (Shape.reshape v [ Int n; Int 1 ])
  in
  let out1 = Ops.after_disjoint out (List.init 4 piece) in
  let run = Shape.shrink out1 [ Some (Int 0, Int n) ] in
  let b0 = Ops.after bufs.(0) [ Ops.store bufs.(0) Ops.O.(run + bufs.(1)) ] in
  let tail x = Shape.shrink x [ Some (Int 1, Int n) ] in
  let b0 = Ops.after b0 [ Ops.store (tail b0) (tail bufs.(1)) ] in
  let col =
    Shape.reshape
      (Shape.shrink
         (Shape.reshape out1 [ Int n; Int 4 ])
         [ None; Some (Int 2, Int 3) ])
      [ Int n ]
  in
  let b2 =
    Ops.after bufs.(2)
      [
        Ops.store (tail bufs.(2))
          (tail Ops.O.(Shape.flip bufs.(3) [ 0 ] * col));
      ]
  in
  Ops.sink [ out1; b0; b2 ]

let writes =
  Thumper.group "writes"
    (staged
       ~setup:(fun () -> law_program 5)
       "schedule-law"
       (fun big ->
         Setting.context
           [ B (Setting.scache, 0) ]
           (fun () ->
             Schedule.create_linear_with_vars ~capturing:true ~cores:Cores.host
               big)))

(* [chains] orders and renders kernels of one chain, each step read once by
   the next, for the host: [linearize] [chain_length] operations, a product
   and a sum a step, whose steps tie in the linear order all down the chain,
   and [render-sum] a sum of [summed_loads] loads, flat expressions declared
   as their text grows long, in a kernel long enough to be written as several
   functions. *)
let chain_length = 10_000
let summed_loads = 8_000

let element slot n i =
  Ops.index
    (Shape.param ~shape:[ Int n ] slot Float32)
    [ Ops.int ~dtype:Int32 i ]

let kernel name r =
  Ops.sink ~kernel:(Ops.kernel_info ~name ()) [ Ops.store (element 0 1 0) r ]

let affine_chain () =
  let a = Ops.load (element 2 1 0) [] and b = Ops.load (element 3 1 0) [] in
  let step r _ = Ops.alu (Ops.alu r Mul [ a ]) Add [ b ] in
  let steps = List.init (chain_length / 2) Fun.id in
  kernel "affine" (List.fold_left step (Ops.load (element 1 1 0) []) steps)

let summed () =
  let n = summed_loads in
  let x i = Ops.load (element 1 n i) [] in
  let add r i = Ops.alu r Add [ x i ] in
  Linearizer.linearize
    (kernel "sum" (List.fold_left add (x 0) (List.init (n - 1) succ)))

let chains =
  let bench = Thumper.bench_with_setup in
  Thumper.group "chains"
    (staged ~setup:affine_chain "linearize" Linearizer.linearize
    @ [ bench ~setup:summed "render-sum" (fun l -> renderer.render l) ])

(* [walks] times one walk of a graph its setup builds and keeps alive, so
   that the walk makes no node: [toposort-6] orders a sink of six nodes, as
   many as a walk's first arrays hold, so its words are the walk's own setup
   (its hold of the domain's pool, its records and closures) and the list it
   returns; its arrays come from the pool. Its count is exact, and a word more
   for each walk is a regression. *)
let walks =
  Thumper.group "walks"
    [
      Thumper.bench_with_setup
        ~budgets:[ Thumper.Budget.no_more_alloc_than 0. ]
        ~setup:(fun () ->
          let r0 = Ops.range ~axis_type:Weak (Int 4) [ 0 ]
          and r1 = Ops.range ~axis_type:Weak (Int 4) [ 1 ] in
          Ops.sink [ Ops.alu (Ops.alu r0 Add [ r1 ]) Mul [ r0 ] ])
        "toposort-6"
        (fun u -> Ops.toposort ~calls:Skip u);
    ]

let suite () =
  List.map (fun (name, _) -> program name) Programs.all
  @ [
      outputs;
      writes;
      chains;
      walks;
      lorenz;
      host;
      gpt_oss ();
      stream ();
      stream_nv ();
      contract ();
      gated ();
      launch ();
      Thumper.group "search"
        [
          searches;
          linearize_candidates cuda_renderer;
          kernel_actions cuda_renderer;
        ];
    ]

let () =
  match Array.to_list Sys.argv with
  | [ _; "--warm" ] ->
      (* Each case that compiles, once, in as few calls as a trial takes: the
         kernels its setup compiles land in tolk's disk cache, which a
         measurement then reads. *)
      ignore
        (Thumper.measure
           ~config:Thumper.Config.(default |> samples 3 |> warmup 0.)
           ~filter:
             (`Or
               [
                 `Id "lorenz/";
                 `Id "host/";
                 `Id "gpt_oss/";
                 `Id "stream/";
                 `Id "stream-nv/";
                 `Id "gated/";
                 `Id "launch/";
               ])
           (suite ()))
  | _ ->
      Thumper.run "tolk"
        ~config:Thumper.Config.(default |> deadline 30.)
        ~budgets:
          [
            Thumper.Budget.no_slower_than 0.05;
            Thumper.Budget.no_more_alloc_than 0.01;
          ]
        (suite ())
      |> exit
