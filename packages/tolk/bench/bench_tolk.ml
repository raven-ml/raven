(* Stage benchmarks of tolk's compiler. Each program, a graph recorded from
   tinygrad as prepare_rangeify receives it, is timed one stage at a time: a
   case's setup runs the stages before it, and the case runs its stage alone, so
   a regression shows in the stage that has it. The stages, in order: [prepare]
   makes the tensor graph a prepared graph, [kernel_graph] a kernel graph,
   [schedule] a linear of calls, [codegen] each kernel a lowered sink,
   [linearize] each lowered sink instructions, and [render] each kernel's
   program C source. [warm] is what a later process runs instead of them all
   where the disk keeps no compiled function whole, as after an edit that leaves
   the kernels as they were: it reads the schedule and each kernel's program
   back and encodes the program's instructions.

   Six more programs, whose operations the timed ones hold in other company,
   have the words of one stage counted: [split_sum], whose long sum is split
   before there are kernels, those of [prepare], and the others those of
   [codegen].

   Kernels are lowered and rendered for the CPU's C renderer, and [warm]'s in
   x86-64's instructions, which such a host runs by default, each on a fixed
   architecture, so every machine times the same work. Nothing is compiled.

   [search/linearize] times a beam search's lowering of a candidate up to its
   instructions, which every candidate pays, for the kernels of [lorenz] on a
   CUDA renderer, and [search/actions] its making of the candidates one action
   makes of a kernel, which a round pays for each kernel of its beam; without
   NVRTC, which the renderer's compiler needs, they are left out. [search/beam]
   times a whole search on the host, its candidates encoded as x86-64's
   instructions, over the two rounds a timing of their optimisations alone
   fixes.

   [lorenz] runs the kernels of lorenz_simple's step (sofo-raven's tangent step)
   on the host where the hand-coded optimisations lost most to a beam search,
   each compiled with the hand-coded ones ([heuristic]), and
   r_128_16_3_4_4_3_3_400_400 also with the optimisations the search chose for
   it ([searched]). No public call applies chosen optimisations to a kernel, so
   these run through tolk's engine.

   [outputs] builds and schedules a program of 1000 outputs of one element, each
   reading an earlier one: its cost is linear in the outputs.
   [outputs/shared-200] makes the kernel graph of 200 outputs that read one sum,
   whose stores join one loop, each weighed with each it joins.
   [outputs/order-gradient-500] orders the kernels of a chain of 500 steps, of
   the steps back that read each step's value, and of the updates that wait for
   a count numbered after them: values are held at every pick, and the kernels
   that could free one are looked for.

   [chains] orders a kernel of one chain of 10,000 operations, whose steps tie
   in the linear order all down the chain, orders the accesses of a chain of
   4,000 registers and of 1,000 registers read after one loop, renders a flat
   sum of 8,000 loads, written as several functions, and lowers to NVIDIA's
   instructions 25 divisions, each a branch, whose store has a gate, a branch
   around them all, one block of 100 chains of 16 operations, a copy of 2,000
   elements one by one, and a store of 100 selections, summed or each in the
   next: their costs grow with the chain, the block, the copy or the selections.
   So does that of a loop that reads 1,000 values loaded before it, lowered to
   riscv64's instructions, with the values. Each row is of a size at which a
   cost that grows with the square still shows, in its time or its words. Every
   lowering has its words counted, which tell a loss on a loaded machine too.

   [host] runs, on the host, kernels whose lanes the host's register budget and
   vector width decide, each with the hand-coded optimisations, as the host's
   default renderer writes them.

   [gpt_oss] runs, on the first CUDA GPU, kernels of gpt-oss-20b's step at
   bfloat16 as rune compiles them, with the hand-coded optimisations: a decode
   step's attention values, 64 by 64 outputs summed over 1024 cache slots, and
   a prefill's router, 512 tokens by 32 experts summed over 2880. Each takes a
   tensor core that leaves few workgroups. Without a CUDA GPU the group is
   empty.

   [contract] runs, on the first CUDA GPU, dense contractions as rune compiles
   them, with the hand-coded optimisations, each summed in float32: products of
   bfloat16 on tensor cores, of float32 in registers, alone or plus a bias that
   their batches or heads do not read, and of 16 bfloat16 rows by a matrix of
   2880 rows of 64 columns, streamed along its columns. Two more are products of
   [2048; 2048] matrices on the tensor cores that no kernel above takes: of
   8-bit floats, and of float32 rounded to TF32. Without a CUDA GPU the group is
   empty.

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

   [divided] runs, on the first CUDA GPU, a kernel in tolk's own instructions of
   32 divisions of each of 4 million float32 elements, whose operands are
   ordinary, rare in 1 element of 100, or all rare, and one of 8 divisions of
   rare float64 elements. Without a CUDA GPU the group is empty.

   [gated-nv] runs, on the first GPU NVIDIA's kernel driver holds and in tolk's
   own instructions, the sums of 8 buffers of 2M float32 values, stored only
   where a block of 4096 is flagged, as every other one is: a workgroup whose
   flag is off branches past its loads. Beside them, the product of a [4; 64]
   and a [64; 128] matrix of float32, plus a bias: the threads of a workgroup
   sum in parallel, and one of them adds up their sums and stores the result,
   which the others branch past. The products of 16 matrices of 383 rows of 768
   by the transpose of a [768; 768] matrix, as in the aion app, read tiles that
   a workgroup copies into its shared memory: each thread loads the values of
   its sums at once. A workgroup finds the greatest magnitude of 16384 float64
   likewise, each thread loading many of its 512 values at once. Another sums
   16384 quotients of float32, whose loads need not wait for the divisions
   before them. The sums of the 32768 columns of 384 rows of uint32, 4 columns a
   thread, load many rows at once. The 64 values of each of 73536 rows lose
   their mean 8 times over, each a sum of what the workgroup's threads share.
   The products of 22 of the 23 rows of each of 16 matrices of 768 columns and
   the transpose of a [768; 768] matrix of float32 fill two thirds of the rows
   their threads hold. Each of 4 million float32 elements is divided by 8, 32
   times. Each of 4 million float64 elements is the exponent of a power of two.
   Each of a million threads runs 256 steps and stores the values of 4 of them,
   the last ones, or ones that differ from one thread to the next. The products
   of 12 rows of 16384 bfloat16 values by a square Q8_0 matrix take 0.79 of
   their time when fewer warps run, each with the registers to send its loads
   ahead. Without such a GPU the group is empty.

   [lanes] runs, on the host, 1024 lanes of 16 Heun steps each over rows of 64,
   as one kernel whose trips compute the two slopes once for the state and the
   error.

   [launch] runs assemblies whose pieces' stores, of one state, run as one
   launch, on the host and on the first CUDA GPU: 64 alike pieces of 64 rows of
   [2^x], and 16 products of a [64; 1024] matrix and a vector, each piece a
   reduce. On the host it also runs a product of a [128; 8192] matrix before
   1600 pieces of 64 elements, whose rows fall to one thread where a launch
   counts iterations alike. [launch/cuda] runs the first two on the GPU as NVRTC
   compiles them and [launch/cuda/instructions] as tolk's NVIDIA instructions,
   and [compile-256] in each compiles, past every cache, the kernel of a launch
   of the most members that 256 alike such pieces run as. [launch/lower-64]
   lowers, for the host, the launch of 64 alike pieces up to its C, and
   [launch/lower-100] that of 100 up to x86-64's instructions, where a call
   looked for in the whole launch shows: the compile work that grows with the
   pieces. [launch/render-50] writes the text of the instructions of the product
   and 50 such pieces, each a program of its own, where lines appended to all
   those before them show. [launch/split-200] fits a launch of 200 to what the
   host's programs hold, where arguments counted again for each piece show. *)

open Tolk

let target =
  {
    Helpers.Target.empty with
    device = "CPU";
    renderer = "CLANG";
    arch = "x86_64,x86-64";
  }

let renderer =
  Renderer.with_compiler (Renderer.Compiler.v Fun.id) (Cstyle.clang target)

let x86_64 =
  X86.renderer { target with renderer = "X86"; arch = "x86_64,x86-64-v3" }

let graph name = Graph.of_string (List.assoc name Programs.all)
let prepared name = Prepare.prepare_rangeify ~cores:[] (graph name)
let kernel_graph name =
  Rangeify.get_kernel_graph ~cores:Cores.host (prepared name)

let schedule name = Schedule.create_schedule (kernel_graph name)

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

(* The keys under which [name]'s schedule and programs, up to their source, are
   put in the disk cache's table "bench", for [warm] to read back. *)
let kept name =
  let keep i g =
    let key = Printf.sprintf "%s %d" name i in
    Helpers.Diskcache.put ~table:"bench" key (Graph.to_string g);
    key
  in
  let up_to_source k =
    let prg = Codegen.to_program k x86_64 in
    Ops.replace prg ~src:(List.take 3 (Ops.src prg))
  in
  let programs = List.map up_to_source (kernels name) in
  (keep 0 (schedule name), List.mapi (fun i p -> keep (i + 1) p) programs)

let warm (schedule, programs) =
  let read key =
    let missing () = failwith ("bench: no entry " ^ key) in
    fst (Graph.cached ~table:"bench" ~key missing)
  in
  let encoded prg =
    match x86_64.output with
    | Instructions isa -> isa.asm prg (Ops.nth prg 1)
    | Source _ -> invalid_arg "bench: x86-64's programs are instructions"
  in
  (read schedule, List.map (fun key -> encoded (read key)) programs)

(* A stage whose allocation the collector decides is two cases: its time, and
   [<stage>-fresh], its words with a full collection before each call, apart so
   that the time does not count the collection. Finding a node that still exists
   allocates little and building one much, so a stage that builds nodes
   allocates according to which nodes of earlier calls the collector has not yet
   reclaimed; the arrays a walk over a graph takes are held weakly too, and made
   anew once collected. After a full collection every call builds its nodes and
   arrays anew, but a shard of the table of nodes is still rebuilt as it fills,
   at a point that the nodes' ids, through their hashes, and the slots of
   earlier calls' collected nodes decide. Calls of one trial differ by up to
   4.4% and calls of one process by up to 5.0% (attention/codegen), which
   [fresh_spread] holds, and thumper may record a count as exact in one run and
   sampled in the next. A table whose rebuilds depend on neither would cost the
   compiler more than the exact count is worth. *)
let timed = [ Thumper.Metric.wall_time ]
let fresh_spread = 0.05
let time ~setup name f = Thumper.bench_with_setup ~metrics:timed ~setup name f

let words ~setup name f =
  Thumper.bench_with_setup
    ~metrics:[ Thumper.Metric.alloc_words ]
    ~budgets:[ Thumper.Budget.no_more_alloc_than fresh_spread ]
    ~setup (name ^ "-fresh")
    (fun x ->
      Gc.full_major ();
      f x)

let staged ~setup name f = [ time ~setup name f; words ~setup name f ]

(* The programs whose every stage is timed: a training step, a decoder's step,
   and what they lack, a pooled convolution, a sort and a softmax of
   products. *)
let staged_programs =
  [ "adam_mlp"; "attention"; "conv"; "gpt_oss_decode"; "sort" ]

let program name =
  let bench = Thumper.bench_with_setup in
  let graph () = graph name and prepare = Prepare.prepare_rangeify ~cores:[] in
  let codegen = List.map lower and kernels () = kernels name in
  Thumper.group name
  @@
  if name = "split_sum" then [ words ~setup:graph "prepare" prepare ]
  else if not (List.mem name staged_programs) then
    [ words ~setup:kernels "codegen" codegen ]
  else
    List.concat
      [
        staged ~setup:graph "prepare" prepare;
        staged
          ~setup:(fun () -> prepared name)
          "kernel_graph"
          (Rangeify.get_kernel_graph ~cores:Cores.host);
        [
          bench
            ~setup:(fun () -> kernel_graph name)
            "schedule" Schedule.create_schedule;
        ];
        staged ~setup:kernels "codegen" codegen;
        [
          bench
            ~setup:(fun () -> codegen (kernels ()))
            "linearize" (List.map linearize);
          bench
            ~setup:(fun () -> instructions name)
            "render" (List.map renderer.render);
          bench ~setup:(fun () -> kept name) "warm" warm;
        ];
      ]

(* Lorenz kernels *)

(* An element of a buffer a timed kernel reads, at an index of a buffer of a
   length: a small float, a small integer, a boolean that follows no pattern a
   processor learns. Uninitialised memory would time NaN and subnormal
   arithmetic. The numbers repeat every [period]. *)
let period = 7

let element dt (_ : int) i : Dtype.value =
  if Dtype.is_float dt then `Float (Float.of_int ((i mod period) - 3) *. 0.25)
  else if Dtype.is_bool dt then `Bool (Hashtbl.hash i land 1 = 0)
  else `Int (Bigint.of_int (i mod period))

(* The buffer of [d] of [n] values of [dt] that [element] gives, from the
   type, the length and the index. *)
let values element d dt n = Run.buffer d dt (Array.init n (element dt n))

(* The buffer of [d] of [n] values of [dt] that [element] gives. A long one is
   filled by copies of its first run of values: making millions one by one takes
   longer than the rows that read them. *)
let elements d dt n =
  let run = period * 4096 in
  if n <= run || Dtype.is_bool dt then values element d dt n
  else
    let size = Dtype.itemsize dt in
    let b = Rig.Buffer.create d (n * size)
    and first = values element d dt run in
    let rec fill at =
      if at < n then begin
        let length = Int.min run (n - at) * size in
        Rig.Buffer.copy
          ~src:(Rig.Buffer.view first ~first:0 ~length)
          ~dst:(Rig.Buffer.view b ~first:(at * size) ~length);
        fill (at + run)
      end
    in
    fill 0;
    b

(* [sink] compiled for [d], and a run of it on buffers [scratch d dt n] makes
   for each parameter of [n] values of [dt], which returns once the run's
   writes are done. *)
let compiled ?renderer ~scratch d sink =
  let device = (Tolk_engine.target d).device in
  let renderer =
    match renderer with Some r -> r | None -> Tolk_engine.renderer d
  in
  let prg = Codegen.to_program sink renderer in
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
   hand-coded ones when [heuristic]. A kernel that asks for none, as a scatter,
   is compiled with none. *)
let lorenz_kernel ~heuristic text =
  let k = Graph.of_string text in
  match Ops.arg k with
  | Ops.Kernel ({ opts_to_apply = Some (_ :: _); _ } as info) when heuristic ->
      Ops.replace k ~arg:(Kernel { info with opts_to_apply = None })
  | _ -> k

let lorenz =
  let case text heuristic name =
    Thumper.bench_with_setup
      ~setup:(fun () ->
        compiled ~scratch:elements Rig.host (lorenz_kernel ~heuristic text))
      name
      (fun run -> run ())
  in
  let cases kernel text =
    let heuristic = case text true "heuristic" in
    if kernel = "r_128_16_3_4_4_3_3_400_400" then
      [ case text false "searched"; heuristic ]
    else [ heuristic ]
  in
  Thumper.group "lorenz"
    (List.map
       (fun (kernel, text) -> Thumper.group kernel (cases kernel text))
       Lorenz.all)

(* Host kernels *)

(* A buffer that a host's kernel reads. The dividends of remainder_200,
   remainder_16 and remainder_100_i8 are of either sign, and some are past the
   divisor. The positions and the updates of a scatter are drawn over all its
   places, each apart from the other. *)
let host_values kernel d dt n =
  let integers f = values (fun _ _ i -> `Int (Bigint.of_int (f i))) d dt n in
  match kernel with
  | "remainder_200" | "remainder_16" ->
      integers (fun i -> (i * 7919 mod 100003) - 50001)
  | "remainder_100_i8" -> integers (fun i -> (i * 37 mod 256) - 128)
  | "scatter_add" when Dtype.is_int dt ->
      integers (fun i -> Hashtbl.hash i mod 16)
  | "scatter_most" ->
      integers (fun i -> Hashtbl.hash (Dtype.itemsize dt, i) mod 4096)
  | _ -> elements d dt n

let host_kernel (kernel, text) =
  Thumper.group kernel
    [
      Thumper.bench_with_setup
        ~setup:(fun () ->
          let made = ref [] in
          let scratch d dt n =
            let b = host_values kernel d dt n in
            made := (n, b) :: !made;
            b
          in
          let run =
            compiled ~scratch Rig.host (lorenz_kernel ~heuristic:true text)
          in
          if kernel <> "scatter_most" then run
          else
            (* The greatest values of one run would leave the next nothing to
               store: each run sets its 8 chunks of places back to the least, in
               under 1% of its time. *)
            let places = List.assoc (8 * 4096) !made in
            fun () ->
              Rig.Buffer.fill places '\x80';
              run ())
        "heuristic"
        (fun run -> run ());
    ]

(* Loops of a prime count, which no number of blocks but the count divides, each
   run in a block an iteration: [rows] sums of [cols] floats, worth two or three
   blocks, and the double of each of a million floats, worth a few dozen. *)
let prime_loops =
  let buffer slot n = Shape.param ~shape:[ Ops.Int n ] slot Dtype.Float32 in
  let range n axis = Ops.range ~axis_type:Weak (Int n) [ axis ] in
  let storing name n i value =
    Ops.sink ~kernel:(Ops.kernel_info ~name ())
      [ Ops.end_ (Ops.store (Ops.index (buffer 0 n) [ i ]) value) [ i ] ]
  in
  let sums ~rows ~cols =
    let i = range rows 0 and j = range cols 1 in
    let at = Ops.O.((i * int cols) + j) in
    let x = Ops.index (buffer 1 (rows * cols)) [ at ] in
    storing "sums" rows i (Ops.reduce x Add [ j ])
  in
  let doubles n =
    let i = range n 0 in
    storing "doubles" n i Ops.O.(Ops.index (buffer 1 n) [ i ] * float 2.)
  in
  let row name kernel =
    Thumper.bench_with_setup
      ~setup:(fun () -> compiled ~scratch:elements Rig.host (kernel ()))
      name
      (fun run -> run ())
  in
  Thumper.group "prime_loops"
    [
      row "sums-43" (fun () -> sums ~rows:43 ~cols:4096);
      row "doubles-1000003" (fun () -> doubles 1_000_003);
    ]

let host =
  Thumper.group "host" (prime_loops :: List.map host_kernel Host_kernels.all)

(* gpt-oss kernels *)

(* An element of a buffer a gpt-oss kernel reads: a small float, the position
   of a decode step in the middle of a cache of 1024 slots for a one-element
   integer buffer, and the slot itself for the table of a cache's slots, whose
   reads the position masks past it. *)
let position = 512

let cache_element dt n i : Dtype.value =
  if Dtype.is_int dt then `Int (Bigint.of_int (if n = 1 then position else i))
  else element dt n i

(* Probe each driver in a child. Pass its opener to the workers so the parent
   starts no driver. *)
let gpu name =
  match Rig_gpus.opens name with
  | Error _ -> None
  | Ok () -> Some (fun () -> Result.error_to_failure (Rig_gpus.open_ name))

(* A GPU buffer's release allocates when the collector finalises it, so a call's
   allocation count depends on the collection's phase. *)
let gpu_group device name rows =
  Thumper.group name
    ~metrics:[ Thumper.Metric.wall_time ]
    (match device with None -> [] | Some open_device -> rows open_device)

let gpu_kernels all open_device =
  let case (kernel, text) =
    Thumper.bench_with_setup
      ~setup:(fun () ->
        compiled ~scratch:(values cache_element) (open_device ())
          (Graph.of_string text))
      kernel
      (fun run -> run ())
  in
  List.map case all

let gpt_oss = gpu_kernels Gpt_oss_kernels.all

(* Kernels of the host whose loops and selections every target folds. *)
let folded =
  gpu_kernels
    (List.map
       (fun kernel -> (kernel, List.assoc kernel Host_kernels.all))
       [ "identity_16"; "first_of_2000" ])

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

let gpu_rows all open_device =
  let case (row, kernels) =
    Thumper.bench_with_setup
      ~setup:(fun () ->
        let d = open_device () in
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
  List.map case (rows_of all)

let stream_nv =
  let rows = [ "dense-bf16-32."; "mxfp4-512." ] in
  let kept (name, _) =
    List.exists (fun prefix -> String.starts_with ~prefix name) rows
  in
  List.filter kept Stream_kernels.all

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
let gated open_device =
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
        compiled ~scratch (open_device ()) (gated_product n))
      row
      (fun run -> run ())
  in
  List.map case [ ("bf16-2048-5-of-16-blocks-off", 5); ("bf16-2048-all-on", 0) ]

(* [times] divisions of each element of a buffer, each by the quotient before
   it, in NVIDIA's instructions, of ordinary operands and of rare ones, which
   each division takes a branch for. 32 divisions are past the 128 KiB of
   instructions that threads run without waiting for more. *)
let divided open_device =
  let n = 1 lsl 22 in
  let sink dt times =
    let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
    let at slot = Ops.index (Shape.param ~shape:[ Int n ] slot dt) [ i ] in
    let a = Ops.load (at 1) [] and b = Ops.load (at 2) [] in
    let divide x _ = Ops.alu b Op.Fdiv [ x ] in
    let x = List.fold_left divide a (List.init times Fun.id) in
    Ops.sink ~kernel:(Ops.kernel_info ())
      [ Ops.end_ (Ops.store (at 0) x) [ i ] ]
  in
  (* Of a value and itself, the quotients are 1 and that value in turn. Bytes of
     0x3e are 0.186, and bytes of 0x01 are 2.4e-38, or 7.7e-304 in float64. *)
  let operands dt percent =
    let size = Dtype.itemsize dt and st = Random.State.make [| 7 |] in
    let is_rare = Array.init n (fun _ -> Random.State.int st 100 < percent) in
    let byte k = if is_rare.(k / size) then '\x01' else '\x3e' in
    Rig.Buffer.of_string (String.init (n * size) byte)
  in
  let case (row, dt, times, percent) =
    Thumper.bench_with_setup
      ~setup:(fun () ->
        let d = open_device () in
        let target = { (Tolk_engine.target d) with renderer = "NVIDIA" } in
        let src = operands dt percent in
        let scratch d _ _ =
          let b = Rig.Buffer.create d (Rig.Buffer.length src) in
          Rig.Buffer.copy ~src ~dst:b;
          b
        in
        let renderer = Device.renderer target in
        compiled ~renderer ~scratch d (sink dt times))
      row
      (fun run -> run ())
  in
  List.map case
    [
      ("ordinary-32", Dtype.Float32, 32, 0);
      ("rare-1-in-100-32", Dtype.Float32, 32, 1);
      ("rare-32", Dtype.Float32, 32, 100);
      ("rare-f64-8", Dtype.Float64, 8, 100);
    ]

(* [out[i]] is the sum of 8 buffers at [i], stored only where [i]'s block of
   4096 is flagged. *)
let gated_sum n =
  let open Ops.O in
  let param slot size dt = Shape.param ~shape:[ Int size ] slot dt in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let flags = param 1 Stdlib.(n / 4096) Int32 in
  let flag = Ops.index flags [ i // int 4096 ] in
  let x slot = Ops.index (param slot n Float32) [ i ] in
  let sum = List.fold_left ( + ) (x 2) (List.map x [ 3; 4; 5; 6; 7; 8; 9 ]) in
  let v =
    Ops.where
      (flag <> Ops.int ~dtype:Int32 0)
      sum
      (Shape.const_like sum `Invalid)
  in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index (param 0 n Float32) [ i ]) v) [ i ] ]

(* The product of an [m; n] and an [n; k] matrix of float32, plus [k] biases. *)
let biased_product m n k =
  let open Ops.O in
  let param slot size = Shape.param ~shape:[ Int size ] slot Float32 in
  let row = Ops.range ~axis_type:Weak (Int m) [ 0 ] in
  let column = Ops.range ~axis_type:Weak (Int k) [ 1 ] in
  let j = Ops.range ~axis_type:Weak (Int n) [ 2 ] in
  let a = Ops.index (param 1 Stdlib.(m * n)) [ (row * int n) + j ] in
  let b = Ops.index (param 2 Stdlib.(n * k)) [ (j * int k) + column ] in
  let sum = Ops.reduce (a * b) Op.Add [ j ] in
  let bias = Ops.index (param 3 k) [ column ] in
  let place = Ops.index (param 0 Stdlib.(m * k)) [ (row * int k) + column ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store place (sum + bias)) [ row; column ] ]

(* The products of [batch] [m; n] matrices of [dt] by the transpose of one of
   [k; n], summed in float32. *)
let batched_product ?(dt = Dtype.Float32) batch m n k =
  let open Ops.O in
  let param slot size dt = Shape.param ~shape:[ Int size ] slot dt in
  let over axis size = Ops.range ~axis_type:Weak (Int size) [ axis ] in
  let j = over 0 n and b = over 1 batch in
  let i = over 2 m and column = over 3 k in
  let at width k = (i * int width) + k + (b * int Stdlib.(m * width)) in
  let x = Ops.index (param 1 Stdlib.(batch * m * n) dt) [ at n j ] in
  let y = Ops.index (param 2 Stdlib.(n * k) dt) [ (column * int n) + j ] in
  let sum = Ops.reduce (Ops.cast x Float32 * Ops.cast y Float32) Add [ j ] in
  let out = param 0 Stdlib.(batch * m * k) Float32 in
  let store = Ops.store (Ops.index out [ at k column ]) sum in
  Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.end_ store [ b; i; column ] ]

(* Products of 8-bit floats, and of float32 on the core of TF32. *)
let core_products open_device =
  let row name ~tf32 dt =
    Thumper.bench_with_setup name
      ~setup:(fun () ->
        Setting.context [ B (Setting.allow_tf32, tf32) ] @@ fun () ->
        compiled ~scratch:filled (open_device ())
          (batched_product ~dt 1 2048 2048 2048))
      (fun run -> run ())
  in
  [ row "f8-2048" ~tf32:false Fp8e4m3; row "tf32-2048" ~tf32:true Float32 ]

(* The greatest magnitude of [n] float64. *)
let greatest_magnitude n =
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let param slot size = Shape.param ~shape:[ Int size ] slot Dtype.Float64 in
  let x = Ops.index (param 1 n) [ i ] in
  let greatest = Ops.reduce (Ops.maximum x (Ops.neg x)) Op.Max [ i ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.store (Ops.index (param 0 1) [ Ops.int 0 ]) greatest ]

let sum_of_quotients n =
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let param slot size = Shape.param ~shape:[ Int size ] slot Dtype.Float32 in
  let x = Ops.index (param 1 n) [ i ] and y = Ops.index (param 2 n) [ i ] in
  let sum = Ops.reduce Ops.O.(x / y) Op.Add [ i ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.store (Ops.index (param 0 1) [ Ops.int 0 ]) sum ]

(* [times] divisions by 8 of each of [n] elements, each of the sum of the
   quotient before it and the element. *)
let eighths times n =
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let at slot = Ops.index (Shape.param ~shape:[ Int n ] slot Float32) [ i ] in
  let x = Ops.load (at 1) [] in
  let eighth y _ = Ops.alu (Ops.add y x) Fdiv [ Ops.float ~dtype:Float32 8. ] in
  let y = List.fold_left eighth x (List.init times Fun.id) in
  Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.end_ (Ops.store (at 0) y) [ i ] ]

(* The powers of two of [n] float64s. *)
let powers n =
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let at slot = Ops.index (Shape.param ~shape:[ Int n ] slot Float64) [ i ] in
  let y = Ops.exp2 (Ops.load (at 1) []) in
  Ops.sink ~kernel:(Ops.kernel_info ()) [ Ops.end_ (Ops.store (at 0) y) [ i ] ]

(* [steps] steps, a power of two, of a recurrence from each of [n] elements,
   [kept] of whose values are stored, each under a gate of its own on the count
   of the steps: the last ones, or with [apart] those of steps that differ from
   one element to the next, at which the threads of a workgroup part. *)
let kept_steps ~apart kept steps n =
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let r = Ops.range ~axis_type:Loop (Int steps) [ 1 ] in
  let param slot size = Shape.param ~shape:[ Int size ] slot Dtype.Float32 in
  let state = Shape.placeholder ~slot:0 ~addrspace:Reg [ 1 ] Dtype.Float32 in
  let at u = Ops.index u [ Ops.int 0 ] in
  let x = Ops.load (Ops.index (param 1 n) [ i ]) [] in
  let state = Ops.after state [ Ops.store (at state) x ] in
  let y = Ops.load (at (Ops.after state [ r ])) [] in
  let y = Ops.add (Ops.mul y y) x in
  let last = Ops.int (steps - 1) in
  let step = if apart then Ops.O.((r + i) land last) else r in
  let store k =
    let place = Ops.O.((i * Ops.int kept) + Ops.int k) in
    let gate = Ops.eq step (Ops.int (steps - kept + k)) in
    Ops.store (Ops.index (param 0 (kept * n)) [ Shape.valid place gate ]) y
  in
  let effects = Ops.store (at state) y :: List.init kept store in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.group effects) [ r; i ] ]

(* The sums of the columns of an [m; n] matrix of uint32. *)
let sums_of_columns m n =
  let param slot size = Shape.param ~shape:[ Int size ] slot Dtype.Uint32 in
  let column = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let row = Ops.range ~axis_type:Weak (Int m) [ 1 ] in
  let x = Ops.index (param 1 (m * n)) [ Ops.O.((row * int n) + column) ] in
  let sum = Ops.reduce x Op.Add [ row ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store (Ops.index (param 0 n) [ column ]) sum) [ column ] ]

(* The sums of the squares of each row of an [m; n] matrix of float32, less its
   mean [times] times over: each time the mean is of what the time before
   left. *)
let centred times m n =
  let param slot size = Shape.param ~shape:[ Int size ] slot Dtype.Float32 in
  let row = Ops.range ~axis_type:Weak (Int m) [ 0 ] in
  let x i = Ops.index (param 1 (m * n)) [ Ops.O.((row * int n) + i) ] in
  let sum axis f =
    let i = Ops.range ~axis_type:Weak (Int n) [ axis ] in
    Ops.reduce (f i) Op.Add [ i ]
  in
  let size = Ops.float ~dtype:Float32 (Float.of_int n) in
  let less_mean x k =
    let mean = Ops.alu (sum (k + 2) x) Fdiv [ size ] in
    fun i -> Ops.sub (x i) mean
  in
  let left = List.fold_left less_mean x (List.init times Fun.id) in
  let squares = sum 1 (fun i -> Ops.mul (left i) (left i)) in
  let out = Ops.index (param 0 m) [ row ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store out squares) [ row ] ]

(* The product of the first [m] rows of each matrix of a [b; rows; n] stack and
   the transpose of an [n; n] matrix, of float32. *)
let transposed_product b ~rows m n =
  let open Ops.O in
  let param slot size = Shape.param ~shape:[ Int size ] slot Float32 in
  let j = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let matrix = Ops.range ~axis_type:Weak (Int b) [ 1 ] in
  let row = Ops.range ~axis_type:Weak (Int m) [ 2 ] in
  let column = Ops.range ~axis_type:Weak (Int n) [ 3 ] in
  let size = Stdlib.(b * rows * n) in
  let at c = (matrix * int Stdlib.(rows * n)) + (row * int n) + c in
  let x = Ops.index (param 1 size) [ at j ] in
  let y = Ops.index (param 2 Stdlib.(n * n)) [ (column * int n) + j ] in
  let sum = Ops.reduce (x * y) Op.Add [ j ] in
  let place = Ops.index (param 0 size) [ at column ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store place sum) [ matrix; row; column ] ]

(* The products of [m] rows of [n] bfloat16 values by an [n]-square matrix, as
   rune compiles them: blocks of a float16 scale and 32 values, int8 in Q8_0 and
   4-bit codes less 8 in Q4_0, the second 16 of them in the high halves of the
   bytes that hold the first. *)
type format = Q8_0 | Q4_0

let stored_product format m n =
  let open Ops.O in
  let block = 32 and scale = 2 in
  let stored = match format with Q8_0 -> 34 | Q4_0 -> 18 in
  let param slot size dt = Shape.param ~shape:[ Int size ] slot dt in
  let row = Ops.range ~axis_type:Weak (Int m) [ 2 ] in
  let column = Ops.range ~axis_type:Weak (Int n) [ 3 ] in
  let b = Ops.range ~axis_type:Weak (Int Stdlib.(n / block)) [ 0 ] in
  let k = Ops.range ~axis_type:Weak (Int block) [ 1 ] in
  let bytes = Stdlib.(n / block * stored) in
  let codes = param 2 Stdlib.(n * bytes) Dtype.Uint8 in
  let start = (b * int stored) + (column * int bytes) in
  let byte i = Ops.cast (Ops.index codes [ start + int i ]) Uint16 in
  let bits = byte 0 + (byte 1 lsl Ops.int ~dtype:Uint16 8) in
  let factor = Ops.cast (Ops.bitcast bits Float16) Float32 in
  let code =
    match format with
    | Q8_0 -> Ops.bitcast (Ops.index codes [ start + int scale + k ]) Int8
    | Q4_0 ->
        let half = Ops.cast (k // int 16) Uint8 * Ops.int ~dtype:Uint8 4 in
        let pair = Ops.index codes [ start + int scale + (k % int 16) ] in
        let code = (pair lsr half) land Ops.int ~dtype:Uint8 15 in
        Ops.cast code Int8 - Ops.int ~dtype:Int8 8
  in
  let at = (b * int block) + k + (row * int n) in
  let x =
    Ops.cast (Ops.index (param 1 Stdlib.(m * n) Bfloat16) [ at ]) Float32
  in
  let sum = Ops.reduce (x * (Ops.cast code Float32 * factor)) Add [ b; k ] in
  let out = param 0 Stdlib.(m * n) Bfloat16 in
  let place = Ops.index out [ (row * int n) + column ] in
  Ops.sink ~kernel:(Ops.kernel_info ())
    [ Ops.end_ (Ops.store place (Ops.cast sum Bfloat16)) [ row; column ] ]

let gated_nv open_device =
  let every_other d n =
    Run.buffer d Int32 (Array.init n (fun b -> `Int (Bigint.of_int (b mod 2))))
  in
  let setup sink () =
    let d = open_device () in
    let target = { (Tolk_engine.target d) with renderer = "NVIDIA" } in
    let scratch d dt n =
      if Dtype.equal dt Int32 then every_other d n else filled d dt n
    in
    compiled ~renderer:(Nvidia.renderer target) ~scratch d sink
  in
  let case (row, sink) =
    Thumper.bench_with_setup ~setup:(setup sink) row (fun run -> run ())
  in
  List.map case
    [
      ("eight-loads-every-other-block-off", gated_sum (1 lsl 21));
      ("matmul-bias-4x64x128", biased_product 4 64 128);
      ("matmul-16x383x768x768", batched_product 16 383 768 768);
      ("greatest-magnitude-f64-16384", greatest_magnitude 16384);
      ("greatest-magnitude-f64-10000", greatest_magnitude 10000);
      ("sum-of-quotients-16384", sum_of_quotients 16384);
      ("sums-of-columns-u32-384x32768", sums_of_columns 384 32768);
      ("centred-8-73536x64", centred 8 73536 64);
      ("matmul-transposed-16x22x768x768", transposed_product 16 ~rows:23 22 768);
      ("eighths-32x4194304", eighths 32 (1 lsl 22));
      ("powers-f64-4194304", powers (1 lsl 22));
      ("last-steps-4x256x1048576", kept_steps ~apart:false 4 256 (1 lsl 20));
      ("steps-apart-4x256x1048576", kept_steps ~apart:true 4 256 (1 lsl 20));
      ("q8_0-product-12x16384", stored_product Q8_0 12 16384);
      ("q4_0-product-1x4096", stored_product Q4_0 1 4096);
    ]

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
   candidates written in x86-64's instructions, as such a host does by default,
   and timed by a function of their optimisations alone. One domain makes them:
   of two candidates of one binary the first to end is kept, so on several a run
   may go on from the other and time other candidates. *)

let applied prg =
  match Ops.arg (Ops.nth prg 0) with
  | Ops.Kernel info -> info.applied_opts
  | _ -> []

(* A program of one optimisation is the fastest, ties broken by a hash of them:
   the search goes on to one, and ends as the next round finds none faster. *)
let opts_time ~vars:_ prg =
  let opts = applied prg in
  let tie = Float.of_int (Hashtbl.hash opts mod 1000) /. 1e4 in
  1e-3 *. (Float.of_int (List.length opts) +. tie)

let searched = "r_32_3_2_4_3_400"

let searches =
  Thumper.group "beam"
    ~metrics:[ Thumper.Metric.wall_time ]
    [
      Thumper.bench_with_setup
        ~setup:(fun () ->
          handed x86_64 searched (List.assoc searched Lorenz.all))
        searched
        (fun s ->
          Setting.context
            [
              B (Setting.ccache, false);
              B (Setting.ignore_beam_cache, true);
              B (Setting.parallel, 1);
            ]
            (fun () ->
              Search.beam_search ~part:"made-up" ~link:Ops.body ~time:opts_time
                ~samples:{ args = []; vars = [] } 1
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

(* The product of a [128; 8192] matrix and a vector, then [n] pieces of [2^x]
   over 64 elements of one buffer, assembled into one buffer of [d]. *)
let uneven d ~n =
  let out = Ops.new_buffer ~slot:0 d (128 + (64 * n)) Float32 in
  let x = Ops.new_buffer ~slot:1 d (64 * n) Float32 in
  let a = Shape.reshape (Ops.new_buffer ~slot:2 d (1 lsl 20) Float32) in
  let v = Shape.reshape (Ops.new_buffer ~slot:3 d 8192 Float32) in
  let a = a [ Int 128; Int 8192 ] in
  let v = Shape.expand (v [ Int 1; Int 8192 ]) [ Int 128; Int 8192 ] in
  let product = Shape.reshape (Shape.rop Ops.O.(a * v) Add [ 1 ]) [ Int 128 ] in
  let run b first size =
    Shape.shrink b [ Some (Int first, Int (first + size)) ]
  in
  let piece i =
    Ops.store (run out (128 + (64 * i)) 64) (Ops.exp2 (run x (64 * i) 64))
  in
  let stores = Ops.store (run out 0 128) product :: List.init n piece in
  Ops.sink [ Ops.after out stores ]

(* A run of [big]'s schedule on [d], compiled for its [target] and linked over
   buffers that [values] makes, which returns once its writes are done. *)
let scheduled ?(values = elements) ?(target = Tolk_engine.target) d big =
  let devices _ = d in
  let linear, vars = Realized.create_linear_with_vars ~cores:Cores.host big in
  let compiled = Compile.compile_linear ~targets:(fun _ -> target d) linear in
  let storage =
    List.filter_map
      (fun u ->
        match (Ops.op u, Ops.arg u) with
        | Buffer, Param p -> Some (u, values d p.dtype (Shape.max_numel u))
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

let launch_rows ?target d =
  List.map
    (fun (row, (n, width, k)) ->
      Thumper.bench_with_setup
        ~setup:(fun () ->
          scheduled ?target (d ()) (assembly "LAUNCH" ~n ~width ~k))
        row
        (fun run -> run ()))
    launch_cases

(* The product and the pieces after it on the host. *)
let product_before =
  Thumper.bench_with_setup "product-before-1600"
    ~setup:(fun () -> scheduled Rig.host (uneven "LAUNCH" ~n:1600))
    (fun run -> run ())

(* The call of the launch that [big] schedules, to split and lower for the host:
   its members' work and the launch's own grow with the pieces, the cost of a
   first compile before any compiler. *)
let launch_call big =
  let linear, _ =
    Realized.create_linear_with_vars ~cores:Cores.host ~plan:false big
  in
  match
    List.find_opt
      (fun e -> Ops.op e = Call && Shape.is_launch (Ops.body e))
      (Ops.src linear)
  with
  | Some e -> e
  | None -> failwith "bench: no launch"

(* [n] alike pieces. *)
let alike n = assembly "CPU" ~n ~width:64 ~k:1
let launch_kernel big = Ops.body (launch_call big)

(* The first of the launches that 256 alike pieces run as, compiled for [target]
   of a device from its kernel to machine code, past every cache. NVRTC's time
   grows with the call sites of a launch, which [Renderer.t.launch_members]
   bounds. *)
let compile_launch target open_device =
  Thumper.bench_with_setup "compile-256"
    ~setup:(fun () ->
      let renderer = Device.renderer (target (open_device ())) in
      let launches = Compile.split_launch renderer (launch_call (alike 256)) in
      (Ops.body (List.hd launches), renderer))
    (fun (kernel, renderer) ->
      Codegen.compile (Codegen.linearize kernel renderer) renderer)

let launch device =
  Thumper.group "launch"
    ([
       Thumper.group "host"
         (launch_rows (fun () -> Rig.host) @ [ product_before ]);
       gpu_group device "cuda" (fun open_device ->
           let by renderer d = { (Tolk_engine.target d) with renderer } in
           let nvrtc = by "CUDA" and instructions = by "NVIDIA" in
           launch_rows ~target:nvrtc open_device
           @ [
               compile_launch nvrtc open_device;
               Thumper.group "instructions"
                 (launch_rows ~target:instructions open_device
                 @ [ compile_launch instructions open_device ]);
             ]);
     ]
    @ staged
        ~setup:(fun () -> launch_kernel (alike 64))
        "lower-64"
        (fun k -> Codegen.linearize k renderer)
    @ [
        time
          ~setup:(fun () -> launch_kernel (alike 100))
          "lower-100"
          (fun k -> Codegen.linearize k x86_64);
        words
          ~setup:(fun () ->
            let ast = launch_kernel (uneven "CPU" ~n:50) in
            Ops.src (Ops.nth (Codegen.linearize ast x86_64) 1))
          "render-50" x86_64.render;
        time
          ~setup:(fun () -> launch_call (alike 200))
          "split-200"
          (Compile.split_launch renderer);
      ])

(* Loops of lanes *)

(* A loop of [n] lanes on the host, each of [trips] Heun steps of [y' = 1/2 - y
   / sqrt (y^2 + 1)] over rows of [width], whose state and error are carries
   that read both slopes. The flag a step keeps on stops no lane. *)
let heun ~n ~width ~trips =
  let h = 0.125 and d = "CPU" in
  let p slot k dt = Shape.param ~shape:[ Int k ] ~device:d slot dt in
  let y = p 0 width Dtype.Float32 and err = p 1 width Float32 in
  let slope y = Ops.O.(float 0.5 - (y / Ops.sqrt ((y * y) + float 1.))) in
  let k1 = slope y in
  let k2 = slope Ops.O.(y + (k1 * float h)) in
  let step =
    Ops.sink
      [
        Ops.store y Ops.O.(y + ((k1 + k2) * float (h /. 2.)));
        Ops.store err Ops.O.((k2 - k1) * float (h /. 2.));
        Ops.store (p 2 1 Bool) (Shape.reshape (Ops.const (`Bool true)) [ Int 1 ]);
      ]
  in
  let l = Ops.range ~axis_type:Weak (Int n) [ 0 ]
  and t = Ops.range ~axis_type:Loop (Int trips) [ 1 ] in
  let row (b, k) =
    Shape.reshape
      (Shape.shrink
         (Shape.reshape b [ Int n; Int k ])
         [ Some (Sym l, Sym Ops.O.(l + int 1)); None ])
      [ Int k ]
  in
  let buf slot k dt = (Ops.new_buffer ~slot d (n * k) dt, k) in
  let bufs = [ buf 0 width Float32; buf 1 width Float32; buf 2 1 Bool ] in
  let rows = List.map row bufs in
  let trip =
    Ops.backedge
      (Ops.call ~precompile:true step rows)
      ~loop:t ~cond:(List.nth rows 2)
  in
  let e = Ops.end_ trip [ l ] in
  Ops.sink (List.map (fun (b, _) -> Ops.after b [ e ]) bufs)

let lanes =
  let values d dt n =
    if Dtype.is_bool dt then Run.buffer d dt (Array.make n (`Bool true))
    else elements d dt n
  in
  Thumper.group "lanes"
    [
      Thumper.bench_with_setup
        ~setup:(fun () ->
          scheduled ~values Rig.host (heun ~n:1024 ~width:64 ~trips:16))
        "heun-64"
        (fun run -> run ());
    ]

(* [outputs] builds and schedules a program of many outputs of one element in
   two chains, each output one more than the output two before it, as a chain of
   scalars makes: the whole of [Realized.create_linear_with_vars], over storage
   and nodes no earlier call made. *)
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

(* [n] outputs of 4 elements, each the sum of [x], its reverse and a storage of
   its own, prepared. *)
let sharing n () =
  let buffer () = Ops.new_buffer "CPU" 4 Float32 in
  let x = buffer () in
  let shared = Ops.O.(x + Shape.flip x [ 0 ]) in
  let output _ =
    let o = buffer () in
    Ops.after o [ Ops.store o Ops.O.(shared + buffer ()) ]
  in
  Prepare.prepare_rangeify ~cores:[] (Ops.sink (List.init n output))

(* The kernel graph of the gradient of a chain of [n] steps. The step back [i]
   reads the value of the step [i] and the step back after it, and writes a
   gradient of its own, which an update adds to a result with [count]. *)
let gradient n () =
  let make x =
    let o = Ops.new_buffer "CPU" 64 Float32 in
    Ops.after o [ Ops.store o x ]
  in
  let result () =
    let o = Ops.new_buffer "CPU" 64 Float32 in
    Ops.replace ~op:Extern o
  in
  let x = Ops.new_buffer "CPU" 64 Float32 in
  let rec forward i a acc =
    if i = n then acc else forward (i + 1) (make Ops.O.(a * a)) (a :: acc)
  in
  let back (b, grads) a =
    let b = make Ops.O.(b * a) in
    (b, make Ops.O.(b + a) :: grads)
  in
  let _, grads = List.fold_left back (x, []) (forward 0 x []) in
  let count = make Ops.O.(x + float 1.) in
  let update g =
    let r = result () in
    Ops.after r [ Ops.store r Ops.O.(g * count) ]
  in
  Rangeify.get_kernel_graph ~cores:Cores.host
    (Prepare.prepare_rangeify ~cores:[] (Ops.sink (List.map update grads)))

let outputs =
  Thumper.group "outputs"
    [
      Thumper.bench "chain-1000" (fun () ->
          Realized.create_linear_with_vars ~cores:Cores.host ~plan:false
            (chained 1000));
      Thumper.bench_with_setup ~setup:(sharing 200) "shared-200"
        (Rangeify.get_kernel_graph ~cores:Cores.host);
      Thumper.bench_with_setup ~setup:(gradient 500) "order-gradient-500"
        Schedule.create_schedule;
    ]

(* [chains] orders and renders kernels of one chain, each step read once by the
   next, for the host: [linearize] [chain_length] operations, a product and a
   sum a step, whose steps tie in the linear order all down the chain, and
   [render-sum] a sum of [summed_loads] loads, flat expressions declared as
   their text grows long, in a kernel long enough to be written as several
   functions. [loads-first] orders the accesses of [registers] registers, each
   written and read back a step after the one before it, whose accesses lie near
   each other, and [loads-first-loop] those of [summed_registers] registers that
   one loop sums into, each read again after it, whose accesses lie a loop's
   body apart. A lowering of the chain takes a second, and hides the pass.
   [lower-gated-divisions] lowers [divisions] divisions of a store with a gate
   to instructions of NVIDIA's GPUs, where each has a branch for its rare
   operands and the gate one around theirs, and [lower-gated-divisions-amd] to
   instructions of AMD's GPUs. [compile-divisions-float64] makes the program of
   [wide_divisions] of float64, whose values are read by the halves of their
   registers, and its text for the disk cache, as a first call does.
   [lower-apart] lowers one block of [apart] chains of their own loads, whose
   lines pass each other where one would wait, and [lower-copies] copies
   [copies] consecutive elements, each by its own load and store, which merge.
   [lower-selections] lowers a loop whose store sums [selections] selections,
   each by a flag that no trip changes and that could split the store, and
   [lower-nested-selections] one whose selections are each a side of the next.
   [lower-invariants] lowers, to riscv64's instructions, a loop that reads
   [invariants] values loaded before it, more than its registers hold. *)
let chain_length = 10_000
let summed_loads = 8_000
let registers = 4_000
let summed_registers = 1_000
let divisions = 25
let wide_divisions = 8
let apart = 100
let copies = 2_000
let selections = 100
let invariants = 1_000

let element ?gate ?(dt = Dtype.Float32) slot n i =
  let i = Ops.int ~dtype:Int32 i in
  Ops.index
    (Shape.param ~shape:[ Int n ] slot dt)
    [ Option.fold gate ~none:i ~some:(Shape.valid i) ]

let kernel ?gate name r =
  let out = element ?gate ~dt:(Ops.dtype r) 0 1 0 in
  Ops.sink ~kernel:(Ops.kernel_info ~name ()) [ Ops.store out r ]

(* [n] steps, each [op] of the one before it and a value, plus another, stored
   where the first value is under 1 if [is_gated]. *)
let chain ?(is_gated = false) ?dt name op n () =
  let load slot = Ops.load (element ?dt slot 1 0) [] in
  let first = load 1 and a = load 2 and b = load 3 in
  let step r _ = Ops.alu (Ops.alu r op [ a ]) Add [ b ] in
  let gate = if is_gated then Some Ops.O.(first < float 1.) else None in
  kernel ?gate name (List.fold_left step first (List.init n Fun.id))

let register slot = Shape.placeholder ~slot ~addrspace:Reg [ 1 ] Dtype.Float32
let place buf = Ops.index buf [ Ops.int ~dtype:Int32 0 ]

let through_registers () =
  let step r slot =
    let register = register slot in
    let stored = Ops.store (place register) (Ops.alu r Mul [ r ]) in
    Ops.load (place (Ops.after register [ stored ])) []
  in
  let first = Ops.load (element 1 1 0) [] in
  kernel "registers" (List.fold_left step first (List.init registers Fun.id))

(* Trip [i] adds to each register 8 products and sums of its own element. *)
let through_loop () =
  let open Ops.O in
  let n = summed_registers and trips = 100 in
  let i32 k = Ops.int ~dtype:Int32 k in
  let i = Ops.range ~axis_type:Loop (Sym (i32 trips)) [ 0 ] in
  let x = Shape.param ~shape:[ Int Stdlib.(trips * n) ] 1 Float32 in
  let out = Shape.param ~shape:[ Int n ] 0 Float32 in
  let sum slot =
    let register = register slot in
    let start = Ops.store (place register) (Ops.float ~dtype:Float32 0.) in
    let held = Ops.load (place (Ops.after register [ start; i ])) [] in
    let v = Ops.load (Ops.index x [ (i * i32 n) + i32 slot ]) [] in
    let step y k = (y * v) + Ops.float ~dtype:Float32 (Float.of_int k) in
    let term = List.fold_left step v (List.init 8 succ) in
    Ops.store (place register) (held + term)
  in
  let loop = Ops.end_ (Ops.group (List.init n sum)) [ i ] in
  let read slot =
    let total = Ops.load (place (Ops.after (register slot) [ loop ])) [] in
    Ops.store (Ops.index out [ i32 slot ]) total
  in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"registers_after_loop" ())
    (List.init n read)

let chains_apart () =
  let open Ops.O in
  let one i =
    let x = Ops.load (element 1 apart i) [] in
    let step y k = (y * x) + Ops.float ~dtype:Float32 (Float.of_int k) in
    Ops.store (element 0 apart i) (List.fold_left step x (List.init 8 succ))
  in
  Ops.sink ~kernel:(Ops.kernel_info ~name:"apart" ()) (List.init apart one)

let copied () =
  let copy i =
    Ops.store (element 0 copies i) (Ops.load (element 1 copies i) [])
  in
  Ops.sink ~kernel:(Ops.kernel_info ~name:"copies" ()) (List.init copies copy)

let selected ~nested () =
  let open Ops.O in
  let i = Ops.range ~axis_type:Loop (Int 64) [ 0 ] in
  let at slot = Ops.index (Shape.param ~shape:[ Int 64 ] slot Float32) [ i ] in
  let x = Ops.load (at 1) [] in
  let add sum k =
    let c = Ops.float ~dtype:Float32 (Float.of_int k) in
    let flag = Ops.load (element 2 selections k) [] < c in
    if nested then Ops.where flag (sum * c) (x + c)
    else sum + Ops.where flag (x * c) (x + c)
  in
  let sum = List.fold_left add x (List.init selections Fun.id) in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"selections" ())
    [ Ops.end_ (Ops.store (at 0) sum) [ i ] ]

let read_in_loop () =
  let open Ops.O in
  let i = Ops.range ~axis_type:Loop (Int 64) [ 0 ] in
  let at slot = Ops.index (Shape.param ~shape:[ Int 64 ] slot Float32) [ i ] in
  let x = Ops.load (at 1) [] in
  let add sum k = (sum * x) + Ops.load (element 2 invariants k) [] in
  let sum = List.fold_left add x (List.init invariants Fun.id) in
  Ops.sink
    ~kernel:(Ops.kernel_info ~name:"invariants" ())
    [ Ops.end_ (Ops.store (at 0) sum) [ i ] ]

let summed () =
  let n = summed_loads in
  let x i = Ops.load (element 1 n i) [] in
  let add r i = Ops.alu r Add [ x i ] in
  Linearizer.linearize
    (kernel "sum" (List.fold_left add (x 0) (List.init (n - 1) succ)))

let chains =
  let affine = chain "affine" Mul (chain_length / 2) in
  let nvidia =
    Nvidia.renderer
      { target with device = "CUDA"; renderer = "NVIDIA"; arch = "sm_89" }
  in
  let amd =
    Amd.renderer
      { target with device = "AMD"; renderer = "AMD"; arch = "gfx1201" }
  in
  let riscv64 =
    Riscv64.renderer
      {
        target with
        device = "CPU";
        renderer = "RISCV64";
        arch = "riscv64,rv64gc";
      }
  in
  let gated = chain ~is_gated:true "gated-divisions" Fdiv divisions in
  let on renderer k = Codegen.linearize k renderer in
  Thumper.group "chains"
    ([
       time ~setup:affine "linearize" Linearizer.linearize;
       words ~setup:through_registers "loads-first" Order.loads_first;
       time ~setup:through_loop "loads-first-loop" Order.loads_first;
       Thumper.bench_with_setup ~setup:summed "render-sum" (fun l ->
           renderer.render l);
     ]
    @ staged ~setup:gated "lower-gated-divisions" (on nvidia)
    @ [
        words ~setup:gated "lower-gated-divisions-amd" (on amd);
        words ~setup:(chain ~dt:Float64 "divisions_float64" Fdiv wide_divisions)
          "compile-divisions-float64" (fun k ->
            Graph.to_string (Codegen.compile (on nvidia k) nvidia));
        words ~setup:read_in_loop "lower-invariants" (on riscv64);
      ]
    @ staged ~setup:copied "lower-copies" (on nvidia)
    @ staged ~setup:chains_apart "lower-apart" (on nvidia)
    @ staged ~setup:(selected ~nested:false) "lower-selections" (on nvidia)
    @ staged ~setup:(selected ~nested:true) "lower-nested-selections"
        (on nvidia))

let suite () =
  let cuda = gpu "CUDA" in
  List.map (fun (name, _) -> program name) Programs.all
  @ [
      outputs;
      chains;
      lorenz;
      host;
      gpu_group cuda "gpt_oss" gpt_oss;
      gpu_group cuda "stream" (gpu_rows Stream_kernels.all);
      gpu_group (gpu "NV") "stream-nv" (gpu_rows stream_nv);
      gpu_group cuda "contract" (fun open_device ->
          gpu_rows Contract_kernels.all open_device @ core_products open_device);
      gpu_group cuda "gated" gated;
      gpu_group cuda "divided" divided;
      gpu_group (gpu "NV") "gated-nv" gated_nv;
      gpu_group cuda "folded" folded;
      gpu_group (gpu "METAL") "folded-metal" folded;
      launch cuda;
      lanes;
      Thumper.group "search"
        [
          searches;
          linearize_candidates cuda_renderer;
          kernel_actions cuda_renderer;
        ];
    ]

let () =
  Thumper.run "tolk"
    ~config:Thumper.Config.(default |> deadline 30.)
    ~budgets:
      [
        Thumper.Budget.no_slower_than 0.05;
        Thumper.Budget.no_more_alloc_than 0.01;
      ]
    (suite ())
  |> exit
